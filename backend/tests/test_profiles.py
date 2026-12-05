"""Model profiles (#375): loading, strictness, and what a profile sends.

The gemma-4-12b profile's *bytes* are pinned by `test_profile_bytes.py`; this
covers the profile machinery itself and the profiles that are not today's.
"""

import json
import logging
import re
from pathlib import Path

import httpx
import pytest

from chessapp.game import GameSession
from chessapp.llama_brain import create_llama_brain
from chessapp.profiles import (
    ANSWER,
    DEFAULT_NAME,
    DEFAULT_PROFILE,
    KNOWN_CRUTCHES,
    MOVER,
    NARRATOR,
    PLANNER,
    ProfileError,
    load_profile,
    parse_profile,
)
from chessapp.provider import LlamaCppProvider
from chessapp.tools import ToolContext, build_registry

_FLEET_PROFILE = (
    Path(__file__).resolve().parents[3] / "agent-standard" / "model-profile.md"
)


# A row of the fleet profile's sampling table: | `top_k` | 64 (...) |
_FLEET_ROW = r"\|\s*`(temperature|top_p|top_k)`\s*\|\s*([\d.]+)"


def _sent(profile, **chat) -> dict:
    bodies: list[dict] = []

    def server(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(server))
    provider = LlamaCppProvider(
        "http://llm.test/v1", profile.name, client=client, profile=profile
    )
    provider.chat([{"role": "user", "content": "hi"}], **chat)
    return bodies[0]


def test_gemma_profile_holds_the_shipped_numbers():
    gemma = load_profile("gemma-4-12b")
    assert dict(gemma.sampling) == {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
    assert gemma.thinking_kwarg == "enable_thinking"
    assert gemma.phase(PLANNER).temperature == 0.3
    assert [gemma.phase(p).max_tokens for p in (PLANNER, NARRATOR, ANSWER)] == [
        2048,
        4096,
        16,
    ]
    # Every crutch the 12B was measured to need (#375's scope comment).
    assert gemma.crutches == KNOWN_CRUTCHES
    assert any("minimize" in quirk for quirk in gemma.quirks)


@pytest.mark.skipif(
    not _FLEET_PROFILE.is_file(), reason="needs the ../agent-standard sibling"
)
def test_gemma_sampling_matches_the_fleet_profile():
    # Copied, never edited here: drift is fixed by re-copying.
    text = _FLEET_PROFILE.read_text()
    fleet = {key: float(value) for key, value in re.findall(_FLEET_ROW, text)}
    assert fleet == dict(load_profile("gemma-4-12b").sampling)


def test_a_model_with_no_profile_runs_on_the_default_and_says_so(caplog):
    load_profile.cache_clear()
    with caplog.at_level(logging.WARNING, logger="chessapp.profiles"):
        profile = load_profile("some-new-model")
    assert profile is DEFAULT_PROFILE
    assert profile.name == DEFAULT_NAME
    assert "some-new-model" in caplog.text
    assert not profile.crutches


def test_the_default_profile_leaves_sampling_to_the_server():
    body = _sent(DEFAULT_PROFILE)
    assert not {"temperature", "top_p", "top_k"} & set(body)
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    # A caller's own temperature still goes out.
    assert _sent(DEFAULT_PROFILE, temperature=0.5)["temperature"] == 0.5


def test_a_model_without_a_thinking_toggle_sends_no_template_kwargs():
    profile = parse_profile("plain", 'thinking_kwarg = ""\n', "test")
    assert profile.thinking_kwarg is None
    assert "chat_template_kwargs" not in _sent(profile, enable_thinking=True)


def test_a_profile_names_its_own_thinking_key():
    profile = parse_profile("other", 'thinking_kwarg = "thinking"\n', "test")
    assert _sent(profile, enable_thinking=True)["chat_template_kwargs"] == {
        "thinking": True
    }


def test_a_phase_left_out_keeps_the_default_caps():
    profile = parse_profile("p", "[phases.planner]\ntemperature = 0.2\n", "test")
    assert profile.phase(PLANNER).temperature == 0.2
    assert profile.phase(PLANNER).max_tokens == 2048
    assert profile.phase(NARRATOR) == DEFAULT_PROFILE.phase(NARRATOR)


@pytest.mark.parametrize(
    "text",
    [
        'crutches = ["undo_call_agian"]\n',  # a typo must not drop a crutch
        "[sampling]\ntemprature = 1.0\n",
        "[phases.summarizer]\nmax_tokens = 10\n",
        "[phases.planner]\nmax_token = 10\n",
        # Only the planner's, the narrator's and the mover's thinking is a
        # profile's to set (#298, #472), and as a bool.
        "[phases.answer]\nthinking = true\n",
        '[phases.planner]\nthinking = "yes"\n',
        # And only the narrator's analysis thinking (#440).
        "[phases.planner]\nanalysis_thinking = false\n",
        '[phases.narrator]\nanalysis_thinking = "no"\n',
        # And only the mover's deadline, a positive number (#472).
        "[phases.planner]\ndeadline_s = 10\n",
        "[phases.mover]\ndeadline_s = 0\n",
        '[phases.mover]\ndeadline_s = "soon"\n',
        "[phases.mover]\ndeadline_s = true\n",
        '[phases.mover]\nthinking = "yes"\n',
        # And only the mover's thinking budget, a whole number below its cap
        # (#476): a budget the cap reaches first is no budget.
        "[phases.planner]\nthinking_budget = 512\n",
        "[phases.mover]\nthinking_budget = 0\n",
        "[phases.mover]\nthinking_budget = 4096\n",
        "[phases.mover]\nmax_tokens = 512\nthinking_budget = 1024\n",
        "[phases.mover]\nthinking_budget = 1.5\n",
        "[phases.mover]\nthinking_budget = true\n",
        "[phases.mover]\nboard_facts = 1\n",
        "[phases.planner]\nboard_facts = true\n",
        "[phases.mover]\nlook_calls = -1\n",
        "[phases.mover]\nlook_calls = 1.5\n",
        "[phases.mover]\nlook_calls = true\n",
        "[phases.planner]\nlook_calls = 2\n",
        # And only the mover's and the planner's effort (#476, #490), a level
        # name, sent under a key the profile names: a level with no key would
        # be silently dropped. The answer takes none.
        '[phases.mover]\neffort = "low"\n',
        '[phases.planner]\neffort = "low"\n',
        'effort_kwarg = "reasoning_effort"\n[phases.answer]\neffort = "low"\n',
        'effort_kwarg = "reasoning_effort"\n[phases.planner]\neffort = 1\n',
        'effort_kwarg = "reasoning_effort"\n[phases.mover]\neffort = 1\n',
        'effort_kwarg = "reasoning_effort"\n[phases.mover]\neffort = ""\n',
        "extra = 1\n",
        "not toml = = 1\n",
        # The vendored loader checks types and ranges too (agent-standard#32).
        "[phases.planner]\nmax_tokens = 10.5\n",
        "[phases.planner]\nmax_tokens = 0\n",
        '[phases.planner]\ntemperature = "hot"\n',
        "[sampling]\ntop_p = 1.5\n",
        "[sampling]\ntop_k = 6.4\n",
        "thinking_kwarg = true\n",
        'crutches = "undo_call_again"\n',
        "quirks = [1]\n",
    ],
)
def test_a_profile_that_says_something_unknown_does_not_load(text):
    with pytest.raises(ProfileError):
        parse_profile("bad", text, "test")


def test_a_mover_phase_has_its_own_cap_thinking_and_deadline():
    # A profile with nothing to say about the mover thinks, with no deadline
    # (no time limit on a model since 2026-12-04).
    assert DEFAULT_PROFILE.phase(MOVER).thinking is True
    assert DEFAULT_PROFILE.phase(MOVER).deadline_s is None
    left_out = parse_profile("p", "[phases.mover]\nmax_tokens = 512\n", "test")
    assert left_out.phase(MOVER).thinking is True
    assert left_out.phase(MOVER).deadline_s is None
    profile = parse_profile(
        "p",
        "[phases.mover]\nmax_tokens = 512\nthinking = false\ndeadline_s = 30\n",
        "test",
    )
    assert profile.phase(MOVER).max_tokens == 512
    assert profile.phase(MOVER).thinking is False
    assert profile.phase(MOVER).deadline_s == 30.0
    described = profile.describe()["phases"]
    assert described["mover"]["deadline_s"] == 30.0
    assert "deadline_s" not in described["planner"]


@pytest.mark.parametrize("model", ["gemma-4-12b", "gemma-4-26b-a4b", "qwen38-27b"])
def test_every_brain_says_how_it_moves(model):
    settings = load_profile(model).phase(MOVER)
    assert settings.thinking is True
    assert settings.deadline_s is None
    assert settings.max_tokens > 0


def test_a_planner_profile_can_think_and_the_factory_says_so():
    profile = parse_profile("t", "[phases.planner]\nthinking = true\n", "test")
    assert profile.phase(PLANNER).thinking is True
    assert profile.describe()["phases"]["planner"]["thinking"] is True
    assert DEFAULT_PROFILE.phase(PLANNER).thinking is False
    brain = create_llama_brain(
        base_url="http://llm.test/v1",
        model="t",
        dispatcher=build_registry(ToolContext(session=GameSession())),
        tool_definitions=[],
        provider=LlamaCppProvider("http://llm.test/v1", "t", profile=profile),
    )
    assert brain.planner_thinking is True
    # gemma-4-12b, the shipped brain, still never thinks to plan.
    assert load_profile("gemma-4-12b").phase(PLANNER).thinking is False


def test_a_narrator_profile_can_turn_off_thinking_about_analysis():
    profile = parse_profile(
        "t", "[phases.narrator]\nanalysis_thinking = false\n", "test"
    )
    assert profile.phase(NARRATOR).analysis_thinking is False
    assert profile.describe()["phases"]["narrator"]["analysis_thinking"] is False
    assert DEFAULT_PROFILE.phase(NARRATOR).analysis_thinking is True
    brain = create_llama_brain(
        base_url="http://llm.test/v1",
        model="t",
        dispatcher=build_registry(ToolContext(session=GameSession())),
        tool_definitions=[],
        provider=LlamaCppProvider("http://llm.test/v1", "t", profile=profile),
    )
    assert brain.narrator_analysis_thinking is False
    # gemma-4-12b's narrator still thinks about an analysis result.
    assert load_profile("gemma-4-12b").phase(NARRATOR).analysis_thinking is True


def test_the_factory_applies_the_profile_per_phase():
    profile = parse_profile(
        "tuned",
        "[phases.planner]\ntemperature = 0.1\nmax_tokens = 100\n"
        "[phases.narrator]\ntemperature = 0.9\nmax_tokens = 200\n"
        "[phases.answer]\nmax_tokens = 8\n",
        "test",
    )
    brain = create_llama_brain(
        base_url="http://llm.test/v1",
        model="tuned",
        dispatcher=build_registry(ToolContext(session=GameSession())),
        tool_definitions=[],
        provider=LlamaCppProvider("http://llm.test/v1", "tuned", profile=profile),
    )
    assert (brain.planner_temperature, brain.planner_max_tokens) == (0.1, 100)
    assert (brain.narrator_temperature, brain.narrator_max_tokens) == (0.9, 200)
    assert (brain.answer_temperature, brain.answer_max_tokens) == (None, 8)
    settings = brain.client_settings()
    assert settings["phases"]["planner"] == {"model": "tuned", "profile": "tuned"}
    assert settings["profiles"]["tuned"]["phases"]["answer"]["max_tokens"] == 8
    assert settings["answer_max_tokens"] == 8
    # An explicit planner temperature still wins over the profile's.
    override = create_llama_brain(
        base_url="http://llm.test/v1",
        model="tuned",
        dispatcher=build_registry(ToolContext(session=GameSession())),
        tool_definitions=[],
        planner_temperature=1.0,
        provider=LlamaCppProvider("http://llm.test/v1", "tuned", profile=profile),
    )
    assert override.planner_temperature == 1.0


_PROFILE_DIR = Path(__file__).resolve().parents[1] / "src/chessapp/data/profiles"
_LLAMA_SWAP = Path(__file__).resolve().parents[3] / "llama-swap" / "config.yaml"
_SHIPPED = sorted(path.stem for path in _PROFILE_DIR.glob("*.toml"))


@pytest.mark.parametrize("model", _SHIPPED)
def test_every_shipped_profile_loads_under_its_own_name(model):
    # Strict loading means a typo fails here, not on the GPU mid-bake-off.
    profile = load_profile(model)
    assert profile.name == model
    for phase in (PLANNER, NARRATOR, ANSWER):
        assert profile.phase(phase).max_tokens > 0


@pytest.mark.skipif(not _LLAMA_SWAP.is_file(), reason="needs the ../llama-swap sibling")
def test_every_shipped_profile_names_a_llama_swap_model():
    # A profile is named for the llama-swap model id it describes; one that
    # names no entry would never be loaded.
    served = set(re.findall(r'^ {2}"([^"]+)":', _LLAMA_SWAP.read_text(), re.M))
    assert set(_SHIPPED) <= served


def test_a_mover_thinking_budget_is_kept_and_described():
    assert DEFAULT_PROFILE.phase(MOVER).thinking_budget is None
    profile = parse_profile(
        "p", "[phases.mover]\nmax_tokens = 4096\nthinking_budget = 1024\n", "test"
    )
    assert profile.phase(MOVER).thinking_budget == 1024
    assert profile.describe()["phases"]["mover"]["thinking_budget"] == 1024
    assert "thinking_budget" not in profile.describe()["phases"]["planner"]


@pytest.mark.parametrize("model", ["gemma-4-12b", "gemma-4-26b-a4b", "qwen38-27b"])
def test_every_brain_reads_a_confirmation_greedily(model):
    # #544: the answer reader's verdict can end a game, so it samples at 0
    # rather than inheriting the profile's temperature.
    profile = load_profile(model)
    assert profile.phase(ANSWER).temperature == 0
    assert profile.temperature_for(ANSWER) == 0
    brain = create_llama_brain(
        base_url="http://llm.test/v1",
        model=model,
        dispatcher=build_registry(ToolContext(session=GameSession())),
        tool_definitions=[],
        provider=LlamaCppProvider("http://llm.test/v1", model, profile=profile),
    )
    assert brain.answer_temperature == 0


@pytest.mark.parametrize("model", ["gemma-4-12b", "gemma-4-26b-a4b", "qwen38-27b"])
def test_every_brain_bounds_the_movers_thinking(model):
    # #476: past the cap a think ends with no move; the budget ends it first.
    settings = load_profile(model).phase(MOVER)
    assert settings.thinking_budget is not None
    assert settings.thinking_budget < settings.max_tokens


def test_a_mover_effort_is_kept_with_its_key_and_described():
    assert DEFAULT_PROFILE.effort_kwarg is None
    assert DEFAULT_PROFILE.phase(MOVER).effort is None
    profile = parse_profile(
        "p",
        'effort_kwarg = "reasoning_effort"\n[phases.mover]\neffort = "low"\n',
        "test",
    )
    assert profile.effort_kwarg == "reasoning_effort"
    assert profile.phase(MOVER).effort == "low"
    described = profile.describe()
    assert described["effort_kwarg"] == "reasoning_effort"
    assert described["phases"]["mover"]["effort"] == "low"


def test_a_planner_effort_is_kept_described_and_reaches_the_brain():
    # #490: the planner's thinking calls carry a level too.
    assert DEFAULT_PROFILE.phase(PLANNER).effort is None
    profile = parse_profile(
        "p",
        'effort_kwarg = "reasoning_effort"\n[phases.planner]\nthinking = true\n'
        'effort = "low"\n',
        "test",
    )
    assert profile.phase(PLANNER).effort == "low"
    assert profile.describe()["phases"]["planner"]["effort"] == "low"
    assert profile.describe()["phases"]["narrator"]["effort"] is None
    brain = create_llama_brain(
        base_url="http://llm.test/v1",
        model="p",
        dispatcher=build_registry(ToolContext(session=GameSession())),
        tool_definitions=[],
        provider=LlamaCppProvider("http://llm.test/v1", "p", profile=profile),
    )
    assert brain.planner_effort == "low"


def test_a_narrator_that_always_thinks_reaches_the_brain():
    # qwen4-35b-a3b (2026-12-04): every narration thinks, at its level.
    assert DEFAULT_PROFILE.phase(NARRATOR).thinking is False
    profile = parse_profile(
        "p",
        'effort_kwarg = "reasoning_effort"\n[phases.narrator]\nthinking = true\n'
        'effort = "xhigh"\n',
        "test",
    )
    brain = create_llama_brain(
        base_url="http://llm.test/v1",
        model="p",
        dispatcher=build_registry(ToolContext(session=GameSession())),
        tool_definitions=[],
        provider=LlamaCppProvider("http://llm.test/v1", "p", profile=profile),
    )
    assert (brain.narrator_thinking, brain.narrator_effort) == (True, "xhigh")


def test_mover_board_facts_default_off_and_are_described():
    assert DEFAULT_PROFILE.phase(MOVER).board_facts is False
    profile = parse_profile("p", "[phases.mover]\nboard_facts = true\n", "test")
    assert profile.phase(MOVER).board_facts is True
    assert profile.describe()["phases"]["mover"]["board_facts"] is True
    assert "board_facts" not in profile.describe()["phases"]["planner"]


def test_mover_look_calls_default_to_none_and_are_described():
    # 0 leaves try_line out of the request (#498).
    assert DEFAULT_PROFILE.phase(MOVER).look_calls == 0
    profile = parse_profile("p", "[phases.mover]\nlook_calls = 2\n", "test")
    assert profile.phase(MOVER).look_calls == 2
    assert profile.describe()["phases"]["mover"]["look_calls"] == 2
    assert "look_calls" not in profile.describe()["phases"]["planner"]


def test_an_error_names_the_profile_and_its_file():
    with pytest.raises(ProfileError, match=r"'bad' \(data/profiles/bad.toml\)"):
        parse_profile("bad", "extra = 1\n", "data/profiles/bad.toml")


def test_a_phase_can_be_changed_for_one_arm():
    # The vendored loader's `with_phase`: an eval arm, or an env override.
    base = load_profile("gemma-4-12b")
    arm = base.with_phase(MOVER, board_facts=True, look_calls=2)
    assert arm.phase(MOVER).board_facts is True
    assert arm.describe()["phases"]["mover"]["look_calls"] == 2
    assert base.phase(MOVER).board_facts is False
    assert arm.phase(PLANNER) == base.phase(PLANNER)
