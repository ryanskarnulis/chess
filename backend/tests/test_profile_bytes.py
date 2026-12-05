"""Today's config sends today's bytes (#375): the golden-request pin.

Model profiles moved the gemma-4-12b knowledge — sampling, the thinking
toggle's shape, the per-phase temperature and token caps — out of the code and
into `data/profiles/`. The issue's bar is that the default config's requests
are unchanged *byte for byte*, so this drives every phase the brain has
(planner, narrator with thinking off and on, the observe beat's narration, the
answer reader) through a real `LlamaCppProvider` over a faked llama-server and
compares the exact bodies it sent with the ones recorded from `main` before
the change (`fixtures/gemma_4_12b_requests.json`).

Each pinned model has its own recording (`fixtures/<model>_requests.json`,
dashes as underscores): the default brain's are the default config's bytes
(gemma-4-12b since #542; it was gemma-4-26b-a4b from #433), and the others stay
pinned because they are brains the app can run. The answer reader's request
carries `temperature: 0` since #544.

Re-record only for a change that is *meant* to move the bytes, and say so in
its PR: `CHESSAPP_RECORD_GOLDEN=1 pytest tests/test_profile_bytes.py`.
"""

import json
import os
from pathlib import Path
from typing import Any

import httpx
import pytest

from chessapp.app import DEFAULT_MODEL
from chessapp.conversation import (
    NARRATOR_REPLY_LABEL,
    PLANNER_REPLY_LABEL,
    Cut,
    Recall,
    cut_off_line,
)
from chessapp.game import GameSession
from chessapp.llama_brain import _ANSWER_PROMPT, create_llama_brain
from chessapp.profiles import (
    ANSWER,
    NARRATOR,
    PLANNER,
    ModelProfile,
    load_profile,
    parse_profile,
)
from chessapp.provider import LlamaCppProvider
from chessapp.tools import ToolContext, brain_tool_definitions, build_registry
from fakes import FakeEngine

_PINNED = ("qwen4-35b-a3b", "gemma-4-12b", "gemma-4-26b-a4b", "qwen38-27b")


def _golden(model: str) -> Path:
    name = model.replace("-", "_") + "_requests.json"
    return Path(__file__).parent / "fixtures" / name


_BOARD = {
    "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "side_to_move": "white",
    "legal_moves": ["e4", "d4", "Nf3"],
}


def _completion(message: dict[str, Any], finish: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        },
    )


def _tool_call(name: str, arguments: dict[str, Any]) -> httpx.Response:
    call = {
        "id": "c0",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }
    return _completion(
        {"role": "assistant", "content": None, "tool_calls": [call]}, "tool_calls"
    )


def _text(content: str) -> httpx.Response:
    return _completion({"role": "assistant", "content": content}, "stop")


class _Server:
    """Answers each call by what it is: a planner call (tools offered) asks for
    the command's one tool until a tool result is in its history, then
    finishes with a note; a call with no tools is the narrator's or the answer
    reader's, and gets words."""

    def __init__(self) -> None:
        self.bodies: list[str] = []
        self.paths: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(request.content.decode("utf-8"))
        body = json.loads(request.content)
        self.paths.append(request.url.path)
        if "tools" not in body:
            return _text("confirm" if "Their reply" in str(body["messages"]) else "Ok.")
        if any(m["role"] == "tool" for m in body["messages"]):
            return _text("Done.")
        command = body["messages"][-1]["content"]
        if "how am I doing" in command:
            return _tool_call("evaluate_position", {})
        return _tool_call("make_move", {"move": "e4", "source": "said_the_move"})


def _requests(
    model: str, profile: ModelProfile | None = None, earlier: Recall | None = None
) -> list[str]:
    server = _Server()
    client = httpx.Client(transport=httpx.MockTransport(server))
    ctx = ToolContext(session=GameSession(), engine=FakeEngine())
    registry = build_registry(ctx)
    brain = create_llama_brain(
        base_url="http://llm.test/v1",
        model=model,
        dispatcher=registry,
        tool_definitions=lambda: brain_tool_definitions(registry, ctx),
        provider=LlamaCppProvider(
            "http://llm.test/v1", model, client=client, profile=profile
        ),
    )
    brain.get_agent_response(_BOARD, "play e4", earlier=earlier)
    brain.get_agent_response(_BOARD, "how am I doing", earlier=earlier)
    brain.narrate(
        _BOARD,
        [{"name": "make_move", "result": {"ok": True, "san": "e4"}}],
        earlier=earlier,
    )
    brain.read_answer("Start a new game?", "yes")
    assert set(server.paths) == {"/v1/chat/completions"}
    return server.bodies


def test_the_default_model_is_pinned():
    # A new default must come with its own recording, not ride on another's.
    assert DEFAULT_MODEL in _PINNED


@pytest.mark.parametrize("model", _PINNED)
def test_each_pinned_model_sends_the_recorded_bytes(model):
    sent = _requests(model)
    golden = _golden(model)
    if os.environ.get("CHESSAPP_RECORD_GOLDEN"):
        golden.parent.mkdir(exist_ok=True)
        golden.write_text(json.dumps(sent, indent=1) + "\n")
    recorded = json.loads(golden.read_text())
    assert len(sent) == len(recorded)
    for index, (now, then) in enumerate(zip(sent, recorded, strict=True)):
        assert now == then, f"request {index} changed"


@pytest.mark.parametrize("model", _PINNED)
def test_the_golden_covers_every_phase_and_its_thinking_settings(model):
    # What the pin is worth depends on what it drove: a fixture that never
    # reached a phase would pass any change to it.
    profile = load_profile(model)
    planning = profile.phase(PLANNER)
    recorded = [json.loads(body) for body in json.loads(_golden(model).read_text())]
    planner = [r for r in recorded if "tools" in r]
    words = [r for r in recorded if "tools" not in r]
    reader = [r for r in words if r["messages"][0]["content"] == _ANSWER_PROMPT]
    narration = [r for r in words if r not in reader]
    narrator = profile.phase(NARRATOR)
    # A narrator that thinks always (qwen4) thinks on every narration; else an
    # analysis tool's answer turns thinking on for the words about it, unless
    # the narrator's profile says not to (#440).
    thinks = {True} if narrator.thinking else {False, narrator.analysis_thinking}
    assert {r["chat_template_kwargs"]["enable_thinking"] for r in narration} == thinks
    assert {r["chat_template_kwargs"]["enable_thinking"] for r in planner} == {
        planning.thinking
    }
    assert {r["max_tokens"] for r in planner} == {planning.max_tokens}
    assert {r["max_tokens"] for r in narration} == {narrator.max_tokens}
    # The answer reader never thinks, and reads greedily (#544).
    assert reader
    assert {r["max_tokens"] for r in reader} == {profile.phase(ANSWER).max_tokens}
    assert not any(r["chat_template_kwargs"]["enable_thinking"] for r in reader)
    assert {r["temperature"] for r in reader} == {profile.phase(ANSWER).temperature}
    assert profile.phase(ANSWER).temperature == 0
    # The planner's own temperature, else the profile's [sampling] one.
    expected = planning.temperature
    if expected is None:
        expected = profile.sampling.get("temperature")
    assert {r.get("temperature") for r in planner} == {expected}
    # The planner's thinking level rides its calls and no others (#490).
    key = profile.effort_kwarg
    sent = {r["chat_template_kwargs"].get(key) if key else None for r in planner}
    assert sent == {planning.effort if planning.thinking else None}
    # A thinking narration carries the narrator's level; nothing else does.
    for r in words:
        level = r["chat_template_kwargs"].get(key) if key else None
        thinking = r["chat_template_kwargs"]["enable_thinking"]
        assert level == (narrator.effort if thinking and r in narration else None)


def test_a_planner_effort_is_sent_on_planner_calls_only():
    # #490 at the wire: a profile's planner `effort` reaches every planner
    # request under its `effort_kwarg`; the narrator's and the answer
    # reader's requests carry none, even the narrator's thinking one.
    text = (
        'thinking_kwarg = "enable_thinking"\neffort_kwarg = "reasoning_effort"\n'
        "[phases.planner]\nthinking = true\n"
    )
    for effort in ("low", None):
        level = f'effort = "{effort}"\n' if effort else ""
        profile = parse_profile("leveled", text + level, "test")
        bodies = [json.loads(b) for b in _requests("leveled", profile)]
        planner = [b["chat_template_kwargs"] for b in bodies if "tools" in b]
        words = [b["chat_template_kwargs"] for b in bodies if "tools" not in b]
        assert planner and words
        assert [k.get("reasoning_effort") for k in planner] == [effort] * len(planner)
        assert all("reasoning_effort" not in k for k in words)
        assert any(k["enable_thinking"] for k in words)  # the analysis words


def test_a_heard_report_changes_only_the_last_exchange():
    """#575 at the wire: a reply the player spoke over adds one line under the
    last exchange's reply, in the planner's and the narrator's requests alike,
    and moves no other byte. With no report the requests are the pinned ones
    (the test above), whatever the Recall holds."""
    reply = "Knight out, castle short. Then I push d5."
    recall = Recall.of(
        [
            {"role": "user", "content": "what's your plan?"},
            {"role": "assistant", "content": reply},
        ],
        [],
    )
    cut = Cut(reply.index("Then"))
    plain = _requests(DEFAULT_MODEL, earlier=recall)
    told = _requests(DEFAULT_MODEL, earlier=recall.with_cut(cut))
    line = json.dumps("\n" + cut_off_line(reply, cut))[1:-1]
    seen = set()
    for before, after in zip(plain, told, strict=True):
        for label in (PLANNER_REPLY_LABEL, NARRATOR_REPLY_LABEL):
            said = json.dumps(f'{label}: "{reply}"')[1:-1]
            if said in before:
                seen.add(label)
                before = before.replace(said, said + line)
        assert after == before
    # Both phases read it, so both were shown the line.
    assert seen == {PLANNER_REPLY_LABEL, NARRATOR_REPLY_LABEL}
    assert plain != told
