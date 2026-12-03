"""A reply the player spoke over (#575): the heard report on `/api/command`.

The voice client reports how much of the last spoken reply played before the
player cut in (`frontend/src/tts.ts`'s `Heard`); the page sends it with the
next spoken command. The backend bounds it, places it on the words the
transcript keeps, and tells the brain route's phases under the last exchange
(`conversation.cut_off_line`). The fast path never reads it. Scripted brain,
real registry and session, never a live model.
"""

from typing import Any

import pytest
from fastapi.testclient import TestClient

from chessapp.api import MAX_HEARD_CHARS, MAX_HEARD_MS
from chessapp.brain import AgentResponse
from chessapp.conversation import (
    CUT_OFF_PREFIX,
    PLANNER_REPLY_LABEL,
    Cut,
    utf16_len,
)
from chessapp.game import GameSession
from chessapp.tools import ToolContext
from fakes import CollectedTurns, FakeEngine, ScriptedBrain, scripted_app

_REPLY = "Keeping it simple: knight out, castle short. Then I push d5. 😀"
_HEARD = len("Keeping it simple: knight out, castle short. ")


def _report(heard_chars: int | None = _HEARD, total: int | None = None) -> dict:
    return {
        "played_ms": 2000,
        "total_ms": 4000,
        "heard_chars": heard_chars,
        "total_chars": utf16_len(_REPLY) if total is None else total,
    }


def _client(
    *responses: AgentResponse, narrations: tuple[str, ...] = (), verbosity="normal"
) -> tuple[TestClient, ScriptedBrain, CollectedTurns, ToolContext]:
    ctx = ToolContext(session=GameSession(), engine=FakeEngine("e7e5"))
    ctx.settings.verbosity = verbosity
    ctx.transcript.record("what's your plan?", _REPLY)
    tracer = CollectedTurns()
    brain = ScriptedBrain(*responses, narrations=narrations)
    app, _ = scripted_app(ctx, brain=brain, tracer=tracer)
    return TestClient(app), brain, tracer, ctx


def _post(client: TestClient, text: str, heard: Any = None) -> Any:
    body: dict[str, Any] = {"text": text}
    if heard is not None:
        body["heard"] = heard
    return client.post("/api/command", json=body)


def test_the_brain_route_is_told_where_the_reply_was_cut():
    client, brain, tracer, _ = _client(AgentResponse(text="I said d5 next."))
    assert _post(client, "wait, what was the rest?", _report()).status_code == 200
    [earlier] = brain.earlier
    assert earlier.cut == Cut(_HEARD)
    lines = earlier.render(PLANNER_REPLY_LABEL).split("\n")
    assert lines[-2] == f'{PLANNER_REPLY_LABEL}: "{_REPLY}"'
    assert lines[-1] == (
        f'{CUT_OFF_PREFIX}. They heard up to "Keeping it simple: knight out, '
        'castle short." and not the rest (not heard: "Then I push d5. 😀").'
    )
    assert tracer.records[-1]["heard"] == {**_report(), "status": "shown"}


def test_a_typed_command_has_no_report_and_reads_exactly_as_before():
    client, brain, tracer, _ = _client(AgentResponse(text="ok"))
    _post(client, "wait, what was the rest?")
    assert brain.earlier[0].cut is None
    assert CUT_OFF_PREFIX not in brain.earlier[0].render(PLANNER_REPLY_LABEL)
    assert "heard" not in tracer.records[-1]


def test_the_report_is_for_the_next_turn_only():
    client, brain, _, ctx = _client(AgentResponse(text="d5."), AgentResponse(text="k"))
    _post(client, "wait, what was the rest?", _report())
    _post(client, "and then?")
    assert brain.earlier[1].cut is None
    # And the next turn can be cut against the reply it got.
    assert ctx.transcript.shown() == "k"


def test_a_report_for_some_other_reply_is_dropped_and_traced():
    client, brain, tracer, _ = _client(AgentResponse(text="ok"))
    _post(client, "what was that?", _report(total=utf16_len(_REPLY) + 1))
    assert brain.earlier[0].cut is None
    assert tracer.records[-1]["heard"]["status"] == "mismatch"


def test_a_report_before_anything_was_said_is_dropped():
    ctx = ToolContext(session=GameSession())
    tracer = CollectedTurns()
    app, brain = scripted_app(ctx, AgentResponse(text="hi"), tracer=tracer)
    _post(TestClient(app), "hello", _report())
    assert brain.earlier[0].cut is None
    assert tracer.records[-1]["heard"]["status"] == "mismatch"


def test_unknown_playback_is_told_as_unknown():
    client, brain, _, _ = _client(AgentResponse(text="ok"))
    _post(client, "what?", _report(heard_chars=None))
    assert brain.earlier[0].cut == Cut(None)
    assert (
        brain.earlier[0]
        .render(PLANNER_REPLY_LABEL)
        .endswith("how much of it they heard is unknown.")
    )


def test_the_fast_path_ignores_it():
    """A bare move still skips the planner, and its narrator reads the Recall
    exactly as without a report: the report is unused there."""
    client, brain, tracer, _ = _client(narrations=("Bold.",))
    body = _post(client, "e4", _report()).json()
    assert brain.calls == []
    assert brain.narrate_earlier[0].cut is None
    assert body["state"]["history"] == ["e4", "e5"]
    assert tracer.records[-1]["route"] == "fast_path"
    assert tracer.records[-1]["heard"]["status"] == "unused"


def test_a_low_verbosity_fast_move_stays_zero_model():
    client, brain, tracer, _ = _client(verbosity="low")
    assert _post(client, "e4", _report()).status_code == 200
    assert brain.calls == [] and brain.narrate_calls == []
    assert tracer.records[-1]["heard"]["status"] == "unused"


def test_the_whole_reply_shown_is_what_the_next_report_counts():
    """The transcript remembers Glitch's words; the player heard the reply the
    app composed around them. A move turn at low verbosity is all app."""
    client, _, _, ctx = _client(verbosity="low")
    body = _post(client, "e4").json()
    assert ctx.transcript.shown() == body["commentary"]


def test_a_heard_report_above_the_reply_is_clamped():
    client, brain, tracer, _ = _client(AgentResponse(text="ok"))
    total = utf16_len(_REPLY)
    _post(client, "what?", _report(heard_chars=total + 5))
    assert tracer.records[-1]["heard"]["heard_chars"] == total
    assert (
        brain.earlier[0].render(PLANNER_REPLY_LABEL).endswith("they heard all of it.")
    )


@pytest.mark.parametrize(
    "heard",
    [
        {"played_ms": -1, "total_chars": 5},
        {"played_ms": MAX_HEARD_MS + 1, "total_chars": 5},
        {"played_ms": 0, "total_ms": MAX_HEARD_MS + 1, "total_chars": 5},
        {"played_ms": 0, "heard_chars": -1, "total_chars": 5},
        {"played_ms": 0, "total_chars": MAX_HEARD_CHARS + 1},
        {"played_ms": 0},
        {"total_chars": 5},
        {"played_ms": 0, "total_chars": 5, "text": "what the player heard"},
        "half",
    ],
)
def test_a_report_out_of_bounds_is_refused(heard):
    client, brain, _, _ = _client(AgentResponse(text="ok"))
    assert _post(client, "what?", heard).status_code == 422
    assert brain.calls == []
