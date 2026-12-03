"""GET /api/voice/status: the route over the canonical checker (speech#14).

The servers' /health is an `httpx.MockTransport` fake swapped in for the
process-wide checker, so nothing real is reached. The checker's own behaviour
is covered by `test_voice_status.py`."""

import httpx
import pytest
from fastapi.testclient import TestClient

from chessapp import speech_client
from chessapp.api import create_app
from chessapp.game import GameSession
from chessapp.speech_client import SpeechClient, create_speech_client
from chessapp.tools import ToolContext
from chessapp.voice import VOCABULARY

STT = "http://speaches:8000/v1"
TTS = "http://kokoro:8880/v1"


class Health:
    def __init__(self, answers: dict[str, int], requests: list[httpx.Request]) -> None:
        self.answers = answers
        self.requests = requests


@pytest.fixture
def health(monkeypatch):
    """Both servers' /health by host, in place of the process-wide checker."""
    answers = {"speaches": 200, "kokoro": 200}
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(answers[request.url.host])

    fake = speech_client.VoiceStatusChecker(
        client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    monkeypatch.setattr(speech_client, "_checker", fake)
    return Health(answers, requests)


def _status(speech):
    ctx = ToolContext(session=GameSession())
    with TestClient(create_app(ctx, speech=speech)) as client:
        return client.get("/api/voice/status")


def _speech(tts: str | None = TTS) -> SpeechClient:
    # Built as `_speech_from_env` builds it: real clients on the base URLs, so
    # the route reads the URLs off the client; /health is the faked part.
    return create_speech_client(base_url=STT, vocabulary=VOCABULARY, tts_base_url=tts)


def test_no_speech_service_is_voice_off(health):
    response = _status(None)
    assert response.status_code == 200
    assert response.json() == {
        "listen": {"ok": False, "reason": "Voice isn't set up here"},
        "speak": {"ok": False, "reason": "Spoken replies aren't set up here"},
    }
    assert health.requests == []


def test_both_servers_up(health):
    response = _status(_speech())
    assert response.status_code == 200
    assert response.json() == {
        "listen": {"ok": True, "reason": None},
        "speak": {"ok": True, "reason": None},
    }
    assert {r.url.path for r in health.requests} == {"/health"}
    assert {r.url.host for r in health.requests} == {"speaches", "kokoro"}


def test_servers_down_is_still_200(health):
    health.answers.update(speaches=503, kokoro=500)
    response = _status(_speech())
    assert response.status_code == 200
    assert response.json() == {
        "listen": {
            "ok": False,
            "reason": "Voice is down right now — try again in a bit",
        },
        "speak": {"ok": False, "reason": "Spoken replies are down right now"},
    }


def test_no_tts_server_is_speak_off_and_listen_still_checked(health):
    response = _status(_speech(tts=None))
    assert response.json() == {
        "listen": {"ok": True, "reason": None},
        "speak": {"ok": False, "reason": "Spoken replies aren't set up here"},
    }
    assert {r.url.host for r in health.requests} == {"speaches"}
