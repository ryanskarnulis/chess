"""Payload caps for the voice endpoints (agent-standard#56).

The speech proxies forward whatever they are given to the shared speech
service, so the size a request may be is part of the API contract, not an
accident of whichever proxy sits in front: the app is reachable straight from
the LAN, and the gateway in front of it sets no body limit.

Ported from project-command-center's `routes_voice.py` (`_BoundedBody`,
`BoundedBodyRoute`, `MAX_AUDIO_BYTES`, `MAX_SPEAK_TEXT_LENGTH`). Caps only —
chess has no rate limiter on these routes (a decision, not an omission).
"""

import logging
import time
from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from starlette.types import Message, Receive

logger = logging.getLogger(__name__)

# Sized from what the browser actually records. Hands-free (the usual path)
# posts 16 kHz mono 16-bit PCM WAV from the VAD (`frontend/src/wav.ts`), 32,000
# bytes a second; push-to-talk posts webm/opus, ~4 KB/s, an order of magnitude
# less, so the WAV sets the size. 120 s is the longest utterance worth
# supporting (3,840,000 bytes, ~3.7 MiB); 8 MiB is 262 s of that WAV, better
# than 2x headroom. It bounds the whole multipart request, envelope included.
MAX_AUDIO_BYTES = 8 * 1024 * 1024

# The TTS text is a reply read aloud. ~13 characters of English per spoken
# second makes 2,000 characters ~2.5 minutes of audio: far longer than any
# reply the app voices, and still synthesizable inside the speech client's
# read timeout (the 8,000-character command cap would not be).
MAX_SPEAK_TEXT_LENGTH = 2_000


class _PayloadTooLarge(Exception):
    """Raised mid-stream once a request body crosses `MAX_AUDIO_BYTES`."""


class _BoundedBody:
    """Counts an ASGI request body as it arrives and cuts it off at `limit`.

    The count has to happen chunk by chunk to bound *memory*: reading the whole
    body and measuring it afterwards has already paid the cost this guards
    against. Nothing beyond the ceiling is ever buffered — the chunk that
    crosses it is dropped, unread bytes are never pulled, and the body parser
    downstream never runs, so the route handler (and the speech service behind
    it) never sees oversized input.

    The raise is what guarantees that, but it does not survive as itself:
    FastAPI wraps *any* failure during body parsing into its own 400/422. So
    `exceeded` records the reason, and the route wrapper reads the flag to
    convert whatever FastAPI produced into the real 413.
    """

    def __init__(self, receive: Receive, limit: int) -> None:
        self._receive = receive
        self._limit = limit
        self.received = 0
        self.exceeded = False

    async def receive(self) -> Message:
        message = await self._receive()
        if message["type"] == "http.request":
            self.received += len(message.get("body", b""))
            if self.received > self._limit:
                self.exceeded = True
                raise _PayloadTooLarge
        return message


# (op, interaction id header, when the request arrived, bytes), told whenever a
# request is refused, so the speech trace stays an honest account of the
# requests the endpoints saw.
OnReject = Callable[[str, str | None, float, int], None]


def bounded_body_route(on_reject: OnReject) -> type[APIRoute]:
    """A route class that answers 413 instead of buffering an oversized body.

    FastAPI parses the request body *before* dependencies run, so a dependency
    cannot get in front of it — the guard has to wrap the route handler and hand
    it a request whose stream is already capped. `Content-Length` is only an
    early exit: a chunked upload declares no length at all, so the streaming
    count is what actually enforces the ceiling.
    """

    class BoundedBodyRoute(APIRoute):
        def get_route_handler(
            self,
        ) -> Callable[[Request], Coroutine[Any, Any, Response]]:
            original = super().get_route_handler()

            async def bounded(request: Request) -> Response:
                started = time.monotonic()
                declared = request.headers.get("content-length")
                if declared is not None and declared.isdigit():
                    if int(declared) > MAX_AUDIO_BYTES:
                        return _too_large(
                            request, int(declared), started, on_reject, streamed=False
                        )
                guard = _BoundedBody(request.receive, MAX_AUDIO_BYTES)
                try:
                    response = await original(Request(request.scope, guard.receive))
                except Exception:
                    if guard.exceeded:
                        return _too_large(
                            request, guard.received, started, on_reject, streamed=True
                        )
                    raise
                if guard.exceeded:
                    return _too_large(
                        request, guard.received, started, on_reject, streamed=True
                    )
                return response

            return bounded

    return BoundedBodyRoute


def speech_op(path: str) -> str:
    """The speech record's `op` for a voice path."""
    return "stt" if path.endswith("/transcribe") else "tts"


def _too_large(
    request: Request,
    received: int,
    started: float,
    on_reject: OnReject,
    *,
    streamed: bool,
) -> JSONResponse:
    """The 413, logged and traced by size only — never audio bytes, never text.

    `received` is what arrived before the cut-off when streamed, and what the
    request declared (nothing was read) when refused on its `Content-Length`."""
    logger.warning(
        "voice_payload_too_large path=%s limit_bytes=%d received_bytes=%d streamed=%s",
        request.url.path,
        MAX_AUDIO_BYTES,
        received,
        streamed,
    )
    on_reject(
        speech_op(request.url.path),
        request.headers.get("x-interaction-id"),
        started,
        received,
    )
    return JSONResponse(
        status_code=413,
        content={
            "detail": (
                f"payload too large: the voice endpoints accept at most "
                f"{MAX_AUDIO_BYTES} bytes per request"
            )
        },
    )
