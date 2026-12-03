"""Conversation memory: what was said, and what the model phases are shown of it.

One user command + the final commentary the user actually saw = one turn. The
transcript stores final answers only — never thought blocks, never raw tool
payloads (BRIEF: final answers only). The full transcript is kept, so the whole
conversation survives a save/resume round trip.

The model phases are never handed it as chat turns (#372,
`docs/turn-memory.md`). Each reads a `Recall` instead, as data inside its own
prompt: the game's record (the ledger's, code's), the player's requests in
their own words, and the last exchange. Glitch's older lines are not in it —
an old assistant turn is personality, and a false one stayed in history as
fact — and nothing here is written by a model: code copies words and reads
none of them.

No board facts, settings or saves are copied here either. Those are injected
fresh into the state block every turn (`api._agent_state_dict`), and a second
copy would be an ageing one.

Roles are restricted to user/assistant: the system prompt is owned by the
brain's personality layer, so a save file can never smuggle one in.

A reply the player spoke over (#575) is told with the last exchange: how much
of it they heard, from the voice client's offsets into the words the
transcript keeps. The browser sends numbers, never text.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

# How many prior turns `window` returns by default.
DEFAULT_WINDOW_TURNS = 20

_ROLES = ("user", "assistant")

# A command that is nothing but a move: how a board drag records itself, and how
# a typed "e4" arrives. That turn's content is already in the state block's
# `history`, so quoting it back is noise wearing a fact's clothes. SAN or UCI,
# whole string only.
_BARE_MOVE = re.compile(
    r"""\A\s*
    (?: O-O (?: -O )?
      | [KQRBN]? [a-h]? [1-8]? x? [a-h] [1-8] (?: = [QRBN] )?
      | [a-h] [1-8] [a-h] [1-8] [qrbn]?
    ) [+#]? [.!]?
    \s*\Z""",
    re.VERBOSE,
)


class Transcript:
    """An ordered log of conversation turns, stored as chat messages."""

    def __init__(self) -> None:
        self._messages: list[dict[str, str]] = []
        # The latest turn's reply as the player was shown it, and heard it
        # spoken: the app's lines around Glitch's words included (#575). Only
        # what a heard report's offsets count; never saved, never shown to a
        # model. None when no turn has been recorded since this was built.
        self._shown: str | None = None

    def record(
        self, user_text: str, assistant_text: str, *, shown: str | None = None
    ) -> None:
        """Log one completed turn: the command and the reply as remembered.
        `shown` is the whole reply the player got, when that is more than what
        is remembered (`api.CommandOutcome.memory`)."""
        self._messages.append({"role": "user", "content": user_text})
        self._messages.append({"role": "assistant", "content": assistant_text})
        self._shown = assistant_text if shown is None else shown

    def shown(self) -> str | None:
        """The latest turn's reply as the player got it, or None."""
        return self._shown

    def window(self, max_turns: int = DEFAULT_WINDOW_TURNS) -> list[dict[str, str]]:
        """The most recent `max_turns` turns as chat messages, oldest first.
        Turns are recorded atomically, so slicing by message pairs never
        splits a turn."""
        return [dict(m) for m in self._messages[-2 * max_turns :]]

    def requests(self) -> list[str]:
        """What the player has asked for across the whole conversation, the
        last exchange aside (`player_requests`)."""
        return player_requests(self._messages)

    def last_exchange(self) -> tuple[str, str] | None:
        """The latest turn, as said (`last_exchange`)."""
        return last_exchange(self._messages)

    def to_dict(self) -> list[dict[str, str]]:
        """Serialized form: the full message list (not windowed)."""
        return [dict(m) for m in self._messages]

    @classmethod
    def from_dict(cls, data: Any) -> "Transcript":
        """Rebuild from serialized form, validating shape and roles so a
        corrupted or tampered save file can never inject arbitrary prompt
        content under an unexpected role."""
        if not isinstance(data, list):
            raise ValueError("transcript must be a list of messages")
        transcript = cls()
        for message in data:
            if not isinstance(message, dict):
                raise ValueError(f"transcript entry is not a message: {message!r}")
            role, content = message.get("role"), message.get("content")
            if role not in _ROLES:
                raise ValueError(f"transcript message has invalid role: {role!r}")
            if not isinstance(content, str):
                raise ValueError("transcript message content must be a string")
            transcript._messages.append({"role": role, "content": content})
        return transcript


def _truncate(text: str, limit: int) -> str:
    """Cut `text` to `limit` characters on a word boundary. Whole words only:
    half a move phrase is worse than a shorter one."""
    if len(text) <= limit:
        return text
    head = text[: limit + 1]
    cut = head.rfind(" ")
    return f"{text[:cut].rstrip() if cut > 0 else text[:limit]}…"


# --- what replaces the chat history (#372) ------------------------------------------

# The player's requests, as the model phases will read them: each cut to this
# many characters, and the newest kept until this many characters in all.
REQUEST_CHARS = 160
REQUESTS_MAX_CHARS = 1500


def player_requests(
    messages: list[dict[str, str]],
    *,
    request_chars: int = REQUEST_CHARS,
    max_chars: int = REQUESTS_MAX_CHARS,
) -> list[str]:
    """The player's own words from every turn but the latest, oldest first:
    what they asked for, where a standing ask ("only knights from now on")
    lives. Code copies words and reads none — which requests still stand is
    the model's to work out. A turn that was only a move is left out (the
    move list has it), and so is the latest turn (`last_exchange` shows it
    whole). Past `max_chars` the oldest go, and the first line says how many,
    because a memory that quietly forgets reads like one that never heard.
    Glitch's words are never here."""
    users = [m["content"] for m in messages if m["role"] == "user"]
    if messages and messages[-1]["role"] == "assistant" and users:
        users = users[:-1]
    requests = [
        _truncate(collapsed, request_chars)
        for text in users
        if (collapsed := " ".join(text.split())) and not _BARE_MOVE.match(collapsed)
    ]
    kept: list[str] = []
    total = 0
    for request in reversed(requests):
        total += len(request)
        if total > max_chars and kept:
            break
        kept.append(request)
    kept.reverse()
    dropped = len(requests) - len(kept)
    return ([f"({dropped} earlier requests not listed)"] if dropped else []) + kept


def last_exchange(messages: list[dict[str, str]]) -> tuple[str, str] | None:
    """The latest completed turn, `(the player's words, the reply as
    remembered)`, or None before there is one. Kept whole because "the other
    one" and "undo that" point at it. The reply is what the transcript
    remembers: Glitch's words, or the app's deterministic line for a turn he
    said nothing on (`api.CommandOutcome.memory`), or "" for neither."""
    for index in range(len(messages) - 1, 0, -1):
        if (
            messages[index]["role"] == "assistant"
            and messages[index - 1]["role"] == "user"
        ):
            return messages[index - 1]["content"], messages[index]["content"]
    return None


# How much of the last exchange is shown: whole in practice, cut only when a
# pasted wall of text would crowd out the prompt.
LAST_EXCHANGE_CHARS = 600


# --- a reply the player spoke over (#575) ---------------------------------------------

# Ported from conductor's cut-off line (conductor#77, `state_block.py`): the
# end of what was heard and the start of what wasn't, each capped.
HEARD_TAIL_CHARS = 80
UNHEARD_CHARS = 240
CUT_OFF_PREFIX = "The player spoke over that reply and cut it off"

# Why a heard report told the model nothing (`cut_of`): there is no reply it
# can be about, or its length is not that reply's; or the reply holds none of
# Glitch's words (a turn the app spoke for).
HEARD_MISMATCH = "mismatch"
HEARD_NO_WORDS = "no_words"


@dataclass(frozen=True)
class Cut:
    """The last reply, cut off when the player spoke over it (#575): how many
    of its characters, as remembered, played first (Python's characters, an
    index into `Recall.last`'s reply), or None when the browser couldn't tell."""

    heard: int | None


def utf16_index(text: str, units: int) -> int:
    """The index in `text` where `units` UTF-16 code units (the browser's
    characters) end; past the end is the end."""
    seen = 0
    for index, char in enumerate(text):
        if seen >= units:
            return index
        seen += 2 if ord(char) > 0xFFFF else 1
    return len(text)


def utf16_len(text: str) -> int:
    """`text`'s length as the browser counts it."""
    return len(text.encode("utf-16-le")) // 2


def cut_of(
    shown: str | None, reply: str, heard_chars: int | None, total_chars: int
) -> tuple[Cut | None, str]:
    """Where a heard report cuts the last reply as remembered, or why it can't.

    The browser counts the reply it spoke, `shown`, in UTF-16 units. The model
    is shown the reply as remembered, `reply`: Glitch's own words, which are
    all of `shown` or a part of it (the app's lines are composed around them,
    `api.CommandOutcome.memory`). So the offset moves onto his words: cut in
    the app's line before them, none of his were heard; after them, all were.
    `(None, HEARD_MISMATCH)` when no reply is known or its length is not the
    report's, since the report is then about some other reply;
    `(None, HEARD_NO_WORDS)` when the remembered reply is not in what was
    spoken. Code counts characters and reads none of them."""
    if shown is None or utf16_len(shown) != total_chars:
        return None, HEARD_MISMATCH
    start = shown.find(reply) if reply else -1
    if start < 0:
        return None, HEARD_NO_WORDS
    if heard_chars is None:
        return Cut(None), ""
    at = utf16_index(shown, heard_chars) - start
    return Cut(min(max(at, 0), len(reply))), ""


def split_heard(reply: str, heard: int) -> tuple[str, str]:
    """What was heard of `reply` and what wasn't, flattened, cut at a word:
    the cut is an estimate from playback time, so a half-heard word counts as
    not heard."""
    at = heard
    if 0 < at < len(reply) and not reply[at].isspace():
        space = max(reply.rfind(" ", 0, at), reply.rfind("\n", 0, at))
        at = space + 1 if space >= 0 else 0
    return " ".join(reply[:at].split()), " ".join(reply[at:].split())


def cut_off_line(reply: str, cut: Cut) -> str:
    """The last exchange's line for a reply the player spoke over: how much of
    it they heard, and what they didn't, quoted as data (capped)."""
    if cut.heard is None:
        return f"{CUT_OFF_PREFIX} partway; how much of it they heard is unknown."
    said, unsaid = split_heard(reply, cut.heard)
    if not unsaid:
        return f"{CUT_OFF_PREFIX} at its very end; they heard all of it."
    if len(unsaid) > UNHEARD_CHARS:
        unsaid = unsaid[: UNHEARD_CHARS - 1] + "…"
    if not said:
        return (
            f"{CUT_OFF_PREFIX} before any of it played; they heard none of it "
            f'(not heard: "{unsaid}").'
        )
    if len(said) > HEARD_TAIL_CHARS:
        said = "…" + said[-(HEARD_TAIL_CHARS - 1) :]
    return (
        f'{CUT_OFF_PREFIX}. They heard up to "{said}" and not the rest '
        f'(not heard: "{unsaid}").'
    )


# How each phase's prompt names the last reply (#372): his own words, and not a
# record — what the tools did is, and a line said last turn is never a fact to
# repeat. The narrator is Glitch, so to him it is what *he* said.
NARRATOR_REPLY_LABEL = "What you said then (your words, not a record)"
PLANNER_REPLY_LABEL = "Glitch said then (his words, not a record)"


@dataclass(frozen=True)
class Recall:
    """What came before this turn, as data for a model phase (#372), in the
    three parts code keeps: the game's record (`ledger.render_record`), the
    player's requests in their own words, and the last exchange. Each phase
    renders it for itself (`render`), because the last reply is Glitch's own
    words to the narrator and his words to the planner. `cut` is set when the
    player spoke over that reply (#575), and told under it."""

    record: tuple[str, ...] = ()
    requests: tuple[str, ...] = ()
    last: tuple[str, str] | None = None
    cut: Cut | None = None

    @classmethod
    def of(cls, messages: list[dict[str, str]], record: Sequence[str]) -> "Recall":
        return cls(
            tuple(record), tuple(player_requests(messages)), last_exchange(messages)
        )

    def with_cut(self, cut: Cut | None) -> "Recall":
        """The same, with the last reply cut off where `cut` says."""
        return replace(self, cut=cut)

    def render(self, reply_label: str) -> str:
        """The three parts under their labels, empty ones left out; "" when
        there is nothing before this turn."""
        parts = []
        if self.record:
            parts.append(
                "The game's record, kept by the app (what happened earlier in "
                "this game besides the moves themselves):\n"
                + "\n".join(f"- {line}" for line in self.record)
            )
        if self.requests:
            parts.append(
                "What the player asked for earlier, in their own words, oldest "
                "first:\n"
                + "\n".join(
                    f"- {r}" if r.startswith("(") else f'- "{r}"' for r in self.requests
                )
            )
        if self.last is not None:
            said, reply = (
                _truncate(" ".join(t.split()), LAST_EXCHANGE_CHARS) for t in self.last
            )
            line = f'{reply_label}: "{reply}"' if reply else f"{reply_label}: nothing."
            if reply and self.cut is not None:
                line += "\n" + cut_off_line(self.last[1], self.cut)
            parts.append(f'The last exchange:\nThe player said: "{said}"\n' + line)
        return "\n\n".join(parts)
