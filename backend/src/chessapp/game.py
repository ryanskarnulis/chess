"""Deterministic game core: python-chess owns board truth.

The agent layer never touches `chess.Board` directly — it goes through
`GameSession`, which accepts or rejects moves and reports state.
"""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import chess
import chess.pgn

from chessapp import move_parts

_COLOR_NAMES = {chess.WHITE: "white", chess.BLACK: "black"}

# How many `alternatives` a rejected move comes back with. A cap, because the
# fallback branch is "everything legal here" and a midgame position has forty of
# them — this is a suggestion list, not the complete set, and it is named
# `alternatives` rather than `legal_moves` so nothing reads it as one.
ALTERNATIVES_MAX = 8

_SQUARE = re.compile(r"[a-h][1-8]")
_SAN_PIECE = re.compile(r"^[KQRBN]")

# Pawn values, the conventional ones, for counting who is ahead. The king is
# never off the board, so it has no value here.
_PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}

# The order `piece_placement` names piece types in — the order a player reads a
# position out loud, king first. Spelled out rather than taken from
# python-chess's own enum, which runs pawn-first and would open every spoken
# description with the pawn structure.
_PLACEMENT_ORDER = (
    chess.KING,
    chess.QUEEN,
    chess.ROOK,
    chess.BISHOP,
    chess.KNIGHT,
    chess.PAWN,
)

_TERMINATION_NAMES = {
    chess.Termination.CHECKMATE: "checkmate",
    chess.Termination.STALEMATE: "stalemate",
    chess.Termination.INSUFFICIENT_MATERIAL: "insufficient_material",
    chess.Termination.SEVENTYFIVE_MOVES: "seventyfive_moves",
    chess.Termination.FIVEFOLD_REPETITION: "fivefold_repetition",
    chess.Termination.THREEFOLD_REPETITION: "threefold_repetition",
    chess.Termination.FIFTY_MOVES: "fifty_moves",
}

# The draws a player *claims* rather than getting automatically, in the order
# python-chess's own `outcome(claim_draw=True)` resolves them — so the first name
# `claimable_draws()` reports is the termination a claim would actually produce.
_DRAW_CLAIM_RULES = (
    ("fifty_moves", chess.Board.can_claim_fifty_moves),
    ("threefold_repetition", chess.Board.can_claim_threefold_repetition),
)


@dataclass(frozen=True)
class MoveResult:
    """Outcome of a move submission. `legal` is the engine's final word.

    `capture` (the symbol of the piece the move took, or None) and `check`
    (whether it left the opponent in check) are here because the observe beat
    between the player's move and the engine's reply narrates a verified move,
    and those are the two facts a reaction is made of. They are board truth, so
    the session derives them at move time — the caller never re-reads the board
    to work out what just happened, and the model is never asked.

    `alternatives` is the same idea applied to a *rejection* (audit item 14):
    legal moves that plausibly answer what was asked for, so the agent can
    correct without a second round trip spent asking what is legal. Empty on a
    move that landed, and on one refused because the game is already over —
    there is no alternative to a finished game.

    `correctable` says what kind of alternatives they are (#370). True when
    they are the same piece to the same square the request named, so one of
    them *is* the move asked for, spelled out (an ambiguous "Nd2", a wrong
    origin): resubmitting it plays what the player said. False when they are
    only the nearest thing the position offers: a move no piece can make has
    no correct spelling, and playing an alternative in its place would be a
    move the player never asked for.
    """

    legal: bool
    san: str | None = None
    uci: str | None = None
    game_over: bool = False
    reason: str | None = None
    capture: str | None = None
    check: bool = False
    alternatives: tuple[str, ...] = ()
    correctable: bool = False


@dataclass(frozen=True)
class UndoResult:
    """Outcome of a takeback request. `undone` is SAN, in pop order."""

    ok: bool
    undone: tuple[str, ...] = ()
    reason: str | None = None


@dataclass(frozen=True)
class Outcome:
    termination: str
    winner: str | None
    result: str


def _validate_player_color(color: str) -> str:
    if color not in _COLOR_NAMES.values():
        raise ValueError(f"invalid player color: {color!r}")
    return color


def _validate_started(value: Any) -> str | None:
    """The start date off a save file, or None for one written before games
    recorded it. Checked like every other loaded field: a `Date` header is
    written straight into the PGN a player hands to a viewer, so a string that
    is not a date has no business reaching one."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"invalid started date: {value!r}")
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"invalid started date: {value!r}") from exc
    return value


_GAME_ID = re.compile(r"[0-9a-f]{32}")

# The settings that make up the engine's strength (`tools.Settings`: exactly one
# is set), and the type each must have. What `note_difficulty` records and a
# save carries; nothing else in a settings snapshot is strength.
_DIFFICULTY_FIELDS = {"tier": str, "skill_level": int, "elo": int}


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _validate_last_move_at(value: Any) -> str | None:
    """When the last move was played, off a save file: an ISO 8601 time with a
    zone, or None for a save written before games recorded it."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"invalid last_move_at: {value!r}")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"invalid last_move_at: {value!r}") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"last_move_at has no time zone: {value!r}")
    return value


def _validate_notes(value: Any, plies: int) -> dict[int, str]:
    """The move notes off a save file: `{ply index: text}`, each index a move
    the save holds. Absent (a save from before notes) is none."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"invalid notes: {value!r}")
    notes: dict[int, str] = {}
    for key, text in value.items():
        if not (isinstance(key, str) and key.isdigit() and isinstance(text, str)):
            raise ValueError(f"invalid note {key!r}: {text!r}")
        if int(key) >= plies:
            raise ValueError(f"note {key} is on a move the save does not hold")
        notes[int(key)] = text
    return notes


def _validate_difficulty(value: Any) -> dict[str, Any] | None:
    """The difficulty off a save file, or None for a game the engine has not
    moved in or a save written before games recorded one. Checked like
    `started`: it names the opponent in the PGN, so a value the app could never
    have written does not reach a viewer."""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != set(_DIFFICULTY_FIELDS):
        raise ValueError(f"invalid difficulty: {value!r}")
    for name, kind in _DIFFICULTY_FIELDS.items():
        # `type is`, not isinstance: bool is an int subclass, and `true` is
        # not a skill level.
        if value[name] is not None and type(value[name]) is not kind:
            raise ValueError(f"invalid difficulty {name}: {value[name]!r}")
    return dict(value)


def _new_game_id() -> str:
    return uuid4().hex


class GameSession:
    """One chess game. Moves come in as SAN or UCI strings; the board decides."""

    def __init__(self, fen: str | None = None, player_color: str = "white"):
        self._board = chess.Board(fen) if fen is not None else chess.Board()
        self._resigned: chess.Color | None = None
        # Whether a claimable draw was claimed. Session-level like `_resigned`:
        # a board knows a claim is *available*, never that anybody made it.
        self._draw_claimed = False
        # Whether the two sides agreed a draw (`agree_draw`). Session-level for
        # the same reason: agreement is not a property of any position.
        self._draw_agreed = False
        self._player_color = _validate_player_color(player_color)
        self._started: str | None = date.today().isoformat()
        self._revision = 0
        self._game_id = _new_game_id()
        self._difficulty: dict[str, Any] | None = None
        # Notes on single moves, by ply index (0 = the first move in this
        # session), written as that move's comment in the PGN. Session state:
        # a board holds moves, never why one was played (#473: a fallback
        # move Glitch did not choose).
        self._notes: dict[int, str] = {}
        # When the last move was played, UTC ISO 8601 (#547): how old a game
        # left on the board is. None until a move is played, and for a game
        # saved before games recorded it.
        self._last_move_at: str | None = None

    @property
    def started(self) -> str | None:
        """The local date this game began, ISO (`"2026-09-04"`), or None for a
        save written before games recorded one.

        Session state like `_resigned`: a board holds a position, never the day
        somebody sat down at it, and PGN's `Date` tag wants exactly that day.
        Set at construction — a session rooted on a mid-game FEN is still a game
        starting now — and again by `new_game`, because that is a different
        game and dating it by the last one would be wrong on any board left up
        overnight.
        """
        return self._started

    @property
    def last_move_at(self) -> str | None:
        """When the last move on the board was played (either side), as UTC ISO
        8601 to the second, or None: no move yet, or a game saved before games
        recorded it. A takeback leaves it alone; a new game clears it."""
        return self._last_move_at

    @property
    def game_id(self) -> str:
        """Which game this is: minted with the session, again by `new_game`,
        and again by `renew_game_id` when a save is resumed (#291).

        The board version says *which board*; this says *which game*, and the
        two answer different questions for a client acting on the board. A
        version is only comparable within one run of the app and is bumped by
        every move, so a client that wants "act on the game I was playing,
        or not at all" — across a new game, a resume, or a restart that
        restored the board — holds this instead. Survives serialization, so a
        restored checkpoint is the same game it was before the restart.
        """
        return self._game_id

    @property
    def difficulty(self) -> dict[str, Any] | None:
        """The strength the engine played this game at, as the settings spell
        it (`tier`, `skill_level`, `elo`, one of them set), or None while the
        engine has not moved — and for a save written before games recorded it.

        Session state like `started`: a setting is overwritten by the next
        one, so the difficulty in force when the PGN is exported says nothing
        about the game that was played (#460). Recorded at the engine's first
        move (`note_difficulty`), which is also the rule for a game played at
        several: the strength the opponent sat down at names it, and turning
        it up or down later does not rename it after the fact.
        """
        return dict(self._difficulty) if self._difficulty is not None else None

    def note_difficulty(self, settings: Mapping[str, Any]) -> None:
        """Record the strength the engine just moved at, if the game has none
        yet. `settings` is a settings snapshot; only its strength is kept.

        Called by what plays the engine's moves (`TurnCoordinator`), after
        each one; a no-op until the engine has a move on the board, so a call
        made before it moves cannot claim a strength it never played at. Not a
        revision: no board truth changes.
        """
        if self._difficulty is not None or not self._engine_has_moved():
            return
        self._difficulty = _validate_difficulty(
            {name: settings.get(name) for name in _DIFFICULTY_FIELDS}
        )

    def _engine_has_moved(self) -> bool:
        """Whether a move by the engine's side is on the stack. Two plies
        always hold one; a lone ply is the engine's when the root position had
        the engine's side to move."""
        plies = len(self._board.move_stack)
        if plies >= 2:
            return True
        root_turn = _COLOR_NAMES[self._board.root().turn]
        return plies == 1 and root_turn != self._player_color

    def note_last_move(self, text: str) -> None:
        """Attach `text` to the last move played, as its PGN comment. Not a
        revision: no board truth changes. Taken back with the move."""
        if not self._board.move_stack:
            raise ValueError("no move to note")
        self._notes[len(self._board.move_stack) - 1] = text

    @property
    def move_notes(self) -> dict[int, str]:
        """The notes on moves still on the board, by ply index."""
        return dict(self._notes)

    def renew_game_id(self) -> None:
        """Make this a new game as far as identity goes, board untouched.

        For a session rebuilt from a *named save*: resuming one twice gives two
        games that diverge from the same position, and a client holding the
        first one's id must not be able to act on the second."""
        self._game_id = _new_game_id()

    @property
    def revision(self) -> int:
        """How many times this session's board truth has changed, from 0.

        The chokepoint the shared context's board version is built on: every
        mutating method here bumps it, and only after the mutation actually
        happened — an illegal move, a takeback of more plies than were played,
        a resignation of a finished game all leave it where it was, because
        nothing changed. Reads never touch it.

        It counts *mutations*, not plies: a full exchange is two, an undo of two
        plies is one. Nobody outside compares it to a move count — what a client
        needs is only whether the number it holds is still the current one.
        """
        return self._revision

    @property
    def turn(self) -> str:
        return _COLOR_NAMES[self._board.turn]

    @property
    def player_color(self) -> str:
        """Which side the human plays; the engine owns the other. Session
        state (not board truth): it decides orientation and who the opening
        move belongs to, never legality."""
        return self._player_color

    @property
    def fullmove_number(self) -> int:
        """The move number a score sheet would write. The board's own count, so
        a session rooted on a mid-game FEN reports the number that FEN carried
        instead of restarting at 1."""
        return self._board.fullmove_number

    @property
    def plies(self) -> int:
        """Half-moves played *in this session*, from 0.

        Not the move number doubled: the two answer different questions on a
        board rebuilt from a FEN, where the number came in with the position
        and nothing has been played on it since.
        """
        return len(self._board.move_stack)

    def fen(self) -> str:
        return self._board.fen()

    def new_game(self, player_color: str | None = None) -> None:
        """Reset the board. `player_color` reassigns the human's side;
        None keeps the current assignment."""
        if player_color is not None:
            player_color = _validate_player_color(player_color)
        self._board.reset()
        self._resigned = None
        self._draw_claimed = False
        self._draw_agreed = False
        self._started = date.today().isoformat()
        if player_color is not None:
            self._player_color = player_color
        self._game_id = _new_game_id()
        self._difficulty = None
        self._notes = {}
        self._last_move_at = None
        self._revision += 1

    def resign(self, color: str | None = None) -> Outcome:
        """Record a resignation. Defaults to the side to move.

        Boards don't model resignation, so it's session-level state folded
        into `outcome()` / `is_game_over()`.
        """
        if self.is_game_over():
            raise ValueError("cannot resign: game is already over")
        if color is None:
            resigner = self._board.turn
        else:
            by_name = {name: c for c, name in _COLOR_NAMES.items()}
            if color not in by_name:
                raise ValueError(f"invalid color: {color!r}")
            resigner = by_name[color]
        self._resigned = resigner
        self._revision += 1
        return self.outcome()

    def claimable_draws(self) -> tuple[str, ...]:
        """The draw rules the side to move may claim right now.

        python-chess's answer, whole: `can_claim_fifty_moves` and
        `can_claim_threefold_repetition` are the rules, and their semantics
        include the part a hand-rolled count would miss — a claim is available as
        soon as a legal move *would* complete the repetition or the count, not
        only once it has. Nothing here re-derives a chess rule.

        Empty on a finished game, like `legal_moves()`: there is nothing left to
        claim, including once the draw itself has been claimed.
        """
        if self.is_game_over():
            return ()
        return tuple(
            name for name, claimable in _DRAW_CLAIM_RULES if claimable(self._board)
        )

    def claim_draw(self) -> Outcome:
        """Claim an available draw. Refuses when there is nothing to claim.

        Which rule the claim lands under is not the caller's choice and not a
        second implementation of the rules: `outcome()` asks the board with
        `claim_draw=True` and reports whatever python-chess resolves it to, in
        the same precedence order `claimable_draws()` lists.

        Boards don't model *claiming*, only claimability, so — exactly like
        resignation — the fact lives here and folds into `outcome()` /
        `is_game_over()`. A refusal leaves the session untouched, revision
        included.
        """
        if self.is_game_over():
            raise ValueError("cannot claim a draw: game is already over")
        if not self.claimable_draws():
            raise ValueError("cannot claim a draw: no draw is available to claim")
        self._draw_claimed = True
        self._revision += 1
        return self.outcome()

    def agree_draw(self) -> Outcome:
        """Record a draw by agreement. Refuses on a finished game.

        The third session-level ending beside `resign` and `claim_draw`, and
        the one with no board predicate at all: a claim is *available* on a
        position, a resignation is *by* a side, but agreement is a fact about
        the two players and nothing on the board can hold it. Whether the
        engine's side agrees is not decided here — `chessapp.draw_offer` owns
        that rule; this only records that it did. A refusal leaves the session
        untouched, revision included.
        """
        if self.is_game_over():
            raise ValueError("cannot agree a draw: game is already over")
        self._draw_agreed = True
        self._revision += 1
        return self.outcome()

    def submit_move(self, move_str: str) -> MoveResult:
        if self.is_game_over():
            return MoveResult(legal=False, game_over=True, reason="game is over")

        move = self._parse(move_str)
        if move is None or move not in self._board.legal_moves:
            return self._reject(move_str)

        san = self._board.san(move)
        capture = self._captured_symbol(move)
        self._board.push(move)
        self._last_move_at = _utcnow().isoformat(timespec="seconds")
        self._revision += 1
        return MoveResult(
            legal=True,
            san=san,
            uci=move.uci(),
            game_over=self._board.is_game_over(),
            capture=capture,
            check=self._board.is_check(),
        )

    def _captured_symbol(self, move: chess.Move) -> str | None:
        """The symbol of the piece `move` takes, or None for a quiet move.
        Read before the push, and en-passant-aware: there the captured pawn is
        not on the destination square (the same rule `captured_pieces` replays).
        """
        if not self._board.is_capture(move):
            return None
        if self._board.is_en_passant(move):
            return chess.piece_symbol(chess.PAWN)
        piece = self._board.piece_at(move.to_square)
        return chess.piece_symbol(piece.piece_type) if piece is not None else None

    def export_pgn(self, headers: Mapping[str, str] | None = None) -> str:
        """The game so far as PGN. Result reflects the session-level endings
        (resignation, a claimed draw) too, since it comes off `outcome()`.

        A finished game also says how it ended in `Termination` (#460), in the
        standard's own vocabulary, which viewers and lichess read: every ending
        a game here can have — mate, stalemate, resignation, agreement, a
        claimed or automatic draw — is "Normal". The standard's other values
        are time forfeit, adjudication, abandonment and the like, and nothing
        here ends a game that way. Which normal ending it was, the final
        position and `Result` say. A game still going gets no tag.

        `headers` are who played, where and when — facts the core cannot know,
        so the caller composes them (`tools.pgn_headers`) and this only writes
        them down. Applied before `Result` and `Termination` so nothing a
        caller passes can overwrite the headers that are board truth. Omitted,
        the export is exactly what it always was: python-chess's `?`
        placeholders, which is what an offline export and the older tests get.
        """
        game = chess.pgn.Game.from_board(self._board)
        if self._notes:
            for ply, node in enumerate(game.mainline()):
                if ply in self._notes:
                    node.comments = [self._notes[ply]]
        for tag, value in (headers or {}).items():
            game.headers[tag] = value
        outcome = self.outcome()
        game.headers["Result"] = outcome.result if outcome is not None else "*"
        if outcome is not None:
            game.headers["Termination"] = "Normal"
        return str(game)

    def to_dict(self) -> dict[str, Any]:
        """Serialized form: root FEN + UCI moves + the two session-level endings
        (resignation, a claimed draw), plus the player's color and the date the
        game began, its `game_id` and the `difficulty` it was played at.
        Everything past the first three is additive — older readers ignore
        them, and older saves that lack them load at the defaults those games
        were played under (no recorded difficulty)."""
        resigned = self._resigned
        return {
            "version": 1,
            "root_fen": self._board.root().fen(),
            "moves": [move.uci() for move in self._board.move_stack],
            "resigned": _COLOR_NAMES[resigned] if resigned is not None else None,
            "player_color": self._player_color,
            "draw_claimed": self._draw_claimed,
            "draw_agreed": self._draw_agreed,
            "started": self._started,
            "game_id": self._game_id,
            "difficulty": self._difficulty,
            # JSON keys are strings; ply indexes read back as ints.
            "notes": {str(ply): text for ply, text in sorted(self._notes.items())},
            "last_move_at": self._last_move_at,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "GameSession":
        """Rebuild a session by replaying moves through the legality gate,
        so a corrupted file can never produce an inconsistent board."""
        if not isinstance(data, dict):
            raise ValueError("save data must be an object")
        version = data.get("version")
        # bool is an int subclass, so equality alone would accept `true` as
        # version 1 even though it is the wrong serialized shape.
        if type(version) is not int or version != 1:
            raise ValueError(f"unsupported save version: {version!r}")
        missing = {"root_fen", "moves", "resigned"} - data.keys()
        if missing:
            raise ValueError(f"save data missing keys: {sorted(missing)}")

        root_fen = data["root_fen"]
        moves = data["moves"]
        resigned = data["resigned"]
        player_color = data.get("player_color", "white")
        draw_claimed = data.get("draw_claimed", False)
        if not isinstance(draw_claimed, bool):
            raise ValueError(f"invalid draw_claimed flag: {draw_claimed!r}")
        draw_agreed = data.get("draw_agreed", False)
        if not isinstance(draw_agreed, bool):
            raise ValueError(f"invalid draw_agreed flag: {draw_agreed!r}")
        if not isinstance(root_fen, str):
            raise ValueError("save data root_fen must be a string")
        if not isinstance(moves, list):
            raise ValueError("save data moves must be a list")
        if not all(isinstance(move, str) for move in moves):
            raise ValueError("save data moves must contain only strings")
        if resigned is not None and resigned not in _COLOR_NAMES.values():
            raise ValueError(f"invalid resigned color: {resigned!r}")
        _validate_player_color(player_color)
        started = _validate_started(data.get("started"))
        difficulty = _validate_difficulty(data.get("difficulty"))
        notes = _validate_notes(data.get("notes"), len(moves))
        last_move_at = _validate_last_move_at(data.get("last_move_at"))
        game_id = data.get("game_id")
        if game_id is not None and not (
            isinstance(game_id, str) and _GAME_ID.fullmatch(game_id)
        ):
            raise ValueError(f"invalid game_id: {game_id!r}")

        # Saves that predate the player-color field default to white — the
        # implicit assignment those games were played under.
        session = cls(fen=root_fen, player_color=player_color)
        # A resumed game keeps the day it was played, not the day it was
        # reopened; one saved before games recorded a date has none, and the
        # PGN says so rather than claiming today.
        session._started = started
        # A save written before games had an identity keeps the fresh one the
        # constructor minted.
        if game_id is not None:
            session._game_id = game_id
        for uci in moves:
            result = session.submit_move(uci)
            if not result.legal:
                raise ValueError(f"save data contains illegal move: {uci!r}")
        if resigned is not None:
            session.resign(resigned)
        if draw_claimed:
            # Through the same validation a live claim goes through, for the same
            # reason the moves are replayed rather than trusted: a file claiming a
            # draw the position does not support must not produce a drawn board.
            session.claim_draw()
        if draw_agreed:
            # The same refusal a live agreement gets on a finished game: a file
            # carrying both a checkmate and an agreement is not a game that was
            # played.
            session.agree_draw()
        # The strength the game was played at, not the one in force when it
        # is reopened. A save from before games recorded it has none, and the
        # engine's next move records the strength it plays at.
        session._difficulty = difficulty
        session._notes = notes
        # When the game was last played, not when it was replayed just now.
        session._last_move_at = last_move_at
        return session

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "GameSession":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def undo_refusal(self, plies: int) -> str | None:
        """Why `undo(plies)` would be refused, or None when it would run.

        Asked on its own by the deep-undo gate (#543), which must not arm a
        question whose yes would then fail on the board.
        """
        if self._resigned is not None:
            return "cannot undo: game ended by resignation"
        if self._draw_claimed:
            # Same rule, same reason: the claim was about *this* position, and
            # popping plies out from under it would leave a game over by a claim
            # the board no longer supports.
            return "cannot undo: game ended by a claimed draw"
        if self._draw_agreed:
            return "cannot undo: game ended by agreement"
        available = len(self._board.move_stack)
        if plies < 1:
            return "plies must be at least 1"
        if plies > available:
            return f"cannot undo {plies} plies: only {available} played"
        return None

    def undo(self, plies: int = 1) -> UndoResult:
        """Take back the last `plies` half-moves.

        The core pops exactly what it's asked to; pairing policy for
        vs-engine takebacks (plies=2) belongs to the caller.
        """
        reason = self.undo_refusal(plies)
        if reason is not None:
            return UndoResult(ok=False, reason=reason)
        undone = tuple(reversed(self.move_history()[-plies:]))
        for _ in range(plies):
            self._board.pop()
        left = len(self._board.move_stack)
        self._notes = {ply: text for ply, text in self._notes.items() if ply < left}
        # Every engine move taken back: what is left was not played at any
        # strength, and the engine's next move records the one it plays at.
        if not self._engine_has_moved():
            self._difficulty = None
        self._revision += 1
        return UndoResult(ok=True, undone=undone)

    def legal_moves(self) -> list[str]:
        """Legal moves in the current position, in SAN. Empty once the game
        is over — including session-level terminations like resignation."""
        if self.is_game_over():
            return []
        return [self._board.san(move) for move in self._board.legal_moves]

    def moves_fitting(
        self,
        piece: str | None = None,
        which: str | None = None,
        to: str | None = None,
        takes: str | None = None,
        castle: bool = False,
    ) -> list[str]:
        """The legal moves, in SAN, of a move described by its parts
        (`move_parts.fits`): the piece, which one, where to, what it
        takes, whether it castles. Raises
        `move_parts.PartsError` for an argument that is not a board term.
        Empty once the game is over, as `legal_moves` is."""
        if self.is_game_over():
            return []
        return move_parts.fits(self._board, piece, which, to, takes, castle)

    def legal_captures(self) -> dict[str, str]:
        """What each legal capturing move takes, by SAN: `{"exd5": "pawn"}`.

        SAN says *that* a move captures and never what — `exd5` takes whatever
        stands on d5 — and the board is the only thing that knows. The agent is
        handed this beside `legal_moves` because a capture asked for by its
        victim ("take the pawn") is otherwise unanswerable from the list alone:
        on move 1 it came back "which pawn?" for a board with nothing to take
        (2026-09-04 walkthrough). En passant names the pawn it takes, like
        `captured_pieces`. Empty once the game is over, like `legal_moves`.
        """
        if self.is_game_over():
            return {}
        captures: dict[str, str] = {}
        for move in self._board.legal_moves:
            symbol = self._captured_symbol(move)
            if symbol is not None:
                captures[self._board.san(move)] = chess.piece_name(
                    chess.PIECE_SYMBOLS.index(symbol)
                )
        return captures

    def castling_options(self) -> dict[str, str]:
        """Each castle the side to move could ask for, by side: its SAN when
        it is legal, otherwise why not, from the board.

        `{"kingside": "the bishop on f1 is in the way", "queenside": "O-O-O"}`.
        A FEN's castling field says what may still happen *some day*, and
        `legal_moves` only what may happen now; with `KQkq` in one and no
        castle in the other, gemma-4-26b-a4b spent its whole 4,096-token
        planner budget asking itself why (#440). The reason is the board's,
        stated the way the rule is: no rights left, in check, a piece between
        king and rook, or a square the king crosses or lands on attacked.
        Empty once the game is over, like `legal_moves`.
        """
        if self.is_game_over():
            return {}
        board = self._board
        color = board.turn
        king = board.king(color)
        rank = 0 if color == chess.WHITE else 7
        options: dict[str, str] = {}
        for side, rook_file, path_files in (
            ("kingside", 7, (5, 6)),
            ("queenside", 0, (3, 2)),
        ):
            rook = chess.square(rook_file, rank)
            has_rights = (
                board.has_kingside_castling_rights(color)
                if side == "kingside"
                else board.has_queenside_castling_rights(color)
            )
            castle = next(
                (
                    move
                    for move in board.legal_moves
                    if (
                        board.is_kingside_castling(move)
                        if side == "kingside"
                        else board.is_queenside_castling(move)
                    )
                ),
                None,
            )
            if castle is not None:
                options[side] = board.san(castle)
            elif not has_rights or king is None:
                options[side] = "no longer allowed: the king or that rook has moved"
            elif board.is_check():
                options[side] = "not while in check"
            elif blockers := [
                square
                for square in chess.SquareSet(chess.between(king, rook))
                if board.piece_at(square) is not None
            ]:
                pieces = [
                    f"the {chess.piece_name(board.piece_type_at(square))} on "
                    f"{chess.square_name(square)}"
                    for square in blockers
                ]
                named = (
                    pieces[0]
                    if len(pieces) == 1
                    else f"{', '.join(pieces[:-1])} and {pieces[-1]}"
                )
                verb = "is" if len(pieces) == 1 else "are"
                options[side] = f"{named} {verb} in the way"
            else:
                attacked = [
                    chess.square_name(chess.square(file, rank))
                    for file in path_files
                    if board.is_attacked_by(not color, chess.square(file, rank))
                ]
                options[side] = (
                    f"the king would cross or land on {', '.join(attacked)}, "
                    "which is attacked"
                    if attacked
                    else "not legal now"
                )
        return options

    def legal_destinations(self) -> dict[str, list[str]]:
        """Legal moves grouped by origin square, in coordinate form
        (`"e2": ["e3", "e4"]`), for a board UI's move hints. Empty once the
        game is over. python-chess stays the sole source of move truth — the
        frontend renders these, it never generates them.
        """
        if self.is_game_over():
            return {}
        dests: dict[str, list[str]] = {}
        for move in self._board.legal_moves:
            origin = chess.square_name(move.from_square)
            target = chess.square_name(move.to_square)
            # A promotion yields four moves to the same square; list it once.
            targets = dests.setdefault(origin, [])
            if target not in targets:
                targets.append(target)
        return dests

    def move_history(self) -> list[str]:
        """Moves played so far, in SAN, derived from the board's move stack."""
        board = self._board.root()
        sans = []
        for move in self._board.move_stack:
            sans.append(board.san(move))
            board.push(move)
        return sans

    def ply_labels(self) -> list[tuple[int, str]]:
        """Each ply played, as a score sheet labels it: `(move number, color)`.

        Read off the root board rather than assumed from parity, for the reason
        `move_history_by_color` replays: a session rooted on a mid-game FEN
        starts at that FEN's move number and can start with Black to move. This
        is what lets a takeback be asked for in the player's terms — "my last
        three moves", "back to before move 23" — and turned into plies by code.
        """
        root = self._board.root()
        offset = 1 if root.turn == chess.BLACK else 0
        return [
            (
                root.fullmove_number + (index + offset) // 2,
                "white" if (index + offset) % 2 == 0 else "black",
            )
            for index in range(len(self._board.move_stack))
        ]

    def move_history_by_color(self) -> dict[str, list[str]]:
        """The moves each color played, in order — `move_history()` split by
        whose turn it was.

        `captured_pieces()`'s sibling, and derived the same way: by replaying
        the stack, so the side is the board's answer and not an index's parity.
        A session rebuilt from a FEN can start with Black to move, and assuming
        White moved first would credit every move to the wrong player.

        Who played a move is a fact speech accuracy reads — commentary that
        credits a move to a side ("I played Nf3") has to name the side that
        really played it.
        """
        by_color: dict[str, list[str]] = {"white": [], "black": []}
        board = self._board.root()
        for move in self._board.move_stack:
            by_color[_COLOR_NAMES[board.turn]].append(board.san(move))
            board.push(move)
        return by_color

    def position_fens(self) -> list[str]:
        """FEN of every position reached, root first, current last — one per
        ply plus the root. Derived by replaying the move stack, like
        `move_history()`, so the board stays the sole source of truth."""
        board = self._board.root()
        fens = [board.fen()]
        for move in self._board.move_stack:
            board.push(move)
            fens.append(board.fen())
        return fens

    def captured_pieces(self) -> dict[str, list[str]]:
        """Piece symbols each color has captured, in capture order.

        Derived by replaying the move stack — never tracked separately.
        """
        board = self._board.root()
        captured: dict[str, list[str]] = {"white": [], "black": []}
        for move in self._board.move_stack:
            if board.is_capture(move):
                if board.is_en_passant(move):
                    symbol = chess.PAWN
                else:
                    symbol = board.piece_at(move.to_square).piece_type
                captured[_COLOR_NAMES[board.turn]].append(chess.piece_symbol(symbol))
            board.push(move)
        return captured

    def material_balance(self) -> int:
        """The player's material advantage in pawns — positive when ahead.

        Counted off the board rather than from `captured_pieces()`, because a
        promotion adds material nobody captured: the count has to be what is
        standing there, not the history of what left.
        """
        totals = {chess.WHITE: 0, chess.BLACK: 0}
        for piece_type, value in _PIECE_VALUES.items():
            for color in (chess.WHITE, chess.BLACK):
                totals[color] += value * len(self._board.pieces(piece_type, color))
        player = self.player_color == "white"
        return totals[player] - totals[not player]

    def material_profile(self) -> dict[str, Any]:
        """The material facts a draw offer is judged on, off the board:
        whether any queen stands on it, each side's non-pawn material in pawns
        (`_PIECE_VALUES`, so a promoted queen counts as the queen it is), and
        `material_balance()` for the player. Reported whole so the caller's
        rule (`chessapp.draw_offer`) reads facts and holds no chess of its own.
        """
        non_pawn = {}
        for color, name in _COLOR_NAMES.items():
            non_pawn[name] = sum(
                value * len(self._board.pieces(piece_type, color))
                for piece_type, value in _PIECE_VALUES.items()
                if piece_type != chess.PAWN
            )
        return {
            "queens": bool(self._board.pieces(chess.QUEEN, chess.WHITE))
            or bool(self._board.pieces(chess.QUEEN, chess.BLACK)),
            "non_pawn": non_pawn,
            "balance": self.material_balance(),
        }

    def piece_placement(self) -> dict[str, dict[str, list[str]]]:
        """Where each side's pieces stand: `{"white": {"king": ["e1"], ...}}`.

        Read off the board like `material_balance`, and for the same reason: a
        promoted pawn is a queen standing on the board, whatever the move list
        calls it.

        Ordering is part of the answer, because the consumer is prose
        (`tools.describe_position` composes a sentence out of this): types come
        in reading order (`_PLACEMENT_ORDER`) and squares in name order, so the
        same position always reads the same way. A type a side has none of is
        absent rather than an empty list — there is nothing to say about it.
        """
        placement: dict[str, dict[str, list[str]]] = {}
        for color, color_name in _COLOR_NAMES.items():
            by_type: dict[str, list[str]] = {}
            for piece_type in _PLACEMENT_ORDER:
                squares = sorted(
                    chess.square_name(square)
                    for square in self._board.pieces(piece_type, color)
                )
                if squares:
                    by_type[chess.piece_name(piece_type)] = squares
            placement[color_name] = by_type
        return placement

    def castling_status(self) -> dict[str, dict[str, Any]]:
        """Whether each side has castled, and what it may still do:
        `{"white": {"castled": "kingside"|"queenside"|None, "rights": [...]}}`.

        Two facts, and a board holds only the second. That a king already went
        is history, so it is replayed off the move stack the way
        `captured_pieces` is — and asked of the position *before* each push,
        which is the only board that can still recognize the move as a
        castling. The rights are the current board's own answer, so nothing
        here re-derives the rule about a rook that has moved.
        """
        castled: dict[str, str | None] = {name: None for name in _COLOR_NAMES.values()}
        board = self._board.root()
        for move in self._board.move_stack:
            mover = _COLOR_NAMES[board.turn]
            if board.is_kingside_castling(move):
                castled[mover] = "kingside"
            elif board.is_queenside_castling(move):
                castled[mover] = "queenside"
            board.push(move)
        status: dict[str, dict[str, Any]] = {}
        for color, color_name in _COLOR_NAMES.items():
            rights = []
            if self._board.has_kingside_castling_rights(color):
                rights.append("kingside")
            if self._board.has_queenside_castling_rights(color):
                rights.append("queenside")
            status[color_name] = {"castled": castled[color_name], "rights": rights}
        return status

    def _parse(self, move_str: str) -> chess.Move | None:
        try:
            return self._board.parse_san(move_str)
        except ValueError:
            pass
        try:
            return chess.Move.from_uci(move_str)
        except ValueError:
            return None

    def _reject(self, move_str: str) -> MoveResult:
        """A refused move, with the legal moves that answer what was asked.

        Two rejections, told apart because the fix differs: an *ambiguous* move
        names something real that more than one piece can do ("Nd2" with both
        knights in range), and the alternatives are the disambiguated forms —
        the answer is one of them. An *illegal* one names something no piece can
        do, and the alternatives are the nearest thing the position offers.

        Both come from `move_alternatives`, which needs no ambiguity check of
        its own: the moves matching a square and a piece type *are* the
        candidates a SAN ambiguity is between.
        """
        ambiguous = False
        try:
            self._board.parse_san(move_str)
        except chess.AmbiguousMoveError:
            ambiguous = True
        except ValueError:
            pass
        reason = (
            f"ambiguous move: {move_str} — more than one piece can play it"
            if ambiguous
            else f"illegal move: {move_str}"
        )
        alternatives, correctable = self._alternatives(move_str)
        return MoveResult(
            legal=False,
            reason=reason,
            alternatives=tuple(alternatives),
            correctable=ambiguous or correctable,
        )

    def move_alternatives(self, move_str: str) -> list[str]:
        """Legal moves (SAN) that plausibly answer `move_str`.

        Board truth, so it lives here rather than in the tool that reports it.
        The request is read for the two things a chess move string always
        carries — a destination square and, when it says so, a piece type — and
        the position is filtered by whichever of them it gave:

        - moves to the named square, narrowed to the named piece if both are
          known (this is the branch that turns "Nd2" into `Nbd2`/`Nfd2`);
        - failing that, every move by the named piece ("Qh4" with the queen
          walled in offers the queen nothing, so the whole request was wrong);
        - failing that, whatever the position allows, capped.

        Capped throughout (`ALTERNATIVES_MAX`) — see the constant. Empty once
        the game is over, because `legal_moves` is.
        """
        return self._alternatives(move_str)[0]

    def _alternatives(self, move_str: str) -> tuple[list[str], bool]:
        """`move_alternatives`, and whether they came from the first tier —
        the named piece to the named square — which is what makes a rejection
        `correctable` (`MoveResult`)."""
        legal = self.legal_moves()
        if not legal:
            return [], False
        squares = _SQUARE.findall(move_str)
        destination = squares[-1] if squares else None
        piece = self._requested_piece(move_str, squares)

        def matching(*, by_square: bool, by_piece: bool) -> list[str]:
            picked = []
            for move in self._board.legal_moves:
                if by_square and chess.square_name(move.to_square) != destination:
                    continue
                if by_piece and self._board.piece_type_at(move.from_square) != piece:
                    continue
                picked.append(self._board.san(move))
            return picked

        for by_square, by_piece in (
            (destination is not None, piece is not None),
            (destination is not None, False),
            (False, piece is not None),
        ):
            if not (by_square or by_piece):
                continue
            if found := matching(by_square=by_square, by_piece=by_piece):
                exact = by_square and by_piece
                return found[:ALTERNATIVES_MAX], exact
        return legal[:ALTERNATIVES_MAX], False

    def _requested_piece(
        self, move_str: str, squares: list[str]
    ) -> chess.PieceType | None:
        """Which piece the request named, from SAN's leading letter or, for a
        UCI-shaped string, from whatever actually stands on its origin square.
        None when the string says nothing about a piece (a pawn SAN like 'e5'
        deliberately included — a bare square is a square, not a claim)."""
        if letter := _SAN_PIECE.match(move_str):
            return chess.PIECE_SYMBOLS.index(letter.group().lower())
        if len(squares) >= 2 and move_str.startswith(squares[0]):
            origin = chess.parse_square(squares[0])
            return self._board.piece_type_at(origin)
        return None

    def is_check(self) -> bool:
        """Whether the side to move is in check."""
        return self._board.is_check()

    def is_game_over(self) -> bool:
        # `claim_draw` is the session's own flag, passed to the same board call
        # `outcome()` makes: one derivation, so the two can never disagree about
        # whether a claimed game is finished. It is only ever True on a position
        # whose claim was available when it was made, and every mutation is
        # refused from then on, so the board's answer cannot go stale.
        return (
            self._resigned is not None
            or self._draw_agreed
            or self._board.is_game_over(claim_draw=self._draw_claimed)
        )

    def outcome(self) -> Outcome | None:
        if self._resigned is not None:
            winner = not self._resigned
            return Outcome(
                termination="resignation",
                winner=_COLOR_NAMES[winner],
                result="1-0" if winner == chess.WHITE else "0-1",
            )
        if self._draw_agreed:
            return Outcome(termination="agreement", winner=None, result="1/2-1/2")
        raw = self._board.outcome(claim_draw=self._draw_claimed)
        if raw is None:
            return None
        fallback = raw.termination.name.lower()
        return Outcome(
            termination=_TERMINATION_NAMES.get(raw.termination, fallback),
            winner=_COLOR_NAMES[raw.winner] if raw.winner is not None else None,
            result=raw.result(),
        )
