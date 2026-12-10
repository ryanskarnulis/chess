import { useCallback, useEffect, useRef, useState } from 'react'
import {
  claimDraw as apiClaimDraw,
  confirmDestructive as apiConfirmDestructive,
  brainSettings as readBrainSettings,
  fetchHint,
  fetchSettings,
  fetchState,
  isIncompleteCommandResponse,
  isMoveFailure,
  isStaleStateResponse,
  newGame as apiNewGame,
  offerDraw as apiOfferDraw,
  resign as apiResign,
  setBrain as apiSetBrain,
  sendCommand as apiSendCommand,
  setDifficulty as apiSetDifficulty,
  setVoiceOutput as apiSetVoiceOutput,
  stateSocketUrl,
  submitMove,
  undo as apiUndo,
  type BrainSettings,
  type CommandOptions,
  type CommandResponse,
  type ConfirmQuestion,
  type GameState,
  type LifecycleOutcome,
  type PanelReply,
  type Settings,
  type SocketMessage,
} from './api'
import { drawAnswer } from './draw'
import { NO_PROGRESS, applyProgress, coldLabel, moverLabel, type TurnProgress } from './progress'
import { isPromotion, type PromotionPiece } from './promotion'
import { playText, stopPlayback, type Heard } from './tts'
import {
  beginInteraction,
  correlate,
  finishInteraction,
  mark,
  observeBoard,
  unwatchBoard,
  watchBoard,
} from './voiceTiming'

// A brief outage should heal quickly without hammering a restarting backend.
// Successful opens reset the sequence; repeated connection failures climb to
// a fixed ceiling: 1s, 2s, 4s, 8s, 10s, 10s …
const SOCKET_RETRY_BASE_MS = 1_000
const SOCKET_RETRY_MAX_MS = 10_000

/**
 * A promotion the player has proposed but not yet completed: the squares they
 * dragged, plus the board that drag was made against. The board is the half
 * the picker used to leave out — squares alone cannot say which position they
 * were a legal, intended move on (#222).
 */
interface ArmedPromotion {
  from: string
  to: string
  /** Version of the board dragged on; undefined on a pre-versioning backend. */
  version: number | undefined
  fen: string
}

/**
 * Whether an armed promotion still belongs to `board`. The version is the
 * app's identity for "which board" everywhere else (the hint binding, the
 * backend's armed destructive ops), and the fen is what `isPromotion` actually
 * read — redundant under versioning, but the only evidence there is on an
 * older backend that sends none, where two undefined versions would otherwise
 * compare equal to every position forever.
 */
function armedForBoard(armed: ArmedPromotion, board: GameState): boolean {
  return armed.version === board.version && armed.fen === board.fen
}

/**
 * The PGN a command's tools exported, or null when none did.
 *
 * The notation is the app's to render — Glitch says the export is ready and
 * recites nothing (`export_pgn`'s description), so the reply text no longer
 * carries it and this is where the UI gets it from. Read defensively because
 * `tool_results` is unvalidated wire JSON: only a call that reported `ok` with
 * a string `pgn` counts, so a refusal can never put a chip on screen.
 */
function exportedPgn(results: CommandResponse['tool_results'] | undefined): string | null {
  let pgn: string | null = null
  for (const call of results ?? []) {
    if (call.name !== 'export_pgn') continue
    const result = call.result as { ok?: unknown; pgn?: unknown } | null
    if (result?.ok === true && typeof result.pgn === 'string') pgn = result.pgn
  }
  return pgn
}

export interface UseGame {
  /** Latest authoritative game state, or null until the first load. */
  state: GameState | null
  /** Set when the backend rejects a move; cleared on the next legal move. */
  moveError: string | null
  /**
   * Bumped every time state is (re)applied. A rejected move leaves the
   * position unchanged, so `fen` alone wouldn't tell the board to snap the
   * piece back — the revision does.
   */
  revision: number
  /** Submit a user move (origin/dest squares) to the backend. */
  play: (from: string, to: string) => Promise<void>
  /**
   * Set when the last move was a pawn reaching the last rank: the move is
   * held until the user picks a piece. The board has already moved the pawn
   * visually, so a cancel must re-sync it back. Back to null — closing the
   * picker — as soon as authoritative state for a different board arrives: the
   * held move was a proposal about the position that is now gone.
   */
  pendingPromotion: { from: string; to: string } | null
  /** Finish the held promotion with the chosen piece. */
  completePromotion: (piece: PromotionPiece) => Promise<void>
  /** Abandon the held promotion and snap the pawn back. */
  cancelPromotion: () => void
  /** Start a fresh game. `color` is the side the player takes; omitted,
   * the backend rolls one at random. */
  newGame: (color?: 'white' | 'black' | 'random') => Promise<void>
  /** Take back the player's last move. A refusal leaves the board and shows
   * the server's reason in `moveError`. */
  undo: () => Promise<void>
  /** Resign the game (the side to move, unless the backend decides otherwise).
   * `confirmed` says the player already answered the resign question in the
   * app's own sheet, so the gate's identical question is answered yes rather
   * than asked a second time. */
  resign: (options?: { confirmed?: boolean }) => Promise<void>
  /** Claim the draw `state.claimable_draws` advertises. Gated like `resign`. */
  claimDraw: () => Promise<void>
  /** Offer the engine a draw. Code decides the answer; it is shown as one
   * deterministic line in the commentary slot, and the game ends only when
   * the answer is yes. */
  offerDraw: () => Promise<void>
  /**
   * The question a gated op (new game, resign, claim draw) is waiting on, or
   * null. The confirm sheet shows it; `answerQuestion` sends the answer.
   */
  question: ConfirmQuestion | null
  /** Answer the open `question`: yes runs the armed op, no disarms it. */
  answerQuestion: (yes: boolean) => void
  /** Set engine strength by named tier (beginner … maximum). */
  setDifficulty: (tier: string) => Promise<void>
  /** Server-confirmed difficulty tier; null until settings load (or when the
   * strength was last set outside the tiers, e.g. by raw skill/elo). */
  tier: string | null
  /** The agent's latest commentary for the game on the board, or null before
   * the first one — a dragged move in agent mode sets it too, from the reaction
   * the backend returned with the move. Restored on load and broadcast to every
   * tab (#458), and dropped when the game changes. */
  commentary: string | null
  /** Whether a brain is configured; null until settings load. False is direct
   * mode: Stockfish only, and the command box is a designed dead state rather
   * than a 503 waiting to happen. */
  agentAvailable: boolean | null
  /** Whether the `glitch` tier can be chosen (a brain that picks his moves);
   * null until settings load, or from a backend that does not say. */
  glitchAvailable: boolean | null
  /** True while a command is in flight with the agent. */
  agentThinking: boolean
  /**
   * What the current turn is doing right now ("Stockfish is calculating"), or
   * null between turns. Fed by the backend's live progress events, which are
   * broadcast — so it fills in for a dragged move and for a turn another
   * client started, neither of which `agentThinking` knows about.
   */
  agentProgress: string | null
  /** Send a free-form command to the agent. `interactionId` is the
   * utterance's, for a spoken command (#317); a typed one opens its own.
   * `heard` is how much of the last reply played before a spoken command
   * talked over it (#575). */
  sendCommand: (text: string, interactionId?: string, heard?: Heard) => Promise<void>
  /**
   * Send what the conductor handed this page off with (#546): an ordinary
   * command, labelled `handoff` in the trace and bounded by the same ceiling as any command. Resolves
   * true once the backend ran the turn (or its first attempt did); false when
   * it did not (agent unavailable, model down, timed out, refused as stale) —
   * the caller keeps the request and offers a retry. `key` is the request's
   * idempotency key, the same on every retry, so a retry of a turn that did
   * run is answered from it rather than run twice (#553). `spoken` is
   * conductor's mark that the person said the request aloud (#583): an
   * attempt whose answer never comes back leaves the reply owed, and when it
   * lands over the socket — the reply frame naming this key, no other — it
   * is spoken once, if spoken replies are on.
   */
  sendHandoff: (text: string, key: string, spoken?: boolean) => Promise<boolean>
  /**
   * The PGN the latest reply exported, or null when it exported none. It
   * belongs to the reply it arrived with: the next command (or a new game)
   * drops it rather than leaving a copy button pointing at an older game.
   */
  pgn: string | null
  /** Whether agent replies are spoken aloud; null until settings load. */
  voiceOutput: boolean | null
  /** Turn voice output on/off (the UI mute toggle). */
  setVoiceOutput: (enabled: boolean) => Promise<void>
  /** Glitch's brain setting (#434): the choice, whether the brain serving has
   * yet to finish a turn, and what may be chosen. Null until settings load,
   * and for a backend that reports none. */
  brain: BrainSettings | null
  /** Choose Glitch's brain; it takes over at the next turn boundary. */
  setBrain: (model: string) => Promise<void>
  /**
   * Index into `state.fens` of the position being reviewed, or null when
   * showing the live game. Review is client-side only — it never mutates
   * the game, and any authoritative state (a move, an agent action, another
   * tab) snaps back to live.
   */
  viewPly: number | null
  /** True while browsing history (viewPly !== null). */
  reviewing: boolean
  /** The FEN the board should render: the reviewed position, or live. */
  displayFen: string | null
  /** Step one position back through history (clamped at the root). */
  stepBack: () => void
  /** Step one position forward; reaching the latest resumes live view. */
  stepForward: () => void
  /** Hint arrow(s) for the board, from the last requestHint call. Cleared
   * whenever a new authoritative state applies. */
  hintShapes: { orig: string; dest: string; brush: string }[]
  /** Ask the engine for its best move and show it as an arrow. No-op while
   * reviewing; silently does nothing when the backend refuses. */
  requestHint: () => Promise<void>
}

/**
 * Owns the connection to the backend game: loads the initial position, keeps
 * it live over the WebSocket broadcast, and submits moves. All truth lives on
 * the server — this hook only ferries it in and out.
 */
export function useGame(): UseGame {
  const [state, setState] = useState<GameState | null>(null)
  const [moveError, setMoveError] = useState<string | null>(null)
  const [revision, setRevision] = useState(0)
  const [pendingPromotion, setPendingPromotion] = useState<{ from: string; to: string } | null>(
    null,
  )
  // The bubble's text with the game it belongs to (#458): a reply is about one
  // game, and a new game or a resume — another tab's included — must not show
  // it. `gameId` is undefined against an older backend, as is the board's.
  const [reply, setReply] = useState<{ text: string; gameId: string | undefined } | null>(null)
  const [pgn, setPgn] = useState<string | null>(null)
  const [agentThinking, setAgentThinking] = useState(false)
  const [progress, setProgress] = useState<TurnProgress>(NO_PROGRESS)
  const [agentAvailable, setAgentAvailable] = useState<boolean | null>(null)
  const [glitchAvailable, setGlitchAvailable] = useState<boolean | null>(null)
  const [voiceOutput, setVoiceOutputState] = useState<boolean | null>(null)
  const [tier, setTierState] = useState<string | null>(null)
  const [brain, setBrainState] = useState<BrainSettings | null>(null)
  // Read by the socket handler, which lives outside the render cycle.
  const brainColdRef = useRef(false)
  const [viewPly, setViewPly] = useState<number | null>(null)
  const [hintShapes, setHintShapes] = useState<
    { orig: string; dest: string; brush: string }[]
  >([])
  // Latest state without making the move callbacks depend on it — the board
  // holds `play` in a ref, but promotion detection still needs the live fen.
  const stateRef = useRef<GameState | null>(null)
  // Once a versioned backend has been observed, state may only move forward.
  // This is a ref because fetch, mutation, and WebSocket callbacks race outside
  // React's render cycle. It stays null for an older backend, whose unversioned
  // documents retain the pre-versioning last-arrival-wins behavior.
  const highestVersionRef = useRef<number | null>(null)
  // Mirror of viewPly for the same reason: `play` must see the live value.
  const viewPlyRef = useRef<number | null>(null)
  // The armed promotion with its board stamp. A ref because `apply` has to see
  // it: `apply` is the socket effect's one dependency and must stay
  // identity-stable, so it cannot close over the rendered value.
  const pendingPromotionRef = useRef<ArmedPromotion | null>(null)
  // The newest server reply adopted (#458). A ref for the same reason as the
  // version: snapshot, broadcast and re-sync race outside the render cycle, and
  // a reconnect's snapshot re-sends a reply this tab may since have replaced
  // with a line of its own (a draw answer).
  const replySeqRef = useRef(0)
  // The gate's open question and the answer it is awaiting. The resolver is a
  // ref because the sheet answers from outside the call that asked.
  const [question, setQuestion] = useState<ConfirmQuestion | null>(null)
  const answerRef = useRef<((yes: boolean) => void) | null>(null)

  /** Show `text` as the reply to the game on the board now. */
  const setCommentary = useCallback((text: string) => {
    setReply({ text, gameId: stateRef.current?.game_id })
  }, [])

  // The server's voice-output setting, for callbacks outside the render cycle.
  const voiceOutputRef = useRef<boolean | null>(null)
  // A spoken handoff's reply this tab still owes the person's ears (#583). A
  // handoff's answer can fail to come back (the connection dropped, a proxy
  // gave up) while the backend finishes the turn and broadcasts the reply. Only
  // the tab that handed the request off, and only for a request said aloud,
  // speaks it, matched by the frame's `idempotency_key`. While an attempt is in
  // flight its answer speaks (or not) as any turn's does, so a reply frame seen
  // meanwhile is only kept (`heard`): spoken if that attempt then misses,
  // dropped if it answers.
  const owedSpeechRef = useRef<{ key: string; waiting: boolean; heard: string | null } | null>(
    null,
  )

  /** Say a late handoff reply — once, and only while spoken replies are on. */
  const speakOwed = useCallback((text: string) => {
    owedSpeechRef.current = null
    if (voiceOutputRef.current === true && text) void playText(text)
  }, [])

  /** Show a reply the server kept or broadcast — unless it is one already seen. */
  const adoptReply = useCallback(
    (next: PanelReply) => {
      if (next.seq <= replySeqRef.current) return
      replySeqRef.current = next.seq
      setReply({ text: next.text, gameId: next.game_id })
      const owed = owedSpeechRef.current
      if (owed === null || next.idempotency_key !== owed.key) return
      if (owed.waiting) owed.heard = next.text
      else speakOwed(next.text)
    },
    [speakOwed],
  )

  /** A keyed command came back, or didn't (#583). An answer settles what the
   * attempt owed: its response speaks as any turn's. A miss owes the reply to
   * the socket, at once if its frame already came. */
  const settleOwedSpeech = useCallback(
    (key: string, answered: boolean) => {
      const owed = owedSpeechRef.current
      if (owed === null || owed.key !== key) return
      if (answered) owedSpeechRef.current = null
      else if (owed.heard !== null) speakOwed(owed.heard)
      else owed.waiting = false
    },
    [speakOwed],
  )

  const setView = useCallback((ply: number | null) => {
    viewPlyRef.current = ply
    setViewPly(ply)
  }, [])

  /** Arm (or disarm) the promotion picker. The ref carries the stamp the logic
   * checks; the rendered value stays the bare squares the UI needs. */
  const armPromotion = useCallback((armed: ArmedPromotion | null) => {
    pendingPromotionRef.current = armed
    setPendingPromotion(armed === null ? null : { from: armed.from, to: armed.to })
  }, [])

  const apply = useCallback((next: GameState) => {
    const highest = highestVersionRef.current
    if (next.version === undefined) {
      if (highest !== null) return false
    } else {
      if (highest !== null && next.version < highest) return false
      highestVersionRef.current = next.version
    }
    stateRef.current = next
    setState(next)
    setRevision((r) => r + 1)
    // The in-flight command's board milestones (#317), off the one chokepoint
    // every state source — socket frame or response — passes through.
    observeBoard(next)
    // Any authoritative state ends a history review and invalidates the
    // hint arrow — both were drawn for a position that may no longer exist.
    viewPlyRef.current = null
    setViewPly(null)
    setHintShapes([])
    // A held promotion is a proposal about one board (#222). State for a
    // *different* board voids it: completing it would either bounce back as an
    // illegal move or — where that pawn can still promote — play a move on a
    // position the player never dragged on. Closing the picker is the visible
    // half, and the revision bump above snaps the parked pawn back for free,
    // exactly as `cancelPromotion` does it.
    //
    // An equal-version frame is deliberately *not* a different board: `apply`
    // accepts equal versions so a reconnect re-sync and a duplicated broadcast
    // land, and neither moved anything. The hint and the review view above are
    // dropped on those anyway because they are derived displays the app can
    // recompute; input the player has already given is not.
    const armed = pendingPromotionRef.current
    if (armed !== null && !armedForBoard(armed, next)) armPromotion(null)
    return true
  }, [armPromotion])

  /** The one place a voice-output value is taken from the server — a load, a
   * broadcast from another device, a command's `speak`, our own toggle's
   * confirmation. Off means the reply that is playing stops talking, whatever
   * turned it off (the mic hold, the menu switch, Glitch's set_voice_output,
   * another device); a no-op when nothing is playing (#576). */
  const adoptVoiceOutput = useCallback((enabled: boolean) => {
    if (!enabled) stopPlayback()
    voiceOutputRef.current = enabled
    setVoiceOutputState(enabled)
  }, [])

  const adoptBrain = useCallback((next: BrainSettings | null) => {
    if (next === null) return
    brainColdRef.current = next.cold
    setBrainState(next)
  }, [])

  /** Take the settings document as the server's word — on load, and whenever
   * a change anywhere (another tab, a chat command) is broadcast (#458). */
  const adoptSettings = useCallback(
    (s: Settings) => {
      adoptVoiceOutput(s.voice_output)
      setTierState(s.tier)
      // Undefined (an older backend) stays null: unknown is not direct mode,
      // and the indicator only claims what the server actually said.
      setAgentAvailable(s.agent_available ?? null)
      setGlitchAvailable(s.glitch_available ?? null)
      adoptBrain(readBrainSettings(s))
    },
    [adoptBrain, adoptVoiceOutput],
  )

  // While a switched brain is cold, the end of a turn is when it may have
  // warmed: re-read the setting then (and only then — a warm brain costs no
  // request per turn), so the "switching brains" line goes once it is true.
  const refreshColdBrain = useCallback(() => {
    if (!brainColdRef.current) return
    void fetchSettings().then((s) => {
      if (s) adoptBrain(readBrainSettings(s))
    })
  }, [adoptBrain])

  useEffect(() => {
    let live = true
    let socket: WebSocket | null = null
    let retryTimer: ReturnType<typeof setTimeout> | null = null
    let retryDelay = SOCKET_RETRY_BASE_MS

    const syncState = () => {
      void fetchState().then((s) => {
        // Null: the fetch never made it (backend mid-redeploy, gateway drop).
        // Nothing to do here — the socket's own snapshot on (re)connect is
        // the retry.
        if (live && s) apply(s)
      })
    }
    const detach = (target: WebSocket) => {
      target.onopen = null
      target.onmessage = null
      target.onclose = null
      target.onerror = null
    }
    const scheduleReconnect = () => {
      // `socket` and `retryTimer` are the duplicate-connection guards. A
      // repeated close/error from an old socket cannot add another attempt.
      if (!live || socket !== null || retryTimer !== null) return
      const delay = retryDelay
      retryDelay = Math.min(retryDelay * 2, SOCKET_RETRY_MAX_MS)
      retryTimer = setTimeout(() => {
        retryTimer = null
        connect(true)
      }, delay)
    }
    const connect = (reconnecting: boolean) => {
      if (!live || socket !== null) return
      const next = new WebSocket(stateSocketUrl())
      socket = next
      next.onopen = () => {
        if (!live || socket !== next) return
        retryDelay = SOCKET_RETRY_BASE_MS
        // The WebSocket will also send its snapshot, but an explicit fetch
        // closes the gap even if frames were lost around the outage. `apply`
        // keeps the highest-version result whichever arrives first.
        if (reconnecting) syncState()
      }
      next.onmessage = (ev) => {
        if (!live || socket !== next) return
        const message = JSON.parse(ev.data) as SocketMessage
        // The authoritative board, what the turn changing it is doing at this
        // moment, and — so every tab hears it, and a reload is told it again —
        // Glitch's reply and the settings (#458).
        if (message.type === 'state') apply(message.state)
        else if (message.type === 'reply') adoptReply(message.reply)
        else if (message.type === 'settings') adoptSettings(message.settings)
        else if (message.type === 'progress') {
          setProgress((current) => applyProgress(current, message.progress))
          // Any turn's end — a command, a dragged move, another tab's — may
          // be the one that warmed a switched brain.
          if (message.progress.kind === 'end') refreshColdBrain()
        }
      }
      next.onclose = () => {
        if (socket !== next) return
        socket = null
        detach(next)
        scheduleReconnect()
      }
      next.onerror = () => {
        if (!live || socket !== next) return
        // `close` is the one place that schedules retries. Browsers normally
        // follow an error with close; actively closing also covers those that
        // do not, without creating a second retry path.
        next.close()
      }
    }

    syncState()
    // Null: settings never arrived. All three stay null — the hook's word for
    // "not loaded" — rather than adopting values the server never confirmed.
    fetchSettings().then((s) => {
      if (live && s) adoptSettings(s)
    })
    connect(false)
    return () => {
      live = false
      if (retryTimer !== null) {
        clearTimeout(retryTimer)
        retryTimer = null
      }
      if (socket !== null) {
        const current = socket
        socket = null
        // Detach before the intentional close so its close event cannot
        // schedule a reconnect after unmount.
        detach(current)
        current.close()
      }
    }
  }, [apply, adoptReply, adoptSettings, refreshColdBrain])

  const submit = useCallback(
    async (uci: string) => {
      // Capture the rendered board's version before yielding. Two drags made
      // before either response arrives therefore cite the same version and the
      // backend deterministically accepts at most one of them.
      const result = await submitMove(uci, stateRef.current?.version)
      if (isStaleStateResponse(result)) {
        apply(result.state)
        return
      }
      // The move never landed and no state came back with the refusal, so
      // there is nothing to apply — and nothing else will re-sync the board
      // either, because a rejected move broadcasts no frame (#231). The
      // revision bump *is* the snap-back on its own: the position is unchanged,
      // so `fen` alone would leave the piece sitting where chessground dropped
      // it, exactly as `cancelPromotion` has to bump it for a pawn it parked.
      if (isMoveFailure(result)) {
        setMoveError(result.detail)
        setRevision((r) => r + 1)
        return
      }
      // A WebSocket frame may have advanced the board while this request was
      // in flight. Ignore every part of an older response, not just its FEN.
      if (!apply(result.state)) return
      setMoveError(result.legal ? null : (result.reason ?? 'Illegal move'))
      // In agent mode the drag went through the same beats a typed move does,
      // so it comes back with Glitch's reaction to it — staged and voiced
      // exactly like a command's, because it is the same kind of turn. Direct
      // mode sends no commentary at all, which leaves the bubble alone.
      if (result.commentary) {
        setCommentary(result.commentary)
        // A reaction is a new reply, and the chip belongs to the reply it
        // came with — leaving it would park a copy button under commentary
        // about a different position.
        setPgn(null)
        // Fire-and-forget: the words are already on screen and a playback
        // failure must never touch the game.
        if (result.speak) void playText(result.commentary)
      }
    },
    [apply, setCommentary],
  )

  const play = useCallback(
    async (from: string, to: string) => {
      // Belt-and-braces: the board is viewOnly during review, but never let
      // a stray drag submit a move against a position that isn't live.
      if (viewPlyRef.current !== null) return
      // A promotion can't be expressed as bare from+to; hold it for a piece
      // choice rather than submitting a move the backend would reject. Stamped
      // with the board it was dragged on, because the choice arrives later and
      // the squares alone can't say which position they were meant for.
      if (stateRef.current && isPromotion(stateRef.current.fen, from, to)) {
        armPromotion({
          from,
          to,
          version: stateRef.current.version,
          fen: stateRef.current.fen,
        })
        return
      }
      await submit(from + to)
    },
    [armPromotion, submit],
  )

  const completePromotion = useCallback(
    async (piece: PromotionPiece) => {
      const armed = pendingPromotionRef.current
      if (armed === null) return
      armPromotion(null)
      // Braces to `apply`'s belt: a promotion armed against a superseded board
      // may not be submitted even if the clear above it was somehow missed.
      // `submit` cites whatever version is live *now*, so what would go out is
      // not the move the player made — it is their squares against someone
      // else's position.
      const live = stateRef.current
      if (live === null || !armedForBoard(armed, live)) {
        // Nothing was sent, so nothing else will re-sync the board: snap the
        // pawn back off the last rank the way a cancel does.
        setRevision((r) => r + 1)
        return
      }
      await submit(armed.from + armed.to + piece)
    },
    [armPromotion, submit],
  )

  const cancelPromotion = useCallback(() => {
    armPromotion(null)
    // The board already moved the pawn to the last rank; re-sync it back.
    setRevision((r) => r + 1)
  }, [armPromotion])

  /** Answer the open question. A stray answer (none open) does nothing. */
  const answerQuestion = useCallback((yes: boolean) => {
    const resolve = answerRef.current
    answerRef.current = null
    setQuestion(null)
    resolve?.(yes)
  }, [])

  /**
   * Settle a gated destructive op: put the gate's question to the player in
   * the confirm sheet and send their answer back to the *same* armed op the
   * spoken path uses. A cancel disarms it and leaves the board where it is;
   * only a confirmed op moves anything. `preAnswered` is an answer the player
   * already gave to this exact question in the app, so it is not asked twice.
   */
  const answerGate = useCallback(
    async (question: ConfirmQuestion, preAnswered?: boolean) => {
      const yes =
        preAnswered ??
        (await new Promise<boolean>((resolve) => {
          // A question still open from an earlier op is superseded: its op
          // was disarmed by the newer one, so it is answered no.
          answerRef.current?.(false)
          answerRef.current = resolve
          setQuestion(question)
        }))
      const outcome = await apiConfirmDestructive(yes, stateRef.current?.version)
      if (outcome && (yes || outcome.stale)) {
        setMoveError(null)
        apply(outcome.state)
      }
    },
    [apply],
  )

  /** Apply a gated lifecycle outcome: the new state if the op ran, otherwise
   * the question it is waiting on. */
  const settle = useCallback(
    async (outcome: LifecycleOutcome, preAnswered?: boolean) => {
      if (outcome.state) {
        setMoveError(null)
        apply(outcome.state)
      } else if (outcome.question) {
        await answerGate(outcome.question, preAnswered)
      }
    },
    [apply, answerGate],
  )

  const newGame = useCallback(
    async (color?: 'white' | 'black' | 'random') => {
      // Whatever was exported was the old game; its copy button goes with it.
      setPgn(null)
      await settle(await apiNewGame(color, stateRef.current?.version))
    },
    [settle],
  )

  const undo = useCallback(async () => {
    const { state: next, refusal } = await apiUndo(undefined, stateRef.current?.version)
    if (next) {
      setMoveError(null)
      apply(next)
      return
    }
    // A refusal leaves the board as it is and says why, in the slot a rejected
    // move uses: a click that silently did nothing reads as a broken button
    // (#459). An unreachable server says nothing, as every lifecycle op does.
    if (refusal) setMoveError(refusal)
  }, [apply])

  const resign = useCallback(
    async (options?: { confirmed?: boolean }) => {
      const outcome = await apiResign(undefined, stateRef.current?.version)
      await settle(outcome, options?.confirmed ? true : undefined)
    },
    [settle],
  )

  const claimDraw = useCallback(async () => {
    await settle(await apiClaimDraw(stateRef.current?.version))
  }, [settle])

  const offerDraw = useCallback(async () => {
    const answer = await apiOfferDraw(stateRef.current?.version)
    // Null means the backend refused (game over, no engine): nothing to say
    // and nothing to move.
    if (!answer) return
    if (isStaleStateResponse(answer)) {
      apply(answer.state)
      return
    }
    setMoveError(null)
    // The answer belongs to the board it was judged on: if a newer state won
    // the race, the line is about a position that is gone.
    if (!apply(answer.state)) return
    setCommentary(drawAnswer(answer.accepted, answer.reason))
  }, [apply, setCommentary])

  const setDifficulty = useCallback(async (nextTier: string) => {
    // Difficulty is a settings change, not a board mutation — no state to
    // apply. The hook reflects only what the server confirmed, so the
    // selector can never drift from the strength the engine actually plays.
    const confirmed = await apiSetDifficulty(nextTier)
    if (confirmed !== null) setTierState(confirmed.tier)
  }, [])

  const runCommand = useCallback(
    async (text: string, interactionId?: string, options?: CommandOptions): Promise<boolean> => {
      // Whether the backend ran the turn: the one thing a caller that keeps the
      // request until it lands needs to know. A turn that ran but whose board
      // was superseded on screen still ran.
      let ran = false
      // A spoken command arrives with the interaction its utterance opened; a
      // typed one opens its own, starting now (#317), and so does a handoff,
      // under its own label (#554).
      const interaction =
        interactionId ?? beginInteraction(options?.origin === 'handoff' ? 'handoff' : 'typed')
      setAgentThinking(true)
      // Dropped before the turn, not after it: the chip belongs to the reply
      // it came with, and it must not sit under the *next* answer while that
      // one is still being thought about — nor survive a turn that comes back
      // stale, unavailable, or exporting nothing.
      setPgn(null)
      // How the interaction ends when it does not end in speech — settled in
      // the `finally` below: `no_command` until a turn has come back and been
      // shown, `silent` after, and nothing at all once playback owns it.
      let unvoiced: 'no_command' | 'silent' | null = 'no_command'
      try {
        watchBoard(interaction, stateRef.current)
        mark(interaction, 'command_sent')
        const response = await apiSendCommand(
          text,
          stateRef.current?.version,
          interaction,
          options,
        )
        if (options?.idempotencyKey !== undefined) {
          settleOwedSpeech(options.idempotencyKey, response !== null)
        }
        if (response) {
          if (isStaleStateResponse(response)) {
            apply(response.state)
            return false
          }
          if (isIncompleteCommandResponse(response)) {
            // An earlier attempt under this key started and never finished
            // (#553). Whatever it did is on the board, so the request is spent:
            // sending it again could do it twice.
            apply(response.state)
            setCommentary('That request was cut off. The board shows what it did.')
            return true
          }
          // A 200 is not always a turn that ran: a dead provider answers in
          // words, and says so in `retryable`.
          ran = response.retryable !== true
          correlate(interaction, response.correlation_id)
          // A state frame may have won the race while the agent was thinking.
          // If so, none of this older response (including commentary/settings)
          // belongs to the board now being rendered.
          if (!apply(response.state)) return true
          mark(interaction, 'command_done')
          unwatchBoard(interaction)
          unvoiced = 'silent'
          setCommentary(response.commentary)
          setPgn(exportedPgn(response.tool_results))
          // Voice out is fire-and-forget: the reply is already on screen,
          // and a playback failure must never block the game.
          if (response.speak && response.commentary) {
            unvoiced = null
            mark(interaction, 'tts_requested')
            void playText(response.commentary, {
              id: interaction,
              onReady: () => mark(interaction, 'tts_ready'),
              onStart: () => mark(interaction, 'playback_started'),
            }).then((outcome) => {
              mark(interaction, 'playback_ended')
              finishInteraction(interaction, outcome)
            })
          }
          // speak mirrors the server-side voice_output setting, so an
          // agent-side toggle ("turn on voice") keeps the UI switch in sync.
          if (typeof response.speak === 'boolean') adoptVoiceOutput(response.speak)
          // tier mirrors the server-side difficulty the same way, so "make
          // it harder" moves the options-sheet selector too (null: strength
          // was set outside the named tiers).
          if (response.tier !== undefined) setTierState(response.tier)
        } else {
          // Null means the backend refused (e.g. 503: no brain) — leave the
          // board untouched and tell the user the agent isn't available.
          setCommentary('The agent is unavailable.')
        }
      } finally {
        setAgentThinking(false)
        refreshColdBrain()
        unwatchBoard(interaction)
        // The turn came back and nothing was voiced, or no turn came back at
        // all (unavailable, stale, superseded by a newer board).
        if (unvoiced !== null) finishInteraction(interaction, unvoiced)
      }
      return ran
    },
    [apply, adoptVoiceOutput, refreshColdBrain, setCommentary, settleOwedSpeech],
  )

  const sendCommand = useCallback(
    async (text: string, interactionId?: string, heard?: Heard) => {
      await runCommand(text, interactionId, heard ? { heard } : undefined)
    },
    [runCommand],
  )

  const sendHandoff = useCallback(
    (text: string, key: string, spoken = false) => {
      // Each attempt starts owing nothing it has seen: its own answer, or its
      // miss, settles it (`settleOwedSpeech`).
      owedSpeechRef.current = spoken ? { key, waiting: true, heard: null } : null
      return runCommand(text, undefined, {
        origin: 'handoff',
        idempotencyKey: key,
      })
    },
    [runCommand],
  )

  const stepBack = useCallback(() => {
    const fens = stateRef.current?.fens
    if (!fens || fens.length < 2) return
    // From live, start at the position before the last ply; while
    // reviewing, keep walking back, clamped at the root.
    setView(viewPlyRef.current === null ? fens.length - 2 : Math.max(0, viewPlyRef.current - 1))
  }, [setView])

  const stepForward = useCallback(() => {
    const fens = stateRef.current?.fens
    if (!fens || viewPlyRef.current === null) return
    const next = viewPlyRef.current + 1
    // Reaching the latest position resumes the live view.
    setView(next >= fens.length - 1 ? null : next)
  }, [setView])

  const requestHint = useCallback(async () => {
    // A hint only makes sense for the live position.
    if (viewPlyRef.current !== null || stateRef.current?.game_over) return
    const hint = await fetchHint()
    // Null means the backend refused (no engine, game over) — no arrow.
    if (hint === null) {
      setHintShapes([])
      return
    }
    // Both checks above are asked again here, because the search took real time
    // and the board it analyzed may no longer be the board on screen. A result
    // for a position that is gone neither paints nor erases: it has no say over
    // an arrow that legitimately belongs to the live board.
    //
    // Review moves the view without moving the version, so it is its own check.
    if (viewPlyRef.current !== null) return
    // The version binds the answer to the position it analyzed (#218): a hint
    // that resolves after `apply` accepted a newer board is a recommendation for
    // a position that is gone, and may not even be legal on this one. Plain
    // equality, so it also fails safe either way round if the two halves ever
    // disagree about carrying a version at all.
    if (hint.version !== stateRef.current?.version) return
    setHintShapes([{ orig: hint.from, dest: hint.to, brush: 'hint' }])
  }, [])

  const setVoiceOutput = useCallback(
    async (enabled: boolean) => {
      // Muting is heard now, not when the server answers (#576).
      if (!enabled) stopPlayback()
      // Settings change, not a board mutation. The hook reflects what the
      // server confirmed, so the toggle can never drift from the truth.
      const confirmed = await apiSetVoiceOutput(enabled)
      if (confirmed !== null) adoptVoiceOutput(confirmed)
    },
    [adoptVoiceOutput],
  )

  const setBrain = useCallback(
    async (model: string) => {
      // A setting, not a board mutation: the picker shows only what the
      // server confirmed, and a refusal leaves it where it was.
      adoptBrain(await apiSetBrain(model))
    },
    [adoptBrain],
  )

  return {
    state,
    moveError,
    revision,
    play,
    pendingPromotion,
    completePromotion,
    cancelPromotion,
    newGame,
    undo,
    resign,
    claimDraw,
    offerDraw,
    question,
    answerQuestion,
    setDifficulty,
    tier,
    commentary: reply !== null && reply.gameId === state?.game_id ? reply.text : null,
    agentAvailable,
    glitchAvailable,
    agentThinking,
    agentProgress: coldLabel(
      moverLabel(progress.label, tier),
      agentThinking || progress.correlationId !== null,
      brain?.cold ?? false,
    ),
    sendCommand,
    sendHandoff,
    pgn,
    voiceOutput,
    setVoiceOutput,
    brain,
    setBrain,
    viewPly,
    reviewing: viewPly !== null,
    displayFen:
      viewPly !== null && state ? (state.fens[viewPly] ?? state.fen) : (state?.fen ?? null),
    stepBack,
    stepForward,
    hintShapes,
    requestHint,
  }
}
