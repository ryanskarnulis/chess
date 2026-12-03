// Thin typed client over the backend's game API. The backend is the single
// source of truth: this module fetches state, submits moves, and hands back
// whatever the server says — it never validates or generates moves itself.
//
// No helper here ever rejects. Every failure — a refused connection during a
// container redeploy, a gateway error page, an unreadable body — resolves to
// the helper's documented failure shape, because these promises end in button
// handlers and mount effects that discard them, where a rejection escapes
// unhandled with no feedback at all (#231/#232 established the pattern for
// moves, commands and transcription; the rest of the file follows it).

import type { Heard } from './tts'
import { finishInteraction, mark } from './voiceTiming'

export interface Outcome {
  termination: string
  winner: 'white' | 'black' | null
  result: string
}

export interface GameState {
  /** Monotonic board revision. Optional only for compatibility with an older
   * backend; once observed, it prevents older responses replacing newer state. */
  version?: number
  /** Which game this board is; changes on a new game or a resume, survives a
   * restart. Unused by the UI — carried for clients that bind to one game. */
  game_id?: string
  fen: string
  turn: 'white' | 'black'
  /** Which side the human plays; the engine owns the other. Drives board
   * orientation and what a takeback means. */
  player_color: 'white' | 'black'
  game_over: boolean
  outcome: Outcome | null
  history: string[]
  /** FEN of every position reached, root first, current last — one entry
   * per ply plus the root. Drives client-side history review. */
  fens: string[]
  captured: { white: string[]; black: string[] }
  legal_moves: string[]
  /** Legal destinations by origin square, e.g. `{ e2: ['e3', 'e4'] }`. */
  dests: Record<string, string[]>
  /** The draw rules the side to move may claim right now (`threefold_repetition`,
   * `fifty_moves`), empty when none. A claim is the one ending the rules leave to
   * the player, so the UI cannot offer it without being told it exists. Optional
   * only for compatibility with an older backend that sent none. */
  claimable_draws?: string[]
}

/** What the commentary bubble last said, as the backend keeps it (#458) and
 * sends on the socket — once when the turn has it, and again behind the connect
 * snapshot, so a reload or a newly opened tab shows it too. It carries the game
 * it was said in, so it is never shown over another, and a number that only
 * grows, so a re-sent reply never replaces a newer one. */
export interface PanelReply {
  text: string
  game_id: string
  seq: number
}

export interface MoveResponse {
  legal: boolean
  san: string | null
  uci: string | null
  reason: string | null
  engine_move: { legal: boolean; san: string | null; uci: string | null } | null
  /** The authoritative state after the attempt — unchanged if the move was illegal. */
  state: GameState
  /** Glitch's reaction to the dragged move — agent mode only. Absent in direct
   * mode (no brain configured), where a drag is a purely deterministic move. */
  commentary?: string
  /** Whether the client should voice that commentary (the user's voice_output
   * setting; the server decides, the client plays). Agent mode only. */
  speak?: boolean
}

/** A mutation rejected because another client already advanced the board.
 * The backend includes its current state so this client can catch up without
 * another fetch. */
export interface StaleStateResponse {
  stale: true
  version: number
  detail: string
  state: GameState
}

/** A move the backend never applied and sent no state for: the turn
 * coordinator's non-stale 409, a gateway error, or a transport failure that
 * produced no response at all. `detail` is the backend's own explanation when
 * it sent one, otherwise the app's — either way it is a line to show the
 * player, because a refused move broadcasts no state frame and nothing else
 * will mention it. */
export interface MoveFailure {
  failed: true
  detail: string
}

export type MoveOutcome = MoveResponse | StaleStateResponse | MoveFailure

function versioned(body: Record<string, unknown>, version?: number): Record<string, unknown> {
  return version === undefined ? body : { ...body, version }
}

/** A keyed command's first run started and never finished (#553): the backend
 * answers its retry with this 409 and the current state instead of running it
 * again. Whatever it did is on the board, so the request is spent. */
export interface IncompleteCommandResponse {
  incomplete: true
  detail: string
  state: GameState
}

export function isIncompleteCommandResponse(data: unknown): data is IncompleteCommandResponse {
  if (typeof data !== 'object' || data === null) return false
  const candidate = data as Partial<IncompleteCommandResponse>
  return (
    candidate.incomplete === true && typeof candidate.state === 'object' && candidate.state !== null
  )
}

export function isStaleStateResponse(data: unknown): data is StaleStateResponse {
  if (typeof data !== 'object' || data === null) return false
  const candidate = data as Partial<StaleStateResponse>
  return candidate.stale === true && typeof candidate.state === 'object' && candidate.state !== null
}

export function isMoveFailure(data: unknown): data is MoveFailure {
  if (typeof data !== 'object' || data === null) return false
  return (data as Partial<MoveFailure>).failed === true
}

/** Whether a parsed body actually carries the state a caller would apply. A
 * body that never parsed leaves `{}` behind, and its missing `state` must be
 * caught here rather than reaching the board as `undefined`. */
function carriesState(data: unknown): data is { state: GameState } {
  if (typeof data !== 'object' || data === null) return false
  const candidate = data as { state?: unknown }
  return typeof candidate.state === 'object' && candidate.state !== null
}

/** The backend's own explanation of a refusal, or null when the body has none
 * to relay. Nothing about the shape is assumed: a proxy error page never
 * parsed at all, and FastAPI's own `detail` is a list, not a string, when the
 * refusal is a validation error. */
function refusalDetail(data: unknown): string | null {
  if (typeof data !== 'object' || data === null) return null
  const detail = (data as { detail?: unknown }).detail
  return typeof detail === 'string' && detail !== '' ? detail : null
}

/** Fetch the authoritative game state, or null when nothing usable came back.
 * Null rather than a rejection because both callers — the mount fetch and the
 * reconnect re-sync — discard this promise, and the WebSocket snapshot is the
 * retry path that heals a missed sync. */
export async function fetchState(): Promise<GameState | null> {
  let res: Response
  try {
    res = await fetch('/api/state')
  } catch {
    return null
  }
  if (!res.ok) return null
  return (await res.json().catch(() => null)) as GameState | null
}

const MOVE_UNREACHABLE = 'Could not reach the server — the move was not played.'
const MOVE_UNUSABLE = 'The server sent an unusable response — the move was not played.'

/**
 * Submit a move. Never throws: this is the one mutation the board plays
 * optimistically — chessground has already moved the piece — so every way this
 * can fail has to come back as a value the caller can re-sync from (#231). A
 * `MoveFailure` means the move was not applied and no state came with it: the
 * coordinator's non-stale 409, a gateway error, a dead socket during a
 * redeploy. Only a `MoveResponse` carries a board to adopt.
 */
export async function submitMove(uci: string, version?: number): Promise<MoveOutcome> {
  let res: Response
  try {
    res = await fetch('/api/game/move', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(versioned({ move: uci }, version)),
    })
  } catch {
    return { failed: true, detail: MOVE_UNREACHABLE }
  }
  const data = (await res.json().catch(() => ({}))) as unknown
  if (!res.ok) {
    // A stale 409 is the one refusal that carries a board: it is the catch-up
    // state, and the caller adopts it rather than reporting anything.
    if (isStaleStateResponse(data)) return data
    return {
      failed: true,
      detail: refusalDetail(data) ?? `The server refused the move (${res.status}).`,
    }
  }
  return carriesState(data) ? (data as MoveResponse) : { failed: true, detail: MOVE_UNUSABLE }
}

const JSON_POST = { method: 'POST', headers: { 'Content-Type': 'application/json' } }

/** What a lifecycle mutation came back with: the authoritative resulting state
 * (also the catch-up state from a stale 409), or the server's reason for
 * refusing it, so the player is told rather than met with a button that did
 * nothing (#459). Both null when the backend was never reached or answered
 * nothing usable. The board only advances on a state the server produced. */
export interface LifecycleResult {
  state: GameState | null
  refusal: string | null
}

/** POST a lifecycle mutation (see `LifecycleResult`). */
async function postLifecycle(
  path: string,
  body: Record<string, unknown> = {},
  version?: number,
): Promise<LifecycleResult> {
  let res: Response
  try {
    res = await fetch(path, { ...JSON_POST, body: JSON.stringify(versioned(body, version)) })
  } catch {
    return { state: null, refusal: null }
  }
  const data = (await res.json().catch(() => ({}))) as unknown
  if (!res.ok) {
    if (isStaleStateResponse(data)) return { state: data.state, refusal: null }
    return {
      state: null,
      refusal: refusalDetail(data) ?? `The server refused it (${res.status}).`,
    }
  }
  return { state: carriesState(data) ? data.state : null, refusal: null }
}

/** A destructive op the backend's confirmation gate armed instead of running:
 * `detail` is the question to put to the player, `op` names what is armed
 * (`new_game` / `resign` / `claim_draw`). The same gate a spoken "new game" hits — and the
 * same one armed op, so either surface can answer it. */
export interface ConfirmQuestion {
  detail: string
  op: string
}

/** One gated lifecycle call: the new/catch-up state, or the gate's question
 * when it wants an answer first. Both null means the backend refused for some
 * other reason and nothing should move. */
export interface LifecycleOutcome {
  state: GameState | null
  question: ConfirmQuestion | null
}

/**
 * POST a lifecycle mutation that the destructive-op gate guards. A 409 carrying
 * `confirm: true` is a question, not a failure — the board is untouched and the
 * op is armed until `confirmDestructive` answers it.
 */
async function postGated(
  path: string,
  body: Record<string, unknown> = {},
  version?: number,
): Promise<LifecycleOutcome> {
  let res: Response
  try {
    res = await fetch(path, { ...JSON_POST, body: JSON.stringify(versioned(body, version)) })
  } catch {
    // Never reached: no state to adopt and no question to relay.
    return { state: null, question: null }
  }
  const data = (await res.json().catch(() => ({}))) as unknown
  if (!res.ok) {
    if (isStaleStateResponse(data)) return { state: data.state, question: null }
    const refused = data as {
      detail?: string
      confirm?: boolean
      op?: string
    }
    if (res.status === 409 && refused.confirm) {
      return {
        state: null,
        question: { detail: refused.detail ?? '', op: refused.op ?? '' },
      }
    }
    return { state: null, question: null }
  }
  return { state: (data as { state: GameState }).state, question: null }
}

/** Start a fresh game. `color` is the side the player takes; omitted, the
 * backend rolls one at random. When the player takes black the engine's
 * opening move is already in the returned state. Mid-game the gate asks first:
 * the outcome carries its question instead of a state. */
export function newGame(
  color?: 'white' | 'black' | 'random',
  version?: number,
): Promise<LifecycleOutcome> {
  return postGated('/api/game/new', color ? { color } : {}, version)
}

export interface ConfirmOutcome {
  state: GameState
  /** True when this is the catch-up state from a stale 409, rather than the
   * ordinary response to the player's answer. */
  stale: boolean
}

/**
 * Answer the armed destructive op: true runs it, false drops it. Returns the
 * authoritative state either way (unchanged on an ordinary cancel), flags the
 * catch-up state from a stale 409, or returns null for another refusal.
 * Whichever way a live question is answered, nothing stays armed.
 */
export async function confirmDestructive(
  confirm: boolean,
  version?: number,
): Promise<ConfirmOutcome | null> {
  let res: Response
  try {
    res = await fetch('/api/game/confirm', {
      ...JSON_POST,
      body: JSON.stringify(versioned({ confirm }, version)),
    })
  } catch {
    return null
  }
  const data = (await res.json().catch(() => ({}))) as unknown
  if (!res.ok) {
    return isStaleStateResponse(data) ? { state: data.state, stale: true } : null
  }
  // A 200 whose body never parsed confirmed nothing the caller could apply —
  // the board may only ever be handed a real GameState, never a cast's
  // `undefined`.
  return carriesState(data) ? { state: data.state, stale: false } : null
}

/** Take back moves. Without `plies` the backend applies the player's
 * takeback: the full exchange vs the engine, one ply engine-free. */
export function undo(plies?: number, version?: number): Promise<LifecycleResult> {
  return postLifecycle('/api/game/undo', plies === undefined ? {} : { plies }, version)
}

/** Resign. Gated like `newGame`: mid-game the outcome carries the gate's
 * question and the game only ends once it is answered. */
export function resign(color?: 'white' | 'black', version?: number): Promise<LifecycleOutcome> {
  return postGated('/api/game/resign', color ? { color } : {}, version)
}

/** Claim a threefold-repetition or fifty-move draw. Gated like `resign`:
 * mid-game the outcome carries the gate's question and the game only ends once
 * it is answered. Which rule the claim lands under is the backend's to decide,
 * so nothing is sent but the version. */
export function claimDraw(version?: number): Promise<LifecycleOutcome> {
  return postGated('/api/game/claim-draw', {}, version)
}

/** The engine's answer to a draw offer, as the backend's rule reports it
 * (`docs/draw-offer.md`): whether it was accepted, why not if not, the
 * evaluation it was judged on, the outcome when the game ended, and the
 * authoritative state either way. */
export interface DrawOfferResponse {
  accepted: boolean
  reason: string | null
  evaluation: { cp_engine_pov: number; mate_in: number | null }
  outcome?: Outcome
  state: GameState
}

/**
 * Offer the engine a draw. Not gated — a decline changes nothing and an
 * acceptance ends a position the rule has already judged drawn — so there is
 * no question to relay: the answer comes back directly. A stale 409 returns
 * the catch-up state; any other refusal (game over, no engine) returns null
 * and nothing should move.
 */
export async function offerDraw(
  version?: number,
): Promise<DrawOfferResponse | StaleStateResponse | null> {
  let res: Response
  try {
    res = await fetch('/api/game/offer-draw', {
      ...JSON_POST,
      body: JSON.stringify(versioned({}, version)),
    })
  } catch {
    return null
  }
  const data = (await res.json().catch(() => ({}))) as unknown
  if (!res.ok) return isStaleStateResponse(data) ? data : null
  if (!carriesState(data)) return null
  const body = data as Partial<DrawOfferResponse> & { state: GameState }
  if (typeof body.accepted !== 'boolean') return null
  return {
    accepted: body.accepted,
    reason: typeof body.reason === 'string' ? body.reason : null,
    evaluation: body.evaluation ?? { cp_engine_pov: 0, mate_in: null },
    outcome: body.outcome,
    state: body.state,
  }
}

export interface DifficultyResponse {
  tier: string | null
  skill_level: number | null
  elo: number | null
}

/** Set engine strength by named tier (beginner … maximum). Returns the
 * applied setting, or null if the backend rejected it. Board state is
 * untouched. */
export async function setDifficulty(tier: string): Promise<DifficultyResponse | null> {
  let res: Response
  try {
    res = await fetch('/api/game/difficulty', {
      ...JSON_POST,
      body: JSON.stringify({ tier }),
    })
  } catch {
    return null
  }
  if (!res.ok) return null
  return (await res.json().catch(() => null)) as DifficultyResponse | null
}

export interface CommandResponse {
  /** The agent's free-form reply to show the user. */
  commentary: string
  /** What each dispatched tool returned (opaque to the UI for now). */
  tool_results: { name: string; result: unknown }[]
  /** The authoritative state after any tools ran. */
  state: GameState
  /** Whether the user wants the commentary voiced (their voice_output
   * setting — the server decides, the client plays). */
  speak: boolean
  /** The difficulty tier after the turn (null when strength was set outside
   * the tiers), so an agent-side set_difficulty reaches the selector.
   * Optional only for older backends that don't send it. */
  tier?: string | null
  /** The turn's trace id, so this interaction's client milestones can name
   * the turn record they belong to (#317). Optional for older backends. */
  correlation_id?: string
  /** The provider died before anything ran, so the board is untouched and
   * saying it again is safe (#546). It arrives as a 200 with words, which is why
   * it is a field: a client holding a request until it has run must not count
   * it as done. Optional for older backends, which never say. */
  retryable?: boolean
  /** Answered from the first run of a repeated `Idempotency-Key` (#553):
   * nothing ran this time. Optional for older backends. */
  replayed?: boolean
}

/**
 * How long the page waits for one turn before calling it lost (#581): above the
 * backend's worst case, so a healthy turn is never cut and a hung one cannot
 * leave Glitch "thinking" for ever. The backend's own budgets, read off
 * `llama_brain.py`, `deadline.py` and `provider.py`:
 *
 *   planning clock   60 s, checked between round trips, never during one
 *   + one round trip it cannot interrupt, held to ~30 s by the planner's token
 *     cap (a cold llama-swap load, ~100 s, is paid inside the first round trip,
 *     and that call is what runs the clock out)
 *   + closing narration, up to `NARRATION_CEILING_S`   60 s
 *   = about 190 s for a cold turn that runs the clock out and then narrates.
 *
 * The hard backstop is a provider that stops answering: connect 10 s plus a
 * 300 s read timeout is 310 s before the turn turns that into words. 330 s
 * clears that too, and matches project-command-center (330 s; conductor uses
 * 300 s). Raise this whenever one of those budgets grows.
 *
 * The ceiling is the browser's patience, not a cancel: the backend may still
 * finish the turn. A handoff therefore keeps its `Idempotency-Key` (#553), so
 * offering it again after a miss is answered from the first run's reply rather
 * than run a second time.
 */
export const COMMAND_CEILING_MS = 330_000

/**
 * Send a free-form command to the agent. Never throws: returns its commentary
 * and state, the catch-up state from a stale 409, the current state when a
 * keyed command's first run never finished, or null when no turn came
 * back at all — the agent is unavailable (no brain → 503) or the request never
 * reached it. A transport failure is null for the same reason a 503 is: both
 * mean nothing happened, and the callers already say so (#232). It must not be
 * a rejection, because this promise is discarded by the command box and
 * awaited by the hands-free loop, where an escape wedges the mic. The backend
 * is still the sole move-truth source: the agent acts only through tools, so a
 * command can never corrupt state.
 */
export async function sendCommand(
  text: string,
  version?: number,
  interactionId?: string,
  options: CommandOptions = {},
): Promise<CommandResponse | StaleStateResponse | IncompleteCommandResponse | null> {
  // The interaction id joins this turn's trace record to the transcription
  // before it and the speech after it (#317); omitted when there is none. The
  // origin is the trace's label for where the words came from (#546); omitted
  // for an ordinary command, which the backend records as the panel's.
  // A heard report rides only a spoken command that talked over the last
  // reply (#575): offsets into that reply, never its words.
  const body = {
    text,
    ...(interactionId ? { interaction_id: interactionId } : {}),
    ...(options.origin ? { origin: options.origin } : {}),
    ...(options.heard ? { heard: heardBody(options.heard) } : {}),
  }
  // One outer ceiling for every turn, an ordinary command and a handoff alike
  // (#581). A miss is null like any other turn that never came back. The timer
  // covers reading the body too, so a reply that stalls half-way is the same
  // miss rather than an empty "success".
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), options.timeoutMs ?? COMMAND_CEILING_MS)
  try {
    let res: Response
    try {
      res = await fetch('/api/command', {
        ...JSON_POST,
        // One key per request the caller may send more than once (#553): the
        // backend answers a repeat from the first run instead of running it.
        ...(options.idempotencyKey
          ? { headers: { ...JSON_POST.headers, 'Idempotency-Key': options.idempotencyKey } }
          : {}),
        body: JSON.stringify(versioned(body, version)),
        signal: controller.signal,
      })
    } catch {
      return null
    }
    const data = (await res.json().catch(() => ({}))) as unknown
    if (controller.signal.aborted) return null
    if (!res.ok) {
      if (isStaleStateResponse(data) || isIncompleteCommandResponse(data)) return data
      return null
    }
    return data as CommandResponse
  } finally {
    clearTimeout(timer)
  }
}

/** Where a command's words came from, for the trace alone (#546). `handoff`
 * is the conductor's `open`; it is a label, never a permission — the backend
 * runs the turn as the panel's either way. */
export type CommandOrigin = 'panel' | 'handoff'

/** A heard report as `/api/command` takes it (#575): the voice client's
 * fields, in snake case. */
function heardBody(heard: Heard) {
  return {
    played_ms: heard.playedMs,
    total_ms: heard.totalMs,
    heard_chars: heard.heardChars,
    total_chars: heard.totalChars,
  }
}

export interface CommandOptions {
  origin?: CommandOrigin
  /** Barge-in (#575): how much of the last spoken reply the player heard
   * before this spoken command cut it off. Never sent with a typed one. */
  heard?: Heard
  /** Give up on the turn after this long (ms). Absent: `COMMAND_CEILING_MS`. */
  timeoutMs?: number
  /** Sent as `Idempotency-Key`: the same key on every retry of one request,
   * so a retry after a timeout or reload never runs it twice (#553). */
  idempotencyKey?: string
}

export interface Settings {
  verbosity: string
  voice_output: boolean
  tier: string | null
  skill_level: number | null
  elo: number | null
  /** Whether a brain is configured at all. False is *direct mode* — Stockfish
   * only — which the UI shows as a state rather than letting the player find
   * out from a 503 on the command box. */
  agent_available?: boolean
  /** Whether the `glitch` tier can be chosen: a brain that can pick his moves
   * (#475). Absent from an older backend. */
  glitch_available?: boolean
  /** Glitch's brain (#434); absent from an older backend. */
  brain?: string
  brain_serving?: string | null
  brain_cold?: boolean
  brain_choices?: string[]
}

/** The brain setting (#434): the choice, the brain serving now (they differ
 * until the next turn boundary), whether that brain has yet to finish a turn —
 * the first one pays a model load and a cold cache — and what may be chosen.
 * No choices means the brain is fixed (or there is none): no picker. */
export interface BrainSettings {
  brain: string
  cold: boolean
  choices: string[]
}

/** The brain fields of a settings body, or null when it carries none usable. */
export function brainSettings(data: unknown): BrainSettings | null {
  if (typeof data !== 'object' || data === null) return null
  const { brain, brain_cold, brain_choices } = data as Settings
  if (typeof brain !== 'string' || !Array.isArray(brain_choices)) return null
  return {
    brain,
    cold: brain_cold === true,
    choices: brain_choices.filter((c): c is string => typeof c === 'string'),
  }
}

/** Fetch the agent-adjustable settings (the same truth the tools mutate), or
 * null when nothing usable came back — the caller keeps its "not loaded yet"
 * rendering rather than adopting a mode the server never confirmed. */
export async function fetchSettings(): Promise<Settings | null> {
  let res: Response
  try {
    res = await fetch('/api/settings')
  } catch {
    return null
  }
  if (!res.ok) return null
  return (await res.json().catch(() => null)) as Settings | null
}

/** Turn voice output on/off directly (trusted UI path — the mute button
 * shouldn't need the LLM). Returns the confirmed setting, or null if the
 * backend refused. */
export async function setVoiceOutput(enabled: boolean): Promise<boolean | null> {
  let res: Response
  try {
    res = await fetch('/api/settings/voice', {
      ...JSON_POST,
      body: JSON.stringify({ enabled }),
    })
  } catch {
    return null
  }
  if (!res.ok) return null
  const data = (await res.json().catch(() => ({}))) as { voice_output?: unknown }
  // An unreadable 200 confirmed nothing: the toggle reflects only a setting
  // the server actually reported.
  return typeof data.voice_output === 'boolean' ? data.voice_output : null
}

/** Choose Glitch's brain (#434). It takes over at the next turn boundary;
 * returns the brain settings the server confirmed, or null if it refused
 * (an id off the list, a fixed brain) or never answered. */
export async function setBrain(model: string): Promise<BrainSettings | null> {
  let res: Response
  try {
    res = await fetch('/api/settings/brain', {
      ...JSON_POST,
      body: JSON.stringify({ model }),
    })
  } catch {
    return null
  }
  if (!res.ok) return null
  return brainSettings(await res.json().catch(() => null))
}

/** What `transcribe` resolves for a recording over the voice route's size cap
 * (a 413): voice works, that clip was just too long. The vendored MicButton
 * says so and keeps a hands-free conversation listening (speech#17). */
export interface TooLong {
  tooLong: true
}

/**
 * Send recorded audio to the backend for transcription. Never throws: returns
 * the recognized text; `{ tooLong: true }` for a clip over the backend's size
 * cap (413); or null for every other way there is no text — voice unavailable
 * (no speech service → 503, speech backend down → 502), the request never
 * arriving, or a body with nothing readable in it. The hands-free loop awaits
 * this between pausing and resuming the mic, so a rejection here is a session
 * that stops listening with no diagnostic (#232); null is the shape it already
 * handles. The caller feeds the text into the same command pipeline as typed
 * input — voice never gets its own path.
 */
export async function transcribe(
  audio: Blob,
  filename = 'clip.webm',
  interactionId?: string,
): Promise<string | TooLong | null> {
  const text = await transcribeWithDeadline(audio, filename, interactionId)
  // The interaction's first milestone (#317) — and, when nothing usable came
  // back, its last: an utterance that never becomes a command is still an
  // interaction the player waited on.
  mark(interactionId, 'stt_done')
  if (typeof text !== 'string' || !text.trim()) finishInteraction(interactionId, 'no_command')
  return text
}

/**
 * Client deadline for one /api/voice/transcribe request, in milliseconds
 * (#577). A request the backend or proxy accepts but never settles is the one
 * failure the catch blocks cannot see — nothing rejects — so tap-to-talk would
 * sit on "transcribing" with the mic disabled, and nothing the person could
 * tap would end it. Same value and shape as the vendored tts.ts
 * SPEAK_DEADLINE_MS and conductor's: above the backend's own speech timeout
 * (so a slow but living upstream reports its own 502), well below any
 * proxy's.
 */
const TRANSCRIBE_DEADLINE_MS = 90_000

/** The transcript, or null once the deadline passes. Aborting makes a real
 * browser cancel the request; racing the timer is what guarantees settlement
 * for a fetch that ignores the signal. Never rejects. */
async function transcribeWithDeadline(
  audio: Blob,
  filename: string,
  interactionId: string | undefined,
): Promise<string | TooLong | null> {
  const controller = new AbortController()
  let expire = () => {}
  const expired = new Promise<null>((resolve) => {
    expire = () => resolve(null)
  })
  const deadline = setTimeout(() => {
    controller.abort()
    expire()
  }, TRANSCRIBE_DEADLINE_MS)
  try {
    return await Promise.race([
      requestTranscript(audio, filename, controller.signal, interactionId),
      expired,
    ])
  } catch {
    return null
  } finally {
    // Every exit — transcribed, unavailable, failed, expired — drops the timer.
    clearTimeout(deadline)
  }
}

async function requestTranscript(
  audio: Blob,
  filename: string,
  signal: AbortSignal,
  interactionId: string | undefined,
): Promise<string | TooLong | null> {
  const form = new FormData()
  // The filename extension tells the speech backend the container format
  // (webm from MediaRecorder push-to-talk, wav from the hands-free VAD).
  form.append('audio', audio, filename)
  let res: Response
  try {
    res = await fetch('/api/voice/transcribe', {
      method: 'POST',
      body: form,
      signal,
      ...(interactionId ? { headers: { 'X-Interaction-Id': interactionId } } : {}),
    })
  } catch {
    return null
  }
  // A clip over the backend's size cap: its own answer, so the mic can say so
  // rather than call voice unavailable.
  if (res.status === 413) return { tooLong: true }
  // Not ok otherwise covers 503 and 502: no transcript, never a throw.
  if (!res.ok) return null
  const data = (await res.json().catch(() => ({}))) as { text?: unknown }
  // A body that never parsed leaves `{}` behind. Its missing text is "no
  // transcript", not an empty utterance the loop would silently swallow.
  return typeof data.text === 'string' ? data.text : null
}

/** One half of voice in `GET /api/voice/status`: `reason` says why not, in
 * words the mic shows as they are. */
export interface VoicePart {
  ok: boolean
  reason: string | null
}

/** Whether voice can listen (STT) and speak (TTS) right now (speech#14). */
export interface VoiceStatus {
  listen: VoicePart
  speak: VoicePart
}

/** Client deadline for one /api/voice/status request, in milliseconds: the
 * backend's health checks give up after 1.5 s, and the mic tap waits on this. */
const VOICE_STATUS_DEADLINE_MS = 3_000

function voicePart(value: unknown): VoicePart | null {
  const part = value as { ok?: unknown; reason?: unknown } | null
  if (typeof part?.ok !== 'boolean') return null
  return { ok: part.ok, reason: typeof part.reason === 'string' ? part.reason : null }
}

/**
 * Ask the backend whether voice can listen and speak. Never rejects: null when
 * it can't tell (a transport failure, a non-200, a body of the wrong shape, the
 * deadline), and the vendored MicButton treats null as "keep the mic as it
 * was", never as voice down.
 */
export async function voiceStatus(): Promise<VoiceStatus | null> {
  const controller = new AbortController()
  let expire = () => {}
  const expired = new Promise<null>((resolve) => {
    expire = () => resolve(null)
  })
  const deadline = setTimeout(() => {
    controller.abort()
    expire()
  }, VOICE_STATUS_DEADLINE_MS)
  try {
    return await Promise.race([requestVoiceStatus(controller.signal), expired])
  } catch {
    return null
  } finally {
    clearTimeout(deadline)
  }
}

async function requestVoiceStatus(signal: AbortSignal): Promise<VoiceStatus | null> {
  const res = await fetch('/api/voice/status', { signal })
  if (!res.ok) return null
  const data = (await res.json()) as { listen?: unknown; speak?: unknown } | null
  const listen = voicePart(data?.listen)
  const speak = voicePart(data?.speak)
  return listen && speak ? { listen, speak } : null
}

export interface HintResponse {
  uci: string
  san: string
  from: string
  to: string
  /** The board this hint was computed for — the same counter `GameState.version`
   * carries. A search takes real time, so the caller must check this against the
   * live board before drawing anything (#218). */
  version: number
}

/** Fetch the engine's best move for the side to move, or null if the backend
 * refused (no engine → 503, game over / no moves → 409). Read-only — never
 * touches board state. */
export async function fetchHint(): Promise<HintResponse | null> {
  let res: Response
  try {
    res = await fetch('/api/game/hint')
  } catch {
    return null
  }
  if (!res.ok) return null
  return (await res.json().catch(() => null)) as HintResponse | null
}

export interface ReviewedMove extends ReviewEval {
  san: string
  uci: string
  color: 'white' | 'black'
  cp_loss: number
  classification: 'good' | 'inaccuracy' | 'mistake' | 'blunder'
  /** The engine's preferred move from the same position, in SAN. */
  best: string
  accuracy: number
  /** The move number as the board counts it (a FEN-resumed game counts on). */
  move_number: number
}

/** One point of the evaluation graph (#528), always from the player's side. */
export interface ReviewEval {
  /** Centipawns, positive when the player is better, ceiled at ±1000. */
  player_eval_cp: number
  /** A mate on the board: who delivers it, in how many (0: it is mate). */
  mate: { in: number; for: 'player' | 'glitch' } | null
}

export interface GameReview {
  moves: ReviewedMove[]
  /** Per-color accuracy percentage (0–100). */
  accuracy: Record<string, number>
  /** Per-color classification counts. */
  counts: Record<string, Record<string, number>>
  /** The side every `player_eval_cp` is measured from. */
  player_color: 'white' | 'black'
  /** The root position's evaluation, before the first reviewed move. */
  start: ReviewEval
}

/** Fetch the whole-game review, or null if the backend refused (no engine →
 * 503, no moves yet → 409). Read-only — never touches board state. */
export async function fetchReview(): Promise<GameReview | null> {
  let res: Response
  try {
    res = await fetch('/api/game/review')
  } catch {
    return null
  }
  if (!res.ok) return null
  return (await res.json().catch(() => null)) as GameReview | null
}

/** Fetch the game so far as PGN, or null if the backend refused. Read-only —
 * never touches board state. */
export async function fetchPgn(): Promise<string | null> {
  let res: Response
  try {
    res = await fetch('/api/game/pgn')
  } catch {
    return null
  }
  if (!res.ok) return null
  const data = (await res.json().catch(() => ({}))) as { pgn?: unknown }
  // "No transcript" beats handing the clipboard the string "undefined".
  return typeof data.pgn === 'string' ? data.pgn : null
}

/**
 * One thing that happened inside one turn, live (`backend/.../progress.py`).
 * `name` is read according to `kind`: a tool name, a coordinator phase, or one
 * of the brain's two phases. `begin`/`end` bracket the turn and carry none.
 *
 * `correlation_id` identifies the interaction — the same id the backend's turn
 * trace records — which is what lets a client tell one turn's events from the
 * next one's, and ignore a late `end` for a turn it is no longer showing.
 */
export interface ProgressEvent {
  correlation_id: string
  turn_id: number
  kind: 'begin' | 'tool' | 'phase' | 'brain' | 'end'
  name: string
}

/** What arrives on the broadcast channel: the authoritative board document, an
 * ephemeral note about the turn currently changing it, the panel's reply once
 * the turn has one, or the settings after one changed (#458). Discriminated by
 * `type` — a client that only wants the board ignores the rest. */
export type SocketMessage =
  | { type: 'state'; state: GameState }
  | { type: 'progress'; progress: ProgressEvent }
  | { type: 'reply'; reply: PanelReply }
  | { type: 'settings'; settings: Settings }

/** URL of the backend's one-way broadcast channel (state + live progress). */
export function stateSocketUrl(): string {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws'
  return `${proto}://${location.host}/ws`
}
