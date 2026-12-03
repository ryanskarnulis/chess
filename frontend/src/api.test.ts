import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  fetchPgn,
  fetchReview,
  fetchSettings,
  fetchState,
  COMMAND_CEILING_MS,
  sendCommand,
  setBrain,
  transcribe,
} from './api'
import { beginInteraction, resetInteractions } from './voiceTiming'

// Direct coverage for the client's never-rejects contract on the helpers whose
// callers can't exercise the fetch layer: ReviewPanel and PostGameModal mock
// this module wholesale, and the state/settings loaders run in mount effects
// that discard their promise — so a rejection from any of them is an unhandled
// escape with no feedback at all. The failure modes are the ones #231/#232
// established for moves, commands and transcription: a refused connection
// during a container redeploy, a gateway error page, a truncated body.
// The other helpers' contracts are pinned at the caller in useGame.test.tsx,
// where the null-handling they feed is also under test.

afterEach(() => {
  resetInteractions()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

function fetchAnswers(answer: () => Promise<unknown>) {
  vi.stubGlobal('fetch', vi.fn(answer))
}

const REFUSED_CONNECTION = () => Promise.reject(new TypeError('Failed to fetch'))
const GATEWAY_ERROR_PAGE = () =>
  Promise.resolve({
    ok: false,
    status: 502,
    json: () => Promise.reject(new SyntaxError('Unexpected token <')),
  })
const TRUNCATED_OK_BODY = () =>
  Promise.resolve({
    ok: true,
    status: 200,
    json: () => Promise.reject(new SyntaxError('Unexpected end of JSON input')),
  })

describe('api helpers resolve to their failure shape instead of rejecting', () => {
  const helpers: [string, () => Promise<unknown>][] = [
    ['fetchState', fetchState],
    ['fetchSettings', fetchSettings],
    ['fetchReview', fetchReview],
    ['fetchPgn', fetchPgn],
    ['setBrain', () => setBrain('gemma-4-12b')],
  ]

  for (const [name, call] of helpers) {
    it(`${name} resolves null when the request never reaches the server`, async () => {
      fetchAnswers(REFUSED_CONNECTION)
      await expect(call()).resolves.toBeNull()
    })

    it(`${name} resolves null on a gateway error whose body is not JSON`, async () => {
      fetchAnswers(GATEWAY_ERROR_PAGE)
      await expect(call()).resolves.toBeNull()
    })

    it(`${name} resolves null on a 200 whose body never parses`, async () => {
      fetchAnswers(TRUNCATED_OK_BODY)
      await expect(call()).resolves.toBeNull()
    })
  }

  it('fetchPgn resolves null when the body carries no pgn string', async () => {
    // "No transcript" beats handing the clipboard the string "undefined".
    fetchAnswers(() =>
      Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({}) }),
    )
    await expect(fetchPgn()).resolves.toBeNull()
  })
})

describe('setBrain', () => {
  it('posts the model and returns the brain the server confirmed', async () => {
    const fetchMock = vi.fn(() =>
      Promise.resolve({
        ok: true,
        status: 200,
        json: () =>
          Promise.resolve({
            brain: 'gemma-4-12b',
            brain_serving: 'gemma-4-26b-a4b',
            brain_cold: true,
            brain_choices: ['gemma-4-12b', 'gemma-4-26b-a4b'],
          }),
      }),
    )
    vi.stubGlobal('fetch', fetchMock)
    await expect(setBrain('gemma-4-12b')).resolves.toEqual({
      brain: 'gemma-4-12b',
      cold: true,
      choices: ['gemma-4-12b', 'gemma-4-26b-a4b'],
    })
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/settings/brain',
      expect.objectContaining({ method: 'POST', body: JSON.stringify({ model: 'gemma-4-12b' }) }),
    )
  })

  for (const status of [409, 422]) {
    it(`resolves null when the server refuses (${status})`, async () => {
      fetchAnswers(() =>
        Promise.resolve({ ok: false, status, json: () => Promise.resolve({ detail: 'no' }) }),
      )
      await expect(setBrain('gemma-4-12b')).resolves.toBeNull()
    })
  }
})

// A fetch that answers only when told, and fails the way the browser's does
// when the request is aborted.
function hangingFetch() {
  return vi.fn(
    (_url: string, init?: { signal?: AbortSignal }) =>
      new Promise((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () =>
          reject(new DOMException('The operation was aborted.', 'AbortError')),
        )
      }),
  )
}

describe('sendCommand (#546)', () => {
  const sentBody = (fetchMock: ReturnType<typeof vi.fn>, call = 0) =>
    JSON.parse(String(fetchMock.mock.calls[call][1].body))

  it('sends no origin unless one is named, so an ordinary command stays the panel’s', async () => {
    const fetchMock = vi.fn((_url: string, _init: RequestInit) =>
      Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ commentary: '' }) }),
    )
    vi.stubGlobal('fetch', fetchMock)
    await sendCommand('play e4', 3, 'abc123abc123')
    expect(sentBody(fetchMock)).toEqual({ text: 'play e4', interaction_id: 'abc123abc123', version: 3 })
    await sendCommand('let us play', undefined, undefined, { origin: 'handoff' })
    expect(sentBody(fetchMock, 1)).toEqual({
      text: 'let us play',
      origin: 'handoff',
    })
  })

  it('sends a heard report in snake case, and nothing when there is none (#575)', async () => {
    const fetchMock = vi.fn((_url: string, _init: RequestInit) =>
      Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ commentary: '' }) }),
    )
    vi.stubGlobal('fetch', fetchMock)
    const heard = { playedMs: 1000, totalMs: 4000, heardChars: 25, totalChars: 100 }
    await sendCommand('what was the rest?', 3, 'abc123abc123', { heard })
    expect(sentBody(fetchMock)).toEqual({
      text: 'what was the rest?',
      interaction_id: 'abc123abc123',
      heard: { played_ms: 1000, total_ms: 4000, heard_chars: 25, total_chars: 100 },
      version: 3,
    })
    await sendCommand('play e4', 3)
    expect(sentBody(fetchMock, 1)).not.toHaveProperty('heard')
  })

  it('sends an Idempotency-Key only when given one (#553)', async () => {
    const fetchMock = vi.fn((_url: string, _init: RequestInit) =>
      Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ commentary: '' }) }),
    )
    vi.stubGlobal('fetch', fetchMock)
    await sendCommand('play e4', undefined, undefined, { idempotencyKey: 'k-1' })
    await sendCommand('play e4')
    const headers = (call: number) => fetchMock.mock.calls[call][1].headers as Record<string, string>
    expect(headers(0)).toEqual({ 'Content-Type': 'application/json', 'Idempotency-Key': 'k-1' })
    expect(headers(1)).toEqual({ 'Content-Type': 'application/json' })
  })

  it('hands back the state of a keyed command whose first run never finished', async () => {
    const body = { detail: 'that command did not complete', incomplete: true, state: { version: 2 } }
    vi.stubGlobal(
      'fetch',
      vi.fn(() => Promise.resolve({ ok: false, status: 409, json: () => Promise.resolve(body) })),
    )
    await expect(sendCommand('hi', undefined, undefined, { idempotencyKey: 'k' })).resolves.toEqual(
      body,
    )
  })

  it('gives up with null when the turn outlasts the timeout, and aborts the request', async () => {
    vi.useFakeTimers()
    const fetchMock = hangingFetch()
    vi.stubGlobal('fetch', fetchMock)
    const pending = sendCommand('hi', undefined, undefined, { timeoutMs: 30_000 })
    await vi.advanceTimersByTimeAsync(29_999)
    expect(fetchMock.mock.calls[0][1]?.signal?.aborted).toBe(false)
    await vi.advanceTimersByTimeAsync(1)
    await expect(pending).resolves.toBeNull()
    expect(fetchMock.mock.calls[0][1]?.signal?.aborted).toBe(true)
  })

  it('counts a reply that stalls while its body is read as a miss, not a success', async () => {
    vi.useFakeTimers()
    vi.stubGlobal(
      'fetch',
      vi.fn((_url: string, init: { signal: AbortSignal }) =>
        Promise.resolve({
          ok: true,
          status: 200,
          // Headers arrived; the body never does, and the abort ends it.
          json: () =>
            new Promise((_resolve, reject) =>
              init.signal.addEventListener('abort', () => reject(new Error('aborted'))),
            ),
        }),
      ),
    )
    const pending = sendCommand('hi', undefined, undefined, { timeoutMs: 30_000 })
    await vi.advanceTimersByTimeAsync(30_000)
    await expect(pending).resolves.toBeNull()
  })

  it('does not abort a turn that answers in time, and leaves no timer running', async () => {
    vi.useFakeTimers()
    const answer = { commentary: 'ok', tool_results: [], state: {}, speak: false }
    vi.stubGlobal(
      'fetch',
      vi.fn(() => Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve(answer) })),
    )
    await expect(
      sendCommand('hi', undefined, undefined, { timeoutMs: 30_000 }),
    ).resolves.toEqual(answer)
    await expect(sendCommand('hi')).resolves.toEqual(answer)
    expect(vi.getTimerCount()).toBe(0)
  })

  it('gives an ordinary command the same ceiling, then null, and not before (#581)', async () => {
    vi.useFakeTimers()
    const fetchMock = hangingFetch()
    vi.stubGlobal('fetch', fetchMock)
    const pending = sendCommand('hi')
    await vi.advanceTimersByTimeAsync(COMMAND_CEILING_MS - 1)
    expect(fetchMock.mock.calls[0][1]?.signal?.aborted).toBe(false)
    await vi.advanceTimersByTimeAsync(1)
    await expect(pending).resolves.toBeNull()
    expect(fetchMock.mock.calls[0][1]?.signal?.aborted).toBe(true)
  })

  it('keeps the ceiling above the backend worst case: a cold turn and a stalled provider', () => {
    // 60 s planning clock + ~30 s capped round trip + 60 s narration ceiling
    // (a cold ~100 s load sits inside the first round trip), and a stalled
    // provider's 10 s connect + 300 s read.
    expect(COMMAND_CEILING_MS).toBeGreaterThan(60_000 + 30_000 + 60_000 + 100_000)
    expect(COMMAND_CEILING_MS).toBeGreaterThan(10_000 + 300_000)
  })
})

describe('transcribe (#577)', () => {
  const clip = () => new Blob(['x'], { type: 'audio/wav' })

  /** The outcomes the latency telemetry reported, one per finished interaction. */
  function reportedOutcomes(fetchMock: ReturnType<typeof vi.fn>) {
    return fetchMock.mock.calls
      .filter(([url]) => url === '/api/telemetry/voice')
      .map(([, init]) => JSON.parse(String((init as RequestInit).body)))
  }

  it('resolves the text the server heard', async () => {
    fetchAnswers(() =>
      Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ text: 'e4' }) }),
    )
    await expect(transcribe(clip())).resolves.toBe('e4')
  })

  it('resolves too-long on a 413 (a clip over the size cap) without throwing (speech#17)', async () => {
    fetchAnswers(() =>
      Promise.resolve({
        ok: false,
        status: 413,
        json: () => Promise.resolve({ detail: 'Audio upload too large' }),
      }),
    )
    await expect(transcribe(clip())).resolves.toEqual({ tooLong: true })
  })

  it('ends a too-long clip\'s interaction as no command, after stt_done', async () => {
    const fetchMock = vi.fn((url: string) =>
      Promise.resolve(
        url === '/api/voice/transcribe'
          ? new Response('{"detail":"Audio upload too large"}', { status: 413 })
          : new Response(null, { status: 204 }),
      ),
    )
    vi.stubGlobal('fetch', fetchMock)
    const id = beginInteraction('voice')
    await expect(transcribe(clip(), 'clip.wav', id)).resolves.toEqual({ tooLong: true })
    await vi.waitFor(() => expect(reportedOutcomes(fetchMock)).toHaveLength(1))
    const [report] = reportedOutcomes(fetchMock)
    expect(report.outcome).toBe('no_command')
    expect(Object.keys(report.marks)).toContain('stt_done')
  })

  it('still resolves null on the other refusals (503, 502)', async () => {
    for (const status of [503, 502]) {
      fetchAnswers(() => Promise.resolve(new Response('{}', { status })))
      await expect(transcribe(clip())).resolves.toBeNull()
    }
  })

  it('gives up on a request that never answers at 90 s, aborting it', async () => {
    vi.useFakeTimers()
    let signal: AbortSignal | undefined
    const fetchMock = vi.fn((url: string, init?: RequestInit) => {
      if (url === '/api/voice/transcribe') {
        signal = init?.signal ?? undefined
        return new Promise<Response>(() => {}) // accepted, never answered
      }
      return Promise.resolve(new Response(null, { status: 204 }))
    })
    vi.stubGlobal('fetch', fetchMock)

    const id = beginInteraction('voice')
    let settled: Awaited<ReturnType<typeof transcribe>> | undefined
    void transcribe(clip(), 'clip.wav', id).then((text) => (settled = text))

    await vi.advanceTimersByTimeAsync(89_999)
    expect(settled).toBeUndefined()
    expect(signal?.aborted).toBe(false)

    await vi.advanceTimersByTimeAsync(1)
    expect(settled).toBeNull()
    expect(signal?.aborted).toBe(true)
    // The latency marks still fire: stt_done, then the interaction is ended.
    const [report] = reportedOutcomes(fetchMock)
    expect(report.outcome).toBe('no_command')
    expect(Object.keys(report.marks)).toContain('stt_done')
  })

  it('gives up on a fetch that ignores the abort signal too', async () => {
    vi.useFakeTimers()
    vi.stubGlobal(
      'fetch',
      vi.fn(() => new Promise<Response>(() => {})),
    )
    const result = transcribe(clip())
    await vi.advanceTimersByTimeAsync(90_000)
    await expect(result).resolves.toBeNull()
  })

  it('clears the deadline timer once the request settles', async () => {
    vi.useFakeTimers()
    fetchAnswers(() =>
      Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ text: 'hi' }) }),
    )
    await expect(transcribe(clip())).resolves.toBe('hi')
    expect(vi.getTimerCount()).toBe(0)
  })
})
