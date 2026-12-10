import { StrictMode } from 'react'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import { type GameState } from './api'
import type { BoardProps } from './Board'

vi.mock('./tts', () => ({ playText: vi.fn(), stopPlayback: vi.fn() }))

// Chessground refuses synthetic events (`isTrusted`), so what the board is
// *offered* cannot be read back out of its DOM. The real board still renders —
// this only records the props on the way through.
const boardProps = vi.hoisted(() => [] as BoardProps[])
vi.mock('./Board', async (importOriginal) => {
  const actual = await importOriginal<typeof import('./Board')>()
  return {
    Board: (props: BoardProps) => {
      boardProps.push(props)
      return <actual.Board {...props} />
    },
  }
})

const START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'

function state(overrides: Partial<GameState> = {}): GameState {
  return {
    fen: START_FEN,
    turn: 'white',
    player_color: 'white',
    game_over: false,
    outcome: null,
    history: [],
    fens: [START_FEN],
    captured: { white: [], black: [] },
    legal_moves: ['e4'],
    dests: { e2: ['e3', 'e4'] },
    ...overrides,
  }
}

class FakeWebSocket {
  static instances: FakeWebSocket[] = []
  onmessage: ((ev: { data: string }) => void) | null = null
  close = vi.fn()
  url: string
  constructor(url: string) {
    this.url = url
    FakeWebSocket.instances.push(this)
  }
  /** Push one server frame, as the backend's broadcast would. */
  emit(data: unknown) {
    act(() => this.onmessage?.({ data: JSON.stringify(data) }))
  }
}

function stubMatchMedia(matches: boolean) {
  vi.stubGlobal(
    'matchMedia',
    vi.fn(() => ({
      matches,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    })),
  )
}

// What /api/state serves; tests reassign to render App against a position.
let served: GameState
let fetchMock: ReturnType<typeof vi.fn>

beforeEach(() => {
  boardProps.length = 0
  FakeWebSocket.instances = []
  served = state()
  vi.stubGlobal('WebSocket', FakeWebSocket)
  fetchMock = vi.fn((url: string) => {
    const path = String(url)
    const body = path.includes('/api/settings')
      ? {
          verbosity: 'normal',
          voice_output: false,
          tier: 'casual',
          skill_level: null,
          elo: null,
        }
      : path.includes('/api/command')
        ? { commentary: '', tool_results: [], state: served, speak: false }
        : path.includes('/api/game/')
          ? { state: served }
          : served
    return Promise.resolve({ ok: true, json: () => Promise.resolve(body) })
  })
  vi.stubGlobal('fetch', fetchMock)
})

afterEach(() => {
  vi.unstubAllGlobals()
  window.history.replaceState({}, '', '/')
})

// Answer on a real timer rather than instantly, the way a fetch over a wire
// answers. An instant mock lands inside `act`'s own flush loop, which is why
// "wait for the container, then assert its content" usually passes and only
// falls over under load — a delay makes the pre-fetch render observable every
// run instead of on CI's bad days.
const RESPONSE_DELAY_MS = 50

function deferState() {
  const respond = fetchMock.getMockImplementation()!
  fetchMock.mockImplementation(async (url: string) => {
    await new Promise((resolve) => setTimeout(resolve, RESPONSE_DELAY_MS))
    return respond(url)
  })
}

/** Open the Game menu from the bar, once the bar is up. */
async function openGameMenu() {
  fireEvent.click(await screen.findByRole('button', { name: /^game$/i }))
  return screen.getByRole('dialog', { name: 'Game' })
}

// The conductor hands a user off to chess by navigating here with the thing
// they actually said (`/?intent=…`); we run it through the agent so Glitch
// opens the session already acting on it. The words stay in the URL until the
// agent has run them (#546), so a model that is down loses nothing.
describe('conductor handoff (?intent=)', () => {
  const commandCalls = () =>
    fetchMock.mock.calls.filter(([url]) => String(url).includes('/api/command'))
  const commandBody = (index: number) => JSON.parse(String(commandCalls()[index][1].body))
  const commandKey = (index: number) =>
    (commandCalls()[index][1].headers as Record<string, string>)['Idempotency-Key']
  const intentParam = () => new URLSearchParams(window.location.search).get('intent')
  const keyParam = () => new URLSearchParams(window.location.search).get('intent_key')

  const commandOk = () => ({ commentary: 'Playing black.', tool_results: [], state: served })
  const answerOk = () =>
    Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve(commandOk()) })
  const answer503 = () =>
    Promise.resolve({ ok: false, status: 503, json: () => Promise.resolve({}) })

  /** Route `/api/command` through `onCommand`, leaving every other path as the
   * default mock answers it. */
  function commandsAnswer(onCommand: (init: { signal?: AbortSignal }) => Promise<unknown>) {
    const respond = fetchMock.getMockImplementation()!
    fetchMock.mockImplementation((url: string, init: { signal?: AbortSignal }) =>
      String(url).includes('/api/command') ? onCommand(init) : respond(url),
    )
  }

  it('runs the intent through the agent, labelled as a handoff', async () => {
    window.history.replaceState({}, '', '/?intent=play%20e4')
    render(<App />)
    await waitFor(() => expect(commandCalls()).toHaveLength(1))
    expect(commandCalls()[0][1]).toMatchObject({ method: 'POST' })
    expect(commandBody(0)).toMatchObject({
      text: 'play e4',
      origin: 'handoff',
      interaction_id: expect.stringMatching(/^[0-9a-f]{12}$/),
    })
  })

  it('keeps the intent in the URL while the command is in flight, and drops it on success', async () => {
    window.history.replaceState({}, '', '/?intent=play%20e4')
    let answer: () => void = () => {}
    commandsAnswer(
      () =>
        new Promise((resolve) => {
          answer = () => resolve({ ok: true, status: 200, json: () => Promise.resolve(commandOk()) })
        }),
    )
    render(<App />)
    await waitFor(() => expect(commandCalls()).toHaveLength(1))
    // A reload here would retry it: the words are still there.
    expect(intentParam()).toBe('play e4')
    await act(async () => answer())
    await waitFor(() => expect(window.location.search).toBe(''))
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('leaves other query parameters alone when it drops the intent', async () => {
    window.history.replaceState({}, '', '/?a=1&intent=play%20e4#top')
    render(<App />)
    await waitFor(() => expect(window.location.search).toBe('?a=1'))
    expect(window.location.hash).toBe('#top')
  })

  it('fires exactly once under StrictMode double-mount', async () => {
    window.history.replaceState({}, '', '/?intent=play%20e4')
    render(
      <StrictMode>
        <App />
      </StrictMode>,
    )
    await waitFor(() => expect(commandCalls()).toHaveLength(1))
    // Give a second effect pass room to double-fire before asserting it didn't.
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(commandCalls()).toHaveLength(1)
  })

  it('sends nothing when there is no intent', async () => {
    render(<App />)
    await waitFor(() => expect(document.querySelector('.move-strip')).toBeInTheDocument())
    expect(commandCalls()).toHaveLength(0)
  })

  it('ignores a blank intent', async () => {
    window.history.replaceState({}, '', '/?intent=%20%20')
    render(<App />)
    await waitFor(() => expect(document.querySelector('.move-strip')).toBeInTheDocument())
    expect(commandCalls()).toHaveLength(0)
    expect(window.location.search).toBe('')
  })

  describe('when the agent does not answer', () => {
    it('keeps the intent, says so, and offers a retry that runs it again and then clears it', async () => {
      window.history.replaceState({}, '', '/?intent=play%20as%20black')
      let outcomes = [answer503, answerOk]
      commandsAnswer(() => outcomes.shift()!())
      render(<App />)

      const alert = await screen.findByRole('alert')
      expect(alert).toHaveTextContent(/didn.t go through/i)
      expect(intentParam()).toBe('play as black')
      expect(commandCalls()).toHaveLength(1)

      fireEvent.click(within(alert).getByRole('button', { name: 'Retry' }))
      await waitFor(() => expect(commandCalls()).toHaveLength(2))
      // The same words, the same label.
      expect(commandBody(1)).toMatchObject({ text: 'play as black', origin: 'handoff' })
      await waitFor(() => expect(window.location.search).toBe(''))
      expect(screen.queryByRole('alert')).not.toBeInTheDocument()
      outcomes = []
    })

    it('counts a model that is down as a failure although the backend answered 200', async () => {
      window.history.replaceState({}, '', '/?intent=play%20as%20black')
      const down = () =>
        Promise.resolve({
          ok: true,
          status: 200,
          json: () =>
            Promise.resolve({ ...commandOk(), commentary: 'Say it again.', retryable: true }),
        })
      const outcomes = [down, answerOk]
      commandsAnswer(() => outcomes.shift()!())
      render(<App />)

      const alert = await screen.findByRole('alert')
      expect(intentParam()).toBe('play as black')
      fireEvent.click(within(alert).getByRole('button', { name: 'Retry' }))
      await waitFor(() => expect(window.location.search).toBe(''))
      expect(commandCalls()).toHaveLength(2)
    })

    it('offers the retry again when the retry fails too, still holding the intent', async () => {
      window.history.replaceState({}, '', '/?intent=play%20as%20black')
      commandsAnswer(answer503)
      render(<App />)
      fireEvent.click(
        within(await screen.findByRole('alert')).getByRole('button', { name: 'Retry' }),
      )
      await waitFor(() => expect(commandCalls()).toHaveLength(2))
      expect(await screen.findByRole('alert')).toBeInTheDocument()
      expect(intentParam()).toBe('play as black')
    })

    it('never has two in flight: a second tap while one is running sends nothing', async () => {
      window.history.replaceState({}, '', '/?intent=play%20as%20black')
      let outcomes: (() => Promise<unknown>)[] = [answer503]
      let release: () => void = () => {}
      commandsAnswer(() => {
        const next = outcomes.shift()
        if (next) return next()
        return new Promise((resolve) => {
          release = () => resolve({ ok: true, status: 200, json: () => Promise.resolve(commandOk()) })
        })
      })
      render(<App />)
      const retry = within(await screen.findByRole('alert')).getByRole('button', { name: 'Retry' })
      // Two taps in the same tick, before the page has re-rendered.
      act(() => {
        retry.click()
        retry.click()
      })
      await waitFor(() => expect(commandCalls()).toHaveLength(2))
      await new Promise((resolve) => setTimeout(resolve, 20))
      expect(commandCalls()).toHaveLength(2)
      await act(async () => release())
      await waitFor(() => expect(window.location.search).toBe(''))
      outcomes = []
    })

    it('keeps waiting on a command that has not answered: there is no ceiling', async () => {
      window.history.replaceState({}, '', '/?intent=play%20as%20black')
      commandsAnswer(
        (init) =>
          new Promise((_resolve, reject) =>
            init.signal?.addEventListener('abort', () => reject(new Error('aborted'))),
          ),
      )
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
      try {
        render(<App />)
        await act(async () => {
          await vi.advanceTimersByTimeAsync(2 * 60 * 60 * 1000)
        })
        expect(commandCalls()).toHaveLength(1)
        expect(screen.queryByRole('alert')).not.toBeInTheDocument()
        expect(intentParam()).toBe('play as black')
      } finally {
        vi.useRealTimers()
      }
    })

    it('tries again on a reload, because the intent is still in the URL', async () => {
      window.history.replaceState({}, '', '/?intent=play%20as%20black')
      const outcomes = [answer503, answerOk]
      commandsAnswer(() => outcomes.shift()!())
      const first = render(<App />)
      await screen.findByRole('alert')
      first.unmount()
      render(<App />)
      await waitFor(() => expect(window.location.search).toBe(''))
      expect(commandCalls()).toHaveLength(2)
    })

    it('lets the person give the request up, which drops it from the URL', async () => {
      window.history.replaceState({}, '', '/?intent=play%20as%20black')
      commandsAnswer(answer503)
      render(<App />)
      fireEvent.click(
        within(await screen.findByRole('alert')).getByRole('button', { name: 'Dismiss' }),
      )
      expect(window.location.search).toBe('')
      expect(screen.queryByRole('alert')).not.toBeInTheDocument()
      expect(commandCalls()).toHaveLength(1)
    })
  })

  // One idempotency key per intent (#553): the backend answers a repeat of a
  // key from its first run, so a retry of a turn that did run never runs twice.
  describe('idempotency key', () => {
    it('sends one, and keeps it in the URL beside the intent until it is spent', async () => {
      window.history.replaceState({}, '', '/?intent=play%20e4')
      let answer: () => void = () => {}
      commandsAnswer(
        () =>
          new Promise((resolve) => {
            answer = () => resolve({ ok: true, status: 200, json: () => Promise.resolve(commandOk()) })
          }),
      )
      render(<App />)
      await waitFor(() => expect(commandCalls()).toHaveLength(1))
      expect(commandKey(0)).toMatch(/^[0-9a-f]{32}$/)
      expect(keyParam()).toBe(commandKey(0))
      await act(async () => answer())
      await waitFor(() => expect(window.location.search).toBe(''))
    })

    it('sends the same key on a Retry', async () => {
      window.history.replaceState({}, '', '/?intent=play%20as%20black')
      const outcomes = [answer503, answerOk]
      commandsAnswer(() => outcomes.shift()!())
      render(<App />)
      fireEvent.click(
        within(await screen.findByRole('alert')).getByRole('button', { name: 'Retry' }),
      )
      await waitFor(() => expect(commandCalls()).toHaveLength(2))
      expect(commandKey(1)).toBe(commandKey(0))
    })

    it('sends the same key after a reload, because it rides in the URL', async () => {
      window.history.replaceState({}, '', '/?intent=play%20as%20black')
      const outcomes = [answer503, answerOk]
      commandsAnswer(() => outcomes.shift()!())
      const first = render(<App />)
      await screen.findByRole('alert')
      first.unmount()
      render(<App />)
      await waitFor(() => expect(commandCalls()).toHaveLength(2))
      expect(commandKey(1)).toBe(commandKey(0))
    })

    it('uses the key already in the URL, and replaces one the backend would refuse', async () => {
      window.history.replaceState({}, '', '/?intent=play%20e4&intent_key=abc-123')
      const view = render(<App />)
      await waitFor(() => expect(commandCalls()).toHaveLength(1))
      expect(commandKey(0)).toBe('abc-123')
      await waitFor(() => expect(window.location.search).toBe(''))
      view.unmount()

      window.history.replaceState({}, '', `/?intent=play%20e4&intent_key=${'x'.repeat(65)}`)
      render(<App />)
      await waitFor(() => expect(commandCalls()).toHaveLength(2))
      expect(commandKey(1)).toMatch(/^[0-9a-f]{32}$/)
    })

    it('gives a new handoff a new key', async () => {
      window.history.replaceState({}, '', '/?intent=play%20e4')
      const view = render(<App />)
      await waitFor(() => expect(window.location.search).toBe(''))
      view.unmount()
      window.history.replaceState({}, '', '/?intent=play%20e4')
      render(<App />)
      await waitFor(() => expect(commandCalls()).toHaveLength(2))
      expect(commandKey(1)).not.toBe(commandKey(0))
    })

    it('drops the intent without resending when the first attempt never finished', async () => {
      window.history.replaceState({}, '', '/?intent=play%20as%20black')
      commandsAnswer(() =>
        Promise.resolve({
          ok: false,
          status: 409,
          json: () =>
            Promise.resolve({
              detail: 'that command did not complete',
              incomplete: true,
              state: served,
            }),
        }),
      )
      render(<App />)
      await waitFor(() => expect(window.location.search).toBe(''))
      expect(screen.queryByRole('alert')).not.toBeInTheDocument()
      await new Promise((resolve) => setTimeout(resolve, 20))
      expect(commandCalls()).toHaveLength(1)
    })
  })

  it('does not send it again once it has succeeded: re-render, back navigation, remount', async () => {
    window.history.replaceState({}, '', '/?intent=play%20e4')
    const view = render(<App />)
    await waitFor(() => expect(window.location.search).toBe(''))
    view.rerender(<App />)
    act(() => {
      window.dispatchEvent(new PopStateEvent('popstate'))
    })
    view.unmount()
    render(<App />)
    await waitFor(() => expect(document.querySelector('.move-strip')).toBeInTheDocument())
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(commandCalls()).toHaveLength(1)
  })

  // Conductor marks a handoff said aloud with `spoken=1` (#583): its reply is
  // owed to the person's ears even when the answer never comes back to this tab.
  describe('a spoken handoff (spoken=1)', () => {
    /** Spoken replies on; the handoff's connection drops; returns its key. */
    async function handedOffAndDropped(search: string) {
      const { playText } = await import('./tts')
      vi.mocked(playText).mockClear()
      const respond = fetchMock.getMockImplementation()!
      fetchMock.mockImplementation((url: string) => {
        const path = String(url)
        if (path.includes('/api/command')) return Promise.reject(new TypeError('network error'))
        if (path.includes('/api/settings'))
          return Promise.resolve({
            ok: true,
            json: () => Promise.resolve({ verbosity: 'normal', voice_output: true, tier: 'casual' }),
          })
        return respond(url)
      })
      window.history.replaceState({}, '', search)
      render(<App />)
      await screen.findByRole('alert')
      return { key: commandKey(0), playText: vi.mocked(playText) }
    }
    const lateReply = (key: string) => ({
      type: 'reply',
      reply: { text: 'You are black.', game_id: served.game_id, seq: 1, idempotency_key: key },
    })

    it('speaks the late reply to its own request, once', async () => {
      const { key, playText } = await handedOffAndDropped('/?intent=play%20as%20black&spoken=1')
      // The mark stays beside the words until they are answered, so a reload keeps it.
      expect(new URLSearchParams(window.location.search).get('spoken')).toBe('1')
      FakeWebSocket.instances[0].emit(lateReply(key))
      expect(playText).toHaveBeenCalledTimes(1)
      expect(playText).toHaveBeenCalledWith('You are black.')
    })

    it('only shows it when the handoff was typed', async () => {
      const { key, playText } = await handedOffAndDropped('/?intent=play%20as%20black')
      FakeWebSocket.instances[0].emit(lateReply(key))
      expect(await screen.findByText('You are black.')).toBeInTheDocument()
      expect(playText).not.toHaveBeenCalled()
    })

    it('drops the mark with the words', async () => {
      window.history.replaceState({}, '', '/?intent=play%20e4&spoken=1')
      render(<App />)
      await waitFor(() => expect(window.location.search).toBe(''))
    })
  })
})

describe('App layout', () => {
  // One layout at every viewport: the stacked layout (agent bubble, board,
  // move strip, bottom bar) is the app — there is no separate desktop tree.
  it.each([
    ['narrow viewports', true],
    ['wide viewports', false],
  ])('shows the single stacked layout on %s', async (_label, matches) => {
    stubMatchMedia(matches)
    render(<App />)
    await waitFor(() =>
      expect(screen.getByRole('navigation', { name: /game controls/i })).toBeInTheDocument(),
    )
    expect(screen.getByRole('button', { name: /hint/i })).toBeInTheDocument()
    // The agent bubble stages the commentary next to the spider mascot.
    expect(document.querySelector('.spider-icon')).toBeInTheDocument()
    expect(document.querySelector('.move-strip')).toBeInTheDocument()
    // No desktop-only side panels anywhere.
    expect(screen.queryByRole('complementary')).not.toBeInTheDocument()
  })

  it('opens the Game menu from the bar, and closes it from there too', async () => {
    stubMatchMedia(false)
    render(<App />)
    const bar = await screen.findByRole('navigation', { name: /game controls/i })
    expect(bar.querySelectorAll('button')).toHaveLength(3)
    await openGameMenu()
    expect(screen.getByRole('button', { name: /new game/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /^game$/i })).toHaveAttribute('aria-expanded', 'true')
    fireEvent.click(screen.getByRole('button', { name: /^game$/i }))
    expect(screen.queryByRole('dialog', { name: 'Game' })).not.toBeInTheDocument()
  })

  // Voice output is a setting now: it left the command row for the menu.
  it('keeps the voice switch in the menu, not the command row', async () => {
    render(<App />)
    await screen.findByRole('navigation', { name: /game controls/i })
    expect(screen.queryByRole('button', { name: /voice output/i })).not.toBeInTheDocument()
    await openGameMenu()
    await waitFor(() =>
      expect(screen.getByRole('switch', { name: /spoken replies/i })).toBeInTheDocument(),
    )
  })

  it('keeps talking over replies off until the player turns it on, and remembers it', async () => {
    localStorage.removeItem('chess-barge-in')
    render(<App />)
    await screen.findByRole('navigation', { name: /game controls/i })
    await openGameMenu()
    const toggle = await screen.findByRole('switch', { name: /talk over replies/i })
    expect(toggle).toHaveAttribute('aria-checked', 'false')
    fireEvent.click(toggle)
    expect(toggle).toHaveAttribute('aria-checked', 'true')
    expect(localStorage.getItem('chess-barge-in')).toBe('on')
    localStorage.removeItem('chess-barge-in')
  })
})

describe('stepping back through moves', () => {
  it('says which move is on the board and how to return', async () => {
    served = state({
      history: ['e4', 'e5', 'Nf3'],
      fens: [START_FEN, START_FEN, START_FEN, START_FEN],
    })
    render(<App />)
    fireEvent.click(await screen.findByRole('button', { name: 'Previous move' }))
    expect(screen.getByText('Viewing move 1 — tap › to return')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /undo/i })).toBeDisabled()
    expect(screen.getByRole('button', { name: /hint/i })).toBeDisabled()
    fireEvent.click(screen.getByRole('button', { name: 'Previous move' }))
    fireEvent.click(screen.getByRole('button', { name: 'Previous move' }))
    expect(
      screen.getByText('Viewing the starting position — tap › to return'),
    ).toBeInTheDocument()
  })
})

describe('a board mid-turn', () => {
  it('offers nothing to drag while it is the engine to move', async () => {
    // The state document now arrives mid-turn — the player's move is on the
    // board before the engine has answered — and such a frame carries the
    // engine's turn and the engine's own legal moves. Handing those to the
    // board would let the player drag the opponent's pieces.
    served = state({ turn: 'black', history: ['e4'], dests: { e7: ['e6', 'e5'] } })
    render(<App />)
    await waitFor(() => expect(boardProps.length).toBeGreaterThan(0))
    await waitFor(() => expect(boardProps.at(-1)!.turnColor).toBe('black'))
    expect(boardProps.at(-1)!.dests).toEqual({})
  })

  it('offers the player their own moves once the turn is theirs', async () => {
    render(<App />)
    await waitFor(() => expect(boardProps.length).toBeGreaterThan(0))
    expect(boardProps.at(-1)!.dests).toEqual({ e2: ['e3', 'e4'] })
  })
})

describe('board highlights', () => {
  // 1. e4 f5 2. Qh5+ — as python-chess writes them.
  const E4 = 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1'
  const E4_F5 = 'rnbqkbnr/ppppp1pp/8/5p2/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2'
  const QH5 = 'rnbqkbnr/ppppp1pp/8/5p1Q/4P3/8/PPPP1PPP/RNB1KBNR b KQkq - 1 2'

  it("highlights Glitch's reply as the last move", async () => {
    // Nothing was dragged here — a reload, or the frame after Glitch answered.
    served = state({ fen: E4_F5, history: ['e4', 'f5'], fens: [START_FEN, E4, E4_F5] })
    render(<App />)
    await waitFor(() => expect(boardProps.at(-1)?.lastMove).toEqual(['f7', 'f5']))
    expect(boardProps.at(-1)!.check).toBe(false)
  })

  it('highlights the king in check, and the reviewed position its own', async () => {
    served = state({
      fen: QH5,
      turn: 'black',
      player_color: 'black',
      history: ['e4', 'f5', 'Qh5+'],
      fens: [START_FEN, E4, E4_F5, QH5],
    })
    render(<App />)
    await waitFor(() => expect(boardProps.at(-1)?.check).toBe('black'))
    expect(boardProps.at(-1)!.lastMove).toEqual(['d1', 'h5'])

    fireEvent.click(screen.getByRole('button', { name: 'Previous move' }))
    await waitFor(() => expect(boardProps.at(-1)!.lastMove).toEqual(['f7', 'f5']))
    expect(boardProps.at(-1)!.check).toBe(false)
  })

  it('shows no last move at the root', async () => {
    render(<App />)
    await waitFor(() => expect(boardProps.length).toBeGreaterThan(0))
    expect(boardProps.at(-1)!.lastMove).toBeUndefined()
    expect(boardProps.at(-1)!.check).toBe(false)
  })
})

describe('player color', () => {
  it('orients the board for the player side', async () => {
    served = state({ player_color: 'black', turn: 'black', history: ['e4'] })
    const { container } = render(<App />)
    await waitFor(() =>
      expect(container.querySelector('.cg-wrap.orientation-black')).toBeInTheDocument(),
    )
  })

  it('offers a side switch until the player has moved', async () => {
    render(<App />)
    await waitFor(() =>
      expect(screen.getByRole('button', { name: /switch to black/i })).toBeInTheDocument(),
    )
    screen.getByRole('button', { name: /switch to black/i }).click()
    await waitFor(() =>
      expect(fetchMock).toHaveBeenCalledWith(
        '/api/game/new',
        expect.objectContaining({ method: 'POST', body: JSON.stringify({ color: 'black' }) }),
      ),
    )
  })

  it('says the colour the same way on screen and to a screen reader', async () => {
    // `text-transform: capitalize` painted "Switch To Black" over an
    // accessible name of "Switch to black" — two strings for one control.
    // Exact names here, not the case-insensitive patterns the tests above
    // use, because the case is the thing under test.
    render(<App />)
    expect(
      await screen.findByRole('button', { name: 'Switch to Black' }),
    ).toBeInTheDocument()
    expect(screen.getByText('Playing as White ·')).toBeInTheDocument()
  })

  it('keeps the switch while only the engine has moved', async () => {
    served = state({ player_color: 'black', turn: 'black', history: ['e4'] })
    render(<App />)
    await waitFor(() =>
      expect(screen.getByRole('button', { name: /switch to white/i })).toBeInTheDocument(),
    )
  })

  it('withdraws the switch once the player has moved', async () => {
    served = state({ history: ['e4', 'e5'] })
    render(<App />)
    await waitFor(() => expect(document.querySelector('.move-strip')).toBeInTheDocument())
    expect(screen.queryByRole('button', { name: /switch to/i })).not.toBeInTheDocument()
  })

  it('disables undo while only the engine has moved', async () => {
    served = state({ player_color: 'black', turn: 'black', history: ['e4'] })
    render(<App />)
    await waitFor(() =>
      expect(screen.getByRole('button', { name: /undo/i })).toBeDisabled(),
    )
  })
})

// The draw button follows the backend's `claimable_draws`: the rules are its
// truth, never read off the board here. A claim is the gated `claim_draw`
// dispatch the resign button already makes; without one the button is the
// offer, which waits on the `offer_draw` tool.
describe('draw button', () => {
  it('offers the claim, enabled, once the backend says a draw is claimable', async () => {
    served = state({ history: ['Nf3', 'Nf6'], claimable_draws: ['threefold_repetition'] })
    render(<App />)
    await waitFor(() => expect(boardProps.length).toBeGreaterThan(0))
    await openGameMenu()
    expect(screen.getByRole('button', { name: /claim draw/i })).toBeEnabled()
    expect(screen.queryByRole('button', { name: /offer draw/i })).not.toBeInTheDocument()
  })

  it('sends the claim through the gated endpoint', async () => {
    served = state({ history: ['Nf3', 'Nf6'], claimable_draws: ['fifty_moves'] })
    render(<App />)
    await waitFor(() => expect(boardProps.length).toBeGreaterThan(0))
    await openGameMenu()
    fireEvent.click(screen.getByRole('button', { name: /claim draw/i }))
    await waitFor(() =>
      expect(fetchMock).toHaveBeenCalledWith(
        '/api/game/claim-draw',
        expect.objectContaining({ method: 'POST' }),
      ),
    )
  })

  it('offers a draw while nothing is claimable, and relays the answer', async () => {
    served = state({ history: ['e4', 'e5'], claimable_draws: [] })
    const respond = fetchMock.getMockImplementation()!
    fetchMock.mockImplementation((url: string) =>
      String(url).includes('/api/game/offer-draw')
        ? Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                accepted: false,
                reason: 'not_an_endgame',
                evaluation: { cp_engine_pov: 12, mate_in: null },
                state: served,
              }),
          })
        : respond(url),
    )
    render(<App />)
    await waitFor(() => expect(boardProps.length).toBeGreaterThan(0))
    await openGameMenu()
    fireEvent.click(screen.getByRole('button', { name: /offer draw/i }))
    await waitFor(() =>
      expect(fetchMock).toHaveBeenCalledWith(
        '/api/game/offer-draw',
        expect.objectContaining({ method: 'POST' }),
      ),
    )
    // The answer is the rule's, shown as the app's own line — no model on
    // this path, and never a claim the result does not carry.
    await waitFor(() =>
      expect(screen.getByText(/draw declined — too much still on the board/i)).toBeInTheDocument(),
    )
    expect(screen.queryByText(/draw agreed/i)).not.toBeInTheDocument()
  })

  it('is disabled once the game is over', async () => {
    served = state({
      game_over: true,
      outcome: { termination: 'resignation', winner: 'black', result: '0-1' },
      claimable_draws: [],
    })
    render(<App />)
    await waitFor(() => expect(boardProps.length).toBeGreaterThan(0))
    // The post-game sheet is up; wave it away to reach the bar.
    fireEvent.click(await screen.findByRole('button', { name: /look at the board/i }))
    await openGameMenu()
    expect(screen.getByRole('button', { name: /draw/i })).toBeDisabled()
    expect(screen.getByRole('button', { name: /resign/i })).toBeDisabled()
  })
})

// Resigning always asks first, in the app's own sheet: a tap in the menu
// never ends the game by itself (#529). A yes answers the gate's identical
// question too, so the player is asked once, never twice.
describe('resign', () => {
  const resignCalls = () =>
    fetchMock.mock.calls.filter(([url]) => String(url).includes('/api/game/resign'))

  it('asks in the confirm sheet, and only a yes resigns', async () => {
    served = state({ history: ['e4', 'e5'] })
    render(<App />)
    await waitFor(() => expect(boardProps.length).toBeGreaterThan(0))
    await openGameMenu()
    fireEvent.click(screen.getByRole('button', { name: /resign/i }))
    // The menu gives way to the question; nothing has been sent.
    expect(screen.queryByRole('dialog', { name: 'Game' })).not.toBeInTheDocument()
    expect(screen.getByRole('alertdialog', { name: 'Resign this game?' })).toBeInTheDocument()
    expect(resignCalls()).toHaveLength(0)

    fireEvent.click(screen.getByRole('button', { name: 'Keep playing' }))
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()
    expect(resignCalls()).toHaveLength(0)

    await openGameMenu()
    fireEvent.click(screen.getByRole('button', { name: /resign/i }))
    fireEvent.click(screen.getByRole('button', { name: 'Resign' }))
    await waitFor(() => expect(resignCalls()).toHaveLength(1))
  })

  it('answers the gate itself rather than asking a second time', async () => {
    served = state({ history: ['e4', 'e5'] })
    const respond = fetchMock.getMockImplementation()!
    fetchMock.mockImplementation((url: string) =>
      String(url).includes('/api/game/resign')
        ? Promise.resolve({
            ok: false,
            status: 409,
            json: () =>
              Promise.resolve({ detail: 'Resign?', confirm: true, op: 'resign' }),
          })
        : respond(url),
    )
    render(<App />)
    await waitFor(() => expect(boardProps.length).toBeGreaterThan(0))
    await openGameMenu()
    fireEvent.click(screen.getByRole('button', { name: /resign/i }))
    fireEvent.click(screen.getByRole('button', { name: 'Resign' }))
    await waitFor(() =>
      expect(fetchMock).toHaveBeenCalledWith(
        '/api/game/confirm',
        expect.objectContaining({ body: expect.stringContaining('"confirm":true') }),
      ),
    )
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()
  })
})

// The gate's own questions (a new game mid-game, a draw claim) are asked in
// the same sheet, never the browser's `window.confirm`.
describe('confirm sheet for the gate', () => {
  it('asks before a gated new game and sends the answer back', async () => {
    served = state({ history: ['e4', 'e5'] })
    const confirmSpy = vi.fn(() => true)
    vi.stubGlobal('confirm', confirmSpy)
    const respond = fetchMock.getMockImplementation()!
    fetchMock.mockImplementation((url: string) =>
      String(url).includes('/api/game/new')
        ? Promise.resolve({
            ok: false,
            status: 409,
            json: () =>
              Promise.resolve({ detail: 'Start a new one?', confirm: true, op: 'new_game' }),
          })
        : respond(url),
    )
    render(<App />)
    await waitFor(() => expect(boardProps.length).toBeGreaterThan(0))
    await openGameMenu()
    fireEvent.click(screen.getByRole('button', { name: /new game/i }))
    const sheet = await screen.findByRole('alertdialog', { name: 'Start a new game?' })
    expect(confirmSpy).not.toHaveBeenCalled()
    fireEvent.click(within(sheet).getByRole('button', { name: 'Keep playing' }))
    await waitFor(() =>
      expect(fetchMock).toHaveBeenCalledWith(
        '/api/game/confirm',
        expect.objectContaining({ body: expect.stringContaining('"confirm":false') }),
      ),
    )
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()
  })
})

// Direct mode: no brain configured. The game is fully playable against
// Stockfish, and that is a deliberate mode — so it is shown, and the command
// box is a designed dead state rather than a 503 the player has to trip over.
describe('direct mode', () => {
  function serveSettings(extra: Record<string, unknown>) {
    fetchMock.mockImplementation((url: string) => {
      const path = String(url)
      const body = path.includes('/api/settings')
        ? {
            verbosity: 'normal',
            voice_output: false,
            tier: 'casual',
            skill_level: null,
            elo: null,
            ...extra,
          }
        : path.includes('/api/game/')
          ? { state: served }
          : served
      return Promise.resolve({ ok: true, json: () => Promise.resolve(body) })
    })
  }

  it('shows a standing indicator and locks the command box', async () => {
    serveSettings({ agent_available: false })
    render(<App />)
    await waitFor(() => expect(screen.getByText(/direct mode/i)).toBeInTheDocument())
    expect(screen.getByRole('textbox', { name: /command/i })).toBeDisabled()
    // The ↑ submit only exists while there is text to send; a locked box
    // never has any, so there is no dead button to show.
    expect(screen.queryByRole('button', { name: /send/i })).not.toBeInTheDocument()
  })

  it('says nothing and leaves the box open when an agent is available', async () => {
    serveSettings({ agent_available: true })
    render(<App />)
    await waitFor(() => expect(document.querySelector('.move-strip')).toBeInTheDocument())
    expect(screen.queryByText(/direct mode/i)).not.toBeInTheDocument()
    expect(screen.getByRole('textbox', { name: /command/i })).not.toBeDisabled()
  })
})

// Captures split to their owners: Glitch's sit under the agent bubble, the
// player's under the board. The turn pill is gone — board orientation already
// says which side the player is — and the board slot doubles as the one place
// the non-idle statuses speak from.
describe('captures and status', () => {
  it('splits the two sides onto their own rows, in their own places', async () => {
    served = state({ captured: { white: ['p', 'n'], black: ['p'] }, history: ['e4', 'e5'] })
    render(<App />)
    const you = await screen.findByLabelText(/captured by you/i)
    const glitch = screen.getByLabelText(/captured by glitch/i)
    // The player took black pieces (hollow glyphs read black on the dark
    // theme); Glitch took a white one (filled reads light).
    expect(within(you).getByText('♙︎')).toBeInTheDocument()
    expect(within(you).getByText('♘︎')).toBeInTheDocument()
    expect(within(glitch).getByText('♟︎')).toBeInTheDocument()
    // Glitch's row rides with the agent bubble, above the board; the
    // player's sits below it.
    const bubble = document.querySelector('.agent-block')!
    expect(bubble).toContainElement(glitch)
    expect(bubble).not.toContainElement(you)
    expect(glitch.compareDocumentPosition(you) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })

  it('never renders a turn line — the board orientation says it', async () => {
    served = state({ history: ['e4', 'e5'] })
    render(<App />)
    await screen.findByLabelText(/captured by you/i)
    expect(screen.queryByText(/to move/i)).not.toBeInTheDocument()
    expect(document.querySelector('.turn-chip')).not.toBeInTheDocument()
  })

  it('leaves the turn unsaid for the engine too', async () => {
    served = state({ turn: 'black', history: ['e4'] })
    render(<App />)
    await screen.findByLabelText(/captured by you/i)
    expect(screen.queryByText(/to move/i)).not.toBeInTheDocument()
  })

  it('shows connecting in the board slot before the first state arrives', () => {
    fetchMock.mockImplementation(() => new Promise(() => {}))
    render(<App />)
    const row = screen.getByLabelText(/game status/i)
    expect(within(row).getByText('Connecting…')).toBeInTheDocument()
  })

  it('routes a rejected move through the board slot as an alert', async () => {
    render(<App />)
    await waitFor(() => expect(boardProps.length).toBeGreaterThan(0))
    fetchMock.mockImplementation((url: string) => {
      const body = String(url).includes('/api/game/move')
        ? { state: served, legal: false, reason: 'Illegal move' }
        : served
      return Promise.resolve({ ok: true, json: () => Promise.resolve(body) })
    })
    await act(async () => {
      await boardProps.at(-1)!.onMove?.('e2', 'e5')
    })
    const row = screen.getByLabelText(/game status/i)
    expect(within(row).getByRole('alert')).toHaveTextContent('Illegal move')
    // The status takes the player's capture slot rather than pushing it
    // aside, so nothing below the board shifts while the error lasts.
    expect(screen.queryByLabelText(/captured by you/i)).not.toBeInTheDocument()
    // Glitch's row is on the other side of the board and stays put.
    expect(screen.getByLabelText(/captured by glitch/i)).toBeInTheDocument()
  })

  it('parks the game-over verdict and the results button in the board slot', async () => {
    served = state({
      game_over: true,
      outcome: { termination: 'checkmate', winner: 'white', result: '1-0' },
      history: ['e4', 'f6', 'd4', 'g5', 'Qh5#'],
    })
    // The state document lands a tick late, as a real one does. The status
    // row is already mounted saying "Connecting…" before it arrives, so
    // waiting for the *row* resolves against the pre-fetch text and the
    // verdict assertion fires too early — the flake this pins.
    deferState()
    render(<App />)
    // Wait for the verdict, not for the row that holds it: the row is on
    // screen either way, so it is no signal that the state has landed.
    const verdict = await screen.findByText(/game over — 1-0/i)
    const row = screen.getByLabelText(/game status/i)
    expect(row).toContainElement(verdict)
    expect(within(row).getByRole('button', { name: /results/i })).toBeInTheDocument()
  })

  it('keeps both capture rows beside the game-over verdict (#459)', async () => {
    served = state({
      game_over: true,
      outcome: { termination: 'checkmate', winner: 'white', result: '1-0' },
      captured: { white: ['p', 'n'], black: ['q'] },
      history: ['e4', 'f6', 'd4', 'g5', 'Qh5#'],
    })
    deferState()
    render(<App />)
    const verdict = await screen.findByText(/game over — 1-0/i)
    const you = screen.getByLabelText(/captured by you/i)
    expect(within(you).getByText('♘︎')).toBeInTheDocument()
    expect(within(screen.getByLabelText(/captured by glitch/i)).getByText('♛︎')).toBeInTheDocument()
    // One row under the board: the captures, then the verdict and its chip.
    const row = document.querySelector('.board-status-row')!
    expect(row).toContainElement(you)
    expect(row).toContainElement(verdict)
    expect(you.compareDocumentPosition(verdict) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })
})

// The server reopens a game the board ended (a mate, a stalemate) when it is
// taken back, and refuses one the players ended by declaration
// (`GameSession.undo`). The button follows that rule, and a refusal it did not
// foresee is said rather than swallowed (#459).
describe('undo on a finished game', () => {
  const finished = (termination: string, result = '1-0') =>
    state({
      game_over: true,
      outcome: { termination, winner: result === '1-0' ? 'white' : null, result },
      captured: { white: ['p'], black: [] },
      history: ['e4', 'f6', 'd4', 'g5', 'Qh5#'],
    })

  it('stays enabled after a checkmate, which the server takes back', async () => {
    served = finished('checkmate')
    render(<App />)
    await screen.findByText(/game over — 1-0/i)
    expect(screen.getByRole('button', { name: /undo/i })).toBeEnabled()
  })

  it.each([
    ['resignation', '1-0'],
    ['agreement', '1/2-1/2'],
    ['threefold_repetition', '1/2-1/2'],
    ['fifty_moves', '1/2-1/2'],
  ])('is disabled after a game ended by %s', async (termination, result) => {
    served = finished(termination, result)
    render(<App />)
    await screen.findByText(`Game over — ${result}`)
    expect(screen.getByRole('button', { name: /undo/i })).toBeDisabled()
  })

  it("shows the server's refusal in place of the verdict, captures kept", async () => {
    served = finished('checkmate')
    render(<App />)
    await screen.findByText(/game over — 1-0/i)
    fetchMock.mockImplementation((url: string) =>
      String(url).includes('/api/game/undo')
        ? Promise.resolve({
            ok: false,
            status: 409,
            json: () => Promise.resolve({ detail: 'cannot undo 2 plies: only 1 played' }),
          })
        : Promise.resolve({ ok: true, json: () => Promise.resolve(served) }),
    )
    fireEvent.click(screen.getByRole('button', { name: /undo/i }))
    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent('cannot undo 2 plies: only 1 played')
    expect(screen.getByLabelText(/captured by you/i)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /results/i })).toBeInTheDocument()
  })
})

describe('post-game screen', () => {
  const overState = () =>
    state({
      game_over: true,
      outcome: { termination: 'checkmate', winner: 'white', result: '1-0' },
      history: ['e4', 'f6', 'd4', 'g5', 'Qh5#'],
    })

  it('pops up when the game is over', async () => {
    served = overState()
    render(<App />)
    await waitFor(() =>
      expect(screen.getByRole('dialog', { name: /game over/i })).toBeInTheDocument(),
    )
    expect(screen.getByText(/you won/i)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /review the game/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /new game/i })).toBeInTheDocument()
  })

  it('dismisses to the final board and reopens from the results chip', async () => {
    served = overState()
    render(<App />)
    await waitFor(() =>
      expect(screen.getByRole('dialog', { name: /game over/i })).toBeInTheDocument(),
    )
    fireEvent.click(screen.getByRole('button', { name: /look at the board/i }))
    // Hidden, not unmounted (a fetched review must survive reopening) —
    // but gone from the accessibility tree either way.
    expect(screen.queryByRole('dialog', { name: /game over/i })).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /results/i }))
    expect(screen.getByRole('dialog', { name: /game over/i })).toBeInTheDocument()
  })
})

// The bubble is restored and broadcast state too (#458): a reload or a second
// tab shows what Glitch last said, a finished game never says it is anyone's
// move, and a setting changed elsewhere reaches this tab's controls.
describe('agent bubble across reloads and tabs', () => {
  const bubble = () => document.querySelector('.agent-bubble .bubble')!

  it('shows the reply the socket restores on load, not "Your move."', async () => {
    served = state({ game_id: 'g1' })
    render(<App />)
    await waitFor(() => expect(FakeWebSocket.instances).toHaveLength(1))
    const socket = FakeWebSocket.instances[0]
    // What the backend sends a tab that connects: the board, then the reply.
    socket.emit({ type: 'state', state: served })
    socket.emit({
      type: 'reply',
      reply: { text: 'Your knight is loose.', game_id: 'g1', seq: 3 },
    })
    await waitFor(() => expect(bubble()).toHaveTextContent('Your knight is loose.'))
  })

  it('never shows a reply over a game it was not said in', async () => {
    served = state({ game_id: 'g2' })
    render(<App />)
    await waitFor(() => expect(FakeWebSocket.instances).toHaveLength(1))
    const socket = FakeWebSocket.instances[0]
    socket.emit({ type: 'state', state: served })
    socket.emit({ type: 'reply', reply: { text: 'About the old game.', game_id: 'g1', seq: 1 } })
    await waitFor(() => expect(bubble()).toHaveTextContent('Your move.'))
    expect(screen.queryByText('About the old game.')).not.toBeInTheDocument()
  })

  it('says the game is finished, not "Your move.", once it is over', async () => {
    served = state({
      game_over: true,
      outcome: { termination: 'checkmate', winner: 'white', result: '1-0' },
      history: ['e4', 'f6', 'd4', 'g5', 'Qh5#'],
    })
    // Late, as a real state document is: the bubble mounts before it lands.
    deferState()
    render(<App />)
    await waitFor(() => expect(bubble()).toHaveTextContent(/finished — the win is yours/i))
    expect(screen.queryByText('Your move.')).not.toBeInTheDocument()
  })

  it('moves the difficulty select when the difficulty changes elsewhere', async () => {
    stubMatchMedia(false)
    render(<App />)
    await waitFor(() =>
      expect(screen.getByRole('navigation', { name: /game controls/i })).toBeInTheDocument(),
    )
    await openGameMenu()
    const select = (await screen.findByRole('combobox', {
      name: /difficulty/i,
    })) as HTMLSelectElement
    await waitFor(() => expect(select.value).toBe('casual'))
    FakeWebSocket.instances[0].emit({
      type: 'settings',
      settings: {
        verbosity: 'normal',
        voice_output: false,
        tier: 'advanced',
        skill_level: null,
        elo: null,
      },
    })
    await waitFor(() => expect(select.value).toBe('advanced'))
  })
})
