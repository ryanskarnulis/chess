import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { CommandBox } from './CommandBox'
import { playText, stopPlayback } from './tts'
import type { SpeechEvents, Vad } from './vad'

// #575: the heard report the voice client hands the next utterance after a
// barge-in reaches the command box's caller with that spoken command, and a
// typed command never carries one. The real MicButton and tts.ts over a fake
// <audio> element and fetch, as in MicButton.bargeIn.test.tsx; only the VAD,
// transcription, the icons and the gateway link are stubbed.

const transcribe = vi.hoisted(() => vi.fn())
const createVad = vi.hoisted(() => vi.fn())
vi.mock('./api', () => ({ transcribe }))
vi.mock('./vad', () => ({ createVad }))
vi.mock('./wav', () => ({ encodeWav: () => new Blob(['wav']) }))
vi.mock('./icons', () => ({ MicIcon: () => null, ListeningIcon: () => null }))
vi.mock('./GatewayLink', () => ({ GatewayLink: () => null }))
vi.mock('./tts', async () => ({
  ...(await vi.importActual<typeof import('./tts')>('./tts')),
  unlockAudio: vi.fn(),
}))

class FakeURL extends URL {
  static createObjectURL = vi.fn(() => 'blob:fake')
  static revokeObjectURL = vi.fn()
}

const audio: FakeAudio[] = []

class FakeAudio {
  src = ''
  currentTime = 0
  duration = NaN
  onended: (() => void) | null = null
  onerror: (() => void) | null = null
  onplaying: (() => void) | null = null
  play = vi.fn().mockResolvedValue(undefined)
  pause = vi.fn()
  constructor() {
    audio.push(this)
  }
}

const vad: Vad = { pause: vi.fn(), resume: vi.fn(), destroy: vi.fn() }
let events: SpeechEvents

beforeEach(() => {
  if (audio[0]) Object.assign(audio[0], { src: '', currentTime: 0, duration: NaN, onended: null })
  transcribe.mockReset()
  vi.stubGlobal('Audio', FakeAudio)
  vi.stubGlobal('URL', FakeURL)
  vi.stubGlobal('fetch', vi.fn(async () => new Response(new Blob([new Uint8Array([1])]))))
  vi.stubGlobal('MediaRecorder', class {})
  Object.defineProperty(navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia: vi.fn() },
  })
  createVad.mockReset().mockImplementation(async (e: SpeechEvents) => {
    events = e
    return vad
  })
})

afterEach(() => {
  stopPlayback()
  vi.unstubAllGlobals()
})

type OnSubmit = React.ComponentProps<typeof CommandBox>['onSubmit']

async function say(text: string) {
  transcribe.mockResolvedValueOnce(text)
  await act(async () => {
    events.onSpeechEnd(new Float32Array(16))
  })
}

describe('CommandBox heard report (#575)', () => {
  it('hands the next spoken command how much of the cut reply was heard; typed ones none', async () => {
    // The first spoken command gets a 100-character spoken reply; later ones don't.
    const onSubmit = vi.fn<OnSubmit>(async () => {
      if (onSubmit.mock.calls.length === 1) void playText('x'.repeat(100))
    })
    render(<CommandBox onSubmit={onSubmit} commentary={null} thinking={false} bargeIn />)
    fireEvent.click(screen.getByRole('button', { name: /start voice conversation/i }))
    await waitFor(() => expect(createVad).toHaveBeenCalled())
    await act(async () => {})

    await say("what's your plan?")
    await waitFor(() => expect(audio[0]?.play).toHaveBeenCalled())
    audio[0].duration = 4
    audio[0].currentTime = 1
    act(() => events.onSustainedSpeech!()) // the player talks over the reply
    await act(async () => {})

    await say('wait, what was the rest?')
    await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(2))
    expect(onSubmit.mock.calls[0]).toEqual(["what's your plan?", expect.any(String)])
    expect(onSubmit.mock.calls[1]).toEqual([
      'wait, what was the rest?',
      expect.any(String),
      { playedMs: 1000, totalMs: 4000, heardChars: 25, totalChars: 100 },
    ])

    // A typed command is the text alone, whatever was cut before it.
    fireEvent.change(screen.getByLabelText(/command/i), { target: { value: 'play e4' } })
    fireEvent.click(screen.getByRole('button', { name: /send/i }))
    expect(onSubmit.mock.calls[2]).toEqual(['play e4'])
  })
})
