# Latency measurement

How to follow one interaction from the end of the player's speech to the end of
Glitch's reply, and how to report latency across many interactions without
misleading anyone (#317). Measure first: this note does not set latency
targets. A target gets proposed from a report like the one below, run on a
real session.

## What is recorded

Setting `CHESSAPP_TRACE_PATH` (on by default in the home deployment:
`/data/saves/turns.jsonl`) makes the app append one JSONL record per event.
Every record carries `schema` (currently 2) and `kind`:

| `kind` | Written by | When | Key fields |
| --- | --- | --- | --- |
| `serving` | server | At startup, and whenever what serves the app changes | `manifest_id`, `session`, `app.revision`, `client` (sampling, token limits, budgets, and since #375 `phases` (each phase's model and profile) and `profiles`), `server` (`model_path`, `model_ftype`, `build_info`, `n_ctx`, llama-swap `cmd`, `thinking_toggle`, `source`), and `servers` (the same fields, keyed by model, only when a phase runs on another model) |
| `turn` | server | Once per interaction that reached the pipeline | `interaction_id`, `correlation_id`, `route`, `calls[]` (phase, status, `ms`, `server_ms`, `cached_tokens`, `budget_ms`), `spans_ms`, `planning`, `serving.manifest_id`, and `heard` when a spoken command talked over the last reply (#575, `docs/turn-memory.md`) |
| `speech` | server | Once per STT or TTS round trip | `op` (`stt` or `tts`), `interaction_id`, `ms`, `status` (`ok`, `failed`, or `rejected` for a request over the size caps), and the byte and character counts |
| `voice` | browser, via `POST /api/telemetry/voice` | Once the interaction settles, or is abandoned after 180 s | `interaction_id`, `correlation_id`, `origin`, `start`, `marks`, `outcome`, `censored` |

A `turn` record's `origin` says which surface spoke: `panel`, `handoff` (the
conductor's `open`, sent by the page as `origin: "handoff"` on `/api/command`,
#546), `delegate:<id>` or `mcp`. It is a label for counting and timing; a
handoff turn is the panel's in every other respect. Count handoffs with
`origin == "handoff"`. A `voice` record's `origin` is `voice`, `typed` or
`handoff` (#554), so `latency_report.py` gives handoffs their own rows; one
the page never got an answer to ends as `no_command`. A handoff retried under
its idempotency key and answered from the first run (`replayed`, #553) writes
no second `turn` record.

`speech` records never store audio or text. `voice` records carry the
browser's timing marks and nothing the player said.

### One interaction, joined by id

The browser mints `interaction_id` (12 hex characters) at the moment the
player's wait starts:
- **Voice:** when the VAD detects the end of speech. That is 1 s of silence
  after the last word (`END_OF_SPEECH_MS`), so every voice mark includes that
  second.
- **Push-to-talk:** at the stop tap.
- **Typed** and **handoff:** at submit.

The same id is sent on the transcription (`X-Interaction-Id`), in the
command body (`interaction_id`), and on the speech request. `/api/command`
answers with the turn's `correlation_id`, which the browser's report repeats.
So one voice interaction produces four joinable records: `speech/stt`,
`turn`, `speech/tts` and `voice`. A reply over the speak route's 2,000
characters is spoken in pieces (speech's `tts.ts`), one request and so one
`speech/tts` record per piece, all under the same id; the browser's
`tts_ready` and `playback_started` still mark the first piece only, and
`playback_ended` the last.

The browser records these marks, in order:

`stt_done`, `command_sent`, `first_board_update` (the first newer board the page
accepted), `engine_reply` (the first board where it is the player's move again
after one where it was not), `command_done`, `tts_requested`, `tts_ready`,
`playback_started` (the audio element's `playing` event, not the `play()`
call), `playback_ended`.

A mark the page never observed is left out, not recorded as zero. For
example, a turn whose intermediate board arrived only in the final response
has no `engine_reply`.

### Two clocks, never mixed

- **Browser marks** are `performance.now()` offsets from the start of the
  interaction.
- **Server durations** are `time.monotonic()` differences.
- The server stamps each record's `ts` when it writes it.

Nothing ever subtracts a time from one clock from a time on the other: the
clocks share no origin, and phones drift. The report computes segments within
one clock only (for example `playback_started − tts_requested`) and joins
records across clocks by id alone.

### Outcomes and censoring

- **`outcome`** says how the interaction ended for the player:
  - `ended`: the reply played to the end.
  - `error`, `interrupted`, `blocked` (autoplay refused): playback started but
    did not finish normally.
  - `no_audio`: TTS failed.
  - `timeout`: the speak deadline passed.
  - `silent`: the reply wasn't voiced.
  - `no_command`: nothing was transcribed, or no turn came back.
- **`censored`** means the page gave up at its 180 s ceiling. Its last mark is
  only a lower bound.
- **On the server,** a model call with `status: late` is also a lower bound.
  Its `ms` is how long the turn waited before giving up, and `budget_ms` is
  the limit it was held to.

## Measuring

Measure from the deployed container; it is already tracing:

```bash
docker exec chess-app-1 cat /data/saves/turns.jsonl > /tmp/turns.jsonl
cd backend
python scripts/latency_report.py /tmp/turns.jsonl --since 2026-09-24T00:00
python scripts/latency_report.py /tmp/turns.jsonl --json > /tmp/latency.json
```

For a local run, set `CHESSAPP_TRACE_PATH` and `CHESSAPP_EXPERIMENT` (the
experiment name lands on every turn and serving record), then filter with
`--experiment`. `--manifest` narrows the report to one serving configuration.

Before any run whose result is a latency, check that the GPU is idle
(`/running` on llama-swap, and `nvidia-smi`). Contention from another app
distorts the numbers unevenly, not by a constant.

### Prefix reuse on the shared server

`cached_tokens` on each call says how much of the prompt the server reused.
Measured for #362 on 2026-09-26 (b9935 build, 40 scripted turns, each call
joined to llama-server's slot-selection log from
`/logs/stream/upstream` on llama-swap):

- **Slots are not the problem.** The server has four slots and a unified KV
  pool. Selection by prompt similarity kept the planner in one slot and the
  narrator in another. Only cold calls, the first after a model load, fell
  back to LRU. Pinning `id_slot` per phase would change nothing.
- **Gemma's sliding-window layers are.** Reusing a prefix that stops short of
  the slot's end means rewinding the cache. Past the attention window, that
  needs a context checkpoint at or before the point where the prompts stop
  matching. `--checkpoint-min-step` defaults to 8192, so a slot keeps a single
  checkpoint below 8k tokens: about 517 tokens before the end of its first
  prompt. A turn's first planner call therefore often reuses only up to that
  checkpoint (the recurring `2535`), and re-prefills about 850 tokens (median).
  When that checkpoint sits past where the prompts stop matching, nothing is
  reused and the whole ~3.4k-token prompt is prefilled again (`cached_tokens`
  0, about 4 s).
- **`--checkpoint-min-step 0` was measured and rejected.** It cut the median
  re-prefill on the first planner call from 847 to 610 tokens. But each
  checkpoint costs about 100 ms, on every call: in a controlled A/B, 619 → 728
  ms on a 618-token prefill and 175 → 277 ms on an append. The in-app run was
  slower overall. `--cache-ram` stays off for the OOM recorded in the
  llama-swap config.

The lever that is left is the prompt's shape. The planner's prompt stops
matching the previous turn's right after the system prompt and tools, where
the transcript begins. A prompt whose history only appends would stop
matching near its end, inside the window. #370 and #372 reshape that context,
so they should keep it append-only.

### Reading the report

- **Denominators.** Every percentile is printed next to its `n`. Percentiles
  are nearest-rank, and one the sample cannot support prints as `–`: p95 needs
  at least 20 readings and p99 at least 100.
- **Failures and censored waits** are counted in their own columns and left
  out of the percentiles. A failed call has no duration worth ranking, and a
  late one is only a lower bound.
- **Conditions** are reported as separate rows:
  - `cold`: the call's wall clock exceeded the server's own prompt-plus-
    generation time by at least `--cold-gap-ms` (default 5 s). That time went
    to a model load or a queue.
  - `warm`: the server reported its timings and the gap was below that.
  - `unknown`: the server reported no timings.
  - `+contended`: the turn waited on the mutation lock, or overlapped another
    turn in time.
- **Overlap.** Until #365 the observe beat ran while Stockfish computed;
  since then a move turn's narration starts after the reply is on the board,
  so `command→engine_reply` no longer includes the reaction and the words
  follow the engine instead of overlapping it. Speech happens after the turn.
  The report prints spans side by side and never adds them into a serial
  total.
- **Old records.** Records with a schema before 2 are counted and skipped.

## Proposing targets

After a real session, take the p95 of each player-facing segment from the
warm, uncontended rows: `speech_end→transcript`, `command→first_board`,
`command→engine_reply`, `start→first_audio`. Propose targets from those
numbers, recording the sample size and the `manifest_id` they came from. A
target set without the manifest that produced it can't be checked against
anything later.

### Pre-redesign targets (#340, 2026-09-26)

The before-snapshot for roadmap #366, taken so each later step (#365, #372)
and the end of the redesign have a reference. One hands-free voice game on the
deployed app, 35 voice interactions (23 fast-path moves, 12 brain turns, one
undo), on an idle GPU (all four slots free, no other client on the card).

| segment | p50 (ms) | p95 target (ms) | n |
| --- | ---: | ---: | ---: |
| `speech_end→transcript` | 2,537 | 3,158 | 35 |
| `command→first_board` | 13 | 4,301 | 30 |
| `command→engine_reply` | 1,629 | 8,481 | 27 |
| `start→first_audio` | 4,920 | 16,071 | 35 |

- **Serving:** `manifest_id` `0e50ac87e9d5` (revision `a5a924d`, gemma-4-12B-it
  QAT UD-Q4_K_XL, llama.cpp b9935-f2d1c2f39). A second manifest in the window,
  `e2b04b712b1d`, is the unprobed startup record for the same revision; no call
  ran under it.
- **Warm, uncontended:** every model call in the window was `warm` (planner 26,
  narrator 23, closer 12), and the only `+contended` turn was a no-model control
  turn. The client segments are not split by condition, so every row above
  covers the whole session.
- **Thin tails:** p95 at n = 27–35 is the second- or third-largest reading, so
  treat a change of one reading as noise. The session mixes two populations:
  fast-path moves (turn total p50 1.5 s, p95 1.8 s, n 23) and brain turns (p50
  6.4 s, n 12).
- Command: `latency_report.py turns.jsonl --since 2026-09-26T22:57:09+00:00`.
  A naive `--since` is read as local time.
