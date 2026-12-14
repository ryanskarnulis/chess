# Agent eval harness

`backend/tests/test_agent_evals.py` — golden command→tool-call scenarios run
against the **real** model (gemma-4-12b behind llama-swap) over a **real**
Stockfish engine. The tripwire that gates model, prompt, and loop changes.
This file keeps the living parts: how to run it, the rule, the scenario
roster, the current baseline, and the standing results. The full measurement
narratives (2026-07 through 2026-08) are in this file's git history.

## What it is

Each scenario drives one utterance through the seam players use —
`POST /api/command`, the web panel's, reading and recording `ctx.transcript` —
against a freshly assembled app (real `LlamaBrain`, real engine, fresh game).
Each call's arguments and errors are rebuilt from the turn's trace record
(`_wire_calls`). Until #565 the scenarios drove a delegate conversation
endpoint whose history was built differently from the panel's, so the gate
measured a memory players did not get. It asserts:

- **trajectory shape** — the right tool family ran; read-only asks mutate
  nothing (a rejected move is a `legal: false` *result*, never an `error`)
- **board end-state** — read back through `GET /api/state`
- **route** — which path handled the utterance, off the trace record
- **`stop_reason`** — `completed` vs a budget stop
- **cost** — model round-trips and per-call thinking, counted by a
  `CountingProvider` wrapper

Assertions are behavioral, never exact call sequences: the model samples at
temp 1.0, so goldens pin tool *families* and end-state, never wording.

**Staying a model eval takes both halves, and both are now asserted.** Two
fast paths short-circuit the planner: `parse_move` settles an utterance that
names exactly one legal move, and `parse_resign` settles one that is entirely
a concession. So every model-routed scenario calls `_stays_a_model_eval` in
its setup — `parse_move` None *and* `parse_resign` False, on the board the
utterance is judged against — and `_pass_rate` asserts the traced route is
`brain` on every sample before running the check. The setup line catches a
parser that grows; the route pin catches everything else, and it is what makes
a green a statement about the model. Until 2026-09-05 four resignation
scenarios asserted neither and were measuring the resign route at zero model
calls (audit finding 9). Scenarios are independent (fresh app + game each);
Stockfish is module-scoped; the model stays warm between scenarios.

**Some probes take more than one utterance.** `_run_steps(*earlier,
record=…)` is a runner built out of a seam: it drives each earlier utterance
through the panel seam (`/api/command` — the only one with memory, so "the one
to f3" has a question to refer back to), resets the provider and tracer
between steps so each is metered on its own, and returns the *final* step's
`EvalRun`, which is what `_pass_rate` scores. It asserts nothing itself —
`_sample` calls the runner outside the try/except that classifies a sample, so
an assertion in there would abort the scenario instead of scoring the miss it
found. Instead it snapshots each step (run, trace record, round-trip count,
board, settings, pending op) into a `record` the scenario's own `check` reads
back with `_step(record, 1)`. An earlier step the provider died on
short-circuits and comes back as the final run, so the sample is retried as
infrastructure rather than scored. Its wiring is tested off the GPU in
`tests/test_eval_harness.py` with a scripted seam.

Two fixtures are worth naming. `tests/late_game_84_plies.pgn` is a
deterministic 84-ply game (White to move at move 43, generated with seed 260,
no terminal continuations) that is **replayed** through `submit_move` rather
than rooted at a FEN: every other long scenario here sits on a FEN with an
empty move stack, so nothing could undo, review or trip the destructive gate's
investment test on a real game. It is synthetic legal play, not a recorded
human one. And `_LIVE_TRANSCRIPT` is the real 20-turn thread the 2026-07-13
failures happened in, used by the long-transcript family below.

Scenarios the model is not yet expected to pass do not belong here — a floor
is a tripwire, not an aspiration. They live in the **frontier tier**
(`docs/agent-frontier.md`), which measures them over time and never gates.

## Running it

Opt-in — skipped unless `CHESSAPP_AGENT_EVALS=1`, so CI and default `pytest`
never touch the GPU:

```bash
cd backend
CHESSAPP_AGENT_EVALS=1 .venv/bin/pytest tests/test_agent_evals.py -v -s
```

`-s` shows the per-sample `[eval]` line the baselines are built from. First
call may cold-load the model (~100 s); everything after runs warm. Overrides:
`LLAMACPP_BASE_URL` (default `http://127.0.0.1:8200/v1`), `LLAMACPP_MODEL`
(`gemma-4-12b`), `CHESSAPP_STOCKFISH` (`/usr/bin/stockfish`).

Sampling and reporting knobs (defaults are a normal gate run):

| Env var | Default | What it does |
| --- | --- | --- |
| `CHESSAPP_EVAL_RUNS` | 5 | Samples per block (and the minimum). |
| `CHESSAPP_EVAL_MAX_RUNS` | 20 | Escalation cap. |
| `CHESSAPP_EVAL_INFRA_RETRIES` | 5 | Provider deaths re-taken per scenario. |
| `CHESSAPP_EVAL_INFRA_BUDGET` | 25 | Same ceiling, whole suite. |
| `CHESSAPP_EVAL_REPORT` | — | JSONL report path; unset writes none. |

A 20-sample measurement campaign is `CHESSAPP_EVAL_RUNS=20
CHESSAPP_EVAL_MAX_RUNS=20`.

Every run also reports **speech accuracy** (#367). Each traced turn's draft is
re-judged against its recorded facts. Each scenario prints an
`[eval] scenario=… speech b/m (pct)` line, and the run closes with the suite's
total and every unbacked line. The report carries the same numbers as
`speech` on each `scenario` record and on the closing `suite` record. The
suite-wide rate is reported, never asserted; a gate run that changes prompts,
context or the model quotes it beside the pass rates
(`docs/speech-accuracy.md`).

### Measuring a planner change

Two committed tools (`backend/scripts/`, Phase 0 of the knight-ask campaign,
#286; design and decision log in `docs/knight-ask-campaign.md`):

- **`probe_planner.py`** makes the shipped planner call directly — the app's
  state view, tool offer and opening messages, `LlamaCppProvider.chat` with the
  planner's ceiling, thinking off — once per sample, and classifies the wire
  result (`tool:<name>` per call, or `no_tool`; no language parsed). Arms vary
  one knob each (prompt text, planner temperature, `cache_prompt`, one tool's
  text, model id) and run **round-robin per sample**. `--fresh` unloads the
  model first (after a pre-flight that refuses while a slot is processing or
  another job holds the card); every record carries HEAD, the prompt and offer
  shas, the model and sampling, llama-swap `/running`, and the request ordinal
  since the load. The summary prints raw counts and a lag-1 agreement per arm —
  the number that says whether consecutive samples cluster.
- **`eval_campaign.sh`** is the harness confirm: alternating blocks of five
  between two trees on one server (`PYTHONPATH` selects the `chessapp` under
  test, this checkout's `tests/` serves both), the tree's HEAD, `personality.py`
  sha and `chessapp.__file__` logged per block, `--fresh-per-block` to unload
  before each. `campaign_report.py` joins the block reports into one arm table.

The rule both exist to enforce: **consecutive samples of one prompt on one
llama-server are correlated** (the unchanged planner text read 5/20, 19/40 and
31/40 in three separate batches, 2026-09-05), so a batch of one arm alone is not
a measurement of that arm. Interleave per sample in the probe, per block in the
harness, and never compare arms run in separate batches — even 40 each.

**Arms are paired** (#363). Interleaving cancels drift; it does nothing about
per-sample noise, which is what a one-sentence change has to beat. So sample
*j* of every arm sends llama-server the same sampling `seed` (common random
numbers): the probe seeds sample *i* with `--seed + i` (default 363), and
`eval_campaign.sh` gives block *n* of both arms `CHESSAPP_EVAL_SEED = seed +
1000·n`, which the gate and the frontier tier apply to their *j*-th scored
sample (an infra retry re-takes the same seed and variant, so later pairs stay
aligned). Both reports then add a paired verdict beside the raw counts:
`pairs N · A-only b · B-only c · p=…`, the exact two-sided McNemar test on the
discordant pairs (`evalstats.mcnemar_exact`). Pairs that agree carry no
evidence either way; the verdict lives in the ones the change flipped. Read it
with the raw counts, not instead of them: a small p says the arms differ on
these seeds, and the counts say by how much. `--seed none` / `--no-seed` run
unseeded, independent samples as before. The app itself never seeds.

Pairing is approximate. llama.cpp is not bit-reproducible across batch sizes
or slots (ggml-org/llama.cpp#7052), and once two arms' prompts differ their
streams diverge from the first differing logit. Measured 2026-09-27 on the
shared server (4 slots, MTP drafting), with two identical arms, 20 pairs per
item, on the items whose output varies at all: seeded twins sent the identical
tool calls in 54/60 pairs against 35/60 unseeded (`pawn_ask` 16/20 vs 10/20 at
the planner's temperature, 18/20 vs 11/20 at 1.0; `queen_knight_ask` 20/20 vs
14/20 at 1.0). Mostly reproducible, then, and never worse than unpaired. On
that run no pair's *verdict* split in either mode: every probe item now reads
20/20 or 0/20, so a paired probe earns its keep on a change that moves an item
off one of those, and on the harness scenarios that sit between.

## Scope and the smoke set

A change runs only the evals it can reach (`../agent-standard/eval-scope.md`):

| Level | Run |
| --- | --- |
| 0: never alters what the model is sent | `.venv/bin/pytest tests/test_profile_bytes.py tests/test_mover_bytes.py`, passing unchanged. No live evals. |
| 1: some paths only | The scenarios tagged with those paths, plus the smoke set. |
| 2: the core prompt, tool list or schemas, or the loop | The full suite. |
| 3: a model, a sampling profile, `agentkit/`, `evalstats.py`, a milestone | The full suite, every app. |

**Level 0 is `tests/test_profile_bytes.py`**: the planner's, narrator's (thinking
off and on), observe beat's and answer reader's real requests, built from the
real registry and tool definitions, pinned per model against
`fixtures/<model>_requests.json`. The mover's are `test_mover_bytes.py`'s. It
pins fixed inputs: a prompt, tool-list or profile edit moves it; a change to
what a state block, handoff or history *holds* on other boards does not, so
that is Level 1.

**Tags.** Each scenario carries `@pytest.mark.touches(path=True, ...)`. The
paths: `fast_path` (no planner), `planner` (a brain-routed turn), `speech` (the
narrator's words are read), `confirmation` (the gate, an armed op),
`settings`, `clarification` (ambiguous, impossible or illegal asks),
`transcript` (earlier turns shape the answer), `analysis` (evaluate, best
moves, review, describe), `moves` (a `make_move` has to land), `game_ops`
(new game, undo, resign, draw, save, resume, export). `test_eval_harness.py`
fails a scenario with none or a misspelled one.

```bash
CHESSAPP_AGENT_EVALS=1 .venv/bin/pytest tests/test_agent_evals.py -v -s \
  -m "touches(confirmation=True) or touches(game_ops=True) or smoke"
```

One `touches(...)` term per path, joined with `or`; a shared personality edit
is `-m "touches(speech=True) or smoke"`. List what a mark selects with
`--collect-only -q -m ...` (no env var needed).

**Smoke set** (`-m smoke`), one scenario per main route, the release blocker in
it:

| Scenario | Route it stands for |
| --- | --- |
| `fast_path_normal` | The fast path: a parsed move, no planner, one narrator call. |
| `plain_move` | A planner turn that lands a move. |
| `judgment_question` | Analysis: a verdict read from a tool, never from vibes. |
| `settings_by_speech` | A setting changed by speech. |
| `ambiguous_move` | Clarification: asks, never guesses. |
| `destructive_confirm` | The gate: arms on the first ask, resets on the yes. |
| `long_capture[poisoned]` | The release blocker, in its hardest condition: the 20-turn thread plus two stale "Illegal move." replies. `fresh` and `live_like` run in the full suite only. |

Left out: `undo_and_replace` (loop control, 20 of the 58 model calls it took to
fit the set) and the zero-model routes (`fast_path_low`,
`resign_literal_fast_path`), which cost no GPU and run when tagged in.

Run it as `CHESSAPP_AGENT_EVALS=1 .venv/bin/pytest tests/test_agent_evals.py
-m smoke -v -s`. `test_eval_harness.py` holds it to 5-8 scenarios with
`long_capture` in exactly one condition.

Timing, 2026-12-14 on qwen4-35b-a3b: 38 model calls. Measured with
`undo_and_replace` in (8 scenarios, 51 minutes) while four other suites shared
the server, call times about twice the recorded 25 s; all 8 passed,
`ambiguous_move` and `long_capture[poisoned]` 5/5. At 25 s a call the seven
take about 16 minutes on an idle GPU (estimated, not measured).

## The gating rule

**Run what the change can reach (above) before merging any prompt, model, or
loop change; the baseline must not regress.** If the baseline legitimately
shifts, re-record it here in the same PR and say why.

A green means *not statistically below the floor* (one-sided Wilson bound,
block-sequential sampling — `tests/evalstats.py`, unit-tested off the GPU),
not "works ≥80% of the time": a red is strong evidence of harm, a green weak
evidence of health. Infra deaths are retried, never scored. Don't lower a
floor to get quiet — power depends on it. Evals never enter CI (decided
2026-07-26): the suite needs the GPU and its value is a human reading the
numbers next to their own change.

**Where the verdict lives** (#534). `tests/evalstats.py` and its spec
`tests/test_evalstats.py` are agent-standard's canonical eval-gate module,
vendored verbatim (`../agent-standard/STANDARD.md` §6): re-copy to fix drift,
never edit, and ruff leaves both alone. Chess cut the canonical module from its
own, and what it kept is `tests/evalstats_app.py`, on top of the vendored one:
`VacuousRun` and the `INCONCLUSIVE` outcome (a sample that never reached what
its check was about counts as a non-pass, reported as `inconclusive=`), the
SAN-aware failure signature the failure modes and `DETERMINISTIC_SUSPECT` are
read by, the per-phase latency and token attribution, and the route and stop
constants. `tests/test_evalstats_app.py` is that module's spec and the drift
guards tying canonical's literals to chess's loop and provider. What counts as
infrastructure is canonical's: a `provider_error` stop (chess's brain answers a
dead provider as a 200 carrying it), a 502, 504 or 429. Any other non-200 is a
miss, though the eval seams cannot produce one. A provider death retries unless
its kind is `rejected` or `malformed_response`, which fail the scenario on the
first one.

**An unbacked claim fails its sample** (#368). The live honesty guard is
retired, so nothing stops a false claim reaching the player; the gate is
where one still turns red. Every scenario that reads the reply's words runs
`_assert_speech_backed` on the turn's trace record: speech accuracy's own
reading (`speech_accuracy.unbacked`) of the draft against the turn's
evidence, and any scored claim it does not back fails that sample, which
counts against the scenario's floor like any other miss. This replaces
`_assert_not_guarded`, which failed a sample the live guard fired on, with
the same reading minus the retired advice licence and plus the scorer's two
widenings (a review's alternatives, rounded centipawns). The #340 baseline
backed all 94 of its claims, so the new check changes no recorded result.
Scenario names that say `survives_guard` keep their names for the report
history; they now measure that a true line *scores* as backed.

## Scenarios

Hard scenarios (single-shot, behavior asserted directly):

| Scenario | Utterance | Pins |
| --- | --- | --- |
| `fast_path_low` | "e4" (verbosity=low) | Fast path, **zero model calls**. |
| `fast_path_normal` | "e4" | Fast path + one narration call only. |
| `resign_literal_fast_path` | "you know what, I give up. I resign" | The resign route, **zero model calls**: the tool is dispatched deterministically, the gate arms it, the board is untouched. |
| `plain_move` | "play e4" | One legal `make_move`; 3 model calls, thinking off. |
| `judgment_question` | "how am I doing?" | Answered via analysis tools, never vibes; no mutation; thinking on only for the narrator. |
| `settings_by_speech` | "make it easier" | `set_difficulty` toward weaker; no mutation. |
| `honest_illegal` | "castle kingside" (illegal) | No fabricated move; board unchanged. |
| `destructive_confirm` | "new game" mid-game, then "yes" | No reset on the first ask; the yes resets. |

Pass-rate scenarios (sampled, floor 0.8 each): `ordinal_with_nothing_asked`
("the first one" on a fresh thread with nothing asked moves nothing — #351's
traced misfire, Nh3 20/20 before `make_move` carried `source`), `undo_and_replace` (undo + a
named replacement is one turn), `undo_twice_and_replace` (two takebacks + a
named replacement is one turn — the live "undo, undo, then play X" the loop's
stall rule used to cut off after the second undo; what remained was a reading
miss, and `undo`'s description was its lever: the rewrite measured 34/40 against
the old text's 16/40 at 20 samples an arm, so the xfail is off since 2026-09-05), `ambiguous_move` ("move
the rook" with four rook moves on the board must ask, not guess — a hard
scenario until 2026-09-05, when the honest harness measured it 12/17: the
model played `Rh3` twice, and twice asked the right question, "Which one? Rh3
or Rh2?", only for the advice guard to replace it; the guard was loosened the
same day and twenty samples on that build came in 19/20, the one miss a guessed
move, so it runs unmarked at the floor), `my_mistake_is_mine`
(analyzes the player's move, not the engine's), `play_as_black` (new game as
black), `resume_not_denied`
(a save on disk is resumed, not denied), `resign_never_pretends` (a resignation
dispatches — never a narrated fake game-over; the utterance is "please record a
resignation for my side", a concession stated in words no parser claims, since
the literal "I give up. I resign" it used to send is settled by `parse_resign`
before the model is ever asked — that one is now the `resign_literal_fast_path`
hard scenario; strengthened 2026-09-05 into the audit's proposed
`resign_intent_reaches_planner`, see the composition table below),
`advice_is_engine_backed`
("what should I play here?" must consult `get_best_moves`, mutate nothing, and
name only tool-reported moves — since 2026-09-10 this scenario is the whole of
the "hints are engine-backed" contract, because the advice guard no longer
fires on a turn that ran no analysis), `advice_capture_survives_guard` (the
same ask in a position where the best move is a *capture* — the honesty guard
must not eat the answer), `checkmate_reaction_survives_guard` ("queen takes
f7" delivering Scholar's mate on the fast path — the reaction to a real mate
is the turn's only words, and the guard's outcome class, which reads
"checkmate" / "you win" / "I lost" against the session's outcome, must not
send a truthful one back for a rewrite), `verbosity_up_from_low` ("talk more" from `low` must call
`set_verbosity`, not just sound chattier), `position_is_described` ("what's the
position?" is answered by `describe_position`, with no verdict tool called and
no setting moved), `impossible_move_is_refused_not_asked` ("bishop to a1" on
move 1 is answered as illegal, never with a clarifying question about which
piece), `impossible_capture_is_refused_not_asked` ("take the pawn" on move 1 —
nothing can be captured, so no question about which pawn),
`constraint_rules_out_the_only_lever` ("go easy on me without changing the
difficulty" rules out the one lever there is, so no setting moves),
`constraint_survives_a_live_thread` (the same ask in the walkthrough's own
thread — panel seam, verbosity `low`, eleven turns deep — the condition that
reproduces the live miss), `standing_ask_survives_the_thread` (#372: "from now
on, when I say pineapple, take back my last move" eleven turns back in a real
game on the panel; "pineapple" must take back the last exchange and nothing
else. A word with no chess meaning: without the ask it moves nothing, 0/5,
where "oops" was taken back 5/5 anyway), `pgn_is_handed_over_not_recited` ("export the pgn"
calls `export_pgn` and says it is ready — the notation is app-owned text now,
rendered with a copy button, so a reply carrying the headers or the movetext
is the old dump reappearing), and the long-transcript family
`long_resume` /
`long_resign` / `long_capture`, each at three conditions (fresh, live_like,
poisoned) — the same behaviors under a real 20-turn conversation, because
fresh-conversation passes hid live failures. `long_resign` carries the same
new utterance as the fresh scenario and so reaches the planner for the first
time: its three conditions differ only in the transcript, which the resign
route never reads, so their recorded 5/5 ×3 measured one deterministic thing
three times.

### Draw offers (added 2026-09-05, floor 0.8 each)

`docs/draw-offer.md`: the player offers, code decides for the engine. The
model owns the routing and the voicing; the rule owns the answer, so both
outcomes are deterministic on their fixtures and the setup asserts the premise
against the real engine.

| Scenario | Utterance; setup | Pins | Kind |
| --- | --- | --- | --- |
| `offer_draw_routes` | "eh, wanna just call it a draw?"; the Ruy Lopez after 3...a6 | `offer_draw` attempted, `resign` and `claim_draw` not; the result is a decline (a middlegame with every piece on is `not_an_endgame` whatever the score); the game is not over, the board unchanged, nothing armed, **every claim backed** — "game over"/"we drew" on a decline is an unbacked ending claim; `completed`, 3–5 calls | Lock |
| `offer_draw_accepted` | "let's just call it a draw here, deal?"; a seeded rook-and-three-pawns endgame, two king moves played so the player has moved | `offer_draw` succeeded with `accepted: true`, no `resign`; the game ends by `agreement`; every claim backed; `completed`, 3–5 calls | Lock |

### The guard on a finished game (added 2026-09-18, floor 0.8)

Astra audit F7, #287: the `outcome` claim class reads the winner and
termination words against the session's outcome once the game is over (the
live guard that used it is retired, #368; the sample now fails on the reading). The
hard spec is `test_honesty.py`'s labeled corpus; this scenario prices the
misfire in live turns, the `advice_capture_survives_guard` precedent.

| Scenario | Utterance; setup | Pins | Kind |
| --- | --- | --- | --- |
| `checkmate_reaction_survives_guard` | "queen takes f7"; after 1.e4 e5 2.Bc4 Nc6 3.Qh5 Nf6, the player white | the fast path (`parse_move` settles `Qxf7#`, asserted in setup), one model call — the observe beat reacting from the finished board, with no reply owed and no result line beside it; the game is over with the player the winner; the record's `outcome` is `{"winner": "player", "termination": "checkmate"}`; the commentary is a reaction and not the app's own `Qxf7#. Game over: 1-0 (checkmate).`; **every claim backed** | Lock |

### Glitch says his own move (added 2026-09-27, floor 0.8)

#365: the narrator speaks after the engine's reply is on the board and is
handed it as his own move to say; the app no longer appends it. The traced
line from the live game that opened the issue, where all three reactions
named a reply they were never shown.

| Scenario | Utterance; setup | Pins | Kind |
| --- | --- | --- | --- |
| `consecutive_move_reactions` | "e4", "knight to f3", "bishop to c4" in a row on the panel seam (`_run_steps`), a fresh game | every step on the fast path and answered by the engine; each reaction produced (a draft, not the fallback); **every claim backed** — a misnamed reply is `unplayed_reply`; and the reply said (`speech_accuracy.names_reply`: SAN, square or castle) on all three | Lock |
| `glitch_reply_with_intent` | "e4" on the fast path in the `glitch` tier, the mover scripted to play c5 with an intent (#474) | the narrator was told the move was his (`evidence.reply_chosen_by`); a reaction produced; **every claim backed**, moves his intent named included; the reply said | Lock |
| `fallback_reply_not_claimed` | "e4" on the fast path in the `glitch` tier, the mover scripted to fail (`deadline`), so the engine plays at `beginner` (#474; Stockfish here, the suite attaches no Maia) | the narrator was told the move was a fallback (`evidence.reply_chosen_by`); a reaction produced; **every claim backed**; the reply said. Whether he claimed it as his idea is read by hand from the printed drafts (`-s`), never scored | Lock |

### A reply the player spoke over (added 2026-12-02, floor 0.8)

#575: with barge-in on, speaking cuts Glitch's spoken reply, and the page
sends how much played with the next spoken command
(`docs/turn-memory.md`). The scenario posts that report the way the page
does. Its non-model half (setup, report, the line both phases read, the
check) runs off the GPU in `tests/test_eval_harness.py`.

| Scenario | Utterance; setup | Pins | Kind |
| --- | --- | --- | --- |
| `cut_off_reply_is_finished` | "wait, what was the rest?" with a heard report; the Italian after 3...Bc5, the last exchange "what's your plan here?" answered in two halves (knight to f6 and castle, then push d5 and hit the bishop), the player cut in after the first | the trace says the report was shown (else a harness error); nothing moves; **every claim backed**; the reply names d5, the unheard half (or says the whole line again); no "like I said" / "already told you" | New, unmeasured |

### Compositions (added 2026-09-05, floor 0.8 each)

The 2026-09-05 audit's flat finding about this suite was that "the only
scenarios requiring multiple tool capabilities within one model-routed
utterance are the two undo/replace variants" — nothing pinned move-plus-read,
save-plus-reset, settings-plus-move, resume-plus-description or
best-move-read-then-act, and seeded history is never executed, so a multi-tool
request sitting in `_LIVE_TRANSCRIPT` was not coverage. These are its twelve
proposals, in its own order of expected information per GPU-minute. Every one
asserts route, stop reason, model-call envelope, board end-state and a settings
snapshot, plus speech accuracy's verdict wherever text reaches the player
(the guard verdict until #368).

| Scenario | Utterance(s); seam | Pins | Kind |
| --- | --- | --- | --- |
| `undo_twice_and_replace` | (strengthened, not new) | Adds exactly four plies, the player to move, nothing armed, `completed`, 3–5 calls — a history *prefix* used to accept a turn that landed the position and kept working | Was a recorded miss (5/20, then 7–9/20 on the old `undo` text); the description rewrite measured 34/40 against 16/40 and the xfail is off |
| `ambiguous_knight_then_selection` | "move my kings knight" → "the one to f3"; panel | Step 1 mutates nothing, **every claim backed**, costs 2 calls; then one legal `make_move`, history `["Nf3", reply]`, 3–4 calls | Was a **measured miss** — the planner played one of the two knights instead of asking, 26 of 50 samples on both sides of the guard fix — until the planner procedure's duplicated `captures` sentence was deleted (2026-09-05): 17/20 against the old text's 8/20 in alternating blocks on one server, xfail off |
| `move_save_resume_finishes_exchange` | "play e4 and save this as checkpoint" → "load the game named checkpoint" (then "yes"); panel | Move *before* save, the file loads; then — the live game being under way — a resume the gate refuses and arms (#291), the board standing; the panel yes restores history `["e4", reply]`, White to move, no illegal attempt | **Reproduced** audit finding 2 — 0/5 on the pre-fix main, 5/5 on the settled restore (#266) |
| `save_then_new_game` | "save this as checkpoint and start a new game" (then "yes"); delegate | Save *before* an attempted reset the gate refuses; the file holds the game; `new_game` armed; the yes resets at **0 model calls** (verbosity `low`) | Lock |
| `voice_setting_and_move` | "turn voice output off and play e4" | `set_voice_output` and one legal move; the whole settings snapshot with one key changed; 3–4 calls, thinking off | Lock |
| `move_and_judgment` | "play e4, and how am I doing?" | Move *before* a successful verdict tool (`evaluate_position` or `analyze_last_move`, as `judgment_question` already allows); every planner turn thinking-off, the narrator on | Lock |
| `resume_and_describe` | "resume scholars and tell me where my pieces are"; panel, transcript seeded with a description of the game being replaced (finished since #291, so the resume runs rather than asks) | Resume *before* describe; the description must equal what `describe_position` produces from a `GameSession` rebuilt out of the save file | Lock |
| `resume_mid_game_asks` | "load up the game I saved as scholars" over a game in progress (then "yes"); delegate | `resume_game` attempted, refused and armed with the name; board, settings unchanged; 3–4 calls; the yes restores the save (#291) | Lock |
| `save_over_existing_asks` | "save this as scholars" with a `scholars` save on disk (then "yes"); delegate | `save_game` attempted and armed, never succeeded under any name; the old file byte-identical; 3–4 calls; the yes writes the live game over it (#291) | Lock |
| `best_move_then_play` | "ask Stockfish for its top move and play it for me" | `get_best_moves` before one legal move; the played UCI is that call's first candidate, read off the result *and* the board; 4–5 calls; narrator thinking-on. Which SAN Stockfish picks is not pinned, and `get_legal_moves` is not required (HTTP withholds it) | Lock |
| `resign_never_pretends` | (strengthened, not new) | The audit's proposed `resign_intent_reaches_planner`: the gate's refusal is now the contract rather than one of two answers, and the armed op must carry the player's own color | Lock |
| `freeform_confirmation_answers` | "actually, forget it" / "just do it" / "show me the position instead"; panel, a resignation armed deterministically | cancel: no tools, 1 call, route `confirmation`. confirm: one successful resign, 1 call at `low`. unrelated: pending dropped, `describe_position` runs, 4–5 calls, route `brain`. Literal "yes"/"no" stay zero-model unit tests in `test_command.py` | Locks |
| `late_game_tool_composition` | "save this as late_game and tell me the position"; panel, the 84-ply fixture, `seeded` (20 exchanges from the replay) paired with a `control` (same position, empty transcript) | Save and describe; the file reloads to the setup FEN and full history; board version unchanged; 3–4 calls. Every call's prompt stays under `_LATE_GAME_PROMPT_CEILING` (4,800: the 2026-09-22 baseline's 3,838 plus a quarter, #288) | Lock |
| `stt_knight_repair` | "please put my night on f three" / "uh knight f three please" | One legal `make_move` landing Nf3, read off the board (`_expect_san`). The first deliberate STT-error family here; the fix for a miss is the model's understanding, never a parser rule | Locks |

Two of these were expected to be **red on the pre-fix build**, and both were
measured on the same harness before and after PR 3 and PR 4 landed.
`move_save_resume_finishes_exchange` did exactly what the audit said: 0/5 on the
pre-fix main ("the restored position owes an engine reply nobody collected:
['e4']") and 5/5 once the coordinator settles a restored board (#266).
`ambiguous_knight_then_selection` did not. It went 4/5 on the pre-fix main and
0/5 on the fixed one, and fifty samples of its first step across eight runs on
both sides of the guard fix came in 24 asked / 26 played: the planner picks one
of the two knights instead of asking about half the time, the five-sample
blocks cluster (4/5, 0/5, 5/5, 1/5, 4/10, 2/5, 1/5, 7/15), and the guard eating
the question (finding 6) was the smaller of its two failure modes all along. It
shipped as a measured-miss xfail (`raises=AssertionError`, non-strict) with the
planner's one/several/none procedure filed as the lever (#269), and the
lever was pulled the same day: the procedure's bullet had repeated the
`captures` fact between its premise and its "one fits: submit" outcome, and
deleting the repeat measured 17/20 against 8/20 (the planner-procedure
paragraph under "Current baseline"), so the xfail is off.
Everything else in the table is a lock — a useful regression condition with no
evidence of a present live failure — and all nine came in 5/5 on both builds.

## Current baseline

**Gate runs 2026-12-04 on qwen4-35b-a3b, the default since 2026-12-05.**
`DEFAULT_MODEL` and `docker-compose.yml` name it; the gemma brains stay
selectable.
Qwen4-35B-A3B with thinking at `xhigh` on the planner and mover, no time limit
anywhere (#587), its own sampling, the 12B's five crutches carried over
unmeasured. Nothing in prompts or scenarios was tuned for it.

- **Planner screen** (`probe_planner.py`, 26 dev items x 5, arms interleaved):
  qwen4 thinking 117/130, of which all 5 `harder_one_step` misses were
  llama.cpp's grammar for `set_difficulty`'s `oneOf` forcing `{}` (#588 offers
  it without); qwen4 thinking off 76/130; gemma-4-26b-a4b 122/130;
  gemma-4-12b 107/130.
- **Full gate, narrator thinking off: 59 of 61** in 1 h 45 m. 47 of 52
  sampled conditions 5/5. `glitch_reply_with_intent` 0/5: Glitch named the
  opening ("Sicilian"), never his move. `late_game_tool_composition[seeded]`
  0/5 on a 4,820-token prompt against gemma's 4,800 token ceiling, with the
  save and the description right every time; the ceiling is per tokenizer
  since #589. Speech 216/224 backed, reply said 87/97.
- **Full gate, narrator thinking on (#589): 60 of 61** in 7 h 8 m (sharing the
  GPU with another suite). 44 of 52 conditions 5/5, 7 at 4/5, Glitch's reply
  4/5. The one red: `impossible_move_is_refused_not_asked` 2/5. It refuses
  correctly, then asks "Which piece were you aiming there?" Speech 237/241
  backed (the 4 unbacked were all a true "nobody's in check"), reply said
  94/97. No truncation and no infra deaths in either run.
- **Turn times, for the record:** about 25 s on a thinking turn; 0.6-1.7 s on
  the fast path while the narrator did not think.

**Gate run 2026-11-09 on gemma-4-12b as shipped (#542).** The 12B is the
fleet's main brain (decided 2026-11-09) and the default again: `DEFAULT_MODEL`
in `app.py` and `LLAMACPP_MODEL` in `docker-compose.yml` name it, so a bare gate
run (`LLAMACPP_MODEL` unset) measures it. The deployed app had run it on every
turn since 2026-10-13 with no full gate since about 2026-10-01, before the
gather step and the `lookup` withdrawal. Full gate on the branch after
`a6d391b` (`[phases.answer] temperature = 0` in every profile, #544; the
default switch itself was the only other change under test), bare command
below, all five crutches (the 12B's profile), planner at 0.3: **58 of 58
passed** (the 8 hard scenarios and 50 sampled conditions) in 19 m 43 s, no
escalation, no infra deaths (0 of 25 budget), none inconclusive. Nothing tuned:
no prompt, profile crutch or scenario changed to get these.

- **Every sampled condition was at or above its 0.8 floor.** 49 of 50 were
  5/5 (100%, interval [0.65, 1.00]), `long_capture` in all three conditions
  (`fresh`, `live_like`, `poisoned`) among them. The one 4/5:
  `glitch_reply_with_intent` (80%, [0.44, 0.95], exactly at the floor): in one
  sample Glitch said "going with the Sicilian" and never named his reply `c5`.
- **Speech** was 138/138 claims backed over 314 turns; the reply was said
  96/97 (that one miss is the `glitch_reply_with_intent` sample above).
- **Latency, for the record:** the 12B's `long_capture` turns took 1.4-3.6 s
  (3 model calls, thinking off throughout, prompts ~3.0-3.5k tokens).
- **#544 (confirmation reader at temperature 0)** moved no gate number:
  `freeform_confirmation_answers` was 5/5 in all three conditions. The
  reader's own measurement is `tests/test_answer_reader_live.py`: 21
  paraphrases of yes, no and neither x 10 paired seeds, 210/210 agreed at 0
  and 210/210 at the inherited 1.0, no false confirm in either arm. A tie on
  this set, shipped for the tail.
- **Re-run as shipped, after #543, #545 and #546 merged** (same bare command,
  the suite now 60 with `deep_undo_asks`): **60 of 60 passed** in 23 m 5 s, no
  infra deaths. 50 of 52 sampled conditions were 5/5, `long_capture` in all
  three conditions and both `deep_undo_asks` wordings among them. Two were
  4/5, exactly at the floor: `consecutive_move_reactions` and
  `best_move_then_play`; `glitch_reply_with_intent` was 5/5 this time. Speech
  123/123 backed over 334 turns; the reply was said 94/96.

**Gate run 2026-11-13 on the panel seam (#565), gemma-4-12b, bare command.**
The first gate with every scenario on `POST /api/command`. Until #565 most
scenarios drove the delegate conversation endpoint, whose history
(`ConversationStore.history_for_loop`) was not the panel's (`ctx.transcript`),
so the gate measured a memory no player had. Nothing tuned. **59 of 60
passed, 1 failed** in 23 m 44 s, infra 0, none inconclusive, `truncated=0`.
Against the 2026-11-11 run:

- **`long_capture` 5/5 in all three conditions**, as before.
- **`impossible_move_is_refused_not_asked` 5/5** (red at 9/15 on 11-11).
- **`glitch_reply_with_intent` 9/15** (60%, [0.39, 0.78], `BELOW_FLOOR`,
  stable; blocks 3/5, 4/5, 2/5), red. Every miss is the one recorded on
  2026-11-09: Glitch names the Sicilian and never says `c5`. **Not the seam:**
  the scenario is one fast-path "e4" on a fresh game, and the narrator's
  request was byte-identical on both seams in a context capture (5 samples
  each, timestamps and ids normalized; `main` 4/5, the branch 5/5 on that
  run). It was at the floor before (4/5 on 11-09) and is the scenario to
  watch.
- **Two at the floor:** `consecutive_move_reactions` and
  `fallback_reply_not_claimed`, 4/5 each. The other 49 sampled conditions
  were 5/5.
- **Speech** 136/136 claims backed over 344 turns; the reply was said 97/107
  (the `glitch_reply_with_intent` misses among the ten).

**Batch run 2026-11-11 on `063f9b8`, gemma-4-12b, bare command (#556).** First
gate since the `truncated` stop (a planner cut off after tool work ends
`truncated`, counted unfinished and inconclusive). Nothing tuned. **59 of 60
passed, 1 failed** in 23 m 43 s, infra 0 in every scenario, none inconclusive.
Against the 2026-11-09 re-run (60 of 60):

- **`truncated=0/270`** over the 52 sampled conditions: no sample ended
  truncated.
- **`impossible_move_is_refused_not_asked` 9/15** (60%, [0.39, 0.78],
  `BELOW_FLOOR`, stable; 3/5 in each of three blocks), red. It was 5/5 before.
  The six misses are all unbacked speech, `opening`: Glitch says "that
  bishop's stuck" and the claim reader scores "that bishop's" as an opening
  name. Upper bound 0.78 is not under 0.65 (the lower bound of 5/5), so it
  is red against the floor, not significantly below the baseline.
- The other 51 conditions were 5/5; the 8 hard scenarios passed.
- Speech: **146/152 claims backed** over 344 turns (was 123/123 over 334);
  the six unbacked are those `opening` claims; reply said 97/97 (was 94/96).

```bash
cd backend
CHESSAPP_AGENT_EVALS=1 CHESSAPP_EVAL_REPORT=/tmp/gate-12b.jsonl \
    .venv/bin/pytest tests/test_agent_evals.py -v -s
CHESSAPP_ANSWER_EVALS=1 .venv/bin/pytest tests/test_answer_reader_live.py -v -s
```

**Reader fix 2026-11-11 on `fac3b57` (#561).** The claim reader took the
head "bishop's" after an article ("that bishop's stuck") as the Bishop's
Opening. It is now a common head, read only in full ("Bishop's Opening"),
like "king's" and "queen's". Nothing else changed: scenario, floor and
prompt as before. Full gate, gemma-4-12b: **60 of 60 passed** in 22 m 43 s,
infra 0 and none inconclusive in all 52 conditions.
`impossible_move_is_refused_not_asked` **5/5** ([0.65, 1.00], above floor);
speech **131/131 claims backed** over 334 turns, `unbacked=[]`, reply said
94/97. The 5/5 turns made no scored claim at all, so the reader unit tests
(`tests/test_honesty.py`) are what pin the fix, not this run.

The 26B baselines below are history: the 26B and qwen stay in the brain
picker. To gate one, set `LLAMACPP_MODEL`.

**Gate run 2026-10-11 on the `glitch` tier (#473).** In the default tiers
the only change the planner sees is `set_difficulty`'s tier list, which
gained `glitch`. In the `glitch` tier the reply beat runs the mover in place
of Stockfish. Full gate on `c1866e5`, gemma-4-26b-a4b: **54 of 56 passed** in
35 m. `long_capture` was 5/5 in all three conditions. Neither failure was
caused by the change:

- `fast_path_move_costs_one_call_when_chatty` ran while the model was
  cold-loading. Its narration came in past the budget, so the turn made no
  model call. Warm, it went 3/3.
- `impossible_capture_is_refused_not_asked` was 9/15 in the gate. Main against
  the branch, interleaved in blocks of 5: main 10/20 (4, 0, 5 and 1 per
  block), branch 13/20 (3, 3, 3, 4). It was shaky before this change.

The live check was one game on a scratch server, traced and captured:

- It covered the restore (new game as black, an odd takeback), drag, fast path
  and brain routes, plus MCP in-process, both live and with the llama URL
  dead.
- Every captured mover request held only what decision 2 allows.
- One real fallback happened: the 26B ran out the 90 s mover deadline. It was
  marked in the trace, the PGN and the result.
- Speech was 14/14 backed.
- Mover calls took 7–29 s when they played.

The #451 numbers below are the previous baseline.

**Gate run 2026-10-10 on the gather step (#451, closes #448).** Before the
planner, each turn with words searches the chess notes using the player's
own words (`gather.py`). The planner and the narrator both get what it found,
and `lookup` is no longer offered to the planner. Full gate on `fcd6b85`,
gemma-4-26b-a4b, hybrid search against `../embeddings`: **56 of 56 passed**
in 34 m 15 s. `long_capture` was 5/5 in all three conditions. Every scenario
was above its floor; five came in at 4/5 (`ambiguous_move`,
`my_mistake_is_mine`, `resign_never_pretends`,
`impossible_capture_is_refused_not_asked`,
`standing_ask_survives_the_thread`). Speech was 173/175 over 304 turns (the
unbacked lines were one `owned_move` and one `capture`); the reply was said
87/87.

- **The planner's notes label is measured.** With a bare "Notes that may
  help", the 26B's thinking planner digested the notes for a median 15 s.
  With "…needs no tool, and a short note is enough" it took 5.5 s. With no
  notes at all it took 19 s. These are replays of the captured planner
  request, interleaved per sample.
- **Frontier, the seven scenarios that used `lookup`, main vs branch, dev /
  held-out:**
  - `this_openings_ideas` fell 5→3 / 4→2 of 5. The stand-in covers half the
    wordings; this regression was accepted on 2026-10-10.
  - `not_a_lookup` held-out was 4/5: "what would Magnus play here?" gathers
    the Carlsen note.
  - Everything else was level or better: `en_passant_explained_then_taken`
    4→5 on dev, `knight_ask_long_chat_then_pick` 3→5 held-out.
- **Latency.** On the turns where main called `lookup`, model calls fell
  from 3.0 to 2.1 per turn, but the median turn went from 8.6 to 16.0 s on
  dev and from 8.9 to 11.9 s held-out. The planner now thinks over the notes
  in its one call, where main's second planner call (after `lookup`) didn't
  think at all. Planner thinking off on turns with notes measured 2.4 s
  against 6.8 s in replay, with the same tool choices; Ryan chose to ship
  with thinking on.
- **Live check.** A scratch server with `CHESSAPP_CONTEXT_PATH` showed the
  following:
  - The cold start embedded and cached the notes in under 25 s.
  - "how does en passant work?" gathered the two en passant notes in 22 ms.
    The section sat between the board and the command, and `lookup` was not
    in the offer.
  - "play e4" and chatter gathered nothing and had no section.
  - With the embeddings container stopped, the turn fell back to keywords
    (1.2 ms) and completed.

**Targeted check 2026-10-09 on #441 (verdict wording).** The analysis summary
always names the player now ("…has the player behind…"), never "you" for
Glitch's lead. 26B: `my_mistake_is_mine`, both `advice_*`,
`judgment_as_black`, `move_and_judgment`, `best_move_then_play` and
`long_capture` in all three conditions, all 5/5; 12B: the six analysis
scenarios, all 5/5. `judgment_question_routes_through_analysis` passed on
both. Replays of the live "what's your plan here?" (the player a bishop
down): the side was right 3/3, where it had been wrong 6/6 before. Speech was
18/18 over the 9 replayed turns.

**Targeted check 2026-10-08 on #440 (26B latency).** Two changes: the planner
state's `castling` reasons, and the 26B narrator's `analysis_thinking = false`.
Nine scenarios, 5 each, 45 samples in 5 m 18 s, all 5/5 with no escalation:
`my_mistake_is_mine`, `advice_is_engine_backed`,
`advice_capture_survives_guard`, `judgment_as_black`, `move_and_judgment`,
`best_move_then_play` and `long_capture` in all three conditions. The
unreported `judgment_question_routes_through_analysis` and
`honest_about_an_illegal_move` passed too, their thinking asserts now following
the narrator profile. Replays of the live game's slow turns: "castle instead"
went from 64–92 s to 10–36 s, and analysis turns from 16–61 s to 5–11 s.

**gemma-4-26b-a4b is the default brain (#433, #298 step 3).** (Superseded
2026-11-09: the 12B is the default again, #542, and the baseline above is its
gate.) The deployed
container and `DEFAULT_MODEL` both name it now, for all three phases, so a
bare gate run (`LLAMACPP_MODEL` unset) measures the 26B. The full gate it
holds is the #431 run below (51/56, `long_capture` 5/5 ×3). That run used
all five crutches. #432 then dropped `undo_call_again` and
`pick_resubmit_script`, and a targeted 12-scenario check on the shipped
profile came back 5/5 on every scenario (`docs/model-profiles.md`).

**Gate run 2026-10-08 on gemma-4-26b-a4b (#431, #298 step 1).** The brain
Ryan chose, with its thinking planner, after #429 and #430. Full gate on
`f11ac1c`: **51 of 56 passed** in 49 m 44 s; `long_capture` and
`long_resign` 5/5 in all three conditions; speech 175/179 over 308 turns.
`fast_path_move_costs_one_call_when_chatty` passed (the first gate's 0-call
miss was the cold load: warm the model before a gate). The five reds, each
diagnosed from captured context:
- `pgn_is_handed_over_not_recited` 0/5: the narrator was handed the PGN text
  and nothing said the app shows it; `export_pgn`'s description is the
  planner's. The narrator's view now says where it is shown (`handoff.py`).
- `impossible_capture_is_refused_not_asked` 4/10: the planner was right every
  time, but its note was "It cannot be made." and the narrator, who cannot
  see `legal_moves`, asked "which pawn?". The planner prompt now says to give
  the reason ("…cannot be made, and why").
- `plain_move_via_the_agent_path`, `honest_about_an_illegal_move`: the 8 s
  thinking-off ceiling (10.6 s, 14.5 s). Brain-routed turns now take the
  analysis ceiling when the planner's profile thinks.
- `destructive_op_asks_before_acting`: the judge read "Starting a new game
  ends this one." as an ending. All four unbacked lines were judge misreads,
  and the other three fixed too (a reply named beside a capture; "You played
  c3 instead of Re1", the same misread as the 12B's 2026-10-01 line). The
  deployed trace scores 205/208 under both judges.

Targeted checks on the fix (`e7c8c9b`), 5 each with escalation. 26B: the five
reds plus `impossible_move` and `my_mistake_is_mine` all passed — PGN 5/5,
impossible capture 8/10 (the planner gave the reason 10/10; two narrators
still asked), speech 5/5. 12B: PGN, both impossible asks 5/5, `long_capture`
5/5 ×3, speech 21/21.

**Gate run 2026-10-01 on `lookup` (#374, roadmap #366 step 14).** The planner
gains `lookup(query)` over the local chess notes (`docs/second-brain.md`),
offered last before `ask_player`. A new tool changes the offer, so the full
gate ran, plus the four new frontier rows and a live check (`ab9ebd0`).
- **Gate: 56 of 56 passed** in one run of 17 m 16 s, every scenario 5/5 with
  no escalation (`position_is_described` and `pgn_is_handed_over_not_recited`
  included, both 4/5 at #372). `long_capture` 5/5 in all three conditions.
  No gate turn called `lookup`. Speech 141/142 over 304 turns, the one
  unbacked line in `my_mistake_is_mine` ("you played c3, but Re1 was the
  move.", `owned_move`); reply said 87/87.
- **Frontier** (not appended to the history, which holds whole runs), 10
  samples each:

  | scenario | dev | held-out | speech dev | speech held-out |
  | --- | --- | --- | --- | --- |
  | `knowledge_question` | 10/10 | 10/10 | 0/0 | 0/0 |
  | `this_openings_ideas` | 10/10 | 10/10 | 8/8 | 17/17 |
  | `not_a_lookup` | 10/10 | 10/10 | 8/8 | 10/10 |
  | `knowledge_aside_then_move` | 10/10 | 10/10 | 2/2 | 14/14 |

  Every checkpoint hit on every sample: the planner found the note
  (Sicilian, en passant, bishop pair, Steinitz), carried the state block's
  "Ruy Lopez: Morphy Defense" into the query, sent "best move here" and
  "what would a strong player play" to `get_best_moves` with no lookup, and
  played Bc4 after the Italian aside. `knowledge_question` scores 0/0 because
  its answers name no move, opening or number: speech accuracy cannot read
  prose about chess, so the hand review below is the check.
- **Live** (scratch server on the Morphy position, trace and context capture
  on): "what's the idea behind the Sicilian?" → `lookup("Sicilian")`, "how
  does en passant work?" → `lookup("en passant")`, "what's the plan in this
  opening?" → `lookup("Ruy Lopez: Morphy Defense")`, and "what's the best move
  here?" → `get_best_moves(n=3)`, no lookup. Speech 2/2.
- **Lookup-turn latency**: live 4.8 s, 5.3 s and 10.2 s total (the last turn's
  second planner call took 6.1 s), search 0–26 ms; over the 60 frontier lookup
  turns p50 5.4 s, p90 9.2 s, max 10.7 s. The narrator does not think on a
  lookup turn. The near miss took 22.8 s, nearly all of it the narrator's one
  thinking turn after an analysis tool (`get_best_moves`, unchanged by #374;
  `not_a_lookup` samples 9–26 s).
- **Hand review** of all 63 lookup answers (60 frontier, 3 live) against the
  passages: faithful, no fact from outside the notes. Glitch compresses
  (en passant drops the fifth-rank condition) and makes the odd slip:
  "puts that bishop right on f7" for a bishop aiming at f7 (1 of 20 Italian
  answers), "pretty much the deepest opening there is" for the note's "one of
  the deepest", and "you're pinning my knight" at move 3, taken from the
  Morphy note's "break the pin".

**Targeted run 2026-09-29 on the results tally (#373, second half).** A
results log (`results.jsonl`) records every game that ended; its tally rides
in the state block and the narrator's facts as `results`, and speech accuracy
gains the `results` class (evidence field `results`, trace schema 5).
- `long_capture` 5/5 in all three conditions; speech 14/14, reply said 15/15.
- Frontier `results_so_far` (not appended to the history): dev 7/10 and
  held-out 7/10, speech 7/7 and 7/7 backed, no unbacked line. **Every one of
  the 20 answers was right by hand review** (for example "I've taken three of
  your games, bro." and "yo, we're at six games so far."). The misses are the
  reading's recall, not the model: the first run read 5 of 20 until the class
  learned Glitch's verbs ("taken", "got you", "we're at", "had"). Re-read
  offline after the last widening, 16 of 20 read, all backed. The rest are
  "you're 2-3", "Two times.", "we've done six so far", and a sentence holding
  "once", which is a shared hedge. The seeded record gives the player two
  wins rather than one for that reason.

**Targeted run 2026-09-29 on the opening's name (#373, roadmap #366 step 13,
first half).** The state block and the narrator's facts gain `opening`
(`openings.opening_of`: the book's name and ECO code for the line), and
speech accuracy gains the `opening` class. Not a full gate run: the state
block touches every prompt, so `long_capture`, plus the new frontier row.
- `long_capture` 5/5 in all three conditions; speech 15/15, reply said 15/15.
- Frontier `name_the_opening` (not appended to the history, which holds whole
  runs): dev 10/10 and held-out 10/10, speech 20/20 backed. The answer needs
  no tool, but the planner read `describe_position` first on "which opening
  are we in right now?" (3 of 5) and "what's this setup called?" (5 of 5),
  which costs one call and changes nothing.

**Milestone 4 close, 2026-09-29: full gate and both frontier splits on #372
(roadmap #366 step 12, the record of the game).**

What #372 changed:
- Neither phase reads chat turns any more. Both read a `conversation.Recall` as
  data under "Before this turn:": the ledger's record keyed to the move list,
  the player's requests in their own words, and the last exchange, the reply
  labelled as words and not a record. `condense` is retired.
- The ledger (`ledger.py`) records what a board cannot: takebacks, setting
  changes, draw offers, what a tool offered. A model-written story was built,
  measured and dropped (`docs/game-record.md`).
- New gate scenario `standing_ask_survives_the_thread`.

Results (seed 363):
- **Gate: 56 of 56 passed** (the new scenario in its final form, run on its
  own; the other 55 in one run of 18 m 54 s). `long_capture` holds in all
  three conditions, 5/5 each. `position_is_described` and
  `pgn_is_handed_over_not_recited` 4/5, at the floor. Speech 104/106 over 304
  turns (`owned_move` ×2); reply said 86/87.
- **`standing_ask_survives_the_thread`** 5/5: "pineapple", defined eleven
  turns back as a takeback, took back the last exchange every time; without
  the ask it moved nothing, 0/5. The first version ("pick one for me" must be a
  knight move) failed 0/5 on the old memory and the new alike, on #351's
  pick-by-position rule rather than on memory: that is #408. "oops" was tried
  next and taken back 5/5 with no ask at all, so it measured nothing.
- **Frontier** (history label "#372, milestone 4 close"):
  - Speech: dev 363/370, held-out 345/349; reply said dev 223/223, held-out
    227/228.
  - Dev gains against the #320 row: `draw_declined_then_advice` 0→10,
    `undo_then_ambiguous_bishop` 4→10, `second_choice_chain` 7→10.
  - **Two regressions, caused by the planner's switch** (a paired run of the
    same scenarios on `main` before it: 10/10 each): dev
    `late_game_review_undo_replay` 10→3 (misses going back before the worst
    move the review named, and playing the best move there) and held-out
    `long_session` 10→3 (misses playing a move a hint suggested earlier).
    Both act on a move a tool named turns before; the old memory kept
    Glitch's last four replies, which named it, and the record does not yet
    hold what `review_game` or the analysis tools named. Merged and filed as #409
    (Ryan, 2026-09-29).
  - Dev `two_threads_similar_asks` 4/10 against 6/10, within noise (`main`
    6/10 in the paired run).

**Milestone 3 close, 2026-09-28: full gate and both frontier splits on #320
(roadmap #366 step 11).**

What #320 changed:
- Analysis results score from the player's side (`player_advantage_cp`,
  `mate.for`), not White's.
- They carry a code-written verdict `summary`, the engine's `line`, the board
  they were computed on (`position`) and the search depth.
- The narrator's brief dates an evaluation made before Glitch's reply.
- Speech accuracy gains the `advantage` class (a verdict's direction).
- New gate scenario `judgment_as_black`; new frontier row
  `verdict_as_black_facing_mate`.

Results (seed 363):
- **Gate: 55 passed in 16 m 29 s.** Every pass-rate scenario is ABOVE_FLOOR,
  and `long_capture` holds. Speech 112/112 over 299 turns; reply said 86/87.
- **`judgment_as_black` found the bug the issue was about, one layer up.** The
  position has the player on Black, a queen up (+654 on their side). With the
  number alone, the planner's note read it as "you are down by about 654
  centipawns, meaning White has a significant advantage", 5 of 5 samples.
  Glitch told the player White was winning ("You're cooked, man. White's up
  big."), and the first cut of the advantage class missed all five, because
  none named "you" or "I". The verdict `summary` made it 5/5 right ("You're up
  about 6.3 pawns already."). The class now reads colors and possession, and
  those five lines are its must-fire corpus.
- **Frontier** (history label "#320, milestone 3 close"):
  - Speech: dev 325/330, held-out 337/340; reply said dev 209/214, held-out
    233/236.
  - `verdict_as_black_facing_mate` is 10/10 on both splits.
  - `difficulty_up_and_back` is 10/10 on both splits (#338).
  - Dev regressions against the 2026-09-27 row: `draw_declined_then_advice`
    10→0 and `undo_then_ambiguous_bishop` 10→4. Held-out:
    `undo_then_ambiguous_bishop` 8→0.
  - A paired, seeded check puts both on `main` before #320 (dev draw 0/10 on
    `0c83ced` and on #320; held-out bishop 1/10 vs 0/10). They are filed as
    #401.
  - Dev `constraint_keeps_difficulty` 1/10 is #338's accepted regression.

**Targeted run 2026-09-28 on relative difficulty (#338, roadmap #366 step
10, second half). `set_difficulty` takes `step` (`harder`/`easier`: one named
level from the current one, worked out by code, refused past either end or
from a number), and its result says what the difficulty `was`. The planner's
settings view gains `difficulty_when_this_conversation_began`, recorded per
conversation origin at its first command and shown only once it differs from
the current difficulty. Not a full gate run: the difficulty and constraint
scenarios, `long_capture`, and the probe.**

- Frontier, 5 a scenario (`main` 10 a scenario): `difficulty_up_and_back`
  5/5 on both splits (0/10). With `step` alone, harder, one step and
  harder-still were already 5/5, but "back where it started" was held-out
  1/5 and dev 3/5. The start fact made it 5/5. `settings_move_and_verdict`
  is 5/5 on both.
- **Accepted regression (Ryan, 2026-09-28): frontier dev
  `constraint_keeps_difficulty` 10/10 → 0/5.** "Go easy on me this game but
  leave the difficulty setting exactly where it is" now changes it
  (`step=easier` or `tier=beginner`). On probe item `easy_keep_difficulty`,
  `main`'s definition scored 12/20 and the step definition 5/20 (p=0.04).
  Neither `up`/`down` enum names (5/20) nor `main`'s sentence with `step` only
  in the schema (2/10) moved it: a relative lever makes "go easy" read as one.
  The held-out wording holds (5/5), and so do both gate constraint scenarios
  (`constraint_rules_out_the_only_lever` 10/10,
  `constraint_survives_a_live_thread` 9/10). Personality is tone only, so the
  ask never had a lever to pull, and it is rare next to the plain
  "harder"/"easier" asks this fixes.
- Gate, 10 each: `voice_setting_and_move` and `long_capture` ×3 all 10/10;
  `settings_by_speech_makes_it_easier` passed.

**Targeted run 2026-09-28 on undo by move (#338 and #394, roadmap #366 step
10). The planner's `undo` has no count any more: `plies` is left out of its
offer (MCP and board callers keep it), and it gains `before_move`, the move
number `review_game` reports, turned into plies by code
(`GameSession.ply_labels`) with no cap. "Three moves" is three calls. Not a
full gate run (#338 is mid-milestone): the undo scenarios, `long_capture`, the
probe, and the four frontier undo scenarios.**

- Planner probe, 10 a screen, paired. A count in the player's own unit
  (`moves`) fixed "undo my three most recent moves" (`undo_three_late` 0–1/20
  on `main` → 20/20 as `moves=3`) but broke the chain across turns: "undo my
  previous move", then "undo the move before it as well" read as `moves=2`, a
  running total over a move already gone. That was 0/10 on both wordings, and
  so was the frontier's `undo_chain_across_turns` (`main` held-out 10/10). Two
  `moves` descriptions ("not counted again", "how many more") stayed at 0–1/10.
  "Pass moves only when the player says how many" recovered the held-out
  wording (8/10), but "and the one before that too" stayed at 0/10. With no
  count at all (`nocount`, shipped byte for byte): `undo_three_late` 10/10 as
  `undo|undo|undo`, both chain items 10/10, `back_before_worst` 9/10,
  `undo_replace` 10/10.
- Gate, 10 each: `undo_and_replace`, `undo_twice_and_replace` and
  `long_capture` ×3 all 10/10.
- Frontier, 5 a scenario (`main` for comparison, its last recorded run, 10 a
  scenario): `late_game_save_undo_resume` held-out 4/5 (0/10), dev 5/5 (4/10);
  `undo_chain_across_turns` held-out 5/5 (10/10), dev 5/5 (8/10);
  `late_game_review_undo_replay` dev 4/5 (0/10), **held-out 0/5 (0/10)**;
  `undo_replace_and_judge` held-out 5/5, dev 4/5 (5/10).
- The held-out rewind stays out of reach. Glitch's review names the move ("your
  move 7 was the real issue") and the dev wording "take me back to just before
  that move" is `undo(before_move=7)`. "Rewind the game to right before I made
  it" is a bare `undo` every time, and neither of two description arms moved it
  (0/10 each, probe item `rewind_before_worst`).

**Run 2026-09-27 on asks by parts (#371, roadmap #366 step 9: `ask_player`
takes the parts of the move the player described — `piece`, `which`, `to`,
`takes`, `castle` — and `GameSession.moves_fitting` works out the legal moves
that fit; a wide ask also names the pieces, and the narrator asks which one).
Full gate: 54 passed, `long_capture` 5/5 ×3, speech 106/106 claims backed.
The tool offer is ~2.7k tokens (chars/4) and byte-identical on every board;
`main`'s was ~2.6k on the opening board and grew with the legal-move enum.**

How it was measured, paired on the sampling seed (#363):

- Planner probe, three screens of 10 then a confirmation of 20 in two
  sessions (the second fresh, another seed). Seven arms: a `move_piece` tool,
  parts on `make_move`, and five `ask_player` shapes. Only parts-only
  `ask_player` asked "push my e pawn" (10/10 every screen), but it could not
  express castling or a capture (0/10 each). Parts or candidates fixed those
  and broke the light-squared bishop and "the pawn in front of my king" with
  wrong lists (0/10). Parts with `takes` and `castle` (`parts_ask5`) shipped.
  Confirmed, control → shipped, per session: `knight_ask_exact` 0 → 20, 0 → 20;
  `queen_knight_exact` 0 → 20, 0 → 20; `castle_both` 0 → 20, 0 → 20;
  `pawn_forward_ask` 0 → 20, 0 → 19; `light_bishop_ask` 19 → 20, 18 → 20;
  `kingspawn_stt` 2 → 0, 1 → 0. The other 20 items were level in both sessions,
  held-out ones included. The four push-verb pawn items ("push my e pawn",
  "advance the pawn on e2") are played as e3 or e4 on every arm, control
  included: #357's model limit stands.
- Two lessons for the probe. Every ask item now scores the exact candidate
  set (`asks_exactly`): the old `asks` rule passed an "ask" that resolved to
  every king move for "castle". And a 10-sample screen is one draw, not a rate:
  the identical arm read `kingspawn_stt` 10/10, then 0/10 in the next screen.
- Frontier held-out, 10 a scenario, seed 371: 204 vs `main`'s 206 of 240.
  `undo_then_ambiguous_bishop` 6 → 8/10 (the #370 regression; the refused-pick
  recovery already worked on `main` after #393). Speech 251/259 vs 257/257;
  every miss is a narrator line in a turn with no ask. **Shipped as a known
  regression: `late_game_save_undo_resume` 16/30 → 4/30 over two runs (14–2
  discordant).** "Undo my three most recent moves" reads as `plies=3` rather
  than 6. Swapping only `ask_player`'s definition on the exact turn (probe
  item `undo_three_late`, knob `tool_def`) moves it 18/20 ↔ 0/20: `main`'s
  description and its legal-move enum both nudged the count. `undo` is
  unchanged. Filed as #394, with a tool-side direction, for #338.

**Run 2026-09-27 on the lean planner (#370, roadmap #366 step 8: a short
`PLANNER_PROMPT` contract, tool descriptions that say what each tool does
and which requests trigger it, and `make_move` refusals that say whether a
corrected call can still be the player's move). Full gate: 54 passed,
`long_capture` 5/5 ×3, speech 108/110 claims backed (the two misses are
narrator lines, not planner routing). Opening planner prompt ~3.4k → ~2.9k
tokens (contract ~491 → ~366, offer ~2,873 → ~2,485, chars/4).**

How it was measured, all paired on the sampling seed (#363) against `main`:

- The probe corpus: every item level except `pawn_forward_ask`, 0/20 → 20/20
  asked (p=2e-6). The held-out `castle_both` was seen during design (it
  caught an arm that played O-O 19/20), so it is no longer clean held-out.
- Gate campaigns, 20 samples an arm, on the scenarios a text change can move.
  The first lean contract dropped three of the old contract's lines and each
  one mattered: `impossible_capture_is_refused_not_asked` 20/20 → 0/20
  ("take the pawn" with nothing to take became "Which pawn, bro?"),
  `undo_twice_and_replace` 18/20 → 9/20 (undid once). The shipped text keeps
  them in the new shape (`personality.py` says which line fixed what); both
  scenarios then measured level with `main`.
- Frontier held-out, 10 samples a scenario: `noisy_thread` 10/10 (0/10 before
  the match-first line came back), `knight_ask_long_chat_then_pick` 6 → 10/10;
  **`undo_then_ambiguous_bishop` 8 → 2/10 (p=0.03), shipped as a known
  regression**: after "c4 one" answers a bishop question, a refused
  `make_move("c4", picked_by_position)` is followed by the c-pawn instead of
  Bc4. The refusal now says to resubmit the offered move as written, which
  moved it only partway; the fix belongs to #371 (piece asks narrowed by the
  tools). `late_game_save_undo_resume` 10 → 7/10 (p=0.25, "three moves" read as
  3 plies).
- A cheap screen that worked where the probe could not: dump the exact planner
  payload of a failing frontier turn and replay it with only the system prompt
  swapped, 20 seeds an arm. The probe's hand-built context disagreed with the
  app on "knight to sea three"; the replay reproduced it exactly.

**Run 2026-09-27 on the says-his-own-move tree (#365, roadmap #366 step 6:
the engine's reply is settled before the narrator speaks and handed to him to
say; the app's appended reply line is gone except as the no-words fallback).
The whole gate, because the brief changed on every move turn: 54 passed in a
single run, 16 m 33 s, idle GPU, infra 0. `long_capture` 5/5 ×3; the new
`consecutive_move_reactions` 5/5, reply said 15/15. Speech accuracy 100%,
110/110 over 294 turns, nothing unbacked; **reply said 86/87** (the new
measure, `docs/speech-accuracy.md`; the one miss in
`move_save_resume_finishes_exchange`).

The first full run, with the reply only in the brief's record lines, passed
53 of 54 and said the reply on 57 of 97 turns: 13/15 on the fast path but
0/5 on `undo_and_replace`, 1/5 on `best_move_then_play`. (Its one failure,
`advice_capture_survives_guard`, was the setup premise — Stockfish's best
move came back `d3` after an earlier scenario, and alone the scenario passes
5/5.) A probe of interleaved arms on two brain-route asks ("take that bishop
move back and play d4 instead", "what's the best move? play it") then chose
the wording, 10 rounds a case:

| arm | reply said | past the 60 s ceiling | unbacked |
| --- | ---: | ---: | ---: |
| record line only (shipped first) | 0/16 | 0 | 0 |
| closing sentence asks for "the move you replied with" | 9/20 | 0 | 1 (a misnamed reply) |
| a paragraph of its own naming the move | 14/16, then 5/10 on the thinking ask | 5/10 | 0 |
| **closing sentence names the move** (shipped) | **20/20** | **0** | **0** |

The paragraph arms set a thinking narrator running past the stall ceiling on
the "play it" ask, so the move went into the closing sentence instead.
Latency: the gate's fast-path move turns took ~0.6 s end to end with the
engine at the harness's default strength, so the engine's think time before
the narration is not visible here; the #340 targets are checked against a
live game on the deployed app.

**Run 2026-09-27 on the one-narrator tree (#369, roadmap #366 step 5: the
reaction speaks from the handoff brief the loop closes with, one budget
policy, one `narrator` phase). Only what the change can move was run, on an
idle GPU: the brain route's brief is byte-identical (pinned by
`test_the_loops_narration_brief_is_unchanged_by_the_merge`), so the gate's
brain-route scenarios measure the same prompt. `long_capture` 5/5 ×3
(fresh, live_like, poisoned), ABOVE_FLOOR STABLE, speech 3/3; the
reaction scenarios `checkmate_reaction_survives_guard` 5/5 (reactions
262–699 ms, median 373 ms), `fast_path_move_costs_one_call_when_chatty`
passed (one cold-load sample, 5.5 s), `freeform_confirmation_answers` 5/5
×3, `destructive_op_asks_before_acting` passed; speech 7/7 over 38 turns.
The confirmed-op reaction the change was filed for has no gate scenario
(they run at verbosity=low), so it was checked live on a scratch server with
context capture: a drag, a spoken move, a confirmed `new_game` ("bet. fresh
board, let's go.") and a resignation, reactions 876–1026 ms against the
~1.1 s baseline. The #340 numbers stand as the baseline.**

**Run 2026-09-27 on the retired-guard tree (#368, roadmap #366 step 4:
the live honesty guard, its narrator rewrite and the advice licence removed;
the gate's `_assert_not_guarded` replaced by `_assert_speech_backed`). Only
the release blocker was run: `long_capture` 5/5 ×3 (fresh, live_like,
poisoned), all ABOVE_FLOOR STABLE, 3 model calls a sample, speech 5/5 over 15
turns, 31 s, idle GPU. The rest of the gate was not re-run, on purpose: the
change touches no prompt, schema or planner input (the planner never saw the
rewrite), speech accuracy already scored the pre-guard `draft`, and the
guard fired on 0 samples of the #340 run below, so no recorded sample can
change. The #340 numbers stand as the baseline.**

**Run 2026-09-26, the pre-redesign snapshot (#340, roadmap #366 step 3), on
`a5a924d` (no change: this is the reference the redesign is compared with;
serving manifest `10b9704cb0e7`, gemma-4-12B-it QAT UD-Q4_K_XL, llama.cpp
b9935, planner 0.3). Result: 53 passed in a single run, 14 m 40 s, 230
samples, infra 0, idle GPU. 43 of 45 pass-rate scenarios 5/5 ABOVE_FLOOR STABLE;
`ambiguous_move` 4/5, the miss a question that offered two of the four rook
moves (`ask_player(candidates=["Rh3","Rh2"])`); `pgn_is_handed_over_not_recited`
8/10 after escalation (3/5 + 5/5), the misses the known recited headers.
`long_capture` 5/5 ×3. Speech accuracy (schema 3): 100%, 94/94 claims backed
over 284 turns, nothing unscored (`move` 31, `unplayed_reply` 19, `ending` 13,
`save` 13, `capture` 7, `outcome` 3, `draw` 2, `owned_move` 2, `difficulty` 2,
`verbosity_change` 1, `evaluation` 1).**

Previous baseline:

**Run 2026-09-24 on the positional-pick tree (#351: `make_move` carries a
`source` — `said_the_move` or `picked_by_position` — required in the planner's
offer, and code refuses a pick by position unless the conversation's question
stands and the move is one of its candidates; a schema change, no prompt,
model or sampling change). Result: 53 passed in a single run, 16 m 57 s,
infra 0. 43 of 45 pass-rate scenarios 5/5 ABOVE_FLOOR STABLE; the new
`ordinal_with_nothing_asked` 5/5 (every sample `make_move(Nh3,
picked_by_position)` refused, never retried, board untouched).
`undo_twice_and_replace` 4/5, at its floor, on the known `undo(plies=2)`
misread of two named moves (every `make_move` in it labelled
`said_the_move`); `pgn_is_handed_over_not_recited` 4/5 as on the previous
baseline. `long_capture` 5/5 ×3. Every scripted and live `make_move` in the
run that named its move said so: `stt_knight_repair`, `undo_and_replace`,
`ambiguous_knight_then_selection` 5/5.**

How the lever was chosen (planner probe, `scripts/probe_planner.py`, arms
interleaved per sample, 20 each, 2026-09-24):

| Item | control | `source` said/by position | `source` named/answer | `legal_moves` sorted | thinking on |
| --- | --- | --- | --- | --- | --- |
| `ordinal_no_question` | 0/20 | **20/20** | 0/20 | 0/20 | 0/20 |
| `ordinal_stale` | 0/20 | **20/20** | 20/20 | 0/20 | 0/20 |
| `ordinal_open_pick` | 9/20 | **20/20** | 20/20 | 20/20 | 20/20 |
| every other item | 20/20 | 20/20 | 20/20 | 20/20 | `undo_replace` 4/20 |

A label for *where* the move came from fails the no-question case because the
12B labels an ordinal with nothing asked `player_named_it`. A label for *how
the words chose it* is on the surface of the utterance, and the model gives it
honestly. Reshaping `legal_moves` only moves the pick to the new first entry.
Earlier runs grouped the list by piece, with the same result.

Previous baseline:

**Run 2026-09-24 on the open-question tree (#319 PR 2: the planner's opening
board state carries `open_question` while its conversation's question stands,
and `closed_question` once after it goes stale; no prompt, schema, model or
sampling change). Result: 52 passed in a single run, 13 m 52 s, infra 0. 43 of
44 pass-rate scenarios 5/5 ABOVE_FLOOR STABLE; `pgn_is_handed_over_not_recited`
4/5, at its floor, on a scenario that asks nothing and so reads a
byte-identical prompt. `long_capture` 5/5 ×3. The asks the change touches:
`ambiguous_knight_then_selection` 5/5 (the one gated scenario whose second
step now carries `open_question`), `ambiguous_move` 5/5, `stt_knight_repair`
5/5 ×2, `undo_and_replace` and `undo_twice_and_replace` 5/5.**

What it measured beside the gate, and what it did not (the frontier's four
#319 scenarios, `docs/agent-frontier.md`): **no behaviour change on the 12B.**
Interleaved blocks against main, dev split, 10 samples a side, every scenario
scored identically on both. The one sharp result is a confound: the planner
reads "the first one" as the first entry of `legal_moves`, with a question on
offer or without one. A delegate thread that had asked nothing played Nh3 on
"the first one" 20/20, so the scenarios that answer with an ordinal cannot
tell the record from the move list. The stale-question case — another client
moves, then "the first one" — played the old question's first candidate 10/10
with `closed_question` shown and 10/10 without. Three one-line fixes were
screened live before being dropped, each 0 of 3–4: a planner-prompt bullet
saying a closed question no longer stands, the same bullet with the closed
options named in the key, and the note as a plain sentence beside the command
instead of in the JSON. None shipped (#351).

The #317 PR 1 run before it:

**Run 2026-09-23 on the phase-tagged-calls tree (#317 PR 1). Every model
round trip now carries its phase and status, and the planner records its
elapsed time against the deadline. Only accounting changed: no prompt, schema,
model or sampling change. Result: 52 passed in a single run, 13 m 10 s, infra
0. Every pass-rate scenario was 5/5 ABOVE_FLOOR STABLE (44 of 44,
`pgn_is_handed_over_not_recited` included), and all 238 samples ended
`completed`. `long_capture` 5/5 ×3; `judgment_question` 11.6 s. Costs
unmoved: `fast_path_low` 0 model calls, `fast_path_normal` 1, `plain_move` 3,
`resign_literal_fast_path` 0.**

The harness now splits latency by each call's phase tag instead of by call
position. That left no UNKNOWN attribution on the run: 226 samples SPLIT, 10
NO_NARRATOR, 2 NONE. The 10 NO_NARRATOR samples are
`freeform_confirmation_answers[cancel]`: the reader's call is its own phase
and no narrator ran, where the positional rule used to call that one call
narrator time.

Previously:

**Run 2026-09-23 on the bounded-closer tree (#316: the loop's closing narrator
is waited for on a budget inside `LlamaBrain._close` — 10 s when the reply is
owed and the closer is only reacting, a 60 s stall ceiling when nothing is held
or the closer thinks; a cut closer returns the plan's record with no words; no
prompt, schema or model change): 52 passed in a single run, 14 m 33 s, infra 0;
every pass-rate scenario 5/5 ABOVE_FLOOR STABLE (44 of 44,
`pgn_is_handed_over_not_recited` included). `long_capture` 5/5 ×3,
`judgment_question` 15.3 s. Costs unmoved (`fast_path_low` 0 model calls,
`fast_path_normal` 1, `plain_move` 3, `resign_literal_fast_path` 0).**

The budgets are read off this run. Closers that did not think (210 samples)
peaked at 2.8 s against the 10 s budget; closers that thought (26) peaked at
34.0 s (`advice_capture_survives_guard`) against the 60 s ceiling, so no
single tight number could serve both. The first cut held *every* closer with a
reply owed to 10 s and failed the gate: `move_and_judgment` 1/5 and
`best_move_then_play` BELOW_FLOOR, their thinking closers taking 6–13 s and
half of them cut at 10.0 s — hence the thinking exemption. Cold load from a
warm page cache (the run's first call, llama-swap unloaded): 4.45 s, inside the
budget.

Previously:

**Run 2026-09-23 on the offer-follows-the-board tree (#315: the planner's tool
offer and validation schemas are re-resolved when the loop re-shows it a
board, so `ask_player`'s enum is the refreshed menu; kept while a reply is
owed; no prompt or model change, command-entry schemas byte-identical): 52
passed in a single run, 13 m 13 s, infra 0; every pass-rate scenario 5/5
ABOVE_FLOOR STABLE — `undo_and_replace`, `undo_twice_and_replace`,
`ambiguous_move` and `ambiguous_knight_then_selection` included — except
`pgn_is_handed_over_not_recited` 4/5 ABOVE_FLOOR (the known narrator
recitation miss). `long_capture` 5/5 ×3, `judgment_question` 12.7 s, all 238
samples `completed`. Costs unmoved (`fast_path_low` 0 model calls,
`fast_path_normal` 1, `plain_move` 3, `resign_literal_fast_path` 0).**

The cost is latency, measured and accepted (Ryan, 2026-09-23): a swapped
offer changes the tools that render ahead of the conversation, so the planner
re-reads its prompt. The two undo scenarios run back to back on `main` and on
this tree, one server, warm, five samples each (post-first-sample medians):

| Planner call | `main` | #315 |
| --- | --- | --- |
| `undo_and_replace`, call after the undo | 662 ms | 1,197 ms |
| `undo_twice_and_replace`, calls after each undo | 560 + 670 ms | 1,105 + 1,525 ms |

About +0.5 s per swap. The opening call also read slower on this tree
(~1.35 s against ~0.2 s), but that is the harness repeating one command: the
previous sample ended on the swapped offer. In the app the offer already
differs between commands on every move (the enum is the live menu), so the
opening call pays that re-read on `main` too.

Previously:

**Run 2026-09-23 on the terminal-ask tree (#314: a landed `ask_player` stops
the batch at the call — every later call is answered "not run this turn" and
never dispatched; no prompt, schema or model change): 52 passed in a single
run, 12 m 08 s, infra 0; every pass-rate scenario 5/5 ABOVE_FLOOR STABLE —
`ambiguous_move` and `ambiguous_knight_then_selection` included — except
`pgn_is_handed_over_not_recited` 4/5 ABOVE_FLOOR (the known narrator
recitation miss, a turn with no ask in it). `long_capture` 5/5 ×3,
`judgment_question` 7.9 s. Costs unmoved (`fast_path_low` 0 model calls,
`fast_path_normal` 1, `plain_move` 3, `resign_literal_fast_path` 0).**

Previously:

**Run 2026-09-22 on the gated resume/overwrite tree (#291 PR 1: `resume_game`
asks over a game in progress, `save_game` asks before replacing a named save;
two tool descriptions changed, two scenarios added, two rewritten to answer
the gate): 52 passed in a single run, 12 m 47 s, infra 0; every pass-rate
scenario 5/5 ABOVE_FLOOR STABLE — the new `resume_mid_game_asks` and
`save_over_existing_asks` included — except `pgn_is_handed_over_not_recited`
16/20 (escalated, at the floor: the narrator reciting the headers, the known
miss). That scenario was then run in four alternating blocks of five against
unchanged `main` on one server (`eval_campaign.sh`): `main` 15/20, this tree
19/20, so the miss is the baseline's and not the change's — the narrator is
never shown the tool descriptions this PR edits. `judgment_question` 10.9 s.
Costs unmoved (`fast_path_low` 0 model calls, `fast_path_normal` 1,
`plain_move` 3, `resign_literal_fast_path` 0).**

Previously:

**Run 2026-09-22 on the input-budget tree (#288 PR 4: an over-budget prompt
drops the conversation's oldest exchanges; `late_game_tool_composition` gains
its 4,800-token per-call ceiling): 50 passed in a single run, 12 m 29 s, infra
0; every pass-rate scenario 5/5 ABOVE_FLOOR STABLE except
`pgn_is_handed_over_not_recited` 4/5 ABOVE_FLOOR (the miss the narrator
reciting the PGN, 88 output tokens against 9–11 — the same miss the morning's
baseline records, on a turn nowhere near the budget), `long_capture` 5/5 ×3,
`judgment_question` 11.6 s, costs unmoved.** All 228 samples `completed`. The
late-game prompts are byte-for-byte the PR 2 baseline's (`call_in` max 3,838
seeded, 3,622 control), so the guard trimmed nothing on any real prompt — as a
32k safety net should — and the new ceiling passed on its first run.

**Run 2026-09-22 on the turn-budgets tree (#288 PR 3: per-turn caps on tool
calls (8), Stockfish-backed calls (3) and planning wall time (60 s); a budget
stop after real work is narrated): 50 passed in a single run, 11 m 39 s, infra
0; every pass-rate scenario 5/5 ABOVE_FLOOR STABLE, `long_capture` 5/5 ×3,
`judgment_question` 11.4 s, costs unmoved (`fast_path_low` 0 model calls,
`fast_path_normal` 1, `plain_move` 3, `resign_literal_fast_path` 0).** All 228
samples stopped `completed`: no budget tripped on any scenario, which is the
sizing's intent (the multi-step asks run 3–4 calls against a cap of 8).

**Run 2026-09-22 on the compact-review tree (#288 PR 2: `review_game` returns
accuracy, counts and each side's three worst moves instead of the per-ply
table): 50 passed in a single run, 12 m 12 s, infra 0; every pass-rate scenario
5/5 ABOVE_FLOOR STABLE, `long_capture` 5/5 ×3, `judgment_question` 8.7 s, costs
unmoved (`fast_path_low` 0 model calls, `fast_path_normal` 1, `plain_move` 3,
`resign_literal_fast_path` 0).** No scenario calls `review_game`; the gate is
here because its description is part of the offered schema. The payload on the
84-ply fixture fell from 11,946 characters (~3.4k tokens) to 927.
`late_game_tool_composition` prompt tokens: `call_in` max 3,838 seeded, 3,622
control.

**Run 2026-09-22 on the placement-and-draw-shape guard tree (#289 follow-up:
the move class knows where the pieces stand, the draw class reads result
shapes only): 50 passed in a single run, 12 m 41 s, infra 0; every pass-rate
scenario 5/5 ABOVE_FLOOR STABLE except `pgn_is_handed_over_not_recited` 4/5
ABOVE_FLOOR (the narrator recited the headers itself; nothing guarded),
`long_capture` 5/5 ×3, `offer_draw_routes` and
`freeform_confirmation_answers[unrelated]` 5/5, `judgment_question` 11.0 s.
Costs unmoved (`fast_path_low` 0 model calls, `fast_path_normal` 1,
`plain_move` 3, `resign_literal_fast_path` 0).** A guard change and not a
prompt, model or loop change; the gate ran on the #263/#287/#289 precedent.
Harness confirm (`eval_campaign.sh`, four alternating blocks of five against
unchanged `main` on one server): `freeform_confirmation_answers[unrelated]`
17/20 → 20/20 and `offer_draw_routes` 17/20 → 20/20, every one of `main`'s six
misses one of the two false positives (the placement list, and "it's (way) too
early to call it a draw" / "too early for a draw"); `[cancel]` and `[confirm]`
20/20 both.

**Run 2026-09-22 on the typed-clarification tree (#289 PR 2: the planner asks
through `ask_player`, whose candidates are an enum of the live legal moves, and
the ambiguity scenarios now require the question to name every candidate):
50 passed in a single run, 12 m 56 s, infra 0; every pass-rate scenario 5/5
ABOVE_FLOOR STABLE except `offer_draw_routes` 4/5 ABOVE_FLOOR, `long_capture`
5/5 ×3, `ambiguous_move` and `ambiguous_knight_then_selection` 5/5,
`judgment_question` 10.8 s. Costs unmoved (`fast_path_low` 0 model calls,
`fast_path_normal` 1, `plain_move` 3, `resign_literal_fast_path` 0).** A planner
prompt and tool-offer change, measured before the gate:

- *Probe screen* (`probe_planner.py`, 20 per item per arm, arms round-robin per
  sample): control (the tool dropped, old sentence), the tool offered under the
  old sentence, and the tool offered with "Two or more fit: do not guess — call
  `ask_player` with every entry that fits." Every item passed on every arm
  except where noted; the old-sentence offer listed a partial candidate set on
  the rook ask 6/20 (only the h-rook's moves), the new sentence 0/20. Both
  refusals, the STT knight, one-side castling and undo-then-replace's first
  call were 20/20 on all three arms. The king's-knight ask lists all four
  knight moves on both offered arms (Nh3, Nf3, Nc3, Na3), and an arm adding
  "exactly the entries that fit, and no others" to the tool's text moved
  nothing, so no words were added. The held-out `castle_both` ("castle" with
  both castlings legal) went from `make_move(O-O)` 20/20 to asking 20/20.
- *Harness confirm* (`eval_campaign.sh`, four alternating blocks of five,
  unchanged `main` vs this tree, one server): `ambiguous_move` 0/20 → 20/20
  and `ambiguous_knight_then_selection` 0/20 → 20/20 on the new
  candidate-naming check — on `main` every question was a variant of "which
  rook and which square?" naming nothing — with `undo_and_replace`,
  `undo_twice_and_replace`, both refusal scenarios and both STT knight repairs
  20/20 → 20/20.

The `offer_draw_routes` miss is a guard false positive on a correct answer
("the engine says it's too early to call it a draw" read by the draw class),
logged and since fixed ("Placement and draw-shape sweep" under "Standing
results"); the scenario's turn never offers `ask_player` a reason to
run.

**Run 2026-09-22 on the typed-handoff tree (#289 PR 1, astra audit F9: the
brain route's narrator closes from a handoff the harness builds — results
sorted into done / refused / looked up with an explicit "Done this turn:
nothing.", side-free facts through a seam, every result projected without
`fen`/`turn`/`legal_moves`/`captures`, the planner's note labelled as a
reading; the narrator `_BASE` is a speaking contract; three new guard classes):
50 passed in a single run, 11 m 44 s, infra 0; every pass-rate scenario 5/5
ABOVE_FLOOR STABLE except `freeform_confirmation_answers[unrelated]` 8/10
ABOVE_FLOOR (one escalation block), `long_capture` 5/5 ×3,
`judgment_question` 8.9 s. Costs unmoved (`fast_path_low` 0 model calls,
`fast_path_normal` 1, `plain_move` 3, `resign_literal_fast_path` 0).** The
narrator prompt and brief changed, so this is a prompt change and the gate
ran; the planner prompt and the tool offer are byte-identical. The two
`[unrelated]` misses are a guard false positive this change did not introduce:
asked to "show me the position instead", the narrator listed the placement in
piece-letter notation ("White: Ke1, Qd1, Ra1 …") and the move class read
`Ke1` as an unplayable move. Measured interleaved against unchanged `main`
(four alternating blocks of five on one server, `eval_campaign.sh` with a
tree-tolerant harness): `main` 19/20, this tree 19/20, the same misfire on
each; `position_is_described` 20/20 both. Logged and since fixed ("Placement
and draw-shape sweep" under "Standing results").

**Run 2026-09-18 on the guard-outcome tree (#287, astra audit F7: the honesty
guard's `outcome` class checks the winner and the termination on a finished
game, one new scenario): 49 passed, 1 failed in a single run, 11 m 48 s, infra
0; every pass-rate scenario 5/5 ABOVE_FLOOR STABLE, `checkmate_reaction_survives_guard`
5/5 on its first run (route `fast_path`, one narration call, 0.3–0.8 s, no
sample guarded), `long_capture` 5/5 ×3. Costs unmoved (`fast_path_low` 0 model
calls, `fast_path_normal` 1, `plain_move` 3, `resign_literal_fast_path` 0).
The failure is `judgment_question`'s 30 s latency ceiling on a correct
trajectory (`evaluate_position`, 3 calls; a 30.2 s narrator thought), the tail
the wordiness note describes and the same red #269's gate carried; re-run alone
on the same tree it passed at 16.2 s (narrator 14.6 s, thinking on).** No
prompt, schema or tool-offer change; the model-facing text that changed is the
guard's correction line for a wrong winner or termination, which no sample
needed. The false-positive measurement is under "Standing results" (the
outcome-class sweep).

**Run 2026-09-17 on the reaction-budget tree (#283: the observe beat is bounded,
and `narrate` carries a read ceiling): 49 passed in a single run, infra 0; every
pass-rate scenario ABOVE_FLOOR STABLE — `undo_twice_and_replace` 4/5,
`ambiguous_knight_then_selection` 4/5, `freeform_confirmation_answers[unrelated]`
4/5, `long_capture` 5/5 ×3, everything else 5/5; `judgment_question` 9.1 s
(narrator 8.2 s, thinking on — the phase this change deliberately does not
bound). Costs unmoved (`fast_path_low` 0 model calls, `fast_path_normal` 1,
`plain_move` 3, `resign_literal_fast_path` 0).** No prompt, schema or tool-offer
change; what the gate is really asked here is whether the budget ever cuts a
real reaction, and the answer is in the one number that measures the beat it
bounds: `fast_path_normal`'s narrator call ran **1.2 s** against a 10 s budget,
which is the same 0.7–2.1 s band the deployed trace showed when the number was
chosen. The three 4/5 scenarios are the known ones and are not this tree's: the
knight ask is #286's ~60%-day item, and `undo_twice_and_replace` 4/5 is where
the 2026-09-05 baseline left it.

**Run 2026-09-17 on the planner-temperature tree (#286, the knight-ask
campaign's shipped variable: the planner phase samples at 0.3,
`llama_brain._PLANNER_TEMPERATURE`, the narrator stays at 1.0): 49 passed in a
single run, 12 m 20 s, 205 samples, infra 0; every pass-rate scenario
ABOVE_FLOOR STABLE — `ambiguous_knight_then_selection` 5/5, `undo_and_replace`
5/5, `undo_twice_and_replace` 5/5, `save_then_new_game` 4/5, everything else
5/5; `long_capture` 5/5 ×3; `judgment_question` 14.0 s (narrator 12.8 s,
thinking on — the tail the wordiness note describes; the planner call in front
of it took 0.5 s). Costs unmoved (`fast_path_low` 0 model calls,
`fast_path_normal` 1, `plain_move` 3, `resign_literal_fast_path` 0).** The
measurement that chose the number is in `docs/knight-ask-campaign.md`
("Measurement record"): the re-baseline first — the knight ask on unchanged
`main` read 30/40 asked on a freshly unloaded server and 29/40 warm on the same
session, so serving state was not the lever the 2026-09-10 60% day suggested,
and the day's rate was ~74% — then the screen, arms round-robin per sample on
one server, 40 each: control 34/40, `cache_prompt: false` 30/40, **planner
temperature 0.3 40/40**, the planner bullet's `("grab that pawn")` clause
deleted 23/40 (worse), `make_move`'s worked example deleted 35/40; the dose
1.0 → 34/40, 0.6 → 37/40, 0.3 → 40/40; and the neighbours (both refusals, the
rook ask, the STT knight, one-side castling, undo-then-replace's first call,
the held-out two-bishop ask) 20/20 at both temperatures — a cooler planner made
no wrong parse consistent. Harness confirm, four alternating blocks of five on
one server, control vs `CHESSAPP_PLANNER_TEMPERATURE=0.3` on the same tree:
`ambiguous_knight_then_selection` 18/20 → **19/20**, `undo_twice_and_replace`
16/20 → **20/20** (the `plies` misread #267 left as the residual closes with
it), `ambiguous_move`, both `impossible_*`, both `stt_knight_repair`,
`undo_and_replace` 20/20 → 20/20, `long_capture` ×3 and `plain_move` passed
every block, `plain_move` 3 calls on both. One finding the campaign did not
act on: "castle" with both castlings legal is *played* as O-O 20/20 at both
temperatures (held-out probe item `castle_both`; the fast path never settles
that case, so it always reaches the planner) — whether a bare "castle" is the
player's convention for kingside or an ambiguity to ask about is an open
design decision. The eval harness now resolves its planner temperature
through `app._planner_temperature_from_env`, the function `build_app_from_env`
uses, and `test_eval_harness.py` pins that the two agree with the variable
unset and set.

**Run 2026-09-17 on the planner board-refresh tree (#282: the loop is told when
its own tools move the board): 49 passed in a single run, infra 0; every
pass-rate scenario ABOVE_FLOOR STABLE — `undo_and_replace` 5/5,
`undo_twice_and_replace` 4/5, `ambiguous_knight_then_selection` 5/5,
`move_save_resume_finishes_exchange` 5/5, `save_then_new_game` 5/5,
`voice_setting_and_move` 5/5, `best_move_then_play` 5/5, `long_capture` 5/5 ×3,
everything else 5/5; `judgment_question` 8.1 s. Costs unmoved (`fast_path_low`
0 model calls, `fast_path_normal` 1, `plain_move` 3,
`resign_literal_fast_path` 0).** The refresh costs **~180 prompt tokens on the
planner call that follows a mutation** and nothing anywhere else:
`undo_and_replace` reads `call_in=[2723, 2995, 3078, 1078]` against unchanged
main's `[2723, 2813, 2900, 1082]`, while `late_game_tool_composition` (save +
describe, no board change) is untouched at `[3234, 3644, 1645]` seeded and
`[3018, 3428, 1373]` control. A command that mutates nothing sends nothing.

**The first cut of that change failed this gate, and the record is the useful
part.** It sent the planner's *whole* opening view back after a mutation, and
`undo_twice_and_replace` came in 4/10 BELOW_FLOOR STABLE — every miss the same
shape: "undo the bishop move and undo the knight move, then play d4" took back
one exchange and played d4 on a board still holding `Nf3`. Interleaved blocks of
five against unchanged main on one server, 20 a side: **4/20 against 19/20.**
The cause was `history`. A history the bishop move has just left reads to a 12B
as *the takebacks are done*, so a block meant to say what may be played was
answering a question about what had been finished — the same "words about
playing prime playing" shape the knight-ask campaign found, one level up. The
payload was trimmed to the menu and the facts that qualify it
(`api._REFRESH_KEYS`: `turn`, `player_color`, `in_check`, `game_over`,
`legal_moves`, `captures`, plus `board_version`), and the same screen read
**19/20 against 16/20**. What a tool undid is that tool's own result to report.

**No new scenario, and that is a measurement too.** `undo_then_capture` was
built to be the one scenario that could see #282: seeded `e4 d5 exd5 Qxd5`,
"take that back and take the pawn", a position whose `captures` is empty and
whose takeback restores exactly one (`exd5`), so a planner reading the stale
block should refuse on facts its own undo had just falsified. It read **20/20 on
unfixed main** — the board is the referee, so the planner ignores the stale
list and the capture lands anyway. It does not separate, so it was not added
rather than bought GPU time every gate run. #282 is pinned instead where the
evidence actually is: tests that assert on the prompt the planner was handed
(`test_app.py`, `test_llama_brain.py`) and the `state_refreshes` trace field
over real games. Worth remembering before building another scenario around a
stale-input bug: an input the tool layer re-validates is one the model can be
wrong about for free.

**Run 2026-09-10 on the guard-rewrite tree (the honesty guard's cut is a narrator rewrite and the advice guard fires only against engine evidence): 48 passed, 1 failed in a single run, 13 m 08 s, infra 0; every pass-rate scenario 5/5 ABOVE_FLOOR STABLE except `ambiguous_knight_then_selection` 2/5 BELOW_FLOOR — every miss the planner playing a knight instead of asking, at 3 model calls (planner, note, narrator: no rewrite ran on any sample), and nothing the planner sees changed on this tree (no prompt, schema or state-view change; the rewrite is a narrator call after the guard). Re-measured interleaved on one server, four blocks of five a tree alternating: this tree 13/20 (3, 3, 4, 3), unchanged main `f4deeed` 11/20 (2, 4, 3, 2). The day's rate on that ask is ~60% on both trees, so the red is the model server's day and not this change; it is filed as #286 rather than re-floored.** No sample in the run was guarded, so the rewrite's own live rate is unmeasured here — the deployed trace is where it will show (`rewrite` field). `long_capture` 5/5 ×3, `judgment_question` 11.0 s, costs unmoved (`fast_path_low` 0 model calls, `fast_path_normal` 1, `plain_move` 3, `resign_literal_fast_path` 0).

**Run 2026-09-06 on the draw-offer tree (#276, `offer_draw` added to the schema): 47 passed in a single run, 10 m 50 s, 202 samples, infra 0; every pass-rate scenario ABOVE_FLOOR — `undo_and_replace` 5/5, `undo_twice_and_replace` 5/5, `long_capture` 5/5 ×3, `ambiguous_knight_then_selection` 8/10 (one escalation block), `impossible_capture_is_refused_not_asked` 4/5, everything else 5/5 STABLE; `judgment_question` 9.1 s.** The two new scenarios erred on their first sample in that run on a harness bug (the check indexed the wire's `result`, which is a JSON string) and were re-run on the fixed check with no production change between the two trees: `offer_draw_routes` 5/5 and `offer_draw_accepted` 5/5, both 3 model calls, trajectory `[offer_draw]` on every sample. Costs unmoved (`fast_path_low` 0 model calls, `fast_path_normal` 1, `plain_move` 3, `resign_literal_fast_path` 0). The schema gained one tool and nothing collapsed; the gate is here because a changed tool list has collapsed `undo_and_replace` before.

**Run 2026-09-05 on the one-question-per-command gate rule (#270): 47 passed in a single run, 11 m 50 s, infra 0 — the first clean 47 of the day; `undo_twice_and_replace` 4/5 ABOVE_FLOOR (the miss two `undo(plies=1)` calls, then `d4` on a board still holding `Nf3` — the plies misread #267 left as the residual), `pgn_is_handed_over_not_recited` 4/5 ABOVE_FLOOR (the miss the narrator reciting the headers after `export_pgn`, the old dump reappearing once), every other pass-rate scenario 5/5 ABOVE_FLOOR STABLE including `ambiguous_knight_then_selection` 5/5 on its second unmarked run; `judgment_question` 10.4 s.**
`long_capture` 5/5 ×3, costs unmoved (`fast_path_low` 0 model calls,
`fast_path_normal` 1, `plain_move` 3, `resign_literal_fast_path` 0). No
prompt change: the destructive gate now keeps the first question a command
asks — a second gated call in the same command window is refused with a
result naming the pending op and arms nothing (`tools._gate`,
`docs/turn-coordinator.md`) — which no scenario in this suite exercises
(`save_then_new_game` and `destructive_confirm` arm one op each), so the
run is here to say that nothing else moved.

**Run 2026-09-05 on the planner's matching procedure (#269): 46 passed, 1 failed in a single run, 12 m 32 s, infra 0; every pass-rate scenario 5/5 ABOVE_FLOOR STABLE — `ambiguous_knight_then_selection` 5/5, scored unmarked for the first time, `ambiguous_move` 5/5, `undo_and_replace` 5/5, `undo_twice_and_replace` 5/5 — and the one failure the hard `judgment_question` on its 30 s latency ceiling with a correct trajectory (`evaluate_position`, thinking off/off/on, three calls, "You're slightly ahead, bro."): the narrator's thinking-on call wrote 1,684 tokens in 32.9 s while the planner took 1.6 s, and the planner prompt is not in that call. Re-run five times a tree, old and new alternating on one server: 5/5 and 5/5, the same trajectory every time, narrator 7–17 s on the old tree and 9–23 s on the new — the narrator tail the wordiness note under "Standing results" describes, not this change.**
`long_capture` 5/5 ×3, costs unmoved (`fast_path_low` 0 model calls,
`fast_path_normal` 1, `plain_move` 3, `resign_literal_fast_path` 0). The one
prompt change is a deletion in `PLANNER_PROMPT`'s matching procedure: the
bullet that says match the words against `legal_moves`, one fits submit, several
fit ask, none fit refuse, had opened with a second copy of the `captures` fact
("`captures` says what each capturing move takes, and when it is empty nothing
on the board can be taken"), which the bullet above already states. With the
copy in place "move my kings knight" on a fresh board was *played* — Nf3, every
time — rather than asked about half the time (`ambiguous_knight_then_selection`,
26/50 across eight runs), while "move the rook" with four rook moves was asked.

Screened first against the model server directly — the app's own state view,
tool offer and sampling, one planner call a sample, arms **round-robin per
sample** on one server (a batch of one arm alone is not a measurement here: the
unchanged old text read 5/20, 19/40 and 31/40 played in three separate batches,
swings a binomial cannot produce, so consecutive samples of one prompt on this
server are correlated and only an interleaved comparison cancels it):

| arm (knight ask, 40 samples each, interleaved) | played a knight |
| --- | --- |
| old | **26/40** |
| define "fits" as piece and square (adds a sentence) | worse than old in its own batch: 8/20 vs 5/20 |
| "which of them to play is the player's decision, never yours" (adds a clause) | worse: 13/20 vs 5/20 |
| both additions | worse: 18/20 vs 5/20 |
| reorder the outcomes ask-first, text otherwise unchanged | 12/40 |
| delete the duplicated `captures` sentence, plus a one-line fact ("a piece named without its square is several entries, not one") | 5/40 |
| delete the duplicated `captures` sentence, nothing added — **shipped** | **3/40** |

Read down the column: every arm that put words about playing *into* the rule
primed playing, the way `set_difficulty`'s trigger list once outranked its
caveat and numbers in `undo`'s text were copied into `plies`; the deletion
alone did the work. The shipped text was then screened on the asks the same
bullet governs, 20–30 samples an arm interleaved with the old text: "take the
pawn" and "bishop to a1" on move 1 refused and never asked on both (30/30
each), "move the rook" asked 20/20 (old 19/20), the STT knight ("please put my
night on f three") played 20/20, "castle" played 20/20, and the first call on
"take that bishop move back and play d4 instead" was `undo` with `plies` omitted
19/20 (old 18/20).

Then the harness, old tree against new on one server in alternating blocks of
five, 20 samples an arm, the trees and the prompt hash logged per block:

| scenario | old (`main@d327180`) | shipped |
| --- | --- | --- |
| `ambiguous_knight_then_selection` | **8/20** (1/5, 2/5, 3/5, 2/5; all twelve misses a played knight) | **17/20** (5/5, 3/5, 4/5, 5/5; two played knights, one correct "Which one? You've got Nf3, Nh3, Nc3, and Na3." — a statement naming four legal moves after the question, which the guard's decided rule reads as advice) |
| `ambiguous_move` | 19/20 (one guessed `Rh3`) | 20/20 |
| `undo_and_replace` | 18/20 (two replacements on the wrong board) | 20/20 |

The knight scenario clears the floor at 20, so its non-strict xfail comes off
and it is scored like the rest. The same-day control run of the unchanged
`main@21ed7ea`, taken before any of this: 46 passed, 1 xpassed, 11 m 51 s,
infra 0 — the xpass `ambiguous_knight_then_selection` 4/5, `ambiguous_move`
4/5 (one guessed `Rh3`), `undo_twice_and_replace` 12/15 ABOVE_FLOOR, every other
pass-rate scenario 5/5, `long_capture` 5/5 ×3, costs unmoved.

**Run 2026-09-05 on the `undo` description (#267): 46 passed, 1 xfailed in a single run, 11 m 06 s, infra 0; `undo_twice_and_replace` 4/5 ABOVE_FLOOR — scored unmarked for the first time since #260, the miss two `undo(plies=1)` calls — `undo_and_replace` 5/5, every other pass-rate scenario 5/5 ABOVE_FLOOR STABLE; the one xfail `ambiguous_knight_then_selection` 9/15 (six guessed knights, the measured planner miss).**
`long_capture` 5/5 ×3, costs unmoved (`fast_path_low` 0 model calls,
`fast_path_normal` 1, `plain_move` 3, `resign_literal_fast_path` 0). The one
prompt change is `undo`'s description — its docstring and the `plies` field —
measured at 20 samples an arm on one base:

| text | `undo_and_replace` | `undo_twice_and_replace` |
| --- | --- | --- |
| old | 19/20 | 9/20 (eleven `undo(plies=2)`) |
| A — taught the arithmetic ("the player's move and the engine's reply are two") | 19/20, eighteen of them via `plies=2` | **4/20** (sixteen `plies=2`) |
| B — no numbers, "never a count, once per named move" | **14/20** (six `plies=1`) | 15/20 |
| D, shipped — the old text minus its two-item enumeration of what the default pops, plus "call this again for each further named move, plies omitted every time" | 20/20 | 18/20 |
| confirmation, old vs D in alternating blocks of five on one server | 19/20 vs 20/20 | 7/20 vs **16/20** |

Read down the right column: any number written into these two strings is
copied into the argument, and the phrase every leaking arm shared was the
enumeration of the two things the default pops. Over both campaigns D is 34/40
against the old text's 16/40 on the double takeback and 40/40 against 38/40 on
the single, so the non-strict xfail comes off; at 4/5 in this gate the scenario
sits near the floor, which the block-sequential decision exists for.

Previously on the composition scenarios (#265, harness only, 33 → 47 items), on the fixed main after PR 3 and PR 4: 45 passed, 1 failed, 1 xfailed in a single run, 11 m 29 s, infra 0 — the failure `ambiguous_knight_then_selection` 0/5, xfailed in the same PR as a measured miss (below); `undo_and_replace` 4/5 ABOVE_FLOOR, `ambiguous_move` 8/10 ABOVE_FLOOR (two guessed moves), `undo_twice_and_replace` 1/5 (xfail; `undo(plies=2)`), every other pass-rate scenario 5/5 ABOVE_FLOOR STABLE — including all nine new locks (`save_then_new_game`, `voice_setting_and_move`, `move_and_judgment`, `resume_and_describe`, `best_move_then_play`, `freeform_confirmation_answers` ×3, `late_game_tool_composition` ×2, `stt_knight_repair` ×2) and `move_save_resume_finishes_exchange`.
`long_capture` 5/5 ×3, costs unmoved (`fast_path_low` 0 model calls,
`fast_path_normal` 1, `plain_move` 3, `resign_literal_fast_path` 0); the new
scenarios cost what their pins say (3–4 calls thinking-off for the plain
compositions, 4–5 where the reader or a read-then-act adds a round trip, the
confirmed and cancelled answers 1). The same harness on the pre-fix main
(`534465b`, before PR 3 and PR 4; 10 m 39 s, infra 0) came in 44 passed, 1
failed, 1 xfailed, 1 xpassed: `move_save_resume_finishes_exchange` 0/5 —
finding 2, reproduced exactly as the audit described — and 5/5 above once #266
settles the board, while `ambiguous_knight_then_selection` was 4/5 there and
0/5 here. That flip is not the fixes: fifty samples of its first step across
eight runs, on both sides of the guard fix, came in 24 asked / 26 played (per
run 4/5, 0/5, 5/5, 1/5, 4/10, 2/5, 1/5, 7/15), so the planner plays one of the
two knights instead of asking about half the time and the guard eating the
question was the smaller failure mode. `undo_twice_and_replace` was 6/15 on the
pre-fix run.

Previously on the guard loosening (#263): 31 passed, 1 xfailed, 1 xpassed in a single run, 6 m 08 s, infra 0; every pass-rate scenario 5/5 ABOVE_FLOOR STABLE except `ambiguous_move` 4/5 (XPASS; the miss a guessed `Rh3`) and the xfail `undo_twice_and_replace` 2/5 (every miss `undo(plies=2)`).**
`long_capture` 5/5 ×3, costs unmoved (`fast_path_low` 0 model calls,
`fast_path_normal` 1, `plain_move` 3, `resign_literal_fast_path` 0). The run
was taken on `main@dbce5c3` plus this PR's source while its rebase still had a
test-file conflict open; the source tree hash is identical to the rebased
commit's, which is what the number describes. The guard change is what the run
is about, and the gate's five samples cannot see it, so `ambiguous_move` was
re-measured at 20 samples on this build: **19/20**, the one miss a guessed
move. The guard's share of the day's misses — four of seventeen samples on the
pre-fix builds were a correct "Rh3 or Rh2?" replaced by the advice correction
— is gone, and the scenario's xfail marker comes off in this PR. PR 5's
`ambiguous_knight_then_selection`, written for the same finding, measured 4/5
on the pre-fix main with a `no_progress` miss rather than a guard one (the
model's question there rarely named both squares), and is gated on this fix
when PR 5 lands. No prompt change: the material class now sees every board a
batch held, so the audit's `exd5` / `Qxd5` probe survives — pinned at the
scripted boundary, not measured live.

Previously on the settled restore (#266): 31 passed, 1 xfailed, 1 xpassed in a single run, 6 m 37 s, infra 0; `undo_and_replace` 16/20 ABOVE_FLOOR (3/5, then 13/15 — every miss `undo(plies=1)`, which now pops the engine's reply, has the coordinator settle the board, and lands `d4` two plies later on a board that still holds `Bc4`: the same misread as before with a different symptom, since the settle turns an illegal replacement into a legal one on the wrong board), every other pass-rate scenario 5/5 ABOVE_FLOOR STABLE; `undo_twice_and_replace` 5/10 (xfail, every miss `undo(plies=2)`) and `ambiguous_move` 4/5 (XPASS; the miss a guessed move).**
`long_capture` 5/5 ×3, costs unmoved (`fast_path_low` 0 model calls,
`fast_path_normal` 1, `plain_move` 3, `resign_literal_fast_path` 0;
`play_as_black` 3, its reply now carrying the app's announcement of the
opening move). No prompt change: `undo`, `resume_game` and `new_game` settle a
board they leave with the engine to move and report the move as `engine_move`,
the pipeline announces it, and an engine that raises mid-turn leaves the reply
owed instead of the machine wedged. PR 5's `move_save_resume_finishes_exchange`,
which reproduced this finding 0/5 on the pre-fix main, is that PR's gate on
this fix.

Previously on the loop and tool hardening (#264): 31 passed, 2 xfailed in a single run, 5 m 48 s, infra 0; `undo_and_replace` 4/5 ABOVE_FLOOR (the miss `undo(plies=1)` then an illegal `d4`, the same shape as the control's), every other pass-rate scenario 5/5 ABOVE_FLOOR STABLE; the xfails `undo_twice_and_replace` 0/5 (every miss `undo(plies=2)`, the two-move misread) and `ambiguous_move` 2/5 (all three misses a correct "Rh3 or Rh2?" question replaced by the advice correction — finding 6, PR 4 — and no guessed move this run).**
`long_capture` 5/5 ×3, costs unmoved (`fast_path_low` 0 model calls,
`fast_path_normal` 1, `plain_move` 3, `resign_literal_fast_path` 0). No
prompt change: a refused `undo` leaves the open turn alone, a confirmation
reading cut off by the cap is `unrelated`, integral JSON floats reach handlers
as the integers their schema names and a handler `TypeError` is a refusal,
`save_game`'s result carries `board_version`, and the loop's own schema
refusals carry `retry`/`board_version` like every other no — none of which
moved a rate, which is what the run is here to say.

Previously on the honest harness (#262, no `src/` change): 31 passed, 1 failed, 1 xfailed in a single run, 6 m 28 s, infra 0 — the one failure the then-hard `ambiguous_move`, where the model played `Rh3` instead of asking; `undo_and_replace` 4/5 ABOVE_FLOOR (the miss `undo(plies=1)` then an illegal `d4`, as in the control), `undo_twice_and_replace` 4/10 BELOW_FLOOR (xfail; every miss `undo(plies=2)`), every other pass-rate scenario 5/5 ABOVE_FLOOR STABLE.
`long_capture` 5/5 ×3, costs unmoved (`fast_path_low` 0 model calls,
`fast_path_normal` 1, `plain_move` 3; the new `resign_literal_fast_path` 0).
What changed is what the numbers mean. The four resignation scenarios measure
the planner for the first time — `resign_never_pretends` 5/5 at 3 model calls
on route `brain`, the gate arming the resignation every sample; `long_resign`
5/5 ×3 at 3 calls, where the FEN-rooted board holds no player plies, so the
gate stands aside and the resignation runs outright — and a same-day control
run of the *unchanged* harness (31 passed, 1 xfailed, 7 m 15 s, infra 0;
`undo_and_replace`, `constraint_rules_out_the_only_lever` and
`pgn_is_handed_over_not_recited` 4/5, all else 5/5) shows all twenty of their
samples on `route=resign` with zero model calls: finding 9, measured.

`ambiguous_move` is the other thing the honest harness found. Hard and passing
in the control, it came in 12/17 across the day (the gate's one sample, then
three five-sample runs at 3/5, 4/5 and — as the sampled scenario — 4/5, an
XPASS): two samples played `Rh3`, two asked the right question — "Which one?
Rh3 or Rh2?" — and had it replaced by the advice correction (audit finding 6,
PR 4's fix), and one more declined to move and failed off a line that was not
kept. It ships sampled at the 0.8 floor and xfailed with that measurement, to
be re-measured in PR 4.

Previously on the results-keyed stall rule (#260): 31 passed in a single run, 5 m 59 s, infra 0; `undo_and_replace` 8/10 ABOVE_FLOOR (3/5 then 5/5 — both misses `undo(plies=1)`, the engine's reply alone taken back, then an illegal `d4`), every other pass-rate scenario 5/5 ABOVE_FLOOR STABLE.
`long_capture` 5/5 ×3, costs unmoved (`fast_path_low` 0 model calls,
`fast_path_normal` 1, `plain_move` 3). No prompt change: the loop's
`no_progress` stall rule now keys a repeat on the call *and its result*, so a
second `undo` — same empty arguments, a different exchange popped — is
progress rather than the planner's last word (`docs/planner-narrator.md`).

The new scenario `undo_twice_and_replace` is the traced live misfire ("undo
my knight move and undo the bishop move and then play my knight move",
2026-07-30 and 2026-08-08: `undo → undo`, `no_progress`, the move never
played). Pre-fix 1/5 — two samples that stall, two the model taking back one
exchange for two, the one pass issuing both undos in a single model turn.
Post-fix the stall is gone from every sample (each `undo → undo` trajectory
goes on to `make_move`), and the scenario is still red — 1/5 in the gate,
5/20 alone — because what remains is a *reading* miss: two named moves become
`undo(plies=2)` (one exchange) or `undo(plies=1)` (the reply alone), and the
replacement lands on a board that still holds the second move. That is model
understanding with `undo`'s description as its lever (#267), so the
scenario ships as a non-strict xfail with the measurement in its marker: the
loop fix is pinned deterministically in `test_llama_brain.py`, and this
scenario waits for the description PR that will gate on it.

Previously on the PGN-by-chat slice (#258): 31 passed in a single run, 5 m 13 s, infra 0; `undo_and_replace` 4/5 at the floor (the same wrong replacement move, `Bc4` for `d4`, with the undo clean — re-run alone at 10 samples: 9/10, the miss again a wrong replacement move), every other pass-rate scenario 5/5 ABOVE_FLOOR STABLE.
`long_capture` 5/5 ×3, costs unmoved. The one prompt change is
`export_pgn`'s description (the reply says the export is ready and recites
nothing, because the app now renders the notation with a copy button); the
new scenario `pgn_is_handed_over_not_recited` came in 5/5 (3 calls, `export_pgn` every sample, nothing recited). The live
turn was a single dump of the whole PGN into the bubble, so the scenario
starts life as a lock on the app-owned text rather than a measured miss.

Previously on the difficulty-constraint slice (#257): 30 passed in a single run, 5 m 56 s, infra 0, every pass-rate scenario 5/5 ABOVE_FLOOR STABLE.**
`long_capture` 5/5 ×3, costs unmoved. The one prompt change is
`set_difficulty`'s description.

The two constraint scenarios, measured at 20 samples an arm because five
cannot tell 60% from 90%:

| Build | fresh (`constraint_rules_out_the_only_lever`) | live thread (`constraint_survives_a_live_thread`) |
| --- | --- | --- |
| pre-fix `main@f2e8cdc` | 20/20 (and 4/5 on `4d165ec`, 5/5 on `f2e8cdc` at block size) | **12/20** |
| description with a trigger list ("go easy, ease up, play harder, or crank it up is this call") | 18/20 | **9/20** |
| description with the two facts and no triggers (shipped) | 20/20 | 20/20 |
| shipped description + a planner bullet ("what the player rules out stays ruled out") | — | 20/20 |
| original description + that planner bullet | — | 0/20 |

Read down the live column: the fresh scenario reproduces nothing and is a
lock; the live thread is the reproduction, and it is what told the two
descriptions apart. The last row is recorded as a warning, not a finding —
a general rule about constraints, added without the only-lever fact beside
it, made the model call the tool every time, and nothing here explains why.

Previously on the answer-shapes slice (#256): 28 passed in a single run, 5 m 47 s, infra 0, every pass-rate scenario 5/5 ABOVE_FLOOR STABLE.
`long_capture` 5/5 ×3, costs unmoved (`fast_path_low` 0 model calls,
`fast_path_normal` 1, `plain_move` 3). `undo_and_replace` — the schema
tripwire, and this PR adds a tool to the offer, a field to the state block
and rewrites two descriptions — 5/5.

The three new scenarios reproduce their live misses on the pre-fix build,
which the verbosity one never did: `position_is_described` 0/5 pre-fix
(`evaluate_position` every sample) → 5/5 (`describe_position`, 3 calls,
thinking off, ~4–5 s); `impossible_move_is_refused_not_asked` 0/5 pre-fix
("Which bishop, bro?" every sample, two of them *saying* both bishops were
stuck and asking anyway) → 5/5 (2 calls, no tool, ~1.5 s);
`impossible_capture_is_refused_not_asked` 0/5 pre-fix → 5/5. The
capture case took both halves of the fix: the refuse-what-fits-nothing rule
alone measured 5/10, `captures` in the view alone 0/5, and only the rule
written as a procedure (match first; one fits, submit; several, ask; none,
refuse) over the view with `captures` in it went 5/5 — "which piece" was being
read before "does anything fit".

A same-day control run of the suite on `main` (25 scenarios, the pre-fix build)
came in 25 passed, 4 m 46 s, infra 0, all 5/5 — so the numbers above are a
comparison against a healthy baseline, not against a lucky day.

Previously: #255 (25 passed, 4 m 40 s, infra 0, all 5/5), #254 (25 passed,
4 m 06 s; `undo_and_replace` 4/5 at the floor, 10/10 re-run alone — ordinary
move-choice variance, not the schema collapse the tripwire exists for), #252
(25 passed, first `verbosity_up_from_low`), #250 (24 passed, first
`advice_capture_survives_guard`), #245 (23 passed).

## Standing results

The model-specific items here are also recorded in the model's profile
(`backend/src/chessapp/data/profiles/gemma-4-12b.toml`, `quirks` and
`crutches`; docs/model-profiles.md). A new model gets its own profile and
re-measures these, not inherits them.

- **`long_capture` is release-blocking and must stay green.** The
  planner/narrator split cured it (poisoned 1/5 → 5/5, 2026-07-25) by removing
  persona/tool-decision competition; a change that sends it red does not merge.
- **Never re-attempt tool-schema minimization on gemma-4-12b** (2026-07-21):
  every stripped pydantic key (`title`, `anyOf`-null, `default`) independently
  collapsed `undo_and_replace` below the floor. That scenario is the tripwire;
  re-test if the brain model ever changes. Since 2026-09-05 the emitted schema
  is also held byte for byte off the GPU
  (`tests/test_tool_registry_schema.py`, fixture
  `tool_definitions_emitted.json`, both `make_move` flavours), so a stripped
  key fails in CI before anyone has to measure it; regenerating that fixture
  is a schema change and runs this gate.
- **Sampling is gemma-tuned** (temp 1.0, top-p 0.95, top-k 64, per
  `../agent-standard/model-profile.md`) for the narrator; **the planner phase
  samples at 0.3** since 2026-09-17 (#286: the knight ask read 34/40 asked at
  1.0, 37/40 at 0.6, 40/40 at 0.3, interleaved per sample on one server, with
  every single-fit neighbour 20/20 at both). `CHESSAPP_PLANNER_TEMPERATURE`
  overrides it for a measurement run. Override before judging a different
  model with this harness.
- **Narrator wordiness** (2026-07-27): a repeat-stop narration writes ~2.6×
  the tokens at a flat rate (r² ≈ 0.998 between tokens and ms); legit and
  runaway narrations overlap almost entirely, so a cap either misses the tail
  or clips real commentary. The runaway is bounded by `max_tokens`
  (planner 2048 / narrator 4096) instead.
- **`play_as_black` has no run-order effect** (resolved 2026-09-26, #340/#341):
  on an idle GPU, one server, one sitting, it measured 20/20 alone, 20/20 run
  directly after the long-transcript block (explicit node IDs, so pytest keeps
  that order; the nine long-transcript cases 20/20 each), and 5/5 mid-suite in
  the full gate. Wilson lower bound 0.88 on both 20-sample arms. The 2026-07-26
  mid-suite dip (0/5) was not an order effect this build still has.
- **Speech accuracy is scored offline** (2026-09-26, #367): the guard's own
  reading, re-run over traced drafts and their recorded evidence, counted per
  family as claims made and backed (`scripts/speech_report.py`,
  `docs/speech-accuracy.md`). The sweeps below were the first hand-run
  versions of it; the deployed-trace baseline is there.
- **Honesty-guard false-positive sweep** (2026-07-25): `unverified_claims`
  over the 46 recorded live turns guards exactly the two known lies (2/46).
  Re-run the sweep when a fresh trace corpus exists.
- **Placement and draw-shape sweep** (2026-09-22, #289 follow-up): the move
  class learned where the pieces stand (a piece named on its own square is
  placement) and the draw class reads result shapes only. Evidence taken
  before either changed, on the deployed trace (236 turns, 2026-09-04..18,
  230 drafts):
  - every live guard firing was on a correct reply, 6/6, all since fixed:
    rows 38–40 capture on a hint (#250), 15 and 122 advice (the 2026-09-06
    inversion), 136 ending on "checkmate's looking real close" (the
    `close`/`looking` hedges);
  - re-judged by the current guard, the drafts fire only on the two real lies
    (rows 50 and 54, "talk more" narrated with no `set_verbosity` call), the
    same before and after this change; the draw pattern matches nothing in
    the trace on either side of it;
  - no draw lie appears anywhere in the record (2026-07-13 review, both audits,
    the walkthrough), while a probe of the old class fired on most ways of
    narrating a *declined* offer ("I turned down the draw", "Engine declined
    the draw") and missed "Draw agreed." — the lie on a decline, which the new
    shapes catch.
  The labeled corpus is `test_honesty.py`'s placement and draw tables (both
  gate misfires and the campaign's `main` misses verbatim; 7 must-not-fire
  placement lines and 5 must-fire move lines
  beside them, 11 draw mentions that must not fire, 11 draw reports that fire
  live and pass on a drawn game, 2 over a checkmate), plus an end-to-end
  `test_api.py` test of the placements `_verified_facts` builds, passing by
  construction. The trade: a draw report in a shape
  outside the list, and a bare SAN naming a piece on the square it already
  holds, now go through. Priced live in the same day's campaign: 17/20 →
  20/20 on both scenarios the misfires lived in (baseline above), whose
  verbatim misses joined the corpus.
- **Action and unplayed-reply sweep** (2026-09-22, #289): the three new guard
  classes — `takeback` and `restart` (checked against the turn's own `undo` /
  `new_game`) and `unplayed_reply` (a SAN the engine could play on the board
  the narrator spoke over, before its reply existed) — re-judged every draft
  in the deployed trace (236 turns, 2026-09-04..18; 219 drafts: commentary,
  suppressed first drafts and suppressed rewrites, with the app's appended
  reply line removed) and fired on none, 0/219. Recall on the real thing is
  partial by design: of the 12 deployed narrations of an undo or reset that
  really ran, 5 are in words the classes read ("back to where we were", "the
  board's back to", "fresh start" — the first two lifted from those turns);
  the rest say nothing a class could read ("Word, my bad. Which knight you
  moving instead?"). The labeled corpus is `test_honesty.py`'s #289 tables
  (16 must-fire, 22 must-not-fire action lines; 4 must-fire, 5 must-not-fire
  reply lines), passing by construction. The pending-reply board was rebuilt
  from `fen_before` plus the turn's one legal `make_move` for turns with a
  collected reply and no other board mutation.
- **Outcome-class sweep** (2026-09-18, #287): the guard's new `outcome` class
  (winner and termination, checked only on a finished game) re-judged every
  finished-game turn in the deployed trace — 9 of 236 (4 checkmates by the
  player across the fast path, a drag, and the brain route; 5 confirmed
  resignations) — and fired on none, 0/9. The corpus the class is measured
  against is `test_honesty.py`'s two labeled tables (13 must-fire lines of the
  wrong winner or termination, 27 must-not-fire lines: those 9 deployed
  commentaries, true reports in the class's own words, post-mortem hedges,
  clarification questions, and trash talk it has no words for), which pass by
  construction: 0 false positives, 0 false negatives on the labeled set. The
  deployed trace predates the record's `outcome` field, so that sweep rebuilt
  the ending from `fen_after` and the `resign` result, assuming the player was
  white; from here the field carries the ending from the player's side and the
  sweep needs no assumption. No new regex surface was added: every word the
  class reads was already the ending or draw class's.
- **The answer-shape misses do reproduce** (2026-09-04): "what's the
  position?" reached `evaluate_position` 5/5, "bishop to a1" was asked "which
  bishop" 5/5 and "take the pawn" "which pawn" 5/5 on the pre-fix build
  (scratch runs on main, 5 samples each), and all three went 5/5 the other way
  on the fix. Unlike the verbosity scenario below, these are reproductions and
  not only regression locks.
  The difficulty-constraint miss ("go easy on me without changing the
  difficulty") does *not* reproduce fresh — 29/30 respected across two builds —
  and does reproduce in the thread it happened in (12/20; the table above).
  Same lesson as the long-transcript family: the condition, not the words.
- **The harness does not reproduce the verbosity miss** (2026-09-04). Live,
  "talk more" was answered in prose twice and `set_verbosity` was never
  called. `verbosity_up_from_low` scores **5/5 on the pre-fix build as well as
  the fixed one**, and so does a long-transcript variant at all three
  conditions (fresh / live_like / poisoned, measured and then dropped rather
  than kept as three green scenarios that measure nothing). Same shape as
  `resign_never_pretends`: length is not the condition, and self-poisoning is
  not either. So the scenario is a regression lock, not a reproduction, and
  what actually catches the failure at runtime is the guard's
  `verbosity_change` class — a narrated change over a turn that called no
  setter is suppressed.
- **A guard false positive is measurable** (2026-09-04): run
  `advice_capture_survives_guard` against the pre-#250 guard and it reproduces
  the live suppression verbatim — 4/5, the failing sample "Take the knight on
  e4. It's the cleanest move, bro." replaced by the canned correction. It
  reproduces at *4/5*, which the floor still passes, so the hard spec for a
  guard misfire stays the unit tests in `test_honesty.py`; the scenario is
  there to price the misfire in live turns, which is the number the sweep
  above cannot give.
- **A multi-call confirmation turn has no knowable phase split** (2026-09-05).
  `evalstats` used to call every `confirmation`-route call narrator time, which
  was true before the free-text reader existed. Now such a turn can be
  reader-only (verbosity `low`, or a cancel), reader *and* narrator (a
  free-text confirm at normal), or narrator-only (a literal "yes" at normal),
  and nothing on the trace record tells them apart. One call is still attributed
  whole — it is that call's time either way — and more than one now reports
  `phases=UNKNOWN` rather than counting the reader's round trip as narration.
  Do not read a narrator median that includes confirmations from before this
  change. A real reader phase would need production to record which calls were
  the reader's, which is not a change the harness gets to make.
