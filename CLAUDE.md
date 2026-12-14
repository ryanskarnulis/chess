# CLAUDE.md

Guidance for Claude Code in this repo.

## What this is

A local-first, self-hosted chess app for the home network, played from any
browser. The core experience is a game against a tool-using AI agent (Glitch,
voice-first) that acts as opponent, interface, and game controller.

Layout: Python backend in `backend/` (src-layout package `chessapp`), React
web UI in `frontend/`, decision records in `docs/`. `BRIEF.md` is the design
reference. The llama-server flags live in the shared
`../llama-swap/config.yaml`, not here.

## Commands

All Python commands run from `backend/`:

```bash
cd backend
source .venv/bin/activate && pip install -e .[dev]   # setup
pytest                                               # tests
ruff check . && ruff format --check .                # lint (what CI runs)
ruff format .                                        # auto-format

CHESSAPP_TRACE_PATH=/tmp/turns.jsonl chessapp        # trace every agent turn
CHESSAPP_CONTEXT_PATH=/tmp/ctx.jsonl chessapp         # exact bytes of every model call
python scripts/watch_context.py /tmp/ctx.jsonl --trace /tmp/turns.jsonl   # watch them live
CHESSAPP_AGENT_EVALS=1 pytest tests/test_agent_evals.py -v -s   # live-model evals, full suite (needs GPU)
CHESSAPP_AGENT_EVALS=1 pytest tests/test_agent_evals.py -m smoke -v -s   # smoke set (docs/agent-evals.md)
CHESSAPP_ANSWER_EVALS=1 pytest tests/test_answer_reader_live.py -v -s   # confirmation reader: verdict agreement on yes/no/neither paraphrases (needs GPU)
CHESSAPP_AGENT_FRONTIER=1 pytest tests/test_agent_frontier.py -v -s   # frontier: held-out, one sample per wording; scored, never gated (docs/agent-frontier.md)
python scripts/frontier_report.py trend                  # frontier history, per split
python scripts/speech_report.py /tmp/turns.jsonl          # speech accuracy of a trace (docs/speech-accuracy.md)
CHESSAPP_TRAJ_SEED=7 pytest tests/test_trajectories.py -k replay -s   # replay one composed walk
python scripts/check_profile.py gemma-4-26b-a4b          # a model's profile vs its server (docs/model-profiles.md)
python scripts/mover_strength.py play gemma-4-26b-a4b --report /tmp/strength.jsonl   # Glitch-tier mover vs Stockfish; idle GPU, hours (docs/glitch-difficulty.md)
python scripts/mover_strength.py trend                   # mover strength history, per model and profile
python scripts/mover_blunders.py play gemma-4-12b --report /tmp/blunders.jsonl   # mover blunder rate on a fixed corpus; idle GPU, ~10 min (docs/glitch-sight.md)
python scripts/mover_blunders.py trend                   # mover blunder history, per model and profile
```

Frontend: `npm run lint`, `npm test`, `npm run build` from `frontend/`.

## Rules

- **Deterministic code owns game truth.** `python-chess` decides legality and
  holds state; Stockfish calculates (Maia-3 plays the tiers below `maximum`,
  `docs/maia-tiers.md`); the model only routes language to tools
  and must never be able to corrupt the game. The app plays a full game with
  the LLM off (`CHESSAPP_AGENT=off`).
- **Code owns actions; the model owns understanding and speech.**
  Deterministic code decides legality, what the settings actually are, and
  when a destructive op may run, and enforces it inside the tools, which
  refuse a bad call and say how to fix it. Working out what the player
  *meant* is the model's job, and so is *saying* what happened: code never
  cuts, rewrites or scripts Glitch's words. When he gets something wrong, fix
  what he was shown (context, history, tool results, prompts) and measure it
  as speech accuracy, offline. The fast path (`fastparse.py`) may parse only
  an utterance that is *entirely* one of three things: a single legal move,
  a bare yes or no while a confirmation is armed, or a bare resignation (which
  still goes through the confirmation gate). Anything else, or anything with
  further intent in it, reaches the model. No other regex or literal parsers
  for language, and no speech guards. Glitch should feel alive, not canned.
- **Model knowledge lives in profiles.** Sampling, the thinking toggle,
  per-phase temperature and caps, and the 12B's crutches live in
  `backend/src/chessapp/data/profiles/<model>.toml`, never in code. The loader
  is vendored from `../agent-standard/agentkit/` (`chessapp/agentkit/`;
  re-copy, never edit), along with the trace writer (`trace.py`) and the
  provider's response half (`chat.py`); `profiles.py` holds chess's phases,
  crutches and files. Each phase can run on its own model (`CHESSAPP_PLANNER_MODEL` and
  friends), and the crutches follow the planner's profile
  (`CHESSAPP_CRUTCHES=none` for an arm without them; the registry, and so
  MCP, keeps every word). The default config's request bytes are pinned by
  `tests/test_profile_bytes.py` (`docs/model-profiles.md`).
- **Personality is tone only** — never move choice, difficulty, or settings.
  The global Glitch text is vendored from `../agent-standard/`; fix drift by
  re-copying, never by editing the copy.
- **Never feed model thought blocks back into history** — final answers only.
- **Backlog is GitHub issues** (`gh issue list`). File follow-up work as an
  issue, never in a markdown file; PRs close issues with `Closes #N`. No
  roadmap is pinned: the agent redesign (#366) is complete and the project is
  in maintenance mode, so ask before picking up work. `P1`–`P3` labels are
  rough priority.
- **Git:** never commit to `main`. Branch → PR → squash-merge on green CI
  (`gh pr checks --watch`, then `gh pr merge --squash`).
- **Tests ship with changes.** The deterministic core stays thoroughly
  tested; agent behavior is tested at the tool boundary, never against live
  LLM output.
- **Eval gate:** a change runs only the evals it can reach, by level
  (`../agent-standard/eval-scope.md`; scenarios, tags and the smoke set in
  `docs/agent-evals.md`). Level 0, a change that never alters what the model
  is sent: `pytest tests/test_profile_bytes.py` passing unchanged (the real
  requests of every phase, per model; the mover has `test_mover_bytes.py`),
  no live evals. Level 1: the scenarios tagged with the paths it reaches plus
  the smoke set, `-m "touches(PATH=True) or smoke"`. Level 2 (a core prompt,
  tool list or schema, or the loop) and 3 (a model, a sampling profile,
  `agentkit/`, `evalstats.py`): the full suite. Never regress the recorded
  baseline, and the PR states its level and what ran. Evals stay a manual
  local command, never in CI. `long_capture` is release-blocking: a change
  that sends it red does not merge (it is in the smoke set). Never re-attempt
  tool-schema minimization on gemma-4-12b (stripping pydantic keys collapses
  `undo_and_replace`); re-test only if the brain model changes. Details:
  `docs/agent-evals.md` "Standing results".

## Debugging agent behavior

Set `CHESSAPP_TRACE_PATH` and every interaction appends one JSONL record:
utterance, route, tool trajectory, stop reason, FENs, and cost. It is the first thing to reach for when a turn misbehaves, and a traced
misfire is a ready-made eval scenario. Each record also keeps the narrator's
`draft` and the facts' `evidence`, so `scripts/speech_report.py` can re-judge
what Glitch said, offline (`docs/speech-accuracy.md`). To see exactly what a model call was
shown and what it said back (request, rendered prompt, raw response), set
`CHESSAPP_CONTEXT_PATH` and run `scripts/watch_context.py`
(`docs/context-capture.md`, which also covers the deployed container); it is
heavy, so leave it off otherwise. The trace
file also holds `serving` manifests (the weights, build and settings actually serving the app) and the
`speech`/`voice` records that follow one voice interaction end to end.
`docs/latency-measurement.md` has the record kinds, the clock rules and
`scripts/latency_report.py`. Knowledge questions ("what's the idea behind the
Sicilian?") are answered from the local notes in
`backend/src/chessapp/data/knowledge/`: the gather step searches them with the
player's own words before the planner runs (hybrid search against the shared
`../embeddings` service, keywords when it's down), and each turn record's
`gather` field says what it found and how. `lookup` is MCP-only.
`docs/second-brain.md` covers the notes, the search, the gather step and its
retrieval tests. `docs/turn-coordinator.md` and
`docs/planner-narrator.md` explain the turn architecture;
`docs/persistence-and-identity.md` says what survives a restart
(`live.json`, `command_keys.json`, the cross-game `results.jsonl`), which
tools ask before they run, and what a command can bind to (`version`,
`game_id`, `Idempotency-Key`).
