# dev88: the sub-agent measured

Track E of [REDLITE_DEV88_PLAN.md](REDLITE_DEV88_PLAN.md) (plan page:
[REDLITE_DEV88_PLAN_E_EVIDENCE.md](REDLITE_DEV88_PLAN_E_EVIDENCE.md)).

## Scope boundary

- Implemented: E0 (the runner script and the harness stopping on a lost server).
- Tested without a model: E0, with a fake launcher and a fake evaluator (`tests/test_xhard_run.py`) and with fake
  drivers (`tests/test_agent_eval.py`).
- Run on the real model: E0's smoke, one task per engine on an Apple M4 Max 48 GiB (below). Nothing was measured: no
  number in this page is a benchmark.

## E0. Runner scripts

```bash
$GPU scripts/dev/xhard_run.sh native|llama RUN [redlite serve args...]
```

It starts `redlite serve --qwen4` (context 131072, `--metrics` for llama.cpp), runs the ten `xhard` tasks with
`redlite delegate` as the worker, and stops what it started. Under `REDLITE_EVAL_OUT` (default `.deps/eval`), with
`TAG=NAME-ENGINE-COMMIT_high_delegate_rRUN`: `xhard_TAG.json` (read by `xhard_report.py`), `xhard_TAG.server.log`
and `transcripts/xhard_TAG/`. An existing JSON file or a port that already answers is refused (exit 2). A run is
stopped with `kill PID`, the pid of its start line.

`agent_eval.py` (drivers `delegate`, `review`, `claude`) records nothing for a task whose server stopped answering
and exits 69: `/health` before each task, `/health` again after it, and after a failed one a completion of one token.

Smoke, 2026-12-25, Apple M4 Max 48 GiB, commit `9c64bb8`, ISTA-DASLab IQ3_S, task `stale_report` only:

```bash
for e in llama native; do
  REDLITE_EVAL_TASKS=stale_report REDLITE_EVAL_OUT=$DEV88_OUT/E0/smoke $GPU scripts/dev/xhard_run.sh $e 1
done
```

```
PASS  stale_report      86.7 s  prompt    9524 tok  completion    7248 tok   10 turns  repeat  1  score 18/18    (llama)
PASS  stale_report      79.3 s  prompt   83614 tok  completion    4699 tok    9 turns  repeat  1  score 18/18    (native)
```

One record in each JSON with `completion_tokens` and `gpu_j`; no server left on port 8091 afterwards. The two prompt
counts are not the same quantity (llama.cpp's `/metrics` counts the tokens it evaluated, the native log every prompt
token). One run of one task says nothing about which engine is faster.

## E1. Delegate report and skill fixes

Not run.

## E2. The `claude` driver

Not run.

## E3. Driver `alone`

Not run.

## E4. The three arms

Not run.

## E5. Suite runs per engine

Not run.

## Entries for shared files

CLAUDE.md, under Commands:

```
scripts/dev/xhard_run.sh native|llama RUN [serve args]   # dev88: the ten xhard tasks with the worker, run through $GPU; files under $REDLITE_EVAL_OUT (.deps/eval)
```

CHANGELOG.md:

- Added `scripts/dev/xhard_run.sh`, one command for a full agent run per engine. `agent_eval.py` records nothing for a
  task whose server stopped answering (exit 69).

docs/ROADMAP.md, docs/WHAT_DID_NOT_WORK.md: none from E0. The plan page asked for a ROADMAP line saying that
`scripts/dev/gpu_job.sh` frees the lock while its job goes on when signalled: the script on `main` already forwards
TERM and releases the lock when the job has ended (checked with a private lock and a `sleep` job).
