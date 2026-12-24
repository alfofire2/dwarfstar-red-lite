# dev88: the sub-agent measured

Track E of [REDLITE_DEV88_PLAN.md](REDLITE_DEV88_PLAN.md) (plan page:
[REDLITE_DEV88_PLAN_E_EVIDENCE.md](REDLITE_DEV88_PLAN_E_EVIDENCE.md)).

## Scope boundary

- Implemented: E0 (the runner script and the harness stopping on a lost server).
- Tested without a model: E0, with a fake launcher and a fake evaluator (`tests/test_xhard_run.py`) and with fake
  drivers (`tests/test_agent_eval.py`).
- Measured: nothing. No number in this page is a benchmark.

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
and exits 69: `/health` before each task, and after a failed one a completion of one token.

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
