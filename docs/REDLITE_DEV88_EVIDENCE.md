# dev88: the sub-agent measured

Track E of [REDLITE_DEV88_PLAN.md](REDLITE_DEV88_PLAN.md) (plan page:
[REDLITE_DEV88_PLAN_E_EVIDENCE.md](REDLITE_DEV88_PLAN_E_EVIDENCE.md)).

## Scope boundary

- Implemented: E0 (the runner script and the harness stopping on a lost server) and E1 (the `redlite delegate`
  report, the `redlite-worker` skill text, the planner's tools and counters in `agent_eval.py`).
- Tested without a model: E0, with a fake launcher and a fake evaluator (`tests/test_xhard_run.py`) and with fake
  drivers (`tests/test_agent_eval.py`). E1, with fake `pi` event streams and temporary git trees
  (`tests/test_worker.py`, `tests/test_agent_eval.py`): no real `pi` or `claude` run, no server, no model.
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

Five faults of the report a planner reads, and what it does now. All tested without a model.

| Fault | Now |
| --- | --- |
| A file already modified or untracked before the call kept the same `git status` line and was not listed. | Files that were dirty before are also compared by time and size: a new write, a delete and a revert are listed, from a subdirectory too. |
| A worker that committed left a clean tree: nothing was listed. | HEAD is compared: the committed files are listed and the report says `HEAD moved during the run: OLD..NEW`. |
| The closing message had no limit. | Above 2000 characters: the first 1400, the last 600 and the path of the event log. `--json` keeps it whole. |
| A run that ended without a final message showed the last narration as if it were the report. | `(no closing report: ...)` comes first; exit codes are unchanged. |
| The report did not say what the worker had run. | `## Last commands`: the last 5 shell commands with `ok`, `exit N`, `failed` or `did not finish`. |

The `exit N` status reads the line `Command exited with code N`, which the installed pi 1.3.0 writes with `isError`
set (read in its `dist/core/tools/bash.js`, not run).

The skill now passes `--quiet`, asks to run in the background without `sleep` polling and says what the command list
proves. The evaluation follows the skill on edits: the planner has `Edit` and `Write`, and its own edits are counted
(`planner_shell`, `delegations`, `redlite_commands`, `planner_writes`, `planner_edits`, `saw_solutions`; these replace
`supervisor_shell` and `supervisor_writes` of the dev86 records). `planner_writes` is a heuristic over shell commands.

Limits, seen and left as they are:

- With `--review`, `commits` comes from the fix round: when both rounds committed, the line shows only the second
  range (the file list holds both).
- Records of the `pi` driver with `--qwen4` now also carry `closed` and `commands`, because they come from the same
  event reader.
- Files that git ignores are still not listed.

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
- `redlite delegate`'s report lists files that were already modified or that the worker committed, is capped with a
  pointer to the event log, marks a run without a closing message and shows the last commands with their exit status.
  The `redlite-worker` skill passes `--quiet` (run `redlite setup-claude-code` again to update an installed copy).

docs/ROADMAP.md, docs/WHAT_DID_NOT_WORK.md: none from E0 or E1. The plan page asked for a ROADMAP line saying that
`scripts/dev/gpu_job.sh` frees the lock while its job goes on when signalled: the script on `main` already forwards
TERM and releases the lock when the job has ended (checked with a private lock and a `sleep` job).
