# dev88: the sub-agent measured

Track E of [REDLITE_DEV88_PLAN.md](REDLITE_DEV88_PLAN.md) (plan page:
[REDLITE_DEV88_PLAN_E_EVIDENCE.md](REDLITE_DEV88_PLAN_E_EVIDENCE.md)).

## Scope boundary

- Implemented: E0 (the runner script and the harness stopping on a lost server), E1 (the `redlite delegate`
  report, the `redlite-worker` skill text, the planner's tools and counters in `agent_eval.py`), E2 (the isolated,
  restartable `claude` driver and the planner table of `xhard_report.py`) and E3 (the driver `alone`).
- Tested without a model: E0, with a fake launcher and a fake evaluator (`tests/test_xhard_run.py`) and with fake
  drivers (`tests/test_agent_eval.py`). E1, with fake `pi` event streams and temporary git trees
  (`tests/test_worker.py`, `tests/test_agent_eval.py`): no real `pi` or `claude` run, no server, no model. E2, with a
  fake `claude` (`tests/test_agent_eval.py`) and made-up result files (`tests/test_xhard_report.py`): the real
  `claude` CLI was never started, so its flags, its environment variables and the shape of its events are not checked
  against a live version. E3, with the same fake `claude` (`tests/test_agent_eval.py`), SIGTERM included.
- Run on the real model: E0's smoke, one task per engine, and one run of the ten tasks per engine at release 0.11.0,
  both on an Apple M4 Max 48 GiB (below). No number in this page is a benchmark.

## E0. Runner scripts

```bash
$GPU scripts/dev/xhard_run.sh native|llama RUN [redlite serve args...]
```

It starts `redlite serve --qwen4` (context 131072, `--metrics` for llama.cpp), runs the ten `xhard` tasks with
`redlite delegate` as the worker, and stops what it started. Under `REDLITE_EVAL_OUT` (default `.deps/eval`), with
`TAG=NAME-ENGINE-COMMIT_high_delegate_rRUN`: `xhard_TAG.json` (read by `xhard_report.py`), `xhard_TAG.server.log`
and `transcripts/xhard_TAG/`. An existing JSON file or a port that already answers is refused (exit 2); an existing
server log is appended to. A run is stopped with `kill PID`, the pid of its start line; the end line, with the exit
code, is printed after a signal too.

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

```bash
python3 scripts/dev/agent_eval.py --qwen4 --driver claude --supervisor-model ID --supervisor-effort E \
    --claude-config DIR --keep DIR [--resume] --server-log LOG --json OUT ...
```

Tested with a fake `claude`. Nothing was measured and the arm was not run.

Isolation of the planner:

- Its environment holds only `PATH` (with this checkout's `bin` first), `HOME`, `USER`, `LOGNAME`, `SHELL`,
  `TMPDIR`, `LANG`, `LC_ALL`, `TERM` and `CLAUDE_CODE_OAUTH_TOKEN` when set, plus what the harness sets. No effort,
  base URL or `ANTHROPIC_API_KEY` of the calling session reaches it.
- `CLAUDE_CONFIG_DIR` is the directory of `--claude-config`, which may not be `~/.claude` or the one in use. Auto
  memory, `CLAUDE.md` files, background tasks and the auto updater are off; no MCP server, no setting source, no
  slash command, no session persistence.
- The model is a full id (an alias is refused) and the effort is given; an init event with another model or with an
  MCP server ends the run.
- `REDLITE_MODELS` names a directory that does not exist, so a `redlite delegate` that finds no server fails and does
  not start one with another build.
- The token's value becomes `[redacted]` in the transcript, the record and every file of the task's state directory.
  The redaction works line by line, so the lines that carry a text in pieces are not kept: `content_block_delta` in the
  transcript, `message_update` and `tool_execution_update` in the worker's `pi` logs. The whole text is in a later
  event and is redacted there; usage comes from `message_start` and `message_delta`. A run killed in the middle of a
  message therefore leaves no partial text of it.

The evaluation raises Claude Code's Bash limit from 10 minutes to the task limit and turns background tasks off. A
user's Claude Code has neither setting.

Abort rules (nothing is recorded for the task in progress):

- Exit 75, a usage limit: a `rate_limit_event` with status `rejected`, or a result with status 429 or
  `usage_limit_reached` (its `subtype` still says `success`). The marker `FILE.limit` is written beside the JSON, and
  `xhard_report.py` leaves that file out. `--resume` does not remove the marker: a resumed run stays out of the
  report until someone deletes it.
- Exit 70: any other API error, another model, an MCP server, `claude` not found, or a stream that ends without a
  result when the task did not time out.

A record holds the planner's model, effort, Claude Code version, plugins, MCP and skill counts, memory paths, turns,
uncached input, cache write, cache read and output tokens, cost, API retries, its own shell commands and edits, the
worker's runs, turns, output tokens, tool errors and unclosed runs, and the transcript's name. A task that times out
is recorded, with `planner_usage_partial` (no cost) and `worker_partial`: `redlite delegate` writes its log when `pi`
has returned, so read the local tokens from `completion_tokens`.

Limits, seen and left as they are:

- Records of dev86 (`supervisor_*` keys, no `driver`) cannot be continued with `--resume`.
- In `xhard_report.py` a run without planner keys shows `-` in the planner columns; its passed count is still shown.
- The harness reads the planner's stdout to its end. A process that has left the planner's tree and still holds that
  pipe keeps the run waiting past `--timeout`, and a planner that had finished is then recorded as timed out (seen with
  a fake `claude`; not checked whether Claude Code hands its own stdout to the commands it runs).

## E3. Driver `alone`

```bash
python3 scripts/dev/agent_eval.py --driver alone --supervisor-model ID --supervisor-effort E \
    --claude-config DIR --keep DIR [--resume] --server-log /dev/null --json OUT ...
```

The planner of E2 on a task by itself. Tested with a fake `claude`. Nothing was measured and the arm was not run.

Same as `claude`: every flag of the planner's command, the model, the effort, the tool list, the environment, the time
limit, the record and the abort rules. The differences between the two planner arms:

| | `claude` | `alone` |
| --- | --- | --- |
| Skill text (`--append-system-prompt`) | the `redlite-worker` skill | none |
| Prompt | supervise the local model, at most three rounds of corrections | do the task and report |
| `PATH` | this checkout's `bin` first | this checkout's `bin` taken out |
| `REDLITE_PORT` | the server's port | not set |
| Server | `--qwen4`, checked before and after each task | none, not checked |
| Record | with `worker_*` keys | without them |

The skill text is part of the product, so its tokens are counted in the planner's usage of the `claude` arm.
`REDLITE_MODELS` still names a directory that does not exist, so an installed `redlite` cannot start a server.

Limits, seen and left as they are:

- An installed `redlite` elsewhere on `PATH` (a Homebrew copy, for example) stays reachable, and it finds a server
  that already runs on its default port. The development Mac has one: an editable `pip` install of the main checkout,
  so take it off `PATH` for E4 or expect to read `redlite_commands`. A record with `redlite_commands` above 0 is to be rejected. The counter is any
  shell command that contains `redlite`: no `xhard` task mentions it, but in the `hard` and `repo` suites a path of
  the repository counts too.
- The planner's tools are not confined to the task directory, so `saw_solutions` can be set here too.
- llama.cpp's `/metrics` is still read on `--port` when something answers there: the token and draft counts of an
  `alone` record would then be that server's (zero unless something else uses it during the task).

## E4. The three arms

Not run.

## E5. Suite runs per engine

Not run as the plan page asks (at least five runs per engine). One run per engine exists, below.

## Runs at release 0.11.0

2026-12-24, Apple M4 Max 48 GiB, macOS 27.3.1, release 0.11.0 (checkout `ee851cb`, main after the tag, no engine code
changed since it), ISTA-DASLab IQ3_S with unsloth's n-gram table, the ten `xhard` tasks, thinking high, driver
`delegate`, 1200 s per task, context 131072, 100 W charger. A field observation, not a benchmark of this plan.

Serve arguments:

- native: `redlite serve --qwen4 ISTA-IQ3_S --native --port 8091`, which starts `redlite-qwen4-server` with
  `--context 131072 --cache-mib 18432 --ple TABLE --mtp --mtp-depth 2 --mtp-pmin1 0.7`;
- llama.cpp: `redlite serve --qwen4 MODEL --port 8091 --context 131072 --engine-args --metrics` (llama.cpp `3a4d304`,
  MTP head `mtp-Qwen4-35B-A3B-Q8_0.gguf`, the launcher's defaults).

| file | effort | driver | passed per run | hidden tests | wall min | tokens written (K) | GPU kJ | stops |
|---|---|---|---|---:|---:|---:|---:|---|
| ISTA-IQ3_S-llama-0110 | high | delegate | 8/10 | 99.4 % | 56 | 283 | 127 | config_parser: timeout |
| ISTA-IQ3_S-native-0110 | high | delegate | 10/10 | 100.0 % | 60 | 258 | 109 | none |

| task | ISTA-IQ3_S-llama-0110 high delegate | ISTA-IQ3_S-native-0110 high delegate |
|---|---|---|
| interp | 79/79 | 79/79 |
| refactor_split | 30/32 | 32/32 |
| stale_report | 18/18 | 18/18 |
| c_port | 36/36 | 36/36 |
| worker_pool | 16/16 | 16/16 |
| db_migrate | 29/29 | 29/29 |
| cli_report | 30/30 | 30/30 |
| fast_timeline | 23/23 | 23/23 |
| config_parser | 75/75 | 75/75 |
| house_rules | 22/22 | 22/22 |

One run per engine ranks nothing: 28 earlier runs spread over about 1.25 tasks of standard deviation. Prompt token
counts are not comparable between the engines (llama.cpp's `/metrics` counts the tokens it evaluated, the native log
every prompt token). Per task record: `benchmarks/m4max-dev88-qwen4-xhard-0.11.0.json`.

## Entries for shared files

CLAUDE.md, under Commands:

```
scripts/dev/xhard_run.sh native|llama RUN [serve args]   # dev88: the ten xhard tasks with the worker, run through $GPU; files under $REDLITE_EVAL_OUT (.deps/eval)
python3 scripts/dev/agent_eval.py --qwen4 --driver claude --supervisor-model ID --supervisor-effort E --claude-config DIR --keep DIR [--resume] ...   # dev88: isolated planner; exit 75 on a usage limit
```

CHANGELOG.md:

- Added `scripts/dev/xhard_run.sh`, one command for a full agent run per engine. `agent_eval.py` records nothing for a
  task whose server stopped answering (exit 69).
- `redlite delegate`'s report lists files that were already modified or that the worker committed, is capped with a
  pointer to the event log, marks a run without a closing message and shows the last commands with their exit status.
  The `redlite-worker` skill passes `--quiet` (run `redlite setup-claude-code` again to update an installed copy).
- `agent_eval.py`'s `claude` driver runs in an isolated environment with a pinned model and effort, records the
  planner's usage and the worker's runs, aborts on a usage limit and resumes.
- `agent_eval.py --driver alone` runs the planner without the worker.

docs/ROADMAP.md, docs/WHAT_DID_NOT_WORK.md: none from E0, E1, E2 or E3. The plan page asked for a ROADMAP line saying that
`scripts/dev/gpu_job.sh` frees the lock while its job goes on when signalled: the script on `main` already forwards
TERM and releases the lock when the job has ended (checked with a private lock and a `sleep` job).
