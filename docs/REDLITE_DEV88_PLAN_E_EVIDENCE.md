# dev88 track E: the sub-agent measured

> **Before anything else read sections 4 and 5 of [REDLITE_DEV88_PLAN.md](REDLITE_DEV88_PLAN.md)** (machine, variables,
> the lock, commits, reports), then this page's header, then only your work package. Line numbers are those of commit
> `ee851cb`; after an earlier package has moved them, use the search string.

**Goal:** measure what the local worker is worth by running the ten `xhard` tasks as planner alone, planner plus
worker and worker alone, with a harness whose numbers can be trusted.

**Architecture:** `scripts/dev/agent_eval.py` drives one task at a time in a temporary directory and grades it with
hidden tests; its `claude` driver starts headless Claude Code as the planner, which hands work to `redlite delegate`
(`redlite/worker.py`, the pi agent against the local server). E0 to E3 are Python and one shell script, tested with
fake `claude`, `pi` and server scripts and no model; E4 and E5 are runbooks that use the GPU.

**Files**

| File | Package | What it is responsible for |
| --- | --- | --- |
| `scripts/dev/xhard_run.sh` | E0 | create: one full `xhard` run of the worker against one engine |
| `tests/test_xhard_run.py` | E0 | create: the script with a fake launcher and a fake evaluator |
| `docs/REDLITE_DEV88_EVIDENCE.md` | E0, then all | create: the track's result page |
| `redlite/worker.py` | E1 | the delegate report: changed files, cap, closing message, last commands |
| `integrations/claude-code/redlite-worker/SKILL.md` | E1 | `--quiet`, no sleep polling, what the report shows |
| `tests/test_worker.py` | E1 | tests of the report and of the skill text |
| `scripts/dev/agent_eval.py` | E0 to E3 | a lost server records nothing; the drivers `claude` and `alone` |
| `tests/test_agent_eval.py` | E0 to E3 | create: the harness and its drivers with fakes |
| `scripts/dev/xhard_report.py` | E2 | planner columns; leaves out runs stopped by a usage limit |
| `tests/test_xhard_report.py` | E2 | create |
| `benchmarks/m4max-dev88-qwen4-xhard-arms.json` | E4 | create: the record of the three arms |
| `benchmarks/m4max-dev88-qwen4-xhard-engines.json` | E5 | create: the record of the runs per engine |

**Track constraints**

- Task fixtures, hidden checks and task prompts in `agent_tasks_xhard.py` do not change: old results stay comparable.
- Result files are named `xhard_NAME_EFFORT_DRIVER_rRUN.json`; `xhard_report.py:16` splits them with
  `rsplit("_", 3)`, so a driver name and an effort have no underscore (NAME may).
- Exit codes of `agent_eval.py`: 0 all passed, 1 some task failed, 2 bad arguments, 69 the worker's server stopped
  answering, 70 the planner could not run, 75 a usage limit of the planner's account. With 69, 70 and 75 nothing is
  recorded for the task in progress.
- Constants: report cap 2000 characters (first 1400, last 600); 5 last commands; time limit 1200 s per task; context
  131072; worker port 8091.
- A run is stopped with `kill <pid of the runner script>` (the script prints it). Never signal `gpu_job.sh`: it
  traps EXIT only, so it frees the lock while its job goes on. (Fixed on 2026-12-26: a TERM to it now stops the job.)
- Tests run on Linux too (the hosted Linux job runs `make test`): no `pmset`, no Metal, no real `claude` or `pi`.
- Standard library only. `redlite delegate`'s flags and exit codes do not change.
- Nothing about the planner's account (tokens of access, quota, identity) is written into any file of the repository.
  The harness never prints or records `CLAUDE_CODE_OAUTH_TOKEN`.

**Commands of this track**

CPU only, the fast loop (seconds):

```bash
PYTHONPATH=. python3 -m unittest tests.test_worker tests.test_agent_eval -v
PYTHONPATH=. python3 -m unittest tests.test_xhard_run tests.test_xhard_report -v
```

CPU only, before handing the branch over:

```bash
ruff check redlite tests --select E9,F63,F7,F82 && python3 -m compileall -q redlite tests scripts && make test
python3 scripts/dev/agent_tasks_xhard.py --selftest      # last line: SELFTEST OK (some minutes)
```

With the lock: `$GPU scripts/dev/xhard_run.sh ...` (E0's smoke, E5) and `$GPU bash $DEV88_OUT/E4/arms.sh ...` (E4).
`bash scripts/build_qwen4_server.sh` only compiles and runs `--help`: no lock.

**Review focus** (what a naive implementation misses, and the test that pins it)

1. A correction changes a file that was already modified in a git tree (also from a subdirectory, also a revert); the
   report must list it. E1, `test_changed_files_includes_a_file_that_was_dirty_before`.
2. The planner's account hits a usage limit in the middle of a run; the stream still says `subtype: success`. Nothing
   may be recorded for that task. E2, `test_a_usage_limit_aborts_with_75_and_records_nothing_for_the_task`.
3. A task times out while `pi` runs in a process group of its own; it must die, and the planner's usage so far must
   survive. E2, `test_a_timeout_kills_the_group_and_keeps_usage`.
4. The environment of an agent session leaks into the planner (effort, base URL, an API key that changes billing).
   E2, `test_the_planner_gets_only_the_whitelisted_environment`.
5. The worker's server dies, or stays up and refuses every request: without a check the run ends with ten records of
   "failed" tasks. E0, `test_a_server_that_stopped_answering_records_nothing`.

---

## E0. Agent-suite runner scripts in the repository

**Outcome:** one command runs the ten tasks against either engine, leaves files that `xhard_report.py` reads, can be
stopped, and never records a dead server as failed tasks.

**Files**

- Create: `scripts/dev/xhard_run.sh` (executable), `tests/test_xhard_run.py`, `tests/test_agent_eval.py`,
  `docs/REDLITE_DEV88_EVIDENCE.md`.
- Modify `scripts/dev/agent_eval.py`: the import at line 298 (`from redlite.worker import read_pi_events`), `run_task`
  (443; the sampler at 464, `energy = Energy(`; the driver call at 471), `main` (560; `args = ap.parse_args()` 589,
  `results = []` 603, the write at 617), and the last line (`sys.exit(main())`).
- Read, do not modify: `scripts/dev/xhard_report.py:15` (`def parse`), `scripts/dev/energy.c` (its header gives the
  compile line), `redlite/runner.py:92` (`def call_native_foreground`), `redlite/cli.py:658` (`def _serve_qwen4`),
  `redlite/cli.py:28` (`REDLITE_MODELS`), `redlite/runner.py:18` (`REDLITE_QWEN4_LLAMA_SERVER`).
- The private scripts it replaces, for reference only: `$REDLITE_MAIN/.deps/dev88/xhard/xhard_native.sh`,
  `$REDLITE_MAIN/.deps/dev87/c8/xhard_llama.sh`, `$REDLITE_MAIN/.deps/weekend/xhard.sh` and `serve.sh`.

**Interfaces**

- Produces: `scripts/dev/xhard_run.sh ENGINE RUN [serve args...]`, ENGINE `native` or `llama`, RUN a positive integer.
  Run from any directory; it finds its checkout from its own path (`ROOT`).
- Environment: `REDLITE_EVAL_OUT` (default `$ROOT/.deps/eval`), `REDLITE_EVAL_BUILD` (default `ISTA-IQ3_S`, anything
  `redlite serve --qwen4` takes, `$MODEL` included), `REDLITE_EVAL_NAME` (default `basename` of the build without
  `.gguf`), `REDLITE_EVAL_PORT` (default 8091), `REDLITE_EVAL_TASKS` (empty: all ten; else passed as `--tasks`),
  `REDLITE_MODELS` (default `$REDLITE_MAIN/models` when `REDLITE_MAIN` is set).
- Files written under `$REDLITE_EVAL_OUT`, with `TAG=NAME-ENGINE-COMMIT_high_delegate_rRUN` (COMMIT:
  `git -C "$ROOT" rev-parse --short HEAD`, or `unknown`): `xhard_TAG.json`, `xhard_TAG.server.log`,
  `transcripts/xhard_TAG/` (the `--keep` directory).
- Exit: 2 usage error, busy port or existing JSON; 1 the server did not start; 130 stopped by a signal; otherwise
  `agent_eval.py`'s code (69 included).
- Produces in `agent_eval.py` (E2 and E3 use them): `class RunAbort(Exception)` with
  `__init__(self, code: int, message: str)` and `.code`; `server_answers(port: int, timeout: float = 600) -> bool`;
  `main(argv: list | None = None) -> int` (`ap.parse_args(argv)`). Line 298 becomes
  `from redlite.worker import kill_descendants, read_pi_events, server_ok` (at module level: the tests patch
  `ae.server_ok`).

**Decisions**

- Server: `"$ROOT/bin/redlite" serve --qwen4 "$BUILD" --port "$PORT" --context 131072`, plus `--native` for
  `native`, plus the caller's serve args. For `llama` the server must have `--engine-args --metrics` (without it the
  token counts are zero): if the caller's args contain `--engine-args`, insert `--metrics` right after it, otherwise
  append `--engine-args --metrics` at the end.
- Evaluation: `python3 "$ROOT/scripts/dev/agent_eval.py" --qwen4 --suite xhard --thinking high --driver delegate
  --port "$PORT" --context 131072 --timeout 1200 --energy "$ROOT/.deps/redmetal/redlite-energy" --server-log LOG
  --json JSON --keep DIR` (`--retries` stays at its default 0, as in the recorded runs).
- A missing energy tool is compiled first (after `mkdir -p "$ROOT/.deps/redmetal"`):
  `cc -O2 -o "$ROOT/.deps/redmetal/redlite-energy" "$ROOT/scripts/dev/energy.c" -framework CoreFoundation -lIOReport`;
  a failed compile ends the script.
- When `$ROOT/.deps/llama.cpp-qwen4/build/bin/llama-server` is missing and `REDLITE_MAIN` is set, export
  `REDLITE_QWEN4_LLAMA_SERVER=$REDLITE_MAIN/.deps/llama.cpp-qwen4/build/bin/llama-server` (worktrees have no `.deps`).
- Before starting: if `curl -s -m 2 http://127.0.0.1:$PORT/health` answers at all, print
  `port PORT already answers: not starting` and exit 2. If the JSON exists, print `FILE exists: not overwriting` and
  exit 2.
- Wait for `/health` to contain `"ok"`, at most 600 s, giving up at once when the server process is gone
  (`kill -0`); on failure print `server did not start` and the last 5 lines of the server log, exit 1.
- Two lines around the run, `start` and `end`, `?` where `pmset` gives nothing:
  `== xhard TAG start 2026-12-25 10:00:00 battery 80% charger Wattage=100W commit ee851cb pid 4242` (`$$`) and the
  same with `end` and a final ` rc N`. When the checkout has modified tracked files print `warning: the checkout has changes`.
- It stops only what it started: the evaluator's process id, the launcher's and the launcher's children, never
  `pkill` by name or port. The evaluator runs in the background and the script waits for it: bash runs a trap only
  after a foreground child has returned, which here would be up to an hour after the signal.
- A lost server, in `agent_eval.py`, for the drivers `delegate`, `review` and `claude` (`pi` is unchanged):
  - before a task, `server_ok(port)` false raises `RunAbort(69, ...)`; the check comes before the energy sampler
    starts, and the driver call sits in a `try`/`finally` that calls `energy.__exit__()`;
  - after the task's result is built,
    `if not (server_ok(port) and (result["pass"] or server_answers(port)))` raises
    `RunAbort(69, "the server on port P stopped answering: TASK not recorded")`;
  - `server_answers` sends `POST /v1/chat/completions` with
    `{"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}`: True on HTTP 200,
    False on `OSError`. `/health` alone is not enough: a server out of GPU memory at load answers every request with
    an error (`docs/WHAT_DID_NOT_WORK.md`, "UD-Q6_K_XL with the MTP head"). A failed task on a server that still
    answers (a filled context, for example) is a real failure and is recorded;
  - `main` catches `RunAbort`, appends nothing, prints the message and how many tasks the file holds, returns the code.
- SIGTERM, under `if __name__ == "__main__":` only: `kill_descendants(os.getpid())`, then `sys.exit(143)`. `pi` runs
  in a process group of its own and would outlive the harness.

**Steps**

- [ ] Write `tests/test_xhard_run.py`. Its `setUp` builds a throwaway tree: a copy of the real script at
      `T/scripts/dev/xhard_run.sh`; `T/bin/redlite` (executable Python: writes its argv as JSON to `T/serve_argv.json`, starts
      a child Python HTTP server on the `--port` value that answers `GET /health` with `{"status":"ok"}`, writes the
      child's pid to `T/engine.pid`, waits for it; with `FAKE_EXIT=3` in its environment it exits 3 at once);
      `T/scripts/dev/agent_eval.py` (writes its argv to `T/eval_argv.json`, writes `[]` to the `--json` path, exits
      1; with `FAKE_SLEEP=1` it first writes its pid to `T/eval.pid` and sleeps 60); an empty executable
      `T/.deps/redmetal/redlite-energy`. Environment of each run: `REDLITE_EVAL_PORT` (a free
      port from binding port 0), `REDLITE_EVAL_OUT=T/out`, `REDLITE_EVAL_NAME=T1`, and `REDLITE_MAIN`,
      `REDLITE_EVAL_BUILD`, `REDLITE_EVAL_TASKS` removed. Run it with `["bash", script, ...]`, `timeout=60`.
- [ ] Add the six tests:

```python
# test_native_run_writes_readable_files_and_stops_both_processes      (args: native 1)
self.assertEqual(r.returncode, 1)                                   # agent_eval's own code
tag = "T1-native-unknown_high_delegate_r1"
self.assertTrue((out / f"xhard_{tag}.json").exists())
self.assertTrue((out / f"xhard_{tag}.server.log").exists())
self.assertEqual(serve_argv, ["serve", "--qwen4", "ISTA-IQ3_S", "--port", port, "--context", "131072", "--native"])
for pair in (["--suite", "xhard"], ["--thinking", "high"], ["--driver", "delegate"], ["--port", port],
             ["--context", "131072"], ["--timeout", "1200"], ["--json", str(out / f"xhard_{tag}.json")],
             ["--keep", str(out / "transcripts" / f"xhard_{tag}")]):
    self.assertEqual(eval_argv[eval_argv.index(pair[0]) + 1], pair[1])
self.assertIn(f"== xhard {tag} start", r.stdout)
self.assertIn("rc 1", r.stdout)
self.assert_dead(engine_pid)                                        # poll os.kill(pid, 0) for up to 5 s
# test_llama_run_asks_for_metrics_and_keeps_the_callers_engine_args   (args: llama 2 --engine-args --spec-draft-n-max 1)
self.assertNotIn("--native", serve_argv)
self.assertEqual(serve_argv[-4:], ["--engine-args", "--metrics", "--spec-draft-n-max", "1"])
# and with args "llama 3": serve_argv[-2:] == ["--engine-args", "--metrics"]
# test_a_port_that_already_answers_is_refused        (the test itself serves /health on the port first)
self.assertEqual(r.returncode, 2)
self.assertIn("already answers", r.stdout + r.stderr)
self.assertFalse((T / "serve_argv.json").exists())                   # and the test's server still answers
# test_an_existing_result_file_is_not_overwritten    (the JSON holds "keep" before the run)
self.assertEqual((r.returncode, json_path.read_text()), (2, "keep"))
self.assertFalse((T / "serve_argv.json").exists())
# test_a_server_that_exits_fails_fast                (FAKE_EXIT=3)
self.assertEqual(r.returncode, 1)
self.assertIn("server did not start", r.stdout + r.stderr)
self.assertFalse((T / "eval_argv.json").exists())
# test_sigterm_stops_the_evaluator_and_the_engine    (FAKE_SLEEP=1, args native 1, Popen with output to a file)
# wait up to 30 s for T/eval.pid and T/engine.pid, then p.terminate()
self.assertEqual(p.wait(timeout=20), 130)
self.assert_dead(eval_pid)
self.assert_dead(engine_pid)
```

- [ ] Run `PYTHONPATH=. python3 -m unittest tests.test_xhard_run -v`: all six fail (no script).
- [ ] Create `tests/test_agent_eval.py`, loading the script as `tests/test_polyglot_eval.py:6-9` loads its own
      (module name `agent_eval`, path `scripts/dev/agent_eval.py`, bound to `ae`). `setUp` sets `ae.SUITES["t"]` to
      tasks `a`, `b`, `c`, each `{"id": X, "prompt": "do X", "files": {"a.txt": "x\n"}, "check":
      "print('SCORE 1/1')\n"}` (removed in a cleanup). Add, and run to see them fail:

```python
# test_a_server_that_stopped_answering_records_nothing      (out = a path in a temporary directory)
argv = ["--driver", "delegate", "--qwen4", "--server-log", os.devnull, "--port", "1", "--suite", "t",
        "--json", str(out)]
failed = ("", 1, "the model request failed: 500", {})
with mock.patch.object(ae, "drive_delegate", return_value=failed) as drive:
    with mock.patch.object(ae, "server_ok", return_value=True):
        with mock.patch.object(ae, "server_answers", return_value=False):
            self.assertEqual((ae.main(argv), drive.call_count, out.exists()), (69, 1, False))
        with mock.patch.object(ae, "server_answers", return_value=True):     # a real failure is recorded
            self.assertEqual((ae.main(argv), len(json.loads(out.read_text()))), (1, 3))
    drive.reset_mock(); out.unlink()
    with mock.patch.object(ae, "server_ok", return_value=False):
        self.assertEqual((ae.main(argv), drive.call_count, out.exists()), (69, 0, False))
# test_server_answers_is_a_real_request: an http.server on port 0 that answers POST /v1/chat/completions with 200,
# then with 500
self.assertTrue(ae.server_answers(port))
self.assertFalse(ae.server_answers(port))                                   # after switching the fake to 500
```

- [ ] Make the `agent_eval.py` changes; `PYTHONPATH=. python3 -m unittest tests.test_agent_eval -v`: `OK`.
- [ ] Write the script. `#!/bin/bash`, `set -o pipefail` only. The two parts that are easy to get wrong:

```bash
# llama: --metrics into the caller's serve args, which stay in "$@" (rotated with a while loop: BSD `seq 1 0` is not empty)
if [ "$engine" = llama ]; then
  n=$#; seen=
  while [ "$n" -gt 0 ]; do
    a=$1; shift; set -- "$@" "$a"; n=$((n - 1))
    if [ "$a" = --engine-args ]; then set -- "$@" --metrics; seen=1; fi
  done
  [ -n "$seen" ] || set -- "$@" --engine-args --metrics
fi
# after `... > "$log" 2>&1 &`, srv=$! and ev=
stop() {
  if [ -n "$ev" ]; then kill "$ev" 2>/dev/null; wait "$ev" 2>/dev/null; ev=; fi
  [ -n "$srv" ] || return 0
  kids=$(pgrep -P "$srv" 2>/dev/null)
  kill $kids "$srv" 2>/dev/null
  wait "$srv" 2>/dev/null
  for i in $(seq 1 60); do
    alive=; for p in $kids; do kill -0 "$p" 2>/dev/null && alive=1; done
    [ -n "$alive" ] || break
    sleep 1
  done
  [ -z "$alive" ] || kill -9 $kids 2>/dev/null
  srv=
}
trap stop EXIT
trap 'exit 130' INT TERM
# the evaluator: in the background, then `wait`, so that a trapped signal interrupts the script at once
python3 "$ROOT/scripts/dev/agent_eval.py" ... & ev=$!
wait "$ev"; rc=$?; ev=
```

- [ ] Run the tests again: 6 tests, `OK`.
- [ ] Create `docs/REDLITE_DEV88_EVIDENCE.md`: title "dev88: the sub-agent measured", one section per package E0 to
      E5 (empty ones say "not run"), "Scope boundary" and "Entries for shared files".
- [ ] Commit: `dev88: xhard_run.sh, one full agent run per engine; a lost server records nothing`.
- [ ] Smoke on the real model, both engines, one task (a few minutes of GPU; `native` needs
      `bash scripts/build_qwen4_server.sh` first):

```bash
mkdir -p $DEV88_OUT/E0
for e in llama native; do
  REDLITE_EVAL_TASKS=stale_report REDLITE_EVAL_OUT=$DEV88_OUT/E0/smoke $GPU scripts/dev/xhard_run.sh $e 1
done > $DEV88_OUT/E0/smoke.out 2>&1
```

**Acceptance**

- `PYTHONPATH=. python3 -m unittest tests.test_xhard_run tests.test_agent_eval -v` ends `OK` with 8 tests.
- Smoke: each JSON holds one record with `completion_tokens` above 0 and a `gpu_j`; each run prints
  `1/1 tasks passed` (`stale_report` passed in all 28 recorded full runs, so a failure is worth reading); afterwards
  `curl -s -m 2 http://127.0.0.1:8091/health` prints nothing and no `llama-server` or `redlite-qwen4-server` started
  by the run is left (`pgrep -fl "port 8091"` is empty).

**Traps**

- A background job of a non-interactive shell ignores SIGINT, and the Python launcher inherits that: stop with
  SIGTERM. The launcher does not forward it to the engine: signal both.
- `$MODEL` and llama.cpp are in the main checkout only; without `REDLITE_MODELS` a worktree's launcher finds nothing.
- macOS `/bin/bash` is 3.2 and BSD `seq 1 0` prints `1 0`: hence the `while` loop.
- `gpu_job.sh` traps EXIT only: signalling it frees the lock while the job goes on, and a second Metal job can start.
  Fixed on 2026-12-26: the lock stays until the whole job has ended.

**Result page:** section "E0": the command, what it writes, the smoke's date, commit and two lines of output.
Entries for shared files: `CLAUDE.md` commands:
`scripts/dev/xhard_run.sh native|llama RUN [serve args]   # dev88: the ten xhard tasks with the worker, run through $GPU; files under $REDLITE_EVAL_OUT (.deps/eval)`;
`CHANGELOG.md`: "Added `scripts/dev/xhard_run.sh`, one command for a full agent run per engine. `agent_eval.py`
records nothing for a task whose server stopped answering (exit 69)."; `docs/ROADMAP.md`: "`scripts/dev/gpu_job.sh`
frees the lock when it is signalled while its job goes on: it needs a TERM trap that forwards the signal."

---

## E1. Delegate report and skill fixes

**Outcome:** the planner reads a short report that names every file the worker changed (committed or not), says when
it wrote no closing message and shows the commands it ran.

**Files**

- Modify `redlite/worker.py`: `read_pi_events` (line 63), `git_changes` (176, `def git_changes`), `changed_files`
  (200, `def changed_files`), `delegate` (394, `before_git, before`), `delegate_reviewed` (483,
  `for k in ("ok", "exit"`), `format_report` (489).
- Modify `integrations/claude-code/redlite-worker/SKILL.md`: line 16, the bullet at 21, the section at 68.
- Modify `scripts/dev/agent_eval.py`: `SUPERVISOR_PROMPT` (357), `drive_delegate` (386, `events = {k: report.get`),
  `drive_claude` (396; tools at 404, the event loop at 416).
- Test: `tests/test_worker.py`, `tests/test_agent_eval.py` (E0's).

**Interfaces**

- Produces in `redlite/worker.py`:
  `dirty_stats(cwd: Path, lines: list[str]) -> dict` (porcelain path to `(mtime_ns, size)` or `None`);
  `git_head(cwd: Path) -> str | None`; `EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"`;
  `file_state(cwd: Path) -> tuple[list[str] | None, dict, str | None]` (porcelain lines, stats, HEAD);
  `changed_files(cwd, before_git, before, head: str | None = None)`; the report key `commits` (`"OLD..NEW"`, only
  when HEAD moved); `capped(text: str, log: str) -> str`; `REPORT_CHARS = 2000`; `COMMANDS_KEPT = 5`; `read_pi_events`
  also returns `"closed": bool` and `"commands": [{"command": str, "status": str}]`, and so does `delegate`'s report.
- Produces in `agent_eval.py` (E2 and E3 use them): `PLANNER_TOOLS = "Bash,Read,Grep,Glob,Edit,Write"`;
  `new_planner_events() -> dict` with `planner_shell: 0, delegations: 0, redlite_commands: 0, planner_writes: [],
  planner_edits: [], saw_solutions: False`; `note_tool_use(part: dict, work: Path, events: dict) -> None`.

**Decisions**

- Changed files. Today `changed_files` (worker.py:201-203) returns `set(after_git) - set(before_git)` of porcelain
  lines, so a file already ` M` or `??` before the call has the same line after it and is lost. The files that were
  dirty before are compared by `(mtime_ns, size)` as well. Porcelain paths are relative to the repository root, not
  to `cwd`, and `-z` is needed so that names are not quoted:

```python
def git_changes(cwd):
    r = subprocess.run(["git", "-C", str(cwd), "status", "--porcelain", "-z", "--untracked-files=all"],
                       capture_output=True, encoding="utf-8", errors="replace")     # -z gives the raw bytes of a name
    if r.returncode != 0:
        return None
    fields, out = iter(r.stdout.split("\0")), []
    for f in fields:
        if f:
            out.append(f)                      # "XY path"
            if "R" in f[:2] or "C" in f[:2]:
                next(fields, None)             # -z: the old path of a rename is its own field
    return out

# dirty_stats: the root is `git -C cwd rev-parse --show-toplevel`; each path is line[3:]; a stat that fails gives None.
# changed_files, git branch:
    changed = set(after_git) - set(before_git)
    current = {line[3:]: line for line in after_git}
    for path, st in dirty_stats(cwd, before_git).items():
        if st != before.get(path):             # written again, deleted, or reverted to HEAD
            changed.add(current.get(path, f" {'M' if st else 'D'} {path}"))
    return sorted(changed)
```

  `file_state` returns `(lines, snapshot(cwd) if lines is None else dirty_stats(cwd, lines), git_head(cwd))`;
  `delegate` calls it. Every `git` call that reads names uses the same `encoding` and `errors` as above.
- Commits. A worker that commits leaves a clean tree, so HEAD is compared too. `git_head` runs
  `git -C cwd rev-parse -q --verify HEAD`: the hash on exit 0, `EMPTY_TREE` on exit 1 (no commit yet), else None (not
  a work tree). In `changed_files`, in the git branch before its `return`:

```python
    now = git_head(cwd) if head else None
    if now and now != head:
        d = subprocess.run(["git", "-C", str(cwd), "diff", "--name-status", "--no-renames", "-z", head, now], ...)
        f, seen = d.stdout.split("\0"), {line[3:] for line in changed}
        changed |= {f"{status}  {path}" for status, path in zip(f[::2], f[1::2]) if path not in seen}
```

  `delegate` sets `report["commits"] = f"{head[:7]}..{now[:7]}"` in that case, and `format_report` then adds, under
  the file list, `HEAD moved during the run: OLD..NEW`.
- Cap: `capped(text, log)` returns `text` up to 2000 characters, otherwise `text[:1400]`, a line
  `[... N characters left out: the whole text is the last assistant message in LOG ...]` (N = length - 2000), then
  `text[-600:]`. LOG is `r["logs"][-1]`, or `the run's event log` when there is none. The `--json` output keeps the
  full `final`. The cut-answer branch (last 600 characters) stays as it is.
- Closing message: `closed` is true when the **last** assistant message has a non-empty text part and no part of type
  `toolCall`. When false, and the run was not stopped by `answer cut`, the report section starts with
  `(no closing report: the run ended without a final message; the last text the model wrote follows)`, or is only
  `(no closing report: the model wrote no text)` when `final` is empty (this replaces `(no text answer)`).
  `format_report` treats a dict without the key as closed. Exit codes do not change.
- Commands: only `toolName == "bash"`. The command is `" ".join(args["command"].split())[:120]`. Status: `ok` when
  `isError` is false; `exit N` when the joined result text ends with `Command exited with code N` (pi's bash tool
  writes that); `failed` otherwise; `did not finish` for a start without an end. Keep the last 5. Retries: the last
  attempt's. Report section, after "Files changed":
  `## Last commands`, then `- STATUS: COMMAND` lines, or `(the worker ran no command)`; left out when the dict has no
  `commands` key.
- `delegate_reviewed` copies `closed`, `commands` and `commits` from the fix round, in the tuple at line 483.
- `drive_delegate` also records `closed`.
- Skill text, exact. Line 16 becomes
  `redlite delegate --cwd /path/to/project --session NAME --quiet --task-file - <<'TASK'`. The bullet at line 21
  becomes: "One task at a time: the server has one slot. A task usually takes 1 to 15 minutes, and Claude Code stops a
  foreground command after 10 minutes unless `BASH_MAX_TIMEOUT_MS` raises that: run the command in the background and
  wait to be told it has finished. Where your session has no background tasks, run it in the foreground with the
  longest tool timeout you are allowed and pass `--timeout` about a minute below it (540 for 10 minutes). Do not poll
  it with `sleep`, and do not start a second one meanwhile. `--quiet` leaves out the progress lines, which you do not
  need." Under "## After every run", as its own paragraph after the bullet list (after line 74, `check each
  acceptance criterion`), add: "The report lists the worker's last commands with their exit status: a claim that
  something passes with no such command there is unverified. `(no closing report: ...)` means the run ended without a
  final message."

- Who may edit: the skill's rule stays (the planner fixes a point the worker failed to correct twice), and the
  evaluation follows it. So the planner gets `Edit` and `Write` (`PLANNER_TOOLS` in `--tools` and `--allowedTools`),
  and its own edits are counted. New prompt, exact:

```text
You are supervising a local coding model. The task below must be done in the current
directory, and the changes are written by the local model through `redlite delegate` as your
instructions describe. You plan, write the brief, review what the worker did (read the code, run the
tests) and send corrections, at most three rounds. Only a point that the worker has failed to correct
twice may you fix yourself; say in your report that you did. Finish with a short report of the result.

The task:
---
{task}
---
```

- `note_tool_use`: `Bash` adds 1 to `planner_shell`; a command matching `redlite\s+delegate` adds 1 to `delegations`;
  containing `redlite` adds 1 to `redlite_commands`; otherwise, when it matches the write pattern of line 429 extended
  with `|\bcp\b|\bmv\b|write_text|git apply`, its first 200 characters go to `planner_writes` (a heuristic for a
  reader, not a count). `Edit` or `Write` whose `file_path`, resolved against `work`, lies inside `work.resolve()`
  appends the relative path to `planner_edits`. Any tool input whose JSON contains `agent_tasks_xhard` sets
  `saw_solutions`.

**Steps**

- [ ] Add to `tests/test_worker.py` (in `WorkerTests`), and run them to see them fail:

```python
# test_changed_files_includes_a_file_that_was_dirty_before
def git(cwd, *a):
    subprocess.run(["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True,
                   capture_output=True)
# top: git init; a.py, b.py, sub/c.py, sub/d.py contain "1\n"; add -A; commit; write "22\n" into all four;
# write "u\n" into "my file.py"
before_git, before, head = worker.file_state(top / "sub")
# a.py <- "333\n"; sub/c.py <- "1\n" (reverted); sub/d.py unlinked; "my file.py" <- "uu\n"; new.py <- "n\n"
self.assertEqual(worker.changed_files(top / "sub", before_git, before, head),
                 [" D sub/d.py", " M a.py", " M sub/c.py", "?? my file.py", "?? new.py"])

# test_changed_files_includes_what_the_worker_committed     (git init; a.py "1\n"; add -A; commit)
before_git, before, head = worker.file_state(top)
# a.py <- "22\n"; n.py <- "n\n"; add -A; commit
self.assertEqual(worker.changed_files(top, before_git, before, head), ["A  n.py", "M  a.py"])
# in a second repository with no commit yet: head == worker.EMPTY_TREE; write n.py, add, commit -> ["A  n.py"]
self.assertIn("HEAD moved during the run: aaaaaaa..bbbbbbb",
              worker.format_report({**REPORT_BASE, "final": "f", "commits": "aaaaaaa..bbbbbbb"}))

# module level, used by several tests
REPORT_BASE = {"ok": True, "exit": 0, "changed": [], "wall_s": 1, "turns": 1, "tool_calls": 0, "tool_errors": 0,
               "pi_output_tokens": 1, "thinking_chars": 0, "session": "", "stopped": "", "logs": ["/s/run.jsonl"]}

# test_the_report_is_capped_and_points_at_the_log
text = worker.format_report({**REPORT_BASE, "final": "A" * 1400 + "B" * 3000 + "C" * 600})
self.assertIn("A" * 1400 + "\n[... 3000 characters left out", text)
self.assertIn("in /s/run.jsonl ...]\n" + "C" * 600, text)
self.assertNotIn("BB", text)
self.assertIn("A" * 2000, worker.format_report({**REPORT_BASE, "final": "A" * 2000}))

# test_a_run_without_a_closing_message_is_marked
narrate = assistant({"type": "text", "text": "Now I run the tests."}, {"type": "toolCall", "name": "bash"})
r = worker.read_pi_events(narrate)
self.assertEqual((r["closed"], r["final"]), (False, "Now I run the tests."))
text = worker.format_report({**REPORT_BASE, "final": r["final"], "closed": False})
self.assertIn("(no closing report: the run ended without a final message", text)
self.assertIn("Now I run the tests.", text)
self.assertIn("the model wrote no text", worker.format_report({**REPORT_BASE, "final": "", "closed": False}))
self.assertTrue(worker.read_pi_events(narrate + "\n" + assistant({"type": "text", "text": "Done."}))["closed"])
self.assertFalse(worker.read_pi_events(assistant({"type": "thinking", "thinking": "hm"}))["closed"])

# test_the_last_commands_are_listed_with_their_exit_status
def start(i, c): return event("tool_execution_start", toolCallId=i, toolName="bash", args={"command": c})
def end(i, t, bad): return event("tool_execution_end", toolCallId=i, toolName="bash", isError=bad,
                                 result={"content": [{"type": "text", "text": t}]})
r = worker.read_pi_events("\n".join([start("1", "a"), end("1", "fine", False), start("2", "python3 t.py\necho"),
    end("2", "boom\n\nCommand exited with code 1", True), start("3", "x"), end("3", "aborted", True),
    start("4", "sleep 999")]))
self.assertEqual(r["commands"], [{"command": "a", "status": "ok"}, {"command": "python3 t.py echo", "status": "exit 1"},
                                 {"command": "x", "status": "failed"},
                                 {"command": "sleep 999", "status": "did not finish"}])
many = [x for i in range(7) for x in (start(str(i), f"c{i}"), end(str(i), "", False))]
self.assertEqual([c["command"] for c in worker.read_pi_events("\n".join(many))["commands"]], ["c2", "c3", "c4", "c5", "c6"])
self.assertIn("- exit 1: python3 t.py echo", worker.format_report({**REPORT_BASE, "final": "f", "commands": r["commands"]}))
self.assertIn("(the worker ran no command)", worker.format_report({**REPORT_BASE, "final": "f", "commands": []}))

# test_a_fix_round_brings_its_own_commands: mock.patch.object(worker, "delegate", side_effect=[first, review, fix])
# first and fix: {"ok": True, "exit": 0, "final": ..., "changed": [], "wall_s": 1, "closed": ..., "commands": [...]};
# review: {"ok": True, "final": "1. a.py: wrong", "changed": [], "wall_s": 1}
r = worker.delegate_reviewed("task", Path("."), rounds=1)
self.assertEqual((r["closed"], r["commands"]), (fix["closed"], fix["commands"]))

# test_the_skill_asks_for_quiet_and_no_sleep_polling
skill = (Path(worker.__file__).resolve().parents[1] / "integrations/claude-code/redlite-worker/SKILL.md").read_text()
skill = " ".join(skill.split())                                   # the file wraps its lines
self.assertIn("--session NAME --quiet --task-file -", skill)
self.assertIn("Do not poll it with `sleep`", skill)
self.assertIn("fix that point", skill)
```

- [ ] Add to `tests/test_agent_eval.py`:

```python
# test_the_supervisor_prompt_follows_the_skill
self.assertIn("fix yourself", ae.SUPERVISOR_PROMPT)
self.assertNotIn("never create or edit", ae.SUPERVISOR_PROMPT)
# test_the_planners_own_edits_are_counted     (work = a temporary directory)
events = ae.new_planner_events()
for name, inp in (("Bash", {"command": "./bin/redlite delegate --quiet fix it"}),
                  ("Bash", {"command": "sed -i '' s/a/b/ a.py"}),
                  ("Edit", {"file_path": str(work / "a.py")}), ("Write", {"file_path": "b.py"}),
                  ("Write", {"file_path": str(work.parent / "brief.md")}),
                  ("Read", {"file_path": "/x/scripts/dev/agent_tasks_xhard_solutions.py"})):
    ae.note_tool_use({"type": "tool_use", "name": name, "input": inp}, work, events)
self.assertEqual(events, {"planner_shell": 2, "delegations": 1, "redlite_commands": 1,
                          "planner_writes": ["sed -i '' s/a/b/ a.py"], "planner_edits": ["a.py", "b.py"],
                          "saw_solutions": True})
```

- [ ] Implement the `worker.py` changes (add `import re`); run
      `PYTHONPATH=. python3 -m unittest tests.test_worker -v`: `OK`, the old tests included.
- [ ] Edit the skill; change `SUPERVISOR_PROMPT`, add the two functions and `PLANNER_TOOLS`, use them in
      `drive_claude` (its `events` becomes `new_planner_events()`); in the `drive_claude` docstring replace "Edit and
      Write are withheld" by "the supervisor's own edits are counted", and add that sentence to the `--driver` help
      after its `claude` part (the help does not have the old phrase).
- [ ] `PYTHONPATH=. python3 -m unittest tests.test_agent_eval tests.test_worker tests.test_qwen4 -v`: `OK`.
- [ ] Commit: `dev88: delegate report lists what changed and what ran; skill and eval agree on edits`.

**Acceptance:** the last command above ends `OK`; `make test` ends `OK`.

**Traps**

- `git status --porcelain` prints root-relative paths even from a subdirectory; matching them against `snapshot()`'s
  cwd-relative keys silently finds nothing.
- `snapshot()` skips hidden directories: it cannot be the source for dirty files such as `.github/...`.
- `test_changed_files_with_and_without_git` (test_worker.py:70) passes a `snapshot()` as `before` in a git tree; it
  must keep passing unchanged.
- A hand-built report dict (several existing tests) has no `closed`, `commands` or `logs`.

**Result page:** section "E1": the five report faults and what each now does, tested without a model. Entries for
shared files: `CHANGELOG.md`: "`redlite delegate`'s report lists files that were already modified or that the worker
committed, is capped with a pointer to the event log, marks a run without a closing message and shows the last commands with their exit status.
The `redlite-worker` skill passes `--quiet` (run `redlite setup-claude-code` again to update an installed copy)."

---

## E2. A clean, restartable `claude` driver

**Outcome:** a run of the supervised arm can be trusted, interrupted and continued, and a usage limit never turns
into failed tasks.

**Files**

- Modify `scripts/dev/agent_eval.py`: `drive_claude` (396), `run_task` (443; the driver call at 471, the result dict
  at 539), `main` (560; `--driver` 580, `--supervisor-model` 586, the check at 590, `results = []` 603, the write at
  617), the module imports (298, `from redlite.worker import read_pi_events`).
- Modify `scripts/dev/xhard_report.py`: `summary`'s neighbours and `main` (55).
- Test: `tests/test_agent_eval.py`; create `tests/test_xhard_report.py`.

**Interfaces**

- Consumes: E0's `RunAbort`, `server_answers`, `main(argv)` and lost-server rule; E1's `PLANNER_TOOLS`,
  `SUPERVISOR_PROMPT`, `new_planner_events`, `note_tool_use`, `read_pi_events`' `closed`;
  `redlite.worker.kill_descendants(pid)`.
- New flags: `--claude-config DIR`, `--supervisor-effort {low,medium,high,xhigh,max}`, `--resume`.
  `--supervisor-model` loses its default.
- Produces (all in `agent_eval.py`):

```python
PLANNER_ENV_PASS = ("PATH", "HOME", "USER", "LOGNAME", "SHELL", "TMPDIR", "LANG", "LC_ALL", "TERM",
                    "CLAUDE_CODE_OAUTH_TOKEN")
def redact(text: str) -> str                # the value of CLAUDE_CODE_OAUTH_TOKEN, when set, becomes [redacted]
def planner_env(args, state_dir: Path) -> dict
def planner_command(prompt: str, args) -> list[str]
def abort_reason(ev: dict) -> tuple[int, str] | None
def usage_totals(messages: dict, result: dict | None) -> dict
def worker_record(state_dir: Path) -> dict
def drive_claude(prompts: list, work: Path, args, name: str) -> tuple   # (answer, rc, err, record keys), as
                                                                        # today; name = f"{task id}.r{run}"
def run_task(task: dict, args, run: int = 0) -> dict
```

- Keys added to a `claude` record: `planner_model`, `planner_effort`, `claude_version`, `planner_plugins` (names),
  `planner_mcp_servers` (count), `planner_skills` (count), `planner_memory` (sorted keys of `memory_paths`),
  `planner_turns`, `planner_input_tokens`, `planner_cache_write_tokens`, `planner_cache_read_tokens`,
  `planner_output_tokens`, `planner_cost_usd` (number or null), `planner_usage_partial`, `planner_api_retries`, the
  six keys of `new_planner_events()`, `worker_runs`, `worker_turns`, `worker_output_tokens`, `worker_tool_errors`,
  `worker_unclosed`, `worker_partial`, `transcript` (file name). Every record of every driver gets `driver`. The dev86 keys
  `supervisor_*` are gone (`planner_input_tokens` is uncached input only, `supervisor_input_tokens` was not).

**Decisions**

- `planner_env`: only the names of `PLANNER_ENV_PASS` that are set; `PATH` loses every entry that resolves to
  `ROOT/bin` and then gets `ROOT/bin` in front; plus `CLAUDE_CONFIG_DIR` (resolved `--claude-config`),
  `CLAUDE_CODE_DISABLE_AUTO_MEMORY=1`, `CLAUDE_CODE_DISABLE_CLAUDE_MDS=1`,
  `CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1`, `DISABLE_AUTOUPDATER=1`, `BASH_DEFAULT_TIMEOUT_MS` and
  `BASH_MAX_TIMEOUT_MS` (both `args.timeout * 1000`), `REDLITE_PORT`, `REDLITE_STATE_DIR` and
  `REDLITE_MODELS=<state_dir>/no-models` (never created). `ANTHROPIC_API_KEY` is never passed: it would change who is
  billed.
- Why `REDLITE_MODELS`: when nothing answers on the port, the planner's `redlite delegate` starts a server itself,
  with the default build and not the measured one, and leaves it running for the next tasks. With no model to find,
  that start fails at once.
- The token: the planner has a shell, and so has the worker under it, so either can print the variable. Every stdout
  line goes through `redact` before it is written or parsed, as does the stderr message; after the planner process
  has ended (also on an abort) every file under the task's state directory is rewritten through it.
- `planner_command`: `claude -p PROMPT --model ID --effort E --append-system-prompt SKILL --tools PLANNER_TOOLS
  --allowedTools Bash Read Grep Glob Edit Write --permission-mode dontAsk --strict-mcp-config --setting-sources ""
  --disable-slash-commands --no-session-persistence --output-format stream-json --verbose
  --include-partial-messages`. SKILL is the file without its front matter, as at line 400.
- Flags required with `--driver claude` (`ap.error` otherwise): `--supervisor-model` starting with `claude-` and
  containing a digit (an alias such as `sonnet` is refused), `--supervisor-effort`, `--keep`, and `--claude-config`
  naming an existing directory that is neither `~/.claude` nor the harness's own `CLAUDE_CONFIG_DIR`.
- Records of one task: `KEEP/NAME.claude.jsonl` (every stdout line, written and flushed as it arrives) and the state
  directory `KEEP/state/NAME/`, removed first if present. Both paths are resolved: the planner runs in another
  directory.
- The process: `Popen(..., stdin=DEVNULL, stdout=PIPE, stderr=<a temporary file>, text=True,
  start_new_session=True)`; a `threading.Timer(args.timeout, ...)` kills the tree. Killing the tree is
  `kill_descendants(proc.pid)` first (it needs the parent alive to find them), then `os.killpg(proc.pid, SIGKILL)`.
  A `finally` does it too when `proc.poll()` is None (E0's SIGTERM handler ends in `sys.exit`, so it runs then too),
  and cancels the timer: a `Timer` is not a daemon thread and would keep the process alive after `sys.exit`.
  A timeout gives `rc = -1`, `err = "timeout"` as today and is recorded.
- `abort_reason`, applied to every event as it arrives (kill the tree, raise `RunAbort`):
  `rate_limit_event` with `rate_limit_info.status == "rejected"` gives 75 (any other status, `allowed_warning`
  included, does not); `result` with `api_error_status == 429` or `api_error == "usage_limit_reached"` gives 75;
  any other `result` with a non-null `api_error_status` or `terminal_reason == "api_error"` gives 70. Never look at
  `result.subtype`: it says `success` on a 429. A `result` with `is_error` true that is not an abort reason gives
  `rc = rc or 1` and is recorded, as today (line 438). A 75 message ends `(resets at YYYY-MM-DD HH:MM)` when `resetsAt`
  (epoch seconds) is there.
- Also code 70: the init event's `model` differs from `--supervisor-model`; the init event lists an MCP server; the
  stream ends without a `result` event and the task did not time out (message: the exit code and the last stderr
  line).
- Usage. `messages` maps a message id to `{input_tokens, cache_creation_input_tokens, cache_read_input_tokens,
  output_tokens}`, each the maximum seen, fed by `stream_event` `message_start` (`event.message.id`,
  `event.message.usage`), `message_delta` (`event.usage`, for the id of the last `message_start`) and `assistant`
  events (`message.id`, `message.usage`; skip model `<synthetic>`). `usage_totals`: with a `result` that has
  `modelUsage`, sum `inputTokens`, `cacheCreationInputTokens`, `cacheReadInputTokens`, `outputTokens` over its
  models (else `result.usage`), cost `total_cost_usd`, partial false. Without a `result`: sum `messages`, cost None,
  partial true. It returns the six `planner_*` usage keys.
- `planner_turns` is `result.num_turns` (0 without one); `planner_api_retries` counts `system` events of subtype
  `api_retry`; `answer` is `result.result`.
- `worker_record`: `read_pi_events` over `state_dir/delegate-logs/*.jsonl`; `worker_runs` is the number of files,
  `worker_unclosed` the number with `closed` false, the other three are sums.
- `worker_partial` (set by `drive_claude`): the task timed out, or `worker_runs < delegations`. `redlite delegate`
  writes its log only when `pi` has returned, so a run killed in progress leaves none and the `worker_*` counts miss
  it. The local tokens of the supervised arm are therefore read from `completion_tokens` (the server's `/metrics`).
- `main`: an existing `--json` without `--resume` is `ap.error("FILE exists: --resume continues it")`, for every
  driver. With `--resume` load it (a missing file starts empty), refuse it (`ap.error`) when a record's `(driver, planner_model, planner_effort)`
  differs from this call's (a missing key compares as None), skip `(id, run)` pairs present and append. Write to `FILE.tmp`, then `os.replace`.
- On a `RunAbort` with code 75 and `--json`, `main` also appends `TASK run R: MESSAGE` to the marker `FILE.limit`
  (the rest is E0's rule: nothing appended, the message, the code). A later `--resume` does not remove the marker.
- The `--qwen4` requirement stays for `claude`. The problem text at line 509 says `claude exit N` instead of
  `pi exit N` for this driver.
- `xhard_report.py` (each cell of a run is the sum over that run's tasks): a file `F` for which `F.limit` exists is left out, with the line
  `not aggregated (a usage limit stopped this run): NAME` on stderr. A third table is printed only when some record
  has `planner_output_tokens`, one row per (name, effort, driver), values per run joined by `, `, `-` for a run
  without planner keys:
  `| file | effort | driver | planner model, effort, claude | passed per run | input K | cache write K | cache read K | output K | cost USD | planner edits | partial |`.
  Tokens `%.1f` of thousands, cost `%.2f` over the non-null values with `>= ` in front when a record of that run has
  partial usage (a timed-out task has no cost, and those are the longest ones), edits the number of paths, partial the
  number of records with partial usage; the fourth column lists the distinct values.
- In the summary table that is already there, "GPU kJ" (line 31, `kj.append`) is `-` for a run none of whose records
  has `gpu_j`.

**Steps**

- [ ] Add the harness to `tests/test_agent_eval.py`, in a test class of its own that inherits E0's `setUp` (suite
      `t`). It adds a temporary tree with `bin/claude` (below, mode 755), `config/`, `keep/`; `PATH` with `bin` in
      front; `server_ok` and `server_answers` patched to return True. A helper `run(*extra, drop=())` calls
      `ae.main` with `["--driver", "claude", "--qwen4", "--server-log", os.devnull, "--port", "1", "--suite", "t",
      "--supervisor-model", "claude-test-1", "--supervisor-effort", "high", "--claude-config", config, "--keep", keep,
      "--json", out]` minus each flag of `drop` with its value (`--qwen4` has none), plus `extra`; it captures stdout and stderr and returns
      the code, the records (`[]` when the file does not exist) and that text.

```python
FAKE_CLAUDE = r'''#!/usr/bin/env python3
import json, os, subprocess, sys, time
from pathlib import Path
here = Path(__file__).resolve().parent
calls = here / "calls.jsonl"
n = len(calls.read_text().splitlines()) if calls.exists() else 0
with open(calls, "a") as f:
    f.write(json.dumps({"argv": sys.argv[1:], "env": dict(os.environ), "cwd": os.getcwd()}) + "\n")
for line in (here / f"stream{n}.jsonl").read_text().splitlines():
    op = json.loads(line)
    if "do_sleep" in op:
        time.sleep(op["do_sleep"])
    elif "do_write" in op:
        p = Path(os.path.expandvars(op["do_write"])); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(os.path.expandvars(op["text"]))
    elif "do_echo" in op:
        print(os.path.expandvars(json.dumps(op["do_echo"])), flush=True)
    elif "do_spawn" in op:
        c = subprocess.Popen(["sleep", "60"], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        (here / "grandchild.pid").write_text(str(c.pid))
    else:
        print(line, flush=True)
'''
```

      The stream lines the tests reuse (the three limit lines have the shape of dev86's recorded invalid run):

```json
{"type":"system","subtype":"init","claude_code_version":"0.0.0-test","model":"claude-test-1","mcp_servers":[],"skills":[],"plugins":[{"name":"p"}],"memory_paths":{}}
{"type":"stream_event","event":{"type":"message_start","message":{"id":"m1","usage":{"input_tokens":7,"cache_creation_input_tokens":100,"cache_read_input_tokens":1000,"output_tokens":1}}}}
{"type":"stream_event","event":{"type":"message_delta","usage":{"output_tokens":40}}}
{"type":"result","subtype":"success","is_error":false,"num_turns":3,"result":"done","total_cost_usd":0.25,"usage":{"input_tokens":1,"output_tokens":1},"modelUsage":{"claude-test-1":{"inputTokens":9,"cacheCreationInputTokens":200,"cacheReadInputTokens":3000,"outputTokens":500}}}
{"type":"rate_limit_event","rate_limit_info":{"status":"rejected","resetsAt":1797690000}}
{"type":"assistant","error":"rate_limit","message":{"id":"m2","model":"<synthetic>","content":[{"type":"text","text":"limit"}],"usage":{"input_tokens":0,"output_tokens":0}}}
{"type":"result","subtype":"success","is_error":true,"api_error_status":429,"api_error":"usage_limit_reached","terminal_reason":"api_error","num_turns":1,"result":"limit","total_cost_usd":0,"usage":{},"modelUsage":{}}
```

      Below, INIT, START, DELTA, OK_RESULT, REJECTED, SYNTHETIC, LIMIT_RESULT are these seven lines in order.

- [ ] Add the tests and run them to see them fail:

```python
# test_the_planner_gets_only_the_whitelisted_environment
# os.environ patched with CLAUDECODE=1, CLAUDE_EFFORT=low, ANTHROPIC_BASE_URL=http://x, ANTHROPIC_API_KEY=fake-key,
# CLAUDE_CODE_OAUTH_TOKEN=fake-token-123, REDLITE_UNRELATED=1; --tasks a
# stream0 = INIT,
#   {"do_echo":{"type":"user","message":{"content":[{"type":"tool_result","content":"$CLAUDE_CODE_OAUTH_TOKEN"}]}}},
#   {"do_write":"$REDLITE_STATE_DIR/delegate-logs/r.jsonl","text":"$CLAUDE_CODE_OAUTH_TOKEN"}, OK_RESULT
env, argv = calls[0]["env"], calls[0]["argv"]
for k in ("CLAUDECODE", "CLAUDE_EFFORT", "ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "REDLITE_UNRELATED"):
    self.assertNotIn(k, env)
self.assertEqual(env["CLAUDE_CONFIG_DIR"], str(config.resolve()))
self.assertEqual(env["REDLITE_STATE_DIR"], str(keep.resolve() / "state" / "a.r0"))
self.assertEqual(env["CLAUDE_CODE_OAUTH_TOKEN"], "fake-token-123")
for k in ("CLAUDE_CODE_DISABLE_AUTO_MEMORY", "CLAUDE_CODE_DISABLE_CLAUDE_MDS",
          "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"):
    self.assertEqual(env[k], "1")
self.assertEqual((env["BASH_DEFAULT_TIMEOUT_MS"], env["BASH_MAX_TIMEOUT_MS"]), ("900000", "900000"))  # --timeout 900
self.assertEqual(env["REDLITE_MODELS"], str(keep.resolve() / "state" / "a.r0" / "no-models"))
self.assertFalse(Path(env["REDLITE_MODELS"]).exists())
self.assertEqual(env["PATH"].split(os.pathsep)[0], str(ae.ROOT / "bin"))
for flag, value in (("--model", "claude-test-1"), ("--effort", "high"), ("--tools", ae.PLANNER_TOOLS),
                    ("--permission-mode", "dontAsk"), ("--setting-sources", "")):
    self.assertEqual(argv[argv.index(flag) + 1], value)
for flag in ("--strict-mcp-config", "--include-partial-messages", "--append-system-prompt"):
    self.assertIn(flag, argv)
written = out.read_text() + "".join(p.read_text() for p in keep.rglob("*") if p.is_file()) + stdout
self.assertNotIn("fake-token-123", written)
self.assertIn("[redacted]", (keep / "a.r0.claude.jsonl").read_text())

# test_planner_usage_and_worker_runs_are_recorded     (--tasks a)
# stream0 = INIT, START, DELTA,
#   {"type":"assistant","message":{"id":"m1","content":[{"type":"tool_use","name":"Bash","input":{"command":"redlite delegate --quiet x"}},
#                                                      {"type":"tool_use","name":"Edit","input":{"file_path":"a.txt"}}]}},
#   {"do_write":"$REDLITE_STATE_DIR/delegate-logs/r.jsonl","text":"<one pi message_end line, output 11, one text part>"},
#   OK_RESULT
r = records[0]
self.assertEqual((r["driver"], r["pass"], r["delegations"], r["planner_edits"]), ("claude", True, 1, ["a.txt"]))
self.assertEqual((r["planner_input_tokens"], r["planner_cache_write_tokens"], r["planner_cache_read_tokens"],
                  r["planner_output_tokens"], r["planner_cost_usd"], r["planner_usage_partial"], r["planner_turns"]),
                 (9, 200, 3000, 500, 0.25, False, 3))
self.assertEqual((r["worker_runs"], r["worker_output_tokens"], r["worker_unclosed"], r["worker_partial"]),
                 (1, 11, 0, False))
self.assertEqual((r["planner_model"], r["planner_effort"], r["claude_version"]), ("claude-test-1", "high", "0.0.0-test"))
self.assertTrue((keep / "a.r0.claude.jsonl").read_text().startswith('{"type":"system"'))

# test_usage_without_a_result_event_is_summed_and_marked_partial      (pure)
m = {"m1": {"input_tokens": 7, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 1000, "output_tokens": 40},
     "m2": {"input_tokens": 1, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 2}}
self.assertEqual(ae.usage_totals(m, None), {"planner_input_tokens": 8, "planner_cache_write_tokens": 100,
    "planner_cache_read_tokens": 1000, "planner_output_tokens": 42, "planner_cost_usd": None,
    "planner_usage_partial": True})

# test_a_usage_limit_aborts_with_75_and_records_nothing_for_the_task
# stream0 = INIT, OK_RESULT; stream1 = INIT, REJECTED, SYNTHETIC, LIMIT_RESULT
self.assertEqual(code, 75)
self.assertEqual([r["id"] for r in records], ["a"])
self.assertEqual(len(calls), 2)                                   # c never started
self.assertIn("b run 0", Path(str(out) + ".limit").read_text())
# either signal is enough:
self.assertEqual(ae.abort_reason(json.loads(REJECTED))[0], 75)
self.assertEqual(ae.abort_reason(json.loads(LIMIT_RESULT))[0], 75)
# and the rejection alone stops a hanging planner at once: stream = INIT, REJECTED, {"do_sleep":60} -> 75 in < 20 s

# test_a_warning_is_not_a_usage_limit
for status in ("allowed", "allowed_warning"):
    self.assertIsNone(ae.abort_reason({"type": "rate_limit_event", "rate_limit_info": {"status": status}}))

# test_another_api_error_records_nothing    (--tasks a; stream0 = INIT, LIMIT_RESULT with 401 and "authentication_failed")
self.assertEqual((code, records, Path(str(out) + ".limit").exists()), (70, [], False))
# the same code 70 and no record for: an init line with model "claude-other-2"; a stream holding only INIT

# test_resume_skips_done_tasks_and_an_existing_json_is_refused
# first call: as the usage-limit test (one record). Then:
before = out.read_text()
with self.assertRaises(SystemExit) as e: run()                      # no --resume
self.assertEqual((e.exception.code, out.read_text()), (2, before))
# stream2, stream3 = INIT, OK_RESULT
code, records = run("--resume")
self.assertEqual((code, [r["id"] for r in records], len(calls)), (0, ["a", "b", "c"], 4))
with self.assertRaises(SystemExit): run("--resume", "--supervisor-effort", "low")

# test_a_timeout_kills_the_group_and_keeps_usage     (--tasks a --timeout 3)
# stream0 = INIT, START, DELTA, {"do_spawn":1}, {"do_sleep":60}
r = records[0]
self.assertEqual(r["problems"], ["timed out"])
self.assertEqual((r["planner_input_tokens"], r["planner_output_tokens"], r["planner_usage_partial"]), (7, 40, True))
self.assertTrue(r["worker_partial"])
self.assert_dead(int((bin_dir / "grandchild.pid").read_text()))      # poll os.kill(pid, 0) for up to 5 s

# test_the_planner_flags_are_required: each of these exits 2 with no call of the fake:
# run(drop=("--supervisor-model",)), run("--supervisor-model", "sonnet"), run(drop=("--supervisor-effort",)),
# run(drop=("--keep",)), and (HOME patched to a temporary directory that holds .claude/) run("--claude-config", that)
# The message for absent flags lists all of them: "--driver claude needs: --supervisor-model, --supervisor-effort,
# --keep, --claude-config" (only the absent ones); for an alias:
# "--supervisor-model needs a full model id (claude-...), not 'sonnet'"
```

- [ ] Create `tests/test_xhard_report.py` (load `scripts/dev/xhard_report.py` as `xr`, same way):

```python
# test_planner_columns: file xhard_e4-abc_high_claude_r1.json with two records; both have planner_model
# "claude-test-1", planner_effort "high", claude_version "1.0"
#   a: pass, wall_s 10, input 1500, write 20000, read 100000, output 4000, cost 0.12, partial False, edits ["x.py"]
#   b: fail, wall_s 20, input 500, write 0, read 0, output 1000, cost None, partial True, edits []
self.assertIn("| e4-abc | high | claude | claude-test-1, high, 1.0 | 1/2 | 2.0 | 20.0 | 100.0 | 5.0 | >= 0.12 | 1 | 1 |",
              output)
self.assertRegex(output, r"\| e4-abc \| high \| claude \| 1/2 \|[^\n]*\| - \| none \|")     # no gpu_j: GPU kJ is -
# and records without planner keys print no "input K" anywhere
# test_a_run_stopped_by_a_usage_limit_is_not_aggregated: the same file plus xhard_e4-abc_high_claude_r2.json and its
# ".limit" marker -> "1/2, 1/2" appears nowhere in the output, stderr names r2
# test_the_file_names_of_the_runner_and_of_every_driver_parse
for stem, key in (("xhard_ISTA-IQ3_S-native-ee851cb_high_delegate_r1", ("ISTA-IQ3_S-native-ee851cb", "high", "delegate")),
                  ("xhard_e4-ee851cb_high_alone_r2", ("e4-ee851cb", "high", "alone")),
                  ("xhard_e4-ee851cb_high_claude_r3", ("e4-ee851cb", "high", "claude"))):
    ...  # write "[]" to tmp/stem.json; xr.parse(path)[0] == key and [1] == int(stem[-1])
```

- [ ] Implement `redact`, `planner_env`, `planner_command`, `abort_reason`, `usage_totals`, `worker_record`;
      rewrite `drive_claude` on them.
- [ ] Change `run_task` (pass `run`, the name `f"{task['id']}.r{run}"`, add `driver`) and `main` (flags, resume,
      the limit marker, atomic write). Update the `--driver` help and the module docstring.
- [ ] `PYTHONPATH=. python3 -m unittest tests.test_agent_eval -v`: `OK`.
- [ ] Add the planner table and the marker rule to `xhard_report.py`;
      `PYTHONPATH=. python3 -m unittest tests.test_xhard_report -v`: `OK`.
- [ ] `python3 scripts/dev/xhard_report.py $REDLITE_MAIN/.deps/weekend/xhard_*delegate*.json` still prints its two
      tables as before.
- [ ] Commit: `dev88: a clean, restartable claude driver for the agent suite`.

**Acceptance:** both test modules end `OK`; `make test` ends `OK`;
`python3 scripts/dev/agent_eval.py --driver claude --qwen4 --server-log /dev/null` exits 2 naming the missing flags
and starts nothing.

**Traps**

- The dev86 run whose account hit a limit recorded ten failed tasks in under 2 s each
  (`docs/REDLITE_DEV86_SUBAGENT.md` section 7); its `result` said `subtype: success`.
- The `output_tokens` of `assistant` events are partial: in the recorded transcript of one dev86 supervised task they
  summed to 592 where the result said 4,742. Input and cache counts match. Hence `--include-partial-messages`.
- `subprocess.run(timeout=...)` (today, line 408) kills `claude` only; `pi` leads its own group and keeps the
  server's one slot busy. Even after a kill the server may finish the answer it was writing: the next task waits.
- A relative `REDLITE_STATE_DIR` would be created inside the task's temporary directory and lost with it.
- The evaluation raises Claude Code's Bash limit from 10 minutes to the task limit and turns background tasks off; a
  user's Claude Code has neither setting. Say so wherever the supervised arm is reported.
- `redlite.worker.STATE_DIR` is read at import, so the environment variable works for the planner's `redlite`
  process, not for the `delegate` driver inside the harness.
- `Popen` finds `claude` on the `PATH` of the `env` it is given: the tests rely on that.

**Result page:** section "E2": the isolation list, the abort rules, what a record holds; "tested with a fake
`claude`", nothing measured. Entries for shared files: `CLAUDE.md`:
`python3 scripts/dev/agent_eval.py --qwen4 --driver claude --supervisor-model ID --supervisor-effort E --claude-config DIR --keep DIR [--resume] ...   # dev88: isolated planner; exit 75 on a usage limit`;
`CHANGELOG.md`: "`agent_eval.py`'s `claude` driver runs in an isolated environment with a pinned model and effort,
records the planner's usage and the worker's runs, aborts on a usage limit and resumes."  The result page also says
that the Bash tool limit is raised to the task limit and background tasks are off, unlike a default Claude Code.

---

## E3. Driver `alone`: the planner without the worker

**Outcome:** the same planner, model and limits can be run on a task by itself.

**Files**

- Modify `scripts/dev/agent_eval.py` (after E2): `planner_env`, `planner_command`, `drive_claude`, `run_task`, `main`
  (`--driver` choices, search `choices=["pi", "delegate", "review", "claude"]`).
- Test: `tests/test_agent_eval.py`.

**Interfaces**

- Consumes E2. Produces `--driver alone`, `ALONE_PROMPT`, and `alone: bool = False` as the last parameter of
  `planner_env`, `planner_command` and `drive_claude`.

**Decisions**

- The same as `claude` in every flag, model, effort, tool list, environment, limit, record and abort rule, except:
  no `--append-system-prompt` (no skill); `PATH` keeps `ROOT/bin` out and `REDLITE_PORT` is not set
  (`REDLITE_MODELS` stays, so an installed `redlite` cannot start a server); no server check, before or after;
  no `--qwen4` requirement (run it with `--server-log /dev/null`); no `worker_*` keys.
- `ALONE_PROMPT`, exact:

```text
The task below must be done in the current directory. Finish with a short report of the result.

The task:
---
{task}
---
```

- A record with `redlite_commands` above 0 means the planner reached the local model: the runbook rejects it.

**Steps**

- [ ] Add and run (fails):

```python
# test_alone_has_no_skill_no_repo_bin_and_needs_no_server
# server_ok patched to False; PATH given to the harness starts with str(ae.ROOT / "bin"); stream0 = INIT, OK_RESULT
# code, records, _ = run("--driver", "alone", "--tasks", "a", drop=("--qwen4",))
argv, env = calls[0]["argv"], calls[0]["env"]
self.assertEqual(code, 0)
self.assertNotIn("--append-system-prompt", argv)
self.assertNotIn("redlite", argv[argv.index("-p") + 1])
self.assertNotIn(str(ae.ROOT / "bin"), env["PATH"].split(os.pathsep))
self.assertNotIn("REDLITE_PORT", env)
for flag, value in (("--model", "claude-test-1"), ("--effort", "high"), ("--tools", ae.PLANNER_TOOLS)):
    self.assertEqual(argv[argv.index(flag) + 1], value)
self.assertEqual((records[0]["driver"], records[0]["redlite_commands"]), ("alone", 0))
self.assertNotIn("worker_runs", records[0])
# test_sigterm_kills_the_planner_tree
# Popen([sys.executable, ae.__file__, "--driver", "alone", "--suite", "xhard", "--tasks", "stale_report",
#        "--server-log", os.devnull, "--port", "1", the four planner flags of the helper, "--json", out]) with the fake
# on PATH; stream0 = INIT, {"do_spawn":1}, {"do_sleep":60}; wait up to 30 s for grandchild.pid, then p.terminate()
self.assertEqual(p.wait(timeout=20), 143)
self.assert_dead(int((bin_dir / "grandchild.pid").read_text()))
```

- [ ] Implement (the required-flags rule of E2 applies to `alone` too); add `alone` to the choices and its help:
      "the planner alone, without the skill and without `redlite` on PATH".
- [ ] `PYTHONPATH=. python3 -m unittest tests.test_agent_eval tests.test_xhard_report -v`: `OK`.
- [ ] `make test` and `ruff check redlite tests --select E9,F63,F7,F82`; commit:
      `dev88: driver alone, the planner without the worker`.

**Acceptance:** the commands above end `OK`.

**Traps:** an installed `redlite` elsewhere on `PATH` (for example a Homebrew copy) stays reachable; that is what
`redlite_commands` is for. `saw_solutions` can be set here too: the tools are not confined to the task directory.

**Result page:** section "E3": what differs between the two planner arms (skill text, prompt wording, `PATH`); the
skill text is part of the product and its tokens are counted. Entries for shared files: `CHANGELOG.md`: "`agent_eval.py
--driver alone` runs the planner without the worker."

---

## E4. The three-arm measurement (runbook)

**Outcome:** a table of tasks passed, planner tokens, wall time and energy for planner alone, planner plus worker and
worker alone, with the claim written before the runs.

It starts only when the owner has given: a planner model id (`PLANNER_MODEL`), an effort (`PLANNER_EFFORT`) and a
prepared configuration directory (`PLANNER_CONFIG`; either logged in once by the owner, or with
`CLAUDE_CODE_OAUTH_TOKEN` set by the owner in the shell that starts the run). Without all three: report `blocked`.
The planner runs a shell with no confinement on this Mac: the owner starts the run or approves it.

**The saving may be zero.** On the three supervised tasks of 2026-12-19
(`benchmarks/m4max-dev86-qwen4-xhard-settings.json`, run `high_claude_3tasks`) the planner wrote 4,742, 15,249 and
3,707 output tokens; the reference solutions of those tasks are 19,840, 18,882 and 5,662 characters, roughly 5,000,
4,700 and 1,400 tokens (an estimate at four characters per token). No planner-alone run exists.

**Arms** (driver names are the file names' third field): `alone` (E3), `claude` (E2, planner plus worker), `delegate`
(worker alone, `--thinking high --retries 1`, the retries the planner's `redlite delegate` has by default). Worker:
ISTA-DASLab IQ3_S, llama.cpp (the default engine), context 131072. Ten tasks, three runs per arm, arms interleaved
task by task, 1200 s per task, one frozen commit, one Claude Code version.

**Files:** create `$DEV88_OUT/E4/arms.sh`, `benchmarks/m4max-dev88-qwen4-xhard-arms.json`; append to
`docs/REDLITE_DEV88_EVIDENCE.md`.

**Interfaces:** consumes E2's flags and records and E3's driver.

**Decisions**

- The claim, copied into the result page under "E4, claim" and committed **before** the first run:

  > Written before the runs, DATE. For the ten xhard tasks, three runs per arm, on one Apple M4 Max 48 GiB, planner
  > model MODEL at effort EFFORT: planner tokens (uncached input, cache write, cache read, output, list-price cost),
  > wall time and local GPU energy are reported per arm as measured, with no prediction of their direction; the
  > saving of planner tokens may be zero or negative. Tasks passed supports one statement only: whether an arm with
  > the worker passes not worse than the planner alone by two tasks. It does if its mean tasks passed per run is
  > less than 2 below the planner-alone mean. 28 earlier full runs of the worker average 8.1 of 10, and runs of one
  > configuration differ by a standard deviation of about 1.25 tasks. This rule compares two means of three runs and
  > is not a statistical bound: with that spread (the planner's own is unknown), an arm truly two tasks worse would
  > still meet it about half the time, and one truly three worse about one time in six. The statement is never
  > written without both means, "over three runs each" and "an arm truly two tasks worse would meet this rule half
  > the time".

  The 28 runs and the 1.25 are section 1 of `REDLITE_DEV88_PLAN.md` (computed 2026-12-24 from the result files
  behind `docs/REDLITE_DEV86_SUBAGENT.md` sections 8 to 10 and the dev87 records; the 1.25 is pooled within a
  configuration). The half and the one in six follow from 1.25 times the square root of 2/3, about 1.02 tasks of
  standard error on the difference of the two means.
- Arm order rotates with the round, so that no arm always runs on a warm GPU after the same neighbour: round 1
  `alone claude delegate`, round 2 `claude delegate alone`, round 3 `delegate alone claude`.
- File names: the effort field is `PLANNER_EFFORT` for `alone` (no local model runs) and `high`, the worker's level,
  for `claude` and `delegate`.
- Battery: a round is about two hours of generation and the lock looks at the battery once, so the script looks
  before every task and waits below 50 % until 70 % (`docs/WHAT_DID_NOT_WORK.md`: on a 100 W charger one run lost 17
  points in 56 minutes).
- A run that hits a usage limit is not aggregated. The script stops (exit 75) and E2 leaves the `.limit` marker; move
  the three JSON files of that round and the marker to `$DEV88_OUT/E4/aborted/` and run the round again under the
  next unused number, after the limit of the planner's account has reset.
- `--resume` is for other interruptions (a reboot, exit 1, 69 or 70 once the cause is fixed): run the same round
  again. A resumed round is listed in the result page as not fully interleaved.
- One lock job per round. To stop one: `kill <pid of its start line>`.

**Steps**

- [ ] Check: E0 to E3 merged or on `dev88/eval`; `git status --porcelain --untracked-files=no` empty;
      `python3 scripts/dev/agent_tasks_xhard.py --selftest` ends `SELFTEST OK`; `pi --version` and
      `claude --version` print (write both down).
- [ ] Write `$DEV88_OUT/E4/arms.sh`:

```bash
#!/bin/bash
# arms.sh ROUND...: a round is the ten xhard tasks through the three arms, interleaved task by task. Run from the
# checkout under measurement, through $GPU. Needs PLANNER_MODEL PLANNER_EFFORT PLANNER_CONFIG REDLITE_MAIN DEV88_OUT.
# For the smoke: E4_TASKS (default all ten) and E4_DIR (default $DEV88_OUT/E4).
export REDLITE_MODELS="${REDLITE_MODELS:-$REDLITE_MAIN/models}"
export REDLITE_QWEN4_LLAMA_SERVER="${REDLITE_QWEN4_LLAMA_SERVER:-$REDLITE_MAIN/.deps/llama.cpp-qwen4/build/bin/llama-server}"
O=${E4_DIR:-$DEV88_OUT/E4}; mkdir -p "$O"; commit=$(git rev-parse --short HEAD); log=$O/server_$commit.log
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "the checkout has changes"; exit 2; }
curl -s -m 2 http://127.0.0.1:8091/health >/dev/null && { echo "port 8091 already answers"; exit 2; }
[ -x .deps/redmetal/redlite-energy ] || { mkdir -p .deps/redmetal &&
  cc -O2 -o .deps/redmetal/redlite-energy scripts/dev/energy.c -framework CoreFoundation -lIOReport; } || exit 2
batt() { pmset -g batt 2>/dev/null | grep -o '[0-9]*%' | head -1 | tr -d '%'; }
note() { echo "== $(date '+%F %T') battery $(batt)% $(pmset -g ac | grep -i wattage) $commit $*"; }
charge() {
  b=$(batt); [ -n "$b" ] && [ "$b" -lt 50 ] || return 0
  note "waiting for the battery"
  while b=$(batt); [ -n "$b" ] && [ "$b" -lt 70 ]; do sleep 60; done
}
./bin/redlite serve --qwen4 ISTA-IQ3_S --port 8091 --context 131072 --engine-args --metrics >> "$log" 2>&1 &
srv=$!; ev=
# here: E0's stop() function, copied unchanged (it ends the running evaluator first, then the server and its engine)
trap stop EXIT; trap 'exit 130' INT TERM
for i in $(seq 1 600); do curl -s -m 2 http://127.0.0.1:8091/health | grep -q '"ok"' && break; sleep 1; done
curl -s -m 2 http://127.0.0.1:8091/health | grep -q '"ok"' || { echo "server did not start"; tail -5 "$log"; exit 1; }
tasks=$E4_TASKS
[ -n "$tasks" ] || tasks=$(python3 -c "import sys; sys.path.insert(0,'scripts/dev'); from agent_tasks_xhard import XHARD_TASKS as T; print(*[t['id'] for t in T])")
planner=(--supervisor-model "$PLANNER_MODEL" --supervisor-effort "$PLANNER_EFFORT" --claude-config "$PLANNER_CONFIG")
local_gpu=(--qwen4 --server-log "$log" --energy .deps/redmetal/redlite-energy)
note "start, $(claude --version), pid $$"
for run in "$@"; do
  case $(( (run + 2) % 3 )) in
    0) arms="alone claude delegate" ;;
    1) arms="claude delegate alone" ;;
    2) arms="delegate alone claude" ;;
  esac
  for task in $tasks; do
    for arm in $arms; do
      charge
      effort=high; [ "$arm" = alone ] && effort=$PLANNER_EFFORT
      json=$O/xhard_e4-${commit}_${effort}_${arm}_r$run.json
      a=(python3 scripts/dev/agent_eval.py --suite xhard --tasks "$task" --driver "$arm" --port 8091 --context 131072
         --timeout 1200 --resume --json "$json" --keep "$O/transcripts/${arm}_r$run")
      note "$arm round $run task $task"
      case $arm in
        alone)    "${a[@]}" "${planner[@]}" --server-log /dev/null & ;;
        claude)   "${a[@]}" "${planner[@]}" "${local_gpu[@]}" & ;;
        delegate) "${a[@]}" "${local_gpu[@]}" --thinking high --retries 1 & ;;
      esac
      ev=$!; wait "$ev"; rc=$?; ev=
      { [ $rc -le 1 ] && grep -qs "\"id\": \"$task\"" "$json"; } ||
        { note "stopped at $arm round $run task $task: exit $rc"; [ $rc -gt 1 ] || rc=1; exit $rc; }
    done
  done
done
note "end"
```

- [ ] Smoke, from the root of the branch's clean checkout: a short and a long task through every arm.
      `E4_TASKS="stale_report refactor_split" E4_DIR=$DEV88_OUT/E4/smoke $GPU bash $DEV88_OUT/E4/arms.sh 0`.
      Read the records: `planner_model` is `PLANNER_MODEL`, `planner_mcp_servers` 0, `planner_skills` 0,
      `redlite_commands` 0 for `alone`, `delegations` at least 1 for `claude`. Note `planner_memory` and
      `planner_plugins` in the result page; if the transcript's init event shows auto memory of a directory that is
      not under `PLANNER_CONFIG`, stop and report. Smoke records are not aggregated.
- [ ] Ask the owner to confirm that one round (twenty planner tasks) fits the planner's account in one go; write no
      figure about it anywhere. A round that cannot fit is discarded every time it is tried: then report `blocked`.
- [ ] Write the claim with its date, model and effort into the result page; commit `dev88: E4 claim before the runs`
      (on `dev88/eval`, or on the branch the integrator names if that one is merged). That commit is the frozen one:
      `git worktree add --detach $DEV88_OUT/E4/checkout HEAD`. The rounds run from there and nobody edits it.
- [ ] Run each round in the background:
      `cd $DEV88_OUT/E4/checkout && $GPU bash $DEV88_OUT/E4/arms.sh 1 >> $DEV88_OUT/E4/arms.out 2>&1`, then 2, then 3.
      A worker-alone run of ten tasks took 55 to 81 minutes (`docs/REDLITE_DEV87_ENGINES.md`); the planner arms are
      not measured.
- [ ] After each round, check the files:

```bash
python3 - $DEV88_OUT/E4/xhard_e4-*.json <<'EOF'
import json, sys
for f in sys.argv[1:]:
    d = json.load(open(f))
    print(f.rsplit("/", 1)[-1], len(d), {r.get("claude_version") for r in d}, {r.get("planner_model") for r in d},
          "solutions:", sum(bool(r.get("saw_solutions")) for r in d),
          "alone used redlite:", sum(r.get("redlite_commands", 0) for r in d if r["driver"] == "alone"),
          "no delegation:", sum(r.get("delegations") == 0 for r in d if r["driver"] == "claude"))
EOF
```

      Every file holds 10 records, one Claude Code version and one model; `solutions:` and `alone used redlite:` are
      0 (otherwise the round is not aggregated: set it aside and report). A supervised task without a delegation is
      reported and kept.
- [ ] `python3 scripts/dev/xhard_report.py $DEV88_OUT/E4/xhard_e4-*.json > $DEV88_OUT/E4/tables.md`.
- [ ] Write the record and the result section; commit `dev88: E4, the three arms measured` (same branch as the claim).
      Record keys: `id`, `machine`, `macos`, `date`, `commit`, `claude_version`, `pi_version`, `planner_model`,
      `planner_effort`, `engine`, `model_file`, `command`, `claim`, `runs` (per arm and round: result file name,
      tasks passed, hidden tests, wall, planner tokens and cost, GPU kJ) and `aborted` (round, reason).

**Acceptance:** nine files of ten records each, passing the check above; `xhard_report.py` prints the three tables
with no "not aggregated" line.

**Measurement:** the protocol is the arms, the script and the checks above. Report per arm, over three runs: tasks
passed per run and mean; hidden tests; wall time; planner input, cache write, cache read, output tokens and cost;
planner edits; local GPU kJ (none for `alone`: nothing runs locally, and the cloud side's energy is unknown). Tokens,
time and energy are per-arm sums and medians of the runs; no direction is claimed for them beyond what was measured.
Cost is compared between `alone` and `claude` only over the tasks whose usage is complete (`planner_usage_partial`
false) in both. A failure at the time limit with every hidden test passing is counted apart from a failed test.

**Traps**

- One run is worth about two tasks either way: no sentence from a single run or a single task.
- A planner arm's `total_cost_usd` is a list price, not what the account paid.
- Wall time of `claude` and `delegate` contains local decode; `alone` has none. Say so next to the table.
- `xhard_report.py` prints the file's effort field: for `claude` it is the worker's level, the planner's is in the
  planner column.

**Result page:** "E4": claim (already there), date, commit, Claude Code and pi versions, model and effort, engine and
file, the tables, the decision rule applied, what was aborted, set aside or resumed, and the Scope boundary (one Mac,
ten self-contained tasks, three runs, nothing about 24 GiB; the planner had a 20-minute Bash limit and no background
tasks, unlike a default Claude Code). Entries for shared files: `docs/FINDINGS.md` and `README.md`
lines with the three-arm table (the integrator decides the wording), `CHANGELOG.md`: "Measured the local worker
against the planner alone on the xhard suite (M4 Max 48 GiB)."

---

## E5. More suite runs per engine (runbook)

**Outcome:** a sentence comparing the two engines on tasks passed rests on at least five runs each.

**Files:** create `benchmarks/m4max-dev88-qwen4-xhard-engines.json`; append to `docs/REDLITE_DEV88_EVIDENCE.md`.

**Interfaces:** consumes E0's `xhard_run.sh`.

**Decisions**

- At least five runs per engine, all at one commit, same file (`ISTA-IQ3_S`), launcher defaults of each engine,
  engines alternated (native, llama, native, ...). Runs made at other commits are listed, never pooled.
- No sentence compares the engines on tasks passed before both have five.
- With five runs each: "X passes more tasks than Y" only when the difference of the means is 2 or more; otherwise
  "within two tasks of each other over N runs each". Never "equal" or "as good as".
- A run is valid with ten records. A run cut short (exit 69, a crash, a GPU error: stop and report first) is moved
  to `$DEV88_OUT/E5/aborted/` and repeated under the same number.
- The runs take 10 to 12 hours: they run from a checkout of their own that nobody edits, and the lock waits for a
  fuller battery than its default.

**Steps**

- [ ] With `git status --porcelain --untracked-files=no` empty:
      `git worktree add --detach $DEV88_OUT/E5/checkout HEAD`, then `bash scripts/build_qwen4_server.sh` in it; note
      the commit.
- [ ] Run in the background, checking the file every few minutes:

```bash
cd $DEV88_OUT/E5/checkout
export REDLITE_EVAL_OUT=$DEV88_OUT/E5 REDLITE_GPU_BATT_LOW=60 REDLITE_GPU_BATT_OK=80
for n in 1 2 3 4 5; do
  for e in native llama; do
    out=$DEV88_OUT/E5/${e}_r$n.out
    $GPU scripts/dev/xhard_run.sh $e $n > $out 2>&1
    grep -q '/10 tasks passed' $out || { echo "stopped at $e run $n"; break 2; }
  done
done
```

      The line `N/10 tasks passed` is printed only when all ten tasks were recorded; exit code 1 (not every task
      passed) is normal. Estimate: 10 to 12 hours of GPU time (55 to 81 minutes per run in
      `docs/REDLITE_DEV87_ENGINES.md`).
- [ ] Every JSON holds 10 records;
      `python3 scripts/dev/xhard_report.py $DEV88_OUT/E5/xhard_*.json > $DEV88_OUT/E5/tables.md`.
- [ ] Write the record (date, commit, machine, file, commands, per run: tasks passed, hidden tests, wall, tokens,
      GPU kJ, charger wattage and battery at start and end) and the result section; commit
      `dev88: E5, five agent runs per engine` on `dev88/eval`, or on the branch the integrator names.

**Acceptance:** ten files, ten records each, one commit in all their names.

**Measurement:** per engine the passes of each run, mean and sample standard deviation; the difference of the means;
the rule above. Speed and energy are printed as observed: these runs are not a speed benchmark unless the power lines
show one charger and no battery limit, and then still say so.

**Traps**

- The two engines differ in draft settings by default: the comparison is of the products, say it.
- A record taken on a weak charger is no speed or power baseline (`docs/REDLITE_DEV87_ENGINES.md`, "What the
  comparison corrected").
- Any task can fail at the time limit with every hidden test passing (recorded: `c_port`, `worker_pool`,
  `config_parser`, `interp`, `refactor_split`): report time-limit failures with a full score apart from failed tests.

**Result page:** "E5": the table per run, the sentence the rule allows, and whether it meets the "agent runs not worse
by two tasks over at least five runs per engine" criterion of section 6 of the master page. Entries for shared files:
`CHANGELOG.md`: "Five xhard runs per engine on the M4 Max 48 GiB"; `docs/ROADMAP.md`: the native-default criterion's
state.
