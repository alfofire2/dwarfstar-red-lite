---
name: redlite-worker
description: Delegate code writing to the local Qwen4 model through `redlite delegate`, while you plan and review. Use when the user asks to use the local model, the local worker, Red Lite or Qwen4 for a coding task, or to save tokens by having the local model write the code.
---

# Local worker (Red Lite, Qwen4)

A local model runs on this Mac behind `redlite delegate`. It writes code quickly and at no cost per token, but it is
less reliable than you: left alone it sometimes misses a requirement or declares success too early. The division of
work that gives the best result: **you plan and review, it writes.** You do not edit the code yourself unless the
worker has failed the same point twice.

## How to run it

```bash
redlite delegate --cwd /path/to/project --session NAME --quiet --task-file - <<'TASK'
<the brief>
TASK
```

- One task at a time: the server has one slot. A task usually takes 1 to 15 minutes, and Claude Code stops a
  foreground command after 10 minutes unless `BASH_MAX_TIMEOUT_MS` raises that: run the command in the background and
  wait to be told it has finished. Where your session has no background tasks, run it in the foreground with the
  longest tool timeout you are allowed and pass `--timeout` about a minute below it (540 for 10 minutes). Do not poll
  it with `sleep`, and do not start a second one meanwhile. `--quiet` leaves out the progress lines, which you do not
  need.
- `--session NAME` keeps the worker's conversation: use the same name for every follow-up on the same piece of work
  (it remembers what it read and wrote, and a correction costs seconds). Use a new name for unrelated work.
- `--thinking high` is the default. `low` when energy or time matters: on ten hard tasks it passed as many as `high`
  over seven runs on four builds, writing about a sixth fewer tokens. `xhigh` is rarely
  worth it: on ten hard tasks (one run per setting) it passed no more than `high` and took about twice the time; if
  you pick it, pass a longer `--timeout`.
- The command prints `DELEGATE DONE`, or `DELEGATE STOPPED` (time limit, the model's reasoning was looping, or its
  answer was cut at the output limit: its partial work stays in the directory), or `DELEGATE FAILED`. A command the worker starts that never returns (a
  server in the foreground, a prompt waiting on input) is killed after `--tool-timeout` seconds (default 600) so the
  worker can go on, and if its tool call still hangs the run ends with `DELEGATE STOPPED` (tool call hung). After a
  loop, a hung tool call or a cut answer the command starts the task again once by itself (`--retries`, within the same
  `--timeout`); a `DELEGATE STOPPED` you see is what was left after that. Then the worker's own summary, the files
  changed, and the run's numbers.
- If no server answers on the port, the command starts one (`redlite serve --qwen4`, detached; it keeps running
  after the task). It prints one line on stderr, `no server on port P: starting one, waiting up to 600 s`, with the
  server's log path, then nothing until the model is loaded: 3 to 17 s in 39 starts on the M4 Max 48 GiB during
  the evaluations, with the model files mostly in the file cache (a first start after a reboot reads them from the
  SSD; not measured). It waits at most 600 s; if the server exits
  first or does not answer by then, the command ends with `DELEGATE FAILED` and the log path, so read that log
  before retrying.
- The server it starts uses the default build for this Mac and keeps the model loaded. `--build NAME` (a path or a
  name such as `ista-iq3s`) and `--idle-unload SECONDS` (the model leaves memory after that long without a request
  and the next request loads it again) change that; `REDLITE_DELEGATE_BUILD` and `REDLITE_DELEGATE_IDLE_UNLOAD` set
  them once. They do nothing when a server is already running.
- The server it starts is the llama.cpp one unless `--native` (or `REDLITE_DELEGATE_NATIVE=1`) is given: Red Lite's
  own server, context 131072 (65536 on a Mac under 40 GiB of RAM); `--idle-unload` works there too. If the log says llama.cpp for Qwen4 was not found (an installed copy
  has none), run it again with `--native` (and `--build ista-iq3s` when that is the build on disk). For a server
  started with `--api-key-file FILE`, pass the same `--api-key-file FILE`; never read or print the file.
- `redlite delegate --help` lists every option and the exit codes: 0 done, 124 time limit, 125 loop, 126 hung tool
  call, 123 answer cut at the output limit, 1 nothing could start.

## The brief

The worker sees only the brief and the directory. Write it as you would for a capable contractor who has never seen
the project:

1. The goal in one or two sentences, and why it matters if that changes a choice.
2. The files to touch and the files it must not change.
3. The acceptance criteria, concretely: behaviours, edge cases, error messages, names of public functions.
4. The conventions to follow that it cannot guess (style, existing helpers to reuse, no new dependencies).
5. How to verify: the exact command to run, and that it must run it and fix what fails before finishing.

Split work that has independent parts into separate briefs; give each a part small enough to review in one read.
Do the design yourself first: data structures, interfaces and the order of the steps are yours to decide.

## After every run: review, do not trust

The worker's summary is a claim. Before accepting:

- read the diff (`git diff`, and new files in full);
- run the tests or the verification command yourself;
- check each acceptance criterion against the code, edge cases first.

The report lists the worker's last commands with their exit status: a claim that something passes with no such command
there is unverified. `(no closing report: ...)` means the run ended without a final message.

Send corrections with the same `--session`: name the file, quote the wrong lines, state what is expected, one point
per line. Up to three rounds per piece of work. If a point survives two corrections, fix that point yourself and say
so in your report to the user.

## What stays with you

Requirements, design decisions, anything touching secrets, credentials, deployment or data outside the project
directory, git history (commits, pushes), and the final judgement on whether the work is done.
