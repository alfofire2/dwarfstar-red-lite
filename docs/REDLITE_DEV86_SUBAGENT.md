# Red Lite dev86: the local Qwen4 as a sub-agent

Qwen4-35B-A3B runs on the Mac behind an OpenAI-compatible server, and `redlite delegate` hands it one coding task at a
time through the pi coding agent: a stronger model (Claude Code with the `redlite-worker` skill) or a script plans
and reviews, the local model writes. Released in 0.10.0; measured on an Apple M4 Max 48 GiB only.

## Quick start (a 48 GiB Mac)

1. **Install** Red Lite (README, *Install*: Homebrew, the release tarball or a checkout) and pi:
   `npm install -g @earendil-works/pi-coding-agent` (Node.js: `brew install node`). From a checkout, also
   `scripts/bootstrap_qwen4.sh` once (the llama.cpp that knows Qwen4; an installed copy does not have it) and
   `make native` (the native server).
2. **Download a build.** With llama.cpp: `redlite download qwen4` (UD-Q4_K_XL, 36.2 GB) and `redlite download
   qwen4-mtp` (2.0 GB). For the native server (and on an installed copy): `redlite download qwen4-ista-iq3s`
   (16.6 GB) and, unless another build's n-gram table is already in `models/qwen4/`, `redlite download qwen4-table`
   (11.5 GB). A download that stops resumes when the same command runs again.
3. **Check:** `redlite doctor` shows `pi : OK` and `READY` for `qwen4_llama_server` (llama.cpp) or
   `native_redlite_qwen4_server` (`--native`).
4. **Serve** in a terminal of its own: `redlite serve --qwen4 --port 8080` (llama.cpp, UD-Q4_K_XL, a 262,144 context),
   or `redlite serve --qwen4 ista-iq3s --native --port 8080` (Red Lite's runtime, a 131,072 context on a Mac of 40 GiB or more, 65,536 below). It is ready when
   `curl -s localhost:8080/health` answers; in the evaluations that took 3 to 17 s with the files in the file cache
   (section 1). Ctrl-C stops it.
5. **Delegate a task:** `redlite delegate --cwd PROJECT "the task, and the command that verifies it"`. With no server on the port it starts one itself (llama.cpp, or
   with `--native` Red Lite's; see below). It prints `DELEGATE DONE` and a short report (section 1); read the diff before trusting it.
6. **Claude Code:** `redlite setup-claude-code` installs the skill; then ask Claude Code to use the local worker, or
   type `/redlite-worker` (section 2).
7. **pi by hand:** `redlite setup-pi --qwen4 --port 8080` (`--context 131072` for the native server), then
   `pi --provider redlite-qwen4 --model qwen4-35b-a3b`.

A real run on 2026-12-21 (M4 Max 48 GiB): `redlite delegate --cwd DIR --build ista-iq3s --idle-unload 300 "TASK"`
found no server, started its own and fixed a failing test file in 13 s, five tests passing.

**What newcomers trip on.**
- **A server `delegate` started stays up** with the model loaded (24.6 GiB resident for ISTA IQ3_S, 28.5 for
  UD-Q4_K_XL, section 3) until you stop it or, with `--idle-unload SECONDS` (both servers),
  until it has been idle that long.
  Stop it with `kill $(lsof -t -iTCP:8080 -sTCP:LISTEN)`; its log is `~/.cache/redlite/qwen4-server-8080.log`.
  With the login service installed (`redlite service`, [REDLITE_DEV88_SERVICE.md](REDLITE_DEV88_SERVICE.md)),
  `redlite service uninstall` stops it for good; a `kill` stops it until the next login, `redlite service restart` or
  `redlite delegate`. Its log is then `~/Library/Logs/redlite/server.log`.
- **An installed copy has no Qwen4 llama.cpp,** and the server `delegate` starts is the llama.cpp one unless told
  otherwise: it exits at once (`DELEGATE FAILED` with the log path). Pass `--native` to `delegate`, or set `REDLITE_QWEN4_LLAMA_SERVER` to a llama-server built at the commit
  `scripts/bootstrap_qwen4.sh` pins.
- **Without a name** `serve --qwen4` uses UD-Q4_K_XL (with only an ISTA-DASLab or Swift build on disk, pass its name:
  `serve --qwen4 ista-iq3s`, `delegate --build ista-iq3s`), and with `--native` the first build on disk, ISTA IQ3_S
  before the others. The server `delegate` starts follows the same rule.
- **A server started with `--api-key-file`** needs the same `--api-key-file` on `delegate` (section 2).
- **`delegate` uses a server on its port only when it serves `qwen4-35b-a3b`,** and refuses any other by name (`port 8080
  is taken by another server (it serves ...)`): stop that one or pass another `--port`.

## Status

Implemented and used on one machine, an Apple M4 Max 48 GiB (macOS 27.0.1), with Qwen4-35B-A3B served by
llama.cpp 3a4d304 on Metal behind `redlite serve --qwen4`. The loop guard, the tool-call timeout and the retries are
synthetically tested (fake pi scripts in `tests/test_worker.py`); the retries have not acted in a real run yet
(the one xhard run with `--retries 1` stopped no task), and no record shows the tool-call timeout acting in one.
`redlite delegate` ran the xhard suite twice on five builds (section 8), then four more times on one build with
other efforts, retries and a self review (section 9), and six more times at effort `low` on four builds (section
10); the supervised comparison with Claude Code is not measured (one run of three tasks with it, section 9). Nothing
here was measured on a 24 GiB Mac, and nothing can be until another one is available: the M4 Pro 24 GiB test machine
is gone since 2026-12-20. Except for section 11, the dev87 run in section 1 and the cut-answer runs in section 6, none
of it uses Red Lite's own Metal code: the native Qwen4 runtime (`native/redmetal_qwen4.m`) is checked against its CPU
reference on real models and has its own server, not the default: on code level with llama.cpp with no draft or
one, slower with two (the scope boundary and [REDLITE_DEV87_ENGINES.md](REDLITE_DEV87_ENGINES.md); the port's plan is
[REDLITE_DEV86_QWEN4_PLAN.md](REDLITE_DEV86_QWEN4_PLAN.md)).

The aim: the local model as a worker that writes code for the owner's other tools (Claude Code, an agent on another
machine, the pi coding agent, any OpenAI client), with the best ratio of quality, speed and energy that one Mac can
give. A stronger model or a script plans and reviews; the local model writes. Background and the port's numbers:
[REDLITE_DEV86_QWEN4_PLAN.md](REDLITE_DEV86_QWEN4_PLAN.md); open tests:
[REDLITE_DEV86_QWEN4_TESTPLAN.md](REDLITE_DEV86_QWEN4_TESTPLAN.md).

## 1. `redlite delegate`

```bash
redlite delegate --cwd PROJECT "Add a --dry-run flag to tool.py and a test for it; run the tests"
redlite delegate --cwd PROJECT --session NAME --task-file - <<'TASK'
<the brief>
TASK
redlite delegate --cwd PROJECT --review 1 --task-file brief.txt     # the model reviews its own work once
```

One task for Qwen4, run by the pi coding agent (`npm install -g @earendil-works/pi-coding-agent`) in the working
directory, over the server's OpenAI endpoint (`redlite/worker.py`; nothing in it talks to the model directly). When
nothing answers `/health` on the port, it starts `redlite serve --qwen4 [BUILD] --port PORT --context CONTEXT
[--idle-unload SECONDS]` detached (llama.cpp; `--native` below), logs to `~/.cache/redlite/qwen4-server-PORT.log`,
prints that path and waits up to 600 s for it; a server that exits before answering ends the call at once
(`DELEGATE FAILED`, the log path). In 39 starts during the evaluations on the M4 Max 48 GiB, with the model files
mostly in the file cache, the server answered after 3 to 17 s; a start that reads the files from the SSD is not
measured. The started server keeps running after the task (stop it with `kill $(lsof -t -iTCP:PORT -sTCP:LISTEN)`).
By default it uses the default build for this Mac and keeps the model loaded;
`--build NAME` (a path or any name `redlite serve --qwen4` takes, checked before anything starts) and
`--idle-unload SECONDS` (section 9) change that, and `REDLITE_DELEGATE_BUILD` and `REDLITE_DELEGATE_IDLE_UNLOAD`
set them for every call, so that a skill or a wrapper sets them once. Neither touches a server that is already
running. pi runs with a provider written to a temporary directory, without extensions or skills, offline.

| Option | Default | What it does |
|---|---|---|
| `TASK...` / `--task-file FILE` | | the task in plain words, or read from a file (`-` for stdin) |
| `--cwd DIR` | `.` | the directory the model works in |
| `--thinking` | `high` | reasoning effort: `off`, `low`, `high`, `xhigh` (`default` passes none) |
| `--timeout S` | 3600 | the whole task, retries included; with `--review`, each conversation (task, review, fix) has this limit of its own |
| `--tool-timeout S` | 600 | a tool call still running after this long has its commands killed; 0 never (section 6) |
| `--retries N` | 1 | starts the task again after a loop stop, a hung tool call or an answer cut at the output limit (section 6) |
| `--session NAME` | none | keeps the conversation; the same name later continues it |
| `--review N` | 0 | up to N rounds of self-review in a second conversation |
| `--port P` | 8080, or `REDLITE_PORT` | the server's port |
| `--context N` | 131072 (`--native` on a Mac under 40 GiB of RAM: 65536) | the context of a server this command starts, and the window pi is told: with a running server that has less, pass its value |
| `--native` | `REDLITE_DELEGATE_NATIVE=1` | a server this command starts is Red Lite's (`serve --qwen4 --native`) |
| `--state-dir DIR` | none | with `--native`: that server keeps state checkpoints in DIR |
| `--api-key-file FILE` | none | the server's key file, for a running or a started server (section 2) |
| `--build NAME` | `REDLITE_DELEGATE_BUILD`, else the default build for this Mac | the build of a server this command starts |
| `--idle-unload S` | `REDLITE_DELEGATE_IDLE_UNLOAD`, else never | a server this command starts unloads the model after S idle seconds |
| `--no-start` | | fail when no server answers instead of starting one |
| `--no-loop-guard` | | do not stop a run whose reasoning repeats itself |
| `--no-context-files` | | do not load the directory's `AGENTS.md` / `CLAUDE.md` |
| `--json` / `--quiet` | | the report as JSON / no progress lines on stderr |

**Exit codes.** 0: the task ended normally (`DELEGATE DONE`). 124: the time limit was reached. 125: the loop guard
stopped the run. 126: a tool call hung and did not return after its command was killed. 123: the model's last answer
reached the output limit before it finished (dev87; it was `DELEGATE DONE` before). Any other code is pi's own
exit code, or 1 when no run could start (pi missing, no server); the report then begins `DELEGATE FAILED`. A stop
leaves the files the model changed in place. 130 after Ctrl-C and 143 after SIGTERM: no report; pi, the commands it
runs and a server that was still loading for this call were stopped (dev88).

**The report** is short and written for the planner that reads it:

- a head line: `DELEGATE DONE`, `DELEGATE STOPPED: ...` (time limit, looping reasoning, hung tool call) or
  `DELEGATE FAILED: ...`;
- `## The local model's report`: the model's last text message, its own summary;
- `## Files changed (N)`: the `git status --porcelain` lines that are new since the start, or, outside a git work
  tree, the files whose modification time or size changed (hidden folders skipped); at most 60 listed;
- `## Review i` for each self-review;
- `## Run`: wall time, turns, tool calls and how many failed, tokens written, characters of reasoning, tool calls
  killed by the timeout, retries and why, and the session name to continue.

`--json` prints the whole record, which also holds pi's input and cached token counts, the longest repetition seen
in the reasoning (`max_repeat`) and the paths of the event logs.

**Sessions.** `--session NAME` stores pi's conversation in `~/.cache/redlite/delegate-sessions` (`REDLITE_STATE_DIR`
moves `~/.cache/redlite`). A follow-up with the same name continues it: the model remembers what it read and wrote,
and llama-server re-reads only the new tokens. Without a name every task starts a fresh conversation.

**`--review N`** (`worker.delegate_reviewed`) is the offline form of supervision: after the task, a second
conversation of the same model with no memory of the first, reasoning `high`, no context files and without pi's
`edit` and `write` tools, checks the result against the task and answers `LGTM` or a numbered list of verified
defects. The list goes back to the first conversation, which fixes them; at most N rounds. Files the reviewer
changed anyway are recorded.

**Event logs.** Every run's pi event stream (JSON lines) is written to `~/.cache/redlite/delegate-logs` (the newest
50 are kept) and the report lists the files. The reason: in an xhard run the loop guard stopped a task and nothing
was left to say why.

### dev87 (2026-12-23): the native server and an API key

`redlite delegate --native` (or `REDLITE_DELEGATE_NATIVE=1`) makes a server this command starts
`redlite serve --qwen4 [BUILD] --native`, with that server's default context (131,072 on a Mac of 40 GiB or more, 65,536
below) unless `--context` says otherwise. `--state-dir DIR`
is passed on to it and is an error without `--native`; `--idle-unload` (or `REDLITE_DELEGATE_IDLE_UNLOAD`) is passed on
too (dev88). A server already running on the port is used as it is; pass `--context N` when it
runs with less than 131072, so that pi is told the right window.

`--api-key-file FILE` checks that the file exists, as `serve` does, gives pi the command `!head -n 1 FILE` (as
`setup-pi` does, so the temporary `models.json` never holds the key) and starts a server with the same option.
`delegate` never opens the file, and the health probe sends no key (`GET /health` needs none on either server). A
tool the model runs could still print a key file it can reach, as with any file on disk, and what it prints is in the
event log.

Tested with a fake pi, a fake health endpoint and the command line of the server (`tests/test_worker.py`), and once on
the real model (Apple M4 Max 48 GiB, macOS 27.3.1, ISTA IQ3_S, 2026-12-23): `redlite delegate --native --build ista-iq3s
--api-key-file FILE --state-dir DIR` on a two-bug `calc.py` started `redlite-qwen4-server` with `--context 131072
--cache-mib 18432 --mtp`, the key file and the state directory; the model fixed both bugs in 4 tool calls (8.4 s, exit
0, its tests pass); on that server `/health` answers 200 without the key, `/v1/models` 401 without it and 200 with it;
one checkpoint was written. One small task: it says the pieces fit, not how the native server does on agent work.

## 2. Callers

**Claude Code.** `redlite setup-claude-code` copies `integrations/claude-code/redlite-worker/SKILL.md` to
`~/.claude/skills/redlite-worker/` (`--project DIR` installs it into that project's `.claude/`; `--dry-run` shows
the path). In Claude Code: ask for the local worker, or type `/redlite-worker`. The skill tells the planner:

- you plan and review, the local model writes; you edit code yourself only for a point the worker failed twice;
- one task at a time (the server has one slot), in the background when it is long; one `--session` per piece of
  work, a new name for unrelated work;
- `--thinking high` by default, `low` for mechanical edits, `xhigh` rarely and with a longer `--timeout`;
- a brief states the goal, the files to touch and not to touch, concrete acceptance criteria, the conventions it
  cannot guess, and the exact verification command it must run;
- after every run: read the diff, run the tests yourself, check each criterion; send corrections in the same
  session, up to three rounds;
- requirements, design, secrets, deployment, git history and the final judgement stay with the planner.

The skill's advice on effort comes from section 9. In that one run per setting, `xhigh` passed no more tasks than
`high`, wrote 1.7 times the tokens and took 2.2 times the wall time, and lost one task to the time limit; a planner
that picks it for a hard problem should give the task a longer `--timeout`. `low` passed as many tasks as `high`
with 24 % fewer tokens.

**pi.** `redlite setup-pi --qwen4 [--port P] [--context N] [--host H] [--api-key-file FILE]` adds the provider
`redlite-qwen4` to pi's `models.json` (other providers are kept; a new file is created with mode 0600). The context
defaults to 262144, llama.cpp's; pass `--context 131072` for the native server. Then
`pi --provider redlite-qwen4 --model qwen4-35b-a3b`. The provider maps pi's thinking levels to the four efforts the
template knows and sends Qwen's sampling: temperature 1.0, top-p 0.95, top-k 20 with thinking; temperature 0.7,
top-p 0.8, presence penalty 1.5 with thinking off.
A client that sends no sampling gets the same from `redlite-qwen4-server` (the native server, not llama-server): the
thinking values by default, and with the effort off temperature 0.7, top-p 0.8, top-k 20 and, when the request set no
temperature, presence penalty 1.5; a field the request sets, or the option of the same name, wins.

**Any OpenAI client.** Endpoint `http://HOST:PORT/v1`, model id `qwen4-35b-a3b`, `reasoning_effort` one of `off`,
`low`, `high`, `xhigh` (llama-server answers 400 to `minimal`, `medium` and `max`). `GET /health` answers once the
model is loaded; `redlite delegate` uses it to find a running server. A server started with `--idle-unload
SECONDS` gives its memory back after that many seconds without a request and reloads on the next one (section 9).

**An agent on another machine.** The server listens on 127.0.0.1 unless told otherwise. For the network:

```bash
redlite serve --qwen4 --host 0.0.0.0 --port 8080 --idle-unload 600 --api-key-file ~/.config/redlite/api_key
redlite serve --qwen4 ista-iq3s --native --host 0.0.0.0 --port 8080 --api-key-file ~/.config/redlite/api_key
```

One way to make the key file: `mkdir -p ~/.config/redlite && (umask 077 && openssl rand -hex 24 >
~/.config/redlite/api_key)`. Write the key on one line (visible ASCII, up to 512 bytes; the native server reads the
first line, llama-server takes every line as a key) and make the file readable by you only. It stays in a file because a key given on the command
line (`--api-key KEY`) is visible to every user of the Mac in the process list. `--api-key-file` goes to llama-server,
or to the native server, which then answers 401 to every request but `GET /health` that lacks `Authorization: Bearer
KEY` (the native server also takes `x-api-key: KEY`); `--engine-args --api-key-file FILE`, the older form of the llama-server recipe, still works. The native server bound beyond 127.0.0.1 without a key file does not start. llama-server (`serve --qwen4`) and `redlite-server` (`serve --native`) start there without one, and `redlite serve` prints a warning.

The client sends the key as a bearer token: an OpenAI SDK takes it as its API key (`OPENAI_API_KEY`, or `api_key=`)
and sends `Authorization: Bearer KEY` itself. For pi on the other machine, `redlite setup-pi --qwen4
--host MAC --api-key-file FILE` writes a provider whose `apiKey` is the command `!head -n 1 FILE`: pi reads the key at
request time and `models.json` never holds it (FILE is a copy of the key file on that machine). `redlite delegate`
takes the same `--api-key-file FILE` (dev87, below); without it a protected server answers 401 to pi's first request
and the command ends with `DELEGATE FAILED: the model request failed: 401 ...` and exit code 1.
The Hermes agent is one such caller: its configuration was not changed in this milestone, and no run over the network
is recorded here.

**From another machine through Tailscale Serve.** The server goes on listening on 127.0.0.1 only; Tailscale, on the same
Mac, offers it over HTTPS to the devices of your own tailnet (HTTPS certificates must be enabled for the tailnet).

```bash
redlite serve --qwen4 ista-iq3s --native --port 8080 --api-key-file ~/.config/redlite/api_key
# or, to have it at every login (dev88; tested with a dry run, never installed on a Mac; without --native: llama.cpp):
# redlite service install -- --qwen4 ista-iq3s --native --port 8080 --api-key-file ~/.config/redlite/api_key
tailscale serve --bg 8080      # App Store build: /Applications/Tailscale.app/Contents/MacOS/Tailscale serve --bg 8080
tailscale serve status         # prints the address, https://MACHINE.TAILNET.ts.net
```

On the other machine, with a copy of the key file:

```bash
redlite setup-pi --qwen4 --base-url https://MACHINE.TAILNET.ts.net/v1 --api-key-file FILE --context 131072
```

Give `--context` the server's value: the native server's default is 131072 from 40 GiB of RAM and 65536 below.
An Anthropic client takes the same address without `/v1`. **Keep the key.** Everything that comes through Serve reaches
the server from 127.0.0.1, so its rule that a server beyond loopback needs a key cannot notice; without a key every
device the tailnet lets in could use it. Never use `tailscale funnel` for this port: it publishes it on the internet.
`tailscale serve reset` takes the address away. (Tailscale's pages on
[Serve](https://tailscale.com/docs/features/tailscale-serve) and its
[command line](https://tailscale.com/docs/reference/tailscale-cli/serve).) The provider file is covered by a test; a run
through Serve is not recorded here.

## 3. Which file

`redlite serve --qwen4 NAME` takes a path, a download alias with or without `qwen4-` (`ista-iq3s`, `qwen4-swift-q4`),
a catalog key or a build's folder name (`ISTA-IQ3_S`), and lists the builds on disk when the name is unknown. Without
a name it takes UD-Q4_K_XL from 40 GiB of RAM (then UD-Q6_K_XL, then UD-IQ3_XXS) and UD-IQ3_XXS below; the builds of
the table below are served by name only, and with none of the default ones on disk the error lists them. New downloads (part 1 only, decimal GB):

| Alias | Build | Part 1 |
|---|---|---:|
| `qwen4-ista-iq3s` | ISTA-DASLab GSQ-RCO IQ3_S | 16.61 GB |
| `qwen4-ista-iq3xxs` | ISTA-DASLab GSQ-RCO IQ3_XXS | 15.54 GB |
| `qwen4-swift-iq3s` | Swift (a fine-tune of Qwen4 trained to think less) on ISTA-DASLab's IQ3_S allocation | 16.61 GB |
| `qwen4-swift-q4` | Swift Q4_K_XL | 24.72 GB |
| `qwen4-table` | the n-gram table alone (unsloth's UD-Q4_K_XL part 2, IQ4_NL) | 11.52 GB |

The catalog fetches part 1 only: ISTA-DASLab ships its n-gram table as BF16 (41.0 GB) or Q8_0 (21.8 GB), and
Swift's Q4_K_XL part 2 is the same file as unsloth's (below). When part 2 is not next to part 1,
the launcher passes the smallest `*-00002-of-00002.gguf` under `models/qwen4/` to llama-server as `--ple`, and stops
with a message when there is none. They get a 131072 context, the one the xhard runs used (sections 8 and 9);
262144 was not tried with them.

**The lent table is the same tensor.** Swift's published sha256 of its Q4_K_XL part 2 equals unsloth's UD-Q4_K_XL
part 2 (11,520,258,240 bytes): the fine-tune did not change the table. On the M4 Max, unsloth's UD-Q4_K_XL and
UD-IQ3_XXS part 2 files are byte-identical (`cmp`). llama.cpp 3a4d304 loads an ISTA-DASLab part 1 with `--ple`
pointing at unsloth's part 2, and every row below that is not an unsloth file ran that way.

**Quick pass** (M4 Max 48 GiB, llama.cpp 3a4d304 on Metal, context 65536, MTP depth 2, 2026-12-18 and 19):

- KL divergence from UD-Q6_K_XL of the base model: `llama-perplexity --kl-divergence`, 72 chunks of 512 tokens of
  dev86 files written after the model's release (reference perplexity 3.8681 +/- 0.068). For the two Swift builds
  the number mixes quantization and fine-tuning: it is a distance from the base model, not a quantization error.
- Speed and memory: `scripts/dev/qwen4_bench.py` (greedy, thinking off): a fresh prompt of 3.4K and 25.6K tokens,
  400 tokens of code and of prose. GPU J/token: the GPU energy counter of IOReport over the decode runs
  (`scripts/dev/energy.c`); without root on macOS 27 only the GPU counter moves, so it is the GPU alone.
- Hard suite: the existing six tasks, thinking low, one run.

| File | Part 1 | Mean KLD | Median | 99 % | Same top token | PPL | Prompt 3.4K / 25.6K | Decode code / prose | GPU J/token code / prose | Resident | Hard suite | Wall |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|---|---:|
| UD-Q4_K_XL | 24.72 GB | 0.030267 | 0.006061 | 0.299400 | 93.943 % | 3.874754 | 1054 / 959 tok/s | 97.8 / 81.4 tok/s | 0.41 / 0.50 | 28.5 GiB | 6/6 | 167 s |
| UD-IQ3_XXS | | 0.057323 | 0.013125 | 0.540276 | 91.373 % | 3.804609 | | | | | | |
| ISTA-IQ3_S | 16.61 GB | 0.074287 | 0.014908 | 0.792127 | 90.675 % | 3.900434 | 1102 / 1002 tok/s | 110.7 / 91.3 tok/s | 0.357 / 0.431 | 24.6 GiB | 6/6 | 236 s |
| ISTA-IQ3_XXS | 15.54 GB | 0.092866 | 0.019261 | 0.955068 | 89.646 % | 3.917062 | 1162 / 1071 tok/s | 108.2 / 85.8 tok/s | 0.344 / 0.427 | 23.6 GiB | 6/6 | 264 s |
| SWIFT-ISTA-IQ3_S | 16.61 GB | 0.076974 | 0.015999 | 0.797755 | 90.458 % | 3.870358 | 1139 / 1073 tok/s | 109.2 / 89.1 tok/s | 0.345 / 0.417 | 24.5 GiB | 6/6 | 127 s |
| SWIFT-Q4_K_XL | 24.72 GB | 0.033225 | 0.007017 | 0.318851 | 93.164 % | 3.847336 | 1164 / 1083 tok/s | 108.9 / 85.7 tok/s | 0.343 / 0.430 | 32.0 GiB | 5/6 | 975 s |

- The UD-Q4_K_XL speed, energy and memory come from an earlier run of the same script that evening (GPU 40 W); its
  hard-suite row is the `low` run of section 4. The quick pass's own bench of UD-Q4_K_XL and UD-IQ3_XXS failed in
  the script (a missing key, a missing output file), so UD-IQ3_XXS has no speed row.
- The same UD-Q4_K_XL configuration in the speculation sweep (section 5, median of three) gave 105.9 / 88.0 tok/s
  and 0.362 / 0.437 J/token: the gap between the two runs is larger than most gaps between files in this table.
- The two Q4_K_XL builds have the same part 1 size and resident sets of 28.5 and 32.0 GiB; these runs do not
  explain the difference.
- By KL divergence the order is UD-Q4_K_XL, Swift Q4_K_XL, UD-IQ3_XXS, ISTA IQ3_S, Swift IQ3_S, ISTA IQ3_XXS. The
  hard suite does not separate them (section 4), and two runs of the xhard suite on five of them did not either
  (section 8).

## 4. Reasoning effort

The existing hard suite (6 tasks), pi alone, UD-Q4_K_XL, context 65536, MTP 2 drafts, one run per effort,
2026-12-18 21:43 to 22:03 on the M4 Max. Decode and prompt speed are llama-server's `/metrics` over the whole run
(sampling at temperature 1.0, real agent turns).

| Effort | Pass | Wall | Completion tokens | Prompt tokens evaluated | Decode | Prompt | Drafts accepted | Thinking chars | Tool errors |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| off | 6/6 | 244 s | 7439 | 86810 | 87.9 tok/s | 737 tok/s | 4781/5234 (91 %) | 0 | 4 |
| low | 6/6 | 167 s | 7795 | 40441 | 92.1 tok/s | 740 tok/s | 4806/5918 (81 %) | 6801 | 1 |
| high | 6/6 | 198 s | 10031 | 43190 | 90.3 tok/s | 755 tok/s | 6207/7584 (82 %) | 10152 | 0 |
| xhigh | 6/6 | 522 s | 30965 | 121463 | 96.7 tok/s | 737 tok/s | 19030/23760 (80 %) | 43758 | 4 |

Every effort passes 6 of 6: this suite no longer separates anything for Qwen4. Thinking off is not the fastest: it
took more turns and evaluated about twice the prompt tokens of `low`. `low` was the fastest, and `xhigh` took 2.6
times the time of `high` for the same result. Because the pass rate does not move, this sweep does not settle the
default effort (`high` in `redlite delegate`). The xhard suite at `low`, `high` and `xhigh` on one build (section 9)
does not settle it either, nor do seven runs at `low` on four builds against eight at `high` (section 10).

## 5. Speculation

UD-Q4_K_XL, context 65536, M4 Max, 2026-12-18 22:11 to 23:28. Bench: `qwen4_bench.py` (greedy, thinking off,
400 tokens, median of 3), decode tok/s and GPU J/token. Agent: the hard suite at thinking low with pi alone
(temperature 1.0), decode tok/s from `/metrics` over the run, a different token mix in every run; one run each.

| Setting | Bench code | J/token | Bench prose | J/token | Drafts accepted code / prose | Agent decode | Agent drafts accepted | Hard suite |
|---|---:|---:|---:|---:|---|---:|---|---|
| no MTP | 75.1 | 0.415 | 74.9 | 0.430 | | 70.9 | | 5/6 (a tool call hung to the 900 s limit) |
| depth 1 | 96.7 | 0.345 | 86.3 | 0.398 | 189/209, 164/235 | 92.4 | 88 % | 6/6 |
| depth 2 (default) | 105.9 | 0.362 | 88.0 | 0.437 | 245/308, 214/370 | 99.8 | 85 % | 5/6 (37 turns, time limit) |
| depth 3 | 109.3 | 0.364 | 85.8 | 0.465 | 273/378, 238/482 | 111.9 | 83 % | 5/6 (82 turns, time limit) |
| depth 4 | 110.3 | 0.350 | 79.5 | 0.489 | 287/447, 244/618 | 117.9 | 74 % | 6/6 |
| depth 3, p-min 0.6 | 104.0 | 0.326 | 80.6 | 0.378 | 259/326, 204/313 | 111.1 | 91 % | 6/6 |
| depth 4, p-min 0.6 | 107.5 | 0.307 | 78.1 | 0.397 | 272/327, 218/385 | 101.7 | 80 % | 6/6 |
| depth 2 + ngram-mod | 100.8 | 0.366 | 90.0 | 0.400 | 254/469, 218/359 | 101.2 | 67 % | 6/6 |

(Speeds in tok/s.) The MTP head gives +29 % on code and +15 % on prose at depth 1, +41 % and +17 % at depth 2, for
the same or less GPU energy per token. Depths 3 and 4 add 3 to 4 % on code and lose 3 to 10 % on prose, with more
energy per prose token. A probability floor of 0.6 on the drafts (`--spec-draft-p-min 0.6`) costs 2 to 6 % of
speed against the same depth without it, for 10 to 19 % less GPU energy per token; it is not a default, and whether to offer it is open. llama.cpp's
n-gram lookup (`ngram-mod`) on top of the MTP head gave no gain. The launcher keeps depth 2. The failures in the
last column are one task (`two_bugs`) wandering to the time limit in 2 of 8 runs, and one hung tool call: one run
per setting is not enough to rank anything on pass rate.

## 6. The guards

**Loop guard.** While pi streams, the worker reads the reasoning of the current message. About every 2000 new
characters it looks at the last 20,000: when they end in 6 copies of one passage back to back, it stops the run
(exit 125) and the files stay as they are. The passage is found by its last 12 words, and two copies are the same
when 90 % of their words are equal, so a counter may change between them. `--no-loop-guard` turns it off.

The first rule counted any run of 12 words that occurred 6 times in those 20,000 characters. Measured on the event
logs kept from the evaluation runs (47 reasoning blocks of 4000 characters or more: xhard r1 of three files and the
earlier sweeps), that rule fired once and it was wrong. In `refactor_split` with ISTA IQ3_XXS the model drafted the
new module in its reasoning, 70,000 characters in one block, and wrote the same argument check in each branch of a
command table, 8 times. The run was stopped while it was working and scored 6 of 32. Blocks of runs that passed
reach 4 and 5 such repeats. The back-to-back rule fires on none of the 47 blocks. Two more stops of the first rule
(`config_parser` with UD-Q4_K_XL and with ISTA IQ3_S, 0 of 75 each) happened before the logs were kept, so nothing
says what they were. No kept log holds a real loop: the rule in use is tested on written examples only
(`tests/test_worker.py`). In the second xhard run (50 tasks, section 8) it stopped nothing, and no task of that
run reached the time limit. In the 40 tasks of section 9 and the 60 of section 10 it stopped nothing either.

The guard reads only the reasoning, so it does not catch an agent that wanders over
many turns: the two `two_bugs` runs that reached the time limit in the speculation sweep (pi alone, no guard) had
no reasoning text at all.

**Tool-call timeout.** pi 1.3.0 has no default timeout for its bash tool (the model may pass one per call; no
setting or environment variable sets a default). In the speculation sweep's no-MTP run one task sat at the 900 s
limit after a single tool call whose command never returned. The worker follows pi's `tool_execution_start` and
`tool_execution_end` events: a call still open after `--tool-timeout` seconds (default 600) has every process below
pi killed with its process group (pi starts each command in a group of its own), so the call returns an error and
the model goes on; the report counts it. If the call has not ended 30 s after the kill, the run stops with exit 126.
Known limit: the kill takes every process below pi, not only the timed-out call's. Tested with fake pi scripts
only.

**An answer cut at the output limit (dev87).** pi asks the server for at most 32,768 tokens per answer (a quarter of
the context, at most that) and ends the run when an answer reaches it, with whatever tool call was being written left
unfinished. `redlite delegate` used to report that as `DELEGATE DONE`. It happened once in a real run: in the xhard
suite of 2026-12-24 on the M4 Max the model reasoned for 101,000 characters, started writing the interpreter's file
and was cut inside the call, so no file existed and the task scored 0 of 79
([the record](REDLITE_DEV87_INDEXER.md)). Now the run is `DELEGATE STOPPED: the model's answer was cut at the output
limit before it finished` (exit 123), and it is started again like a loop stop, with a note that tells the model to
think less before acting and to write a long file in several smaller steps. The report shows only the last 600
characters of a cut answer. Tested with a fake pi, and once with the real pi and the native server on the M4 Max
(ISTA IQ3_S, 2026-12-24): with the output limit lowered to 4,096 tokens (`--context 16384`) and a task that needs
about 8,000 tokens written by hand, the first answer was cut, the task was started again, the second attempt split
the text into parts and was cut too, and the command ended with the stop and exit code 123 after 112 s. A retry
that succeeds after a cut has not been seen with a real pi.

**Retries.** After a loop stop, a hung tool call or a cut answer, `redlite delegate` starts the task again, up to `--retries`
times (CLI default 1; the function's default is 0, so evaluations keep their earlier behaviour), within the same
`--timeout` and only when at least 60 s are left. The new prompt says that a previous attempt was stopped and that
files may be partly changed. Tested with a fake pi (`tests/test_worker.py`). The one xhard run with `--retries 1`
(section 9) stopped no task, so the retry has still not acted with a real pi.

## 7. Evaluation tools

```bash
python3 scripts/dev/agent_eval.py --qwen4 --port 8080 --context 65536 --server-log LOG --suite hard \
    --thinking low --driver pi --json out.json [--runs N] [--energy .deps/redmetal/redlite-energy]
python3 scripts/dev/agent_eval.py --qwen4 ... --suite xhard --driver delegate --retries 1 --keep DIR
python3 scripts/dev/agent_tasks_xhard.py --selftest [--tasks a,b]
python3 scripts/dev/agent_tasks_xhard.py --extract ID DIR [--solved]
python3 scripts/dev/xhard_report.py xhard_NAME_EFFORT_DRIVER_rRUN.json ...
cc -O2 -o .deps/redmetal/redlite-energy scripts/dev/energy.c -framework CoreFoundation -lIOReport
python3 scripts/dev/qwen4_bench.py --port 8091 --json out.json --energy .deps/redmetal/redlite-energy
```

- `agent_eval.py --qwen4` drives a `redlite serve --qwen4` server: pi's provider with reasoning, token counts and
  draft acceptance from `/metrics`, turns, tool errors and repetition from pi's event stream, partial scores.
  `--driver` chooses who does each task: `pi` (the model alone), `delegate` (`redlite delegate`, with its guards),
  `review` (delegate, then a self-review and a fix, `--review-rounds`), `claude` (Claude Code headless plans and
  reviews with the `redlite-worker` skill as instructions, the model writes through `redlite delegate`; Edit and
  Write are withheld from the supervisor and every shell command it runs is kept, so a run where it wrote code
  itself can be found; the supervisor's tokens and cost are reported; `--supervisor-model`). `--energy` records the
  GPU Joules of each task, `--keep` keeps pi's event streams, `--runs` repeats every task.
- Smoke runs, one task each, M4 Max: `--driver delegate` on `rename` passed in 10.3 s; `--driver claude` (Sonnet 5.5
  as supervisor) on `two_bugs` passed in 36.1 s wall with 1 delegation, 8 supervisor turns, 22.5K new and 102K
  cached input tokens, 1775 output tokens and $0.118; the model alone took 91 s on that task. `--driver delegate`
  then ran the xhard suite twice on five builds (section 8), three more times on one build (section 9) and six
  more times at `low` on four builds (section 10), `--driver review` once (section 9). A run of the xhard suite with `--driver claude` is not valid: the supervisor's account had
  reached its usage limit and every task ended in under 2 s, so the supervised comparison is still not measured.
- The xhard suite (`scripts/dev/agent_tasks_xhard.py`): ten self-contained tasks of several minutes each (an
  interpreter from a specification, a refactor that must keep behaviour, a stale report rebuilt from data, a C
  port, a worker pool, a schema migration, a CLI report, a speed-up against a reference, a config parser, house
  rules to follow), graded by hidden tests run in subprocesses with timeouts and partial credit (`SCORE
  passed/total`). `--selftest` checks that every untouched fixture fails its check and that the reference solution
  (`agent_tasks_xhard_solutions.py`, never copied into a work directory) passes it in full.
- `xhard_report.py` turns the JSON files of xhard runs, named `xhard_NAME_EFFORT_DRIVER_rRUN.json`, into a summary
  table (tasks passed, hidden-test score, wall time, tokens, GPU kJ, stops and retries per run) and a per-task table.

## 8. The xhard suite on five files, two runs

Apple M4 Max 48 GiB (macOS 27.0.1), 2026-12-19, llama.cpp 3a4d304 on Metal behind `redlite serve --qwen4`: the ten
xhard tasks (360 hidden tests), thinking `high`, driver `delegate` (`redlite delegate` through pi, loop guard and
600 s tool-call timeout on, retries 0), 1200 s per task, context 131072, MTP depth 2, sampling at temperature 1.0.
Each build except UD-Q4_K_XL borrows unsloth's n-gram table (section 3). Run 1 went from 02:48 to 07:20, run 2 from
07:25 to 12:30. Record: `benchmarks/m4max-dev86-qwen4-xhard.json`; tables by `scripts/dev/xhard_report.py` on the
ten result files, with the stops assigned to their run and the decode rate added (completion tokens over
llama-server's completion seconds, summed over the run's tasks).

| File | Part 1 | Tasks passed r1, r2 | Hidden tests r1, r2 (of 360) | Tokens written (K) | Wall min | GPU kJ | Decode tok/s | Stops |
|---|---:|---|---|---|---|---|---|---|
| UD-Q4_K_XL | 24.72 GB | 9, 9 | 285, 358 (79.2 %, 99.4 %) | 177, 244 | 36, 71 | 64, 53 | 93.6, 69.0 | r1 `config_parser`: loop guard |
| ISTA-IQ3_S | 16.61 GB | 9, 8 | 285, 332 (79.2 %, 92.2 %) | 248, 221 | 72, 65 | 59, 56 | 72.1, 76.1 | r1 `config_parser`: loop guard |
| ISTA-IQ3_XXS | 15.54 GB | 7, 9 | 332, 335 (92.2 %, 93.1 %) | 210, 205 | 53, 38 | 43, 79 | 72.9, 98.6 | r1 `refactor_split`: loop guard (false positive) |
| SWIFT-ISTA-IQ3_S | 16.61 GB | 7, 9 | 352, 358 (97.8 %, 99.4 %) | 178, 172 | 52, 53 | 41, 39 | 71.9, 74.4 | none |
| SWIFT-Q4_K_XL | 24.72 GB | 8, 8 | 356, 358 (98.9 %, 99.4 %) | 162, 192 | 55, 65 | 41, 58 | 73.3, 78.8 | r1 `interp`: 1200 s limit |

Hidden tests passed per task, run 1 then run 2:

| Task | UD-Q4_K_XL | ISTA-IQ3_S | ISTA-IQ3_XXS | SWIFT-ISTA-IQ3_S | SWIFT-Q4_K_XL |
|---|---|---|---|---|---|
| interp | 79/79, 79/79 | 79/79, 79/79 | 78/79, 79/79 | 77/79, 77/79 | 78/79, 78/79 |
| refactor_split | 32/32, 32/32 | 32/32, 29/32 | 6/32, 32/32 | 32/32, 32/32 | 32/32, 32/32 |
| stale_report | 18/18, 18/18 | 18/18, 18/18 | 18/18, 18/18 | 18/18, 18/18 | 18/18, 18/18 |
| c_port | 36/36, 36/36 | 36/36, 36/36 | 36/36, 36/36 | 36/36, 36/36 | 36/36, 36/36 |
| worker_pool | 16/16, 16/16 | 16/16, 16/16 | 16/16, 16/16 | 16/16, 16/16 | 16/16, 15/16 |
| db_migrate | 29/29, 29/29 | 29/29, 4/29 | 29/29, 4/29 | 27/29, 29/29 | 29/29, 29/29 |
| cli_report | 30/30, 30/30 | 30/30, 30/30 | 30/30, 30/30 | 30/30, 30/30 | 27/30, 30/30 |
| fast_timeline | 23/23, 23/23 | 23/23, 23/23 | 23/23, 23/23 | 23/23, 23/23 | 23/23, 23/23 |
| config_parser | 0/75, 75/75 | 0/75, 75/75 | 74/75, 75/75 | 71/75, 75/75 | 75/75, 75/75 |
| house_rules | 22/22, 22/22 | 22/22, 22/22 | 22/22, 22/22 | 22/22, 22/22 | 22/22, 20/22 |

**How to read it.**

- **Run 1 and run 2 are not two samples of one setup.** Run 1 used the first loop rule (any run of 12 words seen 6
  times in the reasoning), which stopped three tasks: `config_parser` on UD-Q4_K_XL and on ISTA-IQ3_S (0 of 75
  each) and `refactor_split` on ISTA-IQ3_XXS (6 of 32). The last one is a proven false positive (section 6); the two
  `config_parser` stops kept no event log, so whether they were real loops is not known. Run 2 used the back-to-back
  rule (commit 2c14941) and it stopped nothing; no task of run 2 reached the 1200 s limit either. The 285 of 360 of
  UD-Q4_K_XL and ISTA-IQ3_S in run 1 are 360 minus one stopped task's 75.
- **One run per file per round.** At temperature 1.0 a difference of one or two tasks between files is noise. These
  runs do not rank the files and do not show one file better than another on pass counts.
- **Wall time and GPU energy do not compare files.** Until 11:03 the Mac ran on a 48 W charger and its battery fell
  from 80 % to 7 % (`pmset` said AC power, power mode 2), so all of run 1 and run 2 up to the middle of
  SWIFT-Q4_K_XL ran on a draining battery. The charger was then swapped for a 100 W one (the swap put the Mac to
  sleep for 16 s at 11:04:36, inside SWIFT-Q4_K_XL's run 2), and ISTA-IQ3_XXS's run 2 started after an 11 minute
  wait for the battery. The per-task decode rates fall into two levels with few tasks between: about 60 to 79 tok/s
  at mostly 10 to 17 W of mean GPU power, and about 91 to 103 tok/s at mostly 23 to 38 W. Every task after the swap
  is at the upper level, and so is all of UD-Q4_K_XL's run 1, the first of the night; most other tasks before 11:03
  are at the lower one. No power state was logged per task, so the cause is not measured, but the two columns differ
  more by run than by file: ISTA-IQ3_XXS wrote about the same tokens in both runs (210K, 205K) in 53 min and 43 kJ,
  then in 38 min and 79 kJ. GPU energy is the GPU rail alone (`redlite-energy`).

**What repeats across both runs** (observations, not a ranking):

- `stale_report`, `c_port` and `fast_timeline` passed in full in all ten runs.
- The two Swift builds missed hidden tests of `interp` in both runs, the same count each time (77 of 79 for
  SWIFT-ISTA-IQ3_S, 78 of 79 for SWIFT-Q4_K_XL); UD-Q4_K_XL and ISTA-IQ3_S passed all 79 twice. The result files
  hold the counts only, so whether the same tests failed is not known.
- With the guard out of the way, `config_parser` passed 75 of 75 on all five files in run 2.
- `db_migrate` dropped to 4 of 29 on both plain ISTA builds in run 2, after 29 of 29 on both in run 1: the same
  score on two files in one round, not a repeat per file. Without that task the run 2 totals of the five files are
  within 3 hidden tests of each other (328 to 331 of 331).

**Picking a file.** Part 1 is 15.54 GB (ISTA-IQ3_XXS) to 24.72 GB (the two Q4_K_XL builds), plus the 11.52 GB n-gram
table on disk; at a 65536 context they held 23.6 to 32.0 GiB resident (section 3; the xhard runs at 131072 did not
record it). The 15.5 and 16.6 GB builds passed 7 to 9 tasks per run, the 24.7 GB ones 8 or 9: within the noise of
one run. The Swift builds wrote 162K to 192K tokens per run and the three others 177K to 248K. Paired with the base
build of the same quantization in the same run, Swift wrote fewer tokens in all four pairs (8 to 28 % fewer): a hint
in the direction of Swift's claim of shorter reasoning, from two runs, not a measurement of it. Speed and energy per
file are the quick pass's (section 3), measured once per file, not these runs' columns. The default file per RAM
class stays as it is; nothing here was run on a 24 GiB Mac.

## 9. Effort, retries and self review on one build; unloading when idle

Apple M4 Max 48 GiB (macOS 27.0.1), 2026-12-19 12:41 to 17:12, llama.cpp 3a4d304 on Metal behind `redlite serve
--qwen4`, all four runs on the 100 W charger. The ten xhard tasks on SWIFT-ISTA-IQ3_S (no stops in section 8, and
the fewest tokens written over its two runs there), one run per setting: driver `delegate` at thinking `high` with
`--retries 1`, driver `review` (one round of self-review) at `high`, and driver `delegate` at `low` and at `xhigh`.
The rest as in section 8: back-to-back loop rule, 600 s tool-call timeout, 1200 s per task, context 131072, MTP
depth 2, temperature 1.0. Record: `benchmarks/m4max-dev86-qwen4-xhard-settings.json`; tables by
`scripts/dev/xhard_report.py` on the four result files and the two of section 8, with the decode rate and the GPU
joules per token written added. The first two rows are section 8's runs of the same build.

| Setting | Power | Tasks passed | Hidden tests (of 360) | Tokens written (K) | Prompt tokens evaluated (K) | Wall min | GPU kJ | Decode tok/s | GPU J/token | Stops |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| high, retries 0 (section 8, r1) | 48 W, battery draining | 7 | 352 (97.8 %) | 178 | 113 | 52 | 41 | 71.9 | 0.231 | none |
| high, retries 0 (section 8, r2) | 48 W, battery draining | 9 | 358 (99.4 %) | 172 | 98 | 53 | 39 | 74.4 | 0.229 | none |
| high, `--retries 1` | 100 W | 9 | 358 (99.4 %) | 179 | 72 | 36 | 65 | 97.2 | 0.361 | none, so no retry |
| high, self review (1 round) | 100 W | 8 | 353 (98.1 %) | 250 | 278 | 86 | 102 | 95.1 | 0.409 | none |
| low | 100 W | 9 | 357 (99.2 %) | 137 | 129 | 40 | 54 | 97.5 | 0.392 | none |
| xhigh | 100 W | 7 | 358 (99.4 %) | 308 | 186 | 78 | 112 | 96.3 | 0.365 | `worker_pool`: 1200 s limit |

Hidden tests passed per task:

| Task | high r1, r2 (section 8) | high, retries 1 | high, self review | low | xhigh |
|---|---|---|---|---|---|
| interp | 77/79, 77/79 | 79/79 | 77/79 | 76/79 | 79/79 |
| refactor_split | 32/32, 32/32 | 30/32 | 27/32 | 32/32 | 32/32 |
| stale_report | 18/18, 18/18 | 18/18 | 18/18 | 18/18 | 18/18 |
| c_port | 36/36, 36/36 | 36/36 | 36/36 | 36/36 | 36/36 |
| worker_pool | 16/16, 16/16 | 16/16 | 16/16 | 16/16 | 16/16 (over the limit) |
| db_migrate | 27/29, 29/29 | 29/29 | 29/29 | 29/29 | 28/29 |
| cli_report | 30/30, 30/30 | 30/30 | 30/30 | 30/30 | 30/30 |
| fast_timeline | 23/23, 23/23 | 23/23 | 23/23 | 23/23 | 23/23 |
| config_parser | 71/75, 75/75 | 75/75 | 75/75 | 75/75 | 74/75 |
| house_rules | 22/22, 22/22 | 22/22 | 22/22 | 22/22 | 22/22 |

**How to read it.**

- **One run per setting.** At temperature 1.0 a difference of one or two tasks is noise, and every failed task in
  these six runs lost at most 5 of its hidden tests or reached the time limit. Pass counts rank no setting.
- **Costs compare among the four new runs, not with section 8.** All 40 tasks decoded at 91.1 to 103.3 tok/s, the
  upper of the two levels of section 8; the two earlier runs of this build were at the lower one (66.0 to 84.0
  tok/s per task in r1, 68.7 to 100.9 in r2, one task above 91). At that lower level the run decoded about a
  quarter slower and its GPU spent about 36 % less energy per token written (0.23 against 0.36 J). The cause is
  still not measured. Tokens written do not depend on the power level: the three runs at `high` wrote 172K to 179K.
  The 100 W charger did not keep the battery up under the first run (45 % at 12:41, 19 % at 13:17), and the script
  waited 28 min with the server stopped before the review run; it did not wait before `low` and `xhigh`.
- **A task that passes every hidden test but reaches the limit counts as failed.** `xhigh` `worker_pool` passed 16
  of 16 at 1200 s. That task also took 945 s at `low` (120 s at `high`): in both runs the mean GPU power over the
  task was 6.8 W, so most of the time went to commands, not to writing; the event logs show the model running its
  own stress loops of the pool again and again.
- **The review driver gives each conversation its own limit.** The task, the review and the fix each get the time
  left (`--timeout` in `redlite delegate --review` behaves the same way). `refactor_split` ran 1715 s in all: 515 s of
  work, then a review stopped at 1200 s, so no fix round ran. It is counted on its score, 27 of 32.
- **The retry did not act.** With `--retries 1` no task was stopped, so this run is a plain `high` run, and the
  retry is still untested with a real pi.

**What the runs show** (one run each, observations):

- **Self review cost more and passed no more.** Against the `high` run of the same afternoon it wrote 1.4 times the
  tokens, evaluated 3.9 times the prompt tokens (the reviewer reads the work in a new conversation), used 1.6 times
  the GPU energy and 2.4 times the wall time, and passed 8 tasks against 9. The reviewer answered `LGTM` on 7 tasks,
  listed defects on `interp` and `db_migrate`, and reached the limit on `refactor_split`; after the fix `interp` was
  still at 77 of 79 and `db_migrate` at 29 of 29 (the scores before the fix are not recorded).
- **`xhigh` cost more and passed no more.** 1.7 times the tokens and the GPU energy of `high`, twice the reasoning
  characters (587K against 293K), 276 turns against 168, 2.2 times the wall time; 7 tasks passed, one of them lost
  to the time limit with every test passing, and 358 of 360 hidden tests, the same as `high`.
- **`low` passed as many tasks as `high` with fewer tokens.** 9 of 10 and 357 of 360, with 24 % fewer tokens and 17 %
  less GPU energy; its wall time was 13 % longer, because of `worker_pool` above.
- `interp`, missed by one to three tests in both runs of section 8, passed 79 of 79 at `high` with retries and at
  `xhigh`: on this build the miss is not systematic.

**For a caller.** One run per setting does not justify changing `redlite delegate`'s defaults, so they stay: keep
`--thinking high`; `low` is the documented choice when energy or time matters (it passed as many tasks here and in
seven runs on four builds, with fewer tokens, section 10; on the hard suite it was the fastest, section 4); `xhigh`
and `--review 1` cost 1.4 to 1.7 times the tokens and more than twice the wall time for no gain measured here, so neither is a default. A caller who picks `xhigh` should allow a longer
`--timeout`; one who picks `--review 1` should expect a task to run up to three times `--timeout`. `--retries 1`
costs nothing when nothing stops.

**The `claude` driver on three tasks.** After the invalid run (section 7), the `claude` driver (headless Claude Code
with supervisor model sonnet plans and reviews; the local model writes) ran the three tasks that plain `delegate` at
`high` failed at least once on this build: `interp`, `refactor_split`, `db_migrate`. Same build, settings and charger
as the runs above, 2026-12-19 17:17 to 17:34, one run (record `benchmarks/m4max-dev86-qwen4-xhard-settings.json`,
run `high_claude_3tasks`):

| Task | Hidden tests | Wall s | Delegations | Tokens written by Qwen4 | GPU kJ | Supervisor turns | Supervisor cost |
|---|---|---:|---:|---:|---:|---:|---:|
| interp | 79/79 | 368 | 1 | 29293 | 10.5 | 8 | $0.13 |
| refactor_split | 32/32 | 468 | 2 | 33942 | 12.1 | 12 | $0.38 |
| db_migrate | 29/29 | 132 | 2 | 8597 | 3.9 | 5 | $0.11 |

3 of 3 passed with every hidden test. One run of three tasks: each of them also passed in some plain `delegate` run
of the table above, so this shows the driver working on hard tasks, not that it passes more. The other seven tasks
were not run with it. The record lists no supervisor write to the tasks' files; in `interp` one supervisor shell
command wrote a probe script into a temporary directory.

**The speed bench on the stronger charger.** `qwen4_bench.py` repeated at 17:14 to 17:17 on the charger of these
runs (`pmset` reported a 70 W adapter at the start of each) agrees with section 3's quick pass, so those numbers
stand. Code / prose tok/s and prompt tok/s at 3440 tokens, against section 3: SWIFT-ISTA-IQ3_S 109.1 / 89.5 and
1104.8 (109.2 / 89.1 and 1139.1); ISTA-IQ3_S 106.8 / 87.9 and 1099.8 (110.7 / 91.3 and 1101.7); UD-Q4_K_XL 102.8 /
88.1 and 1102.0 (97.8 / 81.4 and 1054.1). The IQ3_S builds are within 4 %; UD-Q4_K_XL measured 5 to 8 % faster
here, which keeps it the slowest of the three on code.

### Unloading the model when idle

```bash
redlite serve --qwen4 --port 8080 --idle-unload 600     # the model leaves memory after 10 minutes without a request
```

The native server has the option too (dev88; `serve --qwen4 --native --idle-unload SECONDS`). With `--state-dir DIR` it
saves the conversation before it unloads and restores it for the next turn; without it the next turn reads everything
again. Its numbers, and what is not measured about repeated load cycles, are in
[REDLITE_DEV88_SERVICE.md](REDLITE_DEV88_SERVICE.md), B1. The rest of this section is about llama-server.

`--idle-unload SECONDS` passes `--sleep-idle-seconds SECONDS` to llama-server (not passed by default). Measured with
that llama-server option set to 45 s through `--engine-args`, before the launcher had the option, on the M4 Max at a
131072 context with MTP, 12:32 to 12:36 on the 100 W charger, by a small script: two requests of an 8-token
answer with thinking off; the server's resident set (`ps`), its `footprint` and the mean GPU power over 15 s; a wait
to 70 s after the last request; the same readings asleep; two more requests.

| File | Resident loaded / asleep | `footprint` loaded / asleep | GPU W loaded / asleep | Request warm | First request after sleep |
|---|---|---|---|---:|---:|
| ISTA-IQ3_S | 21.04 / 0.38 GiB | 4191 / 220 MB | 0.0 / 0.0 | 0.06 s | 1.50 s |
| UD-Q4_K_XL | 23.84 / 0.38 GiB | 4193 / 219 MB | 0.0 / 0.0 | 0.06 s | 1.92 s |

- **Unloading frees memory, not GPU power.** A loaded model that serves nothing drew 0.0 W on the GPU counter, as did
  a sleeping one; CPU power is not measured.
- **The reload ran with the files still in the file cache.** 1.5 and 1.9 s against 0.06 s warm; a
  reload from the SSD after the cache was evicted is not measured. The resident set counts the mapped model pages:
  how much of a loaded server's memory macOS could take back under pressure without the option is not measured
  either. The resident sets here follow two short answers; section 3's (24.6 and 28.5 GiB at 65536) follow 25.6K-token
  prompts.
- **Sleep drops the KV cache** (llama-server's documentation): the next turn of a `--session` reads its whole
  conversation again. Not measured.
- `GET /health` answers while the server sleeps and does not wake it (the pinned llama.cpp's server README and
  source), so `redlite delegate` finds a sleeping server and does not start a second one; not exercised in a run.
  The server `redlite delegate` starts by itself passes the option only when asked (`redlite delegate
  --idle-unload SECONDS` or `REDLITE_DELEGATE_IDLE_UNLOAD`, section 1).

## 10. Effort `low` against `high` on four builds

Apple M4 Max 48 GiB (macOS 27.0.1), llama.cpp 3a4d304 on Metal behind `redlite serve --qwen4`. Six more runs of the
ten xhard tasks at thinking `low`, 2026-12-19 21:49 to 2026-12-20 02:03, one after another
(`.deps/weekend/night5.sh`): UD-Q4_K_XL and ISTA-IQ3_S twice, SWIFT-Q4_K_XL once and SWIFT-ISTA-IQ3_S a second
time, so with section 9's `low` run there are two runs per build and one on SWIFT-Q4_K_XL. The rest as in section 8's
second run: driver `delegate`, retries 0, back-to-back loop rule, 600 s tool-call timeout, 1200 s per task, context
131072, MTP depth 2, temperature 1.0. The `high` side is section 8's two runs of the same four builds. Record:
`benchmarks/m4max-dev86-qwen4-xhard-settings.json`, `low_four_builds`; tables by `scripts/dev/xhard_report.py`.

| Build | Effort | Tasks passed r1, r2 | Hidden tests r1, r2 (of 360) | Tokens written (K) | Wall min | GPU kJ | Decode tok/s |
|---|---|---|---|---|---|---|---|
| UD-Q4_K_XL | low | 6, 10 | 353, 360 | 212, 189 | 42, 38 | 84, 78 | 97.2, 95.5 |
| UD-Q4_K_XL | high | 9, 9 | 285, 358 | 177, 244 | 36, 71 | 64, 53 | 93.6, 69.0 |
| ISTA-IQ3_S | low | 8, 9 | 354, 359 | 185, 176 | 36, 47 | 75, 69 | 96.7, 99.6 |
| ISTA-IQ3_S | high | 9, 8 | 285, 332 | 248, 221 | 72, 65 | 59, 56 | 72.1, 76.1 |
| SWIFT-ISTA-IQ3_S | low | 9, 10 | 357, 360 | 137, 130 | 40, 32 | 54, 50 | 97.5, 97.4 |
| SWIFT-ISTA-IQ3_S | high | 7, 9 | 352, 358 | 178, 172 | 52, 53 | 41, 39 | 71.9, 74.4 |
| SWIFT-Q4_K_XL | low | 7 | 356 | 135 | 34 | 57 | 95.7 |
| SWIFT-Q4_K_XL | high | 8, 8 | 356, 358 | 162, 192 | 55, 65 | 41, 58 | 73.3, 78.8 |

| Effort | Runs | Tasks passed | Hidden tests | Tokens written per run | Wall per run | GPU kJ per run |
|---|---:|---|---|---:|---:|---:|
| low | 7 | 59 of 70 (84.3 %) | 2499 of 2520 (99.2 %) | 166K | 38.3 min | 66.8 |
| high | 8 | 67 of 80 (83.8 %) | 2684 of 2880 (93.2 %) | 199K | 58.5 min | 51.5 |
| high, r2 only (the loop rule of the `low` runs) | 4 | 34 of 40 (85.0 %) | 1406 of 1440 (97.6 %) | 207K | 63.2 min | 51.6 |
| low / high | | | | 0.83 | 0.66 | 1.30 |

Per build, `low` wrote 0.95 (UD-Q4_K_XL), 0.77 (ISTA-IQ3_S), 0.76 (SWIFT-ISTA-IQ3_S) and 0.76 (SWIFT-Q4_K_XL) times
the tokens of `high`.

Hidden tests passed per task at `low` (UD-Q4_K_XL and ISTA-IQ3_S r1, r2; SWIFT-ISTA-IQ3_S section 9's run, then
this one; SWIFT-Q4_K_XL one run):

| Task | UD-Q4_K_XL | ISTA-IQ3_S | SWIFT-ISTA-IQ3_S | SWIFT-Q4_K_XL |
|---|---|---|---|---|
| interp | 78/79, 79/79 | 76/79, 78/79 | 76/79, 79/79 | 78/79 |
| refactor_split | 30/32, 32/32 | 32/32, 32/32 | 32/32, 32/32 | 32/32 |
| db_migrate | 26/29, 29/29 | 26/29, 29/29 | 29/29, 29/29 | 27/29 |
| worker_pool | 16/16, 16/16 | 16/16, 16/16 | 16/16, 16/16 | 15/16 |
| config_parser | 74/75, 75/75 | 75/75, 75/75 | 75/75, 75/75 | 75/75 |
| the other five | all passed | all passed | all passed | all passed |

**How to read it.**

- **The power level differs between the two sides.** All 60 tasks of the night (and section 9's `low` run) decoded
  at 85.9 to 108.0 tok/s, the upper of section 8's two levels; six of the eight `high` runs ran mostly at the lower
  one, on the 48 W charger (section 8). Tokens written do not depend on that. Wall time does (decode speed), and so
  does GPU energy per token written: 0.39 to 0.42 J per run at the upper level against 0.22 to 0.25 J in those six
  `high` runs.
  So the 0.66 for wall time and the 1.30 for GPU energy mix effort and power level and do not measure `low`. The one
  pair at the same level is SWIFT-ISTA-IQ3_S: its two `low` runs against section 9's `high` run with `--retries 1`
  (no task stopped, so a plain `high` run, 100 W): 0.74 times the tokens, 0.80 times the GPU energy, 1.01 times the
  wall time.
- **Power during the night.** One charger the whole night, but `pmset -g ac` read 100 W at 21:49 (battery 75 %) and
  70 W at 02:03 (battery 38 %). The battery was at 19 % at 00:53, and the last run (ISTA-IQ3_S r2) started after a
  22 minute wait with the server stopped for it to reach 45 %. The charger delivered less than the load for part of
  the night, so wall time and GPU energy of the later runs (SWIFT-Q4_K_XL r1 on, at least) may be power-limited; their
  per-task decode rates stayed at the upper level. Pass counts are not affected.
- **Wall time is not only writing.** Some tasks spent most of their time in commands: `fast_timeline` 710 s with 74 s
  of decoding (ISTA-IQ3_S r2), `c_port` 468 s with 49 s (SWIFT-ISTA-IQ3_S r2), the `worker_pool` stress loops of
  section 9.
- **The `high` hidden-test share is lowered by r1's loop rule.** It stopped `config_parser` at 0 of 75 on UD-Q4_K_XL
  and ISTA-IQ3_S (section 8); r2 used the rule of the `low` runs. Against r2 alone the two efforts are 84.3 % and
  85.0 % of tasks, 99.2 % and 97.6 % of hidden tests.
- **The failures at `low` were near misses.** Each of the 11 failed tasks lost 1 to 3 hidden tests (`interp` 5 times,
  `db_migrate` 3, `refactor_split`, `worker_pool` and `config_parser` once); none was stopped by the loop guard or the
  tool-call timeout, and none reached the 1200 s limit. At `high`, r2's misses include `db_migrate` at 4 of 29 on
  ISTA-IQ3_S.

**What the runs show.** In these runs `low` passed as many tasks as `high`: 59 of 70 (84.3 %) against 67 of 80
(83.8 %), writing 0.83 times the tokens over all builds (0.76 to 0.95 per build). The spread between two runs of one
setting on one build is larger than any difference between the settings: UD-Q4_K_XL at `low` passed 6 and then 10.
So this does not rank the two efforts. The wall time and GPU energy across the two records are not a comparison of
efforts (above); at the same power level, on one build, `low` used about a fifth less GPU energy in the same wall
time.

**Decision.** The default of `redlite delegate` stays `--thinking high`: every earlier measurement in these notes
used it, and these runs do not show `low` better. `low` is the documented choice when energy or time matters: as
many tasks passed in seven runs, fewer tokens written, less GPU energy at equal power. `xhigh` stays rarely worth it
(section 9).

The `qwen4_xhard_settings` chart shows section 9's runs on SWIFT-ISTA-IQ3_S only: the four-build `low` and `high`
runs ran at different power levels, and a chart of their energy would compare that, not the efforts.

## 11. The native server

`redlite serve --qwen4 NAME --native` runs Red Lite's own Qwen4 runtime (`redlite-qwen4-server`, built by
`make native`) behind the same OpenAI API, without llama.cpp ([REDLITE_DEV86_QWEN4_PLAN.md](REDLITE_DEV86_QWEN4_PLAN.md),
section 8). The callers above need almost no change: the endpoint, the model id `qwen4-35b-a3b`, `GET /health`, the
four efforts (and `none`), `reasoning_content` and the OpenAI `tool_calls` are the same. From 0.11.0 it also answers
`POST /v1/messages`, the Anthropic Messages endpoint (no images, no token counting; tried with one Claude Code task only,
no Anthropic SDK client; [REDLITE_DEV87_SERVER.md](REDLITE_DEV87_SERVER.md)). `redlite delegate` finds a running server
on its port, and from 0.11.0 `redlite delegate --native` (or `REDLITE_DELEGATE_NATIVE=1`) starts this one itself
(section 1). With `--native` the window it tells pi is the native server's default; without it 131072, so pass
`--context` when a running native server has less (for pi by hand, `redlite setup-pi --qwen4 --context 131072`).

The launcher's defaults from 0.11.0 on a Mac of 40 GiB or more: a 131,072 context (65,536 before, and still below 40 GiB,
[REDLITE_DEV87_CONTEXT.md](REDLITE_DEV87_CONTEXT.md)), 18432 MiB of expert cache, and MTP with two drafts behind a
first-draft gate (`--mtp-depth 2 --mtp-pmin1 0.7`; one draft before; the same ids). `--engine-args --mtp-depth 1
--mtp-pmin1 0` restores one draft and `--context 65536` the old window; `--cache-mib`, `--batch` (2048 prompt tokens per
chunk, 512 before) and `--no-mtp` change the others. `--state-dir DIR` keeps session state on disk
([REDLITE_DEV87_STATE.md](REDLITE_DEV87_STATE.md)); `--kv f16` is opt-in and not parity-exact (the default is float32).
`--idle-unload SECONDS` works here too (dev88, section 9). `--engine-args` passes the rest to
`redlite-qwen4-server`, which takes only its own options (`redlite-qwen4-server --help`): the request defaults
`--max-tokens`, `--temperature`, `--top-k`, `--top-p`, `--min-p`, `--presence-penalty` and `--frequency-penalty`;
`--mtp`, `--mtp-depth`, `--mtp-pmin`, `--mtp-pmin1`, `--state-dir`, `--state-max-mib`, `--kv`, `--queue`, `--no-reuse`,
`--threads` and `--api-key-file`; and `--ple`, `--host`, `--port`, `--context`, `--cache-mib` and `--batch`, which the
launcher sets. Any other option, a llama-server one included, makes it exit at once with its usage (exit code 2). The API
key works as in section 2: `--api-key-file FILE` (or the same through `--engine-args`) makes every request but
`GET /health` need `Authorization: Bearer KEY` or `x-api-key: KEY`, and the launcher refuses to bind it beyond 127.0.0.1
without one.

```bash
make native                                            # builds .deps/redmetal/redlite-qwen4-server
redlite serve --qwen4 ista-iq3s --native --port 8080   # ISTA-DASLab IQ3_S with a borrowed n-gram table
redlite delegate --cwd PROJECT "the task"
```

Smoke on the M4 Max 48 GiB (2026-12-20, battery 80 %, 100 W; ISTA IQ3_S, the launcher's settings; `agent_eval.py
--qwen4 --suite hard --tasks two_bugs,explain_kv_pad --thinking low --driver pi`, one run): both tasks passed.
`two_bugs` took 271.7 s, 14 requests, 250,770 prompt tokens of which 229,895 reused, 4,808 written;
`explain_kv_pad` 16.1 s, 3 requests, 6,636 prompt tokens (3,570 reused), 404 written. The server decoded 29.7 tok/s
over the run and prefilled 264 tok/s: agent prompts are 12K to 25K tokens, and past 2048 positions the native
decode chooses the attention blocks on the CPU, syncs once more per token and runs without drafts. llama.cpp
decoded 99.8 tok/s on the same suite (section 5, UD-Q4_K_XL), so it stays the default; the native server is for
runs that should not depend on a third-party engine, and the place where the long-context work (PLAN, stage 6)
will show.

**After stage 6** (f264630: block choice past 2048 positions on the GPU, split-K attention over the kept positions
in decode and prefill, MTP drafts past 2048; PLAN, section 9). The same smoke, the same launcher settings, one run
(2026-12-20 12:14 to 12:16, battery 80 %, 100 W): both tasks passed. `two_bugs` 85.8 s (was 271.7), 11 requests,
171,636 prompt tokens (148,864 reused), 2,801 written; `explain_kv_pad` 9.8 s (was 16.1), 4 requests, 8,717 prompt
tokens (5,890 reused), 333 written. The server decoded 71.0 tok/s (was 29.7) and prefilled 510 tok/s (was 264);
1,678 two-token MTP passes kept the draft in 1,465, with no single steps. `two_bugs` wrote fewer tokens this time
(2,801 against 4,808), so its wall time is not a like-for-like comparison; the server's rates are.

The whole hard suite once more right after (12:16 to 12:21, battery 80 to 79 %, 100 W): 5 of 6, 286.6 s of task
time in all, server decode 71.5 tok/s over 11,970 tokens, prefill 665 tok/s, 6,554 MTP passes with 5,436 drafts
kept. `two_bugs` failed (192.7 s, 8 turns, the last one reasoning without an answer, 11 test failures left); on
llama.cpp the same task wandered off in 2 of 8 runs (section 5). llama.cpp ran the suite in 286 and 291 s per run,
12 of 12 over two runs (UD-Q4_K_XL, 99.8 tok/s with drafts).

On 2026-12-20, before dev87, that made the native server a reasonable sub-agent backend on this Mac: the same suite
in about the same time as llama.cpp, at 71 tok/s of decode against llama.cpp's 100, from one run each. llama.cpp
stays the default (faster decode and prompt, a 262K context where the native server started at 65536, more runs
behind it); the native server is the choice when the run should not depend on a third-party engine. The release
0.11.0 figures are in the scope boundary and in [REDLITE_DEV87_ENGINES.md](REDLITE_DEV87_ENGINES.md).

## Scope boundary

- Every number is from one Apple M4 Max 48 GiB (macOS 27.0.1) through llama.cpp 3a4d304 on Metal, except section 11 and
  the native-server runs of dev87 (section 1, macOS 27.3.1; section 6, the cut answers of 2026-12-24). Nothing was run
  on a 24 GiB Mac, and nothing can be until another one is available (the M4 Pro 24 GiB test machine is gone since
  2026-12-20).
- The sweeps (reasoning effort, speculation) ran once per setting, and the quick pass ran the hard suite once per
  file. That suite is saturated; none of these runs ranks efforts or files on quality. The xhard runs of efforts,
  retries and self review (section 9) ran once per setting on one build and rank no setting either, and the seven
  `low` runs on four builds (section 10) do not rank `low` against `high`: two runs of one setting on one build
  differed by four tasks.
- The loop guard, the tool-call timeout and the retries are tested with fake pi scripts only. The retries have not
  acted in a real run (the one xhard run with `--retries 1` stopped no task), and the loop guard's rule has not met
  a real loop: in the second xhard run and in sections 9 and 10 it stopped nothing in 150 tasks.
- The `claude` driver was smoke-tested on one task; its full xhard run is invalid (the supervisor's account had
  reached its usage limit), and a later run of three xhard tasks passed 3 of 3 (section 9). That is one run of three
  tasks, each of which plain `delegate` also passed in some run: the supervised comparison is not measured. The `delegate` driver ran the xhard suite
  twice on five files, three more times on one and six more times at `low` on four; the `review` driver ran it once,
  with one round.
- GPU energy is the GPU counter only; the CPU and memory counters do not move without root on macOS 27.
- The KL divergence of the Swift builds is a distance from the base model, mixing quantization and fine-tuning.
- No caller other than pi and the evaluation's headless Claude Code ran against the server in these notes; Hermes'
  configuration was not changed, and no run over the network with an API key is recorded.
- Red Lite's native Metal decode of Qwen4 matches its CPU reference on two files over short prompts and on ISTA
  IQ3_S over 2551 tokens and, after stage 6, over 4248 (M4 Max, [REDLITE_DEV86_QWEN4_PLAN.md](REDLITE_DEV86_QWEN4_PLAN.md),
  stage 3 and section 9). In release 0.11.0 (dev87, macOS 27.3.1, ISTA IQ3_S, every expert resident) it decodes about
  74.5 tok/s without MTP, 92.6 on code and 83.3 on prose with one draft; on 2026-12-23, both engines on the same day,
  code at 74.6 tok/s against llama.cpp's 76.2 without drafts, 93 against 95 with one and 98 against 111 with two
  (`docs/REDLITE_DEV87_ENGINES.md`). In this file only section 11 (two smokes and one hard-suite run, one run each, ISTA
  IQ3_S only), the dev87 run of section 1 and the cut-answer runs of section 6 ran on it.
- The speed bench repeated on the stronger charger (section 9) is one more median of three per build, on three of
  the five builds.
- The xhard suite ran twice per file on five builds (section 8). The two runs used different loop rules, so they
  are not two samples of one setup, and with one run per file per round they rank no file. Their wall time and GPU
  energy were taken under a power state that was not controlled and do not compare files.
- In those 100 tasks the retries were off (`--retries 0`); whether the tool-call timeout acted in any of them, or in
  the 40 tasks of section 9, is not recorded in the result files.
- Section 9's four runs were all on the 100 W charger and decoded at the upper level; their wall time and GPU energy
  compare with each other, not with section 8's runs.
- Section 10's six night runs used one charger whose reading fell from 100 W to 70 W while the battery drained; their
  wall time and GPU energy from SWIFT-Q4_K_XL r1 on may be power-limited, and against section 8's `high` runs they
  mix effort and power level. Only their pass counts and tokens written compare with `high`.
- With llama-server, `--idle-unload` is tested by its command line only (`tests/test_qwen4.py`). The measurement of section 9 used the
  same llama-server option through `--engine-args`, with the model files in the file cache; a reload from the SSD,
  the cost of a dropped KV cache and a sleeping server found by `redlite delegate` are not measured.
- `redlite delegate --build` and `--idle-unload` are tested by the command line of the server they start
  (`tests/test_worker.py`, with a fake pi and no server started), and one real run used both on 2026-12-21 (Quick
  start); no record says whether its server then unloaded after 300 s. The 3 to 17 s start
  times come from the evaluation scripts' readiness loops, not from a dedicated measurement.
