# dev88: an always-on local endpoint

Status: B3 (the login service) and B4 (`setup-pi --base-url`) are implemented and tested without a model and without
launchd. B1 (idle unload in `redlite-qwen4-server`, and its port taken before the model loads) is implemented and checked
on a real model on the M4 Max 48 GiB. B2 (the launcher and `redlite delegate`) is implemented and tested without a model.
`service install` still refuses `--native`: no work package names who lifts that. No hand test has been run: nothing was installed on a Mac.

The plan is [REDLITE_DEV88_PLAN_B_SERVICE.md](REDLITE_DEV88_PLAN_B_SERVICE.md).

## B3. The login service

`redlite service` writes a per-user LaunchAgent (`~/Library/LaunchAgents/com.redlite.server.plist`) whose program is
the engine command `redlite serve --qwen4` would run, so launchd and not Python is the server's parent: the server
starts at login and launchd starts it again after a crash. The code is `redlite/service.py`.

```bash
redlite service install [--keep-awake] [--no-api-key] [--dry-run] -- --qwen4 NAME --api-key-file FILE
redlite service status                # installed, loaded, what /health answers, the log's path
redlite service logs [-n N] [-f]      # ~/Library/Logs/redlite/server.log
redlite service restart [--dry-run]
redlite service uninstall [--dry-run] # logs and models stay
```

The part after `--` is what one would type after `redlite serve`; every check and note of `serve` applies to it. All
paths in the plist are absolute. An `--engine-args` value that names a relative path is refused. Without
`--api-key-file` the install needs `--no-api-key` and a loopback `--host`; both are read from the built command, since
the engine takes the last `--host`. A port another program holds is refused before anything is written.

Also refused: `--native` (until B1: that server loads its model before it takes its port, so under launchd a taken port
or a bad `--state-dir` would reload the model every minute; `redlite serve --qwen4 NAME --native` by hand still works),
`--host ::1`, `--hf-token`, `-hft` and every `--api...` option but `--api-key-file`. `--host localhost` is installed as
`127.0.0.1`. The names of the copied `RL_` variables are printed, never their values. The log grows while the service
runs; `redlite service restart` (and `install`) rotates it.

`redlite delegate` on a port the loaded service serves (127.0.0.1, 0.0.0.0 or `::`) starts no server of its own: it
runs `launchctl kickstart` once, which starts a cleanly stopped job and leaves a running one alone, and waits for
`/health`.
It tells pi the context on the service's command line and prints one note naming the options the service overrides
(`--build`, `--context`, `--native`, `--state-dir`, `--idle-unload`). If `kickstart` fails it does not wait.

| Plist key | Value | Why |
| --- | --- | --- |
| `Label` | `com.redlite.server` | |
| `ProgramArguments` | the engine command; with `--keep-awake`, `/usr/bin/caffeinate -s` in front | |
| `RunAtLoad` | true | starts at login |
| `KeepAlive` | `SuccessfulExit` false | restart after a crash, not after a clean stop |
| `ThrottleInterval` | 60 | a server that cannot start tries once a minute |
| `ExitTimeOut` | 30 | a generation gets time to end |
| `ProcessType` | `Interactive` | unset, launchd limits CPU and disk (man launchd.plist) |
| `Umask` | 63 (077) | the log may quote requests |
| `StandardOutPath`, `StandardErrorPath` | `~/Library/Logs/redlite/server.log` | one file; `install` and `restart` rename it `server.log.1` above 10 MiB |
| `EnvironmentVariables` | `PATH` with Homebrew, and the installing shell's `RL_` variables | nothing else is copied |

| Command | Exit code |
| --- | --- |
| `install` | 0 installed, `/health` answers and the job is running (or `--dry-run`); 1 `launchctl bootstrap` failed (no GUI login session is named), the old job did not stop, no answer within 600 s or the server was started twice, `/health` answered while the job is not running, or `/props` without a key did not answer 401; 2 refused (usage, `--native`, `--host ::1`, no key or a bad key file, a secret on the command line, busy port, also 10 s after the old job left, a `--port` outside 1 to 65535, a relative path, a check of `serve`); 130 Ctrl-C while waiting for `/health` |
| `uninstall` | 0, also when nothing was installed; 1 the job is still loaded after `bootout` (the plist stays) |
| `restart` | 0 asked, without waiting; 1 `launchctl` failed; 3 not installed |
| `status` | 0 `/health` answers; 1 installed or loaded without an answer (also a loaded job without its plist), or `/props` without a key did not answer 401; 3 neither |
| `logs` | `tail`'s; 1 when there is no log yet |

Of `launchctl print` two lines are read, `state` and `runs`; where they are missing nothing changes. A job that stays
loaded after a failed or interrupted `install` is named in the message, with the two commands that show and stop it.

Things later packages should know:
- `_serve_qwen4` is now `run_qwen4_server(_qwen4_cmd(args), args.dry_run)`: a new option or check of `serve --qwen4`
  belongs in `_qwen4_cmd`, and then the service has it too.
- `launchctl` and `tail` are run by their bare names. The tests put a fake `launchctl` first on PATH; an absolute path
  in the code would reach the real launchd of the machine that runs them.
- B1 has moved the native server's bind before the model load, so `service install` can accept `--native`. Nobody has
  lifted the refusal yet: it is in `redlite/cli.py` and `redlite/service.py`, which B1 does not touch.
- A forgotten `--` gives argparse's `unrecognized arguments: --qwen4` (exit 2), not the service's own message.
- `uninstall` and a reinstall wait 40 s for `bootout`; a job still loaded then keeps its plist and the command fails.

Tested: `tests/test_service.py` (a fake `launchctl`, a temporary `HOME`, a fake model file, a fake HTTP server),
`tests/test_key_file.py`, two tests in `tests/test_worker.py`, one in `tests/test_qwen4.py`. On the M4 Max 48 GiB (2026-12-25, macOS 27.3) `install
--dry-run --no-api-key -- --qwen4 ista-iq3s --native` (before the review refused `--native`) with the real models folder and native binary printed a plist
that `plutil -lint` accepts, three notes about protected folders (the checkout is under `~/Downloads`), and left
`~/Library/LaunchAgents` unchanged.

Hand tests, for the owner to start (they install a login item and load the model; nothing else on the GPU). Tests 5
and 7 wait for B1, and so does every test of the native server as a service (`--native`): "after B1".

| # | Test | Passes when | Result (date, what happened) |
| --- | --- | --- | --- |
| 1 | Install from a checkout under a protected folder, then from a copy outside one | It starts, or the prompt it needs is named; which program the prompt names | |
| 2 | `ps -o ppid= -p PID` of the server; `launchctl print` read by eye | Parent is 1; exit timeout 30, interactive | |
| 3 | `restart` and `uninstall` during a long prompt, without and with `--keep-awake` | Gone within 30 s, memory back, the engine's clean shutdown in the log both ways (after B1, with `--native`: `shut down cleanly`) (`caffeinate` runs the server under the PID launchd knows and is itself its child), and `pmset -g assertions` no longer lists the assertion | |
| 4 | `kill -9` the server; then a bad `--engine-args` option | Restarted within 60 s; one try a minute, visible in `logs` | |
| 5 | After B1, `--native`: another program on the port while the service starts; `redlite serve` while it loads and while it runs | One try a minute, each ending in `cannot listen` within a second and without the model's memory (B1); `serve` refuses at once both times (B2) | |
| 6 | A request with the screen locked, with the display asleep, after fast user switching | Answers, same decode tok/s in the log | |
| 7 | First request after 1 h and after 8 h idle, then under memory pressure; with and without `--idle-unload` (llama.cpp; `--native` after B1) | Time to first token, footprint and swap noted | |
| 8 | Idle sleep on power with and without `--keep-awake`; on battery; lid closed and opened | A request after wake answers | |
| 9 | Restart the Mac | Nothing before login, the server after it | |
| 10 | Log out and in | The engine shuts down cleanly, then starts again | |
| 11 | The same prompts to the service and to `serve` in a terminal, alternated, three each | Decode within 2 % | |
| 12 | From a second machine through Tailscale Serve (B4's recipe) | 401 without the key; a streamed answer after a prompt long enough for pings; `/v1/messages` | |
| 13 | `redlite delegate` right after `restart` | It waits, one server process | |
| 14 | `make native`, then `restart`; a Homebrew upgrade | No new prompt, or which one | |
| 15 | The item's name under Login Items; switch it off, then `status` and `install` | What they print | |
| 16 | `kill` the server's PID (a clean stop), wait 2 minutes, then `redlite delegate` | It stays stopped until `delegate`, which starts the service and uses it; one server process | |

## Review after the merge

An independent review of the merged code; each fix has a test with the fake `launchctl`.

1. A taken port would have reloaded the native model every minute: `install` refuses `--native`; and `/health` from another server is no longer reported as our own (the job must be running).
2. `uninstall` deleted the plist of a job still loaded: it keeps it, says what to try and exits 1.
3. A failed or interrupted `install` left launchd retrying silently: it says so, and stops waiting once the server was started twice.
4. `status` advised a `restart` that kills a load in progress: it says the model may still be loading.
5. A reinstall gave up on a port the old process had not closed yet: it waits 10 s, then says the old service was stopped.
6. `--host localhost` bound ::1, where `delegate` does not look: installed as `127.0.0.1`; `::1` is refused.
7. The port check for `::` missed an IPv4 listener: it probes 127.0.0.1 and 0.0.0.0 too.
8. A plist deleted by hand confused `uninstall`, `install` and `status`: each now names the loaded job.
9. `delegate` silently ignored its options beside a service: it uses the service's context, names what is overridden, and does not wait after a failed start.
10. `--apikey` and `--hf-token` reached the plist: refused; the names of the copied `RL_` variables are printed.
11. The log is rotated only by `install` and `restart`: said here and in `redlite service logs --help`.
12. `restart` of a loaded job did not `enable` it: it does.
13. A missing GUI session looked like a failed job: it is named, and `restart` is not advised.
14. Tests passed because `/health` and `bootout` always succeeded: the fake `launchctl` can now fail, linger and report a job that is not running.

## Key file checks

What the engines do with `--api-key-file`, read in the sources on 2026-12-25:

- The native servers refuse a bad file themselves (`rl_server_read_api_key`, `native/redlite_native_server.c`, line
  2482): missing, unreadable, an empty first line, longer than 512 bytes, a byte that is not visible ASCII. They read
  the first line only and trim blanks and carriage returns (lines 2490 to 2501).
- llama-server at the Qwen4 pin (`common/arg.cpp`, lines 3571 to 3584) skips empty lines and lines that start with
  `#`, trims nothing and takes every other line as a key. With no key left the middleware lets every request through
  (`tools/server/server-http.cpp`, line 349). So an empty key file served without a key.
- `GET /props` without a key answers 401 on both when a key is set: the native core checks the key before routing for
  everything but `GET /health` and `/v1/health` (lines 1557 and 1631); in llama-server `/props` is not among the
  public endpoints (`server-http.cpp`, lines 338 to 345 and 354), and while the model loads it answers 503, as
  `/health` does.

What Red Lite does (`redlite/cli.py`, `redlite/service.py`; tested without a model):

- `serve`, `service install` and `delegate` accept a key file only when it is a regular, readable file of at most 4096
  bytes whose first line is 1 to 512 bytes of visible ASCII, not starting with `#`, with nothing but empty lines after
  it. The same for every `--api-key-file` inside `--engine-args`. The refusal never shows the content. A file with two
  keys, which llama-server itself would take, is refused.
- `service install` refuses `--api-key`: the key would be in the plist, which every user can read.
- Every subcommand refuses `--api-key` and its short forms before argparse, which printed the key in its error line.
- With a key file, `service install` (after `/health` answers) and `service status` ask `/props` without a key and exit
  1 on anything but 401. `install` leaves the service loaded then, and the line says how to stop it. `--no-api-key`
  skips this.
- Not covered: `LLAMA_API_KEY` and `LLAMA_ARG_API_KEY_FILE` in the environment of a `serve` in a terminal (the plist
  does not carry them), and a key file that changes after the check, until the server reads it at its next start.

## B4. Other machines

`redlite setup-pi [--qwen4] --base-url URL` points pi at a server behind an HTTPS address; the way to such an address
with Tailscale Serve, the server still on 127.0.0.1, is in
[REDLITE_DEV86_SUBAGENT.md](REDLITE_DEV86_SUBAGENT.md), section 2, "From another machine through Tailscale Serve".

## B1. Idle unload in `redlite-qwen4-server`

`redlite-qwen4-server MODEL ... --idle-unload S` closes the model after S seconds without a request and opens it again
for the next one. The default, 0, never does. `redlite-server` (Qwen3) refuses the option with exit 2.

**While the model is out.** The process, its port and the tokenizer stay. `GET /health` answers at once with
`"status":"ok"` and `"loaded":false`; `/v1/models`, `/props` and token counting answer too, and none of them loads the
model. A chat request loads it first and waits; a streaming client gets the usual pings meanwhile. If the load fails, that request gets
HTTP 500 `the model could not be loaded: WHY` and the next one tries again. A model file or table whose size or date
changed since the start is refused that way: restart the server. An interrupt during a load waits for the load to end.

**What is written to disk.** With `--state-dir`, at each unload: the state of the whole conversation, and the state at
the end of the last prompt, 50.7 KiB per token each with `--mtp`; a file that exists is not written again. When the two
together are above `--state-max-mib` (default 8192, reached from about 82,000 tokens), only the second is written. The
next turn restores the longest match and reads only what is new. Without `--state-dir` nothing is written, and the next
turn reads its whole prompt again.

**The port first.** The server binds its port before it opens the model, and starts to accept after it. A busy port ends it
at once with `cannot listen on HOST:PORT` and exit 1, before it reads the model file.

**Log.** `model unloaded after S s without a request (N since start)` counts the unloads; `model loaded again in N ms`.

**Measured** with one run of the check, a field observation and not a benchmark: Apple M4 Max 48 GiB, macOS 27.3.1
(26C91), 2026-12-25 21:43, `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf` with the n-gram table of UD-Q4_K_XL,
18432 MiB of experts, context 131072:

```bash
python3 scripts/dev/qwen4_server_check.py MODEL --ple TABLE --mtp --mtp-depth 2 --mtp-pmin1 0.7 --unload
```

| | |
| --- | --- |
| Footprint, model loaded | 24.61 GiB |
| Footprint, unloaded, cycles 1, 2, 3 | 0.22, 0.22, 0.22 GiB |
| Reload (server log), four of them | 2794, 2613, 2620, 2603 ms |
| Time to first token of the turn after a reload, 88 tokens, 63 of them restored from disk | 3532, 3707, 3379 ms |

The file cache was warm: a reload after macOS has dropped the file from memory has to read it from the SSD and is not measured.
The times come from a day on which this Mac's GPU was held back (about 40 instead of 74 tokens/s in a separate probe,
last read at 21:34), so they are not a speed claim. The answers after every reload were the same as a server's that never unloaded.

**What the first run found.** On its first run (2026-12-25, 21:30, same command) the check failed: 6.70, 19.56 and
26.05 GiB stayed after the three unloads. Two causes, both older than this option and harmless while a model was opened
once per process:

- The CPU reference's K/V, never touched beside the Metal backend, came from `calloc`. macOS keeps a freed block of
  that size and counts it as the process's memory, and the next `calloc` clears it: from the second open on, all of it
  was resident (6.4 GiB at 131072 positions). It now comes from `mmap` and goes back with `munmap`.
- `buffer.contents` on a thread without an autorelease pool, which the server's worker is, keeps the buffer until the
  thread ends. Saving or loading a state left the whole Metal state behind. All such reads go through `q4m_host` now.

`redlite-qwen4-metal-test` has a check for both without a model: four open, save and close cycles at 65536 positions on
a thread without a pool, compared with what the first one leaves. With either fix taken out it fails at the second
cycle, with 226 and 305 MiB more.

**Not measured.** Many cycles. The two runs of the check loaded the model twelve times in all (2026-12-25, macOS
27.3.1), without a GPU error. A server with `--idle-unload 900` in normal use makes several cycles a day, for weeks. The
first GPU panic of this Mac came on macOS 27.0.1 after dozens of loads and unloads of 17 to 29 GiB, a state recorded as
"not proven to matter" ("Kernel panics in the GPU driver" in [WHAT_DID_NOT_WORK.md](WHAT_DID_NOT_WORK.md)). A load that
fits only by pushing other programs into swap is not noticed. Nothing for 24 GiB.

Tested without a model: `tests/test_native_server_idle.py` (the echo backend: unload, reload, pings, failed loads,
`/health`, the port), and a session saved, closed, opened and loaded three times in `redlite-qwen4-metal-test` with
bit-identical logits.

Checked on the same Mac and model files after the change (2026-12-25 and 26): `qwen4_server_check.py --mtp --mtp-depth 2`
YES, `--state --mtp` YES, `qwen4_metal_check.sh --long` with 18432 MiB, all fifteen lines OK.

## B2. Launcher and delegate

**Idle unload.** `redlite serve --qwen4 [NAME] --native --idle-unload S` and `redlite delegate --native --idle-unload S`
(or `REDLITE_DELEGATE_IDLE_UNLOAD`) give the option to the native server; without `--native` llama-server gets
`--sleep-idle-seconds`, as before. Without `--qwen4` the option is refused (exit 2): the Qwen3 servers keep their model,
and until now it was ignored without a word. With `--native` and no `--state-dir`, `serve` prints one note: the
conversation is lost at each unload and the next turn reads its whole prompt.

**A busy port.** `serve --qwen4` looks at its port, the last `--port` of the command, also one inside `--engine-args`,
before it starts the engine, and ends with exit 2 when somebody holds it. Both engines hold their port while they load,
so a second `serve` during the first one's load is refused too, and so is one next to a login service. `--dry-run` does
not look.

**Which build.** `serve --qwen4 --native` without a name takes the first of these on disk, whatever the RAM:

1. ISTA-DASLab IQ3_S, ISTA-DASLab IQ3_XXS, Swift IQ3_S (`qwen4-ista-iq3s`, `qwen4-ista-iq3xxs`, `qwen4-swift-iq3s`);
2. what llama.cpp's default would be: UD-Q4_K_XL, else UD-Q6_K_XL, from 40 GiB of RAM, UD-IQ3_XXS below;
3. Swift Q4_K_XL (`qwen4-swift-q4`);
4. any other build in the folder.

So a Mac with both files now runs ISTA IQ3_S with `--native`, where it ran UD-Q4_K_XL: the native defaults were measured
on that file, and 18432 MiB hold all of its experts. The default without `--native` is unchanged.

**Stopping.** SIGTERM to the launcher (`kill`) goes on to the engine, and the launcher ends with the engine's exit code;
before, the engine stayed. A `delegate` that is interrupted stops pi and the commands pi runs. A server that `delegate`
started is stopped when it does not answer in 600 s, or when `delegate` is interrupted while it loads: SIGTERM, 30 s,
SIGKILL. One that answered is left running, as before.

| `redlite delegate` ends with | When |
| --- | --- |
| 130 | Ctrl-C |
| 143 | SIGTERM |
| 1 | also when another server is on the port (`DELEGATE FAILED`) |

The other exit codes are unchanged.

**One server per port.** While `delegate` starts a server it holds a lock on `~/.cache/redlite/qwen4-server-PORT.lock`. A
second `delegate` waits for that server and uses it. It also waits, and starts nothing, while any other program holds
the port: a server started by hand may still be loading. The file stays there and means nothing by itself: the kernel
frees the lock when its owner ends.

**Whose server it is.** `delegate` asks before it uses a server on its port, without the key, and refuses a stranger with
`port P is taken by another server (WHY): stop it or pass another --port`:

| `GET /health` | `GET /v1/models` | What `delegate` does |
| --- | --- | --- |
| no connection, or no answer within 3 s | not asked | goes on: nobody there, or a server still loading |
| names `qwen4-35b-a3b` | not asked | uses it |
| names another model | not asked | refuses: `it serves MODEL` |
| names no model (llama-server, an older Red Lite), or is not a 200 | lists `qwen4-35b-a3b` first | uses it |
| the same | lists another model first | refuses: `it serves ID` |
| the same | 200 without a model, or 404 | refuses: `it is not a Red Lite server` |
| the same | 401, another status, no connection | goes on: it cannot be told, pi's request will say |

**Tested** without a model: `tests/test_runner.py`, `tests/test_qwen4.py`, `tests/test_worker.py` (real signals to a
real `redlite delegate` with a fake pi; the rest with mocks and a fake HTTP server). Tried by hand on the M4 Max
48 GiB (macOS 27.3.1, 2026-12-26) with a script in place of llama-server and of pi: two `delegate` calls at once started
one server and both finished; `serve` on that port ended with exit 2; `kill` of the launcher and of a `delegate` whose
server was loading left no process. Not tried: any of this with a real model.

**Known limits.**
- A SIGTERM that reaches the launcher in the milliseconds between its start of the engine and the engine's process id
  ends the launcher with 143 and can leave the engine.
- A program on the port that holds it and never answers `/health` (or does not speak HTTP) is taken for a loading server:
  `delegate` waits its whole 600 s, then fails. So does a port this user may not bind.

## Scope boundary

- Implemented: `redlite service` (B3), `delegate` waiting for it, `setup-pi --base-url` with its recipe (B4),
  `redlite-qwen4-server --idle-unload` (B1), and the launcher and `delegate` around both engines (B2).
- An independent review found the fourteen points above before any run against the real launchd; that run is still the
  owner's. What `launchctl print` writes was read for another job of this Mac (macOS 27.3), never for this service.
- Tested without a model and without launchd: the plist, the order of the `launchctl` calls, the port check and the
  exit codes, against a fake `launchctl`; the provider file `setup-pi --base-url` writes (`tests/test_cli.py`).
  Whether launchd does what the plist says is not tested until the hand tests are run, and no run through Tailscale
  Serve is recorded.
- Not measured: Metal from a LaunchAgent with a locked screen. No speed number. Nothing for 24 GiB.

## Entries for shared files

B3 and B4: moved into CHANGELOG.md, CLAUDE.md, README.md and docs/WHAT_DID_NOT_WORK.md (nothing for the roadmap).

B1, not moved yet:

- CHANGELOG.md:
  - `redlite-qwen4-server --idle-unload S`: the model leaves memory after S seconds without a request and comes back for
    the next one; with `--state-dir` the conversation is kept.
  - `redlite-qwen4-server` takes its port before it loads the model: a busy port fails at once.
  - A Qwen4 model closed and opened again in one process no longer leaves its attention state in memory (6.4 GiB at
    131072 positions).
- CLAUDE.md, *Commands*:
  - `redlite-qwen4-server MODEL ... --idle-unload S   # dev88: the model leaves memory after S seconds without a request and is loaded again for the next (docs/REDLITE_DEV88_SERVICE.md)`
  - `python3 scripts/dev/qwen4_server_check.py MODEL --ple TABLE --unload [--mtp ...]   # dev88: three idle unload cycles, footprint, same answers`
- docs/WHAT_DID_NOT_WORK.md, *Correctness traps*:
  - **Closing a Qwen4 model did not give its memory back (dev88).** The first real-model run of `--idle-unload` (M4 Max
    48 GiB, 2026-12-25, ISTA IQ3_S, context 131072) left 6.70, 19.56 and 26.05 GiB after three unloads. (1) macOS malloc
    keeps freed large blocks, and a later `calloc` clears them, so an untouched `calloc` is free only the first time in a
    process: use `mmap` for large lazy zero pages. (2) `buffer.contents` in ARC code on a thread without an autorelease
    pool retains the buffer until the thread ends: use `q4m_host`. A test that opens a model once sees neither; an
    earlier check that had used large blocks hid (1), so the footprint check of `redlite-qwen4-metal-test` runs first.
- docs/ROADMAP.md: nothing.

B2, not moved yet:

- CHANGELOG.md:
  - (a) `redlite serve --qwen4 --native --idle-unload S` and `redlite delegate --native --idle-unload S`: the native server
    unloads its model too. `--idle-unload` without `--qwen4` is now an error; it used to be ignored.
  - (b) `redlite serve --qwen4` on a port in use fails at once, before the engine starts.
  - (c) `redlite serve --qwen4 --native` without a name takes the first build on disk, ISTA IQ3_S before the others: a Mac with
    both that file and UD-Q4_K_XL now runs ISTA IQ3_S (name `q4` for the old choice).
  - (d) `kill` of `redlite serve` stops the engine too; an interrupted `redlite delegate` (exit 130 or 143) stops pi, its
    commands and a server still loading; two `delegate` calls start one server per port, and a port served by another model
    is refused.
- README.md:
  - "The server" (line 229), instead of "It uses whatever answers `/health` on its port (8080).": "It uses the server on its
    port (8080) when that one serves Qwen4, and refuses any other."
  - "It stays loaded" (line 235): after "the next request then loads it again (1.5 to 1.9 s with the files in the file
    cache)" add "; the native server has the option too (`--native`; with `--state-dir` it keeps the conversation)".
  - "Measured performance" (line 471): "`--idle-unload SECONDS` gives the memory back between uses" is now true of both servers.
- site/index.html (line 603): "the llama.cpp one can also unload after `--idle-unload` seconds without a request" becomes
  "with `--idle-unload` it leaves memory after that many seconds without a request and is loaded again for the next one".
- CLAUDE.md, *Commands*:
  - `redlite serve --qwen4 NAME --native --idle-unload S   # dev88: the native server unloads its model after S idle seconds (docs/REDLITE_DEV88_SERVICE.md)`
  - `redlite serve --qwen4 --native   # dev88: without a name, the first build on disk (ISTA IQ3_S before the others)`
- docs/WHAT_DID_NOT_WORK.md and docs/ROADMAP.md: nothing.
