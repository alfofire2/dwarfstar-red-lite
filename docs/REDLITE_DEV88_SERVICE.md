# dev88: an always-on local endpoint

Status: B3 (the login service) and B4 (`setup-pi --base-url`) are implemented and tested without a model and without
launchd. B1 and B2 are not done yet; until B1, `service install` does not take `--native`. No hand test has been run: nothing was installed on a Mac.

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
- B1 has to move the native server's bind before the model load, and then `service install` can accept `--native`.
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

Not done yet.

## B2. The launcher

Not done yet.

## Scope boundary

- Implemented: `redlite service` (B3), `delegate` waiting for it, and `setup-pi --base-url` with its recipe (B4).
- An independent review found the fourteen points above before any run against the real launchd; that run is still the
  owner's. What `launchctl print` writes was read for another job of this Mac (macOS 27.3), never for this service.
- Tested without a model and without launchd: the plist, the order of the `launchctl` calls, the port check and the
  exit codes, against a fake `launchctl`; the provider file `setup-pi --base-url` writes (`tests/test_cli.py`).
  Whether launchd does what the plist says is not tested until the hand tests are run, and no run through Tailscale
  Serve is recorded.
- Not measured: Metal from a LaunchAgent with a locked screen. No speed number. Nothing for 24 GiB.

## Entries for shared files

Moved into CHANGELOG.md, CLAUDE.md, README.md and docs/WHAT_DID_NOT_WORK.md (nothing for the roadmap).
