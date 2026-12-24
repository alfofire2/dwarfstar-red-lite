# dev88: an always-on local endpoint

Status: B3 (the login service) and B4 (`setup-pi --base-url`) are implemented and tested without a model and without
launchd. B1 and B2 are not done yet. No hand test has been run: nothing was installed on a Mac.

The plan is [REDLITE_DEV88_PLAN_B_SERVICE.md](REDLITE_DEV88_PLAN_B_SERVICE.md).

## B3. The login service

`redlite service` writes a per-user LaunchAgent (`~/Library/LaunchAgents/com.redlite.server.plist`) whose program is
the engine command `redlite serve --qwen4` would run, so launchd and not Python is the server's parent: the server
starts at login and launchd starts it again after a crash. The code is `redlite/service.py`.

```bash
redlite service install [--keep-awake] [--no-api-key] [--dry-run] -- --qwen4 NAME [--native] --api-key-file FILE
redlite service status                # installed, loaded, what /health answers, the log's path
redlite service logs [-n N] [-f]      # ~/Library/Logs/redlite/server.log
redlite service restart [--dry-run]
redlite service uninstall [--dry-run] # logs and models stay
```

The part after `--` is what one would type after `redlite serve`; every check and note of `serve` applies to it. All
paths in the plist are absolute. An `--engine-args` value that names a relative path is refused. Without
`--api-key-file` the install needs `--no-api-key` and a loopback `--host`; both are read from the built command, since
the engine takes the last `--host`. A port another program holds is refused before anything is written.

`redlite delegate` on a port the loaded service serves (127.0.0.1, 0.0.0.0 or `::`) starts no server of its own: it
runs `launchctl kickstart` once, which starts a cleanly stopped job and leaves a running one alone, and waits for
`/health`.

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
| `install` | 0 installed and `/health` answers (or `--dry-run`); 1 `launchctl bootstrap` failed, or no answer within 600 s; 2 refused (usage, no key, busy port, `--port 0`, a relative path, a check of `serve`) |
| `uninstall` | 0, also when nothing was installed |
| `restart` | 0 asked, without waiting; 1 `launchctl` failed; 3 not installed |
| `status` | 0 `/health` answers; 1 installed or loaded without an answer; 3 neither |
| `logs` | `tail`'s; 1 when there is no log yet |

Things later packages should know:
- `_serve_qwen4` is now `run_qwen4_server(_qwen4_cmd(args), args.dry_run)`: a new option or check of `serve --qwen4`
  belongs in `_qwen4_cmd`, and then the service has it too.
- `launchctl` and `tail` are run by their bare names. The tests put a fake `launchctl` first on PATH; an absolute path
  in the code would reach the real launchd of the machine that runs them.
- Until B1 is merged, a port another program takes after the install still costs the native server a full model load on
  each try, once a minute.
- A forgotten `--` gives argparse's `unrecognized arguments: --qwen4` (exit 2), not the service's own message.
- `uninstall` waits 40 s for `bootout` and removes the plist whether or not the job has left by then.

Tested: `tests/test_service.py` (a fake `launchctl`, a temporary `HOME`, a fake model file), one test in
`tests/test_worker.py`, one in `tests/test_qwen4.py`. On the M4 Max 48 GiB (2026-12-25, macOS 27.3) `install
--dry-run --no-api-key -- --qwen4 ista-iq3s --native` with the real models folder and native binary printed a plist
that `plutil -lint` accepts, three notes about protected folders (the checkout is under `~/Downloads`), and left
`~/Library/LaunchAgents` unchanged.

Hand tests, for the owner to start (they install a login item and load the model; nothing else on the GPU). Tests 5
and 7 wait for B1.

| # | Test | Passes when | Result (date, what happened) |
| --- | --- | --- | --- |
| 1 | Install from a checkout under a protected folder, then from a copy outside one | It starts, or the prompt it needs is named; which program the prompt names | |
| 2 | `ps -o ppid= -p PID` of the server; `launchctl print` read by eye | Parent is 1; exit timeout 30, interactive | |
| 3 | `restart` and `uninstall` during a long prompt, without and with `--keep-awake` | Gone within 30 s, memory back, `shut down cleanly` in the log both ways (`caffeinate` runs the server under the PID launchd knows and is itself its child), and `pmset -g assertions` no longer lists the assertion | |
| 4 | `kill -9` the server; then a bad `--engine-args` option | Restarted within 60 s; one try a minute, visible in `logs` | |
| 5 | Another program on the port while the service starts; `redlite serve` while it loads and while it runs | One try a minute, each ending in `cannot listen` within a second and without the model's memory (B1); `serve` refuses at once both times (B2) | |
| 6 | A request with the screen locked, with the display asleep, after fast user switching | Answers, same decode tok/s in the log | |
| 7 | First request after 1 h and after 8 h idle, then under memory pressure; with and without `--idle-unload` | Time to first token, footprint and swap noted | |
| 8 | Idle sleep on power with and without `--keep-awake`; on battery; lid closed and opened | A request after wake answers | |
| 9 | Restart the Mac | Nothing before login, the server after it | |
| 10 | Log out and in | `shut down cleanly`, then started again | |
| 11 | The same prompts to the service and to `serve` in a terminal, alternated, three each | Decode within 2 % | |
| 12 | From a second machine through Tailscale Serve (B4's recipe) | 401 without the key; a streamed answer after a prompt long enough for pings; `/v1/messages` | |
| 13 | `redlite delegate` right after `restart` | It waits, one server process | |
| 14 | `make native`, then `restart`; a Homebrew upgrade | No new prompt, or which one | |
| 15 | The item's name under Login Items; switch it off, then `status` and `install` | What they print | |
| 16 | `kill` the server's PID (a clean stop), wait 2 minutes, then `redlite delegate` | It stays stopped until `delegate`, which starts the service and uses it; one server process | |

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
- Tested without a model and without launchd: the plist, the order of the `launchctl` calls, the port check and the
  exit codes, against a fake `launchctl`; the provider file `setup-pi --base-url` writes (`tests/test_cli.py`).
  Whether launchd does what the plist says is not tested until the hand tests are run, and no run through Tailscale
  Serve is recorded.
- Not measured: Metal from a LaunchAgent with a locked screen. No speed number. Nothing for 24 GiB.

## Entries for shared files

CHANGELOG:
- `redlite service install | uninstall | status | restart | logs`: `redlite serve --qwen4` as a login service
  (launchd).
- `redlite setup-pi --base-url URL` for a server behind an HTTPS address.

CLAUDE.md (Commands):
- `redlite service install [--keep-awake] [--no-api-key] [--dry-run] -- --qwen4 NAME [--native] --api-key-file FILE   # dev88: a LaunchAgent; uninstall, status, restart, logs`
- `redlite setup-pi [--qwen4] --base-url URL [--api-key-file FILE]   # dev88: pi on another machine, e.g. through Tailscale Serve (docs/REDLITE_DEV86_SUBAGENT.md)`

README.md, "Stop a server":
- With the login service installed, `redlite service uninstall` stops it; a `kill` lasts until the next login or
  `redlite delegate`.
