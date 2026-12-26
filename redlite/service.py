"""dev88: `redlite service`, the engine command of `redlite serve --qwen4` as a per-user LaunchAgent: it starts at
login and launchd starts it again after a crash. The key is never read here: only its file's path is on the command
line. The text of `launchctl print` is not an interface (man launchctl): only two of its lines are read (`state`,
`runs`), and a line that is not there changes nothing.
"""
from __future__ import annotations

import errno
import http.client
import os
from pathlib import Path
import plistlib
import re
import socket
import subprocess
import sys
import time
import urllib.request

LABEL = "com.redlite.server"
LOG_LIMIT = 10 * 1024 * 1024
HEALTH_WAIT = 600
AGENT_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"   # launchd's own PATH has no Homebrew
PROTECTED = ("Desktop", "Documents", "Downloads", "Library/Mobile Documents")     # under HOME, and /Volumes


def plist_path() -> Path:
    return Path.home() / f"Library/LaunchAgents/{LABEL}.plist"


def log_path() -> Path:
    return Path.home() / "Library/Logs/redlite/server.log"


def target() -> str:
    return f"gui/{os.getuid()}/{LABEL}"


def launchctl(*args: str) -> int:
    """Always by its bare name: the tests put a fake first on PATH, which keeps them away from the real launchd."""
    try:
        return subprocess.run(["launchctl", *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    except FileNotFoundError:
        return 127


def loaded() -> bool:
    return launchctl("print", target()) == 0


def job_field(name: str) -> str | None:
    """The first `name = value` line of `launchctl print` of the job (nested blocks come later), or None."""
    try:
        out = subprocess.run(["launchctl", "print", target()], capture_output=True, text=True, errors="replace").stdout
    except FileNotFoundError:
        return None
    m = re.search(rf"^[ \t]*{name} = (.+?)[ \t]*$", out, re.M)
    return m.group(1) if m else None


def address(cmd: list[str]) -> tuple[str, int]:
    """The host and port an engine command serves: the engines keep the last --host and --port."""
    host, port = "127.0.0.1", 8080
    for flag, value in zip(cmd, cmd[1:]):
        if flag == "--host":
            host = value
        elif flag == "--port" and value.isdigit():
            port = int(value)
    return host, port


def installed_command() -> list[str] | None:
    try:
        return list(plistlib.loads(plist_path().read_bytes())["ProgramArguments"])
    except Exception:   # no file, or not a plist of ours (plistlib raises more than ValueError on broken XML)
        return None


def installed_address() -> tuple[str, int] | None:
    cmd = installed_command()
    return None if cmd is None else address(cmd)


def installed_context() -> int | None:
    """The context on the installed command line (llama-server: -c, --ctx-size; the native server: --context)."""
    cmd = installed_command() or []
    values = [v for f, v in zip(cmd, cmd[1:]) if f in ("-c", "--ctx-size", "--context") and v.isdigit()]
    return int(values[-1]) if values else None


def serves(port: int) -> bool:
    """True when the installed service answers 127.0.0.1:port: launchd is asked last, and only then."""
    a = installed_address()
    return a is not None and a[1] == port and a[0] in ("127.0.0.1", "0.0.0.0", "::") and loaded()


def start() -> int:
    """Starts a stopped job and leaves a running one alone."""
    return launchctl("kickstart", target())


def _reach(host: str) -> str:
    """The address to connect to for a server that listens on `host`."""
    return {"": "127.0.0.1", "0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)


def health(host: str, port: int) -> str | None:
    h = _reach(host)
    if ":" in h:
        h = f"[{h}]"
    try:
        with urllib.request.urlopen(f"http://{h}:{port}/health", timeout=3) as r:
            body = r.read().decode(errors="replace")
    except (OSError, http.client.HTTPException):
        return None
    return body if '"ok"' in body else None


def key_configured(cmd: list[str]) -> bool:
    return any(a.replace("_", "-") == "--api-key-file" for a in cmd)


def props_status(host: str, port: int) -> int | None:
    """The status of one GET /props sent without a key; None without an HTTP answer."""
    c = http.client.HTTPConnection(_reach(host), port, timeout=3)
    try:
        c.request("GET", "/props")
        return c.getresponse().status
    except (OSError, http.client.HTTPException):
        return None
    finally:
        c.close()


def open_without_key(host: str, port: int) -> str | None:
    """A second line of defence behind the key file checks: a server with a key answers /props without one with 401
    (both engines). The line to print when it answers anything else, else None."""
    status = props_status(host, port)
    if status == 401:
        return None
    if status is None:
        return "the server did not answer /props: whether it asks for its key could not be checked"
    return (f"the server answers without a key (GET /props: HTTP {status}, not 401) although a key file is set: "
            "redlite service uninstall stops it")


class PortError(Exception):
    """The address cannot be taken, and no other server is the reason: waiting does not help."""


def port_busy(host: str, port: int) -> str | None:
    """Why the port is taken by another server, None when it is free; PortError when this user or this Mac cannot
    listen there at all. Connect, then bind. A connect misses a socket that is bound and not yet listening, or that listens and
    does not accept yet: redlite-qwen4-server holds its port while it loads the model.
    On macOS a bind of one of 127.0.0.1 and 0.0.0.0 misses a listener on the other (both set SO_REUSEADDR), and `::`
    misses both."""
    for h in (_reach(host), *(["127.0.0.1"] if host == "::" else [])):
        try:
            socket.create_connection((h, port), timeout=1).close()
            return f"{host}:{port} is in use: another server answers there (lsof -nP -iTCP:{port} -sTCP:LISTEN names it); stop it or pass another --port"
        except OSError:
            pass
    for h in (host, *{"127.0.0.1": ["0.0.0.0"], "0.0.0.0": ["127.0.0.1"], "::": ["127.0.0.1", "0.0.0.0"]}.get(host, [])):
        try:
            family, kind, _, _, where = socket.getaddrinfo(h, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)[0]
            with socket.socket(family, kind) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)   # a port in TIME_WAIT is free
                s.bind(where)
        except OSError as e:
            line = f"cannot listen on {host}:{port}: {e.strerror or e}"
            if e.errno != errno.EADDRINUSE:
                raise PortError(line) from None
            return line + " (a server there may still be loading its model)"
    return None


def plist_dict(cmd: list[str], keep_awake: bool) -> dict:
    return {
        "Label": LABEL,
        "ProgramArguments": (["/usr/bin/caffeinate", "-s"] if keep_awake else []) + cmd,
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},   # after a crash, not after a clean stop
        "ThrottleInterval": 60,
        "ExitTimeOut": 30,
        "ProcessType": "Interactive",             # unset, launchd limits CPU and disk
        "Umask": 0o077,                           # the log may quote requests
        "StandardOutPath": str(log_path()),
        "StandardErrorPath": str(log_path()),
        # the RL_ switches of the installing shell: the server reads them, and the command's notes count on them
        "EnvironmentVariables": {"PATH": AGENT_PATH, **{k: v for k, v in os.environ.items() if k.startswith("RL_")}},
    }


def _wait(test, seconds: int) -> bool:
    """Counts tries as well as time: a probe of a loading server takes its whole timeout, and the tests mock sleep."""
    end = time.monotonic() + seconds
    for _ in range(seconds):
        if test():
            return True
        if time.monotonic() >= end:
            break
        time.sleep(1)
    return False


def _rotate() -> None:
    log = log_path()
    if log.is_file() and log.stat().st_size > LOG_LIMIT:
        log.replace(log.with_name("server.log.1"))


def _bootstrap() -> int:
    launchctl("enable", target())   # a job that was ever disabled cannot be bootstrapped, also after a reboot
    for attempt in range(5):        # it can fail while the old job is still leaving
        if attempt:
            time.sleep(1)
        rc = launchctl("bootstrap", f"gui/{os.getuid()}", str(plist_path()))
        if rc == 0:
            break
    return rc


def _fail(msg: str, code: int) -> int:
    print(f"redlite: {msg}", file=sys.stderr)
    return code


def _bootstrap_failed(rc: int, advice: str) -> int:
    """Without a GUI login session (ssh with nobody logged in at the screen) there is no gui/UID domain."""
    if rc == 125 or launchctl("print", f"gui/{os.getuid()}") != 0:
        advice = ("there is no GUI login session (nobody logged in at this Mac's screen?): the plist is in place and "
                  "the job loads at the next login")
    return _fail(f"launchctl bootstrap failed (exit {rc}); {advice}", 1)


STAYS = ("the job stays loaded and launchd keeps starting it: redlite service logs shows why, redlite service uninstall "
         "stops it")


def _wait_for_health(host: str, port: int) -> str | None:
    """None when /health answers, else why it was given up on."""
    runs = 0

    def answered_or_restarted() -> bool:
        nonlocal runs
        if health(host, port) is not None:
            return True
        value = job_field("runs")
        runs = int(value) if value and value.isdigit() else 0
        return runs >= 2

    ok = _wait(answered_or_restarted, HEALTH_WAIT)
    if runs >= 2:
        return f"the server exited {runs - 1} times and /health did not answer"
    return None if ok else "/health did not answer"


def install(cmd: list[str], keep_awake: bool = False, dry_run: bool = False) -> int:
    cmd = [os.path.abspath(cmd[0]), *cmd[1:]]   # not resolve(): a Homebrew link survives an upgrade, its target not
    for flag, value in zip(cmd, cmd[1:]):
        if flag == "--port" and not (value.isdigit() and 1 <= int(value) <= 65535):
            return _fail(f"--port {value}: name a port from 1 to 65535 (0 would take another at every start)", 2)
    if any(f == "--host" and v.lower() == "localhost" for f, v in zip(cmd, cmd[1:])):
        cmd = [cmd[0], *("127.0.0.1" if f == "--host" and v.lower() == "localhost" else v for f, v in zip(cmd, cmd[1:]))]
        print("[redlite] note: --host localhost is installed as 127.0.0.1 (a server told localhost listens on ::1 only, "
              "where redlite delegate does not look)", file=sys.stderr)
    host, port = address(cmd)
    if host == "::1":
        return _fail("--host ::1: use 127.0.0.1, where redlite delegate looks for the service", 2)
    protected = [Path.home() / d for d in PROTECTED] + [Path("/Volumes")]
    for path in cmd:
        if path.startswith("/") and any(Path(path).is_relative_to(d) for d in protected):
            print(f"[redlite] note: {path} is in a folder macOS protects: the service may wait for a permission prompt, "
                  "or fail, when it starts", file=sys.stderr)
    if host not in ("127.0.0.1", "0.0.0.0", "::"):
        print(f"[redlite] note: redlite delegate on this Mac asks 127.0.0.1 and will not find a server on {host}: it "
              "would start its own", file=sys.stderr)
    agent = plist_dict(cmd, keep_awake)
    if copied := sorted(k for k in agent["EnvironmentVariables"] if k != "PATH"):   # names only, never values
        print(f"[redlite] note: copied into the plist from this shell, readable by every user: {', '.join(copied)}",
              file=sys.stderr)
    plist = plistlib.dumps(agent)
    if dry_run:
        print(plist.decode(), end="")
        print(f"$ launchctl enable {target()}\n$ launchctl bootstrap gui/{os.getuid()} {plist_path()}")
        return 0
    was = loaded()
    if (not was or (host, port) != installed_address()) and (busy := port_busy(host, port)):
        if was and not plist_path().is_file():
            busy += "; a service job is loaded although its plist is missing: redlite service uninstall stops it"
        return _fail(busy, 2)
    if was:
        rc = launchctl("bootout", target())   # it returns before the process is gone
        if not _wait(lambda: not loaded(), 40):
            return _fail(f"the old service did not stop (launchctl bootout exit {rc}): nothing was changed; redlite "
                         "service uninstall says what to try", 1)
        busy = None

        def free() -> bool:
            nonlocal busy
            try:
                busy = port_busy(host, port)
            except PortError as e:
                busy = str(e)
            return busy is None

        if not _wait(free, 10):   # the job can leave launchd before its process has closed the port
            back = ": redlite service restart brings it back" if plist_path().is_file() else ""
            return _fail(f"{busy}; the old service was stopped{back}", 2)
    plist_path().parent.mkdir(parents=True, exist_ok=True)
    log_path().parent.mkdir(parents=True, exist_ok=True)
    _rotate()
    plist_path().write_bytes(plist)
    plist_path().chmod(0o644)
    if rc := _bootstrap():
        return _bootstrap_failed(rc, "the plist is in place: redlite service restart tries again")
    try:
        if why := _wait_for_health(host, port):
            return _fail(f"{why}; {STAYS}", 1)
    except KeyboardInterrupt:
        print()
        return _fail(f"interrupted; {STAYS}", 130)
    if (state := job_field("state")) not in (None, "running"):
        return _fail(f"something else answers on {host}:{port}: the service is not running (launchctl state: {state}); "
                     f"{STAYS}", 1)
    if key_configured(cmd) and (line := open_without_key(host, port)):
        return _fail(line, 1)
    print(f"[redlite] service answers on http://{host}:{port}, log {log_path()}\n"
          "starts at login; remove it with: redlite service uninstall")
    return 0


def uninstall(dry_run: bool = False) -> int:
    if dry_run:
        print(f"$ launchctl bootout {target()}\n$ rm {plist_path()}")
        return 0
    was = loaded()
    if was:
        rc = launchctl("bootout", target())
        if not _wait(lambda: not loaded(), 40):
            return _fail(f"the service is still loaded (launchctl bootout exit {rc}): the plist stays; try launchctl "
                         f"bootout {target()} by hand, or log out and in, then redlite service uninstall again", 1)
    there = plist_path().is_file()
    plist_path().unlink(missing_ok=True)
    print(f"[redlite] removed {plist_path()}; the log and the models stay" if there else
          "[redlite] stopped the loaded service job; there was no plist to remove" if was else
          "[redlite] no service installed")
    return 0


def restart(dry_run: bool = False) -> int:
    if not plist_path().is_file():
        return _fail("no service installed: redlite service install", 3)
    if dry_run:
        print(f"$ launchctl enable {target()}\n$ launchctl kickstart -k {target()}\n# when the job is not loaded, instead:\n"
              f"$ launchctl enable {target()}\n$ launchctl bootstrap gui/{os.getuid()} {plist_path()}")
        return 0
    _rotate()
    if loaded():
        launchctl("enable", target())   # a job disabled by hand would not load at the next login
        if rc := launchctl("kickstart", "-k", target()):
            return _fail(f"launchctl kickstart failed (exit {rc})", 1)
    elif rc := _bootstrap():
        return _bootstrap_failed(rc, "redlite service logs may say why")
    print("[redlite] restarting: redlite service status says when it answers")
    return 0


def status() -> int:
    installed, running = plist_path().is_file(), loaded()
    where = installed_address() or address([])
    lost = running and not installed   # without the plist the port is not known
    body = health(*where) if installed else None
    print(f"installed: {f'yes ({plist_path()})' if installed else 'no'}")
    print(f"loaded: {'yes' if running else 'no'}")
    print(f"health: {body.strip() if body else 'not asked' if lost else 'no answer'}")
    print(f"log: {log_path()}")
    if body:
        if key_configured(installed_command() or []) and (line := open_without_key(*where)):
            return _fail(line, 1)
        return 0
    if lost:
        print("the plist is missing although the job is loaded (deleted by hand?): redlite service uninstall stops it")
    elif running:
        print("it may still be loading its model: redlite service logs shows it; redlite service restart only if the "
              "log shows it stopped (a restart ends a load in progress)")
    return 1 if installed or running else 3


def logs(lines: int = 50, follow: bool = False) -> int:
    if not log_path().is_file():
        return _fail(f"no log yet: {log_path()}", 1)
    return subprocess.run(["tail", "-n", str(lines), *(["-F"] if follow else []), str(log_path())]).returncode
