#!/usr/bin/env python3
"""dev88: the memory of redlite-qwen4-server over one needle prompt and a second turn.

    scripts/dev/gpu_job.sh python3 scripts/dev/qwen4_ctx_mem.py --model MODEL --ple TABLE --context 131072 \\
        --tokens 20000 --tag base --out DIR

One server, its footprint when idle, one prompt with three passphrases hidden in it (64 tokens), a second turn
(300 tokens), the footprint sampled twice a second and the kernel's own lifetime maximum. The server is killed above
--limit-gib of footprint or when swap grows by more than 1 GiB; the run then fails, as it does when the server ends
with a code other than 0 or when something already listens on --port. Writes TAG.json, TAG.server.log and the two
footprint listings (those hold full paths) into --out.

The prompt is that of needle_check.py, and the C sources the needles sit in belong to the checkout of --needle:
its length in tokens depends on that commit (docs/REDLITE_DEV88_MEMORY.md).

The footprint (phys_footprint) does not count the mapped dense weights.
"""
from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--ple", help="the n-gram table (part 2 of an Unsloth build)")
    ap.add_argument("--context", type=int)
    ap.add_argument("--tokens", type=int, help="approximate prompt length, as needle_check.py counts it")
    ap.add_argument("--tag", help="name of the output files")
    ap.add_argument("--out", type=Path, help="directory of the output files")
    ap.add_argument("--bin", default=str(ROOT / ".deps/redmetal/redlite-qwen4-server"))
    ap.add_argument("--needle", default=str(ROOT / "scripts/dev/needle_check.py"))
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--cache-mib", type=int, default=0, help="default 18432, 17408 with --no-mtp")
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--limit-gib", type=float, default=31.0)
    ap.add_argument("--port", type=int, default=8177)
    ap.add_argument("--env", action="append", default=[], metavar="K=V")
    ap.add_argument("--server-arg", action="append", default=[], metavar="ARG",
                    help="appended to the server's command line as is (write --server-arg=--state-dir)")
    ap.add_argument("--selftest", action="store_true", help="check the readers, without a server")
    return ap


def rusage(pid: int) -> dict | None:
    buf = (ctypes.c_uint64 * 64)()
    if ctypes.CDLL("/usr/lib/libSystem.dylib").proc_pid_rusage(pid, 4, ctypes.byref(buf)) != 0:  # RUSAGE_INFO_V4
        return None
    v = buf[2:]  # after the uuid
    return {"wired": v[5], "resident": v[6], "footprint": v[7], "max_footprint": v[28]}


def swap_mib() -> float:
    out = subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(re.search(r"used = ([0-9.]+)M", out).group(1))


def vm() -> dict:
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout

    def gib_of(key: str) -> float:
        return round(int(re.search(re.escape(key) + r":\s+(\d+)", out).group(1)) * 16384 / 2**30, 2)

    return {k: gib_of(k) for k in ("Pages free", "Pages wired down", "Pages occupied by compressor",
                                   "File-backed pages", "Anonymous pages")}


def gib(b: int) -> float:
    return round(b / 2**30, 3)


def short_cmd(cmd: list[str]) -> list[str]:
    """Paths cut to their base name, so that a record can be published."""
    return [Path(c).name if "/" in c else c for c in cmd]


def no_home(text: str) -> str:
    """The home directory cut to ~ in free text (--env values, the server log's tail), for the same reason."""
    return text.replace(str(Path.home()), "~")


def port_busy(port: int) -> bool:
    """Something already listens: its /health would answer for a server that is not ours."""
    try:
        socket.create_connection(("127.0.0.1", port), timeout=1).close()
        return True
    except OSError:
        return False


def load_needle(path: str):
    spec = importlib.util.spec_from_file_location("needle", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def selftest(needle: str) -> int:
    r = rusage(os.getpid())
    assert 0 < r["footprint"] <= r["max_footprint"], r
    assert swap_mib() >= 0
    v = vm()
    assert len(v) == 5 and v["Pages wired down"] > 0, v
    nd = load_needle(needle)
    prompt = nd.build_prompt(1000)
    assert len(nd.NEEDLES) == 3 and all(n.split()[-1] in prompt for _, n in nd.NEEDLES)
    assert short_cmd(["/a/b/server", "/m/x.gguf", "--state-dir", "/tmp/s0/", "--port", "1"]) == \
        ["server", "x.gguf", "--state-dir", "s0", "--port", "1"]
    assert no_home(f"P={Path.home()}/a/b") == "P=~/a/b"
    with socket.create_server(("127.0.0.1", 0)) as s:
        port = s.getsockname()[1]
        assert port_busy(port)
    assert not port_busy(port)
    print("qwen4_ctx_mem selftest: OK")
    return 0


def run(a: argparse.Namespace) -> int:
    if port_busy(a.port):
        print(f"qwen4_ctx_mem: something already listens on 127.0.0.1:{a.port}; stop it or pass --port", file=sys.stderr)
        return 1
    nd = load_needle(a.needle)
    a.out.mkdir(parents=True, exist_ok=True)
    log = a.out / f"{a.tag}.server.log"
    cmd = [a.bin, a.model, "--ple", a.ple, "--port", str(a.port), "--context", str(a.context),
           "--cache-mib", str(a.cache_mib or (17408 if a.no_mtp else 18432))]
    if not a.no_mtp:
        cmd.append("--mtp")
    if a.batch:
        cmd += ["--batch", str(a.batch)]
    cmd += a.server_arg
    env = dict(os.environ)
    env.update(e.split("=", 1) for e in a.env)
    out = {"tag": a.tag, "cmd": short_cmd(cmd), "env": [no_home(e) for e in a.env], "swap_before_mib": swap_mib(), "vm_before": vm(),
           "requests": []}
    state = {"peak": 0, "max": 0, "wired": 0.0, "stop": False, "killed": None}

    with open(log, "w") as err:
        srv = subprocess.Popen(cmd, stderr=err, stdout=subprocess.DEVNULL, env=env)

    def watch() -> None:
        while not state["stop"]:
            r = rusage(srv.pid)
            if r:
                state["peak"] = max(state["peak"], r["footprint"])
                state["max"] = max(state["max"], r["max_footprint"])
                state["wired"] = max(state["wired"], vm()["Pages wired down"])
                if r["footprint"] > a.limit_gib * 2**30:
                    state["killed"] = f"footprint {gib(r['footprint'])} GiB"
                elif swap_mib() - out["swap_before_mib"] > 1024:
                    state["killed"] = "swap growth"
                if state["killed"]:
                    srv.kill()
                    return
            time.sleep(0.5)

    def ask(messages: list[dict], n: int) -> tuple[str, int, float, str]:
        body = {"model": "x", "messages": messages, "max_tokens": n, "temperature": 0, "reasoning_effort": "none",
                "presence_penalty": 0}
        t = time.time()
        req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=3600))
        time.sleep(0.3)
        line = [x for x in log.read_text(errors="replace").splitlines() if "decode" in x]
        return (r["choices"][0]["message"]["content"] or "", r["usage"]["prompt_tokens"], round(time.time() - t, 2),
                line[-1] if line else "")

    rc = 1
    try:
        threading.Thread(target=watch, daemon=True).start()
        for _ in range(600):
            if srv.poll() is not None:
                raise RuntimeError("server exited: " + no_home(log.read_text(errors="replace"))[-500:])
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        time.sleep(2)
        r = rusage(srv.pid)
        out["idle_footprint_gib"] = gib(r["footprint"])
        out["idle_resident_gib"] = gib(r["resident"])
        out["vm_idle"] = vm()
        (a.out / f"{a.tag}.footprint_idle.txt").write_text(
            subprocess.run(["footprint", "-p", str(srv.pid)], capture_output=True, text=True).stdout)
        prompt = nd.build_prompt(a.tokens)
        codes = [n.split()[-1] for _, n in nd.NEEDLES]
        for i in range(a.reps):
            p = prompt if a.reps == 1 else f"// run {i}\n" + prompt  # a new first line: nothing reused
            text, n, wall, line = ask([{"role": "user", "content": p}], 64)
            t2, _, wall2, line2 = ask([{"role": "user", "content": p}, {"role": "assistant", "content": text},
                                       {"role": "user",
                                        "content": "Now describe in detail, file by file, what the code above does."}],
                                      300)
            r = rusage(srv.pid)
            out["requests"].append({"prompt_tokens": n, "found": [c in text for c in codes], "wall_s": wall,
                                    "log": line, "turn2_wall_s": wall2, "turn2_log": line2, "answer": text,
                                    "turn2_text": t2, "footprint_gib": gib(r["footprint"])})
            print(json.dumps(out["requests"][-1]), flush=True)
        (a.out / f"{a.tag}.footprint_after.txt").write_text(
            subprocess.run(["footprint", "-p", str(srv.pid)], capture_output=True, text=True).stdout)
        out["vm_after"] = vm()
        rc = 0
    except Exception as e:
        out["error"] = no_home(f"{type(e).__name__}: {e}")
    finally:
        state["stop"] = True
        if srv.poll() is None:
            r = rusage(srv.pid)
            if r:
                state["max"] = max(state["max"], r["max_footprint"])
            srv.send_signal(signal.SIGINT)
            try:
                srv.wait(60)
            except subprocess.TimeoutExpired:
                srv.kill()
                srv.wait()
    out.update(peak_footprint_gib=gib(state["peak"]), max_footprint_gib=gib(state["max"]),
               peak_wired_gib=state["wired"], killed=state["killed"], swap_after_mib=swap_mib(), vm_closed=vm(),
               exit=srv.returncode)
    (a.out / f"{a.tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "requests"}, indent=1))
    # a clean stop exits 0 on the SIGINT above; anything else, or a guard kill after the last request, fails the run
    return 1 if state["killed"] or srv.returncode != 0 else rc


def main() -> int:
    ap = parser()
    a = ap.parse_args()
    if a.selftest:
        return selftest(a.needle)
    missing = [n for n in ("model", "ple", "context", "tokens", "tag", "out") if getattr(a, n) is None]
    if missing:
        ap.error("needed without --selftest: " + " ".join("--" + n for n in missing))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # the finally in run() stops the server
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
