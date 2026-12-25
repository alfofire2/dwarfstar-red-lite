#!/usr/bin/env python3
"""dev86: real-model check of redlite-qwen4-server (the native Qwen4 server), modeled on server_check.py.

    python3 scripts/dev/qwen4_server_check.py MODEL [--ple TABLE] [--cache-mib 18432] [--mtp [--mtp-depth 2] [--mtp-pmin1 P]] [--max-tokens 64]
    python3 scripts/dev/qwen4_server_check.py MODEL --state [--state-dir DIR] ...   # dev87: only the --state-dir check, below
    python3 scripts/dev/qwen4_server_check.py MODEL --ple TABLE --unload [--state-dir DIR] ...   # dev88: only the --idle-unload check, below

1. greedy reference: redlite-qwen4 generate MODEL --prompt P --chat --metal --batch 512 (one user turn, thinking off)
2. redlite-qwen4-server MODEL --port 0: the streamed greedy answer to the same turn (reasoning_effort "off") must equal
   the reference byte for byte and end with finish_reason and [DONE]; stream=false must give the same content
3. state reuse: turn 2' replaces turn 1's answer with another one (right after turn 1: the state must go back to the
   mark after turn 1's prompt), turn 2 extends turn 1 (its answer, then a new user message; after turn 1 again); both report cached tokens, and their greedy answers
   must equal those of a server started with --no-reuse (cached 0), which runs after this one stops
4. a tool call round trip with thinking on: the model calls get_weather (finish_reason tool_calls, reasoning_content
   present), the result goes back as a tool message, the final answer uses it
   then (dev88) POST /v1/messages/count_tokens must report the input tokens the same body reports as a message with max_tokens 1
5. SIGINT during a long streamed answer: the stream ends, the server exits 0 ("shut down cleanly")
--state (dev87, instead of 1 to 5): conversations A (a system prompt of about 5000 tokens, a tool, a question of about 1000 more), B (another system
   prompt) on servers with --state-dir DIR, greedy and thinking off. Server 1: A, B, A again (the third request restores A's
   end-of-prompt checkpoint from disk, same text as the first); the server stops. Server 2 on the same DIR: A (restored from
   disk, same text), then A with another question (restores the checkpoint at the first user turn: system prompt and tool).
   Server 3, no --state-dir: that last request cold; its text must equal the restored one. Prints "QWEN4 STATE CHECK: YES".
--disconnect (dev88, instead of 1 to 5): a client leaves while its prompt is read; the worker must be free within seconds and
   the same request again must reuse what was read and answer as a cold server. Prints "QWEN4 DISCONNECT CHECK: YES".
--unload (dev88, instead of 1 to 5; needs --ple): --idle-unload 5 with --state-dir and a context of 131072. A two-turn conversation
   on a server that never unloads gives the texts; a second server, on a link to MODEL, answers turn 1, then three times unloads
   and answers turn 2 from the checkpoint on disk, with the same text; the footprint is printed loaded and unloaded. Then the link
   points at another file: turn 2 is a 500 that says so; pointed back, it answers. Last a SIGINT while unloaded. It loads the
   model six times: run it once, never in a loop (docs/WHAT_DID_NOT_WORK.md, "Kernel panics in the GPU driver").
   Prints "QWEN4 UNLOAD CHECK: YES".
With RL_QWEN4_GROW=N in the environment (dev88: the state grows in steps of N positions) checks 1 to 5 and --state also fail when
no server's state grew (128 for 1 to 5, 1024 for --state).
Prints "QWEN4 SERVER CHECK: YES" on success. One model process at a time: the servers run one after the other.
"""
from __future__ import annotations

import argparse
import ctypes
import http.client
import json
import os
import re
import shutil
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from server_check import count_check, post, stream_chat  # noqa: E402

BIN = ROOT / ".deps" / "redmetal"
GROW = int(os.environ.get("RL_QWEN4_GROW") or 0)   # dev88: the step of the state; the run must then see it grow
GROWS: list[int] = []                              # grows of every server stopped so far
PROMPT = "Why is the sky blue? Answer in one sentence."
FOLLOW_UP = "Now explain it to a five-year-old, in two sentences."
WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
           "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}},
                          "required": ["city"]}}}


def mtp_tag(args) -> str:
    return (f" (--mtp --mtp-depth {args.mtp_depth}" + (f" --mtp-pmin1 {args.mtp_pmin1:g}" if args.mtp_pmin1 else "") + ")") if args.mtp else ""


def start(model: str, args, *extra: str):
    cmd = [str(BIN / "redlite-qwen4-server"), model, "--port", "0", "--cache-mib", str(args.cache_mib), "--context", "8192"]
    cmd += (["--ple", args.ple] if args.ple else []) + (["--mtp", "--mtp-depth", str(args.mtp_depth), "--mtp-pmin1", str(args.mtp_pmin1)] if args.mtp else []) + list(extra)
    srv = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    line = srv.stdout.readline()
    import re
    m = re.search(r":(\d+) ", line)
    if not m:
        print(f"server did not start: {line!r}\n{srv.stderr.read()}")
        srv.kill()
        sys.exit(1)
    return srv, int(m.group(1))


def stop(srv) -> tuple[int, str]:
    srv.send_signal(signal.SIGINT)
    try:
        rc = srv.wait(timeout=180)
    except subprocess.TimeoutExpired:
        srv.kill()
        rc = -1
    err = srv.stderr.read()
    GROWS.append(sum(line.startswith("[redlite-qwen4] state grown") for line in err.splitlines()))
    return rc, err


def chat(port: int, body: dict) -> dict:
    status, data = post(port, body)
    out = json.loads(data)
    if status != 200:
        raise SystemExit(f"HTTP {status}: {out}")
    return out


def state_check(args) -> bool:
    """dev87: the checks of the --state option (see the module doc)."""
    para = (ROOT / "tests" / "fixtures" / "long_context_prompt.txt").read_text()
    def system(name):
        return f"You answer questions about reference text {name}.\n" + "".join(f"[{name}{i}] {para}\n" for i in range(4))
    def conv(name, question):
        return {"temperature": 0, "max_tokens": args.max_tokens, "reasoning_effort": "off", "tools": [WEATHER],
                "messages": [{"role": "system", "content": system(name)}, {"role": "user", "content": question + "\n" + para}]}   # a long message: the end checkpoint lies past the system one, and the questions differ from its first token
    qa, qa2, qb = "Name the first word of the reference text.", "How many reference blocks are there?", "Name the last word of the reference text."
    cached = lambda u: u.get("prompt_tokens_details", {}).get("cached_tokens", -1)  # noqa: E731
    state_dir = Path(args.state_dir or ROOT / ".deps" / "q4state-check")
    shutil.rmtree(state_dir, ignore_errors=True)
    state_dir.mkdir(parents=True)
    ok, runs = True, []

    def run(label, extra, requests):
        srv, port = start(args.model, args, "--context", "16384", *extra)
        out = []
        try:
            for name, body in requests:
                text, usage, ttft = stream_chat(port, body)
                out.append((text, cached(usage), usage.get("prompt_tokens"), ttft))
                print(f"{label} {name}: cached {out[-1][1]}/{out[-1][2]} ttft {ttft * 1000:.0f} ms {text!r}")
        finally:
            rc, err = stop(srv)
        for line in err.splitlines():
            if "state checkpoint" in line or "restored" in line:
                print("  server:", line)
        return out, rc, err

    try:
        (a1, b1, a1b), rc1, err1 = run("server 1", ["--state-dir", str(state_dir)],
                                       [("A", conv("A", qa)), ("B", conv("B", qb)), ("A again", conv("A", qa))])
        stored = [int(x) for x in re.findall(r"checkpoint at (\d+) tokens stored", err1)]
        files = sorted(state_dir.glob("*.rlst"))
        print(f"server 1: checkpoints stored at {stored}, {len(files)} files, {sum(f.stat().st_size for f in files) / 1048576:.0f} MiB")
        sys_a, end_a = stored[0], stored[1]
        r1 = rc1 == 0 and len(stored) == 4 and a1[1] == 0 and b1[1] == 0 and a1b[1] == end_a and a1b[0] == a1[0] and bool(a1[0])
        print(f"{'PASS' if r1 else 'FAIL'}  A, B, A on one server: the third request restored A's checkpoint ({end_a} tokens) from disk, same text as the first")
        (a2, a3), rc2, err2 = run("server 2", ["--state-dir", str(state_dir)], [("A after restart", conv("A", qa)), ("A, other question", conv("A", qa2))])
        r2 = rc2 == 0 and a2[1] == end_a and a2[0] == a1[0] and "restored from disk" in err2
        print(f"{'PASS' if r2 else 'FAIL'}  restart: A restored {a2[1]} tokens from disk ({end_a} expected), same text, not prefilled again")
        r3 = a3[1] == sys_a and bool(a3[0])
        print(f"{'PASS' if r3 else 'FAIL'}  a new first user message on the same system prompt and tool restored the system checkpoint ({a3[1]} of {sys_a} tokens)")
        (cold,), rc3, _ = run("server 3 (no state dir)", [], [("A, other question", conv("A", qa2))])
        r4 = rc3 == 0 and cold[1] == 0 and cold[0] == a3[0]
        print(f"{'PASS' if r4 else 'FAIL'}  the restored answer equals the cold one; ttft restored {a3[3] * 1000:.0f} ms, cold {cold[3] * 1000:.0f} ms")
        print(f"       restart A: ttft {a2[3] * 1000:.0f} ms restored vs {a1[3] * 1000:.0f} ms cold")
        ok = r1 and r2 and r3 and r4
        if GROW > 0:
            ok = ok and sum(GROWS) > 0
            print(f"{'PASS' if sum(GROWS) > 0 else 'FAIL'}  the state grew {sum(GROWS)} times at RL_QWEN4_GROW={GROW}")
    finally:
        if not args.state_dir:
            shutil.rmtree(state_dir, ignore_errors=True)
    print(f"QWEN4 STATE CHECK: {'YES' if ok else 'NO'}{mtp_tag(args)}")
    return ok


def footprint_gib(pid: int) -> float:
    """phys_footprint of a process, Activity Monitor's Memory column (proc_pid_rusage, RUSAGE_INFO_V4)."""
    buf = (ctypes.c_uint64 * 64)()   # 16 bytes of uuid, then 8-byte counters: phys_footprint is the eighth
    if ctypes.CDLL("/usr/lib/libSystem.dylib").proc_pid_rusage(pid, 4, ctypes.byref(buf)):
        raise OSError(f"proc_pid_rusage({pid}) failed")
    return buf[9] / 2**30


def unload_check(args) -> bool:
    """dev88: the checks of the --unload option (see the module doc)."""
    base = {"temperature": 0, "max_tokens": args.max_tokens, "reasoning_effort": "off"}
    turn1 = {**base, "messages": [{"role": "user", "content": PROMPT}]}
    context = ("--context", "131072")
    results: dict[str, bool] = {}

    srv, port = start(args.model, args, *context)
    try:
        a1, _, _ = stream_chat(port, turn1)
        turn2 = {**base, "messages": turn1["messages"] + [{"role": "assistant", "content": a1}, {"role": "user", "content": FOLLOW_UP}]}
        a2, _, _ = stream_chat(port, turn2)
    finally:
        rc, _ = stop(srv)
    print(f"reference (never unloaded): turn 1 {a1!r}, turn 2 {a2!r}")
    results["the reference answers"] = bool(a1) and bool(a2) and rc == 0

    state_dir = Path(args.state_dir or ROOT / ".deps" / "q4unload-check")
    shutil.rmtree(state_dir, ignore_errors=True)
    state_dir.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        link = Path(tmp) / Path(args.model).name
        link.symlink_to(Path(args.model).resolve())
        srv, port = start(str(link), args, *context, "--idle-unload", "5", "--state-dir", str(state_dir))
        rc, err = -1, ""
        try:
            text, _, _ = stream_chat(port, turn1)
            loaded = footprint_gib(srv.pid)
            print(f"turn 1: {'identical' if text == a1 else 'DIFFERENT ' + repr(text)}; footprint loaded {loaded:.2f} GiB")
            results["turn 1"] = text == a1

            def wait_unloaded() -> float:
                """Until /health says so, then until the memory is free; returns the footprint."""
                deadline = time.monotonic() + 60
                while True:
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
                    conn.request("GET", "/health")
                    health = json.loads(conn.getresponse().read())
                    conn.close()
                    if not health["loaded"]:
                        break
                    if time.monotonic() > deadline:
                        raise SystemExit("the model is still loaded after 60 s")
                    time.sleep(0.5)
                now, last = footprint_gib(srv.pid), float("inf")
                for _ in range(30):   # below half of the loaded one: two equal readings before the close say nothing
                    if abs(last - now) < 0.05 and now < loaded / 2:
                        break
                    time.sleep(1)
                    last, now = now, footprint_gib(srv.pid)
                return now

            unloaded = []
            for cycle in (1, 2, 3):
                unloaded.append(wait_unloaded())
                text, usage, ttft = stream_chat(port, turn2)
                cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", -1)
                print(f"cycle {cycle}: footprint unloaded {unloaded[-1]:.2f} GiB; turn 2 after the reload: ttft {ttft * 1000:.0f} ms, "
                      f"cached {cached}/{usage.get('prompt_tokens')}, {'identical' if text == a2 else 'DIFFERENT ' + repr(text)}")
                results[f"cycle {cycle}"] = text == a2 and cached > 0
            results["the memory comes back"] = unloaded[2] < unloaded[0] + 0.5 and unloaded[0] < loaded / 2

            wait_unloaded()
            link.unlink()
            link.symlink_to(Path(args.ple).resolve())
            status, data = post(port, turn2)
            print(f"another file at the model's path: HTTP {status} {data.decode()}")
            link.unlink()
            link.symlink_to(Path(args.model).resolve())
            text, _, _ = stream_chat(port, turn2)
            results["a replaced model file is refused, then the right one loads"] = status == 500 and b"changed on disk" in data and text == a2
            wait_unloaded()
        finally:
            rc, err = stop(srv)
            for line in err.splitlines():
                if "model " in line or "checkpoint" in line or "restored" in line or "failed" in line:
                    print("  server:", line)
            if not args.state_dir:
                shutil.rmtree(state_dir, ignore_errors=True)
    results["SIGINT while unloaded"] = rc == 0 and "shut down cleanly" in err
    results["four reloads, each restored from disk"] = err.count("restored from disk") == 4 and err.count("model loaded again in") == 4 \
        and "not stored" not in err and "create failed" not in err
    for k, v in results.items():
        print(f"{'PASS' if v else 'FAIL'}  {k}")
    ok = all(results.values())
    print(f"QWEN4 UNLOAD CHECK: {'YES' if ok else 'NO'}{mtp_tag(args)}")
    return ok


def disconnect_check(args) -> bool:
    """dev88: a client leaves while its prompt (about 14,000 tokens, seven chunks) is read. The server stops within a chunk, and
    the same request again reuses what was read and answers as a server that starts cold."""
    para = (ROOT / "tests" / "fixtures" / "long_context_prompt.txt").read_text()
    body = {"temperature": 0, "max_tokens": args.max_tokens, "reasoning_effort": "off",
            "messages": [{"role": "user", "content": para * 11 + "\nSummarize the text above in two sentences."}]}
    data = json.dumps(body).encode()

    def running(port):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        conn.request("GET", "/health")
        out = json.loads(conn.getresponse().read())
        conn.close()
        return out["running"]

    srv, port = start(args.model, args, "--context", "16384")
    try:
        with socket.create_connection(("127.0.0.1", port)) as sock:
            sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s" % (len(data), data))
            time.sleep(4)   # one to three chunks of 2048 tokens at the 650 to 950 tok/s this Mac reads
        t0 = time.monotonic()
        while running(port) and time.monotonic() - t0 < 60:
            time.sleep(0.05)
        freed = time.monotonic() - t0
        again, usage, _ = stream_chat(port, body)
    finally:
        rc, err = stop(srv)
    cold_srv, cold_port = start(args.model, args, "--context", "16384")
    try:
        cold, _, _ = stream_chat(cold_port, body)
    finally:
        cold_rc, _ = stop(cold_srv)
    cached, total = usage["prompt_tokens_details"]["cached_tokens"], usage["prompt_tokens"]
    print(f"left after 4 s: worker free {freed:.1f} s later; again: cached {cached}/{total}, {'identical' if again == cold else 'DIFFERENT'}: {again!r}")
    ok = "client disconnected after 0 tokens" in err and freed < 6 and 0 < cached < total and cached % 2048 == 0 \
        and again == cold and bool(cold) and rc == 0 and cold_rc == 0
    print(f"QWEN4 DISCONNECT CHECK: {'YES' if ok else 'NO'}{mtp_tag(args)}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ple")
    ap.add_argument("--cache-mib", type=int, default=18432)
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--mtp-depth", type=int, default=1, choices=(1, 2))
    ap.add_argument("--mtp-pmin1", type=float, default=0.0, help="dev87: the first-draft gate (0 = off, the server's default)")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--state", action="store_true", help="dev87: only the --state-dir check")
    ap.add_argument("--disconnect", action="store_true", help="dev88: only the check of a client that leaves while its prompt is read")
    ap.add_argument("--unload", action="store_true", help="dev88: only the --idle-unload check (six model loads)")
    ap.add_argument("--state-dir", help="--state, --unload: the checkpoint directory (emptied first, kept; default .deps/q4state-check or "
                                        ".deps/q4unload-check, removed)")
    args = ap.parse_args()
    if GROW > 0:
        os.environ["RL_QWEN4_GROW_LOG"] = "1"
    if args.state:
        return 0 if state_check(args) else 1
    if args.unload:
        if not args.ple:
            ap.error("--unload needs --ple")
        return 0 if unload_check(args) else 1
    if args.disconnect:
        return 0 if disconnect_check(args) else 1
    results = {}

    # 1. the reference
    cmd = [str(BIN / "redlite-qwen4"), "generate", args.model, "--prompt", PROMPT, "--chat", "--metal", "--batch", "512",
           "--max-tokens", str(args.max_tokens), "--cache-mib", str(args.cache_mib)] + (["--ple", args.ple] if args.ple else [])
    ref = subprocess.run(cmd, capture_output=True, text=True)
    if ref.returncode != 0:
        print(ref.stderr)
        return 1
    reference = ref.stdout[:-1] if ref.stdout.endswith("\n") else ref.stdout
    print(f"reference ({len(reference)} bytes): {reference!r}")

    base = {"temperature": 0, "max_tokens": args.max_tokens, "reasoning_effort": "off"}
    first = [{"role": "user", "content": PROMPT}]
    srv, port = start(args.model, args)
    try:
        # 2. greedy stream == reference
        text, usage, ttft = stream_chat(port, {**base, "messages": first})
        flat = chat(port, {**base, "messages": first})["choices"][0]["message"]["content"]
        results["stream"] = text == reference and flat == reference
        print(f"stream: {'identical' if text == reference else 'DIFFERENT: ' + repr(text)}; non-stream "
              f"{'identical' if flat == reference else 'DIFFERENT: ' + repr(flat)}; usage {usage}; ttft {ttft * 1000:.0f} ms")
        # 3. reuse: extension (turn 2) and the mark (turn 2': another answer in place of the model's)
        text, _, _ = stream_chat(port, {**base, "messages": first})   # the state holds turn 1 again
        second = first + [{"role": "assistant", "content": text}, {"role": "user", "content": FOLLOW_UP}]
        other = first + [{"role": "assistant", "content": "Because of Rayleigh scattering."}, {"role": "user", "content": FOLLOW_UP}]
        warm3, u3, t3 = stream_chat(port, {**base, "messages": other})   # the mark: the state after turn 1's prompt
        stream_chat(port, {**base, "messages": first})
        warm2, u2, t2 = stream_chat(port, {**base, "messages": second})   # extends the state
        # 4. a tool call round trip, thinking on (greedy)
        tool_base = {"temperature": 0, "max_tokens": 2048, "tools": [WEATHER]}
        conv = [{"role": "system", "content": "Use the tools when they help."},
                {"role": "user", "content": "What is the weather in Rome right now? Use the tool."}]
        out = chat(port, {**tool_base, "messages": conv})
        msg, finish = out["choices"][0]["message"], out["choices"][0]["finish_reason"]
        calls = msg.get("tool_calls") or []
        print(f"tool turn 1: finish {finish}, reasoning {len(msg.get('reasoning_content') or '')} chars, content {msg.get('content')!r}, "
              f"calls {[(c['function']['name'], c['function']['arguments']) for c in calls]}, usage {out['usage']}")
        ok_tool = finish == "tool_calls" and len(calls) == 1 and calls[0]["function"]["name"] == "get_weather" and \
            json.loads(calls[0]["function"]["arguments"]).get("city", "").lower().startswith("rome") and bool(msg.get("reasoning_content"))
        if ok_tool:
            conv += [{"role": "assistant", "content": msg.get("content"), "reasoning_content": msg.get("reasoning_content"),
                      "tool_calls": calls},
                     {"role": "tool", "tool_call_id": calls[0]["id"], "content": "{\"temperature_c\": 18, \"sky\": \"sunny\"}"}]
            out2 = chat(port, {**tool_base, "messages": conv})
            msg2 = out2["choices"][0]["message"]
            print(f"tool turn 2: finish {out2['choices'][0]['finish_reason']}, content {msg2.get('content')!r}, usage {out2['usage']}")
            ok_tool = out2["choices"][0]["finish_reason"] == "stop" and "18" in (msg2.get("content") or "") and \
                out2["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
        results["tool round trip"] = ok_tool
        results["count_tokens"] = count_check(port)
        # 5. SIGINT during a long answer
        got = {}

        def long_stream():
            try:
                got["text"], got["usage"], _ = stream_chat(port, {"temperature": 0, "max_tokens": 4000, "reasoning_effort": "off",
                                                                 "messages": [{"role": "user", "content": "Count from 1 to 2000, one number per line."}]})
            except Exception as e:  # noqa: BLE001 - reported below
                got["error"] = repr(e)
        th = threading.Thread(target=long_stream)
        th.start()
        time.sleep(4)
    finally:
        rc, err = stop(srv)
    th.join(timeout=60)
    results["sigint"] = rc == 0 and "shut down cleanly" in err and not th.is_alive() and "error" not in got
    print(f"SIGINT: rc {rc}, stream ended with {len(got.get('text', ''))} bytes {got.get('error', '')}")
    for line in err.splitlines():
        if "prefill" in line or "MTP" in line or "unparsed" in line or "failed" in line:
            print("  server:", line)

    # 3, cold side: the same second turns from a reset state
    cold, cport = start(args.model, args, "--no-reuse")
    try:
        cold2, c2, _ = stream_chat(cport, {**base, "messages": second})
        cold3, c3, _ = stream_chat(cport, {**base, "messages": other})
    finally:
        crc, _ = stop(cold)
    cached = lambda u: u.get("prompt_tokens_details", {}).get("cached_tokens", -1)  # noqa: E731
    print(f"turn 2 (extends turn 1): warm cached {cached(u2)}/{u2.get('prompt_tokens')} ttft {t2 * 1000:.0f} ms, cold cached {cached(c2)}: "
          f"{'identical' if warm2 == cold2 else 'DIFFERENT'} {warm2!r}")
    print(f"turn 2' (another answer: back to the mark): warm cached {cached(u3)}/{u3.get('prompt_tokens')} ttft {t3 * 1000:.0f} ms, "
          f"cold cached {cached(c3)}: {'identical' if warm3 == cold3 else 'DIFFERENT'} {warm3!r}")
    results["reuse"] = warm2 == cold2 and warm3 == cold3 and bool(warm2) and bool(warm3) and cached(u2) > 0 and cached(u3) > 0 \
        and cached(c2) == 0 and cached(c3) == 0 and crc == 0
    if GROW > 0:
        results["state grow"] = sum(GROWS) > 0
    for k, v in results.items():
        print(f"{'PASS' if v else 'FAIL'}  {k}")
    ok = all(results.values())
    print(f"QWEN4 SERVER CHECK: {'YES' if ok else 'NO'}{mtp_tag(args)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
