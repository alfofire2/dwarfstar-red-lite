#!/usr/bin/env python3
"""dev86: real-model check of redlite-qwen4-server (the native Qwen4 server), modeled on server_check.py.

    python3 scripts/dev/qwen4_server_check.py MODEL [--ple TABLE] [--cache-mib 18432] [--mtp [--mtp-depth 2]] [--max-tokens 64]

1. greedy reference: redlite-qwen4 generate MODEL --prompt P --chat --metal --batch 512 (one user turn, thinking off)
2. redlite-qwen4-server MODEL --port 0: the streamed greedy answer to the same turn (reasoning_effort "off") must equal
   the reference byte for byte and end with finish_reason and [DONE]; stream=false must give the same content
3. state reuse: turn 2' replaces turn 1's answer with another one (right after turn 1: the state must go back to the
   mark after turn 1's prompt), turn 2 extends turn 1 (its answer, then a new user message; after turn 1 again); both report cached tokens, and their greedy answers
   must equal those of a server started with --no-reuse (cached 0), which runs after this one stops
4. a tool call round trip with thinking on: the model calls get_weather (finish_reason tool_calls, reasoning_content
   present), the result goes back as a tool message, the final answer uses it
5. SIGINT during a long streamed answer: the stream ends, the server exits 0 ("shut down cleanly")
Prints "QWEN4 SERVER CHECK: YES" on success. One model process at a time: the servers run one after the other.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from server_check import post, stream_chat  # noqa: E402

BIN = ROOT / ".deps" / "redmetal"
PROMPT = "Why is the sky blue? Answer in one sentence."
FOLLOW_UP = "Now explain it to a five-year-old, in two sentences."
WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
           "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}},
                          "required": ["city"]}}}


def start(model: str, args, *extra: str):
    cmd = [str(BIN / "redlite-qwen4-server"), model, "--port", "0", "--cache-mib", str(args.cache_mib), "--context", "8192"]
    cmd += (["--ple", args.ple] if args.ple else []) + (["--mtp", "--mtp-depth", str(args.mtp_depth)] if args.mtp else []) + list(extra)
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
    return rc, srv.stderr.read()


def chat(port: int, body: dict) -> dict:
    status, data = post(port, body)
    out = json.loads(data)
    if status != 200:
        raise SystemExit(f"HTTP {status}: {out}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ple")
    ap.add_argument("--cache-mib", type=int, default=18432)
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--mtp-depth", type=int, default=1, choices=(1, 2))
    ap.add_argument("--max-tokens", type=int, default=64)
    args = ap.parse_args()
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
    for k, v in results.items():
        print(f"{'PASS' if v else 'FAIL'}  {k}")
    ok = all(results.values())
    print(f"QWEN4 SERVER CHECK: {'YES' if ok else 'NO'}{f' (--mtp --mtp-depth {args.mtp_depth})' if args.mtp else ''}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
