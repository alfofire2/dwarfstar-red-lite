#!/usr/bin/env python3
"""dev86 (stage A of the native Qwen4 server), development only: the chat format against llama.cpp at the Qwen4 pin.

    qwen4_chat_check.py MODEL [--ple TABLE] [--port P]

For every conversation of tests/test_native_server_qwen4.py (single and multi turn, system prompts, tools, tool calls and
their results in and out of order, thinking on, off and at each effort) the ids redlite-qwen4-server would prefill
(`redlite-qwen4 tokenize MODEL --chat-json`: the server core's renderer and the native tokenizer) are compared with
llama-server's /apply-template of the same request body. dev87: the server core encodes every data span on its own, as
Qwen's encoder does, so its ids may differ from llama.cpp's joint /tokenize where text would merge across a data /
protocol boundary. The check is therefore: the ids detokenize (llama-server's /detokenize) to the template's text byte
for byte, and the control tokens are the same ones in the same order as in llama.cpp's ids; the conversations whose ids
differ from the joint encoding are counted (scripts/dev/qwen4_segment_ids_check.py checks the ids against Qwen's encoder).
Without --port it starts the pin's llama-server on 127.0.0.1:8094 on the CPU (-ngl 0: the weights are mapped, nothing runs
on the GPU) and stops it at the end. Needs scripts/bootstrap_qwen4.sh and bash scripts/build_qwen4.sh.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from test_native_server_qwen4 import BASH, CONVERSATIONS, READ, call  # noqa: E402

# a longer agent-like session on top of the unit-test conversations: pi's shape (a system prompt, four tools, several
# rounds with reasoning, multi-line arguments and results, unicode)
EDIT = {"type": "function", "function": {"name": "edit", "description": "Replace text in a file.", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}, "edits": {"type": "array", "items": {
        "type": "object", "properties": {"oldText": {"type": "string"}, "newText": {"type": "string"}}}}},
    "required": ["path", "edits"]}}}
AGENT = ([
    {"role": "system", "content": "You are an expert coding assistant.\n\nAvailable tools:\n- read\n- bash\n- edit\n"},
    {"role": "user", "content": "Fix the failing test in stats.py — run the tests first."},
    {"role": "assistant", "content": "", "reasoning_content": "Run the tests.\n", "tool_calls": [call("t1", "bash", {"command": "python3 -m unittest -q"})]},
    {"role": "tool", "tool_call_id": "t1", "content": "F\n======\nFAIL: test_mean\nAssertionError: 2 != 2.5\n"},
    {"role": "assistant", "content": "The mean is wrong.", "reasoning_content": "Read stats.py.", "tool_calls": [call("t2", "read", {"path": "stats.py"})]},
    {"role": "tool", "tool_call_id": "t2", "content": "def mean(xs):\n    return sum(xs) // len(xs)\n"},
    {"role": "assistant", "content": "", "reasoning_content": "Integer division.", "tool_calls": [
        call("t3", "edit", {"path": "stats.py", "edits": [{"oldText": "sum(xs) // len(xs)", "newText": "sum(xs) / len(xs)"}]})]},
    {"role": "tool", "tool_call_id": "t3", "content": "Successfully replaced 1 block in stats.py."},
], [READ, BASH, EDIT], {"reasoning_effort": "high"})


def post(port: int, path: str, body: dict) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def wait_ready(port: int, proc: subprocess.Popen | None) -> None:
    for _ in range(600):
        if proc and proc.poll() is not None:
            sys.exit(f"qwen4 chat check: FAILED (llama-server exited with {proc.returncode})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(0.5)
    sys.exit("qwen4 chat check: FAILED (llama-server not ready after 300 s)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ple", help="the n-gram table for a build without its part 2 (llama-server --ple)")
    ap.add_argument("--port", type=int, help="a llama-server at the Qwen4 pin already running on this port")
    args = ap.parse_args()
    native = ROOT / ".deps" / "redmetal" / "redlite-qwen4"
    proc = None
    port = args.port or 8094
    if not args.port:
        exe = ROOT / ".deps" / "llama.cpp-qwen4" / "build" / "bin" / "llama-server"
        cmd = [str(exe), "-m", args.model, "--host", "127.0.0.1", "--port", str(port), "-c", "4096", "-ngl", "0",
               "--no-warmup", "--jinja", "--parallel", "1"] + (["--ple", args.ple] if args.ple else [])
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_ready(port, proc)
        cases = [(m + [{"role": "user", "content": "next"}] if m[-1]["role"] == "assistant" else m, t, e)
                 for m, t, e in CONVERSATIONS + [AGENT]]
        bodies = []
        for messages, tools, extra in cases:
            body = {"messages": messages, **extra}
            if tools:
                body["tools"] = tools
            bodies.append(body)
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            f.write("".join(json.dumps(b, ensure_ascii=False) + "\n" for b in bodies))
            path = f.name
        out = subprocess.run([str(native), "tokenize", args.model, "--chat-json", path], capture_output=True, text=True)
        Path(path).unlink()
        if out.returncode != 0:
            print(f"qwen4 chat check: FAILED (redlite-qwen4 tokenize --chat-json: {out.stderr.strip()})")
            return 1
        lines = out.stdout.splitlines()
        first_special = post(port, "/tokenize", {"content": "<|endoftext|>", "add_special": False, "parse_special": True})["tokens"]
        if len(first_special) != 1:
            print("qwen4 chat check: FAILED (<|endoftext|> is not one token)")
            return 1
        total = differ = 0
        for i, body in enumerate(bodies):
            prompt = post(port, "/apply-template", body)["prompt"]
            ref = post(port, "/tokenize", {"content": prompt, "add_special": False, "parse_special": True})["tokens"]
            got = [int(x) for x in lines[i].split(",")] if i < len(lines) and lines[i] else []
            text = post(port, "/detokenize", {"tokens": got})["content"]
            if text != prompt:
                at = next((k for k, (a, b) in enumerate(zip(text, prompt)) if a != b), min(len(text), len(prompt)))
                print(f"qwen4 chat check: FAILED (conversation {i}: the native ids' text differs from the template's at character {at})")
                print("  native:   ", json.dumps(text[max(0, at - 60):at + 60]))
                print("  llama.cpp:", json.dumps(prompt[max(0, at - 60):at + 60]))
                return 1
            if [t for t in got if t >= first_special[0]] != [t for t in ref if t >= first_special[0]]:
                print(f"qwen4 chat check: FAILED (conversation {i}: control tokens differ from llama.cpp's)")
                return 1
            total += len(got)
            differ += got != ref
            efforts = body.get("reasoning_effort") or body.get("chat_template_kwargs", {}) or "default"
            print(f"PASS  conversation {i}: {len(body['messages'])} messages, tools {len(body.get('tools', []))}, "
                  f"effort {efforts}: {len(got)} ids, same text and control tokens"
                  + ("" if got == ref else f" ({len(ref)} ids in llama.cpp's joint encoding)"))
        print(f"qwen4 chat check: OK ({len(bodies)} conversations, {total} ids: the template's text and control tokens of "
              f"llama.cpp at the Qwen4 pin; ids equal its joint encoding in {len(bodies) - differ}, {Path(args.model).name})")
        return 0
    finally:
        if proc:
            proc.terminate()
            proc.wait(timeout=30)


if __name__ == "__main__":
    sys.exit(main())
