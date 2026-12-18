#!/usr/bin/env python3
"""dev86: speed and memory of a running `redlite serve --qwen4` (llama-server), from the server's own timings.

    redlite serve --qwen4 MODEL --port 8091 --context 65536 &
    python3 scripts/dev/qwen4_bench.py --port 8091 --json out.json [--energy .deps/redmetal/redlite-energy]

Three things, each from the `timings` block of the response:
- prompt speed: a fresh prompt (a different random prefix every time, so nothing is reused) of about 4K and 30K tokens;
- decode speed: 400 tokens of code and of prose, thinking off, greedy, with the server's speculation as configured
  (the accepted share of the drafted tokens is reported);
- memory: the server's resident set and private footprint after the runs.
With --energy, the Joules the whole machine's CPU, GPU and memory used during every decode run (scripts/dev/energy.c).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import urllib.request

CODE_PROMPT = ("Write a complete Python module that implements an interval tree with insert, delete and overlap "
               "query, with docstrings and a unittest class. Output only the code.")
PROSE_PROMPT = ("Explain, in plain prose without lists, how a mixture-of-experts language model routes a token "
                "through its layers and why only a few experts run for each token.")
WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon "
         "phi chi psi omega build parse token layer cache kernel buffer thread queue index router expert").split()


def post(port: int, body: dict, timeout: int = 1800) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def filler(tokens: int, rng: random.Random) -> str:
    # about 1.3 tokens a word for this vocabulary; a random order defeats the prefix cache
    return " ".join(rng.choice(WORDS) for _ in range(int(tokens / 1.3)))


def memory_mib(port: int) -> dict:
    """The server's resident set (the mapped model's pages in memory are part of it) and its physical footprint
    (private memory: on a model wrapped in place from the file this leaves the weights out)."""
    pid = subprocess.run(["pgrep", "-f", f"llama-server.*--port {port}"], capture_output=True, text=True).stdout.split()
    if not pid:
        return {}
    out: dict = {}
    rss = subprocess.run(["ps", "-o", "rss=", "-p", pid[0]], capture_output=True, text=True).stdout.strip()
    if rss:
        out["rss_mib"] = round(int(rss) / 1024, 1)
    text = subprocess.run(["footprint", "-p", pid[0]], capture_output=True, text=True).stdout
    m = re.search(r"Footprint:\s*([\d.]+)\s*(\w+)", text) or re.search(r"phys_footprint:\s*([\d.]+)\s*(\w+)", text)
    if m:
        out["footprint_mib"] = round(float(m.group(1)) * {"KB": 1 / 1024, "MB": 1.0, "GB": 1024.0}.get(m.group(2).upper(), 1.0), 1)
    return out


class Energy:
    """Runs the sampler for the length of a `with` block; .joules holds its last JSON line (None without the tool)."""

    def __init__(self, tool: str | None):
        self.tool, self.proc, self.joules = tool, None, None

    def __enter__(self):
        if self.tool:
            self.proc = subprocess.Popen([self.tool, "--until-stdin-closes"], stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, text=True)
        return self

    def __exit__(self, *_exc):
        if self.proc:
            out, _ = self.proc.communicate("", timeout=30)
            try:
                self.joules = json.loads(out.strip().splitlines()[-1])
            except (ValueError, IndexError):
                self.joules = None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--model-id", default="qwen4-35b-a3b")
    ap.add_argument("--prompt-tokens", default="4000,30000", help="sizes of the fresh prompts (default 4000,30000)")
    ap.add_argument("--gen-tokens", type=int, default=400)
    ap.add_argument("--reps", type=int, default=3, help="decode runs per prompt; the median is reported")
    ap.add_argument("--energy", help="path of the energy sampler built from scripts/dev/energy.c")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--json")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    base = {"model": args.model_id, "temperature": 0, "reasoning_effort": "off"}
    out: dict = {"prompt": [], "decode": []}

    post(args.port, {**base, "messages": [{"role": "user", "content": "Say ok."}], "max_tokens": 4})   # warm up
    for n in [int(x) for x in args.prompt_tokens.split(",") if x]:
        r = post(args.port, {**base, "messages": [{"role": "user", "content": filler(n, rng) + "\nSay ok."}], "max_tokens": 1})
        t = r["timings"]
        out["prompt"].append({"tokens": t["prompt_n"], "tok_s": round(t["prompt_per_second"], 1)})
        print(f"prompt  {t['prompt_n']:6d} tokens  {t['prompt_per_second']:8.1f} tok/s", flush=True)

    for name, prompt in (("code", CODE_PROMPT), ("prose", PROSE_PROMPT)):
        runs = []
        for _ in range(args.reps):
            with Energy(args.energy) as e:
                # a different first line every run, or the server answers from its cached prefix in no time
                r = post(args.port, {**base, "max_tokens": args.gen_tokens,
                                     "messages": [{"role": "user", "content": f"(run {rng.randrange(10**9)})\n{prompt}"}]})
            t = r["timings"]
            run = {"tokens": t["predicted_n"], "tok_s": round(t["predicted_per_second"], 1),
                   "draft_n": t.get("draft_n", 0), "draft_accepted": t.get("draft_n_accepted", 0)}
            if e.joules:
                run["joules"] = e.joules
                run["j_per_token"] = round(e.joules["total_j"] / max(1, t["predicted_n"]), 3)
            runs.append(run)
        runs.sort(key=lambda x: x["tok_s"])
        med = runs[len(runs) // 2]
        out["decode"].append({"kind": name, **med, "all_tok_s": [x["tok_s"] for x in runs]})
        acc = f"  drafts accepted {med['draft_accepted']}/{med['draft_n']}" if med["draft_n"] else ""
        energy = f"  {med['j_per_token']:.3f} J/token ({med['joules']['watts']:.1f} W)" if "joules" in med else ""
        print(f"decode  {name:5s} {med['tokens']:4d} tokens  {med['tok_s']:7.1f} tok/s (runs {out['decode'][-1]['all_tok_s']}){acc}{energy}",
              flush=True)

    out.update(memory_mib(args.port))
    if "rss_mib" in out:
        print(f"server resident {out['rss_mib'] / 1024:.2f} GiB, private footprint {out.get('footprint_mib', 0) / 1024:.2f} GiB")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
