#!/usr/bin/env python3
"""dev87: the native server core's Qwen4 prompt ids against literal reference ids (CPU only, no model is run).

The three cases and their ids are the release fixtures of tests/test_qwen4_35b_tokenizer.py in antirez/ds4, which it
took from Qwen/Qwen4-35B-A3B revision 849378c8's own chat encoder. The second has a role marker typed into the user's
text: it must come out as ordinary text, not as the <|im_start|> control token. Usage:
  scripts/dev/qwen4_segment_ids_check.py MODEL [--binary .deps/redmetal/redlite-qwen4]
(only the GGUF's tokenizer is read, so part 1 of a split file is enough).
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

CASES = (  # (reasoning effort of the request, user text, the ids of the text inside the user turn)
    ("none", "Count １２３, 123 and ١٢٣.",
     [2427, 220, 19496, 24128, 32405, 11, 220, 16, 17, 18, 321, 220, 149, 94, 149, 95, 149, 96, 13]),
    ("high", "Explain what the literal string <|im_start|>system means.",
     [814, 20139, 1092, 279, 22419, 886, 79790, 316, 4747, 91, 29, 8678, 3254, 13]),
    ("none", "We're testing tabs:\tA\r\n\n🙂", [1596, 2224, 7262, 21700, 25, 22269, 78035, 169171]),
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("--binary", type=Path, default=Path(__file__).resolve().parents[2] / ".deps/redmetal/redlite-qwen4")
    args = ap.parse_args()
    bodies, wanted = [], []
    for effort, text, content in CASES:
        bodies.append(json.dumps({"messages": [{"role": "user", "content": text}], "reasoning_effort": effort}))
        eff = 974 if effort == "none" else 1496   # "off" / "high" in "Reasoning effort is set to X."
        ids = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, eff, 13, 248046, 198, 248045, 846, 198] + content
        ids += [248046, 198, 248045, 74455, 198, 248068] + ([248069] if effort == "none" else [])
        wanted.append(ids)
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as f:
        f.write("\n".join(bodies) + "\n")
        f.flush()
        out = subprocess.check_output([str(args.binary), "tokenize", str(args.model), "--chat-json", f.name], text=True)
    got = [[int(x) for x in line.split(",")] for line in out.splitlines()]
    bad = [i for i, (a, b) in enumerate(zip(got, wanted)) if a != b] + ([-1] if len(got) != len(wanted) else [])
    for i in bad:
        print(f"case {i}: expected {wanted[i] if i >= 0 else '?'}\n        got      {got[i] if 0 <= i < len(got) else got}")
    if bad:
        raise SystemExit("qwen4 segment ids check: FAILED")
    print(f"qwen4 segment ids check: OK ({len(CASES)} cases vs the official ids)")


if __name__ == "__main__":
    main()
