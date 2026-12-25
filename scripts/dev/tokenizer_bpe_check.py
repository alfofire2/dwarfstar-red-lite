#!/usr/bin/env python3
"""The two BPE merge loops of redlite_native_tokenizer.c give the same ids (dev88).

Each input is tokenized with RL_TOK_HEAP_MIN=2 (the heap for every word) and RL_TOK_HEAP_MIN=1000000000 (the scan for
every word); any difference is a failure. Reads the vocabulary only: CPU, no GPU.

  scripts/dev/tokenizer_bpe_check.py MODEL [--qwen4] [--bin DIR] [--big]

--qwen4: MODEL is a Qwen4 file (redlite-qwen4 tokenize); without it, redlite-engine tokenize, which takes the generated
inputs on --text (its --file splits lines above 65535 bytes) and prints the first 16384 ids only: those are compared,
with the total count. --big: also 200,000 random letters, heap run only (the scan takes minutes).
"""
import argparse, os, random, re, string, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures"


def inputs(big):
    """(name, text) pairs; the seed is fixed, so a failure reproduces."""
    r = random.Random(20261225)
    pick = lambda alphabet, n: "".join(r.choices(alphabet, k=n))
    cjk = ("的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能下过子说产种面而方后多定"
           "行学法所民得经十三之进着等部度家电力里如水化高自二理起小物现实量都两体制机当使点从业本去把性好应开它合还因由其"
           "些然前外天政四日那社义事平形相全表间样与关各重新线内数正心反你明看原又么利比或但质气第向道命此变条只没结解问意"
           "建月公无系军很情者最立代想已通并提直题党程展五果料象员革位入常文总次品式活设及管特件长求老头基资边流路级少图山"
           "统接知较将组见计别她手角期根论运农指几九区强放决西被干做必战先回则任取据处队南给色光门即保治北造百规热领七海口")
    accented = "àáâäãåæçèéêëìíîïñòóôöõøùúûüýÿœšžłđğşőűřčěťňůÀÉÎÕÜÇÑ"
    printable = "".join(c for c in string.printable[:94] if c not in string.digits)
    letters_only = "".join(c for c in (FIXTURES / "long_context_prompt.txt").read_text() if c.isalpha())
    classes = [string.ascii_lowercase, string.ascii_letters, cjk, accented, printable,
               "=", "-", ".", " ", "\n", "\t", "a", ["ab"], ["abc"]]
    mix, size = [], 0
    while size < 20000:
        alphabet, n = r.choice(classes), r.randint(1, 200)
        chunk = "".join(r.choices(alphabet, k=n))
        mix.append(chunk)
        size += len(chunk.encode())
    out = [
        ("random lower 1,000", pick(string.ascii_lowercase, 1000)),
        ("random lower 20,000", pick(string.ascii_lowercase, 20000)),
        ("a x 50,000", "a" * 50000),
        ("ab x 25,000", "ab" * 25000),
        ("abc x 16,667", "abc" * 16667),
        ("random mixed case 20,000", pick(string.ascii_letters, 20000)),
        ("real text, letters only", (letters_only * (30000 // len(letters_only) + 1))[:30000]),   # the fixture is short: repeated
        ("CJK 10,000 chars", pick(cjk, 10000)),
        ("accented Latin 20,000 chars", pick(accented, 20000)),
        *((f"run of {name} x 20,000", c * 20000) for name, c in
          (("=", "="), ("-", "-"), (".", "."), ("spaces", " "), ("newlines", "\n"), ("tabs", "\t"))),
        ("random printable ASCII 20,000", pick(printable, 20000)),
        ("mix of all classes", "".join(mix)),
    ]
    if big:
        out.append(("random lower 200,000", pick(string.ascii_lowercase, 200000)))
    return out


def escape(text):
    """One corpus line, as the tools' --file reads it."""
    return text.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")


def run(cmd, heap_min):
    env = dict(os.environ, RL_TOK_HEAP_MIN=str(heap_min))
    t = time.monotonic()
    p = subprocess.run(cmd, env=env, capture_output=True)
    seconds = time.monotonic() - t
    if p.returncode:
        sys.exit(f"TOKENIZER BPE CHECK: NO ({cmd[0]} exit {p.returncode}: {p.stderr.decode(errors='replace')[-400:]})")
    return p.stdout, p.stderr.decode(errors="replace"), seconds


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("--qwen4", action="store_true")
    ap.add_argument("--bin", default=str(ROOT / ".deps" / "redmetal"))
    ap.add_argument("--big", action="store_true")
    a = ap.parse_args()
    tool = [str(Path(a.bin) / ("redlite-qwen4" if a.qwen4 else "redlite-engine")), "tokenize", a.model]
    corpora = [(FIXTURES / n).read_text() for n in ("tokenizer_corpus.txt", "qwen4_tokenizer_corpus.txt")]
    joined = "".join("".join(c.splitlines()) for c in corpora)
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        cases = []  # name, bytes, tool arguments, output is one line of ids per input line
        for name, body in (("corpus lines", "".join(corpora)), ("corpus lines joined", joined + "\n")):
            path = Path(tmp) / f"{len(cases)}.txt"
            path.write_text(body)
            cases.append((name, len(body.encode()), ["--file", str(path)], True))
        for name, text in inputs(a.big):
            if a.qwen4:
                path = Path(tmp) / f"{len(cases)}.txt"
                path.write_text(escape(text) + "\n")
                cases.append((name, len(text.encode()), ["--file", str(path)], True))
            else:
                cases.append((name, len(text.encode()), ["--text", text], False))
        for name, size, args, by_line in cases:
            heap, err, t_heap = run(tool + args, 2)
            ids_line = heap if by_line else heap.split(b"\n", 1)[0]
            total = re.search(r"the text has (\d+) ids", err)
            count = int(total.group(1)) if total else len(re.findall(rb"\d+", ids_line))
            note = f" (first 16384 of {count} compared)" if total else ""
            if name == "random lower 200,000":
                print(f"{name}: {size} bytes, {count} ids, heap {t_heap:.2f} s, scan not run{note}", flush=True)
                continue
            scan, err_scan, t_scan = run(tool + args, 1000000000)
            same = heap == scan and err == err_scan and count > 0
            ok = ok and same
            print(f"{name}: {size} bytes, {count} ids, heap {t_heap:.2f} s, scan {t_scan:.2f} s"
                  f"{note}{'' if same else '  DIFFERENT'}", flush=True)
    print(f"TOKENIZER BPE CHECK: {'YES' if ok else 'NO'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
