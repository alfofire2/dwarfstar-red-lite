# dev88 track D: the third token of an MTP pass, experiments with kill rules

> **For the implementer:** read sections 4 and 5 of [REDLITE_DEV88_PLAN.md](REDLITE_DEV88_PLAN.md) first (machine,
> variables, the lock, commits, reports), then this page up to "WP D0", then only your work package. Line numbers are
> those of commit `ee851cb`; earlier packages and track C move them, so search for the quoted string.

**Goal:** find out why llama.cpp's third token of a speculative pass costs about 4.5 ms and ours 6.9, and take whatever
part of the difference can be had with every output bit unchanged.

**Architecture:** with two MTP drafts the native Qwen4 runtime checks three tokens ("rows") in one trunk pass, one
command buffer with one serial compute encoder. Rows are independent of each other inside a layer's expert stage and
inside its attention, yet they are encoded one after the other. The track lets those dispatches overlap on a concurrent
encoder, with the same pipeline objects and the same kernels, only other buffer offsets; no Metal kernel is written or
changed. D0 and D4 are measurements by the orchestrator, D1 is a kill test, D2 and D3 happen only if D1 passes.

Short names: **QM** = `native/redmetal_qwen4.m`, **TK** = `native/redmetal_topk.m`, **MT** =
`native/redlite_native_qwen4_metal_test.c`. A *step* is one plain token, a *pass* is a verify pass of two or three rows.

**What is known** (Apple M4 Max 48 GiB, ISTA IQ3_S; [REDLITE_DEV87_VERIFY.md](REDLITE_DEV87_VERIFY.md),
[REDLITE_DEV87_ENGINES.md](REDLITE_DEV87_ENGINES.md)):

| ms per step or pass | step | two rows | three rows | third token |
| --- | --- | --- | --- | --- |
| native, draft block included | 13.4 | 20.5 | 27.4 | 6.9 |
| native, trunk only (`RL_QWEN4_PROFILE=1`, wall) | 13.39 | 19.14 | 24.60 | 5.46 |
| llama.cpp, drafting included | 13.1 | 19.8 to 20.2 | 24.3 to 24.7 | about 4.5 |

The third row by stage (`RL_QWEN4_PROFILE=2`, which sums to 5.57 and not 5.46, because it ends the command buffer at
every stage): routed experts 2.35, DeltaNet 0.93, hyper-connection reads 0.72, attention 0.69, head 0.41, router and
shared expert 0.32, indexer 0.15.

**Files**

| File | Package | What it is responsible for |
| --- | --- | --- |
| `$DEV88_OUT/D0/engine_passes.py` (outside git) | D0, D4 | ms per pass and drafts kept, native and llama.cpp, from the servers' logs |
| `$DEV88_OUT/D1/passes_ab.py` (outside git) | D1, D2, D3 | alternated profile runs of three-row passes under different switches |
| `native/redmetal_qwen4.m` | D1, D2, D3 | encoder type, barriers, groups of independent dispatches |
| `native/redmetal_topk.m`, `.h` | D1 | one new function: the experts of several rows in one concurrent encoder |
| `native/redlite_native_qwen4.h` | D1, D3 | two counters at the end of `rl_qwen4_metal_stats` |
| `native/redlite_native_qwen4_metal_test.c` | D1, D3 | `conc_check`: concurrent passes against serial ones, bit for bit |
| `native/redlite_native_qwen4_cli.c` | D1 | `metal-parity --verify` prints the counter |
| `scripts/build_qwen4_metal.sh` | D1, D2 | the suite's second run uses the non-default setting |
| `scripts/dev/qwen4_mtp_depth_bench.py` | D2 | `--ab VAR` |
| `tests/test_qwen4_depth_bench.py` | D2 | create: the two configurations `--ab` compares |
| `docs/REDLITE_DEV88_VERIFY.md` | all | create in D0: the track's result page |

**Track constraints**

- Every kept row stays byte-equal to a single step. A difference in one bit is a failure of the package, not a tolerance.
- The one-token step, the prefill and the MTP block's own steps stay on the serial encoder, whatever the switches say.
- No Metal kernel source changes, no new pipeline objects: fast math makes any rewritten kernel lose bit-identity.
- `RL_QWEN4_VERIFY_CONC`: `1` on, `0` off; default 0 in D1, 1 from D2 on. `RL_QWEN4_VERIFY_GROUPS`: a bit mask for
  measuring (1 experts, 2 attention, 4 Q5_K, 8 q/k/v, 16 DeltaNet inputs), removed at the end of the track.
- No function signature in `redmetal_topk.h` changes: Qwen3-Next and the Python bridge link it. One is added.
- Expert cache 18432 MiB, `--batch 512`, greedy, on `$MODEL` with `--ple "$PLE"`, in every measurement.
- A verdict is a number with its rule written before the run. "Almost" is "not kept".

**Commands of this track**

Run them from the root of the worktree (D0 and D4: from anywhere). CPU only:

```bash
bash -c 'ROOT=$PWD; . scripts/qwen4_metal_sources.sh; xcrun --sdk macosx clang "${QWEN4_METAL_FLAGS[@]}" -Werror -fsyntax-only \
  native/redmetal_qwen4.m native/redmetal_topk.m native/redlite_native_qwen4_metal_test.c'      # seconds: compiles, runs nothing
bash scripts/build_qwen4_server.sh                                                               # builds, then runs --help only
PYTHONPATH=. python3 -m unittest tests.test_qwen4_depth_bench -v                                 # D2
```

With the lock (all of these use the GPU, also the model-free one):

```bash
$GPU bash scripts/build_qwen4_metal.sh        # the fast loop: builds redlite-qwen4-metal-test and runs the suite twice, no model
$GPU bash scripts/build_qwen4.sh              # redlite-qwen4 (its selftest runs Metal on a synthetic file)
```

**Review focus** (what a naive version misses, and the test that pins it; all are calls of `conc_check` in MT's `suite()`)

1. A missing barrier shows only in some runs. `conc_check(path, &verify_fused, 12u, 1)` repeats thirteen passes ten
   times, and D1 step 6 removes a barrier on purpose to see it fail.
2. A file whose experts do not fit the fused kernel takes the old per-row path inside the concurrent encoder and must
   stay correct there. `conc_check(path, &with_verify, 12u, 0)` (experts of width 256).
3. A pass after a take-back, past the indexer's top-k, where the kept blocks are chosen on the GPU in the same command
   buffer. Both calls above: every third pass is taken back by one row and the last four lie past the top-k.
4. Above 256 positions two rows' attention would share one buffer of partial results. `conc_check(path, &conc_dense,
   250u, 1)` and `conc_check(path, &conc_kept, 250u, 1)` (D3), which cross position 256 inside a pass.
5. A context so small that the buffer cannot hold one region per row. D3's check on `verify_fused` with its context of
   60 positions (two blocks): three rows must fall back to one after the other.

**Do not retry.** Each of these has been measured here and lost:

| Idea | Reference |
| --- | --- |
| Unpack a weight block once for several vectors in the Q4_K, Q5_K or Q6_K kernels | not bit-identical: `docs/WHAT_DID_NOT_WORK.md` lines 52 and 706 to 712; REDLITE_DEV87_VERIFY.md, "Attempts" |
| A third vector behind a function constant in a row kernel | it changes the arithmetic even when the guarded code is dead: `docs/WHAT_DID_NOT_WORK.md` line 527 |
| Rewriting the DeltaNet recurrence kernel | not bit-identical: `docs/WHAT_DID_NOT_WORK.md` line 521 |
| A concurrent encoder for the one-token step | 2 % slower: `docs/WHAT_DID_NOT_WORK.md` line 46 |
| Both rows' gate/up in one dispatch | +2.1 %, inside the spread, reverted: `docs/WHAT_DID_NOT_WORK.md` line 53 |
| Tuning the draft gates | a replay of the recorded passes gave at most +0.8 % on prose and +0.5 % on code; [REDLITE_DEV87_GATE.md](REDLITE_DEV87_GATE.md) has the measured thresholds |

Rows that are not bit-identical are the owner's decision (section 6 of the master). Nothing on this page prepares it.

---

## WP D0: Attribute llama.cpp's cheap third token (no code)

**Outcome.** A table that says how many of the 2.4 ms between our third token and llama.cpp's come from its concurrent
encoder and how many from its fused operations.

**Files.** Create `$DEV88_OUT/D0/engine_passes.py` (outside git) and `docs/REDLITE_DEV88_VERIFY.md`. No source changes.

**Interfaces.** Consumes `REQS` and `post` of `scripts/dev/qwen4_mtp_depth_bench.py`, `llama-server` at the pin
(`$REDLITE_MAIN/.deps/llama.cpp-qwen4`) and `redlite-qwen4-server` built in `$REDLITE_MAIN`. Produces the script, which D4
uses, and the result page, which every package extends.

**Decisions**

- The switches, in the pinned source under `ggml/src/ggml-metal/`: `GGML_METAL_CONCURRENCY_DISABLE`
  (`ggml-metal-context.m:142`) and `GGML_METAL_FUSION_DISABLE` (`ggml-metal-device.m:1314`). Both test only whether the
  variable exists, so `=0` also disables: to leave one on, do not set it. `GGML_METAL_GRAPH_OPTIMIZE_DISABLE`
  (`ggml-metal-context.m:151`) reorders the graph for concurrency; it is not varied.
- What they do: the encoder is concurrent (`ggml_metal_encoder_init`, `ggml-metal-device.m`), and an operation gets a
  barrier only if it reads or writes a range that an earlier one since the last barrier wrote (`ggml-metal-ops.cpp:224`
  to `:250`).
- Milliseconds are derived as dev87 did: one server per configuration, context 32768, a discarded warm-up request of 200
  tokens, then the greedy requests at 600 tokens twice, the second round used. llama.cpp prints `eval time = MS / N
  tokens` and `draft acceptance = R ( KEPT accepted / ...)`: passes = N - KEPT, ms per pass = MS / passes. The native
  server prints decode ms and its passes. Both include the drafting.
- Second token = pass(1 draft) - step; third token = pass(2 drafts) - pass(1 draft).
- Requests: `code` and `rewrite a file with type hints` (numbers 0 and 5 of `REQS`). Each configuration is measured
  twice, the second time in reverse order.
- The table does not decide D1. With either setting llama.cpp puts the experts of **all** rows into one dispatch
  (`ne123 = ne20*ne21`, `ggml-metal-ops.cpp:3245`), so the overlap that D1 tries is still there when its encoder is
  serial. It decides how much to expect from D3, whose groups are the encoder's kind of overlap.

**Steps**

- [ ] 1. Save this as `$DEV88_OUT/D0/engine_passes.py`. Its parser was checked against six server logs of 2026-12-23
  (it gives back the numbers of `benchmarks/m4max-dev87-qwen4-engines.json`); its server half has not been run.

```python
#!/usr/bin/env python3
"""engine_passes.py OUT_DIR [--reqs 0,5|all] [--rounds 2] [--verbose] CONFIG ...   (dev88 D0 and D4; run through $GPU)
CONFIG = ENGINE:DRAFTS[:NAME=VALUE[,NAME=VALUE]]; ENGINE is native, llama (drafts with $MTP_HEAD) or llama-infile (drafts
with the MTP block inside $MODEL). One server per CONFIG: a discarded warm-up, then the requests --rounds times, the last
round is reported. Every number comes from the server's own log."""
import argparse, json, os, re, signal, statistics, subprocess, sys, time, urllib.request  # noqa: E401
from pathlib import Path

ENV, PORT = os.environ, "8093"
MAIN = Path(ENV["REDLITE_MAIN"])
sys.path.insert(0, str(MAIN / "scripts" / "dev"))
import qwen4_mtp_depth_bench as bench  # noqa: E402   (REQS, post)


def command(engine, drafts, verbose):
    if engine == "native":
        return [str(MAIN / ".deps/redmetal/redlite-qwen4-server"), ENV["MODEL"], "--ple", ENV["PLE"], "--port", PORT, "--cache-mib", "18432",
                "--context", "32768"] + [[], ["--mtp"], ["--mtp", "--mtp-depth", "2", "--mtp-pmin", "0"]][drafts]
    cmd = [str(MAIN / ".deps/llama.cpp-qwen4/build/bin/llama-server"), "-m", ENV["MODEL"], "--ple", ENV["PLE"], "--host", "127.0.0.1",
           "--port", PORT, "-c", "32768", "-ngl", "999", "--jinja", "--parallel", "1"] + (["-lv", "4"] if verbose else [])
    if drafts:
        cmd += (["-md", ENV["MTP_HEAD"]] if engine == "llama" else []) + ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(drafts)]
    return cmd


def parse(text):
    """One dict per request: tokens, ms (decode), passes (single steps included), first and both (passes that kept the
    first draft, both drafts; None where the log does not say: llama.cpp prints them only with --verbose)."""
    rows = []
    for line in text.splitlines():
        if m := re.search(r"decode (\d+) tok (\d+) ms|\|\s+eval time =\s+([\d.]+) ms /\s+(\d+) tokens", line):
            n, ms = int(m[1] or m[4]), float(m[2] or m[3])
            rows.append({"tokens": n, "ms": ms, "passes": n, "first": 0, "both": 0})
        elif m := re.search(r"MTP: (\d+) two-token passes, draft kept in (\d+) .*?(\d+) single steps", line):
            rows[-1].update(passes=int(m[1]) + int(m[3]), first=int(m[2]))
        elif m := re.search(r"MTP depth 2: (\d+) passes .*first draft kept in (\d+) .*second in (\d+), (\d+) single", line):
            rows[-1].update(passes=int(m[1]) + int(m[4]), first=int(m[2]), both=int(m[3]))
        elif m := re.search(r"draft acceptance = [\d.]+ \(\s*(\d+) accepted /", line):
            rows[-1].update(passes=rows[-1]["tokens"] - int(m[1]), first=None, both=None)
        elif m := re.search(r"acc per pos = \(([\d., ]+)\)", line):
            a = [float(x) for x in m[1].split(",")] + [0.0]
            rows[-1].update(first=round(a[0] * rows[-1]["passes"]), both=round(a[1] * rows[-1]["passes"]))
    return rows


def serve(conf, reqs, rounds, verbose, log):
    engine, drafts, env = (conf.split(":", 2) + [""])[:3]
    srv = subprocess.Popen(command(engine, int(drafts), verbose), stdout=open(log, "w"), stderr=subprocess.STDOUT,
                           env={**ENV, **dict(x.split("=", 1) for x in env.split(",") if x)})
    try:
        for _ in range(300):
            if srv.poll() is not None:
                sys.exit(f"{conf}: the server stopped, see {log}")
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).status == 200:
                    break
            except OSError:
                time.sleep(1)
        for body, n in [(bench.REQS[0][1], 200)] + [(b, 600) for _ in range(rounds) for _, b in reqs]:
            st, data = bench.post(int(PORT), {**body, "temperature": 0, "max_tokens": n})
            if st != 200:
                sys.exit(f"{conf}: HTTP {st} {data[:200]!r}")
    finally:
        srv.send_signal(signal.SIGINT)
        try:
            srv.wait(timeout=60)
        except subprocess.TimeoutExpired:
            srv.kill()
    rows = parse(log.read_text(errors="replace"))
    assert len(rows) == 1 + rounds * len(reqs), (conf, len(rows), str(log))
    return rows[-len(reqs):]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--reqs", default="0,5")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    reqs = bench.REQS if a.reqs == "all" else [bench.REQS[int(i)] for i in a.reqs.split(",")]
    a.out.mkdir(parents=True, exist_ok=True)
    if subprocess.run(["pgrep", "-x", "redlite-qwen4-server|llama-server|redlite-qwen4"], capture_output=True).returncode == 0:
        sys.exit("another model process is running")
    res = []
    for k, conf in enumerate(a.configs):
        rows = serve(conf, reqs, a.rounds, a.verbose, a.out / f"{k:02d}_{re.sub('[^A-Za-z0-9]+', '_', conf)}.log")
        for (name, _), r in zip(reqs, rows):
            r.update(config=conf, request=name, ms_per_pass=round(r["ms"] / r["passes"], 2), per_pass=round(r["tokens"] / r["passes"], 3))
            print(json.dumps(r), flush=True)
        n = {x: sum(r[x] or 0 for r in rows) for x in ("tokens", "passes", "first", "both")}
        kept = f", first draft kept in {100 * n['first'] / n['passes']:.1f} % of the passes, second in {100 * n['both'] / n['first']:.1f} % of those" if n["first"] else ""
        print(f"== {conf}: {statistics.median(r['ms_per_pass'] for r in rows):.2f} ms per pass (median), {n['tokens'] / n['passes']:.3f} tokens per pass{kept}", flush=True)
        res += rows
        (a.out / "result.json").write_text(json.dumps(res, indent=1))
        time.sleep(10)


if __name__ == "__main__":
    main()
```

- [ ] 2. The machine is quiet and in its normal state: `$GPU python3 "$DEV88_OUT/D0/engine_passes.py" "$DEV88_OUT/D0/state" native:0`
  prints 13.3 to 14.3 ms per pass (70 to 75 tok/s). If it is slower, wait and repeat.
- [ ] 3. The switches work. A short run at a log level that prints them:

```bash
$GPU python3 "$DEV88_OUT/D0/engine_passes.py" "$DEV88_OUT/D0/switch" --verbose --rounds 1 --reqs 5 \
  llama:0 llama:0:GGML_METAL_CONCURRENCY_DISABLE=1 llama:0:GGML_METAL_FUSION_DISABLE=1
grep -H "use fusion\|use concurrency" "$DEV88_OUT"/D0/switch/*.log
```

  Expected: both `true` in the first log, `use concurrency    = false` only in the second, `use fusion         = false`
  only in the third. The lines are printed at trace level: without `-lv 4` (`--verbose`) they do not appear.
- [ ] 4. The measurement, 24 server starts (about 20 minutes, an estimate). Save as `$DEV88_OUT/D0/run.sh`, run with
  `$GPU bash "$DEV88_OUT/D0/run.sh" > "$DEV88_OUT/D0/run.txt" 2>&1`:

```bash
C=()
for s in "" ":GGML_METAL_CONCURRENCY_DISABLE=1" ":GGML_METAL_FUSION_DISABLE=1" ":GGML_METAL_CONCURRENCY_DISABLE=1,GGML_METAL_FUSION_DISABLE=1"; do
  for d in 0 1 2; do C+=("llama:$d$s"); done
done
R=(); for ((i = ${#C[@]} - 1; i >= 0; --i)); do R+=("${C[$i]}"); done
exec python3 "$DEV88_OUT/D0/engine_passes.py" "$DEV88_OUT/D0/run" "${C[@]}" "${R[@]}"
```

- [ ] 5. Fill the table from the `==` lines (the mean of a configuration's two values) and write the result page.

| llama.cpp | step | two tokens | three tokens | second token | third token | tokens per pass |
| --- | --- | --- | --- | --- | --- | --- |
| as it is | | | | | | |
| serial encoder | | | | | | |
| no fusion | | | | | | |
| serial encoder, no fusion | | | | | | |

  Under it, two sentences with numbers: "Its concurrent encoder makes the third token X ms cheaper, X / 2.4 of the
  difference to the native runtime's 6.9 ms", and the same for fusion.

**Acceptance.** `run.txt` has 24 lines starting `==`; the first row reproduces dev87 (13.1, 19.9 and 24.4 ms) within 0.5
ms; the two runs of each configuration agree within 0.5 ms.

**Measurement: how to read it.** T = the third token with the serial encoder and fusion on.

| T | Meaning | Consequence |
| --- | --- | --- |
| 6.0 ms or more | the encoder explains most of the gap | D1 and D3 have their basis |
| 5.0 to 6.0 ms | it explains part of it | D1 goes on; D3 is expected to give little |
| under 5.0 ms | it explains nothing; what is left is the overlap inside the one expert dispatch | D1 goes on, since it tests that directly; D3 is cancelled |

**Stop rule.** If the first row does not reproduce dev87 within 0.5 ms after one more try on another occasion, stop: the
machine or the build is not the same, and no attribution can be made. Write the numbers and "not attributed".

**Traps**

- Text and draft counts differ between llama.cpp's settings (fusion changes its arithmetic). That is why the unit is ms
  per pass and never tok/s.
- `-lv 4` is for step 3 only: it prints much more per request.
- A `llama-server` left over from an agent run spoils everything; the script refuses to start when it sees one.

**Result page.** Create `docs/REDLITE_DEV88_VERIFY.md`: title `# dev88: the third token of an MTP pass`, a section
"llama.cpp's third token" with date, machine, model file, command, the table and the two sentences, a "Scope boundary"
section, and at the end "Entries for shared files" with one CHANGELOG line ("dev88: where llama.cpp's cheaper third
draft token comes from, measured with its concurrent encoder and its fusion switched off, `docs/REDLITE_DEV88_VERIFY.md`").
D0 has no branch: hand the page over as `$DEV88_OUT/D0/REDLITE_DEV88_VERIFY.md`; D1 commits it as its first commit, or
the integrator does if D1 never starts.

---
## WP D1: Kill test, the rows' expert dispatches side by side

**Outcome.** A verdict with numbers: overlapping the experts of a pass's rows makes a three-row pass at least 0.4 ms
cheaper with the same bits, or it does not and the code is gone.

**Files**

- Modify `native/redmetal_qwen4.m`: fields after `int verify, verify3;` (955); switches after
  `g->verify3 = g->verify3 && g->verify;` (1673); `q4m_encoder` (2047) and the helpers after it; every dispatch below
  it; `q4m_ffn_pre` (2635, its verify branch 2663); `q4m_route_experts` (2718); the row loop
  (`/* one token, or the two rows of the MTP verify in turn */`, 2957).
- Modify `native/redmetal_topk.m` after `redmetal_topk_pool_encode_device_hc` (2068 to 2103) and `.h` after its
  declaration (173 to 177).
- Modify `native/redlite_native_qwen4.h`: `rl_qwen4_metal_stats`, after `uint32_t kv_f16;` (140).
- Modify `native/redlite_native_qwen4_cli.c`: the last `printf` of `metal_verify` (`"MTP verify, depth %u, vs single`).
- Modify `scripts/build_qwen4_metal.sh`: its second run.
- Test: `native/redlite_native_qwen4_metal_test.c`, new `conc_check` after `spec_check` (873 to 897), called in `suite()`.
- Create `$DEV88_OUT/D1/passes_ab.py` (outside git).

**How a pass is encoded today** (read these places before touching anything)

- `rl_qwen4_metal_verify` (3201) sets `g->vrows = n`, runs `q4m_forward`, sets it back to 0. So `g->vrows` is 2 or 3
  exactly while a pass is encoded; the MTP block's steps and plain steps run with 0.
- Every encoder of the runtime's decode comes from `q4m_encoder` (2047): `[cb computeCommandEncoder]`, serial, with the
  miss flag bound at index 30. `q4m_open` (2054) is its caller for a pass; `q4m_split` (2076) opens another one per stage
  under `RL_QWEN4_PROFILE=2`.
- Below `q4m_encoder` there are 30 raw `dispatchThread...` lines, each followed by its own `g->n_disp` update, plus the
  two calls into TK (2737, 2744). The nine such lines above it belong to self-tests with their own encoders: leave them.
- On a concurrent encoder TK puts a barrier after **every** dispatch (1998, 2013, 2022, 2059, 2100). QM puts none anywhere.
  So changing only the encoder type gives wrong results in QM and no overlap at all in TK.
- The expert stage of a pass in one layer, in order: `sh_down` for all rows in one dispatch (in `q4m_ffn_pre`, 2682), then
  for each row `rl_route`, gate/up, down with the residual write: ten dependent dispatches for three rows.

**What becomes three groups, and why their members are independent.** Offsets are the row's (`r` = 0, 1, 2; H = hidden,
hc = streams, E = experts, F = expert width):

| Group | Dispatch | Reads | Writes |
| --- | --- | --- | --- |
| 1 | `sh_down`, all rows | `shact` | `sh_out` |
| 1 | `rl_route` of row r | `router_logits` at `r*E*4`, the residency table | row r's plan buffers (`plan_*` for 0, `vplan_*[r-1]`) |
| 2 | gate/up of row r | row r's slot table, the expert slabs, `mixed` at `r*H*4` | `_actBuffer` at `r*top_k*F*4` |
| 3 | down + write of row r | row r's slot table and weights, the slabs, `_actBuffer` at `r*top_k*F*4`, `sh_out` at `r*H*4`, `scalar` at `r*4`, `inject` at `r*hc*4` | `res` at `r*hc*H*4` (read and written) |

No member writes what another member of its group reads or writes. The one shared write is the miss flag at index 30,
which `rl_route` sets only when an expert is not resident; that fails the whole pass anyway (3101). A barrier after each
group orders the groups, and the barrier after group 3 orders the next layer, which reads `res`.

**Interfaces**

Produces, in QM (all `static`; D2 and D3 use them under these names):

```objc
/* fields of Q4Metal */
int vconc;            /* RL_QWEN4_VERIFY_CONC */
uint32_t vgroups;     /* RL_QWEN4_VERIFY_GROUPS: the groups that may overlap */
int enc_conc;         /* the open encoder is concurrent (a verify pass with vconc) */
uint32_t grp_open;    /* the groups open now; 0: a barrier follows every dispatch */

enum { Q4G_EXPERTS = 1 };   /* D3 adds Q4G_ATTN = 2, Q4G_Q5K = 4, Q4G_QKV = 8, Q4G_DN = 16 */

static id<MTLComputeCommandEncoder> q4m_encoder(Q4Metal *g, id<MTLCommandBuffer> cb) {
    g->enc_conc = g->vconc && g->vrows;
    g->grp_open = 0;
    id<MTLComputeCommandEncoder> enc = g->enc_conc ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [cb computeCommandEncoder];
    [enc setBuffer:g->flag offset:0 atIndex:30];
    return enc;
}
static void q4m_group_open(Q4Metal *g, uint32_t group) { if (g->enc_conc && (g->vgroups & group)) g->grp_open |= group; }
static void q4m_group_close(Q4Metal *g, uint32_t group) {
    if (!(g->grp_open & group)) return;      /* never opened, or q4m_split started a new encoder meanwhile */
    g->grp_open &= ~group;
    if (!g->grp_open) [g->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}
static void q4m_after(Q4Metal *g) {
    g->n_disp++;
    if (g->enc_conc && !g->grp_open) [g->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}
static void q4m_dispatch_groups(Q4Metal *g, MTLSize groups, MTLSize tg);     /* on g->enc, counted in threadgroups; then q4m_after */
static void q4m_dispatch_threads(Q4Metal *g, MTLSize threads, MTLSize tg);   /* on g->enc, counted in threads; then q4m_after */

/* q4m_route_experts, split in two at `const q4m_layer *t = &g->layers[l];`; the old name goes */
static void q4m_route_row(Q4Metal *g, const rl_qwen4_info *in, uint32_t l, uint32_t row);                                /* rl_route */
static int q4m_experts_row(Q4Metal *g, const rl_qwen4_info *in, uint32_t l, uint32_t row, char *error, size_t cap);      /* 0, 1, 2 as before */
/* every row's experts in one go: 2 done, 0 error, -1 not applicable and nothing encoded (use q4m_experts_row) */
static int q4m_experts_rows(Q4Metal *g, const rl_qwen4_info *in, uint32_t l, uint32_t n, char *error, size_t cap);
```

Produces, in TK (public, declared in `redmetal_topk.h`):

```c
/* dev88: redmetal_topk_pool_encode_device_hc for the n_rows (2 or 3) tokens of a verify pass on a concurrent encoder: every
 * row's gate/up, a barrier, every row's down + residual write, a barrier. The same pipelines and arguments as n_rows calls of
 * it with row r's offsets (r * hidden_size floats into input and shared, r * hc * hidden_size into res, r * hc into inject, r
 * into scalar); row r's plan is slot_table_buffers[r] / weight_buffers[r]. 1 done, 0 error, -1 nothing encoded: a serial
 * encoder, another n_rows, too many experts for the activation buffer, or a shape encode_device_hc refuses. */
int redmetal_topk_pool_encode_device_hc_rows(
        redmetal_topk_pool_t handle, void *mtl_compute_encoder, uint32_t n_rows,
        void *const *slot_table_buffers, uint64_t slot_table_offset, void *const *weight_buffers, uint64_t weight_offset,
        uint32_t top_k, uint32_t ggml_type, uint32_t hidden_size, uint32_t ffn_size, uint64_t gate_bytes, uint64_t up_bytes,
        void *mtl_input_buffer, void *res_buffer, void *inject_buffer, void *shared_buffer, void *scalar_buffer, uint32_t hc);
```

Produces, in `rl_qwen4_metal_stats`, as its last field: `uint64_t verify_conc;` with the comment
`/* dev88: layers of verify passes whose rows' experts were encoded side by side (RL_QWEN4_VERIFY_CONC) */`.

**Decisions**

- Switches, next to the anchor at 1673:
  `const char *vc = getenv("RL_QWEN4_VERIFY_CONC"); g->vconc = vc && atoi(vc) != 0;` and
  `const char *vg = getenv("RL_QWEN4_VERIFY_GROUPS"); g->vgroups = vg ? (uint32_t)strtoul(vg, NULL, 0) : Q4G_EXPERTS;`
- With the switch at 0 the order of the dispatches is the one of today (row 0's route and experts, then row 1's): that is
  the baseline of the measurement. Only under `g->enc_conc` do all routes come first.
- Group 1 is opened in `q4m_ffn_pre`'s verify branch between the `q4_sh_gu2` dispatch and
  `q4m_mm(g, &t->sh_down, ...)` (2682), and closed in the row loop after the last `q4m_route_row`. Groups 2 and 3 live
  in the TK function. The TK function is called only when `g->vgroups & Q4G_EXPERTS`; it counts as `g->n_disp += 2u * n`
  and as one in `stats.verify_conc`.
- `RL_QWEN4_VERIFY_CONC=1 RL_QWEN4_VERIFY_GROUPS=0` is the control: a concurrent encoder with a barrier after every
  dispatch. It separates what the encoder type costs from what the overlap gains.
- The TK function has two loops of its own. It must not call `encode_device_into_impl`, which puts a barrier after gate/up
  (1998). It calls `ensureScratchHidden:ffn:` and `redmetal_topk_pool_use_all_slabs` once, before the first dispatch.
- The activation buffer needs no change: it holds `REDMETAL_TOPK_MAX` (512) experts and three rows need 24 (1056).

**Steps**

- [ ] 1. Refactor, no behaviour change. Add the four fields, the enum and the helpers (with `g->vconc` never set). Replace
  all 30 raw dispatches after `q4m_encoder` by the two wrappers and delete the `g->n_disp` updates that belonged to them.
  Keep `g->n_disp += 2u` after the two TK calls (2742, 2749) and in `q4m_gemm` (2261): only "more than zero" matters
  to its one reader, `q4m_split`.
  Check: `awk '/^static id<MTLComputeCommandEncoder> q4m_encoder/ {on = 1} on && /dispatchThread/ {n++} END {print n}'
  native/redmetal_qwen4.m` prints `2` (30 before). Then `$GPU bash scripts/build_qwen4_metal.sh` ends with `Built ...`.
  Commit `dev88: one place for every dispatch of the Qwen4 encoders`.
- [ ] 2. Add the field `verify_conc` and this test, and call it in `suite()` by adding
  `|| conc_check(path, &verify_fused, 12u, 1) || conc_check(path, &with_verify, 12u, 0)` to `rc3` (1143).

```c
/*
 * dev88: verify passes on a concurrent encoder (RL_QWEN4_VERIFY_CONC=1) against serial ones (0), bit for bit. After a prefill
 * of `start` tokens: passes of three and two rows in turn, every third with its last row wrong and taken back, then one
 * plain step, which reads the K/V the passes wrote. CONC_ROUNDS times, because a missing barrier shows only sometimes.
 * fused: the experts fit the fused kernel, so every layer of every pass must have gone side by side; else none.
 */
enum { CONC_PASSES = 13, CONC_ROWS = 33, CONC_KEPT = 29, CONC_ROUNDS = 10, CONC_MAX_START = 250 };
typedef struct { float log[CONC_ROWS + 1][VOCAB], res[CONC_ROWS + 1][W]; uint64_t hash[CONC_PASSES + 1]; rl_qwen4_metal_stats st; } conc_run;

static int conc_once(const char *path, uint32_t start, const char *conc, const char *groups, conc_run *o, const conc_run *ref) {
    char err[512] = "";
    rl_qwen4 *m = NULL;
    uint32_t toks[CONC_MAX_START + CONC_KEPT + 1];
    int rc = 1;
    for (uint32_t i = 0; i < start + CONC_KEPT + 1u; ++i) toks[i] = test_token(i);
    setenv("RL_QWEN4_VERIFY_CONC", conc, 1);
    setenv("RL_QWEN4_VERIFY_GROUPS", groups, 1);
    CHECK(rl_qwen4_open(path, NULL, start + 48u, 4, &m, err, sizeof(err)), "open: %s", err);
    if (!rl_qwen4_metal_open(m, 64u, err, sizeof(err))) { fprintf(stderr, "qwen4 metal test failed: Metal open: %s\n", err); rl_qwen4_close(m); return 1; }
#define NFAIL(...) do { fprintf(stderr, "qwen4 metal test failed: concurrent verify (CONC=%s GROUPS=%s, from %u): ", conc, groups, start); \
        fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); goto out; } while (0)
#define SAME(row, n, h) (!ref || (memcmp(o->log[row], ref->log[row], (n) * sizeof(o->log[0])) == 0 && \
        memcmp(o->res[row], ref->res[row], (n) * sizeof(o->res[0])) == 0 && o->hash[h] == ref->hash[h]))
    for (uint32_t round = 0; round < (ref ? CONC_ROUNDS : 1u); ++round) {
        rl_qwen4_metal_reset(m);
        if (!rl_qwen4_metal_prefill(m, toks, start, NULL, NULL, err, sizeof(err))) NFAIL("prefill: %s", err);
        for (uint32_t p = 0, i = start, row = 0; p < CONC_PASSES; ++p) {
            const uint32_t n = p % 2u ? 2u : 3u, bad = p % 3u == 2u;
            uint32_t v[3];
            for (uint32_t r = 0; r < n; ++r) v[r] = bad && r + 1u == n ? (toks[i + r] + 1u) % VOCAB : toks[i + r];
            if (rl_qwen4_metal_verify(m, v, n, o->log[row], o->res[row], err, sizeof(err)) != 1) NFAIL("pass %u: %s", p, err);
            if (bad && !rl_qwen4_metal_take_back(m, 1u, err, sizeof(err))) NFAIL("take-back %u: %s", p, err);
            o->hash[p] = rl_qwen4_metal_state_hash(m);
            if (!SAME(row, n, p)) NFAIL("round %u: the pass of %u rows at position %u differs from the serial one", round, n, i);
            i += n - bad; row += n;
        }
        rl_qwen4_trace t;
        memset(&t, 0, sizeof(t)); t.residual = o->res[CONC_ROWS];
        if (!rl_qwen4_metal_step(m, toks[start + CONC_KEPT], o->log[CONC_ROWS], &t, err, sizeof(err))) NFAIL("step: %s", err);
        o->hash[CONC_PASSES] = rl_qwen4_metal_state_hash(m);
        if (!SAME(CONC_ROWS, 1u, CONC_PASSES)) NFAIL("round %u: the step after the passes differs", round);
    }
#undef SAME
#undef NFAIL
    rl_qwen4_metal_get_stats(m, &o->st);
    rc = 0;
out:
    rl_qwen4_metal_close(m);
    rl_qwen4_close(m);
    return rc;
}

static int conc_check(const char *path, const rl_qwen4_fixture *fx, uint32_t start, int fused) {
    static conc_run ref, ctl, got;
    const char *was = getenv("RL_QWEN4_VERIFY_CONC");
    char keep[8] = "";
    if (was) snprintf(keep, sizeof(keep), "%s", was);
    CHECK(rl_qwen4_fixture_write(path, "qwen4exp", fx, 0u), "cannot write %s", path);
    const int bad = conc_once(path, start, "0", "1", &ref, NULL) || conc_once(path, start, "1", "0", &ctl, &ref) ||
                    conc_once(path, start, "1", "1", &got, &ref);
    unsetenv("RL_QWEN4_VERIFY_GROUPS");
    if (was) setenv("RL_QWEN4_VERIFY_CONC", keep, 1); else unsetenv("RL_QWEN4_VERIFY_CONC");
    if (bad) return 1;
    const uint64_t want = fused ? (uint64_t)CONC_ROUNDS * CONC_PASSES * LAYERS : 0u;
    CHECK(ref.st.verify_conc == 0u && ctl.st.verify_conc == 0u && got.st.verify_conc == want,
          "expert rows side by side on %llu layers (serial %llu, control %llu), expected %llu", (unsigned long long)got.st.verify_conc,
          (unsigned long long)ref.st.verify_conc, (unsigned long long)ctl.st.verify_conc, (unsigned long long)want);
    printf("redlite-qwen4 Metal concurrent verify test (from position %u, experts of width %u): OK (%d rounds of %d passes and a step,\n"
           "  bit-identical to the serial encoder; expert rows side by side on %llu layers)\n", start, fx->ffn, CONC_ROUNDS, CONC_PASSES, (unsigned long long)want);
    return 0;
}
```

- [ ] 3. Run `$GPU bash scripts/build_qwen4_metal.sh`. It must fail with
  `expert rows side by side on 0 layers (serial 0, control 0), expected 2080`.
- [ ] 4. Read the two switches (Decisions). Split `q4m_route_experts` and write the row loop:

```objc
int routed = -1;
if (g->enc_conc) {
    for (uint32_t r = 0; r < n; ++r) q4m_route_row(g, in, l, r);
    q4m_group_close(g, Q4G_EXPERTS);
    routed = q4m_experts_rows(g, in, l, n, error, cap);
    if (routed < 0) for (uint32_t r = 0; routed != 0 && r < n; ++r) routed = q4m_experts_row(g, in, l, r, error, cap);
} else for (uint32_t r = 0; routed != 0 && r < n; ++r) {
    q4m_route_row(g, in, l, r);
    routed = q4m_experts_row(g, in, l, r, error, cap);
}
if (!routed) goto out;
```

  With `q4m_experts_rows` returning -1 for now, the test must fail with the same line as in step 3: the control run
  (`GROUPS=0`) is then already bit-identical to the serial encoder.
- [ ] 5. Write `redmetal_topk_pool_encode_device_hc_rows` and call it from `q4m_experts_rows`. Bindings: gate/up exactly as
  `encode_device_into_impl` binds it (1983 to 1997) with pipeline `spec ? spec[0] : p->_gateupGPipeline`, down exactly as
  `redmetal_topk_pool_encode_device_hc` (2081 to 2098) with `spec ? spec[1] : p->_downHcPipeline`; the refusals are
  that function's own, plus those in the comment above. Offsets that depend on the row are the ones of the table; buffer
  5 is `_actBuffer` at `r * top_k * ffn_size * 4`. The test passes. Commit
  `dev88: experts of a verify pass's rows side by side (RL_QWEN4_VERIFY_CONC, off)`.
- [ ] 6. Prove that the test sees a missing barrier: delete the barrier between the two loops of the TK function, run
  `$GPU bash scripts/build_qwen4_metal.sh`, expect `the pass of ... rows at position ... differs from the serial one`,
  put it back. The same with the `q4m_group_close` after the routes. If a mutation passes, raise `CONC_ROUNDS` to 100
  and try again; if it still passes, write in the report that the test does not see that barrier.
- [ ] 7. In `scripts/build_qwen4_metal.sh` add `RL_QWEN4_VERIFY_CONC=1` to the variables of the second run, so that every
  existing check (`verify_check` at depth 1 and 2, `r4_check`, `mark_check`, ...) also runs on the concurrent pass. In
  `metal_verify` read the stats after the passes and print, as the end of its last line,
  `; expert rows side by side on %llu layers`. Both suite runs pass. Commit
  `dev88: the Qwen4 Metal suite also runs with concurrent verify passes`.
- [ ] 8. Real model, bit for bit, three places (build with `$GPU bash scripts/build_qwen4.sh` first):

```bash
IDS=tests/fixtures/qwen4_long_ids.txt; O="$DEV88_OUT/D1"
V() { $GPU env RL_QWEN4_VERIFY_CONC=1 .deps/redmetal/redlite-qwen4 metal-parity "$MODEL" --ple "$PLE" --verify --mtp-depth "$1" --cache-mib 18432 --tokens "$2" "${@:3}"; }
V 2 @tests/fixtures/qwen4_parity_chat_ids.txt                          | tee "$O/verify_short.txt"
V 1 @tests/fixtures/qwen4_parity_chat_ids.txt                          | tee "$O/verify_short_d1.txt"
cut -d, -f1-420 $IDS > "$O/ids420.txt"; V 2 @"$O/ids420.txt" --state-from 230  | tee "$O/verify_256.txt"
V 2 @$IDS --state-from 2345                                            | tee "$O/verify_2048.txt"
```

  Each prints `MTP verify, depth ...: OK:` and `0 not bit-identical`, and a count of layers that is 40 times its
  number of passes. A count of 0 means the real file took the fallback and the measurement would measure nothing.
- [ ] 9. Measure (below), then write the verdict in the result page and commit it.
- [ ] 10. Only if D1 passes: `$GPU scripts/dev/local_ci.sh` prints `LOCAL CI: PASS` (it also builds every native tool), then,
  because TK was touched, the Qwen3-Next regression ends with `fail=0` in its line `regression summary:`:

```bash
$GPU env REDLITE_LLAMA_DIR="$REDLITE_MAIN/.deps/llama.cpp" scripts/regress_m4.sh \
  "$REDLITE_MAIN/models/Qwen_Qwen3-Next-80B-A3B-Instruct-IQ2_XXS.gguf" --quick
```

**Acceptance.** Steps 5 to 8 as written, and a verdict by the rule below.

**Measurement.** Save as `$DEV88_OUT/D1/passes_ab.py` (its parser was checked against a dev87 profile log) and run it
from the worktree's root:

```python
#!/usr/bin/env python3
"""passes_ab.py OUT_DIR [--chars N] [--reps 5] LABEL=VAR=VALUE[,VAR=VALUE] ...   (dev88 D1 to D3; run through $GPU)
RL_QWEN4_PROFILE=1 of a greedy run in which every pass has three rows, the variants alternated (A B C, C B A, ...). The
first variant is the baseline. --chars N: the first N characters of a repository document go before the request."""
import argparse, os, re, statistics, subprocess, sys  # noqa: E401
from pathlib import Path

CODE = ("Write a complete Python module that implements an interval tree with insert, delete and overlap query, with "
        "docstrings and a unittest class. Output only the code.")
ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("variants", nargs="+")
ap.add_argument("--chars", type=int, default=0)
ap.add_argument("--reps", type=int, default=5)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
prompt = Path("docs/REDLITE_DEV20_BATCHED_PREFILL.md").read_text()[:a.chars] + "\n\n" * bool(a.chars) + CODE


def run(name, env, mtp=("--mtp", "--mtp-depth", "2", "--mtp-pmin", "0")):
    err = a.out / f"{name}.err"
    cmd = [".deps/redmetal/redlite-qwen4", "generate", os.environ["MODEL"], "--ple", os.environ["PLE"], "--prompt", prompt, "--chat",
           "--metal", "--cache-mib", "18432", "--max-tokens", "300", "--batch", "512", *mtp]
    with open(err, "w") as f:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=f, check=True, env={**os.environ, "RL_QWEN4_PROFILE": "1", **env})
    return parse(err.read_text())


def parse(t):
    def num(rx):
        m = re.search(rx, t)
        return float(m[1]) if m else 0.0
    return {"wall": num(r"wall ([\d.]+) ms"), "gpu": num(r"GPU busy ([\d.]+) ms"), "tps": num(r"steps in [\d.]+ s \(([\d.]+) tokens/s\)"),
            "passes": num(r"MTP speculation, depth 2: (\d+) passes"), "three": num(r"passes \((\d+) of three tokens\)"),
            "ids": re.search(r"^generated ids: .*$", t, re.M)[0]}


def main():
    var = [(v.split("=", 1)[0], dict(x.split("=", 1) for x in v.split("=", 1)[1].split(","))) for v in a.variants]
    run("warm", {}, ())   # discarded
    plain = run("plain", {}, ())
    print(f"plain decode {plain['tps']:.1f} tok/s")
    if plain["tps"] < 70:
        sys.exit("the machine is not in its normal state (master, section 4): wait and start again")
    res = {n: [] for n, _ in var}
    for i in range(a.reps):
        for n, env in var if i % 2 == 0 else var[::-1]:
            r = run(f"{i}_{n}", env)
            assert r["three"] and r["passes"] - r["three"] <= 1 and r["ids"] == plain["ids"], (i, n, "other ids, or passes of two rows")
            res[n].append(r)
    base = statistics.median(r["wall"] for r in res[var[0][0]]), statistics.median(r["gpu"] for r in res[var[0][0]])
    for n, _ in var:
        w, g = [r["wall"] for r in res[n]], [r["gpu"] for r in res[n]]
        print(f"{n}: wall {' / '.join(f'{x:.3f}' for x in w)}, median {statistics.median(w):.3f} ({statistics.median(w) - base[0]:+.3f}), spread {max(w) - min(w):.3f}; "
              f"GPU busy median {statistics.median(g):.3f} ({statistics.median(g) - base[1]:+.3f})")


if __name__ == "__main__":
    main()
```

```bash
$GPU python3 "$DEV88_OUT/D1/passes_ab.py" "$DEV88_OUT/D1/ab" \
  A=RL_QWEN4_VERIFY_CONC=0 B=RL_QWEN4_VERIFY_CONC=1,RL_QWEN4_VERIFY_GROUPS=1 C=RL_QWEN4_VERIFY_CONC=1,RL_QWEN4_VERIFY_GROUPS=0
```

Five runs of each, alternated, 300 tokens; the baseline A must read 24.6 ms within 0.5. The script fails if any run writes
other ids.

| Result | Verdict |
| --- | --- |
| B's median wall is at least 0.40 ms under A's, its GPU busy at least 0.20 ms under, step 8 clean | D1 passes: go to D2 |
| anything else | D1 is killed |

C is not part of the verdict; it goes in the write-up. C slower than A means the encoder type itself costs, and B - C is
what the overlap gains. Estimate, not a promise: ten dependent dispatches per layer become three, 280 fewer in 40 layers,
and a dependent dispatch costs about 1.7 µs (`docs/WHAT_DID_NOT_WORK.md`, line 79), so about 0.5 ms, plus whatever the
memory system gives to overlapping reads and minus what C shows.

**Stop rule.** A bit difference in step 8 that is not found in two honest attempts: killed. Killed for whatever reason:
`git revert --no-edit` the package's three code commits, newest first (the wrappers of step 1 too: nothing else needs
them), run `$GPU bash scripts/build_qwen4_metal.sh` once more, keep only the result page. D2 and D3 do not start.

**Traps**

- Do not judge by `RL_QWEN4_PROFILE=2`: it ends the command buffer at every stage, so group 1 is cut in two and the
  stages cannot overlap. Use it once, to see that it still works: `RL_QWEN4_PROFILE=2 RL_QWEN4_VERIFY_CONC=1` on the
  script's command must write the same ids.
- Without `--batch` the prompt's single steps enter the averages and the "pass" looks about 2 ms cheaper than it is
  (`docs/WHAT_DID_NOT_WORK.md`, line 716).
- An `enc` variable taken before a call that may split (profile 2) is stale after it. The wrappers use `g->enc`; bind on
  `g->enc` too, or take `enc` again as the existing code does.
- A slot table, weights or an offset bound for another row still gives plausible text: only the bit check catches it.
- dev86 put both rows' gate/up in one dispatch and got +2.1 % within the spread (`docs/WHAT_DID_NOT_WORK.md`, line 53). A small gain
  here is the likely outcome, so the rule is on the profile and not on tok/s.

**Result page.** Section "Experts side by side": what was encoded how (the table of groups), the A, B, C numbers with all
fifteen runs, date and command, the outcome of the mutation step, the verdict. If killed, "Entries for shared files" gets a
row for the table of `docs/WHAT_DID_NOT_WORK.md`: `| dev88 | Qwen4 MTP verify pass: the rows' expert dispatches side by side
on a concurrent encoder ({routes, shared down}, {gate/up}, {down + write}; switch RL_QWEN4_VERIFY_CONC) | <conditions,
A, B and C medians> | <what C says about the encoder's own cost> |`.

---
## WP D2: Verify pass on a concurrent encoder

**Outcome.** Generation with two drafts is more than 2 % faster in the native server with the same answers, or the switch
and its code are gone.

**Files**

- Modify `native/redmetal_qwen4.m`: the line that reads `RL_QWEN4_VERIFY_CONC` (D1).
- Modify `scripts/build_qwen4_metal.sh`: its second run.
- Modify `scripts/dev/qwen4_mtp_depth_bench.py`: `run_server` (90) and `main` (137).
- Create `tests/test_qwen4_depth_bench.py`.

**Interfaces.** Consumes D1's switch, `conc_check`, `passes_ab.py` and `stats.verify_conc`; C1 and C2 merged in `main`.
Produces `variants(ab)` and `--ab VAR` of the bench (D3 uses it), and `RL_QWEN4_VERIFY_CONC` on by default.

**Decisions**

- `g->vconc = !vc || atoi(vc) != 0;`. `RL_QWEN4_VERIFY_CONC=0` restores the serial pass.
- The suite's second run then sets `RL_QWEN4_VERIFY_CONC=0`, so the serial pass stays tested.
- The bench can today compare only depth 1 with depth 2, without the launcher's gate. `--ab VAR` compares `VAR=0` with
  `VAR=1` on servers started as the launcher starts them. In the module, above `run_server`:

```python
def variants(ab):
    """The two configurations that alternate: (label, server arguments after --mtp, environment)."""
    if ab:   # one switch, at the setting of `redlite serve --qwen4 --native` (redlite/runner.py)
        return [(f"{ab}={v}", ["--mtp-depth", "2", "--mtp-pmin1", "0.7"], {ab: v}) for v in "01"]
    return [("Depth 1", [], {}), ("Depth 2", ["--mtp-depth", "2"], {})]
```

  `run_server(args, reqs, variant, out)` takes one of them: its arguments replace the `--mtp-depth` part of `cmd`, its
  environment goes to `Popen(env={**os.environ, **variant[2]})`. The first variant runs the discarded warm-up; the order
  stays 1 2, 2 1, 1 2. The labels replace "Depth 1" and "Depth 2" in the table head, the progress lines and the last line.
  Log files are `r{round}_v{1,2}.log`. `result.json` keeps `depth1` and `depth2` without `--ab`; with it these two keys
  are `off` and `on`, and `"ab": VAR` is added.
- The number that decides is the bench's last line, the geometric mean over the eight requests of the ratio of medians.

**Steps**

- [ ] 1. Merge `main` (with C1 and C2) into the branch. Repeat D1's `awk` check: it must still print `2`; a dispatch or
  an encoder that track C added below `q4m_encoder` goes through the wrappers too. Then
  `$GPU bash scripts/build_qwen4_metal.sh` passes.
- [ ] 2. Write `tests/test_qwen4_depth_bench.py`, loading the bench as `tests/test_polyglot_eval.py` loads its script; run
  it and see it fail (`has no attribute 'variants'`):

```python
class DepthBenchTests(unittest.TestCase):
    def test_ab_switches_one_variable_at_the_launchers_setting(self):
        off, on = bench.variants("RL_QWEN4_VERIFY_CONC")
        self.assertEqual((off[0], off[2]), ("RL_QWEN4_VERIFY_CONC=0", {"RL_QWEN4_VERIFY_CONC": "0"}))
        self.assertEqual((on[0], on[2]), ("RL_QWEN4_VERIFY_CONC=1", {"RL_QWEN4_VERIFY_CONC": "1"}))
        with mock.patch.object(runner, "native_qwen4_server", return_value=Path("server")):
            cmd = runner.qwen4_native_server_cmd("model", "127.0.0.1", 8080, 32768)
        for v in (off, on):
            self.assertEqual(v[1], cmd[cmd.index("--mtp") + 1:])

    def test_without_ab_depth_1_and_2_are_compared(self):
        self.assertEqual(bench.variants(None), [("Depth 1", [], {}), ("Depth 2", ["--mtp-depth", "2"], {})])
```

- [ ] 3. Implement `variants`, `run_server` and `--ab` (default `None`, help: `compare VAR=0 with VAR=1 at the launcher's
  setting instead of the two depths`). The tests pass; `python3 scripts/dev/qwen4_mtp_depth_bench.py --help` shows it. Commit
  `dev88: the MTP bench compares one switch at the launcher's setting (--ab)`.
- [ ] 4. Flip the default and the suite's second run. `$GPU bash scripts/build_qwen4_metal.sh` passes. Commit
  `dev88: verify passes on a concurrent encoder by default`.
- [ ] 5. Build the tools (`$GPU bash scripts/build_qwen4.sh`, `bash scripts/build_qwen4_server.sh`) and repeat D1's step 8 without
  the variable.
- [ ] 6. Measure (below). If the rule says no, go to the stop rule and skip step 7.
- [ ] 7. The full checks of "Acceptance".

**Acceptance**

```bash
REDLITE_QWEN4_PLE="$PLE" REDLITE_QWEN4_CACHE_MIB=17408 $GPU scripts/dev/qwen4_metal_check.sh "$MODEL" --long   # over an hour, exit 0
$GPU python3 scripts/dev/qwen4_server_check.py "$MODEL" --ple "$PLE" --mtp --mtp-depth 2                      # QWEN4 SERVER CHECK: YES
$GPU scripts/dev/local_ci.sh                                                                                  # LOCAL CI: PASS
$GPU env REDLITE_LLAMA_DIR="$REDLITE_MAIN/.deps/llama.cpp" scripts/regress_m4.sh \
  "$REDLITE_MAIN/models/Qwen_Qwen3-Next-80B-A3B-Instruct-IQ2_XXS.gguf" --quick                                 # fail=0
```

The first must show `OK` on `qwen4.metal_verify`, `qwen4.metal_verify_d2` and `qwen4.metal_verify_d2_2545` with `0 not
bit-identical`, and on `qwen4.metal_mtp_greedy` and `qwen4.metal_mtp2_greedy`.

**Measurement**

```bash
$GPU python3 "$DEV88_OUT/D1/passes_ab.py" "$DEV88_OUT/D2/ab" A=RL_QWEN4_VERIFY_CONC=0 B=RL_QWEN4_VERIFY_CONC=1
$GPU python3 scripts/dev/qwen4_mtp_depth_bench.py "$MODEL" --ple "$PLE" --out "$DEV88_OUT/D2/bench" --ab RL_QWEN4_VERIFY_CONC
```

The first also checks the state of the machine (plain decode at 70 tok/s or more). The second runs three alternated
rounds after a discarded server.

| Result | Verdict |
| --- | --- |
| geometric mean above +2.0 %, no answer differs, no request slower than -1 %, B at least 0.40 ms under A in the profile | kept |
| no answer differs, geometric mean between 0 and +2.0 % | not kept |
| anything else | not kept |

Know before you run it that the bar is high: 0.40 ms is 1.5 % of a 27.4 ms pass, and passes of two rows and gated single
steps gain less or nothing. A D1 that only just passed will probably end in the second line. The bar does not move.

**Stop rule.** Not kept: put the default back to 0 (`git revert` of step 4), leave the branch unmerged and report. The
integrator decides whether D3's groups are measured on the switch before the code is removed. If they are not, revert D1's
code commits, keep the bench commit and the result page. A bit difference or a wrong answer at any point: not kept, and the
report says which check found it.

**Traps**

- Track C replaces K/V buffers while a conversation grows. A pass must not start on a buffer that a pending MTP step
  still writes; C2 drains before it copies. If a verify check fails only after a growth, look there first.
- A server started without `--mtp-pmin1 0.7` measures another mix of passes than users get.
- After hours of GPU load the same binary reads 5 % less ([REDLITE_DEV87_VERIFY.md](REDLITE_DEV87_VERIFY.md), "Server
  numbers"). Alternation is what protects the comparison: never compare with a number of another session.

**Result page.** Section "On by default" (or "Not kept"): the bench's table, the profile medians, the checks run. "Entries
for shared files": CHANGELOG "Qwen4 MTP: a pass of two or three tokens runs its rows' experts side by side
(`RL_QWEN4_VERIFY_CONC=0` restores the old pass); bit-identical; <+X %> on eight requests on the M4 Max 48 GiB"; CLAUDE.md
`RL_QWEN4_VERIFY_CONC=0 ...   # dev88 A/B: MTP verify passes on a serial encoder (default: concurrent, the rows' experts side
by side; docs/REDLITE_DEV88_VERIFY.md)` and, for the bench, `--ab VAR`; a new record
`benchmarks/m4max-dev88-qwen4-verify-conc.json` made from `result.json`; if not kept, D1's row for
`docs/WHAT_DID_NOT_WORK.md` with the bench's numbers added.

---

## WP D3: Attention rows and the Q5_K split in the same encoder

**Outcome.** Up to four more groups of independent dispatches overlap in a pass, each kept only for its own measured gain.

**Files**

- Modify `native/redmetal_qwen4.m`: `q4m_attn_cells` (2427, called at 2521 and 2579), the verify branch of `q4m_attention`
  (`/* the MTP verify: each row as its own decode step attends`, 2516), its three products (2476 to 2478),
  `case 13: if (k)` of `q4m_rowsv` (2195), the two products of `q4m_deltanet` (2329, 2330).
- Modify `native/redlite_native_qwen4.h`: one more counter after `verify_conc`.
- Test: `conc_check` in `native/redlite_native_qwen4_metal_test.c`.

**Interfaces.** Consumes D1's helpers (`q4m_group_open`, `q4m_group_close`, `enc_conc`, `vgroups`) and `passes_ab.py`, D2's
default. Produces the group bits `Q4G_ATTN = 2, Q4G_Q5K = 4, Q4G_QKV = 8, Q4G_DN = 16` and
`uint64_t verify_conc_attn;` (`/* dev88: attention layers of verify passes whose rows attended side by side */`).

**Decisions**

- One group at a time, in this order, each on the branch only while it is measured: attention, the Q5_K pair, {q, k, v},
  {qkvz, ba}. A group that is dropped is removed before the next one is tried.
- **Attention.** Two groups: {the split, or the whole short-context kernel up to 256 positions, of every row}, then {the
  merge of every row that was split}. The rows read K/V that `q4m_attn_prep` finished before, and write their own rows of
  `gated`. What they share today is the partial results: every row's split writes `attn_ml` and `attn_acc` at offset 0
  (2529, 2534 and 2438, 2443). Side by side, row r writes at block `r * nb`:
  - `const uint32_t nb = (MIN(p0 + ntok, g->max_cells) + 127u) / 128u;` (128 is the smallest block `rl_attn_auto_blk` gives,
    `redmetal_engine_private.h:126`; a row attends at most `max_cells` positions);
  - byte offsets `r * nb * nq * 2 * 4` into `attn_ml` and `r * nb * nq * D * 4` into `attn_acc`, in the split and in the merge;
  - only when it fits, `(NSUInteger)ntok * nb * nq * 8u <= g->attn_ml.length`, and `g->attn_gather` is on (the older
    kernels need three dependent dispatches per row). Otherwise the rows go one after the other at offset 0, as today.
    The buffers are not enlarged. Track C may make them smaller: the test above is why that stays safe.
- **Q5_K.** `{the pair kernel on rows 0 and 1, the one-vector kernel on row 2}` in `case 13`, 39 matrices per pass.
- **{q, k, v}** and **{qkvz, ba}**: the matrix products that read `mixed` and write different buffers. On the one-token
  step these two gained nothing (`docs/WHAT_DID_NOT_WORK.md`, line 46).
- Groups may nest: a Q5_K `q` inside {q, k, v} opens its own bit, and the barrier comes when the last open bit closes.
- The default of `RL_QWEN4_VERIFY_GROUPS` is the mask of the groups kept so far. At the end of the package the variable is
  deleted, `vgroups` becomes a constant with the kept bits, `conc_check` loses its control run, and `RL_QWEN4_VERIFY_CONC` stays.

**Steps**

- [ ] 1. D0 said that D3 has a basis (its table "how to read it"), or the integrator asked for it. If not, stop here.
- [ ] 2. Test first. Two fixtures in `suite()` before `rc3`, and two more calls. Add a parameter
  `const char *groups` to `conc_check` for its last run (`"1"` in the two calls of D1, `"3"` here), and let it require
  `got.st.verify_conc_attn > 0` when that mask has bit 2 and `start == 250u`, and `== 0` in the other two runs.

```c
rl_qwen4_fixture conc_dense = verify_fused;   /* dev88: positions 250 to 279, heads of 256 values as the real files: */
conc_dense.head_dim = 256u; conc_dense.idx_top_k = 512u;   /* every position attended, the split from position 256 on */
rl_qwen4_fixture conc_kept = conc_dense;
conc_kept.idx_top_k = 160u;                   /* past the top-k: 160 kept positions, two blocks of 128 per row */
/* in rc3: */ || conc_check(path, &conc_dense, 250u, 1, "3") || conc_check(path, &conc_kept, 250u, 1, "3")
```

  Add the counter to the header (always 0). `$GPU bash scripts/build_qwen4_metal.sh` fails on the counter only: the bit
  comparisons of the new positions already pass with D1's groups. If they do not, stop: D1 has a bug above 256 positions.
- [ ] 3. Attention. Give `q4m_attn_cells` two more parameters, `uint32_t nb, int phases` (bit 1: split, bit 2: merge; the
  naive kernels run whole when bit 1 is set), and move the body of the verify loop's dense case into
  `static void q4m_attn_dense_row(Q4Metal *g, const rl_qwen4_info *in, const q4m_layer *t, uint32_t seq_len, uint32_t row, uint32_t nb, int phases)`
  (up to 256 positions: the whole kernel when bit 1 is set, nothing on bit 2). The step's call (2579) passes `0u, 3`. The loop:

```objc
const uint32_t nb = (MIN(p0 + ntok, g->max_cells) + 127u) / 128u;
const int side = g->enc_conc && (g->vgroups & Q4G_ATTN) && g->attn_gather && (NSUInteger)ntok * nb * nq * 8u <= g->attn_ml.length;
for (int ph = side ? 1 : 3; ph; ph = side && ph == 1 ? 2 : 0) {   /* side by side: every split, then every merge */
    if (side) q4m_group_open(g, Q4G_ATTN);
    for (uint32_t r = 0; r < ntok; ++r) {
        const uint32_t seq_len = p0 + 1u + r;
        if (seq_len / in->kpool > in->idx_top_k / in->kpool) q4m_attn_cells(g, in, t, ((const uint32_t *)g->ncells.contents)[r], r, side ? nb : 0u, ph);
        else q4m_attn_dense_row(g, in, t, seq_len, r, side ? nb : 0u, ph);
    }
    if (side) q4m_group_close(g, Q4G_ATTN);
}
g->stats.verify_conc_attn += (uint64_t)side;
```

  The suite passes, D1's step 8 passes with `RL_QWEN4_VERIFY_GROUPS=3`. Mutation: bind row 1's partials at offset 0 again
  and see `conc_check` fail from position 250; put it back.
- [ ] 4. Measure the group and decide. Commit if kept (`dev88: verify rows attend side by side`), else `git checkout` the change
  and keep the two new `conc_check` calls with mask `"1"`.
- [ ] 5. The same for `Q4G_Q5K`, then `Q4G_QKV`, then `Q4G_DN`: a `q4m_group_open` before the first dispatch, a
  `q4m_group_close` after the last, the mask in `conc_check` raised by the bit, suite, D1's step 8, measure, decide, commit
  or remove. For `Q4G_QKV` and `Q4G_DN` open the group only when `g->vrows` is set (it is implied by `enc_conc`).
- [ ] 6. Remove `RL_QWEN4_VERIFY_GROUPS` as decided, rerun the suite, D2's "Acceptance" and D2's two measurements once with
  everything kept.

**Acceptance.** D2's list, on the final code.

**Measurement.** For a group with bit G and the mask M kept so far, `RL_QWEN4_VERIFY_CONC` left at its default:

```bash
$GPU python3 "$DEV88_OUT/D1/passes_ab.py" "$DEV88_OUT/D3/G-short" A=RL_QWEN4_VERIFY_GROUPS=M B=RL_QWEN4_VERIFY_GROUPS=M+G
$GPU python3 "$DEV88_OUT/D1/passes_ab.py" "$DEV88_OUT/D3/G-mid"  --chars 2400 A=... B=...    # about 800 tokens of prompt: above 256
$GPU python3 "$DEV88_OUT/D1/passes_ab.py" "$DEV88_OUT/D3/G-long" --chars 7900 A=... B=...    # about 2500: past the indexer's top-k
```

(`M` and `M+G` are numbers: 1 and 3 for attention. The prompt's real length is in the `.err` files.) A group is kept if B's
median wall is at least 0.10 ms under A's and the difference is larger than A's spread, in the short and in the mid
run, and B is not slower than A in the long one. For the attention group the short run (most of it below 256 positions)
only has to be not slower.

**Stop rule.** A group under its bar is removed at once, with its numbers written down. When two groups in a row are
dropped, stop trying: the rest is smaller. If the final run of D2's bench is not above D2's own result, keep D2's
code and drop all of D3.

**Traps**

- Two rows with the same partial buffer give text that looks right and logits that are wrong in the last digits.
- A pass can straddle position 256 (one row on the short kernel, two on the split) and the top-k (one row dense, two over kept
  cells). `conc_dense` and `conc_kept` start at 250 for the first case; `verify_fused` from 12 has the second.
- dev38 removed two more groups because their barriers were not on the critical path: 83.72 against 83.77 tok/s
  (`docs/WHAT_DID_NOT_WORK.md`, line 30). Expect at least two of these four to end the same way.
- The Q5_K pair is probably bound by memory and not by its barrier: 12288 x 2048 takes 0.060 ms for the pair and 0.033 for the
  single ([REDLITE_DEV87_VERIFY.md](REDLITE_DEV87_VERIFY.md), "Kernels on their own"), and 17 MB in 0.033 ms is about 500 GB/s.

**Result page.** Section "Attention, Q5_K, q/k/v, DeltaNet inputs": one row per group with bit, A and B medians at the
three lengths, spread, kept or dropped; then the final bench. "Entries for shared files": the CHANGELOG line of D2
extended by the kept groups, one row for `docs/WHAT_DID_NOT_WORK.md` per dropped group.

---

## WP D4: Second-draft experiment (no runtime change)

**Outcome.** One sentence with numbers that says why llama.cpp keeps more tokens per pass on code than our server does.

**Files.** None in git but the result page. Uses `$DEV88_OUT/D0/engine_passes.py`.

**Interfaces.** Consumes D0's script and the native server built in `$REDLITE_MAIN`. Produces a section of the result page.

**What the records already say.** Two study reports disagreed: one blamed the weights of the second draft (the native block
is the model file's own, Q4_K; llama.cpp drafts with a separate Q8_0 head), the other the native gate (`--mtp-pmin 0.9`
often skips the second draft, llama.cpp has `p_min` 0 and always drafts two). On the two requests that were measured at 600
tokens with the gate off, the second is right:

| tokens per pass | code | rewrite | source |
| --- | --- | --- | --- |
| llama.cpp, two drafts (Q8_0 head) | 2.70 (222 passes) | 2.96 (203) | `benchmarks/m4max-dev87-qwen4-engines.json` |
| native, two drafts, gate 0.9 | 2.53 (237) | 2.94 (204) | the same |
| native, two drafts, `--mtp-pmin 0` | 2.69 | 2.95 | [REDLITE_DEV87_VERIFY.md](REDLITE_DEV87_VERIFY.md), "Server numbers": 86.9 tok/s at 30.9 ms, 95.1 at 31.0 |

The 2.54 and 2.59 quoted elsewhere are ungated runs of 300 and 400 tokens of the same answer; they are not comparable with a
600-token run. What is left is to see whether this holds on the other six requests.

**Decisions**

- Tokens per pass = 1 + P1 + P1 P2: P1, the share of passes that keep the first draft; P2, the share of those that keep the
  second. llama.cpp prints `acc per pos = (P1, P1 P2)` at trace level only (`tools/server/server-context.cpp:836`), so D4
  runs with `--verbose`; no time is read from these runs.
- All eight requests, one round (greedy; the counts of a server do not change from round to round).
- llama.cpp can draft with the same weights as the native block: `--spec-type draft-mtp` without `-md` makes the draft context
  on the target model (`common/speculative.cpp:3311`, "creating MTP draft context against the target model"), and `qwen4exp`
  loads the block's tensors then (`src/models/qwen4exp.cpp:182`). Read in the source, never run here. In the script: `llama-infile`.

**Steps**

- [ ] 1. `$GPU python3 "$DEV88_OUT/D0/engine_passes.py" "$DEV88_OUT/D4/run" --verbose --rounds 1 --reqs all native:2 llama:2`
- [ ] 2. N and L are the tokens per pass of the two `==` lines. If N >= 0.98 L, go to step 4.
- [ ] 3. Only if N < 0.98 L: the same command with `$DEV88_OUT/D4/run2` and
  `llama-infile:2 native:2:RL_QWEN4_MTP_DRAFT_ROWS=0`; F and R are their tokens per pass. The log of `llama-infile` must have
  the line `creating MTP draft context against the target model`.
- [ ] 4. Write the table (per request and in all: passes, tokens per pass, P1, P2 for every configuration) and the sentence
  that the reading below gives.

**Acceptance.** Sixteen result lines (thirty-two with step 3); on `code` the native row has 223 passes and the llama.cpp row
222, as in the records. If they do not, the build or the file is another one: find out which before reading the rest.

**Measurement: how to read it**

| Numbers | Explanation they support |
| --- | --- |
| N >= 0.98 L | always drafting two: with the gate off both engines keep the same. The 2.53 against 2.70 is the price of the gate, which pays for itself elsewhere (REDLITE_DEV87_GATE.md). Nothing to fix |
| N < 0.98 L, P2 lower than llama.cpp's, F within 2 % of N | the weights: the Q8_0 head drafts better than the file's Q4_K block |
| N < 0.98 L, F within 2 % of L | the native draft path; if R is within 2 % of L, it is the draft head's row prefix (`RL_QWEN4_MTP_DRAFT_ROWS`) |
| anything else | not settled: give the numbers and say so |

The engines' answers differ in places, so a single request proves little: read the sum, and name requests where the two are
more than 5 % apart.

**Stop rule.** Two runs of the script at most. If `llama-infile` does not start or refuses to draft, record its error line and
leave F empty: no patch to llama.cpp, no other build. Whatever the result, no runtime change follows from this package; a cause
found in the native draft path becomes an open item in the report.

**Traps**

- `--mtp-pmin 0` sets the second draft's gate to 0; without `--mtp-pmin1` the first draft is not gated. The script does this.
- A request may end early (28 tokens on the agent turn): its P2 has a handful of passes behind it.

**Result page.** Section "Tokens per pass": the table and the sentence. "Entries for shared files": a correction for
[REDLITE_DEV87_ENGINES.md](REDLITE_DEV87_ENGINES.md)'s bullet "The gap is the three-token pass", if N >= 0.98 L: with the gate off
the two engines keep the same number of tokens per pass, so with two ungated drafts the whole gap is milliseconds per
pass. D4 has no branch: the section goes to `$DEV88_OUT/D4/section.md` and the integrator adds it to the result page.
