# dev88: the Qwen4 state grows with the context in use

Work of [REDLITE_DEV88_PLAN_C_MEMORY.md](REDLITE_DEV88_PLAN_C_MEMORY.md). Everything here was measured on one Apple M4 Max
48 GiB (macOS 27.3.1, build 26C91) on 2026-12-25.

## Scope boundary

- **Implemented:** C0, `scripts/dev/metal_buffer_probe.m` and `scripts/dev/qwen4_ctx_mem.py`; C1, four memory fixes in
  `native/redmetal_qwen4.m` ("Four fixes" below). The state does not grow yet.
- **Tested without a model:** `python3 scripts/dev/qwen4_ctx_mem.py --selftest`; each of the four fixes in
  `redlite-qwen4-metal-test`, with K and V in float32 and in half.
- **Measured:** the probe (a 1024 MiB buffer three times, 256 and 2048 MiB once each, and one run from a warm baseline) and
  the memory runner on ISTA-DASLab IQ3_S at context 131072: one baseline run, two after the four fixes. These are field
  observations.
- **Not done for C1 alone:** the three real-model checks against the CPU reference and the server's. They run once, at the
  end of C2, on both packages.

## What a shared buffer costs

`metal_buffer_probe` allocates shared buffers, lets a kernel write them, copies them and releases them. MiB are the process
footprint minus the footprint before the first allocation. Build command: the first line of the source. Run:
`scripts/dev/gpu_job.sh ./metal_buffer_probe [MiB]`.

| Line (1024 MiB buffers) | Run 1 | Run 2 | Run 3 | Median |
|---|---:|---:|---:|---:|
| `alloc_mib` | 0 | 0 | 0 | 0 |
| `gpu16k_mib` | 1185 | 1185 | 1185 | 1185 |
| `gpu_all_mib` | 1185 | 1185 | 1185 | 1185 |
| `memcpy_fresh_ms` | 93.3 | 91.2 | 96.9 | 93.3 |
| `memcpy_fresh_mib` | 2210 | 2210 | 2210 | 2210 |
| `memcpy_again_ms` | 15.2 | 14.9 | 15.0 | 15.0 |
| `blit_fresh_ms` | 24.3 | 23.3 | 23.2 | 23.3 |
| `blit_fresh_mib` | 3234 | 3234 | 3234 | 3234 |
| `blit_again_ms` | 5.2 | 8.0 | 6.4 | 6.4 |
| `release_now_mib` | 2210 | 2210 | 2210 | 2210 |
| `release_100ms_mib` | 2210 | 2209 | 161 | 2209 |
| `release_1s_mib` | 161 | 161 | 161 | 161 |

`recommended_gib` is 37.4. The default math mode (`math_mode`) is **2, fast**.

Verdicts, by the plan's three rules:

1. **Copy in C2: a blit.** The median `blit_fresh_ms`, 23.3, is below half of the median `memcpy_fresh_ms` (46.7).
2. **A bound buffer is resident as a whole: yes.** A kernel that wrote 16 KiB made the whole 1024 MiB count
   (`gpu16k_mib` 1185, at least 900).
3. **A released buffer: by the letter of the rule, none of the three lines is small, which says to stop after C1. The
   buffers themselves are given back, late.** "Small" is at most 154 MiB and `release_1s_mib` is 161. Those 161 MiB are not
   part of the buffers: `gpu16k_mib` is already the buffer's size plus 161 before anything is released, and the same 161
   MiB stay at other sizes (one run each, below). The footprint "before the first allocation" is also before the first
   command buffer, and Metal keeps what that one brings. **Settled as "late"** by the integrator after the review of C0
   ("From a warm baseline", below): C2 goes on.

| Buffer size | `gpu16k_mib` | `release_now_mib` | `release_100ms_mib` | `release_1s_mib` | `memcpy_fresh_ms` | `blit_fresh_ms` |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 417 | 673 | 673 | 161 | 23.1 | 6.3 |
| 1024 (median of 3) | 1185 | 2210 | 2209 | 161 | 93.3 | 23.3 |
| 2048 | 2209 | 4258 | 4258 | 161 | 188.2 | 48.7 |

With the verdict "late", C2 reports the transient of a grow (`max_footprint_gib` less `requests[0].footprint_gib`) and C3's
budget counts the old buffers as still held during a grow. At `release_now_mib` one of the three buffers is already gone and
two are still counted.

**From a warm baseline.** The reviewer of C0 measured this one, on the same Mac and day: the same probe with one 16 KiB
buffer filled by the GPU before the baseline is read, 1024 MiB buffers, one run. The 161 MiB are gone from every line, so
they are what Metal keeps after a process's first command buffer and not part of the buffers, which are all given back
within 100 ms.

| Line | MiB |
|---|---:|
| `gpu16k_mib` | 1024 |
| `memcpy_fresh_mib` | 2049 |
| `blit_fresh_mib` | 3073 |
| `release_now_mib` | 2049 |
| `release_100ms_mib` | 0 |
| `release_1s_mib` | 0 |

## How memory is measured

`scripts/dev/qwen4_ctx_mem.py` starts `redlite-qwen4-server`, reads its footprint when idle, sends one needle prompt
(three passphrases hidden at 10, 50 and 90 % of C sources) and a second turn of 300 tokens, samples the footprint twice a
second, reads the kernel's lifetime maximum (`max_footprint_gib`) and kills the server above 31 GiB of footprint or 1 GiB
of swap growth. Limits of this track are judged on `max_footprint_gib`. The footprint does not count the mapped dense
weights (about 3 GiB, an estimate of [REDLITE_DEV87_CONTEXT.md](REDLITE_DEV87_CONTEXT.md)).

The prompt is made of the sources next to the needle script, so its length depends on the commit. The baseline uses those
of 23ffb92:

```bash
git archive 23ffb92 native redlite scripts/dev | tar -x -C needle-src
scripts/dev/gpu_job.sh python3 scripts/dev/qwen4_ctx_mem.py --model MODEL --ple TABLE \
    --needle needle-src/scripts/dev/needle_check.py --context 131072 --tokens 20000 --tag base --out DIR
```

MODEL is `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf`, TABLE is `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`. The
server ran with `--cache-mib 18432 --mtp`, chunks of 2048, one draft.

| Baseline (tag `base`, one run) | Value |
|---|---:|
| Prompt tokens | 21579 |
| Passphrases found | 3 of 3 |
| Idle footprint | 17.757 GiB |
| Peak footprint (samples) | 26.203 GiB |
| Lifetime maximum (`max_footprint_gib`) | 26.203 GiB |
| Footprint after the second turn | 26.201 GiB |
| Peak system wired | 31.4 GiB |
| Swap before and after | 40.12 MiB, 40.12 MiB |

The lifetime maximum equals the sampled peak: loading the model has no short peak of its own above it. dev87 recorded
26.147 to 26.196 GiB for the peak of this setup.

## Four fixes

All in `native/redmetal_qwen4.m`, each with a test in `native/redlite_native_qwen4_metal_test.c` that failed before it. The
kernels and the state files are unchanged. `rl_qwen4_metal_stats` has four new fields for the tests: `kept_buffers`,
`mtp_kv_inflight`, `blk_score_bytes`, `attn_blocks`.

| What | Before | Now | Test, and its failure before the fix |
|---|---|---|---|
| Input of the MTP block (`mtp_in`) | a longer buffer took the place of the old one, which stayed allocated until the model was closed; a failed allocation lost the old one | the old one is released once the longer one is in place, and stays when there is none | `mtp_check`, the fill: `left 1 buffers behind` |
| `rl_qwen4_metal_to_cpu` | copied the state while up to two K/V steps of the MTP block could still be writing it | waits for them first | `mtp_check`, the copy: `2 before (want 2), 2 after` |
| Attention partials (`attn_ml`, `attn_acc`) | blocks of 32 positions over the whole context | the same up to a context of 131072, then no more than 4096 blocks (a 256th of a context above 1048576) | `sizes_check`: `context 262144: 8192 partial blocks, not 4096` |
| The indexer's block scores (`blk_score`) | a row over the whole context for every token of a chunk, made with the first chunk | none before the first pass past the indexer's top-k (position 2051), then rows up to the end of the pass, rounded up to 16384 positions | `long_check`, the prefix: `134316032 bytes of block scores before the top-k` |

At a context of 262144 the partials take about 64 MiB less (computed), and a prefill chunk past the top-k goes in groups of
455 tokens instead of 910, as it always did at 131072. `attn_blocks` is fixed when the model is opened and must not follow
the state's capacity later: with too few blocks the prefill picks other kernels, and the outputs change.

Checks without a model (2026-12-25): apart from the counters of the added steps and the new test's own line, the output of
`redlite-qwen4-metal-test` is the same line for line as before the fixes, worst differences included. With
`RL_QWEN4_LONG_TEST=262100`, where the grouping changes, the lines of the long context test are the same too.
`scripts/dev/local_ci.sh` printed `LOCAL CI: PASS`.

Memory, with the command of "How memory is measured" and the tags `c1` and `c1b`:

| Context 131072, 21579-token prompt | Before (`base`) | After (`c1`) | After (`c1b`) |
|---|---:|---:|---:|
| Idle footprint | 17.757 GiB | 17.758 GiB | 17.757 GiB |
| Peak footprint (samples) | 26.203 GiB | 26.015 GiB | 26.015 GiB |
| Lifetime maximum | 26.203 GiB | 26.015 GiB | 26.015 GiB |
| Footprint after the second turn | 26.201 GiB | 26.013 GiB | 26.012 GiB |

The computed gain is 0.1875 GiB: the scores of 2048 tokens over 32768 positions take 64 MiB, over 131072 they took 256.
That is 26.016 GiB from this baseline (the plan's 25.96 started from dev87's 26.147). The gain shrinks as the conversation
grows, and is nothing once a full chunk ends past position 114688. The answer and the 300-token second turn are the same
text in all three runs. The Mac slept for 16 minutes in the middle of run `c1`, so its times mean nothing; `c1b` repeats
it on an awake Mac.

## Entries for shared files

CHANGELOG (Unreleased):

- dev88: `scripts/dev/qwen4_ctx_mem.py` repeats the memory measurements of the Qwen4 server's context, and
  `scripts/dev/metal_buffer_probe.m` measures what a shared Metal buffer costs (`docs/REDLITE_DEV88_MEMORY.md`).
- dev88: Qwen4 Metal: the indexer's block scores are sized from the positions in use; an MTP input buffer replaced by a
  longer one is released; the attention partials of a context above 131072 take no more than at 131072; the copy to the CPU
  reference waits for the MTP block's steps in flight.

CLAUDE.md (Commands):

```
python3 scripts/dev/qwen4_ctx_mem.py ...   # dev88: footprint of redlite-qwen4-server over one needle prompt and a second turn, with a guard (docs/REDLITE_DEV88_MEMORY.md)
```

ROADMAP: none.

WHAT_DID_NOT_WORK:

- dev88: a footprint difference taken from before a process's first command buffer holds 161 MiB that Metal keeps after
  every buffer is released (M4 Max, macOS 27.3.1, 2026-12-25; the same at 256, 1024 and 2048 MiB). The plan's "given back"
  test, at most 5 % of three 1024 MiB buffers (154 MiB), reads it as not given back.
