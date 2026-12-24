# dev88: the Qwen4 state grows with the context in use

Work of [REDLITE_DEV88_PLAN_C_MEMORY.md](REDLITE_DEV88_PLAN_C_MEMORY.md). Everything here was measured on one Apple M4 Max
48 GiB (macOS 27.3.1, build 26C91) on 2026-12-25.

## Scope boundary

- **Implemented (C0):** `scripts/dev/metal_buffer_probe.m` and `scripts/dev/qwen4_ctx_mem.py`. No file under `native/` or
  `redlite/` changed, and the state does not grow yet.
- **Tested without a model:** `python3 scripts/dev/qwen4_ctx_mem.py --selftest`.
- **Measured:** the probe (a 1024 MiB buffer three times, 256 and 2048 MiB once each) and one baseline run of the memory
  runner on ISTA-DASLab IQ3_S at context 131072. The baseline is a field observation, one run.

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
   command buffer, and Metal keeps what that one brings. **C2 should not start until this verdict is confirmed or the rule
   is changed**; C1 does not depend on it.

| Buffer size | `gpu16k_mib` | `release_now_mib` | `release_100ms_mib` | `release_1s_mib` | `memcpy_fresh_ms` | `blit_fresh_ms` |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 417 | 673 | 673 | 161 | 23.1 | 6.3 |
| 1024 (median of 3) | 1185 | 2210 | 2209 | 161 | 93.3 | 23.3 |
| 2048 | 2209 | 4258 | 4258 | 161 | 188.2 | 48.7 |

If the verdict is read as "late", C2 reports the transient of a grow (`max_footprint_gib` less
`requests[0].footprint_gib`) and C3's budget counts the old buffers as still held. At `release_now_mib` one of the three
buffers is already gone and two are still counted.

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

## Entries for shared files

CHANGELOG (Unreleased):

- dev88: `scripts/dev/qwen4_ctx_mem.py` repeats the memory measurements of the Qwen4 server's context, and
  `scripts/dev/metal_buffer_probe.m` measures what a shared Metal buffer costs (`docs/REDLITE_DEV88_MEMORY.md`).

CLAUDE.md (Commands):

```
python3 scripts/dev/qwen4_ctx_mem.py ...   # dev88: footprint of redlite-qwen4-server over one needle prompt and a second turn, with a guard (docs/REDLITE_DEV88_MEMORY.md)
```

ROADMAP: none.

WHAT_DID_NOT_WORK:

- dev88: a footprint difference taken from before a process's first command buffer holds 161 MiB that Metal keeps after
  every buffer is released (M4 Max, macOS 27.3.1, 2026-12-25; the same at 256, 1024 and 2048 MiB). The plan's "given back"
  test, at most 5 % of three 1024 MiB buffers (154 MiB), reads it as not given back.
