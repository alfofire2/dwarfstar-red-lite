# dev88: the Qwen4 state grows with the context in use

Work of [REDLITE_DEV88_PLAN_C_MEMORY.md](REDLITE_DEV88_PLAN_C_MEMORY.md). Everything here was measured on one Apple M4 Max
48 GiB (macOS 27.3.1, build 26C91) on 2026-12-25.

## Scope boundary

- **Implemented:** C0, `scripts/dev/metal_buffer_probe.m` and `scripts/dev/qwen4_ctx_mem.py`; C1, four memory fixes in
  `native/redmetal_qwen4.m` ("Four fixes" below); C2, a state that grows in steps of `RL_QWEN4_GROW` positions ("How the
  state grows"). **It is opt-in:** unset, the state has the whole context at open, as before. Two of the plan's memory limits
  for a full context did not hold ("Memory"). The state never shrinks while the model is loaded.
- **Tested without a model:** `python3 scripts/dev/qwen4_ctx_mem.py --selftest`; each of the four fixes in
  `redlite-qwen4-metal-test`, with K and V in float32 and in half; the growth, its failures included, in the same test. With
  K and V in half (`--kv f16`) the growth was tested without a model only.
- **Measured:** the probe (a 1024 MiB buffer three times, 256 and 2048 MiB once each, and one run from a warm baseline) and
  the memory runner on ISTA-DASLab IQ3_S at context 131072: one baseline run, two after the four fixes, and the runs of
  "Memory" below. These are field observations, with K and V in float32.
- **Checked on the real model** at the end of C2, for both packages: the parity checks against the CPU reference and the two
  server checks ("Checks").
- **Not covered:** one machine and one model file. Nothing here says anything about a Mac of 24 GiB.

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

## How the state grows

The four buffers of every attention layer and of the MTP block (K rows, V rows, the indexer's raw keys, its pooled blocks)
have room for a number of positions, the capacity, instead of the whole context. `q4m_grow` in `native/redmetal_qwen4.m`
raises it. `RL_QWEN4_GROW=N` is the step in positions. Unset or 0, the whole context at open as before. The step measured
below is 16384, which was the default while the checks and measurements ran.

- **Size.** The capacity is what a pass needs rounded up to a multiple of the step, at most the context. Each buffer keeps
  the formula it had, with the capacity in place of the context, and its spare rows (32 on K and V, 33 on the pooled
  blocks), which kernels read.
- **Order.** First the K/V steps of the MTP block still in flight are waited for. Then, one buffer at a time: the longer
  buffer is made, the whole old one is copied into it by a blit on the GPU, it takes the old one's place, the old one is
  released. The whole buffer is copied because the MTP block writes at and after the trunk's position.
- **The MTP block.** Its rows are copied only once the block has run or a state with its rows was loaded. Before that they
  hold nothing, and copying zeros would make them resident: up to 0.58 GiB at 131072 in a server without `--mtp`.
- **Where.** At open (one step), before a pass that ends past the capacity, before a stored state is read, and in
  `rl_qwen4_metal_reserve`, which makes room ahead of time. No kernel, offset or state file changed.
- **A failure** returns `attention cache allocation failed (N positions)` and leaves the session as it was, at its old
  capacity and position. Buffers already replaced stay longer, and the next grow skips them. What the server does with it is
  unchanged: the request ends with an error, and a stored state whose load fails is deleted.

`RL_QWEN4_GROW_LOG=1` prints one line per grow. For tests, `RL_QWEN4_GROW_MAX=N` refuses a grow past N positions and
`RL_QWEN4_GROW_FAIL=K` makes the K-th buffer of a grow fail. `rl_qwen4_metal_stats` has `state_positions`, `state_grows`,
`state_bytes` and `state_copied`.

## Checks

Without a model:

| Command | Last line, or what it shows |
|---|---|
| `scripts/build_qwen4_metal.sh` | `Built .../redlite-qwen4-metal-test`, three runs, the third with `RL_QWEN4_GROW=8` |
| `scripts/dev/local_ci.sh` | `LOCAL CI: PASS`; `Metal state growth test ... OK` and `Metal state growth failure test: OK` 12 times each |

`grow_check` makes the same calls with the whole context from the start and with a step of 8 in a context of 45: chunks, MTP
fills, steps, verify passes that straddle a grow, a rewind past three grows, a state saved and loaded after a restart, the last
position. All 54 rows of logits and the saved state are the same bits. `grow_fail_check` makes a grow fail before it starts
and at its first, third and sixth buffer. The third run of the suite prints the same lines as the first, worst differences
included.

Two mistakes put in on purpose, to see that the test finds them:

| Mistake | The test says |
|---|---|
| Copy only the rows below the trunk's position | `logits row 3 of 54 differs from the session with the whole context` (the MTP block's first draft) |
| Do not wait for the MTP block's steps | `MTP K/V steps in flight around the reserve: 2, 2 at step 0 (want 2, 2), 2, 2 at step 8 (want 2, 0)` |

On the real model (ISTA IQ3_S, M4 Max 48 GiB, 2026-12-25), with small steps, because these conversations never pass 16384
positions. With `RL_QWEN4_GROW` set, the two scripts fail when nothing grew:

| Command | Last line |
|---|---|
| `RL_QWEN4_GROW=1024 scripts/dev/qwen4_metal_check.sh MODEL --long` | `qwen4.state_grow: OK (3 grows at RL_QWEN4_GROW=1024)`, exit 0, every line `OK` (8 grows, see below) |
| `RL_QWEN4_GROW=128 qwen4_server_check.py MODEL --ple TABLE --mtp --mtp-depth 2` | `PASS  state grow`, `QWEN4 SERVER CHECK: YES (--mtp --mtp-depth 2)` |
| `RL_QWEN4_GROW=1024 qwen4_server_check.py MODEL --ple TABLE --state --mtp` | `PASS  the state grew 12 times at RL_QWEN4_GROW=1024`, `QWEN4 STATE CHECK: YES (--mtp --mtp-depth 1)` |

The first run's logs hold 8 grows, two in each of the four runs over 2545 ids, as computed. The script counted 3: the line of
a grow goes to the same file as the buffered standard output and can start in the middle of another line. The count no longer
asks for it at the start of a line; with that change the script ran again without `--long` and with a step of 16
(`qwen4.state_grow: OK (19 grows at RL_QWEN4_GROW=16)`, exit 0, every line `OK`).

The stored states are the same too. Three servers with `--state-dir` wrote the state of the 21,579-token prompt at 21,504
tokens, 1,186,549,936 bytes each: two with `RL_QWEN4_GROW=0`, one with 16384. `cmp` finds no difference between
the first two (the control) nor between the first and the third.

## Memory

The runner of "How memory is measured", ISTA IQ3_S, context 131072, `--cache-mib 18432`, chunks of 2048, M4 Max 48 GiB,
2026-12-25. "Maximum" is the kernel's lifetime maximum (`max_footprint_gib`), "after" the footprint after the second turn.

A prompt of 21,579 tokens with `--mtp`, three runs of each, alternated:

| | Whole context (`RL_QWEN4_GROW=0`) | Step 16384 | Limit |
|---|---:|---:|---:|
| Idle | 17.757 GiB | 17.757 GiB | |
| Maximum, median (lowest to highest) | 26.015 GiB (26.015 to 26.016) | **21.246 GiB** (21.245 to 21.247) | 21.5 |
| After | 26.013 GiB | 21.244 GiB | |

The answer and the 300-token second turn are the same text in all six runs. The second series ("Speed") gave the same maxima
to 1 MiB (medians 26.016 and 21.246 GiB) and the same texts.

A prompt of 128,421 tokens, one run each, the three passphrases found and the same texts in all three (the whole context with
`--mtp` was not run at this length; dev87 measured 26.15 GiB before the four fixes):

| | Maximum | After | Limit on the maximum |
|---|---:|---:|---:|
| `--mtp`, step 16384 | **26.468 GiB** | 26.207 GiB | 26.4: **missed by 0.07** |
| without `--mtp`, whole context | 25.316 GiB | 25.314 GiB | |
| without `--mtp`, step 16384 | **25.639 GiB** | 25.312 GiB | 25.416 (0.1 above the line before): **missed by 0.22** |

**Why the limits of a full context were missed.** After the grow the footprint is the same as with the whole context, and
the MTP block's rows were not made resident in the server without `--mtp` (its first grow copied 741 MiB, with `--mtp`
816). What passes the limits is the moment of the last grow, from 114688 to 131072 positions. A K or V buffer of 114688
positions is 224 MiB, and it is still there while its successor of 256 MiB is filled. When the last V buffer is copied,
only about 10 MiB of that layer have not grown yet, so a grow one buffer at a time has to pass its own end size by about
0.21 GiB (computed). Measured: 0.33 without `--mtp`, 0.26 with it. The rest fits the late release of the probe above: the K
buffer replaced just before can still be counted. The plan put this transient at 256 MiB, but its limit of 0.1 GiB leaves
no room for it. By the plan's rule the default is therefore 0. Turning the step on by default means accepting about 0.3 GiB
more at the peak of a full context, for 4.77 GiB less at 21,579 tokens.

## The pause of a grow

A grow stops the request it happens in for as long as it copies. The lines of `RL_QWEN4_GROW_LOG=1`:

| Run | Grows | Copied | Time |
|---|---:|---:|---:|
| 21,579 tokens, `--mtp`, second series, three runs | 1 | 816 MiB | 46.8, 47.1, 47.5 ms |
| 21,579 tokens, `--mtp`, first series, three runs | 1 | 816 MiB | 98.9, 140.2, 212.3 ms |
| 128,421 tokens, `--mtp`, one run | 7 | 22,806 MiB | 2.27 s in all, from 95 to 803 ms each |
| 128,421 tokens, without `--mtp`, one run | 7 | 20,727 MiB | 1.45 s in all, from 57 to 485 ms each |

All but the first line were measured while the Mac was slow: from 12:28 to 16:50 it decoded without drafts at 24 to 39 tok/s,
where 70 to 75 is its normal state. In the first series one configuration read the same prompt at 131 to 320 tok/s, so
nothing about speed can be read from it.

## Speed

The second series, at 17:01: a discarded run, then three pairs, alternated. Same prompt, same texts.

| Median of three (lowest to highest) | Whole context | Step 16384 | |
|---|---:|---:|---:|
| Prefill of 21,579 tokens | 454.3 tok/s (443.5 to 458.1) | 462.6 tok/s (425.2 to 463.5) | +1.8 % |
| Decode of the second turn, 300 tokens | 48.2 tok/s (47.6 to 48.8) | 48.7 tok/s (48.5 to 48.8) | +1.0 % |

By the plan's rule (no more than 2 % below) the step passes: no measurable cost. **With a reservation:** a plain decode gave
76.4 tok/s right before the series and 20.8 right after it, and the runs are steady but well below run `c1b` of the same
morning (768 and 73.5 tok/s). The pairs can be compared with each other, not with other records.

## Entries for shared files

CHANGELOG (Unreleased):

- dev88: `scripts/dev/qwen4_ctx_mem.py` repeats the memory measurements of the Qwen4 server's context, and
  `scripts/dev/metal_buffer_probe.m` measures what a shared Metal buffer costs (`docs/REDLITE_DEV88_MEMORY.md`).
- dev88: Qwen4 Metal: the indexer's block scores are sized from the positions in use; an MTP input buffer replaced by a
  longer one is released; the attention partials of a context above 131072 take no more than at 131072; the copy to the CPU
  reference waits for the MTP block's steps in flight.
- dev88: `redlite-qwen4-server` and `redlite-qwen4` can take memory for the context in use (`RL_QWEN4_GROW=16384`, opt-in;
  unset, the whole context at the first prompt as before): at a 131072 context a 21,579-token prompt peaks at 21.25 GiB
  instead of 26.02 (M4 Max 48 GiB), outputs bit-identical. A full context peaks about 0.3 GiB higher while the state grows
  for the last time (`docs/REDLITE_DEV88_MEMORY.md`).

CLAUDE.md (Commands):

```
python3 scripts/dev/qwen4_ctx_mem.py ...   # dev88: footprint of redlite-qwen4-server over one needle prompt and a second turn, with a guard (docs/REDLITE_DEV88_MEMORY.md)
RL_QWEN4_GROW=0|N ...   # dev88 opt-in: the Qwen4 Metal state for the whole context at open (default) / grown in steps of N positions (16384 measured, bit-identical); RL_QWEN4_GROW_LOG=1 prints each grow, RL_QWEN4_GROW_MAX=N and RL_QWEN4_GROW_FAIL=K make one fail (tests); with a small N qwen4_metal_check.sh --long (1024) and qwen4_server_check.py (128, --state 1024) fail unless the state grew
```

ROADMAP: whether `RL_QWEN4_GROW=16384` becomes the default is open: the numbers are in "Memory".

FINDINGS and README: FINDINGS names no footprint of the native server. The README's line "Context 131072: the server peaks at
26.2 GiB (22.8 at" and ROADMAP's "26.2 GiB at its peak with MTP" stay true while the default is 0.

WHAT_DID_NOT_WORK:

- dev88: a footprint difference taken from before a process's first command buffer holds 161 MiB that Metal keeps after
  every buffer is released (M4 Max, macOS 27.3.1, 2026-12-25; the same at 256, 1024 and 2048 MiB). The plan's "given back"
  test, at most 5 % of three 1024 MiB buffers (154 MiB), reads it as not given back.
- dev88: a Qwen4 state that grows one buffer at a time (`RL_QWEN4_GROW=16384`) is not the default: with 128,421 tokens at
  context 131072 its footprint peaked at 26.47 GiB against a limit of 26.4, and without `--mtp` 0.32 GiB above the whole
  context at open against a limit of 0.1. The old K or V buffer (224 MiB) and the new one exist together during the last grow,
  and Metal gives a released buffer back late (M4 Max, 2026-12-25).
- dev88: a count of log lines anchored at the start of the line missed 5 of 8: standard output, buffered, and standard error
  went to one file, so a line of the second started in the middle of one of the first.
