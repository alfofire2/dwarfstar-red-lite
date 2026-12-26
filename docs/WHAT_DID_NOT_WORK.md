# What did not work

Everything that was tried on the native runtime and not kept, every trap that cost time, and
every target that was not reached, in one place, with the measurement that decided it. All on
the Apple M4 Max 48 GiB unless stated. Each entry links the milestone document with the details.

Method behind every "no gain": the change passed the parity gates, then an A/B against the
previous build (cooled runs, alternated in the same session) did not beat run-to-run noise or
was slower. Reverted changes leave no code behind; their environment switches were removed with
them.

## Performance attempts that were reverted

| milestone | attempt | measurement | why it failed (best understanding) |
|---|---|---|---|
| dev20 | experts read in place from the mmap (`RL_PREFILL_MAPPED_EXPERTS=1`, still opt-in) | numerically identical, 4–10× slower prefill | Metal re-established residency of each layer's ~350 MB expert window for every command buffer (~3.3 s per 48-layer chunk). Not re-tried since dev30's residency set ([DEV20](REDLITE_DEV20_BATCHED_PREFILL.md)) |
| dev20 | batched expert kernel layouts: 8-pair register tile / adaptive 4-2-1 tiles / 4-row tile / grid over pairs | 981 / 370 / 295 / 256 ms vs 312 baseline (96-token chunk) | padding waste and load imbalance between experts; kept: slices of 4 pairs ([DEV20](REDLITE_DEV20_BATCHED_PREFILL.md)) |
| dev22 | fewer Metal encoders alone (≈1 200 → 1 per token) | +1.9 % (57.6 → 58.7 tok/s) | encoder boundaries are cheap on this GPU; the time is inside kernels ([DEV22](REDLITE_DEV22_DECODE_KERNELS.md)) |
| dev23 | spin-waiting on `MTLCommandBuffer.status` instead of `waitUntilCompleted` | 4 GiB decode 44.6 → 27.5 tok/s | polling contends with the driver's completion path ([DEV23](REDLITE_DEV23_EARLY_OUT_PREFETCH.md)) |
| dev23 | per-layer early-out as the only 4 GiB decode path | 8.3 tok/s | 45–87 % of tokens miss in every layer; no always-hit layers to chain ([DEV23](REDLITE_DEV23_EARLY_OUT_PREFETCH.md)) |
| dev23 | periodic probing (32 synchronous tokens, then one GPU-routed try) | 39.5 tok/s vs 44+ | probes cost more than they gain; replaced by the load-free-token rule |
| dev26 | split-K decode attention at every length | short context 68.47 vs 70.20 tok/s | one block has the single-threadgroup kernel's parallelism plus a merge dispatch; split only above 256 positions ([DEV26](REDLITE_DEV26_LONG_CONTEXT.md)) |
| dev30 | router selection on the GPU (batched `rl_route` arithmetic) | prefill 1100: median 571 vs 567 tok/s (runs 571/482/614 vs 577/567/513) | the CPU step fell 70–115 → 45 ms, but the gain is inside run-to-run spread ([DEV30](REDLITE_DEV30_PREFILL.md)) |
| dev30 | matrix expert kernels: skip the empty 8-pair block of small slices | variable loop bound: experts 1 729 ms (accumulators spilled); constant bound + `break`: 901 ms vs 750–850 | the extra branch and register pressure cost more than the saved MACs ([DEV30](REDLITE_DEV30_PREFILL.md)) |
| dev30 | matrix expert kernels: split accumulators summed through threadgroup memory | experts 966 vs 777 ms | 26 KB of threadgroup memory per group cut occupancy; kept: summed in registers with an exact `x·I + y` ([DEV30](REDLITE_DEV30_PREFILL.md)) |
| dev33 | IQ codebooks staged in threadgroup memory, 256-thread GEMV groups (what llama.cpp does) | IQ2_S 35.7 vs 33.2 µs, IQ3_XXS 38.2 vs 37.9 µs | divergent `constant`-memory reads were not the bound once the GPU was warm ([DEV33](REDLITE_DEV33_IQ_KERNELS.md)) |
| dev33 | `uchar4` codebook loads in the IQ2_XXS dense GEMV | 25.6 / 27.5 vs 27.3 / 25.1 µs | not the bound; the IQ2_XXS GEMV stays at ~169 GB/s ([DEV33](REDLITE_DEV33_IQ_KERNELS.md)) |
| dev36 | IQ2_XXS dense GEMV with two rows per lane (one activation load serves both rows) | 25.4 vs 25.5 µs (8192 × 2048, warm kernel-bench) | third attempt on this kernel without gain; activation loads are not the bound. The IQ2_XXS dense GEMV stays at ~169 GB/s |
| dev37 | smarter expert replacement than LRU (simulated on routing traces, 4 GiB): decayed frequency (the Mira-style score), segmented LRU | best 60.9 vs 64.1 misses/token (−5 %); long half-lives and a 95 % protected segment are worse than LRU | decode routing is recency-dominated; the real waste was slot padding, fixed instead (dev37) |
| dev38 | two more concurrent-encoder groups ({ssm_out, conv-state copy}, {layer-output copy, next RMSNorm}) | 83.72 vs 83.77 tok/s | the removed barriers were not on the critical path |
| dev38 | (bound, not a change) concurrent decode encoder with no barriers at all | 74 → 118 tok/s, wrong output | most dispatches depend on the previous one; the kept version gains 2–6 % |
| dev39 | expert tail + next RMSNorm in one single-threadgroup kernel (−3 barriers per layer) | 79.1 vs 84.4 tok/s (5 pairs) | the 10-expert weighted sum on one GPU core costs more than the barriers; the parallel tail without the RMSNorm is kept (+1.6 %) |
| dev40 | prefill expert tiles of 32 (expert, token) pairs instead of 16 (each 32-row weight tile decoded once for twice the pairs), 128 threads with doubled per-thread accumulators | IQ3_XXS 1100 / 8192 tokens 400 / 404 vs 872 / 914 tok/s, bit-identical logits | register spills |
| dev40 | same with 256 threads (simdgroups 0-3 pairs 0-15, 4-7 pairs 16-31, per-thread work unchanged) | 1100: 886.5 / 866.2 / 878.0 vs 875.4 / 874.8 / 726.1; 8192: 921.6 / 906.8 / 909.2 vs 914.0 / 914.8 / 901.7 (medians 878.0 vs 874.8, 909.2 vs 914.0), bit-identical | re-decoding weights per 16-pair slice is not the prefill bound at these sizes |
| dev41 | decode expert kernels (gate/up, down) in threadgroups of 64 / 128 / 256 threads instead of 32 | 80.97 / 80.80-81.30 / 80.74-80.93 vs 81.30 / 81.51 tok/s (IQ2_XXS, full residency, two passes) | scheduling of the 5120-20480 one-row groups is not the bound |
| dev50 | 32-pair prefill expert tiles, 256 threads, simdgroups 4-7 skip empty pairs (bit-identical) | experts 4.21 vs 3.97 s (M4 Max, 8192 tokens) | the halved decode per pair did not pay for the larger threadgroup |
| dev50 | 32-pair tiles, 128 threads, two partial accumulators (register count of the 16-pair kernel); with outputs aliased on the weight tiles; with the branch unrolled; without the empty-pair skip | experts 6.87 / 8.01 / 8.00 / 9.57 vs 3.86 s | on this GPU 32-pair tiles lose with every accumulator layout tried (dev40 too); cause not understood |
| dev45 | relying on the compiler to share the weight decode between two dot calls (2-row verify) | 1.74x one vector instead of ~1.06x | not shared; explicit two-vector functions are used |
| dev45b | MTP draft through the trunk's Q5_K head instead of the MTP file's Q8_0 head | draft 1.56 → 1.51 ms, decode +0.3-0.8 % | inside noise; the head is not the draft's bound |
| dev35 | grouped decode attention, 4 threads per position for the scores | attention 175 vs 165 ms per 64 tokens at ~8400 positions | more threads per row did not add memory parallelism that mattered |
| dev35 | grouped decode attention with blocks of 256 / 64 / 32 positions | 164 / 146 / 180 ms vs 113 ms with 128 | 256: too few threadgroups (66); 64 and 32: more merge work and shorter loops ([DEV35](REDLITE_DEV35_LONG_DECODE.md)) |
| dev87 | Qwen4 MTP depth 2: the second draft gated on acceptance history (window of 8 first drafts: on when all 8 were kept, off below 6 of 8 or after two passes with the second draft rejected, then 8 fresh ones), in front of or instead of `--mtp-pmin`; the rule of antirez/ds4 | ISTA IQ3_S, 400 tokens, 18432 MiB, three alternated rounds on the M4 Max in a mixed GPU state (plain decode 67.4 and 31.6 tok/s before the runs), medians over depth 1: code +4.9 % pmin alone, +4.4 % gate and pmin, +3.5 % gate alone; prose +0.1 %, +0.3 %, -2.9 % (`benchmarks/m4max-dev87-qwen4-mtp-depth2-gate.json`) | inside the spread of the runs (1 to 4 tok/s); the gate only trimmed three-row passes (4.8 % of the passes against 19.5 % on prose). The draft on a prefix of the head had already made a wasted second step cheap (block step 1.6 ms), so pmin alone no longer loses on prose. Removed |
| dev87 | Qwen4 MTP depth 2 as the default after the decode work (the vectorized argmax took the draft argmax out of a wasted second step) | ISTA IQ3_S, 18432 MiB, native server, eight requests of `qwen4_mtp_depth_bench.py`, three alternated rounds, M4 Max, 100 W, 2026-12-23 (`benchmarks/m4max-dev87-qwen4-decode.json`): depth 2 over depth 1 code +2.6 %, prose +0.6 %, code with thinking -0.1 %, Italian -2.6 % (was -4.1 %), agent turn +2.5 %, file rewrite +7.5 %, JSON +6.5 %, puzzle +3.9 %; geometric mean +2.56 % (was +2.0 %) | still a loss on Italian prose: 89 second block steps in 251 passes, 67 thrown away by the gate, and every draft there scored the full output head. Depth 1 stayed the default then; a stricter bar on the first draft before the second step runs was not tried. Later the same day the first-draft gate (`--mtp-pmin1 0.7`) removed the loss and the launcher took depth 2 with it ([DEV87 gate](REDLITE_DEV87_GATE.md)) |
| dev87 | The strict llama.cpp parity check (expert sets and block sets equal but for near-ties) after a long prefix that llama.cpp reads by itself in batches (`redlite-ref-llama-qwen4 MODEL logits --prefix-batch 512 --dump-from P`, then `redlite-qwen4 parity --state-from P`) | ISTA IQ3_S, M4 Max 48 GiB, llama.cpp at the Qwen4 pin on Metal, 64 compared tokens, 2026-12-23: at P = 65,500 799 of 2560 expert sets and 571 of 640 block sets differ, argmax 64 of 64, worst logit 5.70, KL mean 8.4e-6; it fails at 1024 (471 sets), 4096 and 16384 too. Control, llama.cpp against itself with prefix batches 512 and 4 at 65,500: 1237 expert sets and 601 block sets, worst logit 5.66, KL mean 1.7e-5 (`docs/REDLITE_DEV87_CONTEXT.md`) | the check does not measure the length: over a prefix nobody corrects, the first near-tie that resolves the other way changes the state and the rest follows. Red Lite differs from llama.cpp by no more than llama.cpp from itself, so only the argmax and the KL say something there; a state error smaller than that noise would not be seen. Parity past the positions the CPU reference can step is Metal against the reference on a copied state, plus the model-free test |
| dev87 | Pings to keep Claude Code waiting through a prompt that takes more than ten minutes to read | a stub server and this server core with `ping_ms` 10000 on the echo backend, pi 1.3.0 and Claude Code with empty configuration directories, 2026-12-23: without pings pi closes the request at 300 s and Claude Code at 360 s; with pings pi answered after 947 s, Claude Code after 540 s but gave up before 947 s (610 s with the stub) | the ping is kept (pi needs it above 300 s; a 128K prompt took up to 235 s here), but Claude Code has a limit of about 600 s whatever the server sends. A request that waits in the queue behind another still hears nothing |
| dev86 | Qwen4 Metal decode: dev38's concurrent encoders (barrier after every dispatch except the groups {qkvz, ba}, {q, k, v}, {router, shared gate, up, scalar}, {n-gram key, value}), after GPU-routed decode | ISTA IQ3_S, 17408 MiB cache, 1546-token prompt, 200 tokens, battery 80 %, 100 W: 61.19 / 61.10 / 60.94 vs 63.83 / 62.56 / 62.34 tok/s; alternated pairs 61.45 vs 58.89, 62.58 vs 62.08 | the token is one long chain: nearly every dispatch reads the one before it, and the groups hold 2 to 4 small GEMVs ([DEV86 plan](REDLITE_DEV86_QWEN4_PLAN.md), stage 3) |
| dev86 | Qwen4 Metal decode: the hyper-connection read fused (`q4_hc_upmix`: `hc_lo`, the Q8_0 `up` product and `hc_mix` in one dispatch, a SIMD group per hidden position for its 4 rows of `up`), on top of `q4_rows_wide` | same setup, battery 76 to 77 %, 100 W, alternated pairs: 70.75 / 71.31 / 69.81 vs 69.10 / 69.18 / 69.60 tok/s (+2.3 % on the medians), then 70.38 / 70.76 / 69.67 vs 69.27 / 69.10 / 70.63 (+1.6 %); six-pair medians 70.57 vs 69.22 (+1.9 %); profile 1 wall 13.754 vs 13.763 ms | the read's kernels went 1.11 -> 0.61 ms in profile 2, which counts a floor per command buffer; in one command buffer the saved dispatches were not on the critical path ([DEV86 plan](REDLITE_DEV86_QWEN4_PLAN.md), stage 3) |
| dev86 | Qwen4 Metal decode: the BF16 matrices (`attn_k`, `attn_v`, indexer projections, `ssm_beta_alpha`, n-gram key and value, `output_hc_*`) read in place by `q4_rows_wide` instead of their float32 copies, half the bytes, the same sums (bit-identical) | ISTA IQ3_S, 17408 MiB, 1546-token prompt, 200 tokens, battery 80 %, 100 W, six alternated pairs on f343f67: 70.83 / 71.00 / 72.05 / 70.89 / 70.84 / 70.90 vs 70.83 / 70.43 / 70.61 / 70.68 / 71.80 / 71.22 tok/s, medians 70.90 vs 70.76 (+0.2 %); profile 1 wall 13.48 vs 13.75 ms, GPU busy 12.91 vs 13.21 ms | profile 1 saw 0.3 ms less GPU time per token but the runs did not; below the 2 % bar ([DEV86 plan](REDLITE_DEV86_QWEN4_PLAN.md), stage 3, attempt 11) |
| dev86 | Qwen4 Metal decode: `q4_rows_wide` (a threadgroup per row) for every Q8_0 product, the 256- and 512-value rows of `hc_*_up` and `ffn_down_shexp` included | 65.99 vs 65.48 tok/s (alternated, medians of three); Q8_0 2.50 -> 3.03 ms in profile 2 | 8192 groups of 32 threads with one step each are slower than `rl_rows_q8`'s 4 rows per SIMD group; kept for Q8_0 rows of 1024 values or more only (+6.1 %) |
| dev86 | Qwen4 Metal decode: the hyper-connection read fused again, after the third round (`q4_hc_upmix`: `hc_lo`, the Q8_0 `up` product and `hc_mix` in one dispatch for one token, 160 dispatches fewer per token; switch `RL_QWEN4_HC_FUSE`) | ISTA IQ3_S, 17408 MiB, 1546-token prompt, 200 tokens, battery 77 %, 100 W, three alternated pairs on 89aae56: 71.59 / 71.22 / 71.19 vs 71.38 / 71.74 / 71.29 tok/s, medians 71.22 vs 71.38; profile 1 wall 13.567 vs 13.737 ms (-1.2 %) | profile 2: the read's other kernels 1.13 -> 0.61 ms, but its Q8_0 products 1.39 -> 1.61 ms (the fused product read `up` at 210 GB/s against `rl_rows_q8`'s 231); below the 2 % bar, reverted ([DEV86 plan](REDLITE_DEV86_QWEN4_PLAN.md), stage 3, attempt 12) |
| dev86 | Qwen4 Metal decode: `rl_route` in one SIMD group (`q4_route`: each lane keeps 8 of the 256 router logits in registers, the 8 top-k rounds without threadgroup memory or barriers, the same choice and weights; switch `RL_QWEN4_ROUTE_SG`) | same setup, three alternated pairs: 71.81 / 72.32 / 72.06 vs 70.68 / 70.89 / 71.30 tok/s, medians 72.06 vs 70.89 (+1.65 %); profile 1 wall 13.477 / 13.430 vs 13.638 / 13.585 ms (-1.2 %) | the 40 router dispatches gave back about 0.16 ms per token, below the 2 % bar; reverted ([DEV86 plan](REDLITE_DEV86_QWEN4_PLAN.md), stage 3, attempt 13) |
| dev86 | Qwen4 MTP verify pass with the engine's dev45 two-vector row kernels (`rl_rows2r2_q4k`, `rl_rows2r2_q5k`, `rl_rows2r2_q6k`) for the K-quant products | synthetic `qwen4exp` GGUF, `redlite-qwen4-metal-test`: row 0 of the first pass against a single step, logits 1.49e-05 and residual 1.23e-05 apart; with only one of the three kernels in use 3.5e-06 (Q4_K), 3.7e-06 (Q5_K), 5.9e-06 (Q6_K) | the kernels share the dequantization between the two dots and the compiler sums each dot in another order than in the 1-row kernels `q4m_rows` uses, so a near-tie could change the greedy text; replaced by `q4v_*` kernels that call the 1-row helpers once per vector, bit-identical ([DEV86 plan](REDLITE_DEV86_QWEN4_PLAN.md), section 7) |
| dev86 | Qwen4 MTP verify pass: both rows' expert gate/up in one two-input dispatch (`redmetal_topk_pool_encode_device_hc2`: the pool's two-input gate/up pipeline over 16 experts, then each row's fused `down_hc`; switch `RL_QWEN4_EX_ROWS2`) | ISTA IQ3_S, 18432 MiB, speed prompt, 200 tokens, `--mtp`, battery 78 to 79 %, 100 W, three alternated pairs: 82.51 / 84.09 / 81.94 (median 82.51) vs 82.96 / 80.78 / 80.76 (80.78) tok/s, +2.1 %; profile 1 per pass 19.386 / 19.585 vs 19.911 / 19.463 ms; bit-identical | at the 2 % bar on the medians and within the run-to-run spread in the profile (the first run off was the fastest of all six): the second row's experts are other weights, so one dispatch saves only launch overhead; reverted, patch not kept in the tree ([DEV86 plan](REDLITE_DEV86_QWEN4_PLAN.md), section 7) |
| dev86 | Qwen4 MTP depth 2 as a fixed setting: a second draft on every pass, three rows verified every time (`generate --mtp --mtp-depth 2 --mtp-pmin 0`) | ISTA IQ3_S, 18432 MiB, 400 tokens, M4 Max, 100 W, battery 75 to 80 %, 2026-12-21, three runs: code 73.24 / 83.45 / 85.11 (median 83.45) against depth 1's 84.35; prose 64.66 / 67.86 / 67.48 (67.48) against 76.44; 2.591 and 2.078 tokens per pass; the same text | the third row costs 6.2 ms on a 20.1 ms pass (profile 1), almost a third of the pass, and on prose only 40 % of the passes keep both drafts; kept with a probability gate instead (`--mtp-pmin 0.9`), below ([DEV86 plan](REDLITE_DEV86_QWEN4_PLAN.md), section 10) |
| dev86 | Qwen4 MTP depth 2 with the probability gate as the default (`--mtp-depth 2 --mtp-pmin 0.9`) | same setup, medians of three alternated runs (plain / depth 1 / depth 2): code 72.07 / 84.35 / 86.70 tok/s, prose 72.71 / 76.44 / 74.71, a 22207-token prompt 61.76 / 77.38 / 79.03; the same text in every run | +2.8 % and +2.1 % where drafts are easy, -2.3 % on prose, of the order of the run-to-run spread; a simulation over per-pass probabilities found no gate better than +5 % on code and +1 % on prose. Kept as an option, depth 1 stays the default ([DEV86 plan](REDLITE_DEV86_QWEN4_PLAN.md), section 10) |

- **Decode kernel attempts that did not pay (dev74, M4 Max, CF2, alternated pairs).** dev74 kept six decode
  changes (see [DEV74](REDLITE_DEV74_DECODE_KERNELS.md)); these were measured and reverted:
  - **`rl_route` as one barrier-free SIMD group** (the profiler gave the router 7–8 % of a token): decode 82.7 against
    82.6 tok/s. The profiler inflates tiny kernels; the selection was never on the critical path.
  - **IQ2_XS signs as an XOR of the float sign bit** (with or without reading the shared scale byte once): the decode
    expert bench went from 2.8 to 3.6–4.1 ms. A `select` of ±1 followed by a multiply is cheaper on this GPU,
    probably because negation is a free operand modifier.
  - **IQ1_M grid as a half table** (exact: values −1, 0, 1, no int8 → float conversions): 2.65 → 3.09 ms. The 32 KB
    table misses the cache where the 16 KB int8 table does not.
  - **Grids in the `constant` address space** (as llama.cpp's program-scope tables): no change (2.65 against 2.64 ms).
  - **x read once for four dot products** (gate and up of two rows per lane group): 2.65 against 2.63 ms. The
    activation reads are not what limits the expert kernels.
  - **One block type compiled into the kernel** (IQ1_M only, no IQ2_XS / IQ3 paths): no change. The 156 registers do
    not come from the unused decoders.
  - **Q4_K GEMV with four rows per SIMD group** (x chunk and its sums read once for four rows): qkv 30 → 34 µs,
    gate 15 → 20 µs. A quarter of the SIMD groups hides less latency.
  - **Q4_K GEMV with 16 or 8 lanes per row** instead of 32: within ±1 µs.
  - **Threadgroups of 64–256 threads** for the GEMV and expert dispatches (all are 32): no change for the GEMVs,
    1–5 % slower for the experts. The kernels do not run out of threadgroup slots.
  - **Half KV, wider loads in the decode attention** (16 contiguous bytes per lane for keys, `half2` values): 4.6 →
    4.8–5.0 ms at 64K in `kernel-bench`. The half-cache kernel reads about 350 GB/s against 480 for float; that gap
    is left.
  - Measured on the way: a dependent dispatch costs about 1.7 µs of decode time (8 extra trivial stages per DeltaNet
    layer: +0.48 ms per token), and an expert call (gate/up, down, sum) about 15 µs of fill and drain on top of its
    weights (12 calls of 40 experts against 48 of 10: 2.05 against 2.6 ms). Experts reach about 160 GB/s.
- **Prefill attempts (dev74, M4 Max, CF2, alternated).**
  - **Dense GEMM with weight tiles first in the grid** (consecutive threadgroups sharing a weight tile): 880 against
    899 tok/s on a 1.4K prompt. The 64 MB dequantized weight is not re-read from DRAM as feared.
  - **Dense GEMM with 64 × 64 tiles** (each SIMD group 32 × 32, 16 accumulators): 2.0 against 10.4 TFLOPS in the new
    `prefill-gemm-bench`, prompt ingestion 383 against 899 tok/s. `rl_gemm_tg` already runs at 64 % of the float32 peak.
  - **The DeltaNet recurrence loading token t+1's inputs while token t computes**: 944 against 945 tok/s.

- **dev75, M4 Max, CF2.**
  - **IQ2_XS decoded two groups at a time in the batched expert matrix kernels**, in the same pipeline variant as
    IQ1_M: IQ2_XS layers 19.97 → 19.75 ms, IQ1_M layers 18.88 → 19.98 ms (the second decoder cost registers). A
    third, IQ2_XS-only pipeline was not worth 1 %.
  - **The paired remap for every type**, before it became a function-constant variant: IQ2_XS layers 20.07 →
    20.5–21.1 ms.
  - **8 gate/up lanes per decode row**: decode expert bench 2.50 ms against 2.38 (32 lanes) and 2.27 (16, kept).
  - **Gate and up as two passes over 32-pair slices** (each decoded weight tile serves twice the pairs, still 16
    accumulators per simdgroup, bit-identical by construction): IQ1_M layer 18.89 → 20.95 ms, IQ2_XS layer 19.97 →
    20.84 ms. With about 40 pairs per expert per 2048-token chunk, a 32-pair slice leaves an 8-pair one whose tile
    wastes three quarters of its matrix work; halving the decode per pair does not pay for that. Fifth layout of
    larger expert tiles that loses (dev40, dev50, dev69, dev72).

- **dev77, short prefill chunks on the quantized row kernel** (`rl_rowsb_*` instead of dequantize + GEMM): dense
  stage 60 → 23 ms at 8 tokens, but 61 → 103 ms at 32, 72 → 233 at 64 and 95 → 507 at 128. Short chunks are 6 % of
  an agent session's prefill time; not kept.
- **dev77, a 128K agent window:** no compactions, but longer sessions, slower decode and 9 / 12 tasks against 11 / 12
  at 64K in two runs each. The default stays 64K ([DEV77](REDLITE_DEV77_AGENT_PREFILL.md)).

- **dev78, the next layer's dense part encoded while the CPU waits for the GPU** (synchronous decode with a bounded
  expert cache; committed after the layer's experts, so the GPU order and the output are unchanged): 57.3 against
  57.0 tok/s (CF2, 4 GiB cache, M4 Max, three pairs). CPU encoding is not on the critical path. On the 48 GiB M4 Max
  the "SSD" expert reads of repeated runs come from the macOS file cache (37 tok/s on the first run, 57 after), so
  the bounded path has to be studied on the 24 GiB M4 Pro.
- **dev78, the bounded-cache decode in one command buffer with an event hand-off per layer** (commit 0c1ddf0,
  reverted; `RL_ENGINE_EVENTS=1`). Measured on the 24 GiB M4 Pro, CF2, 2026-10-09.
  - **Where the bounded path's time goes.** With every expert resident:
    - GPU-routed decode: 16.7 ms per token;
    - the synchronous path (forced): 24.1 ms. Its 48 commit-and-wait round trips cost 7.4 ms per token.
    - With the 4 GiB cache, 27.4 ms.
  - **The idea.** After each layer's `rl_route` the GPU signals an `MTLSharedEvent` and waits. The CPU, spinning on
    the event:
    - loads the layer's missing experts and writes their slot addresses into the plan;
    - prefetches the next layer's predicted experts;
    - releases the GPU, which waits for the prefetch to end before its next selection, so the residency table never
      changes under `rl_route`.
  - **Correctness.** Greedy output was identical to the synchronous path and to full residency.
  - **What it saved.** A model-free test measured one hand-off at 75 µs against 100–120 µs for a commit and a wait.
    With every expert resident the event path took 20.4–20.7 ms per token, 3.5 ms less than the synchronous path.
  - **What it cost.** On the six prompts of `small_mac_ab.sh` (median decode, alternated twice):

    | Cache | Synchronous | Events |
    |---|---:|---:|
    | 4 GiB | 37.8 / 37.4 tok/s | 36.6 / 33.3 tok/s |
    | 12 GiB | 35.8 / 35.4 tok/s | 32.0 / 31.7 tok/s |

    Only one prompt gained (+11 %). Expert misses were identical.
  - **Why.** The expert reads cost the event path more than the synchronous one. A hand-off that follows a long CPU
    load costs ~150 µs (the GPU idles inside the command buffer), more than a commit and a wait. Without the
    prefetch the reads were fully exposed (28.6 against 32.3 tok/s).
  - **What would be needed.** A pool that loads experts without touching the residency table until the next
    hand-off, so that the prefetch need not stop the GPU. dev79 tried it (next entry): the wait was not the
    problem.
- **dev79, variants of the dev78 event decode** (commit b7d8571, reverted). Measured on the 24 GiB M4 Pro, CF2,
  4 GiB cache, 2026-10-09, prompt 2 of `cache_trace_prompts.txt`, 256 tokens, alternated with 25 s of cooling. The
  synchronous path did 38.0–38.1 tok/s.
  - **The variants:**

    | Variant | tok/s |
    |---|---:|
    | dev78: the GPU waits for the prefetch before its next selection | 35.6–36.7 |
    | No wait; the LRU never evicts the predicted layer's experts during the prefetch (`protect_layer`) | 29.3–30.0 |
    | Only the encoder boundary of that wait | 29.3–29.9 |
    | A wait on an event value already reached | 34.2–34.4 |
    | One hand-off per layer: misses and prefetch both while the GPU waits | 23.0–23.3 |
    | dev78 with a `yield` in the CPU spin | 35.9–36.6 |
    | dev78 with `RL_POOL_NOCACHE=1` | 35.5 |

    Every variant gave greedy output identical to the synchronous path, with the same misses.
  - **The per-token split** (timers in the CPU loop, dev78 variant):
    - waiting for the GPU: 19.5 ms;
    - hand-off (misses loaded, slots patched): 1.3 ms;
    - prefetch: 3.2 ms;
    - encoding the token before the commit: 0.6 ms;
    - after the last hand-off: 1.6 ms.

    In the other variants the CPU work was the same, but the GPU took longer between two hand-offs: 25.4 ms without
    the wait, 34 ms with a single hand-off. That is about 0.7 ms per layer against 0.4, for the same kernels.
  - **Reading.** The GPU runs the same kernels more slowly when it has waited longer, or when it ran during the
    CPU's expert reads. A clock that drops while the GPU idles would explain it; Metal exposes no control over it.
  - **A GPU-side conditional wait** (a kernel that spins on a shared-memory flag only after a miss) does not work:
    - in a model-free test, the CPU never saw the GPU's flag before the end of the command buffer (6 of 6 layers);
    - CPU writes to expert slots are guaranteed visible to the GPU only after an event wait, not after a flag.
  - **A separate read thread** was not tried. The pool is single-threaded, so the next hand-off would wait for the
    prefetch anyway.
  - **The best variant (dev78 kind, `RL_ENGINE_EVENTS=3`) on the six prompts** (median decode, sync / events /
    events / sync, 25 s of cooling):

    | Cache | Synchronous | Events |
    |---|---:|---:|
    | 4 GiB | 37.4 / 37.4 tok/s | 34.7 / 34.6 tok/s (−7 %) |
    | 12 GiB | 36.0 / 35.5 tok/s | 32.3 / 32.0 tok/s (−10 %) |

    One prompt of six gains (41.7–41.9 against 38.7–38.8 tok/s); the others lose up to 17 %.
  - **With every expert resident** the event path is not used: `decode-bench` gave 59.9 tok/s with and without the
    variable (two pairs).

- **dev80, three rewrites of the prefill attention for long contexts** (`attn_fa_b2`; M4 Max, CF2,
  `prefill-kernel-bench`, 512 tokens, one attention layer).
  - **Why attention matters here.** At position 0 attention takes 2.0 ms against 16.9 ms of routed experts per layer.
    At 8K it is 19.4 against 20.0, and at 32K 48.7 against 15.4. With 12 attention layers and 48 expert layers,
    attention is about 44 % of the prefill at 32K, the contexts coding agents work at.
  - **Not memory-bound.** The kernel runs at ~6 TFLOPS. The half-precision KV cache (`RL_KV_F16=1`) changed 32K only
    from 42.5 to 41.1 ms.
  - **The variants:**

    | Variant | 32K | 8K |
    |---|---:|---:|
    | `attn_fa_b2` (kept) | 42.2–44.3 ms | 17.0–22.0 ms |
    | Query rows read from device memory instead of a 16 KiB threadgroup copy (more threadgroups per core) | 46.6–50.9 ms | 18.0 ms |
    | No rescale product when no row's maximum moves (bit-identical) | 42.2 ms | 18.4 ms |
    | 64-position key blocks, 16 × 16 score blocks per simdgroup (half the barriers and softmax passes per key) | 44.8–48.8 ms | 17.5–21.7 ms |

    The variants were alternated in pairs with 15 s of cooling, and back-to-back runs vary by up to 25 % at 8K.
  - **The GPU counters** (dev83). A model-free capture (`prefill-attn-bench 512 32768`, M4 Max, Xcode profiler,
    full mode) gave:
    - F32 limiter 76 % (utilization 62 %) and instruction throughput limiter 70 %;
    - kernel occupancy 18 %, with the L1 94 % full (42 % threadgroup memory, 49 % buffer data);
    - last-level cache limiter 16 % and MMU limiter 29 %.

    The kernel is bound by the float32 ALUs, which is why the half KV cache did not speed it up.
  - **Half operands in the matrix products** (dev83, `attn_fa_b5`, half KV cache only). Half query, key,
    probability and value tiles with float accumulation (`simdgroup_half8x8` operands, `simdgroup_float8x8`
    accumulators) made the kernel **three times slower**: 97–102 ms against 31–32 ms at 32K, and 22–24 against 7.7 ms
    at 8K. On the M4 Max, mixed products are evidently not native. The float kernel, which already converts the half
    cache on load, stays.
  - **What is left.** Only the work besides the products, at most about 10 %:
    - the diagonal rescale product (16 of 144 products per key block);
    - the softmax exponentials.

    A faster prefill attention than MLX's would need fewer float32 operations, not a different layout.

- **dev81, the half-cache decode attention:**
  - 16-byte key loads (eight halves per load, as float4 for the float cache) took 5.95 against 5.52 ms at 32K (M4 Pro,
    `kernel-bench`).
  - Sixteen value loads in flight took 4.94 against 4.74 ms with eight.
  - Eight value loads in flight were kept (`REDLITE_DEV80_24GB_LONG_CONTEXT.md`, section 5).

## Correctness traps (found, fixed or guarded)

- **A launchd `KeepAlive` job around a server that loads its model before it binds its port reloads the model for ever
  on a taken port** (dev88, found by reading, never run). `redlite-qwen4-server` also checked `--state-dir` only after
  the load. `redlite service install` refused `--native` until both came before the load (B1).

- **Closing a Qwen4 model did not give its memory back (dev88).** The first real-model run of `--idle-unload` (M4 Max
  48 GiB, macOS 27.3.1, 2026-12-25, ISTA IQ3_S, context 131072) left 6.70, 19.56 and 26.05 GiB after three unloads; with
  both causes fixed, 0.22 GiB after each. (1) macOS malloc keeps freed large blocks, and a later `calloc` clears them, so an
  untouched `calloc` is free only the first time in a process: use `mmap` for large lazy zero pages. (2)
  `buffer.contents` in ARC code on a thread without an autorelease pool retains the buffer until the thread ends: use
  `q4m_host`. A test that opens a model once sees neither; an earlier check that had used large blocks hid (1), so the
  footprint check of `redlite-qwen4-metal-test` runs first (`docs/REDLITE_DEV88_SERVICE.md`, B1).

- **A bound on the footprint fails under AddressSanitizer (dev88, trap).** ASan itself keeps freed blocks, so the footprint
  test above failed in `make sanitize` with nothing wrong in the product; there it runs its cycles without the bound.

- **llama-server with a key file that holds no usable line serves without a key** (dev88, found in review). At the
  Qwen4 pin `--api-key-file` skips empty lines and `#` lines, and with no key left the middleware asks for none.
  `redlite serve` checked only that the file exists; it now checks its content (`docs/REDLITE_DEV88_SERVICE.md`).

- **`redlite-engine tokenize --text` output is not just ids** (dev81). It prints at most 16,384 ids on its first
  line, then one line per token with its id and its text. Taking every number in that output built a 34K-token text
  whose second half repeated the first. A KV-cache comparison on it gave perplexity 1.06 and meaningless agreement.
  Read only the first line, and tokenize texts longer than 16K tokens in pieces.

- **Single accumulator in the matrix expert kernel (dev30).** Rounding along the 2048-column
  reduction flipped an argmax at position 1135 of the long-context check (two logits 0.012
  apart, after the documented router near-tie at 1035). Fixed with four partial accumulators;
  the gate caught it before commit.
- **A stale dump passed a parity check (dev24).** `quick_parity.sh` compared an old file after
  a crash; the script now deletes its outputs first. In dev26 `compare_dumps.py` was found to
  accept an empty native dump; it now needs equal, non-zero token counts.
- **Silent truncation (dev26).** `redlite-engine --tokens` cut lists at 4 096 ids; now 65 536 and
  longer lists are rejected.
- **The 8192-position logit bound (dev30).** The 4.0 max-logit bound set in dev26 from a
  4096-position measurement is below the native self-consistency floor at 8192: the 0.3.0
  binary's own token-by-token path differs by 4.29 from llama.cpp and 4.45 from its batched
  prefill there. The bound is 5.0 at ≥ 8192 positions; argmax and KL gates did not change.
- **The `logits` CLI default chunk (dev30).** Without `--batch` it ran token by token, so a
  "default chunk" parity run silently tested another path. It now uses the engine's chunk.
- **Benchmark artifacts.** GPU clock ramp: the first kernel-bench numbers were 2–3× off until a
  warm-up pass was added (dev33). Thermal state: the same binary measured 64.7–71 tok/s at
  different hours of one night, and back-to-back prefill runs throttled to a third of the speed
  (dev24): only cooled, alternated, same-session A/B numbers are compared.
- **Page cache state.** 4 GiB-cache numbers depend on whether the GGUF is still cached: after
  runs that allocate 22–29 GiB of expert slots, the first 4 GiB run read from SSD (IQ3_XXS 8192
  tokens: 169 vs ~600 tok/s). `bench_m4.sh` warms up before 4 GiB prefill runs.
- **Ad-hoc parity token lists (dev39).** `redlite-engine parity --tokens 9707,11,1879,0,785,12884,13,151645,198
  --cache-mib 2048` fails at position 7 with a 2-id router mismatch and ~1e-5 logit errors, identically with the
  dev37 engine: a router near-tie on that sequence. Use the regression token lists.
- **`redlite-engine prefill` on long IQ3_XXS sequences (dev39)** reports `BATCHED PREFILL PARITY: NO` at 1100
  tokens (worst 0.027, 0 router mismatches, same argmax; dev37: 0.040). Its bound is sized for short sequences;
  the long-context check against llama.cpp is the gate.
- **Shared GPU (dev39).** With other applications using the GPU, the same binary measured 30–45 tok/s decode and
  335 tok/s prefill (instead of ~85 and ~800). Pairs run in such a window are excluded.
- **A stale binary in a release benchmark (0.4.1).** After reverting the dev40 kernels in the source, `.deps/redmetal`
  was not rebuilt, and the first 0.4.1 table was measured on the experimental build (IQ2_XXS prefill 854.3 / 858.3
  tok/s instead of 0.4.0's 891.9 / 926.9). The table was re-measured after `rm -rf .deps/redmetal` and a clean build.
  Rule: rebuild from a clean tree before any benchmark that goes into a record.
- **Battery power (dev47).** On battery at 6 % the same binary decoded at 32 tok/s instead of ~81 and a
  33.5K-token prompt took 17 minutes; every measurement of that window was discarded. `pmset -g batt` before
  benchmarks.
- **The token-by-token llama.cpp oracle at long positions (dev47).** `redlite-ref-llama logits` dumps every
  position one decode at a time: 16K positions took about 2 hours, 32K would take about 5 and 60K 9. The
  32K / 60K comparisons were not run.
- **The llama.cpp oracle on 24 GiB (dev47).** `redlite-ref-llama` puts the whole 18 GiB model on Metal and fails
  with `kIOGPUCommandBufferCallbackErrorOutOfMemory` on the M4 Pro. Correctness there is shown by bit-identity
  with the M4 Max's native outputs.
- **Command Line Tools with an SDK newer than their linker (dev47).** On the M4 Pro (CLT 26.6, ld-1267) the
  MacOSX27 SDK's `.tbd` files read as "unknown architecture arm64e.x1"; `REDLITE_SDK` points the builds at
  MacOSX26.5.
- **Chunk-parallel DeltaNet prefill (dev44): not built.** Measured ceiling: the recurrence is at most 6.7 % of an
  8387-token prefill, so the published 1.3–1.45× would give about 2 %.
- **Float16 KV cache (dev53): built, measured, not kept.** Every Metal attention kernel was switched to float16 storage
  (`attn_fa_b` with `simdgroup_half8x8` K/V tiles, mixed-precision multiply-accumulate), and the CPU oracle rounded K/V
  to float16 (identical to the hardware conversion on 4.3 M bit patterns). Model-free self-test, `quick_parity.sh`
  IQ2_XXS and the 4K/8K/16K comparisons with llama.cpp passed. The median KL vs llama.cpp was slightly better
  (16K: 6.9e-9 vs 9.0e-9); single-logit outliers moved (16K: 9.66 vs 6.21, at positions with KL ~1e-7).
  - **Gain:** half the KV memory (64K context: footprint 21,567 → 20,030 MiB on the M4 Max). On the M4 Pro 24 GiB
    with every expert resident, MTP + a 32K context fit only with float16 (20.4 GiB; float32 ran out of GPU memory).
    But MTP there decoded 32.6 tok/s against 37.2 without it, and float32 without MTP already fit (19.9 GiB).
  - **No speed gain:** M4 Max 33.5K-token prompt, decode 56.1 / 56.8 vs 54.5 / 57.4 tok/s; prefill 465* / 620 vs
    566 / 587 tok/s (*disturbed run).
  - **Gates failed:**
    - `engine.parity.steered`: 2 router id mismatches CPU vs Metal; logits 1.5e-4 vs 5.7e-6. The unsteered parity
      passed but its logits diff rose from ~1.5e-5 to 1.0e-4.
    - IQ3_XXS: `prefill.parity.96` (6 router mismatches), and `logits.long_context_vs_llama` /
      `long_context_full_residency` (argmax disagreement; KL 2.9e-3 within its bound).
  - **Why:** CPU (double) and Metal (float) compute nearly equal K/V values. Float16 storage turns a tiny difference
    that straddles a rounding boundary into one float16 step (~1e-3 relative). Next to the router near-ties of these
    fixtures, that flips expert choices. A CPU/Metal router divergence is a hard failure, and the gain is memory
    alone, so it was reverted.
- **The Qwen API as a greedy reference (dev48).** `temperature: 0` alone gave a different text in one run of
  three; `top_k: 1` is needed. Its logprobs are misaligned: the chosen token was missing from its own top 5 at
  23 of 30 positions. Only text is compared.
- **A first single run overstated a gain (dev49).** The vectorized expert decode measured −10 % expert time in one
  run against an earlier baseline run (4.40 → 3.94 s); alternated pairs gave −3.4 % (4.105 → 3.968 s). The
  baseline had been measured in a hotter state. Only alternated pairs are reported.
- **Removing the multiplications to bound a kernel (dev49).** With the simdgroup MACs deleted, the expert time
  fell to 266 ms because the compiler also dropped the now-unused weight decode. Only the "decode replaced by
  constants" variant (2.45 s of 4.40 s) is a valid bound.
- **Steering doses (dev52).** A difference-of-means vector at strength 1 over 16 layers, or 0.6+ over 8 layers,
  breaks the text into repeated tokens: the vector (|v| 4.35) is added at every steered layer, against a residual
  norm of about 10. Usable doses were 0.2–0.5 over 8–12 layers.
- **Two GPU jobs at once (dev54).** An API comparison at full residency (17 GiB) started while llama-perplexity held
  another 19 GB file on the GPU. Request 8 failed with `kIOGPUCommandBufferCallbackErrorOutOfMemory`. GPU-heavy runs
  are chained, never overlapped.
- **The pinned llama.cpp's IQ2_XXS recipe is not Bartowski's (dev54).** It makes IQ2_XXS experts (not runnable in the
  engine) and Q4_K attention. Custom mixes copy every tensor type from Bartowski's file
  (`scripts/dev/quant_mix.py --like`).
- **Expert mixes that did not help (dev54).** IQ2_XS down projections on every layer with IQ1_M gate/up: +3 % size
  and perplexity 16.423 vs 16.370 (t = +1.13), and the engine cannot run it (type word 0x111d). Keeping layers 0–2
  precise (E3b): no measurable gain (t = −1.28).
- **Kernel panics in the GPU driver (2026-10-04, M4 Max 48 GiB, macOS 27.0.1).**
  - **What happened.** At 01:50:34, during `regress_m4.sh` (check `engine.parity.gpu_routed`: every expert resident,
    ~16 GB on the GPU), macOS panicked: "Kernel data abort" at address 0x10 inside `com.apple.iokit.IOGPUFamily`
    (offset 0x2a31c, reached from 0xabd0), in a system call of `redlite-engine`. Its second thread was in the kernel
    outside the driver. A user process cannot dereference a kernel null pointer, so this is a driver bug that our
    workload reached.
  - **Not reproducible after a reboot.** The same check passed 5 times in a row, and the whole regression passed
    52/0/0 in the same order.
  - **State at the time (not proven to matter):** 3 days of uptime with dozens of 17–29 GiB GPU load/unload
    cycles, swap in use, and a GPU out-of-memory error four hours earlier (two overlapped GPU jobs, dev54).
  - **It happened again at 12:37,** 5 hours after a fresh boot, in `redlite-server` during `server_check.py`
    (1.6 GB resident; `llama-quantize` and the local CI were running at the same time).
  - **Same signature:** the same driver offsets (0xabd0 → 0x2a31c), the same null address, and kernel stacks
    identical frame by frame. In both, two threads of our process were in the kernel: ours at default priority,
    in the driver, and a priority-46 thread outside it.
  - **macOS 27.0.1** (build 26A434) was installed on that Mac on 2026-09-30. The same checks had run hundreds of
    times on macOS 26 without a panic. The M4 Pro (macOS 26.7) has never panicked. A driver regression in 27.0.1
    is the likely cause. Not proven: the kernel has no symbols, and the bug does not reproduce on demand.
  - **Practice.**
    - Never overlap GPU-heavy jobs.
    - On macOS 27.0.1, run long Metal gates one at a time, and prefer a Mac on macOS 26 when available.
    - Filed with Apple as FB25130929 (2026-10-10), with
      `/Library/Logs/DiagnosticReports/panic-full-2026-10-04-113143.0002.panic`,
      `panic-full-2026-10-04-123737.0002.panic` and a sysdiagnose.
    - Issue #80: a MacBook Pro M5 16 GB on 27.0.1 (26A434) panicked with the same IOGPUFamily offset during a
      ~26.5K-token prefill at a 32K context (Red Lite 0.9.3); its 4K-context runs on 0.9.4 did not panic.
- **zsh word splitting** broke two benchmark loops (`set -- $var` does not split in zsh); the
  measurement scripts run under `bash`.

- **Agent checks that depend on the machine (dev63).** On the M4 Pro 24 GiB the repository suite of
  `agent_eval.py` never passed more than 2 of 4 tasks per run (4/12, 6/12, 3/12 for three sampling settings), against
  10/12 for the same model file on the M4 Max. Two tests in `tests/test_native_defaults.py` patched the RAM but read
  the machine's real GPU limit, raised to 21,741 MiB there, so they failed in a clean copy of the repository. The
  `fix_planner` and `long_session` checks run them, so those tasks could not pass, and long `fix_planner` sessions
  (150 and 321 requests) were partly the model trying to fix failures it had not caused. Found by running the suite
  in a clean `git archive` copy on the M4 Pro; pi's version (1.0.2 against 0.84.4) was ruled out first. The tests now
  patch `gpu_wired_limit_mib`. Lesson: before reading an agent pass rate, run the task checks on an untouched copy
  on the same machine.

- **A 25 W charger on the M4 Max (dev65).** Under GPU load the battery fell from 80 % to 7 % in one night, and
  macOS slowed the Mac: 256K-token decode measured 5.0 tok/s instead of 16.0, ingestion 44.9 tok/s instead of 182.
  A decode bench without the prefill disagreed, which led to the cause (`pmset -g batt`, `system_profiler
  SPPowerDataType`). Check the charger's wattage before long runs; the scripts now pause below 30 % battery.
- **A 48 W charger on the M4 Max (dev86).** The same trap with a stronger charger: during the xhard runs of
  2026-12-19 the battery fell from 80 % to 7 % by 11:03 while `pmset` said AC power. The per-task decode rates of
  those runs fall into two levels, about 60 to 79 tok/s at mostly 10 to 17 W of mean GPU power and about 91 to 103
  tok/s at mostly 23 to 38 W, and every task after the swap to a 100 W charger is at the upper one. No power state
  was logged per task, so the cause is not proven; the wall time and GPU energy of those runs were not used to
  compare files (`docs/REDLITE_DEV86_SUBAGENT.md`, section 8). The run script then waited for 45 % battery below 40 %.
- **llama.cpp's batched path as the oracle (dev65).** To make the long-context comparison faster, the oracle first
  decoded the prefix in batches of 256. It then disagreed with its own token-by-token output already at 1,200 ids
  (KL 0.094, top token different), so it was not a reference. Decoding the prefix token by token with nothing
  captured (`--prefix-batch 1`) is byte-identical to the full oracle and still fast enough (13 minutes at 32K).
- **A decode attention kernel with one simdgroup per position (dev65).** Coalesced key reads made it 6–7 % faster
  in `kernel-bench` with one shared KV buffer, but 34 % slower at 256K with distinct buffers per layer, as the
  engine has them. Not kept.
- **`redlite-engine tokenize --text` truncated to 16,384 ids silently**, which turned a "64K" test prompt into 32K.
  It now warns.

- **Prefill attention shared across the 8 query heads of a KV head (dev66).** A kernel with threadgroups of
  (KV head, 4 tokens), 32 rows per key/value block instead of `attn_fa_b2`'s 16, Q read from device memory. Results
  were byte-identical (the 1/16 scale is exact), but the attention part of a 32K prefill (CF2, M4 Max, on AC) took
  22.4 s against 17.0 s, and 35 s once the four P tiles were held in registers to load each V tile once. The premise
  was wrong: `attn_fa_b2` already runs about 6 TFLOPS at 32K, so it is limited by the matrix units, not by key/value
  reads, and the larger per-thread state only cost occupancy. Not kept.
- **Two agent suites on one server (dev67, a trap).** A remote start that seemed to fail had started; the second
  start ran a second copy of the hard suite against the same `redlite-server`. The two pi sessions alternated, so no
  request extended the held prompt: 0 % prefix reuse instead of 93 %, every turn re-read 15K tokens (80 s on the
  M4 Pro), 16 of 18 tasks hit the time limit, 1 / 18 passed. Each result line appeared twice in the log. The run was
  discarded and repeated alone (11 / 18). Check `pgrep -f` for a single suite, and the server log's `cached` counts.
- **Decode attention variants that did not add to the kept change (dev66).** In `attn_gqa_split_g`, two threads per
  key row with interleaved reads in the score pass (all 256 threads busy instead of 128): −2 to −4 % alone, nothing
  once the value pass had four loads in flight, and it changes the summation order, so it was dropped. Eight value
  loads in flight instead of four: the same time at 32K–256K (34.9 vs 34.9 ms at 256K). The value pass, not the
  score pass, was the limit.
- **Prefill attention without the 16 KiB Q staging (dev66).** `attn_fa_b2` reading Q straight from device memory
  (threadgroup memory 18.6 → 2.6 KiB, for more threadgroups per core), output stored straight to the result buffer.
  Byte-identical, but slower at 32K: attention 19.9 / 18.7 s against 16.5 / 17.5 s (alternated, on AC). Occupancy is not
  the limit either; Q from threadgroup memory is cheaper than from device memory. Not kept.

- **Prefill attention on 8 simdgroups (dev71).** `attn_fa_b2` with 256 threads: each simdgroup one 8×8 S tile, two
  softmax rows and 32 of the 256 output dimensions, so half the accumulators per thread. Bit-identical, but the
  attention of a 32K prefill took 18.5 / 24.3 s against 16.5 / 17.3 s (alternated, CF2, M4 Max). Not kept.
- **The 3-bit Coder for agents on 48 GiB (dev71).** Bartowski's IQ3_XXS with prompt lookup at 64K: 15 / 18 tasks in 49
  minutes, decode 13–14 % slower than CF2 at the same context. CF2 with lookup passed 18 and 15 / 18 in two sets, so
  this suite sees no quality gain for the larger file.
- **Expert-kernel tuning from the Xcode profile (dev73).** The profile of `redmetal_topk_gateup_mm` showed 178
  registers and 21 % occupancy, bound by instruction throughput (72 %), with 34.5 % of the instructions integer
  (weight decoding).
  - **One accumulator per product** (instead of four partial sums combined exactly): +1 %, within spread.
  - **The same with 32-pair tiles:** no spill any more, but 4 % slower, because partial tiles waste matrix work.

  Registers and tiles are not what limits these kernels; the instruction count per decoded weight is. Not kept.
- **The IQ1_M / IQ2_XS block scale decoded once per block (dev73).** Each thread of the expert matrix kernels rebuilds
  the block scale (four 16-bit loads and bit shuffling for IQ1_M) for every group of 8 weights, 8 times in a row per
  block. Caching it per block was bit-identical, but 3 % slower (23.2 against 22.5 ms on an IQ1_M layer, three
  alternated pairs): the added branches cost more than the decode they saved. Not kept.
- **Several drafted tokens per verify, simulated first (dev71): not built.** A K-row verify would mean K-row versions
  of every decode kernel (bit-identical to one row), the DeltaNet state saved after each row, and the experts of
  every row. It was simulated on real traffic before any of that: 643 server requests of the hard agent suite
  (122K answer tokens, `RL_SERVER_TRACE`, `scripts/dev/lookup_sim.py`).
  - **Cost model:** a pass of R rows costs 1 + c (R − 1) plain steps; the 2-row verify measured c = 0.35.
  - **The model matches the real run:** with one draft (K = 1, what 0.9.0 does) it gives 1.30 tokens per unit of
    cost, in line with the +15–25 % measured.
  - **Fixed K:** 1.40× at K = 2 and 1.43× at K = 4, then 1.28× at K = 8, because a wrong draft mid-chain wastes the
    rows after it.
  - **Adaptive K** (double while every draft is accepted, back to 1 on a miss): 1.49× at up to 8 drafts against 1.30×.
  - **The limit:** each extra row brings its own ten experts, so c cannot drop much below about 0.3. At c = 0.5 the
    best policy gives 1.24× against 1.19×.
  - **Verdict:** at most +5–14 % on decode, about half of an agent's time (+3–7 % overall), for a rewrite of the decode
    path.

- **The DeltaNet convolution shift made in place for every caller (dev74).** Plain decode shifts `conv_state` itself
  and skips the copy back. The 2-row verify and the paired-slot step call the same mid-layer emitter but copy
  `next_conv` into `conv_state` afterwards, so they wrote a stale window over the shifted one. `verify-check` passed
  (the verify uses its own 2-row kernel), `engine.pair` and `server.parallel_greedy` failed in the regression. The
  in-place shift is now a parameter that only plain decode sets.

- **The polyglot harness dropped bare code blocks (dev85).** The model often answers an Exercism exercise with a
  fenced block and no file name before it, or with the name in backticks or bold. The first parser of
  `scripts/dev/polyglot_eval.py` wrote only blocks preceded by a plain file name, so CF2 passed almost nothing on the
  first try. That run was discarded; a single unnamed block now goes to the only solution file, and
  `tests/test_polyglot_eval.py` covers the formats.

- **A loop guard that counts repeated runs of words (dev86): it stopped a run that was working.** `redlite
  delegate` first stopped a run when any run of 12 words occurred 6 times in the last 20,000 characters of the
  reasoning. On the M4 Max, xhard r1 with ISTA-DASLab's IQ3_XXS: in `refactor_split` the model drafted the code in
  its reasoning and wrote the same argument check 8 times in 70,000 characters; the run was stopped at 6 of 32
  hidden tests. Over the 47 kept reasoning blocks of 4000 characters or more this was the rule's only stop, and
  blocks of runs that passed reach 4 and 5 repeats. Two `config_parser` stops (0 of 75 each) left no log. The guard
  now wants 6 copies of one passage back to back: it fires on none of the 47 blocks, and no real loop was recorded
  to test it on.

- **The Qwen4 Metal prefill read expert slabs that were not resident (dev86): wrong from the second chunk on.** The
  first real-model run of `scripts/dev/qwen4_metal_check.sh` (M4 Max, ISTA-DASLab IQ3_S, 4096 MiB expert cache)
  passed token-by-token decode and a prompt in one chunk, and failed with chunks of 16: from the first token of the
  second chunk the streams differed by 0.1 to 5 relative, 1750 expert-set mismatches over 64 tokens. A 20-token run
  with no eviction showed it too, with layers 0 to 4 right and layer 5 wrong. The batched expert encoder of
  `redmetal_topk.m` calls `useResource` on the slabs of a plan only when the plan spans at most three of them;
  beyond that it counts on the pool's residency set being attached to the queue (macOS 15+). `redmetal_engine.m`
  attaches it; the Qwen4 backend, with a queue of its own, did not. In a second chunk a layer's plan mixes hits in
  older slabs with misses loaded into a slab created just then, and that slab, never made resident, was read as
  zeros. Fixed by the same attachment in `rl_qwen4_metal_open`. The model-free test had chunks of every size and
  passed, because its fixture (8 experts per layer) never had a plan over more than three slabs; with 64 experts it
  had such plans and still passed, because every slab had been made resident by an earlier decode encoder. Its new
  case, a fresh backend with one-token chunks and then one chunk of 24 tokens, failed at layer 5 (2.5e-01) before
  the fix. Slabs that some earlier command buffer made resident can read correctly without being resident: a test
  of residency needs a slab first touched by the encoder under test.

- **The routed-expert size as the Qwen4 Metal cache for full residency (dev86): too small.** ISTA-DASLab's IQ3_S
  has 12.22 GiB of routed experts, but a 13312 MiB cache held 7888 slots and evicted (12935 loads in a 1745-token
  run on the M4 Max). The file's layers have no slot class that holds 576 slots, so the pool falls back to uniform
  slots of the largest triplet in the file, 1.69 MiB: that is the MTP block's (`blk.40`, which the Metal decode did
  not run before stage B of the MTP work), not the trunk's 1.29 MiB.
  10240 trunk experts then need about 16.9 GiB: 17408 MiB gave 10315 slots and no eviction.

- **The Qwen4 MTP block one past the layer table (dev86, found in review): an out-of-bounds write from a file.** Stage
  A stored the MTP block at `layers[n_layer]` of a `layers[RL_QWEN4_MAX_LAYERS]` table, and the open check let 64
  trunk layers plus the block through; the table now has `RL_QWEN4_MAX_LAYERS + 1` entries, and the offline test's
  64-layer fixture with an MTP block (UBSan: index 64 out of bounds before the fix) opens and steps under `make sanitize`.

- **llama.cpp's own MTP input product on ISTA-DASLab's IQ3_S (dev86): not an exact oracle.** The block's `eh_proj`
  (Q4_K, 4096 values to 2048, one column per residual stream) runs through llama.cpp's Metal `mul_mv_ext` kernel for
  4 columns, which is 0.3 to 1 % off float32-exact math (first output values, native against llama.cpp: 0.05282448
  and -0.10908027 against 0.053316 and -0.110338; the native product matches ggml's own dequantization, and on
  UD-Q4_K_XL, whose `eh_proj` is Q5_K, the two agree to 1.0e-6). Downstream that was enough for 3 (document) and 2
  (chat) MTP expert-set mismatches and logits off by up to 0.19. `parity --mtp-eh-ref` starts the native block from
  llama.cpp's `eh_proj` output: then logits 1.6e-05, every set equal. `qwen4_parity.sh` passes `--mtp-eh-ref` on
  every file.
- **The Qwen4 MTP block on the GPU-routed decode needs its experts resident too (dev86).** With GPU routing the
  routed-expert table covers the MTP block as a 41st layer: 10496 slots on ISTA-DASLab's IQ3_S. 17408 MiB holds
  10315, so at the cache the trunk needs the backend opens without the block (`metal-parity --mtp` and
  `--mtp-measure` refuse); 18432 MiB holds 10922. Loading the block's experts on demand would evict trunk experts
  that the routed decode reads without the LRU knowing.
- **`q4_hc_lo` and a hyper-connection matrix without write weights (dev86).** The kernel split each token's `lo` row
  at `rank + hc` entries, but the output head's `down` matrix has `rank` rows only (no write weights). With one token
  the index never passes `rank`, so every check before the MTP verify pass was blind to it; with two rows the second
  read the first's tail (row 1 logits 0.13 off on the fixture, residual exact). It now takes the matrix's row count.

- **Prefix reuse alone does not help a Qwen4 conversation (dev86).** Qwen4's template drops the previous turn's
  thinking from history, so the next prompt does not extend the ids the server holds (prompt plus sampled answer) and
  `rl_prefix_reuse` falls back to a cold prefill. `redlite-qwen4-server` keeps a mark of the recurrent state after
  each prompt and rewinds to it. The mark is the last prompt only: in the first `qwen4_server_check.py` order (a
  branch from turn 1 sent after an unrelated request) the branch reused 0 ids, because the unrelated request had
  moved the mark. The check now sends the branch right after turn 1 (34 of 65 reused); one mark per conversation is
  open.
- **Batched prefill and single steps are not bit-identical in Qwen4's Metal backend (dev86).** The first rewind test
  compared prefill-to-13 plus a step against stepping one token at a time and failed at the first logit. The two
  paths sum in different orders. The test now compares the rewind against the same calls without the detour (prefill
  to the mark, a step, prefill of the rest), which is what the server does.
- **Timing one short prefill chunk in a fresh process measures the start-up (dev87).** `redlite-qwen4 generate` on a
  29-token prompt took 0.37, 0.77 and 1.32 s for the same chunk (wall 1.31 s in a profile whose GPU stages summed to
  0.25 s). Short chunks are measured by reading a long prompt with `--batch` at that size
  ([DEV87 prompt](REDLITE_DEV87_PROMPT.md)).
- **The DeltaNet convolution with its window in registers was not built (dev87).** It was on the list after the study
  of antirez/ds4. A throwaway build with `q4_dn_conv` skipped measured its whole cost first: 37.3 ms of the 1710 ms of
  GPU time of a 2048-token chunk (2.2 %), 899 against 926 tok/s on a 9,744-token prompt with the kernel doing nothing.
  A perfect rewrite could barely reach the 2 % bar, so the time went to the block scores instead (+3.2 % at
  19,466 tokens, [DEV87 prompt](REDLITE_DEV87_PROMPT.md)).
- **The four-row DeltaNet kernel written to keep every row's order of sums is still not bit-identical (dev87).**
  `q4_dn_state_r4` keeps the values per lane, the order of each loop over them and the order of the `simd_sum`s of
  `q4_dn_state_sg`; under Metal's fast math the logits still differ (model-free: worst 1.176e-05 of the largest value
  at state size 64, max abs 6.723e-05; 6.553e-06 at 128, max abs 4.959e-05). Unrolling by macro, so that each row's
  statements are textually those of the one-row kernel, did not help (1.886e-05, max abs 1.116e-04 at 64). Kept, as the
  default, for its prompt speed, with a bound in place of `memcmp` ([DEV87 prompt](REDLITE_DEV87_PROMPT.md)).
- **A function constant on a row kernel changes its arithmetic even when the code it guards is dead (dev86).** The first depth-2 build gave the two-row verify kernels (`q4v_*`) a third vector behind `[[function_constant]]`, specialized to false for two rows. The depth-1 verify then failed the model-free test: row 0 differed from a single step (logits 1.1e-05, residual 4.5e-06). The compiler shares the dequantization between the dots differently once a third helper call exists. The three-row products are separate `q4v3_*` kernels, and the two-row ones are unchanged. For Q5_K even a separate three-row kernel differed (row 0, logits 8.3e-06), with the third dot in the same loop or in a loop of its own. Its three-row products run the two-row kernel plus a step's kernel for the third row.
- **llama.cpp's renderer goes through nlohmann JSON (dev86).** Rendering Qwen4 tool-call arguments with the Qwen3
  server's number printer gave different ids from llama.cpp for `1E5` (llama.cpp: `100000.0`), `1e20` (`1e+20`),
  `0.000012` (`1.2e-05`) and `-0` (`0`). The Qwen4 path prints numbers as nlohmann does; the Qwen3 path is unchanged.
- **Renaming Xcode.app does not hide it from Homebrew (dev88 F3, trap).** The bottle workflow's pour test removes the
  Command Line Tools and renamed `/Applications/Xcode*.app`; `brew config` then said `CLT: N/A` but
  `Xcode: 26.3 => /Applications/Xcode_26.3.off/Contents/Developer` on the three hosted images (run 51725093597,
  2026-12-25): Homebrew asks Spotlight for the bundle id. Moving the bundles into a `.noindex` folder, turning indexing
  off and waiting until `mdfind` finds nothing gives `Xcode: N/A` (run 51736174707: the three pours pass).
- **A `tests` package in the user site-packages hides the repository's `tests/` (dev88 F1, trap).** On the development
  Mac `python3 -m unittest tests.NAME` cannot import any test module; `PYTHONNOUSERSITE=1` does, and `make test` uses
  discover and is not affected.
- Keeping the stream alive during a tool call by calling `sse_ping` from the capture branch alone is wrong: text writes
  did not update `last_ms`, so a ping goes out at the start of every call that follows more than `ping_ms` of text
  (1 ping instead of none in `test_no_ping_when_text_went_out_less_than_ping_ms_ago`, scratch build, 2026-12-25).
  Every byte sent now updates it, in `sse_send`.
- A shell block meant to be pasted must have no inline comments: interactive zsh, the macOS default, does not treat `#`
  as a comment, and the Claude Code recipe's first block set no variable there (an apostrophe in a comment left a quote
  open; `zsh -f -i`, 2026-12-25).
- **A test that expects no ping assumes a fast machine (dev88, trap).**
  `test_no_ping_when_text_went_out_less_than_ping_ms_ago` let a tool call of about 0.6 s be written under a ping
  interval of 2 s. On GitHub's macOS runner the server tests of `make sanitize` took 225 s (about 60 s on the M4 Max),
  the call took over 2 s and one ping went out (2026-12-25). The interval is now ten times the call. A test whose
  pass depends on something finishing within a time needs that margin there; tests that expect at least N pings get
  more of them on a slow machine and are safe.
- **A client that stops reading costs two write timeouts on Linux, one on macOS (dev88, trap).** The server drops such
  a client when a `send` with `SO_SNDTIMEO` gives up. Linux returns the part of the bytes that went out when the
  timeout runs out, so `send_all` sends the rest and waits a whole timeout again; macOS waits before it sends any byte
  of a small event and fails once. `test_a_client_that_stops_reading_is_dropped` (`--write-timeout 3`) allowed 5.5 s
  and took 6.6 s on GitHub's Linux runner with the ASan build (2026-12-25, the branch's first run there: every earlier
  run was on the M4 Max). The test now allows two timeouts; the servers run on macOS only, so the code is unchanged.
  A send that sees the stop flag and counts its own idle time would end both this and the Ctrl-C wait of
  `docs/ROADMAP.md`.
- **A test's `http.server.HTTPServer` binds slowly on GitHub's macOS runner (dev88, trap).** `HTTPServer.server_bind()`
  calls `socket.getfqdn()` on the address it binds, a reverse lookup of 127.0.0.1 that takes 9 ms on the development
  Mac (M4 Max). On GitHub's macOS runner the fake engine of `tests/test_xhard_run.py` was not answering within that
  test's 30 s deadline: `main`'s macOS job failed on it at 1fc2525 (at 8d3d53c, where the tests arrived, no runner took
  the job), and `make test` took 411 s there for 351 tests, against 177 s for the 291 tests of f62779c. With the fake
  servers bound without the lookup (`tests/quick_http.py`; a plain `socketserver.TCPServer` for the fake that is a
  process of its own) the same 351 tests took 188 s on that runner and the deadline held (2026-12-25, run
  51778829570). Only the totals were measured there, not one lookup. Two pull requests had been merged on the Linux
  check alone: after a merge, read `main`'s run.
- **A footprint difference from before a process's first command buffer (dev88, trap).** It holds 161 MiB that Metal
  keeps after every buffer is released (M4 Max, macOS 27.3.1, 2026-12-25; the same at 256, 1024 and 2048 MiB). The
  plan's "given back" test, at most 5 % of three 1024 MiB buffers (154 MiB), reads it as not given back.
- **A count of log lines anchored at the start of the line (dev88, trap)** missed 5 of 8: standard output, buffered, and
  standard error went to one file, so a line of the second started in the middle of one of the first (M4 Max,
  2026-12-25).
- **Speed measured on a GPU that macOS's thermal manager held back (dev88, trap; why the fans stayed off is not
  found).** From 12:23 on 2026-12-25 every GPU job on the M4 Max 48 GiB (macOS 27.3.1) ran at a third to a half of its
  speed: plain Qwen4 decode 20 to 45 tok/s against about 74, a token's command buffer 44.7 ms of GPU time against
  about 12, GPU power 3.4 to 7.6 W against 38 to 40. A whole afternoon of timings (chain C's speed pairs, the
  real-client times) was taken before anyone read the GPU's state, and eleven hours passed before the mechanism was
  read off the system's own counters. IOReport's group "GPU Stats", during a load: the GPU sat in P1 and P2 of 15
  states while its boost controller asked for P10; the power zone was `SLOWCLTM` (the slow loop of the thermal
  manager), the peak-power target stayed at 100 % and every throttle counter at 0. The kernel logs a thermal power
  budget (`setDetailedThermalPowerBudget`): 10 to 14 W, once a second, all that afternoon; under the same load the
  evening before it went 76, 88, 102, 255 W in steps and back, which reads like the fans coming up. Both fans read 0
  rpm with a target of 0 in every sample of the night, also under thirteen busy threads for 90 s (the cores stayed
  near 70 C) and through six minutes of a fixed GPU job that took the airflow sensors from 28 to 49 C and the GPU to
  72 C. Room 21 C. The CPU was not shown to be held back: read the next night on the rested machine (IOReport, "CPU
  Stats"), one busy thread reached the top state (V19P0) and ten sat at V13 to V14 of 20, which may be the normal
  level with every core busy; there is no baseline from a healthy day. What rest does: with the machine idle (1.2 to
  1.9 W) the budget stopped moving after five minutes, at 18 W, and the sensors fell from 45 to 27 C in 35 minutes; a
  load then ran at P15 for 0.3 s and was taken to about P7 (16.75 ms per fixed job against 23 to 35 when hot), and
  after two to three minutes lower: so not even a short measurement is clean. It began at 12:23:15 (the thermal
  daemon's first level change in the log) while a heavy GPU job ran in a wake that a notification, not the owner, had
  caused: the Mac had idle-slept at 04:04, because nothing held a sleep assertion between jobs, and went through 48
  sleeps and 43 dark wakes by 12:30. Fourteen seconds later the system went back to a dark wake with the job still
  running, slept, and was woken by the owner at 12:27:19; the state survived that. The assertion each job held did not
  help: `caffeinate -s` counts only on AC power, and this Mac's charger drops to battery for seconds many times an
  hour. Whether the fans turned in that notification wake is not known. A restart cleared it (2026-12-26, 10:03, after
  almost 22 hours; a night of rest had not): thirteen minutes later the same fixed job ran at P15 for all of its 30 s,
  11.59 ms each against 16.34 two hours before, with no power zone and the fans asked to turn (targets 1350 and 1458
  rpm). Not found: why the fans were not asked to turn in that state, and whether a sleep and wake by the owner would
  have cleared it too. Ruled out by test: page cache and memory pressure, display on or off, task policy, Screen
  Sharing, the lid, low power mode, the 100 W adapter, the peak-power manager. What stays: `scripts/dev/gpu_clamp.sh`
  reads those counters during a fixed GPU job of ten seconds (held back: more than one state below what the boost
  controller asked) and `bench_m4.sh` and `xhard_run.sh` run it first; a speed that is off by more than a tenth is
  checked against the GPU's state before the code; one sleep assertion (`caffeinate -is`; `-i` holds on battery too)
  is held from the start of a session of jobs, before the first idle sleep. An earlier line of this file ("that run's
  GPU was slow", dev87) and the `--cool 90` of `bench_m4.sh` (dense GPU time times three after four runs, 2026-09-30)
  are probably the same manager at work.
- **A job limit four minutes above the job's own time (dev88, trap).** The hosted macOS job runs
  `scripts/dev/local_ci.sh` and, on `main`, packages the release. On GitHub's `macos-latest` runner the script took 56
  minutes at 55ebca0 (`make native` 30, `make sanitize` 19, `make test` 7; run 51897883563, 2026-12-26) and the whole
  job 50 to 58 minutes in three runs of that day, under a limit of 60. Three more, of two pull requests without native
  changes, were cancelled at the limit in the middle of the script (run 51898104845 twice, run 51898341926). GitHub
  shows such a job as cancelled, the word it uses for a job no runner took, and the script that waited for them
  reran one without looking at which step had stopped. The limit is 90 minutes now. Where the time goes was
  measured two pull requests later (122, the same day): the Qwen4 Metal test runs its suite of about 25 checks
  eight times (three runs in `make native` and one under the sanitizers, each in two K/V precisions), and a suite
  takes about five minutes on GitHub's GPU against 16 s on the M4 Max, spread over all its checks. On a pull
  request the hosted job now does only the default run (`REDLITE_QWEN4_METAL_RUNS=default`); a push to `main` and
  every local build still do all three.
- **A silence in a piped log belongs to the whole buffer, not to the line after it (2026-12-26).** With every line of
  `local_ci.sh` stamped, the hosted macOS job showed eight silences of 281 to 333 s, each before "redlite-qwen4 Metal
  block choice test: OK", and that check was taken for the slow one. The test wrote to a pipe through stdio's buffer:
  every line of a suite came out together at its end, and the first one got the suite's whole time. On the M4 Max,
  through a pseudo-terminal, a suite takes 16.3 s in some 25 checks: block choice 0.1 s, long context 2.6 s, none of
  the others above 1.7 s. The test now sets stdout to line buffering. Which checks are slow on the hosted runner's
  paravirtual GPU is still not known: its next run says so. `redlite-engine kernel-selftest` still prints its report
  in one piece at the end, so the silence before "rows/rows2 vs CPU row dot" is that whole self-test.
- **`RL_QWEN4_LONG_TEST=4100` fails, and nothing is wrong (2026-12-26).** From 4096 on the test expects block scores
  sized for 16384 positions, and a context of 4180 caps them (8,568,832 bytes). 2100 and 16500 pass. Not changed.
- **The GPU job lock was lost twice in a day (dev88; the cause of the first loss is not established).** On the Apple
  M4 Max 48 GiB (macOS 27.3.1) on 2026-12-26 a job ran while the owner file of `scripts/dev/gpu_job.sh` named another
  one (one job's owner line at 14:36:05, another's at 14:36:23), and at 14:53 a job ran with no lock directory at all.
  The script kept no record, so what took the first lock away cannot be said. An agent had also repaired the lock by
  hand, which the lock's rules now forbid. Three weaknesses could be shown in the script. A signal went only to the
  job's first process: when that was a shell its children lived on while the lock was released (`bash -c 'sleep 41;
  echo never' &` and `kill -TERM $!`: the bash is gone, its sleep survives with parent 1). The exit of a job removed
  the lock directory whoever held it by then, so one loss became two. The check for a dead owner read the owner and
  removed the directory in two steps, and the lock could change hands between them (found by reading; the first two
  were reproduced). Now the job is a process group of its own and the lock stays until that group is empty; the holder
  is a file whose name carries its pid, and whoever cannot remove that file removes nothing; every take, release,
  take-over and loss is a line in `gpu.lock.log`. Checked on that Mac the same day with short shell jobs: three storms
  of 60 scripts with ten of them killed, no two jobs at once and the lock free at the end. A review the same
  day still found two ways to run two jobs at once. The script wrote the job's group into the lock after starting the
  job: killed in between, it left a job nobody could see (24 of 146 kills in the first 4 ms); now the job renames the
  lock's file itself before it starts, and does not start when it cannot. And two scripts that clear a lock without a
  holder at nearly the same moment could end up in one directory, after a stall of half a second and not of 45 s as
  this page said (shown with a slowed `mkdir`); now a script that finds another one's file next to its own steps back.
  The same 150 kills on the new script left no unseen job, and six more storms of 50 to 60 scripts no overlap.
  A second review, the same day on the same Mac, found three more faults. The check for a restart of the Mac, added
  after the first review, made a waiting script take a live job's lock when the disk was full: bash 3.2 keeps the text
  of a failed `echo` in its buffer, and the next `$(cat file)` returned it with the boot id, which then looked like
  another one (two jobs at once, 2 of 2 on a full 4 MB disk image). Now every write is done in a subshell, and only
  text shaped like an id counts as another boot. A script that could create its own file but not write to it waited
  for itself; now it removes the file. And a TERM in the first milliseconds around the start of the job was lost in 9
  of 150 tries, so the job ran to its end with the lock held; now the script looks twice a second instead of blocking
  in `wait`, and passes the signal on once the job has renamed the lock's file (160 of 160 stopped).
  A third review passed with small findings, fixed too: a lock path that ended in a slash put the log inside the lock
  directory, which then never went away, and a stopped job now gets a CONT with its TERM. The new script also respects
  a lock made by the old one while that script lives, because both versions ran side by side on the day of the change.
  Still open: a process that a job moves to a session of its own is not seen.

## Not reached, blocked or not attempted

- **A growing Qwen4 state as the default (dev88): two memory limits of a full context missed.** The state grows one
  buffer at a time (`RL_QWEN4_GROW=16384`, opt-in): with 128,421 tokens at context 131072 its footprint peaked at
  26.468 GiB against a limit of 26.4, and without `--mtp` 0.323 GiB above the whole context at open against a limit of
  0.1. The old K or V buffer (224 MiB) and the new one exist together during the last grow, and Metal gives a released
  buffer back late (M4 Max 48 GiB, ISTA IQ3_S, 2026-12-25; `docs/REDLITE_DEV88_MEMORY.md`).

- **Exact MTP speculation for Qwen4 on Metal (dev86, stage C): reached later the same day, short of llama.cpp.**
  The first plan was to run the pending token and the draft through the 1-row decode twice per round: two steps for
  at most two tokens, no gain by construction; and dispatching every decode product a second time right after the
  first took the step from 13.58 to 18.25 ms (profile 1, 64 tokens, ISTA IQ3_S): the weights do not come back from a
  cache. The two-row verify pass (67ff04a) gives 80.93 tok/s against 70.27 on the speed prompt and 73.41 against 70.03
  on prose (ISTA IQ3_S, M4 Max), where llama.cpp's depth 2 reaches 105.2 and 86.4: a pass costs 1.46 decode steps,
  6.1 ms more for the second row (eight other experts per layer 2.7 ms, the DeltaNet recurrence 1.3, the attention
  0.7), and there is no depth 2 yet ([DEV86 plan](REDLITE_DEV86_QWEN4_PLAN.md), section 7).

- **GitHub CI green (dev28): not reached, then removed (2026-10-03).** GitHub refused to start hosted jobs on
  this account ("recent account payments have failed or your spending limit needs to be increased"). The
  project does not pay for hosted runners. The same steps run locally with `scripts/dev/local_ci.sh`.
- **IQ3_XXS prefill vs llama.cpp:** 837 vs 861 tok/s at 1100 tokens with full residency (dev33). Re-measured
  2026-10-01 at 547539f on an idle machine: native 859.4 (3 runs), 871.1 / 876.7 / 872.5 / 875.4 / 874.8 / 872.4
  (A/B baselines), llama.cpp 878.8 (3 runs) on the same ids: about 0.6 % behind, inside run-to-run spread.
- **4 GiB-cache prefill on a 24 GiB Mac: measured in dev47.** 280.8 tok/s (1100 tokens) and 349.8 tok/s
  (8192 tokens) on the M4 Pro 24 GiB. The dev34 gain alone (3.3× fewer expert bytes loaded) was not isolated
  there.
- **Dense stage tools on the IQ3_XXS GGUF.** The dev11–dev17 per-stage parity tools only accept
  the IQ2_XXS dense layout; `regress_m4.sh` reports 13 SKIPs on the IQ3_XXS file.
- **IQ3_M on this Mac (dev36): runs, but is not worth it.** The file is supported since dev36
  (its Q4_K expert down projections got a decoder). Measured on the 48 GiB M4 Max:
  - Full residency (34944 MiB) does not hold: GPU-routed decode ran at 46.8 tok/s, then 6.0 tok/s
    on the next run, then failed with `kIOGPUCommandBufferCallbackErrorOutOfMemory` (footprint
    35.2 GiB). The planner's 75 % rule admitted it; the rule is now 70 %.
  - A 28 GiB cache gives 28.7 tok/s (97 % hits), against ~70 tok/s for IQ3_XXS with full residency.
  - Perplexity on the frozen corpus is 14.05 ± 0.26 against 14.29 for IQ3_XXS: inside the error bar.
  - Correctness is not the problem: with bounded caches it matches llama.cpp (logits, 24 greedy tokens,
    1200-token long context). It is left out of the automatic model choice because on this Mac it is
    slower than IQ3_XXS for no measurable quality gain.
- **IQ3_XS, IQ4_XS: not run.** Header reads (no download) show IQ3_XS needs no new type and would fit
  at full residency only under the old 75 % rule; IQ4_XS (39168 MiB of experts) does not fit this Mac.
- **Speculative decoding (dev37): not started then, done in dev45** with the MTP block from a separate file
  ([DEV45](REDLITE_DEV45_MTP.md)). The 2026-09 reasoning, still valid for 24 GiB Macs: the IQ2_XXS / IQ3 GGUFs carry no Qwen3-Next
  multi-token-prediction layers (48 blocks, no `nextn` keys), so the MTP-based methods do not apply.
  Training-free drafts (prompt lookup, a reduced-expert self-draft) need a cheap multi-token
  verification, and the batched prefill path is slower than decode at small batches: 8-token chunks
  137 ms against 8 decode steps 98 ms (full residency, `redlite-engine prefill --batch 8`). Papers on
  MoE speculation (EcoSpec 2607.12696, MoE-Spec 2602.16052, DraftExpert 2607.24434) also report that
  verifying several tokens loads the union of their experts, which is the 24 GiB bottleneck.
- **LensVLM (dev37): not implemented.** `apple/lensvlm-9b` reads text rendered as compressed images
  (5–15× fewer tokens) and expands relevant pages on demand. It is a different model (Qwen3.5-9B +
  Qwen3-VL vision encoder, BF16 safetensors); Qwen3-Next-80B is text-only and cannot consume vision
  tokens, so the idea cannot be applied to this model without a second model family in the runtime.
- **OLED-MoE (2609.33385): not applicable.** Its inter-iteration expert retention targets diffusion LLMs.
- **Overlapping CPU encoding with GPU execution (dev38): not attempted.** At full residency the CPU
  gap between GPU-routed tokens is 0.44 ms of 12.1 ms.
- **32-pair tiles in the batched expert matrix kernels (dev69).** `redmetal_topk_gateup_mm` / `down_mm` serve 16
  (expert, token) pairs per decoded weight tile; with 2048-token chunks an expert gets about 40 pairs, so 32 would
  halve the decode work per multiply. Bit-identical (each pair's sums keep their order), but the expert stage of an
  8,191-token prefill went from 4.0 s to 20.3 s (CF2, M4 Max): twice the accumulators (32 8×8 tiles per simdgroup in
  gate/up) do not fit in registers. 16 pairs (dev30) stays. Not kept.
- **4096- and 8192-token prefill chunks (dev68, measured).** dev34 left them untried (they exceed the 32,768 pairs one
  expert plan accepts, a sanity bound; the pair buffers grow on demand). With the bound raised, an 8,191-token prompt
  (CF2, every expert resident, M4 Max, alternated) took 8.69 / 8.99 s in chunks of 2048, 8.51 / 8.74 s in 4096 and
  8.43 / 8.57 s in 8192: 3–5 %, all in the expert stage (4.0 → 3.7 s), for about 0.5 / 1.6 GB more scratch. The
  expert kernels are not starved of tokens per expert at 2048; they are bound by their own arithmetic. Dumps were
  byte-identical across chunk sizes. Not kept.
- **llama-perplexity in the oracle build tree.** Rebuilding it there failed (OpenSSL target)
  after relinking one oracle library from the same pinned source; it is built in its own tree
  (`.deps/llama.cpp/build-ppl`) by `scripts/dev/perplexity.sh` (dev31).
- **`redlite gpu-limit` on 48 GiB Macs (dev85): written, then reverted.** The idea was to raise the GPU limit so that
  CG2 keeps every expert resident at 128K, beyond what the planner's 70 % rule admits (about 96K with the half KV
  cache). On the M4 Max, macOS already lets the GPU use 38,339 MiB (Metal's `recommendedMaxWorkingSetSize`), more
  than CG2 needs at 128K (36,209 MiB), so a computed limit would only have lowered it. What stops 128K is the 70 %
  rule, and it stays: in dev36 IQ3_M with every expert resident (footprint 35.2 GiB) ran out of GPU memory on its
  third run, below macOS's limit. At 128K the planner uses the 4 GiB cache.
- **Aider's polyglot benchmark as a measure of Qwen4-35B-A3B (dev86): stopped.** Through llama.cpp on the M4 Max,
  UD-Q4_K_XL passed 31.5 % in two tries with thinking off (greedy), where CG2 passes 59.8 %; with thinking, 43 % of
  the first 14 Python exercises (CG2 71 % on the same) at 19.5K tokens per exercise. The failures are working code
  in a format the hidden tests do not accept (a list of lines where the test wants verses, another exception type):
  the exercise text does not state it and Qwen3-Coder-Next knows these exercises. With an agent that can run the
  tests the same file passed 12 of 12 hard tasks in 40 % of CG2's time.
- **Qwen4 UD-Q6_K_XL with the MTP head at a 262K context on 48 GiB (dev86).** llama.cpp ran out of GPU memory at
  load (`kIOGPUCommandBufferCallbackErrorOutOfMemory`) and then answered every request with an error. It fits at
  131K with MTP, or at 262K without it (a 251K prompt: decode 50 tok/s, against 88 for UD-Q4_K_XL with MTP).
  `redlite serve --qwen4` turns MTP off in that case. llama-server's default of four slots multiplies the KV cache
  and failed the same way; the launcher passes `--parallel 1`.
- **The agent suites as a ranking of Qwen4 files (dev86).** UD-Q4_K_XL passed 12 of 12 hard and 8 of 8 repo tasks,
  UD-IQ3_XXS 11 of 12 and 8 of 8: the suites written for the 2-bit Qwen3-Coder-Next are saturated and cannot show
  what a bit of precision is worth. A harder suite of long tasks is needed first.
- **Comparing the Qwen4 CPU reference with llama.cpp token after token without the router choices (dev86): a trap.**
  Nine tokens matched to 5e-6, then a 48-token run failed from token 16 on (logits off by up to 1.5, one argmax of
  48 different). No formula was wrong: layer 10's router gives experts 165 and 12 the same probability to seven
  digits (0.0077730), llama.cpp's float32 picks one and the double reference the other, and the different expert
  then enters every later token through the attention cache and the DeltaNet state. The oracle tool now writes
  every layer's top-k (`--router-out`) and `redlite-qwen4 parity --router-ref` follows llama.cpp on a near-tie
  (within 1e-4 relative of the eighth probability), counts it, and fails on any other difference: 48 tokens then
  match to 8.8e-6. Free-running greedy text from a prompt that crosses a near-tie differs for the same reason
  (after 6 tokens from that document prompt); the greedy checks use prompts without one.
- **A near-tie tolerance of 1e-4 relative to the boundary score for Qwen4's block selection (dev86): too strict.**
  Past 2048 positions the attention keeps the 512 best-scored blocks. Against llama.cpp, 13 of 1490 selections
  differed, each by blocks next to the boundary; with the tolerance taken on the boundary score, 6 of them counted
  as mismatches (gaps up to 5.1e-4). The scores there are dense and the two implementations' inputs differ by up
  to 4e-5 after 2000 float32 steps. Measured against the best block's score the gaps are 6.6e-6 to 1.1e-4; the
  tool now uses 5e-4 of the best score, a threshold chosen after the measurement.
- **The hard agent suite as a ranking of reasoning efforts or Qwen4 files (dev86): saturated.** On the M4 Max through
  llama.cpp (UD-Q4_K_XL, pi alone, one run each) the six tasks passed 6 of 6 at every effort, off, low, high and
  xhigh; only time and tokens moved (167 s at low, 522 s at xhigh). In the quick pass of four more builds three
  passed 6 of 6 and Swift Q4_K_XL 5 of 6. In the speculation sweep one task (`two_bugs`) wandered to the time limit
  in 2 of 8 runs at thinking low, so one run per setting moves the result by a task, which is the whole difference
  being looked for. The xhard suite (ten longer tasks with hidden tests and partial credit) was written for this.
- **llama.cpp's n-gram lookup beside the MTP head for Qwen4 (dev86): no gain.** UD-Q4_K_XL, M4 Max, context 65536,
  depth 2 with `ngram-mod` on top against depth 2 alone (`qwen4_bench.py`, median of 3): code 100.8 against
  105.9 tok/s, prose 90.0 against 88.0 tok/s, GPU 0.366 against 0.362 J/token on code; 254 of 469 drafts accepted
  on code against 245 of 308. In the hard suite (one run) decode was 101.2 against 99.8 tok/s with 67 % of the
  drafts accepted against 85 %. Not kept.
- **Deeper MTP drafts for Qwen4 (dev86): faster on code, slower on prose.** Same setup. Depth 3 and 4 decode code at
  109.3 and 110.3 tok/s against 105.9 at depth 2, but prose at 85.8 and 79.5 against 88.0, and prose costs 0.465
  and 0.489 GPU J/token against 0.437 (drafts accepted on prose: 238 of 482 and 244 of 618). An agent mixes both;
  the launcher keeps depth 2. A probability floor of 0.6 on the drafts lowers the energy (depth 4: 0.307 J/token on
  code, 0.397 on prose) at 2 to 6 % of speed against the same depth without the floor; it is not a default.
- **Thinking off as the fast setting for the Qwen4 worker (dev86).** In the hard suite (UD-Q4_K_XL, pi alone, one
  run each) thinking off took 244 s against 167 s at low: more turns, 86,810 prompt tokens evaluated against 40,441,
  and 4 tool errors against 1. In that run, turning the reasoning off did not save time.
- **llama.cpp's CPU backend as the parity oracle for Qwen4 (dev86): a trap.** `REDLITE_REF_NGL=0
  scripts/dev/qwen4_parity.sh` on ISTA-DASLab's IQ3_S "failed": 48 tokens, 228 expert-set mismatches, worst layer
  6.7e-2, logits 0.58. Nothing in the reference was wrong: (1) the error is already there at layer 0 of token 0,
  with an identical embedding; (2) `scripts/dev/dequant_check.sh` on that file finds the IQ4_XS, IQ2_XXS, IQ1_M,
  IQ2_XS, IQ2_S, IQ3_S, BF16, Q8_0 and Q6_K rows bit-identical to ggml; (3) UD-IQ3_XXS, which matches the Metal
  oracle to 4.0e-5, fails the same way against the CPU oracle (4 tokens, worst layer 3.1e-2, 28 expert-set
  mismatches). ggml's CPU matrix product with quantized weights quantizes the activations too (Q8_K or Q8_0), where
  Metal dequantizes the weights and multiplies in float. The parity oracle must run on Metal.
- **A text older than the model for Qwen4's KL divergence (dev86).** The first text tried for
  `llama-perplexity --kl-divergence`, older files of this repository, was partly memorized (perplexity 1.14 on the
  first file). The measurement uses dev86 files written after the model's release instead (reference perplexity
  3.8681 +/- 0.068 with UD-Q6_K_XL).
- **The native Qwen4 server at llama.cpp's speed on agent prompts (dev86).** Through pi on two hard-suite tasks
  (ISTA IQ3_S, M4 Max, 2026-12-20) the native server decoded 29.7 tok/s over the run and prefilled 264 tok/s, with
  prompts of 12K to 25K tokens; llama.cpp ran the same suite at 99.8 tok/s with drafts (UD-Q4_K_XL). Past 2048
  positions the native decode chooses the attention blocks on the CPU (2.7 ms of 31 ms per token at 20K) and waits
  on 11 command buffers per token, and the MTP verify pass does not apply there. `redlite serve --qwen4` stays on
  llama.cpp by default. Stage 6 (PLAN, section 9) brought the same smoke to 71.0 tok/s decode and 510 tok/s
  prefill, and the hard suite to 5 of 6 in 287 s; llama.cpp's 100 tok/s decode and its prompt speed are still not
  reached.
- **Same ids as the previous binary past 2048 positions (dev86, stage 6): a trap, not a regression.** The GPU block
  choice keeps the reference's set but writes the kept positions in block order, where the CPU choice wrote them in
  score order. The attention's sums then run in another order, and on the 6K and 20K prompts the greedy text of
  8390d65 leaves 524434e's at generated token 62 and 117 (M4 Max, ISTA IQ3_S). Both match the CPU reference within
  the parity bounds (every set equal); compare a change past 2048 with its switch off, not with an older binary.
- **The native Qwen4 server as the default of `redlite serve --qwen4` (dev87): not yet.** M4 Max 48 GiB, macOS
  27.3.1, ISTA IQ3_S, 2026-12-23, both engines the same day. The xhard suite passes as often (16 of 20 tasks native,
  15 of 20 llama.cpp), but llama.cpp decodes those runs at 95.8 and 99.6 tok/s against 77.8 and 79.7. One step and a
  two-token pass cost the same on both engines (13.4 against 13.1 ms, about 20.5 against 19.9); a three-token pass
  costs the native runtime about 28.5 ms and llama.cpp 24.5, and `--mtp-pmin 0.9` drafts a second token in 156 of 237
  passes on code where llama.cpp always does. Code with two drafts: 98 against 111 tok/s. Open: the cost of the
  verify pass's extra rows (`docs/REDLITE_DEV87_ENGINES.md`).
- **An MTP draft on every pass (dev87): slower than no draft on Italian prose, on both engines.** Same setup,
  greedy, 600 tokens. Native with one draft 72.6 tok/s against 74.0 without (the draft is kept in 53 % of the passes
  and a pass costs 1.56 steps). llama.cpp with two drafts 72.8 against 76.7 without and 78.6 with one. Neither
  engine looks at how sure the draft is before paying for the pass.
- **The xhard record of 2026-12-19 as a speed and power baseline for llama.cpp (dev87): a trap.** It has llama.cpp
  at 72 to 76 tok/s and 13.7 W of mean GPU power on ISTA IQ3_S; beside it the native server's first runs (78 to 80
  tok/s, 32 to 33 W of GPU power over model time) read as "as fast, at twice the power". That record ran on a 48 W
  charger with a draining battery. At 100 W the same day as the native runs llama.cpp decodes at 95.8 to 99.6 tok/s
  and draws 39 W on the GPU rail over model time; the GPU energy per token is 0.41 to 0.44 J on both engines.
  Compare engines only in runs of the same day and power.
- **A 100 W charger for long GPU runs on the M4 Max (dev87): it does not hold the battery.** The system got about
  85 W from it (`SystemPowerIn` in the battery's telemetry) while generation draws 99 to 105 W: the battery went from
  75 % to 58 % in the 56 minutes of one llama.cpp xhard run, with `pmset` reporting AC power and "charging". No
  slowdown was seen down to 58 %. The lock that serializes GPU jobs now waits below 35 % until the battery is back
  at 55 %.
- **Half-precision K/V for the native Qwen4 state as an exact or faster path (dev87): neither.** With `--kv f16` the
  strict expert-set check against the float32 CPU reference fails at long prompts on ISTA IQ3_S (M4 Max): 1 mismatch
  at 600 ids and 18 at 2545, all at router near-ties, with 0 argmax mismatches and KL worst 3.0e-07. A diagnostic
  reference that rounds its K/V to half too still has 1 at 2545. Prompt reading 981 against 967 tok/s, decode 78.8
  against 82.3 and 90.8 against 92.9: no gain. It stays opt-in for the memory (29,568 against 52,096 bytes per
  position), and 262144 did not become a default context: it runs at 27.4 GiB, but no parity run goes past 2545
  positions and only a 48 GiB Mac was measured (`docs/REDLITE_DEV87_KV16.md`).
- **A tie limit of 0 for the model-free Qwen4 Metal test in half precision (dev87):** it fails on one expert and one
  block near-tie (gaps 2.1e-04 and 1.5e-04). In half the test follows near-ties under 1e-3 and counts them; in float32
  the sets must be equal.
- **A three-vector Q5_K kernel that unpacks each weight block once, for the MTP verify's third row (dev87): not
  bit-identical.** 0.072 to 0.074 ms against 0.093 for the pair kernel plus a single on a 12288 x 2048 matrix, but 8021
  of 12288 rows differ from the one-vector kernel and `redlite-qwen4-metal-test` fails at depth 2 (logits 4.8e-06):
  with fast math a sum written with several accumulators is not summed in the one-vector kernel's order. Reverted.
  The bit-identical form (three vectors through one call site of the one-vector helper) gains 5 %, under 0.2 ms of a
  27 ms pass, and was not put in the tree. The same sharing for the Q6_K head: 1.43 against 1.66 ms, about 200,000 of
  248,320 rows differ (`docs/REDLITE_DEV87_VERIFY.md`).
- **A three-token verify pass at llama.cpp's 24.5 ms (dev87): not reached, 27.4 ms.** Each extra row costs 5.5 to 5.8
  ms of trunk (41 to 43 % of a 13.4 ms step) and 1.3 ms of MTP block steps; 2.35 ms of the third row are its own
  eight experts per layer, about 395 MiB of weights no other row reads.
- **`RL_QWEN4_PROFILE` on a run whose prompt is read one token at a time (dev87): a trap.** The per-step averages then
  include the prompt's single steps. A first profile of the verify pass showed 17.7 and 22.3 ms per pass and a "floor"
  of 25 ms for three tokens; with `--batch 512` (the prompt through the prefill) the same passes are 19.1 and 24.6 ms
  of trunk, 20.5 and 27.4 with the block steps. The decode time over the passes not adding up gave it away.
- **Leaving long background jobs to the Mac's idle sleep (dev87): a trap.** The M4 Max idle-slept from 15:47 to 16:14
  on 2026-12-23 while jobs waited and ran in the background: every job paused and any timing across it is void (none
  was reported). The lock that serializes GPU jobs now runs each job under `caffeinate -is`.
- **Benchmarking a prompt by running it several times (dev87): a trap.** Qwen4's n-gram table gives sixteen rows per
  token, each a random page of a 10.73 GiB mapped file. The first run of a text reads them from the SSD when the page
  is not cached, every later run from memory, so medians over repeated runs of one prompt (the published 1030 tok/s
  on 19,466 tokens) showed the warm case only: a text the machine had not read was read at 770 to 850 tok/s and
  decoded 5 to 9 % slower. Reading the whole table first did not help, because opening the model read 12.64 GiB of
  experts through the page cache and pushed the table out again (`scripts/dev/page_cache_resident.py`: 100 % to
  47 %). Fixed at the cause ([DEV87 table](REDLITE_DEV87_TABLE.md)); a speed claimed for new text needs a text not
  read before, one run each. `sudo purge` would empty the cache between runs but needs a password this work does
  not have.
- **The n-gram table kept in the page cache, as a gain in agent work (dev87): not reached.** The fix above gives
  +20 % on the prompt and +5.6 % on decode for new text in a process just started. One xhard run through the native
  server with it (M4 Max, 71 minutes, 131072 context, two drafts behind the gate): decode 83.3 tok/s against 82.3
  without it the same evening, prompt tokens read at 693 against 718 tok/s, and the table 68.8 % resident at the end
  although the server had read it whole at its start (an idle server keeps it at 100 %). The table is ordinary page
  cache beside a state that grows with the context: one 71,000-token prompt takes the server from 18 to 26 GB and
  the table from 100 % to 47.5 % resident; with `--kv f16` (24 GB) it stays at 100 %. Process, table and the rest
  of the Mac do not fit in 48 GiB at long contexts with a float32 state. The same suite with `--kv f16` (one run,
  64 minutes): decode 84.3 tok/s, prompt tokens read at 760 tok/s, 7 of 10 tasks, the table 84.6 % resident at the
  end. Decode is inside the spread again and the prompt figure cannot be told apart from half K/V's own effect on
  attention, so a state that grows with the used context was not built as a speed change
  (`docs/REDLITE_DEV87_TABLE.md`).
- **A layer error at one token that looked like a kernel defect (dev87, trap).** On 4,200 ids of a second text the
  strict expert-set check failed (2 sets, gaps 1.09e-04 and 1.10e-04 against 1e-04), and at token 1,584 the streams
  of Metal and the reference parted at layer 26 by 4e-04 with the SIMD DeltaNet state kernels and by 6e-07 with the
  one-thread-per-row kernel. Three attempts at a more exact state kernel (a softplus without the `1 + e^x`
  cancellation, the precise `exp`, safe math) moved the value between 2e-06 and 8e-04 in no order. Two runs of the
  reference alone, differing in the order of the DeltaNet sums, part by 3e-05 after that layer: its second
  hyper-connection read multiplies rounding by 35 at that token. The model, not a kernel; no kernel changed, and
  the tools' router tolerance went to 2e-04 afterwards (10,000 ids pass with a largest gap of 1.48e-04;
  `docs/REDLITE_DEV87_PARITY.md`). Also: `for v in "A=1 B=0"; do env $v cmd` passes one variable in zsh, which made
  three of those runs test less than their label said until it was noticed.
- **A check client that parsed every SSE block as `data:` (dev87, trap).** The native servers send `: ping` comments
  after 10 s of silence. The state check reads a 7,168-token prompt in 9.7 s when the Mac is cool, so it passed for
  days; after three hours of release checks (M4 Max, 2026-12-24) the read took longer, a ping arrived and
  `stream_chat` of `scripts/dev/server_check.py` died in `json.loads`. The reader skips comment blocks now; the
  rerun passed.
- **An answer cut at the output limit looked like a finished task (dev87, trap).** pi ends a run when an answer
  reaches its 32,768-token limit; `redlite delegate` saw a normal end and printed `DELEGATE DONE`. Found in an xhard
  run (M4 Max, 2026-12-24): `interp` 0 of 79, the write call cut after 101,000 characters of reasoning. It is a stop
  with exit code 123 now, and is started again (`docs/REDLITE_DEV86_SUBAGENT.md`).
- **The prefill's matrix kernel for the block scores of a decode step (dev87): slower.** `q4_idx_score_mm` multiplies
  32 query rows by 32 blocks per SIMD group; a step has one token, four rows, so seven eighths of the products are
  thrown away. Plain decode after a 70,968-token prompt (M4 Max, ISTA IQ3_S, 200 tokens, alternated, 2026-12-24):
  63.65, 63.75 and 63.83 tok/s with it against 65.54 and 65.28 on the scalar kernel, the same ids. A kernel with one
  token per SIMD group (`q4_idx_score_m1`) is what went in (`docs/REDLITE_DEV87_INDEXER.md`).
- **A confidence gate on the first MTP draft as a default at one draft (dev87): too little.** `--mtp-pmin1 P` runs one plain step
  when the block gives its draft less than `P`. A model built from a calibration run (kept drafts by probability, times
  of a pass and of a step) predicted +3.6 to +4.4 % as the geometric mean of eight requests and +13 to +17 % on
  Italian; that run's GPU was slow (code at 80 tok/s against 93), which made a pass look dearer than it is. Measured
  on the M4 Max: +0.3 % at 0.45, +0.6 % at 0.6, +0.5 % at 0.7, 0.0 % at 0.85; Italian +2.3 to +5.2 %, prose -1.1 to
  +0.7 %, code -1.0 to -0.1 %. A pass costs about 21.5 ms for one or two tokens and a step 14.4 for one, so the gate
  only pays under a kept chance of about 0.5, and the drafts it removes sit close to that. At one draft it stays an
  option, off by default (`docs/REDLITE_DEV87_GATE.md`). With two drafts it pays, because a gated pass also drops the
  second draft: `--mtp-depth 2 --mtp-pmin1 0.7` is at or above one draft on all eight requests (+5.2 % and +4.8 %),
  and the launcher passes both.
