# dev87: prompt reading and the DeltaNet recurrence

Four changes to how the native Qwen4 runtime reads a prompt, each measured on the Apple M4 Max 48 GiB.

## Four DeltaNet state rows per SIMD group (`q4_dn_state_r4`)

### What changed

In the Qwen4 Metal backend (`native/redmetal_qwen4.m`) the Gated DeltaNet recurrence ran one SIMD group per state row
(`q4_dn_state_sg`). The new kernel `q4_dn_state_r4` runs four consecutive rows of one value head per SIMD group. Lane
ownership is unchanged (lane l holds the values l + 32 m of each row). The gate scalars (beta, decay) are computed once
per SIMD group instead of once per row, k and q are read once per token for the four rows, and the four reductions are
independent. Decode, the MTP verify rows and the prefill chunks all use it.

`RL_QWEN4_STATE_SG`: `2` (default) the new kernel, `1` the previous one, `0` one thread per row. The guard is the one
of the previous kernel (state size a multiple of 32 and at most 128, so also a multiple of 4).

### Not bit-identical

The kernel is **not bit-identical** to the previous one. It keeps the order of each row's sums as written, but Metal's
fast math still yields different last bits. Unrolling the four rows by macro, so that each row's statements are
textually those of the one-row kernel, did not help. So greedy text from this build can differ from an older build's at
a near-tie, although every text compared here was identical.

| Comparison | Worst difference |
|---|---|
| Model-free, r4 against the one-row kernel, logits, state size 64 (relative to the largest value / absolute) | 1.176e-05 / 6.723e-05 |
| Model-free, same, state size 128 (the real files' size) | 6.553e-06 / 4.959e-05 |
| Model-free, macro-unrolled variant (not kept), state size 64 | 1.886e-05 / 1.116e-04 |
| Real model, 2545 ids, against the CPU reference, r4: worst logit abs / layer rel | 1.221e-04 / 3.70e-04 |
| Real model, the same, one-row kernel (same OS, same day, before this change) | 1.249e-04 / 8.42e-04 |

On the 2545 ids r4 had 6 router near-ties and the one-row kernel 3; both had 1 block near-tie and no argmax, expert set
or block set mismatch.

What still holds exactly, and the check that shows it:

- MTP verify rows and take-backs equal single steps, because both run the same kernel:
  `redlite-qwen4-metal-test` (verify test, default kernel and `RL_QWEN4_STATE_SG=1`) and on the real model
  `qwen4_metal_check.sh --long` (`metal_verify`, `metal_verify_d2`, `metal_verify_d2_2545`: 0 rows not bit-identical).
- MTP text equals plain text: `qwen4.metal_mtp_greedy`, `qwen4.metal_mtp2_greedy`, `qwen4_server_check.py --mtp`.

The model-free test now holds r4 and the one-row kernel within 2e-4 of the largest logit (decode, chunked prefill,
verify passes with take-backs), requires the dispatch counter to show which kernel ran, and
`scripts/build_qwen4_metal.sh` runs the whole suite a second time with `RL_QWEN4_STATE_SG=1`.

### Checks

Apple M4 Max 48 GiB, macOS 27.3.1, 2026-12-22, ISTA IQ3_S, cache 18432 MiB, the new default:
`qwen4_metal_check.sh MODEL --long` every line OK; `qwen4_server_check.py MODEL --ple TABLE --mtp` YES.

### Speed

Same machine and day, 100 W charger, battery 77 to 80 %. A is `RL_QWEN4_STATE_SG=1`, B is `=2`. Each series: one
discarded warm-up (B), then A B B A A B B A, 30 s apart for decode and 45 s for prefill. Commands and every run:
[the record](../benchmarks/m4max-dev87-qwen4-deltanet-r4.json).

| Series (tok/s) | A runs | B runs | Median A | Median B | Gain | Warm-up (B, discarded) |
|---|---|---|---|---|---|---|
| Decode, 400 tokens, code prompt | 68.71, 71.35, 71.33, 71.35 | 71.50, 71.42, 71.90, 71.16 | 71.34 | 71.46 | +0.2 % | 56.24 |
| Decode, the same with `--mtp` | 84.90, 84.79, 85.74, 84.78 | 84.94, 86.16, 86.06, 85.07 | 84.84 | 85.56 | +0.9 % | 84.93 |
| Prompt, 9,744 tokens | 822.71, 798.65, 819.07, 817.77 | 872.33, 865.36, 864.09, 860.12 | 818.42 | 864.73 | **+5.7 %** | 442.65 |
| Prompt, 1,912 tokens | 818.31, 806.32, 815.48, 804.46 | 851.68, 855.38, 846.48, 855.52 | 810.90 | 853.53 | **+5.3 %** | 849.33 |

An earlier series by the coordinating session, three rounds alternated A B (no warm-up run; the first A run is the
first after a pause and is an outlier):

| Series (tok/s) | A runs | B runs | Median A | Median B | Gain |
|---|---|---|---|---|---|
| Decode, 400 tokens | 62.62, 72.21, 70.69 | 72.89, 72.56, 73.56 | 70.69 | 72.89 | +3.1 % |
| Prompt, 9,744 tokens | 404.14, 784.76, 782.61 | 827.28, 822.54, 821.99 | 782.61 | 822.54 | +5.1 % |

Profiles (one run each):

| Figure | A | B |
|---|---|---|
| `RL_QWEN4_PROFILE=1`, decode wall / GPU busy per token, ms | 14.04 / 13.50 | 13.94 / 13.40 |
| `RL_QWEN4_PROFILE=3`, wall / GPU busy per 512-token chunk, ms | 603.8 / 558.5 | 594.5 / 527.4 |
| `RL_QWEN4_PROFILE=4`, Gated DeltaNet kernels per chunk, ms | 60.60 | 32.71 |

Verdict against the 2 % bar: prompt reading passes (+5.7 % and +5.3 %, with the DeltaNet kernels of a chunk taking
about half the time); decode does not (+0.2 %, +0.9 % with MTP; the earlier series' +3.1 % rests on a slow first
A run). The kernel is the default for the prompt gain.

## Larger prefill chunks: the server's default is 2048, a crossing chunk is split

### What changed

- `redlite-qwen4-server` reads a prompt in chunks of 2048 tokens (was 512; `--batch N`, at most 4096 = 32768 / top-k).
  `redlite-qwen4 generate` and `metal-parity` still take `--batch` explicitly.
- A chunk that crosses the indexer's top-k (the token at position 2051 is the first that no longer attends every
  position) is split inside the attention: its first tokens run on `attn_fa_b2`, the rest on the split-K kernels over
  their cell rows. Before, the whole chunk went over cell rows. `RL_QWEN4_ATTN_SPLIT=0` restores that. A chunk that does
  not cross is computed exactly as before.
- The checkpoints of `--state-dir` stay on a 512-token grid, no longer on the chunk
  ([DEV87 state](REDLITE_DEV87_STATE.md)): a system prompt shorter than 2048 tokens keeps its checkpoint. A chunk ends
  at each checkpoint position whether or not the store is on, so a restored run and a cold run read the same chunks.

### Speed

Apple M4 Max 48 GiB, macOS 27.3.1, 2026-12-22, ISTA IQ3_S, cache 18432 MiB, 100 W charger, battery 78 to 80 %,
`redlite-qwen4 generate ... --chat --metal --batch B --max-tokens 16` on the 9,744-token prompt of the table above; one
discarded warm-up per series, sizes alternated, 45 s apart. Prompt tok/s:

| Chunk | Series 1 (before the split was built) | Series 2 (with the split) | Median of the series |
|---|---|---|---|
| 512 | 815.55, 839.90, 817.18 | 721.18, 871.41 | 817.18 (series 1) |
| 1024 | 938.15, 939.86, 941.07 | | 939.86 |
| 2048 | 1020.86, 1036.11, 1035.38 | 1054.50, 1059.00, 1052.42 | 1035.38 / 1054.50 |
| 4096 | | 1080.46, 1087.49, 1083.88 | 1083.88 |
| 4096, `RL_QWEN4_ATTN_SPLIT=0` | | 1074.49, 1077.24, 1080.28 | 1077.24 |

Series 2's two runs at 512 are 21 % apart, so the gain is taken inside series 1: 1024 over 512 **+15.0 %**, 2048 over
512 **+26.7 %**. In series 2, 4096 over 2048 is +2.8 %. The texts written after the prompt were identical at 512, 2048
and 4096.

The split alone, where it weighs most: a prompt of 4,023 tokens read as one chunk (`--batch 4096`), which crosses
position 2051. Split on 1087.45, 1064.86, 1082.47 (median 1082.47); off 1048.19, 1051.40, 1049.95 (median 1049.95):
**+3.1 %**, same text. On the 9,744-token prompt at 4096 it is +0.6 % (one crossing chunk of three).

Peak memory footprint of `generate` (`/usr/bin/time -l`, one run each, the 9,744-token prompt): 19,672 MiB at 512,
20,499 MiB at 2048 (+827 MiB), 21,602 MiB at 4096 (+1,930 MiB).

Why 2048 and not 4096: 4096 is 2.8 % faster on a prompt of 9,744 tokens (nothing on prompts under 2,048) and costs
1,103 MiB more than 2048; no full chunk of 4096 has a parity run against the CPU reference (the long fixture has 2,545
ids). It stays one flag away (`--batch 4096`).

The record: [m4max-dev87-qwen4-prefill-chunk.json](../benchmarks/m4max-dev87-qwen4-prefill-chunk.json).

### Checks

Same machine and day:

- `redlite-qwen4-metal-test` has a prefill case with heads of 256, the real files' size and the only one the tiled
  attention and the split-K prefill kernels take: chunks of 1, 3, 8, 16 and 40 over a top-k of 8, 24 attention layers of
  crossing chunks split, router ids and kept blocks equal to the decode's, streams and logits within 1e-3 of the decode
  and of the CPU reference. The second run of the suite (`RL_QWEN4_STATE_SG=1 RL_QWEN4_ATTN_SPLIT=0`) covers the
  unsplit path.
- Real model, the 2,545 ids against the CPU reference (`qwen4_metal_check.sh --long` now runs both):

| Chunks | Argmax mismatches | Worst logit abs | Worst layer rel | Router near-ties | Expert / block set mismatches |
|---|---|---|---|---|---|
| 512 (as above) | 0 | 1.221e-04 | 3.70e-04 | 6 | 0 / 0 |
| 1000 (the third chunk crosses and is split) | 0 | 1.421e-04 | 3.70e-04 | 6 | 0 / 0 |
| 2048 | 0 | 1.068e-04 | 3.70e-04 | 6 | 0 / 0 |

- `qwen4_server_check.py MODEL --ple TABLE --mtp`: YES. `--state --mtp`: YES (checkpoints at 5,632 and 7,168 tokens;
  the restored answer equals the cold one of a server without the store; first token after 2.06 s restored, 8.30 s
  cold for 7,192 prompt tokens).
- `scripts/dev/local_ci.sh`: PASS.

## Short chunks: the float32 + MPS products from 20 tokens (was 32); no decoding GEMM yet

### Where a short chunk's time goes

The third item of the plan was a GEMM kernel that decodes the quantized dense weights while it multiplies, for chunks of
32 to 256 tokens, to be built only if a profile showed the dense products to be a large, fixed part of such a chunk.
The profile, in steady state: the 1,912-token prompt read in chunks of B (`--batch B`, `RL_QWEN4_PROFILE=4`, GPU time
per chunk with a command buffer per stage; one run per size):

| Chunk | Dense products, ms | Routed experts, ms | GPU sum, ms | Products' share |
|---|---|---|---|---|
| 16 (row kernels) | 73.1 | 36.7 | 118.8 | 62 % |
| 32 | 77.7 | 56.0 | 144.5 | 54 % |
| 64 | 81.8 | 76.0 | 170.8 | 48 % |
| 128 | 111.5 | 115.9 | 249.0 | 45 % |
| 256 | 135.5 | 142.8 | 309.6 | 44 % |
| 512 | 255.1 | 271.8 | 597.0 | 43 % |

From 32 tokens the products (float32 dequant, then an MPS GEMM) cost about 75 ms per chunk plus about 0.35 ms per
token: the fixed part is the float32 round trip of the dense weights. So the plan's condition holds (the products are
48 % of a 64-token chunk and almost all of that is fixed). The kernel is **not built** in this block: it would save an
estimated 50 ms on a turn of 32 to 64 tokens, in sessions whose turns take seconds, for a new kernel with six weight
decoders in a file Qwen3-Next shares. The numbers are here for when it is.

### What changed

Below 32 tokens a chunk ran on the batched row kernels, which cost about 5 ms per token, so a chunk of 20 to 31 tokens
paid more than the fixed 75 ms of the path above it. The threshold is now 20 (`RL_QWEN4_GEMM_MIN=N`, 32 restores the
old one; `RL_QWEN4_GEMM=0` still turns the path off). The MTP verify rows never take it.

Dense products per chunk, ms (same prompt, `RL_QWEN4_PROFILE=4`, one run each):

| Chunk | Row kernels | Dequant + MPS |
|---|---|---|
| 8 | 28.2 | 72.2 |
| 12 | 56.5 | 72.0 |
| 16 | 73.0 | 70.5 |
| 20 | 106.5 | 76.4 |
| 24 | 125.3 | 76.6 |
| 28 | 155.9 | 77.6 |

Prompt tok/s without the profile, alternated runs: chunks of 20, row kernels 118.51, 108.74, 121.37 (median 118.51),
MPS 130.09, 144.28, 129.99 (median 130.09): **+9.8 %**. Chunks of 24: 113.73, 126.42 against 161.64, 148.29 (+29 % on
the means of two runs each). Chunks of 16: 124.05, 125.11 against 117.17, 114.19: the row kernels win, so the threshold
is not lower. Texts identical.

Check: `qwen4.metal_prefill_24` (new in `qwen4_metal_check.sh`): 64 tokens in chunks of 24 against the CPU reference,
0 argmax mismatches, worst logit abs 6.723e-05, worst layer rel 8.88e-06, no near-tie.

A trap met on the way: timing a single short chunk in a fresh process measures the start-up, not the chunk (the same
29 tokens took 0.37, 0.77 and 1.32 s). Short chunks are measured here by reading one long prompt in chunks of that size.

## Block scores of a prefill chunk on simdgroup matrices (`q4_idx_score_mm`)

### What changed

Past the indexer's top-k every attention layer scores each finished block for each token of the chunk: the sum over the
indexer's heads of the rectified product of the head's query with the block's pooled key. `q4_idx_score` does it with one
thread per (token, block) and a scalar chain of additions. `q4_idx_score_mm` gives one SIMD group 32 query rows (8 tokens
of 4 heads) by 32 blocks as a product of float32 8x8 matrices, then rectifies and sums the heads. Keys and queries stay
float32. Blocks not finished at a token's position are left unwritten, as before (`q4_blk_select` and the CPU choice read
only the finished ones). Partial tiles read up to 31 rows past the chunk and past the last block, so those two buffers
have the room; the kernel never writes there.

Only prefill chunks of two or more tokens use it. A decode step and the MTP verify rows stayed on `q4_idx_score` here;
they have a kernel of their own since [the indexer record](REDLITE_DEV87_INDEXER.md).
`RL_QWEN4_IDX_MM=0` puts chunks back on it too. The guard: the head count divides 32, the head size is a multiple of 8,
SIMD groups of 32. `idx_mm` in the backend's stats counts the dispatches.

In the same change the backend's per-token scratch sizes are computed in 64 bits. Most of them multiplied 32-bit values
from the file before; the reader caps the indexer's at 2^31 - 1 each, which does not keep a product within 32 bits.

### Checks

Apple M4 Max 48 GiB, macOS 27.3.1, 2026-12-23:

- `redlite-qwen4-metal-test`: the kernel against `q4_idx_score` on random values (1, 2 and 4 heads, up to 1024 blocks,
  whole and partial tiles, first positions off a block boundary, NaN past the chunk): bound 1e-6 of a token's best score,
  measured difference 0. A prefill in chunks of 3, 70, 1 and 57 tokens with each kernel: router ids and kept blocks equal,
  streams and logits identical, and the counter shows which kernel ran. Two deliberately broken kernels (the last 8
  values of each head dropped; unfinished blocks scored) fail the test. The second run of the suite has
  `RL_QWEN4_IDX_MM=0`.
- Scores were bit-identical on this GPU in every case tried. That is an observation, not a promise of the matrix unit, and
  nothing relies on it.
- Real model (ISTA IQ3_S), the 2,545 ids in chunks of 1000 and 6 decoded, against the CPU reference: the same result with
  the switch on and off: 0 argmax mismatches, worst logit abs 1.421e-04, worst layer rel 3.70e-04, 6 router near-ties,
  1 block near-tie, 0 expert set and 0 block set mismatches.

### Why this kernel and not the convolution

Before building anything, a throwaway build with single kernels skipped (wrong results, timing only) split a 2048-token
chunk's GPU time under `RL_QWEN4_PROFILE=4` (M4 Max, macOS 27.3.1, ISTA IQ3_S, main `e209a32`, 2026-12-23):

| Per 2048-token chunk, GPU ms | 9,744-token prompt | 19,466-token prompt |
|---|---|---|
| All stages | 1710 | 1909 |
| Indexer kernels | 45.6 | 108.8 |
| of which `q4_idx_score` | | about 94 (4.9 %) |
| of which `q4_blk_select` | | about 19 |
| DeltaNet kernels | about 129 | |
| of which the convolution | 37.3 (2.2 %) | |
| of which the recurrence | about 76 | |

Skipping the scoring took the 19,466-token prompt from 846.75 to 921.98 tok/s; skipping the convolution took the
9,744-token one from 899 to 926. The scoring grows with the position and the convolution does not, so the scores were
rewritten and the convolution's window in registers was not built: its whole cost is the 2.2 % a perfect kernel could
at most give back (`benchmarks/m4max-dev87-qwen4-idx-score-mm.json`).

### Speed

Same machine and day, 100 W charger, battery 75 to 79 %, `generate ... --chat --metal --batch 2048 --cache-mib 18432
--max-tokens 16`; per series one discarded warm-up, then on, off, off, on, on, off, 30 s apart. Prompt tok/s:

| Prompt | Off (`RL_QWEN4_IDX_MM=0`) | On | Median off | Median on | Gain |
|---|---|---|---|---|---|
| 19,466 tokens | 973.62, 997.32, 1001.48 | 1005.81, 1032.29, 1028.79 | 997.32 | 1028.79 | **+3.2 %** |
| 9,744 tokens | 1066.69, 1067.22, 1065.35 | 1080.42, 1082.57, 1084.40 | 1066.69 | 1082.57 | +1.5 % |

The six texts of each series are identical. The long prompt passes the 2 % bar, so the kernel is the default; the short
one alone would not. The first two runs of the long series are the slowest of their kind, and its slowest run on is only
0.4 % above its fastest run off.

`RL_QWEN4_PROFILE=4`, the long prompt, one run each: the indexer's kernels (pooling, scores, block selection) 90.4 ms of
GPU time per chunk off, 30.0 ms on. The GPU sum over all stages was not lower in that pair (1797.7 ms off, 1882.7 on):
stages this change does not touch were slower in the second case, so the gain rests on the alternated runs above, not on
the profile's total.

## Scope boundary

- One machine (M4 Max 48 GiB, macOS 27.3.1), one model file (ISTA IQ3_S). No claim for other Macs or builds.
- The four-row kernel is not bit-identical to the previous one; only the bounds and near-tie counts above are claimed.
- No decode gain is claimed.
- The block score kernel was measured on two prompts, 9,744 and 19,466 tokens. The scoring grows with the position, so longer
  prompts should gain more, but none was measured, and prompts within the indexer's top-k (2,050 tokens) never score blocks.
- Speed with the whole experts set resident (18432 MiB); not measured with a bounded expert cache.
- Chunk sizes were measured with `generate` on one prompt of 9,744 tokens from position 0, not through the server and
  not in an agent session; prompts shorter than a chunk gain nothing. Memory is one run per size at `generate`'s
  context, not at a 65,536 or 262,144 context, where the per-token scratch is larger.
- The short-chunk tables are one run per cell with a command buffer per stage, which inflates the absolute times; the
  tok/s figures are two or three runs. No agent session was timed.
- A different chunk size gives different last bits (as before this change), so a prompt read by this server and by an
  older one can differ at a near-tie.
