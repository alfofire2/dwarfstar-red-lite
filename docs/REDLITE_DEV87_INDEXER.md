# dev87: the indexer's block scores of a decode step on a matrix kernel

Past 2,048 positions Qwen4 no longer attends every token. Each of the ten attention layers, and the MTP block's own,
has an indexer (4 heads of 128 values on the files used here) that scores every finished block of four positions and
keeps the 512 best. The score of a block is the sum over the indexer's heads of the rectified product of the head's
query with the block's pooled key. The work grows with the context: 7,300 blocks at 29,000 tokens, 27,300 at 109,000,
for every token and every one of those layers.

A prefill chunk has computed these scores on simdgroup matrices since [the prompt work](REDLITE_DEV87_PROMPT.md)
(`q4_idx_score_mm`). A decode step and the rows of the MTP verify pass stayed on `q4_idx_score`: one thread per block
and a scalar chain of 512 additions. This milestone moves them to a matrix kernel of their own.

All numbers: Apple M4 Max 48 GiB, macOS 27.3.1, 100 W charger, ISTA-DASLab IQ3_S with the n-gram table of UD-Q4_K_XL,
`redlite-qwen4 generate --chat --metal --batch 2048 --cache-mib 18432 --context 131072`, greedy, 2026-12-24.

## What changed

`q4_idx_score_m1` gives one SIMD group one token and 32 blocks. The token's heads are the first rows of one 8x8
float32 matrix, the 32 pooled keys are four 8x8 matrices loaded transposed, and the group accumulates the four
products over the 128 values in sixteen steps of eight. Lane `l` then rectifies and sums the heads of block `l`. The
grid is (blocks / 32, tokens): one row for a decode step or a one-token chunk, two or three for a verify pass. Blocks
not finished at the token's position are left unwritten, as in the other two kernels. The rows of the matrix after the
token's heads are read and never used (the query buffer already has 32 spare rows for the chunk kernel).

It is on by default when the indexer has at most 8 heads, a head size that is a multiple of 8 and the pipeline's SIMD
width is 32. `RL_QWEN4_IDX_M1=0` restores `q4_idx_score` for those rows; `RL_QWEN4_IDX_MM=0` still does it for the
chunks. `rl_qwen4_metal_stats.idx_m1` counts the dispatches.

**Bit-identity.** A verify row and a single step both run this kernel, one tile row per token on the same values, so
the verify pass stays bit-identical to single steps (the property the MTP speculation rests on, checked below). Against
`q4_idx_score` bit-identity is not promised: the matrix unit orders the additions its own way. In the
model-free block-score test the streams and logits came out equal on both fixtures (difference 0), and the answers of
all four speed series below are the same text with either kernel.

## What was tried first

The existing chunk kernel for a step. `q4_idx_score_mm` multiplies 32 query rows by 32 blocks; a step has four rows, so
seven eighths of the products are thrown away. Plain decode after a 70,968-token prompt, 200 tokens, alternated: 63.65,
63.75 and 63.83 tok/s with it against 65.54 and 65.28 on the scalar kernel. Slower by 2.5 %, the same ids
([WHAT_DID_NOT_WORK](WHAT_DID_NOT_WORK.md)).

## Speed

The prompt is the head of a source file of this repository and a request to summarize it. Each series alternates the
two kernels in the order scalar, new, scalar, scalar, new, new, scalar in fresh processes with 20 s between them; the
first run is discarded (the first run after a pause is slow), which leaves three runs on each side. "Two drafts" is
`--mtp --mtp-depth 2 --mtp-pmin1 0.7`, the native launcher's default. Decode tok/s, 300 tokens with two drafts, 200
without:

| prompt tokens | blocks to score | drafts | `q4_idx_score` (three runs) | `q4_idx_score_m1` (three runs) | medians | change |
|---:|---:|---|---|---|---|---:|
| 29,126 | 7,281 | two | 82.81, 82.88, 83.65 | 84.62, 83.23, 83.18 | 82.88 / 83.23 | +0.4 % |
| 71,041 | 17,760 | none | 65.84, 65.27, 65.31 | 67.19, 66.79, 65.70 | 65.31 / 66.79 | +2.3 % |
| 71,041 | 17,760 | two | 81.77, 79.99, 79.61 | 82.15, 81.94, 81.64 | 79.99 / 81.94 | +2.4 % |
| 109,264 | 27,316 | two | 77.72, 78.31, 76.66 | 81.02, 80.75, 80.51 | 77.72 / 80.75 | +3.9 % |

The gain grows with the context, as the work it replaces does. At 29,000 tokens, about where an agent turn of the
xhard suite sits, the two sets of runs overlap: nothing to see. At 71,000 the medians are 2.3 to 2.4 % apart and one
scalar run reaches the new kernel's range. At 109,000 every run of the new kernel is above every scalar run. The text
is the same in all seven runs of each series (one md5 per series).

Two earlier series, with the kernel as it is and before the counter and the switch were final (71,093-token prompt,
same order and rule): no drafts 65.91 to 66.99 tok/s (+1.6 %), two drafts 76.48 to 79.58 (+4.1 %). The four figures at
71,000 tokens (+1.6, +2.3, +2.4, +4.1 %) say how wide three runs a side leave the estimate there.

Prompt reading is not touched (chunks use the other kernel).

## Checks

Model-free (`redlite-qwen4-metal-test`, in `make native`):

- the kernel self-test compares `q4_idx_score_mm` and `q4_idx_score_m1` with `q4_idx_score` on random queries and
  keys, with partial tiles and unfinished blocks. Two deliberately broken versions of the new kernel fail it: one that
  drops the last eight values of a head ("scores differ by 2.009e-01 of the best one") and one without the
  finished-block guard ("block 513 is not finished and was written");
- the block-score test (one-token chunks among chunks of 3, 70 and 57 tokens, two fixtures) checks router ids and kept
  blocks against the scalar kernel's and the `idx_m1` counter;
- the long-context test from position 65,500 by steps and as one chunk (16,395 blocks), and from 262,100 (65,545
  blocks) with `RL_QWEN4_LONG_TEST=262100`: 0 expert and 0 block near-ties followed;
- the suite's second run sets `RL_QWEN4_IDX_M1=0` beside `RL_QWEN4_IDX_MM=0`, so the scalar path stays tested.

Real model (ISTA IQ3_S, the M4 Max, 02:45 to 04:36 CET), every one passed:

| check | result |
|---|---|
| `qwen4_metal_check.sh MODEL` | every line OK |
| `metal-parity --state-from 65500 --mtp`, 64 single steps against the CPU reference | 0 argmax, 0 expert-set and 0 block-set mismatches (1 block near-tie), worst logit 2.7e-04, MTP argmax = trunk argmax 64 of 64 |
| the same as chunks of 64 (`--batch 64`) | 0 argmax, 0 expert-set and 0 block-set mismatches |
| `metal-parity --state-from 65500 --verify`, depth 1 and depth 2, 300 ids | 299 rows and 199 states, 299 rows and 149 states: 0 not bit-identical to single steps |
| `qwen4_server_check.py` with `--mtp`, with two drafts and the gate, and `--state` with two drafts and the gate | YES three times |
| `qwen4_metal_check.sh MODEL --long` | 15 lines OK, among them the depth-2 verify over 2,545 ids |
| `scripts/dev/local_ci.sh` | PASS |

The Qwen3 regression suite was not rerun: the change is in `redmetal_qwen4.m` and the Qwen4 test only.

## Scope boundary

One machine (Apple M4 Max 48 GiB, macOS 27.3.1), one model file (ISTA-DASLab IQ3_S, full expert residency), one kind
of prompt (source code), three runs a side per series. Measured up to a 109,264-token prompt; a full 131072 context,
196608 and 262144 were not measured, nor the native server, nor the agent suite (whose turns sit near the 29,000-token
row, where no gain shows). Below 2,049 positions no block is scored and nothing changes. An indexer with more than 8
heads or a head size that is not a multiple of 8 keeps the scalar kernel; none of the files used here has one. Nothing
is claimed for another chip or a 24 GiB Mac. The comparison with llama.cpp at long contexts was not repeated.
