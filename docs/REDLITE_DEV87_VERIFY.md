# dev87: the cost of the extra rows of the Qwen4 MTP verify pass

Goal: a cheaper second and third row of the verify pass, every row bit-identical to a single decode step. Targets: a
three-token pass at or under 24.5 ms and a two-token pass under 19 ms in the native server.

Result: nothing was kept. No source file changed and no switch was added. Neither target was reached.

Everything below: Apple M4 Max 48 GiB, macOS 27.3.1, 100 W charger, ISTA-DASLab IQ3_S, expert cache 18432 MiB, greedy,
2026-12-23, build of commit 1cd589c. No run below overlaps the idle sleep of 15:47 to 16:14 that day.

## Profile

`redlite-qwen4 generate --chat --metal`, code prompt, 300 tokens, one run each (14:04 to 14:06); depth 2 with
`--mtp-pmin 0`, so all 118 passes had three rows. The MTP block's own steps are not part of these numbers.

| `RL_QWEN4_PROFILE=1`, per trunk pass | plain step | two rows | three rows |
|---|---|---|---|
| wall | 14.26 ms | 17.69 ms | 22.34 ms |
| GPU busy | 12.65 ms | 16.17 ms | 20.42 ms |

Host time outside the wait is 0.25 to 0.82 ms per pass (the n-gram rows are 0.02 / 0.20 / 0.47 ms of it, the logits copy
0.03 to 0.05 ms). One command buffer and one wait per pass.

The MTP block is 0.69 to 0.72 ms per step: 2.2 steps per two-token pass (353 steps, 161 passes) and 4.0 per three-token
pass (471 steps, 118 passes). So the third token costs about 4.7 ms of trunk and 1.3 ms of block steps.

`RL_QWEN4_PROFILE=2` (a command buffer per stage, so the sums are inflated; the plain step is left out because its 792
buffers of 0.054 ms each make it not comparable):

| stage, ms per pass | two rows | three rows | third row |
|---|---|---|---|
| routed experts | 4.81 | 6.06 | +1.25 |
| Gated DeltaNet | 4.73 | 5.59 | +0.86 |
| attention | 3.05 | 3.44 | +0.39 |
| hyper-connection reads | 3.10 | 3.44 | +0.34 |
| output head (Q6_K, 248320 rows) | 1.12 | 1.33 | +0.21 |
| router and shared expert | 1.46 | 1.59 | +0.13 |
| indexer, n-gram, hc writes | 0.77 | 0.86 | +0.09 |
| sum | 19.03 | 22.31 | +3.28 |

The only dense weight type without a three-vector kernel is Q5_K (most `attn_qkv_gate` and `ssm_out` matrices, some
`attn_q` and `attn_output`). Its third row is a product of its own: 429 MiB, 1.21 ms in the three-row profile. The routed
experts run one row after the other, each row with its own route, gate/up and down dispatches.

## Kernels on their own

A throwaway bench over random weights with the engine's and the verify pass's kernels, shortest of seven command
buffers (16:33 and 17:24). "Identical" is every output row against the 1-vector kernel.

| Matrix | 1 vector | 2 vectors | 3 vectors |
|---|---|---|---|
| Q6_K 248320 x 2048 (the head), ms | 0.97 | 1.26 | 1.66 |
| Q5_K 12288 x 2048, ms | 0.033 | 0.060 | 0.093 (the pair, then a single) |
| Q4_K 2048 x 4096, ms | 0.012 to 0.015 | 0.021 to 0.022 | 0.030 to 0.033 |

The multi-vector kernels already cost less than that many single products.

## Attempts

1. **A three-vector Q5_K kernel that unpacks each weight block once** (in the tree for one build): 0.072 to 0.074 ms
   against 0.093, but not bit-identical: 8021 of 12288 rows differ in the bench, and `redlite-qwen4-metal-test` fails
   ("MTP verify (depth 2): row 0 of the pass at 0 differs from a step (logits 4.844e-06, residual 4.919e-06)"). Reverted.
2. **Three vectors through one call site of the 1-vector helper**, in a loop inside the item loop or around it:
   bit-identical in the bench, 0.088 and 0.089 ms against 0.093. About 15 % of the third row's Q5_K product, at most 0.2 ms
   of a 22 ms pass (under 1 %, an estimate from the bench ratio, not measured on the model). Below the 1.5 % bar, not put
   in the tree.
3. **The same explicit sharing for Q6_K and for two vectors** (bench only): Q6_K three vectors 1.43 ms against 1.66, two
   1.22 against 1.26, and about 200,000 of 248,320 rows differ. Not put in the tree.

The pattern: a sum written out again with several accumulators is not summed by the compiler in the order of the
1-vector kernel. The library is built with fast math; changing that would change the plain step's bits too.

## Server numbers (unchanged code)

`redlite-qwen4-server`, port 8096, one server per variant, a warm-up request then three alternated rounds of the code and
file-rewrite requests of the depth bench, 600 tokens (17:25 to 17:29). Medians. ms per step or pass is decode time over
steps or passes, so it includes the MTP block steps and the host.

| Variant | code tok/s | rewrite tok/s | ms per step or pass, code / rewrite |
|---|---|---|---|
| plain | 74.5 | 74.7 | 13.4 / 13.4 |
| `--mtp` | 93.0 | 98.2 | 20.6 / 20.3 |
| `--mtp --mtp-depth 2` | 88.8 | 92.4 | 28.5 / 31.8 (156 of 237 and 194 of 204 passes with three tokens) |
| `--mtp --mtp-depth 2 --mtp-pmin 0` | 86.9 | 95.1 | 30.9 / 31.0 (all three tokens) |

The depth 2 code runs fell during their server's life (92.7, 88.8, 87.1 tok/s), and its figures are below the earlier
ones of this day on the same code (about 94 and 104 tok/s, [decode record](REDLITE_DEV87_DECODE.md)), after hours of
continuous GPU load. Read them as one session, not as a comparison.

## Where the floor is

A three-token pass is one trunk pass with three rows (22.3 ms in profile 1) and four block steps (2.9 ms): about 25 ms
before the host, so 24.5 ms cannot be reached by the Q5_K row alone (under 1 ms). A two-token pass is 17.7 + 1.5 ms, about
19.2 ms. Most of an extra row is work on other data: its own ten experts per layer (the largest item), its own
recurrence, attention and dot products.

Not tried:

- the rows' expert dispatches side by side (it needs an activation buffer per row in `redmetal_topk.m`, which Qwen3-Next
  links). Related attempts found little: concurrent decode encoders gave nothing on the one-token step, and both rows'
  gate/up in one dispatch was +2.1 %, inside the spread ([what did not work](WHAT_DID_NOT_WORK.md));
- the rows' attention dispatches side by side (0.4 ms per row);
- fewer or cheaper MTP block steps at depth 2 (outside the trunk's rows).

## Checks

The tree's code is the build measured here. Its build printed no warning and its model-free Metal test passed.
`qwen4_metal_check.sh`, `qwen4_server_check.py` and `local_ci.sh` were not run again, since no source changed.

## Scope boundary

One machine (Apple M4 Max 48 GiB, macOS 27.3.1), one file (ISTA-DASLab IQ3_S), full expert residency, short contexts
(under 1200 positions). Single profile runs. The kernel bench uses random weights and matrices of three shapes, not the
model's. Nothing was measured on 24 GiB.
