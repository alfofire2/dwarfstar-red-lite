# dev87: the cost of the extra rows of the Qwen4 MTP verify pass

Goal: a cheaper second and third row of the verify pass, every row bit-identical to a single decode step. Targets: a
three-token pass at or under 24.5 ms and a two-token pass under 19 ms in the native server.

Result: nothing was kept. No source file changed and no switch was added. Neither target was reached: the passes take
20.5 and 27.4 ms.

Everything below: Apple M4 Max 48 GiB, macOS 27.3.1, 100 W charger, ISTA-DASLab IQ3_S, expert cache 18432 MiB, greedy,
2026-12-23, build of commit 1cd589c. No run below overlaps the idle sleep of 15:47 to 16:14 that day.

## Profile

`redlite-qwen4 generate --chat --metal --batch 512`, code prompt, 300 tokens, one run each (17:36); depth 2 with
`--mtp-pmin 0`, so all 118 passes had three rows. The prompt goes through the prefill, so the profile averages decode
passes only. The MTP block's own steps are not part of the trunk numbers.

| `RL_QWEN4_PROFILE=1`, per trunk pass | plain step | two rows | three rows |
|---|---|---|---|
| wall | 13.39 ms | 19.14 ms | 24.60 ms |
| GPU busy | 12.84 ms | 18.54 ms | 23.91 ms |
| decode time over passes (trunk, block steps, host) | 13.4 ms | 20.5 ms | 27.4 ms |

Host time outside the wait is 0.24 to 0.42 ms per pass. One command buffer and one wait per pass.

The MTP block is 0.70 to 0.73 ms per step: 1.9 steps per two-token pass and 3.5 per three-token pass during decode (353 and
471 steps in all, 54 of them over the prompt), 1.3 and 2.6 ms per pass. So the second row costs 5.75 ms of trunk and the
third 5.46 ms: an extra row is 41 to 43 % of a plain step, and the third is not dearer than the second. With the block
steps a second token costs 7.1 ms and a third 6.9 ms. llama.cpp on the same day: 13.1, 19.8 to 20.2 and 24.3 to 24.7 ms
per pass ([engines](REDLITE_DEV87_ENGINES.md)), so its second token costs about 6.9 ms and its third about 4.5 ms.

`RL_QWEN4_PROFILE=2` (a command buffer per stage, so the sums are a little above profile 1):

| stage, ms per pass | two rows | three rows | third row |
|---|---|---|---|
| routed experts | 5.12 | 7.47 | +2.35 |
| Gated DeltaNet | 4.68 | 5.61 | +0.93 |
| hyper-connection reads | 2.90 | 3.62 | +0.72 |
| attention | 3.17 | 3.86 | +0.69 |
| output head (Q6_K, 248320 rows) | 1.39 | 1.80 | +0.41 |
| router and shared expert | 1.40 | 1.72 | +0.32 |
| indexer | 0.40 | 0.54 | +0.15 |
| n-gram, hc writes | 0.41 | 0.41 | 0 |
| sum | 19.45 | 25.02 | +5.57 |

The routed experts are 42 % of the third row. They run one row after the other, each row with its own route, gate/up and
down dispatches, over its own eight experts per layer: about 395 MiB of weights per row that no other row reads (1.23 MiB
per expert in this file, eight of 256 in each of 40 layers), so most of that time is memory traffic that sharing a
dispatch does not remove.

The only dense weight type without a three-vector kernel is Q5_K (most `attn_qkv_gate` and `ssm_out` matrices, some
`attn_q` and `attn_output`): its third row is a product of its own over all 39 matrices, 429 MiB (1.47 ms for the same
bytes in the plain step's profile).

**A first profile was wrong.** The first runs (14:04 to 14:06) read the prompt one token at a time, and
`RL_QWEN4_PROFILE` then averages over the prompt's 54 single steps as well as the passes: it showed 17.69 and 22.34 ms
per "pass" and a third row of +3.28 ms, and a floor of 25 ms was drawn from it. The decode time over the passes of those
same runs (19.9 and 28.5 ms) did not add up, which is how it was found. Profile a verify pass with `--batch N`.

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

A three-token pass is one trunk pass with three rows (24.6 ms) and 3.5 block steps (2.6 ms): 27.4 ms with the host, 2.7
to 3.1 ms above llama.cpp's. A two-token pass is 19.1 + 1.3 ms, 20.5 ms, level with llama.cpp's 19.8 to 20.2. The whole
gap is the third token: 6.9 ms here against about 4.5 there. Most of an extra row is work on other data: its own eight
experts per layer (the largest item, 2.35 ms), its own recurrence, attention and dot products. No kernel change tried
here reaches 1 % of the pass and stays bit-identical.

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
