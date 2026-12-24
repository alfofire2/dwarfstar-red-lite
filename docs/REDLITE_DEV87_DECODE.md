# dev87: three faster parts of the Qwen4 decode

Goal: more tokens per second from the native Qwen4 Metal runtime with the same greedy ids. Three attempts, chosen from a
profile, each behind its own switch, each measured on its own; all three are kept. Two ideas come from reading antirez/ds4
(the block's K/V-only step) and from the depth-2 bench (the host's part of a pass); the code is written from the rule.

## Profile before the change

Commit 23ffb92, Apple M4 Max 48 GiB, macOS 27.3.1, 100 W, ISTA-DASLab IQ3_S, cache 18432 MiB, code prompt, 200 tokens,
one run each.

| `RL_QWEN4_PROFILE=1`, per forward pass | wall | GPU busy | encoding |
|---|---|---|---|
| plain decode step | 13.76 ms | 13.21 ms | 0.22 ms |
| `--mtp`, two-row pass | 20.13 ms | 19.50 ms | 0.25 ms |
| `--mtp --mtp-depth 2`, 39 of 90 passes with three rows | 23.15 ms | 22.53 ms | |

The MTP block adds 0.96 to 1.02 ms per step, two or more steps per pass. Profile 2 (a command buffer per stage, so the sums
are inflated) puts the routed experts first: 4.04 of 18.6 ms per step, 6.06 of 20.6 per two-row pass, 7.73 of 25.3 per
depth-2 pass. On the host, one argmax over 248,320 logits took about 0.45 to 0.54 ms with the server's plain loop and
0.03 ms with the vectorized one the CLI has had since dev86.

## What changed

1. **The block step that only rewrites K/V stops there** (`RL_QWEN4_MTP_KV=0`: off). After a kept draft the MTP block runs
   again at that position from the trunk's residual, only so that later drafts attend to the right K/V. Nobody reads its
   logits or its residual. The block has one layer, so its K, V and indexer key are its whole state: the pass now ends
   after them (no attention, no experts) and its command buffer is not waited for. Up to two are in flight, each on host
   inputs of its own; the next wait, a trunk pass or a state save or load drains them and checks their status.
2. **The server's argmax is the vectorized one** (`RL_QWEN4_HOST_SCAN=0`: the plain loop). `redlite_native_scan.h` holds the
   CLI's version for the CLI, the Qwen4 server and the shared sampler's greedy path (so the Qwen3-Next server and
   `redlite-generate` use it too). The result is the same index for ties, NaN and `-inf`.
3. **Expert kernels compiled per weight type** (`RL_QWEN4_EX_SPEC=0`: the general ones). The decode kernels
   `redmetal_topk_gateup_lanes` and `redmetal_topk_down_hc` picked the decoder of a block at run time. At open they are
   now compiled for each distinct type pair of the layers, with the type word, columns and lanes as function constants.
   Only Qwen4's fused expert write uses them; Qwen3-Next and the prefill keep the general pipelines.

**Exactness.** 1 and 2 are bit-identical to before. 3 is not: with fast math the compiler may order the sums differently. On
the synthetic model (17 layers, every type pair) the logits differ from the general kernels' by at most 1.07e-05 of the
largest value (5.2e-05 absolute). Steps and verify passes share the pipelines, so they still equal each other bit for bit.

## Measured

Same machine and model, table from UD-Q4_K_XL, greedy, 400 tokens, one discarded warm-up, order A B B A A B, 30 s apart. A
is the switch at 0, B the default, in the same binary. Every text and id list is identical within its prompt.

`redlite-qwen4 generate ... --chat --metal --batch 2048 --cache-mib 18432 --threads 12` (tok/s):

| Attempt | Case | A | B | B over A (medians) |
|---|---|---|---|---|
| 1 K/V only | code, depth 1 | 85.00 / 85.26 / 86.00 | 88.36 / 87.28 / 88.37 | +3.64 % |
| | prose, depth 1 | 74.61 / 77.93 / 76.73 | 79.73 / 79.47 / 78.68 | +3.57 % |
| | code, depth 2 | 86.95 / 87.96 / 87.40 | 89.78 / 90.32 / 89.76 | +2.72 % |
| | prose, depth 2 | 77.21 / 77.88 / 77.78 | 80.86 / 78.86 / 79.19 | +1.81 % |
| 3 compiled experts | code, plain | 66.94 / 71.01 / 71.33 | 74.80 / 74.51 / 74.68 | +5.17 % |
| | prose, plain | 63.59 / 71.37 / 70.95 | 74.78 / 74.20 / 74.87 | +5.40 % |
| | code, depth 1 | 85.65 / 86.33 / 87.00 | 92.05 / 92.35 / 91.75 | +6.63 % |
| | prose, depth 1 | 77.00 / 79.28 / 79.00 | 83.28 / 84.13 / 83.30 | +5.44 % |

`redlite-qwen4-server --mtp`, requests of `scripts/dev/qwen4_mtp_depth_bench.py`, attempt 3 off in both (tok/s):

| Attempt | Case | A | B | B over A (medians) |
|---|---|---|---|---|
| 2 vectorized argmax | code, depth 1 | 83.0 / 82.1 / 82.5 | 87.9 / 87.4 / 87.2 | +5.94 % |
| | italian, depth 1 | 66.1 / 66.5 / 66.8 | 68.8 / 69.4 / 69.3 | +4.21 % |
| | code, depth 2 | 83.9 / 84.6 / 85.7 | 89.9 / 90.0 / 89.9 | +6.26 % |
| | italian, depth 2 | 63.8 / 63.3 / 63.8 | 67.7 / 67.0 / 67.5 | +5.80 % |

Attempt 1 is under the 2 % bar in one of its four cases (prose at depth 2). In attempt 3 the first plain run of A is low on
both prompts; the medians do not depend on it. The single profile 1 run of plain prose after the series went the other
way (13.35 ms A, 13.71 ms B), while plain code gave 14.28 and 12.69.

The whole change against the build before it (23ffb92, a separate binary), CLI, same protocol:

| Case | Before | After | Gain (medians) |
|---|---|---|---|
| code, plain | 72.12 / 71.36 / 72.01 | 74.62 / 74.21 / 74.51 | +3.47 % |
| code, depth 1 | 85.43 / 85.01 / 86.35 | 92.58 / 92.90 / 91.26 | +8.37 % |
| prose, depth 1 | 78.17 / 78.55 / 77.70 | 83.32 / 83.30 / 83.68 | +6.59 % |
| code, depth 2 | 88.30 / 87.96 / 88.57 | 95.41 / 94.21 / 94.03 | +6.69 % |
| prose, depth 2 | 77.47 / 77.37 / 78.15 | 83.30 / 83.48 / 82.83 | +7.53 % |

Plain decode gains +3.5 % here against +5.2 % in the switch comparison, where only attempt 3 acts on it: read it as 3 to
5 %. The CLI had the vectorized argmax already, so attempt 2 is not in this table; it adds to the server only.

The general kernels did not get slower for carrying the constants: before against after with `RL_QWEN4_EX_SPEC=0`, code
63.04 / 71.04 / 71.58 against 71.28 / 71.49 / 71.63 (+0.63 %), prose 55.89 / 71.74 / 71.10 against 71.65 / 71.21 / 71.79
(+0.77 %).

Qwen3-Next shares `redmetal_topk.m` and the sampler, so it was compared too (IQ2_XXS, `redlite-generate --cache-mib full`,
23ffb92 against the branch): decode of 300 tokens 91.49 / 90.30 / 92.05 before, 92.67 / 93.01 / 92.11 after, the same text;
a prompt of 1405 tokens 1365.6 ms before and 1363.4 ms after, one of 20 tokens 202.6 and 204.6 ms (medians of five).

## Depth 2 against depth 1 after the change

`scripts/dev/qwen4_mtp_depth_bench.py`, the server, three alternated rounds, all answers identical. "Before" is the same
bench on the main build of 2026-12-22.

| Request | Depth 1 | Depth 2 | Depth 2 over 1 | Before |
|---|---|---|---|---|
| code | 79.0 / 92.2 / 93.4 | 94.8 / 93.9 / 94.6 | +2.6 % | +2.1 % |
| prose | 68.8 / 83.0 / 83.1 | 81.7 / 83.6 / 83.5 | +0.6 % | +0.7 % |
| code, thinking | 83.6 / 89.2 / 89.2 | 89.1 / 89.4 / 89.1 | -0.1 % | -0.7 % |
| italian | 72.6 / 72.4 / 72.7 | 69.7 / 70.8 / 70.7 | -2.6 % | -4.1 % |
| agent turn (28 tokens) | 82.4 / 82.5 / 81.2 | 89.2 / 82.6 / 84.5 | +2.5 % | +5.0 % |
| rewrite a file | 96.9 / 97.1 / 98.4 | 104.4 / 104.4 / 103.5 | +7.5 % | +5.2 % |
| json extraction | 97.4 / 95.2 / 95.8 | 102.0 / 102.0 / 104.5 | +6.5 % | +5.6 % |
| logic puzzle | 90.4 / 91.2 / 90.4 | 93.9 / 93.6 / 94.0 | +3.9 % | +2.7 % |

Geometric mean +2.56 % (before +2.0 %). Depth 2 still loses on Italian, so it stays opt-in. The gate's softmax was not
the cost (0.08 to 0.10 ms per call); the draft's argmax was a part of it, now gone. What is left is the second block step
itself: on Italian 251 passes ran 89 second steps and 67 of them were thrown away because the second draft was not sure
enough. All 340 drafts there scored the full output head (two ids of 98304 or more in the last 32 tokens), the slow case.
Not tried: a stricter bar on the first draft before the second step is run.

## Checks

On the code of the last kept change (eaafc4d), M4 Max 48 GiB:

- `scripts/dev/qwen4_metal_check.sh` (18432 MiB, not `--long`): every line OK. Metal against the CPU reference: worst logit
  1.82e-04 absolute (prefill of 68 tokens; 1.59e-05 over 24 decode steps), 0 argmax, expert set and block set mismatches.
  MTP verify against single steps: depth 1 59 rows and 39 states, depth 2 59 rows and 29 states, 0 not bit-identical.
- `scripts/dev/qwen4_server_check.py` with `--mtp`, with `--mtp --mtp-depth 2` and with `--state --mtp`: YES.
- `scripts/dev/local_ci.sh`: PASS (ruff, compileall, `make native`, `make sanitize`, `make test`).
- After the merge with the block score kernel (08947e5), same machine: `scripts/dev/qwen4_metal_check.sh --long` every line
  OK (600 and 2545 ids, the 2545 also in chunks of 1000 and 2048: 0 argmax, expert set and block set mismatches, worst logit
  1.42e-04 absolute; depth-2 MTP verify over the 2545 ids, 2544 rows and 1272 states, 0 not bit-identical), the three server
  checks YES again, `local_ci.sh` PASS, and Qwen3-Next's `scripts/regress_m4.sh MODEL --quick` on the IQ2_XXS file: pass=58
  fail=0 skip=0.
- New model-free checks: 40 K/V-only steps leave the block's saved state byte for byte equal to that of whole steps, and the
  next draft bit-identical, with a large and a tiny expert cache; the compiled kernels against the general ones over every type
  pair; the vectorized argmax against the plain loop on 3000 rows with ties, NaN and `-inf`. `redlite-qwen4-metal-test`
  and the CLI selftest also pass with `RL_QWEN4_MTP_KV=0`.

## Scope boundary

- Measured on one machine (Apple M4 Max 48 GiB, macOS 27.3.1, 100 W) and one file (ISTA-DASLab IQ3_S), full residency.
  Qwen3-Next: the comparison above and the quick regression suite, not the full `scripts/regress_m4.sh`. Nothing was measured on 24 GiB, on other chips, on UD-Q4_K_XL, Swift or IQ3_XXS builds, or with experts streamed from
  disk (the K/V-only step runs there in the synthetic test only; the compiled kernels serve GPU-routed decode only).
- Sampled (non-greedy) speed and decode speed past the indexer's top-k (position 2048) were not measured for this change
  (parity past 2048 is in the `--long` check above).
- The prefill path is unchanged; `mtp_fill` over a chunk could skip what follows its K/V too, not done.

