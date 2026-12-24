# dev87: an opt-in half-precision attention state for the native Qwen4 runtime

`RL_QWEN4_KV_F16=1`, or `--kv f16` on `redlite-qwen4-server`, `redlite-qwen4 generate` / `metal-parity` and
`redlite serve --qwen4 NAME --native`. The default is float32 and does not change. Measured on one Apple M4 Max 48 GiB
(macOS 27.3.1) on 2026-12-23, on one file: ISTA-DASLab IQ3_S with unsloth's n-gram table.

## What changed

- **Stored in half:** the K and V rows of the ten attention layers and of the MTP block. They are computed in float32 as
  before and rounded when stored: a chunk's K and V go to a float32 scratch and one kernel (`q4_kv_store`) rounds them
  into the caches, so decode, batched prefill, the MTP fill, the K/V-only MTP step and the MTP verify rows all store the
  same halves. In float32 there is no scratch and no extra dispatch.
- **Kept in float32:** the indexer's raw and pooled keys. Per position and layer they are 640 of 4,736 bytes (13.5 % of
  the state: 128 raw and 32 pooled floats against 1,024 of K and V), and they decide which blocks are attended, a
  discrete choice that rounding would move. At 262144 positions they are 1.72 GiB; halving them would save 0.86 GiB.
- **Bytes per position:** 29,568 in half against 52,096 in float32 (1.80 against 3.18 GiB per 65536).
- **Kernels:** every kernel that reads K or V takes its element type from the engine's `RL_KV` (dev74): the engine's
  decode and tiled prefill attention as they already were, and Qwen4's `q4_attn_score`, `q4_attn_out`,
  `q4_attn_gsplit`, `q4_attn_gsplit_g` and `q4_attn_gsplit_gb`. With `RL_KV` float the source after the preprocessor is
  the one before. `RL_KV_F16`, the Qwen3 switch, no longer has any effect on a Qwen4 process.
- **State files:** a stream saved in half has version 2 and is refused by a float32 session, and the other way round.
  The server also puts the precision in the model tag of the file names, so a `--state-dir` shared by both precisions
  finds only its own checkpoints. Float32 names and streams are unchanged.
- **Parity copy:** `rl_qwen4_metal_to_cpu` widens the halves into the float32 reference. The reference stays float32. This
  differs from dev74 on Qwen3-Next, whose CPU oracle rounds its K/V rows to half the same way.
- **Launcher:** the memory warning counts 1.375 GiB less per 65536 positions with `--kv f16` and suggests it when a float32
  context is too large. `--kv` with `--qwen4` and without `--native` is refused (it was ignored before).
- `redlite-qwen4 metal-parity` now prints the worst and mean KL of the logits against the CPU reference.

## Parity: f16 is not parity-exact

`scripts/dev/qwen4_metal_check.sh MODEL --long` with `REDLITE_QWEN4_CACHE_MIB=18432`, once without and once with
`RL_QWEN4_KV_F16=1`. The reference is the float32 CPU reference. Every run has 0 argmax mismatches and 0 block set
mismatches.

| Run | f32 | f16 expert set mismatches | f16 near-ties (router / block) | f16 KL worst | f16 worst logit abs |
|---|---|---|---|---|---|
| decode 24, prefill 5 / 16 / 24 / 512 | OK | 0, OK | 0 to 2 / 0 | 1.2e-07 | 3.7e-03 |
| long 600 | OK | **1, FAILED** | 14 / 0 | 2.7e-07 | 3.4e-03 |
| long 2545 (batch 512 and 2048) | OK | **18, FAILED** | 61 / 39 | 6.5e-08 | 2.5e-03 |
| long 2545 (batch 1000) | OK | **18, FAILED** | 61 / 39 | 3.0e-07 | 1.5e-02 |

The table was measured with the router tolerance of that day, 1e-04. With the 2e-04 of 2026-12-24
([REDLITE_DEV87_PARITY.md](REDLITE_DEV87_PARITY.md)) the 2545-id run in chunks of 2048 still fails: 7 expert sets differ
(gaps 2.45e-04 to 6.0e-03), 72 router and 39 block near-ties, KL worst 6.5e-08.

At f32 the worst KL is 3.1e-10, with 0 set mismatches. At f16 the strict expert-set check against the float32 reference
**fails** at long prompts. MTP verify at depth 1 and 2 (also over the 2545 ids, past the indexer's top-k) is bit-identical
to single Metal steps, and the greedy chat text (short prompt) is the CPU's, also with `--mtp` and depth 2.

**Diagnostic** (uncommitted build whose CPU reference rounds its K and V rows to half, dev74's way): the synthetic test
passes with no near-tie and f32-sized errors; the 600-id run passes (0 set mismatches, KL worst 3.9e-08); the 2545-id run
still has **1** expert set mismatch (from 18), worst layer rel 4.2e-03 against 3.7e-04 in f32, KL worst 1.7e-08. So
rounding explains most of the difference. It does not prove it explains the rest: the reference rounds values that
already differ from Metal's in float32, so some halves round the other way, but this was not isolated further.

dev74 met the same thing on Qwen3-Next: with the oracle rounding, its parity stayed strict, but the comparison with
llama.cpp failed its bounds on CF2 and half stayed opt-in. No llama.cpp comparison was run here.

Greedy text can differ between the precisions: the 400-token code answer below is repeatable at each precision and
differs between f32 and f16 from character 703.

## Model-free test

`redlite-qwen4-metal-test` runs the whole suite in float32, then in half. Bound against the float32 reference: 1e-3 of the
largest value in both. Worst seen in half: streams 6.6e-04, logits 6.9e-04, MTP block logits 6.3e-04 (in float32:
3.3e-05, 2.1e-05, 1.4e-05). The margin in half is about 1.45 times. One expert and one block near-tie (gaps 2.1e-04 and
1.5e-04) are followed and counted, with a limit of 1e-3; in float32 the sets must be equal. MTP verify, mark / rewind and
state round trips stay bit-identical in half, and each precision refuses the other's state stream.

**Float32 is unchanged:** a harness writing every logits row, the residuals and the saved state (400 synthetic ids, then
2545 ids of the real model with `--mtp` state) gives byte-identical files from the base commit 6ffd332 and this branch.

## Server, memory, needles

`qwen4_server_check.py --mtp` and `--state --mtp` with `RL_QWEN4_KV_F16=1`: all pass.

One cold prompt per context with `--mtp`, expert cache 18432 MiB, guard at 31 GiB of footprint and 1 GiB of swap growth,
then a second turn (300 tokens). Swap did not grow.

| Context, f16 | Prompt tokens | Idle / peak footprint GiB | Peak wired GiB (whole Mac) | Prompt tok/s | Turn 2 decode tok/s | Needles |
|---|---|---|---|---|---|---|
| 131072 | 128,421 | 17.75 / 23.46 | 27.67 | 649.5 | 67.2 | 3 of 3 |
| 196608 | 193,864 | 17.75 / 25.42 | 29.63 | 710.3 | 66.8 | 3 of 3 |
| 262144 | 254,484 | 17.75 / 27.39 | 31.65 | 650.6 | 63.7 | 3 of 3 |

f32 at 131072 peaks at 26.15 GiB (`docs/REDLITE_DEV87_CONTEXT.md`), 26.20 in the runs below. f32 at 262144 was not run.
The needles and the second turn are the only evidence past position 2545: no parity run reaches further.

## Speed

Same 21,579-token prompt at context 131072, one server per run, one warm-up discarded, then f32 f16 f16 f32 f32 f16,
30 s apart. Medians of three:

| | f32 | f16 |
|---|---|---|
| Prompt tok/s | 967.4 | 981.2 |
| Second-turn decode tok/s (300 tokens) | 82.3 (81.5 to 82.6) | 78.8 (70.3 to 80.0) |
| Short decode tok/s (400 tokens, code prompt, context 8192) | 92.9 (92.8 to 94.0) | 90.8 (88.0 to 91.7) |

f16 is not faster here. Decode was 2 to 4 % lower in the medians; the answers differ between precisions, so the MTP
acceptance differs too and these are not the same work token for token.

The Mac idle-slept between 15:47 and 16:14 CET, during the f16 parity run. No timing above comes from that window (the
parity tools' elapsed times are not benchmarks anyway).

## Default context

Unchanged: 131072 from 40 GiB of RAM, with either precision. 262144 with `--mtp` runs at f16 under the guard
(`--kv f16 --context 262144`), but it is not the default because f16 fails the strict parity check, nothing checks parity
past 2545 positions, and only a 48 GiB Mac was measured while the default applies from 40 GiB.

## Scope boundary

- One Apple M4 Max 48 GiB, one model file (ISTA IQ3_S). Nothing is claimed for 24 GiB or 40 GiB.
- f16 is opt-in and **not** parity-exact. No llama.cpp comparison, no agent suite, no quality measurement at f16.
- No parity run past 2545 positions at either precision here. No f32 run at 196608 or 262144.
- The indexer's keys stay float32.

## Checks on the final code

The three Qwen4 build scripts (0 warnings, the Metal test included), `make sanitize`, the 211 Python tests, ruff and
`scripts/dev/local_ci.sh` pass. The real-model f32 parity run above was made before the last edits, which touch only the
tie limit of the model-free test and a docstring of `redlite/cli.py`, not the runtime.
