# Red Lite dev86: Qwen4-35B-A3B, baseline and plan

Status: baseline measured; the launcher serves Qwen4 through llama.cpp (section 4), also as a sub-agent
(`redlite delegate`, [REDLITE_DEV86_SUBAGENT.md](REDLITE_DEV86_SUBAGENT.md)). Native port: the CPU reference is
checked against llama.cpp (stages 1 and 2); the Metal decode, the batched prefill, the tokenizer, the MTP block with
depth-1 speculation and a server exist (stages 3 to 5, sections 7 and 8), and the first part of the long-context
work is done (stage 6, section 9). The Metal path matches the CPU reference on two real files over short prompts
and on ISTA IQ3_S to 4248 positions. On ISTA IQ3_S with every expert resident it decodes about 72 tok/s, 84 to 86
with its MTP drafts on code, against llama.cpp's 77.8 without drafts and 105.2 with them, and reads a 1546-token
prompt at about 850 tok/s, where llama.cpp reads 3440 tokens at 1193 (stage 3 and section 7). `redlite serve --qwen4 --native` serves it behind the OpenAI API;
llama.cpp stays the default. Apple M4 Max 48 GiB (macOS 27.0.1), 2026-12-09/10 and 2026-12-18/20. No number here
is from a 24 GiB Mac, and none can be measured until another one is available: the M4 Pro 24 GiB test machine is
gone since 2026-12-20. What this page lists as not done for the native server (state checkpoints on disk, contexts
above 65536, half K/V) is dev87, release 0.11.0, which also made the two drafts of section 10 the launcher's
default: the dev87 rows of [README.md](README.md).

Goal: replace Qwen3-Coder-Next by Qwen4-35B-A3B (Qwen, 2026-12-04, Apache 2.0) for long autonomous coding tasks:
reasoning on, a context of at least 262K, and at equal memory a better file than a generic runner allows (24 GiB
Macs: 4 to 5 bit experts with the bounded expert cache; 48 GiB: 6 bit and a long context together).

## 1. The model (from the GGUF metadata of Unsloth's UD-Q4_K_XL)

- 40 layers: 10 x (3 Gated DeltaNet + 1 Qwen Sparse Attention, QSA), hidden 2048, plus one MTP layer (`blk.40`).
- MoE as in Qwen3-Next: F32 router, softmax, top-8 of 256 experts, renormalized, plus a sigmoid-gated shared expert.
  Expert width 512: one expert is 3 x (2048 x 512) weights, about 1.9 MB at 4.5 to 5.5 bits.
- 4 residual streams ("hyper-connections", low rank 256) replace the pre-norm residual and the output norm.
- QSA: 16 query / 2 KV heads of 256, an indexer (4 heads x 128, one pooled key per 4 tokens) picks 2048 tokens per
  query and layer, plus the unfinished block.
- An n-gram embedding table (PLE): 160,003,584 rows of 128 (IQ4_NL, 10.7 GiB), 16 rows read per token, added at
  layer 1. It stays on the SSD.
- Native context 1,048,576. Tokenizer `qwen4` (tiktoken-style merges), chat template with a reasoning effort.
- UD-Q4_K_XL payload: experts about 20.9 GiB (gate/up Q4_K or Q5_K, down Q5_K or Q6_K), everything else 2.2 GiB
  (Q8_0 dense, BF16 indexer, Q6_K head, IQ4_NL embedding).

## 2. Baseline with llama.cpp (3a4d304, Metal), M4 Max 48 GiB

| Measure | Result |
|---|---|
| UD-Q4_K_XL decode | 70 tok/s; 106 tok/s with MTP (2 drafts) |
| Prompt ingestion | 880 tok/s at 20K; 915 at 66K; 831 at 251K |
| Decode at 251K | 88 tok/s (MTP) |
| Needles in code (3 passphrases) | 3 / 3 at 66K and at 251K |
| Hard agent suite (pi, 64K, thinking, T 1.0), UD-Q4_K_XL | 12 / 12, 286 s and 291 s per run |
| The same, CG2 on Red Lite (dev85) | 12 / 12, 710 s and 984 s per run |
| Repo suite, UD-Q4_K_XL | 8 / 8 |
| UD-IQ3_XXS: hard / repo | 11 / 12 (one answer cut at the output limit) / 8 / 8 (one task 499 s) |

- **Memory at a 262K context (one slot):** UD-Q4_K_XL with MTP loads and ran the 251K prompt with no swap growth.
  UD-Q6_K_XL with MTP runs out of GPU memory at load, and loads at 131K. Without MTP it ran the 251K prompt too
  (3 / 3 needles, ingestion 922 tok/s, no swap growth), decoding at 50 tok/s against 88 for UD-Q4_K_XL with MTP.
- **Aider polyglot is not a fair measure here.** Thinking off, greedy: 31.5 % in two tries (CG2 59.8 %). With thinking,
  the first 14 Python exercises: 43 % (CG2 71 % on the same), 19.5K tokens per exercise. The answers are reasonable code
  in a format the hidden tests do not accept; Qwen3-Coder-Next knows these exercises. Stopped.
- **Our agent suites are saturated by Qwen4.** They do not show a 3 against 4 bit gap. Published KL against BF16:
  Bartowski (static, wiki.test) IQ3_XXS 0.170, Q4_K_M 0.059, Q6_K 0.031; Strata's table for Unsloth's dynamic files:
  UD-IQ3_XXS 0.034, UD-Q4_K_XL 0.015, UD-Q6_K_XL 0.012. Different methods; to be measured here with one method.

## 3. What a native port changes against Qwen3-Next

| Component | Status |
|---|---|
| Router, top-k, expert FFN, shared expert, the expert pool | same (256 experts, top-8, width 512) |
| DeltaNet recurrence, convolution, L2 norms | same |
| DeltaNet output gate, head pairing, tensor layout | sigmoid(z); value head h pairs key head `h % n_k`; `attn_qkv_gate`, `ssm_beta_alpha` |
| Attention projections, q/k norms, gate | same; partial RoPE (64 dims) |
| Residuals and norms | new: hyper-connection read (per-stream RMSNorm, low-rank sigmoid gate, mean) and write (`res_s += 2 sigmoid(inject_s) out`) |
| QSA indexer, pooled keys, top-k, attention over the picked tokens | new |
| PLE: n-gram hash, table rows from the SSD, gate, causal convolution | new |
| MTP | changed (4-stream input, a QSA block, its own head) |
| Tokenizer and chat template, reasoning in the server | changed |
| Expert quant types on Metal | new: Q4_K (gate/up), Q5_K, Q6_K; the CPU reference has them |
| Dense types | BF16 and IQ4_NL are new to the CPU reference |

Design notes taken from reading two MIT-licensed engines, llama.cpp (`src/models/qwen4exp.cpp`) and Strata
(`engine/metal`): gather the picked tokens for QSA instead of masking the whole KV cache; an 8-bit KV cache (Strata
reports KL 0.007 against fp16); fold the hyper-connection write into the next read; DeltaNet rollback for MTP by
re-running the recurrence over the accepted tokens; predict the next layer's experts with its router for the
prefetch; one read per expert. Red Lite's code stays its own.

## 4. `redlite serve --qwen4` (stage 0, implemented)

The launcher serves Qwen4 through a second pinned llama.cpp (`scripts/bootstrap_qwen4.sh`, commit `3a4d30417`, in
`.deps/llama.cpp-qwen4`); the oracle pin of Qwen3-Next is untouched.

```bash
scripts/bootstrap_qwen4.sh            # once: builds llama-server at the pinned commit
redlite download qwen4                # UD-Q4_K_XL, 36.2 GB in two parts (qwen4-24gb: UD-IQ3_XXS, qwen4-q6: UD-Q6_K_XL)
redlite download qwen4-mtp            # the MTP draft head, 2 GB
redlite serve --qwen4 --port 8080     # 48 GiB: UD-Q4_K_XL, 262144 context, MTP, thinking on
redlite setup-pi --qwen4 --port 8080  # adds the "redlite-qwen4" provider to pi
pi --provider redlite-qwen4 --model qwen4-35b-a3b
```

- **Defaults** are the measured ones: one slot, the file's context from the table above (262144 for UD-Q4_K_XL,
  131072 for UD-Q6_K_XL, MTP off above that), two MTP drafts, Qwen's thinking-mode sampling (temperature 1.0,
  top-p 0.95, top-k 20). Below 40 GiB of RAM it takes UD-IQ3_XXS at 32768, which is not measured.
- **Thinking** is on. The template knows the efforts `off`, `low`, `high` and `xhigh`; the server answers 400 to
  `minimal`, `medium` and `max`, so pi's provider entry maps only those four (pi clamps the others) and sets Qwen's
  non-thinking sampling for `off`.
- **Check, M4 Max:** with this server and provider the hard suite passed 6 / 6 in 208 s and the repo suite 4 / 4 in
  72 s (one run each, 80 requests, ingestion 934 tok/s, decode 101 tok/s). Within a session a request re-reads only
  the new tokens; a new session re-reads pi's 5.8K-token system prompt.
- **Any OpenAI client** can use `http://127.0.0.1:8080/v1` with the model id `qwen4-35b-a3b`. For another machine
  add `--host 0.0.0.0 --api-key-file FILE` (after this milestone: `redlite serve` passes it to llama-server or to the
  native server; it was `--engine-args --api-key-file FILE`, which still works): a key given on the command line
  (`--api-key KEY`) is visible to every user of the Mac in the process list, a key in a file is not.

## 5. Stages of the native port

1. **Done.** GGUF: split files, BF16 and IQ4_NL, the Qwen4 metadata arrays, the layer audit (section 6).
2. **Done on the CPU.** CPU reference of the whole graph, checked against llama.cpp activations, logits, router
   choices and greedy tokens (section 6). The MTP block is not in it yet.
3. Metal decode: dense kernels, K-quant expert kernels on the existing pool, hyper-connections, QSA, PLE.
   - **Implemented; real-model parity on two files, short prompts (stage 3b, `native/redmetal_qwen4.m`).** One token at a time with
     persistent state, behind `rl_qwen4` (not inside `rl_engine`). On the GPU: every matrix product (the engine's
     row kernels per quant type on weights wrapped in place from the mapped file), the hyper-connection reads and
     writes, the Gated DeltaNet, the attention with its indexer, the shared expert, the routed experts (the
     bounded expert cache of `redmetal_topk.m`) and the n-gram embedding's gate and convolution. On the CPU: the
     token embedding row and the n-gram table rows, the rotation's cos/sin, the router's softmax and top-k, the
     choice of the attended blocks. One GPU sync per layer, one for the head, one more per attention layer once
     the indexer selects; with every expert in the cache, one sync per token (GPU-routed decode, below).
     `redlite-qwen4-metal-test` (`scripts/build_qwen4_metal.sh`, in `make native`): a
     synthetic 16-layer `qwen4exp` GGUF with the real files' tensor types and their 4 residual streams, 40 tokens
     CPU against Metal, 31 past the indexer's top-k: router ids and kept blocks equal on every layer and token,
     streams within 2.56e-05 of the largest value, logits 2.25e-05, bit-identical after a reset (M4 Max).
   - **Real model, 2026-12-19 (M4 Max 48 GiB, macOS 27.0.1, expert cache 4096 MiB).** `scripts/dev/qwen4_metal_check.sh`
     against the CPU reference in the same process, on ISTA-DASLab's GSQ-RCO IQ3_S (`models/qwen4/ISTA-IQ3_S/...`, with
     UD-Q4_K_XL's part 2 as `--ple`) and on Unsloth's UD-Q4_K_XL (`models/qwen4/UD-Q4_K_XL/...`). Every run: argmax,
     router expert sets and kept blocks equal on every token and layer (no near-tie needed).

     | Run | Tokens | ISTA IQ3_S: worst layer rel / logit abs | UD-Q4_K_XL: worst layer rel / logit abs |
     |---|---:|---|---|
     | decode, token by token | 24 | 1.59e-06 / 1.395e-05 | 1.46e-06 / 1.049e-05 |
     | prefill in chunks of 16, then 4 decoded | 64 | 3.57e-06 / 3.096e-05 | 3.26e-06 / 4.065e-05 |
     | prefill in chunks of 5 (last one short), then 4 decoded | 28 | 1.36e-06 / 1.526e-05 | 1.58e-06 / 1.335e-05 |
     | prefill in one chunk, then 8 decoded | 68 | 5.24e-06 / 3.096e-05 | 7.36e-06 / 5.209e-05 |
     | chat answer, 35 prompt + 5 tokens, `generate` CPU and `--metal --batch 512` | 40 | the same text | the same text |

     The cache evicted in these runs (2427 and 1865 slots). Not covered on a real model: positions past the indexer's
     2048 tokens, so the block choice ran only in the model-free test, and any prompt longer than 68 tokens in a
     parity run (both covered later the same day: the long-context run below). The first run failed with chunks of 16: the expert slabs were not resident for the Qwen4 queue
     (`docs/WHAT_DID_NOT_WORK.md`); the fix attaches the pool's residency set, as the Qwen3-Next engine does.
   - **First speed measurement, not a tuned benchmark** (same Mac, same day, ISTA IQ3_S): `redlite-qwen4 generate
     --chat --metal --batch 512 --max-tokens 200 --cache-mib 17408`, a prompt of 1546 tokens (a C function to explain),
     three runs: prompt 103.4, 103.5, 103.4 tok/s, decode 32.9, 32.9, 32.9 tok/s, the same 200 tokens each time. The
     cache held every expert the runs used (9314 loads into 10315 slots, no eviction), and the prompt time includes
     loading them (11.1 GiB from the mapped file). llama.cpp on the same file and Mac
     (`benchmarks/m4max-dev86-qwen4-files.json`): 1101.7 tok/s on a 3440-token prompt and 110.7 tok/s decode on code
     with its MTP draft at depth 2; without MTP it was measured on UD-Q4_K_XL only, 75.1 tok/s
     (`benchmarks/m4max-dev86-qwen4-speculation.json`); this run's record: `benchmarks/m4max-dev86-qwen4-metal.json`.
     The native path is far from llama.cpp: about a tenth of its
     prompt speed, 0.30 of its decode speed with drafts and 0.44 of its draft-free figure on the other file, with one
     GPU sync per layer and token.
   - **Long context on a real model, 2026-12-19 (M4 Max 48 GiB, binary of ae19de3).** `redlite-qwen4 metal-parity`
     on ISTA IQ3_S (`--ple` UD-Q4_K_XL part 2), expert cache 17408 MiB, `--batch 512`, 2545 prompt ids
     (`tests/fixtures/qwen4_long_ids.txt`: `docs/REDLITE_DEV20_BATCHED_PREFILL.md` at 9c84a5e, tokenized with
     `--no-special`) then 6 decoded:
     `metal-parity: OK (2551 tokens, argmax mismatches 0, worst logit abs 1.144e-04, worst layer rel 1.10e-04, router
     near-ties 1, expert set mismatches 0, block near-ties 3, block set mismatches 0)`. The block choice ran from token
     2051 to 2550 on all 10 attention layers (5000 choices); at the last position 637 blocks were finished, 512 kept,
     125 dropped per layer. `scripts/dev/qwen4_metal_check.sh MODEL --long` (off by default) runs it, after the first
     600 of those ids with 8 decoded (decode attention over 600 positions on the kernels of attempt 1 below):
     `OK (608 tokens, argmax mismatches 0, worst logit abs 4.101e-05, worst layer rel 1.09e-04)` with a 4096 MiB cache
     and `OK (608 tokens, ..., worst logit abs 4.339e-05, worst layer rel 1.09e-04)` GPU-routed with 17408 MiB,
     every mismatch count 0.
   - **Decode time split (2026-12-19, M4 Max, ISTA IQ3_S, the speed command above, 199 decode steps, battery 80 %
     on a 100 W adapter).** `RL_QWEN4_PROFILE=1` (no extra syncs) times the CPU side with `mach_absolute_time` and
     sums the GPU start/end times of each step's command buffers; `RL_QWEN4_PROFILE=2` commits and waits after every
     stage and every matrix product (1032 command buffers per token, 0.008 ms floor each, so its sum is a little high).
     Per token, binary of ae19de3 (decode 32.75 tok/s):

     | Part | ms |
     |---|---:|
     | wall | 29.82 |
     | command buffers / waits | 81 / 41 |
     | GPU busy (sum of command buffer times) | 22.91 |
     | GPU idle between command buffers (span 29.58 less busy) | 6.67 |
     | CPU: router softmax + top-k / expert prepare / expert encode / release | 0.21 / 0.19 / 0.28 / 0.03 |
     | CPU: embedding row, n-gram rows, logits copy | 0.05 |
     | CPU: the rest (encoding, bookkeeping) | 0.63 |

     | GPU stage (profile 2) | matrix products ms | other kernels ms |
     |---|---:|---:|
     | n-gram embedding | 0.17 | 0.02 |
     | hyper-connection reads | 1.56 | 1.09 |
     | Gated DeltaNet | 2.19 | 2.02 |
     | indexer | 0.09 | 0.15 |
     | attention | 0.74 | **9.91** |
     | hyper-connection writes | | 0.29 |
     | router + shared expert | 1.48 | 0.10 |
     | routed experts | | 2.67 |
     | output head | 1.00 | 0.01 |

     Matrix products by weight type: F32 1.50 ms (281 MiB, 196 GB/s), Q8_0 2.46 ms (521 MiB, 222 GB/s), Q4_K 0.30 ms
     (99 MiB, 352 GB/s), Q5_K 1.16 ms (429 MiB, 388 GB/s), Q6_K 1.36 ms (529 MiB, 408 GB/s), IQ4_XS 0.44 ms (102 MiB,
     242 GB/s). The attention ran naive kernels (one thread per score, then one thread per head for the softmax)
     over about 1650 positions: 43 % of the GPU time. Next, the GPU idle time of the 41 syncs.
   - **Three optimization attempts, in that order** (each: model-free tests and `qwen4_metal_check.sh` on ISTA IQ3_S
     passed; speed with the command above, three runs, same text in every run, battery 80 %, 100 W adapter):

     | Attempt | Decode tok/s (three runs) | Prompt tok/s | Kept |
     |---|---|---|---|
     | baseline (ae19de3) | 31.03 (cold), 33.19, 32.75: median **32.75** | 103.55 | |
     | 1. decode attention on the engine's kernels | 47.28, 46.64, 46.62: **46.64** | 102.30 | yes |
     | 2. GPU-routed decode | 63.83, 62.56, 62.34: **62.56** | 109.04 | yes |
     | 3. concurrent encoders | 61.19, 61.10, 60.94: 61.10 | 109.38 | no |

     1. A decode step that attends every position (up to the indexer's 2048) runs the Qwen3-Next engine's decode
        attention as it dispatches it: `attn_gqa` up to 256 positions, above that dev35's grouped split-K
        `attn_gqa_split_g` and dev26's `attn_gqa_merge`. The K/V caches already had its layout (float rows of
        position, KV head, head_dim); `q4_attn_prep` also writes each head's gate as its own row. Prefill and steps
        past the indexer's top-k keep the naive kernels. Attention kernels 9.91 -> 1.49 ms per token, wall 29.82 ->
        21.03 ms. `RL_QWEN4_ATTN=0` restores the naive kernels.
     2. With every expert in the cache (17408 MiB on ISTA IQ3_S: 10240 of 10315 slots), the backend preloads them
        all at open (12.2 GiB from the mapped file; a run's wall time stays 18 to 19 s against 19 to 20 s), enables
        the pool's residency table, and dev21's `rl_route` picks each layer's top-k on the GPU and plans the expert
        executor; a non-resident pick sets the early-out flag at buffer 30 and fails the step. The token is one
        command buffer and one wait (the sparse attention layers past 2048 positions still sync for the CPU's block
        choice): wall 21.03 -> 15.71 ms, GPU busy 15.10 ms, CPU encoding 0.24 ms. The prompt is faster because its
        experts no longer load during the prefill. A smaller cache keeps the CPU router. `RL_QWEN4_GPU_ROUTED=0` for
        A/B.
     3. dev38's concurrent decode encoders (a buffer barrier after every dispatch except inside the groups {qkvz,
        ba}, {q, k, v}, {router, shared gate, shared up, shared scalar}, {n-gram key, value}): 61.10 against 62.56.
        Alternated single runs of both binaries then measured 58.89 / 61.45, 62.08 / 62.58 (route / concurrent; a
        third pair fell in a charger swap and is not counted): no gain beyond run-to-run noise. Reverted
        (`docs/WHAT_DID_NOT_WORK.md`).

     Checks on the kept code (2ae7f65): `qwen4_metal_check.sh --long` on ISTA IQ3_S with a 17408 MiB cache
     (GPU-routed): the four short runs, the 600-id run and `OK (2551 tokens, argmax mismatches 0, worst logit abs
     1.154e-04, worst layer rel 1.10e-04, router near-ties 1, expert set mismatches 0, block near-ties 3, block set
     mismatches 0)`, chat answer identical; `qwen4_metal_check.sh` on UD-Q4_K_XL with 4096 MiB (CPU router): the four
     runs OK (worst layer 3.59e-06, logits 4.065e-05, every mismatch count 0), chat answer identical.

     After attempt 2 the step is GPU-bound: 15.1 of 15.7 ms. The next candidates were the kernels themselves: the
     Gated DeltaNet recurrence (one thread per state row), the Q8_0 and F32 products (3.96 ms at about 200 GB/s
     against about 400 for the K-quants) and the hyper-connection reads (a chain of five small dispatches per layer).
   - **Second round on the decode kernels, 2026-12-19 (M4 Max 48 GiB, macOS 27.0.1, ISTA IQ3_S, 17408 MiB cache,
     GPU-routed, the speed command above, battery 76 to 78 % on a 100 W adapter).** One attempt per candidate, each
     measured in alternation against the binary before it (single runs of each, three pairs; the 200 generated ids
     were the same in every run of both binaries, and the same as the first round's), each one through
     `redlite-qwen4-metal-test` (also with its switch off) and `qwen4_metal_check.sh` on ISTA IQ3_S with 17408 MiB
     (every check OK, every mismatch count 0).

     | Attempt | Before: decode tok/s (three runs), median | After: decode tok/s (three runs), median | Prompt tok/s | Kept |
     |---|---|---|---|---|
     | 4. DeltaNet recurrence, a SIMD group per state row | d4abe54: 61.97, 62.92, 61.77: **61.97** | 66.70, 65.15, 65.25: **65.25** (+5.3 %) | 108.3 -> 118.6 | yes (8872d4c) |
     | 5. Q8_0 and F32 products, a threadgroup per row | 8872d4c: 65.39, 65.56, 65.47: **65.47** | 69.00, 70.01, 69.49: **69.49** (+6.1 %) | 118.6 -> 118.8 | yes (97671b2) |
     | 6. hyper-connection read fused (`hc_lo`, `up`, `hc_mix` in one dispatch) | 97671b2: 69.10, 69.18, 69.60: **69.18** | 70.75, 71.31, 69.81: **70.75** (+2.3 %) | 118.7 | no |

     4. `q4_dn_state_sg`: dev74's `dn_state_sg` with this model's gate arithmetic (sigmoid beta, softplus decay) and
        its `h % n_k` key-head pairing. A SIMD group per state row, 4 rows per threadgroup of 128 threads; lane l holds
        values l, l + 32, ... of the row in registers through a whole chunk (states of 32 to 128 values in steps of
        32), so the prefill gains too. DeltaNet kernels 2.02 -> 1.18 ms per token (profile 2), wall 15.71 -> 14.77 ms
        (profile 1). `RL_QWEN4_STATE_SG=0` restores one thread per row.
     5. `q4_rows_wide`: a threadgroup per row, each thread 8 values per step (a quarter of a Q8_0 block, read as four
        16-bit words, or two float4 of an F32 row), float4 activation loads, up to 256 threads for long rows (at least
        two steps per thread). It runs every F32 product (the float32 copies of the BF16 tensors among them) and the
        Q8_0 rows of 1024 values or more: `hc_*_down_inject` (8192 columns, 260 rows), `ffn_gate_shexp` and
        `ffn_up_shexp`, the Q8_0 `ssm_out` and `attn_output`. The Q8_0 rows of 256 and 512 values (`hc_*_up`,
        `ffn_down_shexp`) keep the engine's `rl_rows_q8`: the first form ran every Q8_0 product through it and gained
        nothing (65.99 against 65.48 tok/s, alternated), because `hc_*_up` (8192 rows of 256 values, one 32-thread
        group each) got slower: Q8_0 2.50 -> 3.03 ms in profile 2. With the 1024 bound: F32 1.52 -> 1.13 ms (194 ->
        261 GB/s), Q8_0 2.50 -> 2.21 ms (219 -> 247 GB/s), wall 14.77 -> 13.76 ms. `RL_QWEN4_ROWS_WIDE=0` restores
        the engine's kernels.
     6. `q4_hc_upmix` (decode, Q8_0 `up`): a SIMD group per hidden position computes the 4 rows of `up` that feed it
        (8 lanes per stream, the input `silu(lo / hc)` made on the fly), then the mixed value; group 0 writes the
        write weights. Five dispatches per read became three, the read's kernels 1.11 -> 0.61 ms in profile 2, but
        profile 1 gave the same wall time (13.754 against 13.763 ms) and a second set of three alternated pairs
        70.38 / 69.27 tok/s (+1.6 %); over all six pairs 70.57 against 69.22 (+1.9 %). Below the 2 % bar on the whole
        record, reverted (`docs/WHAT_DID_NOT_WORK.md`).

     Decode time split on the kept code (97671b2, the speed command, 199 steps, battery 77 %, 100 W). Profile 1: wall
     13.76 ms per token, one command buffer and one wait, GPU busy 13.18 ms, CPU encoding and bookkeeping 0.24 ms.
     Profile 2 (one command buffer per stage and per matrix product; its sum, 14.26 ms, is above the GPU busy time):

     | GPU stage (profile 2) | matrix products ms | other kernels ms |
     |---|---:|---:|
     | n-gram embedding | 0.17 | 0.02 |
     | hyper-connection reads | 1.36 | 1.11 |
     | Gated DeltaNet | 2.10 | 1.17 |
     | indexer | 0.06 | 0.15 |
     | attention | 0.74 | 1.49 |
     | hyper-connection writes | | 0.30 |
     | router + shared expert | 1.20 | 0.10 |
     | routed experts | | 3.29 |
     | output head | 1.00 | 0.01 |

     Matrix products by type: F32 1.13 ms (261 GB/s), Q8_0 2.21 ms (247 GB/s), Q4_K 0.30 ms (346), Q5_K 1.17 ms
     (386), Q6_K 1.37 ms (406), IQ4_XS 0.44 ms (242). **Speed of the kept code:** nine runs over the session (the
     three of attempt 5 and the six of attempt 6's baseline), decode 69.00 to 70.63 tok/s, median **69.27**; prompt
     118.2 to 119.0, median **118.8** tok/s (1546 tokens). From 62.56 at the start of the round (the first round's
     figure; 61.97 in this round's own baseline runs). llama.cpp without MTP was measured on UD-Q4_K_XL only (75.1
     tok/s, another file); with MTP on this file 110.7.

     Largest stages left: the routed experts (3.29 ms, the expert executor of `redmetal_topk.m`, shared with
     Qwen3-Next), the DeltaNet products (2.10 ms: `attn_qkv_gate` and `ssm_out`, K-quants and IQ4_XS near their
     bandwidth), the hyper-connection reads (2.47 ms; fusing the chain did not pay) and the attention kernels (1.49
     ms). Not tried: a BF16 row kernel (the copies are now read at 261 GB/s), a Q8_0 kernel for 256-value rows that
     beats `rl_rows_q8` with 4 rows per SIMD group.

     Checks on the kept code (97671b2): `qwen4_metal_check.sh --long` on ISTA IQ3_S with 17408 MiB (GPU-routed): the
     four short runs, the 600-id run (logits 4.05e-05, layer 1.15e-04) and `OK (2551 tokens, argmax mismatches 0, worst
     logit abs 1.173e-04, worst layer rel 1.15e-04, router near-ties 1, expert set mismatches 0, block near-ties 1, block
     set mismatches 0)`, chat answer identical; `qwen4_metal_check.sh` on UD-Q4_K_XL with 4096 MiB (CPU router): the
     four runs OK (worst layer 4.86e-06, logits 4.435e-05, every mismatch count 0), chat answer identical. `make
     native` with zero warnings, `make test` (156 tests) and the ruff check pass. Not run: `make sanitize` (no GGUF
     reader or fixture changed), the Qwen3-Next regression (no Qwen3-Next binary links `redmetal_qwen4.m`).

     **Independent rerun** from another checkout at 3e86de5 (the docs commit on top of 97671b2), 2026-12-20 02:23 to
     02:49, same file (ISTA IQ3_S), 17408 MiB cache, battery 60 to 67 %, `pmset` reading a 70 W adapter.
     `qwen4_metal_check.sh MODEL --long`: all seven checks OK; the 2551-token run `OK (argmax mismatches 0, worst
     logit abs 1.173e-04, worst layer rel 1.15e-04, router near-ties 1, expert set mismatches 0, block near-ties 1,
     block set mismatches 0)`, chat answer identical. Then the speed command three times: decode 60.12 (the first run
     after the check, cold), 70.53 and 68.87 tok/s; prompt 101.75, 119.35 and 119.35 tok/s; the same 200 generated
     ids in all three runs. The two warm runs agree with the 69.27 / 118.8 above. Current figure of the native
     decode: about 69 tok/s on one file, every expert resident, no MTP; llama.cpp on the same file decodes about 110
     tok/s with the MTP draft (110.7, depth 2).
   - **Third round, 2026-12-20 03:00 to 03:40 (M4 Max 48 GiB, macOS 27.0.1, ISTA IQ3_S, 17408 MiB cache, GPU-routed,
     the speed command above with `--threads 12`, battery 80 %; `pmset` read a 70 W adapter for attempts 7 to 9 and
     100 W from attempt 10 on).** Five attempts, one change each, each measured in alternation against the binary
     before it (single runs, three pairs; six for attempts 10 and 11), each through the model-free tests (also with
     its switch off) and `qwen4_metal_check.sh` on ISTA IQ3_S with 17408 MiB (every check OK, every mismatch count
     0). The 200 generated ids were the same in every run of every binary. The profile 1 of the decode had shown the
     step to be GPU-bound, so the round first took the prompt, which was 6 times slower than llama.cpp: a prefill
     attempt is kept when the prompt median gains more than 2 % and `RL_QWEN4_PROFILE=3` (profile 1 of the prefill
     chunks) shows less time per chunk; a decode attempt when the decode median gains more than 2 % and profile 1
     shows less time per token.

     | Attempt | Before: medians (runs) | After: medians (runs) | Kept |
     |---|---|---|---|
     | 7. prefill products by the MPS GEMM | d430560: prompt **117.68** (118.01, 117.01, 117.68), decode 69.65 | prompt **651.93** (656.19, 642.74, 651.93), decode 68.79 | yes (f2f9cfc) |
     | 8. prefill attention on `attn_fa_b2` | f2f9cfc: prompt **656.73** (656.92, 656.73, 615.28), decode 69.03 | prompt **754.05** (773.21, 754.05, 739.35), decode 68.94 | yes (0357c56) |
     | 9. prefill router on GCD threads | 0357c56: prompt **763.94** (765.30, 763.94, 757.28), decode 69.00 | prompt **838.27** (852.01, 838.27, 825.99), decode 70.41 | yes (efb4c2e) |
     | 10. decode FFN in fewer dispatches | efb4c2e: decode **69.02** (70.28, 68.97, 69.07, 69.01, 69.02, 68.97) | decode **70.62** (70.66, 71.45, 70.49, 70.52, 71.78, 70.57), +2.3 % | yes (f343f67) |
     | 11. BF16 matrices read in place by the decode rows | f343f67: decode **70.76** (70.83, 70.43, 70.61, 70.68, 71.80, 71.22) | decode **70.90** (70.83, 71.00, 72.05, 70.89, 70.84, 70.90), +0.2 % | no |

     7. Every product of a chunk of 32 tokens or more, as the Qwen3-Next prefill's `enc_gemm` does it: the matrix
        dequantized to float32 by the engine's `rl_dq_*` kernels into one private scratch buffer (an F32 matrix is
        used as it is), then `MPSMatrixMultiplication`. Profile 3 at the baseline: 3481 ms per 512-token chunk, the
        batched row kernels most of it (Q5_K 1544 ms, the DeltaNet products 1800 ms); after: 775 ms. The streams of
        the model-free test move from 2.06e-05 to 2.74e-05 (bound 1e-03), the real-model check from 5.24e-06 to
        1.57e-05 worst layer on the 512-token chunk. `RL_QWEN4_GEMM=0` for A/B.
     8. A chunk whose tokens all attend every position (up to the indexer's top-k) runs dev65's tiled `attn_fa_b2`
        (16 tokens by one query head per threadgroup, key blocks of 32) on the same K/V and gate layout; the K/V
        caches gained 32 padding positions for its whole key blocks. Attention kernels 92 -> 8.9 ms per chunk. The
        model-free test does not reach it (its head size is not 256); the real-model check does (chunks of 16, 5 and
        68 tokens). `RL_QWEN4_ATTN_FA=0` for A/B.
     9. The CPU router of a chunk (softmax and top-k of each token's 256 logits) on GCD threads, 16 tokens per job,
        same choices: router 52 -> 10.7 ms per chunk, chunk 505 -> 454 ms. `RL_QWEN4_PAR_ROUTER=0` for A/B.
     10. Decode only, three fusions in the FFN: the router and the shared expert's scalar gate in one `q4_rows_wide`
        dispatch; the shared expert's gate, up and SiLU in one (`q4_sh_gu`); the routed experts' down projection,
        weighted sum and the hyper-connection write in one (`redmetal_topk_down_hc` in `redmetal_topk.m`, dev75's
        `down_tail` with Qwen4's write in place of the residual add). Five dispatches fewer per layer. Profile 1: 13.81
        -> 13.72 ms per token. `RL_QWEN4_FFN_FUSE=0` for A/B.
     11. The decode rows of the BF16 matrices (`attn_k`, `attn_v`, the indexer projections, `ssm_beta_alpha`, the
        n-gram key and value, `output_hc_*`: 241 MiB of float32 copies per token on this file) read the mapped BF16
        in place, half the bytes, the same sums (bit-identical in both tests). Profile 1: 13.75 -> 13.48 ms, GPU busy
        13.21 -> 12.91 ms, but the decode median moved 0.2 %. Below the bar, reverted
        (`docs/WHAT_DID_NOT_WORK.md`).

     Not retried: concurrent encoders and the fused hyper-connection read. Other attempts considered and not made: the
     gate/up lanes of the expert executor (16, the default, measured 72.55 tok/s in one run against 71.39 with 8,
     70.42 with 32 and 69.16 with 4).

     **Speed of the kept code (f343f67), 2026-12-20 03:36 to 03:41, battery 80 to 79 %, 100 W.** Same command and
     prompt (1546 tokens, 200 generated), three runs each:

     | File | Cache | Prompt tok/s | Decode tok/s |
     |---|---|---|---|
     | ISTA IQ3_S (`--ple` UD-Q4_K_XL part 2) | 17408 MiB: 10240 of 10315 slots | 637.30 (first after the other file), 849.26, 851.28: **849.26** | 70.26, 70.86, 71.13: **70.86** |
     | UD-Q4_K_XL | 22528 MiB: 10240 of 10261 slots | 587.82, 586.61, 585.56: **586.61** | 64.33, 64.30, 64.42: **64.33** |

     UD-Q4_K_XL needs about 22.0 GiB for every expert (20.9 GiB of experts in 2.2 MiB slots); 24576 MiB gave 10240 of
     11194 slots and the same speed. Three more runs of it with 22528 MiB: decode 64.54, 64.09, 63.79, prompt 585.4 to
     588.1. On the bench's code prompt (54 tokens, 400 generated, ISTA IQ3_S): decode 69.57, 71.47, 70.97.

     **llama.cpp on the same file, the same hour** (3a4d304 on Metal, `llama-server` as `redlite serve --qwen4` starts
     it, context 32768, `--ple` UD-Q4_K_XL part 2, `scripts/dev/qwen4_bench.py`, battery 80 to 79 %, 100 W):

     | Server | Prompt tok/s (3440 / 25629 tokens) | Decode code / prose tok/s (median of 3, 400 tokens) | Resident |
     |---|---|---|---|
     | no MTP | 1192.9 / 1142.6 | **77.8** / 77.9 | 20.88 GiB |
     | MTP, depth 2 | 1145.8 / 994.5 | **105.2** (242 of 313 drafts) / 86.4 (207 of 382) | 23.72 GiB |

     Native against llama.cpp without MTP on this file: decode 70.97 / 77.8 = 0.91 at a short prompt (70.86 after the
     1546-token prompt), prompt 849 / 1193 = 0.71 (prompt lengths differ: 1546 against 3440 tokens). With the MTP
     draft llama.cpp decodes code 1.48 times faster; the native backend has no MTP yet.

     Time split on the kept code (f343f67, the speed command, battery 78 %, 100 W). Decode, profile 1: wall 13.72 ms
     per token, one command buffer and one wait, GPU busy 13.18 ms. Profile 2 (a command buffer per stage and per
     product; sum 13.86 ms):

     | GPU stage (profile 2) | matrix products ms | other kernels ms |
     |---|---:|---:|
     | n-gram embedding | 0.17 | 0.02 |
     | hyper-connection reads | 1.43 | 1.17 |
     | Gated DeltaNet | 2.14 | 1.17 |
     | indexer | 0.06 | 0.15 |
     | attention | 0.76 | 1.48 |
     | hyper-connection writes | | 0.16 |
     | router + shared expert | 1.00 | |
     | routed experts (with the write of the FFN branch) | | 3.12 |
     | output head | 1.01 | 0.01 |

     Matrix products by type: F32 1.02 ms (289 GB/s), Q8_0 2.24 ms (225 GB/s), Q4_K 0.31 ms (336), Q5_K 1.19 ms
     (379), Q6_K 1.38 ms (403), IQ4_XS 0.45 ms (238). In the routed experts, `rl_route` takes about 0.5 ms per token
     and the expert kernels read about 10 MB per layer at about 150 GB/s: the largest part left, in the executor
     shared with Qwen3-Next. Prefill, profile 3 (four chunks of up to 512 tokens): 454 ms per chunk, 41 syncs, GPU
     busy 417 ms, CPU router 10.5 ms; profile 4 put about 172 ms of each chunk in the routed experts (the batched
     expert executor), 97 ms in the DeltaNet products and 48 ms in the DeltaNet kernels.

     Checks on the kept code (f343f67): `qwen4_metal_check.sh --long` on ISTA IQ3_S with 17408 MiB (GPU-routed): the
     four short runs (worst layer 1.90e-05, logits 1.152e-04), the 600-id run `OK (608 tokens, argmax mismatches 0,
     worst logit abs 9.632e-05, worst layer rel 1.50e-04, router near-ties 1, expert set mismatches 0, block near-ties
     0, block set mismatches 0)` and `OK (2551 tokens, argmax mismatches 0, worst logit abs 1.221e-04, worst layer rel
     8.42e-04, router near-ties 3, expert set mismatches 0, block near-ties 1, block set mismatches 0)`, chat answer
     identical. The worst layer of the long run is one token (1810, layer 28); the same run with `RL_QWEN4_GEMM=0`
     gives `worst layer rel 9.95e-05, router near-ties 2, block near-ties 2`, every mismatch 0: the MPS GEMM's float
     sums differ more from the CPU reference's double sums than the row kernels do, within the bound.
     `qwen4_metal_check.sh` on UD-Q4_K_XL with 4096 MiB (CPU router): the four runs OK (worst layer 1.28e-05, logits
     1.640e-04, every mismatch count 0), chat answer identical; the same with 22528 MiB (GPU-routed, so the fused
     expert tail on Q4_K / Q5_K / Q6_K experts): the same four results, decode 1.26e-06, chat answer identical.
     `scripts/dev/local_ci.sh` printed `LOCAL CI: PASS` on d5114d7 (the docs commit on top of f343f67). Since
     f343f67 adds a kernel to `redmetal_topk.m`, which Qwen3-Next links, `scripts/dev/quick_parity.sh` ran on the
     reference IQ2_XXS file at d5114d7: engine parity, GPU-routed parity, logits against llama.cpp and the greedy
     ids all PASS. Not run: the full `regress_m4.sh`.
   - **Bounded expert cache, 2026-12-20 05:10 (M4 Max 48 GiB, binary of b020e24, ISTA IQ3_S, the speed command
     above with `--cache-mib 4096` or `8192`, three alternated runs each, battery 77 % and 100 W at the start and the
     end).** The file stays in the page cache of a 48 GiB Mac, so the expert loads are memory copies, not SSD reads:
     this is not a 24 GiB measurement. The 200 generated ids were those of the 17408 MiB run in all six runs.

     | Cache | Slots | Expert loads (evictions) | Bytes loaded | Prompt tok/s | Decode tok/s |
     |---|---|---|---|---|---|
     | 4096 MiB | 2427 | 38848 (about 36400) | 49.5 GB | 641.61, 640.98, 640.39: **640.98** | 45.64, 45.07, 44.57: **45.07** |
     | 8192 MiB | 4854 | 29001 (about 24100) | 37.0 GB | 591.24, 586.02, 582.37: **586.02** | 48.59, 48.23, 47.90: **48.23** |
     | 17408 MiB (third round, for comparison) | 10315 | 10240 (none) | 13.1 GB | **849.26** | **70.86** |

     8323 GPU syncs over the 1745 tokens with both bounded caches, 40 per decode step: the CPU router picks and loads
     each layer's experts, so the GPU-routed decode is off. The prompt is faster with 4096 than with 8192 MiB in all three pairs: not
     explained.
   - **Fourth round on the decode kernels, 2026-12-20 05:51 to 05:58 (M4 Max 48 GiB, ISTA IQ3_S, 17408 MiB cache,
     the speed command, battery 77 to 76 %, 100 W).** Same rules as the third round (model-free tests also with the
     switch off, `qwen4_metal_check.sh` on ISTA IQ3_S with 17408 MiB, every check OK and every mismatch count 0;
     three alternated pairs; kept only above 2 % with less time per token in profile 1). The 200 ids were the same in
     every run.

     | Attempt | On: decode tok/s | Off: decode tok/s | Profile 1 wall on / off | Kept |
     |---|---|---|---|---|
     | 12. hyper-connection read fused (`q4_hc_upmix`, `RL_QWEN4_HC_FUSE`) | 71.59, 71.22, 71.19: **71.22** | 71.38, 71.74, 71.29: **71.38** | 13.567 / 13.737 ms | no |
     | 13. `rl_route` in one SIMD group (`q4_route`, `RL_QWEN4_ROUTE_SG`) | 71.81, 72.32, 72.06: **72.06** | 70.68, 70.89, 71.30: **70.89** (+1.65 %) | 13.477 / 13.638 ms | no |

     12. `hc_lo`, the Q8_0 `up` product and `hc_mix` in one dispatch for one token (160 dispatches fewer per token).
         Profile 2: the read's other kernels 1.13 -> 0.61 ms, its products 1.39 -> 1.61 ms (the fused product read
         `up` at 210 GB/s against 231). The same idea had been measured once before the third round (+1.9 %).
     13. Each lane keeps 8 of the 256 router logits in registers, so the 8 top-k rounds need no threadgroup memory and
         no barrier; the same choice (largest logit, ties to the lower index) and the same weights. About 0.16 ms per
         token. Both reverted; `docs/WHAT_DID_NOT_WORK.md` has the rows.
   - Still planned: `rl_engine` learns the second architecture, so the server, the sampler, `redlite-generate` and
     the state checkpoints stay the ones Red Lite has; its CPU backend for Qwen4 is `redlite_native_qwen4.c`.
   - The dense GEMV kernels already read F32, Q8_0, Q4_K, Q5_K, Q6_K, IQ2_XXS and the IQ3 family with IQ4_XS. The
     BF16 and F16 tensors are converted to float32 when the backend opens: 130 MiB on UD-Q4_K_XL (indexer
     projections, `ple_key` / `ple_value`), 241 MiB on ISTA-DASLab's IQ3_S (also `attn_k`, `attn_v`,
     `ssm_beta_alpha`, `output_hc_*`). Reading the BF16 in place in the decode rows halved those bytes but did not
     move the decode speed (third round, attempt 11, reverted); the copies are far from the 4 GiB limit.
   - **Open check without the GPU (model-free parity only, not run on a real model).** `rl_qwen4_metal_check` holds
     every check of `rl_qwen4_metal_open` that needs no device: shape limits, each dense matrix of each layer (row
     kernel, or a float32 copy within 4 GiB; an error names `blk.N.ROLE.weight` and the type), the routed expert
     tensors sliced per expert by the expert cache's map, a decoder for each layer's gate/down pair (IQ2_XS with
     IQ1_M is refused at open; before, the expert pool refused it at the first token). `redlite-qwen4 audit` lists
     every dense role over all layers with its types and how Metal reads it, and on macOS runs the check. Results,
     tensor directories only (M4 Max, 2026-12-19):

     | File | Dense types | Float32 copies | Routed expert pairs (gate/up, down) | Open check |
     |---|---|---|---|---|
     | ISTA-DASLab GSQ-RCO IQ3_S (`--ple` UD-Q4_K_XL part 2) | Q8_0, IQ4_XS, Q4_K, Q5_K, Q6_K, F32 in place; BF16 copied | 241 MiB | IQ2_XXS/IQ3_S, IQ1_M/IQ3_S, IQ2_XXS/IQ2_S, IQ2_XS/IQ3_S, IQ2_S/IQ3_S, IQ3_S/IQ3_S, IQ3_XXS/IQ3_S, IQ3_S/IQ3_XXS | OK |
     | Unsloth UD-Q4_K_XL | Q8_0, Q6_K, F32 in place; BF16 copied | 130 MiB | Q4_K/Q5_K, Q4_K/Q6_K, Q5_K/Q6_K | OK |

     Every one of those type pairs runs in `redlite-qwen4-metal-test` (the fixture's 15 pairs include them; Q4_K with
     Q6_K down was added for UD-Q4_K_XL's layers 16 to 23), and the test now has 4 residual streams as the files do.
   - **Done (model-free):** the routed-expert decoder (`rl_iq3_group8`, `rl_iq3_dot32`, `rl_iq3_dot32_2`) reads
     Q5_K and Q6_K besides Q4_K and Q8_0: with the IQ3 types it had, that is every expert type of the three
     Unsloth files (gate and up always share a type). On the CPU it equals the dense dequantizers bit for bit
     (64 random blocks each). On Metal, `redlite-engine kernel-selftest` now runs the expert executor on synthetic
     experts of eleven gate/down type pairs, the files' own among them, against the CPU decoder (worst relative
     error 2.1e-7 on the M4 Max). That test covers the decode executor; the batched-prefill and two-row kernels
     decode through the same functions but have not run with these types.
   - **Done (model-free), for ISTA-DASLab's GSQ-RCO builds:** the routed-expert decoder reads IQ2_XXS on the CPU
     (bit-identical to the dense dequantizer, 64 random blocks) and in Metal; the CPU quant reference reads IQ2_XS
     and IQ1_M rows, so `redlite-qwen4` reads those builds' experts. The Metal executor test now covers 26
     gate/down type pairs, the 15 of the IQ3_XXS and IQ3_S builds among them: worst relative error 2.68e-07
     against the CPU decoder (M4 Max).
   - New kernels: the hyper-connection read and write, the DeltaNet differences behind flags (head pairing,
     sigmoid gate, the L2 norm), RoPE on part of the head, the block scores and the attention over the kept
     tokens. The n-gram rows are read on the CPU (16 rows of 72 bytes per token).
   - **Tokenizer (test plan H7, the tokenizer part): done.** `redlite_native_tokenizer` accepts
     `tokenizer.ggml.pre = qwen4`; `redlite-qwen4 tokenize` and `redlite-qwen4 generate` (greedy, `--chat` builds one
     user turn with thinking off). `scripts/dev/qwen4_tokenizer_check.sh`: 71 lines in three modes identical to
     llama.cpp at the Qwen4 pin on UD-Q4_K_XL and on ISTA-DASLab's IQ3_XXS (M4 Max, CPU). The chat template is not
     rendered natively beyond that one-turn prefix.
4. Batched prefill. **Implemented; real-model parity on two files, short prompts** (`rl_qwen4_metal_prefill`,
   `native/redmetal_qwen4.m`; results and speed in stage 3 above):
   a chunk of tokens goes through the stack layer by layer; every matrix product over the whole chunk (the
   `rl_rowsb_*` kernels of the Qwen3-Next prefill; from 32 tokens on, dequantized to float32 and the MPS GEMM since
   the third round), the experts as (expert, token) pairs through the batched expert
   executor, the element-wise and per-head kernels in one dispatch per chunk. Still per token inside a dispatch: the
   DeltaNet convolution and recurrence (a thread per channel or state row steps through the chunk). The attention
   runs the tiled `attn_fa_b2` while every token attends every position, else naive kernels over each token's kept
   positions. On the CPU between syncs: router top-k (on GCD threads) and block choice. GPU syncs per chunk: one per layer, one per attention layer once a token passes the indexer's top-k, one
   for the head, one per extra expert group when a small cache splits the chunk's experts.
   - `redlite-qwen4-metal-test`: on the synthetic GGUF (blocks of 2, and of 4 with a 2 MiB expert cache), 40 tokens
     in chunks of 1, 3, 8, 16 and 40 then 8 decode steps: router ids and kept blocks equal to the Metal decode's,
     streams and logits within 3.8e-5 of the decode and of the CPU reference, bit-identical after a reset; decode
     itself unchanged bit for bit (M4 Max). Since the residency fix also a fresh backend on a fixture of 64 experts
     per layer: 16 one-token chunks, then one chunk of 24 whose expert plans span more than three slabs, one of them
     new (before the fix: streams after layer 5 off by 2.5e-01).
5. MTP: the block on the CPU and on Metal, depth-1 speculation in `generate --metal --mtp` with the greedy ids
   unchanged (section 7; 85.7 against 72.3 tok/s on the speed prompt, ISTA IQ3_S, every expert resident). The
   server (template, reasoning, tool calls, prefix reuse): section 8. Not yet: depth 2, state checkpoints on disk.
6. Long context: 8-bit or half KV, selection cost at 262K and beyond. **First part done** (section 9): past 2048
   positions the block choice runs on the GPU, the decode is one command buffer per token again, the attention over
   the kept blocks runs on split-K kernels and the MTP verify works there; 67 tok/s at 20K positions, 78 with
   `--mtp` (M4 Max, ISTA IQ3_S). Half or 8-bit KV and contexts above 65536 are not done.
7. 24 GiB: bounded cache with 4 to 5 bit experts against the 3-bit file; Red Lite mixes. Not runnable for now: it
   was planned on the M4 Pro 24 GiB, which is gone since 2026-12-20, and needs another 24 GiB Mac.

Each stage keeps the project's rule: a CPU reference, a parity tool, and a real-model run before "validated".
What the port has to beat on 48 GiB is the table of section 2: 106 tok/s decode and 880 to 915 tok/s ingestion.

## 6. Stages 1 and 2: the native CPU reference (`redlite-qwen4`)

`native/redlite_native_qwen4.[ch]` is the whole Qwen4 graph in portable C, one token at a time with persistent
state, on the shared GGUF reader and quant reference. It is the oracle the Metal stages will be compared with, as
`rl_engine`'s CPU backend is for Qwen3-Next. It is not a runtime: it decodes about 2.6 tokens per second.

```bash
bash scripts/build_qwen4.sh                       # redlite-qwen4 + redlite-qwen4-offline-test (model-free)
.deps/redmetal/redlite-qwen4 audit MODEL          # hyper-parameters, layer kinds audited from tensor names, types
.deps/redmetal/redlite-qwen4 parity MODEL --tokens IDS --ref DUMP --router-ref ROUTES --sel-ref BLOCKS
.deps/redmetal/redlite-qwen4 greedy MODEL --tokens IDS --max-tokens N
scripts/dev/qwen4_parity.sh MODEL [--long]        # the checks below, against llama.cpp at the Qwen4 pin
```

What was added to shared code:

- `rl_gguf_model_open` binds `qwen4exp.*` scalars to the fields it binds for `qwen3next.*`; a key that is an array
  there stays unbound. `rl_gguf_meta_u64s` returns the integers of one metadata key (the per-layer arrays, the
  n-gram hash constants). The GGUF fuzz calls it on every input and requires it to agree with the accepted directory.
- `rl_quant_dequant_row` / `rl_quant_row_dot` read IQ4_NL (rows of 32 values in 18 bytes) and BF16;
  `rl_gguf_row_bytes` knows IQ4_NL.
- The n-gram table is taken from the model file, from `--ple FILE`, or from part 2 of a split GGUF.
- The oracle tool (`scripts/dev/ref_llama`) captures Qwen4's names (`model.input_embed`, the 8192-wide `l_last-N`)
  and writes every layer's router top-k (`--router-out`) and the blocks each attention layer keeps (`--sel-out`)
  per token. `REDLITE_REF_NAME` names its binary, so the
  Qwen4 oracle (`redlite-ref-llama-qwen4`) sits next to the pinned one.

The graph, as implemented (formulas in the header comment and the source):

| Piece | What it computes |
|---|---|
| Residual | 4 streams of 2048, all starting as the token embedding; no pre-norm, no output norm |
| Read (before each block, and before the head) | `xn_s = RMSNorm(res_s) * gamma_s`; `lo = W_down_inject xn / 4`; `mixed = mean_s(xn_s * sigmoid(W_up silu(lo[0:256])))` |
| Write (after each block) | `res_s += 2 sigmoid(lo[256 + s]) * out` |
| Gated DeltaNet | one projection gives q, k, v and the output gate z; causal conv 4 + SiLU; q, k as `x / sqrt(sum x^2 + eps)`; value head h with key head `h % 16`; `RMSNorm(o) * sigmoid(z)` |
| Attention | 16 heads of [query, gate], 2 KV heads; RMSNorm on q and k; RoPE on the first 64 of 256 dims; `out = W_o (attn * sigmoid(gate))` |
| Selection | one indexer key per token; a block of 4 is pooled (mean, RMSNorm, RoPE at its first token); the query scores blocks by `sum_h relu(q_h . k) / sqrt(128)`; the 512 best blocks plus the unfinished one are attended; up to 2048 tokens everything is |
| MoE | as Qwen3-Next: softmax router, top-8 renormalized, shared expert times `sigmoid(gate_inp . x)` |
| n-gram embedding (layer 1) | 16 rows of 128 from the table, hashed from the token and its two predecessors (`<|endoftext|>` cuts the window); a gate per stream; plus a depthwise causal convolution (kernel 4, dilation 3) of its own history |

### Checks (Apple M4 Max 48 GiB, llama.cpp 3a4d304 on Metal as the oracle; UD-Q4_K_XL unless a row names another file)

| Check | Result |
|---|---|
| 9 tokens, every layer's residual, the final read, logits | same argmax 9 of 9; worst logit difference 5.2e-6; worst layer 7.8e-7 relative |
| 48 tokens of a document | same argmax 48 of 48; logits 8.8e-6; layers 2.0e-6; 1 router near-tie, 0 expert-set mismatches |
| 60 tokens of a two-turn chat with `<|endoftext|>` inserted three times | same argmax 60 of 60; logits 4.3e-5; layers 3.7e-6; no near-tie |
| 2200 tokens of a document, compared from token 2040 (the selection is sparse from 2051) | same argmax 160 of 160; logits 6.2e-4; layers 4.1e-5; 2 router near-ties in 2200 tokens, 0 expert-set mismatches; 1490 sparse selections compared block by block: 1477 identical, 13 near-ties, 0 mismatches |
| Greedy, 32 tokens, from "Hello, world! The capital of France is" and from the chat prompt | identical token ids, both |
| UD-IQ3_XXS (experts IQ3_XXS, IQ3_S, IQ4_XS, Q4_K): 48 document and 60 chat tokens, two greedy continuations | same argmax on all; logits 4.0e-5; layers 1.7e-6; greedy identical |
| UD-Q6_K_XL (experts Q6_K): the same | same argmax on all; logits 3.0e-5; layers 3.5e-6; greedy identical |
| ISTA-DASLab IQ3_S, unsloth's n-gram table as `--ple`: the same | same argmax on all; logits 8.6e-6 (document), 1.3e-4 (chat); layers 4.1e-6; 0 router near-ties, 0 expert-set mismatches; greedy identical |
| ISTA-DASLab IQ3_XXS, the same table: the same | same argmax on all; logits 1.0e-5 (document), 2.6e-5 (chat); layers 2.6e-6; 0 near-ties, 0 expert-set mismatches; greedy identical |
| Swift IQ3_S (a fine-tune on ISTA-DASLab's allocation), the same table: the same | same argmax on all; logits 8.3e-6 (document), 3.1e-5 (chat); layers 3.2e-6; 0 near-ties, 0 expert-set mismatches; greedy identical |
| Model-free: synthetic `qwen4exp` GGUF (reader, 24 steps twice, selection counts, 15 truncations refused) | passes, also under ASan + UBSan (`make sanitize`) |

The differences are float32-on-GPU against double-on-CPU rounding: no formula is approximated.

**Router near-ties.** At token 16 of the document, layer 10's router gives experts 165 and 12 the same probability
to seven digits (0.0077730). llama.cpp picked 12, the double reference 165, and from there every later token
differed by up to 1.5 in the logits (one argmax of 48 changed). The parity tool therefore reads llama.cpp's choices:
where the two sets differ only by experts within 1e-4 (2e-4 since dev87) relative of the eighth probability it follows llama.cpp and
counts a near-tie; any other difference is an expert-set mismatch and fails. Free-running greedy text from a prompt
that crosses such a tie legitimately differs (the document prompt does after 6 tokens), so the greedy checks use
prompts without one. In 2200 tokens (88,000 router decisions) there were two, with gaps of 4.8e-7 and 1.9e-6.

**Selection near-ties.** The same happens where the attention keeps 512 of more than 512 blocks. The logits alone
do not prove the kept blocks are llama.cpp's (a dropped block carries little attention), so the tool compares the
sets: of 1490 sparse selections (149 tokens, 10 layers, 513 to 550 blocks) 1477 are identical and 13 swap blocks
whose score is within 6.6e-6 to 1.1e-4 of the boundary score, measured against the best block's score. Scores are
dense there (the boundary score is a fifth to a half of the best one), and after 2000 steps the two
implementations' inputs differ by up to 4e-5. The tool treats a swap within 5e-4 of the best score as a near-tie,
follows llama.cpp and counts it; the threshold was chosen after this measurement (1e-4 against the boundary score,
the first choice, called 6 of the 13 mismatches). In every case the step continues with llama.cpp's set, so one
difference cannot cause the next: with that, the worst logit difference over the 160 compared tokens fell from
2.6e-3 to 6.2e-4.

## 7. The MTP block and speculation (stage 5, first part)

Every Qwen4 build carries the multi-token-prediction block as `blk.40` (Q4_K on ISTA-DASLab's IQ3_S, Q5_K
`eh_proj` on UD-Q4_K_XL). It is audited from its tensor names (`nextn.eh_proj`, `nextn.enorm`, `nextn.hnorm`,
`nextn.hc_head_*`, an attention layer and a 256-expert MoE of its own) and computes, for the pair of the trunk's
residual streams after position p - 1 and the token at p, a draft of the token at p + 1:

- `e = RMSNorm(embed(x_p)) * enorm`; for each of the 4 streams, `hn_s = RMSNorm(h_s) * hnorm` over the 8192-wide
  residual; `res_s = eh_proj [e; hn_s]`;
- then one attention block (with its own K/V cache, at position p) and one MoE block on those streams, with the
  trunk's hyper-connection read and write;
- then the head: `nextn.hc_head_*` reads the streams and the shared `output.weight` gives the logits.

A depth-2 draft runs the block again from its own output streams and the depth-1 draft.

| Stage | What | State | Checked how |
|---|---|---|---|
| A | CPU reference: `rl_qwen4_cpu_mtp_step` (`redlite_native_qwen4.c`) | done (5eb6e1d, an out-of-bounds fix in 1cedd76) | against llama.cpp at the Qwen4 pin on Metal (`redlite-ref-llama-qwen4 MODEL mtp`, which feeds the block as llama.cpp's `draft-mtp` does) with `redlite-qwen4 parity --mtp-ref`; model-free in the offline test |
| B | Metal: `rl_qwen4_metal_mtp_step` (`redmetal_qwen4.m`), the block's experts in the same pool | done (17d4350) | against the CPU reference with `redlite-qwen4 metal-parity --mtp`; model-free in `redlite-qwen4-metal-test` |
| C | Speculation in `generate --metal --mtp`: a two-token verify pass (`rl_qwen4_metal_verify2`), the second token taken back on a rejected draft (`rl_qwen4_metal_reject_last`) | done (67ff04a), depth 1 | every row of every pass bit-identical to single Metal steps (`metal-parity --verify`, `redlite-qwen4-metal-test`); the greedy ids equal those without the flag |

**Stage A on real files** (M4 Max 48 GiB, llama.cpp 3a4d304 on Metal; every position of the prompt, the block fed
the trunk's residual and the next token):

| File, ids | MTP argmax mismatches | Worst MTP logit | Residual (rel) | `eh_proj` (rel) | Expert sets | MTP argmax = trunk argmax |
|---|---|---|---|---|---|---|
| UD-Q4_K_XL, 48 document ids | 0 | 1.812e-05 | 1.05e-06 | 1.01e-06 | equal | 28 of 48 (llama.cpp 28) |
| UD-Q4_K_XL, 60 chat ids | 0 | 5.245e-05 | 1.68e-06 | 3.54e-06 | equal | 22 of 60 (22) |
| ISTA IQ3_S, 48 document ids, from llama.cpp's `eh_proj` | 0 | 1.621e-05 | 1.45e-06 | 3.42e-03 | equal | 28 of 48 (28) |
| ISTA IQ3_S, 60 chat ids, from llama.cpp's `eh_proj` | 0 | 1.526e-05 | 1.35e-06 | 3.08e-03 | equal | 22 of 60 (22) |

On ISTA IQ3_S, llama.cpp's own `eh_proj` product (Q4_K over the 4 stream columns, its `mul_mv_ext` kernel) is 0.3 to
1 % off float32-exact math; started from the native product the block's logits differ by up to 0.19 and 3 (document)
and 2 (chat) expert sets differ, so the check starts it from llama.cpp's output (`--mtp-eh-ref`, used by
`qwen4_parity.sh`). The native product matches ggml's dequantization (`docs/WHAT_DID_NOT_WORK.md`).

**Stage B on real files** (M4 Max 48 GiB, 2026-12-20; `metal-parity --mtp`: at every position both backends run the
trunk and then the block from their own residual; the reference follows Metal's experts on a near-tie within 1e-4
(2e-4 since dev87);
fails on any argmax or expert-set mismatch, a logit off by 0.05 or a residual off by 1 %):

| File, ids, cache | Positions | MTP argmax mismatches | Worst MTP logit | Residual (rel) | Expert sets | MTP argmax = trunk argmax |
|---|---|---|---|---|---|---|
| ISTA IQ3_S, 48 document ids + 8, 18432 MiB (GPU-routed) | 56 | 0 | 3.815e-05 | 2.23e-06 | equal | 32 of 56 |
| ISTA IQ3_S, chat ids + 8, 4096 MiB | 68 | 0 | 4.482e-05 | 4.24e-06 | equal | 28 of 68 |
| UD-Q4_K_XL, 48 document ids + 8, 4096 MiB | 56 | 0 | 2.712e-05 | 6.64e-06 | equal | 34 of 56 |

The trunk's own parity passed in the same runs. With GPU routing the routed-expert table covers the block as a 41st
layer: ISTA IQ3_S then needs 10496 slots, which 18432 MiB holds (10922) and 17408 MiB does not (10315); there the
backend opens without the block and `--mtp` refuses. Model-free (`redlite-qwen4-metal-test`, synthetic GGUF): the
block within 1.5e-05 of the CPU at 64 MiB (routed) and 2 MiB (expert cache); the trunk's logits bit-identical with and
without the block; a draft overwritten and a reset reproduce the first pass bit for bit.

**Drafts measured, not used** (`redlite-qwen4 generate MODEL --ple TABLE --chat --metal --batch 512 --mtp-measure
--cache-mib 18432`, ISTA IQ3_S, greedy, 2026-12-20 05:45 to 05:46, battery 77 %, 100 W, one run each). At every
generated token the block drafts depth 1 from the trunk's residual and depth 2 from its own output; a round counts the
depth-1 draft accepted when it equals the next greedy token, and depth 2 when both do:

| Prompt | Rounds | Depth 1 accepted | Depths 1 and 2 accepted | Drafted tokens accepted at depth 2 | Tokens per round, depth 1 / 2 |
|---|---|---|---|---|---|
| the 1546-token speed prompt, 200 tokens | 197 | 173 (87.8 %) | 146 (74.1 %) | 319 of 394 (81.0 %) | 1.878 / 2.619 |
| `qwen4_bench.py` code prompt, 400 tokens | 397 | 352 (88.7 %) | 305 (76.8 %) | 657 of 794 (82.7 %) | 1.887 / 2.655 |
| `qwen4_bench.py` prose prompt, 400 tokens | 397 | 284 (71.5 %) | 168 (42.3 %) | 452 of 794 (56.9 %) | 1.715 / 2.139 |

llama.cpp's depth-2 server on the same file accepted 242 of 313 drafts on code (77.3 %) and 207 of 382 on prose
(54.2 %), decoding 105.2 and 86.4 tok/s against 77.8 and 77.9 without drafts (third round). The generated ids with
the flag equal those without it on all three prompts (the block only reads the trunk). One block step costs about
2.1 ms (the shared output head alone takes 1.0 ms in the trunk's profile); with the flag the decode measures 54.95, 47.88 and 47.07 tok/s, against
71.92, 71.40 and 71.05 without it at 18432 MiB: that is the cost of drafting twice per token and discarding, not a
speculation speed.

**Stage C: speculation.** `generate --metal --mtp` runs, per pass: the block drafts the token after the pending one
(one block step with the head, from the trunk's residual), then the trunk runs the pending token and the draft as two
rows of one command buffer (`rl_qwen4_metal_verify2`). The draft is kept when it is the first row's argmax; then the
second row's argmax is the next pending token, and one more block step without the head writes the block's K/V at the
draft's position from the first row's residual. Otherwise `rl_qwen4_metal_reject_last` takes the second token back.
Every row is computed as a decode step of its own computes it, so the ids are those of a run without the flag:

- row products: two-vector kernels compiled after the engine's source that call the 1-vector kernels' helpers once per
  vector (`q4v_q4k`, `q4v_q5k`, `q4v_q6k`, `q4v_iq2xxs`, `q4v_iq3`, `q4v_q8`), `q4_rows_wide2` for the wide Q8_0 and
  F32 products, `q4_rows_wide2` and `q4_sh_gu2` for the fused router, scalar gate and shared gate/up. The engine's
  dev45 two-vector kernels were tried first: on Q4_K, Q5_K and Q6_K they share the dequantization between the two dots
  and the compiler then sums row 0 in another order (logits 1e-6 apart on the fixture; `docs/WHAT_DID_NOT_WORK.md`);
- the engine's decode attention once per row (row 1 over one more position), a second expert plan and fused
  `down_hc` call per row (`redmetal_topk_pool_encode_device_hc` now takes row offsets), the DeltaNet state after row 0
  written to a snapshot by `q4_dn_conv` and `q4_dn_state_sg`;
- the take-back swaps the snapshots in, restores the n-gram history and the PLE ring slot the second token overwrote,
  and steps the position back; the second token's K/V, indexer key and pooled block are rewritten by the next step;
- `q4_hc_lo` now indexes by the matrix's row count: the output head's matrix has no write weights, and with two rows
  the second read the first's lanes (the first real-model run gave row 1 logits 0.13 off).

Past the indexer's top-k (position 2046 on, where the CPU chooses the blocks) and at the context's end the pass does
not apply and the generate loop steps one token, block step included. Checks:

- `redlite-qwen4-metal-test`: 40 positions on the synthetic model, expert widths 256 (per-row expert path) and 512
  (fused), 21 passes of which 10 taken back, 8 single steps past the top-k: every row and every later step
  bit-identical to single steps; `redlite-qwen4 selftest`: `generate --mtp` gives the plain ids; both under
  `make sanitize`.
- `metal-parity MODEL --tokens IDS --verify --cache-mib 18432` on ISTA IQ3_S (M4 Max, 2026-12-20): the 60 chat ids
  (35 passes, 11 taken back) and the 2200 document ids (1230 passes, 410 taken back, 150 single steps past position
  2046): 0 rows or steps not bit-identical. `qwen4_metal_check.sh` runs the chat ids and a `--mtp` chat answer when its
  cache is 17408 MiB or more.

**Speed** (`generate MODEL --ple TABLE --chat --metal --batch 512 --cache-mib 18432 [--mtp]`, ISTA IQ3_S, M4 Max
48 GiB, 2026-12-20 06:38 to 06:40, battery 76 %, 100 W, runs alternated, three each; decode tok/s = tokens after the
first over the generation time):

| Prompt | Without drafts | `--mtp` | Gain | Drafts kept | Tokens per pass | Ids |
|---|---|---|---|---|---|---|
| the 1546-token speed prompt, 200 tokens | 70.87, 70.27, 70.04 (70.27) | 82.41, 80.41, 80.93 (80.93) | +15.2 % | 95 of 105 (90.5 %) | 1.905 | equal |
| `qwen4_bench.py` code prompt, 400 tokens | 58.98, 69.92, 70.67 (69.92) | 79.81, 80.10, 80.33 (80.10) | +14.6 % | 188 of 212 (88.7 %) | 1.887 | equal |
| `qwen4_bench.py` prose prompt, 400 tokens | 55.87, 70.61, 70.03 (70.03) | 70.00, 74.49, 73.41 (73.41) | +4.8 % | 166 of 234 (70.9 %) | 1.709 | equal |

The first run without drafts on each new prompt was slow (58.98 and 55.87); the medians leave it out. llama.cpp's
depth-2 MTP on UD-Q4_K_XL decodes 105.2 (code) and 86.4 (prose) tok/s against 77.8 and 77.9 without drafts (third
round): Red Lite gains less and starts lower. Profile 1 (`RL_QWEN4_PROFILE=1`, the passes stand for the steps): a pass
takes 19.85 ms wall (GPU 19.25) against 13.74 (GPU 13.20) for a step, 1.46 times; a block step 1.2 ms; a pass with its
block steps and the host's argmaxes about 23 ms. Profile 2 puts the second row's 6.1 ms in the routed experts (+2.69,
eight other experts per layer), the Gated DeltaNet (+1.33), the attention (+0.73), the router and shared expert
(+0.33), the output head (+0.29) and the indexer (+0.16). The block over the prompt runs one position at a time
(1.05 s on the 1546-token prompt, added to the prompt time: 2.87 s against 1.80 s; in chunks since de6acc7, below).

**Two host-side changes after it** (same command and file, 2026-12-20 06:48 to 06:55, battery 80 %, 100 W, three
alternated runs each, the ids unchanged in every run):

- ef19f98, the greedy argmax over the 248320 logits in two vectorized passes (a max over 8 lanes, then the first
  index equal to it; the same index as the old loop, NaNs included): 0.40 -> 0.03 ms each, and a pass takes three.
  Against 67ff04a on the speed prompt: `--mtp` 81.47, 81.04, 81.05 (81.05) -> 87.21, 85.67, 84.84 (**85.67**,
  +5.7 %); without drafts 70.16, 70.78, 71.27 (70.78) -> 73.44, 72.32, 72.27 (**72.32**, +2.2 %). Profile 1 times the
  forward pass, which the argmax is outside of, so it does not show this change. With ef19f98, 400 tokens: code
  72.71, 71.93, 73.16 (72.71) without drafts against 85.00, 84.49, 84.05 (**84.49**, +16.2 %) with them; prose
  72.24, 72.52, 72.57 (72.52) against 77.50, 76.71, 78.01 (**77.50**, +6.9 %).
- de6acc7, the block over the prompt in chunks (`rl_qwen4_metal_mtp_fill`: the batched prefill's kernels over the
  chunk, eh_proj as one product of every token and stream; switch `RL_QWEN4_MTP_FILL=0`): the prompt with `--mtp`
  540.34, 540.93, 540.39 (540.39) -> 822.55, 819.38, 704.38 (**819.38**) tok/s, about the 850 without the block;
  decode 84.93 / 85.04 (medians), 95 of 105 drafts kept either way. The draft after a chunk is within 2.7e-07 of the
  one after a step per position on the fixture (`redlite-qwen4-metal-test`).

**Checks on c4e21c1** (the code of de6acc7; M4 Max 48 GiB, 2026-12-20 06:58 to 07:31, battery 80 %, 100 W):
`qwen4_metal_check.sh --long` on ISTA IQ3_S with 17408 MiB, all nine checks OK, the 2551-token run the same as on
f343f67 (`worst logit abs 1.221e-04, worst layer rel 8.42e-04`, every set equal), the MTP verify (60 ids, 35 passes,
11 taken back, 0 not bit-identical) and the `--mtp` chat answer equal to the plain decode; the short check on
UD-Q4_K_XL with 4096 MiB, all five OK (the MTP checks need 17408 MiB or more and are skipped); `scripts/dev/local_ci.sh`
`LOCAL CI: PASS`; `scripts/dev/quick_parity.sh` on the Qwen3-Next IQ2_XXS file, its four checks PASS (67ff04a touched
`redmetal_topk.m`, `redmetal_engine.m` and `redmetal_engine_private.h`, which Qwen3-Next binaries link).

Reverted: both rows' expert gate/up in one two-input dispatch (`redmetal_topk_pool_encode_device_hc2`, the pool's
two-input gate/up pipeline, then each row's `down_hc`; bit-identical): 82.51 against 80.78 tok/s with `--mtp` (three
alternated runs each, +2.1 %), profile 1 19.49 against 19.69 ms per pass, within the noise of the runs
(`docs/WHAT_DID_NOT_WORK.md`).

### Scope boundary (MTP)

- Implemented: the block on the CPU (stage A) and on Metal (stage B), `metal-parity --mtp`, `generate --mtp-measure`;
  depth-1 speculation (stage C): `rl_qwen4_metal_verify2`, `rl_qwen4_metal_reject_last`, `generate --metal --mtp`,
  `metal-parity --verify`; the block over the prompt in chunks (`rl_qwen4_metal_mtp_fill`).
- Synthetically tested: both backends on the fixture's MTP block, with and without GPU routing; the verify pass and
  the take-back bit for bit against single steps on two expert widths; all of it also under `make sanitize` (host code
  of the Metal test included).
- Validated on a real model, M4 Max 48 GiB only: stage A against llama.cpp on UD-Q4_K_XL (48 and 60 ids) and on ISTA
  IQ3_S from llama.cpp's `eh_proj` output; stage B against the CPU reference on ISTA IQ3_S (56 and 68 positions) and
  UD-Q4_K_XL (56 positions). Short prompts only: the block was not checked against the CPU past 2048 positions,
  where the attention becomes sparse (the verify pass past 2048, bit-identical to single steps: section 9). Stage C on ISTA IQ3_S with every expert resident (18432 MiB): passes bit-identical to
  single steps over 60 and 2200 ids, the greedy ids with `--mtp` equal to those without on three prompts.
- Not done: speculation with a bounded cache (the pass needs GPU-routed decode with every expert resident, block
  included: 18432 MiB for ISTA IQ3_S, so not on 24 GiB) or on UD-Q4_K_XL (its full residency does not fit with the
  block); depth 2 (a three-row pass; the measured drafts above put it at about 2.65 tokens per pass on code); anything on 24 GiB. The native server uses depth 1 (section 8).

## 8. The native server (`redlite-qwen4-server`, `redlite serve --qwen4 --native`)

The OpenAI server core of dev25/dev29 (`native/redlite_native_server.c`: HTTP, SSE, the FIFO queue, stop
sequences, tool-call capture, `rl_prefix_reuse`) bound to the Qwen4 Metal backend, so `redlite delegate`, pi and
other OpenAI clients can run Qwen4 without llama.cpp.

**Chat template** (`RL_TOOLS_QWEN4`, chosen when the GGUF's template contains `Reasoning effort is set to `). The
core renders Qwen4's template itself: the system turn with the reasoning effort and the tool list, user `system`
and `developer` messages as extra system turns, assistant turns with `reasoning_content` in `<think>` and tool calls
in Qwen4's XML, tool results (a run of them sorted by the order of the last assistant's call ids, as the template
does), and the generation prompt with `</think>` when thinking is off. Requests: `reasoning_effort` (`none`/`off`,
`low`, `high`, `xhigh`; any other value is HTTP 400 with llama.cpp's message) and
`chat_template_kwargs.enable_thinking`; the default effort is high. Tool definitions are normalized and numbers
printed as nlohmann's JSON does (`1E5` is `100000.0`), because llama.cpp's renderer goes through it. The answer is
split into `reasoning_content` and `content` (stream and non-stream; a partial `</think>` across two deltas is held
back; an answer that ends inside the thinking is returned as reasoning), and tool calls after the thinking come back
as OpenAI `tool_calls`. Qwen3's rendering is unchanged (`jdump` keeps its number format; `tests/test_native_server*.py`).

- Model-free: `tests/test_native_server_qwen4.py` (8 tests on the echo backend with `--tool-format qwen4`: the
  rendered prompt equals the GGUF template rendered by Jinja2 on 9 conversations, the tool-result order, the
  reasoning split in both modes, thinking off, an unclosed thinking, a tool call after the thinking, a split close
  tag); `redlite-qwen4 selftest` renders two requests against literal strings.
- Real model (M4 Max 48 GiB, 2026-12-20): `scripts/dev/qwen4_chat_check.py MODEL --port 8094` against llama.cpp
  at the Qwen4 pin (`/apply-template` and `/tokenize`) on ISTA IQ3_S: `qwen4 chat check: OK (10 conversations,
  1848 ids identical to llama.cpp at the Qwen4 pin, ...)`. The ten: one turn, thinking off, effort low and xhigh,
  two system prompts, a tool round trip with reasoning, two parallel calls answered out of order, a developer
  message, a non-ASCII turn and a 591-id agent session with an edit tool.

**Server** (`native/redlite_native_qwen4_server_cli.c`, `scripts/build_qwen4_server.sh`, in `make native`).
Chunked prefill (`--batch`, default 512), decode, `--mtp` (depth 1: the draft is kept only when the sampled token
equals it, so it is exact for any sampler; the drafts stop past position 2046, where the verify pass does not apply),
`--context` (default 32768; a prompt that does not fit is HTTP 400, `max_tokens` is clamped to what is left),
`--cache-mib` (default 18432), the sampler of the Qwen3 server with Qwen's thinking defaults (temperature 1.0,
top-k 20, top-p 0.95), usage, stop sequences, cancellation when the client goes away, a clean SIGINT. It listens on
127.0.0.1 unless `--host` says otherwise and refuses a GGUF without the Qwen4 template.

State reuse: a request whose prompt ids extend the held ids exactly continues from the held state
(`rl_prefix_reuse`, as the Qwen3 server). Qwen4's sampled turn rarely extends exactly (the template re-renders the
previous answer: the thinking is dropped from history), so the backend also keeps a **mark**: after each prompt's
prefill it copies the recurrent state (DeltaNet convolution and recurrent state of the 30 recurrent layers, the
n-gram ring and history, position; 897 KiB on the fixture, about 63 MiB on the real file by the buffer sizes), and a request that shares
at least the marked prefix rewinds to it and prefills only the rest (`rl_qwen4_metal_mark` / `_rewind`; K/V, indexer
keys and pooled blocks are indexed by position and need no copy). `redlite-qwen4-metal-test` checks the rewind bit
for bit against the same calls without the detour, twice, on two fixtures.

- Real model (M4 Max 48 GiB, 2026-12-20, ISTA IQ3_S with UD-Q4_K_XL's part 2 as the n-gram table, 18432 MiB,
  context 8192, battery 80 %, 100 W): `scripts/dev/qwen4_server_check.py MODEL --ple TABLE` prints
  `QWEN4 SERVER CHECK: YES` with and without `--mtp`: the greedy stream and the non-stream answer equal
  `redlite-qwen4 generate --chat --metal` on the same request; a second turn reuses 63 of 88 prompt ids (64 with
  `--mtp`) and a third that branches from the first reuses 34 of 65 through the mark, both with the greedy text of a
  cold request; a two-turn tool round trip (`get_weather`, reasoning, then an answer that uses the tool result, 232
  ids reused); SIGINT exits 0.
- Speeds seen in those runs (not benchmarks): decode 55 to 70 tok/s without drafts and 70 to 84 with `--mtp` on
  short prompts (163 of 163 drafts kept at 83.9 tok/s on a counting prompt); prompt 640 tok/s on 197 tokens.

**Launcher.** `redlite serve --qwen4 NAME --native` starts `redlite-qwen4-server` instead of llama-server: context
65536, cache 18432 MiB and `--mtp` on 40 GiB and more, 4096 MiB without MTP below; `--context`, `--cache-mib`,
`--batch` and `--no-mtp` override; `--idle-unload` is refused. `tests/test_qwen4.py` checks the command lines.

**Agent smoke** (2026-12-20 08:28 to 08:33, M4 Max 48 GiB, battery 80 %, 100 W; the server as the launcher starts
it on ISTA IQ3_S: context 65536, 18432 MiB, `--mtp`; `agent_eval.py --qwen4 --suite hard --tasks
two_bugs,explain_kv_pad --thinking low --driver pi`, one run):

| Task | Result | Wall | Requests | Prompt tokens (reused) | Completion tokens |
|---|---|---:|---:|---:|---:|
| `two_bugs` | pass | 271.7 s | 14 | 250,770 (229,895) | 4,808 |
| `explain_kv_pad` | pass | 16.1 s | 3 | 6,636 (3,570) | 404 |

Over the run the server prefilled 23,941 new tokens in 90.7 s (264 tok/s) and decoded 5,212 tokens in 175.7 s
(29.7 tok/s). The `two_bugs` prompts are 12K to 25K tokens: past position 2046 every token runs the CPU's block
choice and its own sync, and the MTP drafts do not apply (120 two-token passes in the whole run, all in prompts
below 2046 positions). llama.cpp on UD-Q4_K_XL ran the hard suite at 99.8 tok/s with drafts (SUBAGENT, section 5).

**Context and memory.** Each attention layer keeps per position K and V in float32 (2 x 512 floats), the indexer
key (128 floats) and a quarter of a pooled block key: 4736 bytes; 10 layers plus the MTP block's make 50.9 MiB per
1K positions. `footprint` of the server with 18432 MiB of cache and the MTP block: 18 GB at a context of 8192,
21 GB at 65536 (the difference, 3 GB over 57,344 positions, agrees). A 19,998-token prompt (`redlite-qwen4 generate
--chat --metal --batch 512 --cache-mib 18432`, three repository documents and a request for a summary, no drafts):
prompt 277.1 tok/s, decode 32.3 tok/s; per token 31.0 ms wall, 27.1 ms waiting for the GPU in 11 command buffers,
2.7 ms of block choice on the CPU (`RL_QWEN4_PROFILE=1`); after stage 6 (section 9) 66.4 tok/s, 77.7 with drafts,
prompt 733 tok/s, one command buffer per token. 131072 and 262144 positions were not run (6.4 and 12.7 GiB
of attention caches by the formula).

### Scope boundary (server)

- Implemented: the Qwen4 template, the reasoning split and Qwen4 tool calls in the shared server core;
  `redlite-qwen4-server` with chunked prefill, MTP depth 1, prefix reuse and the mark/rewind; `redlite serve --qwen4
  --native`; `redlite-qwen4 tokenize --chat-json`.
- Synthetically tested: the template against Jinja2 on 9 conversations, the reasoning and tool-call paths on the
  echo backend (also under `make sanitize`), the rewind bit for bit on two fixtures, the launcher's command lines.
- Checked on a real model, M4 Max 48 GiB only, ISTA IQ3_S: the template ids against llama.cpp on 10 conversations,
  the server checks above with and without MTP, two hard-suite tasks through pi.
- Not done: UD-Q4_K_XL through the server; anything on 24 GiB; state checkpoints on disk (`--state-dir`); contexts
  above 65536. Past 2048 positions, where agent prompts live, the native decode was about 30 tok/s against
  llama.cpp's 100; stage 6 (section 9) brought it to 71 over an agent run, so `redlite serve --qwen4` stays on
  llama.cpp by default.

## 9. Past 2048 positions (stage 6, first part)

Past 2048 positions the attention keeps 512 pooled blocks of 4 positions (the indexer's top-k) plus the unfinished
block. At 524434e the Metal decode chose them on the CPU: each attention layer ended its command buffer, waited,
read the indexer scores back and sorted them (`qsort` with `q4_scored_cmp`), so a token took 11 command buffers;
the attention over the 2052 kept positions ran on the naive kernels (one thread per head for the softmax), and the
MTP verify fell back to single steps.

**Time split before** (524434e, ISTA IQ3_S with UD-Q4_K_XL's part 2 as the n-gram table, 18432 MiB, `redlite-qwen4
generate --chat --metal --batch 512 --max-tokens 64`, M4 Max 48 GiB, 2026-12-20 08:58, battery 80 %, 100 W):

| Prompt | Decode | Wall per token | Command buffers | GPU busy | GPU idle between buffers | Block choice (CPU) | n-gram rows (CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6,402 tokens | 34.9 tok/s | 28.58 ms | 11 | 24.70 ms | 2.88 ms | 0.94 ms | 0.63 ms |
| 19,998 tokens | 31.9 tok/s | 31.35 ms | 11 | 24.93 ms | 4.75 ms | 2.75 ms | 1.18 ms |

`RL_QWEN4_PROFILE=2` at 20K (a command buffer per stage, ms per token): attention kernels 12.41 (1.48 at a short
prompt), DeltaNet 2.10 + 1.20, routed experts 3.23, hyper-connection reads 1.40 + 1.14, router and shared expert
1.00, head 1.02, indexer 0.77 + 0.18; sum 25.57 (6K: attention kernels 12.34). The gathered attention was the
largest item, the same at 6K and 20K, then the syncs and the CPU sort.

**Changes, one at a time** (each with its switch; alternated runs, three per binary, 128 generated tokens, medians):

1. **The block choice on the GPU** (`q4_blk_select`, `RL_QWEN4_GPU_SELECT=0` turns it off, ae14801's parent
   8390d65). One threadgroup per token: a radix select (four passes of 8 bits with a threadgroup histogram) over
   order-preserving keys of the float scores (signed zeros made equal, as the CPU's comparison sees them) finds the
   512th largest key and how many blocks with that key to keep, the lowest first, which is `q4_scored_cmp`'s order;
   then threadgroup prefix sums write the kept blocks' positions in ascending block order and the unfinished
   block's after them. No read-back: the decode is one command buffer per token at any position, and a prefill chunk
   no longer waits per attention layer either. The same kept set as the reference; the order of the cells differs
   (ascending instead of by score), which changes only the order of the attention's sums. The MTP verify pass now
   runs past the top-k (each row's cells as a single step's).
2. **The attention over the kept cells on split-K kernels** (`q4_attn_gsplit`, `q4_attn_gsplit_g`,
   `RL_QWEN4_ATTN_GATHER=0`, ae14801): the engine's split-K decode kernels (dev26, dev35) with the position of each
   row read from the token's cell row, merged by the engine's `attn_gqa_merge` with the output gate.
3. **A prefill chunk past 2048 positions on the same split-K** (`q4_attn_gsplit_gb`, `q4_attn_gmerge`,
   `RL_QWEN4_PREFILL_GATHER=0`, f264630): the grouped kernel over a grid of tokens, each with its own cell row and
   count, the partials in the attention scratch for as many tokens as fit it (227 at a 65536 context, 28 at 8192),
   then a merge per head and token. Before, a chunk past the top-k ran the naive kernels.

| Binary | 6K decode | 6K `--mtp` | 20K decode | 20K `--mtp` | Set |
|---|---|---|---|---|---|
| 524434e (before) | 34.54, 35.44, 35.77: **35.44** | 32.01, 31.98, 31.97: **31.98** | 32.72, 33.57, 33.50: **33.50** | 30.17, 30.21, 30.24: **30.21** | A |
| 1: GPU block choice | 37.47, 38.56, 39.08: **38.56** | 40.56, 40.95, 40.73: **40.73** | 38.53, 38.63, 38.62: **38.62** | 40.28, 40.27, 40.32: **40.28** | A |
| 1 (again) | 36.30, 39.27, 39.09: **39.09** | 40.44, 41.00, 41.36: **41.00** | 37.92, 38.76, 38.59: **38.59** | 40.00, 40.29, 40.32: **40.29** | C |
| 1 + 2: split-K over the cells | 68.34, 66.35, 66.55: **66.55** | 80.69, 77.10, 77.95: **77.95** | 67.57, 66.55, 67.16: **67.16** | 77.57, 77.69, 77.76: **77.69** | C |

Set A: 09:36 to 09:50, battery 77 to 73 %, 100 W; set C: 10:19 to 10:30, battery 80 to 76 %, 100 W (M4 Max 48 GiB,
ISTA IQ3_S, 18432 MiB). Both kept.

Prompt speed (the same runs, medians): 20K 345 tok/s before, 535 after change 1
(the prefill chunks lost their per-layer waits too), 589 after change 2; 6K 548, 590, 647. With `--mtp` at 524434e
every step past 2048 was single (127 of 127) and the MTP block still ran, so it was slower than without; now 68
two-token passes keep the draft in 59 or 60. Ids: within each binary the plain and `--mtp` runs give the same 128
ids on both prompts, and changes 1 and 2 give the same ids as each other; against 524434e the text is the same up
to generated token 62 (6K) and 117 (20K), where the order of the attention's sums (score order before, block order
now) moves a near-tie.

Change 3 moves the prompt, not the decode (set D, 11:07 to 11:12, battery 76 to 74 %, 100 W, 32 generated tokens,
alternated, three each; the same 32 ids in all six runs of a prompt):

| Binary | 6K prompt | 20K prompt | 6K decode | 20K decode |
|---|---|---|---|---|
| ae14801 (changes 1 + 2) | 428.7 (first run, cold), 620.7, 618.8: **618.8** tok/s | 502.1, 566.8, 529.7: **529.7** | 64.02 | 66.38 |
| f264630 (+ 3) | 816.2, 833.0, 766.9: **816.2** | 739.5, 733.0, 726.3: **733.0** | 66.74 | 66.39 |

Kept.

**Time split after** (ae14801, 20K, 64 tokens): profile 1, 15.19 ms per token, one command buffer, 14.60 ms of GPU
time, 65.6 tok/s; profile 2: attention kernels 1.51 ms, indexer kernels 1.19 (with the block choice), DeltaNet
2.12 + 1.20, routed experts 3.18, hyper-connection reads 1.41 + 1.13, router and shared expert 0.99, head 1.02; sum
15.02. The context-dependent part (indexer and attention, 2.7 ms) no longer dominates: 20K decodes within 6 % of a
short prompt (70.9 tok/s, stage 3), so the decode was left there and change 3 went to the prompt.

**Checks on the kept code** (M4 Max 48 GiB, ISTA IQ3_S, UD-Q4_K_XL's part 2 as `--ple`, 18432 MiB):

- `scripts/dev/qwen4_metal_check.sh MODEL --long`, after each change: all nine checks OK; `metal_long_2545` (2551
  tokens in chunks of 512, block choice from position 2051) argmax mismatches 0, expert set mismatches 0, block set
  mismatches 0 (2, 2 and 1 near-ties counted as before), worst logit abs 1.240e-04, 1.163e-04, 1.249e-04, worst
  layer rel 8.42e-04.
- Past 4096 positions: `redlite-qwen4 metal-parity MODEL --ple TABLE --tokens IDS --batch 512 --max-tokens 48 --context 8192 --cache-mib
  18432`, IDS the 4200 ids of the first 15,500 bytes of the 20K prompt's text (no special tokens): the prompt in
  chunks of 512 with every token's layer streams, router sets and kept blocks compared, logits at the 9 chunk ends,
  then 48 decoded tokens at positions 4200 to 4247 compared in full (logits, argmax, streams, sets). At ae14801: OK,
  argmax mismatches 0 (the 48 decoded tokens equal), expert set mismatches 0, block set mismatches 0 (30 near-ties
  and 11 router near-ties counted as before), worst logit abs 8.05e-04 (decoded position 4218), worst layer rel
  4.25e-04. Again at f264630 (the prefill chunks past 2048 on the new kernels): OK, argmax 0, expert set 0, block
  set mismatches 0 (32 and 14 near-ties), worst logit abs 5.95e-04 (position 4218), worst layer rel 4.20e-04; the
  top 5 of the last token equal in both.
- MTP verify past 2048: `redlite-qwen4 metal-parity MODEL --tokens $(cat tests/fixtures/qwen4_long_ids.txt) --verify`
  (2545 ids): 1526 two-token passes, 508 taken back, 1 single step, 0 rows or steps not bit-identical (after each
  change). `generate --metal --mtp` writes the same 128 ids as without it on the 6K and 20K prompts (every run above,
  and once more at f264630 on the 20K prompt: 63.1 tok/s plain, 79.2 with `--mtp`, prompt 502 and 631 tok/s, battery
  80 %, 100 W, 12:12; the prompt speed of single runs moves by a third).
- Model-free (`redlite-qwen4-metal-test`): `q4_blk_select` against `qsort` with `q4_scored_cmp` on 30 token rows of
  513 to 16385 blocks (spread scores, seven values so most blocks tie, signed zeros), set, cells and tail equal; the
  gathered attention kernels against a double-precision attention over 100 to 2052 gathered positions (head size 256
  grouped and 64 per head), worst 6.25e-07 of the largest value; the fixture's verify runs past the top-k with the GPU
  choice (26 passes, all rows bit-identical) and without (8 single steps). The whole test passes with each switch off.

**Through the server** (f264630, launcher settings: context 65536, 18432 MiB, `--mtp`; one run each, battery 80 to
79 %, 100 W): the two-task smoke of section 8 passed 2 of 2, `two_bugs` 85.8 s (was 271.7) and `explain_kv_pad`
9.8 s (was 16.1), server decode 71.0 tok/s (was 29.7), prefill 510 tok/s (was 264), 1,678 two-token passes and no
single step; the whole hard suite 5 of 6 in 286.6 s (`two_bugs` failed, its last turn reasoning without an answer),
decode 71.5 tok/s, prefill 665 tok/s; llama.cpp 12 of 12 in two runs of 286 and 291 s at 99.8 tok/s
(`REDLITE_DEV86_SUBAGENT.md`, section 11). `scripts/dev/qwen4_server_check.py MODEL --ple TABLE --mtp`: `QWEN4 SERVER
CHECK: YES`.

### Scope boundary (stage 6, first part)

- Implemented and checked on a real model (M4 Max 48 GiB only, ISTA IQ3_S only): the GPU block choice, the split-K
  attention over the kept cells in decode and prefill, the MTP verify past 2048 positions. UD-Q4_K_XL past 2048 was not run.
- Not done: half or 8-bit K/V, contexts above 65536 (the server's default), the selection cost at 131K and 262K.
  The prompt past 2048 positions (733 tok/s at 20K, 816 at 6K) is still below llama.cpp's 880 to 915.
- Speeds are medians of three alternated runs of one prompt per length; nothing on 24 GiB.

## 10. MTP depth 2 (stage 5, second part)

Depth 1 (section 7) drafts one token per pass. Depth 2 runs the block a second time from its own output and the first
draft, and the trunk verifies both drafts and computes the next position in one three-row pass, keeping three, two or
one of its rows.

**Estimate, written before the kernels** (2026-12-21, from the numbers of sections 7 and 9, ISTA IQ3_S, 18432 MiB, M4
Max 48 GiB). A depth-1 pass costs, on code, 1.887 tokens / 84.49 tok/s = 22.3 ms wall: the two-row pass (19.85 ms in
profile 1), the drafting block step with the head (about 1.2 ms), the head-less block step that rewrites the block's
K/V at the kept draft's position (about 0.7 ms, on 89 % of the passes) and the host's argmaxes. Profile 2 put the
second row at +6.1 ms (routed experts 2.69, Gated DeltaNet 1.33, attention 0.73, router and shared expert 0.33, head
0.29, indexer 0.16); a third row should cost about the same, since none of these is shared between rows except the
dense weights' reads. Depth 2 adds to a pass: the third row (+6.1), the second drafting step with the head (+1.2) and a
second rewrite step when both drafts are kept (+0.7 on 77 % of the passes, +0.5): about 22.3 + 7.8 = 30.1 ms. With the
measured acceptance (`--mtp-measure`, section 7):

| Prompt | Tokens per pass, depth 1 / 2 | Depth 1 measured | Depth 2 estimate |
|---|---|---:|---:|
| code, 400 tokens | 1.887 / 2.655 | 84.49 tok/s (22.3 ms per pass) | 2.655 / 30.1 ms = **88 tok/s** (+4 %) |
| prose, 400 tokens | 1.715 / 2.139 | 77.50 tok/s (22.1 ms) | 2.139 / 29.9 ms = **72 tok/s** (-7 %) |
| the 1546-token speed prompt | 1.905 / 2.619 | 85.67 tok/s (22.2 ms) | 2.619 / 30.0 ms = **87 tok/s** (+2 %) |

So depth 2 as a fixed setting can win a few percent on code and lose on prose; the third row's cost decides it.
llama.cpp on UD-Q4_K_XL went from 96.7 to 105.9 tok/s on code (+9.5 %) and from 86.3 to 88.0 on prose between depth 1
and 2 (the speculation sweep of 2026-12-18, `REDLITE_DEV86_SUBAGENT.md` section 5), with a third row that costs it about as much. Depth 2 stays an option
(`--mtp-depth 2`) unless the measurement below says otherwise.

**Design (implemented, cd1eec2 and ee498f0).**

- `rl_qwen4_metal_verify(m, tokens, n, logits, h_out)` runs n = 2 or 3 rows in one command buffer; each row is
  bit-identical to a single decode step. `rl_qwen4_metal_verify2` is the n = 2 case.
- The DeltaNet conv and recurrent kernels write the state after the first row to one snapshot buffer and the state
  after the second row to a second one. The pass also saves the n-gram history before each later row and the PLE ring
  slots it overwrites.
- `rl_qwen4_metal_take_back(m, rows)` takes back the last one or two rows of the last pass:
  - it swaps in the snapshot of the last kept row;
  - it restores the n-gram history and the ring slots;
  - it moves the position back.

  The attention K/V and the indexer's pooled keys of the rows taken back are rewritten by the next pass at the same
  positions, as with depth 1. `rl_qwen4_metal_reject_last` is `take_back(1)`.
- `rl_qwen4_metal_state_hash` hashes what a take-back restores (DeltaNet states, n-gram ring and history, position,
  ring slot). The checks compare it with the hash after single steps of the same ids.
- Three-row products are separate kernels (`q4v3_*`, and the third vector of `q4_rows_wide2` / `q4_sh_gu2`).
  - A function constant on the two-row kernels that only adds a dead third dot changed their first row's last bits.
  - Q5_K's three-row kernel differs from a step even with the third dot in a loop of its own. Q5_K three-row products
    therefore run the two-row kernel plus a step's kernel for the third row.

  Both are in `docs/WHAT_DID_NOT_WORK.md`.
- `generate --mtp --mtp-depth 2` (and the server's `--mtp-depth 2`) runs a pass like this:
  1. The block steps the pending token u at position P from the trunk's residual and drafts d1.
  2. If the block's softmax probability of d1 is at least `--mtp-pmin` (default 0.9), it steps again from its own
     output and d1 at P + 1 and drafts d2.
  3. If d2's probability is also at least `--mtp-pmin`, the trunk runs [u, d1, d2]; otherwise [u, d1], as at depth 1.
  4. Each draft is kept while it equals the argmax (in the server: the token sampled) of the row before it. The rows
     after the first rejected draft are taken back.
  5. For each kept draft, the block's K/V at its position is rewritten from the trunk's residual before it.

  The gate (llama.cpp's `p_min`, from the second draft on) only changes speed, never the ids.

**Exactness (M4 Max 48 GiB, ISTA IQ3_S, 18432 MiB, 2026-12-21).**

- `metal-parity --verify --mtp-depth 2` on the 60 chat ids gave 29 passes: three rows kept in 10, two in 10 and one
  in 9 (19 take-backs). All 59 rows and 29 states compared were bit-identical to single Metal steps.
- `qwen4_metal_check.sh --long` (at ee498f0, every line OK) also runs the depth-2 verify over the 2545 long ids. Past
  the indexer's 2048 from position 2049, it gave 1272 passes, 424 each keeping three, two and one rows (848
  take-backs). All 2544 rows and 1272 states were bit-identical.
- The check's `--mtp --mtp-depth 2` answer was the Metal decode's text.
- UD-Q4_K_XL part 1 alone (its own n-gram table, 23552 MiB, every expert resident) at dca7f44: the verify on the 60
  chat ids gave the same 29 passes, every row and state bit-identical. 200 tokens of the code prompt with
  `--mtp --mtp-depth 2` gave the plain decode's ids (92 passes, 35 of three rows).
- `qwen4_server_check.py --mtp --mtp-depth 2` gave YES (greedy stream, reuse and rewind against cold, tool round trip,
  SIGINT), and so did `--mtp-depth 1`.
- The model-free Metal test (`make native`) runs depth 2 on two fixtures:
  - 19 passes each, three kept in 7, two in 6, one in 6, 3 of them past the top-k;
  - every row and every state hash equal;
  - it also passes with `RL_QWEN4_GPU_SELECT=0`, `RL_QWEN4_ATTN_GATHER=0` and `RL_QWEN4_PREFILL_GATHER=0`.
- In every speed run below, depth 1 and depth 2 wrote the same 400 tokens as the plain decode.

**Measured** (M4 Max 48 GiB, 100 W charger, battery 75 to 80 %, 2026-12-21, commit cd1eec2).

Each run is `generate --chat --metal --batch 512 --cache-mib 18432 --threads 12 --max-tokens 400`. The prompts are
`qwen4_bench.py` CODE_PROMPT and PROSE_PROMPT, and a 22207-token prompt (70,000 bytes of the repository's milestone
documents from dev10 on, with the chat template). Three alternated rounds, 40 s apart; decode tok/s:

| Prompt | Plain | Depth 1 | Depth 2 (`--mtp-pmin 0.9`) | Depth 2, no gate (`--mtp-pmin 0`) |
|---|---|---|---|---|
| code | 73.17, 72.07, 71.37: **72.07** | 83.58, 84.35, 84.45: **84.35** | 86.46, 86.70, 93.38: **86.70** (+2.8 %) | 73.24, 83.45, 85.11: **83.45** |
| prose | 74.49, 72.71, 57.33: **72.71** | 76.44, 77.32, 72.05: **76.44** | 82.07, 74.71, 74.48: **74.71** (-2.3 %) | 64.66, 67.86, 67.48: **67.48** |
| 22207 tokens | 61.76, 66.52, 61.61: **61.76** | 77.38, 77.51, 75.98: **77.38** | 79.03, 79.46, 78.42: **79.03** (+2.1 %) | not run |

Tokens per pass and kept drafts:

| Prompt | Depth 1 | Depth 2 |
|---|---|---|
| code | 1.887 (88.7 % kept) | 2.375 (168 passes, 92 of three rows; both drafts kept in 90) |
| prose | 1.709 | 1.860 (215 passes, 42 of three rows) |
| 22207 tokens | 1.852 | 2.247 (178 passes, 73 of three rows) |

The ungated runs are three more rounds right after the others (14:59 to 15:04).

- The estimate (+4 % code, -7 % prose for an ungated depth 2) was close. Profile 1 (200 tokens of code) gave a
  two-row pass at 20.1 ms and a three-row pass at 26.3 ms, so the third row costs 6.2 ms.
- Without the gate, a third row on every pass loses on prose (67.48 against 76.44) and does not gain on code.
- With the gate, about half the passes on code and a fifth on prose run three rows. The gain is +2 to 3 % where drafts
  are easy (code, the long prompt) and a 2 % loss on prose. On prose, the second block step that the gate then throws
  away costs 1.3 ms per pass.
- A simulation over the ungated runs' per-pass probabilities (`RL_QWEN4_MTP_TRACE`) put the best gates at about
  +5 % on code and +1 % on prose. No gate made depth 2 clearly faster on both.
- llama.cpp's +9.5 % from depth 2 comes from a cheaper third row relative to its pass. On this runtime the third row
  is almost a third of a pass.

**Default.** Depth 1 stays the default everywhere: `generate --mtp`, `redlite-qwen4-server --mtp`, and
`redlite serve --qwen4 --native`, which passes `--mtp`. The gain is a few percent on two prompts, against a loss on
the third. Depth 2 is an option: `--mtp-depth 2 [--mtp-pmin P]`, and `--engine-args --mtp-depth 2` through the
launcher. `qwen4_server_check.py --mtp --mtp-depth 2` checks it in the server.

### Scope boundary (MTP depth 2)

- Implemented and checked on the M4 Max 48 GiB, on ISTA IQ3_S. Covered: every kept row and every take-back
  state bit for bit against single steps, on 60 ids and in the `--long` check past 2048 positions, plus the model-free
  test. UD-Q4_K_XL ran only the 60-id verify and one 200-token answer; it had no speed runs.
- The speeds are medians of three runs of one prompt per kind. The differences between depth 1 and depth 2 (2 to
  3 %) are of the order of the run-to-run spread on prose. Nothing was measured on 24 GiB.
- Not done:
  - depth 3;
  - a gate computed on the GPU (the probabilities are computed on the CPU over the 248,320 logits);
  - a cheaper third row.

## Scope boundary

- Every number is from the M4 Max 48 GiB, through llama.cpp or Red Lite's native code as each section says. Nothing
  was measured on 24 GiB (the M4 Pro 24 GiB test machine is gone since 2026-12-20), and Strata was not run.
- The agent suites cannot rank Qwen4 files; a harder long-task suite is needed before choosing the 24 GiB file.
  That suite (xhard, `scripts/dev/agent_tasks_xhard.py`) ran twice on five builds on the M4 Max and did not rank
  them ([REDLITE_DEV86_SUBAGENT.md](REDLITE_DEV86_SUBAGENT.md), section 8); nothing of it ran on 24 GiB.
- `redlite serve --qwen4` is llama.cpp behind Red Lite's launcher: its speed and memory are llama.cpp's. One run of
  each agent suite is a check of the setup, not a comparison.
- The pinned llama.cpp oracle (7798007a2) does not know Qwen4: the port's stage 2 uses the second pin as its oracle.
- The CPU reference is checked on one machine (M4 Max). The 2200-token check ran on UD-Q4_K_XL only; UD-IQ3_XXS
  and UD-Q6_K_XL passed the short checks (48 and 60 tokens, two greedy continuations), and so did ISTA-DASLab's
  IQ3_S and IQ3_XXS and Swift's IQ3_S against the Metal oracle, each with unsloth's n-gram table. The MTP
  block: section 7. The tokenizer is checked against llama.cpp on two files, the chat template only as a fixed
  one-turn prefix.
- The Metal decode and prefill match the CPU reference on two files (ISTA IQ3_S, UD-Q4_K_XL) over 68 tokens with a
  4096 MiB cache, and on ISTA IQ3_S over 2551 tokens (2545 prompt ids, block choice from position 2051) with
  17408 MiB, and over 4248 positions after stage 6 (section 9), on the M4 Max only. Its speed after the third round
  (ISTA IQ3_S, one 1546-token prompt, three runs: 849 tok/s prompt, 70.9 tok/s decode) is below llama.cpp's on the
  same file (1193 and 77.8 without drafts, 105.2 with them on code). The native server (section 8) runs it behind the
  OpenAI API, at about 67 tok/s past 2048 positions after stage 6 (78 with drafts; section 9).
- The parity oracle must run on Metal: llama.cpp's CPU backend quantizes the activations, and its worst layer
  differs by the order of 1e-2 (3.1e-2 on UD-IQ3_XXS, 6.7e-2 on ISTA IQ3_S; `docs/WHAT_DID_NOT_WORK.md`).
- The selection is checked against llama.cpp up to 2200 positions (at most 38 of 550 blocks dropped), and the Metal
  choice against the CPU reference up to 4248 positions (section 9). Contexts where most blocks are dropped (131K,
  262K) are not checked.
- The field-validation workflow step for Qwen4 was written but never run: the M4 Pro runner it was written for is
  gone (2026-12-20). The workflow runs by hand on any self-hosted Apple Silicon runner registered later.
