# Red Lite dev86: Qwen4-35B-A3B, baseline and plan

Status: baseline measured; the launcher serves Qwen4 through llama.cpp (section 4); the native port is a plan.
Nothing of Qwen4 runs in the native engine yet. Apple M4 Max 48 GiB (macOS 27.0.1),
2026-12-09/10. The M4 Pro 24 GiB was offline: no number here is from a 24 GiB Mac.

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
  add `--host 0.0.0.0 --engine-args --api-key KEY`.

## 5. Stages of the native port

1. GGUF: split files, BF16 and IQ4_NL, the Qwen4 metadata arrays, the layer audit.
2. CPU reference of the whole graph, checked against llama.cpp logits and greedy tokens.
3. Metal decode: dense kernels, K-quant expert kernels on the existing pool, hyper-connections, QSA, PLE.
4. Batched prefill.
5. MTP, the server (template, reasoning, tool calls), state checkpoints.
6. Long context: 8-bit or half KV, selection cost at 262K and beyond.
7. 24 GiB: bounded cache with 4 to 5 bit experts against the 3-bit file, on the M4 Pro; Red Lite mixes.

Each stage keeps the project's rule: a CPU reference, a parity tool, and a real-model run before "validated".
What the port has to beat on 48 GiB is the table of section 2: 106 tok/s decode and 880 to 915 tok/s ingestion.

## Scope boundary

- Every number is from the M4 Max 48 GiB with llama.cpp. Nothing was measured on 24 GiB, and Strata was not run.
- The agent suites cannot rank Qwen4 files; a harder long-task suite is needed before choosing the 24 GiB file.
- `redlite serve --qwen4` is llama.cpp behind Red Lite's launcher: its speed and memory are llama.cpp's. One run of
  each agent suite is a check of the setup, not a comparison.
- The pinned llama.cpp oracle (7798007a2) does not know Qwen4: the port's stage 2 uses the second pin as its oracle.
