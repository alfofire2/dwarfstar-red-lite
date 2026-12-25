# Correctness

This page was part of the [README](../README.md).

- **Greedy output** is token-identical to the pinned llama.cpp on the regression prompts,
  for both GGUFs (Bartowski's IQ2_XXS and IQ3_XXS; `scripts/regress_m4.sh MODEL`: 60 checks, all passed on IQ2_XXS on the M4 Max 48 GiB
  for release 0.11.0; on a file with another layout the 13 dense stage tools that only know the IQ2_XXS layout are skipped).
- **Logits** match llama.cpp: short context KL ≤ 1e-5 (IQ3_XXS: 1.4e-12); after an
  1100-token prompt max-logit difference ≤ 2.0 and KL ≤ 2e-2; at 4096 and 8192 positions
  every argmax agrees over 100 steps.
- **Dequantization.** The CPU reference decodes every quant type of both files
  bit-identically to ggml's own `to_float` (`scripts/dev/dequant_check.sh`).
- **Kernels.** Every kernel change is gated by a CPU-oracle parity run: a double-precision
  implementation of the same graph in the same process. Any router top-k divergence fails
  the gate.
- **Model-free tests.** The GGUF readers are fuzzed. The model-free tests run under
  ASan/UBSan (`make sanitize`), and so does a real chat turn. `scripts/dev/local_ci.sh` runs
  every model-free check before a merge.
- **What did not work:** `docs/WHAT_DID_NOT_WORK.md` lists every reverted attempt, trap and
  unreached target with its measurement.
- **Details:** `docs/REDLITE_DEV18_ENGINE.md` (the engine); `docs/REDLITE_DEV22_*` to
  `docs/REDLITE_DEV26_*` (0.3.0 performance); `docs/REDLITE_DEV28_*` to `docs/REDLITE_DEV32_*`
  (0.4.0).
