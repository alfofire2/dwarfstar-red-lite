# dev87: prompt reading and the DeltaNet recurrence

Later items of this block add their sections to this file.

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

### Scope boundary

- One machine (M4 Max 48 GiB, macOS 27.3.1), one model file (ISTA IQ3_S). No claim for other Macs or builds.
- Not bit-identical to the previous kernel; only the bounds and near-tie counts above are claimed.
- No decode gain is claimed.
- Speed with the whole experts set resident (18432 MiB); not measured with a bounded expert cache.
