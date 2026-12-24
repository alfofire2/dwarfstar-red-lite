# dev87: a second long text, a full 4096-token chunk, and where Metal and the reference part

The long parity of `scripts/dev/qwen4_metal_check.sh --long` runs on one text (2,545 ids) and passes its strict
check: the routed experts of Metal and of the CPU reference are the same set at every token and layer, except where
two experts are within 1e-4 of the tenth probability (a near-tie, which the reference then follows). This record
runs the same comparison on another text and on a chunk size the checks did not cover, finds two expert sets that
differ by a little more than that tolerance, and locates the cause in the model, not in a kernel.

All numbers: Apple M4 Max 48 GiB, macOS 27.3.1, ISTA-DASLab IQ3_S with the n-gram table of UD-Q4_K_XL,
`redlite-qwen4 metal-parity MODEL --ple TABLE --tokens @IDS --cache-mib 4096 --threads 12`, 2026-12-24. The ids are
the first ids of the needle prompt of [the context record](REDLITE_DEV87_CONTEXT.md) (C sources).

## What was run

| ids | chunks | result | near-ties | expert sets that differ | block sets that differ | argmax | worst logit | KL worst |
|---:|---|---|---:|---:|---:|---|---:|---:|
| 4,200 | 4096, then 104 | **FAILED** | 11 | 2 | 0 (32 near-ties) | same | 5.9e-04 | 9.2e-10 |
| 4,200 | 2048 (the server's default) | **FAILED** | 11 | 2 | 0 (32 near-ties) | same | 5.9e-04 | 9.2e-10 |
| 1,700 | one chunk | OK | 7 | 0 | 0 | same | 1.1e-04 | 2.0e-14 |
| 1,700 | 512 | OK | 7 | 0 | 0 | same | 5.2e-04 | 4.0e-10 |

- **A full 4096-token chunk gives what chunks of 2048 give**: the same counts, the same two tokens, the same gaps.
  The question this run was started for is answered: the larger chunk is not less exact.
- **The two sets that differ** are at tokens 2,145 and 2,490, with the swapped expert 1.09e-04 and 1.10e-04 of the
  tenth probability away: a hair past the tolerance of 1e-04. The largest gap among the eleven near-ties is 4.4e-05,
  and the largest among the block near-ties 1.9e-05 of the best score (tolerance 5e-04).
  The strict check fails on this text with the default configuration; nothing else does (argmax, blocks, KL).
- The streams after a layer differ by up to **6.05e-03** of their largest value, at token 1,584, layer 28 (7.4e-03 in
  chunks of 512). On the 2,545-id text of the regular check the worst is 3.7e-04.

`metal-parity` now prints the near-tie and mismatch lines, with the gap, for tokens inside a prefill chunk too (it
printed them only for tokens with logits, so a failed chunk run did not say where).

## Why the streams part at token 1,584

Single steps from a state copied at position 1,583 (`--state-from 1583`), so both sides start equal. At token 1,584
the difference jumps at layer 26, a recurrent layer, with no expert near-tie there:

| after layer | R24 | R25 | R26 | A27 | R28 |
|---|---:|---:|---:|---:|---:|
| Metal against the reference | 1.9e-06 | 4.8e-06 | 4.2e-04 | 4.3e-04 | 4.3e-04 |

The same three steps with other kernels and other arithmetic, each a deterministic result:

| change | R26 |
|---|---:|
| none (DeltaNet state on `q4_dn_state_r4`) | 4.2e-04 |
| `RL_QWEN4_STATE_SG=1` | 3.8e-04 |
| `RL_QWEN4_STATE_SG=0` | 6.4e-07 |
| `RL_QWEN4_ROWS_WIDE=0` | 7.4e-05 |
| `RL_QWEN4_ATTN=0` | 2.7e-04 |
| `RL_QWEN4_EX_SPEC=0`, `RL_QWEN4_FFN_FUSE=0` | 4.2e-04 |
| the reference's DeltaNet sums in double | 2.8e-04 |
| the kernels compiled with safe math, against the double-sum reference | 7.5e-04 |

The first rows look like a defect of the SIMD state kernels: the one-thread-per-row kernel agrees with the reference
to 6e-07. It is not. The values move between 6e-07 and 8e-04 with any change of rounding anywhere, in no order, and
three attempts at a more exact state kernel (a softplus without the `1 + e^x` cancellation, the precise `exp`, safe
math) only moved them again. The state sums themselves are well conditioned at this token: per head, the absolute terms of
a readout sum to at most 12 times the size of the result on average.

The measurement that settles it uses the reference alone. Two runs of the CPU reference that differ only in the order
of the additions of the DeltaNet sums (sequential, or 32 partial sums added pairwise), at token 1,584:

| stage of layer 26 | difference between the two reference runs |
|---|---:|
| streams before the layer | 4.6e-07 |
| DeltaNet branch | 8.5e-07 |
| streams after the DeltaNet write | 5.1e-07 |
| **hyper-connection read before the FFN** | **1.8e-05** |
| FFN branch | 8.9e-05 |
| streams after the layer | 3.3e-05 |

Layer 25 carries 4e-07 to 5e-07 from end to end. The second hyper-connection read of layer 26 multiplies a rounding-level
difference by 35 at this token, and the FFN by 5 more. That read normalizes the four streams, projects their 8,192
values down to a low-rank vector, expands it to a gate per element and mixes the streams through it; at this token a
small change of the projection moves the gates. It is the model's own arithmetic, so two correct float32
implementations part there by 1e-05 to 1e-03, and whatever reaches the next routers with that difference can swap two
experts whose probabilities are 1e-04 apart. In a prefill the states have already drifted by 1e-05, which the same
read turns into the 6e-03 of the table above.

## What follows

- The strict expert-set check is a property of a text as much as of the code: it passes on the regular 2,545 ids
  and fails by 1.1e-04 against 1e-04 on 4,200 ids of C sources. The tolerance was not changed: a failure there now
  needs its gaps read (they are printed) before it is called a regression. The same was already recorded for
  llama.cpp against itself with another prefix batch.
- No kernel was changed. By the arithmetic of float32 the softplus of the state kernels loses digits for inputs
  between -8 and -3 (up to 2e-04 of the softplus at -8, about 1e-06 of the decay; an estimate, not a measurement),
  which is of the size of the other float32 rounding and was left alone.
- A run that reports a difference at one layer of one token is not evidence about the kernel of that layer until the
  same change of rounding has been tried inside the reference.

## Scope boundary

One machine (Apple M4 Max 48 GiB), one model file (ISTA-DASLab IQ3_S), one text (the first 4,200 ids of the needle
prompt), a 4096 MiB expert cache. The cause was located at one token (1,584) and one layer (26); the two tokens whose
expert sets differ (2,145 and 2,490) were not taken apart the same way, and the amplification was not measured at
other tokens or on other files. The attempts at a more exact state kernel were scratch builds and are not in the
tree. llama.cpp was not run on this text.
