# Performance records

This page was part of the [README](../README.md).

† Measured on an M4 Pro 24 GiB before 2026-12-20. That machine is no longer available, so these are dated
observations; the project has not run release 0.10.0 or later on a 24 GiB Mac.

<p align="center">
  <img src="img/decode_m4max.svg" alt="Decode speed on the M4 Max by release, with the llama.cpp reference">
  <img src="img/prefill_m4max.svg" alt="Prompt ingestion of 8192 tokens on the M4 Max by release">
</p>

- **Qwen4-35B-A3B as a sub-agent** (dev86, M4 Max, llama.cpp behind `redlite serve --qwen4`, not Red Lite's Metal
  code; one run per setting, nothing on 24 GiB): ISTA-DASLab's IQ3_S (16.61 GB) decodes 110.7 / 91.3 tok/s on code /
  prose with 24.6 GiB resident, as fast as UD-Q4_K_XL (24.72 GB, 97.8 to 105.9 / 81.4 to 88.0), at a KL divergence
  of 0.074 against 0.030. The MTP head at depth 2 adds 41 % on code and 17 % on prose. The six-task agent suite
  passes at every effort and on almost every file, so it no longer ranks them. Two runs of the ten-task xhard suite
  through `redlite delegate` (thinking high, 131072 context) did not rank five builds either: each passed 7 to 9
  tasks per run, and the two runs used different loop guards. On one build, effort `xhigh` and one round of self
  review wrote 1.4 to 1.7 times the tokens of `high` in more than twice the time and passed no more tasks. Over
  seven runs on four builds `low` passed 59 of 70 tasks against `high`'s 67 of 80, with 0.83 times the tokens; two
  runs of one build differed more than the efforts did, so `high` stays the default. `--idle-unload SECONDS` gives the memory back between uses, with either server
  ([FINDINGS, section 11](FINDINGS.md#11-qwen4-as-a-local-sub-agent); clients, memory and idle unload after
  0.11.0: [section 12](FINDINGS.md#12-the-local-server-in-daily-use)).

**Method.** Greedy decode of 256 tokens after a short chat prompt; prefill of the first
N ids of `tests/fixtures/long_context_prompt.txt`; `scripts/dev/bench_m4.sh --reps 3
--cool 90`, median of three cooled runs; the pinned llama.cpp measured on the same ids
(`--only llama`, fully resident, its default batch sizes). Records:
`benchmarks/m4max-48gb-0.4.1.json` (0.4.1), `benchmarks/m4max-48gb-0.4.0.json` (0.4.0) and the
older files listed below. Nothing is extrapolated from one machine to another.

**0.5.0, M4 Max 48 GiB** (2026-10-03, clean build; `benchmarks/m4max-48gb-0.5.0.json`):

- **Every expert resident:**
  - decode IQ2_XXS **86.24 tok/s**, IQ3_XXS **79.91 tok/s**;
  - with MTP, 87–104 tok/s on IQ2_XXS depending on the text;
  - prompt ingestion at 8192 tokens 917–927 / 902–912 tok/s.
- **Short-prompt and 4 GiB-cache numbers** varied too much between runs that session to be compared with 0.4.1;
  every run is in the record.

**0.4.1, M4 Max 48 GiB** (commit 9bb6e41 sources, clean build, 2026-10-01; prefill with the engine's
default 2048-token chunks at both cache sizes):

| GGUF | Expert cache | Decode | Prefill 1100 tokens | Prefill 8192 tokens |
|---|---|---:|---:|---:|
| IQ2_XXS | full (17,316 MiB) | **81.15 tok/s** | 900.4 tok/s | 921.5 tok/s |
| IQ2_XXS | 4 GiB | 52.89 tok/s | 808.9 tok/s | 898.9 tok/s |
| IQ3_XXS | full (28,800 MiB) | **76.88 tok/s** | 876.7 tok/s | 917.5 tok/s |
| IQ3_XXS | 4 GiB | 49.59 tok/s | 763.0 tok/s | 889.2 tok/s |

The pinned llama.cpp on the same ids (0.4.0 measurement, unchanged pin): IQ2_XXS 72.46 / 858.3 /
893.7, IQ3_XXS 68.54 / 861.3 / 900.7 tok/s (decode / prefill 1100 / 8192); IQ3_XXS prefill 1100
re-measured 2026-10-01: 878.8.

**0.4.0, M4 Max 48 GiB:**

| GGUF | Expert cache | Decode | Prefill 1100 tokens | Prefill 8192 tokens | llama.cpp decode / prefill 1100 / 8192 |
|---|---|---:|---:|---:|---:|
| IQ2_XXS | full (21,312 MiB), chunks of 2048 | 71.15 tok/s | **891.9 tok/s** | **926.9 tok/s** | 72.46 / 858.3 / 893.7 |
| IQ2_XXS | 4 GiB, chunks of 512 | 47.77 tok/s | 545.8 tok/s | 645.6 tok/s | - |
| IQ3_XXS | full (29,376 MiB), chunks of 2048 | 63.39 tok/s | 786.0 tok/s | 860.3 tok/s | 68.54 / 861.3 / 900.7 |
| IQ3_XXS | 4 GiB, chunks of 512 | 43.8 tok/s (36.9–46.9) | 428.4 tok/s (401–509) | 588.3 tok/s | - |

The IQ3_XXS 4 GiB rows vary with the page cache (the 31.7 GB file does not stay cached
next to other runs' 29 GiB of expert slots). The 0.3.0 native runtime did 71.50 / 47.93
tok/s decode and 307.3 / 212.6 tok/s prefill on the IQ2_XXS file under the same method
(`docs/REDLITE_DEV28_CI_RELEASE.md`).

**Earlier measurements:**

| Machine | Build | Expert cache | Decode, short context | Decode @ ~4096 | Decode @ ~8192 | Prompt ingestion |
|---|---|---|---:|---:|---:|---:|
| M4 Max 48 GiB | native 0.3.0 | 22 GiB (all resident) | 69.8–72.7 tok/s | 63.8–65.5 tok/s | 56.3–57.4 tok/s | 1100 tokens: 314.3 tok/s (4 GiB cache) |
| M4 Max 48 GiB | native 0.3.0 | 4 GiB | 46.5–50.1 tok/s | 42.3–43.6 tok/s | 38.8–39.2 tok/s | 4096 tokens: ~266 tok/s, 8192 tokens: ~203 tok/s |
| M4 Pro 24 GiB† | native dev18 (`280f788`) | 4 GiB | 27.8 tok/s | not measured | not measured | 16.3 tok/s (token by token; there was no batched prefill yet) |
| M4 Pro 24 GiB† | launcher 0.2 (llama.cpp Metal, resident) | n/a | 36.4–38.0 tok/s | not measured | not measured | 236.7–258.8 tok/s (256-token prompts) |

Records of the earlier rows: `benchmarks/m4max-48gb-native-dev19.json` (dev19–dev26),
`benchmarks/m4pro-24gb-native-dev18.json`, `benchmarks/m4pro-24gb-sweep-2026-09-02.json`
(the launcher's 4K/8K rows there are context sizes, not decode positions).

**M4 Pro 24 GiB†, dev47 build** (commit 91481ea, 2026-10-02, AC power, IQ2_XXS, 4 GiB cache;
`scripts/dev/small_mac_session.sh`): decode 33.00 tok/s, prefill 280.8 tok/s (1100 tokens) and 349.8 tok/s
(8192 tokens); native outputs bit-identical to the M4 Max's. Record: `benchmarks/m4pro-24gb-2026-10-02.json`,
`docs/REDLITE_DEV47_LONG_CONTEXT.md`. The project has measured nothing on a 16 GiB Mac (one user report is under
[Limits](../README.md#limits)).
