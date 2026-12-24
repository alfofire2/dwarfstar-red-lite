# dev87: the native Qwen4 server against llama.cpp, same day, same power

`redlite serve --qwen4` starts llama.cpp by default and Red Lite's own Metal runtime with `--native`. After the dev87
decode and context work the question was whether `--native` should become the default. It should not yet. This page
holds the measurements behind that answer, all taken on 2026-12-23 on one Apple M4 Max 48 GiB (macOS 27.3.1, 100 W
charger) with one file: ISTA-DASLab's IQ3_S with unsloth's n-gram table. Record:
`benchmarks/m4max-dev87-qwen4-engines.json`.

- **native:** `redlite-qwen4-server`, every expert resident (18432 MiB), the MTP block of the same file, one draft per
  pass (its default).
- **llama.cpp:** 3a4d304 on Metal, the separate Q8_0 MTP head, two drafts per pass (the launcher's default).

## Agent work: the xhard suite

Ten tasks with 360 hidden tests, thinking high, `redlite delegate` through pi, 1200 s per task, context 131072, sampling
at temperature 1.0. Two runs per engine, one after the other.

| engine | run | tasks passed | hidden tests | wall | tokens written | decode | GPU energy | GPU J per token |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| native | r1 | 8 of 10 | 356 of 360 | 3927 s | 202,228 | 77.8 tok/s | 88.4 kJ | 0.437 |
| native | r2 | 8 of 10 | 360 of 360 | 4871 s | 284,604 | 79.7 tok/s | 124.1 kJ | 0.436 |
| llama.cpp | r1 | 7 of 10 | 352 of 360 | 3884 s | 217,588 | 95.8 tok/s | 94.4 kJ | 0.434 |
| llama.cpp | r2 | 8 of 10 | 357 of 360 | 3321 s | 305,074 | 99.6 tok/s | 124.4 kJ | 0.408 |

- **What failed.** Native r1: `interp` at 75 of 79 hidden tests, `c_port` at the time limit with 36 of 36 (the model
  wrote for 234 s; a fuzz loop with subprocesses took the rest). Native r2: `interp` and `refactor_split` at the time
  limit, both with every hidden test passing. llama.cpp r1: `interp` 78 of 79, `db_migrate` 22 of 29, `worker_pool` at
  the time limit with 16 of 16. llama.cpp r2: `interp` 78 of 79, `refactor_split` 30 of 32.
- **Reading it.** 16 of 20 tasks through the native server, 15 of 20 through llama.cpp. With sampling and two runs
  per engine that is the same result: the two engines solve the suite equally well, and the native server's 131072 context held every task (in the longest one the mean prompt was
  about 69K tokens per request). llama.cpp writes 20 to 28 % more tokens per second of decode time (95.8 and 99.6 against 77.8 and
  79.7). Wall time: 65 and 81 minutes native, 65 and 55 llama.cpp. In the two runs where the model wrote most
  (285K tokens native, 305K llama.cpp) llama.cpp finished 26 minutes sooner; in the other two the times are equal.
- **Energy.** The GPU rail gives 0.41 to 0.44 J per written token on both engines.

## Power of the whole Mac

The five requests of the next section back to back for about four minutes per run, order native, llama.cpp, llama.cpp,
native. System load from the battery's `PowerTelemetryData` accumulator, GPU rail from `redlite-energy`.

| engine | tokens per wall second | system | GPU rail | system J per token | GPU J per token | idle system |
|---|---:|---:|---:|---:|---:|---:|
| native, one draft | 81.6, 81.8 | 99.1 W, 99.1 W | 34.8 W, 34.9 W | 1.21 | 0.427 | 8.2 W, 8.6 W |
| llama.cpp, two drafts | 91.8, 91.9 | 104.7 W, 104.5 W | 38.4 W | 1.14 | 0.418 | 7.9 W, 8.0 W |

Both engines load the machine at about 100 W. Per token llama.cpp needs 6 % less of the whole machine's energy, because
it writes more tokens per pass at nearly the same power.

## Decode speed by number of drafts

One server per configuration, context 32768, greedy, 600 tokens, each server's own log, second round.

| request | native, none | llama.cpp, none | native, 1 | llama.cpp, 1 | native, 2 | llama.cpp, 2 |
|---|---:|---:|---:|---:|---:|---:|
| code | 74.6 | 76.2 | 93.2 | 95.0 | 98.3 | 111.4 |
| prose | 74.5 | 76.4 | 82.1 | 86.7 | 81.9 | 84.4 |
| code, thinking | 74.6 | 75.9 | 89.4 | 91.7 | 93.0 | 97.4 |
| Italian | 74.0 | 76.7 | 72.6 | 78.6 | 70.2 | 72.8 |
| rewrite a file | 74.6 | 75.3 | 98.9 | 98.9 | 104.3 | 119.6 |

Tokens per second. Native depth 2 is `--mtp-depth 2` with its default `--mtp-pmin 0.9`; llama.cpp depth 1 is
`--engine-args --spec-draft-n-max 1`.

What a pass costs, from the same logs:

| | one step | two-token pass | three-token pass | drafts kept, code | tokens per pass, code, two drafts |
|---|---:|---:|---:|---:|---:|
| native | 13.4 ms | 20.2 to 21.0 ms | about 28.5 ms | 91.7 % of the first | 2.53 |
| llama.cpp | 13.1 ms | 19.8 to 20.2 ms | 24.3 to 24.7 ms | 89.6 % of the first | 2.70 |

- **Without drafts and with one draft the engines are level** (2 % and 0 to 4 % apart on code). The native block's
  first draft is kept slightly more often than llama.cpp's Q8_0 head's.
- **The gap is the three-token pass.** A third row costs the native runtime about 8 ms and llama.cpp 4.5. That alone
  takes code from 111 to 98 tok/s. The rest comes from `--mtp-pmin 0.9`, which makes 156 of 237 passes on code
  three-token ones where llama.cpp always drafts two (2.53 against 2.70 tokens per pass).
- **Always two drafts is not free either:** on Italian llama.cpp falls from 78.6 with one draft to 72.8 with two,
  below its own 76.7 without any. The native server with one draft is also below its plain decode on Italian (72.6
  against 74.0): the draft is kept in 53 % of the passes, and a pass costs 1.56 steps.
- **llama.cpp's text depends on the draft count** (the prose answer ends after 482 tokens with one draft and runs to
  the 600 limit with two). The native server writes the same ids with none, one or two drafts.
- **Later the same evening** (not alternated with llama.cpp, so no new row above): a gate on the native first draft
  (`--mtp-pmin1 0.7`) with two drafts gave 98.7 tok/s on code, 82.8 on prose, 74.1 on Italian and 105.3 on the file
  rewrite, at or above the native one-draft column on every request, and the launcher now starts the native server
  that way ([the gate](REDLITE_DEV87_GATE.md)). A profile of the verify pass alone put the native three-token pass at
  27.4 ms and its third token at 6.9 ms ([the verify pass](REDLITE_DEV87_VERIFY.md)).

## Decision

llama.cpp stays the default of `redlite serve --qwen4`.

- It is as good on the agent suite, faster where an agent spends its time (code and file rewriting with drafts), and
  needs no more energy per token.
- It ran the model's whole 262144 context on this Mac (measured with UD-Q4_K_XL); the native server stops at 131072
  with MTP.
- `--native` remains the choice for exact repeatability across draft counts, for `--state-dir` (a restart or a
  changed question restores the prefix instead of reading it again) and for an installed copy without llama.cpp.

Follow-ups this opened: the cost of the extra rows of the verify pass, and a confidence gate on the first draft so
that unsure drafts cost one step instead of a pass.

## What the comparison corrected

The xhard record of 2026-12-19 (`benchmarks/m4max-dev86-qwen4-xhard.json`) had llama.cpp at 72 to 76 tok/s and 13.7 W
of mean GPU power on this file. Set beside today's native runs it read as "the native server is as fast and draws
twice the power". Both halves were wrong: that record ran on a 48 W charger with the battery draining, and at 100 W
llama.cpp decodes at 95.8 tok/s and draws 39 W on the GPU rail during model time (native: 32 to 33 W). The record
already says its power was not controlled; it must not be used as a speed or power baseline.

## Scope boundary

- One machine (Apple M4 Max 48 GiB, macOS 27.3.1), one file (ISTA IQ3_S), one day. Nothing here was measured on a
  24 GiB Mac, and no other Qwen4 build was compared.
- xhard: two runs per engine at temperature 1.0, different draft counts per engine (the defaults). It ranks nothing
  finer than "the same".
- Power: the system figure is the battery's own accumulator read between two registry updates (about a minute
  apart), not an external meter. CPU rails cannot be read without root on macOS 27. The 100 W charger gave the
  system about 85 W, so the battery covered the rest while the model wrote (80 % at 08:47, 75 % at 13:01, 58 % at
  14:03, after the second llama.cpp run). The rates show no sign of a limit, but the runs were not on mains alone.
- The speed matrix is one server run per configuration, two rounds, no alternation between configurations. The first
  round of the first configuration was slower and is not in the table.
- Texts were not compared between engines.
