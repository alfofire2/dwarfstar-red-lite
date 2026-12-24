# dev87: the n-gram table stays in the page cache

Qwen4 adds, at layer 1, sixteen rows of an n-gram table per token (`per_layer_token_embd.weight`: 160,003,584 rows of
128 values, IQ4_NL, 72 bytes a row, 10.73 GiB, normally part 2 of the GGUF). The native runtime reads the rows on the
CPU from the mapped file. Each row is one random page of that file, so a row whose page is not in the page cache is a
read from the SSD. This milestone found that on new text most of them were, measured what it cost, and removed the
cause.

All numbers: Apple M4 Max 48 GiB, macOS 27.3.1, 100 W charger, ISTA-DASLab IQ3_S with the n-gram table of UD-Q4_K_XL,
`redlite-qwen4 generate --chat --metal --cache-mib 18432 --context 65536 --batch 2048 --max-tokens 300`, no MTP,
`RL_QWEN4_PROFILE=1`, 2026-12-23.

## How it was found

The agent suite through the native server decodes at about 80 tok/s where short benchmark prompts give 93 to 99. A
profile of one step at a 29,232-token prompt against a 54-token prompt (21:50 to 21:56 CET):

| per step | 54-token prompt | 29,232-token prompt |
|---|---:|---:|
| wall | 13.46 ms | 15.22 ms |
| GPU busy | 12.92 ms | 14.05 ms |
| CPU: n-gram table rows | 0.012 ms | 0.543 ms |

The GPU part (+1.13 ms) is the indexer scoring and choosing blocks over a long context (`RL_QWEN4_PROFILE=2`: the
indexer stage 0.22 to 1.44 ms, attention itself unchanged at 1.54). The CPU part has no loop over the context: it is
sixteen row reads. The same long prompt read at 736 tok/s the first time and at 887, 932 and 1020 tok/s in the next
three runs.

## The cause

`scripts/dev/page_cache_resident.py FILE...` prints how much of a file is in the page cache (`mincore` over a mapping).

- After a day of runs 38 % of the table was resident, with 85 % of the machine's memory free.
- A prompt never read before, at 37.8 % resident (21:58 to 22:01 CET): n-gram rows 0.869 ms per step, prompt
  795.8 tok/s, decode 62.70 tok/s. The same prompt again: 0.030 ms, 967.1 tok/s, 67.69 tok/s.
- With the whole table read first (`cat TABLE > /dev/null`, 100 % resident) another new prompt was no better: 1.341 ms
  per step, 845.6 tok/s, 61.44 tok/s, and the table was back at 47.1 % after the run. **Opening the model pushed it
  out:** at full residency the runtime reads every routed expert once (12.64 GiB) through the page cache, into
  slabs it keeps. Those cached pages are never read again, and with what the process holds they do not fit beside
  the table in 48 GiB.
- With the table read first and the expert reads past the page cache (`RL_POOL_NOCACHE=1`, an option of dev46), two
  more new prompts (22:02 to 22:03 CET): 0.014 and 0.129 ms per step, 1045.6 and 1041.6 tok/s, 67.83 and 67.53 tok/s;
  the table stayed at 95.6 % or more.
- The start costs nothing: the whole process for a one-token answer took 3.21 and 2.98 s with the reads past the cache,
  3.99, 3.27 and 3.12 s through it. One start through the cache took the table from 95.6 % to 60.5 % resident.

## The change

In `rl_qwen4_metal_open`, only when the expert cache holds every routed expert (the GPU-routed path, which the
launcher uses on a Mac of 40 GiB or more):

- the expert pool reads past the page cache (`redmetal_topk_pool_set_nocache`, `F_NOCACHE` on the pool's own
  descriptor; `RL_POOL_NOCACHE=0` restores the cached reads);
- after the preload a background block reads the table once (8 MiB reads on its own descriptor, utility priority;
  `RL_QWEN4_PLE_WARM=0` skips it). It touches nothing of the model, so closing the model or leaving the process while
  it runs is safe. The pages stay ordinary page cache: the system can take them back, and then the rows cost what
  they did before.

No arithmetic changes: the same bytes are read. Qwen3-Next's engine is not touched (it has no such table).

## Measured

Old (`RL_POOL_NOCACHE=0 RL_QWEN4_PLE_WARM=0`) against new (the defaults), alternated, each run on a text the machine
had not read (80,000 bytes of a source or documentation file and a question), 22:07 to 22:11 CET. One run per text.

| run | table resident before / after | n-gram rows per step | step | prompt | decode |
|---|---|---:|---:|---:|---:|
| old 1 | 94.7 % / 65.0 % | 0.625 ms | 15.40 ms | 27,276 tokens at 830.3 tok/s | 64.75 tok/s |
| new 1 | 65.0 % / 100 % | 0.013 ms | 14.77 ms | 28,941 at 934.8 | 67.50 |
| old 2 | 100 % / 73.7 % | 0.375 ms | 15.64 ms | 26,344 at 769.8 | 63.75 |
| new 2 | 73.7 % / 100 % | 0.014 ms | 14.36 ms | 25,157 at 990.6 | 69.44 |
| old 3 | 100 % / 78.7 % | 0.378 ms | 15.47 ms | 26,503 at 824.3 | 64.47 |
| new 3 | 78.7 % / 100 % | 0.013 ms | 14.64 ms | 19,188 at 1011.4 | 68.10 |

Medians: prompt 824.3 to 990.6 tok/s (+20 %), decode 64.47 to 68.10 tok/s (+5.6 %). The texts differ between the
runs, so the per-step row time is the direct comparison; the old runs here started with most of the table resident,
which is kinder to them than a machine that has done other work.

The prompt speeds published before this change (about 1030 tok/s on a 19,466-token prompt, 1080 on 9,744) were
medians over repeated runs of one prompt, whose rows were cached after the first run. They are what the runtime
does with the rows in memory; the first read of a new text was slower, by the amounts above.

## The agent suite: no gain measured there

The ten xhard tasks through `redlite serve --qwen4 ISTA-IQ3_S --native` (context 131072, two drafts behind the gate,
`delegate` driver, thinking high), one sampled run with the change (22:19 to 23:30 CET) beside the one of the same
evening without it (20:36 to 21:48 CET, [the gate record](REDLITE_DEV87_GATE.md)):

| | without the change | with it |
|---|---:|---:|
| tasks solved | 8 of 10 (357 of 360 hidden tests) | 10 of 10 (360 of 360) |
| decode, all requests | 82.3 tok/s (222,339 tokens) | 83.3 tok/s (266,239 tokens) |
| prompt tokens read, all requests | 717.7 tok/s (135,690 tokens) | 693.2 tok/s (137,409 tokens) |
| prompt, requests reading 2000 tokens or more | 833.3 tok/s | 787.7 tok/s |
| GPU energy | 0.421 J/token | 0.409 J/token |
| tokens per verify pass | 2.52 | 2.56 |
| wall | 72 min | 71 min |

Decode +1.3 % is inside the spread of two runs of one configuration (77.8 and 79.7 tok/s in the morning's one-draft
runs), and the prompt figures are lower, not higher. The two more tasks are sampling: the change alters no
arithmetic. **So the gain above did not show in an hour of agent work on this Mac.**

After the run the table was 68.8 % resident (7.38 of 10.73 GiB), although the server had read it whole at its start.

**Why: a long context takes the memory the table sits in.** The launcher's server, started the same way, then two
prompts of about 70,000 tokens (200,000 bytes of `native/redmetal_qwen4.m`, then of `native/redmetal_engine.m`, a
40-token answer each; 2026-12-24 00:49 to 00:54 CET, one run per column):

| | K/V float32 (the default) | `--kv f16` |
|---|---:|---:|
| idle, 15 s after the start: table resident / process footprint | 100 % / 18 GB | 100 % / 18 GB |
| after the first prompt (70,958 tokens) | 47.5 % / 26 GB | 100 % / 24 GB |
| after the second (67,202 tokens) | 56.8 % / 26 GB | 99.4 % / 24 GB |
| the first prompt read at | 802.1 tok/s | 951.2 tok/s |
| the second | 835.6 tok/s | 957.5 tok/s |

An idle server keeps the table (100 % over 80 s). One 71,000-token prompt grows the process by 8 GB and the system
takes that from the table's pages: 26 GB of process, 10.73 GiB of table and what else runs on the Mac do not fit in
48 GiB. With the state in half precision ([the half K/V record](REDLITE_DEV87_KV16.md)) the process stops at 24 GB and
the table stays. The prompt speeds of the two columns are one run each, the float32 one first, and half K/V may change
the attention's own speed, so they are an observation, not a measured effect of the table. `--kv f16` is opt-in and
not parity-exact.

**The agent suite with `--kv f16`: no gain to see either.** The same ten tasks through the same server with
`--kv f16` added (2026-12-24 00:55 to 01:59 CET, one sampled run, the code with the change), beside the two float32
runs above:

| | float32, without the change | float32, with it | `--kv f16`, with it |
|---|---:|---:|---:|
| tasks solved | 8 of 10 (357 of 360) | 10 of 10 (360 of 360) | 7 of 10 (332 of 360) |
| decode, all requests | 82.3 tok/s | 83.3 tok/s | 84.3 tok/s (220,593 tokens, 171 requests) |
| prompt tokens read, all requests | 717.7 tok/s | 693.2 tok/s | 759.9 tok/s (117,248 tokens) |
| prompt, requests reading 2000 tokens or more | 833.3 tok/s | 787.7 tok/s | 858.2 tok/s |
| GPU energy | 0.421 J/token | 0.409 J/token | 0.417 J/token |
| tokens per verify pass | 2.52 | 2.56 | 2.53 |
| table resident after the run | not measured | 68.8 % | 84.6 % |
| wall | 72 min | 71 min | 64 min |

Decode is 1.2 % above the float32 run with the change, inside the spread of such runs. Prompts were read 6 to 10 %
faster than in the two float32 runs, which themselves differ by 3.5 % the other way; the requests are not the same
ones (each run samples its own conversation) and half K/V changes the attention's own work, so this is not a
measured effect of the table. The three unsolved tasks are one that hit its 1200 s limit with every hidden test
passing, one at 76 of 79 and one at 4 of 29: one sampled run, no evidence for or against half K/V in agent work.
Even with the smaller state the table ended at 84.6 %: the tasks' own compilers and test runs use memory too.

**What follows.** Keeping the table resident through a long session would need a state that takes less memory or
grows with use (K/V is allocated for the whole context at the start, and the whole of it enters the footprint at the
first prompt, [the context record](REDLITE_DEV87_CONTEXT.md)). Nothing measured here says an agent session would get
faster for it, so that change is not made. It stays a memory candidate: a float32 state that grows with the used
context would leave room on a 48 GiB Mac for other programs at short contexts.

## Checks

On the final code, Apple M4 Max 48 GiB, macOS 27.3.1, 2026-12-23 22:13 to 23:30 CET, ISTA IQ3_S with the table of
UD-Q4_K_XL:

- the three Qwen4 builds (`build_qwen4.sh`, `build_qwen4_metal.sh`, `build_qwen4_server.sh`): no warnings; the
  model-free Metal test passes;
- `scripts/dev/qwen4_metal_check.sh MODEL` at 18432 MiB: every line OK (decode and batched prefill against the CPU
  reference with 0 argmax mismatches, the MTP verify at depth 1 and 2 bit for bit, the greedy chat answer and the
  `--mtp` and `--mtp --mtp-depth 2` answers the same text);
- `scripts/dev/qwen4_server_check.py MODEL --ple TABLE --mtp`: YES; with `--mtp --mtp-depth 2 --mtp-pmin1 0.7`: YES;
  with `--state --mtp --mtp-depth 2 --mtp-pmin1 0.7`: YES;
- `scripts/dev/local_ci.sh`: PASS (ruff, compileall, `make native`, `make sanitize`, 215 Python tests);
- after those, 2026-12-23 23:35 to 2026-12-24 00:48 CET: `qwen4_metal_check.sh MODEL --long`: every line OK (600 and
  2545 ids, the 2545 also in chunks of 1000 and 2048: 0 argmax, expert set and block set mismatches; the depth-2 verify
  over the 2545: 0 not bit-identical); `RL_QWEN4_LONG_TEST=262100 redlite-qwen4-metal-test`: OK;
  `scripts/regress_m4.sh` on Qwen3-Next IQ2_XXS, `--quick`: pass=58 fail=0 skip=0;
- no sleep of the Mac during the runs.

## Scope boundary

One machine (Apple M4 Max 48 GiB, macOS 27.3.1, internal SSD), one model file with a borrowed table, full expert
residency (18432 MiB), plain decode in the A/B above. The table adds up to 10.73 GiB of page cache beside the
process's footprint (26.2 GiB at a full 131072 context with MTP, [the context record](REDLITE_DEV87_CONTEXT.md)). The
gain is measured on a process just started, with memory to spare; in an hour of agent work on this Mac a third of the
table left the page cache and no gain was measured (one sampled run on each side). Not measured: the row time inside
the server during that run, a full 131072 or 262144 context with the table resident, a Mac with more memory. Below full residency nothing changes, and nothing is claimed for a 24 GiB Mac, a slower disk or another
chip. llama.cpp was not measured on new text here.
