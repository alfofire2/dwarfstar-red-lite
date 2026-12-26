# dev87: contexts above 65536 tokens for the native Qwen4 runtime

`redlite-qwen4-server` and `redlite-qwen4` on Qwen4-35B-A3B (model limit 262144 positions). Everything here was measured on
one Apple M4 Max 48 GiB (macOS 27.3) on 2026-12-23, on one file: ISTA-DASLab IQ3_S with unsloth's n-gram table.
MODEL is `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf`, TABLE is `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`.

## What changed

1. **The CPU reference's K/V and indexer rows are no longer touched when only Metal runs.** `rl_qwen4_open` allocated
   them and `rl_qwen4_reset` wrote zeros over them, so a server kept a second copy of its context state resident without
   ever reading it. They are now `calloc`ed and not cleared at a reset: a row at or past the position is never read. The
   offline test replays its tokens after a reset over a full context of other ids and wants the same bits.
2. **Guards.** `rl_qwen4_open` refuses a context above the file's `qwen4exp.context_length`. `redlite-qwen4 --tokens`
   dropped every id past 65536 without a word; it now takes any number, reads `@FILE`, and refuses anything that is no id.
3. **Parity from any position.** `rl_qwen4_metal_to_cpu` copies Metal's state into the CPU reference.
   `redlite-qwen4 metal-parity` and `parity` take `--state-from P`: the first P ids through the Metal prefill, then the
   comparison. The model-free Metal test runs it at 65500 (`RL_QWEN4_LONG_TEST=262100` for another position).
4. **Checkpoints (`--state-dir`).** A checkpoint larger than `--state-max-mib` is not written, with a log line. Before,
   it was written and the trim that follows deleted it, after every older file.
5. **Pings.** While a long prompt is read, a streaming client that has heard nothing for 10 s gets the response headers
   and a ping (an SSE comment, or Anthropic's `ping` event). Only the Qwen4 server turns it on
   (`rl_server_config.ping_ms`); the Qwen3 server is unchanged.
6. **`redlite serve --qwen4 --native` starts with a 131072 context on Macs of 40 GiB and more** (65536 before, and still
   65536 below, where nothing was measured). `redlite delegate --native` follows the same rule for the server it starts and the window it tells pi. The launcher warns when a full
   context would take more than 70 % of the Mac's memory (`qwen4_native_gib`).

## Memory

Process footprint (`proc_pid_rusage`), server with `--cache-mib 18432 --mtp`, chunks of 2048. It does not count the
mapped dense weights (about 3 GiB by the file sizes, estimated), so the total column adds 3.0. The state is
52,096 bytes per position (ten attention layers and the MTP block, float32): 3.18 GiB per 65536.

| Server | Idle | Peak footprint | With dense weights | Plan's estimate (total) |
|---|---:|---:|---:|---:|
| 65536, before (23ffb92) | 20.93 GiB | 26.00 GiB | 29.0 GiB | 29.4 |
| 65536, after | 17.75 GiB | 22.81 GiB | 25.8 GiB | 26.2 |
| 131072, after | 17.75 GiB | 26.15 GiB | 29.2 GiB | 29.6 |
| 196608, no `--mtp`, 17408 MiB | 17.33 GiB | 27.89 GiB | 30.9 GiB | 30.6 |
| 196608, `--mtp` | not run | | 32.5 GiB (extrapolated) | 32.9 |
| 262144, `--mtp` | not run | | 35.9 GiB (extrapolated) | 36.2 |

- The duplicate is confirmed: idle and peak both fall by 3.18 GiB at 65536, the computed size of one copy. Same needle
  prompt (63,586 tokens), same text before and after.
- Metal's own state appears at the first prompt, and all of it: at 131072 a 21,579-token prompt peaks at the same 26.15
  GiB as a 128,421-token one. A larger context costs its memory (3.34 GiB per 65536) whatever the prompt's length.
- System-wide wired memory peaked at 27.3 GiB (65536), 30.6 GiB (131072) and 32.2 GiB (196608 without `--mtp`), about 2.8
  GiB of it before the server. Swap stayed at 0.25 MiB in the first runs and 1.88 MiB from 02:46 on; it did not grow
  during any server run.
- The two runs over 32 GiB were not made: the limit set for this work, and a file at 74 % of this Mac's memory once ended in
  GPU out-of-memory (`redlite/planner.py`). 262144 without `--mtp` is estimated at 33.7 GiB (32.5 with chunks of 512) and
  was not run either.

Command, under a lock that keeps one GPU job at a time: `ctx_run.py SERVER TAG CONTEXT TOKENS --needle needle_check.py`
(`.deps/dev87/context/`), which starts `redlite-qwen4-server MODEL --ple TABLE --port 8177 --context N --cache-mib 18432
--mtp`, asks the prompt of `scripts/dev/needle_check.py` (three codes hidden at 10, 50 and 90 % of the C sources of 23ffb92),
then a second turn of 300 tokens, and kills the server above 31 GiB of footprint or 1 GiB of swap growth. **All three
codes were found in every run**, up to 193,864 prompt tokens.

## Parity past 65536

The ids are the needle prompt of 250,000 nominal tokens, tokenized with `redlite-qwen4 tokenize MODEL --file` (279,455 ids,
sha256 `49e7ead74368f980...`). `--state-from P` reads the first P with the Metal prefill.

**Metal against the CPU reference**, `redlite-qwen4 metal-parity MODEL --ple TABLE --tokens @IDS --state-from P --cache-mib
4096` with `--mtp` (64 single steps) or `--batch 64` (the same 64 as one chunk, across position 65536 for P = 65500):

| P | Mode | Expert sets | Block sets | Argmax | Logits max abs | Layers worst rel |
|---:|---|---|---|---|---:|---:|
| 65500 | steps | equal | equal (1 near-tie) | 64 of 64 | 2.7e-4 | 2.4e-5 |
| 65500 | MTP block | equal | | 64 of 64 | 9.9e-5 | 7.9e-6 |
| 65500 | chunk | equal (1 near-tie) | equal (2 near-ties) | 64 of 64 | 3.6e-5 | 4.8e-5 |
| 131000 | steps | equal | equal | 64 of 64 | 9.6e-5 | 2.4e-5 |
| 131000 | MTP block | equal | | 64 of 64 | 7.6e-5 | 3.1e-6 |
| 131000 | chunk | equal (1 near-tie) | equal (1 near-tie) | 64 of 64 | 4.3e-5 | 3.0e-5 |

**MTP verify** (`--verify --mtp-depth 1` and `2`, 18432 MiB, 300 ids from P): every kept row and every state after a
take-back bit-identical to single Metal steps at 65500 and at 131000, both depths (299 rows; 199 and 149 states).

**Model-free** (`redlite-qwen4-metal-test`, 4 layers, 512 kept blocks of 4): the copied state equals the reference's own at
position 41 within 6.0e-6; from 65500 and from 262100, 80 positions by steps and as one chunk: sets equal with no near-tie,
logits within 1.2e-5. The block choice kernel is also tested at 65536 blocks.

What this shows: from P on, the two implementations compute the same thing on the same state. It cannot show that the
state at P is right, because the reference took it from Metal.

**llama.cpp at the Qwen4 pin** read the same 65,500 ids by itself (Metal backend, float32 K/V, `redlite-ref-llama-qwen4
MODEL logits --prefix-batch 512 --dump-from 65500`), then `redlite-qwen4 parity --state-from 65500 --ref ...`. **The strict
check fails**: 799 expert sets of 2560 and 571 block sets of 640 differ beyond a near-tie. The argmax is the same on 64 of 64
tokens and the output distributions are close. The strict check also fails at 1024 positions, so it does not measure the
length: over a prefix nobody corrects, the first near-tie resolved the other way changes the state, and the rest follows. The control is
llama.cpp against itself with another prefix batch, which selects other matrix kernels with other rounding (512 and 256 are
bit-identical, so they are no control):

| Prefix | Compared | Argmax differ | Logits max abs | KL worst | KL mean | Expert sets | Block sets |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1024 | Red Lite, llama.cpp 512 | 0 | 1.79 | 6.1e-3 | 1.9e-4 | 471 | none sparse |
| 4096 | Red Lite, llama.cpp 512 | 0 | 2.58 | 2.1e-2 | 8.8e-4 | 449 | 547 |
| 4096 | Red Lite, llama.cpp 1 | 0 | 0.71 | 2.6e-3 | 9.5e-5 | 143 | 388 |
| 4096 | llama.cpp 512, llama.cpp 1 | 1 | 2.87 | 2.2e-2 | 1.7e-3 | 723 | 593 |
| 4096 | llama.cpp 1, llama.cpp 4 | 0 | 4.83 | 1.5e-2 | 9.4e-4 | 720 | 581 |
| 16384 | Red Lite, llama.cpp 512 | 0 | 0.90 | 3.1e-3 | 1.0e-4 | 198 | 562 |
| 65500 | Red Lite, llama.cpp 512 | 0 | 5.70 | 3.0e-4 | 8.4e-6 | 799 | 571 |
| 65500 | Red Lite, llama.cpp 4 | 0 | 3.65 | 9.6e-5 | 2.5e-6 | 800 | 568 |
| 65500 | llama.cpp 512, llama.cpp 4 | 0 | 5.66 | 5.0e-4 | 1.7e-5 | 1237 | 601 |

(KL in nats over 64 tokens. The Red Lite rows follow llama.cpp's sets at each compared step and do not count near-ties;
the llama.cpp rows run free and count every difference, so the set counts of the two kinds are not on one scale. The KL
falls with the position because this text gets more predictable, not because precision improves.)

Red Lite differs from llama.cpp by no more than llama.cpp differs from itself. This would show a wrong state with a visible
effect on the output; it cannot show one smaller than that noise. llama.cpp was not run at 131000.

## Speed

100 W charger, `--mtp`, chunks of 2048, tok/s from the server's log. Prompt speed on this Mac moved between runs by more
than the differences here, so single runs are not compared.

The same 21,579-token prompt on a server of 65536 and one of 131072, alternated, first pair discarded:

| Context | Prompt | Second turn, 300 tokens |
|---:|---|---|
| 65536 | 851.5, 955.0, 960.3 | 73.1, 72.1, 72.5 |
| 131072 | 809.0, 948.2, 951.0 | 73.4, 72.6, 73.0 |

The larger context alone costs no measurable speed. Full prompts:

| Context | Prompt tokens | Prompt | Time to read it | Second turn, 300 tokens |
|---:|---:|---|---|---|
| 65536 | 63,586 | 657.7 (one run) | 97 s | 68.5 |
| 131072 | 128,426 | 611.3, 740.8, 741.6 (an earlier run 546.4) | 173 to 210 s (235 s) | 61.3, 62.1, 64.7 (61.8) |
| 196608, no `--mtp` | 193,864 | 511.6 (one run) | 379 s | 54.4 |

The second turn of a conversation reads only its new text (27 tokens in about 0.2 s after 128,456 cached).

What grows is the indexer, which scores every block (`RL_QWEN4_PROFILE=4` and `2`, one run each; a command buffer per stage,
so the sums are not the real speed). Prefill, per chunk of 2048 averaged over the prompt: 285 ms of 1999 ms GPU time at 63,586
tokens, 598 of 2326 ms at 128,421. Decode, per token at the end of those prompts: 2.19 of 22.2 ms, 3.25 of 23.3 ms. No
other stage grows by more than 6 ms per chunk or 0.04 ms per token.

## Clients and long silences

A stub that answers after S seconds, no model (`.deps/dev87/context/silence.py`), pi 1.3.0 and Claude Code, each with an
empty configuration directory:

| Server while it reads the prompt | pi | Claude Code |
|---|---|---|
| silent (the server before this change) | answers at 200 s; at 330 s it has closed the request at 300 s, and closes each of its retries at 300 s too | answers at 330 s; at 660 s it has closed the request at 360 s, and its retries too |
| headers and an SSE comment every 10 s (stub) | answers at 660 s | answers at 330 s, closes at 610 s |
| this server core with `ping_ms` 10000 (echo backend, `ping_real.py`) | answers after 540 s and 947 s | answers after 540 s; gave up before 947 s |

So the ping is needed above 300 s of silence, and Claude Code keeps a limit of about 600 s whatever the server sends. A
streaming request that waits in the queue behind another one gets the headers and the same pings (tested with the echo
backend only, not with pi or Claude Code). A client that disconnected during the prefill did not stop it, and an identical
retry started over; since dev88 the prefill stops at the next chunk and the retry goes on from there
([REDLITE_DEV88_CLIENTS.md](REDLITE_DEV88_CLIENTS.md)).

## After the merge

On the follow-up branch with the decode work merged in (6ffd332, M4 Max 48 GiB, macOS 27.3.1): the three Qwen4 builds without a
warning; `RL_QWEN4_LONG_TEST=262100 redlite-qwen4-metal-test` OK (streams within 8.78e-06, logits 1.21e-05);
`scripts/dev/qwen4_metal_check.sh --long` every line OK (2545 ids also in chunks of 1000 and 2048: 0 argmax, expert set and
block set mismatches, worst logit 1.82e-04; MTP verify at depth 1 and 2 and over the 2545 ids, 0 rows or states not
bit-identical); `qwen4_server_check.py --mtp`, `--state --mtp` and `--mtp --mtp-depth 2` YES; `scripts/dev/local_ci.sh`
PASS; `scripts/regress_m4.sh MODEL --quick` on Qwen3-Next IQ2_XXS pass=58 fail=0.

## Scope boundary

- One machine (Apple M4 Max 48 GiB), one model file (ISTA IQ3_S, borrowed n-gram table), one kind of text (C sources).
- Validated up to 131072 with `--mtp`: parity against the CPU reference on a copied state, needles, memory, speed. At
  196608 without `--mtp`: one needle run and its memory, no parity run. 262144: only the model-free test.
- Not run: 196608 and 262144 with `--mtp`, 262144 without (memory, above); llama.cpp past 65,564 positions; any Mac below 40
  GiB; other Qwen4 builds natively at these lengths; an agent task (`redlite delegate`, pi or Claude Code on the
  real model) with a long history; a checkpoint of a 100K-token state (the size guard was tested with a small limit).
- Three needles found say the prompt is read, not how well the model reasons over 128K tokens.
- Half-precision K/V and a ring for the indexer's raw rows, which would bring 262144 with `--mtp` under the limit, are not
  part of this change.
