# What we learned

What building a single-model runtime for Qwen3-Next-80B-A3B on Apple Silicon taught us: what made it fast,
what did not, and where the limits are. Every number names its machine and comes from a record in
`benchmarks/` (the milestone documents have the commands). The charts are drawn from
`benchmarks/charts.json` by `scripts/dev/make_charts.py` and are redrawn whenever a milestone measures
something new.

Machines: an **Apple M4 Max with 48 GiB** (the development machine) and an **Apple M4 Pro with 24 GiB** (the
target class, used until 2026-12-20, when it stopped being available: its numbers stay as dated measurements, and
nothing newer is measured on 24 GiB). No result is carried over from one to the other.

Every M4 Pro 24 GiB number on this page was measured before 2026-12-20. That machine is no longer available, so these are dated
observations; the project has not run release 0.10.0 or later on a 24 GiB Mac.

## 1. The idea: an 80B model that touches 3 % of itself per token

Qwen3-Next-80B-A3B has 48 layers. Each layer ends in a mixture of 512 experts, of which a token uses 10.
Of the 18 GiB IQ2_XXS file, only about 1 GiB is dense weights that every token needs. The other ~17 GiB are
experts, and one token reads about 3 % of them.

So Red Lite keeps the dense part resident and treats the experts as a cache:

- **24 GiB Macs:** a 4 GiB expert cache. The process uses about 5 GiB in total and leaves the rest of the
  memory to macOS.
- **48 GiB Macs:** every expert resident (17.3 GiB). Then a whole token can be routed on the GPU in one command
  buffer, with no CPU round trip between layers.

## 2. Where a token's time goes

<p align="center"><img src="img/token_time.svg" alt="GPU time per decode token by stage"></p>

With every expert resident, a token takes 12.1 ms on the M4 Max. A third of that is the 10 routed experts.
DeltaNet is the next largest block: its projections, state update and tail, 36 of the 48 layers. Attention is
small at short context, because only 12 layers have it. This profile decided what to optimize next. It is also
why speeding up encoders and barriers alone gained little (see section 13).

## 3. Speed by release, against llama.cpp

<p align="center">
  <img src="img/decode_m4max.svg" alt="Decode speed by release">
  <img src="img/prefill_m4max.svg" alt="Prompt ingestion speed by release">
</p>

The reference is the same llama.cpp commit that Red Lite uses as its correctness oracle, measured on the same
token ids.

- **Decode:** level with llama.cpp in 0.3.0, 12 % ahead in 0.4.1 and 19 % in 0.5.0 (86.2 vs 72.5 tok/s), mostly from GEMV kernels
  written for the exact quant types of this file, and from concurrent encoders with barriers only between
  dependent dispatches.
- **Prompt ingestion:** 4× slower than llama.cpp in 0.3.0. Now on par (899 vs 894 tok/s at 8192 tokens) even
  with only a 4 GiB expert cache. What got there:
  - batched matrix kernels for experts and DeltaNet;
  - tiled attention;
  - a background thread that loads the next layer's experts during compute;
  - 2048-token chunks, so a bounded cache reloads each expert fewer times.

**Against MLX** (dev72, M4 Max, Qwen3-Coder-Next, two prompts, greedy):
- **MLX's 3-bit file** (32.5 GiB) decodes at 94–96 tok/s against Red Lite CF2's 80 in 0.9.1 (109 with prompt lookup on
  a file rewrite), and ingests prompts about 50 % faster (1,427 against 929 tok/s at 1.7K tokens).
- **Measured again the same day, interleaved with cooling** (dev76, after 0.9.3): Red Lite CF2 decodes at 99.3 tok/s
  against 87–90 for MLX's 3-bit file (+12 %), and 125 tok/s on the file rewrite with prompt lookup. MLX still ingests
  the 1.7K-token prompt faster: 1,435 against 1,070 tok/s. Red Lite uses 18.2 GiB, MLX 36.8 GB. The dev74 kernels
  (Q4_K dense projections first, the largest cost of a token) and dev75 (Apple's GEMM for the dense prefill) closed
  most of the gap.
- **MLX's 2-bit file** (23.2 GiB) is faster still, but corrupted the file it was asked to copy; CF2 copied it exactly.
- **Neither MLX file runs on a 24 GiB Mac.** The gap says Red Lite's kernels have room; dev72 started profiling them.

## 4. Speculative decoding that never changes the answer (MTP)

<p align="center"><img src="img/mtp.svg" alt="Decode speed with and without MTP on six prompts"></p>

Qwen3-Next was trained with a **multi-token prediction** (MTP) block: a small extra layer that guesses the
token after next. The GGUF files leave it out, so Red Lite loads it from a separate 2.26 GiB file. Each step,
it decodes the pending token and the guess together, in one pass over the weights.

The guess is accepted only if it is exactly the token that decoding would have produced, with whatever sampler
is in use. So **the output is identical**, not merely similar. The gain depends on how predictable the text is:

| text | gain |
|---|---|
| code and arithmetic | +26–30 % (guess accepted 84 % of the time) |
| creative prose | +8–10 % (accepted 58–62 %) |
| interactive chat on code | 88.7 → 108.6 tok/s |

Three details made the paired pass cheap:

- kernels that decode each weight block once for both tokens: computing two dot products separately cost
  1.74× one, not ~1.06×;
- DeltaNet state snapshots written inside the kernel, so a rejected guess is undone by swapping two pointers;
- the two tokens' experts merged into one dispatch.

MTP is on by default in `redlite chat` and `redlite serve --native` when the head file is present and every
expert is resident. On a 24 GiB Mac that needs a raised GPU limit (section 5): there it gains +15 % median
(46 → 52.7 tok/s, up to 55.7 on code). With the bounded cache it does not apply: checking two tokens loads the
union of their experts.

**MTP and long contexts** (dev55). The 2-row verify reads the attention cache twice, so the gain shrinks as the
context grows.
- **M4 Pro** (half the M4 Max's memory bandwidth): +24 % at a 20-token prompt, +4 % at 5.6K, 0 % at 11.2K,
  −12 % at 16.8K.
- **M4 Max:** still +2 % at 16.8K.
- **What the product does:** below 40 GiB, `redlite chat` and `serve` skip MTP for answers that start past 8,192
  positions (`--mtp-max-context`).

<p align="center"><img src="img/mtp_context.svg" alt="MTP gain against prompt length on the M4 Pro"></p>

**Two requests in one pass** (dev56). The same 2-row pass can carry two different conversations instead of one
conversation's next two positions. `redlite serve --native --parallel 2` does that when two requests decode at the
same time:
- answers identical to serving them in turn;
- total throughput on the M4 Pro +28 % without MTP (43.5 → 55.9 tok/s) and +10 % against MTP (51.0 → 56.0);
- each answer is slower, about 29 tok/s instead of 46.

<p align="center"><img src="img/parallel_server.svg" alt="Two server requests in turn and at the same time, M4 Pro"></p>

## 5. 24 GiB Macs: what the expert cache needs

<p align="center">
  <img src="img/decode_m4pro.svg" alt="Decode speed on the M4 Pro 24 GiB">
  <img src="img/cache_ab_m4pro.svg" alt="Expert cache options on the M4 Pro">
</p>

Measured on the M4 Pro 24 GiB, 4 GiB expert cache, six prompts:

| change | misses per token | decode | effect |
|---|---:|---:|---|
| prefetch off vs on | 45.5 vs 29.5 | 29.2 vs 32.7 tok/s | **prefetch is worth 12 %** |
| uniform slots vs slot size classes (dev37) | 39.3 vs 29.5 | +1.6 % | layers with smaller experts fit more of them |
| cache-aware routing, λ = 0.5 (default with a bounded cache since dev51c) | 22.9 | +5 % | output changes; perplexity (17.586 → 17.583) and agreement with Qwen's API (8.1 vs 7.8 % median) did not |
| uncached reads (`F_NOCACHE`) | 29.5 | no change | — |

- **Prefetch:** applying the next layer's router to the current layer's input predicts most of the experts
  that layer will choose. The CPU loads them while the GPU is still computing.
- **Slot size classes:** with per-layer slot sizes the cache misses 25 % less often.
- **Cache-aware routing:** prefers experts that are already loaded when the router's scores are close. It
  changes the output but no quality measure moved, so `redlite chat` uses it with a bounded cache
  (`--exact-routing` turns it off).

**Smarter replacement than LRU does not pay.** On recorded routing traces, decayed-frequency and segmented LRU
save at most 5 % of misses. Even a clairvoyant policy, which knows the future, would only halve them (34.7 vs
64.1 misses per token in simulation).

**A bigger cache does not help either** (dev51). From 4 to 14 GiB, misses fell from 29.5 to 12.6 per token, but
decode stayed at 31–32 tok/s. With a bounded cache the engine waits for the GPU once per layer, 48 times per
token, and that round trip is the bound, not the loading.

**What does help: every expert resident.** macOS lets the GPU use 17.76 GiB on a 24 GiB Mac, just under the
18.4 GiB of IQ2_XXS's experts plus dense weights. With the limit raised (`sudo sysctl iogpu.wired_limit_mb`,
until reboot), the whole token runs on the GPU in one command buffer:

| M4 Pro 24 GiB, IQ2_XXS | decode | memory in use |
|---|---:|---:|
| 4 GiB expert cache | 32.5 tok/s | ~5 GiB |
| llama.cpp launcher (whole model resident) | 36–38 tok/s | ~18 GiB |
| every expert resident | **46.0 tok/s** | ~18 GiB |
| every expert resident + MTP | **52.7 tok/s** | ~20 GiB |

The trade-off is memory: about 1.3 GB of other apps went to swap and stayed there. `redlite doctor` prints the
limit to set; `redlite chat` picks full residency (and MTP) on its own once the limit allows it.

**Long contexts within the raised limit** (dev55). The GPU memory full residency needs was measured as a function
of the context, the prefill chunk and MTP:

    slots + dense + 580 MiB + 48 KiB per position + 572 MiB for 2048-token chunks + 1,787 MiB for MTP

`redlite chat` and `serve` use it to choose what fits. At a 21,741 MiB limit:

| context | prefill chunks | MTP |
|---|---|---|
| 4K | 2048 | yes |
| 16K | 512 | yes |
| 32K | 2048 | no |

A 16.8K-token prompt in a 32K context now reads at 358 tok/s and decodes at 36.4 tok/s; before, it ran out of GPU
memory with MTP on.

**Setting the limit for good** (dev55b). `sysctl` only lasts until a restart. A small LaunchDaemon sets the limit at
every boot (recipe in `docs/REDLITE_DEV51_24GB_DECODE.md`), and `redlite doctor` recognizes it. Verified on the M4
Pro: the limit is applied, and Metal then reports 21.23 GiB.

Since the dev18 build of September (27.8 tok/s decode; prompts ingested one token at a time at 16 tok/s), the
24 GiB numbers rose to 53.3 tok/s decode on the same IQ2_XXS file (59.1 with Qwen3-Coder-Next CF2, which read a
1,405-token prompt at 447 tok/s), every expert resident (release 0.9.3, M4 Pro, 8 October 2026).

**The better file from the SSD** (dev61).
- **What runs:** a 24 GiB Mac at the default GPU limit can stream the 29.6 GiB IQ3_XXS file (perplexity 14.29)
  through the 4 GiB cache.
- **Speed:** it decodes at 29.3 tok/s against 34.0 for F2, though it reads 2.6× more per token. The per-layer
  round trip bounds that path, not the SSD.
- **Bigger caches:** 8 and 12 GiB cut the reads but not the time.
- **Agents:** the coding-agent tasks pass from the SSD as well (F2 and Qwen3-Coder-Next 15/15), 20–50 % slower
  than resident.

<p align="center"><img src="img/choices_24gb.svg" alt="Decode on a 24 GiB Mac: F2 resident, F2 from the SSD, IQ3_XXS from the SSD"></p>

## 6. Long context, up to the model's 262K

Each position costs 48 KiB of attention cache. Only 12 of the 48 layers keep one; the DeltaNet layers have a
fixed 72 MiB state instead. So 64K positions need about 3 GiB, 128K about 6 GiB, and the model's full 262K about
12 GiB.

**The model reads all of it** (dev65). A prompt of this repository's own code, with three passphrases hidden in
comments at 10 %, 50 % and 90 % of it: Qwen3-Coder-Next (Red Lite CF2) found all three at 62K, 127K and 256K tokens on
the M4 Max, and at 62K and 127K on the 24 GiB M4 Pro with experts streamed from the SSD.

<p align="center"><img src="img/long_context.svg" alt="Decode speed at 62K, 127K and 256K tokens on the M4 Max, before and after dev66"></p>

- **Decode** reads the whole attention cache for every token, so it slows down with length: 48 tok/s at 62K, 33 at
  127K, 22 at 256K on the M4 Max. dev66 made it 16–35 % faster: the value pass of the decode attention kernel waited
  on one load at a time; with four in flight, the cache is read at about 415 GB/s instead of 290. dev67 added 4–13 %
  at 64K–256K (`decode-bench`: 56, 42 and 27 tok/s at 64K, 128K and 256K) by reading key rows in whole cache lines
  and parallelizing the merge of the partial results; the attention now reads about 480 GB/s.
- **The first ingestion** is the long wait: 2 minutes at 62K, 7 at 127K, 24 at 256K. An agent pays it once, since
  later turns reuse the state. A prefill attention kernel with 16-token tiles made it 20–29 % faster at 32–64K
  (dev65), bit-identical to the old one.
- **24 GiB Mac:** 168 / 15 tok/s at 62K and 96 / 10.5 at 127K (ingestion / decode, 0.8.0), 4 GiB expert cache.
  The dev66 kernel cut attention there by about a third too (`kernel-bench`); decode with experts from the SSD
  measured 17.4 → 20.5 tok/s at 64K and 12.6 → 16.1 at 128K (`decode-bench`, warm runs).
- **Agreement with llama.cpp:**
  - the top token agrees at every position checked up to 128K (50 / 50 at 32K, 64K and 128K, 100 / 100 at 16K);
  - per-layer dumps (dev72) show where the rest comes from: summing tens of thousands of positions in another order
    gives about 1e-5 at the first attention layer, and the MoE router occasionally turns that into a jump when two
    experts are near a tie;
  - the distributions drift apart slowly with length: KL 1.5e-4 at 32K, 1.2e-3 at 64K, 0.025 at 128K. The two
    programs sum attention over hundreds of thousands of positions in a different order.
- **Float16 KV cache** (dev53) halved the context memory without changing the speed. It moved a few expert choices
  between the CPU reference and Metal, which the parity rules do not allow, so it was not kept.
- **Half KV cache, opt-in** (dev74, `RL_KV_F16=1`): since dev66/67 the decode attention is bound by memory, so half
  K/V now pays: +9 % decode at 32K and +13 % at 64K (M4 Max, CF2), and MTP plus a 32K context fits a 24 GiB Mac with
  every expert resident. The CPU oracle rounds K/V the same way, and the reference file passed all 59 regression
  checks. On CF2 the 1200-token comparison with llama.cpp went past its bounds (KL 5.8e-2, one argmax), so float
  stays the default.
- **How much the half cache changes the answers** (dev81, M4 Pro, CF2). The test logged the logits of 500 positions
  of new prose after 32,100 tokens.
  - Half against float: mean KL 0.004, the same top token in 487 of 500 positions, perplexity +0.26 %.
  - For scale, CF2 against Bartowski's IQ2_XXS of the same model, both float: mean KL 0.205, 407 of 500.
  - The maximum single-position KL was 0.12, of the same order as the 5.8e-2 above.

  `--kv f16` stays opt-in, but it is safe to use, and it is what puts every expert in a 24 GiB Mac at 64K (section 9).
- **Eight value loads in flight** (dev81): the decode attention with the half cache read only ~150 GB/s on the M4
  Pro against ~230 for the float one, because half values are 2 bytes. Keeping eight values in flight per thread
  instead of four gave the same sums in the same order, so the logits are bit-identical.
  - Half cache: attention −14 % at 32K, and decode +4 % at 32K and +3.5 % at 48K on the M4 Pro (−13 % attention on
    the M4 Max).
  - Float cache: up to −6 %.

This section is about Qwen3-Next. What a long context costs in memory on the native Qwen4 server is in section 12.

## 7. How we know it is correct

- **Model-free tests.** Every native stage has a CPU reference in double precision, and Metal is compared with
  it.
- **Real-model checks against llama.cpp.** The pinned llama.cpp is used only as an oracle, never linked into a
  runtime binary. Each native change is checked against it on the real model: tokenizer, logits, 24 greedy tokens
  and a 1200-token long context. `scripts/regress_m4.sh` runs 60 such checks.
- **Router mismatches are hard failures.** If the selected experts differ between the CPU and Metal, the change
  is reverted. Small floating-point drift is compared across the whole stack, not stage by stage.
- **Against the model maker's own API (dev48).** 235 prompts, compared word for word with Alibaba Cloud's Qwen3-Next.
  IQ3_XXS is about twice as close as IQ2_XXS: 10 vs 2 identical answers; the median share of words matching from
  the start is 15.6 % vs 7.8 %. Greedy answers diverge early once one word differs, so the comparison between
  files says more than the absolute numbers. If you have the memory, IQ3_XXS is the more faithful file.

  <p align="center"><img src="img/api_agreement.svg" alt="Agreement with the Qwen API"></p>

- **The 24 GiB Mac.** The llama.cpp oracle (`redlite-ref-llama`) runs out of GPU memory there with the whole model
  resident. Instead, the M4 Pro's own outputs were compared with the M4 Max's (which match llama.cpp), and they are
  bit-identical: logits, the long-context dump, greedy tokens and tokenizer.

## 8. A better file at the same size

Bartowski's IQ2_XXS keeps 11 of the 48 expert layers at the higher precision (IQ2_XS), half of them the first six.
Bartowski's importance matrix shows that the experts' input energy grows steadily with depth, 400× from layer 0 to
47. Moving the 11 precise layers to 37–47, with every other tensor unchanged:

| | Bartowski's scheme (rebuilt) | Red Lite E3 |
|---|---:|---:|
| size | 19.30 GB | 19.30 GB |
| perplexity | 16.370 | **16.216** (paired t = −3.9) |
| answers identical to Qwen's API | 2 / 235 | **4 / 235** |

E3 is on Hugging Face ([alfodaniello/Qwen3-Next-80B-A3B-Instruct-RedLite-GGUF](https://huggingface.co/alfodaniello/Qwen3-Next-80B-A3B-Instruct-RedLite-GGUF)),
and `redlite download 24gb` fetches it.

**The dense weights matter more** (dev58). In E3 the projections that every token reads (DeltaNet and attention
inputs, part of the shared expert) are still 2-bit: about 290 MiB of a 19.3 GB file. Raising them to IQ3_XXS (F1) or
Q4_K (F2), and paying with one or three expert layers back at IQ1_M, keeps the size:
- **perplexity −5 % against E3:** 15.42 (F1) and 15.38 (F2) against 16.22, better on 103–105 of 111 chunks;
- **API agreement:** F2 reaches 5 identical answers and 15.2 % mean matching words (E3: 4, 13.6 %);
- **speed:** plain decode 1–3 % slower; with MTP on the M4 Pro as fast as E3 or faster.

<p align="center"><img src="img/quant_ppl.svg" alt="Perplexity of R, E3, F1 and F2"></p>

## 9. A coding agent on a 24 GiB Mac

The server speaks OpenAI tool calling (dev59), so a coding agent such as pi runs against it with a configuration
file. Five scripted tasks were run three times each, every expert resident, 32K context:
- write code and its tests;
- fix a bug without touching the tests;
- rename across files;
- answer from a file;
- add a command-line flag.

| model, Mac | tasks passed | time per task (median) |
|---|---:|---|
| Qwen3-Coder-Next IQ2_XXS, M4 Max | 15 / 15 | 3–11 s |
| Red Lite F2, M4 Max | 14 / 15 | 3–13 s |
| Red Lite F2, M4 Pro 24 GiB | 15 / 15 | 6–29 s |
| Qwen3-Coder-Next IQ2_XXS, M4 Pro 24 GiB | 14 / 15 | 6–21 s |

The first measurement found three problems, all fixed:
- **State lost between turns.** An agent repeats the whole conversation on every turn; the engine keeps its state
  only when the new prompt extends the old one byte for byte. With F2, re-serialized call arguments and one extra
  newline broke that, and most turns re-read the whole prompt. Now 57–83 % of each task's prompt is reused.
- **Wrong closing brackets.** The 2-bit model wrote the right edit with the wrong closing brackets. They are now
  repaired, and F2 went from 11 to 14 of 15.

<p align="center"><img src="img/coding_agent.svg" alt="Coding-agent tasks passed per model and Mac"></p>

**Harder tasks** (dev62). The full-precision model behind Qwen's API also passes those five tasks, so four harder
ones were run on a copy of this repository:
- extend the CLI with a test;
- explain part of the C server;
- fix a planted bug;
- a four-prompt session.

They separate the models:
- full precision 83 %;
- Qwen3-Coder-Next at 2 bits 70 %;
- F2 50 %.

For agents, use the coding model. On the same Mac two agents at once gain only 2–5 % (`--parallel 2`), because an
agent turn is mostly prompt ingestion. Cache-aware routing costs at most 0.2 % in perplexity.

<p align="center"><img src="img/agent_repo_tasks.svg" alt="Harder agent tasks passed: Qwen API, Qwen3-Coder-Next, F2"></p>

**A better Qwen3-Coder-Next file** (dev63). F2's recipe applied to the coding model gives **CF2**, the same size as
Bartowski's IQ2_XXS (19.32 GB):
- **perplexity on code −3.3 %** (t = −4.0), and no better than Bartowski's on prose;
- **the harder tasks:** 12 of 12 on both Macs, against 7 (M4 Pro) and 10 (M4 Max) for Bartowski's file, with no
  task over 270 s and never more than 16 requests;
- `redlite download coder` fetches it.

<p align="center"><img src="img/coder_agents.svg" alt="Qwen3-Coder-Next files on the harder agent tasks, both Macs"></p>

**Loops and temperature** (dev63). The 2-bit models sometimes repeat the same tool call until the time limit.
On the M4 Pro, twelve tasks per setting with Bartowski's Coder file:
- four loops in 36 sessions at temperature 0.7 and above, the longest 349 requests at 1.0 (the value Qwen's card
  suggests);
- **none at 0.3**, where no task needed more than 19 requests;
- `presence_penalty` (now supported by the server) shortened a loop but did not remove it.

The pass rates (7–9 of 12) are within noise, so this is a direction, not a proof. `redlite setup-pi` now sets
temperature 0.3 for the agent.

<p align="center"><img src="img/agent_loops.svg" alt="Tasks passed and loops at four sampling settings"></p>

**The context window matters more than the file** (dev65). Six harder tasks, three runs each. On the same M4 Max,
CF2 passed 16 of 18 with a 64K window and 10 of 18 with 32K: these sessions reach 10–30K tokens per request, so a
32K window fills mid-task and the agent loses its earlier turns. With 64K, CF2 matches Bartowski's 3-bit Coder
(16 / 18) at 12 GB less. `redlite setup-pi` now writes a 64K window. On a 24 GiB Mac 64K streamed the experts from the
SSD; the pass rate stayed at 12 / 18, with more tasks at the time limit (dev80 below changes that).

<p align="center"><img src="img/agent_context.svg" alt="Hard agent tasks passed by context window, file and Mac"></p>

**Faster agents with prompt lookup** (dev70). Qwen3-Coder-Next has no MTP block, but a coding agent copies much of
what it writes from the conversation: files it rewrites, names, paths. `redlite serve` now drafts the next token
from the context (the token that followed the latest earlier occurrence of the last three) and checks it exactly in
the same 2-row pass as MTP. **The answer does not change.** In the hard suite on the M4 Max, 73–79 % of the drafts were
accepted and decode was 15–25 % faster at every context length, in two separate sets of runs (the time for the
whole suite varied more with what the agent did: 37 and 50 minutes with lookup, 52 without). Rewriting a file:
80 → 109 tok/s on the M4 Max, 45 → 60 on the M4 Pro. On the 24 GiB M4 Pro with every expert resident (raised GPU
limit, 32K window) the agent decoded 28–29 % faster. `redlite chat` does it too. Since dev72 it also works with a
bounded expert cache: on the M4 Pro with the default 4 GiB cache and a 64K window, agent decode was 7–10 % faster than
the cache-aware routing that had been the default there, with exact answers.

<p align="center"><img src="img/agent_lookup.svg" alt="Decode speed in agent sessions with and without prompt lookup, by context"></p>

**A trap on the way.** The first run of this study passed at most 2 of 4 tasks on the M4 Pro. Two of the repository's
own tests read the machine's GPU limit, raised on that Mac, so they failed before the agent did anything, and the
tasks that run them could not pass. Running the checks on an untouched copy on the same machine found it.

**Where an agent session's time goes** (dev77, M4 Max, the hard suite, 64K window): prefill took longer than decode
(773 against 648 s over two runs). Most of it was a few requests that recomputed a whole 20–40K-token conversation,
because pi sent the model's last answer back re-rendered and the server reused its state only for an exact
extension. The server now marks the state after every prompt and returns to that mark. Full recomputes over 4K
tokens fell from 5 to 2 in two runs each; the ones left are pi's context compactions, which start a new
conversation.

**A 24 GiB Mac with every expert resident at 64K** (dev80). With the float KV cache, a 64K window and every expert do
not fit a 24 GiB Mac even at the raised GPU limit: 22,077 MiB needed against 21,741. With the half KV cache they do.
The setup is `redlite gpu-limit --boot` once, then `redlite serve --native … --context 65536`. Since dev83 the server
picks the half cache by itself exactly in this case (before, it only suggested `--kv f16`); `--kv f32` keeps the float
one. Results:
- **Decode:** in the same hard suite on the M4 Pro, agent decode roughly doubled: 35–51 tok/s against 17–25 with the
  4 GiB cache.
- **Prefill:** 218–307 tok/s against 139–233.
- **Tasks:** 5 of 6 per run, against 5–6 of 6.
- **Quality of the half cache** (dev81): at 32K, its logits differ from the float cache's 50 times less than the
  two 2-bit Coder files differ from each other (section 6).

<p align="center"><img src="img/agent_24gb.svg" alt="Coding-agent decode on the M4 Pro: 4 GiB cache against every expert resident"></p>

## 10. 48 GiB Macs: a better file in the remaining room

Bartowski's IQ3_XXS (29.55 GiB) leaves room on a 48 GiB Mac, so dev64 tried spending it, from the same Q8_0 source:
- **G1, the dense weights at Q8_0:** −0.4 % perplexity. At 3 bits the dense part is not the bottleneck.
- **G2, IQ3_S experts** on more layers (31.24 GiB): −0.65 % on text and −1.4 % on code, both clearly beyond noise,
  and the same decode speed as IQ3_XXS with MTP (90.7 against 89.3 tok/s on the M4 Max). It passes the parity
  checks.
- **G3, both:** the best perplexity, but with MTP it is above the planner's 70 %-of-RAM rule, so it would run without
  MTP, 20 % slower.

<p align="center"><img src="img/quant_48gb.svg" alt="Perplexity reduction of G1, G2 and G3 against IQ3_XXS"></p>

**Long prompts show the limit.** With 25K-token prompts G2's prompt ingestion ranged from 401 to 676 tok/s, each slow
request with the Mac swapping, while IQ3_XXS stayed at 596–638. Decode was unaffected. So G2 is an option
(`redlite download 48gb-g2`), and `48gb` stays IQ3_XXS. The 70 % rule now also counts the context's KV cache, and
`chat` / `serve` turn MTP off when it does not fit at the chosen context.

**For programming, the same recipe on Qwen3-Coder-Next** (dev85). The agent suite could no longer tell the Coder
files apart (CF2 and Bartowski's IQ3_XXS both passed 16 of 18), so dev85 measured them on Aider's polyglot benchmark.
- **The benchmark:** 127 Exercism exercises in Python, JavaScript, Rust and C++, greedy. The model writes the
  solution files whole, and gets a second try with the end of the failing test output.
- **The results:** **CG2** (G2's recipe, 31.24 GiB) passed 59.8 %, against 49.6 % for Bartowski's IQ3_XXS and 25.2 %
  for CF2.
  - Its code perplexity is 1.870, against 1.917 and 2.537.
  - It hit the 6,144-token answer limit 6 times, as IQ3_XXS did; CF2 hit it 21 times.
  - With pi on the hard agent suite at 64K, CG2 passed all six tasks in both of two runs and CF2 5 and 4 of 6, two of its failures loops to
    the time limit. CG2 decoded at 79–98 tok/s depending on the context.
- **The gap is wider than perplexity suggests.** The agent tasks were mostly short edits, while each exercise asks
  for a whole working solution in one answer.
- **Using it:** `redlite serve --native --coder` takes CG2 on a 48 GiB Mac (`redlite download coder-48gb`) and CF2
  below.

<p align="center"><img src="img/polyglot_coder.svg" alt="Aider polyglot pass rate of the Qwen3-Coder-Next files on the M4 Max"></p>

## 11. Qwen4 as a local sub-agent

dev86 serves Qwen4-35B-A3B as a worker for other tools: a stronger model or a script plans and reviews, and the
local model writes the code (`redlite delegate`, [REDLITE_DEV86_SUBAGENT.md](REDLITE_DEV86_SUBAGENT.md)). The
question is which file, which reasoning effort and which speculation setting give the best mix of quality, speed
and energy. One weekend on the M4 Max 48 GiB compared:
- **six builds:** unsloth's UD-Q4_K_XL and UD-IQ3_XXS, ISTA-DASLab's IQ3_S and IQ3_XXS, and two builds of Swift, a
  fine-tune of Qwen4 trained to think less;
- **four reasoning efforts** (off, low, high, xhigh) on UD-Q4_K_XL;
- **eight speculation settings** of the MTP head on UD-Q4_K_XL.

The comparisons of builds, reasoning efforts and speculation settings here are llama.cpp 3a4d304 on Metal behind
`redlite serve --qwen4` (numbers of Red Lite's own Metal runtime are marked as such where they appear), and nothing
was run on a 24 GiB Mac (none is available since 2026-12-20). Each setting ran once, the xhard suite twice per file, plus seven runs at `low` on four of the files. Decode is the median of three 400-token greedy runs; energy is
the GPU counter alone, because the CPU counters do not move without root on macOS 27.

<p align="center"><img src="img/qwen4_files_decode.svg" alt="Decode speed on code and prose of the Qwen4 builds on the M4 Max"></p>
<p align="center"><img src="img/qwen4_files_kld.svg" alt="KL divergence of the Qwen4 builds from UD-Q6_K_XL"></p>

**A 16.6 GB file decodes as fast as the 24.7 GB one.** ISTA-DASLab's IQ3_S (16.61 GB part 1) decoded 110.7 tok/s
on code and 91.3 on prose with 24.6 GiB resident. UD-Q4_K_XL (24.72 GB) gave 97.8 / 81.4 in one run and
105.9 / 88.0 in another the same evening, with 28.5 to 29.5 GiB resident. The price is distance from the 6-bit
file: a mean KL divergence of 0.074 against 0.030, and the same top token 90.7 % of the time against 93.9 %.
- The gap between the two UD-Q4_K_XL runs is larger than most gaps between builds, so the speed ranking is loose.
- The Swift builds' KL divergence measures fine-tuning and quantization together. It says how far they are from the
  base model, not how much the quantization lost.
- The long-task suite (xhard, below) did not separate the files either.

<p align="center"><img src="img/qwen4_speculation.svg" alt="Qwen4 decode speed and GPU energy per token by MTP draft depth"></p>

**The MTP head pays at depth 2, and deeper drafts lose on prose.** Against no speculation, depth 2 decoded 41 % faster
on code (105.9 against 75.1 tok/s) and 17 % faster on prose (88.0 against 74.9). The GPU energy per token fell on
code (0.362 against 0.415 J) and barely moved on prose (0.437 against 0.430 J).
- Depths 3 and 4 add 3 to 4 % on code and lose 3 to 10 % on prose, which also costs more energy per token.
- A probability floor of 0.6 on the drafts, against the same depth without it, gives up 2 to 6 % of speed for 10
  to 19 % less GPU energy per token.
- llama.cpp's n-gram lookup on top of the MTP head gave nothing. The launcher keeps depth 2.
- One sweep, one run per setting, on UD-Q4_K_XL only.
- Red Lite's own Metal runtime does not get the same gain from depth 2 (ISTA IQ3_S, medians of three runs, depth 1
  against depth 2): code 84.35 against 86.70 tok/s, prose 76.44 against 74.71, a 22K-token prompt 77.38 against 79.03.
  Its third row costs almost a third of a pass, so depth 2 was opt-in there in release 0.10 (`--mtp-depth 2`;
  `benchmarks/m4max-dev86-qwen4-mtp-depth2.json`).
  Measured again after the dev87 decode work (release 0.11.0), on eight kinds of request through the native server with
  the same answers at both depths: +2.6 % as the geometric mean, from -2.6 % on Italian prose to +7.5 % rewriting a
  file (`benchmarks/m4max-dev87-qwen4-decode.json`). A gate on the first draft (`--mtp-pmin1 0.7`: a draft
  the block gives less than 0.7 is not verified, and its pass drafts no second token) removes the losses: two drafts
  with it are at or above one draft on each of the eight requests in two series (geometric mean +5.2 % and +4.8 %,
  Italian +2.5 % and +2.3 %, English prose level), and `redlite serve --qwen4 --native` now starts the server that
  way (from 0.11.0; `benchmarks/m4max-dev87-qwen4-gate.json`, [the gate](REDLITE_DEV87_GATE.md)).

**The agent suite written for the 2-bit model no longer separates anything.** At every reasoning effort UD-Q4_K_XL
passed the six hard tasks (`low` in 167 s, `xhigh` in 522 s), and at `low` three of the four other builds that ran
them did too (Swift Q4_K_XL passed five). The few failures in these runs were one task (`two_bugs`) wandering to the
time limit, three times, and one hung tool call. These runs do not rank efforts or files on quality; the xhard suite
(ten self-contained tasks graded by hidden tests) was written for that. Records: `benchmarks/m4max-dev86-qwen4-files.json`, `-effort.json` and
`-speculation.json`.

<p align="center"><img src="img/qwen4_xhard.svg" alt="Hidden tests passed by five Qwen4 builds on the xhard suite, two runs, on the M4 Max"></p>

**Two runs of the long suite do not rank five files either.** The xhard suite (ten tasks, 360 hidden tests) ran
twice on UD-Q4_K_XL, ISTA-DASLab's IQ3_S and IQ3_XXS and Swift's IQ3_S and Q4_K_XL, through `redlite delegate` at
thinking `high` with a 131072 context, on the M4 Max on 2026-12-19. Every file passed 7 to 9 tasks per run, and in
the second run 332 to 358 hidden tests.
- The two runs had different loop guards. The first rule stopped three tasks (two `config_parser` runs at 0 of 75,
  one proven false positive at 6 of 32) and was replaced; the second stopped none. With one run per file per round,
  a gap of one or two tasks is noise.
- What repeated: three tasks passed in full in all ten runs, and the two Swift builds missed one or two of the
  interpreter task's 79 tests in both runs.
- The 15.5 and 16.6 GB builds passed as many tasks as the 24.7 GB ones, within that noise. The default file stays.
- Wall time and GPU energy are not compared: the Mac was on a 48 W charger with a draining battery for most of the
  runs, and the decode rate of the tasks fell into two levels (about 60 to 79 and 91 to 103 tok/s) that follow the
  power situation rather than the file (the cause was not measured). Tables: [REDLITE_DEV86_SUBAGENT.md](REDLITE_DEV86_SUBAGENT.md), section 8; record
  `benchmarks/m4max-dev86-qwen4-xhard.json`.

<p align="center"><img src="img/qwen4_engines_decode.svg" alt="Decode speed of Red Lite's native Qwen4 runtime and llama.cpp with no, one and two MTP drafts on the M4 Max"></p>

**Red Lite's own runtime solves the long suite as well as llama.cpp and is slower once two drafts are used.** On
2026-12-23 (M4 Max, macOS 27.3.1, ISTA IQ3_S, the dev87 code of that day, a day before release 0.11.0) the xhard suite ran twice through the native server at
a 131072 context and twice through llama.cpp, one after the other.
- **Tasks:** 8 and 8 of 10 native (356 and 360 of 360 hidden tests), 7 and 8 of 10 llama.cpp (352 and 357). With
  sampling and two runs per engine that is the same result.
- **Speed in those runs:** 77.8 and 79.7 tok/s of decode native (one draft per pass), 95.8 and 99.6 llama.cpp (two).
- **Where the difference is:** with no draft and with one the engines are level (code: 74.6 against 76.2, 93 against
  95 tok/s). A three-token pass costs the native runtime about 28.5 ms and llama.cpp 24.5, so with two drafts code
  runs at 98 against 111 tok/s and a file rewrite at 104 against 120.
- **Two drafts are not always better:** on Italian prose llama.cpp falls from 78.6 tok/s with one draft to 72.8 with
  two, below its 76.7 without any. Its text also changes with the draft count; the native server's ids do not.
- **Energy:** 0.41 to 0.44 J of GPU energy per token on both engines, and about 100 W for the whole Mac under either
  (1.21 J per token native, 1.14 llama.cpp, from the battery's own accumulator).
- **With two drafts behind a first-draft gate** (what `redlite serve --qwen4 --native` starts since that evening)
  two more native runs solved 8 and 10 of 10 at 82.3 and 83.3 tok/s of decode, 0.42 and 0.41 J per token
  ([REDLITE_DEV87_GATE.md](REDLITE_DEV87_GATE.md)), and a third the next morning 6 of 10 at 86.5 tok/s (one answer cut
  at the client's output limit, one task out of time with all its tests passing;
  [REDLITE_DEV87_INDEXER.md](REDLITE_DEV87_INDEXER.md)): one sampled run is worth about two tasks either way.
  llama.cpp is still faster in agent work.
- **A text the machine has not read was slower than the published prompt speeds.** Every token needs sixteen rows
  of a 10.7 GiB table on disk, and opening the model pushed that table out of the page cache. With that fixed, a
  server just started reads a new 25,000-token text at about 990 tok/s where it read 820, and decodes it 5.6 % faster.
  In the hour-long agent suite the system took a third of the table back and no gain was measured
  ([REDLITE_DEV87_TABLE.md](REDLITE_DEV87_TABLE.md)).
- **Answers after a very long prompt got a little faster.** Past 2,048 positions every attention layer scores all the
  blocks of the context for each new token. With that scoring on a matrix kernel an answer after a 109,000-token
  prompt is written at 80.8 tok/s where it was 77.7 (+3.9 %, two drafts), after 71,000 tokens at 81.9 against 80.0;
  after 29,000 tokens, the size of an agent turn, nothing changes
  ([REDLITE_DEV87_INDEXER.md](REDLITE_DEV87_INDEXER.md); record `benchmarks/m4max-dev87-qwen4-idx-m1.json`).
- llama.cpp stays the default of `redlite serve --qwen4`. The earlier xhard record is no baseline for this: it ran
  on a 48 W charger, where llama.cpp decoded at 72 to 76 tok/s on the same file
  ([REDLITE_DEV87_ENGINES.md](REDLITE_DEV87_ENGINES.md); record `benchmarks/m4max-dev87-qwen4-engines.json`).

<p align="center"><img src="img/qwen4_xhard_settings.svg" alt="Tokens written and GPU energy of four xhard runs on Swift IQ3_S at different efforts and with self review"></p>

**More thinking and a self review cost more and passed no more tasks.** Four more xhard runs on Swift's IQ3_S, on
the M4 Max on the 100 W charger the same afternoon, passed 7 to 9 tasks each. Against `high` (9 tasks, 179K tokens, 65 kJ of GPU,
36 min), `xhigh` wrote 1.7 times the tokens in 2.2 times the time and lost one task to the 1200 s limit with all its
tests passing; one round of self review wrote 1.4 times the tokens in 2.4 times the time and passed 8; `low` passed
9 with 24 % fewer tokens and 17 % less GPU energy. One run each, so this ranks nothing, but it gives no reason to
make `xhigh` or `--review` the default ([REDLITE_DEV86_SUBAGENT.md](REDLITE_DEV86_SUBAGENT.md), section 9; record
`benchmarks/m4max-dev86-qwen4-xhard-settings.json`). `redlite serve --qwen4 --idle-unload SECONDS` now unloads the
model when idle. Measured with the same llama-server option on the M4 Max, the server's resident set went from 21.0
and 23.8 GiB to 0.4 GiB and the next request took 1.5 and 1.9 s with the files still cached; the GPU drew nothing loaded or asleep, so this frees memory, not GPU energy.
The native server has the option too since dev88 (section 12).

**`low` passed as many tasks as `high` on four builds.** Six more xhard runs at `low` the following night, on
UD-Q4_K_XL, ISTA-DASLab's IQ3_S and Swift's IQ3_S and Q4_K_XL (two runs per build, one on Swift Q4_K_XL, counting
the afternoon's `low` run), passed 59 of 70 tasks (84.3 %) against 67 of 80 (83.8 %) for the eight `high` runs of
the same builds, and wrote 0.83 times the tokens.
- Two runs of one setting on one build differed more than the two settings did: UD-Q4_K_XL at `low` passed 6, then
  10. This ranks nothing.
- Every task `low` failed lost only 1 to 3 hidden tests; none was stopped or reached the time limit.
- Wall time and GPU energy are not compared across the two sets: the `high` runs ran mostly at the lower power
  level, the `low` runs at the upper one, and the charger's reading fell from 100 W to 70 W during the night. At the
  same power level, on Swift IQ3_S, `low` used 0.74 times the tokens and 0.80 times the GPU energy in the same wall
  time.
- `redlite delegate` keeps `high` as its default (every earlier measurement used it); `low` is the documented choice
  when energy or time matters ([REDLITE_DEV86_SUBAGENT.md](REDLITE_DEV86_SUBAGENT.md), section 10; record
  `benchmarks/m4max-dev86-qwen4-xhard-settings.json`).

## 12. The local server in daily use

dev88 worked on what happens around the model: agent clients, memory, a server that stays on. This section says what
you can rely on after it and what is still open. It describes `main` after release 0.11.0; no release has it yet
(2026-12-26). Everything run on a model ran on the M4 Max 48 GiB with macOS 27.3.1, on 2026-12-24 to 26, and for
Qwen4 with ISTA-DASLab's IQ3_S and the n-gram table of UD-Q4_K_XL. Nothing was measured on 24 GiB.

**No new speed is given here.** From about midday on 2026-12-25 macOS held this Mac's GPU in its lowest performance
states: plain decode read 20 to 45 tok/s instead of about 74. It was the thermal manager, with both fans at 0 rpm
([what did not work](WHAT_DID_NOT_WORK.md), "Speed measured on a GPU that macOS's thermal manager held back");
`scripts/dev/gpu_clamp.sh` now tells such a GPU in ten seconds. Memory figures and same-text checks do not depend on
that. Times do, so the few below only describe what happens and say how they were taken.

**Two agent clients finished small tasks on the native Qwen4 server.** One run each, so this shows that the routes
work and nothing about quality:
- **pi 1.3.0**, through `redlite delegate`, fixed a one-line bug so that a unit test passes.
- **Claude Code 2.1.330**, on `POST /v1/messages`, did the same task. At a 32,768-token context, with a variable that
  makes it compact only when the server refuses a prompt, it also read five notes that together exceed the context: five
  prompts were refused as too long, it compacted each time, and all five answers were right. Without that variable it
  was not tried.
- **The official OpenAI and Anthropic Python SDKs** (3.76.1 and 2.25.0) pass 15 tests against the server's shared
  code with a fake model behind it. They were not run against a real model.

What was found and fixed, on both native servers unless a line says otherwise
([REDLITE_DEV88_CLIENTS.md](REDLITE_DEV88_CLIENTS.md)):
- **Silence while a tool call is written.** A client with an idle timeout could close the request. It now gets a ping
  after 10 s of silence.
- **An image in the history failed every later request.** The model now reads a line saying that the image was left out.
  Images are still not read.
- **A prompt that is too long** gets the error wording Claude Code compacts on, and `/v1/messages/count_tokens` counts a
  prompt before it is sent.
- **A client that left kept the server busy.** The answer stops within 250 ms of generation. The Qwen4 server also stops
  reading a prompt at the next chunk, and the same request sent again goes on from there. A client that closes only its
  sending side and waits now gets no answer.
- **One slow connection could hold the whole server.** Requests are now read by up to eight threads, with deadlines.
- **One very long word held it for minutes.** The tokenizer rescanned the word after every merge. A single word of
  200,000 random letters took about eleven minutes and now takes less than a second, with the same ids (one run each,
  on the CPU with other jobs running, 2026-12-25; [REDLITE_DEV88_TOKENIZER.md](REDLITE_DEV88_TOKENIZER.md)).

Known limits:
- The server is not fit for an untrusted network: eight slow connections still occupy every reader until their
  deadlines.
- Claude Code stops waiting at about 600 s whatever the server sends.
- An answer without `max_tokens` is cut at 4096 tokens on the Qwen4 server, thinking included.
- The Qwen3-Next server sends nothing while it reads a prompt.
- Forced tool choice, `response_format` and the OpenAI Responses API are not there.

<p align="center"><img src="img/qwen4_context_memory.svg" alt="Highest memory of the native Qwen4 server at context 131072, with the whole context and with a growing state, for a short and a long prompt on the M4 Max"></p>

**A long context costs memory even when you do not fill it.** At a 131,072-token context the native Qwen4 server takes
17.8 GiB before the first request and peaked at 26.2 GiB on a 21,579-token prompt, with one draft. The mapped dense
weights, about 3 GiB by estimate, come on top ([REDLITE_DEV88_MEMORY.md](REDLITE_DEV88_MEMORY.md); record
`benchmarks/m4max-dev88-qwen4-memory.json`).
- **Four fixes** bring that peak to 26.0 GiB, median of three runs. The gain, 0.19 GiB, shrinks as the conversation
  grows.
- **A state that grows with the conversation** (`RL_QWEN4_GROW=16384` in the server's environment) brings it to
  21.2 GiB, median of three, with the same texts.
- **It is opt-in, for two reasons.** With the context nearly full (128,421 tokens) it saves nothing and peaks higher,
  because old and new buffers exist together during the last step: 25.64 GiB against 25.32 without drafts, one run
  each. With one draft it reached 26.47 GiB, above the limit of 26.4 set before the work. And its cost in speed is not
  settled.
- The state never shrinks while the model is loaded.

**An idle server can give the memory back.** `redlite serve --qwen4 NAME --native --idle-unload SECONDS` closes the
model after that long without a request and loads it again for the next one. The process went from 24.61 GiB to
0.22 GiB, the same after each of three unloads in two runs of the check, and the answers after a reload were those of a
server that never unloaded ([REDLITE_DEV88_SERVICE.md](REDLITE_DEV88_SERVICE.md)).
- **The next request waits a few seconds:** reloads took 2.6 to 2.8 s, on the held-back GPU and with the files still in
  the file cache. A reload from the SSD is not measured.
- **Add `--state-dir DIR` to keep the conversation.** Without it the next turn reads its whole prompt again.
- **Not known:** weeks of such cycles. A reload that fits only by swapping is not noticed.

**One server per port.** `redlite serve --qwen4` refuses a busy port before it loads anything. Two `redlite delegate`
calls share one server, and a port that serves another model is refused.

**The login service is written, not proven.** `redlite service install -- --qwen4 NAME --native --api-key-file FILE`
is meant to start the server at login and again after a crash. It was tested with a fake `launchctl` and a dry run whose file
macOS's own checker accepts. It was never installed on a Mac: a restart, a locked screen, sleep and the access from
another machine through Tailscale are untried.

**One agent run per engine ranks nothing.** The ten xhard tasks ran once through each engine at release 0.11.0, on
2026-12-24, before the GPU was held back: native 10 of 10 tasks (360 of 360 hidden tests), llama.cpp 3a4d304 8 of 10
(358 of 360; one of the two failures ran out of time with all its tests passing). Earlier runs spread by about 1.25
tasks (standard deviation over 28 runs), so a gap of two in one pair can be chance
([REDLITE_DEV88_EVIDENCE.md](REDLITE_DEV88_EVIDENCE.md); record `benchmarks/m4max-dev88-qwen4-xhard-0.11.0.json`).

**What dev88 set out to measure and did not:**
- **Because the GPU was held back:** the speed cost of the growing state (three pairs showed no difference, but on the
  slowed Mac, so they do not count), five xhard runs per engine, and the work on the third token of a draft pass, where
  llama.cpp is faster (section 11). Neither of the last two was started.
- **Because it needs a decision first:** the agent tasks with a planner alone against a planner with
  the local worker. The tools exist and were tested with a fake planner only.
- **Because there is no machine:** anything on 24 GiB.

## 13. What did not work

[WHAT_DID_NOT_WORK.md](WHAT_DID_NOT_WORK.md) lists every reverted attempt with its measurement. Highlights:

| attempt | result | lesson |
|---|---|---|
| reading experts in place from the memory-mapped file | 4–10× slower prompt ingestion | Metal re-establishes residency of each layer's expert window for every command buffer; copy into owned slots |
| spin-waiting on command buffer status | 44.6 → 27.5 tok/s | polling fights the driver's completion path |
| removing *all* GPU barriers (as a bound) | 118 tok/s, wrong output | most dispatches depend on the previous one; the correct version gains 2–6 % |
| one fewer encoder per token (1,200 → 1) | +1.9 % | encoder boundaries are cheap on Apple GPUs; the time is inside the kernels |
| staging codebooks in threadgroup memory (what llama.cpp does) | no gain | lookups from `constant` memory were not the bound once the GPU was warm |
| 32-pair prefill expert tiles instead of 16 | 400 vs 872 tok/s | register pressure; per-thread work, not decode reuse, sets the speed |
| chunk-parallel DeltaNet prefill (as in MLX) | not built: at most ~2 % | measured first: the recurrence is 6.7 % of an 8K-token ingestion |
| IQ3_M (a larger quant) on 48 GiB | slower than IQ3_XXS, perplexity within the error bar | full residency ran out of GPU memory; the planner rule went from 75 % to 70 % of RAM |
| a Qwen4 state that grows with the context, as the default (dev88) | 21.2 instead of 26.0 GiB on a 21.6K-token prompt, but 0.3 GiB more on a full context | old and new buffers exist together during a step; opt-in until its speed is measured (section 12) |
| agent pass rates on the M4 Pro (dev63) | at most 2 of 4 tasks per run | two tests read the machine's raised GPU limit; check the task checks on an untouched copy first |

Traps that cost time and are now guarded:

- **Benchmark conditions:** the M4 Max decoded at less than half speed on battery, and back-to-back prompt
  runs throttled to a third of the speed. Only cooled, alternated, same-session runs on AC power are compared.
- **A stale binary:** a release table was once measured on an outdated build.
- **Weak checks:** a parity check passed on an empty dump. The checks now refuse empty or stale inputs.
- **A Mac that is slow without saying so** (dev88): plain decode at 20 to 45 tok/s instead of about 74, with no thermal
  pressure reported and low power mode off ([REDLITE_DEV88_MEMORY.md](REDLITE_DEV88_MEMORY.md), "Speed"). Check a plain decode before you
  believe any speed.
- **Closing a model did not free its memory** (dev88): 6.70, 19.56 and 26.05 GiB stayed after three unloads in the first
  run of the idle unload; 0.22 GiB after each once fixed.
- **A key file without a usable line** (dev88): llama-server then served without asking for a key. `redlite` now checks
  the file before it starts a server.

The last two are in [WHAT_DID_NOT_WORK.md](WHAT_DID_NOT_WORK.md), "Correctness traps", with their causes.

## Updating these pages

When a milestone measures something that belongs in a chart:

1. Record the measurement as JSON in `benchmarks/`.
2. Add the row to `benchmarks/charts.json`, naming that record in the chart's `sources`.
3. Run `python3 scripts/dev/make_charts.py`.

`tests/test_charts.py` fails if a committed chart is out of date or cites a record that does not exist.
