# Documentation index

Every milestone document states what was implemented, how it was validated (machine,
commit, command) and a **Scope boundary** of what it does not claim. "Validated" always
names the machine: the M4 Pro 24 GiB (field target, no longer available since 2026-12-20; its
records stay) or the M4 Max 48 GiB (development machine). "Tested synthetically" means model-free tests only.

## Start here

| Document | What it covers |
|---|---|
| [../README.md](../README.md) | The front page: install, FAQ, measured performance in short, limits, problems |
| [INSTALL.md](INSTALL.md) | The Command Line Tools message, the release tarball, the source build |
| [USAGE.md](USAGE.md) | The native runtime: MTP, the GPU limit, long contexts, steering, model files, chat and server defaults, the two runtimes |
| [CODING_AGENTS.md](CODING_AGENTS.md) | pi with Qwen3-Coder-Next, and the agent results |
| [QWEN4.md](QWEN4.md) | Qwen4-35B-A3B: the two engines, what to download, `redlite delegate`, measurements |
| [PERFORMANCE_RECORDS.md](PERFORMANCE_RECORDS.md) | The method, the tables by release and the record files |
| [CORRECTNESS.md](CORRECTNESS.md) | What is checked against llama.cpp and the CPU reference |
| [LAUNCHER.md](LAUNCHER.md) | The tool list, the llama.cpp-based launcher and the command list |
| [DEVELOPMENT.md](DEVELOPMENT.md) | Tests, the local CI and the release tarball |
| [FINDINGS.md](FINDINGS.md) | **Read first.** What we learned, with charts: where a token's time goes, speed by release vs llama.cpp, exact MTP speculation, 24 GiB cache options, long context, correctness, a better 2-bit file, coding agents |
| [REDLITE_DEV88_MEMORY.md](REDLITE_DEV88_MEMORY.md) | The memory of the Qwen4 context (dev88): what a shared Metal buffer costs, four fixes, a state that grows with the context in use (opt-in) and why it is not the default |
| [REDLITE_DEV88_SERVICE.md](REDLITE_DEV88_SERVICE.md) | An always-on local endpoint (dev88): the login service, the idle unload of the native Qwen4 server and what it measured on the M4 Max, one server per port in `serve` and `delegate`, key file checks, the hand tests still to run |
| [REDLITE_DEV88_CLIENTS.md](REDLITE_DEV88_CLIENTS.md) | The native servers and agent clients (dev88): pings during tool calls, placeholders for images, the overflow error, usage, model information, token counting, disconnects, the official SDKs against the server core, the Claude Code recipe |
| [REDLITE_DEV87_PROMPT.md](REDLITE_DEV87_PROMPT.md) | Qwen4 prompt reading (0.11.0): four DeltaNet state rows per SIMD group (+5 %, not bit-identical to the one-row kernel) and the server's chunks of 2048 with a crossing chunk split (+27 % on a long prompt), on the M4 Max |
| [REDLITE_DEV87_STATE.md](REDLITE_DEV87_STATE.md) | The native Qwen4 server's session state on disk (0.11.0): what a checkpoint holds, the file, when it is written, bytes per token, the checks on the M4 Max |
| [REDLITE_DEV87_MTP.md](REDLITE_DEV87_MTP.md) | Qwen4 MTP after a read of DwarfStar (0.11.0): the draft scores a prefix of the output head, the same ids, +2.7 % |
| [REDLITE_DEV87_SERVER.md](REDLITE_DEV87_SERVER.md) | What the native Qwen4 server took from a read of DwarfStar (0.11.0): request text never parsed for control tokens, the non-thinking sampling preset, `context_length_exceeded` |
| [REDLITE_DEV87_CONTEXT.md](REDLITE_DEV87_CONTEXT.md) | Native Qwen4 contexts above 65536 (0.11.0): the unused second copy of the state removed (3.2 GiB), memory, parity from any position, needles and speed up to 131072 with MTP and 196608 without, client time limits and pings; default 131072 from 40 GiB of RAM, on the M4 Max |
| [REDLITE_DEV87_DECODE.md](REDLITE_DEV87_DECODE.md) | Qwen4 decode (0.11.0): the MTP block's K/V-only step, the vectorized argmax in the servers, expert kernels compiled per weight type; +3.5 % plain and +6.6 to +8.4 % with MTP on the M4 Max, the same ids |
| [REDLITE_DEV87_ENGINES.md](REDLITE_DEV87_ENGINES.md) | The native Qwen4 server against llama.cpp on the same day (0.11.0): the xhard suite twice per engine, the whole Mac's power, decode by number of MTP drafts and the cost of a pass on the M4 Max; llama.cpp stays the default |
| [REDLITE_DEV87_KV16.md](REDLITE_DEV87_KV16.md) | Opt-in half-precision K/V for the native Qwen4 state (0.11.0): what is stored as half, bytes per position, the parity that fails its strict check, memory up to a 262144 context on the M4 Max, speed; float32 stays the default |
| [REDLITE_DEV87_VERIFY.md](REDLITE_DEV87_VERIFY.md) | The cost of the extra rows of the Qwen4 MTP verify pass (0.11.0): a profile per stage of two-row and three-row passes, three kernel attempts, nothing kept |
| [REDLITE_DEV87_TABLE.md](REDLITE_DEV87_TABLE.md) | Qwen4's n-gram table and the page cache (0.11.0): why new text was read from the SSD (the expert preload pushed the table out), the fix (expert reads past the cache, the table read once in the background), prompt +20 % and decode +5.6 % on texts not read before in a process just started, no gain measured in the agent suite |
| [REDLITE_DEV87_GATE.md](REDLITE_DEV87_GATE.md) | A confidence gate on the first Qwen4 MTP draft (0.11.0): `--mtp-pmin1`, kept drafts by the block's probability on eight kinds of request, the A/B at four thresholds (off by default at one draft); two drafts behind the gate at 0.7 are at or above one draft on all eight requests, the launcher's default for the native server |
| [REDLITE_DEV87_INDEXER.md](REDLITE_DEV87_INDEXER.md) | The indexer's block scores of a Qwen4 decode step on a matrix kernel (0.11.0): `q4_idx_score_m1`, the chunk kernel that was slower for a step, decode at 29,000 to 109,000 tokens on the M4 Max, the checks |
| [REDLITE_DEV87_PARITY.md](REDLITE_DEV87_PARITY.md) | Qwen4 parity on a second long text (0.11.0): a full 4096-token chunk equals chunks of 2048, the strict expert-set check fails by 1.1e-04 against 1e-04, the cause is the model's hyper-connection read at one token (shown with the reference alone); the tolerance raised to 2e-04 and tried on 10,000 ids |
| [REDLITE_DEV86_SUBAGENT.md](REDLITE_DEV86_SUBAGENT.md) | Qwen4-35B-A3B as a local coding sub-agent (0.10.0): a quick start, then `redlite serve --qwen4`, `redlite delegate`, the Claude Code skill and every measurement |
| [WHAT_DID_NOT_WORK.md](WHAT_DID_NOT_WORK.md) | Every reverted attempt, correctness trap and unreached target, with the measurement that decided it |
| [ROADMAP.md](ROADMAP.md) | What is released (through 0.11.0, Qwen4 included), what comes next, what cannot be done without a 24 GiB Mac, what is out of scope (2026-12-24) |
| [../CHANGELOG.md](../CHANGELOG.md) | Every release from 0.11.0 back to 0.2.0 with its dev milestones |

The project site, [redlite.alfonsodaniello.it](https://redlite.alfonsodaniello.it/), renders these pages with a
search (`scripts/dev/build_site.py`).

## Milestones of 0.5 to 0.11

| Milestone | Document |
|---|---|
| dev87 Qwen4 prompt reading: DeltaNet recurrence with four state rows per SIMD group (default; not bit-identical to the one-row kernel, within the parity bounds); the server's prefill chunk 512 to 2048, a chunk that crosses the indexer's top-k split inside the attention; A/B on the M4 Max | [REDLITE_DEV87_PROMPT.md](REDLITE_DEV87_PROMPT.md) |
| dev87 the native Qwen4 server's session state on disk (`--state-dir`): the whole Metal state saved and loaded bit for bit, checkpoints at the first user turn and the end of a prompt, restored after a restart or for another conversation; the cost in bytes per token | [REDLITE_DEV87_STATE.md](REDLITE_DEV87_STATE.md) |
| dev87 Qwen4 MTP: the draft reads the first 98,304 rows of the output head unless the recent ids are high (verification keeps the full head, so the text is unchanged); A/B on the M4 Max | [REDLITE_DEV87_MTP.md](REDLITE_DEV87_MTP.md) |
| dev87 the native Qwen4 server after a read of DwarfStar: data spans of the prompt encoded without special tokens (checked against the ids of Qwen's own encoder), the model card's non-thinking sampling preset, the `context_length_exceeded` error code | [REDLITE_DEV87_SERVER.md](REDLITE_DEV87_SERVER.md) |
| dev87 native Qwen4 contexts above 65536: memory per position, parity of Metal against the CPU reference from positions 65,500 and 131,000 on a copied state, llama.cpp as a noise-level control, needles at 128K and 194K tokens, the default context 131072 from 40 GiB of RAM; A/B on the M4 Max | [REDLITE_DEV87_CONTEXT.md](REDLITE_DEV87_CONTEXT.md) |
| dev87 Qwen4 decode: the MTP block step that only rewrites K/V stops there and is not waited for, the servers' argmax vectorized, the fused expert kernels compiled per weight type (not bit-identical to the general ones, within the parity bounds); depth 2 against depth 1 measured again; A/B on the M4 Max | [REDLITE_DEV87_DECODE.md](REDLITE_DEV87_DECODE.md) |
| dev87 the native Qwen4 server against llama.cpp on the same day and power (M4 Max, ISTA IQ3_S): the xhard suite twice per engine (16 and 15 of 20 tasks), the whole Mac's power, decode with no, one and two MTP drafts and the cost of a pass; why llama.cpp stays the default of `redlite serve --qwen4` | [REDLITE_DEV87_ENGINES.md](REDLITE_DEV87_ENGINES.md) |
| dev87 opt-in half K/V for the native Qwen4 Metal state (`--kv f16`): 29,568 against 52,096 bytes per position, a 262144 context with MTP at 27.4 GiB on the M4 Max 48 GiB; not parity-exact (strict expert-set check fails at long prompts, 0 argmax mismatches), no speed gain, float32 and the 131072 default unchanged | [REDLITE_DEV87_KV16.md](REDLITE_DEV87_KV16.md) |
| dev87 the MTP verify pass profiled on the M4 Max: 13.4 / 20.5 / 27.4 ms for one, two and three tokens, an extra row 41 to 43 % of a step (its own experts first); three kernel attempts rejected, no code change | [REDLITE_DEV87_VERIFY.md](REDLITE_DEV87_VERIFY.md) |
| dev87 `--mtp-pmin1`: a first MTP draft under a probability is not verified (one plain step, the same ids); on the M4 Max Italian prose +4.1 % at 0.7, code and prose unchanged, geometric mean of eight requests +0.5 %; off by default | [REDLITE_DEV87_GATE.md](REDLITE_DEV87_GATE.md) |
| dev87 Qwen4's n-gram table kept in the page cache at full residency (expert preload past the cache, the table read once in the background): on texts the M4 Max had not read, prompt 824 to 991 tok/s and plain decode 64.5 to 68.1 tok/s in a process just started; xhard with it 10 of 10 at 83.3 tok/s (82.3 without, inside the spread), the table 68.8 % resident after the run; no arithmetic change | [REDLITE_DEV87_TABLE.md](REDLITE_DEV87_TABLE.md) |
| dev87 `redlite serve --qwen4 --native` starts the server with two drafts behind the gate (`--mtp-depth 2 --mtp-pmin1 0.7`): at or above one draft on each of eight requests in two series on the M4 Max, geometric mean +5.2 % and +4.8 %, Italian +2.5 % where two drafts alone lost 3.2 %; the same ids | [REDLITE_DEV87_GATE.md](REDLITE_DEV87_GATE.md) |
| dev87 Qwen4 decode past the indexer's top-k: the block scores of a step and of the MTP verify rows on a one-token matrix kernel (verify rows stay bit-identical to single steps); on the M4 Max with two drafts +3.9 % at a 109,264-token prompt, +2.4 % at 71,041, nothing at 29,126 | [REDLITE_DEV87_INDEXER.md](REDLITE_DEV87_INDEXER.md) |
| dev87 Qwen4 Metal against the CPU reference on 4,200 ids of another text (M4 Max): chunks of 4096 and 2048 give the same result; two expert sets differ with gaps of 1.09e-04 and 1.10e-04 (tolerance 1e-04), 0 argmax mismatches; a hyper-connection read of layer 26 multiplies rounding-level differences by 35 at one token, in the reference itself | [REDLITE_DEV87_PARITY.md](REDLITE_DEV87_PARITY.md) |
| dev86 the local Qwen4 as a sub-agent: `redlite delegate` (pi behind it, loop guard, tool-call timeout, retries, self-review), the Claude Code skill, the ISTA-DASLab and Swift builds compared on the M4 Max (KL divergence, speed, GPU energy per token), reasoning-effort and speculation sweeps, the xhard suite (ten tasks with hidden tests: no build or effort ahead beyond run-to-run noise), the native server through pi | [REDLITE_DEV86_SUBAGENT.md](REDLITE_DEV86_SUBAGENT.md) |
| dev86 Qwen4-35B-A3B: baseline with llama.cpp on the M4 Max (262K context, thinking, MTP), `redlite serve --qwen4`, the native port: the CPU reference checked against llama.cpp, Metal decode and prefill checked against it, the exact MTP draft, past 2048 positions on the GPU, `redlite serve --qwen4 --native`; llama.cpp stays the default | [REDLITE_DEV86_QWEN4_PLAN.md](REDLITE_DEV86_QWEN4_PLAN.md) |
| dev86 Qwen4 state and test plan: what is usable, implemented or checked and how, and every test still owed (quantization candidates, harder agent suite, long context, 24 GiB, the native port stage by stage) | [REDLITE_DEV86_QWEN4_TESTPLAN.md](REDLITE_DEV86_QWEN4_TESTPLAN.md) |
| dev85 programming on a 48 GiB Mac: CG2 (59.8 % on Aider's polyglot against 25.2 % for CF2), `--coder`, no GPU allocations off the engine thread | [REDLITE_DEV85_CODING_M4MAX.md](REDLITE_DEV85_CODING_M4MAX.md) |
| dev77 agent sessions: prefill dominates; the server rewinds to the previous prompt instead of recomputing; 0.9.3 on the M4 Pro | [REDLITE_DEV77_AGENT_PREFILL.md](REDLITE_DEV77_AGENT_PREFILL.md) |
| dev80 long contexts on 24 GiB: agents with every expert resident (`--kv f16`), decode vs position, prefill attention | [REDLITE_DEV80_24GB_LONG_CONTEXT.md](REDLITE_DEV80_24GB_LONG_CONTEXT.md) |
| dev76 Red Lite and MLX measured the same day (decode 99 vs 87–90 tok/s), two DeltaNet rows per simdgroup in prefill | [REDLITE_DEV76_MLX_SAMEDAY.md](REDLITE_DEV76_MLX_SAMEDAY.md) |
| dev75 `--kv f16` in the launcher, prompt ingestion +9 % (MPS GEMM, paired IQ1_M decode), down + MoE tail fused | [REDLITE_DEV75_KV_PREFILL_MPS.md](REDLITE_DEV75_KV_PREFILL_MPS.md) |
| dev74 decode kernels from the profile of a real token (+15 % M4 Max, +11–21 % M4 Pro on CF2), half KV cache as an opt-in | [REDLITE_DEV74_DECODE_KERNELS.md](REDLITE_DEV74_DECODE_KERNELS.md) |
| dev72 prompt lookup with a bounded expert cache (24 GiB Macs), MLX comparison, the llama.cpp drift explained, Xcode GPU profiling tools | [REDLITE_DEV72_BOUNDED_VERIFY_PROFILING.md](REDLITE_DEV72_BOUNDED_VERIFY_PROFILING.md) |
| dev70 prompt lookup speculative decoding for coding agents (+15–25 % decode, same output), half-precision micro-benchmark | [REDLITE_DEV70_PROMPT_LOOKUP.md](REDLITE_DEV70_PROMPT_LOOKUP.md) |
| dev67 decode attention: whole-line key reads and a parallel merge (+4–13 % decode at 64K–256K), RoPE precision probe | [REDLITE_DEV67_DECODE_ATTENTION_MERGE.md](REDLITE_DEV67_DECODE_ATTENTION_MERGE.md) |
| dev66 faster decode attention at long contexts (+16–35 % decode at 62K–256K) | [REDLITE_DEV66_DECODE_ATTENTION.md](REDLITE_DEV66_DECODE_ATTENTION.md) |
| dev65 long contexts to 262K (needles, speed, llama.cpp agreement), a harder agent suite, the 64K agent window | [REDLITE_DEV65_LONG_CONTEXT_AGENTS.md](REDLITE_DEV65_LONG_CONTEXT_AGENTS.md) |
| dev64 a better 48 GiB file (G2: IQ3_S experts, −1.4 % code perplexity, same speed with MTP); a context-aware RAM rule | [REDLITE_DEV64_48GB.md](REDLITE_DEV64_48GB.md) |
| dev63 presence/frequency penalties, agent loops against temperature, Red Lite CF2 for Qwen3-Coder-Next (12/12 agent tasks on both Macs) | [REDLITE_DEV63_CODER_QUANT_SAMPLING.md](REDLITE_DEV63_CODER_QUANT_SAMPLING.md) |
| dev62 routing quality, a full-precision agent reference, harder repo tasks, IQ3_XXS with an agent, two agents at once | [REDLITE_DEV62_AGENT_TESTS.md](REDLITE_DEV62_AGENT_TESTS.md) |
| dev61 24 GiB Mac at the default GPU limit: coding agent from the SSD, IQ3_XXS streamed, `redlite setup-pi` | [REDLITE_DEV61_STREAMING_24GB.md](REDLITE_DEV61_STREAMING_24GB.md) |
| dev60 the pi coding agent on the native server; agent-loop state reuse fixes | [REDLITE_DEV60_CODING_AGENT.md](REDLITE_DEV60_CODING_AGENT.md) |
| dev59 OpenAI tool calling in the server (Qwen3-Next JSON and Qwen3-Coder XML, exact rendering) | [REDLITE_DEV59_TOOL_CALLS.md](REDLITE_DEV59_TOOL_CALLS.md) |
| dev58 dense weights at IQ3_XXS / Q4_K at E3's size, perplexity −5 % (the F2 file) | [REDLITE_DEV58_DENSE_PRECISION.md](REDLITE_DEV58_DENSE_PRECISION.md) |
| dev56 two server requests decoded in one pass (`--parallel 2`) | [REDLITE_DEV56_PARALLEL_SERVER.md](REDLITE_DEV56_PARALLEL_SERVER.md) |
| dev55 long contexts at full residency on 24 GiB, where MTP stops paying, steering in the server | [REDLITE_DEV55_LONG_CONTEXT_24GB.md](REDLITE_DEV55_LONG_CONTEXT_24GB.md) |
| dev54 an expert-layer mix that beats Bartowski's IQ2_XXS at the same size | [REDLITE_DEV54_QUANT_MIX.md](REDLITE_DEV54_QUANT_MIX.md) |
| dev52 activation steering (`/steer` in the chat, exact with MTP) | [REDLITE_DEV52_STEERING.md](REDLITE_DEV52_STEERING.md) |
| dev51 decode on the 24 GiB Mac: cache size sweep, every expert resident, cache-aware routing by default | [REDLITE_DEV51_24GB_DECODE.md](REDLITE_DEV51_24GB_DECODE.md) |
| dev49 why the M4 Pro reads prompts at ~350 tok/s (GPU compute, not the disk) | [REDLITE_DEV49_PREFILL_24GB.md](REDLITE_DEV49_PREFILL_24GB.md) |
| dev48 greedy answers compared word for word with Qwen's own API | [REDLITE_DEV48_API_REFERENCE.md](REDLITE_DEV48_API_REFERENCE.md) |
| dev47 M4 Pro 24 GiB field session, long context (16K parity, 33.5K speed), `REDLITE_SDK` | [REDLITE_DEV47_LONG_CONTEXT.md](REDLITE_DEV47_LONG_CONTEXT.md) |
| dev46 cache-aware routing bias, F_NOCACHE, engine perplexity, 24 GiB A/B script | [REDLITE_DEV46_SMALL_MAC_OPTIONS.md](REDLITE_DEV46_SMALL_MAC_OPTIONS.md) |
| dev45 speculative decoding with the Qwen3-Next MTP block (+8–30 % decode, identical output) | [REDLITE_DEV45_MTP.md](REDLITE_DEV45_MTP.md) |
| dev43 session state checkpoints on disk (`--state-dir`) | [REDLITE_DEV43_STATE_CACHE.md](REDLITE_DEV43_STATE_CACHE.md) |
| dev42 Qwen3-Coder-Next (same engine, validated against llama.cpp) | [REDLITE_DEV42_CODER_NEXT.md](REDLITE_DEV42_CODER_NEXT.md) |

## Milestones of 0.4.0 and 0.4.1

Developed on the `dev/0.4` branch; M4 Max 48 GiB only.

| Milestone | Document |
|---|---|
| dev39 fused expert tail in GPU-routed decode (+1.6 %) | [REDLITE_DEV39_EXPERT_TAIL.md](REDLITE_DEV39_EXPERT_TAIL.md) |
| dev38 expert down lanes and concurrent decode encoders (IQ3_XXS 70.4 → 79.1 tok/s) | [REDLITE_DEV38_DECODE_DISPATCH.md](REDLITE_DEV38_DECODE_DISPATCH.md) |
| dev37 expert slots of each layer's own size (4 GiB cache −24 % misses; full residency −3.9 GiB) | [REDLITE_DEV37_EXPERT_SLOTS.md](REDLITE_DEV37_EXPERT_SLOTS.md) |
| dev36 IQ3_M GGUF supported (Q4_K experts), measured, not chosen on 48 GiB | [REDLITE_DEV36_IQ3M.md](REDLITE_DEV36_IQ3M.md) |
| dev35 long-context decode: grouped split-K attention | [REDLITE_DEV35_LONG_DECODE.md](REDLITE_DEV35_LONG_DECODE.md) |
| dev34 bounded-cache prefill: fewer expert reloads | [REDLITE_DEV34_BOUNDED_PREFILL.md](REDLITE_DEV34_BOUNDED_PREFILL.md) |
| dev33 faster IQ kernels | [REDLITE_DEV33_IQ_KERNELS.md](REDLITE_DEV33_IQ_KERNELS.md) |
| dev32 release 0.4.0 | [REDLITE_DEV32_RELEASE.md](REDLITE_DEV32_RELEASE.md) |
| dev31 IQ3_XXS GGUF: new quant types, full residency on 48 GiB | [REDLITE_DEV31_IQ3.md](REDLITE_DEV31_IQ3.md) |
| dev30 batched prefill: tiled attention, matrix experts, faster dense pass | [REDLITE_DEV30_PREFILL.md](REDLITE_DEV30_PREFILL.md) |
| dev29 server: state reuse, stop sequences, FIFO queue | [REDLITE_DEV29_SERVER.md](REDLITE_DEV29_SERVER.md) |
| dev28 Linux CI, release tarball, same-prompt llama.cpp baseline | [REDLITE_DEV28_CI_RELEASE.md](REDLITE_DEV28_CI_RELEASE.md) |

## Native runtime milestones (v0.3, released as 0.3.0)

Developed on the `v0.3-streaming` branch, which was merged into `main` with release 0.3.0.

dev9–dev17 built and validated one graph stage each. Their parity CLIs are now regression
tools, and `redlite-engine` (dev18 onward) supersedes them for inference. dev22–dev26 are
the 0.3.0 performance and robustness work.

| Milestone | Document |
|---|---|
| dev7–dev8 Red Metal resident experts | [REDMETAL_DEV7.md](REDMETAL_DEV7.md), [REDMETAL_DEV8.md](REDMETAL_DEV8.md) |
| dev9 native foundation | [REDLITE_DEV9_NATIVE.md](REDLITE_DEV9_NATIVE.md) |
| dev10 standalone Metal path | [REDLITE_DEV10_NATIVE_METAL.md](REDLITE_DEV10_NATIVE_METAL.md) |
| dev11 CPU/GPU parity harness | [REDLITE_DEV11_NATIVE_PARITY.md](REDLITE_DEV11_NATIVE_PARITY.md) |
| dev12 field validation, offline hardening | [REDLITE_DEV12_FIELD_VALIDATION.md](REDLITE_DEV12_FIELD_VALIDATION.md), [REDLITE_DEV12_OFFLINE_HARDENING.md](REDLITE_DEV12_OFFLINE_HARDENING.md) |
| dev13 router | [REDLITE_DEV13_ROUTER_AUDIT.md](REDLITE_DEV13_ROUTER_AUDIT.md), [REDLITE_DEV13_FIELD_VALIDATION.md](REDLITE_DEV13_FIELD_VALIDATION.md) |
| dev14 shared expert and complete FFN | [REDLITE_DEV14_SHARED_AUDIT.md](REDLITE_DEV14_SHARED_AUDIT.md), [REDLITE_DEV14_FIELD_VALIDATION.md](REDLITE_DEV14_FIELD_VALIDATION.md), [REDLITE_DEV14_COMPLETE_FFN_FIELD_VALIDATION.md](REDLITE_DEV14_COMPLETE_FFN_FIELD_VALIDATION.md) |
| dev15 Gated DeltaNet | [graph audit](REDLITE_DEV15_LAYER_GRAPH_AUDIT.md), [projection](REDLITE_DEV15_DELTANET_PROJECTION.md), [projection field](REDLITE_DEV15A_DELTANET_PROJECTION_FIELD_VALIDATION.md), [pre-state](REDLITE_DEV15B_DELTANET_PRESTATE.md), [state](REDLITE_DEV15_DELTANET_STATE.md), [tail](REDLITE_DEV15_DELTANET_TAIL.md), [layer](REDLITE_DEV15_LAYER_COMPOSITION.md) |
| dev16 full attention | [REDLITE_DEV16_FULL_ATTENTION.md](REDLITE_DEV16_FULL_ATTENTION.md) |
| dev17 48-layer decoder stack | [REDLITE_DEV17_DECODER_STACK.md](REDLITE_DEV17_DECODER_STACK.md) |
| dev18 end-to-end engine | [REDLITE_DEV18_ENGINE.md](REDLITE_DEV18_ENGINE.md) |
| dev19 `redlite chat` | [REDLITE_DEV19_CLI_CHAT.md](REDLITE_DEV19_CLI_CHAT.md) |
| dev20 batched prefill | [REDLITE_DEV20_BATCHED_PREFILL.md](REDLITE_DEV20_BATCHED_PREFILL.md) |
| dev21 GPU-routed decode | [REDLITE_DEV21_GPU_ROUTED_DECODE.md](REDLITE_DEV21_GPU_ROUTED_DECODE.md) |
| dev22 decode kernels (one encoder per token, sub-block GEMV) | [REDLITE_DEV22_DECODE_KERNELS.md](REDLITE_DEV22_DECODE_KERNELS.md) |
| dev23 per-layer early-out, pre-gated decode prefetch | [REDLITE_DEV23_EARLY_OUT_PREFETCH.md](REDLITE_DEV23_EARLY_OUT_PREFETCH.md) |
| dev24 prefill: expert prefetch overlap, parallel routing | [REDLITE_DEV24_PREFILL_OVERLAP.md](REDLITE_DEV24_PREFILL_OVERLAP.md) |
| dev25 (partial) product surface: chat defaults, native server | [REDLITE_DEV25_PRODUCT.md](REDLITE_DEV25_PRODUCT.md) |
| dev26 robustness: GGUF fuzz, sanitizers, sampler parity | [REDLITE_DEV26_ROBUSTNESS.md](REDLITE_DEV26_ROBUSTNESS.md) |
| dev26 completion: 4096/8192 positions, sanitized chat turn, kernel self-test, split-K attention | [REDLITE_DEV26_LONG_CONTEXT.md](REDLITE_DEV26_LONG_CONTEXT.md) |
| dev27 release 0.3.0: milestone results, final validation | [REDLITE_DEV27_RELEASE.md](REDLITE_DEV27_RELEASE.md) |

## Background and plans

| Document | What it covers |
|---|---|
| [STREAMING_V03.md](STREAMING_V03.md), [V0.3_STREAMING_DEV.md](V0.3_STREAMING_DEV.md) | v0.3 streaming design direction and dev1–dev8 notes (**legacy**: the Python streaming oracle `redlite-stream` / `redlite-ffn` / `redlite-topk` is frozen as a numerical reference) |
| [METAL_STREAMING_ROADMAP.md](METAL_STREAMING_ROADMAP.md) | Native Metal + SSD expert streaming roadmap |
| [DS4_ADAPTATION.md](DS4_ADAPTATION.md) | Mapping from DwarfStar / DS4 ideas to Red Lite |
| [RESEARCH_2026_10.md](RESEARCH_2026_10.md) | October 2026 survey: current DwarfStar, Qwen3-Coder-Next, Qwen3-Next MTP GGUFs, llama.cpp/MLX/Metal techniques, ranked options |
| [REDLITE_DEV18_ENGINE.md](REDLITE_DEV18_ENGINE.md) | The native end-to-end engine: design, validation, limits |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Design goal and architecture of the v0.2 launcher (sparse 80B on a 24 GiB Mac) |
| [MEMORY.md](MEMORY.md) | Memory policy and headroom formula for 24 GiB Macs (launcher) |
| [BENCHMARK.md](BENCHMARK.md) | v0.2 benchmark protocol and context-depth sweep |
| [FIELD_VALIDATION_M4PRO_24GB.md](FIELD_VALIDATION_M4PRO_24GB.md) | v0.2 launcher field validation on the M4 Pro 24 GiB |
