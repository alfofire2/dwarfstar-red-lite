# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

DwarfStar Red Lite runs **a few Qwen models on one hardware family**: Qwen3-Next-80B-A3B
(sparse MoE, 80B total / ~3B active), targeting 24 GiB unified memory, and, since 0.10.0,
Qwen4-35B-A3B, both on Apple Silicon Macs. It is not a generic model runner. The reference GGUF is the Bartowski
`Qwen_Qwen3-Next-80B-A3B-Instruct-IQ2_XXS.gguf` (~17.97 GiB), normally kept in
`models/` (gitignored).

Everything lives on `main` (latest release 0.11.0, tag `v0.11.0`; 0.10.0 was the first with Qwen4-35B-A3B: see item 6 of
*Architecture*), which holds two runtimes:

- the **launcher** (the v0.2.x path): a Python control plane that picks a memory
  policy and shells out to pinned upstream engines (llama.cpp Metal, or a CPU mmap
  "oversized MoE runtime");
- the **native Red Metal runtime**: a from-scratch C / Objective-C / Metal
  implementation of the Qwen3-Next graph, built up one validated stage at a time.

The native runtime was developed on the `v0.3-streaming` branch, which was merged into
`main` with release 0.3.0 and then deleted. Milestone docs and the CHANGELOG still name
it as history. The first streaming prototype is kept under the tag `archive/v0.3-alpha`.
Start new work on a branch from `main`.

Version is duplicated in `VERSION`, `pyproject.toml` and `redlite/__init__.py`; bump all three.

## Commands

```bash
./scripts/install.sh            # pip install -e . ; exposes redlite, redlite-stream, redlite-ffn, redlite-topk
./bin/redlite doctor            # run the CLI without installing (sets PYTHONPATH)
make test                       # PYTHONPATH=. python3 -m unittest discover -s tests -v
PYTHONPATH=. python3 -m unittest tests.test_planner.PlannerTests.test_24gb_18gib_model_prefers_metal   # single test
ruff check redlite tests --select E9,F63,F7,F82   # the only lint CI enforces (fatal errors only)
make redmetal                   # build .deps/redmetal/libredmetal.dylib (ctypes bridge for the Python dev CLIs; macOS only)
make native                     # build every standalone native executable into .deps/redmetal/ and run selftests
bash scripts/build_engine.sh    # rebuild just the engine (redlite-engine, redlite-generate, engine offline test)
bash scripts/build_decoder_stack.sh   # rebuild just one native tool (one script per tool, see scripts/build_*.sh)
scripts/regress_m4.sh MODEL [--quick] # complete M4 regression suite (60 checks on a >= 40 GiB Mac with the llama.cpp oracle and the MTP head, pass=60 on 2026-12-19; below 40 GiB or without them some are skipped; --quick skips the 48-layer stack and the 1200-token long-context check)
make sanitize                   # ASan+UBSan build and run of every model-free native test, the GGUF fuzz and the server protocol tests (macOS or Linux)
bash scripts/build_server.sh    # redlite-server (OpenAI HTTP on rl_engine) + redlite-server-fake (echo backend for tests/test_native_server.py)
bash scripts/dev/build_ref_llama.sh   # dev-only oracle linked against the bootstrapped llama.cpp (never used at runtime)
scripts/bootstrap_qwen4.sh      # dev86: second pinned llama.cpp (.deps/llama.cpp-qwen4) for `redlite serve --qwen4` (Qwen4-35B-A3B, models/qwen4/)
bash scripts/build_qwen4.sh     # dev86: redlite-qwen4 (Qwen4 CPU reference: audit, parity, greedy) + its model-free offline test
scripts/dev/qwen4_parity.sh MODEL [--long]   # dev86: redlite-qwen4 vs llama.cpp at the Qwen4 pin (oracle: REDLITE_LLAMA_DIR=.deps/llama.cpp-qwen4 REDLITE_REF_NAME=redlite-ref-llama-qwen4 bash scripts/dev/build_ref_llama.sh)
bash scripts/build_qwen4_metal.sh   # dev86: redlite-qwen4-metal-test (Qwen4 Metal decode vs the CPU reference on a synthetic GGUF, run twice: the default and RL_QWEN4_STATE_SG=1; model-free, in make native)
.deps/redmetal/redlite-qwen4 metal-parity MODEL --tokens IDS [--cache-mib N] [--max-tokens N] [--batch N | --mtp | --verify [--mtp-depth 2]]   # dev86: Qwen4 Metal decode (--batch N: prefill in chunks; --mtp: the MTP block at every position too, GPU-routed on ISTA IQ3_S needs --cache-mib 18432) vs the CPU reference on a real model; --verify: the MTP verify pass (two tokens, three with --mtp-depth 2, kept or taken back) bit for bit against single Metal steps, rows and the state after every take-back (18432)
.deps/redmetal/redlite-qwen4 parity MODEL ... --mtp-ref DUMP [--mtp-eh-ref]   # dev86: the CPU MTP block vs llama.cpp (dump: redlite-ref-llama-qwen4 MODEL mtp --tokens IDS --out DUMP; --mtp-eh-ref starts from llama.cpp's eh_proj output, which is not float32-exact on Q4_K)
scripts/dev/qwen4_metal_check.sh MODEL [--long]   # dev86: Qwen4 Metal decode and batched prefill vs the CPU reference on a real model, plus one greedy chat answer (passes on ISTA IQ3_S and UD-Q4_K_XL on the M4 Max; REDLITE_QWEN4_PLE, REDLITE_QWEN4_CACHE_MIB, at 17408 or more also the MTP verify at depth 1 and 2 and the --mtp and --mtp --mtp-depth 2 answers at REDLITE_QWEN4_MTP_CACHE_MIB, default 18432; --long adds 600 and 2545 ids of tests/fixtures/qwen4_long_ids.txt, past the indexer's 2048, the 2545 also in chunks of 1000 and 2048 (dev87), and the depth-2 verify over the 2545)
RL_QWEN4_PROFILE=1|2|3|4 .deps/redmetal/redlite-qwen4 generate ... --metal   # dev86: per-token decode split on stderr (1: CPU parts and GPU busy time; 2: GPU time per stage and weight type, a command buffer per stage; 3 / 4: the same per prefill chunk; add --batch N or the averages include the prompt's single steps)
RL_QWEN4_ATTN=0 / RL_QWEN4_GPU_ROUTED=0 ...   # dev86 A/B: Qwen4 decode attention on the naive kernels / CPU router even when the cache holds every expert (GPU-routed needs it, e.g. --cache-mib 17408 on ISTA IQ3_S)
RL_QWEN4_STATE_SG=0|1 / RL_QWEN4_ROWS_WIDE=0 ...   # dev86/dev87 A/B: Qwen4 DeltaNet recurrence one thread per state row (0) / a SIMD group per row (1) (default 2, dev87: four rows per SIMD group, not bit-identical to 1) / F32 and long Q8_0 decode products on the engine's row kernels (default q4_rows_wide)
RL_QWEN4_GEMM=0 / RL_QWEN4_ATTN_FA=0 / RL_QWEN4_PAR_ROUTER=0 ...   # dev86 A/B: Qwen4 prefill products of 20+ tokens (dev87: RL_QWEN4_GEMM_MIN=N, 32 before) on the batched row kernels (default float32 dequant + MPS GEMM) / prefill attention on the naive kernels (default attn_fa_b2 while every token attends every position) / chunk router on one thread (default GCD threads)
RL_QWEN4_FFN_FUSE=0 ...   # dev86 A/B: Qwen4 decode FFN one dispatch per product (default: router + scalar gate, shared gate + up + SiLU, expert down + sum + hyper-connection write fused; redmetal_topk_down_hc)
RL_QWEN4_MTP_DRAFT_ROWS=0|N ...   # dev87 A/B: the MTP draft's output head over the first 98304 rows while the last 32 ids stay under that (default; two ids past it, or none of <|im_start|>/<|im_end|>/<think>/</think> aside, use the full head), 0 = always the full head, N = always N rows; verify rows and the trunk's head stay full
RL_QWEN4_ATTN_SPLIT=0 ...   # dev87 A/B: a prefill chunk that crosses the indexer's top-k (position 2051) whole over its cell rows (default: its first tokens on attn_fa_b2, the rest on q4_attn_gsplit_gb); the server's default chunk is 2048 (--batch), checkpoints of --state-dir stay on a 512-token grid (but those of an --idle-unload)
RL_QWEN4_GROW=0|N ...   # dev88 opt-in: the Qwen4 Metal state for the whole context at open (default) / grown in steps of N positions (16384 measured, bit-identical; docs/REDLITE_DEV88_MEMORY.md); RL_QWEN4_GROW_LOG=1 prints each grow, RL_QWEN4_GROW_MAX=N and RL_QWEN4_GROW_FAIL=K make one fail (tests); with a small N qwen4_metal_check.sh --long (1024) and qwen4_server_check.py (128, --state 1024) fail unless the state grew
RL_QWEN4_IDX_MM=0 / RL_QWEN4_IDX_M1=0 ...   # dev87 A/B: a prefill chunk's block scores past the indexer's top-k on the scalar q4_idx_score (default q4_idx_score_mm: 32 query rows by 32 blocks on simdgroup matrices) / the same for a decode step, a one-token chunk and the MTP verify rows (default q4_idx_score_m1: one token by 32 blocks; docs/REDLITE_DEV87_INDEXER.md)
.deps/redmetal/redlite-qwen4 metal-parity MODEL --tokens @FILE --state-from P [--mtp | --batch N | --verify]   # dev87: the first P ids through the Metal prefill, its state copied into the CPU reference (rl_qwen4_metal_to_cpu), then the comparison (docs/REDLITE_DEV87_CONTEXT.md; `parity --state-from P --ref DUMP` against a llama.cpp dump made with `logits --prefix-batch 512 --dump-from P`: argmax and KL only mean something there, the strict set check fails after any batched prefix); --tokens takes any number of ids and @FILE; a context above qwen4exp.context_length is refused
RL_QWEN4_LONG_TEST=262100 .deps/redmetal/redlite-qwen4-metal-test   # dev87: the model-free parity from a long position at another position (default 65500)
redlite-qwen4 generate ... --metal --mtp --mtp-pmin1 P / redlite-qwen4-server ... --mtp --mtp-pmin1 P   # dev87 opt-in in the tools (default 0 = off; the launcher passes 0.7 with --mtp-depth 2): a first MTP draft the block gives less than P is not verified, one plain step, the same ids (0.7 at depth 1: Italian +4.1 %, the rest within the spread; with depth 2 at or above depth 1 on eight requests; docs/REDLITE_DEV87_GATE.md); RL_QWEN4_MTP_TRACE=FILE writes p1 p2 rows kept ms per pass at depth 1 and 2, in both tools
RL_QWEN4_KV_F16=1 / --kv f16|f32 (redlite-qwen4-server, redlite-qwen4 generate / metal-parity, redlite serve --qwen4 NAME --native)   # dev87 opt-in: K/V of the Qwen4 Metal state in half (indexer keys stay float32); 262144 with --mtp fits 48 GiB (--context 262144); not parity-exact (qwen4_metal_check.sh --long fails its strict expert-set check with it), state files of one precision are refused by the other (docs/REDLITE_DEV87_KV16.md)
RL_QWEN4_MTP_KV=0 / RL_QWEN4_HOST_SCAN=0 / RL_QWEN4_EX_SPEC=0 ...   # dev87 A/B (docs/REDLITE_DEV87_DECODE.md): the MTP block step after a kept draft whole and waited for (default: K/V and indexer key only, not waited for) / the servers' and the sampler's greedy argmax on the plain loop (default rl_argmax of redlite_native_scan.h) / Qwen4's fused expert kernels general (default: compiled per weight type of a layer, redmetal_topk_pool_specialize; not bit-identical to the general ones)
RL_POOL_NOCACHE=0 / RL_QWEN4_PLE_WARM=0 ...   # dev87 A/B (docs/REDLITE_DEV87_TABLE.md): at full residency Qwen4's expert preload through the page cache (default: past it, redmetal_topk_pool_set_nocache) / no background read of the n-gram table after the preload (default: read once, so new text does not fetch its sixteen rows per token from the SSD)
python3 scripts/dev/page_cache_resident.py FILE...   # dev87: how much of a file is in the page cache (mincore)
RL_QWEN4_GPU_SELECT=0 / RL_QWEN4_ATTN_GATHER=0 / RL_QWEN4_PREFILL_GATHER=0 ...   # dev86 stage 6 A/B: Qwen4 kept blocks past the indexer's top-k chosen on the CPU with a sync per attention layer (default q4_blk_select on the GPU, one command buffer per token, MTP verify past 2048) / decode attention over the kept cells on the naive kernels (default split-K q4_attn_gsplit[_g] + attn_gqa_merge) / prefill chunks past 2048 positions on the naive kernels (default q4_attn_gsplit_gb + q4_attn_gmerge)
.deps/redmetal/redlite-qwen4 tokenize MODEL --text "..." | --file F [--no-special] [--chat]   # dev86: native Qwen4 tokenizer, ids as the oracle prints them
.deps/redmetal/redlite-qwen4 generate MODEL --prompt "..." [--chat] [--metal [--batch N] [--mtp [--mtp-depth 2 [--mtp-pmin P]] | --mtp-measure]] [--max-tokens N] [--cache-mib N]   # dev86: greedy text on the CPU reference (--metal: the Metal path; full residency of ISTA IQ3_S needs --cache-mib 17408; --mtp: depth-1 speculation, the same ids, 18432; --mtp-depth 2: a second draft while the block's probability of each is >= P (0.9), the same ids, opt-in (PLAN section 10; RL_QWEN4_MTP_TRACE=FILE writes p1 p2 rows kept per pass), RL_QWEN4_MTP_FILL=0 steps the block over the prompt one position at a time; --mtp-measure: MTP drafts at depth 1 and 2 counted, never used, 18432)
scripts/dev/qwen4_tokenizer_check.sh MODEL   # dev86: native tokenizer vs llama.cpp at the Qwen4 pin, 71 lines in three modes (REDLITE_QWEN4_PLE=FILE for a build without its part 2)
RL_TOK_HEAP_MIN=N ...   # dev88 A/B (docs/REDLITE_DEV88_TOKENIZER.md): words of N symbols or more are BPE-merged by a heap in O(n log n) (default 64; 2 = every word, a huge value = the scan for every word); the same ids
python3 scripts/dev/tokenizer_bpe_check.py MODEL [--qwen4] [--bin DIR] [--big]   # dev88: the two BPE merge loops give the same ids (CPU only; --qwen4 for a Qwen4 file, else redlite-engine tokenize)
bash scripts/build_qwen4_server.sh   # dev86: redlite-qwen4-server, the OpenAI server core on the Qwen4 Metal runtime (in make native)
.deps/redmetal/redlite-qwen4-server MODEL --ple TABLE [--port P] [--context N] [--cache-mib N] [--mtp [--mtp-depth 2 [--mtp-pmin P]]]   # dev86: Qwen4 template, reasoning_content, tool calls, prefix reuse and a state mark (rewind to the last prompt)
redlite-qwen4-server MODEL ... --state-dir DIR [--state-max-mib N]   # dev87: (a checkpoint above N is not written) chunk-aligned checkpoints of the whole state (50.7 KiB per token with --mtp) at the first user turn and the end of a prompt; the longest match is restored when the live state and the mark do not apply (redlite serve --qwen4 --native --state-dir DIR)
redlite serve --qwen4 NAME --native   # dev86: starts redlite-qwen4-server instead of llama-server (18432 MiB, --mtp and, dev87, --mtp-depth 2 --mtp-pmin1 0.7 and context 131072 on >= 40 GiB; context 65536 below; --engine-args --mtp-depth 1 --mtp-pmin1 0 for one draft and no gate; it pings a streaming client after 10 s of silence while it reads a prompt)
.deps/redmetal/redlite-qwen4 tokenize MODEL --chat-json FILE   # dev86: one OpenAI request body per line -> the ids the server core renders
python3 scripts/dev/qwen4_chat_check.py MODEL [--ple TABLE] [--port P]   # dev86: the server core's Qwen4 template vs llama.cpp's /apply-template, 10 conversations (dev87: our ids detokenize to its text, same control tokens; ids may differ at data spans)
python3 scripts/dev/qwen4_server_check.py MODEL --ple TABLE [--mtp [--mtp-depth 2] [--mtp-pmin1 P]]   # dev86: server greedy == generate --chat --metal, reuse and rewind == cold, tool round trip, SIGINT
python3 scripts/dev/qwen4_server_check.py MODEL --ple TABLE --state [--mtp]   # dev87: --state-dir checks (A, B, A on one server; a restart; a new question on the same system prompt and tools; restored text == cold), docs/REDLITE_DEV87_STATE.md
python3 scripts/dev/qwen4_mtp_depth_bench.py MODEL --ple TABLE --out DIR [--only TEXT] [--bin DIR]   # dev87: MTP depth 1 vs depth 2 in the native server on eight kinds of request (code, prose, Italian, an agent turn, JSON, thinking), alternated servers, same answers required (about 25 minutes)
python3 scripts/dev/qwen4_segment_ids_check.py MODEL   # dev87: the server core's Qwen4 prompt ids vs Qwen's own encoder on three chats (CPU only; request text is never parsed for control tokens, docs/REDLITE_DEV87_SERVER.md)
python3 scripts/dev/qwen4_ctx_mem.py --model MODEL --ple TABLE --context 131072 --tokens 20000 --tag T --out DIR   # dev88: footprint of redlite-qwen4-server over one needle prompt and a second turn, with a guard; run it through scripts/dev/gpu_job.sh (docs/REDLITE_DEV88_MEMORY.md)
scripts/dev/gpu_job.sh CMD ARGS...   # one heavy job at a time on a development Mac: every Metal test, model run and benchmark goes through it; dev88: the lock stays until the job's process group is empty (a process the job moves to its own session is not seen), a TERM to it stops the whole job, takes and releases are logged next to the lock (gpu.lock.log)
scripts/dev/gpu_job.sh ./metal_buffer_probe [MiB]   # dev88: what a shared Metal buffer costs; build command in the first line of scripts/dev/metal_buffer_probe.m
scripts/dev/gpu_job.sh scripts/dev/gpu_clamp.sh [SECONDS] [--json]   # dev88: is the GPU held back by the thermal or the peak-power manager? exit 0 full, 1 held back, 2 cannot tell; bench_m4.sh and xhard_run.sh run it first (REDLITE_ANY_GPU=1 measures anyway)
curl -s localhost:8080/health   # dev88: status, version, model, context, loaded, queued, running (both native servers)
redlite-qwen4-server MODEL ... --idle-unload S   # dev88: the model leaves memory after S seconds without a request and is loaded again for the next; with --state-dir the conversation is kept (docs/REDLITE_DEV88_SERVICE.md)
python3 scripts/dev/qwen4_server_check.py MODEL --ple TABLE --unload [--mtp ...]   # dev88: three idle unload cycles (six model loads, never in a loop), footprint, same answers
python3 scripts/dev/qwen4_server_check.py MODEL --ple TABLE --disconnect [--mtp]   # dev88: a client leaves while its prompt is read, the retry reuses it
bash scripts/dev/sdk_venv.sh   # dev88: .deps/venv-sdk with the pinned openai and anthropic SDKs (downloads them from PyPI)
PYTHONPATH=. .deps/venv-sdk/bin/python -m unittest discover -s tests -p 'test_native_server_sdk.py' -v   # dev88: both SDKs against the server core (fake backend)
redlite serve [--native | --qwen4 [--native]] --api-key-file FILE   # every request but GET /health needs "Authorization: Bearer KEY" (KEY: FILE's first line); required for --qwen4 --native beyond loopback; redlite-server and redlite-qwen4-server take --api-key-file themselves
redlite setup-pi [--qwen4] [--host H] [--api-key-file FILE]   # pi provider; with a key file its apiKey is "!head -n 1 FILE" (the key never enters models.json)
redlite setup-pi [--qwen4] --base-url URL [--api-key-file FILE]   # dev88: pi on another machine, e.g. through Tailscale Serve (docs/REDLITE_DEV86_SUBAGENT.md)
redlite service install [--keep-awake] [--no-api-key] [--dry-run] -- --qwen4 NAME [--native] --api-key-file FILE   # dev88: a LaunchAgent; uninstall, status, restart, logs (never installed on a Mac yet: only dry runs and fakes)
redlite serve --qwen4 [NAME] [--native] [--idle-unload S]   # dev86: a Qwen4 build by path, alias or folder (ista-iq3s, swift-q4, ISTA-IQ3_S); a build without its n-gram table borrows one (--ple); --idle-unload: llama-server --sleep-idle-seconds S, dev88: with --native the server's own; no NAME with --native: the first build on disk, ISTA IQ3_S before the others; a busy port is exit 2 before the engine starts
redlite download qwen4-ista-iq3s | qwen4-ista-iq3xxs | qwen4-swift-iq3s | qwen4-swift-q4 | qwen4-table   # dev86: part 1 of ISTA-DASLab's / Swift's builds, or the n-gram table alone (11.52 GB)
redlite delegate --cwd DIR [--session NAME] [--review N] "TASK"   # dev86: one task for the local Qwen4 through pi; exit 0, 124 time limit, 125 loop, 126 hung tool call, 123 answer cut at the output limit (dev87) (docs/REDLITE_DEV86_SUBAGENT.md)
redlite delegate [--build NAME] [--idle-unload S] ...   # dev86: build and idle unload (dev88: with --native too) of a server delegate starts itself (REDLITE_DELEGATE_BUILD, REDLITE_DELEGATE_IDLE_UNLOAD; default build, never unloads)
redlite delegate --native [--state-dir DIR] [--api-key-file FILE] ...   # dev87: the server delegate starts is redlite-qwen4-server (its default context unless --context; REDLITE_DELEGATE_NATIVE=1); --api-key-file: the path goes to a started server and to pi ("!head -n 1 FILE"), delegate never reads the key and /health is probed without it
redlite doctor   # also the Qwen4 pieces: llama.cpp-qwen4, redlite-qwen4, redlite-qwen4-server, pi, the redlite-worker skill
redlite setup-claude-code [--project DIR]   # dev86: installs the redlite-worker skill (Claude Code plans and reviews, the local Qwen4 writes)
python3 scripts/dev/agent_eval.py --qwen4 --port P --server-log LOG --suite hard|xhard --driver pi|delegate|review|claude [--thinking E] [--energy BIN] --json OUT   # dev86: agent suites against redlite serve --qwen4
python3 scripts/dev/agent_tasks_xhard.py --selftest   # dev86: every xhard fixture fails its hidden check, every reference solution passes it
python3 scripts/dev/xhard_report.py xhard_NAME_EFFORT_DRIVER_rRUN.json ...   # dev86: Markdown tables of xhard runs (summary and per task)
scripts/dev/xhard_run.sh native|llama RUN [serve args]   # dev88: the ten xhard tasks with the worker, run through $GPU; files under $REDLITE_EVAL_OUT (.deps/eval)
python3 scripts/dev/agent_eval.py --qwen4 --driver claude --supervisor-model ID --supervisor-effort E --claude-config DIR --keep DIR [--resume] ...   # dev88: isolated planner; exit 75 on a usage limit
python3 scripts/dev/agent_eval.py --driver alone --supervisor-model ID --supervisor-effort E --claude-config DIR --keep DIR --server-log /dev/null ...   # dev88: the planner without the worker
scripts/release.sh check|build|publish X.Y.Z   # dev88: a release, checked first; build runs a Metal self-test (GPU job lock); publish only prints without --yes (--notes FILE)
gh workflow run bottle.yml -f version=X.Y.Z   # dev88: Homebrew bottle, a dry run; -f dry_run=false publishes (owner, every release)
make bootstrap                  # clone+build the pinned llama.cpp and oversized-moe-runtime into .deps/ (Apple Silicon only, slow)
```

Python tests never need a model file or Metal; they use synthetic fixtures and fake pools.
`make native` also runs model-free C tests (`redlite-native selftest`, the
`*-offline-test` binaries, `redlite-gguf-fuzz`). Any change to the GGUF readers must
keep `make sanitize` clean; the fuzz's invariants (seeds accepted, truncations
rejected, accepted mutants mappable) are the readers' contract. On Linux it builds only the portable subset and the
Metal-only `build_*.sh` scripts exit 0 with a skip message.

Real-model parity tools all follow the same shape and only work on macOS with the GGUF present:

```bash
.deps/redmetal/redlite-generate MODEL --prompt "..." --max-tokens 64 --cache-mib 4096 --stats   # native end-to-end generation (4 GiB cache is the recommended default on 24 GiB)
.deps/redmetal/redlite-engine parity MODEL --tokens 9707,11,1879 --cache-mib 1024 --context 64  # 48-layer CPU-vs-Metal multi-token parity
.deps/redmetal/redlite-engine parity MODEL --tokens 9707,11,1879 --cache-mib 22528 --repeat 2   # dev21 GPU-routed decode (warm/preloaded cache) vs CPU oracle; needs >= 40 GiB
.deps/redmetal/redlite-generate MODEL --prompt "..." --cache-mib 22528 --stats   # full residency: every expert preloaded, GPU-routed tokens (RL_ENGINE_SPECULATIVE=0 / RL_ENGINE_PRELOAD=0 disable)
.deps/redmetal/redlite-engine tokenize MODEL --text "..." --chat
.deps/redmetal/redlite-engine prefill MODEL --tokens 9707,11,1879 --batch 8 [--cpu]            # dev20 batched prefill vs token-by-token Metal (and CPU oracle)
.deps/redmetal/redlite-generate MODEL --prompt "..." --batch 512   # prompt chunk size for the batched prefill (default 512; 1 = token by token)
RL_ENGINE_PROFILE=1 .deps/redmetal/redlite-generate ...   # per-stage GPU time profile (disables the GPU-routed path; commits every stage)
scripts/dev/bench_m4.sh MODEL [--reps N] [--only decode22|decode4|prefill] [--cool S]   # median decode/prefill tok/s on this Mac (use --cool 90 for prefill: back-to-back runs throttle the GPU)
scripts/dev/quick_parity.sh MODEL [--long --batch N]   # parity gate for kernel/path changes (engine parity, gpu_routed, logits and greedy vs llama.cpp)
RL_ENGINE_ROWS2=0 ...   # dev22 A/B: decode GEMV back to the dev18 block kernels
RL_ENGINE_PREFETCH=0 ...   # dev23/dev24 A/B: no pre-gated expert prefetch (synchronous decode and batched prefill)
RL_ENGINE_ATTN_SPLIT=0 ...   # dev26 A/B: decode attention back to the single-threadgroup kernel (split-K is used above 256 positions)
RL_ENGINE_CONCURRENT=0 ...   # dev38 A/B: serial decode encoders (default: concurrent, barriers only between dependent dispatches)
RL_ENGINE_FUSE_TAIL=0 ...   # dev39 A/B: separate expert sum / scale_add / copy dispatches in GPU-routed decode
.deps/redmetal/redlite-server MODEL --state-dir DIR   # dev43: chunk-aligned prompt-prefix state checkpoints on disk (also redlite-generate)
python3 scripts/dev/server_check.py MODEL --state-restart   # dev43: restart restores the stored prefix, identical greedy (regress server.state_restart)
RL_ROUTE_CACHE_BIAS=0.5 RL_POOL_NOCACHE=1 ...   # dev46 opt-in: cache-aware routing (changes outputs), F_NOCACHE expert reads
.deps/redmetal/redlite-engine perplexity MODEL --tokens IDS --context 512   # dev46: perplexity of the engine itself (runtime options apply)
.deps/redmetal/redlite-generate MODEL --mtp models/Qwen3-Next-80B-A3B-Instruct-MTP-ONLY-Q8_0.gguf --cache-mib full --prompt "..."   # dev45: MTP speculation (exact; regress generate.mtp_greedy)
.deps/redmetal/redlite-generate MODEL --mtp FILE --mtp-measure --prompt "..."   # dev45: draft acceptance only (RL_MTP_H=pre, RL_MTP_POS, RL_MTP_PROMPT=0)
python3 scripts/dev/api_compare.py compare MODEL --cache-mib full   # dev48: greedy answers vs Qwen's own API (stored reference; `fetch` needs ~/.config/redlite/dashscope_key)
scripts/dev/small_mac_ab.sh MODEL [default uniform bias05 nocache noprefetch]   # dev46: 4 GiB cache A/B for 24 GiB Macs
.deps/redmetal/redlite-engine kernel-selftest   # model-free Metal check of the decode kernels (GEMV, guard, copy, rl_route, attention) vs the CPU reference
scripts/dev/long_positions.sh MODEL [--no-bench | --bench-only]   # parity vs llama.cpp and throughput at 4096/8192 positions
scripts/dev/sanitize_chat.sh MODEL   # ASan+UBSan redlite-generate on a real chat turn (regress check generate.sanitize)
.deps/redmetal/redlite-generate MODEL --prompt "..." --json   # machine-readable stats on stderr; Ctrl-C stops the answer (exit 130)
.deps/redmetal/redlite-server MODEL --port 8080 --cache-mib 4096   # OpenAI /v1/chat/completions (SSE) and Anthropic /v1/messages; `redlite serve --native MODEL` launches it
python3 scripts/dev/server_check.py MODEL   # server greedy stream == redlite-generate greedy text, clean SIGINT
bash scripts/dev/build_ref_sampler.sh && python3 scripts/dev/compare_sampler.py   # sampler distribution vs the pinned llama.cpp chain (needs only libllama, no model; macOS or Linux)
.deps/redmetal/redlite-decoder-stack parity models/Qwen_Qwen3-Next-80B-A3B-Instruct-IQ2_XXS.gguf --position 7 --top-k 10 --cache-mib 256
.deps/redmetal/redlite-attention-block parity MODEL --layer 3 --position 7 --top-k 10 --cache-mib 256
.deps/redmetal/redlite-deltanet-layer  parity MODEL --layer 0
.deps/redmetal/redlite-ffn             parity MODEL --layer 0 --top-k 10 --rows 8 --cache-mib 256
.deps/redmetal/redlite-layer-audit     MODEL --tensors
```

Hosted CI is `.github/workflows/ci.yml` (removed on 2026-10-03, restored when the repository went public): a Linux
job (portable native subset, sanitizers, tests, ruff) and a macOS job that runs `scripts/dev/local_ci.sh`. Before every
merge run `scripts/dev/local_ci.sh` (ruff, compileall, `make native` and `make sanitize` with warnings as
failures, `make test`; macOS or Linux), plus the model checks below for native changes. The hosted CI runs pushes only
on `main`; a macOS job dropped with 'not acquired by Runner' is rerun, not fixed. The macOS job takes 50 to 58
minutes of its 90 (2026-12-26): one that GitHub shows as cancelled inside a step ran out of time, a rerun does not
help. On a pull request it runs the Qwen4 Metal test once, not three times (`REDLITE_QWEN4_METAL_RUNS=default`, read
by `scripts/build_qwen4_metal.sh`); a push to `main` and a local build run all three.
`scripts/package_release.sh` builds the arm64 release tarball (Qwen3 and Qwen4 binaries, the launcher, the
`redlite-worker` skill under `python/integrations`; `-mcpu=apple-m1`,
`REDLITE_MCPU` / `REDLITE_BUILD_OUT` select the CPU and the output directory of the
build scripts). `scripts/dev/bench_m4.sh MODEL --only llama` measures the pinned llama.cpp
on the same ids as the native benchmark (`redlite-ref-llama MODEL bench`).

The full list of invocations that constitute "field validation" is the step list in
`.github/workflows/mac-m4-field-validation.yml` (manual trigger only, any self-hosted Apple Silicon runner, reads
`REDLITE_MODEL_PATH`; it was written for the M4 Pro 24 GiB runner, which is gone since 2026-12-20, so it runs only
once a runner is registered again). When you add a new native stage, add its parity step there.

`REDLITE_SDK` (dev47) selects the SDK for every `xcrun --sdk` build (default `macosx`). It was needed on the M4 Pro,
whose Command Line Tools shipped a MacOSX27 SDK their linker could not read (builds there used
`REDLITE_SDK=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk`); use it on any Mac with the same mismatch.
Environment variables: `REDLITE_REDMETAL_LIB` overrides the dylib path for the Python
bridge; `REDLITE_QWEN4_LLAMA_SERVER` points `redlite serve --qwen4` at a llama-server built at the Qwen4 pin outside
the checkout (an installed copy; the native tools are found in `.deps/redmetal`, then on PATH); `REDLITE_JOBS` sets bootstrap build parallelism; `REDLITE_LLAMA_DIR` points
`regress_m4.sh` and `scripts/dev/build_ref_llama.sh` at a bootstrapped llama.cpp checkout
outside `.deps/` (the M4 workflow reads it from a repository variable of the same name,
because the runner's workspace checkout is cleaned and never contains `.deps/llama.cpp`).
The tokenizer oracle corpus is `tests/fixtures/tokenizer_corpus.txt` (one input per line,
`\n` `\t` `\\` escapes) and the long-context oracle prompt is the frozen
`tests/fixtures/long_context_prompt.txt`; do not regenerate the latter casually, its known
router near-tie at position 1035 is documented in `docs/REDLITE_DEV18_ENGINE.md`.

## Architecture

### Three layers, from stable to experimental

1. **Python control plane** (`redlite/cli.py`, `hardware.py`, `planner.py`, `runner.py`,
   `telemetry.py`, `benchmark.py`, `model_catalog.py`). `plan_for()` measures the real
   GGUF byte size, subtracts a conservative macOS/runtime/context reserve
   (formula in `docs/MEMORY.md`), and chooses `metal-resident` (llama.cpp `-ngl 999`,
   q8 KV cache, no mlock) or `ssd-cpu` (oversized-moe-runtime, mmap + bounded expert
   residency). Resident fits are graded `SAFE / TIGHT / CRITICAL / UNSAFE` by headroom;
   the field-validated M4 Pro 24 GiB + ~18 GiB model profile is special-cased to
   default to 4K context, everything else tight stays at 2K. `runner.py` builds the
   engine command lines; `--dry-run` prints them. Engine args after the redlite args
   are passed through as a remainder.

2. **Python streaming oracle** (`expert_map.py`, `expert_store.py`, `expert_cache.py`,
   `streaming.py`, `quant_*.py`, `iq2_reference.py`, `redmetal*.py`; CLIs
   `redlite-stream`, `redlite-ffn`, `redlite-topk`). A dependency-free GGUF parser,
   per-expert byte-range mapping inside the merged `blk.N.ffn_{gate,up,down}_exps.weight`
   tensors, a hard-bounded LRU of expert slots, CPU reference row-dots for IQ2_XS/IQ1_M,
   and `ctypes` bindings to `libredmetal.dylib`. This was the dev1–dev8 path and remains
   the known-good numerical oracle; it is frozen, not extended.

3. **Standalone native runtime** (`native/`, dev9 onward). Pure C11 plus Objective-C
   Metal, no Python. Each milestone adds one graph stage with an independent CPU
   reference, a Metal implementation, and a `parity` CLI that runs both in one process
   and reports max abs/rel error, SSD bytes read during GPU compute (must be zero after
   residency), and per-substage timings.

4. **Persistent engine** (dev18: `redlite_native_engine*.{h,c}`, `redmetal_engine.m`,
   dev20 batched prefill: `redmetal_engine_prefill.m` + `redmetal_engine_private.h`,
   dev21 GPU-routed decode: `rl_route` kernel + residency table in the pool; dev23 per-layer early-out (`step_routed`,
   flag at buffer index 30 of every decode kernel) and pre-gated prefetch in `rl_metal_engine_step_sync`;
   dev24 prefill prefetch thread + parallel router selection in `redmetal_engine_prefill.m`; dev26 split-K decode
   attention (`attn_gqa_split`/`attn_gqa_merge`, above 256 positions) and the model-free `redmetal_engine_selftest.m`;
   `redlite_native_tokenizer.[ch]`, `redlite_native_sampler.[ch]`,
   `redlite_native_generate_cli.c`). `rl_engine` owns the mmap'd GGUF
   (`redlite_native_gguf_dir.[ch]`), the audited per-layer tensor table and two
   independent stateful backends: a CPU oracle (double-precision row dots, float32 state) and the Metal backend.
   Dense weights are wrapped in place from the mmap; routed experts go through the
   top-k LRU pool with one GPU sync per layer (prepare/encode/release API). The stage
   CLIs stay as regression tools; the engine reuses their kernel arithmetic.

5. **Native HTTP server** (dev25: `redlite_native_server.[ch]` portable HTTP/SSE/JSON core
   behind `rl_server_backend`; `redlite_native_server_cli.c` binds it to `rl_engine`,
   `redlite_native_server_fake.c` to a deterministic echo backend used by
   `tests/test_native_server.py`). Protocol changes are tested against the fake backend;
   the real-model check is `server.stream_greedy` in `regress_m4.sh`. dev29: FIFO queue with one
   worker thread (`/health` is answered by the connection's reader since dev88, not behind the queue), `stop` sequences
   (`rl_stop_scan`), and state reuse across requests only when the new prompt ids extend the
   held ids exactly (`rl_prefix_reuse`; `server.reuse_greedy` checks warm == cold greedy). dev87: the same core also
   serves `POST /v1/messages` (Anthropic) on both native servers (`docs/REDLITE_DEV87_SERVER.md`). dev88
   (`docs/REDLITE_DEV88_CLIENTS.md`): `POST /v1/messages/count_tokens` runs on its own threads (`start_count`, at most
   two; a rendered prompt over 8 bytes per context token, and over 1 MiB, is a 413 before it is tokenized), so `rl_server_backend.count_tokens` is called beside `generate` and beside itself: only the renderer and the
   tokenizer, no state, no shared buffer. `sink_emit` asks every 250 ms whether the client is still there, also while
   nothing is written; the Qwen4 prefill stops at the next chunk when an empty emit returns 0 and keeps the ids read
   (`partial`). Threads: the accepting thread only accepts and pings the queue and must never wait on a client; a detached
   reader per connection (at most `readers`, 8, on an 8 MiB stack; the next waits in the listen backlog, after
   `reader_wait_ms` a fixed 503) reads, parses and answers or queues
   it (`handle_connection`); the worker generates; up to two count threads tokenize. Anything a reader reaches is under
   `q->mu` (or the refusal log's own mutex), constant after start, or per call; shutdown waits for the readers before
   anything is destroyed. A read there goes through `recv_by` with a deadline (`header_ms`; a body must keep
   arriving at 16 KiB/s and may fall behind by `body_grace_ms`; `drain_nokey_ms`, `drain_ms`), and a GET body is not read. A body holds at most
   `RL_JSON_MAX_VALUES` JSON values (`json_values`, before any parse). The fake has `--write-timeout`, `--readers`,
   `--reader-wait-ms`, `--no-count-tokens`, `REDLITE_FAKE_COUNT_MS` and `REDLITE_FAKE_DEADLINES_MS`.
   Idle unload (`docs/REDLITE_DEV88_SERVICE.md`): `rl_server_bind` takes the port before the model loads and hands it to
   `rl_server_run` as `cfg.listen_fd`; what can be refused without the model is checked before the load. With
   `idle_unload_s` the worker thread, and only it, calls `rl_server_backend.unload` and `.load`, never beside `generate`;
   `count_tokens` must work while unloaded, and `/health` says `"loaded"`.

6. **Qwen4 (dev86).** `redlite/worker.py` is the sub-agent layer behind `redlite delegate`: it runs the pi coding
   agent against `redlite serve --qwen4` (llama.cpp; 0.11.0: `--native` starts the native server), watches
   pi's event stream (loop guard, tool-call timeout, retries), keeps the event logs and writes the report a planner
   reads; it never talks to the model itself. dev88: it starts at most one server per port (a lock file), refuses a port
   that serves another model, and stops pi and a server still loading when it is interrupted. Its
   tests use fake pi scripts (`tests/test_worker.py`). The native files are `redlite_native_qwen4.[ch]` (CPU
   reference of the whole graph, the oracle), `redmetal_qwen4.m` (Metal decode and prefill behind `rl_qwen4`,
   its own queue: it must attach the expert pool's slab residency set, as `redmetal_engine.m` does; real-model parity
   on two files over short prompts; on ISTA IQ3_S also past 2048 positions, on the first 10,000 ids of a second text
   and from positions 65,500 and 131,000), `redlite_native_qwen4_private.h`, `redlite_native_qwen4_cli.c` (`redlite-qwen4`),
   `redlite_native_qwen4_fixture.[ch]` (the synthetic `qwen4exp` GGUF shared by `redlite_native_qwen4_offline_test.c`
   and `redlite_native_qwen4_metal_test.c`); `scripts/qwen4_metal_sources.sh` lists the Metal sources.
   `redlite_native_qwen4_server_cli.c` (`redlite-qwen4-server`) binds the shared server core to it; the core renders
   Qwen4's template itself (`RL_TOOLS_QWEN4`, picked from the GGUF template), so a change there must keep
   `tests/test_native_server*.py` green and Qwen3's rendering unchanged.

### Native source conventions

File prefixes tell you what a file is:

- `redlite_native_<stage>.h/.c` — portable C: API + CPU reference implementation.
- `redmetal_<stage>.m` — Objective-C Metal kernels/pipelines for that stage (kernel
  source is embedded as strings inside the `.m` files).
- `redlite_native_<stage>_cli.c` — the standalone `parity`/audit executable.
- `redlite_native_<stage>_runtime.c` — reusable entry points extracted from a CLI so
  higher stages can compose it (see `redlite_native_decoder_block.h`,
  `redlite_native_decoder_stack.h`).
- `redlite_native_*_offline_test.c` — model-free tests that write a synthetic GGUF v3
  fixture in C and exercise the real parser/map/LRU code.

Stage dependency order (each builds on the ones before it):
`gguf` (parser) → `model` (expert map, layer info) → `cache` (two-phase prepare/load/commit LRU)
→ `tables` (embedded IQ2_XS/IQ1_S/IQ1_M codebooks, derived from pinned llama.cpp; see `NOTICE.md`)
→ `reference` (CPU quant row-dot and expert FFN) → `metal` + `redmetal_topk.m` (resident top-k expert executor)
→ `router` / `router_exec` (F32 router, softmax, top-10, renorm) → `shared` / `shared_exec` / `iq2_xxs` (shared expert branch)
→ `deltanet_proj` / `deltanet_prestate` / `deltanet_state` / `deltanet_tail` / `deltanet_layer` (Gated DeltaNet)
→ `attention_proj` / attention (GQA + RoPE + KV cache) → `block_ops` (residual, RMSNorm)
→ `recurrent_block_runtime` / `attention_block_runtime` (complete decoder blocks)
→ `layer_map` (audits the GGUF to classify each layer) → `decoder_stack` (48-layer trunk).

**There is no CMake for `native/`.** Every executable is a single `xcrun clang`
invocation in its own `scripts/build_<tool>.sh` that lists the `.c`/`.m` sources
explicitly. Adding a source file means adding it to every build script whose tool links
it, and adding a new tool means a new script plus a line in the `native` target of the
`Makefile`. Flags are `-std=c11 -Wall -Wextra -Wpedantic` with `-mcpu=native` and
`-fobjc-arc`; keep new code warning-clean under those.

`redmetal_topk.m` is shared between `libredmetal.dylib` (Python bridge) and the native
executables, so ABI-visible changes there affect both layers.

### Model facts the code depends on

- 48 layers, hidden 2048; 36 Gated DeltaNet ("recurrent") blocks and 12 full-attention
  blocks at layers `3,7,11,...,47`. The layer map is **audited from tensor names**, never
  assumed from the 3:1 interval.
- 512 routed experts, top-10, selected weights renormalized (`norm_w=true`), no extra
  expert scale. Router is F32 `(2048, 512)` per layer.
- Routed expert quant types in the target GGUF are mixed: layers 0–5 and 43–47 are
  IQ2_XS, layers 6–42 are IQ1_M. Dispatch is by the tensor's actual GGML type.
- dev31: the second supported file is Bartowski's `…-IQ3_XXS.gguf` (31.7 GB): experts
  gate/up IQ3_XXS, down IQ3_S or IQ3_XXS per layer (the expert layout carries `down_type`;
  Metal kernels get a type word, gate/up in bits 0–7, down in 8–15), dense IQ3_XXS / IQ2_S /
  IQ4_XS / Q8_0 / Q6_K, IQ3_S embedding. `redlite_native_iq3.[ch]` decodes them bit-identically
  to ggml (`scripts/dev/dequant_check.sh`). dev37: the expert pool has one slot size class per distinct
  4 KiB-aligned layer triplet size, the same slot count per layer (`RL_POOL_CLASSES=0` = old uniform slots);
  full-residency cache = 512 × the sum of the layers' slot sizes (`--cache-mib full`: 17316 MiB IQ2_XXS,
  28800 MiB IQ3_XXS; uniform slots needed 21312 / 29376). Expert cache policy studies:
  `RL_ROUTE_TRACE=file redlite-generate ...` + `scripts/dev/cache_policy_sim.py`.
  `regress_m4.sh MODEL` works on both; dumps of a non-reference file go to `.deps/regress-<name>`.
- DeltaNet pairs value head `h` with key head `h / (H_v / H_k)` (repeat-interleave,
  as in llama.cpp); `h % H_k` is wrong and was fixed in dev18.
- Token embedding is Q2_K, the LM head is an untied Q5_K `output.weight`; tokenizer
  is gpt2/qwen2 BPE with `<|im_end|>` (151645) as EOS and no BOS.
- Shared expert: `down(SiLU(gate(x)) * up(x)) * sigmoid(ffn_gate_inp_shexp(x))`, added
  to the routed output.
- Pinned llama.cpp (commit in `third_party/README.md` and `scripts/bootstrap_macos.sh`)
  is the semantic reference for all of the above. If you change a pin, update both
  places and re-run field validation before calling anything validated.

## Working conventions

- **The pinned llama.cpp is an oracle only.** `scripts/dev/ref_llama/` dumps
  activations/logits/greedy tokens for comparison; it must never be linked into a
  runtime binary, and Python stays development-only. The parity oracle must run on Metal: llama.cpp's CPU backend
  quantizes the activations and differs by the order of 1e-2 (dev86, `docs/WHAT_DID_NOT_WORK.md`).
- **Honesty about validation is a project rule.** Docs and CHANGELOG distinguish
  "implemented", "synthetically tested", and "field-validated" **naming the machine**:
  the dev18 record and the 24 GiB memory policy come from an Apple M4 Pro / 24 GiB;
  since 2026-09-08 the local test machine is an Apple M4 Max / 48 GiB (`redlite doctor`
  prints which one you are on). The M4 Pro is no longer available since 2026-12-20: its
  numbers stay as dated field observations naming it, nothing new can be measured on
  24 GiB until another such Mac is, and a 24 GiB claim needs a run on one. Never
  attribute a number to the M4 Pro unless it was measured there, and prefer running
  `scripts/regress_m4.sh` locally over the GitHub workflows. Do not
  describe a stage as validated, or claim GPU expert streaming / throughput, unless a
  real-model parity run on Apple Silicon has passed. Elapsed times from parity tools are
  not benchmarks.
- Each milestone (`dev15e`, `dev16`, `dev17`, …) gets a `docs/REDLITE_DEVnn_*.md` with
  a "Scope boundary" section, a CHANGELOG entry, and commits prefixed like
  `dev17:` / `feat(native):` / `ci:` / `docs:`.
- Every attempt that is reverted (no gain, slower, parity failure), every trap and every
  unreached target also goes into `docs/WHAT_DID_NOT_WORK.md` with its measurement.
- A top-k router ID divergence between CPU and Metal is always a hard failure; small
  float drift is compared cumulatively across the stack, not per substage.
- User-facing results live in `docs/FINDINGS.md` and the README's "Measured performance", with SVG charts
  in `docs/img/` drawn by `scripts/dev/make_charts.py` from `benchmarks/charts.json` (each chart names its
  source records). When a milestone measures something a chart or those pages show, add the row, rerun the
  script and update the text in the same PR; `tests/test_charts.py` fails on a stale chart.
- Benchmarks and field observations are recorded as JSON in `benchmarks/` and
  `configs/mac-m4pro-24gb-observed.json`; keep GiB (binary) in Red Lite output even
  though model hosts quote decimal GB.
