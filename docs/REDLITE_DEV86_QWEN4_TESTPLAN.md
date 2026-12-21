# Red Lite dev86: Qwen4, state and test plan (2026-12-12, state updated 2026-12-20)

The working list for the Qwen4 work: where it stands, every test still to run, what to try, and what could be
integrated afterwards. Nothing below the "State" section has been run unless a line says so. Background, numbers
and the port's stages are in [REDLITE_DEV86_QWEN4_PLAN.md](REDLITE_DEV86_QWEN4_PLAN.md).

Goal, in the user's words: a local coding model good enough to hand long tasks overnight, with reasoning, at least
262K of context, ready for pi, Hermes and other agents; at equal time and memory, run something stronger than
what a generic runner allows (a better file on 24 GiB, a still better one on 48 GiB). Integrated in Red Lite, with
no dependency on third-party engines.

## 1. State

Branch `dev86/qwen4`, merged into `main` with PR 87 on 2026-12-20. `make test` passed (156 tests at the time);
`scripts/dev/local_ci.sh` passed on ea4cc85 and again on 3eed559 (2026-12-20, M4 Max; the commit after it changes only this line); the Qwen3-Next regression (A1) passed on e96fad1 (M4 Max 48 GiB).

| Piece | State | Checked how |
|---|---|---|
| `redlite serve --qwen4` (llama.cpp 3a4d304 behind the launcher), `redlite download qwen4*`, `redlite setup-pi --qwen4` | usable today | M4 Max 48 GiB: 106 tok/s with MTP, 880 to 915 tok/s prompt, 3 of 3 needles at 251K, hard agent suite 12 of 12 |
| `redlite serve --qwen4 NAME`, ISTA-DASLab and Swift builds in the catalog, a borrowed n-gram table (`--ple`) | usable today | M4 Max: the four builds served and measured ([REDLITE_DEV86_SUBAGENT.md](REDLITE_DEV86_SUBAGENT.md), section 3) |
| `redlite delegate` (sub-agent through pi: loop guard, tool-call timeout, retries, `--review`), `redlite setup-claude-code` | implemented | used by the evaluation runs on the M4 Max, among them the xhard suite twice on five builds (100 tasks) and four times on Swift IQ3_S with other efforts, `--retries 1` and one self-review round (40 tasks), and six more times at `low` on four builds (60 tasks); the guards and retries with fake pi scripts only (`tests/test_worker.py`): no real run has stopped a task with `--retries 1` |
| `redlite serve --qwen4 --idle-unload SECONDS` (llama-server `--sleep-idle-seconds`) | implemented | command line by `tests/test_qwen4.py`; the llama-server option itself on the M4 Max through `--engine-args` (45 s): resident set 21.04 and 23.84 GiB to 0.38 GiB, next request 1.5 and 1.92 s with the files cached, GPU 0.0 W loaded and asleep ([REDLITE_DEV86_SUBAGENT.md](REDLITE_DEV86_SUBAGENT.md), section 9) |
| `redlite-qwen4`: CPU reference of the whole graph (about 2.6 tok/s, an oracle) | done | against llama.cpp on Metal on the M4 Max: UD-Q4_K_XL short and 2200-token checks; short checks (48 and 60 tokens, two greedy continuations) on UD-IQ3_XXS, UD-Q6_K_XL, ISTA-DASLab's IQ3_S and IQ3_XXS and Swift's IQ3_S, the last three with unsloth's n-gram table |
| GGUF reader: `qwen4exp.*`, integer metadata arrays, IQ4_NL, BF16, split part 2 | done | offline test, fuzz, `make sanitize` |
| Routed-expert decoder: Q5_K, Q6_K and IQ2_XXS on CPU and Metal; IQ2_XS and IQ1_M rows in the CPU quant reference | done, model-free | bit-identical to the dense dequantizers; Metal executor on 26 type pairs, 2.68e-7 |
| Metal decode of Qwen4 (`native/redmetal_qwen4.m`, H1, H2 in part) | implemented; real-model parity on two files, short, and on ISTA IQ3_S past 2048 positions | synthetic 16-layer GGUF with 4 residual streams, 40 tokens: router ids and kept blocks equal, logits 2.25e-5. Real model, M4 Max, cache 4096 MiB, 2026-12-19: 24 tokens against the CPU reference on ISTA-DASLab IQ3_S (worst layer 1.59e-6, logits 1.4e-5) and UD-Q4_K_XL (1.46e-6, 1.0e-5), router sets equal, plus the decoded tokens after each prefill run below. ISTA IQ3_S, cache 17408 MiB: 2545 prompt ids then 6 decoded, block choice from position 2051 (125 of 637 blocks dropped at the end), every set equal, logits 1.1e-4 (`qwen4_metal_check.sh --long`). Decode on ISTA IQ3_S with a 17408 MiB cache, one 1546-token prompt, medians of three runs: 32.75 tok/s, 46.64 with the engine's decode attention, 62.56 GPU-routed, 69.27 after the second round on the kernels (DeltaNet recurrence a SIMD group per row, F32 / long Q8_0 products a threadgroup per row; prompt 118.8); an independent rerun at 3e86de5 on 2026-12-20 (charger reading 70 W, battery 60 to 67 %): `--long` check all seven OK, decode 60.12 (first run, cold), 70.53, 68.87, prompt 101.75, 119.35, 119.35, the same text in all three (llama.cpp: 110.7 with MTP; 75.1 without on UD-Q4_K_XL). Third round, 2026-12-20 (battery 80 %, 100 W): decode FFN in five dispatches fewer per layer, 69.02 -> 70.62 in six alternated pairs; kept code f343f67: ISTA IQ3_S 70.86 tok/s, UD-Q4_K_XL with every expert resident (22528 MiB) 64.33; llama.cpp on ISTA IQ3_S the same hour 77.8 without MTP, 105.2 with (code). Stage 6, 2026-12-20 (battery 80 to 73 %, 100 W, 18432 MiB): block choice past the top-k on the GPU and split-K attention over the kept cells, decode at a 20K-token prompt 33.5 -> 67.2 tok/s (30.2 -> 77.7 with `--mtp`), at 6K 35.4 -> 66.6 (32.0 -> 78.0), prompt at 20K 345 -> 733 tok/s (prefill chunks on split-K too), medians of three alternated runs; `--long` check all OK, CPU against Metal over 4200 prompt ids in chunks of 512 and 48 decoded tokens at positions 4200 to 4247, every set equal, logits within 8.1e-04, MTP verify over 2545 ids bit-identical (PLAN, section 9) |
| Metal open check without the GPU (`rl_qwen4_metal_check`, in `redlite-qwen4 audit` on macOS) | done, tensor directories only | ISTA-DASLab IQ3_S: OK, 241 MiB of float32 copies (BF16); UD-Q4_K_XL: OK, 130 MiB; every expert type pair of both has a decoder and runs in the model-free Metal test (M4 Max). Says nothing about the numbers on a real model |
| Tokenizer (`qwen4` pre-tokenizer), `redlite-qwen4 tokenize` / `generate` (H7, tokenizer part) | done | 71 lines in three modes identical to llama.cpp on UD-Q4_K_XL and ISTA IQ3_XXS (M4 Max) |
| Batched Metal prefill of Qwen4 (`rl_qwen4_metal_prefill`, H5 in part) | implemented; real-model parity on two files, short | synthetic GGUF, chunks of 1 to 40 tokens and a fresh backend whose plans span new slabs: 3.8e-5. Real model, M4 Max, cache 4096 MiB: 60 chat ids in chunks of 16, 24 ids in chunks of 5, 60 in one chunk, each then decoding, on ISTA IQ3_S and UD-Q4_K_XL: worst layer 7.4e-6, logits 5.2e-5, every set equal, a 40-token chat answer identical to the CPU's. Prompt 103.4 tok/s on 1546 tokens of ISTA IQ3_S (llama.cpp: 1101.7 on 3440). The first run failed from the second chunk on: expert slabs not resident (WHAT_DID_NOT_WORK), fixed. Third round, 2026-12-20: MPS GEMM for the products, tiled `attn_fa_b2`, the router on GCD threads: prompt 117.7 -> 651.9 -> 754.1 -> 838.3 tok/s in alternated runs; kept code 849.3 on ISTA IQ3_S, 586.6 on UD-Q4_K_XL (1546 tokens; llama.cpp on ISTA IQ3_S: 1192.9 on 3440 without MTP) |
| MTP block (`blk.40`) on the CPU and on Metal, and depth-1 speculation (H6 in part): `rl_qwen4_cpu_mtp_step`, `rl_qwen4_metal_mtp_step`, `rl_qwen4_metal_verify2`, `rl_qwen4_metal_reject_last`, `metal-parity --mtp` / `--verify`, `generate --mtp-measure` / `--mtp` | implemented; real-model parity on two files, short; speculation bit-identical on ISTA IQ3_S, every expert resident | M4 Max, 2026-12-20. CPU against llama.cpp: UD-Q4_K_XL 48 and 60 ids, MTP argmax and expert sets equal, logits 5.3e-05; ISTA IQ3_S the same from llama.cpp's `eh_proj` output (its Q4_K product is not float32-exact). Metal against the CPU: ISTA IQ3_S 56 positions (18432 MiB, GPU-routed) and 68 (4096 MiB), UD-Q4_K_XL 56 (4096 MiB), logits 4.5e-05, every set equal. Verify pass against single steps on ISTA IQ3_S, 18432 MiB: 60 and 2200 ids (1230 passes, 410 taken back), every row bit-identical. `--mtp`, three alternated runs, ids equal without it: 80.93 against 70.27 tok/s (speed prompt), 80.10 / 69.92 (code, 88.7 % of drafts kept), 73.41 / 70.03 (prose, 70.9 %); after the argmax change (ef19f98) 85.67 / 72.32, 84.49 / 72.71, 77.50 / 72.52; the block over the prompt in chunks (de6acc7): prompt with `--mtp` 540 -> 819 tok/s; llama.cpp depth 2: 105.2 / 86.4 |
| MTP speculation at depth 2 (H6 in part): `rl_qwen4_metal_verify` (two or three rows), `rl_qwen4_metal_take_back`, `rl_qwen4_metal_state_hash`, `metal-parity --verify --mtp-depth 2`, `generate --mtp --mtp-depth 2 [--mtp-pmin P]`, `redlite-qwen4-server --mtp --mtp-depth 2` | implemented, opt-in; bit-identical on ISTA IQ3_S, every expert resident; not the default (no clear gain) | M4 Max, 2026-12-21, 18432 MiB. The model-free Metal test (`make native`) on two fixtures: 19 passes each, three, two and one rows kept, every row and every state hash after a take-back equal to single steps. Verify against single Metal steps: 60 chat ids (29 passes, 19 take-backs) and 2545 ids past 2048 (1272 passes, 424 each keeping three, two and one rows, 848 take-backs), every row and every state bit-identical (`qwen4_metal_check.sh --long`, every line OK, at ee498f0). `--mtp --mtp-depth 2` writes the Metal decode's text in the check and in 12 speed runs. `qwen4_server_check.py --mtp --mtp-depth 2` and `--mtp-depth 1` YES. UD-Q4_K_XL (23552 MiB): the 60-id verify bit-identical, 200 tokens of code with depth 2 equal to the plain decode. Decode medians of three runs, plain / depth 1 / depth 2 (gate 0.9): code 72.07 / 84.35 / 86.70, prose 72.71 / 76.44 / 74.71, 22207-token prompt 61.76 / 77.38 / 79.03; without the gate 83.45 code, 67.48 prose (PLAN, section 10) |
| Chat template beyond one user turn (H7), `redlite-qwen4-server` and `redlite serve --qwen4 --native` (H8 in part) | implemented; checked on ISTA IQ3_S | template ids equal to llama.cpp's on 10 conversations; `qwen4_server_check.py` YES with and without MTP; two hard-suite tasks pass through pi (PLAN, section 8), and after stage 6 the whole hard suite 5 of 6 in 287 s (SUBAGENT, section 11) |
| State checkpoints on disk for Qwen4 | not started | |
| Anything on 24 GiB | not measured, not runnable for now | the M4 Pro 24 GiB test machine is gone since 2026-12-20; another 24 GiB Mac is needed |

Files on disk (`models/qwen4/`, 111 GB on 2026-12-12): UD-Q4_K_XL, UD-Q6_K_XL, UD-IQ3_XXS, the MTP head. The Qwen3 Red Lite
files (CF2, CG2, F2, G2; 98 GB) were deleted from this Mac on 2026-12-12 after checking that each is on Hugging
Face with the same byte size (`redlite download` fetches them again). The Bartowski Instruct IQ2_XXS reference and
the Qwen3 MTP file are still in `models/`. 150 GiB free after the deletion. Added on 2026-12-18/19: part 1 of
ISTA-DASLab's IQ3_S and IQ3_XXS and of Swift's IQ3_S and Q4_K_XL (15.54 to 24.72 GB each).

Results so far of the numbered tests below (M4 Max 48 GiB; files and settings through llama.cpp 3a4d304 on Metal,
one run each unless said). SUBAGENT is [REDLITE_DEV86_SUBAGENT.md](REDLITE_DEV86_SUBAGENT.md), PLAN is
[REDLITE_DEV86_QWEN4_PLAN.md](REDLITE_DEV86_QWEN4_PLAN.md), WHAT_DID_NOT_WORK is `docs/WHAT_DID_NOT_WORK.md`:

| # | Result | Where |
|---|---|---|
| B1 | yes: llama.cpp 3a4d304 loads ISTA-DASLab's and Swift's part 1 with unsloth's table passed as `--ple` | SUBAGENT, section 3 |
| B2 | partly: unsloth's IQ4_NL table serves every build (Swift's published table hash equals it; unsloth's two tables on disk are byte-identical). The comparison with the Q8_0 table was not run | SUBAGENT, section 3 |
| B3 | done for six files against UD-Q6_K_XL, 72 chunks of 512 tokens (UD-Q4_K_XL 0.0303 to ISTA IQ3_XXS 0.0929 mean KLD); ISTA's IQ2_S and Q2_K_XL were not downloaded | SUBAGENT, section 3 |
| B4 | the decoders the two GSQ-RCO builds need were added (model-free); `dequant_check.sh` on ISTA IQ3_S finds its types bit-identical to ggml. No `audit` output is recorded | PLAN, stage 3 |
| B5 | done at a 65536 context with prompts of 3.4K and 25.6K tokens (not 8K and the longest context); UD-IQ3_XXS has no speed row | SUBAGENT, section 3 |
| B6, B10 | partly: two xhard runs (thinking high, `redlite delegate`) on UD-Q4_K_XL, ISTA IQ3_S, ISTA IQ3_XXS, Swift IQ3_S and Swift Q4_K_XL, with different loop rules: 7 to 9 of 10 tasks per run on every file, no ranking; against the base build of the same quantization in the same run, Swift wrote 8 to 28 % fewer tokens in all four pairs. Not run on 24 GiB, so neither file choice is made; the hard suite saturates (Swift Q4_K_XL 5 of 6, the others 6 of 6) | SUBAGENT, sections 3 and 8 |
| C1 | partly: the five files above, two runs instead of three, the two with different loop rules; wall time and GPU energy are not comparable across runs (the power state changed) | SUBAGENT, section 8 |
| C2 | on the existing hard suite: 6 of 6 at every effort, 167 s at low to 522 s at xhigh. On xhard (section 4's harder suite), Swift IQ3_S, one run each on the 100 W charger: low 9, high 9, xhigh 7 of 10 tasks (xhigh lost one to the 1200 s limit with every test passing); tokens 137K, 179K, 308K; GPU 54, 65, 112 kJ. Then `low` against `high` on four builds (UD-Q4_K_XL, ISTA IQ3_S, Swift IQ3_S, Swift Q4_K_XL): seven runs at low 59 of 70 tasks (84.3 %), eight at high 67 of 80 (83.8 %), 0.83 times the tokens; UD-Q4_K_XL at low passed 6 and 10 in two runs, so no ranking; wall time and energy mix effort and power level. Decision: `redlite delegate` keeps `high`, `low` documented for energy or time. xhigh not run on xhard beyond Swift IQ3_S, off not run on xhard | SUBAGENT, sections 4, 9 and 10 |
| C8 | partly: `review` (one self-review round) ran the xhard suite once on Swift IQ3_S: 8 of 10 against 9 at high without it, 1.4 times the tokens, 1.6 times the GPU energy, 2.4 times the wall time. `claude` ran one smoke task; its full xhard run is invalid (the supervisor's account hit its usage limit, every task ended in under 2 s). It then ran the three tasks plain `delegate` had failed at high on this build (supervisor sonnet): 3 of 3, every hidden test passed; the other seven tasks were not run with it, so the supervised comparison is partial. One run, not the three asked for | SUBAGENT, sections 7 and 9 |
| C9 | a loop guard in `redlite delegate` (client side, not in the server). xhard at thinking high: the first rule stopped 3 of 50 tasks (one proven false positive, two without a log), the back-to-back rule 0 of 50; on Swift IQ3_S at low, high (with retries and with self review) and xhigh, 0 of 40; at low on four builds, 0 of 60 | SUBAGENT, sections 6, 8, 9 and 10 |
| F1 | depths 1 to 4 and no MTP, with and without a draft probability floor, on code and prose with GPU J/token | SUBAGENT, section 5 |
| F2 | partly: n-gram lookup beside MTP depth 2 gave no gain; lookup without MTP not measured | WHAT_DID_NOT_WORK |
| H1 | done | PLAN, stage 3 |
| H2 | partly: 24 decode tokens and the decode after each prefill run on ISTA IQ3_S and UD-Q4_K_XL, router and block sets equal; past 2048 positions on ISTA IQ3_S (2551 tokens, every set equal, logits 1.2e-4), checked again at 3e86de5 on 2026-12-20; SSD bytes during GPU compute zero in the last token of every check run (whole runs not measured); decode 69.27 tok/s median of nine runs on 2026-12-19, 68.87 median of three in the 2026-12-20 rerun (ISTA IQ3_S, every expert resident, no MTP, one 1546-token prompt); 70.86 on ISTA IQ3_S and 64.33 on UD-Q4_K_XL after the third round (f343f67), against llama.cpp's 77.8 without MTP on ISTA IQ3_S the same hour; past 2048 (stage 6): 67.2 tok/s at a 20K-token prompt, 77.7 with `--mtp`, CPU against Metal over 4200 prompt ids in chunks of 512 and 48 decoded tokens at positions 4200 to 4247, every set equal, logits within 8.1e-04 | PLAN, stage 3 and section 9 |
| H3 | partly: full residency on 48 GiB needs 17408 MiB on ISTA IQ3_S (10240 of 10315 slots) and 22528 MiB on UD-Q4_K_XL (10240 of 10261), measured with the speed command on 2026-12-20; the bounded cache on 48 GiB (file in the page cache, so not the 24 GiB case): 4096 MiB decode 45.07 tok/s, prompt 640.98, 38848 expert loads in 1745 tokens; 8192 MiB 48.23 and 586.02, 29001 loads (ISTA IQ3_S, three alternated runs, 2026-12-20); hit rate per layer and the route trace not run | PLAN, stage 3 |
| H5 | partly: parity in chunks of 16, 5 and one chunk on both files; prompt 103.4 tok/s on 1546 tokens against llama.cpp's 1101.7 on 3440; after the third round (f343f67) 849.3 on ISTA IQ3_S and 586.6 on UD-Q4_K_XL, llama.cpp 1192.9 on ISTA IQ3_S without MTP | PLAN, stages 3 and 4 |
| H6 | partly: draft logits against llama.cpp (CPU, depth 1) and the Metal block against the CPU, short prompts on two files; depth-1 speculation with identical greedy text on three prompts and the DeltaNet / n-gram / PLE rollback bit for bit (ISTA IQ3_S, every expert resident, M4 Max); not on UD-Q4_K_XL, not with a bounded cache; depth 2 bit-identical too (60 and 2545 ids, take-backs of one and two rows), opt-in: +2 to 3 % on code and at 22K positions, -2 % on prose | PLAN, sections 7 and 10 |
| H7 | done: the tokenizer, and the chat template in the server core (every reasoning level, tools, tool results, thinking) with ids equal to llama.cpp's on 10 conversations on ISTA IQ3_S | PLAN, stage 3 and section 8 |
| H8 | partly: `redlite-qwen4-server` (stream, usage, stop, cancellation, prefix reuse and a state mark, reasoning, tool calls, MTP depth 1); `qwen4_server_check.py` YES; agent smoke 2 of 2 through pi at 29.7 tok/s decode, 71.0 after stage 6 (hard suite 5 of 6 in 287 s at 71.5); no state restart, no `redlite-generate` | PLAN, section 8 |
| D1 | partly, native path: 50.9 MiB per 1K positions in float32 (10 attention layers and the MTP block), footprint 18 GB at 8K and 21 GB at 65K with 18432 MiB of cache; 131K and above not run | PLAN, section 8 |

Open decisions that are the user's (approvals of 2026-12-18 noted):

- Real-model runs of Red Lite's own Metal code on the M4 Max (macOS 27.0.1 has panicked in `IOGPUFamily` under
  that kind of work): allowed on 2026-12-18 for this weekend; run on 2026-12-19 (the Qwen4 Metal checks on two files
  and three speed runs), with no panic.
- Downloading ISTA-DASLab's files (section 3): allowed and done (four builds, part 1 only).
- Push and PR of `dev86/qwen4`: allowed at the end of the weekend run, without merge.
- Whether and when Hermes moves to Qwen4 (the rule of the wiki page `modelli-e-instradamento` applies): its
  configuration is left to the user and was not changed.

## 2. Tests owed by what is already written

These close the work done so far. None needs new code.

| # | Test | Command | Passes when | Needs |
|---|---|---|---|---|
| A1 | Qwen3 regression, because the shared GGUF reader and quant reference changed | `scripts/regress_m4.sh models/Qwen_Qwen3-Next-80B-A3B-Instruct-IQ2_XXS.gguf` | every check passes as on `main` | run on 2026-12-19 on the M4 Max 48 GiB at e96fad1: pass=60 fail=0 skip=0 |
| A2 | Long parity on the two other files | `scripts/dev/qwen4_parity.sh FILE --long` for UD-IQ3_XXS and UD-Q6_K_XL | `parity: OK`, 0 expert-set and block-set mismatches | 17 min of CPU each |
| A3 | Parity deeper into the sparse selection: 8K and 32K positions, where 75 % and 94 % of the blocks are dropped | the parity tool with a longer fixture (`--ref-from` near the end) | same criterion; record how many near-ties and their gaps | 1 to 4 hours of CPU at 2.6 tok/s, or a faster reference first |
| A4 | The Qwen4 step of `.github/workflows/mac-m4-field-validation.yml` | run the workflow by hand on a self-hosted Apple Silicon runner | the step's grep passes | a registered runner (the M4 Pro it was written for is gone since 2026-12-20), repository variables `REDLITE_QWEN4_MODEL_PATH`, `REDLITE_QWEN4_LLAMA_DIR` |
| A5 | The batched-prefill and two-row expert kernels with Q5_K / Q6_K (only the decode executor is covered) | extend `st_experts` in `redmetal_engine_selftest.m` to the batched and pair entry points | within 1e-4 of the CPU decoder | model-free |
| A6 | ASan + UBSan on the real model, a few tokens | sanitize build of `redlite-qwen4`, `parity` on 9 tokens | no report | 5 min |

## 3. Which file: quantization candidates

The agent suites written for the 2-bit Qwen3-Coder-Next cannot rank Qwen4 files (UD-Q4_K_XL 12 of 12, UD-IQ3_XXS
11 of 12). Two things are needed: a harder suite (section 4) and a cheap numeric distance.

Candidates:

| File | Weights | Source | On disk |
|---|---:|---|---|
| UD-IQ3_XXS | 17.2 GB + table | unsloth | yes |
| UD-Q4_K_XL | 24.7 GB + table | unsloth | yes |
| UD-Q6_K_XL | 40.7 GB + table | unsloth | yes |
| GSQ-RCO IQ2_S | 13.4 GB | ISTA-DASLab | no |
| GSQ-RCO Q2_K_XL | 14.5 GB | ISTA-DASLab | no |
| GSQ-RCO IQ3_XXS | 15.5 GB | ISTA-DASLab | no |
| GSQ-RCO IQ3_S | 16.6 GB | ISTA-DASLab | no |
| Swift GSQ-RCO IQ3_S (and the three other sizes) | 16.6 GB | UkisAI, on ISTA-DASLab's allocations | no |
| Swift UD-style Q4_K_XL, Q5_K_XL, Q6_K | not looked up | UkisAI | no |

ISTA-DASLab's repository (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, Apache 2.0) ships the n-gram table once, as
BF16 (41.0 GB) or Q8_0 (21.8 GB), and each build as part 1 only. Read from its model card and its published
per-tensor allocations on 2026-12-12 (nothing downloaded, nothing reproduced):

- **Method.** GSQ (arXiv 2604.18556) quantizes each tensor at each candidate GGUF type, learning the grid
  assignments and the group scales; RCO (arXiv 2605.00649) then picks one type per tensor under a size budget by a
  gradient search on the task loss, with the BF16 checkpoint as teacher. Both are open source
  (`IST-DASLab/GSQ`, `IST-DASLab/RCO`). The files are standard GGUF.
- **Their result.** At reasoning effort xhigh, over AIME25, GPQA-Diamond, LiveCodeBench v6, Terminal-Bench 2.1 and
  DeepSWE 1.1: IQ3_XXS (3.25 bpw, 14.0 GB on the GPU) 100.2 % of the BF16 model's average, IQ3_S 98.4 %, Q2_K_XL
  96.0 %, IQ2_S 95.3 %. They call the IQ3_XXS / IQ3_S difference noise (the two agent benchmarks ran with one seed).
- **Layout.** The routed experts get one type per layer for gate and up and one for down, which is exactly what
  Red Lite's expert layout carries. Down gets more bits than gate and up at every size. Shared experts and
  hyper-connection projections are Q8_0, the token embedding BF16, attention key/value, indexer and n-gram
  projections BF16 or F32.
- **Expert types in the builds.** IQ3_XXS build: 17 layers IQ3_S / IQ3_S, 5 IQ2_S / IQ3_S, 4 IQ2_XXS / IQ3_S, and
  ten more pairs drawing on IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S. IQ3_S build: 25 layers IQ3_S / IQ3_S,
  7 IQ3_XXS / IQ3_S, and six more pairs with the same types. Red Lite's group decoder for routed experts handles
  IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0: it lacks IQ2_XXS, IQ2_XS and IQ1_M (IQ1_S for the two
  smaller builds) mixed with those in one layer. That is the native work these files would need.
- **MTP.** Each build carries the MTP block (`blk.40`, Q4_K, 0.49 GB) from the updated weights Qwen released on
  2026-12-07; `mtp-patch` updates files downloaded before that date. Whether the MTP file in `models/qwen4/MTP`
  (downloaded 2026-12-09 from unsloth) is the updated one is not checked.
- **Table.** Their numbers were measured with the BF16 table; they did not benchmark the Q8_0 one. The model card
  loads it with a `--ple` option; the llama.cpp pinned here (3a4d304) may not have it, so link it as part 2.

Swift Qwen4-35B-A3B (`ukisai/Swift-Qwen4-35B-A3B`, Apache 2.0; read on 2026-12-18, model cards only) is a
fine-tune of Qwen4 trained to think less: its card claims 48 % fewer thinking tokens on Terminal-Bench 2.1 (mean;
54 % median) with higher scores (Terminal-Bench 2.1 about +7 points, LiveCodeBench +7.1, DeepSWE 1.1 +1.2), measured
at BF16 with effort xhigh and a 262,144 context. `ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF` carries it in ISTA-DASLab's
four sizes; `ukisai/Swift-Qwen4-35B-A3B-GGUF` in the usual types up to Q6_K. Same architecture, so everything
written for Qwen4 applies. Its card also measured two things this plan asks:

- KL divergence from its own BF16 model (`llama-perplexity --kl-divergence`, 100 chunks of 512): IQ3_S 0.116 on
  WikiText-2 and 0.071 on a code, math and STEM mix; IQ3_XXS 0.145 and 0.089; Q2_K_XL 0.188 and 0.111; IQ2_S 0.249
  and 0.143. By this measure IQ3_S is closer to the model than IQ3_XXS, which is the opposite order of ISTA-DASLab's
  benchmark table and agrees with the field report in section 4.
- The n-gram table's type does not move that number: BF16, Q8_0, Q5_1 and IQ4_NL (11.52 GB, the size of the
  unsloth table on disk here) are within the error bars on every size. If that holds, B2 passes and the
  21.8 GB or 41 GB tables need no download.

What this changes if it holds: a file of 15.5 GB that scores like the unquantized model makes "a less quantized
file on 48 GiB" a weak goal for Qwen4. The gains left for the native runtime would be speed, context length and
memory headroom, on both machines. That is their claim on their benchmarks; B3 and section 4 test it here.

| # | Test | How | Decides |
|---|---|---|---|
| B1 | Does the pinned llama.cpp load a GSQ-RCO build | `llama-server -m PART1` with the table linked as part 2 | whether stage 0 can serve them today |
| B2 | Does unsloth's IQ4_NL table (11.5 GB, on disk) work as part 2 of a GSQ-RCO build | link it under the expected name; compare logits with the Q8_0 table | whether the 21.8 GB download is needed at all |
| B3 | Numeric distance of every candidate from UD-Q6_K_XL | `llama-perplexity --kl-divergence` on one fixed text of 20K to 50K tokens of code and prose | mean KL, top-1 agreement, perplexity per file |
| B4 | The same through `redlite-qwen4 audit`: which expert types the GSQ-RCO builds use | `audit` on each part 1 | which decoders the native path still lacks (IQ1_S, IQ1_M, IQ2_XS, IQ2_S, Q2_K as routed experts in the group decoder) |
| B5 | Speed and memory of each candidate through `redlite serve --qwen4` | decode and prompt tok/s at 8K and at the longest context that fits; `footprint` | the table for FINDINGS |
| B6 | The suite of section 4 on the candidates that survive B3 | | the file for 24 GiB and the one for 48 GiB |
| B7 | Tool calls at low bit-widths, the failure the colibri author reports for 2-bit files | a few hundred tool calls with nested arguments through pi's tool schema, per file | malformed-call rate per file |
| B8 | Is unsloth's MTP file the updated head of 2026-12-07 | compare its tensors' hashes with `blk.40` of a GSQ-RCO build, or its upload date | acceptance with the old and the new head if they differ |
| B10 | Swift against the base model, same quantization | section 4 with pass rate, thinking tokens and wall time per task; the loop count of C9 | whether the default file should be the Swift one |
| B9 | A GSQ-RCO build above 3.5 bpw does not exist: is one worth making | only if B3 shows a gap between GSQ-RCO IQ3_S and UD-Q6_K_XL; GSQ and RCO need a GPU search with the BF16 checkpoint (69 GB) | decide, do not start |

What would change the plan: if GSQ-RCO IQ3_S is close to UD-Q4_K_XL in B3 and B6, a 24 GiB Mac holds it whole
(16.6 GB of weights, the table on the SSD) and needs no expert streaming for Qwen4. The native port then earns its
place with 4 to 6 bit files and long contexts on 24 GiB, and with speed.

## 4. A harder agent suite

Needed before any quality claim about files, reasoning levels or runtimes. To design:

- 10 to 20 tasks that each take a strong model 20 to 60 minutes: a feature across several files of a real
  repository, a refactor with a test suite to keep green, a bug with a misleading symptom, a migration, a port
  between languages. Hidden tests decide pass or fail. No task from a public benchmark the model may have seen.
- Run through pi with the provider `redlite-qwen4`, one conversation per task, a wall-clock limit and a token limit.
- Record per task: pass, wall time, turns, tokens in and out, reasoning tokens, tool errors, loops (the same
  command three times), context reached, whether the answer was cut by the output limit.
- Three runs per configuration, because sampling at temperature 1.0 moves the result; report the spread.

| # | Test | Compares |
|---|---|---|
| C1 | Files | the candidates of section 3 |
| C2 | Reasoning | off, low, high, xhigh on UD-Q4_K_XL: pass rate against time and tokens |
| C3 | Sampling | the model card's settings against lower temperatures for tool use |
| C4 | Context discipline | the same tasks with a 64K, 131K and 262K window: does a larger window help or only cost time |
| C5 | Against the previous model | CG2 on the native runtime, on the tasks it can hold (33.5 GB to download again) |
| C6 | Against the reference the user works with | the same tasks through Claude Code, to place the local model honestly; report it as a gap, not a win |
| C7 | Overnight | one task list of 6 to 8 hours unattended: does it finish, where does it stop, memory, swap, temperature, a stuck loop |
| C8 | Alone against supervised | the same tasks with Qwen4 alone; with a stronger model writing the plan and reviewing each step while Qwen4 writes all the code; with Qwen4 reviewing itself in a second conversation (the offline variant). Record pass rate, spread over three runs, wall time and the tokens of each model |
| C9 | Thinking loops | count the runs where the reasoning repeats itself ("wait, hold on, let me reconsider" and stuttered tokens), per file, effort and Swift or base; try a repetition guard in the server that cuts and resumes |
| C10 | Tasks driven through tools, not only code | two real MCP servers (a CMS, an editor or similar) with long tool outputs: finished or not, tool errors, tokens |

Field report (morrolinux, "Qwen 4 può sostituire Claude?", 2026-12; his numbers on an NVIDIA card through Strata,
not reproduced): 100 to 200 tok/s of decode and 2000 to 5000 tok/s of prompt; UD-Q4_K_XL within 16 GB of VRAM
rebuilt a WordPress site through MCP in one shot, 121K tokens in 16.5 minutes; ISTA-DASLab's IQ3_S cleaned a 14
minute recording through an editor's MCP in 13.5 minutes and 178K tokens, with few and harmless mistakes, where
he reports two or three minutes for Claude; the Swift IQ3_S did it in 6.5 minutes and 110K tokens, slightly less
precisely. He always used effort xhigh, saw the reasoning fall into loops, found ISTA-DASLab's IQ3_XXS worse than
IQ3_S, saw MTP help less on prose than on code, and got one broken result in three on a 3D test. With Claude Code
planning and reviewing while Qwen4 wrote the code, three runs were his most consistent and clearly better: 30 to
50 minutes instead of 5, 160K to 300K tokens from Qwen4 and 33K to 46K from the reviewer, against 63K tokens and
15 minutes for the reviewer model doing everything alone. His summary: the right file and effort depend on the
task, and the model needs more supervision than weaker but steadier ones. C8 to C10 and B10 come from this.

## 5. Long context

Measured so far: 3 of 3 passphrases at 251.5K tokens with UD-Q4_K_XL and MTP (prompt 831 tok/s, decode 88 tok/s),
and with UD-Q6_K_XL without MTP (922 and 50). The model's own limit is 1,048,576.

| # | Test | Measures |
|---|---|---|
| D1 | Memory per position | `footprint` at 65K, 131K, 262K, 524K with f16 and with 8-bit K/V; where 48 GiB and 24 GiB stop |
| D2 | 400K and 524K on 48 GiB | does it load, needles at several depths, prompt and decode speed, swap |
| D3 | Recall that is not a passphrase | questions whose answer needs two facts far apart, and a change made early that a later instruction contradicts |
| D4 | Decode speed against position | 8K, 32K, 131K, 262K: the cost of the selection and of the attention over 2048 kept tokens |
| D5 | Time to first token of an agent turn at 100K+ | with prefix reuse, after a restart, after a short request in between |
| D6 | Context shift or compaction when the window fills | what the server does at the limit; what pi does |

## 6. Agent turns and prefix reuse

Seen with pi through `redlite serve --qwen4`: within a session a request reads only its new tokens. Not checked:
the cases colibri documents for a model with recurrent layers.

| # | Test | Passes when |
|---|---|---|
| E1 | An answer returned without its reasoning: the next prompt renders `<think>` differently from what was generated | the turn reads tens of tokens, not the conversation |
| E2 | A short request between two turns (Hermes asks for a title) | the conversation's state survives it |
| E3 | Two system prompts alternating (two roles or tool sets) | neither rereads its system prompt |
| E4 | A restart of the server | the stored prefix is restored (`--state-dir` in the native server; slots saved by llama-server) |
| E5 | Tool calls: Qwen4's XML through the OpenAI tool-call fields, parallel calls, a malformed call | pi, Hermes and a raw client all parse them |
| E6 | `reasoning_effort` values each client sends | no HTTP 400 (minimal, medium and max fail today on llama-server; the pi provider maps them) |
| E7 | Hermes against the server on the network (`--host 0.0.0.0`, an API key) | only after the user decides |

## 7. Speculation

| # | Test | Measures |
|---|---|---|
| F1 | MTP draft depth 1, 2, 3 | accepted tokens per forward and tok/s on code, prose and a list (2 drafts measured: 767 of 864 accepted, 106 tok/s) |
| F2 | Prompt lookup with and without MTP | the same, on an agent session that edits files it has read |
| F3 | The DFlash2 drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`, 0.79 GB of safetensors, Apache 2.0) | first whether llama.cpp can use it at all; colibri reports 3.54 accepted tokens per forward on code against the head's 2.06 for Qwen4, and no gain on Qwen3.8 |
| F4 | MTP at a long context | acceptance and speed at 131K and 251K (88 tok/s measured at 251K with two drafts) |

## 8. 24 GiB (not runnable for now)

Every test of this section waits for a 24 GiB Mac: the M4 Pro 24 GiB it was planned on is gone since 2026-12-20,
so none of G1 to G6 can run until another one is available. Before any benchmark there: AC power, `pmset` low power
mode off, which machine `redlite doctor` prints.

| # | Test | Measures |
|---|---|---|
| G1 | llama.cpp baseline with UD-IQ3_XXS | does it fit resident, at which context, decode and prompt tok/s, swap |
| G2 | The same with the GSQ-RCO builds | the largest file that stays resident with 32K, 65K and 131K of context |
| G3 | llama.cpp with UD-Q4_K_XL and partial offload or mmap | the number the native bounded cache has to beat |
| G4 | `iogpu.wired_limit_mb` at its default and raised | whether the planner's reserve is right for Qwen4 |
| G5 | The suite of section 4 on what G1 to G3 leave standing | the 24 GiB recommendation |
| G6 | The table on the SSD: page-cache behaviour over a long session | 16 rows of 72 bytes a token from a 10.7 GiB table; does it stay cheap when memory is tight |

## 9. The native port, stage by stage

Each stage ends with a parity tool and a real-model run on a named machine before it is called validated.

| # | Stage | Tests |
|---|---|---|
| H1 | Metal decode on the synthetic `qwen4exp` GGUF | CPU against Metal, every layer and the logits; router ids equal; ASan |
| H2 | Metal decode on the real model | `parity` CPU against Metal on 48 tokens and past 2048 positions; router and block sets equal to the CPU's; SSD bytes read during GPU compute zero once resident; decode tok/s against llama.cpp's 70 |
| H3 | Expert cache | full residency on 48 GiB (how many MiB for each file), bounded cache at 4 GiB and 8 GiB: hit rate, tok/s, a route trace through `cache_policy_sim.py`. Qwen4 has 256 experts and top-8 over 40 layers, a different working set from Qwen3-Next's 512 and top-10 over 48 |
| H4 | GPU-routed decode, concurrent encoders, fused tails | A/B each against the synchronous path, as dev21 to dev39 did. Done 2026-12-19 on the M4 Max (ISTA IQ3_S): GPU-routed decode kept (46.64 -> 62.56 tok/s), concurrent encoders reverted (61.10), fused tails not tried. Second round, same day: DeltaNet recurrence and F32 / Q8_0 products kept (61.97 -> 65.25 -> 69.49 in alternated runs), the fused hyper-connection read reverted (+1.6 to +2.3 %, within noise). Third round, 2026-12-20: fused FFN tail (expert down + sum + hyper-connection write, router with the scalar gate, shared gate + up) kept, 69.02 -> 70.62; BF16 rows in place reverted (+0.2 %) |
| H5 | Batched prefill | parity against token-by-token; prompt tok/s against llama.cpp's 880 to 915 |
| H6 | MTP block | draft logits against llama.cpp; identical greedy text with and without drafts; rollback of the DeltaNet and n-gram state |
| H7 | Tokenizer (`qwen4` pre-tokenizer) and chat template | the tokenizer corpus against llama.cpp; the template byte for byte, every reasoning level, tools |
| H8 | Server and `redlite-generate` | `server_check.py`, state restart, stop sequences, prefix reuse (section 6) |
| H9 | Long context natively | 8-bit or f16 K/V parity cost; selection on the GPU; 262K needles; decode against position |
| H10 | The complete regression | a `regress_m4.sh` that takes a Qwen4 file; `quick_parity.sh`; `sanitize_chat.sh` |
| H11 | Release gates | `local_ci.sh`, charts and FINDINGS rows, version in three files, the wiki |

Targets on 48 GiB: more than 106 tok/s decode with MTP and more than 900 tok/s of prompt, or a clear reason to
stay on llama.cpp there and spend the native work on 24 GiB.

## 10. What to take from other engines, and what to measure first

Read only, never run: colibri (`JustVugg/colibri`, Apache 2.0), Strata (`niko1221/strata`, MIT), llama.cpp (MIT).
Ideas are adapted and rewritten; no code is copied without its licence notice.

| Idea | From | Why it may pay | Measure before adopting |
|---|---|---|---|
| Per-tensor quantization choice (GSQ-RCO) and its builds | ISTA-DASLab via colibri | a 3.25-bit file that may match a 4-bit one; fits 24 GiB whole | B3, B6 |
| Red Lite's own mixes for Qwen4 (the recipe of E3, F2, G2, CG2: more bits where the error concentrates) | ours | the same aim with our decoders and slot classes | per-layer and per-tensor sensitivity with the CPU reference, then B3 |
| A drafter instead of the MTP head | colibri (DFlash2) | more accepted tokens on code | F3 |
| Draft depth chosen from measured acceptance; prompt lookup beside the head | colibri; Red Lite has both for Qwen3-Next | fewer wasted verifies | F1, F2 |
| The snapshot placed where the answer starts, a parked conversation, a store of every prompt's prefix in blocks named by tokens | colibri | agent turns in seconds instead of rereading; Red Lite has one chunk-aligned checkpoint per prefix | E1 to E4 |
| K/V in f16 or 8 bits with a scale per group | colibri, Strata | half or a quarter of the context's memory | D1, H9 |
| One command buffer per token, cuts only when streaming needs them | Strata | Metal's submit latency | H4 |
| Gather the kept tokens instead of masking the whole cache | Strata | attention cost independent of the context | H2, H9 |
| The hyper-connection write folded into the next read | Strata | 80 fewer dispatches a token | H4 |
| The next layer's router predicted for the prefetch | Strata; Red Lite's dev23 prefetch | reads overlap compute with a bounded cache | H3 |
| Experts stored contiguously and 16 KiB aligned, one read each | Strata | fewer and cheaper misses | H3, on a 24 GiB Mac's SSD |
| Direct I/O for the n-gram rows with a small row cache | Strata | keeps a 10.7 GiB table out of the page cache on 24 GiB | G6 |
| A prompt read in segments, priced as one segment | colibri | the plan does not reserve the whole context for one forward | H5 |
| Pictures (the vision tower, `mmproj`) | llama.cpp, colibri | screenshots for agents | only if the user wants it; not in scope now |
| A stored usage profile of the experts per kind of work (code, documents), loaded before the first token | colibri (its author's interview, 2026-12) | a bounded cache that starts warm instead of missing on the first tokens | H3: hit rate and first-token time with and without a profile recorded by `RL_ROUTE_TRACE` |
| Routed-expert decoders for IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS beside the IQ3 family in one layer | needed by ISTA-DASLab's builds | the native runtime can run the 13 to 17 GB files | model-free bit-identity and Metal executor tests, as done for Q5_K / Q6_K |
| A looped-layers adapter (a frozen model, a small adapter, a block of middle layers run two or three times) | adapters published for Qwen4; described in the same interview | claimed fewer reasoning tokens and a higher benchmark score | first through llama.cpp or the adapter's own runner, on section 4; the user's impression so far is that they are not very good |
| A worker mode: Red Lite's endpoint used as the code-writing subagent of a stronger planner and reviewer (Claude Code, Hermes), with a documented setup | the morrolinux field report | most of the tokens are produced locally, the result is steadier than the local model alone | C8 first; then a `redlite setup-...` recipe and a page in the docs |
| A repetition guard for the reasoning (detect a repeating span, cut, resume with a nudge) | the same report; colibri and llama.cpp have samplers of this kind | an unattended run does not burn an hour in a loop | C9 |
| A closed question answered from the first token's logits, with its entropy | colibri ("System One") | a cheap yes/no or pick-one call for agents and reviews | only if a workflow needs it; `logprobs` in the server would cover it |

Not worth taking, from what was read: colibri's Metal backend (experimental, not for Qwen4, 0.42 tok/s on the model
it was measured with). Strata's "Loop" add-on showed no measured quality gain in its own pages; the looped-layers
row above keeps the idea open until it is measured here.

From the interview with colibri's author (Simone Rizzo's channel, 2026-12), beyond the rows above: a new model is
added there from a tiny model built from the published config, then the kernels, then a KL check against a
reference, which is the path Red Lite follows with its synthetic GGUF and the llama.cpp oracle; the project became
known through r/LocalLLaMA and then Hacker News with a plainly worded title; its author presents it as written
from zero and not a fork, and names DwarfStar among the engines of the time.

## 11. Order proposed for the week of 2026-12-14

1. B1 to B4 with the files that need downloading (once allowed): one day, and it may redirect everything else.
   If GSQ-RCO IQ3_XXS holds up, the expert decoders its builds need move ahead of the bounded-cache work.
2. Section 4: write the suite; run C1 and C2. This is the measurement the whole choice rests on.
3. A1, A2, A5, A6: close what is written.
4. D1, D2, D4 and E1 to E6 through `redlite serve --qwen4`: what a user gets today at long context and in agents.
5. H1, then H2 once Metal runs on the M4 Max are allowed.
6. Section 8 once a 24 GiB Mac is available (the M4 Pro is gone since 2026-12-20).

## Scope boundary

- This is a plan. Apart from section 1, nothing here is a result.
- Numbers quoted from colibri or Strata are theirs, on their machines; none was reproduced.
- Every Red Lite number in section 1 is from the Apple M4 Max 48 GiB.
- The results in section 1 come from one run per setting unless a row says otherwise; files and settings were
  measured through llama.cpp unless a row names the native code. The Metal decode and prefill of Qwen4 match the CPU
  reference on two files over short prompts and on ISTA IQ3_S to 4248 positions (M4 Max). The xhard results are
  summarized in section 1 and tabled in REDLITE_DEV86_SUBAGENT.md, sections 8 and 9.
