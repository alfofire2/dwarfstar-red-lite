<p align="center">
  <img src="docs/img/logo.svg" width="168" alt="DwarfStar Red Lite logo: a red dwarf star ringed by 48 rays, one per model layer; the 12 long red rays are the full-attention layers">
</p>

<h1 align="center">DwarfStar Red Lite</h1>

<p align="center">
  <b>Qwen3-Next-80B on a 24 GiB Mac. A local Qwen4 coding worker on a 48 GiB Mac.</b><br>
  Native Metal runtimes written for these models.<br>
  By <a href="https://alfonsodaniello.it/">Alfonso D’Aniello</a>.
</p>

<p align="center">
  <a href="https://github.com/alfofire2/dwarfstar-red-lite/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/alfofire2/dwarfstar-red-lite?color=9E1F1A&label=release"></a>
  <img alt="macOS on Apple Silicon" src="https://img.shields.io/badge/macOS-Apple%20Silicon-8C88A3">
  <img alt="Tested on M4 Pro and M4 Max" src="https://img.shields.io/badge/tested%20on-M4%20Pro%20%2F%20M4%20Max-8C88A3">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-8C88A3"></a>
</p>

<p align="center">
  <a href="https://redlite.alfonsodaniello.it/">Website</a> &nbsp;|&nbsp;
  <a href="#install">Install</a> &nbsp;|&nbsp;
  <a href="#measured-performance">Performance</a> &nbsp;|&nbsp;
  <a href="docs/FINDINGS.md">Findings</a> &nbsp;|&nbsp;
  <a href="#limits">Limits</a> &nbsp;|&nbsp;
  <a href="#faq">FAQ</a> &nbsp;|&nbsp;
  <a href="#problems">Problems?</a> &nbsp;|&nbsp;
  <a href="docs/README.md">All docs</a>
</p>

---

Red Lite runs large Qwen mixture-of-experts models locally on Apple Silicon Macs: a native engine in C, Objective-C
and Metal, in the spirit of antirez's [DwarfStar](https://dwarfstar.sh/). It does two things, depending on your Mac.

- **An 80B model on a 24 GiB Mac.** Qwen3-Next-80B-A3B or Qwen3-Coder-Next: 80 billion parameters, about 3 billion
  used per token, the experts streamed from the SSD. With file F2 on an M4 Pro (4 October 2026): 34 tok/s with the
  default settings; 45, and 49–58 with MTP, after raising macOS's GPU memory limit with `sudo`
  (`redlite gpu-limit`).†
- **A local coding worker on a 48 GiB Mac.** Qwen4-35B-A3B on Red Lite's own Metal server, with reasoning and tool
  calls: `redlite delegate --native` hands it one coding task, and a Claude Code skill lets a planner plan and review
  while the local model writes. With ISTA-DASLab's IQ3_S on an M4 Max (23 December 2026, the
  code of the day before release 0.11.0), one 600-token greedy code request per setting: 74.6 tok/s without MTP drafts
  and 98 with two; llama.cpp 3a4d304, with a separate Q8_0 MTP head, the same day and file: 76.2 and 111. Over ten
  delegated tasks: 82.3 tok/s (one run), llama.cpp 96 and 100 (two runs). llama.cpp stays the default engine of
  `redlite serve --qwen4`.

† Measured on an M4 Pro 24 GiB before 2026-12-20. That machine is no longer available, so these are dated
observations; the project has not run release 0.10.0 or later on a 24 GiB Mac.

| Your Mac | Qwen3-Next 80B / Coder | Qwen4 35B worker | Measured on |
| --- | --- | --- | --- |
| 16 GiB | runs from the SSD, not validated | not tried | one user report (M5, Coder CF2, release 0.9.4) |
| 24 GiB | yes | not measured | M4 Pro 24 GiB, until 2026-12-20 |
| 32–36 GiB | should work, not measured | not measured | none |
| 48 GiB | yes, every expert resident | yes | M4 Max 48 GiB |
| 64 GiB or more | should work, not measured | not measured | none |

The project has only tested M4 chips; it has no record of a run on M1, M2 or M3.

Also:
- **Better 2-bit files:** Red Lite's own quantizations have the size of Bartowski's IQ2_XXS (19.3 GB). F2 has a
  6 % lower perplexity; CF2, for Qwen3-Coder-Next, passed 12 of 12 harder agent tasks on a 24 GiB Mac against 7.†
- **Checked against llama.cpp** before a native change is merged, on a Mac that has the model: logits, greedy tokens
  and long contexts, with llama.cpp used as an oracle only, never linked.
- **A local OpenAI-compatible server:** tool calling for coding agents such as pi, two requests at once, steering,
  and prompt states saved to disk. For Qwen3-Coder-Next it drafts tokens from the conversation and verifies them
  exactly (prompt lookup): on an M4 Max, agent sessions decode 15–25 % faster with the same output (7–10 %
  on a 24 GiB Mac with the 4 GiB expert cache†). From 0.11.0 the native servers also answer the Anthropic Messages API (`POST /v1/messages`).
- **The model's full 262K context:** a 256K-token prompt of real code is read and searched correctly on a 48 GiB
  Mac (24 minutes, 30 GiB); 128K works on a 24 GiB Mac too (M4 Pro, CF2: 127,390 tokens read in 22 minutes).†

<p align="center">
  <img src="docs/img/decode_m4pro.svg" alt="Decode speed on the M4 Pro 24 GiB†: 27.8 tok/s in September, 32.5 with the 4 GiB cache, 46.0 with every expert resident, 52.7 with MTP; llama.cpp launcher 36.4">
</p>

<p align="center">
  <img src="docs/img/qwen4_engines_decode.svg" alt="Qwen4 decode speed on the M4 Max 48 GiB by number of MTP drafts, Red Lite's native runtime and llama.cpp">
</p>

## Install

Both quick starts use Homebrew (prebuilt binaries, no source checkout; Homebrew still asks for current Command Line
Tools). The second needs release 0.11.0.

Checked on 2026-12-25 on an M4 Max 48 GiB with the 0.11.0 release tarball. The Homebrew and npm lines were not run,
the downloads ran with `--dry-run`, and the chat used Bartowski's IQ2_XXS, not F2.

**Qwen3-Next 80B, one chat** (24 GiB or more):

<!-- quickstart:a -->
```bash
brew tap alfofire2/redlite https://github.com/alfofire2/dwarfstar-red-lite
brew trust --tap alfofire2/redlite        # Homebrew 7 or later; skip it if your brew has no `trust`
brew install redlite
redlite download 24gb                     # Red Lite F2 (19.3 GB)
redlite chat
```

`redlite download mtp` adds speculative decoding when every expert is resident (on 24 GiB, after raising the GPU
limit; see [*Faster answers with MTP*](docs/USAGE.md)). If something fails, `redlite doctor` says what is missing.

**Qwen4 as a local coding worker** (48 GiB):

<!-- quickstart:b -->
```bash
brew tap alfofire2/redlite https://github.com/alfofire2/dwarfstar-red-lite
brew trust --tap alfofire2/redlite
brew install redlite node
npm install -g @earendil-works/pi-coding-agent
redlite download qwen4-ista-iq3s          # 16.6 GB, ISTA-DASLab's IQ3_S
redlite download qwen4-table              # 11.5 GB, the n-gram table that build does not carry
redlite delegate --native --build ista-iq3s --cwd PATH/TO/PROJECT "the task, and how to verify it"
```

The server `delegate` starts stays loaded (its footprint peaks at 26.2 GiB at the 131,072-token context, plus
about 3 GiB of mapped weights, estimated; M4 Max) until you stop it: `kill $(lsof -t -iTCP:8080 -sTCP:LISTEN)`.

If `brew install` says the Command Line Tools are too old, see [Installing Red Lite](docs/INSTALL.md).

**Without Homebrew:** the release tarball has the same binaries and launcher; the launcher needs Python 3.10 or later.
The steps are in [Installing Red Lite](docs/INSTALL.md).

**From source:** clone the repository and run `make native`, which builds `.deps/redmetal/` and runs the model-free
self-tests. The steps are in [Installing Red Lite](docs/INSTALL.md).

More: [using the native runtime](docs/USAGE.md), [coding agents](docs/CODING_AGENTS.md),
[Qwen4-35B-A3B](docs/QWEN4.md).

## FAQ

**Can I run an 80B model on a 24 GB Mac?**
Yes, this one. Qwen3-Next-80B-A3B is a sparse mixture of experts: a token uses about 3B of its 80B parameters.
- **Default:** Red Lite keeps about 1.4 GiB of dense weights and a 4 GiB expert cache in memory and reads the rest
  from the SSD. That gives 34 tok/s on an M4 Pro 24 GiB with F2 (4 October 2026)†, with nothing to configure.
- **Raised GPU limit:** with `sudo` (see [*24 GiB Macs*](docs/USAGE.md)) every expert stays on the GPU: 45 tok/s, 49–58 with
  MTP.†

**How is it different from DwarfStar?**
[DwarfStar](https://dwarfstar.sh/) ([antirez/ds4](https://github.com/antirez/ds4)) by Salvatore Sanfilippo runs
DeepSeek V4 and GLM on large Macs. Red Lite applies the same idea to other models, Qwen3-Next and Qwen4, and to
smaller Macs:
- a few Qwen models;
- hardware-specific code;
- dense weights treated apart from the routed experts.

It shares no code with DwarfStar. If you want those models on a big Mac, use DwarfStar. If you want an 80B model on
a 24 GB Mac, try this. More in [*The name, and DwarfStar*](docs/DS4_ADAPTATION.md#the-name-and-dwarfstar).

**How does it compare with llama.cpp, Ollama, LM Studio or MLX?**
- **llama.cpp,** at pinned commits, on the same files (Bartowski's IQ2_XXS, llama.cpp 7798007a2 of 2 September 2026):
  - on an M4 Max 48 GiB, Red Lite 0.5.0 decoded 86.2 tok/s (3 October 2026) against 72.5 (30 September): 19 % faster;
  - on an M4 Pro 24 GiB (release 0.5.0, 3 October 2026), 46.0 with every expert resident and 32.5 at the default
    limit, against the launcher's 36–38 of 2 September 2026.†
  - llama.cpp has since gained its own MoE expert cache (`--moe-cache-mib`, off by default). None of the llama.cpp
    numbers here uses it.
- **MLX** was measured on Qwen3-Coder-Next. The latest run (M4 Max 48 GiB, 8 October 2026): CF2 (2-bit, 19.3 GB) decoded 99.3 tok/s
  against 87–90 for mlx-lm 0.32.0 with its 3-bit file (32.5 GB), while MLX read the prompt faster (about 1,435 against
  1,070 tok/s) and used about twice the memory.
- **Ollama and LM Studio** were not measured.
- **What Red Lite adds:** its own expert streaming for Macs where the model does not fit, MTP speculative
  decoding, and tool calling for agents, all written for the Qwen models it runs.

**Which Mac do I need?**
- **Tested:** Apple Silicon with 24 GiB or more, on an M4 Pro 24 GiB and an M4 Max 48 GiB.
- **Built for but never run:** M1, M2 and M3 (the release binaries are built for M1 and later).
- **Not measured by the project:** 16 GiB (one user report is under [Limits](#limits)).
- **Disk:** 19.3 GB for the 24 GiB file, 31.7 GB for the 48 GiB one.

**Does it work with coding agents and the OpenAI API?**
Yes. `redlite serve --native` speaks the OpenAI chat API with tool calling (and, from 0.11.0, the Anthropic Messages
API on `POST /v1/messages`), and `redlite setup-pi` configures the pi coding agent. On harder tasks Qwen3-Coder-Next
at 2 bits passed 70 % against 83 % for the full-precision model
(dev62).

**Is the output the same as the original model?**
- **What the files are:** 2-bit quantizations (19.3 GB instead of 160 GB), so answers differ from the
  full-precision model. Red Lite's F2 file has a 6 % lower perplexity than the usual IQ2_XXS of the same size.
- **What matches:** the runtime gives the same tokens as llama.cpp on the same file, which is checked before a
  native change is merged, on a Mac that has the model.

## Measured performance

In short:
- **48 GiB, every expert resident** (M4 Max; Bartowski's IQ2_XXS unless named): decode is 31 % faster than llama.cpp
  7798007a2 measured the same day (90.9 vs 69.3 tok/s, release 0.9.2, 8 October 2026; in 0.5.0, on different
  days: 86.2 on 3 October against 72.5 on 30 September), 97 tok/s with MTP (dev45 build, median of six prompts, +20 % over
  the 80.6 of plain decoding in the same runs). Prompt ingestion went from 4×
  slower than llama.cpp (0.3.0) to on par. Qwen3-Coder-Next CF2: 99 tok/s decode and about 1,070 tok/s prompt
  ingestion (0.9.3), against 87–90 and 1,435 for MLX's 3-bit file (32.5 GB), measured the same day (dev76).
- **24 GiB, Qwen3-Coder-Next CF2 (M4 Pro, 0.9.3):** 35.7 tok/s with the 4 GiB cache, which uses about 5 GiB.†
  - **Every expert resident:** 59.1 tok/s after `redlite gpu-limit` (0.9.5) raises macOS's GPU limit. Prompts are
    ingested at 377 / 447 tok/s.
  - **Coding-agent sessions at 64K** (dev80, with `--kv f16`): 35–51 tok/s decode, against 17–25 with the 4 GiB cache.
- **24 GiB, Bartowski's IQ2_XXS (Instruct, M4 Pro, 0.9.3):** 37.6 tok/s with the 4 GiB cache, 53.3 with every expert
  resident. MTP added about 15 % on top of that (dev55: 46 → 52.7, identical output). The llama.cpp launcher gives
  36–38 (llama.cpp 7798007a2, 2 September 2026).†
- **Long prompts** (M4 Max, Red Lite CF2): ingestion / decode 513 / 48 tok/s at 62K tokens, 318 / 33 at 127K,
  174 / 22 at 256K (dev66). On the 24 GiB M4 Pro with the 4 GiB cache: 168 / 15 at 62K, 96 / 10.5 at 127K (0.8.0).†
- Why, and what did not work: [docs/FINDINGS.md](docs/FINDINGS.md). The charts are drawn from
  `benchmarks/charts.json` by `scripts/dev/make_charts.py`.

Charts: [decode](docs/img/decode_m4max.svg), [ingestion](docs/img/prefill_m4max.svg).

## Limits

- **Which files (Qwen3-Next).** The native runtime has been checked against llama.cpp on Bartowski's IQ2_XXS and
  IQ3_XXS of Qwen3-Next-80B-A3B-Instruct and of Qwen3-Coder-Next, and on Red Lite's own E3, F2, CF2, G2 and CG2
  files; for G2 and CG2 a few checks fail on near-ties (and, for G2, one wording test)
  (`docs/REDLITE_DEV64_48GB.md`,
  `docs/REDLITE_DEV85_CODING_M4MAX.md`). Routed experts may be IQ2_XS, IQ1_M, IQ3_XXS or IQ3_S; dense tensors
  F32, Q8_0, Q2_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S or IQ4_XS. Other files of the same model use
  more types and are not supported natively (the launcher handles them). The Qwen4 builds are listed under
  [Qwen4-35B-A3B](docs/QWEN4.md).
- **One or two sequences.** By default the server runs one request at a time (others wait in a FIFO queue) and
  keeps the state of the last conversation only: a request that extends it exactly reuses it, any other request
  resets the engine. With every expert resident, `--parallel 2` serves two at once (dev56).
- **Not for an untrusted network.** A few slow connections can keep the native servers from answering anyone else
  (`docs/REDLITE_DEV88_CLIENTS.md`, "Known limits").
- **Tested only on Apple M4 chips** (M4 Max 48 GiB, and M4 Pro 24 GiB† until 2026-12-20, when that test machine
  stopped being available; no new 24 GiB numbers since). The release binaries are built for M1 and
  later, and the Metal kernels compile on any Apple GPU, but M1, M2 and M3 have never run them.
- **macOS 27.0.1 GPU driver.** On macOS 27.0.1 (26A434) the Mac kernel-panicked in Apple's GPU driver
  (`IOGPUFamily`, same offset each time) while Red Lite ran Metal work: twice on an M4 Max, once on a user's M5 16 GB
  during a 26K-token prompt at a 32K context (issue #80). It never happened on macOS 26. Reported to Apple as
  FB25130929. Avoid running other GPU-heavy programs at the same time. Details: `docs/WHAT_DID_NOT_WORK.md`.
- **Full residency** (every expert on the GPU, GPU-routed decode) is automatic from 40 GiB of RAM. A 24 GiB Mac
  needs `redlite gpu-limit` first; at a 64K window the server then picks the half KV cache by itself.
- **Below 24 GiB** (for example a 16 GB M5): it runs with the experts streamed from the SSD. A user (issue #80, base M5 16 GB, Red Lite
  CF2) measured 22 tok/s in short answers and 15–17 in agent sessions with a 2 GiB cache (`--cache-mib 2048`) on 0.9.4.
  Nothing is validated there; `redlite chat` and `serve` say so and suggest a 2 GiB cache and contexts of 8K or less.
- **Throughput depends on the page cache.** On a machine whose page cache cannot hold the
  GGUF, expert misses become SSD reads. The expert prefetch (`RL_ENGINE_PREFETCH=0` turns
  it off) may help less there, or hurt.
- **Long contexts slow down decode.** Decode attention is linear in the position (split-K
  above 256 positions). Prompt ingestion does not slow down (dev30: tiled attention; ~890 /
  ~930 tok/s at 1100 / 8192 tokens with full residency on the M4 Max).
- **Quantization.** IQ2_XXS is a very low-bit quantization. Red Lite reproduces llama.cpp
  on this file; it does not improve the file's quality.

## Problems?

Open an [issue](https://github.com/alfofire2/dwarfstar-red-lite/issues) and include:

- the output of `redlite doctor`: Mac model, chip, RAM, macOS version, GPU limit and which binaries were found;
- the command you ran and its full output;
- the model file (`redlite models` lists the known ones).

The project has only tested Apple M4 chips (a user's report from an M5 is issue #80). A report from an M1, M2 or M3
Mac is useful even when everything works: say which chip it was and paste the `--stats` line of one answer.

## More

| Page | What it holds |
| --- | --- |
| [Installing Red Lite](docs/INSTALL.md) | the Command Line Tools message, the release tarball, the source build |
| [Using the native runtime](docs/USAGE.md) | MTP, the GPU limit, long contexts, steering, model files, chat and server defaults, the two runtimes |
| [Coding agents](docs/CODING_AGENTS.md) | pi with Qwen3-Coder-Next, and the agent results |
| [Qwen4-35B-A3B](docs/QWEN4.md) | the two engines, what to download, `redlite delegate`, measurements |
| [Performance records](docs/PERFORMANCE_RECORDS.md) | the method, tables by release, the record files |
| [Correctness](docs/CORRECTNESS.md) | what is checked against llama.cpp and the CPU reference |
| [The launcher and the CLI](docs/LAUNCHER.md) | the tool list, the llama.cpp-based launcher, the command list |
| [Development](docs/DEVELOPMENT.md) | tests, the local CI, the release tarball |
| [DwarfStar adaptation](docs/DS4_ADAPTATION.md) | what was taken from DwarfStar, and the name |

## License

Red Lite's own code is MIT licensed. Third-party engines retain their upstream MIT
licenses and notices. See `NOTICE.md`.
