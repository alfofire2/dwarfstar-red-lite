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
limit; see *Faster answers with MTP*). If something fails, `redlite doctor` says what is missing.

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

The formula installs prebuilt binaries but has no Homebrew bottle, so Homebrew treats it as a source build and asks
for Command Line Tools that support your macOS. On 2026-12-21, on an M4 Max with macOS 27.0.1 whose Command Line
Tools were older than the system, `brew install redlite` fetched the 0.10.0 tarball, verified its checksum, then
stopped with "Your Command Line Tools (CLT) does not support macOS 27". The fix is Homebrew's: update the Command Line
Tools from Software Update, or reinstall them with `xcode-select --install`.

**Without Homebrew: the release tarball** (the same binaries and launcher; Python 3.10 or later for the launcher).
Download `redlite-0.11.0-macos-arm64.tar.gz` and its `.sha256` from the
[release page](https://github.com/alfofire2/dwarfstar-red-lite/releases/latest), then:

```bash
shasum -a 256 -c redlite-0.11.0-macos-arm64.tar.gz.sha256
tar -xzf redlite-0.11.0-macos-arm64.tar.gz
xattr -dr com.apple.quarantine redlite-0.11.0-macos-arm64   # only if macOS refuses to run a binary
export PATH="$PWD/redlite-0.11.0-macos-arm64/bin:$PATH"     # the native binaries
alias redlite="PYTHONPATH=$PWD/redlite-0.11.0-macos-arm64/python python3 -m redlite.cli"   # the launcher
python3 -m venv ~/.redlite/venv && ~/.redlite/venv/bin/pip install -U huggingface_hub
export PATH="$HOME/.redlite/venv/bin:$PATH"   # redlite download calls hf
redlite doctor
```

To keep the first `export` and the `alias`, put them in `~/.zshrc` with the folder's full path in place of `$PWD`; the
venv's `export` is only for a shell that runs `redlite download`, and kept there it would put the venv's `python3` and
`pip` ahead of your own. Models
go to `~/.redlite/models` (`REDLITE_MODELS` changes it). `INSTALL.md` in the tarball says the same.

**From source:**

```bash
git clone https://github.com/alfofire2/dwarfstar-red-lite && cd dwarfstar-red-lite
make native                     # builds .deps/redmetal/ and runs the model-free self-tests
python3 -m pip install -U huggingface_hub && ./bin/redlite download 24gb --dir models   # the Red Lite F2 mix (dev58)

M=models/Qwen3-Next-80B-A3B-Instruct-RedLite-F2.gguf   # or Bartowski's: redlite download bartowski-24gb
.deps/redmetal/redlite-generate $M --prompt "Explain in one sentence why the sky is blue." --stats
./bin/redlite chat --stats      # persistent terminal chat; /reset, /help, /quit; Ctrl-C stops an answer
./bin/redlite serve --native $M --port 8080    # /v1/chat/completions (OpenAI: SSE, tool calling), /v1/messages (Anthropic), /v1/models
./bin/redlite serve --native $M --parallel 2   # dev56: two requests at once, decoded in one pass (every expert resident)
.deps/redmetal/redlite-engine info $M          # layout, and the cache that holds every expert of this file
```

**Faster answers with MTP (every expert resident).** `./bin/redlite download mtp --dir models` fetches the 2.26 GiB
multi-token-prediction head. When it sits in `models/` and every expert is resident, `redlite chat` and
`redlite serve --native` decode speculatively: one extra token is drafted and checked per step, and the
answer is **exactly** the one plain decoding gives, with any sampler. Typical gain: +8 % (creative prose) to
+30 % (code, arithmetic). `--no-mtp` turns it off.

**24 GiB Macs: raise the GPU limit for +42–66 %.†** macOS lets the GPU use 17.76 GiB on a 24 GiB Mac, just under
what every expert needs. `./bin/redlite gpu-limit` (dev79) raises it to the value the model in `models/` needs, with
`sudo`; `--boot` keeps it at every restart (a LaunchDaemon) and `--off` restores the macOS default. The limit is a
ceiling, not a reservation. `redlite chat` and `redlite serve --native` then keep every expert resident and use MTP
when its head is in `models/`; with the bounded cache they suggest the command:
- on an M4 Pro 24 GiB† with Red Lite 0.9.3: CF2 35.7 → 59.1 tok/s, Bartowski's IQ2_XXS 37.6 → 53.3 tok/s; MTP adds
  about 15 % on the Instruct files (dev55);
- footprint about 18–20 GiB, so close other heavy apps;
- **long contexts** (dev55): the prefill chunk and MTP are sized to the limit, so a 32K context runs (without MTP).
  Below 40 GiB, MTP is skipped for answers starting past 8,192 positions, where it stops paying;
- by hand: `sudo sysctl iogpu.wired_limit_mb=21741` (until the next reboot); `redlite doctor` shows the limit in
  use and the one each model needs.

**Long contexts in less memory: `--kv f16`** (dev75). `redlite chat` and `redlite serve --native` take `--kv f16`
to keep the attention cache in half precision: 24 KiB per position instead of 48 (1.5 GiB instead of 3 at 64K),
and decode +9 % at 32K and +13 % at 64K on the M4 Max. On a 24 GiB Mac at the raised GPU limit it lets MTP run
with a 32K context. Answers can differ slightly from the default float cache (dev74), so it is opt-in.

Details: `docs/REDLITE_DEV51_24GB_DECODE.md`, `docs/REDLITE_DEV55_LONG_CONTEXT_24GB.md`.

**Use with a coding agent** (dev59, dev60). The server speaks OpenAI tool calling, so agents such as
[pi](https://github.com/earendil-works/pi) work against it with a configuration file only.
- **Measured:** five scripted coding tasks, three runs each:
  - Qwen3-Coder-Next IQ2_XXS passed 15 of 15 on the M4 Max and 14 of 15 on the M4 Pro 24 GiB†;
  - Red Lite F2 passed 15 of 15 on the M4 Pro 24 GiB, at 6–29 s per task.
- **State reuse:** each turn reuses the engine state, so the agent's long system prompt is read once per task.
- **Harder tasks on this repository** (dev62): Qwen3-Coder-Next passed 70 % and F2 50 %, against 83 % for the
  full-precision model through Qwen's API. For agents, use the coding model.
- **Red Lite CF2** (dev63), the Qwen3-Coder-Next file of `redlite download coder`: 12 of 12 harder tasks on both the
  M4 Pro 24 GiB and the M4 Max, against 7 and 10 for Bartowski's IQ2_XXS, with no task over 270 s.†
- **A 64K context window** (dev65): on the M4 Max, CF2 passed 16 of 18 harder tasks with a 64K window and 10 of 18
  with 32K; the agent loses earlier turns when the window fills. `setup-pi` writes 64K. On a 24 GiB Mac 64K no longer
  fits next to every expert with the float KV cache, so the server streams experts from the SSD (slower).
- **24 GiB Macs, every expert resident at 64K** (dev80, dev83): after `redlite gpu-limit`, `redlite serve --native`
  picks the half KV cache by itself at 64K, the case where it is what lets every expert stay resident (`--kv f32`
  keeps the float cache). On the M4 Pro, two runs of the hard suite in this setup decoded
  at 35–51 tok/s and prefilled at 218–307 tok/s. With the 4 GiB cache the same suite gave 17–25 and 139–233 tok/s.†
  These two runs passed 5 of 6 tasks each, the 4 GiB runs 5–6 of 6. The half cache's outputs can differ slightly
  from the float one.
- **48 GiB Macs: Red Lite CG2** (dev85, `redlite download coder-48gb`, 31.24 GiB), G2's recipe on Qwen3-Coder-Next.
  On Aider's polyglot benchmark (127 Exercism exercises in Python, JavaScript, Rust and C++, two tries each) it
  passed 59.8 %, against 49.6 % for Bartowski's IQ3_XXS and 25.2 % for CF2. On the hard agent suite at 64K it passed
  all six tasks in both of two runs with no loop, against 5 and 4 of 6 for CF2. `redlite serve --native --coder` takes it on a 48 GiB Mac and
  CF2 below; every expert stays resident up to about 96K positions.
- **Temperature 0.3:** the 2-bit Coder looped (the same tool call until the time limit) 4 times in 36 sessions at
  0.7 and above, never at 0.3. `redlite setup-pi` sets 0.3 for the agent; chat keeps 0.7.
- **`--parallel 2`** gains only 2–5 % with agents.
- Details: `docs/REDLITE_DEV60_CODING_AGENT.md`, `docs/REDLITE_DEV62_AGENT_TESTS.md`,
  `docs/REDLITE_DEV63_CODER_QUANT_SAMPLING.md`, `docs/REDLITE_DEV85_CODING_M4MAX.md`.

```bash
npm install -g @earendil-works/pi-coding-agent       # pi itself (Node.js: brew install node)
redlite download coder                                # Red Lite CF2, Qwen3-Coder-Next (19.3 GB)
#   on a 48 GiB Mac: redlite download coder-48gb      # Red Lite CG2 (33.5 GB)
redlite setup-pi --port 8080                          # adds a "redlite" provider (temperature 0.3) to ~/.pi/agent/models.json
redlite serve --native --coder --context 65536 --port 8080   # the best Coder file in ~/.redlite/models for this Mac
#   on a 24 GiB Mac: redlite gpu-limit --boot once (the server then keeps every expert resident)
pi --provider redlite --model qwen3-next-80b-a3b-redlite
```

**Qwen4-35B-A3B, a local coding sub-agent (from release 0.10.0, dev86).** Qwen's December 2026 model (35B, 3B active,
thinking, a native 1M context), as Unsloth's UD-Q4_K_XL on llama.cpp, passed all six tasks of the hard agent suite in
both of two runs, as Red Lite CG2 did, in less than half the time (286 and 291 s a run, thinking on, temperature 1.0,
December 2026, against 710 and 984 s for CG2 on Red Lite, temperature 0.3, October 2026, both on the M4 Max); no
measurement shows it stronger on harder work. Red Lite serves it behind the same OpenAI API and hands it coding tasks
for a planner such as Claude Code: the planner plans and reviews, the local model writes. Everything about Qwen4 was
measured on an M4 Max 48 GiB. Nothing was measured on 24 GiB, and nothing can be until another 24 GiB Mac is available
(the M4 Pro test machine is gone since 2026-12-20).

- **Two engines, one API.** `redlite serve --qwen4` runs a pinned llama.cpp: the default, faster with two MTP
  drafts, with a 262,144-token context. `redlite serve --qwen4 NAME --native` runs Red Lite's own Metal runtime
  (`redlite-qwen4-server`): no third-party engine, a 131,072-token context on a Mac of 40 GiB or more (65,536
  below; from 0.11.0, 65,536 everywhere before), the same reasoning and tool calls (its chat template renders
  llama.cpp's text and control tokens on 10 conversations). From 0.11.0 this native server also answers the
  Anthropic Messages API (`POST /v1/messages`). After 0.11.0 (on `main`, in no release yet) it also counts tokens and
  replaces an image, which it cannot read, with a line of text; pi and Claude Code each finished small tasks on it, the
  two official Python SDKs were run on its server code with a fake model only.
- **What to download on a 48 GiB Mac.** For llama.cpp: `redlite download qwen4` (Unsloth's UD-Q4_K_XL, both parts,
  36.2 GB) and `redlite download qwen4-mtp` (the MTP head, 2.0 GB). For `--native`: `redlite download qwen4-ista-iq3s`
  (ISTA-DASLab's IQ3_S, 16.6 GB, the file the native runtime is measured on). That build comes without its n-gram
  table and borrows the one of any other build in `models/qwen4/` (the `qwen4` download has one), or take
  `redlite download qwen4-table` (11.5 GB). Without a name `serve --qwen4` picks UD-Q4_K_XL (with `--native`,
  after 0.11.0, ISTA IQ3_S when it is there); any other build is served by name. The other builds and how they
  compare: `docs/REDLITE_DEV86_SUBAGENT.md`, section 3.
- **Installed copy or checkout.** Homebrew and the release tarball carry the launcher, `redlite-qwen4`,
  `redlite-qwen4-server` and the `redlite-worker` skill, but not Qwen4's llama.cpp. An installed copy serves with
  `--native`, or sets `REDLITE_QWEN4_LLAMA_SERVER` to a llama-server built at the commit `scripts/bootstrap_qwen4.sh`
  pins. From a checkout: `scripts/install.sh` (or `./bin/redlite`), `scripts/bootstrap_qwen4.sh` for llama.cpp,
  `make native` for the native server.
- **Ready?** `redlite doctor` lists the Qwen4 pieces: `qwen4_llama_server` (llama.cpp) and
  `native_redlite_qwen4_server` (`--native`) should say READY for the engine you use, `pi` OK, and `worker skill`
  `global` once `redlite setup-claude-code` ran.

```bash
scripts/bootstrap_qwen4.sh                 # checkout only, once: the llama.cpp that knows Qwen4
redlite download qwen4 && redlite download qwen4-mtp     # 36.2 GB + 2.0 GB
redlite serve --qwen4 --port 8080          # thinking on, MTP, 262144 context on a 48 GiB Mac; Ctrl-C stops it
# an installed copy, or Red Lite's own runtime (make native first in a checkout):
#   redlite download qwen4-ista-iq3s && redlite download qwen4-table     # 16.6 GB + 11.5 GB
#   redlite serve --qwen4 ista-iq3s --native --port 8080
npm install -g @earendil-works/pi-coding-agent   # once: pi, the coding agent (also what redlite delegate drives)
redlite setup-pi --qwen4 --port 8080 && pi --provider redlite-qwen4 --model qwen4-35b-a3b   # --context 131072 for --native
# the local model as a sub-agent that writes code (docs/REDLITE_DEV86_SUBAGENT.md):
redlite delegate --cwd PROJECT --session NAME "the task, with how to verify it"
redlite setup-claude-code                  # Claude Code plans and reviews, Qwen4 writes through redlite delegate
```

**`redlite delegate`** hands one task to the model through pi and prints a short report: `DELEGATE DONE`, the
model's own summary, the files it changed and the run's numbers.
- **The server.** It uses the server on its port (8080) when that one serves Qwen4, and refuses any other. When nothing answers, it starts
  `redlite serve --qwen4` in the background (llama.cpp, the default build or `--build NAME`, context 131072) and logs
  to `~/.cache/redlite/qwen4-server-8080.log`. With the model files in the file cache that server answered after 3 to
  17 s; a first start that reads them from the SSD is not measured. On 2026-12-21,
  `redlite delegate --cwd DIR --build ista-iq3s --idle-unload 300 "TASK"` started its own server and fixed a failing
  test file in 13 s.
- **It stays loaded.** A server `delegate` started keeps running after the task, with the model in memory (24.6 GiB
  resident for ISTA IQ3_S, 28.5 for UD-Q4_K_XL at a 65536 context), until you stop it or, with `--idle-unload
  SECONDS`, until it has had no request for that long; the next request then loads it again (1.5 to 1.9 s with the
  files in the file cache, llama.cpp). After 0.11.0 the native server has the option too (`--native`; with `--state-dir`
  it keeps the conversation): 24.6 GiB loaded, 0.2 unloaded (ISTA IQ3_S, M4 Max 48 GiB, 2026-12-25).
- **One server per port, or a login service** (after 0.11.0). `serve --qwen4` refuses a busy port before it loads the
  model. `redlite service install -- --qwen4 NAME [--native] --api-key-file FILE` starts the server at login; it is
  tested with fakes and a dry run and was never installed on a Mac (`docs/REDLITE_DEV88_SERVICE.md`).
- **Stop a server** with Ctrl-C in its terminal. One in the background, as `delegate` starts it:
  `kill $(lsof -t -iTCP:8080 -sTCP:LISTEN)`. With the login service installed, `redlite service uninstall` stops it;
  a `kill` lasts until the next login or `redlite delegate`.
- **From an installed copy** the server `delegate` would start needs Qwen4's llama.cpp and exits at once without it
  (`DELEGATE FAILED` and the log path). Up to 0.10.1: start `redlite serve --qwen4 ista-iq3s --native` yourself
  first. From 0.11.0: `redlite delegate --native --build ista-iq3s ...` (or `REDLITE_DELEGATE_NATIVE=1`) starts the
  native server itself, with its default context (131072 on a Mac of 40 GiB or more, 65536 below) as the window pi
  is told, and `--state-dir DIR` for its checkpoints.
- **API key.** Up to 0.10.1 `delegate` sends none, so it cannot use a server started with `--api-key-file`.
  From 0.11.0: `redlite delegate --api-key-file FILE` gives the path to a server it starts and to pi, which reads the
  key at request time; `delegate` never opens the file (`docs/REDLITE_DEV86_SUBAGENT.md`, section 2).
- **Exit codes:** 0 done, 124 time limit, 125 loop guard, 126 a hung tool call, 123 an answer cut at the output
  limit, 1 nothing could start (pi missing,
  no server) or another server holds the port, 130 or 143 interrupted (after 0.11.0);
  `redlite delegate --help` lists every option.

**Measured on the M4 Max 48 GiB:**
- **llama.cpp at 3a4d304, Unsloth's UD-Q4_K_XL with the MTP head:** 106 tok/s decode, 880 to 915 tok/s prompt ingestion, a
  262,144-token context (three passphrases found in a 251K-token prompt, decode still 88 tok/s there). The hard agent
  suite: all six tasks in both of two runs, about 290 s per run, where CG2 takes 710 to 984 s.
- **Red Lite's own runtime, ISTA-DASLab's IQ3_S, every expert resident:** it matches its CPU reference on two Qwen4
  files over short prompts and on this one over 2551 tokens. Release 0.10.1: about 71 tok/s decode without MTP, a
  1546-token prompt read at about 850 tok/s; with the MTP drafts (the greedy text unchanged) about 85 tok/s on code
  and 77 on prose; past 2048 positions about 67 tok/s at a 20K-token prompt, 78 with the draft, and such a prompt
  read at about 730 tok/s. llama.cpp on the same file decodes 78 tok/s without its MTP draft and about 105 with it,
  and reads a 3440-token prompt at about 1190 tok/s. Through pi the hard suite took 287 s for 5 of 6 tasks at 71
  tok/s decode, where llama.cpp with UD-Q4_K_XL took
  286 and 291 s for 6 of 6 in two runs, at 100 tok/s. So llama.cpp stays the default.
- **The same runtime in release 0.11.0 (dev87, macOS 27.3.1, the same texts):** about 74.5 tok/s without MTP, 92.6 on code
  and 83.3 on prose with one draft; a 9744-token prompt read at about 1080 tok/s and a 19,466-token one at about
  1030. Two drafts per pass (`--mtp-depth 2`) alone gain about 3 % as the geometric mean of eight kinds of request
  and lose about 3 % on Italian prose. `--mtp-pmin1 0.7` does not verify a first draft the block is unsure of (one
  plain step, the same ids); with it two drafts are at or above one draft on all eight requests (geometric mean
  +5.2 % and +4.8 % in two series: code 93 to 99 tok/s, a file rewrite 98 to 105, Italian 72.3 to 74.1, English prose
  level), so `redlite serve --qwen4 --native` starts the server with both (`docs/REDLITE_DEV87_GATE.md`). The prompt
  speeds above are of a repeated prompt; a text the machine had not read was read at about 820 tok/s, because its
  n-gram table rows came from the SSD. With the table kept in the page cache such a text is read at about 990 tok/s
  and decoded 5.6 % faster by a server just started; an hour of agent work showed no gain, the system took a third of
  the table back (`docs/REDLITE_DEV87_TABLE.md`). Context 131072: the server peaks at 26.2 GiB (22.8 at
  65536, 26.0 before an unused copy of the state was removed), a 128K-token prompt is read in 173 to 235 s and
  three codes hidden in it are found; Metal matches the CPU reference from a state copied at positions 65,500 and
  131,000 (`docs/REDLITE_DEV87_DECODE.md`, `docs/REDLITE_DEV87_CONTEXT.md`). After 0.11.0 a 21.6K-token prompt peaks
  at 26.0 GiB (median of three, 2026-12-25), or 21.2 with the opt-in `RL_QWEN4_GROW=16384`, whose speed is not settled
  (`docs/REDLITE_DEV88_MEMORY.md`). After a 109K-token prompt the answer
  is written at 80.8 tok/s with two drafts (77.7 before a decode step's block scores moved to a matrix kernel; no
  change after 29K tokens; `docs/REDLITE_DEV87_INDEXER.md`). With the opt-in `--kv f16` (K/V stored
  as half, not parity-exact, no faster) a 254K-token prompt at context 262144 peaks at 27.4 GiB and the three codes
  are found (`docs/REDLITE_DEV87_KV16.md`).
- **Both engines on the same day (dev87, 2026-12-23, M4 Max, ISTA IQ3_S, macOS 27.3.1):** without drafts the native
  runtime decodes code at 74.6 tok/s and llama.cpp 3a4d304 at 76.2, with one draft 93 and 95, with two 98 and 111
  (rewriting a file: 104 and 120). A three-token pass costs the native runtime about 28.5 ms and llama.cpp 24.5; one
  step and a two-token pass cost the same on both. The xhard agent suite (ten tasks, 360 hidden tests) through the
  native server with one draft at a 131072 context: 8 of 10 tasks twice; llama.cpp with two drafts 7 and 8 of 10, at 96
  to 100 tok/s of decode against 78 to 80 (later native runs with two drafts passed 6 to 10). The GPU energy per token
  is the same (0.41 to 0.44 J) and the whole Mac draws about 100 W under either. llama.cpp stays the default; `--native`
  keeps the same ids at any draft count and restores prompts from `--state-dir` (`docs/REDLITE_DEV87_ENGINES.md`).
- Plan of the native port and all numbers: `docs/REDLITE_DEV86_QWEN4_PLAN.md`.

**Steering** (dev52). Turn the model's style or topic with a vector added to its residual stream:

```bash
python3 scripts/dev/steer_extract.py $M --pos POS.txt --neg NEG.txt --layer 24 --out v.f32   # two prompt sets
./bin/redlite chat --steer v.f32 --steer-layers 12-23 --steer-strength 0.3    # /steer S changes it during the chat
```

- `--steer-tokens N` steers only the start of each answer.
- Typical strengths are 0.2–0.5 over 8–12 layers; more breaks the text.
- Exact with MTP.
- The server takes it too: `redlite serve --native $M --steer v.f32 …` (dev55).
- Details and an example: `docs/REDLITE_DEV52_STEERING.md`.

**A better 24 GiB file** (dev54, dev58): [alfodaniello/Qwen3-Next-80B-A3B-Instruct-RedLite-GGUF](https://huggingface.co/alfodaniello/Qwen3-Next-80B-A3B-Instruct-RedLite-GGUF).
- **F2** (dev58), the same size as Bartowski's IQ2_XXS (19.32 GB):
  - the dense projections every token reads at Q4_K instead of 2-bit;
  - IQ2_XS experts on layers 40–47.
- **Perplexity:** 16.370 (Bartowski's scheme) → 16.216 (E3, dev54) → **15.379 (F2)**.
- **Answers identical to Qwen's API:** 2 / 4 / 5 of 235.
- **Speed:** plain decode 3 % slower than E3; with MTP on a 24 GiB Mac as fast or faster.†
- `redlite download 24gb` fetches F2 (`e3` the previous file), and `redlite chat` prefers it.
- Details: `docs/REDLITE_DEV54_QUANT_MIX.md`, `docs/REDLITE_DEV58_DENSE_PRECISION.md`.
- **Higher quality on 24 GiB** (dev61): the 48 GiB file (`redlite download 48gb`, IQ3_XXS, perplexity 14.29)
  streams from the SSD with the 4 GiB cache at 29 tok/s on an M4 Pro† (F2: 34). Pass its path:
  `redlite chat …/Qwen_Qwen3-Next-80B-A3B-Instruct-IQ3_XXS.gguf`.

**Long prompts that come back.** `--state-dir DIR` (generate and server) saves the engine state of a prompt's
prefix to disk; the next run, or a restarted server, with the same prefix skips its ingestion. A restored
session is bit-identical to a cold one.

On a Mac with 40 GiB or more, put Bartowski's `Qwen_Qwen3-Next-80B-A3B-Instruct-IQ3_XXS.gguf`
in `models/` too (`redlite download 48gb`): `redlite chat` then picks it (see *Chat defaults*).

**48 GiB Macs: Red Lite G2** (dev64, `redlite download 48gb-g2`, 31.24 GiB). IQ3_XXS with IQ3_S experts on more
layers: perplexity −0.65 % on text and −1.4 % on code, the same decode speed with MTP (90.7 against 89.3 tok/s on the
M4 Max), parity checks passed. `redlite chat` prefers it when it is present. With 25K-token prompts it fills the Mac:
prompt ingestion varied from 401 to 676 tok/s with swapping, IQ3_XXS stayed at 596–638. Above about 13.5K positions
of context `chat` and `serve` run it without MTP. Details: `docs/REDLITE_DEV64_48GB.md`. A release tarball of
the native binaries is built by `scripts/package_release.sh`.

**Chat defaults.**

- Model (when no path is given): the best file in `models/` for this machine — G2, then IQ3_XXS,
  when RAM ≥ 40 GiB and its experts plus dense weights plus the context's KV cache stay below 70 % of RAM
  (with MTP, its head too, or MTP is turned off); else F2, E3 or IQ2_XXS.
- Context: 4096 positions (`--context`).
- Answer length: 256 tokens.
- Temperature: 0.7 (`--temperature 0` is greedy and deterministic).
- Expert cache: with 40 GiB or more, every expert of the file resident and preloaded,
  sized from the file's expert payload (17,316 MiB for IQ2_XXS, 28,800 MiB for IQ3_XXS since dev37;
  `--cache-mib full` in the binaries); tokens are then routed on the GPU in one command
  buffer. Otherwise 4096 MiB.
- Prompts are ingested by a batched prefill in chunks of 2048 tokens (`--batch`); with a
  bounded cache a larger chunk means fewer expert reloads (dev34).

**Sampler.** It follows llama.cpp's chain (top-k → top-p → min-p → temperature) with the
same arithmetic. min-p is off by default here and 0.05 in llama.cpp.

**Server.** Requests run one at a time in arrival order (FIFO queue, `--queue`); `/health`
answers meanwhile. A request that continues the previous conversation exactly reuses the
engine state and only ingests the new tokens (second-turn first token 3.8 s → 0.17 s on
an 1185-token conversation); any other request resets. `stop` sequences are supported.

## FAQ

**Can I run an 80B model on a 24 GB Mac?**
Yes, this one. Qwen3-Next-80B-A3B is a sparse mixture of experts: a token uses about 3B of its 80B parameters.
- **Default:** Red Lite keeps about 1.4 GiB of dense weights and a 4 GiB expert cache in memory and reads the rest
  from the SSD. That gives 34 tok/s on an M4 Pro 24 GiB with F2 (4 October 2026)†, with nothing to configure.
- **Raised GPU limit:** with `sudo` (see *24 GiB Macs* above) every expert stays on the GPU: 45 tok/s, 49–58 with
  MTP.†

**How is it different from DwarfStar?**
[DwarfStar](https://dwarfstar.sh/) ([antirez/ds4](https://github.com/antirez/ds4)) by Salvatore Sanfilippo runs
DeepSeek V4 and GLM on large Macs. Red Lite applies the same idea to other models, Qwen3-Next and Qwen4, and to
smaller Macs:
- a few Qwen models;
- hardware-specific code;
- dense weights treated apart from the routed experts.

It shares no code with DwarfStar. If you want those models on a big Mac, use DwarfStar. If you want an 80B model on
a 24 GB Mac, try this. More in *The name, and DwarfStar*.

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

## What runs

- **Model:** Qwen3-Next-80B-A3B-Instruct (Qwen4-35B-A3B has its own paragraph under [Install](#install)).
  - **24 GiB Macs:** Red Lite's F2 file (19.3 GB, `redlite download 24gb`), or the reference file it was validated
    against, Bartowski's `Qwen_Qwen3-Next-80B-A3B-Instruct-IQ2_XXS.gguf` (17.97 GiB).
  - **48 GiB Macs:** Bartowski's `…-IQ3_XXS.gguf` (29.55 GiB, perplexity 14.29), with every expert resident, or
    Red Lite G2 (31.24 GiB, perplexity 14.20, `redlite download 48gb-g2`).
  - **Since dev42 also `Qwen/Qwen3-Coder-Next`:** same architecture, Bartowski IQ2_XXS / IQ3_XXS, validated against
    llama.cpp, and Red Lite CF2 (dev63, `redlite download coder`).
- **Hardware:** Apple Silicon, macOS only. Designed for 24 GiB of unified memory, and
  developed since September 2026 on a 48 GiB M4 Max.
- **Goal:** run an 80B-total / 3B-active sparse MoE locally without pretending that the
  whole model fits in memory.

Qwen3-Next has 48 layers: 36 Gated DeltaNet blocks and 12 full-attention blocks, each
followed by a 512-expert MoE that selects 10 experts per token. Only about 1 GiB of the
weights is dense. The other ~17 GiB are routed experts, of which a token touches about
3%. Red Lite keeps the dense part resident and treats the experts as a cache.


### Two runtimes

| | **Native runtime (0.3 and later)** | **Launcher (0.2)** |
|---|---|---|
| What runs the model | Red Lite's own C11 / Objective-C / Metal implementation of the Qwen3-Next graph and, from 0.10.0, of the Qwen4 graph | a pinned llama.cpp (Metal), or a pinned CPU mmap runtime for oversized models |
| Memory model | dense weights mapped in place; routed experts in a bounded LRU cache (`--cache-mib`, 4 GiB on 24 GiB machines) or all resident (`--cache-mib full`) | whole model resident, or CPU mmap with bounded expert residency |
| Entry points | `redlite chat`, `redlite serve --native`, `redlite-generate`, `redlite-server`; for Qwen4 `redlite serve --qwen4 NAME --native`, `redlite-qwen4-server` | `redlite plan / run / serve / bench`; for Qwen4 `redlite serve --qwen4` (the default engine) |
| Correctness reference | pinned llama.cpp, used as a test oracle only and never linked | llama.cpp itself |
| Validated on | Qwen3-Next: M4 Max 48 GiB, and M4 Pro 24 GiB until 2026-12-20 (no longer available). Qwen4: M4 Max 48 GiB only | Qwen3-Next: M4 Pro 24 GiB (no longer available). Qwen4: measured on the M4 Max 48 GiB only |

## Measured performance

<p align="center">
  <img src="docs/img/decode_m4max.svg" alt="Decode speed on the M4 Max by release, with the llama.cpp reference">
  <img src="docs/img/prefill_m4max.svg" alt="Prompt ingestion of 8192 tokens on the M4 Max by release">
</p>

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
  ([FINDINGS, section 11](docs/FINDINGS.md#11-qwen4-as-a-local-sub-agent); clients, memory and idle unload after
  0.11.0: [section 12](docs/FINDINGS.md#12-the-local-server-in-daily-use)).
- Why, and what did not work: [docs/FINDINGS.md](docs/FINDINGS.md). The charts are drawn from
  `benchmarks/charts.json` by `scripts/dev/make_charts.py`.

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
| IQ2_XXS | 4 GiB, chunks of 512 | 47.77 tok/s | 545.8 tok/s | 645.6 tok/s | — |
| IQ3_XXS | full (29,376 MiB), chunks of 2048 | 63.39 tok/s | 786.0 tok/s | 860.3 tok/s | 68.54 / 861.3 / 900.7 |
| IQ3_XXS | 4 GiB, chunks of 512 | 43.8 tok/s (36.9–46.9) | 428.4 tok/s (401–509) | 588.3 tok/s | — |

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
[Limits](#limits)).

## Correctness

- **Greedy output** is token-identical to the pinned llama.cpp on the regression prompts,
  for both GGUFs (`scripts/regress_m4.sh MODEL`: 60 checks, all passed on IQ2_XXS on the M4 Max 48 GiB
  for release 0.11.0; on a file with another layout the 13 dense stage tools that only know the IQ2_XXS layout are skipped).
- **Logits** match llama.cpp: short context KL ≤ 1e-5 (IQ3_XXS: 1.4e-12); after an
  1100-token prompt max-logit difference ≤ 2.0 and KL ≤ 2e-2; at 4096 and 8192 positions
  every argmax agrees over 100 steps.
- **Dequantization.** The CPU reference decodes every quant type of both files
  bit-identically to ggml's own `to_float` (`scripts/dev/dequant_check.sh`).
- **Kernels.** Every kernel change is gated by a CPU-oracle parity run: a double-precision
  implementation of the same graph in the same process. Any router top-k divergence fails
  the gate.
- **Model-free tests.** The GGUF readers are fuzzed. The model-free tests run under
  ASan/UBSan (`make sanitize`), and so does a real chat turn. `scripts/dev/local_ci.sh` runs
  every model-free check before a merge.
- **What did not work:** `docs/WHAT_DID_NOT_WORK.md` lists every reverted attempt, trap and
  unreached target with its measurement.
- **Details:** `docs/REDLITE_DEV18_ENGINE.md` (the engine); `docs/REDLITE_DEV22_*` to
  `docs/REDLITE_DEV26_*` (0.3.0 performance); `docs/REDLITE_DEV28_*` to `docs/REDLITE_DEV32_*`
  (0.4.0).

## Limits

- **Which files (Qwen3-Next).** The native runtime has been checked against llama.cpp on Bartowski's IQ2_XXS and
  IQ3_XXS of Qwen3-Next-80B-A3B-Instruct and of Qwen3-Coder-Next, and on Red Lite's own E3, F2, CF2, G2 and CG2
  files; for G2 and CG2 a few checks fail on near-ties (and, for G2, one wording test)
  (`docs/REDLITE_DEV64_48GB.md`,
  `docs/REDLITE_DEV85_CODING_M4MAX.md`). Routed experts may be IQ2_XS, IQ1_M, IQ3_XXS or IQ3_S; dense tensors
  F32, Q8_0, Q2_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S or IQ4_XS. Other files of the same model use
  more types and are not supported natively (the launcher handles them). The Qwen4 builds are listed under
  [Install](#install).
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

## Tools

| Status | Tools |
|---|---|
| **Product** | `redlite chat`, `redlite serve --native`, `redlite-generate`, `redlite-server`, `redlite-engine` (`info`, `tokenize`, `logits`, `parity`, `prefill`, `kernel-selftest`) |
| **Qwen4** (0.10.0) | `redlite serve --qwen4 [--native]`, `redlite delegate`, `redlite setup-claude-code`, `redlite setup-pi --qwen4`, `redlite-qwen4-server`, `redlite-qwen4` (`tokenize`, `generate`, `audit`, `parity`, `greedy`, `metal-parity`, `selftest`) |
| **Launcher** (0.2 path, M4 Pro-validated) | `redlite doctor / plan / run / serve / bench / sweep / bootstrap / download` |
| **Regression** | `scripts/regress_m4.sh`; `scripts/dev/quick_parity.sh`, `bench_m4.sh`, `long_positions.sh`, `sanitize_chat.sh`; the stage parity CLIs in `.deps/redmetal/` (`redlite-ffn`, `redlite-deltanet-*`, `redlite-attention*`, `redlite-decoder-stack`, `redlite-native topk-parity`, …). The stage CLIs validated each graph stage (dev9–dev17) and are kept as regression tools; `redlite-engine` supersedes them for inference. |
| **Legacy** | the Python streaming oracle `redlite-stream`, `redlite-ffn` (Python) and `redlite-topk` (dev1–dev8). It is frozen and kept as a numerical reference; its `--help` says so. |

# Launcher (0.2)

The sections below describe the llama.cpp-based launcher: the memory planner, the pinned
engines and the M4 Pro 24 GiB presets. It was field-validated on the 24 GiB M4 Pro (no longer
available since 2026-12-20; the records below stay as dated observations).

## Launcher (0.2): requirements and quick start

The launcher runs the pinned llama.cpp or the oversized-MoE CPU runtime instead of the native engine. For the native
runtime, see [Install](#install).

### Requirements

- Apple Silicon Mac (`arm64`)
- macOS
- Xcode Command Line Tools (`xcode-select --install`)
- CMake
- Git
- Python 3.10+
- Fast internal SSD strongly recommended for oversized mode
- Enough free disk for model + build trees

### 24 GB configurations

| Mode | Quant | Approx file size | Backend | Trade-off |
|---|---|---:|---|---|
| Fastest practical resident | IQ2_XXS | ~19.3 GB | Metal | Very low quant quality; M4 Pro 24 GiB field profile defaults to 4K, other unvalidated tight 24 GiB profiles remain at 2K |
| Slightly better quant | IQ2_XS | ~22.2 GB | SSD/CPU by default | Too tight for conservative 24 GB Metal budget |
| Quality profile | Q4_K_M | ~48.4 GB | SSD/CPU | Much better quant quality, heavy SSD traffic |

The planner uses the *actual GGUF file size*, not the marketing parameter count.

#### Field-validated M4 Pro / 24 GiB presets

For the 17.97 GiB Bartowski IQ2_XXS model on Apple M4 Pro 24 GiB:

- **2K:** conservative
- **4K:** default
- **8K:** experimental

A controlled sweep completed all three depths with zero observed swap growth†:

| Context | Prompt tok/s | Generation tok/s | Swap delta |
|---:|---:|---:|---:|
| 2048 | 258.8 | 38.0 | +0.00 GiB |
| 4096 | 247.2 | 36.4 | +0.00 GiB |
| 8192 | 236.7 | 36.9 | +0.00 GiB |

The planner still labels these fits `CRITICAL` because the estimated headroom remains below 1 GiB. See `docs/FIELD_VALIDATION_M4PRO_24GB.md`.

### Quick start

#### 1. Install the Red Lite CLI

```bash
git clone https://github.com/alfofire2/dwarfstar-red-lite && cd dwarfstar-red-lite
./scripts/install.sh
redlite doctor
```

Or without installing:

```bash
./bin/redlite doctor
```

#### 2. Build the two pinned engines

```bash
redlite bootstrap
```

This builds:

1. a Metal-enabled pinned `llama.cpp` for resident Qwen3-Next;
2. a CPU-only pinned Oversized MoE Runtime for mmap + bounded expert residency.

Dependencies are placed in `.deps/` and are not committed to this project.

#### 3. Download the 24 GB profile

```bash
python3 -m pip install -U huggingface_hub
redlite download bartowski-24gb --dir models
```

The `bartowski-24gb` alias selects Bartowski's IQ2_XXS build, the file the launcher was field-validated with.

For a higher-quality oversized model:

```bash
redlite download quality --dir models
```

#### 4. Ask the planner what to do

```bash
redlite plan models/Qwen_Qwen3-Next-80B-A3B-Instruct-IQ2_XXS.gguf
```

On the field-validated Apple M4 Pro / 24 GiB profile, the default is now:

```text
mode             : metal-resident
status           : CRITICAL
context          : 4096
budget pass      : YES
```

For other unvalidated tight 24 GiB machines, the planner remains conservative and may choose 2048.

For Q4_K_M the planner should choose:

```text
mode             : ssd-cpu
```

#### 5. Run locally

```bash
redlite run models/Qwen_Qwen3-Next-80B-A3B-Instruct-IQ2_XXS.gguf \
  -p "Write a small Python HTTP server and explain it." \
  -n 512
```

#### 6. Start an OpenAI-compatible server

```bash
redlite serve models/Qwen_Qwen3-Next-80B-A3B-Instruct-IQ2_XXS.gguf \
  --host 127.0.0.1 \
  --port 8080
```

Then call it as a normal local OpenAI-style endpoint:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local",
    "messages": [{"role":"user","content":"Hello from Red Lite"}],
    "stream": false
  }'
```

## CLI

```text
redlite doctor
redlite pressure
redlite models
redlite bootstrap
redlite download [NAME]      # a key or alias of redlite models (default 24gb)
redlite plan MODEL.gguf
redlite chat [MODEL.gguf]
redlite run MODEL.gguf
redlite serve MODEL.gguf
redlite bench MODEL.gguf
redlite sweep MODEL.gguf --contexts 2048,4096,8192
```

`redlite --help` lists the rest: `gpu-limit`, `setup-pi`, `serve --native` and `serve --qwen4`, `delegate`,
`setup-claude-code`, `service`; every subcommand takes `--help`.

### Override the execution path

```bash
redlite plan MODEL.gguf --mode metal-resident
redlite plan MODEL.gguf --mode ssd-cpu
```

Red Lite will reject a forced resident plan if its conservative RAM budget says the
model does not fit. `run`/`serve` expose `--force`, but it should be used only for
experiments.

## The name, and DwarfStar

Red Lite is an independent project, named after and inspired by [DwarfStar](https://dwarfstar.sh/)
([antirez/ds4](https://github.com/antirez/ds4)) by Salvatore Sanfilippo (antirez). It takes from DwarfStar its
narrow, hardware-aware philosophy and several ideas: MTP verify, steering, checking answers against the model maker's
API. It shares no code with it and is not affiliated with it.

**Why "Red Lite".** Red dwarfs are the smallest and coolest true stars, still burning hydrogen, and the most common
ones. DwarfStar Red Lite is the small red dwarf of the family: the same idea, made to fit the smallest Apple Silicon
Mac that can hold an 80B model, 24 GiB. The logo is that star, with one ray per model layer: the 12 long red rays are
the full-attention layers, the 36 short ones the Gated DeltaNet layers.

### Why not just call this a DwarfStar fork?

DwarfStar currently has its own narrow tensor layouts and model implementations for
DeepSeek V4 / GLM. Qwen3-Next is a genuinely different graph: Gated DeltaNet,
periodic full attention and a 512-expert MoE. Pretending that changing a model enum
would make DS4 compatible would be misleading.

Red Lite instead adapts the **DwarfStar design approach**:

- a few Qwen models, not a generic UI wrapper;
- hardware-specific defaults;
- asymmetric treatment of hot/dense tensors vs routed experts;
- SSD-backed execution when RAM is insufficient;
- integrated local CLI/server experience;
- deterministic, pinned inference engines.

For mathematical correctness of Qwen3-Next, the first usable release (0.2) delegated the
model graph/kernels to a pinned llama.cpp revision that already implements the
architecture. 0.3 adds the native runtime, whose hand-written Gated DeltaNet, attention and
MoE kernels were each validated against a CPU oracle and the pinned llama.cpp before
being used.

## What is and is not validated

This section covers the launcher. For the native runtime, see *Measured performance*,
*Correctness* and *Limits* above.

Red Lite has completed real field validation on an **Apple M4 Pro with 24 GiB unified memory** using the 17.97 GiB Bartowski IQ2_XXS build of Qwen3-Next-80B-A3B-Instruct.

Interactive Metal inference succeeded at 2K with observed generation throughput of roughly **30.7–40.7 tok/s**†. A later controlled sweep completed **2K, 4K and 8K with zero observed swap growth**, measuring approximately **38.0, 36.4 and 36.9 generation tok/s** respectively.

The Python control plane and memory-policy tests are also validated. The oversized Q4 path has no field record in this repository. Field numbers are observations, not guarantees: macOS memory pressure depends on other processes, context size, build revision and GGUF layout.

See:

- `docs/FIELD_VALIDATION_M4PRO_24GB.md`
- `benchmarks/m4pro-24gb-sweep-2026-09-02.json`

## Development

Run tests:

```bash
make test
```

`scripts/dev/local_ci.sh` runs the model-free checks (ruff, `make native`, `make sanitize`,
`make test`) on macOS or Linux; the hosted CI (`.github/workflows/ci.yml`) runs the same on every pull request and push
to `main`. Everything that needs
Metal or the model runs locally with `scripts/regress_m4.sh MODEL`.

Build a binary release tarball (Apple Silicon only; `-mcpu=apple-m1`, macOS ≥ 14):

```bash
scripts/package_release.sh          # dist/redlite-<version>-macos-arm64.tar.gz + .sha256 (binaries + python/redlite)
python3 scripts/dev/brew_formula.py <version>   # Formula/redlite.rb for that tarball; commit it after the release
```

What a release carries, from 0.10.0:

- The tarball has `bin/redlite-qwen4` and `bin/redlite-qwen4-server` next to the Qwen3 tools (all built with
  `-mcpu=apple-m1`; the script runs their model-free selftests) and `python/integrations/claude-code/redlite-worker`
  for `redlite setup-claude-code`.
- `brew_formula.py` writes a formula that also installs `python/integrations`, tests `redlite-qwen4-server --help`
  and the skill, and says in its caveats that Qwen4's llama.cpp is not installed (`REDLITE_QWEN4_LLAMA_SERVER`, or
  `--native`).
- Steps: bump `VERSION`, `pyproject.toml`, `redlite/__init__.py` and add the `## X.Y.Z` heading, merge, wait for the
  CI of `main`, then, each as its own command: `git pull`, `scripts/release.sh check X.Y.Z`,
  `scripts/release.sh build X.Y.Z`, one real-model answer with the tarball's binaries,
  `scripts/release.sh publish X.Y.Z --notes FILE` (read it, then add `--yes`), then the formula, then the bottle (the
  owner's step: `gh workflow run bottle.yml -f version=X.Y.Z -f dry_run=false` and the merge of its pull request). A
  release without that last step has no bottle.

Inspect the launch command without executing it:

```bash
redlite run MODEL.gguf --dry-run
redlite serve MODEL.gguf --dry-run
```

See:

- [`docs/FINDINGS.md`](docs/FINDINGS.md): results and charts;
- [`docs/README.md`](docs/README.md): every milestone, with what was measured where;
- [`docs/ROADMAP.md`](docs/ROADMAP.md);
- the launcher (0.2): [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/MEMORY.md`](docs/MEMORY.md),
  [`docs/BENCHMARK.md`](docs/BENCHMARK.md), [`docs/DS4_ADAPTATION.md`](docs/DS4_ADAPTATION.md);
- [`NOTICE.md`](NOTICE.md).

## License

Red Lite's own code is MIT licensed. Third-party engines retain their upstream MIT
licenses and notices. See `NOTICE.md`.
