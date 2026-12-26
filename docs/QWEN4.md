# Qwen4-35B-A3B

This page was part of the [README](../README.md).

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
