# Changelog

## Unreleased

**Memory (dev88).** The memory of the Qwen4 native runtime's context (`docs/REDLITE_DEV88_MEMORY.md`), measured on the
M4 Max 48 GiB on 2026-12-25 with ISTA-DASLab IQ3_S at context 131072.

- **A state that grows, opt-in:** `redlite-qwen4-server` and `redlite-qwen4` can take memory for the context in use
  (`RL_QWEN4_GROW=16384`; unset, the whole context at open, as before). A 21,579-token prompt peaks at 21.25 GiB instead
  of 26.02, outputs bit-identical. It is not the default: a full context peaks about 0.3 GiB higher while the state grows
  for the last time, and two of the plan's limits were missed (26.468 GiB against 26.4 with MTP; 0.323 GiB above the
  whole-context run without it, 0.1 allowed). Its cost in speed is not settled.
- **Four memory fixes, Qwen4 Metal:** the indexer's block scores are sized from the positions in use; an MTP input buffer
  replaced by a longer one is released; the attention partials of a context above 131072 take no more than at 131072; the
  copy to the CPU reference waits for the MTP block's steps in flight.
- **Two tools:** `scripts/dev/qwen4_ctx_mem.py` repeats the memory measurements of the Qwen4 server's context, and
  `scripts/dev/metal_buffer_probe.m` measures what a shared Metal buffer costs.

**Tokenizer (dev88).**

- **One very long word no longer holds a server for minutes.** The BPE merge loop rescanned the whole word for every
  merge. Words of 64 symbols or more are now merged with a heap, the same merges in O(n log n): on the Apple M4 Max /
  48 GiB (2026-12-25, one run each, other jobs running) a 200,000-letter word took 0.22 s against 664 s. The ids are
  the same as the scan's and as llama.cpp's on what was checked. `RL_TOK_HEAP_MIN=N` moves the threshold
  (`docs/REDLITE_DEV88_TOKENIZER.md`, check `scripts/dev/tokenizer_bpe_check.py`).

Pages, one help string and the site builder, after release 0.11.0; nothing in the runtimes changed.

- **The project site describes release 0.11.0.** The landing page's Qwen4 section and its two Qwen4 answers (the visible
  FAQ and the structured data) give the native server's defaults, the session state on disk, the Anthropic endpoint and
  the same-day comparison with llama.cpp, in place of the release 0.10 figures and of "experimental"; the chart of the
  two engines is shown next to the one of the five builds; the endpoint list names `/v1/messages`. The footer's build
  date was a literal from 2026-10-05: `scripts/dev/build_site.py` now writes the day of the build, as on the doc pages.
- **The README names the Anthropic Messages endpoint** (`POST /v1/messages` on both native servers, with its limits),
  which release 0.11.0 added and the README did not mention; `redlite serve --help` and the tarball's INSTALL text too.
- **Stale statements found by a sweep after the release:** the sub-agent guide said `redlite delegate` never starts
  the native server, listed only part of its options and gave its release 0.10 speed
  (`docs/REDLITE_DEV86_SUBAGENT.md`); section 11 of the findings said every number in it was llama.cpp; the docs index
  called the native Qwen4 port experimental; the chart of the two engines called the dev87 code unreleased; the Qwen4
  plan points to dev87 for what it lists as not done; the README called llama.cpp faster without saying it is with
  two drafts; the guide's option table and the 0.11.0 entry on cut answers named section 5 for the guards, which are
  section 6.
- **Corrections to the 0.11.0 notes** (here, in the roadmap and in the GitHub release notes; no number changes).
  They said every Qwen4 measurement was made on macOS 27.3.1: the session-state timings and the first measurements
  of 2026-12-22 were made on macOS 27.0.1, before the system update of that day, as `docs/REDLITE_DEV87_STATE.md` and
  `docs/REDLITE_DEV87_MTP.md` say. The launcher drafts two tokens only on a Mac of 40 GiB or more, like the 131072
  context; below it the server starts without drafts, as before. The first token in 0.3 to 1.2 s against 9.7 to 22 s
  is of a request whose prefix was stored, after a restart or after another conversation: a new question on the same
  system prompt restores the shorter system checkpoint and took 2.3 and 4.8 s, which the release notes did not say.
  "Level with llama.cpp without drafts and with one" holds on code (about 2 % apart); with one draft English prose is
  5 % behind and Italian prose 8 %. The xhard runs of 8 and 8 of 10 tasks had one draft per pass; with two drafts
  behind the gate the later runs gave 8, 10 and 6 of 10 (7 with `--kv f16`), where the summary named only the 6. The
  Anthropic endpoint was tried with one Claude Code task and not with an Anthropic SDK client, which the release
  notes left out.

**Clients of the native servers (dev88 track A).** `redlite-server` and `redlite-qwen4-server` for agent clients
(`docs/REDLITE_DEV88_CLIENTS.md`). Tested without a model, on the server core both share (fake backend; the two official
Python SDKs included). On a model, on the M4 Max 48 GiB on 2026-12-25: after the reviews, the Qwen4 server check (with
one `count_tokens` answer equal to the usage of the same body), its disconnect check and the Qwen3-Next server check
passed; before them, the Qwen4 state check, the disconnect check with two MTP drafts and the Qwen3-Next quick regression
(57 of 57, one MTP check skipped). Two agent clients each finished a small task on the Qwen4 server, one run each
(pi 1.3.0 through `redlite delegate`, Claude Code 2.1.330 on `/v1/messages`): the routes work, which says nothing about
quality or speed.

- **Pings during tool calls:** both servers ping a streaming client while the model writes a tool call; `redlite-server`
  now pings too (after 10 s of silence while it writes a tool call or waits in the queue; not while it reads a prompt).
- **Images and documents:** they and unknown content blocks no longer fail a request: the model reads a line saying that
  they were left out. Bodies may have 32 MiB (8 before), `\u0000` in a string of a request is read as U+FFFD, and a
  refused request leaves a line in the server's log.
- **Overflow and efforts:** a prompt that does not fit answers `prompt is too long: N tokens > M maximum`, the wording
  Claude Code's documentation lists for compaction; `redlite-server` no longer refuses a request whose `max_tokens` goes
  past the context (the answer stops at its end, as on the Qwen4 server); the Qwen4 server accepts the efforts minimal,
  medium and max.
- **Usage:** `/v1/messages` separates reused prompt tokens (`cache_read_input_tokens`) from new ones, so `input_tokens`
  alone is no longer the whole prompt; `stream_options.include_usage` is honoured.
- **Model information:** `/v1/models` reports `context_length`, `max_completion_tokens` (the context) and
  `default_max_tokens`, `GET /v1/models/ID` exists, `/health` reports version, model, context, queue length and whether a
  request runs (still without a key).
- **`POST /v1/messages/count_tokens`** on both native servers, with the server's own template and tokenizer, on the
  reader thread of its request (so up to 8 at once; a rendered prompt over 8 bytes per token of the context, and over
  1 MiB, is a 413).
- **A server without a key beyond loopback:** `redlite serve --native` and `redlite serve --qwen4` (llama-server) now
  print a warning on stderr and start as before; `serve --qwen4 --native` still refuses.
- **Clients that leave:** a client that disconnects is noticed within 250 ms of generation on every path, and one that
  stops reading is dropped after 30 s. Behaviour change: a client that shuts down only its sending side and waits for
  the answer now gets none, because TCP does not tell that from a client that exited. The Qwen4 server stops reading a prompt when its client leaves, and the same
  request again goes on from there.
- **Bounds on a request:** requests are read on up to 8 threads of their own, so a slow client no longer holds
  `/health` or other requests; a further connection waits in the listen backlog, and gets a 503 after 1 s without a free
  reader. The headers must arrive within 10 s; a body must keep arriving at 16 KiB per second and may fall behind by
  10 s (at worst 34 minutes for 32 MiB, with a valid key only); the body of a refused request is read for 1 s without a valid key, and otherwise while it keeps coming
  (at most 5 s of silence, 30 s in all). Before, one byte per second held the server and Ctrl-C did nothing. At most
  1,000,000 JSON values per body; refusal lines in the log are cut and limited; `Expect: 100-continue` is answered.
  Eight slow connections still occupy every reader until their deadlines, and the server is still not meant for an
  untrusted network.
- **`tests/test_native_server_sdk.py`** runs the official OpenAI and Anthropic SDKs against the server core.
- **`redlite serve --qwen4 NAME --native`** asks for a key also when `--host` beyond loopback comes through
  `--engine-args`.

**Release tools and CI (dev88 track F).** Tested without a model; on GitHub the new `ci.yml` passed on `main` and a dry
run of `bottle.yml` built a bottle of 0.11.0 and poured it on three macOS images without developer tools; no bottle was
published and no release was made with the script (`docs/REDLITE_DEV88_RELEASE.md`).

- **`scripts/release.sh check|build|publish`:** a release is refused from a branch other than `main`, a dirty or stale
  checkout, disagreeing versions, a missing changelog heading, a misplaced tag, an existing dist file or without a
  hosted CI pass.
- **Hosted CI:** pushes run only on `main` (pull requests as before), `main` runs are not cancelled, the three tests
  that were skipped run, the macOS job packages the release on `main`.
- **The hosted macOS job may take 90 minutes (60 before):** it takes 50 to 58 on GitHub's runner, and three runs of
  two pull requests without native changes were cancelled at the limit on 2026-12-26
  (`docs/WHAT_DID_NOT_WORK.md`). The job was not made shorter.
- **`scripts/dev/local_ci.sh` stamps every line of its logs with the time,** and the hosted macOS job prints the
  silences of 5 s or more in the logs of `make native` and `make sanitize`: where that job's time goes.
- **`redlite-qwen4-metal-test` writes its lines as they come, in a pipe too:** its output was buffered, so the hosted
  job showed each of its eight suites (281 to 333 s) as one silence before "Metal block choice test", a check that
  takes 0.1 s of a suite's 16 s on the M4 Max (`docs/WHAT_DID_NOT_WORK.md`). No check changed.
- **On a pull request the hosted macOS job runs the Qwen4 Metal test once, not three times**
  (`REDLITE_QWEN4_METAL_RUNS=default`, read by `scripts/build_qwen4_metal.sh`): a suite takes about five minutes on
  GitHub's GPU and `make native` ran six. The runs on the other kernels and with a state that grows in steps of 8
  are still done by a push to `main` and by every local build, `scripts/dev/local_ci.sh` included.
- **`main`'s macOS job was red at 1fc2525:** two tests waited 30 s for a fake server that Python's `HTTPServer` binds
  slowly on GitHub's macOS runner (it looks up the name of its address). The tests' fake servers bind without the
  lookup (`tests/quick_http.py`): `make test` on that runner went from 411 s to 188 s and passes.
- **A `bottle` workflow** (manual) builds and pour-tests a Homebrew bottle; `brew_formula.py` keeps a bottle block for
  the same tarball; the formula asks for macOS 14 or later.
- **Start-time checks:** below Python 3.10 the launcher stops with one line; `redlite doctor` warns on macOS older than
  14 and reports `macos` in `--json`.

**Login service and remote use (dev88 track B).** Tested without launchd and without a model; nothing was installed,
and the hand tests are the owner's (`docs/REDLITE_DEV88_SERVICE.md`).

- **`redlite service install | uninstall | status | restart | logs`:** `redlite serve --qwen4` as a login service
  (launchd). `redlite delegate` waits for a loaded service instead of starting a second server.
- **`--host localhost` is installed as `127.0.0.1`**, `--host ::1` is refused, and so are
  `--hf-token`, `-hft` and `--api...` options other than `--api-key-file`.
- **`uninstall` and `install` tell the truth about a job that stays loaded** (a failed `bootout`, a start that never
  answered, another server on the port); `delegate` names the options a running service overrides.
- **`redlite setup-pi --base-url URL`** for a server behind an HTTPS address, with the Tailscale Serve recipe
  (`docs/REDLITE_DEV86_SUBAGENT.md`).
- **Key files are checked before a server starts**, the same way for every engine: one line of 1 to 512 visible ASCII
  characters. With a key file that holds no usable line llama-server served without a key. `service install` refuses
  `--api-key`, and `service install` and `status` check that `/props` without a key answers 401.
- **No subcommand takes `--api-key`:** it is refused before argparse can print the key in an error line.

**Idle unload and one server per port (dev88 track B, B1 and B2).** The native Qwen4 server gives its memory back between
uses, and the launcher and `redlite delegate` no longer start a second server or leave one behind
(`docs/REDLITE_DEV88_SERVICE.md`). Checked with ISTA-DASLab IQ3_S on the M4 Max 48 GiB (macOS 27.3.1, 2026-12-25 and 26).

- **`redlite-qwen4-server --idle-unload S`**, also through `redlite serve --qwen4 --native` and `redlite delegate --native`: the
  model leaves memory after S seconds without a request and is loaded again for the next one; with `--state-dir` the
  conversation is kept. `/health` says `"loaded":false` meanwhile. One run on a held-back GPU with the files in the file
  cache: footprint 24.61 GiB loaded and 0.22 GiB unloaded, reloads of 2.6 to 2.8 s. A load that fits only by swapping is not
  noticed, and weeks of such cycles are not measured. `--idle-unload` without `--qwen4` is now an error; it used to be ignored.
- **The port and `--state-dir` before the model:** `redlite-qwen4-server` checks both before it loads, so a busy port or a bad
  directory fails at once. `redlite serve --qwen4` looks at the port before it starts either engine (exit 2), and an address
  that cannot be taken at all is named with its reason.
- **The native server as a login service:** `redlite service install -- --qwen4 NAME --native ...` is no longer refused.
  Tested with fakes and a dry run; it was never installed on a Mac.
- **Default build with `--native`:** `redlite serve --qwen4 --native` without a name takes the first build on disk, ISTA IQ3_S
  before the others: a Mac with both that file and UD-Q4_K_XL now runs ISTA IQ3_S (name `q4` for the old choice).
- **Nothing left behind:** `kill` of `redlite serve` stops the engine too; an interrupted `redlite delegate` (exit 130 or 143)
  stops pi, its commands and a server still loading. Two `delegate` calls start one server per port, and a port served by
  another model is refused.
- **Memory of a closed model:** a Qwen4 model closed and opened again in one process no longer leaves its attention state
  in memory (6.4 GiB at 131072 positions).
- **`redlite serve MODEL`** (llama.cpp) beyond loopback without a key prints the warning the other servers print.

**Public text (dev88 track G).** Text and tests only; nothing was measured (`docs/REDLITE_DEV88_PUBLIC.md`).

- **README and site corrected:** false and stale statements (which models run, what CI checks, the regression count,
  the checked files, the launcher quick start and others) now match the records in the repository.
- **Community files:** `SECURITY.md`, `CONTRIBUTING.md` and a hardware report form; `NOTICE.md` lists the IQ2_XXS grid
  copied from ggml.
- **Like for like:** headline speeds name their file, machine, release or date and llama.cpp commit; M4 Pro speeds are
  marked as dated observations of a machine that is no longer available.
- **`tests/test_public_text.py`** fails when an old sentence comes back, a documented `redlite` command no longer parses
  or an M4 Pro speed it knows about loses its mark.

**A check of the GPU before a measurement (dev88).** `scripts/dev/gpu_clamp.sh` runs a fixed GPU job for ten seconds
and reads what macOS's controllers did during it (the GPU's performance states, the state its boost controller asked
for, the states the thermal manager imposed, the peak-power target, the fans, the kernel's thermal power budget):
exit 0 when the GPU ran at what was asked, 1 when it ran more than one state below it. `scripts/dev/bench_m4.sh` and
`scripts/dev/xhard_run.sh` run it first and stop on a held-back GPU (`REDLITE_ANY_GPU=1` measures anyway);
`xhard_run.sh` also writes its verdict before and after a run. Written after a day of timings on a GPU the thermal
manager held at a third of its speed with the fans at 0 rpm (M4 Max, 2026-12-25, `docs/WHAT_DID_NOT_WORK.md`).
Both verdicts were seen on that Mac on 2026-12-26: held back at 08:30 (16.34 ms per job, mean state P6.7 against
P10 asked, fans at 0 rpm) and full at 10:15, thirteen minutes after a restart (11.59 ms per job, state P15, the
fans asked to turn).

**The GPU job lock follows the whole job (dev88).** Development tooling;
tested without a GPU or a model (`tests/test_gpu_job.py`).

- **`scripts/dev/gpu_job.sh` keeps the lock until the job's process group is empty** (a process the job moves to its
  own session is not seen). A TERM, INT or HUP to it goes to the job's whole process group, not only to its first
  process; what a job leaves running gets two seconds and a TERM; the job of a killed script is waited for. The lock
  names its holder and the job's group in a file name (`pid.PID.GROUP`), which the job itself writes before it starts,
  and a script removes the lock only by removing that file first, so it cannot take away a lock that has changed
  hands. A lock from before a restart of the Mac is taken over (tested with a made-up boot id, not a restart). Waits,
  takes, releases, take-overs and losses are logged next to the lock (`gpu.lock.log`). Written after a job ran twice
  without the lock on the M4 Max on 2026-12-26 (`docs/WHAT_DID_NOT_WORK.md`). A job started from a terminal now gets
  `/dev/null` as its input, and one started with any other input gets that input. A lock made by the script before
  this change is respected while that script lives, so the two versions can run side by side.

**Evidence tools (dev88 track E).** Tested with fake launchers, `pi` and `claude` scripts, without a model, except two
things run on the Apple M4 Max 48 GiB: a smoke of `xhard_run.sh` (one task per engine) and one run of the ten tasks per
engine at release 0.11.0, which ranks neither (`docs/REDLITE_DEV88_EVIDENCE.md`). Not run: the real `claude` CLI was
never started, so the `claude` and `alone` drivers are tested against fake scripts only.

- **`scripts/dev/xhard_run.sh`**, one command for a full agent run per engine. `agent_eval.py` records nothing for a
  task whose server stopped answering (exit 69) and refuses a task id that is not in the suite.
- **`redlite delegate`'s report** lists files that were already modified or that the worker committed, is capped with a
  pointer to the event log, marks a run without a closing message and shows the last commands with their exit status.
  The `redlite-worker` skill passes `--quiet` (run `redlite setup-claude-code` again to update an installed copy).
- **`agent_eval.py`'s `claude` driver** runs in an isolated environment with a pinned model and effort, records the
  planner's usage and the worker's runs, aborts on a usage limit and resumes; its kept transcript leaves out the lines
  that carry a text in pieces, past which a secret could get through the redaction.
- **`agent_eval.py --driver alone`** runs the planner without the worker.

## 0.11.0 — 2026-12-24

**The native Qwen4 server: a 131,072-token context, session state on disk, an Anthropic endpoint, faster prompts and
answers.** The default engine of `redlite serve --qwen4` is still llama.cpp. Two defaults of
`redlite serve --qwen4 NAME --native` changed on a Mac of 40 GiB or more: the context is 131072 and the server drafts
two tokens behind a first-draft gate (`--mtp-depth 2 --mtp-pmin1 0.7`); below 40 GiB it starts as before (65536, no
drafts). Everything about Qwen4 was measured on the M4 Max 48 GiB with ISTA-DASLab's IQ3_S only (macOS 27.3.1; the
session-state timings and the first measurements of 2026-12-22 on macOS 27.0.1, before the system update of that day,
as `docs/REDLITE_DEV87_STATE.md` and `docs/REDLITE_DEV87_MTP.md` say); nothing for it has been measured on a 24 GiB
Mac. The sections below are the work in the order it was done, newest first.

**Checked for this release on the M4 Max 48 GiB** (2026-12-24, macOS 27.3.1, the code of the merge of pull request
99): the local CI and the hosted Linux job (the hosted macOS job has no runner); the Qwen3 regression suite, 60 of
60; with ISTA-DASLab's IQ3_S the Qwen4 Metal checks with `--long` (15 lines OK), Metal against the CPU reference on
the first 10,000 ids of a second text, single steps with MTP and the depth-2 verify from position 65,500, and the
native server checks with one draft, with two drafts behind the gate and with `--state-dir`.

### dev87, as it was written

The server-core entries were checked with model-free tests (`make test`, the server core's selftest, the fake-backend tests), a CPU tokenization
of the reference ids, and on the Apple M4 Max 48 GiB with ISTA IQ3_S: `qwen4_server_check.py --mtp` YES, and one
Claude Code task through the Anthropic route (`docs/REDLITE_DEV87_SERVER.md`).

- **Qwen4 parity on a second long text: a 4096-token chunk is as exact as 2048; the strict check is text-dependent**
  (dev87, `docs/REDLITE_DEV87_PARITY.md`). M4 Max, ISTA IQ3_S, the first 4,200 ids of the needle prompt: Metal against
  the CPU reference in chunks of 4096 and of 2048 gives the same result, and it fails the strict expert-set check: 11
  near-ties and 2 sets that differ with gaps of 1.09e-04 and 1.10e-04 of the tenth probability (tolerance 1e-04); 0
  argmax and 0 block-set mismatches, KL worst 9.2e-10. The first 1,700 ids pass. The streams differ by up to 6e-03 at
  one token: there the second hyper-connection read of layer 26 multiplies a rounding-level difference by 35, shown
  with two runs of the reference alone that differ only in the order of a sum. No kernel was changed. The router
  tolerance of the parity tools is now 2e-04 (`Q4_ROUTER_TIE_REL`): tried on the first 10,000 ids of that text, OK
  with 47 near-ties, a largest gap of 1.48e-04, 0 sets that differ, 0 argmax mismatches, KL worst 9.2e-10 (the kept
  blocks: largest gap 4.09e-04 against 5e-04). `metal-parity` prints near-tie and mismatch lines with their gap
  inside prefill chunks too. `scripts/dev/server_check.py` skips the server's SSE ping comments: the state check of
  `qwen4_server_check.py` stopped with a JSON error the one time its 7,168-token prompt took more than 10 s to read.
- **Fix: `redlite delegate` reported an answer cut at the output limit as `DELEGATE DONE`** (dev87,
  `docs/REDLITE_DEV86_SUBAGENT.md` section 6). pi asks for at most 32,768 tokens per answer and ends the run when an
  answer reaches it, with the tool call being written left unfinished. In an xhard run on the M4 Max (2026-12-24)
  the model was cut inside the call that writes its file after 101,000 characters of reasoning: no file, 0 of 79, and
  a report that said done. Now it is `DELEGATE STOPPED: the model's answer was cut at the output limit before it
  finished`, exit code 123, and the task is started again like a loop stop (`--retries`, default 1) with a note to
  think less before acting and to write a long file in steps; the report shows only the end of a cut answer. Tested
  with a fake pi (216 Python tests) and once with the real pi on the M4 Max with the limit lowered to 4,096 tokens:
  cut, started again, cut again, exit 123. A retry that succeeds after a cut has not been seen with a real pi.
- **Opt-in half-precision K/V for the native Qwen4 state: 262144 with MTP fits 48 GiB** (dev87,
  `docs/REDLITE_DEV87_KV16.md`). `--kv f16` on `redlite-qwen4-server`, `redlite-qwen4 generate` / `metal-parity` and
  `redlite serve --qwen4 NAME --native` (`RL_QWEN4_KV_F16=1`): the K and V rows of the ten attention layers and of the
  MTP block are stored as half, the indexer's keys stay float32; 29,568 against 52,096 bytes per position. On the M4
  Max 48 GiB with ISTA IQ3_S and `--mtp`, a 254,484-token prompt at context 262144 peaks at 27.39 GiB of footprint
  (131072: 23.46 against 26.2 in float32) and three codes hidden in it are found. **Not parity-exact:** against the
  float32 CPU reference the strict expert-set check fails at long prompts (1 mismatch at 600 ids, 18 at 2545; 0 argmax
  mismatches, KL worst 3.0e-07), and a 400-token answer differs from float32's from character 703. No speed gain
  (decode 2 to 4 % lower). The default stays float32, byte-identical to before, and the default context stays 131072.
  State files carry the precision and one precision refuses the other's. `--kv` with `--qwen4` and without `--native`
  is now refused (it was ignored). `metal-parity` prints the worst and mean KL of the logits.
- **Qwen4 decode at long contexts: the indexer's block scores of a step on a matrix kernel** (dev87,
  `docs/REDLITE_DEV87_INDEXER.md`). Past 2,048 positions every attention layer scores each finished block for each
  token; a decode step and the MTP verify rows did it with one thread per block (`q4_idx_score`). They now run
  `q4_idx_score_m1`, one token by 32 blocks per SIMD group on 8x8 matrices (`RL_QWEN4_IDX_M1=0` restores the scalar
  kernel). M4 Max, ISTA IQ3_S, two MTP drafts behind the gate, medians of three alternated runs a side: 77.72 to
  80.75 tok/s at a 109,264-token prompt (+3.9 %), 79.99 to 81.94 at 71,041 (+2.4 %; without drafts 65.31 to 66.79,
  +2.3 %), 82.88 to 83.23 at 29,126 (+0.4 %, inside the spread: no gain at the size of an agent turn). The same text in
  every run. Verify rows and single steps run the same kernel and stay bit-identical to each other (checked from
  position 65,500 at depth 1 and 2); against the scalar kernel bit-identity is not promised. The chunk kernel reused
  for a step was 2.5 % slower and is recorded in `docs/WHAT_DID_NOT_WORK.md`. Not measured: a full 131072 context or
  more. One xhard run through the native server on this code: 6 of 10 tasks (8 and 10 with the same configuration the
  evening before; one answer cut at the client's 32,768 output tokens, one task out of time with every test passing),
  86.5 tok/s of decode: no gain and no regression to read from one sampled run.
- **Qwen4 native runtime: the n-gram table stays in the page cache; new text is read 20 % faster** (dev87,
  `docs/REDLITE_DEV87_TABLE.md`). Every token needs sixteen rows of a 10.73 GiB table, one random page each, read from
  the mapped file. Opening the model at full residency read 12.64 GiB of experts through the page cache and pushed
  the table out, so the rows of a text the machine had not read came from the SSD: 0.4 to 1.3 ms per decode step, and
  a prompt read at 770 to 850 tok/s where a repeated one reads at about 1000. Now, with every expert resident, the
  pool reads the experts past the page cache (`RL_POOL_NOCACHE=0` restores it) and a background block reads the table
  once after the preload (`RL_QWEN4_PLE_WARM=0` skips it). M4 Max, ISTA IQ3_S, texts not read before, old and new
  alternated, medians of three: prompt 824 to 991 tok/s (+20 %), plain decode 64.5 to 68.1 tok/s (+5.6 %), the row
  time 0.38 to 0.63 ms down to 0.013 per step. The start takes the same 3 s. No arithmetic changes. The prompt speeds
  published before were medians over repeated runs of one prompt, so they did not show this.
  `scripts/dev/page_cache_resident.py FILE...` prints how much of a file is in the page cache. Qwen3-Next is not
  touched. **The agent suite did not show it:** one xhard run through the native server with the change solved 10 of
  10 at 83.3 tok/s (82.3 and 8 of 10 without it the same evening, inside the spread of such runs), prompts were read
  no faster, and after the 71 minutes 68.8 % of the table was resident. A long context takes the memory the table
  sits in: one 71,000-token prompt grows the server from 18 to 26 GB and leaves 47.5 % of the table resident, while
  with `--kv f16` (24 GB) it stays whole. The suite with `--kv f16` (one run): 84.3 tok/s, 7 of 10, the table
  84.6 % resident at the end, so no gain to see there either. Not measured: a 24 GiB Mac, a Mac with more than
  48 GiB.
- **`redlite serve --qwen4 NAME --native` drafts two tokens behind a first-draft gate** (dev87,
  `docs/REDLITE_DEV87_GATE.md`). The launcher starts the native server with `--mtp --mtp-depth 2 --mtp-pmin1 0.7`
  where it passed `--mtp` (so does `redlite delegate --native`); `redlite-qwen4-server` and `redlite-qwen4 generate`
  keep their own defaults (one draft, no gate). The same ids. Two drafts alone lost to one on Italian prose; the
  gate also skips the second draft of a pass it gates, and with it two drafts are at or above one on each of eight
  kinds of request in two series on the M4 Max (ISTA IQ3_S, medians of three, 2026-12-23): code 93.0 to 98.7 tok/s
  (+6.1 %, +5.5 % in the second series), a file rewrite 97.6 to 105.3 (+7.9 %, +7.8 %), Italian 72.3 to 74.1 (+2.5 %,
  +2.3 %; two drafts without the gate -3.2 %), English prose +0.5 % and +0.1 %; geometric mean +5.2 % and +4.8 %.
  Thresholds 0.6 and 0.8 gave +4.1 %. Checked in that configuration: the server check and its `--state` variant,
  a 4224-token prompt (the text of the plain decode), three sampled requests with a fixed seed (the same messages as
  without MTP). `--engine-args --mtp-depth 1 --mtp-pmin1 0` gives the earlier behaviour back.
  `scripts/dev/qwen4_server_check.py` takes `--mtp-pmin1`. The xhard agent suite through the launcher's server, one
  run: 8 of 10 tasks as in the morning's two runs with one draft, decode 82.3 tok/s over the run against 77.8 and
  79.7, 0.421 J/token against 0.437 and 0.436. `agent_eval.py` reads the depth 2 draft counters from the server log.
  Not measured: other builds, a second agent run.
- **`--mtp-pmin1 P`: a first MTP draft the block is unsure of is not verified (opt-in)** (dev87,
  `docs/REDLITE_DEV87_GATE.md`). On `redlite-qwen4 generate` and `redlite-qwen4-server`: when the block's probability
  of its draft is under `P` the pass is one plain step. The same ids. On the M4 Max (ISTA IQ3_S, eight kinds of
  request, medians of three): at 0.7 Italian prose 72.6 to 75.6 tok/s (+4.1 %; +5.2 % at 0.6), which puts one draft
  above no draft there (74.0), code -0.1 %, prose +0.2 %, the others -0.8 to +1.3 %, geometric mean +0.5 %. The tools'
  default stays 0 (off): at depth 1 one request of eight gains and the rest move by the run-to-run spread. `RL_QWEN4_MTP_TRACE=FILE` now
  also works at depth 1 and in the server (one line per pass: p1 p2 rows kept ms), and the statistics lines count the
  gated single steps.
- **Tried, nothing kept: cheaper extra rows in the MTP verify pass** (dev87, `docs/REDLITE_DEV87_VERIFY.md`). On the M4
  Max a plain step takes 13.4 ms, a two-token pass 20.5 and a three-token pass 27.4 (llama.cpp: 13.1, about 20 and
  about 24.5): each extra row is 41 to 43 % of a step, 42 % of it the row's own routed experts. Three kernel attempts
  were either not bit-identical to a single step or under 1 % of the pass.
- **Native Qwen4 context 131072 on Macs of 40 GiB or more, 3.2 GiB less memory at any context** (dev87,
  `docs/REDLITE_DEV87_CONTEXT.md`). The server kept an unused second copy of its K/V and indexer state (the CPU
  reference's, zeroed at open and at every reset): it is no longer touched when only Metal runs, 26.0 to 22.8 GiB of
  peak footprint at 65536. `redlite serve --qwen4 --native` and `redlite delegate --native` now start at 131072 from
  40 GiB of RAM (65536 below, where nothing was measured); the launcher warns when a full context would pass 70 % of
  the memory. M4 Max 48 GiB, ISTA IQ3_S, `--mtp`: 26.15 GiB peak footprint at 131072 (about 29.2 with the dense
  weights), a 128,426-token prompt read in 173 to 235 s, three hidden codes found in every run (also at 193,864 tokens
  on a 196608 context without MTP), the same speed as a 65536 server on the same prompt. Parity from any position
  (`metal-parity` and `parity --state-from P`, `--tokens @FILE`): Metal against the CPU reference on a copied state
  at 65,500 and 131,000, sets equal, argmax 64 of 64, MTP verify bit-identical; model-free at 65,500 and 262,100.
  Against llama.cpp reading the 65,500 ids itself the argmax is 64 of 64 and the KL 8.4e-6, but the strict set check
  fails, as llama.cpp does against itself with another prefix batch (`docs/WHAT_DID_NOT_WORK.md`). A context above
  the file's `qwen4exp.context_length` is refused; `--tokens` no longer drops ids past 65536. The server pings a
  streaming client after 10 s of silence while it reads a prompt (pi gave up at 300 s; Claude Code still stops at
  about 600 s), and a checkpoint larger than `--state-max-mib` is not written.
- **A streaming request waiting in the server queue hears headers and pings** (dev87, `docs/REDLITE_DEV87_CONTEXT.md`).
  With `rl_server_config.ping_ms` (`redlite-qwen4-server`: 10 s; Qwen3's `redlite-server` leaves it off and is
  unchanged) the accepting thread sends the response headers and a ping to every queued streaming request that has
  heard nothing for that long, with non-blocking writes. A failure found after that (prompt too long, server shutting
  down) arrives as an error event on the open stream, with its own type (`invalid_request_error`,
  `context_length_exceeded`, Anthropic `overloaded_error`). Tested with the echo backend only (four tests, also under
  ASan+UBSan), not with pi or Claude Code. A request read slowly on the accepting thread can delay these pings by up
  to 30 s per read.
- **The native Qwen4 server against llama.cpp, same day and power: llama.cpp stays the default** (dev87,
  `docs/REDLITE_DEV87_ENGINES.md`, `benchmarks/m4max-dev87-qwen4-engines.json`). M4 Max 48 GiB, macOS 27.3.1, ISTA
  IQ3_S, 2026-12-23. The xhard suite twice per engine: 8 and 8 of 10 tasks through `redlite serve --qwen4 --native`
  at a 131072 context (356 and 360 of 360 hidden tests, 77.8 and 79.7 tok/s of decode, one draft per pass), 7 and 8
  through llama.cpp (352 and 357, 95.8 and 99.6 tok/s, two drafts). Greedy decode on five requests: level without
  drafts (code 74.6 against 76.2 tok/s) and with one (93 against 95), behind with two (98 against 111, a file rewrite
  104 against 120), because a three-token pass costs about 28.5 ms against 24.5. GPU energy 0.41 to 0.44 J per
  token on both; the whole Mac about 100 W under either (1.21 against 1.14 J per token). A new chart
  (`docs/img/qwen4_engines_decode.svg`). The xhard record of 2026-12-19 ran on a 48 W charger and is no baseline
  for speed or power.
- **Qwen4 decode +3.5 % plain, +6.6 to +8.4 % with MTP, the same ids** (dev87, `docs/REDLITE_DEV87_DECODE.md`). Three
  changes, each behind a switch. The MTP block step that only rewrites the K/V of a kept draft stops after K, V and
  the indexer key and is not waited for (`RL_QWEN4_MTP_KV=0`; bit-identical). The servers and the shared sampler's
  greedy path take the argmax with the vectorized scan the CLI had (`redlite_native_scan.h`, `RL_QWEN4_HOST_SCAN=0`;
  the same index, 0.5 to 0.03 ms per row; +4 to +6 % in the native server). Qwen4's fused expert kernels are compiled
  per weight type of a layer, with type, columns and lanes as function constants (`RL_QWEN4_EX_SPEC=0`; not
  bit-identical to the general kernels, 1.07e-05 of the largest logit on the synthetic model, parity against the CPU
  reference unchanged in kind; Qwen3-Next and the prefill keep the general pipelines). M4 Max, macOS 27.3.1, ISTA
  IQ3_S, CLI against the build of main: code 72.0 to 74.5 tok/s plain, 85.4 to 92.6 at depth 1, prose 78.2 to 83.3.
  Depth 2 over depth 1 on the eight requests is now +2.6 % (Italian -2.6 %, was -4.1 %): depth 1 stays the default.
- **Qwen4 long prompts +3.2 %: block scores on simdgroup matrices** (dev87, `docs/REDLITE_DEV87_PROMPT.md`). Past the
  indexer's top-k a prefill chunk scores every finished block for every token; the new Metal kernel `q4_idx_score_mm`
  does it as a product of float32 8x8 matrices, 32 query rows by 32 blocks per SIMD group (`RL_QWEN4_IDX_MM=0` restores
  `q4_idx_score`; decode steps and MTP verify rows got a kernel of their own later, the entry above). M4 Max, macOS 27.3.1, ISTA IQ3_S: 997 to 1029 tok/s on
  a 19,466-token prompt, +1.5 % at 9,744 tokens; the indexer's kernels 90 to 30 ms per chunk. Model-free: the kernel
  against the scalar one (difference 0 on this GPU, bound 1e-6) and a prefill with each; real model: parity on 2,545
  ids in chunks of 1000 with the same numbers on and off. The backend's scratch sizes are now computed in 64 bits. The
  DeltaNet convolution window in registers was measured first and not built (bound 2.2 %).
- **MTP depth 2 measured on eight kinds of request: depth 1 stays the default** (dev87, `docs/REDLITE_DEV87_MTP.md`).
  `scripts/dev/qwen4_mtp_depth_bench.py` runs code, prose, Italian, an agent turn, a file rewrite, JSON and two
  thinking requests through the native server at both depths, alternated, and requires the same answers. M4 Max,
  ISTA IQ3_S: geometric mean +2.0 %, from -4.1 % (Italian prose) to +5.6 % (JSON); answers identical.
- **`redlite delegate --native`, `--state-dir`, `--api-key-file`** (dev87, `docs/REDLITE_DEV86_SUBAGENT.md`). A server
  delegate starts can be the project's own `redlite-qwen4-server` (`--native` or `REDLITE_DELEGATE_NATIVE=1`; that
  server's default context unless `--context`; `--idle-unload` is refused with it, `--state-dir` needs it). `--api-key-file FILE` makes a
  protected server usable: the path goes to a started server and to pi as `!head -n 1 FILE`; delegate never reads the
  key and probes `/health` without it. Tested with fake pi and fake servers (209 Python tests) and once on the real
  model (M4 Max 48 GiB, ISTA IQ3_S: a two-bug file fixed in 8.4 s, 401 without the key, 200 with it).
- **`qwen4_chat_check.py` follows the data-span encoding** (dev87, `docs/REDLITE_DEV87_SERVER.md`). The server core's
  ids must detokenize to llama.cpp's template text byte for byte with the same control tokens; ids that differ from its
  joint encoding at a data boundary are counted, not failed. ISTA IQ3_S, CPU only: 10 conversations OK, 8 with
  llama.cpp's ids.
- **Qwen4 chunks of 20 to 31 tokens on the dequant + MPS products** (dev87, `docs/REDLITE_DEV87_PROMPT.md`). The
  threshold was 32; the row kernels below it cost about 5 ms a token against a fixed 75 ms (`RL_QWEN4_GEMM_MIN=32`
  restores it). M4 Max, ISTA IQ3_S: chunks of 20 +9.8 % prompt speed, of 24 about +29 %; parity run
  `qwen4.metal_prefill_24` added. A profile of 16 to 512-token chunks is recorded; the decoding GEMM it was made for
  is not built.
- **Qwen4 server reads the prompt in chunks of 2048 (+27 % on a long prompt)** (dev87, `docs/REDLITE_DEV87_PROMPT.md`).
  `redlite-qwen4-server --batch` defaults to 2048 (was 512). On the M4 Max, macOS 27.3.1, ISTA IQ3_S, a 9,744-token
  prompt: 817 tok/s at 512, 940 at 1024, 1035 at 2048 (4096: +2.8 % more for 1.1 GiB, not the default). A chunk that
  crosses the indexer's top-k is split inside the attention (`RL_QWEN4_ATTN_SPLIT=0` to undo; +3.1 % on a single
  crossing chunk). `--state-dir` checkpoints stay on a 512-token grid and the chunk cuts no longer depend on the store.
  Parity against the CPU reference on 2,545 ids in chunks of 1000 and 2048 (now in `qwen4_metal_check.sh --long`), a
  model-free prefill case with heads of 256, both server checks YES.
- **Qwen4 prompt reading +5 %: four DeltaNet state rows per SIMD group** (dev87, `docs/REDLITE_DEV87_PROMPT.md`). New
  Metal kernel `q4_dn_state_r4`, now the default (`RL_QWEN4_STATE_SG=1` restores the previous one, `0` one thread per
  row). On the M4 Max, macOS 27.3.1, ISTA IQ3_S: prompt 818 to 865 tok/s (9,744 tokens) and 811 to 854 (1,912 tokens),
  the chunk's DeltaNet kernels 60.6 to 32.7 ms; decode unchanged within the 2 % bar. **Not bit-identical** to the
  previous kernel (model-free worst 1.2e-05 of the largest logit), so greedy text can differ from an older build's at a
  near-tie; the texts measured were identical. MTP verify still equals single steps bit for bit.
  `scripts/build_qwen4_metal.sh` runs its test with both kernels.
- **Qwen4 server: session state on disk** (dev87, `docs/REDLITE_DEV87_STATE.md`). `redlite-qwen4-server --state-dir DIR
  [--state-max-mib N]` (`redlite serve --qwen4 --native --state-dir DIR`) stores checkpoints of the whole Metal state
  (DeltaNet states, PLE ring, K/V rows, indexer keys and pooled blocks, the MTP block's rows and `h_prev`) at the chunk
  boundary at or before the first user turn (system prompt and tools) and before the end of a prompt, and restores the
  longest stored prefix when the live state and the mark do not apply (a second conversation, a restart). New API
  `rl_qwen4_metal_state_size` / `_save` / `_load`; the store of dev43 gained a generic part the Qwen4 server uses. Cost:
  50.7 KiB per token with `--mtp` (46.7 without) plus 64 MiB, about 708 MiB at 13,000 tokens. Model-free state stream test
  (bit-identical continuation, refused truncated, corrupt and foreign streams); on the M4 Max `qwen4_server_check.py --state`
  (with and without `--mtp`) YES: the restored request's first token in 0.3 to 1.2 s against 9.7 to 22 s cold (7,168 tokens; observations, the machine's GPU speed varied that day). Checkpoint files are created with mode 0600 (they hold the prompt's ids; the Qwen3 server's too) and the store works only in a directory of the current user that group and others cannot write: the Qwen4 server refuses any other, the Qwen3 server and `redlite-generate` warn and leave the store off.
- **Tried and removed: Qwen4 MTP depth 2 gated on acceptance history** (dev87, `docs/REDLITE_DEV87_MTP.md`,
  `docs/WHAT_DID_NOT_WORK.md`). The second draft only after 8 kept first drafts in a row, off below 6 of 8 or after two
  rejected second drafts, as antirez/ds4 does (rule reimplemented). On the M4 Max, ISTA IQ3_S, three alternated rounds
  in a mixed GPU state, it added nothing over `--mtp-pmin` alone: code +4.4 % over depth 1 with the gate against +4.9 %
  with pmin alone, prose +0.3 % against +0.1 %. With the cheaper draft of this release, depth 2 with pmin alone no
  longer loses on prose; the default stays depth 1 until that is measured again in the machine's normal state.
  Record: `benchmarks/m4max-dev87-qwen4-mtp-depth2-gate.json`.
- **Qwen4 MTP: the draft scores a prefix of the output head** (dev87, `docs/REDLITE_DEV87_MTP.md`). The block's draft read all
  248,320 rows of the head; while the last 32 ids (the fed token included) stay under id 98304 (at most one miss;
  `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>` never count) it now reads the first 98304 rows, as antirez/ds4 does
  (rule reimplemented). Verify rows stay on the full head, so the ids never change; `RL_QWEN4_MTP_DRAFT_ROWS=0` is the old
  behaviour. A/B on the M4 Max, ISTA IQ3_S, three alternated rounds of 400 tokens, macOS 27.3.1: +2.7 % on code (82.7 -> 84.9 tok/s) and on prose (75.2 -> 77.3) at depth 1, the block step 1.3 -> 0.95 ms; depth 2 on top of it +2.1 % on code and level on prose; the same bytes as without `--mtp`. (A first A/B that morning, with the machine's GPU at about half speed, read +5 to +8 %; the doc keeps both.) New API `rl_qwen4_metal_mtp_rows`, `rl_qwen4_draft_rows`.
- **Qwen4 server: text from the request is never parsed for control tokens.** `redlite-qwen4-server` tokenized the
  rendered prompt with special-token parsing on, so a tool result, user message or tool argument that held
  `<|im_end|>`, `<think>` or `<tool_call>` became control tokens. The Qwen4 renderer now reports which spans of the
  prompt are data (message and reasoning text, tool results, the tools' JSON, a call's name and arguments, the effort
  sentence), `rl_tokenizer_encode_spans` encodes data as plain text and the protocol around it with special tokens, and
  `redlite-qwen4 tokenize --chat-json` does the same. This is how Qwen4's own encoder splits it (checked against its
  published ids by `scripts/dev/qwen4_segment_ids_check.py`, 3 cases, CPU tokenization on ISTA IQ3_S). Ids at a
  data/protocol boundary can differ from llama.cpp's joint encoding where whitespace or punctuation would merge across it
  (a tool result ending in `.` or a newline before the template's `\n<|im_end|>`, `}}` before a newline in the tools'
  JSON), so `scripts/dev/qwen4_chat_check.py` is expected to report those conversations. The Qwen3 server is unchanged.
- **Qwen4 server: the non-thinking sampling preset.** A request whose reasoning effort is off
  (`reasoning_effort` none/off, or `enable_thinking` false) gets temperature 0.7, top-p 0.8, top-k 20 for the fields it
  did not set, and presence penalty 1.5 when it set no temperature either (a request with `temperature: 0` stays
  greedy); the thinking values (1.0, 0.95, 20) apply otherwise. `--temperature`, `--top-p`, `--top-k` and
  `--presence-penalty` replace the matching preset value. Tested on the fake backend (`--qwen4-preset`).
- **Anthropic Messages endpoint.** Both native servers answer `POST /v1/messages` (also with a query string such as
  `?beta=true`) next to `/v1/chat/completions`, so an Anthropic SDK client or Claude Code can point
  `ANTHROPIC_BASE_URL` at them. The body (system text blocks, `tool_use` / `tool_result`, `thinking`, `input_schema`
  tools, `stop_sequences`) is mapped onto the same request the OpenAI route uses; the answer is a `message` or the
  `message_start` ... `message_stop` event stream, with `thinking`, `text` and `tool_use` blocks. `x-api-key: KEY` is
  accepted as well as `Authorization: Bearer KEY` on every route. No images, no `/v1/messages/count_tokens` (404).
  Details in `docs/REDLITE_DEV87_SERVER.md` section 4. Fake-backend tests (12), and one Claude Code task on
  the real model (M4 Max, ISTA IQ3_S): a bug fix with the Read and Edit tools in 6 turns.
- **A prompt that does not fit the context answers `"code": "context_length_exceeded"`** (still HTTP 400) on both
  servers, which clients use to compact their history; other 400s keep a null code.

## 0.10.1 — 2026-12-21

**A `redlite delegate` fix, clearer install pages, and an opt-in second MTP draft for Qwen4.** A patch release on
0.10.0: the same models and defaults. Everything about Qwen4 was measured on the M4 Max 48 GiB only.

### After 0.10.0: the pages as a newcomer reads them, and a `redlite delegate` fix

- **Fix: a request the server refuses is `DELEGATE FAILED`, not `DELEGATE DONE`.** pi exits 0 when the server
  refuses or drops the model request, so `redlite delegate` against a server started with `--api-key-file` (it sends
  no key) printed DONE with no answer and exit code 0. It now ends with `DELEGATE FAILED: the model request failed:
  401 ...` and exit code 1. Seen and rechecked on the real native Qwen4 server on the M4 Max 48 GiB.
- `redlite delegate --help` lists the exit codes, which server the command starts and that it sends no key;
  `redlite serve --qwen4` with no default build on disk lists the builds that are there.
- README, the sub-agent guide, the skill, INSTALL.md, the formula's caveats and the site: every command checked
  against the tools, the downloads of each Qwen4 path with their sizes, installing from the tarball without
  Homebrew (followed literally with the published 0.10.0 files), Homebrew stopping on Command Line Tools older than
  the system, how to stop a server, `delegate` with the native server (`--context 65536`; checked on the real model:
  done in 13 s).

### dev86: Qwen4 MTP draft at depth 2 (opt-in)

Implemented and checked on the M4 Max 48 GiB, on ISTA-DASLab's IQ3_S (UD-Q4_K_XL: one short verify and one answer).

- `redlite-qwen4 generate --mtp --mtp-depth 2` and `redlite-qwen4-server --mtp --mtp-depth 2` draft up to two
  tokens per pass. The second draft comes from the MTP block's own output, while its probability of each draft is
  `--mtp-pmin` or more (default 0.9). The trunk verifies the pending token and the drafts in one three-row pass.
- New `rl_qwen4_metal_verify` (two or three rows) and `rl_qwen4_metal_take_back` (one or two rows). A take-back
  restores the DeltaNet state, the n-gram history, the ring slots and the position.
- Exact: every kept row and every state after a take-back is bit-identical to single Metal steps. This is checked by
  `metal-parity --verify --mtp-depth 2` (60 ids, and 2545 ids in `qwen4_metal_check.sh --long`) and by the
  model-free Metal test in `make native`. In every speed run the text was the same as without drafts.
- Decode, medians of three runs at 400 tokens (plain / depth 1 / depth 2):
  - code: 72.07 / 84.35 / 86.70 tok/s;
  - prose: 72.71 / 76.44 / 74.71;
  - a 22207-token prompt: 61.76 / 77.38 / 79.03.

  That is +2 to 3 % on code and long prompts and -2 % on prose, so **depth 1 stays the default** in the CLI, the
  server and `redlite serve --qwen4 --native`.
- Without the probability gate, depth 2 lost on prose (67.48) and did not gain on code (83.45). See
  `docs/WHAT_DID_NOT_WORK.md` and `docs/REDLITE_DEV86_QWEN4_PLAN.md`, section 10.

## 0.10.0 — 2026-12-21

**Qwen4-35B-A3B, and a local sub-agent.** The first release with a second model family. Everything about Qwen4 was
measured on the M4 Max 48 GiB only; nothing for it has been measured on a 24 GiB Mac.
- **`redlite serve --qwen4 NAME`** serves Qwen4-35B-A3B through a pinned llama.cpp with thinking, the MTP draft and
  a 262,144-token context (106 tok/s decode on Unsloth's UD-Q4_K_XL). Its llama.cpp is not in the Homebrew formula
  or the tarball: build it from a checkout with `scripts/bootstrap_qwen4.sh`, or point
  `REDLITE_QWEN4_LLAMA_SERVER` at a llama-server built at that commit.
- **`redlite serve --qwen4 NAME --native`** serves it on Red Lite's own Metal runtime, which the formula and the
  tarball now carry (`redlite-qwen4-server`): about 72 tok/s, 85 with the exact MTP draft, on ISTA-DASLab's IQ3_S
  with every expert resident. Slower than llama.cpp, so llama.cpp stays the default.
- **`redlite delegate`** hands one coding task to the local model through the pi agent, and
  **`redlite setup-claude-code`** installs the skill with which Claude Code plans and reviews while Qwen4 writes.
  A server that `delegate` starts by itself runs llama.cpp, so on a copy installed from the formula or the tarball
  set `REDLITE_QWEN4_LLAMA_SERVER`, or start the `--native` server first and pass `--context 65536`.
- The sections below are the work in the order it was done, newest first.

**Checked for this release on the M4 Max 48 GiB** (2026-12-21, at the merge of the two pull requests below): the
Qwen3 regression suite 60 of 60, the Qwen4 Metal checks against the CPU reference, the native Qwen4 server check
with and without the MTP draft, the API key on the real native server (401 without it, the answer with it), and one
real `redlite delegate` run that started its own server with `--build` and `--idle-unload` and fixed a failing test
file in 13 s.
The release tarball's own binaries (`-mcpu=apple-m1`), run from an unpacked copy outside the checkout: Qwen4 Metal
decode against the CPU reference on 60 tokens and the MTP verify pass, the same greedy text as the checkout's build
for Qwen4 with drafts and for Qwen3-Next, and the packaged launcher starting the packaged `redlite-qwen4-server`
with a key.

**The roadmap of today.** `docs/ROADMAP.md` is rewritten for 2026-12-21: what is released through 0.9.8, what is on
`main` unreleased (Qwen4: the launcher, the sub-agent, the native runtime, the MTP draft, the native server, long
contexts), what comes next in the Qwen4 plan's order, what cannot be done without a 24 GiB Mac, and what is out of
scope.

**The release carries Qwen4.**
- **Lookup**: `redlite-qwen4` and `redlite-qwen4-server` are found as `redlite-server` is, the checkout's
  `.deps/redmetal` first, then PATH (Homebrew, the release tarball's `bin/`). Qwen4's llama-server is
  `REDLITE_QWEN4_LLAMA_SERVER` when set (then only it), else the checkout's `.deps/llama.cpp-qwen4`; never PATH, where
  a llama.cpp at another commit may not know Qwen4. `redlite doctor` reports what these lookups find.
- **`scripts/package_release.sh`** builds and packages `redlite-qwen4` and `redlite-qwen4-server` with the release
  flags (`-mcpu=apple-m1`, macOS 14; their model-free selftests run) and `python/integrations/claude-code/redlite-worker`,
  where the packaged launcher reads the skill, so `redlite setup-claude-code` works from an installed copy. Qwen4's
  llama.cpp is not packaged. INSTALL.md says so.
- **`scripts/dev/brew_formula.py`** writes the formula: it installs the skill folder, tests
  `redlite-qwen4-server --help`, and its caveats say how to serve Qwen4. README: the Qwen4 sentence and the
  release steps.

**An API key for the native servers.**
- **`--api-key-file FILE`** on `redlite-server` and `redlite-qwen4-server`, implemented once in the server core
  (`rl_server_config.api_key`, `rl_server_read_api_key`): every request but `GET /health` must carry `Authorization:
  Bearer KEY`, KEY the first line of FILE (blanks trimmed, 1 to 512 visible ASCII bytes). A missing, malformed,
  repeated or wrong header gets 401 with an OpenAI error (`code` `invalid_api_key`, `WWW-Authenticate: Bearer`) before
  the body is read into memory or parsed; the key is compared in time that depends only on its length, never logged
  and never echoed. An empty, unreadable or malformed key file stops the server at start, before the model loads.
  There is no `--api-key KEY` (the process list would show it). A NUL byte in the request headers is now refused with
  400 at once instead of waiting for the read timeout. The core warns when it is bound beyond loopback without a key.
- **`redlite serve --api-key-file FILE`** passes the file to `redlite-server` (`--native`), `redlite-qwen4-server`
  (`--qwen4 --native`) and llama-server (`--qwen4`, and the launcher's Metal path; the ssd-cpu engine has no key
  option and is refused); `--engine-args --api-key-file FILE` keeps working. `redlite serve --qwen4 --native` bound
  beyond loopback without a key file is now an error instead of a warning.
- **`redlite setup-pi --host H --api-key-file FILE`**: the provider points at another machine and its `apiKey` is the
  command `!head -n 1 FILE`, which pi runs at request time, so `models.json` never holds the key. The network recipe
  of `docs/REDLITE_DEV86_SUBAGENT.md` (section 2) says how clients send the key.
- Model-free tests against the echo backend: no header, wrong scheme, wrong key, a prefix of the key and the key
  with more after it, two headers, a truncated or NUL-carrying header, a 60 KB header, a header split across reads,
  a 1 MiB unauthenticated body, `/health` without a key, streaming and non-streaming, the Qwen4 format, bad key files.

**Corrections after dev86: the command line says what the code does.**
- **`redlite delegate --build NAME --idle-unload SECONDS`**: the build and the idle unload of the server `redlite
  delegate` starts by itself when none answers (`REDLITE_DELEGATE_BUILD` and `REDLITE_DELEGATE_IDLE_UNLOAD` set them
  once, for a skill or a wrapper). The defaults are unchanged: the default build for the Mac, kept loaded. The build
  is resolved and checked as `redlite serve --qwen4` does, before anything starts. A started server that exits
  before it answers now ends the call at once with its log path, instead of after the 600 s wait.
- **`redlite doctor`** also lists the Qwen4 pieces: the llama.cpp of `scripts/bootstrap_qwen4.sh`, `redlite-qwen4`,
  `redlite-qwen4-server`, the `pi` command, and whether the `redlite-worker` skill is installed globally or in the
  current project (and whether that copy is older than the checkout's). A missing piece does not fail the command.
- **Help texts**: `redlite serve` describes the model argument with `--qwen4` (a path, a name or a build's folder),
  the context, cache and prefill defaults per path, `--no-mtp` on the llama.cpp path too, and where `--engine-args`
  go; `redlite models`, `setup-pi`, `doctor`, `bootstrap` and `download` name what they cover. `redlite models`
  aligns its table for the long Qwen4 keys.
- **`redlite serve --native --engine-args ...`** (Qwen3) is refused with a message: `redlite-server` never received
  those arguments, they were dropped without a word. With `--qwen4 --native` they still go to `redlite-qwen4-server`,
  which accepts only its own options.
- **The `redlite-worker` skill** says what happens while `redlite delegate` starts a server (3 to 17 s in the
  evaluations, at most 600 s, what is printed meanwhile) instead of "about 15 seconds". Run `redlite setup-claude-code`
  again to update an installed copy.
- **The field-validation workflow** (`.github/workflows/mac-m4-field-validation.yml`) stays manual and names no
  machine: the M4 Pro 24 GiB runner it was written for is gone since 2026-12-20. Docs no longer present the M4 Pro
  as available; its measurements stay as dated observations, and the 24 GiB tests still open are marked as not
  runnable until another 24 GiB Mac is available.
- README: what the 0.9.8 formula and tarball lacked for Qwen4 (this release packages it, see the top of this entry).

**Qwen4-35B-A3B through the launcher (dev86).**
- **Qwen4 past 2048 positions on the GPU (dev86, stage 6 first part).** The attention's kept blocks past the
  indexer's top-k are chosen on the GPU (`q4_blk_select`: a radix select that keeps the reference's set, ties to the
  lower block), so the decode is one command buffer per token at any position and the prefill chunks lose their
  per-layer waits; the attention over the kept positions runs on the engine's split-K kernels reading positions from
  the cell rows (`q4_attn_gsplit[_g]`), in decode and, over a grid of tokens, in prefill chunks
  (`q4_attn_gsplit_gb`); the MTP verify works past 2048. `RL_QWEN4_GPU_SELECT=0`, `RL_QWEN4_ATTN_GATHER=0` and
  `RL_QWEN4_PREFILL_GATHER=0` restore the old paths.
  - M4 Max 48 GiB, ISTA IQ3_S, 18432 MiB, medians of three alternated runs: decode at a 20K-token prompt 33.5 to 67.2
    tok/s, 30.2 to 77.7 with `--mtp`; at 6K 35.4 to 66.6 and 32.0 to 78.0; prompt at 20K 345 to 733 tok/s, at 6K 548
    to 816.
  - `qwen4_metal_check.sh --long` all OK (block set mismatches 0); CPU against Metal past 4096 positions with 48
    decoded tokens (PLAN, section 9); MTP verify over 2545 ids bit-identical; `--mtp` writes the same ids on 6K and 20K.
    Model-free: the GPU choice against `qsort` on ties and signed zeros, the gathered attention against a
    double-precision one. Records: `benchmarks/m4max-dev86-qwen4-metal.json` (`stage6`), the server smoke in
    `benchmarks/m4max-dev86-qwen4-server.json`.
  - Through `redlite serve --qwen4 --native` and pi (one run each): the two-task smoke at 71.0 tok/s decode and 510
    prefill (was 29.7 and 264), `two_bugs` in 85.8 s (was 271.7); the hard suite 5 of 6 in 287 s at 71.5 tok/s
    (`two_bugs` failed once), against llama.cpp's 12 of 12 in two runs of about 290 s at 99.8. llama.cpp stays the
    default.
- **`redlite-qwen4-server` and `redlite serve --qwen4 --native`: Qwen4 on Red Lite's own runtime behind the OpenAI
  API** (dev86). The shared server core renders Qwen4's chat template itself (system effort turn, tools, tool calls
  and results, thinking on and off, `reasoning_effort` and `chat_template_kwargs.enable_thinking`), splits the answer
  into `reasoning_content` and `content`, and returns Qwen4's XML tool calls as OpenAI `tool_calls`; Qwen3's
  rendering is unchanged. The server adds chunked prefill, MTP depth 1 (exact for any sampler), prefix reuse and a
  mark of the recurrent state after each prompt (`rl_qwen4_metal_mark` / `_rewind`) so a turn whose history drops
  the thinking still rereads only the new part.
  - M4 Max 48 GiB, ISTA IQ3_S: the template's ids equal llama.cpp's on 10 conversations (1848 ids,
    `scripts/dev/qwen4_chat_check.py`); `scripts/dev/qwen4_server_check.py` passes with and without `--mtp` (greedy
    stream equal to `redlite-qwen4 generate --chat --metal`, reuse and rewind equal to cold, a tool round trip,
    SIGINT); two hard-suite tasks pass through pi, at 29.7 tok/s decode and 264 tok/s prefill over 12K to 25K-token
    prompts, against llama.cpp's 99.8 tok/s on the same suite, so llama.cpp stays the default.
  - Model-free: `tests/test_native_server_qwen4.py` (the template against Jinja2 on 9 conversations, the reasoning
    and tool-call paths), the rewind in `redlite-qwen4-metal-test`, the launcher's command lines in
    `tests/test_qwen4.py`. Native context memory: 50.9 MiB per 1K positions. Record:
    `benchmarks/m4max-dev86-qwen4-server.json`.
- **`redlite serve --qwen4`** serves Qwen4-35B-A3B (Unsloth's UD-Q4_K_XL) through a second pinned llama.cpp
  (`scripts/bootstrap_qwen4.sh`) with thinking, the MTP head and a 262,144-token context on a 48 GiB Mac.
  `redlite download qwen4` / `qwen4-mtp` fetch the files and `redlite setup-pi --qwen4` configures pi.
  - M4 Max 48 GiB: 106 tok/s decode with MTP, 880 to 915 tok/s prompt ingestion, three passphrases found in a
    251K-token prompt, the hard agent suite 12 of 12 in about 290 s (CG2 on the native runtime: 12 of 12 in
    710 to 984 s).
  - Nothing is measured on 24 GiB. The native runtime's port, described in the items below, follows the plan in
    `docs/REDLITE_DEV86_QWEN4_PLAN.md`.
- **`redlite-qwen4`, the native CPU reference of Qwen4** (dev86, stages 1 and 2 of the port): the whole graph in
  portable C (four hyper-connection residual streams, Gated DeltaNet, attention with the learned block selection,
  the n-gram embedding read from the SSD, the MoE), on the shared GGUF reader and quant reference, which gained
  `qwen4exp.*` metadata, integer metadata arrays (`rl_gguf_meta_u64s`), IQ4_NL and BF16.
  - Against llama.cpp at the Qwen4 pin on the M4 Max (UD-Q4_K_XL): same argmax on 48 document tokens and 60 chat
    tokens, logits within 4.3e-5, the same on 160 tokens past position 2040 (where the attention keeps 512 blocks of 4 tokens: 1490 selections
    compared with llama.cpp's, 1477 identical and 13 near-ties), two 32-token greedy continuations identical.
  - It is a development oracle (about 2.6 tok/s), not a runtime. A Metal decode and a tokenizer were added later
    (below); there is no MTP block for Qwen4 yet.
  - The routed-expert executor reads Q5_K and Q6_K experts (the types of the 4-bit Qwen4 file besides Q4_K), and
    `redlite-engine kernel-selftest` checks it on synthetic experts of eleven type pairs against the CPU decoder.
  - The 3-bit and 6-bit files (UD-IQ3_XXS, UD-Q6_K_XL) pass the short checks against llama.cpp too.
  - `scripts/dev/qwen4_parity.sh MODEL [--long]` repeats the checks; `redlite-qwen4-offline-test` is the model-free
    test and runs under `make native` and `make sanitize`.
- **`redlite delegate`: the local Qwen4 as a sub-agent** (dev86). One coding task for Qwen4 behind
  `redlite serve --qwen4`, run by the pi coding agent in a directory; it prints the model's own summary, the files
  changed and the run's numbers, and exits 0, 124 (time limit), 125 (loop guard) or 126 (hung tool call).
  `docs/REDLITE_DEV86_SUBAGENT.md`.
  - `--session NAME` continues a conversation; `--review N` has a second conversation of the model review the
    result and send its defects back.
  - A loop guard stops a run whose reasoning ends in one passage six times back to back (the first rule, any run
    of 12 words seen 6 times, stopped a run that was working: `docs/WHAT_DID_NOT_WORK.md`). `--tool-timeout` (600 s) kills a command that never
    returns so the model can go on; `--retries` (1) starts the task again after either stop. Every run's event
    stream is kept in `~/.cache/redlite/delegate-logs`. The guards and the retries are tested with fake pi
    scripts only.
  - `redlite setup-claude-code` installs a Claude Code skill (`redlite-worker`): Claude Code plans and reviews, the
    local model writes.
- **More Qwen4 builds** (dev86). `redlite download qwen4-ista-iq3s`, `qwen4-ista-iq3xxs`, `qwen4-swift-iq3s` and
  `qwen4-swift-q4` fetch part 1 of ISTA-DASLab's GSQ-RCO and Swift's builds (15.54 to 24.72 GB); `qwen4-table`
  fetches the n-gram table alone (11.52 GB). `redlite serve --qwen4 NAME` takes an alias or a build's folder name.
  - A build without its n-gram table borrows another build's: the launcher passes it to llama.cpp as `--ple`.
    Swift's published hash of its table equals unsloth's, and unsloth's UD-Q4_K_XL and UD-IQ3_XXS tables are
    byte-identical.
  - M4 Max 48 GiB, context 65536, MTP depth 2: KL divergence from UD-Q6_K_XL 0.033 (Swift Q4_K_XL, where it
    also measures the fine-tuning) to 0.093 (ISTA IQ3_XXS), against 0.030 for UD-Q4_K_XL; decode 108 to 111 tok/s on code; 23.6 to 32.0 GiB resident. The
    default file per RAM class is unchanged.
- **Routed-expert decoders for ISTA-DASLab's builds** (dev86, model-free). IQ2_XXS in the routed-expert decoder on
  the CPU and in Metal, and IQ2_XS and IQ1_M rows in the CPU quant reference that `redlite-qwen4` reads. The Metal
  expert executor test covers 26 gate/down type pairs, the 15 of the two GSQ-RCO builds among them: worst relative
  error 2.68e-7 against the CPU decoder (M4 Max).
- **Metal decode of Qwen4** (dev86, stage 3 of the port, `native/redmetal_qwen4.m`): one token at a time with
  persistent state, every matrix product, the hyper-connections, the Gated DeltaNet, the attention with its indexer
  and the experts on the GPU.
  - Model-free parity only: on a synthetic 16-layer GGUF with 4 residual streams as in the real files, 40 tokens
    CPU against Metal, router ids and kept blocks equal, logits within 2.25e-5 (M4 Max; `redlite-qwen4-metal-test`,
    in `make native`).
  - Real-model parity on two files, short prompts: see the last dev86 bullet.
  - Open check without the GPU (`rl_qwen4_metal_check`, printed by `redlite-qwen4 audit` on macOS): every dense
    matrix of every layer has a row kernel or becomes a float32 copy (at most 4 GiB), the routed expert tensors slice
    per expert and each layer's gate/down pair has a decoder (two different legacy-grid types, IQ2_XS with IQ1_M,
    are now refused at open instead of at the first token). From the tensor directories only: ISTA-DASLab's IQ3_S
    passes with 241 MiB of float32 copies (its BF16 tensors), UD-Q4_K_XL with 130 MiB; every expert pair of both has
    a decoder. The audit lists every dense role over all layers with its types.
- **Batched prefill of Qwen4 on Metal** (dev86, stage 4 of the port): `rl_qwen4_metal_prefill` feeds a chunk of
  tokens layer by layer, every matrix product and the experts batched over the chunk; `redlite-qwen4 metal-parity
  --batch N`, `generate --metal --batch N`.
  - Model-free parity only: on the synthetic GGUF, chunks of 1, 3, 8, 16 and 40 tokens then 8 decode steps against the
    Metal decode and the CPU reference: router ids and kept blocks equal, streams and logits within 3.8e-5 (M4 Max;
    `redlite-qwen4-metal-test`). Real-model parity and a first prompt speed: see the last dev86 bullet.
- **Native tokenizer for Qwen4** (dev86): `redlite-qwen4 tokenize` and `redlite-qwen4 generate` (greedy text in, text
  out on the CPU reference or with `--metal`). `scripts/dev/qwen4_tokenizer_check.sh` compares 71 lines with
  llama.cpp in three modes: identical on UD-Q4_K_XL and ISTA-DASLab's IQ3_XXS (M4 Max).
- **Evaluation** (dev86). `scripts/dev/agent_tasks_xhard.py`: ten self-contained coding tasks of several minutes,
  graded by hidden tests with partial credit, with a self-test; `scripts/dev/xhard_report.py` tabulates the runs.
  `agent_eval.py --driver pi|delegate|review|claude` chooses who does each task, and `--energy` records its GPU
  Joules (`scripts/dev/energy.c`). `scripts/dev/qwen4_bench.py` measures speed, draft acceptance, memory and GPU
  energy of a running `redlite serve --qwen4`.
- **Results pages** (dev86): `docs/FINDINGS.md` (section 11), the README's measured performance and three charts
  (`qwen4_files_decode`, `qwen4_files_kld`, `qwen4_speculation`) gained the Qwen4 rows: the six builds, the
  reasoning-effort sweep and the speculation sweep on the M4 Max, recorded in `benchmarks/m4max-dev86-qwen4-*.json`.
  `make_charts.py` takes a text per series (`texts`).
- **xhard results and three more parity checks** (dev86, M4 Max 48 GiB, llama.cpp 3a4d304 on Metal). The ten-task
  xhard suite ran twice through `redlite delegate` (thinking high, context 131072, 1200 s per task) on UD-Q4_K_XL,
  ISTA-DASLab's IQ3_S and IQ3_XXS and Swift's IQ3_S and Q4_K_XL: 7 to 9 of 10 tasks per run on every file, 332 to
  358 of 360 hidden tests in the second run. It ranks no file: one run per file per round, and the first run used
  the old loop rule, which stopped three tasks. Wall time and GPU energy are not compared because the power state
  changed during the runs. `docs/REDLITE_DEV86_SUBAGENT.md` (section 8), `benchmarks/m4max-dev86-qwen4-xhard.json`
  and the `qwen4_xhard` chart.
  - `redlite-qwen4` passes the short parity checks against llama.cpp on Metal on ISTA-DASLab's IQ3_S and IQ3_XXS and
    Swift's IQ3_S, each with unsloth's n-gram table: same argmax on 48 document and 60 chat tokens, logits within
    1.3e-4, greedy text identical. CPU reference only.
- **`redlite serve --qwen4 --idle-unload SECONDS`** (dev86) passes `--sleep-idle-seconds` to llama-server: the model
  leaves memory after that many seconds without a request and the next request loads it again. Off by default; the
  server `redlite delegate` starts by itself does not pass it.
  - M4 Max 48 GiB, the same llama-server option at 45 s through `--engine-args`: the server's resident set went from
    21.04 GiB (ISTA-DASLab IQ3_S) and 23.84 GiB (UD-Q4_K_XL) to 0.38 GiB; the next request took 1.5 and 1.92 s with
    the files still in the file cache (0.06 s warm). The GPU drew 0.0 W loaded and asleep: it frees memory, not GPU
    energy. A reload from the SSD is not measured.
- **xhard at other efforts, with retries and with self review** (dev86, M4 Max 48 GiB, llama.cpp 3a4d304 on Metal,
  Swift IQ3_S, one run each, all on the 100 W charger). `high` with `--retries 1`: 9 of 10 tasks, 179K tokens, 65 kJ
  of GPU, 36 min (no task was stopped, so the retry did not act); one self-review round: 8, 250K, 102 kJ, 86 min;
  `low`: 9, 137K, 54 kJ, 40 min; `xhigh`: 7, 308K, 112 kJ, 78 min, one task lost to the 1200 s limit with every
  hidden test passing. It ranks no setting; the defaults of `redlite delegate` stay. A full run with the `claude`
  driver is invalid (the supervisor's account had reached its usage limit); a later run on the three tasks plain
  `delegate` had failed at least once (`interp`, `refactor_split`, `db_migrate`; supervisor sonnet) passed 3 of 3
  with every hidden test, one run, the other seven not run with it. The speed bench repeated on the stronger
  charger agrees with the published one. `docs/REDLITE_DEV86_SUBAGENT.md` (section 9),
  `benchmarks/m4max-dev86-qwen4-xhard-settings.json` and the `qwen4_xhard_settings` chart.
- **xhard at `low` on four builds** (dev86, M4 Max 48 GiB, llama.cpp 3a4d304 on Metal, 2026-12-19 21:49 to
  2026-12-20 02:03). Six more runs at `low` on UD-Q4_K_XL, ISTA IQ3_S, Swift IQ3_S and Swift Q4_K_XL: with the
  afternoon's run, 59 of 70 tasks (84.3 %) in seven runs against 67 of 80 (83.8 %) in the eight `high` runs of the
  same builds, 0.83 times the tokens written. Two runs of UD-Q4_K_XL at `low` passed 6 and 10, a larger spread than
  the gap between efforts, so nothing is ranked. Wall time and GPU energy are not compared across the two sets (the
  `high` runs ran mostly at the lower power level; the charger's reading fell from 100 W to 70 W during the night);
  at the same level on Swift IQ3_S, `low` wrote 0.74 times the tokens with 0.80 times the GPU energy in the same
  wall time. `redlite delegate` keeps `--thinking high`; `low` is documented as the choice when energy or time
  matters (the `redlite-worker` skill says so). `docs/REDLITE_DEV86_SUBAGENT.md` (section 10),
  `benchmarks/m4max-dev86-qwen4-xhard-settings.json` (`low_four_builds`).
- **The Qwen4 Metal decode and prefill on real models** (dev86, M4 Max 48 GiB, macOS 27.0.1, 2026-12-19).
  - Fix: the backend attaches the expert slabs' residency set to its queue, as the Qwen3-Next engine does. The batched
    expert encoder makes no slab resident when a plan spans more than three, so from the second prefill chunk on a
    new slab was read as zeros (worst layer 5.2 relative, 1750 expert-set mismatches with chunks of 16).
    `redlite-qwen4-metal-test` gained the case that shows it: a fresh backend, 64 experts per layer, one-token
    chunks, then one chunk of 24 (`docs/WHAT_DID_NOT_WORK.md`).
  - `scripts/dev/qwen4_metal_check.sh` on ISTA-DASLab's IQ3_S and UD-Q4_K_XL (expert cache 4096 MiB): 24 decoded
    tokens, 60 chat ids in chunks of 16, 24 ids in chunks of 5 (a new case), 60 in one chunk, each followed by decoded
    tokens, against the CPU reference: argmax, router sets and kept blocks equal, worst layer 7.4e-6, logits within
    5.2e-5; a chat answer identical to the CPU's. Nothing past 2048 positions on a real model.
  - First speed figure, not a tuned benchmark: ISTA IQ3_S, 17408 MiB cache (no eviction), 1546-token prompt, three
    runs: 103.4 tok/s prompt, 32.9 tok/s decode. llama.cpp on the same file: 1101.7 and 110.7 (MTP depth 2).
    `docs/REDLITE_DEV86_QWEN4_PLAN.md`, stage 3.
  - Long context: `redlite-qwen4 metal-parity` on ISTA IQ3_S with 2545 prompt ids (`tests/fixtures/qwen4_long_ids.txt`,
    chunks of 512) then 6 decoded, cache 17408 MiB: argmax, router sets and kept blocks equal on every token and layer,
    logits within 1.1e-4; the block choice ran from position 2051 (125 of 637 blocks dropped at the end).
    `scripts/dev/qwen4_metal_check.sh MODEL --long` runs it, after a 600-id case of the new decode attention.
  - `RL_QWEN4_PROFILE=1` (CPU split and GPU busy time per decode token) and `=2` (GPU time per stage and per weight
    type, one command buffer per stage). The first profile put 43 % of the GPU time in the naive decode attention
    and 6.7 of 29.8 ms per token in idle time between the 41 syncs.
  - Decode attention on the Qwen3-Next engine's kernels (`attn_gqa`, grouped split-K and merge) when a step attends
    every position: decode 32.75 -> 46.64 tok/s (ISTA IQ3_S, 17408 MiB, 1546-token prompt, medians of three, battery
    80 %, 100 W). `RL_QWEN4_ATTN=0` for A/B.
  - GPU-routed decode when the cache holds every expert (dev21's design: all experts preloaded at open, `rl_route` on
    the residency table, one command buffer per token): 46.64 -> 62.56 tok/s decode, 102.3 -> 109.0 tok/s prompt,
    same text. `RL_QWEN4_GPU_ROUTED=0` for A/B. Concurrent encoders (dev38) did not pay and were reverted.
  - Second round on the decode kernels (same file, cache and prompt, alternated against the binary before, battery
    76 to 78 %, 100 W, same 200 ids in every run): the DeltaNet recurrence with a SIMD group per state row (dev74's
    `dn_state_sg` design), 61.97 -> 65.25 tok/s decode and 108.3 -> 118.6 tok/s prompt, `RL_QWEN4_STATE_SG=0` for
    A/B; F32 products and Q8_0 rows of 1024 values or more with a threadgroup per row (`q4_rows_wide`), 65.47 ->
    69.49, `RL_QWEN4_ROWS_WIDE=0` for A/B. Kept code: decode median 69.27 tok/s over nine runs, prompt 118.8, 13.76
    ms per token. A fused hyper-connection read (five dispatches to three) gave +1.6 to +2.3 % within noise and the
    same profiled wall time, reverted.
  - Independent rerun at 3e86de5, 2026-12-20 (ISTA IQ3_S, 17408 MiB, battery 60 to 67 %, 70 W adapter):
    `qwen4_metal_check.sh --long` all seven checks OK (2551 tokens: argmax, expert and block set mismatches 0, worst
    logit abs 1.173e-04, worst layer rel 1.15e-04); speed runs decode 60.12 (cold), 70.53, 68.87 tok/s, prompt
    101.75, 119.35, 119.35, the same text in all three. README states the current figure (about 69 tok/s, every
    expert resident, no MTP; llama.cpp about 110 with the MTP draft).
  - Third round, 2026-12-20 (ISTA IQ3_S, 17408 MiB, battery 80 %, alternated against the binary before, same 200
    ids in every run). Prefill: the products of chunks of 32 tokens or more dequantized to float32 and run by the
    MPS GEMM (the Qwen3-Next prefill's `enc_gemm`), prompt 117.7 -> 651.9 tok/s, `RL_QWEN4_GEMM=0` for A/B; the
    tiled `attn_fa_b2` while every token attends every position, 656.7 -> 754.1, `RL_QWEN4_ATTN_FA=0`; the chunk's
    CPU router on GCD threads, 763.9 -> 838.3, `RL_QWEN4_PAR_ROUTER=0`. Decode: the FFN in five dispatches fewer
    per layer (router with the shared scalar gate, shared gate + up + SiLU, and `redmetal_topk_down_hc`: expert
    down + weighted sum + the hyper-connection write), 69.02 -> 70.62 tok/s over six pairs,
    `RL_QWEN4_FFN_FUSE=0`. The BF16 matrices read in place by the decode rows saved 0.3 ms of GPU time per token in
    profile 1 but +0.2 % in the runs, reverted. `RL_QWEN4_PROFILE=3` / `4` profile the prefill chunks.
  - Kept code (f343f67), 1546-token prompt, 200 tokens, three runs, battery 80 %, 100 W: ISTA IQ3_S prompt 849.3
    tok/s, decode 70.9; UD-Q4_K_XL with every expert resident (22528 MiB) prompt 586.6, decode 64.3. llama.cpp on
    ISTA IQ3_S the same hour (`qwen4_bench.py`): without MTP prompt 1192.9 tok/s (3440 tokens), decode 77.8 on
    code; with MTP 105.2. `docs/REDLITE_DEV86_QWEN4_PLAN.md`, stage 3, `benchmarks/m4max-dev86-qwen4-metal.json`
    (`third_round`).
  - Checks on f343f67: `qwen4_metal_check.sh --long` on ISTA IQ3_S with 17408 MiB, all seven OK (2551 tokens:
    argmax, expert and block set mismatches 0, worst layer 8.42e-04 at one token, 9.95e-05 with `RL_QWEN4_GEMM=0`);
    the short check on UD-Q4_K_XL with 4096 MiB and with 22528 MiB (GPU-routed), all OK, chat answer identical.
- **The Qwen4 MTP block and speculation, natively** (dev86, M4 Max 48 GiB, 2026-12-20). Stages A, B and C (depth 1).
  - Stage A, CPU reference (`rl_qwen4_cpu_mtp_step`): `blk.40` audited from its tensor names (`nextn.eh_proj`,
    `enorm`, `hnorm`, `hc_head_*`, one attention layer and a 256-expert MoE). The oracle gained `redlite-ref-llama-qwen4
    MODEL mtp` (the block fed as llama.cpp's `draft-mtp` feeds it) and `redlite-qwen4 parity` `--mtp-ref DUMP`
    (`--mtp-eh-ref`: start from llama.cpp's `eh_proj` output); `qwen4_parity.sh` runs it when the file has the block.
    UD-Q4_K_XL, 48 document and 60 chat ids: MTP argmax equal at every position, logits within 5.3e-05, every expert
    set equal; ISTA IQ3_S the same from llama.cpp's `eh_proj` (1.6e-05), whose own 4-column Q4_K product is 0.3 to
    1 % off float32-exact math (`docs/WHAT_DID_NOT_WORK.md`).
  - Fix found in review: the block was stored one past a `layers[RL_QWEN4_MAX_LAYERS]` table, an out-of-bounds write
    a file with 64 trunk layers could trigger. The table has one more entry; the offline test opens and steps such a
    file (UBSan reported index 64 before the fix).
  - Stage B, Metal (`rl_qwen4_metal_mtp_step`, `redlite-qwen4 metal-parity --mtp`): the block on the decode kernels,
    its experts in the same pool (with GPU routing the cache must hold them too: 18432 MiB on ISTA IQ3_S, where
    17408 MiB opens without the block). Against the CPU reference: ISTA IQ3_S, 56 positions at 18432 MiB (GPU-routed)
    and 68 at 4096 MiB, UD-Q4_K_XL 56 at 4096 MiB, MTP argmax and expert sets equal, logits within 4.5e-05.
    Model-free: within 1.5e-05 of the CPU, the trunk bit-identical with and without the block.
  - `redlite-qwen4 generate --metal --mtp-measure`: drafts at depth 1 and 2 beside the trunk, counted and thrown away
    (the output is the same with and without the flag). ISTA IQ3_S, 18432 MiB, greedy: depth 1 accepted 88.7 % on
    the bench's code prompt, 71.5 % on prose, 87.8 % on the 1546-token speed prompt; 2.655 / 2.139 tokens per round at
    depth 2 (llama.cpp's server, depth 2, same file: 77.3 % and 54.2 % of drafts).
  - Stage C, speculation (`redlite-qwen4 generate --metal --mtp`, `rl_qwen4_metal_verify2`, `rl_qwen4_metal_reject_last`):
    the block drafts one token, the trunk runs the pending token and the draft as two rows of one command buffer, each
    row computed as its own decode step would (two-vector row kernels that call the 1-vector kernels' helpers once per
    vector, the attention and a fused expert write per row, a DeltaNet snapshot after row 0), and a rejected draft is
    taken back (snapshot swap, n-gram history, PLE ring slot). `metal-parity --verify` on ISTA IQ3_S: 60 and 2200 ids,
    every row bit-identical to single steps; `qwen4_metal_check.sh` runs it and a `--mtp` chat answer with a cache of
    17408 MiB or more. Speed at 18432 MiB, three alternated runs, battery 76 %, 100 W: 80.93 against 70.27 tok/s on the
    speed prompt (90.5 % of drafts kept), 80.10 against 69.92 on code (88.7 %), 73.41 against 70.03 on prose (70.9 %);
    the ids equal without the flag on all three. llama.cpp's depth 2 gives 105.2 and 86.4 from 77.8 and 77.9. Needs
    every expert resident, the block's included (not on 24 GiB). Fix on the way: `q4_hc_lo` read the second token's
    lanes wrong when the matrix has no write weights (the output head; one token was never affected). Reverted: both
    rows' gate/up in one dispatch (+2.1 %, profile within noise). Then two host-side changes: the argmax over the
    logits in two vectorized passes (0.40 -> 0.03 ms, the same index): `--mtp` 81.05 -> 85.67 tok/s on the speed
    prompt, plain decode 70.78 -> 72.32, code 84.49 against 72.71, prose 77.50 against 72.52; and the block over the
    prompt in chunks (`rl_qwen4_metal_mtp_fill`): the prompt with `--mtp` 540 -> 819 tok/s (850 without the block).
  - Checks on c4e21c1: `qwen4_metal_check.sh --long` on ISTA IQ3_S (17408 MiB) all nine OK, the short check on
    UD-Q4_K_XL (4096 MiB) all five OK, `local_ci.sh` PASS, `quick_parity.sh` on the Qwen3-Next IQ2_XXS file four of
    four PASS (the expert pool and the engine library are shared with Qwen3-Next).
- **Qwen4 Metal: bounded expert cache and a fourth round on the decode** (dev86, M4 Max 48 GiB, ISTA IQ3_S, 1546-token
  prompt, 200 tokens, three alternated runs, battery 77 %, 100 W; the file in the page cache, not a 24 GiB figure).
  4096 MiB: decode 45.07 tok/s, prompt 640.98, 38848 expert loads; 8192 MiB: 48.23 and 586.02, 29001 loads; every
  expert resident (17408 MiB): 70.86 and 849.26. Two decode attempts below the 2 % bar, reverted: the
  hyper-connection read fused (71.22 against 71.38) and the router in one SIMD group (72.06 against 70.89, +1.65 %).
  `docs/REDLITE_DEV86_QWEN4_PLAN.md`, stage 3, `benchmarks/m4max-dev86-qwen4-metal.json` (`bounded_cache_speed`,
  `mtp`, `fourth_round`).
- **Qwen3-Next regression on this branch** (M4 Max 48 GiB, 2026-12-19, at e96fad1): `scripts/regress_m4.sh` on the
  reference IQ2_XXS file, pass=60 fail=0 skip=0. The Qwen4 Metal decode changes that came after it touch only
  `native/redmetal_qwen4.m`, which no Qwen3-Next binary links, except f343f67, which adds a kernel and an entry point
  to `redmetal_topk.m` (existing paths unchanged): `scripts/dev/quick_parity.sh` on the reference IQ2_XXS file at
  d5114d7 passed its four checks (engine parity, GPU-routed parity, logits against llama.cpp, greedy identical).

## 0.9.8 — 2026-10-21

**Programming on a 48 GiB Mac: Red Lite CG2.**
- **Red Lite CG2** (dev85, `redlite download coder-48gb`, 33.5 GB), Qwen3-Coder-Next with G2's recipe (IQ3_S experts
  on more layers). On the M4 Max:
  - Aider's polyglot benchmark (127 exercises in Python, JavaScript, Rust and C++, two tries): 59.8 %, against
    49.6 % for Bartowski's IQ3_XXS and 25.2 % for CF2.
  - The hard agent suite with pi at 64K: 12 of 12 tasks with no loop, against 9 of 12 for CF2.
  - It decodes at 79–98 tok/s with prompt lookup, and every expert stays resident up to about 96K positions.
  - `bartowski-coder-48gb` is now Bartowski's IQ3_XXS, which `coder-48gb` fetched before.
- **`redlite serve --native --coder`** and `redlite chat --coder` take the best Qwen3-Coder-Next file in the models
  folder that the Mac can hold: CG2 on 48 GiB, CF2 below. `redlite setup-pi` prints that command.
- **No GPU memory work off the engine thread** (dev85). The expert cache creates all its Metal buffers when the
  engine opens, instead of from the loader threads during decoding (`RL_POOL_EAGER=0` restores the old behaviour).
  - That pattern matches the macOS `IOGPUFamily` kernel panics of issue #80.
  - Output is identical, and opening takes about 11 ms longer.
  - No panic occurred during this milestone's GPU work; the driver bug itself is Apple's (FB25130929).
- **`scripts/dev/polyglot_eval.py`** runs Aider's polyglot benchmark against `redlite serve`.
- **Measured and not kept:** raising the GPU limit on 48 GiB Macs (macOS's default already exceeds what CG2 needs at
  128K; the planner's 70 % rule is what stops it). Details in `docs/REDLITE_DEV85_CODING_M4MAX.md`.


## 0.9.7 — 2026-10-12

**24 GiB coding agents at full speed with no extra flag.**
- **24 GiB agents at full speed by default** (dev83). With no `--kv`, `redlite serve --native` and `redlite chat` pick
  the half KV cache exactly where it is what lets every expert stay resident: a 24 GiB Mac after `redlite gpu-limit`,
  with a 64K window. It is not picked when every expert already fits with the float cache, when the cache stays
  bounded either way, or when `--cache-mib` is given.
  - `--kv f32` keeps the float cache.
  - On the M4 Pro this setup decoded agent sessions at 35–51 tok/s against 17–25 (dev80).
  - Its logits differ from the float cache's by a mean KL of 0.004 at 32K (dev81).
  - Verified by tests; the automatic choice itself has not yet run on the M4 Pro, which was offline. The
    configuration it selects is the one dev80 measured there.
- **Below 24 GiB** (dev82): `redlite chat` and `serve` note that the Mac is below the target and suggest
  `--cache-mib 2048` and contexts of 8K or less, and `redlite gpu-limit` says why there is nothing to set.
- **Measured and not kept:** the GPU counters of the prefill attention (float32-bound, occupancy 18 %), and
  half-operand matrix products there (three times slower on the M4 Max), in `WHAT_DID_NOT_WORK.md`.


## 0.9.6 — 2026-10-09

**Coding agents on a 24 GiB Mac: every expert resident at 64K.**
- **24 GiB Macs, a 64K agent window with every expert resident** (dev80): after `redlite gpu-limit`, add `--kv f16`
  to `redlite serve --native`. On the M4 Pro the hard agent suite decoded at 35–51 tok/s and prefilled at 218–307
  tok/s, against 17–25 and 139–233 with the 4 GiB cache; 5 of 6 tasks per run, against 5–6 of 6.
  - The server and `redlite chat` now print a tip when the float KV cache is what keeps full residency out.
  - Measurements are in `docs/REDLITE_DEV80_24GB_LONG_CONTEXT.md`.
- **The half KV cache is safe to recommend** (dev81). At 32K on new prose its logits differ from the float cache's by
  a mean KL of 0.004, about 50 times less than CF2 differs from Bartowski's IQ2_XXS; the same top token in 487 of
  500 positions; perplexity +0.26 %.
- **Faster decode attention at long contexts** (dev81, exact). The decode attention keeps eight values in flight per
  thread instead of four, with the same summation order and bit-identical logits.
  - With the half cache: +4 % decode at 32K on the M4 Pro (−14 % for attention), −13 % attention on the M4 Max.
  - With the float cache: up to −6 % attention.
- **Measured and not kept:** three rewrites of the prefill attention for long contexts (`WHAT_DID_NOT_WORK.md`).


## 0.9.5 — 2026-10-09

**24 GiB Macs: one command for full speed.**
- **`redlite gpu-limit`** (dev79): raises macOS's GPU memory limit to what full residency needs on a Mac below
  40 GiB (with `sudo`). `--boot` installs the LaunchDaemon that sets it at every restart, and `--off` restores the
  default. It does nothing when the limit is already enough, and refuses limits that leave macOS less than 2 GiB.
  - With the bounded expert cache, `redlite chat` and `redlite serve --native` now print a one-line tip pointing to it.
    On the 24 GiB M4 Pro, the raised limit gives 59 tok/s against 36 with the 4 GiB cache.
  - Verified on the M4 Pro: the dry runs, the "nothing to do" case and the real `sysctl` path.
- **Measured and not kept** (`docs/WHAT_DID_NOT_WORK.md`): decoding a bounded-cache token in one command buffer with
  an event hand-off per layer (dev78, dev79). It is 7–10 % slower than the synchronous path on the 24 GiB M4 Pro.
  With identical work, the GPU runs the same kernels more slowly after waiting for the CPU.


## 0.9.4 — 2026-10-08

**Coding agents: no more recomputing whole conversations.**
- **The server rewinds instead of starting over.** When pi sends the model's last answer back re-rendered (a tool call
  re-serialized), the server used to prefill the whole 20–40K-token conversation again (30–75 s on the M4 Max). It
  now keeps the DeltaNet state of the end of each prompt and returns to it. On the M4 Max the hard agent suite went
  from 5 to 2 full recomputes over two runs (the 2 left are pi's own compactions), and from 386 to 282 s of prefill
  per run. The answers are exactly those of a fresh server.
- **Measured on the 24 GiB M4 Pro** (0.9.3 against 0.9.1): decode +11–12 % with the 4 GiB expert cache and +19–23 %
  with every expert resident, prompt ingestion +6–11 %.
- **Against MLX, the same day** (M4 Max, Qwen3-Coder-Next): Red Lite CF2 decodes at 99 tok/s against 87–90 for MLX's
  3-bit file, with half the memory; MLX ingests long prompts a third faster.
- Prompt ingestion: the DeltaNet recurrence handles two state rows per simdgroup (bit-identical, −1 %).
- Validation: `regress_m4.sh` 60 / 0 / 0 on the reference file with the new `server.rewind_greedy`; local CI.


- dev77: **the server rewinds instead of recomputing a conversation** (`docs/REDLITE_DEV77_AGENT_PREFILL.md`).
  - Coding-agent sessions spent more time in prefill than in decode (773 against 648 s on the M4 Max). Most of it went
    to whole conversations recomputed when pi sent the model's last answer back re-rendered.
  - The server now marks the DeltaNet state after every prompt and returns to it in that case. Full recomputes over
    4K tokens fell from 5 to 2 in two runs each (the 2 left are pi's compactions), prefill per run 386 → 282 s.
  - Exact: `server.rewind_greedy` checks that a re-rendered answer rewinds and answers as a cold server.
  - M4 Pro 24 GiB, 0.9.3 against 0.9.1: decode +11–12 % with the 4 GiB cache and +19–23 % with every expert resident;
    prompt ingestion +6–11 %.
- dev76: **MLX measured again the same day, one more prefill step** (`docs/REDLITE_DEV76_MLX_SAMEDAY.md`).
  - CF2 decodes at 99 tok/s against 87–90 for MLX's 3-bit file, with half the memory. MLX ingests long prompts a
    third faster (1,435 against 1,070 tok/s).
  - The prefill DeltaNet recurrence handles two state rows per simdgroup (bit-identical, −1 % prefill time).
  - Three ideas weighed and not started: a chunked DeltaNet prefill, a new expert format, and 32-pair gate/up passes.

## 0.9.3 — 2026-10-08

**Prompt ingestion +9 %, and `--kv f16` in the launcher.**
- **`redlite chat` / `redlite serve --native --kv f16`:** the half-precision KV cache of 0.9.2 as an option, with the
  GPU planner counting 24 KiB per position. Half the context memory, faster decode at long contexts; outputs can
  differ slightly from the default float cache.
- **Prompt ingestion, Qwen3-Coder-Next CF2 on the M4 Max:** 945 → 1,026 tok/s at 1.4K tokens and 940 → 1,026 at 8K:
  - the dense projections run on Apple's MetalPerformanceShaders GEMM (12.6–12.9 TFLOPS against 10.1–10.8);
  - the IQ1_M expert matrix kernels decode two weight groups per thread, which share their scales (bit-identical).
- **Decode about +1 %:** the routed down projection and the MoE tail in one dispatch (identical output), and gate/up
  rows with 16 lanes.
- Measured on the M4 Max only.
- Validation:
  - `regress_m4.sh` 59 / 0 / 0 on the reference file and 46 / 0 / 13 on CF2;
  - `quick_parity.sh --long` 5 / 5 on both;
  - local CI.


- dev75: **`--kv f16`, prefill on MPS, two decode steps** (`docs/REDLITE_DEV75_KV_PREFILL_MPS.md`).

## 0.9.2 — 2026-10-08

**Faster decode: +15 % on the M4 Max and +11–21 % on the 24 GiB M4 Pro with Qwen3-Coder-Next CF2.**
- **Four decode kernels rewritten after profiling a real token** in Xcode (`RL_GPU_CAPTURE_STEP`):
  - the Q4_K projections read their quants as 32-bit words, one item per pair of sub-blocks (−16 to −20 % per
    projection). Q4_K is 864 MiB of the weights CF2 and F2 read per token;
  - the IQ1_M expert decoder reads each shared `qh` byte and scale once for two groups;
  - the DeltaNet state update runs one SIMD group per state row, with no threadgroup barrier;
  - the Q5_K output head uses the Q4_K layout (−14 %);
  - the shared expert's last two steps run beside the routed experts, and the DeltaNet convolution window is shifted
    in place (same kernels, identical output).
- **Decode, Qwen3-Coder-Next CF2:**
  - M4 Max, every expert resident: 85.3 → 97.8 tok/s at short context, 66.7 → 74.1 at 32K. That is slightly faster
    than MLX's 3-bit file (94–96 tok/s), which is 14.5 GiB larger;
  - M4 Pro 24 GiB: 31.8 → 35.4 tok/s with the 4 GiB expert cache, 48.0 → 58.1 with every expert resident (+11 % and
    +15 % at 32K);
  - Bartowski's IQ2_XXS (fewer Q4_K weights): M4 Max 83.5 → 90.9 tok/s (53.0 → 56.0 with the 4 GiB cache); M4 Pro
    33.9 → 37.3 with the 4 GiB cache and 46.2 → 52.4 with every expert resident (six-prompt medians).
  - a file rewrite with prompt lookup, M4 Max: 108.7 → 117.2 tok/s with every expert resident, with output identical
    to 0.9.1.
- **Coding-agent sessions on the M4 Max** (hard suite, every expert resident, 64K, prompt lookup): decode 5–11 % faster
  depending on the context, 11 / 12 tasks passed by both releases.
- **Prompt ingestion and quality are unchanged** (engine perplexity of CF2: code 2.5623 → 2.5637, text 16.658 → 16.655).
- **Half-precision KV cache, opt-in** (`RL_KV_F16=1`): +9 % decode at 32K, +13 % at 64K, and half the cache memory.
  With it, MTP plus a 32K context fits a 24 GiB Mac with every expert resident. It is not the default because on CF2
  it moved the 1200-token comparison with llama.cpp past its bounds (KL 5.8e-2).
- New dev tools: `decode-expert-bench`, `prefill-gemm-bench`, `agent_eval.py --repo-ref`, more `kernel-bench` shapes.
- Thirteen kernel attempts that did not pay are in WHAT_DID_NOT_WORK, with their measurements.
- Validation:
  - `regress_m4.sh` on the reference IQ2_XXS file and on CF2;
  - `quick_parity.sh --long`;
  - local CI.


- dev74: **decode kernels, half KV opt-in** (`docs/REDLITE_DEV74_DECODE_KERNELS.md`).

## 0.9.1 — 2026-10-08

**Prompt lookup on 24 GiB Macs too.**
- **The 2-row verify behind MTP and prompt lookup no longer needs every expert resident.** With a bounded expert cache
  it loads the union of both rows' experts in one step, with prefetch.
- **`redlite serve` and `redlite chat` use prompt lookup with a bounded cache too**, with exact routing instead of
  cache-aware routing. On the M4 Pro 24 GiB with the 4 GiB cache and a 64K window, coding-agent decode was 7–10 %
  faster than the old default, with exact answers. Rewriting a file there went from 31.9 to 37.8 tok/s.
- **Fixed on the way:** the expert pool wrote its slot and weight tables into shared buffers at encode time. Two
  encodes in flight would have read each other's tables; plain decoding never had two. The tables now go into the
  command buffer.
- **Measured against MLX** on the M4 Max (FINDINGS section 3).
  - MLX's 3-bit Coder decodes about 20 % faster and ingests prompts about 50 % faster, but needs 32.5 GiB.
  - MLX's 2-bit Coder corrupted a file it was asked to copy.
- **The drift from llama.cpp past 64K is numerics, not a bug:** per-layer dumps were checked at 32K and 64K.
- **GPU profiling of the kernels with Xcode** (`prefill-attn-bench`, `prefill-expert-bench`, `RL_GPU_CAPTURE`). First
  profile: the prefill attention is float32-bound, at 14 % occupancy with 166 registers per thread.
- Validation:
  - `regress_m4.sh` 59 / 0 / 0, with the new `engine.verify_bounded` and `engine.verify_full`;
  - `quick_parity.sh --long` 5 / 5;
  - local CI.


- dev72: **bounded-cache verify, MLX, the llama.cpp drift, GPU profiling**
  (`docs/REDLITE_DEV72_BOUNDED_VERIFY_PROFILING.md`).

## 0.9.0 — 2026-10-07

**Faster coding agents: prompt lookup speculative decoding.**
- **`redlite serve` drafts tokens from the conversation** and verifies each one exactly in the 2-row pass MTP uses. A
  draft is the token that followed the latest earlier occurrence of the context's last three tokens.
  - The output does not change, at any temperature.
  - On by default with every expert resident and no MTP head, which is Qwen3-Coder-Next's case. `--no-lookup`
    turns it off.
- **Coding-agent sessions on the M4 Max (CF2):** decode 15–25 % faster at every context length in two sets of
  runs, with 73–85 % of the drafts accepted.
- **24 GiB M4 Pro** with every expert resident (raised GPU limit, 32K): agent decode 28–29 % faster.
- **`redlite chat` does it too** (`redlite-generate --lookup`): a turn that rewrites a function went from 79 to
  110 tok/s.
- **Rewriting a file:** 80 → 109 tok/s on the M4 Max, 45 → 60 on the M4 Pro 24 GiB. Prose is unchanged, because few
  drafts are proposed there.
- Validation:
  - `regress_m4.sh` 57 / 0 / 0, with the new `server.lookup_greedy` and `generate.lookup_greedy`;
  - `quick_parity.sh --long` 5 / 5;
  - local CI.


- dev70: **prompt lookup** (`docs/REDLITE_DEV70_PROMPT_LOOKUP.md`).
  - **Code:**
    - `rl_lookup_draft`, with self-test cases;
    - `redlite-server --lookup`;
    - `redlite serve` default and `--no-lookup`;
    - `server_check.py --lookup`;
    - `scripts/dev/server_log_decode.py`.
  - **Finding:** a half-precision micro-benchmark shows half and float matrix products at the same rate on the M4 Max.
- dev71: **prompt lookup in `redlite-generate`/`redlite chat`, and three things not kept.**
  - **Added:** `RL_SERVER_TRACE` and `scripts/dev/lookup_sim.py`.
  - **Not built:** several drafts per verify, which simulates to at most +5–14 %.
  - **Not kept:**
    - an 8-simdgroup prefill attention kernel (slower);
    - the 3-bit Coder with lookup (15 / 18, decode 13 % slower than CF2).

## 0.8.2 — 2026-10-07

**Decode attention closer to the memory bandwidth.**
- **Faster decode at 64K–256K tokens:** +4 % at 64K, +13 % at 128K and +11 % at 256K on the M4 Max (`decode-bench`,
  CF2). The decode attention now reads the KV cache at about 480 GB/s.
- **How:**
  - the score pass reads each key row in whole 128-byte lines, eight threads per row;
  - the merge of the per-block results finds its maximum with every thread, and keeps four loads in flight.
- Validation:
  - `regress_m4.sh` 55 / 0 / 0 and `quick_parity.sh --long` 5 / 5 on the reference file (M4 Max);
  - needles at 62K and 127K;
  - local CI.


- dev67: **decode attention, score pass and merge** (`docs/REDLITE_DEV67_DECODE_ATTENTION_MERGE.md`).
  - **Kernel:** `attn_gqa_merge` 4.2 → 1.3 ms at 256K, bit-identical. `kernel-bench` −13 / −14 % at 64K–256K
    (M4 Max), −8 to −16 % on the M4 Pro.
  - **RoPE probe:** RoPE precision is not the cause of the KL drift from llama.cpp past 64K.

## 0.8.1 — 2026-10-07

**Faster decode at long contexts.**
- **Decode attention:** the value pass now keeps four loads in flight (same summation order, bit-identical), and
  from 12K positions the kernel uses 256-position blocks. The KV cache is read at about 415 GB/s instead of 290 on the
  M4 Max.
- **Decode through the server, M4 Max, CF2:** 41 → 48 tok/s at 62K tokens, 26 → 33 at 127K, 16 → 22 at 256K, with
  the same answers. On the 24 GiB M4 Pro, decode attention is about a third faster (`kernel-bench`).
- Validation:
  - `regress_m4.sh` 55 / 0 / 0 and `quick_parity.sh --long` 5 / 5 on the reference file (M4 Max);
  - needles at 62K, 127K and 256K;
  - local CI.


- dev66: **decode attention at long contexts** (`docs/REDLITE_DEV66_DECODE_ATTENTION.md`).
  - **Kept:**
    - four value loads in flight in `attn_gqa_split_g`;
    - `rl_attn_auto_blk()` (256-position blocks from 12,288 positions);
    - the kernel self-test now covers 256-position grouped blocks;
    - `kernel-bench` adds 1K–16K.
  - **Not kept** (WHAT_DID_NOT_WORK):
    - two prefill attention kernels (GQA-shared tiles, Q from device memory), byte-identical and slower;
    - two decode variants.

## 0.8.0 — 2026-10-06

**The model's full 262K context, and a 64K window for coding agents.**
- **Long contexts, measured:** a prompt of this repository's code with three hidden passphrases is searched
  correctly at 62K, 127K and 256K tokens on the M4 Max (ingestion 518 / 320 / 182 tok/s, decode 41 / 26 / 16), and at
  62K and 127K on a 24 GiB M4 Pro with experts streamed from the SSD.
- **Faster long prompts:** a prefill attention kernel with 16-token tiles and the softmax on every simdgroup,
  bit-identical to the old one, cuts prefill attention by 20 % at 32K and 29 % at 64K.
- **A 64K agent window by default:** on the M4 Max CF2 passed 16 of 18 harder agent tasks with 64K and 10 of 18
  with 32K. `redlite setup-pi` writes 64K. With 64K, CF2 matches Bartowski's 3-bit Coder (16 / 18) at 12 GB less.
- **Agreement with llama.cpp up to 128K:** the top token agrees at every position checked. The KL drifts to 0.025
  at 128K.
- Validation:
  - local CI;
  - `regress_m4.sh` 55 / 0 / 0 and `quick_parity.sh --long` 5 / 5 on the reference file (M4 Max);
  - agent runs and needle runs on both Macs.


- dev65: **long contexts, a harder agent suite, the context window.**
  - **Tools:**
    - `scripts/dev/needle_check.py`;
    - `redlite-engine decode-bench` (`--start-position`, `--fill-state`);
    - a decode-attention section in `kernel-bench`;
    - `agent_eval.py --suite hard` (six tasks, each validated), `--temperature`, `--append-system`;
    - oracle `--prefix-batch` and `--tokens @FILE`.
  - **Prefill:** `attn_fa_b2` by default (`RL_PREFILL_FA2=0` for A/B).
  - **Agents:** hard suite on both Macs, 16 / 18 for CF2 and IQ3_XXS at 64K, CF2 10 / 18 at 32K. On the M4 Pro: CF2
    12 / 18 at 32K and at 64K, Bartowski's IQ2_XXS 6 / 18.
  - **Fixes:** `tokenize --text` warns when it truncates.
  - **Traps** (WHAT_DID_NOT_WORK):
    - a 25 W charger that slowed the night's runs;
    - llama.cpp's batched path as an oracle;
    - a decode attention variant.
  - `docs/REDLITE_DEV65_LONG_CONTEXT_AGENTS.md`, FINDINGS sections 6 and 9 with two charts.

## 0.7.0 — 2026-10-06

**A better Qwen3-Coder file, an agent temperature that avoids loops, and a better option for 48 GiB Macs.**
- `redlite download coder` fetches **Red Lite CF2**, Qwen3-Coder-Next at the size of Bartowski's IQ2_XXS (19.32 GB):
  code perplexity −3.3 %, 12 of 12 harder agent tasks on the M4 Pro 24 GiB (Bartowski's file 7) and on the M4 Max
  (10). `bartowski-coder` keeps the previous file.
- `redlite setup-pi` sets **temperature 0.3** for the agent: the 2-bit Coder looped 4 times in 36 sessions at 0.7
  and above, never at 0.3.
- The server honours **`presence_penalty` and `frequency_penalty`** (OpenAI semantics), with server-wide defaults.
- `redlite download 48gb-g2` fetches **Red Lite G2** (31.24 GiB) for 48 GiB Macs: perplexity −0.65 % on text and
  −1.4 % on code against IQ3_XXS, the same decode speed with MTP. `redlite chat` prefers it when present. `48gb`
  stays IQ3_XXS, because G2 fills the Mac with 25K-token prompts.
- At the default GPU limit the planner's 70 %-of-RAM rule counts the context's KV cache; `chat` and `serve` turn
  MTP off when it does not fit at the chosen context.
- **The project site** has the documentation and a search: https://redlite.alfonsodaniello.it/.
- Validation:
  - local CI;
  - `regress_m4.sh` on G2 (39/3/13, the three failures explained), `quick_parity.sh` 4/4, `server_check.py` with
    MTP (M4 Max);
  - agent runs on both Macs.


- dev64: **a better file for 48 GiB Macs.**
  - Variants of Bartowski's IQ3_XXS from the same Q8_0 source (`quant_mix.py` dev63 options):
    - G1, Q8_0 dense, −0.4 %;
    - G2, IQ3_S experts, −0.65 % text / −1.4 % code;
    - G3, both, −1.0 % / −1.7 %, but above the 70 % rule with MTP.
  - **G2:** decode with MTP 90.7 tok/s against 89.3 for IQ3_XXS (M4 Max, six prompts). It passes the parity checks;
    its two long-context argmax swaps are near-ties.
  - **Long prompts:** with 25K tokens G2's prompt ingestion varied from 401 to 676 tok/s with the Mac swapping
    (IQ3_XXS 596–638).
  - **Planner:** `native_full_residency_fits` counts the KV cache, and `chat` / `serve` print "MTP off" when the head
    does not fit at the context.
  - `docs/REDLITE_DEV64_48GB.md`, FINDINGS section 10 with a chart.
- dev63: **penalties, agent loops against sampling, a Red Lite quantization of Qwen3-Coder-Next.**
  - **Penalties:** `presence_penalty` / `frequency_penalty` in the sampler (over the generated tokens) and the server
    (request fields, `--presence-penalty`, `--frequency-penalty`).
  - **Coder quantization:** CE3 and CF2, from Bartowski's Q8_0 with F2's and E3's recipes. They were judged by
    perplexity on text and on a new frozen code corpus (`perplexity.sh --corpus`), then by the agent suite on both
    Macs. **CF2** is published at `alfodaniello/Qwen3-Coder-Next-RedLite-GGUF`.
  - **Loops:** four sampling settings × 12 tasks on the M4 Pro. Pass rates 7–9 of 12 (noise); loops 4 in 36
    sessions at temperature ≥ 0.7, none at 0.3.
  - **A trap:** the first run of that study measured two tests that read the machine's GPU limit (raised on the
    M4 Pro), so two tasks could not pass there. The tests now patch it (`WHAT_DID_NOT_WORK.md`).
  - **Also:**
    - `quant_mix.py --keep-experts / --set / --dense-map / --base-type / --print-types`;
    - a load-proof two-worker server test;
    - `scripts/dev/build_site.py` for the site's docs and search.
  - `docs/REDLITE_DEV63_CODER_QUANT_SAMPLING.md`, FINDINGS section 9 with two charts.

## 0.6.1 — 2026-10-05

**Agents on a 24 GiB Mac without `sudo`, and sturdier tool calls.**
- `redlite setup-pi` configures the pi coding agent.
- At the default GPU limit (experts from the SSD) agents pass as with everything resident, 20–50 % slower.
- The 48 GiB IQ3_XXS file streams on 24 GiB at 29 tok/s.
- **The server:**
  - accepts long agent sessions (up to 16,384 messages; 256 before);
  - tolerates a frequent slip of the 2-bit Qwen3-Coder in its XML calls;
  - logs calls it cannot parse.
- Harder agent tasks on this repository: Qwen3-Coder-Next 70 %, F2 50 %, the full-precision model 83 %.
- Validation:
  - local and hosted CI;
  - protocol tests under ASan+UBSan;
  - real-model agent runs on the M4 Max and the M4 Pro.


- dev62: **five follow-up tests.**
  - **Cache-aware routing** costs +0.19 % (IQ3_XXS) and +0.06 % (F2) engine perplexity with the 4 GiB cache.
  - **Full-precision reference:** Qwen's API model passes the five dev60 tasks 15/15, so they are too easy.
  - **Harder tasks** on a copy of this repository (`agent_eval.py --suite repo`): API 10/12, Qwen3-Coder-Next
    14/20, F2 6/12.
  - **IQ3_XXS with the agent** on the 24 GiB Mac from the SSD: 15/15, but twice F2's time.
  - **`--parallel 2` with two agents:** 2–5 %.
  - **Server fixes found by the runs:**
    - chat messages on the heap, up to 16,384 (256 were hit by an agent session);
    - XML calls with `<KEY>` for `<parameter=KEY>` accepted (2-bit Qwen3-Coder);
    - unparsed calls logged.
  - `docs/REDLITE_DEV62_AGENT_TESTS.md`, FINDINGS section 9 with a chart.
- dev61: **the 24 GiB Mac at the default GPU limit** (bounded 4 GiB expert cache, experts streamed from the SSD).
  M4 Pro:
  - **Coding agent:** pi installed on the same Mac; F2 and Qwen3-Coder-Next pass 15/15 each, 20–50 % slower than
    with every expert resident.
  - **IQ3_XXS** (29.6 GiB, perplexity 14.29) streams at 29.3 tok/s decode against 34.0 for F2, and ingests
    208–334 tok/s.
  - **Cache size:** 8 and 12 GiB caches cut the reads but not the time; 4 GiB stays.
  - **`redlite setup-pi`:** writes pi's provider for `redlite serve --native`, keeps other providers and the
    file's permissions (new file 0600).
  - `docs/REDLITE_DEV61_STREAMING_24GB.md`, FINDINGS section 5 with a chart.

## 0.6.0 — 2026-10-04

**Coding agents on a local 80B model.**
- `redlite-server` speaks OpenAI tool calling, rendered exactly as the model's own chat template: Qwen3-Next JSON
  or Qwen3-Coder XML.
- Agent loops keep the engine state between turns.
- With the pi coding agent, 5 scripted tasks × 3 runs:
  - Qwen3-Coder-Next IQ2_XXS 15/15 (M4 Max) and 14/15 (M4 Pro 24 GiB);
  - Red Lite F2 15/15 on the M4 Pro 24 GiB.
- The README has a ready pi configuration. `redlite serve --native` picks the model like `redlite chat`.
- Hosted CI is back (Linux and macOS).
- Validation:
  - local CI and hosted CI PASS;
  - protocol tests under ASan+UBSan;
  - real-model tool round trips with F2, Bartowski's IQ2_XXS and Qwen3-Coder-Next (M4 Max);
  - agent runs on both Macs.


- dev59: **OpenAI tool calling in `redlite-server`.** It accepts `tools` (with `tool_choice`), assistant
  `tool_calls` and `tool` messages, and renders them as the model's own chat template does: Qwen3-Next JSON or
  Qwen3-Coder XML, chosen from the GGUF.
  - The calls the model writes come back as `tool_calls` with `finish_reason: "tool_calls"`, streaming included.
  - Prompts are byte-identical to the Jinja templates (tests against both).
  - An agent's next turn reuses the engine state: 203 of 230 prompt tokens with F2, 350 of 377 with
    Qwen3-Coder-Next.
  - New regress check `server.tool_call`. `docs/REDLITE_DEV59_TOOL_CALLS.md`.
- dev59b/dev60: **a coding agent on the native server.** Measured with the pi agent and
  `scripts/dev/agent_eval.py`, five scripted tasks, three runs each:
  - Qwen3-Coder-Next IQ2_XXS 15/15 on the M4 Max and 14/15 on the M4 Pro;
  - Red Lite F2 15/15 on the M4 Pro 24 GiB (6–29 s per task) and 14/15 on the M4 Max.
  - **Fixes found by the measurement:**
    - call arguments are rendered in `json.dumps` form, because agents send them back re-serialized;
    - the content before a call keeps all but the template's one separator newline;
    - with these two, agent turns reuse the engine state (F2 on the M4 Max: 0 % → 73 % median);
    - JSON calls with wrong closing brackets are repaired (F2 11 → 14 of 15).
  - `RL_SERVER_DEBUG_REUSE=1` logs where a prompt diverges from the held state.
  - `docs/REDLITE_DEV60_CODING_AGENT.md`, README *Use with a coding agent*.
- ci: hosted CI restored now that the repository is public (Linux as before, plus macOS running
  `scripts/dev/local_ci.sh`). It caught unused parameters in the non-Metal branches of `rl_engine_verify2` and
  `rl_engine_mtp_draft`, now fixed.

## 0.5.7 — 2026-10-04

**Fix:** in 0.5.6 `redlite chat` and `serve` did not see the F2 file on the full-residency path (a Mac with 40 GiB or
more, or a raised GPU limit). With only F2 in the models folder they answered "No native model found"; with E3 there
too, they picked E3. One preference list now serves both paths (`NATIVE_SMALL_MODELS` follows the 48 GiB file), with a
test of the raised-limit path. Checked on the M4 Pro: F2, every expert resident, MTP.

## 0.5.6 — 2026-10-04

**A better 24 GiB file: Red Lite F2.** Same size as Bartowski's IQ2_XXS (19.32 GB), perplexity 15.38 against 16.22
for E3 and 16.37 for Bartowski's scheme. `redlite download 24gb` fetches it and `redlite chat` prefers it. Plain
decode is 3 % slower than E3; with MTP on a 24 GiB Mac it is as fast or faster. Validation: `regress_m4.sh` 41/0/13
and `quick_parity.sh` on the M4 Max; token-identical greedy output on the M4 Pro.


- dev58: **dense weights with more precision, at the same size.** `quant_mix.py --dense-type` raises the 2-bit dense
  projections every token reads (about 290 MiB):
  - F1: IQ3_XXS, IQ2_XS experts on layers 38–47, 19.33 GB;
  - F2: Q4_K, IQ2_XS experts on layers 40–47, 19.32 GB.
  - **Perplexity** 15.42 / 15.38 against E3's 16.22 (paired t = −16 / −15).
  - **API agreement:** F2 5 identical answers, 15.2 % mean matching words; E3 4, 13.6 %.
  - **Speed:** plain decode −1 % / −3 %; with MTP on the M4 Pro as fast or faster.
  - F2 passes `regress_m4.sh` 41/0/13 and `quick_parity.sh` (M4 Max). It is on Hugging Face, and
    `redlite download 24gb` now fetches it (`e3` the previous file). `docs/REDLITE_DEV58_DENSE_PRECISION.md`.

## 0.5.5 — 2026-10-04

**Two requests at once, Homebrew, the GPU limit at boot.**
- `redlite serve --native --parallel 2` decodes two requests in one pass with every expert resident (M4 Pro: total
  throughput +28 %, +10 % against MTP; answers unchanged).
- Homebrew: `brew tap alfofire2/redlite https://github.com/alfofire2/dwarfstar-red-lite && brew install redlite`
  (binaries and CLI from this release's tarball, models in `~/.redlite/models`).
- A LaunchDaemon recipe sets the GPU limit at every boot; `redlite doctor` recognizes it.
- Known issue: on macOS 27.0.1 the GPU driver kernel-panicked twice on an M4 Max under Red Lite's Metal work (see
  `docs/WHAT_DID_NOT_WORK.md`).
- Validation: local CI PASS; `regress_m4.sh` IQ2_XXS 54/0/0 (M4 Max), E3 49/0/1 (M4 Pro).


- dev56: **two server requests at once.** `redlite-server --parallel 2` (and `redlite serve --native --parallel 2`)
  decodes two requests in one pass over the weights, with every expert resident.
  - **Engine:** slots (`rl_engine_slots_enable` / `rl_engine_select_slot`) and `rl_engine_step_pair`, the 2-row
    verify with row 1 on the other slot's state.
  - **Server core:** N worker threads.
  - **M4 Pro 24 GiB, E3 file:** total throughput 43.5 → 55.9 tok/s without MTP, 51.0 → 56.0 against MTP; answers
    identical to serving them in turn.
  - **Checks:** `redlite-engine pair` (max logit difference 1.2e-5, no argmax mismatch); `server_check.py --parallel`;
    both in `regress_m4.sh` (`engine.pair`, `server.parallel_greedy`).
  - `docs/REDLITE_DEV56_PARALLEL_SERVER.md`.

- dev57: **Homebrew.** The repository is its own tap: `brew tap alfofire2/redlite https://github.com/alfofire2/dwarfstar-red-lite`,
  then `brew install redlite`.
  - The formula (`Formula/redlite.rb`, written by `scripts/dev/brew_formula.py`) installs the three binaries and
    the `redlite` CLI from the release tarball, plus `hf` for downloads.
  - The tarball now carries `python/redlite` (stdlib only).
  - Outside a source checkout, the CLI finds the binaries on PATH and keeps models in `~/.redlite/models`
    (`REDLITE_MODELS` overrides).
  - Checked: install steps simulated in a scratch prefix on the M4 Max (no models → a message pointing to
    `redlite download`; with models → the right binary and file). A real `brew install` is not tested yet; it needs
    the repository and its releases to be public.

- dev55b: the GPU limit at every boot, with a LaunchDaemon (recipe in `docs/REDLITE_DEV51_24GB_DECODE.md`). Verified on the
  M4 Pro 24 GiB: it sets 21,741 MiB, and Metal reports 21.23 GiB. Persistence across a restart is not verified yet.
  `redlite doctor` reports a limit set at boot and points to the recipe.

## 0.5.4 — 2026-10-04

**Long contexts on a 24 GiB Mac with every expert resident.**
- `redlite chat` / `serve` size the prefill chunk and MTP to the raised GPU limit, so a 32K context no longer runs out
  of GPU memory.
- MTP is skipped for answers that start past 8,192 positions on Macs below 40 GiB, where it stops paying.
- Steering in the server.
- Validation: local CI PASS; `regress_m4.sh` IQ2_XXS 52/0/0 (M4 Max); end-to-end planner runs on the M4 Pro 24 GiB.


### dev55 — long contexts on a 24 GiB Mac with every expert resident (M4 Pro 24 GiB, M4 Max 48 GiB)

- **A measured GPU-need model** (context, prefill chunk, MTP). Under a raised GPU limit, `redlite chat` / `serve`
  pick the chunk and MTP that fit. M4 Pro at 21,741 MiB: 4K → 2048 + MTP, 16K → 512 + MTP, 32K → 2048 without MTP.
  A 32K context with a 16.8K-token prompt now runs (it ran out of GPU memory with MTP).
- **MTP and long contexts.** On the M4 Pro MTP stops paying at about 11K positions (+24 % at 20 tokens, 0 % at 11.2K,
  −12 % at 16.8K); the M4 Max still gains at 16.8K. `--mtp-max-context N` (generate, server); `redlite chat` /
  `serve` pass 8192 below 40 GiB.
- **Steering in `redlite-server`** and `redlite serve --native` (`--steer*`).
  See `docs/REDLITE_DEV55_LONG_CONTEXT_24GB.md`.

## 0.5.3 — 2026-10-04

**A better 24 GiB file.** The Red Lite E3 expert mix: the same 19.30 GB and tensor types as Bartowski's IQ2_XXS, with
perplexity 16.370 → 16.216 (paired t = −3.9) and more answers identical to Qwen's API (4 vs 2 of 235).
- Published on Hugging Face (`alfodaniello/Qwen3-Next-80B-A3B-Instruct-RedLite-GGUF`); `redlite download 24gb` fetches
  it, and `redlite chat` prefers it. Bartowski's file stays available as `bartowski-24gb`.
- Validation:
  - E3 on the M4 Max: `regress_m4.sh` 52/0/0 and `quick_parity.sh` PASS;
  - on the M4 Pro 24 GiB: download (SHA-256 checked), automatic choice by `redlite chat`, a correct answer;
  - local CI PASS.


### dev54 — a better expert mix at the same size (M4 Max 48 GiB)

- From Bartowski's Q8_0 and imatrix, with every non-expert tensor typed as in his IQ2_XXS, the 11 IQ2_XS expert
  layers were moved to 37–47 (the highest expert input energy in the imatrix) instead of 0–5 and 43–47.
- **Same size (19.30 GB):** perplexity 16.370 → 16.216 (paired t = −3.91, better on 72/111 chunks); against Qwen's API
  4 vs 2 identical answers, 13.6 vs 12.6 % mean words matching.
- Passes `regress_m4.sh` 52/0/0 and `quick_parity.sh`.
- `scripts/dev/quant_mix.py` reproduces it. Not distributed yet. See `docs/REDLITE_DEV54_QUANT_MIX.md`.

## 0.5.2 — 2026-10-03

Steering, prefilled conversations, and a faster bounded cache by default.

- **Activation steering** (dev52): `redlite chat --steer FILE --steer-layers A-B --steer-strength S`, `/steer S` in the
  chat, `--steer-tokens N` to steer only the start of an answer, and `scripts/dev/steer_extract.py` to build vectors
  from two prompt sets. Exact with MTP. No pre-made vectors are shipped.
- **`--history FILE`** (dev52b): a prefilled conversation of `user:` / `assistant:` turns, read before the first
  message.
- **Cache-aware routing by default with a bounded cache** (dev51c): +5 % decode on the M4 Pro 24 GiB; quality vs
  Qwen's API unchanged. `--exact-routing` turns it off.
- **Measured, not shipped:**
  - low-power mode costs 22 % of decode at full residency on the M4 Pro;
  - a float16 KV cache halves the context memory but broke CPU/Metal router parity, so it was reverted (dev53,
    `docs/WHAT_DID_NOT_WORK.md`).
- **Validation (M4 Max 48 GiB):** local CI PASS; `regress_m4.sh` IQ2_XXS 52/52 (new: `engine.parity.steered`), IQ3_XXS
  39/0/13; `quick_parity.sh` PASS on both GGUFs; 0 warnings.


### dev51c — cache-aware routing by default with a bounded cache (M4 Pro 24 GiB)

- **Measured against Qwen's API** (235 prompts, 4 GiB cache): exact routing 2 identical / 7.8 % median words
  matching; λ = 0.5 1 / 8.1 %. No measurable difference; perplexity was already unchanged (dev46).
- **Default:** `redlite chat` / `serve --native` set `RL_ROUTE_CACHE_BIAS=0.5` with a bounded cache, for +5 % decode on
  the M4 Pro. `--exact-routing` turns it off. Binaries stay exact by default.

### dev52 — activation steering (M4 Max 48 GiB)

- **Mechanism:** `strength × vector` is added to the residual stream at the input of chosen layers, on every decode
  path: bounded cache, GPU-routed, the 2-row MTP verify, and the CPU oracle.
  - The batched prefill is not steered; the last prompt token takes a steered step instead.
  - `--steer-tokens N` steers only the start of each answer.
- **Use:**
  - `redlite chat --steer FILE --steer-layers A-B --steer-strength S`, and `/steer S` during the chat;
  - `redlite-generate` takes the same options;
  - `scripts/dev/steer_extract.py` builds a vector from two prompt sets (difference of means).
- **Validation:**
  - CPU vs Metal parity with steering on: YES on the bounded and GPU-routed paths (new regress check
    `engine.parity.steered`);
  - steered answers identical with and without MTP;
  - unchanged output with steering off.
- No pre-made vectors are shipped. See `docs/REDLITE_DEV52_STEERING.md`.
- dev52b: `--history FILE`, a prefilled conversation (`user:` / `assistant:` turns) read before the first message,
  in `redlite chat` and `redlite-generate`.

## 0.5.1 — 2026-10-03

24 GiB Macs can now hold every expert. With the GPU limit raised, the M4 Pro 24 GiB decodes at 46.0 tok/s, and
52.7 with MTP (0.5.0: 32.5). `redlite doctor` prints the command, and `redlite chat` / `serve --native` switch on
their own. The native binaries print the right version. Validation: local CI PASS; `regress_m4.sh --quick` 49/49
(M4 Max); end-to-end `redlite doctor` / `chat --dry-run` on the M4 Pro with the default and with a raised limit.

### dev51 — every expert resident on a 24 GiB Mac (M4 Pro 24 GiB)

- **Cache size sweep, 4–14 GiB:** misses fall from 29.5 to 12.6 per token, but decode stays at 31–32 tok/s. The
  bounded path is limited by its per-layer GPU round trip; the 4 GiB default stays.
- **With `sudo sysctl iogpu.wired_limit_mb` raised** (until reboot), every IQ2_XXS expert is resident:
  - decode 32.5 → **46.0 tok/s** (six-prompt median), every token GPU-routed;
  - with MTP **52.7 tok/s** (up to 55.7), identical output;
  - footprint 18–20 GiB; ~1.3 GB of other processes go to swap and stay steady.
- `redlite chat` / `serve --native` use full residency (and MTP) on any Mac whose GPU limit fits experts + dense +
  1 GiB (+ the MTP head). `redlite doctor` prints the needed limit and the command.
- Native binaries print the version from `VERSION` (0.5.0 still printed 0.4.0).
- `regress_m4.sh`: llama.cpp oracle out of GPU memory → SKIP with the reason; `REDLITE_REF_NGL` for the oracle.
  See `docs/REDLITE_DEV51_24GB_DECODE.md`.

## 0.5.0 — 2026-10-03

Faster answers with identical output, sessions that survive restarts, a second model family, and the first native
numbers from a 24 GiB Mac since dev18. Work of dev42–dev51 below.

- **MTP speculative decoding** (dev45, dev45b).
  - `redlite chat` and `redlite serve --native` use it automatically when the 2.26 GiB head file
    (`redlite download mtp`) is in `models/` and every expert is resident.
  - The output is exactly the same as plain decoding, with any sampler.
  - M4 Max, IQ2_XXS, six prompts: +8 % to +30 % (80 → 87–104 tok/s); interactive chat on code 88.7 → 108.6 tok/s.
  - IQ3_XXS code prompt: 79.8 → 100.6 tok/s.
- **Session state on disk** (dev43): `--state-dir` saves a prompt prefix's state; a restart restores it
  bit-identically. M4 Pro: 4096 of 4212 tokens restored, first token in 1.4 s.
- **Qwen3-Coder-Next** (dev42): Bartowski IQ2_XXS / IQ3_XXS; `redlite download coder`.
- **24 GiB Mac** (M4 Pro, 4 GiB cache):
  - decode 33 tok/s (dev18: 27.8);
  - prompt ingestion 360 tok/s at 8192 tokens (dev18: 16 tok/s token by token);
  - native outputs bit-identical to the M4 Max's;
  - `regress_m4.sh` 45 passed / 0 failed / 4 skipped: the llama.cpp oracle does not fit that GPU, and MTP needs
    40 GiB (dev47, dev51).
  - A larger expert cache does not speed decode up there (dev51).
- **Answers compared with Qwen's own API** (dev48): IQ3_XXS is about twice as close as IQ2_XXS (10 vs 2 identical
  answers of 235).
- **M4 Max 48 GiB, every expert resident** (`bench_m4.sh`, median of 3):
  - decode IQ2_XXS 81.15 → **86.24** tok/s, IQ3_XXS 76.88 → **79.91**;
  - prompt ingestion at 8192 tokens 917.5–926.6 / 902.3–911.9 tok/s (0.4.1: 921.5 / 917.5).
  - Short-prompt and 4 GiB-cache numbers varied up to 2× between runs this session and are not compared. An
    alternated A/B against the 0.4.1 build showed no regression. Record: `benchmarks/m4max-48gb-0.5.0.json`.
- **For users:** `docs/FINDINGS.md` with charts; `docs/ROADMAP.md`.
- **Project:**
  - hosted GitHub CI removed; `scripts/dev/local_ci.sh` runs the same checks;
  - `REDLITE_SDK` for Command Line Tools whose SDK is newer than their linker.
- **Validation (M4 Max 48 GiB):** local CI PASS, `regress_m4.sh` IQ2_XXS 51/51, IQ3_XXS 38/0/13, `quick_parity.sh`
  PASS on both GGUFs, 0 warnings.

## Milestones of 0.5.0

### Project

- `docs/ROADMAP.md`: the agreed next steps.
- GitHub CI removed (hosted runners are paid); `scripts/dev/local_ci.sh` runs the same model-free checks locally.

### dev50 — pipelined prefill expert decode (M4 Pro 24 GiB, M4 Max 48 GiB)

- The prefill expert kernels decode step k+1's weights into registers while step k multiplies. Bit-identical.
  Experts −2.7 % / −4.4 %, prefill 922 → 936 tok/s (M4 Max) and 353 → 360 tok/s (M4 Pro).
- Measured: the decode **arithmetic** costs ~1.1 s of the experts' 3.86 s; reading the weights costs ~0.36 s.
- Four 32-pair-tile kernels, which halve the decodes per pair, were all slower (4.2–9.6 s vs 3.9 s) and were
  reverted. See `docs/REDLITE_DEV49_PREFILL_24GB.md`.

### dev49 — prompt ingestion on the 24 GiB Mac (M4 Pro 24 GiB, M4 Max 48 GiB)

- The M4 Pro's 348 tok/s on 8192 tokens is GPU compute: dense 10.9 s + experts 10.3 s. The 12.4 s of expert loading
  overlaps them on the prefetch thread. With 16 GPU cores against 40 it runs at the M4 Max's efficiency, so
  500 tok/s would need kernels about 1.45× faster on every Mac.
- About 44 % of the prefill expert time is decoding 2-bit weights (measured by removing the decode).
- Kept: vector codebook loads and branch-free signs in `rm_group8`. Bit-identical; experts −3.4 %, prefill +1.4 %
  on both Macs (M4 Pro 348 → 353, M4 Max 912 → 925 tok/s). See `docs/REDLITE_DEV49_PREFILL_24GB.md`.

### dev48 — answers compared with Qwen's own API (M4 Max 48 GiB)

- `scripts/dev/api_compare.py` compares greedy answers word for word with Alibaba Cloud's
  `qwen3-next-80b-a3b-instruct` (temperature 0, top_k 1). It covers 235 prompts in 8 categories
  (`tests/fixtures/api_prompts.txt`); the answers are stored once in `tests/fixtures/qwen_api_reference.json`.
- Identical answers: IQ2_XXS 2/235, IQ3_XXS 10/235. Median share of words matching from the start: 7.8 % vs
  15.6 %. IQ3_XXS is about twice as close.
- The API's `temperature: 0` alone is not deterministic, and its logprobs are misaligned. See
  `docs/REDLITE_DEV48_API_REFERENCE.md`.

### docs — findings page and charts

- `docs/FINDINGS.md`: what we learned, for users, with six SVG charts (decode and prefill by release vs llama.cpp,
  MTP per prompt, M4 Pro 24 GiB decode and cache options, a decode token's time by stage).
- Charts drawn by `scripts/dev/make_charts.py` (stdlib only) from `benchmarks/charts.json`; `tests/test_charts.py`
  fails on a stale chart or a missing source record. New record `benchmarks/m4max-48gb-dev45-mtp.json`.
- README: charts, MTP and `--state-dir` in the quick start, M4 Pro 24 GiB dev47 results, full-residency sizes
  since dev37 (17,316 / 28,800 MiB).

### dev47 — M4 Pro 24 GiB field session, long context, build fix (both machines)

- **M4 Pro 24 GiB** (first native measurement since dev18), IQ2_XXS, 4 GiB cache:
  - decode 33.0 tok/s (dev18: 27.8);
  - prefill 1100 / 8192 tokens 280.8 / 349.8 tok/s (dev18: 16.3 token by token);
  - native outputs bit-identical to the M4 Max's (the llama.cpp oracle itself runs out of GPU memory there).
  - A/B: dev37 slot classes +1.6 % (−25 % misses); cache bias 0.5 +5 %; prefetch +12 %; `F_NOCACHE` none.
- `REDLITE_SDK` selects the build SDK (the M4 Pro's Command Line Tools ship an SDK their linker cannot read);
  `scripts/dev/small_mac_session.sh` runs the whole 24 GiB session.
- **M4 Max long context:** parity with llama.cpp at 16K positions (argmax 100/100, KL 7.9e-5; max logit 6.2 above
  the 8K-derived 5.0 bound); 33.5K-token prompt prefill 416.7 tok/s, decode 25.7 tok/s.
- **dev44** (chunk-parallel DeltaNet prefill) not built: the recurrence is at most 6.7 % of an 8K prefill.
  See `docs/REDLITE_DEV47_LONG_CONTEXT.md`.

### dev45 — speculative decoding with the MTP block (M4 Max 48 GiB, full residency)

- `redlite-generate --mtp FILE` (`redlite download mtp`): the Qwen3-Next MTP block drafts one token, a 2-row
  verify checks it in one pass (two-vector GEMV kernels, 2-row DeltaNet kernels with in-kernel snapshots,
  merged 2-row experts). Output is exactly that of plain decode (greedy identical).
- IQ2_XXS, six prompts: +8.5 % to +30.0 % decode (80 → 87-104 tok/s), acceptance 0.58-0.84; IQ3_XXS code
  prompt 75.2 → 92.3 tok/s. See `docs/REDLITE_DEV45_MTP.md`.

### dev46 — expert-cache options for 24 GiB Macs (M4 Max 48 GiB)

- Opt-in: `RL_ROUTE_CACHE_BIAS=λ` (cache-aware routing: at λ = 0.5, 4 GiB cache misses 29.5 → 22.9 per token
  with engine perplexity 17.586 → 17.583), `RL_POOL_NOCACHE=1` (`F_NOCACHE` expert reads).
- `redlite-engine perplexity` (perplexity of the engine with its runtime options) and
  `scripts/dev/small_mac_ab.sh` for the 24 GiB A/B. No speed claim yet. See `docs/REDLITE_DEV46_SMALL_MAC_OPTIONS.md`.

### dev42 — Qwen3-Coder-Next (M4 Max 48 GiB)

- `Qwen/Qwen3-Coder-Next` runs unchanged (same architecture, rope base 5e6 read from the GGUF): Bartowski
  IQ2_XXS 50/50 and IQ3_XXS 37/0/13 in `regress_m4.sh` against the pinned llama.cpp, dequantization
  bit-identical. `redlite download coder` / `coder-48gb` (and the missing `48gb` = IQ3_XXS Instruct).
  See `docs/REDLITE_DEV42_CODER_NEXT.md`.

### dev43 — session state checkpoints on disk (M4 Max 48 GiB)

- `--state-dir DIR` for `redlite-generate` and `redlite-server` stores the session state (DeltaNet states,
  attention K/V, last logits) at multiples of the prefill chunk and restores the longest matching prefix:
  a 4209-token prompt 4602 → 387 ms prefill; server TTFT after a restart 4928 → 556 ms; greedy identical.
- Fixes a dev37 regression: with a 2 GiB cache, long prompts failed in the prefill prefetch (size classes
  are now used only when every class holds two layers' experts). See `docs/REDLITE_DEV43_STATE_CACHE.md`.

## 0.4.1 — 2026-10-01

Faster decode and a better use of a bounded expert cache, on the same two GGUFs. Work of dev33–dev39
below, all on the M4 Max 48 GiB (nothing measured on the M4 Pro 24 GiB or an M4 Air).

| GGUF, cache | Decode 0.4.0 → 0.4.1 | Prefill 1100 0.4.0 → 0.4.1 | Prefill 8192 0.4.0 → 0.4.1 |
|---|---|---|---|
| IQ2_XXS, full | 71.15 → **81.15** | 891.9 → 900.4 | 926.9 → 921.5 |
| IQ2_XXS, 4 GiB | 47.77 → **52.89** | 545.8 → **808.9** | 645.6 → **898.9** |
| IQ3_XXS, full | 63.39 → **76.88** | 786.0 → **876.7** | 860.3 → **917.5** |
| IQ3_XXS, 4 GiB | 43.8 → **49.59** | 428.4 → **763.0** | 588.3 → **889.2** |

`bench_m4.sh --reps 3 --cool 90` (median of three cooled runs; the new `--only prefill4` measures the
4 GiB cache with the default 2048-token chunk, 0.4.0's 4 GiB rows used 512). Record:
`benchmarks/m4max-48gb-0.4.1.json`.

- **Decode:** sub-block IQ dots (dev33), grouped split-K attention at long context (dev35), expert
  down-projection lanes and concurrent encoders (dev38), fused expert tail (dev39). IQ3_XXS decode is
  now above the pinned llama.cpp (76.88 vs 68.54).
- **Memory:** expert slots of each layer's own size (dev37): full residency 21,312 → 17,316 MiB
  (IQ2_XXS) and 29,376 → 28,800 MiB (IQ3_XXS); a 4 GiB cache holds 23 % more experts (−24 % misses
  per token).
- **Bounded-cache prefill:** 2048-token chunks at every cache size (dev34).
- **IQ3_M** (dev36): supported (Q4_K experts) and validated against llama.cpp with bounded caches; not
  chosen automatically on 48 GiB. The planner's full-residency limit is 70 % of RAM.
- **Records:** `docs/WHAT_DID_NOT_WORK.md` lists every reverted attempt, trap and unreached target.
- **Validation:** `scripts/regress_m4.sh` IQ2_XXS 49/49, IQ3_XXS 36 passed / 0 failed / 13 skipped
  (dev39 gates; 0.4.1 changes no native source after them), `make sanitize` 0 warnings.


### dev39 — fused expert tail (M4 Max 48 GiB)

- GPU-routed layers end with one `rl_moe_tail` dispatch (weighted expert sum + residual + layer-output
  copy) instead of three (`RL_ENGINE_FUSE_TAIL=0` restores them): IQ2_XXS full residency median
  84.2 → 85.5 tok/s (+1.6 %, three clean pairs). A single-threadgroup variant that also fused the next
  RMSNorm was 6 % slower and reverted. See `docs/REDLITE_DEV39_EXPERT_TAIL.md`.

### dev38 — decode: expert lanes and concurrent encoders (M4 Max 48 GiB)

- Expert down-projection rows use 8 lanes instead of 32 (at most 4 lanes per 256-value block), and
  decode encoders are concurrent with barriers only between dependent dispatches
  (`RL_ENGINE_CONCURRENT=0` restores serial encoders).
- Cooled A/B, full residency: IQ3_XXS 70.4 → 79.1 tok/s (llama.cpp 68.5), IQ2_XXS 75.3 → 82.6 tok/s;
  4 GiB cache IQ2_XXS 52.5 → 59.8 tok/s. Parity unchanged on both models.
- `quick_parity.sh` now compares non-reference models with their own llama.cpp dumps.
  See `docs/REDLITE_DEV38_DECODE_DISPATCH.md`.

### dev37 — expert slots of each layer's own size (M4 Max 48 GiB)

- The expert pool and LRU get slot size classes: one per distinct layer triplet size, the same
  slot count per layer (`RL_POOL_CLASSES=0` restores uniform slots). Uniform slots of the largest
  size wasted a quarter of an IQ2_XXS cache on padding.
- 4 GiB cache, six prompts: expert misses per token 39.2 → 29.8 with prefetch (−24 %), 60.0 → 45.4
  without; decode +3 % on this Mac (cooled A/B), output identical. Not measured on 24 GiB.
- Full residency 21312 → 17316 MiB for IQ2_XXS (footprint 22445 → 18447 MiB, same 72 tok/s),
  29376 → 28800 MiB for IQ3_XXS; the planner uses the same formula.
- Chosen from data: `RL_ROUTE_TRACE` routing traces replayed by `scripts/dev/cache_policy_sim.py`;
  smarter replacement policies gained ≤ 5 % in simulation and were not implemented.
  See `docs/REDLITE_DEV37_EXPERT_SLOTS.md`.

### dev36 — the IQ3_M GGUF (M4 Max 48 GiB)

- Q4_K routed experts (IQ3_M's down projections): decoder bit-identical to the dense Q4_K
  dequantizer; IQ3_M dequantizes bit-identically to ggml and passes CPU vs Metal parity.
- Not worth it on 48 GiB: full residency runs out of GPU memory (46.8 → 6.0 tok/s, then
  `kIOGPUCommandBufferCallbackErrorOutOfMemory`), a 28 GiB cache gives 28.7 tok/s, and perplexity
  14.05 ± 0.26 vs 14.29 for IQ3_XXS is inside the error bar. Matches llama.cpp with bounded caches
  (logits, 24 greedy tokens, 1200-token long context); not in the automatic model choice. The planner's full-residency limit is now 70 % of RAM (was 75 %).
- `docs/WHAT_DID_NOT_WORK.md` collects every reverted attempt, trap and unreached target.
  See `docs/REDLITE_DEV36_IQ3M.md`.

### dev35 — long-context decode: grouped split-K attention (M4 Max 48 GiB)

- One threadgroup per (128-position block, KV head) for the 8 query heads that share it: K/V read
  once instead of 8 times. Attention at ~8400 positions 253 → 113 ms per 64 tokens; decode at
  ~8192 positions 57.8 → 66.0 tok/s (IQ2_XXS, full residency, A/B). Parity unchanged.
  See `docs/REDLITE_DEV35_LONG_DECODE.md`.

### dev34 — bounded-cache prefill: 2048-token chunks (M4 Max 48 GiB)

- With a bounded cache each chunk reloads nearly every expert: 8192 tokens at 4 GiB loaded
  161 GB of experts in chunks of 512, 49 GB in chunks of 2048. The default chunk is now 2048
  for every cache (+571 MiB footprint at 4 GiB).
- IQ2_XXS, 4 GiB cache, cooled A/B: prefill 1100 tokens 540 → 795 tok/s, 8192 tokens
  640 → 886 tok/s. Not measured on a 24 GiB Mac. See `docs/REDLITE_DEV34_BOUNDED_PREFILL.md`.

### dev33 — faster IQ kernels (M4 Max 48 GiB)

- Sub-block IQ3_XXS / IQ3_S / IQ2_S / IQ4_XS dots for decode, a faster 8-value IQ3 decoder for
  prefill, vectorized IQ2_XS / IQ1_M decode expert dots; `redlite-engine kernel-bench`.
- Same-session A/B vs the 0.4.0 binary: IQ3_XXS decode 64.7 → 70.1 tok/s (llama.cpp 68.5),
  IQ3_XXS prefill 1100 tokens 787 → 837 tok/s (llama.cpp 861), IQ2_XXS decode 65.9 → 68.3.
- Two attempts reverted (codebooks in threadgroup memory; uchar4 loads in the IQ2_XXS GEMV).
  See `docs/REDLITE_DEV33_IQ_KERNELS.md`.

## 0.4.0 — 2026-09-30

The native runtime, faster and with a second, higher-quality GGUF. Work of dev28–dev32
below, all on the M4 Max 48 GiB (nothing re-measured on the M4 Pro 24 GiB or an M4 Air).

**What 0.4.0 adds**

- **Prefill** (dev30): tiled attention, experts on simdgroup matrices, a faster DeltaNet
  recurrence and dense GEMM, one residency set, 2048-token chunks with full residency.
  1100 tokens: 307.3 → 891.9 tok/s; 8192 tokens: 212.6 → 926.9 tok/s (IQ2_XXS, all experts
  resident; the pinned llama.cpp on the same ids: 858.3 / 893.7). Decode unchanged.
- **IQ3_XXS GGUF** (dev31): IQ3_XXS, IQ3_S, IQ2_S and IQ4_XS decoded bit-identically to
  ggml; the 31.7 GB file runs with every expert resident (29,376 MiB, sized from its
  payload). Perplexity on the same local text 14.29 vs 16.47 for IQ2_XXS; greedy identical
  to llama.cpp, KL 1.4e-12. `redlite chat` picks it when RAM ≥ 40 GiB.
- **Server** (dev29): conversation-state reuse (second-turn first token 3.8 s → 0.17 s),
  stop sequences, FIFO queue.
- **Distribution** (dev28): model-free Linux CI on every push/PR, `package_release.sh`
  arm64 tarball with SHA256.

**Milestone targets of the 0.4.0 cycle** (M4 Max 48 GiB):

| Milestone | Target | Result |
|---|---|---|
| dev28 | Linux CI on push/PR, green on GitHub; release tarball | CI and tarball done; **green on GitHub not reached** (GitHub does not start hosted jobs on this account: billing) |
| dev29 | state reuse (greedy identical), TTFT before/after, stop, FIFO, fake + real tests | reached: identical answer, 3833 → 173 ms |
| dev30 | prefill 1100 ≥ llama.cpp same prompt; 8192 ≥ 280 tok/s; decode 22 GiB not below 0.3.0 | reached with full residency: 891.9 (llama.cpp 858.34), 926.9, decode 71.09 vs 70.47 (A/B); at 4 GiB 1100 tokens 545.8, below llama.cpp |
| dev31 | better GGUF with full residency, new quant types, greedy = llama.cpp, KL ≤ 1e-5, perplexity both files, chat picks it | reached: IQ3_XXS, KL 1.4e-12, 24/24 greedy, PPL 14.29 vs 16.47 |
| dev32 | 0.4.0 release, README per model/cache, tarball, PR | done (PR open, not merged) |


### dev31 — IQ3_XXS GGUF: new quant types, full residency on 48 GiB (M4 Max 48 GiB)

- Bartowski `…-IQ3_XXS.gguf` (31,726,709,216 bytes, SHA-256 = HF LFS id) runs natively
  with every expert resident (29,376 MiB, computed from its expert payload).
- New quant types, CPU reference bit-identical to ggml's `to_float` and Metal kernels:
  IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS; routed experts may have a down type different from
  gate/up (type word in the Metal kernels, ABI unchanged).
- Parity on the IQ3_XXS file: CPU oracle vs Metal YES, GPU-routed YES, logits vs llama.cpp
  KL 1.4e-12, 24 greedy tokens identical, 1100-position context PASS.
- Perplexity (pinned llama.cpp, frozen local corpus): IQ2_XXS 16.47, IQ3_XXS 14.29.
- `--cache-mib full`; `redlite chat` picks IQ3_XXS when RAM ≥ 40 GiB and it fits, else
  IQ2_XXS; the planner sizes the cache from the payload (no more 22,528 constant).
- `regress_m4.sh` runs on both files (dequant parity vs ggml added; legacy dense stage
  tools SKIP on the IQ3_XXS layout). See `docs/REDLITE_DEV31_IQ3.md`.

### dev30 — batched prefill: tiled attention, matrix experts, faster dense pass (M4 Max 48 GiB)

- Tiled causal attention (`attn_fa_b`, flash-attention order on f32 simdgroup matrices),
  batched experts on simdgroup matrices with split accumulators, DeltaNet recurrence with one
  simdgroup per state row, threadgroup-staged dense GEMM, one Metal residency set for every
  engine buffer, 2048-token chunks by default when every expert is preloaded (512 otherwise),
  no expert prefetch under full residency.
- Prefill at 22 GiB (full residency, default chunk): **891.9 tok/s** on 1100 tokens
  (pinned llama.cpp on the same ids: 858.34) and **926.9 tok/s** on 8192 (0.3.0: 307.3 /
  212.6 at 4 GiB). At 4 GiB with 512-token chunks: 545.8 / 645.6. Decode unchanged
  (A/B at 22 GiB: 71.09 vs 70.47 for the 0.3.0 binary).
- Tried and reverted: router selection on the GPU (no measurable gain), skipping empty
  pair blocks in the expert kernels (slower).
- `regress_m4.sh`: `logits.long_context_full_residency`; `long_positions.sh` bound 5.0 at
  ≥ 8192 positions (native self-consistency floor 4.45 measured on 0.3.0);
  `bench_m4.sh --only prefill22`; `RL_PREFILL_PROFILE=1`. See `docs/REDLITE_DEV30_PREFILL.md`.

### dev29 — server: state reuse across turns, stop sequences, FIFO queue (M4 Max 48 GiB)

- `redlite-server` keeps the engine state between requests when the new prompt's ids extend
  exactly the ids the state holds (previous prompt + generated tokens that were fed back);
  otherwise it resets and ingests everything (the DeltaNet state cannot be truncated).
  `usage.prompt_tokens_details.cached_tokens` reports the reuse; `--no-reuse` disables it.
  Second turn of a 1185-id conversation: TTFT 3833 → 173 ms (4 GiB cache) and
  3779 → 167 ms (22 GiB), answer identical to 0.3.0 and to `--no-reuse`.
- `stop` (string or up to 4 strings) is supported: output ends before the earliest match,
  `finish_reason: "stop"`; partial matches are held back like incomplete UTF-8.
- Requests are queued FIFO and run by one worker thread; `/health` and `/v1/models` answer
  while a generation runs; `--queue N` (default 16) waiting requests, then `503`.
- Tests: 4 new protocol tests (fake backend, also under ASan/UBSan), selftest cases, and the
  real-model regress check `server.reuse_greedy` (warm turn 2 == cold turn 2, greedy).
  `scripts/dev/server_ttft.py` measures the second-turn latency.
  See `docs/REDLITE_DEV29_SERVER.md`.

### dev28 — Linux CI, release tarball, same-prompt llama.cpp baseline (M4 Max 48 GiB)

- `.github/workflows/ci.yml` runs on every push and pull request: one Linux job with ruff,
  compileall, `make native` and `make sanitize` (warnings fail) and `make test`. macOS
  hosted jobs and `lint.yml` removed; the self-hosted M4 workflow stays manual.
  **Not green on GitHub**: GitHub refuses to start hosted jobs on this account (billing);
  the same commands pass in a Linux container locally.
- `scripts/package_release.sh`: `dist/redlite-<version>-macos-arm64.tar.gz` with
  `redlite-generate`, `redlite-server`, `redlite-engine` (`-mcpu=apple-m1`, macOS ≥ 14),
  `INSTALL.md`, `BUILDINFO`, and a `.sha256` file. `REDLITE_MCPU` / `REDLITE_BUILD_OUT`
  for the build scripts.
- `redlite-ref-llama bench` and `bench_m4.sh --only prefill8192|llama`: llama.cpp is now
  measured on the exact ids of the native benchmark. Baseline (0.3.0, medians of three
  cooled runs): native decode 71.50 / 47.93 tok/s (22 / 4 GiB), prefill 307.30 (1100) and
  212.60 (8192) tok/s; llama.cpp prefill 858.34 / 893.71 tok/s, decode 72.46 tok/s.
  See `docs/REDLITE_DEV28_CI_RELEASE.md`.

## 0.3.0 — 2026-09-30

First release of the **native runtime**: Red Lite's own C11 / Objective-C / Metal
implementation of the Qwen3-Next-80B-A3B graph. At inference time it uses neither
llama.cpp nor Python. It is the work of the 0.3.0.dev3–dev26 entries below. The 0.2
launcher (pinned llama.cpp / CPU mmap runtime) is unchanged and remains the
field-validated path on the M4 Pro 24 GiB.

**What 0.3.0 contains**

- **Engine** (dev18). The dense weights are mapped in place, and the routed experts go
  through a bounded Metal-visible LRU. There are two independent backends: a CPU oracle
  and Metal.
- **Tokenizer, sampler and chat template** (dev18–dev26). The sampler follows llama.cpp's
  chain with the same arithmetic.
- **Batched prefill** (dev20, dev24) and **GPU-routed decode** with full residency
  (dev21, dev23).
- **Decode kernels:**
  - dev22: sub-block GEMV, one encoder per token;
  - dev23: per-layer early-out and pre-gated expert prefetch;
  - dev26: split-K decode attention.
- **Surfaces:** `redlite chat`, `redlite serve --native` / `redlite-server` (OpenAI
  `/v1/chat/completions` with SSE), `redlite-generate`.
- **Validation tooling.** `scripts/regress_m4.sh` has 46 checks: the llama.cpp oracle,
  the CPU oracle, the GGUF fuzz, ASan/UBSan on the model-free tests and on a real chat
  turn, and the model-free kernel self-test.

**Measured, M4 Max 48 GiB** (the README table has the ranges and sources):

| | tok/s |
|---|---:|
| Decode, short context, 22 GiB cache (all experts resident) | 69.8–72.7 |
| Decode, short context, 4 GiB cache | 46.5–50.1 |
| Decode at ~8192 positions, 22 GiB / 4 GiB cache | 56.3–57.4 / 38.8–39.2 |
| Prefill of 1100 tokens, 4 GiB cache | 314.3 |

Greedy output is token-identical to the pinned llama.cpp on the regression prompts.
**Not measured on the M4 Pro 24 GiB since dev18** (27.8 tok/s decode with a 4 GiB cache on
the dev18 build).

**Milestone targets of the 0.3.0 cycle** (M4 Max):

| Milestone | Target | Result |
|---|---|---|
| dev22 | decode ≥ 62 tok/s at 22 GiB | reached (66.2) |
| dev23 | decode ≥ 45 tok/s at 4 GiB | reached (50.1) |
| dev24 | prefill ≥ 300 tok/s on 1100 tokens at 4 GiB | reached (314.3) |
| dev26 | parity and benchmarks at 4096/8192, sanitized chat turn, model-free kernel tests | done |

**Legacy.** The Python streaming oracle (`redlite-stream`, `redlite-ffn` and `redlite-topk`
from Python, dev1–dev8) is frozen. It is kept as a numerical reference and its `--help`
says so. The native stage parity CLIs (dev9–dev17) are regression tools; `redlite-engine`
supersedes them.


### dev26 (completion) — long positions, sanitized chat turn, kernel self-test, split-K attention (M4 Max 48 GiB)

See `docs/REDLITE_DEV26_LONG_CONTEXT.md`. Not measured on the M4 Pro.

- **Parity at 4096 and 8192 positions** against the pinned llama.cpp
  (`scripts/dev/long_positions.sh`; the frozen fixture's ids repeated): argmax 100/100,
  KL ≤ 6.4e-3. The max-logit bound for these positions is 4.0. It was set after measuring
  native token-by-token against native batched prefill at 4096, which already differ by
  2.62.
- **Split-K decode attention** (`attn_gqa_split` + `attn_gqa_merge`, above 256
  positions). Decode at ~8192 positions: 20.1 → 57.4 tok/s at 22 GiB and 17.2 → 38.8 tok/s
  at 4 GiB. At ~4096: 31.5 → 65.5 and 24.8 → 43.6. Short context is unchanged.
  `RL_ENGINE_ATTN_SPLIT=0` restores the old kernel.
- **Sanitized chat turn** (`scripts/dev/sanitize_chat.sh`, regress check
  `generate.sanitize`): ASan+UBSan `redlite-generate` on the real model, with batched
  prefill, prefetch, decode and sampling. No report, and the greedy text is identical to
  the normal build.
- **Model-free kernel self-test** (`redlite-engine kernel-selftest`, regress check
  `selftest.engine_kernels`, also under `make sanitize`) covers:
  - the dev22 sub-block GEMVs and the dev18 block GEMVs against the CPU row dot;
  - the dev23 early-out guard;
  - `rl_copy_f32`;
  - `rl_route` against the CPU router;
  - both decode attention kernels against a double-precision GQA.
- **Fixed.**
  - `compare_dumps.py` reported parity on an empty native dump.
  - `redlite-engine --tokens` silently truncated lists longer than 4096 ids; it now takes
    up to 65 536 and rejects longer lists.

### dev24 — prefill: pre-gated expert prefetch and parallel routing (M4 Max 48 GiB)

Prefill of 1100 tokens with a 4 GiB cache, in the default 512-token chunks, rose from
261.7 to **314.3 tok/s** (target ≥ 300; cooled medians). Parity with llama.cpp on
the 1100-token prompt holds at chunks 96/256/512/1100. Not measured on the M4 Pro. See
`docs/REDLITE_DEV24_PREFILL_OVERLAP.md`.

- **Pre-gated prefetch in the batched prefill.** Layer *l+1*'s router is applied to
  layer *l*'s FFN input. A background thread loads the predicted union of experts
  while layer *l*'s experts and layer *l+1*'s dense pass run on the GPU. Layer *l*'s
  plan stays pinned until the join. `RL_ENGINE_PREFETCH=0` disables it
  (cooled medians: 271.6 off vs 314.3 on).
- **Parallel router selection.** The chunk's softmax top-10 runs on all CPU cores
  (`dispatch_apply`), bit-identical per token: ~180 → ~39 ms per 1100 tokens.
- **`redlite-engine logits`** prints a `prefill split:` line.
- **Dev tooling.** `quick_parity.sh` deletes its outputs before running (it compared a
  stale dump after a crash). `bench_m4.sh --cool S` pauses before each run, because
  back-to-back prefill runs throttle the GPU on this machine (311 → 133 tok/s over five
  runs). Earlier prefill figures were taken without a pause.
- **Race fixed before release.** The predicted logits are double-buffered by layer
  parity, because the prefetch thread reads them while the next dense pass runs.

### dev23 — per-layer early-out and pre-gated prefetch (M4 Max 48 GiB)

Decode with a 4 GiB cache rose from 44.7 to **50.1 tok/s** (target ≥ 45). Decode with full
residency rose from 66.2 to **72.7 tok/s**. Implemented and validated in parity on the
M4 Max with a limited cache; not measured on the M4 Pro. See
`docs/REDLITE_DEV23_EARLY_OUT_PREFETCH.md`.

- **GPU-routed tokens no longer restart.** A miss at layer *f* raises an early-out flag
  (buffer index 30 of every decode kernel). The CPU loads only layer *f*'s experts and
  resumes at *f+1*. The ~72 MiB of per-token state backups and the whole-token redo of
  dev21 are gone.
- **Policy.** The early-out path is tried after a token that loaded nothing; more than 4
  early-outs send the next tokens to the synchronous path.
- **Pre-gated prefetch** in the synchronous path. Layer *l+1*'s router is applied to
  layer *l*'s FFN input, and the predicted experts are loaded while the GPU works.
  Critical-path load time falls from 1.9 to 0.6 ms per token. `RL_ENGINE_PREFETCH=0`
  disables it.
- **Expert pool release check** is now per slot (load generations), so loads into other
  slots are allowed while a plan is in flight.
- **Stats.** `--stats`/`--json` report per-layer early-outs (`early_outs` in the JSON).
- **Measured dead ends.**
  - Spin-waiting on the command-buffer status: 44.6 → 27.5 tok/s.
  - Early-out as the only 4 GiB path: 8.3 tok/s.
  - Periodic probing: 39.5 tok/s.

### dev22 — decode kernels (M4 Max 48 GiB)

Decode with full expert residency rose from 57.6 to **66.2 tok/s** (target ≥ 62;
llama.cpp fully resident: 68). Decode with a 4 GiB cache rose from 39.9 to 44.7 tok/s.
See `docs/REDLITE_DEV22_DECODE_KERNELS.md`.

- **One compute encoder per token** on the GPU-routed path and one per layer on the
  synchronous path. The layer bodies became shared emitters; the in-token blits became
  an `rl_copy_f32` dispatch; `redmetal_topk_pool_encode_device_into` appends the routed
  experts to the caller's encoder. Worth +1.9% on its own.
- **Sub-block decode GEMV.** For Q4_K, IQ2_XXS, Q6_K and F32 (`rl_rows2_*`), one lane
  handles one 32- or 16-value sub-block, with up to 32 lanes per row and `float4` loads.
  This is the main gain. `RL_ENGINE_ROWS2=0` restores the block kernels.
- **Validation.** Parity with the CPU oracle improved (worst layer abs 5.3e-05 →
  1.5e-05, 0 router mismatches). Greedy output is identical to llama.cpp.
  `regress_m4.sh` passes 44/44 after a clean build with 0 warnings.
- **New dev tools.** `scripts/dev/bench_m4.sh` (median decode/prefill benchmark) and
  `scripts/dev/quick_parity.sh` (the parity gate used for every kernel change).

### PR #2 content (dev25/dev26 model-free work, merged 3e2257e)

Product surface (part of the dev25 scope) and model-free robustness work (part
of the dev26 scope). See `docs/REDLITE_DEV25_PRODUCT.md` and
`docs/REDLITE_DEV26_ROBUSTNESS.md`. Implemented and tested model-free on Linux
x86_64 (cloud container, gcc 13.3 / clang 18.1). Validated with the real model on the
M4 Max 48 GiB (macOS 27, commit `7d96db1`): `scripts/regress_m4.sh` 44/44 after a clean
build, plus manual checks of `redlite chat` defaults, `redlite serve --native` streaming
and interactive Ctrl-C. Not run on the M4 Pro. Version unchanged.

- macOS 27 SDK: removed the no-op `didModifyRange:` calls on Shared Metal buffers, so
  `make native` and `make redmetal` are warning-free again. `make sanitize` now works
  on macOS.

- `redlite chat` picks the expert cache from RAM when `--cache-mib` is omitted:
  22528 MiB (full residency, preloaded) at ≥ 40 GiB, 4096 MiB below. `--batch`
  and `--json` are passed through.
- Ctrl-C now stops the current answer. `redlite-generate` closes the answer like
  a `--max-tokens` stop, so the conversation continues. Ctrl-C at the prompt
  quits cleanly, and non-interactive runs exit 130. Previously the Python
  launcher killed the runtime on the first Ctrl-C.
- `redlite-generate --json`: one statistics object per answer on stderr. The
  interactive chat is now English, like the rest of the runtime. The GGUF
  `tokenizer.chat_template` is checked for ChatML (not interpreted) with the
  built-in ChatML as fallback.
- Native OpenAI-compatible server:
  - `redlite-server` provides `/v1/chat/completions` with SSE streaming, plus
    `/v1/models` and `/health`, in portable C on `rl_engine`;
  - `redlite serve --native` launches it;
  - `redlite-server-fake` (echo backend) with `tests/test_native_server.py`
    tests the protocol without a model.
- `regress_m4.sh` gains `server.stream_greedy`, `generate.json` and
  `generate.sigint`.
- Sampler parity with the pinned llama.cpp:
  - the native sampler gains min-p and follows llama.cpp's chain order and float
    arithmetic (top-k → top-p → min-p → temperature → draw);
  - `rl_sampler_distribution()` exposes the exact distribution;
  - `--min-p` is exposed in `redlite-generate` and `redlite chat`, and `min_p` in
    `redlite-server`; the default stays 0.
- `scripts/dev/compare_sampler.py` compares `redlite-sampler-dist` against the
  real pinned libllama chain (`redlite-ref-sampler`). On Linux the probabilities
  are identical on every grid point; tie handling and the PRNG are documented
  differences. `regress_m4.sh` gains `sampler.vs_llama`.

- Fixed the portable `make native` build (DeltaNet state/tail CLIs used Metal
  telemetry outside `#ifdef __APPLE__`). The Linux build is now warning-clean
  under gcc and clang.
- Hardened both GGUF readers against corrupt files:
  - directory, kv and tokenizer-array counts are bounded by the file size;
  - expert-map tensor offsets beyond EOF are rejected (they could wrap
    `data_base + offset`);
  - out-of-range `token_type` values are rejected instead of converted with UB;
  - nested arrays are rejected.
- Added `redlite-gguf-fuzz` (truncations, boundary values and seeded mutations
  against both readers; run by `make native`) and `make sanitize` (ASan + UBSan
  build and run of every model-free test and the fuzz). `regress_m4.sh` gains
  `selftest.gguf_fuzz` and `selftest.sanitize`.

## 0.3.0.dev21 — 2026-09-11

GPU-routed decode with full expert residency on `v0.3-streaming`. See
`docs/REDLITE_DEV21_GPU_ROUTED_DECODE.md`.

- Added a per-layer expert residency table (GPU slot addresses, maintained by
  the runtime on every LRU commit/abort; the LRU now reports evicted keys), a
  Metal router kernel (`rl_route`, same selection rule as the CPU router) and
  a GPU-driven single-token expert encode, so a whole token runs in one
  command buffer with one CPU wait. DeltaNet states are backed up before the
  attempt and restored if any layer selected a non-resident expert, in which
  case the token is redone by the unchanged synchronous path. Attempted only
  after a token with no expert load (`RL_ENGINE_SPECULATIVE=0` disables).
- Full residency: when the cache can hold every routed expert (≥ 21 300 MiB
  for this GGUF) they are all loaded at open (3.7 s from the page cache;
  `RL_ENGINE_PRELOAD=0` disables) and every token is GPU-routed. The pool's
  slabs are attached to the engine queue with an `MTLResidencySet` (macOS
  15+); per-encoder `useResource` over 384 slabs had made Metal redo 22 GiB of
  residency per command buffer (11 tok/s).
- `redlite-engine parity --repeat N` replays the sequence after a reset so the
  warm-cache GPU-routed path is checked against the CPU oracle; `--stats`
  outputs report GPU-routed / fallback / synchronous token counts.
- Validation (M4 Max): 12/12 GPU-routed tokens with identical router ids,
  worst layer abs 5.3e-05, logits abs 1.7e-05 vs the CPU oracle; regression
  36/36 plus `engine.parity.gpu_routed` on ≥ 40 GiB machines.
- Decode on the M4 Max with a 22 GiB cache: 54–57 tok/s (from ~40), GPU-bound
  at 16 ms of GPU time per token; llama.cpp fully resident: 68 tok/s.

## 0.3.0.dev20 — 2026-09-08

Batched prompt ingestion on `v0.3-streaming`. See
`docs/REDLITE_DEV20_BATCHED_PREFILL.md`.

- Added `rl_engine_prefill()`: the Metal backend ingests a prompt in chunks
  (default 512 tokens, `--batch N`) with one dense command buffer per layer
  (batched norms/residuals, DeltaNet conv and delta-rule recurrences iterated
  inside single dispatches, full attention appending the chunk's keys/values
  then causal GQA per token and head, router, shared expert), f32
  dequantization plus a simdgroup-matrix GEMM for the dense matmuls, and one
  bounded-pool plan per chunk-layer holding the union of the selected experts
  (`REDMETAL_TOPK_MAX` 64 → 512; batched gate/up, down and per-token weighted
  sum kernels over (expert, token) pairs). `redlite-generate` and the chat use
  it for the prompt; the CPU oracle prefill is the sequential step sequence.
- Added `redlite-engine prefill MODEL --tokens ... [--batch N] [--cpu]`
  (batched vs token-by-token Metal, and vs the CPU oracle), `redlite-engine
  logits --batch N`, and two regression checks (`prefill.parity.chunks8`,
  `prefill.parity.96`); the long-context oracle check now ingests the first
  1100 positions batched. Suite: 36 checks (35 with `--quick`).
- Validation (M4 Max 48 GiB): router ids identical in all 48 layers, worst
  layer abs 1.9e-05, logits abs 3.1e-05 vs the sequential engine; CPU oracle
  logits abs 1.1e-05; llama.cpp long-context parity at chunk sizes 32–1100;
  greedy output token-identical.
- Prompt throughput on the M4 Max with the 4 GiB cache: 22.6 tok/s token by
  token → 65.7 tok/s (512-token chunks) → 99.1 tok/s (one 1100-token chunk);
  189 tok/s with the experts resident (12 GiB cache). Bound by copying the
  per-layer expert union into the pool (~6.7 GB/s from the page cache).
  Reading experts in place from the mmap (`RL_PREFILL_MAPPED_EXPERTS=1`) is
  numerically identical but 4–10× slower because Metal re-establishes
  residency of each layer's whole expert window per command buffer; kept as
  an opt-in experiment.
- dev20c (2026-09-08): profiling the expert phase showed the bounded-cache
  copy path was never the bottleneck (78 ms of miss copies for a 96-token
  prompt) while the LRU reservation cost 1.8 s: victim selection scanned every
  entry against the whole selection for each miss, and key lookups were linear
  in the capacity. `rl_native_lru_prepare_many` now reserves all hits before
  choosing victims and resident keys are indexed with an open-addressing hash
  (semantics unchanged, model-free LRU tests pass). Prompt ingestion on the
  M4 Max, 4 GiB cache: 96-token chunk 39 → 155 tok/s; 1100-token prompt 65.7 →
  171 tok/s (512-token chunks), capacity-independent (12 GiB: 163 tok/s).
  Decode also benefits slightly (warm 4 GiB: ~40 tok/s). `redlite-engine
  prefill` prints the expert-phase split (LRU, miss copies, commit, GPU wait).
- dev20d (2026-09-08): batched expert kernels re-laid out. Measured on the
  96-token chunk, register tiles over pairs (8-slot: 981 ms; adaptive 4/2/1
  with float4 loads: 370 ms) and over rows (295 ms) did not beat the 312 ms
  baseline; the bound was per-expert load imbalance (most experts serve one
  pair, a few serve 15–19). The kernels are now gridded over slices of up to
  four pairs of one expert with a 4-row register tile and per-group decoders
  (`rm_group8`, same arithmetic as the validated block dots): experts GPU
  312 → 188 ms on the 96-token chunk and 1361 → 826 ms on a 512-token chunk.
  Prompt ingestion on the M4 Max, 4 GiB cache: 1100-token prompt 249 tok/s
  (512-token chunks) / 271 tok/s (one chunk), 512-token chunk 294 tok/s;
  llama.cpp parity at every size, regress_m4.sh 36/36.

## 0.3.0.dev19 — 2026-09-07

Native chat integration on `v0.3-streaming`. See
`docs/REDLITE_DEV19_CLI_CHAT.md`.

- Added `redlite chat [MODEL.gguf]`, a user-facing entry point for the persistent
  native Red Metal runtime introduced in dev18; when omitted, the model path
  resolves to the repository's standard Qwen3-Next file in `models/`.
- Exposed context, expert-cache size, per-answer token limit, system prompt,
  temperature, top-k, top-p, seed, streaming and statistics through stable CLI
  options with conversational defaults.
- Added native runtime discovery to `redlite doctor` and a clear `make native`
  recovery message when the generator has not been built.
- Added parser and command-construction tests while keeping `redlite run` and
  `redlite serve` backward-compatible with the pinned upstream engines.

Hardening round (2026-09-08), from the post-dev18 audit:

- Native defects fixed: `redlite-generate` refuses an empty prompt instead of
  sampling from uninitialised logits and checks its allocations; the tokenizer's
  special-token fragment array is sized for the worst case (`2·len+3`); the GGUF
  reader rejects a `tokenizer.ggml.token_type` array whose length differs from
  the vocabulary (as llama.cpp does) and reports BF16 row bytes correctly; the
  engine rejects `ssm_conv < 2`; the Metal backend no longer allocates the unused
  267 MiB host-side copy of the conv/recurrent/KV state; the CPU oracle runs a
  row job inline when `pthread_create` fails; `redlite-engine --help` exits 0.
- Sampler: top-k uses a single-pass partial selection instead of sorting the
  whole vocabulary per token, and the stage order now matches llama.cpp's
  default chain (top-k → top-p on the untempered distribution → temperature).
  A model-free sampler selftest was added to `redlite-engine-offline-test`.
- Validation: `tests/fixtures/tokenizer_corpus.txt` (30 inputs) is compared
  against `llama_tokenize` in one model load per tool (`--file`); the llama.cpp
  logits comparison now gates on max-abs ≤ 1e-2 and KL ≤ 1e-5 in addition to the
  argmax; the frozen 1200-token fixture `tests/fixtures/long_context_prompt.txt`
  validates the > 1024-key attention path against llama.cpp at positions
  1100–1199 (`--dump-from` / `--dump-last` and `--router-layer` on both dump
  tools; argmax identical at every position, with a documented exact router tie
  at position 1035 that the implementations break differently); the greedy
  comparison derives the prompt length from the tokenizer instead of a
  hard-coded 19. The suite is now 34 checks (33 with `--quick`).
- CI: the M4 workflow's oracle step used to skip silently because the workspace
  checkout never contains `.deps/llama.cpp`; it now reads the bootstrapped
  checkout from the `REDLITE_LLAMA_DIR` repository variable, fails when that
  path is configured but invalid, and emits a warning annotation when unset.
- Documentation corrections: routed expert payload is ~16.9 GiB (not 22 GiB);
  physical footprints were MiB/1000 mislabelled as GiB (5940 MiB = 5.8 GiB,
  4485 MiB = 4.4 GiB, 8583 MiB = 8.4 GiB); the 70 % hit-rate figure belongs to a
  2 GiB cache (1 GiB gives 56 %); the 25.9 tok/s progression rows were measured
  with an 8 GiB cache; the chat template is hard-coded, not interpreted from the
  GGUF; the CPU oracle accumulates row dots in double but carries float32 state.
- Test machine: this round was validated on an **Apple M4 Max with 48 GiB**
  (the M4 Pro 24 GiB of the dev18 record is no longer the local machine). On
  the M4 Max the same 19-token prompt generates at 34–37 tok/s with the
  default 4 GiB cache (29–31 ms step, ~13 ms of it expert miss loading from
  the page cache), 33.6 tok/s with 8 GiB, 39–40 tok/s in fully warm 40-token
  runs, and ~21 tok/s when misses come from the SSD; hit rates and SSD bytes
  per token are prompt-determined and identical to the M4 Pro record.
  Recorded in `benchmarks/m4max-48gb-native-dev19.json`. The 24 GiB
  memory-pressure conclusions of dev18 are unaffected but were not re-measured.
- Resident ceiling on the M4 Max: with a 17 GiB expert cache and the experts
  of the previous turn resident, the third identical chat turn decodes at
  42.6 tok/s (24 ms step); the pinned llama.cpp fully resident measures
  68.0 tok/s decode and 338.6 tok/s prompt processing (`llama-bench`, pp48 /
  tg64). Expert prefetch therefore caps at ~20 % on decode here; the 8–13×
  prompt-ingestion gap makes batched prefill the dev20 milestone.

## 0.3.0.dev18 — 2026-09-03

Native end-to-end Qwen3-Next inference on `v0.3-streaming`. See
`docs/REDLITE_DEV18_ENGINE.md`.

- Added `rl_engine`, a persistent native runtime: mmap'd GGUF, audited per-layer
  tensor table, and two independent stateful backends (CPU oracle with
  double-precision row dots and float32 state, and Metal) with persistent DeltaNet conv/recurrent states and
  full-attention KV caches carried across tokens.
- Added a complete GGUF directory/metadata reader (hyper-parameters, tokenizer
  vocabulary/merges/types, chat template) and scalar CPU decoders for Q8_0,
  Q2_K (token embedding), Q4_K, Q5_K (LM head), Q6_K and IQ2_XXS; real rows
  match gguf-py's dequantization exactly.
- Added the model input/output path: Q2_K embedding lookup, final RMSNorm and
  the untied Q5_K LM head producing all 151 936 logits.
- Added a native byte-level BPE tokenizer (gpt2/qwen2 pre-tokenizer, Unicode
  tables generated from the pinned llama.cpp) and the Instruct chat template;
  identical ids to `llama_tokenize` on 26 inputs.
- Added `redlite-generate`: prompt → template → tokens → prefill → decoder →
  logits → sampler (greedy, temperature, top-k, top-p, seed) → text, stopping on
  `<|im_end|>` / `<|endoftext|>` / `--max-tokens`, with `--stats`
  (timings, expert-cache hit rate, SSD bytes per token, peak RSS, physical
  footprint).
- Added `redlite-generate --interactive`: a persistent terminal chat that loads
  the model once, appends ChatML user/assistant turns to the live native engine,
  preserves DeltaNet/KV state, and supports `/reset`, `/help` and `/quit`.
- Added `redlite-engine` diagnostics: `info`, multi-token CPU-vs-Metal `parity`,
  `logits` activation dumps, `tokenize`.
- Fixed the DeltaNet key/value head pairing: value head `h` now uses key head
  `h / (H_v / H_k)` (pinned llama.cpp repeat-interleave) instead of
  `h % H_k` in the dev15 oracle and Metal kernels; found by the llama.cpp
  activation comparison, re-validated with the dev15 tools.
- Rewrote top-k expert execution as three batched SIMD-lane dispatches (gate+up+SiLU,
  down, weighted sum) with a Metal 3 argument buffer of slot addresses, keeping
  the validated IQ2_XS/IQ1_M block decode; added an encode-into-external-command-buffer
  path so the engine issues one GPU sync per layer.
- Metal engine kernels: SIMD-lane dense row kernels for every dense quant type,
  threadgroup RMSNorm/residual norms, threadgroup-per-head GQA with chunked online
  softmax (any context length), fused DeltaNet state kernel (decay, delta, in-place
  update, output), fused attention q/k norm + RoPE + KV append, concurrent expert
  miss loads.
- Validation on the M4 Pro: 48-layer engine parity over stateful token
  sequences (worst logits abs 1.5e-05, identical router selections and argmax);
  pinned llama.cpp comparison of every layer output, final norm and logits
  (cosine 1.000000, KL ≤ 3e-12, identical top-5); greedy generation identical to
  llama.cpp for 28 tokens (short prompt) and 96 tokens after a 70-token prompt.
- Performance on the M4 Pro (greedy): decode step 39–43 ms, generation
  25.9 tok/s (short prompt, warm 8 GiB expert cache) to 27.8 tok/s (short
  prompt, default 4 GiB cache) / 24.4 tok/s (166-position run, warm 8 GiB
  cache), prompt ingestion 14–20 tok/s token-by-token; expert cache hit rate
  79–95 %, 17–71 MiB SSD expert traffic per token; physical footprint 4.4 GiB
  (4 GiB cache) to 8.4 GiB (fully populated 8 GiB cache).
  Recorded in `benchmarks/m4pro-24gb-native-dev18.json`.
- Added `scripts/regress_m4.sh` (31 checks incl. the pinned llama.cpp
  tokenizer/logits/greedy comparisons) and the corresponding self-hosted M4
  workflow steps; `make native` builds the engine and its offline test.
- Refactored the dev17 decoder-stack loop into `rl_decoder_stack_parity_execute()`.

## 0.3.0.dev17 — 2026-09-03

- Audited 48-layer decoder-stack diagnostic (`redlite-decoder-stack`): dispatches
  the 36 recurrent and 12 full-attention validated blocks from the real GGUF layer
  map and propagates CPU and Metal hidden vectors independently
  (stack max abs 2.38e-04). See `docs/REDLITE_DEV17_DECODER_STACK.md`.

## 0.3.0.dev16 — 2026-09-03

- Real full-attention tensor audit, complete single-token full-attention branch
  (input norm, joint Q/gate projection, K/V, Q/K norm, NeoX RoPE, GQA, KV cache,
  sigmoid gate, Q4_K output) with CPU/Metal parity at contexts 1, 2 and 16, and
  the complete full-attention transformer block. See `docs/REDLITE_DEV16_FULL_ATTENTION.md`.

## 0.3.0.dev15 — 2026-09-03

- Gated DeltaNet bring-up: projection, prestate (conv, L2 norms, beta/gate),
  recurrent state update, gated tail with Q4_K output, complete DeltaNet layer
  and the complete recurrent transformer block, each with an independent CPU
  oracle and M4 field validation. See `docs/REDLITE_DEV15_*.md`.

## 0.3.0.dev14 — 2026-09-03

Shared-expert bring-up milestone on `v0.3-streaming`.

- Recorded real dev13 router field validation: F32 router CPU/Metal parity passes on representative IQ2_XS and IQ1_M layers, ordered top-10 IDs match exactly, and router-selected routed FFN parity passes with zero SSD reads during Metal compute.
- Verified the pinned Qwen3-Next shared-expert formula: `down(SiLU(gate(x)) * up(x))`, multiplied by a separate `sigmoid(ffn_gate_inp_shexp(x))` scalar gate, then added to the routed MoE output.
- Added `redlite-shared-audit`, a standalone native C scanner for exact `ffn_gate_inp_shexp`, `ffn_gate_shexp`, `ffn_up_shexp` and `ffn_down_shexp` tensors.
- The audit reports layer completeness, hidden/shared-FFN dimensions, per-kind GGML type counts, physical spans and offsets, while keeping the dev13 routed path untouched.
- Shared arithmetic is intentionally not implemented until the target GGUF audit reveals the real shared tensor formats and width.

## 0.3.0.dev13 — 2026-09-03

Native Qwen3-Next router bring-up on `v0.3-streaming`.

- Field-audited all 48 real `blk.N.ffn_gate_inp.weight` tensors from the target Bartowski Qwen3-Next-80B-A3B GGUF: every router is F32, shape `(2048, 512)`, exactly 4.000 MiB per layer / 192.000 MiB total.
- Verified pinned llama.cpp routing semantics: F32 router matvec -> softmax over 512 experts -> top-10 -> selected-weight renormalization (`norm_w=true`) -> routed expert weighted sum. Qwen3-Next does not load an extra expert-weight scale, so the generic default causes no post-normalization scaling.
- Added an independent native C F32 router oracle using positional GGUF reads and 2048x512 matrix-vector evaluation.
- Added correctness-first Metal F32 router execution reading the real 4 MiB router directly into shared `MTLBuffer` memory and producing all 512 logits.
- Added native stable softmax, deterministic descending top-k selection, and selected-probability renormalization.
- Added portable synthetic tests for softmax/top-k/renormalization semantics and deterministic tie breaking.
- Added `.deps/redmetal/redlite-router` on macOS with `router-parity` to compare all 512 CPU/GPU logits plus ordered top-10 IDs and normalized weights.
- Added `routed-parity`, which feeds the real GPU-router-selected expert IDs/weights into the already field-validated native resident Metal expert executor and compares the routed output against the independent C expert reference.
- `routed-parity` intentionally excludes Qwen3-Next's separate shared-expert branch; shared-expert integration is the next milestone after real-router parity passes.

## 0.3.0.dev12 — 2026-09-02

Offline native hardening milestone on `v0.3-streaming`.

- Reworked the native top-k LRU into a two-phase prepare/load/commit flow: new expert mappings are not published until every selected miss has loaded successfully.
- Added abort semantics for failed replacement loads. Any touched miss slot is invalidated rather than restoring metadata for previous expert bytes that may have been partially or fully overwritten.
- Kept `rl_native_lru_acquire_many()` as a metadata-only convenience wrapper implemented through the new transaction API.
- Updated the standalone native Metal wrapper to reserve all top-k slots, load only misses, abort the LRU transaction on any `pread` failure, and publish the complete selection only after all loads succeed.
- Added a portable native offline integration test that writes a temporary GGUF v3 fixture in C and runs the production parser, routed ExpertMap, layer-info and expert-layout code against it.
- The synthetic fixture validates alignment metadata, routed gate/up/down detection, outer expert slicing, payload/triplet sizing, layer dimensions and expert-specific physical offsets without Python or a real model file.
- Added a native LRU fault-path test proving that prepared misses are invisible before commit, abort removes metadata for potentially overwritten victim bytes, and a subsequent retry can commit cleanly.
- `make native` now runs both `redlite-native selftest` and `redlite-native-offline-test` on macOS and Linux CI.
- No new Qwen graph functionality is introduced in dev12; actual router integration remains intentionally blocked on real-model field validation of the standalone native path.

## 0.3.0.dev11 — 2026-09-02

Native CPU/GPU parity milestone on `v0.3-streaming`.

- Added a standalone C CPU reference for routed IQ2_XS and IQ1_M row-dot evaluation, using double-precision accumulation and the dev10 embedded canonical quant grids.
- Added native expert reference execution for gate, up, stable `SiLU(gate) * up`, selected down rows and router-weighted top-k accumulation using explicit positional model reads.
- Extended `redlite-native selftest` with exact synthetic arithmetic fixtures: IQ2_XS all-ones decodes to dot `256.0`, while the known IQ1_M block decodes to dot `32.0` for unit inputs.
- Added `redlite-native topk-parity MODEL`, which runs the standalone native Metal top-k path and the standalone native CPU oracle in one process and reports max absolute/relative error plus per-row deltas.
- The native parity command uses the same deterministic input, non-contiguous expert ids, FP32 router weights and tolerance policy as the earlier Python dev8 oracle.
- Python is no longer required for GGUF parsing, expert mapping, LRU scheduling, quant codebook loading, Metal top-k execution or the CPU correctness comparison in the new standalone path.
- Real-model parity remains intentionally pending until the target M4 Pro is available again; CI validates compilation and synthetic CPU arithmetic on both macOS and Linux.

## 0.3.0.dev10 — 2026-09-02

Standalone native Metal integration milestone on `v0.3-streaming`.

- Linked the standalone `redlite-native` executable directly to the resident Red Metal top-k implementation on macOS; the `topk-probe` path contains no Python interpreter and no `ctypes` boundary.
- Added native routed-layer metadata validation for hidden size, FFN size, expert count and common gate/up/down quant type.
- Added compact canonical IQ2_XS and IQ1_S/IQ1_M codebook literals derived from the pinned llama.cpp/GGML source, expanded entirely in native C at runtime.
- Updated `NOTICE.md` to explicitly attribute the retained quant-grid data under the upstream MIT license.
- Added a native Metal runtime wrapper that connects the C top-k-aware LRU to expert miss loading, shared Metal residency and GPU router-weighted accumulation.
- Native execution checks that all selected expert ids are unique, the complete top-k fits in cache, resident slots are not in-flight before dispatch, and no GGUF reads occur during the synchronous Metal command.
- Added cumulative native telemetry for cache hits/misses/evictions, expert loads, SSD bytes/read calls, resident slots, Metal slab allocation and GPU execution time.
- Added `redlite-native topk-probe MODEL` using the same deterministic input, expert ids and normalized router weights as the field-validated dev8 Python oracle so output rows can be compared directly when the target M4 Pro is available again.
- The portable Linux build keeps the GGUF/LRU/codebook selftest but does not link Metal; macOS builds the complete standalone native Metal path.
- Real-model numerical validation of the new standalone path is intentionally deferred until the target Apple Silicon machine is available; dev8 remains the known-good numerical oracle in the meantime.

## 0.3.0.dev9 — 2026-09-02

Native runtime foundation milestone on `v0.3-streaming`.

- Added `redlite-native`, a standalone C executable that does not import or require Python.
- Ported the dependency-free GGUF v2/v3 tensor-directory parser and routed expert mapper from the Python oracle into native C.
- Native expert mapping reproduces merged gate/up/down tensor detection, outer 512-expert slicing, alignment-tail handling, per-expert byte strides, quant type identification and max triplet sizing.
- Added a native hard-bounded LRU metadata scheduler with top-k-aware `acquire_many()`: experts in the current selected set are protected from eviction while remaining misses are filled, and in-flight slots cannot be selected as victims.
- Added `redlite-native inspect MODEL` to report GGUF/routed layout, IQ2_XS/IQ1_M tensor and layer counts, routed payload, aligned slot size and cache capacity without loading Python.
- Added `redlite-native selftest` and `make native`; CI builds and runs the native selftest on both macOS and Linux.
- dev8 remains the numerical oracle for resident Metal top-k execution while the control plane is migrated out of Python. Metal codebooks/router integration and full token generation remain later native-runtime milestones.

## 0.3.0.dev8 — 2026-09-02

Resident routed top-k layer correctness milestone on `v0.3-streaming`.

- Added a native top-k Metal pool that keeps the selected expert set resident and pins all selected slots for the full routed-layer command buffer.
- Added GPU-side router-weighted accumulation; expert outputs no longer return through Python/CPU before the final routed-layer output.
- Added a top-k-aware hard-bounded global LRU. `acquire_many()` protects every expert in the current selection from eviction while remaining misses are loaded.
- Added `redlite-topk parity` with deterministic non-contiguous expert selection and FP32 router weights by default.
- The top-k executor reuses gate/up/activation/output scratch buffers across selected experts while keeping all expert weight triplets in their resident shared-Metal slots.
- Validation asserts zero GGUF reads during the top-k Metal command after residency; a cold top-10 selection should require exactly 30 positional reads (gate/up/down for ten experts).
- Added an independent CPU top-k reference that evaluates every selected expert FFN and performs the same weighted accumulation.
- This remains a scalar correctness-first path; router-network integration, selected-expert SIMD batching, asynchronous prefetch and SSD/GPU overlap remain later milestones.

## 0.3.0.dev7 — 2026-09-02

Resident single-expert FFN milestone on `v0.3-streaming`.

- Moved the field-validated IQ2_XS and IQ1_M kernels into a hard-bounded Metal resident expert pool.
- Added complete resident expert execution: gate matvec, up matvec, `SiLU(gate) * up`, and down matvec.
- Added `redlite-ffn parity` and an independent CPU reference for the complete quantized expert FFN.
- Field validation on Apple M4 Pro passed both routed formats with numerical parity, one resident expert load, three positional reads and zero SSD reads during FFN execution.

## 0.3.0.dev6 — 2026-09-02

Mixed routed-quant arithmetic validation milestone on `v0.3-streaming`.

- Added `quant-audit` and field-validated the actual routed tensor types in the Bartowski Qwen3-Next-80B-A3B IQ2_XXS GGUF: 33 tensors are IQ2_XS and 111 are IQ1_M.
- The 48 routed layers form two clean patterns: layers 0-5 and 43-47 are IQ2_XS for gate/up/down; layers 6-42 are IQ1_M for gate/up/down.
- Corrected the quant audit mapping for GGML type 29 to IQ1_M.
- Added canonical codebook loading from the pinned llama.cpp `gguf-py/gguf/quants.py` instead of maintaining duplicated giant quant tables in Red Lite.
- Added independent CPU row-dot references for IQ2_XS (256 values / 74-byte blocks) and IQ1_M (256 values / 56-byte blocks).
- Added correctness-first Metal row-matvec kernels for both routed formats with runtime dispatch by the tensor's actual GGML type.
- `iq2-parity` is retained as a backward-compatible command name but now auto-dispatches the real routed quant type and reports it explicitly.
- The dev5 cache/address-table/in-flight path remains part of the parity check; mixed-quant arithmetic is isolated until both formats pass numerical field validation, after which the kernels will be moved into the LRU execution pool.
- Added synthetic exact-value decoder tests for IQ2_XS and IQ1_M.

## 0.3.0.dev5 — 2026-09-02

First Red Metal arithmetic/parity milestone on `v0.3-streaming`.

- Added a separate native execution-pool ABI so the field-validated dev4 byte-visibility path remains intact while dev5 is tested.
- Added lazily allocated GPU-visible gate/up/down address tables for resident `(layer, expert)` entries.
- Added native per-slot in-flight tracking; expert loads refuse to overwrite a slot while Metal work still references it, and the dev5 LRU skips in-flight victims.
- Added a correctness-first IQ2_XXS Metal row-matvec kernel using the canonical ggml 256-value/66-byte block format and codebook.
- Added an independent pure-Python IQ2_XXS decoder/reference based on the canonical ggml grid representation and parity sign encoding.
- Added `redlite-stream iq2-parity` to validate real expert tensor shape, byte stride, GPU address binding, in-flight release and numerical GPU/CPU parity on selected rows.
- Added a synthetic IQ2_XXS reference test whose decoded matrix is exactly all ones.
- The kernel is intentionally scalar/correctness-first; SIMD-group optimization, fused gate/up/SwiGLU, down projection and top-k accumulation remain future work.

## 0.3.0.dev4 — 2026-09-02

First native Red Metal residency milestone.

- Added an Objective-C/Metal bridge compiled into `libredmetal.dylib`.
- Added lazily allocated `MTLStorageModeShared` slabs with fixed reusable expert slots and a hard byte budget.
- Routed expert misses can be read directly from the GGUF fd into `MTLBuffer.contents`, eliminating the production-path Python bytearray-to-Metal copy.
- Added `redlite-stream metal-probe` with a Metal compute checksum and independent CPU reread verification.
- Field validation on Apple M4 Pro confirmed 480 routed expert loads, 185 evictions in a 0.25 GiB Metal cache, and exact GPU/CPU checksum parity.

## 0.3.0.dev3 — 2026-09-02

Experimental DS4-aligned expert residency milestone on `v0.3-streaming`.

- Kept the validated Qwen3-Next GGUF expert mapper: 48 layers, 144 routed gate/up/down tensors, 512 experts and ~16.91 GiB routed payload on the reference IQ2_XXS model.
- Replaced mmap-based expert caching with one read-only model fd plus explicit positional `preadv`/`pread` into reusable RAM slots.
- Changed the cache key from individual tensor slices to complete `(layer, expert)` gate+up+down triplets.
- Added a hard byte budget: fixed-size slots are allocated lazily and recycled by global LRU eviction; Red Lite-owned expert slot memory cannot exceed the configured cache budget.
- Added asynchronous prefetch workers and separate demand-hit, demand-miss and prefetch-wait telemetry.
- Added SSD bytes-read, positional-read-call and throughput telemetry to `redlite-stream probe`.
- Added regression tests for direct positional reads, hard cache bounds, eviction/reuse, prefetch and thousands of expert accesses through a single fd.
- dev1's per-expert mmap design and dev2's whole-file mmap/madvise cache are superseded by this explicit-buffer path.
- Metal MoE binding is still intentionally disabled; dev3 validates storage/residency only.

## 0.2.1 — 2026-09-02

Field-validation tuning release based on a controlled Apple M4 Pro / 24 GiB sweep with the 17.97 GiB Qwen3-Next-80B-A3B IQ2_XXS model.

- Recorded repeatable 2K / 4K / 8K Metal sweep results.
- 2048: 258.8 prompt tok/s, 38.0 generation tok/s, +0.00 GiB swap.
- 4096: 247.2 prompt tok/s, 36.4 generation tok/s, +0.00 GiB swap.
- 8192: 236.7 prompt tok/s, 36.9 generation tok/s, +0.00 GiB swap.
- Changed the automatic default from 2K to 4K only for the field-validated Apple M4 Pro / 24 GiB / ~18 GiB resident profile.
- Kept 8K experimental because estimated policy headroom is only 0.28 GiB despite successful zero-swap completion.
- Kept planner status `CRITICAL`; observed success does not redefine the conservative headroom thresholds.
- Added robust macOS swap telemetry parsing and coverage for multiple `vm.swapusage` formats.
- Added a versioned benchmark record under `benchmarks/` and expanded the M4 Pro validation profile/docs.

## 0.2.0 — 2026-09-02

Field-hardening release after the first successful M4 Pro 24 GiB / Qwen3-Next 80B
resident Metal run.

- Added resident statuses: SAFE, TIGHT, CRITICAL, UNSAFE.
- Changed ~18 GiB / 24 GiB default context from 4096 to 2048.
- Added `redlite pressure` for macOS free-memory percentage and swap telemetry.
- Added `redlite sweep` for 2K/4K/8K context-depth benchmarking with JSON output.
- Added `--single-turn` to make scripted `llama-cli` runs exit after one answer.
- Increased default `redlite run` generation limit from 256 to 512 tokens.
- Added CRITICAL-margin warnings for run/server.
- Graceful Ctrl+C handling; interrupted Hugging Face downloads now explain resume.
- Updated Hugging Face install guidance for the modern `hf` CLI package.
- Fixed Bartowski IQ2 filenames inherited from 0.1.1.
- Improved `install.sh` PATH diagnostics for user Python installations on macOS.
- Added real M4 Pro field-observation profile and native Metal streaming roadmap.
