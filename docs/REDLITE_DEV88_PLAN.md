# dev88 development plan

> **For whoever implements this, person or agent:** read sections 4 and 5 of this page, then the page of your track,
> then only your work package. Steps use checkbox (`- [ ]`) syntax. Do one work package at a time, in the order its
> track gives. A work package says which files, which names and signatures, which values and which tests; where it is
> silent, choose the plainest thing the surrounding code already does.

**Goal:** make the local Qwen4 worker a dependable part of a developer's tools (Claude Code, pi, Hermes, any OpenAI or
Anthropic client), and produce the evidence and the install path a first public announcement needs.

**Architecture:** seven tracks, each with its own page, branch and worktree, and each made of work packages (WP) that
land in order. Server and launcher work is model-free and tested against the fake backend; Metal work is gated by
bit-identity against the current behaviour; speed work runs as experiments with a rule that kills them.

**Tech stack:** C11 and Objective-C Metal under `native/` (one `xcrun clang` command per tool in
`scripts/build_*.sh`, no CMake), Python 3.10+ standard library only under `redlite/`, `unittest`, GitHub Actions.

**Spec:** this page (sections 1 to 3). It was written on 2026-12-24 from a read-only study of the code at commit
`ee851cb` (release 0.11.0) and of the documents under `docs/`. Line numbers in the track pages refer to that commit;
every anchor also gives a string to search for, because earlier work packages move the lines.

Track pages:

| Track | Page | What it is |
| --- | --- | --- |
| A | [REDLITE_DEV88_PLAN_A_CLIENTS.md](REDLITE_DEV88_PLAN_A_CLIENTS.md) | The native servers behave as agent clients expect |
| B | [REDLITE_DEV88_PLAN_B_SERVICE.md](REDLITE_DEV88_PLAN_B_SERVICE.md) | An always-on local endpoint: idle unload, login service |
| C | [REDLITE_DEV88_PLAN_C_MEMORY.md](REDLITE_DEV88_PLAN_C_MEMORY.md) | The Qwen4 state grows with the context in use |
| D | [REDLITE_DEV88_PLAN_D_SPEED.md](REDLITE_DEV88_PLAN_D_SPEED.md) | The third token of an MTP pass: experiments with kill rules |
| E | [REDLITE_DEV88_PLAN_E_EVIDENCE.md](REDLITE_DEV88_PLAN_E_EVIDENCE.md) | The sub-agent measured: planner alone, planner plus worker, worker alone |
| F | [REDLITE_DEV88_PLAN_F_RELEASE.md](REDLITE_DEV88_PLAN_F_RELEASE.md) | Guarded releases, hosted CI that answers, a Homebrew bottle |
| G | [REDLITE_DEV88_PLAN_G_PUBLIC.md](REDLITE_DEV88_PLAN_G_PUBLIC.md) | What the README and the site say, and whether it is true today |

## 1. Where the project stands

Release 0.11.0 (2026-12-24). All Qwen4 numbers below were measured on one machine, an Apple M4 Max with 48 GiB, and
nothing for Qwen4 was ever measured on 24 GiB (the M4 Pro 24 GiB that produced the Qwen3-Next numbers is gone since
2026-12-20).

- `redlite serve --qwen4` starts llama.cpp at a pinned commit by default. `--native` starts Red Lite's own Metal
  server, `redlite-qwen4-server`, which is what the Homebrew formula and the release tarball carry.
- With both engines on ISTA-DASLab's IQ3_S file, on 2026-12-23: code decodes at 74.6 tok/s native against 76.2 with
  no MTP draft, 93 against 95 with one, 98 against 111 with two. A plain step costs 13.4 ms, a two-token pass 20.5,
  a three-token pass 27.4; llama.cpp's are 13.1, 19.9 and 24.5 (`docs/REDLITE_DEV87_VERIFY.md`).
- On the ten hard agent tasks (`xhard`) 28 full runs with the worker average 8.1 of 10 with a spread of about 1.25
  between runs of one configuration: one run ranks nothing.
- The native server holds its whole per-position state from the first prompt: 26.15 GiB of process footprint at a
  131072-token context whatever the prompt length (`docs/REDLITE_DEV87_CONTEXT.md`), and it never gives memory back.
- The supervised use the project is built for (a stronger model plans and reviews, the local model writes) was run
  on three tasks only. No comparison against the planner alone exists.
- `brew install` needs Command Line Tools that match the macOS in use, because the formula has no bottle.

## 2. What dev88 delivers

Each outcome has one check that says it is done. "Measured" always means on the machine named in section 4.

| # | Outcome | Done when |
| --- | --- | --- |
| O1 | Agent clients do not break on the native servers: no idle timeout while a tool call is written, no request that poisons a conversation, the context window told to the client | Track A's tests pass, the SDK suite passes with zero skips where the SDKs are installed, one pi task and one Claude Code task finish on the real model |
| O2 | The native server can be left installed: it gives its memory back when idle and starts at login | B1 measured (footprint loaded and unloaded, time to answer after an unload), B3's tests pass and its hand tests are run |
| O3 | A short session does not pay for the whole context | C2 measured: at context 131072 a 21,579-token prompt peaks at 21.5 GiB or less (26.15 today), with outputs bit-identical to `RL_QWEN4_GROW=0` |
| O4 | The sub-agent is measured against its alternatives | E4's table exists: tasks passed, planner tokens, wall time and energy for the three arms, with the claim written before the runs |
| O5 | Installing and releasing cannot go wrong silently | `scripts/release.sh check` refuses each bad state under test, and a bottle pours on a runner without developer tools |
| O6 | The README and the site say nothing false or stale | Every item of G1's list is closed, each with the source that settles it |
| O7 | The third-token gap is explained, and whatever gain keeps the output identical is taken | D0's table exists, D1 gives a verdict, and D2 ends as kept, not kept alone or not kept, each with its numbers (the last two also in `docs/WHAT_DID_NOT_WORK.md`) |

Not in dev88, with the reason: a port of another model (the smallest Qwen3.8-Flash-Next GGUF found is 66 GB and
would not stay resident in 48 GiB; Mistral 5 Nano is a different graph); the OpenAI Responses API; anything that
needs a 24 GiB Mac; a change of the default engine (section 6 lists what would decide it).

## 3. Work packages

Kind: CPU needs no GPU and no model; GPU takes the lock of section 4. Tier: M is written for a mid-tier coding
model working alone; H touches Metal object lifetimes or concurrency, where a mistake can pass a short test, and
wants a stronger model or a second reader. Status is kept by the integrator.

| WP | Title | Kind | Tier | After | Branch | Status |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | Keep the stream alive while a tool call is written | CPU | M | | `dev88/server-clients` | merged, pull request 114 |
| A2 | Non-text content becomes a placeholder, not an error | CPU | M | A1 | same | merged, pull request 114 |
| A3 | Context overflow wording and code; reasoning effort mapping | CPU | M | A2 | same | merged, pull request 114 |
| A4 | Usage fidelity on both APIs | CPU | M | A3 | same | merged, pull request 114 |
| A5 | Backend info: `/v1/models` fields, `GET /v1/models/{id}`, richer `/health` | CPU | M | A4 | same | merged, pull request 114 |
| A6 | `POST /v1/messages/count_tokens` | CPU | M | A5 | same | merged, pull request 114 (token counts moved to the reader threads in 115) |
| A7 | Send timeout and disconnect detection | CPU | H | A6 | same | merged, pull request 114 |
| A8 | SDK conformance suite, Claude Code recipe | CPU | M | A7 | same | merged, pull request 114 |
| B1 | Idle unload in `redlite-qwen4-server` | GPU | H | A8, B3, C2 | `dev88/idle-unload` | implemented, pull request 117 (open, in review) |
| B2 | Launcher: idle unload for `--native`, port check, native default build, process handling | CPU | M | B1, B3, E1 | `dev88/idle-unload` | implemented, pull request 117 (open, in review) |
| B3 | `redlite service` (a login service) | CPU | M | | `dev88/service` | merged, pull requests 104 and 108 |
| B4 | `setup-pi --base-url`, the Tailscale Serve recipe | CPU | M | B3 | same | merged, pull requests 104 and 108 |
| C0 | Probe: what a Metal buffer costs; the memory runner in the repository | GPU | M | | `dev88/state-growth` | merged, pull request 116 |
| C1 | Four small memory fixes in the Qwen4 Metal state | GPU | H | C0 | same | merged, pull request 116 |
| C2 | State that grows with the context in use | GPU | H | C1 | same | merged, pull request 116 (opt-in, `RL_QWEN4_GROW`, off by default) |
| C3 | Server reserve, memory budget, launcher default context | GPU | M | C2, A8, B2 | `dev88/context-default` | not started: waits for the decision on the growing state's default, which waits for speed pairs on a GPU that is not held back |
| D0 | Attribute llama.cpp's cheap third token (no code) | GPU | M | | none | not started: a speed measurement, and the test Mac's GPU has been held back by macOS's thermal manager since 2026-12-25 12:23 |
| D1 | Kill test: the rows' expert dispatches side by side | GPU | H | D0 | `dev88/verify-conc` | not started: a speed measurement, and the test Mac's GPU has been held back by macOS's thermal manager since 2026-12-25 12:23 |
| D2 | Verify pass on a concurrent encoder | GPU | H | D1, C2 | same | not started: a speed measurement, and the test Mac's GPU has been held back by macOS's thermal manager since 2026-12-25 12:23 |
| D3 | Attention rows and the Q5_K split in the same encoder | GPU | H | D2's verdict | same | not started: a speed measurement, and the test Mac's GPU has been held back by macOS's thermal manager since 2026-12-25 12:23 |
| D4 | Second-draft experiment (no runtime change) | GPU | M | D0 | none | not started: a speed measurement, and the test Mac's GPU has been held back by macOS's thermal manager since 2026-12-25 12:23 |
| E0 | Agent-suite runner scripts in the repository | CPU | M | | `dev88/eval` | merged, pull request 107 |
| E1 | Delegate report and skill fixes | CPU | M | E0 | same | merged, pull request 107 |
| E2 | A clean, restartable `claude` driver | CPU | M | E1 | same | merged, pull request 107 |
| E3 | Driver `alone`: the planner without the worker | CPU | M | E2 | same | merged, pull request 107 |
| E4 | The three-arm measurement | GPU | M | E3, owner | none | waits for the owner |
| E5 | More suite runs per engine | GPU | M | E0 | none | not started: ten to twelve hours of a GPU that is not held back |
| F1 | `scripts/release.sh check / build / publish` | CPU | M | | `dev88/release-tools` | merged, pull request 103 |
| F2 | Hosted CI: one macOS job per change, the three skipped tests run, packaging exercised | CPU | M | F1 | same | merged, pull request 103 |
| F3 | Homebrew bottle workflow | CPU | M | F2 | same | merged, pull request 103 (the bottle's pour test fixed in 106) |
| F4 | Start-time checks: Python and macOS versions | CPU | M | F3 | same | merged, pull request 103 |
| G1 | Correct false and stale statements | CPU | M | | `dev88/public-text` | merged, pull request 105 |
| G2 | Like-for-like claims | CPU | M | G1 | same | merged, pull request 105 |
| G3 | First screen: two products, a hardware table | CPU | M | G2 | `dev88/first-screen` | draft pull request 109, for the owner |
| G4 | Tested shortest quick starts | GPU | M | G3 | same | draft pull request 109, for the owner |
| G5 | README split | CPU | M | G4 | `dev88/readme-split` | draft pull request 110, for the owner |
| G6 | SECURITY.md, CONTRIBUTING.md, a hardware report template | CPU | M | | `dev88/community-files` | draft pull request 111, for the owner |

Order. First wave, in parallel, one implementer per branch: A1 to A8; B3 and B4; C0 to C2; E0 to E3; F1 to F4; G1
and G2; D0 and D4 when the machine is quiet. Second wave, after the first is merged: B1, then B2; C3; D1 to D3 only
if D0 and D1 say so; E4 when the owner has answered section 6; E5 whenever the GPU is free; G3 to G6 as pull
requests the owner reads before they merge. No release is cut between B3 and B1 (until B1 the server takes its port
only after loading, so a login service on a busy port would load the model at every retry) or between C2 and C3
(until C3 a failed allocation during a restore still deletes that checkpoint).

Files shared between tracks, and who goes first: `native/redlite_native_server.c` and the two server CLIs (A, then
B1, then C3); `native/redmetal_qwen4.m` (C1 and C2, then B1, then D2); `redlite/cli.py` (B3, then B2, then C3);
`redlite/worker.py` (E1, then B2); `scripts/dev/qwen4_server_check.py` (A7, C2, B1 and C3 each add an option: the
later one merges `main` in first); `scripts/dev/agent_eval.py` (E0 to E3); `docs/REDLITE_DEV86_SUBAGENT.md` (B3 and
B4, then B2); `README.md` and `site/index.html` (G1 and G2, then G3, then G5).

## 4. Rules for implementers

These are part of every work package.

**Machine and names.** The only test machine is an Apple M4 Max with 48 GiB, macOS 27.3.1, Xcode 27.3. Every number
written anywhere names it, the date, the model file and the command. Nothing may be claimed for 24 GiB. A record
that does not come from this plan's protocol is a field observation, not a benchmark.

**Environment.** The track pages use these variables; set them before you start (on the development Mac the
file `.deps/dev88/env.sh` of the main checkout sets them; it is not in git: `. "$(git rev-parse --git-common-dir)/../.deps/dev88/env.sh"`
finds it from any worktree):

| Variable | Meaning |
| --- | --- |
| `REDLITE_MAIN` | the main checkout, which holds `models/` and the pinned `.deps/llama.cpp-qwen4` (worktrees have neither) |
| `MODEL` | ISTA-DASLab IQ3_S, part 1 (`Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf`) |
| `PLE` | the n-gram table, part 2 of Unsloth's UD-Q4_K_XL (`...-00002-of-00002.gguf`), passed as `--ple` |
| `MODEL_Q4` | Unsloth UD-Q4_K_XL, part 1 |
| `MTP_HEAD` | the separate MTP head llama.cpp drafts with (`mtp-Qwen4-35B-A3B-Q8_0.gguf`) |
| `GPU` | `$REDLITE_MAIN/scripts/dev/gpu_job.sh`, the lock below |
| `REDLITE_GPU_LOCK` | the lock directory every job on the machine shares |
| `DEV88_OUT` | where logs and reports go: `$DEV88_OUT/<WP>/` (outside git) |

**Branch and worktree.** One branch per track as in section 3, cut from `main` once this plan is merged there (a
later package of a track starts from the tip the earlier one left), in its own git worktree. Commit after
every green step with a message that starts `dev88:` and carries no tool attribution trailer. Never push, never
merge, never tag, never bump the version (it stays 0.11.0), never publish a release: the integrator does the first
two and the owner decides the rest. Never stage `AGENTS.md`, `.claude/` or anything under `.deps/` or `models/`.

**One heavy job at a time.** Every Metal test, real-model run and benchmark goes through the lock:
`$GPU CMD ARGS...`. That includes `make native`, `make sanitize`, `scripts/dev/local_ci.sh` and every
`scripts/build_*.sh` that runs a Metal test at its end; a track page says which of its commands are CPU only. The
lock waits for its turn, sometimes for an hour: start a locked command in the background with its output in a file
under `$DEV88_OUT/<WP>/` and look at the file every few minutes. If a locked command fails with a GPU error, hangs
for more than twice its expected time, or the machine shows a panic report, stop and report; do not retry.
To stop a locked command send TERM to its `gpu_job.sh` (since 2026-12-26 that ends the whole job); never remove or
edit the lock by hand. `gpu.lock.log` next to it says who took and released it.

**Checks before handing a branch over.**

| Change | Run |
| --- | --- |
| Python only | `ruff check redlite tests --select E9,F63,F7,F82` and `make test` |
| Server core or a server CLI | the above, and the track page's fake-backend tests |
| Anything under `native/` | the above, and `$GPU scripts/dev/local_ci.sh` printing `LOCAL CI: PASS` |
| Qwen4 Metal code that changes a kernel, an encoder or the state layout | the above, and the three real-model checks named in track C's page |
| Qwen4 Metal code that only opens or closes things (B1) | the above, and the short checks its own page names |
| Code shared with Qwen3-Next (`redmetal_topk.m`, the engine) | the above, and `$GPU scripts/regress_m4.sh MODEL --quick` on the Qwen3-Next file |

One test file is run as `PYTHONPATH=. python3 -m unittest discover -s tests -p 'test_NAME.py' -v` (add `-k WORD` for one
test). Where a track page writes the dotted form, `python3 -m unittest tests.test_NAME`, use the form above instead when it
answers `No module named 'tests.test_NAME'`: a package named `tests` installed in the Python of the machine shadows the
directory (it does on the development Mac).

`local_ci.sh` fails on any compiler warning. The flags are `-std=c11 -Wall -Wextra -Wpedantic`. A new C source must
be added to every `scripts/build_*.sh` whose tool links it. A new test file for the server core must match
`tests/test_native_server*.py`, the pattern the sanitizer run uses.

**What must not change unless a work package says so.** Outputs: a change is bit-identical or it is an opt-in
switch. A divergence of the router's top-k or of an expert set between CPU and Metal is a hard failure. MTP verify
rows stay bit-identical to single decode steps. `GET /health` keeps `"status":"ok"` in its body. The server's 400
for an unknown reasoning effort keeps the words `supported levels: low, high, xhigh`. Qwen3-Next's prompt rendering
and prefix reuse do not change. Existing function signatures in `native/redmetal_topk.m` do not change (the Python
bridge links it). The pinned commits, `tests/fixtures/long_context_prompt.txt`, `VERSION`, `pyproject.toml`'s
version and `.github/workflows/pages.yml` are not touched. `Formula/redlite.rb` is touched only by F3.

**No new dependencies.** `redlite/` stays on the standard library. The `openai` and `anthropic` packages are test
tools in a virtual environment, never requirements. llama.cpp is an oracle and a served engine: none of its code is
copied or linked into a Red Lite binary.

**Measuring.** Before any speed number check a plain decode: about 70 to 75 tok/s on `MODEL` with no draft means the
machine is in its normal state, 31 to 41 means it is not, so wait. Throw away the first run after a pause or on a
new prompt. Alternate the variants (A B A B), same prompt, same ids required. Report medians of at least three runs
each. A change to decode or prefill is kept when the median gains more than 2 % and the profile
(`RL_QWEN4_PROFILE=1`) shows the time went where the change says; otherwise it is reverted and written up. One agent
run is worth about two tasks either way: no claim from a single run.

**Writing.** English, plain, no em dash. Each track has one result page, `docs/REDLITE_DEV88_<NAME>.md`, with a
"Scope boundary" section that says what was implemented, what was tested without a model, and what was measured on
which machine. Every attempt that is reverted, every trap and every target not reached goes into the result page with
its measurement. Do not edit `CHANGELOG.md`, `CLAUDE.md`, `docs/ROADMAP.md`, `docs/WHAT_DID_NOT_WORK.md`,
`docs/FINDINGS.md` or `README.md` from a track branch unless the work package is about that file: write the lines
meant for them at the end of the result page under "Entries for shared files", and the integrator moves them.

**When to stop and report instead of going on.** An anchor does not match the code. An acceptance check still fails
after two honest attempts at the cause (find the cause first; a third attempt needs a new idea, not a variation).
A parity or bit-identity check fails. The work would need `sudo`, a password, a download other than the packages a
work package names, a file listed above as not to be touched, or a decision listed in section 6.

**Report.** End every work package with this, in `$DEV88_OUT/<WP>/report.md` and as your answer:

```
WP:            <id and title>
Branch:        <name>, commits <short hashes>
Result:        done | partial | blocked | not kept
Tests:         <each command, its last line>
Measurements:  <table; machine, date, file, command>
Deviations:    <what differs from the plan, and why>
Shared files:  <the entries written for CHANGELOG, CLAUDE.md, ROADMAP, WHAT_DID_NOT_WORK>
Open:          <questions, things seen and not fixed>
```

## 5. How a work package is written

Every work package in the track pages has these parts, in this order.

- **Outcome**: one sentence a user would notice.
- **Files**: created, modified (path, line at `ee851cb`, and a string to search for), tests.
- **Interfaces**: what it uses from earlier packages and what later ones rely on, as exact names and signatures.
- **Decisions**: the values, names and wording already chosen. They are not suggestions.
- **Steps**: numbered checkboxes, each one action with a result that can be checked. A test comes before the code
  it tests and is run once to see it fail.
- **Acceptance**: commands and the output that means it passed.
- **Measurement** (only when a number is claimed): the protocol and the keep or kill rule.
- **Traps**: what has already failed here or would fail silently.
- **Result page**: what to write and where.

## 6. Decisions that stay with the owner

The plan does not take these. Each one names what it blocks.

| Decision | Blocks | What the plan assumes until then |
| --- | --- | --- |
| A planner model and effort for the evaluation, and a token for an isolated Claude configuration | E4 | Nothing is run; E2 and E3 are tested with a fake `claude` |
| May the service be installed on the development Mac for the hand tests | B3's hand tests | Unit tests and `--dry-run` only |
| Publishing a bottle release (`bottles-X.Y.Z`) | F3 beyond its dry run | The workflow is merged and run with `dry_run` only |
| A release 0.12.0 | Users getting any of this | Everything lands on `main` under "Unreleased" |
| A default context above 131072 for `--native` | C3's last step | The default stays 131072; growth only lowers the footprint |
| What a float32 context of 262144 should do on 48 GiB, where the state stops growing at the 70 % memory budget (about 33.6 GiB) before the context is full | Nothing | C3 answers 400 or ends the answer with `length` there; `--kv f16` fits |
| `--idle-unload` as a permanent setting: several load and unload cycles a day on the GPU are not measured | The default of B3's service | The service keeps the model loaded unless the option is given |
| The answer length of the Qwen4 server for a client that sends no `max_tokens` (4096 today, thinking included) | Nothing | Unchanged; A5 publishes both the default and the real limit |
| How many rounds E4 runs: with three runs per arm "not worse by two tasks" passes a truly worse arm about half the time | E4's claim | Three rounds, with that weakness written into the claim |
| MTP verify rows that are not bit-identical, as an opt-in mode (estimated ceiling on code about 106 tok/s from 98) | Nothing in this plan | Not built |
| The native server as the default engine of `redlite serve --qwen4` | Nothing in this plan | llama.cpp stays the default. What would decide it: idle unload (B1), a context at least as large (C3), agent runs not worse by two tasks over at least five runs per engine (E5), and the speed gap with two drafts |
| The first screen, the README split and the community files | Merging G3, G5, G6 | Opened as pull requests, not merged |
| A comparison with a current llama.cpp and its expert cache (needs a second checkout) | A line in G2 | The text names the commit and date of every comparison it shows |

## 7. Risks

| Risk | Where | Guard |
| --- | --- | --- |
| A missing barrier in a concurrent encoder passes a short test by luck | D2, D3 | Bit-identity repeated, above 256 and above 2048 positions; the plain step stays serial |
| A grown buffer drops rows written by an MTP step still in flight | C2 | Drain before the copy, copy the whole old buffer, a model-free test that compares the saved state bytes |
| An out-of-memory moves from start-up into the middle of a conversation | C2, C3 | The default limit stays what fits when full; a budget check refuses with a clean 400 |
| Closing and reopening the model in one process leaks or panics | B1 | A model-free cycle test first; the real-model cycle run once, alone on the GPU, footprint checked |
| An all-skipped SDK suite looks green | A8 | Acceptance asks for zero skips in the virtual environment and records the SDK versions |
| A planner run that hit its usage limit is scored as ten failures | E2, E4 | The driver aborts on a rate-limit event and records no result for that task |
| Idle agents left running, servers left loaded | B2, E | Process handling in B2; every runner script stops what it started |
| Text corrections that introduce a new wrong number | G1, G2 | Every changed sentence cites the document and line that settle it; a second reader checks before merge |
| The battery drains under long GPU work on a 100 W charger | all GPU work | The lock waits below 35 % until 55 %; long runs are spaced |

## 8. Integration, for the integrator

1. Review the diff of a branch against its work packages; run the checks of section 4 on the branch tip.
2. Merge `main` into the branch if `main` moved (never rebase a pushed branch), rerun the checks.
3. Move the "Entries for shared files" into `CHANGELOG.md` ("Unreleased"), `CLAUDE.md` (commands),
   `docs/ROADMAP.md` and `docs/WHAT_DID_NOT_WORK.md`; update `docs/FINDINGS.md`, the README's measured performance
   and `benchmarks/charts.json` when a shown number changed (`tests/test_charts.py` fails on a stale chart).
4. Open the pull request, wait for the hosted Linux job, merge, set the Status column of section 3.
5. After each wave: `$GPU scripts/dev/local_ci.sh` on `main`, and the real-model checks of track C if any native
   file changed.
