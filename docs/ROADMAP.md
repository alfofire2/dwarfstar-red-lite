# Roadmap

State of 2026-12-24 (release 0.11.0). It replaces the page written at 0.9.1 (2026-10-03, updated 2026-10-06). Every
number here names its machine and comes from the page it links: [CHANGELOG](../CHANGELOG.md), [FINDINGS](FINDINGS.md), the
Qwen4 plan [REDLITE_DEV86_QWEN4_PLAN.md](REDLITE_DEV86_QWEN4_PLAN.md) and its test plan
[REDLITE_DEV86_QWEN4_TESTPLAN.md](REDLITE_DEV86_QWEN4_TESTPLAN.md). Estimates are not results.

## Released for Qwen3, through 0.9.8 (2026-10-21)

Qwen3-Next-80B-A3B and Qwen3-Coder-Next on Red Lite's own Metal runtime, with the launcher, Homebrew and the
release tarball. The 0.9 releases, in short:

- **0.9.0** (dev70): prompt lookup speculative decoding in `redlite serve` and `redlite chat`, the output unchanged.
- **0.9.1** (dev72): prompt lookup with a bounded expert cache, 7 to 10 % faster agent decode on the M4 Pro 24 GiB.
- **0.9.2**: four decode kernels rewritten after profiling, decode +15 % on the M4 Max and +11 to 21 % on the M4 Pro
  with Qwen3-Coder-Next CF2; the half-precision KV cache as an opt-in.
- **0.9.3**: prompt ingestion +9 % (CF2, M4 Max), `--kv f16` in the launcher.
- **0.9.4**: the server rewinds instead of rereading a whole conversation when an agent re-renders the last answer.
- **0.9.5**: `redlite gpu-limit`, one command for full residency on Macs below 40 GiB.
- **0.9.6**: a 64K agent window with every expert resident on 24 GiB (`--kv f16`), faster decode attention at long
  contexts.
- **0.9.7**: 24 GiB agents at full speed with no extra flag.
- **0.9.8**: Red Lite CG2, Qwen3-Coder-Next for 48 GiB Macs; `--coder` picks the best coding file.

Earlier releases: the CHANGELOG. Speeds by release against llama.cpp and MLX: FINDINGS, section 3.

## Released in 0.10.0 (2026-12-21)

Qwen4-35B-A3B (dev86, merged on 2026-12-20). Everything below was measured on the M4 Max 48 GiB only.

- **Through the launcher:** `redlite serve --qwen4` runs a pinned llama.cpp with thinking, MTP and a 262,144-token
  context; `redlite download qwen4*`, `redlite setup-pi --qwen4`, `--idle-unload`.
- **As a sub-agent:** `redlite delegate` hands one coding task to the local model through pi (loop guard, tool-call
  timeout, retries, `--review`); `redlite setup-claude-code` installs the skill with which Claude Code plans and
  reviews while Qwen4 writes ([REDLITE_DEV86_SUBAGENT.md](REDLITE_DEV86_SUBAGENT.md)).
- **The native runtime:** a CPU reference of the whole graph checked against llama.cpp, the tokenizer, Metal decode
  and batched prefill matching the reference on two files over short prompts and on ISTA-DASLab's IQ3_S to 4248
  positions.
- **The MTP draft at depth 1**, exact: about 85 tok/s on code against 72 without it (ISTA IQ3_S, every expert
  resident).
- **The native server:** `redlite-qwen4-server` and `redlite serve --qwen4 --native`, the same OpenAI API with
  reasoning and tool calls, prefix reuse and a mark of the recurrent state; an API key from a file.
- **Long contexts, first part:** past 2048 positions the block choice runs on the GPU; 67 tok/s at a 20K-token
  prompt, 78 with the MTP draft, prompt about 730 tok/s. Through pi the hard suite passed 5 of 6 in 287 s, where
  llama.cpp passes 12 of 12 in about 290 s at 100 tok/s, so llama.cpp stays the default.
- **Packaging:** the release tarball and the Homebrew formula carry the Qwen4 tools and the skill; Qwen4's
  llama.cpp is not packaged (a checkout builds it, or `REDLITE_QWEN4_LLAMA_SERVER` names one).

## Released in 0.10.1 (2026-12-21)

A patch release, measured on the M4 Max 48 GiB only.

- **`redlite delegate`** reports `DELEGATE FAILED` (exit code 1) when the server refuses the model request; 0.10.0
  reported DONE.
- **The MTP draft at depth 2**, exact and opt-in (`--mtp-depth 2`): 86.7 tok/s on code against 84.4 at depth 1,
  74.7 against 76.4 on prose, so depth 1 stays the default.
- **Install pages:** the downloads of each Qwen4 path with their sizes, the tarball without Homebrew, how to stop a
  server.

## Released in 0.11.0 (2026-12-24)

The native Qwen4 server (dev87), measured on the M4 Max 48 GiB with ISTA-DASLab's IQ3_S only (macOS 27.3.1; the
session-state timings and the first measurements of 2026-12-22 on 27.0.1, before the system update of that day).
llama.cpp stays the default engine of `redlite serve --qwen4`.

- **Context 131072 by default on a Mac of 40 GiB or more** (65536 below), 26.2 GiB at its peak with MTP; a 262144
  context with the opt-in half-precision K/V (`--kv f16`, not parity-exact).
- **Session state on disk** (`--state-dir`): a restarted server or another conversation on the same system prompt
  does not reread its prefix.
- **An Anthropic Messages endpoint** on both native servers; request text is never parsed for control tokens.
- **Speed:** prompts in chunks of 2048 with faster DeltaNet and block-score kernels, a text not read before 20 %
  faster; answers +3.5 % without drafts and +6.6 to +8.4 % with one; two drafts behind a first-draft gate are the
  launcher's default (+5 % as the geometric mean of eight kinds of request, the same ids).
- **`redlite delegate`:** `--native`, `--state-dir`, `--api-key-file`; an answer cut at the output limit is a stop
  (exit code 123) and is started again.
- **Against llama.cpp on the same day** ([REDLITE_DEV87_ENGINES.md](REDLITE_DEV87_ENGINES.md)): on code level
  without drafts and with one (about 2 % apart; with one draft 5 % behind on English prose and 8 % on Italian),
  behind with two (98 against 111 tok/s); the xhard agent suite 8 and 8 of 10 tasks native with one draft, 7 and 8
  llama.cpp. Later native runs with two drafts behind the gate gave 8, 10 and, on the final code, 6 of 10: one sampled
  run is worth about two tasks.

## Next

1. **Two drafts as fast as llama.cpp's.** The extra rows of the verify pass cost too much: three kernel attempts
   were measured and not kept ([REDLITE_DEV87_VERIFY.md](REDLITE_DEV87_VERIFY.md)).
2. **A 262144 context as a default.** Half K/V fits it in 48 GiB but fails the strict parity check. A state that
   grows with the used context is built and opt-in (`RL_QWEN4_GROW=16384`, dev88). Whether it becomes the default is
   open: it waits for the speed pairs on a Mac at its normal speed, and means about 0.3 GiB more at the peak of a full
   context for 4.77 GiB less at 21,579 tokens ([REDLITE_DEV88_MEMORY.md](REDLITE_DEV88_MEMORY.md), "Memory").
3. **The supervised evaluation with a planner:** the xhard suite with Claude Code planning and reviewing (`--driver
   claude`). It ran on three tasks only; its full run was invalid (the planner's account hit its usage limit).
4. **More agent-suite runs per configuration** before any claim of a gain or a loss between two of them.
5. **Ctrl-C while a write is blocked** on a client that stopped reading: the server waits up to the 30 s write timeout
   (29.1 s measured on the fake server), so launchd would kill it after its own exit timeout.
6. **The Anthropic endpoint with an agent client** (two Claude Code tasks ran through it, one of them with five
   compactions; [REDLITE_DEV88_CLIENTS.md](REDLITE_DEV88_CLIENTS.md)) and images.
7. **`count_tokens` on the reader threads.** Two counts run at once and a third is a 503; Claude Code asked for more
   than two at once in one run and went on. With the heap tokenizer a count is short, so the two slots can go.

Also open on Qwen3-Next: faster first ingestion of long prompts (24 minutes at 256K on the M4 Max at 0.9.1; three
rewrites of the prefill attention since then were measured and not kept, `WHAT_DID_NOT_WORK.md`).

## Cannot be done for now

Anything on 24 GiB. The M4 Pro 24 GiB test machine is no longer available since 2026-12-20: its numbers stay as
dated measurements, and nothing new can be measured on 24 GiB until another such Mac is. That stops the Qwen4 24 GiB
file choice and the bounded-cache work for it (test plan, section 8), MTP with a bounded cache on 24 GiB, and the
24 GiB steps of the field-validation workflow.

## Out of scope

- A generic model runner: Red Lite runs the Qwen models it names (Qwen3-Next, Qwen3-Coder-Next, Qwen4-35B-A3B) on
  Apple Silicon, nothing else.
- Pictures (Qwen4's vision tower) unless asked for; distributed inference across two Macs; IQ3_M.
- More prefill tuning on the M4 Pro (a few percent per step, dev49 and dev50) and chunk-parallel DeltaNet prefill
  (at most about 2 %, dev47).
- Extending the Python streaming oracle (frozen) or linking the llama.cpp oracle into a runtime binary.

## Machines

- **M4 Max 48 GiB:** development and every measurement since 2026-12-20.
- **M4 Pro 24 GiB:** the 24 GiB target, used until 2026-12-20.
