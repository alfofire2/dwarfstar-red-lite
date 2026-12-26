# Coding agents

This page was part of the [README](../README.md).

† Measured on an M4 Pro 24 GiB before 2026-12-20. That machine is no longer available, so these are dated
observations; the project has not run release 0.10.0 or later on a 24 GiB Mac.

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
