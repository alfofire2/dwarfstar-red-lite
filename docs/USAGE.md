# Using the native runtime

This page was part of the [README](../README.md).

† Measured on an M4 Pro 24 GiB before 2026-12-20. That machine is no longer available, so these are dated
observations; the project has not run release 0.10.0 or later on a 24 GiB Mac.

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

**Steering** (dev52). Turn the model's style or topic with a vector added to its residual stream:

```bash
python3 scripts/dev/steer_extract.py $M --pos POS.txt --neg NEG.txt --layer 24 --out v.f32   # two prompt sets
./bin/redlite chat --steer v.f32 --steer-layers 12-23 --steer-strength 0.3    # /steer S changes it during the chat
```

`$M` is the model path set under [From source](INSTALL.md).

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

## What runs

- **Model:** Qwen3-Next-80B-A3B-Instruct (Qwen4-35B-A3B has its own [page](QWEN4.md)).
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
