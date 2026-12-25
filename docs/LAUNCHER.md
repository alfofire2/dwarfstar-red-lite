# The launcher and the CLI

This page was part of the [README](../README.md).

† Measured on an M4 Pro 24 GiB before 2026-12-20. That machine is no longer available, so these are dated
observations; the project has not run release 0.10.0 or later on a 24 GiB Mac.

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
runtime, see [Install](../README.md#install).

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
`setup-claude-code`; every subcommand takes `--help`.

### Override the execution path

```bash
redlite plan MODEL.gguf --mode metal-resident
redlite plan MODEL.gguf --mode ssd-cpu
```

Red Lite will reject a forced resident plan if its conservative RAM budget says the
model does not fit. `run`/`serve` expose `--force`, but it should be used only for
experiments.

## What is and is not validated

This section covers the launcher. For the native runtime, see [*Measured performance*](../README.md#measured-performance),
[*Correctness*](CORRECTNESS.md) and [*Limits*](../README.md#limits).

Red Lite has completed real field validation on an **Apple M4 Pro with 24 GiB unified memory** using the 17.97 GiB Bartowski IQ2_XXS build of Qwen3-Next-80B-A3B-Instruct.

Interactive Metal inference succeeded at 2K with observed generation throughput of roughly **30.7–40.7 tok/s**†. A later controlled sweep completed **2K, 4K and 8K with zero observed swap growth**, measuring approximately **38.0, 36.4 and 36.9 generation tok/s** respectively.

The Python control plane and memory-policy tests are also validated. The oversized Q4 path is based on a separately validated 48.41 GB Qwen3-Next run on a 16 GB M1. Field numbers are observations, not guarantees: macOS memory pressure depends on other processes, context size, build revision and GGUF layout.

See:

- `docs/FIELD_VALIDATION_M4PRO_24GB.md`
- `benchmarks/m4pro-24gb-sweep-2026-09-02.json`
