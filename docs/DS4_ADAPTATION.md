# Mapping from DwarfStar / DS4 to Red Lite

The sections down to *The name, and DwarfStar* describe release 0.2. Since then 0.3 added the native Metal runtime and
0.10.0 added Qwen4-35B-A3B.

Red Lite is not a source fork of DS4 v4. It is an adaptation of its engineering
principles to a much smaller sparse model and a much smaller Mac.

| DwarfStar idea | Red Lite adaptation |
|---|---|
| Deliberately narrow model support | Qwen3-Next only |
| Metal is the primary Mac backend | Metal resident path for models that fit |
| SSD streaming for RAM-limited Macs | Bounded mmap expert residency for oversized Q4 |
| Asymmetric expert quantization matters | Curated low-bit resident and Q4 quality profiles |
| Integrated CLI/server | `redlite run` and `redlite serve` |
| Model-specific memory behavior | Qwen3-Next recurrent/hybrid-aware conservative planner |
| Reproducible performance work | pinned engine commits + benchmark protocol |

## Why Qwen3-Next instead of shrinking DeepSeek V4

Qwen3-Next-80B-A3B already has the desired sparse shape: 80B total, ~3B active,
512 experts and top-10 routing. Reducing DeepSeek V4 itself would require pruning or
retraining weights and validating the altered router/model quality. Using an existing
80B sparse checkpoint preserves an upstream-trained model while solving the hardware
problem at the runtime layer.

## Why v0.2 still uses two proven engines

Writing a new Qwen3-Next Gated DeltaNet + full-attention + MoE Metal runtime from
scratch is possible, but calling it complete before numerical comparisons and real
Mac testing would be irresponsible. v0.2 therefore owns the Apple-specific policy,
UX and reproducibility layer while using pinned, already-Qwen3-Next-capable kernels.

The architectural endpoint remains a native Red Metal expert-streaming backend, but
that should only replace the current engines after reference-logit and long-run tests
pass on actual Apple hardware.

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
