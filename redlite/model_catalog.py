from dataclasses import dataclass

@dataclass(frozen=True)
class ModelVariant:
    key: str
    repo: str
    filename: str
    nominal_gb: float
    quality: str
    recommended_mode: str
    extra_files: tuple[str, ...] = ()   # dev86: the other files of a split GGUF, downloaded with it
    subdir: str = ""                    # dev86: folder under the models directory (may be nested: qwen4/ISTA-IQ3_S)

MODEL_ID = "qwen3-next-80b-a3b-instruct"

VARIANTS = {
    "iq2_xxs": ModelVariant(
        key="iq2_xxs",
        repo="bartowski/Qwen_Qwen3-Next-80B-A3B-Instruct-GGUF",
        filename="Qwen_Qwen3-Next-80B-A3B-Instruct-IQ2_XXS.gguf",
        nominal_gb=19.30,
        quality="very-low",
        recommended_mode="metal-resident",
    ),
    # dev54: same size and tensor types as iq2_xxs, IQ2_XS experts on layers 37-47 (perplexity 16.370 -> 16.216)
    "redlite_e3": ModelVariant(
        key="redlite_e3",
        repo="alfodaniello/Qwen3-Next-80B-A3B-Instruct-RedLite-GGUF",
        filename="Qwen3-Next-80B-A3B-Instruct-RedLite-E3.gguf",
        nominal_gb=19.30,
        quality="very-low",
        recommended_mode="metal-resident",
    ),
    # dev58: dense projections Q4_K instead of IQ2_XXS, IQ2_XS experts on layers 40-47 (perplexity 16.216 -> 15.379)
    "redlite_f2": ModelVariant(
        key="redlite_f2",
        repo="alfodaniello/Qwen3-Next-80B-A3B-Instruct-RedLite-GGUF",
        filename="Qwen3-Next-80B-A3B-Instruct-RedLite-F2.gguf",
        nominal_gb=19.32,
        quality="very-low",
        recommended_mode="metal-resident",
    ),
    # dev64: IQ3_XXS with IQ3_S experts (ffn_down on every layer, gate/up on 24-47): perplexity 14.292 -> 14.199 (text),
    # 1.975 -> 1.948 (code), same decode speed with MTP on the M4 Max; an option for 48 GiB Macs (long prompts swap)
    "redlite_g2": ModelVariant(
        key="redlite_g2",
        repo="alfodaniello/Qwen3-Next-80B-A3B-Instruct-RedLite-GGUF",
        filename="Qwen3-Next-80B-A3B-Instruct-RedLite-G2.gguf",
        nominal_gb=33.54,
        quality="medium",
        recommended_mode="native-full-residency",
    ),
    "iq2_xs": ModelVariant(
        key="iq2_xs",
        repo="bartowski/Qwen_Qwen3-Next-80B-A3B-Instruct-GGUF",
        filename="Qwen_Qwen3-Next-80B-A3B-Instruct-IQ2_XS.gguf",
        nominal_gb=22.22,
        quality="low",
        recommended_mode="ssd-cpu",
    ),
    "iq2_s": ModelVariant(
        key="iq2_s",
        repo="bartowski/Qwen_Qwen3-Next-80B-A3B-Instruct-GGUF",
        filename="Qwen_Qwen3-Next-80B-A3B-Instruct-IQ2_S.gguf",
        nominal_gb=23.37,
        quality="low",
        recommended_mode="ssd-cpu",
    ),
    "iq3_xxs": ModelVariant(
        key="iq3_xxs",
        repo="bartowski/Qwen_Qwen3-Next-80B-A3B-Instruct-GGUF",
        filename="Qwen_Qwen3-Next-80B-A3B-Instruct-IQ3_XXS.gguf",
        nominal_gb=31.73,
        quality="medium",
        recommended_mode="native-full-residency",   # dev31: >= 40 GiB Macs
    ),
    # dev42: Qwen3-Coder-Next has the Qwen3-Next-80B-A3B architecture (rope_theta 5e6 instead of 1e7, read from the GGUF)
    "coder_iq2_xxs": ModelVariant(
        key="coder_iq2_xxs",
        repo="bartowski/Qwen_Qwen3-Coder-Next-GGUF",
        filename="Qwen_Qwen3-Coder-Next-IQ2_XXS.gguf",
        nominal_gb=19.30,
        quality="very-low",
        recommended_mode="native-bounded-cache",
    ),
    # dev63: F2's recipe on Qwen3-Coder-Next: code perplexity -3.3 %, agent repo suite 12/12 on both Macs
    # (Bartowski's IQ2_XXS 7/12 on the M4 Pro, 10/12 on the M4 Max)
    "redlite_coder_cf2": ModelVariant(
        key="redlite_coder_cf2",
        repo="alfodaniello/Qwen3-Coder-Next-RedLite-GGUF",
        filename="Qwen3-Coder-Next-RedLite-CF2.gguf",
        nominal_gb=19.32,
        quality="very-low",
        recommended_mode="native-full-residency",
    ),
    # dev85: G2's recipe on Qwen3-Coder-Next for 48 GiB Macs: Aider polyglot 59.8 % (pass@2, 127 exercises, M4 Max)
    # against 49.6 % for Bartowski's IQ3_XXS and 25.2 % for CF2; code perplexity 1.870 / 1.917 / 2.537
    "redlite_coder_cg2": ModelVariant(
        key="redlite_coder_cg2",
        repo="alfodaniello/Qwen3-Coder-Next-RedLite-GGUF",
        filename="Qwen3-Coder-Next-RedLite-CG2.gguf",
        nominal_gb=33.54,
        quality="medium",
        recommended_mode="native-full-residency",
    ),
    "coder_iq3_xxs": ModelVariant(
        key="coder_iq3_xxs",
        repo="bartowski/Qwen_Qwen3-Coder-Next-GGUF",
        filename="Qwen_Qwen3-Coder-Next-IQ3_XXS.gguf",
        nominal_gb=31.73,
        quality="medium",
        recommended_mode="native-full-residency",
    ),
    "q4_k_m": ModelVariant(
        key="q4_k_m",
        repo="Qwen/Qwen3-Next-80B-A3B-Instruct-GGUF",
        filename="Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf",
        nominal_gb=48.40,
        quality="recommended-quality",
        recommended_mode="ssd-cpu",
    ),
}

# dev45: the Qwen3-Next MTP block alone (for redlite-generate --mtp; not a model by itself)
VARIANTS["mtp_q8_0"] = ModelVariant(
    key="mtp_q8_0",
    repo="a4lg/Qwen3-Next-80B-A3B-Instruct-MTP-ONLY-GGUF",
    filename="Qwen3-Next-80B-A3B-Instruct-MTP-ONLY-Q8_0.gguf",
    nominal_gb=2.42,
    quality="draft-head",
    recommended_mode="native-mtp",
)

# dev86: Qwen4-35B-A3B (Unsloth dynamic quants; part 2 of each split is the n-gram table, read from the SSD),
# served by `redlite serve --qwen4` through the llama.cpp of scripts/bootstrap_qwen4.sh. Sizes are both parts.
_QWEN4_REPO = "unsloth/Qwen4-35B-A3B-GGUF"


def _qwen4(key: str, quant: str, gb: float, quality: str) -> ModelVariant:
    stem = f"{quant}/Qwen4-35B-A3B-{quant}"
    return ModelVariant(key=key, repo=_QWEN4_REPO, filename=f"{stem}-00001-of-00002.gguf", nominal_gb=gb,
                        quality=quality, recommended_mode="llama-qwen4",
                        extra_files=(f"{stem}-00002-of-00002.gguf",), subdir="qwen4")


VARIANTS["qwen4_q4"] = _qwen4("qwen4_q4", "UD-Q4_K_XL", 36.24, "high")
VARIANTS["qwen4_q6"] = _qwen4("qwen4_q6", "UD-Q6_K_XL", 52.21, "very-high")
VARIANTS["qwen4_iq3"] = _qwen4("qwen4_iq3", "UD-IQ3_XXS", 28.74, "medium")
VARIANTS["qwen4_mtp"] = ModelVariant(
    key="qwen4_mtp", repo=_QWEN4_REPO, filename="MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", nominal_gb=2.01,
    quality="draft-head", recommended_mode="llama-qwen4", subdir="qwen4")


# dev86: builds downloaded without their own part 2 (a 41 GB BF16 n-gram table): `redlite serve --qwen4` lends them
# another build's table (planner.qwen4_table), e.g. the one of qwen4_table below. Sizes are part 1 only.
# Root-level files get a folder of their own under qwen4/, so that every build sits in one folder.
def _qwen4_part1(key: str, repo: str, filename: str, gb: float, quality: str, folder: str) -> ModelVariant:
    return ModelVariant(key=key, repo=repo, filename=filename, nominal_gb=gb, quality=quality,
                        recommended_mode="llama-qwen4", subdir=f"qwen4/{folder}")


VARIANTS["qwen4_ista_iq3s"] = _qwen4_part1(
    "qwen4_ista_iq3s", "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
    16.61, "medium", "ISTA-IQ3_S")
VARIANTS["qwen4_ista_iq3xxs"] = _qwen4_part1(
    "qwen4_ista_iq3xxs", "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
    15.54, "medium", "ISTA-IQ3_XXS")
VARIANTS["qwen4_swift_ista_iq3s"] = _qwen4_part1(
    "qwen4_swift_ista_iq3s", "ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF",
    "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf", 16.61, "medium", "SWIFT-ISTA-IQ3_S")
VARIANTS["qwen4_swift_q4"] = _qwen4_part1(
    "qwen4_swift_q4", "ukisai/Swift-Qwen4-35B-A3B-GGUF", "Q4_K_XL/Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf",
    24.72, "high", "SWIFT-Q4_K_XL")
# the n-gram table alone (UD-Q4_K_XL's part 2, IQ4_NL): lands where qwen4_q4 puts it
VARIANTS["qwen4_table"] = ModelVariant(
    key="qwen4_table", repo=_QWEN4_REPO, filename="UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
    nominal_gb=11.52, quality="ngram-table", recommended_mode="llama-qwen4", subdir="qwen4")

ALIASES = {
    "qwen4": "qwen4_q4",
    "qwen4-48gb": "qwen4_q4",
    "qwen4-24gb": "qwen4_iq3",
    "qwen4-q6": "qwen4_q6",
    "qwen4-mtp": "qwen4_mtp",
    "qwen4-ista-iq3s": "qwen4_ista_iq3s",
    "qwen4-ista-iq3xxs": "qwen4_ista_iq3xxs",
    "qwen4-swift-iq3s": "qwen4_swift_ista_iq3s",
    "qwen4-swift-q4": "qwen4_swift_q4",
    "qwen4-table": "qwen4_table",
    "24gb": "redlite_f2",
    "f2": "redlite_f2",
    "e3": "redlite_e3",
    "bartowski-24gb": "iq2_xxs",
    "small": "iq2_xxs",
    "balanced": "iq2_xs",
    "quality": "q4_k_m",
    "q4": "q4_k_m",
    "48gb": "iq3_xxs",
    "48gb-g2": "redlite_g2",
    "g2": "redlite_g2",
    "coder": "redlite_coder_cf2",
    "coder-24gb": "redlite_coder_cf2",
    "cf2": "redlite_coder_cf2",
    "bartowski-coder": "coder_iq2_xxs",
    "coder-48gb": "redlite_coder_cg2",
    "cg2": "redlite_coder_cg2",
    "bartowski-coder-48gb": "coder_iq3_xxs",
    "mtp": "mtp_q8_0",
}

def resolve_variant(name: str) -> ModelVariant:
    key = ALIASES.get(name.lower(), name.lower())
    if key not in VARIANTS:
        choices = ", ".join(sorted(set(VARIANTS) | set(ALIASES)))
        raise ValueError(f"Unknown variant '{name}'. Choices: {choices}")
    return VARIANTS[key]
