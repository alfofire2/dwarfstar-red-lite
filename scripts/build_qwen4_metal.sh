#!/usr/bin/env bash
# dev86 stage 3b: the Qwen4 Metal backend's model-free parity test (CPU reference vs Metal on a synthetic qwen4exp GGUF).
# The backend itself is linked into redlite-qwen4 by scripts/build_qwen4.sh (`redlite-qwen4 metal-parity`).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${REDLITE_BUILD_OUT:-$ROOT/.deps/redmetal}"
mkdir -p "$OUT"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "build_qwen4_metal.sh: skipped (the Qwen4 Metal backend needs macOS)"
  exit 0
fi

# shellcheck source=scripts/qwen4_metal_sources.sh
source "$ROOT/scripts/qwen4_metal_sources.sh"

xcrun --sdk "${REDLITE_SDK:-macosx}" clang "${QWEN4_METAL_FLAGS[@]}" -mcpu="${REDLITE_MCPU:-native}" \
  "$ROOT/native/redlite_native_qwen4_metal_test.c" "$ROOT/native/redlite_native_qwen4_fixture.c" "${QWEN4_METAL_SOURCES[@]}" \
  "${QWEN4_METAL_LIBS[@]}" -o "$OUT/redlite-qwen4-metal-test"
"$OUT/redlite-qwen4-metal-test"
# REDLITE_QWEN4_METAL_RUNS=default: only the run above. The hosted macOS job sets it on pull requests: a suite takes
# five minutes on GitHub's GPU and each run is two suites. A push to main and every local build run all three.
if [[ "${REDLITE_QWEN4_METAL_RUNS:-all}" == default ]]; then
  echo "redlite-qwen4-metal-test: SKIPPED the runs on the other kernels and at RL_QWEN4_GROW=8 (REDLITE_QWEN4_METAL_RUNS=default)"
else
  RL_QWEN4_STATE_SG=1 RL_QWEN4_ATTN_SPLIT=0 RL_QWEN4_IDX_MM=0 RL_QWEN4_IDX_M1=0 "$OUT/redlite-qwen4-metal-test"   # dev87: the whole suite on the one-row recurrence, without the chunk split and on the scalar block scores too
  RL_QWEN4_GROW=8 "$OUT/redlite-qwen4-metal-test"   # dev88: every check again with the state growing inside it
fi
echo "Built $OUT/redlite-qwen4-metal-test"
