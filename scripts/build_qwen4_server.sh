#!/usr/bin/env bash
# dev86: redlite-qwen4-server, the OpenAI-compatible HTTP server (redlite_native_server.c) on the native Qwen4 runtime's
# Metal backend (macOS only). Its protocol is tested model-free through redlite-server-fake --tool-format qwen4
# (tests/test_native_server_qwen4.py); the real-model checks are scripts/dev/qwen4_server_check.py.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${REDLITE_BUILD_OUT:-$ROOT/.deps/redmetal}"
mkdir -p "$OUT"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "build_qwen4_server.sh: skipped (the Qwen4 Metal backend needs macOS)"
  exit 0
fi

# shellcheck source=scripts/qwen4_metal_sources.sh
source "$ROOT/scripts/qwen4_metal_sources.sh"
xcrun --sdk "${REDLITE_SDK:-macosx}" clang "${QWEN4_METAL_FLAGS[@]}" -mcpu="${REDLITE_MCPU:-native}" \
  -DREDLITE_VERSION="\"$(cat "$ROOT/VERSION")\"" \
  "$ROOT/native/redlite_native_qwen4_server_cli.c" "$ROOT/native/redlite_native_server.c" "$ROOT/native/redlite_native_sampler.c" \
  "${QWEN4_METAL_SOURCES[@]}" "${QWEN4_METAL_LIBS[@]}" -o "$OUT/redlite-qwen4-server"
"$OUT/redlite-qwen4-server" --help >/dev/null
echo "Built $OUT/redlite-qwen4-server"
