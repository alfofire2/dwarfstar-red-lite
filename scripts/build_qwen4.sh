#!/usr/bin/env bash
# dev86: redlite-qwen4, the Qwen4-35B-A3B CPU reference (portable C) and, on macOS, its Metal backend
# (`redlite-qwen4 metal-parity`; scripts/build_qwen4_metal.sh builds the backend's model-free test). dev86: it links the
# server core for `tokenize --chat-json` (the chat requests rendered as redlite-qwen4-server renders them).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${REDLITE_BUILD_OUT:-$ROOT/.deps/redmetal}"
mkdir -p "$OUT"

SOURCES=(
  "$ROOT/native/redlite_native_qwen4_cli.c"
  "$ROOT/native/redlite_native_qwen4.c"
  "$ROOT/native/redlite_native_tokenizer.c"
  "$ROOT/native/redlite_native_gguf_dir.c"
  "$ROOT/native/redlite_native_quant_cpu.c"
  "$ROOT/native/redlite_native_iq3.c"
  "$ROOT/native/redlite_native_shared_exec.c"
  "$ROOT/native/redlite_native_iq2_xxs.c"
  "$ROOT/native/redlite_native_tables.c"
)
FIXTURE="$ROOT/native/redlite_native_qwen4_fixture.c"   # the synthetic model: the offline test, and the tool's selftest (tokenize, generate)
OFFLINE=("$ROOT/native/redlite_native_qwen4_offline_test.c" "$FIXTURE" "${SOURCES[@]:1}")
FLAGS=(-O3 -std=c11 -D_FILE_OFFSET_BITS=64 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Wpedantic -Wno-overlength-strings -I"$ROOT/native")

if [[ "$(uname -s)" == "Darwin" ]]; then
  # shellcheck source=scripts/qwen4_metal_sources.sh
  source "$ROOT/scripts/qwen4_metal_sources.sh"
  xcrun --sdk "${REDLITE_SDK:-macosx}" clang "${QWEN4_METAL_FLAGS[@]}" -mcpu="${REDLITE_MCPU:-native}" \
    "$ROOT/native/redlite_native_qwen4_cli.c" "$FIXTURE" "$ROOT/native/redlite_native_server.c" "${QWEN4_METAL_SOURCES[@]}" "${QWEN4_METAL_LIBS[@]}" -o "$OUT/redlite-qwen4"
  xcrun --sdk "${REDLITE_SDK:-macosx}" clang "${FLAGS[@]}" -mcpu="${REDLITE_MCPU:-native}" "${OFFLINE[@]}" -lm -lpthread -o "$OUT/redlite-qwen4-offline-test"
else
  "${CC:-cc}" "${FLAGS[@]}" "${SOURCES[@]}" "$FIXTURE" "$ROOT/native/redlite_native_server.c" -lm -lpthread -o "$OUT/redlite-qwen4"
  "${CC:-cc}" "${FLAGS[@]}" "${OFFLINE[@]}" -lm -lpthread -o "$OUT/redlite-qwen4-offline-test"
fi
"$OUT/redlite-qwen4" selftest
"$OUT/redlite-qwen4-offline-test"
