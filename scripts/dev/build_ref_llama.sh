#!/usr/bin/env bash
# Development-only: build the pinned-llama.cpp reference oracle (not part of `make native`).
# dev86, the Qwen4 oracle: REDLITE_LLAMA_DIR=.deps/llama.cpp-qwen4 REDLITE_REF_NAME=redlite-ref-llama-qwen4
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LLAMA="${REDLITE_LLAMA_DIR:-$ROOT/.deps/llama.cpp}"   # a bootstrapped checkout outside .deps can be shared (CI runner)
BIN="$LLAMA/build/bin"
OUT="$ROOT/.deps/redmetal"
mkdir -p "$OUT"
if [[ ! -f "$BIN/libllama.dylib" ]]; then
  echo "pinned llama.cpp build not found at $BIN (run: redlite bootstrap, or set REDLITE_LLAMA_DIR)" >&2
  exit 2
fi
# dev86: the MTP dump needs the batch API of the Qwen4 pin
DEFS=()
if grep -q llama_batch_ext_set_embd_state "$LLAMA/include/llama.h"; then DEFS=(-DREDLITE_REF_MTP); fi
xcrun --sdk "${REDLITE_SDK:-macosx}" clang++ -std=c++17 -O2 \
  ${DEFS[@]+"${DEFS[@]}"} \
  -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
  "$ROOT/scripts/dev/ref_llama/redlite_ref_llama.cpp" \
  -L"$BIN" -lllama -lggml -lggml-base \
  -Wl,-rpath,"$BIN" \
  -o "$OUT/${REDLITE_REF_NAME:-redlite-ref-llama}"
echo "Built $OUT/${REDLITE_REF_NAME:-redlite-ref-llama}"
