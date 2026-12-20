#!/bin/bash
# dev86: the llama.cpp that serves Qwen4-35B-A3B for `redlite serve --qwen4`. The pinned oracle of
# bootstrap_macos.sh predates the qwen4exp architecture and stays the reference for Qwen3-Next.
set -euo pipefail

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
DIR="$ROOT/.deps/llama.cpp-qwen4"
JOBS="${REDLITE_JOBS:-$(sysctl -n hw.logicalcpu 2>/dev/null || echo 4)}"
REPO="https://github.com/ggml-org/llama.cpp.git"
PIN="3a4d30417d94d6856b60ea3fcf9d4817dd512c58"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "error: DwarfStar Red Lite supports Apple Silicon macOS only." >&2
  exit 2
fi
for tool in git cmake clang; do
  command -v "$tool" >/dev/null || { echo "error: missing $tool" >&2; exit 2; }
done
[[ -d "$DIR/.git" ]] || git clone --filter=blob:none "$REPO" "$DIR"
git -C "$DIR" fetch --depth 1 origin "$PIN"
git -C "$DIR" checkout --detach "$PIN"
cmake -S "$DIR" -B "$DIR/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_ACCELERATE=ON -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_CURL=OFF
cmake --build "$DIR/build" --target llama-server -j "$JOBS"
echo "built $DIR/build/bin/llama-server (llama.cpp @ $PIN)"
