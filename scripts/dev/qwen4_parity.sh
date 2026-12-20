#!/usr/bin/env bash
# dev86: the Qwen4 CPU reference (redlite-qwen4) against llama.cpp at the Qwen4 pin, on a real model file.
#   scripts/dev/qwen4_parity.sh MODEL [--long]      (REDLITE_QWEN4_PLE=FILE: the n-gram table, when part 2 is not on disk)
# Default: 48 tokens of a document and 60 of a chat prompt with every activation, logits and router choice compared
# (and the MTP block at every position when the file carries it),
# and two 32-token greedy continuations.
# --long adds 2200 tokens (about 15 minutes of CPU), compared from token 2040: past 2048 positions the attention
# keeps the 512 best-scored blocks of 4 tokens instead of everything.
# Needs: scripts/bootstrap_qwen4.sh, then
#   REDLITE_LLAMA_DIR=.deps/llama.cpp-qwen4 REDLITE_REF_NAME=redlite-ref-llama-qwen4 bash scripts/dev/build_ref_llama.sh
#   bash scripts/build_qwen4.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MODEL="${1:?usage: qwen4_parity.sh MODEL [--long]}"
LONG="${2:-}"
BIN="$ROOT/.deps/redmetal"
OUT="$ROOT/.deps/regress-qwen4"
IDS="$(cat "$ROOT/tests/fixtures/qwen4_parity_ids.txt")"
THREADS="${REDLITE_QWEN4_THREADS:-12}"
mkdir -p "$OUT"
# REDLITE_QWEN4_PLE=FILE: the n-gram table when the build's own second part is not on disk (another build's part 2)
PLE=()
if [[ -n "${REDLITE_QWEN4_PLE:-}" ]]; then PLE=(--ple "$REDLITE_QWEN4_PLE"); export REDLITE_REF_SHARDS="$REDLITE_QWEN4_PLE"; fi

run() {   # name, token count, first compared token, [ids]
  local ids; ids="$(echo "${4:-$IDS}" | cut -d, -f1-"$2")"
  "$BIN/redlite-ref-llama-qwen4" "$MODEL" logits --tokens "$ids" --ctx $(( $2 + 64 )) --dump-from "$3" \
    --out "$OUT/$1.bin" --router-out "$OUT/$1.route" --sel-out "$OUT/$1.sel" >/dev/null 2>&1
  # dev86: the MTP block too, when the file carries it (the oracle's mtp dump; --mtp-eh-ref: llama.cpp's 4-column
  # eh_proj product is not float32-exact on Q4_K, docs/WHAT_DID_NOT_WORK.md, so the rest of the block starts from it)
  local mtp=()
  if "$BIN/redlite-ref-llama-qwen4" "$MODEL" mtp --tokens "$ids" --ctx $(( $2 + 64 )) --dump-from "$3" --out "$OUT/$1.mtp" >/dev/null 2>&1; then
    mtp=(--mtp-ref "$OUT/$1.mtp" --mtp-eh-ref)
  fi
  "$BIN/redlite-qwen4" parity "$MODEL" --tokens "$ids" --ref "$OUT/$1.bin" --ref-from "$3" --router-ref "$OUT/$1.route" --sel-ref "$OUT/$1.sel" \
    ${mtp[@]+"${mtp[@]}"} --context $(( $2 + 64 )) --threads "$THREADS" ${PLE[@]+"${PLE[@]}"} | tail -1
  rm -f "$OUT/$1.bin" "$OUT/$1.sel" "$OUT/$1.mtp"
}

echo "qwen4.cpu_logits_48:   $(run short 48 0)"
# a chat prompt of two turns with <|endoftext|> inserted at 20 and at 41-42: it cuts the n-gram embedding's window
echo "qwen4.cpu_logits_chat: $(run chat 60 0 "$(cat "$ROOT/tests/fixtures/qwen4_parity_chat_ids.txt")")"
# Greedy from prompts with no router near-tie. The document's token 16 has one at layer 10 (two experts at 0.0077730):
# llama.cpp's float32 and this double reference pick different experts there, so free-running greedy text from that
# prompt differs after a few tokens. The logits checks above follow llama.cpp's choice and count it.
greedy() {   # name, prompt ids
  local ref mine
  ref="$("$BIN/redlite-ref-llama-qwen4" "$MODEL" greedy --tokens "$2" --max 32 --ctx 128 2>/dev/null | grep '^generated:')"
  mine="$("$BIN/redlite-qwen4" greedy "$MODEL" --tokens "$2" --max-tokens 32 --threads "$THREADS" ${PLE[@]+"${PLE[@]}"} | grep '^generated:')"
  if [[ -n "$ref" && "$ref" == "$mine" ]]; then echo "$1 OK (32 tokens identical to llama.cpp)"; else echo "$1 DIFFERENT"; echo "  llama.cpp $ref"; echo "  native    $mine"; fi
}
greedy "qwen4.cpu_greedy_text:" "9419,11,1814,0,561,6511,314,9338,369"   # "Hello, world! The capital of France is"
greedy "qwen4.cpu_greedy_chat:" "$(cat "$ROOT/tests/fixtures/qwen4_parity_chat_ids.txt")"
if [[ "$LONG" == "--long" ]]; then echo "qwen4.cpu_logits_2200: $(run long 2200 2040)"; fi
