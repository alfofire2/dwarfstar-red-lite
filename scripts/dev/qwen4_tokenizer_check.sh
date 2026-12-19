#!/usr/bin/env bash
# dev86 (test plan H7): the native tokenizer (redlite-qwen4 tokenize) against llama.cpp at the Qwen4 pin, on a real
# Qwen4 GGUF. Both read the vocabulary only: no tensor is loaded, nothing runs on the GPU.
#   scripts/dev/qwen4_tokenizer_check.sh MODEL     (REDLITE_QWEN4_PLE=FILE as in qwen4_parity.sh: llama.cpp reads the
#                                                   metadata of every shard, so a build without its part 2 borrows one)
# Inputs: tests/fixtures/tokenizer_corpus.txt and tests/fixtures/qwen4_tokenizer_corpus.txt, one input per line.
#   1. every line with special-token parsing, 2. every line without, 3. every line as one user turn of the chat format
#   with thinking off: llama.cpp tokenizes what jinja2 renders from the GGUF's own tokenizer.chat_template
#   (scripts/dev/qwen4_chat_render.py), the native tool its fixed prefix (--chat). Skipped without python3 + jinja2.
# Fails on the first line that differs. Needs: scripts/bootstrap_qwen4.sh, bash scripts/build_qwen4.sh and
#   REDLITE_LLAMA_DIR=.deps/llama.cpp-qwen4 REDLITE_REF_NAME=redlite-ref-llama-qwen4 bash scripts/dev/build_ref_llama.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MODEL="${1:?usage: qwen4_tokenizer_check.sh MODEL}"
BIN="$ROOT/.deps/redmetal"
OUT="$ROOT/.deps/regress-qwen4"
mkdir -p "$OUT"
if [[ -n "${REDLITE_QWEN4_PLE:-}" ]]; then export REDLITE_REF_SHARDS="$REDLITE_QWEN4_PLE"; fi
CORPUS="$OUT/tokenizer.corpus.txt"
cat "$ROOT/tests/fixtures/tokenizer_corpus.txt" "$ROOT/tests/fixtures/qwen4_tokenizer_corpus.txt" >"$CORPUS"
LINES="$(wc -l <"$CORPUS" | tr -d ' ')"
SUMMARY=""

compare() {   # name, the oracle's input file, then the native tool's arguments
  local name="$1" ref_in="$2"; shift 2
  local ref="$OUT/tokenizer.$name.ref.txt" nat="$OUT/tokenizer.$name.native.txt"
  "$BIN/redlite-ref-llama-qwen4" "$MODEL" tokenize --file "$ref_in" ${NO_SPECIAL:+--no-special} >"$ref" 2>"$OUT/tokenizer.$name.ref.log" ||
    { echo "qwen4 tokenizer check: FAILED ($name: the oracle did not run, see $OUT/tokenizer.$name.ref.log)"; exit 1; }
  "$BIN/redlite-qwen4" tokenize "$MODEL" "$@" ${NO_SPECIAL:+--no-special} >"$nat" ||
    { echo "qwen4 tokenizer check: FAILED ($name: redlite-qwen4 tokenize did not run)"; exit 1; }
  local n_ref n_nat bad tokens
  n_ref="$(wc -l <"$ref" | tr -d ' ')"; n_nat="$(wc -l <"$nat" | tr -d ' ')"
  bad="$(awk 'NR == FNR { a[FNR] = $0; next } a[FNR] != $0 { print FNR; exit }' "$ref" "$nat")"
  if [[ -n "$bad" ]]; then
    echo "qwen4 tokenizer check: FAILED ($name: line $bad differs)"
    echo "  input : $(sed -n "${bad}p" "$CORPUS")"
    echo "  llama : $(sed -n "${bad}p" "$ref")"
    echo "  native: $(sed -n "${bad}p" "$nat")"
    exit 1
  fi
  if [[ "$n_ref" != "$LINES" || "$n_nat" != "$LINES" ]]; then
    echo "qwen4 tokenizer check: FAILED ($name: $LINES inputs, llama.cpp printed $n_ref lines, native $n_nat)"; exit 1
  fi
  tokens="$(tr ',' '\n' <"$ref" | grep -c .)"
  echo "PASS  $name: $LINES lines, $tokens tokens identical"
  SUMMARY="$SUMMARY$name $LINES lines / $tokens tokens; "
}

NO_SPECIAL="" compare special "$CORPUS" --file "$CORPUS"
NO_SPECIAL=1 compare no_special "$CORPUS" --file "$CORPUS"
if python3 -c 'import jinja2' 2>/dev/null; then
  python3 "$ROOT/scripts/dev/qwen4_chat_render.py" "$MODEL" "$CORPUS" >"$OUT/tokenizer.chat.rendered.txt"
  NO_SPECIAL="" compare chat "$OUT/tokenizer.chat.rendered.txt" --file "$CORPUS" --chat
else
  echo "SKIP  chat: python3 with jinja2 is not installed"
  SUMMARY="${SUMMARY}chat format not checked (no jinja2); "
fi
echo "qwen4 tokenizer check: OK (${SUMMARY}$(basename "$MODEL") vs llama.cpp at the Qwen4 pin)"
