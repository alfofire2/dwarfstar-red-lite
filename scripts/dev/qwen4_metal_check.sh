#!/usr/bin/env bash
# dev86: the Qwen4 Metal decode and batched prefill (redmetal_qwen4.m) against the CPU reference, on a real model file.
#   scripts/dev/qwen4_metal_check.sh MODEL [--long]   (REDLITE_QWEN4_PLE=FILE: the n-gram table, when part 2 is not on
#                                                disk; REDLITE_QWEN4_CACHE_MIB=N: the expert cache, default 4096)
# Five parity runs (token by token; prefill in chunks of 16, of 5, of 24, in one chunk of 512, each then decoding)
# and one chat answer written twice, by the CPU reference and by Metal: the text must be the same. With a cache of
# 17408 MiB or more, also the MTP verify against single steps (bit for bit, depth 1 and 2) and the chat answer with
# --mtp and --mtp --mtp-depth 2 (with --long also the depth-2 verify over the 2545 ids, past the indexer's 2048).
# --long adds two runs on tests/fixtures/qwen4_long_ids.txt (2545 ids of docs/REDLITE_DEV20_BATCHED_PREFILL.md at
# 9c84a5e, tokenized with --no-special): its first 600 ids then 8 decoded (decode attention over 600 positions), and all
# of them then 6 decoded (the block choice drops blocks from position 2051 on). The CPU reference makes the second one
# take about 20 minutes on the M4 Max. dev87: the 2545 ids twice more, in chunks of 1000 (the third chunk crosses position
# 2051 and is split) and of 2048 (the server's default), about 20 minutes each.
# dev88: with RL_QWEN4_GROW=N in the environment (the state grows in steps of N positions) the run fails when nothing grew
# (1024 with --long).
# These are Red Lite's own Metal kernels on a real model. On the M4 Max under macOS 27.0.1 such runs have panicked the
# GPU driver (IOGPUFamily): run it with no other GPU work and nothing unsaved.
# Needs: bash scripts/build_qwen4.sh
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MODEL="${1:?usage: qwen4_metal_check.sh MODEL}"
BIN="$ROOT/.deps/redmetal/redlite-qwen4"
OUT="$ROOT/.deps/regress-qwen4"
CACHE="${REDLITE_QWEN4_CACHE_MIB:-4096}"
THREADS="${REDLITE_QWEN4_THREADS:-12}"
DOC="$(cut -d, -f1-24 "$ROOT/tests/fixtures/qwen4_parity_ids.txt")"
CHAT="$(cat "$ROOT/tests/fixtures/qwen4_parity_chat_ids.txt")"
PROMPT="Name the three primary colors of light, one per line."
mkdir -p "$OUT"
PLE=()
if [[ -n "${REDLITE_QWEN4_PLE:-}" ]]; then PLE=(--ple "$REDLITE_QWEN4_PLE"); fi
fail=0
GROW="${RL_QWEN4_GROW:-0}"; grown=0   # dev88: with a small step the state must grow somewhere in the run
if (( GROW > 0 )); then export RL_QWEN4_GROW_LOG=1; fi
# the line can start in the middle of another: stdout, buffered, goes to the same file
count_grows() { if (( GROW > 0 )); then grown=$(( grown + $(grep -c '\[redlite-qwen4\] state grown' "$1") )); fi; }

parity() {   # name, ids, extra arguments
  local name="$1" ids="$2"; shift 2
  "$BIN" metal-parity "$MODEL" --tokens "$ids" --cache-mib "$CACHE" --threads "$THREADS" ${PLE[@]+"${PLE[@]}"} "$@" > "$OUT/$name.log" 2>&1
  local rc=$? line
  count_grows "$OUT/$name.log"
  line="$(grep '^metal-parity:' "$OUT/$name.log" | tail -1)"
  echo "qwen4.$name: ${line:-no result (exit $rc): $(tail -1 "$OUT/$name.log")}"
  grep -E '^(ms per token|expert cache)' "$OUT/$name.log" | sed 's/^/  /'
  [[ $rc -eq 0 && "$line" == "metal-parity: OK"* ]] || fail=1
}

parity metal_decode_24 "$DOC"
parity metal_prefill_16 "$CHAT" --batch 16 --max-tokens 4
parity metal_prefill_5 "$DOC" --batch 5 --max-tokens 4   # five chunks, the last one short: state and expert slabs across chunks
parity metal_prefill_24 "$CHAT" --batch 24 --max-tokens 4   # dev87: chunks of 20 to 31 tokens on the dequant + MPS path
parity metal_prefill_512 "$CHAT" --batch 512 --max-tokens 8
if [[ "${2:-}" == "--long" ]]; then
  LONG="$(cat "$ROOT/tests/fixtures/qwen4_long_ids.txt")"
  parity metal_long_600 "$(cut -d, -f1-600 <<< "$LONG")" --batch 512 --max-tokens 8
  parity metal_long_2545 "$LONG" --batch 512 --max-tokens 6
  parity metal_long_2545_b1000 "$LONG" --batch 1000 --max-tokens 6   # dev87: the third chunk crosses the indexer's top-k and is split
  parity metal_long_2545_b2048 "$LONG" --batch 2048 --max-tokens 6    # dev87: the default chunk of the server
fi

gen() {   # name, extra arguments: the answer on stdout, the run's own numbers in the log
  "$BIN" generate "$MODEL" --prompt "$PROMPT" --chat --max-tokens 32 --threads "$THREADS" ${PLE[@]+"${PLE[@]}"} "${@:2}" \
    > "$OUT/$1.txt" 2> "$OUT/$1.err" || { echo "qwen4.$1: generate failed: $(tail -1 "$OUT/$1.err")"; fail=1; }
  count_grows "$OUT/$1.err"
  sed 's/^/  /' "$OUT/$1.err"
}
gen gen_cpu
gen gen_metal --metal --batch 512 --cache-mib "$CACHE"
if [[ -s "$OUT/gen_cpu.txt" ]] && cmp -s "$OUT/gen_cpu.txt" "$OUT/gen_metal.txt"; then
  echo "qwen4.metal_greedy_chat: OK (the same text as the CPU reference: $(tr '\n' ' ' < "$OUT/gen_metal.txt"))"
else
  echo "qwen4.metal_greedy_chat: DIFFERENT"; echo "  CPU   $(tr '\n' ' ' < "$OUT/gen_cpu.txt")"; echo "  Metal $(tr '\n' ' ' < "$OUT/gen_metal.txt")"; fail=1
fi

# The MTP verify and speculation (stage C) need every expert resident, the MTP block's too: with a cache of 17408 MiB
# or more they run at REDLITE_QWEN4_MTP_CACHE_MIB (default 18432; ISTA IQ3_S needs 10496 slots).
if (( CACHE >= 17408 )); then
  MTP_CACHE="${REDLITE_QWEN4_MTP_CACHE_MIB:-18432}"
  verify() {   # name, ids, depth
    "$BIN" metal-parity "$MODEL" --tokens "$2" --verify --mtp-depth "$3" --cache-mib "$MTP_CACHE" --threads "$THREADS" ${PLE[@]+"${PLE[@]}"} > "$OUT/$1.log" 2>&1
    local rc=$? line
    count_grows "$OUT/$1.log"
    line="$(grep '^MTP verify' "$OUT/$1.log" | tail -1)"
    echo "qwen4.$1: ${line:-no result (exit $rc): $(tail -1 "$OUT/$1.log")}"
    [[ $rc -eq 0 && "$line" == *": OK:"* ]] || fail=1
  }
  verify metal_verify "$CHAT" 1
  verify metal_verify_d2 "$CHAT" 2
  if [[ "${2:-}" == "--long" ]]; then verify metal_verify_d2_2545 "$LONG" 2; fi
  gen gen_metal_mtp --metal --batch 512 --cache-mib "$MTP_CACHE" --mtp
  if [[ -s "$OUT/gen_metal.txt" ]] && cmp -s "$OUT/gen_metal.txt" "$OUT/gen_metal_mtp.txt"; then
    echo "qwen4.metal_mtp_greedy: OK (--mtp writes the same text as the Metal decode)"
  else
    echo "qwen4.metal_mtp_greedy: DIFFERENT"; echo "  Metal       $(tr '\n' ' ' < "$OUT/gen_metal.txt")"; echo "  Metal --mtp $(tr '\n' ' ' < "$OUT/gen_metal_mtp.txt")"; fail=1
  fi
  gen gen_metal_mtp2 --metal --batch 512 --cache-mib "$MTP_CACHE" --mtp --mtp-depth 2
  if [[ -s "$OUT/gen_metal.txt" ]] && cmp -s "$OUT/gen_metal.txt" "$OUT/gen_metal_mtp2.txt"; then
    echo "qwen4.metal_mtp2_greedy: OK (--mtp --mtp-depth 2 writes the same text as the Metal decode)"
  else
    echo "qwen4.metal_mtp2_greedy: DIFFERENT"; echo "  Metal         $(tr '\n' ' ' < "$OUT/gen_metal.txt")"; echo "  Metal depth 2 $(tr '\n' ' ' < "$OUT/gen_metal_mtp2.txt")"; fail=1
  fi
fi
if (( GROW > 0 )); then
  if (( grown > 0 )); then echo "qwen4.state_grow: OK ($grown grows at RL_QWEN4_GROW=$GROW)"
  else echo "qwen4.state_grow: NONE (nothing grew at RL_QWEN4_GROW=$GROW: use --long or a smaller step)"; fail=1; fi
fi
exit $fail
