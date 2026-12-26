#!/bin/bash
# dev88: one full agent run: the ten xhard tasks, `redlite delegate` as the worker, against a server this script starts.
#
#   $GPU scripts/dev/xhard_run.sh native|llama RUN [redlite serve args...]
#
# Writes under REDLITE_EVAL_OUT (default .deps/eval): xhard_TAG.json (read by xhard_report.py), xhard_TAG.server.log,
# xhard_TAG.gpu.jsonl (scripts/dev/gpu_clamp.sh before and after the run; a GPU held back before it stops the run,
# exit 2, unless REDLITE_ANY_GPU=1) and transcripts/xhard_TAG/. Also REDLITE_EVAL_BUILD (ISTA-IQ3_S), REDLITE_EVAL_NAME, REDLITE_EVAL_PORT (8091),
# REDLITE_EVAL_TASKS (all). Stop a run with `kill PID`, the pid of the start line. Exit: agent_eval.py's code (69: the
# server stopped answering), 2 usage, busy port, existing result or a held-back GPU, 1 no server, 130 stopped by a signal.
set -o pipefail

usage() { echo "usage: scripts/dev/xhard_run.sh native|llama RUN [redlite serve args...]" >&2; exit 2; }
engine=$1; run=$2
case "$engine" in native|llama) ;; *) usage ;; esac
case "$run" in ''|0*|*[!0-9]*) usage ;; esac
shift 2

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${REDLITE_EVAL_OUT:-$ROOT/.deps/eval}
BUILD=${REDLITE_EVAL_BUILD:-ISTA-IQ3_S}
NAME=${REDLITE_EVAL_NAME:-$(basename "$BUILD" .gguf)}
PORT=${REDLITE_EVAL_PORT:-8091}
commit=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null) || commit=unknown
TAG=$NAME-$engine-${commit}_high_delegate_r$run
json=$OUT/xhard_$TAG.json
log=$OUT/xhard_$TAG.server.log

if curl -s -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then echo "port $PORT already answers: not starting"; exit 2; fi
if [ -e "$json" ]; then echo "$json exists: not overwriting"; exit 2; fi

energy=$ROOT/.deps/redmetal/redlite-energy
if [ ! -x "$energy" ]; then
  mkdir -p "$ROOT/.deps/redmetal"
  cc -O2 -o "$energy" "$ROOT/scripts/dev/energy.c" -framework CoreFoundation -lIOReport || exit 1
fi
# a worktree has no models and no .deps of its own
if [ -n "${REDLITE_MAIN:-}" ]; then
  export REDLITE_MODELS=${REDLITE_MODELS:-$REDLITE_MAIN/models}
  [ -x "$ROOT/.deps/llama.cpp-qwen4/build/bin/llama-server" ] ||
    export REDLITE_QWEN4_LLAMA_SERVER=$REDLITE_MAIN/.deps/llama.cpp-qwen4/build/bin/llama-server
fi

# llama: --metrics (the token counts) goes into the caller's --engine-args, which stay in "$@" (rotated with a while
# loop: BSD `seq 1 0` is not empty)
if [ "$engine" = llama ]; then
  n=$#; seen=
  while [ "$n" -gt 0 ]; do
    a=$1; shift; set -- "$@" "$a"; n=$((n - 1))
    if [ "$a" = --engine-args ]; then set -- "$@" --metrics; seen=1; fi
  done
  [ -n "$seen" ] || set -- "$@" --engine-args --metrics
fi
native=; [ "$engine" = native ] && native=--native

line() {   # line start|end [rc]
  b=$(pmset -g batt 2>/dev/null | grep -o '[0-9]*%' | head -1)
  w=$(pmset -g ac 2>/dev/null | grep -i wattage | tr -d ' ')
  echo "== xhard $TAG $1 $(date '+%Y-%m-%d %H:%M:%S') battery ${b:-?} charger ${w:-?} commit $commit pid $$${2:+ rc $2}"
}

srv=; ev=; started=
stop() {   # only what this script started: the evaluator, the launcher and the launcher's children (the engine)
  trap '' INT TERM   # a second signal must not end the script before the engine is gone
  if [ -n "$ev" ]; then kill "$ev" 2>/dev/null; wait "$ev" 2>/dev/null; ev=; fi
  [ -n "$srv" ] || return 0
  kids=$(pgrep -P "$srv" 2>/dev/null)
  kill $kids "$srv" 2>/dev/null
  wait "$srv" 2>/dev/null
  alive=
  for i in $(seq 1 60); do
    alive=; for p in $kids; do kill -0 "$p" 2>/dev/null && alive=1; done
    [ -n "$alive" ] || break
    sleep 1
  done
  [ -z "$alive" ] || kill -9 $kids 2>/dev/null
  srv=
}
finish() { rc=$?; stop; [ -z "$started" ] || line end "$rc"; }   # the end line also after a signal or no server
trap finish EXIT
trap 'exit 130' INT TERM

mkdir -p "$OUT" || exit 1
# a run on a GPU that macOS's thermal manager holds back is not a measurement (2026-12-25, docs/WHAT_DID_NOT_WORK.md)
gpu=$OUT/xhard_$TAG.gpu.jsonl
"$ROOT/scripts/dev/gpu_clamp.sh" 8 --json > "$gpu" 2>/dev/null
if [ $? = 1 ] && [ -z "${REDLITE_ANY_GPU:-}" ]; then
  echo "the GPU is held back, not starting (REDLITE_ANY_GPU=1 runs anyway): $(cat "$gpu")"; exit 2
fi
[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=no 2>/dev/null)" ] || echo "warning: the checkout has changes"
line start; started=1
"$ROOT/bin/redlite" serve --qwen4 "$BUILD" --port "$PORT" --context 131072 $native "$@" >> "$log" 2>&1 &   # appended: an earlier try's log says why it lost its server
srv=$!
ok=
end=$((SECONDS + 600))
while [ "$SECONDS" -lt "$end" ]; do
  curl -s -m 2 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok"' && { ok=1; break; }
  kill -0 "$srv" 2>/dev/null || break
  sleep 1
done
[ -n "$ok" ] || { echo "server did not start"; tail -5 "$log"; exit 1; }

# in the background, then `wait`: bash runs a trap only after a foreground child returns, up to an hour from now
python3 "$ROOT/scripts/dev/agent_eval.py" --qwen4 --suite xhard --thinking high --driver delegate --port "$PORT" \
  --context 131072 --timeout 1200 --energy "$energy" --server-log "$log" --json "$json" \
  --keep "$OUT/transcripts/xhard_$TAG" ${REDLITE_EVAL_TASKS:+--tasks "$REDLITE_EVAL_TASKS"} &
ev=$!
wait "$ev"; rc=$?; ev=
"$ROOT/scripts/dev/gpu_clamp.sh" 8 --json >> "$gpu" 2>/dev/null   # and after: a run can lose the GPU on the way
exit $rc
