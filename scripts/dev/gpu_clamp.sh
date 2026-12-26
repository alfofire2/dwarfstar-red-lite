#!/bin/bash
# dev88: is the GPU held back by macOS's thermal or peak-power manager right now? Builds scripts/dev/gpu_clamp.m on
# demand and runs it; arguments and exit code are the tool's (0 full, 1 held back, 2 cannot tell).
#
#   scripts/dev/gpu_job.sh scripts/dev/gpu_clamp.sh [SECONDS] [--json]
#
# bench_m4.sh and xhard_run.sh call it first: a measurement on a held-back GPU is not a measurement
# (docs/WHAT_DID_NOT_WORK.md). REDLITE_ANY_GPU=1 makes them measure anyway.
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
bin=$ROOT/.deps/redmetal/redlite-gpu-clamp
src=$ROOT/scripts/dev/gpu_clamp.m
[ "$(uname -s)" = Darwin ] || { echo "gpu_clamp: macOS only" >&2; exit 2; }
if [ ! -x "$bin" ] || [ "$src" -nt "$bin" ]; then
  mkdir -p "$ROOT/.deps/redmetal"
  xcrun --sdk "${REDLITE_SDK:-macosx}" clang -O2 -fobjc-arc -Wall -Wextra -framework Foundation -framework Metal \
    -framework IOKit -lIOReport "$src" -o "$bin" || exit 2
fi
exec "$bin" "$@"
