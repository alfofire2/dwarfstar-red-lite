#!/bin/bash
# One heavy job at a time on a development Mac: every Metal test, real-model run and benchmark goes through this lock,
# from any checkout or worktree (two Metal jobs at once have ended in GPU out-of-memory errors and kernel panics, and
# they spoil each other's timings; docs/WHAT_DID_NOT_WORK.md).
#
#   scripts/dev/gpu_job.sh CMD ARGS...     waits for the lock, runs CMD, releases it; exits with CMD's status
#
# REDLITE_GPU_LOCK   the lock directory (default ~/.cache/redlite/gpu.lock); every job on the machine must use the same
# REDLITE_GPU_BATT_LOW / REDLITE_GPU_BATT_OK   on battery-backed Macs a charger can give less than generation draws
#                    (dev87: a 100 W charger gave about 85 W of the 100 to 105 W needed): below LOW percent (default 35)
#                    the job waits, holding the lock, until the battery is back at OK percent (default 55)
# The job runs under `caffeinate -is`, so the Mac does not idle-sleep while a job holds the lock.
# A TERM, INT or HUP sent to this script goes on to the job, and the lock is released only when the job has ended:
# a lock that is free while its job still runs is how two jobs end up on the GPU together.
set -u
if [ $# -eq 0 ]; then echo "usage: scripts/dev/gpu_job.sh CMD ARGS..." >&2; exit 2; fi
L="${REDLITE_GPU_LOCK:-$HOME/.cache/redlite/gpu.lock}"
LOW="${REDLITE_GPU_BATT_LOW:-35}"; OK="${REDLITE_GPU_BATT_OK:-55}"
mkdir -p "$(dirname "$L")"
batt() { pmset -g batt 2>/dev/null | grep -o '[0-9]*%' | head -1 | tr -d '%'; }
while ! mkdir "$L" 2>/dev/null; do
  p=$(cut -d' ' -f1 "$L/owner" 2>/dev/null)
  if [ -n "$p" ] && ! kill -0 "$p" 2>/dev/null; then rm -rf "$L"; continue; fi   # the owner died
  sleep 15
done
child=""
trap 'rm -rf "$L"' EXIT
trap '[ -n "$child" ] && kill -TERM "$child" 2>/dev/null' TERM INT HUP
b=$(batt)
if [ -n "$b" ] && [ "$b" -lt "$LOW" ]; then
  echo "$$ $(date +%H:%M:%S) waiting for the battery ($b %) before: $*" > "$L/owner"
  while b=$(batt); [ -n "$b" ] && [ "$b" -lt "$OK" ]; do sleep 60; done
fi
echo "$$ $(date +%H:%M:%S) $*" > "$L/owner"
if command -v caffeinate >/dev/null 2>&1; then caffeinate -is "$@" & else "$@" & fi
child=$!
wait "$child"; rc=$?
while kill -0 "$child" 2>/dev/null; do wait "$child"; rc=$?; done   # a signal ended the wait, not the job
exit $rc
