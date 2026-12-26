#!/bin/bash
# One heavy job at a time on a development Mac: every Metal test, real-model run and benchmark goes through this lock,
# from any checkout or worktree (two Metal jobs at once have ended in GPU out-of-memory errors and kernel panics, and
# they spoil each other's timings; docs/WHAT_DID_NOT_WORK.md).
#
#   scripts/dev/gpu_job.sh CMD ARGS...     waits for the lock, runs CMD, releases it; exits with CMD's status
#                                          (76: the lock was lost before CMD started, CMD did not run)
#
# To stop a job send TERM (or INT, HUP) to this script: it sends TERM to every process of the job and releases the
# lock when they have ended. A KILL of this script leaves the job running, and the lock held until the job has ended.
# Never remove or edit the lock by hand: a lock that is free while its job still runs is how two jobs end up on the
# GPU together. A dead holder's lock is taken over by the next script that waits for it. A lock made by the script
# before dev88 (an owner line and no pid file) is its holder's while that script lives.
#
# REDLITE_GPU_LOCK   the lock directory (default ~/.cache/redlite/gpu.lock); all jobs on the machine must use the same
#     pid.PID, then pid.PID.GROUP   who holds the lock: PID is that gpu_job.sh, GROUP the process group of its job.
#               The job's first process renames the file before it becomes the command. Only this file decides.
#               Its content is the id of the running system: after a restart of the Mac the lock is nobody's, even if
#               its pid is in use again.
#     owner     "PID HH:MM:SS command", for people and for scripts that print it; nothing decides anything from it
# REDLITE_GPU_LOCK.log   next to the directory, one line per event (wait, take, release, a take-over, LOST ...):
#                    date and time, this script's pid, the event, the command
# REDLITE_GPU_POLL   seconds between two looks at a lock that is held (default 15; fractions allowed)
# REDLITE_GPU_BATT_LOW / REDLITE_GPU_BATT_OK   on battery-backed Macs a charger can give less than a run draws
#                    (dev87: a 100 W charger gave about 85 W of the 100 to 105 W needed): below LOW percent (default 35)
#                    the job waits, holding the lock, until the battery is back at OK percent (default 55)
# The job runs under `caffeinate -is`, so the Mac does not idle-sleep while a job holds the lock.
# The job is a process group of its own, and the lock stays until that group is empty: what the job left running gets
# 2 seconds, then a TERM. A process the job moved to another group or session is not seen.
# The job is not the terminal's foreground group, so it cannot read the terminal: when stdin is one, the job gets
# /dev/null; any other stdin is passed on. A job that changes the terminal's settings is stopped until a TERM to this
# script ends it.
set -u
if [ $# -eq 0 ]; then echo "usage: scripts/dev/gpu_job.sh CMD ARGS..." >&2; exit 2; fi
L="${REDLITE_GPU_LOCK:-$HOME/.cache/redlite/gpu.lock}"; L="${L%/}"     # "$L.log" stays next to the directory
LOW="${REDLITE_GPU_BATT_LOW:-35}"; OK="${REDLITE_GPU_BATT_OK:-55}"; POLL="${REDLITE_GPU_POLL:-15}"
cmdline="$*"; cmdline="${cmdline//$'\n'/ }"
mkdir -p "$(dirname "$L")"
batt() { pmset -g batt 2>/dev/null | grep -o '[0-9]*%' | head -1 | tr -d '%'; }
# Every write to a file is done in a subshell: when it fails (disk full), bash 3.2 keeps the text in its output buffer
# and the next $(...) of the same shell would return it.
put() { ( echo "$2" > "$1" ) 2>/dev/null; }
log() { ( echo "$(date '+%m-%d %H:%M:%S') $$ $*" >> "$L.log" ) 2>/dev/null; }
alive() { kill -0 -- "$1" 2>/dev/null; }     # a pid, or -GROUP
zombie() { case "$(ps -o stat= -p "$1" 2>/dev/null)" in Z*) return 0;; esac; return 1; }     # dead, not yet reaped
boot=$(sysctl -n kern.bootsessionuuid 2>/dev/null || cat /proc/sys/kernel/random/boot_id 2>/dev/null)

empty=0; waited=""; orphan=""
while :; do
  if mkdir "$L" 2>/dev/null; then
    if ! put "$L/pid.$$" "$boot"; then          # someone removed the directory under us, or the disk is full: leave
      rm -f "$L/pid.$$"; rmdir "$L" 2>/dev/null       # nothing behind that this or another script would wait for
      sleep "$POLL"; continue
    fi
    # ... and may have made it again for themselves: everyone creates their file first and looks then, so of two
    # scripts in one directory at least one sees the other and steps back
    alone=1
    for f in "$L"/pid.*; do [ "$f" = "$L/pid.$$" ] || alone=""; done
    [ -n "$alone" ] && break
    rm -f "$L/pid.$$"
    continue
  fi
  holder=""
  for f in "$L"/pid.*; do [ -e "$f" ] && holder="$f"; done
  if [ -z "$holder" ]; then
    # The script before dev88 made a lock with only the owner line, whose first word is its pid: while that script
    # lives the lock is its own, so the two versions can run side by side.
    old=$(cut -d' ' -f1 "$L/owner" 2>/dev/null)
    if [[ "$old" =~ ^[0-9]+$ ]] && [ "$old" != "$$" ] && ps -o command= -p "$old" 2>/dev/null | grep -q gpu_job; then
      empty=0
    else
      # a holder that died between its first two steps, or one being born this instant
      empty=$((empty + 1))
      if [ "$empty" -ge 4 ]; then
        empty=0
        rm -f "$L/owner"
        if rmdir "$L" 2>/dev/null; then log "removed a lock without a holder, for: $cmdline"; continue; fi
      fi
    fi
  else
    empty=0; p="${holder##*/pid.}"; group="${p#*.}"; p="${p%%.*}"
    [ "$group" = "$p" ] && group=""           # no job yet
    was=$(cat "$holder" 2>/dev/null); restarted=""
    [[ "$was" =~ ^[0-9A-Fa-f-]{36}$ ]] && [ -n "$boot" ] && [ "$was" != "$boot" ] && restarted=1
    if [ -n "$restarted" ] || ! alive "$p" || zombie "$p"; then
      if [ -z "$restarted" ] && [ -n "$group" ] && alive "-$group"; then
        [ -n "$orphan" ] || log "holder $p is dead, its job (group $group) still runs: waiting for it, for: $cmdline"
        orphan=1
      elif rm "$holder" 2>/dev/null; then     # fails if the lock changed hands or P's job has just claimed it
        rm -f "$L/owner"; rmdir "$L" 2>/dev/null
        log "took over from dead holder $p, for: $cmdline"
        continue
      fi
    fi
  fi
  [ -n "$waited" ] || log "wait for: $(cat "$L/owner" 2>/dev/null) | $cmdline"
  waited=1
  sleep "$POLL"
done

jobgroup=""; stop=""; t0=$SECONDS
# CONT with the TERM: on Linux a stopped job takes the TERM only when it goes on
term_job() { kill -TERM -- "-$jobgroup" 2>/dev/null; kill -CONT -- "-$jobgroup" 2>/dev/null; }
release() {
  local rc=$?
  if rm "$L/pid.$$.$jobgroup" 2>/dev/null || rm "$L/pid.$$" 2>/dev/null; then
    rm -f "$L/owner"; rmdir "$L" 2>/dev/null
    log "release (exit $rc, held $((SECONDS - t0)) s) $cmdline"
  else
    log "LOST the lock; owner now: $(cat "$L/owner" 2>/dev/null) | $cmdline"
  fi
}
trap release EXIT
trap 'stop=1' TERM INT HUP                     # passed on to the job by the loop that waits for it
log "take $cmdline"
b=$(batt)
if [ -n "$b" ] && [ "$b" -lt "$LOW" ]; then
  put "$L/owner" "$$ $(date +%H:%M:%S) waiting for the battery ($b %) before: $*"
  while b=$(batt); [ -z "$stop" ] && [ -n "$b" ] && [ "$b" -lt "$OK" ]; do sleep 60; done
fi
put "$L/owner" "$$ $(date +%H:%M:%S) $*"
[ -t 0 ] && exec < /dev/null
[ -n "$stop" ] && exit 143                    # stopped before the job started
command -v caffeinate >/dev/null 2>&1 && set -- caffeinate -is "$@"
# The job claims the lock itself, so a KILL of this script at any moment leaves either a lock that names the job's
# group or a job that never starts: the rename and the rm of a take-over cannot both succeed.
set -m                                        # the job leads its own process group: its pid is the group
/bin/bash -c 'mv "$1" "$1.$$" 2>/dev/null || exit 76; shift; exec "$@"' "$0" "$L/pid.$$" "$@" &
jobgroup=$!
set +m
# Two ways to lose a TERM around the start: bash blocks in `wait` just after the signal came, and a job that is only
# just forked still has this script's trap. So look twice a second, and pass it on once the job has renamed its file.
while alive "$jobgroup"; do
  sleep 0.5
  if [ -n "$stop" ] && [ ! -e "$L/pid.$$" ]; then stop=""; term_job; fi
done
wait "$jobgroup"; rc=$?
n=0
while alive "-$jobgroup"; do                  # the job's first process has ended: the lock waits for the others
  n=$((n + 1))
  if [ "$n" -le 20 ]; then sleep 0.1; continue; fi
  if [ "$n" -eq 21 ]; then
    log "left running, sending TERM: $(pgrep -fl -g "$jobgroup" 2>/dev/null | tr '\n' ';') by: $cmdline"
    stop=1
  fi
  if [ -n "$stop" ]; then stop=""; term_job; fi     # also a TERM that reaches this script from now on
  sleep 0.5
done
exit $rc
