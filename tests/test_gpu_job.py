"""scripts/dev/gpu_job.sh: one job at a time, whatever happens to the scripts (no model, no GPU, no real lock)."""
import os
import random
import shutil
import signal
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dev" / "gpu_job.sh"
LONG = 120      # seconds; hosted runners are slow, no wait here needs more than a few on a development Mac


def group_alive(group):
    try:
        os.killpg(group, 0)
        return True
    except (ProcessLookupError, PermissionError):     # macOS: EPERM when only zombies are left
        return False


class GpuJobTests(unittest.TestCase):
    poll = "0.2"

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="gpu-job-test-"))
        self.lock = self.dir / "gpu.lock"
        self.log = self.dir / "gpu.lock.log"
        self.results = self.dir / "results"
        self.groups = self.dir / "groups"       # the first process of every job writes its pid here: its group
        self.marker = self.dir / "marker"
        self.procs = []
        self.addCleanup(self.clean)

    def clean(self):
        for p in self.procs:                    # each one leads its own group
            if p.poll() is None or group_alive(p.pid):
                self.kill_group(p.pid)
            p.wait()
        for group in self.job_groups():
            self.kill_group(group)
        shutil.rmtree(self.dir, ignore_errors=True)

    @staticmethod
    def kill_group(group):
        try:
            os.killpg(group, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    def job_groups(self):
        return [int(x) for x in self.text(self.groups).split()]

    @staticmethod
    def text(path):
        return path.read_text() if path.exists() else ""

    def start(self, *cmd):
        p = subprocess.Popen(cmd, start_new_session=True, stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.procs.append(p)
        return p

    def job(self, snippet, prefix=(), **fakes):
        """Start gpu_job.sh with a shell snippet as its job (it finds its files in the environment).

        prefix: a command that runs the script.
        fakes: name="shell text" puts a command of that name in front of PATH for this script."""
        env = dict(os.environ, REDLITE_GPU_LOCK=str(self.lock), REDLITE_GPU_POLL=self.poll, REDLITE_GPU_BATT_LOW="0",
                   MARKER=str(self.marker), RESULTS=str(self.results), JOBPIDS=str(self.groups))
        for name, body in fakes.items():
            fake = self.dir / "bin" / name
            fake.parent.mkdir(exist_ok=True)
            fake.write_text(f"#!/bin/bash\n{body}\n")
            fake.chmod(0o755)
            env["PATH"] = f"{fake.parent}:{os.environ['PATH']}"
        p = subprocess.Popen([*prefix, str(SCRIPT), "bash", "-c", 'echo $$ >> "$JOBPIDS"; ' + snippet], env=env,
                             start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        self.procs.append(p)
        return p

    def overlap_job(self):
        return self.job('if mkdir "$MARKER" 2>/dev/null; then sleep 0.1; echo RAN >> "$RESULTS"; rmdir "$MARKER"; '
                        'else echo OVERLAP >> "$RESULTS"; fi')

    def until(self, condition, what):
        end = time.monotonic() + LONG
        while not condition():
            if time.monotonic() > end:
                self.fail(f"timed out waiting for {what}; log:\n{self.text(self.log)}")
            time.sleep(0.01)

    def log_lines(self, word):
        return [line for line in self.text(self.log).splitlines() if f" {word}" in line]

    def test_one_job_at_a_time(self):
        jobs = [self.overlap_job() for _ in range(12)]
        self.assertEqual([p.wait(LONG) for p in jobs], [0] * 12)
        self.assertEqual(self.text(self.results).split(), ["RAN"] * 12)
        self.assertFalse(self.lock.exists())
        self.assertEqual(len(self.log_lines("take ")), 12, self.text(self.log))
        self.assertEqual(len(self.log_lines("release ")), 12, self.text(self.log))

    def test_exit_status_passes_through(self):
        self.assertEqual(self.job("exit 7").wait(LONG), 7)
        self.assertFalse(self.lock.exists())

    def test_takes_over_from_a_dead_holder(self):
        dead = self.start("true")
        dead.wait(LONG)
        self.lock.mkdir()
        (self.lock / f"pid.{dead.pid}").touch()
        (self.lock / "owner").write_text(f"{dead.pid} 00:00:00 a job that died\n")
        self.assertEqual(self.overlap_job().wait(LONG), 0)
        self.assertEqual(self.text(self.results).split(), ["RAN"])
        self.assertEqual(len(self.log_lines(f"took over from dead holder {dead.pid}")), 1, self.text(self.log))
        self.assertFalse(self.lock.exists())

    def test_waits_for_a_holder_of_the_script_before_dev88(self):
        stop = self.dir / "stop"
        old = self.start("bash", "-c", 'while [ ! -e "$1" ]; do sleep 0.1; done', "gpu_job.sh-before-dev88",
                         str(stop))
        self.lock.mkdir()                       # that script's lock: an owner line with its pid, no pid file
        (self.lock / "owner").write_text(f"{old.pid} 00:00:00 a job of the script before dev88\n")
        job = self.overlap_job()
        self.until(lambda: self.log_lines("wait for:"), "the new script to wait")
        time.sleep(2)                           # ten looks: a lock without a holder is cleared after four
        self.assertEqual(self.text(self.results), "", self.text(self.log))
        stop.touch()
        self.assertEqual(job.wait(LONG), 0)
        self.assertEqual(self.text(self.results).split(), ["RAN"])
        self.assertFalse(self.lock.exists())

    def test_a_lock_path_that_ends_in_a_slash(self):
        slash = ("env", f"REDLITE_GPU_LOCK={self.lock}/")
        self.assertEqual(self.job("exit 0", prefix=slash).wait(LONG), 0)
        self.assertFalse(self.lock.exists(), "the log went into the lock directory")
        self.assertEqual(len(self.log_lines("release ")), 1, self.text(self.log))

    def test_waits_for_the_job_of_a_killed_wrapper(self):
        first = self.job('mkdir "$MARKER"; sleep 3; echo FIRST >> "$RESULTS"; rmdir "$MARKER"')
        self.until(self.marker.exists, "the first job")
        first.kill()                            # the wrapper alone
        first.wait(LONG)
        self.assertEqual(self.overlap_job().wait(LONG), 0)
        self.assertEqual(self.text(self.results).split(), ["FIRST", "RAN"])
        self.assertFalse(self.lock.exists())

    def test_a_lock_from_before_a_restart_is_nobodys(self):
        other = self.start("sleep", "60")       # it has the old holder's pid and its job's group
        self.lock.mkdir()
        (self.lock / f"pid.{other.pid}.{other.pid}").write_text("00000000-0000-4000-8000-000000000000\n")
        self.assertEqual(self.overlap_job().wait(30), 0)
        self.assertEqual(self.text(self.results).split(), ["RAN"])
        self.assertIsNone(other.poll())

    def full_disk_job(self, stop=lambda: False):
        """A script that can create files but not write to them; returns after five of its sleeps, or at stop()."""
        script = self.job('echo RAN >> "$RESULTS"', sleep=': > "$MARKER.sleep.$$"; exec /bin/sleep "$@"',
                          prefix=("bash", "-c", 'trap "" XFSZ; ulimit -f 0; exec "$@"', "full"))
        self.until(lambda: stop() or len(list(self.dir.glob("marker.sleep.*"))) >= 5,
                   "five looks at the lock")
        return script

    def test_a_waiter_on_a_full_disk_leaves_a_live_lock(self):
        other = self.start("sleep", "60")
        self.lock.mkdir()
        boot = subprocess.run("sysctl -n kern.bootsessionuuid 2>/dev/null || cat /proc/sys/kernel/random/boot_id",
                              shell=True, stdout=subprocess.PIPE, check=True).stdout
        held = self.lock / f"pid.{other.pid}"
        held.write_bytes(boot)
        self.full_disk_job(stop=lambda: not held.exists())
        self.assertEqual([f.name for f in self.lock.glob("pid.*")], [held.name])
        self.assertEqual(self.text(self.results), "")

    def test_a_script_that_cannot_write_its_own_file_does_not_hold_the_lock(self):
        full = self.full_disk_job()
        self.assertEqual(self.overlap_job().wait(30), 0)
        self.assertEqual(self.text(self.results).split(), ["RAN"])
        self.assertIsNone(full.poll())

    def test_a_killed_holder_that_nobody_reaped_is_dead(self):
        first = self.job('echo FIRST >> "$RESULTS"; sleep 1')
        self.until(lambda: self.text(self.results), "the first job")
        os.kill(first.pid, signal.SIGKILL)      # no wait(): it stays a zombie
        self.assertEqual(self.overlap_job().wait(30), 0)
        self.assertEqual(self.text(self.results).split(), ["FIRST", "RAN"])

    def test_a_job_never_runs_unnamed_when_its_wrapper_is_killed_at_the_start(self):
        started = 0
        for i in range(40):
            self.lock = self.dir / f"lock{i}"
            before = len(self.job_groups())
            script = self.job("sleep 20")
            self.until((self.lock / "owner").exists, "the owner file, the last step before the start")
            time.sleep(random.uniform(0, 0.004))
            script.kill()
            script.wait(LONG)
            time.sleep(0.05)
            for group in self.job_groups()[before:]:
                started += 1
                self.assertEqual([f.name for f in self.lock.glob("pid.*")], [f"pid.{script.pid}.{group}"])
                self.kill_group(group)
        self.assertGreater(started, 0)

    def test_a_job_does_not_start_when_the_lock_was_taken_over(self):
        """The pid file goes away right before the job starts (in the battery check)."""
        script = self.job('echo RAN >> "$RESULTS"', pmset='rm "$REDLITE_GPU_LOCK"/pid.*')
        self.assertEqual(script.wait(LONG), 76)      # agent_eval.py has 69, 70 and 75
        self.assertEqual(self.text(self.results), "")
        self.assertEqual(len(self.log_lines("LOST the lock")), 1, self.text(self.log))

    def test_steps_back_when_the_new_directory_is_another_holders(self):
        """Another waiter clears the directory this script has just made (no pid file yet) and makes its own."""
        other = self.start("sleep", "60")
        script = self.job('echo RAN >> "$RESULTS"', mkdir=f"""
            /bin/mkdir "$@" || exit
            [ "$1" = "$REDLITE_GPU_LOCK" ] && /bin/mkdir "$REDLITE_GPU_LOCK.once" 2>/dev/null || exit 0
            rmdir "$1" && /bin/mkdir "$1" && : > "$1/pid.{other.pid}"
            """)
        self.waits_for(other, script)

    def takeover_race(self, change):
        """`change` (shell, in the lock directory) happens after the script has found the holder's file and before it
        removes it: the fake cat reads the file, changes the lock, then answers with what it read."""
        dead = self.start("true")
        dead.wait(LONG)
        self.lock.mkdir()
        (self.lock / f"pid.{dead.pid}").touch()
        return self.job('echo RAN >> "$RESULTS"', cat=f"""
            text=$(/bin/cat "$@" 2>/dev/null)
            if [ "${{1##*/}}" = pid.{dead.pid} ]; then cd "$REDLITE_GPU_LOCK" && {change.format(dead=dead.pid)}; fi
            [ -n "$text" ] && echo "$text"
            """)

    def test_takeover_leaves_a_lock_that_changed_hands(self):
        other = self.start("sleep", "60")
        self.waits_for(other, self.takeover_race(f"rm pid.{{dead}} && : > pid.{other.pid}"))

    def test_takeover_leaves_a_lock_that_the_dead_holders_job_has_just_claimed(self):
        job = self.start("sleep", "60")         # leads its own group
        self.waits_for(job, self.takeover_race(f"mv pid.{{dead}} pid.{{dead}}.{job.pid}"))

    def waits_for(self, other, script):
        """The script must wait while `other` holds the lock, and run its job (echo RAN) after it has died."""
        self.until(lambda: self.log_lines("wait for") or self.text(self.results), "the script to wait")
        self.assertEqual(self.text(self.results), "", self.text(self.log))
        self.assertEqual([f.suffix for f in self.lock.glob("pid.*")], [f".{other.pid}"])
        other.kill()
        other.wait(LONG)
        self.assertEqual(script.wait(LONG), 0)
        self.assertEqual(self.text(self.results).split(), ["RAN"])
        self.assertFalse(self.lock.exists())

    def test_term_stops_the_whole_job(self):
        script = self.job('sleep 60 & echo up >> "$RESULTS"; sleep 60')
        self.until(lambda: self.text(self.results), "the job")
        group = os.getpgid(self.job_groups()[0])
        time.sleep(0.3)
        begin = time.monotonic()
        script.terminate()
        self.until(lambda: not self.lock.exists(), "the release")
        self.assertFalse(group_alive(group), "the lock was free while a process of the job was alive")
        self.assertNotEqual(script.wait(LONG), 0)
        self.assertLess(time.monotonic() - begin, 30)

    def test_a_term_around_the_start_of_the_job_is_not_lost(self):
        scripts = []
        for i in range(40):
            self.lock = self.dir / f"lock{i}"
            scripts.append(self.job("exec sleep 20"))
            end = time.monotonic() + LONG
            while not (self.lock / "owner").exists() and time.monotonic() < end:
                pass                            # no sleep: the times that matter are the next milliseconds
            time.sleep(random.uniform(0, 0.006))
            scripts[-1].terminate()
        self.assertEqual([p.wait(LONG) for p in scripts], [143] * 40)      # 0: the job ran to its end
        self.assertEqual(list(self.dir.glob("lock*[0-9]")), [])

    def test_waits_for_what_the_job_left_running(self):
        begin = time.monotonic()
        script = self.job('sleep 60 & echo $! >> "$RESULTS"; exit 0')
        self.until(lambda: self.text(self.results).endswith("\n"), "the job")
        left = int(self.text(self.results))
        self.until(lambda: not self.lock.exists(), "the release")
        with self.assertRaises(ProcessLookupError, msg="the lock was free while the sleep was alive"):
            os.kill(left, 0)
        self.assertEqual(script.wait(LONG), 0)
        self.assertGreater(time.monotonic() - begin, 1.9)
        self.assertLess(time.monotonic() - begin, 40)
        lines = self.log_lines("left running")
        self.assertEqual(len(lines), 1, self.text(self.log))
        if shutil.which("pgrep"):
            self.assertIn(f"{left} sleep", lines[0])

    def test_exit_does_not_remove_another_holders_lock(self):
        script = self.job('echo up >> "$RESULTS"; sleep 2')
        self.until(lambda: self.text(self.results), "the job")
        time.sleep(0.3)
        other = self.start("sleep", "60")
        owner = f"{other.pid} 00:00:00 another job\n"
        for held in self.lock.glob(f"pid.{script.pid}*"):
            held.unlink()
        (self.lock / f"pid.{other.pid}").touch()
        (self.lock / "owner").write_text(owner)
        self.assertEqual(script.wait(LONG), 0)
        self.assertEqual(sorted(p.name for p in self.lock.glob("*")), ["owner", f"pid.{other.pid}"])
        self.assertEqual((self.lock / "owner").read_text(), owner)
        self.assertEqual(len(self.log_lines(f"LOST the lock; owner now: {owner.strip()}")), 1, self.text(self.log))

    def storm(self, bursts, kills):
        """Bursts of scripts, `kills` of them killed (holders and waiting ones in turn) as the bursts come."""
        scripts, killed = [], 0
        for i, size in enumerate(bursts):
            scripts += [self.overlap_job() for _ in range(size)]
            for _ in range(kills * (i + 1) // len(bursts) - killed):
                time.sleep(0.15)
                alive = {p.pid: p for p in scripts if p.poll() is None}
                holders = [int(f.name.split(".")[1]) for f in self.lock.glob("pid.*")]
                pick = [h for h in holders if h in alive] if killed % 2 == 0 else \
                       [p for p in alive if p not in holders]
                alive[(pick or list(alive))[-1]].kill()
                killed += 1
        for p in scripts:
            p.wait(LONG)
        self.assertEqual(self.overlap_job().wait(LONG), 0)      # the lock can be taken again, whoever died last
        ran = self.text(self.results).split()
        self.assertNotIn("OVERLAP", ran)
        self.assertGreaterEqual(len(ran), sum(bursts) - kills + 1)
        self.assertFalse(self.lock.exists())
        self.assertGreaterEqual(len(self.job_groups()), len(ran))
        self.assertEqual([g for g in self.job_groups() if group_alive(g)], [])

    def test_storm(self):
        self.storm((6, 5, 5), 4)


if __name__ == "__main__":
    unittest.main()
