"""dev88: scripts/dev/xhard_run.sh with a fake launcher and a fake evaluator (no model, no Metal)."""
import http.server
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from quick_http import QuickThreadingHTTPServer

ROOT = Path(__file__).resolve().parents[1]

ENGINE = """
import http.server, os, signal, socketserver, sys, time
if os.environ.get("FAKE_SLOW_STOP"):
    signal.signal(signal.SIGTERM, lambda *a: (time.sleep(3), os._exit(0)))
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{"status":"ok"}')
    def log_message(self, *a): pass
socketserver.TCPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()   # not HTTPServer: tests/quick_http.py
"""

LAUNCHER = f"""#!{sys.executable}
import json, os, subprocess, sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
(root / "serve_argv.json").write_text(json.dumps(sys.argv[1:]))
(root / "serve_models").write_text(os.environ.get("REDLITE_MODELS", ""))
if os.environ.get("FAKE_EXIT"):
    sys.exit(int(os.environ["FAKE_EXIT"]))
child = subprocess.Popen([sys.executable, "-c", {ENGINE!r}, sys.argv[sys.argv.index("--port") + 1]])
(root / "engine.pid").write_text(str(child.pid))
child.wait()
"""

EVALUATOR = """import json, os, sys, time
from pathlib import Path
root = Path(__file__).resolve().parents[2]
if os.environ.get("FAKE_SLEEP"):
    (root / "eval.pid").write_text(str(os.getpid()))
    time.sleep(60)
(root / "eval_argv.json").write_text(json.dumps(sys.argv[1:]))
Path(sys.argv[sys.argv.index("--json") + 1]).write_text("[]")
sys.exit(1)
"""


class OK(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')

    def log_message(self, *a):
        pass


class XhardRunTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        t = self.t = Path(d.name)
        (t / "scripts" / "dev").mkdir(parents=True)
        (t / "bin").mkdir()
        (t / ".deps" / "redmetal").mkdir(parents=True)
        self.script = t / "scripts" / "dev" / "xhard_run.sh"
        source = ROOT / "scripts" / "dev" / "xhard_run.sh"
        if source.exists():
            shutil.copy(source, self.script)
        (t / "bin" / "redlite").write_text(LAUNCHER)
        (t / "scripts" / "dev" / "agent_eval.py").write_text(EVALUATOR)
        clamp = t / "scripts" / "dev" / "gpu_clamp.sh"   # the real one runs a GPU job
        clamp.write_text('#!/bin/bash\necho "{\\"verdict\\":\\"fake\\",\\"args\\":\\"$*\\"}"\nexit "${FAKE_GPU:-0}"\n')
        clamp.chmod(0o755)
        for exe in (t / "bin" / "redlite", t / ".deps" / "redmetal" / "redlite-energy"):
            exe.touch()
            exe.chmod(0o755)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = str(s.getsockname()[1])
        self.out = t / "out"
        self.env = {k: v for k, v in os.environ.items()
                    if k not in ("REDLITE_MAIN", "REDLITE_MODELS", "REDLITE_EVAL_BUILD", "REDLITE_EVAL_TASKS")}
        self.env.update(REDLITE_EVAL_PORT=self.port, REDLITE_EVAL_OUT=str(self.out), REDLITE_EVAL_NAME="T1")
        self.addCleanup(self.kill_leftovers)

    def kill_leftovers(self):
        for name in ("eval.pid", "engine.pid"):
            try:
                os.kill(int((self.t / name).read_text()), signal.SIGKILL)
            except (OSError, ValueError):
                pass

    def run_script(self, *args, **env):
        return subprocess.run(["bash", str(self.script), *args], env={**self.env, **env}, capture_output=True,
                              text=True, timeout=60)

    def argv(self, name):
        return json.loads((self.t / name).read_text())

    def assert_dead(self, pid):
        for _ in range(50):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.1)
        self.fail(f"process {pid} is still alive")

    def test_native_run_writes_readable_files_and_stops_both_processes(self):
        r = self.run_script("native", "1")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)      # agent_eval's own code
        tag = "T1-native-unknown_high_delegate_r1"
        out, port = self.out, self.port
        self.assertTrue((out / f"xhard_{tag}.json").exists())
        self.assertTrue((out / f"xhard_{tag}.server.log").exists())
        self.assertEqual(self.argv("serve_argv.json"),
                         ["serve", "--qwen4", "ISTA-IQ3_S", "--port", port, "--context", "131072", "--native"])
        eval_argv = self.argv("eval_argv.json")
        for pair in (["--suite", "xhard"], ["--thinking", "high"], ["--driver", "delegate"], ["--port", port],
                     ["--context", "131072"], ["--timeout", "1200"], ["--json", str(out / f"xhard_{tag}.json")],
                     ["--keep", str(out / "transcripts" / f"xhard_{tag}")]):
            self.assertEqual(eval_argv[eval_argv.index(pair[0]) + 1], pair[1])
        self.assertIn(f"== xhard {tag} start", r.stdout)
        self.assertIn("rc 1", r.stdout)
        self.assert_dead(int((self.t / "engine.pid").read_text()))

    def test_llama_run_asks_for_metrics_and_keeps_the_callers_engine_args(self):
        r = self.run_script("llama", "2", "--engine-args", "--spec-draft-n-max", "1")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        serve_argv = self.argv("serve_argv.json")
        self.assertNotIn("--native", serve_argv)
        self.assertEqual(serve_argv[-4:], ["--engine-args", "--metrics", "--spec-draft-n-max", "1"])
        r = self.run_script("llama", "3")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertEqual(self.argv("serve_argv.json")[-2:], ["--engine-args", "--metrics"])

    def test_the_task_list_and_the_models_directory_are_passed_on(self):
        r = self.run_script("native", "1", REDLITE_EVAL_TASKS="a,b", REDLITE_MAIN=str(self.t))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        eval_argv = self.argv("eval_argv.json")
        self.assertEqual(eval_argv[eval_argv.index("--tasks") + 1], "a,b")
        self.assertEqual((self.t / "serve_models").read_text(), f"{self.t}/models")

    def test_a_rerun_keeps_the_earlier_server_log(self):
        self.out.mkdir()
        log = self.out / "xhard_T1-native-unknown_high_delegate_r1.server.log"
        log.write_text("why the server was lost\n")
        self.run_script("native", "1", FAKE_EXIT="3")
        self.assertTrue(log.read_text().startswith("why the server was lost\n"), log.read_text())

    def start_sleeping_run(self, **env):
        """A run whose evaluator sleeps; returns the process, the evaluator's pid and the engine's."""
        pids = [self.t / "eval.pid", self.t / "engine.pid"]
        with open(self.t / "run.out", "w") as log:
            p = subprocess.Popen(["bash", str(self.script), "native", "1"],
                                 env={**self.env, "FAKE_SLEEP": "1", **env}, stdout=log, stderr=log)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        end = time.monotonic() + 30
        while not (all(f.exists() and f.read_text() for f in pids) and
                   subprocess.run(["curl", "-s", "-m", "2", f"http://127.0.0.1:{self.port}/health"],
                                  capture_output=True).returncode == 0):
            self.assertLess(time.monotonic(), end, (self.t / "run.out").read_text())
            time.sleep(0.1)
        return (p, *(int(f.read_text()) for f in pids))

    def test_a_second_signal_does_not_leave_a_slow_engine(self):
        p, _, engine_pid = self.start_sleeping_run(FAKE_SLOW_STOP="1")
        p.terminate()
        time.sleep(1)
        p.terminate()
        self.assertEqual(p.wait(timeout=20), 130)
        with self.assertRaises(ProcessLookupError):
            os.kill(engine_pid, 0)

    def test_a_held_back_gpu_is_refused_before_anything_starts(self):
        r = self.run_script("native", "1", FAKE_GPU="1")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("the GPU is held back", r.stdout)
        self.assertIn('"verdict":"fake"', r.stdout)
        self.assertNotIn("== xhard", r.stdout)
        self.assertFalse((self.t / "serve_argv.json").exists())
        self.assertFalse(list(self.out.glob("xhard_*.json")))

    def test_the_gpu_check_is_written_before_and_after_a_run(self):
        for n, env in (("1", {}), ("2", {"FAKE_GPU": "2"}), ("3", {"FAKE_GPU": "1", "REDLITE_ANY_GPU": "1"})):
            with socket.socket() as s:   # a port of its own: the fake engine of the run before may still hold its port
                s.bind(("127.0.0.1", 0))
                port = str(s.getsockname()[1])
            r = self.run_script("native", n, REDLITE_EVAL_PORT=port, **env)
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertTrue(list(self.out.glob(f"xhard_*_r{n}.json")), r.stdout + r.stderr)   # the evaluator ran
            lines = next(self.out.glob(f"xhard_*_r{n}.gpu.jsonl")).read_text().splitlines()
            self.assertEqual([json.loads(x)["args"] for x in lines], ["8 --json", "8 --json"], n)

    def test_a_port_that_already_answers_is_refused(self):
        server = QuickThreadingHTTPServer(("127.0.0.1", int(self.port)), OK)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        r = self.run_script("native", "1")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("already answers", r.stdout + r.stderr)
        self.assertFalse((self.t / "serve_argv.json").exists())
        with socket.create_connection(("127.0.0.1", int(self.port)), timeout=5):
            pass                                                     # the server that was there still answers

    def test_an_existing_result_file_is_not_overwritten(self):
        self.out.mkdir()
        json_path = self.out / "xhard_T1-native-unknown_high_delegate_r1.json"
        json_path.write_text("keep")
        r = self.run_script("native", "1")
        self.assertEqual((r.returncode, json_path.read_text()), (2, "keep"), r.stdout + r.stderr)
        self.assertFalse((self.t / "serve_argv.json").exists())

    def test_a_server_that_exits_fails_fast(self):
        r = self.run_script("native", "1", FAKE_EXIT="3")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("server did not start", r.stdout + r.stderr)
        self.assertRegex(r.stdout, r"== xhard \S+ end .* rc 1")
        self.assertFalse((self.t / "eval_argv.json").exists())

    def test_sigterm_stops_the_evaluator_and_the_engine(self):
        p, eval_pid, engine_pid = self.start_sleeping_run()
        p.terminate()
        self.assertEqual(p.wait(timeout=20), 130)
        self.assert_dead(eval_pid)
        self.assert_dead(engine_pid)
        self.assertRegex((self.t / "run.out").read_text(), r"== xhard \S+ end .* rc 130")


if __name__ == "__main__":
    unittest.main()
