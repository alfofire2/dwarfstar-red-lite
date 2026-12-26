import contextlib
import io
from pathlib import Path
import unittest
from unittest.mock import patch

from redlite.runner import run_native_chat


class NativeChatRunnerTests(unittest.TestCase):
    @patch("redlite.runner.native_generate", return_value=Path("/tmp/redlite-generate"))
    def test_builds_native_interactive_command(self, _native_generate):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = run_native_chat(
                "model.gguf", context=2048, cache_mib=1024, max_tokens=64,
                temperature=0.7, top_k=40, top_p=0.9, seed=42,
                system="Rispondi in italiano", prompt="Ciao", stats=True,
                no_stream=True, dry_run=True,
            )

        self.assertEqual(result, 0)
        command = output.getvalue()
        self.assertIn("/tmp/redlite-generate model.gguf --interactive", command)
        self.assertIn("--context 2048", command)
        self.assertIn("--cache-mib 1024", command)
        self.assertIn("--max-tokens 64", command)
        self.assertIn("--temperature 0.7", command)
        self.assertIn("--top-k 40", command)
        self.assertIn("--top-p 0.9", command)
        self.assertIn("--seed 42", command)
        self.assertIn("--system 'Rispondi in italiano'", command)
        self.assertIn("--prompt Ciao", command)
        self.assertIn("--stats", command)
        self.assertIn("--no-stream", command)


class ForegroundCallTests(unittest.TestCase):
    def test_ctrl_c_reaches_only_the_native_child(self):
        import signal
        import sys
        from redlite.runner import call_native_foreground

        # The child delivers SIGINT to its parent and to itself (what the terminal does to the
        # foreground group) and exits 130 from its own handler; the parent must neither die nor
        # raise KeyboardInterrupt.
        child = (
            "import os, signal, sys, time\n"
            "signal.signal(signal.SIGINT, lambda *a: sys.exit(130))\n"
            "os.kill(os.getppid(), signal.SIGINT)\n"
            "time.sleep(0.2)\n"
            "os.kill(os.getpid(), signal.SIGINT)\n"
            "time.sleep(5)\n"
        )
        before = signal.getsignal(signal.SIGINT)
        rc = call_native_foreground([sys.executable, "-c", child])
        self.assertEqual(rc, 130)
        self.assertIs(signal.getsignal(signal.SIGINT), before)

    def test_sigterm_reaches_the_native_child(self):
        import signal
        import sys
        from redlite.runner import call_native_foreground
        child = ("import os, signal, sys, time\n"
                 "signal.signal(signal.SIGTERM, lambda *a: sys.exit(7))\n"
                 "os.kill(os.getppid(), signal.SIGTERM)\n"
                 "time.sleep(10)\n"
                 "sys.exit(1)\n")
        before = signal.getsignal(signal.SIGTERM)
        self.assertEqual(call_native_foreground([sys.executable, "-c", child]), 7)
        self.assertIs(signal.getsignal(signal.SIGTERM), before)

    def test_sigterm_while_the_child_is_being_started(self):
        import os
        import signal
        import subprocess
        import sys
        import time
        from redlite.runner import call_native_foreground
        real = subprocess.Popen

        def popen(*args, **kw):   # the signal comes when the child exists and its Popen has not been returned yet
            proc = real(*args, **kw)
            self.addCleanup(lambda: proc.poll() is None and proc.kill())
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(0.05)
            return proc
        with patch("redlite.runner.subprocess.Popen", side_effect=popen):
            rc = call_native_foreground([sys.executable, "-c", "import time; time.sleep(60)"])
        self.assertEqual(rc, -signal.SIGTERM)

    @patch("redlite.runner.llama_server", return_value=Path("/x/llama-server"))
    @patch("redlite.runner.call_native_foreground", return_value=7)
    def test_run_server_forwards_signals_too(self, call, _exe):
        from unittest.mock import Mock
        from redlite.runner import run_server
        plan = Mock(mode="metal-resident", context=2048, batch=1, ubatch=1, threads=1)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_server("m.gguf", plan, "127.0.0.1", 8080), 7)
        self.assertEqual(call.call_args.args[0][:3], ["/x/llama-server", "-m", "m.gguf"])


if __name__ == "__main__":
    unittest.main()
