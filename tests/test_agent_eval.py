"""dev88: scripts/dev/agent_eval.py with fakes (no model, no pi, no claude)."""
import http.server
import importlib.util
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("agent_eval", ROOT / "scripts" / "dev" / "agent_eval.py")
ae = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ae)


class LostServerTests(unittest.TestCase):
    def setUp(self):
        ae.SUITES["t"] = [{"id": x, "prompt": f"do {x}", "files": {"a.txt": "x\n"}, "check": "print('SCORE 1/1')\n"}
                          for x in "abc"]
        self.addCleanup(ae.SUITES.pop, "t")

    def test_a_server_that_stopped_answering_records_nothing(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        out = Path(d.name) / "out.json"
        argv = ["--driver", "delegate", "--qwen4", "--server-log", os.devnull, "--port", "1", "--suite", "t",
                "--json", str(out)]
        failed = ("", 1, "the model request failed: 500", {})
        with mock.patch.object(ae, "drive_delegate", return_value=failed) as drive:
            with mock.patch.object(ae, "server_ok", return_value=True):
                with mock.patch.object(ae, "server_answers", return_value=False):
                    self.assertEqual((ae.main(argv), drive.call_count, out.exists()), (69, 1, False))
                with mock.patch.object(ae, "server_answers", return_value=True):     # a real failure is recorded
                    self.assertEqual((ae.main(argv), len(json.loads(out.read_text()))), (1, 3))
            drive.reset_mock()
            out.unlink()
            with mock.patch.object(ae, "server_ok", return_value=False):
                self.assertEqual((ae.main(argv), drive.call_count, out.exists()), (69, 0, False))

    def test_server_answers_is_a_real_request(self):
        status = [200]

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(status[0] if self.path == "/v1/chat/completions" else 404)
                self.end_headers()

            def log_message(self, *a):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        port = server.server_address[1]
        self.assertTrue(ae.server_answers(port))
        status[0] = 500
        self.assertFalse(ae.server_answers(port))


if __name__ == "__main__":
    unittest.main()
