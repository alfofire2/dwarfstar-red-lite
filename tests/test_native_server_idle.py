"""dev88: --idle-unload of the native server core, against the fake backend (no model).

The fake writes "[fake] unload N" and "[fake] load N" to stderr, and its generate fails when the model is not loaded.
The real model: scripts/dev/qwen4_server_check.py --unload (docs/REDLITE_DEV88_SERVICE.md).
"""
from __future__ import annotations

import json
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

from test_native_server import FakeServer, _compiler, fake_binary
import test_native_server_clients as clients   # the module, not its class: its tests must not run twice
from test_native_server_clients import CHAT, MESSAGES, PINGS


@unittest.skipUnless(_compiler(), "no C compiler available")
class IdleUnloadTests(unittest.TestCase):
    body, post, open, log = (clients.ClientTests.body, clients.ClientTests.post, clients.ClientTests.open, clients.ClientTests.log)

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.binary = fake_binary(Path(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def server(self, *args) -> FakeServer:
        srv = FakeServer(self.binary, "--idle-unload", "1", "--ping-ms", "100", *args)
        self.addCleanup(srv.stop)
        return srv

    def health(self, srv) -> dict:
        return json.loads(srv.request("GET", "/health")[1])

    def wait_unloaded(self, srv) -> None:
        """Until /health says so, which is when the unload starts."""
        deadline = time.monotonic() + 30
        while self.health(srv)["loaded"]:
            self.assertLess(time.monotonic(), deadline, "the model is still loaded")
            time.sleep(0.02)

    def read_all(self, sock) -> str:
        data = b""
        while chunk := sock.recv(4096):
            data += chunk
        return data.decode()

    def echo(self, srv, content="hi", **extra) -> dict:
        resp, data = self.post(srv, CHAT, content, **extra)
        self.assertEqual(resp.status, 200, data)
        return json.loads(data)

    def test_unloads_after_the_idle_time_and_loads_for_the_next_request(self):
        srv = self.server()
        self.assertTrue(self.health(srv)["loaded"])
        self.echo(srv)
        self.wait_unloaded(srv)
        self.assertEqual(srv.request("GET", "/v1/models")[0].status, 200)
        self.assertEqual(self.post(srv, MESSAGES + "/count_tokens", "hi")[0].status, 200)
        time.sleep(0.3)
        health = self.health(srv)
        self.assertEqual((health["status"], health["loaded"], health["running"]), ("ok", False, False))   # nothing of this loads it
        out = self.echo(srv, messages=clients.ClientTests.TURN2)   # extends the first turn, whose state went with the model
        self.assertEqual(out["choices"][0]["message"]["content"], "Echo: next")
        self.assertEqual(out["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertTrue(self.health(srv)["loaded"])
        log = self.log(srv)
        self.assertEqual((log.count("[fake] unload "), log.count("[fake] load ")), (1, 1), log)
        self.assertIn("[redlite-server] model unloaded after 1 s without a request (1 since start)", log)
        self.assertRegex(log, r"\[redlite-server\] model loaded again in \d+ ms")

    def test_not_before_the_idle_time(self):
        srv = self.server("--idle-unload", "5")   # the last one counts
        t0 = time.monotonic()                     # before the request: its end, where the idle time starts, comes later
        self.echo(srv)
        self.assertTrue(self.health(srv)["loaded"])
        self.wait_unloaded(srv)
        self.assertGreaterEqual(time.monotonic() - t0, 5.0)   # a slow machine only makes it longer

    def test_unloads_when_no_request_ever_came(self):
        self.wait_unloaded(self.server())

    def test_never_without_the_option(self):
        srv = FakeServer(self.binary)
        self.addCleanup(srv.stop)
        time.sleep(1.6)
        self.assertTrue(self.health(srv)["loaded"])

    def test_no_unload_while_a_request_runs_or_waits(self):
        srv = self.server("--prefill-ms", "1500")
        self.open(srv, CHAT, "one")
        last = self.open(srv, CHAT, "two")
        last.setblocking(False)
        answered, deadline = False, time.monotonic() + 60
        while not answered:   # about 3 s, the idle time is 1 s
            self.assertLess(time.monotonic(), deadline, "no answer")
            self.assertTrue(self.health(srv)["loaded"])
            time.sleep(0.05)
            try:
                answered = bool(last.recv(1))
            except BlockingIOError:
                pass
        self.assertNotIn("[fake] unload", self.log(srv))

    def test_a_stream_that_arrives_while_unloaded_is_pinged_and_answered(self):
        srv = self.server("--load-ms", "2000")   # a ping goes out after 100 to 350 ms, the rest is margin
        for path in (CHAT, MESSAGES):
            while "model unloaded" not in srv.proc.stderr.readline():
                pass
            sock = self.open(srv, path, "hi", stream=True)
            early = b""
            while PINGS[path].encode() not in early:
                early += sock.recv(4096)
            health = self.health(srv)
            self.assertEqual((health["status"], health["loaded"], health["queued"]), ("ok", False, 1))
            text = early.decode() + self.read_all(sock)
            self.assertEqual(text.count("HTTP/1.1 200"), 1, text)
            self.assertNotIn("error", text)
            self.assertTrue(text.endswith("data: [DONE]\n\n" if path == CHAT else 'data: {"type":"message_stop"}\n\n'), text)

    def test_a_request_during_the_unload_is_answered_after_a_load(self):
        srv = self.server("--load-ms", "2000")
        self.wait_unloaded(srv)   # true as soon as the unload starts
        t0 = time.monotonic()
        self.echo(srv)
        self.assertGreater(time.monotonic() - t0, 1.9)   # the load alone, 2 s: how much of the unload is left at t0 depends on the machine
        log = self.log(srv)
        self.assertLess(log.index("[fake] unload 1"), log.index("[fake] load 1"))

    def test_a_failed_load_is_an_error_and_the_next_request_tries_again(self):
        srv = self.server("--load-ms", "2000", "--fail-loads", "3")   # longer than the accept loop's 250 ms: a ping goes out first
        why = "the model could not be loaded: [fake] no memory"
        self.wait_unloaded(srv)
        resp, data = self.post(srv, CHAT, "hi")
        self.assertEqual((resp.status, json.loads(data)["error"]["message"], json.loads(data)["error"]["type"]), (500, why, "server_error"))
        resp, data = self.post(srv, MESSAGES, "hi")
        self.assertEqual((resp.status, json.loads(data)["error"]), (500, {"type": "api_error", "message": why}))
        text = self.read_all(self.open(srv, CHAT, "hi", stream=True))   # its headers went out with the first ping
        self.assertIn("HTTP/1.1 200", text)
        self.assertIn(why, text)
        health = self.health(srv)
        self.assertEqual((health["status"], health["loaded"]), ("ok", False))
        self.echo(srv)
        self.assertTrue(self.health(srv)["loaded"])
        log = self.log(srv)
        self.assertEqual((log.count("[redlite-server] model load failed: [fake] no memory"), log.count("[fake] load ")), (3, 4), log)

    def test_a_client_that_left_loads_nothing(self):
        srv = self.server("--load-ms", "2000")
        self.wait_unloaded(srv)
        self.open(srv, CHAT, "hi").close()   # sent and gone during the unload
        deadline = time.monotonic() + 30
        while srv.busy():                    # until the worker has looked at it
            self.assertLess(time.monotonic(), deadline, "the request is still queued")
            time.sleep(0.02)
        self.assertFalse(self.health(srv)["loaded"])
        log = self.log(srv)
        self.assertIn("client closed the connection while queued", log)
        self.assertNotIn("[fake] load ", log)

    def test_sigint_and_sigterm_while_unloaded(self):
        for sig in (signal.SIGINT, signal.SIGTERM):
            srv = self.server()
            self.wait_unloaded(srv)
            srv.proc.send_signal(sig)
            self.assertEqual(srv.proc.wait(timeout=10), 0)
            self.assertIn("shut down cleanly", srv.proc.stderr.read())

    def test_a_stop_during_the_unload_loads_nothing_for_a_waiting_request(self):
        srv = self.server("--hold-unload")   # the unload ends when the server is told to stop
        self.wait_unloaded(srv)
        self.open(srv, CHAT, "hi")
        deadline = time.monotonic() + 30
        while self.health(srv)["queued"] != 1:
            self.assertLess(time.monotonic(), deadline, "the request is not queued")
            time.sleep(0.02)
        log = self.log(srv)   # SIGINT
        self.assertIn("[fake] unload 1", log)
        self.assertNotIn("[fake] load ", log)
        self.assertIn("shut down cleanly", log)

    def test_two_workers_or_a_backend_that_cannot_unload_are_refused(self):
        for extra, why in ((["--workers", "2"], "--idle-unload needs one worker"),
                           (["--no-unload"], "this backend cannot unload its model")):
            with self.subTest(extra=extra):
                out = subprocess.run([str(self.binary), "--port", "0", "--idle-unload", "1", *extra], capture_output=True,
                                     text=True, timeout=30)
                self.assertEqual((out.returncode, out.stdout), (1, ""))
                self.assertIn(why, out.stderr)

    def test_the_port_is_taken_before_the_model_loads(self):
        """--start-ms: the time between rl_server_bind and rl_server_run, where redlite-qwen4-server loads its model."""
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        cmd = [str(self.binary), "--port", str(port), "--start-ms", "4000"]
        first = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(first.communicate)
        self.addCleanup(first.kill)   # runs before communicate
        self.assertEqual(first.stderr.readline(), "[fake] port taken\n")   # bound, not listening yet
        if sys.platform != "darwin":
            first.stdout.readline()   # Linux lets a second SO_REUSEADDR socket bind until the first one listens
        t0 = time.monotonic()
        second = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        self.assertEqual((second.returncode, second.stdout), (1, ""))
        self.assertIn(f"cannot listen on 127.0.0.1:{port}", second.stderr)
        self.assertLess(time.monotonic() - t0, 3.0)   # it did not wait for its own load
        if sys.platform == "darwin":
            self.assertIn(f":{port} ", first.stdout.readline())   # the first one goes on and serves


if __name__ == "__main__":
    unittest.main()
