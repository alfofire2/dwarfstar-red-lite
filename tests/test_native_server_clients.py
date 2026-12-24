"""dev88 track A: what agent clients expect of the native server core, against the fake backend (no model).

docs/REDLITE_DEV88_CLIENTS.md says what each test is for. The same requests through the official SDKs:
tests/test_native_server_sdk.py.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import signal
import socket
import tempfile
import time
import unittest

from test_native_server import FakeServer, NATIVE, _compiler, fake_binary, parse_sse
from test_native_server_anthropic import CALL, WEATHER, WEATHER_OAI, parse_events

CHAT, MESSAGES = "/v1/chat/completions", "/v1/messages"
PINGS = {CHAT: ": ping\n\n", MESSAGES: 'event: ping\ndata: {"type":"ping"}\n\n'}


@unittest.skipUnless(_compiler(), "no C compiler available")
class ClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.binary = fake_binary(Path(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def server(self, *args) -> FakeServer:
        srv = FakeServer(self.binary, *args)
        self.addCleanup(srv.stop)
        return srv

    def body(self, content, **extra) -> dict:
        """content: one user message's content, or a whole list of messages under the keyword messages."""
        return {"model": "m", "max_tokens": 1000000, "messages": [{"role": "user", "content": content}], **extra}

    def post(self, srv, path, content=None, headers=None, **extra):
        return srv.request("POST", path, self.body(content, **extra), headers=headers)

    def open(self, srv, path, content, rcvbuf=None, **extra) -> socket.socket:
        """Sends a request on a raw socket and returns it without reading the answer."""
        data = json.dumps(self.body(content, **extra)).encode()
        sock = socket.socket()
        self.addCleanup(sock.close)
        sock.settimeout(10)
        if rcvbuf:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)
        sock.connect(("127.0.0.1", srv.port))
        sock.sendall(b"POST %s HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s" % (path.encode(), len(data), data))
        return sock

    def log(self, srv) -> str:
        """Stops the server and returns its stderr."""
        srv.proc.send_signal(signal.SIGINT)
        srv.proc.wait(timeout=10)
        return srv.proc.stderr.read()

    # ---- A1

    def test_pings_while_a_tool_call_is_written(self):
        srv = self.server("--token-delay-ms", "20", "--ping-ms", "100")   # 90 bytes: 30 tokens, about 600 ms
        for path, tool in ((CHAT, WEATHER_OAI), (MESSAGES, WEATHER)):
            text = self.post(srv, path, "__emit__:" + CALL, tools=[tool], stream=True)[1].decode()
            self.assertGreaterEqual(text.count(PINGS[path]), 2, text)
            if path == MESSAGES:
                events = parse_events(text.encode())
                self.assertEqual(events[0][0], "message_start")
                self.assertEqual([k for k, _ in events].count("message_start"), 1)
                args = "".join(e["delta"]["partial_json"] for k, e in events if k == "content_block_delta")
            else:
                events, done = parse_sse(text.replace(PINGS[path], "").encode())
                self.assertTrue(done)
                self.assertEqual(events[-1]["choices"][0]["finish_reason"], "tool_calls")
                args = "".join(c["function"]["arguments"] for e in events for c in e["choices"][0]["delta"].get("tool_calls", []))
            self.assertEqual(json.loads(args), {"city": "Rome", "days": 2})
            self.assertNotIn("ping", self.post(srv, path, "__emit__:" + CALL, tools=[tool])[1].decode())   # not streaming

    def test_no_ping_when_text_went_out_less_than_ping_ms_ago(self):
        srv = self.server("--token-delay-ms", "20", "--ping-ms", "2000")   # over 2.4 s of text, then a call of about 0.6 s
        text = self.post(srv, CHAT, "__emit__:" + "a" * 360 + "\n" + CALL, tools=[WEATHER_OAI], stream=True)[1].decode()
        self.assertEqual(text.count(PINGS[CHAT]), 0, text)

    def test_no_pings_when_they_are_off(self):
        srv = self.server("--token-delay-ms", "5")
        text = self.post(srv, MESSAGES, "__emit__:" + CALL, tools=[WEATHER], stream=True)[1].decode()
        self.assertNotIn("ping", text)

    def test_both_servers_ping(self):
        for name in ("redlite_native_server_cli.c", "redlite_native_qwen4_server_cli.c"):
            self.assertIn("scfg.ping_ms = 10000u;", (NATIVE / name).read_text(), name)


if __name__ == "__main__":
    unittest.main()
