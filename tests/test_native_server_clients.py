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

    # ---- A2

    IMAGE = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}
    IMAGE_URL = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    NO_IMAGE = "[image omitted: this server cannot read images]"
    NO_DOC = "[document omitted: this server cannot read documents]"

    def prompt_of(self, srv, path, messages=(), **extra) -> str:
        """The prompt the model would read for these messages plus a user message "__prompt__"."""
        resp, data = self.post(srv, path, messages=[*messages, {"role": "user", "content": "__prompt__"}], **extra)
        self.assertEqual(resp.status, 200, data)
        out = json.loads(data)
        if path == MESSAGES:
            block = out["content"][0]
            text = block.get("text") or block["thinking"]
        else:
            msg = out["choices"][0]["message"]
            text = msg["content"] or msg["reasoning_content"]
        return bytes.fromhex(text).decode()

    def test_images_in_a_user_message_become_a_line_of_text(self):
        srv = self.server()
        want = f"<|im_start|>user\nLook:\n{self.NO_IMAGE}\nWhat is it?<|im_end|>\n"
        for path, image in ((CHAT, self.IMAGE_URL), (MESSAGES, self.IMAGE)):
            content = [{"type": "text", "text": "Look:"}, image, {"type": "text", "text": "What is it?"}]
            self.assertIn(want, self.prompt_of(srv, path, [{"role": "user", "content": content}, {"role": "assistant", "content": "ok"}]))
            _, data = self.post(srv, path, [image])   # nothing but an image
            self.assertIn(f"Echo: {self.NO_IMAGE}", data.decode())

    def test_tool_result_with_only_non_text_parts(self):
        srv = self.server()
        anth = [{"role": "user", "content": "Go"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "get_weather", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": [
                    self.IMAGE, {"type": "document", "source": {}}, {"type": "tool_reference", "tool_name": "x"}]}]}]
        self.assertIn(f"{self.NO_IMAGE}\n{self.NO_DOC}\n[tool_reference content omitted]\n", self.prompt_of(srv, MESSAGES, anth))
        oai = [{"role": "user", "content": "Go"},
               {"role": "assistant", "content": None, "tool_calls": [
                   {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}]},
               {"role": "tool", "tool_call_id": "c1", "content": [self.IMAGE_URL, {"type": "input_audio", "input_audio": {}}]}]
        self.assertIn(f"{self.NO_IMAGE}\n[input_audio content omitted]\n", self.prompt_of(srv, CHAT, oai))

    def test_malformed_blocks_are_still_refused(self):
        srv = self.server()
        for block in ({"text": "x"}, {"type": "text"}, {"type": 5}, {"type": "tool_use", "name": "f", "input": {}},
                      {"type": "thinking", "thinking": "x"}, {"type": "tool_result", "content": "x"}):
            self.assertEqual(self.post(srv, MESSAGES, [block])[0].status, 400, block)
        self.assertEqual(self.post(srv, CHAT, [{"type": 5}])[0].status, 400)

    def test_a_turn_after_an_image_reuses_the_state(self):
        for path, image in ((CHAT, self.IMAGE_URL), (MESSAGES, self.IMAGE)):
            srv = self.server()
            first = [{"role": "user", "content": [image]}]
            self.post(srv, path, messages=first)
            self.post(srv, path, messages=first + [{"role": "assistant", "content": f"Echo: {self.NO_IMAGE}"},
                                                   {"role": "user", "content": "next"}])
            cached = re.findall(r"request \d+: prompt=\d+ cached=(\d+)", self.log(srv))
            self.assertEqual(cached[0], "0")
            self.assertGreater(int(cached[1]), 0)

    def test_defer_loading_is_ignored(self):
        srv = self.server()
        self.assertEqual(self.prompt_of(srv, MESSAGES, tools=[{**WEATHER, "defer_loading": True}]),
                         self.prompt_of(srv, MESSAGES, tools=[WEATHER]))


    def test_large_bodies(self):
        srv = self.server()
        for path, image in ((CHAT, self.IMAGE_URL), (MESSAGES, self.IMAGE)):
            image = json.loads(json.dumps(image).replace("AA==", "A" * (9 << 20)))   # more than the 8 MiB of before
            resp, data = self.post(srv, path, [image])
            self.assertEqual(resp.status, 200, data[:200])
            self.assertIn(f"Echo: {self.NO_IMAGE}", data.decode())
            resp, data = srv.request("POST", path, raw=b" " * (33 << 20))
            self.assertEqual(resp.status, 413)   # readable, not a reset connection
            self.assertEqual(json.loads(data)["error"]["type"], "request_too_large" if path == MESSAGES else "invalid_request_error")

    def test_nul_in_a_string_becomes_a_replacement_character(self):
        srv = self.server()
        turns = [{"role": "user", "content": "a\x00b"}, {"role": "assistant", "content": "ok"}]
        for path in (CHAT, MESSAGES):
            self.assertIn("a\ufffdb<|im_end|>", self.prompt_of(srv, path, turns))

    def test_refused_requests_are_in_the_log_without_the_key(self):
        key = Path(self.tmp.name) / "key"
        key.write_text("sk-test-key\n")
        srv = self.server("--api-key-file", str(key))
        auth = {"x-api-key": "sk-test-key"}
        for path in (CHAT, MESSAGES):
            self.post(srv, path, 5, headers=auth)   # content is neither a string nor an array
        srv.request("GET", "/nowhere?q=private", headers=auth)
        self.post(srv, CHAT, "hi", headers={"Authorization": "Bearer sk-wrong"})
        log = self.log(srv)
        for line in (f"POST {CHAT} 400: ", f"POST {MESSAGES} 400: ", "GET /nowhere 404: unknown endpoint", f"POST {CHAT} 401: invalid API key"):
            self.assertIn("[redlite-server] refused " + line, log)
        for word in ("sk-test-key", "sk-wrong", "private"):
            self.assertNotIn(word, log)


if __name__ == "__main__":
    unittest.main()
