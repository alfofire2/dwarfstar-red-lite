"""dev87: the Anthropic Messages endpoint (POST /v1/messages) of the native server core, against the fake backend.

Request mapping onto the OpenAI request, the non-streaming and streaming answers, tool_use / tool_result, thinking, the
x-api-key header and the Anthropic error body. The real-model run with Claude Code is in docs/REDLITE_DEV87_SERVER.md.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import select
import signal
import socket
import subprocess
import tempfile
import unittest

from test_native_server import FakeServer, NATIVE, _compiler

CALL = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Rome", "days": 2}}\n</tool_call>'
WEATHER = {"name": "get_weather", "description": "Weather.", "input_schema": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}
WEATHER_OAI = {"type": "function", "function": {"name": "get_weather", "description": "Weather.", "parameters": WEATHER["input_schema"]}}


def parse_events(data: bytes) -> list[tuple[str, dict]]:
    out = []
    for block in data.decode("utf-8").split("\n\n"):
        if block.strip():
            head, body = block.split("\n", 1)
            assert head.startswith("event: ") and body.startswith("data: "), block
            event = json.loads(body[len("data: "):])
            assert head[len("event: "):] == event["type"], block
            out.append((event["type"], event))
    return out


@unittest.skipUnless(_compiler(), "no C compiler available")
class AnthropicMessagesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        prebuilt = os.environ.get("REDLITE_SERVER_FAKE_BIN")   # the sanitizer build (scripts/sanitize_offline.sh)
        binary = Path(prebuilt) if prebuilt else Path(cls.tmp.name) / "redlite-server-fake"
        if not prebuilt:
            subprocess.run(
                [_compiler(), "-O1", "-std=c11", "-D_POSIX_C_SOURCE=200809L", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
                 f"-I{NATIVE}", str(NATIVE / "redlite_native_server.c"), str(NATIVE / "redlite_native_server_fake.c"),
                 "-lm", "-pthread", "-o", str(binary)],
                check=True, capture_output=True,
            )
        key = Path(cls.tmp.name) / "key"
        key.write_text("sk-test-key\n")
        cls.srv = FakeServer(binary, "--tool-format", "json")
        cls.qwen4 = FakeServer(binary, "--tool-format", "qwen4")
        cls.keyed = FakeServer(binary, "--api-key-file", str(key))

    @classmethod
    def tearDownClass(cls):
        for s in (cls.srv, cls.qwen4, cls.keyed):
            s.stop()
        cls.tmp.cleanup()

    def msg(self, content, srv=None, path="/v1/messages", **extra):
        body = {"model": "claude-x", "max_tokens": 4096, "messages": [{"role": "user", "content": content}], **extra}
        resp, data = (srv or self.srv).request("POST", path, body)
        return resp, data

    def test_text_reply_shape(self):
        resp, data = self.msg("hi", system=[{"type": "text", "text": "x-anthropic-billing-header: cch=1"}, {"type": "text", "text": "Be brief."}])
        self.assertEqual(resp.status, 200)
        out = json.loads(data)
        self.assertTrue(out["id"].startswith("msg_"))
        self.assertEqual((out["type"], out["role"], out["model"]), ("message", "assistant", "redlite-fake-echo"))
        self.assertEqual(out["content"], [{"type": "text", "text": "Echo: hi"}])
        self.assertEqual((out["stop_reason"], out["stop_sequence"]), ("end_turn", None))
        self.assertGreater(out["usage"]["input_tokens"], 0)
        self.assertEqual(out["usage"]["output_tokens"], 3)
        # the billing line is gone from the prompt the model sees
        _, data = self.msg("__prompt__", system=[{"type": "text", "text": "x-anthropic-billing-header: cch=1"}, {"type": "text", "text": "Be brief."}])
        prompt = bytes.fromhex(json.loads(data)["content"][0]["text"]).decode()
        self.assertIn("<|im_start|>system\nBe brief.<|im_end|>", prompt)

    def test_stream_event_order_and_text(self):
        _, plain = self.msg("stream me é")
        text = json.loads(plain)["content"][0]["text"]
        resp, data = self.msg("stream me é", stream=True)
        self.assertEqual(resp.getheader("Content-Type"), "text/event-stream")
        events = parse_events(data)
        kinds = [k for k, _ in events]
        self.assertEqual(kinds[:2], ["message_start", "content_block_start"])
        self.assertEqual(kinds[-3:], ["content_block_stop", "message_delta", "message_stop"])
        self.assertTrue(set(kinds[2:-3]) == {"content_block_delta"})
        self.assertEqual(events[1][1], {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
        self.assertEqual("".join(e["delta"]["text"] for k, e in events if k == "content_block_delta"), text)
        self.assertEqual(events[-2][1]["delta"], {"stop_reason": "end_turn", "stop_sequence": None})
        self.assertGreater(events[-2][1]["usage"]["output_tokens"], 0)

    def test_tool_use_not_streaming(self):
        resp, data = self.msg("__emit__:Let me look.\n" + CALL, tools=[WEATHER, {"type": "web_search_20250305", "name": "web_search"}])
        out = json.loads(data)
        self.assertEqual(resp.status, 200, out)
        self.assertEqual(out["stop_reason"], "tool_use")
        self.assertEqual(out["content"][0], {"type": "text", "text": "Let me look."})
        block = out["content"][1]
        self.assertEqual((block["type"], block["name"], block["input"]), ("tool_use", "get_weather", {"city": "Rome", "days": 2}))
        self.assertTrue(block["id"].startswith("toolu_"))

    def test_tool_use_streaming(self):
        _, data = self.msg("__emit__:Let me look.\n" + CALL, tools=[WEATHER], stream=True)
        events = parse_events(data)
        starts = [e for k, e in events if k == "content_block_start"]
        self.assertEqual([e["index"] for e in starts], [0, 1])
        self.assertEqual(starts[1]["content_block"]["type"], "tool_use")
        self.assertEqual(starts[1]["content_block"]["input"], {})
        partial = [e["delta"]["partial_json"] for k, e in events if k == "content_block_delta" and e["delta"]["type"] == "input_json_delta"]
        self.assertEqual(json.loads("".join(partial)), {"city": "Rome", "days": 2})
        self.assertEqual([k for k, _ in events if k == "content_block_stop"], ["content_block_stop"] * 2)
        self.assertEqual(events[-2][1]["delta"]["stop_reason"], "tool_use")

    def test_tool_round_trip_prompt_equals_the_openai_one(self):
        system = [{"type": "text", "text": "Be brief."}]
        anth = [{"role": "user", "content": "Weather in Rome?"},
                {"role": "assistant", "content": [{"type": "text", "text": "Checking."},
                                                  {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Rome"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "18 C", "cache_control": {"type": "ephemeral"}},
                                             {"type": "text", "text": "__prompt__"}]}]
        resp, data = self.srv.request("POST", "/v1/messages?beta=true", {"model": "m", "max_tokens": 1000000, "system": system, "tools": [WEATHER], "messages": anth})
        self.assertEqual(resp.status, 200, data)
        got = json.loads(data)["content"][0]["text"]
        oai = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Rome?"},
               {"role": "assistant", "content": "Checking.", "tool_calls": [
                   {"id": "toolu_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Rome\"}"}}]},
               {"role": "tool", "tool_call_id": "toolu_1", "content": "18 C"}, {"role": "user", "content": "__prompt__"}]
        resp, data = self.srv.request("POST", "/v1/chat/completions", {"model": "m", "max_tokens": 1000000, "tools": [WEATHER_OAI], "messages": oai})
        self.assertEqual(got, json.loads(data)["choices"][0]["message"]["content"])

    def test_system_message_inside_the_conversation(self):
        """Claude Code 2.1 sends {"role": "system"} messages among the turns; a tool_result there is refused."""
        anth = [{"role": "user", "content": "Hi"}, {"role": "system", "content": [{"type": "text", "text": "Reminder."}]},
                {"role": "user", "content": "__prompt__"}]
        resp, data = self.srv.request("POST", "/v1/messages", {"model": "m", "max_tokens": 1000000, "messages": anth})
        self.assertEqual(resp.status, 200, data)
        got = json.loads(data)["content"][0]["text"]
        oai = [{"role": "user", "content": "Hi"}, {"role": "system", "content": "Reminder."}, {"role": "user", "content": "__prompt__"}]
        resp, data = self.srv.request("POST", "/v1/chat/completions", {"model": "m", "max_tokens": 1000000, "messages": oai})
        self.assertEqual(got, json.loads(data)["choices"][0]["message"]["content"])
        bad = [{"role": "system", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "x"}]}, {"role": "user", "content": "Hi"}]
        resp, data = self.srv.request("POST", "/v1/messages", {"model": "m", "max_tokens": 10, "messages": bad})
        self.assertEqual(resp.status, 400, data)

    def test_x_api_key_and_error_body(self):
        key = {"x-api-key": "sk-test-key"}
        body = {"model": "m", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}
        self.assertEqual(self.keyed.request("POST", "/v1/messages", body, headers=key)[0].status, 200)
        self.assertEqual(self.keyed.request("POST", "/v1/messages", body, headers={"Authorization": "Bearer sk-test-key"})[0].status, 200)
        self.assertEqual(self.keyed.request("POST", "/v1/chat/completions", body, headers={"X-API-KEY": "sk-test-key"})[0].status, 200)
        resp, data = self.keyed.request("POST", "/v1/messages", body, headers={"x-api-key": "wrong"})
        self.assertEqual(resp.status, 401)
        err = json.loads(data)
        self.assertEqual(err["type"], "error")
        self.assertEqual(err["error"]["type"], "authentication_error")
        self.assertEqual(self.keyed.request("POST", "/v1/messages", body)[0].status, 401)

    def test_count_tokens_and_get_is_refused(self):
        resp, data = self.msg("hi", path="/v1/messages/count_tokens?beta=true")
        self.assertEqual(resp.status, 200, data)
        self.assertGreater(json.loads(data)["input_tokens"], 0)
        self.assertEqual(self.srv.request("GET", "/v1/messages")[0].status, 405)

    def test_image_block_becomes_text(self):
        for block, note in (({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}},
                             "[image omitted: this server cannot read images]"),
                            ({"type": "mystery"}, "[mystery content omitted]")):
            resp, data = self.msg([block])
            self.assertEqual(resp.status, 200, data)
            self.assertIn(note, json.loads(data)["content"][0]["text"])

    def test_max_tokens_and_stop_sequence(self):
        out = json.loads(self.msg("a long enough reply", max_tokens=2)[1])
        self.assertEqual(out["stop_reason"], "max_tokens")
        out = json.loads(self.msg("up to here, then more", stop_sequences=["then"])[1])
        self.assertEqual((out["stop_reason"], out["stop_sequence"], out["content"][0]["text"]), ("stop_sequence", "then", "Echo: up to here, "))

    def test_context_error_keeps_its_message(self):
        resp, data = self.msg("__too_long__")
        self.assertEqual(resp.status, 400)
        err = json.loads(data)["error"]
        self.assertEqual(err["type"], "invalid_request_error")
        self.assertIn("prompt is too long", err["message"])

    def test_thinking_blocks_stream_and_disable(self):
        resp, data = self.msg("__emit__:plan it</think>done", srv=self.qwen4)
        out = json.loads(data)
        self.assertEqual(out["content"], [{"type": "thinking", "thinking": "plan it", "signature": ""}, {"type": "text", "text": "done"}])
        events = parse_events(self.msg("__emit__:plan it</think>done", srv=self.qwen4, stream=True)[1])
        starts = [e["content_block"]["type"] for k, e in events if k == "content_block_start"]
        self.assertEqual(starts, ["thinking", "text"])
        self.assertEqual([k for k, _ in events].count("content_block_stop"), 2)
        self.assertEqual("".join(e["delta"]["thinking"] for k, e in events if k == "content_block_delta" and e["delta"]["type"] == "thinking_delta"), "plan it")
        # thinking disabled: the prompt closes the think section and the reply is all text
        _, data = self.msg("__prompt__", srv=self.qwen4, thinking={"type": "disabled"})
        out = json.loads(data)
        self.assertEqual([b["type"] for b in out["content"]], ["text"])
        self.assertTrue(bytes.fromhex(out["content"][0]["text"]).decode().endswith("<think></think>"))

    def test_pings_while_the_prompt_is_read(self):
        """dev87: pi drops a request that stays silent for 300 s (docs/REDLITE_DEV87_CONTEXT.md)."""
        for on in (True, False):
            srv = FakeServer(self.srv.proc.args[0], "--prefill-ms", "500", *(["--ping-ms", "100"] if on else []))
            try:
                for path in ("/v1/messages", "/v1/chat/completions"):
                    body = {"model": "m", "max_tokens": 50, "stream": True, "messages": [{"role": "user", "content": "hi"}]}
                    text = srv.request("POST", path, body)[1].decode()
                    ping = 'event: ping\ndata: {"type":"ping"}\n\n' if "messages" in path else ": ping\n\n"
                    self.assertEqual(text.count(ping) >= 2, on, text)
                    self.assertNotIn(ping, text[text.index("Ech"):])          # none once text flows
                    self.assertEqual(text.count("message_start") if "messages" in path else text.count('"role":"assistant"'), 2 if "messages" in path else 1)
                    body["stream"] = False
                    self.assertIn("Echo: hi", srv.request("POST", path, body)[1].decode())   # a plain answer has no ping
                    self.assertNotIn("ping", srv.request("POST", path, body)[1].decode())
            finally:
                srv.stop()

    # dev87: a streaming request waiting in the queue hears the headers and pings too. The request ahead of it is not
    # streaming, so its socket stays unreadable until it has finished.
    PATHS = (("/v1/chat/completions", ": ping\n\n"), ("/v1/messages", 'event: ping\ndata: {"type":"ping"}\n\n'))

    def send(self, srv, path, content="hi", stream=True):
        body = json.dumps({"model": "m", "max_tokens": 50, "stream": stream,
                           "messages": [{"role": "user", "content": content}]}).encode()
        sock = socket.create_connection(("127.0.0.1", srv.port), timeout=10)
        self.addCleanup(sock.close)
        srv.send_queued(lambda: sock.sendall(b"POST %s HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s"
                                             % (path.encode(), len(body), body)))
        return sock

    def read(self, sock, until: str | None = None) -> str:
        data = b""
        while until is None or until.encode() not in data:
            chunk = sock.recv(4096)
            if not chunk:
                self.assertIsNone(until, data)
                break
            data += chunk
        return data.decode()

    def server(self, *args):
        srv = FakeServer(self.srv.proc.args[0], *args)
        self.addCleanup(srv.stop)
        return srv

    def test_queued_stream_is_pinged(self):
        srv = self.server("--prefill-ms", "800", "--ping-ms", "100")
        for path, ping in self.PATHS:
            ahead = self.send(srv, path, stream=False)
            queued = self.send(srv, path)
            early = self.read(queued, ping)
            self.assertEqual(select.select([ahead], [], [], 0)[0], [], "pinged only after the request ahead had finished")
            self.assertEqual(srv.request("GET", "/health")[0].status, 200)
            plain = self.send(srv, path, stream=False)   # queued, not streaming: nothing early, a normal answer
            self.assertEqual(select.select([plain], [], [], 0.25)[0], [])
            text = early + self.read(queued)
            self.assertEqual(text.count("HTTP/1.1"), 1, text)
            head, body = text.split("\r\n\r\n", 1)
            self.assertIn("200 OK", head)
            if "messages" in path:
                events = parse_events(body.encode())
                self.assertEqual([k for k, _ in events].count("message_start"), 1)
                self.assertEqual((events[0][0], events[-1][0]), ("message_start", "message_stop"))
                self.assertEqual("".join(e["delta"]["text"] for k, e in events if k == "content_block_delta"), "Echo: hi")
            else:
                self.assertEqual(body.count('"role":"assistant"'), 1, body)
                self.assertEqual(len(set(re.findall(r'"id":"([^"]+)"', body))), 1, body)
                self.assertTrue(body.endswith("data: [DONE]\n\n"), body)
            answer = self.read(plain)
            self.assertIn("200 OK", answer)
            self.assertNotIn("ping", answer)
            self.assertIn("Echo: hi", answer)

    def test_queued_stream_without_pings_is_unchanged(self):
        srv = self.server("--prefill-ms", "400", "--ping-ms", "0")
        for path, _ in self.PATHS:
            alone = self.read(self.send(srv, path))
            ahead = self.send(srv, path, stream=False)
            queued = self.send(srv, path)
            self.assertEqual(select.select([queued, ahead], [], [], 0.25)[0], [])
            same = lambda t: re.sub(r'(chatcmpl-redlite-|msg_)[0-9a-f-]+|"created":\d+|"cached_tokens":\d+', "", t)
            self.assertEqual(same(self.read(queued)), same(alone))

    def test_queued_stream_fails_on_the_open_stream(self):
        for path, ping in self.PATHS:   # found too long only when it runs; then: still queued at shutdown
            anthropic = "messages" in path
            srv = self.server("--prefill-ms", "600", "--ping-ms", "100")
            self.send(srv, path, stream=False)
            late = self.read(self.send(srv, path, "__too_long__"))
            self.assertIn("prompt is too long", late)
            self.assertIn("invalid_request_error", late)
            self.send(srv, path, stream=False)
            queued = self.send(srv, path)
            early = self.read(queued, ping)
            srv.proc.send_signal(signal.SIGINT)
            down = early + self.read(queued)
            self.assertIn("server is shutting down", down)
            self.assertIn("overloaded_error" if anthropic else '"type":"server_error"', down)
            for text in (late, down):
                self.assertEqual(text.count("HTTP/1.1"), 1, text)
                self.assertIn("200 OK", text)
                if anthropic:
                    self.assertEqual(parse_events(text.split("\r\n\r\n", 1)[1].encode())[-1][0], "error")
            self.assertEqual(srv.stop(), 0)

    def test_queued_client_that_leaves_is_skipped(self):
        srv = self.server("--prefill-ms", "600", "--ping-ms", "100")
        ahead = self.send(srv, "/v1/chat/completions", stream=False)
        gone = self.send(srv, "/v1/chat/completions")
        self.read(gone, ": ping")
        gone.close()
        self.assertIn("Echo: hi", self.read(ahead))
        self.assertIn("Echo: next", self.read(self.send(srv, "/v1/chat/completions", "next", stream=False)))
        srv.proc.send_signal(signal.SIGINT)
        srv.proc.wait(timeout=10)
        log = srv.proc.stderr.read()
        left = re.search(r"request (\d+): client closed the connection while queued", log)   # /health polls take numbers too
        self.assertIsNotNone(left, log)
        self.assertNotIn(f"request {left[1]}: prompt=", log)


if __name__ == "__main__":
    unittest.main()
