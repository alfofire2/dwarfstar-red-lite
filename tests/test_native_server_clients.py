"""dev88 track A: what agent clients expect of the native server core, against the fake backend (no model).

docs/REDLITE_DEV88_CLIENTS.md says what each test is for. The same requests through the official SDKs:
tests/test_native_server_sdk.py.
"""
from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import re
import select
import signal
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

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
        def send():
            sock.sendall(b"POST %s HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s" % (path.encode(), len(data), data))
        if path in (CHAT, MESSAGES):
            srv.send_queued(send)
        else:
            send()
            time.sleep(0.05)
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
        # over 6.6 s of text, then a call of about 0.6 s: a tenth of --ping-ms. With 2000 ms and 2.4 s of text GitHub's
        # macOS runner, under ASan, took over 2 s for the call and sent one ping
        srv = self.server("--token-delay-ms", "20", "--ping-ms", "6000")
        text = self.post(srv, CHAT, "__emit__:" + "a" * 990 + "\n" + CALL, tools=[WEATHER_OAI], stream=True)[1].decode()
        self.assertEqual(text.count(PINGS[CHAT]), 0, text)

    def test_no_pings_when_they_are_off(self):
        srv = self.server("--token-delay-ms", "5")
        text = self.post(srv, MESSAGES, "__emit__:" + CALL, tools=[WEATHER], stream=True)[1].decode()
        self.assertNotIn("ping", text)

    def test_both_server_sources_set_the_ping_interval(self):
        """Matches lines of the source text; nothing is run."""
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
        self.assertEqual(self.post(srv, MESSAGES, "hi", system=[self.IMAGE])[0].status, 400)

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

    def test_a_nul_in_a_call_the_model_writes_is_sent_as_written(self):
        srv = self.server()   # a structured call would hand the tool U+FFFD and render it back: not what was written
        call = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "a\\u0000b"}}\n</tool_call>'
        message = json.loads(self.post(srv, CHAT, "__emit__:" + call, tools=[WEATHER_OAI])[1])["choices"][0]["message"]
        self.assertEqual((message["content"], message.get("tool_calls")), (call, None))

    def test_the_log_line_has_no_control_character_and_no_empty_field(self):
        srv = self.server()
        for line in (b"GET /a\x7f\xc2\x9bb HTTP/1.1", b"nonsense"):
            with socket.create_connection(("127.0.0.1", srv.port), timeout=10) as sock:
                sock.sendall(line + b"\r\n\r\n")
                while sock.recv(4096):
                    pass
        log = self.log(srv)
        self.assertIn("refused GET /a???b 404: ", log)
        self.assertIn("refused - - 400: ", log)

    def test_refused_requests_are_in_the_log_without_the_key(self):
        key = Path(self.tmp.name) / "key"
        key.write_text("sk-test-key\n")
        srv = self.server("--api-key-file", str(key))
        auth = {"x-api-key": "sk-test-key"}
        for path in (CHAT, MESSAGES):
            self.post(srv, path, 5, headers=auth)   # content is neither a string nor an array
        srv.request("GET", "/nowhere?q=private", headers=auth)
        self.post(srv, CHAT, "hi", headers={"Authorization": "Bearer sk-wrong"})
        srv.request("GET", CHAT, headers=auth)
        log = self.log(srv)
        for line in (f"POST {CHAT} 400: ", f"POST {MESSAGES} 400: ", "GET /nowhere 404: unknown endpoint", f"POST {CHAT} 401: invalid API key",
                     f"GET {CHAT} 405: use POST"):
            self.assertIn("[redlite-server] refused " + line, log)
        for word in ("sk-test-key", "sk-wrong", "private"):
            self.assertNotIn(word, log)

    # ---- A3

    def test_overflow_wording_on_both_apis(self):
        srv = self.server()
        for path in (CHAT, MESSAGES):
            resp, data = self.post(srv, path, "__too_long__")
            err = json.loads(data)["error"]
            self.assertEqual((resp.status, err["type"]), (400, "invalid_request_error"))
            m = re.match(r"prompt is too long: (\d+) tokens > (\d+) maximum; .*--context", err["message"])
            self.assertTrue(m, err)
            self.assertGreater(int(m[1]), int(m[2]))
            if path == CHAT:
                self.assertEqual(err["code"], "context_length_exceeded")

    def test_overflow_of_a_queued_stream_is_an_error_event(self):
        srv = self.server("--prefill-ms", "600", "--ping-ms", "100")
        for path in (CHAT, MESSAGES):
            self.open(srv, path, "ahead")
            resp, data = self.post(srv, path, "__too_long__", stream=True)
            self.assertEqual(resp.status, 200)
            last = data.decode().replace(PINGS[path], "").rstrip("\n").split("\n\n")[-1]
            self.assertEqual(last.startswith("event: error\n"), path == MESSAGES, last)
            err = json.loads(last.split("data: ", 1)[1])["error"]
            self.assertEqual(err["type"], "invalid_request_error")
            self.assertRegex(err["message"], r"^prompt is too long: \d+ tokens > \d+ maximum; ")
            if path == CHAT:
                self.assertEqual(err["code"], "context_length_exceeded")

    def test_both_server_sources_hold_the_same_overflow_lines(self):
        """Matches lines of the source text; nothing is run."""
        for name in ("redlite_native_server_cli.c", "redlite_native_qwen4_server_cli.c"):
            text = (NATIVE / name).read_text()
            for line in ("if ((uint32_t)needed >= context) {",
                         '"prompt is too long: %d tokens > %u maximum; start the server with a larger --context", needed, context - 1u);',
                         "const uint32_t max_tokens = req->max_tokens < context - (uint32_t)needed ? req->max_tokens : context - (uint32_t)needed;"):
                self.assertIn(line, text, name)
            self.assertNotIn("generated >= req->max_tokens", text, name)   # the loops stop at the context's end

    def test_effort_levels_of_other_scales(self):
        srv = self.server("--tool-format", "qwen4")
        def effort(path, **extra):
            return re.search(r"Reasoning effort is set to (\w+)\.", self.prompt_of(srv, path, **extra))[1]
        for sent, used in {"none": "off", "minimal": "low", "low": "low", "medium": "high", "high": "high",
                           "xhigh": "xhigh", "max": "xhigh"}.items():
            self.assertEqual(effort(CHAT, reasoning_effort=sent), used, sent)
        for sent, used in {"minimal": "low", "low": "low", "medium": "high", "xhigh": "xhigh", "max": "xhigh", "odd": "high"}.items():
            self.assertEqual(effort(MESSAGES, output_config={"effort": sent}), used, sent)
        self.assertEqual(effort(CHAT, reasoning_effort="medium", chat_template_kwargs={"enable_thinking": False}), "off")

    def test_the_thinking_conflict_names_the_level_that_was_sent(self):
        srv = self.server("--tool-format", "qwen4")
        for sent in ("minimal", "max", "high"):
            resp, data = self.post(srv, CHAT, "hi", reasoning_effort=sent, chat_template_kwargs={"enable_thinking": False})
            self.assertEqual(resp.status, 400)
            self.assertIn(f"with reasoning_effort={sent}.", json.loads(data)["error"]["message"])

    def test_unknown_effort_lists_the_levels(self):
        srv = self.server("--tool-format", "qwen4")
        resp, data = self.post(srv, CHAT, "hi", reasoning_effort="turbo")
        self.assertEqual(resp.status, 400)
        self.assertIn("supported levels: low, high, xhigh", json.loads(data)["error"]["message"])

    # ---- A4

    P1 = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    P2 = P1 + "Echo: hi<|im_end|>\n<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n"
    TURN2 = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Echo: hi"}, {"role": "user", "content": "next"}]

    def test_anthropic_usage_splits_the_reused_tokens(self):
        reused = len(self.P1) + len("Echo: hi")
        def usage(new, cached, output):
            return {"input_tokens": new, "cache_creation_input_tokens": 0, "cache_read_input_tokens": cached, "output_tokens": output}
        srv = self.server()
        self.assertEqual(json.loads(self.post(srv, MESSAGES, "hi")[1])["usage"], usage(len(self.P1), 0, 3))
        self.assertEqual(json.loads(self.post(srv, MESSAGES, messages=self.TURN2)[1])["usage"], usage(len(self.P2) - reused, reused, 4))
        srv = self.server()
        self.post(srv, MESSAGES, "hi")
        events = parse_events(self.post(srv, MESSAGES, messages=self.TURN2, stream=True)[1])
        self.assertEqual(events[0][1]["message"]["usage"], usage(len(self.P2) - reused, reused, 0))
        self.assertEqual(events[-2][1]["usage"], usage(len(self.P2) - reused, reused, 4))

    def test_message_start_of_a_queued_stream_has_no_count_yet(self):
        srv = self.server("--prefill-ms", "600", "--ping-ms", "100")
        self.open(srv, MESSAGES, "ahead")
        events = parse_events(self.post(srv, MESSAGES, "hi", stream=True)[1])
        self.assertEqual(events[0][1]["message"]["usage"]["input_tokens"], 0)
        self.assertEqual(events[-2][1]["usage"]["input_tokens"], len(self.P1))

    def test_message_start_sent_by_a_ping_during_the_prefill_has_the_count(self):
        srv = self.server("--prefill-ms", "600", "--ping-ms", "100")
        self.post(srv, MESSAGES, "hi")
        events = parse_events(self.post(srv, MESSAGES, messages=self.TURN2, stream=True)[1])
        self.assertEqual(events[1][0], "ping")
        reused = len(self.P1) + len("Echo: hi")
        usage = events[0][1]["message"]["usage"]
        self.assertEqual((usage["input_tokens"], usage["cache_read_input_tokens"]), (len(self.P2) - reused, reused))

    def test_include_usage_adds_a_chunk_without_choices(self):
        srv = self.server()
        events, done = parse_sse(self.post(srv, CHAT, "hi", stream=True, stream_options={"include_usage": True})[1])
        self.assertTrue(done)
        self.assertEqual(events[-1]["choices"], [])
        self.assertEqual(events[-1]["usage"], {"prompt_tokens": len(self.P1), "completion_tokens": 3, "total_tokens": len(self.P1) + 3,
                                               "prompt_tokens_details": {"cached_tokens": 0}})
        self.assertEqual(events[-2]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(events[-2]["usage"], events[-1]["usage"])
        self.assertEqual({e["id"] for e in events}, {events[0]["id"]})
        for options in ({"include_usage": False}, {}, None, "x"):
            events, _ = parse_sse(self.post(srv, CHAT, "hi", stream=True, stream_options=options)[1])
            self.assertEqual(events[-1]["choices"][0]["finish_reason"], "stop", options)

    # ---- A5

    MODEL = {"id": "redlite-fake-echo", "object": "model", "created": 0, "owned_by": "redlite", "type": "model",
             "display_name": "redlite-fake-echo", "created_at": "1970-01-01T00:00:00Z", "context_length": 32768,
             "max_completion_tokens": 32768, "default_max_tokens": 256}

    def test_both_server_sources_fill_the_backend_fields(self):
        """Matches lines of the source text; nothing is run."""
        for name in ("redlite_native_server_cli.c", "redlite_native_qwen4_server_cli.c"):
            fields = re.search(r"rl_server_backend backend = \{(.*?)\};", (NATIVE / name).read_text(), re.S)[1]
            for field in (".ctx = ", ".model_id = ", ".generate = ", ".tool_format = ", ".context = ", ".version = REDLITE_VERSION"):
                self.assertIn(field, fields, name)

    def test_models_list_and_one_model(self):
        srv = self.server()
        self.assertEqual(json.loads(srv.request("GET", "/v1/models?limit=1000")[1]),
                         {"object": "list", "data": [self.MODEL], "first_id": self.MODEL["id"], "last_id": self.MODEL["id"], "has_more": False})
        self.assertEqual(json.loads(srv.request("GET", "/v1/models/redlite-fake-echo")[1]), self.MODEL)
        for path, status in (("/v1/models/nope", 404), ("/v1/models/", 404), ("/v1/modelsx", 404)):
            resp, data = srv.request("GET", path)
            self.assertEqual((resp.status, json.loads(data)["error"]["type"]), (status, "invalid_request_error"), path)
            self.assertNotIn("type", json.loads(data))
        self.assertEqual(json.loads(srv.request("GET", "/v1/models/nope")[1])["error"]["message"], 'model "nope" not found')
        self.assertEqual(srv.request("POST", "/v1/models/redlite-fake-echo", {})[0].status, 405)
        resp, data = srv.request("DELETE", "/v1/models", headers={"anthropic-version": "2023-06-01"})
        out = json.loads(data)
        self.assertEqual((resp.status, out["type"], out["error"]["message"]), (405, "error", "use GET"))

    def test_model_errors_take_the_shape_of_the_client(self):
        key = Path(self.tmp.name) / "key"
        key.write_text("sk-test-key\n")
        srv = self.server("--api-key-file", str(key))
        anth = {"anthropic-version": "2023-06-01"}
        resp, data = srv.request("GET", "/v1/models/nope", headers={**anth, "x-api-key": "sk-test-key"})
        self.assertEqual((resp.status, json.loads(data)["type"], json.loads(data)["error"]["type"]), (404, "error", "not_found_error"))
        resp, data = srv.request("GET", "/v1/models", headers=anth)
        self.assertEqual((resp.status, json.loads(data)["error"]["type"]), (401, "authentication_error"))
        resp, data = self.post(srv, CHAT, "hi", headers=anth)   # the chat route keeps its own shape
        self.assertEqual((resp.status, json.loads(data)["error"]["code"]), (401, "invalid_api_key"))
        resp, data = self.post(srv, CHAT, "hi", headers={**anth, "x-api-key": "sk-test-key"})
        self.assertEqual(json.loads(data)["choices"][0]["message"]["content"], "Echo: hi")

    def test_health_says_what_runs_and_how_busy_it_is(self):
        srv = self.server("--token-delay-ms", "50")
        _, data = srv.request("GET", "/health")
        self.assertTrue(data.startswith(b'{"status":"ok","version":"'), data)
        health = json.loads(data)
        self.assertTrue(health.pop("version"))
        self.assertEqual(health, {"status": "ok", "model": "redlite-fake-echo", "context": 32768, "loaded": True, "queued": 0, "running": False})
        for _ in range(2):
            self.open(srv, CHAT, "x" * 600)   # 10 s each: one runs, one waits
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and (health["queued"], health["running"]) != (1, True):
            health = json.loads(srv.request("GET", "/v1/health")[1])
        self.assertEqual((health["queued"], health["running"]), (1, True))

    # ---- A6

    COUNT = "/v1/messages/count_tokens"

    def count(self, srv, content=None, **extra) -> int:
        resp, data = self.post(srv, self.COUNT, content, **extra)
        self.assertEqual(resp.status, 200, data)
        out = json.loads(data)
        self.assertEqual(list(out), ["input_tokens"])
        return out["input_tokens"]

    def test_count_parses_and_renders_a_body_like_a_generation(self):
        """In the fake both sides are the length of the same rendered prompt: this checks parsing and rendering, not token
        counts (those are compared on a model by scripts/dev/qwen4_server_check.py)."""
        bodies = [{"content": "hi"}, {"content": "hi", "system": "Be brief.", "tools": [WEATHER]},
                  {"content": [self.IMAGE, {"type": "text", "text": "è"}]}, {"content": "hi", "thinking": {"type": "disabled"}},
                  {"messages": self.TURN2}]
        for fmt in ("json", "qwen4"):
            srv = self.server("--tool-format", fmt)
            for body in bodies:
                usage = json.loads(self.post(srv, MESSAGES, **body)[1])["usage"]
                self.assertEqual(self.count(srv, **body), usage["input_tokens"] + usage["cache_read_input_tokens"], (fmt, body))

    def test_count_leaves_the_state_alone(self):
        srv = self.server()
        self.post(srv, MESSAGES, "hi")
        self.count(srv, "something else")
        self.assertGreater(json.loads(self.post(srv, MESSAGES, messages=self.TURN2)[1])["usage"]["cache_read_input_tokens"], 0)

    def test_count_answers_while_a_generation_runs(self):
        srv = self.server("--token-delay-ms", "50")
        self.open(srv, CHAT, "x" * 600)   # 10 s
        time.sleep(0.2)
        t0 = time.monotonic()
        self.count(srv, "hi")
        self.assertLess(time.monotonic() - t0, 2.0)

    def slow_counts(self, ms) -> FakeServer:
        with mock.patch.dict(os.environ, {"REDLITE_FAKE_COUNT_MS": str(ms)}):
            return self.server()

    def open_count(self, srv) -> socket.socket:
        sock = self.open(srv, self.COUNT, "hi")
        time.sleep(0.2)   # accepted and handed to its thread
        return sock

    def status_of(self, sock) -> bytes:
        data = b""
        while chunk := sock.recv(4096):
            data += chunk
        return data.split(b"\r\n", 1)[0]

    def test_health_answers_while_a_count_runs(self):
        srv = self.slow_counts(6000)
        counting = self.open_count(srv)
        t0 = time.monotonic()
        self.assertEqual(srv.request("GET", "/health")[0].status, 200)
        self.assertLess(time.monotonic() - t0, 3.0)
        self.assertEqual(self.status_of(counting), b"HTTP/1.1 200 OK")

    def test_at_most_two_counts_run_at_once(self):
        srv = self.slow_counts(1000)
        answers = self.together(6, lambda: self.post(srv, self.COUNT, "hi"))
        self.assertEqual(sorted(resp.status for resp, _ in answers), [200, 200, 503, 503, 503, 503])
        for resp, data in answers:
            if resp.status == 503:
                self.assertEqual((json.loads(data)["type"], json.loads(data)["error"]["type"]), ("error", "overloaded_error"))
        self.open_count(srv), self.open_count(srv)   # both slots are free again, and busy when SIGINT comes
        srv.proc.send_signal(signal.SIGINT)
        self.assertEqual(srv.proc.wait(timeout=10), 0)
        self.assertIn(f"refused POST {self.COUNT} 503: ", srv.proc.stderr.read())

    def together(self, n, call) -> list:
        """n threads that call at the same moment; their results (an exception stands for its result)."""
        barrier, results = threading.Barrier(n), []

        def run():
            barrier.wait()
            try:
                results.append(call())
            except (OSError, http.client.HTTPException) as e:
                results.append(e)

        threads = [threading.Thread(target=run) for _ in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        self.assertEqual(len(results), n)
        return results

    def test_a_count_in_progress_is_answered_before_the_server_exits(self):
        srv = self.slow_counts(800)
        counting = self.open_count(srv)
        srv.proc.send_signal(signal.SIGINT)
        self.assertEqual(self.status_of(counting), b"HTTP/1.1 200 OK")
        self.assertEqual(srv.proc.wait(timeout=10), 0)

    def test_count_refuses_a_prompt_far_longer_than_the_context(self):
        srv = self.server()   # context 32768: 8 bytes per token is 256 KiB, below the floor of 1 MiB
        self.assertGreater(self.count(srv, "x" * 1048000), 1048000)
        resp, data = self.post(srv, self.COUNT, "x" * 1049000)
        err = json.loads(data)["error"]
        self.assertEqual((resp.status, err["type"]), (413, "request_too_large"))
        self.assertIn("1048576", err["message"])

    def test_a_backend_without_a_tokenizer_answers_404(self):
        srv = self.server("--no-count-tokens")
        self.assertEqual(self.post(srv, self.COUNT, "hi")[0].status, 404)

    def test_count_request_forms(self):
        srv = self.server()
        self.assertGreater(self.count(srv, messages=self.TURN2[:2]), 0)   # the last message is the assistant's
        self.assertEqual(self.post(srv, MESSAGES, messages=self.TURN2[:2])[0].status, 400)
        self.assertGreater(self.count(srv, "__too_long__"), 0)
        self.assertEqual(srv.request("GET", self.COUNT)[0].status, 405)
        resp, data = self.post(srv, self.COUNT, messages=[])
        self.assertEqual((resp.status, json.loads(data)["error"]["type"]), (400, "invalid_request_error"))

    def test_both_server_sources_give_a_token_counter(self):
        """Matches lines of the source text; nothing is run."""
        for name, spans in (("redlite_native_server_cli.c", False), ("redlite_native_qwen4_server_cli.c", True)):
            text = (NATIVE / name).read_text()
            self.assertIn(".count_tokens = ", text, name)
            body = re.search(r"\nstatic int \w+_count_tokens\(.*?\n}\n", text, re.S)[0]
            self.assertEqual("rl_tokenizer_encode_spans(" in body, spans, name)
            self.assertNotRegex(body, r"c->(m|info)\b")

    def test_mutated_anthropic_bodies_get_200_or_400(self):
        import random
        rng = random.Random(88)
        srv = self.server("--tool-format", "qwen4")
        seed = json.dumps({"max_tokens": 3, "system": [{"type": "text", "text": "s"}], "tools": [WEATHER], "messages": [
            {"role": "user", "content": [self.IMAGE, {"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "t"}, {"type": "tool_use", "id": "a", "name": "f", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": [self.IMAGE]}]}]}).encode()
        for i in range(300):
            body = bytearray(seed)
            for _ in range(rng.randint(1, 4)):
                at = rng.randrange(len(body))
                if rng.random() < 0.5:
                    del body[at:at + rng.randint(1, 8)]
                else:
                    body[at:at] = bytes([rng.choice(b'{}[]",:\\0129eE-.tfn \x00\xff')])
            resp, data = srv.request("POST", (MESSAGES, self.COUNT)[i % 2], raw=bytes(body))
            self.assertIn(resp.status, (200, 400), data)
            json.loads(data)

    # ---- A7

    def assert_answers_soon(self, srv, seconds):
        t0 = time.monotonic()
        resp, data = self.post(srv, CHAT, "after")
        self.assertEqual(json.loads(data)["choices"][0]["message"]["content"], "Echo: after")
        self.assertLess(time.monotonic() - t0, seconds)

    def test_a_client_that_leaves_frees_the_worker(self):
        srv = self.server("--token-delay-ms", "20")   # no pings: nothing is written to notice it by
        call = '__emit__:<tool_call>\n{"name": "get_weather", "arguments": {"city": "' + "x" * 1500 + '"}}\n</tool_call>'
        for path, content, extra in ((CHAT, "x" * 1500, {}), (MESSAGES, "x" * 1500, {}),      # not streaming, 10 s
                                     (CHAT, call, {"tools": [WEATHER_OAI], "stream": True})):  # a tool call being written
            sock = self.open(srv, path, content, **extra)
            time.sleep(0.4)
            sock.close()
            self.assert_answers_soon(srv, 4)
        sock = self.open(srv, CHAT, "x" * 1500)
        time.sleep(0.4)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))   # a reset, not a shutdown
        sock.close()
        self.assert_answers_soon(srv, 4)
        self.assertEqual(self.log(srv).count("client disconnected after"), 4)

    def test_a_client_that_leaves_while_the_prompt_is_read(self):
        srv = self.server("--prefill-ms", "8000")   # no pings: the backend's empty emits must notice it
        def running():
            return json.loads(srv.request("GET", "/health")[1])["running"]
        for path, extra in ((CHAT, {}), (MESSAGES, {"stream": True})):
            sock = self.open(srv, path, "hi", **extra)
            time.sleep(0.4)
            self.assertTrue(running())
            sock.close()
            deadline = time.monotonic() + 3
            while running() and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse(running(), path)
        self.assertEqual(self.log(srv).count("client disconnected after"), 2)

    def test_a_client_that_stops_reading_is_dropped(self):
        srv = self.server("--write-timeout", "3")
        self.open(srv, CHAT, "__emit__:" + "x" * 150000, rcvbuf=4096, stream=True)   # about 11 MB of events, never read
        # one timeout, or two where a blocked send first returns the part that went out (Linux: 6.6 s measured on
        # GitHub's runner with a sanitizer build); never one per write
        self.assert_answers_soon(srv, 12.0)
        self.assertIn("client disconnected after", self.log(srv))

    def test_the_qwen4_server_source_asks_in_the_prefill_loop(self):
        """Matches lines of the source text; nothing is run."""
        text = (NATIVE / "redlite_native_qwen4_server_cli.c").read_text()
        self.assertIn('if (i && !c->emit(c->sink, "", 0)) return 2;', text)
        self.assertNotIn("(void)c->emit(", text)
        self.assertIn("c->partial = pre == 2 && cold;", text)
        # a resumed prefill cuts at the checkpoints from wherever it stopped, on the 512 grid or not (--batch 1000)
        self.assertNotIn("reused % chunk", text)
        # the headers a ping sends during the prefill carry the reused count
        self.assertLess(text.index("result->cached_tokens = reused;"), text.index("const double t_prefill = now_ms();"))

    # ---- after the review: large bodies, deadlines, the log, Expect

    DEADLINES = "1000,1000,500,2000"   # header, body grace, drain without a key, drain (milliseconds)

    def impatient(self, *args) -> FakeServer:
        with mock.patch.dict(os.environ, {"REDLITE_FAKE_DEADLINES_MS": self.DEADLINES}):
            return self.server(*args)

    def keyed(self) -> str:
        key = Path(self.tmp.name) / "key"
        key.write_text("sk-test-key\n")
        return str(key)

    def connect(self, srv, data=b"") -> socket.socket:
        sock = socket.create_connection(("127.0.0.1", srv.port), timeout=15)
        self.addCleanup(sock.close)
        sock.sendall(data)
        return sock

    def answer(self, sock) -> bytes:
        """Everything the server sends until it closes."""
        data = b""
        try:
            while chunk := sock.recv(4096):
                data += chunk
        except ConnectionResetError:
            pass
        return data

    def head(self, length, *headers) -> bytes:
        lines = [f"POST {CHAT} HTTP/1.1", "Host: x", f"Content-Length: {length}", *headers]
        return "\r\n".join(lines).encode() + b"\r\n\r\n"

    def test_health_answers_after_a_body_of_millions_of_values(self):
        srv = self.server()
        body = b'{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[' + b"0," * (15 << 20) + b"0]}"
        sock = self.connect(srv, self.head(len(body)) + body)
        t0 = time.monotonic()
        self.assertEqual(srv.request("GET", "/health")[0].status, 200)
        self.assertLess(time.monotonic() - t0, 3.0)
        self.assertIn(b"too many JSON values (limit 1000000)", self.answer(sock))

    def test_a_body_holds_at_most_a_million_json_values(self):
        srv = self.server()
        def body(zeros):   # 8 other values: the root, "m", 1, messages, one message, "user", the text, pad
            return (b'{"model":"m","max_tokens":1,"messages":[{"role":"user","content":"a, [b] {c}: \\" d"}],"pad":['
                    + b",".join([b"0"] * zeros) + b"]}")
        for path, shape in ((CHAT, None), (MESSAGES, "error"), (self.COUNT, "error")):
            self.assertEqual(srv.request("POST", path, raw=body(999992))[0].status, 200, path)
            resp, data = srv.request("POST", path, raw=body(999993))
            out = json.loads(data)
            self.assertEqual((resp.status, out.get("type"), out["error"]["message"]),
                             (400, shape, "too many JSON values (limit 1000000)"), path)
        # OpenAI carries a call's arguments as a string of JSON, which is parsed into values of its own
        call = {"id": "c", "type": "function", "function": {"name": "f", "arguments": "[" + "0," * 1000000 + "0]"}}
        resp, data = self.post(srv, CHAT, messages=[{"role": "user", "content": "Go"},
                                                    {"role": "assistant", "content": None, "tool_calls": [call]},
                                                    {"role": "tool", "tool_call_id": "c", "content": "ok"}])
        self.assertEqual(resp.status, 400)
        self.assertIn(b"too many JSON values", data)

    def trickle(self, sock, data) -> tuple[bytes, float]:
        """data one byte every 0.3 s until the server answers; the answer and the seconds it took."""
        t0 = time.monotonic()
        for i in range(len(data)):
            sock.sendall(data[i:i + 1])
            if select.select([sock], [], [], 0.3)[0]:
                break
        return self.answer(sock), time.monotonic() - t0

    def test_a_slow_header_block_has_one_deadline(self):
        srv = self.impatient()
        sock = self.connect(srv, b"P")
        answer, took = self.trickle(sock, b"OST /v1/chat/completions HTTP/1.1\r\n")
        self.assertTrue(answer.startswith(b"HTTP/1.1 408 "), answer)
        self.assertTrue(0.8 < took < 5, took)

    def test_a_body_that_stalls_has_a_deadline(self):
        srv = self.impatient()
        answer, took = self.trickle(self.connect(srv, self.head(1000)), b"{" * 100)
        self.assertTrue(answer.startswith(b"HTTP/1.1 408 "), answer)
        self.assertTrue(0.8 < took < 5, took)
        self.assertEqual(srv.request("GET", "/health")[0].status, 200)

    def test_a_body_is_given_time_for_the_bytes_that_arrived(self):
        srv = self.impatient()   # 1 s of grace plus 1 s for each 16 KiB received
        body = json.dumps(self.body("x" * (320 << 10))).encode()
        sock = self.connect(srv, self.head(len(body)))
        t0 = time.monotonic()
        for i in range(0, len(body), 8192):   # 160 KiB/s, ten times the minimum: a slow test machine still keeps up
            sock.sendall(body[i:i + 8192])
            time.sleep(0.05)
        self.assertGreater(time.monotonic() - t0, 1.5)   # longer than the grace
        self.assertTrue(sock.recv(4096).startswith(b"HTTP/1.1 200 "))
        sock = self.connect(srv, self.head(32 << 20))   # a large length declared buys nothing
        t0 = time.monotonic()
        while not select.select([sock], [], [], 0.1)[0] and time.monotonic() - t0 < 5:
            sock.sendall(b"{")
        self.assertTrue(self.answer(sock).startswith(b"HTTP/1.1 408 "))
        self.assertTrue(0.8 < time.monotonic() - t0 < 4.5, time.monotonic() - t0)

    def test_a_body_that_goes_silent_is_dropped_whatever_it_earned(self):
        srv = self.impatient()   # 1 s of grace; 64 KiB would have earned 4 s more
        sock = self.connect(srv, self.head(1 << 20) + b"x" * (64 << 10))
        t0 = time.monotonic()
        self.assertTrue(self.answer(sock).startswith(b"HTTP/1.1 408 "))
        self.assertTrue(0.8 < time.monotonic() - t0 < 3.5, time.monotonic() - t0)
        sock = self.connect(srv, self.head(1 << 20) + b"x" * (64 << 10))   # the same, then a byte now and then
        answer, took = self.trickle(sock, b"x" * 100)
        self.assertTrue(answer.startswith(b"HTTP/1.1 408 "), answer)
        self.assertTrue(0.8 < took < 3.5, took)
        self.quick_health(srv)

    # ---- requests are read off the accepting thread

    def quick_health(self, srv, seconds=3.0):
        t0 = time.monotonic()
        self.assertEqual(srv.request("GET", "/health")[0].status, 200)
        self.assertLess(time.monotonic() - t0, seconds)

    def test_a_stalled_client_delays_nobody(self):
        srv = self.server()   # the default deadlines: 10 s
        self.connect(srv, b"POST /v1/chat")
        self.connect(srv, self.head(1000) + b"{")
        time.sleep(0.2)
        self.quick_health(srv)
        t0 = time.monotonic()
        self.assertEqual(self.post(srv, CHAT, "hi")[0].status, 200)
        self.assertLess(time.monotonic() - t0, 5.0)

    def test_a_burst_of_clients_is_served(self):
        srv = self.server("--queue", "32")
        for _ in range(3):
            answers = self.together(20, lambda: self.post(srv, CHAT, "hi"))
            self.assertEqual([a[0].status if isinstance(a, tuple) else repr(a) for a in answers], [200] * 20)

    def test_no_free_reader_for_a_second_is_a_503(self):
        srv = self.server("--readers", "2", "--reader-wait-ms", "500")   # the default deadlines: 10 s
        stalled = [self.connect(srv, b"POST /v1/chat"), self.connect(srv, self.head(1000) + b"{")]
        time.sleep(0.2)
        for low, high in ((0.4, 5.0), (0.0, 2.0)):   # the first waits for a reader, the next is turned away at once
            t0 = time.monotonic()
            answer = self.answer(self.connect(srv))   # not read: nothing has to be sent
            self.assertTrue(low <= time.monotonic() - t0 < high, (low, time.monotonic() - t0))
            head, _, body = answer.partition(b"\r\n\r\n")
            self.assertTrue(head.startswith(b"HTTP/1.1 503 ") and b"\r\nRetry-After: 1" in head, answer)
            self.assertEqual(json.loads(body)["error"]["type"], "overloaded_error")
        for sock in stalled:
            sock.close()
        deadline = time.monotonic() + 5
        while srv.request("GET", "/health")[0].status != 200:
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.05)

    def test_what_arrived_before_the_close_does_not_reset_the_answer(self):
        # the request is all there before the server closes: the connection waits for a reader, then is turned away.
        # Bytes that arrive after the close still reset, so a GET with a large body in flight cannot be pinned.
        srv = self.server("--readers", "1", "--reader-wait-ms", "300")
        for _ in range(5):
            stalled = self.connect(srv, b"POST /v1/chat")   # takes the reader, so the next one is not accepted for 300 ms
            time.sleep(0.05)
            answer = self.answer_or_reset(self.connect(srv, b"GET /health HTTP/1.1\r\n\r\n" + b"x" * 30000))
            self.assertTrue(answer.startswith(b"HTTP/1.1 503 "), answer)
            stalled.close()
            time.sleep(0.4)   # the reader has left

    def answer_or_reset(self, sock) -> bytes:
        answer = b""
        while chunk := sock.recv(4096):   # to EOF: a ConnectionResetError fails the test
            answer += chunk
        return answer

    def test_a_get_is_answered_without_its_body(self):
        srv = self.server("--api-key-file", self.keyed())
        for path, status, extra in (("/health", b"200", ()), ("/v1/health", b"200", ()), ("/health", b"200", ("Transfer-Encoding: chunked",)),
                                    ("/v1/models", b"200", ("x-api-key: sk-test-key",)),
                                    ("/v1/models/redlite-fake-echo", b"200", ("x-api-key: sk-test-key",))):
            data = "\r\n".join([f"GET {path} HTTP/1.1", f"Content-Length: {32 << 20}", *extra]).encode() + b"\r\n\r\n"
            t0 = time.monotonic()
            answer = self.answer(self.connect(srv, data))
            self.assertTrue(answer.startswith(b"HTTP/1.1 " + status), (path, answer))
            self.assertLess(time.monotonic() - t0, 3.0, path)

    def test_sigint_with_many_clients_ends_the_process(self):
        with mock.patch.dict(os.environ, {"REDLITE_FAKE_COUNT_MS": "300"}):
            srv = self.server("--token-delay-ms", "5", "--prefill-ms", "100")
        stop, held = threading.Event(), []

        def client(kind):
            while not stop.is_set():
                try:
                    if kind == 0:
                        self.post(srv, self.COUNT, "count me")
                    elif kind == 1:
                        self.post(srv, CHAT, "x" * 100, stream=True)
                    elif kind == 2:
                        srv.request("GET", "/health")
                        srv.request("GET", "/nowhere")
                    elif kind == 3:   # a stall that stays open
                        sock = socket.create_connection(("127.0.0.1", srv.port), timeout=5)
                        held.append(sock)
                        sock.sendall(self.head(1000) + b"{")
                        time.sleep(1.0)
                    else:             # a reset in the middle of a request
                        sock = socket.create_connection(("127.0.0.1", srv.port), timeout=5)
                        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                        sock.sendall(self.head(1000) + b"{" if len(held) % 2 else b"GET /health HTTP/1.1\r\n\r\n")
                        sock.close()
                        time.sleep(0.02)
                except (OSError, http.client.HTTPException):
                    time.sleep(0.02)

        errors = []   # drained while the clients run: a full pipe would block the server
        drain = threading.Thread(target=lambda: errors.append(srv.proc.stderr.read()))
        drain.start()
        threads = [threading.Thread(target=client, args=(i % 5,)) for i in range(16)]
        for t in threads:
            t.start()
        try:
            time.sleep(3.0)
            srv.proc.send_signal(signal.SIGINT)
            srv.proc.wait(timeout=10)
            drain.join(timeout=5)
        finally:
            stop.set()
            for t in threads:
                t.join(timeout=20)
            for sock in held:
                sock.close()
        out = errors[0]
        if "Sanitizer" in out or "runtime error" in out:   # a sanitizer build: show its reports
            sys.stderr.write(out)
        self.assertEqual(srv.proc.returncode, 0, out[-3000:])
        self.assertIn("shut down cleanly", out)

    def test_the_body_of_a_refused_request_is_waited_for_less_without_a_key(self):
        with mock.patch.dict(os.environ, {"REDLITE_FAKE_DEADLINES_MS": "1000,1000,500,4000"}):
            srv = self.server("--api-key-file", self.keyed())
        for headers, status, low, high in (((), b"401", 0.3, 3.0), (("x-api-key: sk-wrong",), b"401", 0.3, 3.0),
                                           (("x-api-key: sk-test-key",), b"413", 3.5, 10.0)):
            t0 = time.monotonic()
            answer = self.answer(self.connect(srv, self.head(40 << 20, *headers) + b"{"))
            self.assertTrue(answer.startswith(b"HTTP/1.1 " + status), answer)
            self.assertTrue(low < time.monotonic() - t0 < high, (headers, time.monotonic() - t0))

    def test_a_refused_body_is_read_while_it_keeps_coming(self):
        with mock.patch.dict(os.environ, {"REDLITE_FAKE_DEADLINES_MS": "1000,1000,500,2000"}):
            srv = self.server("--api-key-file", self.keyed())
        sock = self.connect(srv, self.head(33 << 20, "x-api-key: sk-test-key"))
        t0 = time.monotonic()
        for _ in range(33):   # about 3.3 s: past the 2 s that once ended it
            sock.sendall(b"x" * (1 << 20))
            time.sleep(0.1)
        self.assertGreater(time.monotonic() - t0, 2.5)
        answer = b""
        while chunk := sock.recv(4096):
            answer += chunk
        self.assertTrue(answer.startswith(b"HTTP/1.1 413 "), answer)

    def test_sigint_ends_a_stalled_read(self):
        for data in (b"POST", self.head(1000), self.head(1000, "x-api-key: sk-wrong")):
            srv = self.server("--api-key-file", self.keyed())
            self.connect(srv, data)
            time.sleep(0.3)
            srv.proc.send_signal(signal.SIGINT)
            self.assertEqual(srv.proc.wait(timeout=5), 0, data)

    def test_refusal_lines_are_cut_and_limited(self):
        srv = self.server()
        for i in range(25):
            srv.request("GET", f"/{i:02}" + "a" * 200)
        time.sleep(10.2)
        srv.request("GET", "/last")
        lines = [line for line in self.log(srv).splitlines() if "refused" in line]
        self.assertEqual(len(lines), 21, lines)
        self.assertIn("GET /00" + "a" * 77 + " 404: unknown endpoint", lines[0])
        self.assertNotIn("a" * 78, lines[0])
        self.assertIn("GET /last 404: unknown endpoint (5 refusal lines dropped)", lines[20])

    def test_expect_100_continue(self):
        srv = self.server("--api-key-file", self.keyed())
        body = json.dumps(self.body("hi")).encode()
        sock = self.connect(srv, self.head(len(body), "Expect: 100-continue", "x-api-key: sk-test-key"))
        sock.settimeout(3)
        self.assertEqual(sock.recv(4096), b"HTTP/1.1 100 Continue\r\n\r\n")
        sock.sendall(body)
        self.assertTrue(sock.recv(4096).startswith(b"HTTP/1.1 200 "))
        # refused: the client will send no body, so there is nothing to wait for (the drains take 5 s and 1 s)
        for key, status, limit in (("sk-test-key", b"413", 2.0), ("sk-wrong", b"401", 0.7)):
            t0 = time.monotonic()
            sock = self.connect(srv, self.head(40 << 20, "Expect: 100-continue", "x-api-key: " + key))
            self.assertTrue(self.answer(sock).startswith(b"HTTP/1.1 " + status))
            self.assertLess(time.monotonic() - t0, limit, key)


if __name__ == "__main__":
    unittest.main()
