"""dev88: the official OpenAI and Anthropic Python SDKs against the native server core (fake backend, no model).

Skipped where the SDKs are missing. To run it:
    bash scripts/dev/sdk_venv.sh
    PYTHONPATH=. .deps/venv-sdk/bin/python -m unittest discover -s tests -p 'test_native_server_sdk.py' -v
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from test_native_server import FakeServer, _compiler, fake_binary
from test_native_server_anthropic import CALL, WEATHER, WEATHER_OAI

try:
    import anthropic
except ImportError:
    anthropic = None
try:
    import openai
except ImportError:
    openai = None

KEY = "sk-test-key"   # a placeholder for the fake server
PNG = "iVBORw0KGgo="


class SdkCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        clean = {k: v for k, v in os.environ.items()
                 if not k.startswith(("ANTHROPIC_", "OPENAI_")) and not k.lower().endswith("_proxy")}
        clean["NO_PROXY"] = "127.0.0.1"   # also keeps macOS's system proxy out
        cls.env = mock.patch.dict(os.environ, clean, clear=True)
        cls.env.start()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.binary = fake_binary(Path(cls.tmp.name))
        key = Path(cls.tmp.name) / "key"
        key.write_text(KEY + "\n")
        cls.json_srv = FakeServer(cls.binary, "--tool-format", "json", "--api-key-file", str(key))
        cls.qwen4_srv = FakeServer(cls.binary, "--tool-format", "qwen4", "--api-key-file", str(key))
        cls.slow_srv = FakeServer(cls.binary, "--token-delay-ms", "20", "--ping-ms", "100")

    @classmethod
    def tearDownClass(cls):
        for srv in (cls.json_srv, cls.qwen4_srv, cls.slow_srv):
            srv.stop()
        cls.tmp.cleanup()
        cls.env.stop()


def ask(content, **extra) -> dict:
    return {"model": "redlite-fake-echo", "max_tokens": 1000, "messages": [{"role": "user", "content": content}], **extra}


@unittest.skipUnless(_compiler() and anthropic, "the anthropic SDK is not installed")
class AnthropicSdkTests(SdkCase):
    def client(self, srv=None, key=KEY):
        return anthropic.Anthropic(base_url=f"http://127.0.0.1:{(srv or self.json_srv).port}", api_key=key, max_retries=0, timeout=10)

    def test_create_and_stream(self):   # A1, A2
        c = self.client()
        plain = c.messages.create(**ask("hi"))
        self.assertEqual((plain.type, plain.stop_reason, plain.content[0].text), ("message", "end_turn", "Echo: hi"))
        with c.messages.stream(**ask("hi")) as s:
            text = "".join(s.text_stream)
            final = s.get_final_message()
        self.assertEqual((text, final.content[0].text, final.stop_reason), ("Echo: hi", "Echo: hi", "end_turn"))
        self.assertEqual(final.usage.input_tokens, plain.usage.input_tokens)
        self.assertEqual(final.usage.output_tokens, plain.usage.output_tokens)

    def test_tool_round_trip(self):   # A3, A4, A5, A6, A8
        c = self.client()
        with c.messages.stream(**ask("__emit__:Checking.\n" + CALL, tools=[WEATHER])) as s:
            first = s.get_final_message()
        self.assertEqual(first.stop_reason, "tool_use")
        use = first.content[1]
        self.assertEqual((use.type, use.name, use.input), ("tool_use", "get_weather", {"city": "Rome", "days": 2}))
        messages = [*ask("__emit__:Checking.\n" + CALL)["messages"], {"role": "assistant", "content": first.content},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": use.id, "content": [
                        {"type": "text", "text": "18 C"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG}}]}]}]
        second = c.messages.create(model="m", max_tokens=1000, tools=[WEATHER], messages=messages)
        self.assertGreater(second.usage.cache_read_input_tokens, 0)
        count = c.messages.count_tokens(model="m", tools=[WEATHER], messages=messages)
        self.assertEqual(count.input_tokens, second.usage.input_tokens + second.usage.cache_read_input_tokens)

    # the SDKs drop pings silently: that they are sent is pinned by test_pings_while_a_tool_call_is_written
    def test_slow_tool_call_with_pings(self):   # A18
        with self.client(self.slow_srv).messages.stream(**ask("__emit__:" + CALL, tools=[WEATHER])) as s:
            self.assertEqual(s.get_final_message().content[0].input, {"city": "Rome", "days": 2})

    def test_count_tokens(self):   # A7
        c = self.client()
        self.assertEqual(c.messages.count_tokens(model="m", messages=ask("one")["messages"]).input_tokens,
                         c.messages.create(**ask("one")).usage.input_tokens)

    def test_thinking(self):   # A13, A14
        c = self.client(self.qwen4_srv)
        first = c.messages.create(**ask("__emit__:plan it</think>done"))
        self.assertEqual([b.type for b in first.content], ["thinking", "text"])
        second = c.messages.create(model="m", max_tokens=1000, messages=[
            *ask("__emit__:plan it</think>done")["messages"], {"role": "assistant", "content": first.content}, {"role": "user", "content": "next"}])
        self.assertGreater(second.usage.cache_read_input_tokens, 0)
        off = c.messages.create(**ask("hi", thinking={"type": "disabled"}))
        self.assertEqual([b.type for b in off.content], ["text"])

    def test_stop_sequence(self):   # A9
        out = self.client().messages.create(**ask("up to here, then more", stop_sequences=["then"]))
        self.assertEqual((out.stop_reason, out.stop_sequence), ("stop_sequence", "then"))

    def test_errors(self):   # A10, A11
        for stream in (False, True):
            with self.assertRaises(anthropic.BadRequestError) as e:
                self.client().messages.create(**ask("__too_long__", stream=stream))
            self.assertTrue(e.exception.body["error"]["message"].startswith("prompt is too long: "), e.exception.body)
        with self.assertRaises(anthropic.AuthenticationError) as e:
            self.client(key="wrong").messages.create(**ask("hi"))
        self.assertEqual(e.exception.body["error"]["type"], "authentication_error")

    def test_models(self):   # A19
        c = self.client()
        [model] = list(c.models.list())
        self.assertEqual((model.id, model.type, model.display_name), ("redlite-fake-echo", "model", "redlite-fake-echo"))
        self.assertEqual(c.models.retrieve("redlite-fake-echo").id, model.id)
        with self.assertRaises(anthropic.NotFoundError):
            c.models.retrieve("nope")


@unittest.skipUnless(_compiler() and openai, "the openai SDK is not installed")
class OpenAISdkTests(SdkCase):
    def client(self, srv=None, key=KEY):
        return openai.OpenAI(base_url=f"http://127.0.0.1:{(srv or self.json_srv).port}/v1", api_key=key, max_retries=0, timeout=10)

    def test_create_and_stream(self):   # O1, O2
        c = self.client()
        plain = c.chat.completions.create(**ask("hi"))
        self.assertEqual((plain.choices[0].finish_reason, plain.choices[0].message.content), ("stop", "Echo: hi"))
        self.assertEqual(plain.usage.total_tokens, plain.usage.prompt_tokens + plain.usage.completion_tokens)
        chunks = list(c.chat.completions.create(**ask("hi", stream=True, stream_options={"include_usage": True})))
        self.assertEqual("".join(ch.choices[0].delta.content or "" for ch in chunks if ch.choices), "Echo: hi")
        self.assertEqual((chunks[-1].choices, chunks[-1].usage), ([], plain.usage))

    def test_tool_round_trip(self):   # O3, O12
        c = self.client()
        chunks = list(c.chat.completions.create(**ask("__emit__:" + CALL, tools=[WEATHER_OAI], stream=True)))
        [delta] = [t for ch in chunks for t in ch.choices[0].delta.tool_calls or []]
        self.assertEqual((delta.index, delta.function.name, json.loads(delta.function.arguments)), (0, "get_weather", {"city": "Rome", "days": 2}))
        self.assertEqual(chunks[-1].choices[0].finish_reason, "tool_calls")
        first = c.chat.completions.create(**ask("__emit__:" + CALL, tools=[WEATHER_OAI])).choices[0].message
        second = c.chat.completions.create(model="m", max_tokens=1000, tools=[WEATHER_OAI], messages=[
            *ask("__emit__:" + CALL)["messages"], first, {"role": "tool", "tool_call_id": first.tool_calls[0].id, "content": "18 C"},
            {"role": "user", "content": [{"type": "text", "text": "Look"}, {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}}]}])
        self.assertIn("[image omitted: this server cannot read images]", second.choices[0].message.content)
        self.assertGreater(second.usage.prompt_tokens_details.cached_tokens, 0)

    def test_slow_tool_call_with_pings(self):   # O11
        chunks = list(self.client(self.slow_srv).chat.completions.create(**ask("__emit__:" + CALL, tools=[WEATHER_OAI], stream=True)))
        self.assertEqual(chunks[-1].choices[0].finish_reason, "tool_calls")

    def test_request_fields(self):   # O4, O5, O7
        c = self.client(self.qwen4_srv)
        out = c.chat.completions.create(model="m", max_completion_tokens=2, reasoning_effort="medium", messages=[
            {"role": "developer", "content": "Be brief."}, {"role": "user", "content": "hello there"}])
        self.assertEqual(out.choices[0].finish_reason, "length")
        with self.assertRaises(openai.BadRequestError) as e:
            c.chat.completions.create(**ask("hi", reasoning_effort="turbo"))
        self.assertIn("supported levels: low, high, xhigh", str(e.exception))

    def test_reasoning_is_replayed(self):   # O16
        c = self.client(self.qwen4_srv)
        first = c.chat.completions.create(**ask("__emit__:plan it</think>done")).choices[0].message
        self.assertEqual((first.reasoning_content, first.content), ("plan it", "done"))
        second = c.chat.completions.create(model="m", max_tokens=1000, messages=[
            *ask("__emit__:plan it</think>done")["messages"], first, {"role": "user", "content": "next"}])
        self.assertGreater(second.usage.prompt_tokens_details.cached_tokens, 0)

    def test_errors(self):   # O10
        for stream in (False, True):
            with self.assertRaises(openai.BadRequestError) as e:
                self.client().chat.completions.create(**ask("__too_long__", stream=stream))
            self.assertEqual(e.exception.code, "context_length_exceeded")
        with self.assertRaises(openai.AuthenticationError):
            self.client(key="wrong").chat.completions.create(**ask("hi"))

    def test_models(self):   # O13
        c = self.client()
        [model] = list(c.models.list())
        self.assertEqual((model.id, model.context_length), ("redlite-fake-echo", 32768))
        self.assertEqual(c.models.retrieve("redlite-fake-echo").id, model.id)
        with self.assertRaises(openai.NotFoundError):
            c.models.retrieve("nope")


if __name__ == "__main__":
    unittest.main()
