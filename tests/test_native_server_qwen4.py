"""dev86: Qwen4-35B-A3B's chat format in the native server core (--tool-format qwen4 of the fake backend).

- Prompt rendering: the C renderer against the GGUF's own Jinja template (tests/fixtures/chat_template_qwen4.jinja),
  given the messages as llama.cpp at the Qwen4 pin hands them to it (tools as {type, function: {name, description,
  parameters}}, string arguments parsed to objects). The ids against llama-server itself: scripts/dev/qwen4_chat_check.py.
- Thinking: the output up to </think> comes back as reasoning_content, the rest as content and tool_calls.
"""
from __future__ import annotations

import json
from pathlib import Path
import unittest

from test_native_server import FakeServer, parse_sse
import test_native_server_tools as tools_tests
from test_native_server_tools import jinja2

FIXTURES = Path(__file__).resolve().parent / "fixtures"

READ = {"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {
    "type": "object", "properties": {"path": {"type": "string", "description": "a \"path\" </x>"},
                                     "limit": {"type": "integer", "minimum": 1}}, "required": ["path"]}}}
BASH = {"type": "function", "function": {"name": "bash", "description": "Run a command.", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}}}}}


def call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


# (messages, tools, extra request fields): the eight-plus conversations of the stage A check
CONVERSATIONS = [
    ([{"role": "user", "content": "Hi"}], None, {}),
    ([{"role": "user", "content": "Hi"}], None, {"reasoning_effort": "off"}),
    ([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Rome? é"}], None, {"reasoning_effort": "low"}),
    ([{"role": "user", "content": "a"}, {"role": "assistant", "content": " b \n", "reasoning_content": "\nthink\n"},
      {"role": "user", "content": "c"}], None, {"chat_template_kwargs": {"enable_thinking": False}}),
    ([{"role": "user", "content": "List the files"}], [READ, BASH], {}),
    ([{"role": "system", "content": "You are a coding agent."}, {"role": "user", "content": "Read a.py"},
      {"role": "assistant", "content": "Reading.", "reasoning_content": "I should read it.",
       "tool_calls": [call("c1", "read", {"path": "a.py", "limit": 20})]},
      {"role": "tool", "tool_call_id": "c1", "content": "print(1)\n"},
      {"role": "user", "content": "Now run it"}], [READ, BASH], {"reasoning_effort": "high"}),
    ([{"role": "user", "content": "Two at once"},
      {"role": "assistant", "content": None, "tool_calls": [call("c2", "bash", {"command": "ls"}),
                                                           call("c1", "read", {"path": "b", "limit": 2.5})]},
      {"role": "tool", "tool_call_id": "c1", "content": "B"}, {"role": "tool", "tool_call_id": "c2", "content": "A"}],
     [READ, BASH], {"reasoning_effort": "xhigh"}),
    ([{"role": "user", "content": "x"},
      {"role": "assistant", "content": "", "tool_calls": [call("c1", "bash", {"command": "pwd"})]},
      {"role": "tool", "tool_call_id": "zz", "content": "r1"}, {"role": "tool", "tool_call_id": "c1", "content": "r2"},
      {"role": "user", "content": [{"type": "text", "text": "p1"}, {"type": "text", "text": "p2"}]}],
     [BASH], {"reasoning_effort": "none"}),
    ([{"role": "developer", "content": "d"}, {"role": "user", "content": "q"},
      {"role": "assistant", "content": "a1", "reasoning_content": "r1"}, {"role": "user", "content": "q2"}], None, {}),
]


def render_jinja(template: str, messages: list, tools: list | None, extra: dict) -> str:
    from jinja2 import nodes
    from jinja2.ext import Extension
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class Generation(Extension):
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            return nodes.Scope(parser.parse_statements(["name:endgeneration"], drop_needle=True), lineno=lineno)

    def raise_exception(message):
        raise ValueError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation])
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda x, **_: json.dumps(x, ensure_ascii=False)
    kwargs = dict(extra.get("chat_template_kwargs", {}))
    effort = extra.get("reasoning_effort")
    if effort in ("none", "off"):
        kwargs["enable_thinking"] = False
    elif effort:
        kwargs["reasoning_effort"] = effort
    return env.from_string(template).render(messages=messages, tools=tools, add_generation_prompt=True, **kwargs)


def as_llama_messages(messages: list) -> list:
    """What llama.cpp hands the template: null content as "", arguments as objects."""
    out = []
    for m in messages:
        m = json.loads(json.dumps(m))
        if m.get("content") is None:
            m["content"] = ""
        if isinstance(m["content"], list):
            m["content"] = "".join(p["text"] for p in m["content"])
        for c in m.get("tool_calls", []):
            c["function"]["arguments"] = json.loads(c["function"]["arguments"])
        out.append(m)
    return out


class Qwen4FormatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tools_tests.ToolCallTests.setUpClass.__func__(cls)   # builds the fake (json_srv, xml_srv)
        cls.srv = FakeServer(cls.binary, "--tool-format", "qwen4")

    @classmethod
    def tearDownClass(cls):
        cls.srv.stop()
        tools_tests.ToolCallTests.tearDownClass.__func__(cls)

    def chat(self, messages, tools=None, **extra):
        body = {"model": "redlite", "messages": messages, **extra}
        if tools is not None:
            body["tools"] = tools
        resp, data = self.srv.request("POST", "/v1/chat/completions", body)
        return resp.status, json.loads(data)

    def rendered(self, messages, tools, extra):
        """The fake's __prompt__ reply: hex, so with thinking on all of it comes back as reasoning_content."""
        status, out = self.chat(messages, tools, max_tokens=100000, **extra)
        self.assertEqual(status, 200, out)
        msg = out["choices"][0]["message"]
        return bytes.fromhex(msg["content"] or msg.get("reasoning_content", "")).decode()

    @unittest.skipUnless(jinja2, "jinja2 not installed")
    def test_prompt_matches_the_jinja_template(self):
        template = (FIXTURES / "chat_template_qwen4.jinja").read_text()
        for messages, tools, extra in CONVERSATIONS:
            with self.subTest(messages=len(messages), tools=bool(tools), extra=extra):
                full = messages + [{"role": "user", "content": "__prompt__"}]
                expected = render_jinja(template, as_llama_messages(full), tools, extra)
                self.assertEqual(self.rendered(full, tools, extra), expected)

    def test_tool_results_follow_the_calls_order(self):
        messages, tools, extra = CONVERSATIONS[6]
        prompt = self.rendered(messages + [{"role": "user", "content": "__prompt__"}], tools, extra)
        self.assertLess(prompt.index("tool\nA\n"), prompt.index("tool\nB\n"))

    def test_non_thinking_preset_applies_when_the_effort_is_off(self):
        """dev87: --qwen4-preset gives the fake the Qwen4 server's non-thinking sampling; only for effort off, only for unset fields."""
        srv = FakeServer(self.binary, "--tool-format", "qwen4", "--qwen4-preset")
        try:
            def params(**extra):
                _, data = srv.request("POST", "/v1/chat/completions",
                                      {"messages": [{"role": "user", "content": "__params__"}], "max_tokens": 200, **extra})
                return json.loads(data)["choices"][0]["message"]
            def line(m):   # thinking comes back as reasoning_content, off as content
                return m["content"] or m["reasoning_content"]
            self.assertIn("temperature=0.70 top_p=0.80 top_k=20", line(params(reasoning_effort="none")))
            self.assertIn("presence=1.50", line(params(reasoning_effort="none")))
            self.assertIn("temperature=0.00 top_p=0.80 top_k=20", line(params(reasoning_effort="none", temperature=0)))
            self.assertIn("presence=0.00", line(params(reasoning_effort="none", temperature=0)))
            self.assertIn("temperature=0.70 top_p=0.95 top_k=40", line(params()))   # thinking: the config defaults
            self.assertIn("presence=0.00", line(params()))
        finally:
            srv.stop()

    def test_unknown_effort_is_ignored_by_the_core(self):
        """The fake renders any request; the Qwen4 backend answers 400 to an effort the template refuses."""
        status, out = self.chat([{"role": "user", "content": "hi"}], reasoning_effort="medium")
        self.assertEqual(status, 200)

    def test_thinking_comes_back_as_reasoning_content(self):
        emitted = "\nLet me think.\n</think>\n\nThe answer is 4."
        status, out = self.chat([{"role": "user", "content": "__emit__:" + emitted}])
        msg = out["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "Let me think.")
        self.assertEqual(msg["content"], "The answer is 4.")
        resp, data = self.srv.request("POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "__emit__:" + emitted}], "stream": True})
        events, done = parse_sse(data)
        self.assertTrue(done)
        deltas = [e["choices"][0]["delta"] for e in events]
        self.assertEqual("".join(d.get("reasoning_content", "") for d in deltas), "Let me think.")
        self.assertEqual("".join(d.get("content", "") for d in deltas), "The answer is 4.")

    def test_thinking_off_is_all_content(self):
        status, out = self.chat([{"role": "user", "content": "__emit__:Plain </think> text"}], reasoning_effort="off")
        msg = out["choices"][0]["message"]
        self.assertNotIn("reasoning_content", msg)
        self.assertEqual(msg["content"], "Plain </think> text")

    def test_unclosed_thinking_is_reasoning(self):
        status, out = self.chat([{"role": "user", "content": "__emit__:\nstill thinking \n"}])
        msg = out["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "still thinking")
        self.assertEqual(msg["content"], "")

    def test_tool_call_after_thinking(self):
        emitted = ("\nI will read it.\n</think>\n\nReading.\n<tool_call>\n<function=read>\n<parameter=path>\na.py\n"
                   "</parameter>\n<parameter=limit>\n20\n</parameter>\n</function>\n</tool_call>")
        status, out = self.chat([{"role": "user", "content": "__emit__:" + emitted}], [READ])
        choice = out["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["reasoning_content"], "I will read it.")
        self.assertEqual(choice["message"]["content"], "Reading.")
        [c] = choice["message"]["tool_calls"]
        self.assertEqual((c["function"]["name"], json.loads(c["function"]["arguments"])), ("read", {"path": "a.py", "limit": 20}))

    def test_split_close_tag_across_tokens(self):
        """</think> arriving in pieces (the fake emits three bytes at a time) is still found."""
        emitted = "ab</think>cd"
        status, out = self.chat([{"role": "user", "content": "__emit__:" + emitted}])
        msg = out["choices"][0]["message"]
        self.assertEqual((msg["reasoning_content"], msg["content"]), ("ab", "cd"))


if __name__ == "__main__":
    unittest.main()
