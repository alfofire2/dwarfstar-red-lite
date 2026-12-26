# dev88 track A: The native servers behave as agent clients expect

> **For the implementer:** read sections 4 and 5 of [REDLITE_DEV88_PLAN.md](REDLITE_DEV88_PLAN.md) first, then this
> page up to "WP A1", then only your work package. Do A1 to A8 in order, on one branch. Line numbers are those of
> commit `ee851cb`; earlier packages move them, so search for the quoted string.

**Goal:** an agent client (Claude Code, pi, the official OpenAI and Anthropic SDKs) can work for hours against
`redlite-server` and `redlite-qwen4-server` without an idle timeout, a request that poisons its conversation, or a
wrong idea of the context window.

**Architecture:** all protocol code is in one portable C file, `native/redlite_native_server.c`: the accepting thread
parses requests and answers the cheap ones, a worker thread runs generations and writes through `sink_emit`. Models sit
behind the callbacks of `rl_server_backend`. A third backend, `redlite-server-fake`, echoes text in 3-byte "tokens", so
everything here is tested without a model, except the two real servers' own lines (messages, limits, callbacks, and in A7
how the Qwen4 server stops reading a prompt): those are checked on a model by the integrator.

Short names on this page: **S.c** = `native/redlite_native_server.c`, **S.h** = `native/redlite_native_server.h`,
**Q4** = `native/redlite_native_qwen4_server_cli.c`, **Q3** = `native/redlite_native_server_cli.c`, **FAKE** =
`native/redlite_native_server_fake.c`.

## Files

| File | Change | Responsibility |
| --- | --- | --- |
| `native/redlite_native_server.c` | modify, A1 to A7 | HTTP, SSE, both request parsers, prompt rendering, queue |
| `native/redlite_native_server.h` | modify, A3 to A7 | the core's interface: request, backend, config |
| `native/redlite_native_server_fake.c` | modify, A3, A5, A6, A7 | echo backend and its options |
| `native/redlite_native_qwen4_server_cli.c` | modify, A3 to A7 | Qwen4 backend |
| `native/redlite_native_server_cli.c` | modify, A1, A3, A5, A6 | Qwen3-Next backend |
| `tests/test_native_server_clients.py` | create in A1, grows to A7 | every new test of A1 to A7 |
| `tests/test_native_server.py` | modify, A5 | two exact `/health` comparisons |
| `tests/test_native_server_anthropic.py` | modify, A2, A3, A6 | tests that asserted the old answers |
| `tests/test_native_server_qwen4.py` | modify, A3 | the unknown-effort test |
| `tests/test_native_server_sdk.py` | create in A8 | the official SDKs against the fake backend |
| `scripts/dev/sdk_venv.sh` | create in A8 | a virtual environment with the two SDKs |
| `scripts/dev/qwen4_server_check.py` | modify, A7 | `--disconnect`: the real-model check of A7 (B1, C2 and C3 add options too) |
| `docs/REDLITE_DEV87_SERVER.md` | modify, A8 | endpoint mapping and the Claude Code recipe |
| `docs/REDLITE_DEV87_CONTEXT.md` | modify, A7 | one sentence on a client that disconnects |
| `docs/REDLITE_DEV25_PRODUCT.md` | modify, A2 | one number, the body limit |
| `docs/REDLITE_DEV88_CLIENTS.md` | create in A1, one section per package | the result page |

## Track constraints

- Branch `dev88/server-clients`. CPU only: no model file, no Metal. The last section (real model) is the integrator's.
- One request must not be able to poison a conversation: whatever a client keeps in its history and sends again (an image, a
  strange block, a NUL) is read as text, and what is refused leaves a line in the log.
- Qwen3-Next's prompt rendering and prefix reuse do not change. For both models, what the server returns (thinking,
  text, tool calls) must render back to exactly what the model wrote, or the next turn reads its whole prompt again.
- `GET /health` starts with `{"status":"ok"`; the unknown-effort 400 contains `supported levels: low, high, xhigh`.
- No change under `redlite/`: `pi_provider_qwen4` in `redlite/cli.py` also serves llama.cpp, which refuses `medium`.
- `make native`, `make sanitize` and `scripts/dev/local_ci.sh` run Metal tests: only through `$GPU`.
- The tests compile S.c and FAKE with `-std=c11 -Wall -Wextra -Wpedantic -Werror` and **without** `-DREDLITE_VERSION`.

## Commands of this track

The worktree is made once, from the main checkout. The base is `main` once it holds this plan, `dev88/plan` until then
(the code is the same; `main` at `ee851cb` has neither these pages nor `scripts/dev/gpu_job.sh`):

```bash
BASE=$(git cat-file -e main:docs/REDLITE_DEV88_PLAN_A_CLIENTS.md 2>/dev/null && echo main || echo dev88/plan)
git worktree add .deps/dev88/wt/server-clients -b dev88/server-clients "$BASE"
```

Run everything else from the root of the worktree. The edit, build, test loop needs no build step: the tests compile the
fake server themselves (some seconds).

```bash
# one test (CPU)
PYTHONPATH=. python3 -m unittest discover -s tests -p 'test_native_server_clients.py' -k test_pings -v
# all server tests (CPU): after every step that says "all server tests"
PYTHONPATH=. python3 -m unittest discover -s tests -p 'test_native_server*.py'
# the two real servers still compile (CPU: these two scripts end with --selftest and --help, no Metal test)
bash scripts/build_server.sh && bash scripts/build_qwen4_server.sh
# once, before handing the branch over (Metal: through the lock, in the background, output to a file)
. "$(git worktree list --porcelain | sed -n '1s/^worktree //p')/.deps/dev88/env.sh" && mkdir -p "$DEV88_OUT/A8" \
  && "${GPU:?}" scripts/dev/local_ci.sh > "$DEV88_OUT/A8/local_ci.log" 2>&1
```

The last command first reads the variables of the master's section 4 from `.deps/dev88/env.sh` of the main checkout (the
first entry of `git worktree list`). Keep that in the same command line: variables do not survive from one command of an
agent to the next, and with `GPU` empty the job would run outside the lock.

"All server tests" passes when the last line is `OK` or `OK (skipped=N)`; the skips are tests that need `jinja2` and,
from A8 on, the SDKs. The two build scripts print `Built ...` lines and must print no `warning:`. A failed compile
inside a test hides the compiler's message; to see it:

```bash
cc -O1 -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Wpedantic -Werror -Inative native/redlite_native_server.c \
  native/redlite_native_server_fake.c -lm -pthread -o "${TMPDIR:-/tmp}/redlite-server-fake"
```

## Review focus

The five inputs most likely to hurt a real user, and the test that pins each:

1. A long file written through a tool call, minutes of silence on the wire: `test_pings_while_a_tool_call_is_written` (A1).
2. A screenshot or PDF returned by a tool, of any size: it stays in the history, so one refusal makes every later request
   fail: `test_tool_result_with_only_non_text_parts`, `test_large_bodies` (A2).
3. A conversation that outgrows the context, where the client must recognize the error and compact:
   `test_overflow_wording_on_both_apis` (A3), and part 2 of `real.sh` (integrator).
4. A client that adds up usage to know how full the context is, on a turn that reused the state:
   `test_anthropic_usage_splits_the_reused_tokens` (A4).
5. A client that gives up while its prompt is read or a long answer is generated: the only worker must be free for its
   retry, and the retry must not start over: `test_a_client_that_leaves_while_the_prompt_is_read`,
   `test_a_client_that_leaves_frees_the_worker` (A7), and `--disconnect` on the model (integrator).

---

## WP A1: Keep the stream alive while a tool call is written

**Outcome.** While the model writes a long tool call, a streaming client hears a ping at least every `ping_ms`, so it
does not close the request as idle.

**Files**
- Modify S.c: `sse_send` (1712, `static int sse_send(sink_state *s, sb *event)`), `mono_ms` (1835), `sse_ping` (1842),
  `sink_emit` (1883, `if (s->capturing) {`).
- Modify Q3 at 462 (`rl_server_config_default(&scfg);`).
- Create `tests/test_native_server_clients.py` and `docs/REDLITE_DEV88_CLIENTS.md`.

**Interfaces**
- Consumes: `rl_server_config.ping_ms`; the fake's `--token-delay-ms N`, `--ping-ms N` and the message `__emit__:TEXT`
  (it already "writes" TEXT slowly, 3 bytes at a time: no new option is needed).
- Produces: `sink_state.last_ms` is the time of the last byte written to the client, on every path. The test file's
  helpers `server`, `post`, `open`, `log` and the constants `CHAT`, `MESSAGES`, `PINGS`, used by A2 to A7.

**Decisions**
- The ping is the existing one: `: ping\n\n` on the OpenAI route, `event: ping` / `data: {"type":"ping"}` on the
  Anthropic route. It is sent when `ping_ms` has passed since the last byte written, not at fixed times.
- Tool arguments are not streamed. The call is still sent whole at the end, because whether the text is a well-formed
  call is known only then.
- `ping_ms` 0 (the core's default) sends no pings. The Qwen3-Next server, which has 0 today, gets 10000 like Q4. It
  still says nothing while it reads a prompt (its backend emits nothing there); that is recorded, not fixed.

**Steps**

- [ ] 1. Create the test file with this content.

```python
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
```

- [ ] 2. Run it. Expected: `test_pings_while_a_tool_call_is_written` fails with `0 not greater than or equal to 2`,
  `test_both_servers_ping` fails on `redlite_native_server_cli.c`, the other two pass (the second one is there to fail
  if step 4 is done without step 3).
- [ ] 3. S.c: move `mono_ms` (unchanged) above `sse_send`. In `sse_send`, after a successful `send_all`, set
  `s->last_ms = mono_ms();`. In `sse_ping`, delete the line `s->last_ms = mono_ms();`, now redundant. Change the
  comment of the `last_ms` field to say it is the time of the last byte written.
- [ ] 4. S.c: replace the capture line of `sink_emit` with

```c
    if (s->capturing) {   /* nothing goes out until the call is whole (dev88: but the ping, or the client gives up) */
        sb_put(&s->calls, bytes, len);
        return s->calls.oom ? 0 : s->ping_ms ? sse_ping(s) : 1;
    }
```

- [ ] 5. Q3: after `rl_server_config_default(&scfg);` add `scfg.ping_ms = 10000u;   /* dev88: as the Qwen4 server */`.
- [ ] 6. Run all server tests, then the two build scripts. Expected: `OK`, no warnings.
- [ ] 7. Create `docs/REDLITE_DEV88_CLIENTS.md` (skeleton at the end of this package). Commit:
  `dev88: the native servers ping a streaming client while a tool call is written`.

**Acceptance.** `-k ping` on `test_native_server_clients.py`: 4 tests, `OK`. All server tests `OK`.

**Traps**
- Calling `sse_ping` from the capture branch alone is wrong: at `ee851cb` text writes do not update `last_ms`, so a
  ping goes out at the start of every call that follows more than `ping_ms` of text.
- `sse_ping` does not check `ping_ms == 0`: with 0 it would ping on every token. The caller checks.
- Claude Code stops at about 600 s whatever the server sends (`docs/WHAT_DID_NOT_WORK.md`, "Pings to keep Claude Code
  waiting"). The ping does not change that; do not claim it does.

**Result page.** Create it with this skeleton and fill "A1"; each package adds its own section.

```markdown
# dev88: the native servers and agent clients

What changed in `redlite-server` and `redlite-qwen4-server` for agent clients (plan:
`docs/REDLITE_DEV88_PLAN_A_CLIENTS.md`). Tested without a model unless a line says otherwise.

## A1. Pings while a tool call is written

## Scope boundary

## Entries for shared files
```

Under "Entries for shared files" keep four lists named `CHANGELOG.md`, `CLAUDE.md`, `docs/WHAT_DID_NOT_WORK.md` and
`docs/README.md`. A1 adds to CHANGELOG: "Both native servers ping a streaming client while the model writes a tool
call; the Qwen3-Next server now pings too (every 10 s of silence)." To `docs/WHAT_DID_NOT_WORK.md`: the first trap.

---

## WP A2: Non-text content becomes a placeholder, not an error

**Outcome.** An image or document in the conversation (typically a tool that returned a screenshot), small or large, no
longer fails the request and every request after it; the model reads a line saying that something was left out. What the
server does refuse shows in its log.

**Files**
- Modify S.c: `content_part_member` (580, `"only text content parts are supported"`), the content array loop of
  `message_member` (612 to 627), `am_join` (948), `am_result_text` (972), `am_message` (1020, `"images are not supported"`),
  the section comment at 936, the self-test at 2718 (`image block accepted`) and 2740 (`\"image_url\"`).
- Modify S.c, second commit: `RL_SERVER_MAX_BODY` (30), `jstring` (268, `NUL characters are not supported`),
  `send_anthropic_error` (1521), `read_request` (1631 to 1649), `handle_connection` (2401), the self-test at 2737 (`"NUL"`).
- Modify `tests/test_native_server_anthropic.py` 172 to 178 (`test_image_block_is_a_400`), `docs/REDLITE_DEV25_PRODUCT.md`
  131 (`bodies (8 MiB)`).
- Test: `tests/test_native_server_clients.py`.

**Interfaces**
- Consumes: `am_join(sb *b, const char *s)` (starts a new line unless the text so far is empty or ends in one).
- Produces, in S.c: `static void put_omitted(sb *b, const char *type)`;
  `static void drain_body(int fd, char *buf, size_t have, long long content_length)`;
  `static void refuse(int fd, const http_request *req, int status, const char *message, int anthropic)`, the only way
  `handle_connection` answers an error from here on (A5 and A6 use it too).

**Decisions**

| Block type | Text the model reads |
| --- | --- |
| `image` (Anthropic), `image_url` (OpenAI) | `[image omitted: this server cannot read images]` |
| `document` | `[document omitted: this server cannot read documents]` |
| any other unknown type, for example `tool_reference`, `input_audio`, `file` | `[<type> content omitted]`, with the type as sent |

- Applies to message content and to tool results, on both APIs, for every role that accepts an array.
- A placeholder stands on its own line. OpenAI text parts next to each other are still joined without a separator.
- A `tool_result` with only non-text parts becomes a tool message made of placeholders.
- These stay a 400: a part without a `type` (Anthropic), a `type` that is not a string, a text block without `text`
  (Anthropic), a `tool_result` without `tool_use_id`, and the protocol blocks in the wrong role: `tool_use` outside an
  assistant message, `tool_result` outside a user message, `thinking` outside an assistant message. Also unchanged: a
  non-text block in the top-level `system` array (Anthropic) is a 400, since no client has a reason to send one.
- `defer_loading` on an Anthropic tool is ignored: the tool is rendered as usual. It already is (the parser keeps only
  name, description and input_schema), so this gets a test and no code. The OpenAI route prints tool objects as sent,
  as the Qwen3 template does, and is not touched.
- The body limit goes from 8 to 32 MiB (Anthropic's API takes 32 MB): a few screenshots in base64 pass 8 MiB, and they are
  sent again with every request. A larger body is a 413 the client can read: up to 64 MiB the server reads and drops the rest
  before it answers; above that it answers and closes. On the Anthropic route its error type is `request_too_large`.
- `\u0000` in a JSON string becomes U+FFFD, as invalid UTF-8 does, instead of a 400: a tool that printed a binary file puts
  one in the history. A raw NUL byte in the body stays a 400 (it is not valid JSON).
- Every refusal of `handle_connection` prints one line, `[redlite-server] refused METHOD PATH STATUS: MESSAGE`: no header, no
  key, no query string, control characters escaped. Today a client that gets a 400 leaves no trace in the log.

**Steps**

The content parts first, with their own commit.

- [ ] 1. Add the helper `prompt_of` and these tests to `ClientTests`.

```python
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
```

- [ ] 2. Run `-k image -k non_text -k malformed -k defer`. Expected: `test_images_in_a_user_message_...` and the tool-result
  test fail with `400 != 200`, `test_a_turn_after_an_image_...` with `IndexError` (both requests were refused, so the log has
  no `cached=`); the malformed and `defer_loading` tests pass.
- [ ] 3. S.c: move `am_join` (unchanged) above `content_part_member` and add below it:

```c
/* dev88: a content part this server cannot read becomes a line of text: a 400 would come back on every later request of the
 * conversation, because the client sends the part again each time */
static void put_omitted(sb *b, const char *type) {
    am_join(b, "[");
    if (strcmp(type, "image") == 0 || strcmp(type, "image_url") == 0) sb_puts(b, "image omitted: this server cannot read images]");
    else if (strcmp(type, "document") == 0) sb_puts(b, "document omitted: this server cannot read documents]");
    else { sb_puts(b, type); sb_puts(b, " content omitted]"); }
}
```

- [ ] 4. S.c, OpenAI parser. `content_part_member` receives a `char **slot` of two strings: `slot[0]` the text (as now),
  `slot[1]` the type, stored with `jstring` after freeing an earlier value. It no longer fails on a type. In the loop
  of `message_member` declare `char *part[2] = {NULL, NULL};` per part and `int omitted = 0;` before the loop; after a
  successful `jobject`: when `part[1]` is set and is not `"text"`, call `put_omitted(&m->content, part[1])` and set
  `omitted = 1`; else when `part[0]` is set and not empty, append it with `am_join` if `omitted`, with `sb_puts`
  otherwise, and set `omitted = 0`. Free both strings on every path, the failing one included.
- [ ] 5. S.c, Anthropic parser. In `am_result_text`: no `type`, or `"text"` without `text`, still returns 0; any other
  type calls `put_omitted(out, t)`. In `am_message` replace the last two branches (`"images are not supported"` and
  `"unsupported content block type"`) with: `tool_use`, `tool_result` or `thinking` (they reach this point only in the
  wrong role) keep `err = "unsupported content block type"`; anything else calls `put_omitted(&text, t)`.
- [ ] 6. Self-test in S.c: the Anthropic body `bad` must now parse, with
  `strcmp(a.messages[0].content, "[image omitted: this server cannot read images]") == 0` (free `a` afterwards; error
  text "image block not replaced"). Replace the `image_url` line of the `expect_parse_error` list with the part
  `{\"type\":5}` and the needle `"JSON string"`. Section comment at 936: "Images and documents become a line of text."
- [ ] 7. In `tests/test_native_server_anthropic.py` replace `test_image_block_is_a_400` with
  `test_image_block_becomes_text`: the same request answers 200 and its first text block contains
  `[image omitted: this server cannot read images]`; `[{"type": "mystery"}]` answers 200 with
  `[mystery content omitted]`. `test_system_message_inside_the_conversation` must pass unchanged.
- [ ] 8. All server tests, then commit: `dev88: images and other non-text content become a line of text`.

Then what a request may weigh and what the log shows.

- [ ] 9. Add the tests.

```python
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
```

- [ ] 10. Run `-k large -k nul -k refused_requests`. Expected: three failures (the first with 413, or with `BrokenPipeError` or
  `ConnectionResetError` while it sends).
- [ ] 11. S.c, `read_request`: `RL_SERVER_MAX_BODY` is `(32u * 1024u * 1024u)`. Move the receive loop of the 401 branch into
  this helper above the function:

```c
/* dev88: reads and drops the body of a refused request (have bytes of it came with the headers), so that the client reads the
 * answer and not a reset. A body of more than twice the limit is not waited for. */
static void drain_body(int fd, char *buf, size_t have, long long content_length) {
    if (content_length > 2ll * (long long)RL_SERVER_MAX_BODY) return;
    size_t left = content_length > (long long)have ? (size_t)content_length - have : 0u;
    while (left) {
        const ssize_t r = recv(fd, buf, left < RL_SERVER_MAX_HEADER ? left : RL_SERVER_MAX_HEADER, 0);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        left -= (size_t)r;
    }
}
```

  The 401 branch calls `drain_body(fd, buf, len - header_len, content_length)` when the request is neither `chunked` nor
  `bad_length`; the `request body too large` line calls it before `free(buf)`. `send_anthropic_error` gives status 413 the
  type `request_too_large`.
- [ ] 12. S.c, `jstring`: the `cp == 0` line becomes `if (cp == 0) cp = 0xFFFD;   /* dev88: the prompt is a C string */`. In the
  self-test delete the `"NUL"` line of the `expect_parse_error` list and check instead that the body
  `{"messages":[{"role":"user","content":"a\u0000b"}]}` parses with the content `"a\xEF\xBF\xBD" "b"`.
- [ ] 13. S.c: add this above `handle_connection` and use it there in place of every `send_json_error`, `send_anthropic_error`
  and `send_api_error` (`anth` as the last argument; 0 where `send_json_error` was called). The errors a worker sends are
  logged already (`request N failed`) and stay as they are.

```c
/* dev88: the answer to a request that starts no generation, with one line in the log (the path has no query string) */
static void refuse(int fd, const http_request *req, int status, const char *message, int anthropic) {
    sb b = {0};
    json_escape(&b, req->method, strlen(req->method));
    sb_puts(&b, " ");
    json_escape(&b, req->path, strlen(req->path));
    sb_printf(&b, " %d: ", status);
    json_escape(&b, message, strlen(message));
    if (!b.oom) fprintf(stderr, "[redlite-server] refused %s\n", b.data);
    sb_free(&b);
    send_api_error(fd, status, message, anthropic);
}
```

- [ ] 14. `docs/REDLITE_DEV25_PRODUCT.md` 131: `bodies (8 MiB)` becomes `bodies (8 MiB; 32 MiB since dev88)`.
- [ ] 15. All server tests, the two build scripts, commit:
  `dev88: request bodies up to 32 MiB, a NUL is not an error, refused requests are logged`.

**Acceptance.** All server tests `OK`, `test_selftest` included; both builds without a warning.
`sed -n '/^static void handle_connection/,/^}/p' native/redlite_native_server.c | grep -c 'send_.*error'` prints 0.

**Traps**
- The mutation test in `test_native_server.py` drops and repeats keys: `"type"` can appear twice in one part (free the
  first value) and `"text"` can come before `"type"`. Decide only after the whole object has been read.
- Do not put anything that changes between requests (a size, a counter) in a placeholder: the prompt must render to the
  same bytes next turn, or the state is not reused.
- `FakeServer` gives the server's stderr a pipe that nobody reads before the end. It holds 64 KiB: a test that makes one
  server refuse many hundreds of requests would block it. The mutation tests stay at 300 requests per server.

**Result page.** Section "A2. Images, documents and refused requests": the table above, the blocks that are still a 400, the
body limit, the log line. CHANGELOG: "Images, documents and unknown content blocks no longer fail a request on the native
servers: the model reads a line saying that they were left out. Bodies may have 32 MiB (8 before), `\u0000` in a string is read
as U+FFFD, and a refused request leaves a line in the server's log."

---

## WP A3: Context overflow wording and code; reasoning effort mapping

**Outcome.** When a conversation is too long, the error has the wording Claude Code's documentation says it recognizes and
compacts on (whether it does is observed by the integrator); an effort level of another vendor's scale does not fail a
request.

**Files**
- Modify Q4 236 (`does not fit the server context`); Q3 192 to 198 (`exceed the server context`), 299 and 365
  (`generated >= req->max_tokens`); FAKE 83 (`exceed the context`) and the top of `fake_generate`.
- Modify S.c: `rl_server_qwen4_effort` (1294), the effort line of `rl_messages_request_parse` (1116, `strcmp(ef, "xhigh")`).
- Modify S.h: the comment above `rl_server_qwen4_effort` (173).
- Modify `tests/test_native_server_anthropic.py` (191 and 297, `exceed the context`),
  `tests/test_native_server_qwen4.py` (159, `test_unknown_effort_is_ignored_by_the_core`).

**Interfaces**
- Consumes: `RL_SERVER_CONTEXT_EXCEEDED`; the core already turns it into HTTP 400 with code
  `context_length_exceeded` (OpenAI) or type `invalid_request_error` (Anthropic). No change there.
- Produces: every overflow message matches `^prompt is too long: (\d+) tokens > (\d+) maximum` with the first number
  greater than the second. C3 must keep this wording for its own refusals.

**Decisions**
- One rule on both servers, today's of Q4: a prompt is refused only when `needed >= context` (one token of room is needed), and
  the answer stops at the context's end with finish reason `length`. Q3 refuses `needed + max_tokens > context` today: agent
  clients send `max_tokens` 32000, so with a context of 4096 or 32768 every request would fail, and compacting cannot help.
- Message of both, maximum = `context - 1`:
  `"prompt is too long: %d tokens > %u maximum; start the server with a larger --context"`.
- FAKE message, maximum = `prompt_tokens - 1`: the same text with `%u` for both numbers.
- A streaming request that waited in the queue longer than `ping_ms` already has its 200 and its headers: it gets the same
  error as an `error` event on the open stream (`sse_error`, no change). The prompt is not counted before the request is
  queued: that would tokenize it twice, the first time on the accepting thread.
- Effort on the Qwen4 template: `minimal` is `low`, `max` is `xhigh`, `medium` is as if no effort was sent (so `high`,
  or off when `enable_thinking` is false). `none`, `off`, `low`, `high`, `xhigh` as today. Any other value keeps
  today's 400, word for word.
- The Anthropic route accepts `minimal` and `max` in `output_config.effort` too; other unknown values are still ignored
  there, as today (`medium` included, which gives the default).
- The fake with `--tool-format qwen4` refuses an unknown effort like the real backend, so the 400 can be tested.
- Not mapped for llama.cpp behind `redlite serve --qwen4`: its template code refuses `medium` itself.

**Steps**

- [ ] 1. Add the tests.

```python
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

    def test_both_servers_have_the_same_overflow_rule(self):
        for name in ("redlite_native_server_cli.c", "redlite_native_qwen4_server_cli.c"):
            text = (NATIVE / name).read_text()
            for line in ("if ((uint32_t)needed >= context) {",
                         '"prompt is too long: %d tokens > %u maximum; start the server with a larger --context", needed, context - 1u);',
                         "const uint32_t max_tokens = req->max_tokens < context - (uint32_t)needed ? req->max_tokens : context - (uint32_t)needed;"):
                self.assertIn(line, text, name)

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

    def test_unknown_effort_lists_the_levels(self):
        srv = self.server("--tool-format", "qwen4")
        resp, data = self.post(srv, CHAT, "hi", reasoning_effort="turbo")
        self.assertEqual(resp.status, 400)
        self.assertIn("supported levels: low, high, xhigh", json.loads(data)["error"]["message"])
```

- [ ] 2. Run `-k overflow -k effort`. Expected: all five fail.
- [ ] 3. The messages of Q4 and FAKE (exact strings above; in Q4 the call ends in `needed, context - 1u);` on the same line).
  Q3, `engine_generate`: after `result->prompt_tokens = ...` declare `const uint32_t context = c->info->context;`, make the
  condition and the message those of Q4, and after that block add Q4's line `const uint32_t max_tokens = ...` (240, with the
  comment above it). Then use `max_tokens` in place of `req->max_tokens` in the two
  `generated >=` comparisons: `SRV_EMIT` and the plain loop. No other `req->max_tokens` is left in the function
  (`grep -n 'req->max_tokens' native/redlite_native_server_cli.c` shows the new line only).
- [ ] 4. S.c, `rl_server_qwen4_effort`, right after the line that declares `e` and before the one that declares `effort`:
  `if (strcmp(e, "minimal") == 0) e = "low"; else if (strcmp(e, "max") == 0) e = "xhigh"; else if (strcmp(e, "medium") == 0) e = "";`
  (`e` is a `const char *`; the request is not modified). Update S.h's comment. In the Anthropic parser add `minimal`
  and `max` to the values copied into `reasoning_effort`.
- [ ] 5. FAKE, first statement after `fake_ctx *f = ...`:
  `if (f->tool_format == RL_TOOLS_QWEN4 && !rl_server_qwen4_effort(req, error, cap)) { *status = 400; return 0; }`.
- [ ] 6. Old tests: 191 and 297 look for `prompt is too long`; `test_unknown_effort_is_ignored_by_the_core` becomes
  `test_unknown_effort_is_a_400`, sending `reasoning_effort="turbo"` and expecting 400.
- [ ] 7. All server tests, the two build scripts, commit:
  `dev88: the overflow error says "prompt is too long", minimal, medium and max efforts are mapped`.

**Acceptance.** All server tests `OK`; both builds without a warning.

**Traps**
- Claude Code's documentation says it compacts on a too-long error it recognizes, and lists "Prompt is too long"
  (<https://code.claude.com/docs/en/errors>, <https://code.claude.com/docs/en/model-config>, read 2026-12-25). Nothing may
  stand before `prompt is too long` in the message. That it recognizes this server's message is not known until the
  integrator's step: do not write that it does.
- `rl_server_qwen4_effort` is called in three places of S.c (sampling preset, thinking state of the sink, renderer).
  Map inside it, never in a caller, or the prompt and the sink disagree about thinking.

**Result page.** Section "A3. Overflow error and effort levels": the message, the error event of a queued stream, the rule
for `max_tokens`, the effort table. CHANGELOG: "A prompt that does not fit now answers `prompt is too long: N tokens > M
maximum`, the wording Claude Code's documentation lists for compaction; `redlite-server` no longer refuses a request whose
`max_tokens` goes past the context: the answer stops at its end, as on the Qwen4 server; the Qwen4 server accepts the
efforts minimal, medium and max."

---

## WP A4: Usage fidelity on both APIs

**Outcome.** A client that adds up usage knows how full the context is and how much was reused, and OpenAI SDK users
get the usage chunk they asked for.

**Files**
- Modify S.h: `rl_chat_request` (after `int anthropic;`).
- Modify S.c: `request_member` (860, `model, user, stream_options`), `sink_state` (1673), `chunk_prefix` (1718),
  `sse_headers` (1738), `a_stream_end` (2144), `a_response` (2173), `run_chat` (2222, 2285, 2302), the self-test's first
  check (2638, `int ok = r.stream == 1`).
- Modify Q4: move line 286 (`result->cached_tokens = reused;`).

**Interfaces**
- Consumes: `rl_server_result {prompt_tokens, completion_tokens, finish_length, cached_tokens}`. `prompt_tokens` is the
  whole prompt, the reused part included.
- Produces: `int include_usage;` in `rl_chat_request`; `const rl_server_result *result;` in `sink_state`; the helpers
  `static void put_a_usage(sb *b, const rl_server_result *r, uint32_t output)` and
  `static void put_usage(sb *b, const rl_server_result *r)`.

**Decisions**
- Anthropic usage, everywhere, in this order:
  `{"input_tokens":I,"cache_creation_input_tokens":0,"cache_read_input_tokens":C,"output_tokens":O}` with
  `C = cached_tokens` and `I = prompt_tokens - cached_tokens`.
- `message_start` carries I and C when the backend has counted the prompt before the headers go out, with
  `output_tokens` 0; zeros when the headers went out earlier (a ping while queued). `message_delta` always has the
  final values.
- OpenAI usage is unchanged, `prompt_tokens_details.cached_tokens` included (it was already there), and stays on the
  finish chunk. With `stream_options: {"include_usage": true}` one more chunk follows, with `"choices":[]` and the same
  usage, before `data: [DONE]`. `stream_options` of any other shape is ignored.

**Steps**

- [ ] 1. Add the tests.

```python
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
```

- [ ] 2. Run `-k usage -k queued_stream_has`. Expected: the two usage tests fail. The queued one passes already and must keep
  passing: with a wrong step 4 it would read a result that is not there yet.
- [ ] 3. S.h and S.c request side: add the field (comment: `dev88: stream_options.include_usage`). In
  `request_member`, before the final `jskip`: `stream_options` followed by `{` goes to
  `jobject(j, stream_options_member, req)`; `static int stream_options_member(jp *j, const char *key, void *user)`
  sets `include_usage = 1` for the key `include_usage` with the literal `true`, sets 0 for `false`, skips the rest.
  Drop `stream_options` from the comment of the last line. Add `r.include_usage == 1` to the self-test's check (its
  body already sends the option).
- [ ] 4. S.c answer side: write the two helpers (JSON texts above; `put_usage` writes the OpenAI object that is
  inlined twice today) and use them in the four places. Add `result` to `sink_state`; in `run_chat` set
  `s.result = &result;` right before `backend->generate`. In `sse_headers` the Anthropic branch calls `put_a_usage`
  with `s->result` when it is set, else with a zeroed `rl_server_result` (update its comment, which says that the prompt is
  never counted by then). Split `chunk_prefix`: `static void chunk_head(sink_state *s, sb *b)` writes up to and including
  `"system_fingerprint":null,"choices":[`; `chunk_prefix` calls it and adds `{"index":0,"delta":`.
- [ ] 5. S.c finish chunk: after it and before `data: [DONE]`, when `req.include_usage` is set, `chunk_head`, then
  `],"usage":`, the usage, `}\n\n`. `rl_chat_request_free(&req)` has run by then: it does not touch this field, but
  read it into a `const int` next to `s.stops` anyway.
- [ ] 6. Q4: move `result->cached_tokens = reused;` from after `free(ids);` to right before
  `const double t_prefill = now_ms();`, so that the headers a ping sends during the prefill already know it. Q3 needs
  no change: it emits nothing before it sets the field.
- [ ] 7. All server tests, the two build scripts, commit: `dev88: reused tokens in Anthropic usage, the include_usage chunk`.

**Acceptance.** All server tests `OK`; both builds without a warning.

**Traps**
- `test_queued_stream_without_pings_is_unchanged` compares two streams byte for byte after removing ids, times and
  `cached_tokens`. It must pass as it is; if it does not, usage was read before the backend set it.
- `message_start` is written on the first emit, not at the end: never read `completion_tokens` there.

**Result page.** Section "A4. Usage": the two shapes and the rule for `message_start`. CHANGELOG: "`/v1/messages`
usage separates reused prompt tokens (`cache_read_input_tokens`) from new ones: `input_tokens` alone is no longer the
whole prompt; `stream_options.include_usage` is honoured."

---

## WP A5: Backend info: `/v1/models` fields, `GET /v1/models/{id}`, richer `/health`

**Outcome.** A client can ask the server which model it runs, with what context, and whether it is busy.

**Files**
- Modify S.h: `rl_server_backend` (106, `int tool_format;`), the "Endpoints" comment (12).
- Modify S.c: `http_request` (1537), the header loop of `read_request` (1614, `"Transfer-Encoding"`),
  `handle_connection` (2401 to 2425).
- Modify the backend initialisers: Q4 595, Q3 596, FAKE 175 (`rl_server_backend backend = {`), and the "Endpoints" line
  of `usage()` in Q4 423 and Q3 436.
- Modify `tests/test_native_server.py` 127 and 505.

**Interfaces**
- Produces, appended to `rl_server_backend` after `tool_format` in this order (A6 appends one more, B1 after it):

```c
    uint32_t context;        /* dev88: the context length /v1/models and /health report */
    const char *version;     /* dev88: the program's version for /health (the core is compiled without REDLITE_VERSION) */
```

- Produces: `int anthropic_version;` in `http_request` (the header was present). `static void put_model(sb *b, const
  rl_server_backend *be, const rl_server_config *cfg)` in S.c.

**Decisions**
- One entry of `/v1/models`, and the whole body of `GET /v1/models/{id}`:
  `{"id":ID,"object":"model","created":0,"owned_by":"redlite","type":"model","display_name":ID,"created_at":"1970-01-01T00:00:00Z","context_length":N,"max_completion_tokens":N,"default_max_tokens":M}`.
  `max_completion_tokens` is the context length: since A3 the only limit on an answer is the room the prompt leaves, and a
  client that takes the field as a ceiling must not cut its requests to the default. M is
  `rl_server_config.default_max_tokens`, the answer length used when a request names none.
- The list: `{"object":"list","data":[ENTRY],"first_id":ID,"last_id":ID,"has_more":false}`.
- `GET /v1/models/{id}`: exact comparison with the model id, no URL decoding. Anything else, the empty id included, is a
  404 with the message `model "X" not found`. Other methods are a 405 `use GET`.
- Error shape of `/v1/models` and `/v1/models/...` (401, 404, 405): Anthropic's when the request has an
  `anthropic-version` header (Anthropic clients always send it), OpenAI's otherwise.
- `/health` and `/v1/health`:
  `{"status":"ok","version":V,"model":ID,"context":N,"loaded":true,"queued":Q,"running":true|false}`, in this order, no
  key needed, never a file path. Q is `chat_queue.waiting`; `running` is `chat_queue.running > 0`; read both under
  `q->mu`. `loaded` is the literal `true` here; B1 changes it.
- The fake reports context 32768 and version `REDLITE_VERSION`, `"dev"` when that macro is not defined.

**Steps**

- [ ] 1. Add the tests.

```python
    # ---- A5

    MODEL = {"id": "redlite-fake-echo", "object": "model", "created": 0, "owned_by": "redlite", "type": "model",
             "display_name": "redlite-fake-echo", "created_at": "1970-01-01T00:00:00Z", "context_length": 32768,
             "max_completion_tokens": 32768, "default_max_tokens": 256}

    def test_both_servers_describe_themselves(self):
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
        self.assertEqual(srv.request("POST", "/v1/models/redlite-fake-echo", {})[0].status, 405)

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
```

- [ ] 2. Run `-k model -k health -k describe`. Expected: four failures.
- [ ] 3. S.h: add the two fields. Rewrite the three initialisers with **named** fields:

```c
rl_server_backend backend = {.ctx = &c, .model_id = "qwen4-35b-a3b", .generate = q4_generate, .tool_format = RL_TOOLS_QWEN4, .context = context, .version = REDLITE_VERSION};   /* Q4 */
rl_server_backend backend = {.ctx = &ctx, .model_id = "qwen3-next-80b-a3b-redlite", .generate = engine_generate, .tool_format = ctx.tool_format, .context = ctx.info->context, .version = REDLITE_VERSION};   /* Q3 */
rl_server_backend backend = {.ctx = &ctx, .model_id = "redlite-fake-echo", .generate = fake_generate, .tool_format = ctx.tool_format, .context = 32768u, .version = REDLITE_VERSION};   /* FAKE */
```

  FAKE also needs `#ifndef REDLITE_VERSION` / `#define REDLITE_VERSION "dev"` / `#endif` after its includes.
- [ ] 4. S.c `read_request`: a branch after the `Transfer-Encoding` one:
  `else if (name_len == 17 && strncasecmp(h, "anthropic-version", 17) == 0) req->anthropic_version = 1;`.
- [ ] 5. S.c `handle_connection`: `const int models = strncmp(req.path, "/v1/models", 10) == 0 && (!req.path[10] || req.path[10] == '/');`
  and extend `anth` with `|| (models && req.anthropic_version)`. `anth` still picks the parser further down; that stays
  right because a chat path never sets `models`. Answer the list, the single model and `/health` as decided, with
  `json_str` for the id and the version, and every error with `refuse(fd, &req, status, message, anth)`.
  Update the "Endpoints" comment and both `usage()` lines to
  `Endpoints: POST /v1/chat/completions and POST /v1/messages (Anthropic; stream true/false), GET /v1/models[/ID], GET /health`.
- [ ] 6. `tests/test_native_server.py` 127 and 505: compare `json.loads(data)["status"]` with `"ok"` and, at 505, assert
  that `KEY` and `"/"` are not in `data.decode()` (no key and no file path).
- [ ] 7. All server tests, the two build scripts, commit: `dev88: /v1/models says the context length, /health the model and the queue`.

**Acceptance.** All server tests `OK`; both builds without a warning.

**Traps**
- With positional initialisers a new field gives `missing-field-initializers`, an error under `-Werror`. With named ones a
  forgotten field compiles silently as 0 or NULL, and `json_str` of a NULL version crashes the server at the first
  `/health`: only `test_both_servers_describe_themselves` sees that in Q3 and Q4.
- `Transfer-Encoding` and `anthropic-version` are both 17 characters: compare the name, not only the length.
- `redlite/worker.py` (`server_ok`) finds a server by looking for `"ok"` in `/health`: keep it a JSON string.
- `default_max_tokens` in the tests is 256 because that is the core's default; Q3 keeps it, Q4 sets 4096.

**Result page.** Section "A5. Model information and health": the JSON bodies, what the two token fields mean, and the known
limit that a request without `max_tokens` is cut at the default (4096 on Qwen4, the thinking included).
CHANGELOG: "`/v1/models` reports `context_length`, `max_completion_tokens` (the context) and `default_max_tokens`,
`GET /v1/models/ID` exists, `/health` reports version, model, context, queue length and whether a request runs (still
without a key)." CLAUDE.md: `curl -s localhost:8080/health   # dev88: status, version, model, context, loaded, queued, running`.

---

## WP A6: `POST /v1/messages/count_tokens`

**Outcome.** Claude Code's `/context` shows exact counts instead of an estimate.

**Files**
- Modify S.h: `rl_server_backend`, the "Endpoints" comment (12).
- Modify S.c: `rl_messages_request_parse` (1051), the 404 in `handle_connection` (2424, `count_tokens is not supported`), the
  section comment at 936.
- Modify Q4, Q3, FAKE: one function and one initialiser field each; "Endpoints" in both `usage()`.
- Modify `tests/test_native_server_anthropic.py` 166 to 170.

**Interfaces**
- Consumes: `rl_server_prompt_spans`, `rl_server_prompt`; `rl_tokenizer_encode_spans` and `rl_tokenizer_encode`, which
  only count when `out` is NULL and `out_cap` 0.
- Produces, appended to `rl_server_backend` after `version`:

```c
    /* dev88: the prompt tokens of a request, for POST /v1/messages/count_tokens. NULL: the route answers 404. Called on the
     * accepting thread while generate may be running on a worker: only the renderer and the tokenizer, no model state.
     * Returns 1 with *tokens set; 0 with error set (status_out 400 for a request error, default 500). */
    int (*count_tokens)(void *ctx, const rl_chat_request *request, uint32_t *tokens, int *status_out, char *error, size_t error_cap);
```

  B1 relies on this: the tokenizer must stay loaded when the model is unloaded, and this function never touches
  `c->m` or `c->info`.

**Decisions**
- Answer `{"input_tokens":N}`. N equals `input_tokens + cache_read_input_tokens` of the same body sent to
  `/v1/messages`.
- POST only (405 `use POST`). Same parser and same errors as `/v1/messages`, with one difference: a body whose last
  message is from the assistant is accepted. No context check: counting a prompt that is too long is what it is for.
- It runs on the accepting thread, so it answers during a generation. A very long prompt delays other connections for
  the time its tokenization takes; accepted, and written down in a `ponytail:` comment.
- No lock around the tokenizer: `rl_tokenizer` is const after creation, encoding allocates per call and the file has no
  mutable static variable (checked at `ee851cb`).

**Steps**

- [ ] 1. Add the tests.

```python
    # ---- A6

    COUNT = "/v1/messages/count_tokens"

    def count(self, srv, content=None, **extra) -> int:
        resp, data = self.post(srv, self.COUNT, content, **extra)
        self.assertEqual(resp.status, 200, data)
        out = json.loads(data)
        self.assertEqual(list(out), ["input_tokens"])
        return out["input_tokens"]

    def test_count_equals_the_usage_of_the_same_body(self):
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

    def test_count_request_forms(self):
        srv = self.server()
        self.assertGreater(self.count(srv, messages=self.TURN2[:2]), 0)   # the last message is the assistant's
        self.assertEqual(self.post(srv, MESSAGES, messages=self.TURN2[:2])[0].status, 400)
        self.assertGreater(self.count(srv, "__too_long__"), 0)
        self.assertEqual(srv.request("GET", self.COUNT)[0].status, 405)
        resp, data = self.post(srv, self.COUNT, messages=[])
        self.assertEqual((resp.status, json.loads(data)["error"]["type"]), (400, "invalid_request_error"))

    def test_both_servers_count(self):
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
```

- [ ] 2. Run `-k count -k mutated`. Expected: the four `test_count_...` tests and the mutation test fail with 404,
  `test_both_servers_count` on the missing field.
- [ ] 3. S.c: rename the body of `rl_messages_request_parse` to
  `static int messages_parse(const char *body, size_t len, rl_chat_request *out, int last_assistant_ok, char *error, size_t cap)`,
  skip the "last message must not be from the assistant" check when the flag is set, and keep the public function as a
  call with 0. Its signature does not change.
- [ ] 4. S.c `handle_connection`, the count route: `backend->count_tokens` NULL keeps today's 404; then the method, then
  `messages_parse(..., 1, ...)` (400), then the callback with `int st = 500;` and a zeroed `char error[512]` (its error goes
  out as 400 when it set 400, else 500), then `{"input_tokens":%u}`. Errors through `refuse` with `anth`. Free the request and
  the body on every path.
- [ ] 5. The callbacks. Q4:

```c
/* dev88: rl_server_backend.count_tokens: the template and the tokenizer only (it runs beside a generation, and with the model unloaded) */
static int q4_count_tokens(void *user, const rl_chat_request *req, uint32_t *tokens, int *status, char *error, size_t cap) {
    const q4srv *c = (const q4srv *)user;
    if (!rl_server_qwen4_effort(req, error, cap)) { *status = 400; return 0; }
    rl_text_span *spans = NULL;
    uint32_t n = 0;
    char *prompt = rl_server_prompt_spans(req, RL_TOOLS_QWEN4, &spans, &n);
    const int32_t count = prompt ? rl_tokenizer_encode_spans(c->tk, prompt, spans, n, NULL, 0, error, cap) : -1;
    free(prompt); free(spans);
    if (count < 0) { if (!error[0]) snprintf(error, cap, "out of memory"); return 0; }
    *tokens = (uint32_t)count;
    return 1;
}
```

  Q3 `engine_count_tokens`: the same with `rl_server_prompt(req, c->tool_format)` and
  `rl_tokenizer_encode(c->tokenizer, prompt, strlen(prompt), 1, NULL, 0, error, cap)`, no effort check. FAKE
  `fake_count_tokens`: the effort check of A3, then `strlen` of the prompt; it takes no lock and does not touch
  `f->state`. Add `.count_tokens = ...` to the three initialisers. "Endpoints" in both `usage()`, S.h's comment:
  `POST /v1/messages (Anthropic; stream true/false) and /v1/messages/count_tokens`.
- [ ] 6. `tests/test_native_server_anthropic.py`: `test_count_tokens_is_404_and_get_is_refused` becomes
  `test_count_tokens_and_get_is_refused`: `?beta=true` answers 200 with `input_tokens` above 0; the `GET /v1/messages`
  line stays.
- [ ] 7. All server tests, the two build scripts, commit: `dev88: POST /v1/messages/count_tokens`.

**Acceptance.** All server tests `OK`; both builds without a warning.

**Traps**
- Count with the same encoder as `generate` (spans on Q4, plain on Q3): the ids of request text that looks like a
  control token differ between the two.
- `messages_parse` with the flag set must never reach the chat route: `generate` assumes the last message is not the
  assistant's.

**Result page.** Section "A6. Counting tokens": the rule for N, what runs on which thread. CHANGELOG:
"`POST /v1/messages/count_tokens` on both native servers, with the server's own template and tokenizer."

---

## WP A7: Send timeout and disconnect detection

**Outcome.** A client that crashed, was closed or stopped reading no longer keeps the only worker busy, not even while its
prompt is read; a client that gave up on a long prompt and sends it again goes on where the server stopped.

**Files**
- Modify S.h: `rl_server_config` (126, `int read_timeout_s;`).
- Modify S.c: `sink_state`, `client_closed` (2342), `sink_emit` (1872), the failure branch of `run_chat` (2262,
  `sse_error(&s, status, error)`), `rl_server_config_default` (2525), `rl_server_run` (2599, `SO_RCVTIMEO`).
- Modify FAKE: option `--write-timeout S` (and its help line).
- Modify Q4: `q4srv`, `prefill` (110), `prefill_stored` (201), `q4_generate` (262 to 303, and `fed` at 374).
- Modify `scripts/dev/qwen4_server_check.py` (option `--disconnect`), `docs/REDLITE_DEV87_CONTEXT.md` 153 (`does not stop it`).

**Interfaces**
- Produces: `int write_timeout_s;   /* dev88: per-send timeout, a client that stops reading is dropped (default 30) */`
  after `read_timeout_s`; `double checked_ms;` in `sink_state`; `int partial;` in `q4srv`.
- Produces: Q4's `prefill` and `prefill_stored` return 1 (done), 0 (error, `error` set) or 2 (stopped between two chunks, the
  state holds every id up to `rl_qwen4_metal_position`). B1 relies on `history_len` being that position after a request.

**Decisions**
- One rule for every path (text, thinking, tool-call capture, non-streaming, prefill): `sink_emit` asks
  `client_closed(fd)` at most every 250 ms and sets `client_gone`, which already stops a generation.
- `client_closed` also counts a reset connection as closed: `recv` returning -1 with an error other than `EAGAIN`,
  `EWOULDBLOCK` or `EINTR`.
- A client that shuts down its sending side and waits for the answer counts as gone. That is already so for every job
  when it leaves the queue; the rule only becomes the same during generation.
- **Prompt reading on Qwen4.** Today Q4 113 ignores the result of the empty emit and reads the prompt to its end "for the
  retry". But the retry of the same request reuses nothing: `rl_prefix_reuse` and the mark both need a prompt longer than
  what the state holds. So a client with a timeout keeps the server busy for minutes and then starts from zero again, for
  ever. From now on the prefill stops at the next chunk boundary (2048 tokens, some 2 s on the M4 Max 48 GiB) when the emit
  returns 0, and the ids read so far stay as the history: the same request extends them.
- The resumed prefill cuts its chunks as the cold one would (`partial` sends it through `prefill_stored` again), so its
  answer is that of a cold run and `--state-dir` still stores its checkpoints.
- Not covered: a client that leaves during the last chunk (the state then holds the whole prompt and its retry starts over,
  from a `--state-dir` checkpoint when there is one), and the Qwen3-Next server, which asks nothing while it reads a prompt.
- No new option on the real servers. The timeout is 30 s, set with `SO_SNDTIMEO` next to `SO_RCVTIMEO`, with the same
  "0 or less means 30".

**Steps**

- [ ] 1. Add the tests.

```python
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
        self.assertEqual(self.log(srv).count("client disconnected after"), 3)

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
        self.assert_answers_soon(srv, 5.5)   # one timeout, not one per write
        self.assertIn("client disconnected after", self.log(srv))
```

- [ ] 2. Run `-k client_that`. Expected: three failures: `TimeoutError` (or more than 4 seconds), `True is not false`, `server
  did not start` (the option is unknown).
- [ ] 3. S.h, `rl_server_config_default` (30), `rl_server_run`, FAKE's option (`cfg.write_timeout_s`). Run
  `-k stops_reading`: it passes.
- [ ] 4. S.c: move `client_closed` above `sink_emit` and return
  `r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)`. In `sink_emit`, after the
  `stop_matched` line:

```c
    if (!s->client_gone) {   /* dev88: also where nothing is written for a long time: no stream, a tool call being captured */
        const double now = mono_ms();
        if (now - s->checked_ms >= 250.0) { s->checked_ms = now; s->client_gone = client_closed(s->fd); }
    }
```

  In `run_chat`, when `!ok`: `if (s.stream && s.headers_sent) { if (!s.client_gone) sse_error(&s, status, error); }`, the
  `else if` after it as it is. (A second write to a client that stopped reading would block for another timeout. The fake
  never fails after its client left, so no test reaches this line.)
- [ ] 5. All server tests three times in a row (these tests depend on time), then commit:
  `dev88: a client that leaves or stops reading frees the worker`.
- [ ] 6. Q4, the two prefill functions. First a test on the source, the only one possible without a model; it fails:

```python
    def test_the_qwen4_prefill_asks_whether_the_client_is_there(self):
        text = (NATIVE / "redlite_native_qwen4_server_cli.c").read_text()
        self.assertIn('if (i && !c->emit(c->sink, "", 0)) return 2;', text)
        self.assertNotIn("(void)c->emit(", text)
```

  In `prefill` the emit line becomes
  `if (i && !c->emit(c->sink, "", 0)) return 2;   /* dev88: the client left (or Ctrl-C): the state holds the chunks before this one */`,
  and the function's comment names the three results. In `prefill_stored` the call in the loop becomes
  `const int r = prefill(c, ids + at, cps[k] - at, error, cap);` / `if (r != 1) return r;`.
- [ ] 7. Q4, `q4_generate`. Add `int partial;   /* dev88: the state is a cold prompt read in part (its client left): the retry cuts
  the same chunks */` to `q4srv`. The line that declares `cold` becomes

```c
    const int partial = c->partial, stored = c->states.dir && !reused;   /* dev87: the disk store takes over where the in-memory state does not apply */
    const int cold = !reused || partial;   /* dev88: a prompt read in part goes on as the cold run would */
    c->partial = 0;
```

  and from the prefill to `free(ids);` (which stays, as does A4's line before `t_prefill`):

```c
    const int pre = cold ? prefill_stored(c, ids, (uint32_t)needed, reused, error, cap) : prefill(c, ids + reused, (uint32_t)needed - reused, error, cap);
    int ok = pre != 0;
    const uint32_t at = pre == 2 ? rl_qwen4_metal_position(c->m) : (uint32_t)needed;   /* the ids the state holds now */
    const double prefill_ms = now_ms() - t_prefill;
    if (ok) {
        memcpy(c->history, ids, (size_t)at * sizeof(uint32_t));
        c->history_len = at;
        c->partial = pre == 2 && cold;
        if (pre == 1 && c->reuse && rl_qwen4_metal_mark(c->m, error, cap)) {
            c->mark_len = (uint32_t)needed;
            if (c->mtp) memcpy(c->mark_h, c->h_prev, c->W * sizeof(float));
        }
        error[0] = '\0';
    }
```

  Then `int fin = pre == 2;` in place of `int fin = 0;`, `if (ok && !fin) { u = ...` in place of `if (ok) { u = ...` before the
  loop (there are no logits to sample from), and `const uint32_t fed = at - reused;` in the log line.
- [ ] 8. `scripts/dev/qwen4_server_check.py`: `import http.client` and `import socket`, the function below after `state_check`, the
  option `--disconnect` (`action="store_true"`, help `dev88: only the check of a client that leaves while its prompt is read`) and,
  after the `--state` line of `main`, `if args.disconnect: return 0 if disconnect_check(args) else 1`. Add two lines to the
  module's docstring. `python3 scripts/dev/qwen4_server_check.py --help` must show the option; running it is the integrator's.

```python
def disconnect_check(args) -> bool:
    """dev88: a client leaves while its prompt (about 14,000 tokens, seven chunks) is read. The server stops within a chunk, and
    the same request again reuses what was read and answers as a server that starts cold."""
    para = (ROOT / "tests" / "fixtures" / "long_context_prompt.txt").read_text()
    body = {"temperature": 0, "max_tokens": args.max_tokens, "reasoning_effort": "off",
            "messages": [{"role": "user", "content": para * 11 + "\nSummarize the text above in two sentences."}]}
    data = json.dumps(body).encode()

    def running(port):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        conn.request("GET", "/health")
        out = json.loads(conn.getresponse().read())
        conn.close()
        return out["running"]

    srv, port = start(args.model, args, "--context", "16384")
    try:
        with socket.create_connection(("127.0.0.1", port)) as sock:
            sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s" % (len(data), data))
            time.sleep(4)   # one to three chunks of 2048 tokens at the 650 to 950 tok/s this Mac reads
        t0 = time.monotonic()
        while running(port) and time.monotonic() - t0 < 60:
            time.sleep(0.05)
        freed = time.monotonic() - t0
        again, usage, _ = stream_chat(port, body)
    finally:
        rc, err = stop(srv)
    cold_srv, cold_port = start(args.model, args, "--context", "16384")
    try:
        cold, _, _ = stream_chat(cold_port, body)
    finally:
        cold_rc, _ = stop(cold_srv)
    cached, total = usage["prompt_tokens_details"]["cached_tokens"], usage["prompt_tokens"]
    print(f"left after 4 s: worker free {freed:.1f} s later; again: cached {cached}/{total}, {'identical' if again == cold else 'DIFFERENT'}: {again!r}")
    ok = "client disconnected after 0 tokens" in err and freed < 6 and 0 < cached < total and cached % 2048 == 0 \
        and again == cold and bool(cold) and rc == 0 and cold_rc == 0
    print(f"QWEN4 DISCONNECT CHECK: {'YES' if ok else 'NO'}{mtp_tag(args)}")
    return ok
```

- [ ] 9. `docs/REDLITE_DEV87_CONTEXT.md` 153: the sentence "A client that disconnects during the prefill does not stop it: its
  retry finds the state." becomes "A client that disconnected during the prefill did not stop it, and an identical retry
  started over; since dev88 the prefill stops at the next chunk and the retry goes on from there
  (REDLITE_DEV88_CLIENTS.md)." Write the page name in that sentence as a Markdown link, `[REDLITE_DEV88_CLIENTS.md](REDLITE_DEV88_CLIENTS.md)`.
- [ ] 10. All server tests, the two build scripts, `PYTHONPATH=. python3 -m unittest tests.test_site`, commit:
  `dev88: the Qwen4 server stops reading a prompt nobody waits for, and the retry goes on from there`.

**Acceptance.** All server tests `OK` three times; both builds without a warning. The Q4 half is **implemented**, not tested,
until the integrator's `QWEN4 DISCONNECT CHECK: YES`.

**Traps**
- Do not use a non-blocking socket for the worker's writes: `ping_queued` switches the flag on and off around its own
  write, and a full buffer would drop a client that is only slow.
- `client_gone` must be set before the generation is stopped: `run_chat` uses it to skip the answer.
- `pre == 2` is not a failure: with `ok = 0` the end of `q4_generate` would throw the state away. And no mark there: a mark in
  the middle of a prompt would later be taken for the end of one.
- `history_len` must equal `rl_qwen4_metal_position` after a stop, or the next request finds no state (that is the first
  condition of the reuse). Copy `at` ids, not `needed`.
- A client that sent bytes after its body and then left is not noticed this way (the peek returns those bytes). It is
  noticed at the next write.

**Result page.** Section "A7. Clients that leave": the rule, the two times (250 ms, 30 s), what the Qwen4 server keeps of a
prompt it stopped reading, the two cases not covered. CHANGELOG: "A client that disconnects is noticed within 250 ms of
generation on every path, and one that stops reading is dropped after 30 s. The Qwen4 server stops reading a prompt when its
client leaves, and the same request again goes on from there." CLAUDE.md: `python3 scripts/dev/qwen4_server_check.py MODEL
--ple TABLE --disconnect [--mtp]   # dev88: a client leaves while its prompt is read, the retry reuses it`.

---

## WP A8: SDK conformance suite, Claude Code recipe

**Outcome.** The official OpenAI and Anthropic Python SDKs work against the native servers, and the documentation says
how to start Claude Code so that it knows the real context window.

**Files**
- Create `scripts/dev/sdk_venv.sh`, `tests/test_native_server_sdk.py`.
- Modify `docs/REDLITE_DEV87_SERVER.md`: 43 to 46, 48 to 89, 110 to 118.

**Interfaces**
- Consumes: everything A1 to A7 produced.
- Produces: `.deps/venv-sdk/bin/python`, a virtual environment outside git.

**Decisions**
- Pinned versions: `openai==3.76.1` and `anthropic==2.25.0`, the newest on PyPI on 2026-12-24. They are test tools, never
  a requirement; without them the suite is skipped (so `make test`, `make sanitize` and hosted CI skip it).
- Every client is made with `max_retries=0`, so a failure is not hidden by a retry, and the environment variables that
  redirect an SDK (`OPENAI_*`, `ANTHROPIC_*`, proxies) are removed for the run.
- The recipe's variables, each checked on 2026-12-24 in the official documentation (`export NAME=value` in the document):

| Variable | Value | Why | Source |
| --- | --- | --- | --- |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS` | the server's context (`context_length` of `/v1/models`, 131072 by default from 40 GiB of RAM) | Claude Code assumes 1M tokens for a model id it does not know (since 2.1.323) and would compact too late; for an id that does not start with `claude-` the variable is enough on its own | [model-config](https://code.claude.com/docs/en/model-config), [llm-gateway-protocol](https://code.claude.com/docs/en/llm-gateway-protocol) |
| `CLAUDE_CODE_MAX_OUTPUT_TOKENS` | `16000` | the default for an unknown model is 32000, a quarter of the context | [env-vars](https://code.claude.com/docs/en/env-vars) |
| `ENABLE_TOOL_SEARCH` | `false` | on by default behind a custom base URL since 2.1.304; the server has no deferred tools: every definition is in the prompt anyway | [mcp](https://code.claude.com/docs/en/mcp), [env-vars](https://code.claude.com/docs/en/env-vars) |
| `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC` | `1` | no update checks or telemetry (already in the recipe) | [env-vars](https://code.claude.com/docs/en/env-vars) |
| `CLAUDE_CODE_DISABLE_TERMINAL_TITLE` | `1` | no background request for a session title: it would replace the one state the server holds | same page |
| `CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION` | `false` | the same, for prompt suggestions | same page |
| `CLAUDE_CODE_ENABLE_AWAY_SUMMARY` | `0` | the same, for session recaps | same page |

- Not in the recipe: `CLAUDE_CODE_AUTO_COMPACT_WINDOW` (its documented minimum is 100000, so it cannot describe a 65536
  context, and the first variable already moves the compaction); `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS` (the server
  ignores the fields it removes).

**Steps**

- [ ] 1. Create `scripts/dev/sdk_venv.sh` (executable):

```bash
#!/usr/bin/env bash
# Development-only: a virtual environment with the official OpenAI and Anthropic Python SDKs for
# tests/test_native_server_sdk.py. Downloads the two packages and their dependencies from PyPI into .deps/venv-sdk.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
VENV="$ROOT/.deps/venv-sdk"
mkdir -p "$ROOT/.deps"
[[ -x "$VENV/bin/python" ]] || python3 -m venv "$VENV"
"$VENV/bin/python" -m pip install --quiet --disable-pip-version-check "openai==3.76.1" "anthropic==2.25.0"
"$VENV/bin/python" -c 'import anthropic, openai, sys; print(f"python {sys.version.split()[0]}, openai {openai.__version__}, anthropic {anthropic.__version__}")'
```

- [ ] 2. Run it. Expected last line: `python 3.X.Y, openai 3.76.1, anthropic 2.25.0`.
- [ ] 3. Create `tests/test_native_server_sdk.py`. The names in the comments are the cases of the study (A: Anthropic,
  O: OpenAI). Cases left out, because the server does not do them: forced tool choice, `response_format`, the
  Responses API, request ids.

```python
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
```

- [ ] 4. Run it in the environment (command in the file's docstring). Expected: 15 tests, `OK`, and no `skipped`. This
  file was written without running it: when a test fails because an SDK name or argument changed, correct the test and
  say so in "Deviations"; when it fails because the server's answer is wrong, correct the server with a test in
  `test_native_server_clients.py` first. Never loosen an assertion on an answer to get past it.
- [ ] 5. Run all server tests with the system `python3`. Expected: `OK (skipped=N)`, the SDK tests among the skips
  (unless that Python has the SDKs).
- [ ] 6. Edit `docs/REDLITE_DEV87_SERVER.md`. At the top add: "Changed in dev88:
  REDLITE_DEV88_CLIENTS.md." (the page name as a Markdown link, `[REDLITE_DEV88_CLIENTS.md](REDLITE_DEV88_CLIENTS.md)`). Then:
  - section 3 (43 to 46): after "on both native servers." add "Since dev88 the message starts with `prompt is too long: N
    tokens > M maximum`, and `max_tokens` no longer counts: the answer stops at the context's end.";
  - section 4, the parenthesis at the end of its first paragraph becomes "(the context overflow is a 400
    `invalid_request_error` whose message starts with `prompt is too long: N tokens > M maximum`; a body over 32 MiB is a 413
    `request_too_large`)";
  - section 4, "Mapped": images, documents and unknown blocks become a line of text; `minimal` and `max` efforts; `usage`
    has the four fields; `message_start` carries the prompt's count when it is known; `GET /v1/models` in Anthropic form;
  - "Not mapped": remove images, documents and `count_tokens`;
  - the Claude Code recipe: keep the paragraph and add the new variables of the table above as a shell block of bare
    `export NAME=value` lines, the reason of each in a list below it, never as a comment in the block (interactive zsh,
    the macOS default, does not treat `#` as a comment: an apostrophe in one leaves a quote open and no variable is set),
    the first line being `export CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072` (the server's context_length), and "checked
    against Claude Code's documentation on 2026-12-24" with the links;
  - "Scope boundary", the last bullet (116 and 117, "The Anthropic endpoint is in the native servers only ... sub-agents
    queue.") becomes: "The Anthropic endpoint described here is the native servers' own. The pinned llama-server behind
    `redlite serve --qwen4` registers `/v1/messages` and `/v1/messages/count_tokens` too; this project has not tested them.
    Images are not read; one connection is served at a time, so Claude Code's parallel sub-agents queue."
  The paragraph "Tried once, on the Apple M4 Max" is a dated observation: leave it.
- [ ] 7. `PYTHONPATH=. python3 -m unittest tests.test_site` (links between documents resolve), then commit:
  `dev88: official SDKs against the native server core, the Claude Code recipe tells the context window`.
- [ ] 8. The checks before handing the branch over: `ruff check redlite tests --select E9,F63,F7,F82`, `make test`, and
  `scripts/dev/local_ci.sh` through the lock (the last command of "Commands of this track", the whole line).
  Expected: `All checks passed!`, `OK`, `LOCAL CI: PASS`.

**Acceptance**
- `PYTHONPATH=. .deps/venv-sdk/bin/python -m unittest discover -s tests -p 'test_native_server_sdk.py' -v 2>&1 | tail -3`
  ends with `OK`; `grep -c skipped` on the full output is 0.
- `LOCAL CI: PASS`.

**Traps**
- An all-skipped run also ends with `OK`. Look at the skip count, always.
- `.deps/` is per worktree and not in git: run `sdk_venv.sh` in the worktree you test.
- The installed Claude Code changes often; the table is true for the date it gives. Do not add a variable from memory.

**Result page.** Section "A8. SDK suite and Claude Code": the versions `sdk_venv.sh` printed, the date, the number of
tests, the cases left out. "Scope boundary": implemented and tested without a model on both servers' shared core; the
real servers' own lines (messages, the `max_tokens` rule, count callbacks, backend fields, the interrupted prefill) compile
and are checked on the model only by the integrator's steps below; the Qwen3-Next server says nothing while it reads a
prompt and does not notice there that its client left; images are not read; Claude Code's limit of about 600 s remains;
whether Claude Code compacts on the overflow message is open until the integrator's run; nothing measured on 24 GiB.
CLAUDE.md entry: the two commands of the test file's docstring. `docs/README.md` entry: one row for `REDLITE_DEV88_CLIENTS.md`. CHANGELOG: "`tests/test_native_server_sdk.py`
runs the official OpenAI and Anthropic SDKs against the server core."

---

## Integrator: the real model (outcome O1)

Not a step for the implementer. After the branch passed review, on the machine of section 4 of the master page, with its
variables set in the same shell, from the worktree (`scripts/build_server.sh` and `scripts/build_qwen4_server.sh` first).

- [ ] 1. The Qwen4 server. Expected last lines `QWEN4 SERVER CHECK: YES`, `QWEN4 DISCONNECT CHECK: YES` twice (a suffix names
  MTP) and `QWEN4 STATE CHECK: YES` (the interrupted prefill shares its code with the checkpoints).

```bash
$GPU python3 scripts/dev/qwen4_server_check.py "$MODEL" --ple "$PLE" --mtp
$GPU python3 scripts/dev/qwen4_server_check.py "$MODEL" --ple "$PLE" --disconnect
$GPU python3 scripts/dev/qwen4_server_check.py "$MODEL" --ple "$PLE" --disconnect --mtp --mtp-depth 2
$GPU python3 scripts/dev/qwen4_server_check.py "$MODEL" --ple "$PLE" --state --mtp
```

- [ ] 2. The Qwen3-Next server, `QWEN3` being the reference GGUF of `CLAUDE.md` (`models/` of the main checkout; skip and say so
  if it is not on disk): `$GPU python3 scripts/dev/server_check.py "$QWEN3"` ends with `SERVER CHECK: YES`. Then a server with
  `--context 4096 --cache-mib 4096` answers a short chat with `"max_tokens": 32000` with a 200, not a 400.
- [ ] 3. Two real tasks and a conversation that outgrows its context. Save this as `$DEV88_OUT/A8/real.sh` and run it from the
  worktree with `$GPU bash "$DEV88_OUT/A8/real.sh"`, in the background. It stops only the servers it started.

```bash
#!/usr/bin/env bash
set -uo pipefail
OUT="$DEV88_OUT/A8"; PORT=8091; URL="http://127.0.0.1:$PORT"; SRV=
WORK="$(mktemp -d)"   # outside every checkout: both agents read the CLAUDE.md or AGENTS.md of the folders above their own
stop() { if [ -n "$SRV" ]; then kill -INT "$SRV"; wait "$SRV"; SRV=; fi; }
trap stop EXIT
serve() {   # serve CONTEXT LOG
  .deps/redmetal/redlite-qwen4-server "$MODEL" --ple "$PLE" --port $PORT --context "$1" --cache-mib 18432 \
    --mtp --mtp-depth 2 --mtp-pmin1 0.7 > "$OUT/$2" 2>&1 &
  SRV=$!
  until curl -sf "$URL/health"; do kill -0 "$SRV" || exit 1; sleep 2; done
}
claude_task() {   # claude_task DIR CONTEXT TOOLS TASK [NAME=VALUE...]
  local dir="$1" context="$2" tools="$3" task="$4"; shift 4
  ( cd "$dir" && env -u ANTHROPIC_API_KEY CLAUDE_CONFIG_DIR="$(mktemp -d)" ANTHROPIC_BASE_URL="$URL" ANTHROPIC_AUTH_TOKEN=none \
    ANTHROPIC_DEFAULT_OPUS_MODEL=qwen4-35b-a3b ANTHROPIC_DEFAULT_SONNET_MODEL=qwen4-35b-a3b \
    ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4-35b-a3b ANTHROPIC_MODEL=qwen4-35b-a3b CLAUDE_CODE_SUBAGENT_MODEL=qwen4-35b-a3b \
    CLAUDE_CODE_MAX_CONTEXT_TOKENS="$context" CLAUDE_CODE_MAX_OUTPUT_TOKENS=16000 ENABLE_TOOL_SEARCH=false \
    CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 CLAUDE_CODE_DISABLE_TERMINAL_TITLE=1 \
    CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION=false CLAUDE_CODE_ENABLE_AWAY_SUMMARY=0 "$@" \
    claude -p "$task" --allowedTools "$tools" < /dev/null )
}
refusals() { grep -E 'refused|failed:' "$OUT/$1" | grep -v 'refused HEAD /api/hello 404'; }   # Claude Code's start-up probe

# 1. a small fix, by both agents
serve 131072 server.log
curl -s "$URL/v1/models"
TASK="test_calc.py fails. Fix calc.py so that every test passes, then run: python3 -m unittest"
for who in pi claude; do
  mkdir -p "$WORK/$who"
  printf 'def mean(xs):\n    return sum(xs) / (len(xs) + 1)\n' > "$WORK/$who/calc.py"
  printf 'import unittest\nfrom calc import mean\n\nclass T(unittest.TestCase):\n    def test_mean(self):\n        self.assertEqual(mean([1, 2, 3]), 2)\n' > "$WORK/$who/test_calc.py"
done
./bin/redlite delegate --no-start --port $PORT --context 131072 --cwd "$WORK/pi" "$TASK" > "$OUT/pi.log" 2>&1
claude_task "$WORK/claude" 131072 "Read,Edit,Glob,Grep,Bash(python3 -m unittest)" "$TASK" > "$OUT/claude.log" 2>&1
for who in pi claude; do echo "== $who"; ( cd "$WORK/$who" && python3 -m unittest 2>&1 | tail -1 ); done
echo "== refused or failed requests"; refusals server.log
stop

# 2. more text than the context holds; Claude Code told to compact only when the server says so
serve 32768 compact_server.log
mkdir -p "$WORK/notes"
for n in 1 2 3 4 5; do
  { for i in $(seq 1 400); do echo "Line $i of note $n: the quick brown fox jumps over the lazy dog."; done; echo "The word of note $n is w$((n * 7))."; } > "$WORK/notes/note$n.txt"
done
claude_task "$WORK/notes" 32768 "Read" "Read note1.txt, note2.txt, note3.txt, note4.txt and note5.txt, one at a time, each whole. Then list the word given on the last line of each." \
  CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT=1 CLAUDE_CODE_MAX_OUTPUT_TOKENS=4000 > "$OUT/compact.log" 2>&1
echo "== compaction"; refusals compact_server.log; tail -5 "$OUT/compact.log"
cp -R "$WORK" "$OUT/work"
```

  Expected of part 1: `/health` with `"context":131072`, `== pi` / `OK`, `== claude` / `OK`, and nothing under "refused or failed
  requests": each line there is something a client sends that this track missed; read it before going on. The `prompt=` and
  `cached=` values in `server.log` must show later turns of each client reusing most of the prompt.

  Expected of part 2: at least one `failed: prompt is too long: N tokens > 32767 maximum` with N above 32767, after it a
  `request` line with a much smaller `prompt=`, and an answer in `compact.log`. The variable is documented to make Claude Code
  compact only after a too-long error it recognizes (model-config, read 2026-12-25), so this is what tells whether it
  recognizes ours. If it stops with the error instead, A3's outcome is not reached: correct the CHANGELOG sentence, record it in
  `docs/WHAT_DID_NOT_WORK.md` and tell the owner. If the task never overflows, add notes and run part 2 again.
- [ ] 4. Add the outcome to the result page: which of the checks above passed, and one field observation per client: machine,
  date, model file, Claude Code and pi versions, turns, seconds. One task each proves that the route works, nothing about
  quality or speed.
