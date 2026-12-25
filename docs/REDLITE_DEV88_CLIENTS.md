# dev88: the native servers and agent clients

What changed in `redlite-server` and `redlite-qwen4-server` for agent clients (plan:
`docs/REDLITE_DEV88_PLAN_A_CLIENTS.md`). Tested without a model unless a line says otherwise.

## A1. Pings while a tool call is written

A tool call is sent whole, once the model has closed it, because only then is it known to be well formed. Until
2026-12-25 nothing went out while it was written, so a long one (a file to write) left the stream silent and a client
with an idle timeout could close the request. A streaming client now gets the ping the server already had (`: ping` on
`/v1/chat/completions`, the `ping` event on `/v1/messages`) while a tool call is captured, once `ping_ms` has passed
since the last byte written to it, as it already did during the queue wait and the Qwen4 prefill. Text or thinking that
the server holds back (trailing whitespace with tools on, a partial stop sequence or `<tool_call>`) still sends no ping.
Tool arguments are still not streamed.

`redlite-server` (Qwen3-Next) had `ping_ms` 0 and now sets 10000, as the Qwen4 server does. It still says nothing while
it reads a prompt, because its backend emits nothing there. Not fixed. With `ping_ms` set it also pings a streaming
request that waits in the queue, so such a request gets its 200 and headers early and a later error (a prompt that does
not fit) reaches it as an `error` event, not as an HTTP status.

Tests, in `tests/test_native_server_clients.py`, against the fake backend:

| Test | What it pins |
| --- | --- |
| `test_pings_while_a_tool_call_is_written` | at least two pings during a slow call, on both routes; the call and `message_start` come once; no ping without `stream` |
| `test_no_ping_when_text_went_out_less_than_ping_ms_ago` | the ping counts from the last byte written, not from the last ping |
| `test_no_pings_when_they_are_off` | `ping_ms` 0 sends none |
| `test_both_servers_ping` | both server CLIs set 10000 (read from the source: the real servers need a model) |

A trap, checked on 2026-12-25 with scratch builds of the fake server: with the ping in the capture branch but without
text writes updating `last_ms` (`sse_ping` still does), the second test counts 1 ping, at the start of the call, where
there should be none. With neither writing it, every captured token pings: 27.

Claude Code stops at about 600 s whatever the server sends (`docs/WHAT_DID_NOT_WORK.md`, "Pings to keep Claude Code
waiting"). This change does not alter that.

## A2. Images, documents and refused requests

A client keeps what it sent in the history and sends it again, so a refused image (a tool that returned a screenshot)
failed every later request of the conversation. A content block the server cannot read now becomes a line of text, on
both APIs, in message content and in tool results, for every role that accepts an array:

| Block type | Text the model reads |
| --- | --- |
| `image` (Anthropic), `image_url` (OpenAI) | `[image omitted: this server cannot read images]` |
| `document` | `[document omitted: this server cannot read documents]` |
| any other unknown type, for example `tool_reference`, `input_audio`, `file` | `[<type> content omitted]`, with the type as sent |

A placeholder stands on its own line; OpenAI text parts next to each other are still joined without a separator. A
`tool_result` with only non-text parts becomes a tool message made of placeholders. The line holds nothing that changes
between requests, so the next turn still reuses the state.

Still a 400: a part without a `type` (Anthropic), a `type` that is not a string, a text block without `text`
(Anthropic), a `tool_result` without `tool_use_id`, `tool_use` outside an assistant message, `tool_result` outside a
user message, `thinking` outside an assistant message, and a non-text block in the top-level `system` array
(Anthropic). `defer_loading` on an Anthropic tool was already ignored; a test now says so.

A request body may have 32 MiB (8 before). A larger one is a 413 (`request_too_large` on `/v1/messages`): up to 64 MiB
the server reads and drops the rest first, so the client reads the answer; above that it answers and closes. `\u0000`
in a JSON string of a request is read as U+FFFD, as invalid UTF-8 is; a raw NUL byte in the body stays a 400. In the
JSON of a tool call the model writes (Qwen3-Next), the escape is not replaced: the call goes out as text, as written.

The refused body is read by the accepting thread, so `/health` and new connections wait while it is drained: up to
64 MiB, also for a request without the right key (8 MiB before).

Every refusal the server makes when it reads a request (and every refused token count) leaves one line in the log,
`[redlite-server] refused METHOD PATH STATUS: MESSAGE`: no header, no key, no query string, control characters escaped (DEL and the C1 controls shown as `?`), `-` for a
method or path that was not read. The 503 a queued request gets at shutdown is not logged.
Errors a generation ends with were logged already (`request N failed`).

Tests, against the fake backend: `tests/test_native_server_clients.py` (the A2 block),
`test_image_block_becomes_text` in `tests/test_native_server_anthropic.py`, and two checks in the server's
`--selftest`.

## A3. Overflow error and effort levels

A prompt that does not fit the context is a 400 on both servers, with one message:

`prompt is too long: N tokens > M maximum; start the server with a larger --context`

`N` is the prompt, `M` is the context minus one (one token of room is needed). OpenAI: type `invalid_request_error`,
code `context_length_exceeded`; Anthropic: type `invalid_request_error`. Claude Code's documentation lists "Prompt is
too long" among the errors it compacts on. Whether it recognizes this server's message has not been observed; that is
the integrator's step.

A streaming request that waited in the queue longer than `ping_ms` already has its 200 and its headers, so it gets the
same error as an `error` event on the open stream. The prompt is not counted before the request is queued.

`max_tokens` past the context is no longer a refusal on `redlite-server` (Qwen3-Next): as on the Qwen4 server, the
answer stops at the context's end with finish reason `length` (`max_tokens` on `/v1/messages`). Agent clients send
`max_tokens` 32000, which failed every request at a context of 4096 or 32768, and compacting could not help.

Effort levels on the Qwen4 template, mapped in `rl_server_qwen4_effort` so that the sampling preset, the thinking state
and the rendered prompt agree:

| Sent | `/v1/chat/completions` (`reasoning_effort`) | `/v1/messages` (`output_config.effort`) |
| --- | --- | --- |
| `none`, `off` | off | ignored (default) |
| `minimal` | `low` | `low` |
| `low`, `high`, `xhigh` | as sent | as sent |
| `medium` | as if not sent: `high`, or off with `enable_thinking` false | ignored (default) |
| `max` | `xhigh` | `xhigh` |
| any other | 400, `supported levels: low, high, xhigh` | ignored (default) |

llama.cpp behind `redlite serve --qwen4` is not mapped: its template code refuses `medium` itself.

One line of the core changed beyond the plan, which expected none there: the OpenAI error of a request that was not
streamed had type `server_error` for an overflow, because the status is still the internal value 1400 when
`send_json_error` picks the type. It now says `invalid_request_error`, as the streamed error event already did.
`test_overflow_wording_on_both_apis` found it.

Tests, against the fake backend: the A3 block of `tests/test_native_server_clients.py` (both APIs, the queued stream,
the effort table, the 400; `test_both_servers_have_the_same_overflow_rule` reads the two real server CLIs' source),
`test_unknown_effort_is_a_400` in `tests/test_native_server_qwen4.py`, and two updated checks in
`tests/test_native_server_anthropic.py`. The fake with `--tool-format qwen4` now refuses an unknown effort, as the real
backend does.

## A4. Usage

`/v1/messages` reports the prompt in two parts, everywhere in this shape:

`{"input_tokens":I,"cache_creation_input_tokens":0,"cache_read_input_tokens":C,"output_tokens":O}`

`C` is the prompt tokens reused from the state the server held (or restored from `--state-dir`) and `I` the rest, so
`I + C` is the whole prompt. `cache_creation_input_tokens` is always 0.

`message_start` carries `I` and `C` when the prompt is already counted as the headers go out, with `output_tokens` 0.
When the headers went out earlier (a ping while the request was queued), both are 0. `message_delta` always has the
final values, so a client should take them from there. So that a ping sent during the prefill carries them, the Qwen4
server now sets the reused count before the prefill, not after it.

`/v1/chat/completions` usage is unchanged, `prompt_tokens_details.cached_tokens` included, and stays on the finish
chunk. With `stream_options: {"include_usage": true}` one more chunk follows it, with `"choices":[]` and the same usage,
before `data: [DONE]`. `stream_options` of any other shape is ignored.

Tests, against the fake backend: the A4 block of `tests/test_native_server_clients.py`, and one more condition in the
server's `--selftest`. The Qwen4 server's moved line is in no test: it needs a model.

## A5. Model information and health

`GET /v1/models` on both native servers, with the fields both APIs' clients read (here the fake backend of the tests):

```json
{"object":"list","data":[{"id":"redlite-fake-echo","object":"model","created":0,"owned_by":"redlite","type":"model","display_name":"redlite-fake-echo","created_at":"1970-01-01T00:00:00Z","context_length":32768,"max_completion_tokens":32768,"default_max_tokens":256}],"first_id":"redlite-fake-echo","last_id":"redlite-fake-echo","has_more":false}
```

`GET /v1/models/{id}` (new) answers that one entry. The id is compared as sent, without URL decoding; any other id, the
empty one included, is a 404 `model "X" not found`, and another method is a 405. Errors of `/v1/models` and below (401,
404, 405) have Anthropic's shape when the request has an `anthropic-version` header, OpenAI's otherwise.

The token fields:

- `context_length`: the positions of state the server was started with (`--context`).
- `max_completion_tokens`: the same number. The only limit on an answer is the room the prompt leaves, and a client
  that takes the field as a ceiling must not cut its requests to the default.
- `default_max_tokens`: the answer length used when a request names none.

Known limit: a request without `max_tokens` is cut at that default, 4096 on the Qwen4 server (256 on `redlite-server`),
the thinking included.

`GET /health` and `/v1/health`, still without a key, with no file path:

```json
{"status":"ok","version":"dev","model":"redlite-fake-echo","context":32768,"loaded":true,"queued":0,"running":false}
```

`queued` counts the chat requests that wait, `running` says whether one is being generated, `loaded` is always `true`
here (B1 changes it). The two servers report the `VERSION` file's version; `dev` is what a build without
`REDLITE_VERSION` reports, such as the fake server the tests compile.

`rl_server_backend` has two new fields, `context` and `version`, and the three initialisers name their fields: a field
forgotten in one is silently 0 or NULL. `test_both_servers_describe_themselves` reads the two real servers' source for
that; their answers on a model were not observed.

Tests, against the fake backend: the A5 block of `tests/test_native_server_clients.py`, and the two `/health`
comparisons in `tests/test_native_server.py`, which now read `status` and check that no key or path is in the body.

## A6. Counting tokens

`POST /v1/messages/count_tokens` on both native servers answers `{"input_tokens":N}`. It was a 404, so a client had to
estimate. `N` is the prompt of the same body sent to `/v1/messages`: its `input_tokens` plus its
`cache_read_input_tokens`. It comes from the server's own template and tokenizer, on Qwen4 with the same data spans as
generation (request text that looks like a control token gets the ids `generate` would give it).

The body is parsed as `/v1/messages` parses it, with the same errors, except that the last message may be the
assistant's. There is no context check: a prompt that is too long is counted. POST only (405 `use POST`). A backend
without a tokenizer (`count_tokens` NULL in `rl_server_backend`) still answers 404.

A count runs on a thread of its own, at most two at a time: the accepting thread reads the request and hands the
connection over, so `/health`, new connections and a running generation go on. A third concurrent count is a 503
`overloaded_error`. A count reads its own request, the backend's start-up fields, the renderer and the tokenizer, which
is const after it is created and allocates per call: no model, no state, nothing shared that is written. On shutdown the
server waits for the counts in progress and answers them.

A rendered prompt of more than 8 bytes per token of the context (1 MiB at 131072) is refused with a 413
(`request_too_large`) before it is tokenized. The plan page had the count on the accepting thread with no bound; an
automated review after A6 found that one large request then stalled `/health` and every new connection.

Known limit: the tokenizer's time grows with the square of the longest word without a blank (each BPE merge scans the
whole word again). `redlite-qwen4 tokenize` with ISTA-DASLab's IQ3_S vocabulary on one word of random lower-case
letters, CPU only, one run each on the Apple M4 Max 48 GiB on 2026-12-25: 20,000 bytes 1.6 s, 100,000 bytes 53 s,
200,000 bytes 215 s. So a word near the bound holds its count thread for an hour or more (extrapolated, not run), and a
shutdown waits for it. A chat request with such a word holds the worker the same way, as it did before dev88. The
tokenizer was not changed: its ids are checked against an oracle.

Tests, against the fake backend (its "tokens" are the prompt's bytes): the A6 block of
`tests/test_native_server_clients.py` (equal to the usage of the same body with the json and qwen4 formats, the state
left alone, an answer during a generation, the request forms, 300 mutated bodies that get 200 or 400), and
`test_count_tokens_and_get_is_refused` in `tests/test_native_server_anthropic.py`. For the threads: `/health` within
300 ms during a count, the third count's 503, a count answered at shutdown, the byte bound (the fake's
`REDLITE_FAKE_COUNT_MS` makes a count slow). The two real servers' functions are
only read from the source (`test_both_servers_count`) and compiled: no count was compared on a model.

## A7. Clients that leave

A client that crashed, was closed or stopped reading no longer keeps the only worker busy. One rule covers thinking,
text, a tool call being captured, a request that is not streamed and the Qwen4 prefill: at most every 250 ms, when the
backend hands the server a token (or an empty call during the prefill), the server asks whether the client closed or
reset its side, and stops the generation if it did. A client that shuts down only its sending side and waits for the
answer counts as gone, as it already did when its request left the queue. A client that stops reading is dropped after
30 s on one write (`write_timeout_s` in `rl_server_config`, `SO_SNDTIMEO`). The real servers have no option for it; the
fake has `--write-timeout S`.

The Qwen4 server used to read a prompt to its end for a client that had left, and the same request sent again reused
nothing (the state held the whole prompt, and reuse needs a longer one). It now stops at the next chunk boundary (2048
tokens by default) and keeps the ids read so far as its history. The same request, or any longer one that starts with
those ids, goes on from there, cutting its chunks as the cold run would, and with `--state-dir` the checkpoints are still
stored. No mark is taken at a stop. Ctrl-C during a prefill stops at the same place; the answer is then empty.

Not covered:

- A client that leaves during the last chunk: the state holds the whole prompt and the same request starts over (from a
  `--state-dir` checkpoint when there is one).
- The Qwen3-Next server asks nothing while it reads a prompt.
- Where `poll` does not report a hang-up while bytes are unread (not checked on Linux), a client that sent bytes after
  its body and then left is noticed only at the next write. On macOS it is noticed like any other.
- On Qwen4 the prefill is also cut at the checkpoint positions (the end rounded down to 512 and, with `--state-dir`
  only, the first user turn), and
  the server does not ask at such a cut: a client that left just before one is noticed one chunk later, and a prompt
  whose pieces are each no longer than one chunk is read to the end.

Tests, against the fake backend: the A7 block of `tests/test_native_server_clients.py` (a client that leaves a request
that is not streamed, one that leaves a tool call being written, one that leaves during the prefill, one that never
reads). The Qwen4 server's part is **implemented, not tested**: it compiles, one test reads its source, and
`scripts/dev/qwen4_server_check.py MODEL --ple TABLE --disconnect [--mtp]` is the check on a model, which has not been
run.

## A8. SDK suite and Claude Code

`tests/test_native_server_sdk.py` drives the official SDKs against the server core with the fake backend: 15 tests,
8 with the Anthropic SDK and 7 with the OpenAI SDK. They cover create and stream, a tool round trip with an image in the
tool result or in the next message, a slow tool call with pings, token counting, thinking and replayed reasoning, stop
sequences, request fields, errors (overflow, wrong key) and the model list. `scripts/dev/sdk_venv.sh` makes the
environment they need in `.deps/venv-sdk` (outside git) and downloads the two packages with their dependencies from
PyPI. On 2026-12-25, on the Apple M4 Max, it printed `python 3.12.3, openai 3.76.1, anthropic 2.25.0` and the suite
ran 15 tests, `OK`, none skipped. It passed as written in the plan: no test and no server code was changed for it.
Without the SDKs (`make test`, `make sanitize`, hosted CI) it is skipped.

```bash
bash scripts/dev/sdk_venv.sh
PYTHONPATH=. .deps/venv-sdk/bin/python -m unittest discover -s tests -p 'test_native_server_sdk.py' -v
```

Cases left out, because the server does not do them: forced tool choice, `response_format`, the Responses API, request
ids.

The Claude Code recipe in [REDLITE_DEV87_SERVER.md](REDLITE_DEV87_SERVER.md), section 4, now sets the context window
(`CLAUDE_CODE_MAX_CONTEXT_TOKENS`), the output limit, and switches off tool search and the requests Claude Code makes on
the side. The names and values come from the plan's table, checked against Claude Code's documentation on 2026-12-24.
They were not run here: no Claude Code session was started with them. The shell block was pasted on stdin into
`zsh -f -i`, `zsh -i` and `bash` on 2026-12-25 (the Apple M4 Max) and sets all six in each. Its first version had a
reason as a comment on every line and set none in zsh: interactive zsh does not treat `#` as a comment, and the
apostrophe of the first one left a quote open.

## Scope boundary

Implemented: A1, A2, A3, A4, A5, A6, A7, A8. A1 to A7 are implemented and tested without a model on the core both
servers share. The real servers' own lines (messages, the `max_tokens` rule, the count callbacks, the backend fields,
the interrupted prefill) compile and are checked on a model only by the integrator's steps of the plan page. The
Qwen3-Next server says nothing while it reads a prompt and does not notice there that its client left. Images are not
read. Claude Code's limit of about 600 s remains. Whether Claude Code compacts on the overflow message is open until the
integrator's run. Nothing was measured on 24 GiB.

Tested without a model, on the Apple M4 Max: the protocol tests above, all
`tests/test_native_server*.py`, `make test`, the build of the two real servers, and on 2026-12-25 one
`scripts/dev/local_ci.sh` at the A5 code commit (`LOCAL CI: PASS`; its sanitizer step runs the server tests against an
ASan and UBSan build of the fake server, so all of A1 to A5 went through it). A6 had the same run at its code commit
`7de01e5` on 2026-12-25 (`LOCAL CI: PASS`), A7 at `e6d8ee0` on 2026-12-25 (`LOCAL CI: PASS`), and A8 at `3842b64` on
2026-12-25 (`LOCAL CI: PASS`). Not run: a real
model, a real client, and so the Qwen4 server's part of A7 on a model.
Nothing was measured.

## Entries for shared files

### CHANGELOG.md

- Both native servers ping a streaming client while the model writes a tool call; the Qwen3-Next server now pings too
  (every 10 s of silence).
- Images, documents and unknown content blocks no longer fail a request on the native servers: the model reads a line
  saying that they were left out. Bodies may have 32 MiB (8 before), `\u0000` in a string is read as U+FFFD, and a
  refused request leaves a line in the server's log.
- A prompt that does not fit now answers `prompt is too long: N tokens > M maximum`, the wording Claude Code's
  documentation lists for compaction; `redlite-server` no longer refuses a request whose `max_tokens` goes past the
  context: the answer stops at its end, as on the Qwen4 server; the Qwen4 server accepts the efforts minimal, medium
  and max.
- `/v1/messages` usage separates reused prompt tokens (`cache_read_input_tokens`) from new ones: `input_tokens` alone is
  no longer the whole prompt; `stream_options.include_usage` is honoured.
- `/v1/models` reports `context_length`, `max_completion_tokens` (the context) and `default_max_tokens`,
  `GET /v1/models/ID` exists, `/health` reports version, model, context, queue length and whether a request runs (still
  without a key).
- `POST /v1/messages/count_tokens` on both native servers, with the server's own template and tokenizer.
- A client that disconnects is noticed within 250 ms of generation on every path, and one that stops reading is dropped
  after 30 s. The Qwen4 server stops reading a prompt when its client leaves, and the same request again goes on from
  there.
- `tests/test_native_server_sdk.py` runs the official OpenAI and Anthropic SDKs against the server core.

### CLAUDE.md

In the Commands block:

```bash
curl -s localhost:8080/health   # dev88: status, version, model, context, loaded, queued, running
python3 scripts/dev/qwen4_server_check.py MODEL --ple TABLE --disconnect [--mtp]   # dev88: a client leaves while its prompt is read, the retry reuses it
bash scripts/dev/sdk_venv.sh   # dev88: .deps/venv-sdk with the pinned openai and anthropic SDKs (downloads them from PyPI)
PYTHONPATH=. .deps/venv-sdk/bin/python -m unittest discover -s tests -p 'test_native_server_sdk.py' -v   # dev88: both SDKs against the server core (fake backend)
```

### docs/WHAT_DID_NOT_WORK.md

- Keeping the stream alive during a tool call by calling `sse_ping` from the capture branch alone is wrong: text writes
  did not update `last_ms`, so a ping goes out at the start of every call that follows more than `ping_ms` of text
  (1 ping instead of none in `test_no_ping_when_text_went_out_less_than_ping_ms_ago`, scratch build, 2026-12-25).
  Every byte sent now updates it, in `sse_send`.
- A shell block meant to be pasted must have no inline comments: interactive zsh, the macOS default, does not treat `#`
  as a comment, and the Claude Code recipe's first block set no variable there (an apostrophe in a comment left a quote
  open; `zsh -f -i`, 2026-12-25).

### docs/README.md

One row in "Start here":

| Document | What it covers |
|---|---|
| [REDLITE_DEV88_CLIENTS.md](REDLITE_DEV88_CLIENTS.md) | The native servers and agent clients (dev88): pings during tool calls, placeholders for images, the overflow error, usage, model information, token counting, disconnects, the official SDKs against the server core, the Claude Code recipe |
