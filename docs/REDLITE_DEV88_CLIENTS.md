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
| `test_both_server_sources_set_the_ping_interval` | both server CLIs set 10000 (read from the source: the real servers need a model) |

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

The refused body is read and dropped by the connection's reader, within the times of "Reading a request" below.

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
too long" among the errors it compacts on. It recognized this server's message in the one run made ("Two agent
clients on a model" below).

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
the effort table, the 400; `test_both_server_sources_hold_the_same_overflow_lines` reads the two real server CLIs' source),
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
server's `--selftest`. The Qwen4 server's moved line is pinned only by a test that reads the source; no check on a model looks at
`message_start`.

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
forgotten in one is silently 0 or NULL. `test_both_server_sources_fill_the_backend_fields` reads the two real servers' source for
that; their answers on a model were not observed.

Tests, against the fake backend: the A5 block of `tests/test_native_server_clients.py`, and the two `/health`
comparisons in `tests/test_native_server.py`, which now read `status` and check that no key or path is in the body.

## A6. Counting tokens

`POST /v1/messages/count_tokens` on both native servers answers `{"input_tokens":N}`. It was a 404, so a client had to
estimate. `N` is the prompt of the same body sent to `/v1/messages`: its `input_tokens` plus its
`cache_read_input_tokens`. It comes from the server's own template and tokenizer, on Qwen4 with the same data spans as
generation (request text that looks like a control token gets the ids `generate` would give it).

The body is parsed as `/v1/messages` parses it, with the same errors, except that the last message may be the
assistant's. There is no context check: a prompt longer than the context is counted, up to the byte bound below. POST only (405 `use POST`). A backend
without a tokenizer (`count_tokens` NULL in `rl_server_backend`) still answers 404.

A count runs on the reader thread that read the request (see "Reading a request" below), so a running generation goes
on, and `/health` and new connections too while a reader is free. At most as many counts run at once as there are
readers (8). The first version ran them on two threads of their own and answered a third with a 503
`overloaded_error`; an agent client hit that (below). A count reads its own request, the backend's start-up fields, the renderer and the tokenizer, which
is const after it is created and allocates per call: no model, no state, nothing shared that is written. On shutdown the
server waits for the readers, so counts in progress are answered.

A rendered prompt of more than 8 bytes per token of the context, and more than 1 MiB, is refused with a 413
(`request_too_large`) before it is tokenized: 1 MiB up to a context of 131072, 2 MiB at 262144. The plan page had the count on the accepting thread with no bound; an
automated review after A6 found that one large request then stalled `/health` and every new connection. A prompt far
above the context is of no use to count, and the memory and time it takes grow with its length.

The tokenizer is linear enough for the bound since its long words are merged with a heap
([REDLITE_DEV88_TOKENIZER.md](REDLITE_DEV88_TOKENIZER.md)). Measured on `redlite-qwen4-server` with the launcher's defaults (IQ3_S, `--context 131072`, MTP
depth 2), one run, Apple M4 Max 48 GiB, 2026-12-25: a `count_tokens` whose prompt is one word of 1,048,000 random
lower-case letters, just under the bound, answered 553,382 tokens in 0.30 s; one of 1,049,000 letters was a 413 after
0.003 s. A count whose client has left keeps its reader until it is done, for this word 0.30 s, and shutdown waits for
it. A longer context raises the bound and the time with it (not measured).

Tests, against the fake backend (its "tokens" are the prompt's bytes): the A6 block of
`tests/test_native_server_clients.py` (equal to the usage of the same body with the json and qwen4 formats, the state
left alone, an answer during a generation, the request forms, 300 mutated bodies that get 200 or 400), and
`test_count_tokens_and_get_is_refused` in `tests/test_native_server_anthropic.py`. "Equal to the usage" there compares two
lengths of the same rendered prompt, so it checks parsing and rendering; token counts are compared on a model (see
"Checks on a model"). For the threads: `/health` during
a count, eight counts at once all answered together with a chat request sent meanwhile, a count answered at shutdown, the byte bound (the fake's
`REDLITE_FAKE_COUNT_MS` makes a count slow). The two real servers' functions are
only read from the source (`test_both_server_sources_give_a_token_counter`) and compiled.

## A7. Clients that leave

A client that crashed, was closed or stopped reading no longer keeps the only worker busy. One rule covers thinking,
text, a tool call being captured, a request that is not streamed and the Qwen4 prefill: at most every 250 ms, when the
backend hands the server a token (or an empty call during the prefill), the server asks whether the client closed or
reset its side, and stops the generation if it did. A client that shuts down only its sending side and waits for the
answer counts as gone, as it already did when its request left the queue. This is a change of behaviour for a request
that was being generated: TCP does not tell a half-close from a client that exited, and the plan chose to detect the
disconnect this way. A client that stops reading is dropped after
30 s on one write (`write_timeout_s` in `rl_server_config`, `SO_SNDTIMEO`). The real servers have no option for it; the
fake has `--write-timeout S`. On Linux, where only the fake server of the tests runs, a blocked send that had sent a
part of its bytes returns that part when the timeout runs out, and the rest waits a whole timeout again: twice the
time (6.6 s with `--write-timeout 3` on GitHub's Linux runner, ASan build, 2026-12-25; macOS waits before it sends
any byte of a small event, so once).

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
reads). On a model the Qwen4 server's part was checked with
`scripts/dev/qwen4_server_check.py MODEL --ple TABLE --disconnect` (see "Checks on a model"). A resumed prefill with a
`--batch` other than the default was not run on a model.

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

## Reading a request, after the review

An adversarial review of the branch on 2026-12-25 (probes against ASan and TSan builds of the fake server, run by the
reviewer) found no memory error, but several ways one request could hold the server; a second, security review of the
first fix found that the accepting thread could still be held. What changed:

- **Threads.** The accepting thread only accepts, sets the socket options and pings queued clients. Each connection is
  read, parsed and answered or queued by a detached reader thread (8 MiB of stack), at most 8 at a time (`readers` in
  `rl_server_config`; the fake has `--readers`). While every reader is busy a new connection waits in the listen
  backlog, so a burst is served and not refused; after 1 s without a free reader (`reader_wait_ms`, fake
  `--reader-wait-ms`) it is not read: it gets a fixed 503 with `Retry-After: 1` and is closed, and so are the next ones,
  until a reader leaves. At shutdown the server waits for the readers, then for the worker. Chat requests
  are queued in the order they finish being read, no longer in the order they connected.
- **Deadlines.** Waited for with `poll` in slices of at most 250 ms that also see Ctrl-C. The header block: within 10 s
  of the accept. A body must keep arriving at 16 KiB per second and may fall behind by 10 s: the declared
  `Content-Length` buys nothing and nothing sent early is saved up. At worst a reader reads one body for 10 s plus its
  size at 16 KiB per second, 34 minutes for 32 MiB, and only for a holder of the key (anyone, without
  `--api-key-file`). The body of a refused request: without a
  valid key (when one is configured) 1 s in all; otherwise while it keeps coming, at most 5 s of silence and 30 s in
  all; not at all for a client that sent `Expect: 100-continue` and no body byte, because none will come. A missed
  deadline is a 408, or the refusal itself after a drain. Before, only each single `recv` had a timeout: one byte per
  second held `/health` without end and SIGINT did not stop the process. The times are fields of `rl_server_config`; the
  fake shortens them with `REDLITE_FAKE_DEADLINES_MS`, the real servers have no option.
- **GET.** No GET route reads a body: it is answered after the header block, whatever `Content-Length` it declares.
  Before a connection is closed, what has arrived and was not read is dropped without waiting, so that it does not reset
  the answer.
- **JSON values.** At most 1,000,000 per body (strings that are not member names, numbers, literals, arrays, objects),
  counted on the raw text before parsing, and the same for the string of `arguments` of an OpenAI tool call: a 400
  `too many JSON values (limit 1000000)`. An image or a long file is one value. Arrays and objects now grow by doubling.
  With a 30 MiB body whose `tools` is an array of zeros, `/health` from a second connection was answered after 40.15 s
  at `52d015b` and in under 10 ms now (fake backend, `-O1`, one run, M4 Max 48 GiB, 2026-12-25).
- **The log.** The path of a refusal line is cut to 80 bytes, and at most 20 lines are written per 10 s; the next line
  written says how many were dropped.
- **`Expect: 100-continue`** gets `HTTP/1.1 100 Continue` before a body that will be read. curl waited about a second
  without it.

Tests, against the fake backend: the last two blocks of `tests/test_native_server_clients.py`. A third review found the
two regressions of the reader threads that the backlog wait and the silence limit answer: 17 clients at once had 35 of
170 connections reset, and 8 clients that sent 4 MiB and went silent held every reader for minutes. On 2026-12-25, on
the M4 Max, 17 clients at once, 10 rounds, got 170 of 170 answers on this build (the build of `d38fe59`: 111 of 170).
The server tests passed on the ThreadSanitizer build and on the ASan and UBSan build of the fake server, the 16-client
test three times on each. ASan and UBSan reported nothing. ThreadSanitizer reports, when a signal lands on a thread it
watches, only the stop flag that the signal handler writes and the threads read; the last run printed none.

### What the tests do not prove

That `rl_server_run` waits for the readers before it takes the queue apart is only caught by ThreadSanitizer: the
reviewer removed the wait and every test passed in the normal and in the ASan build. CI does not run TSan, because it reports the stop flag that the signal handler writes. By hand, from the
repository:

```bash
cc -O1 -g -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Wpedantic -Werror -Inative -fno-omit-frame-pointer \
   -fsanitize=thread native/redlite_native_server.c native/redlite_native_server_fake.c -lm -pthread -o /tmp/fake-tsan
rm -f /tmp/tsan.report.*
TSAN_OPTIONS="exitcode=0 log_path=/tmp/tsan.report" REDLITE_SERVER_FAKE_BIN=/tmp/fake-tsan PYTHONPATH=. \
   python3 -m unittest discover -s tests -p 'test_native_server*.py'
cat /tmp/tsan.report.*   # expected: only reports on g_stop / on_signal
```

## Known limits

This does not make the server fit for an untrusted network.

- Eight slow connections occupy every reader until their deadlines, and any further one waits 1 s and is turned away,
  `/health` included. No key is needed for that: the headers are what names the key.
- Ctrl-C waits for a thread blocked in a write to a client that stopped reading, up to the 30 s write timeout (29.1 s
  measured by the reviewer on the fake server). The same before this branch. Under launchd a `bootout` would kill the
  server after its exit timeout.
- A holder of the key (anyone, without `--api-key-file`) can send large bodies to 8 readers at once. By the limits, one
  reader can hold a body of 32 MiB, the strings parsed from it (up to two copies of 32 MiB on `/v1/messages`) and
  1,000,000 values of about 50 bytes each with doubled arrays: about 200 MiB, 1.6 GiB for eight. Measured on the fake backend with a 30 MiB body (29 MiB of text and 999,000 other
  values): 145 MiB peak resident memory for one, 915 MiB for eight at once (M4 Max 48 GiB, 2026-12-25). Parsed
  requests also wait in the queue (`--queue`, 16).
- A count holds its reader while it runs, so eight counts at once occupy every reader, `/health` included, until one
  ends. An answer or a refusal to a client that does not read holds its reader for up to the 30 s write timeout.
- A `Transfer-Encoding: chunked` body (501) and a body above 64 MiB (413) are answered without being read, so the client
  may see a reset instead of the answer. So may any client whose bytes arrive after the server closed: a GET with a body
  still on its way (on the M4 Max, 2026-12-25, 0 of 200 lost at 100,000 bytes on an idle machine, but some at that size
  when the client read a moment later, and 5 of 200 at 200,000), and a turned-away request still arriving.

## Scope boundary

Implemented: A1, A2, A3, A4, A5, A6, A7, A8. A1 to A7 are implemented and tested without a model on the core both
servers share. The real servers' own lines (messages, the `max_tokens` rule, the count callbacks, the backend fields,
the interrupted prefill) compile; which of them ran on a model is under "Checks on a model". The
Qwen3-Next server says nothing while it reads a prompt and does not notice there that its client left. Images are not
read. Claude Code's limit of about 600 s remains. Claude Code compacted on the overflow message in one run, with the
variable that run set; nothing else about it is known. Nothing was measured on 24 GiB.

Tested without a model, on the Apple M4 Max 48 GiB, on 2026-12-25, at `8dcb959` (after the three reviews, with
`dev88/tokenizer-bpe` merged): both CI ruff lines, all `tests/test_native_server*.py` (143 tests, `OK`, 15 skipped),
`make test` (426 tests, `OK`, 15 skipped), `scripts/dev/local_ci.sh` (`LOCAL CI: PASS`), and the SDK suite (15 tests,
`OK`, none skipped; openai 3.76.1, anthropic 2.25.0). The agent clients ran afterwards, on the binaries of `8dcb959`:
next section but one.

## Checks on a model

Apple M4 Max 48 GiB, 2026-12-25, one job at a time, binaries of `8dcb959`. Qwen4: ISTA-DASLab IQ3_S with the n-gram
table of Unsloth's UD-Q4_K_XL. Qwen3-Next: Bartowski IQ2_XXS. These are pass or fail checks, not measurements.

| Command | Result |
| --- | --- |
| `qwen4_server_check.py MODEL --ple TABLE --mtp` | `QWEN4 SERVER CHECK: YES (--mtp --mtp-depth 1)`; `count_tokens` 191, and the same body as a message reports 191 input tokens |
| `... --disconnect` | `QWEN4 DISCONNECT CHECK: YES` |
| `... --disconnect --mtp --mtp-depth 2` | `QWEN4 DISCONNECT CHECK: YES (--mtp --mtp-depth 2)` |
| `... --state --mtp` | `QWEN4 STATE CHECK: YES (--mtp --mtp-depth 1)` |
| `server_check.py MODEL` (Qwen3-Next) | `SERVER CHECK: YES`; `count_tokens` 169, the same body as a message 169 input tokens |
| `regress_m4.sh MODEL --quick` (Qwen3-Next) | `pass=57 fail=0 skip=1`; skipped `generate.mtp_greedy`, because the worktree has no `models/` folder with the MTP head |

The `message_start` usage, the overflow message, the `/v1/models` fields and the pings of the two real servers were not
looked at on a model.

## Two agent clients on a model

The integrator's steps of the plan page, on the Apple M4 Max 48 GiB, 2026-12-25, one job at a time. Qwen4:
`redlite-qwen4-server` of `8dcb959` on ISTA-DASLab IQ3_S with the n-gram table of Unsloth's UD-Q4_K_XL, `--cache-mib 18432
--mtp --mtp-depth 2 --mtp-pmin1 0.7`. Claude Code 2.1.330 (`claude -p` with a configuration folder of its own, on
`/v1/messages`), pi 1.3.0 through `redlite delegate --no-start`. The script is the plan page's `real.sh`. One run of
each: this shows that the routes work, nothing about quality or speed.

| Client and task | Outcome | Requests | Time |
| --- | --- | --- | --- |
| pi: fix a one-line bug so that a unit test passes (context 131072) | the test passes | 4 turns, 3 tool calls; prompts of 1525 to 1781 tokens, 1559, 1696 and 1750 of them cached on turns 2 to 4 | 7.7 s (delegate's report) |
| Claude Code: the same task | the test passes | 4 requests; prompts of 20639 to 21267 tokens, 20798, 21032 and 21236 cached on requests 2 to 4 | 59.5 s in the server, 48.3 of them the first prompt |
| Claude Code at a context of 32768, told to compact only when the server says so (`CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT=1`): read five notes that together exceed the context and list the word on the last line of each | all five words right | 14 generations (300,097 prompt tokens read, 8,414 written); 5 requests refused with `prompt is too long: N tokens > 32767 maximum` (N from 32818 to 41039), each followed by requests with a smaller prompt, for example a 1763-token summary and then a prompt of 21191 | about 21 minutes: 980 s of prompt reading and 258 s of writing in the server |

- The first server's log has no refused and no failed request from either client.
- Claude Code recognized the overflow message and compacted, five times, and finished the task: the outcome A3 aimed at,
  observed once, with that variable set. Without it Claude Code compacts by its own count and was not tried.
- In the third run two `count_tokens` requests were answered 503 `overloaded_error` (`too many token counts are
  running`): Claude Code asked for more than two counts at once. It went on. That was the two-count limit of the first
  version, removed afterwards: counts now run on the reader threads (not run again with Claude Code).
- Qwen3-Next: `redlite-server` with `--context 4096 --cache-mib 4096` answered a short chat with `"max_tokens": 32000`
  with a 200 (`finish_reason` `stop`, 14 prompt and 9 written tokens). Before A3 that request was a 400.
- A trap of the script, not of the server: the plan page's `real.sh` does not stop its second server before it ends, so
  a step appended after it talked to that server and left it running outside the GPU lock for seven minutes. It was
  stopped by hand and the Qwen3-Next check was run again on a port of its own.

## For the release

Public sentences that become false once this is released (line numbers at this branch; `README.md` and `site/` are not
edited here because pull requests of the owner are open on them):

- `README.md` 196-197: "no images, no token counting; tried with one Claude Code task, not with an Anthropic SDK
  client". Token counting exists. Images are still not read, but no longer refused: a line of text stands for them. The
  Anthropic SDK ran against the server core with the fake backend, not against a model.
- `site/index.html` 48 (structured data): "without images or token counting".
- `site/index.html` 569-570: "without images or token counting (tried with one Claude Code task, on Qwen4)".
- `docs/REDLITE_DEV86_SUBAGENT.md` 744-745: "no images, no token counting; tried with one Claude Code task only, no
  Anthropic SDK client".

## Entries for shared files

Moved on 2026-12-25 into `CHANGELOG.md`, `CLAUDE.md`, `docs/WHAT_DID_NOT_WORK.md`, `docs/ROADMAP.md` and
`docs/README.md`.
