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

A count runs on a thread of its own, at most two at a time: the reader of the request hands the
connection over, so `/health`, new connections and a running generation go on. A third concurrent count is a 503
`overloaded_error`. A count reads its own request, the backend's start-up fields, the renderer and the tokenizer, which
is const after it is created and allocates per call: no model, no state, nothing shared that is written. On shutdown the
server waits for the counts in progress and answers them.

A rendered prompt of more than 8 bytes per token of the context, and more than 1 MiB, is refused with a 413
(`request_too_large`) before it is tokenized: 1 MiB up to a context of 131072, 2 MiB at 262144. The plan page had the count on the accepting thread with no bound; an
automated review after A6 found that one large request then stalled `/health` and every new connection. The bound is
safe only with the tokenizer's merge loop replaced (`dev88/tokenizer-bpe`, in work): merge this branch after that one.

Known limit: the tokenizer's time grows with the square of the longest word without a blank (each BPE merge scans the
whole word again). `redlite-qwen4 tokenize` with ISTA-DASLab's IQ3_S vocabulary on one word of random lower-case
letters, CPU only, one run each on the Apple M4 Max 48 GiB on 2026-12-25: 20,000 bytes 1.6 s, 100,000 bytes 53 s,
200,000 bytes 215 s. So a word near the bound holds its count thread for an hour or more (extrapolated, not run), and a
shutdown waits for it. A chat request with such a word holds the worker the same way, as it did before dev88. The
tokenizer is not changed on this branch: its ids are checked against an oracle. The cause is its quadratic merge loop,
which another branch (`dev88/tokenizer-bpe`, not merged) replaces. Until then a count whose client has left keeps its
slot until it is done, and shutdown waits for it.

Tests, against the fake backend (its "tokens" are the prompt's bytes): the A6 block of
`tests/test_native_server_clients.py` (equal to the usage of the same body with the json and qwen4 formats, the state
left alone, an answer during a generation, the request forms, 300 mutated bodies that get 200 or 400), and
`test_count_tokens_and_get_is_refused` in `tests/test_native_server_anthropic.py`. "Equal to the usage" there compares two
lengths of the same rendered prompt, so it checks parsing and rendering; token counts are compared on a model (see
"Checks on a model"). For the threads: `/health` within
300 ms during a count, the third count's 503, a count answered at shutdown, the byte bound (the fake's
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
  read, parsed and answered or queued by a detached reader thread (8 MiB of stack), at most 8 at a time
  (`readers` in `rl_server_config`; the fake has `--readers`). A connection that finds no reader free is not read: it
  gets a fixed 503 with `Retry-After: 1` and is closed. At shutdown the server waits for the readers, then for the
  worker and the counts. Chat requests are queued in the order they finish being read, no longer in the order they
  connected.
- **Deadlines.** Waited for with `poll` in slices of at most 250 ms that also see Ctrl-C: the header block within 10 s
  of the accept; a body gets 10 s plus one second for each 16 KiB that has arrived, so the declared `Content-Length` buys
  nothing and an upload at 16 KiB per second or more is not cut; the body of a refused request within 1 s when it carried
  no valid key (and a key is configured), 5 s otherwise. A missed deadline is a 408, or the refusal itself after a
  drain. Before, only each single `recv` had a timeout: one byte per second held `/health` without end and SIGINT did
  not stop the process. The times are fields of `rl_server_config`; the fake shortens them with
  `REDLITE_FAKE_DEADLINES_MS`, the real servers have no option.
- **GET.** No GET route reads a body: it is answered after the header block, whatever `Content-Length` it declares.
- **JSON values.** At most 1,000,000 per body (strings that are not member names, numbers, literals, arrays, objects),
  counted on the raw text before parsing, and the same for the string of `arguments` of an OpenAI tool call: a 400
  `too many JSON values (limit 1000000)`. An image or a long file is one value. Arrays and objects now grow by doubling.
  With a 30 MiB body whose `tools` is an array of zeros, `/health` from a second connection was answered after 40.15 s
  at `52d015b` and in under 10 ms now (fake backend, `-O1`, one run, M4 Max 48 GiB, 2026-12-25).
- **The log.** The path of a refusal line is cut to 80 bytes, and at most 20 lines are written per 10 s; the next line
  written says how many were dropped.
- **`Expect: 100-continue`** gets `HTTP/1.1 100 Continue` before a body that will be read. curl waited about a second
  without it.

Tests, against the fake backend: the last two blocks of `tests/test_native_server_clients.py`. One of them runs 16
clients at once and sends SIGINT among them. On 2026-12-25 it passed three times on a ThreadSanitizer build and three
times on an ASan and UBSan build of the fake server, and all the server tests passed on both. ASan and UBSan reported
nothing. ThreadSanitizer reported only the stop flag that the signal handler writes and the threads read.

## Known limits

This does not make the server fit for an untrusted network.

- Eight slow connections occupy every reader until their deadlines, and any further one is turned away, `/health`
  included. No key is needed for that: the headers are what names the key.
- A holder of the key (anyone, without `--api-key-file`) can send large bodies to 8 readers at once. By the limits, one
  reader can hold a body of 32 MiB, the strings parsed from it (up to two copies of 32 MiB on `/v1/messages`) and
  1,000,000 values of about 50 bytes each with doubled arrays: about 200 MiB, 1.6 GiB for eight. Measured on the fake backend with a 30 MiB body (29 MiB of text and 999,000 other
  values): 145 MiB peak resident memory for one, 915 MiB for eight at once (M4 Max 48 GiB, 2026-12-25). Parsed
  requests also wait in the queue (`--queue`, 16).
- A count that waits for a slot's last answer to be sent, or a refusal to a client that does not read, holds its
  reader for up to the 30 s write timeout.
- A `Transfer-Encoding: chunked` body (501) and a body above 64 MiB (413) are answered without being read, so the client
  may see a reset instead of the answer. The same holds for a 503 `no reader` whose request was still arriving, and for
  a GET that sends a body.
- The tokenizer's time and the count slots, under A6: this branch is to be merged after `dev88/tokenizer-bpe`, which
  removes the quadratic merge loop the count bound relies on.

## Scope boundary

Implemented: A1, A2, A3, A4, A5, A6, A7, A8. A1 to A7 are implemented and tested without a model on the core both
servers share. The real servers' own lines (messages, the `max_tokens` rule, the count callbacks, the backend fields,
the interrupted prefill) compile; which of them ran on a model is under "Checks on a model". The
Qwen3-Next server says nothing while it reads a prompt and does not notice there that its client left. Images are not
read. Claude Code's limit of about 600 s remains. Whether Claude Code compacts on the overflow message is open until the
integrator's run. Nothing was measured on 24 GiB.

Tested without a model, on the Apple M4 Max 48 GiB, on 2026-12-25, at `daedc16` (after the two reviews): `ruff` (the
CI's lint of `redlite` and `tests`), all `tests/test_native_server*.py` (139 tests, `OK`, 15 skipped), `make test` (422
tests, `OK`, 15 skipped), `scripts/dev/local_ci.sh` (`LOCAL CI: PASS`), and the SDK suite (15 tests, `OK`, none
skipped; openai 3.76.1, anthropic 2.25.0). Not run: an agent client (Claude Code, pi) against either server, so the
integrator's step 3 of the plan page is open, and step 2's short chat with `max_tokens` 32000 at a context of 4096.

## Checks on a model

Apple M4 Max 48 GiB, 2026-12-25, one job at a time. Qwen4: ISTA-DASLab IQ3_S with the n-gram table of Unsloth's
UD-Q4_K_XL. Qwen3-Next: Bartowski IQ2_XXS. These are pass or fail checks, not measurements.

| Command | Binaries of | Result |
| --- | --- | --- |
| `qwen4_server_check.py MODEL --ple TABLE --mtp` | `daedc16` | `QWEN4 SERVER CHECK: YES (--mtp --mtp-depth 1)`; `count_tokens` 198, and the same body as a message reports 198 input tokens |
| `qwen4_server_check.py MODEL --ple TABLE --disconnect` | `daedc16` | `QWEN4 DISCONNECT CHECK: YES`; worker free 0.4 s after the client left, the retry reused 2048 of 15400 tokens with the same answer |
| `server_check.py MODEL` (Qwen3-Next) | `daedc16` | `SERVER CHECK: YES` |
| `... --disconnect --mtp --mtp-depth 2` | `482be81` | `YES`; worker free after 5.2 s (the check allows 6), 6144 of 15400 reused, same answer |
| `... --state --mtp` | `482be81` | `QWEN4 STATE CHECK: YES (--mtp --mtp-depth 1)` |
| `regress_m4.sh MODEL --quick` (Qwen3-Next) | `482be81` | `pass=57 fail=0 skip=1`; skipped `generate.mtp_greedy`, because the worktree has no `models/` folder with the MTP head |

The one `count_tokens` comparison on a model is that of the Qwen4 server; none was made on `redlite-server`. The
`message_start` usage, the overflow message, the `/v1/models` fields and the pings of the two real servers were not
looked at on a model.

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
