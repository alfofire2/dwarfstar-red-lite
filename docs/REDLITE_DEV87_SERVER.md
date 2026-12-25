# dev87: what the native Qwen4 server took from DwarfStar

dev87 starts from a read of [antirez/ds4](https://github.com/antirez/ds4) (DwarfStar) at `dd23541` (2026-12-19), which
now runs Qwen4-35B-A3B too. No code was copied; the ideas below were reimplemented in Red Lite's server core.
This page covers the first three, all in `redlite-qwen4-server`.

Changed in dev88: [REDLITE_DEV88_CLIENTS.md](REDLITE_DEV88_CLIENTS.md).

## 1. Text from the request is never parsed for control tokens

`redlite-qwen4-server` rendered the request to one string and tokenized it with special-token parsing on, as
llama.cpp does. A tool result, a user message or a tool argument that held `<|im_end|>`, `<think>` or `<tool_call>`
therefore became control tokens: reading a file of this very repository through a tool could end the turn early.

Qwen4's own encoder tokenizes each protocol field on its own. The renderer (`render_qwen4`) now marks which spans of
the prompt are data, `rl_server_prompt_spans` returns them, and `rl_tokenizer_encode_spans` encodes every run of data
as plain text and the protocol around it with special tokens:

- data: message and reasoning text, tool results, each tool's JSON line, a call's `<function=...>` body with its
  arguments, the effort sentence, the fixed call-format example;
- protocol: role headers, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<|im_end|>`, the tools preamble.

`redlite-qwen4 tokenize --chat-json` prints the same ids. The Qwen3 server is unchanged (one control span).

Ids can now differ from llama.cpp's joint encoding where whitespace or punctuation would merge across a data/protocol
boundary: a tool result ending in a newline or in `.` before the template's `\n<|im_end|>`, `}}` before the newline
after a tool's JSON, data starting with a newline. `scripts/dev/qwen4_chat_check.py` therefore no longer asks for
llama.cpp's ids: our ids must detokenize (llama-server's `/detokenize`) to the text of its `/apply-template` byte for
byte, with the same control tokens in the same order as its `/tokenize`; it counts the conversations whose ids differ.
On ISTA IQ3_S (2026-12-22, CPU only) the 10 conversations pass, 1851 ids; 8 have llama.cpp's ids, the two with tool
results differ by one and two ids (318 against 317, 593 against 591).

Check: `scripts/dev/qwen4_segment_ids_check.py MODEL` compares three chats with the ids of Qwen's own encoder (the
literal fixtures of ds4's `tests/test_qwen4_35b_tokenizer.py`, Qwen/Qwen4-35B-A3B revision 849378c8), one of them with
`<|im_start|>system` typed into the user's text. It reads only the GGUF's tokenizer.

## 2. The non-thinking sampling preset

The server applied the model card's thinking values (temperature 1.0, top-p 0.95, top-k 20) to every request. A
request whose reasoning effort is off now gets the card's non-thinking values for the fields it did not set:
temperature 0.7, top-p 0.8, top-k 20, and presence penalty 1.5 only when it set no temperature either, so a request
with `temperature: 0` stays plain greedy. `--temperature`, `--top-p`, `--top-k` and `--presence-penalty` replace the
matching value of both presets.

## 3. `context_length_exceeded`

A prompt that does not fit the context still answers HTTP 400, now with `"code": "context_length_exceeded"` on both
native servers. Since dev88 the message starts with `prompt is too long: N tokens > M maximum`, and `max_tokens` no
longer counts: the answer stops at the context's end. Other 400s keep a null code.

## 4. Anthropic Messages endpoint

`POST /v1/messages` (a query string such as `?beta=true` is ignored by the router) is parsed by
`rl_messages_request_parse` into the same `rl_chat_request` the OpenAI route fills, so the renderers, the queue, the
stop handling, the tool-call parser, the sampling defaults and the non-thinking preset are the ones of
`/v1/chat/completions`. Errors on this route come as `{"type":"error","error":{"type","message"}}` with the same HTTP
statuses (the context overflow is a 400 `invalid_request_error` whose message starts with
`prompt is too long: N tokens > M maximum`; a body over 32 MiB is a 413 `request_too_large`).

Mapped:

- `system`: a string or text blocks, joined by a newline (none added after a text that ends in one); a block that starts
  with `x-anthropic-billing-header` is dropped (Claude Code changes it per request, which would break prefix reuse).
- Message roles: `user`, `assistant`, and `system` (Claude Code 2.1 sends system messages among the turns; text only).
- Message content: a string or blocks. `text` blocks are joined like the system text; `thinking` becomes the assistant
  message's reasoning (`signature` ignored, `redacted_thinking` ignored); `tool_use` becomes a tool call with its
  object input; each `tool_result` (string or blocks) becomes a `tool` message placed before the text of the same
  user message. `image` and `document` blocks and unknown block types become a line of text that says they were left
  out.
- `tools`: `{name, description, input_schema}` become OpenAI function tools; a tool without `input_schema` (a server-side
  tool) is skipped. `tool_choice` `{"type":"none"}` drops the tools, any other value is ignored.
- `max_tokens`, `stream`, `stop_sequences`, `temperature`, `top_p`, `top_k`. `thinking` `{"type":"disabled"}` sets
  `enable_thinking` false (effort off); `enabled` and `adaptive` keep the default. `output_config.effort` `low`, `high`
  or `xhigh` sets the reasoning effort, `minimal` is `low` and `max` is `xhigh`; `medium` and other values keep the
  default.
- Answer: content blocks in the order `thinking` (empty `signature`), `text`, `tool_use` (input is an object);
  `stop_reason` is `tool_use`, `stop_sequence` (with `stop_sequence` set to the matched string), `max_tokens` or
  `end_turn`; `usage` has `input_tokens`, `cache_creation_input_tokens` (always 0), `cache_read_input_tokens` (the
  reused part of the prompt) and `output_tokens`.
- Stream: `message_start` (it carries the prompt's count when it is known, 0 otherwise), `content_block_start` /
  `content_block_delta` (`thinking_delta`, `text_delta`) / `content_block_stop` as the model writes, then the tool
  calls, then `message_delta` (stop reason, and the usage with the final counts) and `message_stop`. Tool calls are sent
  whole after generation ends (one start, one `input_json_delta` with the complete JSON, one stop each), as the OpenAI
  route decides them at the end too. A failure after the stream began is an `event: error`.
- `POST /v1/messages/count_tokens` answers `{"input_tokens":N}` for the same body, with no context check.
- `GET /v1/models` and `GET /v1/models/{id}`: the entries carry Anthropic's fields (`type`, `display_name`,
  `created_at`) with `context_length`; with an `anthropic-version` header their errors have Anthropic's shape.
- Auth: with a key file, `x-api-key: KEY` is accepted on every route as well as `Authorization: Bearer KEY`.

Not mapped: `signature` (empty on the way out, ignored on the way in), `cache_control`, `metadata`, `betas`,
`context_management`, `tool_choice` other than none, `is_error` of a tool result, prefill (a last assistant message is
refused, as on the OpenAI route).

For Claude Code, start `redlite serve --qwen4 ista-iq3s --native --port PORT [--api-key-file FILE]` and set:
`ANTHROPIC_BASE_URL=http://127.0.0.1:PORT`; `ANTHROPIC_AUTH_TOKEN` to the first line of the server's key file, or any
string when it has none (and leave `ANTHROPIC_API_KEY` unset); `ANTHROPIC_MODEL`, `ANTHROPIC_DEFAULT_OPUS_MODEL`,
`ANTHROPIC_DEFAULT_SONNET_MODEL`, `ANTHROPIC_DEFAULT_HAIKU_MODEL` and `CLAUDE_CODE_SUBAGENT_MODEL` to the model id the
server reports (`qwen4-35b-a3b`; the server ignores the model field); `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`.

Since dev88, set these too, so that Claude Code knows the real context window and sends no request on the side:

```bash
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072
export CLAUDE_CODE_MAX_OUTPUT_TOKENS=16000
export ENABLE_TOOL_SEARCH=false
export CLAUDE_CODE_DISABLE_TERMINAL_TITLE=1
export CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION=false
export CLAUDE_CODE_ENABLE_AWAY_SUMMARY=0
```

- `CLAUDE_CODE_MAX_CONTEXT_TOKENS`: the server's `context_length` (`/v1/models`; 131072 by default from 40 GiB of RAM).
  Claude Code assumes 1M for a model id it does not know and would compact too late.
- `CLAUDE_CODE_MAX_OUTPUT_TOKENS`: the default for an unknown model is 32000, a quarter of the context.
- `ENABLE_TOOL_SEARCH`: the server has no deferred tools, every definition is in the prompt anyway.
- `CLAUDE_CODE_DISABLE_TERMINAL_TITLE`: no background request for a session title, which would replace the one state the
  server holds.
- `CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION` and `CLAUDE_CODE_ENABLE_AWAY_SUMMARY`: the same, for prompt suggestions and
  session recaps.

The names and values were checked against Claude Code's documentation on 2026-12-24:
[model-config](https://code.claude.com/docs/en/model-config),
[llm-gateway-protocol](https://code.claude.com/docs/en/llm-gateway-protocol),
[env-vars](https://code.claude.com/docs/en/env-vars), [mcp](https://code.claude.com/docs/en/mcp).

Tried once, on the Apple M4 Max 48 GiB (2026-12-22, Claude Code 2.1.330 with an empty configuration directory, ISTA
IQ3_S, `--mtp`, context 65536, a key file): `claude -p` with the Read, Edit, Glob and Grep tools allowed was asked to
fix a failing test in a two-file Python project. It read the file, edited it and answered in 6 turns and 55 s; the test
passed afterwards. Claude Code's own system prompt and tool definitions are about 13,000 tokens: the first request
read them once and every later turn reused them (12,957 to 13,471 cached tokens, 15 to 90 new ones). One task is a
proof that the route works, not a measure of how well the model does as Claude Code's main model.

## Validation

- Model-free: the server core's selftest (spans cover the prompt, a tool result with control strings lies in a data
  span; an Anthropic body renders the prompt of its OpenAI equivalent), the fake-backend tests (preset, error code, the
  Anthropic endpoint: 11 tests), `make test` (204 tests).
- With a model file, CPU only: the three reference chats match on ISTA IQ3_S (Apple M4 Max 48 GiB, 2026-12-22).
- Real model, Apple M4 Max 48 GiB, 2026-12-22, ISTA IQ3_S: `scripts/dev/qwen4_server_check.py MODEL --ple TABLE --mtp`
  answers YES with the new tokenization (stream, tool round trip, SIGINT, reuse and rewind equal to cold); the
  Anthropic route answered a plain request and a streamed tool call through curl, and one Claude Code task (above).
- `scripts/dev/qwen4_chat_check.py` (same text and control tokens as llama.cpp's template, section 1): OK on ISTA IQ3_S.
- Not done: no Anthropic SDK client; Claude Code only on the one task above, without Bash or sub-agents.

## Scope boundary

- Only chats without tools were compared with Qwen's own ids; the data/protocol split of tool definitions, calls and
  results follows ds4's renderer, which its authors checked against Qwen's encoder, and was not checked here.
- The Qwen3 servers keep parsing special tokens in the whole prompt.
- llama.cpp behind `redlite serve --qwen4` (without `--native`) is not changed by this.
- The Anthropic endpoint described here is the native servers' own. The pinned llama-server behind
  `redlite serve --qwen4` registers `/v1/messages` and `/v1/messages/count_tokens` too; this project has not tested
  them. Images are not read; one connection is served at a time, so Claude Code's parallel sub-agents queue.
