# dev87: what the native Qwen4 server took from DwarfStar

dev87 starts from a read of [antirez/ds4](https://github.com/antirez/ds4) (DwarfStar) at `dd23541` (2026-12-19), which
now runs Qwen4-35B-A3B too. No code was copied; the ideas below were reimplemented in Red Lite's server core.
This page covers the first three, all in `redlite-qwen4-server`.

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
after a tool's JSON, data starting with a newline. `scripts/dev/qwen4_chat_check.py` compares with llama.cpp's
`/tokenize`, so it is expected to report the conversations with tools until it is taught the difference.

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
native servers. Other 400s keep a null code.

## 4. Anthropic Messages endpoint

`POST /v1/messages` (a query string such as `?beta=true` is ignored by the router) is parsed by
`rl_messages_request_parse` into the same `rl_chat_request` the OpenAI route fills, so the renderers, the queue, the
stop handling, the tool-call parser, the sampling defaults and the non-thinking preset are the ones of
`/v1/chat/completions`. Errors on this route come as `{"type":"error","error":{"type","message"}}` with the same HTTP
statuses (the context overflow is still a 400 `invalid_request_error` that says the prompt does not fit).

Mapped:

- `system`: a string or text blocks, joined by a newline (none added after a text that ends in one); a block that starts
  with `x-anthropic-billing-header` is dropped (Claude Code changes it per request, which would break prefix reuse).
- Message content: a string or blocks. `text` blocks are joined like the system text; `thinking` becomes the assistant
  message's reasoning (`signature` ignored, `redacted_thinking` ignored); `tool_use` becomes a tool call with its
  object input; each `tool_result` (string or text blocks) becomes a `tool` message placed before the text of the same
  user message. `image` and `document` blocks and unknown block types are a 400.
- `tools`: `{name, description, input_schema}` become OpenAI function tools; a tool without `input_schema` (a server-side
  tool) is skipped. `tool_choice` `{"type":"none"}` drops the tools, any other value is ignored.
- `max_tokens`, `stream`, `stop_sequences`, `temperature`, `top_p`, `top_k`. `thinking` `{"type":"disabled"}` sets
  `enable_thinking` false (effort off); `enabled` and `adaptive` keep the default. `output_config.effort` `low`, `high`
  or `xhigh` sets the reasoning effort; `medium` and other values keep the default.
- Answer: content blocks in the order `thinking` (empty `signature`), `text`, `tool_use` (input is an object);
  `stop_reason` is `tool_use`, `stop_sequence` (with `stop_sequence` set to the matched string), `max_tokens` or
  `end_turn`; `usage` has `input_tokens` and `output_tokens`.
- Stream: `message_start` (usage 0: the prompt is not counted yet), `content_block_start` / `content_block_delta`
  (`thinking_delta`, `text_delta`) / `content_block_stop` as the model writes, then the tool calls, then `message_delta`
  (stop reason, and the usage with both token counts) and `message_stop`. Tool calls are sent whole after generation
  ends (one start, one `input_json_delta` with the complete JSON, one stop each), as the OpenAI route decides them at
  the end too. A failure after the stream began is an `event: error`.
- Auth: with a key file, `x-api-key: KEY` is accepted on every route as well as `Authorization: Bearer KEY`.

Not mapped: images and documents, `POST /v1/messages/count_tokens` (404: the backend interface has no tokenizer),
`signature` (empty on the way out, ignored on the way in), `cache_control`, `metadata`, `betas`, `context_management`,
`tool_choice` other than none, `is_error` of a tool result, prefill (a last assistant message is refused, as on the
OpenAI route).

For Claude Code, the environment would be (not tried): `ANTHROPIC_BASE_URL=http://127.0.0.1:PORT`;
`ANTHROPIC_AUTH_TOKEN` the first line of the server's key file, or any string when it has none; `ANTHROPIC_MODEL` and
`ANTHROPIC_DEFAULT_OPUS_MODEL`, `ANTHROPIC_DEFAULT_SONNET_MODEL`, `ANTHROPIC_DEFAULT_HAIKU_MODEL` set to the model id
the server reports (`/v1/models`), since the server ignores the model field.

## Validation

- Model-free: the server core's selftest (spans cover the prompt, a tool result with control strings lies in a data
  span; an Anthropic body renders the prompt of its OpenAI equivalent), the fake-backend tests (preset, error code, the
  Anthropic endpoint: 11 tests), `make test` (204 tests).
- With a model file, CPU only: the three reference chats match on ISTA IQ3_S (Apple M4 Max 48 GiB, 2026-12-22).
- Not done: no real-model run of the server (`scripts/dev/qwen4_server_check.py`, `qwen4_chat_check.py`) with these
  changes. The Anthropic endpoint was tested against the fake backend only: not tried with Claude Code, an Anthropic SDK
  or a real model.

## Scope boundary

- Only chats without tools were compared with Qwen's own ids; the data/protocol split of tool definitions, calls and
  results follows ds4's renderer, which its authors checked against Qwen's encoder, and was not checked here.
- The Qwen3 servers keep parsing special tokens in the whole prompt.
- llama.cpp behind `redlite serve --qwen4` (without `--native`) is not changed by this.
- The Anthropic endpoint is in the native servers only, and was not exercised with Claude Code or a real model.
