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

## Validation

- Model-free: the server core's selftest (spans cover the prompt, a tool result with control strings lies in a data
  span), the fake-backend tests (preset, error code), `make test` (193 tests).
- With a model file, CPU only: the three reference chats match on ISTA IQ3_S (Apple M4 Max 48 GiB, 2026-12-22).
- Not done: no real-model run of the server (`scripts/dev/qwen4_server_check.py`, `qwen4_chat_check.py`) with these
  changes.

## Scope boundary

- Only chats without tools were compared with Qwen's own ids; the data/protocol split of tool definitions, calls and
  results follows ds4's renderer, which its authors checked against Qwen's encoder, and was not checked here.
- The Qwen3 servers keep parsing special tokens in the whole prompt.
- llama.cpp behind `redlite serve --qwen4` (without `--native`) is not changed by this.
