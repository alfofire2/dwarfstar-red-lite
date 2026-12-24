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
it reads a prompt, because its backend emits nothing there. Not fixed.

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

## Scope boundary

Implemented: A1. Tested without a model, on the Apple M4 Max (CPU only): the protocol tests above, all
`tests/test_native_server*.py`, `make test`, and the build of the two real servers. Not run: a real model, a real
client, `scripts/dev/local_ci.sh` (the track runs it once before the branch is handed over). Nothing was measured.

## Entries for shared files

### CHANGELOG.md

- Both native servers ping a streaming client while the model writes a tool call; the Qwen3-Next server now pings too
  (every 10 s of silence).

### CLAUDE.md

(nothing yet)

### docs/WHAT_DID_NOT_WORK.md

- Keeping the stream alive during a tool call by calling `sse_ping` from the capture branch alone is wrong: text writes
  did not update `last_ms`, so a ping goes out at the start of every call that follows more than `ping_ms` of text
  (1 ping instead of none in `test_no_ping_when_text_went_out_less_than_ping_ms_ago`, scratch build, 2026-12-25).
  Every byte sent now updates it, in `sse_send`.

### docs/README.md

(nothing yet)
