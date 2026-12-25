#pragma once
/*
 * Minimal OpenAI-compatible HTTP server core for the native Red Lite runtime.
 *
 * Portable C11 + POSIX sockets, no Metal: the transport, the JSON request parser,
 * the ChatML prompt builder and the SSE writer live here, the model lives behind
 * rl_server_backend. redlite-server binds the backend to rl_engine (macOS/Metal);
 * redlite-server-fake binds a deterministic echo backend so the protocol can be
 * tested anywhere without a model.
 *
 * Endpoints: POST /v1/chat/completions and POST /v1/messages (Anthropic; stream true/false) and /v1/messages/count_tokens,
 * GET /v1/models[/ID], GET /health.
 * With an API key (rl_server_config.api_key, --api-key-file) every request but GET /health needs
 * "Authorization: Bearer KEY" or "x-api-key: KEY".
 * dev59: OpenAI tool calling. `tools`, assistant `tool_calls` and `tool` messages are rendered exactly as the
 * model's own chat template does (RL_TOOLS_JSON: Qwen3-Next Instruct, RL_TOOLS_XML: Qwen3-Coder), and the calls the
 * model writes come back as `tool_calls` with finish_reason "tool_calls".
 * The engine is single-sequence: chat requests are read and parsed by reader threads and run
 * one at a time, in the order they were read, by one worker thread (dev29 FIFO queue; /health and
 * /v1/models are answered while a generation runs). Every response closes the connection.
 * A backend may keep its state between requests when the new prompt extends the previous
 * one exactly (dev29, see rl_prefix_reuse); otherwise it resets.
 */
#include <signal.h>
#include <stddef.h>
#include <stdint.h>

#include "redlite_native_tokenizer.h"   /* rl_text_span */

#ifdef __cplusplus
extern "C" {
#endif

#define RL_SERVER_MAX_MESSAGES 16384u   /* dev62: agent sessions add two messages per tool call (256 was hit) */
#define RL_SERVER_MAX_STOP 4u          /* OpenAI: up to 4 stop sequences */
#define RL_SERVER_MAX_STOP_BYTES 256u  /* per stop sequence */
#define RL_SERVER_MAX_TOOL_CALLS 16u   /* per assistant message */

/* dev59: tool-call format of the chat template. dev86: RL_TOOLS_QWEN4 is Qwen4-35B-A3B's template: a system turn with the
 * reasoning effort (and the tools), <think> sections, Qwen3-Coder's XML calls, tool results as role "tool". */
enum { RL_TOOLS_JSON = 0, RL_TOOLS_XML = 1, RL_TOOLS_QWEN4 = 2 };

struct rl_json;   /* parsed JSON value (opaque) */

typedef struct {
    char *id;
    char *name;
    struct rl_json *arguments;   /* a JSON string (OpenAI: the arguments as text) or an object */
} rl_tool_call;

typedef struct {
    char *role;     /* "system" | "user" | "assistant" | "tool" */
    char *content;  /* UTF-8 ("" for an assistant message that only calls tools) */
    rl_tool_call tool_calls[RL_SERVER_MAX_TOOL_CALLS];
    uint32_t tool_call_count;
    char *reasoning;      /* dev86: an assistant message's "reasoning_content" (NULL when absent) */
    char *tool_call_id;   /* dev86: a tool message's "tool_call_id" (NULL when absent) */
} rl_chat_message;

typedef struct {
    rl_chat_message *messages;   /* dev62: heap array, grown while parsing (the request is copied onto a worker stack) */
    uint32_t message_count;
    uint32_t message_cap;
    uint32_t max_tokens;   /* 0 -> server default */
    float temperature;     /* < 0 -> server default */
    float top_p;           /* < 0 -> server default */
    int32_t top_k;         /* < 0 -> server default (extension, not in the OpenAI schema) */
    float min_p;           /* < 0 -> server default (extension, as in llama-server) */
    float presence_penalty;   /* dev63: OpenAI, -2..2; NAN -> server default */
    float frequency_penalty;  /* dev63: OpenAI, -2..2; NAN -> server default */
    uint64_t seed;
    int has_seed;
    int stream;
    char *stop[RL_SERVER_MAX_STOP];   /* stop sequences (non-empty UTF-8), not included in the output */
    uint32_t stop_count;
    struct rl_json *tools;   /* dev59: the "tools" array, NULL when absent or tool_choice is "none" */
    int tool_choice_none;
    char reasoning_effort[16];   /* dev86: "reasoning_effort" as sent ("" absent, "?" longer than 15 bytes) */
    int enable_thinking;         /* dev86: chat_template_kwargs.enable_thinking: -1 absent, 0, 1 */
    int anthropic;               /* dev87: the request came in as POST /v1/messages: the answer is Anthropic-shaped */
    int include_usage;           /* dev88: stream_options.include_usage */
} rl_chat_request;

typedef struct {
    uint32_t prompt_tokens;
    uint32_t completion_tokens;
    int finish_length;     /* 1: stopped by max_tokens, 0: end-of-generation token or stop sequence */
    uint32_t cached_tokens; /* prompt tokens reused from the previous request's state (usage.prompt_tokens_details) */
} rl_server_result;

/* Receives generated UTF-8 bytes (any split). Returns 0 when generation must stop
 * (client disconnected, shutdown requested or a stop sequence matched).
 * dev87: with rl_server_config.ping_ms, a backend may call it with no bytes while it reads a long prompt: a streaming client
 * that heard nothing for ping_ms gets the response headers and a ping. The same for a streaming request waiting in the queue. */
typedef int (*rl_server_emit_fn)(void *sink, const char *bytes, size_t len);

#define RL_SERVER_CONTEXT_EXCEEDED 1400   /* a status_out value, answered as HTTP 400 */

typedef struct {
    void *ctx;
    const char *model_id;
    /* Returns 1 on success (also when stopped by emit returning 0), 0 on failure with error set.
     * status_out may be set to 400 for request-level errors; default 500. A prompt that does not fit the context sets
     * RL_SERVER_CONTEXT_EXCEEDED instead: the same 400, with the OpenAI error code "context_length_exceeded" (clients
     * compact their history on it). */
    int (*generate)(void *ctx, const rl_chat_request *request, rl_server_emit_fn emit, void *sink,
                    rl_server_result *result, int *status_out, char *error, size_t error_cap);
    int tool_format;   /* dev59: RL_TOOLS_JSON or RL_TOOLS_XML (rl_server_tool_format of the GGUF chat template) */
    uint32_t context;        /* dev88: the context length /v1/models and /health report */
    const char *version;     /* dev88: the program's version for /health (the core is compiled without REDLITE_VERSION) */
    /* dev88: the prompt tokens of a request, for POST /v1/messages/count_tokens. NULL: the route answers 404. Called on a
     * reader thread, beside generate on a worker and beside the counts of the other readers: only the renderer and the
     * tokenizer, no model state.
     * Returns 1 with *tokens set; 0 with error set (status_out 400 for a request error, default 500). */
    int (*count_tokens)(void *ctx, const rl_chat_request *request, uint32_t *tokens, int *status_out, char *error, size_t error_cap);
    /* dev88: rl_server_config.idle_unload_s. Both are called on the worker thread, never beside generate. NULL: the
     * backend cannot unload. load returns 1, or 0 with error set and nothing left open (it is called again for the next
     * request). After unload, count_tokens must still work. */
    int (*load)(void *ctx, char *error, size_t error_cap);
    void (*unload)(void *ctx);
} rl_server_backend;

typedef struct {
    const char *host;           /* default 127.0.0.1 */
    uint16_t port;              /* default 8080; 0 -> ephemeral, printed on stdout */
    uint32_t default_max_tokens;
    float default_temperature;
    float default_top_p;
    uint32_t default_top_k;
    float default_min_p;
    float default_presence_penalty;    /* dev63 (default 0) */
    float default_frequency_penalty;
    /* dev87: a request to a RL_TOOLS_QWEN4 backend whose reasoning effort is off takes these instead of the defaults above
     * for the fields it did not set (the presence penalty only when it set no temperature). Negative (NAN for the penalty)
     * = none, the default above applies. */
    float nothinking_temperature;
    float nothinking_top_p;
    int32_t nothinking_top_k;
    float nothinking_presence_penalty;
    /* dev88: a request is read on a thread of its own, at most this many at once (default RL_SERVER_READERS; 0 means
     * that too) */
    uint32_t readers;
    uint32_t reader_wait_ms;    /* with every reader busy a new connection waits in the listen backlog this long before it
                                 * is turned away with a 503 (default 1000) */
    /* dev88: the time a reader gives a client */
    uint32_t header_ms;         /* the header block, from the accept (default 10000) */
    uint32_t body_grace_ms;     /* a body must keep arriving at 16 KiB/s and may fall behind by this much (default 10000) */
    uint32_t drain_nokey_ms;    /* the body of a refused request without a valid key, in all (default 1000) */
    uint32_t drain_ms;          /* the body of any other refused request: the longest silence, and a sixth of the longest
                                 * total (default 5000) */
    int write_timeout_s;        /* dev88: per-send timeout, a client that stops reading is dropped (default 30) */
    uint32_t queue_max;         /* chat requests waiting behind the running ones before 503 (default 16) */
    uint32_t ping_ms;           /* dev87: see rl_server_emit_fn (default 0: never). pi gives up after 300 s without a byte */
    uint32_t workers;           /* dev56: generations run at the same time (default 1; the backend must be re-entrant) */
    const char *api_key;        /* NULL: no authentication. Otherwise every request but GET /health must carry
                                 * "Authorization: Bearer KEY" (compared in constant time) or gets 401 unread */
    uint32_t idle_unload_s;     /* dev88: unload the model after this many seconds without a request (default 0: never) */
    int listen_fd;              /* dev88: a socket of rl_server_bind, closed by rl_server_run; -1 (default): rl_server_run binds itself */
} rl_server_config;

#define RL_SERVER_READERS 8u
#define RL_SERVER_MAX_API_KEY 512u

void rl_server_config_default(rl_server_config *cfg);

/* --api-key-file: the key is the first line of path, blanks and CR trimmed; it must be 1..RL_SERVER_MAX_API_KEY visible
 * ASCII bytes. Returns 1 with key NUL-terminated (key_cap > RL_SERVER_MAX_API_KEY); 0 with a message in error that never
 * holds the key when the file cannot be read or the line is empty, too long or holds another byte. */
int rl_server_read_api_key(const char *path, char *key, size_t key_cap, char *error, size_t error_cap);

/* dev88: takes cfg->host:cfg->port without answering on it yet (bind, no listen), for a server that loads its model
 * between this and rl_server_run. Returns the socket for cfg->listen_fd, or -1 with error set. */
int rl_server_bind(const rl_server_config *cfg, char *error, size_t error_cap);

/* Serve until *stop becomes non-zero (e.g. set by a SIGINT handler). Returns 1 on clean shutdown. */
int rl_server_run(const rl_server_config *cfg, const rl_server_backend *backend,
                  volatile sig_atomic_t *stop, char *error, size_t error_cap);

/* ---- helpers exposed for backends and the model-free selftest ---- */

/* Parse an OpenAI chat-completions JSON body. Returns 1 on success; on failure error holds a
 * client-facing message. rl_chat_request_free releases the strings. */
int rl_chat_request_parse(const char *body, size_t len, rl_chat_request *out, char *error, size_t error_cap);
void rl_chat_request_free(rl_chat_request *req);
/* dev87: the same for an Anthropic Messages body (system, content blocks, tool_use / tool_result, input_schema tools), mapped
 * onto the same rl_chat_request so the renderers and backends see no difference. */
int rl_messages_request_parse(const char *body, size_t len, rl_chat_request *out, char *error, size_t error_cap);

/* The prompt, rendered as the model's chat template does (generation prompt included). Without tools and tool
 * messages both formats are plain ChatML: every message as <|im_start|>role\ncontent<|im_end|>\n, then
 * <|im_start|>assistant\n. Returns a malloc'd string or NULL on allocation failure. */
char *rl_server_prompt(const rl_chat_request *req, int tool_format);
/* dev87: the same text, plus the spans that cover it in order. For RL_TOOLS_QWEN4 the protocol text is control and every
 * piece that comes from the request (message and reasoning text, tool results, the tools' JSON, a call's name and
 * arguments, the effort sentence) is data, which rl_tokenizer_encode_spans encodes without special-token parsing, as
 * Qwen4's template does not turn such text into control tokens. Other formats give one control span. spans may be
 * NULL (then this is rl_server_prompt); free both the text and *spans. */
char *rl_server_prompt_spans(const rl_chat_request *req, int tool_format, rl_text_span **spans, uint32_t *span_count);
char *rl_server_chatml(const rl_chat_request *req);   /* rl_server_prompt(req, RL_TOOLS_JSON) */

/* dev59: RL_TOOLS_XML when the GGUF chat template uses Qwen3-Coder's <function=...> calls, else RL_TOOLS_JSON.
 * dev86: RL_TOOLS_QWEN4 for Qwen4's template ("Reasoning effort is set to"). */
int rl_server_tool_format(const char *chat_template);

/* dev86: the reasoning effort Qwen4's template renders for this request ("off", "low", "high" or "xhigh"), as llama.cpp
 * at the Qwen4 pin derives it from reasoning_effort ("none" and "off" are off) and chat_template_kwargs.enable_thinking
 * (false is off; absent both: high). dev88, for other vendors' scales (llama.cpp's template code refuses them):
 * "minimal" is low, "max" is xhigh, "medium" is as if none was sent. NULL with a client-facing message in error when the request is refused (400). */
const char *rl_server_qwen4_effort(const rl_chat_request *req, char *error, size_t error_cap);

/* Length of the longest prefix of buf[0..len) that does not end inside an incomplete UTF-8
 * sequence (bytes after it must wait for the next token). */
size_t rl_utf8_complete_prefix(const char *buf, size_t len);

/* dev29 state reuse: history_len when history[0..history_len) is a proper prefix of
 * ids[0..count) (the new prompt extends exactly what the backend state holds), else 0.
 * Recurrent state cannot be rolled back, so any other case needs a reset and a full prefill. */
uint32_t rl_prefix_reuse(const uint32_t *history, uint32_t history_len, const uint32_t *ids, uint32_t count);

/* Stop-sequence scan of not-yet-sent text. Returns 1 when a stop sequence occurs in buf:
 * *emit_len is the offset of the earliest occurrence (the text before it is sent, the rest
 * dropped). Returns 0 otherwise: *emit_len = len minus the longest suffix of buf that is a
 * proper prefix of some stop sequence (that suffix is held back until more text arrives). */
int rl_stop_scan(const char *buf, size_t len, char *const *stops, uint32_t stop_count, size_t *emit_len);

/* Model-free checks of the parser, prompt builder, UTF-8 hold-back, stop scan, prefix reuse and JSON escaping. */
int rl_server_selftest(char *error, size_t error_cap);

#ifdef __cplusplus
}
#endif
