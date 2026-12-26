#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE 1

/*
 * redlite-server-fake: the native HTTP server core (redlite_native_server.c) bound to a
 * deterministic echo backend instead of rl_engine. Test tool for the OpenAI protocol
 * (tests/test_native_server.py); no model, no Metal.
 *
 * Reply: "Echo: <last user message>" emitted in 3-byte "tokens" (so multi-byte UTF-8 is
 * split across tokens), one token per emit call, capped by max_tokens.
 * prompt_tokens = byte length of the ChatML prompt. Like the engine backend (dev29), the fake keeps
 * a "state": the prompt bytes plus every reply byte it emitted and would have fed back; when the
 * next prompt starts with exactly those bytes, they are reported as usage cached_tokens.
 * Special last-user contents:
 *   "__fail__"         backend error before any output (500)
 *   "__fail_late__"    backend error after two tokens (SSE error event when streaming)
 *   "__too_long__"     request-level error (400), like a prompt exceeding the context
 *   "__params__"       replies with the effective sampling parameters
 *   "__prompt__"       dev59: replies with the prompt as rendered for the model (--tool-format json|xml), in hex
 *                      (the tools prompt contains <tool_call>, which would otherwise be read as a call)
 *   "__emit__:TEXT"    dev59: replies with TEXT verbatim, as if the model had written it (tool-call outputs)
 * dev88: REDLITE_FAKE_COUNT_MS in the environment at start makes every token count take that long.
 */

#include "redlite_native_server.h"

#include <signal.h>
#include <stdio.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef REDLITE_VERSION
#define REDLITE_VERSION "dev"
#endif

static volatile sig_atomic_t g_stop = 0;
static void on_signal(int sig) { (void)sig; g_stop = 1; }

typedef struct {
    unsigned token_delay_ms;
    unsigned prefill_ms;   /* dev87: silence before the answer, with an empty emit every 20 ms */
    char *state;        /* bytes "ingested" by the previous request (NULL: reset) */
    size_t state_len;
    pthread_mutex_t mu; /* dev56: --workers N runs generations at the same time */
    int tool_format;    /* dev59: --tool-format json|xml (dev86: qwen4) */
    unsigned count_ms;  /* dev88: REDLITE_FAKE_COUNT_MS, how long a token count takes */
    int loaded;         /* dev88: --idle-unload; touched by the worker thread only */
    unsigned loads, unloads, load_ms, fail_loads;
    int hold_unload;    /* --hold-unload: an unload lasts until SIGINT or SIGTERM */
} fake_ctx;

static void state_append(fake_ctx *f, const char *p, size_t n) {
    char *grown = (char *)realloc(f->state, f->state_len + n + 1u);
    if (!grown) { free(f->state); f->state = NULL; f->state_len = 0; return; }
    memcpy(grown + f->state_len, p, n);
    f->state = grown;
    f->state_len += n;
}

static void sleep_ms(unsigned ms) {
    if (!ms) return;
    struct timespec ts = {(time_t)(ms / 1000u), (long)(ms % 1000u) * 1000000L};
    while (nanosleep(&ts, &ts) != 0 && !g_stop) {}
}

/* dev88: the fake's tokens are the prompt's bytes; no lock and no state, so it answers beside a generation */
static int fake_count_tokens(void *ctx, const rl_chat_request *req, uint32_t *tokens, int *status, char *error, size_t cap) {
    const fake_ctx *f = (const fake_ctx *)ctx;
    if (f->tool_format == RL_TOOLS_QWEN4 && !rl_server_qwen4_effort(req, error, cap)) { *status = 400; return 0; }
    char *prompt = rl_server_prompt(req, f->tool_format);
    if (!prompt) { snprintf(error, cap, "out of memory"); return 0; }
    *tokens = (uint32_t)strlen(prompt);
    free(prompt);
    sleep_ms(f->count_ms);
    return 1;
}

static int fake_load(void *ctx, char *error, size_t cap) {
    fake_ctx *f = (fake_ctx *)ctx;
    fprintf(stderr, "[fake] load %u\n", ++f->loads);
    sleep_ms(f->load_ms);
    if (f->fail_loads) { f->fail_loads--; snprintf(error, cap, "[fake] no memory"); return 0; }
    f->loaded = 1;
    return 1;
}

static void fake_unload(void *ctx) {
    fake_ctx *f = (fake_ctx *)ctx;
    fprintf(stderr, "[fake] unload %u\n", ++f->unloads);
    sleep_ms(f->load_ms);
    while (f->hold_unload && !g_stop) sleep_ms(10);
    pthread_mutex_lock(&f->mu);
    free(f->state);
    f->state = NULL;
    f->state_len = 0;
    pthread_mutex_unlock(&f->mu);
    f->loaded = 0;
}

static int fake_generate(void *ctx, const rl_chat_request *req, rl_server_emit_fn emit, void *sink,
                         rl_server_result *result, int *status, char *error, size_t cap) {
    fake_ctx *f = (fake_ctx *)ctx;
    if (!f->loaded) { snprintf(error, cap, "generate called with no model loaded"); return 0; }
    if (f->tool_format == RL_TOOLS_QWEN4 && !rl_server_qwen4_effort(req, error, cap)) { *status = 400; return 0; }
    const char *last = "";
    for (uint32_t i = 0; i < req->message_count; ++i)
        if (strcmp(req->messages[i].role, "user") == 0) last = req->messages[i].content;
    char *prompt = rl_server_prompt(req, f->tool_format);
    if (!prompt) { snprintf(error, cap, "out of memory"); return 0; }
    const size_t prompt_len = strlen(prompt);
    result->prompt_tokens = (uint32_t)prompt_len;
    pthread_mutex_lock(&f->mu);
    const int reuse = f->state && f->state_len < prompt_len && memcmp(f->state, prompt, f->state_len) == 0;
    result->cached_tokens = reuse ? (uint32_t)f->state_len : 0u;
    free(f->state);
    f->state = NULL;
    f->state_len = 0;
    state_append(f, prompt, prompt_len);
    free(prompt);

    if (strcmp(last, "__fail__") == 0 || strcmp(last, "__too_long__") == 0) { free(f->state); f->state = NULL; f->state_len = 0; }
    pthread_mutex_unlock(&f->mu);
    if (strcmp(last, "__fail__") == 0) { snprintf(error, cap, "fake backend failure"); return 0; }
    if (strcmp(last, "__too_long__") == 0) {
        *status = RL_SERVER_CONTEXT_EXCEEDED;
        snprintf(error, cap, "prompt is too long: %u tokens > %u maximum; start the server with a larger --context", result->prompt_tokens, result->prompt_tokens - 1u);
        return 0;
    }
    char buf[4096];
    char *rendered = NULL;
    const char *reply = buf;
    if (strcmp(last, "__params__") == 0) {
        snprintf(buf, sizeof(buf), "temperature=%.2f top_p=%.2f top_k=%d min_p=%.2f max_tokens=%u seed=%s%llu presence=%.2f frequency=%.2f",
            (double)req->temperature, (double)req->top_p, (int)req->top_k, (double)req->min_p, req->max_tokens,
            req->has_seed ? "" : "none/", (unsigned long long)req->seed, (double)req->presence_penalty, (double)req->frequency_penalty);
    } else if (strcmp(last, "__prompt__") == 0) {
        char *p = rl_server_prompt(req, f->tool_format);
        rendered = p ? (char *)malloc(2u * strlen(p) + 1u) : NULL;
        if (!rendered) { free(p); snprintf(error, cap, "out of memory"); return 0; }
        for (size_t i = 0; p[i]; ++i) snprintf(rendered + 2u * i, 3u, "%02x", (unsigned char)p[i]);
        if (!p[0]) rendered[0] = '\0';
        free(p);
        reply = rendered;
    } else if (strncmp(last, "__emit__:", 9) == 0) {
        reply = last + 9;
    } else {
        snprintf(buf, sizeof(buf), "Echo: %s", last);
    }
    for (unsigned t = 0; t < f->prefill_ms; t += 20u) { sleep_ms(20u); if (!emit(sink, "", 0)) break; }
    const int fail_late = strcmp(last, "__fail_late__") == 0;
    const size_t n = strlen(reply);
    result->completion_tokens = 0;
    result->finish_length = 0;
    for (size_t off = 0; off < n; off += 3u) {
        if (result->completion_tokens == req->max_tokens) { result->finish_length = 1; break; }
        if (fail_late && result->completion_tokens == 2u) {
            pthread_mutex_lock(&f->mu);
            free(f->state); f->state = NULL; f->state_len = 0;   /* a failed request leaves no reusable state */
            pthread_mutex_unlock(&f->mu);
            snprintf(error, cap, "fake backend failure mid-stream");
            free(rendered);
            return 0;
        }
        const size_t len = n - off < 3u ? n - off : 3u;
        result->completion_tokens++;
        if (!emit(sink, reply + off, len)) { free(rendered); return 1; } /* client gone, shutdown or stop sequence: stop cleanly */
        if (result->completion_tokens < req->max_tokens) {   /* the engine feeds it back */
            pthread_mutex_lock(&f->mu); state_append(f, reply + off, len); pthread_mutex_unlock(&f->mu);
        }
        sleep_ms(f->token_delay_ms);
    }
    free(rendered);
    return 1;
}

int main(int argc, char **argv) {
    rl_server_config cfg;
    rl_server_config_default(&cfg);
    fake_ctx ctx = {.loaded = 1};
    int no_count = 0, no_unload = 0;
    unsigned start_ms = 0;
    const char *count_ms = getenv("REDLITE_FAKE_COUNT_MS");
    if (count_ms) ctx.count_ms = (unsigned)strtoul(count_ms, NULL, 10);
    const char *deadlines = getenv("REDLITE_FAKE_DEADLINES_MS");   /* header,body grace,drain without a key,drain */
    if (deadlines && sscanf(deadlines, "%u,%u,%u,%u", &cfg.header_ms, &cfg.body_grace_ms, &cfg.drain_nokey_ms, &cfg.drain_ms) != 4) {
        fprintf(stderr, "REDLITE_FAKE_DEADLINES_MS takes four numbers\n");
        return 2;
    }
    pthread_mutex_init(&ctx.mu, NULL);
    static char api_key[RL_SERVER_MAX_API_KEY + 1u];
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--selftest") == 0) {
            char error[512] = {0};
            if (!rl_server_selftest(error, sizeof(error))) { fprintf(stderr, "server selftest: FAIL (%s)\n", error); return 1; }
            printf("server selftest     : OK (JSON parser, ChatML, UTF-8 hold-back, stop scan, prefix reuse, prompt lookup, escaping)\n");
            return 0;
        }
        if (strcmp(argv[i], "--help") == 0) {
            printf("Usage: redlite-server-fake [--host H] [--port P] [--token-delay-ms N] [--prefill-ms N] [--ping-ms N] [--write-timeout S] [--queue N] [--workers N] [--readers N] [--reader-wait-ms N] [--idle-unload S] [--load-ms N] [--fail-loads N] [--start-ms N] [--tool-format json|xml|qwen4] [--no-count-tokens] [--no-unload] [--hold-unload] [--qwen4-preset] [--api-key-file FILE] [--selftest]\n");
            return 0;
        }
        if (strcmp(argv[i], "--no-unload") == 0) { no_unload = 1; continue; }   /* dev88: a backend that cannot unload */
        if (strcmp(argv[i], "--hold-unload") == 0) { ctx.hold_unload = 1; continue; }
        if (strcmp(argv[i], "--no-count-tokens") == 0) { no_count = 1; continue; }   /* dev88: a backend without a tokenizer */
        if (strcmp(argv[i], "--qwen4-preset") == 0) {   /* the Qwen4 server's non-thinking sampling, to test the core's hook */
            cfg.nothinking_temperature = 0.7f; cfg.nothinking_top_p = 0.8f; cfg.nothinking_top_k = 20; cfg.nothinking_presence_penalty = 1.5f;
            continue;
        }
        if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", argv[i]); return 2; }
        if (strcmp(argv[i], "--host") == 0) cfg.host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0) cfg.port = (uint16_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--token-delay-ms") == 0) ctx.token_delay_ms = (unsigned)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--prefill-ms") == 0) ctx.prefill_ms = (unsigned)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--ping-ms") == 0) cfg.ping_ms = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--write-timeout") == 0) cfg.write_timeout_s = (int)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--queue") == 0) cfg.queue_max = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--reader-wait-ms") == 0) cfg.reader_wait_ms = (uint32_t)strtoul(argv[++i], NULL, 10);   /* dev88 */
        else if (strcmp(argv[i], "--readers") == 0) cfg.readers = (uint32_t)strtoul(argv[++i], NULL, 10);   /* dev88 */
        else if (strcmp(argv[i], "--idle-unload") == 0) cfg.idle_unload_s = (uint32_t)strtoul(argv[++i], NULL, 10);   /* dev88 */
        else if (strcmp(argv[i], "--load-ms") == 0) ctx.load_ms = (unsigned)strtoul(argv[++i], NULL, 10);   /* dev88: how long a load takes, and an unload */
        else if (strcmp(argv[i], "--fail-loads") == 0) ctx.fail_loads = (unsigned)strtoul(argv[++i], NULL, 10);   /* dev88: the first N loads fail */
        else if (strcmp(argv[i], "--start-ms") == 0) start_ms = (unsigned)strtoul(argv[++i], NULL, 10);   /* dev88: between bind and serving, a real server's first load */
        else if (strcmp(argv[i], "--workers") == 0) cfg.workers = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--api-key-file") == 0) {
            char error[512] = {0};
            if (!rl_server_read_api_key(argv[++i], api_key, sizeof(api_key), error, sizeof(error))) { fprintf(stderr, "%s\n", error); return 2; }
            cfg.api_key = api_key;
        }
        else if (strcmp(argv[i], "--tool-format") == 0) { ++i; ctx.tool_format = strcmp(argv[i], "xml") == 0 ? RL_TOOLS_XML : strcmp(argv[i], "qwen4") == 0 ? RL_TOOLS_QWEN4 : RL_TOOLS_JSON; }
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    rl_server_backend backend = {.ctx = &ctx, .model_id = "redlite-fake-echo", .generate = fake_generate, .count_tokens = fake_count_tokens, .load = fake_load, .unload = fake_unload, .tool_format = ctx.tool_format, .context = 32768u, .version = REDLITE_VERSION};
    if (no_count) backend.count_tokens = NULL;
    if (no_unload) backend.unload = NULL;
    char error[512] = {0};
    cfg.listen_fd = rl_server_bind(&cfg, error, sizeof(error));
    if (cfg.listen_fd < 0) { fprintf(stderr, "server failed: %s\n", error); return 1; }
    if (start_ms) { fprintf(stderr, "[fake] port taken\n"); sleep_ms(start_ms); }
    const int ok = rl_server_run(&cfg, &backend, &g_stop, error, sizeof(error));
    free(ctx.state);
    if (!ok) { fprintf(stderr, "server failed: %s\n", error); return 1; }
    fprintf(stderr, "[redlite-server] shut down cleanly\n");
    return 0;
}
