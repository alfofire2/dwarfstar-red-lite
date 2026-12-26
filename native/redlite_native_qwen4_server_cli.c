#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE 1

/*
 * dev86: redlite-qwen4-server, the OpenAI-compatible HTTP server (redlite_native_server.c) on the native Qwen4 runtime
 * (rl_qwen4, Metal backend). No third-party engine: the chat template (RL_TOOLS_QWEN4, the same ids as llama.cpp at the
 * Qwen4 pin), the tokenizer, the sampler and the model are Red Lite's.
 *
 *   redlite-qwen4-server MODEL [--ple TABLE] [--host H] [--port P] [--context N] [--cache-mib N] [--batch N]
 *                        [--mtp [--mtp-depth N] [--mtp-pmin P] [--mtp-pmin1 P]]
 *                        [--max-tokens N] [--temperature T] [--top-k K] [--top-p P] [--min-p M]
 *                        [--presence-penalty P] [--frequency-penalty F] [--queue N] [--no-reuse] [--threads N]
 *                        [--api-key-file FILE] [--state-dir DIR [--state-max-mib N]] [--idle-unload S]
 *
 * One request at a time (the core's FIFO queue). The prompt is the request rendered with Qwen4's template; thinking is on
 * unless the request sets reasoning_effort "off"/"none" or chat_template_kwargs.enable_thinking false, and comes back as
 * reasoning_content; tool calls come back as tool_calls. The state is kept between requests: a prompt that extends the
 * ids the state holds prefills only the new ones; one that extends only the previous prompt (the client re-rendered the
 * answer: Qwen4's template trims the reasoning and the content) returns to the copy of the state taken after that prompt
 * (rl_qwen4_metal_mark / rewind) and prefills from there; anything else resets. --mtp: the file's MTP block drafts the
 * token after the next and the trunk verifies both in one pass (exact for any sampler: the draft is kept only when it is
 * the token sampled from the first row's logits); it needs every expert resident (--cache-mib 18432 on ISTA IQ3_S).
 * --mtp-depth 2: while the block's probability of each draft is --mtp-pmin or more (0.9), a second draft from the
 * block's own output, and the three tokens in one pass (default 1: one draft per pass; depth 2 gained 2 to 3 % on
 * code and at 22K positions and lost 2 % on prose, PLAN section 10).
 * --state-dir: when a prompt extends neither the state nor the mark, the longest stored prefix of its ids is loaded from DIR
 * (rl_qwen4_metal_state_load) and only the rest is prefilled; the prompt's prefill stores checkpoints at chunk-aligned
 * positions: the largest one at or before the first user turn (system prompt and tools) and the largest before the end.
 * Ctrl-C stops the current generation, answers the client and closes the model.
 */

#include "redlite_native_gguf_dir.h"
#include "redlite_native_qwen4.h"
#include "redlite_native_sampler.h"
#include "redlite_native_server.h"
#include "redlite_native_statecache.h"
#include "redlite_native_tokenizer.h"
#include "redlite_native_scan.h"

#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifndef REDLITE_VERSION
#define REDLITE_VERSION "dev"
#endif

static volatile sig_atomic_t g_stop = 0;
static void on_signal(int sig) { (void)sig; g_stop = 1; }

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
}

/* the softmax probability of x[top] (the argmax), for the draft gates only (speed, never the output): logits more
 * than 16 below the top are left out */
static float top_prob(const float *x, uint32_t n, uint32_t top) {
    const float mx = x[top], lo = mx - 16.0f;
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; ++i) if (x[i] > lo) sum += expf(x[i] - mx);
    return 1.0f / sum;
}

typedef struct {
    rl_qwen4 *m;
    const rl_qwen4_info *info;
    rl_tokenizer *tk;
    uint32_t special[4];         /* dev87: <|im_start|>, <|im_end|>, <think>, </think> (the draft head's prefix rule) */
    int reuse, mtp, depth;       /* depth: drafts per pass, 1 or 2 */
    float pmin;                  /* depth 2: the second draft only while the block's probability of each draft is pmin or more */
    float pmin1;                 /* a first draft under this probability is not verified: one plain step (0 = never) */
    FILE *trace;                 /* RL_QWEN4_MTP_TRACE: per pass p1 p2 rows kept ms (rows 1: a gated single step) */
    uint32_t batch;
    size_t W;                    /* hc * hidden: one trunk residual */
    float *logits, *lg2, *h2;    /* [vocab], [3 * vocab], [3 * W] */
    float *hbuf, *hcat, *h_prev, *mlog, *mark_h, *h_mtp;   /* MTP: [batch * W] x 2, [W], [vocab], [W], [W] */
    rl_qwen4_trace *tr;          /* [batch] */
    uint32_t *history;           /* ids the state holds, in order */
    uint32_t history_len;
    uint32_t mark_len;           /* the mark is the state after history[0 .. mark_len) (the last prompt) */
    int partial;   /* dev88: the state is a cold prompt read in part (its client left): the retry cuts the same chunks */
    rl_statecache states;        /* dev87 --state-dir: checkpoints on disk when the in-memory state does not apply */
    uint64_t model_tag;
    rl_server_emit_fn emit;      /* the running request's: called with no bytes after each prefill chunk (rl_server_config.ping_ms) */
    void *sink;
    int32_t user_id;             /* the id of "user" (the first user turn is <|im_start|> user), -1 when the vocabulary has none */
    /* dev88: what q4_load opens, again after each --idle-unload (m and info are NULL in between) */
    const char *model, *ple;
    uint32_t context, threads, cache_mib;
    struct stat files[2];        /* model and ple as they were at start */
} q4srv;

/* dev87: the head rows of the next draft: history ++ u (the token being fed) ++ extra (the first draft, for the second) */
static void draft_rows(const q4srv *c, uint32_t u, int has_extra, uint32_t extra, uint32_t *drafts, uint32_t *full) {
    uint32_t w[32], L = c->history_len + 1u + (has_extra ? 1u : 0u);
    const uint32_t n = L < 32u ? L : 32u;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t k = L - n + i;
        w[i] = k < c->history_len ? c->history[k] : k == c->history_len ? u : extra;
    }
    const uint32_t rows = rl_qwen4_draft_rows(w, n, c->info->vocab, c->special);
    (*drafts)++; *full += rows == 0u;
    rl_qwen4_metal_mtp_rows(c->m, rows);
}

/* ids through the trunk in chunks of batch (the MTP block over them too, from h_prev); logits: the last token's. Returns 1
 * (done), 0 (error set) or 2 (dev88: stopped between two chunks, the state holds every id up to rl_qwen4_metal_position) */
static int prefill(q4srv *c, const uint32_t *ids, uint32_t n, char *error, size_t cap) {
    for (uint32_t i = 0; i < n;) {
        const uint32_t k = n - i < c->batch ? n - i : c->batch, pos = rl_qwen4_metal_position(c->m);
        if (i && !c->emit(c->sink, "", 0)) return 2;   /* dev88: the client left (or Ctrl-C): the state holds the chunks before this one */
        float *lg = i + k == n ? c->logits : NULL;
        if (!c->mtp) {
            if (!rl_qwen4_metal_prefill(c->m, ids + i, k, lg, NULL, error, cap)) return 0;
            i += k;
            continue;
        }
        for (uint32_t j = 0; j < k; ++j) { memset(&c->tr[j], 0, sizeof(c->tr[j])); c->tr[j].residual = c->hbuf + (size_t)j * c->W; }
        if (!rl_qwen4_metal_prefill(c->m, ids + i, k, lg, c->tr, error, cap)) return 0;
        /* the block over the chunk in one pass: token j with the trunk's residual at the position before it */
        memcpy(c->hcat, c->h_prev, c->W * sizeof(float));
        if (k > 1u) memcpy(c->hcat + c->W, c->hbuf, (size_t)(k - 1u) * c->W * sizeof(float));
        if (!rl_qwen4_metal_mtp_fill(c->m, c->hcat, ids + i, k, pos, error, cap)) return 0;
        memcpy(c->h_prev, c->hbuf + (size_t)(k - 1u) * c->W, c->W * sizeof(float));
        i += k;
    }
    return 1;
}

/* one trunk step of token (the MTP block's K/V at its position first, when on) */
static int step(q4srv *c, uint32_t token, char *error, size_t cap) {
    if (!c->mtp) return rl_qwen4_metal_step(c->m, token, c->logits, NULL, error, cap);
    if (!rl_qwen4_metal_mtp_step(c->m, c->h_prev, token, rl_qwen4_metal_position(c->m), NULL, NULL, NULL, error, cap)) return 0;
    memset(&c->tr[0], 0, sizeof(c->tr[0]));
    c->tr[0].residual = c->h_prev;
    return rl_qwen4_metal_step(c->m, token, c->logits, c->tr, error, cap);
}


/* ---- dev87: checkpoints on disk (the store of dev43, docs/REDLITE_DEV87_STATE.md) ---- */

/* a file holds the state stream (rl_qwen4_metal_state_save), then with --mtp the trunk residual h_prev of its last position */
static uint64_t q4_state_bytes(void *user, uint32_t n) {
    const q4srv *c = (const q4srv *)user;
    const uint64_t b = rl_qwen4_metal_state_size(c->m, n, c->mtp);
    return b ? b + (c->mtp ? c->W * sizeof(float) : 0u) : 0u;
}

static rl_statekey q4_key(q4srv *c) {
    rl_statekey k;
    memset(&k, 0, sizeof(k));
    memcpy(k.magic, "RLSTQ4V1", 8);
    k.model_tag = c->model_tag; k.chunk = c->batch; k.vocab = c->info->vocab; k.extra = c->mtp ? (uint32_t)c->W : 0u;
    k.bytes = q4_state_bytes; k.ctx = c;
    return k;
}

/* the longest stored prefix of ids[0..count) is loaded; its length, or 0 with the session reset */
static uint32_t q4_state_restore(q4srv *c, const uint32_t *ids, uint32_t count) {
    const rl_statekey k = q4_key(c);
    char path[4096], err[256] = "";
    const uint32_t n = rl_statecache_find(&c->states, &k, ids, count, path, sizeof(path));
    if (!n) return 0;
    FILE *f = rl_statecache_open(path, &k, n, 0u);
    int ok = f && rl_qwen4_metal_state_load(c->m, c->mtp, f, q4_state_bytes(c, n) - (c->mtp ? c->W * sizeof(float) : 0u), err, sizeof(err)) &&
             rl_qwen4_metal_position(c->m) == n && (!c->mtp || fread(c->h_prev, sizeof(float), c->W, f) == c->W);
    if (f) fclose(f);
    if (!ok) { unlink(path); rl_qwen4_metal_reset(c->m); return 0; }
    return n;
}

static void q4_state_store(q4srv *c, const uint32_t *ids, uint32_t n) {
    const rl_statekey k = q4_key(c);
    char path[4096], tmp[4200], err[256] = "";
    rl_statecache_path(&c->states, &k, ids, n, path, sizeof(path));
    if (access(path, F_OK) == 0) return;   /* already stored */
    /* the trim after a commit deletes files until the directory fits: a file larger than the limit would go at once, after
     * every other one (header and ids rounded up to 4 KiB and 4 bytes an id) */
    const uint64_t bytes = q4_state_bytes(c, n) + (uint64_t)n * sizeof(uint32_t) + 4096u;
    if (c->states.max_bytes && bytes > c->states.max_bytes) {
        fprintf(stderr, "[redlite-qwen4-server] state checkpoint at %u tokens not stored: %.0f MiB, --state-max-mib is %llu\n", n, (double)bytes / 1048576.0,
                (unsigned long long)(c->states.max_bytes >> 20));
        return;
    }
    FILE *f = rl_statecache_create(&c->states, &k, ids, n, tmp, sizeof(tmp), path, sizeof(path));
    if (!f) { fprintf(stderr, "[redlite-qwen4-server] state file create failed (does --state-dir exist?)\n"); return; }
    const double t0 = now_ms();
    const int ok = rl_qwen4_metal_state_save(c->m, c->mtp, f, err, sizeof(err)) &&
                   (!c->mtp || fwrite(c->h_prev, sizeof(float), c->W, f) == c->W);
    if (rl_statecache_commit(&c->states, f, tmp, path, ok))
        fprintf(stderr, "[redlite-qwen4-server] state checkpoint at %u tokens stored (%.0f MiB, %.0f ms)\n", n, (double)q4_state_bytes(c, n) / 1048576.0, now_ms() - t0);
    else fprintf(stderr, "[redlite-qwen4-server] state checkpoint at %u tokens not stored: %s\n", n, err[0] ? err : "write failed");
}

/* prefill ids[reused .. needed) from the start, a restored checkpoint or the point an interrupted read reached, with a chunk ending at each checkpoint
 * position: where the first user turn starts, and the end, each rounded down to the grid (512 tokens, or the chunk when
 * smaller, so a system prompt shorter than a chunk of 2048 has one). With --state-dir the state is stored there. The cuts
 * depend on the ids, so a run restored from one of these checkpoints and the run that stored it ingest the same chunks. Not so
 * after an idle unload: q4_unload stores at any position (the end of the history, the end of the last prompt), and the chunks
 * after such a restore start there. The first user turn is looked up only with --state-dir (c->user_id); a server without it
 * cuts near the end only. */
static int prefill_stored(q4srv *c, const uint32_t *ids, uint32_t needed, uint32_t reused, char *error, size_t cap) {
    const uint32_t chunk = c->batch < 512u ? c->batch : 512u;
    uint32_t cps[2] = {0u, needed / chunk * chunk}, at = reused;
    for (uint32_t i = 0; i + 1u < needed; ++i)   /* control tokens only come from the template: a user turn in the system prompt is data */
        if (ids[i] == c->special[0] && c->user_id >= 0 && ids[i + 1u] == (uint32_t)c->user_id) { cps[0] = i / chunk * chunk; break; }
    for (int k = 0; k < 2; ++k) {
        if (cps[k] <= at || cps[k] < chunk) continue;
        const int r = prefill(c, ids + at, cps[k] - at, error, cap);
        if (r != 1) return r;
        at = cps[k];
        if (c->states.dir) q4_state_store(c, ids, at);
    }
    return prefill(c, ids + at, needed - at, error, cap);
}

/* dev88: rl_server_backend.load, and the open at start: the model, then the Metal backend. 0 with error set and nothing open. */
static int q4_load(void *user, char *error, size_t cap) {
    q4srv *c = (q4srv *)user;
    char why[400] = "";
    const char *const paths[2] = {c->model, c->ple};
    for (int i = 0; i < 2; ++i) {
        struct stat st;
        if (paths[i] && (stat(paths[i], &st) != 0 || st.st_size != c->files[i].st_size || st.st_mtime != c->files[i].st_mtime)) {
            snprintf(error, cap, "a model file changed on disk since this server started: restart it");
            return 0;
        }
    }
    if (!rl_qwen4_open(c->model, c->ple, c->context, (int)c->threads, &c->m, why, sizeof(why))) { snprintf(error, cap, "Qwen4 open failed: %s", why); c->m = NULL; return 0; }
    c->info = rl_qwen4_get_info(c->m);
    int metal = 0;
    if ((uint64_t)c->batch * c->info->top_k > 32768u) snprintf(error, cap, "--batch %u: at most %u (32768 / top-k)", c->batch, 32768u / c->info->top_k);
    else if (!(metal = rl_qwen4_metal_open(c->m, c->cache_mib, why, sizeof(why)))) snprintf(error, cap, "Metal backend open failed: %s", why);
    else {
        rl_qwen4_metal_stats st;
        rl_qwen4_metal_get_stats(c->m, &st);
        if (!c->mtp || (st.mtp && st.verify && (c->depth != 2 || st.verify3))) {   /* drafts in use (never at start) do not go away in the middle */
            c->history_len = c->mark_len = 0;
            c->partial = 0;
            return 1;
        }
        snprintf(error, cap, "the MTP block did not fit this time");
    }
    if (metal) rl_qwen4_metal_close(c->m);
    rl_qwen4_close(c->m);
    c->m = NULL;
    c->info = NULL;
    return 0;
}

/* dev88: rl_server_backend.unload: the session goes to --state-dir (its whole history, then the last prompt's end, the prefix
 * an agent's next request extends: written last, so the trim keeps it longest), then the Metal state and the model close */
static void q4_unload(void *user) {
    q4srv *c = (q4srv *)user;
    char err[256] = "";
    if (c->states.dir && c->history_len && rl_qwen4_metal_position(c->m) == c->history_len) {
        const uint32_t mark = c->mark_len < c->history_len ? c->mark_len : 0u;
        /* two files over the limit: the trim after the mark's commit would delete the history just written */
        if (!mark || !c->states.max_bytes || q4_state_bytes(c, c->history_len) + q4_state_bytes(c, mark) <= c->states.max_bytes)
            q4_state_store(c, c->history, c->history_len);
        if (mark && rl_qwen4_metal_rewind(c->m, err, sizeof(err))) {
            if (c->mtp) memcpy(c->h_prev, c->mark_h, c->W * sizeof(float));
            q4_state_store(c, c->history, mark);
        }
    }
    rl_qwen4_metal_close(c->m);
    rl_qwen4_close(c->m);
    c->m = NULL;
    c->info = NULL;
    c->history_len = c->mark_len = 0;
    c->partial = 0;
}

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

static int q4_generate(void *user, const rl_chat_request *req, rl_server_emit_fn emit, void *sink,
                       rl_server_result *result, int *status, char *error, size_t cap) {
    q4srv *c = (q4srv *)user;
    const double t_request = now_ms();
    c->emit = emit; c->sink = sink;
    if (!rl_server_qwen4_effort(req, error, cap)) { *status = 400; return 0; }
    rl_text_span *spans = NULL;
    uint32_t span_count = 0;
    char *prompt = rl_server_prompt_spans(req, RL_TOOLS_QWEN4, &spans, &span_count);
    if (!prompt) { snprintf(error, cap, "out of memory"); return 0; }
    const size_t plen = strlen(prompt);
    const size_t ids_cap = 2u * plen + 1u;   /* a valid byte gives at most one id, an invalid one at most two */
    uint32_t *ids = (uint32_t *)malloc(ids_cap * sizeof(uint32_t));
    const int32_t needed = ids ? rl_tokenizer_encode_spans(c->tk, prompt, spans, span_count, ids, ids_cap, error, cap) : -1;
    free(prompt); free(spans);
    if (needed <= 0) { free(ids); if (!error[0]) snprintf(error, cap, "out of memory"); return 0; }
    result->prompt_tokens = (uint32_t)needed;
    const uint32_t context = c->info->context;
    if ((uint32_t)needed >= context) {
        free(ids);
        *status = RL_SERVER_CONTEXT_EXCEEDED;
        snprintf(error, cap, "prompt is too long: %d tokens > %u maximum; start the server with a larger --context", needed, context - 1u);
        return 0;
    }
    /* the answer stops at the context's end (finish_reason "length") */
    const uint32_t max_tokens = req->max_tokens < context - (uint32_t)needed ? req->max_tokens : context - (uint32_t)needed;

    rl_sampler_params sp;
    rl_sampler_params_default(&sp);
    sp.temperature = req->temperature;
    sp.top_p = req->top_p;
    sp.top_k = (uint32_t)req->top_k;
    sp.min_p = req->min_p;
    sp.presence_penalty = req->presence_penalty;
    sp.frequency_penalty = req->frequency_penalty;
    if (req->has_seed) sp.seed = req->seed;
    rl_sampler sampler;
    if (!rl_sampler_init(&sampler, &sp, c->info->vocab)) { free(ids); snprintf(error, cap, "sampler allocation failed"); return 0; }

    /* the state: extend it, return to the mark after the previous prompt, or start over */
    uint32_t reused = 0, rewound = 0;
    if (c->reuse && rl_qwen4_metal_position(c->m) == c->history_len)
        reused = rl_prefix_reuse(c->history, c->history_len, ids, (uint32_t)needed);
    if (!reused && c->reuse && c->mark_len && c->mark_len < (uint32_t)needed && c->mark_len <= c->history_len &&
        memcmp(c->history, ids, (size_t)c->mark_len * sizeof(uint32_t)) == 0 && rl_qwen4_metal_rewind(c->m, error, cap)) {
        rewound = reused = c->mark_len;
        if (c->mtp) memcpy(c->h_prev, c->mark_h, c->W * sizeof(float));
    }
    error[0] = '\0';
    uint32_t from_disk = 0;
    const int partial = c->partial, stored = c->states.dir && !reused;   /* dev87: the disk store takes over where the in-memory state does not apply */
    const int cold = !reused || partial;   /* dev88: a prompt read in part goes on as the cold run would */
    c->partial = 0;
    if (!reused) {
        rl_qwen4_metal_reset(c->m);
        if (c->mtp) memset(c->h_prev, 0, c->W * sizeof(float));
        if (stored && (from_disk = q4_state_restore(c, ids, (uint32_t)needed - 1u)) != 0u) reused = from_disk;   /* strictly shorter: the last token's logits come from the prefill */
    }
    c->mark_len = 0;
    c->history_len = 0;   /* invalid until this request's ids are in the state */
    result->cached_tokens = reused;   /* before the prefill: the headers a ping sends already carry it */
    const double t_prefill = now_ms();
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
    free(ids);

    uint32_t generated = 0, passes = 0, three = 0, kept = 0, kept2 = 0, singles = 0, gated_n = 0, drafts = 0, full = 0;
    double first_ms = -1.0;
    int fin = pre == 2;
    const double t_gen = now_ms();
#define EMIT(tok) do { \
        if (rl_tokenizer_is_eog(c->tk, (tok))) { fin = 1; break; } \
        char piece_[512]; const int32_t n_ = rl_tokenizer_decode(c->tk, (tok), piece_, sizeof(piece_)); \
        if (n_ < 0) { snprintf(error, cap, "token decode failed"); ok = 0; fin = 1; break; } \
        generated++; \
        rl_sampler_accept(&sampler, (tok)); \
        if (first_ms < 0.0) first_ms = now_ms(); \
        if (!emit(sink, piece_, (size_t)n_)) { fin = 1; break; } \
        if (generated >= max_tokens) { result->finish_length = 1; fin = 1; break; } \
    } while (0)
    uint32_t u = 0;   /* the pending token: emitted, not in the state yet */
    if (ok && !fin) { u = rl_sampler_sample(&sampler, c->logits); EMIT(u); }
    while (ok && !fin) {
        if (!c->mtp) {
            if (!(ok = step(c, u, error, cap))) break;
            c->history[c->history_len++] = u;
            u = rl_sampler_sample(&sampler, c->logits);
            EMIT(u);
            continue;
        }
        /* the block drafts d1 after u (and with depth 2, while it is sure of it, d2 after d1 from its own output); the
         * trunk runs u and the drafts in one pass; a draft is kept when it is the token sampled from the row before it,
         * and the next token is sampled from the last kept row */
        const uint32_t pos = rl_qwen4_metal_position(c->m), V = c->info->vocab;
        const double t_pass = c->trace ? now_ms() : 0.0;
        draft_rows(c, u, 0, 0u, &drafts, &full);
        if (!(ok = rl_qwen4_metal_mtp_step(c->m, c->h_prev, u, pos, c->mlog, c->depth == 2 ? c->h_mtp : NULL, NULL, error, cap))) break;
        uint32_t toks[3] = {u, rl_argmax_ab(c->mlog, V), 0u}, n = 2u;
        const float p1 = c->pmin1 > 0.0f || c->trace || (c->depth == 2 && c->pmin > 0.0f) ? top_prob(c->mlog, V, toks[1]) : 1.0f;
        float p2 = 0.0f;
        const int gated = p1 < c->pmin1;
        if (c->depth == 2 && !gated && p1 >= c->pmin) {
            draft_rows(c, u, 1, toks[1], &drafts, &full);
            if (!(ok = rl_qwen4_metal_mtp_step(c->m, c->h_mtp, toks[1], pos + 1u, c->mlog, NULL, NULL, error, cap))) break;
            toks[2] = rl_argmax_ab(c->mlog, V);
            p2 = c->pmin > 0.0f || c->trace ? top_prob(c->mlog, V, toks[2]) : 1.0f;
            if (p2 >= c->pmin) n = 3u;
        }
        const int v = gated ? -1 : rl_qwen4_metal_verify(c->m, toks, n, c->lg2, c->h2, error, cap);
        if (v == 0) { ok = 0; break; }
        if (v < 0) {   /* gated, or no pass here (past the indexer's top-k, or the context's end): one step, the block's K/V already written */
            memset(&c->tr[0], 0, sizeof(c->tr[0]));
            c->tr[0].residual = c->h_prev;
            if (!(ok = rl_qwen4_metal_step(c->m, u, c->logits, c->tr, error, cap))) break;
            singles++; gated_n += (uint32_t)gated;
            if (c->trace) fprintf(c->trace, "%.6f 0 1 1 %.3f\n", p1, now_ms() - t_pass);
            c->history[c->history_len++] = u;
            u = rl_sampler_sample(&sampler, c->logits);
            EMIT(u);
            continue;
        }
        passes++; three += n == 3u;
        c->history[c->history_len++] = u;
        memcpy(c->h_prev, c->h2, c->W * sizeof(float));   /* the trunk's residual at pos */
        const uint32_t kept_before = kept + kept2;
        for (uint32_t r = 0;; ++r) {   /* row r holds toks[r]: the token after it is sampled from its logits */
            const uint32_t a = rl_sampler_sample(&sampler, c->lg2 + (size_t)r * V);
            if (r + 1u == n || a != toks[r + 1u]) {   /* the last row, or a draft not kept: the rows after r taken back */
                if (r + 1u < n && !(ok = rl_qwen4_metal_take_back(c->m, n - r - 1u, error, cap))) break;
                u = a;
                EMIT(u);
                break;
            }
            if (r) kept2++; else kept++;
            c->history[c->history_len++] = a;
            EMIT(a);
            if (fin) {   /* the rows after a's taken back, so the state holds the history */
                if (r + 2u < n && !(ok = rl_qwen4_metal_take_back(c->m, n - r - 2u, error, cap))) break;
                break;
            }
            /* the block's K/V at a's position (from the residual before it), then the residual at a */
            if (!(ok = rl_qwen4_metal_mtp_step(c->m, c->h_prev, a, pos + r + 1u, NULL, NULL, NULL, error, cap))) break;
            memcpy(c->h_prev, c->h2 + (size_t)(r + 1u) * c->W, c->W * sizeof(float));
        }
        if (c->trace) fprintf(c->trace, "%.6f %.6f %u %u %.3f\n", p1, p2, n, 1u + kept + kept2 - kept_before, now_ms() - t_pass);
    }
#undef EMIT
    const double gen_ms = now_ms() - t_gen;
    rl_sampler_free(&sampler);
    result->completion_tokens = generated;
    if (!ok) { c->history_len = 0; c->mark_len = 0; }   /* unknown state: the next request resets */
    if (ok) {
        const uint32_t fed = at - reused;
        fprintf(stderr, "[redlite-qwen4-server] prefill %u tok (%u cached%s) %.0f ms (%.1f tok/s), ttft %.0f ms, decode %u tok %.0f ms (%.1f tok/s)\n",
                fed, reused, rewound ? ", back to the previous prompt's mark" : from_disk ? ", restored from disk" : "", prefill_ms, prefill_ms > 0 ? fed * 1000.0 / prefill_ms : 0.0,
                first_ms >= 0.0 ? first_ms - t_request : 0.0, generated, gen_ms, generated > 1u ? (generated - 1u) * 1000.0 / gen_ms : 0.0);
        if (drafts) fprintf(stderr, "[redlite-qwen4-server] MTP draft head: the full head in %u of %u drafts\n", full, drafts);
        if ((passes || singles) && c->depth == 1)
            fprintf(stderr, "[redlite-qwen4-server] MTP: %u two-token passes, draft kept in %u (%.1f %%), %u single steps (%u gated)\n",
                    passes, kept, passes ? 100.0 * kept / passes : 0.0, singles, gated_n);
        if ((passes || singles) && c->depth == 2)
            fprintf(stderr, "[redlite-qwen4-server] MTP depth 2: %u passes (%u of three tokens), first draft kept in %u (%.1f %%), second in %u, %u single steps (%u gated)\n",
                    passes, three, kept, passes ? 100.0 * kept / passes : 0.0, kept2, singles, gated_n);
    }
    return ok;
}

static void usage(FILE *out) {
    fprintf(out,
        "redlite-qwen4-server " REDLITE_VERSION " - OpenAI-compatible HTTP server on the native Qwen4-35B-A3B runtime (Metal)\n\n"
        "Usage: redlite-qwen4-server MODEL [options]\n\n"
        "  --ple FILE          the GGUF holding the n-gram table (default: the model file, or its part 2)\n"
        "  --host H            bind address (default 127.0.0.1)\n"
        "  --port P            TCP port (default 8080; 0 = ephemeral)\n"
        "  --api-key-file FILE every request but GET /health needs \"Authorization: Bearer KEY\" or \"x-api-key: KEY\", KEY the first line of\n"
        "                      FILE (no key on the command line: the process list would show it)\n"
        "  --context N         positions of state (default 32768); a request's prompt must fit, its answer stops at the end\n"
        "  --cache-mib N       routed-expert cache in MiB (default 18432: every expert of ISTA IQ3_S and the MTP block's)\n"
        "  --batch N           prompt tokens per prefill chunk (default 2048, at most 32768 / top-k)\n"
        "  --kv f32|f16        K and V of the state in float32 (default) or half: 29 instead of 51 KiB per position, outputs can\n"
        "                      differ slightly (RL_QWEN4_KV_F16=1)\n"
        "  --mtp               speculative decoding with the file's MTP block (needs every expert resident; exact)\n"
        "  --mtp-depth N       drafts per pass, 1 or 2 (default 1; 2: the second only while the block is sure of both)\n"
        "  --mtp-pmin1 P       a first draft under this probability is not verified, one plain step (default 0 = off; exact)\n"
        "  --mtp-pmin P        depth 2: the block's least probability of each draft for a second one (default 0.9; 0 = always)\n"
        "  --max-tokens N      default max_tokens when a request omits it (default 4096)\n"
        "  --temperature T     default temperature (default 1.0, Qwen's thinking-mode value)\n"
        "  --top-k K           default top-k (default 20)\n"
        "  --top-p P           default top-p (default 0.95)\n"
        "  --min-p M           default min-p (default 0)\n"
        "  --presence-penalty P, --frequency-penalty F   defaults, -2..2 (default 0)\n"
        "                      A request whose reasoning effort is off (reasoning_effort none, enable_thinking false) gets the model card's\n"
        "                      non-thinking preset instead for what it did not set: temperature 0.7, top-p 0.8, top-k 20 and, when it\n"
        "                      set no temperature, presence penalty 1.5; the option of the same name replaces that value too\n"
        "  --queue N           chat requests that may wait behind the running one (default 16; more get 503)\n"
        "  --state-dir DIR     dev87: store chunk-aligned checkpoints of the state in DIR (at the first user turn and at the end of a\n"
        "                      prompt; about 50 KiB per token) and restore the longest match when the in-memory state does not apply\n"
        "                      (a second conversation, a restart); DIR must exist\n"
        "  --state-max-mib N   size limit of --state-dir in MiB, least recently used first (default 8192)\n"
        "  --idle-unload S     give the model's memory back after S seconds without a request (default 0 = never); the next request\n"
        "                      loads it again first. With --state-dir the conversation is saved and restored, without it the next\n"
        "                      turn reads its whole prompt again\n"
        "  --no-reuse          reset the state for every request\n"
        "  --threads N         CPU threads of the reference path (default: the library's)\n\n"
        "Endpoints: POST /v1/chat/completions and POST /v1/messages (Anthropic; stream true/false) and /v1/messages/count_tokens,\n"
        "GET /v1/models[/ID], GET /health\n");
}

static int parse_u32(const char *s, uint32_t *out) {
    if (!s || !*s) return 0;
    errno = 0;
    char *end = NULL;
    const unsigned long v = strtoul(s, &end, 10);
    if (errno || !end || *end || v > UINT32_MAX) return 0;
    *out = (uint32_t)v;
    return 1;
}

static int parse_f32(const char *s, float *out) {
    if (!s || !*s) return 0;
    char *end = NULL;
    const double v = strtod(s, &end);
    if (!end || *end || !isfinite(v)) return 0;
    *out = (float)v;
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 2 || strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0) { usage(argc < 2 ? stderr : stdout); return argc < 2 ? 2 : 0; }
    const char *model = argv[1], *ple = NULL;
    rl_server_config scfg;
    rl_server_config_default(&scfg);
    scfg.default_max_tokens = 4096u;
    scfg.ping_ms = 10000u;
    scfg.default_temperature = 1.0f;
    scfg.default_top_k = 20u;
    scfg.default_top_p = 0.95f;
    scfg.nothinking_temperature = 0.7f;   /* the model card's non-thinking preset, for requests whose effort is off */
    scfg.nothinking_top_p = 0.8f;
    scfg.nothinking_top_k = 20;
    scfg.nothinking_presence_penalty = 1.5f;
    uint32_t context = 32768u, cache_mib = 18432u, batch = 2048u, threads = 0u;
    int reuse = 1, mtp = 0;
    uint32_t depth = 1u;
    float pmin = 0.9f, pmin1 = 0.0f;
    const char *key_file = NULL, *state_dir = NULL;
    uint32_t state_max_mib = 8192u;
    static char api_key[RL_SERVER_MAX_API_KEY + 1u];
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--no-reuse") == 0) { reuse = 0; continue; }
        if (strcmp(argv[i], "--mtp") == 0) { mtp = 1; continue; }
        if (i + 1 >= argc) { usage(stderr); return 2; }
        const char *o = argv[i], *v = argv[++i];
        uint32_t u = 0;
        int good = 1;
        if (strcmp(o, "--ple") == 0) ple = v;
        else if (strcmp(o, "--host") == 0) scfg.host = v;
        else if (strcmp(o, "--port") == 0) { good = parse_u32(v, &u) && u <= 65535u; scfg.port = (uint16_t)u; }
        else if (strcmp(o, "--api-key-file") == 0) key_file = v;
        else if (strcmp(o, "--kv") == 0) { good = strcmp(v, "f16") == 0 || strcmp(v, "f32") == 0; if (good) setenv("RL_QWEN4_KV_F16", strcmp(v, "f16") == 0 ? "1" : "0", 1); }
        else if (strcmp(o, "--state-dir") == 0) state_dir = v;
        else if (strcmp(o, "--state-max-mib") == 0) good = parse_u32(v, &state_max_mib);
        else if (strcmp(o, "--idle-unload") == 0) good = parse_u32(v, &scfg.idle_unload_s);
        else if (strcmp(o, "--context") == 0) good = parse_u32(v, &context) && context >= 64u;
        else if (strcmp(o, "--cache-mib") == 0) good = parse_u32(v, &cache_mib) && cache_mib > 0u;
        else if (strcmp(o, "--batch") == 0) good = parse_u32(v, &batch) && batch > 0u;
        else if (strcmp(o, "--threads") == 0) good = parse_u32(v, &threads) && threads <= 256u;
        else if (strcmp(o, "--max-tokens") == 0) good = parse_u32(v, &scfg.default_max_tokens) && scfg.default_max_tokens > 0u;
        else if (strcmp(o, "--temperature") == 0) { good = parse_f32(v, &scfg.default_temperature) && scfg.default_temperature >= 0.0f; scfg.nothinking_temperature = -1.0f; }
        else if (strcmp(o, "--top-k") == 0) { good = parse_u32(v, &scfg.default_top_k); scfg.nothinking_top_k = -1; }
        else if (strcmp(o, "--top-p") == 0) { good = parse_f32(v, &scfg.default_top_p) && scfg.default_top_p > 0.0f && scfg.default_top_p <= 1.0f; scfg.nothinking_top_p = -1.0f; }
        else if (strcmp(o, "--min-p") == 0) good = parse_f32(v, &scfg.default_min_p) && scfg.default_min_p >= 0.0f && scfg.default_min_p <= 1.0f;
        else if (strcmp(o, "--presence-penalty") == 0) { good = parse_f32(v, &scfg.default_presence_penalty) && fabsf(scfg.default_presence_penalty) <= 2.0f; scfg.nothinking_presence_penalty = NAN; }
        else if (strcmp(o, "--frequency-penalty") == 0) good = parse_f32(v, &scfg.default_frequency_penalty) && fabsf(scfg.default_frequency_penalty) <= 2.0f;
        else if (strcmp(o, "--queue") == 0) good = parse_u32(v, &scfg.queue_max);
        else if (strcmp(o, "--mtp-depth") == 0) good = parse_u32(v, &depth) && (depth == 1u || depth == 2u);
        else if (strcmp(o, "--mtp-pmin") == 0) good = parse_f32(v, &pmin) && pmin >= 0.0f && pmin <= 1.0f;
        else if (strcmp(o, "--mtp-pmin1") == 0) good = parse_f32(v, &pmin1) && pmin1 >= 0.0f && pmin1 <= 1.0f;
        else { fprintf(stderr, "unknown option %s\n", o); usage(stderr); return 2; }
        if (!good) { fprintf(stderr, "invalid value for %s: %s\n", o, v); return 2; }
    }

    char error[512] = {0};
    if (key_file) {   /* before the model: a bad key file fails at once */
        if (!rl_server_read_api_key(key_file, api_key, sizeof(api_key), error, sizeof(error))) { fprintf(stderr, "%s\n", error); return 2; }
        scfg.api_key = api_key;
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    /* dev88: what can be refused without the model is refused before it loads: under launchd a server that ends is started again */
    if (state_dir && *state_dir) {
        struct stat sb;
        if (stat(state_dir, &sb) != 0 || !S_ISDIR(sb.st_mode)) { fprintf(stderr, "--state-dir %s is not a directory\n", state_dir); return 1; }
        if (!rl_statecache_dir_ok(state_dir)) {
            fprintf(stderr, "--state-dir %s must be a directory of yours that group and others cannot write (chmod go-w): its files hold prompts and are loaded as state\n", state_dir);
            return 1;
        }
    }
    const double t_open = now_ms();
    scfg.listen_fd = rl_server_bind(&scfg, error, sizeof(error));   /* dev88: before the model too: a busy port fails at once */
    if (scfg.listen_fd < 0) { fprintf(stderr, "server failed: %s\n", error); return 1; }
    rl_gguf_model g;
    if (!rl_gguf_model_open(model, &g, error, sizeof(error))) { fprintf(stderr, "model open failed: %s\n", error); return 1; }
    if (rl_server_tool_format(g.chat_template) != RL_TOOLS_QWEN4) {
        fprintf(stderr, "%s has no Qwen4 chat template (\"Reasoning effort is set to\"); redlite-qwen4-server serves Qwen4-35B-A3B only\n", model);
        rl_gguf_model_close(&g);
        return 1;
    }
    rl_tokenizer *tk = rl_tokenizer_create(&g, error, sizeof(error));
    if (!tk) { fprintf(stderr, "tokenizer failed: %s\n", error); rl_gguf_model_close(&g); return 1; }
    q4srv c;
    memset(&c, 0, sizeof(c));
    c.tk = tk;
    c.reuse = reuse;
    { static const char *const nm[4] = { "<|im_start|>", "<|im_end|>", "<think>", "</think>" };
      for (int i = 0; i < 4; ++i) c.special[i] = (uint32_t)rl_tokenizer_lookup(tk, nm[i]); }
    int rc = 1;
    c.model = model; c.ple = ple; c.context = context; c.threads = threads; c.cache_mib = cache_mib; c.batch = batch;
    if (stat(model, &c.files[0]) != 0) { fprintf(stderr, "cannot read %s: %s\n", model, strerror(errno)); goto done; }
    if (ple && stat(ple, &c.files[1]) != 0) { fprintf(stderr, "cannot read %s: %s\n", ple, strerror(errno)); goto done; }
    if (!q4_load(&c, error, sizeof(error))) { fprintf(stderr, "%s\n", error); goto done; }
    if (mtp) {
        rl_qwen4_metal_stats st;
        rl_qwen4_metal_get_stats(c.m, &st);
        if (!st.mtp || !st.verify) {
            fprintf(stderr, "[redlite-qwen4-server] --mtp ignored: it needs the file's MTP block and every expert resident (a larger --cache-mib)\n");
            mtp = 0;
        } else if (depth == 2u && !st.verify3) {
            fprintf(stderr, "[redlite-qwen4-server] --mtp-depth 2: this backend runs no three-row pass, depth 1\n");
            depth = 1u;
        }
    }
    c.mtp = mtp;
    if (state_dir && *state_dir) {
        struct stat sb2;
        c.states.dir = state_dir;
        c.states.max_bytes = (uint64_t)state_max_mib << 20;
        c.user_id = rl_tokenizer_lookup(tk, "user");
        /* a state file holds this model's weights' result: the file sizes (and the n-gram table's) and the shape name its model */
        uint64_t t = 1469598103934665603ull;
        const uint64_t v[] = {g.file_size, stat(ple ? ple : model, &sb2) == 0 ? (uint64_t)sb2.st_size : 0u, c.info->n_layer, c.info->hidden,
                              c.info->vocab, c.info->n_expert, c.info->head_dim, c.info->n_head_kv, c.info->idx_dim, c.info->kpool};
        for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); ++i) for (int b = 0; b < 8; ++b) { t ^= (v[i] >> (8 * b)) & 0xffu; t *= 1099511628211ull; }
        rl_qwen4_metal_stats kvs;
        rl_qwen4_metal_get_stats(c.m, &kvs);
        c.model_tag = kvs.kv_f16 ? (t ^ 0x6631365f6b76ull) * 1099511628211ull : t;   /* half K/V: other files; float32 keeps its names */
    }
    c.depth = (int)depth;
    c.pmin = pmin;
    c.pmin1 = pmin1;
    const char *trace_path = getenv("RL_QWEN4_MTP_TRACE");
    if (mtp && trace_path) { c.trace = fopen(trace_path, "w"); if (c.trace) setvbuf(c.trace, NULL, _IOLBF, 0); }
    c.W = (size_t)c.info->hc * c.info->hidden;
    c.logits = (float *)malloc((size_t)c.info->vocab * sizeof(float));
    c.history = (uint32_t *)malloc(((size_t)context + 2u) * sizeof(uint32_t));
    if (mtp) {
        c.lg2 = (float *)malloc(3u * (size_t)c.info->vocab * sizeof(float));
        c.h2 = (float *)malloc(3u * c.W * sizeof(float));
        c.h_mtp = (float *)malloc(c.W * sizeof(float));
        c.hbuf = (float *)malloc((size_t)batch * c.W * sizeof(float));
        c.hcat = (float *)malloc((size_t)batch * c.W * sizeof(float));
        c.h_prev = (float *)calloc(c.W, sizeof(float));
        c.mark_h = (float *)calloc(c.W, sizeof(float));
        c.mlog = (float *)malloc((size_t)c.info->vocab * sizeof(float));
        c.tr = (rl_qwen4_trace *)calloc(batch, sizeof(rl_qwen4_trace));
    }
    if (!c.logits || !c.history || (mtp && (!c.lg2 || !c.h2 || !c.h_mtp || !c.hbuf || !c.hcat || !c.h_prev || !c.mark_h || !c.mlog || !c.tr))) {
        fprintf(stderr, "allocation failed\n");
        goto done;
    }
    {
        rl_qwen4_metal_stats st;
        rl_qwen4_metal_get_stats(c.m, &st);
        fprintf(stderr, "[redlite-qwen4-server] ready in %.1f s (Metal, expert cache %u MiB: %u of %u slots resident, context %u, prefill chunks of %u%s%s%s)\n",
                (now_ms() - t_open) / 1000.0, cache_mib, st.resident_slots, st.slot_capacity, context, batch,
                !mtp ? "" : depth == 2u ? ", MTP speculation at depth 2" : ", MTP speculation", reuse ? "" : ", no state reuse", st.kv_f16 ? ", K/V in half" : "");
    }
    {
        rl_server_backend backend = {.ctx = &c, .model_id = "qwen4-35b-a3b", .generate = q4_generate, .count_tokens = q4_count_tokens, .load = q4_load, .unload = q4_unload, .tool_format = RL_TOOLS_QWEN4, .context = context, .version = REDLITE_VERSION};
        if (rl_server_run(&scfg, &backend, &g_stop, error, sizeof(error))) rc = 0;
        else fprintf(stderr, "server failed: %s\n", error);
    }
done:
    free(c.logits); free(c.history); free(c.lg2); free(c.h2); free(c.hbuf); free(c.hcat); free(c.h_prev); free(c.mark_h); free(c.mlog); free(c.tr); free(c.h_mtp);
    if (c.m) { rl_qwen4_metal_close(c.m); rl_qwen4_close(c.m); }
    rl_tokenizer_destroy(tk);
    rl_gguf_model_close(&g);
    if (!rc) fprintf(stderr, "[redlite-qwen4-server] shut down cleanly\n");
    return rc;
}
