/*
 * dev86: redlite-qwen4, the Qwen4-35B-A3B CPU reference as a tool.
 *   audit  MODEL                                  hyper-parameters, layer kinds and tensor types; on macOS also the
 *                                                 Metal backend's open checks (tensor directory only, no GPU)
 *   parity MODEL --tokens IDS --ref DUMP          compare with a llama.cpp dump (redlite-ref-llama-qwen4 logits --out);
 *          [--ref-from N]                         the dump starts at token N (the oracle's --dump-from)
 *          [--router-ref FILE]                    llama.cpp's top-k ids of every layer and token (the oracle's --router-out,
 *                                                 written from token 0): a router near-tie follows llama.cpp and is counted,
 *                                                 any other difference of the expert sets fails
 *          [--sel-ref FILE]                       the same for the blocks the attention keeps (the oracle's --sel-out);
 *                                                 there a near-tie is a swap within 5e-4 of the best block's score
 *          [--mtp-ref DUMP]                       also the MTP block at every position against the oracle's mtp dump
 *                                                 (redlite-ref-llama-qwen4 mtp --out, the same --dump-from): its
 *                                                 logits, argmax, residual, eh_proj output and experts (a near-tie
 *                                                 follows llama.cpp, as in the trunk)
 *          [--mtp-eh-ref]                         the block continues from llama.cpp's eh_proj output: llama.cpp
 *                                                 computes that product over the 4 streams at once with a kernel that
 *                                                 is not float32-exact (docs/WHAT_DID_NOT_WORK.md), so this compares
 *                                                 the rest of the block on its own
 *   (--tokens @FILE reads the ids from FILE, everywhere)
 *   parity and metal-parity: --state-from P       dev87: the first P ids through the Metal prefill, the comparison from P on
 *                                                 with the reference on a copy of Metal's state (positions the reference
 *                                                 cannot reach by itself); parity's dump, router and block files then start
 *                                                 at P (the oracle's --prefix-batch B --dump-from P)
 *   greedy MODEL --tokens IDS --max-tokens N      greedy continuation as token ids
 *   metal-parity MODEL --tokens IDS               the Metal backend against the CPU reference on the same tokens (macOS):
 *          [--cache-mib N] [--max-tokens N]       per-layer error, router and block-choice equality, expert bytes read,
 *          [--batch N]                            ms per token; --max-tokens continues greedily on the Metal logits;
 *                                                 --batch feeds the prompt through the batched prefill in chunks of N
 *                                                 (logits compared at each chunk's last token)
 *          [--mtp]                                the MTP block too (dev86): at every position both backends step it from
 *                                                 their own trunk residual (decode only, no --batch)
 *          [--verify [--mtp-depth 2]]             the MTP verify instead (dev86): two-token passes (three with depth 2),
 *                                                 every kept row and the state after every take-back bit for bit
 *                                                 against single Metal steps of the same ids
 *   tokenize MODEL --text T | --file F            token ids as the oracle prints them (redlite-ref-llama-qwen4 tokenize):
 *          [--no-special] [--chat]                with --text one line of ids and one "id<TAB>piece" line per token, with
 *                                                 --file one line of ids per input line (\n \t \r \\ escapes). --chat
 *                                                 wraps each input as one user turn with thinking off
 *   tokenize MODEL --chat-json FILE               dev86: one OpenAI chat request body per line (messages, tools,
 *                                                 reasoning_effort, chat_template_kwargs.enable_thinking), rendered as
 *                                                 the native server renders it (rl_server_prompt, RL_TOOLS_QWEN4) and
 *                                                 tokenized: one line of ids per request (scripts/dev/qwen4_chat_check.py)
 *   generate MODEL --prompt T [--chat] [--metal]  text in, text out: greedy continuation on the CPU reference, or on the
 *          [--max-tokens N] [--cache-mib N]       Metal backend with --metal (--batch N: the prompt through the batched
 *          [--context N] [--threads N] [--ple F]  prefill in chunks of N). The text goes to stdout as it is produced;
 *          [--batch N]                            the ids and the tokens per second go to stderr at the end
 *          [--mtp-measure]                        with --metal: the MTP block beside the trunk, drafting two tokens
 *                                                 ahead at each new token and counting the drafts equal to the greedy
 *                                                 tokens (never used: the output is the run's without it)
 *          [--mtp]                                with --metal: speculation, the block drafting the token after the next
 *                                                 and the trunk verifying both in one pass (the ids are the run's
 *                                                 without it; needs GPU-routed decode with the block's experts resident)
 *          [--mtp-pmin1 P]                        with --mtp: a first draft under P is not verified, one plain step (0)
 *          [--mtp-depth 2] [--mtp-pmin P]         with --mtp: up to two drafts per pass (the second from the block's own
 *                                                 output), verified with the pending token in one three-row pass; the
 *                                                 second draft is made and verified only while the block's softmax
 *                                                 probability of each draft is P or more (default 0.9; 0: always)
 *   selftest                                      model-free checks: the n-gram hash, and on a synthetic model written to
 *                                                 /tmp the tokenizer (qwen4 split, special tokens) and generate
 * The dump holds, per token: [hidden] embedding, [n_layer][hc * hidden] residual streams, [hidden] final read,
 * [vocab] logits, all float32.
 */

#include "redlite_native_qwen4.h"
#include "redlite_native_qwen4_fixture.h"
#include "redlite_native_gguf_dir.h"
#include "redlite_native_quant_cpu.h"
#include "redlite_native_server.h"
#include "redlite_native_tokenizer.h"
#include "redlite_native_scan.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* The router near-tie tolerance of every parity run here, relative to the tenth probability. 1e-4 until dev87: on
 * 4,200 ids of C sources two sets differed by 1.09e-04 and 1.10e-04, rounding that one hyper-connection read of the
 * model multiplies by 35 (docs/REDLITE_DEV87_PARITY.md). */
#define Q4_ROUTER_TIE_REL 2e-4f

static const char *arg_value(int argc, char **argv, const char *name, const char *fallback) {
    for (int i = 2; i + 1 < argc; ++i) if (strcmp(argv[i], name) == 0) return argv[i + 1];
    return fallback;
}

/* --tokens: a comma-separated list of ids, or @FILE holding one (commas or white space; a long list does not fit a command
 * line). An array of *count ids the caller frees (count 0 without the option); NULL with a message on anything that is not
 * an id: nothing is dropped (dev87). */
static uint32_t *load_tokens(const char *arg, uint32_t *count) {
    char *buf = NULL;
    *count = 0;
    if (arg[0] == '@') {
        FILE *f = fopen(arg + 1, "rb");
        long size = -1;
        if (f && fseek(f, 0, SEEK_END) == 0 && (size = ftell(f)) >= 0 && fseek(f, 0, SEEK_SET) == 0) buf = (char *)malloc((size_t)size + 1u);
        const int ok = buf && fread(buf, 1u, (size_t)size, f) == (size_t)size;
        if (f) fclose(f);
        if (!ok) { fprintf(stderr, "--tokens: cannot read %s\n", arg + 1); free(buf); return NULL; }
        buf[size] = '\0';
        arg = buf;
    }
    uint32_t *ids = (uint32_t *)malloc((strlen(arg) / 2u + 1u) * sizeof(uint32_t));   /* an id and its separator: two bytes or more */
    if (!ids) fprintf(stderr, "--tokens: out of memory\n");
    for (const char *s = arg; ids;) {
        s += strspn(s, ", \t\r\n");
        if (!*s) break;
        char *end = NULL;
        const unsigned long v = *s >= '0' && *s <= '9' ? strtoul(s, &end, 10) : 0u;
        if (!end || v > UINT32_MAX || (*end && !strchr(", \t\r\n", *end))) {
            fprintf(stderr, "--tokens: not a token id at byte %zu\n", (size_t)(s - arg));
            free(ids); ids = NULL; break;
        }
        ids[(*count)++] = (uint32_t)v;
        s = end;
    }
    free(buf);
    return ids;
}

#ifdef RL_QWEN4_METAL
/* the softmax probability of x[top] (top: the argmax), for the draft gates only (a speed heuristic, never the
 * output): logits more than 16 below the top are left out (each under 1.2e-7 of it) */
static float top_prob(const float *x, uint32_t n, uint32_t top) {
    const float mx = x[top], lo = mx - 16.0f;
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; ++i) if (x[i] > lo) sum += expf(x[i] - mx);
    return 1.0f / sum;
}
#endif

/* max |a - b| and that over max |b| */
static double max_diff(const float *a, const float *b, size_t n, double *rel) {
    double d = 0.0, scale = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double e = fabs((double)a[i] - b[i]);
        if (e > d) d = e;
        if (fabs((double)b[i]) > scale) scale = fabs((double)b[i]);
    }
    *rel = scale > 0.0 ? d / scale : d;
    return d;
}

/* KL(p || q) in nats of the distributions the two logit rows give */
static double kl_div(const float *p, const float *q, uint32_t n) {
    double mp = p[0], mq = q[0], sp = 0.0, sq = 0.0, kl = 0.0;
    for (uint32_t i = 1; i < n; ++i) { if (p[i] > mp) mp = p[i]; if (q[i] > mq) mq = q[i]; }
    for (uint32_t i = 0; i < n; ++i) { sp += exp(p[i] - mp); sq += exp(q[i] - mq); }
    const double lp = mp + log(sp), lq = mq + log(sq);
    for (uint32_t i = 0; i < n; ++i) kl += exp(p[i] - lp) * ((p[i] - lp) - (q[i] - lq));
    return kl;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int has_flag(int argc, char **argv, const char *name) {
    for (int i = 3; i < argc; ++i) if (strcmp(argv[i], name) == 0) return 1;
    return 0;
}

/* Text to ids (the caller frees them), NULL on failure. chat: the text is one user turn of Qwen4's chat template. */
static uint32_t *encode(const rl_tokenizer *tk, const char *text, size_t len, int chat, int special, uint32_t *count, char *err, size_t cap) {
    char *wrapped = NULL;
    if (chat) {
        const size_t wcap = len + 160u;
        wrapped = (char *)malloc(wcap);
        if (!wrapped || !rl_tokenizer_qwen4_chat_prompt(text, wrapped, wcap)) { free(wrapped); snprintf(err, cap, "chat prompt allocation failed"); return NULL; }
        text = wrapped; len = strlen(wrapped);
    }
    const size_t ids_cap = 2u * len + 1u;   /* a valid byte gives at most one id, an invalid one at most two */
    uint32_t *ids = (uint32_t *)malloc(ids_cap * sizeof(uint32_t));
    const int32_t n = ids ? rl_tokenizer_encode(tk, text, len, special, ids, ids_cap, err, cap) : -1;
    free(wrapped);
    if (n < 0) { free(ids); if (!ids) snprintf(err, cap, "out of memory"); return NULL; }
    *count = (uint32_t)n;
    return ids;
}

static void print_ids(FILE *out, const uint32_t *ids, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) fprintf(out, "%s%u", i ? "," : "", ids[i]);
    fprintf(out, "\n");
}

typedef struct {
    uint32_t n_new, steps; double prompt_s, gen_s; int eos;
    /* --mtp-measure: rounds where the next two tokens are known, drafts of depth 1 equal to the greedy token, and of
     * depth 1 and 2 both equal; the MTP block's wall time (prompt positions and the two draft steps of each round).
     * --mtp: passes, first drafts kept, second drafts kept and passes of three rows (depth 2) */
    uint32_t mtp_rounds, mtp_hit1, mtp_hit2, mtp_three, mtp_gated, mtp_steps; double mtp_prompt_s, mtp_ms;
    uint32_t mtp_drafts, mtp_full;   /* dev87: drafts with logits, of them on the full head */
} gen_result;

#ifdef RL_QWEN4_METAL
/* dev87: the head rows of the next draft. The ids seen are prompt ++ out[0..no) ++ extra (when has_extra); the last one is the token being fed. */
static void draft_rows(rl_qwen4 *m, const uint32_t *prompt, uint32_t np, const uint32_t *out, uint32_t no, int has_extra, uint32_t extra,
                       const uint32_t sp[4], gen_result *res) {
    const uint32_t L = np + no + (has_extra ? 1u : 0u), c = L < 32u ? L : 32u;
    uint32_t w[32];
    for (uint32_t i = 0; i < c; ++i) {
        const uint32_t k = L - c + i;
        w[i] = k < np ? prompt[k] : k < np + no ? out[k - np] : extra;
    }
    const uint32_t rows = rl_qwen4_draft_rows(w, c, rl_qwen4_get_info(m)->vocab, sp);
    res->mtp_drafts++; res->mtp_full += rows == 0u;
    rl_qwen4_metal_mtp_rows(m, rows);
}
#endif

/* Greedy generation: the prompt ids through the CPU reference or the Metal backend, then the argmax of each step until
 * an end-of-generation token or max_new tokens (out holds max_new ids). The text goes to `text` as it is produced
 * (NULL: nowhere). The first new token comes out of the prompt's last step, so n_new tokens cost n_new - 1 further
 * steps, or n_new when the last one found the end. */
/* mtp == 1 (Metal only, --mtp-measure): the MTP block runs beside the trunk and only measures (the drafts are never
 * used): it steps every prompt position (its own K/V), then at each generated token it drafts two tokens ahead (depth 1
 * from the trunk's residual, depth 2 from its own), as llama.cpp's draft-mtp driver would; the trunk and its output are
 * those of a run without it. mtp == 2 (--mtp): speculation. The block drafts the token after the next one, the trunk
 * runs both in one pass (rl_qwen4_metal_verify2: each row as its own step), and the draft is kept when it is the first
 * row's argmax, else taken back; the ids are those of a run without it (mtp_rounds passes, mtp_hit1 drafts kept).
 * depth 2 (with mtp == 2): the block drafts a second token from its own output and the first draft, the trunk runs the
 * three in one pass (rl_qwen4_metal_verify, n = 3) and keeps the rows up to the first draft that is not the argmax
 * before it (mtp_hit2: second drafts kept).
 * pmin1 (with mtp == 2): a first draft the block gives less than pmin1 is not verified, the pass is one plain step
 * (mtp_gated); 0 = every draft is verified. */
static int generate(const char *path, const char *ple, uint32_t context, int threads, int metal, uint32_t cache_mib, uint32_t batch, const rl_tokenizer *tk,
                    const uint32_t *prompt, uint32_t n_prompt, uint32_t max_new, FILE *text, uint32_t *out, gen_result *res, char *err, size_t cap, int mtp, int depth,
                    float pmin, float pmin1) {
    memset(res, 0, sizeof(*res));
    if (!n_prompt) { snprintf(err, cap, "the prompt has no tokens"); return 0; }
    if (mtp && !metal) { snprintf(err, cap, "--mtp and --mtp-measure need --metal"); return 0; }
    if (!context) context = n_prompt + max_new > 64u ? n_prompt + max_new : 64u;
    rl_qwen4 *m = NULL;
    if (!rl_qwen4_open(path, ple, context, threads, &m, err, cap)) return 0;
    const uint32_t vocab = rl_qwen4_get_info(m)->vocab;
    float *logits = (float *)malloc((size_t)vocab * sizeof(float));
    int ok = logits != NULL;
    if (!ok) snprintf(err, cap, "out of memory");
#ifdef RL_QWEN4_METAL
    if (ok && metal) ok = rl_qwen4_metal_open(m, cache_mib, err, cap);
    const int metal_open = ok && metal;
    const size_t W = (size_t)rl_qwen4_get_info(m)->hc * rl_qwen4_get_info(m)->hidden;
    const uint32_t B = batch ? batch : 1u;
    float *hbuf = NULL, *h_prev = NULL, *h_mtp = NULL, *mlog = NULL, *hcat = NULL;
    const char *fe = getenv("RL_QWEN4_MTP_FILL");   /* 0: the block over the prompt one position at a time */
    const int fill = !fe || atoi(fe) != 0;
    uint32_t *d1 = NULL, *d2 = NULL;
    const uint32_t sp[4] = { (uint32_t)rl_tokenizer_lookup(tk, "<|im_start|>"), (uint32_t)rl_tokenizer_lookup(tk, "<|im_end|>"),
                             (uint32_t)rl_tokenizer_lookup(tk, "<think>"), (uint32_t)rl_tokenizer_lookup(tk, "</think>") };
    rl_qwen4_trace *tr = NULL;
    if (ok && mtp) {
        rl_qwen4_metal_stats st;
        rl_qwen4_metal_get_stats(m, &st);
        hbuf = (float *)malloc((size_t)B * W * sizeof(float)); hcat = (float *)malloc((size_t)B * W * sizeof(float)); h_prev = (float *)calloc(W, sizeof(float)); h_mtp = (float *)malloc(W * sizeof(float));
        mlog = (float *)malloc((size_t)vocab * sizeof(float)); tr = (rl_qwen4_trace *)calloc(B, sizeof(rl_qwen4_trace));
        d1 = (uint32_t *)malloc(((size_t)max_new + 2u) * sizeof(uint32_t)); d2 = (uint32_t *)malloc(((size_t)max_new + 2u) * sizeof(uint32_t));
        if (!st.mtp) { snprintf(err, cap, "the Metal backend runs no MTP block (no block in the file, or a GPU-routed cache without room for its experts)"); ok = 0; }
        else if (mtp == 2 && !st.verify) { snprintf(err, cap, "the Metal backend runs no MTP verify (GPU-routed decode with every expert resident, block included)"); ok = 0; }
        else if (mtp == 2 && depth == 2 && !st.verify3) { snprintf(err, cap, "the Metal backend runs no three-row MTP verify (--mtp-depth 2)"); ok = 0; }
        else if (!hbuf || !hcat || !h_prev || !h_mtp || !mlog || !tr || !d1 || !d2) { snprintf(err, cap, "out of memory"); ok = 0; }
    }
    /* the MTP block at position pos: (h_prev, token); logits (or NULL) -> argmax into *draft; h_prev <- the trunk's residual at pos (next) */
#define MTP(tok, pos, lg, hout) (res->mtp_steps++, rl_qwen4_metal_mtp_step(m, h_prev, (tok), (pos), (lg), (hout), NULL, err, cap))
#define STEP(tok, lg) (metal ? rl_qwen4_metal_step(m, (tok), (lg), NULL, err, cap) : rl_qwen4_cpu_step(m, (tok), (lg), NULL, err, cap))
#define PREFILL(ids, c, lg) rl_qwen4_metal_prefill(m, (ids), (c), (lg), NULL, err, cap)
#else
    (void)cache_mib; (void)depth; (void)pmin; (void)pmin1;
    if (ok && metal) { snprintf(err, cap, "this redlite-qwen4 was built without the Metal backend (macOS only)"); ok = 0; }
#define STEP(tok, lg) rl_qwen4_cpu_step(m, (tok), (lg), NULL, err, cap)
#define PREFILL(ids, c, lg) 0
#endif
    double t0 = now_ms();
    for (uint32_t i = 0; ok && i < n_prompt;) {
        const uint32_t c = metal && batch ? (n_prompt - i < batch ? n_prompt - i : batch) : 1u;
        float *lg = i + c == n_prompt ? logits : NULL;
#ifdef RL_QWEN4_METAL
        if (mtp) {   /* the chunk with every token's residual, then the block over the chunk's positions */
            for (uint32_t k = 0; k < c; ++k) { memset(&tr[k], 0, sizeof(tr[k])); tr[k].residual = hbuf + (size_t)k * W; }
            ok = batch ? rl_qwen4_metal_prefill(m, prompt + i, c, lg, tr, err, cap) : rl_qwen4_metal_step(m, prompt[i], lg, tr, err, cap);
            const double tm = now_ms();
            if (ok && fill && c > 1u) {   /* the block over the chunk in one pass: token k with the trunk's residual at k - 1 */
                memcpy(hcat, h_prev, W * sizeof(float));
                memcpy(hcat + W, hbuf, (size_t)(c - 1u) * W * sizeof(float));
                res->mtp_steps += c;   /* one per position, as the steps count */
                ok = rl_qwen4_metal_mtp_fill(m, hcat, prompt + i, c, i, err, cap);
                memcpy(h_prev, hbuf + (size_t)(c - 1u) * W, W * sizeof(float));
            } else for (uint32_t k = 0; ok && k < c; ++k) {
                ok = MTP(prompt[i + k], i + k, NULL, NULL);
                memcpy(h_prev, hbuf + (size_t)k * W, W * sizeof(float));
            }
            res->mtp_prompt_s += (now_ms() - tm) / 1000.0;
            i += c;
            continue;
        }
#endif
        ok = metal && batch ? PREFILL(prompt + i, c, lg) : STEP(prompt[i], lg);
        i += c;
    }
    res->prompt_s = (now_ms() - t0) / 1000.0;
    t0 = now_ms();
#ifdef RL_QWEN4_METAL
#define EMIT(tok) do { out[res->n_new++] = (tok); \
        if (text) { char piece_[256]; const int32_t n_ = rl_tokenizer_decode(tk, (tok), piece_, sizeof(piece_)); \
                    if (n_ > 0) fwrite(piece_, 1u, (size_t)n_, text); fflush(text); } } while (0)
    float *lg2 = ok && mtp == 2 ? (float *)malloc(3u * (size_t)vocab * sizeof(float)) : NULL, *h2 = ok && mtp == 2 ? (float *)malloc(3u * W * sizeof(float)) : NULL;
    if (ok && mtp == 2 && (!lg2 || !h2)) { snprintf(err, cap, "out of memory"); ok = 0; }
    const char *etr = getenv("RL_QWEN4_MTP_TRACE");   /* per pass: p1 p2 rows kept ms (rows 1: a gated single step) */
    FILE *trace = etr && mtp == 2 ? fopen(etr, "w") : NULL;
    for (uint32_t next = ok && mtp == 2 ? rl_argmax(logits, vocab) : 0u; ok && mtp == 2;) {
        if (rl_tokenizer_is_eog(tk, next)) { res->eos = 1; break; }
        EMIT(next);
        if (res->n_new == max_new) break;
        const uint32_t pos = n_prompt + res->n_new - 1u;   /* the position of next; h_prev: the trunk's residual before it */
        const double t_pass = now_ms();
        double tm = t_pass;
        draft_rows(m, prompt, n_prompt, out, res->n_new, 0, 0u, sp, res);
        if (!(ok = MTP(next, pos, mlog, depth == 2 ? h_mtp : NULL))) break;
        uint32_t toks[3] = { next, rl_argmax(mlog, vocab), 0u }, n = 2u;
        /* depth 2: a second draft only when the block is sure of the first (p >= pmin), verified only when it is sure
         * of it too, else the pass is depth 1's (llama.cpp's p_min, applied from the second draft on) */
        float p1 = pmin1 > 0.0f || trace || (depth == 2 && pmin > 0.0f) ? top_prob(mlog, vocab, toks[1]) : 1.0f, p2 = 0.0f;
        const int gated = p1 < pmin1;
        if (depth == 2 && !gated && p1 >= pmin) {   /* the second draft: the block again from its own output and the first draft */
            res->mtp_steps++;
            draft_rows(m, prompt, n_prompt, out, res->n_new, 1, toks[1], sp, res);
            if (!(ok = rl_qwen4_metal_mtp_step(m, h_mtp, toks[1], pos + 1u, mlog, NULL, NULL, err, cap))) break;
            toks[2] = rl_argmax(mlog, vocab);
            p2 = pmin > 0.0f || trace ? top_prob(mlog, vocab, toks[2]) : 1.0f;
            n = p2 >= pmin ? 3u : 2u;
        }
        res->mtp_ms += now_ms() - tm;
        const int v = gated ? -1 : rl_qwen4_metal_verify(m, toks, n, lg2, h2, err, cap);
        if (v == 0) { ok = 0; break; }
        if (v < 0) {   /* gated, or no pass here (past the indexer's top-k, or the context's end): one step */
            memset(&tr[0], 0, sizeof(tr[0])); tr[0].residual = h_prev;
            if (!(ok = rl_qwen4_metal_step(m, next, logits, tr, err, cap))) break;
            res->steps++; res->mtp_gated += (uint32_t)gated;
            next = rl_argmax(logits, vocab);
            if (trace) fprintf(trace, "%.6f 0 1 1 %.3f\n", p1, now_ms() - t_pass);
            continue;
        }
        res->steps++; res->mtp_rounds++; res->mtp_three += n == 3u;
        /* row r's argmax is the token after toks[r]: the drafts are kept up to the first that is not it */
        uint32_t kept = 1u, a = rl_argmax(lg2, vocab);
        while (kept < n && a == toks[kept]) a = rl_argmax(lg2 + (size_t)kept++ * vocab, vocab);
        if (kept < n && !(ok = rl_qwen4_metal_take_back(m, n - kept, err, cap))) break;
        memcpy(h_prev, h2, W * sizeof(float));   /* the residual at pos */
        int stop = 0;
        for (uint32_t r = 1; r < kept; ++r) {   /* each kept draft: emitted, and the block's K/V at its position rewritten
                                                 * from the trunk's residual before it */
            if (r == 1u) res->mtp_hit1++; else res->mtp_hit2++;
            if (rl_tokenizer_is_eog(tk, toks[r])) { res->eos = 1; stop = 1; break; }
            EMIT(toks[r]);
            if (res->n_new == max_new) { stop = 1; break; }
            tm = now_ms();
            if (!(ok = MTP(toks[r], pos + r, NULL, NULL))) break;
            res->mtp_ms += now_ms() - tm;
            memcpy(h_prev, h2 + (size_t)r * W, W * sizeof(float));
        }
        if (!ok || stop) break;
        if (trace) fprintf(trace, "%.6f %.6f %u %u %.3f\n", p1, p2, n, kept, now_ms() - t_pass);
        next = a;
    }
    if (trace) fclose(trace);
    free(lg2); free(h2);
#undef EMIT
#endif
    while (ok && mtp != 2 && res->n_new < max_new) {
        const uint32_t next = rl_argmax(logits, vocab);
        if (rl_tokenizer_is_eog(tk, next)) { res->eos = 1; break; }
        out[res->n_new++] = next;
        if (text) {
            char piece[256];
            const int32_t n = rl_tokenizer_decode(tk, next, piece, sizeof(piece));
            if (n > 0) fwrite(piece, 1u, (size_t)n, text);
            fflush(text);
        }
        if (res->n_new == max_new) break;
#ifdef RL_QWEN4_METAL
        if (mtp) {   /* a round at the position of `next`: depth 1 from the trunk's residual, depth 2 from the block's own */
            const uint32_t j = res->n_new - 1u, pos = n_prompt + j;
            const double tm = now_ms();
            draft_rows(m, prompt, n_prompt, out, res->n_new, 0, 0u, sp, res);
            ok = MTP(next, pos, mlog, h_mtp);
            d1[j + 1u] = ok ? rl_argmax(mlog, vocab) : 0u;
            if (ok) {
                float *keep = h_prev;
                h_prev = h_mtp;
                draft_rows(m, prompt, n_prompt, out, res->n_new, 1, d1[j + 1u], sp, res);
                ok = MTP(d1[j + 1u], pos + 1u, mlog, NULL);
                h_prev = keep;
                d2[j + 2u] = ok ? rl_argmax(mlog, vocab) : 0u;
            }
            res->mtp_ms += now_ms() - tm;
            if (j >= 2u) {   /* the round at j - 2 is complete: out[j - 1] and out[j] are known */
                const int h1 = d1[j - 1u] == out[j - 1u];
                res->mtp_rounds++; res->mtp_hit1 += h1; res->mtp_hit2 += h1 && d2[j] == out[j];
            }
            memset(&tr[0], 0, sizeof(tr[0])); tr[0].residual = h_prev;
            ok = ok && rl_qwen4_metal_step(m, next, logits, tr, err, cap);
            res->steps += ok ? 1u : 0u;
            continue;
        }
#endif
        ok = STEP(next, logits);
        res->steps += ok ? 1u : 0u;
    }
#undef STEP
#undef PREFILL
    res->gen_s = (now_ms() - t0) / 1000.0;
#ifdef RL_QWEN4_METAL
#undef MTP
    free(hbuf); free(hcat); free(h_prev); free(h_mtp); free(mlog); free(tr); free(d1); free(d2);
#endif
    if (text) { fputc('\n', text); fflush(text); }
#ifdef RL_QWEN4_METAL
    if (metal_open) {
        rl_qwen4_metal_stats st;
        rl_qwen4_metal_get_stats(m, &st);
        if (text) fprintf(stderr, "expert cache (%u MiB): %u of %u slots resident, %llu loads, %llu bytes read; %llu GPU syncs over %llu tokens\n",
                          cache_mib, st.resident_slots, st.slot_capacity, (unsigned long long)st.expert_loads, (unsigned long long)st.ssd_bytes,
                          (unsigned long long)st.gpu_syncs, (unsigned long long)st.tokens);
        rl_qwen4_metal_close(m);
    }
#endif
    free(logits);
    rl_qwen4_close(m);
    return ok;
}

/* dev86: a chat request (an OpenAI body) to ids, as redlite-qwen4-server renders and tokenizes it. NULL with err on failure. */
static uint32_t *encode_request(const rl_tokenizer *tk, const char *body, size_t len, uint32_t *count, char *err, size_t cap) {
    rl_chat_request req;
    if (!rl_chat_request_parse(body, len, &req, err, cap)) return NULL;
    rl_text_span *spans = NULL;
    uint32_t span_count = 0;
    char *prompt = rl_server_qwen4_effort(&req, err, cap) ? rl_server_prompt_spans(&req, RL_TOOLS_QWEN4, &spans, &span_count) : NULL;
    rl_chat_request_free(&req);
    if (!prompt) { if (!err[0]) snprintf(err, cap, "out of memory"); return NULL; }
    const size_t plen = strlen(prompt);
    const size_t ids_cap = 2u * plen + 1u;   /* a valid byte gives at most one id, an invalid one at most two */
    uint32_t *ids = (uint32_t *)malloc(ids_cap * sizeof(uint32_t));
    const int32_t n = ids ? rl_tokenizer_encode_spans(tk, prompt, spans, span_count, ids, ids_cap, err, cap) : -1;
    free(prompt); free(spans);
    if (n < 0) { free(ids); if (!err[0]) snprintf(err, cap, "out of memory"); return NULL; }
    *count = (uint32_t)n;
    return ids;
}

/* tokenize and generate: the tokenizer reads the GGUF metadata only, the model is opened once the prompt length is known */
static int text_command(int argc, char **argv) {
    const char *path = argv[2];
    const int gen = strcmp(argv[1], "generate") == 0, chat = has_flag(argc, argv, "--chat"), special = !has_flag(argc, argv, "--no-special");
    const char *text = arg_value(argc, argv, gen ? "--prompt" : "--text", NULL), *file = gen ? NULL : arg_value(argc, argv, "--file", NULL);
    const char *chat_json = gen ? NULL : arg_value(argc, argv, "--chat-json", NULL);
    if (chat_json) file = chat_json;
    char err[512] = "";
    rl_gguf_model g;
    if (!text && !file) { fprintf(stderr, gen ? "generate needs --prompt\n" : "tokenize needs --text or --file\n"); return 2; }
    if (!rl_gguf_model_open(path, &g, err, sizeof(err))) { fprintf(stderr, "open failed: %s\n", err); return 1; }
    rl_tokenizer *tk = rl_tokenizer_create(&g, err, sizeof(err));
    if (!tk) { fprintf(stderr, "tokenizer: %s\n", err); rl_gguf_model_close(&g); return 1; }
    int rc = 0;
    uint32_t n = 0, *ids = NULL;
    if (file) {   /* one input per line, as the oracle reads the corpus: a final \r is dropped, then \n \t \r \\ are unescaped */
        FILE *f = fopen(file, "rb");
        char *buf = NULL;
        long size = 0;
        if (f && fseek(f, 0, SEEK_END) == 0 && (size = ftell(f)) >= 0 && fseek(f, 0, SEEK_SET) == 0) buf = (char *)malloc((size_t)size + 1u);
        if (!buf || fread(buf, 1u, (size_t)size, f) != (size_t)size) { fprintf(stderr, "cannot read %s\n", file); rc = 1; size = 0; }
        if (f) fclose(f);
        for (long at = 0; !rc && at < size;) {
            long end = at;
            while (end < size && buf[end] != '\n') ++end;
            long len = end - at, w = 0;
            if (len && buf[at + len - 1] == '\r') --len;
            char *line = buf + at;
            if (chat_json) {   /* a JSON body per line: no escapes of its own */
                ids = encode_request(tk, line, (size_t)len, &n, err, sizeof(err));
                if (!ids) { fprintf(stderr, "tokenize: the request at byte %ld: %s\n", at, err); rc = 1; break; }
                print_ids(stdout, ids, n);
                free(ids);
                at = end + 1;
                continue;
            }
            for (long i = 0; i < len; ++i) {
                const char c = i + 1 < len && line[i] == '\\' ? line[i + 1] : 0;
                const char u = c == 'n' ? '\n' : c == 't' ? '\t' : c == 'r' ? '\r' : c == '\\' ? '\\' : 0;
                if (u) { line[w++] = u; ++i; } else line[w++] = line[i];
            }
            line[w] = '\0';   /* overwrites the line's own newline, or the spare byte after the last line */
            ids = encode(tk, line, (size_t)w, chat, special, &n, err, sizeof(err));
            if (!ids) { fprintf(stderr, "tokenize: %s\n", err); rc = 1; break; }
            print_ids(stdout, ids, n);
            free(ids);
            at = end + 1;
        }
        free(buf);
    } else if (!(ids = encode(tk, text, strlen(text), chat, special, &n, err, sizeof(err)))) {
        fprintf(stderr, "tokenize: %s\n", err); rc = 1;
    } else if (!gen) {
        print_ids(stdout, ids, n);
        for (uint32_t i = 0; i < n; ++i) {
            char piece[256];
            const int32_t len = rl_tokenizer_decode(tk, ids[i], piece, sizeof(piece));
            printf("%u\t%.*s\n", ids[i], len > 0 ? (int)len : 0, piece);
        }
        free(ids);
    } else {
        const uint32_t max_new = (uint32_t)strtoul(arg_value(argc, argv, "--max-tokens", "64"), NULL, 10);
        const int metal = has_flag(argc, argv, "--metal");
        const uint32_t batch = (uint32_t)strtoul(arg_value(argc, argv, "--batch", "0"), NULL, 10);
        const int mtp = has_flag(argc, argv, "--mtp-measure") ? 1 : has_flag(argc, argv, "--mtp") ? 2 : 0;
        const int depth = atoi(arg_value(argc, argv, "--mtp-depth", "1"));
        const float pmin = (float)atof(arg_value(argc, argv, "--mtp-pmin", "0.9"));
        const float pmin1 = (float)atof(arg_value(argc, argv, "--mtp-pmin1", "0"));
        if (depth != 1 && depth != 2) { fprintf(stderr, "--mtp-depth is 1 or 2\n"); free(ids); rl_tokenizer_destroy(tk); rl_gguf_model_close(&g); return 2; }
        uint32_t *out = (uint32_t *)malloc(((size_t)max_new + 1u) * sizeof(uint32_t));
        gen_result res;
        const int ok = out && generate(path, arg_value(argc, argv, "--ple", NULL), (uint32_t)strtoul(arg_value(argc, argv, "--context", "0"), NULL, 10),
                                       atoi(arg_value(argc, argv, "--threads", "0")), metal, (uint32_t)strtoul(arg_value(argc, argv, "--cache-mib", "4096"), NULL, 10),
                                       batch, tk, ids, n, max_new, stdout, out, &res, err, sizeof(err), mtp, depth, pmin, pmin1);
        if (out) {
            fprintf(stderr, "prompt ids: "); print_ids(stderr, ids, n);
            fprintf(stderr, "generated ids: "); print_ids(stderr, out, res.n_new);
            fprintf(stderr, "%s%s: prompt %u tokens in %.2f s (%.2f tokens/s); generated %u tokens, %u steps in %.2f s (%.2f tokens/s); %s\n",
                    metal ? "Metal backend" : "CPU reference", metal && batch ? " (prompt in prefill chunks)" : "", n, res.prompt_s, res.prompt_s > 0.0 ? n / res.prompt_s : 0.0, res.n_new, res.steps, res.gen_s,
                    res.gen_s > 0.0 && res.steps ? (mtp == 2 ? (double)(res.n_new > 1u ? res.n_new - 1u : 0u) : (double)res.steps) / res.gen_s : 0.0, !ok ? "FAILED" : res.eos ? "stopped at the end-of-generation token" : "stopped at --max-tokens");
            if (mtp && res.mtp_drafts)
                fprintf(stderr, "MTP draft head: the full head in %u of %u drafts (%.1f %%), the others on a row prefix (RL_QWEN4_MTP_DRAFT_ROWS)\n",
                        res.mtp_full, res.mtp_drafts, 100.0 * res.mtp_full / res.mtp_drafts);
            if (mtp == 2 && depth == 1)
                fprintf(stderr, "MTP speculation: %u two-token passes, draft kept in %u (%.1f %%), %u single steps (%u gated); %.3f tokens per pass; MTP block %.2f ms per step (%u steps; %.2f s over the prompt positions, in the prompt time)\n",
                        res.mtp_rounds, res.mtp_hit1, res.mtp_rounds ? 100.0 * res.mtp_hit1 / res.mtp_rounds : 0.0, res.steps - res.mtp_rounds, res.mtp_gated,
                        res.mtp_rounds ? 1.0 + (double)res.mtp_hit1 / res.mtp_rounds : 0.0, res.mtp_steps > n ? res.mtp_ms / (res.mtp_steps - n) : 0.0, res.mtp_steps, res.mtp_prompt_s);
            if (mtp == 2 && depth == 2)
                fprintf(stderr, "MTP speculation, depth 2: %u passes (%u of three tokens), first draft kept in %u (%.1f %%), both in %u (%.1f %%), %u single steps (%u gated); %.3f tokens per pass; "
                        "MTP block %.2f ms per step (%u steps; %.2f s over the prompt positions, in the prompt time)\n",
                        res.mtp_rounds, res.mtp_three, res.mtp_hit1, res.mtp_rounds ? 100.0 * res.mtp_hit1 / res.mtp_rounds : 0.0, res.mtp_hit2,
                        res.mtp_rounds ? 100.0 * res.mtp_hit2 / res.mtp_rounds : 0.0, res.steps - res.mtp_rounds, res.mtp_gated,
                        res.mtp_rounds ? 1.0 + (double)(res.mtp_hit1 + res.mtp_hit2) / res.mtp_rounds : 0.0, res.mtp_steps > n ? res.mtp_ms / (res.mtp_steps - n) : 0.0, res.mtp_steps, res.mtp_prompt_s);
            if (mtp == 1 && res.mtp_rounds)
                fprintf(stderr, "MTP measure (drafts not used): %u rounds, depth 1 accepted %u (%.1f %%), depth 1 and 2 accepted %u (%.1f %%); tokens per round %.3f at depth 1, %.3f at depth 2; "
                        "MTP block %.2f ms per step (%u steps; %.2f s over the prompt positions, in the prompt time)\n",
                        res.mtp_rounds, res.mtp_hit1, 100.0 * res.mtp_hit1 / res.mtp_rounds, res.mtp_hit2, 100.0 * res.mtp_hit2 / res.mtp_rounds,
                        1.0 + (double)res.mtp_hit1 / res.mtp_rounds, 1.0 + (double)(res.mtp_hit1 + res.mtp_hit2) / res.mtp_rounds,
                        res.mtp_ms / (2.0 * (res.n_new > 1u ? res.n_new - 1u : 1u)), res.mtp_steps, res.mtp_prompt_s);
        }
        if (!ok) { fprintf(stderr, "generate failed: %s\n", out ? err : "out of memory"); rc = 1; }
        free(out); free(ids);
    }
    rl_tokenizer_destroy(tk);
    rl_gguf_model_close(&g);
    return rc;
}

static int ids_are(const rl_tokenizer *tk, const char *text, int special, const uint32_t *want, uint32_t n_want) {
    uint32_t got[64];
    char err[128];
    const int32_t n = rl_tokenizer_encode(tk, text, strlen(text), special, got, 64u, err, sizeof(err));
    if (n == (int32_t)n_want && memcmp(got, want, n_want * sizeof(uint32_t)) == 0) return 1;
    fprintf(stderr, "tokenizer selftest: \"%s\" gave", text);
    for (int32_t i = 0; i < n && i < 64; ++i) fprintf(stderr, " %u", got[i]);
    fprintf(stderr, " (%d ids, expected %u)\n", (int)n, n_want);
    return 0;
}
#define IDS(...) (const uint32_t[]){__VA_ARGS__}, (uint32_t)(sizeof((const uint32_t[]){__VA_ARGS__}) / sizeof(uint32_t))

/* The tokenizer and generate on the synthetic model of redlite_native_qwen4_fixture.c (its vocabulary is listed there:
 * 0..4 control tokens, 5 \n, 6 space, 7 a, 8 b, 9 c, 10 e, 11 and 12 the two bytes of U+0301, 13 !, 14 ab, 15 abc,
 * 16 e+0xCC, 17 !+0xCC; merges a b, e 0xCC, ! 0xCC). The expected ids are worked by hand from llama.cpp's
 * unicode_regex_split_custom_qwen35 / _qwen2 and its ignore_merges rule; the real vocabulary is compared with llama.cpp
 * itself by scripts/dev/qwen4_tokenizer_check.sh. */
static int text_selftest(char *summary, size_t cap) {
    static const rl_qwen4_fixture fx = { 256u, 2u, 32u, 40u, 8u, 3u, 256u, 4u, 2u, 64u, 16u, 2u, 32u, 8u, 2u, 4u, 64u, 2u, 4u, 9u, 64u, 4u, 4u, 1u, 1, 1, 0u };
    char path[256] = "", err[512] = "", chat[256];
#define FAIL(...) do { fprintf(stderr, "text selftest failed: " __VA_ARGS__); fprintf(stderr, "\n"); rl_qwen4_fixture_temp_remove(path); return 0; } while (0)
    if (!rl_qwen4_fixture_temp_path(path, sizeof(path))) { path[0] = '\0'; FAIL("cannot create a private temporary directory"); }
    /* what the GGUF chat template renders for one user message with thinking off, generation prompt included */
    if (!rl_tokenizer_qwen4_chat_prompt("Hi", chat, sizeof(chat)) ||
        strcmp(chat, "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>") != 0 ||
        rl_tokenizer_qwen4_chat_prompt("Hi", chat, 16u))   /* a buffer too small is refused */
        FAIL("chat prefix");
    {   /* dev86: the same turn through the server's renderer, and a tool round trip with thinking on (worked from the
         * template; the Jinja comparison is tests/test_native_server_qwen4.py, llama.cpp's ids qwen4_chat_check.py) */
        static const char one[] = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"reasoning_effort\":\"none\"}";
        static const char two[] = "{\"messages\":[{\"role\":\"user\",\"content\":\"Go\"},{\"role\":\"assistant\",\"content\":\" ok \","
            "\"reasoning_content\":\"r\",\"tool_calls\":[{\"id\":\"c\",\"type\":\"function\",\"function\":{\"name\":\"f\","
            "\"arguments\":\"{\\\"x\\\": 1E2}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"c\",\"content\":\"y\"}],"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}]}";
        static const char want_two[] = "<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more "
            "functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"f\", \"description\": \"\", \"parameters\": {}}}\n</tools>\n\n"
            "If you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n"
            "<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
            "<|im_start|>user\nGo<|im_end|>\n<|im_start|>assistant\n<think>r</think>ok<tool_call>\n<function=f>\n<parameter=x>\n"
            "100.0\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\ny\n<|im_end|>\n<|im_start|>assistant\n<think>";
        const char *bodies[2] = {one, two},
            *want[2] = {"<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>", want_two};
        for (int k = 0; k < 2; ++k) {
            rl_chat_request req;
            if (!rl_chat_request_parse(bodies[k], strlen(bodies[k]), &req, err, sizeof(err))) FAIL("chat request %d: %s", k, err);
            char *p = rl_server_prompt(&req, RL_TOOLS_QWEN4);
            rl_chat_request_free(&req);
            const int same = p && strcmp(p, want[k]) == 0;
            if (!same) fprintf(stderr, "rendered: %s\n", p ? p : "(null)");
            free(p);
            if (!same) FAIL("chat request %d renders differently", k);
        }
    }
    rl_gguf_model g;
    if (!rl_qwen4_fixture_write(path, "qwen4exp", &fx, 0u) || !rl_gguf_model_open(path, &g, err, sizeof(err))) FAIL("fixture: %s", err);
    rl_tokenizer *tk = rl_tokenizer_create(&g, err, sizeof(err));
    if (!tk) FAIL("qwen4 tokenizer: %s", err);
    int ok = ids_are(tk, "abc", 1, IDS(15))                                 /* ignore_merges: the word is a token */
          && ids_are(tk, "e\xCC\x81" "a", 1, IDS(16, 12, 7))                /* the mark stays in the letter run: one word, merge e+0xCC */
          && ids_are(tk, "!!\xCC\x81", 1, IDS(13, 13, 11, 12))             /* and leaves the punctuation run: "!!" then the mark */
          && ids_are(tk, "abc ab!\n", 1, IDS(15, 6, 14, 13, 5))
          && ids_are(tk, "<|im_start|>ab<think></think><|im_end|><|endoftext|>", 1, IDS(2, 14, 3, 4, 1, 0))
          && ids_are(tk, "<|im_end|>ab", 0, IDS(10, 14))                    /* no special parsing: plain text, only "e" and "ab" are in this vocabulary */
          && rl_tokenizer_is_eog(tk, 1u) && rl_tokenizer_is_eog(tk, 0u) && !rl_tokenizer_is_eog(tk, 3u) && rl_tokenizer_is_control(tk, 3u);
    char back[32];
    size_t n_back = 0;
    static const uint32_t round[5] = {15, 6, 14, 13, 5};
    for (uint32_t i = 0; ok && i < 5u; ++i) {
        const int32_t n = rl_tokenizer_decode(tk, round[i], back + n_back, sizeof(back) - n_back);
        ok = n > 0;
        n_back += ok ? (size_t)n : 0u;
    }
    ok = ok && n_back == 8u && memcmp(back, "abc ab!\n", 8u) == 0;
    uint32_t n_prompt = 0, *prompt = ok ? encode(tk, "abc ab!", 7u, 0, 1, &n_prompt, err, sizeof(err)) : NULL;
    if (!ok || !prompt) { rl_tokenizer_destroy(tk); rl_gguf_model_close(&g); FAIL("qwen4 tokenizer on the synthetic vocabulary"); }
    /* the same vocabulary read as qwen2: the mark splits the letter run and joins the punctuation run, merges always run */
    memcpy(g.tokenizer_pre, "qwen2", 5u);
    rl_tokenizer *tk2 = rl_tokenizer_create(&g, err, sizeof(err));
    ok = tk2 && ids_are(tk2, "abc", 1, IDS(14, 9)) && ids_are(tk2, "e\xCC\x81" "a", 1, IDS(10, 11, 12, 7)) && ids_are(tk2, "!!\xCC\x81", 1, IDS(13, 17, 12));
    rl_tokenizer_destroy(tk2);
    /* dev88: a word of 64 symbols or more is merged by the heap loop: the same merges, leftmost first */
    {
        char word[81];
        uint32_t want[54];
        for (uint32_t i = 0; i < 80u; ++i) word[i] = i % 2u ? 'b' : 'a';
        word[80] = '\0';
        for (uint32_t i = 0; i < 40u; ++i) want[i] = 14u;
        ok = ok && ids_are(tk, word, 1, want, 40u);
        for (uint32_t i = 0; i < 81u - 1u; ++i) word[i] = i % 3u == 2u ? 'b' : 'a';   /* "aab" x 26 + "aa" */
        for (uint32_t i = 0; i < 54u; ++i) want[i] = i % 2u ? 14u : 7u;
        want[52] = want[53] = 7u;
        ok = ok && ids_are(tk, word, 1, want, 54u);
    }
    memcpy(g.tokenizer_pre, "qwen9", 5u);
    rl_tokenizer *tk9 = rl_tokenizer_create(&g, err, sizeof(err));
    ok = ok && !tk9;
    rl_tokenizer_destroy(tk9);
    memcpy(g.tokenizer_pre, "qwen4", 5u);
    /* generate: the CPU reference twice (the same ids), then the Metal backend where it is built (the same ids again) */
    enum { NEW = 8 };
    uint32_t out_a[NEW], out_b[NEW];
    gen_result ra, rb;
    int gen_ok = ok && generate(path, NULL, 0u, 2, 0, 0u, 0u, tk, prompt, n_prompt, NEW, NULL, out_a, &ra, err, sizeof(err), 0, 1, 0.0f, 0.0f) &&
                 generate(path, NULL, 0u, 2, 0, 0u, 0u, tk, prompt, n_prompt, NEW, NULL, out_b, &rb, err, sizeof(err), 0, 1, 0.0f, 0.0f);
    gen_ok = gen_ok && ra.n_new == rb.n_new && ra.eos == rb.eos && (ra.eos || ra.n_new == NEW) && memcmp(out_a, out_b, ra.n_new * sizeof(uint32_t)) == 0;
    const char *metal_note = "";
#ifdef RL_QWEN4_METAL
    if (gen_ok) {
        gen_ok = generate(path, NULL, 0u, 2, 1, 64u, 0u, tk, prompt, n_prompt, NEW, NULL, out_b, &rb, err, sizeof(err), 0, 1, 0.0f, 0.0f);
        if (gen_ok && (ra.n_new != rb.n_new || ra.eos != rb.eos || memcmp(out_a, out_b, ra.n_new * sizeof(uint32_t)) != 0)) {
            gen_ok = 0; snprintf(err, sizeof(err), "the Metal backend's greedy ids differ from the CPU reference's");
        }
        /* the MTP block measuring beside the trunk: the same ids again, and every round counted */
        gen_ok = gen_ok && generate(path, NULL, 0u, 2, 1, 64u, 3u, tk, prompt, n_prompt, NEW, NULL, out_b, &rb, err, sizeof(err), 1, 1, 0.0f, 0.0f);
        if (gen_ok && (ra.n_new != rb.n_new || memcmp(out_a, out_b, ra.n_new * sizeof(uint32_t)) != 0 || rb.mtp_steps != n_prompt + 2u * (rb.n_new - 1u) ||
                       (rb.n_new >= 3u && rb.mtp_rounds != rb.n_new - 3u))) {
            gen_ok = 0; snprintf(err, sizeof(err), "--mtp-measure changed the greedy ids or miscounted (%u MTP steps, %u rounds)", rb.mtp_steps, rb.mtp_rounds);
        }
        /* speculation: the same ids, the passes and the kept drafts counted */
        for (int depth = 1; depth <= 2; ++depth) {
            gen_ok = gen_ok && generate(path, NULL, 0u, 2, 1, 64u, 0u, tk, prompt, n_prompt, NEW, NULL, out_b, &rb, err, sizeof(err), 2, depth, 0.0f, 0.0f);
            if (gen_ok && (ra.n_new != rb.n_new || memcmp(out_a, out_b, ra.n_new * sizeof(uint32_t)) != 0 || rb.mtp_rounds == 0u || rb.mtp_hit1 > rb.mtp_rounds ||
                           rb.mtp_hit2 > rb.mtp_hit1 || (depth == 1 && rb.mtp_hit2))) {
                gen_ok = 0; snprintf(err, sizeof(err), "--mtp --mtp-depth %d changed the greedy ids or ran no pass (%u passes, %u and %u kept)", depth, rb.mtp_rounds, rb.mtp_hit1, rb.mtp_hit2);
            }
        }
        /* every draft gated (no probability reaches 2): the same ids, single steps only */
        gen_ok = gen_ok && generate(path, NULL, 0u, 2, 1, 64u, 0u, tk, prompt, n_prompt, NEW, NULL, out_b, &rb, err, sizeof(err), 2, 2, 0.0f, 2.0f);
        if (gen_ok && (ra.n_new != rb.n_new || memcmp(out_a, out_b, ra.n_new * sizeof(uint32_t)) != 0 || rb.mtp_rounds != 0u || (rb.n_new > 1u && !rb.mtp_gated))) {
            gen_ok = 0; snprintf(err, sizeof(err), "--mtp-pmin1 changed the greedy ids or let a pass through (%u passes, %u gated)", rb.mtp_rounds, rb.mtp_gated);
        }
        metal_note = ", Metal backend: the same ids, also with the MTP block measuring beside it, speculating at depth 1 and 2 and with every draft gated";
    }
#endif
    free(prompt);
    rl_tokenizer_destroy(tk);
    rl_gguf_model_close(&g);
    if (!ok) FAIL("qwen2 reading of the synthetic vocabulary, or an unknown pre-tokenizer was accepted");
    if (!gen_ok) FAIL("generate on the synthetic model: %s", err);
#undef FAIL
    rl_qwen4_fixture_temp_remove(path);
    snprintf(summary, cap, "synthetic qwen4exp GGUF: qwen4 and qwen2 splits, ignore_merges, special tokens, chat prefix; generate %u prompt + %u new tokens%s, CPU reference twice%s",
             n_prompt, ra.n_new, ra.eos ? " to the end token" : "", metal_note);
    return 1;
}

static int selftest(void) {
    char err[256];
    if (!rl_quant_selftest(err, sizeof(err))) { fprintf(stderr, "quant selftest: %s\n", err); return 1; }
    /* n-gram hash: 3-grams, 2 heads per n-gram. Worked by hand:
     * token 5, previous 7 then 9, multipliers 3, 10, 100: 2-gram 5*3 ^ 7*10 = 15 ^ 70 = 73; 3-gram 73 ^ 900 = 973. */
    rl_qwen4_info in;
    memset(&in, 0, sizeof(in));
    in.ple_ngram = 3; in.ple_per_ngram = 2; in.ple_heads = 4; in.ple_eos_id = 1;
    const uint64_t mult[3] = {3, 10, 100}, off[4] = {0, 1000, 2000, 3000}, vocab[4] = {50, 60, 70, 80};
    uint64_t rows[4];
    int32_t prev[8] = {7, 9, -1, -1, -1, -1, -1, -1};
    rl_qwen4_ple_rows(&in, mult, off, vocab, 5, prev, rows);
    if (rows[0] != 73 % 50 || rows[1] != 1000 + 73 % 60 || rows[2] != 2000 + 973 % 70 || rows[3] != 3000 + 973 % 80) {
        fprintf(stderr, "PLE hash selftest failed: %llu %llu %llu %llu\n", (unsigned long long)rows[0], (unsigned long long)rows[1],
                (unsigned long long)rows[2], (unsigned long long)rows[3]);
        return 1;
    }
    /* an EOS predecessor cuts the window: it and the older slot read as EOS (1): 15 ^ 10 = 5; 5 ^ 100 = 97 */
    prev[0] = 1;
    rl_qwen4_ple_rows(&in, mult, off, vocab, 5, prev, rows);
    /* no predecessor at all reads the same */
    uint64_t rows0[4];
    prev[0] = -1; prev[1] = -1;
    rl_qwen4_ple_rows(&in, mult, off, vocab, 5, prev, rows0);
    if (rows[0] != 5 || rows[2] != 2000 + 97 % 70 || memcmp(rows, rows0, sizeof(rows)) != 0) { fprintf(stderr, "PLE hash EOS cut selftest failed\n"); return 1; }
    {   /* --tokens: a list, what is no id refused, and a file of more ids than the 65536 the array once held (dev87) */
        uint32_t n = 0, *ids = load_tokens("5, 6,\n4294967295,", &n);
        int ok = ids && n == 3u && ids[0] == 5u && ids[1] == 6u && ids[2] == UINT32_MAX;
        free(ids);
        ok = ok && !load_tokens("5,x", &n) && !load_tokens("5,-6", &n) && !load_tokens("5.5", &n) && !load_tokens("4294967296", &n);
        char path[256] = "", arg[260];
        ok = ok && rl_qwen4_fixture_temp_path(path, sizeof(path));
        FILE *f = ok ? fopen(path, "wb") : NULL;
        for (uint32_t i = 0; f && i < 70000u; ++i) fprintf(f, "%u%s", i, i % 16u == 15u ? "\n" : ",");
        ok = f && fclose(f) == 0;
        snprintf(arg, sizeof(arg), "@%s", path);
        ids = ok ? load_tokens(arg, &n) : NULL;
        ok = ids && n == 70000u;
        for (uint32_t i = 0; ok && i < n; ++i) ok = ids[i] == i;
        free(ids);
        if (path[0]) rl_qwen4_fixture_temp_remove(path);
        if (!ok) { fprintf(stderr, "--tokens selftest failed\n"); return 1; }
    }
    char text[512];
    if (!text_selftest(text, sizeof(text))) return 1;
    printf("redlite-qwen4 selftest: OK (IQ4_NL, BF16, n-gram hash; %s)\n", text);
    return 0;
}

#ifdef RL_QWEN4_METAL
static void top5(const float *x, uint32_t n, uint32_t *ids) {
    for (uint32_t r = 0; r < 5u; ++r) {
        uint32_t best = UINT32_MAX;
        for (uint32_t i = 0; i < n; ++i) {
            int taken = 0;
            for (uint32_t j = 0; j < r; ++j) taken |= ids[j] == i;
            if (!taken && (best == UINT32_MAX || x[i] > x[best])) best = i;
        }
        ids[r] = best;
    }
}

/* dev87, --state-from P: the first P ids through the Metal prefill (chunks of 2048), the MTP block over them too with h
 * (then h: the trunk's residual at P - 1, the block's next input). The comparisons then start at P, the reference from a
 * copy of this state (rl_qwen4_metal_to_cpu): they show that the two backends agree from P on, not that the state at P is
 * right, which only another implementation that read the same ids can show (parity --ref with --state-from). */
static int metal_prefix(rl_qwen4 *m, const uint32_t *tokens, uint32_t P, float *h, char *err, size_t cap) {
    const size_t W = (size_t)rl_qwen4_get_info(m)->hc * rl_qwen4_get_info(m)->hidden;
    const uint32_t B = 2048u;
    float *res = h ? (float *)malloc((size_t)(B + 1u) * W * sizeof(float)) : NULL;   /* [0]: the residual before the chunk */
    rl_qwen4_trace *tr = h ? (rl_qwen4_trace *)calloc(B, sizeof(rl_qwen4_trace)) : NULL;
    int ok = !h || (res && tr);
    if (!ok) snprintf(err, cap, "out of memory");
    const double t0 = now_ms();
    if (ok && h) memset(res, 0, W * sizeof(float));
    for (uint32_t i = 0; ok && i < P;) {
        const uint32_t c = P - i < B ? P - i : B;
        for (uint32_t k = 0; h && k < c; ++k) tr[k].residual = res + (size_t)(k + 1u) * W;
        ok = rl_qwen4_metal_prefill(m, tokens + i, c, NULL, tr, err, cap) && (!h || rl_qwen4_metal_mtp_fill(m, res, tokens + i, c, i, err, cap));
        if (ok && h) memcpy(res, res + (size_t)c * W, W * sizeof(float));
        i += c;
    }
    if (ok && h) memcpy(h, res, W * sizeof(float));
    free(res); free(tr);
    if (ok) printf("state from Metal: %u ids in chunks of %u, %.1f s\n", P, B, (now_ms() - t0) / 1000.0);
    return ok;
}

/* The Metal backend against the CPU reference, each with its own state, on the same tokens. The reference follows
 * Metal's experts and blocks where they differ by a near-tie (float32 on the GPU, double on the CPU) and counts it;
 * any other difference of the sets fails. batch != 0: the prompt goes through the batched prefill in chunks of batch
 * tokens (every token's streams, experts and blocks are compared; the logits at each chunk's last token). */
/* metal-parity --verify (dev86): the MTP verify against single Metal steps on real ids. Every token stepped alone gives
 * the reference logits, residuals and state hashes; then the ids go through rl_qwen4_metal_verify depth + 1 at a time,
 * the pass's first `good` ids the true ones and the rest another id (good cycles from depth + 1 down to 1, so with depth
 * 2 a third of the passes keep three rows, a third two and a third one), the others taken back. Every kept row must be
 * bit-identical to the reference, and the state after every pass and take-back must hash as the reference's after the
 * same ids (the DeltaNet states, the n-gram ring and history, the positions; the K/V the later rows read). from: the ids
 * before it go through the prefill once, and both runs start from a mark there. */
static int metal_verify(rl_qwen4 *m, const uint32_t *tokens, uint32_t n, uint32_t cache_mib, uint32_t depth, uint32_t from) {
    const rl_qwen4_info *in = rl_qwen4_get_info(m);
    const size_t V = in->vocab, W = (size_t)in->hc * in->hidden;
    const uint32_t rows = depth + 1u;
    char err[512] = "";
    float *ref = (float *)malloc((size_t)(n - from) * V * sizeof(float)), *ref_h = (float *)malloc((size_t)(n - from) * W * sizeof(float));
    float *lg = (float *)malloc(3u * V * sizeof(float)), *hh = (float *)malloc(3u * W * sizeof(float));
    uint64_t *ref_hash = (uint64_t *)malloc((size_t)(n - from) * sizeof(uint64_t));
    uint32_t passes = 0, backs = 0, singles = 0, bad = 0, rows_cmp = 0, states = 0, kept_n[4] = {0, 0, 0, 0}, first_sparse = UINT32_MAX;
    int rc = 1;
    if (!ref || !ref_h || !lg || !hh || !ref_hash || n - from < 2u || (depth != 1u && depth != 2u)) { fprintf(stderr, "metal-parity --verify needs --tokens (two or more) and --mtp-depth 1 or 2\n"); goto done; }
    if (!rl_qwen4_metal_open(m, cache_mib, err, sizeof(err))) { fprintf(stderr, "Metal open failed: %s\n", err); goto done; }
    rl_qwen4_metal_stats st;
    rl_qwen4_metal_get_stats(m, &st);
    if (!st.verify || (depth == 2u && !st.verify3)) { fprintf(stderr, "the Metal backend runs no MTP verify of depth %u with this cache (GPU-routed decode with the block's experts resident)\n", depth); goto close; }
    if (from && (!metal_prefix(m, tokens, from, NULL, err, sizeof(err)) || !rl_qwen4_metal_mark(m, err, sizeof(err)))) { fprintf(stderr, "prefix: %s\n", err); goto close; }
    for (uint32_t i = from; i < n; ++i) {
        rl_qwen4_trace t;
        memset(&t, 0, sizeof(t)); t.residual = ref_h + (size_t)(i - from) * W;
        if (!rl_qwen4_metal_step(m, tokens[i], ref + (size_t)(i - from) * V, &t, err, sizeof(err))) { fprintf(stderr, "step %u: %s\n", i, err); goto close; }
        ref_hash[i - from] = rl_qwen4_metal_state_hash(m);
    }
    if (!from) rl_qwen4_metal_reset(m);
    else if (!rl_qwen4_metal_rewind(m, err, sizeof(err))) { fprintf(stderr, "rewind: %s\n", err); goto close; }
    double rel;
    for (uint32_t i = from; i < n;) {
        const uint32_t k = n - i < rows ? n - i : rows;   /* the last ids: a shorter pass */
        const uint32_t good = k - passes % k;
        uint32_t toks[3];
        for (uint32_t r = 0; r < k; ++r) toks[r] = r < good ? tokens[i + r] : tokens[i + r] == 0u ? 1u : 0u;
        const int v = k >= 2u ? rl_qwen4_metal_verify(m, toks, k, lg, hh, err, sizeof(err)) : -1;
        if (v == 0) { fprintf(stderr, "pass at %u: %s\n", i, err); goto close; }
        if (v < 0) {
            rl_qwen4_trace t;
            memset(&t, 0, sizeof(t)); t.residual = hh;
            if (!rl_qwen4_metal_step(m, tokens[i], lg, &t, err, sizeof(err))) { fprintf(stderr, "step %u: %s\n", i, err); goto close; }
            if (memcmp(lg, ref + (size_t)(i - from) * V, V * sizeof(float)) != 0 || memcmp(hh, ref_h + (size_t)(i - from) * W, W * sizeof(float)) != 0) {
                printf("  step %u after the passes: DIFFERENT\n", i); bad++;
            }
            singles++; i++;
            continue;
        }
        passes++;
        if ((i + k) / in->kpool > in->idx_top_k / in->kpool && first_sparse == UINT32_MAX) first_sparse = i;
        for (uint32_t r = 0; r < good; ++r, ++rows_cmp)
            if (memcmp(lg + r * V, ref + (size_t)(i - from + r) * V, V * sizeof(float)) != 0 || memcmp(hh + r * W, ref_h + (size_t)(i - from + r) * W, W * sizeof(float)) != 0) {
                printf("  pass at %u, row %u: DIFFERENT (logits max abs %.3e)\n", i, r, max_diff(lg + r * V, ref + (size_t)(i - from + r) * V, V, &rel)); bad++;
            }
        if (good < k) {
            if (!rl_qwen4_metal_take_back(m, k - good, err, sizeof(err))) { fprintf(stderr, "take-back at %u: %s\n", i, err); goto close; }
            backs++;
        }
        kept_n[good]++;
        states++;
        if (rl_qwen4_metal_state_hash(m) != ref_hash[i - from + good - 1u]) { printf("  state after the pass at %u (%u of %u rows kept): DIFFERENT\n", i, good, k); bad++; }
        i += good;
    }
    char sparse[64] = "none past the indexer's top-k";
    if (first_sparse != UINT32_MAX) snprintf(sparse, sizeof(sparse), "past the indexer's top-k from position %u", first_sparse);
    printf("MTP verify, depth %u, vs single Metal steps (%u ids from position %u, expert cache %u MiB): %s: %u passes of up to %u rows (%s), "
           "three rows kept in %u, two in %u, one in %u (%u take-backs), %u single steps; %u rows and %u states compared, %u not bit-identical\n",
           depth, n - from, from, cache_mib, bad || !passes ? "FAILED" : "OK", passes, rows, sparse, kept_n[3], kept_n[2], kept_n[1],
           backs, singles, rows_cmp, states, bad);
    rc = bad || !passes ? 1 : 0;
close:
    rl_qwen4_metal_close(m);
done:
    free(ref); free(ref_h); free(lg); free(hh); free(ref_hash);
    return rc;
}

static int metal_parity(rl_qwen4 *m, const uint32_t *tokens, uint32_t n_tokens, uint32_t max_new, uint32_t cache_mib, uint32_t batch, int mtp, uint32_t from) {
    const rl_qwen4_info *in = rl_qwen4_get_info(m);
    char err[512] = "";
    const size_t W = (size_t)in->hc * in->hidden, n_route = (size_t)in->n_layer * in->top_k;
    const uint32_t n_top = in->idx_top_k / in->kpool, total = n_tokens + max_new, B = batch ? batch : 1u;
    const size_t n_sel = (size_t)in->n_attention * n_top;
    float *lay_c = (float *)malloc((size_t)in->n_layer * W * sizeof(float)), *lay_m = (float *)malloc((size_t)B * in->n_layer * W * sizeof(float));
    float *fin_c = (float *)malloc((size_t)in->hidden * sizeof(float)), *fin_m = (float *)malloc((size_t)in->hidden * sizeof(float));
    float *log_c = (float *)malloc((size_t)in->vocab * sizeof(float)), *log_m = (float *)malloc((size_t)in->vocab * sizeof(float));
    uint32_t *ids_m = (uint32_t *)malloc((size_t)B * n_route * sizeof(uint32_t));
    int32_t *sel_m = (int32_t *)malloc((size_t)B * n_sel * sizeof(int32_t));
    rl_qwen4_trace *tr = (rl_qwen4_trace *)calloc(B, sizeof(rl_qwen4_trace));   /* Metal: one per token of a prefill chunk */
    double *layer_worst = (double *)calloc(in->n_layer, sizeof(double));
    /* --mtp: the MTP block on both backends at every position, each from its own trunk residual (decode only) */
    float *res_c = (float *)calloc(W, sizeof(float)), *res_m = (float *)calloc(W, sizeof(float)), *hp_c = (float *)calloc(W, sizeof(float));
    float *hp_m = (float *)calloc(W, sizeof(float)), *ho_c = (float *)malloc(W * sizeof(float)), *ho_m = (float *)malloc(W * sizeof(float));
    float *mlog_c = (float *)malloc((size_t)in->vocab * sizeof(float)), *mlog_m = (float *)malloc((size_t)in->vocab * sizeof(float));
    uint32_t mids_m[RL_QWEN4_MAX_TOPK], mids_c[RL_QWEN4_MAX_TOPK], mtp_argmax_fail = 0, mtp_ties = 0, mtp_mismatches = 0, mtp_agree = 0, mtp_n = 0;
    double mtp_worst_logit = 0.0, mtp_worst_res = 0.0;
    if (!lay_c || !lay_m || !fin_c || !fin_m || !log_c || !log_m || !ids_m || !sel_m || !tr || !layer_worst || !n_tokens ||
        !res_c || !res_m || !hp_c || !hp_m || !ho_c || !ho_m || !mlog_c || !mlog_m) {
        fprintf(stderr, "metal-parity needs --tokens\n"); return 2;
    }
    if (mtp && (batch || !in->has_mtp)) { fprintf(stderr, "metal-parity --mtp needs a model with the MTP block and no --batch\n"); return 2; }
    const double open0 = now_ms();
    if (!rl_qwen4_metal_open(m, cache_mib, err, sizeof(err))) { fprintf(stderr, "Metal open failed: %s\n", err); return 1; }
    printf("Metal backend open in %.0f ms (expert cache %u MiB)\n", now_ms() - open0, cache_mib);
    if (mtp) {
        rl_qwen4_metal_stats st;
        rl_qwen4_metal_get_stats(m, &st);
        if (!st.mtp) { fprintf(stderr, "the Metal backend runs no MTP block with this cache (GPU routing needs the block's experts resident too)\n"); rl_qwen4_metal_close(m); return 1; }
    }
    if (from) {   /* both from Metal's state at `from`, the MTP block from the same residual */
        if (!metal_prefix(m, tokens, from, mtp ? hp_m : NULL, err, sizeof(err)) || !rl_qwen4_metal_to_cpu(m, err, sizeof(err))) {
            fprintf(stderr, "state from Metal at %u: %s\n", from, err); rl_qwen4_metal_close(m); return 1;
        }
        memcpy(hp_c, hp_m, W * sizeof(float));
    }
    uint32_t ties = 0, mismatches = 0, sel_ties = 0, sel_mismatches = 0, argmax_fail = 0, next = 0, done = 0;
    double worst_logit = 0.0, worst_layer_rel = 0.0, ms_m = 0.0, ms_c = 0.0, kl_worst = 0.0, kl_sum = 0.0;
    uint32_t kl_n = 0;
    uint64_t bytes_before = 0, bytes_last = 0;
    uint32_t chunk_end = 0;
    double chunk_ms = 0.0;
    int rc = 0;
    for (uint32_t i = from; i < total; ++i) {
        const uint32_t tok = i < n_tokens ? tokens[i] : next;
        const int pre = batch && i < n_tokens;   /* this token came through a prefill chunk */
        const uint32_t slot = pre ? (i - from) % batch : 0u;
        rl_qwen4_trace tc;
        rl_qwen4_metal_stats st;
        memset(&tc, 0, sizeof(tc));
        if (!pre || slot == 0u) {   /* a Metal step, or the next prefill chunk */
            const uint32_t c = pre ? (n_tokens - i < batch ? n_tokens - i : batch) : 1u;
            for (uint32_t k = 0; k < c; ++k) {
                memset(&tr[k], 0, sizeof(tr[k]));
                tr[k].layers = lay_m + (size_t)k * in->n_layer * W; tr[k].router_ids = ids_m + (size_t)k * n_route; tr[k].sel_out = sel_m + (size_t)k * n_sel;
            }
            tr[c - 1u].final_norm = fin_m;
            if (mtp) tr[c - 1u].residual = res_m;
            const double t0 = now_ms();
            const int mok = pre ? rl_qwen4_metal_prefill(m, tokens + i, c, log_m, tr, err, sizeof(err)) : rl_qwen4_metal_step(m, tok, log_m, tr, err, sizeof(err));
            if (!mok) { fprintf(stderr, "Metal %s %u failed: %s\n", pre ? "prefill from token" : "step", i, err); rc = 1; break; }
            chunk_ms = (now_ms() - t0) / c;
            chunk_end = i + c - 1u;
            rl_qwen4_metal_get_stats(m, &st);
            bytes_last = st.ssd_bytes - bytes_before; bytes_before = st.ssd_bytes;
        }
        const int has_logits = i == chunk_end;
        const float *lay_t = lay_m + (size_t)slot * in->n_layer * W;
        tc.layers = lay_c; tc.final_norm = fin_c; tc.residual = mtp ? res_c : NULL;
        tc.router_ref = (const int32_t *)ids_m + (size_t)slot * n_route; tc.router_tie_rel = Q4_ROUTER_TIE_REL;
        tc.sel_ref = sel_m + (size_t)slot * n_sel; tc.sel_tie_rel = 5e-4f;
        const double t1 = now_ms();
        if (!rl_qwen4_cpu_step(m, tok, log_c, &tc, err, sizeof(err))) { fprintf(stderr, "CPU step %u failed: %s\n", i, err); rc = 1; break; }
        const double t2 = now_ms();
        if (i > from) { ms_m += chunk_ms; ms_c += t2 - t1; }   /* the first token pays the first expert loads and page faults */
        ties += tc.router_ties; mismatches += tc.router_mismatches; sel_ties += tc.sel_ties; sel_mismatches += tc.sel_mismatches;
        double rel = 0.0, layer_rel = 0.0, final_rel = 0.0, logit_rel = 0.0;
        uint32_t layer_at = 0;
        for (uint32_t l = 0; l < in->n_layer; ++l) {
            max_diff(lay_t + (size_t)l * W, lay_c + (size_t)l * W, W, &rel);
            if (rel > layer_worst[l]) layer_worst[l] = rel;
            if (rel > layer_rel) { layer_rel = rel; layer_at = l; }
        }
        if (!has_logits) {   /* inside a prefill chunk: no logits of its own */
            printf("token[%u]=%u attended %u | prefill chunk, no logits | layers worst rel %.2e at %u | CPU %.0f ms\n", i, tok, tr[slot].attended, layer_rel, layer_at, t2 - t1);
            if (tc.router_ties || tc.router_mismatches) printf("  router near-ties (the reference follows Metal) %u, expert set mismatches %u (largest gap %.2e)\n", tc.router_ties, tc.router_mismatches, (double)tc.router_gap);
            if (tc.sel_ties || tc.sel_mismatches) printf("  block choice near-ties (the reference follows Metal) %u, block set mismatches %u (largest gap %.2e of the best score)\n", tc.sel_ties, tc.sel_mismatches, (double)tc.sel_gap);
            if (layer_rel > worst_layer_rel) worst_layer_rel = layer_rel;
            done++;
            continue;
        }
        max_diff(fin_m, fin_c, in->hidden, &final_rel);
        const double d_logit = max_diff(log_m, log_c, in->vocab, &logit_rel);
        const uint32_t a = rl_argmax(log_m, in->vocab), b = rl_argmax(log_c, in->vocab);
        const double kl = kl_div(log_c, log_m, in->vocab);
        if (kl > kl_worst) kl_worst = kl;
        kl_sum += kl; kl_n++;
        printf("token[%u]=%u attended %u | argmax Metal %u, CPU %u %s | layers worst rel %.2e at %u | final rel %.2e | logits max abs %.3e | Metal %.1f ms%s, CPU %.0f ms | expert bytes read %llu\n",
               i, tok, tr[slot].attended, a, b, a == b ? "same" : "DIFFERENT", layer_rel, layer_at, final_rel, d_logit, chunk_ms, pre ? " (chunk / tokens)" : "", t2 - t1,
               (unsigned long long)bytes_last);
        if (tc.router_ties || tc.router_mismatches) printf("  router near-ties (the reference follows Metal) %u, expert set mismatches %u (largest gap %.2e)\n", tc.router_ties, tc.router_mismatches, (double)tc.router_gap);
        if (tc.sel_ties || tc.sel_mismatches) printf("  block choice near-ties (the reference follows Metal) %u, block set mismatches %u (largest gap %.2e of the best score)\n", tc.sel_ties, tc.sel_mismatches, (double)tc.sel_gap);
        if (d_logit > worst_logit) worst_logit = d_logit;
        if (layer_rel > worst_layer_rel) worst_layer_rel = layer_rel;
        argmax_fail += a != b;
        if (mtp) {   /* the block at position i: (h_{i-1}, x_i) on both backends, the reference following Metal's experts on a near-tie */
            rl_qwen4_trace mm, mc;
            memset(&mm, 0, sizeof(mm)); memset(&mc, 0, sizeof(mc));
            mm.router_ids = mids_m;
            mc.router_ids = mids_c; mc.router_ref = (const int32_t *)mids_m; mc.router_tie_rel = Q4_ROUTER_TIE_REL;
            if (!rl_qwen4_metal_mtp_step(m, hp_m, tok, i, mlog_m, ho_m, &mm, err, sizeof(err)) ||
                !rl_qwen4_cpu_mtp_step(m, hp_c, tok, i, mlog_c, ho_c, &mc, err, sizeof(err))) { fprintf(stderr, "MTP step %u failed: %s\n", i, err); rc = 1; break; }
            double mrel = 0.0, hrel = 0.0;
            const double md = max_diff(mlog_m, mlog_c, in->vocab, &mrel);
            max_diff(ho_m, ho_c, W, &hrel);
            const uint32_t ma = rl_argmax(mlog_m, in->vocab), mb = rl_argmax(mlog_c, in->vocab);
            printf("  mtp[%u] argmax Metal %u, CPU %u %s | trunk argmax %u | logits max abs %.3e | residual rel %.2e%s\n", i, ma, mb, ma == mb ? "same" : "DIFFERENT",
                   a, md, hrel, mc.router_mismatches ? " | EXPERT SET MISMATCH" : mc.router_ties ? " | router near-tie" : "");
            mtp_argmax_fail += ma != mb; mtp_ties += mc.router_ties; mtp_mismatches += mc.router_mismatches; mtp_agree += ma == a; mtp_n++;
            if (md > mtp_worst_logit) mtp_worst_logit = md;
            if (hrel > mtp_worst_res) mtp_worst_res = hrel;
            memcpy(hp_m, res_m, W * sizeof(float)); memcpy(hp_c, res_c, W * sizeof(float));
        }
        next = a;
        done++;
    }
    if (!rc && done) {
        rl_qwen4_metal_stats st;
        uint32_t tm5[5], tc5[5];
        rl_qwen4_metal_get_stats(m, &st);
        printf("worst relative error of the streams after each layer:");
        for (uint32_t l = 0; l < in->n_layer; ++l) printf("%s%c%u %.1e", l % 8u ? "  " : "\n  ", in->recurrent[l] ? 'R' : 'A', l, layer_worst[l]);
        top5(log_m, in->vocab, tm5); top5(log_c, in->vocab, tc5);
        printf("\ntop-5 of the last token, Metal:");
        for (int r = 0; r < 5; ++r) printf(" %u (%.4f)", tm5[r], (double)log_m[tm5[r]]);
        printf("\ntop-5 of the last token, CPU  :");
        for (int r = 0; r < 5; ++r) printf(" %u (%.4f)", tc5[r], (double)log_c[tc5[r]]);
        printf("\nexpert cache: %u of %u slots resident, %llu loads, %llu bytes read in all, %llu in the last token; %u dense tensors as float32 copies (%.1f MiB)\n",
               st.resident_slots, st.slot_capacity, (unsigned long long)st.expert_loads, (unsigned long long)st.ssd_bytes, (unsigned long long)bytes_last,
               st.f32_copy_tensors, (double)st.f32_copy_bytes / 1048576.0);
        if (done > 1u) printf("ms per token after the first: Metal %.1f (with the per-layer trace copies: %llu GPU syncs over %llu tokens), CPU reference %.0f. Elapsed times of a parity run are not a benchmark.\n",
                              ms_m / (done - 1u), (unsigned long long)st.gpu_syncs, (unsigned long long)st.tokens, ms_c / (done - 1u));
        int ok = argmax_fail == 0 && mismatches == 0 && sel_mismatches == 0 && worst_logit < 0.05 && worst_layer_rel < 0.01;
        if (mtp) {
            const int mok = mtp_argmax_fail == 0 && mtp_mismatches == 0 && mtp_worst_logit < 0.05 && mtp_worst_res < 0.01;
            printf("metal-parity MTP: %s (%u positions, argmax mismatches %u, worst logit abs %.3e, worst residual rel %.2e, router near-ties %u, expert set mismatches %u; MTP argmax = trunk argmax %u of %u, %llu MTP steps)\n",
                   mok ? "OK" : "FAILED", mtp_n, mtp_argmax_fail, mtp_worst_logit, mtp_worst_res, mtp_ties, mtp_mismatches, mtp_agree, mtp_n, (unsigned long long)st.mtp_steps);
            ok = ok && mok;
        }
        printf("metal-parity: %s (%u tokens, argmax mismatches %u, worst logit abs %.3e, worst layer rel %.2e, router near-ties %u, expert set mismatches %u, block near-ties %u, block set mismatches %u, KL worst %.2e mean %.2e)\n",
               ok ? "OK" : "FAILED", done, argmax_fail, worst_logit, worst_layer_rel, ties, mismatches, sel_ties, sel_mismatches, kl_worst, kl_n ? kl_sum / kl_n : 0.0);
        rc = ok ? 0 : 1;
    }
    rl_qwen4_metal_close(m);
    free(lay_c); free(lay_m); free(fin_c); free(fin_m); free(log_c); free(log_m); free(ids_m); free(sel_m); free(tr); free(layer_worst);
    free(res_c); free(res_m); free(hp_c); free(hp_m); free(ho_c); free(ho_m); free(mlog_c); free(mlog_m);
    return rc;
}
#endif

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "selftest") == 0) return selftest();
    if (argc < 3) {
        fprintf(stderr, "usage: redlite-qwen4 audit|parity|greedy MODEL [--tokens IDS] [--ref DUMP] [--ref-from N] [--state-from P] [--router-ref FILE] [--sel-ref FILE] [--mtp-ref DUMP [--mtp-eh-ref]] [--max-tokens N] [--context N] [--threads N] [--ple FILE]\n"
                        "       redlite-qwen4 tokenize MODEL --text TEXT | --file FILE [--no-special] [--chat] | --chat-json FILE\n"
                        "       redlite-qwen4 generate MODEL --prompt TEXT [--chat] [--metal [--kv f32|f16] [--batch N] [--mtp [--mtp-depth 2 [--mtp-pmin P]] [--mtp-pmin1 P] | --mtp-measure]] [--max-tokens N] [--cache-mib N] [--context N] [--threads N] [--ple FILE]\n"
                        "       redlite-qwen4 metal-parity MODEL --tokens IDS [--state-from P] [--batch N | --mtp | --verify [--mtp-depth 2]] [--kv f32|f16] [--max-tokens N] [--cache-mib N] [--context N] [--threads N] [--ple FILE]\n"
                        "       redlite-qwen4 selftest\n");
        return 2;
    }
    const char *cmd = argv[1], *path = argv[2];
    const char *kv = arg_value(argc, argv, "--kv", NULL);   /* dev87: the Metal backend's K/V type; the CPU reference stays float32 */
    if (kv && strcmp(kv, "f16") != 0 && strcmp(kv, "f32") != 0) { fprintf(stderr, "--kv is f32 or f16\n"); return 2; }
    if (kv) setenv("RL_QWEN4_KV_F16", strcmp(kv, "f16") == 0 ? "1" : "0", 1);
    if (strcmp(cmd, "tokenize") == 0 || strcmp(cmd, "generate") == 0) return text_command(argc, argv);
    char err[512] = "";
    uint32_t n_tokens = 0, *tokens = load_tokens(arg_value(argc, argv, "--tokens", ""), &n_tokens);
    if (!tokens) return 2;
    const uint32_t max_new = (uint32_t)strtoul(arg_value(argc, argv, "--max-tokens", "0"), NULL, 10);
    const uint32_t from = (uint32_t)strtoul(arg_value(argc, argv, "--state-from", "0"), NULL, 10);
    if (from && from >= n_tokens) { fprintf(stderr, "--state-from %u: there are %u ids\n", from, n_tokens); free(tokens); return 2; }
    uint32_t context = (uint32_t)strtoul(arg_value(argc, argv, "--context", "0"), NULL, 10);
    if (!context) context = n_tokens + max_new > 64u ? n_tokens + max_new : 64u;
    rl_qwen4 *m = NULL;
    if (!rl_qwen4_open(path, arg_value(argc, argv, "--ple", NULL), context, atoi(arg_value(argc, argv, "--threads", "0")), &m, err, sizeof(err))) {
        fprintf(stderr, "open failed: %s\n", err); free(tokens); return 1;
    }
    const rl_qwen4_info *in = rl_qwen4_get_info(m);
    int rc = 0;
    if (strcmp(cmd, "audit") == 0) {
        rl_qwen4_print_audit(m, stdout);
#ifdef RL_QWEN4_METAL
        uint64_t copy = 0;
        if (rl_qwen4_metal_check(m, &copy, err, sizeof(err))) printf("Metal open check (no GPU): OK, float32 copies %.2f MiB\n", (double)copy / 1048576.0);
        else { printf("Metal open check (no GPU): FAILS: %s\n", err); rc = 1; }
#endif
    } else if (strcmp(cmd, "greedy") == 0) {
        float *logits = (float *)malloc((size_t)in->vocab * sizeof(float));
        if (!logits || !n_tokens) { fprintf(stderr, "greedy needs --tokens\n"); rc = 2; }
        uint32_t next = 0;
        for (uint32_t i = 0; !rc && i < n_tokens + max_new; ++i) {
            const uint32_t tok = i < n_tokens ? tokens[i] : next;
            if (!rl_qwen4_cpu_step(m, tok, logits, NULL, err, sizeof(err))) { fprintf(stderr, "step %u failed: %s\n", i, err); rc = 1; break; }
            next = rl_argmax(logits, in->vocab);
            if (i + 1u == n_tokens) printf("generated:");
            if (i + 1u >= n_tokens && i + 1u < n_tokens + max_new) { printf(" %u", next); fflush(stdout); }
        }
        printf("\n");
        free(logits);
    } else if (strcmp(cmd, "metal-parity") == 0) {
#ifdef RL_QWEN4_METAL
        if (has_flag(argc, argv, "--verify")) rc = metal_verify(m, tokens, n_tokens, (uint32_t)strtoul(arg_value(argc, argv, "--cache-mib", "4096"), NULL, 10),
                                                                (uint32_t)strtoul(arg_value(argc, argv, "--mtp-depth", "1"), NULL, 10), from);
        else rc = metal_parity(m, tokens, n_tokens, max_new, (uint32_t)strtoul(arg_value(argc, argv, "--cache-mib", "4096"), NULL, 10),
                               (uint32_t)strtoul(arg_value(argc, argv, "--batch", "0"), NULL, 10), has_flag(argc, argv, "--mtp"), from);
#else
        fprintf(stderr, "this redlite-qwen4 was built without the Metal backend (macOS only)\n"); rc = 2;
#endif
    } else if (strcmp(cmd, "parity") == 0) {
        const char *ref_path = arg_value(argc, argv, "--ref", NULL);
        FILE *ref = ref_path ? fopen(ref_path, "rb") : NULL;
        const size_t W = (size_t)in->hc * in->hidden, per_token = (size_t)in->hidden * 2u + (size_t)in->n_layer * W + in->vocab;
        float *mine = (float *)malloc(per_token * sizeof(float)), *theirs = (float *)malloc(per_token * sizeof(float));
        if (!ref || !mine || !theirs || !n_tokens) { fprintf(stderr, "parity needs --tokens and a readable --ref\n"); rc = 2; }
        rl_qwen4_trace trace;
        const char *router_path = arg_value(argc, argv, "--router-ref", NULL);
        FILE *router_ref = router_path ? fopen(router_path, "rb") : NULL;
        const size_t n_route = (size_t)in->n_layer * in->top_k;
        int32_t *route = (int32_t *)malloc(n_route * sizeof(int32_t));
        uint32_t ties = 0, mismatches = 0, sel_ties = 0, sel_mismatches = 0, sel_checked = 0;
        const char *sel_path = arg_value(argc, argv, "--sel-ref", NULL);
        FILE *sel_ref = sel_path ? fopen(sel_path, "rb") : NULL;
        const uint32_t n_top = in->idx_top_k / in->kpool;
        int32_t *sel = (int32_t *)malloc((size_t)in->n_attention * n_top * sizeof(int32_t));
        if (sel_path && !sel_ref) { fprintf(stderr, "cannot read %s\n", sel_path); rc = 2; }
        if (router_path && !router_ref) { fprintf(stderr, "cannot read %s\n", router_path); rc = 2; }
        double worst_logit = 0.0, worst_layer_rel = 0.0, worst_kl = 0.0, sum_kl = 0.0;
        uint32_t argmax_fail = 0, compared = 0;
        const uint32_t ref_from = (uint32_t)strtoul(arg_value(argc, argv, "--ref-from", from ? arg_value(argc, argv, "--state-from", "0") : "0"), NULL, 10);
        if (from && !rc) {   /* dev87: the reference from Metal's state; the oracle's router and block files then start there too (its --prefix-batch) */
#ifdef RL_QWEN4_METAL
            if (ref_from < from || arg_value(argc, argv, "--mtp-ref", NULL)) { fprintf(stderr, "--state-from: the dump must start at it or later, and --mtp-ref is not read\n"); rc = 2; }
            else if (!rl_qwen4_metal_open(m, (uint32_t)strtoul(arg_value(argc, argv, "--cache-mib", "4096"), NULL, 10), err, sizeof(err)) ||
                     !metal_prefix(m, tokens, from, NULL, err, sizeof(err)) || !rl_qwen4_metal_to_cpu(m, err, sizeof(err))) { fprintf(stderr, "state from Metal at %u: %s\n", from, err); rc = 1; }
            rl_qwen4_metal_close(m);
#else
            fprintf(stderr, "--state-from needs the Metal backend (macOS)\n"); rc = 2;
#endif
        }
        /* dev86: the MTP block, fed (h_{i-1}, x_i) at position i as llama.cpp's draft-mtp driver feeds it */
        const char *mtp_path = arg_value(argc, argv, "--mtp-ref", NULL);
        FILE *mtp_ref = mtp_path ? fopen(mtp_path, "rb") : NULL;
        const size_t mtp_per = (size_t)in->vocab + 2u * W + in->top_k;   /* logits, residual, eh_proj output, int32 expert ids */
        const int mtp_eh_follow = has_flag(argc, argv, "--mtp-eh-ref");
        int32_t mtp_route[RL_QWEN4_MAX_TOPK];
        uint32_t mtp_ids[RL_QWEN4_MAX_TOPK];
        float *h_prev = mtp_path ? (float *)calloc(W, sizeof(float)) : NULL, *h_cur = mtp_path ? (float *)malloc(W * sizeof(float)) : NULL;
        float *mtp_mine = mtp_path ? (float *)malloc(mtp_per * sizeof(float)) : NULL, *mtp_theirs = mtp_path ? (float *)malloc(mtp_per * sizeof(float)) : NULL;
        if (mtp_path && (!mtp_ref || !h_prev || !h_cur || !mtp_mine || !mtp_theirs || !in->has_mtp)) { fprintf(stderr, "--mtp-ref needs a readable dump and a model with the MTP block\n"); rc = 2; }
        double mtp_worst_logit = 0.0, mtp_worst_res = 0.0, mtp_worst_eh = 0.0;
        uint32_t mtp_argmax_fail = 0, mtp_agree_mine = 0, mtp_agree_theirs = 0, mtp_ties = 0, mtp_mismatches = 0;
        for (uint32_t i = from; !rc && i < n_tokens; ++i) {
            memset(&trace, 0, sizeof(trace));
            trace.embed = mine; trace.layers = mine + in->hidden; trace.final_norm = trace.layers + (size_t)in->n_layer * W;
            trace.residual = h_cur;
            float *logits = trace.final_norm + in->hidden;
            if (router_ref && route) {
                if (fread(route, sizeof(int32_t), n_route, router_ref) != n_route) { fprintf(stderr, "the router file ends before token %u\n", i); rc = 1; break; }
                trace.router_ref = route; trace.router_tie_rel = Q4_ROUTER_TIE_REL;
            }
            if (sel_ref && sel && !rc) {   /* one record per attention layer: count, then the kept blocks; fewer than n_top = everything is attended */
                for (uint32_t a = 0; a < in->n_attention && !rc; ++a) {
                    int32_t count = 0, skip = 0;
                    if (fread(&count, sizeof(count), 1u, sel_ref) != 1u || count < 0) { fprintf(stderr, "the selection file ends before token %u\n", i); rc = 1; break; }
                    sel[(size_t)a * n_top] = -1;
                    if ((uint32_t)count == n_top && (i + 1u) / in->kpool > n_top) { rc = fread(sel + (size_t)a * n_top, sizeof(int32_t), n_top, sel_ref) == n_top ? 0 : 1; sel_checked++; }
                    else for (int32_t j = 0; j < count && !rc; ++j) rc = fread(&skip, sizeof(skip), 1u, sel_ref) == 1u ? 0 : 1;
                }
                if (rc) break;
                trace.sel_ref = sel; trace.sel_tie_rel = 5e-4f;   /* measured: up to 1.1e-4 after 2200 tokens of float32-vs-double drift (docs/REDLITE_DEV86_QWEN4_PLAN.md) */
            }
            if (!rl_qwen4_cpu_step(m, tokens[i], logits, &trace, err, sizeof(err))) { fprintf(stderr, "step %u failed: %s\n", i, err); rc = 1; break; }
            ties += trace.router_ties; mismatches += trace.router_mismatches;
            sel_ties += trace.sel_ties; sel_mismatches += trace.sel_mismatches;
            if (trace.sel_ties || trace.sel_mismatches) printf("token[%u]: selection near-ties following llama.cpp %u, block set mismatches %u (largest gap %.2e of the best score, %.2e of the boundary score)\n", i, trace.sel_ties, trace.sel_mismatches, (double)trace.sel_gap, (double)trace.sel_gap_boundary);
            if (trace.router_ties || trace.router_mismatches) printf("token[%u]: router near-ties following llama.cpp %u, expert set mismatches %u (largest gap %.2e)\n", i, trace.router_ties, trace.router_mismatches, (double)trace.router_gap);
            if (mtp_ref) {   /* the dump starts at ref_from: earlier positions run without a reference */
                const int have = i >= ref_from;
                if (have && fread(mtp_theirs, sizeof(float), mtp_per, mtp_ref) != mtp_per) { fprintf(stderr, "the MTP dump ends before token %u\n", i); rc = 1; break; }
                rl_qwen4_trace mt;
                memset(&mt, 0, sizeof(mt));
                mt.mtp_eh = mtp_mine + in->vocab + W;
                mt.router_ids = mtp_ids;
                if (have) {
                    memcpy(mtp_route, mtp_theirs + in->vocab + 2u * W, in->top_k * sizeof(int32_t));
                    mt.router_ref = mtp_route; mt.router_tie_rel = Q4_ROUTER_TIE_REL;
                    if (mtp_eh_follow) mt.mtp_eh_ref = mtp_theirs + in->vocab + W;
                }
                if (!rl_qwen4_cpu_mtp_step(m, h_prev, tokens[i], i, mtp_mine, mtp_mine + in->vocab, &mt, err, sizeof(err))) { fprintf(stderr, "MTP step %u failed: %s\n", i, err); rc = 1; break; }
                memcpy(h_prev, h_cur, W * sizeof(float));
                mtp_ties += mt.router_ties; mtp_mismatches += mt.router_mismatches;
                if (have) {
                    double lrel = 0.0, rrel = 0.0, erel = 0.0;
                    const double dl = max_diff(mtp_mine, mtp_theirs, in->vocab, &lrel);
                    max_diff(mtp_mine + in->vocab, mtp_theirs + in->vocab, W, &rrel);
                    max_diff(mtp_mine + in->vocab + W, mtp_theirs + in->vocab + W, W, &erel);
                    if (erel > mtp_worst_eh) mtp_worst_eh = erel;
                    const uint32_t a = rl_argmax(mtp_mine, in->vocab), b = rl_argmax(mtp_theirs, in->vocab);
                    /* the draft for x_{i+1}, against the trunk's own prediction of it (the logits of step i) */
                    const uint32_t trunk_a = rl_argmax(trace.final_norm + in->hidden, in->vocab);
                    mtp_agree_mine += a == trunk_a;
                    mtp_agree_theirs += b == trunk_a;
                    printf("mtp[%u] argmax %u (llama.cpp %u) %s | trunk argmax %u | logits max abs %.3e rel %.2e | residual rel %.2e | eh_proj rel %.2e%s\n",
                           i, a, b, a == b ? "same" : "DIFFERENT", trunk_a, dl, lrel, rrel, erel,
                           mt.router_mismatches ? " | EXPERT SET MISMATCH" : mt.router_ties ? " | expert near-tie (follows llama.cpp)" : "");
                    if (dl > mtp_worst_logit) mtp_worst_logit = dl;
                    if (rrel > mtp_worst_res) mtp_worst_res = rrel;
                    mtp_argmax_fail += a != b;
                }
            }
            if (i < ref_from) continue;
            compared++;
            if (fread(theirs, sizeof(float), per_token, ref) != per_token) { fprintf(stderr, "the dump ends before token %u\n", i); rc = 1; break; }
            const float *t_layers = theirs + in->hidden, *t_final = t_layers + (size_t)in->n_layer * W, *t_logits = t_final + in->hidden;
            double rel = 0.0, layer_rel = 0.0;
            uint32_t layer_at = 0, first_bad = UINT32_MAX;
            const double d_embed = max_diff(mine, theirs, in->hidden, &rel);
            for (uint32_t l = 0; l < in->n_layer; ++l) {
                max_diff(trace.layers + (size_t)l * W, t_layers + (size_t)l * W, W, &rel);
                if (rel > layer_rel) { layer_rel = rel; layer_at = l; }
                if (rel > 1e-3 && first_bad == UINT32_MAX) first_bad = l;
            }
            double final_rel = 0.0, logit_rel = 0.0;
            max_diff(trace.final_norm, t_final, in->hidden, &final_rel);
            const double d_logit = max_diff(logits, t_logits, in->vocab, &logit_rel);
            const uint32_t a = rl_argmax(logits, in->vocab), b = rl_argmax(t_logits, in->vocab);
            const double kl = kl_div(t_logits, logits, in->vocab);
            if (kl > worst_kl) worst_kl = kl;
            sum_kl += kl;
            printf("token[%u]=%u attended %u | argmax %u (llama.cpp %u) %s | embed %.2e | layers worst rel %.2e at %u | final rel %.2e | logits max abs %.3e | KL %.2e | %.0f ms\n",
                   i, tokens[i], trace.attended, a, b, a == b ? "same" : "DIFFERENT", d_embed, layer_rel, layer_at, final_rel, d_logit, kl,
                   trace.ms_recurrent + trace.ms_attention + trace.ms_ffn + trace.ms_hc + trace.ms_ple + trace.ms_output);
            if (a != b) printf("  llama.cpp's margin of its argmax over this one's: %.4f\n", (double)t_logits[b] - t_logits[a]);
            if (first_bad != UINT32_MAX) printf("  first layer above 0.1%%: %u (%s)\n", first_bad, in->recurrent[first_bad] ? "Gated DeltaNet" : "attention");
            if (d_logit > worst_logit) worst_logit = d_logit;
            if (layer_rel > worst_layer_rel) worst_layer_rel = layer_rel;
            argmax_fail += a != b;
        }
        if (!rc) {
            /* llama.cpp runs this graph in float32 on the GPU and the reference in double on the CPU: the bound is on the drift, not on bits */
            const int ok = argmax_fail == 0 && mismatches == 0 && sel_mismatches == 0 && worst_logit < 0.05 && worst_layer_rel < 0.01 &&
                           (!mtp_ref || (mtp_argmax_fail == 0 && mtp_mismatches == 0 && mtp_worst_logit < 0.05 && mtp_worst_res < 0.01));
            printf("parity: %s (%u tokens compared, argmax mismatches %u, worst logit abs %.3e, worst layer rel %.2e, KL worst %.2e mean %.2e", ok ? "OK" : "FAILED",
                   compared, argmax_fail, worst_logit, worst_layer_rel, worst_kl, compared ? sum_kl / compared : 0.0);
            if (router_ref) printf(", router near-ties %u, expert set mismatches %u", ties, mismatches);
            if (sel_ref) printf(", sparse selections checked %u, near-ties %u, block set mismatches %u", sel_checked, sel_ties, sel_mismatches);
            if (mtp_ref) printf(", MTP%s: argmax mismatches %u, worst logit abs %.3e, worst residual rel %.2e, eh_proj rel %.2e, expert near-ties %u, expert set mismatches %u, MTP argmax = trunk argmax %u (llama.cpp's %u) of %u",
                                mtp_eh_follow ? " from llama.cpp's eh_proj" : "", mtp_argmax_fail, mtp_worst_logit, mtp_worst_res, mtp_worst_eh, mtp_ties, mtp_mismatches, mtp_agree_mine, mtp_agree_theirs, compared);
            printf(")\n");
            rc = ok ? 0 : 1;
        }
        if (ref) fclose(ref);
        if (router_ref) fclose(router_ref);
        if (sel_ref) fclose(sel_ref);
        if (mtp_ref) fclose(mtp_ref);
        free(h_prev); free(h_cur); free(mtp_mine); free(mtp_theirs);
        free(route); free(sel);
        free(mine); free(theirs);
    } else {
        fprintf(stderr, "unknown command %s\n", cmd); rc = 2;
    }
    rl_qwen4_close(m);
    free(tokens);
    return rc;
}
