/*
 * dev86 stage 3b: model-free parity test of the Qwen4 Metal backend (redmetal_qwen4.m) against the CPU reference.
 * It writes a synthetic "qwen4exp" GGUF with the tensor types of the real files (dense tensors Q8_0 / Q6_K / Q5_K /
 * Q4_K / IQ4_XS / F32 / BF16 / F16 changing by layer, IQ4_NL embedding and n-gram table, a different routed-expert
 * type pair on each of 16 layers, RRRA four times, the n-gram embedding on layer 1, 4 residual streams as in the real
 * files), and steps the same tokens through both backends, each with its own state.
 * It fails unless, at every token:
 *   - the router chose the same experts on every layer,
 *   - the attention kept the same blocks and attended the same number of positions (the positions go past the
 *     indexer's top-k, so the block choice runs, not only the dense path),
 *   - the residual streams after every layer, the final read and the logits agree within TOL of the largest value
 *     (the Metal backend computes in float32, the reference accumulates in double; the bound is on the drift after
 *     the whole stack, not per stage).
 * After a reset the Metal backend must reproduce its first run bit for bit.
 */

#define _DARWIN_C_SOURCE 1   /* libproc.h */
#include "redlite_native_qwen4_private.h"
#include "redlite_native_qwen4_fixture.h"
#include "redlite_native_engine_internal.h"

#include <libproc.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { H = 256, HC = 4, W = HC * H, VOCAB = 40, NE = 8, TOPK = 3, LAYERS = 16, N_ATT = 4, IDX_TOPK = 8, KPOOL = 2, STEPS = 40 };
#define TOL 1e-3
/* dev87: the bound of a Metal against CPU reference comparison. The suite runs twice, the second time with K and V in half
 * (RL_QWEN4_KV_F16=1) while the reference stays in float32, so there the error is the rounding of K and V, which the
 * first run does not have; the bound is TOL at both (the worst values seen are in docs/REDLITE_DEV87_KV16.md). Metal
 * against Metal (chunks and steps, verify passes, marks, state streams) reads the same stored halves and keeps TOL or
 * bit-identity. */
static double cpu_tol = TOL;
/* In half the stored K and V are rounded and the float32 reference's are not, so an expert or block near-tie can
 * resolve the other way. Where that happens (fresh_slab_check) the reference follows Metal's set inside this score
 * gap, as metal-parity does on its own near-ties, and the count is printed. 0 in float32: the sets must be equal. */
static float half_tie_rel = 0.0f;

static const rl_qwen4_fixture fixture = { H, HC, 32u, VOCAB, NE, TOPK, 256u, 4u, 2u, 64u, 16u, 2u, 32u, IDX_TOPK, KPOOL, 4u, 64u, 2u, 4u,
                                          9u, 64u, LAYERS, 4u, 1u, 1, 0, 0u };

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "qwen4 metal test failed: " __VA_ARGS__); fprintf(stderr, "\n"); return 1; } } while (0)

static double rel_diff(const float *a, const float *b, size_t n, double *abs_out) {
    double d = 0.0, scale = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double e = fabs((double)a[i] - b[i]);
        if (!(e <= d)) d = e;   /* a NaN lands here */
        if (fabs((double)b[i]) > scale) scale = fabs((double)b[i]);
    }
    if (abs_out && d > *abs_out) *abs_out = d;
    return scale > 0.0 ? d / scale : d;
}

static int same_set(const uint32_t *a, const uint32_t *b, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        int found = 0;
        for (uint32_t j = 0; j < n; ++j) found |= a[i] == b[j];
        if (!found) return 0;
    }
    return 1;
}

static uint32_t test_token(uint32_t i) { return (i * 7u + 3u + i / 9u) % VOCAB; }   /* visits the EOS id 1 too */

/*
 * Stage 4: rl_qwen4_metal_prefill against the Metal decode and the CPU reference, on a fixture with pooled blocks of
 * fx->kpool tokens. The same STEPS tokens (a) one by one through the Metal decode, then EXTRA more, and (b) through
 * the prefill in chunks of 1, 3, 8, 16 and STEPS, then EXTRA decode steps. Fails unless at every token the router ids
 * and the kept blocks equal the decode's on every layer, the streams after every layer and the logits of each chunk's
 * last token are within TOL of the decode's and of the reference's, the decode steps after the prefill agree with the
 * pure decode run, and a reset followed by the same prefill is bit-identical. One summary line on stdout.
 */
enum { EXTRA = 8, MAX_TOP = IDX_TOPK / 2, N_CHUNK = 5 };
#define PCHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "qwen4 metal prefill test (kpool %u) failed: ", fx->kpool); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); goto fail; } } while (0)

static int ids_differ(const uint32_t *a, const uint32_t *b) {
    for (uint32_t l = 0; l < LAYERS; ++l) if (!same_set(a + l * TOPK, b + l * TOPK, TOPK)) return (int)l + 1;
    return 0;
}

static int sel_differ(const int32_t *a, const int32_t *b, uint32_t n_top) {
    for (uint32_t i = 0; i < N_ATT; ++i) {
        if ((a[i * n_top] < 0) != (b[i * n_top] < 0)) return (int)i + 1;
        if (a[i * n_top] >= 0 && !same_set((const uint32_t *)a + i * n_top, (const uint32_t *)b + i * n_top, n_top)) return (int)i + 1;
    }
    return 0;
}

static int prefill_check(const char *path, const rl_qwen4_fixture *fx, uint32_t cache_mib) {
    static const uint32_t chunks[N_CHUNK] = { 1u, 3u, 8u, 16u, STEPS };
    const uint32_t T = STEPS + EXTRA, n_top = IDX_TOPK / fx->kpool, LW = LAYERS * W;
    char err[512] = "";
    rl_qwen4 *m = NULL;
    rl_qwen4_trace *tr = (rl_qwen4_trace *)calloc(STEPS, sizeof(rl_qwen4_trace));
    float *d_lay = (float *)malloc((size_t)T * LW * sizeof(float)), *d_log = (float *)malloc((size_t)T * VOCAB * sizeof(float));
    float *c_lay = (float *)malloc((size_t)STEPS * LW * sizeof(float)), *c_log = (float *)malloc((size_t)STEPS * VOCAB * sizeof(float));
    float *p_lay = (float *)malloc((size_t)T * LW * sizeof(float)), *p_log = (float *)malloc((size_t)T * VOCAB * sizeof(float));
    uint32_t *d_ids = (uint32_t *)malloc((size_t)T * LAYERS * TOPK * sizeof(uint32_t)), *p_ids = (uint32_t *)malloc((size_t)T * LAYERS * TOPK * sizeof(uint32_t));
    int32_t *d_sel = (int32_t *)malloc((size_t)T * N_ATT * MAX_TOP * sizeof(int32_t)), *p_sel = (int32_t *)malloc((size_t)T * N_ATT * MAX_TOP * sizeof(int32_t));
    uint32_t d_att[STEPS + EXTRA], p_att[STEPS + EXTRA], tokens[STEPS + EXTRA], sparse_tokens = 0, syncs_one = 0, syncs_eight = 0;
    float first[VOCAB], again[VOCAB];
    double w_lay = 0.0, w_log = 0.0, c_wlay = 0.0, c_wlog = 0.0, x_lay = 0.0, x_log = 0.0;
    int rc = 1;
    for (uint32_t i = 0; i < T; ++i) tokens[i] = test_token(i);
    PCHECK(tr && d_lay && d_log && c_lay && c_log && p_lay && p_log && d_ids && p_ids && d_sel && p_sel, "allocation");
    PCHECK(rl_qwen4_fixture_write(path, "qwen4exp", fx, 0u), "cannot write %s", path);
    PCHECK(rl_qwen4_open(path, NULL, T, 4, &m, err, sizeof(err)), "open: %s", err);
    PCHECK(rl_qwen4_metal_open(m, cache_mib, err, sizeof(err)), "Metal open: %s", err);
    for (uint32_t i = 0; i < T; ++i) {   /* (a): the Metal decode, and the reference over the prompt */
        rl_qwen4_trace t;
        memset(&t, 0, sizeof(t));
        t.layers = d_lay + (size_t)i * LW; t.router_ids = d_ids + (size_t)i * LAYERS * TOPK; t.sel_out = d_sel + (size_t)i * N_ATT * n_top;
        PCHECK(rl_qwen4_metal_step(m, tokens[i], d_log + (size_t)i * VOCAB, &t, err, sizeof(err)), "decode step %u: %s", i, err);
        d_att[i] = t.attended;
        sparse_tokens += i < STEPS && t.sel_out[0] >= 0;
        if (i >= STEPS) continue;
        memset(&t, 0, sizeof(t));
        t.layers = c_lay + (size_t)i * LW;
        PCHECK(rl_qwen4_cpu_step(m, tokens[i], c_log + (size_t)i * VOCAB, &t, err, sizeof(err)), "CPU step %u: %s", i, err);
    }
    PCHECK(sparse_tokens > 0u, "the block choice never ran");
    for (uint32_t ci = 0; ci < N_CHUNK; ++ci) {   /* (b): the prefill in chunks, then EXTRA decode steps */
        const uint32_t C = chunks[ci];
        rl_qwen4_metal_reset(m);
        for (uint32_t i0 = 0; i0 < STEPS; i0 += C) {
            const uint32_t n = STEPS - i0 < C ? STEPS - i0 : C;
            memset(tr, 0, (size_t)n * sizeof(rl_qwen4_trace));
            for (uint32_t i = 0; i < n; ++i) {
                tr[i].layers = p_lay + (size_t)(i0 + i) * LW; tr[i].router_ids = p_ids + (size_t)(i0 + i) * LAYERS * TOPK;
                tr[i].sel_out = p_sel + (size_t)(i0 + i) * N_ATT * n_top;
            }
            PCHECK(rl_qwen4_metal_prefill(m, tokens + i0, n, p_log + (size_t)(i0 + n - 1u) * VOCAB, tr, err, sizeof(err)), "prefill of tokens %u..%u: %s", i0, i0 + n - 1u, err);
            for (uint32_t i = 0; i < n; ++i) p_att[i0 + i] = tr[i].attended;
            const double rl = rel_diff(p_log + (size_t)(i0 + n - 1u) * VOCAB, d_log + (size_t)(i0 + n - 1u) * VOCAB, VOCAB, NULL);
            const double rc_ = rel_diff(p_log + (size_t)(i0 + n - 1u) * VOCAB, c_log + (size_t)(i0 + n - 1u) * VOCAB, VOCAB, NULL);
            if (rl > w_log) w_log = rl;
            if (rc_ > c_wlog) c_wlog = rc_;
            PCHECK(rl <= TOL && rc_ <= cpu_tol, "chunks of %u: logits of token %u differ from the decode by %.3e, from the reference by %.3e", C, i0 + n - 1u, rl, rc_);
        }
        for (uint32_t i = STEPS; i < T; ++i) {
            rl_qwen4_trace t;
            memset(&t, 0, sizeof(t));
            t.layers = p_lay + (size_t)i * LW; t.router_ids = p_ids + (size_t)i * LAYERS * TOPK; t.sel_out = p_sel + (size_t)i * N_ATT * n_top;
            PCHECK(rl_qwen4_metal_step(m, tokens[i], p_log + (size_t)i * VOCAB, &t, err, sizeof(err)), "decode step %u after the prefill: %s", i, err);
            p_att[i] = t.attended;
            const double rl = rel_diff(p_log + (size_t)i * VOCAB, d_log + (size_t)i * VOCAB, VOCAB, NULL);
            if (rl > x_log) x_log = rl;
            PCHECK(rl <= TOL, "chunks of %u: the decode step %u after the prefill differs from the pure decode by %.3e", C, i, rl);
        }
        for (uint32_t i = 0; i < T; ++i) {
            int d;
            PCHECK(!(d = ids_differ(p_ids + (size_t)i * LAYERS * TOPK, d_ids + (size_t)i * LAYERS * TOPK)), "chunks of %u, token %u, layer %d: router ids differ from the decode", C, i, d - 1);
            PCHECK(!(d = sel_differ(p_sel + (size_t)i * N_ATT * n_top, d_sel + (size_t)i * N_ATT * n_top, n_top)), "chunks of %u, token %u, attention %d: kept blocks differ from the decode", C, i, d - 1);
            PCHECK(p_att[i] == d_att[i], "chunks of %u, token %u: attends %u positions, the decode %u", C, i, p_att[i], d_att[i]);
            for (uint32_t l = 0; l < LAYERS; ++l) {
                const double r = rel_diff(p_lay + (size_t)i * LW + l * W, d_lay + (size_t)i * LW + l * W, W, NULL);
                const double rc2 = i < STEPS ? rel_diff(p_lay + (size_t)i * LW + l * W, c_lay + (size_t)i * LW + l * W, W, NULL) : 0.0;
                if (i < STEPS && r > w_lay) w_lay = r;
                if (i >= STEPS && r > x_lay) x_lay = r;
                if (rc2 > c_wlay) c_wlay = rc2;
                PCHECK(r <= TOL && rc2 <= cpu_tol, "chunks of %u, token %u: streams after layer %u differ from the decode by %.3e, from the reference by %.3e", C, i, l, r, rc2);
            }
        }
    }
    for (int pass = 0; pass < 2; ++pass) {   /* untraced: GPU syncs per chunk; bit-identical after a reset */
        rl_qwen4_metal_stats s0, s1;
        rl_qwen4_metal_reset(m);
        rl_qwen4_metal_get_stats(m, &s0);
        PCHECK(rl_qwen4_metal_prefill(m, tokens, STEPS, pass ? again : first, NULL, err, sizeof(err)), "untraced prefill: %s", err);
        rl_qwen4_metal_get_stats(m, &s1);
        syncs_one = (uint32_t)(s1.gpu_syncs - s0.gpu_syncs);
    }
    PCHECK(memcmp(first, again, sizeof(first)) == 0, "a prefill after a reset is not bit-identical");
    PCHECK(rel_diff(first, d_log + (size_t)(STEPS - 1u) * VOCAB, VOCAB, NULL) <= TOL, "the untraced prefill differs from the decode");
    {
        rl_qwen4_metal_stats s0, s1;
        rl_qwen4_metal_reset(m);
        rl_qwen4_metal_get_stats(m, &s0);
        PCHECK(rl_qwen4_metal_prefill(m, tokens, 8u, NULL, NULL, err, sizeof(err)), "untraced prefill of 8: %s", err);
        rl_qwen4_metal_get_stats(m, &s1);
        syncs_eight = (uint32_t)(s1.gpu_syncs - s0.gpu_syncs);
        PCHECK(!rl_qwen4_metal_prefill(m, tokens, T, NULL, NULL, err, sizeof(err)), "a prefill past the context must be refused");
        PCHECK(!rl_qwen4_metal_prefill(m, (const uint32_t[]){ 0u, VOCAB }, 2u, NULL, NULL, err, sizeof(err)), "a token outside the vocabulary must be refused");
    }
    {   /* dev87: with heads of 256 the tiled attention and the split-K path run, and a chunk that crosses the top-k is split */
        rl_qwen4_metal_stats sx;
        const char *as = getenv("RL_QWEN4_ATTN_SPLIT");
        rl_qwen4_metal_get_stats(m, &sx);
        PCHECK(fx->head_dim != 256u || (sx.attn_split > 0u) == (!as || atoi(as) != 0), "head size 256: %llu attention layers of a crossing chunk were split",
               (unsigned long long)sx.attn_split);
        if (fx->head_dim == 256u) printf("redlite-qwen4 Metal prefill test, head size 256: %llu attention layers of a crossing chunk split in two\n", (unsigned long long)sx.attn_split);
    }
    printf("redlite-qwen4 Metal prefill test (blocks of %u, expert cache %u MiB): OK (%d tokens in chunks of 1, 3, 8, 16 and %d, %u of them past the indexer's top-k,\n"
           "  then %d decode steps: router ids and kept blocks equal to the Metal decode's on every layer and token;\n"
           "  against the decode: streams %.2e, logits of each chunk's last token %.2e, the decode steps after it %.2e (streams %.2e);\n"
           "  against the CPU reference: streams %.2e, logits %.2e; bound %.0e; bit-identical after a reset;\n"
           "  GPU syncs without tracing: %u for one chunk of %d tokens, %u for a chunk of 8 with no block choice; each layer adds a sync per extra expert group)\n",
           fx->kpool, cache_mib, STEPS, STEPS, sparse_tokens, EXTRA, w_lay, w_log, x_log, x_lay, c_wlay, c_wlog, TOL, syncs_one, STEPS, syncs_eight);
    rc = 0;
fail:
    if (m) { rl_qwen4_metal_close(m); rl_qwen4_close(m); }
    free(tr); free(d_lay); free(d_log); free(c_lay); free(c_log); free(p_lay); free(p_log); free(d_ids); free(p_ids); free(d_sel); free(p_sel);
    return rc;
}

/*
 * A fresh backend on a fixture of 64 experts per layer: SPREAD one-token prefill chunks scatter every layer's experts
 * over many 64-slot slabs, then one chunk of the rest loads its misses into a slab no command buffer has used yet, in
 * a plan over more than three slabs (where the batched expert encoder makes no slab resident itself). The streams
 * after every layer and the logits of each chunk's last token must match the CPU reference.
 */
enum { SPREAD = 16 };
static int fresh_slab_check(const char *path, const rl_qwen4_fixture *fx) {
    static float c_lay[STEPS][LAYERS * W], m_lay[STEPS][LAYERS * W], c_log[VOCAB], m_log[VOCAB];
    rl_qwen4_trace tr[STEPS];
    char err[512] = "";
    rl_qwen4 *m = NULL;
    int rc = 1;
    CHECK(rl_qwen4_fixture_write(path, "qwen4exp", fx, 0u), "cannot write %s", path);
    CHECK(rl_qwen4_open(path, NULL, STEPS, 4, &m, err, sizeof(err)), "open: %s", err);
    if (!rl_qwen4_metal_open(m, 256u, err, sizeof(err))) { fprintf(stderr, "qwen4 metal test failed: Metal open: %s\n", err); rl_qwen4_close(m); return 1; }
    uint32_t ties = 0, sel_ties = 0;
    float gap = 0.0f, sel_gap = 0.0f;
    static int32_t sel[STEPS][N_ATT * (IDX_TOPK / KPOOL)];
    for (uint32_t i0 = 0; i0 < STEPS;) {
        const uint32_t n = i0 < SPREAD ? 1u : STEPS - i0;
        memset(tr, 0, sizeof(tr));
        static uint32_t m_ids[STEPS][LAYERS * TOPK], c_ids[LAYERS * TOPK];
        for (uint32_t i = 0; i < n; ++i) { tr[i].layers = m_lay[i0 + i]; tr[i].router_ids = m_ids[i0 + i]; tr[i].sel_out = sel[i0 + i]; }
        uint32_t ids[STEPS];
        for (uint32_t i = 0; i < n; ++i) ids[i] = test_token(i0 + i);
        if (!rl_qwen4_metal_prefill(m, ids, n, m_log, tr, err, sizeof(err))) { fprintf(stderr, "qwen4 metal test failed: prefill at %u: %s\n", i0, err); goto out; }
        for (uint32_t i = 0; i < n; ++i) {
            rl_qwen4_trace tc;
            memset(&tc, 0, sizeof(tc));
            tc.layers = c_lay[i0 + i]; tc.router_ids = c_ids;
            if (half_tie_rel > 0.0f) { tc.router_ref = (const int32_t *)m_ids[i0 + i]; tc.router_tie_rel = half_tie_rel; tc.sel_ref = sel[i0 + i]; tc.sel_tie_rel = half_tie_rel; }
            if (!rl_qwen4_cpu_step(m, ids[i], c_log, &tc, err, sizeof(err))) { fprintf(stderr, "qwen4 metal test failed: CPU step %u: %s\n", i0 + i, err); goto out; }
            ties += tc.router_ties; sel_ties += tc.sel_ties;
            if (tc.router_ties && tc.router_gap > gap) gap = tc.router_gap;
            if (tc.sel_ties && tc.sel_gap > sel_gap) sel_gap = tc.sel_gap;
            if (tc.sel_mismatches) { fprintf(stderr, "qwen4 metal test failed: fresh slabs, token %u: kept blocks differ by %.2e\n", i0 + i, (double)tc.sel_gap); goto out; }
            for (uint32_t l = 0; l < LAYERS; ++l) if (!same_set(m_ids[i0 + i] + l * TOPK, c_ids + l * TOPK, TOPK)) {
                fprintf(stderr, "qwen4 metal test failed: fresh slabs, token %u layer %u: router ids differ (CPU %u %u %u, Metal %u %u %u)\n", i0 + i, l,
                        c_ids[l * TOPK], c_ids[l * TOPK + 1], c_ids[l * TOPK + 2], m_ids[i0 + i][l * TOPK], m_ids[i0 + i][l * TOPK + 1], m_ids[i0 + i][l * TOPK + 2]);
                goto out;
            }
            for (uint32_t l = 0; l < LAYERS; ++l) {
                const double r = rel_diff(m_lay[i0 + i] + (size_t)l * W, c_lay[i0 + i] + (size_t)l * W, W, NULL);
                if (r > cpu_tol) { fprintf(stderr, "qwen4 metal test failed: fresh slabs, chunk at %u (%u tokens), token %u: streams after layer %u differ by %.3e\n", i0, n, i0 + i, l, r); goto out; }
            }
        }
        const double rl = rel_diff(m_log, c_log, VOCAB, NULL);
        if (rl > cpu_tol) { fprintf(stderr, "qwen4 metal test failed: fresh slabs, chunk at %u: logits differ by %.3e\n", i0, rl); goto out; }
        i0 += n;
    }
    printf("redlite-qwen4 Metal prefill test (%u experts per layer, fresh backend): OK (%d one-token chunks, then one of %d tokens whose expert plans span\n"
           "  more than three slabs, one of them new: streams and logits within %.0e of the CPU reference; near-ties followed: %u expert (largest gap %.2e), %u block (%.2e))\n", fx->n_expert, SPREAD, STEPS - SPREAD, TOL, ties, (double)gap, sel_ties, (double)sel_gap);
    rc = 0;
out:
    rl_qwen4_metal_close(m);
    rl_qwen4_close(m);
    return rc;
}

/*
 * The MTP block (dev86) on a fixture that carries it: the trunk steps the tokens on both backends, and at each
 * position the block steps (h_{i-1}, x_i) on both, each from its own backend's trunk residual. Fails unless at every
 * position the block's router ids match, its logits and residual are within TOL of the reference's, a draft position
 * overwritten (a wrong token first) gives the same logits bit for bit, and the trunk's logits are bit-identical to a
 * run without the block's steps (its state is the block's own). Run with a cache of every expert (GPU-routed decode)
 * and with a small one (the decode's expert cache path).
 */
static int mtp_check(const char *path, const rl_qwen4_fixture *fx, uint32_t cache_mib) {
    static float trunk_first[STEPS][VOCAB], log_m[VOCAB], log_c[VOCAB], mlog_m[VOCAB], mlog_c[VOCAB], mfirst[STEPS][VOCAB];
    static float res_m[W], res_c[W], hp_m[W], hp_c[W], ho_m[W], ho_c[W];
    uint32_t ids_m[TOPK], ids_c[TOPK];
    char err[512] = "";
    rl_qwen4 *m = NULL;
    double w_log = 0.0, w_res = 0.0;
    int rc = 1;
    CHECK(rl_qwen4_fixture_write(path, "qwen4exp", fx, 0u), "cannot write %s", path);
    CHECK(rl_qwen4_open(path, NULL, STEPS, 4, &m, err, sizeof(err)), "open: %s", err);
    if (!rl_qwen4_metal_open(m, cache_mib, err, sizeof(err))) { fprintf(stderr, "qwen4 metal test failed: Metal open: %s\n", err); rl_qwen4_close(m); return 1; }
    rl_qwen4_metal_stats st;
    rl_qwen4_metal_get_stats(m, &st);
    if (!rl_qwen4_get_info(m)->has_mtp || !st.mtp) { fprintf(stderr, "qwen4 metal test failed: the MTP block is not on the Metal backend\n"); goto out; }
    for (int pass = 0; pass < 3; ++pass) {   /* 0: the trunk alone; 1: with the block; 2: again, one draft position overwritten */
        rl_qwen4_metal_reset(m); rl_qwen4_reset(m);
        memset(hp_m, 0, sizeof(hp_m)); memset(hp_c, 0, sizeof(hp_c));
        for (uint32_t i = 0; i < STEPS; ++i) {
            rl_qwen4_trace tm, tc;
            memset(&tm, 0, sizeof(tm)); memset(&tc, 0, sizeof(tc));
            tm.residual = res_m; tc.residual = res_c;
            const uint32_t tok = test_token(i);
            if (!rl_qwen4_metal_step(m, tok, log_m, &tm, err, sizeof(err))) { fprintf(stderr, "qwen4 metal test failed: MTP fixture, Metal step %u: %s\n", i, err); goto out; }
            if (!pass) { memcpy(trunk_first[i], log_m, sizeof(log_m)); continue; }
            if (memcmp(log_m, trunk_first[i], sizeof(log_m)) != 0) { fprintf(stderr, "qwen4 metal test failed: the MTP block's steps changed the trunk's logits at %u\n", i); goto out; }
            if (pass == 2 && i == STEPS / 2u &&
                !rl_qwen4_metal_mtp_step(m, ho_m, (tok + 1u) % VOCAB, i, mlog_m, NULL, NULL, err, sizeof(err))) { fprintf(stderr, "qwen4 metal test failed: MTP draft: %s\n", err); goto out; }
            memset(&tm, 0, sizeof(tm)); tm.router_ids = ids_m;
            if (!rl_qwen4_metal_mtp_step(m, hp_m, tok, i, mlog_m, ho_m, &tm, err, sizeof(err))) { fprintf(stderr, "qwen4 metal test failed: Metal MTP step %u: %s\n", i, err); goto out; }
            if (pass == 2) {
                if (memcmp(mlog_m, mfirst[i], sizeof(mlog_m)) != 0) { fprintf(stderr, "qwen4 metal test failed: Metal MTP step %u differs after a reset or an overwritten draft\n", i); goto out; }
            } else {
                memcpy(mfirst[i], mlog_m, sizeof(mlog_m));
                if (!rl_qwen4_cpu_step(m, tok, log_c, &tc, err, sizeof(err))) { fprintf(stderr, "qwen4 metal test failed: CPU step %u: %s\n", i, err); goto out; }
                memset(&tc, 0, sizeof(tc)); tc.router_ids = ids_c;
                if (!rl_qwen4_cpu_mtp_step(m, hp_c, tok, i, mlog_c, ho_c, &tc, err, sizeof(err))) { fprintf(stderr, "qwen4 metal test failed: CPU MTP step %u: %s\n", i, err); goto out; }
                if (!same_set(ids_m, ids_c, TOPK)) { fprintf(stderr, "qwen4 metal test failed: MTP step %u: router ids differ\n", i); goto out; }
                const double rl = rel_diff(mlog_m, mlog_c, VOCAB, NULL), rr = rel_diff(ho_m, ho_c, W, NULL);
                if (rl > w_log) w_log = rl;
                if (rr > w_res) w_res = rr;
                if (rl > cpu_tol || rr > cpu_tol) { fprintf(stderr, "qwen4 metal test failed: MTP step %u: logits differ by %.3e, residual by %.3e\n", i, rl, rr); goto out; }
                memcpy(hp_c, res_c, sizeof(hp_c));
            }
            memcpy(hp_m, res_m, sizeof(hp_m));
        }
    }
    static float hs_last_h[W];
    uint32_t hs_last_tok = 0;
    {   /* the block over the first STEPS - 1 positions in one chunk (rl_qwen4_metal_mtp_fill), then the last position's
         * draft against the one after a step per position (mfirst); the chunk sums in another order */
        static float hs[STEPS][W];
        uint32_t toks[STEPS];
        rl_qwen4_metal_reset(m);
        memset(hs[0], 0, sizeof(hs[0]));
        for (uint32_t i = 0; i < STEPS; ++i) {
            rl_qwen4_trace tm;
            memset(&tm, 0, sizeof(tm));
            tm.residual = res_m;
            toks[i] = test_token(i);
            if (!rl_qwen4_metal_step(m, toks[i], log_m, &tm, err, sizeof(err))) { fprintf(stderr, "qwen4 metal test failed: MTP fill, step %u: %s\n", i, err); goto out; }
            if (i + 1u < STEPS) memcpy(hs[i + 1u], res_m, sizeof(res_m));
        }
        rl_qwen4_metal_stats k0, k1;   /* dev88: the longer input buffer of the fill takes the place of the old one */
        rl_qwen4_metal_get_stats(m, &k0);
        if (!rl_qwen4_metal_mtp_fill(m, &hs[0][0], toks, STEPS - 1u, 0u, err, sizeof(err))) { fprintf(stderr, "qwen4 metal test failed: MTP fill: %s\n", err); goto out; }
        rl_qwen4_metal_get_stats(m, &k1);
        if (k1.kept_buffers != k0.kept_buffers) {
            fprintf(stderr, "qwen4 metal test failed: an MTP fill of %d tokens left %u buffers behind\n", STEPS - 1, k1.kept_buffers - k0.kept_buffers); goto out;
        }
        if (!rl_qwen4_metal_mtp_step(m, hs[STEPS - 1u], toks[STEPS - 1u], STEPS - 1u, mlog_m, NULL, NULL, err, sizeof(err))) {
            fprintf(stderr, "qwen4 metal test failed: MTP step after the fill: %s\n", err); goto out;
        }
        memcpy(hs_last_h, hs[STEPS - 1u], sizeof(hs_last_h)); hs_last_tok = toks[STEPS - 1u];
        const double rf = rel_diff(mlog_m, mfirst[STEPS - 1u], VOCAB, NULL);
        if (rf > TOL) { fprintf(stderr, "qwen4 metal test failed: the draft after a chunked MTP fill differs by %.3e\n", rf); goto out; }
        printf("redlite-qwen4 Metal MTP fill (expert cache %u MiB): OK (the block over %d positions in one chunk, the next draft within %.2e)\n",
               cache_mib, STEPS - 1, rf);
        /* dev87: a step without logits or residual (K/V only, not waited for) leaves the block's state of a whole step: the saved
         * state byte for byte, and the last position's draft */
        char *blob[2] = {NULL, NULL}; size_t len[2] = {0, 0};
        uint64_t kv0 = 0;
        int ok = 1, same = 0;
        for (int k = 0; ok && k < 2; ++k) {
            for (uint32_t i = 0; ok && i < STEPS; ++i)   /* other tokens first, so a row left unwritten shows */
                ok = rl_qwen4_metal_mtp_step(m, hs[STEPS - 1u - i], (toks[i] + 5u) % VOCAB, i, NULL, ho_m, NULL, err, sizeof(err));
            rl_qwen4_metal_get_stats(m, &st); kv0 = st.mtp_kv;
            for (uint32_t i = 0; ok && i < STEPS; ++i) ok = rl_qwen4_metal_mtp_step(m, hs[i], toks[i], i, NULL, k ? NULL : ho_m, NULL, err, sizeof(err));
            rl_qwen4_metal_get_stats(m, &st); kv0 = st.mtp_kv - kv0;
            FILE *f = ok ? open_memstream(&blob[k], &len[k]) : NULL;
            ok = f && rl_qwen4_metal_state_save(m, 1, f, err, sizeof(err));
            if (f) fclose(f);
            if (ok && k == 0 && kv0) { ok = 0; snprintf(err, sizeof(err), "a step with a residual took the K/V path"); }
        }
        same = ok && len[0] == len[1] && memcmp(blob[0], blob[1], len[0]) == 0;
        free(blob[0]); free(blob[1]);
        const char *sw = getenv("RL_QWEN4_MTP_KV");
        const uint64_t want = sw && atoi(sw) == 0 ? 0u : STEPS;
        if (!same || kv0 != want || !rl_qwen4_metal_mtp_step(m, hs[STEPS - 1u], toks[STEPS - 1u], STEPS - 1u, mlog_m, NULL, NULL, err, sizeof(err)) ||
            memcmp(mlog_m, mfirst[STEPS - 1u], sizeof(mlog_m)) != 0) {
            fprintf(stderr, "qwen4 metal test failed: K/V-only MTP steps: state %s, %llu of %llu on the K/V path, or another draft (%s)\n", same ? "equal" : "different",
                    (unsigned long long)kv0, (unsigned long long)want, err); goto out;
        }
        printf("redlite-qwen4 Metal MTP K/V step (expert cache %u MiB): OK (%llu of %d steps without logits wrote only the block's K/V, up to two in flight; the\n"
               "  saved state and the next draft bit-identical to whole steps)\n", cache_mib, (unsigned long long)kv0, STEPS);
    }
    {   /* dev87: a draft over a row prefix (the last position again, as a rejected draft is overwritten): the first VOCAB / 2 logits
         * are the full head's, the rest -inf, so the argmax is the prefix's, and the setting is one-shot */
        static float full[VOCAB];
        const uint32_t half = VOCAB / 2u;
        memcpy(full, mlog_m, sizeof(full));
        rl_qwen4_metal_mtp_rows(m, half);
        if (!rl_qwen4_metal_mtp_step(m, hs_last_h, hs_last_tok, STEPS - 1u, mlog_m, NULL, NULL, err, sizeof(err))) { fprintf(stderr, "qwen4 metal test failed: MTP prefix draft: %s\n", err); goto out; }
        uint32_t best = 0;
        for (uint32_t i = 0; i < VOCAB; ++i) {
            if (i < half ? mlog_m[i] != full[i] : mlog_m[i] != -INFINITY) { fprintf(stderr, "qwen4 metal test failed: the prefix draft's logit %u is %g, not %g\n", i, mlog_m[i], i < half ? full[i] : -INFINITY); goto out; }
            if (i < half && full[i] > full[best]) best = i;
        }
        uint32_t arg = 0;
        for (uint32_t i = 1; i < VOCAB; ++i) if (mlog_m[i] > mlog_m[arg]) arg = i;
        if (arg != best) { fprintf(stderr, "qwen4 metal test failed: the prefix draft's argmax %u is not the full head's best of the prefix %u\n", arg, best); goto out; }
        if (!rl_qwen4_metal_mtp_step(m, hs_last_h, hs_last_tok, STEPS - 1u, mlog_m, NULL, NULL, err, sizeof(err)) || memcmp(mlog_m, full, sizeof(full)) != 0) {
            fprintf(stderr, "qwen4 metal test failed: the draft after a prefix draft is not the full head's\n"); goto out;
        }
        printf("redlite-qwen4 Metal MTP draft head (expert cache %u MiB): OK (a prefix of %u of %d rows: its logits are the full head's, argmax %u, one-shot)\n", cache_mib, half, VOCAB, arg);
    }
    {   /* dev88: the copy to the reference waits for the block's K/V steps still in flight */
        const rl_qwen4_info *in = rl_qwen4_get_info(m);
        const char *sw = getenv("RL_QWEN4_MTP_KV");
        const uint32_t want = sw && atoi(sw) == 0 ? 0u : 2u;
        const size_t kvw = (size_t)in->n_head_kv * in->head_dim, at = (size_t)m->layers[LAYERS].index * in->context * kvw, n = STEPS * kvw;
        float *rows = (float *)malloc(n * sizeof(float));
        rl_qwen4_metal_stats s0, s1;
        int ok = rows && rl_qwen4_metal_mtp_step(m, hs_last_h, 5u, STEPS - 2u, NULL, NULL, NULL, err, sizeof(err)) &&
                 rl_qwen4_metal_mtp_step(m, hs_last_h, 7u, STEPS - 1u, NULL, NULL, NULL, err, sizeof(err));
        rl_qwen4_metal_get_stats(m, &s0);
        ok = ok && rl_qwen4_metal_to_cpu(m, err, sizeof(err));
        rl_qwen4_metal_get_stats(m, &s1);
        if (ok) memcpy(rows, m->kcache + at, n * sizeof(float));
        ok = ok && s0.mtp_kv_inflight == want && s1.mtp_kv_inflight == 0u && rl_qwen4_metal_to_cpu(m, err, sizeof(err)) &&
             memcmp(rows, m->kcache + at, n * sizeof(float)) == 0;
        free(rows);
        if (!ok) { fprintf(stderr, "qwen4 metal test failed: copy with MTP K/V steps in flight: %u before (want %u), %u after (%s)\n", s0.mtp_kv_inflight, want, s1.mtp_kv_inflight, err); goto out; }
    }
    rl_qwen4_metal_get_stats(m, &st);
    printf("redlite-qwen4 Metal MTP test (expert cache %u MiB): OK (%d positions, the block from each backend's own trunk residual: router ids equal,\n"
           "  logits %.2e, residual %.2e of the largest value (bound %.0e); an overwritten draft position and a reset bit-identical;\n"
           "  the trunk's logits bit-identical to a run without the block; %llu MTP steps, %llu GPU syncs over them and %llu trunk steps)\n",
           cache_mib, STEPS, w_log, w_res, TOL, (unsigned long long)st.mtp_steps, (unsigned long long)st.gpu_syncs, (unsigned long long)st.tokens);
    rc = 0;
out:
    rl_qwen4_metal_close(m);
    rl_qwen4_close(m);
    return rc;
}

/*
 * The MTP verify (dev86, stage C; depth 2 in its second part): every token stepped alone gives the reference logits,
 * residuals and state hashes; then the same tokens go through rl_qwen4_metal_verify depth + 1 at a time, the pass's
 * first `good` tokens the true ones and the rest wrong (good cycles from depth + 1 down to 1), and the wrong rows are
 * taken back (rl_qwen4_metal_take_back). Fails unless every kept row of every pass is bit-identical to the reference,
 * the state after every pass and take-back hashes as the reference's after the same tokens, every take-back count
 * happened and a take-back of a whole pass is refused. Past the indexer's top-k the pass runs with the GPU's block choice
 * (stage 6: passes there are required), else it does not apply (-1) and a single step stands in. The last tokens of
 * the run go through a shorter pass. GPU-routed decode only (the pass needs it).
 */
static int verify_check(const char *path, const rl_qwen4_fixture *fx, uint32_t cache_mib, uint32_t depth) {
    static float ref[STEPS][VOCAB], ref_h[STEPS][W], lg[3 * VOCAB], hh[3 * W], res[W];
    static uint64_t ref_hash[STEPS];
    char err[512] = "";
    rl_qwen4 *m = NULL;
    const uint32_t rows = depth + 1u;
    uint32_t passes = 0, singles = 0, sparse_passes = 0, kept_count[4] = {0, 0, 0, 0}, backs = 0;
    int rc = 1;
    CHECK(depth == 1u || depth == 2u, "verify depth %u", depth);
    CHECK(rl_qwen4_fixture_write(path, "qwen4exp", fx, 0u), "cannot write %s", path);
    CHECK(rl_qwen4_open(path, NULL, STEPS, 4, &m, err, sizeof(err)), "open: %s", err);
    const uint32_t n_top = rl_qwen4_get_info(m)->idx_top_k / fx->kpool;
    if (!rl_qwen4_metal_open(m, cache_mib, err, sizeof(err))) { fprintf(stderr, "qwen4 metal test failed: Metal open: %s\n", err); rl_qwen4_close(m); return 1; }
    rl_qwen4_metal_stats st;
    rl_qwen4_metal_get_stats(m, &st);
    if (!st.verify || (depth == 2u && !st.verify3)) { fprintf(stderr, "qwen4 metal test failed: the MTP verify of depth %u is off on this backend\n", depth); goto out; }
#define VFAIL(...) do { fprintf(stderr, "qwen4 metal test failed: MTP verify (depth %u): ", depth); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); goto out; } while (0)
    for (uint32_t i = 0; i < STEPS; ++i) {
        rl_qwen4_trace t;
        memset(&t, 0, sizeof(t)); t.residual = ref_h[i];
        if (!rl_qwen4_metal_step(m, test_token(i), ref[i], &t, err, sizeof(err))) VFAIL("step %u: %s", i, err);
        ref_hash[i] = rl_qwen4_metal_state_hash(m);
    }
    {
        char e2[512] = "";
        if (rl_qwen4_metal_reject_last(m, e2, sizeof(e2))) VFAIL("a take-back with no pass before it was accepted");
    }
    rl_qwen4_metal_reset(m);
    for (uint32_t i = 0; i < STEPS;) {
        const uint32_t n = STEPS - i < rows ? STEPS - i : rows;   /* the run's last tokens: a shorter pass */
        const uint32_t good = n - passes % n;                   /* true tokens at the front of the pass: n, n - 1, ..., 1 */
        uint32_t toks[3];
        for (uint32_t r = 0; r < n; ++r) toks[r] = r < good ? test_token(i + r) : (test_token(i + r) + 1u) % VOCAB;
        const int v = n >= 2u ? rl_qwen4_metal_verify(m, toks, n, lg, hh, err, sizeof(err)) : -1;
        if (v == 0) VFAIL("pass at %u: %s", i, err);
        if (v < 0) {
            rl_qwen4_trace t;
            memset(&t, 0, sizeof(t)); t.residual = res;
            if (!rl_qwen4_metal_step(m, toks[0], lg, &t, err, sizeof(err))) VFAIL("step %u: %s", i, err);
            if (memcmp(lg, ref[i], sizeof(ref[i])) != 0 || memcmp(res, ref_h[i], sizeof(res)) != 0) VFAIL("step %u after the passes differs", i);
            singles++; i++;
            continue;
        }
        passes++;
        sparse_passes += (i + n) / fx->kpool > n_top;
        for (uint32_t r = 0; r < good; ++r)
            if (memcmp(lg + (size_t)r * VOCAB, ref[i + r], sizeof(ref[i])) != 0 || memcmp(hh + (size_t)r * W, ref_h[i + r], sizeof(ref_h[i])) != 0)
                VFAIL("row %u of the pass at %u differs from a step (logits %.3e, residual %.3e)", r, i, rel_diff(lg + (size_t)r * VOCAB, ref[i + r], VOCAB, NULL),
                      rel_diff(hh + (size_t)r * W, ref_h[i + r], W, NULL));
        if (good < n) {
            char e2[512] = "";
            if (rl_qwen4_metal_take_back(m, n, e2, sizeof(e2))) VFAIL("a take-back of the whole pass at %u was accepted", i);
            if (!rl_qwen4_metal_take_back(m, n - good, err, sizeof(err))) VFAIL("take-back of %u rows at %u: %s", n - good, i, err);
            backs++;
        }
        kept_count[good]++;
        if (rl_qwen4_metal_state_hash(m) != ref_hash[i + good - 1u]) VFAIL("the state after the pass at %u (%u of %u rows kept) differs from the steps'", i, good, n);
        i += good;
    }
    rl_qwen4_metal_get_stats(m, &st);
    if (passes < 4u || kept_count[1] < 2u || kept_count[2] < 2u || (depth == 2u && kept_count[3] < 2u) ||
        (st.gpu_select ? sparse_passes < 5u - depth || singles > 1u : singles < 2u) || st.verify_passes != passes || st.verify_rejects != backs ||
        (depth == 2u) != (st.verify3_passes > 0u))
        VFAIL("%u passes (%u past the indexer's top-k; three rows kept in %u, two in %u, one in %u), %u single steps (GPU block choice %u)", passes,
              sparse_passes, kept_count[3], kept_count[2], kept_count[1], singles, st.gpu_select);
#undef VFAIL
    printf("redlite-qwen4 Metal MTP verify test, depth %u (expert cache %u MiB, experts of width %u, block choice on the %s): OK (%d positions:\n"
           "  %u passes of up to %u rows, %u of them past the indexer's top-k; three rows kept in %u, two in %u, one in %u (%u take-backs); %u single steps;\n"
           "  every kept row and every later step bit-identical to steps of one token, the state hash after every pass equal to the steps')\n",
           depth, cache_mib, fx->ffn, st.gpu_select ? "GPU" : "CPU", STEPS, passes, rows, sparse_passes, kept_count[3], kept_count[2], kept_count[1], backs, singles);
    rc = 0;
out:
    rl_qwen4_metal_close(m);
    rl_qwen4_close(m);
    return rc;
}

/*
 * dev86 (native server): mark and rewind. The reference steps every token; then the first `at` tokens are prefilled, the
 * state marked, other tokens stepped and prefilled past it (a different answer), the state rewound, and the rest of the
 * tokens fed (a step, then a prefill chunk). Fails unless every logit after the rewind is bit-identical to the reference.
 */
static int mark_check(const char *path, const rl_qwen4_fixture *fx, uint32_t at) {
    static float ref_at[VOCAB], ref_step[VOCAB], ref_end[VOCAB], lg[VOCAB];
    char err[512] = "";
    rl_qwen4 *m = NULL;
    int rc = 1;
    uint32_t toks[STEPS], other[12];
    for (uint32_t i = 0; i < STEPS; ++i) toks[i] = test_token(i);
    for (uint32_t i = 0; i < 12u; ++i) other[i] = (test_token(i) * 7u + 3u) % VOCAB;
    CHECK(rl_qwen4_fixture_write(path, "qwen4exp", fx, 0u), "cannot write %s", path);
    CHECK(rl_qwen4_open(path, NULL, STEPS + 16u, 4, &m, err, sizeof(err)), "open: %s", err);
    if (!rl_qwen4_metal_open(m, 64u, err, sizeof(err))) { fprintf(stderr, "qwen4 metal test failed: Metal open: %s\n", err); rl_qwen4_close(m); return 1; }
#define MFAIL(...) do { fprintf(stderr, "qwen4 metal test failed: mark/rewind: " __VA_ARGS__); fprintf(stderr, "\n"); goto out; } while (0)
    /* the reference: the same calls without the detour (a prefill and a step differ in their last bits, so the
     * comparison is call for call) */
    if (!rl_qwen4_metal_prefill(m, toks, at, ref_at, NULL, err, sizeof(err)) || !rl_qwen4_metal_step(m, toks[at], ref_step, NULL, err, sizeof(err)) ||
        !rl_qwen4_metal_prefill(m, toks + at + 1u, STEPS - at - 1u, ref_end, NULL, err, sizeof(err))) MFAIL("reference: %s", err);
    rl_qwen4_metal_reset(m);
    if (rl_qwen4_metal_rewind(m, err, sizeof(err))) MFAIL("a rewind without a mark was accepted");
    if (!rl_qwen4_metal_prefill(m, toks, at, lg, NULL, err, sizeof(err)) || memcmp(lg, ref_at, sizeof(lg)) != 0) MFAIL("prefill to %u not repeatable", at);
    if (!rl_qwen4_metal_mark(m, err, sizeof(err))) MFAIL("mark: %s", err);
    for (int round = 0; round < 2; ++round) {   /* twice: a mark serves more than one rewind */
        if (!rl_qwen4_metal_step(m, other[0], lg, NULL, err, sizeof(err)) || !rl_qwen4_metal_prefill(m, other + 1, 11u, lg, NULL, err, sizeof(err)))
            MFAIL("the other tokens: %s", err);
        if (!rl_qwen4_metal_rewind(m, err, sizeof(err)) || rl_qwen4_metal_position(m) != at) MFAIL("rewind: %s", err);
        if (!rl_qwen4_metal_step(m, toks[at], lg, NULL, err, sizeof(err)) || memcmp(lg, ref_step, sizeof(lg)) != 0) MFAIL("the step after the rewind differs (round %d)", round);
        if (!rl_qwen4_metal_prefill(m, toks + at + 1u, STEPS - at - 1u, lg, NULL, err, sizeof(err)) || memcmp(lg, ref_end, sizeof(lg)) != 0)
            MFAIL("the prefill after the rewind differs (round %d)", round);
        if (!rl_qwen4_metal_rewind(m, err, sizeof(err))) MFAIL("second rewind: %s", err);
    }
#undef MFAIL
    printf("redlite-qwen4 Metal mark/rewind test (pooled blocks of %u): OK (marked at %u of %d, 12 other tokens then a rewind, twice: the step and the prefill\n"
           "  after it bit-identical to the same calls without the detour; mark %zu bytes)\n", fx->kpool, at, STEPS, rl_qwen4_metal_mark_bytes(m));
    rc = 0;
out:
    rl_qwen4_metal_close(m);
    rl_qwen4_close(m);
    return rc;
}

/*
 * dev87: the session state as a stream (rl_qwen4_metal_state_save / load). A prefill (and, with the MTP block, its fill over
 * the same positions), a save, then N more steps recording every logits row; the state noised by other tokens and loaded:
 * the same N steps bit for bit. Then a truncated stream, a stream with a flipped payload byte (the session ends reset), and
 * headers of another model or another MTP setting (refused, the session untouched).
 */
static int state_check(const char *path, const rl_qwen4_fixture *fx, uint32_t cache_mib, int with_mtp, uint32_t at) {
    enum { NEXT = 10 };
    static float ref[NEXT][VOCAB], got[NEXT][VOCAB], mref[NEXT][VOCAB], mgot[NEXT][VOCAB], lg[VOCAB], hs[STEPS][W];
    char err[512] = "";
    rl_qwen4 *m = NULL;
    char *blob = NULL;
    size_t blob_len = 0;
    int rc = 1;
    uint32_t toks[STEPS], other[12];
    for (uint32_t i = 0; i < STEPS; ++i) {
        toks[i] = test_token(i);
        for (uint32_t j = 0; j < W; ++j) hs[i][j] = 0.25f * sinf((float)(i * 31u + j) * 0.37f);   /* a stand-in trunk residual */
    }
    for (uint32_t i = 0; i < 12u; ++i) other[i] = (test_token(i) * 7u + 3u) % VOCAB;
    CHECK(rl_qwen4_fixture_write(path, "qwen4exp", fx, 0u), "cannot write %s", path);
    CHECK(rl_qwen4_open(path, NULL, STEPS + 16u, 4, &m, err, sizeof(err)), "open: %s", err);
    if (!rl_qwen4_metal_open(m, cache_mib, err, sizeof(err))) { fprintf(stderr, "qwen4 metal test failed: Metal open: %s\n", err); rl_qwen4_close(m); return 1; }
    rl_qwen4_metal_stats st;
    rl_qwen4_metal_get_stats(m, &st);
#define SFAIL(...) do { fprintf(stderr, "qwen4 metal test failed: state (MTP %d, pooled blocks of %u): " , with_mtp, fx->kpool); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); goto out; } while (0)
    if (with_mtp && !st.mtp) SFAIL("the MTP block is not on this backend");
    /* run: NEXT steps from the current position, rows into lo (and the block's into mo) */
#define RUN(lo, mo) do { for (uint32_t j_ = 0; j_ < NEXT; ++j_) { const uint32_t p_ = at + j_; \
        if (with_mtp && !rl_qwen4_metal_mtp_step(m, hs[p_], toks[p_], p_, (mo)[j_], NULL, NULL, err, sizeof(err))) SFAIL("MTP step: %s", err); \
        if (!rl_qwen4_metal_step(m, toks[p_], (lo)[j_], NULL, err, sizeof(err))) SFAIL("step: %s", err); } } while (0)
    if (!rl_qwen4_metal_prefill(m, toks, at, lg, NULL, err, sizeof(err))) SFAIL("prefill: %s", err);
    if (with_mtp && !rl_qwen4_metal_mtp_fill(m, &hs[0][0], toks, at, 0u, err, sizeof(err))) SFAIL("MTP fill: %s", err);
    {
        FILE *f = open_memstream(&blob, &blob_len);
        if (!f) SFAIL("no memory stream");
        const int ok = rl_qwen4_metal_state_save(m, with_mtp, f, err, sizeof(err));
        fclose(f);
        if (!ok) SFAIL("save: %s", err);
    }
    if (blob_len != rl_qwen4_metal_state_size(m, at, with_mtp)) SFAIL("stream of %zu bytes, state_size says %llu", blob_len, (unsigned long long)rl_qwen4_metal_state_size(m, at, with_mtp));
    RUN(ref, mref);
    /* load over a session that holds other tokens: every byte the later steps read must come from the stream */
    rl_qwen4_metal_reset(m);
    if (!rl_qwen4_metal_prefill(m, other, 12u, lg, NULL, err, sizeof(err))) SFAIL("noise: %s", err);
    if (with_mtp && !rl_qwen4_metal_mtp_fill(m, &hs[5][0], other, 12u, 0u, err, sizeof(err))) SFAIL("noise MTP: %s", err);
    {
        FILE *f = fmemopen(blob, blob_len, "rb");
        const int ok = f && rl_qwen4_metal_state_load(m, with_mtp, f, blob_len, err, sizeof(err));
        if (f) fclose(f);
        if (!ok) SFAIL("load: %s", err);
    }
    if (rl_qwen4_metal_position(m) != at) SFAIL("position %u after the load, not %u", rl_qwen4_metal_position(m), at);
    RUN(got, mgot);
    if (memcmp(ref, got, sizeof(ref)) != 0) SFAIL("the logits after the load differ from the uninterrupted session's");
    if (with_mtp && memcmp(mref, mgot, sizeof(mref)) != 0) SFAIL("the MTP block's logits after the load differ");
    /* the same stream into a session at another position, twice */
    rl_qwen4_metal_reset(m);
    for (int round = 0; round < 2; ++round) {
        FILE *f = fmemopen(blob, blob_len, "rb");
        const int ok = f && rl_qwen4_metal_state_load(m, with_mtp, f, blob_len, err, sizeof(err));
        if (f) fclose(f);
        if (!ok) SFAIL("second load: %s", err);
        RUN(got, mgot);
        if (memcmp(ref, got, sizeof(ref)) != 0) SFAIL("round %d: the logits differ", round);
    }
    /* refusals: a stream shorter than its header says, one that ends inside the payload (the session ends reset), a flipped
     * payload byte (the hash), a header of another model, and the other MTP setting */
    const size_t cuts[] = {7u, blob_len / 2u, blob_len - 1u};
    for (size_t k = 0; k < 3u; ++k) {
        FILE *f = fmemopen(blob, cuts[k], "rb");
        const int ok = f && rl_qwen4_metal_state_load(m, with_mtp, f, cuts[k], err, sizeof(err));
        if (f) fclose(f);
        if (ok) SFAIL("a stream cut to %zu of %zu bytes was accepted", cuts[k], blob_len);
    }
    {
        FILE *f = fmemopen(blob, blob_len / 2u, "rb");   /* claims blob_len bytes, holds half */
        const int ok = f && rl_qwen4_metal_state_load(m, with_mtp, f, blob_len, err, sizeof(err));
        if (f) fclose(f);
        if (ok) SFAIL("a stream that ends inside its payload was accepted");
        if (rl_qwen4_metal_position(m) != 0u) SFAIL("the session is at %u after a truncated load, not reset", rl_qwen4_metal_position(m));
    }
    {
        char *bad = (char *)malloc(blob_len);
        if (!bad) SFAIL("out of memory");
        memcpy(bad, blob, blob_len);
        bad[blob_len - 8u - 5u] ^= 0x40;
        FILE *f = fmemopen(bad, blob_len, "rb");
        int ok = f && rl_qwen4_metal_state_load(m, with_mtp, f, blob_len, err, sizeof(err));
        if (f) fclose(f);
        if (ok) { free(bad); SFAIL("a stream with a flipped payload byte was accepted"); }
        if (rl_qwen4_metal_position(m) != 0u) { free(bad); SFAIL("the session is at %u after a corrupt load, not reset", rl_qwen4_metal_position(m)); }
        memcpy(bad, blob, blob_len);
        bad[12] ^= 1;   /* the header's n_layer */
        f = fmemopen(bad, blob_len, "rb");
        ok = f && rl_qwen4_metal_state_load(m, with_mtp, f, blob_len, err, sizeof(err));
        if (f) fclose(f);
        free(bad);
        if (ok) SFAIL("a header of another model was accepted");
        f = fmemopen(blob, blob_len, "rb");
        ok = f && rl_qwen4_metal_state_load(m, !with_mtp, f, blob_len, err, sizeof(err));
        if (f) fclose(f);
        if (ok) SFAIL("a stream was accepted by a load with the other MTP setting");
    }
#undef RUN
#undef SFAIL
    printf("redlite-qwen4 Metal state stream test (pooled blocks of %u, MTP rows %s): OK (saved at %u of %d, %zu bytes (%llu for the state alone at 0): %d steps after a load over other tokens,\n"
           "  twice more after a reset, bit-identical to the uninterrupted session%s; truncated, corrupt and foreign streams refused)\n",
           fx->kpool, with_mtp ? "on" : "off", at, STEPS, blob_len, (unsigned long long)rl_qwen4_metal_state_size(m, 0u, with_mtp), NEXT,
           with_mtp ? " (the block's logits too)" : "");
    rc = 0;
out:
    free(blob);
    rl_qwen4_metal_close(m);
    rl_qwen4_close(m);
    return rc;
}

/* dev88: what redlite-qwen4-server --idle-unload does: the state saved, the Metal backend and then the model closed, both
 * opened again in the same process, the state loaded, three times over. The logits of every chunk after a reload must be
 * those of a session that was never closed, bit for bit. */
static int cycle_check(const char *path, const rl_qwen4_fixture *fx) {
    enum { FIRST = 13, NEXT = 5, CYCLES = 3 };
    static float ref[CYCLES][VOCAB], lg[VOCAB];
    char err[512] = "";
    rl_qwen4 *m = NULL;
    char *blob = NULL;
    size_t blob_len = 0;
    int rc = 1;
    uint32_t toks[FIRST + CYCLES * NEXT];
    for (uint32_t i = 0; i < FIRST + CYCLES * NEXT; ++i) toks[i] = test_token(i);
    CHECK(rl_qwen4_fixture_write(path, "qwen4exp", fx, 0u), "cannot write %s", path);
#define YFAIL(...) do { fprintf(stderr, "qwen4 metal test failed: reopen: " __VA_ARGS__); fprintf(stderr, "\n"); goto out; } while (0)
#define OPEN() do { if (!rl_qwen4_open(path, NULL, STEPS, 4, &m, err, sizeof(err)) || !rl_qwen4_metal_open(m, 64u, err, sizeof(err))) YFAIL("open: %s", err); \
        } while (0)
#define CLOSE() do { rl_qwen4_metal_close(m); rl_qwen4_close(m); m = NULL; } while (0)
    OPEN();
    if (!rl_qwen4_metal_prefill(m, toks, FIRST, lg, NULL, err, sizeof(err))) YFAIL("reference: %s", err);
    for (uint32_t k = 0; k < CYCLES; ++k)
        if (!rl_qwen4_metal_prefill(m, toks + FIRST + k * NEXT, NEXT, ref[k], NULL, err, sizeof(err))) YFAIL("reference: %s", err);
    CLOSE();
    OPEN();
    if (!rl_qwen4_metal_prefill(m, toks, FIRST, lg, NULL, err, sizeof(err))) YFAIL("prefill: %s", err);
    for (uint32_t k = 0; k < CYCLES; ++k) {
        const uint32_t at = FIRST + k * NEXT;
        free(blob);
        blob = NULL;
        FILE *f = open_memstream(&blob, &blob_len);
        if (!f) YFAIL("no memory stream");
        int ok = rl_qwen4_metal_state_save(m, 0, f, err, sizeof(err));
        fclose(f);
        if (!ok) YFAIL("cycle %u, save: %s", k, err);
        CLOSE();
        OPEN();
        f = fmemopen(blob, blob_len, "rb");
        ok = f && rl_qwen4_metal_state_load(m, 0, f, blob_len, err, sizeof(err));
        if (f) fclose(f);
        if (!ok) YFAIL("cycle %u, load: %s", k, err);
        if (rl_qwen4_metal_position(m) != at) YFAIL("cycle %u: position %u after the load, not %u", k, rl_qwen4_metal_position(m), at);
        if (!rl_qwen4_metal_prefill(m, toks + at, NEXT, lg, NULL, err, sizeof(err))) YFAIL("cycle %u, prefill: %s", k, err);
        if (memcmp(lg, ref[k], sizeof(lg)) != 0) YFAIL("cycle %u: the logits differ from the session that was never closed", k);
    }
#undef CLOSE
#undef OPEN
#undef YFAIL
    printf("redlite-qwen4 Metal reopen test: OK (3 cycles of save, close, open and load, logits bit-identical)\n");
    rc = 0;
out:
    free(blob);
    rl_qwen4_metal_close(m);
    rl_qwen4_close(m);
    return rc;
}

/*
 * dev88: a closed model leaves nothing behind. Four cycles of open, prefill, mark, rewind, save and close at a context of
 * 65536 positions, on a thread without an autorelease pool as the server's worker is; after each close the process's
 * footprint must come back to within 150 MiB of what the first cycle left (the pipelines). It did not twice over: the
 * reference's K/V, freed blocks malloc kept and the next calloc cleared, and the state's buffers, autoreleased by
 * `.contents` (226 and 305 MiB more after the second cycle). Runs first: blocks an earlier check left with malloc would be
 * part of what the first cycle left. AddressSanitizer keeps freed blocks itself (63 and 110 MiB in two runs): there the
 * cycles run without the bound.
 */
#if __has_feature(address_sanitizer)
#define FOOTPRINT_MIB 1e9
#else
#define FOOTPRINT_MIB 150.0
#endif
static double footprint_mib(void) {
    struct rusage_info_v4 r;
    return proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&r) ? -1.0 : (double)r.ri_phys_footprint / 1048576.0;
}

static void *footprint_run(void *arg) {
    const char *path = (const char *)arg;
    static float lg[VOCAB];
    char err[512] = "";
    uint32_t toks[13];
    for (uint32_t i = 0; i < 13; ++i) toks[i] = test_token(i);
    double base = 0.0, worst = 0.0;
    for (uint32_t k = 0; k < 4; ++k) {
        rl_qwen4 *m = NULL;
        char *blob = NULL;
        size_t len = 0;
        FILE *f = open_memstream(&blob, &len);
        const int ok = f && rl_qwen4_open(path, NULL, 65536, 4, &m, err, sizeof(err)) && rl_qwen4_metal_open(m, 64u, err, sizeof(err)) &&
            rl_qwen4_metal_prefill(m, toks, 13, lg, NULL, err, sizeof(err)) && rl_qwen4_metal_mark(m, err, sizeof(err)) &&
            rl_qwen4_metal_step(m, 1u, lg, NULL, err, sizeof(err)) && rl_qwen4_metal_rewind(m, err, sizeof(err)) &&
            rl_qwen4_metal_state_save(m, 0, f, err, sizeof(err));
        if (f) fclose(f);
        free(blob);
        rl_qwen4_metal_close(m);
        rl_qwen4_close(m);
        if (!ok) { fprintf(stderr, "qwen4 metal test failed: footprint, cycle %u: %s\n", k, err); return NULL; }
        if (!k) { usleep(1500000); base = footprint_mib(); continue; }   /* the driver gives the buffers back a moment later */
        double left = footprint_mib() - base;
        for (int i = 0; i < 100 && left > FOOTPRINT_MIB; ++i) { usleep(100000); left = footprint_mib() - base; }
        if (base < 0.0 || left > FOOTPRINT_MIB) { fprintf(stderr, "qwen4 metal test failed: footprint, cycle %u: %.0f MiB stay after the close\n", k, left); return NULL; }
        if (left > worst) worst = left;
    }
    printf("redlite-qwen4 Metal footprint test: OK (4 cycles at 65536 positions, at most %.0f MiB above the first after a close)\n", worst);
    return arg;
}

static int footprint_check(void) {
    char path[256];
    pthread_t t;
    void *ok = NULL;
    CHECK(rl_qwen4_fixture_temp_path(path, sizeof(path)) && rl_qwen4_fixture_write(path, "qwen4exp", &fixture, 0u), "cannot write the fixture");
    const int ran = pthread_create(&t, NULL, footprint_run, path) == 0 && pthread_join(t, &ok) == 0;
    rl_qwen4_fixture_temp_remove(path);
    CHECK(ran, "no thread");
    return ok ? 0 : 1;
}

/*
 * dev88: the state that grows (RL_QWEN4_GROW). The same calls on a session whose state has the whole context from the
 * start and on one that starts with 8 positions and grows by 8: chunks, MTP fills, steps, verify passes that straddle a
 * grow, a grow with two K/V steps of the MTP block in flight, a rewind to a mark taken before grows, a saved state loaded
 * after a restart, the last position of a context that is no multiple of the step. Every logits row (the MTP block's too)
 * and the saved state must be the same bits.
 */
/* bytes of one attention layer's K, V, raw keys and pooled blocks at a capacity, spare rows included */
static uint64_t layer_bytes(const rl_qwen4_fixture *fx, uint32_t cap, uint32_t elem) {
    return 2ull * (cap + 32u) * fx->n_head_kv * fx->head_dim * elem + 4ull * cap * fx->idx_dim + 4ull * (cap / fx->kpool + 33u) * fx->idx_dim;
}
enum { G_CTX = 45, G_ROWS = 54 };
typedef struct {
    float lg[G_ROWS][VOCAB];                 /* every logits row of the run, in call order */
    uint32_t n, fly[2];                      /* rows; MTP K/V steps in flight before and after the reserve */
    char *blob; size_t len;                  /* the state saved at position 22, the MTP rows too */
    rl_qwen4_metal_stats save, end;
} grow_run;

static int grow_once(const char *path, const char *step, grow_run *o) {
    static float hs[STEPS][W], hh[3 * W], lg3[3 * VOCAB];
    char err[512] = "";
    rl_qwen4 *m = NULL;
    rl_qwen4_metal_stats st;
    uint32_t toks[G_CTX], v[3];
    int rc = 1;
    for (uint32_t i = 0; i < G_CTX; ++i) toks[i] = test_token(i);
    for (uint32_t i = 0; i < STEPS; ++i) for (uint32_t j = 0; j < W; ++j) hs[i][j] = 0.25f * sinf((float)(i * 31u + j) * 0.37f);
    memset(o, 0, sizeof(*o));
    setenv("RL_QWEN4_GROW", step, 1);
#define GFAIL(...) do { fprintf(stderr, "qwen4 metal test failed: state growth, step %s: ", step); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); goto out; } while (0)
#define G(call) do { if ((call) != 1) GFAIL("%s: %s", #call, err); } while (0)
#define ROW (o->lg[o->n++])
#define OPEN() do { G(rl_qwen4_open(path, NULL, G_CTX, 4, &m, err, sizeof(err))); G(rl_qwen4_metal_open(m, 64u, err, sizeof(err))); } while (0)
#define CHUNK(from, n) G(rl_qwen4_metal_prefill(m, toks + (from), (n), ROW, NULL, err, sizeof(err)))
#define FILL(from, n) G(rl_qwen4_metal_mtp_fill(m, hs[from], toks + (from), (n), (from), err, sizeof(err)))
#define STEPS_TO(from, to) for (uint32_t i = (from); i < (to); ++i) G(rl_qwen4_metal_step(m, toks[i], ROW, NULL, err, sizeof(err)))
#define DRAFTS(from, to) for (uint32_t i = (from); i < (to); ++i) G(rl_qwen4_metal_mtp_step(m, hs[i], toks[i], i, ROW, NULL, NULL, err, sizeof(err)))
    OPEN();
    rl_qwen4_metal_get_stats(m, &st);
    if (!st.verify3 || !st.gpu_select) GFAIL("the three-row verify or the GPU block choice is off");
    CHUNK(0u, 5u); FILL(0u, 5u);
    CHUNK(5u, 7u); FILL(5u, 7u);                                                        /* 8 -> 16 */
    G(rl_qwen4_metal_mark(m, err, sizeof(err)));
    for (uint32_t i = 12u; i < 14u; ++i) G(rl_qwen4_metal_mtp_step(m, hs[i], toks[i], i, NULL, NULL, NULL, err, sizeof(err)));
    rl_qwen4_metal_get_stats(m, &st); o->fly[0] = st.mtp_kv_inflight;
    G(rl_qwen4_metal_reserve(m, 17u, err, sizeof(err)));                                /* 16 -> 24, two K/V steps in flight */
    rl_qwen4_metal_get_stats(m, &st); o->fly[1] = st.mtp_kv_inflight;
    CHUNK(12u, 5u);
    DRAFTS(14u, 17u);                                                                  /* they read rows 12 and 13 */
    STEPS_TO(17u, 23u);
    v[0] = toks[23]; v[1] = (toks[24] + 1u) % VOCAB;
    G(rl_qwen4_metal_verify(m, v, 2u, lg3, hh, err, sizeof(err)));                       /* 24 -> 32: rows 23 and 24 */
    for (uint32_t r = 0; r < 2u; ++r) memcpy(ROW, lg3 + r * VOCAB, VOCAB * sizeof(float));
    G(rl_qwen4_metal_take_back(m, 1u, err, sizeof(err)));
    STEPS_TO(24u, 31u);
    v[0] = toks[31]; v[1] = (toks[32] + 1u) % VOCAB; v[2] = (toks[33] + 1u) % VOCAB;
    G(rl_qwen4_metal_verify(m, v, 3u, lg3, hh, err, sizeof(err)));                       /* 32 -> 40: rows 31, 32 and 33 */
    for (uint32_t r = 0; r < 3u; ++r) memcpy(ROW, lg3 + r * VOCAB, VOCAB * sizeof(float));
    G(rl_qwen4_metal_take_back(m, 2u, err, sizeof(err)));
    FILL(17u, 15u); DRAFTS(32u, 33u); STEPS_TO(32u, 34u);
    G(rl_qwen4_metal_rewind(m, err, sizeof(err)));                                      /* to 12, marked at capacity 16 */
    for (uint32_t i = 12u; i < G_CTX; ++i) toks[i] = test_token(i + 11u);
    CHUNK(12u, 9u); FILL(12u, 9u); STEPS_TO(21u, 22u);
    {
        FILE *f = open_memstream(&o->blob, &o->len);
        const int ok = f && rl_qwen4_metal_state_save(m, 1, f, err, sizeof(err));
        if (f) fclose(f);
        if (!ok) GFAIL("save: %s", err);
    }
    rl_qwen4_metal_get_stats(m, &o->save);
    rl_qwen4_metal_close(m); rl_qwen4_close(m); m = NULL;
    OPEN();                                                                            /* a restart: capacity 8 again */
    {
        FILE *f = fmemopen(o->blob, o->len, "rb");
        const int ok = f && rl_qwen4_metal_state_load(m, 1, f, o->len, err, sizeof(err));   /* 8 -> 24 */
        if (f) fclose(f);
        if (!ok) GFAIL("load: %s", err);
    }
    G(rl_qwen4_metal_reserve(m, 25u, err, sizeof(err)));                                /* 24 -> 32 before the block's first pass */
    DRAFTS(22u, 24u);                                                                  /* they read the block's loaded rows 0 to 21 */
    STEPS_TO(22u, (uint32_t)G_CTX);                                                    /* -> 40 -> 45 */
    if (rl_qwen4_metal_step(m, toks[0], lg3, NULL, err, sizeof(err)) || !strstr(err, "is full")) GFAIL("a step past the context: %s", err);
    rl_qwen4_metal_get_stats(m, &o->end);
    if (o->n != G_ROWS) GFAIL("%u logits rows, not %d", o->n, G_ROWS);
    rc = 0;
out:
    if (m) { rl_qwen4_metal_close(m); rl_qwen4_close(m); }
    return rc;
#undef GFAIL
#undef G
#undef ROW
#undef OPEN
#undef CHUNK
#undef FILL
#undef STEPS_TO
#undef DRAFTS
}

/* RL_QWEN4_GROW as the run found it, put back on every way out of the two tests */
typedef struct { char v[32]; int set; } grow_env;
static grow_env grow_env_get(void) {
    const char *e = getenv("RL_QWEN4_GROW");
    grow_env s = { "", e != NULL };
    if (e) snprintf(s.v, sizeof(s.v), "%s", e);
    return s;
}
static void grow_env_put(const grow_env *s) {
    if (s->set) setenv("RL_QWEN4_GROW", s->v, 1); else unsetenv("RL_QWEN4_GROW");
}

static int grow_check(const char *path, const rl_qwen4_fixture *fx) {
    static grow_run a, b;
    CHECK(rl_qwen4_fixture_write(path, "qwen4exp", fx, 0u), "cannot write %s", path);
    const grow_env was = grow_env_get();
    const char *kv = getenv("RL_QWEN4_MTP_KV");
    const uint32_t fly = kv && atoi(kv) == 0 ? 0u : 2u;
    memset(&a, 0, sizeof(a)); memset(&b, 0, sizeof(b));
    int rc = 1;
#define GFAIL(...) do { fprintf(stderr, "qwen4 metal test failed: state growth (pooled blocks of %u): ", fx->kpool); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); goto out; } while (0)
    if (grow_once(path, "0", &a) || grow_once(path, "8", &b)) goto out;
    const uint32_t elem = b.save.kv_f16 ? 2u : 4u;
    if (a.save.state_grows != 0u || a.save.state_positions != G_CTX) GFAIL("step 0: %u grows, room for %u positions", a.save.state_grows, a.save.state_positions);
    if (b.save.state_grows != 4u || b.save.state_positions != 40u) GFAIL("step 8: %u grows (want 4), room for %u positions (want 40) at the save", b.save.state_grows, b.save.state_positions);
    if (b.end.state_grows != 4u || b.end.state_positions != G_CTX) GFAIL("step 8: %u grows (want 4), room for %u positions (want %d) at the end", b.end.state_grows, b.end.state_positions, G_CTX);
    if (a.fly[0] != fly || a.fly[1] != fly || b.fly[0] != fly || b.fly[1] != 0u)
        GFAIL("MTP K/V steps in flight around the reserve: %u, %u at step 0 (want %u, %u), %u, %u at step 8 (want %u, 0)", a.fly[0], a.fly[1], fly, fly, b.fly[0], b.fly[1], fly);
    for (uint32_t r = 0; r < G_ROWS; ++r)
        if (memcmp(a.lg[r], b.lg[r], sizeof(a.lg[r])) != 0) GFAIL("logits row %u of %d differs from the session with the whole context", r, G_ROWS);
    if (a.len != b.len || memcmp(a.blob, b.blob, a.len) != 0) GFAIL("the saved states differ (%zu and %zu bytes)", a.len, b.len);
    if (a.save.kept_buffers != b.save.kept_buffers) GFAIL("%u buffers kept, %u at step 0", b.save.kept_buffers, a.save.kept_buffers);
    if (b.save.state_bytes != (N_ATT + 1u) * layer_bytes(fx, 40u, elem))
        GFAIL("%llu bytes of state at 40 positions, not %llu", (unsigned long long)b.save.state_bytes, (unsigned long long)((N_ATT + 1u) * layer_bytes(fx, 40u, elem)));
    printf("redlite-qwen4 Metal state growth test (pooled blocks of %u): OK (step 8 in a context of %d, 4 grows and 4 more after a restart, %d logits rows and\n"
           "  the %zu bytes saved at 22 bit-identical to the whole context at open; two MTP K/V steps in flight waited for; %llu bytes of state at 40 positions)\n",
           fx->kpool, G_CTX, G_ROWS, a.len, (unsigned long long)b.save.state_bytes);
    rc = 0;
out:
#undef GFAIL
    grow_env_put(&was);
    free(a.blob); free(b.blob);
    a.blob = b.blob = NULL;
    return rc;
}

/* dev88: a grow that fails, before it changes anything or half-way: the error says so, the session stays where it was and
 * goes on within its capacity, and the next grow completes with the same bits and no buffer left behind */
static int grow_fail_check(const char *path, const rl_qwen4_fixture *fx) {
    static const char *const hook[][2] = {{"RL_QWEN4_GROW_MAX", "16"}, {"RL_QWEN4_GROW_FAIL", "1"}, {"RL_QWEN4_GROW_FAIL", "3"}, {"RL_QWEN4_GROW_FAIL", "6"}};
    static float ref[VOCAB], lg[VOCAB];
    char err[512] = "", *blob = NULL;
    size_t len = 0;
    rl_qwen4 *m = NULL;
    rl_qwen4_metal_stats st;
    uint32_t toks[G_CTX], kept = 0;
    int rc = 1;
    for (uint32_t i = 0; i < G_CTX; ++i) toks[i] = test_token(i);
    CHECK(rl_qwen4_fixture_write(path, "qwen4exp", fx, 0u), "cannot write %s", path);
    const grow_env was = grow_env_get();
    const char *at = "none", *val = "";
#define GFAIL(...) do { fprintf(stderr, "qwen4 metal test failed: state growth failure (%s=%s): ", at, val); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); goto out; } while (0)
#define G(call) do { if ((call) != 1) GFAIL("%s: %s", #call, err); } while (0)
#define OPEN() do { G(rl_qwen4_open(path, NULL, G_CTX, 4, &m, err, sizeof(err))); G(rl_qwen4_metal_open(m, 64u, err, sizeof(err))); } while (0)
#define CLOSE() do { rl_qwen4_metal_close(m); rl_qwen4_close(m); m = NULL; } while (0)
    setenv("RL_QWEN4_GROW", "0", 1);
    OPEN();
    G(rl_qwen4_metal_prefill(m, toks, 12u, lg, NULL, err, sizeof(err)));
    G(rl_qwen4_metal_prefill(m, toks + 12, 4u, lg, NULL, err, sizeof(err)));
    {   /* the state at position 16, for the refused and failing loads below */
        FILE *f = open_memstream(&blob, &len);
        const int ok = f && rl_qwen4_metal_state_save(m, 1, f, err, sizeof(err));
        if (f) fclose(f);
        if (!ok) GFAIL("save: %s", err);
    }
    G(rl_qwen4_metal_step(m, toks[16], ref, NULL, err, sizeof(err)));
    rl_qwen4_metal_get_stats(m, &st);
    kept = st.kept_buffers;
    CLOSE();
    setenv("RL_QWEN4_GROW", "8", 1);
    /* a stored state: a header or a size that is refused grows nothing; a grow that fails refuses a good one, the session usable */
    at = "RL_QWEN4_GROW_FAIL"; val = "1, loading a state";
    OPEN();
    for (int k = 0; k < 3; ++k) {   /* 0: wrong with_mtp; 1: one byte short; 2: a good stream, no memory for the grow */
        static const char *const want[] = {"state holds the MTP block's rows", "state size does not match its header", "attention cache allocation failed (16 positions)"};
        if (k == 2) setenv(at, "1", 1);
        FILE *f = fmemopen(blob, len, "rb");
        const int ok = f && rl_qwen4_metal_state_load(m, k != 0, f, len - (k == 1), err, sizeof(err));
        if (f) fclose(f);
        rl_qwen4_metal_get_stats(m, &st);
        if (ok || strcmp(err, want[k]) != 0 || rl_qwen4_metal_position(m) != 0u || st.state_positions != 8u || st.state_grows != 0u)
            GFAIL("load %d: %s; position %u, room for %u positions, %u grows", k, ok ? "accepted" : err, rl_qwen4_metal_position(m), st.state_positions, st.state_grows);
    }
    unsetenv(at);
    {
        FILE *f = fmemopen(blob, len, "rb");
        const int ok = f && rl_qwen4_metal_state_load(m, 1, f, len, err, sizeof(err));
        if (f) fclose(f);
        if (!ok) GFAIL("the load after the failure: %s", err);
    }
    G(rl_qwen4_metal_step(m, toks[16], lg, NULL, err, sizeof(err)));
    if (memcmp(lg, ref, sizeof(lg)) != 0) GFAIL("the step after the load differs");
    CLOSE();
    for (size_t i = 0; i < sizeof(hook) / sizeof(hook[0]); ++i) {
        at = hook[i][0]; val = hook[i][1];
        OPEN();
        G(rl_qwen4_metal_prefill(m, toks, 12u, lg, NULL, err, sizeof(err)));                       /* 8 -> 16 */
        rl_qwen4_metal_get_stats(m, &st);
        /* no pass of the MTP block has run: only the trunk's rows were copied */
        const uint64_t trunk = N_ATT * layer_bytes(fx, 8u, st.kv_f16 ? 2u : 4u);
        if (st.mtp != 1u || st.state_copied != trunk) GFAIL("MTP %u, %llu bytes copied, not %llu", st.mtp, (unsigned long long)st.state_copied, (unsigned long long)trunk);
        setenv(at, val, 1);
        if (rl_qwen4_metal_prefill(m, toks + 12, 8u, lg, NULL, err, sizeof(err)) != 0 || strcmp(err, "attention cache allocation failed (24 positions)") != 0) GFAIL("a chunk past the capacity: %s", err);
        rl_qwen4_metal_get_stats(m, &st);
        if (rl_qwen4_metal_position(m) != 12u || st.state_positions != 16u || st.state_grows != 1u)
            GFAIL("after the failure: position %u, room for %u positions, %u grows", rl_qwen4_metal_position(m), st.state_positions, st.state_grows);
        if (rl_qwen4_metal_reserve(m, 1000u, err, sizeof(err)) != 0 || strcmp(err, "attention cache allocation failed (45 positions)") != 0) GFAIL("a reserve of the whole context: %s", err);
        G(rl_qwen4_metal_prefill(m, toks + 12, 4u, lg, NULL, err, sizeof(err)));                   /* the conversation goes on within its capacity */
        unsetenv(at);
        G(rl_qwen4_metal_reserve(m, 1000u, err, sizeof(err)));
        rl_qwen4_metal_get_stats(m, &st);
        if (st.state_positions != G_CTX) GFAIL("room for %u positions after the reserve", st.state_positions);
        G(rl_qwen4_metal_step(m, toks[16], lg, NULL, err, sizeof(err)));
        if (memcmp(lg, ref, sizeof(lg)) != 0) GFAIL("the step after the failure differs");
        rl_qwen4_metal_get_stats(m, &st);
        if (st.kept_buffers != kept) GFAIL("%u buffers kept, not %u", st.kept_buffers, kept);
        CLOSE();
    }
    printf("redlite-qwen4 Metal state growth failure test: OK (pooled blocks of %u; refused at 24 positions, or no memory for the 1st, 3rd or 6th buffer: the session\n"
           "  goes on at its capacity, the next grow completes, the next logits bit-identical, no buffer left behind; a stored state refused by its header or size grows nothing)\n", fx->kpool);
    rc = 0;
out:
#undef GFAIL
#undef G
#undef OPEN
#undef CLOSE
    grow_env_put(&was);
    unsetenv("RL_QWEN4_GROW_MAX"); unsetenv("RL_QWEN4_GROW_FAIL");
    if (m) { rl_qwen4_metal_close(m); rl_qwen4_close(m); }
    free(blob);
    return rc;
}

/* dev87: a state stream saved at one K/V precision is refused at the other, the session untouched; the half stream is
 * smaller by two bytes per K and V value */
static int precision_check(const char *path, const rl_qwen4_fixture *fx) {
    char err[512] = "", *blob[2] = {NULL, NULL};
    size_t len[2] = {0, 0};
    static float lg[VOCAB];
    rl_qwen4 *m = NULL;
    uint32_t toks[21];
    int rc = 1;
    const char *was = getenv("RL_QWEN4_KV_F16");
    const int half = was && atoi(was) != 0;
    for (uint32_t i = 0; i < 21u; ++i) toks[i] = test_token(i);
    CHECK(rl_qwen4_fixture_write(path, "qwen4exp", fx, 0u), "cannot write %s", path);
    for (int round = 0; round < 3; ++round) {   /* 0: save in float32; 1: in half, the float32 one refused; 2: float32 again */
        setenv("RL_QWEN4_KV_F16", round == 1 ? "1" : "0", 1);
        if (!rl_qwen4_open(path, NULL, STEPS, 4, &m, err, sizeof(err)) || !rl_qwen4_metal_open(m, 64u, err, sizeof(err))) { fprintf(stderr, "qwen4 metal test failed: precision: %s\n", err); goto out; }
        rl_qwen4_metal_stats st;
        rl_qwen4_metal_get_stats(m, &st);
        if (st.kv_f16 != (round == 1)) { fprintf(stderr, "qwen4 metal test failed: precision: RL_QWEN4_KV_F16 not followed\n"); goto out; }
        if (round) {
            const int other = round == 1 ? 0 : 1;
            FILE *f = fmemopen(blob[other], len[other], "rb");
            const int ok = f && rl_qwen4_metal_state_load(m, 0, f, len[other], err, sizeof(err));
            if (f) fclose(f);
            if (ok || !strstr(err, "K/V in") || rl_qwen4_metal_position(m) != 0u) { fprintf(stderr, "qwen4 metal test failed: precision: a state of the other K/V type was not refused (%s)\n", err); goto out; }
        }
        if (round < 2) {
            if (!rl_qwen4_metal_prefill(m, toks, 21u, lg, NULL, err, sizeof(err))) { fprintf(stderr, "qwen4 metal test failed: precision: %s\n", err); goto out; }
            FILE *f = open_memstream(&blob[round], &len[round]);
            const int ok = f && rl_qwen4_metal_state_save(m, 0, f, err, sizeof(err));
            if (f) fclose(f);
            if (!ok) { fprintf(stderr, "qwen4 metal test failed: precision: save: %s\n", err); goto out; }
        }
        if (round == 2 && len[0] - len[1] != 2u * 2u * 21u * N_ATT * (size_t)rl_qwen4_get_info(m)->n_head_kv * fx->head_dim) {
            fprintf(stderr, "qwen4 metal test failed: precision: streams of %zu and %zu bytes\n", len[0], len[1]); goto out;
        }
        rl_qwen4_metal_close(m); rl_qwen4_close(m); m = NULL;
    }
    printf("redlite-qwen4 Metal K/V precision test: OK (state streams of %zu bytes in float32 and %zu in half, each refused by the other, the session untouched)\n", len[0], len[1]);
    rc = 0;
out:
    setenv("RL_QWEN4_KV_F16", half ? "1" : "0", 1);
    if (m) { rl_qwen4_metal_close(m); rl_qwen4_close(m); }
    free(blob[0]); free(blob[1]);
    return rc;
}

/*
 * dev87: q4_dn_state_r4 (RL_QWEN4_STATE_SG=2, the default) against q4_dn_state_sg (1). The same calls on a backend of
 * each: STEPS decode steps, a prefill in chunks of 1, 7 and the rest, then verify passes of three and two rows with a
 * take-back. The two are not bit-identical (Metal's fast math), so every logits row must agree within R4_TOL of its
 * largest value; the dispatch counter must show that 2 ran the new kernel in every part and 1 never did. That a verify
 * pass equals single steps bit for bit under the default kernel is verify_check's job.
 */
#define R4_TOL 2e-4
typedef struct {
    float log[STEPS][VOCAB], lay[STEPS][LAYERS * W], plog[3][VOCAB], play[STEPS][LAYERS * W], vlog[10][VOCAB], vres[10][W];
    uint32_t ex_spec;
} r4_run;

static int r4_once(const char *path, const char *sw, r4_run *o) {
    char err[512] = "";
    rl_qwen4 *m = NULL;
    rl_qwen4_metal_stats st;
    uint32_t toks[STEPS];
    uint64_t n0 = 0;
    int rc = 1;
    for (uint32_t i = 0; i < STEPS; ++i) toks[i] = test_token(i);
    setenv("RL_QWEN4_STATE_SG", sw, 1);
    CHECK(rl_qwen4_open(path, NULL, STEPS + 16u, 4, &m, err, sizeof(err)), "open: %s", err);
    if (!rl_qwen4_metal_open(m, 64u, err, sizeof(err))) { fprintf(stderr, "qwen4 metal test failed: Metal open: %s\n", err); rl_qwen4_close(m); return 1; }
#define RFAIL(...) do { fprintf(stderr, "qwen4 metal test failed: state rows (RL_QWEN4_STATE_SG=%s): ", sw); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); goto out; } while (0)
#define RAN(part) do { rl_qwen4_metal_get_stats(m, &st); if ((st.dn_r4 > n0) != (sw[0] == '2')) RFAIL("%s: %llu dispatches of q4_dn_state_r4", part, (unsigned long long)(st.dn_r4 - n0)); n0 = st.dn_r4; } while (0)
    rl_qwen4_metal_get_stats(m, &st);
    if (!st.verify || !st.verify3) RFAIL("no verify pass on this backend");
    o->ex_spec = st.ex_spec;
    for (uint32_t i = 0; i < STEPS; ++i) {
        rl_qwen4_trace t;
        memset(&t, 0, sizeof(t)); t.layers = o->lay[i];
        if (!rl_qwen4_metal_step(m, toks[i], o->log[i], &t, err, sizeof(err))) RFAIL("step %u: %s", i, err);
    }
    RAN("decode");
    rl_qwen4_metal_reset(m);
    for (uint32_t c = 0, i0 = 0; c < 3u; ++c) {
        const uint32_t n = c == 0u ? 1u : c == 1u ? 7u : STEPS - 8u;
        rl_qwen4_trace tr[STEPS];
        memset(tr, 0, sizeof(tr));
        for (uint32_t i = 0; i < n; ++i) tr[i].layers = o->play[i0 + i];
        if (!rl_qwen4_metal_prefill(m, toks + i0, n, o->plog[c], tr, err, sizeof(err))) RFAIL("prefill at %u: %s", i0, err);
        i0 += n;
    }
    RAN("prefill");
    rl_qwen4_metal_reset(m);
    if (!rl_qwen4_metal_prefill(m, toks, 8u, NULL, NULL, err, sizeof(err))) RFAIL("prefill before the passes: %s", err);
    for (uint32_t p = 0, i = 8u, row = 0; p < 4u; ++p) {   /* rows 3, 3 (last wrong), 2, 2 (last wrong) */
        const uint32_t n = p < 2u ? 3u : 2u, bad = p & 1u;
        uint32_t v[3];
        for (uint32_t r = 0; r < n; ++r) v[r] = bad && r + 1u == n ? (toks[i + r] + 1u) % VOCAB : toks[i + r];
        if (!rl_qwen4_metal_verify(m, v, n, o->vlog[row], o->vres[row], err, sizeof(err))) RFAIL("pass %u: %s", p, err);
        if (bad && !rl_qwen4_metal_take_back(m, 1u, err, sizeof(err))) RFAIL("take-back %u: %s", p, err);
        i += n - bad; row += n;
    }
    RAN("verify");
#undef RAN
#undef RFAIL
    rc = 0;
out:
    rl_qwen4_metal_close(m);
    rl_qwen4_close(m);
    return rc;
}

static int r4_check(const char *path, const rl_qwen4_fixture *fx) {
    static r4_run a, b;
    CHECK(rl_qwen4_fixture_write(path, "qwen4exp", fx, 0u), "cannot write %s", path);
    memset(&a, 0, sizeof(a)); memset(&b, 0, sizeof(b));
    const int bad = r4_once(path, "1", &a) || r4_once(path, "2", &b);
    unsetenv("RL_QWEN4_STATE_SG");
    if (bad) return 1;
    double rel = 0.0, abs_ = 0.0;
#define WORST(x, y) do { const double r_ = rel_diff(x, y, VOCAB, &abs_); if (!(r_ <= rel)) rel = r_; } while (0)
    for (uint32_t i = 0; i < STEPS; ++i) WORST(b.log[i], a.log[i]);
    for (uint32_t i = 0; i < 3u; ++i) WORST(b.plog[i], a.plog[i]);
    for (uint32_t i = 0; i < 10u; ++i) WORST(b.vlog[i], a.vlog[i]);
#undef WORST
    CHECK(rel <= R4_TOL, "q4_dn_state_r4 against q4_dn_state_sg (state size %u): logits differ by %.3e of the largest value (max abs %.3e), bound %.0e",
          fx->d_state, rel, abs_, R4_TOL);
    printf("redlite-qwen4 Metal DeltaNet four-row test (state size %u): OK (q4_dn_state_r4 ran under 2 and never under 1; %d decode steps, a prefill in\n"
           "  chunks of 1, 7 and %d, verify passes of 3 and 2 rows with take-backs: logits against q4_dn_state_sg worst %.3e of the largest value,\n"
           "  max abs %.3e, bound %.0e)\n", fx->d_state, STEPS, STEPS - 8, rel, abs_, R4_TOL);
    return 0;
}

/*
 * dev87: a prefill on q4_idx_score_mm (RL_QWEN4_IDX_MM=1) against one on q4_idx_score (0). Chunks of 3, 70, 1 and 57
 * tokens: with blocks of 2 the indexer scores up to 65 blocks (three tiles of 32, the last of one block) for tiles of 16
 * tokens, whole and partial, from first positions 3 and 73, neither a block's first. Router ids and kept blocks must be
 * equal, streams and logits within TOL, and the counter must show the new kernel on the three chunks longer than one
 * token (the first only when it goes past the top-k), never on the one-token chunk and never under 0. The one-token
 * chunk is on q4_idx_score_m1 in the second run (unless RL_QWEN4_IDX_M1=0 outside) and on q4_idx_score in the first.
 */
enum { IDX_T = 131 };
typedef struct { float lay[IDX_T][LAYERS * W], log[4][VOCAB]; uint32_t ids[IDX_T][LAYERS * TOPK]; int32_t sel[IDX_T][N_ATT * MAX_TOP]; } idx_run;

static int idx_once(const char *path, const char *sw, uint32_t n_top, idx_run *o) {
    static const uint32_t chunks[4] = { 3u, 70u, 1u, 57u };
    char err[512] = "";
    rl_qwen4 *m = NULL;
    int rc = 1;
    const char *m1_env = getenv("RL_QWEN4_IDX_M1");
    const int m1_had = m1_env != NULL, m1_outside = !m1_env || atoi(m1_env) != 0, m1_on = sw[0] == '1' && m1_outside;
    setenv("RL_QWEN4_IDX_MM", sw, 1);
    if (!m1_on) setenv("RL_QWEN4_IDX_M1", "0", 1);   /* the scalar run is scalar for the one-token chunk too */
    const int opened = rl_qwen4_open(path, NULL, IDX_T, 4, &m, err, sizeof(err)) && rl_qwen4_metal_open(m, 64u, err, sizeof(err));
    if (m1_had) setenv("RL_QWEN4_IDX_M1", m1_outside ? "1" : "0", 1); else unsetenv("RL_QWEN4_IDX_M1");   /* read at open */
    if (!opened) { fprintf(stderr, "qwen4 metal test failed: block scores, open: %s\n", err); if (m) rl_qwen4_close(m); return 1; }
    for (uint32_t c = 0, i0 = 0; c < 4u; i0 += chunks[c++]) {
        rl_qwen4_trace tr[70];
        uint32_t toks[70];
        rl_qwen4_metal_stats s0, s1;
        memset(tr, 0, sizeof(tr));
        for (uint32_t i = 0; i < chunks[c]; ++i) {
            toks[i] = test_token(i0 + i);
            tr[i].layers = o->lay[i0 + i]; tr[i].router_ids = o->ids[i0 + i]; tr[i].sel_out = o->sel[i0 + i];
        }
        rl_qwen4_metal_get_stats(m, &s0);
        if (!rl_qwen4_metal_prefill(m, toks, chunks[c], o->log[c], tr, err, sizeof(err))) { fprintf(stderr, "qwen4 metal test failed: block scores, prefill at %u: %s\n", i0, err); goto out; }
        rl_qwen4_metal_get_stats(m, &s1);
        const uint32_t want = sw[0] == '1' && chunks[c] > 1u && (i0 + chunks[c]) / rl_qwen4_get_info(m)->kpool > n_top ? N_ATT : 0u;
        if (s1.idx_mm - s0.idx_mm != want) {
            fprintf(stderr, "qwen4 metal test failed: block scores (RL_QWEN4_IDX_MM=%s), chunk at %u: %llu dispatches of q4_idx_score_mm, expected %u\n", sw, i0,
                    (unsigned long long)(s1.idx_mm - s0.idx_mm), want);
            goto out;
        }
        const uint32_t want1 = m1_on && chunks[c] == 1u && (i0 + chunks[c]) / rl_qwen4_get_info(m)->kpool > n_top ? N_ATT : 0u;
        if (s1.idx_m1 - s0.idx_m1 != want1) {
            fprintf(stderr, "qwen4 metal test failed: block scores, chunk at %u: %llu dispatches of q4_idx_score_m1, expected %u\n", i0,
                    (unsigned long long)(s1.idx_m1 - s0.idx_m1), want1);
            goto out;
        }
    }
    rc = 0;
out:
    rl_qwen4_metal_close(m);
    rl_qwen4_close(m);
    return rc;
}

static int idx_check(const char *path, const rl_qwen4_fixture *fx) {
    static idx_run a, b;
    const uint32_t n_top = fx->idx_top_k / fx->kpool;
    double lay = 0.0, lg = 0.0;
    CHECK(rl_qwen4_fixture_write(path, "qwen4exp", fx, 0u), "cannot write %s", path);
    memset(&a, 0, sizeof(a)); memset(&b, 0, sizeof(b));
    const int bad = idx_once(path, "0", n_top, &a) || idx_once(path, "1", n_top, &b);
    unsetenv("RL_QWEN4_IDX_MM");
    if (bad) return 1;
    for (uint32_t i = 0; i < IDX_T; ++i) {
        int d;
        CHECK(!(d = ids_differ(b.ids[i], a.ids[i])), "block scores, token %u, layer %d: router ids differ from the scalar kernel's", i, d - 1);
        CHECK(!(d = sel_differ(b.sel[i], a.sel[i], n_top)), "block scores, token %u, attention %d: kept blocks differ from the scalar kernel's", i, d - 1);
        for (uint32_t l = 0; l < LAYERS; ++l) {
            const double r = rel_diff(b.lay[i] + (size_t)l * W, a.lay[i] + (size_t)l * W, W, NULL);
            if (!(r <= lay)) lay = r;
        }
    }
    for (uint32_t c = 0; c < 4u; ++c) { const double r = rel_diff(b.log[c], a.log[c], VOCAB, NULL); if (!(r <= lg)) lg = r; }
    CHECK(lay <= TOL && lg <= TOL, "block scores: streams differ by %.3e, logits by %.3e from the scalar kernel's, bound %.0e", lay, lg, TOL);
    const char *m1 = getenv("RL_QWEN4_IDX_M1");
    printf("redlite-qwen4 Metal block score test (blocks of %u, head size %u): OK (chunks of 3, 70 and 57 tokens on q4_idx_score_mm, the one-token chunk on %s:\n"
           "  router ids and kept blocks equal to q4_idx_score's, streams %.2e, logits %.2e, bound %.0e)\n", fx->kpool, fx->head_dim,
           !m1 || atoi(m1) != 0 ? "q4_idx_score_m1" : "q4_idx_score", lay, lg, TOL);
    return 0;
}

/* dev87: the fused expert kernels compiled per weight type (RL_QWEN4_EX_SPEC, the default) against the general ones (0), over
 * every type pair of the fixture: the calls of r4_once, every logits row within R4_TOL (fast math may order the sums otherwise) */
static int spec_check(const char *path, const rl_qwen4_fixture *fx) {
    static r4_run a, b;
    const char *was = getenv("RL_QWEN4_EX_SPEC");
    char keep[8] = "";
    if (was) snprintf(keep, sizeof(keep), "%s", was);
    CHECK(rl_qwen4_fixture_write(path, "qwen4exp", fx, 0u), "cannot write %s", path);
    setenv("RL_QWEN4_EX_SPEC", "0", 1);
    int bad = r4_once(path, "2", &a);
    setenv("RL_QWEN4_EX_SPEC", "1", 1);
    bad = bad || r4_once(path, "2", &b);
    unsetenv("RL_QWEN4_STATE_SG");
    if (was) setenv("RL_QWEN4_EX_SPEC", keep, 1); else unsetenv("RL_QWEN4_EX_SPEC");
    if (bad) return 1;
    CHECK(a.ex_spec == 0u && b.ex_spec == LAYERS + 1u, "compiled expert kernels on %u layers when off, %u of %d when on", a.ex_spec, b.ex_spec, LAYERS + 1);
    double rel = 0.0, abs_ = 0.0;
    for (uint32_t i = 0; i < STEPS + 10u; ++i) {
        const double r = i < STEPS ? rel_diff(b.log[i], a.log[i], VOCAB, &abs_) : rel_diff(b.vlog[i - STEPS], a.vlog[i - STEPS], VOCAB, &abs_);
        if (!(r <= rel)) rel = r;
    }
    CHECK(rel <= R4_TOL, "compiled expert kernels: logits differ by %.3e of the largest value (max abs %.3e)", rel, abs_);
    printf("redlite-qwen4 Metal compiled expert kernels test: OK (%u layers, every type pair of the fixture; %d decode steps and verify passes of 3 and 2\n"
           "  rows against the general kernels: %s, worst %.3e of the largest value, max abs %.3e)\n", b.ex_spec, STEPS,
           memcmp(a.log, b.log, sizeof(a.log)) == 0 && memcmp(a.vlog, b.vlog, sizeof(a.vlog)) == 0 ? "bit-identical" : "not bit-identical", rel, abs_);
    return 0;
}

/*
 * dev87: positions the reference cannot reach by itself in a test. The Metal prefill takes the first P ids, the reference
 * takes over its state (rl_qwen4_metal_to_cpu), and both go on over the same LONG_N ids: Metal by single steps, then (from a
 * mark at P) as one chunk. The indexer has the real files' size (512 kept blocks of 4 tokens), so the block choice, the cell
 * rows and the grouping of the chunk's attention dispatches are those of a real context. The reference follows Metal's
 * experts and blocks on a near-tie (the bounds of metal-parity) and counts it; any other difference of a set fails, as do
 * streams or logits past TOL. The copy itself is checked at a short position first, against a reference that stepped
 * every id: each piece of state, then the logits after it.
 */
enum { L_LAYERS = 4, LONG_N = 80, SHORT_P = 41, L_TOP = 512 };

/* ids [from, from + n) on Metal, chunks of 2048 */
static int long_prefill(rl_qwen4 *m, uint32_t from, uint32_t n, char *err, size_t cap) {
    uint32_t ids[2048];
    while (n) {
        const uint32_t c = n < 2048u ? n : 2048u;
        for (uint32_t i = 0; i < c; ++i) ids[i] = test_token(from + i);
        if (!rl_qwen4_metal_prefill(m, ids, c, NULL, NULL, err, cap)) return 0;
        from += c; n -= c;
    }
    return 1;
}

static int long_check(const char *path, const rl_qwen4_fixture *base, uint32_t P) {
    static float lay_m[LONG_N][L_LAYERS * W], lay_c[LONG_N][L_LAYERS * W], log_m[LONG_N][VOCAB], log_c[LONG_N][VOCAB], ref[8][VOCAB], lg[VOCAB];
    static uint32_t ids_m[LONG_N][L_LAYERS * TOPK];
    static int32_t sel_m[LONG_N][L_TOP];
    char err[512] = "";
    rl_qwen4 *m = NULL;
    float *want[7] = {NULL};
    int rc = 1;
    rl_qwen4_fixture fx = *base;
    fx.n_layer = L_LAYERS; fx.idx_top_k = 4u * L_TOP; fx.kpool = 4u; fx.head_dim = 256u;
    CHECK(rl_qwen4_fixture_write(path, "qwen4exp", &fx, 0u), "cannot write %s", path);
#define LFAIL(...) do { fprintf(stderr, "qwen4 metal test failed: long context (from %u): ", P); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); goto out; } while (0)
    /* the copy, at SHORT_P */
    CHECK(rl_qwen4_open(path, NULL, SHORT_P + 8u, 4, &m, err, sizeof(err)), "open: %s", err);
    if (!rl_qwen4_metal_open(m, 64u, err, sizeof(err))) LFAIL("Metal open: %s", err);
    const rl_qwen4_info *in = rl_qwen4_get_info(m);
    double worst_state = 0.0, worst_copy = 0.0;
    {
        const size_t ch = (size_t)2u * in->d_state * in->n_k_heads + (size_t)in->d_state * in->n_v_heads, kvw = (size_t)in->n_head_kv * in->head_dim;
        float *const piece[7] = {m->conv, m->rec, m->kcache, m->vcache, m->idx_raw, m->idx_pool, m->ple_hist};   /* one attention layer */
        const size_t len[7] = {in->n_recurrent * ch * (in->d_conv - 1u), (size_t)in->n_recurrent * in->n_v_heads * in->d_state * in->d_state, SHORT_P * kvw,
                               SHORT_P * kvw, (size_t)SHORT_P * in->idx_dim, (size_t)(SHORT_P / 4u) * in->idx_dim, (size_t)(in->ple_conv_kernel - 1u) * in->ple_ngram * W};
        for (uint32_t i = 0; i < SHORT_P + 8u; ++i) {
            if (i == SHORT_P) for (int k = 0; k < 7; ++k) {
                if (!(want[k] = (float *)malloc(len[k] * sizeof(float)))) LFAIL("out of memory");
                memcpy(want[k], piece[k], len[k] * sizeof(float));
            }
            if (!rl_qwen4_cpu_step(m, test_token(i), i < SHORT_P ? NULL : ref[i - SHORT_P], NULL, err, sizeof(err))) LFAIL("CPU step %u: %s", i, err);
        }
        rl_qwen4_reset(m);
        if (!long_prefill(m, 0u, SHORT_P, err, sizeof(err)) || !rl_qwen4_metal_to_cpu(m, err, sizeof(err))) LFAIL("copy at %d: %s", SHORT_P, err);
        for (int k = 0; k < 7; ++k) {
            const double r = rel_diff(piece[k], want[k], len[k], NULL);
            if (!(r <= cpu_tol)) LFAIL("copy at %d: state piece %d differs from the reference's own by %.3e", SHORT_P, k, r);
            if (r > worst_state) worst_state = r;
        }
        for (uint32_t i = 0; i < 8u; ++i) {
            if (!rl_qwen4_cpu_step(m, test_token(SHORT_P + i), lg, NULL, err, sizeof(err))) LFAIL("CPU step after the copy: %s", err);
            const double r = rel_diff(lg, ref[i], VOCAB, NULL);
            if (!(r <= cpu_tol)) LFAIL("step %u after the copy differs from the reference's own run by %.3e", i, r);
            if (r > worst_copy) worst_copy = r;
        }
    }
    rl_qwen4_metal_close(m); rl_qwen4_close(m); m = NULL;

    if (!rl_qwen4_open(path, NULL, P + LONG_N, 4, &m, err, sizeof(err)) || !rl_qwen4_metal_open(m, 64u, err, sizeof(err))) LFAIL("open: %s", err);
    uint32_t done = 0;
    if (P >= 4096u) {   /* dev88: block scores for the positions in use: none within the top-k, then 2048 rows of 16384 / 4 + 1 */
        rl_qwen4_metal_stats sb;
        if (!long_prefill(m, 0u, 2048u, err, sizeof(err))) LFAIL("prefix: %s", err);
        rl_qwen4_metal_get_stats(m, &sb);
        if (sb.blk_score_bytes != 0u) LFAIL("%llu bytes of block scores before the top-k", (unsigned long long)sb.blk_score_bytes);
        if (!long_prefill(m, 2048u, 2048u, err, sizeof(err))) LFAIL("prefix: %s", err);
        rl_qwen4_metal_get_stats(m, &sb);
        if (sb.blk_score_bytes != 33562624u) LFAIL("%llu bytes of block scores at 4096", (unsigned long long)sb.blk_score_bytes);
        done = 4096u;
    }
    if (!long_prefill(m, done, P - done, err, sizeof(err)) || !rl_qwen4_metal_to_cpu(m, err, sizeof(err)) || !rl_qwen4_metal_mark(m, err, sizeof(err))) LFAIL("prefix: %s", err);
    double worst_lay = 0.0, worst_log = 0.0;
    uint32_t ties = 0, sel_ties = 0;
    float gap = 0.0f;
    for (int pass = 0; pass < 2; ++pass) {   /* 0: single steps; 1: the same ids as one chunk */
        rl_qwen4_trace tr[LONG_N];
        uint32_t ids[LONG_N];
        memset(tr, 0, sizeof(tr));
        for (uint32_t i = 0; i < LONG_N; ++i) { tr[i].layers = lay_m[i]; tr[i].router_ids = ids_m[i]; tr[i].sel_out = sel_m[i]; ids[i] = test_token(P + i); }
        if (pass) {
            if (!rl_qwen4_metal_rewind(m, err, sizeof(err)) || !rl_qwen4_metal_to_cpu(m, err, sizeof(err)) ||
                !rl_qwen4_metal_prefill(m, ids, LONG_N, log_m[LONG_N - 1], tr, err, sizeof(err))) LFAIL("chunk: %s", err);
        }
        for (uint32_t i = 0; i < LONG_N; ++i) {
            if (!pass && !rl_qwen4_metal_step(m, ids[i], log_m[i], &tr[i], err, sizeof(err))) LFAIL("Metal step %u: %s", P + i, err);
            rl_qwen4_trace tc;
            memset(&tc, 0, sizeof(tc));
            tc.layers = lay_c[i]; tc.router_ref = (const int32_t *)ids_m[i]; tc.router_tie_rel = 1e-4f; tc.sel_ref = sel_m[i]; tc.sel_tie_rel = 5e-4f;
            if (sel_m[i][0] < 0) LFAIL("position %u: no block choice", P + i);
            if (!rl_qwen4_cpu_step(m, ids[i], log_c[i], &tc, err, sizeof(err))) LFAIL("CPU step %u: %s", P + i, err);
            ties += tc.router_ties; sel_ties += tc.sel_ties;
            if (tc.sel_gap > gap) gap = tc.sel_gap;
            if (tc.router_mismatches || tc.sel_mismatches) LFAIL("%s, position %u: %u expert sets and %u block sets differ (gaps %.2e, %.2e)", pass ? "chunk" : "steps", P + i,
                                                                 tc.router_mismatches, tc.sel_mismatches, (double)tc.router_gap, (double)tc.sel_gap);
            if (tc.attended != tr[i].attended) LFAIL("position %u: the reference attends %u positions, Metal %u", P + i, tc.attended, tr[i].attended);
            for (uint32_t l = 0; l < L_LAYERS; ++l) {
                const double r = rel_diff(lay_m[i] + l * W, lay_c[i] + l * W, W, NULL);
                if (!(r <= cpu_tol)) LFAIL("%s, position %u: streams after layer %u differ by %.3e", pass ? "chunk" : "steps", P + i, l, r);
                if (r > worst_lay) worst_lay = r;
            }
            if (pass && i + 1u < LONG_N) continue;
            const double r = rel_diff(log_m[i], log_c[i], VOCAB, NULL);
            if (!(r <= cpu_tol)) LFAIL("%s, position %u: logits differ by %.3e", pass ? "chunk" : "steps", P + i, r);
            if (r > worst_log) worst_log = r;
        }
    }
#undef LFAIL
    printf("redlite-qwen4 Metal long context test: OK (the state copied to the reference at %d: pieces within %.2e, the next 8 logits within %.2e of its own run;\n"
           "  positions %u to %u, %u blocks to choose from, by steps and as one chunk: streams %.2e, logits %.2e, bound %.0e;\n"
           "  the reference followed Metal on %u expert and %u block near-ties, largest block gap %.2e of the best score)\n",
           SHORT_P, worst_state, worst_copy, P, P + LONG_N - 1u, (P + LONG_N) / 4u, worst_lay, worst_log, TOL, ties, sel_ties, (double)gap);
    rc = 0;
out:
    for (int k = 0; k < 7; ++k) free(want[k]);
    if (m) { rl_qwen4_metal_close(m); rl_qwen4_close(m); }
    return rc;
}

/* dev88: room for the attention partials by context: blocks of 32 up to 131072 positions, no more above */
static int sizes_check(const char *path, const rl_qwen4_fixture *base) {
    static const uint32_t ctx[4] = { 40u, 65536u, 131072u, 262144u }, want[4] = { 2u, 2048u, 4096u, 4096u };
    rl_qwen4_fixture fx = *base;
    fx.n_layer = L_LAYERS;
    CHECK(rl_qwen4_fixture_write(path, "qwen4exp", &fx, 0u), "cannot write %s", path);
    for (int i = 0; i < 4; ++i) {
        char err[512] = "";
        rl_qwen4 *m = NULL;
        rl_qwen4_metal_stats st;
        CHECK(rl_qwen4_open(path, NULL, ctx[i], 1, &m, err, sizeof(err)), "open: %s", err);
        const int ok = rl_qwen4_metal_open(m, 64u, err, sizeof(err));
        rl_qwen4_metal_get_stats(m, &st);
        rl_qwen4_metal_close(m); rl_qwen4_close(m);
        CHECK(ok && st.attn_blocks == want[i], "context %u: %u partial blocks, not %u (%s)", ctx[i], st.attn_blocks, want[i], err);
    }
    printf("redlite-qwen4 Metal partials test: OK (2, 2048, 4096, 4096 blocks at contexts of 40, 65536, 131072, 262144)\n");
    return 0;
}

static int suite(void) {
    char path[256], err[512] = "";
    {
        uint32_t rows = 0;
        CHECK(rl_qwen4_metal_select_selftest(&rows, err, sizeof(err)), "GPU block choice: %s", err);
        printf("redlite-qwen4 Metal block choice test: OK (%u token rows of 513 to 65536 blocks, spread scores, seven values and signed zeros:\n"
               "  the kept blocks and cell rows of q4_blk_select equal the reference's order, ties to the lower block)\n", rows);
        double worst = 0.0;
        CHECK(rl_qwen4_metal_idx_selftest(&worst, err, sizeof(err)), "block scores: %s", err);
        printf("redlite-qwen4 Metal block score kernel test: OK (q4_idx_score_mm against q4_idx_score, 1, 2 and 4 heads, up to 1024 blocks, whole and partial tiles,\n"
               "  NaN past the chunk: unfinished blocks unwritten, worst difference %.2e of a token's best score, bound 1e-06)\n", worst);
        CHECK(rl_qwen4_metal_gather_selftest(&worst, err, sizeof(err)), "gathered attention: %s", err);
        printf("redlite-qwen4 Metal gathered attention test: OK (split-K over 100 to 2052 gathered positions, head size 256 grouped and 64 per head,\n"
               "  and a chunk of five cell rows of 1 to 2052 positions, two tokens per dispatch,\n"
               "  against a double-precision attention over the same cells: worst %.2e of the largest value, bound 1e-05)\n", worst);
    }
    CHECK(rl_qwen4_fixture_temp_path(path, sizeof(path)), "cannot create a private temporary directory");
    CHECK(rl_qwen4_fixture_write(path, "qwen4exp", &fixture, 0u), "cannot write %s", path);
    rl_qwen4 *m = NULL;
    CHECK(rl_qwen4_open(path, NULL, STEPS, 4, &m, err, sizeof(err)), "open: %s", err);
    const rl_qwen4_info *in = rl_qwen4_get_info(m);
    CHECK(in->n_layer == LAYERS && in->n_attention == N_ATT && in->ple_layer == 1u && in->top_k == TOPK, "audited layout");
    uint64_t checked_copy = 0;
    CHECK(rl_qwen4_metal_check(m, &checked_copy, err, sizeof(err)), "Metal open check: %s", err);
    CHECK(rl_qwen4_metal_open(m, 64u, err, sizeof(err)), "Metal open: %s", err);

    const uint32_t n_top = IDX_TOPK / KPOOL, n_att = in->n_attention;
    static float lay_c[LAYERS * W], lay_m[LAYERS * W], fin_c[H], fin_m[H], emb_c[H], emb_m[H], log_c[VOCAB], log_m[VOCAB], first[STEPS][VOCAB];
    static uint32_t ids_c[LAYERS * TOPK], ids_m[LAYERS * TOPK];
    int32_t sel_c[N_ATT * (IDX_TOPK / KPOOL)], sel_m[N_ATT * (IDX_TOPK / KPOOL)];
    double worst_layer = 0.0, worst_final = 0.0, worst_logit = 0.0, worst_abs = 0.0, worst_logit_abs = 0.0;
    uint32_t worst_layer_at = 0, sparse_steps = 0, tokens[STEPS];
    for (uint32_t i = 0; i < STEPS; ++i) tokens[i] = (i * 7u + 3u + i / 9u) % VOCAB;   /* visits the EOS id 1 too */
    for (int pass = 0; pass < 2; ++pass) {
        for (uint32_t i = 0; i < STEPS; ++i) {
            rl_qwen4_trace tm, tc;
            memset(&tm, 0, sizeof(tm)); memset(&tc, 0, sizeof(tc));
            tm.embed = emb_m; tm.layers = lay_m; tm.final_norm = fin_m; tm.router_ids = ids_m; tm.sel_out = sel_m;
            tc.embed = emb_c; tc.layers = lay_c; tc.final_norm = fin_c; tc.router_ids = ids_c; tc.sel_out = sel_c;
            CHECK(rl_qwen4_metal_step(m, tokens[i], log_m, &tm, err, sizeof(err)), "Metal step %u: %s", i, err);
            if (pass) {
                CHECK(memcmp(log_m, first[i], sizeof(log_m)) == 0, "Metal step %u differs after a reset", i);
                continue;
            }
            memcpy(first[i], log_m, sizeof(log_m));
            CHECK(rl_qwen4_cpu_step(m, tokens[i], log_c, &tc, err, sizeof(err)), "CPU step %u: %s", i, err);
            CHECK(memcmp(emb_c, emb_m, sizeof(emb_c)) == 0, "token %u: embedding rows differ", i);
            for (uint32_t l = 0; l < LAYERS; ++l)
                CHECK(same_set(ids_c + l * TOPK, ids_m + l * TOPK, TOPK), "token %u layer %u: router ids differ (CPU %u %u %u, Metal %u %u %u)", i, l,
                      ids_c[l * TOPK], ids_c[l * TOPK + 1], ids_c[l * TOPK + 2], ids_m[l * TOPK], ids_m[l * TOPK + 1], ids_m[l * TOPK + 2]);
            CHECK(tc.attended == tm.attended, "token %u: the CPU attends %u positions, Metal %u", i, tc.attended, tm.attended);
            const int sparse = (i + 1u) / KPOOL > n_top;
            sparse_steps += sparse ? 1u : 0u;
            for (uint32_t a = 0; a < n_att; ++a) {
                CHECK((sel_c[a * n_top] < 0) == !sparse && (sel_m[a * n_top] < 0) == !sparse, "token %u attention %u: dense/sparse path differs", i, a);
                if (sparse) CHECK(same_set((const uint32_t *)sel_c + a * n_top, (const uint32_t *)sel_m + a * n_top, n_top), "token %u attention %u: kept blocks differ", i, a);
            }
            for (uint32_t l = 0; l < LAYERS; ++l) {
                const double r = rel_diff(lay_m + (size_t)l * W, lay_c + (size_t)l * W, W, &worst_abs);
                if (r > worst_layer) { worst_layer = r; worst_layer_at = l; }
                CHECK(r <= cpu_tol, "token %u: streams after layer %u (%s) differ by %.3e of the largest value", i, l, in->recurrent[l] ? "Gated DeltaNet" : "attention", r);
            }
            const double rf = rel_diff(fin_m, fin_c, H, NULL), rl = rel_diff(log_m, log_c, VOCAB, &worst_logit_abs);
            if (rf > worst_final) worst_final = rf;
            if (rl > worst_logit) worst_logit = rl;
            CHECK(rf <= cpu_tol && rl <= cpu_tol, "token %u: final read differs by %.3e, logits by %.3e", i, rf, rl);
        }
        CHECK(!rl_qwen4_metal_step(m, 0u, log_m, NULL, err, sizeof(err)), "a Metal step past the context must be refused");
        rl_qwen4_metal_reset(m);
        if (!pass) rl_qwen4_reset(m);
    }
    CHECK(!rl_qwen4_metal_step(m, VOCAB, log_m, NULL, err, sizeof(err)), "a token outside the vocabulary must be refused");
    CHECK(sparse_steps > 0u, "the block choice never ran");
    rl_qwen4_metal_stats st;
    rl_qwen4_metal_get_stats(m, &st);
    CHECK(st.f32_copy_bytes == checked_copy && st.f32_copy_tensors > 0u, "the open check counted %llu bytes of float32 copies, open made %llu",
          (unsigned long long)checked_copy, (unsigned long long)st.f32_copy_bytes);
    rl_qwen4_metal_close(m);
    rl_qwen4_close(m);

    /* the type rules of the open check: dense types read in place, and the routed expert pairs with a decoder (both
     * types decodable, never two different legacy-grid types, which would need two grid buffers in one dispatch) */
    CHECK(q4_metal_row_type(0u) && q4_metal_row_type(8u) && q4_metal_row_type(14u) && q4_metal_row_type(23u) && q4_metal_row_type(16u) &&
          !q4_metal_row_type(30u) && !q4_metal_row_type(1u) && !q4_metal_row_type(20u), "dense row kernel types");
    CHECK(q4_metal_expert_types(16u, 21u) && q4_metal_expert_types(29u, 21u) && q4_metal_expert_types(17u, 21u) && q4_metal_expert_types(12u, 14u) &&
          q4_metal_expert_types(17u, 17u) && !q4_metal_expert_types(17u, 29u) && !q4_metal_expert_types(29u, 17u) &&
          !q4_metal_expert_types(0u, 21u) && !q4_metal_expert_types(21u, 30u), "routed expert type pairs");

    /* a model whose routed experts are F32 has no Metal expert decoder: the backend must refuse it, not run it */
    rl_qwen4_fixture f32 = fixture;
    f32.quant = 0;
    CHECK(rl_qwen4_fixture_write(path, "qwen4exp", &f32, 0u), "rewrite");
    CHECK(rl_qwen4_open(path, NULL, STEPS, 1, &m, err, sizeof(err)), "open F32: %s", err);
    CHECK(!rl_qwen4_metal_check(m, NULL, err, sizeof(err)) && strstr(err, "F32"), "the open check must name the F32 routed experts: %s", err);
    CHECK(!rl_qwen4_metal_open(m, 64u, err, sizeof(err)) && strstr(err, "no Metal decoder"), "F32 routed experts must be refused by the Metal backend: %s", err);
    rl_qwen4_close(m);

    printf("redlite-qwen4 Metal test: OK (synthetic qwen4exp GGUF, %d layers RRRA x 4 with the real files' tensor types; %d tokens CPU vs Metal,\n"
           "  %u of them past the indexer's top-k: router ids and kept blocks equal on every layer and token;\n"
           "  streams after a layer: worst %.2e of the largest value (layer %u, max abs %.2e), final read %.2e, logits %.2e (max abs %.2e); bound %.0e;\n"
           "  bit-identical after a reset; %llu GPU syncs over %llu tokens with tracing, %u float32 copies of %.2f MiB, expert cache %u of %u slots, %llu bytes read)\n",
           LAYERS, STEPS, sparse_steps, worst_layer, worst_layer_at, worst_abs, worst_final, worst_logit, worst_logit_abs, TOL,
           (unsigned long long)st.gpu_syncs, (unsigned long long)st.tokens, st.f32_copy_tensors, (double)st.f32_copy_bytes / 1048576.0,
           st.resident_slots, st.slot_capacity, (unsigned long long)st.ssd_bytes);

    /* stage 4: the prefill, on this fixture and on one with the real files' pooled blocks of 4 tokens and an expert
     * cache so small that a chunk's experts go through it in several groups */
    rl_qwen4_fixture kpool4 = fixture, wide = fixture;
    kpool4.kpool = 4u;
    rl_qwen4_fixture head256 = kpool4;   /* dev87: the real files' head size, the only one attn_fa_b2 and q4_attn_gsplit_gb take */
    head256.head_dim = 256u;
    wide.n_expert = 64u;
    rl_qwen4_fixture with_mtp = fixture;
    with_mtp.mtp = 1;
    const int rc = prefill_check(path, &fixture, 64u) || prefill_check(path, &kpool4, 2u) || prefill_check(path, &head256, 64u) || fresh_slab_check(path, &wide) ||
                   mtp_check(path, &with_mtp, 64u) || mtp_check(path, &with_mtp, 2u);
    rl_qwen4_fixture with_verify = with_mtp;   /* positions 0..30 within the indexer's top-k, the rest past it */
    with_verify.idx_top_k = 32u;
    rl_qwen4_fixture verify_fused = with_verify;   /* 512-column down rows: the fused expert write, as the real files */
    verify_fused.ffn = 512u;
    rl_qwen4_fixture grow4 = with_verify;   /* dev88: the real files' pooled blocks and head size */
    grow4.kpool = 4u; grow4.head_dim = 256u;
    const int rc2 = rc || verify_check(path, &with_verify, 64u, 1u) || verify_check(path, &verify_fused, 64u, 1u) ||
                    verify_check(path, &with_verify, 64u, 2u) || verify_check(path, &verify_fused, 64u, 2u) ||
                    mark_check(path, &fixture, 13u) || mark_check(path, &kpool4, 13u) ||
                    state_check(path, &fixture, 64u, 0, 21u) || state_check(path, &kpool4, 64u, 0, 21u) ||
                    state_check(path, &with_verify, 64u, 1, 21u) || state_check(path, &with_mtp, 64u, 1, 13u) ||
                    grow_check(path, &with_verify) || grow_check(path, &grow4) || grow_fail_check(path, &with_verify) || grow_fail_check(path, &grow4);
    rl_qwen4_fixture r4_64 = with_verify, r4_128 = with_verify;   /* state rows of 64 (the other checks') and of 128 (the real files') */
    r4_128.d_state = 128u;
    const int rc3 = rc2 || r4_check(path, &r4_64) || r4_check(path, &r4_128) || idx_check(path, &fixture) || idx_check(path, &head256) || cycle_check(path, &fixture) ||
                    spec_check(path, &verify_fused) || precision_check(path, &with_verify);
    const char *lp = getenv("RL_QWEN4_LONG_TEST");   /* another position for the long check, e.g. 262100 (about 1.1 GiB of K/V per backend) */
    const int rc4 = rc3 || sizes_check(path, &fixture) || long_check(path, &fixture, lp && atoi(lp) >= 2100 ? (uint32_t)atoi(lp) : 65500u);
    rl_qwen4_fixture_temp_remove(path);
    return rc4;
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "--write") == 0) {   /* keep the synthetic model, e.g. for `redlite-qwen4 metal-parity` */
        CHECK(rl_qwen4_fixture_write(argv[2], "qwen4exp", &fixture, 0u), "cannot write %s", argv[2]);
        printf("wrote %s (vocabulary %d)\n", argv[2], VOCAB);
        return 0;
    }
    setvbuf(stdout, NULL, _IOLBF, 0);   /* in a pipe too: local_ci.sh stamps each line, a buffered suite came out as one silence before its first line */
    if (footprint_check()) return 1;
    for (int half = 0; half < 2; ++half) {
        setenv("RL_QWEN4_KV_F16", half ? "1" : "0", 1);
        rl_kv_set_half(half);
        half_tie_rel = half ? 1e-3f : 0.0f;   /* the model-free kernel self-tests open no backend */
        printf("=== K and V in %s ===\n", half ? "half (RL_QWEN4_KV_F16=1)" : "float32");
        if (suite()) return 1;
    }
    return 0;
}
