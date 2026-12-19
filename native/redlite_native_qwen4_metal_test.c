/*
 * dev86 stage 3b: model-free parity test of the Qwen4 Metal backend (redmetal_qwen4.m) against the CPU reference.
 * It writes a synthetic "qwen4exp" GGUF with the tensor types of the real files (dense tensors Q8_0 / Q6_K / Q5_K /
 * Q4_K / IQ4_XS / F32 / BF16 / F16 changing by layer, IQ4_NL embedding and n-gram table, a different routed-expert
 * type pair on each of 16 layers, RRRA four times, the n-gram embedding on layer 1), and steps the same tokens through
 * both backends, each with its own state.
 * It fails unless, at every token:
 *   - the router chose the same experts on every layer,
 *   - the attention kept the same blocks and attended the same number of positions (the positions go past the
 *     indexer's top-k, so the block choice runs, not only the dense path),
 *   - the residual streams after every layer, the final read and the logits agree within TOL of the largest value
 *     (the Metal backend computes in float32, the reference accumulates in double; the bound is on the drift after
 *     the whole stack, not per stage).
 * After a reset the Metal backend must reproduce its first run bit for bit.
 */

#include "redlite_native_qwen4.h"
#include "redlite_native_qwen4_fixture.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { H = 256, HC = 2, W = HC * H, VOCAB = 40, NE = 8, TOPK = 3, LAYERS = 16, N_ATT = 4, IDX_TOPK = 8, KPOOL = 2, STEPS = 40 };
#define TOL 1e-3

static const rl_qwen4_fixture fixture = { H, HC, 32u, VOCAB, NE, TOPK, 256u, 4u, 2u, 64u, 16u, 2u, 32u, IDX_TOPK, KPOOL, 4u, 64u, 2u, 4u,
                                          9u, 64u, LAYERS, 4u, 1u, 1 };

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

int main(int argc, char **argv) {
    char path[256], err[512] = "";
    if (argc == 3 && strcmp(argv[1], "--write") == 0) {   /* keep the synthetic model, e.g. for `redlite-qwen4 metal-parity` */
        CHECK(rl_qwen4_fixture_write(argv[2], "qwen4exp", &fixture, 0u), "cannot write %s", argv[2]);
        printf("wrote %s (vocabulary %d)\n", argv[2], VOCAB);
        return 0;
    }
    CHECK(rl_qwen4_fixture_temp_path(path, sizeof(path)), "cannot create a private temporary directory");
    CHECK(rl_qwen4_fixture_write(path, "qwen4exp", &fixture, 0u), "cannot write %s", path);
    rl_qwen4 *m = NULL;
    CHECK(rl_qwen4_open(path, NULL, STEPS, 4, &m, err, sizeof(err)), "open: %s", err);
    const rl_qwen4_info *in = rl_qwen4_get_info(m);
    CHECK(in->n_layer == LAYERS && in->n_attention == N_ATT && in->ple_layer == 1u && in->top_k == TOPK, "audited layout");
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
                CHECK(r <= TOL, "token %u: streams after layer %u (%s) differ by %.3e of the largest value", i, l, in->recurrent[l] ? "Gated DeltaNet" : "attention", r);
            }
            const double rf = rel_diff(fin_m, fin_c, H, NULL), rl = rel_diff(log_m, log_c, VOCAB, &worst_logit_abs);
            if (rf > worst_final) worst_final = rf;
            if (rl > worst_logit) worst_logit = rl;
            CHECK(rf <= TOL && rl <= TOL, "token %u: final read differs by %.3e, logits by %.3e", i, rf, rl);
        }
        CHECK(!rl_qwen4_metal_step(m, 0u, log_m, NULL, err, sizeof(err)), "a Metal step past the context must be refused");
        rl_qwen4_metal_reset(m);
        if (!pass) rl_qwen4_reset(m);
    }
    CHECK(!rl_qwen4_metal_step(m, VOCAB, log_m, NULL, err, sizeof(err)), "a token outside the vocabulary must be refused");
    CHECK(sparse_steps > 0u, "the block choice never ran");
    rl_qwen4_metal_stats st;
    rl_qwen4_metal_get_stats(m, &st);
    rl_qwen4_metal_close(m);
    rl_qwen4_close(m);

    /* a model whose routed experts are F32 has no Metal expert decoder: the backend must refuse it, not run it */
    rl_qwen4_fixture f32 = fixture;
    f32.quant = 0;
    CHECK(rl_qwen4_fixture_write(path, "qwen4exp", &f32, 0u), "rewrite");
    CHECK(rl_qwen4_open(path, NULL, STEPS, 1, &m, err, sizeof(err)), "open F32: %s", err);
    CHECK(!rl_qwen4_metal_open(m, 64u, err, sizeof(err)), "F32 routed experts must be refused by the Metal backend");
    rl_qwen4_close(m);
    rl_qwen4_fixture_temp_remove(path);

    printf("redlite-qwen4 Metal test: OK (synthetic qwen4exp GGUF, %d layers RRRA x 4 with the real files' tensor types; %d tokens CPU vs Metal,\n"
           "  %u of them past the indexer's top-k: router ids and kept blocks equal on every layer and token;\n"
           "  streams after a layer: worst %.2e of the largest value (layer %u, max abs %.2e), final read %.2e, logits %.2e (max abs %.2e); bound %.0e;\n"
           "  bit-identical after a reset; %llu GPU syncs over %llu tokens with tracing, %u float32 copies of %.2f MiB, expert cache %u of %u slots, %llu bytes read)\n",
           LAYERS, STEPS, sparse_steps, worst_layer, worst_layer_at, worst_abs, worst_final, worst_logit, worst_logit_abs, TOL,
           (unsigned long long)st.gpu_syncs, (unsigned long long)st.tokens, st.f32_copy_tensors, (double)st.f32_copy_bytes / 1048576.0,
           st.resident_slots, st.slot_capacity, (unsigned long long)st.ssd_bytes);
    return 0;
}
