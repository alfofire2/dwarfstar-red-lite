/*
 * dev86: redlite-qwen4, the Qwen4-35B-A3B CPU reference as a tool.
 *   audit  MODEL                                  hyper-parameters, layer kinds and tensor types
 *   parity MODEL --tokens IDS --ref DUMP          compare with a llama.cpp dump (redlite-ref-llama-qwen4 logits --out);
 *          [--ref-from N]                         the dump starts at token N (the oracle's --dump-from)
 *          [--router-ref FILE]                    llama.cpp's top-k ids of every layer and token (the oracle's --router-out,
 *                                                 written from token 0): a router near-tie follows llama.cpp and is counted,
 *                                                 any other difference of the expert sets fails
 *          [--sel-ref FILE]                       the same for the blocks the attention keeps (the oracle's --sel-out);
 *                                                 there a near-tie is a swap within 5e-4 of the best block's score
 *   greedy MODEL --tokens IDS --max-tokens N      greedy continuation as token ids
 *   metal-parity MODEL --tokens IDS               the Metal backend against the CPU reference on the same tokens (macOS):
 *          [--cache-mib N] [--max-tokens N]       per-layer error, router and block-choice equality, expert bytes read,
 *                                                 ms per token; --max-tokens continues greedily on the Metal logits
 *   selftest                                      model-free checks (the n-gram hash)
 * The dump holds, per token: [hidden] embedding, [n_layer][hc * hidden] residual streams, [hidden] final read,
 * [vocab] logits, all float32.
 */

#include "redlite_native_qwen4.h"
#include "redlite_native_quant_cpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *arg_value(int argc, char **argv, const char *name, const char *fallback) {
    for (int i = 2; i + 1 < argc; ++i) if (strcmp(argv[i], name) == 0) return argv[i + 1];
    return fallback;
}

static uint32_t parse_tokens(const char *s, uint32_t *out, uint32_t cap) {
    uint32_t n = 0;
    while (s && *s && n < cap) {
        char *end = NULL;
        const unsigned long v = strtoul(s, &end, 10);
        if (end == s) break;
        out[n++] = (uint32_t)v;
        s = *end == ',' ? end + 1 : end;
    }
    return n;
}

static uint32_t argmax(const float *x, uint32_t n) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < n; ++i) if (x[i] > x[best]) best = i;
    return best;
}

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
    printf("redlite-qwen4 selftest: OK (IQ4_NL, BF16, n-gram hash)\n");
    return 0;
}

#ifdef RL_QWEN4_METAL
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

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

/* The Metal backend against the CPU reference, each with its own state, on the same tokens. The reference follows
 * Metal's experts and blocks where they differ by a near-tie (float32 on the GPU, double on the CPU) and counts it;
 * any other difference of the sets fails. */
static int metal_parity(rl_qwen4 *m, const uint32_t *tokens, uint32_t n_tokens, uint32_t max_new, uint32_t cache_mib) {
    const rl_qwen4_info *in = rl_qwen4_get_info(m);
    char err[512] = "";
    const size_t W = (size_t)in->hc * in->hidden, n_route = (size_t)in->n_layer * in->top_k;
    const uint32_t n_top = in->idx_top_k / in->kpool, total = n_tokens + max_new;
    float *lay_c = (float *)malloc((size_t)in->n_layer * W * sizeof(float)), *lay_m = (float *)malloc((size_t)in->n_layer * W * sizeof(float));
    float *fin_c = (float *)malloc((size_t)in->hidden * sizeof(float)), *fin_m = (float *)malloc((size_t)in->hidden * sizeof(float));
    float *log_c = (float *)malloc((size_t)in->vocab * sizeof(float)), *log_m = (float *)malloc((size_t)in->vocab * sizeof(float));
    uint32_t *ids_m = (uint32_t *)malloc(n_route * sizeof(uint32_t));
    int32_t *sel_m = (int32_t *)malloc((size_t)in->n_attention * n_top * sizeof(int32_t));
    double *layer_worst = (double *)calloc(in->n_layer, sizeof(double));
    if (!lay_c || !lay_m || !fin_c || !fin_m || !log_c || !log_m || !ids_m || !sel_m || !layer_worst || !n_tokens) {
        fprintf(stderr, "metal-parity needs --tokens\n"); return 2;
    }
    const double open0 = now_ms();
    if (!rl_qwen4_metal_open(m, cache_mib, err, sizeof(err))) { fprintf(stderr, "Metal open failed: %s\n", err); return 1; }
    printf("Metal backend open in %.0f ms (expert cache %u MiB)\n", now_ms() - open0, cache_mib);
    uint32_t ties = 0, mismatches = 0, sel_ties = 0, sel_mismatches = 0, argmax_fail = 0, next = 0, done = 0;
    double worst_logit = 0.0, worst_layer_rel = 0.0, ms_m = 0.0, ms_c = 0.0;
    uint64_t bytes_before = 0, bytes_last = 0;
    int rc = 0;
    for (uint32_t i = 0; i < total; ++i) {
        const uint32_t tok = i < n_tokens ? tokens[i] : next;
        rl_qwen4_trace tm, tc;
        rl_qwen4_metal_stats st;
        memset(&tm, 0, sizeof(tm)); memset(&tc, 0, sizeof(tc));
        tm.layers = lay_m; tm.final_norm = fin_m; tm.router_ids = ids_m; tm.sel_out = sel_m;
        const double t0 = now_ms();
        if (!rl_qwen4_metal_step(m, tok, log_m, &tm, err, sizeof(err))) { fprintf(stderr, "Metal step %u failed: %s\n", i, err); rc = 1; break; }
        const double t1 = now_ms();
        rl_qwen4_metal_get_stats(m, &st);
        bytes_last = st.ssd_bytes - bytes_before; bytes_before = st.ssd_bytes;
        tc.layers = lay_c; tc.final_norm = fin_c;
        tc.router_ref = (const int32_t *)ids_m; tc.router_tie_rel = 1e-4f;
        tc.sel_ref = sel_m; tc.sel_tie_rel = 5e-4f;
        if (!rl_qwen4_cpu_step(m, tok, log_c, &tc, err, sizeof(err))) { fprintf(stderr, "CPU step %u failed: %s\n", i, err); rc = 1; break; }
        const double t2 = now_ms();
        if (i) { ms_m += t1 - t0; ms_c += t2 - t1; }   /* the first token pays the first expert loads and page faults */
        ties += tc.router_ties; mismatches += tc.router_mismatches; sel_ties += tc.sel_ties; sel_mismatches += tc.sel_mismatches;
        double rel = 0.0, layer_rel = 0.0, final_rel = 0.0, logit_rel = 0.0;
        uint32_t layer_at = 0;
        for (uint32_t l = 0; l < in->n_layer; ++l) {
            max_diff(lay_m + (size_t)l * W, lay_c + (size_t)l * W, W, &rel);
            if (rel > layer_worst[l]) layer_worst[l] = rel;
            if (rel > layer_rel) { layer_rel = rel; layer_at = l; }
        }
        max_diff(fin_m, fin_c, in->hidden, &final_rel);
        const double d_logit = max_diff(log_m, log_c, in->vocab, &logit_rel);
        const uint32_t a = argmax(log_m, in->vocab), b = argmax(log_c, in->vocab);
        printf("token[%u]=%u attended %u | argmax Metal %u, CPU %u %s | layers worst rel %.2e at %u | final rel %.2e | logits max abs %.3e | Metal %.1f ms, CPU %.0f ms | expert bytes read %llu\n",
               i, tok, tm.attended, a, b, a == b ? "same" : "DIFFERENT", layer_rel, layer_at, final_rel, d_logit, t1 - t0, t2 - t1, (unsigned long long)bytes_last);
        if (tc.router_ties || tc.router_mismatches) printf("  router near-ties (the reference follows Metal) %u, expert set mismatches %u (largest gap %.2e)\n", tc.router_ties, tc.router_mismatches, (double)tc.router_gap);
        if (tc.sel_ties || tc.sel_mismatches) printf("  block choice near-ties (the reference follows Metal) %u, block set mismatches %u (largest gap %.2e of the best score)\n", tc.sel_ties, tc.sel_mismatches, (double)tc.sel_gap);
        if (d_logit > worst_logit) worst_logit = d_logit;
        if (layer_rel > worst_layer_rel) worst_layer_rel = layer_rel;
        argmax_fail += a != b;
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
        const int ok = argmax_fail == 0 && mismatches == 0 && sel_mismatches == 0 && worst_logit < 0.05 && worst_layer_rel < 0.01;
        printf("metal-parity: %s (%u tokens, argmax mismatches %u, worst logit abs %.3e, worst layer rel %.2e, router near-ties %u, expert set mismatches %u, block near-ties %u, block set mismatches %u)\n",
               ok ? "OK" : "FAILED", done, argmax_fail, worst_logit, worst_layer_rel, ties, mismatches, sel_ties, sel_mismatches);
        rc = ok ? 0 : 1;
    }
    rl_qwen4_metal_close(m);
    free(lay_c); free(lay_m); free(fin_c); free(fin_m); free(log_c); free(log_m); free(ids_m); free(sel_m); free(layer_worst);
    return rc;
}
#endif

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "selftest") == 0) return selftest();
    if (argc < 3) {
        fprintf(stderr, "usage: redlite-qwen4 audit|parity|greedy MODEL [--tokens IDS] [--ref DUMP] [--ref-from N] [--router-ref FILE] [--sel-ref FILE] [--max-tokens N] [--context N] [--threads N] [--ple FILE]\n"
                        "       redlite-qwen4 metal-parity MODEL --tokens IDS [--max-tokens N] [--cache-mib N] [--context N] [--threads N] [--ple FILE]\n"
                        "       redlite-qwen4 selftest\n");
        return 2;
    }
    const char *cmd = argv[1], *path = argv[2];
    char err[512] = "";
    uint32_t tokens[4096];
    const uint32_t n_tokens = parse_tokens(arg_value(argc, argv, "--tokens", ""), tokens, 4096u);
    const uint32_t max_new = (uint32_t)strtoul(arg_value(argc, argv, "--max-tokens", "0"), NULL, 10);
    uint32_t context = (uint32_t)strtoul(arg_value(argc, argv, "--context", "0"), NULL, 10);
    if (!context) context = n_tokens + max_new > 64u ? n_tokens + max_new : 64u;
    rl_qwen4 *m = NULL;
    if (!rl_qwen4_open(path, arg_value(argc, argv, "--ple", NULL), context, atoi(arg_value(argc, argv, "--threads", "0")), &m, err, sizeof(err))) {
        fprintf(stderr, "open failed: %s\n", err); return 1;
    }
    const rl_qwen4_info *in = rl_qwen4_get_info(m);
    int rc = 0;
    if (strcmp(cmd, "audit") == 0) {
        rl_qwen4_print_audit(m, stdout);
    } else if (strcmp(cmd, "greedy") == 0) {
        float *logits = (float *)malloc((size_t)in->vocab * sizeof(float));
        if (!logits || !n_tokens) { fprintf(stderr, "greedy needs --tokens\n"); rc = 2; }
        uint32_t next = 0;
        for (uint32_t i = 0; !rc && i < n_tokens + max_new; ++i) {
            const uint32_t tok = i < n_tokens ? tokens[i] : next;
            if (!rl_qwen4_cpu_step(m, tok, logits, NULL, err, sizeof(err))) { fprintf(stderr, "step %u failed: %s\n", i, err); rc = 1; break; }
            next = argmax(logits, in->vocab);
            if (i + 1u == n_tokens) printf("generated:");
            if (i + 1u >= n_tokens && i + 1u < n_tokens + max_new) { printf(" %u", next); fflush(stdout); }
        }
        printf("\n");
        free(logits);
    } else if (strcmp(cmd, "metal-parity") == 0) {
#ifdef RL_QWEN4_METAL
        rc = metal_parity(m, tokens, n_tokens, max_new, (uint32_t)strtoul(arg_value(argc, argv, "--cache-mib", "4096"), NULL, 10));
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
        double worst_logit = 0.0, worst_layer_rel = 0.0;
        uint32_t argmax_fail = 0, compared = 0;
        const uint32_t ref_from = (uint32_t)strtoul(arg_value(argc, argv, "--ref-from", "0"), NULL, 10);
        for (uint32_t i = 0; !rc && i < n_tokens; ++i) {
            memset(&trace, 0, sizeof(trace));
            trace.embed = mine; trace.layers = mine + in->hidden; trace.final_norm = trace.layers + (size_t)in->n_layer * W;
            float *logits = trace.final_norm + in->hidden;
            if (router_ref && route) {
                if (fread(route, sizeof(int32_t), n_route, router_ref) != n_route) { fprintf(stderr, "the router file ends before token %u\n", i); rc = 1; break; }
                trace.router_ref = route; trace.router_tie_rel = 1e-4f;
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
            const uint32_t a = argmax(logits, in->vocab), b = argmax(t_logits, in->vocab);
            printf("token[%u]=%u attended %u | argmax %u (llama.cpp %u) %s | embed %.2e | layers worst rel %.2e at %u | final rel %.2e | logits max abs %.3e | %.0f ms\n",
                   i, tokens[i], trace.attended, a, b, a == b ? "same" : "DIFFERENT", d_embed, layer_rel, layer_at, final_rel, d_logit,
                   trace.ms_recurrent + trace.ms_attention + trace.ms_ffn + trace.ms_hc + trace.ms_ple + trace.ms_output);
            if (first_bad != UINT32_MAX) printf("  first layer above 0.1%%: %u (%s)\n", first_bad, in->recurrent[first_bad] ? "Gated DeltaNet" : "attention");
            if (d_logit > worst_logit) worst_logit = d_logit;
            if (layer_rel > worst_layer_rel) worst_layer_rel = layer_rel;
            argmax_fail += a != b;
        }
        if (!rc) {
            /* llama.cpp runs this graph in float32 on the GPU and the reference in double on the CPU: the bound is on the drift, not on bits */
            const int ok = argmax_fail == 0 && mismatches == 0 && sel_mismatches == 0 && worst_logit < 0.05 && worst_layer_rel < 0.01;
            printf("parity: %s (%u tokens compared, argmax mismatches %u, worst logit abs %.3e, worst layer rel %.2e", ok ? "OK" : "FAILED",
                   compared, argmax_fail, worst_logit, worst_layer_rel);
            if (router_ref) printf(", router near-ties %u, expert set mismatches %u", ties, mismatches);
            if (sel_ref) printf(", sparse selections checked %u, near-ties %u, block set mismatches %u", sel_checked, sel_ties, sel_mismatches);
            printf(")\n");
            rc = ok ? 0 : 1;
        }
        if (ref) fclose(ref);
        if (router_ref) fclose(router_ref);
        if (sel_ref) fclose(sel_ref);
        free(route); free(sel);
        free(mine); free(theirs);
    } else {
        fprintf(stderr, "unknown command %s\n", cmd); rc = 2;
    }
    rl_qwen4_close(m);
    return rc;
}
