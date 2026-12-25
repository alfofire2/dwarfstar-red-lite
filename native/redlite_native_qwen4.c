#define _FILE_OFFSET_BITS 64
#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE 1

/*
 * dev86: CPU reference of Qwen4-35B-A3B (see redlite_native_qwen4.h). Dot products accumulate in double, state is
 * float32. Every formula below follows llama.cpp's src/models/qwen4exp.cpp (and its delta-net and RoPE ops) at the
 * Qwen4 pin; `redlite-qwen4 parity` compares the result with a dump of that implementation.
 */

#include "redlite_native_qwen4_private.h"
#include "redlite_native_quant_cpu.h"
#include "redlite_native_iq3.h"

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#ifdef __APPLE__
#include <sys/mman.h>
#endif
#include <time.h>

static double q4_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static double q4_sigmoid(double x) {
    if (x >= 0.0) return 1.0 / (1.0 + exp(-x));
    const double z = exp(x);
    return z / (1.0 + z);
}

static double q4_silu(double x) { return x * q4_sigmoid(x); }

static double q4_softplus(double x) {
    if (x > 20.0) return x;
    if (x < -20.0) return exp(x);
    return log1p(exp(x));
}

/* ---- tensors ---- */

static int q4_bind(const rl_gguf_model *g, int layer, const char *suffix, uint64_t ncols, uint64_t rows, q4_mat *out,
        char *error, size_t cap) {
    const rl_gguf_tensor *t = layer < 0 ? rl_gguf_find(g, suffix) : rl_gguf_find_layer(g, (uint32_t)layer, suffix);
    if (!t) { snprintf(error, cap, "tensor %s missing (layer %d)", suffix, layer); return 0; }
    uint64_t r = 1;
    for (uint32_t d = 1; d < t->n_dims; ++d) {
        if (t->shape[d] && r > UINT64_MAX / t->shape[d]) { snprintf(error, cap, "tensor %s: shape overflow", t->name); return 0; }
        r *= t->shape[d];
    }
    const size_t rb = rl_gguf_row_bytes(t->ggml_type, t->shape[0]);
    if (t->shape[0] != ncols || r != rows || ncols > UINT32_MAX) {
        snprintf(error, cap, "tensor %s: expected %llu x %llu, found %llu x %llu", t->name, (unsigned long long)ncols,
                 (unsigned long long)rows, (unsigned long long)t->shape[0], (unsigned long long)r);
        return 0;
    }
    if (!rb || r > UINT64_MAX / rb || t->payload_bytes != r * rb || t->payload_bytes > t->span_bytes) {
        snprintf(error, cap, "tensor %s: unsupported type %s or truncated payload", t->name, rl_gguf_type_name(t->ggml_type));
        return 0;
    }
    out->data = rl_gguf_tensor_data(g, t);
    if (!out->data) { snprintf(error, cap, "tensor %s: not mapped", t->name); return 0; }
    out->type = t->ggml_type; out->ncols = (uint32_t)ncols; out->rows = rows; out->row_bytes = rb;
    return 1;
}

/* A small tensor as float32, dequantized once (norm weights, convolution kernels, biases). */
static int q4_floats(rl_qwen4 *m, int layer, const char *suffix, uint64_t ncols, uint64_t rows, const float **out,
        char *error, size_t cap) {
    q4_mat w;
    if (!q4_bind(&m->gguf, layer, suffix, ncols, rows, &w, error, cap)) return 0;
    if (ncols * rows > (1u << 24)) { snprintf(error, cap, "tensor %s is too large to copy", suffix); return 0; }
    if (m->n_owned == m->cap_owned) {
        const uint32_t ncap = m->cap_owned ? m->cap_owned * 2u : 256u;
        void **grown = (void **)realloc(m->owned, (size_t)ncap * sizeof(void *));
        if (!grown) { snprintf(error, cap, "out of memory"); return 0; }
        m->owned = grown; m->cap_owned = ncap;
    }
    float *f = (float *)malloc((size_t)(ncols * rows) * sizeof(float));
    if (!f) { snprintf(error, cap, "out of memory"); return 0; }
    m->owned[m->n_owned++] = f;
    for (uint64_t r = 0; r < rows; ++r)
        if (!rl_quant_dequant_row(w.type, w.data + r * w.row_bytes, w.ncols, NULL, f + r * ncols)) {
            snprintf(error, cap, "tensor %s: type %s cannot be dequantized here", suffix, rl_gguf_type_name(w.type));
            return 0;
        }
    *out = f;
    return 1;
}

/* ---- threaded rows: out[r] = dot(W[row0 + r], x) ---- */

typedef struct {
    const q4_mat *w;
    uint64_t row0;
    const float *x;
    float *out;
    uint32_t begin, end;
    int ok;
} q4_job;

static void *q4_rows_worker(void *arg) {
    q4_job *j = (q4_job *)arg;
    j->ok = 1;
    for (uint32_t r = j->begin; r < j->end; ++r) {
        double d = 0.0;
        if (!rl_quant_row_dot(j->w->type, j->w->data + (j->row0 + r) * j->w->row_bytes, j->x, j->w->ncols, NULL, &d)) { j->ok = 0; return NULL; }
        j->out[r] = (float)d;
    }
    return NULL;
}

static int q4_matvec_rows(const rl_qwen4 *m, const q4_mat *w, uint64_t row0, uint32_t rows, const float *x, float *out,
        char *error, size_t cap) {
    if (row0 + rows > w->rows) { snprintf(error, cap, "matvec rows out of range"); return 0; }
    int threads = m->threads;
    if ((uint64_t)rows * w->ncols < 65536u) threads = 1;   /* not worth a thread */
    if (threads > 64) threads = 64;
    if ((uint32_t)threads > rows) threads = (int)rows;
    if (threads < 1) threads = 1;
    q4_job jobs[64];
    pthread_t tids[64];
    int spawned[64] = {0};
    const uint32_t chunk = (rows + (uint32_t)threads - 1u) / (uint32_t)threads;
    for (int i = 0; i < threads; ++i) {
        jobs[i].w = w; jobs[i].row0 = row0; jobs[i].x = x; jobs[i].out = out; jobs[i].ok = 1;
        jobs[i].begin = (uint32_t)i * chunk > rows ? rows : (uint32_t)i * chunk;
        jobs[i].end = jobs[i].begin + chunk > rows ? rows : jobs[i].begin + chunk;
        if (i > 0) spawned[i] = pthread_create(&tids[i], NULL, q4_rows_worker, &jobs[i]) == 0;
    }
    q4_rows_worker(&jobs[0]);
    for (int i = 1; i < threads; ++i) if (!spawned[i]) q4_rows_worker(&jobs[i]);
    int ok = jobs[0].ok;
    for (int i = 1; i < threads; ++i) { if (spawned[i]) pthread_join(tids[i], NULL); ok = ok && jobs[i].ok; }
    if (!ok) { snprintf(error, cap, "matvec failed (type %s)", rl_gguf_type_name(w->type)); return 0; }
    return 1;
}

static int q4_matvec(const rl_qwen4 *m, const q4_mat *w, const float *x, float *out, char *error, size_t cap) {
    return q4_matvec_rows(m, w, 0u, (uint32_t)w->rows, x, out, error, cap);
}

/* ---- scalar pieces ---- */

/* out = x / sqrt(mean(x^2) + eps) * w  (ggml_rms_norm, then the weight) */
static void q4_rmsnorm(const float *x, const float *w, uint32_t n, float eps, float *out) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) ss += (double)x[i] * x[i];
    const double inv = 1.0 / sqrt(ss / n + (double)eps);
    for (uint32_t i = 0; i < n; ++i) out[i] = (float)((double)x[i] * inv * (w ? (double)w[i] : 1.0));
}

/* NeoX rotation of the first n_rot values (what ggml's interleaved M-RoPE reduces to for text: every position
 * component is the token position). theta advances by multiplication, as ggml's cache does. */
static void q4_rope(float *x, uint32_t n_rot, uint32_t position, float freq_base) {
    const uint32_t half = n_rot / 2u;
    const float theta_scale = powf(freq_base, -2.0f / (float)n_rot);
    float theta = (float)position;
    for (uint32_t i = 0; i < half; ++i) {
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = x[i], x1 = x[half + i];
        x[i] = x0 * c - x1 * s;
        x[half + i] = x0 * s + x1 * c;
        theta *= theta_scale;
    }
}

/* ---- hyper-connections ---- */

/* Read of the hc streams: mixed [hidden], and the write weights inject [hc] when the matrix carries them. */
static int q4_hc_read(const rl_qwen4 *m, const float *res, const float *gamma, const q4_mat *di, const q4_mat *up,
        float *mixed, float *inject, char *error, size_t cap) {
    const rl_qwen4_info *in = &m->info;
    const uint32_t H = in->hidden, hc = in->hc, rank = in->hc_rank;
    float *xn = (float *)malloc((size_t)hc * H * sizeof(float));
    float *lo = (float *)malloc((size_t)(rank + hc) * sizeof(float));
    float *gate = (float *)malloc((size_t)hc * H * sizeof(float));
    int ok = 0;
    if (!xn || !lo || !gate) { snprintf(error, cap, "hyper-connection scratch allocation failed"); goto done; }
    for (uint32_t s = 0; s < hc; ++s) q4_rmsnorm(res + (size_t)s * H, gamma + (size_t)s * H, H, in->rms_eps, xn + (size_t)s * H);
    if (!q4_matvec(m, di, xn, lo, error, cap)) goto done;        /* rows [0, rank): down; [rank, rank + hc): inject */
    for (uint32_t r = 0; r < (uint32_t)di->rows; ++r) lo[r] /= (float)hc;
    if (inject) for (uint32_t s = 0; s < hc; ++s) inject[s] = lo[rank + s];
    for (uint32_t r = 0; r < rank; ++r) lo[r] = (float)q4_silu(lo[r]);
    if (!q4_matvec(m, up, lo, gate, error, cap)) goto done;
    for (uint32_t i = 0; i < H; ++i) {
        double acc = 0.0;
        for (uint32_t s = 0; s < hc; ++s) acc += (double)xn[(size_t)s * H + i] * q4_sigmoid(gate[(size_t)s * H + i]);
        mixed[i] = (float)(acc / hc);
    }
    ok = 1;
done:
    free(xn); free(lo); free(gate);
    return ok;
}

/* Write of a block output: res_s += 2 * sigmoid(inject_s) * out */
static void q4_hc_write(const rl_qwen4_info *in, float *res, const float *inject, const float *out) {
    for (uint32_t s = 0; s < in->hc; ++s) {
        const float w = (float)(2.0 * q4_sigmoid(inject[s]));
        float *r = res + (size_t)s * in->hidden;
        for (uint32_t i = 0; i < in->hidden; ++i) r[i] += w * out[i];
    }
}

/* ---- Gated DeltaNet ---- */

static int q4_deltanet(rl_qwen4 *m, const q4_layer *t, const float *x, float *out, char *error, size_t cap) {
    const rl_qwen4_info *in = &m->info;
    const uint32_t S = in->d_state, nk = in->n_k_heads, nv = in->n_v_heads, d_conv = in->d_conv, ns = d_conv - 1u;
    const uint32_t key_dim = S * nk, value_dim = S * nv, channels = 2u * key_dim + value_dim;
    float *conv_state = m->conv + (size_t)t->index * channels * ns;
    float *rec_state = m->rec + (size_t)t->index * nv * S * S;
    float *qkvz = (float *)malloc((size_t)(channels + value_dim) * sizeof(float));
    float *ba = (float *)malloc((size_t)2u * nv * sizeof(float));
    float *cs = (float *)malloc((size_t)channels * sizeof(float));
    float *core = (float *)malloc((size_t)value_dim * sizeof(float));
    float *delta = (float *)malloc((size_t)S * sizeof(float));
    int ok = 0;
    if (!qkvz || !ba || !cs || !core || !delta) { snprintf(error, cap, "DeltaNet scratch allocation failed"); goto done; }
    /* rows [0, channels): q | k | v before the convolution; [channels, channels + value_dim): the output gate z */
    if (!q4_matvec(m, &t->qkvz, x, qkvz, error, cap) || !q4_matvec(m, &t->ba, x, ba, error, cap)) goto done;
    const float *z = qkvz + channels;

    /* causal convolution over [state, new], SiLU; the state keeps the last d_conv - 1 inputs */
    for (uint32_t c = 0; c < channels; ++c) {
        float *st = conv_state + (size_t)c * ns;
        const float *kernel = t->conv + (size_t)c * d_conv;
        double acc = (double)qkvz[c] * kernel[ns];
        for (uint32_t j = 0; j < ns; ++j) acc += (double)st[j] * kernel[j];
        cs[c] = (float)q4_silu(acc);
        for (uint32_t j = 0; j + 1u < ns; ++j) st[j] = st[j + 1u];
        st[ns - 1u] = qkvz[c];
    }
    /* q and k: x / sqrt(sum(x^2) + eps) per key head */
    for (uint32_t h = 0; h < 2u * nk; ++h) {
        float *v = cs + (size_t)h * S;
        double ss = 0.0;
        for (uint32_t j = 0; j < S; ++j) ss += (double)v[j] * v[j];
        const double inv = 1.0 / sqrt(ss + (double)in->rms_eps);
        for (uint32_t j = 0; j < S; ++j) v[j] = (float)((double)v[j] * inv);
    }
    const float *q = cs, *k = cs + key_dim, *v = cs + 2u * key_dim;
    const float scale = 1.0f / sqrtf((float)S);
    for (uint32_t h = 0; h < nv; ++h) {
        const uint32_t kh = h % nk;                          /* tiled pairing (ggml_gated_delta_net) */
        const float *qh = q + (size_t)kh * S, *khv = k + (size_t)kh * S, *vh = v + (size_t)h * S;
        float *mh = rec_state + (size_t)h * S * S, *oh = core + (size_t)h * S;
        const float beta = (float)q4_sigmoid(ba[h]);
        const float decay = expf((float)(q4_softplus((double)ba[nv + h] + t->dt[h]) * (double)t->a[h]));
        for (size_t i = 0; i < (size_t)S * S; ++i) mh[i] *= decay;
        for (uint32_t j = 0; j < S; ++j) {
            float sum = 0.0f;
            const float *row = mh + (size_t)j * S;
            for (uint32_t i = 0; i < S; ++i) sum += row[i] * khv[i];
            delta[j] = (vh[j] - sum) * beta;
        }
        for (uint32_t j = 0; j < S; ++j) { float *row = mh + (size_t)j * S; const float d = delta[j]; for (uint32_t i = 0; i < S; ++i) row[i] += khv[i] * d; }
        for (uint32_t j = 0; j < S; ++j) {
            float sum = 0.0f;
            const float *row = mh + (size_t)j * S;
            for (uint32_t i = 0; i < S; ++i) sum += row[i] * qh[i];
            oh[j] = sum * scale;
        }
    }
    /* RMSNorm per value head, times sigmoid(z) (Qwen3-Next used SiLU), then the output projection */
    for (uint32_t h = 0; h < nv; ++h) {
        float *y = core + (size_t)h * S;
        q4_rmsnorm(y, t->ssm_norm, S, in->rms_eps, y);
        for (uint32_t i = 0; i < S; ++i) y[i] = (float)((double)y[i] * q4_sigmoid(z[(size_t)h * S + i]));
    }
    ok = q4_matvec(m, &t->ssm_out, core, out, error, cap);
done:
    free(qkvz); free(ba); free(cs); free(core); free(delta);
    return ok;
}

/* ---- attention with the learned selection ---- */

int q4_scored_cmp(const void *a, const void *b) {
    const q4_scored *x = (const q4_scored *)a, *y = (const q4_scored *)b;
    if (x->score != y->score) return x->score > y->score ? -1 : 1;
    return x->pool < y->pool ? -1 : x->pool > y->pool;
}

/* The tokens position p attends: every finished block while there are at most idx_top_k / kpool of them, else the
 * best-scored ones, and always the tokens after the last finished block (p included). Returns the count. */
static int q4_select(rl_qwen4 *m, const q4_layer *t, const float *x, uint32_t *cells, uint32_t *n_cells, rl_qwen4_trace *trace,
        char *error, size_t cap) {
    const rl_qwen4_info *in = &m->info;
    const uint32_t D = in->idx_dim, kpool = in->kpool, p = m->position;
    float *raw = m->idx_raw + ((size_t)t->index * in->context + p) * D;
    if (!q4_matvec(m, &t->idx_k, x, raw, error, cap)) return 0;
    float *pool = m->idx_pool + (size_t)t->index * (in->context / kpool) * D;
    if ((p + 1u) % kpool == 0u) {             /* this token finishes block p / kpool: mean, norm, rotate to its first token */
        float *dst = pool + (size_t)(p / kpool) * D;
        for (uint32_t i = 0; i < D; ++i) {
            double acc = 0.0;
            for (uint32_t j = 0; j < kpool; ++j) acc += (double)raw[(ptrdiff_t)i - (ptrdiff_t)j * D];
            dst[i] = (float)(acc / kpool);
        }
        q4_rmsnorm(dst, t->idx_k_norm, D, in->rms_eps, dst);
        q4_rope(dst, in->rope_dims, p + 1u - kpool, in->rope_freq_base);
    }
    const uint32_t n_vis = (p + 1u) / kpool, n_top = in->idx_top_k / kpool;
    uint32_t n = 0;
    if (trace && trace->sel_out) trace->sel_out[(size_t)t->index * n_top] = -1;   /* everything is attended */
    if (n_vis <= n_top) {
        for (uint32_t c = 0; c <= p; ++c) cells[n++] = c;
        *n_cells = n;
        return 1;
    }
    const uint32_t heads = in->idx_heads;
    float *qi = (float *)malloc((size_t)heads * D * sizeof(float));
    q4_scored *scored = (q4_scored *)malloc((size_t)n_vis * sizeof(q4_scored));
    if (!qi || !scored || !q4_matvec(m, &t->idx_q, x, qi, error, cap)) {
        if (qi && scored) { free(qi); free(scored); return 0; }
        free(qi); free(scored); snprintf(error, cap, "indexer scratch allocation failed"); return 0;
    }
    for (uint32_t h = 0; h < heads; ++h) {
        q4_rmsnorm(qi + (size_t)h * D, t->idx_q_norm, D, in->rms_eps, qi + (size_t)h * D);
        q4_rope(qi + (size_t)h * D, in->rope_dims, p, in->rope_freq_base);
    }
    const double scale = 1.0 / sqrt((double)D);
    for (uint32_t b = 0; b < n_vis; ++b) {
        const float *kb = pool + (size_t)b * D;
        double total = 0.0;
        for (uint32_t h = 0; h < heads; ++h) {
            double dot = 0.0;
            const float *qh = qi + (size_t)h * D;
            for (uint32_t i = 0; i < D; ++i) dot += (double)qh[i] * kb[i];
            if (dot > 0.0) total += dot;
        }
        scored[b].score = (float)(total * scale); scored[b].pool = b;
    }
    qsort(scored, n_vis, sizeof(q4_scored), q4_scored_cmp);
    const int32_t *ref = trace && trace->sel_ref ? trace->sel_ref + (size_t)t->index * n_top : NULL;
    if (ref && ref[0] >= 0) {   /* blocks at the boundary score that the other implementation resolved the other way */
        const float kth = scored[n_top - 1u].score, top = scored[0].score, tol = trace->sel_tie_rel * top;
        uint8_t *in_ref = (uint8_t *)calloc(n_vis, 1u);
        if (!in_ref) { free(qi); free(scored); snprintf(error, cap, "indexer scratch allocation failed"); return 0; }
        int valid = 1, differ = 0, tie = 1;
        for (uint32_t r = 0; r < n_top; ++r) { if (ref[r] < 0 || (uint32_t)ref[r] >= n_vis || in_ref[ref[r]]) { valid = 0; break; } in_ref[ref[r]] = 1u; }
        for (uint32_t r = 0; valid && r < n_vis; ++r) {
            if ((r < n_top) == (in_ref[scored[r].pool] != 0u)) continue;
            differ = 1; tie = tie && fabsf(scored[r].score - kth) <= tol;
            const float gap = fabsf(scored[r].score - kth);
            if (top > 0.0f && gap / top > trace->sel_gap) trace->sel_gap = gap / top;
            if (kth > 0.0f && gap / kth > trace->sel_gap_boundary) trace->sel_gap_boundary = gap / kth;
        }
        /* either way the other selection is used, so that one difference does not cause the next */
        if (valid && differ) for (uint32_t r = 0; r < n_top; ++r) scored[r].pool = (uint32_t)ref[r];
        if (!valid || (differ && !tie)) trace->sel_mismatches++;
        else if (differ) trace->sel_ties++;
        free(in_ref);
    }
    if (trace && trace->sel_out) for (uint32_t r = 0; r < n_top; ++r) trace->sel_out[(size_t)t->index * n_top + r] = (int32_t)scored[r].pool;
    for (uint32_t r = 0; r < n_top; ++r) for (uint32_t j = 0; j < kpool; ++j) cells[n++] = scored[r].pool * kpool + j;
    for (uint32_t c = n_vis * kpool; c <= p; ++c) cells[n++] = c;
    free(qi); free(scored);
    *n_cells = n;
    return 1;
}

static int q4_attention(rl_qwen4 *m, const q4_layer *t, const float *x, float *out, uint32_t *attended, rl_qwen4_trace *trace,
        char *error, size_t cap) {
    const rl_qwen4_info *in = &m->info;
    const uint32_t D = in->head_dim, nq = in->n_head, nkv = in->n_head_kv, kvw = nkv * D, p = m->position;
    float *kc = m->kcache + (size_t)t->index * in->context * kvw, *vc = m->vcache + (size_t)t->index * in->context * kvw;
    float *qfull = (float *)malloc((size_t)nq * 2u * D * sizeof(float));
    float *query = (float *)malloc((size_t)nq * D * sizeof(float));
    float *kraw = (float *)malloc((size_t)kvw * sizeof(float));
    float *gated = (float *)malloc((size_t)nq * D * sizeof(float));
    uint32_t *cells = (uint32_t *)malloc(((size_t)p + 1u) * sizeof(uint32_t));
    double *prob = (double *)malloc(((size_t)p + 1u) * sizeof(double));
    uint32_t n_cells = 0;
    int ok = 0;
    if (!qfull || !query || !kraw || !gated || !cells || !prob) { snprintf(error, cap, "attention scratch allocation failed"); goto done; }
    if (!q4_select(m, t, x, cells, &n_cells, trace, error, cap)) goto done;
    /* each query head holds [query | gate]; keys and queries are normed per head and rotated, values are stored raw */
    if (!q4_matvec(m, &t->q, x, qfull, error, cap) || !q4_matvec(m, &t->k, x, kraw, error, cap) ||
        !q4_matvec(m, &t->v, x, vc + (size_t)p * kvw, error, cap)) goto done;
    for (uint32_t h = 0; h < nq; ++h) {
        q4_rmsnorm(qfull + (size_t)h * 2u * D, t->q_norm, D, in->rms_eps, query + (size_t)h * D);
        q4_rope(query + (size_t)h * D, in->rope_dims, p, in->rope_freq_base);
    }
    for (uint32_t h = 0; h < nkv; ++h) {
        float *key = kc + (size_t)p * kvw + (size_t)h * D;
        q4_rmsnorm(kraw + (size_t)h * D, t->k_norm, D, in->rms_eps, key);
        q4_rope(key, in->rope_dims, p, in->rope_freq_base);
    }
    const double scale = 1.0 / sqrt((double)D);
    for (uint32_t h = 0; h < nq; ++h) {
        const uint32_t kvh = h / (nq / nkv);
        const float *qv = query + (size_t)h * D, *gate = qfull + (size_t)h * 2u * D + D;
        double max_score = -INFINITY, denom = 0.0;
        for (uint32_t c = 0; c < n_cells; ++c) {
            const float *kv = kc + (size_t)cells[c] * kvw + (size_t)kvh * D;
            double dot = 0.0;
            for (uint32_t i = 0; i < D; ++i) dot += (double)qv[i] * kv[i];
            prob[c] = dot * scale;
            if (prob[c] > max_score) max_score = prob[c];
        }
        for (uint32_t c = 0; c < n_cells; ++c) { prob[c] = exp(prob[c] - max_score); denom += prob[c]; }
        for (uint32_t i = 0; i < D; ++i) {
            double acc = 0.0;
            for (uint32_t c = 0; c < n_cells; ++c) acc += prob[c] * vc[(size_t)cells[c] * kvw + (size_t)kvh * D + i];
            gated[(size_t)h * D + i] = (float)(acc / denom * q4_sigmoid(gate[i]));
        }
    }
    *attended = n_cells;
    ok = q4_matvec(m, &t->o, gated, out, error, cap);
done:
    free(qfull); free(query); free(kraw); free(gated); free(cells); free(prob);
    return ok;
}

/* ---- MoE FFN ---- */

void q4_route(float *probs, uint32_t E, uint32_t K, uint32_t *ids) {
    float max_logit = probs[0];
    for (uint32_t e = 1; e < E; ++e) if (probs[e] > max_logit) max_logit = probs[e];
    double denom = 0.0;
    for (uint32_t e = 0; e < E; ++e) { probs[e] = expf(probs[e] - max_logit); denom += probs[e]; }
    for (uint32_t e = 0; e < E; ++e) probs[e] = (float)(probs[e] / denom);
    for (uint32_t r = 0; r < K; ++r) {
        uint32_t best = UINT32_MAX;
        for (uint32_t e = 0; e < E; ++e) {
            int taken = 0;
            for (uint32_t j = 0; j < r; ++j) if (ids[j] == e) taken = 1;
            if (!taken && (best == UINT32_MAX || probs[e] > probs[best])) best = e;
        }
        ids[r] = best;
    }
}

static int q4_ffn(rl_qwen4 *m, const q4_layer *t, const float *x, float *out, uint32_t *ids_out, const int32_t *ref_ids,
        rl_qwen4_trace *trace, char *error, size_t cap) {
    const rl_qwen4_info *in = &m->info;
    const uint32_t H = in->hidden, E = in->n_expert, K = in->top_k, F = in->ffn_exp, FS = in->ffn_shexp;
    const uint32_t FM = F > FS ? F : FS;
    float *probs = (float *)malloc((size_t)E * sizeof(float));
    float *gate = (float *)malloc((size_t)FM * sizeof(float));
    float *up = (float *)malloc((size_t)FM * sizeof(float));
    float *down = (float *)malloc((size_t)H * sizeof(float));
    double *acc = (double *)calloc(H, sizeof(double));
    uint32_t ids[RL_QWEN4_MAX_TOPK];
    int ok = 0;
    if (!probs || !gate || !up || !down || !acc) { snprintf(error, cap, "FFN scratch allocation failed"); goto done; }
    /* router: softmax over every expert, the top-k probabilities renormalized to sum 1 */
    if (!q4_matvec(m, &t->router, x, probs, error, cap)) goto done;
    q4_route(probs, E, K, ids);
    double wsum = 0.0;
    if (ref_ids && trace) {   /* a near-tie resolved the other way by the implementation we are compared with */
        const float kth = probs[ids[K - 1u]], tol = trace->router_tie_rel * kth;
        int differ = 0, tie = 1;
        for (uint32_t r = 0; r < K; ++r) {
            int mine_in_ref = 0, ref_in_mine = 0;
            if (ref_ids[r] < 0 || (uint32_t)ref_ids[r] >= E) { differ = 0; tie = 1; break; }
            for (uint32_t j = 0; j < K; ++j) { mine_in_ref |= ref_ids[j] == (int32_t)ids[r]; ref_in_mine |= ids[j] == (uint32_t)ref_ids[r]; }
            if (!mine_in_ref) { differ = 1; tie = tie && fabsf(probs[ids[r]] - kth) <= tol; }
            if (!ref_in_mine) {
                differ = 1; tie = tie && fabsf(probs[ref_ids[r]] - kth) <= tol;
                if (fabsf(probs[ref_ids[r]] - kth) / kth > trace->router_gap) trace->router_gap = fabsf(probs[ref_ids[r]] - kth) / kth;
            }
        }
        if (differ) for (uint32_t r = 0; r < K; ++r) ids[r] = (uint32_t)ref_ids[r];   /* either way: one difference must not cause the next */
        if (differ && tie) trace->router_ties++;
        else if (differ) trace->router_mismatches++;
    }
    for (uint32_t r = 0; r < K; ++r) { wsum += probs[ids[r]]; if (ids_out) ids_out[r] = ids[r]; }
    for (uint32_t r = 0; r < K; ++r) {
        const uint32_t e = ids[r];
        const double w = (double)probs[e] / wsum;
        if (!q4_matvec_rows(m, &t->gate_exps, (uint64_t)e * F, F, x, gate, error, cap) ||
            !q4_matvec_rows(m, &t->up_exps, (uint64_t)e * F, F, x, up, error, cap)) goto done;
        for (uint32_t i = 0; i < F; ++i) gate[i] = (float)(q4_silu(gate[i]) * (double)up[i]);
        if (!q4_matvec_rows(m, &t->down_exps, (uint64_t)e * H, H, gate, down, error, cap)) goto done;
        for (uint32_t i = 0; i < H; ++i) acc[i] += w * (double)down[i];
    }
    /* shared expert, scaled by sigmoid(gate_inp . x) */
    {
        float gi = 0.0f;
        if (!q4_matvec(m, &t->sh_gate, x, gate, error, cap) || !q4_matvec(m, &t->sh_up, x, up, error, cap)) goto done;
        for (uint32_t i = 0; i < FS; ++i) gate[i] = (float)(q4_silu(gate[i]) * (double)up[i]);
        if (!q4_matvec(m, &t->sh_down, gate, down, error, cap) || !q4_matvec(m, &t->sh_gate_inp, x, &gi, error, cap)) goto done;
        const double s = q4_sigmoid(gi);
        for (uint32_t i = 0; i < H; ++i) out[i] = (float)(acc[i] + (double)down[i] * s);
    }
    ok = 1;
done:
    free(probs); free(gate); free(up); free(down); free(acc);
    return ok;
}

/* ---- n-gram hash embedding ---- */

void rl_qwen4_ple_rows(const rl_qwen4_info *in, const uint64_t *mult, const uint64_t *off, const uint64_t *vocab,
        uint32_t token, const int32_t *prev, uint64_t *rows) {
    uint64_t ctx[RL_QWEN4_MAX_NGRAM];
    ctx[0] = token;
    int cut = 0;   /* a missing predecessor or an EOS ends the window: it and everything older read as EOS */
    for (uint32_t s = 1; s < in->ple_ngram; ++s) {
        const int32_t t = cut ? -1 : prev[s - 1u];
        cut = cut || t < 0 || t == in->ple_eos_id;
        ctx[s] = cut ? (uint64_t)in->ple_eos_id : (uint64_t)t;
    }
    for (uint32_t n = 2; n <= in->ple_ngram; ++n) {
        uint64_t mixed = ctx[0] * mult[0];
        for (uint32_t j = 1; j < n; ++j) mixed ^= ctx[j] * mult[j];
        for (uint32_t g = 0; g < in->ple_per_ngram; ++g) {
            const uint32_t h = (n - 2u) * in->ple_per_ngram + g;
            if (h >= RL_QWEN4_MAX_PLE_HEADS) return;   /* rl_qwen4_open refuses such a model; the buffers hold this many */
            rows[h] = mixed % vocab[h] + off[h];
        }
    }
}

static int q4_ple(rl_qwen4 *m, const q4_layer *t, uint32_t token, float *res, char *error, size_t cap) {
    const rl_qwen4_info *in = &m->info;
    const uint32_t H = in->hidden, hc = in->hc, W = hc * H, K = in->ple_conv_kernel, dil = in->ple_ngram, hist = (K - 1u) * dil;
    uint64_t rows[RL_QWEN4_MAX_PLE_HEADS];
    float *emb = (float *)malloc((size_t)in->ple_heads * in->ple_head_dim * sizeof(float));
    float *key = (float *)malloc((size_t)W * sizeof(float));
    float *value = (float *)malloc((size_t)H * sizeof(float));
    float *gated = (float *)malloc((size_t)W * sizeof(float));
    float *normed = (float *)malloc((size_t)W * sizeof(float));
    float *query = (float *)malloc((size_t)H * sizeof(float));
    int ok = 0;
    if (!emb || !key || !value || !gated || !normed || !query) { snprintf(error, cap, "PLE scratch allocation failed"); goto done; }
    rl_qwen4_ple_rows(in, m->ple_mult, m->ple_off, m->ple_vocab, token, m->prev, rows);
    for (uint32_t h = 0; h < in->ple_heads; ++h) {   /* the heads' rows side by side */
        if (rows[h] >= m->ple_table.rows ||
            !rl_quant_dequant_row(m->ple_table.type, m->ple_table.data + rows[h] * m->ple_table.row_bytes, in->ple_head_dim, NULL,
                                  emb + (size_t)h * in->ple_head_dim)) { snprintf(error, cap, "PLE row %llu unreadable", (unsigned long long)rows[h]); goto done; }
    }
    if (!q4_matvec(m, &t->ple_key, emb, key, error, cap) || !q4_matvec(m, &t->ple_value, emb, value, error, cap)) goto done;
    for (uint32_t s = 0; s < hc; ++s) {
        /* gate of the stream: sigmoid of the signed square root of key . query / sqrt(hidden), both normed per stream */
        q4_rmsnorm(key + (size_t)s * H, t->ple_norm_key + (size_t)s * H, H, in->rms_eps, key + (size_t)s * H);
        q4_rmsnorm(res + (size_t)s * H, t->ple_norm_query + (size_t)s * H, H, in->rms_eps, query);
        double dot = 0.0;
        for (uint32_t i = 0; i < H; ++i) dot += (double)key[(size_t)s * H + i] * query[i];
        dot /= sqrt((double)H);
        const double mag = sqrt(fabs(dot) < 1e-6 ? 1e-6 : fabs(dot));
        const double g = q4_sigmoid(dot > 0.0 ? mag : dot < 0.0 ? -mag : 0.0);
        for (uint32_t i = 0; i < H; ++i) gated[(size_t)s * H + i] = (float)((double)value[i] * g);
        q4_rmsnorm(gated + (size_t)s * H, t->ple_norm_conv + (size_t)s * H, H, in->rms_eps, normed + (size_t)s * H);
    }
    /* depthwise causal convolution dilated by the n-gram size: out[c] = sum_k w[c][k] * x[c][t - (K - 1 - k) * dil] */
    for (uint32_t c = 0; c < W; ++c) {
        const float *w = t->ple_conv + (size_t)c * K;
        double acc = (double)w[K - 1u] * normed[c];
        for (uint32_t k = 0; k + 1u < K; ++k) acc += (double)w[k] * m->ple_hist[(size_t)(hist - (K - 1u - k) * dil) * W + c];
        res[c] += gated[c] + (float)q4_silu(acc);
    }
    memmove(m->ple_hist, m->ple_hist + W, (size_t)(hist - 1u) * W * sizeof(float));
    memcpy(m->ple_hist + (size_t)(hist - 1u) * W, normed, (size_t)W * sizeof(float));
    ok = 1;
done:
    free(emb); free(key); free(value); free(gated); free(normed); free(query);
    return ok;
}

/* ---- one token ---- */

int rl_qwen4_cpu_step(rl_qwen4 *m, uint32_t token, float *logits, rl_qwen4_trace *trace, char *error, size_t cap) {
    const rl_qwen4_info *in = &m->info;
    const uint32_t H = in->hidden, hc = in->hc;
    if (token >= in->vocab) { snprintf(error, cap, "token %u outside the vocabulary", token); return 0; }
    if (m->position >= in->context) { snprintf(error, cap, "context of %u positions is full", in->context); return 0; }
    float *res = (float *)malloc((size_t)hc * H * sizeof(float));
    float *mixed = (float *)malloc((size_t)H * sizeof(float));
    float *branch = (float *)malloc((size_t)H * sizeof(float));
    float inject[RL_QWEN4_MAX_HC];
    int ok = 0;
    if (!res || !mixed || !branch) { snprintf(error, cap, "step scratch allocation failed"); goto done; }
    if (!rl_quant_dequant_row(m->token_embd.type, m->token_embd.data + (size_t)token * m->token_embd.row_bytes, H, NULL, res)) {
        snprintf(error, cap, "token embedding row unreadable"); goto done;
    }
    if (trace && trace->embed) memcpy(trace->embed, res, (size_t)H * sizeof(float));
    for (uint32_t s = 1; s < hc; ++s) memcpy(res + (size_t)s * H, res, (size_t)H * sizeof(float));

    for (uint32_t l = 0; l < in->n_layer; ++l) {
        const q4_layer *t = &m->layers[l];
        double t0 = q4_now_ms();
        if (l == in->ple_layer && in->ple_heads) {
            if (!q4_ple(m, t, token, res, error, cap)) goto done;
            if (trace) trace->ms_ple += q4_now_ms() - t0;
            t0 = q4_now_ms();
        }
        if (!q4_hc_read(m, res, t->hc_norm[0], &t->hc_di[0], &t->hc_up[0], mixed, inject, error, cap)) goto done;
        double t1 = q4_now_ms();
        if (t->recurrent) {
            if (!q4_deltanet(m, t, mixed, branch, error, cap)) goto done;
            if (trace) trace->ms_recurrent += q4_now_ms() - t1;
        } else {
            uint32_t attended = 0;
            if (!q4_attention(m, t, mixed, branch, &attended, trace, error, cap)) goto done;
            if (trace) { trace->ms_attention += q4_now_ms() - t1; trace->attended = attended; }
        }
        q4_hc_write(in, res, inject, branch);
        double t2 = q4_now_ms();
        if (!q4_hc_read(m, res, t->hc_norm[1], &t->hc_di[1], &t->hc_up[1], mixed, inject, error, cap)) goto done;
        double t3 = q4_now_ms();
        if (!q4_ffn(m, t, mixed, branch, trace && trace->router_ids ? trace->router_ids + (size_t)l * in->top_k : NULL,
                    trace && trace->router_ref ? trace->router_ref + (size_t)l * in->top_k : NULL, trace, error, cap)) goto done;
        q4_hc_write(in, res, inject, branch);
        if (trace) { trace->ms_ffn += q4_now_ms() - t3; trace->ms_hc += (t1 - t0) + (t3 - t2); }
        if (trace && trace->layers) memcpy(trace->layers + (size_t)l * hc * H, res, (size_t)hc * H * sizeof(float));
    }
    if (trace && trace->residual) memcpy(trace->residual, res, (size_t)hc * H * sizeof(float));
    {   /* the final read stands in for the output norm */
        const double t0 = q4_now_ms();
        if (!q4_hc_read(m, res, m->out_hc_norm, &m->out_hc_di, &m->out_hc_up, mixed, NULL, error, cap)) goto done;
        if (trace && trace->final_norm) memcpy(trace->final_norm, mixed, (size_t)H * sizeof(float));
        if (logits && !q4_matvec(m, &m->output, mixed, logits, error, cap)) goto done;
        if (trace) trace->ms_output += q4_now_ms() - t0;
    }
    for (uint32_t s = RL_QWEN4_MAX_NGRAM - 1u; s > 0; --s) m->prev[s] = m->prev[s - 1u];
    m->prev[0] = (int32_t)token;
    m->position++;
    ok = 1;
done:
    free(res); free(mixed); free(branch);
    return ok;
}

/* ---- the MTP block ---- */

int rl_qwen4_cpu_mtp_step(rl_qwen4 *m, const float *h, uint32_t token, uint32_t position, float *logits, float *h_out,
        rl_qwen4_trace *trace, char *error, size_t cap) {
    const rl_qwen4_info *in = &m->info;
    const uint32_t H = in->hidden, hc = in->hc, W = hc * H;
    if (!in->has_mtp) { snprintf(error, cap, "the model has no MTP block"); return 0; }
    if (token >= in->vocab) { snprintf(error, cap, "token %u outside the vocabulary", token); return 0; }
    if (position >= in->context) { snprintf(error, cap, "MTP position %u outside the context of %u", position, in->context); return 0; }
    const q4_layer *t = &m->layers[in->n_layer];
    float *res = (float *)malloc((size_t)W * sizeof(float));
    float *hn = (float *)malloc((size_t)W * sizeof(float));
    float *eh = (float *)malloc((size_t)2u * H * sizeof(float));
    float *mixed = (float *)malloc((size_t)H * sizeof(float));
    float *branch = (float *)malloc((size_t)H * sizeof(float));
    float inject[RL_QWEN4_MAX_HC];
    const uint32_t trunk_position = m->position;
    int ok = 0;
    if (!res || !hn || !eh || !mixed || !branch) { snprintf(error, cap, "MTP scratch allocation failed"); goto done; }
    if (!rl_quant_dequant_row(m->token_embd.type, m->token_embd.data + (size_t)token * m->token_embd.row_bytes, H, NULL, eh)) {
        snprintf(error, cap, "token embedding row unreadable"); goto done;
    }
    q4_rmsnorm(eh, m->mtp_enorm, H, in->rms_eps, eh);
    q4_rmsnorm(h, m->mtp_hnorm, W, in->rms_eps, hn);   /* one norm over all streams */
    for (uint32_t s = 0; s < hc; ++s) {
        memcpy(eh + H, hn + (size_t)s * H, (size_t)H * sizeof(float));
        if (!q4_matvec(m, &m->mtp_eh, eh, res + (size_t)s * H, error, cap)) goto done;
    }
    if (trace && trace->mtp_eh) memcpy(trace->mtp_eh, res, (size_t)W * sizeof(float));
    if (trace && trace->mtp_eh_ref) memcpy(res, trace->mtp_eh_ref, (size_t)W * sizeof(float));
    /* the attention reads its position from m->position: the block's own position for the length of the call */
    m->position = position;
    uint32_t attended = 0;
    ok = q4_hc_read(m, res, t->hc_norm[0], &t->hc_di[0], &t->hc_up[0], mixed, inject, error, cap) &&
         q4_attention(m, t, mixed, branch, &attended, NULL, error, cap);
    m->position = trunk_position;
    if (!ok) goto done;
    ok = 0;
    q4_hc_write(in, res, inject, branch);
    if (!q4_hc_read(m, res, t->hc_norm[1], &t->hc_di[1], &t->hc_up[1], mixed, inject, error, cap) ||
        !q4_ffn(m, t, mixed, branch, trace ? trace->router_ids : NULL, trace ? trace->router_ref : NULL, trace, error, cap)) goto done;
    q4_hc_write(in, res, inject, branch);
    if (h_out) memcpy(h_out, res, (size_t)W * sizeof(float));
    if (logits && (!q4_hc_read(m, res, m->mtp_head_norm, &m->mtp_head_di, &m->mtp_head_up, mixed, NULL, error, cap) ||
                   !q4_matvec(m, &m->output, mixed, logits, error, cap))) goto done;
    ok = 1;
done:
    free(res); free(hn); free(eh); free(mixed); free(branch);
    return ok;
}

/* ---- open / close ---- */

static int q4_meta(const rl_qwen4 *m, const char *key, uint64_t *out, uint32_t max, uint32_t min_count, uint32_t *count,
        char *error, size_t cap) {
    char full[160];
    uint32_t n = 0;
    snprintf(full, sizeof(full), "qwen4exp.%s", key);
    if (!rl_gguf_meta_u64s(m->gguf.path, full, out, max, &n, error, cap)) return 0;
    if (n < min_count) { snprintf(error, cap, "metadata %s: %u values, at least %u needed", full, n, min_count); return 0; }
    if (count) *count = n;
    return 1;
}

static size_t q4_state_floats(const rl_qwen4_info *in, size_t *conv, size_t *rec, size_t *kv, size_t *raw, size_t *pool, size_t *hist) {
    const size_t channels = (size_t)2u * in->d_state * in->n_k_heads + (size_t)in->d_state * in->n_v_heads;
    *conv = (size_t)in->n_recurrent * channels * (in->d_conv - 1u);
    *rec = (size_t)in->n_recurrent * in->n_v_heads * in->d_state * in->d_state;
    const size_t n_att = (size_t)in->n_attention + (in->has_mtp ? 1u : 0u);   /* the MTP block's attention state last */
    *kv = n_att * in->context * in->n_head_kv * in->head_dim;
    *raw = n_att * in->context * in->idx_dim;
    *pool = n_att * (in->context / in->kpool) * in->idx_dim;
    *hist = (size_t)(in->ple_conv_kernel - 1u) * in->ple_ngram * in->hc * in->hidden;
    return *conv + *rec + 2u * *kv + *raw + *pool + *hist;
}

/* Zero pages for the K/V and the indexer's keys: they cost memory only once the reference steps (the Metal backend has its
 * own). On macOS from the kernel and straight back to it: malloc keeps a freed block, counted as this process's memory, and
 * the calloc of the next open clears it, so the second open in a process paid for all of them, 6.4 GiB at 131072 positions
 * (dev88, redlite-qwen4-server --idle-unload). */
static float *q4_pages(size_t floats) {
    if (!floats) floats = 1u;
#ifdef __APPLE__
    if (floats > SIZE_MAX / sizeof(float)) return NULL;
    void *p = mmap(NULL, floats * sizeof(float), PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    return p == MAP_FAILED ? NULL : (float *)p;
#else
    return (float *)calloc(floats, sizeof(float));
#endif
}

static void q4_pages_free(float *p, size_t floats) {
#ifdef __APPLE__
    if (p) munmap(p, (floats ? floats : 1u) * sizeof(float));
#else
    (void)floats;
    free(p);
#endif
}

void rl_qwen4_reset(rl_qwen4 *m) {
    size_t conv, rec, kv, raw, pool, hist;
    q4_state_floats(&m->info, &conv, &rec, &kv, &raw, &pool, &hist);
    memset(m->conv, 0, conv * sizeof(float)); memset(m->rec, 0, rec * sizeof(float));
    /* the K/V and the indexer's keys are only read below the position (each block at positions it has stepped), so they need
     * no clearing: a write here would make every page of them resident, gigabytes at a long context (dev87) */
    memset(m->ple_hist, 0, hist * sizeof(float));
    for (uint32_t i = 0; i < RL_QWEN4_MAX_NGRAM; ++i) m->prev[i] = -1;
    m->position = 0;
}

void rl_qwen4_close(rl_qwen4 *m) {
    if (!m) return;
    for (uint32_t i = 0; i < m->n_owned; ++i) free(m->owned[i]);
    free(m->owned);
    free(m->conv); free(m->rec); free(m->ple_hist);
    if (m->kcache || m->vcache || m->idx_raw || m->idx_pool) {   /* allocated last: the info is complete */
        size_t conv, rec, kv, raw, pool, hist;
        q4_state_floats(&m->info, &conv, &rec, &kv, &raw, &pool, &hist);
        q4_pages_free(m->kcache, kv); q4_pages_free(m->vcache, kv); q4_pages_free(m->idx_raw, raw); q4_pages_free(m->idx_pool, pool);
    }
    if (m->ple_separate) rl_gguf_model_close(&m->ple_gguf);
    rl_gguf_model_close(&m->gguf);
    free(m);
}

const rl_qwen4_info *rl_qwen4_get_info(const rl_qwen4 *m) { return &m->info; }

static int q4_bind_layer(rl_qwen4 *m, uint32_t l, char *error, size_t cap) {
    const rl_qwen4_info *in = &m->info;
    const rl_gguf_model *g = &m->gguf;
    q4_layer *t = &m->layers[l];
    const int L = (int)l;
    const uint64_t H = in->hidden, W = (uint64_t)in->hc * H, S = in->d_state;
    const uint64_t key_dim = S * in->n_k_heads, value_dim = S * in->n_v_heads, channels = 2u * key_dim + value_dim;
    static const char *const hc_names[2][3] = {{"hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight"},
                                                {"hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight"}};
    for (int i = 0; i < 2; ++i)
        if (!q4_floats(m, L, hc_names[i][0], W, 1u, &t->hc_norm[i], error, cap) ||
            !q4_bind(g, L, hc_names[i][1], W, (uint64_t)in->hc_rank + in->hc, &t->hc_di[i], error, cap) ||
            !q4_bind(g, L, hc_names[i][2], in->hc_rank, W, &t->hc_up[i], error, cap)) return 0;
    if (t->recurrent) {
        if (!q4_bind(g, L, "attn_qkv_gate.weight", H, channels + value_dim, &t->qkvz, error, cap) ||
            !q4_bind(g, L, "ssm_beta_alpha.weight", H, 2u * in->n_v_heads, &t->ba, error, cap) ||
            !q4_bind(g, L, "ssm_out.weight", value_dim, H, &t->ssm_out, error, cap) ||
            !q4_floats(m, L, "ssm_conv1d.weight", in->d_conv, channels, &t->conv, error, cap) ||
            !q4_floats(m, L, "ssm_dt.bias", in->n_v_heads, 1u, &t->dt, error, cap) ||
            !q4_floats(m, L, "ssm_a", in->n_v_heads, 1u, &t->a, error, cap) ||
            !q4_floats(m, L, "ssm_norm.weight", S, 1u, &t->ssm_norm, error, cap)) return 0;
    } else {
        const uint64_t D = in->head_dim;
        if (!q4_bind(g, L, "attn_q.weight", H, 2u * D * in->n_head, &t->q, error, cap) ||
            !q4_bind(g, L, "attn_k.weight", H, D * in->n_head_kv, &t->k, error, cap) ||
            !q4_bind(g, L, "attn_v.weight", H, D * in->n_head_kv, &t->v, error, cap) ||
            !q4_bind(g, L, "attn_output.weight", D * in->n_head, H, &t->o, error, cap) ||
            !q4_bind(g, L, "indexer.q_proj.weight", H, (uint64_t)in->idx_heads * in->idx_dim, &t->idx_q, error, cap) ||
            !q4_bind(g, L, "indexer.k_proj.weight", H, in->idx_dim, &t->idx_k, error, cap) ||
            !q4_floats(m, L, "attn_q_norm.weight", D, 1u, &t->q_norm, error, cap) ||
            !q4_floats(m, L, "attn_k_norm.weight", D, 1u, &t->k_norm, error, cap) ||
            !q4_floats(m, L, "indexer.q_norm.weight", in->idx_dim, 1u, &t->idx_q_norm, error, cap) ||
            !q4_floats(m, L, "indexer.k_norm.weight", in->idx_dim, 1u, &t->idx_k_norm, error, cap)) return 0;
    }
    if (!q4_bind(g, L, "ffn_gate_inp.weight", H, in->n_expert, &t->router, error, cap) ||
        !q4_bind(g, L, "ffn_gate_exps.weight", H, (uint64_t)in->ffn_exp * in->n_expert, &t->gate_exps, error, cap) ||
        !q4_bind(g, L, "ffn_up_exps.weight", H, (uint64_t)in->ffn_exp * in->n_expert, &t->up_exps, error, cap) ||
        !q4_bind(g, L, "ffn_down_exps.weight", in->ffn_exp, H * in->n_expert, &t->down_exps, error, cap) ||
        !q4_bind(g, L, "ffn_gate_shexp.weight", H, in->ffn_shexp, &t->sh_gate, error, cap) ||
        !q4_bind(g, L, "ffn_up_shexp.weight", H, in->ffn_shexp, &t->sh_up, error, cap) ||
        !q4_bind(g, L, "ffn_down_shexp.weight", in->ffn_shexp, H, &t->sh_down, error, cap) ||
        !q4_bind(g, L, "ffn_gate_inp_shexp.weight", H, 1u, &t->sh_gate_inp, error, cap)) return 0;
    if (l == in->ple_layer && in->ple_heads) {
        if (!t->recurrent) { snprintf(error, cap, "the PLE layer %u is not a Gated DeltaNet layer", l); return 0; }
        if (!q4_bind(g, L, "ple_key.weight", H, W, &t->ple_key, error, cap) ||
            !q4_bind(g, L, "ple_value.weight", H, H, &t->ple_value, error, cap) ||
            !q4_floats(m, L, "ple_norm_key.weight", W, 1u, &t->ple_norm_key, error, cap) ||
            !q4_floats(m, L, "ple_norm_query.weight", W, 1u, &t->ple_norm_query, error, cap) ||
            !q4_floats(m, L, "ple_norm_conv.weight", W, 1u, &t->ple_norm_conv, error, cap) ||
            !q4_floats(m, L, "ple_conv1d.weight", in->ple_conv_kernel, W, &t->ple_conv, error, cap)) return 0;
    }
    return 1;
}

int rl_qwen4_open(const char *path, const char *ple_path, uint32_t context, int threads, rl_qwen4 **out, char *error, size_t cap) {
    if (!path || !out || !context) { snprintf(error, cap, "invalid Qwen4 open arguments"); return 0; }
    rl_qwen4 *m = (rl_qwen4 *)calloc(1, sizeof(*m));
    if (!m) { snprintf(error, cap, "out of memory"); return 0; }
    m->threads = threads > 0 ? threads : 8;
    m->gguf.fd = m->ple_gguf.fd = -1;
    rl_qwen4_info *in = &m->info;
    const rl_gguf_model *g = &m->gguf;
    if (!rl_gguf_model_open(path, &m->gguf, error, cap) || !rl_gguf_model_map(&m->gguf, error, cap)) goto fail;
    if (!g->architecture || strcmp(g->architecture, "qwen4exp") != 0) {
        snprintf(error, cap, "%s is not a Qwen4 model (architecture %s)", path, g->architecture ? g->architecture : "unknown"); goto fail;
    }
    if (g->context_length && context > g->context_length) {   /* dev87: positions the model was not made for */
        snprintf(error, cap, "a context of %u positions is more than the model's %u (qwen4exp.context_length)", context, g->context_length); goto fail;
    }
    uint64_t v[RL_QWEN4_MAX_LAYERS + 1u];
    uint32_t n = 0;
#define Q4_ONE(key, field) do { if (!q4_meta(m, key, v, 1u, 1u, NULL, error, cap)) goto fail; if (v[0] > 0x7fffffffu) { snprintf(error, cap, "metadata %s out of range", key); goto fail; } field = (uint32_t)v[0]; } while (0)
    uint32_t nextn = 0, block_count = g->n_layer;
    if (!q4_meta(m, "nextn_predict_layers", v, 1u, 0u, &n, error, cap)) goto fail;
    nextn = n ? (uint32_t)v[0] : 0u;
    if (nextn >= block_count || block_count - nextn > RL_QWEN4_MAX_LAYERS) { snprintf(error, cap, "unsupported layer count %u (MTP blocks %u)", block_count, nextn); goto fail; }
    in->n_layer = block_count - nextn;
    in->hidden = g->n_embd; in->n_expert = g->n_expert; in->top_k = g->n_expert_used; in->ffn_exp = g->n_ff_exp; in->ffn_shexp = g->n_ff_shexp;
    in->n_head = g->n_head; in->n_head_kv = g->n_head_kv; in->head_dim = g->key_length; in->rope_dims = g->rope_dims;
    in->d_conv = g->ssm_conv; in->d_state = g->ssm_state; in->n_k_heads = g->ssm_group; in->n_v_heads = g->ssm_dt_rank;
    in->rms_eps = g->rms_eps; in->rope_freq_base = g->rope_freq_base; in->eos_id = g->eos_id; in->context = context;
    Q4_ONE("hyper_connection.count", in->hc);
    Q4_ONE("hyper_connection.low_rank", in->hc_rank);
    Q4_ONE("attention.indexer.head_count", in->idx_heads);
    Q4_ONE("attention.indexer.key_length", in->idx_dim);
    Q4_ONE("attention.indexer.top_k", in->idx_top_k);
    Q4_ONE("ple.ngram_size", in->ple_ngram);
    Q4_ONE("ple.heads_per_ngram", in->ple_per_ngram);
    Q4_ONE("ple.conv_kernel", in->ple_conv_kernel);
    Q4_ONE("embedding_length_per_layer_input", in->ple_head_dim);
    { uint32_t eos = 0; Q4_ONE("ple.eos_token_id", eos); in->ple_eos_id = (int32_t)eos; }
    if (!q4_meta(m, "ple.layers", v, RL_QWEN4_MAX_LAYERS, 1u, &n, error, cap)) goto fail;
    if (n != 1u || v[0] >= in->n_layer) { snprintf(error, cap, "one PLE layer inside the trunk is supported, found %u", n); goto fail; }
    in->ple_layer = (uint32_t)v[0];
#undef Q4_ONE
    /* both factors come from the file: bound them before the product, which would wrap in 32 bits and pass the checks below */
    if (in->ple_ngram < 2u || in->ple_ngram > RL_QWEN4_MAX_NGRAM || !in->ple_per_ngram || in->ple_per_ngram > RL_QWEN4_MAX_PLE_HEADS) {
        snprintf(error, cap, "unsupported n-gram embedding: %u-grams, %u heads each", in->ple_ngram, in->ple_per_ngram); goto fail;
    }
    in->ple_heads = (in->ple_ngram - 1u) * in->ple_per_ngram;
    if (!in->hidden || !in->hc || in->hc > RL_QWEN4_MAX_HC || !in->hc_rank || !in->n_expert || !in->top_k ||
        in->top_k > RL_QWEN4_MAX_TOPK || in->top_k > in->n_expert || !in->ffn_exp || !in->ffn_shexp || !in->n_head ||
        !in->n_head_kv || in->n_head % in->n_head_kv || !in->head_dim || !in->rope_dims || (in->rope_dims & 1u) ||
        in->rope_dims > in->head_dim || !in->idx_heads || !in->idx_dim || in->rope_dims > in->idx_dim || in->d_conv < 2u ||
        !in->d_state || !in->n_k_heads || !in->n_v_heads || in->n_v_heads % in->n_k_heads ||
        in->ple_ngram < 2u || in->ple_ngram > RL_QWEN4_MAX_NGRAM || !in->ple_per_ngram || in->ple_heads > RL_QWEN4_MAX_PLE_HEADS ||
        in->ple_conv_kernel < 2u || (uint64_t)in->ple_heads * in->ple_head_dim != in->hidden || !(in->rms_eps > 0.0f) ||
        !(in->rope_freq_base > 1.0f)) {
        snprintf(error, cap, "unsupported Qwen4 hyper-parameters"); goto fail;
    }
    {   /* PLE hash constants */
        uint64_t tmp[RL_QWEN4_MAX_PLE_HEADS];
        if (!q4_meta(m, "ple.layer_multipliers", tmp, RL_QWEN4_MAX_NGRAM, in->ple_ngram, NULL, error, cap)) goto fail;
        memcpy(m->ple_mult, tmp, (size_t)in->ple_ngram * sizeof(uint64_t));
        if (!q4_meta(m, "ple.head_offsets", m->ple_off, RL_QWEN4_MAX_PLE_HEADS, in->ple_heads, NULL, error, cap) ||
            !q4_meta(m, "ple.head_vocab_sizes", m->ple_vocab, RL_QWEN4_MAX_PLE_HEADS, in->ple_heads, NULL, error, cap)) goto fail;
        for (uint32_t h = 0; h < in->ple_heads; ++h) if (!m->ple_vocab[h]) { snprintf(error, cap, "PLE head %u has no rows", h); goto fail; }
    }
    /* layer kinds, audited from the tensor names and checked against the metadata */
    {
        uint32_t n_meta = 0, n_ratio = 0;
        uint64_t ratios[RL_QWEN4_MAX_LAYERS + 1u];
        if (!q4_meta(m, "attention.recurrent_layers", v, RL_QWEN4_MAX_LAYERS + 1u, 0u, &n_meta, error, cap) ||
            !q4_meta(m, "attention.compress_ratios", ratios, RL_QWEN4_MAX_LAYERS + 1u, in->n_layer, &n_ratio, error, cap)) goto fail;
        for (uint32_t l = 0; l < in->n_layer; ++l) {
            const int rec = rl_gguf_find_layer(g, l, "ssm_conv1d.weight") != NULL, att = rl_gguf_find_layer(g, l, "attn_q.weight") != NULL;
            if (rec == att) { snprintf(error, cap, "layer %u is neither a Gated DeltaNet nor an attention layer", l); goto fail; }
            if (n_meta > l && (v[l] != 0) != rec) { snprintf(error, cap, "layer %u: tensors and attention.recurrent_layers disagree", l); goto fail; }
            in->recurrent[l] = (uint8_t)rec;
            m->layers[l].recurrent = rec;
            m->layers[l].index = rec ? in->n_recurrent++ : in->n_attention++;
            if (!rec) {
                if (!ratios[l] || ratios[l] > 64u || (in->kpool && ratios[l] != in->kpool)) { snprintf(error, cap, "layer %u: unsupported attention.compress_ratios", l); goto fail; }
                in->kpool = (uint32_t)ratios[l];
            }
        }
        if (!in->n_attention || !in->kpool || in->idx_top_k % in->kpool || in->idx_top_k < in->kpool) { snprintf(error, cap, "unsupported indexer top_k / block size"); goto fail; }
    }
    /* tensors */
    {
        const rl_gguf_tensor *te = rl_gguf_find(g, "token_embd.weight");
        if (!te || te->n_dims != 2u || te->shape[1] > 0x7fffffffu) { snprintf(error, cap, "token_embd.weight missing"); goto fail; }
        in->vocab = (uint32_t)te->shape[1];
        const uint64_t H = in->hidden, W = (uint64_t)in->hc * H;
        if (!q4_bind(g, -1, "token_embd.weight", H, in->vocab, &m->token_embd, error, cap) ||
            !q4_bind(g, -1, "output.weight", H, in->vocab, &m->output, error, cap) ||
            !q4_floats(m, -1, "output_hc_norm.weight", W, 1u, &m->out_hc_norm, error, cap) ||
            !q4_bind(g, -1, "output_hc_down.weight", W, in->hc_rank, &m->out_hc_di, error, cap) ||
            !q4_bind(g, -1, "output_hc_up.weight", in->hc_rank, W, &m->out_hc_up, error, cap)) goto fail;
        for (uint32_t l = 0; l < in->n_layer; ++l) if (!q4_bind_layer(m, l, error, cap)) goto fail;
        /* the MTP block, audited from its tensor names: an attention layer plus the nextn tensors */
        const uint32_t L = in->n_layer;
        if (nextn && rl_gguf_find_layer(g, L, "nextn.eh_proj.weight")) {
            if (!rl_gguf_find_layer(g, L, "attn_q.weight")) { snprintf(error, cap, "the MTP block %u is not an attention layer", L); goto fail; }
            m->layers[L].recurrent = 0;
            m->layers[L].index = in->n_attention;
            if (!q4_bind_layer(m, L, error, cap) ||
                !q4_bind(g, (int)L, "nextn.eh_proj.weight", 2u * H, H, &m->mtp_eh, error, cap) ||
                !q4_floats(m, (int)L, "nextn.enorm.weight", H, 1u, &m->mtp_enorm, error, cap) ||
                !q4_floats(m, (int)L, "nextn.hnorm.weight", W, 1u, &m->mtp_hnorm, error, cap) ||
                !q4_floats(m, (int)L, "nextn.hc_head_norm.weight", W, 1u, &m->mtp_head_norm, error, cap) ||
                !q4_bind(g, (int)L, "nextn.hc_head_down.weight", W, in->hc_rank, &m->mtp_head_di, error, cap) ||
                !q4_bind(g, (int)L, "nextn.hc_head_up.weight", in->hc_rank, W, &m->mtp_head_up, error, cap)) goto fail;
            in->has_mtp = 1u;
        }
    }
    /* the n-gram table: in the model file, in the given file, or in part 2 of a split GGUF */
    if (in->ple_heads) {
        const rl_gguf_model *pg = g;
        if (!rl_gguf_find(g, "per_layer_token_embd.weight")) {
            char derived[4096];
            if (!ple_path) {
                const char *tag = strstr(path, "-00001-of-");
                if (!tag || strlen(path) >= sizeof(derived)) { snprintf(error, cap, "per_layer_token_embd.weight is not in %s: pass the file that holds it", path); goto fail; }
                memcpy(derived, path, strlen(path) + 1u);
                derived[(tag - path) + 5] = '2';
                ple_path = derived;
            }
            if (!rl_gguf_model_open(ple_path, &m->ple_gguf, error, cap)) goto fail;
            m->ple_separate = 1;
            if (!rl_gguf_model_map(&m->ple_gguf, error, cap)) goto fail;
            pg = &m->ple_gguf;
        }
        const rl_gguf_tensor *pt = rl_gguf_find(pg, "per_layer_token_embd.weight");
        if (!pt || pt->n_dims != 2u || !q4_bind(pg, -1, "per_layer_token_embd.weight", in->ple_head_dim, pt->shape[1], &m->ple_table, error, cap)) {
            if (!pt || pt->n_dims != 2u) snprintf(error, cap, "per_layer_token_embd.weight missing");
            goto fail;
        }
        for (uint32_t h = 0; h < in->ple_heads; ++h)
            if (m->ple_off[h] > m->ple_table.rows || m->ple_vocab[h] > m->ple_table.rows - m->ple_off[h]) {
                snprintf(error, cap, "the PLE table has too few rows for head %u", h); goto fail;
            }
    }
    {
        size_t conv, rec, kv, raw, pool, hist;
        q4_state_floats(in, &conv, &rec, &kv, &raw, &pool, &hist);
        m->conv = (float *)malloc(conv * sizeof(float)); m->rec = (float *)malloc(rec * sizeof(float));
        m->kcache = q4_pages(kv); m->vcache = q4_pages(kv);
        m->idx_raw = q4_pages(raw); m->idx_pool = q4_pages(pool);
        m->ple_hist = (float *)malloc(hist * sizeof(float));
        if (!m->conv || !m->rec || !m->kcache || !m->vcache || !m->idx_raw || !m->idx_pool || !m->ple_hist) { snprintf(error, cap, "state allocation failed"); goto fail; }
        rl_qwen4_reset(m);
    }
    *out = m;
    return 1;
fail:
    rl_qwen4_close(m);
    return 0;
}

/* ---- audit ---- */

const q4_role q4_roles[] = {
    {"hc_attn_down_inject", offsetof(q4_layer, hc_di[0])}, {"hc_attn_up", offsetof(q4_layer, hc_up[0])},
    {"hc_ffn_down_inject", offsetof(q4_layer, hc_di[1])}, {"hc_ffn_up", offsetof(q4_layer, hc_up[1])},
    {"attn_qkv_gate", offsetof(q4_layer, qkvz)}, {"ssm_beta_alpha", offsetof(q4_layer, ba)}, {"ssm_out", offsetof(q4_layer, ssm_out)},
    {"attn_q", offsetof(q4_layer, q)}, {"attn_k", offsetof(q4_layer, k)}, {"attn_v", offsetof(q4_layer, v)},
    {"attn_output", offsetof(q4_layer, o)}, {"indexer.q_proj", offsetof(q4_layer, idx_q)}, {"indexer.k_proj", offsetof(q4_layer, idx_k)},
    {"ffn_gate_inp", offsetof(q4_layer, router)}, {"ffn_gate_shexp", offsetof(q4_layer, sh_gate)}, {"ffn_up_shexp", offsetof(q4_layer, sh_up)},
    {"ffn_down_shexp", offsetof(q4_layer, sh_down)}, {"ffn_gate_inp_shexp", offsetof(q4_layer, sh_gate_inp)},
    {"ple_key", offsetof(q4_layer, ple_key)}, {"ple_value", offsetof(q4_layer, ple_value)},
};
const uint32_t q4_n_roles = (uint32_t)(sizeof(q4_roles) / sizeof(q4_roles[0]));

int q4_metal_row_type(uint32_t t) { return t == 0u || t == 8u || t == 12u || t == 13u || t == 14u || t == 16u || rl_iq3_supported(t); }

int q4_metal_expert_types(uint32_t gate_up, uint32_t down) {
    const int lg = gate_up == 17u || gate_up == 29u, ld = down == 17u || down == 29u;
    return (lg || rl_iq3_group8_supported(gate_up)) && (ld || rl_iq3_group8_supported(down)) && !(lg && ld && gate_up != down);
}

/* One role over n matrices (those without data skipped): shape, types with their layer counts, size, and how the
 * Metal backend reads it ("CPU rows": only single rows are read, on the CPU). Adds its float32 copies to *copy. */
static void q4_audit_role(FILE *out, const char *name, const q4_mat *const *mats, uint32_t n, int cpu_rows, uint64_t *copy) {
    uint32_t types[8], count[8], nt = 0;
    const q4_mat *first = NULL;
    double bytes = 0.0;
    uint64_t f32 = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const q4_mat *w = mats[i];
        if (!w->data) continue;
        if (!first) first = w;
        bytes += (double)w->rows * (double)w->row_bytes;
        if (!cpu_rows && !q4_metal_row_type(w->type)) f32 += w->rows * w->ncols * sizeof(float);
        uint32_t k = 0;
        while (k < nt && types[k] != w->type) ++k;
        if (k == nt && nt < 8u) { types[nt] = w->type; count[nt++] = 0; }
        if (k < nt) count[k]++;
    }
    if (!first) return;
    char list[128] = "";
    for (uint32_t k = 0; k < nt; ++k) {
        const size_t len = strlen(list);
        snprintf(list + len, sizeof(list) - len, "%s%s x%u", k ? ", " : "", rl_gguf_type_name(types[k]), count[k]);
    }
    fprintf(out, "  %-20s %6u x %-9llu %-44s %9.2f MiB  ", name, first->ncols, (unsigned long long)first->rows, list, bytes / 1048576.0);
    if (cpu_rows) fprintf(out, "Metal: CPU rows\n");
    else if (f32) fprintf(out, "Metal: float32 copy %.2f MiB\n", (double)f32 / 1048576.0);
    else fprintf(out, "Metal: in place\n");
    *copy += f32;
}

void rl_qwen4_print_audit(const rl_qwen4 *m, FILE *out) {
    const rl_qwen4_info *in = &m->info;
    fprintf(out, "Qwen4: %u layers (%u Gated DeltaNet, %u attention), hidden %u, %u residual streams (rank %u), vocab %u\n",
            in->n_layer, in->n_recurrent, in->n_attention, in->hidden, in->hc, in->hc_rank, in->vocab);
    fprintf(out, "MoE: top-%u of %u experts of width %u, shared expert %u\n", in->top_k, in->n_expert, in->ffn_exp, in->ffn_shexp);
    fprintf(out, "attention: %u query / %u KV heads of %u, RoPE on %u; indexer %u heads of %u, %u tokens in blocks of %u\n",
            in->n_head, in->n_head_kv, in->head_dim, in->rope_dims, in->idx_heads, in->idx_dim, in->idx_top_k, in->kpool);
    fprintf(out, "DeltaNet: %u value / %u key heads of %u, kernel %u\n", in->n_v_heads, in->n_k_heads, in->d_state, in->d_conv);
    fprintf(out, "PLE: layer %u, %u rows of %u per token (%u-grams), convolution kernel %u, table %llu rows %s%s\n", in->ple_layer, in->ple_heads,
            in->ple_head_dim, in->ple_ngram, in->ple_conv_kernel, (unsigned long long)m->ple_table.rows, rl_gguf_type_name(m->ple_table.type),
            m->ple_separate ? " (separate file)" : "");
    fprintf(out, "layers:");
    for (uint32_t l = 0; l < in->n_layer; ++l) fprintf(out, "%s%c", l % 4u ? "" : " ", in->recurrent[l] ? 'R' : 'A');
    fprintf(out, "\n");
    double experts = 0.0, dense = 0.0;
    uint32_t no_decoder = 0;
    for (uint32_t l = 0; l < in->n_layer; ++l) {
        const q4_layer *t = &m->layers[l];
        const double e = (double)(t->gate_exps.rows * t->gate_exps.row_bytes + t->up_exps.rows * t->up_exps.row_bytes +
                                  t->down_exps.rows * t->down_exps.row_bytes);
        const int ok = t->gate_exps.type == t->up_exps.type && q4_metal_expert_types(t->gate_exps.type, t->down_exps.type);
        experts += e;
        no_decoder += ok ? 0u : 1u;
        fprintf(out, "layer %2u %c experts gate %-7s up %-7s down %-7s %8.1f KiB each%s\n", l, t->recurrent ? 'R' : 'A',
                rl_gguf_type_name(t->gate_exps.type), rl_gguf_type_name(t->up_exps.type), rl_gguf_type_name(t->down_exps.type),
                e / in->n_expert / 1024.0, ok ? "" : "  (no Metal expert decoder)");
        for (uint32_t r = 0; r < q4_n_roles; ++r) {
            const q4_mat *w = q4_role_mat(t, r);
            if (w->data) dense += (double)w->rows * (double)w->row_bytes;
        }
    }
    fprintf(out, "dense tensors, every layer (columns x rows, types with their layer counts):\n");
    uint64_t copy = 0;
    const q4_mat *mats[RL_QWEN4_MAX_LAYERS];
    for (uint32_t r = 0; r < q4_n_roles; ++r) {
        for (uint32_t l = 0; l < in->n_layer; ++l) mats[l] = q4_role_mat(&m->layers[l], r);
        q4_audit_role(out, q4_roles[r].name, mats, in->n_layer, 0, &copy);
    }
    const q4_mat *one;
    one = &m->out_hc_di; q4_audit_role(out, "output_hc_down", &one, 1u, 0, &copy);
    one = &m->out_hc_up; q4_audit_role(out, "output_hc_up", &one, 1u, 0, &copy);
    one = &m->output; q4_audit_role(out, "output", &one, 1u, 0, &copy);
    one = &m->token_embd; q4_audit_role(out, "token_embd", &one, 1u, 1, &copy);
    if (m->ple_table.data) { one = &m->ple_table; q4_audit_role(out, "per_layer_token_embd", &one, 1u, 1, &copy); }
    fprintf(out, "routed experts %.2f GiB, dense layer tensors %.2f GiB, PLE table %.2f GiB\n", experts / 1073741824.0, dense / 1073741824.0,
            (double)m->ple_table.rows * (double)m->ple_table.row_bytes / 1073741824.0);
    fprintf(out, "Metal backend by type: float32 copies of %.2f MiB (limit 4096 MiB), %u layers of routed experts without a decoder\n",
            (double)copy / 1048576.0, no_decoder);
}

uint32_t rl_qwen4_draft_rows(const uint32_t *ids, uint32_t n, uint32_t vocab, const uint32_t special[4]) {
    static int read; static long env = -1;   /* -1: unset = the rule */
    if (!read) { const char *e = getenv("RL_QWEN4_MTP_DRAFT_ROWS"); env = e && *e ? atol(e) : -1; read = 1; }
    if (env >= 0) return env == 0 || (unsigned long)env >= vocab ? 0u : (uint32_t)env;
    const uint32_t prefix = 98304u;
    if (vocab <= prefix) return 0u;
    uint32_t misses = 0;
    for (uint32_t i = 0; i < 32u && i < n; ++i) {
        const uint32_t id = ids[n - 1u - i];
        if (id < prefix || id == special[0] || id == special[1] || id == special[2] || id == special[3]) continue;
        if (++misses == 2u) return 0u;
    }
    return prefix;
}
