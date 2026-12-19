/*
 * dev86 stage 3b: Metal decode of Qwen4-35B-A3B, one token at a time with persistent state. The graph and every
 * formula are those of the CPU reference (redlite_native_qwen4.c); this file is checked against it, layer by layer
 * (redlite-qwen4-metal-test on a synthetic model, `redlite-qwen4 metal-parity` on a real one).
 *
 * What runs where:
 *   GPU  every matrix product (the engine's row kernels per quant type, on weights wrapped in place from the mapped
 *        file), the hyper-connection reads and writes, the Gated DeltaNet (convolution, recurrence, tail), the
 *        attention (indexer keys and scores, norms and rotations, scores, softmax, weighted values), the shared
 *        expert, the routed experts (bounded expert cache of redmetal_topk.m) and the n-gram embedding's gate and
 *        convolution;
 *   CPU  the token embedding row and the n-gram table rows (one dequantized row each, from the mapped files), the
 *        rotation's cos/sin of the position, the router's softmax and top-k, and the choice of the attended blocks.
 * GPU syncs per token: one per layer (the router's top-k decides which experts are loaded), one for the output head,
 * and one more per attention layer once there are more finished blocks than the indexer keeps (the block choice).
 * A layer's experts and its residual write are committed without waiting; the next layer queues behind them.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "redlite_native_qwen4_private.h"
#include "redmetal_engine_private.h"
#include "redlite_native_gguf.h"
#include "redlite_native_iq2_xxs.h"
#include "redlite_native_iq3.h"
#include "redlite_native_metal.h"
#include "redlite_native_model.h"
#include "redlite_native_quant_cpu.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static NSString * const kQwen4Source = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"static inline float q4_sigmoid(float x) { return 1.0f / (1.0f + exp(-clamp(x, -80.0f, 80.0f))); }\n"
"static inline float q4_silu(float x) { return x * q4_sigmoid(x); }\n"
/* G groups of n values, one threadgroup of 256 threads each. mode 0: y = x / sqrt(mean(x^2) + eps) * w;
 * mode 1: y = x / sqrt(sum(x^2) + eps). xs / ys / ws: distance between the groups in x, y and w (ws 0: one weight). */
"struct q4_rms_p { uint n, groups, xs, ys, ws, mode; float eps; };\n"
"kernel void q4_rms(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]], device float *y [[buffer(2)]], constant q4_rms_p &p [[buffer(3)]],\n"
"    uint gid [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]],\n"
"    ushort simd_lane [[thread_index_in_simdgroup]], ushort simd_id [[simdgroup_index_in_threadgroup]]) {\n"
"    threadgroup float partial[8];\n"
"    const uint g = gid / 256u;\n"
"    device const float *xg = x + g * p.xs; float ss = 0.0f;\n"
"    for (uint i = tid; i < p.n; i += 256u) ss = fma(xg[i], xg[i], ss);\n"
"    ss = simd_sum(ss); if (simd_lane == 0) partial[simd_id] = ss; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float total = 0.0f; for (uint k = 0; k < 8u; ++k) total += partial[k];\n"
"    device float *yg = y + g * p.ys;\n"
"    if (p.mode == 1u) { const float inv = rsqrt(total + p.eps); for (uint i = tid; i < p.n; i += 256u) yg[i] = xg[i] * inv; }\n"
"    else { const float inv = rsqrt(total / float(p.n) + p.eps); device const float *wg = w + g * p.ws; for (uint i = tid; i < p.n; i += 256u) yg[i] = xg[i] * inv * wg[i]; }\n"
"}\n"
/* ---- hyper-connections ---- */
/* rows [0, rank) of down_inject: silu(v / hc), the input of `up`; rows [rank, rank + hc): the write weights */
"kernel void q4_hc_lo(device float *lo [[buffer(0)]], device float *inject [[buffer(1)]], constant uint &rank [[buffer(2)]], constant uint &hc [[buffer(3)]],\n"
"    uint i [[thread_position_in_grid]]) {\n"
"    const float v = lo[i] / float(hc);\n"
"    if (i < rank) lo[i] = q4_silu(v); else inject[i - rank] = v;\n"
"}\n"
"kernel void q4_hc_mix(device const float *xn [[buffer(0)]], device const float *gate [[buffer(1)]], device float *mixed [[buffer(2)]],\n"
"    constant uint &H [[buffer(3)]], constant uint &hc [[buffer(4)]], uint i [[thread_position_in_grid]]) {\n"
"    float acc = 0.0f;\n"
"    for (uint s = 0; s < hc; ++s) acc += xn[s * H + i] * q4_sigmoid(gate[s * H + i]);\n"
"    mixed[i] = acc / float(hc);\n"
"}\n"
/* res_s += 2 * sigmoid(inject_s) * out, out = a (token mixer) or a + b * sigmoid(scalar) (routed + gated shared expert) */
"kernel void q4_hc_write(device float *res [[buffer(0)]], device const float *inject [[buffer(1)]], device const float *a [[buffer(2)]],\n"
"    device const float *b [[buffer(3)]], device const float *scalar [[buffer(4)]], constant uint &H [[buffer(5)]], constant uint &use_b [[buffer(6)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    const uint s = gid / H; const uint i = gid - s * H;\n"
"    float o = a[i];\n"
"    if (use_b != 0u) o += b[i] * q4_sigmoid(scalar[0]);\n"
"    res[gid] += 2.0f * q4_sigmoid(inject[s]) * o;\n"
"}\n"
/* ---- Gated DeltaNet ---- */
"struct q4_dn_p { uint S, nk, nv, d_conv; float eps, scale; };\n"
/* causal convolution over [state, new] of one channel, SiLU; the state keeps the last d_conv - 1 inputs */
"kernel void q4_dn_conv(device const float *qkvz [[buffer(0)]], device const float *kw [[buffer(1)]], device float *state [[buffer(2)]], device float *cs [[buffer(3)]],\n"
"    constant q4_dn_p &p [[buffer(4)]], uint c [[thread_position_in_grid]]) {\n"
"    const uint ns = p.d_conv - 1u; device float *st = state + c * ns; device const float *k = kw + c * p.d_conv;\n"
"    float acc = qkvz[c] * k[ns];\n"
"    for (uint j = 0; j < ns; ++j) acc += st[j] * k[j];\n"
"    cs[c] = q4_silu(acc);\n"
"    for (uint j = 0; j + 1u < ns; ++j) st[j] = st[j + 1u];\n"
"    st[ns - 1u] = qkvz[c];\n"
"}\n"
/* one thread per state row j of value head h (key head h % nk): M_j *= decay; delta = (v_j - M_j . k) * beta;
 * M_j += k * delta; out_j = M_j . q / sqrt(S). The rows of a head do not depend on one another. */
"kernel void q4_dn_state(device const float *cs [[buffer(0)]], device const float *ba [[buffer(1)]], device const float *dt [[buffer(2)]], device const float *a [[buffer(3)]],\n"
"    device float *rec [[buffer(4)]], device float *core [[buffer(5)]], constant q4_dn_p &p [[buffer(6)]], uint gid [[thread_position_in_grid]]) {\n"
"    const uint S = p.S; const uint h = gid / S; const uint j = gid - h * S; const uint kh = h % p.nk; const uint key_dim = S * p.nk;\n"
"    device const float *q = cs + kh * S; device const float *k = cs + key_dim + kh * S;\n"
"    const float v = cs[2u * key_dim + h * S + j];\n"
"    const float beta = q4_sigmoid(ba[h]);\n"
"    const float x = ba[p.nv + h] + dt[h];\n"
"    const float ex = exp(min(x, 20.0f));\n"
"    const float sp = x > 20.0f ? x : (x < -8.0f ? ex * (1.0f - 0.5f * ex) : log(1.0f + ex));\n"
"    const float decay = exp(sp * a[h]);\n"
"    device float *row = rec + (ulong(h) * S + j) * S;\n"
"    float sum = 0.0f;\n"
"    for (uint i = 0; i < S; ++i) { const float r = row[i] * decay; row[i] = r; sum += r * k[i]; }\n"
"    const float delta = (v - sum) * beta;\n"
"    float o = 0.0f;\n"
"    for (uint i = 0; i < S; ++i) { const float r = row[i] + k[i] * delta; row[i] = r; o += r * q[i]; }\n"
"    core[h * S + j] = o * p.scale;\n"
"}\n"
/* RMSNorm per value head, times sigmoid(z) */
"kernel void q4_dn_tail(device float *core [[buffer(0)]], device const float *norm [[buffer(1)]], device const float *z [[buffer(2)]],\n"
"    constant q4_dn_p &p [[buffer(3)]], uint h [[thread_position_in_grid]]) {\n"
"    const uint S = p.S; device float *y = core + h * S; device const float *zh = z + h * S;\n"
"    float ss = 0.0f;\n"
"    for (uint i = 0; i < S; ++i) ss = fma(y[i], y[i], ss);\n"
"    const float inv = rsqrt(ss / float(S) + p.eps);\n"
"    for (uint i = 0; i < S; ++i) y[i] = y[i] * inv * norm[i] * q4_sigmoid(zh[i]);\n"
"}\n"
/* ---- attention ---- */
"struct q4_at_p { uint D, nq, nkv, n_rot, kvw, n_cells, max_cells, idx_heads, idx_dim, kpool, n_vis; float eps, scale, idx_scale; };\n"
/* y = RMSNorm(x) * w, then the NeoX rotation of the first n_rot values by cs = cos[n_rot / 2], sin[n_rot / 2] */
"static inline void q4_norm_rope(device const float *x, device const float *w, device float *y, uint n, float eps, device const float *cs, uint n_rot) {\n"
"    float ss = 0.0f;\n"
"    for (uint i = 0; i < n; ++i) ss = fma(x[i], x[i], ss);\n"
"    const float inv = rsqrt(ss / float(n) + eps);\n"
"    for (uint i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];\n"
"    const uint hf = n_rot / 2u;\n"
"    for (uint i = 0; i < hf; ++i) { const float c = cs[i]; const float s = cs[hf + i]; const float x0 = y[i]; const float x1 = y[hf + i]; y[i] = x0 * c - x1 * s; y[hf + i] = x0 * s + x1 * c; }\n"
"}\n"
/* the pooled key of a finished block: mean of its kpool raw keys, normed, rotated to the block's first position */
"kernel void q4_idx_pool(device const float *raw [[buffer(0)]], device const float *norm [[buffer(1)]], device const float *cs [[buffer(2)]], device float *dst [[buffer(3)]],\n"
"    device float *mean [[buffer(4)]], constant q4_at_p &p [[buffer(5)]], uint t [[thread_position_in_grid]]) {\n"
"    if (t != 0u) return;\n"
"    const uint D = p.idx_dim;\n"
"    for (uint i = 0; i < D; ++i) { float acc = 0.0f; for (uint j = 0; j < p.kpool; ++j) acc += raw[j * D + i]; mean[i] = acc / float(p.kpool); }\n"
"    q4_norm_rope(mean, norm, dst, D, p.eps, cs, p.n_rot);\n"
"}\n"
"kernel void q4_idx_qprep(device float *qi [[buffer(0)]], device const float *norm [[buffer(1)]], device const float *cs [[buffer(2)]], constant q4_at_p &p [[buffer(3)]],\n"
"    uint h [[thread_position_in_grid]]) {\n"
"    q4_norm_rope(qi + h * p.idx_dim, norm, qi + h * p.idx_dim, p.idx_dim, p.eps, cs, p.n_rot);\n"
"}\n"
/* score of block b: sum over the indexer heads of the rectified dot product with the pooled key */
"kernel void q4_idx_score(device const float *qi [[buffer(0)]], device const float *pool [[buffer(1)]], device float *score [[buffer(2)]], constant q4_at_p &p [[buffer(3)]],\n"
"    uint b [[thread_position_in_grid]]) {\n"
"    const uint D = p.idx_dim; device const float *kb = pool + ulong(b) * D; float total = 0.0f;\n"
"    for (uint h = 0; h < p.idx_heads; ++h) { device const float *qh = qi + h * D; float d = 0.0f; for (uint i = 0; i < D; ++i) d = fma(qh[i], kb[i], d); total += max(d, 0.0f); }\n"
"    score[b] = total * p.idx_scale;\n"
"}\n"
/* threads [0, nq): the query of head t from [query | gate]; threads [nq, nq + nkv): the key of this position */
"kernel void q4_attn_prep(device const float *qfull [[buffer(0)]], device const float *kraw [[buffer(1)]], device const float *q_norm [[buffer(2)]], device const float *k_norm [[buffer(3)]],\n"
"    device const float *cs [[buffer(4)]], device float *query [[buffer(5)]], device float *key [[buffer(6)]], constant q4_at_p &p [[buffer(7)]], uint t [[thread_position_in_grid]]) {\n"
"    const uint D = p.D;\n"
"    if (t < p.nq) q4_norm_rope(qfull + t * 2u * D, q_norm, query + t * D, D, p.eps, cs, p.n_rot);\n"
"    else q4_norm_rope(kraw + (t - p.nq) * D, k_norm, key + (t - p.nq) * D, D, p.eps, cs, p.n_rot);\n"
"}\n"
"kernel void q4_attn_score(device const float *query [[buffer(0)]], device const float *kc [[buffer(1)]], device const uint *cells [[buffer(2)]], device float *sc [[buffer(3)]],\n"
"    constant q4_at_p &p [[buffer(4)]], uint gid [[thread_position_in_grid]]) {\n"
"    const uint h = gid / p.n_cells; const uint c = gid - h * p.n_cells; const uint kvh = h / (p.nq / p.nkv);\n"
"    device const float *q = query + h * p.D; device const float *k = kc + ulong(cells[c]) * p.kvw + kvh * p.D;\n"
"    float acc = 0.0f;\n"
"    for (uint i = 0; i < p.D; ++i) acc = fma(q[i], k[i], acc);\n"
"    sc[h * p.max_cells + c] = acc * p.scale;\n"
"}\n"
"kernel void q4_attn_soft(device float *sc [[buffer(0)]], constant q4_at_p &p [[buffer(1)]], uint h [[thread_position_in_grid]]) {\n"
"    device float *s = sc + h * p.max_cells; float mx = s[0]; float denom = 0.0f;\n"
"    for (uint c = 1; c < p.n_cells; ++c) mx = max(mx, s[c]);\n"
"    for (uint c = 0; c < p.n_cells; ++c) { const float e = exp(s[c] - mx); s[c] = e; denom += e; }\n"
"    for (uint c = 0; c < p.n_cells; ++c) s[c] = s[c] / denom;\n"
"}\n"
/* value i of head h: the attended values weighted by the probabilities, times sigmoid of the head's gate */
"kernel void q4_attn_out(device const float *sc [[buffer(0)]], device const float *vc [[buffer(1)]], device const uint *cells [[buffer(2)]], device const float *qfull [[buffer(3)]],\n"
"    device float *gated [[buffer(4)]], constant q4_at_p &p [[buffer(5)]], uint gid [[thread_position_in_grid]]) {\n"
"    const uint D = p.D; const uint h = gid / D; const uint i = gid - h * D; const uint kvh = h / (p.nq / p.nkv);\n"
"    device const float *s = sc + h * p.max_cells; float acc = 0.0f;\n"
"    for (uint c = 0; c < p.n_cells; ++c) acc = fma(s[c], vc[ulong(cells[c]) * p.kvw + kvh * D + i], acc);\n"
"    gated[gid] = acc * q4_sigmoid(qfull[h * 2u * D + D + i]);\n"
"}\n"
/* ---- shared expert ---- */
"kernel void q4_sh_act(device const float *g [[buffer(0)]], device const float *u [[buffer(1)]], device float *act [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"    act[i] = q4_silu(g[i]) * u[i];\n"
"}\n"
/* ---- n-gram embedding ---- */
"struct q4_ple_p { uint H, hc, K, pos; uint slot[8]; float eps; };\n"
/* one threadgroup of 256 threads per stream: gate = sigmoid(signed sqrt(normed key . normed stream / sqrt(H))),
 * gated = value * gate, normed = RMSNorm(gated) * w */
"kernel void q4_ple_gate(device const float *key [[buffer(0)]], device const float *value [[buffer(1)]], device const float *res [[buffer(2)]], device const float *nk [[buffer(3)]],\n"
"    device const float *nq [[buffer(4)]], device const float *nc [[buffer(5)]], device float *gated [[buffer(6)]], device float *normed [[buffer(7)]], constant q4_ple_p &p [[buffer(8)]],\n"
"    uint gid [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]],\n"
"    ushort simd_lane [[thread_index_in_simdgroup]], ushort simd_id [[simdgroup_index_in_threadgroup]]) {\n"
"    threadgroup float pa[8]; threadgroup float pb[8]; threadgroup float pc[8]; threadgroup float pd[8];\n"
"    const uint H = p.H; const uint o = (gid / 256u) * H;\n"
"    float a = 0.0f, b = 0.0f;\n"
"    for (uint i = tid; i < H; i += 256u) { a = fma(key[o + i], key[o + i], a); b = fma(res[o + i], res[o + i], b); }\n"
"    a = simd_sum(a); b = simd_sum(b); if (simd_lane == 0) { pa[simd_id] = a; pb[simd_id] = b; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float ta = 0.0f, tb = 0.0f; for (uint k = 0; k < 8u; ++k) { ta += pa[k]; tb += pb[k]; }\n"
"    const float ik = rsqrt(ta / float(H) + p.eps); const float iq = rsqrt(tb / float(H) + p.eps);\n"
"    float d = 0.0f;\n"
"    for (uint i = tid; i < H; i += 256u) d = fma(key[o + i] * ik * nk[o + i], res[o + i] * iq * nq[o + i], d);\n"
"    d = simd_sum(d); if (simd_lane == 0) pc[simd_id] = d; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float dot_ = 0.0f; for (uint k = 0; k < 8u; ++k) dot_ += pc[k];\n"
"    dot_ = dot_ / sqrt(float(H));\n"
"    const float mag = sqrt(max(fabs(dot_), 1e-6f));\n"
"    const float g = q4_sigmoid(dot_ > 0.0f ? mag : (dot_ < 0.0f ? -mag : 0.0f));\n"
"    float e = 0.0f;\n"
"    for (uint i = tid; i < H; i += 256u) { const float v = value[i] * g; gated[o + i] = v; e = fma(v, v, e); }\n"
"    e = simd_sum(e); if (simd_lane == 0) pd[simd_id] = e; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float te = 0.0f; for (uint k = 0; k < 8u; ++k) te += pd[k];\n"
"    const float ig = rsqrt(te / float(H) + p.eps);\n"
"    for (uint i = tid; i < H; i += 256u) normed[o + i] = gated[o + i] * ig * nc[o + i];\n"
"}\n"
/* depthwise causal convolution dilated by the n-gram size over a ring of the last (K - 1) * ngram inputs:
 * res += gated + silu(w[K - 1] * x + sum_k w[k] * ring[slot[k]]); the ring slot of the oldest input takes x */
"kernel void q4_ple_conv(device float *res [[buffer(0)]], device const float *gated [[buffer(1)]], device const float *normed [[buffer(2)]], device float *ring [[buffer(3)]],\n"
"    device const float *w [[buffer(4)]], constant q4_ple_p &p [[buffer(5)]], uint c [[thread_position_in_grid]]) {\n"
"    const uint W = p.H * p.hc; device const float *wc = w + c * p.K;\n"
"    float acc = wc[p.K - 1u] * normed[c];\n"
"    for (uint k = 0; k + 1u < p.K; ++k) acc += wc[k] * ring[p.slot[k] * W + c];\n"
"    res[c] += gated[c] + q4_silu(acc);\n"
"    ring[p.pos * W + c] = normed[c];\n"
"}\n";

typedef struct { uint32_t n, groups, xs, ys, ws, mode; float eps; } q4_rms_p;
typedef struct { uint32_t S, nk, nv, d_conv; float eps, scale; } q4_dn_p;
typedef struct { uint32_t D, nq, nkv, n_rot, kvw, n_cells, max_cells, idx_heads, idx_dim, kpool, n_vis; float eps, scale, idx_scale; } q4_at_p;
typedef struct { uint32_t H, hc, K, pos; uint32_t slot[8]; float eps; } q4_ple_p;

typedef struct {
    mweight hc_di[2], hc_up[2];
    mweight qkvz, ba, ssm_out;
    mweight q, k, v, o, idx_q, idx_k;
    mweight router, sh_gate, sh_up, sh_down, sh_gate_inp;
    mweight ple_key, ple_value;
    /* float parameters and this layer's state; the buffers are retained by Q4Metal.keep */
    __unsafe_unretained id<MTLBuffer> hc_norm[2], conv, dt, a, ssm_norm, q_norm, k_norm, idx_q_norm, idx_k_norm;
    __unsafe_unretained id<MTLBuffer> ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv;
    __unsafe_unretained id<MTLBuffer> conv_state, rec_state, kcache, vcache, idx_raw, idx_pool;
} q4m_layer;

@interface Q4Metal : NSObject {
@public
    rl_metal_engine *eng;   /* the engine's device, queue and row kernels (only those fields are set) */
    id<MTLComputePipelineState> p_rms, p_hc_lo, p_hc_mix, p_hc_write, p_dn_conv, p_dn_state, p_dn_tail, p_idx_pool, p_idx_qprep,
        p_idx_score, p_attn_prep, p_attn_score, p_attn_soft, p_attn_out, p_sh_act, p_ple_gate, p_ple_conv;
    NSMutableArray *keep;
    q4m_layer *layers;
    mweight output, out_hc_di, out_hc_up;
    id<MTLBuffer> out_hc_norm;
    id<MTLBuffer> res, xn, lo, inject, gate, mixed, branch, final, logits;
    id<MTLBuffer> qkvz, ba, cs, core;
    id<MTLBuffer> qfull, kraw, query, gated, qi, idx_mean, blk_score, cells, att_sc, rope;
    id<MTLBuffer> router_logits, shg, shu, shact, sh_out, scalar, routed;
    id<MTLBuffer> emb, ple_keyb, ple_valueb, ple_gated, ple_normed, ple_ring;
    rl_expert_map map;
    int have_map;
    rl_native_metal_runtime *experts;
    uint32_t max_cells, ple_hist, ple_pos, position;
    int32_t prev[RL_QWEN4_MAX_NGRAM];
    rl_qwen4_metal_stats stats;
}
@end
@implementation Q4Metal
@end

/* ---- setup ---- */

static id<MTLBuffer> q4m_buf(Q4Metal *g, size_t bytes) {
    id<MTLBuffer> b = [g->eng->dev newBufferWithLength:bytes ? bytes : 16u options:MTLResourceStorageModeShared];
    if (b) [g->keep addObject:b];
    return b;
}

static id<MTLBuffer> q4m_floats(Q4Metal *g, const float *src, size_t n) {
    id<MTLBuffer> b = src ? [g->eng->dev newBufferWithBytes:src length:n * sizeof(float) options:MTLResourceStorageModeShared] : nil;
    if (b) [g->keep addObject:b];
    return b;
}

static int q4m_has_row_kernel(uint32_t type) {
    return type == 0u || type == 8u || type == 12u || type == 13u || type == 14u || type == 16u || rl_iq3_supported(type);
}

/* A dense matrix for the row kernels: wrapped in place from the mapped file when its type has a kernel, else a
 * float32 copy (counted in the stats). */
static int q4m_wrap(Q4Metal *g, const rl_gguf_model *gm, const q4_mat *w, mweight *out, const char *what, char *error, size_t cap) {
    out->buf = nil; out->off = 0; out->type = 0; out->rows = 0; out->cols = 0;
    if (!w->data) return 1;
    if (w->rows > 0x7fffffffu) { snprintf(error, cap, "%s has too many rows for the Metal row kernels", what); return 0; }
    id<MTLBuffer> b = nil;
    if (q4m_has_row_kernel(w->type)) {
        const size_t page = (size_t)sysconf(_SC_PAGESIZE), payload = (size_t)w->rows * w->row_bytes;
        const uintptr_t base = (uintptr_t)w->data, aligned = base & ~(uintptr_t)(page - 1u);
        size_t len = (size_t)(base + payload - aligned);
        len = (len + page - 1u) & ~(page - 1u);
        const uintptr_t map_end = ((uintptr_t)gm->map + gm->map_len + page - 1u) & ~(uintptr_t)(page - 1u);
        if (aligned + len > map_end) len = (size_t)(map_end - aligned);
        b = [g->eng->dev newBufferWithBytesNoCopy:(void *)aligned length:len options:MTLResourceStorageModeShared deallocator:nil];
        if (b) out->off = (NSUInteger)(base - aligned);
        else b = [g->eng->dev newBufferWithBytes:w->data length:payload options:MTLResourceStorageModeShared];
        out->type = w->type;
    } else {
        const size_t bytes = (size_t)w->rows * w->ncols * sizeof(float);
        if (g->stats.f32_copy_bytes + bytes > ((uint64_t)4u << 30)) {
            snprintf(error, cap, "%s: type %s has no Metal row kernel and the float32 copies would pass 4 GiB", what, rl_gguf_type_name(w->type));
            return 0;
        }
        b = [g->eng->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        float *f = b ? (float *)b.contents : NULL;
        for (uint64_t r = 0; f && r < w->rows; ++r)
            if (!rl_quant_dequant_row(w->type, w->data + r * w->row_bytes, w->ncols, NULL, f + r * w->ncols)) {
                snprintf(error, cap, "%s: type %s cannot be dequantized", what, rl_gguf_type_name(w->type));
                return 0;
            }
        g->stats.f32_copy_bytes += bytes; g->stats.f32_copy_tensors++;
    }
    if (!b) { snprintf(error, cap, "failed to create the Metal buffer of %s", what); return 0; }
    [g->keep addObject:b];
    out->buf = b; out->cols = w->ncols; out->rows = (uint32_t)w->rows;
    return 1;
}

static void q4m_free_engine(rl_metal_engine *e) {
    if (!e) return;
    e->p_rows_f32 = e->p_rows_q8 = e->p_rows_q4k = e->p_rows_q5k = e->p_rows_q6k = e->p_rows_iq2xxs = e->p_rows_iq3 = nil;
    e->p_rows2_f32 = e->p_rows2_q4k = e->p_rows2_q5k = e->p_rows2_q6k = e->p_rows2_iq2xxs = nil;
    e->grid = e->abort_zero = nil; e->lib = nil; e->queue = nil; e->dev = nil; e->keep = nil;
    free(e);
}

void rl_qwen4_metal_close(rl_qwen4 *m) {
    if (!m || !m->metal) return;
    @autoreleasepool {
        Q4Metal *g = (__bridge_transfer Q4Metal *)m->metal;
        m->metal = NULL;
        if (g->eng && g->eng->queue) {   /* nothing may still be in flight when the expert cache goes */
            id<MTLCommandBuffer> drain = [g->eng->queue commandBuffer];
            [drain commit];
            [drain waitUntilCompleted];
        }
        if (g->experts) rl_native_metal_destroy(g->experts);
        if (g->have_map) rl_native_free_expert_map(&g->map);
        free(g->layers);
        g->keep = nil;
        q4m_free_engine(g->eng);
        g->eng = NULL;
    }
}

void rl_qwen4_metal_reset(rl_qwen4 *m) {
    if (!m || !m->metal) return;
    Q4Metal *g = (__bridge Q4Metal *)m->metal;
    const rl_qwen4_info *in = &m->info;
    /* the K/V and indexer caches are only read below the position, so they need no clearing */
    for (uint32_t l = 0; l < in->n_layer; ++l) {
        const q4m_layer *t = &g->layers[l];
        if (t->conv_state) memset(t->conv_state.contents, 0, t->conv_state.length);
        if (t->rec_state) memset(t->rec_state.contents, 0, t->rec_state.length);
    }
    memset(g->ple_ring.contents, 0, g->ple_ring.length);
    for (uint32_t i = 0; i < RL_QWEN4_MAX_NGRAM; ++i) g->prev[i] = -1;
    g->position = 0; g->ple_pos = 0;
}

void rl_qwen4_metal_get_stats(const rl_qwen4 *m, rl_qwen4_metal_stats *out) {
    memset(out, 0, sizeof(*out));
    if (m && m->metal) *out = ((__bridge Q4Metal *)m->metal)->stats;
}

int rl_qwen4_metal_open(rl_qwen4 *m, uint32_t cache_mib, char *error, size_t cap) {
    if (!m || m->metal) { snprintf(error, cap, "invalid Qwen4 Metal open"); return 0; }
    const rl_qwen4_info *in = &m->info;
    const uint32_t H = in->hidden, hc = in->hc, W = hc * H, S = in->d_state, D = in->head_dim;
    const uint32_t key_dim = S * in->n_k_heads, value_dim = S * in->n_v_heads, channels = 2u * key_dim + value_dim, kvw = in->n_head_kv * D;
    if (in->ple_conv_kernel > 9u || in->top_k > 16u) { snprintf(error, cap, "unsupported Qwen4 shape for the Metal backend"); return 0; }
    @autoreleasepool {
        Q4Metal *g = [Q4Metal new];
        NSError *le = nil;
        id<MTLLibrary> lib = nil;
        m->metal = (__bridge_retained void *)g;
        g->keep = [NSMutableArray array];
        rl_metal_engine *e = (rl_metal_engine *)calloc(1, sizeof(*e));
        g->eng = e;
        g->layers = (q4m_layer *)calloc(in->n_layer, sizeof(q4m_layer));
        if (!e || !g->layers) { snprintf(error, cap, "Qwen4 Metal allocation failed"); goto fail; }
        e->keep = g->keep; e->rows2 = 1;
        e->dev = MTLCreateSystemDefaultDevice();
        if (!e->dev || !e->dev.hasUnifiedMemory) { snprintf(error, cap, "Apple unified-memory Metal device required"); goto fail; }
        e->queue = [e->dev newCommandQueue];
        e->lib = rl_metal_engine_library(e->dev, &le);
        lib = e->lib ? [e->dev newLibraryWithSource:kQwen4Source options:nil error:&le] : nil;
        if (!e->queue || !e->lib || !lib) { snprintf(error, cap, "Metal library compile failed: %s", le.localizedDescription.UTF8String ?: "unknown"); goto fail; }
        {
            struct { __strong id<MTLComputePipelineState> *slot; id<MTLLibrary> lib; NSString *name; } pipes[] = {
                {&e->p_rows_f32, e->lib, @"rl_rows_f32"}, {&e->p_rows_q8, e->lib, @"rl_rows_q8"}, {&e->p_rows_q4k, e->lib, @"rl_rows_q4k"},
                {&e->p_rows_q5k, e->lib, @"rl_rows_q5k"}, {&e->p_rows_q6k, e->lib, @"rl_rows_q6k"}, {&e->p_rows_iq2xxs, e->lib, @"rl_rows_iq2xxs"},
                {&e->p_rows_iq3, e->lib, @"rl_rows_iq3"}, {&e->p_rows2_f32, e->lib, @"rl_rows2_f32"}, {&e->p_rows2_q4k, e->lib, @"rl_rows2_q4k"},
                {&e->p_rows2_q5k, e->lib, @"rl_rows2_q5k"}, {&e->p_rows2_q6k, e->lib, @"rl_rows2_q6k"}, {&e->p_rows2_iq2xxs, e->lib, @"rl_rows2_iq2xxs"},
                {&g->p_rms, lib, @"q4_rms"}, {&g->p_hc_lo, lib, @"q4_hc_lo"}, {&g->p_hc_mix, lib, @"q4_hc_mix"}, {&g->p_hc_write, lib, @"q4_hc_write"},
                {&g->p_dn_conv, lib, @"q4_dn_conv"}, {&g->p_dn_state, lib, @"q4_dn_state"}, {&g->p_dn_tail, lib, @"q4_dn_tail"},
                {&g->p_idx_pool, lib, @"q4_idx_pool"}, {&g->p_idx_qprep, lib, @"q4_idx_qprep"}, {&g->p_idx_score, lib, @"q4_idx_score"},
                {&g->p_attn_prep, lib, @"q4_attn_prep"}, {&g->p_attn_score, lib, @"q4_attn_score"}, {&g->p_attn_soft, lib, @"q4_attn_soft"},
                {&g->p_attn_out, lib, @"q4_attn_out"}, {&g->p_sh_act, lib, @"q4_sh_act"}, {&g->p_ple_gate, lib, @"q4_ple_gate"}, {&g->p_ple_conv, lib, @"q4_ple_conv"},
            };
            for (size_t i = 0; i < sizeof(pipes) / sizeof(pipes[0]); ++i) {
                *pipes[i].slot = make_pipe(e->dev, pipes[i].lib, pipes[i].name, error, cap);
                if (!*pipes[i].slot) goto fail;
            }
            if (g->p_rms.maxTotalThreadsPerThreadgroup < 256u || g->p_ple_gate.maxTotalThreadsPerThreadgroup < 256u) {
                snprintf(error, cap, "this GPU has no 256-thread groups for the norm kernels"); goto fail;
            }
        }
        {
            uint8_t grid[RL_IQ2_XXS_GRID_COUNT];
            if (!rl_native_iq2_xxs_build_grid(grid, error, cap)) goto fail;
            e->grid = [e->dev newBufferWithBytes:grid length:sizeof(grid) options:MTLResourceStorageModeShared];
            e->abort_zero = [e->dev newBufferWithLength:16u options:MTLResourceStorageModeShared];
            if (!e->grid || !e->abort_zero) { snprintf(error, cap, "Qwen4 Metal allocation failed"); goto fail; }
            memset(e->abort_zero.contents, 0, 16u);
        }
        /* weights */
        const rl_gguf_model *gm = &m->gguf;
#define Q4M_WRAP(src, dst, what) do { if (!q4m_wrap(g, gm, &(src), &(dst), what, error, cap)) goto fail; } while (0)
#define Q4M_FLOATS(src, dst, n) do { dst = q4m_floats(g, src, (size_t)(n)); if (!dst) { snprintf(error, cap, "Qwen4 Metal allocation failed"); goto fail; } } while (0)
        Q4M_WRAP(m->output, g->output, "output.weight");
        Q4M_WRAP(m->out_hc_di, g->out_hc_di, "output_hc_down.weight");
        Q4M_WRAP(m->out_hc_up, g->out_hc_up, "output_hc_up.weight");
        Q4M_FLOATS(m->out_hc_norm, g->out_hc_norm, W);
        for (uint32_t l = 0; l < in->n_layer; ++l) {
            const q4_layer *s = &m->layers[l];
            q4m_layer *t = &g->layers[l];
            for (int i = 0; i < 2; ++i) {
                Q4M_WRAP(s->hc_di[i], t->hc_di[i], "hc_down_inject"); Q4M_WRAP(s->hc_up[i], t->hc_up[i], "hc_up");
                Q4M_FLOATS(s->hc_norm[i], t->hc_norm[i], W);
            }
            if (s->recurrent) {
                Q4M_WRAP(s->qkvz, t->qkvz, "attn_qkv_gate"); Q4M_WRAP(s->ba, t->ba, "ssm_beta_alpha"); Q4M_WRAP(s->ssm_out, t->ssm_out, "ssm_out");
                Q4M_FLOATS(s->conv, t->conv, (size_t)channels * in->d_conv); Q4M_FLOATS(s->dt, t->dt, in->n_v_heads);
                Q4M_FLOATS(s->a, t->a, in->n_v_heads); Q4M_FLOATS(s->ssm_norm, t->ssm_norm, S);
                t->conv_state = q4m_buf(g, (size_t)channels * (in->d_conv - 1u) * sizeof(float));
                t->rec_state = q4m_buf(g, (size_t)in->n_v_heads * S * S * sizeof(float));
                if (!t->conv_state || !t->rec_state) { snprintf(error, cap, "DeltaNet state allocation failed"); goto fail; }
            } else {
                Q4M_WRAP(s->q, t->q, "attn_q"); Q4M_WRAP(s->k, t->k, "attn_k"); Q4M_WRAP(s->v, t->v, "attn_v"); Q4M_WRAP(s->o, t->o, "attn_output");
                Q4M_WRAP(s->idx_q, t->idx_q, "indexer.q_proj"); Q4M_WRAP(s->idx_k, t->idx_k, "indexer.k_proj");
                Q4M_FLOATS(s->q_norm, t->q_norm, D); Q4M_FLOATS(s->k_norm, t->k_norm, D);
                Q4M_FLOATS(s->idx_q_norm, t->idx_q_norm, in->idx_dim); Q4M_FLOATS(s->idx_k_norm, t->idx_k_norm, in->idx_dim);
                t->kcache = q4m_buf(g, (size_t)in->context * kvw * sizeof(float));
                t->vcache = q4m_buf(g, (size_t)in->context * kvw * sizeof(float));
                t->idx_raw = q4m_buf(g, (size_t)in->context * in->idx_dim * sizeof(float));
                t->idx_pool = q4m_buf(g, ((size_t)(in->context / in->kpool) + 1u) * in->idx_dim * sizeof(float));
                if (!t->kcache || !t->vcache || !t->idx_raw || !t->idx_pool) { snprintf(error, cap, "attention cache allocation failed (%u positions)", in->context); goto fail; }
            }
            Q4M_WRAP(s->router, t->router, "ffn_gate_inp"); Q4M_WRAP(s->sh_gate, t->sh_gate, "ffn_gate_shexp"); Q4M_WRAP(s->sh_up, t->sh_up, "ffn_up_shexp");
            Q4M_WRAP(s->sh_down, t->sh_down, "ffn_down_shexp"); Q4M_WRAP(s->sh_gate_inp, t->sh_gate_inp, "ffn_gate_inp_shexp");
            if (l == in->ple_layer && in->ple_heads) {
                Q4M_WRAP(s->ple_key, t->ple_key, "ple_key"); Q4M_WRAP(s->ple_value, t->ple_value, "ple_value");
                Q4M_FLOATS(s->ple_norm_key, t->ple_norm_key, W); Q4M_FLOATS(s->ple_norm_query, t->ple_norm_query, W);
                Q4M_FLOATS(s->ple_norm_conv, t->ple_norm_conv, W); Q4M_FLOATS(s->ple_conv, t->ple_conv, (size_t)W * in->ple_conv_kernel);
            }
        }
#undef Q4M_WRAP
#undef Q4M_FLOATS
        /* scratch */
        g->max_cells = in->idx_top_k + in->kpool;
        g->ple_hist = (in->ple_conv_kernel - 1u) * in->ple_ngram;
        const uint32_t FM = in->ffn_shexp;
        struct { __strong id<MTLBuffer> *slot; size_t floats; } bufs[] = {
            {&g->res, W}, {&g->xn, W}, {&g->lo, in->hc_rank + hc}, {&g->inject, hc}, {&g->gate, W}, {&g->mixed, H}, {&g->branch, H}, {&g->final, H},
            {&g->logits, in->vocab}, {&g->qkvz, channels + value_dim}, {&g->ba, 2u * in->n_v_heads}, {&g->cs, channels}, {&g->core, value_dim},
            {&g->qfull, (size_t)in->n_head * 2u * D}, {&g->kraw, kvw}, {&g->query, (size_t)in->n_head * D}, {&g->gated, (size_t)in->n_head * D},
            {&g->qi, (size_t)in->idx_heads * in->idx_dim}, {&g->idx_mean, in->idx_dim}, {&g->blk_score, (size_t)in->context / in->kpool + 1u},
            {&g->cells, g->max_cells}, {&g->att_sc, (size_t)in->n_head * g->max_cells}, {&g->rope, 2u * (size_t)in->rope_dims},
            {&g->router_logits, in->n_expert}, {&g->shg, FM}, {&g->shu, FM}, {&g->shact, FM}, {&g->sh_out, H}, {&g->scalar, 4u}, {&g->routed, H},
            {&g->emb, H}, {&g->ple_keyb, W}, {&g->ple_valueb, H}, {&g->ple_gated, W}, {&g->ple_normed, W}, {&g->ple_ring, (size_t)g->ple_hist * W},
        };
        for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); ++i) {
            *bufs[i].slot = q4m_buf(g, bufs[i].floats * sizeof(float));
            if (!*bufs[i].slot) { snprintf(error, cap, "Qwen4 Metal scratch allocation failed"); goto fail; }
        }
        /* routed experts: the expert cache of the Qwen3-Next engine, on this file's expert map */
        if (!rl_native_build_expert_map(m->gguf.path, in->n_expert, &g->map, error, cap)) goto fail;
        g->have_map = 1;
        if (!g->map.all_slice_safe || g->map.layer_count < in->n_layer) { snprintf(error, cap, "the routed expert tensors cannot be sliced per expert"); goto fail; }
        for (uint32_t l = 0; l < in->n_layer; ++l) {
            rl_native_layer_info li;
            if (!rl_native_get_layer_info(&g->map, l, &li, error, cap)) goto fail;
            if (li.hidden_size != H || li.ffn_size != in->ffn_exp || li.expert_count != in->n_expert) { snprintf(error, cap, "layer %u: unexpected routed expert shape", l); goto fail; }
            if (!rl_iq3_group8_supported(li.ggml_type) && li.ggml_type != 17u && li.ggml_type != 29u) { snprintf(error, cap, "layer %u: routed experts of type %s have no Metal decoder", l, rl_gguf_type_name(li.ggml_type)); goto fail; }
            if (!rl_iq3_group8_supported(li.down_type) && li.down_type != 17u && li.down_type != 29u) { snprintf(error, cap, "layer %u: routed experts of type %s have no Metal decoder", l, rl_gguf_type_name(li.down_type)); goto fail; }
        }
        g->experts = rl_native_metal_create(m->gguf.path, &g->map, (uint64_t)(cache_mib ? cache_mib : 4096u) * 1024ull * 1024ull, 64u, error, cap);
        if (!g->experts) goto fail;
        rl_qwen4_metal_reset(m);
        return 1;
    fail:
        rl_qwen4_metal_close(m);
        return 0;
    }
}

/* ---- encoders ---- */

static void q4m_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, NSUInteger n) {
    const NSUInteger tg = MIN((NSUInteger)256u, p.maxTotalThreadsPerThreadgroup);
    [enc setComputePipelineState:p];
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

/* out[r] = W[r] . x for every row: the engine's decode row kernels (emit_rows of redmetal_engine.m, with offsets) */
static void q4m_rows(Q4Metal *g, id<MTLComputeCommandEncoder> enc, const mweight *w, id<MTLBuffer> x, NSUInteger xoff, id<MTLBuffer> out, NSUInteger ooff) {
    rl_metal_engine *e = g->eng;
    id<MTLComputePipelineState> p = nil;
    uint32_t items = 0, lanes = 1u;
    switch (w->type) {
        case 0:  if (w->cols % 4u == 0u) { p = e->p_rows2_f32; items = w->cols / 4u; } break;
        case 12: p = e->p_rows2_q4k;    items = (w->cols / 256u) * 4u; break;
        case 13: p = e->p_rows2_q5k;    items = (w->cols / 256u) * 4u; break;
        case 14: p = e->p_rows2_q6k;    items = (w->cols / 256u) * 16u; break;
        case 16: p = e->p_rows2_iq2xxs; items = (w->cols / 256u) * 8u; break;
        case 18: case 21: case 22: case 23: p = e->p_rows_iq3; items = (w->cols / 256u) * 8u; break;
        default: break;
    }
    if (p) { while (lanes < items && lanes < 32u) lanes <<= 1; }
    else { p = rows_pipe(e, w->type); lanes = lanes_for(w->type, w->cols); }
    [enc setComputePipelineState:p];
    [enc setBuffer:w->buf offset:w->off atIndex:0];
    [enc setBytes:&w->cols length:sizeof(w->cols) atIndex:1];
    [enc setBuffer:x offset:xoff atIndex:2];
    [enc setBuffer:out offset:ooff atIndex:3];
    [enc setBytes:&w->rows length:sizeof(w->rows) atIndex:4];
    [enc setBytes:&lanes length:sizeof(lanes) atIndex:5];
    if (w->type == 16u) [enc setBuffer:e->grid offset:0 atIndex:6];
    if (rl_iq3_supported(w->type)) [enc setBytes:&w->type length:sizeof(w->type) atIndex:7];
    const NSUInteger threads = (((NSUInteger)w->rows * lanes) + 31u) & ~(NSUInteger)31u;
    [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static void q4m_rms(Q4Metal *g, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> y, q4_rms_p p) {
    [enc setComputePipelineState:g->p_rms];
    [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:w offset:0 atIndex:1]; [enc setBuffer:y offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)p.groups * 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

/* read of the streams: mixed [hidden]; the write weights go to g->inject when the matrix carries them */
static void q4m_hc_read(Q4Metal *g, id<MTLComputeCommandEncoder> enc, const rl_qwen4_info *in, id<MTLBuffer> gamma, const mweight *di, const mweight *up, id<MTLBuffer> mixed) {
    const uint32_t H = in->hidden, hc = in->hc, rank = in->hc_rank;
    q4m_rms(g, enc, g->res, gamma, g->xn, (q4_rms_p){ H, hc, H, H, H, 0u, in->rms_eps });
    q4m_rows(g, enc, di, g->xn, 0, g->lo, 0);
    [enc setBuffer:g->lo offset:0 atIndex:0]; [enc setBuffer:g->inject offset:0 atIndex:1];
    [enc setBytes:&rank length:4 atIndex:2]; [enc setBytes:&hc length:4 atIndex:3];
    q4m_1d(enc, g->p_hc_lo, di->rows);
    q4m_rows(g, enc, up, g->lo, 0, g->gate, 0);
    [enc setBuffer:g->xn offset:0 atIndex:0]; [enc setBuffer:g->gate offset:0 atIndex:1]; [enc setBuffer:mixed offset:0 atIndex:2];
    [enc setBytes:&H length:4 atIndex:3]; [enc setBytes:&hc length:4 atIndex:4];
    q4m_1d(enc, g->p_hc_mix, H);
}

static void q4m_hc_write(Q4Metal *g, id<MTLComputeCommandEncoder> enc, const rl_qwen4_info *in, id<MTLBuffer> a, id<MTLBuffer> b) {
    const uint32_t H = in->hidden, use_b = b ? 1u : 0u;
    [enc setBuffer:g->res offset:0 atIndex:0]; [enc setBuffer:g->inject offset:0 atIndex:1]; [enc setBuffer:a offset:0 atIndex:2];
    [enc setBuffer:b ? b : a offset:0 atIndex:3]; [enc setBuffer:g->scalar offset:0 atIndex:4];
    [enc setBytes:&H length:4 atIndex:5]; [enc setBytes:&use_b length:4 atIndex:6];
    q4m_1d(enc, g->p_hc_write, (NSUInteger)H * in->hc);
}

static void q4m_deltanet(Q4Metal *g, id<MTLComputeCommandEncoder> enc, const rl_qwen4_info *in, const q4m_layer *t) {
    const uint32_t S = in->d_state, nk = in->n_k_heads, nv = in->n_v_heads, key_dim = S * nk, value_dim = S * nv, channels = 2u * key_dim + value_dim;
    const q4_dn_p p = { S, nk, nv, in->d_conv, in->rms_eps, 1.0f / sqrtf((float)S) };
    q4m_rows(g, enc, &t->qkvz, g->mixed, 0, g->qkvz, 0);
    q4m_rows(g, enc, &t->ba, g->mixed, 0, g->ba, 0);
    [enc setBuffer:g->qkvz offset:0 atIndex:0]; [enc setBuffer:t->conv offset:0 atIndex:1]; [enc setBuffer:t->conv_state offset:0 atIndex:2];
    [enc setBuffer:g->cs offset:0 atIndex:3]; [enc setBytes:&p length:sizeof(p) atIndex:4];
    q4m_1d(enc, g->p_dn_conv, channels);
    q4m_rms(g, enc, g->cs, g->cs, g->cs, (q4_rms_p){ S, 2u * nk, S, S, 0u, 1u, in->rms_eps });   /* q and k per key head */
    [enc setBuffer:g->cs offset:0 atIndex:0]; [enc setBuffer:g->ba offset:0 atIndex:1]; [enc setBuffer:t->dt offset:0 atIndex:2];
    [enc setBuffer:t->a offset:0 atIndex:3]; [enc setBuffer:t->rec_state offset:0 atIndex:4]; [enc setBuffer:g->core offset:0 atIndex:5];
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    q4m_1d(enc, g->p_dn_state, (NSUInteger)nv * S);
    [enc setBuffer:g->core offset:0 atIndex:0]; [enc setBuffer:t->ssm_norm offset:0 atIndex:1];
    [enc setBuffer:g->qkvz offset:(NSUInteger)channels * 4u atIndex:2]; [enc setBytes:&p length:sizeof(p) atIndex:3];
    q4m_1d(enc, g->p_dn_tail, nv);
    q4m_rows(g, enc, &t->ssm_out, g->core, 0, g->branch, 0);
}

static q4_at_p q4m_at_params(Q4Metal *g, const rl_qwen4_info *in, uint32_t n_cells, uint32_t n_vis) {
    const q4_at_p p = { in->head_dim, in->n_head, in->n_head_kv, in->rope_dims, in->n_head_kv * in->head_dim, n_cells, g->max_cells,
                        in->idx_heads, in->idx_dim, in->kpool, n_vis, in->rms_eps, (float)(1.0 / sqrt((double)in->head_dim)),
                        (float)(1.0 / sqrt((double)in->idx_dim)) };
    return p;
}

/* the indexer's key of this position, the pooled key when the position finishes a block and, with `score`, the
 * score of every finished block (read by the CPU, which chooses the blocks) */
static void q4m_indexer(Q4Metal *g, id<MTLComputeCommandEncoder> enc, const rl_qwen4_info *in, const q4m_layer *t, int score) {
    const uint32_t Dx = in->idx_dim, kpool = in->kpool, pos = g->position, n_vis = (pos + 1u) / kpool;
    const q4_at_p p = q4m_at_params(g, in, 0u, n_vis);
    q4m_rows(g, enc, &t->idx_k, g->mixed, 0, t->idx_raw, (NSUInteger)pos * Dx * 4u);
    if ((pos + 1u) % kpool == 0u) {
        [enc setBuffer:t->idx_raw offset:(NSUInteger)(pos + 1u - kpool) * Dx * 4u atIndex:0]; [enc setBuffer:t->idx_k_norm offset:0 atIndex:1];
        [enc setBuffer:g->rope offset:(NSUInteger)in->rope_dims * 4u atIndex:2];   /* the block's first position */
        [enc setBuffer:t->idx_pool offset:(NSUInteger)(pos / kpool) * Dx * 4u atIndex:3]; [enc setBuffer:g->idx_mean offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        q4m_1d(enc, g->p_idx_pool, 1u);
    }
    if (!score) return;
    q4m_rows(g, enc, &t->idx_q, g->mixed, 0, g->qi, 0);
    [enc setBuffer:g->qi offset:0 atIndex:0]; [enc setBuffer:t->idx_q_norm offset:0 atIndex:1]; [enc setBuffer:g->rope offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    q4m_1d(enc, g->p_idx_qprep, in->idx_heads);
    [enc setBuffer:g->qi offset:0 atIndex:0]; [enc setBuffer:t->idx_pool offset:0 atIndex:1]; [enc setBuffer:g->blk_score offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    q4m_1d(enc, g->p_idx_score, n_vis);
}

/* attention over the n_cells positions listed in g->cells (written by the CPU before this is committed) */
static void q4m_attention(Q4Metal *g, id<MTLComputeCommandEncoder> enc, const rl_qwen4_info *in, const q4m_layer *t, uint32_t n_cells) {
    const uint32_t D = in->head_dim, nq = in->n_head, nkv = in->n_head_kv, kvw = nkv * D, pos = g->position;
    const q4_at_p p = q4m_at_params(g, in, n_cells, 0u);
    const NSUInteger at = (NSUInteger)pos * kvw * 4u;
    q4m_rows(g, enc, &t->q, g->mixed, 0, g->qfull, 0);
    q4m_rows(g, enc, &t->k, g->mixed, 0, g->kraw, 0);
    q4m_rows(g, enc, &t->v, g->mixed, 0, t->vcache, at);
    [enc setBuffer:g->qfull offset:0 atIndex:0]; [enc setBuffer:g->kraw offset:0 atIndex:1]; [enc setBuffer:t->q_norm offset:0 atIndex:2];
    [enc setBuffer:t->k_norm offset:0 atIndex:3]; [enc setBuffer:g->rope offset:0 atIndex:4]; [enc setBuffer:g->query offset:0 atIndex:5];
    [enc setBuffer:t->kcache offset:at atIndex:6]; [enc setBytes:&p length:sizeof(p) atIndex:7];
    q4m_1d(enc, g->p_attn_prep, nq + nkv);
    [enc setBuffer:g->query offset:0 atIndex:0]; [enc setBuffer:t->kcache offset:0 atIndex:1]; [enc setBuffer:g->cells offset:0 atIndex:2];
    [enc setBuffer:g->att_sc offset:0 atIndex:3]; [enc setBytes:&p length:sizeof(p) atIndex:4];
    q4m_1d(enc, g->p_attn_score, (NSUInteger)nq * n_cells);
    [enc setBuffer:g->att_sc offset:0 atIndex:0]; [enc setBytes:&p length:sizeof(p) atIndex:1];
    q4m_1d(enc, g->p_attn_soft, nq);
    [enc setBuffer:g->att_sc offset:0 atIndex:0]; [enc setBuffer:t->vcache offset:0 atIndex:1]; [enc setBuffer:g->cells offset:0 atIndex:2];
    [enc setBuffer:g->qfull offset:0 atIndex:3]; [enc setBuffer:g->gated offset:0 atIndex:4]; [enc setBytes:&p length:sizeof(p) atIndex:5];
    q4m_1d(enc, g->p_attn_out, (NSUInteger)nq * D);
    q4m_rows(g, enc, &t->o, g->gated, 0, g->branch, 0);
}

/* router logits and the shared expert of the FFN input g->mixed */
static void q4m_ffn_pre(Q4Metal *g, id<MTLComputeCommandEncoder> enc, const rl_qwen4_info *in, const q4m_layer *t) {
    q4m_rows(g, enc, &t->router, g->mixed, 0, g->router_logits, 0);
    q4m_rows(g, enc, &t->sh_gate, g->mixed, 0, g->shg, 0);
    q4m_rows(g, enc, &t->sh_up, g->mixed, 0, g->shu, 0);
    [enc setBuffer:g->shg offset:0 atIndex:0]; [enc setBuffer:g->shu offset:0 atIndex:1]; [enc setBuffer:g->shact offset:0 atIndex:2];
    q4m_1d(enc, g->p_sh_act, in->ffn_shexp);
    q4m_rows(g, enc, &t->sh_down, g->shact, 0, g->sh_out, 0);
    q4m_rows(g, enc, &t->sh_gate_inp, g->mixed, 0, g->scalar, 0);
}

/* the n-gram embedding added to the streams (g->emb holds the table rows of this token) */
static void q4m_ple(Q4Metal *g, id<MTLComputeCommandEncoder> enc, const rl_qwen4_info *in, const q4m_layer *t) {
    const uint32_t H = in->hidden, hc = in->hc, K = in->ple_conv_kernel, dil = in->ple_ngram, hist = g->ple_hist;
    q4_ple_p p = { H, hc, K, g->ple_pos, {0}, in->rms_eps };
    for (uint32_t k = 0; k + 1u < K; ++k) p.slot[k] = (g->ple_pos + hist - (K - 1u - k) * dil) % hist;   /* the input (K - 1 - k) * dil steps back */
    q4m_rows(g, enc, &t->ple_key, g->emb, 0, g->ple_keyb, 0);
    q4m_rows(g, enc, &t->ple_value, g->emb, 0, g->ple_valueb, 0);
    [enc setBuffer:g->ple_keyb offset:0 atIndex:0]; [enc setBuffer:g->ple_valueb offset:0 atIndex:1]; [enc setBuffer:g->res offset:0 atIndex:2];
    [enc setBuffer:t->ple_norm_key offset:0 atIndex:3]; [enc setBuffer:t->ple_norm_query offset:0 atIndex:4]; [enc setBuffer:t->ple_norm_conv offset:0 atIndex:5];
    [enc setBuffer:g->ple_gated offset:0 atIndex:6]; [enc setBuffer:g->ple_normed offset:0 atIndex:7]; [enc setBytes:&p length:sizeof(p) atIndex:8];
    [enc setComputePipelineState:g->p_ple_gate];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)hc * 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc setBuffer:g->res offset:0 atIndex:0]; [enc setBuffer:g->ple_gated offset:0 atIndex:1]; [enc setBuffer:g->ple_normed offset:0 atIndex:2];
    [enc setBuffer:g->ple_ring offset:0 atIndex:3]; [enc setBuffer:t->ple_conv offset:0 atIndex:4]; [enc setBytes:&p length:sizeof(p) atIndex:5];
    q4m_1d(enc, g->p_ple_conv, (NSUInteger)H * hc);
}

static id<MTLComputeCommandEncoder> q4m_encoder(Q4Metal *g, id<MTLCommandBuffer> cb) {
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setBuffer:g->eng->abort_zero offset:0 atIndex:30];   /* the engine's row kernels read their early-out flag there */
    return enc;
}

static int q4m_wait(Q4Metal *g, id<MTLCommandBuffer> cb, const char *what, char *error, size_t cap) {
    [cb waitUntilCompleted];
    g->stats.gpu_syncs++;
    if (cb.status != MTLCommandBufferStatusCompleted || cb.error) {
        snprintf(error, cap, "%s command buffer failed: %s", what, cb.error.localizedDescription.UTF8String ?: "unknown");
        return 0;
    }
    return 1;
}

/* cos[n_rot / 2] then sin[n_rot / 2] of a position, with the arithmetic of the reference's q4_rope */
static void q4m_rope_table(uint32_t n_rot, uint32_t position, float freq_base, float *cs) {
    const uint32_t half = n_rot / 2u;
    const float theta_scale = powf(freq_base, -2.0f / (float)n_rot);
    float theta = (float)position;
    for (uint32_t i = 0; i < half; ++i) { cs[i] = cosf(theta); cs[half + i] = sinf(theta); theta *= theta_scale; }
}

/* ---- one token ---- */

int rl_qwen4_metal_step(rl_qwen4 *m, uint32_t token, float *logits, rl_qwen4_trace *trace, char *error, size_t cap) {
    if (!m || !m->metal) { snprintf(error, cap, "the Qwen4 Metal backend is not open"); return 0; }
    Q4Metal *g = (__bridge Q4Metal *)m->metal;
    const rl_qwen4_info *in = &m->info;
    const uint32_t H = in->hidden, hc = in->hc, W = hc * H, K = in->top_k, pos = g->position;
    if (token >= in->vocab) { snprintf(error, cap, "token %u outside the vocabulary", token); return 0; }
    if (pos >= in->context) { snprintf(error, cap, "context of %u positions is full", in->context); return 0; }
    const uint32_t n_vis = (pos + 1u) / in->kpool, n_top = in->idx_top_k / in->kpool;
    const int sparse = n_vis > n_top;   /* more finished blocks than the indexer keeps: the CPU chooses them */
    float *probs = (float *)malloc((size_t)in->n_expert * sizeof(float));
    q4_scored *scored = sparse ? (q4_scored *)malloc((size_t)n_vis * sizeof(q4_scored)) : NULL;
    rl_native_topk_plan *plan = (rl_native_topk_plan *)calloc(1, sizeof(*plan));
    int ok = 0;
    if (!probs || !plan || (sparse && !scored)) { snprintf(error, cap, "step scratch allocation failed"); goto done; }
    @autoreleasepool {
        id<MTLCommandBuffer> pending = nil;   /* the previous layer's experts and residual write */
        {   /* host inputs of the token: embedding row, n-gram rows, rotation tables, the dense cell list */
            float *res = (float *)g->res.contents;
            if (!rl_quant_dequant_row(m->token_embd.type, m->token_embd.data + (size_t)token * m->token_embd.row_bytes, H, NULL, res)) {
                snprintf(error, cap, "token embedding row unreadable"); goto out;
            }
            if (trace && trace->embed) memcpy(trace->embed, res, (size_t)H * sizeof(float));
            for (uint32_t s = 1; s < hc; ++s) memcpy(res + (size_t)s * H, res, (size_t)H * sizeof(float));
            if (in->ple_heads) {
                uint64_t rows[RL_QWEN4_MAX_PLE_HEADS];
                float *emb = (float *)g->emb.contents;
                rl_qwen4_ple_rows(in, m->ple_mult, m->ple_off, m->ple_vocab, token, g->prev, rows);
                for (uint32_t h = 0; h < in->ple_heads; ++h)
                    if (rows[h] >= m->ple_table.rows ||
                        !rl_quant_dequant_row(m->ple_table.type, m->ple_table.data + rows[h] * m->ple_table.row_bytes, in->ple_head_dim, NULL,
                                              emb + (size_t)h * in->ple_head_dim)) { snprintf(error, cap, "PLE row %llu unreadable", (unsigned long long)rows[h]); goto out; }
            }
            float *cs = (float *)g->rope.contents;
            q4m_rope_table(in->rope_dims, pos, in->rope_freq_base, cs);
            if ((pos + 1u) % in->kpool == 0u) q4m_rope_table(in->rope_dims, pos + 1u - in->kpool, in->rope_freq_base, cs + in->rope_dims);
            if (!sparse) { uint32_t *cells = (uint32_t *)g->cells.contents; for (uint32_t c = 0; c <= pos; ++c) cells[c] = c; }
        }
        for (uint32_t l = 0; l < in->n_layer; ++l) {
            const q4m_layer *t = &g->layers[l];
            const q4_layer *src = &m->layers[l];
            id<MTLCommandBuffer> cb = [g->eng->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = q4m_encoder(g, cb);
            if (l == in->ple_layer && in->ple_heads) q4m_ple(g, enc, in, t);
            q4m_hc_read(g, enc, in, t->hc_norm[0], &t->hc_di[0], &t->hc_up[0], g->mixed);
            if (src->recurrent) {
                q4m_deltanet(g, enc, in, t);
            } else {
                uint32_t n_cells = pos + 1u;
                q4m_indexer(g, enc, in, t, sparse);
                if (trace && trace->sel_out) trace->sel_out[(size_t)src->index * n_top] = -1;
                if (sparse) {   /* scores -> CPU: the n_top best blocks (the reference's order), then the unfinished block */
                    [enc endEncoding];
                    [cb commit];
                    if (!q4m_wait(g, cb, "indexer", error, cap)) goto out;
                    const float *score = (const float *)g->blk_score.contents;
                    uint32_t *cells = (uint32_t *)g->cells.contents;
                    for (uint32_t b = 0; b < n_vis; ++b) { scored[b].score = score[b]; scored[b].pool = b; }
                    qsort(scored, n_vis, sizeof(q4_scored), q4_scored_cmp);
                    n_cells = 0;
                    for (uint32_t r = 0; r < n_top; ++r) {
                        if (trace && trace->sel_out) trace->sel_out[(size_t)src->index * n_top + r] = (int32_t)scored[r].pool;
                        for (uint32_t j = 0; j < in->kpool; ++j) cells[n_cells++] = scored[r].pool * in->kpool + j;
                    }
                    for (uint32_t c = n_vis * in->kpool; c <= pos; ++c) cells[n_cells++] = c;
                    cb = [g->eng->queue commandBuffer];
                    enc = q4m_encoder(g, cb);
                }
                q4m_attention(g, enc, in, t, n_cells);
                if (trace) trace->attended = n_cells;
            }
            q4m_hc_write(g, enc, in, g->branch, nil);
            q4m_hc_read(g, enc, in, t->hc_norm[1], &t->hc_di[1], &t->hc_up[1], g->mixed);
            q4m_ffn_pre(g, enc, in, t);
            [enc endEncoding];
            [cb commit];
            if (!q4m_wait(g, cb, "layer", error, cap)) goto out;
            if (pending) {   /* it ran before this layer's buffer: its experts are no longer in flight */
                pending = nil;
                if (!rl_native_metal_release_topk(g->experts, plan, NULL, error, cap)) goto out;
            }
            /* router on the CPU, with the reference's own choice */
            uint32_t ids[RL_QWEN4_MAX_TOPK];
            float weights[RL_QWEN4_MAX_TOPK];
            double wsum = 0.0;
            memcpy(probs, g->router_logits.contents, (size_t)in->n_expert * sizeof(float));
            q4_route(probs, in->n_expert, K, ids);
            for (uint32_t r = 0; r < K; ++r) wsum += probs[ids[r]];
            for (uint32_t r = 0; r < K; ++r) weights[r] = (float)((double)probs[ids[r]] / wsum);
            if (trace && trace->router_ids) memcpy(trace->router_ids + (size_t)l * K, ids, (size_t)K * sizeof(uint32_t));
            if (!rl_native_metal_prepare_topk(g->experts, &g->map, l, ids, weights, K, plan, error, cap)) goto out;
            cb = [g->eng->queue commandBuffer];
            if (!rl_native_metal_encode_topk(g->experts, plan, (__bridge void *)cb, (__bridge void *)g->mixed, 0u, (__bridge void *)g->routed, 0u, error, cap)) {
                [cb commit]; pending = cb; goto out;
            }
            enc = q4m_encoder(g, cb);
            q4m_hc_write(g, enc, in, g->routed, g->sh_out);
            [enc endEncoding];
            [cb commit];
            pending = cb;
            if (trace && trace->layers) {
                if (!q4m_wait(g, cb, "experts", error, cap)) goto out;
                memcpy(trace->layers + (size_t)l * W, g->res.contents, (size_t)W * sizeof(float));
            }
        }
        {   /* the final read stands in for the output norm */
            id<MTLCommandBuffer> cb = [g->eng->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = q4m_encoder(g, cb);
            q4m_hc_read(g, enc, in, g->out_hc_norm, &g->out_hc_di, &g->out_hc_up, g->final);
            if (logits) q4m_rows(g, enc, &g->output, g->final, 0, g->logits, 0);
            [enc endEncoding];
            [cb commit];
            if (!q4m_wait(g, cb, "output head", error, cap)) goto out;
            if (pending) {
                rl_native_metal_telemetry tel;
                pending = nil;
                if (!rl_native_metal_release_topk(g->experts, plan, &tel, error, cap)) goto out;
                g->stats.ssd_bytes = tel.bytes_read_total; g->stats.ssd_reads = tel.read_calls_total; g->stats.expert_loads = tel.expert_loads;
                g->stats.cache_hits = tel.cache_hits; g->stats.cache_misses = tel.cache_misses;
                g->stats.resident_slots = tel.resident_slots; g->stats.slot_capacity = tel.slot_capacity;
            }
            if (trace && trace->final_norm) memcpy(trace->final_norm, g->final.contents, (size_t)H * sizeof(float));
            if (logits) memcpy(logits, g->logits.contents, (size_t)in->vocab * sizeof(float));
        }
        for (uint32_t s = RL_QWEN4_MAX_NGRAM - 1u; s > 0; --s) g->prev[s] = g->prev[s - 1u];
        g->prev[0] = (int32_t)token;
        if (in->ple_heads) g->ple_pos = (g->ple_pos + 1u) % g->ple_hist;
        g->position++;
        g->stats.tokens++;
        ok = 1;
    out:
        if (!ok && plan->active) {   /* a failure left experts in flight: let the queue drain before releasing them */
            id<MTLCommandBuffer> drain = [g->eng->queue commandBuffer];
            [drain commit];
            [drain waitUntilCompleted];
            rl_native_metal_release_topk(g->experts, plan, NULL, NULL, 0);
        }
        pending = nil;
    }
done:
    free(probs); free(scored); free(plan);
    return ok;
}
