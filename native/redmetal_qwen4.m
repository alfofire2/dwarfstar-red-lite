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
 *
 * dev86 stage 4: batched prompt ingestion (rl_qwen4_metal_prefill) runs the same layer loop over a chunk of tokens
 * (q4m_forward; a decode step is the same loop over one token with the decode kernels and the decode expert executor).
 * Per chunk and layer:
 *   batched  every matrix product (rl_rowsb_* of the Qwen3-Next prefill: each weight block decoded once for eight
 *            tokens), the routed experts ((expert, token) pairs through redmetal_topk_gateup_mm / down_mm / sum_b), and
 *            every element-wise or per-head kernel (one dispatch over the chunk);
 *   in-kernel loops over the chunk  the DeltaNet convolution and recurrence (one thread per channel / state row, as in
 *            decode); the attention over each token's own list of kept positions (one dispatch, naive per-(token, head,
 *            position) kernels, not the tiled ones of Qwen3-Next);
 *   CPU      per token: the embedding and n-gram rows, cos/sin, the router's top-k, the block choice.
 * GPU syncs per chunk: one per layer, one more per attention layer when a token of the chunk has more finished blocks
 * than the indexer keeps, one for the head; with a bounded expert cache one more per extra expert group when the
 * chunk's union of experts exceeds half a layer's slots (as in Qwen3-Next's prefill).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "redlite_native_qwen4_private.h"
#include "redmetal_engine_private.h"
#include "redlite_native_gguf.h"
#include "redlite_native_iq2_xxs.h"
#include "redlite_native_iq3.h"
#include "redlite_native_metal.h"
#include "redlite_native_model.h"
#include "redlite_native_quant_cpu.h"
#include "redmetal_topk.h"

#include <fcntl.h>
#include <mach/mach_time.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* dev86, the MTP verify: the decode row kernels over two activation vectors, compiled after the engine's source (they
 * call its helpers). Each vector's sum is the helper call of the 1-vector kernel (rl_rows2_*, rl_rows_iq3, rl_rows_q8),
 * so each row comes out as a decode step computes it; the engine's dev45 two-vector kernels share the arithmetic of the
 * two dots and do not (1e-6 apart on the K-quants). */
#define Q4V_SUB(NAME, BLOCK, BYTES, SUB, SUBVALS, DOT, DOT1, EXTRA) \
"kernel void " NAME "(device uint *rl_abort [[buffer(30)]], device const uchar *weights [[buffer(0)]], constant uint &ncols [[buffer(1)]], device const float *x [[buffer(2)]],\n" \
"    device float *out [[buffer(3)]], constant uint &nrows [[buffer(4)]], constant uint &lanes [[buffer(5)]], device const float *x1 [[buffer(8)]], device float *out1 [[buffer(9)]]" EXTRA ",\n" \
"    uint tid [[thread_position_in_grid]], ushort simd_lane [[thread_index_in_simdgroup]]) {\n" \
"    if (rl_abort[0] != 0u) return;\n" \
"    const uint row = tid / lanes; const uint lane = uint(simd_lane) % lanes; const bool active = row < nrows;\n" \
"    const uint blocks = ncols / " BLOCK "u; const uint items = blocks * " SUB "u; const ulong row_bytes = ulong(blocks) * " BYTES "ul; float acc = 0.0f, acc1 = 0.0f;\n" \
"    if (active) { device const uchar *rp = weights + ulong(row) * row_bytes;\n" \
"        for (uint i = lane; i < items; i += lanes) { const uint b = i / " SUB "u; const uint s = i % " SUB "u;\n" \
"            device const uchar *bp = rp + ulong(b) * " BYTES "ul; device const float *xc = x + b * " BLOCK "u + s * " SUBVALS "u; acc += " DOT ";\n" \
"            device const float *xd = x1 + b * " BLOCK "u + s * " SUBVALS "u; acc1 += " DOT1 "; } }\n" \
"    for (uint off = lanes >> 1; off > 0u; off >>= 1) acc += simd_shuffle_xor(acc, ushort(off));\n" \
"    for (uint off = lanes >> 1; off > 0u; off >>= 1) acc1 += simd_shuffle_xor(acc1, ushort(off));\n" \
"    if (active && lane == 0u) { out[row] = acc; out1[row] = acc1; }\n" \
"}\n"
/* dev86 depth 2: the same kernels over three vectors (q4v3_*), separate kernels: a function constant on the ones above
 * that adds a third helper call, even a dead one, changes how the compiler shares the arithmetic of the dots, and the
 * rows then differ from a step in their last bits. No Q5_K: there the third call does that too (also with the third dot
 * in a loop of its own), so a three-row Q5_K product is the two-vector kernel and a step's kernel for the third row
 * (docs/WHAT_DID_NOT_WORK.md). */
#define Q4V3_SUB(NAME, BLOCK, BYTES, SUB, SUBVALS, DOT, DOT1, DOT2, EXTRA) \
"kernel void " NAME "(device uint *rl_abort [[buffer(30)]], device const uchar *weights [[buffer(0)]], constant uint &ncols [[buffer(1)]], device const float *x [[buffer(2)]],\n" \
"    device float *out [[buffer(3)]], constant uint &nrows [[buffer(4)]], constant uint &lanes [[buffer(5)]], device const float *x1 [[buffer(8)]], device float *out1 [[buffer(9)]],\n" \
"    device const float *x2 [[buffer(10)]], device float *out2 [[buffer(11)]]" EXTRA ",\n" \
"    uint tid [[thread_position_in_grid]], ushort simd_lane [[thread_index_in_simdgroup]]) {\n" \
"    if (rl_abort[0] != 0u) return;\n" \
"    const uint row = tid / lanes; const uint lane = uint(simd_lane) % lanes; const bool active = row < nrows;\n" \
"    const uint blocks = ncols / " BLOCK "u; const uint items = blocks * " SUB "u; const ulong row_bytes = ulong(blocks) * " BYTES "ul; float acc = 0.0f, acc1 = 0.0f, acc2 = 0.0f;\n" \
"    if (active) { device const uchar *rp = weights + ulong(row) * row_bytes;\n" \
"        for (uint i = lane; i < items; i += lanes) { const uint b = i / " SUB "u; const uint s = i % " SUB "u;\n" \
"            device const uchar *bp = rp + ulong(b) * " BYTES "ul; device const float *xc = x + b * " BLOCK "u + s * " SUBVALS "u; acc += " DOT ";\n" \
"            device const float *xd = x1 + b * " BLOCK "u + s * " SUBVALS "u; acc1 += " DOT1 ";\n" \
"            device const float *xe = x2 + b * " BLOCK "u + s * " SUBVALS "u; acc2 += " DOT2 "; } }\n" \
"    for (uint off = lanes >> 1; off > 0u; off >>= 1) acc += simd_shuffle_xor(acc, ushort(off));\n" \
"    for (uint off = lanes >> 1; off > 0u; off >>= 1) acc1 += simd_shuffle_xor(acc1, ushort(off));\n" \
"    for (uint off = lanes >> 1; off > 0u; off >>= 1) acc2 += simd_shuffle_xor(acc2, ushort(off));\n" \
"    if (active && lane == 0u) { out[row] = acc; out1[row] = acc1; out2[row] = acc2; }\n" \
"}\n"
static const char kQ4VerifySource[] =
Q4V_SUB("q4v_q4k", "256", "144", "4", "64", "rl_q4k_pair(bp, s, xc)", "rl_q4k_pair(bp, s, xd)", "")
Q4V_SUB("q4v_q5k", "256", "176", "4", "64", "rl_q5k_pair_xy(bp, s, xc, xc, false).x", "rl_q5k_pair_xy(bp, s, xd, xd, false).x", "")
Q4V_SUB("q4v_q6k", "256", "210", "16", "16", "rl_q6k_sub(bp, s, xc)", "rl_q6k_sub(bp, s, xd)", "")
Q4V_SUB("q4v_iq2xxs", "256", "66", "8", "32", "rl_iq2xxs_sub(bp, s, xc, grid)", "rl_iq2xxs_sub(bp, s, xd, grid)", ", device const uchar *grid [[buffer(6)]]")
"kernel void q4v_iq3(device uint *rl_abort [[buffer(30)]], device const uchar *weights [[buffer(0)]], constant uint &ncols [[buffer(1)]], device const float *x [[buffer(2)]],\n"
"    device float *out [[buffer(3)]], constant uint &nrows [[buffer(4)]], constant uint &lanes [[buffer(5)]], constant uint &type [[buffer(7)]],\n"
"    device const float *x1 [[buffer(8)]], device float *out1 [[buffer(9)]], uint tid [[thread_position_in_grid]], ushort simd_lane [[thread_index_in_simdgroup]]) {\n"
"    if (rl_abort[0] != 0u) return;\n"
"    const uint row = tid / lanes; const uint lane = uint(simd_lane) % lanes; const bool active = row < nrows;\n"
"    const uint bb = rl_iq3_block_bytes(type); const uint blocks = ncols / 256u; const uint items = blocks * 8u; const ulong row_bytes = ulong(blocks) * bb; float acc = 0.0f, acc1 = 0.0f;\n"
"    if (active) { device const uchar *rp = weights + ulong(row) * row_bytes;\n"
"        for (uint i = lane; i < items; i += lanes) { const uint b = i >> 3; const uint s = i & 7u; device const uchar *bp = rp + ulong(b) * bb;\n"
"            acc += rl_iq3_dot32(type, bp, s, x + b * 256u + s * 32u);\n"
"            acc1 += rl_iq3_dot32(type, bp, s, x1 + b * 256u + s * 32u); } }\n"
"    for (uint off = lanes >> 1; off > 0u; off >>= 1) acc += simd_shuffle_xor(acc, ushort(off));\n"
"    for (uint off = lanes >> 1; off > 0u; off >>= 1) acc1 += simd_shuffle_xor(acc1, ushort(off));\n"
"    if (active && lane == 0u) { out[row] = acc; out1[row] = acc1; }\n"
"}\n"
"kernel void q4v_q8(device uint *rl_abort [[buffer(30)]], device const uchar *weights [[buffer(0)]], constant uint &ncols [[buffer(1)]], device const float *x [[buffer(2)]],\n"
"    device float *out [[buffer(3)]], constant uint &nrows [[buffer(4)]], constant uint &lanes [[buffer(5)]], device const float *x1 [[buffer(8)]], device float *out1 [[buffer(9)]],\n"
"    uint tid [[thread_position_in_grid]], ushort simd_lane [[thread_index_in_simdgroup]]) {\n"
"    if (rl_abort[0] != 0u) return;\n"
"    const uint row = tid / lanes; const uint lane = uint(simd_lane) % lanes; const bool active = row < nrows;\n"
"    const uint blocks = ncols / 32u; const ulong row_bytes = ulong(blocks) * 34ul; float acc = 0.0f, acc1 = 0.0f;\n"
"    if (active) { device const uchar *rp = weights + ulong(row) * row_bytes;\n"
"        for (uint b = lane; b < blocks; b += lanes) { device const uchar *bp = rp + ulong(b) * 34ul;\n"
"            acc += rl_q8_block(bp, x + b * 32u); acc1 += rl_q8_block(bp, x1 + b * 32u); } }\n"
"    for (uint off = lanes >> 1; off > 0u; off >>= 1) acc += simd_shuffle_xor(acc, ushort(off));\n"
"    for (uint off = lanes >> 1; off > 0u; off >>= 1) acc1 += simd_shuffle_xor(acc1, ushort(off));\n"
"    if (active && lane == 0u) { out[row] = acc; out1[row] = acc1; }\n"
"}\n"
Q4V3_SUB("q4v3_q4k", "256", "144", "4", "64", "rl_q4k_pair(bp, s, xc)", "rl_q4k_pair(bp, s, xd)", "rl_q4k_pair(bp, s, xe)", "")
Q4V3_SUB("q4v3_q6k", "256", "210", "16", "16", "rl_q6k_sub(bp, s, xc)", "rl_q6k_sub(bp, s, xd)", "rl_q6k_sub(bp, s, xe)", "")
Q4V3_SUB("q4v3_iq2xxs", "256", "66", "8", "32", "rl_iq2xxs_sub(bp, s, xc, grid)", "rl_iq2xxs_sub(bp, s, xd, grid)", "rl_iq2xxs_sub(bp, s, xe, grid)", ", device const uchar *grid [[buffer(6)]]")
"kernel void q4v3_iq3(device uint *rl_abort [[buffer(30)]], device const uchar *weights [[buffer(0)]], constant uint &ncols [[buffer(1)]], device const float *x [[buffer(2)]],\n"
"    device float *out [[buffer(3)]], constant uint &nrows [[buffer(4)]], constant uint &lanes [[buffer(5)]], constant uint &type [[buffer(7)]],\n"
"    device const float *x1 [[buffer(8)]], device float *out1 [[buffer(9)]], device const float *x2 [[buffer(10)]], device float *out2 [[buffer(11)]],\n"
"    uint tid [[thread_position_in_grid]], ushort simd_lane [[thread_index_in_simdgroup]]) {\n"
"    if (rl_abort[0] != 0u) return;\n"
"    const uint row = tid / lanes; const uint lane = uint(simd_lane) % lanes; const bool active = row < nrows;\n"
"    const uint bb = rl_iq3_block_bytes(type); const uint blocks = ncols / 256u; const uint items = blocks * 8u; const ulong row_bytes = ulong(blocks) * bb; float acc = 0.0f, acc1 = 0.0f, acc2 = 0.0f;\n"
"    if (active) { device const uchar *rp = weights + ulong(row) * row_bytes;\n"
"        for (uint i = lane; i < items; i += lanes) { const uint b = i >> 3; const uint s = i & 7u; device const uchar *bp = rp + ulong(b) * bb;\n"
"            acc += rl_iq3_dot32(type, bp, s, x + b * 256u + s * 32u);\n"
"            acc1 += rl_iq3_dot32(type, bp, s, x1 + b * 256u + s * 32u);\n"
"            acc2 += rl_iq3_dot32(type, bp, s, x2 + b * 256u + s * 32u); } }\n"
"    for (uint off = lanes >> 1; off > 0u; off >>= 1) acc += simd_shuffle_xor(acc, ushort(off));\n"
"    for (uint off = lanes >> 1; off > 0u; off >>= 1) acc1 += simd_shuffle_xor(acc1, ushort(off));\n"
"    for (uint off = lanes >> 1; off > 0u; off >>= 1) acc2 += simd_shuffle_xor(acc2, ushort(off));\n"
"    if (active && lane == 0u) { out[row] = acc; out1[row] = acc1; out2[row] = acc2; }\n"
"}\n"
"kernel void q4v3_q8(device uint *rl_abort [[buffer(30)]], device const uchar *weights [[buffer(0)]], constant uint &ncols [[buffer(1)]], device const float *x [[buffer(2)]],\n"
"    device float *out [[buffer(3)]], constant uint &nrows [[buffer(4)]], constant uint &lanes [[buffer(5)]], device const float *x1 [[buffer(8)]], device float *out1 [[buffer(9)]],\n"
"    device const float *x2 [[buffer(10)]], device float *out2 [[buffer(11)]], uint tid [[thread_position_in_grid]], ushort simd_lane [[thread_index_in_simdgroup]]) {\n"
"    if (rl_abort[0] != 0u) return;\n"
"    const uint row = tid / lanes; const uint lane = uint(simd_lane) % lanes; const bool active = row < nrows;\n"
"    const uint blocks = ncols / 32u; const ulong row_bytes = ulong(blocks) * 34ul; float acc = 0.0f, acc1 = 0.0f, acc2 = 0.0f;\n"
"    if (active) { device const uchar *rp = weights + ulong(row) * row_bytes;\n"
"        for (uint b = lane; b < blocks; b += lanes) { device const uchar *bp = rp + ulong(b) * 34ul;\n"
"            acc += rl_q8_block(bp, x + b * 32u); acc1 += rl_q8_block(bp, x1 + b * 32u); acc2 += rl_q8_block(bp, x2 + b * 32u); } }\n"
"    for (uint off = lanes >> 1; off > 0u; off >>= 1) acc += simd_shuffle_xor(acc, ushort(off));\n"
"    for (uint off = lanes >> 1; off > 0u; off >>= 1) acc1 += simd_shuffle_xor(acc1, ushort(off));\n"
"    for (uint off = lanes >> 1; off > 0u; off >>= 1) acc2 += simd_shuffle_xor(acc2, ushort(off));\n"
"    if (active && lane == 0u) { out[row] = acc; out1[row] = acc1; out2[row] = acc2; }\n"
"}\n";

static NSString * const kQwen4Source = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"static inline float q4_sigmoid(float x) { return 1.0f / (1.0f + exp(-clamp(x, -80.0f, 80.0f))); }\n"
"static inline float q4_silu(float x) { return x * q4_sigmoid(x); }\n"
/* G groups of n values, one threadgroup of 256 threads each. mode 0: y = x / sqrt(mean(x^2) + eps) * w;
 * mode 1: y = x / sqrt(sum(x^2) + eps). The groups come in rows of `per` (a token): group g is number g % per of row
 * g / per; xs / ys / ws: distance between the groups of a row in x, y and w (ws 0: one weight), rs: between the rows. */
"struct q4_rms_p { uint n, groups, xs, ys, ws, mode; float eps; uint per, rs; };\n"
"kernel void q4_rms(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]], device float *y [[buffer(2)]], constant q4_rms_p &p [[buffer(3)]],\n"
"    uint gid [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]],\n"
"    ushort simd_lane [[thread_index_in_simdgroup]], ushort simd_id [[simdgroup_index_in_threadgroup]]) {\n"
"    threadgroup float partial[8];\n"
"    const uint g = gid / 256u; const uint gt = g / p.per; const uint gs = g - gt * p.per;\n"
"    device const float *xg = x + gt * p.rs + gs * p.xs; float ss = 0.0f;\n"
"    for (uint i = tid; i < p.n; i += 256u) ss = fma(xg[i], xg[i], ss);\n"
"    ss = simd_sum(ss); if (simd_lane == 0) partial[simd_id] = ss; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float total = 0.0f; for (uint k = 0; k < 8u; ++k) total += partial[k];\n"
"    device float *yg = y + gt * p.rs + gs * p.ys;\n"
"    if (p.mode == 1u) { const float inv = rsqrt(total + p.eps); for (uint i = tid; i < p.n; i += 256u) yg[i] = xg[i] * inv; }\n"
"    else { const float inv = rsqrt(total / float(p.n) + p.eps); device const float *wg = w + gs * p.ws; for (uint i = tid; i < p.n; i += 256u) yg[i] = xg[i] * inv * wg[i]; }\n"
"}\n"
/* ---- hyper-connections (every kernel over the tokens of a chunk: one token is the decode step) ---- */
/* per token, rows [0, rank) of down_inject: silu(v / hc) into act (the input of `up`); rows [rank, rank + hc): the write weights */
"kernel void q4_hc_lo(device const float *lo [[buffer(0)]], device float *inject [[buffer(1)]], constant uint &rank [[buffer(2)]], constant uint &hc [[buffer(3)]],\n"
"    device float *act [[buffer(4)]], constant uint &rows [[buffer(5)]], uint gid [[thread_position_in_grid]]) {\n"
"    const uint t = gid / rows; const uint i = gid - t * rows;   /* rows: rank, or rank + hc with the write weights */\n"
"    const float v = lo[gid] / float(hc);\n"
"    if (i < rank) act[t * rank + i] = q4_silu(v); else inject[t * hc + i - rank] = v;\n"
"}\n"
"kernel void q4_hc_mix(device const float *xn [[buffer(0)]], device const float *gate [[buffer(1)]], device float *mixed [[buffer(2)]],\n"
"    constant uint &H [[buffer(3)]], constant uint &hc [[buffer(4)]], uint gid [[thread_position_in_grid]]) {\n"
"    const uint t = gid / H; const uint i = gid - t * H; device const float *x = xn + t * hc * H; device const float *gt = gate + t * hc * H;\n"
"    float acc = 0.0f;\n"
"    for (uint s = 0; s < hc; ++s) acc += x[s * H + i] * q4_sigmoid(gt[s * H + i]);\n"
"    mixed[gid] = acc / float(hc);\n"
"}\n"
/* res_s += 2 * sigmoid(inject_s) * out, out = a (token mixer) or a + b * sigmoid(scalar) (routed + gated shared expert) */
"kernel void q4_hc_write(device float *res [[buffer(0)]], device const float *inject [[buffer(1)]], device const float *a [[buffer(2)]],\n"
"    device const float *b [[buffer(3)]], device const float *scalar [[buffer(4)]], constant uint &H [[buffer(5)]], constant uint &use_b [[buffer(6)]],\n"
"    constant uint &hc [[buffer(7)]], uint gid [[thread_position_in_grid]]) {\n"
"    const uint t = gid / (H * hc); const uint i = gid % H;\n"
"    float o = a[t * H + i];\n"
"    if (use_b != 0u) o += b[t * H + i] * q4_sigmoid(scalar[t]);\n"
"    res[gid] += 2.0f * q4_sigmoid(inject[gid / H]) * o;\n"
"}\n"
/* ---- Gated DeltaNet: the convolution and the recurrence step through the ntok tokens of a chunk in order ---- */
/* snap (dev86, the MTP verify): the state after each of the first `snap` tokens is also written to a snapshot buffer
 * (snap after the first, snap2 after the second; two of them for the three rows of a depth-2 pass) */
"struct q4_dn_p { uint S, nk, nv, d_conv; float eps, scale; uint ntok, snap; };\n"
/* causal convolution over [state, new] of one channel, SiLU; the state keeps the last d_conv - 1 inputs */
"kernel void q4_dn_conv(device const float *qkvz [[buffer(0)]], device const float *kw [[buffer(1)]], device float *state [[buffer(2)]], device float *cs [[buffer(3)]],\n"
"    constant q4_dn_p &p [[buffer(4)]], device float *snap [[buffer(5)]], device float *snap2 [[buffer(6)]], uint c [[thread_position_in_grid]]) {\n"
"    const uint ns = p.d_conv - 1u; device float *st = state + c * ns; device const float *k = kw + c * p.d_conv;\n"
"    const uint channels = 2u * p.S * p.nk + p.S * p.nv; const uint xs = channels + p.S * p.nv;\n"
"    for (uint t = 0; t < p.ntok; ++t) {\n"
"        const float xin = qkvz[t * xs + c];\n"
"        float acc = xin * k[ns];\n"
"        for (uint j = 0; j < ns; ++j) acc += st[j] * k[j];\n"
"        cs[t * channels + c] = q4_silu(acc);\n"
"        for (uint j = 0; j + 1u < ns; ++j) st[j] = st[j + 1u];\n"
"        st[ns - 1u] = xin;\n"
"        if (t < p.snap) { device float *sp = t == 0u ? snap : snap2; for (uint j = 0; j < ns; ++j) sp[c * ns + j] = st[j]; }\n"
"    }\n"
"}\n"
/* one thread per state row j of value head h (key head h % nk): M_j *= decay; delta = (v_j - M_j . k) * beta;
 * M_j += k * delta; out_j = M_j . q / sqrt(S). The rows of a head do not depend on one another. */
"kernel void q4_dn_state(device const float *cs [[buffer(0)]], device const float *ba [[buffer(1)]], device const float *dt [[buffer(2)]], device const float *a [[buffer(3)]],\n"
"    device float *rec [[buffer(4)]], device float *core [[buffer(5)]], constant q4_dn_p &p [[buffer(6)]], uint gid [[thread_position_in_grid]]) {\n"
"    const uint S = p.S; const uint h = gid / S; const uint j = gid - h * S; const uint kh = h % p.nk; const uint key_dim = S * p.nk;\n"
"    const uint channels = 2u * key_dim + S * p.nv;\n"
"    device float *row = rec + (ulong(h) * S + j) * S;\n"
"    for (uint t = 0; t < p.ntok; ++t) {\n"
"        device const float *ct = cs + t * channels; device const float *bt = ba + t * 2u * p.nv;\n"
"        device const float *q = ct + kh * S; device const float *k = ct + key_dim + kh * S;\n"
"        const float v = ct[2u * key_dim + h * S + j];\n"
"        const float beta = q4_sigmoid(bt[h]);\n"
"        const float x = bt[p.nv + h] + dt[h];\n"
"        const float ex = exp(min(x, 20.0f));\n"
"        const float sp = x > 20.0f ? x : (x < -8.0f ? ex * (1.0f - 0.5f * ex) : log(1.0f + ex));\n"
"        const float decay = exp(sp * a[h]);\n"
"        float sum = 0.0f;\n"
"        for (uint i = 0; i < S; ++i) { const float r = row[i] * decay; row[i] = r; sum += r * k[i]; }\n"
"        const float delta = (v - sum) * beta;\n"
"        float o = 0.0f;\n"
"        for (uint i = 0; i < S; ++i) { const float r = row[i] + k[i] * delta; row[i] = r; o += r * q[i]; }\n"
"        core[t * S * p.nv + h * S + j] = o * p.scale;\n"
"    }\n"
"}\n"
/* the same recurrence with one SIMD group per state row (dev74's dn_state_sg of the Qwen3-Next engine, with this
 * model's gate arithmetic and h % nk pairing): lane l holds values l, l + 32, ... of the row (S a multiple of 32, at
 * most 128) in registers through the chunk; 4 rows per threadgroup of 128 threads */
"kernel void q4_dn_state_sg(device const float *cs [[buffer(0)]], device const float *ba [[buffer(1)]], device const float *dt [[buffer(2)]], device const float *a [[buffer(3)]],\n"
"    device float *rec [[buffer(4)]], device float *core [[buffer(5)]], constant q4_dn_p &p [[buffer(6)]], device float *snap [[buffer(7)]], device float *snap2 [[buffer(8)]],\n"
"    uint tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
"    const uint S = p.S; const uint row = tg * 4u + uint(sg); const uint h = row / S; const uint j = row - h * S; if (h >= p.nv) return;\n"
"    const uint kh = h % p.nk; const uint key_dim = S * p.nk; const uint channels = 2u * key_dim + S * p.nv; const uint nm = S / 32u;\n"
"    device float *rp = rec + (ulong(h) * S + j) * S + lane;\n"
"    float s[4];\n"
"    for (uint m = 0; m < 4u; ++m) s[m] = m < nm ? rp[m * 32u] : 0.0f;\n"
"    for (uint t = 0; t < p.ntok; ++t) {\n"
"        device const float *ct = cs + t * channels; device const float *bt = ba + t * 2u * p.nv;\n"
"        device const float *q = ct + kh * S + lane; device const float *k = ct + key_dim + kh * S + lane;\n"
"        const float v = ct[2u * key_dim + h * S + j];\n"
"        const float beta = q4_sigmoid(bt[h]);\n"
"        const float x = bt[p.nv + h] + dt[h];\n"
"        const float ex = exp(min(x, 20.0f));\n"
"        const float sp = x > 20.0f ? x : (x < -8.0f ? ex * (1.0f - 0.5f * ex) : log(1.0f + ex));\n"
"        const float decay = exp(sp * a[h]);\n"
"        float kv[4]; float part = 0.0f;\n"
"        for (uint m = 0; m < 4u; ++m) { kv[m] = m < nm ? k[m * 32u] : 0.0f; s[m] *= decay; part += s[m] * kv[m]; }\n"
"        const float delta = (v - simd_sum(part)) * beta;\n"
"        float o = 0.0f;\n"
"        for (uint m = 0; m < 4u; ++m) { s[m] += kv[m] * delta; if (m < nm) o += s[m] * q[m * 32u]; }\n"
"        o = simd_sum(o);\n"
"        if (lane == 0) core[t * S * p.nv + h * S + j] = o * p.scale;\n"
"        if (t < p.snap) { device float *sp = t == 0u ? snap : snap2; for (uint m = 0; m < nm; ++m) sp[(ulong(h) * S + j) * S + lane + m * 32u] = s[m]; }\n"
"    }\n"
"    for (uint m = 0; m < nm; ++m) rp[m * 32u] = s[m];\n"
"}\n"
/* dev87: q4_dn_state_sg with four rows per SIMD group, the default (the four rows of a group are of one head: S % 4 ==
 * 0). Lane l holds the same values of each row; the gate scalars, q and k are read and computed once for the four. Each
 * row's sums are written in the order of q4_dn_state_sg, but under Metal's fast math the result is not bit for bit the
 * same (docs/REDLITE_DEV87_PROMPT.md): redlite-qwen4-metal-test holds the two within a bound */
"kernel void q4_dn_state_r4(device const float *cs [[buffer(0)]], device const float *ba [[buffer(1)]], device const float *dt [[buffer(2)]], device const float *a [[buffer(3)]],\n"
"    device float *rec [[buffer(4)]], device float *core [[buffer(5)]], constant q4_dn_p &p [[buffer(6)]], device float *snap [[buffer(7)]], device float *snap2 [[buffer(8)]],\n"
"    uint tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
"    const uint S = p.S; const uint row = (tg * 4u + uint(sg)) * 4u; const uint h = row / S; const uint j = row - h * S; if (h >= p.nv) return;\n"
"    const uint kh = h % p.nk; const uint key_dim = S * p.nk; const uint channels = 2u * key_dim + S * p.nv; const uint nm = S / 32u;\n"
"    const ulong at = (ulong(h) * S + j) * S + lane; device float *rp = rec + at;\n"
"    float s[4][4];\n"
"    for (uint r = 0; r < 4u; ++r) for (uint m = 0; m < 4u; ++m) s[r][m] = m < nm ? rp[r * S + m * 32u] : 0.0f;\n"
"    for (uint t = 0; t < p.ntok; ++t) {\n"
"        device const float *ct = cs + t * channels; device const float *bt = ba + t * 2u * p.nv;\n"
"        device const float *q = ct + kh * S + lane; device const float *k = ct + key_dim + kh * S + lane;\n"
"        const float beta = q4_sigmoid(bt[h]);\n"
"        const float x = bt[p.nv + h] + dt[h];\n"
"        const float ex = exp(min(x, 20.0f));\n"
"        const float sp = x > 20.0f ? x : (x < -8.0f ? ex * (1.0f - 0.5f * ex) : log(1.0f + ex));\n"
"        const float decay = exp(sp * a[h]);\n"
"        float kv[4], qv[4]; for (uint m = 0; m < 4u; ++m) { kv[m] = m < nm ? k[m * 32u] : 0.0f; qv[m] = m < nm ? q[m * 32u] : 0.0f; }\n"
"        float part[4];\n"
"        for (uint r = 0; r < 4u; ++r) { part[r] = 0.0f; for (uint m = 0; m < 4u; ++m) { s[r][m] *= decay; part[r] += s[r][m] * kv[m]; } }\n"
"        float sum[4]; for (uint r = 0; r < 4u; ++r) sum[r] = simd_sum(part[r]);\n"
"        float o[4];\n"
"        for (uint r = 0; r < 4u; ++r) {\n"
"            const float delta = (ct[2u * key_dim + h * S + j + r] - sum[r]) * beta;\n"
"            o[r] = 0.0f;\n"
"            for (uint m = 0; m < 4u; ++m) { s[r][m] += kv[m] * delta; if (m < nm) o[r] += s[r][m] * qv[m]; }\n"
"        }\n"
"        for (uint r = 0; r < 4u; ++r) o[r] = simd_sum(o[r]);\n"
"        if (lane == 0) for (uint r = 0; r < 4u; ++r) core[t * S * p.nv + h * S + j + r] = o[r] * p.scale;\n"
"        if (t < p.snap) { device float *sp = t == 0u ? snap : snap2; for (uint r = 0; r < 4u; ++r) for (uint m = 0; m < nm; ++m) sp[at + r * S + m * 32u] = s[r][m]; }\n"
"    }\n"
"    for (uint r = 0; r < 4u; ++r) for (uint m = 0; m < nm; ++m) rp[r * S + m * 32u] = s[r][m];\n"
"}\n"
/* RMSNorm per value head, times sigmoid(z); one thread per (token, value head) */
"kernel void q4_dn_tail(device float *core [[buffer(0)]], device const float *norm [[buffer(1)]], device const float *z [[buffer(2)]],\n"
"    constant q4_dn_p &p [[buffer(3)]], uint h [[thread_position_in_grid]]) {\n"
"    const uint S = p.S; const uint t = h / p.nv; const uint xs = 2u * S * p.nk + 2u * S * p.nv;\n"
"    device float *y = core + h * S; device const float *zh = z + t * xs + (h - t * p.nv) * S;\n"
"    float ss = 0.0f;\n"
"    for (uint i = 0; i < S; ++i) ss = fma(y[i], y[i], ss);\n"
"    const float inv = rsqrt(ss / float(S) + p.eps);\n"
"    for (uint i = 0; i < S; ++i) y[i] = y[i] * inv * norm[i] * q4_sigmoid(zh[i]);\n"
"}\n"
/* ---- attention ---- */
/* tokens of a chunk: token t is at position pos0 + t, its cos/sin at cs + t * n_rot, its kept positions at
 * cells + t * max_cells (nc[t] of them); n_cells is the stride of the score threads, n_vis that of the block scores */
"struct q4_at_p { uint D, nq, nkv, n_rot, kvw, n_cells, max_cells, idx_heads, idx_dim, kpool, n_vis; float eps, scale, idx_scale; uint pos0; };\n"
/* y = RMSNorm(x) * w, then the NeoX rotation of the first n_rot values by cs = cos[n_rot / 2], sin[n_rot / 2] */
"static inline void q4_norm_rope(device const float *x, device const float *w, device float *y, uint n, float eps, device const float *cs, uint n_rot) {\n"
"    float ss = 0.0f;\n"
"    for (uint i = 0; i < n; ++i) ss = fma(x[i], x[i], ss);\n"
"    const float inv = rsqrt(ss / float(n) + eps);\n"
"    for (uint i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];\n"
"    const uint hf = n_rot / 2u;\n"
"    for (uint i = 0; i < hf; ++i) { const float c = cs[i]; const float s = cs[hf + i]; const float x0 = y[i]; const float x1 = y[hf + i]; y[i] = x0 * c - x1 * s; y[hf + i] = x0 * s + x1 * c; }\n"
"}\n"
/* the pooled key of a finished block (one thread per block): mean of its kpool raw keys, normed, rotated to the
 * block's first position */
"kernel void q4_idx_pool(device const float *raw [[buffer(0)]], device const float *norm [[buffer(1)]], device const float *cs [[buffer(2)]], device float *dst [[buffer(3)]],\n"
"    device float *mean [[buffer(4)]], constant q4_at_p &p [[buffer(5)]], uint b [[thread_position_in_grid]]) {\n"
"    const uint D = p.idx_dim; device const float *rb = raw + b * p.kpool * D; device float *mb = mean + b * D;\n"
"    for (uint i = 0; i < D; ++i) { float acc = 0.0f; for (uint j = 0; j < p.kpool; ++j) acc += rb[j * D + i]; mb[i] = acc / float(p.kpool); }\n"
"    q4_norm_rope(mb, norm, dst + b * D, D, p.eps, cs + b * p.n_rot, p.n_rot);\n"
"}\n"
"kernel void q4_idx_qprep(device float *qi [[buffer(0)]], device const float *norm [[buffer(1)]], device const float *cs [[buffer(2)]], constant q4_at_p &p [[buffer(3)]],\n"
"    uint h [[thread_position_in_grid]]) {\n"
"    q4_norm_rope(qi + h * p.idx_dim, norm, qi + h * p.idx_dim, p.idx_dim, p.eps, cs + (h / p.idx_heads) * p.n_rot, p.n_rot);\n"
"}\n"
/* score of block b for token t: sum over the indexer heads of the rectified dot product with the pooled key; only
 * the blocks finished at the token's position */
"kernel void q4_idx_score(device const float *qi [[buffer(0)]], device const float *pool [[buffer(1)]], device float *score [[buffer(2)]], constant q4_at_p &p [[buffer(3)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    const uint t = gid / p.n_vis; const uint b = gid - t * p.n_vis;\n"
"    if (b >= (p.pos0 + t + 1u) / p.kpool) return;\n"
"    const uint D = p.idx_dim; device const float *kb = pool + ulong(b) * D; device const float *qt = qi + t * p.idx_heads * D; float total = 0.0f;\n"
"    for (uint h = 0; h < p.idx_heads; ++h) { device const float *qh = qt + h * D; float d = 0.0f; for (uint i = 0; i < D; ++i) d = fma(qh[i], kb[i], d); total += max(d, 0.0f); }\n"
"    score[gid] = total * p.idx_scale;\n"
"}\n"
/* dev87: the same scores for a prefill chunk, float32 throughout: one SIMD group computes the product of 32 query rows
 * (32 / idx_heads tokens, their heads in turn) by 32 blocks on 8x8 matrices, then lane l rectifies and sums the heads of
 * block l for each token. Bit-identity with q4_idx_score is not promised (the matrix unit orders the additions), so only for chunks. The rows past
 * the chunk and the blocks past the last one are read (the buffers have 32 rows more) and never written; blocks not
 * finished at a token's position are left unwritten, as there. */
"kernel void q4_idx_score_mm(device const float *qi [[buffer(0)]], device const float *pool [[buffer(1)]], device float *score [[buffer(2)]], constant q4_at_p &p [[buffer(3)]],\n"
"    constant uint &ntok [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {\n"
"    threadgroup float C[32 * 32];   /* [query row][block] */\n"
"    const uint D = p.idx_dim, H = p.idx_heads, TT = 32u / H, t0 = tg.y * TT, b0 = tg.x * 32u, t1 = min(t0 + TT, ntok);\n"
"    if (b0 >= (p.pos0 + t1) / p.kpool) return;   /* no block of the tile is finished at its last token */\n"
"    device const float *q = qi + ulong(t0) * H * D; device const float *k = pool + ulong(b0) * D;\n"
"    simdgroup_float8x8 acc[4][4]; for (uint i = 0; i < 4u; ++i) for (uint j = 0; j < 4u; ++j) acc[i][j] = simdgroup_float8x8(0.0f);\n"
"    for (uint d = 0; d < D; d += 8u) {\n"
"        simdgroup_float8x8 a[4], b[4];\n"
"        for (uint i = 0; i < 4u; ++i) { simdgroup_load(a[i], q + i * 8u * D + d, D); simdgroup_load(b[i], k + i * 8u * D + d, D, ulong2(0, 0), true); }\n"
"        for (uint i = 0; i < 4u; ++i) for (uint j = 0; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);\n"
"    }\n"
"    for (uint i = 0; i < 4u; ++i) for (uint j = 0; j < 4u; ++j) simdgroup_store(acc[i][j], C + i * 8u * 32u + j * 8u, 32);\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    const uint b = b0 + lane;\n"
"    for (uint t = t0; t < t1; ++t) {\n"
"        if (b >= (p.pos0 + t + 1u) / p.kpool) continue;\n"
"        float total = 0.0f; for (uint h = 0; h < H; ++h) total += max(C[((t - t0) * H + h) * 32u + lane], 0.0f);\n"
"        score[ulong(t) * p.n_vis + b] = total * p.idx_scale;\n"
"    }\n"
"}\n"
/* dev87: the same scores for one token per SIMD group: a decode step, a one-token chunk and each row of the MTP verify.
 * The token's heads are the first rows of one 8x8 (the rows after them belong to the next token or to the buffer's
 * spare rows: read, never in a result), multiplied by 32 blocks. A verify row and a single step run exactly this on the
 * same values, so they stay bit-identical to each other; against q4_idx_score bit-identity is not promised. */
"kernel void q4_idx_score_m1(device const float *qi [[buffer(0)]], device const float *pool [[buffer(1)]], device float *score [[buffer(2)]], constant q4_at_p &p [[buffer(3)]],\n"
"    uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {\n"
"    threadgroup float C[8 * 32];\n"
"    const uint D = p.idx_dim, H = p.idx_heads, t = tg.y, b0 = tg.x * 32u, nfin = (p.pos0 + t + 1u) / p.kpool;\n"
"    if (b0 >= nfin) return;\n"
"    device const float *q = qi + ulong(t) * H * D; device const float *k = pool + ulong(b0) * D;\n"
"    simdgroup_float8x8 acc[4]; for (uint j = 0; j < 4u; ++j) acc[j] = simdgroup_float8x8(0.0f);\n"
"    for (uint d = 0; d < D; d += 8u) {\n"
"        simdgroup_float8x8 a, b[4]; simdgroup_load(a, q + d, D);\n"
"        for (uint j = 0; j < 4u; ++j) simdgroup_load(b[j], k + j * 8u * D + d, D, ulong2(0, 0), true);\n"
"        for (uint j = 0; j < 4u; ++j) simdgroup_multiply_accumulate(acc[j], a, b[j], acc[j]);\n"
"    }\n"
"    for (uint j = 0; j < 4u; ++j) simdgroup_store(acc[j], C + j * 8u, 32);\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    const uint b = b0 + lane;\n"
"    if (b >= nfin) return;\n"
"    float total = 0.0f; for (uint h = 0; h < H; ++h) total += max(C[h * 32u + lane], 0.0f);\n"
"    score[ulong(t) * p.n_vis + b] = total * p.idx_scale;\n"
"}\n"
/* dev86 stage 6: the kept blocks of each token past the indexer's top-k, chosen on the GPU (RL_QWEN4_GPU_SELECT). The
 * set is the reference's (q4_select, q4_scored_cmp): the n_top highest scores, equal scores to the lower block. A radix
 * select over order-preserving keys of the float scores finds the n_top-th largest key and how many blocks equal to it
 * are kept (the lowest ones); the kept blocks' positions then go to the token's cell row in ascending block order,
 * followed by the unfinished block's positions, and the blocks to sel. One threadgroup per token; a token with at most
 * n_top finished blocks returns (the host wrote its cells). */
"struct q4_sel_p { uint pos0, kpool, n_top, stride, max_cells; };\n"
"static inline uint q4_key(float f) { if (f == 0.0f) f = 0.0f; const uint u = as_type<uint>(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }\n"
/* exclusive prefix sum of v over the threadgroup (<= 32 SIMD groups); *total gets the sum */
"static inline uint q4_tg_scan(uint v, threadgroup uint *part, uint ntg, ushort lane, ushort sg, thread uint *total) {\n"
"    const uint ex = simd_prefix_exclusive_sum(v), s = simd_sum(v);\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (lane == 0) part[sg] = s;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    uint before = 0u, all = 0u;\n"
"    for (uint k = 0; k < (ntg + 31u) / 32u; ++k) { if (k < sg) before += part[k]; all += part[k]; }\n"
"    *total = all;\n"
"    return before + ex;\n"
"}\n"
"kernel void q4_blk_select(device const float *score [[buffer(0)]], device uint *cells [[buffer(1)]], device int *sel [[buffer(2)]],\n"
"    constant q4_sel_p &p [[buffer(3)]], uint tok [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],\n"
"    uint ntg [[threads_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
"    threadgroup atomic_uint hist[256]; threadgroup uint part[32]; threadgroup uint pick[2];\n"
"    const uint pos = p.pos0 + tok, n_vis = (pos + 1u) / p.kpool;\n"
"    if (n_vis <= p.n_top) return;\n"
"    device const float *s = score + ulong(tok) * p.stride;\n"
"    uint prefix = 0u, mask = 0u, need = p.n_top;   /* need: blocks still to take among those whose key matches prefix on mask */\n"
"    for (int shift = 24; shift >= 0; shift -= 8) {\n"
"        for (uint i = tid; i < 256u; i += ntg) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint b = tid; b < n_vis; b += ntg) { const uint k = q4_key(s[b]); if ((k & mask) == prefix) atomic_fetch_add_explicit(&hist[(k >> uint(shift)) & 255u], 1u, memory_order_relaxed); }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (tid == 0u) {   /* the digit holding the need-th largest key, and how many to take from it */\n"
"            uint d = 255u, above = 0u;\n"
"            for (;; --d) { const uint c = atomic_load_explicit(&hist[d], memory_order_relaxed); if (above + c >= need || d == 0u) break; above += c; }\n"
"            pick[0] = d; pick[1] = need - above;\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        prefix |= pick[0] << uint(shift); mask |= 255u << uint(shift); need = pick[1];\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
/* prefix: the n_top-th largest key; need: the blocks with that key to keep, lowest first. Each thread a contiguous range. */
"    const uint per = (n_vis + ntg - 1u) / ntg, b0 = min(tid * per, n_vis), b1 = min(b0 + per, n_vis);\n"
"    uint gt = 0u, eq = 0u, total;\n"
"    for (uint b = b0; b < b1; ++b) { const uint k = q4_key(s[b]); gt += k > prefix; eq += k == prefix; }\n"
"    const uint eq_before = q4_tg_scan(eq, part, ntg, lane, sg, &total);\n"
"    const uint take = eq_before >= need ? 0u : min(eq, need - eq_before);\n"
"    uint at = q4_tg_scan(gt + take, part, ntg, lane, sg, &total);\n"
"    device uint *c = cells + ulong(tok) * p.max_cells; device int *so = sel + ulong(tok) * p.n_top; uint taken = 0u;\n"
"    for (uint b = b0; b < b1; ++b) {\n"
"        const uint k = q4_key(s[b]);\n"
"        if (k > prefix || (k == prefix && taken < take)) {\n"
"            taken += k == prefix; so[at] = int(b);\n"
"            for (uint j = 0; j < p.kpool; ++j) c[at * p.kpool + j] = b * p.kpool + j;\n"
"            at++;\n"
"        }\n"
"    }\n"
"    for (uint i = tid; n_vis * p.kpool + i <= pos; i += ntg) c[p.n_top * p.kpool + i] = n_vis * p.kpool + i;\n"
"}\n"
/* per token, threads [0, nq): the query of each head from [query | gate]; threads [nq, nq + nkv): the token's key */
"kernel void q4_attn_prep(device const float *qfull [[buffer(0)]], device const float *kraw [[buffer(1)]], device const float *q_norm [[buffer(2)]], device const float *k_norm [[buffer(3)]],\n"
"    device const float *cs [[buffer(4)]], device float *query [[buffer(5)]], device float *key [[buffer(6)]], constant q4_at_p &p [[buffer(7)]], device float *gate [[buffer(8)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    const uint D = p.D; const uint tok = gid / (p.nq + p.nkv); const uint t = gid - tok * (p.nq + p.nkv); device const float *c = cs + tok * p.n_rot;\n"
"    if (t < p.nq) {   /* the query, and the head's gate as its own row (the engine's decode attention reads it there) */\n"
"        device const float *src = qfull + (tok * p.nq + t) * 2u * D;\n"
"        q4_norm_rope(src, q_norm, query + (tok * p.nq + t) * D, D, p.eps, c, p.n_rot);\n"
"        for (uint i = 0; i < D; ++i) gate[(tok * p.nq + t) * D + i] = src[D + i];\n"
"    }\n"
"    else q4_norm_rope(kraw + tok * p.kvw + (t - p.nq) * D, k_norm, key + tok * p.kvw + (t - p.nq) * D, D, p.eps, c, p.n_rot);\n"
"}\n"
/* RL_QWEN4_KV_F16: K and V are computed in float32 into scratch and rounded here into the half caches, so every path
 * stores the same halves */
"kernel void q4_kv_store(device const float *k [[buffer(0)]], device const float *v [[buffer(1)]], device RL_KV *kc [[buffer(2)]], device RL_KV *vc [[buffer(3)]],\n"
"    uint gid [[thread_position_in_grid]]) { kc[gid] = RL_KV(k[gid]); vc[gid] = RL_KV(v[gid]); }\n"
"kernel void q4_attn_score(device const float *query [[buffer(0)]], device const RL_KV *kc [[buffer(1)]], device const uint *cells [[buffer(2)]], device float *sc [[buffer(3)]],\n"
"    constant q4_at_p &p [[buffer(4)]], device const uint *nc [[buffer(5)]], uint gid [[thread_position_in_grid]]) {\n"
"    const uint tok = gid / (p.nq * p.n_cells); const uint r = gid - tok * p.nq * p.n_cells;\n"
"    const uint h = r / p.n_cells; const uint c = r - h * p.n_cells; const uint kvh = h / (p.nq / p.nkv);\n"
"    if (c >= nc[tok]) return;\n"
"    device const float *q = query + (tok * p.nq + h) * p.D; device const RL_KV *k = kc + ulong(cells[tok * p.max_cells + c]) * p.kvw + kvh * p.D;\n"
"    float acc = 0.0f;\n"
"    for (uint i = 0; i < p.D; ++i) acc = fma(q[i], float(k[i]), acc);\n"
"    sc[(tok * p.nq + h) * p.max_cells + c] = acc * p.scale;\n"
"}\n"
"kernel void q4_attn_soft(device float *sc [[buffer(0)]], constant q4_at_p &p [[buffer(1)]], device const uint *nc [[buffer(2)]], uint h [[thread_position_in_grid]]) {\n"
"    device float *s = sc + h * p.max_cells; const uint n = nc[h / p.nq]; float mx = s[0]; float denom = 0.0f;\n"
"    for (uint c = 1; c < n; ++c) mx = max(mx, s[c]);\n"
"    for (uint c = 0; c < n; ++c) { const float e = exp(s[c] - mx); s[c] = e; denom += e; }\n"
"    for (uint c = 0; c < n; ++c) s[c] = s[c] / denom;\n"
"}\n"
/* value i of head h: the attended values weighted by the probabilities, times sigmoid of the head's gate */
"kernel void q4_attn_out(device const float *sc [[buffer(0)]], device const RL_KV *vc [[buffer(1)]], device const uint *cells [[buffer(2)]], device const float *qfull [[buffer(3)]],\n"
"    device float *gated [[buffer(4)]], constant q4_at_p &p [[buffer(5)]], device const uint *nc [[buffer(6)]], uint gid [[thread_position_in_grid]]) {\n"
"    const uint D = p.D; const uint h = gid / D; const uint i = gid - h * D; const uint tok = h / p.nq; const uint kvh = (h - tok * p.nq) / (p.nq / p.nkv);\n"
"    device const float *s = sc + h * p.max_cells; device const uint *ct = cells + tok * p.max_cells; const uint n = nc[tok]; float acc = 0.0f;\n"
"    for (uint c = 0; c < n; ++c) acc = fma(s[c], float(vc[ulong(ct[c]) * p.kvw + kvh * D + i]), acc);\n"
"    gated[gid] = acc * q4_sigmoid(qfull[h * 2u * D + D + i]);\n"
"}\n"
/* dev86 stage 6: decode attention of one token over gathered positions (its row of cells: the kept blocks and the
 * unfinished one), RL_QWEN4_ATTN_GATHER. The engine's split-K decode kernels (dev26 attn_gqa_split, dev35/dev67
 * attn_gqa_split_g) with the position of row r read from cells[r]; the engine's attn_gqa_merge combines the partials.
 * K/V rows [position][kv head][head_dim] of RL_KV (float, or half with RL_QWEN4_KV_F16), as this backend keeps them. */
"kernel void q4_attn_gsplit(device const float *query [[buffer(0)]], device const RL_KV *key_cache [[buffer(1)]],\n"
"    device const RL_KV *value_cache [[buffer(2)]], device float2 *part_ml [[buffer(3)]], device float *part_acc [[buffer(4)]],\n"
"    constant uint &head_dim [[buffer(5)]], constant uint &query_heads [[buffer(6)]], constant uint &kv_heads [[buffer(7)]], constant uint &seq_len [[buffer(8)]],\n"
"    device const uint *cells [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],\n"
"    ushort simd_lane [[thread_index_in_simdgroup]], ushort simd_id [[simdgroup_index_in_threadgroup]]) {\n"
"    threadgroup float scores[256]; threadgroup float qv[256]; threadgroup float red[8]; threadgroup uint cl[256];\n"
"    const uint block = tg.x, head = tg.y, nblocks = (seq_len + 255u) / 256u;\n"
"    if (head >= query_heads || block >= nblocks) return;\n"
"    const uint start = block * 256u, len = min(256u, seq_len - start);\n"
"    const uint kv_head = head / (query_heads / kv_heads); const float scale = rsqrt(float(head_dim));\n"
"    if (tid < head_dim) qv[tid] = query[head * head_dim + tid];\n"
"    if (tid < len) cl[tid] = cells[start + tid];\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint p = simd_id; p < len; p += 8u) {\n"
"        device const RL_KV *kr = key_cache + ulong(cl[p] * kv_heads + kv_head) * head_dim; float dot = 0.0f;\n"
"        for (uint i = simd_lane; i < head_dim; i += 32u) dot = fma(qv[i], float(kr[i]), dot);\n"
"        dot = simd_sum(dot); if (simd_lane == 0) scores[p] = dot * scale;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float bm = tid < len ? scores[tid] : -INFINITY;\n"
"    bm = simd_max(bm); if (simd_lane == 0) red[simd_id] = bm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    bm = red[0]; for (uint k = 1; k < 8u; ++k) bm = max(bm, red[k]);\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float e = 0.0f; if (tid < len) { e = exp(scores[tid] - bm); scores[tid] = e; }\n"
"    e = simd_sum(e); if (simd_lane == 0) red[simd_id] = e; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    const ulong part = ulong(head) * nblocks + block;\n"
"    if (tid == 0u) { float bl = 0.0f; for (uint k = 0; k < 8u; ++k) bl += red[k]; part_ml[part] = float2(bm, bl); }\n"
"    if (tid < head_dim) {\n"
"        float acc = 0.0f; for (uint p = 0; p < len; ++p) acc = fma(scores[p], float(value_cache[ulong(cl[p] * kv_heads + kv_head) * head_dim + tid]), acc);\n"
"        part_acc[part * head_dim + tid] = acc;\n"
"    }\n"
"}\n"
"kernel void q4_attn_gsplit_g(device const float *query [[buffer(0)]], device const RL_KV *key_cache [[buffer(1)]],\n"
"    device const RL_KV *value_cache [[buffer(2)]], device float2 *part_ml [[buffer(3)]], device float *part_acc [[buffer(4)]],\n"
"    constant uint &head_dim [[buffer(5)]], constant uint &query_heads [[buffer(6)]], constant uint &kv_heads [[buffer(7)]], constant uint &seq_len [[buffer(8)]],\n"
"    constant uint &blk [[buffer(9)]], device const uint *cells [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],\n"
"    ushort simd_lane [[thread_index_in_simdgroup]], ushort simd_id [[simdgroup_index_in_threadgroup]]) {\n"
"    threadgroup float4 qv[8 * 64]; threadgroup float sc[8 * 256]; threadgroup uint cl[256];\n"
"    const uint block = tg.x, kvh = tg.y, nblocks = (seq_len + blk - 1u) / blk, G = query_heads / kv_heads;\n"
"    if (kvh >= kv_heads || block >= nblocks) return;\n"
"    const uint start = block * blk, len = min(blk, seq_len - start); const float scale = rsqrt(float(head_dim));\n"
"    for (uint i = tid; i < G * 64u; i += 256u) qv[i] = ((device const float4 *)(query + (kvh * G + i / 64u) * 256u))[i % 64u];\n"
"    if (tid < len) cl[tid] = cells[start + tid];\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint r = tid >> 3; r < len; r += 32u) {   /* eight lanes per key row */\n"
"        const uint sub = tid & 7u;\n"
"        device const RL_KV4 *kr = (device const RL_KV4 *)(key_cache + ulong(cl[r] * kv_heads + kvh) * 256u);\n"
"        float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};\n"
"        for (uint j = 0; j < 8u; ++j) { const uint i = j * 8u + sub; const float4 k = float4(kr[i]); for (uint h = 0; h < 8u; ++h) if (h < G) a[h] += dot(qv[h * 64u + i], k); }\n"
"        for (uint h = 0; h < 8u; ++h) if (h < G) {\n"
"            float t = a[h]; t += simd_shuffle_xor(t, 1); t += simd_shuffle_xor(t, 2); t += simd_shuffle_xor(t, 4);\n"
"            if (sub == 0u) sc[h * 256u + r] = t * scale;\n"
"        }\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (simd_id < G) {   /* simdgroup h: softmax statistics of query head h over the block */\n"
"        const uint h = simd_id; float bm = -INFINITY;\n"
"        for (uint p = simd_lane; p < len; p += 32u) bm = max(bm, sc[h * 256u + p]);\n"
"        bm = simd_max(bm); float e = 0.0f;\n"
"        for (uint p = simd_lane; p < len; p += 32u) { const float v = exp(sc[h * 256u + p] - bm); sc[h * 256u + p] = v; e += v; }\n"
"        e = simd_sum(e);\n"
"        if (simd_lane == 0) part_ml[ulong(kvh * G + h) * nblocks + block] = float2(bm, e);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid < head_dim) {\n"
"        device const RL_KV *vc = value_cache + ulong(kvh) * 256u + tid; const ulong stride = ulong(kv_heads) * 256u;\n"
"        float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};\n"
"        uint p = 0;\n"
"        for (; p + 8u <= len; p += 8u) {\n"
"            float v[8]; for (uint j = 0; j < 8u; ++j) v[j] = vc[ulong(cl[p + j]) * stride];\n"
"            for (uint h = 0; h < 8u; ++h) if (h < G) for (uint j = 0; j < 8u; ++j) a[h] = fma(sc[h * 256u + p + j], v[j], a[h]);\n"
"        }\n"
"        for (; p < len; ++p) { const float v = vc[ulong(cl[p]) * stride]; for (uint h = 0; h < 8u; ++h) if (h < G) a[h] = fma(sc[h * 256u + p], v, a[h]); }\n"
"        for (uint h = 0; h < 8u; ++h) if (h < G) part_acc[(ulong(kvh * G + h) * nblocks + block) * 256u + tid] = a[h];\n"
"    }\n"
"}\n"
/* dev86 stage 6: the same split-K over the cell rows of a prefill chunk past the top-k (RL_QWEN4_PREFILL_GATHER),
 * grouped heads of 256 only: grid (blocks, KV heads, tokens), token z with ncells[z] cells, partials at
 * ((z * query_heads + head) * nbmax + block); q4_attn_gmerge combines them per (head, token) as attn_gqa_merge does. */
"kernel void q4_attn_gsplit_gb(device const float *query [[buffer(0)]], device const RL_KV *key_cache [[buffer(1)]],\n"
"    device const RL_KV *value_cache [[buffer(2)]], device float2 *part_ml [[buffer(3)]], device float *part_acc [[buffer(4)]],\n"
"    constant uint &head_dim [[buffer(5)]], constant uint &query_heads [[buffer(6)]], constant uint &kv_heads [[buffer(7)]], constant uint &max_cells [[buffer(8)]],\n"
"    constant uint &blk [[buffer(9)]], device const uint *cells [[buffer(10)]], device const uint *ncells [[buffer(11)]], constant uint &nbmax [[buffer(12)]],\n"
"    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],\n"
"    ushort simd_lane [[thread_index_in_simdgroup]], ushort simd_id [[simdgroup_index_in_threadgroup]]) {\n"
"    threadgroup float4 qv[8 * 64]; threadgroup float sc[8 * 256]; threadgroup uint cl[256];\n"
"    const uint block = tg.x, kvh = tg.y, z = tg.z, seq_len = ncells[z], nblocks = (seq_len + blk - 1u) / blk, G = query_heads / kv_heads;\n"
"    if (kvh >= kv_heads || block >= nblocks) return;\n"
"    const uint start = block * blk, len = min(blk, seq_len - start); const float scale = rsqrt(float(head_dim));\n"
"    device const float *qz = query + ulong(z) * query_heads * 256u;\n"
"    for (uint i = tid; i < G * 64u; i += 256u) qv[i] = ((device const float4 *)(qz + (kvh * G + i / 64u) * 256u))[i % 64u];\n"
"    if (tid < len) cl[tid] = cells[ulong(z) * max_cells + start + tid];\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint r = tid >> 3; r < len; r += 32u) {\n"
"        const uint sub = tid & 7u;\n"
"        device const RL_KV4 *kr = (device const RL_KV4 *)(key_cache + ulong(cl[r] * kv_heads + kvh) * 256u);\n"
"        float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};\n"
"        for (uint j = 0; j < 8u; ++j) { const uint i = j * 8u + sub; const float4 k = float4(kr[i]); for (uint h = 0; h < 8u; ++h) if (h < G) a[h] += dot(qv[h * 64u + i], k); }\n"
"        for (uint h = 0; h < 8u; ++h) if (h < G) {\n"
"            float t = a[h]; t += simd_shuffle_xor(t, 1); t += simd_shuffle_xor(t, 2); t += simd_shuffle_xor(t, 4);\n"
"            if (sub == 0u) sc[h * 256u + r] = t * scale;\n"
"        }\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    const ulong pbase = ulong(z) * query_heads * nbmax;\n"
"    if (simd_id < G) {\n"
"        const uint h = simd_id; float bm = -INFINITY;\n"
"        for (uint p = simd_lane; p < len; p += 32u) bm = max(bm, sc[h * 256u + p]);\n"
"        bm = simd_max(bm); float e = 0.0f;\n"
"        for (uint p = simd_lane; p < len; p += 32u) { const float v = exp(sc[h * 256u + p] - bm); sc[h * 256u + p] = v; e += v; }\n"
"        e = simd_sum(e);\n"
"        if (simd_lane == 0) part_ml[pbase + ulong(kvh * G + h) * nbmax + block] = float2(bm, e);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid < head_dim) {\n"
"        device const RL_KV *vc = value_cache + ulong(kvh) * 256u + tid; const ulong stride = ulong(kv_heads) * 256u;\n"
"        float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};\n"
"        uint p = 0;\n"
"        for (; p + 8u <= len; p += 8u) {\n"
"            float v[8]; for (uint j = 0; j < 8u; ++j) v[j] = vc[ulong(cl[p + j]) * stride];\n"
"            for (uint h = 0; h < 8u; ++h) if (h < G) for (uint j = 0; j < 8u; ++j) a[h] = fma(sc[h * 256u + p + j], v[j], a[h]);\n"
"        }\n"
"        for (; p < len; ++p) { const float v = vc[ulong(cl[p]) * stride]; for (uint h = 0; h < 8u; ++h) if (h < G) a[h] = fma(sc[h * 256u + p], v, a[h]); }\n"
"        for (uint h = 0; h < 8u; ++h) if (h < G) part_acc[(pbase + ulong(kvh * G + h) * nbmax + block) * 256u + tid] = a[h];\n"
"    }\n"
"}\n"
"kernel void q4_attn_gmerge(device const float2 *part_ml [[buffer(0)]], device const float *part_acc [[buffer(1)]],\n"
"    device const float *gate [[buffer(2)]], device float *gated [[buffer(3)]], constant uint &head_dim [[buffer(4)]], constant uint &query_heads [[buffer(5)]],\n"
"    constant uint &blk [[buffer(6)]], device const uint *ncells [[buffer(7)]], constant uint &nbmax [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],\n"
"    uint2 tp [[thread_position_in_threadgroup]], uint2 ntg [[threads_per_threadgroup]], ushort simd_lane [[thread_index_in_simdgroup]], ushort simd_id [[simdgroup_index_in_threadgroup]]) {\n"
"    threadgroup float red[32];\n"
"    const uint head = tg.x, z = tg.y, tid = tp.x, nthreads = ntg.x, seq_len = ncells[z], nblocks = (seq_len + blk - 1u) / blk;\n"
"    const ulong row = ulong(z) * query_heads + head;\n"
"    device const float2 *ml = part_ml + row * nbmax;\n"
"    float M = -INFINITY; for (uint b = tid; b < nblocks; b += nthreads) M = max(M, ml[b].x);\n"
"    M = simd_max(M); if (simd_lane == 0) red[simd_id] = M;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    M = red[0]; for (uint s = 1; s < (nthreads + 31u) / 32u; ++s) M = max(M, red[s]);\n"
"    if (tid >= head_dim || seq_len == 0u) return;\n"
"    device const float *pa = part_acc + row * nbmax * head_dim + tid;\n"
"    float l = 0.0f, acc = 0.0f; uint b = 0;\n"
"    for (; b + 4u <= nblocks; b += 4u) {\n"
"        float2 m4[4]; float a4[4]; for (uint j = 0; j < 4u; ++j) { m4[j] = ml[b + j]; a4[j] = pa[ulong(b + j) * head_dim]; }\n"
"        for (uint j = 0; j < 4u; ++j) { const float w = exp(m4[j].x - M); l = fma(m4[j].y, w, l); acc = fma(a4[j], w, acc); }\n"
"    }\n"
"    for (; b < nblocks; ++b) { const float w = exp(ml[b].x - M); l = fma(ml[b].y, w, l); acc = fma(pa[ulong(b) * head_dim], w, acc); }\n"
"    const ulong o = row * head_dim + tid; gated[o] = (acc / l) / (1.0f + exp(-gate[o]));\n"
"}\n"
/* ---- decode matrix products of Q8_0 (type 8) and F32 (type 0) rows: a threadgroup per row, each thread 8 values per
 *      step (a quarter of a Q8_0 block), float4 activation loads; the long rows of few-row matrices get up to 8 SIMD groups.
 *      Q8_0 rows shorter than 1024 keep the engine's kernel (4 rows of 256 per SIMD group were faster than this) ---- */
/* one thread's part of row `row`: 8 values per step (rows of Q8_0 or F32, ncols a multiple of 8) */
"static inline float q4_wide_part(device const uchar *w, uint row, uint ncols, device const float *x, uint type, uint tid, uint ntg) {\n"
"    const uint chunks = ncols / 8u; float acc = 0.0f;\n"
"    if (type == 8u) {\n"
"        device const uchar *rp = w + ulong(row) * (ncols / 32u) * 34u;\n"
"        for (uint c = tid; c < chunks; c += ntg) {\n"
"            device const uchar *bp = rp + (c >> 2) * 34u; const float d = float(as_type<half>(*(device const ushort *)bp));\n"
"            device const ushort *q = (device const ushort *)(bp + 2u + (c & 3u) * 8u);\n"
"            const char2 a = as_type<char2>(q[0]), b = as_type<char2>(q[1]), e = as_type<char2>(q[2]), f = as_type<char2>(q[3]);\n"
"            const float4 x0 = *(device const float4 *)(x + c * 8u), x1 = *(device const float4 *)(x + c * 8u + 4u);\n"
"            acc += d * (dot(x0, float4(a.x, a.y, b.x, b.y)) + dot(x1, float4(e.x, e.y, f.x, f.y)));\n"
"        }\n"
"    } else {\n"
"        device const float4 *rp = (device const float4 *)(w + ulong(row) * ncols * 4u);\n"
"        for (uint c = tid; c < chunks; c += ntg) acc += dot(rp[2u * c], *(device const float4 *)(x + c * 8u)) + dot(rp[2u * c + 1u], *(device const float4 *)(x + c * 8u + 4u));\n"
"    }\n"
"    return acc;\n"
"}\n"
/* the threadgroup's sum of the parts (every thread gets it) */
"static inline float q4_wide_sum(float acc, threadgroup float *part, uint tid, uint ntg, ushort lane, ushort sg) {\n"
"    acc = simd_sum(acc);\n"
"    if (ntg == 32u) return acc;\n"
"    if (lane == 0) part[sg] = acc;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float t = 0.0f; for (uint s = 0; s < ntg / 32u; ++s) t += part[s];\n"
"    return t;\n"
"}\n"
/* rows [0, nmain) of w into out; with nmain < the grid, the row after them is row 0 of w2 into out2[0] (the router and the
 * shared expert's scalar gate in one dispatch) */
"kernel void q4_rows_wide(device const uchar *w [[buffer(0)]], constant uint &ncols [[buffer(1)]], device const float *x [[buffer(2)]], device float *out [[buffer(3)]],\n"
"    constant uint &type [[buffer(4)]], device const uchar *w2 [[buffer(5)]], device float *out2 [[buffer(6)]], constant uint &nmain [[buffer(7)]],\n"
"    uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint ntg [[threads_per_threadgroup]],\n"
"    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
"    threadgroup float part[8];\n"
"    const bool extra = row >= nmain;\n"
"    const float r = q4_wide_sum(q4_wide_part(extra ? w2 : w, extra ? 0u : row, ncols, x, type, tid, ntg), part, tid, ntg, lane, sg);\n"
"    if (tid == 0) { if (extra) out2[0] = r; else out[row] = r; }\n"
"}\n"
/* the shared expert's gate and up rows of one threadgroup and the SiLU product: act[row] = silu(gate . x) * (up . x) */
"kernel void q4_sh_gu(device const uchar *wg [[buffer(0)]], constant uint &ncols [[buffer(1)]], device const float *x [[buffer(2)]], device float *act [[buffer(3)]],\n"
"    constant uint &type [[buffer(4)]], device const uchar *wu [[buffer(5)]],\n"
"    uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint ntg [[threads_per_threadgroup]],\n"
"    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
"    threadgroup float pg[8]; threadgroup float pu[8];\n"
"    const float g = q4_wide_sum(q4_wide_part(wg, row, ncols, x, type, tid, ntg), pg, tid, ntg, lane, sg);\n"
"    const float u = q4_wide_sum(q4_wide_part(wu, row, ncols, x, type, tid, ntg), pu, tid, ntg, lane, sg);\n"
"    if (tid == 0) act[row] = q4_silu(g) * u;\n"
"}\n"
/* dev86, the MTP verify: q4_rows_wide and q4_sh_gu over two activation vectors, three with q4_three (depth 2), each sum
 * in the 1-vector kernels' order */
"constant bool q4_three_in [[function_constant(20)]];\n"
"constant bool q4_three = is_function_constant_defined(q4_three_in) && q4_three_in;\n"
"static inline void q4_wide_part2(device const uchar *w, uint row, uint ncols, device const float *x, device const float *x1, device const float *x2,\n"
"    uint type, uint tid, uint ntg, thread float &a0, thread float &a1, thread float &a2) {\n"
"    const uint chunks = ncols / 8u; float acc = 0.0f, acc1 = 0.0f, acc2 = 0.0f;\n"
"    if (type == 8u) {\n"
"        device const uchar *rp = w + ulong(row) * (ncols / 32u) * 34u;\n"
"        for (uint c = tid; c < chunks; c += ntg) {\n"
"            device const uchar *bp = rp + (c >> 2) * 34u; const float d = float(as_type<half>(*(device const ushort *)bp));\n"
"            device const ushort *q = (device const ushort *)(bp + 2u + (c & 3u) * 8u);\n"
"            const char2 a = as_type<char2>(q[0]), b = as_type<char2>(q[1]), e = as_type<char2>(q[2]), f = as_type<char2>(q[3]);\n"
"            const float4 w0 = float4(a.x, a.y, b.x, b.y), w1 = float4(e.x, e.y, f.x, f.y);\n"
"            const float4 x0 = *(device const float4 *)(x + c * 8u), x1v = *(device const float4 *)(x + c * 8u + 4u);\n"
"            const float4 y0 = *(device const float4 *)(x1 + c * 8u), y1 = *(device const float4 *)(x1 + c * 8u + 4u);\n"
"            acc += d * (dot(x0, w0) + dot(x1v, w1));\n"
"            acc1 += d * (dot(y0, w0) + dot(y1, w1));\n"
"            if (q4_three) acc2 += d * (dot(*(device const float4 *)(x2 + c * 8u), w0) + dot(*(device const float4 *)(x2 + c * 8u + 4u), w1));\n"
"        }\n"
"    } else {\n"
"        device const float4 *rp = (device const float4 *)(w + ulong(row) * ncols * 4u);\n"
"        for (uint c = tid; c < chunks; c += ntg) {\n"
"            const float4 w0 = rp[2u * c], w1 = rp[2u * c + 1u];\n"
"            acc += dot(w0, *(device const float4 *)(x + c * 8u)) + dot(w1, *(device const float4 *)(x + c * 8u + 4u));\n"
"            acc1 += dot(w0, *(device const float4 *)(x1 + c * 8u)) + dot(w1, *(device const float4 *)(x1 + c * 8u + 4u));\n"
"            if (q4_three) acc2 += dot(w0, *(device const float4 *)(x2 + c * 8u)) + dot(w1, *(device const float4 *)(x2 + c * 8u + 4u));\n"
"        }\n"
"    }\n"
"    a0 = acc; a1 = acc1; a2 = acc2;\n"
"}\n"
"kernel void q4_rows_wide2(device const uchar *w [[buffer(0)]], constant uint &ncols [[buffer(1)]], device const float *x [[buffer(2)]], device float *out [[buffer(3)]],\n"
"    constant uint &type [[buffer(4)]], device const uchar *w2 [[buffer(5)]], device float *out2 [[buffer(6)]], constant uint &nmain [[buffer(7)]],\n"
"    device const float *x1 [[buffer(8)]], device float *out1 [[buffer(9)]], device float *out21 [[buffer(10)]],\n"
"    device const float *x2 [[buffer(11), function_constant(q4_three)]], device float *out_2 [[buffer(12), function_constant(q4_three)]],\n"
"    device float *out22 [[buffer(13), function_constant(q4_three)]],\n"
"    uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint ntg [[threads_per_threadgroup]],\n"
"    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
"    threadgroup float part[8]; threadgroup float part1[8]; threadgroup float part2[8];\n"
"    const bool extra = row >= nmain; float a0, a1, a2;\n"
"    device const float *xx2 = x; if (q4_three) xx2 = x2;\n"
"    q4_wide_part2(extra ? w2 : w, extra ? 0u : row, ncols, x, x1, xx2, type, tid, ntg, a0, a1, a2);\n"
"    const float r = q4_wide_sum(a0, part, tid, ntg, lane, sg);\n"
"    const float r1 = q4_wide_sum(a1, part1, tid, ntg, lane, sg);\n"
"    if (tid == 0) { if (extra) { out2[0] = r; out21[0] = r1; } else { out[row] = r; out1[row] = r1; } }\n"
"    if (q4_three) { const float r2 = q4_wide_sum(a2, part2, tid, ntg, lane, sg); if (tid == 0) { if (extra) out22[0] = r2; else out_2[row] = r2; } }\n"
"}\n"
"kernel void q4_sh_gu2(device const uchar *wg [[buffer(0)]], constant uint &ncols [[buffer(1)]], device const float *x [[buffer(2)]], device float *act [[buffer(3)]],\n"
"    constant uint &type [[buffer(4)]], device const uchar *wu [[buffer(5)]], device const float *x1 [[buffer(6)]], device float *act1 [[buffer(7)]],\n"
"    device const float *x2 [[buffer(8), function_constant(q4_three)]], device float *act2 [[buffer(9), function_constant(q4_three)]],\n"
"    uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint ntg [[threads_per_threadgroup]],\n"
"    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
"    threadgroup float pg[8]; threadgroup float pu[8]; threadgroup float pg1[8]; threadgroup float pu1[8]; threadgroup float pg2[8]; threadgroup float pu2[8];\n"
"    float g0, g1, g2, u0, u1, u2;\n"
"    device const float *xx2 = x; if (q4_three) xx2 = x2;\n"
"    q4_wide_part2(wg, row, ncols, x, x1, xx2, type, tid, ntg, g0, g1, g2);\n"
"    q4_wide_part2(wu, row, ncols, x, x1, xx2, type, tid, ntg, u0, u1, u2);\n"
"    const float g = q4_wide_sum(g0, pg, tid, ntg, lane, sg); const float u = q4_wide_sum(u0, pu, tid, ntg, lane, sg);\n"
"    const float gb = q4_wide_sum(g1, pg1, tid, ntg, lane, sg); const float ub = q4_wide_sum(u1, pu1, tid, ntg, lane, sg);\n"
"    if (tid == 0) { act[row] = q4_silu(g) * u; act1[row] = q4_silu(gb) * ub; }\n"
"    if (q4_three) { const float gc = q4_wide_sum(g2, pg2, tid, ntg, lane, sg); const float uc = q4_wide_sum(u2, pu2, tid, ntg, lane, sg); if (tid == 0) act2[row] = q4_silu(gc) * uc; }\n"
"}\n"
/* ---- shared expert ---- */
"kernel void q4_sh_act(device const float *g [[buffer(0)]], device const float *u [[buffer(1)]], device float *act [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"    act[i] = q4_silu(g[i]) * u[i];\n"
"}\n"
/* ---- n-gram embedding ---- */
/* pos: the ring slot of the chunk's first token; dil: the n-gram size; hist = (K - 1) * dil: the ring's slots */
"struct q4_ple_p { uint H, hc, K, pos, dil, hist, ntok; float eps; };\n"
/* one threadgroup of 256 threads per (token, stream): gate = sigmoid(signed sqrt(normed key . normed stream / sqrt(H))),
 * gated = value * gate, normed = RMSNorm(gated) * w */
"kernel void q4_ple_gate(device const float *key [[buffer(0)]], device const float *value [[buffer(1)]], device const float *res [[buffer(2)]], device const float *nk [[buffer(3)]],\n"
"    device const float *nq [[buffer(4)]], device const float *nc [[buffer(5)]], device float *gated [[buffer(6)]], device float *normed [[buffer(7)]], constant q4_ple_p &p [[buffer(8)]],\n"
"    uint gid [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]],\n"
"    ushort simd_lane [[thread_index_in_simdgroup]], ushort simd_id [[simdgroup_index_in_threadgroup]]) {\n"
"    threadgroup float pa[8]; threadgroup float pb[8]; threadgroup float pc[8]; threadgroup float pd[8];\n"
"    const uint H = p.H; const uint g = gid / 256u; const uint o = g * H; const uint wo = (g % p.hc) * H;\n"
"    device const float *value_t = value + (g / p.hc) * H;\n"
"    float a = 0.0f, b = 0.0f;\n"
"    for (uint i = tid; i < H; i += 256u) { a = fma(key[o + i], key[o + i], a); b = fma(res[o + i], res[o + i], b); }\n"
"    a = simd_sum(a); b = simd_sum(b); if (simd_lane == 0) { pa[simd_id] = a; pb[simd_id] = b; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float ta = 0.0f, tb = 0.0f; for (uint k = 0; k < 8u; ++k) { ta += pa[k]; tb += pb[k]; }\n"
"    const float ik = rsqrt(ta / float(H) + p.eps); const float iq = rsqrt(tb / float(H) + p.eps);\n"
"    float d = 0.0f;\n"
"    for (uint i = tid; i < H; i += 256u) d = fma(key[o + i] * ik * nk[wo + i], res[o + i] * iq * nq[wo + i], d);\n"
"    d = simd_sum(d); if (simd_lane == 0) pc[simd_id] = d; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float dot_ = 0.0f; for (uint k = 0; k < 8u; ++k) dot_ += pc[k];\n"
"    dot_ = dot_ / sqrt(float(H));\n"
"    const float mag = sqrt(max(fabs(dot_), 1e-6f));\n"
"    const float gv = q4_sigmoid(dot_ > 0.0f ? mag : (dot_ < 0.0f ? -mag : 0.0f));\n"
"    float e = 0.0f;\n"
"    for (uint i = tid; i < H; i += 256u) { const float v = value_t[i] * gv; gated[o + i] = v; e = fma(v, v, e); }\n"
"    e = simd_sum(e); if (simd_lane == 0) pd[simd_id] = e; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float te = 0.0f; for (uint k = 0; k < 8u; ++k) te += pd[k];\n"
"    const float ig = rsqrt(te / float(H) + p.eps);\n"
"    for (uint i = tid; i < H; i += 256u) normed[o + i] = gated[o + i] * ig * nc[wo + i];\n"
"}\n"
/* depthwise causal convolution dilated by the n-gram size over the last (K - 1) * ngram inputs, one thread per (token,
 * channel): res += gated + silu(w[K - 1] * x + sum_k w[k] * x[-(K - 1 - k) * dil]); an input before the chunk comes
 * from the ring (token t's slot is (pos + t) % hist) */
"kernel void q4_ple_conv(device float *res [[buffer(0)]], device const float *gated [[buffer(1)]], device const float *normed [[buffer(2)]], device const float *ring [[buffer(3)]],\n"
"    device const float *w [[buffer(4)]], constant q4_ple_p &p [[buffer(5)]], uint gid [[thread_position_in_grid]]) {\n"
"    const uint W = p.H * p.hc; const uint t = gid / W; const uint c = gid - t * W; device const float *wc = w + c * p.K;\n"
"    float acc = wc[p.K - 1u] * normed[gid];\n"
"    for (uint k = 0; k + 1u < p.K; ++k) {\n"
"        const uint lag = (p.K - 1u - k) * p.dil;\n"
"        acc += wc[k] * (t >= lag ? normed[gid - lag * W] : ring[((p.pos + t + p.hist - lag) % p.hist) * W + c]);\n"
"    }\n"
"    res[gid] += gated[gid] + q4_silu(acc);\n"
"}\n"
/* after the convolution: the chunk's last min(ntok, hist) inputs into their ring slots */
"kernel void q4_ple_ring(device float *ring [[buffer(0)]], device const float *normed [[buffer(1)]], constant q4_ple_p &p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    const uint W = p.H * p.hc; const uint t = p.ntok - min(p.ntok, p.hist) + gid / W; const uint c = gid % W;\n"
"    ring[((p.pos + t) % p.hist) * W + c] = normed[t * W + c];\n"
"}\n";

typedef struct { uint32_t n, groups, xs, ys, ws, mode; float eps; uint32_t per, rs; } q4_rms_p;
typedef struct { uint32_t S, nk, nv, d_conv; float eps, scale; uint32_t ntok, snap; } q4_dn_p;
typedef struct { uint32_t D, nq, nkv, n_rot, kvw, n_cells, max_cells, idx_heads, idx_dim, kpool, n_vis; float eps, scale, idx_scale; uint32_t pos0; } q4_at_p;
typedef struct { uint32_t H, hc, K, pos, dil, hist, ntok; float eps; } q4_ple_p;
typedef struct { uint32_t pos0, kpool, n_top, stride, max_cells; } q4_sel_p;

/* RL_QWEN4_PROFILE (decode steps only, report on close): 1 times the CPU side and sums the GPU time of the command
 * buffers; 2 also commits and waits at every stage boundary and around every matrix product (the method of
 * RL_ENGINE_PROFILE in redmetal_engine.m), so each stage's GPU time is its own but the step is slower; 3 and 4 are 1 and 2
 * on the prefill chunks instead of the decode steps (per chunk). */
enum { Q4P_PLE, Q4P_HC_READ, Q4P_DN, Q4P_IDX, Q4P_ATTN, Q4P_HC_WRITE, Q4P_FFN, Q4P_EXPERTS, Q4P_HEAD, Q4P_STAGES };
static const char *kQ4StageNames[Q4P_STAGES] = {"n-gram embedding", "hyper-connection reads", "Gated DeltaNet", "indexer",
                                                "attention", "hyper-connection writes", "router + shared expert", "routed experts", "output head"};
enum { Q4C_EMBED, Q4C_NGRAM, Q4C_ROUTER, Q4C_SELECT, Q4C_PREPARE, Q4C_ENC_EXPERTS, Q4C_RELEASE, Q4C_WAIT, Q4C_LOGITS, Q4C_N };
static const char *kQ4CpuNames[Q4C_N] = {"embedding row + rotation table", "n-gram table rows", "router softmax + top-k",
                                         "block choice", "expert cache prepare", "expert encode", "expert cache release",
                                         "waiting for the GPU", "logits copy"};
typedef struct {
    uint64_t steps, cbs, waits;
    double wall_ms, gpu_ms, gpu_span_ms, cpu_ms[Q4C_N];
    double stage_ms[Q4P_STAGES][2]; uint64_t stage_n[Q4P_STAGES][2];   /* [0] other kernels, [1] matrix products */
    double type_ms[32], type_bytes[32]; uint64_t type_n[32];
    double floor_ms;   /* GPU time of an empty command buffer (profile 2) */
} q4m_prof;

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
    __unsafe_unretained id<MTLBuffer> conv_snap, rec_snap;   /* the MTP verify: DeltaNet state after its first token */
    __unsafe_unretained id<MTLBuffer> conv_snap2, rec_snap2; /* depth 2: after its second token */
    uint32_t ex_word;                   /* routed experts: type word and bytes of gate / up (GPU-routed decode) */
    uint64_t ex_gate, ex_up;
} q4m_layer;

@interface Q4Metal : NSObject {
@public
    rl_metal_engine *eng;   /* the engine's device, queue and row kernels (only those fields are set) */
    id<MTLComputePipelineState> p_rms, p_hc_lo, p_hc_mix, p_hc_write, p_dn_conv, p_dn_state, p_dn_tail, p_idx_pool, p_idx_qprep,
        p_idx_score, p_attn_prep, p_attn_score, p_attn_soft, p_attn_out, p_sh_act, p_ple_gate, p_ple_conv, p_ple_ring;
    id<MTLComputePipelineState> p_rowsb[7];   /* stage 4: the prefill's batched row kernels, in the order q4m_mm picks them */
    id<MTLComputePipelineState> p_dq[7];      /* the prefill's whole-matrix dequantizers rl_dq_*, same order (none for F32) */
    int par_router;                           /* prefill: the CPU router of a chunk's tokens on GCD threads (RL_QWEN4_PAR_ROUTER=0: one thread) */
    int gemm;                                 /* prefill chunks of gemm_min tokens or more: dequantize + MPS GEMM (RL_QWEN4_GEMM=0: rl_rowsb_*) */
    uint32_t gemm_min;                        /* RL_QWEN4_GEMM_MIN, default 20 (32 until dev87; verify rows never take this path) */
    id<MTLBuffer> wdq;                        /* the float32 matrix of the GEMM (grown to the largest one) */
    NSMutableDictionary *mps_gemm;
    id<MTLComputePipelineState> p_attn_gqa, p_attn_split, p_attn_split_g, p_attn_merge;   /* the engine's decode attention (dev18, dev26, dev35) */
    id<MTLComputePipelineState> p_attn_gsplit, p_attn_gsplit_g, p_attn_gsplit_gb, p_attn_gmerge;
    int prefill_gather;                       /* stage 6: a prefill chunk past the top-k on q4_attn_gsplit_gb over its cell rows
                                               * (RL_QWEN4_PREFILL_GATHER=0: the naive kernels) */
    int attn_gather;                          /* stage 6: a decode step past the top-k on the split-K kernels over its cells
                                               * (RL_QWEN4_ATTN_GATHER=0: the naive kernels) */
    int attn_engine;                          /* decode over every position: the engine's kernels (RL_QWEN4_ATTN=0: the naive ones) */
    id<MTLComputePipelineState> p_attn_fa2;
    int attn_fa;                              /* prefill chunks over every position: the engine's tiled attn_fa_b2 (RL_QWEN4_ATTN_FA=0: the naive kernels) */
    id<MTLComputePipelineState> p_idx_score_mm, p_idx_score_m1;
    int idx_mm;                               /* dev87: a prefill chunk's block scores on q4_idx_score_mm (RL_QWEN4_IDX_MM=0: q4_idx_score) */
    int idx_m1;                               /* dev87: a step's, a one-token chunk's and the MTP verify rows' block scores on q4_idx_score_m1
                                               * (RL_QWEN4_IDX_M1=0: q4_idx_score) */
    int attn_split;                           /* dev87: a chunk that crosses the indexer's top-k: its first tokens on attn_fa_b2, the rest over their
                                               * cell rows (RL_QWEN4_ATTN_SPLIT=0: the whole chunk over cell rows) */
    id<MTLComputePipelineState> p_dn_state_sg, p_dn_state_r4;
    int state_sg;                             /* DeltaNet recurrence (RL_QWEN4_STATE_SG): 0 a thread per state row, 1 a SIMD group per row, 2 per 4 rows (default) */
    id<MTLComputePipelineState> p_rows_wide, p_sh_gu;
    int ffn_fuse;                             /* decode FFN in fewer dispatches: router + scalar gate, shared gate + up + SiLU,
                                               * expert down + sum + residual write (RL_QWEN4_FFN_FUSE=0: one per product) */
    int rows_wide;                            /* decode Q8_0 / F32 products: q4_rows_wide (RL_QWEN4_ROWS_WIDE=0: the engine's row kernels) */
    id<MTLBuffer> agate, attn_ml, attn_acc;
    uint32_t attn_blocks;                     /* dev88: K/V blocks attn_ml / attn_acc have room for, per query head */
    id<MTLComputePipelineState> p_route;      /* the engine's rl_route (dev21): router top-k on the GPU from the residency table */
    id<MTLComputePipelineState> p_blk_select, p_kv_store;
    size_t kv_elem;                           /* bytes per K/V element: 4, or 2 with RL_QWEN4_KV_F16 */
    id<MTLBuffer> kv_k, kv_v;                 /* scratch: a chunk's float32 K and V before q4_kv_store (half only) */
    int gpu_select;                           /* stage 6: the kept blocks past the indexer's top-k chosen on the GPU, no sync
                                               * (RL_QWEN4_GPU_SELECT=0: the scores read back and sorted on the CPU) */
    id<MTLBuffer> sel_dev;                    /* the GPU choice's kept blocks, [attention layer][token][n_top] (for traces) */
    NSMutableArray *keep;
    q4m_layer *layers;                  /* the trunk's, then the MTP block's when the file has one */
    mweight output, out_hc_di, out_hc_up;
    uint32_t draft_rows;   /* dev87: head rows of the next rl_qwen4_metal_mtp_step (0 = all), one-shot */
    id<MTLBuffer> out_hc_norm;
    /* the MTP block (dev86): layers[n_layer], eh_proj and the head mixer; mtp: rl_qwen4_metal_mtp_step runs */
    int mtp;
    mweight mtp_eh, mtp_head_di, mtp_head_up;
    id<MTLBuffer> mtp_head_norm, mtp_in;   /* mtp_in: [hc][e ; hn_s], eh_proj's input (written by the CPU) */
    /* dev87: a block step without logits or residual only writes its K/V and indexer key, and is not waited for
     * (RL_QWEN4_MTP_KV=0: the whole block, waited for). kv_n of them in flight (kv_cb), each on host inputs of
     * its own (eh_proj's input, the position's rotation, the finished block's) */
    int mtp_kv;
    uint32_t kv_n;
    id<MTLCommandBuffer> kv_cb[2];
    id<MTLBuffer> kv_in[2], kv_rope[2], kv_pool_rope[2];
    /* scratch of up to scratch_tokens tokens (q4m_scratch; one token for decode, a chunk for prefill) */
    id<MTLBuffer> res, xn, lo, act, inject, gate, mixed, branch, final, logits;
    id<MTLBuffer> qkvz, ba, cs, core;
    id<MTLBuffer> qfull, kraw, query, gated, qi, idx_mean, blk_score, cells, ncells, att_sc, rope, pool_rope;
    id<MTLBuffer> router_logits, shg, shu, shact, sh_out, scalar, routed;
    id<MTLBuffer> emb, ple_keyb, ple_valueb, ple_gated, ple_normed, ple_ring;
    rl_expert_map map;
    int have_map;
    rl_native_metal_runtime *experts;
    uint32_t max_cells, ple_hist, ple_pos, position, scratch_tokens;
    uint32_t state_cap, grow_step;            /* dev88: positions the attention state has room for; the step it grows by (0: the whole context at open) */
    int mtp_used;                             /* dev88: the MTP block's rows were written (a pass of it, or a loaded state): a grow must keep them */
    int32_t prev[RL_QWEN4_MAX_NGRAM];
    rl_qwen4_metal_stats stats;
    id<MTLCommandBuffer> cb;            /* the open command buffer and encoder of a forward pass */
    id<MTLComputeCommandEncoder> enc;
    int profile, prof_on, split, stage, gemv_type;
    uint64_t n_disp;                    /* dispatches in the open encoder (profile 2 skips empty splits) */
    q4m_prof prof;
    NSMutableArray *step_cbs;           /* profile 1: the command buffers of the current decode step */
    /* GPU-routed decode (dev21's design): every routed expert preloaded, the whole token in one command buffer */
    int gpu_route;
    id<MTLBuffer> flag;                 /* early-out flag at buffer index 30; rl_route sets it on a miss */
    id<MTLBuffer> plan_slots, plan_weights, plan_ids, plan_miss;
    /* the MTP verify (dev86): two tokens in one pass (three at depth 2), each row in the 1-token decode's order
     * (multi-vector products, each later token's experts, attention and plan after the one before); verify / verify3:
     * the two- / three-row pass runs; vrows: the rows of the pass being encoded (0 outside one). The pipelines' [k]
     * take k + 2 vectors. */
    int verify, verify3;
    uint32_t vrows;
    id<MTLComputePipelineState> p_rows_wide2[2], p_sh_gu2[2], p_v_q4k[2], p_v_q5k[2], p_v_q6k[2], p_v_iq2xxs[2], p_v_iq3[2], p_v_q8[2];
    id<MTLBuffer> vplan_slots[2], vplan_weights[2], vplan_ids[2], vplan_miss[2];   /* the plans of rows 1 and 2 */
    /* rl_qwen4_metal_take_back: the n-gram history after rows 0 and 1, the ring position before the pass, the ring slots
     * rows 1 and 2 overwrote ([2][hc * hidden]); reject_ok: rows that can still be taken back */
    int32_t prev_v[2][RL_QWEN4_MAX_NGRAM];
    uint32_t ple_pos_v;
    float *ring_v;
    uint32_t reject_ok;
    /* dev86 (native server): rl_qwen4_metal_mark's copy of the trunk state (DeltaNet states and the PLE ring, in layer
     * order, in one host block), the n-gram history and the positions */
    uint8_t *mark;
    size_t mark_bytes;
    int32_t mark_prev[RL_QWEN4_MAX_NGRAM];
    uint32_t mark_position, mark_ple_pos;
    int mark_ok;
}
@end
@implementation Q4Metal
@end

/* ---- setup ---- */

/* the backend's own kernels, with the K/V element type of the engine's libraries */
static id<MTLLibrary> q4m_library(id<MTLDevice> dev, NSError **err) {
    return [dev newLibraryWithSource:[NSString stringWithFormat:@"%s%@", rl_kv_defines(), kQwen4Source] options:nil error:err];
}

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

#define Q4M_COPY_LIMIT ((uint64_t)4u << 30)   /* float32 copies of the dense matrices without a row kernel */

/* A dense matrix's float32 copy, counted against the limit (0: it passes the limit; error names the tensor). */
static int q4m_count_copy(const q4_mat *w, int layer, const char *name, uint64_t *copy, char *error, size_t cap) {
    if (!w->data) return 1;
    char full[96];
    if (layer < 0) snprintf(full, sizeof(full), "%s.weight", name); else snprintf(full, sizeof(full), "blk.%d.%s.weight", layer, name);
    if (w->rows > 0x7fffffffu) { snprintf(error, cap, "%s has too many rows for the Metal row kernels", full); return 0; }
    if (q4_metal_row_type(w->type)) return 1;
    *copy += w->rows * w->ncols * sizeof(float);
    if (*copy > Q4M_COPY_LIMIT) {
        snprintf(error, cap, "%s: type %s has no Metal row kernel and the float32 copies would pass 4 GiB", full, rl_gguf_type_name(w->type));
        return 0;
    }
    return 1;
}

int rl_qwen4_metal_check(const rl_qwen4 *m, uint64_t *copy_bytes, char *error, size_t cap) {
    const rl_qwen4_info *in = &m->info;
    uint64_t copy = 0;
    if (in->ple_conv_kernel > 9u || in->top_k > 16u) { snprintf(error, cap, "unsupported Qwen4 shape for the Metal backend"); return 0; }
    if (!q4m_count_copy(&m->output, -1, "output", &copy, error, cap) || !q4m_count_copy(&m->out_hc_di, -1, "output_hc_down", &copy, error, cap) ||
        !q4m_count_copy(&m->out_hc_up, -1, "output_hc_up", &copy, error, cap)) return 0;
    for (uint32_t l = 0; l < in->n_layer + (in->has_mtp ? 1u : 0u); ++l)
        for (uint32_t r = 0; r < q4_n_roles; ++r)
            if (!q4m_count_copy(q4_role_mat(&m->layers[l], r), (int)l, q4_roles[r].name, &copy, error, cap)) return 0;
    /* routed experts: sliced per expert by the expert cache's map of this file, a decoder for each layer's types */
    rl_expert_map map;
    if (!rl_native_build_expert_map(m->gguf.path, in->n_expert, &map, error, cap)) return 0;
    int ok = 1;
    if (!map.all_slice_safe || map.layer_count < in->n_layer) { snprintf(error, cap, "the routed expert tensors cannot be sliced per expert"); ok = 0; }
    for (uint32_t l = 0; ok && l < in->n_layer; ++l) {
        rl_native_layer_info li;
        if (!rl_native_get_layer_info(&map, l, &li, error, cap)) { ok = 0; break; }
        if (li.hidden_size != in->hidden || li.ffn_size != in->ffn_exp || li.expert_count != in->n_expert) { snprintf(error, cap, "layer %u: unexpected routed expert shape", l); ok = 0; }
        else if (!q4_metal_expert_types(li.ggml_type, li.down_type)) {
            snprintf(error, cap, "layer %u: routed experts gate/up %s, down %s have no Metal decoder", l, rl_gguf_type_name(li.ggml_type), rl_gguf_type_name(li.down_type));
            ok = 0;
        }
    }
    rl_native_free_expert_map(&map);
    if (ok && copy_bytes) *copy_bytes = copy;
    return ok;
}

/* A dense matrix for the row kernels: wrapped in place from the mapped file when its type has a kernel, else a
 * float32 copy (counted in the stats). */
static int q4m_wrap(Q4Metal *g, const rl_gguf_model *gm, const q4_mat *w, mweight *out, const char *what, char *error, size_t cap) {
    out->buf = nil; out->off = 0; out->type = 0; out->rows = 0; out->cols = 0;
    if (!w->data) return 1;   /* row count and copy budget: rl_qwen4_metal_check */
    id<MTLBuffer> b = nil;
    if (q4_metal_row_type(w->type)) {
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

/* The per-token scratch for a chunk of `tokens` (grown, never shrunk; none of it carries state from one call to the next).
 * The sizes come from the file: B is a size_t so that every product below is 64-bit. The open allocates it for one token
 * first, so a file whose sizes are absurd is refused there. */
static int q4m_scratch(Q4Metal *g, const rl_qwen4_info *in, uint32_t tokens, char *error, size_t cap) {
    if (tokens <= g->scratch_tokens) return 1;
    const size_t B = tokens;
    const size_t H = in->hidden, W = (size_t)in->hc * H, S = in->d_state, D = in->head_dim, kvw = (size_t)in->n_head_kv * D;
    const size_t value_dim = S * in->n_v_heads, channels = 2u * S * in->n_k_heads + value_dim, FM = in->ffn_shexp;
    const size_t nb = B / in->kpool + 1u;   /* blocks a chunk of B tokens can finish */
    struct { __strong id<MTLBuffer> *slot; size_t floats; } bufs[] = {
        {&g->res, B * W}, {&g->xn, B * W}, {&g->lo, B * ((size_t)in->hc_rank + in->hc)}, {&g->act, B * (size_t)in->hc_rank}, {&g->inject, B * (size_t)in->hc},
        {&g->gate, B * W}, {&g->mixed, B * H}, {&g->branch, B * H}, {&g->final, (B < 3u ? B : 3u) * H}, {&g->logits, (B < 3u ? B : 3u) * (size_t)in->vocab},
        {&g->qkvz, B * (channels + value_dim)}, {&g->ba, B * 2u * in->n_v_heads}, {&g->cs, B * channels}, {&g->core, B * value_dim},
        {&g->qfull, B * in->n_head * 2u * D}, {&g->kraw, B * kvw}, {&g->query, B * in->n_head * D}, {&g->gated, B * in->n_head * D}, {&g->agate, B * in->n_head * D},
        {&g->qi, (B * in->idx_heads + 32u) * in->idx_dim}, {&g->idx_mean, nb * in->idx_dim},
        {&g->cells, B * g->max_cells}, {&g->ncells, B}, {&g->att_sc, B * in->n_head * g->max_cells}, {&g->rope, B * in->rope_dims},
        {&g->pool_rope, nb * in->rope_dims}, {&g->router_logits, B * in->n_expert}, {&g->shg, B * FM}, {&g->shu, B * FM}, {&g->shact, B * FM},
        {&g->sh_out, B * H}, {&g->scalar, B}, {&g->routed, B * H},
        {&g->emb, B * H}, {&g->ple_keyb, B * W}, {&g->ple_valueb, B * H}, {&g->ple_gated, B * W}, {&g->ple_normed, B * W},
        {&g->sel_dev, B * ((size_t)in->n_attention + 1u) * (in->idx_top_k / in->kpool)},
        {&g->kv_k, g->kv_elem == 2u ? B * kvw : 0u}, {&g->kv_v, g->kv_elem == 2u ? B * kvw : 0u},
    };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); ++i) {
        *bufs[i].slot = [g->eng->dev newBufferWithLength:(bufs[i].floats ? bufs[i].floats : 4u) * sizeof(float) options:MTLResourceStorageModeShared];
        if (!*bufs[i].slot) { g->scratch_tokens = 0; snprintf(error, cap, "Qwen4 Metal scratch allocation failed (%u tokens)", tokens); return 0; }
    }
    g->scratch_tokens = tokens;
    return 1;
}

/* dev88: the indexer's block scores of a pass of n tokens that ends at position `end`, a row of end / kpool blocks per
 * token: sized from the positions in use in steps of 16384, not from the context. Called only for passes past the
 * indexer's top-k, the only ones that read it. It carries nothing between passes, so the old one goes first, no copy. */
static int q4m_blk_score(Q4Metal *g, const rl_qwen4_info *in, uint32_t n, uint32_t end, char *error, size_t cap) {
    const uint64_t up = ((uint64_t)end + 16383u) / 16384u * 16384u;
    const uint64_t bytes = (uint64_t)n * (MIN((uint64_t)in->context, up) / in->kpool + 1u) * sizeof(float);
    if (g->blk_score.length >= bytes) return 1;
    g->blk_score = nil;
    g->blk_score = [g->eng->dev newBufferWithLength:(NSUInteger)bytes options:MTLResourceStorageModeShared];
    if (!g->blk_score) { snprintf(error, cap, "Qwen4 Metal scratch allocation failed (%u tokens)", n); return 0; }
    return 1;
}

/* dev88: a buffer's host pointer, for code outside every autorelease pool. ARC retains and autoreleases the object a method
 * that returns an inner pointer is sent to; the server's worker thread has no pool, so there `b.contents` kept each buffer
 * until the thread ended (a saved state: the K/V, 6.4 GiB at 131072 positions after each unload). */
static void *q4m_host(id<MTLBuffer> b) {
    @autoreleasepool { return b.contents; }
}

static void q4m_free_engine(rl_metal_engine *e) {
    if (!e) return;
    e->p_rows_f32 = e->p_rows_q8 = e->p_rows_q4k = e->p_rows_q5k = e->p_rows_q6k = e->p_rows_iq2xxs = e->p_rows_iq3 = nil;
    e->p_rows2_f32 = e->p_rows2_q4k = e->p_rows2_q5k = e->p_rows2_q6k = e->p_rows2_iq2xxs = nil;
    e->grid = e->abort_zero = nil; e->lib = nil; e->queue = nil; e->dev = nil; e->keep = nil;
    free(e);
}

static double q4m_ms(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom / 1e6;
}

static void q4m_profile_report(Q4Metal *g) {
    const q4m_prof *p = &g->prof;
    if (!g->profile || !p->steps) return;
    const double n = (double)p->steps;
    const int pre = g->profile >= 3, lvl = pre ? g->profile - 2 : g->profile;
    double cpu = 0.0;
    fprintf(stderr, "--- Qwen4 Metal %s profile (RL_QWEN4_PROFILE=%d), %llu %s, per %s ---\n", pre ? "prefill" : "decode", g->profile,
            (unsigned long long)p->steps, pre ? "chunks" : "steps", pre ? "chunk" : "token");
    fprintf(stderr, "  wall %.3f ms; %.1f command buffers, %.1f waits\n", p->wall_ms / n, p->cbs / n, p->waits / n);
    if (lvl == 1) fprintf(stderr, "  GPU busy %.3f ms (sum of the command buffers' GPU times), first start to last end %.3f ms\n", p->gpu_ms / n, p->gpu_span_ms / n);
    fprintf(stderr, "  CPU side:\n");
    for (int c = 0; c < Q4C_N; ++c) { fprintf(stderr, "    %-32s %.3f ms\n", kQ4CpuNames[c], p->cpu_ms[c] / n); cpu += p->cpu_ms[c]; }
    fprintf(stderr, "    %-32s %.3f ms\n", "the rest (encoding, bookkeeping)", (p->wall_ms - cpu) / n);
    if (lvl < 2) return;
    double total = 0.0;
    fprintf(stderr, "  GPU per stage (own command buffers; one with a 1-thread dispatch takes %.4f ms):\n    %-26s %10s %8s %10s %8s\n", p->floor_ms, "stage", "products", "buffers", "kernels", "buffers");
    for (int s = 0; s < Q4P_STAGES; ++s) {
        fprintf(stderr, "    %-26s %10.3f %8.1f %10.3f %8.1f\n", kQ4StageNames[s], p->stage_ms[s][1] / n, p->stage_n[s][1] / n, p->stage_ms[s][0] / n, p->stage_n[s][0] / n);
        total += p->stage_ms[s][0] + p->stage_ms[s][1];
    }
    fprintf(stderr, "    %-26s %10.3f\n  matrix products per weight type:\n", "sum", total / n);
    for (int t = 0; t < 32; ++t)
        if (p->type_n[t]) fprintf(stderr, "    %-8s %8.3f ms %7.1f calls %8.2f MiB %7.1f GB/s\n", rl_gguf_type_name((uint32_t)t), p->type_ms[t] / n, p->type_n[t] / n,
                                  p->type_bytes[t] / n / 1048576.0, p->type_ms[t] > 0.0 ? p->type_bytes[t] / (p->type_ms[t] * 1e6) : 0.0);
}

void rl_qwen4_metal_close(rl_qwen4 *m) {
    if (!m || !m->metal) return;
    @autoreleasepool {
        Q4Metal *g = (__bridge_transfer Q4Metal *)m->metal;
        m->metal = NULL;
        q4m_profile_report(g);
        g->enc = nil; g->cb = nil;
        if (g->eng && g->eng->queue) {   /* nothing may still be in flight when the expert cache goes */
            id<MTLCommandBuffer> drain = [g->eng->queue commandBuffer];
            [drain commit];
            [drain waitUntilCompleted];
        }
        if (g->experts) rl_native_metal_destroy(g->experts);
        if (g->have_map) rl_native_free_expert_map(&g->map);
        free(g->layers);
        free(g->ring_v);
        free(g->mark);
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
        if (t->conv_state) memset(q4m_host(t->conv_state), 0, t->conv_state.length);
        if (t->rec_state) memset(q4m_host(t->rec_state), 0, t->rec_state.length);
    }
    memset(q4m_host(g->ple_ring), 0, g->ple_ring.length);
    for (uint32_t i = 0; i < RL_QWEN4_MAX_NGRAM; ++i) g->prev[i] = -1;
    g->position = 0; g->ple_pos = 0; g->reject_ok = 0; g->mark_ok = 0;
}

/* dev86: the state buffers mark and rewind copy (every one is read and written only by forward passes, which have all
 * completed when a call returns) */
static size_t q4m_mark_walk(rl_qwen4 *m, uint8_t *blob, int restore) {
    Q4Metal *g = (__bridge Q4Metal *)m->metal;
    size_t at = 0;
    for (uint32_t l = 0; l <= m->info.n_layer; ++l) {
        id<MTLBuffer> bufs[2] = {nil, nil};
        if (l == m->info.n_layer) bufs[0] = g->ple_ring;
        else if (m->layers[l].recurrent) { bufs[0] = g->layers[l].conv_state; bufs[1] = g->layers[l].rec_state; }
        for (int k = 0; k < 2; ++k) {
            if (!bufs[k]) continue;
            if (blob) { if (restore) memcpy(q4m_host(bufs[k]), blob + at, bufs[k].length); else memcpy(blob + at, q4m_host(bufs[k]), bufs[k].length); }
            at += bufs[k].length;
        }
    }
    return at;
}

int rl_qwen4_metal_mark(rl_qwen4 *m, char *error, size_t cap) {
    Q4Metal *g = m && m->metal ? (__bridge Q4Metal *)m->metal : nil;
    if (!g) { snprintf(error, cap, "the Qwen4 Metal backend is not open"); return 0; }
    if (!g->mark) {
        g->mark_bytes = q4m_mark_walk(m, NULL, 0);
        g->mark = (uint8_t *)malloc(g->mark_bytes);
        if (!g->mark) { snprintf(error, cap, "out of memory for the state mark (%zu bytes)", g->mark_bytes); return 0; }
    }
    q4m_mark_walk(m, g->mark, 0);
    memcpy(g->mark_prev, g->prev, sizeof(g->prev));
    g->mark_position = g->position; g->mark_ple_pos = g->ple_pos;
    g->mark_ok = 1;
    return 1;
}

int rl_qwen4_metal_rewind(rl_qwen4 *m, char *error, size_t cap) {
    Q4Metal *g = m && m->metal ? (__bridge Q4Metal *)m->metal : nil;
    if (!g || !g->mark_ok) { snprintf(error, cap, "no state mark to return to"); return 0; }
    if (g->position < g->mark_position) { snprintf(error, cap, "the state is behind its mark (a reset since)"); return 0; }
    q4m_mark_walk(m, g->mark, 1);
    memcpy(g->prev, g->mark_prev, sizeof(g->prev));
    g->position = g->mark_position; g->ple_pos = g->mark_ple_pos;   /* K/V and indexer keys past it are overwritten */
    g->reject_ok = 0;
    return 1;
}

static uint64_t q4m_hash(uint64_t h, const void *p, size_t bytes);

/* dev87: the whole decode state at the current position as a stream (docs/REDLITE_DEV87_STATE.md). Header, payload,
 * FNV hash of the payload. Payload, in this order: per DeltaNet layer its conv and recurrent state (whole buffers), the PLE
 * ring (whole), then per attention layer (the trunk's, then the MTP block's with with_mtp) the K and V rows, the indexer's
 * raw keys and its finished pooled blocks, positions [0, position) only. Everything else (hyper-connection streams, scratch,
 * the verify snapshots) is rewritten by a pass before it is read; the n-gram history and the positions are in the header. */
typedef struct {
    char magic[8];
    uint32_t version, n_layer, hidden, hc, vocab, n_head_kv, head_dim, idx_dim, kpool, n_attention, d_conv, n_v_heads, d_state;
    uint32_t ple_hist, with_mtp, position, ple_pos;
    int32_t prev[RL_QWEN4_MAX_NGRAM];
    uint64_t payload;
} q4m_state_head;

/* one run of bytes: size it (f NULL), write it or read it; the hash covers every payload byte in order */
static int q4m_seg(FILE *f, int load, uint64_t *hash, uint64_t *total, void *p, size_t bytes) {
    *total += bytes;
    if (!f || !bytes) return 1;
    if (load) { if (fread(p, 1, bytes, f) != bytes) return 0; }
    else if (fwrite(p, 1, bytes, f) != bytes) return 0;
    *hash = q4m_hash(*hash, p, bytes);
    return 1;
}

/* waits for the MTP K/V steps still in flight, before the CPU touches what they read or write */
static int q4m_kv_drain(Q4Metal *g, char *error, size_t cap) {
    int ok = 1;
    for (uint32_t k = 0; k < g->kv_n; ++k) {
        id<MTLCommandBuffer> cb = g->kv_cb[k];
        g->kv_cb[k] = nil;
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            snprintf(error, cap, "MTP K/V command buffer failed: %s", cb.error.localizedDescription.UTF8String ?: "unknown");
            ok = 0;
        }
    }
    g->kv_n = 0;
    return ok;
}

/* dev88: room for `need` positions in the K/V rows and indexer keys of every attention layer and of the MTP block. The
 * capacity is `need` rounded up to a multiple of the step, at most the context. One buffer at a time is replaced by a longer
 * one with the same bytes; a failure leaves the session valid at its old capacity (the buffers already replaced stay longer). */
static int q4m_grow(rl_qwen4 *m, uint32_t need, char *error, size_t cap) {
    Q4Metal *g = (__bridge Q4Metal *)m->metal;
    const rl_qwen4_info *in = &m->info;
    if (need <= g->state_cap) return 1;
    const uint64_t step = g->grow_step ? g->grow_step : in->context, up = ((uint64_t)need + step - 1u) / step * step;
    const uint32_t want = up < in->context ? (uint32_t)up : in->context;
    /* test hooks: a grow past N positions fails; the K-th buffer a grow allocates (from 1) comes back nil */
    const char *mx = getenv("RL_QWEN4_GROW_MAX"), *fl = getenv("RL_QWEN4_GROW_FAIL");
    const unsigned long lim = mx ? strtoul(mx, NULL, 10) : 0ul, fail_at = fl ? strtoul(fl, NULL, 10) : 0ul;
    unsigned long nth = 0;
    if (lim && want > lim) { snprintf(error, cap, "attention cache allocation failed (%u positions)", want); return 0; }
    if (!q4m_kv_drain(g, error, cap)) return 0;   /* they write these buffers; every other pass has been waited for */
    const size_t kvw = (size_t)in->n_head_kv * in->head_dim * g->kv_elem, ix = (size_t)in->idx_dim * sizeof(float);
    /* 32 positions more: attn_fa_b2 reads whole key blocks of 32 (masked); 33 blocks more: q4_idx_score_mm reads whole tiles */
    const size_t bytes[4] = {((size_t)want + 32u) * kvw, ((size_t)want + 32u) * kvw, (size_t)want * ix, ((size_t)(want / in->kpool) + 33u) * ix};
    const double t0 = q4m_ms();
    uint64_t copied = 0;
    for (uint32_t l = 0; l < in->n_layer + (in->has_mtp ? 1u : 0u); ++l) {
        if (m->layers[l].recurrent) continue;
        q4m_layer *t = &g->layers[l];
        __unsafe_unretained id<MTLBuffer> *slot[4] = {&t->kcache, &t->vcache, &t->idx_raw, &t->idx_pool};
        const int live = l < in->n_layer || g->mtp_used;   /* a block that never ran has nothing to keep and is not resident */
        for (int k = 0; k < 4; ++k) {
            @autoreleasepool {
                id<MTLBuffer> old = *slot[k];   /* strong: alive to the end of this block */
                if (old && old.length >= bytes[k]) continue;   /* a grow that failed half-way got this far */
                id<MTLBuffer> b = ++nth == fail_at ? nil : q4m_buf(g, bytes[k]);
                if (!b) { snprintf(error, cap, "attention cache allocation failed (%u positions)", want); return 0; }
                /* the whole buffer, not the rows below the position: the MTP block writes ahead of the trunk. On the GPU: a
                 * CPU copy into fresh pages takes four times as long (docs/REDLITE_DEV88_MEMORY.md) */
                if (old && live) {
                    id<MTLCommandBuffer> cb = [g->eng->queue commandBuffer];
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    [blit copyFromBuffer:old sourceOffset:0 toBuffer:b destinationOffset:0 size:old.length];
                    [blit endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        snprintf(error, cap, "attention cache allocation failed (%u positions): copy: %s", want, cb.error.localizedDescription.UTF8String ?: "unknown");
                        [g->keep removeObjectIdenticalTo:b];
                        return 0;
                    }
                    copied += old.length;
                }
                *slot[k] = b;
                if (old) [g->keep removeObjectIdenticalTo:old];
            }
        }
    }
    const uint32_t from = g->state_cap;
    g->state_cap = want;
    if (!from) return 1;
    g->stats.state_grows++;
    g->stats.state_copied += copied;
    if (getenv("RL_QWEN4_GROW_LOG"))
        fprintf(stderr, "[redlite-qwen4] state grown from %u to %u positions: %.0f MiB copied in %.1f ms, %.1f of %.1f GiB of GPU memory allocated\n",
                from, want, (double)copied / 1048576.0, q4m_ms() - t0, (double)g->eng->dev.currentAllocatedSize / 1073741824.0,
                (double)g->eng->dev.recommendedMaxWorkingSetSize / 1073741824.0);
    return 1;
}

static int q4m_state_walk(rl_qwen4 *m, uint32_t pos, int with_mtp, FILE *f, int load, uint64_t *hash, uint64_t *total) {
    Q4Metal *g = (__bridge Q4Metal *)m->metal;
    char err[256];
    if (f && !q4m_kv_drain(g, err, sizeof(err))) return 0;
    const rl_qwen4_info *in = &m->info;
    *total = 0;
    const size_t kvw = (size_t)in->n_head_kv * in->head_dim * g->kv_elem, ix = (size_t)in->idx_dim * 4u;
    for (uint32_t l = 0; l < in->n_layer + (with_mtp ? 1u : 0u); ++l) {
        const q4m_layer *t = &g->layers[l];
        if (t->conv_state && !(q4m_seg(f, load, hash, total, q4m_host(t->conv_state), t->conv_state.length) &&
                               q4m_seg(f, load, hash, total, q4m_host(t->rec_state), t->rec_state.length))) return 0;
        if (t->kcache && !(q4m_seg(f, load, hash, total, q4m_host(t->kcache), (size_t)pos * kvw) &&
                           q4m_seg(f, load, hash, total, q4m_host(t->vcache), (size_t)pos * kvw) &&
                           q4m_seg(f, load, hash, total, q4m_host(t->idx_raw), (size_t)pos * ix) &&
                           q4m_seg(f, load, hash, total, q4m_host(t->idx_pool), (size_t)(pos / in->kpool) * ix))) return 0;
    }
    return q4m_seg(f, load, hash, total, q4m_host(g->ple_ring), g->ple_ring.length);
}

uint64_t rl_qwen4_metal_state_size(rl_qwen4 *m, uint32_t position, int with_mtp) {
    Q4Metal *g = m && m->metal ? (__bridge Q4Metal *)m->metal : nil;
    if (!g || (with_mtp && !g->stats.mtp)) return 0u;
    uint64_t h = 0, total = 0;
    q4m_state_walk(m, position, with_mtp, NULL, 0, &h, &total);
    return sizeof(q4m_state_head) + total + sizeof(uint64_t);
}

int rl_qwen4_metal_state_save(rl_qwen4 *m, int with_mtp, FILE *f, char *error, size_t cap) {
    Q4Metal *g = m && m->metal ? (__bridge Q4Metal *)m->metal : nil;
    if (!g) { snprintf(error, cap, "the Qwen4 Metal backend is not open"); return 0; }
    if (with_mtp && !g->stats.mtp) { snprintf(error, cap, "no MTP block on this backend"); return 0; }
    const rl_qwen4_info *in = &m->info;
    q4m_state_head h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, "RLQ4ST01", 8);
    h.version = g->kv_elem == 2u ? 2u : 1u;   /* dev87: 2: K and V rows in half */
    h.n_layer = in->n_layer; h.hidden = in->hidden; h.hc = in->hc; h.vocab = in->vocab; h.n_head_kv = in->n_head_kv;
    h.head_dim = in->head_dim; h.idx_dim = in->idx_dim; h.kpool = in->kpool; h.n_attention = in->n_attention; h.d_conv = in->d_conv;
    h.n_v_heads = in->n_v_heads; h.d_state = in->d_state; h.ple_hist = g->ple_hist; h.with_mtp = with_mtp ? 1u : 0u;
    h.position = g->position; h.ple_pos = g->ple_pos;
    memcpy(h.prev, g->prev, sizeof(h.prev));
    uint64_t hash = 0xcbf29ce484222325ull, total = 0;
    q4m_state_walk(m, g->position, with_mtp, NULL, 0, &hash, &total);
    h.payload = total;
    if (fwrite(&h, sizeof(h), 1, f) != 1 || !q4m_state_walk(m, g->position, with_mtp, f, 0, &hash, &total) ||
        fwrite(&hash, sizeof(hash), 1, f) != 1) { snprintf(error, cap, "state write failed"); return 0; }
    return 1;
}

/* bytes: what the stream holds from its header on. A header that does not fit this model and this call is refused with the
 * state untouched; a payload that fails its hash (or ends early) leaves the session reset. */
int rl_qwen4_metal_state_load(rl_qwen4 *m, int with_mtp, FILE *f, uint64_t bytes, char *error, size_t cap) {
    Q4Metal *g = m && m->metal ? (__bridge Q4Metal *)m->metal : nil;
    if (!g) { snprintf(error, cap, "the Qwen4 Metal backend is not open"); return 0; }
    if (with_mtp && !g->stats.mtp) { snprintf(error, cap, "no MTP block on this backend"); return 0; }
    const rl_qwen4_info *in = &m->info;
    q4m_state_head h;
    if (bytes < sizeof(h) + sizeof(uint64_t) || fread(&h, sizeof(h), 1, f) != 1) { snprintf(error, cap, "state stream too short"); return 0; }
    if (memcmp(h.magic, "RLQ4ST01", 8) != 0 || (h.version != 1u && h.version != 2u)) { snprintf(error, cap, "not a Qwen4 state of this version"); return 0; }
    if (h.version != (g->kv_elem == 2u ? 2u : 1u)) { snprintf(error, cap, "state with K/V in %s", h.version == 2u ? "half" : "float32"); return 0; }
    if (h.n_layer != in->n_layer || h.hidden != in->hidden || h.hc != in->hc || h.vocab != in->vocab || h.n_head_kv != in->n_head_kv ||
        h.head_dim != in->head_dim || h.idx_dim != in->idx_dim || h.kpool != in->kpool || h.n_attention != in->n_attention ||
        h.d_conv != in->d_conv || h.n_v_heads != in->n_v_heads || h.d_state != in->d_state || h.ple_hist != g->ple_hist) {
        snprintf(error, cap, "state of another model"); return 0;
    }
    if (h.with_mtp != (with_mtp ? 1u : 0u)) { snprintf(error, cap, "state %s the MTP block's rows", h.with_mtp ? "holds" : "lacks"); return 0; }
    if (h.position >= in->context || h.ple_pos >= (g->ple_hist ? g->ple_hist : 1u)) { snprintf(error, cap, "state position %u does not fit the context %u", h.position, in->context); return 0; }
    for (uint32_t i = 0; i < RL_QWEN4_MAX_NGRAM; ++i) if (h.prev[i] < -1 || h.prev[i] >= (int32_t)in->vocab) { snprintf(error, cap, "state n-gram history out of range"); return 0; }
    uint64_t hash = 0xcbf29ce484222325ull, total = 0, want = 0;
    q4m_state_walk(m, h.position, with_mtp, NULL, 0, &want, &total);
    if (h.payload != total || bytes != sizeof(h) + total + sizeof(uint64_t)) { snprintf(error, cap, "state size does not match its header"); return 0; }
    if (!q4m_grow(m, h.position, error, cap)) return 0;
    if (with_mtp) g->mtp_used = 1;   /* the block's rows below: a grow before its first pass must keep them */
    uint64_t stored = 0;
    int ok = q4m_state_walk(m, h.position, with_mtp, f, 1, &hash, &total) && fread(&stored, sizeof(stored), 1, f) == 1 && stored == hash;
    if (!ok) { rl_qwen4_metal_reset(m); snprintf(error, cap, "state payload truncated or corrupt"); return 0; }
    memcpy(g->prev, h.prev, sizeof(g->prev));
    g->position = h.position; g->ple_pos = h.ple_pos; g->reject_ok = 0; g->mark_ok = 0;
    return 1;
}

int rl_qwen4_metal_to_cpu(rl_qwen4 *m, char *error, size_t cap) {
    Q4Metal *g = m && m->metal ? (__bridge Q4Metal *)m->metal : nil;
    if (!g) { snprintf(error, cap, "the Qwen4 Metal backend is not open"); return 0; }
    if (!q4m_kv_drain(g, error, cap)) return 0;   /* dev88: the MTP block's K/V steps in flight still write its rows */
    const rl_qwen4_info *in = &m->info;
    const size_t P = g->position, kvw = (size_t)in->n_head_kv * in->head_dim, D = in->idx_dim, W = (size_t)in->hc * in->hidden;
    for (uint32_t l = 0; l < in->n_layer + (in->has_mtp ? 1u : 0u); ++l) {
        const q4m_layer *t = &g->layers[l];
        const size_t i = m->layers[l].index;
        if (m->layers[l].recurrent) {
            const size_t c = t->conv_state.length / sizeof(float), r = t->rec_state.length / sizeof(float);
            memcpy(m->conv + i * c, q4m_host(t->conv_state), c * sizeof(float));
            memcpy(m->rec + i * r, q4m_host(t->rec_state), r * sizeof(float));
        } else {
            if (g->kv_elem == 2u) {
                const __fp16 *k = (const __fp16 *)q4m_host(t->kcache), *v = (const __fp16 *)q4m_host(t->vcache);
                for (size_t j = 0; j < P * kvw; ++j) { m->kcache[i * in->context * kvw + j] = k[j]; m->vcache[i * in->context * kvw + j] = v[j]; }
            } else {
                memcpy(m->kcache + i * in->context * kvw, q4m_host(t->kcache), P * kvw * sizeof(float));
                memcpy(m->vcache + i * in->context * kvw, q4m_host(t->vcache), P * kvw * sizeof(float));
            }
            memcpy(m->idx_raw + i * in->context * D, q4m_host(t->idx_raw), P * D * sizeof(float));
            memcpy(m->idx_pool + i * (in->context / in->kpool) * D, q4m_host(t->idx_pool), P / in->kpool * D * sizeof(float));
        }
    }
    for (uint32_t h = 0; h < g->ple_hist; ++h)   /* the ring's slot ple_pos is the oldest input; the reference keeps them oldest first */
        memcpy(m->ple_hist + h * W, (const float *)q4m_host(g->ple_ring) + (g->ple_pos + h) % g->ple_hist * W, W * sizeof(float));
    memcpy(m->prev, g->prev, sizeof(m->prev));
    m->position = g->position;
    return 1;
}

int rl_qwen4_metal_reserve(rl_qwen4 *m, uint32_t positions, char *error, size_t cap) {
    if (!m || !m->metal) { snprintf(error, cap, "the Qwen4 Metal backend is not open"); return 0; }
    return q4m_grow(m, positions < m->info.context ? positions : m->info.context, error, cap);
}

uint32_t rl_qwen4_metal_position(const rl_qwen4 *m) {
    return m && m->metal ? ((__bridge Q4Metal *)m->metal)->position : 0u;
}

size_t rl_qwen4_metal_mark_bytes(rl_qwen4 *m) {
    return m && m->metal ? q4m_mark_walk(m, NULL, 0) : 0u;
}

void rl_qwen4_metal_get_stats(const rl_qwen4 *m, rl_qwen4_metal_stats *out) {
    memset(out, 0, sizeof(*out));
    if (!m || !m->metal) return;
    const Q4Metal *g = (__bridge Q4Metal *)m->metal;
    *out = g->stats;
    out->kept_buffers = (uint32_t)g->keep.count;
    out->mtp_kv_inflight = g->kv_n;
    out->blk_score_bytes = g->blk_score.length;
    out->attn_blocks = g->attn_blocks;
    out->state_positions = g->state_cap;
    for (uint32_t l = 0; g->layers && l < m->info.n_layer + (m->info.has_mtp ? 1u : 0u); ++l) {
        const q4m_layer *t = &g->layers[l];
        out->state_bytes += t->kcache.length + t->vcache.length + t->idx_raw.length + t->idx_pool.length;
    }
}

/* dev87: with every expert resident, read the n-gram table once in the background so its pages sit in the page cache
 * (RL_QWEN4_PLE_WARM=0: not read). A row is one random page of an 11 GB file per head; cold, the rows of new text cost
 * 0.9 to 1.3 ms per token in decode and a fifth of a prompt's time. The block owns its descriptor and buffer and reads
 * nothing of the model, so closing the model or leaving the process while it runs is safe; the pages stay evictable. */
static void q4m_table_warm(const rl_qwen4 *m) {
    const char *e = getenv("RL_QWEN4_PLE_WARM");
    const rl_gguf_model *pg = m->ple_separate ? &m->ple_gguf : &m->gguf;
    if ((e && atoi(e) == 0) || !m->info.ple_heads || !m->ple_table.data || !pg->path || !pg->map) return;
    char *path = strdup(pg->path);
    const off_t off = (off_t)(m->ple_table.data - pg->map);
    const uint64_t len = m->ple_table.rows * (uint64_t)m->ple_table.row_bytes;
    if (!path) return;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        const size_t chunk = (size_t)8u << 20;
        char *buf = (char *)malloc(chunk);
        const int fd = open(path, O_RDONLY);
        if (buf && fd >= 0)
            for (uint64_t done = 0; done < len;) {
                const ssize_t r = pread(fd, buf, (size_t)MIN(len - done, (uint64_t)chunk), off + (off_t)done);
                if (r <= 0) break;
                done += (uint64_t)r;
            }
        if (fd >= 0) close(fd);
        free(buf); free(path);
    });
}

int rl_qwen4_metal_open(rl_qwen4 *m, uint32_t cache_mib, char *error, size_t cap) {
    if (!m || m->metal) { snprintf(error, cap, "invalid Qwen4 Metal open"); return 0; }
    const rl_qwen4_info *in = &m->info;
    const uint32_t H = in->hidden, hc = in->hc, W = hc * H, S = in->d_state, D = in->head_dim;
    const uint32_t key_dim = S * in->n_k_heads, value_dim = S * in->n_v_heads, channels = 2u * key_dim + value_dim;
    if (!rl_qwen4_metal_check(m, NULL, error, cap)) return 0;
    @autoreleasepool {
        Q4Metal *g = [Q4Metal new];
        NSError *le = nil;
        id<MTLLibrary> lib = nil, pf_lib = nil;
        m->metal = (__bridge_retained void *)g;
        g->keep = [NSMutableArray array];
        rl_metal_engine *e = (rl_metal_engine *)calloc(1, sizeof(*e));
        g->eng = e;
        const char *kf = getenv("RL_QWEN4_KV_F16");
        rl_kv_set_half(kf && atoi(kf) != 0);   /* before any library: the engine's attention kernels read the same type */
        g->kv_elem = rl_kv_elem_bytes();
        g->stats.kv_f16 = g->kv_elem == 2u;
        const char *gr = getenv("RL_QWEN4_GROW");
        g->grow_step = gr ? (uint32_t)MIN(strtoul(gr, NULL, 10), (unsigned long)UINT32_MAX) : 0u;   /* dev88: 16384 is the step measured in docs/REDLITE_DEV88_MEMORY.md, which says why it is not the default */
        const uint32_t n_blocks = in->n_layer + (in->has_mtp ? 1u : 0u);   /* the trunk and the MTP block */
        g->layers = (q4m_layer *)calloc(n_blocks, sizeof(q4m_layer));
        if (!e || !g->layers) { snprintf(error, cap, "Qwen4 Metal allocation failed"); goto fail; }
        e->keep = g->keep; e->rows2 = 1;
        e->dev = MTLCreateSystemDefaultDevice();
        if (!e->dev || !e->dev.hasUnifiedMemory) { snprintf(error, cap, "Apple unified-memory Metal device required"); goto fail; }
        e->queue = [e->dev newCommandQueue];
        e->lib = rl_metal_engine_library(e->dev, &le);
        lib = e->lib ? q4m_library(e->dev, &le) : nil;
        pf_lib = lib ? rl_metal_prefill_library(e->dev, &le) : nil;
        if (!e->queue || !e->lib || !lib || !pf_lib) { snprintf(error, cap, "Metal library compile failed: %s", le.localizedDescription.UTF8String ?: "unknown"); goto fail; }
        {
            struct { __strong id<MTLComputePipelineState> *slot; id<MTLLibrary> lib; NSString *name; } pipes[] = {
                {&e->p_rows_f32, e->lib, @"rl_rows_f32"}, {&e->p_rows_q8, e->lib, @"rl_rows_q8"}, {&e->p_rows_q4k, e->lib, @"rl_rows_q4k"},
                {&e->p_rows_q5k, e->lib, @"rl_rows_q5k"}, {&e->p_rows_q6k, e->lib, @"rl_rows_q6k"}, {&e->p_rows_iq2xxs, e->lib, @"rl_rows_iq2xxs"},
                {&e->p_rows_iq3, e->lib, @"rl_rows_iq3"}, {&e->p_rows2_f32, e->lib, @"rl_rows2_f32"}, {&e->p_rows2_q4k, e->lib, @"rl_rows2_q4k"},
                {&e->p_rows2_q5k, e->lib, @"rl_rows2_q5k"}, {&e->p_rows2_q6k, e->lib, @"rl_rows2_q6k"}, {&e->p_rows2_iq2xxs, e->lib, @"rl_rows2_iq2xxs"},
                {&g->p_rms, lib, @"q4_rms"}, {&g->p_hc_lo, lib, @"q4_hc_lo"}, {&g->p_hc_mix, lib, @"q4_hc_mix"}, {&g->p_hc_write, lib, @"q4_hc_write"},
                {&g->p_dn_conv, lib, @"q4_dn_conv"}, {&g->p_dn_state, lib, @"q4_dn_state"}, {&g->p_dn_state_sg, lib, @"q4_dn_state_sg"}, {&g->p_dn_state_r4, lib, @"q4_dn_state_r4"}, {&g->p_dn_tail, lib, @"q4_dn_tail"},
                {&g->p_idx_pool, lib, @"q4_idx_pool"}, {&g->p_idx_qprep, lib, @"q4_idx_qprep"}, {&g->p_idx_score, lib, @"q4_idx_score"},
                {&g->p_idx_score_mm, lib, @"q4_idx_score_mm"}, {&g->p_idx_score_m1, lib, @"q4_idx_score_m1"},
                {&g->p_attn_prep, lib, @"q4_attn_prep"}, {&g->p_attn_score, lib, @"q4_attn_score"}, {&g->p_attn_soft, lib, @"q4_attn_soft"},
                {&g->p_attn_out, lib, @"q4_attn_out"}, {&g->p_sh_act, lib, @"q4_sh_act"}, {&g->p_rows_wide, lib, @"q4_rows_wide"}, {&g->p_sh_gu, lib, @"q4_sh_gu"}, {&g->p_ple_gate, lib, @"q4_ple_gate"}, {&g->p_ple_conv, lib, @"q4_ple_conv"},
                {&g->p_ple_ring, lib, @"q4_ple_ring"}, {&g->p_attn_gqa, e->lib, @"attn_gqa"}, {&g->p_attn_split, e->lib, @"attn_gqa_split"}, {&g->p_attn_split_g, e->lib, @"attn_gqa_split_g"},
                {&g->p_attn_merge, e->lib, @"attn_gqa_merge"}, {&g->p_kv_store, lib, @"q4_kv_store"}, {&g->p_route, e->lib, @"rl_route"}, {&g->p_blk_select, lib, @"q4_blk_select"},
                {&g->p_attn_gsplit, lib, @"q4_attn_gsplit"}, {&g->p_attn_gsplit_g, lib, @"q4_attn_gsplit_g"},
                {&g->p_attn_gsplit_gb, lib, @"q4_attn_gsplit_gb"}, {&g->p_attn_gmerge, lib, @"q4_attn_gmerge"},
                {&g->p_rowsb[0], pf_lib, @"rl_rowsb_f32"}, {&g->p_rowsb[1], pf_lib, @"rl_rowsb_q8"}, {&g->p_rowsb[2], pf_lib, @"rl_rowsb_q4k"},
                {&g->p_rowsb[3], pf_lib, @"rl_rowsb_q5k"}, {&g->p_rowsb[4], pf_lib, @"rl_rowsb_q6k"}, {&g->p_rowsb[5], pf_lib, @"rl_rowsb_iq2xxs"},
                {&g->p_rowsb[6], pf_lib, @"rl_rowsb_iq3"}, {&g->p_attn_fa2, pf_lib, @"attn_fa_b2"},
                {&g->p_dq[1], pf_lib, @"rl_dq_q8"}, {&g->p_dq[2], pf_lib, @"rl_dq_q4k"}, {&g->p_dq[3], pf_lib, @"rl_dq_q5k"},
                {&g->p_dq[4], pf_lib, @"rl_dq_q6k"}, {&g->p_dq[5], pf_lib, @"rl_dq_iq2xxs"}, {&g->p_dq[6], pf_lib, @"rl_dq_iq3"},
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
        if (in->has_mtp) {
            Q4M_WRAP(m->mtp_eh, g->mtp_eh, "nextn.eh_proj.weight");
            Q4M_WRAP(m->mtp_head_di, g->mtp_head_di, "nextn.hc_head_down.weight");
            Q4M_WRAP(m->mtp_head_up, g->mtp_head_up, "nextn.hc_head_up.weight");
            Q4M_FLOATS(m->mtp_head_norm, g->mtp_head_norm, W);
            g->mtp_in = q4m_buf(g, (size_t)hc * 2u * H * sizeof(float));
            if (!g->mtp_in) { snprintf(error, cap, "Qwen4 Metal allocation failed"); goto fail; }
        }
        for (uint32_t l = 0; l < n_blocks; ++l) {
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
            }
            Q4M_WRAP(s->router, t->router, "ffn_gate_inp"); Q4M_WRAP(s->sh_gate, t->sh_gate, "ffn_gate_shexp"); Q4M_WRAP(s->sh_up, t->sh_up, "ffn_up_shexp");
            Q4M_WRAP(s->sh_down, t->sh_down, "ffn_down_shexp"); Q4M_WRAP(s->sh_gate_inp, t->sh_gate_inp, "ffn_gate_inp_shexp");
            if (l == in->ple_layer && in->ple_heads) {
                Q4M_WRAP(s->ple_key, t->ple_key, "ple_key"); Q4M_WRAP(s->ple_value, t->ple_value, "ple_value");
                Q4M_FLOATS(s->ple_norm_key, t->ple_norm_key, W); Q4M_FLOATS(s->ple_norm_query, t->ple_norm_query, W);
                Q4M_FLOATS(s->ple_norm_conv, t->ple_norm_conv, W); Q4M_FLOATS(s->ple_conv, t->ple_conv, (size_t)W * in->ple_conv_kernel);
            }
        }
        if (!q4m_grow(m, 1u, error, cap)) goto fail;   /* dev88: the attention layers' state: one step of it, or the whole context */
#undef Q4M_WRAP
#undef Q4M_FLOATS
        /* scratch of one token; a prefill chunk grows it (q4m_scratch) */
        g->max_cells = in->idx_top_k + in->kpool;
        g->ple_hist = (in->ple_conv_kernel - 1u) * in->ple_ngram;
        g->ple_ring = q4m_buf(g, (size_t)g->ple_hist * W * sizeof(float));
        if (!g->ple_ring || !q4m_scratch(g, in, 1u, error, cap)) goto fail;
        {   /* the engine's split-K partials (as redmetal_engine.m sizes them: blocks of down to 32 positions); its kernels
             * read K/V rows [position][kv head][head_dim] of RL_KV as this backend keeps them */
            const char *ae = getenv("RL_QWEN4_ATTN");
            /* dev88: decode attention cuts K/V in blocks of 128 positions below 12288 and of 256 above (rl_attn_auto_blk), so
             * 4096 blocks, or a 256th of a context above 1048576, are enough. Fixed at open, whatever part of the context is in
             * use: gb_room of the prefill's attention, and with it the kernels it picks, comes from this. */
            g->attn_blocks = (uint32_t)MIN(((size_t)in->context + 31u) / 32u, MAX((size_t)4096u, ((size_t)in->context + 255u) / 256u));
            g->attn_engine = (!ae || atoi(ae) != 0) && D <= 256u;
            const char *fe = getenv("RL_QWEN4_ATTN_FA");
            g->attn_fa = (!fe || atoi(fe) != 0) && D == 256u && in->n_head % in->n_head_kv == 0u &&
                         g->p_attn_fa2.maxTotalThreadsPerThreadgroup >= 128u;
            const char *ga = getenv("RL_QWEN4_ATTN_GATHER");
            g->attn_gather = (!ga || atoi(ga) != 0) && g->attn_engine && g->p_attn_gsplit.maxTotalThreadsPerThreadgroup >= 256u &&
                             g->p_attn_gsplit_g.maxTotalThreadsPerThreadgroup >= 256u;
            const char *pg = getenv("RL_QWEN4_PREFILL_GATHER");
            g->prefill_gather = (!pg || atoi(pg) != 0) && g->attn_gather && D == 256u && in->n_head % in->n_head_kv == 0u &&
                                in->n_head / in->n_head_kv <= 8u && g->p_attn_gsplit_gb.maxTotalThreadsPerThreadgroup >= 256u &&
                                g->p_attn_gmerge.maxTotalThreadsPerThreadgroup >= D;
            const char *sp = getenv("RL_QWEN4_ATTN_SPLIT");
            g->attn_split = (!sp || atoi(sp) != 0) && g->attn_fa && g->prefill_gather;
            g->attn_ml = q4m_buf(g, (size_t)in->n_head * g->attn_blocks * 2u * sizeof(float));
            g->attn_acc = q4m_buf(g, (size_t)in->n_head * g->attn_blocks * D * sizeof(float));
            if (!g->attn_ml || !g->attn_acc) { snprintf(error, cap, "attention partial allocation failed"); goto fail; }
            const char *se = getenv("RL_QWEN4_STATE_SG");
            const int sv = se ? atoi(se) : 2;
            g->state_sg = S % 32u != 0u || S > 128u || sv == 0 ? 0 : sv == 1 ? 1 : 2;
            const char *im = getenv("RL_QWEN4_IDX_MM");
            g->idx_mm = (!im || atoi(im) != 0) && in->idx_heads && 32u % in->idx_heads == 0u && in->idx_dim % 8u == 0u && g->p_idx_score_mm.threadExecutionWidth == 32u;
            const char *i1 = getenv("RL_QWEN4_IDX_M1");
            g->idx_m1 = (!i1 || atoi(i1) != 0) && in->idx_heads && in->idx_heads <= 8u && in->idx_dim % 8u == 0u && g->p_idx_score_m1.threadExecutionWidth == 32u;
            const char *pr = getenv("RL_QWEN4_PAR_ROUTER");
            g->par_router = !pr || atoi(pr) != 0;
            const char *ge = getenv("RL_QWEN4_GEMM");
            g->gemm = !ge || atoi(ge) != 0;
            const char *gm = getenv("RL_QWEN4_GEMM_MIN");
            g->gemm_min = gm && atoi(gm) > 3 ? (uint32_t)atoi(gm) : 20u;   /* dev87: the row kernels cost about 5 ms a token, this path about 75 ms a chunk */
            g->mps_gemm = [NSMutableDictionary dictionary];
            const char *we = getenv("RL_QWEN4_ROWS_WIDE");
            g->rows_wide = (!we || atoi(we) != 0) && g->p_rows_wide.maxTotalThreadsPerThreadgroup >= 256u;
            const char *fu = getenv("RL_QWEN4_FFN_FUSE");
            g->ffn_fuse = (!fu || atoi(fu) != 0) && g->rows_wide && g->p_sh_gu.maxTotalThreadsPerThreadgroup >= 256u;
            const char *kv = getenv("RL_QWEN4_MTP_KV");
            g->mtp_kv = !kv || atoi(kv) != 0;
            const char *gs = getenv("RL_QWEN4_GPU_SELECT");
            g->gpu_select = (!gs || atoi(gs) != 0) && g->p_blk_select.maxTotalThreadsPerThreadgroup >= 256u;
        }
        /* routed experts: the expert cache of the Qwen3-Next engine, on this file's expert map */
        if (!rl_native_build_expert_map(m->gguf.path, in->n_expert, &g->map, error, cap)) goto fail;
        g->have_map = 1;
        if (!g->map.all_slice_safe) { snprintf(error, cap, "the routed expert tensors cannot be sliced per expert"); goto fail; }   /* the rest: rl_qwen4_metal_check */
        g->experts = rl_native_metal_create(m->gguf.path, &g->map, (uint64_t)(cache_mib ? cache_mib : 4096u) * 1024ull * 1024ull, 64u, error, cap);
        if (!g->experts) goto fail;
        if (in->has_mtp && g->map.layer_count > in->n_layer) {   /* the MTP block's experts: the same checks as the trunk's */
            rl_native_layer_info li;
            char merr[256];
            g->mtp = rl_native_get_layer_info(&g->map, in->n_layer, &li, merr, sizeof(merr)) && li.hidden_size == in->hidden &&
                     li.ffn_size == in->ffn_exp && li.expert_count == in->n_expert && q4_metal_expert_types(li.ggml_type, li.down_type);
        }
        for (uint32_t l = 0; l < in->n_layer + (g->mtp ? 1u : 0u); ++l) {
            rl_native_layer_info li;
            rl_expert_layout lay;
            if (!rl_native_get_layer_info(&g->map, l, &li, error, cap) || !rl_native_expert_layout(&g->map, l, 0u, &lay, error, cap)) goto fail;
            g->layers[l].ex_word = rl_native_expert_type_word(li.ggml_type, li.down_type);
            g->layers[l].ex_gate = lay.gate_bytes; g->layers[l].ex_up = lay.up_bytes;
        }
        {   /* dev87: the fused expert kernels compiled per weight type of a layer (RL_QWEN4_EX_SPEC=0: the general ones) */
            const char *es = getenv("RL_QWEN4_EX_SPEC");
            for (uint32_t l = 0; (!es || atoi(es) != 0) && l < in->n_layer + (g->mtp ? 1u : 0u); ++l)
                g->stats.ex_spec += (uint32_t)redmetal_topk_pool_specialize(rl_native_metal_pool_handle(g->experts), g->layers[l].ex_word, in->hidden, in->ffn_exp);
        }
        g->flag = q4m_buf(g, 16u);
        if (!g->flag) { snprintf(error, cap, "Qwen4 Metal allocation failed"); goto fail; }
        memset(g->flag.contents, 0, 16u);
        {   /* GPU-routed decode when the cache holds every routed expert (RL_QWEN4_GPU_ROUTED=0: never); the residency
             * table must exist before the first load */
            const char *ge = getenv("RL_QWEN4_GPU_ROUTED");
            char rerr[256];
            g->gpu_route = (!ge || atoi(ge) != 0) && in->n_expert <= 512u && in->top_k <= 64u &&
                        rl_native_metal_slot_capacity(g->experts) >= (uint64_t)in->n_layer * in->n_expert;
            /* with GPU routing the MTP block's experts must be resident too: loaded on demand they would evict trunk
             * experts the routed decode reads without the cache knowing. A cache that holds the trunk only: no MTP. */
            if (g->gpu_route && g->mtp && rl_native_metal_slot_capacity(g->experts) < (uint64_t)(in->n_layer + 1u) * in->n_expert) g->mtp = 0;
            const uint32_t routed = in->n_layer + (g->mtp ? 1u : 0u);
            g->gpu_route = g->gpu_route && rl_native_metal_residency_enable(g->experts, routed, in->n_expert, rerr, sizeof(rerr));
            if (g->gpu_route) {
                g->plan_slots = q4m_buf(g, (size_t)routed * 512u * sizeof(uint64_t));
                g->plan_weights = q4m_buf(g, (size_t)routed * 512u * sizeof(float));
                g->plan_ids = q4m_buf(g, (size_t)routed * 64u * sizeof(uint32_t));
                g->plan_miss = q4m_buf(g, (size_t)routed * sizeof(uint32_t));
                g->gpu_route = g->plan_slots && g->plan_weights && g->plan_ids && g->plan_miss;
            }
            /* the MTP verify: GPU-routed decode with the fused FFN, the wide rows, the SIMD-group recurrence and the
             * engine's attention (the decode it must reproduce), a second plan and the DeltaNet snapshots */
            const char *ve = getenv("RL_QWEN4_VERIFY");
            g->verify = (!ve || atoi(ve) != 0) && g->mtp && g->gpu_route && g->ffn_fuse && g->rows_wide && g->state_sg && g->attn_engine
                        && (!in->ple_heads || g->ple_hist >= 2u);
            /* depth 2 (three rows): the same, a third plan and a second snapshot, and a ring of three slots or more */
            g->verify3 = g->verify && (!in->ple_heads || g->ple_hist >= 3u);
            if (g->verify) {   /* its row kernels: the engine's library again with them after it; [k] for k + 2 vectors (q4_three) */
                NSError *ve_err = nil;
                id<MTLLibrary> vlib = rl_metal_engine_library_extra(g->eng->dev, kQ4VerifySource, &ve_err);
                struct { __strong id<MTLComputePipelineState> *p; id<MTLLibrary> lib; NSString *name; } vp[] = {
                    {g->p_v_q4k, vlib, @"q4v_q4k"}, {g->p_v_q5k, vlib, @"q4v_q5k"}, {g->p_v_q6k, vlib, @"q4v_q6k"}, {g->p_v_iq2xxs, vlib, @"q4v_iq2xxs"},
                    {g->p_v_iq3, vlib, @"q4v_iq3"}, {g->p_v_q8, vlib, @"q4v_q8"}, {g->p_rows_wide2, lib, @"q4_rows_wide2"}, {g->p_sh_gu2, lib, @"q4_sh_gu2"}};
                const int fc[] = {0, 2, 0, 0, 0, 0, 1, 1};   /* 1: a function constant picks three vectors; 0: q4v3_* is the kernel of three; 2: none */
                for (int k = 0; k < 2; ++k) {
                    MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
                    const bool three = k == 1;
                    [cv setConstantValue:&three type:MTLDataTypeBool atIndex:20];
                    for (size_t i = 0; i < sizeof(vp) / sizeof(vp[0]); ++i) {
                        if (k && fc[i] == 2) continue;
                        NSString *name = fc[i] || !k ? vp[i].name : [@"q4v3_" stringByAppendingString:[vp[i].name substringFromIndex:4]];
                        id<MTLFunction> f = !vp[i].lib ? nil : fc[i] ? [vp[i].lib newFunctionWithName:name constantValues:cv error:&ve_err] : [vp[i].lib newFunctionWithName:name];
                        vp[i].p[k] = f ? [g->eng->dev newComputePipelineStateWithFunction:f error:&ve_err] : nil;
                        if (!vp[i].p[k]) { if (k) g->verify3 = 0; else g->verify = 0; }
                    }
                }
            }
            for (int k = 0; k < 2 && g->verify; ++k) {   /* k: row k + 1's plan, and the snapshot after row k */
                if (k == 1 && !g->verify3) break;
                g->vplan_slots[k] = q4m_buf(g, (size_t)routed * 512u * sizeof(uint64_t));
                g->vplan_weights[k] = q4m_buf(g, (size_t)routed * 512u * sizeof(float));
                g->vplan_ids[k] = q4m_buf(g, (size_t)routed * 64u * sizeof(uint32_t));
                g->vplan_miss[k] = q4m_buf(g, (size_t)routed * sizeof(uint32_t));
                int ok = g->vplan_slots[k] && g->vplan_weights[k] && g->vplan_ids[k] && g->vplan_miss[k];
                for (uint32_t l = 0; ok && l < in->n_layer; ++l) {
                    if (!m->layers[l].recurrent) continue;
                    q4m_layer *t = &g->layers[l];
                    id<MTLBuffer> c = q4m_buf(g, t->conv_state.length), r = q4m_buf(g, t->rec_state.length);
                    if (k) { t->conv_snap2 = c; t->rec_snap2 = r; } else { t->conv_snap = c; t->rec_snap = r; }
                    ok = c && r;
                }
                if (!ok) { if (k) g->verify3 = 0; else g->verify = 0; }
            }
            g->verify3 = g->verify3 && g->verify;
            g->stats.verify = g->verify ? 1u : 0u;
            g->stats.verify3 = g->verify3 ? 1u : 0u;
        }
        /* the batched expert encoder makes no slab resident when a plan spans more than three: on macOS 15+ it counts
         * on the pool's residency set being attached to the queue (as redmetal_engine.m does). Without it the second
         * prefill chunk read experts from a new slab as zeros (dev86, docs/WHAT_DID_NOT_WORK.md). */
        if (@available(macOS 15.0, *)) {
            id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)redmetal_topk_pool_slab_residency_set(rl_native_metal_pool_handle(g->experts));
            if (rs) [e->queue addResidencySet:rs];
        }
        if (g->gpu_route) {   /* load every routed expert now, as redmetal_engine.m does at full residency */
            /* dev87: these reads happen once, so they go past the page cache (RL_POOL_NOCACHE=0: through it). Through
             * it, the 12.6 GiB of expert pages pushed the n-gram table's pages out, and every n-gram row of new text
             * then came from the SSD: 0.9 to 1.3 ms per token (docs/REDLITE_DEV87_TABLE.md). */
            { const char *nc = getenv("RL_POOL_NOCACHE"); if (!nc || atoi(nc) != 0) redmetal_topk_pool_set_nocache(rl_native_metal_pool_handle(g->experts), 1); }
            uint32_t *all_ids = (uint32_t *)malloc((size_t)in->n_expert * sizeof(uint32_t));
            float *zero_w = (float *)calloc(in->n_expert, sizeof(float));
            rl_native_topk_plan *plan = (rl_native_topk_plan *)calloc(1, sizeof(*plan));
            int ok = all_ids && zero_w && plan;
            for (uint32_t x = 0; ok && x < in->n_expert; ++x) all_ids[x] = x;
            for (uint32_t l = 0; ok && l < in->n_layer + (g->mtp ? 1u : 0u); ++l) {
                memset(plan, 0, sizeof(*plan));
                ok = rl_native_metal_prepare_topk(g->experts, &g->map, l, all_ids, zero_w, in->n_expert, plan, error, cap);
            }
            rl_native_metal_telemetry tel;
            if (ok) {
                memset(plan, 0, sizeof(*plan));
                ok = rl_native_metal_release_topk(g->experts, plan, &tel, error, cap);
            }
            free(all_ids); free(zero_w); free(plan);
            if (!ok) goto fail;
            g->stats.expert_loads = tel.expert_loads; g->stats.ssd_bytes = tel.bytes_read_total; g->stats.ssd_reads = tel.read_calls_total;
            g->stats.resident_slots = tel.resident_slots; g->stats.slot_capacity = tel.slot_capacity;
            /* the first command buffer after the preload pays the residency of the freshly written slabs: here, not
             * in the first prompt */
            id<MTLCommandBuffer> warm = [e->queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [warm blitCommandEncoder];
            [blit fillBuffer:g->flag range:NSMakeRange(0, 4) value:0];
            [blit endEncoding];
            [warm commit];
            [warm waitUntilCompleted];
            if (warm.status != MTLCommandBufferStatusCompleted) {   /* dev88: unread, the open succeeded and every request failed */
                snprintf(error, cap, "the GPU could not hold the model: %s", warm.error.localizedDescription.UTF8String ?: "unknown");
                goto fail;
            }
            q4m_table_warm(m);
        }
        {
            const char *pe = getenv("RL_QWEN4_PROFILE");
            g->profile = pe ? atoi(pe) : 0;
            g->step_cbs = [NSMutableArray array];
            for (int i = 0; (g->profile == 2 || g->profile == 4) && i < 20; ++i) {   /* the floor of a command buffer's GPU time: one 1-thread dispatch */
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setBuffer:g->shg offset:0 atIndex:0]; [enc setBuffer:g->shu offset:0 atIndex:1]; [enc setBuffer:g->shact offset:0 atIndex:2];
                [enc setComputePipelineState:g->p_sh_act];
                [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                g->prof.floor_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0 / 20.0;
            }
        }
        g->stats.mtp = (uint32_t)g->mtp;
        g->stats.gpu_select = (uint32_t)g->gpu_select;
        rl_qwen4_metal_reset(m);
        return 1;
    fail:
        rl_qwen4_metal_close(m);
        return 0;
    }
}

int rl_qwen4_metal_select_selftest(uint32_t *rows, char *error, size_t cap) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *le = nil;
        id<MTLLibrary> lib = dev ? q4m_library(dev, &le) : nil;
        if (!lib) { snprintf(error, cap, "Metal library compile failed: %s", le.localizedDescription.UTF8String ?: "no device"); return 0; }
        id<MTLComputePipelineState> pipe = make_pipe(dev, lib, @"q4_blk_select", error, cap);
        if (!pipe) return 0;
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        const uint32_t kp = 4u, n_top = 512u, ntok = 3u, max_cells = n_top * kp + kp;
        /* first positions of the chunks: the first token at the top-k's edge, then 1000, 5000, 16385 and 65536 blocks (a context of 262144) */
        static const uint32_t pos0s[] = { 2047u, 2049u, 3999u, 19999u, 65539u, 262141u };
        uint32_t compared = 0, seed = 12345u;
        for (size_t c = 0; c < sizeof(pos0s) / sizeof(pos0s[0]); ++c)
            for (uint32_t mode = 0; mode < 3u; ++mode) {
                const uint32_t pos0 = pos0s[c], stride = (pos0 + ntok) / kp;
                id<MTLBuffer> sb = [dev newBufferWithLength:(size_t)ntok * stride * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> cb = [dev newBufferWithLength:(size_t)ntok * max_cells * sizeof(uint32_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> selb = [dev newBufferWithLength:(size_t)ntok * n_top * sizeof(int32_t) options:MTLResourceStorageModeShared];
                q4_scored *ref = (q4_scored *)malloc((size_t)stride * sizeof(q4_scored));
                if (!sb || !cb || !selb || !ref) { free(ref); snprintf(error, cap, "allocation failed"); return 0; }
                float *sc = (float *)sb.contents;
                for (size_t i = 0; i < (size_t)ntok * stride; ++i) {   /* 0: spread values; 1: seven values (ties); 2: zeros of both signs and two values */
                    seed = seed * 1664525u + 1013904223u;
                    const uint32_t r = seed >> 8;
                    sc[i] = mode == 0u ? (float)r / 65536.0f : mode == 1u ? (float)(r % 7u) * 0.25f : (r % 4u == 0u ? 0.0f : r % 4u == 1u ? -0.0f : r % 4u == 2u ? 1.5f : 3.0f);
                }
                const q4_sel_p p = { pos0, kp, n_top, stride, max_cells };
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:pipe];
                [enc setBuffer:sb offset:0 atIndex:0]; [enc setBuffer:cb offset:0 atIndex:1]; [enc setBuffer:selb offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(ntok, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)1024u, pipe.maxTotalThreadsPerThreadgroup) & ~(NSUInteger)31u, 1, 1)];
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                int bad = cmd.status != MTLCommandBufferStatusCompleted;
                for (uint32_t t = 0; !bad && t < ntok; ++t) {
                    const uint32_t pos = pos0 + t, n_vis = (pos + 1u) / kp;
                    if (n_vis <= n_top) continue;
                    for (uint32_t b = 0; b < n_vis; ++b) { ref[b].score = sc[(size_t)t * stride + b]; ref[b].pool = b; }
                    qsort(ref, n_vis, sizeof(q4_scored), q4_scored_cmp);
                    uint8_t *kept = (uint8_t *)calloc(n_vis, 1u);
                    if (!kept) { free(ref); snprintf(error, cap, "allocation failed"); return 0; }
                    for (uint32_t r = 0; r < n_top; ++r) kept[ref[r].pool] = 1u;
                    const uint32_t *cells = (const uint32_t *)cb.contents + (size_t)t * max_cells;
                    const int32_t *sel = (const int32_t *)selb.contents + (size_t)t * n_top;
                    uint32_t r = 0;
                    for (uint32_t b = 0; !bad && b < n_vis; ++b) {   /* the reference's set in ascending block order */
                        if (!kept[b]) continue;
                        bad = sel[r] != (int32_t)b;
                        for (uint32_t j = 0; !bad && j < kp; ++j) bad = cells[r * kp + j] != b * kp + j;
                        r++;
                    }
                    for (uint32_t i = 0; !bad && n_vis * kp + i <= pos; ++i) bad = cells[n_top * kp + i] != n_vis * kp + i;
                    free(kept);
                    if (bad) snprintf(error, cap, "first position %u, mode %u, token %u (%u blocks): the GPU's kept blocks differ from the reference's", pos0, mode, t, n_vis);
                    compared++;
                }
                free(ref);
                if (bad) { if (!error[0]) snprintf(error, cap, "the select command buffer failed"); return 0; }
            }
        if (rows) *rows = compared;
        return 1;
    }
}

int rl_qwen4_metal_idx_selftest(double *worst, char *error, size_t cap) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *le = nil;
        id<MTLLibrary> lib = dev ? q4m_library(dev, &le) : nil;
        if (!lib) { snprintf(error, cap, "Metal library compile failed: %s", le.localizedDescription.UTF8String ?: "no device"); return 0; }
        id<MTLComputePipelineState> pipe[3] = { make_pipe(dev, lib, @"q4_idx_score", error, cap), make_pipe(dev, lib, @"q4_idx_score_mm", error, cap),
                                                 make_pipe(dev, lib, @"q4_idx_score_m1", error, cap) };
        if (!pipe[0] || !pipe[1] || !pipe[2]) return 0;
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        /* heads, size, block of kpool, first position, tokens: the real files' shape at and off a tile's edge, then small ones */
        static const uint32_t cases[][5] = { { 4u, 128u, 4u, 2049u, 61u }, { 4u, 128u, 4u, 3967u, 129u }, { 4u, 128u, 4u, 0u, 256u }, { 2u, 32u, 2u, 3u, 70u }, { 1u, 8u, 4u, 5u, 2u } };
        const float untouched = -12345.0f;
        uint32_t seed = 999u;
        *worst = 0.0;
        for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
            const uint32_t H = cases[c][0], D = cases[c][1], kp = cases[c][2], pos0 = cases[c][3], ntok = cases[c][4], nb = (pos0 + ntok) / kp, tt = 32u / H;
            q4_at_p p;
            memset(&p, 0, sizeof(p));
            p.idx_heads = H; p.idx_dim = D; p.kpool = kp; p.n_vis = nb; p.idx_scale = (float)(1.0 / sqrt((double)D)); p.pos0 = pos0;
            const size_t nq = ((size_t)ntok * H + 32u) * D, nk = ((size_t)nb + 32u) * D, ns = (size_t)ntok * nb;
            id<MTLBuffer> qb = [dev newBufferWithLength:nq * 4u options:MTLResourceStorageModeShared], kb = [dev newBufferWithLength:nk * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> sb[3] = { [dev newBufferWithLength:ns * 4u options:MTLResourceStorageModeShared], [dev newBufferWithLength:ns * 4u options:MTLResourceStorageModeShared],
                                    [dev newBufferWithLength:ns * 4u options:MTLResourceStorageModeShared] };
            if (!qb || !kb || !sb[0] || !sb[1] || !sb[2]) { snprintf(error, cap, "allocation failed"); return 0; }
            float *q = (float *)qb.contents, *k = (float *)kb.contents;
            for (size_t i = 0; i < nq + nk; ++i) {   /* NaN past the chunk's rows and blocks: read by the tiles, never in a result */
                seed = seed * 1664525u + 1013904223u;
                const float v = (float)(seed >> 8) / 8388608.0f - 1.0f;
                if (i < nq) q[i] = i < (size_t)ntok * H * D ? v : NAN; else k[i - nq] = i - nq < (size_t)nb * D ? v : NAN;
            }
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            for (int v = 0; v < 3; ++v) {
                for (size_t i = 0; i < ns; ++i) ((float *)sb[v].contents)[i] = untouched;
                [enc setComputePipelineState:pipe[v]];
                [enc setBuffer:qb offset:0 atIndex:0]; [enc setBuffer:kb offset:0 atIndex:1]; [enc setBuffer:sb[v] offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3]; [enc setBytes:&ntok length:sizeof(ntok) atIndex:4];
                if (v == 2) [enc dispatchThreadgroups:MTLSizeMake((nb + 31u) / 32u, ntok, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];   /* q4_idx_score_m1: a token per tile row */
                else if (v) [enc dispatchThreadgroups:MTLSizeMake((nb + 31u) / 32u, (ntok + tt - 1u) / tt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                else [enc dispatchThreads:MTLSizeMake(ns, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) { snprintf(error, cap, "case %zu: the command buffer failed", c); return 0; }
            for (int v = 1; v < 3; ++v) {   /* q4_idx_score_mm, then q4_idx_score_m1, each against q4_idx_score */
            const float *s0 = (const float *)sb[0].contents, *s1 = (const float *)sb[v].contents;
            const char *kn = v == 1 ? "q4_idx_score_mm" : "q4_idx_score_m1";
            for (uint32_t t = 0; t < ntok; ++t) {
                double d = 0.0, top = 0.0;
                for (uint32_t b = 0; b < nb; ++b) {
                    const float x = s0[(size_t)t * nb + b], y = s1[(size_t)t * nb + b];
                    if (b >= (pos0 + t + 1u) / kp) {
                        if (x != untouched || y != untouched) { snprintf(error, cap, "%s, case %zu, token %u: block %u is not finished and was written", kn, c, t, b); return 0; }
                        continue;
                    }
                    if (!(x >= 0.0f) || !(y >= 0.0f)) { snprintf(error, cap, "%s, case %zu, token %u: block %u was not scored (%g, %g)", kn, c, t, b, (double)x, (double)y); return 0; }
                    const double e = fabs((double)x - y);
                    if (e > d) d = e;
                    if (x > top) top = x;
                }
                if (H * D >= 64u && t + pos0 + 1u >= 8u * kp && top <= 0.0) { snprintf(error, cap, "%s, case %zu, token %u: every score is zero", kn, c, t); return 0; }
                const double r = top > 0.0 ? d / top : d;
                if (!(r <= 1e-6)) { snprintf(error, cap, "%s, case %zu, token %u: scores differ by %.3e of the best one", kn, c, t, r); return 0; }
                if (r > *worst) *worst = r;
            }
            }
        }
        return 1;
    }
}

/* random K and V rows of the selftest: the buffers' K/V type, and in K / V the float values they hold */
static void q4m_fill_kv(float *K, float *V, size_t n, uint32_t *seed, id<MTLBuffer> kb, id<MTLBuffer> vb) {
    const int half = rl_kv_elem_bytes() == 2u;
    float *dst[2] = { K, V };
    for (size_t i = 0; i < n; ++i)
        for (int j = 0; j < 2; ++j) {
            *seed = *seed * 1664525u + 1013904223u;
            const float x = (float)((int32_t)(*seed >> 8) - (1 << 23)) / (float)(1 << 23);
            dst[j][i] = half ? (float)(__fp16)x : x;
            if (half) ((__fp16 *)(j ? vb : kb).contents)[i] = (__fp16)x; else ((float *)(j ? vb : kb).contents)[i] = x;
        }
}

/* the largest error of out (one token, [head][D]) against a double-precision attention over the cells (as the
 * reference's q4_attention computes it, then the sigmoid gate), relative to the largest value; -1 on no memory */
static double q4m_gather_err(const float *Q, const float *G, const float *K, const float *V, const uint32_t *cells, uint32_t n,
                             uint32_t D, uint32_t nq, uint32_t nkv, const float *out) {
    const uint32_t kvw = nkv * D;
    double *prob = (double *)malloc((size_t)n * sizeof(double)), d = 0.0, scale_max = 0.0;
    if (!prob) return -1.0;
    for (uint32_t h = 0; h < nq; ++h) {
        const uint32_t kvh = h / (nq / nkv);
        double mx = -INFINITY, den = 0.0;
        for (uint32_t c = 0; c < n; ++c) {
            double dot = 0.0;
            for (uint32_t i = 0; i < D; ++i) dot += (double)Q[h * D + i] * K[(size_t)cells[c] * kvw + kvh * D + i];
            prob[c] = dot / sqrt((double)D); if (prob[c] > mx) mx = prob[c];
        }
        for (uint32_t c = 0; c < n; ++c) { prob[c] = exp(prob[c] - mx); den += prob[c]; }
        for (uint32_t i = 0; i < D; ++i) {
            double a = 0.0;
            for (uint32_t c = 0; c < n; ++c) a += prob[c] * V[(size_t)cells[c] * kvw + kvh * D + i];
            const double r = a / den / (1.0 + exp(-(double)G[h * D + i]));
            if (fabs(r) > scale_max) scale_max = fabs(r);
            const double e = fabs(r - out[h * D + i]);
            if (!(e <= d)) d = e;
        }
    }
    free(prob);
    return scale_max > 0.0 ? d / scale_max : d;
}

int rl_qwen4_metal_gather_selftest(double *worst_out, char *error, size_t cap) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *le = nil;
        id<MTLLibrary> lib = dev ? q4m_library(dev, &le) : nil;
        id<MTLLibrary> elib = lib ? rl_metal_engine_library(dev, &le) : nil;
        if (!lib || !elib) { snprintf(error, cap, "Metal library compile failed: %s", le.localizedDescription.UTF8String ?: "no device"); return 0; }
        id<MTLComputePipelineState> pg = make_pipe(dev, lib, @"q4_attn_gsplit_g", error, cap), ps = pg ? make_pipe(dev, lib, @"q4_attn_gsplit", error, cap) : nil;
        id<MTLComputePipelineState> pm = ps ? make_pipe(dev, elib, @"attn_gqa_merge", error, cap) : nil;
        id<MTLComputePipelineState> pgb = pm ? make_pipe(dev, lib, @"q4_attn_gsplit_gb", error, cap) : nil;
        id<MTLComputePipelineState> pgm = pgb ? make_pipe(dev, lib, @"q4_attn_gmerge", error, cap) : nil;
        if (!pgm) return 0;
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        static const uint32_t shapes[2][3] = { { 256u, 16u, 2u }, { 64u, 4u, 2u } };   /* head_dim, query heads, KV heads */
        static const uint32_t counts[] = { 100u, 257u, 2051u, 2052u };                /* gathered positions */
        const uint32_t P = 6000u;                                                      /* positions in the cache */
        double worst = 0.0;
        uint32_t seed = 777u;
#define Q4M_RAND() (seed = seed * 1664525u + 1013904223u, (float)((int32_t)(seed >> 8) - (1 << 23)) / (float)(1 << 23))
        for (uint32_t sh = 0; sh < 2u; ++sh)
            for (size_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ++ci) {
                const uint32_t D = shapes[sh][0], nq = shapes[sh][1], nkv = shapes[sh][2], kvw = nkv * D, n = counts[ci];
                const int grouped = D == 256u && nq % nkv == 0u && nq / nkv <= 8u;
                const uint32_t blk = grouped ? rl_attn_auto_blk(n) : 256u, nblocks = (n + blk - 1u) / blk;
                id<MTLBuffer> kb = [dev newBufferWithLength:(size_t)P * kvw * rl_kv_elem_bytes() options:MTLResourceStorageModeShared];
                id<MTLBuffer> vb = [dev newBufferWithLength:(size_t)P * kvw * rl_kv_elem_bytes() options:MTLResourceStorageModeShared];
                id<MTLBuffer> qb = [dev newBufferWithLength:(size_t)nq * D * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> gb = [dev newBufferWithLength:(size_t)nq * D * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> ob = [dev newBufferWithLength:(size_t)nq * D * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> cb = [dev newBufferWithLength:(size_t)n * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> ml = [dev newBufferWithLength:(size_t)nq * nblocks * 8u options:MTLResourceStorageModeShared];
                id<MTLBuffer> acc = [dev newBufferWithLength:(size_t)nq * nblocks * D * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> flag = [dev newBufferWithLength:16u options:MTLResourceStorageModeShared];
                if (!kb || !vb || !qb || !gb || !ob || !cb || !ml || !acc || !flag) { snprintf(error, cap, "allocation failed"); return 0; }
                float *K = (float *)malloc((size_t)P * kvw * 4u), *V = (float *)malloc((size_t)P * kvw * 4u), *Q = (float *)qb.contents, *G = (float *)gb.contents;
                uint32_t *cells = (uint32_t *)cb.contents;
                memset(flag.contents, 0, 16u);
                q4m_fill_kv(K, V, (size_t)P * kvw, &seed, kb, vb);
                for (size_t i = 0; i < (size_t)nq * D; ++i) { Q[i] = Q4M_RAND() * 0.25f; G[i] = Q4M_RAND() * 4.0f; }
                for (uint32_t c = 0, at = 0; c < n; ++c) { at += 1u + (seed = seed * 1664525u + 1013904223u) % 2u; cells[c] = at; }   /* ascending, gaps */
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setBuffer:flag offset:0 atIndex:30];
                [enc setComputePipelineState:grouped ? pg : ps];
                [enc setBuffer:qb offset:0 atIndex:0]; [enc setBuffer:kb offset:0 atIndex:1]; [enc setBuffer:vb offset:0 atIndex:2];
                [enc setBuffer:ml offset:0 atIndex:3]; [enc setBuffer:acc offset:0 atIndex:4];
                [enc setBytes:&D length:4 atIndex:5]; [enc setBytes:&nq length:4 atIndex:6]; [enc setBytes:&nkv length:4 atIndex:7]; [enc setBytes:&n length:4 atIndex:8];
                [enc setBytes:&blk length:4 atIndex:9]; [enc setBuffer:cb offset:0 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(nblocks, grouped ? nkv : nq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:pm];
                [enc setBuffer:ml offset:0 atIndex:0]; [enc setBuffer:acc offset:0 atIndex:1]; [enc setBuffer:gb offset:0 atIndex:2]; [enc setBuffer:ob offset:0 atIndex:3];
                [enc setBytes:&D length:4 atIndex:4]; [enc setBytes:&n length:4 atIndex:5]; [enc setBytes:&blk length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(nq, 1, 1) threadsPerThreadgroup:MTLSizeMake(D, 1, 1)];
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted) { snprintf(error, cap, "the attention command buffer failed"); return 0; }
                const double rel = q4m_gather_err(Q, G, K, V, cells, n, D, nq, nkv, (const float *)ob.contents);
                free(K); free(V);
                if (rel < 0.0) { snprintf(error, cap, "allocation failed"); return 0; }
                if (rel > worst) worst = rel;
                if (!(rel <= 1e-5)) { snprintf(error, cap, "head size %u, %u positions: %s attention off by %.3e of the largest value", D, n, grouped ? "grouped" : "per-head", rel); return 0; }
            }
        {   /* a prefill chunk: five token rows of 1 to 2052 cells, two tokens per dispatch (offsets as q4m_attention sets them) */
            static const uint32_t nz_cells[5] = { 1u, 100u, 2052u, 257u, 2051u };
            const uint32_t D = 256u, nq = 16u, nkv = 2u, kvw = nkv * D, Z = 5u, mc = 2052u, blk = 256u, nbmax = (mc + blk - 1u) / blk, T = 2u;
            id<MTLBuffer> kb = [dev newBufferWithLength:(size_t)P * kvw * rl_kv_elem_bytes() options:MTLResourceStorageModeShared];
            id<MTLBuffer> vb = [dev newBufferWithLength:(size_t)P * kvw * rl_kv_elem_bytes() options:MTLResourceStorageModeShared];
            id<MTLBuffer> qb = [dev newBufferWithLength:(size_t)Z * nq * D * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> gb = [dev newBufferWithLength:(size_t)Z * nq * D * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> ob = [dev newBufferWithLength:(size_t)Z * nq * D * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> cb = [dev newBufferWithLength:(size_t)Z * mc * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> nb = [dev newBufferWithLength:(size_t)Z * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> ml = [dev newBufferWithLength:(size_t)T * nq * nbmax * 8u options:MTLResourceStorageModeShared];
            id<MTLBuffer> acc = [dev newBufferWithLength:(size_t)T * nq * nbmax * D * 4u options:MTLResourceStorageModeShared];
            if (!kb || !vb || !qb || !gb || !ob || !cb || !nb || !ml || !acc) { snprintf(error, cap, "allocation failed"); return 0; }
            float *K = (float *)malloc((size_t)P * kvw * 4u), *V = (float *)malloc((size_t)P * kvw * 4u), *Q = (float *)qb.contents, *G = (float *)gb.contents;
            uint32_t *cells = (uint32_t *)cb.contents, *ncells = (uint32_t *)nb.contents;
            q4m_fill_kv(K, V, (size_t)P * kvw, &seed, kb, vb);
            for (size_t i = 0; i < (size_t)Z * nq * D; ++i) { Q[i] = Q4M_RAND() * 0.25f; G[i] = Q4M_RAND() * 4.0f; }
            for (uint32_t z = 0; z < Z; ++z) {
                ncells[z] = nz_cells[z];
                for (uint32_t c = 0, at = z; c < nz_cells[z]; ++c) { at += 1u + (seed = seed * 1664525u + 1013904223u) % 2u; cells[(size_t)z * mc + c] = at; }
            }
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            for (uint32_t z0 = 0; z0 < Z; z0 += T) {
                const uint32_t nz = Z - z0 < T ? Z - z0 : T;
                const NSUInteger qo = (NSUInteger)z0 * nq * D * 4u;
                [enc setComputePipelineState:pgb];
                [enc setBuffer:qb offset:qo atIndex:0]; [enc setBuffer:kb offset:0 atIndex:1]; [enc setBuffer:vb offset:0 atIndex:2];
                [enc setBuffer:ml offset:0 atIndex:3]; [enc setBuffer:acc offset:0 atIndex:4];
                [enc setBytes:&D length:4 atIndex:5]; [enc setBytes:&nq length:4 atIndex:6]; [enc setBytes:&nkv length:4 atIndex:7]; [enc setBytes:&mc length:4 atIndex:8];
                [enc setBytes:&blk length:4 atIndex:9]; [enc setBuffer:cb offset:(NSUInteger)z0 * mc * 4u atIndex:10];
                [enc setBuffer:nb offset:(NSUInteger)z0 * 4u atIndex:11]; [enc setBytes:&nbmax length:4 atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(nbmax, nkv, nz) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:pgm];
                [enc setBuffer:ml offset:0 atIndex:0]; [enc setBuffer:acc offset:0 atIndex:1]; [enc setBuffer:gb offset:qo atIndex:2]; [enc setBuffer:ob offset:qo atIndex:3];
                [enc setBytes:&D length:4 atIndex:4]; [enc setBytes:&nq length:4 atIndex:5]; [enc setBytes:&blk length:4 atIndex:6];
                [enc setBuffer:nb offset:(NSUInteger)z0 * 4u atIndex:7]; [enc setBytes:&nbmax length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(nq, nz, 1) threadsPerThreadgroup:MTLSizeMake(D, 1, 1)];
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) { snprintf(error, cap, "the chunk attention command buffer failed"); return 0; }
            for (uint32_t z = 0; z < Z; ++z) {
                const double rel = q4m_gather_err(Q + (size_t)z * nq * D, G + (size_t)z * nq * D, K, V, cells + (size_t)z * mc, ncells[z], D, nq, nkv,
                                                  (const float *)ob.contents + (size_t)z * nq * D);
                if (rel < 0.0) { snprintf(error, cap, "allocation failed"); return 0; }
                if (rel > worst) worst = rel;
                if (!(rel <= 1e-5)) { snprintf(error, cap, "chunk token %u (%u cells): attention off by %.3e of the largest value", z, ncells[z], rel); return 0; }
            }
            free(K); free(V);
        }
#undef Q4M_RAND
        if (worst_out) *worst_out = worst;
        return 1;
    }
}

/* ---- encoders: each over the ntok tokens of a chunk (a decode step is one token), into g->enc ---- */

static id<MTLComputeCommandEncoder> q4m_encoder(Q4Metal *g, id<MTLCommandBuffer> cb) {
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setBuffer:g->flag offset:0 atIndex:30];   /* the engine's kernels read their early-out flag there (set only by rl_route on a miss) */
    return enc;
}

/* a new command buffer with an open encoder, whose work belongs to `stage` (the profile's attribution) */
static void q4m_open(Q4Metal *g, int stage) {
    g->cb = [g->eng->queue commandBuffer];
    g->enc = q4m_encoder(g, g->cb);
    g->stage = stage; g->gemv_type = -1; g->n_disp = 0;
}

static void q4m_commit(Q4Metal *g, id<MTLCommandBuffer> cb) {
    [cb commit];
    if (g->prof_on) { g->prof.cbs++; if (!g->split) [g->step_cbs addObject:cb]; }
}

/* end the open encoder and commit its command buffer (returned; g->cb and g->enc are cleared) */
static id<MTLCommandBuffer> q4m_end(Q4Metal *g) {
    id<MTLCommandBuffer> cb = g->cb;
    [g->enc endEncoding];
    g->enc = nil; g->cb = nil;
    q4m_commit(g, cb);
    return cb;
}

/* profile 2: the work encoded so far is committed and waited for and its GPU time goes to the current stage (to the
 * matrix products and their weight type when gemv_type >= 0); what follows belongs to `stage` / `gemv_type` */
static void q4m_split(Q4Metal *g, int stage, int gemv_type) {
    if (!g->split) return;
    if (g->n_disp) {
        id<MTLCommandBuffer> cb = q4m_end(g);
        [cb waitUntilCompleted];
        const double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        const int k = g->gemv_type >= 0;
        g->prof.stage_ms[g->stage][k] += ms; g->prof.stage_n[g->stage][k]++;
        if (k) g->prof.type_ms[g->gemv_type] += ms;
        q4m_open(g, stage);
    }
    g->stage = stage; g->gemv_type = gemv_type;
}

static void q4m_1d(Q4Metal *g, id<MTLComputePipelineState> p, NSUInteger n) {
    const NSUInteger tg = MIN((NSUInteger)256u, p.maxTotalThreadsPerThreadgroup);
    [g->enc setComputePipelineState:p];
    [g->enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    g->n_disp++;
}

/* profile 2: a matrix product in a command buffer of its own (before), back to the stage's kernels (after) */
static void q4m_gemv_mark(Q4Metal *g, const mweight *w, int before, uint32_t ntok) {
    if (!g->split) return;
    if (before) {
        q4m_split(g, g->stage, (int)(w->type & 31u));
        g->prof.type_n[w->type & 31u] += ntok ? 1u : 0u;
        g->prof.type_bytes[w->type & 31u] += (double)w->rows * (w->type == 0u ? (double)w->cols * 4.0 : (double)rl_gguf_row_bytes(w->type, w->cols));
    } else {
        q4m_split(g, g->stage, -1);
    }
}

/* the threads of a q4_rows_wide row (at least two steps each) */
static NSUInteger q4m_wide_tg(uint32_t cols) {
    NSUInteger tg = 32u;
    while (tg < 256u && tg * 2u <= cols / 8u) tg <<= 1;
    return tg;
}

/* out[r] = W[r] . x for every row: the engine's decode row kernels (emit_rows of redmetal_engine.m, with offsets) */
static void q4m_rows(Q4Metal *g, const mweight *w, id<MTLBuffer> x, NSUInteger xoff, id<MTLBuffer> out, NSUInteger ooff) {
    rl_metal_engine *e = g->eng;
    if (g->rows_wide && ((w->type == 8u && w->cols >= 1024u) || (w->type == 0u && w->cols % 8u == 0u))) {
        const NSUInteger tg = q4m_wide_tg(w->cols);
        q4m_gemv_mark(g, w, 1, 1u);
        id<MTLComputeCommandEncoder> enc = g->enc;
        [enc setComputePipelineState:g->p_rows_wide];
        [enc setBuffer:w->buf offset:w->off atIndex:0];
        [enc setBytes:&w->cols length:sizeof(w->cols) atIndex:1];
        [enc setBuffer:x offset:xoff atIndex:2];
        [enc setBuffer:out offset:ooff atIndex:3];
        [enc setBytes:&w->type length:sizeof(w->type) atIndex:4];
        [enc setBuffer:w->buf offset:w->off atIndex:5]; [enc setBuffer:out offset:ooff atIndex:6]; [enc setBytes:&w->rows length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(w->rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        g->n_disp++;
        q4m_gemv_mark(g, w, 0, 1u);
        return;
    }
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
    q4m_gemv_mark(g, w, 1, 1u);
    id<MTLComputeCommandEncoder> enc = g->enc;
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
    g->n_disp++;
    q4m_gemv_mark(g, w, 0, 1u);
}

/* out[t][r] = W[r] . x[t] for t < ntok, one dispatch: the batched row kernels of the Qwen3-Next prefill (rl_rowsb_*,
 * enc_rowsb of redmetal_engine_prefill.m), which decode each weight block once for eight tokens. One token takes the
 * decode kernels above. */
/* out (ntok x rows) = x (ntok x cols) W^T for a chunk of gemm_min tokens or more, as the Qwen3-Next prefill's enc_gemm does it:
 * the matrix dequantized to float32 (rl_dq_*; an F32 matrix as it is), then Apple's f32 GEMM. 0: not done (shape, memory) */
/* the MTP verify: out rows of nv = 2 or 3 activation vectors (vector r at x + xoff + r * cols floats into out + ooff + r *
 * rows floats) in one dispatch, each row's sum in the order q4m_rows computes it for one vector (q4_rows_wide2 and the
 * q4v_* kernels for the pipeline q4m_rows picks, with q4_three for three); any other type: q4m_rows per vector */
static void q4m_rowsv(Q4Metal *g, const mweight *w, id<MTLBuffer> x, NSUInteger xoff, id<MTLBuffer> out, NSUInteger ooff, uint32_t nv) {
    rl_metal_engine *e = g->eng;
    id<MTLComputeCommandEncoder> enc = g->enc;
    const int k = nv == 3u;
    const NSUInteger xs = (NSUInteger)w->cols * 4u, os = (NSUInteger)w->rows * 4u;
    if (g->rows_wide && ((w->type == 8u && w->cols >= 1024u) || (w->type == 0u && w->cols % 8u == 0u))) {
        [enc setComputePipelineState:g->p_rows_wide2[k]];
        [enc setBuffer:w->buf offset:w->off atIndex:0];
        [enc setBytes:&w->cols length:sizeof(w->cols) atIndex:1];
        [enc setBuffer:x offset:xoff atIndex:2]; [enc setBuffer:out offset:ooff atIndex:3];
        [enc setBytes:&w->type length:sizeof(w->type) atIndex:4];
        [enc setBuffer:w->buf offset:w->off atIndex:5]; [enc setBuffer:out offset:ooff atIndex:6]; [enc setBytes:&w->rows length:4 atIndex:7];
        [enc setBuffer:x offset:xoff + xs atIndex:8]; [enc setBuffer:out offset:ooff + os atIndex:9]; [enc setBuffer:out offset:ooff + os atIndex:10];
        if (k) { [enc setBuffer:x offset:xoff + 2u * xs atIndex:11]; [enc setBuffer:out offset:ooff + 2u * os atIndex:12]; [enc setBuffer:out offset:ooff + 2u * os atIndex:13]; }
        [enc dispatchThreadgroups:MTLSizeMake(w->rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(q4m_wide_tg(w->cols), 1, 1)];
        g->n_disp++;
        return;
    }
    id<MTLComputePipelineState> p = nil;
    uint32_t items = 0, lanes = 1u;
    switch (w->type) {   /* q4m_rows's choice of kernel and lanes, in its multi-vector form */
        case 12: p = g->p_v_q4k[k];    items = (w->cols / 256u) * 4u; break;
        case 13: if (k) { q4m_rowsv(g, w, x, xoff, out, ooff, 2u); q4m_rows(g, w, x, xoff + 2u * xs, out, ooff + 2u * os); return; }   /* q4v3_* has no Q5_K */
                 p = g->p_v_q5k[0];    items = (w->cols / 256u) * 4u; break;
        case 14: p = g->p_v_q6k[k];    items = (w->cols / 256u) * 16u; break;
        case 16: p = g->p_v_iq2xxs[k]; items = (w->cols / 256u) * 8u; break;
        case 18: case 21: case 22: case 23: p = g->p_v_iq3[k]; items = (w->cols / 256u) * 8u; break;
        case 8:  p = g->p_v_q8[k]; break;
        default: break;
    }
    if (!p) { for (uint32_t r = 0; r < nv; ++r) q4m_rows(g, w, x, xoff + r * xs, out, ooff + r * os); return; }
    if (w->type == 8u) lanes = lanes_for(8u, w->cols);
    else while (lanes < items && lanes < 32u) lanes <<= 1;
    [enc setComputePipelineState:p];
    [enc setBuffer:w->buf offset:w->off atIndex:0];
    [enc setBytes:&w->cols length:sizeof(w->cols) atIndex:1];
    [enc setBuffer:x offset:xoff atIndex:2]; [enc setBuffer:out offset:ooff atIndex:3];
    [enc setBytes:&w->rows length:sizeof(w->rows) atIndex:4];
    [enc setBytes:&lanes length:sizeof(lanes) atIndex:5];
    if (w->type == 16u) [enc setBuffer:e->grid offset:0 atIndex:6];
    if (rl_iq3_supported(w->type)) [enc setBytes:&w->type length:sizeof(w->type) atIndex:7];
    [enc setBuffer:x offset:xoff + xs atIndex:8]; [enc setBuffer:out offset:ooff + os atIndex:9];
    if (k) { [enc setBuffer:x offset:xoff + 2u * xs atIndex:10]; [enc setBuffer:out offset:ooff + 2u * os atIndex:11]; }
    const NSUInteger threads = (((NSUInteger)w->rows * lanes) + 31u) & ~(NSUInteger)31u;
    [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    g->n_disp++;
}

static int q4m_gemm(Q4Metal *g, const mweight *w, int k, id<MTLBuffer> x, NSUInteger xoff, id<MTLBuffer> out, NSUInteger ooff, uint32_t ntok) {
    if (!g->gemm || ntok < g->gemm_min || w->cols % 8u || (k && !g->p_dq[k]) || (!k && w->off % 16u) || xoff % 16u || ooff % 16u) return 0;
    const NSUInteger floats = (NSUInteger)w->rows * w->cols;
    if (k && g->wdq.length < floats * 4u) {
        g->wdq = [g->eng->dev newBufferWithLength:floats * 4u options:MTLResourceStorageModePrivate];
        if (!g->wdq) return 0;
    }
    NSArray *key = @[@(w->rows), @(w->cols), @(ntok)];
    MPSMatrixMultiplication *mm = g->mps_gemm[key];
    if (!mm) {
        mm = [[MPSMatrixMultiplication alloc] initWithDevice:g->eng->dev transposeLeft:NO transposeRight:YES resultRows:ntok
                                               resultColumns:w->rows interiorColumns:w->cols alpha:1.0 beta:0.0];
        if (!mm) return 0;
        g->mps_gemm[key] = mm;
    }
    id<MTLComputeCommandEncoder> enc = g->enc;
    if (k) {
        [enc setComputePipelineState:g->p_dq[k]];
        [enc setBuffer:w->buf offset:w->off atIndex:0];
        [enc setBytes:&w->cols length:4 atIndex:1];
        [enc setBuffer:g->wdq offset:0 atIndex:2];
        [enc setBytes:&w->rows length:4 atIndex:3];
        if (w->type == 16u) [enc setBuffer:g->eng->grid offset:0 atIndex:4];
        if (k == 6) {   /* one thread per 8-value group */
            [enc setBytes:&w->type length:4 atIndex:5];
            [enc dispatchThreads:MTLSizeMake(w->cols / 8u, w->rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        } else {
            const NSUInteger blocks = w->cols / (w->type == 8u ? 32u : 256u), tgx = blocks < 32u ? blocks : 32u;
            [enc dispatchThreads:MTLSizeMake(blocks, w->rows, 1) threadsPerThreadgroup:MTLSizeMake(tgx, 256u / tgx, 1)];
        }
    }
    [enc endEncoding];
    MPSMatrix *mw = [[MPSMatrix alloc] initWithBuffer:k ? g->wdq : w->buf offset:k ? 0u : w->off descriptor:[MPSMatrixDescriptor
        matrixDescriptorWithRows:w->rows columns:w->cols rowBytes:(NSUInteger)w->cols * 4u dataType:MPSDataTypeFloat32]];
    MPSMatrix *mx = [[MPSMatrix alloc] initWithBuffer:x offset:xoff descriptor:[MPSMatrixDescriptor
        matrixDescriptorWithRows:ntok columns:w->cols rowBytes:(NSUInteger)w->cols * 4u dataType:MPSDataTypeFloat32]];
    MPSMatrix *mo = [[MPSMatrix alloc] initWithBuffer:out offset:ooff descriptor:[MPSMatrixDescriptor
        matrixDescriptorWithRows:ntok columns:w->rows rowBytes:(NSUInteger)w->rows * 4u dataType:MPSDataTypeFloat32]];
    [mm encodeToCommandBuffer:g->cb leftMatrix:mx rightMatrix:mw resultMatrix:mo];
    g->enc = q4m_encoder(g, g->cb);
    g->n_disp += 2u;
    return 1;
}

static void q4m_mm(Q4Metal *g, const mweight *w, id<MTLBuffer> x, NSUInteger xoff, id<MTLBuffer> out, NSUInteger ooff, uint32_t ntok) {
    if (ntok == 1u) { q4m_rows(g, w, x, xoff, out, ooff); return; }
    if (g->vrows && ntok == g->vrows) { q4m_rowsv(g, w, x, xoff, out, ooff, ntok); return; }
    q4m_gemv_mark(g, w, 1, ntok);
    const int k = w->type == 0u ? 0 : w->type == 8u ? 1 : w->type == 12u ? 2 : w->type == 13u ? 3 : w->type == 14u ? 4 : w->type == 16u ? 5 : 6;
    if (q4m_gemm(g, w, k, x, xoff, out, ooff, ntok)) { q4m_gemv_mark(g, w, 0, ntok); return; }
    const uint32_t lanes = lanes_for(w->type, w->cols);
    id<MTLComputeCommandEncoder> enc = g->enc;
    [enc setComputePipelineState:g->p_rowsb[k]];
    [enc setBuffer:w->buf offset:w->off atIndex:0];
    [enc setBytes:&w->cols length:sizeof(w->cols) atIndex:1];
    [enc setBuffer:x offset:xoff atIndex:2];
    [enc setBuffer:out offset:ooff atIndex:3];
    [enc setBytes:&w->rows length:sizeof(w->rows) atIndex:4];
    [enc setBytes:&lanes length:sizeof(lanes) atIndex:5];
    [enc setBytes:&ntok length:sizeof(ntok) atIndex:6];
    if (w->type == 16u) [enc setBuffer:g->eng->grid offset:0 atIndex:7];
    if (rl_iq3_supported(w->type)) [enc setBytes:&w->type length:sizeof(w->type) atIndex:8];
    const NSUInteger threads = (((NSUInteger)w->rows * lanes) + 31u) & ~(NSUInteger)31u;
    [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    g->n_disp++;
    q4m_gemv_mark(g, w, 0, ntok);
}

static void q4m_rms(Q4Metal *g, id<MTLBuffer> x, NSUInteger xoff, id<MTLBuffer> w, id<MTLBuffer> y, q4_rms_p p) {
    id<MTLComputeCommandEncoder> enc = g->enc;
    [enc setComputePipelineState:g->p_rms];
    [enc setBuffer:x offset:xoff atIndex:0]; [enc setBuffer:w offset:0 atIndex:1]; [enc setBuffer:y offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)p.groups * 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    g->n_disp++;
}

/* read of the streams of ntok tokens (g->res from byte offset roff): mixed [ntok][hidden]; the write weights go to
 * g->inject when the matrix carries them */
static void q4m_hc_read(Q4Metal *g, const rl_qwen4_info *in, id<MTLBuffer> gamma, const mweight *di, const mweight *up,
                        id<MTLBuffer> mixed, NSUInteger roff, uint32_t ntok) {
    const uint32_t H = in->hidden, hc = in->hc, rank = in->hc_rank;
    q4m_rms(g, g->res, roff, gamma, g->xn, (q4_rms_p){ H, ntok * hc, H, H, H, 0u, in->rms_eps, hc, hc * H });
    q4m_mm(g, di, g->xn, 0, g->lo, 0, ntok);
    id<MTLComputeCommandEncoder> enc = g->enc;
    [enc setBuffer:g->lo offset:0 atIndex:0]; [enc setBuffer:g->inject offset:0 atIndex:1];
    [enc setBytes:&rank length:4 atIndex:2]; [enc setBytes:&hc length:4 atIndex:3]; [enc setBuffer:g->act offset:0 atIndex:4];
    [enc setBytes:&di->rows length:4 atIndex:5];
    q4m_1d(g, g->p_hc_lo, (NSUInteger)di->rows * ntok);
    q4m_mm(g, up, g->act, 0, g->gate, 0, ntok);
    enc = g->enc;
    [enc setBuffer:g->xn offset:0 atIndex:0]; [enc setBuffer:g->gate offset:0 atIndex:1]; [enc setBuffer:mixed offset:0 atIndex:2];
    [enc setBytes:&H length:4 atIndex:3]; [enc setBytes:&hc length:4 atIndex:4];
    q4m_1d(g, g->p_hc_mix, (NSUInteger)H * ntok);
}

static void q4m_hc_write(Q4Metal *g, const rl_qwen4_info *in, id<MTLBuffer> a, id<MTLBuffer> b, uint32_t ntok) {
    const uint32_t H = in->hidden, hc = in->hc, use_b = b ? 1u : 0u;
    id<MTLComputeCommandEncoder> enc = g->enc;
    [enc setBuffer:g->res offset:0 atIndex:0]; [enc setBuffer:g->inject offset:0 atIndex:1]; [enc setBuffer:a offset:0 atIndex:2];
    [enc setBuffer:b ? b : a offset:0 atIndex:3]; [enc setBuffer:g->scalar offset:0 atIndex:4];
    [enc setBytes:&H length:4 atIndex:5]; [enc setBytes:&use_b length:4 atIndex:6]; [enc setBytes:&hc length:4 atIndex:7];
    q4m_1d(g, g->p_hc_write, (NSUInteger)H * hc * ntok);
}

static void q4m_deltanet(Q4Metal *g, const rl_qwen4_info *in, const q4m_layer *t, uint32_t ntok) {
    const uint32_t S = in->d_state, nk = in->n_k_heads, nv = in->n_v_heads, key_dim = S * nk, value_dim = S * nv, channels = 2u * key_dim + value_dim;
    const q4_dn_p p = { S, nk, nv, in->d_conv, in->rms_eps, 1.0f / sqrtf((float)S), ntok, g->vrows ? g->vrows - 1u : 0u };
    q4m_mm(g, &t->qkvz, g->mixed, 0, g->qkvz, 0, ntok);
    q4m_mm(g, &t->ba, g->mixed, 0, g->ba, 0, ntok);
    id<MTLComputeCommandEncoder> enc = g->enc;
    [enc setBuffer:g->qkvz offset:0 atIndex:0]; [enc setBuffer:t->conv offset:0 atIndex:1]; [enc setBuffer:t->conv_state offset:0 atIndex:2];
    [enc setBuffer:g->cs offset:0 atIndex:3]; [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc setBuffer:g->vrows ? t->conv_snap : t->conv_state offset:0 atIndex:5];   /* the MTP verify's snapshots (else never written) */
    [enc setBuffer:g->vrows == 3u ? t->conv_snap2 : t->conv_state offset:0 atIndex:6];
    q4m_1d(g, g->p_dn_conv, channels);   /* each channel steps through the chunk */
    q4m_rms(g, g->cs, 0, g->cs, g->cs, (q4_rms_p){ S, ntok * 2u * nk, S, S, 0u, 1u, in->rms_eps, 2u * nk, channels });   /* q and k per key head */
    [enc setBuffer:g->cs offset:0 atIndex:0]; [enc setBuffer:g->ba offset:0 atIndex:1]; [enc setBuffer:t->dt offset:0 atIndex:2];
    [enc setBuffer:t->a offset:0 atIndex:3]; [enc setBuffer:t->rec_state offset:0 atIndex:4]; [enc setBuffer:g->core offset:0 atIndex:5];
    [enc setBytes:&p length:sizeof(p) atIndex:6]; [enc setBuffer:g->vrows ? t->rec_snap : t->rec_state offset:0 atIndex:7];
    [enc setBuffer:g->vrows == 3u ? t->rec_snap2 : t->rec_state offset:0 atIndex:8];
    /* each state row steps through the chunk: a SIMD group per row, 4 rows per threadgroup (else one thread per row) */
    if (g->state_sg) {   /* 2: 4 rows per SIMD group, 16 per threadgroup */
        const int r4 = g->state_sg == 2;
        [enc setComputePipelineState:r4 ? g->p_dn_state_r4 : g->p_dn_state_sg];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nv * S / (r4 ? 16u : 4u), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        g->n_disp++;
        g->stats.dn_r4 += (uint64_t)r4;
    } else q4m_1d(g, g->p_dn_state, (NSUInteger)nv * S);
    [enc setBuffer:g->core offset:0 atIndex:0]; [enc setBuffer:t->ssm_norm offset:0 atIndex:1];
    [enc setBuffer:g->qkvz offset:(NSUInteger)channels * 4u atIndex:2]; [enc setBytes:&p length:sizeof(p) atIndex:3];
    q4m_1d(g, g->p_dn_tail, (NSUInteger)nv * ntok);
    q4m_mm(g, &t->ssm_out, g->core, 0, g->branch, 0, ntok);
}

static q4_at_p q4m_at_params(Q4Metal *g, const rl_qwen4_info *in, uint32_t n_cells, uint32_t n_vis, uint32_t pos0) {
    const q4_at_p p = { in->head_dim, in->n_head, in->n_head_kv, in->rope_dims, in->n_head_kv * in->head_dim, n_cells, g->max_cells,
                        in->idx_heads, in->idx_dim, in->kpool, n_vis, in->rms_eps, (float)(1.0 / sqrt((double)in->head_dim)),
                        (float)(1.0 / sqrt((double)in->idx_dim)), pos0 };
    return p;
}

/* the indexer's keys of the chunk (positions p0 ...), the pooled keys of the blocks it finishes and, with `score`, the
 * score of every block finished at each token's position (read by the CPU, which chooses the blocks) */
static void q4m_indexer(Q4Metal *g, const rl_qwen4_info *in, const q4m_layer *t, uint32_t p0, uint32_t ntok, int score) {
    const uint32_t Dx = in->idx_dim, kpool = in->kpool, nf0 = p0 / kpool, nf1 = (p0 + ntok) / kpool;
    const q4_at_p p = q4m_at_params(g, in, 0u, nf1, p0);
    q4m_mm(g, &t->idx_k, g->mixed, 0, t->idx_raw, (NSUInteger)p0 * Dx * 4u, ntok);
    id<MTLComputeCommandEncoder> enc = g->enc;
    if (nf1 > nf0) {
        [enc setBuffer:t->idx_raw offset:(NSUInteger)nf0 * kpool * Dx * 4u atIndex:0]; [enc setBuffer:t->idx_k_norm offset:0 atIndex:1];
        [enc setBuffer:g->pool_rope offset:0 atIndex:2];   /* each block's first position */
        [enc setBuffer:t->idx_pool offset:(NSUInteger)nf0 * Dx * 4u atIndex:3]; [enc setBuffer:g->idx_mean offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        q4m_1d(g, g->p_idx_pool, nf1 - nf0);
    }
    if (!score) return;
    q4m_mm(g, &t->idx_q, g->mixed, 0, g->qi, 0, ntok);
    enc = g->enc;
    [enc setBuffer:g->qi offset:0 atIndex:0]; [enc setBuffer:t->idx_q_norm offset:0 atIndex:1]; [enc setBuffer:g->rope offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    q4m_1d(g, g->p_idx_qprep, (NSUInteger)in->idx_heads * ntok);
    [enc setBuffer:g->qi offset:0 atIndex:0]; [enc setBuffer:t->idx_pool offset:0 atIndex:1]; [enc setBuffer:g->blk_score offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    if (ntok == 1u || g->vrows) {
        if (!g->idx_m1) { q4m_1d(g, g->p_idx_score, (NSUInteger)nf1 * ntok); return; }
        /* One token by 32 blocks per SIMD group. Reads: 8 query rows from the token's first (at most 7 past the chunk's
         * last, g->qi has 32 spare rows) and pooled keys below nf1 rounded up to 32 (t->idx_pool has 33 spare rows).
         * Writes: only b < (p0 + t + 1) / kpool <= nf1 of the token's row. */
        [enc setComputePipelineState:g->p_idx_score_m1];
        [enc dispatchThreadgroups:MTLSizeMake((nf1 + 31u) / 32u, ntok, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        g->n_disp++;
        g->stats.idx_m1++;
        return;
    }
    if (!g->idx_mm) { q4m_1d(g, g->p_idx_score, (NSUInteger)nf1 * ntok); return; }
    /* Whole tiles of 32 query rows by 32 blocks. Reads: query rows below ntok * idx_heads rounded up to 32, at most 31 past
     * the chunk (g->qi has 32 rows more than its tokens need), and pooled keys below nf1 rounded up to 32, at most 31 past
     * the last block (nf1 <= context / kpool, t->idx_pool has 33 rows more than that). Writes: only t < ntok and
     * b < (p0 + t + 1) / kpool <= nf1, the row stride, so inside the ntok * nf1 scores of g->blk_score. */
    const uint32_t tt = 32u / in->idx_heads;
    [enc setComputePipelineState:g->p_idx_score_mm];
    [enc setBytes:&ntok length:sizeof(ntok) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((nf1 + 31u) / 32u, (ntok + tt - 1u) / tt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    g->n_disp++;
    g->stats.idx_mm++;
}

/* stage 6: the kept blocks of the chunk's tokens past the indexer's top-k, chosen on the GPU (q4_blk_select) from the
 * scores q4m_indexer wrote, into their rows of g->cells (the counts are the host's: n_top blocks and the unfinished
 * block's positions) and of g->sel_dev at attention layer `att` */
static void q4m_select(Q4Metal *g, const rl_qwen4_info *in, uint32_t att, uint32_t p0, uint32_t ntok) {
    const uint32_t n_top = in->idx_top_k / in->kpool;
    const q4_sel_p p = { p0, in->kpool, n_top, (p0 + ntok) / in->kpool, g->max_cells };
    const NSUInteger tg = MIN((NSUInteger)1024u, g->p_blk_select.maxTotalThreadsPerThreadgroup) & ~(NSUInteger)31u;
    id<MTLComputeCommandEncoder> enc = g->enc;
    [enc setComputePipelineState:g->p_blk_select];
    [enc setBuffer:g->blk_score offset:0 atIndex:0]; [enc setBuffer:g->cells offset:0 atIndex:1];
    [enc setBuffer:g->sel_dev offset:(NSUInteger)att * g->scratch_tokens * n_top * 4u atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(ntok, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    g->n_disp++;
}

/* one token (row `row` of the chunk's scratch) over the n_cells positions of its row of g->cells: the naive kernels with
 * ntok 1, so a step and a row of the MTP verify compute it alike */
static void q4m_attn_cells(Q4Metal *g, const rl_qwen4_info *in, const q4m_layer *t, uint32_t n_cells, uint32_t row) {
    const uint32_t D = in->head_dim, nq = in->n_head;
    const q4_at_p p = q4m_at_params(g, in, n_cells, 0u, 0u);
    const NSUInteger qo = (NSUInteger)row * nq * D * 4u, co = (NSUInteger)row * g->max_cells * 4u, so = (NSUInteger)row * nq * g->max_cells * 4u;
    id<MTLComputeCommandEncoder> enc = g->enc;
    if (g->attn_gather) {   /* split-K over the cells (the engine's block sizes), then the engine's merge with the gate */
        const uint32_t nkv = in->n_head_kv, seq_len = n_cells;
        const int grouped = D == 256u && nq % nkv == 0u && nq / nkv <= 8u;
        const uint32_t blk = grouped ? rl_attn_auto_blk(seq_len) : 256u, nblocks = (seq_len + blk - 1u) / blk;
        [enc setComputePipelineState:grouped ? g->p_attn_gsplit_g : g->p_attn_gsplit];
        [enc setBuffer:g->query offset:qo atIndex:0]; [enc setBuffer:t->kcache offset:0 atIndex:1]; [enc setBuffer:t->vcache offset:0 atIndex:2];
        [enc setBuffer:g->attn_ml offset:0 atIndex:3]; [enc setBuffer:g->attn_acc offset:0 atIndex:4];
        [enc setBytes:&D length:4 atIndex:5]; [enc setBytes:&nq length:4 atIndex:6]; [enc setBytes:&nkv length:4 atIndex:7]; [enc setBytes:&seq_len length:4 atIndex:8];
        [enc setBytes:&blk length:4 atIndex:9]; [enc setBuffer:g->cells offset:co atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(nblocks, grouped ? nkv : nq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:g->p_attn_merge];
        [enc setBuffer:g->attn_ml offset:0 atIndex:0]; [enc setBuffer:g->attn_acc offset:0 atIndex:1];
        [enc setBuffer:g->agate offset:qo atIndex:2]; [enc setBuffer:g->gated offset:qo atIndex:3];
        [enc setBytes:&D length:4 atIndex:4]; [enc setBytes:&seq_len length:4 atIndex:5]; [enc setBytes:&blk length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(nq, 1, 1) threadsPerThreadgroup:MTLSizeMake(D, 1, 1)];
        g->n_disp += 2u;
        return;
    }
    [enc setBuffer:g->query offset:qo atIndex:0]; [enc setBuffer:t->kcache offset:0 atIndex:1]; [enc setBuffer:g->cells offset:co atIndex:2];
    [enc setBuffer:g->att_sc offset:so atIndex:3]; [enc setBytes:&p length:sizeof(p) atIndex:4]; [enc setBuffer:g->ncells offset:(NSUInteger)row * 4u atIndex:5];
    q4m_1d(g, g->p_attn_score, (NSUInteger)nq * n_cells);
    [enc setBuffer:g->att_sc offset:so atIndex:0]; [enc setBytes:&p length:sizeof(p) atIndex:1]; [enc setBuffer:g->ncells offset:(NSUInteger)row * 4u atIndex:2];
    q4m_1d(g, g->p_attn_soft, nq);
    [enc setBuffer:g->att_sc offset:so atIndex:0]; [enc setBuffer:t->vcache offset:0 atIndex:1]; [enc setBuffer:g->cells offset:co atIndex:2];
    [enc setBuffer:g->qfull offset:2u * qo atIndex:3]; [enc setBuffer:g->gated offset:qo atIndex:4]; [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc setBuffer:g->ncells offset:(NSUInteger)row * 4u atIndex:6];
    q4m_1d(g, g->p_attn_out, (NSUInteger)nq * D);
}

/* half K/V: the chunk's float32 K and V (g->kv_k, g->kv_v) rounded into the caches at byte `at` */
static void q4m_kv_store(Q4Metal *g, const q4m_layer *t, NSUInteger at, NSUInteger values) {
    id<MTLComputeCommandEncoder> enc = g->enc;
    [enc setBuffer:g->kv_k offset:0 atIndex:0]; [enc setBuffer:g->kv_v offset:0 atIndex:1];
    [enc setBuffer:t->kcache offset:at atIndex:2]; [enc setBuffer:t->vcache offset:at atIndex:3];
    q4m_1d(g, g->p_kv_store, values);
}

/* attention of each token over the positions listed in its row of g->cells (g->ncells of them, written by the CPU
 * before this is committed); n_cells: the score threads per (token, head), the count itself for one token */
static void q4m_attention(Q4Metal *g, const rl_qwen4_info *in, const q4m_layer *t, uint32_t p0, uint32_t n_cells, uint32_t ntok) {
    const uint32_t D = in->head_dim, nq = in->n_head, nkv = in->n_head_kv, kvw = nkv * D;
    const q4_at_p p = q4m_at_params(g, in, n_cells, 0u, p0);
    const NSUInteger at = (NSUInteger)p0 * kvw * g->kv_elem;
    const int half = g->kv_elem == 2u;
    q4m_mm(g, &t->q, g->mixed, 0, g->qfull, 0, ntok);
    q4m_mm(g, &t->k, g->mixed, 0, g->kraw, 0, ntok);
    q4m_mm(g, &t->v, g->mixed, 0, half ? g->kv_v : t->vcache, half ? 0u : at, ntok);
    id<MTLComputeCommandEncoder> enc = g->enc;
    [enc setBuffer:g->qfull offset:0 atIndex:0]; [enc setBuffer:g->kraw offset:0 atIndex:1]; [enc setBuffer:t->q_norm offset:0 atIndex:2];
    [enc setBuffer:t->k_norm offset:0 atIndex:3]; [enc setBuffer:g->rope offset:0 atIndex:4]; [enc setBuffer:g->query offset:0 atIndex:5];
    [enc setBuffer:half ? g->kv_k : t->kcache offset:half ? 0u : at atIndex:6]; [enc setBytes:&p length:sizeof(p) atIndex:7]; [enc setBuffer:g->agate offset:0 atIndex:8];
    q4m_1d(g, g->p_attn_prep, (NSUInteger)(nq + nkv) * ntok);
    if (half) q4m_kv_store(g, t, at, (NSUInteger)kvw * ntok);
    if (ntok == 1u && n_cells == p0 + 1u && g->attn_engine) {
        /* one token over every position 0..p0: the engine's decode attention, as emit_attention_mid dispatches it (one
         * threadgroup per head up to 256 positions; above, split-K over blocks per KV head, then the per-head merge) */
        const uint32_t seq_len = n_cells;
        if (seq_len > 256u) {
            const int grouped = D == 256u && nq % nkv == 0u && nq / nkv <= 8u;
            const uint32_t blk = grouped ? rl_attn_auto_blk(seq_len) : 256u, nblocks = (seq_len + blk - 1u) / blk;
            [enc setComputePipelineState:grouped ? g->p_attn_split_g : g->p_attn_split];
            [enc setBuffer:g->query offset:0 atIndex:0]; [enc setBuffer:t->kcache offset:0 atIndex:1]; [enc setBuffer:t->vcache offset:0 atIndex:2];
            [enc setBuffer:g->attn_ml offset:0 atIndex:3]; [enc setBuffer:g->attn_acc offset:0 atIndex:4];
            [enc setBytes:&D length:4 atIndex:5]; [enc setBytes:&nq length:4 atIndex:6]; [enc setBytes:&nkv length:4 atIndex:7]; [enc setBytes:&seq_len length:4 atIndex:8];
            [enc setBytes:&blk length:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(nblocks, grouped ? nkv : nq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:g->p_attn_merge];
            [enc setBuffer:g->attn_ml offset:0 atIndex:0]; [enc setBuffer:g->attn_acc offset:0 atIndex:1];
            [enc setBuffer:g->agate offset:0 atIndex:2]; [enc setBuffer:g->gated offset:0 atIndex:3];
            [enc setBytes:&D length:4 atIndex:4]; [enc setBytes:&seq_len length:4 atIndex:5]; [enc setBytes:&blk length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(nq, 1, 1) threadsPerThreadgroup:MTLSizeMake(D, 1, 1)];
            g->n_disp += 2u;
        } else {
            [enc setComputePipelineState:g->p_attn_gqa];
            [enc setBuffer:g->query offset:0 atIndex:0]; [enc setBuffer:t->kcache offset:0 atIndex:1]; [enc setBuffer:t->vcache offset:0 atIndex:2];
            [enc setBuffer:g->agate offset:0 atIndex:3]; [enc setBuffer:g->gated offset:0 atIndex:4];
            [enc setBytes:&D length:4 atIndex:5]; [enc setBytes:&nq length:4 atIndex:6]; [enc setBytes:&nkv length:4 atIndex:7]; [enc setBytes:&seq_len length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(nq, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            g->n_disp++;
        }
        q4m_mm(g, &t->o, g->gated, 0, g->branch, 0, ntok);
        return;
    }
    if (g->vrows && ntok == g->vrows) {
        /* the MTP verify: each row as its own decode step attends (the engine's decode attention, row r over 0..p0 + r) */
        for (uint32_t r = 0; r < ntok; ++r) {
            const uint32_t seq_len = p0 + 1u + r;
            const NSUInteger qo = (NSUInteger)r * nq * D * 4u;
            if (seq_len / in->kpool > in->idx_top_k / in->kpool) {   /* past the top-k: its kept cells (stage 6) */
                q4m_attn_cells(g, in, t, ((const uint32_t *)g->ncells.contents)[r], r);
                continue;
            }
            if (seq_len > 256u) {
                const int grouped = D == 256u && nq % nkv == 0u && nq / nkv <= 8u;
                const uint32_t blk = grouped ? rl_attn_auto_blk(seq_len) : 256u, nblocks = (seq_len + blk - 1u) / blk;
                [enc setComputePipelineState:grouped ? g->p_attn_split_g : g->p_attn_split];
                [enc setBuffer:g->query offset:qo atIndex:0]; [enc setBuffer:t->kcache offset:0 atIndex:1]; [enc setBuffer:t->vcache offset:0 atIndex:2];
                [enc setBuffer:g->attn_ml offset:0 atIndex:3]; [enc setBuffer:g->attn_acc offset:0 atIndex:4];
                [enc setBytes:&D length:4 atIndex:5]; [enc setBytes:&nq length:4 atIndex:6]; [enc setBytes:&nkv length:4 atIndex:7]; [enc setBytes:&seq_len length:4 atIndex:8];
                [enc setBytes:&blk length:4 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(nblocks, grouped ? nkv : nq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:g->p_attn_merge];
                [enc setBuffer:g->attn_ml offset:0 atIndex:0]; [enc setBuffer:g->attn_acc offset:0 atIndex:1];
                [enc setBuffer:g->agate offset:qo atIndex:2]; [enc setBuffer:g->gated offset:qo atIndex:3];
                [enc setBytes:&D length:4 atIndex:4]; [enc setBytes:&seq_len length:4 atIndex:5]; [enc setBytes:&blk length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(nq, 1, 1) threadsPerThreadgroup:MTLSizeMake(D, 1, 1)];
                g->n_disp += 2u;
            } else {
                [enc setComputePipelineState:g->p_attn_gqa];
                [enc setBuffer:g->query offset:qo atIndex:0]; [enc setBuffer:t->kcache offset:0 atIndex:1]; [enc setBuffer:t->vcache offset:0 atIndex:2];
                [enc setBuffer:g->agate offset:qo atIndex:3]; [enc setBuffer:g->gated offset:qo atIndex:4];
                [enc setBytes:&D length:4 atIndex:5]; [enc setBytes:&nq length:4 atIndex:6]; [enc setBytes:&nkv length:4 atIndex:7]; [enc setBytes:&seq_len length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(nq, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                g->n_disp++;
            }
        }
        q4m_mm(g, &t->o, g->gated, 0, g->branch, 0, ntok);
        return;
    }
    /* the chunk's first nd tokens attend every position 0..own ((pos + 1) / kpool <= top-k blocks): the whole chunk, or
     * (dev87) the part of a chunk that crosses that position before it, when the rest has the split-K path below */
    const uint32_t gb_blk = 256u, gb_nbmax = (g->max_cells + gb_blk - 1u) / gb_blk;
    const uint32_t gb_room = g->attn_blocks / gb_nbmax;   /* tokens whose partials fit attn_ml / attn_acc */
    const uint32_t dense_end = (in->idx_top_k / in->kpool + 1u) * in->kpool - 1u;
    uint32_t nd = ntok > 1u && g->attn_fa && p0 < dense_end ? (ntok < dense_end - p0 ? ntok : dense_end - p0) : 0u;
    if (nd < ntok && !(g->attn_split && gb_room >= 1u)) nd = 0u;
    if (nd) {
        /* tokens that all attend every position 0..own: the Qwen3-Next prefill's tiled attention (dev65's
         * attn_fa_b2, 16 tokens x a query head per threadgroup, key blocks of 32) on the same K/V and gate layout */
        [enc setComputePipelineState:g->p_attn_fa2];
        [enc setBuffer:g->query offset:0 atIndex:0]; [enc setBuffer:t->kcache offset:0 atIndex:1]; [enc setBuffer:t->vcache offset:0 atIndex:2];
        [enc setBuffer:g->agate offset:0 atIndex:3]; [enc setBuffer:g->gated offset:0 atIndex:4];
        [enc setBytes:&D length:4 atIndex:5]; [enc setBytes:&nq length:4 atIndex:6]; [enc setBytes:&nkv length:4 atIndex:7];
        [enc setBytes:&p0 length:4 atIndex:8]; [enc setBytes:&nd length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(nq, (nd + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        g->n_disp++;
        if (nd == ntok) {
            q4m_mm(g, &t->o, g->gated, 0, g->branch, 0, ntok);
            return;
        }
        g->stats.attn_split++;
    }
    /* past the indexer's top-k: split-K over the cell rows (q4_attn_gsplit[_g] for a decode step, q4_attn_gsplit_gb
     * for a prefill chunk); the naive kernels below (a thread per score, one per output value; 1.2 ms per layer for one
     * token at 2052 kept positions on the M4 Max) for RL_QWEN4_ATTN_GATHER=0 / RL_QWEN4_PREFILL_GATHER=0 and shapes
     * the split-K kernels do not take */
    if (ntok == 1u) {   /* a decode step past the top-k: as a row of the MTP verify computes it */
        q4m_attn_cells(g, in, t, n_cells, 0u);
        q4m_mm(g, &t->o, g->gated, 0, g->branch, 0, ntok);
        return;
    }
    if (g->prefill_gather && gb_room >= 1u) {   /* split-K over each token's cell row, gb_room tokens per dispatch */
        const uint32_t blk = gb_blk, nbmax = gb_nbmax, mc = g->max_cells, T = gb_room;
        for (uint32_t z0 = nd; z0 < ntok; z0 += T) {
            const uint32_t nz = ntok - z0 < T ? ntok - z0 : T;
            const NSUInteger qo = (NSUInteger)z0 * nq * D * 4u;
            [enc setComputePipelineState:g->p_attn_gsplit_gb];
            [enc setBuffer:g->query offset:qo atIndex:0]; [enc setBuffer:t->kcache offset:0 atIndex:1]; [enc setBuffer:t->vcache offset:0 atIndex:2];
            [enc setBuffer:g->attn_ml offset:0 atIndex:3]; [enc setBuffer:g->attn_acc offset:0 atIndex:4];
            [enc setBytes:&D length:4 atIndex:5]; [enc setBytes:&nq length:4 atIndex:6]; [enc setBytes:&nkv length:4 atIndex:7]; [enc setBytes:&mc length:4 atIndex:8];
            [enc setBytes:&blk length:4 atIndex:9]; [enc setBuffer:g->cells offset:(NSUInteger)z0 * mc * 4u atIndex:10];
            [enc setBuffer:g->ncells offset:(NSUInteger)z0 * 4u atIndex:11]; [enc setBytes:&nbmax length:4 atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(nbmax, nkv, nz) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:g->p_attn_gmerge];
            [enc setBuffer:g->attn_ml offset:0 atIndex:0]; [enc setBuffer:g->attn_acc offset:0 atIndex:1];
            [enc setBuffer:g->agate offset:qo atIndex:2]; [enc setBuffer:g->gated offset:qo atIndex:3];
            [enc setBytes:&D length:4 atIndex:4]; [enc setBytes:&nq length:4 atIndex:5]; [enc setBytes:&blk length:4 atIndex:6];
            [enc setBuffer:g->ncells offset:(NSUInteger)z0 * 4u atIndex:7]; [enc setBytes:&nbmax length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(nq, nz, 1) threadsPerThreadgroup:MTLSizeMake(D, 1, 1)];
            g->n_disp += 2u;
        }
        q4m_mm(g, &t->o, g->gated, 0, g->branch, 0, ntok);
        return;
    }
    [enc setBuffer:g->query offset:0 atIndex:0]; [enc setBuffer:t->kcache offset:0 atIndex:1]; [enc setBuffer:g->cells offset:0 atIndex:2];
    [enc setBuffer:g->att_sc offset:0 atIndex:3]; [enc setBytes:&p length:sizeof(p) atIndex:4]; [enc setBuffer:g->ncells offset:0 atIndex:5];
    q4m_1d(g, g->p_attn_score, (NSUInteger)nq * n_cells * ntok);
    [enc setBuffer:g->att_sc offset:0 atIndex:0]; [enc setBytes:&p length:sizeof(p) atIndex:1]; [enc setBuffer:g->ncells offset:0 atIndex:2];
    q4m_1d(g, g->p_attn_soft, (NSUInteger)nq * ntok);
    [enc setBuffer:g->att_sc offset:0 atIndex:0]; [enc setBuffer:t->vcache offset:0 atIndex:1]; [enc setBuffer:g->cells offset:0 atIndex:2];
    [enc setBuffer:g->qfull offset:0 atIndex:3]; [enc setBuffer:g->gated offset:0 atIndex:4]; [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc setBuffer:g->ncells offset:0 atIndex:6];
    q4m_1d(g, g->p_attn_out, (NSUInteger)nq * D * ntok);
    q4m_mm(g, &t->o, g->gated, 0, g->branch, 0, ntok);
}

/* dev87: what one MTP block step leaves behind, from its input g->mixed: the indexer key (and the block it finishes), K and V */
static void q4m_mtp_kv(Q4Metal *g, const rl_qwen4_info *in, const q4m_layer *t, uint32_t p0) {
    const q4_at_p p = q4m_at_params(g, in, 0u, 0u, p0);
    const NSUInteger at = (NSUInteger)p0 * in->n_head_kv * in->head_dim * g->kv_elem;
    const int half = g->kv_elem == 2u;
    q4m_indexer(g, in, t, p0, 1u, 0);
    q4m_rows(g, &t->k, g->mixed, 0, g->kraw, 0);
    q4m_rows(g, &t->v, g->mixed, 0, half ? g->kv_v : t->vcache, half ? 0u : at);
    id<MTLComputeCommandEncoder> enc = g->enc;   /* the kernel's query rows read and write scratch only */
    [enc setBuffer:g->qfull offset:0 atIndex:0]; [enc setBuffer:g->kraw offset:0 atIndex:1]; [enc setBuffer:t->q_norm offset:0 atIndex:2];
    [enc setBuffer:t->k_norm offset:0 atIndex:3]; [enc setBuffer:g->rope offset:0 atIndex:4]; [enc setBuffer:g->query offset:0 atIndex:5];
    [enc setBuffer:half ? g->kv_k : t->kcache offset:half ? 0u : at atIndex:6]; [enc setBytes:&p length:sizeof(p) atIndex:7]; [enc setBuffer:g->agate offset:0 atIndex:8];
    q4m_1d(g, g->p_attn_prep, (NSUInteger)in->n_head + in->n_head_kv);
    if (half) q4m_kv_store(g, t, at, (NSUInteger)in->n_head_kv * in->head_dim);
}

/* router logits and the shared expert of the FFN input g->mixed */
static void q4m_ffn_pre(Q4Metal *g, const rl_qwen4_info *in, const q4m_layer *t, uint32_t ntok) {
    if (ntok == 1u && g->ffn_fuse && t->router.type == 0u && t->sh_gate_inp.type == 0u && t->sh_gate_inp.rows == 1u &&
        t->router.cols == t->sh_gate_inp.cols && t->router.cols % 8u == 0u && t->sh_gate.type == t->sh_up.type &&
        (t->sh_gate.type == 8u || t->sh_gate.type == 0u) && t->sh_gate.cols == t->sh_up.cols && t->sh_gate.rows == t->sh_up.rows &&
        t->sh_gate.cols % (t->sh_gate.type == 8u ? 32u : 8u) == 0u) {
        /* decode: the router and the scalar gate in one q4_rows_wide dispatch, the shared gate, up and SiLU in one q4_sh_gu */
        id<MTLComputeCommandEncoder> enc = g->enc;
        q4m_gemv_mark(g, &t->router, 1, 1u);
        [enc setComputePipelineState:g->p_rows_wide];
        [enc setBuffer:t->router.buf offset:t->router.off atIndex:0]; [enc setBytes:&t->router.cols length:4 atIndex:1];
        [enc setBuffer:g->mixed offset:0 atIndex:2]; [enc setBuffer:g->router_logits offset:0 atIndex:3]; [enc setBytes:&t->router.type length:4 atIndex:4];
        [enc setBuffer:t->sh_gate_inp.buf offset:t->sh_gate_inp.off atIndex:5]; [enc setBuffer:g->scalar offset:0 atIndex:6];
        [enc setBytes:&t->router.rows length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(t->router.rows + 1u, 1, 1) threadsPerThreadgroup:MTLSizeMake(q4m_wide_tg(t->router.cols), 1, 1)];
        g->n_disp++;
        q4m_gemv_mark(g, &t->router, 0, 1u);
        q4m_gemv_mark(g, &t->sh_gate, 1, 1u);
        enc = g->enc;
        [enc setComputePipelineState:g->p_sh_gu];
        [enc setBuffer:t->sh_gate.buf offset:t->sh_gate.off atIndex:0]; [enc setBytes:&t->sh_gate.cols length:4 atIndex:1];
        [enc setBuffer:g->mixed offset:0 atIndex:2]; [enc setBuffer:g->shact offset:0 atIndex:3]; [enc setBytes:&t->sh_gate.type length:4 atIndex:4];
        [enc setBuffer:t->sh_up.buf offset:t->sh_up.off atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(t->sh_gate.rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(q4m_wide_tg(t->sh_gate.cols), 1, 1)];
        g->n_disp++;
        q4m_gemv_mark(g, &t->sh_gate, 0, 1u);
        q4m_mm(g, &t->sh_down, g->shact, 0, g->sh_out, 0, ntok);
        return;
    }
    if (g->vrows && ntok == g->vrows) {   /* the MTP verify (only with the fused decode above): its two dispatches over every row */
        const NSUInteger E4 = (NSUInteger)t->router.rows * 4u, H4 = (NSUInteger)t->router.cols * 4u, F4 = (NSUInteger)t->sh_gate.rows * 4u;
        const int k = ntok == 3u;
        id<MTLComputeCommandEncoder> enc = g->enc;
        [enc setComputePipelineState:g->p_rows_wide2[k]];
        [enc setBuffer:t->router.buf offset:t->router.off atIndex:0]; [enc setBytes:&t->router.cols length:4 atIndex:1];
        [enc setBuffer:g->mixed offset:0 atIndex:2]; [enc setBuffer:g->router_logits offset:0 atIndex:3]; [enc setBytes:&t->router.type length:4 atIndex:4];
        [enc setBuffer:t->sh_gate_inp.buf offset:t->sh_gate_inp.off atIndex:5]; [enc setBuffer:g->scalar offset:0 atIndex:6];
        [enc setBytes:&t->router.rows length:4 atIndex:7];
        [enc setBuffer:g->mixed offset:H4 atIndex:8]; [enc setBuffer:g->router_logits offset:E4 atIndex:9]; [enc setBuffer:g->scalar offset:4 atIndex:10];
        if (k) { [enc setBuffer:g->mixed offset:2u * H4 atIndex:11]; [enc setBuffer:g->router_logits offset:2u * E4 atIndex:12]; [enc setBuffer:g->scalar offset:8 atIndex:13]; }
        [enc dispatchThreadgroups:MTLSizeMake(t->router.rows + 1u, 1, 1) threadsPerThreadgroup:MTLSizeMake(q4m_wide_tg(t->router.cols), 1, 1)];
        [enc setComputePipelineState:g->p_sh_gu2[k]];
        [enc setBuffer:t->sh_gate.buf offset:t->sh_gate.off atIndex:0]; [enc setBytes:&t->sh_gate.cols length:4 atIndex:1];
        [enc setBuffer:g->mixed offset:0 atIndex:2]; [enc setBuffer:g->shact offset:0 atIndex:3]; [enc setBytes:&t->sh_gate.type length:4 atIndex:4];
        [enc setBuffer:t->sh_up.buf offset:t->sh_up.off atIndex:5]; [enc setBuffer:g->mixed offset:H4 atIndex:6]; [enc setBuffer:g->shact offset:F4 atIndex:7];
        if (k) { [enc setBuffer:g->mixed offset:2u * H4 atIndex:8]; [enc setBuffer:g->shact offset:2u * F4 atIndex:9]; }
        [enc dispatchThreadgroups:MTLSizeMake(t->sh_gate.rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(q4m_wide_tg(t->sh_gate.cols), 1, 1)];
        g->n_disp += 2u;
        q4m_mm(g, &t->sh_down, g->shact, 0, g->sh_out, 0, ntok);
        return;
    }
    q4m_mm(g, &t->router, g->mixed, 0, g->router_logits, 0, ntok);
    q4m_mm(g, &t->sh_gate, g->mixed, 0, g->shg, 0, ntok);
    q4m_mm(g, &t->sh_up, g->mixed, 0, g->shu, 0, ntok);
    id<MTLComputeCommandEncoder> enc = g->enc;
    [enc setBuffer:g->shg offset:0 atIndex:0]; [enc setBuffer:g->shu offset:0 atIndex:1]; [enc setBuffer:g->shact offset:0 atIndex:2];
    q4m_1d(g, g->p_sh_act, (NSUInteger)in->ffn_shexp * ntok);
    q4m_mm(g, &t->sh_down, g->shact, 0, g->sh_out, 0, ntok);
    q4m_mm(g, &t->sh_gate_inp, g->mixed, 0, g->scalar, 0, ntok);
}

/* the n-gram embedding added to the streams (g->emb holds the table rows of the chunk's tokens) */
static void q4m_ple(Q4Metal *g, const rl_qwen4_info *in, const q4m_layer *t, uint32_t ntok) {
    const uint32_t H = in->hidden, hc = in->hc, hist = g->ple_hist;
    const q4_ple_p p = { H, hc, in->ple_conv_kernel, g->ple_pos, in->ple_ngram, hist, ntok, in->rms_eps };
    q4m_mm(g, &t->ple_key, g->emb, 0, g->ple_keyb, 0, ntok);
    q4m_mm(g, &t->ple_value, g->emb, 0, g->ple_valueb, 0, ntok);
    id<MTLComputeCommandEncoder> enc = g->enc;
    [enc setBuffer:g->ple_keyb offset:0 atIndex:0]; [enc setBuffer:g->ple_valueb offset:0 atIndex:1]; [enc setBuffer:g->res offset:0 atIndex:2];
    [enc setBuffer:t->ple_norm_key offset:0 atIndex:3]; [enc setBuffer:t->ple_norm_query offset:0 atIndex:4]; [enc setBuffer:t->ple_norm_conv offset:0 atIndex:5];
    [enc setBuffer:g->ple_gated offset:0 atIndex:6]; [enc setBuffer:g->ple_normed offset:0 atIndex:7]; [enc setBytes:&p length:sizeof(p) atIndex:8];
    [enc setComputePipelineState:g->p_ple_gate];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)hc * ntok * 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    g->n_disp++;
    [enc setBuffer:g->res offset:0 atIndex:0]; [enc setBuffer:g->ple_gated offset:0 atIndex:1]; [enc setBuffer:g->ple_normed offset:0 atIndex:2];
    [enc setBuffer:g->ple_ring offset:0 atIndex:3]; [enc setBuffer:t->ple_conv offset:0 atIndex:4]; [enc setBytes:&p length:sizeof(p) atIndex:5];
    q4m_1d(g, g->p_ple_conv, (NSUInteger)H * hc * ntok);
    [enc setBuffer:g->ple_ring offset:0 atIndex:0]; [enc setBuffer:g->ple_normed offset:0 atIndex:1]; [enc setBytes:&p length:sizeof(p) atIndex:2];
    q4m_1d(g, g->p_ple_ring, (NSUInteger)H * hc * MIN(ntok, hist));
}

/* GPU-routed decode: layer l's experts chosen on the GPU by the engine's rl_route (the residency table gives their
 * slots; every expert is resident) and run by the expert pool's device-plan kernels, in the open encoder. 2: the
 * residual write is done too (RL_QWEN4_FFN_FUSE), 1: g->routed holds the routed output */
static int q4m_route_experts(Q4Metal *g, const rl_qwen4_info *in, uint32_t l, uint32_t row, char *error, size_t cap) {
    const uint32_t E = in->n_expert, K = in->top_k;
    /* rows 1 and 2 of the MTP verify: their own plans, their rows of the router logits, mixed, res, inject, shared and scalar */
    id<MTLBuffer> ps = row ? g->vplan_slots[row - 1u] : g->plan_slots, pw = row ? g->vplan_weights[row - 1u] : g->plan_weights;
    id<MTLBuffer> pi = row ? g->vplan_ids[row - 1u] : g->plan_ids, pm = row ? g->vplan_miss[row - 1u] : g->plan_miss;
    const uint64_t ro[4] = { (uint64_t)row * in->hc * in->hidden * 4u, (uint64_t)row * in->hc * 4u, (uint64_t)row * in->hidden * 4u, (uint64_t)row * 4u };
    const float bias = 0.0f;
    const NSUInteger so = (NSUInteger)l * 512u * sizeof(uint64_t), wo = (NSUInteger)l * 512u * sizeof(float);
    id<MTLBuffer> resident = (__bridge id<MTLBuffer>)rl_native_metal_residency_table(g->experts);
    id<MTLComputeCommandEncoder> enc = g->enc;
    [enc setComputePipelineState:g->p_route];
    [enc setBuffer:g->router_logits offset:(NSUInteger)row * E * 4u atIndex:0];
    [enc setBuffer:resident offset:(NSUInteger)l * E * sizeof(uint64_t) atIndex:1];
    [enc setBuffer:ps offset:so atIndex:2]; [enc setBuffer:pw offset:wo atIndex:3];
    [enc setBuffer:pi offset:(NSUInteger)l * 64u * sizeof(uint32_t) atIndex:4]; [enc setBuffer:pm offset:(NSUInteger)l * sizeof(uint32_t) atIndex:5];
    [enc setBytes:&E length:4 atIndex:6]; [enc setBytes:&K length:4 atIndex:7]; [enc setBytes:&bias length:4 atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    const q4m_layer *t = &g->layers[l];
    if (g->ffn_fuse) {   /* down + weighted sum + the residual write in one dispatch; -1: shape not supported, the dispatches below */
        const int r = redmetal_topk_pool_encode_device_hc(rl_native_metal_pool_handle(g->experts), (__bridge void *)enc, (__bridge void *)ps, so,
                                                          (__bridge void *)pw, wo, K, t->ex_word, in->hidden, in->ffn_exp, t->ex_gate, t->ex_up,
                                                          (__bridge void *)g->mixed, ro[2], (__bridge void *)g->res, (__bridge void *)g->inject,
                                                          (__bridge void *)g->sh_out, (__bridge void *)g->scalar, in->hc, ro);
        if (r == 0) { snprintf(error, cap, "GPU-routed expert encode failed: %s", redmetal_topk_last_error()); return 0; }
        if (r == 1) { g->n_disp += 2u; return 2; }
    }
    if (!redmetal_topk_pool_encode_device_into(rl_native_metal_pool_handle(g->experts), (__bridge void *)enc, (__bridge void *)ps, so,
                                               (__bridge void *)pw, wo, K, t->ex_word, in->hidden, in->ffn_exp, t->ex_gate, t->ex_up,
                                               (__bridge void *)g->mixed, ro[2], (__bridge void *)g->routed, ro[2])) {
        snprintf(error, cap, "GPU-routed expert encode failed: %s", redmetal_topk_last_error()); return 0;
    }
    g->n_disp += 2u;
    return 1;
}

static int q4m_wait(Q4Metal *g, id<MTLCommandBuffer> cb, const char *what, char *error, size_t cap) {
    const double t0 = g->prof_on ? q4m_ms() : 0.0;
    [cb waitUntilCompleted];
    if (g->prof_on) { g->prof.cpu_ms[Q4C_WAIT] += q4m_ms() - t0; g->prof.waits++; }
    g->stats.gpu_syncs++;
    if (cb.status != MTLCommandBufferStatusCompleted || cb.error) {
        snprintf(error, cap, "%s command buffer failed: %s", what, cb.error.localizedDescription.UTF8String ?: "unknown");
        return 0;
    }
    return q4m_kv_drain(g, error, cap);   /* committed before cb: done too, or about to be */
}

/* cos[n_rot / 2] then sin[n_rot / 2] of a position, with the arithmetic of the reference's q4_rope */
static void q4m_rope_table(uint32_t n_rot, uint32_t position, float freq_base, float *cs) {
    const uint32_t half = n_rot / 2u;
    const float theta_scale = powf(freq_base, -2.0f / (float)n_rot);
    float theta = (float)position;
    for (uint32_t i = 0; i < half; ++i) { cs[i] = cosf(theta); cs[half + i] = sinf(theta); theta *= theta_scale; }
}

/* ---- n tokens through the whole stack, layer by layer: a decode step (decode != 0: one token, the decode expert
 * executor) or a prefill chunk (the (expert, token) pairs of the chunk in batched dispatches) ---- */

/* the MTP block over n tokens (rl_qwen4_metal_mtp_step, rl_qwen4_metal_mtp_fill): token i's trunk residual at h + i * W,
 * the block's own positions from position */
typedef struct { const float *h; uint32_t position; uint32_t rows; int kv; } q4m_mtp;   /* rows: head rows to score (0 = all); kv: q4m_mtp_kv only */

static int q4m_forward(rl_qwen4 *m, const uint32_t *tokens, uint32_t n, float *logits, rl_qwen4_trace *traces, int decode, const q4m_mtp *mtp,
                       char *error, size_t cap) {
    if (!m || !m->metal) { snprintf(error, cap, "the Qwen4 Metal backend is not open"); return 0; }
    Q4Metal *g = (__bridge Q4Metal *)m->metal;
    const rl_qwen4_info *in = &m->info;
    const uint32_t H = in->hidden, hc = in->hc, W = hc * H, K = in->top_k, E = in->n_expert, R = in->rope_dims, kp = in->kpool;
    const uint32_t p0 = mtp ? mtp->position : g->position;
    /* the trunk's layers, or the MTP block alone (its attention state at its own positions, the trunk's untouched) */
    const uint32_t l0 = mtp ? in->n_layer : 0u, l1 = mtp ? in->n_layer + 1u : in->n_layer;
    rl_qwen4_trace mtrace;
    if (mtp && traces) {   /* per-trunk-layer fields have no room for the block */
        mtrace = *traces;
        mtrace.embed = NULL; mtrace.layers = NULL; mtrace.final_norm = NULL; mtrace.sel_out = NULL;
        traces = &mtrace;
    }
    if (!mtp) g->reject_ok = 0;   /* a trunk step: the last verify can no longer be taken back */
    if (!tokens || !n) { snprintf(error, cap, "no tokens to feed"); return 0; }
    for (uint32_t i = 0; i < n; ++i) if (tokens[i] >= in->vocab) { snprintf(error, cap, "token %u outside the vocabulary", tokens[i]); return 0; }
    if (p0 >= in->context || n > in->context - p0) { snprintf(error, cap, "context of %u positions is full", in->context); return 0; }
    if ((uint64_t)n * K > 512u * 64u) { snprintf(error, cap, "a chunk of %u tokens is more than the batched expert executor takes (%u)", n, 512u * 64u / K); return 0; }
    if (!q4m_grow(m, p0 + n, error, cap)) return 0;
    if (mtp) g->mtp_used = 1;
    if (!q4m_scratch(g, in, n, error, cap)) return 0;
    if ((p0 + n) / kp > in->idx_top_k / kp && !q4m_blk_score(g, in, n, p0 + n, error, cap)) return 0;
    if (mtp && g->mtp_in.length < (NSUInteger)n * W * 2u * sizeof(float)) {   /* eh_proj's input of every token */
        id<MTLBuffer> longer = q4m_buf(g, (size_t)n * W * 2u * sizeof(float)), old = g->mtp_in;
        if (!longer) { snprintf(error, cap, "Qwen4 Metal allocation failed"); return 0; }   /* the old one stays */
        g->mtp_in = longer;
        if (old) [g->keep removeObjectIdenticalTo:old];
    }
    const int kv = mtp && mtp->kv;
    if (g->kv_n && (!mtp || n > 1u || (kv && g->kv_n == 2u)) && !q4m_kv_drain(g, error, cap)) return 0;
    id<MTLBuffer> own_in[3] = {g->mtp_in, g->rope, g->pool_rope};   /* back in place at the end */
    if (kv) {
        const uint32_t k = g->kv_n;
        if (!g->kv_in[k]) {
            g->kv_in[k] = q4m_buf(g, (size_t)W * 2u * sizeof(float));
            g->kv_rope[k] = q4m_buf(g, (size_t)R * sizeof(float)); g->kv_pool_rope[k] = q4m_buf(g, (size_t)R * sizeof(float));
            if (!g->kv_in[k] || !g->kv_rope[k] || !g->kv_pool_rope[k]) { g->kv_in[k] = nil; snprintf(error, cap, "Qwen4 Metal allocation failed"); return 0; }
        }
        g->mtp_in = g->kv_in[k]; g->rope = g->kv_rope[k]; g->pool_rope = g->kv_pool_rope[k];
    }
    const uint32_t n_top = in->idx_top_k / kp, nf0 = p0 / kp, nf1 = (p0 + n) / kp;
    const int sparse = nf1 > n_top;   /* the last token has more finished blocks than the indexer keeps: the CPU chooses them */
    const size_t pairs = (size_t)n * K;
    int want_layers = 0;
    for (uint32_t i = 0; traces && i < n; ++i) want_layers |= traces[i].layers != NULL;
    const int profiled = (g->profile >= 3 ? !decode : decode) && !mtp;   /* with --mtp the verify passes stand for the steps */   /* profile 3 and 4: the prefill chunks */
    g->prof_on = g->profile && profiled; g->split = (g->profile == 2 || g->profile == 4) && profiled;
    const int route = decode && g->gpu_route;   /* the whole token in one command buffer (a sync more per sparse attention layer) */
    const double t_step = q4m_ms();
    double t0 = t_step;
#define Q4M_CPU(cat) do { if (g->prof_on) { const double t1_ = q4m_ms(); g->prof.cpu_ms[cat] += t1_ - t0; t0 = t1_; } } while (0)
#define Q4M_T0() do { if (g->prof_on) t0 = q4m_ms(); } while (0)
    float *probs = (float *)malloc((size_t)n * E * sizeof(float)), *wts = (float *)malloc(pairs * sizeof(float));
    uint32_t *ids = (uint32_t *)malloc(pairs * sizeof(uint32_t));
    q4_scored *scored = sparse ? (q4_scored *)malloc((size_t)nf1 * sizeof(q4_scored)) : NULL;
    rl_native_topk_plan *plan = (rl_native_topk_plan *)calloc(1, sizeof(*plan));
    /* the chunk's (expert, token) pairs sorted by expert (prefill only) */
    uint16_t *umap = decode ? NULL : (uint16_t *)malloc((size_t)E * sizeof(uint16_t));
    uint32_t *uid = decode ? NULL : (uint32_t *)malloc((size_t)E * sizeof(uint32_t)), *expert_start = decode ? NULL : (uint32_t *)malloc(((size_t)E + 1u) * sizeof(uint32_t));
    uint32_t *fill = decode ? NULL : (uint32_t *)malloc((size_t)E * sizeof(uint32_t)), *pair_token = decode ? NULL : (uint32_t *)malloc(pairs * sizeof(uint32_t));
    uint32_t *tok_pair = decode ? NULL : (uint32_t *)malloc(pairs * sizeof(uint32_t));
    float *zero_w = decode ? NULL : (float *)calloc(E, sizeof(float)), *pair_weight = decode ? NULL : (float *)malloc(pairs * sizeof(float));
    int ok = 0;
    if (!probs || !wts || !ids || !plan || (sparse && !scored) ||
        (!decode && (!umap || !uid || !expert_start || !fill || !pair_token || !tok_pair || !zero_w || !pair_weight))) {
        snprintf(error, cap, "step scratch allocation failed"); goto done;
    }
    for (uint32_t u = 0; umap && u < E; ++u) umap[u] = UINT16_MAX;
    @autoreleasepool {
        id<MTLCommandBuffer> pending = nil;   /* the previous layer's experts and residual write */
        uint32_t *cells = (uint32_t *)g->cells.contents, *ncells = (uint32_t *)g->ncells.contents;
        {   /* host inputs of every token: embedding row, n-gram rows, rotation tables, the dense cell lists */
            float *res = (float *)g->res.contents, *emb = (float *)g->emb.contents, *rope = (float *)g->rope.contents;
            int32_t prev[RL_QWEN4_MAX_NGRAM];
            memcpy(prev, g->prev, sizeof(prev));
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t pos = p0 + i;
                float *ri = res + (size_t)i * W;
                if (mtp) {   /* eh_proj's input per stream: [RMSNorm(embed) * enorm ; (RMSNorm of h over every stream * hnorm)_s] */
                    float *xin = (float *)g->mtp_in.contents + (size_t)i * W * 2u;
                    const float *hi = mtp->h + (size_t)i * W;
                    if (!rl_quant_dequant_row(m->token_embd.type, m->token_embd.data + (size_t)tokens[i] * m->token_embd.row_bytes, H, NULL, xin)) {
                        snprintf(error, cap, "token embedding row unreadable"); goto out;
                    }
                    double se = 0.0, sh = 0.0;
                    for (uint32_t j = 0; j < H; ++j) se += (double)xin[j] * xin[j];
                    for (uint32_t j = 0; j < W; ++j) sh += (double)hi[j] * hi[j];
                    const double ie = 1.0 / sqrt(se / H + (double)in->rms_eps), ih = 1.0 / sqrt(sh / W + (double)in->rms_eps);
                    for (uint32_t j = 0; j < H; ++j) xin[j] = (float)((double)xin[j] * ie * (double)m->mtp_enorm[j]);
                    for (uint32_t s = 0; s < hc; ++s) {
                        float *xs = xin + (size_t)s * 2u * H;
                        if (s) memcpy(xs, xin, (size_t)H * sizeof(float));
                        for (uint32_t j = 0; j < H; ++j) {
                            const size_t k = (size_t)s * H + j;
                            xs[H + j] = (float)((double)hi[k] * ih * (double)m->mtp_hnorm[k]);
                        }
                    }
                    Q4M_CPU(Q4C_EMBED);
                } else if (!rl_quant_dequant_row(m->token_embd.type, m->token_embd.data + (size_t)tokens[i] * m->token_embd.row_bytes, H, NULL, ri)) {
                    snprintf(error, cap, "token embedding row unreadable"); goto out;
                }
                if (!mtp) {   /* the embedding in every stream and the n-gram rows */
                    if (traces && traces[i].embed) memcpy(traces[i].embed, ri, (size_t)H * sizeof(float));
                    for (uint32_t s = 1; s < hc; ++s) memcpy(ri + (size_t)s * H, ri, (size_t)H * sizeof(float));
                    Q4M_CPU(Q4C_EMBED);
                    if (in->ple_heads) {
                        uint64_t rows[RL_QWEN4_MAX_PLE_HEADS];
                        rl_qwen4_ple_rows(in, m->ple_mult, m->ple_off, m->ple_vocab, tokens[i], prev, rows);
                        for (uint32_t h = 0; h < in->ple_heads; ++h)
                            if (rows[h] >= m->ple_table.rows ||
                                !rl_quant_dequant_row(m->ple_table.type, m->ple_table.data + rows[h] * m->ple_table.row_bytes, in->ple_head_dim, NULL,
                                                      emb + (size_t)i * H + (size_t)h * in->ple_head_dim)) { snprintf(error, cap, "PLE row %llu unreadable", (unsigned long long)rows[h]); goto out; }
                        for (uint32_t s = RL_QWEN4_MAX_NGRAM - 1u; s > 0; --s) prev[s] = prev[s - 1u];
                        prev[0] = (int32_t)tokens[i];
                    }
                    Q4M_CPU(Q4C_NGRAM);
                }
                q4m_rope_table(R, pos, in->rope_freq_base, rope + (size_t)i * R);
                if (kv) continue;   /* no attention, no cells */
                if ((pos + 1u) / kp <= n_top) {
                    for (uint32_t c = 0; c <= pos; ++c) cells[(size_t)i * g->max_cells + c] = c;
                    ncells[i] = pos + 1u;
                } else if (g->gpu_select) ncells[i] = n_top * kp + pos + 1u - (pos + 1u) / kp * kp;   /* the GPU writes the cells */
            }
            for (uint32_t b = nf0; b < nf1; ++b) q4m_rope_table(R, b * kp, in->rope_freq_base, (float *)g->pool_rope.contents + (size_t)(b - nf0) * R);
            Q4M_CPU(Q4C_EMBED);
        }
        for (uint32_t l = l0; l < l1; ++l) {
            const q4m_layer *t = &g->layers[l];
            const q4_layer *src = &m->layers[l];
            if (!g->enc) q4m_open(g, Q4P_PLE); else q4m_split(g, Q4P_PLE, -1);
            if (!mtp && l == in->ple_layer && in->ple_heads) q4m_ple(g, in, t, n);
            for (uint32_t s = 0; mtp && n == 1u && s < hc; ++s)   /* the block's streams: eh_proj of each stream's input */
                q4m_rows(g, &g->mtp_eh, g->mtp_in, (NSUInteger)s * 2u * H * 4u, g->res, (NSUInteger)s * H * 4u);
            if (mtp && n > 1u) q4m_mm(g, &g->mtp_eh, g->mtp_in, 0u, g->res, 0u, n * hc);   /* a chunk: every (token, stream) row at once */
            q4m_split(g, Q4P_HC_READ, -1);
            q4m_hc_read(g, in, t->hc_norm[0], &t->hc_di[0], &t->hc_up[0], g->mixed, 0, n);
            if (kv) { q4m_mtp_kv(g, in, t, p0); break; }
            if (src->recurrent) {
                q4m_split(g, Q4P_DN, -1);
                q4m_deltanet(g, in, t, n);
            } else {
                q4m_split(g, Q4P_IDX, -1);
                q4m_indexer(g, in, t, p0, n, sparse);
                for (uint32_t i = 0; traces && i < n; ++i) if (traces[i].sel_out) traces[i].sel_out[(size_t)src->index * n_top] = -1;
                if (sparse && g->gpu_select) q4m_select(g, in, src->index, p0, n);
                else if (sparse) {   /* scores -> CPU: per token past the indexer's top-k the n_top best blocks (the reference's order), then the unfinished block */
                    if (g->split) q4m_split(g, Q4P_ATTN, -1);   /* profile 2: waits, the indexer's GPU time */
                    else if (!q4m_wait(g, q4m_end(g), "indexer", error, cap)) goto out;
                    Q4M_T0();
                    const float *score = (const float *)g->blk_score.contents;
                    for (uint32_t i = 0; i < n; ++i) {
                        const uint32_t pos = p0 + i, n_vis = (pos + 1u) / kp;
                        if (n_vis <= n_top) continue;
                        uint32_t *ci = cells + (size_t)i * g->max_cells, nc = 0;
                        for (uint32_t b = 0; b < n_vis; ++b) { scored[b].score = score[(size_t)i * nf1 + b]; scored[b].pool = b; }
                        qsort(scored, n_vis, sizeof(q4_scored), q4_scored_cmp);
                        for (uint32_t r = 0; r < n_top; ++r) {
                            if (traces && traces[i].sel_out) traces[i].sel_out[(size_t)src->index * n_top + r] = (int32_t)scored[r].pool;
                            for (uint32_t j = 0; j < kp; ++j) ci[nc++] = scored[r].pool * kp + j;
                        }
                        for (uint32_t c = n_vis * kp; c <= pos; ++c) ci[nc++] = c;
                        ncells[i] = nc;
                    }
                    Q4M_CPU(Q4C_SELECT);
                    if (!g->enc) q4m_open(g, Q4P_ATTN);
                }
                q4m_split(g, Q4P_ATTN, -1);
                q4m_attention(g, in, t, p0, n == 1u ? ncells[0] : g->max_cells, n);
                for (uint32_t i = 0; traces && i < n; ++i) traces[i].attended = ncells[i];
            }
            q4m_split(g, Q4P_HC_WRITE, -1);
            q4m_hc_write(g, in, g->branch, nil, n);
            q4m_split(g, Q4P_HC_READ, -1);
            q4m_hc_read(g, in, t->hc_norm[1], &t->hc_di[1], &t->hc_up[1], g->mixed, 0, n);
            q4m_split(g, Q4P_FFN, -1);
            q4m_ffn_pre(g, in, t, n);
            if (route) {
                q4m_split(g, Q4P_EXPERTS, -1);
                int routed = 0;
                for (uint32_t r = 0; r < n; ++r) {   /* one token, or the two rows of the MTP verify in turn */
                    routed = q4m_route_experts(g, in, l, r, error, cap);
                    if (!routed) goto out;
                }
                q4m_split(g, Q4P_HC_WRITE, -1);
                if (routed == 1) q4m_hc_write(g, in, g->routed, g->sh_out, n);
                if (want_layers) {
                    q4m_split(g, Q4P_HC_WRITE, -1);
                    if (!q4m_wait(g, q4m_end(g), "layer", error, cap)) goto out;
                    memcpy(traces[0].layers + (size_t)l * W, g->res.contents, (size_t)W * sizeof(float));
                }
                continue;
            }
            q4m_split(g, Q4P_FFN, -1);   /* profile 2: the last stage's GPU time is taken here */
            if (!q4m_wait(g, q4m_end(g), "layer", error, cap)) goto out;
            Q4M_T0();
            if (pending) {   /* it ran before this layer's buffer: its experts are no longer in flight */
                pending = nil;
                if (!rl_native_metal_release_topk(g->experts, plan, NULL, error, cap)) goto out;
                Q4M_CPU(Q4C_RELEASE);
            }
            /* router on the CPU, with the reference's own choice, per token (a chunk's tokens in groups of 16 on GCD threads) */
            {
                const float *lg = (const float *)g->router_logits.contents;
                void (^route)(size_t) = ^(size_t grp) {
                    for (uint32_t i = (uint32_t)grp * 16u; i < n && i < (uint32_t)grp * 16u + 16u; ++i) {
                        uint32_t *ii = ids + (size_t)i * K;
                        float *wi = wts + (size_t)i * K, *pi = probs + (size_t)i * E;
                        double wsum = 0.0;
                        memcpy(pi, lg + (size_t)i * E, (size_t)E * sizeof(float));
                        q4_route(pi, E, K, ii);
                        for (uint32_t r = 0; r < K; ++r) wsum += pi[ii[r]];
                        for (uint32_t r = 0; r < K; ++r) wi[r] = (float)((double)pi[ii[r]] / wsum);
                        if (traces && traces[i].router_ids) memcpy(traces[i].router_ids + (size_t)(l - l0) * K, ii, (size_t)K * sizeof(uint32_t));
                    }
                };
                const size_t groups = ((size_t)n + 15u) / 16u;
                if (g->par_router && groups > 1u) dispatch_apply(groups, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), route);
                else for (size_t grp = 0; grp < groups; ++grp) route(grp);
            }
            Q4M_CPU(Q4C_ROUTER);
            if (decode) {
                if (!rl_native_metal_prepare_topk(g->experts, &g->map, l, ids, wts, K, plan, error, cap)) goto out;
                Q4M_CPU(Q4C_PREPARE);
                id<MTLCommandBuffer> cb = [g->eng->queue commandBuffer];
                if (!rl_native_metal_encode_topk(g->experts, plan, (__bridge void *)cb, (__bridge void *)g->mixed, 0u, (__bridge void *)g->routed, 0u, error, cap)) {
                    [cb commit]; pending = cb; goto out;
                }
                Q4M_CPU(Q4C_ENC_EXPERTS);
                g->cb = cb; g->enc = q4m_encoder(g, cb); g->stage = Q4P_EXPERTS; g->gemv_type = -1; g->n_disp = 1;
                q4m_split(g, Q4P_HC_WRITE, -1);   /* profile 2: the experts alone */
                q4m_hc_write(g, in, g->routed, g->sh_out, 1u);
                q4m_split(g, Q4P_HC_WRITE, -1);
                pending = q4m_end(g);
            } else {
                /* the chunk's tokens in consecutive groups whose union of experts fits one plan of the expert cache
                 * (half a layer's slots, so a group never evicts its own experts), as in redmetal_engine_prefill.m;
                 * the residual write of the whole chunk follows the last group */
                const uint32_t half = rl_native_metal_layer_capacity(g->experts, l) / 2u, limit = half < K ? K : half > 512u ? 512u : half;
                for (uint32_t g0 = 0; g0 < n;) {
                    uint32_t g1 = g0, U = 0;
                    while (g1 < n) {
                        uint32_t added = 0;
                        for (uint32_t k = 0; k < K; ++k) {
                            const uint32_t ex = ids[(size_t)g1 * K + k];
                            if (umap[ex] == UINT16_MAX) { umap[ex] = (uint16_t)(U + added); uid[U + added] = ex; added++; }
                        }
                        if (U + added > limit && g1 > g0) {
                            for (uint32_t k = 0; k < added; ++k) umap[uid[U + k]] = UINT16_MAX;
                            break;
                        }
                        U += added; g1++;
                    }
                    memset(expert_start, 0, ((size_t)U + 1u) * sizeof(uint32_t));
                    for (uint32_t i = g0; i < g1; ++i) for (uint32_t k = 0; k < K; ++k) expert_start[umap[ids[(size_t)i * K + k]] + 1u]++;
                    for (uint32_t u = 0; u < U; ++u) expert_start[u + 1u] += expert_start[u];
                    memcpy(fill, expert_start, (size_t)U * sizeof(uint32_t));
                    for (uint32_t i = g0; i < g1; ++i)
                        for (uint32_t k = 0; k < K; ++k) {
                            const uint32_t pidx = fill[umap[ids[(size_t)i * K + k]]]++;
                            pair_token[pidx] = i; pair_weight[pidx] = wts[(size_t)i * K + k]; tok_pair[(size_t)(i - g0) * K + k] = pidx;
                        }
                    for (uint32_t u = 0; u < U; ++u) umap[uid[u]] = UINT16_MAX;
                    Q4M_CPU(Q4C_ROUTER);
                    if (!rl_native_metal_prepare_topk(g->experts, &g->map, l, uid, zero_w, U, plan, error, cap)) goto out;
                    Q4M_CPU(Q4C_PREPARE);
                    id<MTLCommandBuffer> cb = [g->eng->queue commandBuffer];
                    if (!rl_native_metal_encode_topk_batched(g->experts, plan, (__bridge void *)cb, g0, g1 - g0, K, pair_token, pair_weight, expert_start, tok_pair,
                                                             (__bridge void *)g->mixed, 0u, (__bridge void *)g->routed, 0u, error, cap)) goto out;
                    Q4M_CPU(Q4C_ENC_EXPERTS);
                    if (g->split) {   /* profile 4: the expert group alone */
                        [cb commit];
                        [cb waitUntilCompleted];
                        g->prof.stage_ms[Q4P_EXPERTS][0] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0; g->prof.stage_n[Q4P_EXPERTS][0]++;
                        Q4M_T0();
                        if (g1 < n) { if (!rl_native_metal_release_topk(g->experts, plan, NULL, error, cap)) goto out; g0 = g1; continue; }
                        q4m_open(g, Q4P_HC_WRITE);
                        q4m_hc_write(g, in, g->routed, g->sh_out, n);
                        q4m_split(g, Q4P_HC_WRITE, -1);
                        pending = q4m_end(g);
                        g0 = g1;
                        continue;
                    }
                    if (g1 == n) {
                        g->cb = cb; g->enc = q4m_encoder(g, cb);
                        q4m_hc_write(g, in, g->routed, g->sh_out, n);
                        pending = q4m_end(g);
                    } else {
                        q4m_commit(g, cb);
                        if (!q4m_wait(g, cb, "experts", error, cap) || !rl_native_metal_release_topk(g->experts, plan, NULL, error, cap)) goto out;
                    }
                    g0 = g1;
                }
            }
            if (want_layers) {
                if (!q4m_wait(g, pending, "experts", error, cap)) goto out;
                for (uint32_t i = 0; i < n; ++i)
                    if (traces[i].layers) memcpy(traces[i].layers + (size_t)l * W, (const float *)g->res.contents + (size_t)i * W, (size_t)W * sizeof(float));
            }
            Q4M_T0();
        }
        if (kv) { g->kv_cb[g->kv_n++] = q4m_end(g); g->stats.mtp_kv++; }   /* the next wait, or q4m_kv_drain, sees it done */
        else {   /* the final read of the last token stands in for the output norm */
            if (!g->enc) q4m_open(g, Q4P_HEAD); else q4m_split(g, Q4P_HEAD, -1);
            if (mtp) q4m_hc_read(g, in, g->mtp_head_norm, &g->mtp_head_di, &g->mtp_head_up, g->final, 0u, 1u);
            else if (g->vrows) q4m_hc_read(g, in, g->out_hc_norm, &g->out_hc_di, &g->out_hc_up, g->final, 0u, g->vrows);   /* every row's logits */
            else q4m_hc_read(g, in, g->out_hc_norm, &g->out_hc_di, &g->out_hc_up, g->final, (NSUInteger)(n - 1u) * W * 4u, 1u);
            /* dev87: a draft scores only the first mtp->rows rows of the head (the rows are contiguous, w->rows is read by every kernel) */
            const uint32_t drows = mtp && mtp->rows && mtp->rows < in->vocab ? mtp->rows : 0u;
            mweight ohead = g->output;
            ohead.rows = drows ? drows : ohead.rows;
            if (logits) q4m_mm(g, &ohead, g->final, 0, g->logits, 0, g->vrows ? g->vrows : 1u);
            q4m_split(g, Q4P_HEAD, -1);
            if (!q4m_wait(g, q4m_end(g), "output head", error, cap)) goto out;
            Q4M_T0();
            if (pending) {
                rl_native_metal_telemetry tel;
                pending = nil;
                if (!rl_native_metal_release_topk(g->experts, plan, &tel, error, cap)) goto out;
                g->stats.ssd_bytes = tel.bytes_read_total; g->stats.ssd_reads = tel.read_calls_total; g->stats.expert_loads = tel.expert_loads;
                g->stats.cache_hits = tel.cache_hits; g->stats.cache_misses = tel.cache_misses;
                g->stats.resident_slots = tel.resident_slots; g->stats.slot_capacity = tel.slot_capacity;
                Q4M_CPU(Q4C_RELEASE);
            }
            if (route) {
                uint32_t *flag = (uint32_t *)g->flag.contents;
                if (flag[0]) { flag[0] = 0; snprintf(error, cap, "a GPU-routed expert was not resident"); goto out; }
                for (uint32_t l = l0; traces && traces[0].router_ids && l < l1; ++l)
                    memcpy(traces[0].router_ids + (size_t)(l - l0) * K, (const uint32_t *)g->plan_ids.contents + (size_t)l * 64u, (size_t)K * sizeof(uint32_t));
            }
            for (uint32_t i = 0; traces && i < n; ++i)
                if (traces[i].residual) memcpy(traces[i].residual, (const float *)g->res.contents + (size_t)i * W, (size_t)W * sizeof(float));
            if (traces && traces[n - 1u].final_norm) memcpy(traces[n - 1u].final_norm, g->final.contents, (size_t)H * sizeof(float));
            for (uint32_t l = l0; sparse && g->gpu_select && traces && l < l1; ++l) {   /* the GPU's kept blocks */
                if (m->layers[l].recurrent) continue;
                const uint32_t a = m->layers[l].index;
                for (uint32_t i = 0; i < n; ++i)
                    if (traces[i].sel_out && (p0 + i + 1u) / kp > n_top)
                        memcpy(traces[i].sel_out + (size_t)a * n_top, (const int32_t *)g->sel_dev.contents + ((size_t)a * g->scratch_tokens + i) * n_top, (size_t)n_top * sizeof(int32_t));
            }
            if (logits && drows) {
                memcpy(logits, g->logits.contents, (size_t)drows * sizeof(float));
                for (uint32_t i = drows; i < in->vocab; ++i) logits[i] = -INFINITY;   /* never drafted: argmax and top_prob ignore them */
            } else if (logits) memcpy(logits, g->logits.contents, (g->vrows ? g->vrows : 1u) * (size_t)in->vocab * sizeof(float));
            Q4M_CPU(Q4C_LOGITS);
        }
        for (uint32_t i = 0; !mtp && i < n; ++i) {
            for (uint32_t s = RL_QWEN4_MAX_NGRAM - 1u; s > 0; --s) g->prev[s] = g->prev[s - 1u];
            g->prev[0] = (int32_t)tokens[i];
        }
        if (!mtp) {
            if (in->ple_heads) g->ple_pos = (g->ple_pos + n) % g->ple_hist;
            g->position += n;
            g->stats.tokens += n;
        } else g->stats.mtp_steps++;
        if (g->prof_on) {   /* every command buffer of the step has completed */
            double first = 0.0, last = 0.0;
            for (id<MTLCommandBuffer> cb in g->step_cbs) {
                g->prof.gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                if (first == 0.0 || cb.GPUStartTime < first) first = cb.GPUStartTime;
                if (cb.GPUEndTime > last) last = cb.GPUEndTime;
            }
            if (last > first) g->prof.gpu_span_ms += (last - first) * 1000.0;
            [g->step_cbs removeAllObjects];
            g->prof.wall_ms += q4m_ms() - t_step;
            g->prof.steps++;
        }
        ok = 1;
    out:
        if (g->enc) { [g->enc endEncoding]; [g->cb commit]; g->enc = nil; g->cb = nil; }   /* an error left an encoder open */
        if (!ok && plan->active) {   /* a failure left experts in flight: let the queue drain before releasing them */
            id<MTLCommandBuffer> drain = [g->eng->queue commandBuffer];
            [drain commit];
            [drain waitUntilCompleted];
            rl_native_metal_release_topk(g->experts, plan, NULL, NULL, 0);
        }
        if (!ok) [g->step_cbs removeAllObjects];
        pending = nil;
    }
#undef Q4M_CPU
#undef Q4M_T0
done:
    g->mtp_in = own_in[0]; g->rope = own_in[1]; g->pool_rope = own_in[2];
    free(probs); free(wts); free(ids); free(scored); free(plan);
    free(umap); free(uid); free(expert_start); free(fill); free(pair_token); free(tok_pair); free(zero_w); free(pair_weight);
    return ok;
}

int rl_qwen4_metal_step(rl_qwen4 *m, uint32_t token, float *logits, rl_qwen4_trace *trace, char *error, size_t cap) {
    return q4m_forward(m, &token, 1u, logits, trace, 1, NULL, error, cap);
}

int rl_qwen4_metal_prefill(rl_qwen4 *m, const uint32_t *tokens, uint32_t n, float *logits, rl_qwen4_trace *traces, char *error, size_t cap) {
    return q4m_forward(m, tokens, n, logits, traces, 0, NULL, error, cap);
}

void rl_qwen4_metal_mtp_rows(rl_qwen4 *m, uint32_t rows) {
    if (m && m->metal) ((__bridge Q4Metal *)m->metal)->draft_rows = rows;
}

int rl_qwen4_metal_mtp_step(rl_qwen4 *m, const float *h, uint32_t token, uint32_t position, float *logits, float *h_out,
                            rl_qwen4_trace *trace, char *error, size_t cap) {
    if (!m || !m->metal || !((__bridge Q4Metal *)m->metal)->mtp) {
        snprintf(error, cap, m && m->info.has_mtp ? "the Metal backend runs no MTP block (with GPU routing the cache must hold the block's experts too)"
                                                  : "the model has no MTP block");
        return 0;
    }
    if (!h) { snprintf(error, cap, "no trunk residual for the MTP block"); return 0; }
    rl_qwen4_trace t;
    if (trace) t = *trace; else memset(&t, 0, sizeof(t));
    t.residual = h_out;
    const q4m_mtp in = { h, position, ((__bridge Q4Metal *)m->metal)->draft_rows,
                         ((__bridge Q4Metal *)m->metal)->mtp_kv && !logits && !h_out && !trace };
    ((__bridge Q4Metal *)m->metal)->draft_rows = 0;
    return q4m_forward(m, &token, 1u, logits, &t, 1, &in, error, cap);
}

int rl_qwen4_metal_mtp_fill(rl_qwen4 *m, const float *h, const uint32_t *tokens, uint32_t n, uint32_t position, char *error, size_t cap) {
    if (!m || !m->metal || !((__bridge Q4Metal *)m->metal)->mtp) { snprintf(error, cap, "the Metal backend runs no MTP block"); return 0; }
    if (!h) { snprintf(error, cap, "no trunk residuals for the MTP block"); return 0; }
    const q4m_mtp in = { h, position, 0u, n == 1u && ((__bridge Q4Metal *)m->metal)->mtp_kv };
    return q4m_forward(m, tokens, n, NULL, NULL, n == 1u, &in, error, cap);
}

int rl_qwen4_metal_verify(rl_qwen4 *m, const uint32_t *tokens, uint32_t n, float *logits, float *h_out, char *error, size_t cap) {
    if (!m || !m->metal) { snprintf(error, cap, "the Qwen4 Metal backend is not open"); return 0; }
    Q4Metal *g = (__bridge Q4Metal *)m->metal;
    const rl_qwen4_info *in = &m->info;
    const size_t W = (size_t)in->hc * in->hidden;
    g->reject_ok = 0;
    if (n != 2u && n != 3u) { snprintf(error, cap, "an MTP verify pass has two or three rows, not %u", n); return 0; }
    if (!(n == 3u ? g->verify3 : g->verify) || g->position + n > in->context ||
        (!g->gpu_select && (g->position + n) / in->kpool > in->idx_top_k / in->kpool)) return -1;
    /* what rl_qwen4_metal_take_back restores: the history after rows 0 and 1, the ring position, the ring slots rows 1
     * and 2 overwrite (distinct: the ring has n slots or more) */
    for (uint32_t r = 0; r + 1u < n; ++r) {
        memcpy(g->prev_v[r], r ? g->prev_v[r - 1u] : g->prev, sizeof(g->prev_v[r]));
        for (uint32_t s = RL_QWEN4_MAX_NGRAM - 1u; s > 0; --s) g->prev_v[r][s] = g->prev_v[r][s - 1u];
        g->prev_v[r][0] = (int32_t)tokens[r];
    }
    if (in->ple_heads) {
        if (!g->ring_v) g->ring_v = (float *)malloc(2u * W * sizeof(float));
        if (!g->ring_v) { snprintf(error, cap, "out of memory"); return 0; }
        g->ple_pos_v = g->ple_pos;
        for (uint32_t r = 1; r < n; ++r)
            memcpy(g->ring_v + (r - 1u) * W, (const float *)q4m_host(g->ple_ring) + (size_t)((g->ple_pos + r) % g->ple_hist) * W, W * sizeof(float));
    }
    rl_qwen4_trace tr[3];
    memset(tr, 0, sizeof(tr));
    for (uint32_t r = 0; h_out && r < n; ++r) tr[r].residual = h_out + r * W;
    g->vrows = n;
    const int ok = q4m_forward(m, tokens, n, logits, h_out ? tr : NULL, 1, NULL, error, cap);
    g->vrows = 0;
    g->reject_ok = ok ? n - 1u : 0u;
    if (ok) { g->stats.verify_passes++; if (n == 3u) g->stats.verify3_passes++; }
    return ok;
}

int rl_qwen4_metal_verify2(rl_qwen4 *m, const uint32_t *tokens, float *logits, float *h_out, char *error, size_t cap) {
    return rl_qwen4_metal_verify(m, tokens, 2u, logits, h_out, error, cap);
}

int rl_qwen4_metal_take_back(rl_qwen4 *m, uint32_t rows, char *error, size_t cap) {
    Q4Metal *g = m && m->metal ? (__bridge Q4Metal *)m->metal : nil;
    if (!g || !g->reject_ok) { snprintf(error, cap, "no MTP verify to take back"); return 0; }
    if (rows == 0u || rows > g->reject_ok) { snprintf(error, cap, "cannot take back %u rows of the last verify (at most %u)", rows, g->reject_ok); return 0; }
    const rl_qwen4_info *in = &m->info;
    const uint32_t kept = g->reject_ok + 1u - rows;   /* rows of the pass that stay: the state after row kept - 1 */
    g->reject_ok = 0;
    for (uint32_t l = 0; l < in->n_layer; ++l) {   /* that row's DeltaNet snapshot becomes the state */
        q4m_layer *t = &g->layers[l];
        if (!m->layers[l].recurrent) continue;
        id<MTLBuffer> c = t->conv_state, r = t->rec_state;
        if (kept == 1u) { t->conv_state = t->conv_snap; t->rec_state = t->rec_snap; t->conv_snap = c; t->rec_snap = r; }
        else { t->conv_state = t->conv_snap2; t->rec_state = t->rec_snap2; t->conv_snap2 = c; t->rec_snap2 = r; }
    }
    memcpy(g->prev, g->prev_v[kept - 1u], sizeof(g->prev));
    if (in->ple_heads) {
        const size_t W = (size_t)in->hc * in->hidden;
        for (uint32_t r = kept + rows - 1u; r >= kept; --r)
            memcpy((float *)q4m_host(g->ple_ring) + (size_t)((g->ple_pos_v + r) % g->ple_hist) * W, g->ring_v + (r - 1u) * W, W * sizeof(float));
        g->ple_pos = (g->ple_pos_v + kept) % g->ple_hist;
    }
    g->position -= rows;   /* the rows' K/V and indexer keys are overwritten by the next steps, their blocks pooled again */
    g->stats.tokens -= rows;
    g->stats.verify_rejects++;
    return 1;
}

int rl_qwen4_metal_reject_last(rl_qwen4 *m, char *error, size_t cap) {
    return rl_qwen4_metal_take_back(m, 1u, error, cap);
}

/* FNV-1a over 64-bit words in four lanes (a bit-for-bit comparison, not a checksum to keep); p may be unaligned */
static uint64_t q4m_hash(uint64_t h, const void *p, size_t bytes) {
    const uint8_t *q = (const uint8_t *)p;
    const uint64_t prime = 0x100000001b3ull;
    uint64_t a = h, b = h ^ 1u, c = h ^ 2u, d = h ^ 3u, w[4];
    size_t i = 0, n = bytes / 8u;
    for (; i + 4u <= n; i += 4u) {
        memcpy(w, q + i * 8u, sizeof(w));
        a = (a ^ w[0]) * prime; b = (b ^ w[1]) * prime; c = (c ^ w[2]) * prime; d = (d ^ w[3]) * prime;
    }
    for (; i < n; ++i) { memcpy(w, q + i * 8u, 8u); a = (a ^ w[0]) * prime; }
    for (size_t j = n * 8u; j < bytes; ++j) a = (a ^ ((const uint8_t *)p)[j]) * prime;
    return ((a * prime ^ b) * prime ^ c) * prime ^ d;
}

uint64_t rl_qwen4_metal_state_hash(rl_qwen4 *m) {
    Q4Metal *g = m && m->metal ? (__bridge Q4Metal *)m->metal : nil;
    if (!g) return 0u;
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint32_t l = 0; l <= m->info.n_layer; ++l) {   /* the buffers of q4m_mark_walk */
        id<MTLBuffer> bufs[2] = {nil, nil};
        if (l == m->info.n_layer) bufs[0] = g->ple_ring;
        else if (m->layers[l].recurrent) { bufs[0] = g->layers[l].conv_state; bufs[1] = g->layers[l].rec_state; }
        for (int k = 0; k < 2; ++k) if (bufs[k]) h = q4m_hash(h, q4m_host(bufs[k]), bufs[k].length);
    }
    const uint32_t pos[2] = { g->position, g->ple_pos };
    h = q4m_hash(h, g->prev, sizeof(g->prev));
    return q4m_hash(h, pos, sizeof(pos));
}
