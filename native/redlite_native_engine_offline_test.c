#define _POSIX_C_SOURCE 200809L

/*
 * Model-free and (optionally) real-GGUF checks for the engine foundations:
 *   - scalar quant arithmetic self-test (Q8_0/Q2_K/Q4_K/Q5_K/Q6_K/IQ2_XXS)
 *   - full GGUF directory/metadata parser on a synthetic v3 fixture
 *   - with MODEL: hyper-parameters, tokenizer counts and dequantized row digests
 *     that can be cross-checked against gguf-py (scripts/dev/quant_rows_reference.py)
 */

#include "redlite_native_gguf_dir.h"
#include "redlite_native_iq2_xxs.h"
#include "redlite_native_quant_cpu.h"
#include "redlite_native_iq3.h"
#include "redlite_native_sampler.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void put_u32(FILE *f, uint32_t v) { uint8_t b[4] = {v & 255u, (v >> 8) & 255u, (v >> 16) & 255u, (v >> 24) & 255u}; fwrite(b, 1, 4, f); }
static void put_u64(FILE *f, uint64_t v) { uint8_t b[8]; for (int i = 0; i < 8; ++i) b[i] = (uint8_t)(v >> (8 * i)); fwrite(b, 1, 8, f); }
static void put_str(FILE *f, const char *s) { put_u64(f, strlen(s)); fwrite(s, 1, strlen(s), f); }
static void put_kv_u32(FILE *f, const char *k, uint32_t v) { put_str(f, k); put_u32(f, 4u); put_u32(f, v); }
static void put_kv_f32(FILE *f, const char *k, float v) { uint32_t b; memcpy(&b, &v, 4); put_str(f, k); put_u32(f, 6u); put_u32(f, b); }
static void put_kv_str(FILE *f, const char *k, const char *v) { put_str(f, k); put_u32(f, 8u); put_str(f, v); }

static int write_fixture(const char *path, uint32_t token_type_count);

static int synthetic_gguf_test(char *error, size_t cap) {
    char path[512];
    snprintf(path, sizeof(path), "/tmp/redlite_engine_fixture_%ld.gguf", (long)getpid());
    if (!write_fixture(path, 3u)) { snprintf(error, cap, "fixture open failed"); return 0; }

    rl_gguf_model m;
    int ok = rl_gguf_model_open(path, &m, error, cap);
    if (ok) {
        const rl_gguf_tensor *k = rl_gguf_find_layer(&m, 0u, "attn_k.weight");
        const rl_gguf_tensor *e = rl_gguf_find(&m, "token_embd.weight");
        const rl_gguf_tensor *n = rl_gguf_find(&m, "output_norm.weight");
        if (!k || !e || !n) { snprintf(error, cap, "fixture tensor lookup failed"); ok = 0; }
        else if (m.n_layer != 2u || m.n_embd != 256u || fabsf(m.rms_eps - 1e-6f) > 1e-12f || m.vocab_count != 3u ||
                 m.merge_count != 1u || m.eos_id != 2 || !m.token_types || m.token_types[2] != 1 ||
                 strcmp(m.tokens[2], "ab") != 0 || strcmp(m.merges[0], "a b") != 0 ||
                 strcmp(m.architecture, "qwen3next") != 0) {
            snprintf(error, cap, "fixture metadata mismatch"); ok = 0;
        } else if (k->payload_bytes != 288u || k->span_bytes != 288u || e->payload_bytes != 84u || n->payload_bytes != 1024u ||
                   k->offset != m.data_base + 1024u || e->offset != m.data_base + 1312u) {
            snprintf(error, cap, "fixture directory geometry mismatch"); ok = 0;
        } else if (!rl_gguf_model_map(&m, error, cap)) {
            ok = 0;
        } else {
            const uint8_t *p = rl_gguf_tensor_data(&m, k);
            if (!p || p[0] != (uint8_t)(1024u & 255u) || p[1] != (uint8_t)(1025u & 255u)) { snprintf(error, cap, "mmap payload mismatch"); ok = 0; }
        }
        rl_gguf_model_close(&m);
    }
    remove(path);
    if (!ok) return 0;
    /* a token_type array whose length differs from the vocabulary must be rejected, as in llama.cpp */
    if (!write_fixture(path, 2u)) { snprintf(error, cap, "fixture open failed"); return 0; }
    char scratch[256];
    ok = !rl_gguf_model_open(path, &m, scratch, sizeof(scratch));
    if (!ok) { rl_gguf_model_close(&m); snprintf(error, cap, "short token_type array was accepted"); }
    remove(path);
    return ok;
}

static int write_fixture(const char *path, uint32_t token_type_count) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    fwrite("GGUF", 1, 4, f);
    put_u32(f, 3u);
    put_u64(f, 3u);   /* tensors */
    put_u64(f, 9u);   /* kv */
    put_kv_str(f, "general.architecture", "qwen3next");
    put_kv_u32(f, "general.alignment", 32u);
    put_kv_u32(f, "qwen3next.block_count", 2u);
    put_kv_u32(f, "qwen3next.embedding_length", 256u);
    put_kv_f32(f, "qwen3next.attention.layer_norm_rms_epsilon", 1e-6f);
    put_str(f, "tokenizer.ggml.tokens"); put_u32(f, 9u); put_u32(f, 8u); put_u64(f, 3u); put_str(f, "a"); put_str(f, "b"); put_str(f, "ab");
    put_str(f, "tokenizer.ggml.token_type"); put_u32(f, 9u); put_u32(f, 5u); put_u64(f, token_type_count);
    for (uint32_t i = 0; i < token_type_count; ++i) put_u32(f, 1u);
    put_str(f, "tokenizer.ggml.merges"); put_u32(f, 9u); put_u32(f, 8u); put_u64(f, 1u); put_str(f, "a b");
    put_str(f, "tokenizer.ggml.eos_token_id"); put_u32(f, 4u); put_u32(f, 2u);
    /* tensor directory: F32[256], Q4_K[256,2], Q2_K[256] */
    put_str(f, "output_norm.weight"); put_u32(f, 1u); put_u64(f, 256u); put_u32(f, 0u); put_u64(f, 0u);
    put_str(f, "blk.0.attn_k.weight"); put_u32(f, 2u); put_u64(f, 256u); put_u64(f, 2u); put_u32(f, 12u); put_u64(f, 1024u);
    put_str(f, "token_embd.weight"); put_u32(f, 1u); put_u64(f, 256u); put_u32(f, 10u); put_u64(f, 1024u + 288u);
    long pos = ftell(f);
    while (pos % 32) { fputc(0, f); ++pos; }
    for (uint32_t i = 0; i < 1024u + 288u + 84u; ++i) fputc((int)(i & 255u), f);
    fclose(f);
    return 1;
}

/* Model-free sampler checks: greedy is the argmax, top-k=1 is the argmax at any temperature,
 * every draw stays inside the top-k / top-p candidate set, and the partial top-k selection
 * matches a full sort. */
static int sampler_selftest(char *error, size_t cap) {
    enum { V = 4096 };
    float logits[V];
    uint64_t st = 12345u;
    for (uint32_t i = 0; i < V; ++i) {
        st = st * 6364136223846793005ull + 1442695040888963407ull;
        logits[i] = (float)((double)(st >> 11) / 9007199254740992.0) * 12.0f - 6.0f;
    }
    logits[777] = 20.0f;  /* unique argmax; with logits[4000] it carries >99.9% of the softmax mass */
    logits[4000] = 19.5f;
    rl_sampler_params p;
    rl_sampler_params_default(&p);
    rl_sampler s;
    if (!rl_sampler_init(&s, &p, V)) { snprintf(error, cap, "sampler init failed"); return 0; }
    int ok = rl_sampler_sample(&s, logits) == 777u;
    if (!ok) { snprintf(error, cap, "greedy sample is not the argmax"); rl_sampler_free(&s); return 0; }
    rl_sampler_free(&s);

    p.temperature = 1.5f; p.top_k = 1u; p.top_p = 1.0f; p.seed = 7u;
    if (!rl_sampler_init(&s, &p, V)) { snprintf(error, cap, "sampler init failed"); return 0; }
    for (int i = 0; i < 64 && ok; ++i) ok = rl_sampler_sample(&s, logits) == 777u;
    rl_sampler_free(&s);
    if (!ok) { snprintf(error, cap, "top-k=1 did not return the argmax"); return 0; }

    /* top-k=8: the partial selection must equal the 8 largest logits from a full sort */
    p.top_k = 8u; p.top_p = 1.0f; p.temperature = 0.7f;
    if (!rl_sampler_init(&s, &p, V)) { snprintf(error, cap, "sampler init failed"); return 0; }
    (void)rl_sampler_sample(&s, logits);
    uint32_t expect[8];
    for (uint32_t j = 0; j < 8u; ++j) {
        uint32_t best = UINT32_MAX;
        for (uint32_t i = 0; i < V; ++i) {
            int used = 0;
            for (uint32_t q = 0; q < j; ++q) if (expect[q] == i) used = 1;
            if (used) continue;
            if (best == UINT32_MAX || logits[i] > logits[best]) best = i;
        }
        expect[j] = best;
    }
    for (uint32_t j = 0; j < 8u && ok; ++j) ok = s.index[j] == expect[j];
    if (!ok) { snprintf(error, cap, "partial top-k selection differs from a full sort"); rl_sampler_free(&s); return 0; }
    for (int i = 0; i < 256 && ok; ++i) {
        const uint32_t id = rl_sampler_sample(&s, logits);
        int inside = 0;
        for (uint32_t j = 0; j < 8u; ++j) if (expect[j] == id) inside = 1;
        ok = inside;
    }
    rl_sampler_free(&s);
    if (!ok) { snprintf(error, cap, "top-k sample left the candidate set"); return 0; }

    /* top-p=0.9: the nucleus is exactly the two dominant ids (0.62 after 777, 0.9998 after 4000) */
    p.top_k = 0u; p.top_p = 0.9f; p.temperature = 1.0f;
    if (!rl_sampler_init(&s, &p, V)) { snprintf(error, cap, "sampler init failed"); return 0; }
    for (int i = 0; i < 256 && ok; ++i) { const uint32_t id = rl_sampler_sample(&s, logits); ok = id == 777u || id == 4000u; }
    rl_sampler_free(&s);
    if (!ok) { snprintf(error, cap, "top-p sample left the nucleus"); return 0; }

    /* min-p (llama.cpp rule: keep logit >= max + log(min_p)) and the exact distribution API */
    p.top_k = 0u; p.top_p = 1.0f; p.temperature = 1.0f; p.min_p = 0.5f;
    if (!rl_sampler_init(&s, &p, V)) { snprintf(error, cap, "sampler init failed"); return 0; }
    const uint32_t *ids = NULL;
    const float *probs = NULL;
    uint32_t n = rl_sampler_distribution(&s, logits, &ids, &probs);
    const double p777 = 1.0 / (1.0 + exp(-0.5));
    ok = n == 2u && ids[0] == 777u && ids[1] == 4000u && fabs(probs[0] - p777) < 1e-6 && fabs(probs[1] - (1.0 - p777)) < 1e-6;
    for (int i = 0; i < 256 && ok; ++i) { const uint32_t id = rl_sampler_sample(&s, logits); ok = id == 777u || id == 4000u; }
    rl_sampler_free(&s);
    if (!ok) { snprintf(error, cap, "min-p 0.5 must keep exactly the two dominant ids with softmax weights"); return 0; }
    p.min_p = 0.7f; /* log(0.7) = -0.357 < -0.5: only the argmax survives */
    if (!rl_sampler_init(&s, &p, V)) { snprintf(error, cap, "sampler init failed"); return 0; }
    n = rl_sampler_distribution(&s, logits, &ids, &probs);
    ok = n == 1u && ids[0] == 777u && probs[0] == 1.0f;
    rl_sampler_free(&s);
    if (!ok) { snprintf(error, cap, "min-p 0.7 must keep only the argmax"); return 0; }
    p.temperature = 0.0f; p.min_p = 0.0f;
    if (!rl_sampler_init(&s, &p, V)) { snprintf(error, cap, "sampler init failed"); return 0; }
    n = rl_sampler_distribution(&s, logits, &ids, &probs);
    ok = n == 1u && ids[0] == 777u && probs[0] == 1.0f;
    rl_sampler_free(&s);
    if (!ok) { snprintf(error, cap, "greedy distribution must be the argmax with probability 1"); return 0; }
    /* dev63: penalties. 777 (20.0) beats 4000 (19.5) until 777 has been generated; presence 1.0 drops it to 19.0 */
    p.temperature = 0.0f; p.presence_penalty = 1.0f;
    if (!rl_sampler_init(&s, &p, V)) { snprintf(error, cap, "sampler init failed"); return 0; }
    ok = rl_sampler_sample(&s, logits) == 777u;
    rl_sampler_accept(&s, 777u);
    ok = ok && rl_sampler_sample(&s, logits) == 4000u && logits[777] == 20.0f;   /* the input is not modified */
    rl_sampler_free(&s);
    if (!ok) { snprintf(error, cap, "presence penalty must move the argmax off a generated token"); return 0; }
    p.presence_penalty = 0.0f; p.frequency_penalty = 0.3f;   /* 20 - 0.3 n: still first after 1, second after 2 */
    if (!rl_sampler_init(&s, &p, V)) { snprintf(error, cap, "sampler init failed"); return 0; }
    rl_sampler_accept(&s, 777u);
    ok = rl_sampler_sample(&s, logits) == 777u;
    rl_sampler_accept(&s, 777u);
    ok = ok && rl_sampler_sample(&s, logits) == 4000u;
    rl_sampler_free(&s);
    if (!ok) { snprintf(error, cap, "frequency penalty must grow with the count"); return 0; }
    return 1;
}

static void digest_row(const char *label, uint32_t type, const uint8_t *row, uint32_t ncols, const uint8_t *grid) {
    float *y = (float *)malloc((size_t)ncols * sizeof(float));
    if (!y || !rl_quant_dequant_row(type, row, ncols, grid, y)) { printf("%s: dequant unsupported\n", label); free(y); return; }
    double sum = 0.0, abs_sum = 0.0;
    for (uint32_t i = 0; i < ncols; ++i) { sum += y[i]; abs_sum += fabs(y[i]); }
    printf("%s: type=%s sum=%.9g abs_sum=%.9g first=[%.9g %.9g %.9g %.9g] last=%.9g\n",
        label, rl_gguf_type_name(type), sum, abs_sum, y[0], y[1], y[2], y[3], y[ncols - 1]);
    float *x = (float *)malloc((size_t)ncols * sizeof(float));
    for (uint32_t i = 0; i < ncols; ++i) x[i] = (float)(((int)((i * 7u + 3u) % 31u) - 15) / 16.0);
    double dot = 0.0, ref = 0.0;
    rl_quant_row_dot(type, row, x, ncols, grid, &dot);
    for (uint32_t i = 0; i < ncols; ++i) ref += (double)y[i] * x[i];
    printf("%s: dot=%.9g dequant_dot=%.9g delta=%.3e\n", label, dot, ref, dot - ref);
    free(x); free(y);
}

int main(int argc, char **argv) {
    char error[512] = {0};
    if (!rl_quant_selftest(error, sizeof(error))) { fprintf(stderr, "quant selftest failed: %s\n", error); return 1; }
    printf("quant selftest        : OK (Q8_0 Q2_K Q4_K Q5_K Q6_K IQ2_XXS)\n");
    if (!rl_iq3_selftest(error, sizeof(error))) { fprintf(stderr, "IQ3 selftest failed: %s\n", error); return 1; }
    printf("IQ3 selftest          : OK (IQ3_XXS IQ3_S IQ2_S IQ4_XS block sizes, codebooks, decode)\n");
    {   /* dev36: the routed-expert Q4_K group decoder equals the dense Q4_K dequantizer bit for bit */
        uint8_t blk[144];
        uint32_t st = 12345u;
        for (int i = 0; i < 144; ++i) { st = st * 1103515245u + 12345u; blk[i] = (uint8_t)(st >> 16); }
        blk[0] = 0x00; blk[1] = 0x1c; blk[2] = 0x00; blk[3] = 0x18;   /* d = 2^-8, dmin = 2^-9: finite */
        float ref[256], v[8];
        if (!rl_quant_dequant_row(12u, blk, 256u, NULL, ref)) { fprintf(stderr, "Q4_K dequant failed\n"); return 1; }
        for (uint32_t g = 0; g < 32u; ++g) {
            rl_iq3_group8(12u, blk, g, v);
            if (memcmp(v, ref + 8u * g, sizeof(v)) != 0) { fprintf(stderr, "Q4_K expert group %u differs from the dense dequantizer\n", g); return 1; }
        }
        printf("Q4_K expert decoder   : OK (bit-identical to the dense Q4_K dequantizer)\n");
    }
    {   /* dev45: the Q8_0 expert decoder (eight 34-byte blocks per 256 values) equals the dense Q8_0 dequantizer */
        uint8_t blk[272];
        uint32_t st = 777u;
        for (int i = 0; i < 272; ++i) { st = st * 1103515245u + 12345u; blk[i] = (uint8_t)(st >> 16); }
        for (int b = 0; b < 8; ++b) { blk[34 * b] = 0x00; blk[34 * b + 1] = 0x1c; }   /* d = 2^-8 */
        float ref[256], v[8];
        if (!rl_quant_dequant_row(8u, blk, 256u, NULL, ref)) { fprintf(stderr, "Q8_0 dequant failed\n"); return 1; }
        for (uint32_t g = 0; g < 32u; ++g) {
            rl_iq3_group8(8u, blk, g, v);
            if (memcmp(v, ref + 8u * g, sizeof(v)) != 0) { fprintf(stderr, "Q8_0 expert group %u differs from the dense dequantizer\n", g); return 1; }
        }
        printf("Q8_0 expert decoder   : OK (bit-identical to the dense Q8_0 dequantizer)\n");
    }
    for (int pass = 0; pass < 2; ++pass) {   /* dev86: the Q5_K and Q6_K expert decoders equal the dense dequantizers bit for bit */
        const uint32_t type = pass ? 14u : 13u, bytes = pass ? 210u : 176u;
        float ref[256], v[8];
        for (uint32_t trial = 0; trial < 64u; ++trial) {
            uint8_t blk[210];
            uint32_t st = 4242u + trial * 7919u + type;
            for (uint32_t i = 0; i < bytes; ++i) { st = st * 1103515245u + 12345u; blk[i] = (uint8_t)(st >> 16); }
            if (pass) { blk[208] = 0x00; blk[209] = 0x1c; } else { blk[0] = 0x00; blk[1] = 0x1c; blk[2] = 0x00; blk[3] = 0x18; }   /* finite scales */
            if (!rl_quant_dequant_row(type, blk, 256u, NULL, ref)) { fprintf(stderr, "dense dequant of type %u failed\n", type); return 1; }
            for (uint32_t g = 0; g < 32u; ++g) {
                rl_iq3_group8(type, blk, g, v);
                if (memcmp(v, ref + 8u * g, sizeof(v)) != 0) { fprintf(stderr, "%s expert group %u differs from the dense dequantizer\n", pass ? "Q6_K" : "Q5_K", g); return 1; }
            }
        }
        printf("%s expert decoder   : OK (bit-identical to the dense %s dequantizer, 64 random blocks)\n", pass ? "Q6_K" : "Q5_K", pass ? "Q6_K" : "Q5_K");
    }
    {   /* dev86: the IQ2_XXS expert decoder (ISTA-DASLab's Qwen4 files) equals the dense dequantizer bit for bit, and the
         * row dot without a caller's codebook equals the one with it */
        uint8_t grid[RL_IQ2_XXS_GRID_COUNT];
        if (!rl_native_iq2_xxs_build_grid(grid, error, sizeof(error))) { fprintf(stderr, "IQ2_XXS grid: %s\n", error); return 1; }
        float ref[256], v[8], x[256];
        for (uint32_t i = 0; i < 256u; ++i) x[i] = (float)((int)(i * 37u % 101u) - 50) / 64.0f;
        for (uint32_t trial = 0; trial < 64u; ++trial) {
            uint8_t blk[66];
            uint32_t st = 9001u + trial * 7919u;
            for (uint32_t i = 0; i < 66u; ++i) { st = st * 1103515245u + 12345u; blk[i] = (uint8_t)(st >> 16); }
            blk[0] = 0x00; blk[1] = 0x20;   /* finite block scale */
            if (!rl_quant_dequant_row(16u, blk, 256u, grid, ref)) { fprintf(stderr, "dense IQ2_XXS dequant failed\n"); return 1; }
            for (uint32_t g = 0; g < 32u; ++g) {
                rl_iq3_group8(16u, blk, g, v);
                if (memcmp(v, ref + 8u * g, sizeof(v)) != 0) { fprintf(stderr, "IQ2_XXS expert group %u differs from the dense dequantizer\n", g); return 1; }
            }
            double a = 0.0, b = 0.0;
            if (!rl_quant_row_dot(16u, blk, x, 256u, NULL, &a) || !rl_iq3_row_dot(16u, blk, x, 256u, &b) || a != b) {
                fprintf(stderr, "IQ2_XXS row dot without a codebook differs (%.9g vs %.9g)\n", a, b); return 1;
            }
        }
        if (rl_iq3_block_bytes(16u) != 66u || !rl_iq3_group8_supported(16u) || rl_iq3_supported(16u)) { fprintf(stderr, "IQ2_XXS expert type not registered\n"); return 1; }
        printf("IQ2_XXS expert decoder: OK (bit-identical to the dense IQ2_XXS dequantizer, 64 random blocks)\n");
    }
    {   /* dev86: IQ2_XS and IQ1_M rows in the CPU reference, known blocks.
         * IQ2_XS: d = 1, index 0 (eight magnitudes 8), scale 0 -> 0.125 * 8 = 1; scale nibble 3 and sign field 1 -> -7, 7...
         * IQ1_M: d = 1 (nibbles 0x3c00 spread over the scale words), index 0 (eight -1), delta +1/8, scale 0 -> -0.875 */
        uint8_t xs[74] = {0}, m[56] = {0};
        float v[256];
        float x[256];
        for (uint32_t i = 0; i < 256u; ++i) x[i] = 1.0f;
        double dot = 0.0;
        xs[1] = 0x3c;
        int ok = rl_quant_dequant_row(17u, xs, 256u, NULL, v);
        for (uint32_t i = 0; ok && i < 256u; ++i) ok = v[i] == 1.0f;
        xs[66] = 0x03; xs[3] = 0x02;   /* first 16 values: scale 3; group 0: sign field 1 -> bit 0 and (odd parity) bit 7 */
        ok = ok && rl_quant_dequant_row(17u, xs, 256u, NULL, v) && v[0] == -7.0f && v[1] == 7.0f && v[7] == -7.0f && v[8] == 7.0f && v[16] == 1.0f;
        ok = ok && rl_quant_row_dot(17u, xs, x, 256u, NULL, &dot) && dot == 240.0 + 16.0 * 7.0 - 4.0 * 7.0;
        if (!ok) { fprintf(stderr, "IQ2_XS CPU row decode wrong (%g %g %g, dot %g)\n", (double)v[0], (double)v[1], (double)v[16], dot); return 1; }
        m[53] = 0xc0; m[55] = 0x30;
        ok = rl_quant_dequant_row(29u, m, 256u, NULL, v);
        for (uint32_t i = 0; ok && i < 256u; ++i) ok = v[i] == -0.875f;
        m[32] = 0x08; m[48] = 0x01;    /* group 0: delta -1/8; groups 0 and 1: scale 1 -> 3 * (-1 - 0.125), 3 * (-1 + 0.125) */
        ok = ok && rl_quant_dequant_row(29u, m, 256u, NULL, v) && v[0] == -3.375f && v[8] == -2.625f && v[16] == -0.875f;
        ok = ok && rl_quant_row_dot(29u, m, x, 256u, NULL, &dot) && dot == 8.0 * -3.375 + 8.0 * -2.625 + 240.0 * -0.875;
        if (!ok) { fprintf(stderr, "IQ1_M CPU row decode wrong (%g %g %g, dot %g)\n", (double)v[0], (double)v[8], (double)v[16], dot); return 1; }
        printf("IQ2_XS / IQ1_M rows   : OK (known blocks, dequantized row and row dot)\n");
    }
    if (!synthetic_gguf_test(error, sizeof(error))) { fprintf(stderr, "synthetic GGUF test failed: %s\n", error); return 1; }
    printf("synthetic GGUF parse  : OK (token_type length mismatch rejected)\n");
    if (!sampler_selftest(error, sizeof(error))) { fprintf(stderr, "sampler selftest failed: %s\n", error); return 1; }
    printf("sampler selftest      : OK (greedy, top-k selection, top-p nucleus, min-p, distribution, penalties)\n");
    if (argc < 2) return 0;

    rl_gguf_model m;
    if (!rl_gguf_model_open(argv[1], &m, error, sizeof(error)) || !rl_gguf_model_map(&m, error, sizeof(error))) {
        fprintf(stderr, "open %s failed: %s\n", argv[1], error); return 1;
    }
    printf("arch=%s layers=%u embd=%u heads=%u/%u key=%u rope=%u experts=%u/%u ff_exp=%u ff_shexp=%u conv=%u state=%u group=%u rank=%u inner=%u eps=%.3g base=%.9g ctx=%u\n",
        m.architecture, m.n_layer, m.n_embd, m.n_head, m.n_head_kv, m.key_length, m.rope_dims, m.n_expert, m.n_expert_used,
        m.n_ff_exp, m.n_ff_shexp, m.ssm_conv, m.ssm_state, m.ssm_group, m.ssm_dt_rank, m.ssm_inner, m.rms_eps, m.rope_freq_base, m.context_length);
    printf("tokenizer=%s pre=%s vocab=%u merges=%u eos=%d bos=%d pad=%d add_bos=%d types=%s template=%zu bytes\n",
        m.tokenizer_model, m.tokenizer_pre, m.vocab_count, m.merge_count, m.eos_id, m.bos_id, m.pad_id, m.add_bos,
        m.token_types ? "yes" : "no", m.chat_template ? strlen(m.chat_template) : 0u);
    printf("tensors=%" PRIu64 " data_base=%" PRIu64 " file=%" PRIu64 "\n", m.tensor_count, m.data_base, m.file_size);
    uint8_t grid[RL_IQ2_XXS_GRID_COUNT];
    rl_native_iq2_xxs_build_grid(grid, error, sizeof(error));
    const char *names[] = {"token_embd.weight", "output.weight", "output_norm.weight", "blk.0.ssm_out.weight", "blk.3.attn_k.weight", "blk.0.ffn_gate_shexp.weight", "blk.0.ssm_ba.weight", "blk.0.attn_qkv.weight"};
    const uint32_t rows[] = {0u, 151645u, 0u, 5u, 7u, 3u, 1u, 9u};
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
        const rl_gguf_tensor *t = rl_gguf_find(&m, names[i]);
        if (!t) { printf("%s: missing\n", names[i]); continue; }
        const uint32_t ncols = (uint32_t)t->shape[0];
        const size_t rb = rl_gguf_row_bytes(t->ggml_type, ncols);
        char label[160];
        snprintf(label, sizeof(label), "%s[row %u]", names[i], rows[i]);
        digest_row(label, t->ggml_type, rl_gguf_tensor_data(&m, t) + (size_t)rows[i] * rb, ncols, grid);
    }
    rl_gguf_model_close(&m);
    return 0;
}
