#define _DARWIN_C_SOURCE 1   /* mkdtemp */
#include "redlite_native_qwen4_fixture.h"
#include "redlite_native_gguf_dir.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct { uint8_t *p; size_t len, cap; } buf;

static void put(buf *b, const void *src, size_t n) {
    if (b->len + n > b->cap) {
        while (b->len + n > b->cap) b->cap = b->cap ? b->cap * 2u : 4096u;
        b->p = (uint8_t *)realloc(b->p, b->cap);
        if (!b->p) { fprintf(stderr, "out of memory\n"); exit(2); }
    }
    if (src) memcpy(b->p + b->len, src, n); else memset(b->p + b->len, 0, n);
    b->len += n;
}
static void put_u32(buf *b, uint32_t v) { put(b, &v, 4u); }   /* the fixture is written on the little-endian hosts we build for */
static void put_u64(buf *b, uint64_t v) { put(b, &v, 8u); }
static void put_str(buf *b, const char *s) { put_u64(b, strlen(s)); put(b, s, strlen(s)); }

static buf meta, dir, data;
static uint64_t n_kv, n_tensors;
static uint32_t lcg = 12345u;

static float rnd(void) { lcg = lcg * 1664525u + 1013904223u; return (float)(lcg >> 8) / 16777216.0f - 0.5f; }

static void kv_u32(const char *k, uint32_t v) { put_str(&meta, k); put_u32(&meta, 4u); put_u32(&meta, v); ++n_kv; }
static void kv_f32(const char *k, float v) { put_str(&meta, k); put_u32(&meta, 6u); put(&meta, &v, 4u); ++n_kv; }
static void kv_str(const char *k, const char *v) { put_str(&meta, k); put_u32(&meta, 8u); put_str(&meta, v); ++n_kv; }
static void kv_arr(const char *k, uint32_t type, const uint64_t *v, uint32_t n) {   /* type: 4 u32, 5 i32, 7 bool, 10 u64 */
    put_str(&meta, k); put_u32(&meta, 9u); put_u32(&meta, type); put_u64(&meta, n);
    for (uint32_t i = 0; i < n; ++i) put(&meta, &v[i], type == 10u ? 8u : type == 7u ? 1u : 4u);
    ++n_kv;
}

/* float32 -> IEEE half, for the positive normal block scales written here */
static uint16_t f16_bits(float v) {
    uint32_t b;
    memcpy(&b, &v, 4u);
    const int e = (int)((b >> 23) & 255u) - 127 + 15;
    if (e <= 0) return 0u;
    if (e >= 31) return 0x7bffu;
    return (uint16_t)(((b >> 16) & 0x8000u) | ((uint32_t)e << 10) | ((b >> 13) & 0x3ffu));
}
static void put_half(uint8_t *p, float v) { const uint16_t h = f16_bits(v); p[0] = (uint8_t)h; p[1] = (uint8_t)(h >> 8); }

/* One row of `cols` values of a quantized type: random payload bits, block scales so that |w| stays near `scale`. */
static void quant_row(uint32_t type, uint32_t cols, float scale, uint8_t *row, size_t bytes) {
    for (size_t i = 0; i < bytes; ++i) { lcg = lcg * 1664525u + 1013904223u; row[i] = (uint8_t)(lcg >> 16); }
    if (type == 8u) { for (uint32_t b = 0; b < cols / 32u; ++b) put_half(row + (size_t)b * 34u, scale / 254.0f); return; }
    if (type == 20u) { for (uint32_t b = 0; b < cols / 32u; ++b) put_half(row + (size_t)b * 18u, scale / 254.0f); return; }
    const size_t bb = bytes / (cols / 256u);
    for (uint32_t b = 0; b < cols / 256u; ++b) {
        uint8_t *bp = row + (size_t)b * bb;
        switch (type) {
            case 12u: put_half(bp, scale / 945.0f); put_half(bp + 2, scale / 126.0f); break;    /* d * sc * q - dmin * m, about centred */
            case 13u: put_half(bp, scale / 1953.0f); put_half(bp + 2, scale / 126.0f); break;
            case 14u: put_half(bp + 208, scale / 4096.0f); break;                               /* d * int8 * (q - 32) */
            case 16u: case 17u: case 22u: put_half(bp, scale / 167.0f); break;
            case 18u: put_half(bp, scale / 480.0f); break;
            case 21u: put_half(bp, scale / 465.0f); break;
            case 23u: put_half(bp, scale / 4064.0f); break;
            case 29u: {   /* IQ1_M keeps its half scale in the top nibbles of four 16-bit words */
                const uint16_t h = f16_bits(scale / 17.0f);
                for (uint32_t i = 0; i < 4u; ++i) bp[48u + 2u * i + 1u] = (uint8_t)((bp[48u + 2u * i + 1u] & 0x0fu) | (((h >> (4u * i)) & 15u) << 4));
                break;
            }
            default: break;
        }
    }
}

/* A tensor [d0, d1, d2] (d = 0 ends the shape) of a GGML type: values around `center` with spread `scale` (F32, F16,
 * BF16), or random quantized rows of about that spread. */
static void tensor(const char *name, uint32_t type, uint64_t d0, uint64_t d1, uint64_t d2, float center, float scale) {
    put_str(&dir, name);
    put_u32(&dir, d2 ? 3u : d1 ? 2u : 1u);
    put_u64(&dir, d0); if (d1) put_u64(&dir, d1); if (d2) put_u64(&dir, d2);
    put_u32(&dir, type);
    while (data.len % 32u) put(&data, "", 1u);
    put_u64(&dir, data.len);
    const uint64_t rows = (d1 ? d1 : 1u) * (d2 ? d2 : 1u), n = d0 * rows;
    ++n_tensors;
    if (type == 0u) { for (uint64_t i = 0; i < n; ++i) { const float v = center + scale * rnd(); put(&data, &v, 4u); } return; }
    if (type == 1u || type == 30u) {
        for (uint64_t i = 0; i < n; ++i) {
            const float v = center + scale * rnd();
            uint32_t bits;
            memcpy(&bits, &v, 4u);
            const uint16_t h = type == 30u ? (uint16_t)(bits >> 16) : (uint16_t)(f16_bits(v < 0.0f ? -v : v) | (v < 0.0f ? 0x8000u : 0u));
            put(&data, &h, 2u);
        }
        return;
    }
    const size_t rb = rl_gguf_row_bytes(type, d0);
    if (!rb) { fprintf(stderr, "fixture: %s cannot have type %u with %llu columns\n", name, type, (unsigned long long)d0); exit(2); }
    for (uint64_t r = 0; r < rows; ++r) {
        const size_t at = data.len;
        put(&data, NULL, rb);
        quant_row(type, (uint32_t)d0, scale, data.p + at, rb);
    }
}

static void layer_tensor(uint32_t l, const char *suffix, uint32_t type, uint64_t d0, uint64_t d1, uint64_t d2, float center, float scale) {
    char name[96];
    snprintf(name, sizeof(name), "blk.%u.%s", l, suffix);
    tensor(name, type, d0, d1, d2, center, scale);
}

void rl_qwen4_fixture_expert_types(uint32_t layer, uint32_t *gate_up, uint32_t *down) {
    /* the pairs of Unsloth's UD-Q4_K_XL, UD-IQ3_XXS and UD-Q6_K_XL, then pairs of ISTA-DASLab's GSQ-RCO builds, then
     * UD-Q4_K_XL's layers 16-23 */
    static const uint32_t pairs[15][2] = { {12u, 13u}, {13u, 14u}, {14u, 14u}, {18u, 21u}, {23u, 12u}, {21u, 23u}, {8u, 8u},
                                           {22u, 21u}, {16u, 21u}, {29u, 21u}, {17u, 21u}, {21u, 21u}, {16u, 22u}, {21u, 18u},
                                           {12u, 14u} };
    *gate_up = pairs[layer % 15u][0]; *down = pairs[layer % 15u][1];
}

/* The tensors of block l: hyper-connections, the MoE FFN, and a Gated DeltaNet (with the n-gram embedding on its
 * layer) or an attention layer with its indexer. */
static void block_tensors(const rl_qwen4_fixture *f, uint32_t l, int attn) {
    const uint32_t q = f->quant ? 1u : 0u;
    const uint32_t T_DENSE = q ? 8u : 0u, T_BF16 = q ? 30u : 0u;
    const uint64_t H = f->hidden, W = (uint64_t)f->hc * H, FF = f->ffn, S = f->d_state;
    static const char *const hc[2] = {"attn", "ffn"};
    uint32_t gt = 0u, dt = 0u;
    if (q) rl_qwen4_fixture_expert_types(l, &gt, &dt);
    /* the large matrices cycle through the types ISTA-DASLab's builds give them per layer (Unsloth: Q8_0, Q6_K);
     * the small ones alternate between Unsloth's Q8_0 and ISTA-DASLab's BF16 */
    static const uint32_t cycle[5] = {8u, 14u, 13u, 12u, 23u};
    const uint32_t T_BIG = q ? cycle[l % 5u] : 0u, T_BIG2 = q ? cycle[(l + 2u) % 5u] : 0u, T_SMALL = q ? (l & 1u ? 30u : 8u) : 0u;
    for (int i = 0; i < 2; ++i) {
        char s[64];
        snprintf(s, sizeof(s), "hc_%s_norm.weight", hc[i]); layer_tensor(l, s, 0u, W, 0, 0, 1.0f, 0.2f);
        snprintf(s, sizeof(s), "hc_%s_down_inject.weight", hc[i]); layer_tensor(l, s, T_DENSE, W, (uint64_t)f->rank + f->hc, 0, 0.0f, 0.5f);
        snprintf(s, sizeof(s), "hc_%s_up.weight", hc[i]); layer_tensor(l, s, T_DENSE, f->rank, W, 0, 0.0f, 0.5f);
    }
    layer_tensor(l, "ffn_gate_inp.weight", 0u, H, f->n_expert, 0, 0.0f, 1.0f);
    layer_tensor(l, "ffn_gate_exps.weight", gt, H, FF, f->n_expert, 0.0f, 0.5f);
    layer_tensor(l, "ffn_up_exps.weight", gt, H, FF, f->n_expert, 0.0f, 0.5f);
    layer_tensor(l, "ffn_down_exps.weight", dt, FF, H, f->n_expert, 0.0f, 0.5f);
    layer_tensor(l, "ffn_gate_shexp.weight", T_DENSE, H, FF, 0, 0.0f, 0.5f);
    layer_tensor(l, "ffn_up_shexp.weight", T_DENSE, H, FF, 0, 0.0f, 0.5f);
    layer_tensor(l, "ffn_down_shexp.weight", T_DENSE, FF, H, 0, 0.0f, 0.5f);
    layer_tensor(l, "ffn_gate_inp_shexp.weight", 0u, H, 0, 0, 0.0f, 0.5f);
    if (!attn) {   /* Gated DeltaNet */
        const uint64_t channels = 2u * S * f->n_k + S * f->n_v;
        layer_tensor(l, "attn_qkv_gate.weight", T_BIG, H, channels + S * f->n_v, 0, 0.0f, 0.5f);
        layer_tensor(l, "ssm_beta_alpha.weight", T_SMALL, H, 2u * (uint64_t)f->n_v, 0, 0.0f, 0.5f);
        layer_tensor(l, "ssm_out.weight", T_BIG2, S * f->n_v, H, 0, 0.0f, 0.5f);
        layer_tensor(l, "ssm_conv1d.weight", 0u, f->d_conv, channels, 0, 0.0f, 1.0f);
        layer_tensor(l, "ssm_dt.bias", 0u, f->n_v, 0, 0, 0.0f, 1.0f);
        layer_tensor(l, "ssm_a", 0u, f->n_v, 0, 0, -0.5f, 0.5f);
        layer_tensor(l, "ssm_norm.weight", 0u, S, 0, 0, 1.0f, 0.2f);
        if (l == f->ple_layer) {
            layer_tensor(l, "ple_key.weight", T_BF16, H, W, 0, 0.0f, 0.5f);
            layer_tensor(l, "ple_value.weight", T_BF16, H, H, 0, 0.0f, 0.5f);
            layer_tensor(l, "ple_norm_key.weight", 0u, W, 0, 0, 1.0f, 0.2f);
            layer_tensor(l, "ple_norm_query.weight", 0u, W, 0, 0, 1.0f, 0.2f);
            layer_tensor(l, "ple_norm_conv.weight", 0u, W, 0, 0, 1.0f, 0.2f);
            layer_tensor(l, "ple_conv1d.weight", q ? 1u : 0u, 4u, W, 0, 0.0f, 1.0f);
        }
    } else {                                /* attention and its indexer */
        const uint64_t D = f->head_dim;
        layer_tensor(l, "attn_q.weight", T_BIG, H, 2u * D * f->n_head, 0, 0.0f, 0.5f);
        layer_tensor(l, "attn_k.weight", T_SMALL, H, D * f->n_head_kv, 0, 0.0f, 0.5f);
        layer_tensor(l, "attn_v.weight", T_SMALL, H, D * f->n_head_kv, 0, 0.0f, 0.5f);
        layer_tensor(l, "attn_output.weight", T_BIG2, D * f->n_head, H, 0, 0.0f, 0.5f);
        layer_tensor(l, "attn_q_norm.weight", 0u, D, 0, 0, 1.0f, 0.2f);
        layer_tensor(l, "attn_k_norm.weight", 0u, D, 0, 0, 1.0f, 0.2f);
        layer_tensor(l, "indexer.q_proj.weight", T_BF16, H, (uint64_t)f->idx_heads * f->idx_dim, 0, 0.0f, 0.5f);
        layer_tensor(l, "indexer.k_proj.weight", T_BF16, H, f->idx_dim, 0, 0.0f, 0.5f);
        layer_tensor(l, "indexer.q_norm.weight", 0u, f->idx_dim, 0, 0, 1.0f, 0.2f);
        layer_tensor(l, "indexer.k_norm.weight", 0u, f->idx_dim, 0, 0, 1.0f, 0.2f);
    }
}

int rl_qwen4_fixture_write(const char *path, const char *arch, const rl_qwen4_fixture *f, size_t cut) {
    meta.len = dir.len = data.len = 0; n_kv = n_tensors = 0; lcg = 12345u;
    const uint32_t q = f->quant ? 1u : 0u;
    const uint32_t T_DENSE = q ? 8u : 0u, T_BF16 = q ? 30u : 0u, T_EMB = q ? 20u : 0u;
    const uint64_t H = f->hidden, W = (uint64_t)f->hc * H;
    const uint32_t n_block = f->n_layer + 1u;
    if (n_block > 128u || f->ple_layer >= f->n_layer || !f->attn_every) return 0;
    char key[96];
#define K(name) (snprintf(key, sizeof(key), "%s.%s", arch, name), key)
    kv_str("general.architecture", arch);
    kv_u32("general.alignment", 32u);
    kv_u32(K("block_count"), n_block);
    kv_u32(K("nextn_predict_layers"), 1u);
    kv_u32(K("embedding_length"), f->hidden);
    if (f->context_length) kv_u32(K("context_length"), f->context_length);
    kv_u32(K("expert_count"), f->n_expert); kv_u32(K("expert_used_count"), f->top_k);
    kv_u32(K("expert_feed_forward_length"), f->ffn); kv_u32(K("expert_shared_feed_forward_length"), f->ffn);
    kv_u32(K("attention.head_count"), f->n_head); kv_u32(K("attention.head_count_kv"), f->n_head_kv); kv_u32(K("attention.key_length"), f->head_dim);
    kv_u32(K("rope.dimension_count"), f->rope);
    kv_u32(K("ssm.conv_kernel"), f->d_conv); kv_u32(K("ssm.state_size"), f->d_state); kv_u32(K("ssm.group_count"), f->n_k); kv_u32(K("ssm.time_step_rank"), f->n_v);
    kv_f32(K("attention.layer_norm_rms_epsilon"), 1e-6f);
    kv_f32(K("rope.freq_base"), 10000.0f);
    kv_u32(K("hyper_connection.count"), f->hc); kv_u32(K("hyper_connection.low_rank"), f->rank);
    kv_u32(K("attention.indexer.head_count"), f->idx_heads); kv_u32(K("attention.indexer.key_length"), f->idx_dim); kv_u32(K("attention.indexer.top_k"), f->idx_top_k);
    kv_u32(K("ple.ngram_size"), 3u); kv_u32(K("ple.heads_per_ngram"), 2u); kv_u32(K("ple.conv_kernel"), 4u); kv_u32(K("ple.eos_token_id"), 1u);
    kv_u32(K("embedding_length_per_layer_input"), f->ple_dim);
    { const uint64_t v[1] = {f->ple_layer}; kv_arr(K("ple.layers"), 4u, v, 1u); }
    { const uint64_t v[3] = {3, 5, 7}; kv_arr(K("ple.layer_multipliers"), 10u, v, 3u); }
    { const uint64_t r = f->ple_rows, v[4] = {0, r, 2u * r, 3u * r}; kv_arr(K("ple.head_offsets"), 10u, v, 4u); }
    { const uint64_t r = f->ple_rows, v[4] = {r, r, r, r}; kv_arr(K("ple.head_vocab_sizes"), 10u, v, 4u); }
    {
        uint64_t rec[128], ratio[128];
        for (uint32_t l = 0; l < n_block; ++l) {
            const int attn = l < f->n_layer ? (l + 1u) % f->attn_every == 0u : f->mtp != 0;
            rec[l] = attn ? 0u : 1u; ratio[l] = attn ? f->kpool : 0u;
        }
        kv_arr(K("attention.recurrent_layers"), 7u, rec, n_block);
        kv_arr(K("attention.compress_ratios"), 4u, ratio, n_block);
    }
#undef K
    {
        /* A tokenizer for the text commands (redlite-qwen4 selftest): gpt2 BPE with the "qwen4" pre-tokenizer. Control
         * tokens first (id 1 = <|im_end|> = EOS, as ple.eos_token_id), byte tokens (\n and space as the GPT-2 byte
         * alphabet writes them, 0xCC 0x81 = U+0301 COMBINING ACUTE ACCENT), four words, [PADn] up to the vocabulary. */
        static const char *const tok[] = { "<|endoftext|>", "<|im_end|>", "<|im_start|>", "<think>", "</think>",
            "\xC4\x8A", "\xC4\xA0", "a", "b", "c", "e", "\xC3\x8C", "\xC4\xA3", "!", "ab", "abc", "e\xC3\x8C", "!\xC3\x8C" };
        static const char *const merges[] = { "a b", "e \xC3\x8C", "! \xC3\x8C" };
        const uint32_t n_tok = (uint32_t)(sizeof(tok) / sizeof(tok[0]));
        uint64_t *types = (uint64_t *)malloc((size_t)f->vocab * sizeof(uint64_t));
        if (!types) return 0;
        kv_str("tokenizer.ggml.model", "gpt2"); kv_str("tokenizer.ggml.pre", "qwen4");
        put_str(&meta, "tokenizer.ggml.tokens"); put_u32(&meta, 9u); put_u32(&meta, 8u); put_u64(&meta, f->vocab); ++n_kv;
        for (uint32_t i = 0; i < f->vocab; ++i) {
            char pad[24];
            snprintf(pad, sizeof(pad), "[PAD%u]", i);
            put_str(&meta, i < n_tok ? tok[i] : pad);
            types[i] = i < 5u ? 3u : i < n_tok ? 1u : 5u;   /* control, normal, unused */
        }
        kv_arr("tokenizer.ggml.token_type", 5u, types, f->vocab);
        free(types);
        put_str(&meta, "tokenizer.ggml.merges"); put_u32(&meta, 9u); put_u32(&meta, 8u); put_u64(&meta, 3u); ++n_kv;
        for (uint32_t i = 0; i < 3u; ++i) put_str(&meta, merges[i]);
        kv_u32("tokenizer.ggml.eos_token_id", 1u);
    }
    tensor("token_embd.weight", T_EMB, H, f->vocab, 0, 0.0f, 1.0f);
    tensor("output.weight", q ? 14u : 0u, H, f->vocab, 0, 0.0f, 1.0f);
    tensor("output_hc_norm.weight", 0u, W, 0, 0, 1.0f, 0.2f);
    tensor("output_hc_down.weight", T_BF16, W, f->rank, 0, 0.0f, 0.5f);
    tensor("output_hc_up.weight", T_DENSE, f->rank, W, 0, 0.0f, 0.5f);
    tensor("per_layer_token_embd.weight", T_EMB, f->ple_dim, 4u * (uint64_t)f->ple_rows, 0, 0.0f, 1.0f);
    for (uint32_t l = 0; l < f->n_layer; ++l) block_tensors(f, l, (l + 1u) % f->attn_every == 0u);
    if (f->mtp) {   /* the MTP block: an attention layer and its FFN, fed by eh_proj, read out by its own hc mixer */
        const uint32_t l = f->n_layer;
        block_tensors(f, l, 1);
        layer_tensor(l, "nextn.eh_proj.weight", T_DENSE, 2u * H, H, 0, 0.0f, 0.5f);
        layer_tensor(l, "nextn.enorm.weight", 0u, H, 0, 0, 1.0f, 0.2f);
        layer_tensor(l, "nextn.hnorm.weight", 0u, W, 0, 0, 1.0f, 0.2f);
        layer_tensor(l, "nextn.hc_head_norm.weight", 0u, W, 0, 0, 1.0f, 0.2f);
        layer_tensor(l, "nextn.hc_head_down.weight", T_BF16, W, f->rank, 0, 0.0f, 0.5f);
        layer_tensor(l, "nextn.hc_head_up.weight", T_DENSE, f->rank, W, 0, 0.0f, 0.5f);
    }

    buf out = {0};
    put(&out, "GGUF", 4u); put_u32(&out, 3u); put_u64(&out, n_tensors); put_u64(&out, n_kv);
    put(&out, meta.p, meta.len); put(&out, dir.p, dir.len);
    while (out.len % 32u) put(&out, "", 1u);
    put(&out, data.p, data.len);
    const size_t n = cut && cut < out.len ? cut : out.len;
    FILE *fp = fopen(path, "wb");
    const int ok = fp && fwrite(out.p, 1u, n, fp) == n;
    if (fp) fclose(fp);
    free(out.p);
    free(meta.p); free(dir.p); free(data.p);
    memset(&meta, 0, sizeof(meta)); memset(&dir, 0, sizeof(dir)); memset(&data, 0, sizeof(data));
    return ok;
}

int rl_qwen4_fixture_temp_path(char *path, size_t cap) {
    char dir[] = "/tmp/redlite-qwen4-XXXXXX";
    if (!path || cap < sizeof(dir) + 16u || !mkdtemp(dir)) return 0;
    snprintf(path, cap, "%s/fixture.gguf", dir);
    return 1;
}

void rl_qwen4_fixture_temp_remove(const char *path) {
    char dir[256];
    const char *slash = path ? strrchr(path, '/') : NULL;
    if (!slash || (size_t)(slash - path) >= sizeof(dir)) return;
    unlink(path);
    memcpy(dir, path, (size_t)(slash - path));
    dir[slash - path] = '\0';
    rmdir(dir);
}
