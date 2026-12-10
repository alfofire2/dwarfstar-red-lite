/*
 * dev86: model-free test of the Qwen4 CPU reference. It writes a tiny synthetic "qwen4exp" GGUF (one Gated DeltaNet
 * layer carrying the n-gram embedding, one attention layer, one MTP block that must be ignored; F32 tensors) and
 * checks what can be checked without an oracle: the reader and its rejections, determinism across a reset, and the
 * number of tokens the attention selects once there are more finished blocks than the indexer keeps.
 * The numbers themselves are checked against llama.cpp on the real model (redlite-qwen4 parity).
 */

#include "redlite_native_qwen4.h"
#include "redlite_native_gguf_dir.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { H = 16, HC = 2, W = HC * H, RANK = 4, VOCAB = 12, NE = 4, TOPK = 2, FF = 8, NH = 2, NKV = 1, HD = 8, ROPE = 4,
       IDXH = 2, IDXD = 4, IDX_TOPK = 8, KPOOL = 2, DCONV = 4, DS = 4, NK = 2, NV = 4, PLE_ROWS = 20, PLE_DIM = 4, STEPS = 24 };

typedef struct { uint8_t *p; size_t len, cap; } buf;

static void put(buf *b, const void *src, size_t n) {
    if (b->len + n > b->cap) {
        while (b->len + n > b->cap) b->cap = b->cap ? b->cap * 2u : 4096u;
        b->p = (uint8_t *)realloc(b->p, b->cap);
        if (!b->p) { fprintf(stderr, "out of memory\n"); exit(2); }
    }
    memcpy(b->p + b->len, src, n);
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
static void kv_arr(const char *k, uint32_t type, const uint64_t *v, uint32_t n) {   /* type: 4 u32, 7 bool, 10 u64 */
    put_str(&meta, k); put_u32(&meta, 9u); put_u32(&meta, type); put_u64(&meta, n);
    for (uint32_t i = 0; i < n; ++i) put(&meta, &v[i], type == 10u ? 8u : type == 7u ? 1u : 4u);
    ++n_kv;
}

/* An F32 tensor [d0, d1, d2] (d = 0 ends the shape): values around `center` with spread `scale`. */
static void tensor(const char *name, uint64_t d0, uint64_t d1, uint64_t d2, float center, float scale) {
    put_str(&dir, name);
    put_u32(&dir, d2 ? 3u : d1 ? 2u : 1u);
    put_u64(&dir, d0); if (d1) put_u64(&dir, d1); if (d2) put_u64(&dir, d2);
    put_u32(&dir, 0u);
    while (data.len % 32u) put(&data, "", 1u);
    put_u64(&dir, data.len);
    const uint64_t n = d0 * (d1 ? d1 : 1u) * (d2 ? d2 : 1u);
    for (uint64_t i = 0; i < n; ++i) { const float v = center + scale * rnd(); put(&data, &v, 4u); }
    ++n_tensors;
}

static void layer_tensor(int l, const char *suffix, uint64_t d0, uint64_t d1, uint64_t d2, float center, float scale) {
    char name[96];
    snprintf(name, sizeof(name), "blk.%d.%s", l, suffix);
    tensor(name, d0, d1, d2, center, scale);
}

static int write_fixture(const char *path, const char *arch, size_t cut) {
    meta.len = dir.len = data.len = 0; n_kv = n_tensors = 0; lcg = 12345u;
    char key[96];
#define K(name) (snprintf(key, sizeof(key), "%s.%s", arch, name), key)
    kv_str("general.architecture", arch);
    kv_u32("general.alignment", 32u);
    kv_u32(K("block_count"), 3u);
    kv_u32(K("nextn_predict_layers"), 1u);
    kv_u32(K("embedding_length"), H);
    kv_u32(K("expert_count"), NE); kv_u32(K("expert_used_count"), TOPK);
    kv_u32(K("expert_feed_forward_length"), FF); kv_u32(K("expert_shared_feed_forward_length"), FF);
    kv_u32(K("attention.head_count"), NH); kv_u32(K("attention.head_count_kv"), NKV); kv_u32(K("attention.key_length"), HD);
    kv_u32(K("rope.dimension_count"), ROPE);
    kv_u32(K("ssm.conv_kernel"), DCONV); kv_u32(K("ssm.state_size"), DS); kv_u32(K("ssm.group_count"), NK); kv_u32(K("ssm.time_step_rank"), NV);
    kv_f32(K("attention.layer_norm_rms_epsilon"), 1e-6f);
    kv_f32(K("rope.freq_base"), 10000.0f);
    kv_u32(K("hyper_connection.count"), HC); kv_u32(K("hyper_connection.low_rank"), RANK);
    kv_u32(K("attention.indexer.head_count"), IDXH); kv_u32(K("attention.indexer.key_length"), IDXD); kv_u32(K("attention.indexer.top_k"), IDX_TOPK);
    kv_u32(K("ple.ngram_size"), 3u); kv_u32(K("ple.heads_per_ngram"), 2u); kv_u32(K("ple.conv_kernel"), 4u); kv_u32(K("ple.eos_token_id"), 1u);
    kv_u32(K("embedding_length_per_layer_input"), PLE_DIM);
    { const uint64_t v[1] = {0}; kv_arr(K("ple.layers"), 4u, v, 1u); }
    { const uint64_t v[3] = {3, 5, 7}; kv_arr(K("ple.layer_multipliers"), 10u, v, 3u); }
    { const uint64_t v[4] = {0, 5, 10, 15}; kv_arr(K("ple.head_offsets"), 10u, v, 4u); }
    { const uint64_t v[4] = {5, 5, 5, 5}; kv_arr(K("ple.head_vocab_sizes"), 10u, v, 4u); }
    { const uint64_t v[3] = {1, 0, 1}; kv_arr(K("attention.recurrent_layers"), 7u, v, 3u); }
    { const uint64_t v[3] = {0, KPOOL, 0}; kv_arr(K("attention.compress_ratios"), 4u, v, 3u); }
#undef K
    tensor("token_embd.weight", H, VOCAB, 0, 0.0f, 1.0f);
    tensor("output.weight", H, VOCAB, 0, 0.0f, 1.0f);
    tensor("output_hc_norm.weight", W, 0, 0, 1.0f, 0.2f);
    tensor("output_hc_down.weight", W, RANK, 0, 0.0f, 0.5f);
    tensor("output_hc_up.weight", RANK, W, 0, 0.0f, 0.5f);
    tensor("per_layer_token_embd.weight", PLE_DIM, PLE_ROWS, 0, 0.0f, 1.0f);
    for (int l = 0; l < 2; ++l) {
        static const char *const hc[2] = {"attn", "ffn"};
        for (int i = 0; i < 2; ++i) {
            char s[64];
            snprintf(s, sizeof(s), "hc_%s_norm.weight", hc[i]); layer_tensor(l, s, W, 0, 0, 1.0f, 0.2f);
            snprintf(s, sizeof(s), "hc_%s_down_inject.weight", hc[i]); layer_tensor(l, s, W, RANK + HC, 0, 0.0f, 0.5f);
            snprintf(s, sizeof(s), "hc_%s_up.weight", hc[i]); layer_tensor(l, s, RANK, W, 0, 0.0f, 0.5f);
        }
        layer_tensor(l, "ffn_gate_inp.weight", H, NE, 0, 0.0f, 1.0f);
        layer_tensor(l, "ffn_gate_exps.weight", H, FF, NE, 0.0f, 0.5f);
        layer_tensor(l, "ffn_up_exps.weight", H, FF, NE, 0.0f, 0.5f);
        layer_tensor(l, "ffn_down_exps.weight", FF, H, NE, 0.0f, 0.5f);
        layer_tensor(l, "ffn_gate_shexp.weight", H, FF, 0, 0.0f, 0.5f);
        layer_tensor(l, "ffn_up_shexp.weight", H, FF, 0, 0.0f, 0.5f);
        layer_tensor(l, "ffn_down_shexp.weight", FF, H, 0, 0.0f, 0.5f);
        layer_tensor(l, "ffn_gate_inp_shexp.weight", H, 0, 0, 0.0f, 0.5f);
    }
    {   /* layer 0: Gated DeltaNet with the n-gram embedding */
        const uint64_t channels = 2u * DS * NK + DS * NV;
        layer_tensor(0, "attn_qkv_gate.weight", H, channels + DS * NV, 0, 0.0f, 0.5f);
        layer_tensor(0, "ssm_beta_alpha.weight", H, 2u * NV, 0, 0.0f, 0.5f);
        layer_tensor(0, "ssm_out.weight", DS * NV, H, 0, 0.0f, 0.5f);
        layer_tensor(0, "ssm_conv1d.weight", DCONV, channels, 0, 0.0f, 1.0f);
        layer_tensor(0, "ssm_dt.bias", NV, 0, 0, 0.0f, 1.0f);
        layer_tensor(0, "ssm_a", NV, 0, 0, -0.5f, 0.5f);
        layer_tensor(0, "ssm_norm.weight", DS, 0, 0, 1.0f, 0.2f);
        layer_tensor(0, "ple_key.weight", H, W, 0, 0.0f, 0.5f);
        layer_tensor(0, "ple_value.weight", H, H, 0, 0.0f, 0.5f);
        layer_tensor(0, "ple_norm_key.weight", W, 0, 0, 1.0f, 0.2f);
        layer_tensor(0, "ple_norm_query.weight", W, 0, 0, 1.0f, 0.2f);
        layer_tensor(0, "ple_norm_conv.weight", W, 0, 0, 1.0f, 0.2f);
        layer_tensor(0, "ple_conv1d.weight", 4u, W, 0, 0.0f, 1.0f);
    }
    /* layer 1: attention and its indexer */
    layer_tensor(1, "attn_q.weight", H, 2u * HD * NH, 0, 0.0f, 0.5f);
    layer_tensor(1, "attn_k.weight", H, HD * NKV, 0, 0.0f, 0.5f);
    layer_tensor(1, "attn_v.weight", H, HD * NKV, 0, 0.0f, 0.5f);
    layer_tensor(1, "attn_output.weight", HD * NH, H, 0, 0.0f, 0.5f);
    layer_tensor(1, "attn_q_norm.weight", HD, 0, 0, 1.0f, 0.2f);
    layer_tensor(1, "attn_k_norm.weight", HD, 0, 0, 1.0f, 0.2f);
    layer_tensor(1, "indexer.q_proj.weight", H, IDXH * IDXD, 0, 0.0f, 0.5f);
    layer_tensor(1, "indexer.k_proj.weight", H, IDXD, 0, 0.0f, 0.5f);
    layer_tensor(1, "indexer.q_norm.weight", IDXD, 0, 0, 1.0f, 0.2f);
    layer_tensor(1, "indexer.k_norm.weight", IDXD, 0, 0, 1.0f, 0.2f);

    buf out = {0};
    put(&out, "GGUF", 4u); put_u32(&out, 3u); put_u64(&out, n_tensors); put_u64(&out, n_kv);
    put(&out, meta.p, meta.len); put(&out, dir.p, dir.len);
    while (out.len % 32u) put(&out, "", 1u);
    put(&out, data.p, data.len);
    const size_t n = cut && cut < out.len ? cut : out.len;
    FILE *f = fopen(path, "wb");
    const int ok = f && fwrite(out.p, 1u, n, f) == n;
    if (f) fclose(f);
    free(out.p);
    return ok;
}

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "qwen4 offline test failed: " __VA_ARGS__); fprintf(stderr, "\n"); return 1; } } while (0)

int main(void) {
    char path[256], err[256] = "";
    snprintf(path, sizeof(path), "/tmp/redlite-qwen4-offline-%d.gguf", (int)getpid());
    CHECK(write_fixture(path, "qwen4exp", 0u), "cannot write %s", path);

    /* metadata arrays */
    uint64_t v[8];
    uint32_t n = 99;
    CHECK(rl_gguf_meta_u64s(path, "qwen4exp.ple.head_offsets", v, 8u, &n, err, sizeof(err)) && n == 4u && v[3] == 15u, "head_offsets: %s", err);
    CHECK(rl_gguf_meta_u64s(path, "qwen4exp.attention.recurrent_layers", v, 8u, &n, err, sizeof(err)) && n == 3u && v[0] == 1u && v[1] == 0u, "bool array");
    CHECK(rl_gguf_meta_u64s(path, "qwen4exp.missing", v, 8u, &n, err, sizeof(err)) && n == 0u, "a missing key must read as absent");
    CHECK(!rl_gguf_meta_u64s(path, "qwen4exp.ple.head_offsets", v, 3u, &n, err, sizeof(err)), "an array longer than the buffer must be refused");
    CHECK(!rl_gguf_meta_u64s(path, "general.architecture", v, 8u, &n, err, sizeof(err)), "a string must be refused");
    CHECK(!rl_gguf_meta_u64s(path, "qwen4exp.rope.freq_base", v, 8u, &n, err, sizeof(err)), "a float must be refused");

    rl_qwen4 *m = NULL;
    CHECK(rl_qwen4_open(path, NULL, STEPS, 2, &m, err, sizeof(err)), "open: %s", err);
    const rl_qwen4_info *in = rl_qwen4_get_info(m);
    CHECK(in->n_layer == 2u && in->recurrent[0] == 1u && in->recurrent[1] == 0u && in->hc == HC && in->kpool == KPOOL &&
          in->vocab == VOCAB && in->ple_heads == 4u && in->ple_layer == 0u && in->n_recurrent == 1u && in->n_attention == 1u, "audited layout");

    static float first[STEPS][VOCAB], logits[VOCAB];
    uint32_t tokens[STEPS];
    for (uint32_t i = 0; i < STEPS; ++i) tokens[i] = (i * 7u + 3u) % VOCAB;   /* visits the EOS id 1 too */
    for (int pass = 0; pass < 2; ++pass) {
        for (uint32_t i = 0; i < STEPS; ++i) {
            rl_qwen4_trace trace;
            memset(&trace, 0, sizeof(trace));
            CHECK(rl_qwen4_cpu_step(m, tokens[i], pass ? logits : first[i], &trace, err, sizeof(err)), "step %u: %s", i, err);
            /* every token while at most IDX_TOPK / KPOOL blocks are finished, then that many blocks plus the open one */
            const uint32_t n_vis = (i + 1u) / KPOOL, want = n_vis <= IDX_TOPK / KPOOL ? i + 1u : IDX_TOPK + (i + 1u - n_vis * KPOOL);
            CHECK(trace.attended == want, "position %u attends %u tokens, expected %u", i, trace.attended, want);
            for (uint32_t j = 0; j < VOCAB; ++j) CHECK(isfinite(first[i][j]), "logit %u of step %u is not finite", j, i);
            if (pass) CHECK(memcmp(logits, first[i], sizeof(logits)) == 0, "step %u differs after a reset", i);
        }
        CHECK(!rl_qwen4_cpu_step(m, 0u, logits, NULL, err, sizeof(err)), "a step past the context must be refused");
        rl_qwen4_reset(m);
    }
    CHECK(!rl_qwen4_cpu_step(m, VOCAB, logits, NULL, err, sizeof(err)), "a token outside the vocabulary must be refused");
    /* the sequence matters: the same last token after a different history gives different logits */
    for (uint32_t i = 0; i < 4u; ++i) CHECK(rl_qwen4_cpu_step(m, i == 3u ? tokens[3] : tokens[i] ^ 1u, logits, NULL, err, sizeof(err)), "step: %s", err);
    CHECK(memcmp(logits, first[3], sizeof(logits)) != 0, "the state does not reach the logits");
    rl_qwen4_close(m);

    /* rejections: another architecture, and truncations at every sixteenth of the file */
    FILE *f = fopen(path, "rb");
    CHECK(f && fseek(f, 0, SEEK_END) == 0, "size");
    const long full = ftell(f);
    fclose(f);
    CHECK(write_fixture(path, "qwen3next", 0u), "rewrite");
    CHECK(!rl_qwen4_open(path, NULL, STEPS, 1, &m, err, sizeof(err)), "a Qwen3-Next file must be refused");
    for (int i = 1; i < 16; ++i) {
        CHECK(write_fixture(path, "qwen4exp", (size_t)full * (size_t)i / 16u), "rewrite");
        CHECK(!rl_qwen4_open(path, NULL, STEPS, 1, &m, err, sizeof(err)), "a file cut at %d/16 must be refused", i);
    }
    unlink(path);
    free(meta.p); free(dir.p); free(data.p);
    printf("redlite-qwen4 offline test: OK (synthetic qwen4exp GGUF: reader, %d steps twice, selection counts, rejections)\n", STEPS);
    return 0;
}
