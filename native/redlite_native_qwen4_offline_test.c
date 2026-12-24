/*
 * dev86: model-free test of the Qwen4 CPU reference. It writes a tiny synthetic "qwen4exp" GGUF (one Gated DeltaNet
 * layer carrying the n-gram embedding, one attention layer, one MTP block; F32 tensors) and checks what can be checked
 * without an oracle: the reader and its rejections, determinism across a reset, the number of tokens the attention
 * selects once there are more finished blocks than the indexer keeps, and the MTP block's step (determinism, a draft
 * position overwritten as after a rejected draft, a file without the block).
 * The numbers themselves are checked against llama.cpp on the real model (redlite-qwen4 parity).
 */

#include "redlite_native_qwen4.h"
#include "redlite_native_qwen4_fixture.h"
#include "redlite_native_gguf_dir.h"
#include "redlite_native_scan.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { H = 16, HC = 2, W = HC * H, RANK = 4, VOCAB = 12, NE = 4, TOPK = 2, FF = 8, NH = 2, NKV = 1, HD = 8, ROPE = 4,
       IDXH = 2, IDXD = 4, IDX_TOPK = 8, KPOOL = 2, DCONV = 4, DS = 4, NK = 2, NV = 4, PLE_ROWS = 20, PLE_DIM = 4, STEPS = 24 };

static const rl_qwen4_fixture fixture = { H, HC, RANK, VOCAB, NE, TOPK, FF, NH, NKV, HD, ROPE, IDXH, IDXD, IDX_TOPK, KPOOL, DCONV, DS, NK, NV,
                                          PLE_ROWS / 4, PLE_DIM, 2u, 2u, 0u, 0, 1, 0u };

static int write_fixture(const char *path, const char *arch, size_t cut) { return rl_qwen4_fixture_write(path, arch, &fixture, cut); }

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "qwen4 offline test failed: " __VA_ARGS__); fprintf(stderr, "\n"); return 1; } } while (0)

int main(void) {
    char path[256], err[256] = "";
    CHECK(rl_qwen4_fixture_temp_path(path, sizeof(path)), "cannot create a private temporary directory");
    CHECK(write_fixture(path, "qwen4exp", 0u), "cannot write %s", path);

    /* dev87: the vectorized argmax against the plain loop: ties, NaN, -inf, every remainder of 8 */
    static float row[600];
    for (uint32_t r = 0, x = 1u; r < 3000u; ++r) {
        const uint32_t len = 1u + r % 600u;
        for (uint32_t i = 0; i < len; ++i) {
            x = x * 1664525u + 1013904223u;
            const uint32_t k = x >> 16;
            row[i] = r % 3u && k % 41u == 0u ? NAN : k % 7u == 0u || r % 50u == 0u ? -INFINITY : (float)(k % 97u) - 48.0f;
        }
        CHECK(rl_argmax(row, len) == rl_argmax_plain(row, len), "argmax over %u values (row %u)", len, r);
    }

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
    /* a reset leaves the K/V and the indexer's keys as they are (dev87): after a full context of other tokens, trunk and MTP
     * block, the first tokens again must give the first run's logits bit for bit */
    {
        float *hz = (float *)calloc(W, sizeof(float));
        CHECK(hz, "out of memory");
        for (uint32_t i = 0; i < STEPS; ++i)
            CHECK(rl_qwen4_cpu_step(m, (tokens[i] * 5u + 1u) % VOCAB, logits, NULL, err, sizeof(err)) &&
                  rl_qwen4_cpu_mtp_step(m, hz, tokens[i], i, NULL, NULL, NULL, err, sizeof(err)), "other tokens, step %u: %s", i, err);
        free(hz);
        rl_qwen4_reset(m);
        for (uint32_t i = 0; i < STEPS; ++i) {
            CHECK(rl_qwen4_cpu_step(m, tokens[i], logits, NULL, err, sizeof(err)), "step %u: %s", i, err);
            CHECK(memcmp(logits, first[i], sizeof(logits)) == 0, "step %u reads what another sequence left before the reset", i);
        }
        rl_qwen4_reset(m);
    }
    CHECK(!rl_qwen4_cpu_step(m, VOCAB, logits, NULL, err, sizeof(err)), "a token outside the vocabulary must be refused");
    /* the sequence matters: the same last token after a different history gives different logits */
    for (uint32_t i = 0; i < 4u; ++i) CHECK(rl_qwen4_cpu_step(m, i == 3u ? tokens[3] : tokens[i] ^ 1u, logits, NULL, err, sizeof(err)), "step: %s", err);
    CHECK(memcmp(logits, first[3], sizeof(logits)) != 0, "the state does not reach the logits");

    /* the MTP block: (h_{i-1}, x_i) at position i, twice across a reset, with one draft position overwritten */
    CHECK(in->has_mtp == 1u, "the MTP block was not bound");
    static float mtp_first[STEPS][VOCAB], mtp_logits[VOCAB], h_prev[W], h_cur[W], h_mtp[W];
    for (int pass = 0; pass < 2; ++pass) {
        rl_qwen4_reset(m);
        memset(h_prev, 0, sizeof(h_prev));
        for (uint32_t i = 0; i < STEPS; ++i) {
            rl_qwen4_trace trace;
            memset(&trace, 0, sizeof(trace));
            trace.residual = h_cur;
            CHECK(rl_qwen4_cpu_step(m, tokens[i], logits, &trace, err, sizeof(err)), "step %u: %s", i, err);
            float *out = pass ? mtp_logits : mtp_first[i];
            if (pass && i == STEPS / 2u) {   /* a rejected draft at this position first, then the accepted token */
                CHECK(rl_qwen4_cpu_mtp_step(m, h_mtp, (tokens[i] + 1u) % VOCAB, i, out, NULL, NULL, err, sizeof(err)), "MTP draft step: %s", err);
            }
            CHECK(rl_qwen4_cpu_mtp_step(m, h_prev, tokens[i], i, out, h_mtp, NULL, err, sizeof(err)), "MTP step %u: %s", i, err);
            for (uint32_t j = 0; j < VOCAB; ++j) CHECK(isfinite(out[j]), "MTP logit %u of step %u is not finite", j, i);
            if (pass) CHECK(memcmp(out, mtp_first[i], sizeof(mtp_logits)) == 0, "MTP step %u differs after a reset or an overwritten draft", i);
            memcpy(h_prev, h_cur, sizeof(h_prev));
        }
    }
    CHECK(memcmp(mtp_first[1], mtp_first[2], sizeof(mtp_logits)) != 0, "the MTP logits do not depend on the input");
    CHECK(!rl_qwen4_cpu_mtp_step(m, h_prev, 0u, STEPS, mtp_logits, NULL, NULL, err, sizeof(err)), "an MTP position past the context must be refused");
    rl_qwen4_close(m);
    {   /* a file without the block's tensors: no MTP, and the step refused */
        rl_qwen4_fixture plain = fixture;
        plain.mtp = 0;
        CHECK(rl_qwen4_fixture_write(path, "qwen4exp", &plain, 0u), "rewrite");
        CHECK(rl_qwen4_open(path, NULL, STEPS, 2, &m, err, sizeof(err)), "open without MTP: %s", err);
        CHECK(rl_qwen4_get_info(m)->has_mtp == 0u, "a file without nextn tensors must have no MTP block");
        CHECK(!rl_qwen4_cpu_mtp_step(m, h_prev, 0u, 0u, mtp_logits, NULL, NULL, err, sizeof(err)), "an MTP step without the block must be refused");
        rl_qwen4_close(m);
    }

    {   /* dev87: a context past the model's own (qwen4exp.context_length) is refused, one of its size is not */
        rl_qwen4_fixture small = fixture;
        small.context_length = STEPS;
        CHECK(rl_qwen4_fixture_write(path, "qwen4exp", &small, 0u), "rewrite");
        CHECK(rl_qwen4_open(path, NULL, STEPS, 2, &m, err, sizeof(err)), "open at the model's context: %s", err);
        rl_qwen4_close(m);
        CHECK(!rl_qwen4_open(path, NULL, STEPS + 1u, 2, &m, err, sizeof(err)) && strstr(err, "context_length"), "a context past the model's must be refused");
    }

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
    {   /* the layer-count limit: a full trunk plus the MTP block (its block one past the trunk's) opens and steps, one
         * trunk layer more is refused (the sanitizer build catches a write past the layer table) */
        rl_qwen4_fixture big = fixture;
        big.n_layer = RL_QWEN4_MAX_LAYERS;
        CHECK(rl_qwen4_fixture_write(path, "qwen4exp", &big, 0u), "rewrite");
        CHECK(rl_qwen4_open(path, NULL, 4u, 1, &m, err, sizeof(err)), "open with %u trunk layers and MTP: %s", big.n_layer, err);
        CHECK(rl_qwen4_get_info(m)->n_layer == RL_QWEN4_MAX_LAYERS && rl_qwen4_get_info(m)->has_mtp == 1u, "limit layout");
        memset(h_prev, 0, sizeof(h_prev));
        CHECK(rl_qwen4_cpu_step(m, 3u, logits, NULL, err, sizeof(err)) &&
              rl_qwen4_cpu_mtp_step(m, h_prev, 3u, 0u, mtp_logits, NULL, NULL, err, sizeof(err)), "step at the limit: %s", err);
        rl_qwen4_close(m);
        big.n_layer = RL_QWEN4_MAX_LAYERS + 1u;
        CHECK(rl_qwen4_fixture_write(path, "qwen4exp", &big, 0u), "rewrite");
        CHECK(!rl_qwen4_open(path, NULL, 4u, 1, &m, err, sizeof(err)), "%u trunk layers must be refused", big.n_layer);
    }
    rl_qwen4_fixture_temp_remove(path);
    printf("redlite-qwen4 offline test: OK (synthetic qwen4exp GGUF: reader, %d steps twice, selection counts, MTP block, rejections, layer-count limit with MTP)\n", STEPS);
    return 0;
}
