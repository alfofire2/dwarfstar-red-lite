/*
 * dev86: model-free test of the Qwen4 CPU reference. It writes a tiny synthetic "qwen4exp" GGUF (one Gated DeltaNet
 * layer carrying the n-gram embedding, one attention layer, one MTP block that must be ignored; F32 tensors) and
 * checks what can be checked without an oracle: the reader and its rejections, determinism across a reset, and the
 * number of tokens the attention selects once there are more finished blocks than the indexer keeps.
 * The numbers themselves are checked against llama.cpp on the real model (redlite-qwen4 parity).
 */

#include "redlite_native_qwen4.h"
#include "redlite_native_qwen4_fixture.h"
#include "redlite_native_gguf_dir.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { H = 16, HC = 2, W = HC * H, RANK = 4, VOCAB = 12, NE = 4, TOPK = 2, FF = 8, NH = 2, NKV = 1, HD = 8, ROPE = 4,
       IDXH = 2, IDXD = 4, IDX_TOPK = 8, KPOOL = 2, DCONV = 4, DS = 4, NK = 2, NV = 4, PLE_ROWS = 20, PLE_DIM = 4, STEPS = 24 };

static const rl_qwen4_fixture fixture = { H, HC, RANK, VOCAB, NE, TOPK, FF, NH, NKV, HD, ROPE, IDXH, IDXD, IDX_TOPK, KPOOL, DCONV, DS, NK, NV,
                                          PLE_ROWS / 4, PLE_DIM, 2u, 2u, 0u, 0 };

static int write_fixture(const char *path, const char *arch, size_t cut) { return rl_qwen4_fixture_write(path, arch, &fixture, cut); }

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "qwen4 offline test failed: " __VA_ARGS__); fprintf(stderr, "\n"); return 1; } } while (0)

int main(void) {
    char path[256], err[256] = "";
    CHECK(rl_qwen4_fixture_temp_path(path, sizeof(path)), "cannot create a private temporary directory");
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
    rl_qwen4_fixture_temp_remove(path);
    printf("redlite-qwen4 offline test: OK (synthetic qwen4exp GGUF: reader, %d steps twice, selection counts, rejections)\n", STEPS);
    return 0;
}
