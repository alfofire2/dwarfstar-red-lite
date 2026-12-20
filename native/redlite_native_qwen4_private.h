#pragma once
/* Private layout of the Qwen4 reference, shared by redlite_native_qwen4.c and the Metal backend (redmetal_qwen4.m). */

#include "redlite_native_qwen4.h"
#include "redlite_native_gguf_dir.h"

typedef struct {
    const uint8_t *data;
    uint32_t type, ncols;
    uint64_t rows;
    size_t row_bytes;
} q4_mat;

typedef struct {
    int recurrent;
    uint32_t index;                         /* among the layers of its kind */
    const float *hc_norm[2];                /* 0: before the token mixer, 1: before the FFN */
    q4_mat hc_di[2], hc_up[2];
    q4_mat qkvz, ba, ssm_out;               /* Gated DeltaNet */
    const float *conv, *dt, *a, *ssm_norm;
    q4_mat q, k, v, o, idx_q, idx_k;        /* attention and its indexer */
    const float *q_norm, *k_norm, *idx_q_norm, *idx_k_norm;
    q4_mat router, gate_exps, up_exps, down_exps, sh_gate, sh_up, sh_down, sh_gate_inp;
    q4_mat ple_key, ple_value;              /* only on the PLE layer */
    const float *ple_norm_key, *ple_norm_query, *ple_norm_conv, *ple_conv;
} q4_layer;

struct rl_qwen4 {
    rl_gguf_model gguf, ple_gguf;
    int ple_separate;
    rl_qwen4_info info;
    int threads;
    q4_layer layers[RL_QWEN4_MAX_LAYERS + 1u];   /* the trunk (at most RL_QWEN4_MAX_LAYERS) and the MTP block after it */
    q4_mat token_embd, output, out_hc_di, out_hc_up, ple_table;
    const float *out_hc_norm;
    /* the MTP block: layers[info.n_layer] (an attention layer, attention state index info.n_attention) and its nextn
     * tensors; bound when info.has_mtp */
    q4_mat mtp_eh, mtp_head_di, mtp_head_up;
    const float *mtp_enorm, *mtp_hnorm, *mtp_head_norm;
    uint64_t ple_mult[RL_QWEN4_MAX_NGRAM], ple_off[RL_QWEN4_MAX_PLE_HEADS], ple_vocab[RL_QWEN4_MAX_PLE_HEADS];
    void **owned;
    uint32_t n_owned, cap_owned;
    /* state of the CPU reference */
    float *conv;       /* [n_recurrent][channels][d_conv - 1], oldest first */
    float *rec;        /* [n_recurrent][n_v_heads][S][S] */
    float *kcache;     /* [n_attention][context][n_head_kv * head_dim] */
    float *vcache;
    float *idx_raw;    /* [n_attention][context][idx_dim]: raw indexer keys */
    float *idx_pool;   /* [n_attention][context / kpool][idx_dim]: one normed, rotated key per finished block */
    float *ple_hist;   /* [(kernel - 1) * ngram][hc * hidden]: the PLE convolution's inputs, oldest first */
    int32_t prev[RL_QWEN4_MAX_NGRAM];   /* previous tokens, most recent first; -1 = none */
    uint32_t position;
    void *metal;       /* the Metal backend and its own state (redmetal_qwen4.m), or NULL */
};

/* The dense matrices of a layer by role (GGUF name without "blk.N." and ".weight", offset of its q4_mat in q4_layer);
 * a layer has data only for the roles of its kind. Shared by the audit and the Metal backend's open checks. */
typedef struct { const char *name; size_t off; } q4_role;
extern const q4_role q4_roles[];
extern const uint32_t q4_n_roles;
static inline const q4_mat *q4_role_mat(const q4_layer *t, uint32_t r) { return (const q4_mat *)(const void *)((const char *)t + q4_roles[r].off); }

/* GGML types the Metal backend reads in place: a dense matrix of another type becomes a float32 copy; routed experts
 * need a decoder for both types of the layer, and the gate/up and down types may not be two different legacy-grid
 * types (IQ2_XS, IQ1_M: one grid buffer serves a dispatch). */
int q4_metal_row_type(uint32_t type);
int q4_metal_expert_types(uint32_t gate_up, uint32_t down);

/* Router: logits in place to softmax probabilities, and the top-k ids (the larger probability first, the lower id on
 * equal probabilities). Both backends choose with this function, so equal logits give equal experts. */
void q4_route(float *probs, uint32_t n_expert, uint32_t top_k, uint32_t *ids);

/* Block selection order of the attention's indexer: the higher score first, the lower block on equal scores. */
typedef struct { float score; uint32_t pool; } q4_scored;
int q4_scored_cmp(const void *a, const void *b);
