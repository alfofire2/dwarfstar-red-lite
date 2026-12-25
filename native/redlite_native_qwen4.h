#pragma once

/*
 * dev86: Qwen4-35B-A3B (GGUF architecture "qwen4exp") in the native runtime. This stage is the CPU reference of the
 * whole graph, one token at a time with persistent state, checked against a llama.cpp dump
 * (scripts/dev/ref_llama, built against the Qwen4 pin). The Metal backend (redmetal_qwen4.m, macOS) runs the same
 * graph one token at a time and is checked against this reference (rl_qwen4_metal_step below).
 *
 * The graph (semantic reference: llama.cpp src/models/qwen4exp.cpp at the pin of scripts/bootstrap_qwen4.sh):
 *   - hc residual streams [hc][hidden] ("hyper-connections") replace the pre-norm residual. A block reads
 *     mean_s(xn_s * sigmoid(up(silu(down(xn) / hc)))) with xn_s = RMSNorm(res_s) * gamma_s, and its output is
 *     written back as res_s += 2 * sigmoid(inject_s(xn) / hc) * out. The final read replaces the output norm.
 *   - layers alternate Gated DeltaNet (value head h pairs key head h % n_k, sigmoid output gate) and attention
 *     with a learned selection ("QSA"): an indexer scores one pooled key per kpool tokens and the query attends
 *     the tokens of the top idx_top_k / kpool blocks plus the unfinished block. Up to idx_top_k tokens it is dense.
 *   - a MoE FFN as in Qwen3-Next (softmax router, top-k renormalized, sigmoid-gated shared expert).
 *   - one layer adds an n-gram hash embedding ("PLE"): (ngram - 1) * heads_per_ngram rows of a table that stays
 *     on the SSD, gated per stream, plus a dilated causal convolution of its own history.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RL_QWEN4_MAX_LAYERS 64u
#define RL_QWEN4_MAX_TOPK 16u
#define RL_QWEN4_MAX_PLE_HEADS 64u
#define RL_QWEN4_MAX_NGRAM 8u
#define RL_QWEN4_MAX_HC 8u

typedef struct {
    uint32_t n_layer;            /* trunk layers: block_count minus the MTP block */
    uint32_t hidden, hc, hc_rank, vocab;
    uint32_t n_expert, top_k, ffn_exp, ffn_shexp;
    uint32_t n_head, n_head_kv, head_dim, rope_dims;
    uint32_t idx_heads, idx_dim, idx_top_k, kpool;
    uint32_t d_conv, d_state, n_k_heads, n_v_heads;
    uint32_t ple_layer, ple_ngram, ple_per_ngram, ple_heads, ple_head_dim, ple_conv_kernel;
    uint32_t n_recurrent, n_attention;
    uint32_t context;            /* positions the state was allocated for */
    uint32_t has_mtp;            /* the file carries the MTP block (blk.n_layer, nextn.*): rl_qwen4_cpu_mtp_step works */
    float rms_eps, rope_freq_base;
    int32_t eos_id, ple_eos_id;
    uint8_t recurrent[RL_QWEN4_MAX_LAYERS];   /* audited from the tensor names: 1 = Gated DeltaNet, 0 = attention */
} rl_qwen4_info;

/* Optional capture of one step; any pointer may be NULL. */
typedef struct {
    float *embed;           /* [hidden] */
    float *layers;          /* [n_layer][hc * hidden]: the residual streams after each layer */
    float *final_norm;      /* [hidden]: the final hyper-connection read */
    float *residual;        /* [hc * hidden]: the streams after the last layer, before the final read (the MTP block's h) */
    /* MTP step only (a parity aid): the eh_proj output another implementation computed, [hc * hidden], used in place of
     * this one's when not NULL; mtp_eh (out): this step's own eh_proj output. router_ref / router_ids hold the block's
     * [top_k] experts there. */
    const float *mtp_eh_ref;
    float *mtp_eh;
    uint32_t *router_ids;   /* [n_layer][top_k] */
    /* The top-k ids another implementation chose, [n_layer][top_k] (negative = unknown), or NULL. Where the sets
     * differ only by experts whose probability is within router_tie_rel of the k-th one (a near-tie that float32
     * and double resolve differently) a tie is counted; any other difference counts as a mismatch. In both cases
     * the step continues with the other set, so that one difference does not cause the next. */
    const int32_t *router_ref;
    float router_tie_rel;
    uint32_t router_ties, router_mismatches;   /* out */
    /* The same for the attention's block selection: the blocks another implementation kept, per attention layer,
     * [n_attention][idx_top_k / kpool] (a negative first id = no selection known for that layer). A near-tie is a
     * difference only by blocks whose score is within sel_tie_rel times the best block's score of the boundary:
     * the boundary score itself is close to zero (a sum of rectified dot products), so it is no scale. */
    const int32_t *sel_ref;
    float sel_tie_rel;
    uint32_t sel_ties, sel_mismatches;         /* out */
    int32_t *sel_out;       /* out, or NULL: the blocks this step kept, [n_attention][idx_top_k / kpool]; a negative first id
                             * = that layer attended everything */
    /* out: the largest distance from the boundary among differing experts (relative to the k-th probability) and
     * blocks (relative to the best block's score, and to the boundary score) */
    float router_gap, sel_gap, sel_gap_boundary;
    uint32_t attended;      /* out: tokens the last attention layer attended */
    double ms_recurrent, ms_attention, ms_ffn, ms_hc, ms_ple, ms_output;
} rl_qwen4_trace;

typedef struct rl_qwen4 rl_qwen4;

/* ple_path: the file holding per_layer_token_embd.weight; NULL takes it from the model file or, for a split GGUF
 * named ...-00001-of-0000N.gguf, from part 2. context: positions of state to allocate. */
int rl_qwen4_open(const char *path, const char *ple_path, uint32_t context, int threads, rl_qwen4 **out, char *error, size_t cap);
void rl_qwen4_close(rl_qwen4 *m);
const rl_qwen4_info *rl_qwen4_get_info(const rl_qwen4 *m);
void rl_qwen4_reset(rl_qwen4 *m);

/* One token through the CPU reference. logits: [vocab] or NULL to skip the head. */
int rl_qwen4_cpu_step(rl_qwen4 *m, uint32_t token, float *logits, rl_qwen4_trace *trace, char *error, size_t cap);

/*
 * The MTP block (dev86), as llama.cpp's draft-mtp driver runs it: the pair (h, token) at MTP position `position`, where
 * h is the trunk's residual (trace->residual) at position - 1 (zeros at position 0) and token the token at `position`.
 * Its logits draft the token at position + 1, the same one the trunk's logits at `position` predict. The block has its
 * own attention state (KV, indexer keys) at its own positions: a call writes that position, so a later call at the same
 * position overwrites it (a rejected draft). h_out (or NULL): its residual [hc * hidden], the h of the next draft step.
 * logits: [vocab] or NULL. trace (or NULL): router_ids, router_ref, mtp_eh and mtp_eh_ref. Needs has_mtp.
 *   e = RMSNorm(embed(token)) * enorm; hn = RMSNorm(h over all hc * hidden) * hnorm
 *   res_s = eh_proj . [e ; hn_s]   per stream s
 *   res = the attention layer and its FFN on res, as a trunk block; logits = output . hc_head_read(res)
 */
int rl_qwen4_cpu_mtp_step(rl_qwen4 *m, const float *h, uint32_t token, uint32_t position, float *logits, float *h_out,
                          rl_qwen4_trace *trace, char *error, size_t cap);

/*
 * Metal backend (macOS, redmetal_qwen4.m): the same graph on the GPU with its own state, independent of the CPU
 * reference's, so both can step the same tokens from one rl_qwen4. Dense tensors are wrapped in place from the mapped
 * file, the routed experts go through the bounded expert cache of redmetal_topk.m (cache_mib). The trace fields
 * embed, layers, final_norm, router_ids, sel_out and attended are filled; the *_ref fields are not read.
 * Close the backend before rl_qwen4_close.
 */
typedef struct {
    uint64_t tokens, gpu_syncs;            /* command buffers waited for */
    uint64_t ssd_bytes, ssd_reads;         /* expert bytes read from the file by the cache */
    uint64_t expert_loads, cache_hits, cache_misses;
    uint32_t resident_slots, slot_capacity;
    uint64_t f32_copy_bytes;               /* dense tensors of a type without a Metal row kernel, kept as float32 copies */
    uint32_t f32_copy_tensors;
    uint32_t mtp;                          /* 1: rl_qwen4_metal_mtp_step runs (the file has the block, its experts have a
                                            * decoder and, with GPU routing, the cache holds them too) */
    uint64_t mtp_steps;
    uint64_t mtp_kv;                       /* dev87: those of them that only wrote the block's K/V (no logits, no residual asked) */
    uint32_t verify;                       /* 1: rl_qwen4_metal_verify2 runs (stats.mtp, GPU routing, the fused decode) */
    uint64_t verify_passes, verify_rejects;
    uint32_t verify3;                      /* 1: the three-row pass of depth 2 runs too (rl_qwen4_metal_verify with n = 3) */
    uint64_t verify3_passes;
    uint64_t dn_r4;                        /* dev87: dispatches of q4_dn_state_r4 (RL_QWEN4_STATE_SG=2) */
    uint64_t attn_split;                   /* dev87: attention layers of a chunk that crossed the indexer's top-k, split in two */
    uint64_t idx_mm;                       /* dev87: prefill chunks' block scores on q4_idx_score_mm, one per attention layer (RL_QWEN4_IDX_MM) */
    uint64_t idx_m1;                       /* dev87: a step's, a one-token chunk's or a verify pass's block scores on q4_idx_score_m1, one per attention layer (RL_QWEN4_IDX_M1) */
    uint32_t gpu_select;                   /* 1: past the indexer's top-k the kept blocks are chosen on the GPU (stage 6) */
    uint32_t ex_spec;                      /* dev87: layers whose fused expert kernels are compiled for their weight types */
    uint32_t kv_f16;                       /* dev87: the K/V rows are stored in half (RL_QWEN4_KV_F16=1) */
    uint32_t kept_buffers;                 /* dev88: Metal buffers the backend holds for the life of the session */
    uint32_t mtp_kv_inflight;              /* dev88: K/V-only steps of the MTP block not waited for yet (0 to 2) */
    uint64_t blk_score_bytes;              /* dev88: the indexer's block scores, 0 before the first pass past its top-k */
    uint32_t attn_blocks;                  /* dev88: K/V blocks the attention partials have room for */
    uint32_t state_positions;              /* dev88: positions the K/V rows and indexer keys have room for */
    uint32_t state_grows;                  /* dev88: times they were replaced by longer ones (the first allocation not counted) */
    uint64_t state_bytes;                  /* dev88: bytes of those buffers, the MTP block's too */
    uint64_t state_copied;                 /* dev88: bytes the grows copied (the MTP block's only once the block has run) */
} rl_qwen4_metal_stats;

/* dev87: RL_QWEN4_KV_F16=1 in the environment stores the K/V rows of every attention layer and of the MTP block in half
 * (the indexer's keys stay float32): 29,568 instead of 52,096 bytes per position on Qwen4-35B-A3B, outputs can differ. */
int rl_qwen4_metal_open(rl_qwen4 *m, uint32_t cache_mib, char *error, size_t cap);
/* The checks of rl_qwen4_metal_open that need no GPU and read only the file's tensor directory (`redlite-qwen4 audit`):
 * the shape limits, every dense matrix (read in place by a row kernel, or a float32 copy, at most 4 GiB of them), the
 * routed experts (sliced per expert, a Metal decoder for each layer's types). copy_bytes (or NULL): the float32 copies
 * open would make. 0 with the error open would give. */
int rl_qwen4_metal_check(const rl_qwen4 *m, uint64_t *copy_bytes, char *error, size_t cap);
/* Model-free (dev87): q4_idx_score_mm against q4_idx_score on random queries and keys, whole and partial tiles; both must
 * leave the blocks not finished at a token's position unwritten. 1 when every token's scores agree within 1e-6 of its
 * best score; *worst is the largest difference. */
int rl_qwen4_metal_idx_selftest(double *worst, char *error, size_t cap);
/* Model-free (stage 6): the GPU block choice (q4_blk_select) against the reference's order (qsort with q4_scored_cmp)
 * on synthetic scores, ties and signed zeros among them, for several block counts. 1 when every kept set and cell row
 * equals the reference's; *rows (or NULL) gets the number of token rows compared. */
int rl_qwen4_metal_select_selftest(uint32_t *rows, char *error, size_t cap);
/* Model-free (stage 6): the decode attention over gathered positions (q4_attn_gsplit and q4_attn_gsplit_g with the
 * engine's attn_gqa_merge) against a double-precision CPU attention over the same cells, head size 256 with 16 query and
 * 2 KV heads (the grouped kernel, as the real files) and 64 with 4 and 2; then q4_attn_gsplit_gb and q4_attn_gmerge over a
 * chunk of five cell rows, two tokens per dispatch. *worst (or NULL): the largest error relative
 * to the largest output value; it fails above 1e-5. */
int rl_qwen4_metal_gather_selftest(double *worst, char *error, size_t cap);
void rl_qwen4_metal_close(rl_qwen4 *m);
void rl_qwen4_metal_reset(rl_qwen4 *m);
int rl_qwen4_metal_step(rl_qwen4 *m, uint32_t token, float *logits, rl_qwen4_trace *trace, char *error, size_t cap);
/* Batched prompt ingestion (stage 4): the n tokens of a chunk through the GPU layer by layer, every matrix product over
 * the whole chunk. Leaves every piece of state as n Metal steps of the same tokens would; logits: the last token's.
 * traces: NULL or n of them, one per token (embed, layers, router_ids, sel_out, attended; final_norm only on the
 * last). n * top_k may not pass 32768. */
int rl_qwen4_metal_prefill(rl_qwen4 *m, const uint32_t *tokens, uint32_t n, float *logits, rl_qwen4_trace *traces, char *error, size_t cap);
void rl_qwen4_metal_get_stats(const rl_qwen4 *m, rl_qwen4_metal_stats *out);
/* The MTP block on the Metal backend, as rl_qwen4_cpu_mtp_step (its own attention state; the trunk's is untouched).
 * trace (or NULL): router_ids ([top_k]). Needs stats.mtp. */
int rl_qwen4_metal_mtp_step(rl_qwen4 *m, const float *h, uint32_t token, uint32_t position, float *logits, float *h_out,
                            rl_qwen4_trace *trace, char *error, size_t cap);
/* dev87: the next rl_qwen4_metal_mtp_step scores only the first `rows` rows of the output head (0 = all; the logits past
 * them are -inf), then the setting is cleared. The trunk's head and every verify row stay full. */
void rl_qwen4_metal_mtp_rows(rl_qwen4 *m, uint32_t rows);
/* The MTP block over the n tokens of a prompt chunk at positions position.. (its K/V and indexer keys, for the drafts
 * that follow), in one pass as the batched prefill runs a chunk; token i with the trunk's residual at h + i * hc *
 * hidden (the trunk's residual at the position before it). No logits. n = 1 is rl_qwen4_metal_mtp_step without them. */
int rl_qwen4_metal_mtp_fill(rl_qwen4 *m, const float *h, const uint32_t *tokens, uint32_t n, uint32_t position, char *error, size_t cap);
/* The MTP verify (dev86, stage C): the two tokens at the next two positions in one pass, every row computed as a decode
 * step of its own would compute it (bit-identical logits and state). logits: 2 x vocab, h_out (or NULL): the two rows'
 * residuals (2 x hc x hidden). Leaves the state of two steps; rl_qwen4_metal_reject_last, right after, takes the second
 * token back (the state of one step). 1 done, 0 error, -1 the pass does not apply here (no stats.verify, the context
 * full, or, without stats.gpu_select, the second position past the indexer's top-k): step one token instead. */
int rl_qwen4_metal_verify2(rl_qwen4 *m, const uint32_t *tokens, float *logits, float *h_out, char *error, size_t cap);
int rl_qwen4_metal_reject_last(rl_qwen4 *m, char *error, size_t cap);
/* The same for n = 2 or 3 tokens (depth 2: the pending token and two drafts; needs stats.verify3 for 3): logits n x vocab,
 * h_out n x hc x hidden. rl_qwen4_metal_take_back(m, rows), right after, takes the last `rows` (1 .. n - 1) back: the
 * DeltaNet state of the last kept row is the snapshot the pass wrote after it, the n-gram history and ring are restored,
 * the position steps back (verify2 = verify with n = 2, reject_last = take_back of one row). */
int rl_qwen4_metal_verify(rl_qwen4 *m, const uint32_t *tokens, uint32_t n, float *logits, float *h_out, char *error, size_t cap);
int rl_qwen4_metal_take_back(rl_qwen4 *m, uint32_t rows, char *error, size_t cap);
/* A hash of the Metal trunk's recurrent state (the buffers rl_qwen4_metal_mark copies, the n-gram history, the positions):
 * equal hashes = bit-identical state, for the verify checks. 0 without the backend. */
uint64_t rl_qwen4_metal_state_hash(rl_qwen4 *m);

/* dev86 (native server): a copy of the Metal trunk's state taken now (the DeltaNet states, the PLE ring, the n-gram
 * history, the position; host memory of rl_qwen4_metal_mark_bytes, allocated on the first call), and the return to it:
 * the state is then exactly the one at the mark, whatever was stepped since (the K/V and indexer keys past the mark's
 * position are overwritten by the next steps). The MTP block's own state is position-indexed and needs no copy.
 * Rewind fails without a mark, or after a reset. */
int rl_qwen4_metal_mark(rl_qwen4 *m, char *error, size_t cap);
int rl_qwen4_metal_rewind(rl_qwen4 *m, char *error, size_t cap);
/* dev87: the complete Metal decode state at the current position as a stream, and back: the DeltaNet states, the PLE ring,
 * the K/V rows, the indexer's raw keys and pooled blocks of every attention layer (positions [0, position) only), the n-gram
 * history and the positions; with_mtp: the MTP block's attention rows too (needs stats.mtp). A header names the model's
 * sizes and the position, a hash closes the stream. state_size: the bytes of a stream at `position` (0 without the
 * backend). state_load: bytes = what the stream holds; a header that does not fit leaves the session untouched, a payload
 * that ends early or fails its hash resets it. Bit-exact: the next steps' logits equal those of the session it was saved from. */
uint64_t rl_qwen4_metal_state_size(rl_qwen4 *m, uint32_t position, int with_mtp);
int rl_qwen4_metal_state_save(rl_qwen4 *m, int with_mtp, FILE *f, char *error, size_t cap);
int rl_qwen4_metal_state_load(rl_qwen4 *m, int with_mtp, FILE *f, uint64_t bytes, char *error, size_t cap);
/* dev88: room in the Metal state for `positions` positions (clamped to the context), allocated now instead of by the pass
 * that needs it. 1 done or already there; 0 with the reason: the session is then unchanged and can go on within the
 * capacity it has. With RL_QWEN4_GROW=N the state starts at N positions and grows by itself in steps of N; the default, 0,
 * is the whole context at open. */
int rl_qwen4_metal_reserve(rl_qwen4 *m, uint32_t positions, char *error, size_t cap);
/* dev87: the Metal trunk's state (and the MTP block's attention rows, when the file has the block) copied into the CPU
 * reference, which then steps from the same position: a parity aid for positions the reference cannot reach by itself in
 * reasonable time. What it shows is that the two agree from there on, not that the state copied is right. */
int rl_qwen4_metal_to_cpu(rl_qwen4 *m, char *error, size_t cap);
uint32_t rl_qwen4_metal_position(const rl_qwen4 *m);   /* tokens in the Metal trunk's state */
size_t rl_qwen4_metal_mark_bytes(rl_qwen4 *m);

/* Tensor table of the audited model (types, bytes per expert), for `redlite-qwen4 audit`. */
void rl_qwen4_print_audit(const rl_qwen4 *m, FILE *out);

/* The PLE table rows of a token given its predecessors (most recent first, a negative id = none): exposed for tests. */
void rl_qwen4_ple_rows(const rl_qwen4_info *in, const uint64_t *multipliers, const uint64_t *offsets, const uint64_t *vocab_sizes,
                       uint32_t token, const int32_t *prev, uint64_t *rows);

/* dev87: head rows for one MTP draft, from RL_QWEN4_MTP_DRAFT_ROWS (read once): unset = the rule, 0 = the full head (returns 0),
 * N = N rows (clamped to vocab). The rule: ids[n - 1] is the token being fed, the 31 before it count too; an id >= 98304
 * is a miss unless it is one of special[4] (<|im_start|>, <|im_end|>, <think>, </think>); two misses: 0 (the full head),
 * else 98304. Decided again for every draft. */
uint32_t rl_qwen4_draft_rows(const uint32_t *ids, uint32_t n, uint32_t vocab, const uint32_t special[4]);

#ifdef __cplusplus
}
#endif
