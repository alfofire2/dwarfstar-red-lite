#pragma once
/*
 * dev86: writer of a synthetic "qwen4exp" GGUF for the model-free tests (the CPU reference's offline test and the
 * Metal backend's parity test). Random weights; with quant != 0 the tensors have the types of the real files, so the
 * same decoders and kernels run as on a real model. The file also carries a small gpt2/"qwen4" tokenizer vocabulary
 * (control tokens, a few byte tokens and words, three merges; listed in the .c) for `redlite-qwen4 selftest`.
 */

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t hidden, hc, rank, vocab, n_expert, top_k, ffn, n_head, n_head_kv, head_dim, rope, idx_heads, idx_dim,
             idx_top_k, kpool, d_conv, d_state, n_k, n_v;
    uint32_t ple_rows, ple_dim;   /* rows per n-gram head; 4 heads (3-grams, 2 heads each): 4 * ple_dim = hidden */
    uint32_t n_layer;             /* trunk layers; one more block (the MTP head, tensors only with mtp) is declared */
    uint32_t attn_every;          /* layer l is an attention layer when (l + 1) % attn_every == 0, else Gated DeltaNet */
    uint32_t ple_layer;           /* a Gated DeltaNet layer */
    int quant;                    /* 0: every tensor F32. 1: the types of Unsloth's and ISTA-DASLab's files: dense
                                   * tensors Q8_0 / Q6_K / Q5_K / Q4_K / IQ4_XS / BF16 / F16 changing by layer, IQ4_NL
                                   * embedding and n-gram table, routed experts of a different type pair per layer.
                                   * Needs hidden, ffn, d_state * n_v and head_dim * n_head in multiples of 256. */
    int mtp;                      /* nonzero: the declared MTP block (blk.n_layer) carries its tensors: an attention layer
                                   * with its own experts, nextn.eh_proj / enorm / hnorm and the hc_head mixer */
    uint32_t context_length;      /* qwen4exp.context_length, not written when 0 */
} rl_qwen4_fixture;

/* Writes the file; cut != 0 truncates it to that many bytes (for rejection tests). Returns 0 on failure. */
int rl_qwen4_fixture_write(const char *path, const char *arch, const rl_qwen4_fixture *f, size_t cut);
/* The routed-expert type pair of a layer of a quant fixture: gate/up, down. */
void rl_qwen4_fixture_expert_types(uint32_t layer, uint32_t *gate_up, uint32_t *down);
/* A path for a fixture inside a new private directory (mkdtemp: mode 0700, an unpredictable name), and its removal. */
int rl_qwen4_fixture_temp_path(char *path, size_t cap);
void rl_qwen4_fixture_temp_remove(const char *path);
