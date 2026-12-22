#pragma once

/*
 * dev43: session state checkpoints on disk (the ds4 "KV cache as a disk citizen" idea, adapted to Qwen3-Next).
 *
 * A file holds the prompt ids of a prefix, the logits of its last token and the engine's raw state at that
 * position (rl_engine_state_write: DeltaNet conv/recurrent states, the prefix's K/V rows). Prefixes are only
 * stored at multiples of the prefill chunk, so a restored session ingests the rest of a prompt in the same
 * chunks as a cold run and reaches a bit-identical state.
 *
 * Files are valid only for the same model (rl_engine_model_tag), the same build and the same chunk size;
 * anything else is ignored. The directory is trimmed to max_bytes, least recently used first.
 */

#include "redlite_native_engine.h"

#include <stdio.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const char *dir;     /* NULL or "": disabled */
    uint64_t max_bytes;  /* 0: no limit */
} rl_statecache;

/*
 * Bring a backend from any state to the end of ids[0..count): restore the longest stored prefix (or reset),
 * prefill the rest, and store a checkpoint at the largest chunk-aligned position that has none. `logits`
 * receives the last token's logits; `stats` covers the last prefill call only. loaded/saved: positions
 * restored from / written to disk (0 when none).
 */
int rl_statecache_prefill(rl_engine *engine, rl_engine_backend backend, const rl_statecache *cache,
                          const uint32_t *ids, uint32_t count, float *logits, rl_engine_step_stats *stats,
                          uint32_t *loaded, uint32_t *saved, char *error, size_t error_cap);

/*
 * dev87: the same files for a runtime that is not an rl_engine (the Qwen4 server). The caller names the key, writes and
 * reads the payload itself; the header, the ids, the longest-prefix search, the atomic publish and the LRU trim are shared.
 */
typedef struct {
    char magic[8];                 /* the format of the payload ("RLSTATE1" is the engine's) */
    uint64_t model_tag;
    uint32_t chunk, vocab, extra;  /* extra: the caller's word, must match */
    uint64_t (*bytes)(void *ctx, uint32_t n_ids);   /* payload bytes of a state after n_ids tokens (0: never stored) */
    void *ctx;
} rl_statekey;

/* 1 when dir is a directory of the current user that group and others cannot write; find and create refuse any other */
int rl_statecache_dir_ok(const char *dir);
void rl_statecache_path(const rl_statecache *c, const rl_statekey *k, const uint32_t *ids, uint32_t n, char *out, size_t cap);
/* the longest stored prefix of ids[0..count) that fits the key (its length, 0 if none), its file in best */
uint32_t rl_statecache_find(const rl_statecache *c, const rl_statekey *k, const uint32_t *ids, uint32_t count, char *best, size_t cap);
/* the file positioned after its ids, after checking the header against the key and the file length (header + ids + `between`
 * bytes of the caller's + the payload); NULL otherwise */
FILE *rl_statecache_open(const char *path, const rl_statekey *k, uint32_t n_ids, uint64_t between);
/* a temporary file with header and ids written; the caller writes bytes(n) of payload, then commits (ok = 0 drops it) */
FILE *rl_statecache_create(const rl_statecache *c, const rl_statekey *k, const uint32_t *ids, uint32_t n, char *tmp, size_t tmp_cap,
                           char *path, size_t path_cap);
int rl_statecache_commit(const rl_statecache *c, FILE *f, const char *tmp, const char *path, int ok);
void rl_statecache_trim(const rl_statecache *c);
