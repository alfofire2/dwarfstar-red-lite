#pragma once
/* dev87: the argmax over a row of logits that greedy and speculative decode take on the host. */

#include <stdint.h>
#include <stdlib.h>

static inline uint32_t rl_argmax_plain(const float *x, uint32_t n) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < n; ++i) if (x[i] > x[best]) best = i;
    return best;
}

/* the index rl_argmax_plain returns (the first of the largest value; NaNs never win, a NaN at 0 does), in two passes: a max
 * over 8 independent lanes the compiler vectorizes, then the first index equal to it (dev86: 0.40 -> 0.03 ms over the 248320
 * logits of Qwen4) */
static inline uint32_t rl_argmax(const float *x, uint32_t n) {
    if (!n) return 0;
    float m[8];
    for (uint32_t j = 0; j < 8u; ++j) m[j] = x[0];
    uint32_t i = 0;
    for (; i + 8u <= n; i += 8u)
        for (uint32_t j = 0; j < 8u; ++j) m[j] = x[i + j] > m[j] ? x[i + j] : m[j];
    float best = m[0];
    for (uint32_t j = 1; j < 8u; ++j) best = m[j] > best ? m[j] : best;
    for (; i < n; ++i) best = x[i] > best ? x[i] : best;
    for (i = 0; i < n; ++i) if (x[i] == best) return i;
    return 0;
}

/* the servers' argmax (greedy sampling, MTP drafts): rl_argmax, or with RL_QWEN4_HOST_SCAN=0 the plain loop (A/B) */
static inline uint32_t rl_argmax_ab(const float *x, uint32_t n) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("RL_QWEN4_HOST_SCAN"); on = !e || atoi(e) != 0; }
    return on ? rl_argmax(x, n) : rl_argmax_plain(x, n);
}
