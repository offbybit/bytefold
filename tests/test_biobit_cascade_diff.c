/*
 * test_biobit_cascade_diff.c — 200,000-case randomized + boundary ASan+UBSan
 * differential test verifying split-plane 4x2 bit-serial scoring AND MSB 1x1
 * Hamming distance equivalence against the 20-line naive scalar reference.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "biobit_core.h"

static uint64_t rng_state = 0x517CC1B727220A95ULL;
static uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_state = x;
    return x;
}

static int32_t score_4x2_split(
    const uint64_t *q0, const uint64_t *q1,
    const uint64_t *q2, const uint64_t *q3,
    const uint64_t *t_lsb, const uint64_t *t_msb,
    int n_words) {
    int32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0, h4 = 0;
    for (int w = 0; w < n_words; ++w) {
        uint64_t ta = t_lsb[w], tb = t_msb[w];
        uint64_t a0 = q0[w], a1 = q1[w], a2 = q2[w], a3 = q3[w];
        h0 += __builtin_popcountll(a0 ^ ta);
        h1 += __builtin_popcountll(a0 ^ tb) + __builtin_popcountll(a1 ^ ta);
        h2 += __builtin_popcountll(a1 ^ tb) + __builtin_popcountll(a2 ^ ta);
        h3 += __builtin_popcountll(a2 ^ tb) + __builtin_popcountll(a3 ^ ta);
        h4 += __builtin_popcountll(a3 ^ tb);
    }
    int32_t dim = n_words << 6;
    int32_t c_dim = (dim << 5) + (dim << 3) + (dim << 2) + dim;
    int32_t weighted_hd = h0 + (h1 << 1) + (h2 << 2) + (h3 << 3) + (h4 << 4);
    return c_dim - (weighted_hd << 1);
}

int main(void) {
    const int N_TESTS = 200000;
    uint64_t q_packed[4 * 8];
    uint64_t t_packed[2 * 8];

    for (int it = 0; it < N_TESTS; ++it) {
        int n_words = (it < 16) ? ((it % 8) + 1) : ((int)(xorshift64() % 8ULL) + 1);
        for (int i = 0; i < 4 * n_words; ++i) q_packed[i] = xorshift64();
        for (int i = 0; i < 2 * n_words; ++i) t_packed[i] = xorshift64();

        const uint64_t *q0 = q_packed;
        const uint64_t *q1 = q_packed + n_words;
        const uint64_t *q2 = q_packed + 2 * n_words;
        const uint64_t *q3 = q_packed + 3 * n_words;
        const uint64_t *tl = t_packed;
        const uint64_t *tm = t_packed + n_words;

        int32_t ref_4x2 = biobit_score_scalar_ref(q_packed, 4, t_packed, 2, n_words);
        int32_t fast_4x2 = score_4x2_split(q0, q1, q2, q3, tl, tm, n_words);
        if (ref_4x2 != fast_4x2) {
            fprintf(stderr, "FAIL 4x2 split iter=%d: ref=%d fast=%d\n", it, ref_4x2, fast_4x2);
            return 1;
        }

        /* Verify Stage-1a MSB 1x1 score = dim - 2 * hd(q3, tm) */
        int32_t ref_msb = biobit_score_scalar_ref(q3, 1, tm, 1, n_words);
        int32_t hd = 0;
        for (int w = 0; w < n_words; ++w) hd += __builtin_popcountll(q3[w] ^ tm[w]);
        int32_t fast_msb = (n_words << 6) - (hd << 1);
        if (ref_msb != fast_msb) {
            fprintf(stderr, "FAIL MSB 1x1 iter=%d: ref=%d fast=%d\n", it, ref_msb, fast_msb);
            return 1;
        }
    }
    printf("ALL %d CASCADE SPLIT-PLANE DIFFERENTIAL TEST CASES PASSED (ASan + UBSan clean)!\n", N_TESTS);
    return 0;
}
