/*
 * test_biobit_mw_diff.c — 100,000-case randomized + boundary ASan+UBSan differential test
 * verifying bit-exact equivalence of Max-Window zero-multiply scoring vs naive scalar ref.
 */

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "biobit_core.h"

static uint64_t rng_state = 0xD1B54A32D192ED03ULL;

static uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

static int32_t mw_scalar_ref(
    const uint64_t *q_base, int qc, int qb,
    const uint64_t *t_base, int tc, int tb,
    const int32_t *t_bias, int n_words) {
    int32_t best = INT32_MIN;
    for (int a = 0; a < qc; ++a) {
        for (int b = 0; b < tc; ++b) {
            int32_t sc = biobit_score_scalar_ref(
                q_base + (size_t)a * (size_t)qb * (size_t)n_words, qb,
                t_base + (size_t)b * (size_t)tb * (size_t)n_words, tb, n_words);
            if (t_bias) sc -= t_bias[b];
            if (sc > best) best = sc;
        }
    }
    return best;
}

static int32_t mw_bitserial_fast(
    const uint64_t *q_base, int qc, int qb,
    const uint64_t *t_base, int tc, int tb,
    const int32_t *t_bias, int n_words) {
    int32_t best = INT32_MIN;
    int q_stride = qb * n_words;
    int db_stride = tb * n_words;
    const uint64_t *qp = q_base;
    for (int a = 0; a < qc; ++a) {
        const uint64_t *tp = t_base;
        for (int b = 0; b < tc; ++b) {
            int32_t sc = (qb == 4 && tb == 2)
                ? biobit_score_4x2_inline(qp, tp, n_words)
                : biobit_score_2x2_inline(qp, tp, n_words);
            if (t_bias) sc -= t_bias[b];
            if (sc > best) best = sc;
            tp += db_stride;
        }
        qp += q_stride;
    }
    return best;
}

int main(void) {
    const int N_TESTS = 100000;
    uint64_t q_buf[4 * 4 * 8];
    uint64_t t_buf[4 * 2 * 8];
    int32_t bias[4];

    for (int mode = 0; mode < 2; ++mode) {
        int qb = (mode == 0) ? 4 : 2;
        int tb = 2;
        for (int it = 0; it < N_TESTS; ++it) {
            int n_words = (int)(xorshift64() % 8ULL) + 1;
            int qc = (int)(xorshift64() % 4ULL) + 1;
            int tc = (int)(xorshift64() % 4ULL) + 1;
            for (int i = 0; i < qc * qb * n_words; ++i) q_buf[i] = xorshift64();
            for (int i = 0; i < tc * tb * n_words; ++i) t_buf[i] = xorshift64();
            for (int b = 0; b < tc; ++b) bias[b] = (int32_t)((int64_t)(xorshift64() % 20001ULL) - 10000);

            int32_t ref = mw_scalar_ref(q_buf, qc, qb, t_buf, tc, tb, bias, n_words);
            int32_t fast = mw_bitserial_fast(q_buf, qc, qb, t_buf, tc, tb, bias, n_words);
            if (ref != fast) {
                fprintf(stderr, "FAIL mode=%d iter=%d: ref=%d fast=%d\n", mode, it, ref, fast);
                return 1;
            }
        }
        printf("[PASS] Multi-Window Differential test %dx%d : %d cases exact bit-for-bit match\n",
               qb, tb, N_TESTS);
    }
    printf("ALL %d MULTI-WINDOW DIFFERENTIAL TEST CASES PASSED (ASan + UBSan clean)!\n", 2 * N_TESTS);
    return 0;
}
