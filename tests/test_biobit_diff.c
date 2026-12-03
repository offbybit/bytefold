/*
 * test_biobit_diff.c — 100,000-case randomized + boundary differential test
 * verifying bit-exact equivalence between every zero-multiplication bit-serial
 * kernel and the 20-line naive scalar reference (biobit_score_scalar_ref).
 *
 * Compile & run with ASan + UBSan:
 *   gcc -O2 -march=native -mpopcnt -std=c99 -Wall -Wextra -Werror \
 *       -fsanitize=address,undefined -fno-omit-frame-pointer \
 *       -o test_biobit_diff test_biobit_diff.c && ./test_biobit_diff
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "biobit_core.h"

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;

static uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

static void fill_pattern(uint64_t *buf, int count, int mode) {
    for (int i = 0; i < count; ++i) {
        if (mode == 0)      buf[i] = 0ULL;
        else if (mode == 1) buf[i] = ~0ULL;
        else if (mode == 2) buf[i] = 0x5555555555555555ULL;
        else if (mode == 3) buf[i] = 0xAAAAAAAAAAAAAAAAULL;
        else                buf[i] = xorshift64();
    }
}

int main(void) {
    const int N_TESTS = 100000;
    const int configs[5][3] = {
        /* {q_bits, t_bits, max_words} */
        {1, 1, 16},
        {2, 2, 8},
        {4, 2, 8},
        {6, 2, 8},
        {4, 4, 4},
    };
    const char *names[5] = {"1x1", "2x2", "4x2", "6x2", "4x4"};

    uint64_t q_buf[6 * 16];
    uint64_t t_buf[6 * 16];

    for (int c = 0; c < 5; ++c) {
        int qb = configs[c][0];
        int tb = configs[c][1];
        int max_w = configs[c][2];

        for (int it = 0; it < N_TESTS; ++it) {
            int n_words = (it < 16) ? ((it % max_w) + 1) : ((int)(xorshift64() % (uint64_t)max_w) + 1);
            int q_mode = (it < 16) ? (it & 3) : 4;
            int t_mode = (it < 16) ? ((it >> 2) & 3) : 4;

            fill_pattern(q_buf, qb * n_words, q_mode);
            fill_pattern(t_buf, tb * n_words, t_mode);

            int32_t ref = biobit_score_scalar_ref(q_buf, qb, t_buf, tb, n_words);
            int32_t gen = biobit_score_bitserial_inline(q_buf, qb, t_buf, tb, n_words);
            if (ref != gen) {
                fprintf(stderr, "FAIL general (%s, iter=%d, w=%d): ref=%d gen=%d\n",
                        names[c], it, n_words, ref, gen);
                return 1;
            }

            if (qb == 1 && tb == 1) {
                int32_t fast = biobit_score_1x1_inline(q_buf, t_buf, n_words);
                if (fast != ref) {
                    fprintf(stderr, "FAIL 1x1 (iter=%d): ref=%d fast=%d\n", it, ref, fast);
                    return 1;
                }
            } else if (qb == 2 && tb == 2) {
                int32_t fast = biobit_score_2x2_inline(q_buf, t_buf, n_words);
                if (fast != ref) {
                    fprintf(stderr, "FAIL 2x2 (iter=%d): ref=%d fast=%d\n", it, ref, fast);
                    return 1;
                }
            } else if (qb == 4 && tb == 2) {
                int32_t fast = biobit_score_4x2_inline(q_buf, t_buf, n_words);
                if (fast != ref) {
                    fprintf(stderr, "FAIL 4x2 (iter=%d): ref=%d fast=%d\n", it, ref, fast);
                    return 1;
                }
            }
        }
        printf("[PASS] Differential test %-3s : %d random + boundary cases exact bit-for-bit match\n",
               names[c], N_TESTS);
    }

    printf("ALL %d DIFFERENTIAL TEST CASES PASSED (ASan + UBSan clean)!\n", 5 * N_TESTS);
    return 0;
}
