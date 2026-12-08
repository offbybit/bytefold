#ifndef BIOBIT_CORE_H
#define BIOBIT_CORE_H

#include <stddef.h>
#include <stdint.h>

/*
 * Exact signed bit-serial inner product using ONLY XOR, __builtin_popcountll,
 * bit-shifts, and integer add/sub (ZERO multiplications, ZERO floating-point).
 *
 * Encoding convention:
 *   Each coordinate d in [0, D-1] is quantized to an unsigned b-bit integer
 *     v_d = sum_{p=0}^{b-1} (bit(d, p) << p)   in [0, 2^b - 1]
 *   representing the centered odd signed integer:
 *     s_d = 2 * v_d - (2^b - 1) = sum_{p=0}^{b-1} (2 * bit(d, p) - 1) << p
 *   Therefore:
 *     sum_{d=0}^{D-1} s_q[d] * s_t[d]
 *       = sum_{p=0}^{b_q-1} sum_{r=0}^{b_t-1}
 *           (D - 2 * popcnt(Q_p XOR T_r)) << (p + r)
 *
 * Bit-plane layout for one protein (contiguous, W = D / 64 uint64_t words/plane):
 *   plane p occupies words [p * W .. p * W + W - 1], with p = 0 (LSB) .. b-1 (MSB).
 */

/* 20-line naive scalar reference function for differential testing */
static inline int32_t biobit_score_scalar_ref(
    const uint64_t *q_planes, int q_bits,
    const uint64_t *t_planes, int t_bits,
    int n_words) {
    int32_t total = 0;
    int32_t q_offset = (1 << q_bits) - 1;
    int32_t t_offset = (1 << t_bits) - 1;
    for (int w = 0; w < n_words; ++w) {
        for (int bit = 0; bit < 64; ++bit) {
            int32_t qv = 0, tv = 0;
            for (int p = 0; p < q_bits; ++p)
                qv |= (int32_t)((q_planes[(size_t)p * (size_t)n_words + (size_t)w] >> bit) & 1ULL) << p;
            for (int r = 0; r < t_bits; ++r)
                tv |= (int32_t)((t_planes[(size_t)r * (size_t)n_words + (size_t)w] >> bit) & 1ULL) << r;
            total += ((qv << 1) - q_offset) * ((tv << 1) - t_offset);
        }
    }
    return total;
}

/* General zero-multiplication bit-serial kernel (works for any q_bits, t_bits >= 1) */
static inline int32_t biobit_score_bitserial_inline(
    const uint64_t *q_planes, int q_bits,
    const uint64_t *t_planes, int t_bits,
    int n_words) {
    uint64_t dim = (uint64_t)n_words << 6;
    int64_t acc = 0;
    const uint64_t *qp = q_planes;
    for (int p = 0; p < q_bits; ++p) {
        const uint64_t *tp = t_planes;
        for (int r = 0; r < t_bits; ++r) {
            uint64_t hd = 0ULL;
            for (int w = 0; w < n_words; ++w) {
                hd += (uint64_t)__builtin_popcountll(qp[w] ^ tp[w]);
            }
            unsigned int sh = (unsigned int)(p + r);
            acc += (int64_t)(dim << sh) - (int64_t)(hd << (sh + 1U));
            tp += n_words;
        }
        qp += n_words;
    }
    return (int32_t)acc;
}

/* Specialized fast zero-multiply kernels for 1x1, 2x2, 4x2, and split-plane 4x2 */
static inline int32_t biobit_score_1x1_inline(
    const uint64_t *q, const uint64_t *t, int n_words) {
    uint64_t hd = 0ULL;
    for (int w = 0; w < n_words; ++w) {
        hd += (uint64_t)__builtin_popcountll(q[w] ^ t[w]);
    }
    uint64_t dim = (uint64_t)n_words << 6;
    return (int32_t)((int64_t)dim - (int64_t)(hd << 1));
}

static inline int32_t biobit_score_2x2_inline(
    const uint64_t *q, const uint64_t *t, int n_words) {
    const uint64_t *q0 = q;
    const uint64_t *q1 = q + n_words;
    const uint64_t *t0 = t;
    const uint64_t *t1 = t + n_words;
    uint64_t h00 = 0ULL, h01 = 0ULL, h10 = 0ULL, h11 = 0ULL;
    for (int w = 0; w < n_words; ++w) {
        uint64_t qa = q0[w], qb = q1[w];
        uint64_t ta = t0[w], tb = t1[w];
        h00 += (uint64_t)__builtin_popcountll(qa ^ ta);
        h01 += (uint64_t)__builtin_popcountll(qa ^ tb);
        h10 += (uint64_t)__builtin_popcountll(qb ^ ta);
        h11 += (uint64_t)__builtin_popcountll(qb ^ tb);
    }
    uint64_t dim = (uint64_t)n_words << 6;
    /* Prevent GCC from folding shift-add constants (9*64*n_words) into imul */
    __asm__ volatile("" : "+r"(dim));
    /* (dim - 2*h00) + 2*(dim - 2*h01) + 2*(dim - 2*h10) + 4*(dim - 2*h11)
     * = 9*dim - 2*(h00 + 2*(h01 + h10) + 4*h11)
     * Note: 9*dim = (dim << 3) + dim (zero multiply, unsigned shift avoids UB!) */
    uint64_t weighted_hd = h00 + ((h01 + h10) << 1) + (h11 << 2);
    return (int32_t)((int64_t)((dim << 3) + dim) - (int64_t)(weighted_hd << 1));
}

static inline int32_t biobit_score_4x2_inline(
    const uint64_t *q, const uint64_t *t, int n_words) {
    const uint64_t *q0 = q;
    const uint64_t *q1 = q0 + n_words;
    const uint64_t *q2 = q1 + n_words;
    const uint64_t *q3 = q2 + n_words;
    const uint64_t *t0 = t;
    const uint64_t *t1 = t0 + n_words;
    uint64_t h0 = 0ULL, h1 = 0ULL, h2 = 0ULL, h3 = 0ULL, h4 = 0ULL;
    for (int w = 0; w < n_words; ++w) {
        uint64_t ta = t0[w], tb = t1[w];
        uint64_t a0 = q0[w], a1 = q1[w], a2 = q2[w], a3 = q3[w];
        /* Group by identical shift weight (p + r):
         * weight 0: (0,0)
         * weight 1: (0,1), (1,0)
         * weight 2: (1,1), (2,0)
         * weight 3: (2,1), (3,0)
         * weight 4: (3,1) */
        h0 += (uint64_t)__builtin_popcountll(a0 ^ ta);
        h1 += (uint64_t)__builtin_popcountll(a0 ^ tb) + (uint64_t)__builtin_popcountll(a1 ^ ta);
        h2 += (uint64_t)__builtin_popcountll(a1 ^ tb) + (uint64_t)__builtin_popcountll(a2 ^ ta);
        h3 += (uint64_t)__builtin_popcountll(a2 ^ tb) + (uint64_t)__builtin_popcountll(a3 ^ ta);
        h4 += (uint64_t)__builtin_popcountll(a3 ^ tb);
    }
    uint64_t dim = (uint64_t)n_words << 6;
    __asm__ volatile("" : "+r"(dim));
    /* Constant = 15 * 3 * dim = 45 * dim = (32 + 8 + 4 + 1) * dim */
    uint64_t c_dim = (dim << 5) + (dim << 3) + (dim << 2) + dim;
    uint64_t weighted_hd = h0 + (h1 << 1) + (h2 << 2) + (h3 << 3) + (h4 << 4);
    return (int32_t)((int64_t)c_dim - (int64_t)(weighted_hd << 1));
}

/* Single-source-of-truth split-plane 4x2 scorer (used by production cascade search & diff tests) */
static inline int32_t biobit_score_4x2_split_inline(
    const uint64_t *q0, const uint64_t *q1,
    const uint64_t *q2, const uint64_t *q3,
    const uint64_t *t_lsb, const uint64_t *t_msb,
    int n_words) {
    uint64_t h0 = 0ULL, h1 = 0ULL, h2 = 0ULL, h3 = 0ULL, h4 = 0ULL;
    for (int w = 0; w < n_words; ++w) {
        uint64_t ta = t_lsb[w], tb = t_msb[w];
        uint64_t a0 = q0[w], a1 = q1[w], a2 = q2[w], a3 = q3[w];
        h0 += (uint64_t)__builtin_popcountll(a0 ^ ta);
        h1 += (uint64_t)__builtin_popcountll(a0 ^ tb) + (uint64_t)__builtin_popcountll(a1 ^ ta);
        h2 += (uint64_t)__builtin_popcountll(a1 ^ tb) + (uint64_t)__builtin_popcountll(a2 ^ ta);
        h3 += (uint64_t)__builtin_popcountll(a2 ^ tb) + (uint64_t)__builtin_popcountll(a3 ^ ta);
        h4 += (uint64_t)__builtin_popcountll(a3 ^ tb);
    }
    uint64_t dim = (uint64_t)n_words << 6;
    __asm__ volatile("" : "+r"(dim));
    uint64_t c_dim = (dim << 5) + (dim << 3) + (dim << 2) + dim;
    uint64_t weighted_hd = h0 + (h1 << 1) + (h2 << 2) + (h3 << 3) + (h4 << 4);
    return (int32_t)((int64_t)c_dim - (int64_t)(weighted_hd << 1));
}

/* Single-source-of-truth Max-Window scorer (used by production mw_search & diff tests) */
static inline int32_t biobit_mw_pair_score_inline(
    const uint64_t *q_win_base,
    int q_wcount,
    int q_bits,
    size_t q_stride,
    const uint64_t *t_win_base,
    int t_wcount,
    int db_bits,
    size_t db_stride,
    const int32_t *t_bias_base,
    int n_words) {
    int32_t best = (-2147483647 - 1);
    const uint64_t *qp = q_win_base;
    if (q_bits == 4 && db_bits == 2) {
        for (int a = 0; a < q_wcount; ++a) {
            const uint64_t *tp = t_win_base;
            for (int b = 0; b < t_wcount; ++b) {
                int32_t sc = biobit_score_4x2_inline(qp, tp, n_words);
                if (t_bias_base) sc -= t_bias_base[b];
                if (sc > best) best = sc;
                tp += db_stride;
            }
            qp += q_stride;
        }
    } else if (q_bits == 2 && db_bits == 2) {
        for (int a = 0; a < q_wcount; ++a) {
            const uint64_t *tp = t_win_base;
            for (int b = 0; b < t_wcount; ++b) {
                int32_t sc = biobit_score_2x2_inline(qp, tp, n_words);
                if (t_bias_base) sc -= t_bias_base[b];
                if (sc > best) best = sc;
                tp += db_stride;
            }
            qp += q_stride;
        }
    } else {
        for (int a = 0; a < q_wcount; ++a) {
            const uint64_t *tp = t_win_base;
            for (int b = 0; b < t_wcount; ++b) {
                int32_t sc = biobit_score_bitserial_inline(qp, q_bits, tp, db_bits, n_words);
                if (t_bias_base) sc -= t_bias_base[b];
                if (sc > best) best = sc;
                tp += db_stride;
            }
            qp += q_stride;
        }
    }
    return best;
}

#endif /* BIOBIT_CORE_H */
