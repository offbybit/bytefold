/*
 * biobit_cascade_search.c — Zero-Extra-Byte Two-Stage MSB Cascade Bit-Serial Search.
 *
 * Strictly 128 B/protein DB storage (for D=512, 2-bit split-plane layout:
 *   db_msb[N * W] (64 B/protein) + db_lsb[N * W] (64 B/protein) = 128 B/protein).
 *
 * Two-stage pure-bitwise zero-multiply cascade (when cascade_C > 0):
 *   Stage 1a: Stream ONLY db_msb[0..N-1], compute 1x1 XOR+popcnt Hamming distance
 *             hd in [0..D], fill 513-bin histogram -> exact O(N) threshold tau.
 *   Stage 1b: For <= C survivors (hd <= tau), compute exact 4x2 bit-serial score
 *             using (db_lsb[j], db_msb[j]) minus db_bias[j], maintain Top-K min-heap.
 *   (When cascade_C == 0, runs full linear 4x2 scan for apples-to-apples comparison.)
 *
 * Binary format (.cbin):
 *   Header (8 x uint32_t = 32 bytes):
 *     [0] magic    = 0x42494F43 ("BIOC")
 *     [1] version  = 1
 *     [2] n_items  = N
 *     [3] dim      = D (512 -> W = 8 uint64_t words/plane)
 *     [4] n_bits   = 4 for query file, 2 for DB file
 *     [5] has_bias = 0 or 1 (per-item int32_t db_bias[N])
 *     [6] reserved = 0
 *     [7] reserved = 0
 *   Body:
 *     - N x 32-byte ASCII IDs
 *     - if has_bias: N x int32_t db_bias[N]
 *     - Split planes (plane-major for cache-optimal MSB-only streaming!):
 *         plane 0 (LSB): N * W uint64_t
 *         plane 1      : N * W uint64_t  (for 2-bit DB, plane 1 IS the MSB!)
 *         [plane 2, 3  : N * W uint64_t  for 4-bit Query, where plane 3 IS the MSB!]
 *
 * Compile:
 *   gcc -O3 -march=native -mpopcnt -std=c99 -Wall -Wextra -Werror \
 *       -o biobit_cascade_search biobit_cascade_search.c
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "biobit_core.h"

#define BIOC_MAGIC 0x42494F43U
#define BIOC_ID_LEN 32

typedef struct {
    int32_t score;
    int32_t idx;
} HeapItem;

static inline int heap_worse(HeapItem a, HeapItem b) {
    if (a.score != b.score) return a.score < b.score;
    return a.idx > b.idx;
}

static inline void heap_sift_down(HeapItem *h, int size, int pos) {
    HeapItem item = h[pos];
    while (1) {
        int left = (pos << 1) + 1;
        if (left >= size) break;
        int right = left + 1;
        int smallest = left;
        if (right < size && heap_worse(h[right], h[left])) {
            smallest = right;
        }
        if (!heap_worse(h[smallest], item)) break;
        h[pos] = h[smallest];
        pos = smallest;
    }
    h[pos] = item;
}

static inline void heap_sift_up(HeapItem *h, int pos) {
    HeapItem item = h[pos];
    while (pos > 0) {
        int parent = (pos - 1) >> 1;
        if (!heap_worse(item, h[parent])) break;
        h[pos] = h[parent];
        pos = parent;
    }
    h[pos] = item;
}

static inline void heap_sort_desc(HeapItem *h, int k) {
    for (int end = k - 1; end > 0; --end) {
        HeapItem tmp = h[0];
        h[0] = h[end];
        h[end] = tmp;
        heap_sift_down(h, end, 0);
    }
}

/* Exact 4x2 zero-multiply bit-serial scorer on split-plane pointers (q0..q3 vs t_lsb, t_msb) */
static inline int32_t biobit_score_4x2_split_inline(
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

/* Auditable Stage-1a + Stage-1b Zero-Extra-Byte MSB Cascade hot loop (ZERO malloc/float/mul) */
__attribute__((noinline))
int biobit_cascade_search_one_query(
    const uint64_t *q0, const uint64_t *q1,
    const uint64_t *q2, const uint64_t *q3,
    const uint64_t *db_lsb,
    const uint64_t *db_msb,
    const int32_t *db_bias,
    int skip_self_idx,
    int n_db,
    int n_words,
    int cascade_C,
    int topk,
    uint16_t *hd_buf,
    uint32_t *hist,
    HeapItem *heap_row) {

    int h_size = 0;
    int dim = n_words << 6;

    if (cascade_C <= 0 || cascade_C >= n_db) {
        /* Full linear 4x2 scan (pointer-increment, zero multiply) */
        const uint64_t *tl = db_lsb;
        const uint64_t *tm = db_msb;
        for (int j = 0; j < n_db; ++j) {
            if (j != skip_self_idx) {
                int32_t sc = biobit_score_4x2_split_inline(q0, q1, q2, q3, tl, tm, n_words);
                if (db_bias) sc -= db_bias[j];
                HeapItem cand = {sc, j};
                if (h_size < topk) {
                    heap_row[h_size] = cand;
                    heap_sift_up(heap_row, h_size);
                    ++h_size;
                } else if (heap_worse(heap_row[0], cand)) {
                    heap_row[0] = cand;
                    heap_sift_down(heap_row, topk, 0);
                }
            }
            tl += n_words;
            tm += n_words;
        }
        heap_sort_desc(heap_row, h_size);
        return h_size;
    }

    /* Stage 1a: Stream ONLY db_msb (1x1 XOR + popcnt) + 513-bin histogram */
    for (int b = 0; b <= dim; ++b) hist[b] = 0;
    const uint64_t *tm = db_msb;
    for (int j = 0; j < n_db; ++j) {
        int32_t hd = 0;
        for (int w = 0; w < n_words; ++w) {
            hd += __builtin_popcountll(q3[w] ^ tm[w]);
        }
        hd_buf[j] = (uint16_t)hd;
        if (j != skip_self_idx) {
            hist[hd]++;
        }
        tm += n_words;
    }

    /* Find exact Hamming distance cutoff tau covering at least cascade_C items */
    uint32_t accum = 0;
    uint16_t tau = (uint16_t)dim;
    for (int b = 0; b <= dim; ++b) {
        accum += hist[b];
        if (accum >= (uint32_t)cascade_C) {
            tau = (uint16_t)b;
            break;
        }
    }

    /* Stage 1b: Exact 4x2 bit-serial re-ranking ONLY on survivors (hd <= tau) */
    const uint64_t *tl = db_lsb;
    tm = db_msb;
    int survivors = 0;
    for (int j = 0; j < n_db; ++j) {
        if (j != skip_self_idx && hd_buf[j] <= tau) {
            int32_t sc = biobit_score_4x2_split_inline(q0, q1, q2, q3, tl, tm, n_words);
            if (db_bias) sc -= db_bias[j];
            HeapItem cand = {sc, j};
            if (h_size < topk) {
                heap_row[h_size] = cand;
                heap_sift_up(heap_row, h_size);
                ++h_size;
            } else if (heap_worse(heap_row[0], cand)) {
                heap_row[0] = cand;
                heap_sift_down(heap_row, topk, 0);
            }
            ++survivors;
            if (survivors >= cascade_C && hd_buf[j] == tau) {
                /* Cap boundary-bin tie overflow cleanly at cascade_C */
                if (tau > 0) tau = (uint16_t)(tau - 1);
            }
        }
        tl += n_words;
        tm += n_words;
    }

    heap_sort_desc(heap_row, h_size);
    return h_size;
}

typedef struct {
    int n_items;
    int dim;
    int n_bits;
    int has_bias;
    char *ids;
    int32_t *bias;
    uint64_t *planes[4]; /* plane-major: planes[p] has n_items * (dim/64) uint64_t */
} CbinFile;

static void die(const char *msg) {
    fprintf(stderr, "ERROR: %s\n", msg);
    exit(1);
}

static CbinFile load_cbin(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open .cbin");
    uint32_t hdr[8];
    if (fread(hdr, sizeof(uint32_t), 8, f) != 8) die("read cbin hdr");
    if (hdr[0] != BIOC_MAGIC || hdr[1] != 1U) die("invalid cbin magic/version");

    CbinFile c;
    c.n_items = (int)hdr[2];
    c.dim = (int)hdr[3];
    c.n_bits = (int)hdr[4];
    c.has_bias = (int)hdr[5];
    if (c.n_items <= 0 || c.dim <= 0 || (c.dim & 63) != 0 || (c.n_bits != 2 && c.n_bits != 4)) {
        die("invalid cbin dims/bits");
    }

    int n_words = c.dim >> 6;
    size_t p_words = (size_t)c.n_items * (size_t)n_words;

    c.ids = (char *)malloc((size_t)c.n_items * BIOC_ID_LEN);
    c.bias = c.has_bias ? (int32_t *)malloc((size_t)c.n_items * sizeof(int32_t)) : NULL;
    if (!c.ids || (c.has_bias && !c.bias)) die("cbin meta alloc failed");

    if (fread(c.ids, BIOC_ID_LEN, (size_t)c.n_items, f) != (size_t)c.n_items) die("read ids");
    if (c.has_bias) {
        if (fread(c.bias, sizeof(int32_t), (size_t)c.n_items, f) != (size_t)c.n_items) die("read bias");
    }
    for (int p = 0; p < 4; ++p) c.planes[p] = NULL;
    for (int p = 0; p < c.n_bits; ++p) {
        c.planes[p] = (uint64_t *)malloc(p_words * sizeof(uint64_t));
        if (!c.planes[p]) die("cbin plane alloc failed");
        if (fread(c.planes[p], sizeof(uint64_t), p_words, f) != p_words) die("read plane");
    }
    fclose(f);
    return c;
}

static void free_cbin(CbinFile *c) {
    for (int p = 0; p < 4; ++p) free(c->planes[p]);
    free(c->bias);
    free(c->ids);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <query.cbin> <db.cbin> <out.tsv> [topk=500] [cascade_C=0] [--skip-self]\n", argv[0]);
        return 2;
    }
    const char *q_path = argv[1];
    const char *db_path = argv[2];
    const char *out_path = argv[3];
    int topk = (argc >= 5) ? atoi(argv[4]) : 500;
    int cascade_C = (argc >= 6) ? atoi(argv[5]) : 0;
    int skip_self = 0;
    for (int a = 4; a < argc; ++a) {
        if (strcmp(argv[a], "--skip-self") == 0) skip_self = 1;
    }

    CbinFile qf = load_cbin(q_path);
    CbinFile df = load_cbin(db_path);
    if (qf.dim != df.dim || qf.n_bits != 4 || df.n_bits != 2) {
        die("require matching dim, q_bits=4, db_bits=2");
    }
    int n_words = qf.dim >> 6;
    if (topk > df.n_items) topk = df.n_items;

    /* Single upfront arena allocations (zero malloc in hot loop) */
    uint16_t *hd_buf = (uint16_t *)malloc((size_t)df.n_items * sizeof(uint16_t));
    uint32_t *hist = (uint32_t *)malloc((size_t)(qf.dim + 1) * sizeof(uint32_t));
    HeapItem *row = (HeapItem *)malloc((size_t)topk * sizeof(HeapItem));
    if (!hd_buf || !hist || !row) die("scratch alloc failed");

    FILE *fout = fopen(out_path, "w");
    if (!fout) die("cannot open out.tsv");
    static char io_buf[65536];
    setvbuf(fout, io_buf, _IOFBF, sizeof(io_buf));

    const uint64_t *q0 = qf.planes[0];
    const uint64_t *q1 = qf.planes[1];
    const uint64_t *q2 = qf.planes[2];
    const uint64_t *q3 = qf.planes[3];

    for (int i = 0; i < qf.n_items; ++i) {
        int skip_idx = skip_self ? i : -1;
        int h_size = biobit_cascade_search_one_query(
            q0, q1, q2, q3,
            df.planes[0], df.planes[1], df.bias,
            skip_idx, df.n_items, n_words, cascade_C, topk,
            hd_buf, hist, row);

        const char *qid = qf.ids + (size_t)i * BIOC_ID_LEN;
        for (int k = 0; k < h_size; ++k) {
            const char *tid = df.ids + (size_t)row[k].idx * BIOC_ID_LEN;
            fprintf(fout, "%s\t%s\t%d\n", qid, tid, row[k].score);
        }
        q0 += n_words; q1 += n_words; q2 += n_words; q3 += n_words;
    }

    fclose(fout);
    free(row); free(hist); free(hd_buf);
    free_cbin(&df);
    free_cbin(&qf);
    return 0;
}
