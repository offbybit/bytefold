/*
 * biobit_search.c — Pure C99 single-core zero-multiplication bit-serial All-vs-All search.
 *
 * Compile:
 *   gcc -O3 -march=native -mpopcnt -std=c99 -Wall -Wextra -Werror \
 *       -o biobit_search biobit_search.c
 *
 * Binary input format (.bbin):
 *   Header (8 x uint32_t = 32 bytes):
 *     [0] magic    = 0x42494F42 ("BIOB")
 *     [1] version  = 1
 *     [2] n_items  = N
 *     [3] dim      = D (multiple of 64)
 *     [4] q_bits   = query bit-width (1, 2, 4, 6, ...)
 *     [5] db_bits  = database bit-width (1, 2, 4, ...)
 *     [6] has_bias = 0 or 1
 *     [7] reserved = 0
 *   Body:
 *     - N x 32-byte null-terminated ASCII domain IDs
 *     - if has_bias: N x int32_t db_bias[N]
 *     - q_planes : N * q_bits  * (D/64) x uint64_t
 *     - db_planes: N * db_bits * (D/64) x uint64_t
 *
 * Hot loop invariants:
 *   - ZERO malloc/free inside biobit_search_all_vs_all
 *   - ZERO floating-point instructions
 *   - ZERO integer/FP multiplication instructions (audited via objdump -d)
 */

#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "biobit_core.h"
#include "bytefold_format.h"

#define BIOBIT_MAGIC 0x42494F42U
#define BIOBIT_ID_LEN 32U

/* 16-byte power-of-2 struct so heap indexing uses shifts/adds (ZERO imul!) */
typedef struct {
    uint64_t idx;
    int32_t score;
    int32_t pad_;
} HeapItem;

static inline int heap_worse(HeapItem a, HeapItem b) {
    /* Min-heap root is the smallest score (tie-break: larger idx is worse) */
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

/* Sort small top-K buffer descending by score (heapsort using our min-heap, zero mul!) */
static inline void heap_sort_desc(HeapItem *h, int k) {
    for (int end = k - 1; end > 0; --end) {
        HeapItem tmp = h[0];
        h[0] = h[end];
        h[end] = tmp;
        heap_sift_down(h, end, 0);
    }
}

/* Auditable noinline scoring wrappers */
__attribute__((noinline))
int32_t biobit_score_1x1(const uint64_t *q, const uint64_t *t, int n_words) {
    return biobit_score_1x1_inline(q, t, n_words);
}

__attribute__((noinline))
int32_t biobit_score_2x2(const uint64_t *q, const uint64_t *t, int n_words) {
    return biobit_score_2x2_inline(q, t, n_words);
}

__attribute__((noinline))
int32_t biobit_score_4x2(const uint64_t *q, const uint64_t *t, int n_words) {
    return biobit_score_4x2_inline(q, t, n_words);
}

__attribute__((noinline))
int32_t biobit_score_general(
    const uint64_t *q, int q_bits,
    const uint64_t *t, int t_bits,
    int n_words) {
    return biobit_score_bitserial_inline(q, q_bits, t, t_bits, n_words);
}

/*
 * Single-query zero-malloc, zero-float, zero-multiply scan + Top-K min-heap.
 * Used by both batch mode and streaming mode (which removes the 44.8 MB
 * all-queries result buffer for minimal real Max RSS).
 */
__attribute__((noinline))
int biobit_search_one_query(
    const uint64_t *q_ptr,
    const uint64_t *db_planes,
    const int32_t *db_bias,
    int64_t query_idx,
    uint64_t n_items,
    int n_words,
    int q_bits,
    int db_bits,
    size_t db_stride,
    int topk,
    HeapItem *heap_row) {

    int h_size = 0;
    const uint64_t *t_ptr = db_planes;

    if (q_bits == 1 && db_bits == 1) {
        for (uint64_t j = 0ULL; j < n_items; ++j) {
            if ((int64_t)j != query_idx) {
                int32_t sc = biobit_score_1x1_inline(q_ptr, t_ptr, n_words);
                if (db_bias) sc -= db_bias[j];
                HeapItem cand;
                cand.idx = j; cand.score = sc; cand.pad_ = 0;
                if (h_size < topk) {
                    heap_row[h_size] = cand;
                    heap_sift_up(heap_row, h_size);
                    ++h_size;
                } else if (heap_worse(heap_row[0], cand)) {
                    heap_row[0] = cand;
                    heap_sift_down(heap_row, topk, 0);
                }
            }
            t_ptr += db_stride;
        }
    } else if (q_bits == 2 && db_bits == 2) {
        for (uint64_t j = 0ULL; j < n_items; ++j) {
            if ((int64_t)j != query_idx) {
                int32_t sc = biobit_score_2x2_inline(q_ptr, t_ptr, n_words);
                if (db_bias) sc -= db_bias[j];
                HeapItem cand;
                cand.idx = j; cand.score = sc; cand.pad_ = 0;
                if (h_size < topk) {
                    heap_row[h_size] = cand;
                    heap_sift_up(heap_row, h_size);
                    ++h_size;
                } else if (heap_worse(heap_row[0], cand)) {
                    heap_row[0] = cand;
                    heap_sift_down(heap_row, topk, 0);
                }
            }
            t_ptr += db_stride;
        }
    } else if (q_bits == 4 && db_bits == 2) {
        for (uint64_t j = 0ULL; j < n_items; ++j) {
            if ((int64_t)j != query_idx) {
                int32_t sc = biobit_score_4x2_inline(q_ptr, t_ptr, n_words);
                if (db_bias) sc -= db_bias[j];
                HeapItem cand;
                cand.idx = j; cand.score = sc; cand.pad_ = 0;
                if (h_size < topk) {
                    heap_row[h_size] = cand;
                    heap_sift_up(heap_row, h_size);
                    ++h_size;
                } else if (heap_worse(heap_row[0], cand)) {
                    heap_row[0] = cand;
                    heap_sift_down(heap_row, topk, 0);
                }
            }
            t_ptr += db_stride;
        }
    } else {
        for (uint64_t j = 0ULL; j < n_items; ++j) {
            if ((int64_t)j != query_idx) {
                int32_t sc = biobit_score_bitserial_inline(
                    q_ptr, q_bits, t_ptr, db_bits, n_words);
                if (db_bias) sc -= db_bias[j];
                HeapItem cand;
                cand.idx = j; cand.score = sc; cand.pad_ = 0;
                if (h_size < topk) {
                    heap_row[h_size] = cand;
                    heap_sift_up(heap_row, h_size);
                    ++h_size;
                } else if (heap_worse(heap_row[0], cand)) {
                    heap_row[0] = cand;
                    heap_sift_down(heap_row, topk, 0);
                }
            }
            t_ptr += db_stride;
        }
    }

    heap_sort_desc(heap_row, h_size);
    return h_size;
}

/*
 * Batch All-vs-All Stage-1 search hot loop (zero malloc, zero float, zero multiply).
 */
__attribute__((noinline))
void biobit_search_all_vs_all(
    const uint64_t *q_planes,
    const uint64_t *db_planes,
    const int32_t *db_bias,
    uint64_t n_items,
    int n_words,
    int q_bits,
    int db_bits,
    size_t q_stride,
    size_t db_stride,
    int topk,
    HeapItem *out_topk) {

    const uint64_t *q_ptr = q_planes;
    HeapItem *heap_row = out_topk;

    for (uint64_t i = 0ULL; i < n_items; ++i) {
        (void)biobit_search_one_query(
            q_ptr, db_planes, db_bias, (int64_t)i,
            n_items, n_words, q_bits, db_bits, db_stride,
            topk, heap_row);
        q_ptr += q_stride;
        heap_row += (size_t)topk;
    }
}

static void die(const char *msg) {
    fprintf(stderr, "ERROR: %s\n", msg);
    exit(1);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input.bbin> <output.tsv> [topk=500] [--stream]\n", argv[0]);
        return 2;
    }
    const char *in_path = argv[1];
    const char *out_path = argv[2];
    int topk = 500;
    int streaming = 0;
    for (int a = 3; a < argc; ++a) {
        if (strcmp(argv[a], "--stream") == 0) {
            streaming = 1;
        } else {
            topk = atoi(argv[a]);
        }
    }
    if (topk <= 0) die("topk must be > 0");

    FILE *fin = fopen(in_path, "rb");
    if (!fin) die("cannot open input .bbin");

    uint32_t hdr[8];
    if (fread(hdr, sizeof(uint32_t), 8U, fin) != 8U) die("failed reading header");
    if (hdr[0] != BIOBIT_MAGIC || hdr[1] != 1U) die("invalid magic/version");

    uint64_t n_items = (uint64_t)hdr[2];
    int dim          = (int)hdr[3];
    int q_bits       = (int)hdr[4];
    int db_bits      = (int)hdr[5];
    int has_bias     = (int)hdr[6];

    if (n_items <= 1ULL || dim <= 0 || (dim & 63) != 0 || q_bits <= 0 || db_bits <= 0) {
        die("invalid n_items/dim/bits");
    }
    if ((uint64_t)topk >= n_items) topk = (int)(n_items - 1ULL);

    int n_words      = dim >> 6;
    size_t q_stride  = (size_t)q_bits * (size_t)n_words;
    size_t db_stride = (size_t)db_bits * (size_t)n_words;

    uint64_t ids_bytes = 0ULL, bias_bytes = 0ULL, q_words = 0ULL, db_words = 0ULL;
    uint64_t q_bytes = 0ULL, db_bytes = 0ULL;
    if (!bf_mul_u64(n_items, (uint64_t)BIOBIT_ID_LEN, &ids_bytes) ||
        !bf_mul_u64(n_items, sizeof(int32_t), &bias_bytes) ||
        !bf_mul_u64(n_items, (uint64_t)q_stride, &q_words) ||
        !bf_mul_u64(q_words, sizeof(uint64_t), &q_bytes) ||
        !bf_mul_u64(n_items, (uint64_t)db_stride, &db_words) ||
        !bf_mul_u64(db_words, sizeof(uint64_t), &db_bytes)) {
        die("64-bit size overflow in .bbin header");
    }

    /* Single upfront contiguous arena allocations (zero malloc in hot loop) */
    char *ids = (char *)malloc((size_t)ids_bytes);
    int32_t *db_bias = has_bias ? (int32_t *)malloc((size_t)bias_bytes) : NULL;
    uint64_t *q_planes = (uint64_t *)malloc((size_t)q_bytes);
    uint64_t *db_planes = (uint64_t *)malloc((size_t)db_bytes);

    if (!ids || (has_bias && !db_bias) || !q_planes || !db_planes) {
        die("arena allocation failed");
    }

    if (fread(ids, BIOBIT_ID_LEN, (size_t)n_items, fin) != (size_t)n_items) {
        die("failed reading IDs");
    }
    if (has_bias) {
        if (fread(db_bias, sizeof(int32_t), (size_t)n_items, fin) != (size_t)n_items) {
            die("failed reading db_bias");
        }
    }
    if (fread(q_planes, sizeof(uint64_t), (size_t)q_words, fin) != (size_t)q_words) {
        die("failed reading q_planes");
    }
    if (fread(db_planes, sizeof(uint64_t), (size_t)db_words, fin) != (size_t)db_words) {
        die("failed reading db_planes");
    }
    fclose(fin);

    FILE *fout = fopen(out_path, "w");
    if (!fout) die("cannot open output TSV");

    if (streaming) {
        static char stream_io_buf[65536];
        setvbuf(fout, stream_io_buf, _IOFBF, sizeof(stream_io_buf));
        HeapItem *row = (HeapItem *)malloc((size_t)topk * sizeof(HeapItem));
        if (!row) die("streaming topk buffer allocation failed");

        const uint64_t *q_ptr = q_planes;
        for (uint64_t i = 0ULL; i < n_items; ++i) {
            int h_size = biobit_search_one_query(
                q_ptr, db_planes, db_bias, (int64_t)i,
                n_items, n_words, q_bits, db_bits, db_stride,
                topk, row);
            const char *qid = ids + (size_t)(i * (uint64_t)BIOBIT_ID_LEN);
            for (int k = 0; k < h_size; ++k) {
                const char *tid = ids + (size_t)(row[k].idx * (uint64_t)BIOBIT_ID_LEN);
                fprintf(fout, "%s\t%s\t%d\n", qid, tid, row[k].score);
            }
            q_ptr += q_stride;
        }
        free(row);
    } else {
        static char io_buf[1 << 20];
        setvbuf(fout, io_buf, _IOFBF, sizeof(io_buf));
        uint64_t out_cnt = 0ULL, out_bytes = 0ULL;
        if (!bf_mul_u64(n_items, (uint64_t)topk, &out_cnt) ||
            !bf_mul_u64(out_cnt, sizeof(HeapItem), &out_bytes)) {
            die("batch out_topk size overflow");
        }
        HeapItem *out_topk = (HeapItem *)malloc((size_t)out_bytes);
        if (!out_topk) die("batch out_topk allocation failed");

        biobit_search_all_vs_all(
            q_planes, db_planes, db_bias,
            n_items, n_words, q_bits, db_bits, q_stride, db_stride,
            topk, out_topk);

        const HeapItem *row = out_topk;
        for (uint64_t i = 0ULL; i < n_items; ++i) {
            const char *qid = ids + (size_t)(i * (uint64_t)BIOBIT_ID_LEN);
            for (int k = 0; k < topk; ++k) {
                const char *tid = ids + (size_t)(row[k].idx * (uint64_t)BIOBIT_ID_LEN);
                fprintf(fout, "%s\t%s\t%d\n", qid, tid, row[k].score);
            }
            row += (size_t)topk;
        }
        free(out_topk);
    }

    fclose(fout);
    free(db_planes);
    free(q_planes);
    free(db_bias);
    free(ids);
    return 0;
}
