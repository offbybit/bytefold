/*
 * biobit_mw_search.c — Multi-Scale Sliding-Window Pure C99 Zero-Multiplication Search.
 *
 * Supports both All-vs-All (query.mwbin == db.mwbin, skips self) and Cross-DB search
 * (e.g., 1,000 single-domain queries vs 2,500+ full-length multi-domain PDB chains).
 *
 * Compile:
 *   gcc -O3 -march=native -mpopcnt -std=c99 -Wall -Wextra -Werror \
 *       -o biobit_mw_search biobit_mw_search.c
 *
 * Binary format (.mwbin):
 *   Header (8 x uint32_t = 32 bytes):
 *     [0] magic        = 0x42494F57 ("BIOW")
 *     [1] version      = 1
 *     [2] n_items      = N (number of proteins)
 *     [3] n_total_wins = M_w (total windows across all N proteins)
 *     [4] dim          = D (multiple of 64)
 *     [5] n_bits       = bit-width stored in this file (q_bits for query, db_bits for db)
 *     [6] has_bias     = 0 or 1 (per-window int32_t bias)
 *     [7] reserved     = 0
 *   Body:
 *     - N x 32-byte null-terminated ASCII protein IDs
 *     - N x int32_t win_start[N] (starting window index for protein i)
 *     - N x int32_t win_count[N] (number of windows for protein i, >= 1)
 *     - if has_bias: M_w x int32_t win_bias[M_w]
 *     - planes: M_w * n_bits * (D/64) x uint64_t
 *
 * Hot loop invariants (audited via objdump -d):
 *   - ZERO malloc/free inside biobit_mw_search_one_query
 *   - ZERO floating-point instructions
 *   - ZERO integer/FP multiplication instructions (pointer increment only!)
 */

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "biobit_core.h"

#define BIOW_MAGIC 0x42494F57U
#define BIOW_ID_LEN 32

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

/*
 * Auditable zero-multiply Max-Window scorer for one query protein vs one target protein.
 * Computes max_{a in q_wins, b in t_wins} (bitserial_score(q_a, t_b) - t_bias[b]).
 */
__attribute__((noinline))
int32_t biobit_mw_pair_score(
    const uint64_t *q_win_base,
    int q_wcount,
    int q_bits,
    int q_stride,
    const uint64_t *t_win_base,
    int t_wcount,
    int db_bits,
    int db_stride,
    const int32_t *t_bias_base,
    int n_words) {

    int32_t best = INT32_MIN;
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

/*
 * Single-query zero-malloc, zero-float, zero-multiply multi-window scan + Top-K min-heap.
 */
__attribute__((noinline))
int biobit_mw_search_one_query(
    const uint64_t *q_win_base,
    int q_wcount,
    int q_bits,
    int q_stride,
    const uint64_t *db_planes,
    const int32_t *db_wcount,
    const int32_t *db_bias,
    int skip_self_idx,
    int n_db,
    int n_words,
    int db_bits,
    int db_stride,
    int topk,
    HeapItem *heap_row) {

    int h_size = 0;
    const uint64_t *t_ptr = db_planes;
    const int32_t *b_ptr = db_bias;

    for (int j = 0; j < n_db; ++j) {
        int tc = db_wcount[j];
        if (j != skip_self_idx) {
            int32_t best = INT32_MIN;
            const uint64_t *qp = q_win_base;

            if (q_bits == 4 && db_bits == 2) {
                for (int a = 0; a < q_wcount; ++a) {
                    const uint64_t *tp = t_ptr;
                    for (int b = 0; b < tc; ++b) {
                        int32_t sc = biobit_score_4x2_inline(qp, tp, n_words);
                        if (b_ptr) sc -= b_ptr[b];
                        if (sc > best) best = sc;
                        tp += db_stride;
                    }
                    qp += q_stride;
                }
            } else if (q_bits == 2 && db_bits == 2) {
                for (int a = 0; a < q_wcount; ++a) {
                    const uint64_t *tp = t_ptr;
                    for (int b = 0; b < tc; ++b) {
                        int32_t sc = biobit_score_2x2_inline(qp, tp, n_words);
                        if (b_ptr) sc -= b_ptr[b];
                        if (sc > best) best = sc;
                        tp += db_stride;
                    }
                    qp += q_stride;
                }
            } else {
                for (int a = 0; a < q_wcount; ++a) {
                    const uint64_t *tp = t_ptr;
                    for (int b = 0; b < tc; ++b) {
                        int32_t sc = biobit_score_bitserial_inline(qp, q_bits, tp, db_bits, n_words);
                        if (b_ptr) sc -= b_ptr[b];
                        if (sc > best) best = sc;
                        tp += db_stride;
                    }
                    qp += q_stride;
                }
            }

            HeapItem cand = {best, j};
            if (h_size < topk) {
                heap_row[h_size] = cand;
                heap_sift_up(heap_row, h_size);
                ++h_size;
            } else if (heap_worse(heap_row[0], cand)) {
                heap_row[0] = cand;
                heap_sift_down(heap_row, topk, 0);
            }
        }

        /* Advance t_ptr by tc * db_stride via loop (zero multiply!) */
        for (int b = 0; b < tc; ++b) {
            t_ptr += db_stride;
        }
        if (b_ptr) b_ptr += tc;
    }

    heap_sort_desc(heap_row, h_size);
    return h_size;
}

typedef struct {
    int n_items;
    int n_total_wins;
    int dim;
    int n_bits;
    int has_bias;
    char *ids;
    int32_t *win_start;
    int32_t *win_count;
    int32_t *win_bias;
    uint64_t *planes;
} MwFile;

static void die(const char *msg) {
    fprintf(stderr, "ERROR: %s\n", msg);
    exit(1);
}

static MwFile load_mwbin(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open .mwbin");
    uint32_t hdr[8];
    if (fread(hdr, sizeof(uint32_t), 8, f) != 8) die("failed reading mwbin header");
    if (hdr[0] != BIOW_MAGIC || hdr[1] != 1U) die("invalid mwbin magic/version");

    MwFile m;
    m.n_items = (int)hdr[2];
    m.n_total_wins = (int)hdr[3];
    m.dim = (int)hdr[4];
    m.n_bits = (int)hdr[5];
    m.has_bias = (int)hdr[6];
    if (m.n_items <= 0 || m.n_total_wins < m.n_items || m.dim <= 0 || (m.dim & 63) != 0) {
        die("invalid mwbin dimensions");
    }

    int n_words = m.dim >> 6;
    size_t plane_words = (size_t)m.n_total_wins * (size_t)m.n_bits * (size_t)n_words;

    m.ids = (char *)malloc((size_t)m.n_items * BIOW_ID_LEN);
    m.win_start = (int32_t *)malloc((size_t)m.n_items * sizeof(int32_t));
    m.win_count = (int32_t *)malloc((size_t)m.n_items * sizeof(int32_t));
    m.win_bias = m.has_bias ? (int32_t *)malloc((size_t)m.n_total_wins * sizeof(int32_t)) : NULL;
    m.planes = (uint64_t *)malloc(plane_words * sizeof(uint64_t));
    if (!m.ids || !m.win_start || !m.win_count || (m.has_bias && !m.win_bias) || !m.planes) {
        die("mwbin arena allocation failed");
    }

    if (fread(m.ids, BIOW_ID_LEN, (size_t)m.n_items, f) != (size_t)m.n_items) die("read ids");
    if (fread(m.win_start, sizeof(int32_t), (size_t)m.n_items, f) != (size_t)m.n_items) die("read win_start");
    if (fread(m.win_count, sizeof(int32_t), (size_t)m.n_items, f) != (size_t)m.n_items) die("read win_count");
    if (m.has_bias) {
        if (fread(m.win_bias, sizeof(int32_t), (size_t)m.n_total_wins, f) != (size_t)m.n_total_wins) {
            die("read win_bias");
        }
    }
    if (fread(m.planes, sizeof(uint64_t), plane_words, f) != plane_words) die("read planes");
    fclose(f);
    return m;
}

static void free_mwbin(MwFile *m) {
    free(m->planes);
    free(m->win_bias);
    free(m->win_count);
    free(m->win_start);
    free(m->ids);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <query.mwbin> <db.mwbin> <output.tsv> [topk=500] [--skip-self]\n", argv[0]);
        return 2;
    }
    const char *q_path = argv[1];
    const char *db_path = argv[2];
    const char *out_path = argv[3];
    int topk = 500;
    int skip_self = 0;
    for (int a = 4; a < argc; ++a) {
        if (strcmp(argv[a], "--skip-self") == 0) {
            skip_self = 1;
        } else {
            topk = atoi(argv[a]);
        }
    }
    if (topk <= 0) die("topk must be > 0");

    MwFile qf = load_mwbin(q_path);
    MwFile df = load_mwbin(db_path);
    if (qf.dim != df.dim) die("query and db dim mismatch");

    int n_words = qf.dim >> 6;
    int q_stride = qf.n_bits * n_words;
    int db_stride = df.n_bits * n_words;
    if (topk > df.n_items) topk = df.n_items;

    FILE *fout = fopen(out_path, "w");
    if (!fout) die("cannot open output TSV");
    static char io_buf[65536];
    setvbuf(fout, io_buf, _IOFBF, sizeof(io_buf));

    HeapItem *row = (HeapItem *)malloc((size_t)topk * sizeof(HeapItem));
    if (!row) die("topk buffer alloc failed");

    const uint64_t *q_ptr = qf.planes;
    for (int i = 0; i < qf.n_items; ++i) {
        int qc = qf.win_count[i];
        int skip_idx = skip_self ? i : -1;
        int h_size = biobit_mw_search_one_query(
            q_ptr, qc, qf.n_bits, q_stride,
            df.planes, df.win_count, df.win_bias,
            skip_idx, df.n_items, n_words, df.n_bits, db_stride,
            topk, row);

        const char *qid = qf.ids + (size_t)i * BIOW_ID_LEN;
        for (int k = 0; k < h_size; ++k) {
            const char *tid = df.ids + (size_t)row[k].idx * BIOW_ID_LEN;
            fprintf(fout, "%s\t%s\t%d\n", qid, tid, row[k].score);
        }
        for (int a = 0; a < qc; ++a) {
            q_ptr += q_stride;
        }
    }

    fclose(fout);
    free(row);
    free_mwbin(&df);
    free_mwbin(&qf);
    return 0;
}
