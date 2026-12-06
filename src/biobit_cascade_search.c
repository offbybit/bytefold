#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE

/*
 * biobit_cascade_search.c — Zero-Extra-Byte Two-Stage MSB Cascade Bit-Serial Search.
 *
 * Strictly 128 B/protein DB bit-plane storage (for D=512, 2-bit split-plane layout:
 *   db_msb[N * W] (64 B/protein) + db_lsb[N * W] (64 B/protein) = 128 B/protein).
 *
 * 214M-scale capabilities:
 *   - Read-only mmap() loader for both .cbin v1 (legacy) and .cbin v2 (64-bit offsets)
 *   - Optional --idmap <db.idmap> read-only mmap lookup for untruncated UniProt/AFDB IDs
 *   - Multi-core query-level OpenMP parallelism (-t <threads>) with deterministic TSV order
 *   - Dual-path Stage-1a/1b MSB Cascade:
 *       * Default (hd_buf != NULL): single-pass db_msb scan + uint16_t hd_buf
 *       * --low-mem (hd_buf == NULL, or auto-enabled when scratch > 32 GB):
 *         zero-hd_buf 2-pass db_msb scan (4 KB/thread scratch), bit-identical output!
 *   - Hot loop biobit_cascade_search_one_query:
 *       * ZERO malloc/free
 *       * ZERO floating-point instructions
 *       * ZERO hardware multiply / FMA instructions (audited via make audit / objdump -d)
 */

#include <errno.h>
#include <fcntl.h>
#ifdef _OPENMP
#include <omp.h>
#else
static inline int omp_get_thread_num(void) { return 0; }
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "biobit_core.h"
#include "bytefold_format.h"

static inline double monotonic_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/* 16-byte power-of-2 struct so heap indexing uses shifts/adds (ZERO imul!) */
typedef struct {
    uint64_t idx;
    int32_t score;
    int32_t pad_;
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
    int64_t skip_self_idx,
    uint64_t n_db,
    int n_words,
    uint64_t cascade_C,
    int topk,
    uint16_t *hd_buf,
    uint64_t *hist,
    HeapItem *heap_row,
    uint64_t *out_survivors) {

    int h_size = 0;
    int dim = n_words << 6;
    size_t step = (size_t)n_words;

    if (cascade_C == 0ULL || cascade_C >= n_db) {
        /* Full linear 4x2 scan (pointer-increment, zero multiply) */
        const uint64_t *tl = db_lsb;
        const uint64_t *tm = db_msb;
        for (uint64_t j = 0ULL; j < n_db; ++j) {
            if ((int64_t)j != skip_self_idx) {
                int32_t sc = biobit_score_4x2_split_inline(q0, q1, q2, q3, tl, tm, n_words);
                if (db_bias) sc -= db_bias[j];
                HeapItem cand;
                cand.idx = j;
                cand.score = sc;
                cand.pad_ = 0;
                if (h_size < topk) {
                    heap_row[h_size] = cand;
                    heap_sift_up(heap_row, h_size);
                    ++h_size;
                } else if (heap_worse(heap_row[0], cand)) {
                    heap_row[0] = cand;
                    heap_sift_down(heap_row, topk, 0);
                }
            }
            tl += step;
            tm += step;
        }
        heap_sort_desc(heap_row, h_size);
        if (out_survivors) *out_survivors = n_db;
        return h_size;
    }

    /* Stage 1a: Stream ONLY db_msb (1x1 XOR + popcnt) + 513-bin histogram */
    for (int b = 0; b <= dim; ++b) hist[b] = 0ULL;
    const uint64_t *tm = db_msb;

    if (hd_buf != NULL) {
        for (uint64_t j = 0ULL; j < n_db; ++j) {
            int32_t hd = 0;
            for (int w = 0; w < n_words; ++w) {
                hd += __builtin_popcountll(q3[w] ^ tm[w]);
            }
            hd_buf[j] = (uint16_t)hd;
            if ((int64_t)j != skip_self_idx) {
                hist[hd]++;
            }
            tm += step;
        }
    } else {
        /* --low-mem mode: zero hd_buf allocation */
        for (uint64_t j = 0ULL; j < n_db; ++j) {
            int32_t hd = 0;
            for (int w = 0; w < n_words; ++w) {
                hd += __builtin_popcountll(q3[w] ^ tm[w]);
            }
            if ((int64_t)j != skip_self_idx) {
                hist[hd]++;
            }
            tm += step;
        }
    }

    /* Find exact Hamming distance cutoff tau covering at least cascade_C items */
    uint64_t accum = 0ULL;
    uint16_t tau = (uint16_t)dim;
    for (int b = 0; b <= dim; ++b) {
        accum += hist[b];
        if (accum >= cascade_C) {
            tau = (uint16_t)b;
            break;
        }
    }

    /* Stage 1b: Exact 4x2 bit-serial re-ranking ONLY on survivors (hd <= tau) */
    const uint64_t *tl = db_lsb;
    tm = db_msb;
    uint64_t survivors = 0ULL;

    if (hd_buf != NULL) {
        for (uint64_t j = 0ULL; j < n_db; ++j) {
            uint16_t hd = hd_buf[j];
            if ((int64_t)j != skip_self_idx && hd <= tau) {
                int32_t sc = biobit_score_4x2_split_inline(q0, q1, q2, q3, tl, tm, n_words);
                if (db_bias) sc -= db_bias[j];
                HeapItem cand;
                cand.idx = j;
                cand.score = sc;
                cand.pad_ = 0;
                if (h_size < topk) {
                    heap_row[h_size] = cand;
                    heap_sift_up(heap_row, h_size);
                    ++h_size;
                } else if (heap_worse(heap_row[0], cand)) {
                    heap_row[0] = cand;
                    heap_sift_down(heap_row, topk, 0);
                }
                ++survivors;
                if (survivors >= cascade_C && hd == tau) {
                    if (tau > 0U) tau = (uint16_t)(tau - 1U);
                }
            }
            tl += step;
            tm += step;
        }
    } else {
        /* --low-mem 2-pass: recompute 1x1 hd on db_msb; touch db_lsb/db_bias only on survivors */
        for (uint64_t j = 0ULL; j < n_db; ++j) {
            int32_t hd32 = 0;
            for (int w = 0; w < n_words; ++w) {
                hd32 += __builtin_popcountll(q3[w] ^ tm[w]);
            }
            uint16_t hd = (uint16_t)hd32;
            if ((int64_t)j != skip_self_idx && hd <= tau) {
                int32_t sc = biobit_score_4x2_split_inline(q0, q1, q2, q3, tl, tm, n_words);
                if (db_bias) sc -= db_bias[j];
                HeapItem cand;
                cand.idx = j;
                cand.score = sc;
                cand.pad_ = 0;
                if (h_size < topk) {
                    heap_row[h_size] = cand;
                    heap_sift_up(heap_row, h_size);
                    ++h_size;
                } else if (heap_worse(heap_row[0], cand)) {
                    heap_row[0] = cand;
                    heap_sift_down(heap_row, topk, 0);
                }
                ++survivors;
                if (survivors >= cascade_C && hd == tau) {
                    if (tau > 0U) tau = (uint16_t)(tau - 1U);
                }
            }
            tl += step;
            tm += step;
        }
    }

    heap_sort_desc(heap_row, h_size);
    if (out_survivors) *out_survivors = survivors;
    return h_size;
}

typedef struct {
    int fd;
    uint8_t *map_base;
    size_t map_len;
    BfCbinHeader hdr;
    const char *ids;
    const int32_t *bias;
    const uint64_t *planes[4];
} CbinFile;

typedef struct {
    int fd;
    uint8_t *map_base;
    size_t map_len;
    BfIdmapHeader hdr;
    const uint8_t *offsets_base;
    const char *strings_base;
} IdmapFile;

static void die(const char *msg) {
    fprintf(stderr, "ERROR: %s\n", msg);
    exit(1);
}

static CbinFile load_cbin_mmap(const char *path, int advise_msb_seq) {
    CbinFile c;
    memset(&c, 0, sizeof(c));
    c.fd = open(path, O_RDONLY);
    if (c.fd < 0) {
        fprintf(stderr, "ERROR: cannot open .cbin '%s': %s\n", path, strerror(errno));
        exit(1);
    }
    struct stat st;
    if (fstat(c.fd, &st) != 0 || st.st_size <= 0) {
        fprintf(stderr, "ERROR: cannot stat .cbin '%s'\n", path);
        exit(1);
    }
    uint64_t fsz = (uint64_t)st.st_size;
    if (fsz > (uint64_t)SIZE_MAX) die(".cbin file exceeds addressable SIZE_MAX");

    void *m = mmap(NULL, (size_t)fsz, PROT_READ, MAP_SHARED, c.fd, 0);
    if (m == MAP_FAILED) {
        fprintf(stderr, "ERROR: mmap('%s', %llu) failed: %s\n",
                path, (unsigned long long)fsz, strerror(errno));
        exit(1);
    }
    c.map_base = (uint8_t *)m;
    c.map_len = (size_t)fsz;

    char err[256];
    if (!bf_parse_cbin_header(c.map_base, fsz, &c.hdr, err, sizeof(err))) {
        fprintf(stderr, "ERROR: %s: %s\n", path, err);
        munmap(c.map_base, c.map_len);
        close(c.fd);
        exit(1);
    }

    c.ids  = (const char *)(c.map_base + (size_t)c.hdr.ids_offset);
    c.bias = c.hdr.has_bias ? (const int32_t *)(const void *)(c.map_base + (size_t)c.hdr.bias_offset) : NULL;
    for (uint32_t p = 0U; p < c.hdr.n_bits; ++p) {
        uint64_t poff = c.hdr.planes_offset + (uint64_t)p * c.hdr.plane_stride_bytes;
        c.planes[p] = (const uint64_t *)(const void *)(c.map_base + (size_t)poff);
    }

    if (advise_msb_seq && c.hdr.n_bits == 2U) {
        uint64_t msb_off = c.hdr.planes_offset + c.hdr.plane_stride_bytes;
        long pgsz = sysconf(_SC_PAGESIZE);
        if (pgsz > 0) {
            uint64_t page_mask = (uint64_t)pgsz - 1ULL;
            uint64_t aligned_off = msb_off & ~page_mask;
            size_t len = (size_t)((msb_off - aligned_off) + c.hdr.plane_stride_bytes);
            if (aligned_off + (uint64_t)len <= fsz) {
                (void)madvise(c.map_base + (size_t)aligned_off, len, MADV_SEQUENTIAL);
            }
        }
    }
    return c;
}

static void free_cbin(CbinFile *c) {
    if (c->map_base && c->map_base != MAP_FAILED) munmap(c->map_base, c->map_len);
    if (c->fd >= 0) close(c->fd);
    memset(c, 0, sizeof(*c));
    c->fd = -1;
}

static IdmapFile load_idmap_mmap(const char *path) {
    IdmapFile m;
    memset(&m, 0, sizeof(m));
    m.fd = open(path, O_RDONLY);
    if (m.fd < 0) {
        fprintf(stderr, "ERROR: cannot open .idmap '%s': %s\n", path, strerror(errno));
        exit(1);
    }
    struct stat st;
    if (fstat(m.fd, &st) != 0 || st.st_size <= 0) die("cannot stat .idmap");
    uint64_t fsz = (uint64_t)st.st_size;
    void *p = mmap(NULL, (size_t)fsz, PROT_READ, MAP_SHARED, m.fd, 0);
    if (p == MAP_FAILED) die("mmap .idmap failed");
    m.map_base = (uint8_t *)p;
    m.map_len = (size_t)fsz;

    char err[256];
    if (!bf_parse_idmap_header(m.map_base, fsz, &m.hdr, err, sizeof(err))) {
        fprintf(stderr, "ERROR: %s: %s\n", path, err);
        exit(1);
    }
    m.offsets_base = m.map_base + (size_t)m.hdr.offsets_offset;
    m.strings_base = (const char *)(m.map_base + (size_t)m.hdr.strings_offset);
    return m;
}

static void free_idmap(IdmapFile *m) {
    if (m->map_base && m->map_base != MAP_FAILED) munmap(m->map_base, m->map_len);
    if (m->fd >= 0) close(m->fd);
    memset(m, 0, sizeof(*m));
    m->fd = -1;
}

static inline const char *idmap_get(const IdmapFile *m, uint64_t idx) {
    uint64_t off = bf_get_u64_le(m->offsets_base + (size_t)(idx * 8ULL));
    return m->strings_base + (size_t)off;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s <query.cbin> <db.cbin> <out.tsv> [topk=500] [cascade_C=0] "
            "[--skip-self] [--disable-csls] [-t threads=1] [--low-mem] [--idmap db.idmap] [--latency-log lat.tsv]\n",
            prog);
}

int main(int argc, char **argv) {
    const char *pos[6];
    int n_pos = 0;
    int skip_self = 0;
    int disable_csls = 0;
    int n_threads = 1;
    int low_mem = 0;
    const char *idmap_path = NULL;
    const char *latency_log_path = NULL;
    const char *survivor_log_path = NULL;

    for (int a = 1; a < argc; ++a) {
        if (strcmp(argv[a], "--skip-self") == 0) {
            skip_self = 1;
        } else if (strcmp(argv[a], "--disable-csls") == 0) {
            disable_csls = 1;
        } else if (strcmp(argv[a], "--low-mem") == 0) {
            low_mem = 1;
        } else if (strcmp(argv[a], "-t") == 0 || strcmp(argv[a], "--threads") == 0) {
            if (a + 1 >= argc) die("-t/--threads requires an integer argument");
            n_threads = atoi(argv[++a]);
            if (n_threads < 1) die("threads must be >= 1");
        } else if (strcmp(argv[a], "--idmap") == 0) {
            if (a + 1 >= argc) die("--idmap requires a file path");
            idmap_path = argv[++a];
        } else if (strcmp(argv[a], "--latency-log") == 0) {
            if (a + 1 >= argc) die("--latency-log requires a file path");
            latency_log_path = argv[++a];
        } else if (strcmp(argv[a], "--survivor-log") == 0) {
            if (a + 1 >= argc) die("--survivor-log requires a file path");
            survivor_log_path = argv[++a];
        } else if (strcmp(argv[a], "-h") == 0 || strcmp(argv[a], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            if (n_pos >= 6) die("too many positional arguments");
            pos[n_pos++] = argv[a];
        }
    }

    if (n_pos < 3) {
        print_usage(argv[0]);
        return 2;
    }

    const char *q_path   = pos[0];
    const char *db_path  = pos[1];
    const char *out_path = pos[2];
    int topk = (n_pos >= 4) ? atoi(pos[3]) : 500;
    uint64_t cascade_C = (n_pos >= 5) ? (uint64_t)strtoull(pos[4], NULL, 10) : 0ULL;
    if (topk <= 0) die("topk must be > 0");

#ifndef _OPENMP
    if (n_threads > 1) {
        fprintf(stderr, "[bytefold_cascade_search] WARN: built with OPENMP=0; running with 1 thread\n");
        n_threads = 1;
    }
#endif

    CbinFile qf = load_cbin_mmap(q_path, 0);
    CbinFile df = load_cbin_mmap(db_path, 1);
    if (disable_csls) {
        df.bias = NULL;
    }
    if (qf.hdr.dim != df.hdr.dim || qf.hdr.n_bits != 4U || df.hdr.n_bits != 2U) {
        die("require matching dim, q_bits=4, db_bits=2");
    }

    IdmapFile db_idmap;
    memset(&db_idmap, 0, sizeof(db_idmap));
    db_idmap.fd = -1;
    if (idmap_path) {
        db_idmap = load_idmap_mmap(idmap_path);
        if (db_idmap.hdr.n_records != df.hdr.n_items) {
            fprintf(stderr, "ERROR: --idmap record count (%llu) != db.cbin n_items (%llu)\n",
                    (unsigned long long)db_idmap.hdr.n_records,
                    (unsigned long long)df.hdr.n_items);
            exit(1);
        }
    }

    int dim = (int)qf.hdr.dim;
    int n_words = dim >> 6;
    if ((uint64_t)topk > df.hdr.n_items) topk = (int)df.hdr.n_items;

    /* Auto-enable --low-mem if per-thread hd_buf total would exceed 32 GB */
    uint64_t hd_bytes_per_thread = 0ULL, hd_total_bytes = 0ULL;
    int use_hd_buf = (!low_mem && cascade_C > 0ULL && cascade_C < df.hdr.n_items);
    if (use_hd_buf) {
        if (!bf_mul_u64(df.hdr.n_items, sizeof(uint16_t), &hd_bytes_per_thread) ||
            !bf_mul_u64(hd_bytes_per_thread, (uint64_t)n_threads, &hd_total_bytes) ||
            hd_total_bytes > (32ULL << 30)) {
            fprintf(stderr,
                    "[bytefold_cascade_search] Auto-enabling --low-mem (2-pass zero-scratch MSB) "
                    "to keep scratch RAM bounded across %d threads on %llu DB records\n",
                    n_threads, (unsigned long long)df.hdr.n_items);
            use_hd_buf = 0;
        }
    }

    /* Per-thread scratch arenas (allocated ONCE upfront) */
    uint16_t **thr_hd = (uint16_t **)calloc((size_t)n_threads, sizeof(uint16_t *));
    uint64_t **thr_hist = (uint64_t **)calloc((size_t)n_threads, sizeof(uint64_t *));
    if (!thr_hd || !thr_hist) die("OOM allocating thread scratch tables");
    for (int t = 0; t < n_threads; ++t) {
        thr_hist[t] = (uint64_t *)malloc((size_t)(dim + 1) * sizeof(uint64_t));
        if (!thr_hist[t]) die("OOM allocating thread hist");
        if (use_hd_buf) {
            thr_hd[t] = (uint16_t *)malloc((size_t)hd_bytes_per_thread);
            if (!thr_hd[t]) die("OOM allocating thread hd_buf (try --low-mem)");
        }
    }

    FILE *fout = fopen(out_path, "w");
    if (!fout) die("cannot open out.tsv");
    char *io_buf = (char *)malloc(262144U);
    if (io_buf) setvbuf(fout, io_buf, _IOFBF, 262144U);

    FILE *flat = NULL;
    if (latency_log_path) {
        flat = fopen(latency_log_path, "w");
        if (!flat) die("cannot open --latency-log file");
    }

    FILE *fsurv = NULL;
    if (survivor_log_path) {
        fsurv = fopen(survivor_log_path, "w");
        if (!fsurv) die("cannot open --survivor-log file");
    }

    /* Chunked query-parallel execution with strictly deterministic query-order output */
    uint64_t q_chunk = (qf.hdr.n_items < 256ULL) ? qf.hdr.n_items : 256ULL;
    HeapItem *chunk_rows = (HeapItem *)malloc((size_t)q_chunk * (size_t)topk * sizeof(HeapItem));
    int *chunk_hsizes = (int *)malloc((size_t)q_chunk * sizeof(int));
    double *chunk_lat_ms = flat ? (double *)malloc((size_t)q_chunk * sizeof(double)) : NULL;
    uint64_t *chunk_surv = fsurv ? (uint64_t *)malloc((size_t)q_chunk * sizeof(uint64_t)) : NULL;
    if (!chunk_rows || !chunk_hsizes || (flat && !chunk_lat_ms) || (fsurv && !chunk_surv)) {
        die("OOM allocating query chunk result buffer");
    }

    for (uint64_t q_base = 0ULL; q_base < qf.hdr.n_items; q_base += q_chunk) {
        uint64_t cur_n = qf.hdr.n_items - q_base;
        if (cur_n > q_chunk) cur_n = q_chunk;

        #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
        for (uint64_t li = 0ULL; li < cur_n; ++li) {
            int tid = omp_get_thread_num();
            uint64_t qi = q_base + li;
            size_t q_off = (size_t)(qi * (uint64_t)n_words);
            int64_t skip_idx = skip_self ? (int64_t)qi : (int64_t)-1;
            double t0 = chunk_lat_ms ? monotonic_ms() : 0.0;
            uint64_t surv_cnt = 0ULL;
            chunk_hsizes[li] = biobit_cascade_search_one_query(
                qf.planes[0] + q_off,
                qf.planes[1] + q_off,
                qf.planes[2] + q_off,
                qf.planes[3] + q_off,
                df.planes[0],
                df.planes[1],
                df.bias,
                skip_idx,
                df.hdr.n_items,
                n_words,
                cascade_C,
                topk,
                thr_hd[tid],
                thr_hist[tid],
                chunk_rows + (size_t)li * (size_t)topk,
                chunk_surv ? &surv_cnt : NULL);
            if (chunk_surv) chunk_surv[li] = surv_cnt;
            if (chunk_lat_ms) {
                double dt = monotonic_ms() - t0;
                chunk_lat_ms[li] = (dt > 0.0) ? dt : 1e-6;
            }
        }

        for (uint64_t li = 0ULL; li < cur_n; ++li) {
            uint64_t qi = q_base + li;
            const char *qid = qf.ids + (size_t)(qi * (uint64_t)BF_CBIN_ID_LEN);
            if (flat) {
                fprintf(flat, "%llu\t%s\t%.6f\n", (unsigned long long)qi, qid, chunk_lat_ms[li]);
            }
            if (fsurv) {
                fprintf(fsurv, "%llu\t%s\t%llu\n", (unsigned long long)qi, qid,
                        (unsigned long long)chunk_surv[li]);
            }
            const HeapItem *row = chunk_rows + (size_t)li * (size_t)topk;
            int h_size = chunk_hsizes[li];
            for (int k = 0; k < h_size; ++k) {
                const char *tid_str = idmap_path
                    ? idmap_get(&db_idmap, row[k].idx)
                    : (df.ids + (size_t)(row[k].idx * (uint64_t)BF_CBIN_ID_LEN));
                fprintf(fout, "%s\t%s\t%d\n", qid, tid_str, row[k].score);
            }
        }
    }

    if (flat) fclose(flat);
    if (fsurv) fclose(fsurv);
    free(chunk_lat_ms);
    free(chunk_surv);
    fclose(fout);
    free(io_buf);
    free(chunk_hsizes);
    free(chunk_rows);
    for (int t = 0; t < n_threads; ++t) {
        free(thr_hd[t]);
        free(thr_hist[t]);
    }
    free(thr_hist);
    free(thr_hd);
    if (idmap_path) free_idmap(&db_idmap);
    free_cbin(&df);
    free_cbin(&qf);
    return 0;
}
