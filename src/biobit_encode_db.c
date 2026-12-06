#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE

/*
 * biobit_encode_db.c — Bounded-RSS Multi-Core Streaming C99 Encoder for 214M+ AFDB.
 *
 * Supports two input modes (producing bit-identical .cbin v2 indexes on clean paired sets):
 *   1. Legacy FASTA mode:
 *        bytefold_encode_db <model.benc> <aa.fa> <3di.fa> <out.cbin> <n_bits=2|4>
 *                           [anchors_4b.cbin] [-t N] [--idmap out.idmap] [--batch B]
 *   2. Direct Foldseek Binary DB mode (zero intermediate FASTA/TSV):
 *        bytefold_encode_db <model.benc> --foldseek-db <prefix> <out.cbin> <n_bits=2|4>
 *                           [anchors_4b.cbin] [-t N] [--idmap out.idmap] [--batch B]
 *
 * Key 214M-scale invariants:
 *   - 64-bit offsets/counts throughout (-D_FILE_OFFSET_BITS=64, uint64_t/size_t/off_t)
 *   - Bounded RSS (< 1 GB even at 214M): encodes in batches of 65,536 and pwrite()s
 *     directly into precomputed 64-bit plane offsets in <out.cbin> (zero temp files)
 *   - Decoupled n_items vs plane_stride_bytes in .cbin v2 header (safe when skipping bad rows)
 *   - Strictly deterministic output: -t 1 and -t N produce bit-for-bit identical files
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#else
static inline int omp_get_max_threads(void) { return 1; }
static inline int omp_get_thread_num(void) { return 0; }
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "biobit_core.h"
#include "bytefold_format.h"
#include "foldseek_db.h"

#define FASTA_IOBUF_SZ (1024U * 1024U)
#define MAX_SEQ_LEN    65535U

static int8_t AA_LUT[256];

static void init_aa_lut(void) {
    const char *alph = "ACDEFGHIKLMNPQRSTVWY";
    for (int i = 0; i < 256; ++i) AA_LUT[i] = -1;
    for (int i = 0; i < 20; ++i) {
        AA_LUT[(unsigned char)alph[i]] = (int8_t)i;
        AA_LUT[(unsigned char)(alph[i] + 32)] = (int8_t)i;
    }
}

static void die(const char *msg) {
    fprintf(stderr, "ERROR: %s\n", msg);
    exit(1);
}

static double monotonic_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline void add_tok(uint32_t *counts, uint32_t *touched, int *n_touched, int idx) {
    if (counts[idx] == 0U) touched[(*n_touched)++] = (uint32_t)idx;
    counts[idx]++;
}

static void accum_sparse_view(
    uint32_t *counts, uint32_t *touched, int n_touched,
    const float *idf, const float *W_view, float view_w, int dim, float *z) {
    float norm2 = 0.0f;
    for (int t = 0; t < n_touched; ++t) {
        uint32_t idx = touched[t];
        float v = (1.0f + logf((float)counts[idx])) * idf[idx];
        norm2 += v * v;
    }
    if (norm2 < 1e-12f) {
        for (int t = 0; t < n_touched; ++t) counts[touched[t]] = 0U;
        return;
    }
    float scale = view_w / sqrtf(norm2);
    for (int t = 0; t < n_touched; ++t) {
        uint32_t idx = touched[t];
        float v = (1.0f + logf((float)counts[idx])) * idf[idx] * scale;
        counts[idx] = 0U;
        const float *wrow = W_view + (size_t)idx * (size_t)dim;
        for (int d = 0; d < dim; ++d) z[d] += v * wrow[d];
    }
}

static void norm_psd_block(float *blk, int len, float wt) {
    float n2 = 0.0f;
    for (int i = 0; i < len; ++i) {
        float x = blk[i];
        float s = (x >= 0.0f) ? sqrtf(x + 1e-12f) : -sqrtf(-x + 1e-12f);
        blk[i] = s;
        n2 += s * s;
    }
    float inv = (n2 > 1e-12f) ? (wt / sqrtf(n2)) : 0.0f;
    for (int i = 0; i < len; ++i) blk[i] *= inv;
}

static inline int32_t score_4x2_split(
    const uint64_t *q0, const uint64_t *q1, const uint64_t *q2, const uint64_t *q3,
    const uint64_t *tl, const uint64_t *tm, int n_words) {
    int32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0, h4 = 0;
    for (int w = 0; w < n_words; ++w) {
        uint64_t ta = tl[w], tb = tm[w];
        uint64_t a0 = q0[w], a1 = q1[w], a2 = q2[w], a3 = q3[w];
        h0 += __builtin_popcountll(a0 ^ ta);
        h1 += __builtin_popcountll(a0 ^ tb) + __builtin_popcountll(a1 ^ ta);
        h2 += __builtin_popcountll(a1 ^ tb) + __builtin_popcountll(a2 ^ ta);
        h3 += __builtin_popcountll(a2 ^ tb) + __builtin_popcountll(a3 ^ ta);
        h4 += __builtin_popcountll(a3 ^ tb);
    }
    int32_t dim = n_words << 6;
    int32_t c_dim = (dim << 5) + (dim << 3) + (dim << 2) + dim;
    int32_t whd = h0 + (h1 << 1) + (h2 << 2) + (h3 << 3) + (h4 << 4);
    return c_dim - (whd << 1);
}

/* Re-entrant streaming FASTA reader (no static buffers, dynamic line length) */
typedef struct {
    FILE *fp;
    char *io_buf;
    char *line;
    size_t line_cap;
    char *peek;
    size_t peek_cap;
    int has_peek;
} FastaStream;

static int fasta_open(FastaStream *fs, const char *path) {
    memset(fs, 0, sizeof(*fs));
    fs->fp = fopen(path, "rb");
    if (!fs->fp) return 0;
    fs->io_buf = (char *)malloc(FASTA_IOBUF_SZ);
    if (fs->io_buf) setvbuf(fs->fp, fs->io_buf, _IOFBF, FASTA_IOBUF_SZ);
    fs->line_cap = 65536U;
    fs->line = (char *)malloc(fs->line_cap);
    fs->peek_cap = 4096U;
    fs->peek = (char *)malloc(fs->peek_cap);
    if (!fs->line || !fs->peek) return 0;
    return 1;
}

static void fasta_close(FastaStream *fs) {
    if (fs->fp) fclose(fs->fp);
    free(fs->io_buf);
    free(fs->line);
    free(fs->peek);
    memset(fs, 0, sizeof(*fs));
}

static int fasta_getline(FastaStream *fs, size_t *out_len) {
    size_t len = 0U;
    for (;;) {
        if (!fgets(fs->line + len, (int)(fs->line_cap - len), fs->fp)) {
            if (len == 0U) return 0;
            break;
        }
        size_t chunk = strlen(fs->line + len);
        len += chunk;
        if (len > 0U && fs->line[len - 1U] == '\n') break;
        if (len + 1U >= fs->line_cap) {
            size_t ncap = fs->line_cap * 2U;
            char *nb = (char *)realloc(fs->line, ncap);
            if (!nb) die("OOM growing FASTA line buffer");
            fs->line = nb;
            fs->line_cap = ncap;
        }
    }
    while (len > 0U && (fs->line[len - 1U] == '\n' || fs->line[len - 1U] == '\r')) {
        fs->line[--len] = '\0';
    }
    *out_len = len;
    return 1;
}

static void fasta_store_peek(FastaStream *fs, const char *src, size_t len) {
    if (len + 1U > fs->peek_cap) {
        size_t ncap = len + 1U;
        char *nb = (char *)realloc(fs->peek, ncap);
        if (!nb) die("OOM growing FASTA peek buffer");
        fs->peek = nb;
        fs->peek_cap = ncap;
    }
    memcpy(fs->peek, src, len + 1U);
    fs->has_peek = 1;
}

static int fasta_next_record(
    FastaStream *fs,
    char id32_out[BF_CBIN_ID_LEN],
    char **acc_out,
    size_t *acc_len_out,
    char **seq_out,
    size_t *seq_len_out) {
    size_t llen = 0U;
    if (!fs->has_peek) {
        while (fasta_getline(fs, &llen)) {
            if (llen > 0U && fs->line[0] == '>') {
                fasta_store_peek(fs, fs->line, llen);
                break;
            }
        }
        if (!fs->has_peek) return 0;
    }

    const char *hdr = fs->peek + 1;
    while (*hdr == ' ' || *hdr == '\t') ++hdr;
    const char *end = hdr;
    while (*end != '\0' && *end != ' ' && *end != '\t' && *end != '\r' && *end != '\n') ++end;
    size_t tok_len = (size_t)(end - hdr);

    memset(id32_out, 0, BF_CBIN_ID_LEN);
    size_t copy32 = (tok_len < BF_CBIN_ID_LEN - 1U) ? tok_len : (BF_CBIN_ID_LEN - 1U);
    if (copy32 > 0U) memcpy(id32_out, hdr, copy32);
    id32_out[copy32] = '\0';

    if (acc_out) {
        char *acc = (char *)malloc(tok_len + 1U);
        if (!acc) die("OOM allocating FASTA accession");
        if (tok_len > 0U) memcpy(acc, hdr, tok_len);
        acc[tok_len] = '\0';
        *acc_out = acc;
        if (acc_len_out) *acc_len_out = tok_len;
    }
    fs->has_peek = 0;

    size_t cap = 1024U, len = 0U;
    char *buf = (char *)malloc(cap);
    if (!buf) die("OOM allocating FASTA sequence buffer");
    while (fasta_getline(fs, &llen)) {
        if (llen > 0U && fs->line[0] == '>') {
            fasta_store_peek(fs, fs->line, llen);
            break;
        }
        if (llen == 0U) continue;
        if (len + llen + 1U > cap) {
            while (len + llen + 1U > cap) cap *= 2U;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) die("OOM growing FASTA sequence buffer");
            buf = nb;
        }
        memcpy(buf + len, fs->line, llen);
        len += llen;
    }
    buf[len] = '\0';
    *seq_out = buf;
    *seq_len_out = len;
    return 1;
}

static uint64_t count_fasta_records(const char *path) {
    FastaStream fs;
    if (!fasta_open(&fs, path)) die("cannot open aa.fa for counting");
    uint64_t n = 0ULL;
    size_t llen = 0U;
    while (fasta_getline(&fs, &llen)) {
        if (llen > 0U && fs.line[0] == '>') n++;
    }
    fasta_close(&fs);
    return n;
}

typedef struct {
    char id32[BF_CBIN_ID_LEN];
    char *acc;
    size_t acc_len;
    char *aa;
    char *di;
    size_t la;
    size_t ld;
} SeqRec;

typedef struct {
    uint32_t *counts;
    uint32_t *touched;
    float *z;
    float *z_rot;
    float *dn;
    int8_t *sa;
    int8_t *sd;
} ThreadScratch;

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage:\n"
            "  FASTA mode:\n"
            "    %s <model.benc> <aa.fa> <3di.fa> <out.cbin> <n_bits=2|4> [anchors_4b.cbin] [-t threads] [--idmap out.idmap] [--batch B]\n"
            "  Foldseek binary DB direct mode:\n"
            "    %s <model.benc> --foldseek-db <prefix> <out.cbin> <n_bits=2|4> [anchors_4b.cbin] [-t threads] [--idmap out.idmap] [--batch B]\n",
            prog, prog);
}

int main(int argc, char **argv) {
    const char *foldseek_prefix = NULL;
    const char *idmap_path = NULL;
    const char *dump_fp32_path = NULL;
    int n_threads = omp_get_max_threads();
    size_t batch_cap = 65536U;

    const char *pos[8];
    int n_pos = 0;

    for (int a = 1; a < argc; ++a) {
        if (strcmp(argv[a], "--foldseek-db") == 0) {
            if (a + 1 >= argc) die("--foldseek-db requires a prefix argument");
            foldseek_prefix = argv[++a];
        } else if (strcmp(argv[a], "-t") == 0 || strcmp(argv[a], "--threads") == 0) {
            if (a + 1 >= argc) die("-t/--threads requires an integer argument");
            n_threads = atoi(argv[++a]);
            if (n_threads < 1) die("threads must be >= 1");
        } else if (strcmp(argv[a], "--idmap") == 0) {
            if (a + 1 >= argc) die("--idmap requires a file path");
            idmap_path = argv[++a];
        } else if (strcmp(argv[a], "--dump-fp32") == 0) {
            if (a + 1 >= argc) die("--dump-fp32 requires a file path");
            dump_fp32_path = argv[++a];
        } else if (strcmp(argv[a], "--batch") == 0) {
            if (a + 1 >= argc) die("--batch requires a positive integer");
            long b = atol(argv[++a]);
            if (b < 1) die("--batch must be >= 1");
            batch_cap = (size_t)b;
        } else if (strcmp(argv[a], "-h") == 0 || strcmp(argv[a], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            if (n_pos >= 8) die("too many positional arguments");
            pos[n_pos++] = argv[a];
        }
    }

    const char *benc_path = NULL;
    const char *aa_path = NULL;
    const char *di_path = NULL;
    const char *out_path = NULL;
    int n_bits = 0;
    const char *anc_path = NULL;

    if (foldseek_prefix) {
        if (n_pos < 3 || n_pos > 4) {
            print_usage(argv[0]);
            return 2;
        }
        benc_path = pos[0];
        out_path  = pos[1];
        n_bits    = atoi(pos[2]);
        if (n_pos >= 4 && strlen(pos[3]) > 0U) anc_path = pos[3];
    } else {
        if (n_pos < 5 || n_pos > 6) {
            print_usage(argv[0]);
            return 2;
        }
        benc_path = pos[0];
        aa_path   = pos[1];
        di_path   = pos[2];
        out_path  = pos[3];
        n_bits    = atoi(pos[4]);
        if (n_pos >= 6 && strlen(pos[5]) > 0U) anc_path = pos[5];
    }

    if (n_bits != 2 && n_bits != 4) die("n_bits must be 2 or 4");
#ifndef _OPENMP
    if (n_threads > 1) {
        fprintf(stderr, "[bytefold_encode_db] WARN: built with OPENMP=0; running with 1 thread\n");
        n_threads = 1;
    }
#endif

    init_aa_lut();

    /* Load frozen .benc model with 64-bit size checks */
    FILE *fm = fopen(benc_path, "rb");
    if (!fm) die("cannot open .benc model");
    uint32_t hdr[6];
    if (fread(hdr, sizeof(uint32_t), 6U, fm) != 6U) die("failed reading .benc header");
    if (hdr[0] != BF_BENC_MAGIC) die("invalid .benc magic");
    int n_sp = (int)hdr[1], n_dn = (int)hdr[2], dim = (int)hdr[3], r_aa = (int)hdr[4], r_di = (int)hdr[5];
    if (n_sp <= 0 || n_dn <= 0 || dim <= 0 || (dim & 63) != 0 || r_aa <= 0 || r_di <= 0) {
        die("invalid .benc dimensions");
    }
    int n_words = dim >> 6;

    size_t sz_sp  = (size_t)n_sp * (size_t)dim;
    size_t sz_dn  = (size_t)n_dn * (size_t)dim;
    size_t sz_rot = (size_t)dim * (size_t)dim;
    size_t sz_eaa = 20U * (size_t)r_aa;
    size_t sz_edi = 20U * (size_t)r_di;

    float *idf    = (float *)malloc((size_t)n_sp * sizeof(float));
    float *e_aa_w = (float *)malloc(sz_eaa * sizeof(float));
    float *e_di_w = (float *)malloc(sz_edi * sizeof(float));
    float *W_sp   = (float *)malloc(sz_sp * sizeof(float));
    float *W_dn   = (float *)malloc(sz_dn * sizeof(float));
    float *mu     = (float *)malloc((size_t)dim * sizeof(float));
    float *Q_rot  = (float *)malloc(sz_rot * sizeof(float));
    if (!idf || !e_aa_w || !e_di_w || !W_sp || !W_dn || !mu || !Q_rot) die("OOM allocating .benc model");

    if (fread(idf,    sizeof(float), (size_t)n_sp, fm) != (size_t)n_sp) die("read idf");
    if (fread(e_aa_w, sizeof(float), sz_eaa,       fm) != sz_eaa)       die("read e_aa");
    if (fread(e_di_w, sizeof(float), sz_edi,       fm) != sz_edi)       die("read e_di");
    if (fread(W_sp,   sizeof(float), sz_sp,        fm) != sz_sp)        die("read W_sp");
    if (fread(W_dn,   sizeof(float), sz_dn,        fm) != sz_dn)        die("read W_dn");
    if (fread(mu,     sizeof(float), (size_t)dim,  fm) != (size_t)dim)  die("read mu");
    if (fread(Q_rot,  sizeof(float), sz_rot,       fm) != sz_rot)       die("read Q_rot");
    fclose(fm);

    /* Optional 4-bit anchors (.cbin v1 or v2) via 64-bit pread */
    uint64_t n_anc = 0ULL;
    uint64_t *anc_p[4] = {NULL, NULL, NULL, NULL};
    if (anc_path) {
        int afd = open(anc_path, O_RDONLY);
        if (afd < 0) die("cannot open anchors .cbin");
        struct stat ast;
        if (fstat(afd, &ast) != 0 || ast.st_size < (off_t)BF_CBIN_V1_HDR_SZ) die("cannot stat anchors .cbin");
        uint64_t afsz = (uint64_t)ast.st_size;
        uint8_t ahbuf[BF_CBIN_V2_HDR_SZ];
        size_t hread = (afsz < (uint64_t)BF_CBIN_V2_HDR_SZ) ? (size_t)afsz : (size_t)BF_CBIN_V2_HDR_SZ;
        if (!bf_pread_all(afd, ahbuf, hread, 0ULL)) die("failed reading anchors header");
        BfCbinHeader ah;
        char err[256];
        if (!bf_parse_cbin_header(ahbuf, afsz, &ah, err, sizeof(err))) {
            fprintf(stderr, "ERROR: anchors .cbin: %s\n", err);
            exit(1);
        }
        if (ah.n_bits != 4U || (int)ah.dim != dim) die("anchors .cbin must have n_bits=4 and matching dim");
        n_anc = ah.n_items;
        uint64_t aw_words = 0ULL, aw_bytes = 0ULL;
        if (!bf_mul_u64(n_anc, (uint64_t)n_words, &aw_words) ||
            !bf_mul_u64(aw_words, sizeof(uint64_t), &aw_bytes)) {
            die("anchors size overflow");
        }
        for (int p = 0; p < 4; ++p) {
            anc_p[p] = (uint64_t *)malloc((size_t)aw_bytes);
            if (!anc_p[p]) die("OOM allocating anchor plane");
            uint64_t poff = ah.planes_offset + (uint64_t)p * ah.plane_stride_bytes;
            if (!bf_pread_all(afd, anc_p[p], (size_t)aw_bytes, poff)) die("failed reading anchor plane");
        }
        close(afd);
    }

    /* Pass 1: Determine exact upper-bound record count N_max */
    uint64_t n_max = 0ULL;
    uint64_t n_missing_p1 = 0ULL;
    FsDbReader fsdb;
    FastaStream faa, fdi;
    memset(&fsdb, 0, sizeof(fsdb));
    memset(&faa, 0, sizeof(faa));
    memset(&fdi, 0, sizeof(fdi));

    if (foldseek_prefix) {
        if (!fsdb_open(&fsdb, foldseek_prefix)) exit(1);
        if (!fsdb_count_aligned(&fsdb, &n_max, &n_missing_p1)) {
            fsdb_close(&fsdb);
            exit(1);
        }
        fprintf(stderr,
                "[bytefold_encode_db] Foldseek DB '%s': aligned_upper_bound=%llu (index_unmatched=%llu), "
                "shards(AA=%zu, 3Di=%zu, H=%zu), bits=%d, anchors=%llu, threads=%d, batch=%zu\n",
                foldseek_prefix,
                (unsigned long long)n_max,
                (unsigned long long)n_missing_p1,
                fsdb.aa_data.n_shards, fsdb.ss_data.n_shards, fsdb.h_data.n_shards,
                n_bits, (unsigned long long)n_anc, n_threads, batch_cap);
    } else {
        n_max = count_fasta_records(aa_path);
        if (!fasta_open(&faa, aa_path) || !fasta_open(&fdi, di_path)) die("cannot open input FASTAs");
        fprintf(stderr,
                "[bytefold_encode_db] FASTA mode: N=%llu sequences, bits=%d, anchors=%llu, threads=%d, batch=%zu\n",
                (unsigned long long)n_max, n_bits, (unsigned long long)n_anc, n_threads, batch_cap);
    }

    if (n_max == 0ULL) die("no input records found (N_max == 0)");

    /* Compute 64-bit .cbin v2 layout with decoupled capacity_items / plane_stride_bytes */
    BfCbinHeader out_hdr;
    if (!bf_compute_cbin_v2_layout(n_max, (uint32_t)dim, (uint32_t)n_bits,
                                   (anc_path && n_bits == 2) ? 1U : 0U, &out_hdr)) {
        die("64-bit .cbin v2 layout overflow");
    }

    int out_fd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) {
        fprintf(stderr, "ERROR: cannot create '%s': %s\n", out_path, strerror(errno));
        exit(1);
    }
    if (ftruncate(out_fd, (off_t)out_hdr.total_bytes) != 0) {
        fprintf(stderr, "ERROR: ftruncate('%s', %llu) failed: %s\n",
                out_path, (unsigned long long)out_hdr.total_bytes, strerror(errno));
        close(out_fd);
        exit(1);
    }
    uint8_t hdr_bytes[BF_CBIN_V2_HDR_SZ];
    bf_encode_cbin_v2_header(&out_hdr, hdr_bytes);
    if (!bf_pwrite_all(out_fd, hdr_bytes, sizeof(hdr_bytes), 0ULL)) die("failed writing initial .cbin header");

    /* Optional compact .idmap streaming setup */
    int idmap_fd = -1;
    BfIdmapHeader idmap_hdr;
    memset(&idmap_hdr, 0, sizeof(idmap_hdr));
    uint64_t idmap_str_pos = 0ULL;
    if (idmap_path) {
        uint64_t off_tbl_bytes = 0ULL;
        if (!bf_mul_u64(n_max + 1ULL, 8ULL, &off_tbl_bytes)) die("idmap offset table overflow");
        idmap_hdr.version = BF_IDMAP_V1;
        idmap_hdr.n_records = 0ULL;
        idmap_hdr.capacity_records = n_max;
        idmap_hdr.offsets_offset = (uint64_t)BF_IDMAP_HDR_SZ;
        if (!bf_add_u64(idmap_hdr.offsets_offset, off_tbl_bytes, &idmap_hdr.strings_offset)) {
            die("idmap strings_offset overflow");
        }
        idmap_hdr.strings_bytes = 0ULL;

        idmap_fd = open(idmap_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (idmap_fd < 0) {
            fprintf(stderr, "ERROR: cannot create idmap '%s': %s\n", idmap_path, strerror(errno));
            exit(1);
        }
        uint8_t ihdr[BF_IDMAP_HDR_SZ];
        bf_encode_idmap_header(&idmap_hdr, ihdr);
        if (!bf_pwrite_all(idmap_fd, ihdr, sizeof(ihdr), 0ULL)) die("failed writing initial .idmap header");
    }

    /* Bounded-RSS batch buffers (allocated ONCE) */
    size_t eff_batch = (n_max < (uint64_t)batch_cap) ? (size_t)n_max : batch_cap;
    if (eff_batch == 0U) eff_batch = 1U;

    SeqRec *batch = (SeqRec *)calloc(eff_batch, sizeof(SeqRec));
    char *batch_ids = (char *)malloc(eff_batch * (size_t)BF_CBIN_ID_LEN);
    int32_t *batch_bias = out_hdr.has_bias ? (int32_t *)malloc(eff_batch * sizeof(int32_t)) : NULL;
    uint64_t *batch_planes[4] = {NULL, NULL, NULL, NULL};
    for (int p = 0; p < n_bits; ++p) {
        batch_planes[p] = (uint64_t *)malloc(eff_batch * (size_t)n_words * sizeof(uint64_t));
        if (!batch_planes[p]) die("OOM allocating batch plane buffer");
    }
    uint8_t *batch_idmap_offs = idmap_path ? (uint8_t *)malloc(eff_batch * 8U) : NULL;
    int fp32_fd = -1;
    float *batch_fp32 = NULL;
    if (dump_fp32_path) {
        fp32_fd = open(dump_fp32_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fp32_fd < 0) die("cannot create --dump-fp32 output");
        batch_fp32 = (float *)malloc(eff_batch * (size_t)dim * sizeof(float));
        if (!batch_fp32) die("OOM allocating batch_fp32");
    }
    if (!batch || !batch_ids || (out_hdr.has_bias && !batch_bias) || (idmap_path && !batch_idmap_offs)) {
        die("OOM allocating batch buffers");
    }

    /* Persistent per-thread scratch pool (allocated ONCE outside batch loop) */
    ThreadScratch *scratches = (ThreadScratch *)calloc((size_t)n_threads, sizeof(ThreadScratch));
    if (!scratches) die("OOM allocating scratch pool");
    for (int t = 0; t < n_threads; ++t) {
        scratches[t].counts  = (uint32_t *)calloc(20000U, sizeof(uint32_t));
        scratches[t].touched = (uint32_t *)malloc(20000U * sizeof(uint32_t));
        scratches[t].z       = (float *)malloc((size_t)dim * sizeof(float));
        scratches[t].z_rot   = (float *)malloc((size_t)dim * sizeof(float));
        scratches[t].dn      = (float *)malloc((size_t)n_dn * sizeof(float));
        scratches[t].sa      = (int8_t *)malloc((size_t)MAX_SEQ_LEN + 1U);
        scratches[t].sd      = (int8_t *)malloc((size_t)MAX_SEQ_LEN + 1U);
        if (!scratches[t].counts || !scratches[t].touched || !scratches[t].z ||
            !scratches[t].z_rot || !scratches[t].dn || !scratches[t].sa || !scratches[t].sd) {
            die("OOM allocating per-thread scratch");
        }
    }

    const float sigma = 1.0f / sqrtf((float)dim);
    const float clip_s = (n_bits == 2) ? 2.0f : 3.0f;
    const float limit = clip_s * sigma;
    const float inv_2lim = (float)(1 << n_bits) / (2.0f * limit);
    const int max_lv = (1 << n_bits) - 1;
    const int nc1 = 8992, nc2 = 17584, H3 = 4096;

    double t_start = monotonic_sec();
    uint64_t written = 0ULL;
    uint64_t next_log_milestone = 1000000ULL;

    for (;;) {
        size_t bcnt = 0U;
        if (foldseek_prefix) {
            while (bcnt < eff_batch) {
                int rc = fsdb_next_record(
                    &fsdb,
                    batch[bcnt].id32,
                    &batch[bcnt].acc, &batch[bcnt].acc_len,
                    &batch[bcnt].aa,  &batch[bcnt].la,
                    &batch[bcnt].di,  &batch[bcnt].ld);
                if (rc < 0) exit(1);
                if (rc == 0) break;
                memcpy(batch_ids + bcnt * (size_t)BF_CBIN_ID_LEN, batch[bcnt].id32, (size_t)BF_CBIN_ID_LEN);
                bcnt++;
            }
        } else {
            while (bcnt < eff_batch) {
                char id_d[BF_CBIN_ID_LEN];
                int ok_a = fasta_next_record(
                    &faa, batch[bcnt].id32,
                    idmap_path ? &batch[bcnt].acc : NULL,
                    idmap_path ? &batch[bcnt].acc_len : NULL,
                    &batch[bcnt].aa, &batch[bcnt].la);
                if (!ok_a) break;
                if (!fasta_next_record(&fdi, id_d, NULL, NULL, &batch[bcnt].di, &batch[bcnt].ld)) {
                    die("3Di FASTA reached EOF before AA FASTA");
                }
                memcpy(batch_ids + bcnt * (size_t)BF_CBIN_ID_LEN, batch[bcnt].id32, (size_t)BF_CBIN_ID_LEN);
                bcnt++;
            }
        }
        if (bcnt == 0U) break;
        if (written + (uint64_t)bcnt > n_max) {
            die("record count exceeded Pass-1 capacity upper bound");
        }

        for (int p = 0; p < n_bits; ++p) {
            memset(batch_planes[p], 0, bcnt * (size_t)n_words * sizeof(uint64_t));
        }

        #pragma omp parallel num_threads(n_threads)
        {
            int tid = omp_get_thread_num();
            ThreadScratch *sc = &scratches[tid];
            uint32_t *counts  = sc->counts;
            uint32_t *touched = sc->touched;
            float *z          = sc->z;
            float *z_rot      = sc->z_rot;
            float *dn         = sc->dn;
            int8_t *sa        = sc->sa;
            int8_t *sd        = sc->sd;

            #pragma omp for schedule(dynamic, 32)
            for (size_t bi = 0U; bi < bcnt; ++bi) {
                int La = (batch[bi].la > (size_t)MAX_SEQ_LEN) ? (int)MAX_SEQ_LEN : (int)batch[bi].la;
                int Ld = (batch[bi].ld > (size_t)MAX_SEQ_LEN) ? (int)MAX_SEQ_LEN : (int)batch[bi].ld;
                for (int k = 0; k < La; ++k) sa[k] = AA_LUT[(unsigned char)batch[bi].aa[k]];
                for (int k = 0; k < Ld; ++k) sd[k] = AA_LUT[(unsigned char)batch[bi].di[k]];
                memset(z, 0, (size_t)dim * sizeof(float));

                /* View 1: AA */
                int nt = 0;
                for (int k = 0; k + 1 < La; ++k)
                    if (sa[k] >= 0 && sa[k + 1] >= 0) add_tok(counts, touched, &nt, (int)sa[k] * 20 + (int)sa[k + 1]);
                for (int k = 0; k + 2 < La; ++k)
                    if (sa[k] >= 0 && sa[k + 2] >= 0) add_tok(counts, touched, &nt, 400 + (int)sa[k] * 20 + (int)sa[k + 2]);
                for (int k = 0; k + 3 < La; ++k) {
                    if (sa[k] >= 0 && sa[k + 1] >= 0 && sa[k + 3] >= 0) {
                        uint64_t key = (uint64_t)sa[k] * UINT64_C(400) + (uint64_t)sa[k + 1] * UINT64_C(20) + (uint64_t)sa[k + 3];
                        add_tok(counts, touched, &nt, 800 + (int)((key * UINT64_C(2654435761)) & (uint64_t)(H3 - 1)));
                    }
                    if (sa[k] >= 0 && sa[k + 2] >= 0 && sa[k + 3] >= 0) {
                        uint64_t key = (uint64_t)sa[k] * UINT64_C(400) + (uint64_t)sa[k + 2] * UINT64_C(20) + (uint64_t)sa[k + 3];
                        add_tok(counts, touched, &nt, 800 + H3 + (int)((key * UINT64_C(2246822519)) & (uint64_t)(H3 - 1)));
                    }
                }
                accum_sparse_view(counts, touched, nt, idf, W_sp, 0.35f, dim, z);

                /* View 2: 3Di */
                nt = 0;
                for (int lag = 1; lag <= 3; ++lag) {
                    int li = lag - 1;
                    for (int k = 0; k + lag < Ld; ++k) {
                        if (sd[k] >= 0 && sd[k + lag] >= 0) {
                            int av = (int)sd[k], bv = (int)sd[k + lag];
                            int rot_a = ((av << lag) | (av >> (5 - lag))) & 31;
                            add_tok(counts, touched, &nt, li * 64 + ((rot_a ^ bv) & 63));
                            add_tok(counts, touched, &nt, 192 + li * 400 + av * 20 + bv);
                        }
                    }
                }
                for (int k = 0; k + 2 < Ld; ++k)
                    if (sd[k] >= 0 && sd[k + 1] >= 0 && sd[k + 2] >= 0)
                        add_tok(counts, touched, &nt, 1392 + (int)sd[k] * 400 + (int)sd[k + 1] * 20 + (int)sd[k + 2]);
                for (int k = 0; k + 3 < Ld; ++k) {
                    if (sd[k] >= 0 && sd[k + 1] >= 0 && sd[k + 3] >= 0) {
                        uint64_t key = (uint64_t)sd[k] * UINT64_C(400) + (uint64_t)sd[k + 1] * UINT64_C(20) + (uint64_t)sd[k + 3];
                        add_tok(counts, touched, &nt, 9392 + (int)((key * UINT64_C(2654435761)) & (uint64_t)(H3 - 1)));
                    }
                    if (sd[k] >= 0 && sd[k + 2] >= 0 && sd[k + 3] >= 0) {
                        uint64_t key = (uint64_t)sd[k] * UINT64_C(400) + (uint64_t)sd[k + 2] * UINT64_C(20) + (uint64_t)sd[k + 3];
                        add_tok(counts, touched, &nt, 9392 + H3 + (int)((key * UINT64_C(2246822519)) & (uint64_t)(H3 - 1)));
                    }
                }
                accum_sparse_view(counts, touched, nt, idf + nc1, W_sp + (size_t)nc1 * (size_t)dim, 1.00f, dim, z);

                /* View 3: Joint */
                nt = 0;
                int Lm = (La < Ld) ? La : Ld;
                for (int k = 0; k < Lm; ++k)
                    if (sa[k] >= 0 && sd[k] >= 0) add_tok(counts, touched, &nt, (int)sa[k] * 20 + (int)sd[k]);
                for (int k = 0; k + 1 < Lm; ++k) {
                    if (sa[k] >= 0 && sd[k] >= 0 && sd[k + 1] >= 0) {
                        uint64_t key = (uint64_t)sa[k] * UINT64_C(400) + (uint64_t)sd[k] * UINT64_C(20) + (uint64_t)sd[k + 1];
                        add_tok(counts, touched, &nt, 400 + (int)((key * UINT64_C(2654435761)) & (uint64_t)(H3 - 1)));
                    }
                }
                accum_sparse_view(counts, touched, nt, idf + nc1 + nc2,
                                  W_sp + (size_t)(nc1 + nc2) * (size_t)dim, 0.55f, dim, z);

                /* View 4: Dense PSD lag kernels */
                memset(dn, 0, (size_t)n_dn * sizeof(float));
                int off = 0, cnt_d = 0;
                for (int k = 0; k < Ld; ++k) {
                    if (sd[k] >= 0) {
                        const float *ed = e_di_w + (size_t)sd[k] * (size_t)r_di;
                        for (int r = 0; r < r_di; ++r) dn[off + r] += ed[r];
                        cnt_d++;
                    }
                }
                if (cnt_d > 0) for (int r = 0; r < r_di; ++r) dn[off + r] /= (float)cnt_d;
                norm_psd_block(dn + off, r_di, 0.50f);
                off += r_di;

                for (int lag = 1; lag <= 5; ++lag) {
                    int cnt = 0;
                    for (int k = 0; k + lag < Ld; ++k) {
                        if (sd[k] >= 0 && sd[k + lag] >= 0) {
                            const float *e1 = e_di_w + (size_t)sd[k] * (size_t)r_di;
                            const float *e2 = e_di_w + (size_t)sd[k + lag] * (size_t)r_di;
                            for (int a = 0; a < r_di; ++a) {
                                float va = e1[a];
                                float *row = dn + off + a * r_di;
                                for (int b = 0; b < r_di; ++b) row[b] += va * e2[b];
                            }
                            cnt++;
                        }
                    }
                    if (cnt > 0) for (int u = 0; u < r_di * r_di; ++u) dn[off + u] /= (float)cnt;
                    norm_psd_block(dn + off, r_di * r_di, 0.70f);
                    off += r_di * r_di;
                }

                int cnt_a = 0;
                for (int k = 0; k < La; ++k) {
                    if (sa[k] >= 0) {
                        const float *ea = e_aa_w + (size_t)sa[k] * (size_t)r_aa;
                        for (int r = 0; r < r_aa; ++r) dn[off + r] += ea[r];
                        cnt_a++;
                    }
                }
                if (cnt_a > 0) for (int r = 0; r < r_aa; ++r) dn[off + r] /= (float)cnt_a;
                norm_psd_block(dn + off, r_aa, 0.25f);
                off += r_aa;

                for (int lag = 1; lag <= 3; ++lag) {
                    int cnt = 0;
                    for (int k = 0; k + lag < La; ++k) {
                        if (sa[k] >= 0 && sa[k + lag] >= 0) {
                            const float *e1 = e_aa_w + (size_t)sa[k] * (size_t)r_aa;
                            const float *e2 = e_aa_w + (size_t)sa[k + lag] * (size_t)r_aa;
                            for (int a = 0; a < r_aa; ++a) {
                                float va = e1[a];
                                float *row = dn + off + a * r_aa;
                                for (int b = 0; b < r_aa; ++b) row[b] += va * e2[b];
                            }
                            cnt++;
                        }
                    }
                    if (cnt > 0) for (int u = 0; u < r_aa * r_aa; ++u) dn[off + u] /= (float)cnt;
                    norm_psd_block(dn + off, r_aa * r_aa, 0.30f);
                    off += r_aa * r_aa;
                }

                int cnt_j = 0;
                for (int k = 0; k < Lm; ++k) {
                    if (sa[k] >= 0 && sd[k] >= 0) {
                        const float *ea = e_aa_w + (size_t)sa[k] * (size_t)r_aa;
                        const float *ed = e_di_w + (size_t)sd[k] * (size_t)r_di;
                        for (int a = 0; a < r_aa; ++a) {
                            float va = ea[a];
                            float *row = dn + off + a * r_di;
                            for (int b = 0; b < r_di; ++b) row[b] += va * ed[b];
                        }
                        cnt_j++;
                    }
                }
                if (cnt_j > 0) for (int u = 0; u < r_aa * r_di; ++u) dn[off + u] /= (float)cnt_j;
                norm_psd_block(dn + off, r_aa * r_di, 0.55f);

                float dn2 = 0.0f;
                for (int u = 0; u < n_dn; ++u) dn2 += dn[u] * dn[u];
                float dn_sc = (dn2 > 1e-12f) ? (0.90f / sqrtf(dn2)) : 0.0f;
                for (int u = 0; u < n_dn; ++u) {
                    float v = dn[u] * dn_sc;
                    const float *wrow = W_dn + (size_t)u * (size_t)dim;
                    for (int d = 0; d < dim; ++d) z[d] += v * wrow[d];
                }

                float zn2 = 0.0f;
                for (int d = 0; d < dim; ++d) { z[d] -= mu[d]; zn2 += z[d] * z[d]; }
                float z_inv = (zn2 > 1e-12f) ? (1.0f / sqrtf(zn2)) : 1.0f;
                for (int d = 0; d < dim; ++d) z[d] *= z_inv;

                memset(z_rot, 0, (size_t)dim * sizeof(float));
                for (int r = 0; r < dim; ++r) {
                    float vr = z[r];
                    const float *qrow = Q_rot + (size_t)r * (size_t)dim;
                    for (int c = 0; c < dim; ++c) z_rot[c] += vr * qrow[c];
                }
                if (batch_fp32) {
                    memcpy(batch_fp32 + bi * (size_t)dim, z_rot, (size_t)dim * sizeof(float));
                }

                size_t base_w = bi * (size_t)n_words;
                for (int d = 0; d < dim; ++d) {
                    float val = z_rot[d];
                    if (val < -limit) val = -limit;
                    if (val > limit) val = limit;
                    int qv = (int)floorf((val + limit) * inv_2lim);
                    if (qv < 0) qv = 0;
                    if (qv > max_lv) qv = max_lv;
                    int w = d >> 6, bit = d & 63;
                    uint64_t mask = 1ULL << bit;
                    for (int p = 0; p < n_bits; ++p) {
                        if ((qv >> p) & 1) batch_planes[p][base_w + (size_t)w] |= mask;
                    }
                }

                /* Anchor-CSLS integer bias (top-10 mean * 0.5) */
                if (batch_bias && n_bits == 2) {
                    const uint64_t *tl = batch_planes[0] + base_w;
                    const uint64_t *tm = batch_planes[1] + base_w;
                    int32_t top10[10];
                    for (int k = 0; k < 10; ++k) top10[k] = -1000000000;
                    for (uint64_t a = 0ULL; a < n_anc; ++a) {
                        size_t aw = (size_t)a * (size_t)n_words;
                        int32_t s42 = score_4x2_split(
                            anc_p[0] + aw, anc_p[1] + aw, anc_p[2] + aw, anc_p[3] + aw,
                            tl, tm, n_words);
                        if (s42 > top10[0]) {
                            top10[0] = s42;
                            for (int k = 0; k < 9 && top10[k] > top10[k + 1]; ++k) {
                                int32_t tmp = top10[k]; top10[k] = top10[k + 1]; top10[k + 1] = tmp;
                            }
                        }
                    }
                    int64_t sum10 = 0;
                    for (int k = 0; k < 10; ++k) sum10 += top10[k];
                    batch_bias[bi] = (int32_t)llround((double)sum10 / 20.0);
                }
            }
        }

        /* Deterministic sequential 64-bit pwrite() to output .cbin planes */
        if (!bf_pwrite_all(out_fd, batch_ids, bcnt * (size_t)BF_CBIN_ID_LEN,
                           out_hdr.ids_offset + written * (uint64_t)BF_CBIN_ID_LEN)) {
            die("pwrite batch_ids failed");
        }
        if (batch_bias) {
            if (!bf_pwrite_all(out_fd, batch_bias, bcnt * sizeof(int32_t),
                               out_hdr.bias_offset + written * sizeof(int32_t))) {
                die("pwrite batch_bias failed");
            }
        }
        uint64_t plane_row_bytes = (uint64_t)n_words * sizeof(uint64_t);
        for (int p = 0; p < n_bits; ++p) {
            uint64_t poff = out_hdr.planes_offset
                          + (uint64_t)p * out_hdr.plane_stride_bytes
                          + written * plane_row_bytes;
            if (!bf_pwrite_all(out_fd, batch_planes[p], bcnt * (size_t)plane_row_bytes, poff)) {
                die("pwrite batch_planes failed");
            }
        }

        if (fp32_fd >= 0) {
            uint64_t foff = written * (uint64_t)dim * (uint64_t)sizeof(float);
            if (!bf_pwrite_all(fp32_fd, batch_fp32, bcnt * (size_t)dim * sizeof(float), foff)) {
                die("pwrite batch_fp32 failed");
            }
        }

        /* Deterministic sequential 64-bit pwrite() to optional .idmap */
        if (idmap_fd >= 0) {
            size_t str_chunk_sz = 0U;
            for (size_t bi = 0U; bi < bcnt; ++bi) {
                bf_put_u64_le(batch_idmap_offs + bi * 8U, idmap_str_pos + (uint64_t)str_chunk_sz);
                str_chunk_sz += batch[bi].acc_len + 1U;
            }
            char *str_chunk = (char *)malloc(str_chunk_sz > 0U ? str_chunk_sz : 1U);
            if (!str_chunk) die("OOM allocating idmap string chunk");
            size_t pos_c = 0U;
            for (size_t bi = 0U; bi < bcnt; ++bi) {
                if (batch[bi].acc_len > 0U) {
                    memcpy(str_chunk + pos_c, batch[bi].acc, batch[bi].acc_len);
                }
                str_chunk[pos_c + batch[bi].acc_len] = '\0';
                pos_c += batch[bi].acc_len + 1U;
            }
            if (!bf_pwrite_all(idmap_fd, batch_idmap_offs, bcnt * 8U,
                               idmap_hdr.offsets_offset + written * 8ULL) ||
                !bf_pwrite_all(idmap_fd, str_chunk, str_chunk_sz,
                               idmap_hdr.strings_offset + idmap_str_pos)) {
                free(str_chunk);
                die("pwrite idmap batch failed");
            }
            free(str_chunk);
            idmap_str_pos += (uint64_t)str_chunk_sz;
        }

        for (size_t bi = 0U; bi < bcnt; ++bi) {
            free(batch[bi].acc);
            free(batch[bi].aa);
            free(batch[bi].di);
            batch[bi].acc = NULL;
            batch[bi].aa = NULL;
            batch[bi].di = NULL;
        }

        written += (uint64_t)bcnt;
        if (written >= next_log_milestone) {
            double elapsed = monotonic_sec() - t_start;
            double rate = (elapsed > 1e-6) ? ((double)written / elapsed) : 0.0;
            double rem = (n_max > written && rate > 1e-6) ? ((double)(n_max - written) / rate) : 0.0;
            fprintf(stderr,
                    "[bytefold_encode_db] %llu / %llu (%.1f%%) | %.0f prot/s | elapsed %.1fs | ETA %.1fs | skipped_mismatch=%llu\n",
                    (unsigned long long)written,
                    (unsigned long long)n_max,
                    100.0 * (double)written / (double)n_max,
                    rate, elapsed, rem,
                    (unsigned long long)fsdb.n_skipped_mismatch);
            while (next_log_milestone <= written) next_log_milestone += 1000000ULL;
        }
    }

    if (written == 0ULL) die("no valid records were encoded (written == 0)");

    /* Backfill final actual n_items into .cbin v2 header (decoupled from plane_stride_bytes!) */
    out_hdr.n_items = written;
    bf_encode_cbin_v2_header(&out_hdr, hdr_bytes);
    if (!bf_pwrite_all(out_fd, hdr_bytes, sizeof(hdr_bytes), 0ULL)) die("failed backfilling .cbin v2 header");
    if (close(out_fd) != 0) die("close out.cbin failed");

    if (idmap_fd >= 0) {
        uint8_t end_off_le[8];
        bf_put_u64_le(end_off_le, idmap_str_pos);
        if (!bf_pwrite_all(idmap_fd, end_off_le, sizeof(end_off_le),
                           idmap_hdr.offsets_offset + written * 8ULL)) {
            die("failed writing idmap sentinel offset");
        }
        idmap_hdr.n_records = written;
        idmap_hdr.strings_bytes = idmap_str_pos;
        uint8_t ihdr[BF_IDMAP_HDR_SZ];
        bf_encode_idmap_header(&idmap_hdr, ihdr);
        if (!bf_pwrite_all(idmap_fd, ihdr, sizeof(ihdr), 0ULL)) die("failed backfilling .idmap header");
        if (close(idmap_fd) != 0) die("close out.idmap failed");
    }
    if (fp32_fd >= 0) {
        if (close(fp32_fd) != 0) die("close --dump-fp32 failed");
    }

    double total_sec = monotonic_sec() - t_start;
    double avg_rate = (total_sec > 1e-6) ? ((double)written / total_sec) : 0.0;
    fprintf(stderr,
            "[bytefold_encode_db] DONE: encoded=%llu (capacity=%llu, skipped_missing=%llu, skipped_mismatch=%llu) "
            "in %.2fs (%.0f prot/s) -> %s (%llu bytes)\n",
            (unsigned long long)written,
            (unsigned long long)n_max,
            (unsigned long long)(foldseek_prefix ? fsdb.n_skipped_missing : 0ULL),
            (unsigned long long)(foldseek_prefix ? fsdb.n_skipped_mismatch : 0ULL),
            total_sec, avg_rate, out_path, (unsigned long long)out_hdr.total_bytes);

    if (foldseek_prefix) {
        fsdb_close(&fsdb);
    } else {
        fasta_close(&faa);
        fasta_close(&fdi);
    }

    for (int t = 0; t < n_threads; ++t) {
        free(scratches[t].sd); free(scratches[t].sa); free(scratches[t].dn);
        free(scratches[t].z_rot); free(scratches[t].z);
        free(scratches[t].touched); free(scratches[t].counts);
    }
    free(scratches);
    free(batch_fp32);
    free(batch_idmap_offs);
    for (int p = 0; p < n_bits; ++p) free(batch_planes[p]);
    free(batch_bias);
    free(batch_ids);
    free(batch);
    for (int p = 0; p < 4; ++p) free(anc_p[p]);
    free(Q_rot); free(mu); free(W_dn); free(W_sp); free(e_di_w); free(e_aa_w); free(idf);
    return 0;
}
