/*
 * biobit_encode_db.c — Streaming C99 OpenMP Batch Encoder for 1M+ AlphaFold DBs.
 *
 * Streams AA + 3Di FASTA directly into split-plane .cbin (128 B/protein for D=512 2-bit,
 * or 256 B/protein for D=512 4-bit queries) using frozen .benc parameters (ZERO SVD re-fit!).
 * Optionally computes O(N * M) Anchor-CSLS integer db_bias[j] against a 4-bit anchor .cbin!
 *
 * Compile:
 *   gcc -O3 -march=native -mpopcnt -ffast-math -fopenmp -std=c99 -Wall -Wextra -Werror \
 *       -o biobit_encode_db biobit_encode_db.c -lm
 */

#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#else
static inline int omp_get_max_threads(void) { return 1; }
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "biobit_core.h"

#define BENC_MAGIC 0x42454E43U
#define BIOC_MAGIC 0x42494F43U
#define BIOC_ID_LEN 32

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

static inline void add_tok(uint32_t *counts, uint32_t *touched, int *n_touched, int idx) {
    if (counts[idx] == 0) touched[(*n_touched)++] = (uint32_t)idx;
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
        for (int t = 0; t < n_touched; ++t) counts[touched[t]] = 0;
        return;
    }
    float scale = view_w / sqrtf(norm2);
    for (int t = 0; t < n_touched; ++t) {
        uint32_t idx = touched[t];
        float v = (1.0f + logf((float)counts[idx])) * idf[idx] * scale;
        counts[idx] = 0;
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

typedef struct {
    char id[BIOC_ID_LEN];
    char *aa;
    char *di;
    int la;
    int ld;
} SeqRec;

/* Read up to max_batch paired records from two open FASTA files */
static int read_fasta_record(FILE *f, char *id_out, char **seq_out, int *len_out, char *peek_line, int *has_peek) {
    static char line[131072];
    if (!(*has_peek)) {
        while (fgets(line, sizeof(line), f)) {
            if (line[0] == '>') { *has_peek = 1; strcpy(peek_line, line); break; }
        }
        if (!(*has_peek)) return 0;
    }
    /* Parse header from peek_line */
    size_t hl = strlen(peek_line);
    while (hl > 0 && (peek_line[hl - 1] == '\n' || peek_line[hl - 1] == '\r')) peek_line[--hl] = '\0';
    char *sp = strchr(peek_line + 1, ' ');
    if (sp) *sp = '\0';
    size_t idl = strlen(peek_line + 1);
    if (idl >= BIOC_ID_LEN) idl = BIOC_ID_LEN - 1;
    memset(id_out, 0, BIOC_ID_LEN);
    memcpy(id_out, peek_line + 1, idl);
    *has_peek = 0;

    int cap = 1024, len = 0;
    char *buf = (char *)malloc((size_t)cap);
    while (fgets(line, sizeof(line), f)) {
        if (line[0] == '>') {
            strcpy(peek_line, line);
            *has_peek = 1;
            break;
        }
        size_t l = strlen(line);
        while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
        if (len + (int)l + 1 > cap) {
            while (len + (int)l + 1 > cap) cap *= 2;
            buf = (char *)realloc(buf, (size_t)cap);
        }
        memcpy(buf + len, line, l);
        len += (int)l;
    }
    buf[len] = '\0';
    *seq_out = buf;
    *len_out = len;
    return 1;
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

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "Usage: %s <model.benc> <aa.fa> <3di.fa> <out.cbin> <n_bits=2|4> [anchors_4b.cbin]\n", argv[0]);
        return 2;
    }
    init_aa_lut();
    const char *benc_path = argv[1];
    const char *aa_path = argv[2];
    const char *di_path = argv[3];
    const char *out_path = argv[4];
    int n_bits = atoi(argv[5]);
    const char *anc_path = (argc >= 7 && strlen(argv[6]) > 0) ? argv[6] : NULL;

    /* Load frozen .benc model */
    FILE *fm = fopen(benc_path, "rb");
    if (!fm) die("open benc");
    uint32_t hdr[6];
    if (fread(hdr, sizeof(uint32_t), 6, fm) != 6) die("read benc hdr");
    if (hdr[0] != BENC_MAGIC) die("invalid benc magic");
    int n_sp = (int)hdr[1], n_dn = (int)hdr[2], dim = (int)hdr[3], r_aa = (int)hdr[4], r_di = (int)hdr[5];
    int n_words = dim >> 6;

    float *idf = (float *)malloc((size_t)n_sp * sizeof(float));
    float *e_aa_w = (float *)malloc((size_t)20 * (size_t)r_aa * sizeof(float));
    float *e_di_w = (float *)malloc((size_t)20 * (size_t)r_di * sizeof(float));
    float *W_sp = (float *)malloc((size_t)n_sp * (size_t)dim * sizeof(float));
    float *W_dn = (float *)malloc((size_t)n_dn * (size_t)dim * sizeof(float));
    float *mu = (float *)malloc((size_t)dim * sizeof(float));
    float *Q_rot = (float *)malloc((size_t)dim * (size_t)dim * sizeof(float));
    if (fread(idf, 4, (size_t)n_sp, fm) != (size_t)n_sp) die("idf");
    if (fread(e_aa_w, 4, (size_t)20 * (size_t)r_aa, fm) != (size_t)20 * (size_t)r_aa) die("e_aa");
    if (fread(e_di_w, 4, (size_t)20 * (size_t)r_di, fm) != (size_t)20 * (size_t)r_di) die("e_di");
    if (fread(W_sp, 4, (size_t)n_sp * (size_t)dim, fm) != (size_t)n_sp * (size_t)dim) die("W_sp");
    if (fread(W_dn, 4, (size_t)n_dn * (size_t)dim, fm) != (size_t)n_dn * (size_t)dim) die("W_dn");
    if (fread(mu, 4, (size_t)dim, fm) != (size_t)dim) die("mu");
    if (fread(Q_rot, 4, (size_t)dim * (size_t)dim, fm) != (size_t)dim * (size_t)dim) die("Q_rot");
    fclose(fm);

    /* Optional 4-bit anchors for O(N * M) Anchor-CSLS integer db_bias */
    int n_anc = 0;
    uint64_t *anc_p[4] = {NULL, NULL, NULL, NULL};
    if (anc_path) {
        FILE *fa = fopen(anc_path, "rb");
        if (!fa) die("open anchors cbin");
        uint32_t ah[8];
        if (fread(ah, 4, 8, fa) != 8 || ah[0] != BIOC_MAGIC || (int)ah[4] != 4) die("invalid anchors cbin");
        n_anc = (int)ah[2];
        fseek(fa, (long)n_anc * BIOC_ID_LEN + (ah[5] ? (long)n_anc * 4 : 0), SEEK_CUR);
        size_t aw = (size_t)n_anc * (size_t)n_words;
        for (int p = 0; p < 4; ++p) {
            anc_p[p] = (uint64_t *)malloc(aw * sizeof(uint64_t));
            if (fread(anc_p[p], 8, aw, fa) != aw) die("read anc plane");
        }
        fclose(fa);
    }

    /* Count sequences first (fast single pass) so we can allocate exact output buffers */
    FILE *fca = fopen(aa_path, "r");
    if (!fca) die("open aa.fa");
    int N = 0;
    char cline[131072];
    while (fgets(cline, sizeof(cline), fca)) {
        if (cline[0] == '>') N++;
    }
    fclose(fca);
    fprintf(stderr, "[biobit_encode_db] Encoding N=%d sequences (bits=%d, anchors=%d, threads=%d)...\n",
            N, n_bits, n_anc, omp_get_max_threads());

    char *all_ids = (char *)malloc((size_t)N * BIOC_ID_LEN);
    int32_t *all_bias = anc_path ? (int32_t *)malloc((size_t)N * sizeof(int32_t)) : NULL;
    uint64_t *all_planes[4] = {NULL, NULL, NULL, NULL};
    for (int p = 0; p < n_bits; ++p) {
        all_planes[p] = (uint64_t *)calloc((size_t)N * (size_t)n_words, sizeof(uint64_t));
        if (!all_planes[p]) die("alloc out planes");
    }

    FILE *faa = fopen(aa_path, "r");
    FILE *fdi = fopen(di_path, "r");
    if (!faa || !fdi) die("open fastas");
    static char peek_a[131072], peek_d[131072];
    int hp_a = 0, hp_d = 0;

    const int BATCH = 4096;
    SeqRec *batch = (SeqRec *)malloc((size_t)BATCH * sizeof(SeqRec));
    const float sigma = 1.0f / sqrtf((float)dim);
    const float clip_s = (n_bits == 2) ? 2.0f : 3.0f;
    const float limit = clip_s * sigma;
    const float inv_2lim = (float)(1 << n_bits) / (2.0f * limit);
    const int max_lv = (1 << n_bits) - 1;
    const int nc1 = 8992, nc2 = 17584, H3 = 4096;

    int processed = 0;
    while (processed < N) {
        int bcnt = 0;
        while (bcnt < BATCH && processed + bcnt < N) {
            char id_d[BIOC_ID_LEN];
            if (!read_fasta_record(faa, batch[bcnt].id, &batch[bcnt].aa, &batch[bcnt].la, peek_a, &hp_a)) break;
            if (!read_fasta_record(fdi, id_d, &batch[bcnt].di, &batch[bcnt].ld, peek_d, &hp_d)) die("3di EOF early");
            memcpy(all_ids + (size_t)(processed + bcnt) * BIOC_ID_LEN, batch[bcnt].id, BIOC_ID_LEN);
            bcnt++;
        }
        if (bcnt == 0) break;

        #pragma omp parallel
        {
            uint32_t *counts = (uint32_t *)calloc(20000, sizeof(uint32_t));
            uint32_t *touched = (uint32_t *)malloc(20000 * sizeof(uint32_t));
            float *z = (float *)malloc((size_t)dim * sizeof(float));
            float *z_rot = (float *)malloc((size_t)dim * sizeof(float));
            float *dn = (float *)malloc((size_t)n_dn * sizeof(float));
            int8_t *sa = (int8_t *)malloc(65536);
            int8_t *sd = (int8_t *)malloc(65536);

            #pragma omp for schedule(dynamic, 32)
            for (int bi = 0; bi < bcnt; ++bi) {
                int gid = processed + bi;
                int La = batch[bi].la; if (La > 65535) La = 65535;
                int Ld = batch[bi].ld; if (Ld > 65535) Ld = 65535;
                for (int k = 0; k < La; ++k) sa[k] = AA_LUT[(unsigned char)batch[bi].aa[k]];
                for (int k = 0; k < Ld; ++k) sd[k] = AA_LUT[(unsigned char)batch[bi].di[k]];
                memset(z, 0, (size_t)dim * sizeof(float));

                /* View 1: AA */
                int nt = 0;
                for (int k = 0; k + 1 < La; ++k)
                    if (sa[k] >= 0 && sa[k + 1] >= 0) add_tok(counts, touched, &nt, sa[k] * 20 + sa[k + 1]);
                for (int k = 0; k + 2 < La; ++k)
                    if (sa[k] >= 0 && sa[k + 2] >= 0) add_tok(counts, touched, &nt, 400 + sa[k] * 20 + sa[k + 2]);
                for (int k = 0; k + 3 < La; ++k) {
                    if (sa[k] >= 0 && sa[k + 1] >= 0 && sa[k + 3] >= 0) {
                        uint64_t key = (uint64_t)sa[k] * 400ULL + (uint64_t)sa[k + 1] * 20ULL + (uint64_t)sa[k + 3];
                        add_tok(counts, touched, &nt, 800 + (int)((key * 2654435761ULL) & (uint64_t)(H3 - 1)));
                    }
                    if (sa[k] >= 0 && sa[k + 2] >= 0 && sa[k + 3] >= 0) {
                        uint64_t key = (uint64_t)sa[k] * 400ULL + (uint64_t)sa[k + 2] * 20ULL + (uint64_t)sa[k + 3];
                        add_tok(counts, touched, &nt, 800 + H3 + (int)((key * 2246822519ULL) & (uint64_t)(H3 - 1)));
                    }
                }
                accum_sparse_view(counts, touched, nt, idf, W_sp, 0.35f, dim, z);

                /* View 2: 3Di */
                nt = 0;
                for (int lag = 1; lag <= 3; ++lag) {
                    int li = lag - 1;
                    for (int k = 0; k + lag < Ld; ++k) {
                        if (sd[k] >= 0 && sd[k + lag] >= 0) {
                            int av = sd[k], bv = sd[k + lag];
                            int rot_a = ((av << lag) | (av >> (5 - lag))) & 31;
                            add_tok(counts, touched, &nt, li * 64 + ((rot_a ^ bv) & 63));
                            add_tok(counts, touched, &nt, 192 + li * 400 + av * 20 + bv);
                        }
                    }
                }
                for (int k = 0; k + 2 < Ld; ++k)
                    if (sd[k] >= 0 && sd[k + 1] >= 0 && sd[k + 2] >= 0)
                        add_tok(counts, touched, &nt, 1392 + sd[k] * 400 + sd[k + 1] * 20 + sd[k + 2]);
                for (int k = 0; k + 3 < Ld; ++k) {
                    if (sd[k] >= 0 && sd[k + 1] >= 0 && sd[k + 3] >= 0) {
                        uint64_t key = (uint64_t)sd[k] * 400ULL + (uint64_t)sd[k + 1] * 20ULL + (uint64_t)sd[k + 3];
                        add_tok(counts, touched, &nt, 9392 + (int)((key * 2654435761ULL) & (uint64_t)(H3 - 1)));
                    }
                    if (sd[k] >= 0 && sd[k + 2] >= 0 && sd[k + 3] >= 0) {
                        uint64_t key = (uint64_t)sd[k] * 400ULL + (uint64_t)sd[k + 2] * 20ULL + (uint64_t)sd[k + 3];
                        add_tok(counts, touched, &nt, 9392 + H3 + (int)((key * 2246822519ULL) & (uint64_t)(H3 - 1)));
                    }
                }
                accum_sparse_view(counts, touched, nt, idf + nc1, W_sp + (size_t)nc1 * (size_t)dim, 1.00f, dim, z);

                /* View 3: Joint */
                nt = 0;
                int Lm = (La < Ld) ? La : Ld;
                for (int k = 0; k < Lm; ++k)
                    if (sa[k] >= 0 && sd[k] >= 0) add_tok(counts, touched, &nt, sa[k] * 20 + sd[k]);
                for (int k = 0; k + 1 < Lm; ++k) {
                    if (sa[k] >= 0 && sd[k] >= 0 && sd[k + 1] >= 0) {
                        uint64_t key = (uint64_t)sa[k] * 400ULL + (uint64_t)sd[k] * 20ULL + (uint64_t)sd[k + 1];
                        add_tok(counts, touched, &nt, 400 + (int)((key * 2654435761ULL) & (uint64_t)(H3 - 1)));
                    }
                }
                accum_sparse_view(counts, touched, nt, idf + nc1 + nc2, W_sp + (size_t)(nc1 + nc2) * (size_t)dim, 0.55f, dim, z);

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
                                float va = e1[a]; float *row = dn + off + a * r_di;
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
                                float va = e1[a]; float *row = dn + off + a * r_aa;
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
                            float va = ea[a]; float *row = dn + off + a * r_di;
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
                    float vr = z[r]; const float *qrow = Q_rot + (size_t)r * (size_t)dim;
                    for (int c = 0; c < dim; ++c) z_rot[c] += vr * qrow[c];
                }

                size_t base_w = (size_t)gid * (size_t)n_words;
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
                        if ((qv >> p) & 1) all_planes[p][base_w + (size_t)w] |= mask;
                    }
                }

                /* Anchor-CSLS integer bias (top-10 mean * 0.5) if anchors provided */
                if (all_bias && n_bits == 2) {
                    const uint64_t *tl = all_planes[0] + base_w;
                    const uint64_t *tm = all_planes[1] + base_w;
                    int32_t top10[10];
                    for (int k = 0; k < 10; ++k) top10[k] = -1000000000;
                    for (int a = 0; a < n_anc; ++a) {
                        size_t aw = (size_t)a * (size_t)n_words;
                        int32_t sc = score_4x2_split(
                            anc_p[0] + aw, anc_p[1] + aw, anc_p[2] + aw, anc_p[3] + aw,
                            tl, tm, n_words);
                        if (sc > top10[0]) {
                            top10[0] = sc;
                            /* Keep top10[0] as min via simple insertion */
                            for (int k = 0; k < 9 && top10[k] > top10[k + 1]; ++k) {
                                int32_t tmp = top10[k]; top10[k] = top10[k + 1]; top10[k + 1] = tmp;
                            }
                        }
                    }
                    int64_t sum10 = 0;
                    for (int k = 0; k < 10; ++k) sum10 += top10[k];
                    all_bias[gid] = (int32_t)llround((double)sum10 / 20.0);
                }
            }
            free(sd); free(sa); free(dn); free(z_rot); free(z); free(touched); free(counts);
        }

        for (int bi = 0; bi < bcnt; ++bi) { free(batch[bi].aa); free(batch[bi].di); }
        processed += bcnt;
        if (processed % 100000 < BATCH || processed == N) {
            fprintf(stderr, "  Encoded %d / %d (%.1f%%)\n", processed, N, 100.0 * processed / N);
        }
    }
    fclose(faa); fclose(fdi);
    free(batch);

    /* Write split-plane .cbin */
    FILE *fo = fopen(out_path, "wb");
    if (!fo) die("open out.cbin");
    uint32_t ohdr[8] = {BIOC_MAGIC, 1U, (uint32_t)N, (uint32_t)dim, (uint32_t)n_bits, all_bias ? 1U : 0U, 0U, 0U};
    fwrite(ohdr, sizeof(uint32_t), 8, fo);
    fwrite(all_ids, BIOC_ID_LEN, (size_t)N, fo);
    if (all_bias) fwrite(all_bias, sizeof(int32_t), (size_t)N, fo);
    for (int p = 0; p < n_bits; ++p) {
        fwrite(all_planes[p], sizeof(uint64_t), (size_t)N * (size_t)n_words, fo);
        free(all_planes[p]);
    }
    fclose(fo);
    free(all_bias); free(all_ids);
    for (int p = 0; p < 4; ++p) free(anc_p[p]);
    free(Q_rot); free(mu); free(W_dn); free(W_sp); free(e_di_w); free(e_aa_w); free(idf);
    return 0;
}
