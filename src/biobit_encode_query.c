/*
 * biobit_encode_query.c — Minimal pure-C99 single-threaded online query encoder.
 *
 * Encodes AA + 3Di FASTA sequences directly into 4-bit (or 2-bit) bit-plane .mwbin
 * using frozen unsupervised projection parameters (.benc) — completely eliminating
 * Python feature-extraction overhead for honest end-to-end latency accounting.
 *
 * Compile:
 *   gcc -O3 -march=native -std=c99 -Wall -Wextra -Werror -lm \
 *       -o biobit_encode_query biobit_encode_query.c
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BENC_MAGIC 0x42454E43U
#define BIOW_MAGIC 0x42494F57U
#define BIOW_ID_LEN 32

static int8_t AA_LUT[256];

static void init_aa_lut(void) {
    const char *alph = "ACDEFGHIKLMNPQRSTVWY";
    for (int i = 0; i < 256; ++i) AA_LUT[i] = -1;
    for (int i = 0; i < 20; ++i) {
        AA_LUT[(unsigned char)alph[i]] = (int8_t)i;
        AA_LUT[(unsigned char)(alph[i] + 32)] = (int8_t)i;
    }
}

typedef struct {
    char **ids;
    char **seqs;
    size_t *lens;
    size_t n;
} FastaSet;

static void die(const char *msg) {
    fprintf(stderr, "ERROR: %s\n", msg);
    exit(1);
}

static FastaSet read_fasta(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open fasta");
    size_t cap = 16384U;
    FastaSet fs;
    fs.ids = (char **)malloc(cap * sizeof(char *));
    fs.seqs = (char **)malloc(cap * sizeof(char *));
    fs.lens = (size_t *)malloc(cap * sizeof(size_t));
    fs.n = 0U;

    char line[65536];
    char *cur_id = NULL;
    size_t bcap = 65536U, blen = 0U;
    char *buf = (char *)malloc(bcap);
    if (!fs.ids || !fs.seqs || !fs.lens || !buf) die("OOM reading fasta");

    while (fgets(line, (int)sizeof(line), f)) {
        size_t l = strlen(line);
        while (l > 0U && (line[l - 1U] == '\n' || line[l - 1U] == '\r')) line[--l] = '\0';
        if (l == 0U) continue;
        if (line[0] == '>') {
            if (cur_id) {
                if (fs.n == cap) {
                    cap *= 2U;
                    fs.ids = (char **)realloc(fs.ids, cap * sizeof(char *));
                    fs.seqs = (char **)realloc(fs.seqs, cap * sizeof(char *));
                    fs.lens = (size_t *)realloc(fs.lens, cap * sizeof(size_t));
                }
                buf[blen] = '\0';
                fs.ids[fs.n] = cur_id;
                fs.seqs[fs.n] = (char *)malloc(blen + 1U);
                memcpy(fs.seqs[fs.n], buf, blen + 1U);
                fs.lens[fs.n] = blen;
                fs.n++;
            }
            char *sp = strchr(line + 1, ' ');
            if (sp) *sp = '\0';
            cur_id = (char *)malloc(BIOW_ID_LEN);
            memset(cur_id, 0, BIOW_ID_LEN);
            size_t idl = strlen(line + 1);
            if (idl >= BIOW_ID_LEN) idl = BIOW_ID_LEN - 1U;
            memcpy(cur_id, line + 1, idl);
            cur_id[idl] = '\0';
            blen = 0U;
        } else {
            if (blen + l + 1U > bcap) {
                while (blen + l + 1U > bcap) bcap *= 2U;
                buf = (char *)realloc(buf, bcap);
            }
            memcpy(buf + blen, line, l);
            blen += l;
        }
    }
    if (cur_id) {
        if (fs.n == cap) {
            cap *= 2U;
            fs.ids = (char **)realloc(fs.ids, cap * sizeof(char *));
            fs.seqs = (char **)realloc(fs.seqs, cap * sizeof(char *));
            fs.lens = (size_t *)realloc(fs.lens, cap * sizeof(size_t));
        }
        buf[blen] = '\0';
        fs.ids[fs.n] = cur_id;
        fs.seqs[fs.n] = (char *)malloc(blen + 1U);
        memcpy(fs.seqs[fs.n], buf, blen + 1U);
        fs.lens[fs.n] = blen;
        fs.n++;
    }
    free(buf);
    fclose(f);
    return fs;
}

static void free_fasta(FastaSet *fs) {
    for (size_t i = 0U; i < fs->n; ++i) {
        free(fs->ids[i]);
        free(fs->seqs[i]);
    }
    free(fs->ids);
    free(fs->seqs);
    free(fs->lens);
}

static inline void add_tok(uint32_t *counts, uint32_t *touched, int *n_touched, int idx) {
    if (counts[idx] == 0) touched[(*n_touched)++] = (uint32_t)idx;
    counts[idx]++;
}

/* Accumulate sparse view (sublinear TF-IDF + L2 norm * view_weight) into z[D] */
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
        for (int d = 0; d < dim; ++d) {
            z[d] += v * wrow[d];
        }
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

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <model.benc> <aa.fasta> <3di.fasta> <out_q.mwbin> [q_bits=4]\n", argv[0]);
        return 2;
    }
    init_aa_lut();

    const char *benc_path = argv[1];
    const char *aa_path = argv[2];
    const char *di_path = argv[3];
    const char *out_path = argv[4];
    int q_bits = (argc >= 6) ? atoi(argv[5]) : 4;

    FILE *fm = fopen(benc_path, "rb");
    if (!fm) die("cannot open .benc");
    uint32_t hdr[6];
    if (fread(hdr, sizeof(uint32_t), 6, fm) != 6) die("read benc hdr");
    if (hdr[0] != BENC_MAGIC) die("invalid benc magic");
    int n_sp = (int)hdr[1];
    int n_dn = (int)hdr[2];
    int dim = (int)hdr[3];
    int r_aa = (int)hdr[4];
    int r_di = (int)hdr[5];

    float *idf = (float *)malloc((size_t)n_sp * sizeof(float));
    float *e_aa_w = (float *)malloc((size_t)20 * (size_t)r_aa * sizeof(float));
    float *e_di_w = (float *)malloc((size_t)20 * (size_t)r_di * sizeof(float));
    float *W_sp = (float *)malloc((size_t)n_sp * (size_t)dim * sizeof(float));
    float *W_dn = (float *)malloc((size_t)n_dn * (size_t)dim * sizeof(float));
    float *mu = (float *)malloc((size_t)dim * sizeof(float));
    float *Q_rot = (float *)malloc((size_t)dim * (size_t)dim * sizeof(float));

    if (!idf || !e_aa_w || !e_di_w || !W_sp || !W_dn || !mu || !Q_rot) die("model alloc failed");
    if (fread(idf, sizeof(float), (size_t)n_sp, fm) != (size_t)n_sp) die("read idf");
    if (fread(e_aa_w, sizeof(float), (size_t)20 * (size_t)r_aa, fm) != (size_t)20 * (size_t)r_aa) die("read e_aa");
    if (fread(e_di_w, sizeof(float), (size_t)20 * (size_t)r_di, fm) != (size_t)20 * (size_t)r_di) die("read e_di");
    if (fread(W_sp, sizeof(float), (size_t)n_sp * (size_t)dim, fm) != (size_t)n_sp * (size_t)dim) die("read W_sp");
    if (fread(W_dn, sizeof(float), (size_t)n_dn * (size_t)dim, fm) != (size_t)n_dn * (size_t)dim) die("read W_dn");
    if (fread(mu, sizeof(float), (size_t)dim, fm) != (size_t)dim) die("read mu");
    if (fread(Q_rot, sizeof(float), (size_t)dim * (size_t)dim, fm) != (size_t)dim * (size_t)dim) die("read Q_rot");
    fclose(fm);

    FastaSet fa = read_fasta(aa_path);
    FastaSet fd = read_fasta(di_path);
    if (fa.n != fd.n) die("AA/3Di fasta count mismatch");
    size_t N = fa.n;
    if (N > (size_t)INT32_MAX) die("query count exceeds .mwbin v1 limit");
    int n_words = dim >> 6;

    uint64_t *planes = (uint64_t *)calloc(N * (size_t)q_bits * (size_t)n_words, sizeof(uint64_t));
    uint32_t *counts = (uint32_t *)calloc(20000U, sizeof(uint32_t));
    uint32_t *touched = (uint32_t *)malloc(20000U * sizeof(uint32_t));
    float *z = (float *)malloc((size_t)dim * sizeof(float));
    float *z_rot = (float *)malloc((size_t)dim * sizeof(float));
    float *dn = (float *)malloc((size_t)n_dn * sizeof(float));
    int8_t *sa = (int8_t *)malloc(65536U);
    int8_t *sd = (int8_t *)malloc(65536U);
    if (!planes || !counts || !touched || !z || !z_rot || !dn || !sa || !sd) die("scratch alloc failed");

    const int nc1 = 8992;
    const int nc2 = 17584;
    const int H3 = 4096;
    const float sigma = 1.0f / sqrtf((float)dim);
    const float clip_s = (q_bits == 2) ? 2.0f : (q_bits == 4) ? 3.0f : 3.5f;
    const float limit = clip_s * sigma;
    const float inv_2lim = (float)(1 << q_bits) / (2.0f * limit);
    const int max_lv = (1 << q_bits) - 1;

    for (size_t i = 0U; i < N; ++i) {
        int La = (fa.lens[i] > 65535U) ? 65535 : (int)fa.lens[i];
        int Ld = (fd.lens[i] > 65535U) ? 65535 : (int)fd.lens[i];
        for (int k = 0; k < La; ++k) sa[k] = AA_LUT[(unsigned char)fa.seqs[i][k]];
        for (int k = 0; k < Ld; ++k) sd[k] = AA_LUT[(unsigned char)fd.seqs[i][k]];

        memset(z, 0, (size_t)dim * sizeof(float));

        /* View 1: AA */
        int nt = 0;
        for (int k = 0; k + 1 < La; ++k)
            if (sa[k] >= 0 && sa[k + 1] >= 0) add_tok(counts, touched, &nt, sa[k] * 20 + sa[k + 1]);
        for (int k = 0; k + 2 < La; ++k)
            if (sa[k] >= 0 && sa[k + 2] >= 0) add_tok(counts, touched, &nt, 400 + sa[k] * 20 + sa[k + 2]);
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
            if (sa[k] >= 0 && sd[k] >= 0) add_tok(counts, touched, &nt, sa[k] * 20 + sd[k]);
        for (int k = 0; k + 1 < Lm; ++k) {
            if (sa[k] >= 0 && sd[k] >= 0 && sd[k + 1] >= 0) {
                uint64_t key = (uint64_t)sa[k] * UINT64_C(400) + (uint64_t)sd[k] * UINT64_C(20) + (uint64_t)sd[k + 1];
                add_tok(counts, touched, &nt, 400 + (int)((key * UINT64_C(2654435761)) & (uint64_t)(H3 - 1)));
            }
        }
        accum_sparse_view(counts, touched, nt, idf + nc1 + nc2, W_sp + (size_t)(nc1 + nc2) * (size_t)dim, 0.55f, dim, z);

        /* View 4: Dense PSD lag kernels */
        memset(dn, 0, (size_t)n_dn * sizeof(float));
        int off = 0;
        /* 3Di unigram + lags 1..5 */
        int cnt_d = 0;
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
        /* AA unigram + lags 1..3 */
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
        /* Joint AA x 3Di */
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

        /* L2-normalize full dense PSD vector * 0.90 and project */
        float dn2 = 0.0f;
        for (int u = 0; u < n_dn; ++u) dn2 += dn[u] * dn[u];
        float dn_sc = (dn2 > 1e-12f) ? (0.90f / sqrtf(dn2)) : 0.0f;
        for (int u = 0; u < n_dn; ++u) {
            float v = dn[u] * dn_sc;
            const float *wrow = W_dn + (size_t)u * (size_t)dim;
            for (int d = 0; d < dim; ++d) z[d] += v * wrow[d];
        }

        /* Center, L2-normalize, orthogonal rotate */
        float zn2 = 0.0f;
        for (int d = 0; d < dim; ++d) {
            z[d] -= mu[d];
            zn2 += z[d] * z[d];
        }
        float z_inv = (zn2 > 1e-12f) ? (1.0f / sqrtf(zn2)) : 1.0f;
        for (int d = 0; d < dim; ++d) z[d] *= z_inv;

        memset(z_rot, 0, (size_t)dim * sizeof(float));
        for (int r = 0; r < dim; ++r) {
            float vr = z[r];
            const float *qrow = Q_rot + (size_t)r * (size_t)dim;
            for (int c = 0; c < dim; ++c) z_rot[c] += vr * qrow[c];
        }

        /* Quantize to q_bits planes */
        uint64_t *dst = planes + i * (size_t)q_bits * (size_t)n_words;
        for (int d = 0; d < dim; ++d) {
            float val = z_rot[d];
            if (val < -limit) val = -limit;
            if (val > limit) val = limit;
            int qv = (int)floorf((val + limit) * inv_2lim);
            if (qv < 0) qv = 0;
            if (qv > max_lv) qv = max_lv;
            int w = d >> 6;
            int bit = d & 63;
            uint64_t mask = 1ULL << bit;
            for (int p = 0; p < q_bits; ++p) {
                if ((qv >> p) & 1) dst[(size_t)p * (size_t)n_words + (size_t)w] |= mask;
            }
        }
    }

    /* Write .mwbin (1 window per query protein) */
    FILE *fo = fopen(out_path, "wb");
    if (!fo) die("cannot open out_q.mwbin");
    uint32_t ohdr[8] = {BIOW_MAGIC, 1U, (uint32_t)N, (uint32_t)N, (uint32_t)dim, (uint32_t)q_bits, 0U, 0U};
    if (fwrite(ohdr, sizeof(uint32_t), 8U, fo) != 8U) die("write mwbin hdr");
    for (size_t i = 0U; i < N; ++i) {
        if (fwrite(fa.ids[i], 1U, BIOW_ID_LEN, fo) != BIOW_ID_LEN) die("write id");
    }
    for (size_t i = 0U; i < N; ++i) {
        int32_t st = (int32_t)i;
        if (fwrite(&st, sizeof(int32_t), 1U, fo) != 1U) die("write win_start");
    }
    for (size_t i = 0U; i < N; ++i) {
        int32_t ct = 1;
        if (fwrite(&ct, sizeof(int32_t), 1U, fo) != 1U) die("write win_count");
    }
    size_t total_words = N * (size_t)q_bits * (size_t)n_words;
    if (fwrite(planes, sizeof(uint64_t), total_words, fo) != total_words) die("write planes");
    fclose(fo);

    free_fasta(&fd);
    free_fasta(&fa);
    free(sd); free(sa); free(dn); free(z_rot); free(z); free(touched); free(counts); free(planes);
    free(Q_rot); free(mu); free(W_dn); free(W_sp); free(e_di_w); free(e_aa_w); free(idf);
    return 0;
}
