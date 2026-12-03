#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE

#include "foldseek_db.h"
#include "bytefold_format.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define FSDB_IDX_IOBUF_SZ (1024U * 1024U)
#define FSDB_MAX_LOG_SKIPS 10ULL

static char *fs_strdup(const char *s) {
    size_t n = strlen(s) + 1U;
    char *p = (char *)malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}

static char *fs_join(const char *a, const char *b) {
    size_t la = strlen(a), lb = strlen(b);
    char *p = (char *)malloc(la + lb + 1U);
    if (!p) return NULL;
    memcpy(p, a, la);
    memcpy(p + la, b, lb + 1U);
    return p;
}

static int fs_check_dbtype_uncompressed(const char *base_path) {
    char *dt_path = fs_join(base_path, ".dbtype");
    if (!dt_path) return 0;

    int fd = open(dt_path, O_RDONLY);
    if (fd < 0) {
        free(dt_path);
        return 1; /* .dbtype is optional for minimal/synthetic DBs */
    }

    uint8_t buf[4];
    ssize_t r = read(fd, buf, sizeof(buf));
    close(fd);
    if (r == 4) {
        uint32_t raw = bf_get_u32_le(buf);
        /* MMseqs2/Foldseek marks compressed DBs in bit 31 (1U<<31) or extended bit 16 (1U<<16) */
        if ((raw & 0x80000000U) != 0U || ((raw >> 16) & 1U) != 0U) {
            fprintf(stderr,
                    "ERROR: Foldseek DB '%s' is compressed (%s raw=0x%08x).\n"
                    "       ByteFold direct reader requires an uncompressed Foldseek DB.\n"
                    "       Please run 'foldseek decompressdb %s <out>' first.\n",
                    base_path, dt_path, raw, base_path);
            free(dt_path);
            return 0;
        }
    }
    free(dt_path);
    return 1;
}

static void fs_stream_close(FsDataStream *s) {
    if (s->shards) {
        for (size_t i = 0; i < s->n_shards; ++i) {
            if (s->shards[i].map_base && s->shards[i].map_base != MAP_FAILED) {
                munmap(s->shards[i].map_base, s->shards[i].map_len);
            }
            if (s->shards[i].fd >= 0) {
                close(s->shards[i].fd);
            }
        }
        free(s->shards);
    }
    free(s->base_path);
    memset(s, 0, sizeof(*s));
}

static int fs_stream_add_shard(FsDataStream *s, const char *path) {
    struct stat st;
    if (stat(path, &st) != 0) {
        fprintf(stderr, "ERROR: cannot stat Foldseek data file '%s': %s\n", path, strerror(errno));
        return 0;
    }
    if (!S_ISREG(st.st_mode)) {
        fprintf(stderr, "ERROR: Foldseek data path '%s' is not a regular file\n", path);
        return 0;
    }
    if (st.st_size < 0) {
        fprintf(stderr, "ERROR: negative file size for '%s'\n", path);
        return 0;
    }
    uint64_t fsz = (uint64_t)st.st_size;
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "ERROR: cannot open Foldseek data file '%s': %s\n", path, strerror(errno));
        return 0;
    }

    uint64_t new_total = 0;
    if (!bf_add_u64(s->total_size, fsz, &new_total)) {
        close(fd);
        fprintf(stderr, "ERROR: cumulative shard size overflow for '%s'\n", s->base_path);
        return 0;
    }

    FsShard *ns = (FsShard *)realloc(s->shards, (s->n_shards + 1U) * sizeof(FsShard));
    if (!ns) {
        close(fd);
        fprintf(stderr, "ERROR: out of memory allocating shard table\n");
        return 0;
    }
    s->shards = ns;

    FsShard *sh = &s->shards[s->n_shards];
    sh->fd = fd;
    sh->start_off = s->total_size;
    sh->size = fsz;
    sh->map_base = NULL;
    sh->map_len = 0U;

    if (fsz > 0ULL && fsz <= (uint64_t)SIZE_MAX) {
        void *m = mmap(NULL, (size_t)fsz, PROT_READ, MAP_SHARED, fd, 0);
        if (m != MAP_FAILED) {
            (void)madvise(m, (size_t)fsz, MADV_SEQUENTIAL);
            sh->map_base = (uint8_t *)m;
            sh->map_len = (size_t)fsz;
        }
        /* If mmap fails, sh->map_base stays NULL and fs_stream_read falls back to pread() */
    }

    s->n_shards++;
    s->total_size = new_total;
    return 1;
}

static int fs_stream_open(FsDataStream *s, const char *base_path) {
    memset(s, 0, sizeof(*s));
    s->base_path = fs_strdup(base_path);
    if (!s->base_path) return 0;

    if (!fs_check_dbtype_uncompressed(base_path)) {
        fs_stream_close(s);
        return 0;
    }

    /* Check for numeric shard files <base>.0, <base>.1, ... first */
    size_t buf_sz = strlen(base_path) + 32U;
    char *shard_path = (char *)malloc(buf_sz);
    if (!shard_path) {
        fs_stream_close(s);
        return 0;
    }

    struct stat st_base, st_s0;
    int has_base = (stat(base_path, &st_base) == 0 && S_ISREG(st_base.st_mode));
    snprintf(shard_path, buf_sz, "%s.0", base_path);
    int has_s0 = (stat(shard_path, &st_s0) == 0 && S_ISREG(st_s0.st_mode));

    if (has_s0 && (!has_base || st_base.st_size == 0)) {
        /* Multi-shard Foldseek DB: scan .0, .1, .2, ..., .10, ... strictly in numeric order */
        for (uint32_t k = 0U; ; ++k) {
            snprintf(shard_path, buf_sz, "%s.%u", base_path, k);
            struct stat st_k;
            if (stat(shard_path, &st_k) != 0) break;
            if (!fs_stream_add_shard(s, shard_path)) {
                free(shard_path);
                fs_stream_close(s);
                return 0;
            }
        }
    } else if (has_base) {
        if (!fs_stream_add_shard(s, base_path)) {
            free(shard_path);
            fs_stream_close(s);
            return 0;
        }
    } else {
        fprintf(stderr, "ERROR: Foldseek data file not found: '%s' (nor '%s.0')\n",
                base_path, base_path);
        free(shard_path);
        fs_stream_close(s);
        return 0;
    }

    free(shard_path);
    if (s->n_shards == 0U) {
        fprintf(stderr, "ERROR: no data shards discovered for '%s'\n", base_path);
        fs_stream_close(s);
        return 0;
    }
    return 1;
}

static int fs_stream_read(const FsDataStream *s, uint64_t virt_off, uint64_t len, uint8_t *dst) {
    if (len == 0ULL) return 1;
    uint64_t end_off = 0;
    if (!bf_add_u64(virt_off, len, &end_off) || end_off > s->total_size) {
        fprintf(stderr,
                "ERROR: Foldseek offset out of bounds in '%s' (off=%llu len=%llu total=%llu)\n",
                s->base_path,
                (unsigned long long)virt_off,
                (unsigned long long)len,
                (unsigned long long)s->total_size);
        return 0;
    }

    /* Binary search shard containing virt_off */
    size_t lo = 0U, hi = s->n_shards;
    while (lo + 1U < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (s->shards[mid].start_off <= virt_off) {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    uint64_t cur_off = virt_off;
    uint64_t rem = len;
    uint8_t *out = dst;
    size_t si = lo;

    while (rem > 0ULL) {
        if (si >= s->n_shards) return 0;
        const FsShard *sh = &s->shards[si];
        if (cur_off < sh->start_off || cur_off >= sh->start_off + sh->size) {
            si++;
            continue;
        }
        uint64_t local_off = cur_off - sh->start_off;
        uint64_t avail = sh->size - local_off;
        uint64_t chunk = (rem < avail) ? rem : avail;

        if (sh->map_base) {
            memcpy(out, sh->map_base + (size_t)local_off, (size_t)chunk);
        } else {
            if (!bf_pread_all(sh->fd, out, (size_t)chunk, local_off)) {
                fprintf(stderr, "ERROR: pread failed in '%s' shard %zu at off=%llu\n",
                        s->base_path, si, (unsigned long long)local_off);
                return 0;
            }
        }
        out += (size_t)chunk;
        cur_off += chunk;
        rem -= chunk;
        si++;
    }
    return 1;
}

static void fs_idx_close(FsIndexReader *r) {
    if (r->fp) fclose(r->fp);
    free(r->io_buf);
    free(r->path);
    memset(r, 0, sizeof(*r));
}

static int fs_parse_u64_token(const char **p, uint64_t *val) {
    const char *s = *p;
    while (*s == ' ' || *s == '\t') ++s;
    if (*s < '0' || *s > '9') return 0;
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno == ERANGE || end == s) return 0;
    *val = (uint64_t)v;
    *p = end;
    return 1;
}

static int fs_idx_advance(FsIndexReader *r) {
    char line[512];
    for (;;) {
        if (!fgets(line, sizeof(line), r->fp)) {
            if (ferror(r->fp)) {
                fprintf(stderr, "ERROR: I/O error reading index '%s'\n", r->path);
                return -1;
            }
            r->has_cur = 0;
            r->eof = 1;
            return 0;
        }
        r->line_no++;
        const char *p = line;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '\0' || *p == '\n' || *p == '\r') continue;

        uint64_t id = 0, off = 0, len = 0;
        if (!fs_parse_u64_token(&p, &id) ||
            !fs_parse_u64_token(&p, &off) ||
            !fs_parse_u64_token(&p, &len)) {
            fprintf(stderr, "ERROR: malformed .index line %llu in '%s': %s\n",
                    (unsigned long long)r->line_no, r->path, line);
            return -1;
        }
        if (r->has_prev && id <= r->prev_id) {
            fprintf(stderr,
                    "ERROR: Foldseek index '%s' is not strictly monotonically increasing by numeric uint64_t ID "
                    "at line %llu (prev_id=%llu, cur_id=%llu).\n"
                    "       Please sort .index numerically by column 1 ('sort -n -k1,1') before indexing.\n",
                    r->path,
                    (unsigned long long)r->line_no,
                    (unsigned long long)r->prev_id,
                    (unsigned long long)id);
            return -1;
        }
        r->prev_id = id;
        r->has_prev = 1;
        r->cur.id = id;
        r->cur.offset = off;
        r->cur.length = len;
        r->has_cur = 1;
        return 1;
    }
}

static int fs_idx_open(FsIndexReader *r, const char *base_path) {
    memset(r, 0, sizeof(*r));
    r->path = fs_join(base_path, ".index");
    if (!r->path) return 0;
    r->fp = fopen(r->path, "rb");
    if (!r->fp) {
        fprintf(stderr, "ERROR: cannot open Foldseek index '%s': %s\n", r->path, strerror(errno));
        fs_idx_close(r);
        return 0;
    }
    r->io_buf = (char *)malloc(FSDB_IDX_IOBUF_SZ);
    if (r->io_buf) {
        setvbuf(r->fp, r->io_buf, _IOFBF, FSDB_IDX_IOBUF_SZ);
    }
    int rc = fs_idx_advance(r);
    if (rc < 0) {
        fs_idx_close(r);
        return 0;
    }
    return 1;
}

static int fs_idx_rewind(FsIndexReader *r) {
    if (fseeko(r->fp, (off_t)0, SEEK_SET) != 0) {
        fprintf(stderr, "ERROR: fseeko rewind failed on '%s': %s\n", r->path, strerror(errno));
        return 0;
    }
    r->line_no = 0ULL;
    r->prev_id = 0ULL;
    r->has_prev = 0;
    r->has_cur = 0;
    r->eof = 0;
    return (fs_idx_advance(r) >= 0) ? 1 : 0;
}

int fsdb_open(FsDbReader *db, const char *prefix) {
    memset(db, 0, sizeof(*db));
    db->prefix = fs_strdup(prefix);
    char *ss_base = fs_join(prefix, "_ss");
    char *h_base  = fs_join(prefix, "_h");
    if (!db->prefix || !ss_base || !h_base) {
        free(ss_base);
        free(h_base);
        fsdb_close(db);
        return 0;
    }

    int ok = fs_stream_open(&db->aa_data, prefix)
          && fs_stream_open(&db->ss_data, ss_base)
          && fs_stream_open(&db->h_data,  h_base)
          && fs_idx_open(&db->aa_idx, prefix)
          && fs_idx_open(&db->ss_idx, ss_base)
          && fs_idx_open(&db->h_idx,  h_base);

    free(ss_base);
    free(h_base);
    if (!ok) {
        fsdb_close(db);
        return 0;
    }
    return 1;
}

/* Advance all three index streams until they agree on numeric uint64_t ID.
 * Returns 1 if aligned triple ready, 0 on EOF, -1 on fatal error. */
static int fsdb_sync_next_triple(FsDbReader *db, uint64_t *skipped_missing_ctr) {
    while (db->aa_idx.has_cur && db->ss_idx.has_cur && db->h_idx.has_cur) {
        uint64_t ia = db->aa_idx.cur.id;
        uint64_t is = db->ss_idx.cur.id;
        uint64_t ih = db->h_idx.cur.id;
        if (ia == is && is == ih) {
            return 1;
        }
        uint64_t target = ia;
        if (is > target) target = is;
        if (ih > target) target = ih;

        if (ia < target) {
            if (skipped_missing_ctr) (*skipped_missing_ctr)++;
            if (fs_idx_advance(&db->aa_idx) < 0) return -1;
        }
        if (is < target) {
            if (skipped_missing_ctr) (*skipped_missing_ctr)++;
            if (fs_idx_advance(&db->ss_idx) < 0) return -1;
        }
        if (ih < target) {
            if (skipped_missing_ctr) (*skipped_missing_ctr)++;
            if (fs_idx_advance(&db->h_idx) < 0) return -1;
        }
    }
    /* Drain remaining tail entries of non-EOF indexes so monotonic check runs over ENTIRE file */
    while (db->aa_idx.has_cur) {
        if (skipped_missing_ctr) (*skipped_missing_ctr)++;
        if (fs_idx_advance(&db->aa_idx) < 0) return -1;
    }
    while (db->ss_idx.has_cur) {
        if (skipped_missing_ctr) (*skipped_missing_ctr)++;
        if (fs_idx_advance(&db->ss_idx) < 0) return -1;
    }
    while (db->h_idx.has_cur) {
        if (skipped_missing_ctr) (*skipped_missing_ctr)++;
        if (fs_idx_advance(&db->h_idx) < 0) return -1;
    }
    return 0;
}

int fsdb_count_aligned(FsDbReader *db, uint64_t *n_max_out, uint64_t *n_missing_out) {
    if (!fs_idx_rewind(&db->aa_idx) ||
        !fs_idx_rewind(&db->ss_idx) ||
        !fs_idx_rewind(&db->h_idx)) {
        return 0;
    }

    uint64_t n_aligned = 0ULL;
    uint64_t n_missing = 0ULL;

    for (;;) {
        int rc = fsdb_sync_next_triple(db, &n_missing);
        if (rc < 0) return 0;
        if (rc == 0) break;

        if (db->aa_idx.cur.length > 0ULL && db->ss_idx.cur.length > 0ULL) {
            n_aligned++;
        }
        if (fs_idx_advance(&db->aa_idx) < 0 ||
            fs_idx_advance(&db->ss_idx) < 0 ||
            fs_idx_advance(&db->h_idx) < 0) {
            return 0;
        }
    }

    if (!fs_idx_rewind(&db->aa_idx) ||
        !fs_idx_rewind(&db->ss_idx) ||
        !fs_idx_rewind(&db->h_idx)) {
        return 0;
    }

    db->n_aligned_emitted = 0ULL;
    db->n_skipped_missing = 0ULL;
    db->n_skipped_mismatch = 0ULL;

    *n_max_out = n_aligned;
    if (n_missing_out) *n_missing_out = n_missing;
    return 1;
}

static int fs_looks_compressed_payload(const uint8_t *buf, size_t len) {
    if (len >= 4U && buf[0] == 0x28U && buf[1] == 0xB5U && buf[2] == 0x2FU && buf[3] == 0xFDU) {
        return 1; /* ZSTD magic */
    }
    if (len >= 2U && buf[0] == 0x1FU && buf[1] == 0x8BU) {
        return 1; /* GZIP magic */
    }
    size_t probe = (len < 64U) ? len : 64U;
    for (size_t i = 0; i < probe; ++i) {
        uint8_t c = buf[i];
        if (c == 0U) break;
        if (c >= 0x80U || (c < 0x20U && c != '\n' && c != '\r' && c != '\t')) {
            return 1;
        }
    }
    return 0;
}

static size_t fs_strip_seq_tail(char *buf, size_t len) {
    while (len > 0U && (buf[len - 1U] == '\0' || buf[len - 1U] == '\n' ||
                        buf[len - 1U] == '\r' || buf[len - 1U] == ' ' || buf[len - 1U] == '\t')) {
        len--;
    }
    buf[len] = '\0';
    return len;
}

static size_t fs_extract_accession(const uint8_t *raw, size_t raw_len, char **acc_out, char id32_out[32]) {
    size_t start = 0U;
    size_t end = raw_len;
    while (end > 0U && (raw[end - 1U] == 0U || raw[end - 1U] == '\n' || raw[end - 1U] == '\r')) {
        end--;
    }
    while (start < end && (raw[start] == '>' || raw[start] == ' ' || raw[start] == '\t')) {
        start++;
    }
    size_t tok_end = start;
    while (tok_end < end && raw[tok_end] != ' ' && raw[tok_end] != '\t' &&
           raw[tok_end] != '\r' && raw[tok_end] != '\n' && raw[tok_end] != 0U) {
        tok_end++;
    }
    size_t tok_len = tok_end - start;
    char *acc = (char *)malloc(tok_len + 1U);
    if (!acc) return (size_t)-1;
    if (tok_len > 0U) memcpy(acc, raw + start, tok_len);
    acc[tok_len] = '\0';

    memset(id32_out, 0, 32U);
    size_t copy32 = (tok_len < 31U) ? tok_len : 31U;
    if (copy32 > 0U) memcpy(id32_out, acc, copy32);
    id32_out[copy32] = '\0';

    *acc_out = acc;
    return tok_len;
}

int fsdb_next_record(
    FsDbReader *db,
    char id32_out[32],
    char **acc_out,
    size_t *acc_len_out,
    char **aa_out,
    size_t *aa_len_out,
    char **ss_out,
    size_t *ss_len_out) {
    for (;;) {
        int rc = fsdb_sync_next_triple(db, &db->n_skipped_missing);
        if (rc <= 0) return rc;

        FsIndexEntry ea = db->aa_idx.cur;
        FsIndexEntry es = db->ss_idx.cur;
        FsIndexEntry eh = db->h_idx.cur;

        if (fs_idx_advance(&db->aa_idx) < 0 ||
            fs_idx_advance(&db->ss_idx) < 0 ||
            fs_idx_advance(&db->h_idx) < 0) {
            return -1;
        }

        if (ea.length == 0ULL || es.length == 0ULL) {
            db->n_skipped_mismatch++;
            if (db->n_skipped_mismatch <= FSDB_MAX_LOG_SKIPS) {
                fprintf(stderr,
                        "[foldseek_db] WARN: skipping id=%llu (empty AA or 3Di record)\n",
                        (unsigned long long)ea.id);
            }
            continue;
        }
        if (ea.length > (uint64_t)(SIZE_MAX - 1U) ||
            es.length > (uint64_t)(SIZE_MAX - 1U) ||
            eh.length > (uint64_t)(SIZE_MAX - 1U)) {
            fprintf(stderr, "ERROR: absurd Foldseek record length at id=%llu\n",
                    (unsigned long long)ea.id);
            return -1;
        }

        char *aa_buf = (char *)malloc((size_t)ea.length + 1U);
        char *ss_buf = (char *)malloc((size_t)es.length + 1U);
        uint8_t *h_buf = (uint8_t *)malloc((size_t)eh.length + 1U);
        if (!aa_buf || !ss_buf || !h_buf) {
            free(aa_buf);
            free(ss_buf);
            free(h_buf);
            fprintf(stderr, "ERROR: OOM reading Foldseek record id=%llu\n",
                    (unsigned long long)ea.id);
            return -1;
        }

        int ok = fs_stream_read(&db->aa_data, ea.offset, ea.length, (uint8_t *)aa_buf)
              && fs_stream_read(&db->ss_data, es.offset, es.length, (uint8_t *)ss_buf)
              && fs_stream_read(&db->h_data,  eh.offset, eh.length, h_buf);
        if (!ok) {
            free(aa_buf);
            free(ss_buf);
            free(h_buf);
            return -1;
        }
        aa_buf[ea.length] = '\0';
        ss_buf[es.length] = '\0';
        h_buf[eh.length] = 0U;

        if (!db->checked_payload_ascii) {
            if (fs_looks_compressed_payload((const uint8_t *)aa_buf, (size_t)ea.length) ||
                fs_looks_compressed_payload((const uint8_t *)ss_buf, (size_t)es.length)) {
                fprintf(stderr,
                        "ERROR: Foldseek DB '%s' payload at id=%llu appears compressed or binary.\n"
                        "       Please run 'foldseek decompressdb' before encoding.\n",
                        db->prefix, (unsigned long long)ea.id);
                free(aa_buf);
                free(ss_buf);
                free(h_buf);
                return -1;
            }
            db->checked_payload_ascii = 1;
        }

        size_t la = fs_strip_seq_tail(aa_buf, (size_t)ea.length);
        size_t ls = fs_strip_seq_tail(ss_buf, (size_t)es.length);
        if (la == 0U || ls == 0U || la != ls) {
            db->n_skipped_mismatch++;
            if (db->n_skipped_mismatch <= FSDB_MAX_LOG_SKIPS) {
                fprintf(stderr,
                        "[foldseek_db] WARN: skipping id=%llu due to AA/3Di length mismatch (la=%zu, ls=%zu)\n",
                        (unsigned long long)ea.id, la, ls);
            }
            free(aa_buf);
            free(ss_buf);
            free(h_buf);
            continue;
        }

        char *acc = NULL;
        size_t acc_len = fs_extract_accession(h_buf, (size_t)eh.length, &acc, id32_out);
        free(h_buf);
        if (acc_len == (size_t)-1) {
            free(aa_buf);
            free(ss_buf);
            fprintf(stderr, "ERROR: OOM extracting accession at id=%llu\n",
                    (unsigned long long)ea.id);
            return -1;
        }
        if (acc_len == 0U) {
            /* Fallback to numeric internal ID if header is empty */
            free(acc);
            char tmp[32];
            int n = snprintf(tmp, sizeof(tmp), "%llu", (unsigned long long)ea.id);
            acc_len = (n > 0) ? (size_t)n : 0U;
            acc = fs_strdup(tmp);
            memset(id32_out, 0, 32U);
            if (acc_len > 0U) memcpy(id32_out, tmp, (acc_len < 31U) ? acc_len : 31U);
        }

        *acc_out = acc;
        *acc_len_out = acc_len;
        *aa_out = aa_buf;
        *aa_len_out = la;
        *ss_out = ss_buf;
        *ss_len_out = ls;
        db->n_aligned_emitted++;
        return 1;
    }
}

void fsdb_close(FsDbReader *db) {
    fs_idx_close(&db->aa_idx);
    fs_idx_close(&db->ss_idx);
    fs_idx_close(&db->h_idx);
    fs_stream_close(&db->aa_data);
    fs_stream_close(&db->ss_data);
    fs_stream_close(&db->h_data);
    free(db->prefix);
    memset(db, 0, sizeof(*db));
}
