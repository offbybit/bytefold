#ifndef FOLDSEEK_DB_H
#define FOLDSEEK_DB_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/*
 * Direct streaming reader for uncompressed Foldseek/MMseqs2 binary databases:
 *   <prefix>     + <prefix>.index     [+ <prefix>.dbtype]     (AA sequences)
 *   <prefix>_ss  + <prefix>_ss.index  [+ <prefix>_ss.dbtype]  (3Di sequences)
 *   <prefix>_h   + <prefix>_h.index   [+ <prefix>_h.dbtype]   (Headers)
 *
 * Features:
 *   - 64-bit byte offsets via strtoull + off_t/size_t (safe far past 4 GB / 214M)
 *   - Independent numeric multi-shard tables (.0, .1, ..., .10, ...) per stream
 *   - Streaming 3-way sorted merge-join over .index files (~3 MB RAM even at 214M)
 *   - Strict monotonic uint64_t ID check on every .index (aborts on unsorted input)
 *   - .dbtype compression bit & payload binary guard (aborts with decompressdb hint)
 *   - Read-only mmap + MADV_SEQUENTIAL with transparent pread fallback
 */

typedef struct {
    int fd;
    uint64_t start_off;
    uint64_t size;
    uint8_t *map_base;
    size_t map_len;
} FsShard;

typedef struct {
    char *base_path;
    FsShard *shards;
    size_t n_shards;
    uint64_t total_size;
} FsDataStream;

typedef struct {
    uint64_t id;
    uint64_t offset;
    uint64_t length;
} FsIndexEntry;

typedef struct {
    char *path;
    FILE *fp;
    char *io_buf;
    uint64_t line_no;
    uint64_t prev_id;
    int has_prev;
    int has_cur;
    int eof;
    FsIndexEntry cur;
} FsIndexReader;

typedef struct {
    char *prefix;
    FsDataStream aa_data;
    FsDataStream ss_data;
    FsDataStream h_data;
    FsIndexReader aa_idx;
    FsIndexReader ss_idx;
    FsIndexReader h_idx;
    uint64_t n_aligned_emitted;
    uint64_t n_skipped_missing;
    uint64_t n_skipped_mismatch;
    int checked_payload_ascii;
} FsDbReader;

/* Open Foldseek DB streams & check .dbtype compression + shard layout.
 * Returns 1 on success, 0 on error (prints clear message to stderr). */
int fsdb_open(FsDbReader *db, const char *prefix);

/* Pass 1: Stream all three .index files in 3-way merge-join, validating strict
 * monotonic uint64_t IDs, and return upper-bound aligned count N_max.
 * Automatically rewinds the three .index files for Pass 2 reading.
 * Returns 1 on success, 0 on error. */
int fsdb_count_aligned(FsDbReader *db, uint64_t *n_max_out, uint64_t *n_missing_out);

/* Pass 2: Read next valid aligned record (AA, 3Di, header accession).
 * Allocates heap buffers for *aa_out, *ss_out, *acc_out (caller must free()).
 * Fills id32_out[32] (NUL-padded, max 31 chars + NUL).
 * Returns:
 *   1  = record read successfully
 *   0  = clean EOF
 *  -1  = fatal I/O or format error (message printed to stderr)
 */
int fsdb_next_record(
    FsDbReader *db,
    char id32_out[32],
    char **acc_out,
    size_t *acc_len_out,
    char **aa_out,
    size_t *aa_len_out,
    char **ss_out,
    size_t *ss_len_out);

void fsdb_close(FsDbReader *db);

#endif /* FOLDSEEK_DB_H */
