#ifndef BYTEFOLD_FORMAT_H
#define BYTEFOLD_FORMAT_H

#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/*
 * Canonical binary format helpers for ByteFold (64-bit clean, endian-explicit).
 *
 * 1. .cbin (BIOC_MAGIC = 0x42494F43 "BIOC"):
 *    - v1 (legacy, 32-byte header): 8 x uint32_t
 *        [0]=magic, [1]=1, [2]=n_items, [3]=dim, [4]=n_bits, [5]=has_bias, [6..7]=0
 *    - v2 (64-bit streaming-safe, 128-byte header, explicit little-endian):
 *        [0..3]   uint32_t magic
 *        [4..7]   uint32_t version (= 2)
 *        [8..11]  uint32_t dim (multiple of 64)
 *        [12..15] uint32_t n_bits (2 or 4)
 *        [16..19] uint32_t has_bias (0 or 1)
 *        [20..23] uint32_t id_len (32)
 *        [24..31] uint64_t n_items            (actual valid records written)
 *        [32..39] uint64_t capacity_items     (reserved upper bound N_max)
 *        [40..47] uint64_t total_bytes        (total file length in bytes)
 *        [48..55] uint64_t ids_offset         (128)
 *        [56..63] uint64_t bias_offset        (0 if !has_bias, else 8-byte aligned)
 *        [64..71] uint64_t planes_offset      (64-byte aligned)
 *        [72..79] uint64_t plane_stride_bytes (64-byte aligned stride per bit-plane)
 *        [80..127] reserved (zeroed)
 *
 *      NOTE: n_items and plane_stride_bytes are explicitly decoupled so streaming
 *      pwrite() encoders can reserve capacity_items upfront and backfill actual
 *      n_items at finalization when malformed entries are skipped, with zero
 *      plane misalignment and zero file copy.
 *
 * 2. .idmap (BFID_MAGIC = 0x42464944 "BFID", v1, 64-byte explicit LE header):
 *        [0..3]   uint32_t magic
 *        [4..7]   uint32_t version (= 1)
 *        [8..15]  uint64_t n_records
 *        [16..23] uint64_t capacity_records
 *        [24..31] uint64_t offsets_offset (= 64)
 *        [32..39] uint64_t strings_offset (= 64 + (capacity_records + 1) * 8)
 *        [40..47] uint64_t strings_bytes
 *        [48..63] reserved (zeroed)
 *      Body:
 *        - uint64_t offsets[n_records + 1] at offsets_offset
 *        - packed NUL-terminated accession strings at strings_offset
 */

#define BF_BENC_MAGIC      0x42454E43U
#define BF_BIOC_MAGIC      0x42494F43U
#define BF_IDMAP_MAGIC     0x42464944U

#define BF_CBIN_V1         1U
#define BF_CBIN_V2         2U
#define BF_CBIN_V1_HDR_SZ  32U
#define BF_CBIN_V2_HDR_SZ  128U
#define BF_CBIN_ID_LEN     32U

#define BF_IDMAP_V1        1U
#define BF_IDMAP_HDR_SZ    64U

typedef struct {
    uint32_t version;
    uint32_t dim;
    uint32_t n_bits;
    uint32_t has_bias;
    uint32_t id_len;
    uint64_t n_items;
    uint64_t capacity_items;
    uint64_t total_bytes;
    uint64_t ids_offset;
    uint64_t bias_offset;
    uint64_t planes_offset;
    uint64_t plane_stride_bytes;
} BfCbinHeader;

typedef struct {
    uint32_t version;
    uint64_t n_records;
    uint64_t capacity_records;
    uint64_t offsets_offset;
    uint64_t strings_offset;
    uint64_t strings_bytes;
} BfIdmapHeader;

static inline uint32_t bf_get_u32_le(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static inline uint64_t bf_get_u64_le(const uint8_t *p) {
    return (uint64_t)p[0]
         | ((uint64_t)p[1] << 8)
         | ((uint64_t)p[2] << 16)
         | ((uint64_t)p[3] << 24)
         | ((uint64_t)p[4] << 32)
         | ((uint64_t)p[5] << 40)
         | ((uint64_t)p[6] << 48)
         | ((uint64_t)p[7] << 56);
}

static inline void bf_put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
    p[2] = (uint8_t)((v >> 16) & 0xFFU);
    p[3] = (uint8_t)((v >> 24) & 0xFFU);
}

static inline void bf_put_u64_le(uint8_t *p, uint64_t v) {
    p[0] = (uint8_t)(v & 0xFFULL);
    p[1] = (uint8_t)((v >> 8) & 0xFFULL);
    p[2] = (uint8_t)((v >> 16) & 0xFFULL);
    p[3] = (uint8_t)((v >> 24) & 0xFFULL);
    p[4] = (uint8_t)((v >> 32) & 0xFFULL);
    p[5] = (uint8_t)((v >> 40) & 0xFFULL);
    p[6] = (uint8_t)((v >> 48) & 0xFFULL);
    p[7] = (uint8_t)((v >> 56) & 0xFFULL);
}

static inline int bf_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0ULL && b > UINT64_MAX / a) return 0;
    *out = a * b;
    return 1;
}

static inline int bf_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return 0;
    *out = a + b;
    return 1;
}

static inline int bf_align_up_u64(uint64_t v, uint64_t align, uint64_t *out) {
    uint64_t rem = v % align;
    if (rem == 0ULL) {
        *out = v;
        return 1;
    }
    return bf_add_u64(v, align - rem, out);
}

static inline int bf_pread_all(int fd, void *buf, size_t len, uint64_t offset) {
    uint8_t *dst = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, dst + done, len - done, (off_t)(offset + (uint64_t)done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (r == 0) return 0;
        done += (size_t)r;
    }
    return 1;
}

static inline int bf_pwrite_all(int fd, const void *buf, size_t len, uint64_t offset) {
    const uint8_t *src = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t w = pwrite(fd, src + done, len - done, (off_t)(offset + (uint64_t)done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (w == 0) return 0;
        done += (size_t)w;
    }
    return 1;
}

static inline void bf_encode_cbin_v2_header(const BfCbinHeader *h, uint8_t out[BF_CBIN_V2_HDR_SZ]) {
    memset(out, 0, BF_CBIN_V2_HDR_SZ);
    bf_put_u32_le(out + 0,  BF_BIOC_MAGIC);
    bf_put_u32_le(out + 4,  BF_CBIN_V2);
    bf_put_u32_le(out + 8,  h->dim);
    bf_put_u32_le(out + 12, h->n_bits);
    bf_put_u32_le(out + 16, h->has_bias);
    bf_put_u32_le(out + 20, h->id_len);
    bf_put_u64_le(out + 24, h->n_items);
    bf_put_u64_le(out + 32, h->capacity_items);
    bf_put_u64_le(out + 40, h->total_bytes);
    bf_put_u64_le(out + 48, h->ids_offset);
    bf_put_u64_le(out + 56, h->bias_offset);
    bf_put_u64_le(out + 64, h->planes_offset);
    bf_put_u64_le(out + 72, h->plane_stride_bytes);
}

static inline int bf_compute_cbin_v2_layout(
    uint64_t capacity_items,
    uint32_t dim,
    uint32_t n_bits,
    uint32_t has_bias,
    BfCbinHeader *h) {
    if (dim == 0U || (dim & 63U) != 0U || (n_bits != 2U && n_bits != 4U)) return 0;
    uint64_t n_words = (uint64_t)(dim >> 6);
    uint64_t ids_bytes = 0, bias_bytes = 0, raw_plane_bytes = 0;
    uint64_t ids_end = 0, bias_off = 0, bias_end = 0, planes_off = 0;
    uint64_t stride_bytes = 0, all_planes_bytes = 0, total_bytes = 0;

    if (!bf_mul_u64(capacity_items, (uint64_t)BF_CBIN_ID_LEN, &ids_bytes)) return 0;
    if (!bf_add_u64((uint64_t)BF_CBIN_V2_HDR_SZ, ids_bytes, &ids_end)) return 0;

    if (has_bias) {
        if (!bf_align_up_u64(ids_end, 8ULL, &bias_off)) return 0;
        if (!bf_mul_u64(capacity_items, 4ULL, &bias_bytes)) return 0;
        if (!bf_add_u64(bias_off, bias_bytes, &bias_end)) return 0;
    } else {
        bias_off = 0ULL;
        bias_end = ids_end;
    }

    if (!bf_align_up_u64(bias_end, 64ULL, &planes_off)) return 0;
    if (!bf_mul_u64(capacity_items, n_words, &raw_plane_bytes)) return 0;
    if (!bf_mul_u64(raw_plane_bytes, 8ULL, &raw_plane_bytes)) return 0;
    if (!bf_align_up_u64(raw_plane_bytes, 64ULL, &stride_bytes)) return 0;
    if (!bf_mul_u64(stride_bytes, (uint64_t)n_bits, &all_planes_bytes)) return 0;
    if (!bf_add_u64(planes_off, all_planes_bytes, &total_bytes)) return 0;

    h->version = BF_CBIN_V2;
    h->dim = dim;
    h->n_bits = n_bits;
    h->has_bias = has_bias ? 1U : 0U;
    h->id_len = BF_CBIN_ID_LEN;
    h->n_items = 0ULL;
    h->capacity_items = capacity_items;
    h->total_bytes = total_bytes;
    h->ids_offset = (uint64_t)BF_CBIN_V2_HDR_SZ;
    h->bias_offset = bias_off;
    h->planes_offset = planes_off;
    h->plane_stride_bytes = stride_bytes;
    return 1;
}

static inline int bf_parse_cbin_header(
    const uint8_t *buf,
    uint64_t file_size,
    BfCbinHeader *out,
    char *err,
    size_t err_sz) {
    if (file_size < (uint64_t)BF_CBIN_V1_HDR_SZ) {
        snprintf(err, err_sz, "file too small for .cbin header (%llu bytes)",
                 (unsigned long long)file_size);
        return 0;
    }
    uint32_t magic = bf_get_u32_le(buf + 0);
    uint32_t ver   = bf_get_u32_le(buf + 4);
    if (magic != BF_BIOC_MAGIC) {
        snprintf(err, err_sz, "invalid .cbin magic 0x%08x (expected 0x%08x)",
                 magic, BF_BIOC_MAGIC);
        return 0;
    }

    if (ver == BF_CBIN_V1) {
        uint64_t n_items  = (uint64_t)bf_get_u32_le(buf + 8);
        uint32_t dim      = bf_get_u32_le(buf + 12);
        uint32_t n_bits   = bf_get_u32_le(buf + 16);
        uint32_t has_bias = bf_get_u32_le(buf + 20);
        if (n_items == 0ULL || dim == 0U || (dim & 63U) != 0U || (n_bits != 2U && n_bits != 4U)) {
            snprintf(err, err_sz, "invalid .cbin v1 dims/bits (n=%llu dim=%u bits=%u)",
                     (unsigned long long)n_items, dim, n_bits);
            return 0;
        }
        uint64_t n_words = (uint64_t)(dim >> 6);
        uint64_t ids_bytes = 0, bias_bytes = 0, plane_bytes = 0;
        uint64_t bias_off = 0, planes_off = 0, all_planes = 0, expected_sz = 0;
        if (!bf_mul_u64(n_items, (uint64_t)BF_CBIN_ID_LEN, &ids_bytes) ||
            !bf_add_u64((uint64_t)BF_CBIN_V1_HDR_SZ, ids_bytes, &bias_off)) {
            snprintf(err, err_sz, "overflow computing .cbin v1 offsets");
            return 0;
        }
        if (has_bias) {
            if (!bf_mul_u64(n_items, 4ULL, &bias_bytes) ||
                !bf_add_u64(bias_off, bias_bytes, &planes_off)) {
                snprintf(err, err_sz, "overflow computing .cbin v1 bias offset");
                return 0;
            }
        } else {
            planes_off = bias_off;
            bias_off = 0ULL;
        }
        if (!bf_mul_u64(n_items, n_words, &plane_bytes) ||
            !bf_mul_u64(plane_bytes, 8ULL, &plane_bytes) ||
            !bf_mul_u64(plane_bytes, (uint64_t)n_bits, &all_planes) ||
            !bf_add_u64(planes_off, all_planes, &expected_sz)) {
            snprintf(err, err_sz, "overflow computing .cbin v1 plane size");
            return 0;
        }
        if (file_size < expected_sz) {
            snprintf(err, err_sz, "truncated .cbin v1 file (got %llu, need %llu bytes)",
                     (unsigned long long)file_size, (unsigned long long)expected_sz);
            return 0;
        }
        out->version = BF_CBIN_V1;
        out->dim = dim;
        out->n_bits = n_bits;
        out->has_bias = has_bias ? 1U : 0U;
        out->id_len = BF_CBIN_ID_LEN;
        out->n_items = n_items;
        out->capacity_items = n_items;
        out->total_bytes = expected_sz;
        out->ids_offset = (uint64_t)BF_CBIN_V1_HDR_SZ;
        out->bias_offset = bias_off;
        out->planes_offset = planes_off;
        out->plane_stride_bytes = plane_bytes;
        return 1;
    }

    if (ver == BF_CBIN_V2) {
        if (file_size < (uint64_t)BF_CBIN_V2_HDR_SZ) {
            snprintf(err, err_sz, "truncated .cbin v2 header (%llu bytes)",
                     (unsigned long long)file_size);
            return 0;
        }
        out->version            = BF_CBIN_V2;
        out->dim                = bf_get_u32_le(buf + 8);
        out->n_bits             = bf_get_u32_le(buf + 12);
        out->has_bias           = bf_get_u32_le(buf + 16);
        out->id_len             = bf_get_u32_le(buf + 20);
        out->n_items            = bf_get_u64_le(buf + 24);
        out->capacity_items     = bf_get_u64_le(buf + 32);
        out->total_bytes        = bf_get_u64_le(buf + 40);
        out->ids_offset         = bf_get_u64_le(buf + 48);
        out->bias_offset        = bf_get_u64_le(buf + 56);
        out->planes_offset      = bf_get_u64_le(buf + 64);
        out->plane_stride_bytes = bf_get_u64_le(buf + 72);

        if (out->n_items == 0ULL || out->n_items > out->capacity_items ||
            out->dim == 0U || (out->dim & 63U) != 0U ||
            (out->n_bits != 2U && out->n_bits != 4U) ||
            out->id_len != BF_CBIN_ID_LEN) {
            snprintf(err, err_sz,
                     "invalid .cbin v2 metadata (n=%llu cap=%llu dim=%u bits=%u id_len=%u)",
                     (unsigned long long)out->n_items,
                     (unsigned long long)out->capacity_items,
                     out->dim, out->n_bits, out->id_len);
            return 0;
        }
        uint64_t n_words = (uint64_t)(out->dim >> 6);
        uint64_t min_ids = 0, ids_end = 0, min_bias = 0, bias_end = 0;
        uint64_t min_plane = 0, all_planes = 0, planes_end = 0;
        if (!bf_mul_u64(out->n_items, (uint64_t)out->id_len, &min_ids) ||
            !bf_add_u64(out->ids_offset, min_ids, &ids_end) ||
            ids_end > file_size) {
            snprintf(err, err_sz, ".cbin v2 ids section exceeds file size");
            return 0;
        }
        if (out->has_bias) {
            if (!bf_mul_u64(out->n_items, 4ULL, &min_bias) ||
                !bf_add_u64(out->bias_offset, min_bias, &bias_end) ||
                bias_end > file_size) {
                snprintf(err, err_sz, ".cbin v2 bias section exceeds file size");
                return 0;
            }
        }
        if (!bf_mul_u64(out->n_items, n_words, &min_plane) ||
            !bf_mul_u64(min_plane, 8ULL, &min_plane) ||
            out->plane_stride_bytes < min_plane ||
            (out->plane_stride_bytes & 7ULL) != 0ULL ||
            (out->planes_offset & 7ULL) != 0ULL ||
            !bf_mul_u64(out->plane_stride_bytes, (uint64_t)out->n_bits, &all_planes) ||
            !bf_add_u64(out->planes_offset, all_planes, &planes_end) ||
            planes_end > file_size) {
            snprintf(err, err_sz, ".cbin v2 plane layout invalid or exceeds file size");
            return 0;
        }
        return 1;
    }

    snprintf(err, err_sz, "unsupported .cbin version %u (supported versions: 1, 2)", ver);
    return 0;
}

static inline void bf_encode_idmap_header(const BfIdmapHeader *h, uint8_t out[BF_IDMAP_HDR_SZ]) {
    memset(out, 0, BF_IDMAP_HDR_SZ);
    bf_put_u32_le(out + 0,  BF_IDMAP_MAGIC);
    bf_put_u32_le(out + 4,  BF_IDMAP_V1);
    bf_put_u64_le(out + 8,  h->n_records);
    bf_put_u64_le(out + 16, h->capacity_records);
    bf_put_u64_le(out + 24, h->offsets_offset);
    bf_put_u64_le(out + 32, h->strings_offset);
    bf_put_u64_le(out + 40, h->strings_bytes);
}

static inline int bf_parse_idmap_header(
    const uint8_t *buf,
    uint64_t file_size,
    BfIdmapHeader *out,
    char *err,
    size_t err_sz) {
    if (file_size < (uint64_t)BF_IDMAP_HDR_SZ) {
        snprintf(err, err_sz, "file too small for .idmap header");
        return 0;
    }
    uint32_t magic = bf_get_u32_le(buf + 0);
    uint32_t ver   = bf_get_u32_le(buf + 4);
    if (magic != BF_IDMAP_MAGIC) {
        snprintf(err, err_sz, "invalid .idmap magic 0x%08x", magic);
        return 0;
    }
    if (ver != BF_IDMAP_V1) {
        snprintf(err, err_sz, "unsupported .idmap version %u (supported: 1)", ver);
        return 0;
    }
    out->version          = ver;
    out->n_records        = bf_get_u64_le(buf + 8);
    out->capacity_records = bf_get_u64_le(buf + 16);
    out->offsets_offset   = bf_get_u64_le(buf + 24);
    out->strings_offset   = bf_get_u64_le(buf + 32);
    out->strings_bytes    = bf_get_u64_le(buf + 40);
    uint64_t off_bytes = 0, off_end = 0, str_end = 0;
    if (out->n_records > out->capacity_records ||
        !bf_mul_u64(out->n_records + 1ULL, 8ULL, &off_bytes) ||
        !bf_add_u64(out->offsets_offset, off_bytes, &off_end) ||
        off_end > out->strings_offset ||
        !bf_add_u64(out->strings_offset, out->strings_bytes, &str_end) ||
        str_end > file_size) {
        snprintf(err, err_sz, "corrupt or truncated .idmap bounds");
        return 0;
    }
    return 1;
}

#endif /* BYTEFOLD_FORMAT_H */
