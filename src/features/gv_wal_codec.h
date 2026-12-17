/**
 * @file gv_wal_codec.h
 * @brief Internal write-ahead-log record codec shared by the graph layers.
 *
 * Record framing (little-endian): legacy frames are [u8 op][u32 payload_len][payload];
 * current frames set bit 0x80 on the op byte and carry a CRC-32 of header and payload:
 * [u8 op|0x80][u32 payload_len][u32 crc][payload]. Op GV_WAL_OP_TXN wraps a group of
 * legacy-framed records that replay atomically.
 * Strings are u32 length + raw bytes. The encoder grows its buffer on demand,
 * so records carrying large payloads (e.g. entity embeddings) are fine.
 *
 * Not part of the public API.
 */
#ifndef GIGAVECTOR_FEATURES_GV_WAL_CODEC_H
#define GIGAVECTOR_FEATURES_GV_WAL_CODEC_H

#include <stdint.h>
#include <string.h>
#include <stdio.h>
#ifndef _WIN32
#include <unistd.h>
#include <sys/types.h>
#else
#include <io.h>
#endif
#include "core/memory.h"
#include "core/utils.h"

#define GV_WAL_FRAME_CRC 0x80u
#define GV_WAL_OP_TXN    0x7Fu
#define GV_WAL_CRC_HDR   9u

typedef struct GV_WalBuf {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
    int      overflow;
} GV_WalBuf;

static inline void gv_wal_init(GV_WalBuf *b)
{
    b->buf = NULL;
    b->len = 0;
    b->cap = 0;
    b->overflow = 0;
}

static inline void gv_wal_free(GV_WalBuf *b)
{
    gv_free(b->buf);
    b->buf = NULL;
    b->len = 0;
    b->cap = 0;
}

/* Returns 0 and flags the record unloggable if allocation fails. */
static inline int gv_wal_reserve(GV_WalBuf *b, size_t n)
{
    if (b->overflow) return 0;
    if (b->len + n <= b->cap) return 1;
    size_t nc = b->cap ? b->cap : 256;
    while (nc < b->len + n) nc *= 2;
    uint8_t *nb = (uint8_t *)gv_realloc(b->buf, nc);
    if (!nb) {
        b->overflow = 1;
        return 0;
    }
    b->buf = nb;
    b->cap = nc;
    return 1;
}

static inline void gv_wal_put_u8(GV_WalBuf *b, uint8_t v)
{
    if (!gv_wal_reserve(b, 1)) return;
    b->buf[b->len++] = v;
}

static inline void gv_wal_put_u32(GV_WalBuf *b, uint32_t v)
{
    if (!gv_wal_reserve(b, 4)) return;
    for (int i = 0; i < 4; i++) b->buf[b->len++] = (uint8_t)(v >> (8 * i));
}

static inline void gv_wal_put_u64(GV_WalBuf *b, uint64_t v)
{
    if (!gv_wal_reserve(b, 8)) return;
    for (int i = 0; i < 8; i++) b->buf[b->len++] = (uint8_t)(v >> (8 * i));
}

static inline void gv_wal_put_f32(GV_WalBuf *b, float v)
{
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    gv_wal_put_u32(b, bits);
}

static inline void gv_wal_put_str(GV_WalBuf *b, const char *s)
{
    size_t n = s ? strlen(s) : 0;
    if (!gv_wal_reserve(b, 4)) return;
    if (n > UINT32_MAX || !gv_wal_reserve(b, n)) return;
    gv_wal_put_u32(b, (uint32_t)n);
    if (n) {
        memcpy(b->buf + b->len, s, n);
        b->len += n;
    }
}

static inline void gv_wal_put_bytes(GV_WalBuf *b, const void *p, size_t n)
{
    if (!gv_wal_reserve(b, n)) return;
    if (n) {
        memcpy(b->buf + b->len, p, n);
        b->len += n;
    }
}

static inline const uint8_t *gv_wal_get_u8(const uint8_t *p, const uint8_t *end,
                                           uint8_t *v)
{
    if (end - p < 1) return NULL;
    *v = *p;
    return p + 1;
}

static inline const uint8_t *gv_wal_get_u32(const uint8_t *p, const uint8_t *end,
                                            uint32_t *v)
{
    if (end - p < 4) return NULL;
    *v = 0;
    for (int i = 0; i < 4; i++) *v |= (uint32_t)p[i] << (8 * i);
    return p + 4;
}

static inline const uint8_t *gv_wal_get_u64(const uint8_t *p, const uint8_t *end,
                                            uint64_t *v)
{
    if (end - p < 8) return NULL;
    *v = 0;
    for (int i = 0; i < 8; i++) *v |= (uint64_t)p[i] << (8 * i);
    return p + 8;
}

static inline const uint8_t *gv_wal_get_f32(const uint8_t *p, const uint8_t *end,
                                            float *v)
{
    uint32_t bits;
    p = gv_wal_get_u32(p, end, &bits);
    if (p) memcpy(v, &bits, sizeof(*v));
    return p;
}

static inline const uint8_t *gv_wal_get_str(const uint8_t *p, const uint8_t *end,
                                            char **out)
{
    uint32_t n;
    if ((p = gv_wal_get_u32(p, end, &n)) == NULL || (size_t)(end - p) < n)
        return NULL;
    *out = (char *)gv_alloc((size_t)n + 1);
    if (!*out) return NULL;
    if (n) memcpy(*out, p, n);
    (*out)[n] = '\0';
    return p + n;
}

static inline const uint8_t *gv_wal_get_bytes(const uint8_t *p, const uint8_t *end,
                                              const void **out, uint32_t *n)
{
    if ((p = gv_wal_get_u32(p, end, n)) == NULL || (size_t)(end - p) < *n)
        return NULL;
    *out = p;
    return p + *n;
}

/** @brief Truncate @p f back to @p off after a failed append so no torn record is left behind. */
static inline void gv_wal_rollback(FILE *f, long off)
{
    clearerr(f);
    (void)fseek(f, 0, SEEK_END);
#ifndef _WIN32
    if (ftruncate(fileno(f), (off_t)off) != 0) {
        (void)fseek(f, 0, SEEK_END);
        return;
    }
#else
    (void)_chsize(_fileno(f), off);
#endif
    clearerr(f);
    (void)fseek(f, 0, SEEK_END);
}

/** @brief Append @p a then @p b to @p f and fsync; on failure roll the file back. Returns 0 on success. */
static inline int gv_wal_write_durable(FILE *f, const void *a, size_t alen,
                                       const void *b, size_t blen)
{
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) return -1;
    long off = ftell(f);
    if (off < 0) return -1;
    int bad = (alen && fwrite(a, 1, alen, f) != alen) ||
              (blen && fwrite(b, 1, blen, f) != blen) ||
              fflush(f) != 0;
#ifndef _WIN32
    if (!bad) bad = fsync(fileno(f)) != 0;
#else
    if (!bad) bad = _commit(_fileno(f)) != 0;
#endif
    if (bad) {
        gv_wal_rollback(f, off);
        return -1;
    }
    return 0;
}

/** @brief Write the 9-byte header [op|0x80][u32 len][u32 crc] of a checksummed frame over @p payload. */
static inline void gv_wal_crc_header(uint8_t *hdr, uint8_t op, const uint8_t *payload,
                                     uint32_t plen)
{
    hdr[0] = (uint8_t)(op | GV_WAL_FRAME_CRC);
    for (int i = 0; i < 4; i++) hdr[1 + i] = (uint8_t)(plen >> (8 * i));
    uint32_t crc = gv_crc32_update(gv_crc32_init(), hdr, 5);
    if (plen) crc = gv_crc32_update(crc, payload, plen);
    crc = gv_crc32_finish(crc);
    for (int i = 0; i < 4; i++) hdr[5 + i] = (uint8_t)(crc >> (8 * i));
}

/** @brief Nonzero when the stored CRC of a checksummed frame matches its header and payload. */
static inline int gv_wal_crc_ok(const uint8_t *hdr, const uint8_t *payload, uint32_t plen)
{
    uint8_t chk[GV_WAL_CRC_HDR];
    gv_wal_crc_header(chk, (uint8_t)(hdr[0] & ~GV_WAL_FRAME_CRC), payload, plen);
    return memcmp(chk + 5, hdr + 5, 4) == 0;
}

/** @brief Size of record @p b as a plain inner frame, or 0 when it cannot be framed. */
static inline size_t gv_wal_plain_size(const GV_WalBuf *b)
{
    if (b->overflow || b->len == 0 || b->len - 1 > UINT32_MAX - 64) return 0;
    return 5 + (b->len - 1);
}

/** @brief Write @p b as a plain [op][u32 len][payload] frame into @p dst; returns bytes written. */
static inline size_t gv_wal_put_plain(uint8_t *dst, const GV_WalBuf *b)
{
    uint32_t plen = (uint32_t)(b->len - 1);
    dst[0] = b->buf[0];
    for (int i = 0; i < 4; i++) dst[1 + i] = (uint8_t)(plen >> (8 * i));
    if (plen) memcpy(dst + 5, b->buf + 1, plen);
    return 5 + (size_t)plen;
}

/**
 * @brief Append @p len bytes of concatenated plain frames as one checksummed TXN frame and fsync.
 *
 * Replay applies the inner records only when the whole frame is present and its CRC matches,
 * so a crash mid-append never exposes part of the group.
 */
static inline int gv_wal_append_txn(FILE *f, const uint8_t *inner, size_t len)
{
    if (!f || len > UINT32_MAX - 64) return -1;
    uint8_t hdr[GV_WAL_CRC_HDR];
    gv_wal_crc_header(hdr, GV_WAL_OP_TXN, inner, (uint32_t)len);
    return gv_wal_write_durable(f, hdr, sizeof(hdr), inner, len);
}

/** @brief Append @p n records with one fsync: a single CRC frame, or one TXN frame when n > 1. */
static inline int gv_wal_append_batch(FILE *f, const GV_WalBuf *recs, size_t n)
{
    if (!f || n == 0) return -1;
    size_t total = 0;
    for (size_t i = 0; i < n; i++) {
        size_t s = gv_wal_plain_size(&recs[i]);
        if (s == 0 || total > UINT32_MAX - 64 - s) return -1;
        total += s;
    }
    uint8_t *buf = (uint8_t *)gv_alloc(GV_WAL_CRC_HDR + total);
    if (!buf) return -1;
    size_t out;
    if (n == 1) {
        uint32_t plen = (uint32_t)(recs[0].len - 1);
        if (plen) memcpy(buf + GV_WAL_CRC_HDR, recs[0].buf + 1, plen);
        gv_wal_crc_header(buf, recs[0].buf[0], buf + GV_WAL_CRC_HDR, plen);
        out = GV_WAL_CRC_HDR + plen;
    } else {
        size_t off = GV_WAL_CRC_HDR;
        for (size_t i = 0; i < n; i++) off += gv_wal_put_plain(buf + off, &recs[i]);
        gv_wal_crc_header(buf, GV_WAL_OP_TXN, buf + GV_WAL_CRC_HDR, (uint32_t)total);
        out = off;
    }
    int rc = gv_wal_write_durable(f, buf, out, NULL, 0);
    gv_free(buf);
    return rc;
}

/** @brief Append one record @p b (as [op][payload]) as a checksummed frame and fsync. Returns 0 on success. */
static inline int gv_wal_append_frame(FILE *f, const GV_WalBuf *b)
{
    return gv_wal_append_batch(f, b, 1);
}

#endif /* GIGAVECTOR_FEATURES_GV_WAL_CODEC_H */
