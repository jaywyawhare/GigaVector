#ifndef GIGAVECTOR_GV_BUFREAD_H
#define GIGAVECTOR_GV_BUFREAD_H

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "core/memory.h"

/**
 * @file bufread.h
 * @brief Block-buffered little-endian reader over a seekable FILE.
 *
 * Snapshot loaders parse millions of small fields; going through stdio for each
 * one costs more than the parse. This reader pulls large blocks and decodes from
 * memory, then hands the stream back positioned just past what it consumed.
 */

/** Block reader state; see ::gv_br_open. */
typedef struct {
    FILE *f;
    uint8_t *buf;
    size_t pos;
    size_t len;
    size_t cap;
    long origin;
    int err;
} GV_BufReader;

/** @brief Start reading @p f at its current offset with a @p cap byte block; 0 or -1. */
static inline int gv_br_open(GV_BufReader *r, FILE *f, size_t cap) {
    memset(r, 0, sizeof(*r));
    r->f = f;
    r->origin = ftell(f);
    r->buf = (uint8_t *)gv_alloc(cap);
    if (r->origin < 0 || !r->buf) {
        gv_free(r->buf);
        r->buf = NULL;
        return -1;
    }
    r->cap = cap;
    return 0;
}

/** @brief Make at least @p need (<= cap) bytes available; 0 or -1 at end of stream. */
static inline int gv_br_fill(GV_BufReader *r, size_t need) {
    if (r->len - r->pos >= need) return 0;
    if (need > r->cap) return -1;
    size_t keep = r->len - r->pos;
    memmove(r->buf, r->buf + r->pos, keep);
    r->origin += (long)r->pos;
    r->pos = 0;
    r->len = keep;
    while (r->len < need) {
        size_t got = fread(r->buf + r->len, 1, r->cap - r->len, r->f);
        if (got == 0) {
            r->err = 1;
            return -1;
        }
        r->len += got;
    }
    return 0;
}

/** @brief Copy @p n bytes into @p dst, bypassing the block for large reads; 0 or -1. */
static inline int gv_br_bytes(GV_BufReader *r, void *dst, size_t n) {
    if (n <= r->cap) {
        if (gv_br_fill(r, n) != 0) return -1;
        memcpy(dst, r->buf + r->pos, n);
        r->pos += n;
        return 0;
    }
    size_t have = r->len - r->pos;
    memcpy(dst, r->buf + r->pos, have);
    r->origin += (long)r->len;
    r->pos = r->len = 0;
    if (fread((uint8_t *)dst + have, 1, n - have, r->f) != n - have) {
        r->err = 1;
        return -1;
    }
    r->origin += (long)(n - have);
    return 0;
}

/** @brief Read a byte; 0 or -1. */
static inline int gv_br_u8(GV_BufReader *r, uint8_t *v) {
    if (gv_br_fill(r, 1) != 0) return -1;
    *v = r->buf[r->pos++];
    return 0;
}

/** @brief Read a little-endian u32; 0 or -1. */
static inline int gv_br_u32(GV_BufReader *r, uint32_t *v) {
    if (gv_br_fill(r, 4) != 0) return -1;
    const uint8_t *b = r->buf + r->pos;
    *v = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    r->pos += 4;
    return 0;
}

/** @brief Read a little-endian u64; 0 or -1. */
static inline int gv_br_u64(GV_BufReader *r, uint64_t *v) {
    uint32_t lo, hi;
    if (gv_br_u32(r, &lo) != 0 || gv_br_u32(r, &hi) != 0) return -1;
    *v = (uint64_t)lo | ((uint64_t)hi << 32);
    return 0;
}

/** @brief Read a little-endian IEEE f32; 0 or -1. */
static inline int gv_br_f32(GV_BufReader *r, float *v) {
    uint32_t u;
    if (gv_br_u32(r, &u) != 0) return -1;
    memcpy(v, &u, sizeof(u));
    return 0;
}

/**
 * @brief Read a u32-length-prefixed string into @p buf (NUL-terminated) when it fits in @p cap - 1 bytes.
 * @return Its length, -1 on a read error, -2 when it is longer (the length prefix is then consumed and stored in @p len).
 */
static inline long gv_br_str_into(GV_BufReader *r, char *buf, size_t cap, uint32_t *len) {
    if (gv_br_u32(r, len) != 0) return -1;
    if ((size_t)*len >= cap) return -2;
    if (gv_br_bytes(r, buf, *len) != 0) return -1;
    buf[*len] = '\0';
    return (long)*len;
}

/** @brief Read @p len string bytes into a fresh NUL-terminated allocation; NULL on error. */
static inline char *gv_br_str_body(GV_BufReader *r, uint32_t len) {
    size_t cap = len < r->cap ? (size_t)len : r->cap;
    char *s = (char *)gv_alloc(cap + 1);
    if (!s) return NULL;
    for (size_t got = 0; got < len;) {
        if (got == cap) {
            size_t ncap = cap * 2 < len ? cap * 2 : (size_t)len;
            char *ns = (char *)gv_realloc(s, ncap + 1);
            if (!ns) break;
            s = ns;
            cap = ncap;
        }
        size_t n = cap - got < r->cap ? cap - got : r->cap;
        if (gv_br_bytes(r, s + got, n) != 0) break;
        got += n;
        if (got == len) {
            s[len] = '\0';
            return s;
        }
    }
    if (len == 0) {
        s[0] = '\0';
        return s;
    }
    gv_free(s);
    return NULL;
}

/** @brief Read a u32-length-prefixed string into a fresh allocation; NULL on error. */
static inline char *gv_br_string(GV_BufReader *r) {
    uint32_t len;
    if (gv_br_u32(r, &len) != 0) return NULL;
    return gv_br_str_body(r, len);
}

/** @brief Release the block and leave the stream just past the consumed bytes; 0 or -1. */
static inline int gv_br_close(GV_BufReader *r) {
    int rc = r->buf && fseek(r->f, r->origin + (long)r->pos, SEEK_SET) == 0 ? 0 : -1;
    gv_free(r->buf);
    r->buf = NULL;
    return rc;
}

#endif
