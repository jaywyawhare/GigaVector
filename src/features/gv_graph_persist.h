#ifndef GIGAVECTOR_FEATURES_GV_GRAPH_PERSIST_H
#define GIGAVECTOR_FEATURES_GV_GRAPH_PERSIST_H

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <fcntl.h>
#include "core/compat.h"
#include "core/memory.h"
#include "gv_wal_codec.h"

#ifndef _WIN32
#include <unistd.h>
#include <sys/types.h>
#endif

/** @brief Return a heap copy of "<snapshot_path>.wal", or NULL on OOM. */
static inline char *gv_gp_wal_path(const char *snapshot_path)
{
    size_t need = strlen(snapshot_path) + 5;
    char *path = (char *)gv_alloc(need);
    if (path) snprintf(path, need, "%s.wal", snapshot_path);
    return path;
}

/** @brief Nonzero when @p wal_path is exactly "<snapshot_path>.wal". */
static inline int gv_gp_is_wal_of(const char *wal_path, const char *snapshot_path)
{
    if (!wal_path || !snapshot_path) return 0;
    size_t wl = strlen(wal_path), pl = strlen(snapshot_path);
    return wl == pl + 4 && strncmp(wal_path, snapshot_path, pl) == 0 &&
           strcmp(wal_path + pl, ".wal") == 0;
}

/** @brief Truncate an attached WAL to zero length in place and fsync it. Returns 0 on success. */
static inline int gv_gp_wal_truncate(FILE *f)
{
    if (!f) return -1;
    if (fflush(f) != 0) return -1;
#ifndef _WIN32
    if (ftruncate(fileno(f), 0) != 0) return -1;
    if (fsync(fileno(f)) != 0) return -1;
#else
    if (_chsize(_fileno(f), 0) != 0) return -1;
    if (_commit(_fileno(f)) != 0) return -1;
#endif
    clearerr(f);
    return fseek(f, 0, SEEK_END) == 0 ? 0 : -1;
}

typedef void (*GV_GpApplyFn)(void *ctx, uint8_t op, const uint8_t *p,
                             const uint8_t *end);

/** @brief Apply the plain frames packed in a TXN payload; stops at the first malformed frame. */
static inline void gv_gp_apply_txn(const uint8_t *p, size_t len, GV_GpApplyFn apply, void *ctx)
{
    size_t off = 0;
    while (len - off >= 5) {
        uint32_t plen = 0;
        for (int i = 0; i < 4; i++) plen |= (uint32_t)p[off + 1 + i] << (8 * i);
        if ((size_t)plen > len - off - 5) return;
        apply(ctx, p[off], p + off + 5, p + off + 5 + plen);
        off += 5 + (size_t)plen;
    }
}

/**
 * @brief Replay every complete record of @p f through @p apply.
 *
 * Legacy frames [op][u32 len][payload] are applied as read. Checksummed frames
 * [op|0x80][u32 len][u32 crc][payload] are applied only when the CRC matches; a
 * mismatch is treated like a torn tail and ends the replay. TXN frames apply
 * their packed records all together or not at all.
 * @param valid_end byte length of the prefix before the first torn or corrupt record
 * @return 0, or -1 on read/allocation failure
 */
static inline int gv_gp_wal_replay(FILE *f, GV_GpApplyFn apply, void *ctx,
                                   long *valid_end)
{
    *valid_end = 0;
    if (fseek(f, 0, SEEK_END) != 0) return -1;
    long total = ftell(f);
    if (total < 0 || fseek(f, 0, SEEK_SET) != 0) return -1;

    uint8_t *buf = NULL;
    size_t cap = 0;
    long off = 0;
    int rc = 0;
    for (;;) {
        uint8_t hdr[GV_WAL_CRC_HDR];
        if (total - off < 5 || fread(hdr, 1, 5, f) != 5) break;
        int crc_frame = (hdr[0] & GV_WAL_FRAME_CRC) != 0;
        long hlen = crc_frame ? (long)GV_WAL_CRC_HDR : 5;
        if (crc_frame && (total - off < hlen || fread(hdr + 5, 1, 4, f) != 4)) break;
        uint32_t plen = 0;
        for (int i = 0; i < 4; i++) plen |= (uint32_t)hdr[1 + i] << (8 * i);
        if ((uint64_t)plen > (uint64_t)(total - off - hlen)) break;
        if (plen > cap) {
            uint8_t *nb = (uint8_t *)gv_realloc(buf, plen);
            if (!nb) { rc = -1; break; }
            buf = nb;
            cap = plen;
        }
        if (plen && fread(buf, 1, plen, f) != plen) break;
        if (crc_frame) {
            if (!gv_wal_crc_ok(hdr, buf, plen)) break;
            uint8_t op = (uint8_t)(hdr[0] & ~GV_WAL_FRAME_CRC);
            if (op == GV_WAL_OP_TXN) gv_gp_apply_txn(buf, plen, apply, ctx);
            else apply(ctx, op, buf, buf + plen);
        } else {
            apply(ctx, hdr[0], buf, buf + plen);
        }
        off += hlen + (long)plen;
    }
    gv_free(buf);
    *valid_end = off;
    return rc;
}

/** @brief Open "<wal_path>" for appending, cutting any torn tail beyond @p valid_end. */
static inline FILE *gv_gp_wal_open_append(const char *wal_path, long valid_end)
{
    long size = -1;
    FILE *r = fopen(wal_path, "rb");
    if (r) {
        if (fseek(r, 0, SEEK_END) == 0) size = ftell(r);
        fclose(r);
    }
    FILE *f = fopen(wal_path, "ab");
    if (!f) return NULL;
    if (valid_end >= 0 && size > valid_end) {
#ifndef _WIN32
        int bad = ftruncate(fileno(f), (off_t)valid_end) != 0 ||
                  fsync(fileno(f)) != 0;
#else
        int bad = _chsize(_fileno(f), valid_end) != 0 ||
                  _commit(_fileno(f)) != 0;
#endif
        if (bad) {
            fclose(f);
            return NULL;
        }
    }
    return f;
}

/**
 * @brief Replay "<snapshot_path>.wal" (if present) and reopen it for append.
 * @param out_file attached log, NULL when none exists
 * @param out_path path of the attached log, NULL when none exists
 * @return 0, or -1 on failure
 */
static inline int gv_gp_wal_recover(const char *snapshot_path, GV_GpApplyFn apply,
                                    void *ctx, FILE **out_file, char **out_path)
{
    *out_file = NULL;
    *out_path = NULL;
    char *path = gv_gp_wal_path(snapshot_path);
    if (!path) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) {
        gv_free(path);
        return 0;
    }
    long valid_end = 0;
    int rc = gv_gp_wal_replay(f, apply, ctx, &valid_end);
    fclose(f);
    if (rc != 0) {
        gv_free(path);
        return -1;
    }
    FILE *af = gv_gp_wal_open_append(path, valid_end);
    if (!af) {
        gv_free(path);
        return -1;
    }
    *out_file = af;
    *out_path = path;
    return 0;
}

#endif
