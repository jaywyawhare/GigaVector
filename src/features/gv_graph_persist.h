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

typedef struct {
    FILE *f;
    char *tmp_path;
    const char *path;
} GV_GpSnapshot;

/** @brief Open the temp file for a snapshot of @p path. Returns 0 on success. */
static inline int gv_gp_snapshot_begin(GV_GpSnapshot *s, const char *path)
{
    s->f = NULL;
    s->path = path;
    size_t need = strlen(path) + 5;
    s->tmp_path = (char *)gv_alloc(need);
    if (!s->tmp_path) return -1;
    snprintf(s->tmp_path, need, "%s.tmp", path);
    s->f = fopen(s->tmp_path, "wb");
    if (!s->f) {
        gv_free(s->tmp_path);
        s->tmp_path = NULL;
        return -1;
    }
    return 0;
}

/** @brief Discard a snapshot in progress and remove its temp file. */
static inline void gv_gp_snapshot_abort(GV_GpSnapshot *s)
{
    if (s->f) fclose(s->f);
    if (s->tmp_path) {
        remove(s->tmp_path);
        gv_free(s->tmp_path);
    }
    s->f = NULL;
    s->tmp_path = NULL;
}

/** @brief Flush, fsync and atomically publish the snapshot. Returns 0 on success. */
static inline int gv_gp_snapshot_commit(GV_GpSnapshot *s)
{
    int bad = fflush(s->f) != 0;
#ifndef _WIN32
    if (!bad) bad = fsync(fileno(s->f)) != 0;
#else
    if (!bad) bad = _commit(_fileno(s->f)) != 0;
#endif
    if (bad) {
        gv_gp_snapshot_abort(s);
        return -1;
    }
    int crc = fclose(s->f);
    s->f = NULL;
    if (crc != 0 || gv_rename_replace(s->tmp_path, s->path) != 0) {
        gv_gp_snapshot_abort(s);
        return -1;
    }
    gv_free(s->tmp_path);
    s->tmp_path = NULL;
    return gv_fsync_parent_dir(s->path);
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

/**
 * @brief Replay every complete [op][u32 len][payload] record of @p f through @p apply.
 * @param valid_end byte length of the prefix before the first torn record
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
        uint8_t hdr[5];
        if (total - off < 5 || fread(hdr, 1, 5, f) != 5) break;
        uint32_t plen = 0;
        for (int i = 0; i < 4; i++) plen |= (uint32_t)hdr[1 + i] << (8 * i);
        if ((uint64_t)plen > (uint64_t)(total - off - 5)) break;
        if (plen > cap) {
            uint8_t *nb = (uint8_t *)gv_realloc(buf, plen);
            if (!nb) { rc = -1; break; }
            buf = nb;
            cap = plen;
        }
        if (plen && fread(buf, 1, plen, f) != plen) break;
        apply(ctx, hdr[0], buf, buf + plen);
        off += 5 + (long)plen;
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
