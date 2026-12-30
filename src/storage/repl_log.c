#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#ifndef _WIN32
#include <unistd.h>
#endif

#include "storage/repl_log.h"
#include "storage/wal.h"
#include "core/memory.h"
#include "core/utils.h"
#include "core/compat.h"
#include "core/log.h"

#define REPL_LOG_MAGIC 0x4C525647u
#define REPL_LOG_HDR 29u
#define REPL_LOG_MAX_RECORD (64u * 1024u * 1024u)
#define REPL_LOG_COMPACT_BYTES (4L * 1024L * 1024L)

enum { REPL_FRAME_ENTRY = 1, REPL_FRAME_TRUNCATE = 2, REPL_FRAME_COMMIT = 3 };

struct GV_ReplLog {
    GV_Database *db;
    char *path;
    FILE *f;
    pthread_mutex_t lock;
    uint64_t mark_at;    /**< Position of the compaction being applied. */
    uint64_t mark_rows;  /**< Slots before that compaction plus one; 0 when none is being applied. */
};

/** @brief Frame header: magic, type, index, term, len, crc(type..payload). */
static void rl_frame(uint8_t hdr[REPL_LOG_HDR], int type, uint64_t index, uint64_t term,
                     const uint8_t *payload, uint32_t len) {
    gv_put_u32(hdr, REPL_LOG_MAGIC);
    hdr[4] = (uint8_t)type;
    gv_put_u64(hdr + 5, index);
    gv_put_u64(hdr + 13, term);
    gv_put_u32(hdr + 21, len);
    uint32_t crc = gv_crc32_update(gv_crc32_init(), hdr + 4, 21);
    if (len > 0) crc = gv_crc32_update(crc, payload, len);
    gv_put_u32(hdr + 25, gv_crc32_finish(crc));
}

/** @brief 1 when the database WAL fsyncs every record (the follower then fsyncs every frame). */
static int rl_sync_each(GV_ReplLog *log) {
    pthread_mutex_lock(&log->db->wal_mutex);
    size_t interval = wal_get_sync_interval(log->db->wal);
    pthread_mutex_unlock(&log->db->wal_mutex);
    return interval <= 1;
}

static int rl_sync(FILE *f) {
    return (fflush(f) == 0 && gv_fsync_file(f) == 0) ? 0 : -1;
}

/** @brief Cut the log back to @p len after a failed append; in a new stream, the old one may still hold unwritten bytes. */
static void rl_cut_locked(GV_ReplLog *log, long len) {
    fclose(log->f);
    log->f = fopen(log->path, "a+b");
    if (log->f != NULL && ftruncate(fileno(log->f), (off_t)len) != 0) {
        fclose(log->f);
        log->f = NULL;
    }
}

/** @brief Append one frame and make it durable; on a failed write the tail is cut back. */
static int rl_write_frame(GV_ReplLog *log, int type, uint64_t index, uint64_t term,
                          const uint8_t *payload, size_t len, int sync) {
    if (len > REPL_LOG_MAX_RECORD) return -1;
    uint8_t hdr[REPL_LOG_HDR];
    rl_frame(hdr, type, index, term, payload, (uint32_t)len);
    int sync_each = sync || rl_sync_each(log);
    pthread_mutex_lock(&log->lock);
    int rc = -1;
    if (log->f != NULL && fseek(log->f, 0, SEEK_END) == 0) {
        long start = ftell(log->f);
        if (start >= 0 && fwrite(hdr, 1, sizeof(hdr), log->f) == sizeof(hdr) &&
            (len == 0 || fwrite(payload, 1, len, log->f) == len) &&
            (sync_each ? rl_sync(log->f) : fflush(log->f)) == 0) {
            rc = 0;
        } else if (start >= 0) {
            rl_cut_locked(log, start);
        }
    }
    pthread_mutex_unlock(&log->lock);
    return rc;
}

GV_ReplLog *repl_log_open(GV_Database *db) {
    if (db == NULL || db->wal_path == NULL) return NULL;
    GV_ReplLog *log = (GV_ReplLog *)gv_calloc(1, sizeof(*log));
    if (log == NULL) return NULL;
    size_t n = strlen(db->wal_path) + sizeof(".repl");
    log->path = (char *)gv_alloc(n);
    if (log->path != NULL) {
        snprintf(log->path, n, "%s.repl", db->wal_path);
        log->f = fopen(log->path, "a+b");
    }
    if (log->f == NULL) {
        GV_LOG_ERROR("repl_log_open: cannot open %s", log->path ? log->path : "(oom)");
        gv_free(log->path);
        gv_free(log);
        return NULL;
    }
    log->db = db;
    pthread_mutex_init(&log->lock, NULL);
    return log;
}

void repl_log_close(GV_ReplLog *log) {
    if (log == NULL) return;
    if (log->f != NULL) fclose(log->f);
    pthread_mutex_destroy(&log->lock);
    gv_free(log->path);
    gv_free(log);
}

typedef struct {
    uint64_t index;
    uint64_t term;
    uint8_t *rec;
    size_t len;
} RlEntry;

/** @brief Drop the prefix of entries whose index is < @p from. */
static void rl_drop_head(RlEntry *e, size_t *head, size_t *n, uint64_t from) {
    while (*n > 0 && e[*head].index < from) {
        gv_free(e[*head].rec);
        (*head)++;
        (*n)--;
    }
}

/** @brief Drop the suffix of entries whose index is >= @p from. */
static void rl_drop_tail(RlEntry *e, size_t head, size_t *n, uint64_t from) {
    while (*n > 0 && e[head + *n - 1].index >= from) {
        (*n)--;
        gv_free(e[head + *n].rec);
    }
}

/** @brief Slide live entries to the front of @p e when a head drop left a gap. */
static void rl_pack(RlEntry *e, size_t *head, size_t n) {
    if (*head == 0 || n == 0) {
        *head = 0;
        return;
    }
    memmove(e, e + *head, n * sizeof(*e));
    *head = 0;
}

int repl_log_load(GV_ReplLog *log, uint64_t *applied_out, GV_ReplLogEntryFn fn, void *ctx) {
    if (log == NULL || applied_out == NULL) return -1;
    pthread_mutex_lock(&log->lock);
    uint64_t applied = 0;
    RlEntry *e = NULL;
    size_t n = 0, cap = 0, head = 0;
    int rc = 0;
    long good = 0;
    if (log->f == NULL || fseek(log->f, 0, SEEK_SET) != 0) rc = -1;
    while (rc == 0) {
        uint8_t hdr[REPL_LOG_HDR];
        if (fread(hdr, 1, sizeof(hdr), log->f) != sizeof(hdr)) break;
        uint32_t len = gv_get_u32(hdr + 21);
        if (gv_get_u32(hdr) != REPL_LOG_MAGIC || len > REPL_LOG_MAX_RECORD) break;
        uint8_t *rec = len ? (uint8_t *)gv_alloc(len) : NULL;
        if (len && rec == NULL) { rc = -1; break; }
        if (len && fread(rec, 1, len, log->f) != len) { gv_free(rec); break; }
        uint32_t crc = gv_crc32_update(gv_crc32_init(), hdr + 4, 21);
        if (len) crc = gv_crc32_update(crc, rec, len);
        if (gv_crc32_finish(crc) != gv_get_u32(hdr + 25)) { gv_free(rec); break; }
        good = ftell(log->f);
        int type = hdr[4];
        uint64_t index = gv_get_u64(hdr + 5);
        if (type == REPL_FRAME_COMMIT) {
            applied = index;
            log->mark_at = index;
            log->mark_rows = gv_get_u64(hdr + 13);
            rl_drop_head(e, &head, &n, index);
        } else if (type == REPL_FRAME_TRUNCATE) {
            rl_drop_tail(e, head, &n, index);
        } else if (type == REPL_FRAME_ENTRY) {
            rl_drop_tail(e, head, &n, index);
            if (index != applied + n) { gv_free(rec); continue; }
            if (head + n == cap) {
                rl_pack(e, &head, n);
                if (n == cap) {
                    size_t nc = cap ? cap * 2 : 64;
                    RlEntry *ne = (RlEntry *)gv_realloc(e, nc * sizeof(RlEntry));
                    if (ne == NULL) { gv_free(rec); rc = -1; break; }
                    e = ne;
                    cap = nc;
                }
            }
            e[head + n].index = index;
            e[head + n].term = gv_get_u64(hdr + 13);
            e[head + n].rec = rec;
            e[head + n].len = len;
            n++;
            continue;
        }
        gv_free(rec);
    }
    if (rc == 0) {
        (void)fflush(log->f);
        if (ftruncate(fileno(log->f), (off_t)good) != 0 || rl_sync(log->f) != 0) rc = -1;
    }
    pthread_mutex_unlock(&log->lock);
    for (size_t i = 0; i < n; i++) {
        RlEntry *ent = &e[head + i];
        if (rc == 0 && fn != NULL && fn(ctx, ent->index, ent->term, ent->rec, ent->len) != 0)
            rc = -1;
        gv_free(ent->rec);
    }
    gv_free(e);
    if (rc == 0) *applied_out = applied;
    return rc;
}

int repl_log_append(GV_ReplLog *log, uint64_t index, uint64_t term, const uint8_t *record,
                    size_t len) {
    if (log == NULL || record == NULL || len == 0) return -1;
    return rl_write_frame(log, REPL_FRAME_ENTRY, index, term, record, len, 0);
}

int repl_log_truncate(GV_ReplLog *log, uint64_t from) {
    if (log == NULL) return -1;
    return rl_write_frame(log, REPL_FRAME_TRUNCATE, from, 0, NULL, 0, 0);
}

/** @brief Replace the log with a single COMMIT marker via tmp + fsync + rename + reopen; caller holds log->lock. */
static int rl_rewrite_committed_locked(GV_ReplLog *log, uint64_t applied) {
    size_t n = strlen(log->path) + sizeof(".tmp");
    char *tmp = (char *)gv_alloc(n);
    if (tmp == NULL) return -1;
    snprintf(tmp, n, "%s.tmp", log->path);
    uint8_t hdr[REPL_LOG_HDR];
    rl_frame(hdr, REPL_FRAME_COMMIT, applied, 0, NULL, 0);
    int published = 0;
    FILE *t = fopen(tmp, "wb");
    if (t != NULL) {
        int ok = fwrite(hdr, 1, sizeof(hdr), t) == sizeof(hdr) && rl_sync(t) == 0;
        ok = (fclose(t) == 0) && ok;
        if (ok) {
            if (log->f != NULL) fclose(log->f);
            published = gv_rename_replace(tmp, log->path) == 0;
            log->f = fopen(log->path, "a+b");
        }
    }
    if (!published) (void)remove(tmp);
    gv_free(tmp);
    if (!published || log->f == NULL) return -1;
    return gv_fsync_parent_dir(log->path) == 0 ? 0 : -1;
}

int repl_log_commit(GV_ReplLog *log, uint64_t applied, int nothing_pending) {
    if (log == NULL) return -1;
    if (nothing_pending) {
        pthread_mutex_lock(&log->lock);
        long size = (log->f != NULL && fseek(log->f, 0, SEEK_END) == 0) ? ftell(log->f) : -1;
        int rc = -1;
        if (size >= REPL_LOG_COMPACT_BYTES) rc = rl_rewrite_committed_locked(log, applied);
        pthread_mutex_unlock(&log->lock);
        if (rc == 0) {
            log->mark_rows = 0;
            return 0;
        }
    }
    if (rl_write_frame(log, REPL_FRAME_COMMIT, applied, 0, NULL, 0, log->mark_rows != 0) != 0) return -1;
    log->mark_rows = 0;
    return 0;
}

int repl_log_mark_compact(GV_ReplLog *log, uint64_t index, uint64_t slots) {
    if (log == NULL || rl_write_frame(log, REPL_FRAME_COMMIT, index, slots + 1, NULL, 0, 1) != 0) return -1;
    log->mark_at = index;
    log->mark_rows = slots + 1;
    return 0;
}

int repl_log_marked(const GV_ReplLog *log, uint64_t *index, uint64_t *slots) {
    if (log == NULL || log->mark_rows == 0) return 0;
    *index = log->mark_at;
    *slots = log->mark_rows - 1;
    return 1;
}
