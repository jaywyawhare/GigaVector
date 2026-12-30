#include <errno.h>
#include "core/memory.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <unistd.h>
#include <sys/types.h>
#include <sys/stat.h>
#define wal_fseek(f, off, whence) fseeko((f), (off_t)(off), (whence))
#define wal_ftell(f) ((long long)ftello(f))
#else
#include <sys/stat.h>
#define wal_fseek(f, off, whence) _fseeki64((f), (long long)(off), (whence))
#define wal_ftell(f) ((long long)_ftelli64(f))
#endif

#include "storage/wal.h"
#include "core/atomic_file.h"
#include "core/log.h"
#include "core/scope.h"
#include "core/utils.h"
#include "core/numfmt.h"
#include "core/compat.h"
#include <pthread.h>
#include <time.h>

#if defined(__linux__) && !defined(GV_NO_DISK_FLUSH)
#define wal_datasync(f) fdatasync(fileno(f))
#else
#define wal_datasync(f) gv_fsync_file(f)
#endif

#define GV_WAL_MAGIC "GVW1"
/** 6: durable mark. 7: may hold COMPACT records. 8: also names the end of the log it continues and the number of its first entry. */
#define GV_WAL_VERSION 8u
#define GV_WAL_DURABLE_AT 24u
#define GV_WAL_PREV_END_AT 32u
#define GV_WAL_PREALLOC ((uint64_t)4 << 20)
#define GV_WAL_TYPE_INSERT 1u
#define GV_WAL_TYPE_DELETE 2u
#define GV_WAL_TYPE_UPDATE 3u
#define GV_WAL_TYPE_IVFDISK_APPEND 4u
#define GV_WAL_TYPE_TXN 5u
#define GV_WAL_TYPE_INSERT_AT 6u
#define GV_WAL_TYPE_TXN_AT 7u
#define GV_WAL_TYPE_SPARSE_INSERT_AT 8u
#define GV_WAL_TYPE_SPARSE_META 9u
#define GV_WAL_TYPE_REPLACE_AT 11u

#define GV_WAL_MAX_DIM (1u << 20)
#define GV_WAL_MAX_META 65536u
#define GV_WAL_MAX_STR (1024u * 1024u)
#define GV_WAL_MAX_RECORD ((uint64_t)1 << 31)
#define GV_WAL_WINDOW ((size_t)1 << 20)
#define GV_WAL_WINDOW_AHEAD ((size_t)1 << 16)

struct GV_WAL {
    FILE *file;
    char *path;
    size_t dimension;
    uint32_t index_type;
    uint32_t version;
    uint64_t gen;           /**< Checkpoint generation this log was last truncated for. */
    size_t sync_interval;
    size_t since_sync;
    pthread_rwlock_t sync_lock;
    pthread_mutex_t index_lock;
    uint64_t bytes;
    uint64_t *offsets;
    size_t offset_count;
    size_t offset_cap;
    int index_built;
    int failed;
    GV_WAL *next_open;
    uint64_t wseq;          /**< Records appended so far; guarded by index_lock. */
    uint64_t dseq;          /**< Records known durable; guarded by gc_lock. */
    pthread_mutex_t gc_lock;
    pthread_cond_t gc_cond;
    pthread_cond_t flush_cond;
    int gc_busy;            /**< A leader is inside fdatasync. */
    unsigned period_ms;     /**< When nonzero, appends return unsynced and a flusher syncs this often. */
    int flusher_on;
    int flusher_stop;
    pthread_t flusher;
    uint64_t dbytes;        /**< Byte offset known durable; guarded by gc_lock, stored lagging in the v6 header. */
    uint64_t alloc_end;     /**< End of the zero-filled region appends overwrite in place (v6). */
    FILE *sealed;           /**< Log renamed away by the last rotation and not known durable yet; guarded by gc_lock. */
    uint64_t sealed_end;    /**< Bytes of records and header in sealed. */
    uint32_t sealed_version;
    uint64_t rotations;     /**< Files started by wal_rotate(); guarded by gc_lock. */
    uint64_t first_entry;   /**< Entries logged before this file; guarded by index_lock. */
    uint64_t counted;       /**< Entries in the first counted_to bytes; both guarded by index_lock. */
    uint64_t counted_to;
    uint64_t cuts;          /**< Times the file was cut back; guarded by index_lock. */
};

static int wal_put_header_u64(FILE *f, uint32_t version, uint64_t at, uint64_t v);

static pthread_mutex_t g_wal_registry_lock = PTHREAD_MUTEX_INITIALIZER;
static GV_WAL *g_wal_registry = NULL;

/** Latch @p wal as failed so it rejects further appends. */
static void wal_mark_failed(GV_WAL *wal) {
    if (__atomic_exchange_n(&wal->failed, 1, __ATOMIC_SEQ_CST) == 0) {
        GV_LOG_ERROR("WAL '%s': write/flush/fsync failed; refusing further writes until restart",
                     wal->path ? wal->path : "(unnamed)");
    }
}

/** Return 1 when @p wal has latched a write failure and rejects appends. */
static int wal_writes_blocked(const GV_WAL *wal) {
    return __atomic_load_n(&wal->failed, __ATOMIC_SEQ_CST) != 0;
}

int wal_is_failed(const GV_WAL *wal) {
    return wal ? wal_writes_blocked(wal) : 0;
}

void wal_poison(GV_WAL *wal) {
    if (wal) wal_mark_failed(wal);
}

static int wal_sync(FILE *f) {
    return fflush(f) == 0 && gv_fsync_file(f) == 0 ? 0 : -1;
}

/** @brief Sequence number of the last appended record. */
static uint64_t wal_seq(GV_WAL *wal) {
    pthread_mutex_lock(&wal->index_lock);
    uint64_t s = wal->wseq;
    pthread_mutex_unlock(&wal->index_lock);
    return s;
}

/** @brief Mark every record appended so far as durable after an external full sync. */
static void wal_mark_durable(GV_WAL *wal) {
    pthread_mutex_lock(&wal->index_lock);
    uint64_t s = wal->wseq, b = wal->bytes;
    pthread_mutex_unlock(&wal->index_lock);
    pthread_mutex_lock(&wal->gc_lock);
    if (s > wal->dseq && wal->sealed == NULL) wal->dseq = s;
    wal->dbytes = b;
    pthread_cond_broadcast(&wal->gc_cond);
    pthread_mutex_unlock(&wal->gc_lock);
}

/** @brief Make a sealed log and the renames of its rotation durable, then stamp its end; 0 or -1. */
static int wal_settle_sealed(const GV_WAL *wal, FILE *f, uint64_t end) {
    if (wal_datasync(f) != 0 || wal_put_header_u64(f, wal->sealed_version, GV_WAL_DURABLE_AT, end) != 0 ||
        wal_datasync(f) != 0)
        return -1;
    return gv_fsync_parent_dir(wal->path);
}

/** @brief Make records up to @p target and any sealed log durable; concurrent callers share one fdatasync. */
static int wal_sync_upto(GV_WAL *wal, uint64_t target) {
    int rc = 0;
    pthread_mutex_lock(&wal->gc_lock);
    while (wal->dseq < target || wal->sealed != NULL) {
        if (wal_writes_blocked(wal)) {
            rc = -1;
            break;
        }
        if (wal->gc_busy) {
            pthread_cond_wait(&wal->gc_cond, &wal->gc_lock);
            continue;
        }
        wal->gc_busy = 1;
        pthread_mutex_unlock(&wal->gc_lock);
        pthread_rwlock_rdlock(&wal->sync_lock);
        pthread_mutex_lock(&wal->gc_lock);
        pthread_mutex_lock(&wal->index_lock);
        uint64_t covered = wal->wseq, covered_bytes = wal->bytes;
        pthread_mutex_unlock(&wal->index_lock);
        uint64_t prev = wal->dbytes, rotations = wal->rotations, sealed_end = wal->sealed_end;
        FILE *f = wal->file, *sealed = wal->sealed;
        uint32_t version = wal->version;
        pthread_mutex_unlock(&wal->gc_lock);
        int r = sealed == NULL || wal_settle_sealed(wal, sealed, sealed_end) == 0 ? 0 : -1;
        if (r == 0) r = f != NULL && wal_put_header_u64(f, version, GV_WAL_DURABLE_AT, prev) == 0 &&
                        wal_datasync(f) == 0 ? 0 : -1;
        if (r != 0) wal_mark_failed(wal);
        pthread_mutex_lock(&wal->gc_lock);
        pthread_rwlock_unlock(&wal->sync_lock);
        wal->gc_busy = 0;
        if (r == 0 && covered > wal->dseq) wal->dseq = covered;
        if (r == 0 && rotations == wal->rotations) wal->dbytes = covered_bytes;
        if (r == 0 && sealed != NULL) {
            fclose(sealed);
            wal->sealed = NULL;
        }
        pthread_cond_broadcast(&wal->gc_cond);
        if (r != 0) {
            rc = -1;
            break;
        }
    }
    pthread_mutex_unlock(&wal->gc_lock);
    return rc;
}

/** @brief Background loop that syncs the log every period_ms while appends skip fsync. */
static void *wal_flusher_run(void *arg) {
    GV_WAL *wal = (GV_WAL *)arg;
    pthread_mutex_lock(&wal->gc_lock);
    while (!wal->flusher_stop) {
        unsigned ms = wal->period_ms;
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_sec += (time_t)(ms / 1000);
        ts.tv_nsec += (long)((ms % 1000) * 1000000L);
        if (ts.tv_nsec >= 1000000000L) {
            ts.tv_sec++;
            ts.tv_nsec -= 1000000000L;
        }
        pthread_cond_timedwait(&wal->flush_cond, &wal->gc_lock, &ts);
        if (wal->flusher_stop) break;
        pthread_mutex_unlock(&wal->gc_lock);
        (void)wal_sync_upto(wal, wal_seq(wal));
        pthread_mutex_lock(&wal->gc_lock);
    }
    pthread_mutex_unlock(&wal->gc_lock);
    return NULL;
}

/** @brief Stop and join the periodic flusher, if running. */
static void wal_flusher_stop(GV_WAL *wal) {
    pthread_mutex_lock(&wal->gc_lock);
    int on = wal->flusher_on;
    wal->flusher_stop = 1;
    pthread_cond_broadcast(&wal->flush_cond);
    pthread_mutex_unlock(&wal->gc_lock);
    if (on) pthread_join(wal->flusher, NULL);
    pthread_mutex_lock(&wal->gc_lock);
    wal->flusher_on = 0;
    wal->flusher_stop = 0;
    pthread_mutex_unlock(&wal->gc_lock);
}

int wal_set_sync_period_ms(GV_WAL *wal, unsigned ms) {
    if (wal == NULL) return -1;
    wal_flusher_stop(wal);
    __atomic_store_n(&wal->period_ms, 0u, __ATOMIC_SEQ_CST);
    int rc = wal_sync_upto(wal, wal_seq(wal));
    if (ms == 0) return rc;
    pthread_mutex_lock(&wal->gc_lock);
    __atomic_store_n(&wal->period_ms, ms, __ATOMIC_SEQ_CST);
    if (pthread_create(&wal->flusher, NULL, wal_flusher_run, wal) == 0) {
        wal->flusher_on = 1;
    } else {
        __atomic_store_n(&wal->period_ms, 0u, __ATOMIC_SEQ_CST);
        rc = -1;
    }
    pthread_mutex_unlock(&wal->gc_lock);
    return rc;
}

unsigned wal_get_sync_period_ms(const GV_WAL *wal) {
    return wal ? __atomic_load_n(&wal->period_ms, __ATOMIC_SEQ_CST) : 0;
}

static uint32_t wal_header_size(uint32_t version) {
    return version >= 8 ? 48u : version >= 6 ? 32u : version >= 5 ? 24u : (version >= 3 ? 16u : 12u);
}

/** @brief Overwrite the header field at offset @p at of a v6 or newer log without moving its stream position. */
static int wal_put_header_u64(FILE *f, uint32_t version, uint64_t at, uint64_t v) {
#ifndef _WIN32
    if (version < 6) return 0;
    uint8_t le[8];
    gv_put_u64(le, v);
    return pwrite(fileno(f), le, 8, (off_t)at) == 8 ? 0 : -1;
#else
    (void)f;
    (void)version;
    (void)at;
    (void)v;
    return 0;
#endif
}

/** @brief Zero-fill the log up to at least @p need so appends overwrite allocated blocks. */
static int wal_reserve(GV_WAL *wal, uint64_t need) {
#ifndef _WIN32
    if (wal->version < 6 || need <= wal->alloc_end) return 0;
    static const uint8_t zeros[65536];
    uint64_t to = (need + GV_WAL_PREALLOC - 1) / GV_WAL_PREALLOC * GV_WAL_PREALLOC;
    for (uint64_t at = wal->alloc_end; at < to;) {
        size_t n = to - at < sizeof(zeros) ? (size_t)(to - at) : sizeof(zeros);
        ssize_t w = pwrite(fileno(wal->file), zeros, n, (off_t)at);
        if (w <= 0) return -1;
        at += (uint64_t)w;
    }
    wal->alloc_end = to;
#else
    (void)wal;
    (void)need;
#endif
    return 0;
}

/** @brief Write @p len bytes of records at the logical end @p start. */
static int wal_put(GV_WAL *wal, const void *p, size_t len, uint64_t start) {
    if (wal_reserve(wal, start + len) != 0) return -1;
    return fwrite(p, 1, len, wal->file) == len && fflush(wal->file) == 0 ? 0 : -1;
}

/** @brief Drop the record-offset index (it is rebuilt lazily on the next indexed read). */
static void wal_index_drop_locked(GV_WAL *wal) {
    gv_free(wal->offsets);
    wal->offsets = NULL;
    wal->offset_count = 0;
    wal->offset_cap = 0;
    wal->index_built = 0;
}

/** @brief Record the start offset of a newly appended record in the offset index. */
static void wal_index_push_locked(GV_WAL *wal, uint64_t offset) {
    if (!wal->index_built) return;
    if (wal->offset_count == wal->offset_cap) {
        size_t cap = wal->offset_cap ? wal->offset_cap * 2 : 1024;
        uint64_t *grown = (uint64_t *)gv_realloc(wal->offsets, cap * sizeof(uint64_t));
        if (grown == NULL) {
            wal_index_drop_locked(wal);
            return;
        }
        wal->offsets = grown;
        wal->offset_cap = cap;
    }
    wal->offsets[wal->offset_count++] = offset;
}

/** @brief Cut the file back to @p offset after a failed or abandoned append. */
static int wal_truncate_to(GV_WAL *wal, uint64_t offset) {
    clearerr(wal->file);
    (void)fflush(wal->file);
    int rc = ftruncate(fileno(wal->file), (long long)offset) == 0 ? 0 : -1;
    (void)wal_fseek(wal->file, 0, SEEK_END);
    wal->alloc_end = offset;
    pthread_mutex_lock(&wal->index_lock);
    wal->bytes = offset;
    wal->counted = wal->counted_to = 0;
    wal->cuts++;
    wal_index_drop_locked(wal);
    pthread_mutex_unlock(&wal->index_lock);
    pthread_mutex_lock(&wal->gc_lock);
    if (wal->dbytes > offset) {
        wal->dbytes = offset;
        if (wal_put_header_u64(wal->file, wal->version, GV_WAL_DURABLE_AT, offset) != 0) rc = -1;
    }
    pthread_mutex_unlock(&wal->gc_lock);
    return rc;
}

typedef struct {
    uint8_t *p;
    size_t len;
    size_t cap;
    int oom;
    uint8_t inline_buf[512];
} WalBuf;

static void wb_init(WalBuf *b) {
    b->p = b->inline_buf;
    b->len = 0;
    b->cap = sizeof(b->inline_buf);
    b->oom = 0;
}

static void wb_free(WalBuf *b) {
    if (b->p != b->inline_buf) gv_free(b->p);
    b->p = b->inline_buf;
}

static uint8_t *wb_room(WalBuf *b, size_t n) {
    if (b->oom) return NULL;
    if (b->len + n > b->cap) {
        size_t cap = b->cap * 2;
        while (cap < b->len + n) cap *= 2;
        uint8_t *np = (uint8_t *)gv_alloc(cap);
        if (np == NULL) {
            b->oom = 1;
            return NULL;
        }
        memcpy(np, b->p, b->len);
        if (b->p != b->inline_buf) gv_free(b->p);
        b->p = np;
        b->cap = cap;
    }
    uint8_t *at = b->p + b->len;
    b->len += n;
    return at;
}

static void wb_u8(WalBuf *b, uint8_t v) {
    uint8_t *at = wb_room(b, 1);
    if (at) *at = v;
}

static void wb_u32(WalBuf *b, uint32_t v) {
    uint8_t *at = wb_room(b, 4);
    if (at) gv_put_u32(at, v);
}

static void wb_u64(WalBuf *b, uint64_t v) {
    uint8_t *at = wb_room(b, 8);
    if (at) gv_put_u64(at, v);
}

static void wb_floats(WalBuf *b, const float *v, size_t n) {
    uint8_t *at = wb_room(b, n * 4);
    if (!at) return;
    for (size_t i = 0; i < n; i++) {
        uint32_t bits;
        memcpy(&bits, &v[i], 4);
        gv_put_u32(at + 4 * i, bits);
    }
}

static void wb_str(WalBuf *b, const char *s) {
    size_t n = strlen(s);
    wb_u32(b, (uint32_t)n);
    uint8_t *at = wb_room(b, n);
    if (at && n) memcpy(at, s, n);
}

/** @brief Serialize metadata pairs: count, then key/value strings. */
static int wb_meta(WalBuf *b, const char *const *keys, const char *const *values, size_t count) {
    if (count > 0 && (keys == NULL || values == NULL)) return -1;
    if (count > GV_WAL_MAX_META) return -1;
    for (size_t i = 0; i < count; i++) {
        if (keys[i] == NULL || values[i] == NULL) return -1;
        if (strlen(keys[i]) > GV_WAL_MAX_STR || strlen(values[i]) > GV_WAL_MAX_STR) return -1;
    }
    wb_u32(b, (uint32_t)count);
    for (size_t i = 0; i < count; i++) {
        wb_str(b, keys[i]);
        wb_str(b, values[i]);
    }
    return 0;
}

/** @brief Serialize a vector body: dim, floats, metadata pairs. */
static int wb_vec_body(WalBuf *b, const float *data, size_t dimension,
                       const char *const *keys, const char *const *values, size_t count) {
    WalBuf meta;
    wb_init(&meta);
    int rc = wb_meta(&meta, keys, values, count);
    if (rc == 0) {
        wb_u32(b, (uint32_t)dimension);
        wb_floats(b, data, dimension);
        uint8_t *at = wb_room(b, meta.len);
        if (at) memcpy(at, meta.p, meta.len);
    }
    wb_free(&meta);
    return rc;
}

/**
 * @brief Write one complete record, index it, and sync when the interval is reached.
 * @return 0 when durable or within the group-commit window, 1 when @p defer is set and the
 *         caller owes a wal_fsync_deferred(), -1 on error.
 */
static int wal_write_record(GV_WAL *wal, const uint8_t *p, size_t len, int defer) {
    uint64_t start = wal->bytes;
    if (wal_put(wal, p, len, start) != 0) {
        wal_mark_failed(wal);
        (void)wal_truncate_to(wal, start);
        return -1;
    }
    pthread_mutex_lock(&wal->index_lock);
    wal_index_push_locked(wal, start);
    wal->bytes = start + len;
    uint64_t seq = ++wal->wseq;
    pthread_mutex_unlock(&wal->index_lock);
    if (__atomic_load_n(&wal->period_ms, __ATOMIC_SEQ_CST) != 0) return 0;
    wal->since_sync++;
    if (wal->sync_interval > 1 && wal->since_sync < wal->sync_interval) return 0;
    wal->since_sync = 0;
    if (defer) return 1;
    return wal_sync_upto(wal, seq);
}

/** @brief Add the CRC to a serialized record and append it; returns as wal_write_record. */
static int wal_emit(GV_WAL *wal, WalBuf *b, int defer) {
    if (wal == NULL || wal->file == NULL || wal_writes_blocked(wal) || b->oom) return -1;
    if (wal->version >= 2) {
        wb_u32(b, gv_crc32(b->p, b->len));
        if (b->oom) return -1;
    }
    return wal_write_record(wal, b->p, b->len, defer);
}

size_t wal_get_sync_interval(const GV_WAL *wal) {
    return wal ? wal->sync_interval : 0;
}

void wal_set_sync_interval(GV_WAL *wal, size_t interval) {
    if (!wal) return;
    wal->sync_interval = interval;
    wal->since_sync = 0;
    if (wal->file && fflush(wal->file) != 0) wal_mark_failed(wal);
    (void)wal_sync_upto(wal, wal_seq(wal));
}

/** Where a log continues the one before it. */
typedef struct {
    uint64_t prev_end;     /**< Bytes in that log; 0 = none. */
    uint64_t first_entry;  /**< Entries logged before this file. */
} WalLineage;

/** @brief Stamp @p from into the header of a new v8 log; leaves the stream position behind it. 0 or -1. */
static int wal_put_lineage(FILE *f, WalLineage from) {
    uint8_t le[16];
    gv_put_u64(le, from.prev_end);
    gv_put_u64(le + 8, from.first_entry);
    return wal_fseek(f, GV_WAL_PREV_END_AT, SEEK_SET) == 0 && fwrite(le, 1, 16, f) == 16 && fflush(f) == 0 ? 0 : -1;
}

/** @brief Write a fresh header for @p version into @p f. */
static int wal_write_header(FILE *f, uint32_t version, size_t dimension, uint32_t index_type,
                            uint64_t gen) {
    if (fwrite(GV_WAL_MAGIC, 1, 4, f) != 4) return -1;
    if (write_u32(f, version) != 0 || write_u32(f, (uint32_t)dimension) != 0) return -1;
    if (version >= 3 && write_u32(f, index_type) != 0) return -1;
    if (version >= 5 && write_u64(f, gen) != 0) return -1;
    if (version >= 6 && write_u64(f, wal_header_size(version)) != 0) return -1;
    if (version >= 8 && (write_u64(f, 0) != 0 || write_u64(f, 0) != 0)) return -1;
    return 0;
}

/** @brief Validate the header of an open WAL file; leaves @p f positioned after it. */
static int wal_read_header(FILE *f, size_t expected_dimension, uint32_t expected_index_type,
                           uint32_t *version_out, uint32_t *index_out, uint64_t *gen_out,
                           uint64_t *durable_out, WalLineage *lineage) {
    char magic[4] = {0};
    uint32_t version = 0, file_dim = 0, file_index = 0;
    uint64_t gen = 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, GV_WAL_MAGIC, 4) != 0 ||
        read_u32(f, &version) != 0 || read_u32(f, &file_dim) != 0) {
        return -1;
    }
    if (version < 1 || version > GV_WAL_VERSION) {
        GV_LOG_ERROR("WAL: unsupported version %u", version);
        return -1;
    }
    if (expected_dimension != 0 && file_dim != (uint32_t)expected_dimension) {
        GV_LOG_ERROR("WAL: dimension mismatch (got %u expected %zu)", file_dim, expected_dimension);
        return -1;
    }
    if (version >= 3 && read_u32(f, &file_index) != 0) return -1;
    if (expected_index_type != 0 && file_index != 0 && file_index != expected_index_type) {
        GV_LOG_ERROR("WAL: index type mismatch (got %u expected %u)", file_index, expected_index_type);
        return -1;
    }
    if (version >= 5 && read_u64(f, &gen) != 0) return -1;
    uint64_t durable = 0;
    if (version >= 6 && read_u64(f, &durable) != 0) return -1;
    WalLineage from = {0};
    if (version >= 8 && (read_u64(f, &from.prev_end) != 0 || read_u64(f, &from.first_entry) != 0)) return -1;
    if (lineage) *lineage = from;
    if (durable_out) *durable_out = durable;
    if (version_out) *version_out = version;
    if (gen_out) *gen_out = gen;
    if (index_out) *index_out = file_index;
    return 0;
}

/** @brief Read exactly @p n bytes at @p off from @p f without disturbing a kept stream. */
static int wal_pread_full(FILE *f, void *buf, size_t n, uint64_t off) {
    unsigned char *p = (unsigned char *)buf;
    while (n > 0) {
#ifdef _WIN32
        HANDLE h = (HANDLE)_get_osfhandle(_fileno(f));
        if (h == INVALID_HANDLE_VALUE) return -1;
        OVERLAPPED ov = {0};
        ov.Offset = (DWORD)(off & 0xFFFFFFFFu);
        ov.OffsetHigh = (DWORD)(off >> 32);
        DWORD chunk = n > 0x40000000u ? 0x40000000u : (DWORD)n;
        DWORD moved = 0;
        if (!ReadFile(h, p, chunk, &moved, &ov) || moved == 0) return -1;
        size_t got = (size_t)moved;
#else
        ssize_t r = pread(fileno(f), p, n, (off_t)off);
        if (r <= 0) return -1;
        size_t got = (size_t)r;
#endif
        p += got;
        n -= got;
        off += (uint64_t)got;
    }
    return 0;
}

/** The stretch of a log in RAM while its records up to @p end are walked. */
typedef struct {
    FILE *f;
    uint64_t end;
    uint64_t at;
    size_t have;
    size_t cap;
    uint8_t *buf;
    int failed;     /**< Bytes that should be there could not be read. */
    int pread;      /**< Read with pread so a kept FILE cannot serve stale stdio bytes. */
    int point;      /**< Read only the requested bytes instead of a 1 MiB window. */
    size_t ahead;   /**< First record peek; 0 uses GV_WAL_WINDOW_AHEAD. */
} WalWindow;

/** @brief The @p n bytes at offset @p pos, valid until the next call; NULL past the end or on a failed read. */
static const uint8_t *wal_window(WalWindow *w, uint64_t pos, uint64_t n) {
    if (pos >= w->at && pos - w->at <= w->have && n <= w->have - (pos - w->at)) return w->buf + (pos - w->at);
    if (pos > w->end || n > w->end - pos) return NULL;
    uint64_t want = w->point ? n : (n > GV_WAL_WINDOW ? n : GV_WAL_WINDOW);
    if (want > w->end - pos) want = w->end - pos;
    w->have = 0;
    w->failed = 1;
    if (want > w->cap) {
        uint8_t *buf = (uint8_t *)gv_realloc(w->buf, (size_t)want);
        if (buf == NULL) return NULL;
        w->buf = buf;
        w->cap = (size_t)want;
    }
    if (w->pread) {
        if (wal_pread_full(w->f, w->buf, (size_t)want, pos) != 0) return NULL;
    } else if (wal_fseek(w->f, (long long)pos, SEEK_SET) != 0 ||
               fread(w->buf, 1, (size_t)want, w->f) != (size_t)want) {
        return NULL;
    }
    w->failed = 0;
    w->at = pos;
    w->have = (size_t)want;
    return w->buf;
}

static int wal_record_extent(WalWindow *w, uint64_t start, uint32_t expected_dim, int has_crc, uint64_t *len);

/** @brief Measure the record at @p pos and check its CRC; 0 when intact. */
static int wal_record_intact(WalWindow *w, uint64_t pos, uint32_t dim, int has_crc, uint64_t *len) {
    if (wal_record_extent(w, pos, dim, has_crc, len) != 0) return -1;
    if (!has_crc) return 0;
    if (*len < 5 || *len > GV_WAL_MAX_RECORD) return -1;
    const uint8_t *rec = wal_window(w, pos, *len);
    size_t body = (size_t)*len - 4;
    return rec != NULL && gv_crc32(rec, body) == gv_get_u32(rec + body) ? 0 : -1;
}

/** @brief Cut a v6 log after its intact records; -1 when a bad record precedes the durable mark. */
static int wal_settle_tail(FILE *f, uint32_t version, size_t dimension, uint64_t durable) {
    if (wal_fseek(f, 0, SEEK_END) != 0) return -1;
    long long fend = wal_ftell(f);
    if (fend < 0) return -1;
    uint64_t pos = wal_header_size(version), len = 0;
    WalWindow w = { .f = f, .end = (uint64_t)fend };
    while (pos < w.end && wal_record_intact(&w, pos, (uint32_t)dimension, 1, &len) == 0) pos += len;
    gv_free(w.buf);
    if (w.failed) return -1;
    if (pos < (uint64_t)fend && pos < durable) {
        GV_LOG_ERROR("WAL: bad record at offset %llu inside the durable prefix", (unsigned long long)pos);
        return -1;
    }
    if (pos < (uint64_t)fend && (fflush(f) != 0 || ftruncate(fileno(f), (long long)pos) != 0)) return -1;
    return wal_fseek(f, (long long)pos, SEEK_SET);
}

GV_WAL *wal_open(const char *path, size_t dimension, uint32_t index_type) {
    return wal_open_gen(path, dimension, index_type, 0);
}

GV_WAL *wal_open_gen(const char *path, size_t dimension, uint32_t index_type, uint64_t gen) {
    if (path == NULL || dimension == 0) {
        return NULL;
    }

    uint32_t file_version = GV_WAL_VERSION;
    uint64_t file_gen = gen, durable = 0;
    WalLineage lineage = {0};
    FILE *f = fopen(path, "rb+");
    if (f == NULL && errno == ENOENT) f = fopen(path, "wb+");
    if (f == NULL) {
        return NULL;
    }
    GV_WAL *wal = NULL;
    int err = 0;
    if (wal_fseek(f, 0, SEEK_END) != 0) goto fail;
    long long size = wal_ftell(f);
    if (wal_fseek(f, 0, SEEK_SET) != 0) goto fail;

    if (size < 4) {
        if (size > 0 && ftruncate(fileno(f), 0) != 0) goto fail;
        if (wal_write_header(f, GV_WAL_VERSION, dimension, index_type, gen) != 0 || wal_sync(f) != 0) goto fail;
    } else {
        if (wal_read_header(f, dimension, index_type, &file_version, NULL, &file_gen, &durable, &lineage) != 0) {
            err = EINVAL;
            goto fail;
        }
        if (file_version < GV_WAL_VERSION && size == (long long)wal_header_size(file_version)) {
            file_gen = gen;
            if (ftruncate(fileno(f), 0) != 0 || wal_fseek(f, 0, SEEK_SET) != 0 ||
                wal_write_header(f, GV_WAL_VERSION, dimension, index_type, gen) != 0 ||
                wal_sync(f) != 0) {
                goto fail;
            }
            file_version = GV_WAL_VERSION;
        } else if (file_version < 5) {
            file_gen = wal_read_ckpt_gen(path);
        }
    }

    if (file_version >= 6) {
        if (wal_settle_tail(f, file_version, dimension, durable) != 0) {
            err = EINVAL;
            goto fail;
        }
    } else if (wal_fseek(f, 0, SEEK_END) != 0) {
        goto fail;
    }

    wal = (GV_WAL *)gv_calloc(1, sizeof(GV_WAL));
    if (wal == NULL || (wal->path = gv_dup_cstr(path)) == NULL) goto fail;
    wal->file = f;
    wal->dimension = dimension;
    wal->index_type = index_type;
    wal->version = file_version;
    wal->gen = file_gen;
    wal->first_entry = lineage.first_entry;
    wal->sync_interval = 1;
    if (pthread_rwlock_init(&wal->sync_lock, NULL) != 0) goto fail;
    if (pthread_mutex_init(&wal->index_lock, NULL) != 0) {
        pthread_rwlock_destroy(&wal->sync_lock);
        goto fail;
    }
    if (pthread_mutex_init(&wal->gc_lock, NULL) != 0) {
        pthread_mutex_destroy(&wal->index_lock);
        pthread_rwlock_destroy(&wal->sync_lock);
        goto fail;
    }
    pthread_cond_init(&wal->gc_cond, NULL);
    pthread_cond_init(&wal->flush_cond, NULL);
    long long end = wal_ftell(f);
    wal->bytes = end > 0 ? (uint64_t)end : 0;
    wal->alloc_end = wal->bytes;
    wal->dbytes = wal->bytes;
    if (file_version >= 6 && wal_sync(f) != 0) wal_mark_failed(wal);
    pthread_mutex_lock(&g_wal_registry_lock);
    wal->next_open = __atomic_load_n(&g_wal_registry, __ATOMIC_ACQUIRE);
    __atomic_store_n(&g_wal_registry, wal, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_wal_registry_lock);
    return wal;

fail:
    fclose(f);
    if (wal != NULL) gv_free(wal->path);
    gv_free(wal);
    if (err != 0) errno = err;
    return NULL;
}

/** @brief Build and append an INSERT / INSERT_AT / UPDATE record. */
static int wal_append_vec(GV_WAL *wal, uint8_t type, uint64_t key, const float *data,
                          size_t dimension, const char *const *keys,
                          const char *const *values, size_t count, int defer) {
    if (wal == NULL || data == NULL || dimension == 0 || dimension != wal->dimension) return -1;
    WalBuf b;
    wb_init(&b);
    wb_u8(&b, type);
    if (type != GV_WAL_TYPE_INSERT) wb_u64(&b, key);
    int rc = wb_vec_body(&b, data, dimension, keys, values, count) == 0 ? wal_emit(wal, &b, defer) : -1;
    wb_free(&b);
    return rc;
}

/** @brief Single-pair adapter: NULL key or value means no metadata. */
static int wal_append_insert_pair(GV_WAL *wal, const float *data, size_t dimension,
                                  const char *key, const char *value, int defer) {
    size_t n = (key != NULL && value != NULL) ? 1u : 0u;
    return wal_append_vec(wal, GV_WAL_TYPE_INSERT, 0, data, dimension, &key, &value, n, defer);
}

int wal_append_insert(GV_WAL *wal, const float *data, size_t dimension,
                      const char *metadata_key, const char *metadata_value) {
    return wal_append_insert_pair(wal, data, dimension, metadata_key, metadata_value, 0);
}

int wal_append_insert_deferred(GV_WAL *wal, const float *data, size_t dimension,
                               const char *metadata_key, const char *metadata_value) {
    return wal_append_insert_pair(wal, data, dimension, metadata_key, metadata_value, 1);
}

int wal_append_insert_rich(GV_WAL *wal, const float *data, size_t dimension,
                           const char *const *metadata_keys, const char *const *metadata_values,
                           size_t metadata_count) {
    return wal_append_vec(wal, GV_WAL_TYPE_INSERT, 0, data, dimension, metadata_keys,
                          metadata_values, metadata_count, 0);
}

int wal_append_insert_rich_deferred(GV_WAL *wal, const float *data, size_t dimension,
                                    const char *const *metadata_keys,
                                    const char *const *metadata_values, size_t metadata_count) {
    return wal_append_vec(wal, GV_WAL_TYPE_INSERT, 0, data, dimension, metadata_keys,
                          metadata_values, metadata_count, 1);
}

int wal_append_insert_at_deferred(GV_WAL *wal, uint64_t slot, const float *data, size_t dimension,
                                  const char *const *metadata_keys,
                                  const char *const *metadata_values, size_t metadata_count) {
    return wal_append_vec(wal, GV_WAL_TYPE_INSERT_AT, slot, data, dimension, metadata_keys,
                          metadata_values, metadata_count, 1);
}

int wal_append_replace_at_deferred(GV_WAL *wal, uint64_t slot, uint64_t old_slot, const float *data,
                                   size_t dimension, const char *const *metadata_keys,
                                   const char *const *metadata_values, size_t metadata_count) {
    if (wal == NULL || data == NULL || dimension == 0 || dimension != wal->dimension) return -1;
    WalBuf b;
    wb_init(&b);
    wb_u8(&b, GV_WAL_TYPE_REPLACE_AT);
    wb_u64(&b, old_slot);
    wb_u64(&b, slot);
    int rc = wb_vec_body(&b, data, dimension, metadata_keys, metadata_values, metadata_count) == 0
                 ? wal_emit(wal, &b, 1) : -1;
    wb_free(&b);
    return rc;
}

int wal_append_insert_at(GV_WAL *wal, uint64_t slot, const float *data, size_t dimension,
                         const char *const *metadata_keys, const char *const *metadata_values,
                         size_t metadata_count) {
    return wal_append_vec(wal, GV_WAL_TYPE_INSERT_AT, slot, data, dimension, metadata_keys,
                          metadata_values, metadata_count, 0);
}

int wal_append_sparse_insert_at(GV_WAL *wal, uint64_t slot, const uint32_t *indices,
                                const float *values, size_t nnz,
                                const char *const *metadata_keys,
                                const char *const *metadata_values, size_t metadata_count) {
    if (wal == NULL || nnz > wal->dimension || (nnz > 0 && (indices == NULL || values == NULL)))
        return -1;
    WalBuf b;
    wb_init(&b);
    wb_u8(&b, GV_WAL_TYPE_SPARSE_INSERT_AT);
    wb_u64(&b, slot);
    wb_u32(&b, (uint32_t)wal->dimension);
    wb_u32(&b, (uint32_t)nnz);
    for (size_t i = 0; i < nnz; i++) wb_u32(&b, indices[i]);
    wb_floats(&b, values, nnz);
    int rc = wb_meta(&b, metadata_keys, metadata_values, metadata_count) == 0 ? wal_emit(wal, &b, 0) : -1;
    wb_free(&b);
    return rc;
}

int wal_append_sparse_meta(GV_WAL *wal, uint64_t slot, const char *const *metadata_keys,
                           const char *const *metadata_values, size_t metadata_count) {
    if (wal == NULL) return -1;
    WalBuf b;
    wb_init(&b);
    wb_u8(&b, GV_WAL_TYPE_SPARSE_META);
    wb_u64(&b, slot);
    int rc = wb_meta(&b, metadata_keys, metadata_values, metadata_count) == 0 ? wal_emit(wal, &b, 0) : -1;
    wb_free(&b);
    return rc;
}

int wal_fsync_deferred(GV_WAL *wal) {
    if (wal == NULL) return -1;
    return wal_sync_upto(wal, wal_seq(wal));
}

/** @brief Build and append a DELETE record. */
static int wal_append_delete_impl(GV_WAL *wal, size_t vector_index, int defer) {
    if (wal == NULL) return -1;
    WalBuf b;
    wb_init(&b);
    wb_u8(&b, GV_WAL_TYPE_DELETE);
    wb_u64(&b, (uint64_t)vector_index);
    int rc = wal_emit(wal, &b, defer);
    wb_free(&b);
    return rc;
}

int wal_append_delete(GV_WAL *wal, size_t vector_index) {
    return wal_append_delete_impl(wal, vector_index, 0);
}

int wal_append_delete_deferred(GV_WAL *wal, size_t vector_index) {
    return wal_append_delete_impl(wal, vector_index, 1);
}

int wal_append_update(GV_WAL *wal, size_t vector_index, const float *data, size_t dimension,
                      const char *const *metadata_keys, const char *const *metadata_values,
                      size_t metadata_count) {
    return wal_append_vec(wal, GV_WAL_TYPE_UPDATE, (uint64_t)vector_index, data, dimension,
                          metadata_keys, metadata_values, metadata_count, 0);
}

int wal_append_update_deferred(GV_WAL *wal, size_t vector_index, const float *data,
                               size_t dimension, const char *const *metadata_keys,
                               const char *const *metadata_values, size_t metadata_count) {
    return wal_append_vec(wal, GV_WAL_TYPE_UPDATE, (uint64_t)vector_index, data, dimension,
                          metadata_keys, metadata_values, metadata_count, 1);
}

/** @brief Build and append an IVFDISK posting-assignment record. */
static int wal_append_ivfdisk_impl(GV_WAL *wal, uint64_t head_id, uint64_t vector_id,
                                   const float *data, size_t dimension, int defer) {
    if (!wal || !data || dimension == 0 || dimension != wal->dimension) return -1;
    WalBuf b;
    wb_init(&b);
    wb_u8(&b, GV_WAL_TYPE_IVFDISK_APPEND);
    wb_u64(&b, head_id);
    wb_u64(&b, vector_id);
    wb_u32(&b, (uint32_t)dimension);
    wb_floats(&b, data, dimension);
    int rc = wal_emit(wal, &b, defer);
    wb_free(&b);
    return rc;
}

int wal_append_ivfdisk_append(GV_WAL *wal, uint64_t head_id, uint64_t vector_id,
                              const float *data, size_t dimension) {
    return wal_append_ivfdisk_impl(wal, head_id, vector_id, data, dimension, 0);
}

int wal_append_ivfdisk_append_deferred(GV_WAL *wal, uint64_t head_id, uint64_t vector_id,
                                       const float *data, size_t dimension) {
    return wal_append_ivfdisk_impl(wal, head_id, vector_id, data, dimension, 1);
}

int wal_append_txn_at(GV_WAL *wal, const float *const *inserts, const uint64_t *slots,
                      size_t dimension, size_t n_inserts,
                      const uint64_t *delete_indices, size_t n_deletes) {
    if (!wal) return -1;
    if (n_inserts > 0 && (inserts == NULL || dimension != wal->dimension || dimension == 0)) return -1;
    if (n_deletes > 0 && delete_indices == NULL) return -1;
    if (n_inserts > 0xFFFFFFFFu || n_deletes > 0xFFFFFFFFu) return -1;

    WalBuf b;
    wb_init(&b);
    wb_u8(&b, slots != NULL ? GV_WAL_TYPE_TXN_AT : GV_WAL_TYPE_TXN);
    wb_u32(&b, (uint32_t)n_inserts);
    int rc = 0;
    for (size_t i = 0; i < n_inserts && rc == 0; i++) {
        if (inserts[i] == NULL) {
            rc = -1;
            break;
        }
        if (slots != NULL) wb_u64(&b, slots[i]);
        wb_u32(&b, (uint32_t)dimension);
        wb_floats(&b, inserts[i], dimension);
    }
    wb_u32(&b, (uint32_t)n_deletes);
    for (size_t i = 0; i < n_deletes; i++) wb_u64(&b, delete_indices[i]);
    if (rc == 0) rc = wal_emit(wal, &b, 0);
    wb_free(&b);
    return rc;
}

int wal_append_txn(GV_WAL *wal, const float *const *inserts, size_t dimension,
                   size_t n_inserts, const uint64_t *delete_indices, size_t n_deletes) {
    return wal_append_txn_at(wal, inserts, NULL, dimension, n_inserts, delete_indices, n_deletes);
}

int wal_has_records(const GV_WAL *wal) {
    return wal != NULL && wal_mark(wal) > wal_header_size(wal->version);
}

int wal_settle_rotation(GV_WAL *wal) {
    return wal != NULL ? wal_sync_upto(wal, 0) : 0;
}

/** @brief Append @p v as a little-endian base-128 varint. */
static void wb_varint(WalBuf *b, uint64_t v) {
    for (; v >= 0x80; v >>= 7) wb_u8(b, (uint8_t)(v | 0x80));
    wb_u8(b, (uint8_t)v);
}

int wal_append_compact(GV_WAL *wal, const uint8_t *drop, size_t rows, int *deferred) {
    if (wal == NULL || (drop == NULL && rows > 0)) return -1;
#ifndef _WIN32
    if (wal->version == 6) {
        uint8_t v[4];
        gv_put_u32(v, 7u);
        if (pwrite(fileno(wal->file), v, 4, 4) != 4) return -1;
        wal->version = 7;
    }
#endif
    WalBuf b;
    wb_init(&b);
    wb_u8(&b, GV_WAL_TYPE_COMPACT);
    wb_u64(&b, (uint64_t)rows);
    size_t len_at = b.len;
    wb_u32(&b, 0);
    for (size_t i = 0; i < rows;) {
        for (int dead = 0; dead < 2; dead++) {
            size_t from = i;
            while (i < rows && (drop[i] != 0) == dead) i++;
            wb_varint(&b, (uint64_t)(i - from));
        }
    }
    if (!b.oom) gv_put_u32(b.p + len_at, (uint32_t)(b.len - len_at - 4));
    int rc = b.len <= UINT32_MAX ? wal_emit(wal, &b, 1) : -1;
    wb_free(&b);
    if (deferred) *deferred = rc > 0;
    return rc < 0 ? -1 : 0;
}

int wal_compact_runs(const uint8_t *runs, size_t len, size_t rows, uint8_t *drop) {
    size_t at = 0, row = 0;
    for (uint8_t dead = 0; at < len; dead ^= 1) {
        uint64_t v = 0;
        unsigned shift = 0;
        uint8_t byte;
        do {
            if (at == len || shift > 56) return -1;
            byte = runs[at++];
            v |= (uint64_t)(byte & 0x7F) << shift;
            shift += 7;
        } while (byte & 0x80);
        if (v > rows - row) return -1;
        memset(drop + row, dead, (size_t)v);
        row += (size_t)v;
    }
    return row == rows ? 0 : -1;
}

uint64_t wal_mark(const GV_WAL *wal) {
    if (wal == NULL) return 0;
    GV_WAL *w = (GV_WAL *)wal;
    pthread_mutex_lock(&w->index_lock);
    uint64_t bytes = w->bytes;
    pthread_mutex_unlock(&w->index_lock);
    return bytes;
}

int wal_rollback(GV_WAL *wal, uint64_t mark) {
    if (wal == NULL || wal->file == NULL) return -1;
    if (mark >= wal->bytes) return 0;
    if (mark < wal_header_size(wal->version)) return -1;
    if (wal_settle_rotation(wal) != 0) return -1;
    pthread_rwlock_wrlock(&wal->sync_lock);
    int rc = wal_truncate_to(wal, mark);
    if (rc == 0 && gv_fsync_file(wal->file) != 0) rc = -1;
    pthread_rwlock_unlock(&wal->sync_lock);
    if (rc != 0) wal_mark_failed(wal);
    else wal_mark_durable(wal);
    return rc;
}

typedef struct {
    WalWindow *w;
    uint64_t pos;
} WalCur;

static int wc_u32(WalCur *c, uint32_t *v) {
    const uint8_t *at = wal_window(c->w, c->pos, 4);
    if (at == NULL) return 1;
    *v = gv_get_u32(at);
    c->pos += 4;
    return 0;
}

static int wc_u64(WalCur *c, uint64_t *v) {
    const uint8_t *at = wal_window(c->w, c->pos, 8);
    if (at == NULL) return 1;
    *v = gv_get_u64(at);
    c->pos += 8;
    return 0;
}

static int wc_skip(WalCur *c, uint64_t n) {
    if (c->w->end - c->pos < n) return 1;
    c->pos += n;
    return 0;
}

/** @brief Skip metadata pairs. 0 ok, 1 runs past EOF, -1 structurally invalid. */
static int wc_meta(WalCur *c) {
    uint32_t mc = 0;
    if (wc_u32(c, &mc)) return 1;
    if (mc > GV_WAL_MAX_META) return -1;
    for (uint32_t i = 0; i < 2u * mc; i++) {
        uint32_t slen = 0;
        if (wc_u32(c, &slen)) return 1;
        if (slen > GV_WAL_MAX_STR) return -1;
        if (wc_skip(c, slen)) return 1;
    }
    return 0;
}

/** @brief Skip a dimension and that many floats. 0 ok, 1 runs past EOF, -1 structurally invalid. */
static int wc_floats(WalCur *c, uint32_t expected_dim) {
    uint32_t dim = 0;
    if (wc_u32(c, &dim)) return 1;
    if (dim == 0 || dim > GV_WAL_MAX_DIM || (expected_dim != 0 && dim != expected_dim)) return -1;
    return wc_skip(c, (uint64_t)dim * 4u);
}

/** @brief Skip a vector body. 0 ok, 1 runs past EOF, -1 structurally invalid. */
static int wc_vec_body(WalCur *c, uint32_t expected_dim) {
    int rc = wc_floats(c, expected_dim);
    return rc != 0 ? rc : wc_meta(c);
}

/** @brief Skip a sparse body: dim, nnz, indices, values, metadata. */
static int wc_sparse_body(WalCur *c, uint32_t expected_dim) {
    uint32_t dim = 0, nnz = 0;
    if (wc_u32(c, &dim) || wc_u32(c, &nnz)) return 1;
    if (dim == 0 || (expected_dim != 0 && dim != expected_dim) || nnz > dim) return -1;
    if (wc_skip(c, (uint64_t)nnz * 8u)) return 1;
    return wc_meta(c);
}

/**
 * @brief Measure the record at @p start without interpreting it.
 * @return 0 with *len set; 1 when it runs past EOF (torn); -1 when invalid
 *         (*len = bytes examined so far).
 */
static int wal_record_extent(WalWindow *w, uint64_t start, uint32_t expected_dim, int has_crc, uint64_t *len) {
    WalCur c = { w, start + 1 };
    *len = 0;
    uint64_t left = w->end - start;
    uint64_t ahead = w->ahead ? (uint64_t)w->ahead : GV_WAL_WINDOW_AHEAD;
    const uint8_t *head = wal_window(w, start, left < ahead ? left : ahead);
    if (left < 1 || head == NULL) return 1;
    uint8_t type = head[0];
    int rc = 0;
    uint64_t u64 = 0;
    uint32_t u32 = 0;
    switch (type) {
        case GV_WAL_TYPE_DELETE:
            rc = wc_u64(&c, &u64);
            break;
        case GV_WAL_TYPE_INSERT:
            rc = wc_vec_body(&c, expected_dim);
            break;
        case GV_WAL_TYPE_REPLACE_AT:
        case GV_WAL_TYPE_UPDATE:
        case GV_WAL_TYPE_INSERT_AT:
            if (type == GV_WAL_TYPE_REPLACE_AT) rc = wc_skip(&c, 8);
            if (rc == 0) rc = wc_u64(&c, &u64);
            if (rc == 0) rc = wc_vec_body(&c, expected_dim);
            break;
        case GV_WAL_TYPE_SPARSE_INSERT_AT:
            rc = wc_u64(&c, &u64);
            if (rc == 0) rc = wc_sparse_body(&c, expected_dim);
            break;
        case GV_WAL_TYPE_SPARSE_META:
            rc = wc_u64(&c, &u64);
            if (rc == 0) rc = wc_meta(&c);
            break;
        case GV_WAL_TYPE_COMPACT:
            rc = wc_u64(&c, &u64);
            if (rc == 0) rc = wc_u32(&c, &u32);
            if (rc == 0) rc = wc_skip(&c, u32);
            break;
        case GV_WAL_TYPE_IVFDISK_APPEND:
            rc = wc_skip(&c, 16);
            if (rc == 0) rc = wc_floats(&c, expected_dim);
            break;
        case GV_WAL_TYPE_TXN:
        case GV_WAL_TYPE_TXN_AT: {
            uint32_t ni = 0, nd = 0;
            rc = wc_u32(&c, &ni);
            for (uint32_t i = 0; rc == 0 && i < ni; i++) {
                if (type == GV_WAL_TYPE_TXN_AT) rc = wc_skip(&c, 8);
                if (rc == 0) rc = wc_floats(&c, expected_dim);
            }
            if (rc == 0) rc = wc_u32(&c, &nd);
            if (rc == 0) rc = wc_skip(&c, (uint64_t)nd * 8u);
            break;
        }
        default:
            rc = -1;
            break;
    }
    if (rc == 0 && has_crc) rc = wc_skip(&c, 4);
    *len = c.pos - start;
    if (rc == 0 && *len > GV_WAL_MAX_RECORD) rc = -1;
    return rc;
}

typedef struct {
    const uint8_t *p;
    size_t len;
    size_t pos;
} WalRd;

static int rd_u32(WalRd *r, uint32_t *v) {
    if (r->len - r->pos < 4) return -1;
    *v = gv_get_u32(r->p + r->pos);
    r->pos += 4;
    return 0;
}

static int rd_u64(WalRd *r, uint64_t *v) {
    if (r->len - r->pos < 8) return -1;
    *v = gv_get_u64(r->p + r->pos);
    r->pos += 8;
    return 0;
}

static void rd_floats(const uint8_t *src, float *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint32_t bits = gv_get_u32(src + 4 * i);
        memcpy(&dst[i], &bits, 4);
    }
}

/** @brief Parsed vector body: floats plus NUL-terminated metadata copies in one allocation. */
typedef struct {
    float *data;
    const char **keys;
    const char **values;
    uint32_t meta_count;
    void *block;
} WalVec;

static void wal_vec_free(WalVec *v) {
    gv_free(v->block);
    memset(v, 0, sizeof(*v));
}

/** @brief Decode metadata pairs into one block led by @p prefix_bytes of caller space; free with wal_vec_free. */
static int rd_meta_block(WalRd *r, size_t prefix_bytes, WalVec *out) {
    memset(out, 0, sizeof(*out));
    uint32_t mc = 0;
    if (rd_u32(r, &mc) != 0 || mc > GV_WAL_MAX_META) return -1;
    size_t strings_at = r->pos;
    size_t str_bytes = 0;
    for (uint32_t i = 0; i < 2u * mc; i++) {
        uint32_t slen = 0;
        if (rd_u32(r, &slen) != 0 || slen > GV_WAL_MAX_STR || r->len - r->pos < slen) return -1;
        r->pos += slen;
        str_bytes += (size_t)slen + 1u;
    }
    prefix_bytes = (prefix_bytes + sizeof(char *) - 1) / sizeof(char *) * sizeof(char *);
    size_t ptr_bytes = (size_t)mc * 2u * sizeof(char *);
    size_t total = prefix_bytes + ptr_bytes + str_bytes;
    uint8_t *block = (uint8_t *)gv_alloc(total ? total : 1);
    if (block == NULL) return -1;
    out->block = block;
    out->meta_count = mc;
    if (mc > 0) {
        const char **ptrs = (const char **)(void *)(block + prefix_bytes);
        out->keys = ptrs;
        out->values = ptrs + mc;
        char *sp = (char *)(block + prefix_bytes + ptr_bytes);
        size_t at = strings_at;
        for (uint32_t i = 0; i < 2u * mc; i++) {
            uint32_t slen = gv_get_u32(r->p + at);
            at += 4;
            memcpy(sp, r->p + at, slen);
            sp[slen] = '\0';
            if (i % 2u == 0) out->keys[i / 2u] = sp;
            else out->values[i / 2u] = sp;
            sp += (size_t)slen + 1u;
            at += slen;
        }
    }
    return 0;
}

/** @brief Decode a vector body at the reader position into @p out (caller frees with wal_vec_free). */
static int rd_vec_body(WalRd *r, size_t expected_dim, WalVec *out) {
    memset(out, 0, sizeof(*out));
    uint32_t dim = 0;
    if (rd_u32(r, &dim) != 0 || dim != (uint32_t)expected_dim) return -1;
    if (r->len - r->pos < (size_t)dim * 4u) return -1;
    size_t floats_at = r->pos;
    r->pos += (size_t)dim * 4u;
    if (rd_meta_block(r, (size_t)dim * sizeof(float), out) != 0) return -1;
    out->data = (float *)out->block;
    rd_floats(r->p + floats_at, out->data, dim);
    return 0;
}

/** @brief Decode and apply a SPARSE_INSERT_AT or SPARSE_META record body. */
static int wal_apply_sparse(WalRd *r, uint8_t type, size_t dim, const GV_WALReplayOps *ops,
                            void *ctx) {
    uint64_t slot = 0;
    uint32_t rdim = 0, nnz = 0;
    if (rd_u64(r, &slot) != 0) return -1;
    size_t pair_at = 0;
    if (type == GV_WAL_TYPE_SPARSE_INSERT_AT) {
        if (rd_u32(r, &rdim) != 0 || rdim != (uint32_t)dim || rd_u32(r, &nnz) != 0 || nnz > rdim ||
            (r->len - r->pos) / 8u < nnz)
            return -1;
        pair_at = r->pos;
        r->pos += (size_t)nnz * 8u;
    }
    WalVec v;
    if (rd_meta_block(r, (size_t)nnz * (sizeof(uint32_t) + sizeof(float)), &v) != 0) return -1;
    if (r->pos != r->len) {
        wal_vec_free(&v);
        return -1;
    }
    int rc = 0;
    if (type == GV_WAL_TYPE_SPARSE_META) {
        if (ops->on_sparse_meta &&
            ops->on_sparse_meta(ctx, slot, v.keys, v.values, v.meta_count) != 0) rc = -2;
    } else {
        uint32_t *idx = (uint32_t *)v.block;
        float *val = (float *)(void *)(idx + nnz);
        for (uint32_t i = 0; i < nnz; i++) {
            idx[i] = gv_get_u32(r->p + pair_at + 4u * i);
            if (idx[i] >= rdim) rc = -1;
        }
        rd_floats(r->p + pair_at + 4u * nnz, val, nnz);
        if (rc == 0 && ops->on_sparse_insert &&
            ops->on_sparse_insert(ctx, slot, idx, val, nnz, v.keys, v.values, v.meta_count) != 0)
            rc = -2;
    }
    wal_vec_free(&v);
    return rc;
}

/** @brief Apply a fully-decoded transaction (inserts then deletes). */
static int wal_apply_txn(WalRd *r, uint8_t type, size_t dim, const GV_WALReplayOps *ops, void *ctx) {
    uint32_t ni = 0, nd = 0;
    if (rd_u32(r, &ni) != 0) return -1;
    size_t per = (type == GV_WAL_TYPE_TXN_AT ? 8u : 0u) + 4u + dim * 4u;
    if (ni > 0 && (r->len - r->pos) / per < ni) return -1;
    size_t ins_at = r->pos;
    for (uint32_t i = 0; i < ni; i++) {
        size_t at = r->pos + (type == GV_WAL_TYPE_TXN_AT ? 8u : 0u);
        if (gv_get_u32(r->p + at) != (uint32_t)dim) return -1;
        r->pos += per;
    }
    if (rd_u32(r, &nd) != 0) return -1;
    if (nd > 0 && (r->len - r->pos) / 8u < nd) return -1;
    size_t del_at = r->pos;
    r->pos += (size_t)nd * 8u;
    if (r->pos != r->len) return -1;

    float *vec = NULL;
    if (ni > 0 && ops->on_insert != NULL) {
        vec = (float *)gv_alloc(dim * sizeof(float));
        if (vec == NULL) return -1;
    }
    int rc = 0;
    for (uint32_t i = 0; i < ni && rc == 0 && ops->on_insert != NULL; i++) {
        size_t at = ins_at + (size_t)i * per;
        uint64_t slot = GV_WAL_SLOT_NONE;
        if (type == GV_WAL_TYPE_TXN_AT) {
            slot = gv_get_u64(r->p + at);
            at += 8;
        }
        rd_floats(r->p + at + 4, vec, dim);
        if (ops->on_insert(ctx, slot, vec, dim, NULL, NULL, 0) != 0) rc = -2;
    }
    gv_free(vec);
    for (uint32_t i = 0; i < nd && rc == 0 && ops->on_delete != NULL; i++) {
        uint64_t idx = gv_get_u64(r->p + del_at + (size_t)i * 8u);
        if (ops->on_delete(ctx, (size_t)idx) != 0) rc = -2;
    }
    return rc;
}

int wal_apply_record_ops(const uint8_t *record, size_t len, int has_crc,
                         size_t expected_dimension, const GV_WALReplayOps *ops, void *ctx) {
    static const GV_WALReplayOps no_ops = { 0 };
    if (!record || len == 0 || expected_dimension == 0) return -1;
    if (ops == NULL) ops = &no_ops;
    size_t body = len;
    if (has_crc) {
        if (len <= sizeof(uint32_t)) return -1;
        body = len - sizeof(uint32_t);
        uint32_t stored = gv_get_u32(record + body);
        if (gv_crc32(record, body) != stored) return -1;
    }

    WalRd r = { record, body, 1 };
    uint8_t type = record[0];
    uint64_t key = 0;
    switch (type) {
        case GV_WAL_TYPE_DELETE:
            if (rd_u64(&r, &key) != 0 || r.pos != r.len) return -1;
            return (ops->on_delete && ops->on_delete(ctx, (size_t)key) != 0) ? -2 : 0;
        case GV_WAL_TYPE_COMPACT: {
            uint32_t runs = 0;
            if (rd_u64(&r, &key) != 0 || rd_u32(&r, &runs) != 0 || r.len - r.pos != runs) return -1;
            return (ops->on_compact && ops->on_compact(ctx, key, record + r.pos, runs) != 0) ? -2 : 0;
        }
        case GV_WAL_TYPE_IVFDISK_APPEND: {
            uint64_t head = 0;
            uint32_t dim = 0;
            if (rd_u64(&r, &head) != 0 || rd_u64(&r, &key) != 0 || rd_u32(&r, &dim) != 0 ||
                dim != (uint32_t)expected_dimension || r.len - r.pos != (size_t)dim * 4u) {
                return -1;
            }
            if (ops->on_ivfdisk_append == NULL) return 0;
            float *vec = (float *)gv_alloc((size_t)dim * sizeof(float));
            if (vec == NULL) return -1;
            rd_floats(record + r.pos, vec, dim);
            int rc = ops->on_ivfdisk_append(ctx, head, key, vec, dim) != 0 ? -2 : 0;
            gv_free(vec);
            return rc;
        }
        case GV_WAL_TYPE_TXN:
        case GV_WAL_TYPE_TXN_AT:
            return wal_apply_txn(&r, type, expected_dimension, ops, ctx);
        case GV_WAL_TYPE_SPARSE_INSERT_AT:
        case GV_WAL_TYPE_SPARSE_META:
            return wal_apply_sparse(&r, type, expected_dimension, ops, ctx);
        case GV_WAL_TYPE_INSERT:
        case GV_WAL_TYPE_INSERT_AT:
        case GV_WAL_TYPE_REPLACE_AT:
        case GV_WAL_TYPE_UPDATE: {
            uint64_t old_slot = 0;
            if (type == GV_WAL_TYPE_REPLACE_AT && rd_u64(&r, &old_slot) != 0) return -1;
            if (type != GV_WAL_TYPE_INSERT && rd_u64(&r, &key) != 0) return -1;
            WalVec v;
            if (rd_vec_body(&r, expected_dimension, &v) != 0) return -1;
            if (r.pos != r.len) {
                wal_vec_free(&v);
                return -1;
            }
            int rc = 0;
            if (type == GV_WAL_TYPE_UPDATE) {
                if (ops->on_update && ops->on_update(ctx, (size_t)key, v.data, expected_dimension,
                                                     v.keys, v.values, v.meta_count) != 0) rc = -2;
            } else if (ops->on_insert) {
                uint64_t slot = type != GV_WAL_TYPE_INSERT ? key : GV_WAL_SLOT_NONE;
                if (ops->on_insert(ctx, slot, v.data, expected_dimension, v.keys, v.values,
                                   v.meta_count) != 0) rc = -2;
            }
            if (rc == 0 && type == GV_WAL_TYPE_REPLACE_AT && ops->on_delete &&
                ops->on_delete(ctx, (size_t)old_slot) != 0) rc = -2;
            wal_vec_free(&v);
            return rc;
        }
        default:
            return -1;
    }
}

/** @brief Cut a torn trailing record at @p start off the log (best effort). */
static void wal_drop_tail(FILE *f, uint64_t start) {
    if (fflush(f) == 0) {
        int rc = ftruncate(fileno(f), (long long)start);
        (void)rc;
    }
}

int wal_replay_segment(const char *path, size_t expected_dimension, const GV_WALReplayOps *ops,
                       void *ctx, uint32_t expected_index_type, uint64_t *end_out) {
    if (end_out) *end_out = 0;
    if (path == NULL || expected_dimension == 0) return -1;

    FILE *f = fopen(path, "r+b");
    if (f == NULL && errno != ENOENT) f = fopen(path, "rb");
    if (f == NULL) return (errno == ENOENT) ? 0 : -1;

    uint32_t version = 0;
    uint64_t durable = 0;
    if (wal_read_header(f, expected_dimension, expected_index_type, &version, NULL, NULL,
                        &durable, NULL) != 0) {
        fclose(f);
        return -1;
    }
    int has_crc = version >= 2;
    if (wal_fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long long fend = wal_ftell(f);
    if (fend < 0) { fclose(f); return -1; }
    uint64_t end = (uint64_t)fend;
    uint64_t pos = wal_header_size(version);

    WalWindow w = { .f = f, .end = end };

    int result = 0;
    while (pos < end) {
        uint64_t len = 0;
        int ext = wal_record_extent(&w, pos, (uint32_t)expected_dimension, has_crc, &len);
        int past = version >= 6 && pos >= durable;
        if (w.failed) {
            result = -1;
            break;
        }
        if (ext == 1 || (ext < 0 && (pos + len >= end || past))) {
            wal_drop_tail(f, pos);
            break;
        }
        if (ext < 0) {
            GV_LOG_ERROR("WAL '%s': corrupt record at offset %llu", path, (unsigned long long)pos);
            result = -1;
            break;
        }
        const uint8_t *rec = wal_window(&w, pos, len);
        if (rec == NULL) {
            result = -1;
            break;
        }
        size_t arena_mark = gv_tls_arena_mark();
        int prc = wal_apply_record_ops(rec, (size_t)len, has_crc, expected_dimension, ops, ctx);
        gv_tls_arena_rewind(arena_mark);
        if (prc == -1) {
            if (pos + len == end || past) {
                wal_drop_tail(f, pos);
                break;
            }
            GV_LOG_ERROR("WAL '%s': record at offset %llu fails its CRC with data after it",
                         path, (unsigned long long)pos);
            result = -1;
            break;
        }
        if (prc != 0) {
            result = -1;
            break;
        }
        pos += len;
    }
    gv_free(w.buf);
    fclose(f);
    if (end_out) *end_out = pos;
    return result;
}

int wal_replay_ops(const char *path, size_t expected_dimension, const GV_WALReplayOps *ops,
                   void *ctx, uint32_t expected_index_type) {
    return wal_replay_segment(path, expected_dimension, ops, ctx, expected_index_type, NULL);
}

typedef struct {
    void *ctx;
    int (*simple_insert)(void *ctx, const float *data, size_t dimension,
                         const char *metadata_key, const char *metadata_value);
    int (*rich_insert)(void *ctx, const float *data, size_t dimension,
                       const char *const *metadata_keys, const char *const *metadata_values,
                       size_t metadata_count);
    int (*on_delete)(void *ctx, size_t vector_index);
    int (*on_update)(void *ctx, size_t vector_index, const float *data, size_t dimension,
                     const char *const *metadata_keys, const char *const *metadata_values,
                     size_t metadata_count);
    int (*on_ivfdisk_append)(void *ctx, uint64_t head_id, uint64_t vector_id,
                             const float *data, size_t dimension);
} WalLegacy;

static int legacy_insert(void *c, uint64_t slot, const float *data, size_t dimension,
                         const char *const *keys, const char *const *values, size_t count) {
    WalLegacy *l = (WalLegacy *)c;
    (void)slot;
    if (l->rich_insert) return l->rich_insert(l->ctx, data, dimension, keys, values, count);
    return l->simple_insert(l->ctx, data, dimension, count ? keys[0] : NULL,
                            count ? values[0] : NULL);
}

static int legacy_delete(void *c, size_t idx) {
    WalLegacy *l = (WalLegacy *)c;
    return l->on_delete(l->ctx, idx);
}

static int legacy_update(void *c, size_t idx, const float *data, size_t dimension,
                         const char *const *keys, const char *const *values, size_t count) {
    WalLegacy *l = (WalLegacy *)c;
    return l->on_update(l->ctx, idx, data, dimension, keys, values, count);
}

static int legacy_ivfdisk(void *c, uint64_t head, uint64_t vid, const float *data, size_t dimension) {
    WalLegacy *l = (WalLegacy *)c;
    return l->on_ivfdisk_append(l->ctx, head, vid, data, dimension);
}

/** @brief Translate a legacy callback set into GV_WALReplayOps. */
static GV_WALReplayOps legacy_ops(const WalLegacy *l) {
    GV_WALReplayOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.on_insert = (l->simple_insert || l->rich_insert) ? legacy_insert : NULL;
    ops.on_delete = l->on_delete ? legacy_delete : NULL;
    ops.on_update = l->on_update ? legacy_update : NULL;
    ops.on_ivfdisk_append = l->on_ivfdisk_append ? legacy_ivfdisk : NULL;
    return ops;
}

int wal_replay(const char *path, size_t expected_dimension,
               int (*on_insert)(void *ctx, const float *data, size_t dimension,
                                const char *metadata_key, const char *metadata_value),
               void *ctx, uint32_t expected_index_type) {
    if (on_insert == NULL) return -1;
    WalLegacy l = { ctx, on_insert, NULL, NULL, NULL, NULL };
    GV_WALReplayOps ops = legacy_ops(&l);
    return wal_replay_ops(path, expected_dimension, &ops, &l, expected_index_type);
}

int wal_replay_rich(const char *path, size_t expected_dimension,
                    int (*on_insert)(void *ctx, const float *data, size_t dimension,
                                     const char *const *metadata_keys, const char *const *metadata_values,
                                     size_t metadata_count),
                    int (*on_delete)(void *ctx, size_t vector_index),
                    int (*on_update)(void *ctx, size_t vector_index, const float *data,
                                     size_t dimension, const char *const *metadata_keys,
                                     const char *const *metadata_values, size_t metadata_count),
                    int (*on_ivfdisk_append)(void *ctx, uint64_t head_id, uint64_t vector_id,
                                             const float *data, size_t dimension),
                    void *ctx, uint32_t expected_index_type) {
    if (on_insert == NULL) return -1;
    WalLegacy l = { ctx, NULL, on_insert, on_delete, on_update, on_ivfdisk_append };
    GV_WALReplayOps ops = legacy_ops(&l);
    return wal_replay_ops(path, expected_dimension, &ops, &l, expected_index_type);
}

int wal_apply_record_buffer(const uint8_t *record, size_t len, int has_crc,
                            size_t expected_dimension,
                            int (*on_insert)(void *ctx, const float *data, size_t dimension,
                                             const char *const *metadata_keys,
                                             const char *const *metadata_values,
                                             size_t metadata_count),
                            int (*on_delete)(void *ctx, size_t vector_index),
                            int (*on_update)(void *ctx, size_t vector_index,
                                             const float *data, size_t dimension,
                                             const char *const *metadata_keys,
                                             const char *const *metadata_values,
                                             size_t metadata_count),
                            int (*on_ivfdisk_append)(void *ctx, uint64_t head_id, uint64_t vector_id,
                                                     const float *data, size_t dimension),
                            void *ctx) {
    WalLegacy l = { ctx, NULL, on_insert, on_delete, on_update, on_ivfdisk_append };
    GV_WALReplayOps ops = legacy_ops(&l);
    return wal_apply_record_ops(record, len, has_crc, expected_dimension, &ops, &l) == 0 ? 0 : -1;
}

typedef struct {
    FILE *out;
    size_t index;
} WalDump;

/** @brief Print metadata pairs and end the line. */
static int dump_meta(const WalDump *d, const char *const *keys, const char *const *values, size_t count) {
    for (size_t i = 0; i < count; i++) fprintf(d->out, " meta[%s]=%s", keys[i], values[i]);
    fprintf(d->out, "\n");
    return 0;
}

static int dump_insert(void *c, uint64_t slot, const float *data, size_t dimension,
                       const char *const *keys, const char *const *values, size_t count) {
    WalDump *d = (WalDump *)c;
    fprintf(d->out, "#%zu INSERT", d->index++);
    if (slot != GV_WAL_SLOT_NONE) fprintf(d->out, " slot=%llu", (unsigned long long)slot);
    char fb[96];
    gv_snprintf_c(fb, sizeof(fb), " dim=%zu first=%.6f", dimension, data[0]);
    fputs(fb, d->out);
    if (dimension > 1) {
        gv_snprintf_c(fb, sizeof(fb), " second=%.6f", data[1]);
        fputs(fb, d->out);
    }
    return dump_meta(d, keys, values, count);
}

static int dump_delete(void *c, size_t idx) {
    WalDump *d = (WalDump *)c;
    fprintf(d->out, "#%zu DELETE index=%zu\n", d->index++, idx);
    return 0;
}

static int dump_update(void *c, size_t idx, const float *data, size_t dimension,
                       const char *const *keys, const char *const *values, size_t count) {
    WalDump *d = (WalDump *)c;
    char fb[128];
    gv_snprintf_c(fb, sizeof(fb), "#%zu UPDATE index=%zu dim=%zu first=%.6f", d->index++, idx,
                  dimension, data[0]);
    fputs(fb, d->out);
    return dump_meta(d, keys, values, count);
}

static int dump_ivfdisk(void *c, uint64_t head, uint64_t vid, const float *data, size_t dimension) {
    WalDump *d = (WalDump *)c;
    (void)data;
    fprintf(d->out, "#%zu IVFDISK_APPEND head=%llu vector=%llu dim=%zu\n", d->index++,
            (unsigned long long)head, (unsigned long long)vid, dimension);
    return 0;
}

static int dump_sparse_insert(void *c, uint64_t slot, const uint32_t *indices, const float *values,
                              size_t nnz, const char *const *keys, const char *const *vals,
                              size_t count) {
    WalDump *d = (WalDump *)c;
    (void)indices;
    (void)values;
    fprintf(d->out, "#%zu SPARSE_INSERT slot=%llu nnz=%zu", d->index++, (unsigned long long)slot, nnz);
    return dump_meta(d, keys, vals, count);
}

static int dump_sparse_meta(void *c, uint64_t slot, const char *const *keys,
                            const char *const *vals, size_t count) {
    WalDump *d = (WalDump *)c;
    fprintf(d->out, "#%zu SPARSE_META slot=%llu", d->index++, (unsigned long long)slot);
    return dump_meta(d, keys, vals, count);
}

static int dump_compact(void *c, uint64_t rows, const uint8_t *runs, size_t len) {
    WalDump *d = (WalDump *)c;
    (void)runs;
    fprintf(d->out, "#%zu COMPACT rows=%llu bytes=%zu\n", d->index++, (unsigned long long)rows, len);
    return 0;
}

int wal_dump(const char *path, size_t expected_dimension, uint32_t expected_index_type, FILE *out) {
    if (path == NULL || expected_dimension == 0 || out == NULL) return -1;
    FILE *f = fopen(path, "rb");
    if (f == NULL) return (errno == ENOENT) ? 0 : -1;
    uint32_t version = 0, file_index = 0;
    int hdr = wal_read_header(f, expected_dimension, expected_index_type, &version, &file_index, NULL, NULL, NULL);
    fclose(f);
    if (hdr != 0) return -1;
    fprintf(out, "WAL %s: version=%u dimension=%zu index_type=%u\n", path, version,
            expected_dimension, file_index);
    WalDump d = { out, 0 };
    GV_WALReplayOps ops = { dump_insert, dump_delete, dump_update, dump_ivfdisk,
                            dump_sparse_insert, dump_sparse_meta, dump_compact };
    return wal_replay_ops(path, expected_dimension, &ops, &d, expected_index_type);
}

void wal_close(GV_WAL *wal) {
    if (wal == NULL) {
        return;
    }
    pthread_mutex_lock(&g_wal_registry_lock);
    GV_WAL *head = __atomic_load_n(&g_wal_registry, __ATOMIC_ACQUIRE);
    if (head == wal) {
        __atomic_store_n(&g_wal_registry, wal->next_open, __ATOMIC_RELEASE);
    } else {
        for (GV_WAL *w = head; w != NULL; w = w->next_open) {
            if (w->next_open == wal) {
                w->next_open = wal->next_open;
                break;
            }
        }
    }
    pthread_mutex_unlock(&g_wal_registry_lock);
    wal_flusher_stop(wal);
    (void)wal_settle_rotation(wal);
    if (wal->sealed) fclose(wal->sealed);
    if (wal->file) {
        wal_sync(wal->file);
        fclose(wal->file);
    }
    pthread_cond_destroy(&wal->flush_cond);
    pthread_cond_destroy(&wal->gc_cond);
    pthread_mutex_destroy(&wal->gc_lock);
    pthread_rwlock_destroy(&wal->sync_lock);
    wal_index_drop_locked(wal);
    pthread_mutex_destroy(&wal->index_lock);
    gv_free(wal->path);
    gv_free(wal);
}

#define WAL_CKPT_GEN_MAGIC 0x434B5047u

uint64_t wal_read_ckpt_gen(const char *wal_path) {
    char path[4200];
    if (!wal_path) return 0;
    if (snprintf(path, sizeof(path), "%s.ckptgen", wal_path) >= (int)sizeof(path)) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    uint32_t magic = 0;
    uint64_t gen = 0;
    int ok = (read_u32(f, &magic) == 0 && magic == WAL_CKPT_GEN_MAGIC && read_u64(f, &gen) == 0);
    fclose(f);
    return ok ? gen : 0;
}

int wal_reset(const char *path) {
    if (path == NULL) {
        return -1;
    }
    FILE *f = fopen(path, "wb");
    if (f == NULL) {
        return (errno == ENOENT) ? 0 : -1;
    }
    fclose(f);
    return 0;
}

/** @brief Open a WAL file read-only and report its header geometry. */
static FILE *wal_open_records(const char *path, int *has_crc, uint64_t *start, uint64_t *end) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    uint32_t version = 0;
    if (wal_read_header(f, 0, 0, &version, NULL, NULL, NULL, NULL) != 0 || wal_fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long long e = wal_ftell(f);
    if (e < 0) {
        fclose(f);
        return NULL;
    }
    *has_crc = version >= 2;
    *start = wal_header_size(version);
    *end = (uint64_t)e;
    return f;
}

/** @brief Count the records from @p *pos, which moves behind the last good one. */
static uint64_t wal_count_records(FILE *f, uint64_t *pos, uint64_t end, int has_crc) {
    uint64_t n = 0, len = 0;
    WalWindow w = { .f = f, .end = end };
    for (; *pos < end && wal_record_extent(&w, *pos, 0, has_crc, &len) == 0; *pos += len) n++;
    gv_free(w.buf);
    return n;
}

/** @brief Entries in the live file, reading only the records appended since the last call. */
static uint64_t wal_count_own(GV_WAL *wal) {
    pthread_mutex_lock(&wal->index_lock);
    uint64_t n = wal->index_built ? wal->offset_count : wal->counted, at = wal->counted_to, cuts = wal->cuts;
    uint64_t upto = wal->index_built ? 0 : wal->bytes;
    pthread_mutex_unlock(&wal->index_lock);
    if (at >= upto) return n;
    int has_crc = 0;
    uint64_t pos = 0, end = 0;
    if (wal->file != NULL) (void)fflush(wal->file);
    FILE *f = wal_open_records(wal->path, &has_crc, &pos, &end);
    if (f == NULL) return n;
    if (end > upto) end = upto;
    if (at > pos) pos = at;
    n += wal_count_records(f, &pos, end, has_crc);
    fclose(f);
    pthread_mutex_lock(&wal->index_lock);
    if (cuts == wal->cuts) {
        wal->counted = n;
        wal->counted_to = pos;
    }
    pthread_mutex_unlock(&wal->index_lock);
    return n;
}

/** @brief Atomically replace the WAL with an empty header-only log for @p gen; caller holds sync_lock exclusively. */
static int wal_truncate_locked(GV_WAL *wal, uint64_t gen) {
    GV_AtomicFile af;
    FILE *f = gv_atomic_open(&af, wal->path);
    if (f == NULL) {
        return -1;
    }
    WalLineage from = {.first_entry = wal->first_entry + wal_count_own(wal)};
    int ok = wal_write_header(f, GV_WAL_VERSION, wal->dimension, wal->index_type, gen) == 0 &&
             wal_put_lineage(f, from) == 0;
    if (wal->file != NULL) {
        fclose(wal->file);
    }
    int committed = gv_atomic_commit(&af, ok) == 0;
    wal->file = fopen(wal->path, "rb+");
    if (wal->file == NULL) {
        wal_mark_failed(wal);
        return -1;
    }
    if (!committed) {
        (void)wal_fseek(wal->file, (long long)wal_mark(wal), SEEK_SET);
        return -1;
    }
    wal->version = GV_WAL_VERSION;
    wal->gen = gen;
    wal->since_sync = 0;
    __atomic_store_n(&wal->failed, 0, __ATOMIC_SEQ_CST);
    (void)wal_fseek(wal->file, 0, SEEK_END);
    long long end = wal_ftell(wal->file);
    pthread_mutex_lock(&wal->index_lock);
    wal->bytes = end > 0 ? (uint64_t)end : 0;
    wal->offset_count = 0;
    wal->first_entry = from.first_entry;
    wal->counted = wal->counted_to = 0;
    pthread_mutex_unlock(&wal->index_lock);
    wal->alloc_end = wal->bytes;

    char sidecar[4200];
    if (snprintf(sidecar, sizeof(sidecar), "%s.ckptgen", wal->path) < (int)sizeof(sidecar)) {
        (void)remove(sidecar);
    }
    return 0;
}

int wal_truncate_gen(GV_WAL *wal, uint64_t gen) {
    if (wal == NULL || wal->path == NULL) {
        return -1;
    }
    (void)wal_settle_rotation(wal);
    pthread_rwlock_wrlock(&wal->sync_lock);
    int rc = wal_truncate_locked(wal, gen);
    if (rc != 0) wal_mark_failed(wal);
    pthread_rwlock_unlock(&wal->sync_lock);
    if (rc != 0) return rc;
    pthread_mutex_lock(&wal->gc_lock);
    if (wal->sealed != NULL) fclose(wal->sealed);
    wal->sealed = NULL;
    pthread_mutex_unlock(&wal->gc_lock);
    wal_mark_durable(wal);
    return 0;
}

int wal_truncate(GV_WAL *wal) {
    if (wal == NULL) {
        return -1;
    }
    return wal_truncate_gen(wal, wal->gen);
}

int wal_segment_path(const char *path, uint64_t gen, char *out, size_t size) {
    int n = path != NULL ? snprintf(out, size, "%s.g%llu", path, (unsigned long long)gen) : -1;
    return n > 0 && (size_t)n < size ? 0 : -1;
}

int wal_segment_exists(const char *path, uint64_t gen) {
    char seg[4200];
    return wal_segment_path(path, gen, seg, sizeof(seg)) == 0 && access(seg, F_OK) == 0;
}

void wal_drop_segments(const char *path, uint64_t gen) {
    char seg[4200];
    uint64_t from = gen;
    while (from > 0 && wal_segment_exists(path, from - 1)) from--;
    for (; from < gen; from++)
        if (wal_segment_path(path, from, seg, sizeof(seg)) == 0) (void)remove(seg);
}

int wal_segment_info(const char *path, uint64_t *gen, uint64_t *prev_end, uint64_t *durable, uint64_t *first_entry) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) return -1;
    uint32_t version = 0;
    WalLineage from;
    int rc = wal_read_header(f, 0, 0, &version, NULL, gen, durable, &from);
    if (rc == 0 && prev_end != NULL) *prev_end = from.prev_end;
    if (rc == 0 && first_entry != NULL) *first_entry = from.first_entry;
    fclose(f);
    return rc;
}

int wal_file_shape(const char *path, uint32_t *dimension, uint32_t *index_type) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) return -1;
    int rc = wal_read_header(f, 0, 0, NULL, index_type, NULL, NULL, NULL);
    if (rc == 0 && (fseek(f, 8, SEEK_SET) != 0 || read_u32(f, dimension) != 0)) rc = -1;
    fclose(f);
    return rc;
}

int wal_start_after(const char *path, size_t dimension, uint32_t index_type, uint64_t gen, uint64_t prev_end) {
    GV_AtomicFile af;
    char seg[4200];
    WalLineage from = {.prev_end = prev_end};
    if (path == NULL) return -1;
    if (gen > 0 && wal_segment_path(path, gen - 1, seg, sizeof(seg)) == 0 && access(seg, F_OK) == 0) {
        if (wal_segment_info(seg, NULL, NULL, NULL, &from.first_entry) != 0) return -1;
        from.first_entry += wal_count_entries(seg);
    }
    FILE *f = gv_atomic_open(&af, path);
    if (f == NULL) return -1;
    int ok = wal_write_header(f, GV_WAL_VERSION, dimension, index_type, gen) == 0 && wal_put_lineage(f, from) == 0;
    return gv_atomic_commit(&af, ok);
}

int wal_rotate_prepare(GV_WAL *wal) {
    char next[4200];
    if (wal == NULL || wal_writes_blocked(wal) || snprintf(next, sizeof(next), "%s.next", wal->path) >= (int)sizeof(next)) return -1;
    if (wal_settle_rotation(wal) != 0 || wal_sync_upto(wal, wal_seq(wal)) != 0) return -1;
    FILE *f = fopen(next, "wb");
    if (f == NULL) return -1;
    int rc = wal_write_header(f, GV_WAL_VERSION, wal->dimension, wal->index_type, wal->gen + 1);
    if (rc == 0) rc = wal_sync(f);
    if (fclose(f) != 0) rc = -1;
    if (rc != 0) (void)remove(next);
    (void)wal_count_own(wal);
    return rc;
}

int wal_rotate(GV_WAL *wal) {
    char next[4200], seg[4200];
    if (wal == NULL || wal_writes_blocked(wal) || wal->sealed != NULL || fflush(wal->file) != 0 ||
        snprintf(next, sizeof(next), "%s.next", wal->path) >= (int)sizeof(next) ||
        wal_segment_path(wal->path, wal->gen, seg, sizeof(seg)) != 0)
        return -1;
    uint64_t end = wal->bytes;
    FILE *f = fopen(next, "rb+");
    if (f == NULL) return -1;
    WalLineage from = {.prev_end = end, .first_entry = wal->first_entry + wal_count_own(wal)};
    if (wal_put_lineage(f, from) != 0 || wal_fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return -1;
    }
#ifdef _WIN32
    fclose(f);
    pthread_rwlock_wrlock(&wal->sync_lock);
    int bad = wal_sync(wal->file) != 0;
    fclose(wal->file);
    wal->file = NULL;
    int moved = !bad && rename(wal->path, seg) == 0;
    if (moved && rename(next, wal->path) != 0) {
        (void)rename(seg, wal->path);
        moved = 0;
    }
    f = wal->file = fopen(wal->path, "rb+");
    if (f != NULL) (void)wal_fseek(f, moved ? 0 : (long long)end, moved ? SEEK_END : SEEK_SET);
    pthread_rwlock_unlock(&wal->sync_lock);
    if (f == NULL) wal_mark_failed(wal);
    if (!moved || f == NULL) return -1;
#else
    if (rename(wal->path, seg) != 0) {
        fclose(f);
        return -1;
    }
    if (rename(next, wal->path) != 0) {
        fclose(f);
        if (rename(seg, wal->path) != 0) wal_mark_failed(wal);
        return -1;
    }
#endif
    pthread_mutex_lock(&wal->gc_lock);
    pthread_mutex_lock(&wal->index_lock);
#ifndef _WIN32
    wal->sealed = wal->file;
    wal->sealed_end = end;
    wal->sealed_version = wal->version;
    wal->file = f;
#endif
    wal->version = GV_WAL_VERSION;
    wal->gen += 1;
    wal->rotations += 1;
    wal->since_sync = 0;
    wal->bytes = wal->alloc_end = wal->dbytes = wal_header_size(GV_WAL_VERSION);
    wal->offset_count = 0;
    wal->first_entry = from.first_entry;
    wal->counted = wal->counted_to = 0;
    pthread_mutex_unlock(&wal->index_lock);
    pthread_mutex_unlock(&wal->gc_lock);
    return 0;
}

uint64_t wal_generation(const GV_WAL *wal) {
    return wal != NULL ? wal->gen : 0;
}

uint64_t wal_size(const GV_WAL *wal) {
    if (wal == NULL || wal->file == NULL) {
        return 0;
    }
    return wal_mark(wal);
}

/** @brief Build the record-offset index of an open WAL by scanning its file once. */
static void wal_index_build_locked(GV_WAL *wal) {
    int has_crc = 0;
    uint64_t pos = 0, end = 0;
    FILE *f = wal_open_records(wal->path, &has_crc, &pos, &end);
    if (!f) return;
    if (end > wal->bytes) end = wal->bytes;
    wal->index_built = 1;
    WalWindow w = { .f = f, .end = end };
    while (wal->index_built && pos < end) {
        uint64_t len = 0;
        if (wal_record_extent(&w, pos, 0, has_crc, &len) != 0) break;
        wal_index_push_locked(wal, pos);
        pos += len;
    }
    gv_free(w.buf);
    fclose(f);
}

/** @brief The WAL open in this process at @p path, or NULL; caller holds g_wal_registry_lock. */
static GV_WAL *wal_find_open_locked(const char *path) {
    GV_WAL *w = __atomic_load_n(&g_wal_registry, __ATOMIC_ACQUIRE);
    while (w != NULL && strcmp(w->path, path) != 0) w = w->next_open;
    return w;
}

/**
 * @brief Resolve entry @p entry_index of the in-process WAL open at @p path via its offset index.
 * @return 1 when the WAL is open here (with *out_found set), 0 when it is not open in-process.
 */
static int wal_index_lookup(const char *path, uint64_t entry_index, uint64_t *out_count,
                            uint64_t *out_offset, size_t *out_len, int *out_found) {
    int open_here = 0;
    *out_found = 0;
    pthread_mutex_lock(&g_wal_registry_lock);
    GV_WAL *w = wal_find_open_locked(path);
    if (w != NULL) {
        pthread_mutex_lock(&w->index_lock);
        if (!w->index_built) wal_index_build_locked(w);
        if (w->index_built) {
            open_here = 1;
            *out_count = w->offset_count;
            if (entry_index < w->offset_count) {
                uint64_t end = entry_index + 1 < w->offset_count ? w->offsets[entry_index + 1]
                                                                 : w->bytes;
                *out_offset = w->offsets[entry_index];
                *out_len = (size_t)(end - w->offsets[entry_index]);
                *out_found = 1;
            }
        }
        pthread_mutex_unlock(&w->index_lock);
    }
    pthread_mutex_unlock(&g_wal_registry_lock);
    return open_here;
}

/** Offset index of a WAL that is not open in this process. */
typedef struct {
    char *path;
    uint64_t size;
    uint64_t ino;
    int64_t mtime_ns;
    int64_t ctime_ns;
    FILE *f;
    uint64_t *offsets;
    size_t count;
    size_t cap;
    uint64_t good_end;
    uint32_t stamp;
    int has_crc;
    int ready;
} WalClosedLog;

static _Thread_local WalClosedLog tls_wal_closed;
static _Thread_local int tls_wal_closed_armed;

/** @brief Release this thread's closed-WAL index. */
static void wal_closed_release(void *unused) {
    (void)unused;
    if (tls_wal_closed.f != NULL) fclose(tls_wal_closed.f);
    gv_free(tls_wal_closed.offsets);
    gv_free(tls_wal_closed.path);
    memset(&tls_wal_closed, 0, sizeof(tls_wal_closed));
}

GV_TLS_KEY_DEFINE(wal_closed_key, wal_closed_once, wal_closed_key_make, wal_closed_release)

/** @brief Drop the cached closed-WAL index so the next lookup rebuilds it. */
static void wal_closed_drop(void) {
    wal_closed_release(NULL);
}

/** @brief Remember to free the closed-WAL cache when this thread exits. */
static void wal_closed_arm(void) {
    if (tls_wal_closed_armed) return;
    GV_TLS_KEY_ENSURE(wal_closed_once, wal_closed_key_make);
    pthread_setspecific(wal_closed_key, (void *)1);
    tls_wal_closed_armed = 1;
}

/** @brief File identity of a sealed log versus a replaced file at the same path. */
static int wal_file_id(const char *path, uint64_t *size, uint64_t *ino, int64_t *mtime_ns,
                       int64_t *ctime_ns) {
    struct stat st;
    if (stat(path, &st) != 0) return -1;
    *size = (uint64_t)st.st_size;
    *ino = (uint64_t)st.st_ino;
#if defined(__APPLE__)
    *mtime_ns =
        (int64_t)st.st_mtimespec.tv_sec * 1000000000ll + (int64_t)st.st_mtimespec.tv_nsec;
    *ctime_ns =
        (int64_t)st.st_ctimespec.tv_sec * 1000000000ll + (int64_t)st.st_ctimespec.tv_nsec;
#elif defined(_WIN32)
    *mtime_ns = (int64_t)st.st_mtime * 1000000000ll;
    *ctime_ns = (int64_t)st.st_ctime * 1000000000ll;
#else
    *mtime_ns = (int64_t)st.st_mtim.tv_sec * 1000000000ll + (int64_t)st.st_mtim.tv_nsec;
    *ctime_ns = (int64_t)st.st_ctim.tv_sec * 1000000000ll + (int64_t)st.st_ctim.tv_nsec;
#endif
    return 0;
}

/** @brief Hash one cached record prefix so a same-length rewrite still misses. */
static int wal_closed_stamp_record(FILE *f, uint64_t start, uint64_t end, uint32_t *crc) {
    uint8_t buf[64];
    uint8_t meta[16];
    size_t n;
    if (end <= start) return -1;
    n = end - start < sizeof(buf) ? (size_t)(end - start) : sizeof(buf);
    if (wal_pread_full(f, buf, n, start) != 0) return -1;
    gv_put_u64(meta, start);
    gv_put_u64(meta + 8, end - start);
    *crc = gv_crc32_update(*crc, meta, sizeof(meta));
    *crc = gv_crc32_update(*crc, buf, n);
    return 0;
}

/** @brief Cached end of entry @p i, or @p good_end for the last one. */
static uint64_t wal_closed_end(const uint64_t *offsets, size_t count, uint64_t good_end, size_t i) {
    return i + 1 < count ? offsets[i + 1] : good_end;
}

/** @brief Fingerprint the header, sampled records, middle windows, and the tail after the last record. */
static int wal_closed_stamp(FILE *f, uint64_t size, uint64_t good_end, const uint64_t *offsets,
                            size_t count, uint32_t *stamp) {
    uint8_t hdr[GV_WAL_HEADER_MAX];
    uint8_t tail[GV_WAL_HEADER_MAX];
    uint8_t win[64];
    uint8_t meta[16];
    uint32_t crc = gv_crc32_init();
    size_t peek, ntail = 0, ns, s;
    if (f == NULL || stamp == NULL || size < 12 || good_end > size) return -1;
    peek = size < sizeof(hdr) ? (size_t)size : sizeof(hdr);
    if (wal_pread_full(f, hdr, peek, 0) != 0) return -1;
    if (good_end < size) {
        ntail = size - good_end < sizeof(tail) ? (size_t)(size - good_end) : sizeof(tail);
        if (wal_pread_full(f, tail, ntail, good_end) != 0) return -1;
    }
    gv_put_u64(meta, size);
    gv_put_u64(meta + 8, good_end);
    crc = gv_crc32_update(crc, hdr, peek);
    crc = gv_crc32_update(crc, meta, sizeof(meta));
    if (ntail) crc = gv_crc32_update(crc, tail, ntail);
    if (count > 0) {
        if (offsets == NULL) return -1;
        ns = count < 8 ? count : 8;
        for (s = 0; s < ns; s++) {
            size_t i = ns == count ? s : (ns == 1 ? 0 : s * (count - 1) / (ns - 1));
            uint64_t start = offsets[i];
            uint64_t end = wal_closed_end(offsets, count, good_end, i);
            if (wal_closed_stamp_record(f, start, end, &crc) != 0) return -1;
        }
        if (good_end > offsets[0]) {
            uint64_t span = good_end - offsets[0];
            for (s = 1; s <= 4; s++) {
                uint64_t at = offsets[0] + span * (uint64_t)s / 5u;
                size_t n = good_end - at < sizeof(win) ? (size_t)(good_end - at) : sizeof(win);
                if (n == 0) continue;
                if (wal_pread_full(f, win, n, at) != 0) return -1;
                crc = gv_crc32_update(crc, win, n);
            }
        }
    }
    *stamp = gv_crc32_finish(crc);
    return 0;
}

/** @brief Record the start of one closed-WAL entry; 0 or -1. */
static int wal_closed_push(WalClosedLog *c, uint64_t offset) {
    if (c->count == c->cap) {
        size_t cap = c->cap ? c->cap * 2 : 1024;
        uint64_t *grown = (uint64_t *)gv_realloc(c->offsets, cap * sizeof(uint64_t));
        if (grown == NULL) return -1;
        c->offsets = grown;
        c->cap = cap;
    }
    c->offsets[c->count++] = offset;
    return 0;
}

#ifdef _WIN32
static int wal_closed_index_ok(void);
#endif

/** @brief Build this thread's offset index of the closed WAL at @p path; 0 or -1. */
static int wal_closed_ensure(const char *path) {
    uint64_t size = 0, ino = 0;
    int64_t mtime_ns = 0, ctime_ns = 0;
    wal_closed_arm();
    if (wal_file_id(path, &size, &ino, &mtime_ns, &ctime_ns) != 0) {
        wal_closed_drop();
        return -1;
    }
    if (tls_wal_closed.ready && tls_wal_closed.f != NULL && tls_wal_closed.path != NULL &&
        strcmp(tls_wal_closed.path, path) == 0 && tls_wal_closed.size == size &&
        tls_wal_closed.ino == ino && tls_wal_closed.mtime_ns == mtime_ns &&
        tls_wal_closed.ctime_ns == ctime_ns) {
        uint32_t stamp = 0;
        int keep = wal_closed_stamp(tls_wal_closed.f, size, tls_wal_closed.good_end,
                                    tls_wal_closed.offsets, tls_wal_closed.count, &stamp) == 0 &&
                   stamp == tls_wal_closed.stamp;
#ifdef _WIN32
        if (keep) keep = wal_closed_index_ok();
#endif
        if (keep) return 0;
    }
    wal_closed_drop();
    wal_closed_arm();
    int has_crc = 0;
    uint64_t pos = 0, end = 0;
    FILE *f = wal_open_records(path, &has_crc, &pos, &end);
    if (f == NULL) return -1;
    tls_wal_closed.path = gv_strdup(path);
    if (tls_wal_closed.path == NULL) {
        fclose(f);
        return -1;
    }
    WalWindow w = { .f = f, .end = end };
    tls_wal_closed.f = f;
    tls_wal_closed.size = size;
    tls_wal_closed.ino = ino;
    tls_wal_closed.mtime_ns = mtime_ns;
    tls_wal_closed.ctime_ns = ctime_ns;
    tls_wal_closed.has_crc = has_crc;
    while (pos < end) {
        uint64_t len = 0;
        if (wal_record_extent(&w, pos, 0, has_crc, &len) != 0) break;
        if (wal_closed_push(&tls_wal_closed, pos) != 0) {
            gv_free(w.buf);
            wal_closed_drop();
            return -1;
        }
        pos += len;
    }
    int failed = w.failed;
    gv_free(w.buf);
    if (failed) {
        wal_closed_drop();
        return -1;
    }
    tls_wal_closed.good_end = pos;
    if (wal_closed_stamp(f, size, pos, tls_wal_closed.offsets, tls_wal_closed.count,
                         &tls_wal_closed.stamp) != 0) {
        wal_closed_drop();
        return -1;
    }
    tls_wal_closed.ready = 1;
    return 0;
}

/** @brief 1 when the cached record at @p entry_index still has the indexed length. */
static int wal_closed_span_ok(uint64_t entry_index) {
    uint64_t offset, next, len = 0;
    WalWindow w;
    int ok;
    if (entry_index >= tls_wal_closed.count || tls_wal_closed.f == NULL) return 0;
    offset = tls_wal_closed.offsets[entry_index];
    next = wal_closed_end(tls_wal_closed.offsets, tls_wal_closed.count, tls_wal_closed.good_end,
                          (size_t)entry_index);
    if (next <= offset) return 0;
    memset(&w, 0, sizeof(w));
    w.f = tls_wal_closed.f;
    w.end = tls_wal_closed.size;
    w.pread = 1;
    w.point = 1;
    w.ahead = 64;
    ok = wal_record_extent(&w, offset, 0, tls_wal_closed.has_crc, &len) == 0 && len == next - offset;
    gv_free(w.buf);
    return ok;
}

#ifdef _WIN32
/** @brief 1 when every cached closed-WAL span still matches the file, including the tail. */
static int wal_closed_index_ok(void) {
    WalWindow w;
    uint64_t pos, len = 0;
    size_t i;
    int ok = 1;

    if (!tls_wal_closed.ready || tls_wal_closed.f == NULL) return 0;
    memset(&w, 0, sizeof(w));
    w.f = tls_wal_closed.f;
    w.end = tls_wal_closed.size;
    w.pread = 1;
    if (tls_wal_closed.count == 0) {
        pos = tls_wal_closed.good_end;
        if (pos < w.end && wal_record_extent(&w, pos, 0, tls_wal_closed.has_crc, &len) == 0) ok = 0;
        gv_free(w.buf);
        return ok;
    }
    if (tls_wal_closed.offsets == NULL) return 0;
    pos = tls_wal_closed.offsets[0];
    for (i = 0; ok && i < tls_wal_closed.count; i++) {
        uint64_t next = wal_closed_end(tls_wal_closed.offsets, tls_wal_closed.count,
                                       tls_wal_closed.good_end, i);
        if (tls_wal_closed.offsets[i] != pos || next <= pos) {
            ok = 0;
            break;
        }
        len = 0;
        if (wal_record_extent(&w, pos, 0, tls_wal_closed.has_crc, &len) != 0 || len != next - pos) {
            ok = 0;
            break;
        }
        pos += len;
    }
    if (ok && pos != tls_wal_closed.good_end) ok = 0;
    if (ok && pos < w.end) {
        len = 0;
        if (wal_record_extent(&w, pos, 0, tls_wal_closed.has_crc, &len) == 0) ok = 0;
    }
    gv_free(w.buf);
    return ok;
}
#endif

/** @brief Copy closed-WAL entry @p entry_index into a gv_alloc'd buffer; 0 or -1. */
static int wal_closed_read(const char *path, uint64_t entry_index, uint8_t *out_type, uint8_t **out_buf,
                           size_t *out_len) {
    uint64_t offset, next;
    size_t len;
    uint8_t *buf;
    if (wal_closed_ensure(path) != 0 || entry_index >= tls_wal_closed.count) return -1;
    if (!wal_closed_span_ok(entry_index)) {
        wal_closed_drop();
        if (wal_closed_ensure(path) != 0 || entry_index >= tls_wal_closed.count) return -1;
        if (!wal_closed_span_ok(entry_index)) return -1;
    }
    offset = tls_wal_closed.offsets[entry_index];
    next = wal_closed_end(tls_wal_closed.offsets, tls_wal_closed.count, tls_wal_closed.good_end,
                          (size_t)entry_index);
    if (next <= offset) return -1;
    len = (size_t)(next - offset);
    buf = (uint8_t *)gv_alloc(len);
    if (buf == NULL || wal_pread_full(tls_wal_closed.f, buf, len, offset) != 0) {
        gv_free(buf);
        return -1;
    }
    *out_buf = buf;
    *out_len = len;
    if (out_type) *out_type = buf[0];
    return 0;
}

uint64_t wal_count_entries(const char *path) {
    if (!path) return 0;

    uint64_t count = 0, offset = 0;
    size_t len = 0;
    int found = 0;
    if (wal_index_lookup(path, UINT64_MAX, &count, &offset, &len, &found)) return count;
    return wal_closed_ensure(path) == 0 ? tls_wal_closed.count : 0;
}

int wal_read_entry_at(const char *path, uint64_t entry_index, uint8_t *out_type,
                      uint8_t **out_buf, size_t *out_len) {
    if (!path || !out_buf || !out_len) return -1;
    *out_buf = NULL;
    *out_len = 0;
    if (out_type) *out_type = 0;

    uint64_t count = 0, offset = 0;
    size_t len = 0;
    int found = 0;
    int indexed = wal_index_lookup(path, entry_index, &count, &offset, &len, &found);
    if (indexed && !found) return -1;
    if (!indexed) return wal_closed_read(path, entry_index, out_type, out_buf, out_len);

    int has_crc = 0;
    uint64_t pos = 0, end = 0;
    FILE *f = wal_open_records(path, &has_crc, &pos, &end);
    (void)has_crc;
    if (!f) return -1;
    if (len == 0 || wal_fseek(f, (long long)offset, SEEK_SET) != 0) {
        fclose(f);
        return -1;
    }

    uint8_t *buf = (uint8_t *)gv_alloc(len);
    if (!buf) {
        fclose(f);
        return -1;
    }
    if (fread(buf, 1, len, f) != len) {
        gv_free(buf);
        fclose(f);
        return -1;
    }
    fclose(f);
    *out_buf = buf;
    *out_len = len;
    if (out_type) *out_type = buf[0];
    return 0;
}

/** @brief Entries logged before the live log at @p path. */
static uint64_t wal_first_entry(const char *path) {
    uint64_t first = 0;
    pthread_mutex_lock(&g_wal_registry_lock);
    GV_WAL *w = wal_find_open_locked(path);
    if (w != NULL) {
        pthread_mutex_lock(&w->index_lock);
        first = w->first_entry;
        pthread_mutex_unlock(&w->index_lock);
    }
    pthread_mutex_unlock(&g_wal_registry_lock);
    if (w == NULL) (void)wal_segment_info(path, NULL, NULL, NULL, &first);
    return first;
}

/** @brief Name and first entry of the log sealed just before the live one at @p path; 0, or -1 when it is not kept. */
static int wal_sealed_before(const char *path, char *seg, size_t size, uint64_t *first) {
    uint64_t gen = 0;
    return wal_segment_info(path, &gen, NULL, NULL, NULL) == 0 && gen > 0 && wal_segment_path(path, gen - 1, seg, size) == 0
               ? wal_segment_info(seg, NULL, NULL, NULL, first) : -1;
}

void wal_positions(const char *path, uint64_t *first, uint64_t *end) {
    char seg[4200];
    uint64_t from = 0, n = 0;
    if (path != NULL) {
        do {
            from = wal_first_entry(path);
            n = wal_count_entries(path);
        } while (from != wal_first_entry(path));
    }
    if (first != NULL && (path == NULL || wal_sealed_before(path, seg, sizeof(seg), first) != 0)) *first = from;
    if (end != NULL) *end = from + n;
}

/** @brief Read entry @p pos from the log sealed just before the live one; 0, or 1 when that log is not kept. */
static int wal_read_sealed(const char *path, uint64_t pos, uint8_t *out_type, uint8_t **out_buf, size_t *out_len) {
    char seg[4200];
    uint64_t first = 0;
    if (wal_sealed_before(path, seg, sizeof(seg), &first) != 0 || pos < first) return 1;
    return wal_read_entry_at(seg, pos - first, out_type, out_buf, out_len) == 0 ? 0 : 1;
}

int wal_read_position(const char *path, uint64_t pos, uint8_t *out_type, uint8_t **out_buf, size_t *out_len) {
    if (path == NULL || out_buf == NULL || out_len == NULL) return -1;
    for (;;) {
        uint64_t first = wal_first_entry(path);
        int rc = pos < first ? wal_read_sealed(path, pos, out_type, out_buf, out_len)
                             : wal_read_entry_at(path, pos - first, out_type, out_buf, out_len);
        if (first == wal_first_entry(path)) return rc;
        gv_free(*out_buf);
        *out_buf = NULL;
    }
}

int wal_append_raw(GV_WAL *wal, const uint8_t *record, size_t len) {
    if (!wal || !wal->file || wal_writes_blocked(wal) || !record || len == 0) return -1;
    return wal_write_record(wal, record, len, 0);
}
