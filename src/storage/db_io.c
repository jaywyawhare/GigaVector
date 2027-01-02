#include <errno.h>
#include <stdint.h>
#include "core/compat.h"
#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#ifndef _WIN32
#include <unistd.h>
#endif
#include <sys/stat.h>

#include "core/types.h"
#include "core/memory.h"
#include "core/log.h"
#include "core/utils.h"
#include "storage/database.h"
#include "storage/db_internal.h"
#include "storage/db_text.h"
#include "storage/wal.h"
#include "storage/soa_storage.h"
#include "storage/soa_watch.h"
#include "search/distance.h"
#include "schema/metadata.h"
#include "multimodal/metadata_index.h"
#include "index/hnsw.h"
#include "index/ivfpq.h"
#include "index/kdtree.h"
#include "index/sparse_index.h"
#include "index/flat.h"
#include "index/ivfflat.h"
#include "index/ivfdisk.h"
#include "storage/posting_list.h"
#include "index/ivfsq8.h"
#include "index/ivfturboquant.h"
#include "index/pq.h"
#include "index/lsh.h"
#include "index/rabitq.h"
#include "features/json.h"
#include "core/scope.h"
#include "specialized/point_id.h"

int db_same_file(const char *a, const char *b) {
    if (strcmp(a, b) == 0) return 1;
#ifdef _WIN32
    char ra[_MAX_PATH], rb[_MAX_PATH];
    return _fullpath(ra, a, sizeof(ra)) && _fullpath(rb, b, sizeof(rb)) && _stricmp(ra, rb) == 0;
#else
    char *ra = realpath(a, NULL);
    char *rb = realpath(b, NULL);
    int same = ra != NULL && rb != NULL && strcmp(ra, rb) == 0;
    gv_libc_free(ra);
    gv_libc_free(rb);
    return same;
#endif
}

/** @brief Create a unique temp file next to @p out_path; returns it opened "wb" and its name in @p tmp. */
static FILE *db_open_temp(const char *out_path, char *tmp, size_t tmp_size) {
    if (snprintf(tmp, tmp_size, "%s.tmpXXXXXX", out_path) >= (int)tmp_size) return NULL;
#ifdef _WIN32
    if (_mktemp_s(tmp, strlen(tmp) + 1) != 0) return NULL;
    return fopen(tmp, "wbx");
#else
    int fd = mkstemp(tmp);
    if (fd < 0) return NULL;
    FILE *f = fdopen(fd, "wb");
    if (f == NULL) {
        close(fd);
        unlink(tmp);
    }
    return f;
#endif
}

void (*db_maint_step_hook)(const char *step) = NULL;

/** @brief Tell a test that the running snapshot or compaction reached @p step. */
void db_maint_step(const char *step) {
    if (db_maint_step_hook != NULL) db_maint_step_hook(step);
}

int db_ids_path(const char *filepath, uint64_t gen, char *out, size_t size) {
    int n = gen > 0 ? snprintf(out, size, "%s.ids.g%llu", filepath, (unsigned long long)gen) : -1;
    if (n > 0 && (size_t)n < size && access(out, F_OK) == 0) return 0;
    n = snprintf(out, size, "%s.ids", filepath);
    return n > 0 && (size_t)n < size ? 0 : -1;
}

#define DB_SAVED_FILES 3

/** Identity of a file on disk; all zero when it does not exist. */
typedef struct {
    uint64_t dev, ino, size, sec, nsec;
} DbFileId;

/** The last snapshot of a database's own file: the state it describes and the files it consists of. */
struct GV_DbSaved {
    uint64_t generation, unlogged;
    DbFileId files[DB_SAVED_FILES];
};

void db_mark_unlogged(GV_Database *db) { __atomic_add_fetch(&db->unlogged, 1, __ATOMIC_SEQ_CST); }

/** @brief Identify the snapshot at @p path and its id and text files; 0, or -1 when that is not possible. */
static int db_saved_files(const char *path, DbFileId out[DB_SAVED_FILES]) {
#ifdef _WIN32
    (void)path;
    (void)out;
    return -1;
#else
    static const char *const suffix[DB_SAVED_FILES] = {"", ".ids", ".text"};
    memset(out, 0, DB_SAVED_FILES * sizeof(*out));
    for (size_t i = 0; i < DB_SAVED_FILES; i++) {
        char p[1100];
        struct stat st;
        if (snprintf(p, sizeof(p), "%s%s", path, suffix[i]) >= (int)sizeof(p)) return -1;
        if (stat(p, &st) != 0) {
            if (i == 0 || errno != ENOENT) return -1;
            continue;
        }
#ifdef __APPLE__
        const struct timespec at = st.st_mtimespec;
#else
        const struct timespec at = st.st_mtim;
#endif
        out[i] = (DbFileId){(uint64_t)st.st_dev, (uint64_t)st.st_ino, (uint64_t)st.st_size, (uint64_t)at.tv_sec,
                            (uint64_t)at.tv_nsec};
    }
    return 0;
#endif
}

/** @brief 1 when the live log starts at the last snapshot and holds no record. */
static int db_log_is_empty(GV_Database *db) {
    pthread_mutex_lock(&db->wal_mutex);
    int empty = db->wal != NULL && !wal_is_failed(db->wal) && !wal_has_records(db->wal) &&
                wal_generation(db->wal) == __atomic_load_n(&db->checkpoint_gen, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&db->wal_mutex);
    return empty;
}

/** @brief Remember that the files of @p db describe the state at @p generation and @p unlogged, or forget on failure. */
static void db_saved_note(GV_Database *db, uint64_t generation, uint64_t unlogged) {
    struct GV_DbSaved now = {.generation = generation, .unlogged = unlogged};
    int ok = db->index_type != GV_INDEX_TYPE_IVFDISK && db->filepath != NULL && db_saved_files(db->filepath, now.files) == 0;
    if (ok && db->saved == NULL) db->saved = (struct GV_DbSaved *)gv_alloc(sizeof(now));
    if (ok && db->saved != NULL) {
        *db->saved = now;
        return;
    }
    gv_free(db->saved);
    db->saved = NULL;
}

void db_saved_opened(GV_Database *db) {
    if (db->snapshot != NULL && db->generation == 0 && db->unlogged == 0 && db_log_is_empty(db)) db_saved_note(db, 0, 0);
}

/** @brief 1 when the snapshot on disk already holds everything in @p db; caller holds maint_mutex. */
static int db_saved_current(GV_Database *db) {
    DbFileId files[DB_SAVED_FILES];
    if (db->saved == NULL) return 0;
    db_maint_read_lock(db);
    int same = db->generation == db->saved->generation &&
               __atomic_load_n(&db->unlogged, __ATOMIC_SEQ_CST) == db->saved->unlogged && db_log_is_empty(db);
    pthread_rwlock_unlock(&db->rwlock);
    return same && db_saved_files(db->filepath, files) == 0 && memcmp(files, db->saved->files, sizeof(files)) == 0;
}

/** One running snapshot. */
typedef struct {
    GV_Database *db;
    const char *path;
    char temp[1100];
    FILE *out;
    int paged;
    int checkpoint;          /**< The target is the database's own file, so the log restarts with it. */
    uint64_t gen;
    uint64_t generation;     /**< db->generation when the snapshot was taken. */
    uint64_t unlogged;       /**< db->unlogged when the save began. */
    int truncate;            /**< The log latched a write failure: restart it after publishing instead of sealing it now. */
    GV_PfWriter w;
    uint64_t synced;         /**< Bytes of the page file already forced to disk. */
    GV_PointIDView *ids;
    int ids_taken;
    GV_SoAWatch watch;
    int watching;
    GV_HNSWSnapshot hnsw;
    uint8_t *deleted;        /**< Tombstones when the snapshot was taken. */
    size_t deleted_cap;
    uint64_t *pending;       /**< Rows a committed transaction deleted but GC has not tombstoned. */
    size_t n_pending;
    GV_MetadataIndex *meta_index;
    GV_DbTextSnapshot text;
    GV_AtomicFile graph;     /**< DiskANN graph of the snapshot's rows, while its stream is open. */
} DbSave;

#define DB_SAVE_SYNC_BYTES ((uint64_t)8 << 20)
#define DB_SAVE_ID_ROWS 4096u

/** @brief Force the bytes written so far to disk so the log's group commits never queue behind them; 0 or -1. */
static int db_save_trickle(DbSave *s) {
    if (s->w.pos - s->synced < DB_SAVE_SYNC_BYTES) return 0;
    s->synced = s->w.pos;
#ifdef _WIN32
    return 0;
#else
    return fflush(s->out) == 0 && gv_fsync_file(s->out) == 0 ? 0 : -1;
#endif
}

/** @brief Exclude writers for one short read of the live rows. */
static void db_save_enter(void *ctx) {
    DbSave *s = (DbSave *)ctx;
    if (db_save_trickle(s) != 0) s->w.err = 1;
    db_maint_read_lock(s->db);
}

static void db_save_leave(void *ctx) { pthread_rwlock_unlock(&((DbSave *)ctx)->db->rwlock); }

/** @brief Collect the rows deleted by a committed transaction but not tombstoned yet; read lock held. 0 or -1. */
static int db_save_take_pending(DbSave *s, const GV_SoAStorage *rows) {
    size_t cap = 0;
    if (rows == NULL || __atomic_load_n(&s->db->commit_version, __ATOMIC_ACQUIRE) == 0) return 0;
    for (size_t i = 0; i < rows->count; i++) {
        if (soa_storage_is_deleted(rows, i) != 0 || soa_storage_delete_version(rows, i) == 0) continue;
        if (s->n_pending == cap) {
            cap = cap ? cap * 2 : 64;
            uint64_t *grown = (uint64_t *)gv_realloc(s->pending, cap * sizeof(uint64_t));
            if (grown == NULL) return -1;
            s->pending = grown;
        }
        s->pending[s->n_pending++] = i;
    }
    return 0;
}

/** @brief Room for the tombstones of @p rows rows, backed by pages already; 0 or -1. */
static int db_save_deleted_room(DbSave *s, size_t rows) {
    if (rows <= s->deleted_cap) return 0;
    gv_free(s->deleted);
    s->deleted_cap = 0;
    s->deleted = (uint8_t *)gv_alloc(rows);
    if (s->deleted == NULL) return -1;
    memset(s->deleted, 0, rows);
    s->deleted_cap = rows;
    return 0;
}

/** @brief Seal the log at this moment and settle which generation the snapshot gets; writers excluded. 0 or -1. */
static int db_save_seal_log(DbSave *s) {
    GV_Database *db = s->db;
    uint64_t last = __atomic_load_n(&db->checkpoint_gen, __ATOMIC_ACQUIRE);
    s->generation = db->generation;
    if (!s->checkpoint) return 0;
    if (db->wal == NULL) {
        s->gen = (last > db->log_gen ? last : db->log_gen) + 1;
        return 0;
    }
    pthread_mutex_lock(&db->wal_mutex);
    int rc = 0;
    if (wal_generation(db->wal) > last && !wal_has_records(db->wal) && !s->truncate) {
        s->gen = wal_generation(db->wal);
    } else {
        s->gen = wal_generation(db->wal) + 1;
        if (!s->truncate) rc = wal_rotate(db->wal);
        if (rc == 0) db->log_gen = s->gen;
    }
    if (rc == 0) db->total_wal_records = 0;
    pthread_mutex_unlock(&db->wal_mutex);
    return rc;
}

/** @brief Fix the moment the page-file snapshot describes; read lock held, so this has to be quick. 0 or -1. */
static int db_save_take_paged(DbSave *s, size_t recovered) {
    GV_Database *db = s->db;
    GV_SoAStorage *rows = db->soa_storage;
    db_recover_id_rows(db, recovered, rows->count);
    if (db_save_deleted_room(s, rows->count) != 0 || db_save_take_pending(s, rows) != 0 ||
        point_id_view_take(s->ids, db->id_map) != 0)
        return -1;
    s->ids_taken = 1;
    soa_storage_copy_deleted(rows, rows->count, s->deleted);
    if (db->index_type == GV_INDEX_TYPE_HNSW && gv_hnsw_snapshot_take(db->hnsw_index, &s->hnsw) != 0) return -1;
    if (db_save_seal_log(s) != 0) return -1;
    gv_pfw_begin(&s->w, GV_DB_SEC_HEADER, 64);
    gv_pfw_u32(&s->w, GV_DB_SNAPSHOT_MAGIC);
    gv_pfw_u32(&s->w, GV_DB_SNAPSHOT_PAGED_VERSION);
    gv_pfw_u32(&s->w, (uint32_t)db->dimension);
    gv_pfw_u64(&s->w, (uint64_t)db->count);
    gv_pfw_u64(&s->w, s->gen);
    gv_pfw_u32(&s->w, (uint32_t)db->index_type);
    if (db->index_type == GV_INDEX_TYPE_IVFDISK &&
        ivfdisk_save_section((const GV_IVFDiskIndex *)db->hnsw_index, &s->w, GV_DB_SEC_IVFDISK) != 0)
        return -1;
    s->watching = soa_watch_begin(rows, &s->watch, 1) == 0;
    return s->watching ? 0 : -1;
}

/** @brief Read a length-prefixed string at @p *at into @p buf, growing it; 0 or -1. */
static int db_save_str(const uint8_t *p, size_t len, size_t *at, char **buf, size_t *cap) {
    if (len - *at < 4) return -1;
    size_t n = gv_get_u32(p + *at);
    *at += 4;
    if (n > len - *at) return -1;
    if (n + 1 > *cap) {
        char *grown = (char *)gv_realloc(*buf, n + 1);
        if (grown == NULL) return -1;
        *buf = grown;
        *cap = n + 1;
    }
    memcpy(*buf, p + *at, n);
    (*buf)[n] = '\0';
    *at += n;
    return 0;
}

/** @brief Add one row's serialized metadata to the snapshot's own metadata index; 0 or -1. */
static int db_save_index_meta(void *ctx, size_t row, const uint8_t *p, size_t len) {
    DbSave *s = (DbSave *)ctx;
    if (s->deleted[row]) return 0;
    char *kv[2] = {NULL, NULL};
    size_t cap[2] = {0, 0}, at = 4;
    int rc = len >= 4 ? 0 : -1;
    for (uint32_t i = 0, n = rc == 0 ? gv_get_u32(p) : 0; rc == 0 && i < n; i++) {
        rc = db_save_str(p, len, &at, &kv[0], &cap[0]) == 0 && db_save_str(p, len, &at, &kv[1], &cap[1]) == 0 &&
             metadata_index_add(s->meta_index, kv[0], kv[1], row) == 0 ? 0 : -1;
        if (rc == 0) gv_db_text_snapshot_add(&s->text, row, kv[0], kv[1]);
    }
    gv_free(kv[0]);
    gv_free(kv[1]);
    return rc;
}

/** @brief Take a page-file snapshot under a short read lock, then write it while the database is in use; 0 or -1. */
static int db_save_paged(DbSave *s) {
    GV_Database *db = s->db;
    const GV_ReadGate gate = {db_save_enter, db_save_leave, s};
    db_link_catch_up(db);
    if (gv_pf_verify_all(db->snapshot) != 0 || gv_pfw_open(&s->w, s->out) != 0) return -1;
    size_t recovered = 0, rows = 0;
    do {
        db_maint_read_lock(db);
        rows = db->soa_storage->count;
        size_t to = rows - recovered < DB_SAVE_ID_ROWS ? rows : recovered + DB_SAVE_ID_ROWS;
        db_recover_id_rows(db, recovered, to);
        recovered = to;
        pthread_rwlock_unlock(&db->rwlock);
    } while (recovered < rows);
    s->ids = point_id_view_create(db->id_map);
    s->meta_index = metadata_index_create();
    if (s->ids == NULL || s->meta_index == NULL || db_save_deleted_room(s, rows + rows / 16 + 4096) != 0) return -1;
    if (s->checkpoint && !s->truncate && db->wal != NULL && wal_rotate_prepare(db->wal) != 0) return -1;
    db_maint_step("prepared");

    db_maint_read_lock(db);
    int rc = gv_db_text_snapshot_begin(&s->text, db) == 0 ? db_save_take_paged(s, recovered) : -1;
    pthread_rwlock_unlock(&db->rwlock);
    db_maint_step("taken");
    if (rc != 0) return -1;

    if (db->index_type == GV_INDEX_TYPE_HNSW) {
        db_link_until(db, s->hnsw.nodes);
        rc = gv_hnsw_snapshot_write(&s->hnsw, &s->watch, s->deleted, &gate, &s->w, db_save_index_meta, s);
    } else {
        gv_pfw_begin(&s->w, GV_DB_SEC_ROW_DELETED, 64);
        gv_pfw_write(&s->w, s->deleted, s->watch.rows);
        rc = soa_watch_write_sections(db->soa_storage, &s->watch, &gate, &s->w, GV_DB_SEC_ROW_VECTORS,
                                      GV_DB_SEC_ROW_META_OFF, GV_DB_SEC_ROW_META, db_save_index_meta, s);
    }
    gv_pfw_begin(&s->w, GV_DB_SEC_PENDING, 64);
    for (size_t i = 0; i < s->n_pending; i++) gv_pfw_u64(&s->w, s->pending[i]);
    if (rc == 0) rc = metadata_index_write(s->meta_index, &s->w, GV_DB_SEC_META_INDEX);
    if (rc == 0) rc = point_id_view_write(s->ids, &s->w, GV_DB_SEC_IDS);
    if (gv_pfw_finish(&s->w) != 0) rc = -1;
    return gv_pf_damaged(db->snapshot) ? -1 : rc;
}

/** @brief Serialize the index of a type that has no page-file form. */
static int db_save_index_stream(const GV_Database *db, FILE *out) {
    const uint32_t version = GV_DB_SNAPSHOT_STREAM_VERSION;
    switch (db->index_type) {
        case GV_INDEX_TYPE_KDTREE:
            return db->soa_storage != NULL ? kdtree_save_recursive(db->root, db->soa_storage, out, version) : -1;
        case GV_INDEX_TYPE_HNSW:          return gv_hnsw_save(db->hnsw_index, out, version);
        case GV_INDEX_TYPE_IVFPQ:         return gv_ivfpq_save(db->hnsw_index, out, version);
        case GV_INDEX_TYPE_SPARSE:        return sparse_index_save(db->sparse_index, out, version);
        case GV_INDEX_TYPE_FLAT:          return flat_save(db->hnsw_index, out, version);
        case GV_INDEX_TYPE_IVFFLAT:       return ivfflat_save(db->hnsw_index, out, version);
        case GV_INDEX_TYPE_IVFSQ8:        return ivfsq8_save(db->hnsw_index, out, version);
        case GV_INDEX_TYPE_IVFTURBOQUANT: return ivfturboquant_save(db->hnsw_index, out, version);
        case GV_INDEX_TYPE_PQ:            return pq_save(db->hnsw_index, out, version);
        case GV_INDEX_TYPE_LSH:           return lsh_save(db->hnsw_index, out, version);
        case GV_INDEX_TYPE_RABITQ:        return rabitq_save(db->hnsw_index, out, version);
        case GV_INDEX_TYPE_IVFDISK:
            if (db->hnsw_index == NULL || db->soa_storage == NULL ||
                ivfdisk_save((const GV_IVFDiskIndex *)db->hnsw_index, out, version) != 0)
                return -1;
            return soa_storage_save(db->soa_storage, out, version);
        case GV_INDEX_TYPE_DISKANN:
            return db->soa_storage != NULL ? soa_storage_save(db->soa_storage, out, version) : -1;
        default:
            return -1;
    }
}

/** @brief Serialize a snapshot of the checksummed stream format; writers wait until the last byte is handed over. 0 or -1. */
static int db_save_stream(DbSave *s) {
    GV_Database *db = s->db;
    db_link_catch_up(db);
    s->ids = point_id_view_create(db->id_map);
    if (s->ids == NULL) return -1;
    if (s->checkpoint && !s->truncate && db->wal != NULL && wal_rotate_prepare(db->wal) != 0) return -1;
    db_maint_step("prepared");
    pthread_mutex_lock(&db->save_mutex);
    pthread_rwlock_rdlock(&db->rwlock);
    int rc = db_save_take_pending(s, db_row_store(db));
    s->ids_taken = rc == 0 && point_id_view_take(s->ids, db->id_map) == 0;
    if (!s->ids_taken || db_save_seal_log(s) != 0) rc = -1;
    if (rc == 0)
        rc = db_write_header(s->out, (uint32_t)db->dimension, db->count, GV_DB_SNAPSHOT_STREAM_VERSION, s->gen);
    if (rc == 0) rc = write_u32(s->out, (uint32_t)db->index_type);
    if (rc == 0) rc = db_save_index_stream(db, s->out);
    if (rc == 0 && s->checkpoint) (void)db_diskann_graph_begin(db, s->gen, &s->graph);
    if (rc == 0) rc = gv_db_text_snapshot_begin(&s->text, db);
    if (rc == 0) gv_db_text_snapshot_copy(&s->text, db, s->path);
    pthread_rwlock_unlock(&db->rwlock);
    pthread_mutex_unlock(&db->save_mutex);
    db_maint_step("taken");
    if (rc == 0) rc = write_u64(s->out, s->n_pending);
    for (size_t i = 0; rc == 0 && i < s->n_pending; i++) rc = write_u64(s->out, s->pending[i]);
    return rc;
}

/** @brief Append the checksum of everything in the stream snapshot at @p path; 0 or -1. */
static int db_save_append_crc(const char *path) {
    FILE *f = fopen(path, "rb+");
    if (f == NULL) return -1;
    int rc = db_append_crc(f);
    return fclose(f) == 0 ? rc : -1;
}

/** @brief Force the file at @p path to disk; 0 or -1. */
static int db_save_fsync(const char *path) {
    FILE *f = fopen(path, "rb+");
    if (f == NULL) return -1;
    int rc = gv_fsync_file(f);
    if (rc != 0) GV_LOG_ERROR("db_save: fsync of '%s' failed (errno=%d) - snapshot not durable", path, errno);
    return fclose(f) == 0 && rc == 0 ? 0 : -1;
}

/** @brief Write the id sidecar of a stream snapshot to @p out; 0 or -1. Page files carry the ids themselves. */
static int db_save_sidecar(const DbSave *s, const char *out) {
    if (point_id_view_save(s->ids, out) == 0) return 0;
    GV_LOG_ERROR("db_save: could not write the id map '%s'", out);
    return -1;
}

/** @brief Restart or trim the log now that the snapshot of @p s is durable; 0 or -1. */
static int db_save_finish_log(const DbSave *s) {
    GV_Database *db = s->db;
    int rc = 0;
    if (db->wal != NULL && s->truncate) {
        pthread_mutex_lock(&db->wal_mutex);
        rc = wal_truncate_gen(db->wal, s->gen);
        pthread_mutex_unlock(&db->wal_mutex);
        if (rc != 0) {
            GV_LOG_ERROR("db_save: WAL truncate for checkpoint gen %llu failed; WAL now rejects writes",
                         (unsigned long long)s->gen);
            return -1;
        }
    } else if (db->wal == NULL && db->wal_path != NULL) {
        char sidecar[1100];
        rc = wal_reset(db->wal_path);
        if (rc != 0) GV_LOG_ERROR("db_save: could not reset WAL '%s' after checkpoint", db->wal_path);
        if (snprintf(sidecar, sizeof(sidecar), "%s.ckptgen", db->wal_path) < (int)sizeof(sidecar)) (void)remove(sidecar);
    }
    uint64_t kept = __atomic_load_n(&db->log_keep, __ATOMIC_RELAXED) && s->gen > 0 ? 1 : 0;
    if (db->wal_path != NULL) wal_drop_segments(db->wal_path, s->gen - kept);
    return rc;
}

/** @brief Make the postings durable before the log that could rebuild them goes; 0 or -1. */
static int db_save_postings(GV_Database *db) {
    if (db->index_type != GV_INDEX_TYPE_IVFDISK || db->hnsw_index == NULL) return 0;
    db_maint_read_lock(db);
    int rc = posting_catalog_flush(ivfdisk_catalog((GV_IVFDiskIndex *)db->hnsw_index));
    pthread_rwlock_unlock(&db->rwlock);
    if (rc != 0) GV_LOG_ERROR("db_save: the postings of '%s' could not be made durable; WAL retained", db->filepath);
    return rc;
}

/** @brief Make the finished temp file the snapshot at the target path; 0 or -1. */
static int db_save_publish(DbSave *s) {
    GV_Database *db = s->db;
    char ids[1100] = "", final_ids[1100], old_ids[1100];
    int sidecar = 0;
    if (db_save_postings(db) != 0) return -1;
    if (!s->paged) {
        if (snprintf(final_ids, sizeof(final_ids), "%s.ids", s->path) >= (int)sizeof(final_ids) ||
            snprintf(ids, sizeof(ids), "%s.ids.g%llu", s->path, (unsigned long long)s->gen) >= (int)sizeof(ids))
            return -1;
        sidecar = point_id_view_count(s->ids) > 0 || access(final_ids, F_OK) == 0;
        if (sidecar && s->checkpoint && db_save_sidecar(s, ids) != 0) return -1;
    }
    if (s->checkpoint && !s->truncate && db->wal != NULL && wal_settle_rotation(db->wal) != 0) return -1;
    db_maint_step("written");
    if (gv_rename_replace(s->temp, s->path) != 0) {
        GV_LOG_ERROR("db_save: rename('%s' -> '%s') failed (errno=%d) - snapshot not published", s->temp, s->path, errno);
        if (sidecar && s->checkpoint) (void)remove(ids);
        return -1;
    }
    s->temp[0] = '\0';
    db_maint_step("renamed");
    if (gv_fsync_parent_dir(s->path) != 0) {
        GV_LOG_ERROR("db_save: fsync of the directory of '%s' failed (errno=%d); WAL retained", s->path, errno);
        return -1;
    }
    if (!s->checkpoint) return sidecar ? db_save_sidecar(s, final_ids) : 0;
    if (s->graph.fp != NULL && db_diskann_graph_commit(&s->graph) != 0) {
        GV_LOG_WARN("db_save: could not save the graph of '%s' - the next save tries again", s->path);
        db_mark_unlogged(db);
    }

    int rc = sidecar && gv_rename_replace(ids, final_ids) != 0 ? -1 : 0;
    uint64_t before = __atomic_load_n(&db->checkpoint_gen, __ATOMIC_ACQUIRE);
    if (snprintf(old_ids, sizeof(old_ids), "%s.ids.g%llu", s->path, (unsigned long long)before) < (int)sizeof(old_ids) &&
        before != s->gen)
        (void)remove(old_ids);
    db_maint_step("published");
    __atomic_store_n(&db->checkpoint_gen, s->gen, __ATOMIC_RELEASE);
    return db_save_finish_log(s) == 0 ? rc : -1;
}

int db_save_held(GV_Database *db, const char *filepath) {
    DbSave s = {.db = db, .path = filepath != NULL ? filepath : db->filepath};
    if (s.path == NULL || db->dimension == 0 || db->dimension > UINT32_MAX) return -1;
    s.checkpoint = db->filepath != NULL && db_same_file(s.path, db->filepath);
    s.truncate = db->wal != NULL && wal_is_failed(db->wal);
    /* Read before the snapshot is taken: a change noted from here on is written again by the next save. */
    s.unlogged = __atomic_load_n(&db->unlogged, __ATOMIC_SEQ_CST);
    if (s.checkpoint && !s.truncate && db_saved_current(db)) return gv_pf_verify_all(db->snapshot);
    s.paged = GV_LITTLE_ENDIAN && db->soa_storage != NULL && db->metadata_index != NULL &&
              (db->index_type == GV_INDEX_TYPE_HNSW ||
               (db->index_type == GV_INDEX_TYPE_IVFDISK && db->hnsw_index != NULL));
    s.out = db_open_temp(s.path, s.temp, sizeof(s.temp));
    if (s.out == NULL) {
        GV_LOG_ERROR("db_save: cannot create a temp file next to '%s' (errno=%d)", s.path, errno);
        return -1;
    }
    int rc = s.paged ? db_save_paged(&s) : db_save_stream(&s);
    if (rc != 0) GV_LOG_ERROR("db_save: writing '%s' failed (index type %d)", s.temp, (int)db->index_type);
    if (fclose(s.out) != 0) rc = -1;
    if (s.watching) {
        db_maint_read_lock(db);
        db->soa_storage->watch = NULL;
        pthread_rwlock_unlock(&db->rwlock);
        soa_watch_end(NULL, &s.watch);
    }
    if (rc == 0 && !s.paged) rc = db_save_append_crc(s.temp);
    if (rc == 0) rc = db_save_fsync(s.temp);
    if (rc == 0) rc = db_save_publish(&s);
    if (rc == 0) rc = gv_db_text_snapshot_write(&s.text, s.path);
    db_maint_step("text-saved");
    if (s.checkpoint) {
        db_maint_read_lock(db);
        if (rc != 0 || (db->index_type == GV_INDEX_TYPE_HNSW && gv_hnsw_link_floor(db->hnsw_index) < s.hnsw.nodes))
            db_mark_unlogged(db);
        pthread_rwlock_unlock(&db->rwlock);
        db_saved_note(db, s.generation, s.unlogged);
    }
    gv_db_text_snapshot_free(&s.text);
    if (s.temp[0] != '\0') unlink(s.temp);
    if (s.graph.fp != NULL) gv_atomic_abort(&s.graph);
    point_id_view_free(s.ids, db->id_map, s.ids_taken);
    metadata_index_destroy(s.meta_index);
    gv_free(s.deleted);
    gv_free(s.pending);
    return rc;
}

int db_save(const GV_Database *db, const char *filepath) {
    if (db == NULL) {
        return -1;
    }
    GV_Database *live = (GV_Database *)(uintptr_t)db;
    pthread_mutex_lock(&live->maint_mutex);
    int rc = db_save_held(live, filepath);
    pthread_mutex_unlock(&live->maint_mutex);
    return rc;
}

int db_wal_checkpoint(GV_Database *db) {
    if (db == NULL || db->wal == NULL || db->filepath == NULL) {
        return -1;
    }
    return db_save(db, db->filepath);
}

int db_wal_checkpoint_if_needed(GV_Database *db, size_t threshold_bytes) {
    if (db == NULL || db->wal == NULL || db->filepath == NULL) {
        return 0;
    }
    pthread_mutex_lock(&db->wal_mutex);
    uint64_t sz = wal_size(db->wal);
    pthread_mutex_unlock(&db->wal_mutex);
    if (sz < (uint64_t)threshold_bytes) {
        return 0;
    }
    return (db_wal_checkpoint(db) == 0) ? 1 : -1;
}

int db_export_json(const GV_Database *db, const char *filepath) {
    if (db == NULL || filepath == NULL) {
        return -1;
    }

    FILE *fp = fopen(filepath, "w");
    if (!fp) {
        return -1;
    }

    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);

    int exported = 0;

    GV_SoAStorage *rows = db_row_store(db);
    if (rows != NULL) {
        size_t total = rows->count;
        for (size_t i = 0; i < total; i++) {
            if (!db_row_live_locked(db, rows, i)) {
                continue;
            }
            const float *data = soa_storage_get_data(rows, i);
            if (!data) continue;

            GV_JsonValue *obj = gv_json_object();
            if (!obj) continue;

            gv_json_object_set(obj, "index", gv_json_number((double)i));

            GV_JsonValue *vec_arr = gv_json_array();
            if (vec_arr) {
                for (size_t d = 0; d < db->dimension; d++) {
                    gv_json_array_push(vec_arr, gv_json_number((double)data[d]));
                }
                gv_json_object_set(obj, "vector", vec_arr);
            }

            GV_Metadata *meta = soa_storage_get_metadata(rows, i);
            if (meta) {
                GV_JsonValue *meta_obj = gv_json_object();
                if (meta_obj) {
                    GV_Metadata *m = meta;
                    while (m) {
                        gv_json_object_set(meta_obj, m->key, gv_json_string(m->value));
                        m = m->next;
                    }
                    gv_json_object_set(obj, "metadata", meta_obj);
                }
            }

            char *line = gv_json_stringify(obj, false);
            gv_json_free(obj);
            if (line) {
                int w = fprintf(fp, "%s\n", line);
                gv_free(line);
                if (w < 0) {
                    exported = -1;
                    break;
                }
                exported++;
            }
        }
    }

    if (gv_pf_damaged(db->snapshot)) exported = -1;
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    if (fclose(fp) != 0) exported = -1;
    return exported;
}

size_t database_count(const GV_Database *db) {
    if (!db) return 0;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    size_t n = db->count;
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    return n;
}

size_t database_live_count(const GV_Database *db) {
    if (!db) return 0;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    const GV_SoAStorage *rows = db_row_store(db);
    size_t deleted = rows ? rows->deleted_count : 0, n = db->count;
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    return deleted < n ? n - deleted : 0;
}

int database_is_deleted(const GV_Database *db, size_t index) {
    if (!db) return -1;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    const GV_SoAStorage *rows = db_row_store(db);
    int d = rows && index < rows->count ? soa_storage_is_deleted(rows, index) : -1;
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    return d < 0 ? -1 : (d != 0);
}

size_t database_dimension(const GV_Database *db) {
    if (!db) return 0;
    return db->dimension;
}

int db_verify_snapshot(const GV_Database *db) {
    if (db == NULL) return -1;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    int rc = gv_pf_verify_all(db->snapshot);
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    return rc;
}

const float *database_get_vector(const GV_Database *db, size_t index) {
    GV_SoAStorage *rows = db_row_store(db);
    if (!rows || index >= rows->count) return NULL;
    return soa_storage_get_data(rows, index);
}

int db_copy_row_locked(const GV_Database *db, size_t index, float *out, GV_Metadata **metadata_out) {
    size_t out_dim = db->dimension;
    int rc = 0;
    GV_SoAStorage *rows = db_row_store(db);
    if (!rows || index >= rows->count) {
        rc = -1;
    } else if (!db_row_live_locked(db, rows, index)) {
        rc = -2;
    } else {
        const float *src = soa_storage_get_data(rows, index);
        if (!src) {
            rc = -1;
        } else {
            memcpy(out, src, out_dim * sizeof(float));
            if (metadata_out) {
                const GV_Metadata *m = NULL;
                int read = soa_storage_read_metadata(rows, index, &m);
                *metadata_out = metadata_copy((GV_Metadata *)(uintptr_t)m);
                if (read != 0 || (m && !*metadata_out)) rc = -3;
            }
        }
    }
    if (gv_pf_damaged(db->snapshot)) {
        rc = -1;
        if (metadata_out) {
            metadata_free(*metadata_out);
            *metadata_out = NULL;
        }
    }
    return rc;
}

int db_get_vector_copy(const GV_Database *db, size_t index, float *out, size_t out_dim,
                       GV_Metadata **metadata_out) {
    if (metadata_out) *metadata_out = NULL;
    if (!db || !out || out_dim != db->dimension) return -1;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    int rc = db_copy_row_locked(db, index, out, metadata_out);
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    return rc;
}
