#include <errno.h>
#include <stdint.h>
#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <time.h>
#ifndef _WIN32
#include <unistd.h>
#endif

#include "core/types.h"
#include "core/memory.h"
#include "core/log.h"
#include "core/utils.h"
#include "core/compat.h"
#include "storage/database.h"
#include "storage/db_internal.h"
#include "storage/db_text.h"
#include "storage/tiered_storage.h"
#include "storage/wal.h"
#include "storage/soa_storage.h"
#include "storage/soa_watch.h"
#include "storage/value_store.h"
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
#include "index/diskann.h"
#include "index/ivfsq8.h"
#include "index/ivfturboquant.h"
#include "index/pq.h"
#include "index/lsh.h"
#include "index/rabitq.h"
#include "features/json.h"
#include "specialized/point_id.h"
#include "core/scope.h"
#include "index/index_maintenance.h"

char *db_build_wal_path(const char *filepath) {
    if (filepath == NULL) {
        return NULL;
    }

    const char *dir_override = getenv("GV_WAL_DIR");
    const char *basename = strrchr(filepath, '/');
    basename = (basename == NULL) ? filepath : basename + 1;

    char buf[1024];
    int written;
    if (dir_override != NULL && dir_override[0] != '\0') {
        written = snprintf(buf, sizeof(buf), "%s/%s.wal", dir_override, basename);
    } else {
        written = snprintf(buf, sizeof(buf), "%s.wal", filepath);
    }
    if (written < 0 || (size_t)written >= sizeof(buf)) {
        return NULL;
    }

    return gv_dup_cstr(buf);
}

typedef struct {
    GV_Database *db;
    const GV_WALReplayOps *ops; /**< What db_replay_chain() does with each record. */
    int          idempotent;
    size_t      *changed;
    size_t       changed_n;
    size_t       changed_cap;
    int          changed_lost;
    int          compacted;     /**< A COMPACT record renumbered the rows. */
} DbReplayCtx;

/** @brief Remember that recovery rewrote the vector of row @p slot. */
static void db_replay_note_change(DbReplayCtx *rc, size_t slot) {
    if (rc->idempotent) return;
    if (rc->changed_n == rc->changed_cap) {
        size_t cap = rc->changed_cap ? rc->changed_cap * 2 : 64;
        size_t *grown = (size_t *)gv_realloc(rc->changed, cap * sizeof(size_t));
        if (grown == NULL) {
            rc->changed_lost = 1;
            return;
        }
        rc->changed = grown;
        rc->changed_cap = cap;
    }
    rc->changed[rc->changed_n++] = slot;
}

/** @brief 1 when the active index takes inserts; recovery restores IVFDISK heads trained after the snapshot. */
static int db_replay_index_ready(const GV_Database *db) {
    switch (db->index_type) {
        case GV_INDEX_TYPE_IVFPQ:         return gv_ivfpq_is_trained(db->hnsw_index) != 0;
        case GV_INDEX_TYPE_IVFFLAT:       return ivfflat_is_trained(db->hnsw_index) != 0;
        case GV_INDEX_TYPE_IVFSQ8:        return ivfsq8_is_trained(db->hnsw_index) != 0;
        case GV_INDEX_TYPE_IVFTURBOQUANT: return ivfturboquant_is_trained(db->hnsw_index) != 0;
        case GV_INDEX_TYPE_PQ:            return pq_is_trained(db->hnsw_index) != 0;
        case GV_INDEX_TYPE_IVFDISK:
            return ivfdisk_is_trained((GV_IVFDiskIndex *)db->hnsw_index) != 0 ||
                   (db->wal_replaying && ivfdisk_recover_training((GV_IVFDiskIndex *)db->hnsw_index) == 0);
        default:                          return 1;
    }
}

/** @brief Fill the slot gap [current, slot) with tombstones so the next insert lands on @p slot. */
static int db_replay_pad_locked(GV_Database *db, size_t slot) {
    size_t cur = db_slot_count(db);
    if (cur >= slot) return 0;
    float *zero = (float *)gv_calloc(db->dimension, sizeof(float));
    if (zero == NULL) return -1;
    zero[0] = 1.0f;
    int status = 0;
    while (status == 0 && cur < slot) {
        size_t placed = 0;
        status = db_insert_locked(db, zero, db->dimension, NULL, NULL, 0, &placed);
        if (status == 0) {
            db->count += 1;
            status = db_delete_slot_locked(db, placed);
        }
        cur = db_slot_count(db);
    }
    gv_free(zero);
    return status;
}

static int db_wal_apply_insert(void *ctx, uint64_t slot, const float *data, size_t dimension,
                               const char *const *keys, const char *const *values, size_t count) {
    DbReplayCtx *rc = (DbReplayCtx *)ctx;
    GV_Database *db = rc->db;
    if (data == NULL || dimension != db->dimension || !db_replay_index_ready(db)) return -1;
    if (!db_vector_is_finite(data, dimension)) return -1;

    pthread_rwlock_wrlock(&db->rwlock);
    int saved_replaying = db->wal_replaying;
    db->wal_replaying = !rc->idempotent;
    GV_WAL *owed = NULL;
    int status = 0;
    size_t cur = db_slot_count(db);
    if (slot != GV_WAL_SLOT_NONE && slot < (uint64_t)cur) {
        if (rc->idempotent) {
            db->wal_replaying = saved_replaying;
            pthread_rwlock_unlock(&db->rwlock);
            return 0;
        }
        GV_LOG_ERROR("WAL replay: insert for slot %llu but database already holds %zu slots",
                     (unsigned long long)slot, cur);
        status = -1;
    }
    if (status == 0 && slot != GV_WAL_SLOT_NONE) status = db_replay_pad_locked(db, (size_t)slot);

    size_t placed = 0;
    if (status == 0) {
        status = db_insert_locked(db, data, dimension, keys, values, count, &placed);
        if (status == 0 && slot != GV_WAL_SLOT_NONE && placed != (size_t)slot) {
            GV_LOG_ERROR("WAL replay: insert for slot %llu landed at %zu",
                         (unsigned long long)slot, placed);
            (void)db_delete_slot_locked(db, placed);
            status = -1;
        }
    }
    if (status == 0 && rc->idempotent && db->wal != NULL) {
        pthread_mutex_lock(&db->wal_mutex);
        int r = wal_append_insert_at_deferred(db->wal, (uint64_t)placed, data, dimension,
                                              keys, values, count);
        pthread_mutex_unlock(&db->wal_mutex);
        if (r < 0) {
            (void)db_delete_slot_locked(db, placed);
            status = -1;
        } else {
            db->total_wal_records += 1;
            if (r > 0) owed = db->wal;
        }
    }
    if (status == 0) {
        db->count += 1;
        db->generation += 1;
        for (size_t i = 0; i < count; i++)
            if (keys[i] != NULL && values[i] != NULL && strcmp(keys[i], GV_ID_META_KEY) == 0)
                (void)point_id_set(db->id_map, values[i], placed);
    }
    db->wal_replaying = saved_replaying;
    pthread_rwlock_unlock(&db->rwlock);
    if (status == 0 && db_wal_settle(owed) != 0) status = -1;
    return status;
}

static int db_wal_apply_delete(void *ctx, size_t vector_index) {
    DbReplayCtx *rc = (DbReplayCtx *)ctx;
    if (db_delete_vector_by_index(rc->db, vector_index) != 0) {
        GV_LOG_WARN("WAL replay: delete of slot %zu skipped (absent or already deleted)",
                    vector_index);
        return 0;
    }
    (void)point_id_remove_index(rc->db->id_map, vector_index);
    return 0;
}

/** @brief 1 when every row in @p drop is a tombstone, as it was when the compaction was logged; read lock held. */
static int db_compact_matches(const GV_Database *db, const uint8_t *drop, size_t rows) {
    const GV_SoAStorage *st = db_row_store(db);
    for (size_t i = 0; st != NULL && i < rows && i < st->count; ++i)
        if (drop[i] && soa_storage_is_deleted(st, i) == 0) return 0;
    return st != NULL;
}

/** @brief Repeat a logged compaction; a follower that already did it skips the record. */
static int db_wal_apply_compact(void *ctx, uint64_t rows, const uint8_t *runs, size_t len) {
    DbReplayCtx *rc = (DbReplayCtx *)ctx;
    GV_Database *db = rc->db;
    if (rows > SIZE_MAX / sizeof(size_t)) return -1;
    uint8_t *drop = (uint8_t *)gv_alloc(rows ? (size_t)rows : 1);
    if (drop == NULL || wal_compact_runs(runs, len, (size_t)rows, drop) != 0) {
        gv_free(drop);
        return -1;
    }
    if (!db->wal_replaying) pthread_mutex_lock(&db->maint_mutex);
    db_write_lock(db);
    size_t have = db_slot_count(db);
    int fits = have <= rows && db_compact_matches(db, drop, (size_t)rows);
    int status = !fits ? -1 : db_replay_pad_locked(db, (size_t)rows);
    pthread_rwlock_unlock(&db->rwlock);
    if (fits && status == 0) status = db_compact_rows(db, drop);
    if (!db->wal_replaying) pthread_mutex_unlock(&db->maint_mutex);
    gv_free(drop);
    rc->compacted = 1;
    if (fits) return status;
    if (rc->idempotent) return 0;
    GV_LOG_ERROR("WAL replay: compaction of %llu slots does not fit the %zu held", (unsigned long long)rows, have);
    return -1;
}

/** @brief 1 when live row @p vector_index already holds @p data bit for bit. */
static int db_wal_vector_unchanged(GV_Database *db, size_t vector_index, const float *data, size_t dimension) {
    int same = 0;
    pthread_rwlock_rdlock(&db->rwlock);
    GV_SoAStorage *rows = db_row_store(db);
    if (rows != NULL && vector_index < rows->count && soa_storage_is_deleted(rows, vector_index) == 0) {
        float *cur = (float *)gv_alloc(dimension * sizeof(float));
        if (cur != NULL && soa_storage_read_rows(rows, vector_index, 1, cur) == 0)
            same = memcmp(cur, data, dimension * sizeof(float)) == 0;
        gv_free(cur);
    }
    pthread_rwlock_unlock(&db->rwlock);
    return same;
}

static int db_wal_apply_update(void *ctx, size_t vector_index, const float *data,
                               size_t dimension, const char *const *keys,
                               const char *const *values, size_t count) {
    DbReplayCtx *rc = (DbReplayCtx *)ctx;
    GV_Database *db = rc->db;
    if (data == NULL || dimension != db->dimension) return -1;
    if (count == 0 || !db_wal_vector_unchanged(db, vector_index, data, dimension)) {
        if (db_update_vector(db, vector_index, data, dimension) != 0) {
            GV_LOG_WARN("WAL replay: update of slot %zu skipped (absent or deleted)", vector_index);
            return 0;
        }
        db_replay_note_change(rc, vector_index);
    }
    if (count > 0 && db_update_vector_metadata(db, vector_index, keys, values, count) != 0) {
        GV_LOG_WARN("WAL replay: metadata update of slot %zu skipped", vector_index);
    }
    return 0;
}

/** @brief Skip a posting record of an older log: recovery rebuilds missing postings from the rows. */
static int db_wal_apply_ivfdisk_append(void *ctx, uint64_t head_id, uint64_t vector_id,
                                       const float *data, size_t dimension) {
    (void)head_id;
    (void)vector_id;
    (void)data;
    const DbReplayCtx *rc = (const DbReplayCtx *)ctx;
    return rc->idempotent || (rc->db->index_type == GV_INDEX_TYPE_IVFDISK && dimension == rc->db->dimension) ? 0 : -1;
}

static int db_wal_apply_sparse_insert(void *ctx, uint64_t slot, const uint32_t *indices,
                                      const float *values, size_t nnz, const char *const *keys,
                                      const char *const *vals, size_t count) {
    DbReplayCtx *rc = (DbReplayCtx *)ctx;
    GV_Database *db = rc->db;
    if (db->index_type != GV_INDEX_TYPE_SPARSE || db->sparse_index == NULL) return -1;
    if (nnz > 0 && !db_vector_is_finite(values, nnz)) return -1;
    pthread_rwlock_wrlock(&db->rwlock);
    int saved_replaying = db->wal_replaying;
    db->wal_replaying = !rc->idempotent;
    int status = 0;
    size_t cur = sparse_index_slot_count(db->sparse_index);
    if (slot < (uint64_t)cur) {
        if (!rc->idempotent) {
            GV_LOG_ERROR("WAL replay: sparse insert for slot %llu but database already holds %zu slots",
                         (unsigned long long)slot, cur);
            status = -1;
        }
        db->wal_replaying = saved_replaying;
        pthread_rwlock_unlock(&db->rwlock);
        return status;
    }
    int pad_replaying = db->wal_replaying;
    db->wal_replaying = 1;
    while (status == 0 && cur < slot) {
        size_t placed = 0;
        status = db_sparse_insert_locked(db, NULL, NULL, 0, NULL, NULL, 0, &placed);
        if (status == 0) status = sparse_index_delete(db->sparse_index, placed);
        cur = sparse_index_slot_count(db->sparse_index);
    }
    db->wal_replaying = pad_replaying;
    if (status == 0) status = db_sparse_insert_locked(db, indices, values, nnz, keys, vals, count, NULL);
    if (status == 0) db->generation += 1;
    db->wal_replaying = saved_replaying;
    pthread_rwlock_unlock(&db->rwlock);
    return status;
}

static int db_wal_apply_sparse_meta(void *ctx, uint64_t slot, const char *const *keys,
                                    const char *const *vals, size_t count) {
    DbReplayCtx *rc = (DbReplayCtx *)ctx;
    GV_Database *db = rc->db;
    if (db->index_type != GV_INDEX_TYPE_SPARSE) return -1;
    pthread_rwlock_wrlock(&db->rwlock);
    int saved_replaying = db->wal_replaying;
    db->wal_replaying = !rc->idempotent;
    if (db_update_vector_metadata_locked(db, (size_t)slot, keys, vals, count) != 0)
        GV_LOG_WARN("WAL replay: sparse metadata update of slot %llu skipped",
                    (unsigned long long)slot);
    db->wal_replaying = saved_replaying;
    pthread_rwlock_unlock(&db->rwlock);
    return 0;
}

static const GV_WALReplayOps db_replay_ops = {
    db_wal_apply_insert, db_wal_apply_delete, db_wal_apply_update, db_wal_apply_ivfdisk_append,
    db_wal_apply_sparse_insert, db_wal_apply_sparse_meta, db_wal_apply_compact
};

GV_IndexType index_suggest(size_t dimension, size_t expected_count) {
    return index_suggest_with_budget(dimension, expected_count, 0, 0);
}

size_t index_suggest_bytes_per_vector(size_t dimension, size_t metadata_bytes_per_vector) {
    size_t meta = metadata_bytes_per_vector ? metadata_bytes_per_vector
                                            : GV_INDEX_SUGGEST_METADATA_OVERHEAD;
    return dimension * sizeof(float) + meta;
}

#define DB_RECONCILE_ROWS 1024u

typedef struct {
    size_t ids[DB_RECONCILE_ROWS];
    size_t n;
    float *rows;
} DbReconcile;

/** @brief Commit the gathered rows to the postings: tombstones, or without @p drop their vectors; 0 or -1. */
static int db_reconcile_flush(GV_Database *db, DbReconcile *r, int drop) {
    GV_IVFDiskIndex *disk = (GV_IVFDiskIndex *)db->hnsw_index;
    int rc = 0;
    if (drop) rc = ivfdisk_delete_batch(disk, r->ids, r->n);
    for (size_t i = 0; !drop && i < r->n && rc == 0; i++)
        rc = soa_storage_read_rows(db->soa_storage, r->ids[i], 1, r->rows + i * db->dimension);
    if (!drop && rc == 0) rc = ivfdisk_insert_batch(disk, r->rows, r->n, db->dimension, r->ids);
    r->n = 0;
    return rc;
}

/** @brief Gather posting work for row @p id, committing when the batch is full; 0 or -1. */
static int db_reconcile_add(GV_Database *db, DbReconcile *r, size_t id, int drop) {
    r->ids[r->n++] = id;
    return r->n == DB_RECONCILE_ROWS ? db_reconcile_flush(db, r, drop) : 0;
}

static int db_cmp_slot(const void *a, const void *b) {
    size_t x = *(const size_t *)a, y = *(const size_t *)b;
    return (x > y) - (x < y);
}

int db_ivfdisk_reconcile(GV_Database *db, const size_t *changed, size_t n) {
    const GV_SoAStorage *rows = db->soa_storage;
    GV_IVFDiskIndex *disk = (GV_IVFDiskIndex *)db->hnsw_index;
    if (db->index_type != GV_INDEX_TYPE_IVFDISK || !ivfdisk_is_trained(disk) || rows == NULL) return 0;
    size_t dropped = 0, added = 0, at = 0;
    DbReconcile *r = (DbReconcile *)gv_calloc(1, sizeof(*r));
    size_t *redo = (size_t *)gv_alloc((n + 1) * sizeof(size_t));
    if (r != NULL) r->rows = (float *)gv_alloc(DB_RECONCILE_ROWS * db->dimension * sizeof(float));
    int rc = r != NULL && redo != NULL && r->rows != NULL ? 0 : -1;
    if (rc == 0 && n > 0) {
        memcpy(redo, changed, n * sizeof(size_t));
        qsort(redo, n, sizeof(size_t), db_cmp_slot);
    }
    for (size_t id = 0, end = ivfdisk_id_limit(disk); id < end && rc == 0; id++) {
        if (!ivfdisk_contains(disk, id) || soa_storage_is_deleted(rows, id) == 0) continue;
        dropped++;
        rc = db_reconcile_add(db, r, id, 1);
    }
    if (rc == 0) rc = db_reconcile_flush(db, r, 1);
    for (size_t id = 0; id < rows->count && rc == 0; id++) {
        int again = 0;
        for (; at < n && redo[at] <= id; at++) again |= redo[at] == id;
        if (soa_storage_is_deleted(rows, id) != 0 || (!again && ivfdisk_contains(disk, id))) continue;
        added++;
        rc = db_reconcile_add(db, r, id, 0);
    }
    if (rc == 0) rc = db_reconcile_flush(db, r, 0);
    if (rc == 0) rc = posting_catalog_flush(ivfdisk_catalog(disk));
    if (r != NULL) gv_free(r->rows);
    gv_free(r);
    gv_free(redo);
    if (rc != 0) GV_LOG_ERROR("db_open: could not bring the postings of '%s' in line with its rows", db->filepath);
    else if (dropped + added > 0)
        GV_LOG_INFO("db_open: recovery wrote postings for %zu row(s) and dropped %zu", added, dropped);
    return rc;
}

/** @brief Replay the log file at @p path, reporting where its intact records end; 0 or -1. */
static int db_replay_file(DbReplayCtx *rc, const char *path, uint64_t *end) {
    GV_Database *db = rc->db;
    if (wal_replay_segment(path, db->dimension, rc->ops, rc, (uint32_t)db->index_type, end) == 0) return 0;
    GV_LOG_ERROR("db_open: replay of '%s' failed - recovery incomplete", path);
    return -1;
}

/**
 * @brief 1 when the log at @p path is the one that follows generation @p gen - 1, 0 when nothing in it was ever
 *        acknowledged because the log before it is incomplete, -1 when it does not belong here.
 */
static int db_log_follows(const char *path, uint64_t gen, uint64_t prev_end) {
    uint64_t have = 0, prev = 0, durable = 0;
    if (access(path, F_OK) != 0) return 0;
    if (wal_segment_info(path, &have, &prev, &durable, NULL) != 0) return -1;
    if (have == gen && prev == prev_end) return 1;
    return have == gen && durable <= GV_WAL_HEADER_MAX ? 0 : -1;
}

/** @brief Replay the sealed logs a snapshot that never finished left behind, then the live log; 0 or -1. */
static int db_replay_chain(DbReplayCtx *rc) {
    GV_Database *db = rc->db;
    char seg[4200];
    uint64_t gen = db->checkpoint_gen, end = 0;
    for (; wal_segment_exists(db->wal_path, gen); gen++) {
        if (wal_segment_path(db->wal_path, gen, seg, sizeof(seg)) != 0) return -1;
        int follows = gen == db->checkpoint_gen ? 1 : db_log_follows(seg, gen, end);
        if (follows < 0) {
            GV_LOG_ERROR("db_open: '%s' does not continue the log before it", seg);
            return -1;
        }
        if (follows == 0) break;
        if (db_replay_file(rc, seg, &end) != 0) return -1;
    }
    if (gen > db->checkpoint_gen) {
        int follows = wal_segment_exists(db->wal_path, gen) ? 0 : db_log_follows(db->wal_path, gen, end);
        if (follows < 0) {
            GV_LOG_ERROR("db_open: '%s' does not continue the sealed log before it", db->wal_path);
            return -1;
        }
        if (follows == 0) {
            GV_LOG_WARN("db_open: log generation %llu holds nothing that was acknowledged - starting it again",
                        (unsigned long long)gen);
            for (uint64_t g = gen; wal_segment_path(db->wal_path, g, seg, sizeof(seg)) == 0 && remove(seg) == 0; g++) {
            }
            return wal_start_after(db->wal_path, db->dimension, (uint32_t)db->index_type, gen, end);
        }
    }
    return access(db->wal_path, F_OK) == 0 ? db_replay_file(rc, db->wal_path, NULL) : 0;
}

/** The inserted vectors of the logs; the replay context comes first because the callbacks get a pointer to it. */
typedef struct {
    DbReplayCtx rc;
    float *rows;
    size_t n, cap;
} DbLogRows;

#define DB_TRAIN_ROWS_MAX ((size_t)1 << 20)

/** @brief Make room for @p n rows; 0 or -1. */
static int db_log_rows_room(DbLogRows *r, size_t n) {
    size_t dim = r->rc.db->dimension, cap = r->cap ? r->cap : 1024;
    while (cap < n) cap *= 2;
    if (cap == r->cap) return 0;
    if (cap > SIZE_MAX / sizeof(float) / dim) return -1;
    float *grown = (float *)gv_realloc(r->rows, cap * dim * sizeof(float));
    if (grown == NULL) return -1;
    r->rows = grown;
    r->cap = cap;
    return 0;
}

static int db_log_rows_add(void *ctx, uint64_t slot, const float *data, size_t dimension,
                           const char *const *keys, const char *const *values, size_t count) {
    DbLogRows *r = (DbLogRows *)ctx;
    (void)slot;
    (void)keys;
    (void)values;
    (void)count;
    if (!db_vector_is_finite(data, dimension) || db_log_rows_room(r, r->n + 1) != 0) return -1;
    memcpy(r->rows + r->n++ * dimension, data, dimension * sizeof(float));
    return 0;
}

/**
 * @brief Train an untrained index on the rows in its logs; 0, also when there are none, or -1.
 *
 * Training is saved before the index takes rows now, but older versions logged rows without saving it. Too few rows
 * for the configured lists are repeated until there are enough.
 */
static int db_train_from_log(GV_Database *db) {
    static const GV_WALReplayOps ops = { .on_insert = db_log_rows_add };
    if (db->index_type == GV_INDEX_TYPE_IVFDISK || db_replay_index_ready(db)) return 0;
    DbLogRows r = { .rc = { .db = db, .ops = &ops } };
    int rc = db_replay_chain(&r.rc);
    size_t logged = r.n;
    if (rc == 0 && logged > 0) {
        while ((rc = db_train_dispatch_locked(db, r.rows, r.n)) != 0 && r.n < DB_TRAIN_ROWS_MAX &&
               db_log_rows_room(&r, 2 * r.n) == 0) {
            memcpy(r.rows + r.n * db->dimension, r.rows, r.n * db->dimension * sizeof(float));
            r.n *= 2;
        }
        if (rc != 0)
            GV_LOG_ERROR("db_open: the log of '%s' holds %zu row(s), but the training of their index was never saved and "
                         "could not be repeated from them", db->filepath, logged);
        else if (db->index_type == GV_INDEX_TYPE_PQ || db->index_type == GV_INDEX_TYPE_IVFPQ)
            GV_LOG_WARN("db_open: the training of '%s' was never saved - trained again on the %zu row(s) in its log; "
                        "few rows make poor codebooks, so copy them into a newly trained database", db->filepath, logged);
        else
            GV_LOG_WARN("db_open: the training of '%s' was never saved - trained again on the %zu row(s) in its log; "
                        "save the database to keep it", db->filepath, logged);
    }
    gv_free(r.rows);
    return rc;
}

/** @brief Discard or refuse a live log that does not start at the loaded snapshot: 0 replay it, 1 nothing to replay, -1. */
static int db_check_live_log(GV_Database *db) {
    if (wal_segment_exists(db->wal_path, db->checkpoint_gen)) return 0;
    db->wal = db_wal_open(db);
    if (db->wal == NULL) {
        GV_LOG_ERROR("db_open: wal_open failed for '%s' (errno=%d)", db->wal_path, errno);
        return -1;
    }
    uint64_t gen = wal_generation(db->wal), before = 0, prev_end = 0;
    int rc = 0;
    if (gen > db->checkpoint_gen && (wal_segment_info(db->wal_path, NULL, &prev_end, NULL, &before) != 0 || before > 0 ||
                                     prev_end > GV_WAL_HEADER_MAX)) {
        GV_LOG_ERROR("db_open: the log between snapshot generation %llu and '%s' is missing",
                     (unsigned long long)db->checkpoint_gen, db->wal_path);
        rc = -1;
    } else if (gen < db->checkpoint_gen) {
        GV_LOG_WARN("db_open: stale WAL (gen %llu < snapshot gen %llu) discarded", (unsigned long long)gen,
                    (unsigned long long)db->checkpoint_gen);
        rc = wal_truncate_gen(db->wal, db->checkpoint_gen) == 0 ? 1 : -1;
        if (rc < 0) GV_LOG_ERROR("db_open: could not reset stale WAL '%s'", db->wal_path);
    }
    if (rc != 1) {
        wal_close(db->wal);
        db->wal = NULL;
    }
    return rc;
}

/** @brief Remove the file named by the format arguments; 0 when it is gone. */
static int db_remove_named(const char *path, const char *suffix, uint64_t gen, int numbered) {
    char p[4200];
    int n = numbered ? snprintf(p, sizeof(p), "%s%s%llu", path, suffix, (unsigned long long)gen)
                     : snprintf(p, sizeof(p), "%s%s", path, suffix);
    if (n <= 0 || (size_t)n >= sizeof(p)) return -1;
    return remove(p) == 0 || errno == ENOENT ? 0 : -1;
}

int db_remove_sidecars(const char *filepath) {
    static const char *const names[] = {".next", ".ckptgen", ".links", ""};
    char *wal = db_build_wal_path(filepath);
    char next[4200];
    uint64_t live = 0, prepared = 0;
    if (wal == NULL) return -1;
    (void)wal_segment_info(wal, &live, NULL, NULL, NULL);
    if (snprintf(next, sizeof(next), "%s.next", wal) < (int)sizeof(next))
        (void)wal_segment_info(next, &prepared, NULL, NULL, NULL);
    uint64_t gen = (live > prepared ? live : prepared) + 1;
    int rc = db_remove_named(filepath, ".ids", 0, 0);
    if (db_remove_named(filepath, ".text", 0, 0) != 0 || db_remove_named(filepath, ".text.copy", 0, 0) != 0) rc = -1;
    do {
        if (db_remove_named(wal, ".g", gen, 1) != 0 || db_remove_named(filepath, ".ids.g", gen, 1) != 0) rc = -1;
    } while (gen-- > 0);
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i)
        if (db_remove_named(wal, names[i], 0, 0) != 0) rc = -1;
    if (gv_fsync_parent_dir(wal) != 0 || gv_fsync_parent_dir(filepath) != 0) rc = -1;
    gv_free(wal);
    return rc;
}

int db_recover_log(GV_Database *db) {
    if (db == NULL || db->wal_path == NULL) return 0;
    char next[4200];
    if (snprintf(next, sizeof(next), "%s.next", db->wal_path) < (int)sizeof(next)) (void)remove(next);
    wal_drop_segments(db->wal_path, db->checkpoint_gen);
    int live = db_check_live_log(db);
    if (live != 0) return live < 0 ? -1 : db_ivfdisk_reconcile(db, NULL, 0);

    if (db_train_from_log(db) != 0) return -1;
    DbReplayCtx rc = { .db = db, .ops = &db_replay_ops };
    int hnsw = db->index_type == GV_INDEX_TYPE_HNSW && db->hnsw_index != NULL;
    int prev_defer = db_set_hnsw_defer_link(hnsw);
    size_t had = db_slot_count(db);
    if (hnsw) gv_hnsw_bulk_begin(db->hnsw_index);
    db->wal_replaying = 1;
    int status = db_replay_chain(&rc);
    db->wal_replaying = 0;
    (void)db_set_hnsw_defer_link(prev_defer);
    if (hnsw) {
        if (status == 0 && !rc.changed_lost && !rc.compacted) db_links_adopt(db, had, rc.changed, rc.changed_n);
        gv_hnsw_bulk_end(db->hnsw_index);
    }
    if (status == 0) status = rc.changed_lost && !hnsw ? -1 : db_ivfdisk_reconcile(db, rc.changed, rc.changed_n);
    gv_free(rc.changed);
    if (status != 0) {
        GV_LOG_ERROR("db_open: recovery from '%s' failed", db->wal_path);
        return -1;
    }
    db_refresh_count(db);

    db->wal = db_wal_open(db);
    if (db->wal == NULL) {
        GV_LOG_ERROR("db_open: wal_open failed for '%s' (errno=%d)", db->wal_path, errno);
        return -1;
    }
    if (hnsw) db_link_resume(db);
    return 0;
}


int db_set_wal(GV_Database *db, const char *wal_path) {
    if (db == NULL) {
        return -1;
    }

    char *new_path = NULL;
    if (wal_path != NULL) {
        new_path = gv_dup_cstr(wal_path);
        if (new_path == NULL) return -1;
    }

    pthread_mutex_lock(&db->maint_mutex);
    pthread_rwlock_wrlock(&db->rwlock);
    pthread_mutex_lock(&db->wal_mutex);
    if (db->wal) {
        wal_close(db->wal);
        db->wal = NULL;
    }
    db_mark_unlogged(db);
    gv_free(db->wal_path);
    db->wal_path = new_path;
    int rc = 0;
    if (new_path != NULL) {
        db->wal = db_wal_open(db);
        if (db->wal == NULL) {
            GV_LOG_ERROR("db_set_wal: wal_open failed for '%s' (errno=%d)", wal_path, errno);
            gv_free(db->wal_path);
            db->wal_path = NULL;
            rc = -1;
        }
    }
    pthread_mutex_unlock(&db->wal_mutex);
    pthread_rwlock_unlock(&db->rwlock);
    pthread_mutex_unlock(&db->maint_mutex);
    return rc;
}

void db_disable_wal(GV_Database *db) {
    (void)db_set_wal(db, NULL);
}

int db_wal_dump(const GV_Database *db, FILE *out) {
    if (db == NULL || out == NULL || db->wal_path == NULL) {
        return -1;
    }
    return wal_dump(db->wal_path, db->dimension, (uint32_t)db->index_type, out);
}

const char *db_wal_path(const GV_Database *db) {
    if (!db) return NULL;
    return db->wal_path;
}

int db_apply_wal_record(GV_Database *db, const uint8_t *record, size_t len) {
    if (!db || !record || len == 0) return -1;

    DbReplayCtx rc = { .db = db, .idempotent = 1 };
    db_wal_batch_begin();
    int status = wal_apply_record_ops(record, len, 1, db->dimension, &db_replay_ops, &rc);
    if (db_wal_batch_end() != 0 && status == 0) status = -1;
    return status;
}

/** @brief Rows a COMPACT record is about and how many it keeps. */
typedef struct { size_t rows, kept; } DbCompactSize;

static int db_wal_measure_compact(void *ctx, uint64_t rows, const uint8_t *runs, size_t len) {
    DbCompactSize *s = (DbCompactSize *)ctx;
    uint8_t *drop = rows < SIZE_MAX ? (uint8_t *)gv_alloc((size_t)rows + 1) : NULL;
    int rc = drop != NULL ? wal_compact_runs(runs, len, (size_t)rows, drop) : -1;
    s->rows = (size_t)rows;
    for (size_t i = 0; rc == 0 && i < s->rows; ++i) s->kept += drop[i] == 0;
    gv_free(drop);
    return rc;
}

int db_compact_prepare(GV_Database *db, const uint8_t *record, size_t len, size_t *slots) {
    static const GV_WALReplayOps ops = { .on_compact = db_wal_measure_compact };
    DbCompactSize s = { 0, 0 };
    if (wal_apply_record_ops(record, len, 1, db->dimension, &ops, &s) != 0) return -1;
    float *blank = (float *)gv_calloc(db->dimension, sizeof(float));
    if (blank == NULL) return -1;
    blank[0] = 1.0f;
    int rc = 0;
    while (rc == 0 && (*slots = db_slot_count_shared(db)) < s.rows) {
        size_t at = 0;
        rc = db_add_vector_with_rich_metadata_at(db, blank, db->dimension, NULL, NULL, 0, &at);
        if (rc == 0) rc = db_delete_vector_by_index(db, at);
    }
    gv_free(blank);
    return rc == 0 ? db_wal_settle(db->wal) : -1;
}

int db_compact_repeated(GV_Database *db, const uint8_t *record, size_t len, size_t before) {
    static const GV_WALReplayOps ops = { .on_compact = db_wal_measure_compact };
    DbCompactSize s = { 0, 0 };
    if (wal_apply_record_ops(record, len, 1, db->dimension, &ops, &s) != 0) return -1;
    size_t now = db_slot_count_shared(db);
    return now == s.kept && now != before;
}

/** @brief Worker count for the HNSW rebuild: every CPU during recovery, half of them while the database is in use. */
static size_t db_compact_threads(const GV_Database *db) {
    long n = gv_get_cpu_count();
    if (!db->wal_replaying) n /= 2;
    return n > 0 ? (size_t)n : 1;
}

/** @brief Build a fresh index of the database's type over the compacted @p soa (old index untouched). */
static int db_compact_build_index(GV_Database *db, GV_SoAStorage *soa, void **out_index,
                                  GV_KDNode **out_root) {
    void *idx = NULL;
    int rc = -1;
    *out_index = NULL;
    *out_root = NULL;
    switch (db->index_type) {
        case GV_INDEX_TYPE_KDTREE:
            for (size_t i = 0; i < soa->count; ++i) {
                if (kdtree_insert(out_root, soa, i, 0) != 0) {
                    kdtree_destroy_recursive(*out_root);
                    *out_root = NULL;
                    return -1;
                }
            }
            return 0;
        case GV_INDEX_TYPE_HNSW: {
            GV_HNSWConfig cfg;
            if (db->hnsw_index == NULL || gv_hnsw_get_config(db->hnsw_index, &cfg) != 0) return -1;
            idx = gv_hnsw_create(db->dimension, &cfg, soa);
            rc = idx != NULL ? gv_hnsw_build_parallel(idx, db_compact_threads(db)) : -1;
            break;
        }
        case GV_INDEX_TYPE_FLAT: {
            GV_FlatConfig cfg;
            if (flat_get_config(db->hnsw_index, &cfg) != 0) return -1;
            idx = flat_create(db->dimension, &cfg, soa);
            rc = idx != NULL ? 0 : -1;
            break;
        }
        case GV_INDEX_TYPE_LSH: {
            GV_LSHConfig cfg;
            if (lsh_get_config(db->hnsw_index, &cfg) != 0) return -1;
            idx = lsh_create(db->dimension, &cfg, soa);
            rc = idx != NULL ? lsh_index_storage_rows(idx) : -1;
            break;
        }
        case GV_INDEX_TYPE_RABITQ: {
            GV_RaBitQConfig cfg;
            if (rabitq_get_config(db->hnsw_index, &cfg) != 0) return -1;
            idx = rabitq_create(db->dimension, &cfg, soa);
            rc = idx != NULL ? rabitq_index_storage_rows(idx) : -1;
            break;
        }
        default:
            return -1;
    }
    if (rc != 0) {
        db_index_free(db->index_type, idx);
        return -1;
    }
    *out_index = idx;
    return 0;
}

int db_compact_supported(const GV_Database *db) {
    if (db == NULL || db_row_store(db) == NULL) return 0;
    switch (db->index_type) {
        case GV_INDEX_TYPE_KDTREE:
        case GV_INDEX_TYPE_HNSW:
            return db->soa_storage != NULL;
        case GV_INDEX_TYPE_FLAT:
        case GV_INDEX_TYPE_LSH:
        case GV_INDEX_TYPE_RABITQ:
            return db->hnsw_index != NULL;
        default:
            return 0;
    }
}

/** One running compaction. */
typedef struct {
    GV_Database *db;
    GV_Database *side;    /**< Rows, index and metadata index being built; only fields the index code reads are set. */
    GV_SoAStorage *old;
    GV_SoAWatch watch;
    int held;             /**< The write lock is held, so rows are read without taking the read lock. */
    uint8_t *dead;        /**< Tombstones when the compaction began. */
    uint8_t *drop;        /**< Nonzero for rows that leave. */
    size_t *to;           /**< New number of each row; for a leaving row, that of the next one kept. */
    size_t rows, cap;     /**< Old rows covered by the two maps, and room in them. */
    GV_IndexType type;
} DbCompact;

/** A row of the old storage, copied out under the lock. */
typedef struct {
    GV_Metadata *metadata;
    uint64_t created, deleted_at, stamp;
    int dead;
} DbCompactRow;

#define DB_COMPACT_BYTES ((size_t)1 << 20)
#define DB_COMPACT_ROWS 256u
#define DB_COMPACT_LAST 24u
#define DB_COMPACT_ROUNDS 64

/** @brief Extend the row maps to @p rows old rows, numbering those that stay after the ones known; 0 or -1. */
static int db_compact_number(DbCompact *c, size_t rows, const uint8_t *drop) {
    if (rows > c->cap) {
        size_t cap = rows + rows / 8 + 4096;
        uint8_t *d = (uint8_t *)gv_realloc(c->drop, cap);
        if (d != NULL) c->drop = d;
        size_t *t = (size_t *)gv_realloc(c->to, cap * sizeof(size_t));
        if (t != NULL) c->to = t;
        if (d == NULL || t == NULL) return -1;
        c->cap = cap;
    }
    size_t next = c->rows > 0 ? c->to[c->rows - 1] + (c->drop[c->rows - 1] == 0) : 0;
    for (size_t i = c->rows; i < rows; ++i) {
        c->drop[i] = drop != NULL && drop[i] != 0;
        c->to[i] = next;
        next += c->drop[i] == 0;
    }
    c->rows = rows;
    return 0;
}

static void db_compact_enter(const DbCompact *c) {
    if (!c->held) db_maint_read_lock(c->db);
}

static void db_compact_leave(const DbCompact *c) {
    if (!c->held) pthread_rwlock_unlock(&c->db->rwlock);
}

/** @brief Copy the current state of old row @p row; writers excluded. 0 or -1. */
static int db_compact_read(const DbCompact *c, size_t row, float *vec, DbCompactRow *out) {
    size_t off;
    memcpy(vec, soa_storage_row(c->old, row), c->old->dimension * sizeof(float));
    out->stamp = soa_storage_seg(c->old, row, &off)->insert_timestamps[off];
    out->created = soa_storage_create_version(c->old, row);
    out->deleted_at = soa_storage_delete_version(c->old, row);
    out->dead = soa_storage_is_deleted(c->old, row) != 0;
    return soa_storage_copy_metadata(c->old, row, &out->metadata);
}

/** @brief Append a copied row to the new rows; its metadata moves there. 0 or -1. */
static int db_compact_append(DbCompact *c, const float *vec, DbCompactRow *r, size_t at) {
    const char *few[32] = { NULL };
    const char **kv = few;
    size_t n = 0, slot = 0;
    for (const GV_Metadata *m = r->metadata; m != NULL; m = m->next) n++;
    if (n > 16 && (kv = (const char **)gv_alloc(2 * n * sizeof(*kv))) == NULL) return -1;
    size_t i = 0;
    for (const GV_Metadata *m = r->metadata; m != NULL; m = m->next, ++i) {
        kv[i] = m->key;
        kv[n + i] = m->value;
    }
    int rc = db_insert_locked(c->side, vec, c->side->dimension, kv, kv + n, n, &slot);
    if (kv != few) gv_free(kv);
    return rc == 0 && slot == at ? 0 : -1;
}

/** @brief Give new row @p at the vector and metadata a copied row changed to; 0 or -1. */
static int db_compact_change(DbCompact *c, const float *vec, DbCompactRow *r, size_t at, unsigned what) {
    GV_Database *side = c->side;
    GV_SoAStorage *rows = side->soa_storage;
    if ((what & GV_SOA_CHANGED_VECTOR) && db_index_update(side, at, vec, side->dimension) != 0) return -1;
    if (!(what & GV_SOA_CHANGED_META)) return 0;
    if (side->metadata_index != NULL &&
        metadata_index_update(side->metadata_index, at, soa_storage_get_metadata(rows, at), r->metadata) != 0)
        return -1;
    if (soa_storage_update_metadata(rows, at, r->metadata) != 0) return -1;
    r->metadata = NULL;
    gv_db_text_touch(side, at, NULL, 0);
    return 0;
}

/** @brief Bring the new rows up to the old state of @p n rows: those in @p list, or the ones from @p first on. 0 or -1. */
static int db_compact_sync(DbCompact *c, const GV_SoAChange *list, size_t first, size_t n) {
    size_t dim = c->old->dimension, batch = DB_COMPACT_BYTES / (dim * sizeof(float));
    batch = batch < 1 ? 1 : batch > DB_COMPACT_ROWS ? DB_COMPACT_ROWS : batch;
    if (batch > n) batch = n;
    if (n == 0) return 0;
    float *vec = (float *)gv_alloc(batch * dim * sizeof(float));
    DbCompactRow *got = (DbCompactRow *)gv_calloc(batch, sizeof(*got));
    int rc = vec != NULL && got != NULL ? 0 : -1;
    for (size_t i = 0; rc == 0 && i < n; i += batch) {
        size_t k = n - i < batch ? n - i : batch;
        memset(got, 0, k * sizeof(*got));
        db_compact_enter(c);
        for (size_t j = 0; rc == 0 && j < k; ++j) {
            size_t row = list != NULL ? list[i + j].row : first + i + j;
            if (!c->drop[row]) rc = db_compact_read(c, row, vec + j * dim, &got[j]);
        }
        db_compact_leave(c);
        for (size_t j = 0; j < k; ++j) {
            size_t row = list != NULL ? list[i + j].row : first + i + j;
            GV_SoAStorage *rows = c->side->soa_storage;
            size_t at = c->to[row];
            if (rc == 0 && !c->drop[row]) {
                if (list == NULL) rc = db_compact_append(c, vec + j * dim, &got[j], at);
                else if (!got[j].dead) rc = db_compact_change(c, vec + j * dim, &got[j], at, list[i + j].what);
                if (rc == 0 && got[j].dead && soa_storage_is_deleted(rows, at) == 0)
                    rc = db_delete_slot_locked(c->side, at);
                if (rc == 0) {
                    soa_storage_set_create_version(rows, at, got[j].created);
                    soa_storage_set_delete_version(rows, at, got[j].deleted_at);
                    (void)soa_storage_set_timestamp(rows, at, got[j].stamp);
                }
            }
            metadata_free(got[j].metadata);
        }
    }
    gv_free(vec);
    gv_free(got);
    return rc;
}

/** @brief Copy the rows that stay, a megabyte per hold of the read lock; 0 or -1. */
static int db_compact_copy_rows(DbCompact *c, size_t rows) {
    size_t batch = DB_COMPACT_BYTES / (c->old->dimension * sizeof(float)) + 1;
    int rc = 0;
    for (size_t i = 0; rc == 0 && i < rows; i += batch) {
        size_t end = rows - i < batch ? rows : i + batch;
        db_compact_enter(c);
        rc = soa_storage_copy_kept(c->side->soa_storage, c->old, i, end, c->drop);
        db_compact_leave(c);
    }
    return gv_pf_damaged(c->old->pf) ? -1 : rc;
}

/** @brief Build the index and the metadata index over the copied rows; no lock needed. 0 or -1. */
static int db_compact_index_rows(DbCompact *c) {
    GV_Database *side = c->side;
    if (db_compact_build_index(c->db, side->soa_storage, &side->hnsw_index, &side->root) != 0) return -1;
    if (gv_db_text_fork(side, c->db) != 0) return -1;
    if (c->db->metadata_index == NULL) return 0;
    side->metadata_index = metadata_index_create();
    if (side->metadata_index == NULL) return -1;
    for (size_t i = 0; i < side->soa_storage->count; ++i) {
        if (metadata_index_update(side->metadata_index, i, NULL, soa_storage_get_metadata(side->soa_storage, i)) != 0)
            return -1;
    }
    return 0;
}

/** @brief Apply what writers did since the last round, returning how many rows that was in @p done; 0 or -1. */
static int db_compact_round(DbCompact *c, size_t *done) {
    GV_SoAChange *list = NULL;
    size_t n = 0, from = c->rows, slots = c->side->soa_storage->count;
    db_compact_enter(c);
    size_t to = c->old->count;
    int rc = soa_watch_take(c->old, &c->watch, &list, &n);
    db_compact_leave(c);
    if (rc == 0) rc = db_compact_number(c, to, NULL);
    if (rc == 0) rc = db_compact_sync(c, list, 0, n);
    if (rc == 0) rc = db_compact_sync(c, NULL, from, to - from);
    gv_free(list);
    size_t added = c->side->soa_storage->count - slots;
    if (rc == 0 && !c->held && added > 0 && c->type == GV_INDEX_TYPE_HNSW) {
        size_t *ids = (size_t *)gv_alloc(added * sizeof(size_t));
        for (size_t i = 0; ids != NULL && i < added; ++i) ids[i] = slots + i;
        if (ids != NULL) (void)gv_hnsw_link_vectors(c->side->hnsw_index, ids, added, db_compact_threads(c->db));
        gv_free(ids);
        if (gv_hnsw_reserve(c->side->hnsw_index, added + 1024) != 0) rc = -1;
    }
    *done = n + (to - from);
    return rc;
}

/** @brief Log the renumbering; write lock held. 0 or -1 with the log unchanged. */
static int db_compact_log(DbCompact *c, GV_WAL **owed, uint64_t *mark) {
    GV_Database *db = c->db;
    if (db->wal == NULL || db->wal_replaying) return 0;
    int deferred = 0;
    pthread_mutex_lock(&db->wal_mutex);
    *mark = wal_mark(db->wal);
    int rc = wal_append_compact(db->wal, c->drop, c->rows, &deferred);
    if (rc == 0) __atomic_add_fetch(&db->total_wal_records, 1, __ATOMIC_RELAXED);
    pthread_mutex_unlock(&db->wal_mutex);
    if (rc == 0 && deferred) *owed = db->wal;
    return rc;
}

/** @brief Carry the tier history over to the new numbering; write lock held. */
static void db_compact_tiers(DbCompact *c) {
    GV_Database *db = c->db;
    if (db->tiered_storage == NULL) return;
    size_t fresh = c->side->soa_storage->count;
    for (size_t i = 0; i < c->rows; ++i)
        if (c->drop[i]) c->to[i] = (size_t)-1;
    if (tiered_storage_remap(db->tiered_storage, c->to, c->rows, fresh) == 0) return;
    GV_LOG_WARN("db_compact: tier state remap failed - tier history reset");
    tiered_storage_destroy(db->tiered_storage);
    db->tiered_storage = tiered_storage_create(fresh);
    if (db->tiered_storage == NULL) db->tiering_enabled = 0;
}

/** @brief Trade the live rows and indexes for the new ones, leaving the old ones in the side database; write lock held. */
static void db_compact_swap(DbCompact *c) {
    GV_Database *db = c->db, *side = c->side;
    GV_SoAStorage *rows = db->soa_storage;
    void *index = db->hnsw_index;
    GV_KDNode *root = db->root;
    GV_MetadataIndex *meta = db->metadata_index;
    soa_watch_end(c->old, &c->watch);
    db->soa_storage = side->soa_storage;
    db->hnsw_index = side->hnsw_index;
    db->root = side->root;
    if (side->metadata_index != NULL) db->metadata_index = side->metadata_index;
    side->soa_storage = rows;
    side->hnsw_index = index;
    side->root = root;
    side->metadata_index = side->metadata_index != NULL ? meta : NULL;
    side->snapshot = db->snapshot;
    db->snapshot = NULL;
    gv_db_text_swap(db, side);
    db_compact_tiers(c);
    db->txn_pending_n = 0;
    db->generation += 1;
    __atomic_add_fetch(&db->compaction_epoch, 1, __ATOMIC_SEQ_CST);
    db_refresh_count(db);
}

/** @brief Apply the last changes, log the renumbering and swap, all under the write lock; 0 or -1 with nothing changed. */
static int db_compact_commit(DbCompact *c, GV_WAL **owed) {
    GV_Database *db = c->db;
    size_t done;
    uint64_t mark = 0;
    int defer = db_set_hnsw_defer_link(1);
    db_write_lock(db);
    c->held = 1;
    int rc = db_compact_round(c, &done);
    if (rc == 0) rc = db_compact_log(c, owed, &mark);
    if (rc == 0 && point_id_remap(db->id_map, c->drop, c->to, c->rows) != 0) {
        rc = -1;
        if (!db->wal_replaying) db_wal_undo_locked(db, mark);
        *owed = NULL;
    }
    if (rc == 0) db_compact_swap(c);
    else soa_watch_end(c->old, &c->watch);
    pthread_rwlock_unlock(&db->rwlock);
    c->held = 0;
    (void)db_set_hnsw_defer_link(defer);
    return rc;
}

/** @brief Free the rows and indexes the side database holds and @p c itself. */
static void db_compact_free(DbCompact *c) {
    GV_Database *side = c->side;
    if (side != NULL) {
        db_free_rows(side);
        gv_free(side);
    }
    gv_free(c->dead);
    gv_free(c->drop);
    gv_free(c->to);
}

/** @brief Number the rows and start watching for changes to them; without @p drop every tombstone leaves. 0 or -1. */
static int db_compact_begin(DbCompact *c, const uint8_t *drop) {
    GV_Database *db = c->db;
    size_t cap = 0, rows = 0;
    int rc = 1;
    while (rc > 0) {
        gv_free(c->dead);
        c->dead = (uint8_t *)gv_calloc(cap + 1, 1);
        if (c->dead == NULL) return -1;
        db_maint_read_lock(db);
        c->old = db_row_store(db);
        rows = c->old->count;
        if (rows <= cap) {
            rc = soa_watch_begin(c->old, &c->watch, 0);
            soa_storage_copy_deleted(c->old, rows, c->dead);
        }
        pthread_rwlock_unlock(&db->rwlock);
        cap = rows + rows / 16 + 1024;
    }
    return rc == 0 ? db_compact_number(c, rows, drop != NULL ? drop : c->dead) : -1;
}

/** @brief Tombstone the kept rows that were tombstones already when the compaction began; 0 or -1. */
static int db_compact_bury(DbCompact *c) {
    for (size_t i = 0; i < c->rows; ++i)
        if (c->dead[i] && !c->drop[i] && db_delete_slot_locked(c->side, c->to[i]) != 0) return -1;
    return 0;
}

int db_compact_rows(GV_Database *db, const uint8_t *drop) {
    if (!db_compact_supported(db)) return -1;
    DbCompact c = {.db = db, .type = db->index_type};
    GV_WAL *owed = NULL;
    c.side = (GV_Database *)gv_calloc(1, sizeof(*c.side));
    int rc = c.side != NULL ? db_compact_begin(&c, drop) : -1;
    db_maint_step("compact-begun");
    if (rc == 0) {
        GV_Database *side = c.side;
        size_t kept = c.rows > 0 ? c.to[c.rows - 1] + (c.drop[c.rows - 1] == 0) : 0;
        side->dimension = db->dimension;
        side->index_type = db->index_type;
        side->soa_storage = soa_storage_create(c.old->dimension, kept + kept / 64 + 256);
        if (side->soa_storage != NULL) soa_storage_bind_database(side->soa_storage, db);
        rc = side->soa_storage != NULL && side->soa_storage->owner_db != NULL &&
             gv_pf_verify_all(c.old->pf) == 0 ? db_compact_copy_rows(&c, c.rows) : -1;
        db_maint_step("compact-copied");
    }
    if (rc == 0) rc = db_compact_index_rows(&c);
    if (rc == 0) rc = db_compact_bury(&c);
    db_maint_step("compact-built");
    int defer = db_set_hnsw_defer_link(1);
    size_t done = SIZE_MAX;
    for (int r = 0; rc == 0 && done > DB_COMPACT_LAST && r < DB_COMPACT_ROUNDS; ++r) rc = db_compact_round(&c, &done);
    (void)db_set_hnsw_defer_link(defer);
    if (rc == 0) rc = point_id_remap_reserve(db->id_map);
    db_maint_step("compact-caught-up");
    if (rc == 0) {
        rc = db_compact_commit(&c, &owed);
    } else if (c.old != NULL) {
        db_maint_read_lock(db);
        soa_watch_end(c.old, &c.watch);
        pthread_rwlock_unlock(&db->rwlock);
    }
    db_maint_step("compact-swapped");
    if (rc == 0) {
        if (db->wal_replaying && c.type == GV_INDEX_TYPE_HNSW) gv_hnsw_bulk_begin(db->hnsw_index);
        if (db_wal_settle(owed) != 0) {
            GV_LOG_ERROR("db_compact: WAL fsync failed - the log rejects writes until the next save");
            rc = -1;
        } else if (db->wal != NULL && !db->wal_replaying) {
            __atomic_add_fetch(&db->log_compactions, 1, __ATOMIC_RELEASE);
        }
        if (!db->wal_replaying) db_link_resume(db);
    } else {
        GV_LOG_ERROR("db_compact: compaction given up, the database is unchanged");
    }
    db_compact_free(&c);
    return rc;
}

/** @brief Compact when at least @p ratio of the rows are tombstones, then checkpoint; caller holds maint_mutex. 0 or -1. */
static int db_compact_held(GV_Database *db, double ratio) {
    pthread_rwlock_rdlock(&db->rwlock);
    const GV_SoAStorage *rows = db_row_store(db);
    int due = rows != NULL && rows->deleted_count > 0 && (double)rows->deleted_count >= ratio * (double)rows->count;
    pthread_rwlock_unlock(&db->rwlock);
    if (!due) return 0;
    if (db_compact_rows(db, NULL) != 0) return -1;
    if (db->filepath == NULL) return 0;
    if (db_save_held(db, db->filepath) == 0) return 0;
    GV_LOG_ERROR("db_compact: checkpoint after compaction failed - the log still describes every row");
    return -1;
}

int db_compact_now(GV_Database *db) {
    if (db == NULL || !db_compact_supported(db)) return -1;
    pthread_mutex_lock(&db->maint_mutex);
    int rc = db_compact_held(db, 0.0);
    pthread_mutex_unlock(&db->maint_mutex);
    return rc;
}

uint64_t db_compaction_epoch(const GV_Database *db) {
    return db != NULL ? __atomic_load_n(&db->compaction_epoch, __ATOMIC_SEQ_CST) : 0;
}

int db_wal_failed(GV_Database *db) {
    if (db == NULL) return 0;
    pthread_rwlock_rdlock(&db->rwlock);
    int failed = db->wal != NULL && wal_is_failed(db->wal);
    pthread_rwlock_unlock(&db->rwlock);
    return failed;
}

int db_value_store_enable(GV_Database *db, const char *path) {
    if (!db || !path) return -1;
    if (db->value_store) return 0;
    db->value_store = value_store_open(path);
    return db->value_store ? 0 : -1;
}

int db_value_store_put(GV_Database *db, uint64_t key, const void *value, size_t len) {
    if (!db || !db->value_store) return -1;
    return value_store_put(db->value_store, key, value, len);
}

int db_value_store_get(GV_Database *db, uint64_t key, void **value_out, size_t *len_out) {
    if (!db || !db->value_store) return -1;
    return value_store_get(db->value_store, key, value_out, len_out);
}

int db_value_store_delete(GV_Database *db, uint64_t key) {
    if (!db || !db->value_store) return -1;
    return value_store_delete(db->value_store, key);
}

int db_value_store_gc(GV_Database *db) {
    if (!db || !db->value_store) return -1;
    return value_store_gc(db->value_store);
}

#define DB_MAINT_JOBS 64

/** @brief Run IVFDISK posting maintenance, one job per hold of the write lock so queries and writes get in between. */
static void db_compact_postings(GV_Database *db) {
    GV_IVFDiskMaintenanceConfig cfg;
    ivfdisk_maintenance_config_init(&cfg);
    cfg.max_jobs_per_run = 1;
    for (int job = 0; job < DB_MAINT_JOBS; ++job) {
        GV_IVFDiskMaintenanceStats did = {0};
        db_write_lock(db);
        if (job == 0) ivfdisk_head_checkpoint_if_needed((GV_IVFDiskIndex *)db->hnsw_index);
        int rc = ivfdisk_maintenance_run((GV_IVFDiskIndex *)db->hnsw_index, &cfg, &did);
        pthread_rwlock_unlock(&db->rwlock);
        if (rc != 0 || did.jobs_run == 0) break;
    }
}

int db_compact(GV_Database *db) {
    if (db == NULL) {
        return -1;
    }

    size_t arena_mark = gv_tls_arena_mark();
    pthread_mutex_lock(&db->maint_mutex);
    int rc = db_compact_supported(db) ? db_compact_held(db, db->deleted_ratio_threshold) : 0;
    pthread_mutex_unlock(&db->maint_mutex);
    (void)db_wal_checkpoint_if_needed(db, db->wal_compaction_threshold);

    if (db->index_type == GV_INDEX_TYPE_IVFDISK && db->hnsw_index != NULL) db_compact_postings(db);

    if (db->index_type == GV_INDEX_TYPE_DISKANN && db->hnsw_index != NULL) {
        db_write_lock(db);
        diskann_consolidate((GV_DiskANNIndex *)db->hnsw_index);
        db_mark_unlogged(db);
        pthread_rwlock_unlock(&db->rwlock);
    }

    gv_tls_arena_rewind(arena_mark);
    return rc;
}

static void *db_compaction_thread(void *arg) {
    GV_Database *db = (GV_Database *)arg;
    if (db == NULL) {
        return NULL;
    }

    pthread_mutex_lock(&db->compaction_mutex);

    while (db->compaction_running) {
        struct timespec timeout;
        clock_gettime(CLOCK_REALTIME, &timeout);
        timeout.tv_sec += db->compaction_interval_sec;

        int wait_result = pthread_cond_timedwait(&db->compaction_cond,
                                                  &db->compaction_mutex,
                                                  &timeout);

        if (wait_result == ETIMEDOUT || wait_result == 0) {
            db_compact(db);
        }
    }

    pthread_mutex_unlock(&db->compaction_mutex);
    return NULL;
}

int db_start_background_compaction(GV_Database *db) {
    if (db == NULL) {
        return -1;
    }

    pthread_mutex_lock(&db->compaction_mutex);

    if (db->compaction_running) {
        pthread_mutex_unlock(&db->compaction_mutex);
        return 0;
    }

    int result = pthread_create(&db->compaction_thread, NULL,
                                db_compaction_thread, db);
    db->compaction_running = result == 0;

    pthread_mutex_unlock(&db->compaction_mutex);

    return result == 0 ? 0 : -1;
}

void db_stop_background_compaction(GV_Database *db) {
    if (db == NULL) {
        return;
    }

    pthread_mutex_lock(&db->compaction_mutex);

    if (!db->compaction_running) {
        pthread_mutex_unlock(&db->compaction_mutex);
        return;
    }

    db->compaction_running = 0;
    pthread_cond_signal(&db->compaction_cond);
    pthread_mutex_unlock(&db->compaction_mutex);

    pthread_join(db->compaction_thread, NULL);
}

void db_set_compaction_interval(GV_Database *db, size_t interval_sec) {
    if (db == NULL) {
        return;
    }
    pthread_mutex_lock(&db->compaction_mutex);
    db->compaction_interval_sec = interval_sec;
    pthread_cond_signal(&db->compaction_cond);
    pthread_mutex_unlock(&db->compaction_mutex);
}

void db_set_wal_compaction_threshold(GV_Database *db, size_t threshold_bytes) {
    if (db == NULL) {
        return;
    }
    db->wal_compaction_threshold = threshold_bytes;
}

void db_set_deleted_ratio_threshold(GV_Database *db, double ratio) {
    if (db == NULL) {
        return;
    }
    if (ratio < 0.0) {
        ratio = 0.0;
    }
    if (ratio > 1.0) {
        ratio = 1.0;
    }
    db->deleted_ratio_threshold = ratio;
}

