#include <stdint.h>
#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#ifndef _WIN32
#include <unistd.h>
#endif

#include "core/types.h"
#include "core/scope.h"
#include "core/memory.h"
#include "core/log.h"
#include "core/utils.h"
#include "core/compat.h"
#include "core/sim_time.h"

#include "storage/database.h"
#include "storage/db_internal.h"
#include "storage/db_text.h"
#include "storage/wal.h"
#include "storage/soa_storage.h"
#include "storage/tiered_storage.h"
#include "search/distance.h"
#include "schema/metadata.h"
#include "schema/vector.h"
#include "multimodal/metadata_index.h"
#include "index/hnsw.h"
#include "index/ivfpq.h"
#include "index/kdtree.h"
#include "index/sparse_index.h"
#include "index/flat.h"
#include "index/ivf_base.h"
#include "index/ivf_parallel.h"
#include "index/ivfflat.h"
#include "index/ivfdisk.h"
#include "index/diskann.h"
#include "index/ivfsq8.h"
#include "index/ivfturboquant.h"
#include "index/pq.h"
#include "index/lsh.h"
#include "index/rabitq.h"
#include "admin/cdc.h"
#include "admin/webhook.h"
#include "specialized/point_id.h"
#include "index/ivf_retrain.h"

static _Thread_local uint64_t g_txn_commit_stamp = 0;
void db_set_commit_stamp(uint64_t stamp) { g_txn_commit_stamp = stamp; }

static _Thread_local int g_txn_wal_suppress = 0;
void db_set_wal_suppress(int on) { g_txn_wal_suppress = on; }

static _Thread_local int g_wal_batch_depth = 0;
static _Thread_local GV_WalOwed g_wal_batch_owed;

static _Thread_local int g_hnsw_defer_link = 0;
static _Thread_local int g_ivfdisk_defer = 0;

int db_set_hnsw_defer_link(int on) {
    int prev = g_hnsw_defer_link;
    g_hnsw_defer_link = on;
    return prev;
}

void db_write_lock(GV_Database *db) {
    pthread_mutex_lock(&db->save_mutex);
    pthread_mutex_unlock(&db->save_mutex);
    pthread_rwlock_wrlock(&db->rwlock);
}

void db_maint_read_lock(GV_Database *db) {
    pthread_mutex_lock(&db->save_mutex);
    pthread_rwlock_rdlock(&db->rwlock);
    pthread_mutex_unlock(&db->save_mutex);
}

/** @brief Open a thread-local WAL batch that coalesces deferred fsyncs. */
void db_wal_batch_begin(void) { g_wal_batch_depth++; }

int db_wal_batch_active(void) { return g_wal_batch_depth > 0; }

/** @brief Run what this thread held back until its batch settled. */
static void db_batch_settled(int durable) { db_on_settled_run(db_on_settled_swap(NULL), durable); }

/** @brief Close a WAL batch; the outermost end performs the owed fsync and publishes or cancels deferred events. */
int db_wal_batch_end(void) {
    if (g_wal_batch_depth > 0 && --g_wal_batch_depth > 0) return 0;
    int durable = wal_settle(&g_wal_batch_owed) == 0;
    db_batch_settled(durable);
    if (!durable) {
        GV_LOG_ERROR("db_wal_batch_end: WAL fsync failed - batch not durable");
        return -1;
    }
    return 0;
}

int db_wal_batch_owes(void) { return g_wal_batch_owed.wal != NULL || g_wal_batch_owed.lost; }

void db_wal_batch_drop(void) {
    if (g_wal_batch_depth > 0 && --g_wal_batch_depth > 0) return;
    wal_forget(&g_wal_batch_owed);
    db_batch_settled(1);
}

/** A batch whose end was left to the log's own thread. */
typedef struct {
    DbOnSettled *list;
    GV_WalDone done;
    void *arg;
} DbAck;

static void db_ack_settled(void *arg, int rc) {
    DbAck *ack = (DbAck *)arg;
    db_on_settled_run(ack->list, rc == 0);
    ack->done(ack->arg, rc);
    gv_free(ack);
}

int db_wal_batch_end_later(GV_WalDone done, void *arg) {
    DbAck *ack = g_wal_batch_depth == 1 && db_wal_batch_owes() ? (DbAck *)gv_alloc(sizeof(*ack)) : NULL;
    if (ack == NULL) return db_wal_batch_end();
    *ack = (DbAck){ .list = db_on_settled_swap(NULL), .done = done, .arg = arg };
    DbOnSettled *list = ack->list;
    if (wal_settle_later(&g_wal_batch_owed, db_ack_settled, ack) == 0) {
        g_wal_batch_depth = 0;
        return 1;
    }
    (void)db_on_settled_swap(list);
    gv_free(ack);
    return db_wal_batch_end();
}

int db_wal_settle(GV_WalOwed *owed) {
    if (g_wal_batch_depth == 0) return wal_settle(owed);
    wal_owed_join(&g_wal_batch_owed, owed);
    return 0;
}

int db_vector_is_finite(const float *data, size_t n) {
    if (data == NULL) return 0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(data[i])) return 0;
    }
    return 1;
}

GV_SoAStorage *db_row_store(const GV_Database *db) {
    if (db == NULL) return NULL;
    GV_SoAStorage *own = NULL;
    switch (db->index_type) {
        case GV_INDEX_TYPE_FLAT:   own = flat_get_storage(db->hnsw_index); break;
        case GV_INDEX_TYPE_LSH:    own = lsh_get_storage(db->hnsw_index); break;
        case GV_INDEX_TYPE_RABITQ: own = rabitq_get_storage(db->hnsw_index); break;
        default: break;
    }
    return own != NULL ? own : db->soa_storage;
}

size_t db_slot_count(const GV_Database *db) {
    if (db == NULL) return 0;
    GV_SoAStorage *rows = db_row_store(db);
    if (rows != NULL) return rows->count;
    if (db->hnsw_index == NULL) return db->count;
    switch (db->index_type) {
        case GV_INDEX_TYPE_IVFPQ:         return gv_ivfpq_count(db->hnsw_index);
        case GV_INDEX_TYPE_IVFFLAT:       return ivfflat_next_id(db->hnsw_index);
        case GV_INDEX_TYPE_IVFSQ8:        return ivfsq8_next_id(db->hnsw_index);
        case GV_INDEX_TYPE_IVFTURBOQUANT: return ivfturboquant_next_id(db->hnsw_index);
        case GV_INDEX_TYPE_PQ:            return pq_next_id(db->hnsw_index);
        default:                          return db->count;
    }
}

/** @brief Thread-scratch copy of @p data, cosine-normalised when the database normalises. */
static float *db_prepare_raw(const GV_Database *db, const float *data, size_t dimension,
                             int *on_heap) {
    float *copy = (float *)gv_tls_alloc_or_heap(dimension * sizeof(float), sizeof(float), on_heap);
    if (copy == NULL) return NULL;
    memcpy(copy, data, dimension * sizeof(float));
    if (db->cosine_normalized) ivf_normalize(copy, dimension);
    return copy;
}

/** @brief Set the pairs of parallel key/value arrays on @p v, skipping NULL ones; 0, or -1 with its metadata freed. */
static int db_set_pairs(GV_Vector *v, const char *const *keys, const char *const *values, size_t count) {
    for (size_t i = 0; i < count; i++) {
        if (keys[i] != NULL && values[i] != NULL && vector_set_metadata(v, keys[i], values[i]) != 0) {
            vector_clear_metadata(v);
            return -1;
        }
    }
    return 0;
}

/** @brief Add the pairs of parallel key/value arrays to the metadata index, skipping NULL ones and those a later pair replaces. */
static void db_index_pairs(GV_Database *db, const char *const *keys, const char *const *values, size_t count,
                           size_t slot) {
    for (size_t i = 0; db->metadata_index != NULL && i < count; i++) {
        if (keys[i] == NULL || values[i] == NULL) continue;
        size_t j = i + 1;
        while (j < count && (keys[j] == NULL || values[j] == NULL || strcmp(keys[j], keys[i]) != 0)) j++;
        if (j == count) metadata_index_add(db->metadata_index, keys[i], values[i], slot);
    }
}

/** @brief Hand an owned GV_Vector to a non-graph index insert; the index owns it on success. */
static int db_index_insert_vector(GV_Database *db, GV_Vector *v) {
    switch (db->index_type) {
        case GV_INDEX_TYPE_IVFPQ:         return gv_ivfpq_insert(db->hnsw_index, v);
        case GV_INDEX_TYPE_FLAT:          return flat_insert(db->hnsw_index, v);
        case GV_INDEX_TYPE_IVFFLAT:       return ivfflat_insert(db->hnsw_index, v);
        case GV_INDEX_TYPE_IVFSQ8:        return ivfsq8_insert(db->hnsw_index, v);
        case GV_INDEX_TYPE_IVFTURBOQUANT: return ivfturboquant_insert(db->hnsw_index, v);
        case GV_INDEX_TYPE_PQ:            return pq_insert(db->hnsw_index, v);
        case GV_INDEX_TYPE_LSH:           return lsh_insert(db->hnsw_index, v);
        case GV_INDEX_TYPE_RABITQ:        return rabitq_insert(db->hnsw_index, v);
        default:                          return -1;
    }
}

int db_insert_locked(GV_Database *db, const float *data, size_t dimension,
                     const char *const *keys, const char *const *values, size_t count,
                     size_t *out_slot) {
    if (db->index_type == GV_INDEX_TYPE_SPARSE) return -1;
    if (db->index_type != GV_INDEX_TYPE_KDTREE && db->hnsw_index == NULL) return -1;
    size_t slot = db_slot_count(db);

    int on_heap = 0;
    float *nd = db_prepare_raw(db, data, dimension, &on_heap);
    if (nd == NULL) return -1;
    GV_Vector pairs = { dimension, NULL, NULL };
    if (db_set_pairs(&pairs, keys, values, count) != 0) {
        gv_tls_free_or_heap(nd, on_heap);
        return -1;
    }
    GV_Metadata *meta = pairs.metadata;

    GV_SoAStorage *soa = db->soa_storage;
    int status = -1;
    switch (db->index_type) {
        case GV_INDEX_TYPE_KDTREE: {
            size_t vi = soa ? soa_storage_add(soa, nd, meta) : (size_t)-1;
            if (vi == (size_t)-1) break;
            meta = NULL;
            status = kdtree_insert(&db->root, soa, vi, 0);
            if (status != 0) soa_storage_mark_deleted(soa, vi);
            break;
        }
        case GV_INDEX_TYPE_HNSW: {
            GV_Vector v = { dimension, nd, meta };
            status = g_hnsw_defer_link ? gv_hnsw_insert_deferred(db->hnsw_index, &v, NULL)
                                       : gv_hnsw_insert(db->hnsw_index, &v);
            meta = v.metadata;
            break;
        }
        case GV_INDEX_TYPE_DISKANN: {
            size_t vi = soa ? soa_storage_add(soa, nd, meta) : (size_t)-1;
            if (vi == (size_t)-1) break;
            meta = NULL;
            status = diskann_insert((GV_DiskANNIndex *)db->hnsw_index,
                                    soa_storage_get_data(soa, vi), dimension);
            if (status != 0) soa_storage_mark_deleted(soa, vi);
            break;
        }
        case GV_INDEX_TYPE_IVFDISK: {
            GV_IVFDiskIndex *idx = (GV_IVFDiskIndex *)db->hnsw_index;
            if (soa == NULL || ivfdisk_is_trained(idx) == 0) break;
            size_t vi = soa_storage_add(soa, nd, meta);
            if (vi == (size_t)-1) break;
            meta = NULL;
            status = 0;
            if (!db->wal_replaying && !g_ivfdisk_defer) status = ivfdisk_insert(idx, nd, dimension, vi);
            if (status != 0) soa_storage_mark_deleted(soa, vi);
            break;
        }
        case GV_INDEX_TYPE_IVFPQ:
        case GV_INDEX_TYPE_FLAT:
        case GV_INDEX_TYPE_IVFFLAT:
        case GV_INDEX_TYPE_IVFSQ8:
        case GV_INDEX_TYPE_IVFTURBOQUANT:
        case GV_INDEX_TYPE_PQ:
        case GV_INDEX_TYPE_LSH:
        case GV_INDEX_TYPE_RABITQ: {
            GV_Vector *v = vector_create_from_data(dimension, nd);
            if (v == NULL) break;
            v->metadata = meta;
            meta = NULL;
            status = db_index_insert_vector(db, v);
            if (status != 0) vector_destroy(v);
            break;
        }
        default:
            break;
    }
    gv_tls_free_or_heap(nd, on_heap);
    metadata_free(meta);
    if (status != 0) return -1;

    GV_SoAStorage *rows = db_row_store(db);
    if (rows != NULL) {
        size_t placed = rows->count - 1;
        if (placed != slot) {
            GV_LOG_ERROR("db_insert: index placed row at %zu, expected slot %zu", placed, slot);
        }
        slot = placed;
    }
    db_index_pairs(db, keys, values, count, slot);
    gv_db_text_touch(db, slot, keys, count);
    if (out_slot != NULL) *out_slot = slot;
    return 0;
}

/** @brief Remove @p vector_index from the active index without logging. */
static int db_index_delete(GV_Database *db, size_t vector_index) {
    switch (db->index_type) {
        case GV_INDEX_TYPE_KDTREE:
            return kdtree_delete(&db->root, db->soa_storage, vector_index);
        case GV_INDEX_TYPE_HNSW:
            return gv_hnsw_delete_by_vector_index(db->hnsw_index, vector_index);
        case GV_INDEX_TYPE_IVFPQ:
            return gv_ivfpq_delete(db->hnsw_index, vector_index);
        case GV_INDEX_TYPE_SPARSE:
            return sparse_index_delete(db->sparse_index, vector_index);
        case GV_INDEX_TYPE_FLAT:
            return flat_delete(db->hnsw_index, vector_index);
        case GV_INDEX_TYPE_IVFFLAT:
            return ivfflat_delete(db->hnsw_index, vector_index);
        case GV_INDEX_TYPE_IVFSQ8:
            return ivfsq8_delete(db->hnsw_index, vector_index);
        case GV_INDEX_TYPE_IVFTURBOQUANT:
            return ivfturboquant_delete(db->hnsw_index, vector_index);
        case GV_INDEX_TYPE_PQ:
            return pq_delete(db->hnsw_index, vector_index);
        case GV_INDEX_TYPE_LSH:
            return lsh_delete(db->hnsw_index, vector_index);
        case GV_INDEX_TYPE_RABITQ:
            return rabitq_delete(db->hnsw_index, vector_index);
        case GV_INDEX_TYPE_IVFDISK: {
            GV_IVFDiskIndex *disk = (GV_IVFDiskIndex *)db->hnsw_index;
            int st = db->wal_replaying || !ivfdisk_contains(disk, vector_index)
                         ? 0 : ivfdisk_delete(disk, vector_index, NULL);
            return st == 0 ? soa_storage_mark_deleted(db->soa_storage, vector_index) : st;
        }
        case GV_INDEX_TYPE_DISKANN: {
            int st = diskann_delete((GV_DiskANNIndex *)db->hnsw_index, vector_index);
            return st == 0 ? soa_storage_mark_deleted(db->soa_storage, vector_index) : st;
        }
        default:
            return -1;
    }
}

int db_delete_slot_locked(GV_Database *db, size_t vector_index) {
    int status = db_index_delete(db, vector_index);
    GV_SoAStorage *rows = db_row_store(db);
    if (status != 0 && rows != NULL && vector_index < rows->count) {
        status = soa_storage_mark_deleted(rows, vector_index);
    }
    if (status == 0) {
        gv_db_text_touch(db, vector_index, NULL, 0);
        if (db->metadata_index != NULL) {
            if (rows != NULL && vector_index < rows->count) {
                metadata_index_update(db->metadata_index, vector_index,
                                      soa_storage_get_metadata(rows, vector_index), NULL);
            } else {
                metadata_index_remove_vector(db->metadata_index, vector_index);
            }
        }
        const char *id = point_id_reverse_lookup(db->id_map, vector_index);
        if (id != NULL) (void)point_id_remove(db->id_map, id);
        db->generation += 1;
    }
    return status;
}

/** @brief Check that @p vector_index names a live row; caller holds the write lock. */
int db_validate_slot_locked(const GV_Database *db, size_t vector_index) {
    if (db->index_type == GV_INDEX_TYPE_SPARSE) return db->sparse_index != NULL ? 0 : -1;
    if (db->index_type != GV_INDEX_TYPE_KDTREE && db->hnsw_index == NULL) return -1;
    GV_SoAStorage *rows = db_row_store(db);
    if (rows != NULL) {
        if (vector_index >= rows->count) return -1;
        return soa_storage_is_deleted(rows, vector_index) == 0 ? 0 : -1;
    }
    return vector_index < db_slot_count(db) ? 0 : -1;
}

/** @brief Start logging a change: 1 with wal_mutex held and @p mark at the end of the log, 0 when nothing is logged. */
static int db_log_begin(GV_Database *db, uint64_t *mark) {
    if (db->wal == NULL || db->wal_replaying) return 0;
    pthread_mutex_lock(&db->wal_mutex);
    *mark = wal_mark(db->wal);
    return 1;
}

/** @brief Account a WAL append result, recording the deferred-fsync owner in @p owed, and drop wal_mutex; 0 or -1. */
int db_log_end(GV_Database *db, int rc_from_append, GV_WalOwed *owed) {
    if (rc_from_append >= 0) __atomic_add_fetch(&db->total_wal_records, 1, __ATOMIC_RELAXED);
    if (rc_from_append > 0) wal_owe(owed, db->wal);
    pthread_mutex_unlock(&db->wal_mutex);
    return rc_from_append < 0 ? -1 : 0;
}

/** @brief 1 for the IVF index types that have centroid-retrain support (ivf_retrain.c). */
static int db_retrain_supported(GV_IndexType type) {
    return type == GV_INDEX_TYPE_IVFFLAT || type == GV_INDEX_TYPE_IVFSQ8 ||
           type == GV_INDEX_TYPE_IVFTURBOQUANT;
}

void db_wal_undo_locked(GV_Database *db, uint64_t mark, GV_WalOwed *owed) {
    if (owed != NULL) wal_forget(owed);
    if (db->wal == NULL) return;
    pthread_mutex_lock(&db->wal_mutex);
    if (wal_rollback(db->wal, mark) != 0) {
        GV_LOG_ERROR("db: WAL rollback after a failed apply failed - WAL now rejects writes");
    }
    pthread_mutex_unlock(&db->wal_mutex);
}

/** @brief Trigger a background IVF retrain when drift warrants it. */
static void db_maybe_retrain(GV_Database *db) {
    if (!db->retrain_enabled ||
        !db_retrain_supported(db->index_type)) {
        return;
    }
    pthread_mutex_lock(&db->retrain_mutex);
    db->inserts_since_retrain++;
    size_t ins = db->inserts_since_retrain;
    size_t min_vecs = db->retrain_min_new_vectors;
    int already_running = db->retrain_running;
    pthread_mutex_unlock(&db->retrain_mutex);
    if (ins < min_vecs || already_running) return;

    float drift = ivf_retrain_check_drift(db);
    if (drift > 0.0f && drift > 1.0f + db->retrain_drift_threshold) {
        ivf_retrain_trigger(db);
    }
}

#define GV_BATCH_LOCK_CHUNK 256
/** Fewest rows of a chunk an IVF index assigns in parallel. */
#define GV_IVF_BATCH_MIN 32

/** @brief Pre-lock validation of one insert item; returns a GV_BatchStatus. */
static int db_batch_validate(const GV_Database *db, const GV_BatchItem *it) {
    if (it->data == NULL || it->dimension == 0 || it->dimension != db->dimension ||
        (it->n_meta > 0 && (it->keys == NULL || it->values == NULL))) {
        return GV_BATCH_EINVAL;
    }
    return db_vector_is_finite(it->data, it->dimension) ? GV_BATCH_OK : GV_BATCH_ENONFINITE;
}

/**
 * @brief Admit, apply, WAL-log and account one validated item; write lock held.
 * @param applied Set when the index took the row, even if it was then rolled back.
 * @return A GV_BatchStatus.
 */
static int db_insert_item_locked(GV_Database *db, const GV_BatchItem *it, size_t replaces, uint64_t start_us,
                                 GV_WalOwed *owed, size_t *out_slot, uint64_t *out_seq, int *applied) {
    *applied = 0;
    *out_seq = 0;
    if (db_check_capacity_locked(db, 1) != 0) return GV_BATCH_ELIMIT;
    size_t slot = 0;
    if (db_insert_locked(db, it->data, it->dimension, it->keys, it->values, it->n_meta, &slot) != 0) {
        return GV_BATCH_EINSERT;
    }
    *applied = 1;
    *out_slot = slot;
    if (db->wal != NULL && !db->wal_replaying && !g_txn_wal_suppress) {
        pthread_mutex_lock(&db->wal_mutex);
        int r = replaces == SIZE_MAX
                    ? wal_append_insert_at_deferred(db->wal, (uint64_t)slot, it->data, it->dimension,
                                                    it->keys, it->values, it->n_meta)
                    : wal_append_replace_at_deferred(db->wal, (uint64_t)slot, (uint64_t)replaces, it->data,
                                                     it->dimension, it->keys, it->values, it->n_meta);
        if (db_log_end(db, r, owed) != 0) {
            GV_LOG_ERROR("db_insert: WAL append failed - insert at slot %zu rolled back", slot);
            (void)db_delete_slot_locked(db, slot);
            db->count += 1;
            return GV_BATCH_EINSERT;
        }
    }
    db->count += 1;
    GV_SoAStorage *rows = db_row_store(db);
    if (g_txn_commit_stamp != 0 && rows != NULL) {
        soa_storage_set_create_version(rows, slot, g_txn_commit_stamp);
        soa_storage_set_delete_version(rows, slot, 0);
    }
    __atomic_add_fetch(&db->total_inserts, 1, __ATOMIC_RELAXED);
    db->generation += 1;
    db_update_memory_usage(db);
    if (db->tiering_enabled && db->tiered_storage) {
        tiered_storage_record_insert(db->tiered_storage, slot, start_us);
    }
    *out_seq = db_cdc_reserve_locked(db);
    return GV_BATCH_OK;
}

/** @brief Index the IVFDisk rows staged by a deferred batch, one posting segment per head; failures become GV_BATCH_EINSERT. */
static void db_ivfdisk_flush_locked(GV_Database *db, const size_t *idx, size_t m, int *status,
                                    const size_t *slots, size_t *ok, uint64_t mark, GV_WalOwed *owed) {
    if (m == 0) return;
    size_t dim = db->dimension;
    GV_IVFDiskIndex *disk = (GV_IVFDiskIndex *)db->hnsw_index;
    float *buf = (float *)gv_alloc(m * dim * sizeof(float));
    size_t *ids = (size_t *)gv_alloc(m * sizeof(size_t));
    int rc = buf != NULL && ids != NULL ? 0 : -1;
    for (size_t j = 0; j < m && rc == 0; j++) {
        ids[j] = slots[idx[j]];
        rc = soa_storage_read_rows(db->soa_storage, ids[j], 1, buf + j * dim);
    }
    if (rc == 0) rc = ivfdisk_insert_batch(disk, buf, m, dim, ids);
    if (rc != 0) {
        GV_LOG_ERROR("db_insert: IVFDisk batch insert of %zu row(s) failed - rows rolled back", m);
        db_wal_undo_locked(db, mark, owed);
        for (size_t j = 0; j < m; j++) {
            (void)db_delete_slot_locked(db, slots[idx[j]]);
            status[idx[j]] = GV_BATCH_EINSERT;
            __atomic_sub_fetch(&db->total_inserts, 1, __ATOMIC_RELAXED);
            (*ok)--;
        }
    }
    gv_free(buf);
    gv_free(ids);
}

/** Point ids of one locked insert chunk, and the live rows they replace. */
typedef struct {
    const char *const *ids;             /**< Per item; NULL entries have no id. */
    GV_IdMode mode;
    size_t old[GV_BATCH_LOCK_CHUNK];    /**< Live slot an item's id named before, or SIZE_MAX. */
    uint64_t old_seq[GV_BATCH_LOCK_CHUNK];
} DbIdChunk;

/** @brief Look up the live row @p id names; GV_BATCH_EEXISTS when the mode forbids replacing it. */
static int db_id_resolve_locked(GV_Database *db, DbIdChunk *c, size_t i) {
    size_t at = 0;
    c->old[i] = SIZE_MAX;
    c->old_seq[i] = 0;
    if (c->ids[i] == NULL) return GV_BATCH_OK;
    if (db->id_map == NULL) return GV_BATCH_EINSERT;
    if (c->mode == GV_ID_ANY || point_id_get(db->id_map, c->ids[i], &at) != 0 ||
        db_validate_slot_locked(db, at) != 0) return GV_BATCH_OK;
    if (c->mode == GV_ID_INSERT) return GV_BATCH_EEXISTS;
    c->old[i] = at;
    return GV_BATCH_OK;
}

/** @brief Once the chunk is indexed: delete the rows inserted ids replaced, as their insert records say, and map the ids of failed items back. */
static void db_id_settle_locked(GV_Database *db, DbIdChunk *c, size_t n, const int *status, const size_t *slots) {
    for (size_t i = 0; i < n; i++) {
        if (c->ids[i] == NULL || status[i] == GV_BATCH_OK || slots[i] == SIZE_MAX) continue;
        for (size_t j = i + 1; j < n; j++) {
            if (c->old[j] == slots[i]) c->old[j] = c->old[i];
        }
    }
    for (size_t i = n; i-- > 0;) {
        size_t at = 0;
        if (c->ids[i] == NULL || status[i] == GV_BATCH_OK || point_id_get(db->id_map, c->ids[i], &at) != 0 ||
            slots[i] == SIZE_MAX || at != slots[i]) continue;
        if (c->old[i] == SIZE_MAX) (void)point_id_remove(db->id_map, c->ids[i]);
        else (void)point_id_set(db->id_map, c->ids[i], c->old[i]);
    }
    for (size_t i = 0; i < n; i++) {
        if (c->ids[i] == NULL || status[i] != GV_BATCH_OK || c->old[i] == SIZE_MAX) continue;
        if (db_validate_slot_locked(db, c->old[i]) == 0 && db_delete_slot_locked(db, c->old[i]) == 0) {
            c->old_seq[i] = db_cdc_reserve_locked(db);
        } else {
            GV_LOG_ERROR("db_insert: replaced row %zu of id '%s' could not be deleted", c->old[i], c->ids[i]);
            c->old[i] = SIZE_MAX;
        }
    }
}

/** @brief Announce the rows of a chunk to an IVF index, which then finds their lists on the worker pool. */
static void db_ivf_batch_begin(const GV_Database *db, const GV_BatchItem *items, size_t n, const int *status,
                               GV_IVFBatch *batch) {
    if (n < GV_IVF_BATCH_MIN) return;
    switch (db->index_type) {
        case GV_INDEX_TYPE_IVFPQ:
        case GV_INDEX_TYPE_IVFFLAT:
        case GV_INDEX_TYPE_IVFSQ8:
        case GV_INDEX_TYPE_IVFTURBOQUANT:
        case GV_INDEX_TYPE_RABITQ: break;
        default: return;
    }
    size_t dim = db->dimension;
    batch->rows = (float *)gv_alloc(n * (dim * sizeof(float) + sizeof(int)));
    if (batch->rows == NULL) return;
    batch->lists = (int *)(void *)(batch->rows + n * dim);
    batch->dim = dim;
    for (size_t i = 0; i < n; i++) {
        if (status[i] != GV_BATCH_OK) continue;
        float *row = batch->rows + batch->count++ * dim;
        memcpy(row, items[i].data, dim * sizeof(float));
        if (db->cosine_normalized) ivf_normalize(row, dim);
    }
    ivf_set_batch(batch);
}

/**
 * @brief Insert validated @p items[0..n) under one write-lock hold, then link HNSW nodes.
 * @param ids Point ids to map to the new rows, or NULL.
 * @param want Slot the first item has to land on, else nothing is inserted; SIZE_MAX for any.
 * @return Number of items inserted.
 */
static size_t db_insert_items(GV_Database *db, const GV_BatchItem *items, size_t n,
                              uint64_t start_us, int *status, size_t *slots, uint64_t *seqs,
                              GV_WalOwed *owed, DbIdChunk *ids, size_t want) {
    size_t link[GV_BATCH_LOCK_CHUNK];
    size_t staged[GV_BATCH_LOCK_CHUNK];
    size_t nlink = 0, nstaged = 0, ok = 0;
    db_write_lock(db);
    if (want != SIZE_MAX && db_slot_count(db) != want) {
        pthread_rwlock_unlock(&db->rwlock);
        return 0;
    }
    int defer = db->index_type == GV_INDEX_TYPE_HNSW;
    int disk_batch = db->index_type == GV_INDEX_TYPE_IVFDISK &&
                     !db->wal_replaying && db->hnsw_index != NULL && db->soa_storage != NULL &&
                     n > 1;
    uint64_t mark = disk_batch ? wal_mark(db->wal) : 0;
    int prev_defer = db_set_hnsw_defer_link(defer);
    int prev_disk = g_ivfdisk_defer;
    g_ivfdisk_defer = disk_batch;
    GV_IVFBatch batch = {0};
    db_ivf_batch_begin(db, items, n, status, &batch);
    for (size_t i = 0; i < n; i++) {
        if (ids != NULL) {
            slots[i] = SIZE_MAX;
            int rc = db_id_resolve_locked(db, ids, i);
            if (status[i] == GV_BATCH_OK) status[i] = rc;
        }
        if (status[i] != GV_BATCH_OK) continue;
        int applied = 0;
        status[i] = db_insert_item_locked(db, &items[i], ids != NULL ? ids->old[i] : SIZE_MAX, start_us, owed,
                                          &slots[i], &seqs[i], &applied);
        if (status[i] == GV_BATCH_OK) {
            ok++;
            if (ids != NULL && ids->ids[i] != NULL && point_id_set(db->id_map, ids->ids[i], slots[i]) != 0) {
                GV_LOG_ERROR("db_insert: id map update for slot %zu failed", slots[i]);
            }
            if (disk_batch) staged[nstaged++] = i;
        }
        if (defer && applied) link[nlink++] = slots[i];
    }
    g_ivfdisk_defer = prev_disk;
    ivf_set_batch(NULL);
    gv_free(batch.rows);
    if (disk_batch) db_ivfdisk_flush_locked(db, staged, nstaged, status, slots, &ok, mark, owed);
    if (ids != NULL) db_id_settle_locked(db, ids, n, status, slots);
    (void)db_set_hnsw_defer_link(prev_defer);
    pthread_rwlock_unlock(&db->rwlock);

    for (size_t j = 0; j < nstaged; j++) {
        if (status[staged[j]] != GV_BATCH_OK) {
            db_cdc_cancel(db, seqs[staged[j]]);
            seqs[staged[j]] = 0;
        }
    }
    /* cppcheck-suppress uninitvar */
    db_hnsw_link_later(db, link, nlink);
    return ok;
}

/** @brief The single-vector insert behind every db_add_vector* call; fails when @p want is a slot other than the next. */
static int db_insert_common(GV_Database *db, const float *data, size_t dimension,
                            const char *const *keys, const char *const *values, size_t count,
                            size_t *out_index, const char *point_id, size_t want) {
    if (db == NULL) return -1;
    GV_BatchItem it = { data, dimension, keys, values, count };
    int status = db_batch_validate(db, &it);
    if (status != GV_BATCH_OK || db_try_begin_op(db) != 0) return -1;

    uint64_t start_us = db_get_time_us();
    size_t slot = 0;
    uint64_t seq = 0;
    GV_WalOwed owed = { 0 };
    DbIdChunk ids;
    ids.ids = &point_id;
    ids.mode = GV_ID_ANY;
    int rc = db_insert_items(db, &it, 1, start_us, &status, &slot, &seq, &owed,
                             point_id != NULL && db->id_map != NULL ? &ids : NULL, want) == 1 ? 0 : -1;

    if (rc == 0 && db_wal_settle(&owed) != 0) {
        GV_LOG_ERROR("db_add_vector: deferred WAL fsync failed - insert not durable");
        db_cdc_cancel(db, seq);
        rc = -1;
    }
    if (rc == 0) {
        if (out_index != NULL) *out_index = slot;
        db_emit_change_seq(db, seq, GV_CDC_INSERT, GV_EVENT_INSERT, slot, data, dimension);
        db_maybe_retrain(db);
        uint64_t end_us = db_get_time_us();
        db_record_latency_at(db, end_us > start_us ? end_us - start_us : 0, 1, end_us);
    }
    db_decrement_concurrent_ops(db);
    return rc;
}

int db_add_vector(GV_Database *db, const float *data, size_t dimension) {
    return db_insert_common(db, data, dimension, NULL, NULL, 0, NULL, NULL, SIZE_MAX);
}

int db_add_vector_with_metadata(GV_Database *db, const float *data, size_t dimension,
                                const char *metadata_key, const char *metadata_value) {
    if (metadata_key == NULL || metadata_value == NULL) return -1;
    return db_insert_common(db, data, dimension, &metadata_key, &metadata_value, 1, NULL, NULL, SIZE_MAX);
}

int db_add_vector_with_rich_metadata_id(GV_Database *db, const char *point_id, const float *data,
                                        size_t dimension, const char *const *keys,
                                        const char *const *values, size_t count, size_t *out_index) {
    return db_insert_common(db, data, dimension, keys, values, count, out_index, point_id, SIZE_MAX);
}

int db_add_vector_with_rich_metadata_at(GV_Database *db, const float *data, size_t dimension,
                                        const char *const *metadata_keys,
                                        const char *const *metadata_values,
                                        size_t metadata_count, size_t *out_index) {
    return db_insert_common(db, data, dimension, metadata_keys, metadata_values, metadata_count,
                            out_index, NULL, SIZE_MAX);
}

int db_add_vector_with_rich_metadata(GV_Database *db, const float *data, size_t dimension,
                                     const char *const *metadata_keys, const char *const *metadata_values,
                                     size_t metadata_count) {
    return db_insert_common(db, data, dimension, metadata_keys, metadata_values, metadata_count,
                            NULL, NULL, SIZE_MAX);
}

int db_sparse_insert_locked(GV_Database *db, const uint32_t *indices, const float *values,
                            size_t nnz, const char *const *keys, const char *const *vals,
                            size_t count, size_t *out_slot, GV_WalOwed *owed) {
    GV_SparseVector *sv = sparse_vector_create(db->dimension, indices, values, nnz);
    if (sv == NULL) return -1;
    GV_Vector holder = { 0, NULL, NULL };
    if (db_set_pairs(&holder, keys, vals, count) != 0) {
        sparse_vector_destroy(sv);
        return -1;
    }
    if (count > 0) sv->metadata = holder.metadata;
    size_t slot = sparse_index_slot_count(db->sparse_index);
    if (sparse_index_add(db->sparse_index, sv) != 0) {
        sparse_vector_destroy(sv);
        return -1;
    }
    db->count += 1;
    if (db->wal != NULL && !db->wal_replaying) {
        pthread_mutex_lock(&db->wal_mutex);
        int r = wal_append_sparse_insert_at_deferred(db->wal, (uint64_t)slot, indices, values, nnz,
                                                     keys, vals, count);
        if (db_log_end(db, r, owed) != 0) {
            GV_LOG_ERROR("db_add_sparse_vector: WAL append failed - insert at slot %zu rolled back", slot);
            (void)sparse_index_delete(db->sparse_index, slot);
            return -1;
        }
    }
    db_index_pairs(db, keys, vals, count, slot);
    if (out_slot != NULL) *out_slot = slot;
    return 0;
}

int db_add_sparse_vector(GV_Database *db, const uint32_t *indices, const float *values,
                         size_t nnz, size_t dimension,
                         const char *metadata_key, const char *metadata_value) {
    if (db == NULL || db->index_type != GV_INDEX_TYPE_SPARSE || dimension != db->dimension) {
        return -1;
    }
    if ((indices == NULL || values == NULL) && nnz > 0) {
        return -1;
    }
    if (nnz > 0 && !db_vector_is_finite(values, nnz)) {
        return -1;
    }
    for (size_t i = 0; i < nnz; i++) {
        if (indices[i] >= dimension) return -1;
    }
    size_t n_meta = (metadata_key != NULL && metadata_value != NULL) ? 1u : 0u;

    db_write_lock(db);
    size_t slot = 0;
    GV_WalOwed owed = { 0 };
    if (db->sparse_index == NULL ||
        db_sparse_insert_locked(db, indices, values, nnz, &metadata_key, &metadata_value, n_meta,
                                &slot, &owed) != 0) {
        pthread_rwlock_unlock(&db->rwlock);
        return -1;
    }
    __atomic_add_fetch(&db->total_inserts, 1, __ATOMIC_RELAXED);
    db->generation += 1;
    uint64_t seq = db_cdc_reserve_locked(db);
    pthread_rwlock_unlock(&db->rwlock);

    if (db_wal_settle(&owed) != 0) {
        GV_LOG_ERROR("db_add_sparse_vector: deferred WAL fsync failed - insert not durable");
        db_cdc_cancel(db, seq);
        return -1;
    }
    db_emit_change_seq(db, seq, GV_CDC_INSERT, GV_EVENT_INSERT, slot, NULL, 0);
    return 0;
}

/** @brief Train the empty index of @p db on @p data; caller holds the write lock. */
static int db_train_dispatch_locked(GV_Database *db, const float *data, size_t count) {
    switch (db->index_type) {
        case GV_INDEX_TYPE_IVFPQ:         return gv_ivfpq_train(db->hnsw_index, data, count);
        case GV_INDEX_TYPE_IVFFLAT:       return ivfflat_train(db->hnsw_index, data, count);
        case GV_INDEX_TYPE_IVFDISK:       return ivfdisk_train((GV_IVFDiskIndex *)db->hnsw_index, data, count);
        case GV_INDEX_TYPE_IVFSQ8:        return ivfsq8_train(db->hnsw_index, data, count);
        case GV_INDEX_TYPE_IVFTURBOQUANT: return ivfturboquant_train(db->hnsw_index, data, count);
        case GV_INDEX_TYPE_PQ:            return pq_train(db->hnsw_index, data, count);
        default:                          return -1;
    }
}

/** @brief Shared body of the db_*_train entry points; a populated index is retrained from its rows or rejected. */
static int db_train(GV_Database *db, GV_IndexType type, const float *data, size_t count,
                    size_t dimension) {
    if (db == NULL || data == NULL || count == 0 || dimension == 0 || dimension != db->dimension ||
        count > SIZE_MAX / dimension || !db_vector_is_finite(data, count * dimension)) {
        return -1;
    }
    pthread_rwlock_wrlock(&db->rwlock);
    if (db->index_type != type || db->hnsw_index == NULL) {
        pthread_rwlock_unlock(&db->rwlock);
        return -1;
    }
    if (db_slot_count(db) == 0 && db->count == 0) {
        int rc = db_train_dispatch_locked(db, data, count);
        if (rc == 0) db->generation += 1;
        pthread_rwlock_unlock(&db->rwlock);
        if (rc == 0 && type == GV_INDEX_TYPE_IVFDISK && db->filepath != NULL && db_save(db, NULL) != 0) {
            GV_LOG_ERROR("db_train: could not save the trained heads to '%s'", db->filepath);
            rc = -1;
        }
        return rc;
    }
    pthread_rwlock_unlock(&db->rwlock);
    if (!db_retrain_supported(type)) {
        GV_LOG_ERROR("db_train: index type %d already holds rows and has no retrain support", (int)type);
        return -1;
    }
    return gv_db_trigger_retrain(db);
}

int db_ivfpq_train(GV_Database *db, const float *data, size_t count, size_t dimension) {
    return db_train(db, GV_INDEX_TYPE_IVFPQ, data, count, dimension);
}

int db_ivfflat_train(GV_Database *db, const float *data, size_t count, size_t dimension) {
    return db_train(db, GV_INDEX_TYPE_IVFFLAT, data, count, dimension);
}

int db_ivfdisk_train(GV_Database *db, const float *data, size_t count, size_t dimension) {
    return db_train(db, GV_INDEX_TYPE_IVFDISK, data, count, dimension);
}

int db_ivfsq8_train(GV_Database *db, const float *data, size_t count, size_t dimension) {
    return db_train(db, GV_INDEX_TYPE_IVFSQ8, data, count, dimension);
}

int db_ivfturboquant_train(GV_Database *db, const float *data, size_t count, size_t dimension) {
    return db_train(db, GV_INDEX_TYPE_IVFTURBOQUANT, data, count, dimension);
}

int db_pq_train(GV_Database *db, const float *data, size_t count, size_t dimension) {
    return db_train(db, GV_INDEX_TYPE_PQ, data, count, dimension);
}

int db_add_vectors_ex(GV_Database *db, const GV_BatchItem *items, size_t count,
                      size_t *out_indices, int *out_status) {
    return db_insert_batch(db, items, NULL, GV_ID_ANY, count, out_indices, out_status);
}

int db_insert_batch(GV_Database *db, const GV_BatchItem *items, const char *const *ids, GV_IdMode mode,
                    size_t count, size_t *out_indices, int *out_status) {
    if (db == NULL || (items == NULL && count > 0)) return -1;
    if (count == 0) return 0;
    if (db_try_begin_op(db) != 0) {
        for (size_t i = 0; out_status != NULL && i < count; i++) out_status[i] = GV_BATCH_ELIMIT;
        return -1;
    }

    int status[GV_BATCH_LOCK_CHUNK];
    size_t slots[GV_BATCH_LOCK_CHUNK];
    uint64_t seqs[GV_BATCH_LOCK_CHUNK];
    DbIdChunk idc;
    idc.mode = mode;
    size_t inserted = 0;
    db_wal_batch_begin();
    db_link_hold();
    for (size_t base = 0; base < count; base += GV_BATCH_LOCK_CHUNK) {
        size_t n = count - base < GV_BATCH_LOCK_CHUNK ? count - base : GV_BATCH_LOCK_CHUNK;
        const GV_BatchItem *chunk = items + base;
        size_t valid = 0;
        for (size_t i = 0; i < n; i++) {
            status[i] = db_batch_validate(db, &chunk[i]);
            if (status[i] == GV_BATCH_OK) valid++;
        }

        uint64_t start_us = db_get_time_us();
        size_t ok = 0;
        if (valid > 0) {
            GV_WalOwed owed = { 0 };
            idc.ids = ids != NULL ? ids + base : NULL;
            ok = db_insert_items(db, chunk, n, start_us, status, slots, seqs, &owed,
                                 ids != NULL ? &idc : NULL, SIZE_MAX);
            (void)db_wal_settle(&owed);
        }

        uint64_t end_us = db_get_time_us();
        uint64_t per_item = ok > 0 && end_us > start_us ? (end_us - start_us) / ok : 0;
        for (size_t i = 0; i < n; i++) {
            if (out_status != NULL) out_status[base + i] = status[i];
            if (status[i] != GV_BATCH_OK) continue;
            if (out_indices != NULL) out_indices[base + i] = slots[i];
            if (ids != NULL && ids[base + i] != NULL && idc.old[i] != SIZE_MAX) {
                db_emit_change_seq(db, idc.old_seq[i], GV_CDC_DELETE, GV_EVENT_DELETE, idc.old[i], NULL, 0);
            }
            db_emit_change_seq(db, seqs[i], GV_CDC_INSERT, GV_EVENT_INSERT, slots[i],
                               chunk[i].data, chunk[i].dimension);
            db_maybe_retrain(db);
            db_record_latency_at(db, per_item, 1, end_us);
        }
        inserted += ok;
    }
    db_link_release();
    int durable = db_wal_batch_end();
    db_decrement_concurrent_ops(db);
    if (durable != 0) {
        GV_LOG_ERROR("db_add_vectors_ex: deferred WAL fsync failed - batch not durable");
        return -1;
    }
    return (int)(inserted > (size_t)INT32_MAX ? INT32_MAX : inserted);
}

/** @brief Insert a contiguous buffer through db_add_vectors_ex; 0 when every row inserted. */
static int db_add_rows(GV_Database *db, const float *data, const char *const *keys,
                       const char *const *values, size_t count, size_t dimension) {
    GV_BatchItem chunk[GV_BATCH_LOCK_CHUNK];
    int rc = 0;
    db_wal_batch_begin();
    for (size_t base = 0; base < count && rc == 0; base += GV_BATCH_LOCK_CHUNK) {
        size_t n = count - base < GV_BATCH_LOCK_CHUNK ? count - base : GV_BATCH_LOCK_CHUNK;
        for (size_t i = 0; i < n; i++) {
            size_t row = base + i;
            int has_meta = keys != NULL && values != NULL && keys[row] != NULL && values[row] != NULL;
            chunk[i].data = data + row * dimension;
            chunk[i].dimension = dimension;
            chunk[i].keys = has_meta ? &keys[row] : NULL;
            chunk[i].values = has_meta ? &values[row] : NULL;
            chunk[i].n_meta = has_meta ? 1u : 0u;
        }
        if (db_add_vectors_ex(db, chunk, n, NULL, NULL) != (int)n) rc = -1;
    }
    if (db_wal_batch_end() != 0) rc = -1;
    return rc;
}

int db_add_vectors(GV_Database *db, const float *data, size_t count, size_t dimension) {
    if (db == NULL || data == NULL || count == 0 || dimension != db->dimension) {
        return -1;
    }
    if (count > SIZE_MAX / dimension || !db_vector_is_finite(data, count * dimension)) {
        return -1;
    }

    if (db->index_type == GV_INDEX_TYPE_HNSW && db->hnsw_index != NULL &&
        db->wal == NULL && !db->cosine_normalized) {
        size_t *slots = (size_t *)gv_alloc(count * sizeof(size_t));
        uint64_t *seqs = (uint64_t *)gv_calloc(count, sizeof(uint64_t));
        if (slots == NULL || seqs == NULL) {
            gv_free(slots);
            gv_free(seqs);
            return -1;
        }
        db_write_lock(db);
        if (db->wal != NULL) {
            pthread_rwlock_unlock(&db->rwlock);
            gv_free(slots);
            gv_free(seqs);
            return db_add_rows(db, data, NULL, NULL, count, dimension);
        }
        if (db->index_type != GV_INDEX_TYPE_HNSW || db->hnsw_index == NULL ||
            db_check_capacity_locked(db, count) != 0) {
            pthread_rwlock_unlock(&db->rwlock);
            gv_free(slots);
            gv_free(seqs);
            return -1;
        }
        gv_hnsw_reserve(db->hnsw_index, count);

        size_t inserted = 0;
        for (size_t i = 0; i < count; ++i) {
            GV_Vector v = { dimension, (float *)(data + i * dimension), NULL };
            if (gv_hnsw_insert_deferred(db->hnsw_index, &v, &slots[i]) != 0) {
                break;
            }
            db->count += 1;
            __atomic_add_fetch(&db->total_inserts, 1, __ATOMIC_RELAXED);
            seqs[i] = db_cdc_reserve_locked(db);
            inserted += 1;
        }
        db->generation += 1;
        db_update_memory_usage(db);
        pthread_rwlock_unlock(&db->rwlock);

        db_hnsw_link_later(db, slots, inserted);
        for (size_t i = 0; i < inserted; ++i) {
            db_emit_change_seq(db, seqs[i], GV_CDC_INSERT, GV_EVENT_INSERT, slots[i],
                               data + i * dimension, dimension);
        }
        gv_free(slots);
        gv_free(seqs);
        return (inserted == count) ? 0 : -1;
    }

    return db_add_rows(db, data, NULL, NULL, count, dimension);
}

int db_add_vectors_with_metadata(GV_Database *db, const float *data,
                                 const char *const *keys, const char *const *values,
                                 size_t count, size_t dimension) {
    if (db == NULL || data == NULL || count == 0 || dimension != db->dimension) {
        return -1;
    }
    if (count > SIZE_MAX / dimension) return -1;
    return db_add_rows(db, data, keys, values, count, dimension);
}

int db_delete_vector_by_index_locked(GV_Database *db, size_t vector_index) {
    if (db == NULL || db_validate_slot_locked(db, vector_index) != 0) {
        return -1;
    }

    GV_WalOwed owed = { 0 };
    uint64_t mark = 0;
    int logged = db_log_begin(db, &mark);
    if (logged && db_log_end(db, wal_append_delete_deferred(db->wal, vector_index), &owed) != 0) {
        GV_LOG_ERROR("db_delete_vector_by_index: WAL append (index=%zu) failed - delete not applied",
                     vector_index);
        return -1;
    }

    int status = db_delete_slot_locked(db, vector_index);
    if (status != 0) {
        if (logged) db_wal_undo_locked(db, mark, &owed);
        return status;
    }
    if (db_wal_settle(&owed) != 0) {
        GV_LOG_ERROR("db_delete_vector_by_index: deferred WAL fsync failed - delete not durable");
        return -1;
    }
    return 0;
}

int db_delete_vector_by_index(GV_Database *db, size_t vector_index) {
    if (db == NULL) {
        return -1;
    }

    db_wal_batch_begin();
    db_write_lock(db);
    int status = db_delete_vector_by_index_locked(db, vector_index);
    return db_finish_change(db, status, GV_CDC_DELETE, GV_EVENT_DELETE, vector_index, NULL, 0);
}

/** @brief Replace the vector data of a validated row in the active index. */
int db_index_update(GV_Database *db, size_t vector_index, const float *new_data,
                           size_t dimension) {
    switch (db->index_type) {
        case GV_INDEX_TYPE_KDTREE:
            return kdtree_update(&db->root, db->soa_storage, vector_index, new_data);
        case GV_INDEX_TYPE_HNSW:
            return gv_hnsw_update_by_vector_index(db->hnsw_index, vector_index, new_data, dimension);
        case GV_INDEX_TYPE_IVFPQ:
            return gv_ivfpq_update(db->hnsw_index, vector_index, new_data, dimension);
        case GV_INDEX_TYPE_FLAT:
            return flat_update(db->hnsw_index, vector_index, new_data, dimension);
        case GV_INDEX_TYPE_IVFFLAT:
            return ivfflat_update(db->hnsw_index, vector_index, new_data, dimension);
        case GV_INDEX_TYPE_IVFSQ8:
            return ivfsq8_update(db->hnsw_index, vector_index, new_data, dimension);
        case GV_INDEX_TYPE_IVFTURBOQUANT:
            return ivfturboquant_update(db->hnsw_index, vector_index, new_data, dimension);
        case GV_INDEX_TYPE_PQ:
            return pq_update(db->hnsw_index, vector_index, new_data, dimension);
        case GV_INDEX_TYPE_LSH:
            return lsh_update(db->hnsw_index, vector_index, new_data, dimension);
        case GV_INDEX_TYPE_RABITQ:
            return rabitq_update(db->hnsw_index, vector_index, new_data, dimension);
        case GV_INDEX_TYPE_IVFDISK: {
            if (db->wal_replaying) return soa_storage_update_data(db->soa_storage, vector_index, new_data);
            int on_heap = 0;
            float *old = (float *)gv_tls_alloc_or_heap(dimension * sizeof(float), sizeof(float), &on_heap);
            if (old == NULL) return -1;
            int st = soa_storage_read_rows(db->soa_storage, vector_index, 1, old);
            if (st == 0) st = soa_storage_update_data(db->soa_storage, vector_index, new_data);
            if (st == 0 && ivfdisk_update((GV_IVFDiskIndex *)db->hnsw_index, vector_index, new_data, dimension) != 0) {
                (void)soa_storage_update_data(db->soa_storage, vector_index, old);
                st = -1;
            }
            gv_tls_free_or_heap(old, on_heap);
            return st;
        }
        case GV_INDEX_TYPE_DISKANN: {
            int st = soa_storage_update_data(db->soa_storage, vector_index, new_data);
            if (st != 0) return st;
            db->diskann_moved++;
            return diskann_update((GV_DiskANNIndex *)db->hnsw_index, vector_index,
                                  soa_storage_get_data(db->soa_storage, vector_index), dimension);
        }
        default:
            return -1;
    }
}

int db_update_vector_locked(GV_Database *db, size_t vector_index, const float *new_data,
                            size_t dimension) {
    if (db == NULL || new_data == NULL || dimension != db->dimension ||
        db->index_type == GV_INDEX_TYPE_SPARSE || !db_vector_is_finite(new_data, dimension) ||
        db_validate_slot_locked(db, vector_index) != 0) {
        return -1;
    }

    GV_WalOwed owed = { 0 };
    uint64_t mark = 0;
    int logged = db_log_begin(db, &mark);
    if (logged && db_log_end(db, wal_append_update_deferred(db->wal, vector_index, new_data, dimension,
                                                            NULL, NULL, 0), &owed) != 0) {
        GV_LOG_ERROR("db_update_vector: WAL append (index=%zu) failed - update not applied",
                     vector_index);
        return -1;
    }

    if (logged && db->index_type == GV_INDEX_TYPE_IVFDISK) {
        if (wal_fsync_deferred(db->wal) != 0) {
            GV_LOG_ERROR("db_update_vector: WAL fsync failed - update not applied");
            return -1;
        }
        wal_forget(&owed);
    }
    int on_heap = 0;
    float *nd = db_prepare_raw(db, new_data, dimension, &on_heap);
    int status = nd != NULL ? db_index_update(db, vector_index, nd, dimension) : -1;
    if (nd != NULL) gv_tls_free_or_heap(nd, on_heap);
    if (status != 0) {
        if (logged) db_wal_undo_locked(db, mark, &owed);
        return -1;
    }
    GV_SoAStorage *rows = db_row_store(db);
    if (rows != NULL && vector_index < rows->count) {
        soa_storage_set_timestamp(rows, vector_index, gv_time_now_ms());
    }
    db->generation += 1;
    if (db_wal_settle(&owed) != 0) {
        GV_LOG_ERROR("db_update_vector: deferred WAL fsync failed - update not durable");
        return -1;
    }
    return 0;
}

int db_update_vector(GV_Database *db, size_t vector_index, const float *new_data, size_t dimension) {
    if (db == NULL || new_data == NULL || dimension != db->dimension ||
        db->index_type == GV_INDEX_TYPE_SPARSE || !db_vector_is_finite(new_data, dimension)) {
        return -1;
    }

    db_wal_batch_begin();
    db_write_lock(db);
    int status = db_update_vector_locked(db, vector_index, new_data, dimension);
    return db_finish_change(db, status, GV_CDC_UPDATE, GV_EVENT_UPDATE, vector_index, new_data, dimension);
}

/** @brief Replace the vector and merge metadata of one slot under a single lock and WAL batch. */
static int db_update_vector_and_metadata(GV_Database *db, size_t vector_index,
                                         const float *data, size_t dimension,
                                         const char *const *keys, const char *const *values,
                                         size_t count) {
    if (db->index_type == GV_INDEX_TYPE_SPARSE || !db_vector_is_finite(data, dimension)) {
        return -1;
    }
    db_wal_batch_begin();
    db_write_lock(db);
    int status = db_update_vector_locked(db, vector_index, data, dimension);
    if (status == 0 && count > 0) {
        status = db_update_vector_metadata_locked(db, vector_index, keys, values, count);
    }
    return db_finish_change(db, status, GV_CDC_UPDATE, GV_EVENT_UPDATE, vector_index, data, dimension);
}

/** @brief Existing metadata of @p vector_index overlaid with the given pairs, as a new chain. */
static int db_merge_metadata(const GV_Database *db, size_t vector_index,
                             const char *const *keys, const char *const *values, size_t count,
                             GV_Metadata **out) {
    GV_Vector merged = { db->dimension, NULL, NULL };
    *out = NULL;
    const GV_Metadata *cur = NULL;
    if (soa_storage_read_metadata(db_row_store(db), vector_index, &cur) != 0) return -1;
    for (; cur; cur = cur->next) {
        if (cur->key != NULL && cur->value != NULL &&
            vector_set_metadata(&merged, cur->key, cur->value) != 0) {
            vector_clear_metadata(&merged);
            return -1;
        }
    }
    if (db_set_pairs(&merged, keys, values, count) != 0) return -1;
    *out = merged.metadata;
    return 0;
}

int db_update_vector_metadata_locked(GV_Database *db, size_t vector_index,
                                     const char *const *metadata_keys,
                                     const char *const *metadata_values, size_t metadata_count) {
    if (db == NULL || (metadata_count > 0 && (metadata_keys == NULL || metadata_values == NULL))) {
        return -1;
    }

    int status = -1;
    GV_WalOwed owed = { 0 };
    if (db->index_type == GV_INDEX_TYPE_SPARSE) {
        if (db->sparse_index != NULL && vector_index < sparse_index_slot_count(db->sparse_index) &&
            db->wal != NULL && !db->wal_replaying) {
            pthread_mutex_lock(&db->wal_mutex);
            int r = wal_append_sparse_meta_deferred(db->wal, (uint64_t)vector_index, metadata_keys,
                                                    metadata_values, metadata_count);
            if (db_log_end(db, r, &owed) != 0) return -1;
        }
        if (db->sparse_index != NULL) {
            status = 0;
            for (size_t i = 0; i < metadata_count && status == 0; i++) {
                if (metadata_keys[i] == NULL || metadata_values[i] == NULL) continue;
                status = sparse_index_set_metadata(db->sparse_index, vector_index,
                                                   metadata_keys[i], metadata_values[i]);
                if (status == 0 && db->metadata_index != NULL) {
                    metadata_index_add(db->metadata_index, metadata_keys[i], metadata_values[i],
                                       vector_index);
                }
            }
        }
        return db_wal_settle(&owed) == 0 ? status : -1;
    }

    GV_SoAStorage *rows = db_row_store(db);
    if (rows == NULL || db_validate_slot_locked(db, vector_index) != 0) {
        return -1;
    }

    GV_Metadata *merged = NULL;
    if (db_merge_metadata(db, vector_index, metadata_keys, metadata_values, metadata_count,
                          &merged) != 0) {
        return -1;
    }

    uint64_t mark = 0;
    const float *vector_data = db->wal != NULL ? soa_storage_get_data(rows, vector_index) : NULL;
    int logged = db_log_begin(db, &mark);
    if (logged && db_log_end(db, wal_append_update_deferred(db->wal, vector_index, vector_data, db->dimension,
                                                            metadata_keys, metadata_values, metadata_count),
                             &owed) != 0) {
        metadata_free(merged);
        return -1;
    }

    if (db->metadata_index != NULL) {
        metadata_index_update(db->metadata_index, vector_index,
                              soa_storage_get_metadata(rows, vector_index), NULL);
    }
    status = soa_storage_update_metadata(rows, vector_index, merged);
    if (status != 0) {
        metadata_free(merged);
        if (logged) db_wal_undo_locked(db, mark, &owed);
    }
    if (db->metadata_index != NULL) {
        metadata_index_update(db->metadata_index, vector_index, NULL,
                              soa_storage_get_metadata(rows, vector_index));
    }
    if (status == 0) {
        gv_db_text_touch(db, vector_index, metadata_keys, metadata_count);
        db->generation += 1;
    }

    if (status == 0 && db_wal_settle(&owed) != 0) {
        GV_LOG_ERROR("db_update_vector_metadata: deferred WAL fsync failed - update not durable");
        return -1;
    }
    return status;
}

int db_update_vector_metadata(GV_Database *db, size_t vector_index,
                              const char *const *metadata_keys, const char *const *metadata_values,
                              size_t metadata_count) {
    if (db == NULL) {
        return -1;
    }

    db_wal_batch_begin();
    db_write_lock(db);
    int status = db_update_vector_metadata_locked(db, vector_index, metadata_keys, metadata_values,
                                                  metadata_count);
    return db_finish_change(db, status, GV_CDC_UPDATE, GV_EVENT_UPDATE, vector_index, NULL, 0);
}

size_t db_slot_count_shared(const GV_Database *db) {
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    size_t n = db_slot_count(db);
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    return n;
}

int db_upsert(GV_Database *db, size_t vector_index, const float *data, size_t dimension) {
    if (db == NULL || data == NULL || dimension != db->dimension) {
        return -1;
    }
    size_t slots = db_slot_count_shared(db);
    if (vector_index < slots) {
        return db_update_vector(db, vector_index, data, dimension);
    } else if (vector_index == slots) {
        return db_insert_common(db, data, dimension, NULL, NULL, 0, NULL, NULL, vector_index);
    }
    return -1;
}

int db_upsert_with_metadata(GV_Database *db, size_t vector_index,
                            const float *data, size_t dimension,
                            const char *const *metadata_keys,
                            const char *const *metadata_values,
                            size_t metadata_count) {
    if (db == NULL || data == NULL || dimension != db->dimension) {
        return -1;
    }
    size_t slots = db_slot_count_shared(db);
    if (vector_index < slots) {
        size_t n = metadata_keys && metadata_values ? metadata_count : 0;
        return db_update_vector_and_metadata(db, vector_index, data, dimension, metadata_keys,
                                             metadata_values, n);
    } else if (vector_index == slots) {
        return db_insert_common(db, data, dimension, metadata_keys, metadata_values, metadata_count,
                                NULL, NULL, vector_index);
    }
    return -1;
}

int db_delete_vectors(GV_Database *db, const size_t *indices, size_t count) {
    if (db == NULL || indices == NULL || count == 0) {
        return -1;
    }

    int deleted = 0;
    db_wal_batch_begin();
    for (size_t i = 0; i < count; i++) {
        if (db_delete_vector_by_index(db, indices[i]) == 0) {
            deleted++;
        }
    }
    return db_wal_batch_end() == 0 ? deleted : -1;
}

#define GV_SCROLL_BLOCK 1024u  /**< Rows whose tombstones db_scroll counts at a time to skip to its offset. */

int db_scroll(const GV_Database *db, size_t offset, size_t limit,
              GV_ScrollResult *results) {
    if (db == NULL || results == NULL || limit == 0) {
        return -1;
    }

    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);

    GV_SoAStorage *rows = db_row_store(db);
    if (rows != NULL) {
        size_t found = 0;
        size_t skipped = 0;
        size_t total = rows->count;
        size_t i = 0;
        for (size_t n; rows->version_deleted == 0 && i < total; i += n) {
            size_t off, seg = soa_storage_locate(rows, i, &off);
            const uint8_t *dead = rows->segs[seg].deleted + off;
            n = soa_storage_segment_rows(rows, seg) - off;
            if (n > total - i) n = total - i;
            if (n > GV_SCROLL_BLOCK) n = GV_SCROLL_BLOCK;
            size_t live = n;
            for (size_t r = 0; r < n; r++) live -= dead[r];
            if (skipped + live > offset) break;
            skipped += live;
        }

        for (; i < total && found < limit; i++) {
            if (!db_row_live_locked(db, rows, i)) {
                continue;
            }
            if (skipped < offset) {
                skipped++;
                continue;
            }
            results[found].index = i;
            results[found].data = soa_storage_get_data(rows, i);
            results[found].dimension = db->dimension;
            results[found].metadata = soa_storage_get_metadata(rows, i);
            found++;
        }

        pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
        return (int)found;
    }

    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    return 0;
}
