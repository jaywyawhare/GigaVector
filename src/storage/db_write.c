#include <errno.h>
#include <stdint.h>
#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <time.h>
#ifndef _WIN32
#include <unistd.h>
#endif
#ifdef _WIN32
#include <windows.h>
#include <io.h>
#endif

#include "core/types.h"
#include "core/scope.h"
#include "core/memory.h"
#include "core/log.h"
#include "core/utils.h"
#include "core/sim_time.h"

#include "storage/database.h"
#include "storage/db_internal.h"
#include "storage/wal.h"
#include "storage/soa_storage.h"
#include "storage/tiered_storage.h"
#include "search/distance.h"
#include "search/filter.h"
#include "schema/metadata.h"
#include "schema/vector.h"
#include "multimodal/metadata_index.h"
#include "index/hnsw.h"
#include "index/ivfpq.h"
#include "index/kdtree.h"
#include "index/sparse_index.h"
#include "index/flat.h"
#include "index/ivf_base.h"
#include "index/ivfflat.h"
#include "index/ivfdisk.h"
#include "index/diskann.h"
#include "index/index_maintenance.h"
#include "index/ivfsq8.h"
#include "index/ivfturboquant.h"
#include "index/pq.h"
#include "index/lsh.h"
#include "index/rabitq.h"
#include "admin/cdc.h"
#include "admin/webhook.h"
#include "specialized/point_id.h"
#include "specialized/quantization.h"
#include "index/ivf_retrain.h"

static _Thread_local uint64_t g_txn_commit_stamp = 0;
void db_set_commit_stamp(uint64_t stamp) { g_txn_commit_stamp = stamp; }

static _Thread_local int g_txn_wal_suppress = 0;
void db_set_wal_suppress(int on) { g_txn_wal_suppress = on; }

static _Thread_local int g_wal_batch_depth = 0;
static _Thread_local GV_WAL *g_wal_batch_owed = NULL;

static _Thread_local int g_hnsw_defer_link = 0;
static _Thread_local int g_ivfdisk_defer = 0;

int db_set_hnsw_defer_link(int on) {
    int prev = g_hnsw_defer_link;
    g_hnsw_defer_link = on;
    return prev;
}

int db_hnsw_link_slots(GV_Database *db, const size_t *slots, size_t n) {
    if (db == NULL || (slots == NULL && n > 0)) return -1;
    int rc = 0;
    pthread_rwlock_rdlock(&db->rwlock);
    if (db->index_type == GV_INDEX_TYPE_HNSW && db->hnsw_index != NULL) {
        rc = gv_hnsw_link_vectors(db->hnsw_index, slots, n, 0);
    }
    pthread_rwlock_unlock(&db->rwlock);
    return rc;
}

#define GV_LINK_CHUNK 128u

/** @brief Linker thread count: all CPUs but two, leaving room for foreground queries. */
static size_t db_linker_threads(void) {
    long c = sysconf(_SC_NPROCESSORS_ONLN);
    return c > 3 ? (size_t)c - 2 : 1;
}

/** @brief Background linker: links pending HNSW rows in short read-locked chunks until none remain. */
static void *db_link_thread(void *arg) {
    GV_Database *db = (GV_Database *)arg;
    pthread_mutex_lock(&db->link_mutex);
    while (!db->link_stop) {
        if (!db->link_kicked) {
            pthread_cond_wait(&db->link_cond, &db->link_mutex);
            continue;
        }
        db->link_kicked = 0;
        pthread_mutex_unlock(&db->link_mutex);
        size_t before = SIZE_MAX;
        while (!__atomic_load_n(&db->link_stop, __ATOMIC_ACQUIRE)) {
            pthread_rwlock_rdlock(&db->rwlock);
            size_t left = 0;
            if (db->index_type == GV_INDEX_TYPE_HNSW && db->hnsw_index != NULL) {
                (void)gv_hnsw_link_some(db->hnsw_index, GV_LINK_CHUNK, db_linker_threads());
                left = gv_hnsw_unlinked_count(db->hnsw_index);
            }
            pthread_rwlock_unlock(&db->rwlock);
            if (left == 0 || left >= before) break;
            before = left;
        }
        pthread_mutex_lock(&db->link_mutex);
    }
    pthread_mutex_unlock(&db->link_mutex);
    return NULL;
}

static _Thread_local int g_link_hold = 0;
static _Thread_local GV_Database *g_link_owed = NULL;

/** @brief Wake (starting on first use) the background linker; 0 when it took the work. */
static int db_link_kick(GV_Database *db) {
    pthread_mutex_lock(&db->link_mutex);
    if (!db->link_started && !db->link_stop) {
        if (pthread_create(&db->link_thread, NULL, db_link_thread, db) == 0) {
            db->link_started = 1;
        }
    }
    int started = db->link_started;
    db->link_kicked = 1;
    pthread_cond_signal(&db->link_cond);
    pthread_mutex_unlock(&db->link_mutex);
    return started ? 0 : -1;
}

void db_hnsw_link_later(GV_Database *db, const size_t *slots, size_t n) {
    if (db == NULL || n == 0) return;
    if (__atomic_load_n(&db->async_indexing, __ATOMIC_RELAXED)) {
        if (g_link_hold > 0 && (g_link_owed == NULL || g_link_owed == db)) {
            g_link_owed = db;
            return;
        }
        if (db_link_kick(db) == 0) return;
    }
    if (db_hnsw_link_slots(db, slots, n) != 0)
        GV_LOG_ERROR("db_insert: HNSW link of %zu slot(s) failed - left pending for retry", n);
}

/** @brief Defer linker wake-ups until the matching db_link_release, so a batch never waits on its own linking. */
static void db_link_hold(void) { g_link_hold++; }

/** @brief End a db_link_hold; the outermost release wakes the linker for the rows it held back. */
static void db_link_release(void) {
    if (--g_link_hold > 0 || g_link_owed == NULL) return;
    GV_Database *db = g_link_owed;
    g_link_owed = NULL;
    if (db_link_kick(db) != 0) (void)db_wait_indexed(db);
}

void db_linker_stop(GV_Database *db) {
    if (db == NULL || !db->link_started) return;
    pthread_mutex_lock(&db->link_mutex);
    __atomic_store_n(&db->link_stop, 1, __ATOMIC_RELEASE);
    pthread_cond_signal(&db->link_cond);
    pthread_mutex_unlock(&db->link_mutex);
    pthread_join(db->link_thread, NULL);
    db->link_started = 0;
}

void db_set_async_indexing(GV_Database *db, int enabled) {
    if (db == NULL) return;
    __atomic_store_n(&db->async_indexing, enabled ? 1 : 0, __ATOMIC_RELAXED);
    if (!enabled) (void)db_wait_indexed(db);
}

int db_wait_indexed(GV_Database *db) {
    if (db == NULL) return -1;
    int rc = 0;
    pthread_rwlock_rdlock(&db->rwlock);
    if (db->index_type == GV_INDEX_TYPE_HNSW && db->hnsw_index != NULL &&
        gv_hnsw_unlinked_count(db->hnsw_index) > 0) {
        rc = gv_hnsw_link_vectors(db->hnsw_index, NULL, 0, 0);
        if (gv_hnsw_link_pending(db->hnsw_index) != 0) rc = -1;
    }
    pthread_rwlock_unlock(&db->rwlock);
    return rc;
}

/** @brief Open a thread-local WAL batch that coalesces deferred fsyncs. */
void db_wal_batch_begin(void) { g_wal_batch_depth++; }

int db_wal_batch_active(void) { return g_wal_batch_depth > 0; }

/** @brief Close a WAL batch; the outermost end performs the owed fsync, then releases or
 *  cancels the change events held back until the batch was durable. */
int db_wal_batch_end(void) {
    if (g_wal_batch_depth > 0 && --g_wal_batch_depth > 0) return 0;
    GV_WAL *owed = g_wal_batch_owed;
    g_wal_batch_owed = NULL;
    int durable = owed == NULL || wal_fsync_deferred(owed) == 0;
    db_emit_flush_deferred(durable);
    if (!durable) {
        GV_LOG_ERROR("db_wal_batch_end: WAL fsync failed - batch not durable");
        return -1;
    }
    return 0;
}

int db_wal_settle(GV_WAL *wal) {
    if (wal == NULL) return 0;
    if (g_wal_batch_depth > 0) {
        g_wal_batch_owed = wal;
        return 0;
    }
    return wal_fsync_deferred(wal);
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

/** @brief Free a metadata chain not (or no longer) owned by any storage. */
static void db_free_metadata(size_t dimension, GV_Metadata *meta) {
    if (meta == NULL) return;
    GV_Vector tmp = { dimension, NULL, meta };
    vector_clear_metadata(&tmp);
}

/** @brief Build a metadata chain from parallel key/value arrays (NULL pairs skipped). */
static int db_build_metadata(size_t dimension, const char *const *keys, const char *const *values,
                             size_t count, GV_Metadata **out) {
    GV_Vector tmp = { dimension, NULL, NULL };
    *out = NULL;
    for (size_t i = 0; i < count; i++) {
        if (keys[i] != NULL && values[i] != NULL &&
            vector_set_metadata(&tmp, keys[i], values[i]) != 0) {
            vector_clear_metadata(&tmp);
            return -1;
        }
    }
    *out = tmp.metadata;
    return 0;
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
                     int log_routes, GV_WAL **owed, size_t *out_slot) {
    if (db->index_type == GV_INDEX_TYPE_SPARSE) return -1;
    if (db->index_type != GV_INDEX_TYPE_KDTREE && db->hnsw_index == NULL) return -1;
    size_t slot = db_slot_count(db);

    int on_heap = 0;
    float *nd = db_prepare_raw(db, data, dimension, &on_heap);
    if (nd == NULL) return -1;
    GV_Metadata *meta = NULL;
    if (count > 0 && db_build_metadata(dimension, keys, values, count, &meta) != 0) {
        gv_tls_free_or_heap(nd, on_heap);
        return -1;
    }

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
            if (!db->wal_replaying && !g_ivfdisk_defer) {
                const float *stored = soa_storage_get_data(soa, vi);
                uint64_t heads[2];
                size_t nh = 0;
                status = ivfdisk_insert_routed(idx, stored, dimension, vi, heads, &nh, 2);
                if (status == 0 && log_routes && db->wal != NULL) {
                    pthread_mutex_lock(&db->wal_mutex);
                    for (size_t hi = 0; hi < nh && status == 0; ++hi) {
                        int r = wal_append_ivfdisk_append_deferred(db->wal, heads[hi], (uint64_t)vi,
                                                                   stored, dimension);
                        if (r < 0) status = -1;
                        else if (r > 0 && owed != NULL) *owed = db->wal;
                    }
                    pthread_mutex_unlock(&db->wal_mutex);
                    if (status != 0) (void)ivfdisk_delete(idx, vi, stored);
                }
            }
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
    db_free_metadata(dimension, meta);
    if (status != 0) return -1;

    GV_SoAStorage *rows = db_row_store(db);
    if (rows != NULL) {
        size_t placed = rows->count - 1;
        if (placed != slot) {
            GV_LOG_ERROR("db_insert: index placed row at %zu, expected slot %zu", placed, slot);
        }
        slot = placed;
    }
    if (count > 0 && db->metadata_index != NULL) {
        for (size_t i = 0; i < count; i++) {
            if (keys[i] != NULL && values[i] != NULL) {
                metadata_index_add(db->metadata_index, keys[i], values[i], slot);
            }
        }
    }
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
            const float *stored = soa_storage_get_data(db->soa_storage, vector_index);
            int st = ivfdisk_delete((GV_IVFDiskIndex *)db->hnsw_index, vector_index, stored);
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
        if (db->metadata_index != NULL) {
            if (rows != NULL && vector_index < rows->count) {
                metadata_index_update(db->metadata_index, vector_index,
                                      soa_storage_get_metadata(rows, vector_index), NULL);
            } else {
                metadata_index_remove_vector(db->metadata_index, vector_index);
            }
        }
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

/** @brief Account a WAL append result, recording the deferred-fsync owner in @p owed. */
static int db_log_locked(GV_Database *db, int rc_from_append, GV_WAL **owed) {
    if (rc_from_append < 0) return -1;
    __atomic_add_fetch(&db->total_wal_records, 1, __ATOMIC_RELAXED);
    if (rc_from_append > 0) *owed = db->wal;
    return 0;
}

/** @brief 1 for the IVF index types that have centroid-retrain support (ivf_retrain.c). */
static int db_retrain_supported(GV_IndexType type) {
    return type == GV_INDEX_TYPE_IVFFLAT || type == GV_INDEX_TYPE_IVFSQ8 ||
           type == GV_INDEX_TYPE_IVFTURBOQUANT;
}

/** @brief Drop the WAL records appended after @p mark (the operation they log was not applied). */
static void db_wal_undo_locked(GV_Database *db, uint64_t mark) {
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
static int db_insert_item_locked(GV_Database *db, const GV_BatchItem *it, uint64_t start_us,
                                 GV_WAL **owed, size_t *out_slot, uint64_t *out_seq, int *applied) {
    *applied = 0;
    *out_seq = 0;
    if (db_check_capacity_locked(db, 1) != 0) return GV_BATCH_ELIMIT;
    size_t slot = 0;
    if (db_insert_locked(db, it->data, it->dimension, it->keys, it->values, it->n_meta, 1, owed,
                         &slot) != 0) {
        return GV_BATCH_EINSERT;
    }
    *applied = 1;
    *out_slot = slot;
    if (db->wal != NULL && !db->wal_replaying && !g_txn_wal_suppress) {
        pthread_mutex_lock(&db->wal_mutex);
        int r = wal_append_insert_at_deferred(db->wal, (uint64_t)slot, it->data, it->dimension,
                                              it->keys, it->values, it->n_meta);
        int rc = db_log_locked(db, r, owed);
        pthread_mutex_unlock(&db->wal_mutex);
        if (rc != 0) {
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

/**
 * @brief Index the IVFDisk rows staged by a deferred batch with one posting segment per head.
 *
 * With a WAL, each row's head routes are logged after the batch is written. On failure every
 * staged row is tombstoned and reported as GV_BATCH_EINSERT.
 */
static void db_ivfdisk_flush_locked(GV_Database *db, const size_t *idx, size_t m, int *status,
                                    const size_t *slots, size_t *ok, GV_WAL **owed) {
    if (m == 0) return;
    size_t dim = db->dimension;
    GV_IVFDiskIndex *disk = (GV_IVFDiskIndex *)db->hnsw_index;
    float *buf = (float *)gv_alloc(m * dim * sizeof(float));
    size_t *ids = (size_t *)gv_alloc(m * sizeof(size_t));
    uint64_t *heads = (uint64_t *)gv_alloc(m * 2 * sizeof(uint64_t));
    uint8_t *nheads = (uint8_t *)gv_calloc(m, 1);
    int rc = -1;
    if (buf != NULL && ids != NULL && heads != NULL && nheads != NULL) {
        for (size_t j = 0; j < m; j++) {
            ids[j] = slots[idx[j]];
            memcpy(buf + j * dim, soa_storage_get_data(db->soa_storage, ids[j]), dim * sizeof(float));
        }
        rc = ivfdisk_insert_batch_routed(disk, buf, m, dim, ids, heads, nheads);
    }
    if (rc == 0 && db->wal != NULL) {
        pthread_mutex_lock(&db->wal_mutex);
        for (size_t j = 0; j < m && rc == 0; j++) {
            for (size_t h = 0; h < nheads[j] && rc == 0; h++) {
                int r = wal_append_ivfdisk_append_deferred(db->wal, heads[j * 2 + h],
                                                           (uint64_t)ids[j], buf + j * dim, dim);
                if (r < 0) rc = -1;
                else if (r > 0 && owed != NULL) *owed = db->wal;
            }
        }
        pthread_mutex_unlock(&db->wal_mutex);
        if (rc != 0) {
            for (size_t j = 0; j < m; j++) (void)ivfdisk_delete(disk, ids[j], buf + j * dim);
        }
    }
    gv_free(heads);
    gv_free(nheads);
    if (rc != 0) {
        GV_LOG_ERROR("db_insert: IVFDisk batch insert of %zu row(s) failed - rows rolled back", m);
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

/**
 * @brief Insert validated @p items[0..n) under one write-lock hold, then link HNSW nodes.
 * @return Number of items inserted.
 */
static size_t db_insert_items(GV_Database *db, const GV_BatchItem *items, size_t n,
                              uint64_t start_us, int *status, size_t *slots, uint64_t *seqs,
                              GV_WAL **owed, const char *point_id) {
    size_t link[GV_BATCH_LOCK_CHUNK];
    size_t staged[GV_BATCH_LOCK_CHUNK];
    size_t nlink = 0, nstaged = 0, ok = 0;
    pthread_rwlock_wrlock(&db->rwlock);
    int defer = db->index_type == GV_INDEX_TYPE_HNSW;
    int disk_batch = db->index_type == GV_INDEX_TYPE_IVFDISK &&
                     !db->wal_replaying && db->hnsw_index != NULL && db->soa_storage != NULL &&
                     n > 1;
    int prev_defer = db_set_hnsw_defer_link(defer);
    int prev_disk = g_ivfdisk_defer;
    g_ivfdisk_defer = disk_batch;
    for (size_t i = 0; i < n; i++) {
        if (status[i] != GV_BATCH_OK) continue;
        int applied = 0;
        status[i] = db_insert_item_locked(db, &items[i], start_us, owed, &slots[i], &seqs[i],
                                          &applied);
        if (status[i] == GV_BATCH_OK) {
            ok++;
            if (disk_batch) staged[nstaged++] = i;
        }
        if (defer && applied) link[nlink++] = slots[i];
    }
    if (point_id != NULL && n == 1 && status[0] == GV_BATCH_OK && db->id_map != NULL &&
        point_id_set(db->id_map, point_id, slots[0]) != 0) {
        GV_LOG_ERROR("db_insert: id map update for slot %zu failed", slots[0]);
    }
    g_ivfdisk_defer = prev_disk;
    if (disk_batch) db_ivfdisk_flush_locked(db, staged, nstaged, status, slots, &ok, owed);
    (void)db_set_hnsw_defer_link(prev_defer);
    pthread_rwlock_unlock(&db->rwlock);

    for (size_t j = 0; j < nstaged; j++) {
        if (status[staged[j]] != GV_BATCH_OK) {
            db_cdc_cancel(db, seqs[staged[j]]);
            seqs[staged[j]] = 0;
        }
    }
    db_hnsw_link_later(db, link, nlink);
    return ok;
}

/** @brief The single-vector insert entry point behind every db_add_vector* call. */
static int db_insert_common(GV_Database *db, const float *data, size_t dimension,
                            const char *const *keys, const char *const *values, size_t count,
                            size_t *out_index, const char *point_id) {
    if (db == NULL) return -1;
    GV_BatchItem it = { data, dimension, keys, values, count };
    int status = db_batch_validate(db, &it);
    if (status != GV_BATCH_OK || db_try_begin_op(db) != 0) return -1;

    uint64_t start_us = db_get_time_us();
    size_t slot = 0;
    uint64_t seq = 0;
    GV_WAL *owed = NULL;
    int rc = db_insert_items(db, &it, 1, start_us, &status, &slot, &seq, &owed, point_id) == 1 ? 0 : -1;

    if (rc == 0 && db_wal_settle(owed) != 0) {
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
    return db_insert_common(db, data, dimension, NULL, NULL, 0, NULL, NULL);
}

int db_add_vector_with_metadata(GV_Database *db, const float *data, size_t dimension,
                                const char *metadata_key, const char *metadata_value) {
    if (metadata_key == NULL || metadata_value == NULL) return -1;
    return db_insert_common(db, data, dimension, &metadata_key, &metadata_value, 1, NULL, NULL);
}

int db_add_vector_with_rich_metadata_id(GV_Database *db, const char *point_id, const float *data,
                                        size_t dimension, const char *const *keys,
                                        const char *const *values, size_t count, size_t *out_index) {
    return db_insert_common(db, data, dimension, keys, values, count, out_index, point_id);
}

int db_add_vector_with_rich_metadata_at(GV_Database *db, const float *data, size_t dimension,
                                        const char *const *metadata_keys,
                                        const char *const *metadata_values,
                                        size_t metadata_count, size_t *out_index) {
    return db_insert_common(db, data, dimension, metadata_keys, metadata_values, metadata_count,
                            out_index, NULL);
}

int db_add_vector_with_rich_metadata(GV_Database *db, const float *data, size_t dimension,
                                     const char *const *metadata_keys, const char *const *metadata_values,
                                     size_t metadata_count) {
    return db_insert_common(db, data, dimension, metadata_keys, metadata_values, metadata_count,
                            NULL, NULL);
}

int db_sparse_insert_locked(GV_Database *db, const uint32_t *indices, const float *values,
                            size_t nnz, const char *const *keys, const char *const *vals,
                            size_t count, size_t *out_slot) {
    GV_SparseVector *sv = sparse_vector_create(db->dimension, indices, values, nnz);
    if (sv == NULL) return -1;
    if (count > 0) {
        GV_Vector holder = { 0, NULL, NULL };
        for (size_t i = 0; i < count; i++) {
            if (keys[i] != NULL && vals[i] != NULL &&
                vector_set_metadata(&holder, keys[i], vals[i]) != 0) {
                vector_clear_metadata(&holder);
                sparse_vector_destroy(sv);
                return -1;
            }
        }
        sv->metadata = holder.metadata;
    }
    size_t slot = sparse_index_slot_count(db->sparse_index);
    if (sparse_index_add(db->sparse_index, sv) != 0) {
        sparse_vector_destroy(sv);
        return -1;
    }
    db->count += 1;
    if (db->wal != NULL && !db->wal_replaying) {
        pthread_mutex_lock(&db->wal_mutex);
        int r = wal_append_sparse_insert_at(db->wal, (uint64_t)slot, indices, values, nnz,
                                            keys, vals, count);
        if (r >= 0) __atomic_add_fetch(&db->total_wal_records, 1, __ATOMIC_RELAXED);
        pthread_mutex_unlock(&db->wal_mutex);
        if (r < 0) {
            GV_LOG_ERROR("db_add_sparse_vector: WAL append failed - insert at slot %zu rolled back", slot);
            (void)sparse_index_delete(db->sparse_index, slot);
            return -1;
        }
    }
    if (db->metadata_index != NULL) {
        for (size_t i = 0; i < count; i++) {
            if (keys[i] != NULL && vals[i] != NULL)
                metadata_index_add(db->metadata_index, keys[i], vals[i], slot);
        }
    }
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

    pthread_rwlock_wrlock(&db->rwlock);
    size_t slot = 0;
    if (db->sparse_index == NULL ||
        db_sparse_insert_locked(db, indices, values, nnz, &metadata_key, &metadata_value, n_meta,
                                &slot) != 0) {
        pthread_rwlock_unlock(&db->rwlock);
        return -1;
    }
    __atomic_add_fetch(&db->total_inserts, 1, __ATOMIC_RELAXED);
    db->generation += 1;
    uint64_t seq = db_cdc_reserve_locked(db);
    pthread_rwlock_unlock(&db->rwlock);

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

/**
 * @brief Shared body of the db_*_train entry points.
 *
 * Trains under the write lock when the index holds no rows; a populated index is
 * retrained from its own live rows (IVFFLAT/IVFSQ8/IVFTURBOQUANT) or rejected.
 */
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
    if (db == NULL || (items == NULL && count > 0)) return -1;
    if (count == 0) return 0;
    if (db_try_begin_op(db) != 0) {
        for (size_t i = 0; out_status != NULL && i < count; i++) out_status[i] = GV_BATCH_ELIMIT;
        return -1;
    }

    int status[GV_BATCH_LOCK_CHUNK];
    size_t slots[GV_BATCH_LOCK_CHUNK];
    uint64_t seqs[GV_BATCH_LOCK_CHUNK];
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
            GV_WAL *owed = NULL;
            ok = db_insert_items(db, chunk, n, start_us, status, slots, seqs, &owed, NULL);
            (void)db_wal_settle(owed);
        }

        uint64_t end_us = db_get_time_us();
        uint64_t per_item = ok > 0 && end_us > start_us ? (end_us - start_us) / ok : 0;
        for (size_t i = 0; i < n; i++) {
            if (out_status != NULL) out_status[base + i] = status[i];
            if (status[i] != GV_BATCH_OK) continue;
            if (out_indices != NULL) out_indices[base + i] = slots[i];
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
        pthread_rwlock_wrlock(&db->rwlock);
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

    GV_WAL *owed = NULL;
    uint64_t mark = 0;
    int logged = 0;
    if (db->wal != NULL && db->wal_replaying == 0) {
        pthread_mutex_lock(&db->wal_mutex);
        mark = wal_mark(db->wal);
        int rc = db_log_locked(db, wal_append_delete_deferred(db->wal, vector_index), &owed);
        pthread_mutex_unlock(&db->wal_mutex);
        if (rc != 0) {
            GV_LOG_ERROR("db_delete_vector_by_index: WAL append (index=%zu) failed - delete not applied",
                         vector_index);
            return -1;
        }
        logged = 1;
    }

    int status = db_delete_slot_locked(db, vector_index);
    if (status != 0) {
        if (logged) db_wal_undo_locked(db, mark);
        return status;
    }
    if (db_wal_settle(owed) != 0) {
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
    pthread_rwlock_wrlock(&db->rwlock);
    int status = db_delete_vector_by_index_locked(db, vector_index);
    uint64_t seq = status == 0 ? db_cdc_reserve_locked(db) : 0;
    pthread_rwlock_unlock(&db->rwlock);
    if (db_wal_batch_end() != 0) {
        db_cdc_cancel(db, seq);
        return -1;
    }
    if (status == 0) {
        db_emit_change_seq(db, seq, GV_CDC_DELETE, GV_EVENT_DELETE, vector_index, NULL, 0);
    }
    return status;
}

/** @brief Replace the vector data of a validated row in the active index. */
static int db_index_update(GV_Database *db, size_t vector_index, const float *new_data,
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
            int st = soa_storage_update_data(db->soa_storage, vector_index, new_data);
            return st == 0 ? ivfdisk_update((GV_IVFDiskIndex *)db->hnsw_index, vector_index,
                                            new_data, dimension) : st;
        }
        case GV_INDEX_TYPE_DISKANN: {
            int st = soa_storage_update_data(db->soa_storage, vector_index, new_data);
            if (st != 0) return st;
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

    GV_WAL *owed = NULL;
    uint64_t mark = 0;
    int logged = 0;
    if (db->wal != NULL && db->wal_replaying == 0) {
        pthread_mutex_lock(&db->wal_mutex);
        mark = wal_mark(db->wal);
        int rc = db_log_locked(db, wal_append_update_deferred(db->wal, vector_index, new_data,
                                                              dimension, NULL, NULL, 0), &owed);
        pthread_mutex_unlock(&db->wal_mutex);
        if (rc != 0) {
            GV_LOG_ERROR("db_update_vector: WAL append (index=%zu) failed - update not applied",
                         vector_index);
            return -1;
        }
        logged = 1;
    }

    int on_heap = 0;
    float *nd = db_prepare_raw(db, new_data, dimension, &on_heap);
    int status = nd != NULL ? db_index_update(db, vector_index, nd, dimension) : -1;
    if (nd != NULL) gv_tls_free_or_heap(nd, on_heap);
    if (status != 0) {
        if (logged) db_wal_undo_locked(db, mark);
        return -1;
    }
    GV_SoAStorage *rows = db_row_store(db);
    if (rows != NULL && vector_index < rows->count) {
        soa_storage_set_timestamp(rows, vector_index, gv_time_now_ms());
    }
    db->generation += 1;
    if (db_wal_settle(owed) != 0) {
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
    pthread_rwlock_wrlock(&db->rwlock);
    int status = db_update_vector_locked(db, vector_index, new_data, dimension);
    uint64_t seq = status == 0 ? db_cdc_reserve_locked(db) : 0;
    pthread_rwlock_unlock(&db->rwlock);
    if (db_wal_batch_end() != 0) {
        db_cdc_cancel(db, seq);
        return -1;
    }
    if (status == 0) {
        db_emit_change_seq(db, seq, GV_CDC_UPDATE, GV_EVENT_UPDATE, vector_index, new_data,
                           dimension);
    }
    return status;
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
    pthread_rwlock_wrlock(&db->rwlock);
    int status = db_update_vector_locked(db, vector_index, data, dimension);
    if (status == 0 && count > 0) {
        status = db_update_vector_metadata_locked(db, vector_index, keys, values, count);
    }
    uint64_t seq = status == 0 ? db_cdc_reserve_locked(db) : 0;
    pthread_rwlock_unlock(&db->rwlock);
    if (db_wal_batch_end() != 0) {
        db_cdc_cancel(db, seq);
        return -1;
    }
    if (status == 0) {
        db_emit_change_seq(db, seq, GV_CDC_UPDATE, GV_EVENT_UPDATE, vector_index, data, dimension);
    }
    return status;
}

/** @brief Existing metadata of @p vector_index overlaid with the given pairs, as a new chain. */
static int db_merge_metadata(const GV_Database *db, size_t vector_index,
                             const char *const *keys, const char *const *values, size_t count,
                             GV_Metadata **out) {
    GV_Vector merged = { db->dimension, NULL, NULL };
    *out = NULL;
    for (GV_Metadata *cur = soa_storage_get_metadata(db_row_store(db), vector_index); cur; cur = cur->next) {
        if (cur->key != NULL && cur->value != NULL &&
            vector_set_metadata(&merged, cur->key, cur->value) != 0) {
            vector_clear_metadata(&merged);
            return -1;
        }
    }
    for (size_t i = 0; i < count; ++i) {
        if (keys[i] != NULL && values[i] != NULL &&
            vector_set_metadata(&merged, keys[i], values[i]) != 0) {
            vector_clear_metadata(&merged);
            return -1;
        }
    }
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
    if (db->index_type == GV_INDEX_TYPE_SPARSE) {
        if (db->sparse_index != NULL && vector_index < sparse_index_slot_count(db->sparse_index) &&
            db->wal != NULL && !db->wal_replaying) {
            pthread_mutex_lock(&db->wal_mutex);
            int r = wal_append_sparse_meta(db->wal, (uint64_t)vector_index, metadata_keys,
                                           metadata_values, metadata_count);
            if (r >= 0) __atomic_add_fetch(&db->total_wal_records, 1, __ATOMIC_RELAXED);
            pthread_mutex_unlock(&db->wal_mutex);
            if (r < 0) return -1;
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
        return status;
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

    GV_WAL *owed = NULL;
    uint64_t mark = 0;
    int logged = 0;
    if (db->wal != NULL && db->wal_replaying == 0) {
        const float *vector_data = soa_storage_get_data(rows, vector_index);
        pthread_mutex_lock(&db->wal_mutex);
        mark = wal_mark(db->wal);
        int rc = db_log_locked(db, wal_append_update_deferred(db->wal, vector_index, vector_data,
                                                              db->dimension, metadata_keys,
                                                              metadata_values, metadata_count),
                               &owed);
        pthread_mutex_unlock(&db->wal_mutex);
        if (rc != 0) {
            db_free_metadata(db->dimension, merged);
            return -1;
        }
        logged = 1;
    }

    if (db->metadata_index != NULL) {
        metadata_index_update(db->metadata_index, vector_index,
                              soa_storage_get_metadata(rows, vector_index), NULL);
    }
    status = soa_storage_update_metadata(rows, vector_index, merged);
    if (status != 0) {
        db_free_metadata(db->dimension, merged);
        if (logged) db_wal_undo_locked(db, mark);
    }
    if (db->metadata_index != NULL) {
        for (GV_Metadata *m = soa_storage_get_metadata(rows, vector_index); m; m = m->next) {
            if (m->key != NULL && m->value != NULL) {
                metadata_index_add(db->metadata_index, m->key, m->value, vector_index);
            }
        }
    }
    if (status == 0) db->generation += 1;

    if (status == 0 && db_wal_settle(owed) != 0) {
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
    pthread_rwlock_wrlock(&db->rwlock);
    int status = db_update_vector_metadata_locked(db, vector_index, metadata_keys, metadata_values,
                                                  metadata_count);
    uint64_t seq = status == 0 ? db_cdc_reserve_locked(db) : 0;
    pthread_rwlock_unlock(&db->rwlock);
    if (db_wal_batch_end() != 0) {
        db_cdc_cancel(db, seq);
        return -1;
    }
    if (status == 0) {
        db_emit_change_seq(db, seq, GV_CDC_UPDATE, GV_EVENT_UPDATE, vector_index, NULL, 0);
    }
    return status;
}

/** @brief Slot count read under the read lock, for the upsert dispatch. */
static size_t db_slot_count_shared(GV_Database *db) {
    pthread_rwlock_rdlock(&db->rwlock);
    size_t n = db_slot_count(db);
    pthread_rwlock_unlock(&db->rwlock);
    return n;
}

/** @brief Append for an upsert at the end; fails if a concurrent insert took @p want first. */
static int db_upsert_append(GV_Database *db, size_t want, const float *data, size_t dimension,
                            const char *const *keys, const char *const *values, size_t count) {
    size_t got = 0;
    if (db_insert_common(db, data, dimension, keys, values, count, &got, NULL) != 0) return -1;
    if (got == want) return 0;
    (void)db_delete_vector_by_index(db, got);
    return -1;
}

int db_upsert(GV_Database *db, size_t vector_index, const float *data, size_t dimension) {
    if (db == NULL || data == NULL || dimension != db->dimension) {
        return -1;
    }
    size_t slots = db_slot_count_shared(db);
    if (vector_index < slots) {
        return db_update_vector(db, vector_index, data, dimension);
    } else if (vector_index == slots) {
        return db_upsert_append(db, vector_index, data, dimension, NULL, NULL, 0);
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
        return db_upsert_append(db, vector_index, data, dimension, metadata_keys,
                                metadata_values, metadata_count);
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

        for (size_t i = 0; i < total && found < limit; i++) {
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
