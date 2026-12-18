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
#include <fcntl.h>
#endif

#ifdef _WIN32
#include <windows.h>
#include <io.h>
#ifndef ssize_t
typedef SSIZE_T ssize_t;
#endif
static FILE *fmemopen(void *buf, size_t size, const char *mode) {
    (void)mode;
    char dir[MAX_PATH];
    char path[MAX_PATH];
    if (GetTempPathA((DWORD)sizeof(dir), dir) == 0) return NULL;
    if (GetTempFileNameA(dir, "gvm", 0, path) == 0) return NULL;
    FILE *tmp = fopen(path, "wb+");
    if (!tmp) {
        DeleteFileA(path);
        return NULL;
    }
    if (fwrite(buf, 1, size, tmp) != size) {
        fclose(tmp);
        DeleteFileA(path);
        return NULL;
    }
    rewind(tmp);
    return tmp;
}
/* getline() shim provided by core/compat.h (included below) on Windows/MinGW. */
#endif

#include "core/types.h"
#include "core/scope.h"
#include "core/memory.h"
#include "core/log.h"

#include "storage/database.h"
#include "storage/db_internal.h"
#include "search/distance.h"
#include "index/hnsw.h"
#include "index/ivfpq.h"
#include "index/kdtree.h"
#include "schema/metadata.h"
#include "index/sparse_index.h"
#include "schema/vector.h"
#include "storage/wal.h"
#include "storage/mmap.h"
#include "storage/soa_storage.h"
#include "multimodal/metadata_index.h"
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
#include "core/crc32.h"
#ifndef _WIN32
#include <sys/mman.h>
#endif
#include "core/utils.h"
#include "core/sim_time.h"
#include "search/filter.h"
#include "specialized/optimizer.h"
#include "index/ivf_retrain.h"
#include "admin/ab_test.h"
#include "storage/tiered_storage.h"
#include "storage/value_store.h"
#include "admin/cdc.h"
#include "admin/webhook.h"
#include "specialized/point_id.h"

#include <math.h>
#ifndef _WIN32
#include <sys/time.h>
#endif
#include "core/compat.h"

/* helpers now defined in db_stats.c and db_resource.c */

void db_fill_ivfdisk_search_vectors(GV_Database *db, GV_SearchResult *results, int n)
{
    if (!db || !results || n <= 0 || db->soa_storage == NULL) return;
    for (int i = 0; i < n; ++i) {
        GV_Vector view;
        memset(&view, 0, sizeof(view));
        if (soa_storage_get_vector_view(db->soa_storage, results[i].id, &view) != 0 ||
            view.data == NULL) {
            continue;
        }
        results[i].vector = vector_create_from_data(view.dimension, view.data);
    }
}

static int db_ivfdisk_create_index(GV_Database *db, size_t dimension, const char *filepath,
                                   const GV_IVFDiskConfig *config)
{
    char data_dir[1024];
    GV_IVFDiskConfig cfg;
    ivfdisk_config_init(&cfg);
    if (config) cfg = *config;
    if (!cfg.data_dir || !*cfg.data_dir) {
        if (!filepath || !*filepath) return -1;
        if (snprintf(data_dir, sizeof(data_dir), "%s.ivfdisk", filepath) >= (int)sizeof(data_dir)) {
            return -1;
        }
        cfg.data_dir = data_dir;
    }
    db->hnsw_index = ivfdisk_create(dimension, &cfg);
    return db->hnsw_index ? 0 : -1;
}

/**
 * @brief Create a DiskANN index for a collection (vectors on disk at {path}.diskann).
 *
 * Slot reuse is disabled so DiskANN positional ids stay 1:1 with soa_storage
 * ids; the graph is a derived index rebuilt incrementally via WAL replay.
 *
 * @param db Database instance.
 * @param dimension Vector dimensionality.
 * @param filepath Database file path (NULL for an in-memory db).
 * @return 0 on success, -1 on error.
 */
static int db_diskann_create_index(GV_Database *db, size_t dimension, const char *filepath)
{
    char data_path[1024];
    const char *base = (filepath && *filepath) ? filepath : "gigavector_mem";
    if (snprintf(data_path, sizeof(data_path), "%s.diskann", base) >= (int)sizeof(data_path)) {
        return -1;
    }
    GV_DiskANNConfig cfg;
    diskann_config_init(&cfg);
    cfg.data_path = data_path;
    cfg.disable_slot_reuse = 1; /* keep ids aligned with soa_storage */
    db->hnsw_index = diskann_create(dimension, &cfg);
    return db->hnsw_index ? 0 : -1;
}

/**
 * @brief Run a DiskANN search and project results onto GV_SearchResult ids.
 *
 * DiskANN positional ids equal soa_storage ids (slot reuse disabled), so each
 * result index is used directly as the vector id for db_fill_*_search_vectors.
 *
 * @param db Database instance.
 * @param query Query vector data.
 * @param k Neighbours requested.
 * @param results Output array of at least k results.
 * @param distance_type Metric for the exact rerank.
 * @param allowed Optional id allow-list for metadata-filtered search (NULL = none).
 * @return Number of results, or -1 on error.
 */
int db_diskann_search(GV_Database *db, const float *query, size_t k,
                      GV_SearchResult *results, GV_DistanceType distance_type,
                      const GV_IdBitmap *allowed)
{
    if (!db || !db->hnsw_index || !query || k == 0) return -1;
    GV_DiskANNResult *tmp = (GV_DiskANNResult *)gv_alloc(k * sizeof(GV_DiskANNResult));
    if (!tmp) return -1;
    int n = diskann_search_metric((GV_DiskANNIndex *)db->hnsw_index, query, db->dimension, k,
                                  tmp, allowed, 0, distance_type);
    for (int i = 0; i < n; i++) {
        memset(&results[i], 0, sizeof(results[i]));
        results[i].id = tmp[i].index;
        results[i].distance = tmp[i].distance;
    }
    gv_free(tmp);
    return n;
}

/**
 * @brief Run a DiskANN radius search and project results onto GV_SearchResult ids.
 *
 * @param db Database instance.
 * @param query Query vector data.
 * @param radius Inclusive distance threshold.
 * @param results Output array of at least max_results entries.
 * @param max_results Capacity of @p results.
 * @param distance_type Metric for the radius comparison.
 * @return Number of results, or -1 on error.
 */
int db_diskann_range_search(GV_Database *db, const float *query, float radius,
                            GV_SearchResult *results, size_t max_results,
                            GV_DistanceType distance_type)
{
    if (!db || !db->hnsw_index || !query || max_results == 0) return -1;
    GV_DiskANNResult *tmp = (GV_DiskANNResult *)gv_alloc(max_results * sizeof(GV_DiskANNResult));
    if (!tmp) return -1;
    int n = diskann_range_search((GV_DiskANNIndex *)db->hnsw_index, query, db->dimension, radius,
                                 tmp, max_results, distance_type);
    for (int i = 0; i < n; i++) {
        memset(&results[i], 0, sizeof(results[i]));
        results[i].id = tmp[i].index;
        results[i].distance = tmp[i].distance;
    }
    gv_free(tmp);
    return n;
}

/**
 * @brief Rebuild the derived DiskANN graph from the restored SoA vectors on load.
 *
 * Every slot is inserted so positional ids stay aligned with soa_storage ids
 * (reuse is disabled); tombstoned slots are re-inserted then re-deleted.
 *
 * @param db Database instance (db->hnsw_index is a fresh empty DiskANN index).
 * @return 0 on success, -1 on error.
 */
static int db_diskann_rebuild_from_soa(GV_Database *db)
{
    if (!db || !db->hnsw_index || !db->soa_storage) return -1;
    size_t n = soa_storage_count(db->soa_storage);
    GV_DiskANNIndex *idx = (GV_DiskANNIndex *)db->hnsw_index;
    if (n == 0) return 0;

    /* Build the whole graph in one parallel pass instead of n serial inserts:
     * ids stay 0..n-1 (aligned with soa_storage), then tombstoned slots are
     * re-deleted. Falls back to incremental insert if the batch buffer can't be
     * allocated. */
    float *batch = (float *)gv_alloc(n * db->dimension * sizeof(float));
    if (batch) {
        for (size_t i = 0; i < n; i++) {
            const float *v = soa_storage_get_data(db->soa_storage, i);
            if (v == NULL) { gv_free(batch); return -1; }
            memcpy(&batch[i * db->dimension], v, db->dimension * sizeof(float));
        }
        int rc = diskann_build_parallel(idx, batch, n, db->dimension, (size_t)gv_get_cpu_count());
        gv_free(batch);
        if (rc != 0) return -1;
        for (size_t i = 0; i < n; i++) {
            if (soa_storage_is_deleted(db->soa_storage, i) == 1) diskann_delete(idx, i);
        }
        return 0;
    }

    for (size_t i = 0; i < n; i++) {
        const float *v = soa_storage_get_data(db->soa_storage, i);
        if (v == NULL) return -1;
        if (diskann_insert(idx, v, db->dimension) != 0) return -1;
        if (soa_storage_is_deleted(db->soa_storage, i) == 1) {
            diskann_delete(idx, i);
        }
    }
    return 0;
}

static void db_attach_soa_storage(GV_Database *db) {
    if (db != NULL && db->soa_storage != NULL) {
        soa_storage_bind_database(db->soa_storage, db);
    }
}

static void db_init_common_fields(GV_Database *db) {
    db->generation = 0;
    db->compaction_running = 0;
    pthread_mutex_init(&db->compaction_mutex, NULL);
    pthread_cond_init(&db->compaction_cond, NULL);
    pthread_mutex_init(&db->link_mutex, NULL);
    pthread_cond_init(&db->link_cond, NULL);
    db->async_indexing = 1;
    db->compaction_interval_sec = 300;  /* Default: 5 minutes */
    db->wal_compaction_threshold = 10 * 1024 * 1024;  /* Default: 10MB */
    db->deleted_ratio_threshold = 0.1;  /* Default: 10% */
    db->resource_limits.max_memory_bytes = 0;  /* Unlimited by default */
    db->resource_limits.max_vectors = 0;  /* Unlimited by default */
    db->resource_limits.max_concurrent_operations = 0;  /* Unlimited by default */
    db->current_memory_bytes = 0;
    db->current_concurrent_ops = 0;
    __atomic_store_n(&db->commit_version, 0, __ATOMIC_SEQ_CST);
    db->checkpoint_gen = 0;
    pthread_mutex_init(&db->resource_mutex, NULL);
    pthread_mutex_init(&db->txn_mutex, NULL);
    pthread_mutex_init(&db->save_mutex, NULL);
    db_stats_init(db);
    pthread_mutex_init(&db->observability_mutex, NULL);
    gv_memory_init(&db->memory_pool);

    /* IVF incremental retraining defaults */
    db->retrain_enabled = 0;
    db->retrain_drift_threshold = 0.15f;
    db->retrain_min_new_vectors = 50000;
    db->inserts_since_retrain = 0;
    db->last_retrain_drift = 1.0f;
    db->initial_inertia = 0.0f;
    db->retrain_running = 0;
    db->retrain_thread_joinable = 0;
    pthread_mutex_init(&db->retrain_mutex, NULL);
    /* Tiered storage - disabled by default */
    db->tiering_enabled      = 0;
    db->hot_max_age_seconds  = 86400;    /* 1 day */
    db->warm_max_age_seconds = 604800;   /* 7 days */
    db->hot_max_vectors      = 100000;
    db->tiered_storage       = NULL;
    db->value_store          = NULL;
    db->ab_test = NULL;
    pthread_mutex_init(&db->ab_mutex, NULL);
    db->cdc_stream = NULL;
    db->webhook_mgr = NULL;
    db->id_map = point_id_create(1024);  /* NULL-safe: all id-map ops tolerate NULL */
}

/*
 * Emit an insert/update/delete change notification to the optionally-attached
 * CDC stream and/or webhook manager. No-op during WAL replay or when no sink is
 * attached. Must be called AFTER releasing db->rwlock: cdc_publish/webhook_fire
 * notify subscriber callbacks synchronously, which may re-enter the database.
 * vector_data is NULL for deletes; it is deep-copied by cdc_publish.
 */
uint64_t db_cdc_reserve_locked(GV_Database *db) {
    if (db == NULL || db->wal_replaying || db->cdc_stream == NULL) return 0;
    return cdc_reserve(db->cdc_stream);
}

void db_cdc_cancel(GV_Database *db, uint64_t seq) {
    if (db != NULL && seq != 0 && db->cdc_stream != NULL) {
        (void)cdc_publish_reserved(db->cdc_stream, seq, NULL);
    }
}

void db_emit_change(GV_Database *db, GV_CDCEventType cdc_type,
                           GV_EventType wh_type, size_t vector_index,
                           const float *vector_data, size_t dimension) {
    db_emit_change_seq(db, 0, cdc_type, wh_type, vector_index, vector_data, dimension);
}

/** One change event held back until the enclosing WAL batch is durable. */
typedef struct {
    GV_Database *db;
    uint64_t seq;
    GV_CDCEventType cdc_type;
    GV_EventType wh_type;
    size_t vector_index;
    float *data;
    size_t dimension;
} DbDeferredEmit;

static _Thread_local DbDeferredEmit *g_emit_q = NULL;
static _Thread_local size_t g_emit_n = 0, g_emit_cap = 0;

static void db_emit_now(GV_Database *db, uint64_t seq, GV_CDCEventType cdc_type,
                        GV_EventType wh_type, size_t vector_index,
                        const float *vector_data, size_t dimension);

void db_emit_flush_deferred(int durable) {
    DbDeferredEmit *q = g_emit_q;
    size_t n = g_emit_n;
    g_emit_q = NULL;
    g_emit_n = g_emit_cap = 0;
    for (size_t i = 0; i < n; i++) {
        if (durable) {
            db_emit_now(q[i].db, q[i].seq, q[i].cdc_type, q[i].wh_type, q[i].vector_index,
                        q[i].data, q[i].dimension);
        } else {
            db_cdc_cancel(q[i].db, q[i].seq);
        }
        gv_free(q[i].data);
    }
    gv_free(q);
}

void db_emit_change_seq(GV_Database *db, uint64_t seq, GV_CDCEventType cdc_type,
                        GV_EventType wh_type, size_t vector_index,
                        const float *vector_data, size_t dimension) {
    if (db->wal_replaying) return;
    if (db->cdc_stream == NULL && db->webhook_mgr == NULL) return;
    if (db_wal_batch_active()) {
        if (g_emit_n == g_emit_cap) {
            size_t cap = g_emit_cap ? g_emit_cap * 2 : 16;
            DbDeferredEmit *q = (DbDeferredEmit *)gv_realloc(g_emit_q, cap * sizeof(*q));
            if (q == NULL) {
                db_cdc_cancel(db, seq);
                return;
            }
            g_emit_q = q;
            g_emit_cap = cap;
        }
        float *copy = NULL;
        if (vector_data != NULL && dimension > 0) {
            copy = (float *)gv_alloc(dimension * sizeof(float));
            if (copy != NULL) memcpy(copy, vector_data, dimension * sizeof(float));
        }
        g_emit_q[g_emit_n++] = (DbDeferredEmit){ db, seq, cdc_type, wh_type, vector_index, copy,
                                                 copy ? dimension : 0 };
        return;
    }
    db_emit_now(db, seq, cdc_type, wh_type, vector_index, vector_data, dimension);
}

static void db_emit_now(GV_Database *db, uint64_t seq, GV_CDCEventType cdc_type,
                        GV_EventType wh_type, size_t vector_index,
                        const float *vector_data, size_t dimension) {

    uint64_t ts_ns = db_get_time_us() * 1000ULL;

    if (db->cdc_stream != NULL) {
        GV_CDCEvent ev;
        memset(&ev, 0, sizeof(ev));
        ev.type = cdc_type;
        ev.vector_index = vector_index;
        ev.timestamp = ts_ns;
        ev.vector_data = vector_data;
        ev.dimension = (vector_data != NULL) ? dimension : 0;
        ev.metadata_json = NULL;
        if (seq != 0) {
            cdc_publish_reserved(db->cdc_stream, seq, &ev);
        } else {
            cdc_publish(db->cdc_stream, &ev);
        }
    }
    if (db->webhook_mgr != NULL) {
        GV_Event ev;
        memset(&ev, 0, sizeof(ev));
        ev.event_type = wh_type;
        ev.vector_index = vector_index;
        ev.timestamp = ts_ns;
        ev.collection = NULL;
        webhook_fire(db->webhook_mgr, &ev);
    }
}

int db_set_ef_construction(GV_Database *db, size_t ef) {
    if (db == NULL || db->index_type != GV_INDEX_TYPE_HNSW || db->hnsw_index == NULL) return -1;
    gv_hnsw_set_ef_construction(db->hnsw_index, ef);
    return 0;
}

int db_hnsw_build_parallel(GV_Database *db, size_t num_threads) {
    if (db == NULL || db->index_type != GV_INDEX_TYPE_HNSW || db->hnsw_index == NULL) return -1;
    return gv_hnsw_build_parallel(db->hnsw_index, num_threads);
}

/** @brief Drop staged metadata-free SoA rows back to @p keep. */
static void db_soa_truncate(GV_SoAStorage *soa, size_t keep) {
    if (soa == NULL) return;
    for (size_t i = keep; i < soa->count; ++i) {
        size_t off;
        GV_SoASegment *g = soa_storage_seg(soa, i, &off);
        if (g->deleted[off] && soa->deleted_count > 0) soa->deleted_count--;
        g->deleted[off] = 0;
    }
    soa->count = keep;
}

int db_add_vectors_parallel(GV_Database *db, const float *data, size_t count,
                            size_t dimension, size_t num_threads) {
    if (db == NULL || data == NULL || count == 0) return -1;
    if (db->index_type != GV_INDEX_TYPE_HNSW || db->hnsw_index == NULL) return -1;
    if (dimension != db->dimension || count > SIZE_MAX / dimension) return -1;
    if (!db_vector_is_finite(data, count * dimension)) return -1;

    pthread_rwlock_wrlock(&db->rwlock);
    if (db->count != 0 || db->soa_storage == NULL || db->soa_storage->count != 0 ||
        db_check_capacity_locked(db, count) != 0) {
        pthread_rwlock_unlock(&db->rwlock);
        return -1;
    }
    for (size_t i = 0; i < count; ++i) {
        if (soa_storage_add(db->soa_storage, data + i * dimension, NULL) == (size_t)-1) {
            db_soa_truncate(db->soa_storage, 0);
            pthread_rwlock_unlock(&db->rwlock);
            return -1;
        }
    }
    if (db->cosine_normalized) {
        for (size_t i = 0; i < count; ++i) {
            ivf_normalize((float *)soa_storage_get_data(db->soa_storage, i), dimension);
        }
    }

    int rc = 0;
    uint64_t mark = 0;
    if (db->wal != NULL) {
        pthread_mutex_lock(&db->wal_mutex);
        mark = wal_mark(db->wal);
        for (size_t i = 0; i < count && rc == 0; ++i) {
            if (wal_append_insert_at_deferred(db->wal, (uint64_t)i, data + i * dimension, dimension,
                                              NULL, NULL, 0) < 0) {
                rc = -1;
            }
        }
        if (rc == 0 && wal_fsync_deferred(db->wal) != 0) rc = -1;
        if (rc != 0) (void)wal_rollback(db->wal, mark);
        pthread_mutex_unlock(&db->wal_mutex);
    }

    if (rc == 0) rc = gv_hnsw_build_parallel(db->hnsw_index, num_threads);
    if (rc == 0) {
        db->count = count;
        __atomic_add_fetch(&db->total_inserts, count, __ATOMIC_RELAXED);
        db->total_wal_records += db->wal != NULL ? count : 0;
        db->generation += 1;
        db_update_memory_usage(db);
    } else {
        if (db->wal != NULL && mark != 0) {
            pthread_mutex_lock(&db->wal_mutex);
            (void)wal_rollback(db->wal, mark);
            pthread_mutex_unlock(&db->wal_mutex);
        }
        db_soa_truncate(db->soa_storage, 0);
    }
    int notify = rc == 0 && (db->cdc_stream != NULL || db->webhook_mgr != NULL);
    uint64_t *seqs = notify ? (uint64_t *)gv_alloc(count * sizeof(uint64_t)) : NULL;
    for (size_t i = 0; seqs && i < count; ++i) seqs[i] = db_cdc_reserve_locked(db);
    pthread_rwlock_unlock(&db->rwlock);
    for (size_t i = 0; notify && i < count; ++i) {
        db_emit_change_seq(db, seqs ? seqs[i] : 0, GV_CDC_INSERT, GV_EVENT_INSERT, i,
                           data + i * dimension, dimension);
    }
    gv_free(seqs);
    return rc;
}

void db_set_bulk_load(GV_Database *db, int on) {
    if (db == NULL || db->wal == NULL) return;
    /* Group-commit the WAL during bulk load: fsync every 8192 records instead of
     * every insert. Turning it off forces a durable flush and restores per-record
     * fsync. db_save/db_close also flush durably, so a clean shutdown loses nothing. */
    wal_set_sync_interval(db->wal, on ? 8192 : 1);
}

int db_set_wal_sync_period_ms(GV_Database *db, unsigned ms) {
    if (db == NULL) return -1;
    db->wal_sync_period_ms = ms;
    return db->wal != NULL ? wal_set_sync_period_ms(db->wal, ms) : 0;
}

GV_WAL *db_wal_open(GV_Database *db) {
    GV_WAL *wal = wal_open_gen(db->wal_path, db->dimension, (uint32_t)db->index_type, db->checkpoint_gen);
    if (wal != NULL && db->wal_sync_period_ms != 0) (void)wal_set_sync_period_ms(wal, db->wal_sync_period_ms);
    return wal;
}

void db_set_cdc_stream(GV_Database *db, GV_CDCStream *stream) {
    if (db != NULL) db->cdc_stream = stream;
}

GV_CDCStream *db_get_cdc_stream(const GV_Database *db) {
    return db != NULL ? db->cdc_stream : NULL;
}

void db_set_webhook_manager(GV_Database *db, GV_WebhookManager *mgr) {
    if (db != NULL) db->webhook_mgr = mgr;
}

GV_WebhookManager *db_get_webhook_manager(const GV_Database *db) {
    return db != NULL ? db->webhook_mgr : NULL;
}

/* Identity seam (Phase 0): string primary key (chunk_id) -> internal index.
 * The chunk_id string is stored both in the vector's metadata (key "chunk_id")
 * and in db->id_map, which is persisted to a "{filepath}.ids" sidecar. */

int db_add_vector_with_id_meta(GV_Database *db, const char *string_id,
                               const float *data, size_t dimension,
                               const char *const *keys, const char *const *vals,
                               size_t n) {
    if (db == NULL || string_id == NULL || data == NULL) {
        return -1;
    }
    /* Prepend {chunk_id: string_id} to the caller's metadata pairs. */
    size_t total = n + 1;
    const char **k = (const char **)gv_alloc(total * sizeof(char *));
    const char **v = (const char **)gv_alloc(total * sizeof(char *));
    if (k == NULL || v == NULL) {
        gv_free((void *)k);
        gv_free((void *)v);
        return -1;
    }
    k[0] = "chunk_id";
    v[0] = string_id;
    for (size_t i = 0; i < n; ++i) {
        k[i + 1] = keys[i];
        v[i + 1] = vals[i];
    }
    size_t idx = 0;
    int rc = db_add_vector_with_rich_metadata_id(db, string_id, data, dimension, k, v, total, &idx);
    gv_free((void *)k);
    gv_free((void *)v);
    return rc;
}

int db_add_vector_with_id(GV_Database *db, const char *string_id,
                          const float *data, size_t dimension) {
    return db_add_vector_with_id_meta(db, string_id, data, dimension, NULL, NULL, 0);
}

int db_upsert_by_id(GV_Database *db, const char *string_id, const float *data, size_t dimension,
                    const char *const *keys, const char *const *vals, size_t n) {
    if (db == NULL || string_id == NULL || data == NULL || dimension != db->dimension) {
        return -1;
    }
    size_t old = 0;
    if (db->id_map != NULL && point_id_get(db->id_map, string_id, &old) == 0 &&
        db_delete_by_id(db, string_id) != 0) {
        return -1;
    }
    return db_add_vector_with_id_meta(db, string_id, data, dimension, keys, vals, n);
}

int db_get_index_by_id(const GV_Database *db, const char *string_id, size_t *out_index) {
    if (db == NULL || db->id_map == NULL || string_id == NULL || out_index == NULL) {
        return -1;
    }
    return point_id_get(db->id_map, string_id, out_index);
}

const char *db_get_id_by_index(const GV_Database *db, size_t index) {
    if (db == NULL || db->id_map == NULL) {
        return NULL;
    }
    return point_id_reverse_lookup(db->id_map, index);
}

int db_get_id_by_index_copy(const GV_Database *db, size_t index, char *out, size_t out_size) {
    if (db == NULL || db->id_map == NULL) {
        return -1;
    }
    return point_id_reverse_lookup_copy(db->id_map, index, out, out_size);
}

const char *db_get_metadata_value(const GV_Database *db, size_t index,
                                  const char *key) {
    if (db == NULL || key == NULL) {
        return NULL;
    }
    GV_Metadata *m = db->index_type == GV_INDEX_TYPE_SPARSE
                         ? sparse_index_get_metadata(db->sparse_index, index)
                         : db->soa_storage ? soa_storage_get_metadata(db->soa_storage, index) : NULL;
    for (; m != NULL; m = m->next) {
        if (m->key != NULL && strcmp(m->key, key) == 0) {
            return m->value;
        }
    }
    return NULL;
}

int db_delete_resolved(GV_Database *db, GV_DbSlotResolver resolve, void *ctx) {
    if (db == NULL || resolve == NULL) return -1;
    size_t idx = 0;
    db_wal_batch_begin();
    pthread_rwlock_wrlock(&db->rwlock);
    int rc = resolve(db, ctx, &idx);
    if (rc == 0) rc = db_delete_vector_by_index_locked(db, idx);
    uint64_t seq = rc == 0 ? db_cdc_reserve_locked(db) : 0;
    pthread_rwlock_unlock(&db->rwlock);
    if (db_wal_batch_end() != 0) {
        db_cdc_cancel(db, seq);
        return -1;
    }
    if (rc == 0) db_emit_change_seq(db, seq, GV_CDC_DELETE, GV_EVENT_DELETE, idx, NULL, 0);
    return rc;
}

int db_update_metadata_resolved(GV_Database *db, GV_DbSlotResolver resolve, void *ctx,
                                const char *const *keys, const char *const *values, size_t n) {
    if (db == NULL || resolve == NULL) return -1;
    size_t idx = 0;
    db_wal_batch_begin();
    pthread_rwlock_wrlock(&db->rwlock);
    int rc = resolve(db, ctx, &idx);
    if (rc == 0) rc = db_update_vector_metadata_locked(db, idx, keys, values, n);
    uint64_t seq = rc == 0 ? db_cdc_reserve_locked(db) : 0;
    pthread_rwlock_unlock(&db->rwlock);
    if (db_wal_batch_end() != 0) {
        db_cdc_cancel(db, seq);
        return -1;
    }
    if (rc == 0) db_emit_change_seq(db, seq, GV_CDC_UPDATE, GV_EVENT_UPDATE, idx, NULL, 0);
    return rc;
}

/** @brief Resolve a point id and drop its mapping (write lock held). */
static int db_take_point_id(GV_Database *db, void *ctx, size_t *slot) {
    const char *id = (const char *)ctx;
    if (point_id_get(db->id_map, id, slot) != 0) return -1;
    point_id_remove(db->id_map, id);
    return 0;
}

int db_delete_by_id(GV_Database *db, const char *string_id) {
    if (db == NULL || db->id_map == NULL || string_id == NULL) {
        return -1;
    }
    return db_delete_resolved(db, db_take_point_id, (void *)string_id);
}

typedef struct {
    const char *prefix;
    size_t prefix_len;
    char **ids;
    size_t count;
    size_t cap;
} DbDocScanCtx;

static int db_doc_scan_cb(const char *id, size_t index, void *ctx) {
    (void)index;
    DbDocScanCtx *c = (DbDocScanCtx *)ctx;
    if (strncmp(id, c->prefix, c->prefix_len) != 0) {
        return 0;
    }
    if (c->count == c->cap) {
        size_t ncap = c->cap ? c->cap * 2 : 8;
        char **ni = (char **)gv_realloc(c->ids, ncap * sizeof(char *));
        if (ni == NULL) {
            return -1;
        }
        c->ids = ni;
        c->cap = ncap;
    }
    c->ids[c->count] = gv_dup_cstr(id);
    if (c->ids[c->count] == NULL) {
        return -1;
    }
    c->count++;
    return 0;
}

int db_delete_by_doc(GV_Database *db, const char *doc_id) {
    if (db == NULL || db->id_map == NULL || doc_id == NULL) {
        return -1;
    }
    char prefix[64];
    int pn = snprintf(prefix, sizeof(prefix), "%s:", doc_id);
    if (pn < 0 || (size_t)pn >= (int)sizeof(prefix)) {
        return -1;
    }
    /* Collect matching ids first (can't mutate the map mid-iteration). */
    DbDocScanCtx ctx = { prefix, (size_t)pn, NULL, 0, 0 };
    point_id_iterate(db->id_map, db_doc_scan_cb, &ctx);
    int deleted = 0;
    for (size_t i = 0; i < ctx.count; ++i) {
        if (db_delete_by_id(db, ctx.ids[i]) == 0) {
            deleted++;
        }
        gv_free(ctx.ids[i]);
    }
    gv_free(ctx.ids);
    return deleted;
}

int db_write_header(FILE *out, uint32_t dimension, uint64_t count, uint32_t version,
                    uint64_t checkpoint_gen) {
    const uint32_t magic = 0x47564442; /* "GVDB" in hex */
    if (write_u32(out, magic) != 0) {
        GV_LOG_ERROR("db_write_header: failed to write magic (errno=%d)", errno);
        return -1;
    }
    if (write_u32(out, version) != 0) {
        return -1;
    }
    if (write_u32(out, dimension) != 0) {
        return -1;
    }
    if (write_u64(out, count) != 0) {
        return -1;
    }
    /* v7+: checkpoint generation, used to detect a WAL that predates this
     * snapshot (crash between snapshot publish and WAL truncate) so recovery
     * skips already-checkpointed records instead of double-applying them. */
    if (version >= 7 && write_u64(out, checkpoint_gen) != 0) {
        return -1;
    }
    return 0;
}

static int db_read_header(FILE *in, uint32_t *dimension_out, uint64_t *count_out, uint32_t *version_out,
                          uint64_t *checkpoint_gen_out) {
    uint32_t magic = 0;
    uint32_t version = 0;
    if (read_u32(in, &magic) != 0) {
        return -1;
    }
    if (read_u32(in, &version) != 0) {
        return -1;
    }
    if (magic != 0x47564442 /* "GVDB" */) {
        GV_LOG_ERROR("db_read_header: bad magic 0x%08x (expected 0x47564442) - not a GigaVector snapshot or corrupt file",
                     magic);
        return -1;
    }
    if (read_u32(in, dimension_out) != 0) {
        return -1;
    }
    if (read_u64(in, count_out) != 0) {
        return -1;
    }
    /* v7+ carries a checkpoint generation right after count. Older snapshots
     * have none -> generation 0 (which makes recovery behave exactly as before:
     * a WAL whose generation (0) is not < the snapshot's (0) is still replayed). */
    {
        uint64_t gen = 0;
        if (version >= 7 && read_u64(in, &gen) != 0) {
            return -1;
        }
        if (checkpoint_gen_out) *checkpoint_gen_out = gen;
    }

    /* Corrupt-snapshot allocation guard. The 64-bit count is attacker/
     * corruption-controlled and is later used to size allocations of the form
     * count * dimension * sizeof(float). Validate it here, at the single
     * header-read site, so every loader benefits. */
    {
        uint32_t dim = *dimension_out;
        uint64_t count = *count_out;

        /* (a) Reject if count * dimension * sizeof(float) would overflow a
         * size_t. Do the multiply in the widest available integer and check
         * each step with __builtin_mul_overflow. */
        size_t elems = 0;
        size_t bytes = 0;
        if (__builtin_mul_overflow((size_t)count, (size_t)dim, &elems)) {
            GV_LOG_ERROR("db_read_header: corrupt snapshot - count=%llu * dim=%u overflows size_t",
                         (unsigned long long)count, dim);
            return -1;
        }
        if (__builtin_mul_overflow(elems, sizeof(float), &bytes)) {
            GV_LOG_ERROR("db_read_header: corrupt snapshot - element count %zu * sizeof(float) overflows size_t",
                         elems);
            return -1;
        }

        /* (b) Sanity-check the count against the actual remaining file size
         * when the stream is seekable. A count implying far more data than the
         * file physically contains is corrupt. We use a conservative lower
         * bound of one byte per vector (quantized/sparse formats store fewer
         * than dimension*sizeof(float) bytes each, so a tighter bound would
         * risk false rejections). This still catches the pathological case of
         * a multi-billion count in a tiny file. */
        long cur = ftell(in);
        if (cur >= 0) {
            if (fseek(in, 0, SEEK_END) == 0) {
                long end = ftell(in);
                /* Restore the stream position for the caller regardless. */
                (void)fseek(in, cur, SEEK_SET);
                if (end >= 0 && (uint64_t)end >= (uint64_t)cur) {
                    uint64_t remaining = (uint64_t)end - (uint64_t)cur;
                    if (count > remaining) {
                        GV_LOG_ERROR("db_read_header: corrupt snapshot - header count=%llu exceeds %llu remaining file bytes",
                                     (unsigned long long)count, (unsigned long long)remaining);
                        return -1;
                    }
                }
            } else {
                /* Best-effort: try to restore position if the SEEK_END failed
                 * after moving; harmless if it did not move. */
                (void)fseek(in, cur, SEEK_SET);
            }
        }
    }

    if (version_out != NULL) {
        *version_out = version;
    }
    return 0;
}

static int read_uint32(FILE *in, uint32_t *value) {
    return (value != NULL && read_u32(in, value) == 0) ? 0 : -1;
}



static GV_IndexType index_suggest_heuristic(size_t dimension, size_t expected_count) {
    if (expected_count <= 500) {
        return GV_INDEX_TYPE_FLAT;
    }
    if (expected_count <= 20000 && dimension <= 64) {
        return GV_INDEX_TYPE_KDTREE;
    }
    if (expected_count >= 500000 && dimension >= 128) {
        return GV_INDEX_TYPE_IVFPQ;
    }
    return GV_INDEX_TYPE_HNSW;
}

GV_IndexType index_suggest_with_budget(size_t dimension, size_t expected_count,
                                       size_t max_memory_bytes, size_t bytes_per_vector) {
    if (max_memory_bytes > 0 && expected_count > 0 && dimension > 0) {
        size_t bpv = bytes_per_vector ? bytes_per_vector
                                      : index_suggest_bytes_per_vector(dimension, 0);
        size_t estimated = expected_count * bpv;
        size_t threshold = (size_t)((double)max_memory_bytes * GV_INDEX_SUGGEST_RAM_THRESHOLD_RATIO);
        if (estimated > threshold) {
            return GV_INDEX_TYPE_IVFDISK;
        }
    }
    return index_suggest_heuristic(dimension, expected_count);
}

void db_normalize_vector(GV_Vector *vector) {
    if (vector == NULL || vector->data == NULL || vector->dimension == 0) {
        return;
    }
    ivf_normalize(vector->data, vector->dimension);
}

static void db_rebuild_metadata_index_from_soa(GV_Database *db) {
    GV_SoAStorage *rows = db_row_store(db);
    if (db == NULL || rows == NULL) {
        return;
    }

    GV_MetadataIndex *fresh = metadata_index_create();
    if (fresh == NULL) {
        return;
    }

    size_t total = rows->count;
    for (size_t i = 0; i < total; ++i) {
        if (soa_storage_is_deleted(rows, i) == 1) {
            continue;
        }
        GV_Metadata *meta = soa_storage_get_metadata(rows, i);
        for (GV_Metadata *current = meta; current != NULL; current = current->next) {
            if (current->key != NULL && current->value != NULL) {
                metadata_index_add(fresh, current->key, current->value, i);
            }
        }
    }

    metadata_index_destroy(db->metadata_index);
    db->metadata_index = fresh;
}

void db_refresh_count(GV_Database *db) {
    if (db == NULL) {
        return;
    }
    if (db->index_type == GV_INDEX_TYPE_KDTREE) {
        db->count = db->soa_storage ? soa_storage_count(db->soa_storage) : 0;
    } else if (db->index_type == GV_INDEX_TYPE_HNSW) {
        db->count = db->hnsw_index ? gv_hnsw_count(db->hnsw_index) : 0;
    } else if (db->index_type == GV_INDEX_TYPE_IVFPQ) {
        db->count = db->hnsw_index ? gv_ivfpq_count(db->hnsw_index) : 0;
    } else if (db->index_type == GV_INDEX_TYPE_FLAT) {
        db->count = db->hnsw_index ? flat_count(db->hnsw_index) : 0;
    } else if (db->index_type == GV_INDEX_TYPE_IVFFLAT) {
        db->count = db->hnsw_index ? ivfflat_count(db->hnsw_index) : 0;
    } else if (db->index_type == GV_INDEX_TYPE_IVFSQ8) {
        db->count = db->hnsw_index ? ivfsq8_count(db->hnsw_index) : 0;
    } else if (db->index_type == GV_INDEX_TYPE_IVFTURBOQUANT) {
        db->count = db->hnsw_index ? ivfturboquant_count(db->hnsw_index) : 0;
    } else if (db->index_type == GV_INDEX_TYPE_PQ) {
        db->count = db->hnsw_index ? pq_count(db->hnsw_index) : 0;
    } else if (db->index_type == GV_INDEX_TYPE_LSH) {
        db->count = db->hnsw_index ? lsh_count(db->hnsw_index) : 0;
    } else if (db->index_type == GV_INDEX_TYPE_RABITQ) {
        db->count = db->hnsw_index ? rabitq_count(db->hnsw_index) : 0;
    } else if (db->index_type == GV_INDEX_TYPE_IVFDISK) {
        db->count = db->soa_storage ? soa_storage_count(db->soa_storage)
                                    : (db->hnsw_index ? ivfdisk_count((GV_IVFDiskIndex *)db->hnsw_index) : 0);
    } else if (db->index_type == GV_INDEX_TYPE_DISKANN) {
        db->count = soa_storage_count(db->soa_storage);
    } else if (db->index_type == GV_INDEX_TYPE_SPARSE) {
        db->count = sparse_index_slot_count(db->sparse_index);
    }
}

static void db_destroy_indexes(GV_Database *db) {
    if (db == NULL) {
        return;
    }
    if (db->index_type == GV_INDEX_TYPE_KDTREE) {
        kdtree_destroy_recursive(db->root);
        db->root = NULL;
    } else if (db->index_type == GV_INDEX_TYPE_HNSW) {
        if (db->hnsw_index) {
            gv_hnsw_destroy(db->hnsw_index);
            db->hnsw_index = NULL;
        }
    } else if (db->index_type == GV_INDEX_TYPE_IVFPQ) {
        if (db->hnsw_index) {
            gv_ivfpq_destroy(db->hnsw_index);
            db->hnsw_index = NULL;
        }
    } else if (db->index_type == GV_INDEX_TYPE_SPARSE) {
        if (db->sparse_index) {
            sparse_index_destroy(db->sparse_index);
            db->sparse_index = NULL;
        }
    } else if (db->index_type == GV_INDEX_TYPE_FLAT) {
        if (db->hnsw_index) {
            flat_destroy(db->hnsw_index);
            db->hnsw_index = NULL;
        }
    } else if (db->index_type == GV_INDEX_TYPE_IVFFLAT) {
        if (db->hnsw_index) {
            ivfflat_destroy(db->hnsw_index);
            db->hnsw_index = NULL;
        }
    } else if (db->index_type == GV_INDEX_TYPE_IVFSQ8) {
        if (db->hnsw_index) {
            ivfsq8_destroy(db->hnsw_index);
            db->hnsw_index = NULL;
        }
    } else if (db->index_type == GV_INDEX_TYPE_IVFTURBOQUANT) {
        if (db->hnsw_index) {
            ivfturboquant_destroy(db->hnsw_index);
            db->hnsw_index = NULL;
        }
    } else if (db->index_type == GV_INDEX_TYPE_PQ) {
        if (db->hnsw_index) {
            pq_destroy(db->hnsw_index);
            db->hnsw_index = NULL;
        }
    } else if (db->index_type == GV_INDEX_TYPE_LSH) {
        if (db->hnsw_index) {
            lsh_destroy(db->hnsw_index);
            db->hnsw_index = NULL;
        }
    } else if (db->index_type == GV_INDEX_TYPE_RABITQ) {
        if (db->hnsw_index) {
            rabitq_destroy(db->hnsw_index);
            db->hnsw_index = NULL;
        }
    } else if (db->index_type == GV_INDEX_TYPE_IVFDISK) {
        if (db->hnsw_index) {
            ivfdisk_destroy((GV_IVFDiskIndex *)db->hnsw_index);
            db->hnsw_index = NULL;
        }
    } else if (db->index_type == GV_INDEX_TYPE_DISKANN) {
        if (db->hnsw_index) {
            diskann_destroy((GV_DiskANNIndex *)db->hnsw_index);
            db->hnsw_index = NULL;
        }
    }
}

static void db_free_open_failure(GV_Database *db) {
    if (db == NULL) {
        return;
    }
    db_linker_stop(db);
    db_destroy_indexes(db);
    if (db->metadata_index) {
        metadata_index_destroy(db->metadata_index);
        db->metadata_index = NULL;
    }
    if (db->soa_storage) {
        soa_storage_destroy(db->soa_storage);
        db->soa_storage = NULL;
    }
    if (db->id_map) {
        point_id_destroy(db->id_map);
        db->id_map = NULL;
    }
    pthread_rwlock_destroy(&db->rwlock);
    pthread_mutex_destroy(&db->wal_mutex);
    pthread_mutex_destroy(&db->compaction_mutex);
    pthread_cond_destroy(&db->compaction_cond);
    pthread_mutex_destroy(&db->link_mutex);
    pthread_cond_destroy(&db->link_cond);
    pthread_mutex_destroy(&db->resource_mutex);
    gv_free(db->txn_active_versions);
    pthread_mutex_destroy(&db->txn_mutex);
    pthread_mutex_destroy(&db->save_mutex);
    db_stats_fini(db);
    pthread_mutex_destroy(&db->observability_mutex);
    pthread_mutex_destroy(&db->retrain_mutex);
    pthread_mutex_destroy(&db->ab_mutex);
    gv_memory_fini(&db->memory_pool);
    gv_free(db->filepath);
    gv_free(db->wal_path);
    gv_free(db);
}

/** Re-add chunk_id -> row entries the id map lacks. */
static void db_recover_id_map(GV_Database *db) {
    GV_SoAStorage *rows = db_row_store(db);
    if (rows == NULL) return;
    if (db->id_map == NULL && (db->id_map = point_id_create(1024)) == NULL) return;
    for (size_t i = 0; i < rows->count; i++) {
        if (soa_storage_is_deleted(rows, i)) continue;
        for (const GV_Metadata *m = soa_storage_get_metadata(rows, i); m; m = m->next) {
            if (!m->key || !m->value || strcmp(m->key, "chunk_id") != 0) continue;
            size_t existing;
            if (point_id_get(db->id_map, m->value, &existing) != 0) {
                (void)point_id_set(db->id_map, m->value, i);
            }
            break;
        }
    }
}

typedef struct DbOpenPath {
    char *path;
    struct DbOpenPath *next;
} DbOpenPath;

static pthread_mutex_t g_db_open_paths_lock = PTHREAD_MUTEX_INITIALIZER;
static DbOpenPath *g_db_open_paths = NULL;

/** @brief Claim @p canonical in the in-process registry of open database files; -1 when already claimed. */
static int db_open_path_claim(const char *canonical) {
    pthread_mutex_lock(&g_db_open_paths_lock);
    for (DbOpenPath *e = g_db_open_paths; e != NULL; e = e->next) {
        if (strcmp(e->path, canonical) == 0) {
            pthread_mutex_unlock(&g_db_open_paths_lock);
            return -1;
        }
    }
    DbOpenPath *e = (DbOpenPath *)gv_alloc(sizeof(DbOpenPath));
    char *copy = gv_dup_cstr(canonical);
    if (e == NULL || copy == NULL) {
        gv_free(e);
        gv_free(copy);
        pthread_mutex_unlock(&g_db_open_paths_lock);
        return -2;
    }
    e->path = copy;
    e->next = g_db_open_paths;
    g_db_open_paths = e;
    pthread_mutex_unlock(&g_db_open_paths_lock);
    return 0;
}

/** @brief Release a registry entry taken by db_open_path_claim. */
static void db_open_path_release(const char *canonical) {
    if (canonical == NULL) return;
    pthread_mutex_lock(&g_db_open_paths_lock);
    for (DbOpenPath **pp = &g_db_open_paths; *pp != NULL; pp = &(*pp)->next) {
        if (strcmp((*pp)->path, canonical) == 0) {
            DbOpenPath *e = *pp;
            *pp = e->next;
            gv_free(e->path);
            gv_free(e);
            break;
        }
    }
    pthread_mutex_unlock(&g_db_open_paths_lock);
}

/** @brief Canonical (absolute, symlink-free) form of @p path, which must exist; gv_free the result. */
static char *db_canonical_path(const char *path) {
#ifdef _WIN32
    char buf[_MAX_PATH];
    if (_fullpath(buf, path, sizeof(buf)) == NULL) return NULL;
    for (char *c = buf; *c; ++c) {
        if (*c >= 'A' && *c <= 'Z') *c = (char)(*c - 'A' + 'a');
    }
    return gv_dup_cstr(buf);
#else
    char *r = realpath(path, NULL);
    if (r == NULL) return NULL;
    char *copy = gv_dup_cstr(r);
    gv_libc_free(r);
    return copy;
#endif
}

/**
 * @brief Lock "<filepath>.lock" against other processes (OFD lock where available) and other handles in this process.
 * @param out_path Receives the canonical lock-file path (the registry key) on success.
 * @return Lock fd (0 on Windows), -1 if locking is unavailable, -2 if the database is already open.
 */
static int db_file_lock_acquire(const char *filepath, char **out_path) {
    *out_path = NULL;
    size_t n = strlen(filepath);
    char *path = (char *)gv_alloc(n + sizeof(".lock"));
    if (path == NULL) {
        return -1;
    }
    memcpy(path, filepath, n);
    memcpy(path + n, ".lock", sizeof(".lock"));
#ifdef _WIN32
    FILE *lf = fopen(path, "ab");
    if (lf == NULL) {
        gv_free(path);
        return -1;
    }
    fclose(lf);
    char *canonical = db_canonical_path(path);
    gv_free(path);
    if (canonical == NULL) return -1;
    int claim = db_open_path_claim(canonical);
    if (claim != 0) {
        gv_free(canonical);
        return claim == -1 ? -2 : -1;
    }
    *out_path = canonical;
    return 0;
#else
    int fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (fd < 0) {
        gv_free(path);
        return -1;
    }
    char *canonical = db_canonical_path(path);
    gv_free(path);
    if (canonical == NULL) {
        close(fd);
        return -1;
    }
    int claim = db_open_path_claim(canonical);
    if (claim != 0) {
        close(fd);
        gv_free(canonical);
        return claim == -1 ? -2 : -1;
    }
    struct flock fl;
    memset(&fl, 0, sizeof(fl));
    fl.l_type = F_WRLCK;
    fl.l_whence = SEEK_SET;
#ifdef F_OFD_SETLK
    int rc = fcntl(fd, F_OFD_SETLK, &fl);
    if (rc != 0 && errno == EINVAL) rc = fcntl(fd, F_SETLK, &fl);
#else
    int rc = fcntl(fd, F_SETLK, &fl);
#endif
    if (rc != 0) {
        int busy = (errno == EACCES || errno == EAGAIN);
        close(fd);
        db_open_path_release(canonical);
        gv_free(canonical);
        return busy ? -2 : -1;
    }
    *out_path = canonical;
    return fd;
#endif
}

/** @brief Drop the file lock and registry entry taken by db_file_lock_acquire. */
static void db_file_lock_release(int fd, char *canonical) {
#ifndef _WIN32
    if (fd >= 0) close(fd);
#else
    (void)fd;
#endif
    db_open_path_release(canonical);
    gv_free(canonical);
}

typedef struct {
    const GV_HNSWConfig          *hnsw;
    const GV_IVFPQConfig         *ivfpq;
    const GV_IVFFlatConfig       *ivfflat;
    const GV_IVFDiskConfig       *ivfdisk;
    const GV_IVFSQ8Config        *ivfsq8;
    const GV_IVFTurboQuantConfig *ivfturboquant;
    const GV_PQConfig            *pq;
    const GV_LSHConfig           *lsh;
} DbIndexConfig;

/** @brief Create the empty index for db->index_type. */
static int db_create_fresh_index(GV_Database *db, const char *filepath, const DbIndexConfig *cfg) {
    static const DbIndexConfig none = { 0 };
    if (cfg == NULL) cfg = &none;
    size_t dim = db->dimension;
    switch (db->index_type) {
        case GV_INDEX_TYPE_KDTREE:
            return 0;
        case GV_INDEX_TYPE_HNSW:
            db->hnsw_index = gv_hnsw_create(dim, cfg->hnsw, db->soa_storage);
            break;
        case GV_INDEX_TYPE_IVFPQ: {
            GV_IVFPQConfig d = {.nlist = 64, .m = 8, .nbits = 8, .nprobe = 4, .train_iters = 15};
            db->hnsw_index = gv_ivfpq_create(dim, cfg->ivfpq ? cfg->ivfpq : &d);
            break;
        }
        case GV_INDEX_TYPE_SPARSE:
            db->sparse_index = sparse_index_create(dim);
            return db->sparse_index != NULL ? 0 : -1;
        case GV_INDEX_TYPE_FLAT:
            db->hnsw_index = flat_create(dim, NULL, db->soa_storage);
            break;
        case GV_INDEX_TYPE_IVFFLAT: {
            GV_IVFFlatConfig d = {.nlist = 64, .nprobe = 4, .train_iters = 15, .use_cosine = 0};
            db->hnsw_index = ivfflat_create(dim, cfg->ivfflat ? cfg->ivfflat : &d);
            break;
        }
        case GV_INDEX_TYPE_IVFSQ8: {
            GV_IVFSQ8Config d = {
                .nlist = 64, .nprobe = 4, .train_iters = 15, .use_cosine = 0,
                .per_dimension = 0, .default_rerank = 200
            };
            db->hnsw_index = ivfsq8_create(dim, cfg->ivfsq8 ? cfg->ivfsq8 : &d);
            break;
        }
        case GV_INDEX_TYPE_IVFTURBOQUANT: {
            GV_IVFTurboQuantConfig d = {
                .nlist = 64, .nprobe = 4, .train_iters = 15, .use_cosine = 0,
                .default_rerank = 200,
                .turbo = {.bits = 8, .projections = dim / 4 ? dim / 4 : 2, .seed = 42,
                          .use_qjl = 1, .rotation = GV_TURBOQUANT_ROTATION_AUTO}
            };
            db->hnsw_index = ivfturboquant_create(dim, cfg->ivfturboquant ? cfg->ivfturboquant : &d);
            break;
        }
        case GV_INDEX_TYPE_PQ: {
            GV_PQConfig d = {.m = 8, .nbits = 8, .train_iters = 15};
            db->hnsw_index = pq_create(dim, cfg->pq ? cfg->pq : &d);
            break;
        }
        case GV_INDEX_TYPE_LSH: {
            GV_LSHConfig d = {.num_tables = 8, .num_hash_bits = 16, .seed = 42};
            db->hnsw_index = lsh_create(dim, cfg->lsh ? cfg->lsh : &d, db->soa_storage);
            break;
        }
        case GV_INDEX_TYPE_RABITQ: {
            GV_RaBitQConfig d = {.seed = 42, .rerank_factor = 0};
            db->hnsw_index = rabitq_create(dim, &d, db->soa_storage);
            break;
        }
        case GV_INDEX_TYPE_IVFDISK:
            return db_ivfdisk_create_index(db, dim, filepath, cfg->ivfdisk);
        case GV_INDEX_TYPE_DISKANN:
            return db_diskann_create_index(db, dim, filepath);
        default:
            return -1;
    }
    return db->hnsw_index != NULL ? 0 : -1;
}

/** @brief Finish opening @p db at a path with no snapshot yet: fresh index, then WAL replay. */
static GV_Database *db_open_without_snapshot(GV_Database *db, const char *filepath, const DbIndexConfig *cfg) {
    if (db_create_fresh_index(db, filepath, cfg) != 0) {
        db_free_open_failure(db);
        return NULL;
    }
    if (db->wal_path != NULL) {
        db->wal = db_wal_open(db);
        if (db->wal == NULL) {
            GV_LOG_ERROR("db_open: wal_open failed for '%s' (errno=%d)",
                         db->wal_path, errno);
            db_free_open_failure(db);
            return NULL;
        }
        if (db_replay_wal(db) != 0) {
            GV_LOG_ERROR("db_open: WAL replay failed for new db from '%s'", filepath);
            wal_close(db->wal);
            db->wal = NULL;
            db_free_open_failure(db);
            return NULL;
        }
        db_recover_id_map(db);
    }
    return db;
}

static GV_Database *db_open_impl(const char *filepath, size_t dimension, GV_IndexType index_type,
                                 const DbIndexConfig *cfg);

/** @brief Take the cross-process file lock, then open (load + replay) with @p cfg for a fresh index. */
static GV_Database *db_open_locked(const char *filepath, size_t dimension, GV_IndexType index_type,
                                   const DbIndexConfig *cfg) {
    int lock_fd = -1;
    char *lock_path = NULL;
    if (filepath != NULL) {
        lock_fd = db_file_lock_acquire(filepath, &lock_path);
        if (lock_fd == -2) {
            GV_LOG_ERROR("db_open: '%s' is already open (another handle or process holds it)", filepath);
            return NULL;
        }
    }
    GV_Database *db = db_open_impl(filepath, dimension, index_type, cfg);
    if (lock_fd >= 0) {
        if (db == NULL) {
            db_file_lock_release(lock_fd, lock_path);
        } else {
            db->file_lock_fd = lock_fd;
            db->file_lock_path = lock_path;
            db->file_lock_held = 1;
        }
    }
    return db;
}

GV_Database *db_open(const char *filepath, size_t dimension, GV_IndexType index_type) {
    return db_open_locked(filepath, dimension, index_type, NULL);
}

/** Initialise a db rwlock that does not starve writers under continuous search load. */
static void db_rwlock_init_writer_pref(pthread_rwlock_t *lock) {
    pthread_rwlockattr_t attr;
    pthread_rwlockattr_init(&attr);
#ifdef __GLIBC__
    pthread_rwlockattr_setkind_np(&attr, PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP);
#endif
    pthread_rwlock_init(lock, &attr);
    pthread_rwlockattr_destroy(&attr);
}

/** @brief Highest snapshot format version this build reads (v8 adds the pending-delete list). */
#define GV_DB_SNAPSHOT_MAX_VERSION 8u

/** @brief Read and validate a snapshot header, index type and whole-file CRC; leaves @p in at the index payload. */
/** @brief CRC of the first @p len bytes of @p in through a read-only mapping: 1 when done, 0 when unmappable, -1 on error. */
static int db_crc_mapped(FILE *in, size_t len, uint32_t *crc) {
#ifndef _WIN32
    int fd = fileno(in);
    if (fd < 0 || len == 0) return 0;
    void *m = mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) return 0;
    (void)madvise(m, len, MADV_SEQUENTIAL);
    *crc = gv_crc32_update_bulk(*crc, m, len);
    munmap(m, len);
    return 1;
#else
    (void)in;
    (void)len;
    (void)crc;
    return 0;
#endif
}

static int db_read_snapshot_prelude(FILE *in, const char *what, size_t dimension, GV_IndexType index_type,
                                    uint32_t *dim_out, uint64_t *count_out, uint32_t *version_out,
                                    uint64_t *gen_out) {
    if (db_read_header(in, dim_out, count_out, version_out, gen_out) != 0) {
        GV_LOG_ERROR("db_open: failed to read/validate header of '%s' (truncated or corrupt)", what);
        return -1;
    }
    if (dimension != 0 && dimension != (size_t)*dim_out) {
        GV_LOG_ERROR("db_open: dimension mismatch for '%s' - requested %zu but file has %u",
                     what, dimension, *dim_out);
        return -1;
    }
    uint32_t version = *version_out;
    if (version < 1 || version > GV_DB_SNAPSHOT_MAX_VERSION) {
        GV_LOG_ERROR("db_open: unsupported snapshot version %u in '%s' (supported: 1-%u)",
                     version, what, GV_DB_SNAPSHOT_MAX_VERSION);
        return -1;
    }
    uint32_t file_index_type = GV_INDEX_TYPE_KDTREE;
    if (version >= 2 && read_uint32(in, &file_index_type) != 0) return -1;

    if (version >= 3) {
        long resume_pos = ftell(in);
        long end_pos = -1;
        uint32_t stored_crc = 0;
        if (resume_pos < 0 || fseek(in, 0, SEEK_END) != 0 || (end_pos = ftell(in)) < 4 ||
            fseek(in, end_pos - (long)sizeof(uint32_t), SEEK_SET) != 0 ||
            read_uint32(in, &stored_crc) != 0 || fseek(in, 0, SEEK_SET) != 0) {
            return -1;
        }
        uint32_t crc = gv_crc32_init();
        long remaining = end_pos - (long)sizeof(uint32_t);
        int mapped = db_crc_mapped(in, (size_t)remaining, &crc);
        if (mapped < 0) return -1;
        const size_t bufsz = (size_t)1 << 20;
        char *crcbuf = mapped ? NULL : gv_alloc(bufsz);
        if (!mapped && !crcbuf) return -1;
        while (!mapped && remaining > 0) {
            size_t chunk = (remaining > (long)bufsz) ? bufsz : (size_t)remaining;
            if (fread(crcbuf, 1, chunk, in) != chunk) {
                gv_free(crcbuf);
                return -1;
            }
            crc = gv_crc32_update_bulk(crc, crcbuf, chunk);
            remaining -= (long)chunk;
        }
        gv_free(crcbuf);
        crc = gv_crc32_finish(crc);
        if (crc != stored_crc) {
            GV_LOG_ERROR("db_open: CRC mismatch in '%s' - computed 0x%08x, stored 0x%08x (corrupt snapshot)",
                         what, crc, stored_crc);
            return -1;
        }
        if (fseek(in, resume_pos, SEEK_SET) != 0) return -1;
    }

    if (file_index_type != (uint32_t)index_type) {
        GV_LOG_ERROR("db_open: index-type mismatch for '%s' - file has %u, requested %d",
                     what, file_index_type, (int)index_type);
        return -1;
    }
    return 0;
}

/** @brief Load the index payload of a validated snapshot into @p db (one dispatch for file and memory opens). */
static int db_load_index_payload(GV_Database *db, FILE *in, uint32_t version, uint64_t file_count,
                                 const char *ivfdisk_data_dir) {
    void *loaded = NULL;
    int rc = -1;
    switch (db->index_type) {
        case GV_INDEX_TYPE_KDTREE:
            return db->soa_storage != NULL
                       ? kdtree_load_recursive(&db->root, db->soa_storage, in, db->dimension, version)
                       : -1;
        case GV_INDEX_TYPE_HNSW:
            rc = gv_hnsw_load(&loaded, in, db->dimension, version, db->soa_storage);
            if (rc != 0 && loaded) gv_hnsw_destroy(loaded);
            break;
        case GV_INDEX_TYPE_IVFPQ:
            rc = gv_ivfpq_load(&loaded, in, db->dimension, version);
            if (rc != 0 && loaded) gv_ivfpq_destroy(loaded);
            break;
        case GV_INDEX_TYPE_SPARSE: {
            GV_SparseIndex *sp = NULL;
            if (sparse_index_load(&sp, in, db->dimension, (size_t)file_count, version) != 0) return -1;
            db->sparse_index = sp;
            return 0;
        }
        case GV_INDEX_TYPE_FLAT:
            rc = flat_load(&loaded, in, db->dimension, version, db->soa_storage);
            if (rc != 0 && loaded) flat_destroy(loaded);
            break;
        case GV_INDEX_TYPE_IVFFLAT:
            rc = ivfflat_load(&loaded, in, db->dimension, version);
            if (rc != 0 && loaded) ivfflat_destroy(loaded);
            break;
        case GV_INDEX_TYPE_IVFSQ8:
            rc = ivfsq8_load(&loaded, in, db->dimension, version);
            if (rc != 0 && loaded) ivfsq8_destroy(loaded);
            break;
        case GV_INDEX_TYPE_IVFTURBOQUANT:
            rc = ivfturboquant_load(&loaded, in, db->dimension, version);
            if (rc != 0 && loaded) ivfturboquant_destroy(loaded);
            break;
        case GV_INDEX_TYPE_PQ:
            rc = pq_load(&loaded, in, db->dimension, version);
            if (rc != 0 && loaded) pq_destroy(loaded);
            break;
        case GV_INDEX_TYPE_LSH:
            rc = lsh_load(&loaded, in, db->dimension, version, db->soa_storage);
            if (rc != 0 && loaded) lsh_destroy(loaded);
            break;
        case GV_INDEX_TYPE_RABITQ:
            rc = rabitq_load(&loaded, in, db->dimension, version, db->soa_storage);
            if (rc != 0 && loaded) rabitq_destroy(loaded);
            break;
        case GV_INDEX_TYPE_IVFDISK: {
            if (db->soa_storage == NULL || ivfdisk_data_dir == NULL || ivfdisk_data_dir[0] == '\0') {
                return -1;
            }
            GV_IVFDiskIndex *idx = NULL;
            if (ivfdisk_load(&idx, in, db->dimension, ivfdisk_data_dir, version) != 0 ||
                soa_storage_load(db->soa_storage, in, version) != 0) {
                if (idx) ivfdisk_destroy(idx);
                return -1;
            }
            db->hnsw_index = idx;
            return 0;
        }
        case GV_INDEX_TYPE_DISKANN:
            if (db->soa_storage == NULL || soa_storage_load(db->soa_storage, in, version) != 0 ||
                db_diskann_create_index(db, db->dimension, db->filepath) != 0 ||
                db_diskann_rebuild_from_soa(db) != 0) {
                return -1;
            }
            return 0;
        default:
            return -1;
    }
    if (rc != 0) return -1;
    db->hnsw_index = loaded;
    return 0;
}

/** @brief Read the v8 pending-delete list and tombstone those rows (rows deleted by a committed txn not yet GC'd). */
static int db_load_pending_deletes(GV_Database *db, FILE *in, uint32_t version) {
    if (version < 8) return 0;
    uint64_t n = 0;
    if (read_u64(in, &n) != 0) return -1;
    GV_SoAStorage *rows = db_row_store(db);
    if (n > 0 && (rows == NULL || n > rows->count)) return -1;
    for (uint64_t i = 0; i < n; i++) {
        uint64_t slot = 0;
        if (read_u64(in, &slot) != 0 || slot >= rows->count) return -1;
        if (soa_storage_is_deleted(rows, (size_t)slot) == 0 &&
            db_delete_slot_locked(db, (size_t)slot) != 0) {
            return -1;
        }
    }
    return 0;
}

/** @brief Shared tail of every snapshot load: pending deletes, row count, metadata index. */
static int db_finish_snapshot_load(GV_Database *db, FILE *in, uint32_t version, uint64_t file_count) {
    if (db_load_pending_deletes(db, in, version) != 0) {
        GV_LOG_ERROR("db_open: corrupt pending-delete list in snapshot");
        return -1;
    }
    if (db->index_type == GV_INDEX_TYPE_KDTREE || db->index_type == GV_INDEX_TYPE_SPARSE) {
        db->count = (size_t)file_count;
    } else {
        db_refresh_count(db);
    }
    if (db_row_store(db) != NULL) db_rebuild_metadata_index_from_soa(db);
    return 0;
}

static GV_Database *db_open_impl(const char *filepath, size_t dimension, GV_IndexType index_type,
                                 const DbIndexConfig *cfg) {
    if (dimension == 0 && filepath == NULL) {
        return NULL;
    }

    /* Reject an out-of-range index type up front. An unrecognised value would
     * otherwise be stored verbatim and silently no-op through every dispatch
     * chain (create/save/load/search), leaving a hollow, unusable database.
     * GV_INDEX_TYPE_KDTREE (0) is the minimum and GV_INDEX_TYPE_RABITQ the
     * maximum valid enumerator. */
    if ((int)index_type < (int)GV_INDEX_TYPE_KDTREE ||
        (int)index_type > (int)GV_INDEX_TYPE_RABITQ) {
        GV_LOG_ERROR("db_open: index_type %d out of valid range [%d,%d]",
                     (int)index_type, (int)GV_INDEX_TYPE_KDTREE, (int)GV_INDEX_TYPE_RABITQ);
        return NULL;
    }

    /* Zero-initialize so every field (e.g. otlp_config) has a defined default;
     * db_init_common_fields sets the non-zero ones afterward. */
    GV_Database *db = (GV_Database *)gv_calloc(1, sizeof(GV_Database));
    if (db == NULL) {
        GV_LOG_ERROR("db_open: allocation of GV_Database (%zu bytes) failed for '%s'",
                     sizeof(GV_Database), filepath ? filepath : "(in-memory)");
        return NULL;
    }

    db->dimension = dimension;
    db->index_type = index_type;
    db->root = NULL;
    db->hnsw_index = NULL;
    db->sparse_index = NULL;
    db->soa_storage = NULL;
    db->filepath = NULL;
    db->wal_path = NULL;
    db->wal = NULL;
    db->wal_replaying = 0;
    db_rwlock_init_writer_pref(&db->rwlock);
    pthread_mutex_init(&db->wal_mutex, NULL);
    db->count = 0;
    db->exact_search_threshold = 1000;
    db->force_exact_search = 0;
    db->total_inserts = 0;
    db->total_queries = 0;
    db->total_range_queries = 0;
    db->total_wal_records = 0;
    db->cosine_normalized = 0;
    db->metadata_index = metadata_index_create();
    if (db->metadata_index == NULL) {
        pthread_rwlock_destroy(&db->rwlock);
        pthread_mutex_destroy(&db->wal_mutex);
        gv_free(db);
        return NULL;
    }
    db_init_common_fields(db);

    if (index_type == GV_INDEX_TYPE_KDTREE || index_type == GV_INDEX_TYPE_HNSW ||
        index_type == GV_INDEX_TYPE_FLAT || index_type == GV_INDEX_TYPE_LSH ||
        index_type == GV_INDEX_TYPE_RABITQ || index_type == GV_INDEX_TYPE_IVFDISK ||
        index_type == GV_INDEX_TYPE_DISKANN) {
        db->soa_storage = soa_storage_create(dimension, 0);
        if (db->soa_storage == NULL) {
            db_free_open_failure(db);
            return NULL;
        }
        db_attach_soa_storage(db);
    }

    if (filepath == NULL && index_type != GV_INDEX_TYPE_IVFDISK &&
        db_create_fresh_index(db, NULL, cfg) != 0) {
        db_free_open_failure(db);
        return NULL;
    }

    if (filepath != NULL) {
        db->filepath = gv_dup_cstr(filepath);
        if (db->filepath == NULL) {
            db_free_open_failure(db);
            return NULL;
        }

        db->wal_path = db_build_wal_path(filepath);
        if (db->wal_path == NULL) {
            db_free_open_failure(db);
            return NULL;
        }
    }

    if (filepath == NULL) {
        if (index_type == GV_INDEX_TYPE_IVFDISK) {
            /* IVFDISK has no in-memory (filepath==NULL) form. db->hnsw_index is
             * still NULL here (never created for IVFDISK in the chain above), so
             * db_free_open_failure's db_destroy_indexes is a no-op. */
            db_free_open_failure(db);
            return NULL;
        }
        if (db->wal_path != NULL) {
            db->wal = db_wal_open(db);
        }
        return db;
    }

    FILE *in = fopen(filepath, "rb");
    if (in == NULL) {
        if (errno == ENOENT) return db_open_without_snapshot(db, filepath, cfg);
        /* fopen failed with errno != ENOENT. db->hnsw_index is NULL here; route
         * through the helper so soa_storage (created above for some index
         * types) is not leaked. */
        GV_LOG_ERROR("db_open: fopen('%s', \"rb\") failed (errno=%d)", filepath, errno);
        db_free_open_failure(db);
        return NULL;
    }
    if (fseek(in, 0, SEEK_END) == 0 && ftell(in) == 0) {
        fclose(in);
        return db_open_without_snapshot(db, filepath, cfg);
    }
    if (fseek(in, 0, SEEK_SET) != 0) {
        GV_LOG_ERROR("db_open: fseek('%s') failed (errno=%d)", filepath, errno);
        fclose(in);
        db_free_open_failure(db);
        return NULL;
    }

    uint32_t file_dim = 0;
    uint64_t file_count = 0;
    uint32_t file_version = 0;
    char ivfdisk_dir[1024];
    const char *ivfdisk_data_dir = NULL;
    if (db->index_type == GV_INDEX_TYPE_IVFDISK) {
        const char *cfg_dir = (cfg != NULL && cfg->ivfdisk != NULL) ? cfg->ivfdisk->data_dir : NULL;
        int w = (cfg_dir != NULL && *cfg_dir) ? snprintf(ivfdisk_dir, sizeof(ivfdisk_dir), "%s", cfg_dir)
                                              : snprintf(ivfdisk_dir, sizeof(ivfdisk_dir), "%s.ivfdisk", filepath);
        if (w > 0 && (size_t)w < sizeof(ivfdisk_dir)) ivfdisk_data_dir = ivfdisk_dir;
    }
    if (db_read_snapshot_prelude(in, filepath, dimension, db->index_type, &file_dim, &file_count,
                                 &file_version, &db->checkpoint_gen) != 0) {
        fclose(in);
        db_free_open_failure(db);
        return NULL;
    }
    db->dimension = (size_t)file_dim;
    if (db_load_index_payload(db, in, file_version, file_count, ivfdisk_data_dir) != 0 ||
        db_finish_snapshot_load(db, in, file_version, file_count) != 0) {
        GV_LOG_ERROR("db_open: loading the index payload of '%s' failed", filepath);
        fclose(in);
        db_free_open_failure(db);
        return NULL;
    }
    if (fclose(in) != 0) {
        in = NULL;
        goto load_fail;
    }
    in = NULL;

    if (db->wal_path != NULL) {
        db->wal = db_wal_open(db);
        if (db->wal == NULL) {
            db_free_open_failure(db);
            return NULL;
        }

        uint64_t wal_gen = wal_generation(db->wal);
        if (wal_gen < db->checkpoint_gen) {
            /* The WAL predates this snapshot (crash between snapshot publish and
             * WAL truncate): its records are already folded into the snapshot.
             * Skip replay so they are not silently duplicated. (wal_gen and
             * checkpoint_gen are both 0 for pre-v7 snapshots / un-checkpointed
             * WALs, so this never triggers there - behaviour is unchanged.) */
            GV_LOG_WARN("db_open: stale WAL (gen %llu < snapshot gen %llu) discarded",
                        (unsigned long long)wal_gen, (unsigned long long)db->checkpoint_gen);
            if (wal_truncate_gen(db->wal, db->checkpoint_gen) != 0) {
                GV_LOG_ERROR("db_open: could not reset stale WAL '%s'", db->wal_path);
                wal_close(db->wal);
                db->wal = NULL;
                db_free_open_failure(db);
                return NULL;
            }
        } else if (db_replay_wal(db) != 0) {
            wal_close(db->wal);
            db->wal = NULL;
            db_free_open_failure(db);
            return NULL;
        }
    }

    /* Load the chunk_id -> index map sidecar if present ("{filepath}.ids"). */
    if (filepath != NULL) {
        char ids_path[1024];
        int w = snprintf(ids_path, sizeof(ids_path), "%s.ids", filepath);
        if (w > 0 && (size_t)w < (int)sizeof(ids_path)) {
            GV_PointIDMap *loaded = point_id_load(ids_path);
            if (loaded != NULL) {
                if (db->id_map != NULL) {
                    point_id_destroy(db->id_map);
                }
                db->id_map = loaded;
            }
        }
    }
    db_recover_id_map(db);
    return db;

load_fail:
    if (in != NULL) {
        fclose(in);
    }
    db_free_open_failure(db);
    return NULL;
}

int db_warmup(GV_Database *db) {
    if (db == NULL) return -1;
    /* Prefetch the backing data/snapshot file (and WAL) into the page cache so the
     * first queries against a freshly-opened or mmap'd/disk index don't pay cold
     * page-fault latency. In-memory databases (no filepath) are a no-op. */
    if (db->filepath) gv_file_warmup(db->filepath);
    if (db->wal_path)  gv_file_warmup(db->wal_path);
    return 0;
}

void db_close(GV_Database *db) {
    if (db == NULL) {
        return;
    }

    /* Stop background threads FIRST: both the compaction and IVF-retrain workers
     * take db->rwlock and dereference the index/SoA storage, so they must be
     * joined before any of that state (or the locks) is torn down below. */
    db_linker_stop(db);
    if (db->compaction_running) {
        db_stop_background_compaction(db);
    }
    ivf_retrain_stop(db);
    /* Tear down any running A/B test BEFORE the rwlock/index are destroyed below:
     * the A/B worker mirrors/compares against the PRIMARY db and takes db->rwlock,
     * so an in-flight A/B search would otherwise touch a destroyed lock/index.
     * gv_db_ab_test_stop detaches, drains in-flight searches, and destroys the
     * shadow db; it locks ab_mutex itself and is a no-op when no test is active. */
    gv_db_ab_test_stop(db);

    if (db->wal) {
        wal_close(db->wal);
    }

    pthread_rwlock_destroy(&db->rwlock);
    pthread_mutex_destroy(&db->wal_mutex);
    if (db->index_type == GV_INDEX_TYPE_KDTREE) {
        kdtree_destroy_recursive(db->root);
    } else if (db->index_type == GV_INDEX_TYPE_HNSW) {
        gv_hnsw_destroy(db->hnsw_index);
    } else if (db->index_type == GV_INDEX_TYPE_IVFPQ) {
        gv_ivfpq_destroy(db->hnsw_index);
    } else if (db->index_type == GV_INDEX_TYPE_SPARSE) {
        sparse_index_destroy(db->sparse_index);
    } else if (db->index_type == GV_INDEX_TYPE_FLAT) {
        flat_destroy(db->hnsw_index);
    } else if (db->index_type == GV_INDEX_TYPE_IVFFLAT) {
        ivfflat_destroy(db->hnsw_index);
    } else if (db->index_type == GV_INDEX_TYPE_IVFSQ8) {
        ivfsq8_destroy(db->hnsw_index);
    } else if (db->index_type == GV_INDEX_TYPE_IVFTURBOQUANT) {
        ivfturboquant_destroy(db->hnsw_index);
    } else if (db->index_type == GV_INDEX_TYPE_PQ) {
        pq_destroy(db->hnsw_index);
    } else if (db->index_type == GV_INDEX_TYPE_LSH) {
        lsh_destroy(db->hnsw_index);
    } else if (db->index_type == GV_INDEX_TYPE_RABITQ) {
        rabitq_destroy(db->hnsw_index);
    } else if (db->index_type == GV_INDEX_TYPE_IVFDISK) {
        ivfdisk_destroy((GV_IVFDiskIndex *)db->hnsw_index);
    } else if (db->index_type == GV_INDEX_TYPE_DISKANN) {
        diskann_destroy((GV_DiskANNIndex *)db->hnsw_index);
    }
    if (db->soa_storage != NULL) {
        soa_storage_destroy(db->soa_storage);
    }
    if (db->metadata_index != NULL) {
        metadata_index_destroy(db->metadata_index);
    }
    if (db->id_map != NULL) {
        point_id_destroy(db->id_map);
    }
    /* Background threads were already joined at the top of db_close. */
    pthread_mutex_destroy(&db->compaction_mutex);
    pthread_cond_destroy(&db->compaction_cond);
    pthread_mutex_destroy(&db->link_mutex);
    pthread_cond_destroy(&db->link_cond);
    pthread_mutex_destroy(&db->resource_mutex);
    gv_free(db->txn_active_versions);
    pthread_mutex_destroy(&db->txn_mutex);
    pthread_mutex_destroy(&db->save_mutex);
    pthread_mutex_destroy(&db->retrain_mutex);
    db_stats_fini(db);
    pthread_mutex_destroy(&db->observability_mutex);
    if (db->tiered_storage != NULL) {
        tiered_storage_destroy(db->tiered_storage);
        db->tiered_storage = NULL;
    }
    if (db->value_store != NULL) {
        value_store_close(db->value_store);
        db->value_store = NULL;
    }
    /* The A/B test was already stopped/drained at the top of db_close (before the
     * rwlock/index teardown it depends on); nothing left to detach here. */
    pthread_mutex_destroy(&db->ab_mutex);
    gv_memory_fini(&db->memory_pool);
    if (db->file_lock_held) {
        db_file_lock_release(db->file_lock_fd, db->file_lock_path);
    } else {
        gv_free(db->file_lock_path);
    }
    gv_free(db->filepath);
    gv_free(db->wal_path);
    gv_free(db);
}

/* Fully tear down a partially-constructed db from db_open_from_memory_impl's
 * error paths. Must be called only AFTER db_init_common_fields(db) has run (so
 * the compaction/resource/observability mutexes and memory pool exist). Frees
 * everything that may have been allocated so far - soa_storage (bound via
 * gv_db_alloc), metadata_index, id_map, any loaded index - without touching the
 * success path. */
static GV_Database *db_open_from_memory_impl(const void *data, size_t size,
                                                size_t dimension, GV_IndexType index_type,
                                                const char *ivfdisk_data_dir, const char *ids_path) {
    if (data == NULL || size == 0) {
        return NULL;
    }
    if (dimension == 0) {
        return NULL;
    }
    /* Reject an out-of-range index type (see db_open for rationale). */
    if ((int)index_type < (int)GV_INDEX_TYPE_KDTREE ||
        (int)index_type > (int)GV_INDEX_TYPE_RABITQ) {
        return NULL;
    }
    if (index_type == GV_INDEX_TYPE_IVFDISK &&
        (ivfdisk_data_dir == NULL || ivfdisk_data_dir[0] == '\0')) {
        return NULL;
    }

    /* Zero-initialize so every field (e.g. otlp_config) has a defined default;
     * db_init_common_fields sets the non-zero ones afterward. */
    GV_Database *db = (GV_Database *)gv_calloc(1, sizeof(GV_Database));
    if (db == NULL) {
        return NULL;
    }

    db->dimension = dimension;
    db->index_type = index_type;
    db->root = NULL;
    db->hnsw_index = NULL;
    db->sparse_index = NULL;
    db->soa_storage = NULL;
    db->filepath = NULL;
    db->wal_path = NULL;
    db->wal = NULL;
    db->wal_replaying = 0;
    db_rwlock_init_writer_pref(&db->rwlock);
    pthread_mutex_init(&db->wal_mutex, NULL);
    db->count = 0;
    db->exact_search_threshold = 1000;
    db->force_exact_search = 0;
    db->total_inserts = 0;
    db->total_queries = 0;
    db->total_range_queries = 0;
    db->total_wal_records = 0;
    db->cosine_normalized = 0;
    db->metadata_index = metadata_index_create();
    if (db->metadata_index == NULL) {
        pthread_rwlock_destroy(&db->rwlock);
        pthread_mutex_destroy(&db->wal_mutex);
        gv_free(db);
        return NULL;
    }
    db_init_common_fields(db);

    if (index_type == GV_INDEX_TYPE_KDTREE || index_type == GV_INDEX_TYPE_HNSW ||
        index_type == GV_INDEX_TYPE_FLAT || index_type == GV_INDEX_TYPE_LSH ||
        index_type == GV_INDEX_TYPE_RABITQ || index_type == GV_INDEX_TYPE_IVFDISK ||
        index_type == GV_INDEX_TYPE_DISKANN) {
        db->soa_storage = soa_storage_create(dimension, 0);
        if (db->soa_storage == NULL) {
            db_free_open_failure(db);
            return NULL;
        }
        db_attach_soa_storage(db);
    }

    FILE *in = fmemopen((void *)data, size, "rb");
    if (in == NULL) {
        db_free_open_failure(db);
        return NULL;
    }

    uint32_t file_dim = 0;
    uint64_t file_count = 0;
    uint32_t file_version = 0;
    if (db_read_snapshot_prelude(in, "(memory snapshot)", dimension, db->index_type, &file_dim,
                                 &file_count, &file_version, &db->checkpoint_gen) != 0) {
        fclose(in);
        db_free_open_failure(db);
        return NULL;
    }
    db->dimension = (size_t)file_dim;
    if (db_load_index_payload(db, in, file_version, file_count, ivfdisk_data_dir) != 0 ||
        db_finish_snapshot_load(db, in, file_version, file_count) != 0) {
        fclose(in);
        db_free_open_failure(db);
        return NULL;
    }
    fclose(in);

    if (ids_path != NULL) {
        GV_PointIDMap *loaded = point_id_load(ids_path);
        if (loaded != NULL) {
            point_id_destroy(db->id_map);
            db->id_map = loaded;
        }
    }
    db_recover_id_map(db);

    /* WAL is intentionally disabled for memory-backed snapshots. */
    return db;
}

GV_Database *db_open_from_memory(const void *data, size_t size,
                                    size_t dimension, GV_IndexType index_type) {
    if (index_type == GV_INDEX_TYPE_IVFDISK) {
        return NULL;
    }
    return db_open_from_memory_impl(data, size, dimension, index_type, NULL, NULL);
}

GV_Database *db_open_from_memory_ivfdisk(const void *data, size_t size,
                                            size_t dimension,
                                            const char *ivfdisk_data_dir) {
    return db_open_from_memory_impl(data, size, dimension,
                                    GV_INDEX_TYPE_IVFDISK, ivfdisk_data_dir, NULL);
}

GV_Database *db_open_mmap(const char *filepath, size_t dimension, GV_IndexType index_type) {
    if (filepath == NULL) {
        return NULL;
    }
    char ivfdisk_dir[1024];
    const char *ivfdisk_data_dir = NULL;
    if (index_type == GV_INDEX_TYPE_IVFDISK) {
        if (snprintf(ivfdisk_dir, sizeof(ivfdisk_dir), "%s.ivfdisk", filepath) >= (int)sizeof(ivfdisk_dir)) {
            return NULL;
        }
        ivfdisk_data_dir = ivfdisk_dir;
    }
    GV_MMap *mm = mmap_open_readonly(filepath);
    if (mm == NULL) {
        return NULL;
    }
    const void *data = mmap_data(mm);
    size_t size = mmap_size(mm);
    if (data == NULL || size == 0) {
        mmap_close(mm);
        return NULL;
    }

    char ids_path[1100];
    int w = snprintf(ids_path, sizeof(ids_path), "%s.ids", filepath);
    GV_Database *db = db_open_from_memory_impl(data, size, dimension, index_type, ivfdisk_data_dir,
                                               (w > 0 && (size_t)w < sizeof(ids_path)) ? ids_path : NULL);
    mmap_close(mm);
    return db;
}

GV_Database *db_open_with_hnsw_config(const char *filepath, size_t dimension,
                                GV_IndexType index_type, const GV_HNSWConfig *hnsw_config) {
    DbIndexConfig cfg = { 0 };
    cfg.hnsw = hnsw_config;
    return db_open_locked(filepath, dimension, index_type, &cfg);
}

GV_Database *db_open_with_ivfpq_config(const char *filepath, size_t dimension,
                                GV_IndexType index_type, const GV_IVFPQConfig *ivfpq_config) {
    DbIndexConfig cfg = { 0 };
    cfg.ivfpq = ivfpq_config;
    return db_open_locked(filepath, dimension, index_type, &cfg);
}

GV_Database *db_open_with_ivfflat_config(const char *filepath, size_t dimension,
                                GV_IndexType index_type, const GV_IVFFlatConfig *config) {
    DbIndexConfig cfg = { 0 };
    cfg.ivfflat = config;
    return db_open_locked(filepath, dimension, index_type, &cfg);
}

GV_Database *db_open_with_ivfdisk_config(const char *filepath, size_t dimension,
                                GV_IndexType index_type, const GV_IVFDiskConfig *config) {
    DbIndexConfig cfg = { 0 };
    cfg.ivfdisk = config;
    return db_open_locked(filepath, dimension, index_type, &cfg);
}

GV_Database *db_open_with_ivfsq8_config(const char *filepath, size_t dimension,
                                GV_IndexType index_type, const GV_IVFSQ8Config *config) {
    DbIndexConfig cfg = { 0 };
    cfg.ivfsq8 = config;
    return db_open_locked(filepath, dimension, index_type, &cfg);
}


GV_Database *db_open_with_ivfturboquant_config(const char *filepath, size_t dimension,
                                GV_IndexType index_type, const GV_IVFTurboQuantConfig *config) {
    DbIndexConfig cfg = { 0 };
    cfg.ivfturboquant = config;
    return db_open_locked(filepath, dimension, index_type, &cfg);
}


GV_Database *db_open_with_pq_config(const char *filepath, size_t dimension,
                                GV_IndexType index_type, const GV_PQConfig *config) {
    DbIndexConfig cfg = { 0 };
    cfg.pq = config;
    return db_open_locked(filepath, dimension, index_type, &cfg);
}

GV_Database *db_open_with_lsh_config(const char *filepath, size_t dimension,
                                GV_IndexType index_type, const GV_LSHConfig *config) {
    DbIndexConfig cfg = { 0 };
    cfg.lsh = config;
    return db_open_locked(filepath, dimension, index_type, &cfg);
}

int db_search_with_params(const GV_Database *db, const float *query_data, size_t k,
                              GV_SearchResult *results, GV_DistanceType distance_type,
                              const GV_SearchParams *params) {
    if (params == NULL) {
        return db_search(db, query_data, k, results, distance_type);
    }

    if (db == NULL || query_data == NULL || results == NULL || k == 0) {
        return -1;
    }

    if (db->index_type != GV_INDEX_TYPE_IVFPQ &&
        (params->ef_search > 0 || params->nprobe > 0)) {
        GV_SearchOverride prev = gv_search_override_set(
            (GV_SearchOverride){.ef_search = params->ef_search, .nprobe = params->nprobe});
        int r = db_search(db, query_data, k, results, distance_type);
        gv_search_override_restore(prev);
        return r;
    }

    if (db->index_type == GV_INDEX_TYPE_IVFPQ && db->hnsw_index != NULL) {
        memset(results, 0, k * sizeof(GV_SearchResult));
        pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
        __atomic_add_fetch(&((GV_Database *)db)->total_queries, 1, __ATOMIC_RELAXED);

        GV_Vector query_vec;
        query_vec.dimension = db->dimension;
        query_vec.data = (float *)query_data;
        query_vec.metadata = NULL;

        int r = gv_ivfpq_search(db->hnsw_index, &query_vec, k, results, distance_type,
                                 params->nprobe, params->rerank_top);
        pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
        return r;
    }

    return db_search(db, query_data, k, results, distance_type);
}

#include "features/json.h"

