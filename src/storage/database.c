#include <errno.h>
#include <limits.h>
#include <stdint.h>
#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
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
#endif

#include "core/types.h"
#include "core/scope.h"
#include "core/memory.h"
#include "core/log.h"

#include "storage/database.h"
#include "storage/db_internal.h"
#include "storage/db_text.h"
#include "search/distance.h"
#include "index/hnsw.h"
#include "index/ivfpq.h"
#include "index/kdtree.h"
#include "schema/metadata.h"
#include "index/sparse_index.h"
#include "storage/wal.h"
#include "storage/mmap.h"
#include "storage/soa_storage.h"
#include "multimodal/metadata_index.h"
#include "index/flat.h"
#include "index/ivf_base.h"
#include "index/ivfflat.h"
#include "index/ivfdisk.h"
#include "storage/posting_list.h"
#include "index/diskann.h"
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

/**
 * @brief Tie a new posting index to @p db: its commits may wait, since the rows can restore them, and the empty row
 * store moves into a file next to the postings, or stays on the heap.
 */
static void db_ivfdisk_attach(GV_Database *db, const char *data_dir)
{
    (void)posting_catalog_set_deferred(ivfdisk_catalog((GV_IVFDiskIndex *)db->hnsw_index), 1);
    if (soa_storage_use_file(db->soa_storage, data_dir) != 0) {
        GV_LOG_WARN("db_open: no row file in '%s' - vectors of new rows stay on the heap", data_dir);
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
    if (!db->hnsw_index) return -1;
    db_ivfdisk_attach(db, cfg.data_dir);
    return 0;
}

/** @brief Fill @p cfg for the DiskANN index of the database at @p filepath, whose vector file goes to @p data_path; 0 or -1. */
static int db_diskann_config(GV_DiskANNConfig *cfg, const char *filepath, char *data_path, size_t cap)
{
    const char *base = (filepath && *filepath) ? filepath : "gigavector_mem";
    if (snprintf(data_path, cap, "%s.diskann", base) >= (int)cap) return -1;
    diskann_config_init(cfg);
    cfg->data_path = data_path;
    cfg->disable_slot_reuse = 1;
    return 0;
}

/** @brief Create a DiskANN index at {filepath}.diskann with slot reuse off, so its ids equal the row numbers; 0 or -1. */
static int db_diskann_create_index(GV_Database *db, size_t dimension, const char *filepath)
{
    char data_path[1024];
    GV_DiskANNConfig cfg;
    if (db_diskann_config(&cfg, filepath, data_path, sizeof(data_path)) != 0) return -1;
    db->hnsw_index = diskann_create(dimension, &cfg);
    return db->hnsw_index ? 0 : -1;
}

/** @brief Run the DiskANN search or, with @p radius, the inclusive range search for up to @p k rows; count or -1. */
static int db_diskann_run(GV_Database *db, const float *query, size_t k, const float *radius,
                          GV_SearchResult *results, GV_DistanceType distance_type, const GV_IdBitmap *allowed)
{
    if (!db || !db->hnsw_index || !query || k == 0) return -1;
    GV_DiskANNResult *tmp = (GV_DiskANNResult *)gv_alloc(k * sizeof(GV_DiskANNResult));
    if (!tmp) return -1;
    GV_DiskANNIndex *idx = (GV_DiskANNIndex *)db->hnsw_index;
    int n = radius ? diskann_range_search(idx, query, db->dimension, *radius, tmp, k, distance_type)
                   : diskann_search_metric(idx, query, db->dimension, k, tmp, allowed, 0, distance_type);
    for (int i = 0; i < n; i++) {
        memset(&results[i], 0, sizeof(results[i]));
        results[i].id = tmp[i].index;
        results[i].distance = tmp[i].distance;
    }
    gv_free(tmp);
    return n;
}

int db_diskann_search(GV_Database *db, const float *query, size_t k,
                      GV_SearchResult *results, GV_DistanceType distance_type,
                      const GV_IdBitmap *allowed)
{
    return db_diskann_run(db, query, k, NULL, results, distance_type, allowed);
}

int db_diskann_range_search(GV_Database *db, const float *query, float radius,
                            GV_SearchResult *results, size_t max_results,
                            GV_DistanceType distance_type)
{
    return db_diskann_run(db, query, max_results, &radius, results, distance_type, NULL);
}

/** @brief Rebuild the DiskANN graph from the loaded rows, tombstones included so its ids stay the row numbers; 0 or -1. */
static int db_diskann_rebuild_from_soa(GV_Database *db)
{
    size_t n = soa_storage_count(db->soa_storage);
    GV_DiskANNIndex *idx = (GV_DiskANNIndex *)db->hnsw_index;
    if (n == 0) return 0;

    float *batch = (float *)gv_alloc(n * db->dimension * sizeof(float));
    if (batch) {
        int rc = soa_storage_read_rows(db->soa_storage, 0, n, batch);
        if (rc == 0) rc = diskann_build_parallel(idx, batch, n, db->dimension, (size_t)gv_get_cpu_count());
        gv_free(batch);
        if (rc != 0) return -1;
        for (size_t i = 0; i < n; i++) {
            if (soa_storage_is_deleted(db->soa_storage, i) == 1) diskann_delete(idx, i);
        }
        db->diskann_built = n;
        db->diskann_moved = 0;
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

#define DB_GRAPH_MAGIC 0x47414447u    /**< "GDAG" */
#define DB_GRAPH_VERSION 1u          /**< Bump when a new build makes better graphs than a stored one. */
#define DB_GRAPH_TRAILER 52u

/** @brief Path of the saved graph of the DiskANN database at @p filepath; 0 or -1. */
static int db_diskann_graph_path(const char *filepath, char *out, size_t cap)
{
    return snprintf(out, cap, "%s.diskann.index", filepath) < (int)cap ? 0 : -1;
}

/** @brief 1 when at most a quarter of the @p built rows were added or @p moved since, so the graph is still a good one. */
static int db_diskann_worth_keeping(size_t rows, uint64_t built, uint64_t moved)
{
    return rows >= built && moved <= built / 4 && rows - built <= built / 4 - moved;
}

/** @brief Checksum of every stored vector in row order; 0 or -1. */
static int db_diskann_rows_crc(const GV_Database *db, uint32_t *out)
{
    uint32_t crc = gv_crc32_init();
    for (size_t i = 0, n = soa_storage_count(db->soa_storage); i < n; i++) {
        const float *v = soa_storage_get_data(db->soa_storage, i);
        if (v == NULL) return -1;
        crc = gv_crc32_update_bulk(crc, v, db->dimension * sizeof(float));
    }
    *out = gv_crc32_finish(crc);
    return 0;
}

int db_diskann_graph_begin(const GV_Database *db, uint64_t gen, GV_AtomicFile *af)
{
    char path[1100];
    uint8_t t[DB_GRAPH_TRAILER];
    uint32_t rows_crc = 0;
    size_t rows = db->soa_storage != NULL ? soa_storage_count(db->soa_storage) : 0;
    af->fp = NULL;
    if (db->index_type != GV_INDEX_TYPE_DISKANN || db->filepath == NULL || db->hnsw_index == NULL || rows == 0 ||
        !diskann_is_quantized((const GV_DiskANNIndex *)db->hnsw_index) ||
        !db_diskann_worth_keeping(rows, db->diskann_built, db->diskann_moved) || db_diskann_rows_crc(db, &rows_crc) != 0 ||
        db_diskann_graph_path(db->filepath, path, sizeof(path)) != 0 || gv_atomic_open(af, path) == NULL)
        return -1;
    gv_put_u32(t, DB_GRAPH_MAGIC);
    gv_put_u32(t + 4, DB_GRAPH_VERSION);
    gv_put_u64(t + 8, gen);
    gv_put_u64(t + 16, rows);
    gv_put_u64(t + 24, db->diskann_built);
    gv_put_u32(t + 32, (uint32_t)db->dimension);
    gv_put_u32(t + 36, rows_crc);
    gv_put_u64(t + 40, db->diskann_moved);
    if (diskann_write((const GV_DiskANNIndex *)db->hnsw_index, af->fp) == 0 && fwrite(t, 1, 48, af->fp) == 48) return 0;
    gv_atomic_abort(af);
    return -1;
}

int db_append_crc(FILE *f)
{
    uint32_t crc = gv_crc32_init();
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) crc = gv_crc32_update_bulk(crc, buf, n);
    return ferror(f) == 0 && fseek(f, 0, SEEK_END) == 0 && write_u32(f, gv_crc32_finish(crc)) == 0 ? 0 : -1;
}

int db_diskann_graph_commit(GV_AtomicFile *af)
{
    af->fp = fclose(af->fp) == 0 ? fopen(af->tmp_path, "rb+") : NULL;
    if (af->fp == NULL) {
        (void)remove(af->tmp_path);
        return -1;
    }
    return gv_atomic_commit(af, db_append_crc(af->fp) == 0);
}

/** @brief 1 when the saved graph at @p path is intact and was taken from exactly the loaded rows. */
static int db_diskann_graph_matches(const GV_Database *db, const char *path, uint64_t *built, uint64_t *moved)
{
    uint8_t buf[65536], t[DB_GRAPH_TRAILER];
    FILE *f = fopen(path, "rb");
    if (f == NULL) return 0;
    long size = fseek(f, 0, SEEK_END) == 0 ? ftell(f) : -1;
    int ok = size > (long)sizeof(t) && fseek(f, size - (long)sizeof(t), SEEK_SET) == 0 &&
             fread(t, 1, sizeof(t), f) == sizeof(t) && gv_get_u32(t) == DB_GRAPH_MAGIC &&
             gv_get_u32(t + 4) == DB_GRAPH_VERSION && gv_get_u64(t + 8) == db->checkpoint_gen &&
             gv_get_u64(t + 16) == soa_storage_count(db->soa_storage) && gv_get_u32(t + 32) == db->dimension &&
             fseek(f, 0, SEEK_SET) == 0;
    uint32_t crc = gv_crc32_init();
    for (size_t left = ok ? (size_t)size - 4 : 0; ok && left > 0;) {
        size_t n = fread(buf, 1, left < sizeof(buf) ? left : sizeof(buf), f);
        if (n == 0) ok = 0;
        crc = gv_crc32_update_bulk(crc, buf, n);
        left -= n;
    }
    fclose(f);
    if (!ok || gv_crc32_finish(crc) != gv_get_u32(t + 48)) return 0;
    *built = gv_get_u64(t + 24);
    *moved = gv_get_u64(t + 40);
    return db_diskann_rows_crc(db, &crc) == 0 && crc == gv_get_u32(t + 36);
}

/** @brief Take over the graph saved with the snapshot whose rows were just loaded; 0, or -1 when it has to be rebuilt. */
static int db_diskann_load_graph(GV_Database *db)
{
    char path[1100], data_path[1024];
    GV_DiskANNConfig cfg;
    uint64_t built = 0, moved = 0;
    size_t n = soa_storage_count(db->soa_storage);
    if (db->filepath == NULL || n == 0 || db_diskann_graph_path(db->filepath, path, sizeof(path)) != 0 ||
        db_diskann_config(&cfg, db->filepath, data_path, sizeof(data_path)) != 0 ||
        !db_diskann_graph_matches(db, path, &built, &moved) || !db_diskann_worth_keeping(n, built, moved))
        return -1;
    GV_DiskANNIndex *idx = diskann_load(path, &cfg);
    int rc = idx != NULL ? 0 : -1;
    size_t live = 0;
    for (size_t i = 0; rc == 0 && i < n; i++) {
        int deleted = soa_storage_is_deleted(db->soa_storage, i) == 1;
        live += !deleted;
        rc = diskann_restore_vector(idx, i, soa_storage_get_data(db->soa_storage, i), db->dimension, deleted);
    }
    if (rc == 0 && diskann_count(idx) != live) rc = -1;
    if (rc != 0) {
        GV_LOG_WARN("db_open: the graph in '%s' does not fit the rows - building it again", path);
        diskann_destroy(idx);
        return -1;
    }
    db->hnsw_index = idx;
    db->diskann_built = (size_t)built;
    db->diskann_moved = (size_t)moved;
    return 0;
}

/** @brief Give the loaded rows their graph: the saved one, or a new one that is saved for the next open; 0 or -1. */
static int db_diskann_open_graph(GV_Database *db)
{
    GV_AtomicFile af;
    if (db_diskann_load_graph(db) == 0) return 0;
    if (db_diskann_create_index(db, db->dimension, db->filepath) != 0 || db_diskann_rebuild_from_soa(db) != 0) return -1;
    if (db_diskann_graph_begin(db, db->checkpoint_gen, &af) == 0 && db_diskann_graph_commit(&af) != 0) {
        GV_LOG_WARN("db_open: could not save the graph of '%s' - the next open builds it again", db->filepath);
    }
    return 0;
}

static void db_free(GV_Database *db);
static void db_file_lock_release(int fd, char *canonical);

/** @brief Initialise a db rwlock that does not starve writers under continuous search load. */
static void db_rwlock_init_writer_pref(pthread_rwlock_t *lock) {
    pthread_rwlockattr_t attr;
    pthread_rwlockattr_init(&attr);
#ifdef __GLIBC__
    pthread_rwlockattr_setkind_np(&attr, PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP);
#endif
    pthread_rwlock_init(lock, &attr);
    pthread_rwlockattr_destroy(&attr);
}

/** @brief Set the fields of a zeroed @p db whose defaults are not zero and create its locks. */
static void db_init_common_fields(GV_Database *db) {
    db_rwlock_init_writer_pref(&db->rwlock);
    pthread_mutex_init(&db->wal_mutex, NULL);
    pthread_mutex_init(&db->compaction_mutex, NULL);
    pthread_cond_init(&db->compaction_cond, NULL);
    pthread_mutex_init(&db->link_mutex, NULL);
    pthread_cond_init(&db->link_cond, NULL);
    pthread_mutex_init(&db->resource_mutex, NULL);
    pthread_mutex_init(&db->txn_mutex, NULL);
    pthread_mutex_init(&db->save_mutex, NULL);
    pthread_mutex_init(&db->maint_mutex, NULL);
    pthread_mutex_init(&db->observability_mutex, NULL);
    pthread_mutex_init(&db->retrain_mutex, NULL);
    pthread_mutex_init(&db->ab_mutex, NULL);
    db_stats_init(db);
    gv_memory_init(&db->memory_pool);
    db->exact_search_threshold = 1000;
    db->async_indexing = 1;
    db->compaction_interval_sec = 300;
    db->wal_compaction_threshold = 10 * 1024 * 1024;
    db->deleted_ratio_threshold = 0.1;
    db->retrain_drift_threshold = 0.15f;
    db->retrain_min_new_vectors = 50000;
    db->last_retrain_drift = 1.0f;
    db->hot_max_age_seconds = 86400;
    db->warm_max_age_seconds = 604800;
    db->hot_max_vectors = 100000;
    db->id_map = point_id_create(1024);
}

/** @brief Zeroed database of @p index_type with defaults, locks and an empty row store where the type keeps rows; or NULL. */
static GV_Database *db_create_empty(size_t dimension, GV_IndexType index_type) {
    GV_Database *db = (GV_Database *)gv_calloc(1, sizeof(GV_Database));
    if (db == NULL) {
        GV_LOG_ERROR("db_open: allocation of GV_Database (%zu bytes) failed", sizeof(GV_Database));
        return NULL;
    }
    db->dimension = dimension;
    db->index_type = index_type;
    db_init_common_fields(db);
    db->metadata_index = metadata_index_create();
    int keeps_rows = index_type == GV_INDEX_TYPE_KDTREE || index_type == GV_INDEX_TYPE_HNSW ||
                     index_type == GV_INDEX_TYPE_FLAT || index_type == GV_INDEX_TYPE_LSH ||
                     index_type == GV_INDEX_TYPE_RABITQ || index_type == GV_INDEX_TYPE_IVFDISK ||
                     index_type == GV_INDEX_TYPE_DISKANN;
    if (keeps_rows) db->soa_storage = soa_storage_create(dimension, 0);
    if (db->metadata_index == NULL || (keeps_rows && db->soa_storage == NULL)) {
        db_free(db);
        return NULL;
    }
    soa_storage_bind_database(db->soa_storage, db);
    return db;
}

uint64_t db_cdc_reserve_locked(GV_Database *db) {
    if (db == NULL || db->wal_replaying || db->cdc_stream == NULL) return 0;
    return cdc_reserve(db->cdc_stream);
}

void db_cdc_cancel(GV_Database *db, uint64_t seq) {
    if (db != NULL && seq != 0 && db->cdc_stream != NULL) {
        (void)cdc_publish_reserved(db->cdc_stream, seq, NULL);
    }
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
    float *unit = db->cosine_normalized ? (float *)gv_alloc(dimension * sizeof(float)) : NULL;
    int rc = db->cosine_normalized && unit == NULL ? -1 : 0;
    for (size_t i = 0; i < count && rc == 0; ++i) {
        const float *row = ivf_coarse_query(data + i * dimension, dimension, unit != NULL, unit);
        if (soa_storage_add(db->soa_storage, row, NULL) == (size_t)-1) rc = -1;
    }
    gv_free(unit);
    if (rc != 0) {
        db_soa_truncate(db->soa_storage, 0);
        pthread_rwlock_unlock(&db->rwlock);
        return -1;
    }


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
        if (mark != 0) db_wal_undo_locked(db, mark);
        db_soa_truncate(db->soa_storage, 0);
    }
    int notify = rc == 0 && (db->cdc_stream != NULL || db->webhook_mgr != NULL);
    uint64_t *seqs = notify ? (uint64_t *)gv_alloc(count * sizeof(uint64_t)) : NULL;
    for (size_t i = 0; seqs && i < count; ++i) seqs[i] = db_cdc_reserve_locked(db);
    pthread_rwlock_unlock(&db->rwlock);
    if (rc == 0) db_links_checkpoint(db);
    for (size_t i = 0; notify && i < count; ++i) {
        db_emit_change_seq(db, seqs ? seqs[i] : 0, GV_CDC_INSERT, GV_EVENT_INSERT, i,
                           data + i * dimension, dimension);
    }
    gv_free(seqs);
    return rc;
}

void db_set_bulk_load(GV_Database *db, int on) {
    if (db == NULL || db->wal == NULL) return;
    wal_set_sync_interval(db->wal, on ? 8192 : 1);
}

int db_set_wal_sync_period_ms(GV_Database *db, unsigned ms) {
    if (db == NULL) return -1;
    db->wal_sync_period_ms = ms;
    return db->wal != NULL ? wal_set_sync_period_ms(db->wal, ms) : 0;
}

GV_WAL *db_wal_open(GV_Database *db) {
    GV_WAL *wal = wal_open_gen(db->wal_path, db->dimension, (uint32_t)db->index_type, db->checkpoint_gen);
    if (wal != NULL && wal_generation(wal) > db->log_gen) db->log_gen = wal_generation(wal);
    if (wal == NULL) {
        int err = errno;
        GV_LOG_ERROR("cannot open the write-ahead log '%s': %s", db->wal_path,
                     err == EINVAL ? "it was written with another dimension or index type, or is corrupt" : strerror(err));
        errno = err;
    }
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

int db_add_vector_with_id_meta(GV_Database *db, const char *string_id,
                               const float *data, size_t dimension,
                               const char *const *keys, const char *const *vals,
                               size_t n) {
    if (db == NULL || string_id == NULL || data == NULL) {
        return -1;
    }
    size_t total = n + 1;
    const char **k = (const char **)gv_alloc(total * sizeof(char *));
    const char **v = (const char **)gv_alloc(total * sizeof(char *));
    if (k == NULL || v == NULL) {
        gv_free((void *)k);
        gv_free((void *)v);
        return -1;
    }
    k[0] = GV_ID_META_KEY;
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
    if (string_id == NULL) return -1;
    GV_BatchItem item = { data, dimension, keys, vals, n };
    return db_add_vectors_by_id(db, &item, &string_id, GV_ID_UPSERT, 1, NULL, NULL) == 1 ? 0 : -1;
}

int db_get_index_by_id(const GV_Database *db, const char *string_id, size_t *out_index) {
    if (db == NULL) return -1;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    int rc = point_id_get(db->id_map, string_id, out_index);
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    return rc;
}

const char *db_get_id_by_index(const GV_Database *db, size_t index) {
    if (db == NULL || db->id_map == NULL) {
        return NULL;
    }
    return point_id_reverse_lookup(db->id_map, index);
}

int db_get_id_by_index_copy(const GV_Database *db, size_t index, char *out, size_t out_size) {
    if (db == NULL) return -1;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    int rc = point_id_reverse_lookup_copy(db->id_map, index, out, out_size);
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    return rc;
}

const char *db_get_metadata_value(const GV_Database *db, size_t index,
                                  const char *key) {
    if (db == NULL || key == NULL) {
        return NULL;
    }
    const GV_Metadata *m = db->index_type == GV_INDEX_TYPE_SPARSE
                         ? sparse_index_get_metadata(db->sparse_index, index)
                         : db->soa_storage ? soa_storage_get_metadata(db->soa_storage, index) : NULL;
    return metadata_find(m, key);
}

int db_finish_change(GV_Database *db, int status, GV_CDCEventType cdc_type, GV_EventType event_type,
                     size_t index, const float *data, size_t dimension) {
    uint64_t seq = status == 0 ? db_cdc_reserve_locked(db) : 0;
    pthread_rwlock_unlock(&db->rwlock);
    if (db_wal_batch_end() != 0) {
        db_cdc_cancel(db, seq);
        return -1;
    }
    if (status == 0) db_emit_change_seq(db, seq, cdc_type, event_type, index, data, dimension);
    return status;
}

int db_delete_resolved(GV_Database *db, GV_DbSlotResolver resolve, void *ctx) {
    if (db == NULL || resolve == NULL) return -1;
    size_t idx = 0;
    db_wal_batch_begin();
    pthread_rwlock_wrlock(&db->rwlock);
    int rc = resolve(db, ctx, &idx);
    if (rc == 0) rc = db_delete_vector_by_index_locked(db, idx);
    return db_finish_change(db, rc, GV_CDC_DELETE, GV_EVENT_DELETE, idx, NULL, 0);
}

int db_update_resolved(GV_Database *db, GV_DbSlotResolver resolve, void *ctx, const float *data,
                       const char *const *keys, const char *const *values, size_t n) {
    if (db == NULL || resolve == NULL) return -1;
    size_t idx = 0;
    db_wal_batch_begin();
    pthread_rwlock_wrlock(&db->rwlock);
    int rc = resolve(db, ctx, &idx);
    if (rc == 0 && data != NULL) rc = db_update_vector_locked(db, idx, data, db->dimension);
    if (rc == 0) rc = db_update_vector_metadata_locked(db, idx, keys, values, n);
    return db_finish_change(db, rc, GV_CDC_UPDATE, GV_EVENT_UPDATE, idx, data, data != NULL ? db->dimension : 0);
}

/** @brief Resolve a point id and drop its mapping (write lock held). */
static int db_take_point_id(GV_Database *db, void *ctx, size_t *slot) {
    const char *id = (const char *)ctx;
    if (point_id_get(db->id_map, id, slot) != 0) return -1;
    point_id_remove(db->id_map, id);
    return 0;
}

int db_delete_by_id(GV_Database *db, const char *string_id) {
    if (db == NULL || string_id == NULL) return -1;
    return db_delete_resolved(db, db_take_point_id, (void *)string_id);
}

typedef struct {
    const char *doc_id;
    size_t doc_len;
    char **ids;
    size_t count;
    size_t cap;
} DbDocScanCtx;

static int db_doc_scan_cb(const char *id, size_t index, void *ctx) {
    (void)index;
    DbDocScanCtx *c = (DbDocScanCtx *)ctx;
    if (strncmp(id, c->doc_id, c->doc_len) != 0 || id[c->doc_len] != ':') {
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
    if (db == NULL || doc_id == NULL) {
        return -1;
    }
    DbDocScanCtx ctx = { doc_id, strlen(doc_id), NULL, 0, 0 };
    pthread_rwlock_rdlock(&db->rwlock);
    point_id_iterate(db->id_map, db_doc_scan_cb, &ctx);
    pthread_rwlock_unlock(&db->rwlock);
    int deleted = 0;
    db_wal_batch_begin();
    for (size_t i = 0; i < ctx.count; ++i) {
        if (db_delete_by_id(db, ctx.ids[i]) == 0) {
            deleted++;
        }
        gv_free(ctx.ids[i]);
    }
    gv_free(ctx.ids);
    return db_wal_batch_end() == 0 ? deleted : -1;
}

int db_write_header(FILE *out, uint32_t dimension, uint64_t count, uint32_t version,
                    uint64_t checkpoint_gen) {
    if (write_u32(out, GV_DB_SNAPSHOT_MAGIC) != 0) {
        GV_LOG_ERROR("db_write_header: failed to write magic (errno=%d)", errno);
        return -1;
    }
    return write_u32(out, version) != 0 || write_u32(out, dimension) != 0 || write_u64(out, count) != 0 ||
                   (version >= 7 && write_u64(out, checkpoint_gen) != 0) ? -1 : 0;
}

static int db_read_header(FILE *in, uint32_t *dimension_out, uint64_t *count_out, uint32_t *version_out,
                          uint64_t *checkpoint_gen_out) {
    uint32_t magic = 0;
    uint32_t version = 0;
    if (read_u32(in, &magic) != 0 || read_u32(in, &version) != 0) return -1;
    if (magic != GV_DB_SNAPSHOT_MAGIC) {
        GV_LOG_ERROR("db_read_header: bad magic 0x%08x (expected 0x%08x) - not a GigaVector snapshot or corrupt file",
                     magic, GV_DB_SNAPSHOT_MAGIC);
        return -1;
    }
    if (read_u32(in, dimension_out) != 0 || read_u64(in, count_out) != 0) return -1;
    uint64_t gen = 0;
    if (version >= 7 && read_u64(in, &gen) != 0) return -1;
    *checkpoint_gen_out = gen;

    size_t elems = 0, bytes = 0;
    if (__builtin_mul_overflow((size_t)*count_out, (size_t)*dimension_out, &elems) ||
        __builtin_mul_overflow(elems, sizeof(float), &bytes)) {
        GV_LOG_ERROR("db_read_header: corrupt snapshot - count=%llu * dim=%u floats overflow size_t",
                     (unsigned long long)*count_out, *dimension_out);
        return -1;
    }
    if (!gv_file_has_bytes(in, *count_out)) {
        GV_LOG_ERROR("db_read_header: corrupt snapshot - header count=%llu exceeds the remaining file bytes",
                     (unsigned long long)*count_out);
        return -1;
    }
    *version_out = version;
    return 0;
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

static void db_rebuild_metadata_index_from_soa(GV_Database *db) {
    GV_SoAStorage *rows = db_row_store(db);
    if (rows == NULL) return;

    GV_MetadataIndex *fresh = metadata_index_create();
    if (fresh == NULL) {
        return;
    }

    size_t total = rows->count;
    for (size_t i = 0; i < total; ++i) {
        if (soa_storage_is_deleted(rows, i) == 1) {
            continue;
        }
        (void)metadata_index_update(fresh, i, NULL, soa_storage_get_metadata(rows, i));
    }

    metadata_index_destroy(db->metadata_index);
    db->metadata_index = fresh;
}

/** @brief Row count of the active index. */
static size_t db_index_count(const GV_Database *db) {
    const void *index = db->hnsw_index;
    switch (db->index_type) {
        case GV_INDEX_TYPE_KDTREE:
        case GV_INDEX_TYPE_DISKANN:       return soa_storage_count(db->soa_storage);
        case GV_INDEX_TYPE_HNSW:          return gv_hnsw_count(index);
        case GV_INDEX_TYPE_IVFPQ:         return gv_ivfpq_count(index);
        case GV_INDEX_TYPE_FLAT:          return flat_count(index);
        case GV_INDEX_TYPE_IVFFLAT:       return ivfflat_count(index);
        case GV_INDEX_TYPE_IVFSQ8:        return ivfsq8_count(index);
        case GV_INDEX_TYPE_IVFTURBOQUANT: return ivfturboquant_count(index);
        case GV_INDEX_TYPE_PQ:            return pq_count(index);
        case GV_INDEX_TYPE_LSH:           return lsh_count(index);
        case GV_INDEX_TYPE_RABITQ:        return rabitq_count(index);
        case GV_INDEX_TYPE_SPARSE:        return sparse_index_slot_count(db->sparse_index);
        case GV_INDEX_TYPE_IVFDISK:
            return db->soa_storage ? soa_storage_count(db->soa_storage) : ivfdisk_count((const GV_IVFDiskIndex *)index);
        default:                          return db->count;
    }
}

void db_refresh_count(GV_Database *db) {
    if (db != NULL) db->count = db_index_count(db);
}

void db_index_free(GV_IndexType type, void *index) {
    switch (type) {
        case GV_INDEX_TYPE_HNSW:          gv_hnsw_destroy(index); break;
        case GV_INDEX_TYPE_IVFPQ:         gv_ivfpq_destroy(index); break;
        case GV_INDEX_TYPE_FLAT:          flat_destroy(index); break;
        case GV_INDEX_TYPE_IVFFLAT:       ivfflat_destroy(index); break;
        case GV_INDEX_TYPE_IVFSQ8:        ivfsq8_destroy(index); break;
        case GV_INDEX_TYPE_IVFTURBOQUANT: ivfturboquant_destroy(index); break;
        case GV_INDEX_TYPE_PQ:            pq_destroy(index); break;
        case GV_INDEX_TYPE_LSH:           lsh_destroy(index); break;
        case GV_INDEX_TYPE_RABITQ:        rabitq_destroy(index); break;
        case GV_INDEX_TYPE_IVFDISK:       ivfdisk_destroy((GV_IVFDiskIndex *)index); break;
        case GV_INDEX_TYPE_DISKANN:       diskann_destroy((GV_DiskANNIndex *)index); break;
        default: break;
    }
}

void db_free_rows(GV_Database *db) {
    gv_db_text_close(db);
    kdtree_destroy_recursive(db->root);
    sparse_index_destroy(db->sparse_index);
    db_index_free(db->index_type, db->hnsw_index);
    metadata_index_destroy(db->metadata_index);
    soa_storage_destroy(db->soa_storage);
    gv_pf_unref(db->snapshot);
}

/** @brief Stop the linker, close the log and free @p db with everything it owns. */
static void db_free(GV_Database *db) {
    db_linker_stop(db);
    wal_close(db->wal);
    point_id_destroy(db->id_map);
    db_free_rows(db);
    pthread_rwlock_destroy(&db->rwlock);
    pthread_mutex_destroy(&db->wal_mutex);
    pthread_mutex_destroy(&db->compaction_mutex);
    pthread_cond_destroy(&db->compaction_cond);
    pthread_mutex_destroy(&db->link_mutex);
    pthread_cond_destroy(&db->link_cond);
    pthread_mutex_destroy(&db->resource_mutex);
    gv_free(db->txn_active_versions);
    gv_free(db->txn_pending_slots);
    pthread_mutex_destroy(&db->txn_mutex);
    pthread_mutex_destroy(&db->save_mutex);
    pthread_mutex_destroy(&db->maint_mutex);
    pthread_mutex_destroy(&db->retrain_mutex);
    db_stats_fini(db);
    pthread_mutex_destroy(&db->observability_mutex);
    tiered_storage_destroy(db->tiered_storage);
    value_store_close(db->value_store);
    pthread_mutex_destroy(&db->ab_mutex);
    gv_memory_fini(&db->memory_pool);
    if (db->file_lock_held) db_file_lock_release(db->file_lock_fd, db->file_lock_path);
    gv_free(db->filepath);
    gv_free(db->wal_path);
    gv_free(db);
}

/** @brief 1 when live row @p row carries the point id @p id. */
static int db_row_has_id(const GV_SoAStorage *rows, size_t row, const char *id) {
    if (soa_storage_is_deleted(rows, row) != 0) return 0;
    const char *own = metadata_find(soa_storage_get_metadata(rows, row), GV_ID_META_KEY);
    return own != NULL && strcmp(own, id) == 0;
}

void db_recover_id_rows(GV_Database *db, size_t from, size_t to) {
    GV_SoAStorage *rows = db_row_store(db);
    if (rows == NULL) return;
    if (db->id_map == NULL && (db->id_map = point_id_create(1024)) == NULL) return;
    for (size_t i = from; i < to && i < rows->count; i++) {
        if (soa_storage_metadata_lazy(rows, i) || soa_storage_is_deleted(rows, i)) continue;
        for (const GV_Metadata *m = soa_storage_get_metadata(rows, i); m; m = m->next) {
            if (!m->key || !m->value || strcmp(m->key, GV_ID_META_KEY) != 0) continue;
            size_t existing;
            if (point_id_get(db->id_map, m->value, &existing) != 0 ||
                (existing != i && !db_row_has_id(rows, existing, m->value))) {
                (void)point_id_set(db->id_map, m->value, i);
            }
            break;
        }
    }
}

void db_recover_id_map(GV_Database *db) { db_recover_id_rows(db, 0, SIZE_MAX); }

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
    GV_DistanceType               metric; /**< For the defaults below when one is NULL. */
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
        case GV_INDEX_TYPE_HNSW: {
            GV_HNSWConfig d = {.distance_type = cfg->metric};
            db->hnsw_index = gv_hnsw_create(dim, cfg->hnsw ? cfg->hnsw : &d, db->soa_storage);
            break;
        }
        case GV_INDEX_TYPE_IVFPQ: {
            GV_IVFPQConfig d = {.m = 8, .nbits = 8, .train_iters = 15};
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
            GV_IVFFlatConfig d = {.train_iters = 15, .use_cosine = cfg->metric == GV_DISTANCE_COSINE};
            db->hnsw_index = ivfflat_create(dim, cfg->ivfflat ? cfg->ivfflat : &d);
            break;
        }
        case GV_INDEX_TYPE_IVFSQ8: {
            GV_IVFSQ8Config d = {
                .train_iters = 15, .use_cosine = cfg->metric == GV_DISTANCE_COSINE,
                .per_dimension = 0, .default_rerank = 200
            };
            db->hnsw_index = ivfsq8_create(dim, cfg->ivfsq8 ? cfg->ivfsq8 : &d);
            break;
        }
        case GV_INDEX_TYPE_IVFTURBOQUANT: {
            GV_IVFTurboQuantConfig d = {
                .train_iters = 15, .use_cosine = cfg->metric == GV_DISTANCE_COSINE,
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

/** @brief Finish opening @p db in memory or at a path with no snapshot yet: fresh index, then WAL replay. */
static GV_Database *db_open_without_snapshot(GV_Database *db, const char *filepath, const DbIndexConfig *cfg) {
    if (db_create_fresh_index(db, filepath, cfg) != 0) {
        GV_LOG_ERROR("db_open: index type %d cannot be created with dimension %zu and this configuration",
                     (int)db->index_type, db->dimension);
        db_free(db);
        return NULL;
    }
    if (filepath != NULL) gv_db_text_open(db, filepath);
    if (db->wal_path != NULL) {
        if (db_recover_log(db) != 0) {
            db_free(db);
            return NULL;
        }
        db_recover_id_map(db);
    }
    return db;
}

static GV_Database *db_open_impl(const char *filepath, size_t dimension, GV_IndexType index_type,
                                 const DbIndexConfig *cfg);

/** @brief Read a snapshot header and the index type behind it, which files before version 2 lack; 0 or -1. */
static int db_read_shape(FILE *in, const char *what, uint32_t *dim_out, uint64_t *count_out, uint32_t *version_out,
                         uint64_t *gen_out, uint32_t *index_type_out) {
    if (db_read_header(in, dim_out, count_out, version_out, gen_out) != 0) {
        GV_LOG_ERROR("db_open: failed to read/validate header of '%s' (truncated or corrupt)", what);
        return -1;
    }
    if (*version_out < 1 || *version_out > GV_DB_SNAPSHOT_PAGED_VERSION) {
        GV_LOG_ERROR("db_open: unsupported snapshot version %u in '%s' (supported: 1-%u)",
                     *version_out, what, GV_DB_SNAPSHOT_PAGED_VERSION);
        return -1;
    }
    *index_type_out = GV_INDEX_TYPE_KDTREE;
    return *version_out >= 2 ? read_u32(in, index_type_out) : 0;
}

/** @brief Take the dimension and index type of the database at @p filepath from its snapshot, or its log before the first save. */
static int db_stored_shape(const char *filepath, size_t *dimension, GV_IndexType *index_type) {
    uint32_t dim = 0, version = 0, type = 0;
    uint64_t count = 0, gen = 0;
    FILE *in = fopen(filepath, "rb");
    if (in == NULL && errno != ENOENT) {
        GV_LOG_ERROR("db_open: cannot read '%s': %s", filepath, strerror(errno));
        return -1;
    }
    int saved = in != NULL && fgetc(in) != EOF;
    int rc = -1;
    if (saved) {
        if (fseek(in, 0, SEEK_SET) == 0) rc = db_read_shape(in, filepath, &dim, &count, &version, &gen, &type);
    } else {
        char sealed[4200];
        char *wal = db_build_wal_path(filepath);
        if (wal != NULL) rc = wal_file_shape(wal, &dim, &type);
        if (wal != NULL && rc != 0 && wal_segment_path(wal, 0, sealed, sizeof(sealed)) == 0)
            rc = wal_file_shape(sealed, &dim, &type);
        gv_free(wal);
        if (rc != 0) GV_LOG_ERROR("db_open: no readable snapshot or log at '%s' to take the dimension from", filepath);
    }
    if (in != NULL) fclose(in);
    if (rc != 0) return -1;
    if (dim == 0) {
        GV_LOG_ERROR("db_open: '%s' stores dimension 0 (corrupt file)", filepath);
        return -1;
    }
    *dimension = dim;
    *index_type = (GV_IndexType)type;
    return 0;
}

/** @brief Take the cross-process file lock, then open (load + replay) with @p cfg for a fresh index. */
static GV_Database *db_open_locked(const char *filepath, size_t dimension, GV_IndexType index_type,
                                   const DbIndexConfig *cfg) {
    int lock_fd = -1;
    char *lock_path = NULL;
    gv_last_error_clear();
    if (filepath != NULL && dimension == 0 && db_stored_shape(filepath, &dimension, &index_type) != 0) return NULL;
    if (filepath != NULL) {
        lock_fd = db_file_lock_acquire(filepath, &lock_path);
        if (lock_fd == -2) {
            GV_LOG_ERROR("db_open: '%s' is already open (another handle or process holds it)", filepath);
            return NULL;
        }
    }
    GV_Database *db = db_open_impl(filepath, dimension, index_type, cfg);
    if (db == NULL && gv_last_error()[0] == '\0') {
        GV_LOG_ERROR("db_open: '%s' could not be opened (damaged file or out of memory)", filepath ? filepath : "(in-memory)");
    }
    if (db != NULL && cfg != NULL) db->metric = cfg->metric;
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

GV_Database *db_open_with_metric(const char *filepath, size_t dimension, GV_IndexType index_type,
                                 GV_DistanceType metric) {
    if ((unsigned)metric > (unsigned)GV_DISTANCE_JACCARD) {
        GV_LOG_ERROR("db_open: unknown distance metric %d", (int)metric);
        return NULL;
    }
    return db_open_locked(filepath, dimension, index_type, &(DbIndexConfig){ .metric = metric });
}

/** @brief CRC of the first @p len bytes of @p in through a read-only mapping: 1 when done, 0 when it cannot be mapped. */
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

/** @brief Read and validate a snapshot header, index type and whole-file CRC; leaves @p in at the index payload. */
static int db_read_snapshot_prelude(FILE *in, const char *what, size_t dimension, GV_IndexType index_type,
                                    uint32_t *dim_out, uint64_t *count_out, uint32_t *version_out,
                                    uint64_t *gen_out) {
    uint32_t file_index_type;
    if (db_read_shape(in, what, dim_out, count_out, version_out, gen_out, &file_index_type) != 0) return -1;
    if (dimension != 0 && dimension != (size_t)*dim_out) {
        GV_LOG_ERROR("db_open: dimension mismatch for '%s' - requested %zu but file has %u",
                     what, dimension, *dim_out);
        return -1;
    }
    uint32_t version = *version_out;
    if (version >= 3 && version <= GV_DB_SNAPSHOT_STREAM_VERSION) {
        long resume_pos = ftell(in);
        long end_pos = -1;
        uint32_t stored_crc = 0;
        if (resume_pos < 0 || fseek(in, 0, SEEK_END) != 0 || (end_pos = ftell(in)) < 4 ||
            fseek(in, end_pos - (long)sizeof(uint32_t), SEEK_SET) != 0 ||
            read_u32(in, &stored_crc) != 0 || fseek(in, 0, SEEK_SET) != 0) {
            return -1;
        }
        uint32_t crc = gv_crc32_init();
        long remaining = end_pos - (long)sizeof(uint32_t);
        int mapped = db_crc_mapped(in, (size_t)remaining, &crc);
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
            break;
        case GV_INDEX_TYPE_IVFPQ:
            rc = gv_ivfpq_load(&loaded, in, db->dimension, version);
            break;
        case GV_INDEX_TYPE_SPARSE: {
            GV_SparseIndex *sp = NULL;
            if (sparse_index_load(&sp, in, db->dimension, (size_t)file_count, version) != 0) return -1;
            db->sparse_index = sp;
            return 0;
        }
        case GV_INDEX_TYPE_FLAT:
            rc = flat_load(&loaded, in, db->dimension, version, db->soa_storage);
            break;
        case GV_INDEX_TYPE_IVFFLAT:
            rc = ivfflat_load(&loaded, in, db->dimension, version);
            break;
        case GV_INDEX_TYPE_IVFSQ8:
            rc = ivfsq8_load(&loaded, in, db->dimension, version);
            break;
        case GV_INDEX_TYPE_IVFTURBOQUANT:
            rc = ivfturboquant_load(&loaded, in, db->dimension, version);
            break;
        case GV_INDEX_TYPE_PQ:
            rc = pq_load(&loaded, in, db->dimension, version);
            break;
        case GV_INDEX_TYPE_LSH:
            rc = lsh_load(&loaded, in, db->dimension, version, db->soa_storage);
            break;
        case GV_INDEX_TYPE_RABITQ:
            rc = rabitq_load(&loaded, in, db->dimension, version, db->soa_storage);
            break;
        case GV_INDEX_TYPE_IVFDISK: {
            if (db->soa_storage == NULL || ivfdisk_data_dir == NULL || ivfdisk_data_dir[0] == '\0') {
                return -1;
            }
            GV_IVFDiskIndex *idx = NULL;
            if (ivfdisk_load(&idx, in, db->dimension, ivfdisk_data_dir, version) != 0) return -1;
            db->hnsw_index = idx;
            db_ivfdisk_attach(db, ivfdisk_data_dir);
            return soa_storage_load(db->soa_storage, in, version);
        }
        case GV_INDEX_TYPE_DISKANN:
            if (db->soa_storage == NULL || soa_storage_load(db->soa_storage, in, version) != 0 ||
                db_diskann_open_graph(db) != 0) {
                return -1;
            }
            return 0;
        default:
            return -1;
    }
    if (rc != 0) {
        db_index_free(db->index_type, loaded);
        return -1;
    }
    db->hnsw_index = loaded;
    return 0;
}

/** @brief Tombstone row @p slot of @p rows unless it is one already; 0, or -1 also when there is no such row. */
static int db_drop_pending(GV_Database *db, const GV_SoAStorage *rows, uint64_t slot) {
    if (rows == NULL || slot >= rows->count) return -1;
    return soa_storage_is_deleted(rows, (size_t)slot) != 0 ? 0 : db_delete_slot_locked(db, (size_t)slot);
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
        if (read_u64(in, &slot) != 0 || db_drop_pending(db, rows, slot) != 0) return -1;
    }
    return 0;
}

/** @brief Load the head state and map the rows of a page-file IVFDISK snapshot; 0 or -1. */
static int db_load_ivfdisk_sections(GV_Database *db, FILE *in, GV_PageFile *pf, const char *data_dir, uint64_t count) {
    uint64_t len = 0, off = 0;
    const void *state, *deleted;
    GV_IVFDiskIndex *idx = NULL;
    GV_SoAStorage *rows = db->soa_storage;
    if (rows == NULL || data_dir == NULL || data_dir[0] == '\0' || count > SIZE_MAX) return -1;
    if (gv_pf_section(pf, GV_DB_SEC_IVFDISK, &len, &off, 0) == NULL || off > LONG_MAX || len > LONG_MAX - off ||
        gv_pf_load(pf, GV_DB_SEC_IVFDISK, len, &state) != 0 || fseek(in, (long)off, SEEK_SET) != 0 ||
        ivfdisk_load(&idx, in, db->dimension, data_dir, GV_DB_SNAPSHOT_PAGED_VERSION) != 0)
        return -1;
    db->hnsw_index = idx;
    if (ftell(in) != (long)(off + len) || gv_pf_load(pf, GV_DB_SEC_ROW_DELETED, count, &deleted) != 0) return -1;
    db_ivfdisk_attach(db, data_dir);
    if (soa_storage_adopt_file(rows, pf, (size_t)count, GV_DB_SEC_ROW_VECTORS, GV_DB_SEC_ROW_META_OFF,
                               GV_DB_SEC_ROW_META) != 0)
        return -1;
    for (size_t i = 0; i < rows->count; i++) {
        uint8_t d = ((const uint8_t *)deleted)[i];
        if (d > 1) return -1;
        if (d) soa_storage_mark_deleted(rows, i);
        soa_storage_set_timestamp(rows, i, 0);
    }
    return 0;
}

/** @brief Load a page-file snapshot: index sections, metadata index, id map, pending deletes; 0 or -1. */
static int db_load_paged(GV_Database *db, FILE *in, const char *what, uint64_t file_count,
                         const char *ivfdisk_data_dir) {
    GV_PageFile *pf = db->snapshot = gv_pf_open(in, what);
    const void *hdr, *pending;
    uint64_t len = 0;
    if (pf == NULL || gv_pf_load(pf, GV_DB_SEC_HEADER, 32, &hdr) != 0) return -1;
    const uint8_t *h = (const uint8_t *)hdr;
    if (gv_get_u32(h + 4) != GV_DB_SNAPSHOT_PAGED_VERSION || gv_get_u32(h + 8) != db->dimension ||
        gv_get_u64(h + 12) != file_count || gv_get_u64(h + 20) != db->checkpoint_gen ||
        gv_get_u32(h + 28) != (uint32_t)db->index_type)
        return -1;
    int rc = -1;
    if (db->index_type == GV_INDEX_TYPE_HNSW)
        rc = gv_hnsw_load_sections(&db->hnsw_index, pf, db->dimension, db->soa_storage);
    else if (db->index_type == GV_INDEX_TYPE_IVFDISK)
        rc = db_load_ivfdisk_sections(db, in, pf, ivfdisk_data_dir, file_count);
    if (rc != 0) return -1;
    GV_MetadataIndex *meta = metadata_index_map(pf, GV_DB_SEC_META_INDEX);
    if (meta == NULL) return -1;
    metadata_index_destroy(db->metadata_index);
    db->metadata_index = meta;
    GV_PointIDMap *ids = point_id_map_sections(pf, GV_DB_SEC_IDS);
    if (ids == NULL) return -1;
    point_id_destroy(db->id_map);
    db->id_map = ids;
    if (gv_pf_section(pf, GV_DB_SEC_PENDING, &len, NULL, 1) == NULL || len % 8 != 0 ||
        gv_pf_load(pf, GV_DB_SEC_PENDING, len, &pending) != 0)
        return -1;
    gv_pf_opened(pf, 1);
    for (uint64_t i = 0; i < len / 8; i++) {
        if (db_drop_pending(db, db->soa_storage, gv_get_u64((const uint8_t *)pending + i * 8)) != 0) return -1;
    }
    db_refresh_count(db);
    return gv_pf_damaged(pf) ? -1 : 0;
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

/** @brief Load everything after the validated prelude of a snapshot of any version; 0 or -1. */
static int db_load_snapshot_body(GV_Database *db, FILE *in, const char *what, uint32_t version,
                                 uint64_t file_count, const char *ivfdisk_data_dir) {
    if (version >= GV_DB_SNAPSHOT_PAGED_VERSION) return db_load_paged(db, in, what, file_count, ivfdisk_data_dir);
    return db_load_index_payload(db, in, version, file_count, ivfdisk_data_dir) != 0 ? -1
               : db_finish_snapshot_load(db, in, version, file_count);
}

/** @brief Log and return -1 when @p index_type is not one of GV_IndexType. */
static int db_check_index_type(GV_IndexType index_type) {
    if ((int)index_type >= (int)GV_INDEX_TYPE_KDTREE && (int)index_type <= (int)GV_INDEX_TYPE_RABITQ) return 0;
    GV_LOG_ERROR("db_open: index_type %d out of valid range [%d,%d]", (int)index_type, (int)GV_INDEX_TYPE_KDTREE,
                 (int)GV_INDEX_TYPE_RABITQ);
    return -1;
}

/** @brief Validate the snapshot in @p in and load it into the empty @p db; 0 or -1. */
static int db_load_snapshot(GV_Database *db, FILE *in, const char *what, const char *ivfdisk_data_dir) {
    uint32_t dim = 0, version = 0;
    uint64_t count = 0;
    if (db_read_snapshot_prelude(in, what, db->dimension, db->index_type, &dim, &count, &version,
                                 &db->checkpoint_gen) != 0)
        return -1;
    db->dimension = (size_t)dim;
    if (db_load_snapshot_body(db, in, what, version, count, ivfdisk_data_dir) == 0) return 0;
    GV_LOG_ERROR("db_open: loading the index payload of '%s' failed", what);
    return -1;
}

/** @brief Take over the id map stored in the sidecar @p path, when it can be read. */
static void db_load_ids(GV_Database *db, const char *path) {
    GV_PointIDMap *loaded = point_id_load(path);
    if (loaded == NULL) return;
    point_id_destroy(db->id_map);
    db->id_map = loaded;
}

static GV_Database *db_open_impl(const char *filepath, size_t dimension, GV_IndexType index_type,
                                 const DbIndexConfig *cfg) {
    if (dimension == 0 && filepath == NULL) {
        GV_LOG_ERROR("db_open: an in-memory database needs a dimension");
        return NULL;
    }
    if (db_check_index_type(index_type) != 0) return NULL;
    GV_Database *db = db_create_empty(dimension, index_type);
    if (db == NULL) return NULL;

    if (filepath == NULL) {
        if (index_type != GV_INDEX_TYPE_IVFDISK) return db_open_without_snapshot(db, NULL, cfg);
        GV_LOG_ERROR("db_open: an IVFDISK database needs a file path");
        db_free(db);
        return NULL;
    }

    db->filepath = gv_dup_cstr(filepath);
    db->wal_path = db_build_wal_path(filepath);
    if (db->filepath == NULL || db->wal_path == NULL) {
        db_free(db);
        return NULL;
    }

    FILE *in = fopen(filepath, "rb");
    if (in == NULL) {
        if (errno == ENOENT) return db_open_without_snapshot(db, filepath, cfg);
        GV_LOG_ERROR("db_open: cannot read '%s': %s", filepath, strerror(errno));
        db_free(db);
        return NULL;
    }
    if (fseek(in, 0, SEEK_END) == 0 && ftell(in) == 0) {
        fclose(in);
        return db_open_without_snapshot(db, filepath, cfg);
    }
    int rc = fseek(in, 0, SEEK_SET);
    if (rc != 0) GV_LOG_ERROR("db_open: fseek('%s') failed (errno=%d)", filepath, errno);

    char ivfdisk_dir[1024];
    const char *ivfdisk_data_dir = NULL;
    if (index_type == GV_INDEX_TYPE_IVFDISK) {
        const char *cfg_dir = (cfg != NULL && cfg->ivfdisk != NULL) ? cfg->ivfdisk->data_dir : NULL;
        int w = (cfg_dir != NULL && *cfg_dir) ? snprintf(ivfdisk_dir, sizeof(ivfdisk_dir), "%s", cfg_dir)
                                              : snprintf(ivfdisk_dir, sizeof(ivfdisk_dir), "%s.ivfdisk", filepath);
        if (w > 0 && (size_t)w < sizeof(ivfdisk_dir)) ivfdisk_data_dir = ivfdisk_dir;
    }
    if (rc == 0) rc = db_load_snapshot(db, in, filepath, ivfdisk_data_dir);
    if (fclose(in) != 0) rc = -1;
    if (rc != 0) {
        db_free(db);
        return NULL;
    }
    gv_db_text_open(db, filepath);

    char ids_path[1100];
    if (db->snapshot == NULL && db_ids_path(filepath, db->checkpoint_gen, ids_path, sizeof(ids_path)) == 0)
        db_load_ids(db, ids_path);
    rc = db_recover_log(db);
    if (rc == 0) db_recover_id_map(db);
    if (rc != 0 || gv_pf_damaged(db->snapshot)) {
        db_free(db);
        return NULL;
    }
    return db;
}

int db_warmup(GV_Database *db) {
    if (db == NULL) return -1;
    if (db->filepath) gv_file_warmup(db->filepath);
    if (db->wal_path)  gv_file_warmup(db->wal_path);
    return 0;
}

void db_close(GV_Database *db) {
    if (db == NULL) {
        return;
    }

    db_linker_stop(db);
    if (db->compaction_running) {
        db_stop_background_compaction(db);
    }
    ivf_retrain_stop(db);
    gv_db_ab_test_stop(db);

    db_free(db);
}

static GV_Database *db_open_from_memory_impl(const void *data, size_t size, const char *paged_path,
                                                size_t dimension, GV_IndexType index_type,
                                                const char *ivfdisk_data_dir, const char *ids_path) {
    if (data == NULL || size == 0 || dimension == 0 || db_check_index_type(index_type) != 0) return NULL;
    if (index_type == GV_INDEX_TYPE_IVFDISK &&
        (ivfdisk_data_dir == NULL || ivfdisk_data_dir[0] == '\0')) {
        return NULL;
    }

    GV_Database *db = db_create_empty(dimension, index_type);
    if (db == NULL) return NULL;

    FILE *in = paged_path != NULL ? fopen(paged_path, "rb") : fmemopen((void *)data, size, "rb");
    int rc = in != NULL ? db_load_snapshot(db, in, "(memory snapshot)", ivfdisk_data_dir) : -1;
    if (in != NULL) fclose(in);
    if (rc != 0) {
        db_free(db);
        return NULL;
    }
    if (ids_path != NULL && db->snapshot == NULL) db_load_ids(db, ids_path);
    db_recover_id_map(db);
    return db;
}

GV_Database *db_open_from_memory(const void *data, size_t size,
                                    size_t dimension, GV_IndexType index_type) {
    if (index_type == GV_INDEX_TYPE_IVFDISK) {
        return NULL;
    }
    return db_open_from_memory_impl(data, size, NULL, dimension, index_type, NULL, NULL);
}

GV_Database *db_open_from_memory_ivfdisk(const void *data, size_t size,
                                            size_t dimension,
                                            const char *ivfdisk_data_dir) {
    return db_open_from_memory_impl(data, size, NULL, dimension,
                                    GV_INDEX_TYPE_IVFDISK, ivfdisk_data_dir, NULL);
}

GV_Database *db_open_mmap(const char *filepath, size_t dimension, GV_IndexType index_type) {
    gv_last_error_clear();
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
        GV_LOG_ERROR("db_open_mmap: cannot map '%s': %s", filepath, strerror(errno));
        return NULL;
    }
    const void *data = mmap_data(mm);
    size_t size = mmap_size(mm);
    if (data == NULL || size == 0) {
        mmap_close(mm);
        return NULL;
    }

    char ids_path[1100];
    uint32_t dim = 0, version = 0;
    uint64_t rows = 0, gen = 0;
    FILE *head = fopen(filepath, "rb");
    if (head != NULL) {
        if (db_read_header(head, &dim, &rows, &version, &gen) != 0) gen = 0;
        fclose(head);
    }
    int have_ids = db_ids_path(filepath, gen, ids_path, sizeof(ids_path)) == 0;
    int paged = size >= 8 && gv_get_u32((const uint8_t *)data + 4) >= GV_DB_SNAPSHOT_PAGED_VERSION;
    GV_Database *db = db_open_from_memory_impl(data, size, paged ? filepath : NULL, dimension, index_type,
                                               ivfdisk_data_dir,
                                               have_ids ? ids_path : NULL);
    mmap_close(mm);
    if (db != NULL) gv_db_text_open(db, filepath);
    return db;
}

GV_Database *db_open_with_hnsw_config(const char *filepath, size_t dimension,
                                GV_IndexType index_type, const GV_HNSWConfig *hnsw_config) {
    return db_open_locked(filepath, dimension, index_type, &(DbIndexConfig){ .hnsw = hnsw_config });
}

GV_Database *db_open_with_ivfpq_config(const char *filepath, size_t dimension,
                                GV_IndexType index_type, const GV_IVFPQConfig *ivfpq_config) {
    return db_open_locked(filepath, dimension, index_type, &(DbIndexConfig){ .ivfpq = ivfpq_config });
}

GV_Database *db_open_with_ivfflat_config(const char *filepath, size_t dimension,
                                GV_IndexType index_type, const GV_IVFFlatConfig *config) {
    return db_open_locked(filepath, dimension, index_type, &(DbIndexConfig){ .ivfflat = config });
}

GV_Database *db_open_with_ivfdisk_config(const char *filepath, size_t dimension,
                                GV_IndexType index_type, const GV_IVFDiskConfig *config) {
    return db_open_locked(filepath, dimension, index_type, &(DbIndexConfig){ .ivfdisk = config });
}

GV_Database *db_open_with_ivfsq8_config(const char *filepath, size_t dimension,
                                GV_IndexType index_type, const GV_IVFSQ8Config *config) {
    return db_open_locked(filepath, dimension, index_type, &(DbIndexConfig){ .ivfsq8 = config });
}

GV_Database *db_open_with_ivfturboquant_config(const char *filepath, size_t dimension,
                                GV_IndexType index_type, const GV_IVFTurboQuantConfig *config) {
    return db_open_locked(filepath, dimension, index_type, &(DbIndexConfig){ .ivfturboquant = config });
}

GV_Database *db_open_with_pq_config(const char *filepath, size_t dimension,
                                GV_IndexType index_type, const GV_PQConfig *config) {
    return db_open_locked(filepath, dimension, index_type, &(DbIndexConfig){ .pq = config });
}

GV_Database *db_open_with_lsh_config(const char *filepath, size_t dimension,
                                GV_IndexType index_type, const GV_LSHConfig *config) {
    return db_open_locked(filepath, dimension, index_type, &(DbIndexConfig){ .lsh = config });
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

