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
#endif

#include "core/types.h"
#include "core/memory.h"
#include "core/log.h"
#include "core/utils.h"
#include "storage/database.h"
#include "storage/db_internal.h"
#include "storage/tiered_storage.h"
#include "storage/wal.h"
#include "storage/soa_storage.h"
#include "storage/value_store.h"
#include "search/distance.h"
#include "schema/metadata.h"
#include "schema/vector.h"
#include "multimodal/metadata_index.h"
#include "index/hnsw.h"
#include "index/ivfpq.h"
#include "index/kdtree.h"
#include "index/sparse_index.h"
#include "index/flat.h"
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
    uint64_t head_id;
    uint64_t vector_id;
    float   *data;
} DbPendingAppend;

typedef struct {
    GV_Database     *db;
    int              idempotent;
    DbPendingAppend *pending;
    size_t           pending_n;
    size_t           pending_cap;
} DbReplayCtx;

static void db_replay_drop_pending(DbReplayCtx *rc) {
    for (size_t i = 0; i < rc->pending_n; i++) gv_free(rc->pending[i].data);
    gv_free(rc->pending);
    rc->pending = NULL;
    rc->pending_n = rc->pending_cap = 0;
}

/** @brief 1 when inserts into the active index can be applied (trained where training is required). */
static int db_replay_index_ready(const GV_Database *db) {
    switch (db->index_type) {
        case GV_INDEX_TYPE_IVFPQ:         return gv_ivfpq_is_trained(db->hnsw_index) != 0;
        case GV_INDEX_TYPE_IVFFLAT:       return ivfflat_is_trained(db->hnsw_index) != 0;
        case GV_INDEX_TYPE_IVFSQ8:        return ivfsq8_is_trained(db->hnsw_index) != 0;
        case GV_INDEX_TYPE_IVFTURBOQUANT: return ivfturboquant_is_trained(db->hnsw_index) != 0;
        case GV_INDEX_TYPE_PQ:            return pq_is_trained(db->hnsw_index) != 0;
        case GV_INDEX_TYPE_IVFDISK:
            return ivfdisk_is_trained((GV_IVFDiskIndex *)db->hnsw_index) != 0;
        default:                          return 1;
    }
}

/** @brief Apply buffered IVFDISK head appends recorded for row @p vid during recovery. */
static int db_replay_flush_pending(DbReplayCtx *rc, size_t vid) {
    GV_Database *db = rc->db;
    size_t keep = 0;
    int status = 0;
    for (size_t i = 0; i < rc->pending_n; i++) {
        DbPendingAppend *p = &rc->pending[i];
        if (p->vector_id == (uint64_t)vid && status == 0) {
            if (ivfdisk_insert_to_head((GV_IVFDiskIndex *)db->hnsw_index, p->head_id, p->data,
                                       db->dimension, vid) != 0) {
                status = -1;
            }
            gv_free(p->data);
        } else if (p->vector_id > (uint64_t)vid) {
            rc->pending[keep++] = *p;
        } else {
            gv_free(p->data);
        }
    }
    rc->pending_n = keep;
    return status;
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
        status = db_insert_locked(db, zero, db->dimension, NULL, NULL, 0, 0, NULL, &placed);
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
        status = db_insert_locked(db, data, dimension, keys, values, count, rc->idempotent,
                                  &owed, &placed);
        if (status == 0 && slot != GV_WAL_SLOT_NONE && placed != (size_t)slot) {
            GV_LOG_ERROR("WAL replay: insert for slot %llu landed at %zu",
                         (unsigned long long)slot, placed);
            (void)db_delete_slot_locked(db, placed);
            status = -1;
        }
    }
    if (status == 0 && !rc->idempotent && db->index_type == GV_INDEX_TYPE_IVFDISK) {
        status = db_replay_flush_pending(rc, placed);
        if (status != 0) (void)db_delete_slot_locked(db, placed);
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
    }
    return 0;
}

static int db_wal_apply_update(void *ctx, size_t vector_index, const float *data,
                               size_t dimension, const char *const *keys,
                               const char *const *values, size_t count) {
    DbReplayCtx *rc = (DbReplayCtx *)ctx;
    GV_Database *db = rc->db;
    if (data == NULL || dimension != db->dimension) return -1;
    if (db_update_vector(db, vector_index, data, dimension) != 0) {
        GV_LOG_WARN("WAL replay: update of slot %zu skipped (absent or deleted)", vector_index);
        return 0;
    }
    if (count > 0 && db_update_vector_metadata(db, vector_index, keys, values, count) != 0) {
        GV_LOG_WARN("WAL replay: metadata update of slot %zu skipped", vector_index);
    }
    return 0;
}

static int db_wal_apply_ivfdisk_append(void *ctx, uint64_t head_id, uint64_t vector_id,
                                       const float *data, size_t dimension) {
    DbReplayCtx *rc = (DbReplayCtx *)ctx;
    GV_Database *db = rc->db;
    if (rc->idempotent) return 0;
    if (db->index_type != GV_INDEX_TYPE_IVFDISK || db->hnsw_index == NULL || data == NULL ||
        dimension != db->dimension || !db_replay_index_ready(db)) {
        return -1;
    }
    pthread_rwlock_wrlock(&db->rwlock);
    size_t cur = db_slot_count(db);
    int status = 0;
    if (vector_id < (uint64_t)cur) {
        if (!soa_storage_is_deleted(db->soa_storage, (size_t)vector_id)) {
            status = ivfdisk_insert_to_head((GV_IVFDiskIndex *)db->hnsw_index, head_id, data,
                                            dimension, (size_t)vector_id);
        }
        pthread_rwlock_unlock(&db->rwlock);
        return status;
    }
    pthread_rwlock_unlock(&db->rwlock);

    if (rc->pending_n == rc->pending_cap) {
        size_t cap = rc->pending_cap ? rc->pending_cap * 2 : 8;
        DbPendingAppend *grown = (DbPendingAppend *)gv_realloc(rc->pending, cap * sizeof(*grown));
        if (grown == NULL) return -1;
        rc->pending = grown;
        rc->pending_cap = cap;
    }
    float *copy = (float *)gv_alloc(dimension * sizeof(float));
    if (copy == NULL) return -1;
    memcpy(copy, data, dimension * sizeof(float));
    rc->pending[rc->pending_n++] = (DbPendingAppend){ head_id, vector_id, copy };
    return 0;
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
    db_wal_apply_sparse_insert, db_wal_apply_sparse_meta
};

GV_IndexType index_suggest(size_t dimension, size_t expected_count) {
    return index_suggest_with_budget(dimension, expected_count, 0, 0);
}

size_t index_suggest_bytes_per_vector(size_t dimension, size_t metadata_bytes_per_vector) {
    size_t meta = metadata_bytes_per_vector ? metadata_bytes_per_vector
                                            : GV_INDEX_SUGGEST_METADATA_OVERHEAD;
    return dimension * sizeof(float) + meta;
}

int db_replay_wal(GV_Database *db) {
    if (db == NULL || db->wal_path == NULL) {
        return 0;
    }
    if (access(db->wal_path, F_OK) != 0) {
        return 0;
    }
    if (db->wal != NULL) {
        wal_close(db->wal);
        db->wal = NULL;
    }

    DbReplayCtx rc = { db, 0, NULL, 0, 0 };
    int hnsw = db->index_type == GV_INDEX_TYPE_HNSW && db->hnsw_index != NULL;
    int prev_defer = db_set_hnsw_defer_link(hnsw);
    db->wal_replaying = 1;
    int status = wal_replay_ops(db->wal_path, db->dimension, &db_replay_ops, &rc,
                                (uint32_t)db->index_type);
    db->wal_replaying = 0;
    (void)db_set_hnsw_defer_link(prev_defer);
    if (hnsw && gv_hnsw_link_vectors(db->hnsw_index, NULL, 0, 0) != 0) {
        GV_LOG_WARN("db_replay_wal: some replayed HNSW nodes stay pending for a later link");
    }
    if (rc.pending_n > 0) {
        GV_LOG_WARN("db_replay_wal: %zu IVFDISK head append(s) without a matching insert dropped",
                    rc.pending_n);
    }
    db_replay_drop_pending(&rc);
    if (status != 0) {
        GV_LOG_ERROR("db_replay_wal: WAL replay of '%s' failed - recovery incomplete",
                     db->wal_path);
        return -1;
    }
    db_refresh_count(db);

    db->wal = wal_open_gen(db->wal_path, db->dimension, (uint32_t)db->index_type, db->checkpoint_gen);
    if (db->wal == NULL) {
        GV_LOG_ERROR("db_replay_wal: wal_open failed for '%s' (errno=%d)", db->wal_path, errno);
        return -1;
    }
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

    pthread_rwlock_wrlock(&db->rwlock);
    pthread_mutex_lock(&db->wal_mutex);
    if (db->wal) {
        wal_close(db->wal);
        db->wal = NULL;
    }
    gv_free(db->wal_path);
    db->wal_path = new_path;
    int rc = 0;
    if (new_path != NULL) {
        db->wal = wal_open_gen(db->wal_path, db->dimension, (uint32_t)db->index_type, db->checkpoint_gen);
        if (db->wal == NULL) {
            GV_LOG_ERROR("db_set_wal: wal_open failed for '%s' (errno=%d)", wal_path, errno);
            gv_free(db->wal_path);
            db->wal_path = NULL;
            rc = -1;
        }
    }
    pthread_mutex_unlock(&db->wal_mutex);
    pthread_rwlock_unlock(&db->rwlock);
    return rc;
}

void db_disable_wal(GV_Database *db) {
    if (db == NULL) {
        return;
    }
    pthread_rwlock_wrlock(&db->rwlock);
    pthread_mutex_lock(&db->wal_mutex);
    if (db->wal) {
        wal_close(db->wal);
        db->wal = NULL;
    }
    gv_free(db->wal_path);
    db->wal_path = NULL;
    pthread_mutex_unlock(&db->wal_mutex);
    pthread_rwlock_unlock(&db->rwlock);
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

    DbReplayCtx rc = { db, 1, NULL, 0, 0 };
    db_wal_batch_begin();
    int status = wal_apply_record_ops(record, len, 1, db->dimension, &db_replay_ops, &rc);
    if (db_wal_batch_end() != 0 && status == 0) status = -1;
    db_replay_drop_pending(&rc);
    return status;
}

struct db_compact_id_remap_ctx {
    GV_PointIDMap *dst;
    const size_t  *index_map;
    size_t         old_count;
    int            failed;
};

static int db_compact_remap_id_cb(const char *id, size_t old_index, void *vctx) {
    struct db_compact_id_remap_ctx *ctx = (struct db_compact_id_remap_ctx *)vctx;
    if (old_index < ctx->old_count) {
        size_t new_index = ctx->index_map[old_index];
        if (new_index != (size_t)-1 && point_id_set(ctx->dst, id, new_index) != 0) {
            ctx->failed = 1;
            return 1;
        }
    }
    return 0;
}

/** @brief Worker count for the post-compaction HNSW rebuild. */
static size_t db_compact_threads(void) {
#if defined(_SC_NPROCESSORS_ONLN)
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (size_t)n : 1;
#else
    return 4;
#endif
}

/** @brief Build a fresh index of the database's type over the compacted @p soa (old index untouched). */
static int db_compact_build_index(GV_Database *db, GV_SoAStorage *soa, void **out_index,
                                  GV_KDNode **out_root) {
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
            void *idx = gv_hnsw_create(db->dimension, &cfg, soa);
            if (idx == NULL) return -1;
            if (gv_hnsw_build_parallel(idx, db_compact_threads()) != 0) {
                gv_hnsw_destroy(idx);
                return -1;
            }
            *out_index = idx;
            return 0;
        }
        case GV_INDEX_TYPE_FLAT: {
            GV_FlatConfig cfg;
            if (flat_get_config(db->hnsw_index, &cfg) != 0) return -1;
            *out_index = flat_create(db->dimension, &cfg, soa);
            return *out_index != NULL ? 0 : -1;
        }
        case GV_INDEX_TYPE_LSH: {
            GV_LSHConfig cfg;
            if (lsh_get_config(db->hnsw_index, &cfg) != 0) return -1;
            void *idx = lsh_create(db->dimension, &cfg, soa);
            if (idx == NULL) return -1;
            if (lsh_index_storage_rows(idx) != 0) {
                lsh_destroy(idx);
                return -1;
            }
            *out_index = idx;
            return 0;
        }
        case GV_INDEX_TYPE_RABITQ: {
            GV_RaBitQConfig cfg;
            if (rabitq_get_config(db->hnsw_index, &cfg) != 0) return -1;
            void *idx = rabitq_create(db->dimension, &cfg, soa);
            if (idx == NULL) return -1;
            if (rabitq_index_storage_rows(idx) != 0) {
                rabitq_destroy(idx);
                return -1;
            }
            *out_index = idx;
            return 0;
        }
        default:
            return -1;
    }
}

/** @brief Destroy an index of the database's type (pointer-based types only). */
static void db_compact_destroy_typed(GV_IndexType type, void *index) {
    if (index == NULL) return;
    switch (type) {
        case GV_INDEX_TYPE_HNSW:   gv_hnsw_destroy(index); break;
        case GV_INDEX_TYPE_FLAT:   flat_destroy(index); break;
        case GV_INDEX_TYPE_LSH:    lsh_destroy(index); break;
        case GV_INDEX_TYPE_RABITQ: rabitq_destroy(index); break;
        default: break;
    }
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

/** @brief Destroy the database's current (pre-compaction) index. */
static void db_compact_destroy_index(GV_Database *db) {
    if (db->index_type == GV_INDEX_TYPE_KDTREE) {
        kdtree_destroy_recursive(db->root);
        db->root = NULL;
        return;
    }
    db_compact_destroy_typed(db->index_type, db->hnsw_index);
    db->hnsw_index = NULL;
}

int db_compact_soa_storage_locked(GV_Database *db) {
    if (db == NULL || db_row_store(db) == NULL) {
        return -1;
    }
    GV_SoAStorage *old = db_row_store(db);
    if (old->deleted_count == 0) {
        return 0;
    }
    if (!db_compact_supported(db)) {
        return -1;
    }

    size_t old_count = old->count;
    size_t *index_map = (size_t *)gv_alloc((old_count ? old_count : 1) * sizeof(size_t));
    if (index_map == NULL) return -1;

    GV_SoAStorage *fresh = soa_storage_compact_copy(old, db, index_map);
    void *new_index = NULL;
    GV_KDNode *new_root = NULL;
    GV_MetadataIndex *new_meta = NULL;
    GV_PointIDMap *new_ids = NULL;
    int ok = fresh != NULL && db_compact_build_index(db, fresh, &new_index, &new_root) == 0;

    if (ok && db->metadata_index != NULL) {
        new_meta = metadata_index_create();
        ok = new_meta != NULL;
        for (size_t i = 0; ok && i < fresh->count; ++i) {
            for (GV_Metadata *m = soa_storage_get_metadata(fresh, i); m != NULL; m = m->next) {
                if (metadata_index_add(new_meta, m->key, m->value, i) != 0) {
                    ok = 0;
                    break;
                }
            }
        }
    }
    if (ok && db->id_map != NULL && point_id_count(db->id_map) > 0) {
        new_ids = point_id_create(point_id_count(db->id_map));
        struct db_compact_id_remap_ctx ctx = { new_ids, index_map, old_count, 0 };
        if (new_ids != NULL) point_id_iterate(db->id_map, db_compact_remap_id_cb, &ctx);
        ok = new_ids != NULL && !ctx.failed;
    }

    if (!ok) {
        if (new_ids != NULL) point_id_destroy(new_ids);
        if (new_meta != NULL) metadata_index_destroy(new_meta);
        if (new_root != NULL) kdtree_destroy_recursive(new_root);
        db_compact_destroy_typed(db->index_type, new_index);
        if (fresh != NULL) soa_storage_destroy(fresh);
        gv_free(index_map);
        return -1;
    }

    GV_SoAStorage *old_db_soa = db->soa_storage;
    db_compact_destroy_index(db);
    db->root = new_root;
    if (db->index_type != GV_INDEX_TYPE_KDTREE) db->hnsw_index = new_index;
    db->soa_storage = fresh;
    if (old_db_soa != NULL) soa_storage_destroy(old_db_soa);
    if (new_meta != NULL) {
        metadata_index_destroy(db->metadata_index);
        db->metadata_index = new_meta;
    }
    if (new_ids != NULL) {
        point_id_destroy(db->id_map);
        db->id_map = new_ids;
    }
    if (db->tiered_storage != NULL &&
        tiered_storage_remap(db->tiered_storage, index_map, old_count, fresh->count) != 0) {
        GV_LOG_WARN("db_compact: tier state remap failed - tier history reset");
        tiered_storage_destroy(db->tiered_storage);
        db->tiered_storage = tiered_storage_create(fresh->count);
        if (db->tiered_storage == NULL) db->tiering_enabled = 0;
    }
    gv_free(index_map);
    db->generation += 1;
    __atomic_add_fetch(&db->compaction_epoch, 1, __ATOMIC_SEQ_CST);
    db_refresh_count(db);

    if (db->filepath != NULL && db_save_locked(db, db->filepath) != 0) {
        GV_LOG_ERROR("db_compact: checkpoint after compaction failed - WAL rejects writes until the next save");
        pthread_mutex_lock(&db->wal_mutex);
        wal_poison(db->wal);
        pthread_mutex_unlock(&db->wal_mutex);
        return -1;
    }
    if (db->filepath == NULL && db->wal != NULL) {
        pthread_mutex_lock(&db->wal_mutex);
        int trc = wal_truncate(db->wal);
        pthread_mutex_unlock(&db->wal_mutex);
        if (trc != 0) {
            GV_LOG_ERROR("db_compact: WAL truncate after compaction failed - WAL now rejects writes");
            return -1;
        }
    }
    return 0;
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

static int db_compact_wal(GV_Database *db) {
    if (db == NULL || db->wal == NULL || db->filepath == NULL) {
        return 0;
    }
    if (wal_size(db->wal) < (uint64_t)db->wal_compaction_threshold) {
        return 0;
    }
    return db_save_locked(db, db->filepath);
}

int db_value_store_enable(GV_Database *db, const char *path) {
    if (!db || !path) return -1;
    if (db->value_store) return 0; /* already enabled */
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

int db_compact(GV_Database *db) {
    if (db == NULL) {
        return -1;
    }

    size_t arena_mark = gv_tls_arena_mark();

    pthread_rwlock_wrlock(&db->rwlock);

    GV_SoAStorage *rows = db_row_store(db);
    if (rows != NULL && db_compact_supported(db)) {
        double deleted_ratio = (rows->count > 0) ?
            (double)rows->deleted_count / (double)rows->count : 0.0;

        if (deleted_ratio >= db->deleted_ratio_threshold) {
            (void)db_compact_soa_storage_locked(db);
        }
    }

    db_compact_wal(db);

    if (db->index_type == GV_INDEX_TYPE_IVFDISK && db->hnsw_index != NULL) {
        ivfdisk_head_checkpoint_if_needed((GV_IVFDiskIndex *)db->hnsw_index);
        GV_IVFDiskMaintenanceConfig mcfg;
        ivfdisk_maintenance_config_init(&mcfg);
        ivfdisk_maintenance_run((GV_IVFDiskIndex *)db->hnsw_index, &mcfg, NULL);
    }

    /* Scrub tombstoned ids from the Vamana adjacency lists under churn. */
    if (db->index_type == GV_INDEX_TYPE_DISKANN && db->hnsw_index != NULL) {
        diskann_consolidate((GV_DiskANNIndex *)db->hnsw_index);
    }

    pthread_rwlock_unlock(&db->rwlock);
    gv_tls_arena_rewind(arena_mark);
    return 0;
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
        return 0; /* Already running */
    }

    db->compaction_running = 1;
    int result = pthread_create(&db->compaction_thread, NULL,
                                db_compaction_thread, db);

    pthread_mutex_unlock(&db->compaction_mutex);

    if (result != 0) {
        db->compaction_running = 0;
        return -1;
    }

    return 0;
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
    pthread_cond_signal(&db->compaction_cond); /* Wake up thread to check new interval */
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

