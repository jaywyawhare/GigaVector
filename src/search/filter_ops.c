#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "core/memory.h"
#include "search/filter_ops.h"
#include "storage/database.h"
#include "storage/db_internal.h"
#include "search/filter.h"
#include "core/types.h"
#include "storage/soa_storage.h"

/** @brief Record one match: count it, store up to @p max_count indices, append to @p grow when non-NULL. */
static int filter_ops_emit(size_t i, int *matched, size_t *out_indices, size_t max_count,
                           size_t **grow, size_t *cap) {
    if (out_indices && (size_t)*matched < max_count) out_indices[*matched] = i;
    if (grow) {
        if ((size_t)*matched == *cap) {
            size_t ncap = *cap ? *cap * 2 : 64;
            size_t *n = (size_t *)gv_realloc(*grow, ncap * sizeof(size_t));
            if (!n) {
                gv_free(*grow);
                *grow = NULL;
                return -1;
            }
            *grow = n;
            *cap = ncap;
        }
        (*grow)[*matched] = i;
    }
    (*matched)++;
    return 0;
}

typedef struct {
    const GV_SoAStorage *storage;
    const GV_Filter *residual;
    size_t *out_indices;
    size_t max_count;
    size_t **grow;
    size_t cap;
    int matched;
    int failed;
    uint64_t snapshot;
    GV_SoACursor cursor;
} FilterOpsScan;

static int filter_ops_visit(uint64_t id, void *ctx) {
    FilterOpsScan *sc = (FilterOpsScan *)ctx;
    size_t i = (size_t)id;
    if (i >= sc->storage->count) return 0;
    size_t off;
    const GV_SoASegment *g = soa_storage_cursor(sc->storage, &sc->cursor, i, &off);
    if (g->deleted[off]) return 0;
    if (sc->snapshot != 0) {
        uint64_t dv = g->delete_version[off];
        if (g->create_version[off] > sc->snapshot || (dv != 0 && dv <= sc->snapshot)) return 0;
    }
    if (sc->residual && filter_eval_metadata(sc->residual, soa_storage_get_metadata(sc->storage, i)) != 1) return 0;
    if (filter_ops_emit(i, &sc->matched, sc->out_indices, sc->max_count, sc->grow, &sc->cap) != 0) {
        sc->failed = 1;
        return 1;
    }
    return 0;
}

/** @brief Collect live rows matching @p filter, through the metadata index when it bounds the filter; caller holds a db lock. */
static int filter_ops_scan_locked(const GV_Database *db, const GV_Filter *filter,
                                  size_t *out_indices, size_t max_count, size_t **grow)
{
    const GV_SoAStorage *storage = db->soa_storage;
    if (!storage) return -1;
    FilterOpsScan sc = { storage, filter, out_indices, max_count, grow, 0, 0, 0,
                         __atomic_load_n(&db->commit_version, __ATOMIC_SEQ_CST), {0} };
    int exact = 0;
    GV_IdBitmap *bm = db->metadata_index ? gv_filter_build_bitmap_rows(filter, db->metadata_index, storage, &exact) : NULL;
    if (bm) {
        if (exact) sc.residual = NULL;
        gv_id_bitmap_iterate(bm, filter_ops_visit, &sc);
        gv_id_bitmap_free(bm);
    } else {
        for (size_t i = 0; i < storage->count && !sc.failed; i++) filter_ops_visit((uint64_t)i, &sc);
    }
    return sc.failed || gv_pf_damaged(db->snapshot) ? -1 : sc.matched;
}

/** @brief Parse @p filter_expr and run one scan under the read lock; returns the match count or -1. */
static int filter_ops_run(const GV_Database *db, const char *filter_expr,
                          size_t *out_indices, size_t max_count, size_t **grow)
{
    GV_Filter *filter = filter_parse(filter_expr);
    if (!filter) return -1;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    int n = filter_ops_scan_locked(db, filter, out_indices, max_count, grow);
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    filter_destroy(filter);
    return n;
}

typedef enum { FILTER_OPS_DELETE, FILTER_OPS_UPDATE, FILTER_OPS_UPDATE_META } FilterOpsKind;

typedef struct {
    FilterOpsKind kind;
    const float *data;
    size_t dimension;
    const char *const *keys;
    const char *const *values;
    size_t meta_count;
} FilterOpsMutation;

/** @brief Apply @p m to one row; caller holds the write lock. */
static int filter_ops_apply_locked(GV_Database *db, const FilterOpsMutation *m, size_t index)
{
    switch (m->kind) {
    case FILTER_OPS_DELETE:
        return db_delete_vector_by_index_locked(db, index);
    case FILTER_OPS_UPDATE:
        return db_update_vector_locked(db, index, m->data, m->dimension);
    case FILTER_OPS_UPDATE_META:
        return db_update_vector_metadata_locked(db, index, m->keys, m->values, m->meta_count);
    }
    return -1;
}

/** @brief Match and mutate rows under one write lock and WAL batch (no slot renumbering in between), emit changes after unlock; rows changed or -1. */
static int filter_ops_mutate(GV_Database *db, const char *filter_expr, const FilterOpsMutation *m)
{
    GV_Filter *filter = filter_parse(filter_expr);
    if (!filter) return -1;

    size_t *indices = NULL;
    uint64_t *seqs = NULL;
    int changed = 0;
    int emits = m->kind == FILTER_OPS_DELETE || m->kind == FILTER_OPS_UPDATE;
    db_wal_batch_begin();
    pthread_rwlock_wrlock(&db->rwlock);
    int count = filter_ops_scan_locked(db, filter, NULL, 0, &indices);
    if (count > 0 && emits) {
        seqs = (uint64_t *)gv_calloc((size_t)count, sizeof(uint64_t));
        if (!seqs) count = -1;
    }
    if (count > 0) {
        for (int i = 0; i < count; i++) {
            if (filter_ops_apply_locked(db, m, indices[i]) == 0) {
                if (seqs) seqs[changed] = db_cdc_reserve_locked(db);
                indices[changed++] = indices[i];
            }
        }
    }
    pthread_rwlock_unlock(&db->rwlock);
    int durable = db_wal_batch_end();
    filter_destroy(filter);

    if (count < 0 || durable != 0) {
        for (int i = 0; seqs && i < changed; i++) db_cdc_cancel(db, seqs[i]);
        gv_free(seqs);
        gv_free(indices);
        return -1;
    }
    for (int i = 0; seqs && i < changed; i++) {
        if (m->kind == FILTER_OPS_DELETE) {
            db_emit_change_seq(db, seqs[i], GV_CDC_DELETE, GV_EVENT_DELETE, indices[i], NULL, 0);
        } else {
            db_emit_change_seq(db, seqs[i], GV_CDC_UPDATE, GV_EVENT_UPDATE, indices[i], m->data,
                               m->dimension);
        }
    }
    gv_free(seqs);
    gv_free(indices);
    return changed;
}

int db_delete_by_filter(GV_Database *db, const char *filter_expr)
{
    if (!db || !filter_expr) return -1;
    FilterOpsMutation m = { FILTER_OPS_DELETE, NULL, 0, NULL, NULL, 0 };
    return filter_ops_mutate(db, filter_expr, &m);
}

int db_update_by_filter(GV_Database *db, const char *filter_expr,
                            const float *new_data, size_t dimension)
{
    if (!db || !filter_expr || !new_data || dimension == 0 || dimension != db->dimension) return -1;
    FilterOpsMutation m = { FILTER_OPS_UPDATE, new_data, dimension, NULL, NULL, 0 };
    return filter_ops_mutate(db, filter_expr, &m);
}

int db_update_metadata_by_filter(GV_Database *db, const char *filter_expr,
                                     const char *const *metadata_keys,
                                     const char *const *metadata_values,
                                     size_t metadata_count)
{
    if (!db || !filter_expr) return -1;
    if (metadata_count > 0 && (!metadata_keys || !metadata_values)) return -1;
    FilterOpsMutation m = { FILTER_OPS_UPDATE_META, NULL, 0, metadata_keys, metadata_values,
                            metadata_count };
    return filter_ops_mutate(db, filter_expr, &m);
}

int db_count_by_filter(const GV_Database *db, const char *filter_expr)
{
    if (!db || !filter_expr) return -1;
    return filter_ops_run(db, filter_expr, NULL, 0, NULL);
}

int db_find_by_filter(const GV_Database *db, const char *filter_expr,
                          size_t *out_indices, size_t max_count)
{
    if (!db || !filter_expr || !out_indices || max_count == 0) return -1;

    int found = filter_ops_run(db, filter_expr, out_indices, max_count, NULL);
    if (found > 0 && (size_t)found > max_count) return (int)max_count;
    return found;
}
