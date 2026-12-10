#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "core/memory.h"
#include "search/filter_ops.h"
#include "storage/database.h"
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
    if (sc->residual && filter_eval_metadata(sc->residual, g->metadata[off]) != 1) return 0;
    if (filter_ops_emit(i, &sc->matched, sc->out_indices, sc->max_count, sc->grow, &sc->cap) != 0) {
        sc->failed = 1;
        return 1;
    }
    return 0;
}

/** Scan live vectors matching @p filter under the read lock, through the metadata index when it bounds the filter. */
static int filter_ops_scan(const GV_Database *db, const GV_Filter *filter,
                           size_t *out_indices, size_t max_count, size_t **grow)
{
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    const GV_SoAStorage *storage = db->soa_storage;
    if (!storage) {
        pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
        return -1;
    }
    FilterOpsScan sc = { storage, filter, out_indices, max_count, grow, 0, 0, 0,
                         __atomic_load_n(&db->commit_version, __ATOMIC_SEQ_CST), {0} };
    int exact = 0;
    GV_IdBitmap *bm = db->metadata_index ? filter_build_bitmap(filter, db->metadata_index, &exact) : NULL;
    if (bm) {
        if (exact) sc.residual = NULL;
        gv_id_bitmap_iterate(bm, filter_ops_visit, &sc);
        gv_id_bitmap_free(bm);
    } else {
        for (size_t i = 0; i < storage->count && !sc.failed; i++) filter_ops_visit((uint64_t)i, &sc);
    }
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    return sc.failed ? -1 : sc.matched;
}

/** Parse @p filter_expr and run one scan; returns the match count or -1. */
static int filter_ops_run(const GV_Database *db, const char *filter_expr,
                          size_t *out_indices, size_t max_count, size_t **grow)
{
    GV_Filter *filter = filter_parse(filter_expr);
    if (!filter) return -1;
    int n = filter_ops_scan(db, filter, out_indices, max_count, grow);
    filter_destroy(filter);
    return n;
}

int db_delete_by_filter(GV_Database *db, const char *filter_expr)
{
    if (!db || !filter_expr) return -1;

    size_t *indices = NULL;
    int count = filter_ops_run(db, filter_expr, NULL, 0, &indices);
    if (count <= 0) {
        gv_free(indices);
        return count;
    }

    int deleted = 0;
    for (int i = count - 1; i >= 0; i--) {
        if (db_delete_vector_by_index(db, indices[i]) == 0) deleted++;
    }
    gv_free(indices);
    return deleted;
}

int db_update_by_filter(GV_Database *db, const char *filter_expr,
                            const float *new_data, size_t dimension)
{
    if (!db || !filter_expr || !new_data || dimension == 0) return -1;

    size_t *indices = NULL;
    int count = filter_ops_run(db, filter_expr, NULL, 0, &indices);
    if (count <= 0) {
        gv_free(indices);
        return count;
    }

    int updated = 0;
    for (int i = 0; i < count; i++) {
        if (db_update_vector(db, indices[i], new_data, dimension) == 0) updated++;
    }
    gv_free(indices);
    return updated;
}

int db_update_metadata_by_filter(GV_Database *db, const char *filter_expr,
                                     const char *const *metadata_keys,
                                     const char *const *metadata_values,
                                     size_t metadata_count)
{
    if (!db || !filter_expr) return -1;
    if (metadata_count > 0 && (!metadata_keys || !metadata_values)) return -1;

    size_t *indices = NULL;
    int count = filter_ops_run(db, filter_expr, NULL, 0, &indices);
    if (count <= 0) {
        gv_free(indices);
        return count;
    }

    int updated = 0;
    for (int i = 0; i < count; i++) {
        if (db_update_vector_metadata(db, indices[i], metadata_keys, metadata_values,
                                      metadata_count) == 0) {
            updated++;
        }
    }
    gv_free(indices);
    return updated;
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
