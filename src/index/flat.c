#include <math.h>
#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "index/flat.h"
#include "search/distance.h"
#include "schema/vector.h"
#include "schema/metadata.h"
#include "storage/soa_storage.h"
#include "storage/db_index_ops.h"
#include "core/utils.h"
#include "core/heap.h"

typedef struct {
    size_t dimension;
    GV_FlatConfig config;
    GV_SoAStorage *storage;
    int owns_storage;
} GV_FlatIndex;

typedef struct { float dist; size_t idx; } GV_FlatHeapItem;
GV_HEAP_DEFINE(flat_heap, GV_FlatHeapItem)

#define FLAT_PAR_MIN_FLOATS  ((size_t)1 << 21)
#define FLAT_PAR_TASK_FLOATS ((size_t)1 << 17)
#define FLAT_PAR_MAX_TASKS   ((size_t)128)
#define FLAT_PAR_ROWS_PER_HIT 256u
#define FLAT_PAR_ALONE        16u

typedef struct {
    const GV_FlatIndex *idx;
    const GV_Vector *query;
    GV_DistanceType type;
    const char *key;               /**< Metadata filter, NULL for none. */
    const char *value;
    const float *radius;           /**< NULL for a k-NN scan. */
} GV_FlatScan;

/** Hits of one row range. */
typedef struct {
    GV_FlatHeapItem *heap;
    size_t size;
    size_t cap;
    int logged;                    /**< Keep every item the heap took, in row order. */
    int failed;
    GV_FlatHeapItem *log;
    size_t log_size;
    size_t log_cap;
    size_t live;                   /**< Rows scored in fours. */
    size_t last[4];                /**< The newest of them, at (n-th row) % 4. */
} GV_FlatPart;

typedef struct {
    const GV_FlatScan *scan;
    GV_FlatPart *parts;
    size_t step;
} GV_FlatJob;

static size_t g_flat_scans;
static unsigned g_flat_crowd;
static size_t g_flat_refused;


void *flat_create(size_t dimension, const GV_FlatConfig *config, GV_SoAStorage *soa_storage) {
    if (dimension == 0) return NULL;

    GV_FlatIndex *idx = (GV_FlatIndex *)gv_calloc(1, sizeof(GV_FlatIndex));
    if (!idx) return NULL;

    idx->dimension = dimension;
    if (config) {
        idx->config = *config;
    } else {
        idx->config.use_simd = 1;
    }

    if (soa_storage) {
        idx->storage = soa_storage;
        idx->owns_storage = 0;
    } else {
        idx->storage = soa_storage_create(dimension, 0);
        if (!idx->storage) {
            gv_free(idx);
            return NULL;
        }
        idx->owns_storage = 1;
    }

    return idx;
}

int flat_insert(void *index, GV_Vector *vector) {
    if (!index || !vector) return -1;
    GV_FlatIndex *idx = (GV_FlatIndex *)index;

    if (vector->dimension != idx->dimension) return -1;

    size_t vi = soa_storage_add(idx->storage, vector->data, vector->metadata);
    if (vi == (size_t)-1) return -1;

    vector->metadata = NULL;
    vector_destroy(vector);
    return 0;
}


/** @brief Write the heap to @p results nearest first, with owned vectors when @p copy_vectors is set. */
static void flat_emit(const GV_FlatIndex *idx, GV_FlatHeapItem *heap, size_t heap_size,
                      GV_SearchResult *results, int copy_vectors) {
    for (int i = (int)heap_size - 1; i >= 0; i--) {
        size_t vi = heap[0].idx;
        float dist = heap[0].dist;

        results[i].distance = dist;
        results[i].is_sparse = 0;
        results[i].sparse_vector = NULL;
        results[i].id = vi;
        results[i].vector = NULL;

        if (copy_vectors) {
            GV_Vector *copy = vector_create_from_data(idx->dimension, soa_storage_get_data(idx->storage, vi));
            if (copy) copy->metadata = metadata_copy(soa_storage_get_metadata(idx->storage, vi));
            results[i].vector = copy;
        }

        heap[0] = heap[heap_size - 1];
        heap_size--;
        if (heap_size > 0) {
            flat_heap_sift_down(heap, heap_size, 0);
        }
    }
}

/** @brief Offer row @p row to the heap of @p part. */
static void flat_offer(GV_FlatPart *part, float dist, size_t row) {
    if (part->size == part->cap && !(dist < part->heap[0].dist)) return;
    GV_FlatHeapItem item = { dist, row };
    if (part->logged) {
        if (part->log_size == part->log_cap) {
            size_t cap = part->log_cap ? part->log_cap * 2 : 64;
            GV_FlatHeapItem *log = (GV_FlatHeapItem *)gv_realloc(part->log, cap * sizeof(*log));
            if (log == NULL) {
                part->failed = 1;
                return;
            }
            part->log = log;
            part->log_cap = cap;
        }
        if (isnan(dist)) part->failed = 1;
        part->log[part->log_size++] = item;
    }
    flat_heap_push(part->heap, &part->size, part->cap, item);
}

/** @brief Distance of one row, by the scalar kernel when the index asks for it. */
static float flat_distance(const GV_FlatScan *sc, const float *row) {
    GV_Vector v = { .dimension = sc->idx->dimension, .data = (float *)row };
    return sc->idx->config.use_simd ? distance(sc->query, &v, sc->type) : distance_scalar(sc->query, &v, sc->type);
}

/** @brief Score @p n (1 to 4) rows with the four-row kernel. */
static void flat_offer_four(const GV_FlatScan *sc, GV_FlatPart *part, const float *const *rows, const size_t *ids,
                            size_t n) {
    float d[4];
    gv_distance_batch4(sc->query->data, rows[0], rows[n > 1 ? 1 : 0], rows[n > 2 ? 2 : 0], rows[n > 3 ? 3 : 0],
                       sc->idx->dimension, sc->type, &d[0], &d[1], &d[2], &d[3]);
    for (size_t r = 0; r < n; r++) flat_offer(part, d[r], ids[r]);
}

/** @brief Scan the live rows of [@p lo, @p hi) that pass the filter into @p part. */
static void flat_scan_range(const GV_FlatScan *sc, size_t lo, size_t hi, GV_FlatPart *part) {
    const GV_SoAStorage *st = sc->idx->storage;
    size_t dim = sc->idx->dimension, run = 0, bi = 0, ids[4];
    int fours = sc->idx->config.use_simd && sc->radius == NULL;
    const float *rows[4];
    for (size_t i = lo; i < hi; i += run) {
        size_t off;
        const GV_SoASegment *g = soa_storage_seg(st, i, &off);
        if (soa_storage_run(st, i, &run) == NULL) break;
        if (run > hi - i) run = hi - i;
        for (size_t r = 0; r < run; r++, off++) {
            if (g->deleted[off]) continue;
            if (sc->key && !metadata_match(soa_storage_get_metadata(st, i + r), sc->key, sc->value)) continue;
            const float *row = g->data + off * dim;
            if (!fours) {
                float d = flat_distance(sc, row);
                if (sc->radius == NULL || d <= *sc->radius) flat_offer(part, d, i + r);
                continue;
            }
            part->last[part->live++ % 4] = i + r;
            ids[bi] = i + r;
            rows[bi] = row;
            if (++bi == 4) {
                flat_offer_four(sc, part, rows, ids, 4);
                bi = 0;
            }
        }
    }
    if (part->logged) {
        if (bi > 0) flat_offer_four(sc, part, rows, ids, bi);
        return;
    }
    for (size_t r = 0; r < bi; r++) flat_offer(part, flat_distance(sc, rows[r]), ids[r]);
}

/** @brief Pool task: scan one range into its own part. */
static void flat_scan_task(void *ctx, size_t t) {
    const GV_FlatJob *job = (const GV_FlatJob *)ctx;
    GV_FlatPart *part = &job->parts[t];
    size_t count = job->scan->idx->storage->count, lo = t * job->step;
    size_t hi = count - lo < job->step ? count : lo + job->step;
    if (part->cap > hi - lo) part->cap = hi - lo;
    part->heap = (GV_FlatHeapItem *)gv_alloc(part->cap * sizeof(*part->heap));
    if (part->heap == NULL) {
        part->failed = 1;
        return;
    }
    flat_scan_range(job->scan, lo, hi, part);
    gv_free(part->heap);
    part->heap = NULL;
}

/**
 * @brief Push the logs of @p n parts to @p out in row order, which leaves it as one scan would. The last rows
 *        of a scan that do not fill a group of four are scored one by one there, so they are here.
 */
static void flat_merge(const GV_FlatScan *sc, const GV_FlatPart *parts, size_t n, GV_FlatPart *out) {
    size_t live = 0, tail[3], left, first = SIZE_MAX;
    for (size_t t = 0; t < n; t++) live += parts[t].live;
    left = live % 4;
    for (size_t t = n, need = left; t-- > 0 && need > 0;) {
        for (size_t j = parts[t].live, seen = 0; j > 0 && seen < 3 && need > 0; seen++) {
            first = tail[--need] = parts[t].last[--j % 4];
        }
    }
    for (size_t t = 0; t < n; t++) {
        for (size_t j = 0; j < parts[t].log_size && parts[t].log[j].idx < first; j++) {
            flat_offer(out, parts[t].log[j].dist, parts[t].log[j].idx);
        }
    }
    for (size_t j = 0; j < left; j++) {
        flat_offer(out, flat_distance(sc, soa_storage_row(sc->idx->storage, tail[j])), tail[j]);
    }
}

/** @brief Scan on the worker pool into @p out, with the result of one scan; 0, or -1 with @p out untouched. */
static int flat_scan_parallel(const GV_FlatScan *sc, GV_FlatPart *out) {
    size_t count = sc->idx->storage->count, dim = sc->idx->dimension;
    size_t step = dim < FLAT_PAR_TASK_FLOATS ? FLAT_PAR_TASK_FLOATS / dim : 1;
    if (step < (count + FLAT_PAR_MAX_TASKS - 1) / FLAT_PAR_MAX_TASKS) {
        step = (count + FLAT_PAR_MAX_TASKS - 1) / FLAT_PAR_MAX_TASKS;
    }
    size_t n = (count + step - 1) / step;
    GV_FlatPart *parts = (GV_FlatPart *)gv_calloc(n, sizeof(*parts));
    if (parts == NULL) return -1;
    for (size_t t = 0; t < n; t++) {
        parts[t].cap = out->cap;
        parts[t].logged = 1;
    }
    GV_FlatJob job = { sc, parts, step };
    gv_search_pool_run(n, flat_scan_task, &job);
    int rc = 0;
    for (size_t t = 0; t < n; t++) if (parts[t].failed) rc = -1;
    if (rc == 0) flat_merge(sc, parts, n, out);
    for (size_t t = 0; t < n; t++) gv_free(parts[t].log);
    gv_free(parts);
    return rc;
}

/** @brief 1 when none of the last FLAT_PAR_ALONE scans overlapped one of @p others or kept the pool from a job. */
static int flat_scan_alone(size_t others) {
    size_t refused = gv_search_pool_refused();
    if (__atomic_exchange_n(&g_flat_refused, refused, __ATOMIC_RELAXED) != refused) others++;
    unsigned left = __atomic_load_n(&g_flat_crowd, __ATOMIC_RELAXED);
    if (others == 0 && left == 0) return 1;
    __atomic_store_n(&g_flat_crowd, others != 0 ? FLAT_PAR_ALONE : left - 1, __ATOMIC_RELAXED);
    return 0;
}

/** @brief Scan every row into @p out, on several cores when it is large and scans are not running side by side. */
static void flat_scan(const GV_FlatScan *sc, GV_FlatPart *out) {
    const GV_SoAStorage *st = sc->idx->storage;
    int alone = flat_scan_alone(__atomic_fetch_add(&g_flat_scans, 1, __ATOMIC_RELAXED));
    if (!alone || st->count < FLAT_PAR_MIN_FLOATS / sc->idx->dimension ||
        st->count / FLAT_PAR_ROWS_PER_HIT < out->cap || gv_pf_pending(st->pf) || flat_scan_parallel(sc, out) != 0) {
        flat_scan_range(sc, 0, st->count, out);
    }
    __atomic_fetch_sub(&g_flat_scans, 1, __ATOMIC_RELAXED);
}

/** @brief Shared body of the searches: the @p cap nearest rows, within @p radius when it is given. */
static int flat_run(const GV_FlatIndex *idx, const GV_Vector *query, size_t cap, const float *radius,
                    GV_SearchResult *results, GV_DistanceType type, const char *key, const char *value,
                    int copy_vectors) {
    size_t count = idx->storage->count;
    if (query->dimension != idx->dimension || (unsigned)type > GV_DISTANCE_JACCARD) return -1;
    if (cap == 0 || count == 0) return 0;
    if (cap > count) cap = count;
    GV_FlatPart out = { .cap = cap };
    out.heap = (GV_FlatHeapItem *)gv_alloc(cap * sizeof(*out.heap));
    if (out.heap == NULL) return -1;
    GV_FlatScan sc = { idx, query, type, value ? key : NULL, value, radius };
    flat_scan(&sc, &out);
    flat_emit(idx, out.heap, out.size, results, copy_vectors);
    gv_free(out.heap);
    return (int)out.size;
}

int flat_search(void *index, const GV_Vector *query, size_t k,
                   GV_SearchResult *results, GV_DistanceType distance_type,
                   const char *filter_key, const char *filter_value) {
    if (!index || !query || !results) return -1;
    return flat_run((const GV_FlatIndex *)index, query, k, NULL, results, distance_type, filter_key, filter_value, 1);
}

int flat_search_scored(void *index, const GV_Vector *query, size_t k,
                   GV_SearchResult *results, GV_DistanceType distance_type,
                   const char *filter_key, const char *filter_value) {
    if (!index || !query || !results) return -1;
    return flat_run((const GV_FlatIndex *)index, query, k, NULL, results, distance_type, filter_key, filter_value, 0);
}

int flat_range_search(void *index, const GV_Vector *query, float radius,
                         GV_SearchResult *results, size_t max_results,
                         GV_DistanceType distance_type,
                         const char *filter_key, const char *filter_value) {
    if (!index || !query || !results || isnan(radius) ||
        (radius < 0.0f && distance_type != GV_DISTANCE_DOT_PRODUCT)) return -1;
    return flat_run((const GV_FlatIndex *)index, query, max_results, &radius, results, distance_type, filter_key,
                    filter_value, 1);
}

void flat_destroy(void *index) {
    if (!index) return;
    GV_FlatIndex *idx = (GV_FlatIndex *)index;
    if (idx->owns_storage && idx->storage) {
        soa_storage_destroy(idx->storage);
    }
    gv_free(idx);
}

size_t flat_count(const void *index) {
    if (!index) return 0;
    return soa_storage_count(((const GV_FlatIndex *)index)->storage);
}

int flat_delete(void *index, size_t vector_index) {
    if (!index) return -1;
    GV_FlatIndex *idx = (GV_FlatIndex *)index;
    return soa_storage_mark_deleted(idx->storage, vector_index);
}

int flat_update(void *index, size_t vector_index, const float *new_data, size_t dimension) {
    if (!index || !new_data) return -1;
    GV_FlatIndex *idx = (GV_FlatIndex *)index;
    if (dimension != idx->dimension) return -1;
    if (soa_storage_is_deleted(idx->storage, vector_index) == 1) return -1;
    return soa_storage_update_data(idx->storage, vector_index, new_data);
}

int flat_save(const void *index, FILE *out, uint32_t version) {
    if (!index || !out) return -1;
    const GV_FlatIndex *idx = (const GV_FlatIndex *)index;
    (void)version;

    if (write_u32(out, (uint32_t)idx->dimension) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->config.use_simd) != 0) return -1;

    if (idx->storage->count > UINT32_MAX) return -1;
    uint32_t count = (uint32_t)idx->storage->count;
    if (write_u32(out, count) != 0) return -1;

    for (uint32_t i = 0; i < count; i++) {
        uint32_t deleted = (uint32_t)(soa_storage_is_deleted(idx->storage, i) == 1 ? 1 : 0);
        if (write_u32(out, deleted) != 0) return -1;

        const float *data = soa_storage_get_data(idx->storage, i);
        if (fwrite(data, sizeof(float), idx->dimension, out) != idx->dimension) return -1;

        if (write_metadata(out, soa_storage_get_metadata(idx->storage, i)) != 0) return -1;
    }

    return 0;
}

int flat_load(void **index_ptr, FILE *in, size_t dimension, uint32_t version, GV_SoAStorage *storage) {
    if (!index_ptr || !in) return -1;
    *index_ptr = NULL;
    (void)version;

    uint32_t file_dim = 0, use_simd = 0, count = 0;
    if (read_u32(in, &file_dim) != 0) return -1;
    if (read_u32(in, &use_simd) != 0) return -1;
    if (read_u32(in, &count) != 0) return -1;

    if (file_dim == 0 || (dimension != 0 && dimension != (size_t)file_dim)) return -1;
    if (storage && (storage->dimension != (size_t)file_dim || storage->count != 0)) return -1;

    GV_FlatConfig config = { .use_simd = (int)use_simd };
    GV_FlatIndex *idx = (GV_FlatIndex *)flat_create((size_t)file_dim, &config, storage);
    if (!idx) return -1;
    float *data = (float *)gv_alloc(file_dim * sizeof(float));
    if (!data) { flat_destroy(idx); return -1; }

    for (uint32_t i = 0; i < count; i++) {
        uint32_t deleted = 0;
        GV_Vector holder = { .dimension = file_dim, .data = NULL, .metadata = NULL };
        if (read_u32(in, &deleted) != 0 || deleted > 1 ||
            fread(data, sizeof(float), file_dim, in) != file_dim ||
            read_metadata_into_vector(in, &holder) != 0) {
            metadata_free(holder.metadata);
            gv_free(data);
            flat_destroy(idx);
            return -1;
        }
        size_t vi = soa_storage_add(idx->storage, data, holder.metadata);
        if (vi == (size_t)-1) {
            metadata_free(holder.metadata);
            gv_free(data);
            flat_destroy(idx);
            return -1;
        }
        if (deleted) soa_storage_mark_deleted(idx->storage, vi);
    }
    gv_free(data);
    *index_ptr = idx;
    return 0;
}

GV_SoAStorage *flat_get_storage(const void *index) {
    return index ? ((const GV_FlatIndex *)index)->storage : NULL;
}

int flat_get_config(const void *index, GV_FlatConfig *out) {
    if (index == NULL || out == NULL) return -1;
    *out = ((const GV_FlatIndex *)index)->config;
    return 0;
}
