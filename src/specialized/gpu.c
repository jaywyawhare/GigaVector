/**
 * @file gpu.c
 * @brief GPU acceleration: CUDA dispatch (gpu_kernels.cu) with a CPU fallback.
 */

#include "specialized/gpu.h"
#include "search/distance.h"
#include "core/memory.h"
#include "storage/database.h"

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <float.h>
#include <pthread.h>

#if defined(HAVE_CUDA) && !defined(GV_HAVE_CUDA)
#define GV_HAVE_CUDA 1
#endif

#ifdef GV_HAVE_CUDA
int gv_cuda_available(void);
int gv_cuda_device_count(void);
int gv_cuda_get_device_info(int device_id, GV_GPUDeviceInfo *info);
void *gv_cuda_create(int device_id, int *device_out);
void gv_cuda_destroy(void *cctx);
int gv_cuda_synchronize(void *cctx);
void *gv_cuda_upload(void *cctx, const void *host, size_t bytes);
int gv_cuda_upload_at(void *cctx, void *dev, size_t offset, const void *host, size_t bytes);
void gv_cuda_free(void *cctx, void *dev);
int gv_cuda_compute_distances(void *cctx,
                              const float *queries, int queries_on_device, size_t num_queries,
                              const float *database, int database_on_device, size_t num_vectors,
                              size_t dim, int metric, float *out, int out_on_device);
int gv_cuda_knn_search(void *cctx, const float *queries, size_t num_queries,
                       const float *database, int database_on_device,
                       size_t num_vectors, size_t dim, int metric, size_t k, float radius,
                       size_t *indices, float *distances);
#endif

#define GPU_NO_ID ((size_t)-1)

struct GV_GPUContext {
    GV_GPUConfig config;
    int device_id;
    int cuda_available;
    GV_GPUStats stats;
    char last_error[256];
    void *cuda;              /* opaque gpu_kernels.cu context, NULL when on CPU */
};

struct GV_GPUIndex {
    GV_GPUContext *ctx;
    float *vectors;          /* host copy, always authoritative */
    void *d_vectors;         /* device copy (capacity rows) or NULL */
    size_t d_capacity;
    size_t *labels;          /* external id per row; NULL means the row position is the id */
    size_t next_label;
    size_t count;
    size_t capacity;
    size_t dimension;
    size_t memory_usage;
};

static const GV_GPUConfig DEFAULT_CONFIG = {
    .device_id = -1,
    .max_vectors_per_batch = 65536,
    .max_query_batch_size = 1024,
    .enable_tensor_cores = 1,
    .enable_async_transfers = 1,
    .stream_count = 4,
    .memory = {
        .initial_size = 256 * 1024 * 1024,
        .max_size = 2UL * 1024 * 1024 * 1024,
        .allow_growth = 1
    }
};

/** @brief Record @p msg as the context's last error. */
static void gpu_set_error(GV_GPUContext *ctx, const char *msg) {
    snprintf(ctx->last_error, sizeof(ctx->last_error), "%s", msg);
}

/** @brief Map a GPU metric onto the shared distance contract (unknown -> EUCLIDEAN). */
static GV_DistanceType gpu_metric(GV_GPUDistanceMetric m) {
    return (m >= GV_GPU_EUCLIDEAN && m <= GV_GPU_MANHATTAN) ? (GV_DistanceType)m
                                                            : GV_DISTANCE_EUCLIDEAN;
}

/** @brief rows * dim * sizeof(float), or 0 on overflow. */
static size_t gpu_bytes(size_t rows, size_t dim) {
    if (dim != 0 && rows > SIZE_MAX / dim / sizeof(float)) return 0;
    return rows * dim * sizeof(float);
}

void gpu_config_init(GV_GPUConfig *config) {
    if (!config) return;
    *config = DEFAULT_CONFIG;
}

int gpu_available(void) {
#ifdef GV_HAVE_CUDA
    return gv_cuda_available();
#else
    return 0;
#endif
}

int gpu_device_count(void) {
#ifdef GV_HAVE_CUDA
    return gv_cuda_device_count();
#else
    return 0;
#endif
}

int gpu_get_device_info(int device_id, GV_GPUDeviceInfo *info) {
    if (!info) return -1;
#ifdef GV_HAVE_CUDA
    if (gv_cuda_available()) return gv_cuda_get_device_info(device_id, info);
#endif
    (void)device_id;
    memset(info, 0, sizeof(*info));
    info->device_id = -1;
    strncpy(info->name, "CPU Fallback (No CUDA)", sizeof(info->name) - 1);
    return 0;
}

GV_GPUContext *gpu_create(const GV_GPUConfig *config) {
    GV_GPUContext *ctx = gv_calloc(1, sizeof(GV_GPUContext));
    if (!ctx) return NULL;

    ctx->config = config ? *config : DEFAULT_CONFIG;
    ctx->device_id = -1;
#ifdef GV_HAVE_CUDA
    if (gv_cuda_available()) {
        int dev = -1;
        ctx->cuda = gv_cuda_create(ctx->config.device_id, &dev);
        if (ctx->cuda) {
            ctx->cuda_available = 1;
            ctx->device_id = dev;
        } else {
            gpu_set_error(ctx, "CUDA device init failed; using CPU fallback");
        }
    }
#endif
    return ctx;
}

void gpu_destroy(GV_GPUContext *ctx) {
    if (!ctx) return;
#ifdef GV_HAVE_CUDA
    gv_cuda_destroy(ctx->cuda);
#endif
    gv_free(ctx);
}

int gpu_synchronize(GV_GPUContext *ctx) {
    if (!ctx) return -1;
#ifdef GV_HAVE_CUDA
    if (ctx->cuda) return gv_cuda_synchronize(ctx->cuda);
#endif
    return 0;
}

#ifdef GV_HAVE_CUDA
/** @brief Add @p bytes to the context's device-memory accounting. */
static void gpu_mem_add(GV_GPUContext *ctx, size_t bytes) {
    ctx->stats.current_memory_usage += bytes;
    if (ctx->stats.current_memory_usage > ctx->stats.peak_memory_usage) {
        ctx->stats.peak_memory_usage = ctx->stats.current_memory_usage;
    }
}
#endif

/** @brief Release the index's device copy so searches use the host copy. */
static void gpu_index_drop_device(GV_GPUIndex *index) {
#ifdef GV_HAVE_CUDA
    if (index->d_vectors) {
        size_t bytes = gpu_bytes(index->d_capacity, index->dimension);
        gv_cuda_free(index->ctx->cuda, index->d_vectors);
        index->ctx->stats.current_memory_usage -=
            bytes < index->ctx->stats.current_memory_usage ? bytes : index->ctx->stats.current_memory_usage;
    }
#endif
    index->d_vectors = NULL;
    index->d_capacity = 0;
}

/** @brief Mirror rows [from, count) to the device, reallocating when capacity grew. */
static void gpu_index_sync_device(GV_GPUIndex *index, size_t from) {
#ifdef GV_HAVE_CUDA
    GV_GPUContext *ctx = index->ctx;
    if (!ctx->cuda || index->count == 0) return;
    if (!index->d_vectors || index->d_capacity < index->capacity) {
        gpu_index_drop_device(index);
        size_t bytes = gpu_bytes(index->capacity, index->dimension);
        void *dev = bytes ? gv_cuda_upload(ctx->cuda, NULL, bytes) : NULL;
        if (!dev) {
            gpu_set_error(ctx, "device allocation failed; index searches use CPU");
            return;
        }
        index->d_vectors = dev;
        index->d_capacity = index->capacity;
        gpu_mem_add(ctx, bytes);
        from = 0;
    }
    if (from >= index->count) return;
    if (gv_cuda_upload_at(ctx->cuda, index->d_vectors, gpu_bytes(from, index->dimension),
                          index->vectors + from * index->dimension,
                          gpu_bytes(index->count - from, index->dimension)) != 0) {
        gpu_set_error(ctx, "device upload failed; index searches use CPU");
        gpu_index_drop_device(index);
    }
#else
    (void)index;
    (void)from;
#endif
}

/** @brief Recompute the host memory footprint of @p index. */
static void gpu_index_account(GV_GPUIndex *index) {
    index->memory_usage = gpu_bytes(index->capacity, index->dimension) +
                          (index->labels ? index->capacity * sizeof(size_t) : 0) +
                          gpu_bytes(index->d_capacity, index->dimension);
}

/** @brief Build an index that takes ownership of @p vectors and @p labels (may be NULL). */
static GV_GPUIndex *gpu_index_adopt(GV_GPUContext *ctx, float *vectors, size_t *labels,
                                    size_t next_label, size_t count, size_t dimension) {
    GV_GPUIndex *index = gv_calloc(1, sizeof(GV_GPUIndex));
    if (!index) {
        gv_free(vectors);
        gv_free(labels);
        return NULL;
    }
    index->ctx = ctx;
    index->vectors = vectors;
    index->labels = labels;
    index->next_label = next_label;
    index->count = count;
    index->capacity = count;
    index->dimension = dimension;
    gpu_index_sync_device(index, 0);
    gpu_index_account(index);
    return index;
}

GV_GPUIndex *gpu_index_create(GV_GPUContext *ctx, const float *vectors,
                              size_t count, size_t dimension) {
    if (!ctx || !vectors || count == 0 || dimension == 0) return NULL;
    size_t bytes = gpu_bytes(count, dimension);
    if (!bytes) return NULL;
    float *copy = gv_alloc(bytes);
    if (!copy) return NULL;
    memcpy(copy, vectors, bytes);
    return gpu_index_adopt(ctx, copy, NULL, 0, count, dimension);
}

/**
 * @brief Copy every live row of @p db under its read lock.
 *        *ids_out maps snapshot row -> db slot; *slots_out is the db's slot count.
 */
static int gpu_db_snapshot(GV_Database *db, float **vectors_out, size_t **ids_out,
                           size_t *count_out, size_t *slots_out) {
    size_t dim = database_dimension(db);
    float *vectors = NULL;
    size_t *ids = NULL;
    size_t count = 0;
    int rc = -1;

    *vectors_out = NULL;
    *ids_out = NULL;
    *count_out = 0;
    if (dim == 0) return -1;

    pthread_rwlock_rdlock(&db->rwlock);
    size_t total = db->count;
    *slots_out = total;
    size_t bytes = gpu_bytes(total, dim);
    if (total == 0 || bytes == 0) goto out;
    vectors = gv_alloc(bytes);
    ids = gv_alloc(total * sizeof(size_t));
    if (!vectors || !ids) goto out;
    for (size_t i = 0; i < total; i++) {
        if (database_is_deleted(db, i) != 0) continue;
        const float *v = database_get_vector(db, i);
        if (!v) continue;
        memcpy(vectors + count * dim, v, dim * sizeof(float));
        ids[count++] = i;
    }
    rc = count ? 0 : -1;
out:
    pthread_rwlock_unlock(&db->rwlock);
    if (rc != 0) {
        gv_free(vectors);
        gv_free(ids);
        return -1;
    }
    *vectors_out = vectors;
    *ids_out = ids;
    *count_out = count;
    return 0;
}

GV_GPUIndex *gpu_index_from_db(GV_GPUContext *ctx, GV_Database *db) {
    if (!ctx || !db) return NULL;
    float *vectors;
    size_t *ids, count, slots = 0;
    if (gpu_db_snapshot(db, &vectors, &ids, &count, &slots) != 0) return NULL;
    return gpu_index_adopt(ctx, vectors, ids, slots, count, database_dimension(db));
}

int gpu_index_add(GV_GPUIndex *index, const float *vectors, size_t count) {
    if (!index || !vectors || count == 0) return -1;
    size_t dim = index->dimension;
    if (count > SIZE_MAX - index->count) return -1;
    size_t new_count = index->count + count;

    if (new_count > index->capacity) {
        size_t new_capacity = index->capacity > SIZE_MAX / 2 ? new_count : index->capacity * 2;
        if (new_capacity < new_count) new_capacity = new_count;
        size_t bytes = gpu_bytes(new_capacity, dim);
        if (!bytes) return -1;
        float *nv = gv_realloc(index->vectors, bytes);
        if (!nv) return -1;
        index->vectors = nv;
        if (index->labels) {
            size_t *nl = gv_realloc(index->labels, new_capacity * sizeof(size_t));
            if (!nl) return -1;
            index->labels = nl;
        }
        index->capacity = new_capacity;
    }

    memcpy(index->vectors + index->count * dim, vectors, gpu_bytes(count, dim));
    if (index->labels) {
        for (size_t i = 0; i < count; i++) index->labels[index->count + i] = index->next_label++;
    }
    size_t from = index->count;
    index->count = new_count;
    gpu_index_sync_device(index, from);
    gpu_index_account(index);
    return 0;
}

/**
 * @brief Translate caller ids into row positions: labels for a db-backed index, positions otherwise.
 *        Unknown ids map to GPU_NO_ID. Returns NULL on allocation failure.
 */
static size_t *gpu_index_resolve(const GV_GPUIndex *index, const size_t *ids, size_t n) {
    size_t *pos = gv_alloc(n * sizeof(size_t));
    if (!pos) return NULL;
    if (!index->labels) {
        for (size_t i = 0; i < n; i++) pos[i] = ids[i] < index->count ? ids[i] : GPU_NO_ID;
        return pos;
    }
    size_t *map = gv_alloc((index->next_label ? index->next_label : 1) * sizeof(size_t));
    if (!map) {
        gv_free(pos);
        return NULL;
    }
    for (size_t i = 0; i < index->next_label; i++) map[i] = GPU_NO_ID;
    for (size_t r = 0; r < index->count; r++) map[index->labels[r]] = r;
    for (size_t i = 0; i < n; i++) pos[i] = ids[i] < index->next_label ? map[ids[i]] : GPU_NO_ID;
    gv_free(map);
    return pos;
}

int gpu_index_remove(GV_GPUIndex *index, const size_t *indices, size_t count) {
    if (!index || !indices || count == 0) return -1;
    if (index->count == 0) return 0;

    size_t *pos = gpu_index_resolve(index, indices, count);
    unsigned char *removed = gv_calloc(index->count, 1);
    if (!pos || !removed) {
        gv_free(pos);
        gv_free(removed);
        return -1;
    }
    for (size_t i = 0; i < count; i++) {
        if (pos[i] != GPU_NO_ID) removed[pos[i]] = 1;
    }
    gv_free(pos);

    size_t dim = index->dimension;
    size_t n = index->count;
    for (size_t i = 0; i < n; i++) {
        if (!removed[i]) continue;
        while (n > i + 1 && removed[n - 1]) n--;
        if (n == i + 1) {
            n = i;
            break;
        }
        size_t last = n - 1;
        memcpy(index->vectors + i * dim, index->vectors + last * dim, dim * sizeof(float));
        if (index->labels) index->labels[i] = index->labels[last];
        removed[i] = 0;
        n--;
    }
    gv_free(removed);

    index->count = n;
    gpu_index_sync_device(index, 0);
    gpu_index_account(index);
    return 0;
}

int gpu_index_update(GV_GPUIndex *index, const size_t *indices,
                     const float *vectors, size_t count) {
    if (!index || !indices || !vectors || count == 0) return -1;
    size_t *pos = gpu_index_resolve(index, indices, count);
    if (!pos) return -1;
    size_t dim = index->dimension;
    for (size_t i = 0; i < count; i++) {
        if (pos[i] == GPU_NO_ID) continue;
        memcpy(index->vectors + pos[i] * dim, vectors + i * dim, dim * sizeof(float));
#ifdef GV_HAVE_CUDA
        if (index->d_vectors &&
            gv_cuda_upload_at(index->ctx->cuda, index->d_vectors, gpu_bytes(pos[i], dim),
                              index->vectors + pos[i] * dim, dim * sizeof(float)) != 0) {
            gpu_set_error(index->ctx, "device upload failed; index searches use CPU");
            gpu_index_drop_device(index);
            gpu_index_account(index);
        }
#endif
    }
    gv_free(pos);
    return 0;
}

int gpu_index_info(GV_GPUIndex *index, size_t *count, size_t *dimension,
                   size_t *memory_usage) {
    if (!index) return -1;
    if (count) *count = index->count;
    if (dimension) *dimension = index->dimension;
    if (memory_usage) *memory_usage = index->memory_usage;
    return 0;
}

void gpu_index_destroy(GV_GPUIndex *index) {
    if (!index) return;
    gpu_index_drop_device(index);
    gv_free(index->vectors);
    gv_free(index->labels);
    gv_free(index);
}

int gpu_compute_distances(GV_GPUContext *ctx, const float *queries,
                          size_t num_queries, const float *database,
                          size_t num_vectors, size_t dimension,
                          GV_GPUDistanceMetric metric, float *distances) {
    if (!ctx || !queries || !database || !distances) return -1;
    if (num_queries == 0 || num_vectors == 0 || dimension == 0) return -1;
    GV_DistanceType m = gpu_metric(metric);

#ifdef GV_HAVE_CUDA
    if (ctx->cuda) {
        if (gv_cuda_compute_distances(ctx->cuda, queries, 0, num_queries, database, 0,
                                      num_vectors, dimension, (int)m, distances, 0) == 0) {
            ctx->stats.total_distance_computations += num_queries * num_vectors;
            return 0;
        }
        gpu_set_error(ctx, "CUDA distance computation failed; used CPU fallback");
    }
#endif

    for (size_t q = 0; q < num_queries; q++) {
        gv_distance_rows(queries + q * dimension, database, num_vectors, dimension, m,
                         distances + q * num_vectors);
    }
    ctx->stats.total_distance_computations += num_queries * num_vectors;
    return 0;
}

int gpu_index_compute_distances(GV_GPUIndex *index, const float *queries,
                                size_t num_queries, GV_GPUDistanceMetric metric,
                                float *distances) {
    if (!index || !queries || !distances) return -1;
    return gpu_compute_distances(index->ctx, queries, num_queries, index->vectors,
                                 index->count, index->dimension, metric, distances);
}

#define GPU_CPU_BLOCK 256

/** @brief Insert (dist, idx) into an ascending top-k list holding *count entries. */
static void insert_result(size_t *indices, float *distances, size_t k,
                          size_t idx, float dist, size_t *count) {
    size_t pos;
    if (*count < k) {
        pos = (*count)++;
    } else if (dist < distances[k - 1]) {
        pos = k - 1;
    } else {
        return;
    }
    while (pos > 0 && distances[pos - 1] > dist) {
        distances[pos] = distances[pos - 1];
        indices[pos] = indices[pos - 1];
        pos--;
    }
    distances[pos] = dist;
    indices[pos] = idx;
}

/**
 * @brief Exact k-NN of @p num_queries queries against @p num_vectors rows.
 *        @p db_dev, when set, is a device mirror of @p db_host used by CUDA. Results are
 *        sorted ascending and padded with (GPU_NO_ID, FLT_MAX) when fewer rows qualify.
 */
static int gpu_knn_core(GV_GPUContext *ctx, const float *queries, size_t num_queries,
                        const float *db_host, const void *db_dev, size_t num_vectors,
                        size_t dimension, const GV_GPUSearchParams *params,
                        size_t *indices, float *distances) {
    size_t k = params->k;
    GV_DistanceType m = gpu_metric(params->metric);
#ifdef GV_HAVE_CUDA
    if (ctx->cuda) {
        const float *src = db_dev ? (const float *)db_dev : db_host;
        if (gv_cuda_knn_search(ctx->cuda, queries, num_queries, src, db_dev != NULL,
                               num_vectors, dimension, (int)m, k, params->radius,
                               indices, distances) == 0) {
            ctx->stats.total_searches += num_queries;
            ctx->stats.total_vectors_processed += num_queries * num_vectors;
            ctx->stats.total_distance_computations += num_queries * num_vectors;
            return 0;
        }
        gpu_set_error(ctx, "CUDA k-NN failed; used CPU fallback");
    }
#else
    (void)db_dev;
#endif

    float block[GPU_CPU_BLOCK];
    for (size_t q = 0; q < num_queries; q++) {
        const float *query = queries + q * dimension;
        size_t *q_indices = indices + q * k;
        float *q_distances = distances + q * k;
        for (size_t i = 0; i < k; i++) {
            q_indices[i] = GPU_NO_ID;
            q_distances[i] = FLT_MAX;
        }
        size_t count = 0;
        for (size_t base = 0; base < num_vectors; base += GPU_CPU_BLOCK) {
            size_t n = num_vectors - base < GPU_CPU_BLOCK ? num_vectors - base : GPU_CPU_BLOCK;
            gv_distance_rows(query, db_host + base * dimension, n, dimension, m, block);
            for (size_t j = 0; j < n; j++) {
                if (isnan(block[j])) continue;
                if (params->radius > 0 && block[j] > params->radius) continue;
                insert_result(q_indices, q_distances, k, base + j, block[j], &count);
            }
        }
    }
    ctx->stats.total_searches += num_queries;
    ctx->stats.total_vectors_processed += num_queries * num_vectors;
    ctx->stats.total_distance_computations += num_queries * num_vectors;
    return 0;
}

/** @brief Validate the shape of a k-NN request (k > num_vectors is allowed and padded). */
static int gpu_knn_args_ok(size_t num_queries, size_t num_vectors, size_t dimension, size_t k) {
    if (num_queries == 0 || num_vectors == 0 || dimension == 0 || k == 0) return 0;
    if (num_queries > SIZE_MAX / k / sizeof(size_t)) return 0;
    return 1;
}

int gpu_knn_search(GV_GPUContext *ctx, const float *queries,
                   size_t num_queries, const float *database,
                   size_t num_vectors, size_t dimension,
                   const GV_GPUSearchParams *params,
                   size_t *indices, float *distances) {
    if (!ctx || !queries || !database || !params || !indices || !distances) return -1;
    if (!gpu_knn_args_ok(num_queries, num_vectors, dimension, params->k)) return -1;
    return gpu_knn_core(ctx, queries, num_queries, database, NULL, num_vectors, dimension,
                        params, indices, distances);
}

int gpu_index_knn_search(GV_GPUIndex *index, const float *queries,
                         size_t num_queries, const GV_GPUSearchParams *params,
                         size_t *indices, float *distances) {
    if (!index || !queries || !params || !indices || !distances) return -1;
    if (!gpu_knn_args_ok(num_queries, index->count, index->dimension, params->k)) return -1;
    int rc = gpu_knn_core(index->ctx, queries, num_queries, index->vectors, index->d_vectors,
                          index->count, index->dimension, params, indices, distances);
    if (rc == 0 && index->labels) {
        for (size_t i = 0; i < num_queries * params->k; i++) {
            if (indices[i] < index->count) indices[i] = index->labels[indices[i]];
        }
    }
    return rc;
}

int gpu_index_search(GV_GPUIndex *index, const float *query,
                     const GV_GPUSearchParams *params,
                     size_t *indices, float *distances) {
    if (!index || !query || !params || !indices || !distances) return -1;
    if (gpu_index_knn_search(index, query, 1, params, indices, distances) != 0) return -1;
    int count = 0;
    for (size_t i = 0; i < params->k; i++) {
        if (indices[i] != GPU_NO_ID) count++;
    }
    return count;
}

int gpu_batch_add(GV_GPUContext *ctx, GV_Database *db,
                  const float *vectors, size_t count) {
    if (!ctx || !db || !vectors || count == 0) return -1;
    size_t dim = database_dimension(db);
    for (size_t i = 0; i < count; i++) {
        if (db_add_vector(db, vectors + i * dim, dim) < 0) return -1;
    }
    return 0;
}

/** @brief Map snapshot rows in @p indices back to db slots. */
static void gpu_remap_ids(size_t *indices, size_t n, const size_t *live_ids, size_t count) {
    for (size_t i = 0; i < n; i++) {
        if (indices[i] < count) indices[i] = live_ids[indices[i]];
    }
}

int gpu_batch_search_ex(GV_GPUContext *ctx, GV_Database *db,
                        const float *queries, size_t num_queries, size_t k,
                        GV_GPUDistanceMetric metric,
                        size_t *indices, float *distances) {
    if (!ctx || !db || !queries || !indices || !distances) return -1;
    size_t dimension = database_dimension(db);
    if (!gpu_knn_args_ok(num_queries, 1, dimension, k)) return -1;

    float *vectors;
    size_t *live_ids, count, slots = 0;
    if (gpu_db_snapshot(db, &vectors, &live_ids, &count, &slots) != 0) {
        gpu_set_error(ctx, "database has no searchable vectors");
        return -1;
    }
    GV_GPUSearchParams params = {
        .metric = metric,
        .k = k,
        .radius = 0,
        .use_precomputed_norms = 1
    };
    int rc = gpu_knn_core(ctx, queries, num_queries, vectors, NULL, count, dimension,
                          &params, indices, distances);
    if (rc == 0) gpu_remap_ids(indices, num_queries * k, live_ids, count);
    gv_free(vectors);
    gv_free(live_ids);
    return rc;
}

int gpu_batch_search(GV_GPUContext *ctx, GV_Database *db,
                     const float *queries, size_t num_queries, size_t k,
                     size_t *indices, float *distances) {
    return gpu_batch_search_ex(ctx, db, queries, num_queries, k, GV_GPU_EUCLIDEAN,
                               indices, distances);
}

/**
 * @brief Assign rows [v0, v0+n) of @p vectors to their nearest centroid, on the device when
 *        @p d_vectors is set (falling back to CPU on failure). @p dist holds n*nc floats.
 */
static void gpu_kmeans_assign(GV_GPUContext *ctx, const float *vectors, const void *d_vectors,
                              size_t v0, size_t n, size_t dim,
                              const float *centroids, size_t nc,
                              float *dist, size_t *assign) {
    int done = 0;
#ifdef GV_HAVE_CUDA
    if (ctx->cuda && d_vectors) {
        done = gv_cuda_compute_distances(ctx->cuda, (const float *)d_vectors + v0 * dim, 1, n,
                                         centroids, 0, nc, dim, GV_DISTANCE_EUCLIDEAN,
                                         dist, 0) == 0;
        if (!done) gpu_set_error(ctx, "CUDA k-means distances failed; used CPU fallback");
    }
#else
    (void)ctx;
    (void)d_vectors;
#endif
    if (!done) {
        for (size_t v = 0; v < n; v++) {
            gv_distance_rows(vectors + (v0 + v) * dim, centroids, nc, dim,
                             GV_DISTANCE_EUCLIDEAN, dist + v * nc);
        }
    }
    for (size_t v = 0; v < n; v++) {
        const float *row = dist + v * nc;
        size_t best = 0;
        for (size_t c = 1; c < nc; c++) {
            if (row[c] < row[best]) best = c;
        }
        assign[v0 + v] = best;
    }
}

/** @brief Ten Lloyd iterations over @p n rows of @p vectors into @p nc centroids. */
static int gpu_kmeans(GV_GPUContext *ctx, const float *vectors, const void *d_vectors,
                      size_t n, size_t dim, float *centroids, size_t nc) {
    size_t chunk = ((size_t)1 << 22) / nc;
    if (chunk > 4096) chunk = 4096;
    if (chunk == 0) chunk = 1;
    float *dist = gv_alloc(chunk * nc * sizeof(float));
    size_t *assign = gv_alloc(n * sizeof(size_t));
    size_t *counts = gv_alloc(nc * sizeof(size_t));
    float *sums = gv_alloc(nc * dim * sizeof(float));
    int rc = -1;
    if (!dist || !assign || !counts || !sums) goto out;

    for (size_t c = 0; c < nc; c++) {
        memcpy(centroids + c * dim, vectors + ((c * n) / nc) * dim, dim * sizeof(float));
    }
    for (int iter = 0; iter < 10; iter++) {
        for (size_t v0 = 0; v0 < n; v0 += chunk) {
            size_t m = n - v0 < chunk ? n - v0 : chunk;
            gpu_kmeans_assign(ctx, vectors, d_vectors, v0, m, dim, centroids, nc, dist, assign);
        }
        memset(counts, 0, nc * sizeof(size_t));
        memset(sums, 0, nc * dim * sizeof(float));
        for (size_t v = 0; v < n; v++) {
            float *s = sums + assign[v] * dim;
            const float *row = vectors + v * dim;
            counts[assign[v]]++;
            for (size_t d = 0; d < dim; d++) s[d] += row[d];
        }
        for (size_t c = 0; c < nc; c++) {
            if (!counts[c]) continue;
            for (size_t d = 0; d < dim; d++) {
                centroids[c * dim + d] = sums[c * dim + d] / (float)counts[c];
            }
        }
    }
    rc = 0;
out:
    gv_free(dist);
    gv_free(assign);
    gv_free(counts);
    gv_free(sums);
    return rc;
}

int gpu_train_ivfpq(GV_GPUContext *ctx, const float *vectors,
                    size_t num_vectors, size_t dimension,
                    size_t num_centroids, size_t num_subquantizers,
                    size_t bits_per_subquantizer,
                    float *centroids, float *codebooks) {
    if (!ctx || !vectors || !centroids || !codebooks) return -1;
    if (num_vectors == 0 || dimension == 0) return -1;
    if (num_centroids == 0 || num_subquantizers == 0) return -1;
    if (dimension % num_subquantizers != 0) return -1;
    if (bits_per_subquantizer == 0 || bits_per_subquantizer > 16) return -1;
    if (!gpu_bytes(num_vectors, dimension) || !gpu_bytes(num_centroids, dimension)) return -1;

    void *d_vectors = NULL;
#ifdef GV_HAVE_CUDA
    if (ctx->cuda) d_vectors = gv_cuda_upload(ctx->cuda, vectors, gpu_bytes(num_vectors, dimension));
#endif
    int rc = gpu_kmeans(ctx, vectors, d_vectors, num_vectors, dimension, centroids, num_centroids);
#ifdef GV_HAVE_CUDA
    gv_cuda_free(ctx->cuda, d_vectors);
#endif
    if (rc != 0) return -1;

    size_t subdim = dimension / num_subquantizers;
    size_t codes = (size_t)1 << bits_per_subquantizer;
    float *subvecs = gv_alloc(num_vectors * subdim * sizeof(float));
    if (!subvecs) return -1;
    for (size_t s = 0; s < num_subquantizers && rc == 0; s++) {
        for (size_t v = 0; v < num_vectors; v++) {
            memcpy(subvecs + v * subdim, vectors + v * dimension + s * subdim,
                   subdim * sizeof(float));
        }
        rc = gpu_kmeans(ctx, subvecs, NULL, num_vectors, subdim,
                        codebooks + s * codes * subdim, codes);
    }
    gv_free(subvecs);
    return rc;
}

int gpu_get_stats(GV_GPUContext *ctx, GV_GPUStats *stats) {
    if (!ctx || !stats) return -1;

    *stats = ctx->stats;

    if (stats->total_searches > 0) {
        stats->avg_search_time_ms = stats->total_gpu_time_ms / stats->total_searches;
    }

    return 0;
}

int gpu_reset_stats(GV_GPUContext *ctx) {
    if (!ctx) return -1;
    size_t cur = ctx->stats.current_memory_usage;
    memset(&ctx->stats, 0, sizeof(ctx->stats));
    ctx->stats.current_memory_usage = cur;
    ctx->stats.peak_memory_usage = cur;
    return 0;
}

const char *gpu_get_error(GV_GPUContext *ctx) {
    if (!ctx) return "Invalid context";
    return ctx->last_error[0] ? ctx->last_error : "No error";
}

struct GV_GPUMultiContext {
    GV_GPUContext **ctxs;
    size_t          n;
};

GV_GPUMultiContext *gpu_multi_create(const GV_GPUConfig *base_config, size_t device_count) {
    if (device_count == 0) device_count = 1;
    if (device_count > 64) device_count = 64;

    GV_GPUMultiContext *m = (GV_GPUMultiContext *)gv_calloc(1, sizeof(*m));
    if (!m) return NULL;
    m->ctxs = (GV_GPUContext **)gv_calloc(device_count, sizeof(GV_GPUContext *));
    if (!m->ctxs) { gv_free(m); return NULL; }

    int avail = gpu_device_count();
    GV_GPUConfig base;
    if (base_config) base = *base_config; else gpu_config_init(&base);

    for (size_t i = 0; i < device_count; i++) {
        GV_GPUConfig c = base;
        c.device_id = (avail > 0) ? (int)(i % (size_t)avail) : -1;
        m->ctxs[i] = gpu_create(&c);
        if (!m->ctxs[i]) {
            for (size_t j = 0; j < i; j++) gpu_destroy(m->ctxs[j]);
            gv_free(m->ctxs);
            gv_free(m);
            return NULL;
        }
        m->n++;
    }
    return m;
}

void gpu_multi_destroy(GV_GPUMultiContext *mctx) {
    if (!mctx) return;
    for (size_t i = 0; i < mctx->n; i++) gpu_destroy(mctx->ctxs[i]);
    gv_free(mctx->ctxs);
    gv_free(mctx);
}

size_t gpu_multi_device_count(const GV_GPUMultiContext *mctx) {
    return mctx ? mctx->n : 0;
}

typedef struct {
    GV_GPUContext            *ctx;
    const float              *vectors;
    size_t                    count;
    size_t                    dim;
    const GV_GPUSearchParams *params;
    const float              *queries;
    size_t                    num;
    size_t                   *indices;
    float                    *distances;
    int                       rc;
} GPUShardJob;

/** @brief Run one shard of a multi-device batch against the shared snapshot. */
static void *gpu_shard_worker(void *arg) {
    GPUShardJob *j = (GPUShardJob *)arg;
    j->rc = (j->num == 0)
        ? 0
        : gpu_knn_core(j->ctx, j->queries, j->num, j->vectors, NULL, j->count, j->dim,
                       j->params, j->indices, j->distances);
    return NULL;
}

int gpu_multi_batch_search(GV_GPUMultiContext *mctx, GV_Database *db,
                           const float *queries, size_t num_queries, size_t k,
                           size_t *indices, float *distances) {
    if (!mctx || mctx->n == 0 || !db || !queries || !indices || !distances) return -1;
    size_t dim = database_dimension(db);
    if (!gpu_knn_args_ok(num_queries, 1, dim, k)) return -1;

    float *vectors;
    size_t *live_ids, count, slots = 0;
    if (gpu_db_snapshot(db, &vectors, &live_ids, &count, &slots) != 0) return -1;

    GV_GPUSearchParams params = {
        .metric = GV_GPU_EUCLIDEAN,
        .k = k,
        .radius = 0,
        .use_precomputed_norms = 1
    };
    size_t n = mctx->n < num_queries ? mctx->n : num_queries;
    GPUShardJob *jobs = (GPUShardJob *)gv_alloc(n * sizeof(GPUShardJob));
    pthread_t   *th   = (pthread_t *)gv_alloc(n * sizeof(pthread_t));
    int         *spawned = (int *)gv_calloc(n, sizeof(int));
    if (!jobs || !th || !spawned) {
        gv_free(jobs); gv_free(th); gv_free(spawned);
        gv_free(vectors); gv_free(live_ids);
        return -1;
    }

    size_t base = num_queries / n, rem = num_queries % n, off = 0;
    for (size_t i = 0; i < n; i++) {
        size_t cnt = base + (i < rem ? 1 : 0);
        jobs[i].ctx = mctx->ctxs[i];
        jobs[i].vectors = vectors;
        jobs[i].count = count;
        jobs[i].dim = dim;
        jobs[i].params = &params;
        jobs[i].queries = queries + off * dim;
        jobs[i].num = cnt;
        jobs[i].indices = indices + off * k;
        jobs[i].distances = distances + off * k;
        jobs[i].rc = -1;
        off += cnt;
    }

    for (size_t i = 0; i < n; i++) {
        if (pthread_create(&th[i], NULL, gpu_shard_worker, &jobs[i]) == 0) {
            spawned[i] = 1;
        } else {
            gpu_shard_worker(&jobs[i]);
        }
    }
    for (size_t i = 0; i < n; i++) if (spawned[i]) pthread_join(th[i], NULL);

    int rc = 0;
    for (size_t i = 0; i < n; i++) if (jobs[i].rc != 0) rc = -1;
    if (rc == 0) gpu_remap_ids(indices, num_queries * k, live_ids, count);
    gv_free(jobs); gv_free(th); gv_free(spawned);
    gv_free(vectors); gv_free(live_ids);
    return rc;
}
