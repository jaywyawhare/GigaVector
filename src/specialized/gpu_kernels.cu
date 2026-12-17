/**
 * @file gpu_kernels.cu
 * @brief CUDA kernels and the host-side C entry points used by gpu.c.
 *
 * Only compiled when CUDA is enabled. gpu.c talks to this file through the
 * extern "C" gv_cuda_* functions below and never includes CUDA headers itself.
 */

#if defined(HAVE_CUDA) && !defined(GV_HAVE_CUDA)
#define GV_HAVE_CUDA 1
#endif

#ifdef GV_HAVE_CUDA

#include <cuda_runtime.h>
#include <float.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "specialized/gpu.h"

#define GV_CUDA_BLOCK 256
#define GV_KNN_THREADS 128
#define GV_KNN_MAX_SEGS 64
#define GV_KNN_SCRATCH_BUDGET ((size_t)512 * 1024 * 1024)
#define GV_GRID_Y_MAX 65535

typedef struct {
    int device_id;
} GV_CudaCtx;

/** @brief Distance between two @p dim rows with the same semantics as gv_distance_raw. */
__device__ static float gv_row_distance(const float *q, const float *v, size_t dim, int metric) {
    if (metric == GV_GPU_COSINE || metric == GV_GPU_DOT_PRODUCT) {
        float dot = 0.0f, nq = 0.0f, nv = 0.0f;
        for (size_t d = 0; d < dim; d++) {
            dot += q[d] * v[d];
            nq += q[d] * q[d];
            nv += v[d] * v[d];
        }
        if (metric == GV_GPU_DOT_PRODUCT) return -dot;
        if (nq == 0.0f || nv == 0.0f) return 1.0f;
        return 1.0f - dot / (sqrtf(nq) * sqrtf(nv));
    }
    float sum = 0.0f;
    if (metric == GV_GPU_MANHATTAN) {
        for (size_t d = 0; d < dim; d++) sum += fabsf(q[d] - v[d]);
        return sum;
    }
    for (size_t d = 0; d < dim; d++) {
        float diff = q[d] - v[d];
        sum += diff * diff;
    }
    return sqrtf(sum);
}

/** @brief Full query x vector distance matrix; grid.y indexes queries. */
__global__ void gv_distance_kernel(const float *__restrict__ queries,
                                   const float *__restrict__ database,
                                   float *__restrict__ out,
                                   size_t num_queries, size_t num_vectors,
                                   size_t dim, int metric) {
    size_t q = blockIdx.y;
    size_t v = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= num_queries || v >= num_vectors) return;
    out[q * num_vectors + v] = gv_row_distance(queries + q * dim, database + v * dim, dim, metric);
}

/** @brief Insert (dist, id) into an ascending list of capacity @p k holding @p *cnt entries. */
__device__ static void gv_list_insert(float *d, size_t *ix, int *cnt, int k, float dist, size_t id) {
    int pos;
    if (*cnt < k) {
        pos = (*cnt)++;
    } else if (dist < d[k - 1]) {
        pos = k - 1;
    } else {
        return;
    }
    while (pos > 0 && d[pos - 1] > dist) {
        d[pos] = d[pos - 1];
        ix[pos] = ix[pos - 1];
        pos--;
    }
    d[pos] = dist;
    ix[pos] = id;
}

/** @brief Merge sorted list b into sorted list a in place, keeping the smallest @p k; returns new count. */
__device__ static int gv_list_merge(float *ad, size_t *ai, int ca,
                                    const float *bd, const size_t *bi, int cb, int k) {
    int r = ca + cb < k ? ca + cb : k;
    int ia = 0, ib = 0;
    while (ia + ib < r) {
        if (ib >= cb || (ia < ca && ad[ia] <= bd[ib])) ia++;
        else ib++;
    }
    int w = r - 1;
    ia--;
    ib--;
    while (ib >= 0) {
        if (ia >= 0 && ad[ia] > bd[ib]) {
            ad[w] = ad[ia];
            ai[w] = ai[ia];
            ia--;
        } else {
            ad[w] = bd[ib];
            ai[w] = bi[ib];
            ib--;
        }
        w--;
    }
    return r;
}

/**
 * @brief Per (segment, query) block: each thread keeps its own top-k over a strided slice of
 *        the segment, then the block tree-merges the thread lists into list slot 0.
 */
__global__ void gv_knn_block_kernel(const float *__restrict__ queries,
                                    const float *__restrict__ database,
                                    size_t num_vectors, size_t dim, int metric,
                                    int k, float radius, size_t seg_len, int segs,
                                    float *list_d, size_t *list_i, int *blk_cnt) {
    __shared__ int s_cnt[GV_KNN_THREADS];
    int s = blockIdx.x;
    size_t q = blockIdx.y;
    int t = threadIdx.x;
    size_t list = ((size_t)q * segs + s) * GV_KNN_THREADS + t;
    float *d = list_d + list * (size_t)k;
    size_t *ix = list_i + list * (size_t)k;
    const float *qv = queries + q * dim;

    size_t begin = (size_t)s * seg_len;
    size_t end = begin + seg_len < num_vectors ? begin + seg_len : num_vectors;
    int c = 0;
    for (size_t v = begin + (size_t)t; v < end; v += GV_KNN_THREADS) {
        float dist = gv_row_distance(qv, database + v * dim, dim, metric);
        if (dist != dist) continue;
        if (radius > 0.0f && dist > radius) continue;
        gv_list_insert(d, ix, &c, k, dist, v);
    }
    s_cnt[t] = c;
    __syncthreads();

    for (int stride = GV_KNN_THREADS / 2; stride > 0; stride >>= 1) {
        if (t < stride) {
            size_t other = (list + (size_t)stride) * (size_t)k;
            s_cnt[t] = gv_list_merge(d, ix, s_cnt[t], list_d + other, list_i + other,
                                     s_cnt[t + stride], k);
        }
        __syncthreads();
    }
    if (t == 0) blk_cnt[q * segs + s] = s_cnt[0];
}

/** @brief Per query: tree-merge the @p segs block lists and write k padded results. */
__global__ void gv_knn_final_kernel(float *list_d, size_t *list_i, const int *blk_cnt,
                                    int segs, int k, size_t out_k,
                                    size_t *out_i, float *out_d) {
    __shared__ int s_cnt[GV_KNN_MAX_SEGS];
    size_t q = blockIdx.x;
    int t = threadIdx.x;
    size_t base = ((size_t)q * segs + t) * GV_KNN_THREADS * (size_t)k;
    s_cnt[t] = blk_cnt[q * segs + t];
    __syncthreads();

    for (int stride = segs / 2; stride > 0; stride >>= 1) {
        if (t < stride) {
            size_t other = ((size_t)q * segs + t + stride) * GV_KNN_THREADS * (size_t)k;
            s_cnt[t] = gv_list_merge(list_d + base, list_i + base, s_cnt[t],
                                     list_d + other, list_i + other, s_cnt[t + stride], k);
        }
        __syncthreads();
    }

    size_t head = (size_t)q * segs * GV_KNN_THREADS * (size_t)k;
    int n = s_cnt[0];
    for (size_t j = (size_t)t; j < out_k; j += (size_t)segs) {
        if (j < (size_t)n) {
            out_i[q * out_k + j] = list_i[head + j];
            out_d[q * out_k + j] = list_d[head + j];
        } else {
            out_i[q * out_k + j] = (size_t)-1;
            out_d[q * out_k + j] = FLT_MAX;
        }
    }
}

/** @brief Make the context's device current for the calling host thread. */
static int gv_cuda_bind(void *cctx) {
    if (!cctx) return -1;
    return cudaSetDevice(((GV_CudaCtx *)cctx)->device_id) == cudaSuccess ? 0 : -1;
}

extern "C" {

/** @brief 1 when at least one CUDA device is usable. */
int gv_cuda_available(void) {
    int n = 0;
    return (cudaGetDeviceCount(&n) == cudaSuccess && n > 0) ? 1 : 0;
}

/** @brief Number of CUDA devices, 0 on error. */
int gv_cuda_device_count(void) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}

/** @brief Fill @p info for @p device_id; -1 when the id is invalid. */
int gv_cuda_get_device_info(int device_id, GV_GPUDeviceInfo *info) {
    if (!info || device_id < 0 || device_id >= gv_cuda_device_count()) return -1;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) return -1;

    memset(info, 0, sizeof(*info));
    info->device_id = device_id;
    strncpy(info->name, prop.name, sizeof(info->name) - 1);
    info->total_memory = prop.totalGlobalMem;
    info->compute_capability_major = prop.major;
    info->compute_capability_minor = prop.minor;
    info->multiprocessor_count = prop.multiProcessorCount;
    info->max_threads_per_block = prop.maxThreadsPerBlock;
    info->warp_size = prop.warpSize;

    int prev = 0;
    if (cudaGetDevice(&prev) == cudaSuccess && cudaSetDevice(device_id) == cudaSuccess) {
        size_t free_mem = 0, total_mem = 0;
        if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess) info->free_memory = free_mem;
        cudaSetDevice(prev);
    }
    return 0;
}

/** @brief Open a CUDA context on @p device_id (-1 picks the device with most memory). */
void *gv_cuda_create(int device_id, int *device_out) {
    int count = gv_cuda_device_count();
    if (count <= 0) return NULL;
    int device = device_id;
    if (device < 0) {
        size_t max_mem = 0;
        device = 0;
        for (int i = 0; i < count; i++) {
            cudaDeviceProp prop;
            if (cudaGetDeviceProperties(&prop, i) == cudaSuccess && prop.totalGlobalMem > max_mem) {
                max_mem = prop.totalGlobalMem;
                device = i;
            }
        }
    }
    if (device >= count || cudaSetDevice(device) != cudaSuccess) return NULL;

    GV_CudaCtx *ctx = (GV_CudaCtx *)calloc(1, sizeof(GV_CudaCtx));
    if (!ctx) return NULL;
    ctx->device_id = device;
    if (device_out) *device_out = device;
    return ctx;
}

/** @brief Release a context made by gv_cuda_create (NULL-safe). */
void gv_cuda_destroy(void *cctx) {
    free(cctx);
}

/** @brief Wait for all work on the context's device. */
int gv_cuda_synchronize(void *cctx) {
    if (gv_cuda_bind(cctx) != 0) return -1;
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : -1;
}

/** @brief Allocate @p bytes on the device and copy @p host into it; NULL on failure. */
void *gv_cuda_upload(void *cctx, const void *host, size_t bytes) {
    void *dev = NULL;
    if (gv_cuda_bind(cctx) != 0 || bytes == 0) return NULL;
    if (cudaMalloc(&dev, bytes) != cudaSuccess) return NULL;
    if (host && cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dev);
        return NULL;
    }
    return dev;
}

/** @brief Copy @p bytes from @p host to device buffer @p dev at byte @p offset. */
int gv_cuda_upload_at(void *cctx, void *dev, size_t offset, const void *host, size_t bytes) {
    if (gv_cuda_bind(cctx) != 0 || !dev || !host) return -1;
    if (bytes == 0) return 0;
    return cudaMemcpy((char *)dev + offset, host, bytes, cudaMemcpyHostToDevice) == cudaSuccess ? 0 : -1;
}

/** @brief Free a device buffer from gv_cuda_upload (NULL-safe). */
void gv_cuda_free(void *cctx, void *dev) {
    if (!dev || gv_cuda_bind(cctx) != 0) return;
    cudaFree(dev);
}

/**
 * @brief Distance matrix num_queries x num_vectors. Each of queries, database and out may be
 *        host or device memory as flagged; host inputs are staged, host output is copied back.
 */
int gv_cuda_compute_distances(void *cctx,
                              const float *queries, int queries_on_device, size_t num_queries,
                              const float *database, int database_on_device, size_t num_vectors,
                              size_t dim, int metric, float *out, int out_on_device) {
    float *d_q = NULL, *d_db = NULL, *d_out = NULL;
    const float *qp = queries, *dbp = database;
    float *op = out;
    size_t q_bytes = num_queries * dim * sizeof(float);
    size_t db_bytes = num_vectors * dim * sizeof(float);
    size_t out_bytes = num_queries * num_vectors * sizeof(float);
    size_t q0 = 0;
    int rc = -1;

    if (!queries || !database || !out || num_queries == 0 || num_vectors == 0 || dim == 0) return -1;
    if (num_queries > SIZE_MAX / num_vectors / sizeof(float)) return -1;
    if (gv_cuda_bind(cctx) != 0) return -1;

    if (!queries_on_device) {
        if (cudaMalloc((void **)&d_q, q_bytes) != cudaSuccess) goto done;
        if (cudaMemcpy(d_q, queries, q_bytes, cudaMemcpyHostToDevice) != cudaSuccess) goto done;
        qp = d_q;
    }
    if (!database_on_device) {
        if (cudaMalloc((void **)&d_db, db_bytes) != cudaSuccess) goto done;
        if (cudaMemcpy(d_db, database, db_bytes, cudaMemcpyHostToDevice) != cudaSuccess) goto done;
        dbp = d_db;
    }
    if (!out_on_device) {
        if (cudaMalloc((void **)&d_out, out_bytes) != cudaSuccess) goto done;
        op = d_out;
    }

    for (q0 = 0; q0 < num_queries; q0 += GV_GRID_Y_MAX) {
        size_t nb = num_queries - q0 < GV_GRID_Y_MAX ? num_queries - q0 : GV_GRID_Y_MAX;
        dim3 block(GV_CUDA_BLOCK);
        dim3 grid((unsigned)((num_vectors + GV_CUDA_BLOCK - 1) / GV_CUDA_BLOCK), (unsigned)nb);
        gv_distance_kernel<<<grid, block>>>(qp + q0 * dim, dbp, op + q0 * num_vectors,
                                            nb, num_vectors, dim, metric);
        if (cudaGetLastError() != cudaSuccess) goto done;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) goto done;
    if (!out_on_device &&
        cudaMemcpy(out, d_out, out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) goto done;
    rc = 0;

done:
    cudaFree(d_q);
    cudaFree(d_db);
    cudaFree(d_out);
    return rc;
}

/**
 * @brief Exact k-NN over every vector: results per query sorted ascending, padded with
 *        (SIZE_MAX, FLT_MAX) when fewer than @p k vectors qualify. Queries and outputs are host
 *        memory; @p database is host or device memory as flagged.
 */
int gv_cuda_knn_search(void *cctx, const float *queries, size_t num_queries,
                       const float *database, int database_on_device,
                       size_t num_vectors, size_t dim, int metric, size_t k, float radius,
                       size_t *indices, float *distances) {
    float *d_q = NULL, *d_db = NULL, *list_d = NULL, *out_d = NULL;
    size_t *list_i = NULL, *out_i = NULL;
    int *blk_cnt = NULL;
    const float *dbp = database;
    size_t kk, per_query, qb, seg_len, q0;
    int segs = 1;
    int rc = -1;

    if (!queries || !database || !indices || !distances) return -1;
    if (num_queries == 0 || num_vectors == 0 || dim == 0 || k == 0) return -1;
    kk = k < num_vectors ? k : num_vectors;
    if (kk > (size_t)INT_MAX) return -1;
    if (gv_cuda_bind(cctx) != 0) return -1;

    while (segs < GV_KNN_MAX_SEGS &&
           num_vectors / (size_t)(segs * 2) >= (size_t)GV_KNN_THREADS * 8) {
        segs *= 2;
    }
    per_query = (size_t)segs * GV_KNN_THREADS * kk * (sizeof(float) + sizeof(size_t));
    while (segs > 1 && per_query > GV_KNN_SCRATCH_BUDGET) {
        segs /= 2;
        per_query /= 2;
    }
    seg_len = (num_vectors + (size_t)segs - 1) / (size_t)segs;
    qb = GV_KNN_SCRATCH_BUDGET / per_query;
    if (qb == 0) qb = 1;
    if (qb > num_queries) qb = num_queries;
    if (qb > GV_GRID_Y_MAX) qb = GV_GRID_Y_MAX;

    if (cudaMalloc((void **)&d_q, num_queries * dim * sizeof(float)) != cudaSuccess) goto done;
    if (cudaMemcpy(d_q, queries, num_queries * dim * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess) goto done;
    if (!database_on_device) {
        if (cudaMalloc((void **)&d_db, num_vectors * dim * sizeof(float)) != cudaSuccess) goto done;
        if (cudaMemcpy(d_db, database, num_vectors * dim * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) goto done;
        dbp = d_db;
    }
    if (cudaMalloc((void **)&list_d, qb * segs * GV_KNN_THREADS * kk * sizeof(float)) != cudaSuccess) goto done;
    if (cudaMalloc((void **)&list_i, qb * segs * GV_KNN_THREADS * kk * sizeof(size_t)) != cudaSuccess) goto done;
    if (cudaMalloc((void **)&blk_cnt, qb * segs * sizeof(int)) != cudaSuccess) goto done;
    if (cudaMalloc((void **)&out_d, qb * k * sizeof(float)) != cudaSuccess) goto done;
    if (cudaMalloc((void **)&out_i, qb * k * sizeof(size_t)) != cudaSuccess) goto done;

    for (q0 = 0; q0 < num_queries; q0 += qb) {
        size_t nb = num_queries - q0 < qb ? num_queries - q0 : qb;
        dim3 grid1((unsigned)segs, (unsigned)nb);
        gv_knn_block_kernel<<<grid1, GV_KNN_THREADS>>>(d_q + q0 * dim, dbp, num_vectors, dim,
                                                       metric, (int)kk, radius, seg_len, segs,
                                                       list_d, list_i, blk_cnt);
        if (cudaGetLastError() != cudaSuccess) goto done;
        gv_knn_final_kernel<<<(unsigned)nb, (unsigned)segs>>>(list_d, list_i, blk_cnt, segs,
                                                              (int)kk, k, out_i, out_d);
        if (cudaGetLastError() != cudaSuccess) goto done;
        if (cudaMemcpy(indices + q0 * k, out_i, nb * k * sizeof(size_t),
                       cudaMemcpyDeviceToHost) != cudaSuccess) goto done;
        if (cudaMemcpy(distances + q0 * k, out_d, nb * k * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) goto done;
    }
    rc = 0;

done:
    cudaFree(d_q);
    cudaFree(d_db);
    cudaFree(list_d);
    cudaFree(list_i);
    cudaFree(blk_cnt);
    cudaFree(out_d);
    cudaFree(out_i);
    return rc;
}

} /* extern "C" */

#endif /* GV_HAVE_CUDA */
