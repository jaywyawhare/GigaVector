/**
 * @file diskann.c
 * @brief DiskANN: SSD-backed Vamana graph index for datasets exceeding RAM.
 *
 * Implements the Vamana graph algorithm with:
 *   - Greedy search + robust pruning (alpha-controlled)
 *   - Beam search starting from the medoid entry point
 *   - PQ-compressed vectors for in-memory neighbor distance estimates
 *   - Full vectors stored in sector-aligned disk pages, read via pread()
 *   - LRU cache for frequently accessed disk pages
 *   - Lazy deletion with tombstone flags
 *   - Persistence: graph adjacency lists + PQ codebooks + metadata header
 */

#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdatomic.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <time.h>

#include "core/compat.h"
#include "storage/disk_layout.h"

#ifdef _WIN32
#include <windows.h>
#include <io.h>
static ssize_t pread(int fd, void *buf, size_t count, long long offset) {
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) return -1;
    OVERLAPPED ov = {0};
    ov.Offset     = (DWORD)((UINT64)offset & 0xFFFFFFFF);
    ov.OffsetHigh = (DWORD)((UINT64)offset >> 32);
    DWORD nread = 0;
    if (!ReadFile(h, buf, (DWORD)count, &nread, &ov)) return -1;
    return (ssize_t)nread;
}
static ssize_t pwrite(int fd, const void *buf, size_t count, long long offset) {
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) return -1;
    OVERLAPPED ov = {0};
    ov.Offset     = (DWORD)((UINT64)offset & 0xFFFFFFFF);
    ov.OffsetHigh = (DWORD)((UINT64)offset >> 32);
    DWORD nwritten = 0;
    if (!WriteFile(h, buf, (DWORD)count, &nwritten, &ov)) return -1;
    return (ssize_t)nwritten;
}
#else
#include <unistd.h>
#endif

#include <pthread.h>
#include "core/config.h"
#include "core/simd_target.h"
#if GV_HAVE_TARGET_AVX2
#include <immintrin.h>
#endif

#include "core/id_bitmap.h"
#include "index/diskann.h"
#include "index/ivf_base.h"
#include "storage/disk_page_cache.h"
#include "core/io_batch.h"
#include "core/utils.h"
#include "core/atomic_file.h"
#include "core/scope.h"
#include "search/distance.h"

#define DISKANN_MAGIC           0x44414E4E
#define DISKANN_VERSION         4
#define DISKANN_VERSION_MIN     1
#define DISKANN_DEFAULT_DEGREE  64
#define DISKANN_DEFAULT_ALPHA   1.2f
#define DISKANN_DEFAULT_BUILD_BW  128
#define DISKANN_DEFAULT_SEARCH_BW 64
#define DISKANN_BUILD_BATCH     64    /**< Nodes per thread that are linked against the same graph. */
#define DISKANN_DEFAULT_CACHE_MB  256
#define DISKANN_ENTRY_SEEDS       96  /**< Evenly strided extra entry points; one medoid strands queries on clustered data. */
#define DISKANN_PQ_MAX_AUTO_M     128 /**< Auto PQ uses dim/2 sub-quantizers, capped here. */
#define DISKANN_MAX_DEGREE_LIMIT  65536
#define DISKANN_BUILD_SEED        0x9E3779B97F4A7C15ULL
#define DISKANN_PQ_KSUB           256
#define DISKANN_INITIAL_CAPACITY  1024
#define DISKANN_STAT_ADD(field, n) atomic_fetch_add_explicit(&(field), (uint64_t)(n), memory_order_relaxed)

#ifndef DISKANN_IO_BEAM
#define DISKANN_IO_BEAM 4
#endif

#define DISKANN_SCAN_ROWS 4096u
#define DISKANN_SCAN_BATCH 64u
#define DISKANN_SPARSE_SHARE 0.5
#define DISKANN_FEW_FOUND 4u

typedef struct {
    size_t m;
    size_t dsub;
    size_t ksub;
    float *codebooks;
    float *codebooks_t;
    int trained;
} DiskANN_PQ;

typedef struct DiskANN_CachePage {
    size_t page_id;
    struct DiskANN_CachePage *lru_prev;
    struct DiskANN_CachePage *lru_next;
    struct DiskANN_CachePage *hash_next;
    size_t len;
    float data[];
} DiskANN_CachePage;

#define DISKANN_CACHE_SHARDS 16
#define DISKANN_CACHE_ADMIT_EVERY 8 /**< A full shard takes one in this many new nodes, so hubs outlast one-time visits. */

typedef struct {
    pthread_mutex_t lock;
    DiskANN_CachePage **buckets;
    size_t nbuckets;
    DiskANN_CachePage *lru_head;
    DiskANN_CachePage *lru_tail;
    size_t used_bytes;
    size_t max_bytes;
    size_t offered;
} DiskANN_CacheShard;

typedef struct {
    DiskANN_CacheShard shards[DISKANN_CACHE_SHARDS];
    _Atomic uint64_t hits;
    _Atomic uint64_t misses;
} DiskANN_Cache;

typedef struct {
    size_t *neighbors;
    size_t neighbor_count;
    uint32_t settled;     /**< Leading neighbours that one prune kept together. */
    uint32_t settled_at;  /**< GV_DiskANNIndex::moves at that prune. */
    int deleted;
} DiskANN_Node;

struct GV_DiskANNIndex {
    size_t dimension;
    GV_DistanceType metric;
    size_t max_degree;
    float alpha;
    size_t build_beam_width;
    size_t search_beam_width;
    size_t sector_size;
    size_t pq_dim;

    DiskANN_Node *nodes;
    size_t count;
    size_t capacity;
    size_t deleted_count;
    uint8_t *pq_codes;
    size_t pq_codes_cap;
    size_t medoid;

    size_t *free_ids;
    size_t free_count;
    size_t free_cap;

    DiskANN_PQ pq;

    char *data_path;
    int data_fd;
    size_t slot_size;
    int packed;
    size_t node_bytes;
    size_t nodes_per_sector;
    size_t node_span;

    int disable_slot_reuse;
    uint32_t moves;     /**< Bumped when an existing id gets another vector. */

    int graph_on_disk;
    int graph_flushed;
    char *graph_path;
    int graph_fd;
    size_t graph_slot_bytes;
    int graph_colocated;

    DiskANN_Cache cache;
    GV_DiskPageCache *shared_page_cache;
    unsigned long long shared_cache_id;   /**< Prefix of this index's keys in the shared cache, new at each attach. */

    _Atomic uint64_t disk_reads;
    _Atomic uint64_t total_search_latency_ns;
    _Atomic uint64_t total_searches;

    pthread_rwlock_t lock;
};

/** @brief Capacity of a RAM neighbour array: max_degree plus build slack. */
static size_t diskann_nbr_cap(const GV_DiskANNIndex *index) {
    return index->max_degree + (index->max_degree * 3 + 9) / 10;
}

/** @brief Node id's PQ code row, or NULL when the index has no PQ table. */
static inline const uint8_t *diskann_code(const GV_DiskANNIndex *index, size_t id) {
    return index->pq_codes ? index->pq_codes + id * index->pq.m : NULL;
}

/**
 * @brief Grow the PQ code table to hold rows codes (no-op without trained PQ).
 * @return 0 on success, -1 on allocation failure (table unchanged).
 */
static int diskann_codes_reserve(GV_DiskANNIndex *index, size_t rows) {
    if (!index->pq.trained || index->pq.m == 0 || rows <= index->pq_codes_cap) return 0;
    uint8_t *t = (uint8_t *)gv_realloc(index->pq_codes, rows * index->pq.m);
    if (!t) return -1;
    memset(t + index->pq_codes_cap * index->pq.m, 0, (rows - index->pq_codes_cap) * index->pq.m);
    index->pq_codes = t;
    index->pq_codes_cap = rows;
    return 0;
}

typedef struct {
    float *dist;
    GV_DistanceType metric;
} DiskANN_ExactOut;

static void diskann_pq_init(DiskANN_PQ *pq);
static int diskann_pq_train(DiskANN_PQ *pq, const float *data, size_t count, size_t dimension,
                            size_t pq_dim, size_t num_threads);
static void diskann_pq_encode(const DiskANN_PQ *pq, const float *vec, uint8_t *code);
static float diskann_pq_distance(const DiskANN_PQ *pq, const float *query, const uint8_t *code);
static void diskann_pq_destroy(DiskANN_PQ *pq);
static void diskann_pq_transpose(DiskANN_PQ *pq);

static int diskann_cache_init(DiskANN_Cache *cache, size_t max_mb, size_t dimension);
static int diskann_cache_get(DiskANN_Cache *cache, size_t page_id, void *out, size_t len);
static void diskann_cache_put(DiskANN_Cache *cache, size_t page_id, const void *data, size_t len);
static void diskann_cache_destroy(DiskANN_Cache *cache);
static int diskann_page_cache_lookup(GV_DiskANNIndex *index, size_t page_id, void *out, size_t len);
static void diskann_page_cache_store(GV_DiskANNIndex *index, size_t page_id, const void *data, size_t len);
static void diskann_page_cache_invalidate(GV_DiskANNIndex *index, size_t page_id);

static int diskann_disk_open(GV_DiskANNIndex *index);
static int diskann_disk_write_vector(GV_DiskANNIndex *index, size_t vec_index, const float *data);
static int diskann_disk_read_vector(GV_DiskANNIndex *index, size_t vec_index, float *out);
static void diskann_disk_close(GV_DiskANNIndex *index);

static int diskann_graph_open(GV_DiskANNIndex *index);
static int diskann_graph_write_node(GV_DiskANNIndex *index, size_t node_id);
static int diskann_graph_read_node(const GV_DiskANNIndex *index, size_t node_id,
                                   uint32_t *slot_buf, size_t *out_ids, size_t *out_count);
static int diskann_graph_append_neighbor(GV_DiskANNIndex *index, size_t node_id,
                                         size_t new_id, uint32_t *slot_buf);
static int diskann_flush_graph(GV_DiskANNIndex *index);
static const size_t *diskann_node_neighbors(const GV_DiskANNIndex *index, size_t node_id,
                                            uint32_t *slot_buf, size_t *scratch, size_t *out_count);

static size_t diskann_compute_medoid(const float *data, size_t count, size_t dimension);
static int diskann_greedy_search(const GV_DiskANNIndex *index, const float *query,
                                  size_t beam_width, size_t *visited,
                                  DiskANN_ExactOut *exact, size_t *visited_count, size_t max_visited,
                                  const GV_IdBitmap *allowed, size_t *expanded);
static void diskann_robust_prune(GV_DiskANNIndex *index, size_t node_id, const float *data, const size_t *candidates,
                                 const float *distances, size_t cand_count, size_t settled);
static size_t diskann_settled(const GV_DiskANNIndex *index, const DiskANN_Node *node);

/** @brief Full-vector distance of @p a and @p b under @p metric (smaller is closer). */
static float diskann_distance_m(const GV_DiskANNIndex *index, const float *a, const float *b,
                                GV_DistanceType metric) {
    return gv_distance_raw(a, b, index->dimension, metric);
}

/** @brief Metric the graph is built and navigated in (L2 for DOT_PRODUCT, which only reranks). */
static GV_DistanceType diskann_graph_metric(const GV_DiskANNIndex *index) {
    return index->metric == GV_DISTANCE_DOT_PRODUCT ? GV_DISTANCE_EUCLIDEAN : index->metric;
}

/** @brief Distance of @p a and @p b in the graph metric. */
static float diskann_distance(const GV_DiskANNIndex *index, const float *a, const float *b) {
    return diskann_distance_m(index, a, b, diskann_graph_metric(index));
}

typedef struct {
    size_t index;
    float distance;
    int expanded;
} DiskANN_Candidate;

static int diskann_cand_compare(const void *a, const void *b) {
    const DiskANN_Candidate *ca = (const DiskANN_Candidate *)a;
    const DiskANN_Candidate *cb = (const DiskANN_Candidate *)b;
    if (ca->distance < cb->distance) return -1;
    if (ca->distance > cb->distance) return 1;
    return 0;
}

static void diskann_pq_init(DiskANN_PQ *pq) {
    memset(pq, 0, sizeof(DiskANN_PQ));
    pq->ksub = DISKANN_PQ_KSUB;
}

typedef struct {
    DiskANN_PQ *pq;
    const float *data;
    size_t dimension, train_n, count;
    size_t mi_start, mi_end;
    int failed;
} DiskANN_PQTrainWork;

/** Lloyd k-means for sub-quantizers [mi_start, mi_end) on a strided sample. */
static void *diskann_pq_train_worker(void *arg) {
    DiskANN_PQTrainWork *w = (DiskANN_PQTrainWork *)arg;
    DiskANN_PQ *pq = w->pq;
    size_t dsub = pq->dsub, ksub = pq->ksub, n = w->train_n;
    float *subvecs = (float *)gv_alloc(n * dsub * sizeof(float));
    uint32_t *assign = (uint32_t *)gv_alloc(n * sizeof(uint32_t));
    float *sums = (float *)gv_alloc(ksub * dsub * sizeof(float));
    uint32_t *counts = (uint32_t *)gv_alloc(ksub * sizeof(uint32_t));
    float *cbt = (float *)gv_alloc(ksub * dsub * sizeof(float));
    float *dist = (float *)gv_alloc(ksub * sizeof(float));
    if (!subvecs || !assign || !sums || !counts || !cbt || !dist) {
        w->failed = 1;
        goto out;
    }

    for (size_t mi = w->mi_start; mi < w->mi_end; mi++) {
        float *cb = &pq->codebooks[mi * ksub * dsub];
        for (size_t i = 0; i < n; i++) {
            size_t src = (n == w->count) ? i : (size_t)(((uint64_t)i * w->count) / n);
            memcpy(&subvecs[i * dsub], &w->data[src * w->dimension + mi * dsub], dsub * sizeof(float));
        }
        for (size_t k = 0; k < ksub; k++) {
            memcpy(&cb[k * dsub], &subvecs[((k * n) / ksub) * dsub], dsub * sizeof(float));
        }

        for (size_t iter = 0; iter < 10; iter++) {
            for (size_t k = 0; k < ksub; k++)
                for (size_t d = 0; d < dsub; d++) cbt[d * ksub + k] = cb[k * dsub + d];
            for (size_t i = 0; i < n; i++) assign[i] = (uint32_t)ivf_nearest_column(&subvecs[i * dsub], cbt, ksub, dsub, dist, NULL);

            memset(sums, 0, ksub * dsub * sizeof(float));
            memset(counts, 0, ksub * sizeof(uint32_t));
            for (size_t i = 0; i < n; i++) {
                uint32_t k = assign[i];
                counts[k]++;
                for (size_t d = 0; d < dsub; d++) sums[k * dsub + d] += subvecs[i * dsub + d];
            }
            for (size_t k = 0; k < ksub; k++) {
                if (counts[k] == 0) continue;
                for (size_t d = 0; d < dsub; d++) cb[k * dsub + d] = sums[k * dsub + d] / (float)counts[k];
            }
        }
    }
out:
    gv_free(dist);
    gv_free(cbt);
    gv_free(counts);
    gv_free(sums);
    gv_free(assign);
    gv_free(subvecs);
    return NULL;
}

static int diskann_pq_train(DiskANN_PQ *pq, const float *data, size_t count,
                             size_t dimension, size_t pq_dim, size_t num_threads) {
    if (count == 0 || dimension == 0) return -1;

    if (pq_dim == 0) {
        pq->m = dimension / 2;
        if (pq->m > DISKANN_PQ_MAX_AUTO_M) pq->m = DISKANN_PQ_MAX_AUTO_M;
        if (pq->m == 0) pq->m = 1;
        while (pq->m > 1 && dimension % pq->m != 0) {
            pq->m--;
        }
    } else {
        pq->m = pq_dim;
        if (dimension % pq->m != 0) {
            while (pq->m > 1 && dimension % pq->m != 0) {
                pq->m--;
            }
        }
    }

    pq->dsub = dimension / pq->m;
    pq->ksub = DISKANN_PQ_KSUB;
    if (count < pq->ksub) {
        pq->ksub = count;
    }

    gv_free(pq->codebooks);
    pq->codebooks = NULL;
    gv_free(pq->codebooks_t);
    pq->codebooks_t = NULL;
    pq->trained = 0;
    pq->codebooks = (float *)gv_calloc(pq->m * pq->ksub * pq->dsub, sizeof(float));
    if (!pq->codebooks) return -1;

    size_t train_n = count;
    if (train_n > pq->ksub * 256) train_n = pq->ksub * 256;

    if (num_threads == 0) num_threads = 1;
    if (num_threads > pq->m) num_threads = pq->m;
    DiskANN_PQTrainWork works[64] = {{0}};
    pthread_t tids[64];
    if (num_threads > 64) num_threads = 64;
    size_t spawned = 0;
    for (size_t t = 0; t < num_threads; t++) {
        works[t] = (DiskANN_PQTrainWork){ pq, data, dimension, train_n, count,
                                          pq->m * t / num_threads, pq->m * (t + 1) / num_threads, 0 };
    }
    for (size_t t = 1; t < num_threads; t++) {
        if (pthread_create(&tids[spawned], NULL, diskann_pq_train_worker, &works[t]) == 0) {
            spawned++;
        } else {
            diskann_pq_train_worker(&works[t]);
        }
    }
    diskann_pq_train_worker(&works[0]);
    for (size_t t = 0; t < spawned; t++) pthread_join(tids[t], NULL);
    for (size_t t = 0; t < num_threads; t++) {
        if (works[t].failed) {
            gv_free(pq->codebooks);
            pq->codebooks = NULL;
            return -1;
        }
    }

    pq->trained = 1;
    diskann_pq_transpose(pq);
    return 0;
}

static void diskann_pq_encode(const DiskANN_PQ *pq, const float *vec, uint8_t *code) {
    if (pq->codebooks_t && pq->ksub <= DISKANN_PQ_KSUB) {
        float dist[DISKANN_PQ_KSUB];
        for (size_t mi = 0; mi < pq->m; mi++) {
            code[mi] = (uint8_t)ivf_nearest_column(&vec[mi * pq->dsub], &pq->codebooks_t[mi * pq->dsub * pq->ksub],
                                                   pq->ksub, pq->dsub, dist, NULL);
        }
        return;
    }
    for (size_t mi = 0; mi < pq->m; mi++) {
        const float *subvec = &vec[mi * pq->dsub];
        const float *subcodebook = &pq->codebooks[mi * pq->ksub * pq->dsub];

        float min_dist = FLT_MAX;
        uint8_t best_code = 0;

        for (size_t k = 0; k < pq->ksub; k++) {
            float dist = gv_l2sq_raw(subvec, &subcodebook[k * pq->dsub], pq->dsub);
            if (dist < min_dist) {
                min_dist = dist;
                best_code = (uint8_t)k;
            }
        }

        code[mi] = best_code;
    }
}

static float diskann_pq_distance(const DiskANN_PQ *pq, const float *query, const uint8_t *code) {
    float total = 0.0f;
    for (size_t mi = 0; mi < pq->m; mi++) {
        const float *subquery = &query[mi * pq->dsub];
        const float *centroid = &pq->codebooks[mi * pq->ksub * pq->dsub + code[mi] * pq->dsub];
        total += gv_l2sq_raw(subquery, centroid, pq->dsub);
    }
    return total;
}

/** Fill lut (m * ksub) with each sub-query's squared distance to every centroid. */
static void diskann_pq_build_lut(const DiskANN_PQ *pq, const float *query, float *lut) {
    size_t ksub = pq->ksub, dsub = pq->dsub;
    for (size_t mi = 0; mi < pq->m; mi++) {
        const float *subquery = &query[mi * dsub];
        float *row = &lut[mi * ksub];
        if (pq->codebooks_t) {
            memset(row, 0, ksub * sizeof(float));
            for (size_t d = 0; d < dsub; d++) {
                const float q = subquery[d];
                const float *col = &pq->codebooks_t[(mi * dsub + d) * ksub];
                for (size_t c = 0; c < ksub; c++) {
                    float t = q - col[c];
                    row[c] += t * t;
                }
            }
        } else {
            const float *cb = &pq->codebooks[mi * ksub * dsub];
            for (size_t c = 0; c < ksub; c++) row[c] = gv_l2sq_raw(subquery, &cb[c * dsub], dsub);
        }
    }
}

#if GV_HAVE_TARGET_AVX2
/** AVX2 LUT distance, gathering 8 sub-quantizers' table entries per step. */
GV_TARGET_AVX2 static float diskann_pq_lut_distance_avx2(const DiskANN_PQ *pq, const float *lut,
                                                         const uint8_t *code) {
    size_t mi = 0;
    const __m256i rows = _mm256_mullo_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                                            _mm256_set1_epi32((int)pq->ksub));
    __m256 acc = _mm256_setzero_ps();
    for (; mi + 8 <= pq->m; mi += 8) {
        __m256i idx = _mm256_add_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(code + mi))),
                                       rows);
        acc = _mm256_add_ps(acc, _mm256_i32gather_ps(lut + mi * pq->ksub, idx, 4));
    }
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float total = _mm_cvtss_f32(s);
    for (; mi < pq->m; mi++) total += lut[mi * pq->ksub + code[mi]];
    return total;
}

/** AVX2 batched LUT distances; requires pq->m % 8 == 0. */
GV_TARGET_AVX2 static void diskann_pq_lut_distance_batch_avx2(const DiskANN_PQ *pq, const float *lut,
                                                              const uint8_t *codes, const size_t *ids,
                                                              size_t n, float *out) {
    const __m256i rows = _mm256_mullo_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                                            _mm256_set1_epi32((int)pq->ksub));
    const size_t step = 8 * pq->ksub;
    for (size_t i = 0; i < n; i++) {
        const uint8_t *code = codes + ids[i] * pq->m;
        const float *tab = lut;
        __m256 acc = _mm256_setzero_ps();
        for (size_t mi = 0; mi < pq->m; mi += 8, tab += step) {
            __m256i idx = _mm256_add_epi32(
                _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(code + mi))), rows);
            acc = _mm256_add_ps(acc, _mm256_i32gather_ps(tab, idx, 4));
        }
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_movehdup_ps(s));
        out[i] = _mm_cvtss_f32(s);
    }
}
#endif

/** PQ distance from a precomputed query lookup table. */
static float diskann_pq_lut_distance(const DiskANN_PQ *pq, const float *lut, const uint8_t *code) {
#if GV_HAVE_TARGET_AVX2
    if (gv_cpu_has_avx2_fma()) return diskann_pq_lut_distance_avx2(pq, lut, code);
#endif
    float total = 0.0f;
    for (size_t mi = 0; mi < pq->m; mi++) total += lut[mi * pq->ksub + code[mi]];
    return total;
}

/**
 * @brief LUT distances for n nodes whose codes are rows of a contiguous table.
 * @param codes Code table (pq->m bytes per node id).
 * @param ids Node ids to score.
 * @param out Receives the n distances.
 */
static void diskann_pq_lut_distance_batch(const DiskANN_PQ *pq, const float *lut, const uint8_t *codes,
                                          const size_t *ids, size_t n, float *out) {
#if GV_HAVE_TARGET_AVX2
    if (gv_cpu_has_avx2_fma()) {
        if (pq->m % 8 == 0) {
            diskann_pq_lut_distance_batch_avx2(pq, lut, codes, ids, n, out);
        } else {
            for (size_t i = 0; i < n; i++)
                out[i] = diskann_pq_lut_distance_avx2(pq, lut, codes + ids[i] * pq->m);
        }
        return;
    }
#endif
    for (size_t i = 0; i < n; i++) out[i] = diskann_pq_lut_distance(pq, lut, codes + ids[i] * pq->m);
}

/** Rebuild the transposed codebooks used by the LUT build. */
static void diskann_pq_transpose(DiskANN_PQ *pq) {
    gv_free(pq->codebooks_t);
    pq->codebooks_t = NULL;
    if (!pq->codebooks) return;
    size_t m = pq->m, ksub = pq->ksub, dsub = pq->dsub;
    pq->codebooks_t = (float *)gv_alloc(m * dsub * ksub * sizeof(float));
    if (!pq->codebooks_t) return;
    for (size_t mi = 0; mi < m; mi++)
        for (size_t c = 0; c < ksub; c++)
            for (size_t d = 0; d < dsub; d++)
                pq->codebooks_t[(mi * dsub + d) * ksub + c] = pq->codebooks[(mi * ksub + c) * dsub + d];
}

/** @brief Write the vector @p code stands for to @p out. */
static void diskann_pq_decode(const DiskANN_PQ *pq, const uint8_t *code, float *out) {
    for (size_t mi = 0; mi < pq->m; mi++)
        memcpy(out + mi * pq->dsub, &pq->codebooks[(mi * pq->ksub + code[mi]) * pq->dsub], pq->dsub * sizeof(float));
}

static void diskann_pq_destroy(DiskANN_PQ *pq) {
    gv_free(pq->codebooks);
    pq->codebooks = NULL;
    gv_free(pq->codebooks_t);
    pq->codebooks_t = NULL;
    pq->trained = 0;
}

/** Size the node cache for max_mb across its shards; returns 0, or -1 on OOM. */
static int diskann_cache_init(DiskANN_Cache *cache, size_t max_mb, size_t dimension) {
    memset(cache, 0, sizeof(DiskANN_Cache));
    atomic_init(&cache->hits, 0);
    atomic_init(&cache->misses, 0);
    size_t max_bytes = max_mb * 1024 * 1024 / DISKANN_CACHE_SHARDS;
    size_t per_shard = max_bytes / (dimension * sizeof(float));
    for (size_t s = 0; s < DISKANN_CACHE_SHARDS; s++) {
        DiskANN_CacheShard *sh = &cache->shards[s];
        sh->max_bytes = max_bytes;
        sh->nbuckets = 16;
        while (sh->nbuckets < per_shard) sh->nbuckets <<= 1;
        sh->buckets = (DiskANN_CachePage **)gv_calloc(sh->nbuckets, sizeof(DiskANN_CachePage *));
        if (!sh->buckets) {
            for (size_t t = 0; t < s; t++) {
                gv_free(cache->shards[t].buckets);
                pthread_mutex_destroy(&cache->shards[t].lock);
            }
            return -1;
        }
        pthread_mutex_init(&sh->lock, NULL);
    }
    return 0;
}

static DiskANN_CacheShard *diskann_cache_shard(DiskANN_Cache *cache, size_t page_id) {
    return &cache->shards[page_id % DISKANN_CACHE_SHARDS];
}

static size_t diskann_cache_bucket(const DiskANN_CacheShard *cache, size_t page_id) {
    return (page_id / DISKANN_CACHE_SHARDS) & (cache->nbuckets - 1);
}

static void diskann_cache_lru_remove(DiskANN_CacheShard *cache, DiskANN_CachePage *page) {
    if (page->lru_prev) page->lru_prev->lru_next = page->lru_next;
    else cache->lru_head = page->lru_next;

    if (page->lru_next) page->lru_next->lru_prev = page->lru_prev;
    else cache->lru_tail = page->lru_prev;

    page->lru_prev = NULL;
    page->lru_next = NULL;
}

static void diskann_cache_lru_push_front(DiskANN_CacheShard *cache, DiskANN_CachePage *page) {
    page->lru_prev = NULL;
    page->lru_next = cache->lru_head;
    if (cache->lru_head) cache->lru_head->lru_prev = page;
    cache->lru_head = page;
    if (!cache->lru_tail) cache->lru_tail = page;
}

/** Copy the first len bytes of cached node page_id into out; returns 1 on a hit, 0 when fewer are cached. */
static int diskann_cache_get(DiskANN_Cache *root, size_t page_id, void *out, size_t len) {
    DiskANN_CacheShard *cache = diskann_cache_shard(root, page_id);
    pthread_mutex_lock(&cache->lock);
    DiskANN_CachePage *cur = cache->buckets[diskann_cache_bucket(cache, page_id)];
    while (cur && cur->page_id != page_id) cur = cur->hash_next;
    if (cur && cur->len < len) cur = NULL;
    if (cur) {
        diskann_cache_lru_remove(cache, cur);
        diskann_cache_lru_push_front(cache, cur);
        memcpy(out, cur->data, len);
    }
    pthread_mutex_unlock(&cache->lock);
    atomic_fetch_add_explicit(cur ? &root->hits : &root->misses, 1, memory_order_relaxed);
    return cur != NULL;
}

/** Unlink node page_id from its bucket and the recency list and free it; the shard lock is held. */
static void diskann_cache_drop(DiskANN_CacheShard *cache, size_t page_id) {
    DiskANN_CachePage **pp = &cache->buckets[diskann_cache_bucket(cache, page_id)];
    while (*pp && (*pp)->page_id != page_id) pp = &(*pp)->hash_next;
    DiskANN_CachePage *cur = *pp;
    if (!cur) return;
    *pp = cur->hash_next;
    diskann_cache_lru_remove(cache, cur);
    cache->used_bytes -= cur->len;
    gv_free(cur);
}

/** Cache the first len bytes of node page_id in place of what was held for it; a full shard declines most. */
static void diskann_cache_put(DiskANN_Cache *root, size_t page_id, const void *data, size_t len) {
    DiskANN_CacheShard *cache = diskann_cache_shard(root, page_id);
    size_t bi = diskann_cache_bucket(cache, page_id);
    pthread_mutex_lock(&cache->lock);
    int full = cache->used_bytes + len > cache->max_bytes;
    DiskANN_CachePage *page = full && cache->offered++ % DISKANN_CACHE_ADMIT_EVERY != 0
        ? NULL : (DiskANN_CachePage *)gv_alloc(sizeof(DiskANN_CachePage) + len);
    if (!page) {
        pthread_mutex_unlock(&cache->lock);
        return;
    }
    page->page_id = page_id;
    page->len = len;
    memcpy(page->data, data, len);
    diskann_cache_drop(cache, page_id);
    while (cache->lru_tail && cache->used_bytes + len > cache->max_bytes) {
        diskann_cache_drop(cache, cache->lru_tail->page_id);
    }
    page->hash_next = cache->buckets[bi];
    cache->buckets[bi] = page;
    diskann_cache_lru_push_front(cache, page);
    cache->used_bytes += len;
    pthread_mutex_unlock(&cache->lock);
}

/** Copy the first len bytes of node page_id from the attached shared cache or the index's own into out; 1 on a hit. */
static int diskann_page_cache_lookup(GV_DiskANNIndex *index, size_t page_id, void *out, size_t len)
{
    if (index->shared_page_cache) {
        char key[128];
        snprintf(key, sizeof(key), "dann:%llu:%zu", index->shared_cache_id, page_id);
        size_t cached = 0;
        const uint8_t *data = gv_disk_page_cache_lookup(index->shared_page_cache, key, &cached);
        if (data && cached >= len) {
            memcpy(out, data, len);
            return 1;
        }
        atomic_fetch_add_explicit(&index->cache.misses, 1, memory_order_relaxed);
        return 0;
    }
    return diskann_cache_get(&index->cache, page_id, out, len);
}

static void diskann_page_cache_store(GV_DiskANNIndex *index, size_t page_id, const void *data, size_t len)
{
    if (index->shared_page_cache) {
        char key[128];
        snprintf(key, sizeof(key), "dann:%llu:%zu", index->shared_cache_id, page_id);
        gv_disk_page_cache_insert(index->shared_page_cache, key, (const uint8_t *)data, len);
        return;
    }
    diskann_cache_put(&index->cache, page_id, data, len);
}

static void diskann_cache_remove(DiskANN_Cache *root, size_t page_id) {
    DiskANN_CacheShard *cache = diskann_cache_shard(root, page_id);
    pthread_mutex_lock(&cache->lock);
    diskann_cache_drop(cache, page_id);
    pthread_mutex_unlock(&cache->lock);
}

/** Bytes of nodes currently cached across all shards. */
static size_t diskann_cache_bytes(DiskANN_Cache *root) {
    size_t n = 0;
    for (size_t s = 0; s < DISKANN_CACHE_SHARDS; s++) {
        pthread_mutex_lock(&root->shards[s].lock);
        n += root->shards[s].used_bytes;
        pthread_mutex_unlock(&root->shards[s].lock);
    }
    return n;
}

static void diskann_page_cache_invalidate(GV_DiskANNIndex *index, size_t page_id) {
    if (index->shared_page_cache) {
        char key[128];
        snprintf(key, sizeof(key), "dann:%llu:%zu", index->shared_cache_id, page_id);
        gv_disk_page_cache_remove(index->shared_page_cache, key);
    }
    diskann_cache_remove(&index->cache, page_id);
}

static void diskann_cache_destroy(DiskANN_Cache *root) {
    for (size_t s = 0; s < DISKANN_CACHE_SHARDS; s++) {
        DiskANN_CacheShard *cache = &root->shards[s];
        if (!cache->buckets) continue;
        for (size_t i = 0; i < cache->nbuckets; i++) {
            DiskANN_CachePage *cur = cache->buckets[i];
            while (cur) {
                DiskANN_CachePage *next = cur->hash_next;
                gv_free(cur);
                cur = next;
            }
        }
        gv_free(cache->buckets);
        cache->buckets = NULL;
        cache->nbuckets = 0;
        cache->lru_head = NULL;
        cache->lru_tail = NULL;
        cache->used_bytes = 0;
        pthread_mutex_destroy(&cache->lock);
    }
}

/**
 * @brief Write a whole buffer at a file offset, retrying short/interrupted writes.
 * @param fd File descriptor.
 * @param buf Source buffer.
 * @param len Bytes to write.
 * @param offset Absolute file offset.
 * @return 0 on success, -1 on error.
 */
static int diskann_pwrite_all(int fd, const void *buf, size_t len, long long offset) {
    const char *p = (const char *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t ret = pwrite(fd, p + done, len - done, offset + (long long)done);
        if (ret < 0) { if (errno == EINTR) continue; return -1; }
        done += (size_t)ret;
    }
    return 0;
}

/**
 * @brief Read up to len bytes at a file offset, retrying interrupted reads, stopping at EOF.
 * @param fd File descriptor.
 * @param buf Destination buffer.
 * @param len Bytes requested.
 * @param offset Absolute file offset.
 * @return Bytes read (may be < len at EOF) on success, -1 on error.
 */
static ssize_t diskann_pread_all(int fd, void *buf, size_t len, long long offset) {
    char *p = (char *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t ret = pread(fd, p + done, len - done, offset + (long long)done);
        if (ret < 0) { if (errno == EINTR) continue; return -1; }
        if (ret == 0) break;
        done += (size_t)ret;
    }
    return (ssize_t)done;
}

/** @brief Choose how node records are laid out in the data file. */
static void diskann_layout(GV_DiskANNIndex *index, int packed) {
    size_t vec_bytes = index->dimension * sizeof(float);
    size_t sector = index->sector_size;
    index->packed = packed;
    index->graph_slot_bytes = (size_t)(1 + index->max_degree) * sizeof(uint32_t);
    index->slot_size = ((vec_bytes + sector - 1) / sector) * sector;
    if (packed) {
        index->node_bytes = vec_bytes + index->graph_slot_bytes;
        index->nodes_per_sector = index->node_bytes <= sector ? sector / index->node_bytes : 0;
        index->node_span = ((index->node_bytes + sector - 1) / sector) * sector;
    } else {
        index->node_bytes = index->slot_size;
        index->nodes_per_sector = 0;
        index->node_span = index->slot_size;
    }
}

/** @brief Byte offset of node id's record (its vector) in the data file. */
static inline uint64_t diskann_node_off(const GV_DiskANNIndex *index, size_t id) {
    if (index->nodes_per_sector) {
        return (uint64_t)(id / index->nodes_per_sector) * index->sector_size +
               (uint64_t)(id % index->nodes_per_sector) * index->node_bytes;
    }
    return (uint64_t)id * index->node_span;
}

/**
 * @brief Open (create if absent) the on-disk vector data file.
 * @param index Index instance.
 * @return 0 on success, -1 on error.
 */
static int diskann_disk_open(GV_DiskANNIndex *index) {
    if (!index->data_path) return -1;

    index->data_fd = open(index->data_path, O_RDWR | O_CREAT, 0644);
    if (index->data_fd < 0) return -1;
#ifdef POSIX_FADV_RANDOM
    (void)posix_fadvise(index->data_fd, 0, 0, POSIX_FADV_RANDOM);
#endif

    return 0;
}

static int diskann_disk_write_vector(GV_DiskANNIndex *index, size_t vec_index, const float *data) {
    if (index->data_fd < 0) return -1;

    long long offset = (long long)diskann_node_off(index, vec_index);
    if (diskann_pwrite_all(index->data_fd, data, index->dimension * sizeof(float), offset) != 0) return -1;

    diskann_page_cache_invalidate(index, vec_index);
    return 0;
}

static int diskann_disk_read_vector(GV_DiskANNIndex *index, size_t vec_index, float *out) {
    if (index->data_fd < 0) return -1;

    size_t vec_bytes = index->dimension * sizeof(float);
    if (diskann_page_cache_lookup(index, vec_index, out, vec_bytes)) return 0;

    DISKANN_STAT_ADD(index->disk_reads, 1);
    ssize_t got = diskann_pread_all(index->data_fd, out, vec_bytes,
                                    (long long)diskann_node_off(index, vec_index));
    if (got < 0 || (size_t)got < vec_bytes) return -1;
    diskann_page_cache_store(index, vec_index, out, vec_bytes);
    return 0;
}

static void diskann_disk_close(GV_DiskANNIndex *index) {
    if (index->data_fd >= 0) {
        close(index->data_fd);
        index->data_fd = -1;
    }
}

/** @brief Byte offset of node_id's adjacency slot within graph_fd. */
static inline uint64_t diskann_graph_off(const GV_DiskANNIndex *index, size_t node_id) {
    if (index->graph_colocated) return diskann_node_off(index, node_id) + index->dimension * sizeof(float);
    return (uint64_t)node_id * index->graph_slot_bytes;
}

/**
 * @brief Open the out-of-core adjacency store.
 * @param index Index instance.
 * @return 0 on success (including when out-of-core is disabled), -1 on error.
 */
static int diskann_graph_open(GV_DiskANNIndex *index) {
    if (!index->graph_on_disk) return 0;
    if (index->graph_fd >= 0) return 0;
    if (!index->data_path) return -1;

    index->graph_slot_bytes = (size_t)(1 + index->max_degree) * sizeof(uint32_t);
    size_t vec_bytes = index->dimension * sizeof(float);
    if (index->data_fd >= 0 &&
        (index->packed || vec_bytes + index->graph_slot_bytes <= index->slot_size)) {
        index->graph_fd = dup(index->data_fd);
        if (index->graph_fd < 0) return -1;
        index->graph_colocated = 1;
        return 0;
    }

    index->graph_colocated = 0;
    if (!index->graph_path) {
        size_t n = strlen(index->data_path) + sizeof(".graph");
        index->graph_path = (char *)gv_alloc(n);
        if (!index->graph_path) return -1;
        snprintf(index->graph_path, n, "%s.graph", index->data_path);
    }
    index->graph_fd = open(index->graph_path, O_RDWR | O_CREAT, 0644);
    if (index->graph_fd < 0) return -1;
    return 0;
}

/**
 * @brief Write one node's adjacency list to its disk slot.
 * @param index Index instance.
 * @param node_id Node position.
 * @return 0 on success, -1 on error.
 */
static int diskann_graph_write_node(GV_DiskANNIndex *index, size_t node_id) {
    if (index->graph_fd < 0 || index->graph_slot_bytes == 0) return -1;

    const DiskANN_Node *node = &index->nodes[node_id];
    size_t count = node->neighbor_count;
    if (count > index->max_degree) count = index->max_degree;

    uint32_t *buf = (uint32_t *)gv_calloc(1 + index->max_degree, sizeof(uint32_t));
    if (!buf) return -1;
    buf[0] = (uint32_t)count;
    for (size_t i = 0; i < count; i++) buf[1 + i] = (uint32_t)node->neighbors[i];

    int rc = diskann_pwrite_all(index->graph_fd, buf, index->graph_slot_bytes,
                                (long long)diskann_graph_off(index, node_id));
    if (index->graph_colocated) diskann_page_cache_invalidate(index, node_id);
    gv_free(buf);
    return rc;
}

/**
 * @brief Read one node's adjacency list from its disk slot.
 * @param index Index instance.
 * @param node_id Node position.
 * @param slot_buf Caller-owned scratch of (1 + max_degree) uint32_t.
 * @param out_ids Caller buffer of at least max_degree ids.
 * @param out_count Receives the neighbour count (0 for an unwritten slot).
 * @return 0 on success, -1 on error.
 */
static int diskann_graph_read_node(const GV_DiskANNIndex *index, size_t node_id,
                                   uint32_t *slot_buf, size_t *out_ids, size_t *out_count) {
    *out_count = 0;
    if (index->graph_fd < 0 || index->graph_slot_bytes == 0) return -1;

    ssize_t got = diskann_pread_all(index->graph_fd, slot_buf, index->graph_slot_bytes,
                                    (long long)diskann_graph_off(index, node_id));
    if (got < 0) return -1;
    if ((size_t)got < index->graph_slot_bytes) return 0;

    size_t count = (size_t)slot_buf[0];
    if (count > index->max_degree) count = index->max_degree;
    for (size_t i = 0; i < count; i++) out_ids[i] = (size_t)slot_buf[1 + i];
    *out_count = count;

    DISKANN_STAT_ADD(((GV_DiskANNIndex *)index)->disk_reads, 1);
    return 0;
}

/** @brief Bytes one expansion reads per node: adjacency slot, plus the vector when co-located. */
static size_t diskann_graph_read_len(const GV_DiskANNIndex *index) {
    return index->graph_slot_bytes + (index->graph_colocated ? index->dimension * sizeof(float) : 0);
}

/**
 * @brief Fetch several nodes' adjacency lists, those the node cache lacks in one batched read.
 * @param index Index instance (graph flushed to disk).
 * @param ids Node positions to read.
 * @param n Number of nodes (at most DISKANN_IO_BEAM).
 * @param buf Scratch of n * diskann_graph_read_len() bytes (4-byte aligned); results stay in it.
 * @param out_nbrs Receives node p's neighbour ids (pointing into buf).
 * @param out_counts Receives each node's neighbour count (0 if unwritten or unreadable).
 * @param out_vecs If non-NULL, receives node p's vector (pointing into buf) or NULL.
 */
static void diskann_graph_read_nodes(const GV_DiskANNIndex *index, const size_t *ids, size_t n,
                                     void *buf, const uint32_t **out_nbrs, size_t *out_counts,
                                     const float **out_vecs) {
    size_t vec_bytes = index->graph_colocated ? index->dimension * sizeof(float) : 0;
    size_t len = vec_bytes + index->graph_slot_bytes;
    char *base = (char *)buf;
    GV_IoRead reqs[DISKANN_IO_BEAM];
    size_t miss[DISKANN_IO_BEAM], nmiss = 0;
    GV_DiskANNIndex *idx = (GV_DiskANNIndex *)index;
    for (size_t p = 0; p < n; p++) {
        out_counts[p] = 0;
        if (out_vecs) out_vecs[p] = vec_bytes ? (const float *)(const void *)(base + p * len) : NULL;
        if (vec_bytes && diskann_page_cache_lookup(idx, ids[p], base + p * len, len)) continue;
        reqs[nmiss] = (GV_IoRead){ index->graph_fd, base + p * len, len,
                                   diskann_graph_off(index, ids[p]) - vec_bytes, 0 };
        miss[nmiss++] = p;
    }
    if (nmiss) {
        (void)gv_io_read_batch(reqs, nmiss);
        DISKANN_STAT_ADD(idx->disk_reads, nmiss);
    }
    size_t failed = 0;
    for (size_t r = 0; r < nmiss; r++) {
        size_t p = miss[r];
        if (reqs[r].res == (long long)len) {
            if (vec_bytes) diskann_page_cache_store(idx, ids[p], base + p * len, len);
            continue;
        }
        failed |= (size_t)1 << p;
        if (out_vecs && reqs[r].res < (long long)vec_bytes) out_vecs[p] = NULL;
    }
    for (size_t p = 0; p < n; p++) {
        const uint32_t *slot = (const uint32_t *)(const void *)(base + p * len + vec_bytes);
        out_nbrs[p] = slot + 1;
        if (!(failed >> p & 1)) out_counts[p] = slot[0] > index->max_degree ? index->max_degree : (size_t)slot[0];
    }
}

/**
 * @brief Insert a candidate into the ascending list, keeping only the best keep entries.
 * @param c Candidate array, sorted ascending by distance.
 * @param count In/out number of entries in c.
 * @param keep Maximum entries retained.
 * @param id Node id.
 * @param dist Its distance; ties go after existing equal distances.
 */
static inline void diskann_cand_insert(DiskANN_Candidate *c, size_t *count, size_t keep,
                                       size_t id, float dist) {
    size_t n = *count;
    if (n >= keep && dist >= c[keep - 1].distance) return;
    size_t lo = 0, hi = n < keep ? n : keep;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (c[mid].distance > dist) hi = mid;
        else lo = mid + 1;
    }
    size_t last = n < keep ? n : keep - 1;
    memmove(&c[lo + 1], &c[lo], (last - lo) * sizeof(*c));
    c[lo].index = id;
    c[lo].distance = dist;
    c[lo].expanded = 0;
    if (n < keep) *count = n + 1;
}

/**
 * @brief Add the back-edge node_id -> new_id to an on-disk adjacency slot.
 * @param index Index instance.
 * @param node_id Node whose slot is updated.
 * @param new_id Neighbour id to add.
 * @param slot_buf Caller-owned scratch of (1 + max_degree) uint32_t.
 * @return 1 if the slot changed, 0 if no-op (already present, or full without PQ), -1 on error.
 */
static int diskann_graph_append_neighbor(GV_DiskANNIndex *index, size_t node_id,
                                         size_t new_id, uint32_t *slot_buf) {
    if (index->graph_fd < 0 || index->graph_slot_bytes == 0) return -1;

    ssize_t got = diskann_pread_all(index->graph_fd, slot_buf, index->graph_slot_bytes,
                                    (long long)diskann_graph_off(index, node_id));
    if (got < 0) return -1;
    if ((size_t)got < index->graph_slot_bytes) {
        memset(slot_buf, 0, index->graph_slot_bytes);
    }

    size_t count = (size_t)slot_buf[0];
    if (count > index->max_degree) count = index->max_degree;
    for (size_t i = 0; i < count; i++) {
        if (slot_buf[1 + i] == (uint32_t)new_id) return 0;
    }
    DiskANN_Node *node = &index->nodes[node_id];
    if (count >= index->max_degree) {
        if (!index->pq_codes) return 0;
        size_t *ids = (size_t *)gv_alloc((count + 1) * sizeof(size_t));
        if (!ids) return -1;
        size_t c = 0;
        for (size_t i = 0; i <= count; i++) {
            ids[c] = i < count ? (size_t)slot_buf[1 + i] : new_id;
            if (ids[c] < index->count) c++;
        }
        diskann_robust_prune(index, node_id, NULL, ids, NULL, c, c > count ? diskann_settled(index, node) : 0);
        gv_free(ids);
        int rc = node->neighbors ? diskann_graph_write_node(index, node_id) : -1;
        gv_free(node->neighbors);
        node->neighbors = NULL;
        return rc == 0 ? 1 : -1;
    }

    slot_buf[1 + count] = (uint32_t)new_id;
    slot_buf[0] = (uint32_t)(count + 1);
    int wrote = diskann_pwrite_all(index->graph_fd, slot_buf, index->graph_slot_bytes,
                                   (long long)diskann_graph_off(index, node_id));
    if (index->graph_colocated) diskann_page_cache_invalidate(index, node_id);
    if (wrote != 0) return -1;
    node->neighbor_count = count + 1;
    return 1;
}

/**
 * @brief Flush all in-RAM adjacency lists to disk and free them (neighbor_count kept).
 * @param index Index instance.
 * @return 0 on success (no-op if already flushed or out-of-core is off), -1 on error.
 */
static int diskann_flush_graph(GV_DiskANNIndex *index) {
    if (!index->graph_on_disk || index->graph_flushed) return 0;
    if (diskann_graph_open(index) != 0) return -1;

    for (size_t i = 0; i < index->count; i++) {
        if (diskann_graph_write_node(index, i) != 0) return -1;
    }
    for (size_t i = 0; i < index->count; i++) {
        gv_free(index->nodes[i].neighbors);
        index->nodes[i].neighbors = NULL;
    }
    index->graph_flushed = 1;
    return 0;
}

/**
 * @brief Return a node's adjacency list (RAM pointer, or disk slot read into scratch).
 * @param index Index instance.
 * @param node_id Node position.
 * @param slot_buf Caller-owned uint32_t scratch (used only out-of-core).
 * @param scratch Caller buffer of at least max_degree ids (used only out-of-core).
 * @param out_count Receives the neighbour count.
 * @return Pointer to the neighbour ids (scratch when flushed, live array otherwise).
 */
static const size_t *diskann_node_neighbors(const GV_DiskANNIndex *index, size_t node_id,
                                            uint32_t *slot_buf, size_t *scratch, size_t *out_count) {
    if (!index->graph_flushed) {
        *out_count = index->nodes[node_id].neighbor_count;
        return index->nodes[node_id].neighbors;
    }
    if (diskann_graph_read_node(index, node_id, slot_buf, scratch, out_count) != 0) {
        *out_count = 0;
    }
    return scratch;
}

static size_t diskann_compute_medoid(const float *data, size_t count, size_t dimension) {
    if (count == 0) return 0;

    float *centroid = (float *)gv_calloc(dimension, sizeof(float));
    if (!centroid) return 0;

    for (size_t i = 0; i < count; i++) {
        for (size_t d = 0; d < dimension; d++) {
            centroid[d] += data[i * dimension + d];
        }
    }
    for (size_t d = 0; d < dimension; d++) {
        centroid[d] /= (float)count;
    }

    size_t best = 0;
    float best_dist = FLT_MAX;
    for (size_t i = 0; i < count; i++) {
        float dist = gv_l2sq_raw(&data[i * dimension], centroid, dimension);
        if (dist < best_dist) {
            best_dist = dist;
            best = i;
        }
    }

    gv_free(centroid);
    return best;
}

static _Thread_local uint32_t *dk_ts_visited = NULL;
static _Thread_local size_t    dk_ts_cap = 0;
static _Thread_local uint32_t  dk_ts_epoch = 0;
static _Thread_local int       dk_ts_registered = 0;

/** Release this thread's visited table when the thread exits. */
static void dk_ts_cleanup(void *unused) {
    (void)unused;
    gv_free(dk_ts_visited);
    dk_ts_visited = NULL;
    dk_ts_cap = 0;
}
GV_TLS_KEY_DEFINE(dk_ts_key, dk_ts_once, dk_ts_key_make, dk_ts_cleanup)

/**
 * @brief This thread's epoch-tagged visited table for @p n ids, with a fresh epoch.
 * @param epoch Receives the tag marking an id as seen in this pass.
 * @return The table, or NULL on allocation failure.
 */
static uint32_t *diskann_visit_begin(size_t n, uint32_t *epoch) {
    if (!dk_ts_registered) {
        GV_TLS_KEY_ENSURE(dk_ts_once, dk_ts_key_make);
        pthread_setspecific(dk_ts_key, (void *)1);
        dk_ts_registered = 1;
    }
    if (n > dk_ts_cap) {
        size_t nc = dk_ts_cap ? dk_ts_cap : 1024;
        while (nc < n) nc *= 2;
        uint32_t *t = (uint32_t *)gv_realloc(dk_ts_visited, nc * sizeof(uint32_t));
        if (!t) return NULL;
        memset(t + dk_ts_cap, 0, (nc - dk_ts_cap) * sizeof(uint32_t));
        dk_ts_visited = t;
        dk_ts_cap = nc;
    }
    if (++dk_ts_epoch == 0) {
        memset(dk_ts_visited, 0, dk_ts_cap * sizeof(uint32_t));
        dk_ts_epoch = 1;
    }
    *epoch = dk_ts_epoch;
    return dk_ts_visited;
}

/**
 * @brief Beam search from the medoid plus strided seed nodes; deleted nodes route but are not reported.
 * @param visited Receives up to @p max_visited live (and allowed) ids in expansion order.
 * @param expanded Receives the number of nodes expanded; may be NULL.
 * @return 0 on success, -1 on allocation failure.
 */
static int diskann_greedy_search(const GV_DiskANNIndex *index, const float *query,
                                  size_t beam_width, size_t *visited,
                                  DiskANN_ExactOut *exact, size_t *visited_count, size_t max_visited,
                                  const GV_IdBitmap *allowed, size_t *expanded) {
    *visited_count = 0;
    if (index->count == 0) return 0;

    uint32_t epoch = 0;
    uint32_t *seen = diskann_visit_begin(index->count, &epoch);
    if (!seen) return -1;

    size_t cand_cap = beam_width * 4;
    if (cand_cap < 256) cand_cap = 256;

    size_t keep = beam_width * 2;
    if (keep == 0) keep = 1;
    if (keep > cand_cap) keep = cand_cap;

    size_t dim = index->dimension;
    size_t io_beam = index->graph_flushed ? DISKANN_IO_BEAM : 1;
    const uint8_t *codes = index->pq_codes;
    const size_t code_m = index->pq.m;
    int use_pq = index->pq.trained && codes;
    size_t fresh_cap = diskann_nbr_cap(index);

    size_t cand_bytes = cand_cap * sizeof(DiskANN_Candidate);
    size_t fresh_bytes = fresh_cap * sizeof(size_t);
    size_t fdist_bytes = fresh_cap * sizeof(float);
    size_t vec_bytes = dim * sizeof(float);
    size_t slot_bytes = index->graph_flushed ? io_beam * diskann_graph_read_len(index) : 0;
    size_t lut_bytes = use_pq ? index->pq.m * index->pq.ksub * sizeof(float) : 0;
    char *scratch = (char *)gv_alloc(cand_bytes + fresh_bytes + fdist_bytes + vec_bytes + slot_bytes + lut_bytes);
    if (!scratch) return -1;
    DiskANN_Candidate *candidates = (DiskANN_Candidate *)scratch;
    size_t *fresh = (size_t *)(scratch + cand_bytes);
    float *fdist = (float *)(void *)(scratch + cand_bytes + fresh_bytes);
    float *lut = use_pq ? (float *)(void *)(scratch + cand_bytes + fresh_bytes + fdist_bytes) : NULL;
    float *vec_buf = (float *)(void *)(scratch + cand_bytes + fresh_bytes + fdist_bytes + lut_bytes);
    uint32_t *slot_buf = slot_bytes
        ? (uint32_t *)(scratch + cand_bytes + fresh_bytes + fdist_bytes + lut_bytes + vec_bytes) : NULL;
    size_t cand_count = 0;

    if (lut) diskann_pq_build_lut(&index->pq, query, lut);

    size_t start = index->medoid;
    if (start >= index->count) start = 0;

    float start_dist = FLT_MAX;
    if (lut) {
        start_dist = diskann_pq_lut_distance(&index->pq, lut, codes + start * code_m);
    } else if (diskann_disk_read_vector((GV_DiskANNIndex *)index, start, vec_buf) == 0) {
        start_dist = diskann_distance(index, query, vec_buf);
    }

    candidates[0].index = start;
    candidates[0].distance = start_dist;
    candidates[0].expanded = 0;
    cand_count = 1;
    seen[start] = epoch;

    size_t seeds = index->count < DISKANN_ENTRY_SEEDS ? index->count : DISKANN_ENTRY_SEEDS;
    for (size_t j = 0; j < seeds; j++) {
        size_t id = j * index->count / seeds;
        if (seen[id] == epoch) continue;
        seen[id] = epoch;
        float d;
        if (lut) {
            d = diskann_pq_lut_distance(&index->pq, lut, codes + id * code_m);
        } else if (diskann_disk_read_vector((GV_DiskANNIndex *)index, id, vec_buf) == 0) {
            d = diskann_distance(index, query, vec_buf);
        } else {
            continue;
        }
        diskann_cand_insert(candidates, &cand_count, keep, id, d);
    }

    size_t result_count = 0, scored = cand_count, opened = 0;

    while (result_count < max_visited) {
        size_t picks[DISKANN_IO_BEAM];
        size_t np = 0;
        for (size_t i = 0; i < cand_count && np < io_beam; i++) {
            if (candidates[i].expanded) continue;
            candidates[i].expanded = 1;
            picks[np++] = candidates[i].index;
        }
        if (np == 0) break;
        opened += np;

        size_t pick_counts[DISKANN_IO_BEAM];
        const uint32_t *disk_nbrs[DISKANN_IO_BEAM] = {0};
        const size_t *ram_nbrs[DISKANN_IO_BEAM] = {0};
        const float *pick_vecs[DISKANN_IO_BEAM] = {0};
        if (index->graph_flushed) {
            diskann_graph_read_nodes(index, picks, np, slot_buf, disk_nbrs, pick_counts,
                                     exact ? pick_vecs : NULL);
        } else {
            ram_nbrs[0] = diskann_node_neighbors(index, picks[0], NULL, NULL, &pick_counts[0]);
        }

        for (size_t p = 0; p < np && result_count < max_visited; p++) {
            if (index->deleted_count && index->nodes[picks[p]].deleted) continue;
            if (!allowed || gv_id_bitmap_contains(allowed, (uint64_t)picks[p])) {
                if (exact) {
                    exact->dist[result_count] = pick_vecs[p]
                        ? diskann_distance_m(index, query, pick_vecs[p], exact->metric) : NAN;
                }
                visited[result_count++] = picks[p];
            }
        }

        for (size_t p = 0; p < np; p++) {
            size_t nbr_count = pick_counts[p] < fresh_cap ? pick_counts[p] : fresh_cap;
            size_t nf = 0;
            for (size_t ni = 0; ni < nbr_count; ni++) {
                size_t neighbor = disk_nbrs[p] ? (size_t)disk_nbrs[p][ni] : ram_nbrs[p][ni];
                if (neighbor >= index->count || seen[neighbor] == epoch) continue;
                seen[neighbor] = epoch;
                if (lut) __builtin_prefetch(codes + neighbor * code_m, 0, 3);
                fresh[nf++] = neighbor;
            }

            if (lut) {
                diskann_pq_lut_distance_batch(&index->pq, lut, codes, fresh, nf, fdist);
            } else {
                size_t w = 0;
                for (size_t i = 0; i < nf; i++) {
                    if (diskann_disk_read_vector((GV_DiskANNIndex *)index, fresh[i], vec_buf) != 0) continue;
                    fresh[w] = fresh[i];
                    fdist[w++] = diskann_distance(index, query, vec_buf);
                }
                nf = w;
            }
            scored += nf;
            for (size_t i = 0; i < nf; i++) diskann_cand_insert(candidates, &cand_count, keep, fresh[i], fdist[i]);
        }
    }

    gv_search_work_add(lut ? 0 : scored, lut ? scored : 0);
    *visited_count = result_count;
    if (expanded) *expanded = opened;
    gv_free(scratch);
    return 0;
}

typedef struct {
    const float *row;
    size_t id;
    float distance;
    int settled;
} DiskANN_PruneCand;

/** Order prune candidates by ascending distance to the node being pruned. */
static int diskann_prune_cand_compare(const void *a, const void *b) {
    float da = ((const DiskANN_PruneCand *)a)->distance;
    float db = ((const DiskANN_PruneCand *)b)->distance;
    return (da > db) - (da < db);
}

/** @brief Vector @p id as prune compares it: a row of @p data, else its PQ reconstruction or a disk read into @p buf; NULL if unreadable. */
static const float *diskann_prune_row(GV_DiskANNIndex *index, const float *data, size_t id, float *buf) {
    if (data) return &data[id * index->dimension];
    if (index->pq.trained && index->pq_codes) {
        diskann_pq_decode(&index->pq, diskann_code(index, id), buf);
        return buf;
    }
    return diskann_disk_read_vector(index, id, buf) == 0 ? buf : NULL;
}

/** @brief How many leading neighbours of @p node still occlude none of each other. */
static size_t diskann_settled(const GV_DiskANNIndex *index, const DiskANN_Node *node) {
    return node->settled_at == index->moves ? node->settled : 0;
}

/** @brief Whether one of the @p n @p kept vectors is within @p limit of @p row; EUCLIDEAN compares squares. */
static int diskann_occluded(const float *row, const float *const *kept, size_t n, size_t dim, GV_DistanceType type,
                            float limit) {
    for (size_t i = 0; i < n; i += 4) {
        const float *const *k = kept + i;
        size_t last = n - i < 4 ? n - i - 1 : 3;
        float d[4];
        gv_distance_batch4_sq(row, k[0], k[last < 1 ? last : 1], k[last < 2 ? last : 2], k[last], dim, type,
                              &d[0], &d[1], &d[2], &d[3]);
        if (d[0] <= limit || d[1] <= limit || d[2] <= limit || d[3] <= limit) return 1;
    }
    return 0;
}

/**
 * @brief Alpha-prune node_id's candidates into its neighbor list.
 * @param data Every vector in RAM (build), or NULL to use PQ codes, else disk reads.
 * @param distances Distance of each candidate, or NULL to compute them here.
 * @param settled Leading candidates known to occlude none of each other.
 */
static void diskann_robust_prune(GV_DiskANNIndex *index, size_t node_id, const float *data, const size_t *candidates,
                                 const float *distances, size_t cand_count, size_t settled) {
    DiskANN_Node *node = &index->nodes[node_id];
    size_t max_degree = index->max_degree, dim = index->dimension;
    int pq = !data && index->pq.trained && index->pq_codes;
    GV_DistanceType type = pq ? GV_DISTANCE_EUCLIDEAN : diskann_graph_metric(index);
    int squares = !pq && type == GV_DISTANCE_EUCLIDEAN;

    DiskANN_PruneCand *cands = (DiskANN_PruneCand *)gv_alloc((cand_count + 1) * sizeof(DiskANN_PruneCand));
    size_t *pruned = (size_t *)gv_alloc(diskann_nbr_cap(index) * sizeof(size_t));
    const float **kept = (const float **)gv_alloc(2 * max_degree * sizeof(float *));
    float *buf = data ? NULL : (float *)gv_alloc((cand_count + 1) * dim * sizeof(float));
    const float *self = NULL;
    if (cands && pruned && kept && (data || buf) && !distances)
        self = diskann_prune_row(index, data, node_id, buf ? buf + cand_count * dim : NULL);
    if (!cands || !pruned || !kept || (!data && !buf) || (!distances && !self)) {
        gv_free(buf);
        gv_free(kept);
        gv_free(pruned);
        gv_free(cands);
        return;
    }
    size_t n = 0;
    for (size_t i = 0; i < cand_count; i++) {
        size_t id = candidates[i];
        if (id == node_id || index->nodes[id].deleted) continue;
        const float *row = diskann_prune_row(index, data, id, buf ? buf + i * dim : NULL);
        if (!distances && !row) continue;
        float d = distances ? distances[i] : pq ? gv_l2sq_raw(self, row, dim) : gv_distance_raw(self, row, dim, type);
        cands[n++] = (DiskANN_PruneCand){ row, id, d, i < settled };
    }
    qsort(cands, n, sizeof(DiskANN_PruneCand), diskann_prune_cand_compare);

    const float **fresh = kept + max_degree;
    size_t pruned_count = 0, nkept = 0, nfresh = 0;
    for (size_t i = 0; i < n && pruned_count < max_degree; i++) {
        const DiskANN_PruneCand *c = &cands[i];
        float limit = c->distance / index->alpha;
        if (squares) limit *= limit;
        if (c->row && diskann_occluded(c->row, c->settled ? fresh : kept, c->settled ? nfresh : nkept, dim, type, limit))
            continue;
        pruned[pruned_count++] = c->id;
        if (!c->row) continue;
        kept[nkept++] = c->row;
        if (!c->settled) fresh[nfresh++] = c->row;
    }

    gv_free(buf);
    gv_free(kept);
    gv_free(cands);

    gv_free(node->neighbors);
    node->neighbors = pruned;
    node->neighbor_count = pruned_count;
    node->settled = (uint32_t)pruned_count;
    node->settled_at = index->moves;
}

/**
 * @brief Re-prune node nb over its current neighbours (plus extra) down to max_degree.
 * @param data Every vector in RAM (build), or NULL (PQ codes / disk reads).
 * @param extra An additional candidate id, or SIZE_MAX for none.
 */
static void diskann_reprune_node(GV_DiskANNIndex *index, size_t nb, const float *data, size_t extra) {
    const DiskANN_Node *n = &index->nodes[nb];
    size_t cnt = n->neighbor_count;
    size_t *cands = (size_t *)gv_alloc((cnt + 1) * sizeof(size_t));
    if (!cands) return;
    memcpy(cands, n->neighbors, cnt * sizeof(size_t));
    if (extra != SIZE_MAX) cands[cnt++] = extra;
    diskann_robust_prune(index, nb, data, cands, NULL, cnt, diskann_settled(index, n));
    gv_free(cands);
}

/**
 * @brief Add the edge nb -> id (Vamana back-edge).
 * @param limit max_degree for single inserts, diskann_nbr_cap() during a build.
 * @param data Every vector in RAM (build), or NULL (PQ codes / disk reads).
 */
static void diskann_add_back_edge(GV_DiskANNIndex *index, size_t nb, size_t id,
                                  size_t limit, const float *data) {
    DiskANN_Node *n = &index->nodes[nb];
    for (size_t j = 0; j < n->neighbor_count; j++) {
        if (n->neighbors[j] == id) return;
    }
    size_t cap = diskann_nbr_cap(index);
    if (limit > cap) limit = cap;
    if (!n->neighbors) {
        n->neighbor_count = 0;
        n->neighbors = (size_t *)gv_alloc(cap * sizeof(size_t));
        if (!n->neighbors) return;
    }
    if (n->neighbor_count < limit) {
        n->neighbors[n->neighbor_count++] = id;
        return;
    }
    diskann_reprune_node(index, nb, data, id);
}

void diskann_config_init(GV_DiskANNConfig *config) {
    if (!config) return;
    config->metric = GV_DISTANCE_EUCLIDEAN;
    config->max_degree = DISKANN_DEFAULT_DEGREE;
    config->alpha = DISKANN_DEFAULT_ALPHA;
    config->build_beam_width = DISKANN_DEFAULT_BUILD_BW;
    config->search_beam_width = DISKANN_DEFAULT_SEARCH_BW;
    config->pq_dim = 0;
    config->data_path = NULL;
    config->cache_size_mb = DISKANN_DEFAULT_CACHE_MB;
    config->sector_size = gv_disk_default_sector_size();
    config->graph_on_disk = 0;
    config->disable_slot_reuse = 0;
    config->force_in_memory = 0;
}

GV_DiskANNIndex *diskann_create(size_t dimension, const GV_DiskANNConfig *config) {
    if (dimension == 0) return NULL;

    GV_DiskANNIndex *index = (GV_DiskANNIndex *)gv_calloc(1, sizeof(GV_DiskANNIndex));
    if (!index) return NULL;

    index->dimension = dimension;
    index->metric = config ? config->metric : GV_DISTANCE_EUCLIDEAN;
    index->disable_slot_reuse = (config && config->disable_slot_reuse) ? 1 : 0;
    index->data_fd = -1;
    index->graph_fd = -1;
    index->graph_on_disk = (config && config->graph_on_disk) ? 1 : 0;

    if (config) {
        index->max_degree = config->max_degree > 0 ? config->max_degree : DISKANN_DEFAULT_DEGREE;
        index->alpha = config->alpha >= 1.0f ? config->alpha : DISKANN_DEFAULT_ALPHA;
        index->build_beam_width = config->build_beam_width > 0 ? config->build_beam_width : DISKANN_DEFAULT_BUILD_BW;
        index->search_beam_width = config->search_beam_width > 0 ? config->search_beam_width : DISKANN_DEFAULT_SEARCH_BW;
        index->sector_size = gv_disk_normalize_sector_size(config->sector_size);
        index->pq_dim = config->pq_dim;
    } else {
        index->max_degree = DISKANN_DEFAULT_DEGREE;
        index->alpha = DISKANN_DEFAULT_ALPHA;
        index->build_beam_width = DISKANN_DEFAULT_BUILD_BW;
        index->search_beam_width = DISKANN_DEFAULT_SEARCH_BW;
        index->sector_size = gv_disk_default_sector_size();
        index->pq_dim = 0;
    }

    diskann_layout(index, 1);

    if (config && config->data_path) {
        index->data_path = (char *)gv_alloc(strlen(config->data_path) + 1);
        if (!index->data_path) {
            gv_free(index);
            return NULL;
        }
        memcpy(index->data_path, config->data_path, strlen(config->data_path) + 1);
    } else {
        const char *default_path = "diskann_data.bin";
        index->data_path = (char *)gv_alloc(strlen(default_path) + 1);
        if (!index->data_path) {
            gv_free(index);
            return NULL;
        }
        memcpy(index->data_path, default_path, strlen(default_path) + 1);
    }

    if (diskann_disk_open(index) != 0) {
        gv_free(index->data_path);
        gv_free(index);
        return NULL;
    }

    if (index->graph_on_disk && diskann_graph_open(index) != 0) {
        diskann_disk_close(index);
        gv_free(index->graph_path);
        gv_free(index->data_path);
        gv_free(index);
        return NULL;
    }

    size_t cache_mb = (config && config->cache_size_mb > 0) ? config->cache_size_mb : DISKANN_DEFAULT_CACHE_MB;
    if (diskann_cache_init(&index->cache, cache_mb, dimension) != 0) {
        diskann_disk_close(index);
        if (index->graph_fd >= 0) close(index->graph_fd);
        gv_free(index->graph_path);
        gv_free(index->data_path);
        gv_free(index);
        return NULL;
    }

    diskann_pq_init(&index->pq);

    index->capacity = DISKANN_INITIAL_CAPACITY;
    index->nodes = (DiskANN_Node *)gv_calloc(index->capacity, sizeof(DiskANN_Node));
    if (!index->nodes) {
        diskann_disk_close(index);
        if (index->graph_fd >= 0) close(index->graph_fd);
        gv_free(index->graph_path);
        gv_free(index->data_path);
        gv_free(index);
        return NULL;
    }

    index->count = 0;
    index->medoid = 0;

    pthread_rwlock_init(&index->lock, NULL);

    return index;
}

void diskann_destroy(GV_DiskANNIndex *index) {
    if (!index) return;

    for (size_t i = 0; i < index->count; i++) {
        gv_free(index->nodes[i].neighbors);
    }
    gv_free(index->nodes);
    gv_free(index->pq_codes);
    gv_free(index->free_ids);

    diskann_pq_destroy(&index->pq);

    diskann_cache_destroy(&index->cache);

    diskann_disk_close(index);

    if (index->graph_fd >= 0) close(index->graph_fd);
    gv_free(index->graph_path);

    pthread_rwlock_destroy(&index->lock);

    gv_free(index->data_path);
    gv_free(index);
}

/** @brief Next value of a splitmix64 stream. */
static uint64_t diskann_rng_next(uint64_t *state) {
    uint64_t z = *state;
    *state += 0x9E3779B97F4A7C15ULL;
    return gv_mix64(z);
}

/** @brief Take the index's API lock exclusively. */
static void diskann_lock(const GV_DiskANNIndex *index) {
    pthread_rwlock_wrlock(&((GV_DiskANNIndex *)index)->lock);
}

/** @brief Take the index's API lock shared. */
static void diskann_rdlock(const GV_DiskANNIndex *index) {
    pthread_rwlock_rdlock(&((GV_DiskANNIndex *)index)->lock);
}

/** @brief Release the index's API lock. */
static void diskann_unlock(const GV_DiskANNIndex *index) {
    pthread_rwlock_unlock(&((GV_DiskANNIndex *)index)->lock);
}

/**
 * @brief Record a tombstoned slot id for reuse by a later insert.
 * @param index Index instance.
 * @param id Slot id to recycle.
 */
static void diskann_freelist_push(GV_DiskANNIndex *index, size_t id) {
    if (index->free_count == index->free_cap) {
        size_t nc = index->free_cap ? index->free_cap * 2 : 16;
        size_t *nf = (size_t *)gv_realloc(index->free_ids, nc * sizeof(size_t));
        if (!nf) return;
        index->free_ids = nf;
        index->free_cap = nc;
    }
    index->free_ids[index->free_count++] = id;
}

/** A build node's place in the beam; expanded ones are the prune candidates. */
typedef struct {
    float distance;
    uint32_t id;
    uint32_t expanded;
} DiskANN_BuildCand;

enum { DISKANN_BUILD_SEARCH, DISKANN_BUILD_PRUNE, DISKANN_BUILD_BACK_EDGES, DISKANN_BUILD_TRIM };

typedef struct {
    size_t target;
    size_t source;
} DiskANN_BackEdge;

/** What the workers of one build share. */
typedef struct {
    GV_DiskANNIndex *index;
    const float *data;
    const size_t *order;
    size_t threads, max_found;
    size_t base;            /**< Batch row 0 in order; everything before it is linked. */
    size_t *found;          /**< Up to max_found expanded ids per batch row. */
    float *found_dist;
    size_t *nfound;
    DiskANN_BackEdge *edges;
} DiskANN_Build;

typedef struct {
    const DiskANN_Build *build;
    int phase;
    size_t thread, start, end;
    void *scratch;
} DiskANN_BuildWork;

/** @brief Bytes of scratch one build worker needs. */
static size_t diskann_build_scratch_bytes(const GV_DiskANNIndex *index) {
    size_t cap = diskann_nbr_cap(index) + DISKANN_ENTRY_SEEDS;
    return cap * (sizeof(float *) + sizeof(float) + sizeof(uint32_t)) +
           (index->build_beam_width + 1) * sizeof(DiskANN_BuildCand);
}

/** @brief Insert into a beam of at most @p keep entries sorted by distance; returns the position, or @p keep if refused. */
static size_t diskann_build_cand_insert(DiskANN_BuildCand *c, size_t *count, size_t keep, uint32_t id, float dist) {
    size_t n = *count;
    if (n == keep && !(dist < c[n - 1].distance)) return keep;
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (c[mid].distance > dist) hi = mid;
        else lo = mid + 1;
    }
    size_t last = n < keep ? n : keep - 1;
    memmove(&c[lo + 1], &c[lo], (last - lo) * sizeof(*c));
    c[lo] = (DiskANN_BuildCand){ dist, id, 0 };
    if (n < keep) *count = n + 1;
    return lo;
}

/** @brief Beam search for the nodes already linked near batch row @p r; the ones it expands become prune candidates. */
static void diskann_build_search(const DiskANN_Build *p, size_t r, void *scratch) {
    const GV_DiskANNIndex *index = p->index;
    size_t dim = index->dimension, keep = index->build_beam_width, cap = diskann_nbr_cap(index) + DISKANN_ENTRY_SEEDS;
    const float *query = &p->data[p->order[p->base + r] * dim];
    GV_DistanceType type = diskann_graph_metric(index);
    size_t *found = &p->found[r * p->max_found];
    float *found_dist = &p->found_dist[r * p->max_found];
    const float **rows = (const float **)scratch;
    float *dist = (float *)(void *)(rows + cap);
    uint32_t *fresh = (uint32_t *)(void *)(dist + cap);
    DiskANN_BuildCand *beam = (DiskANN_BuildCand *)(void *)(fresh + cap);

    uint32_t epoch = 0;
    uint32_t *seen = diskann_visit_begin(index->count, &epoch);
    p->nfound[r] = 0;
    if (!seen) return;

    size_t nf = 0, count = 0, next = 0, out = 0;
    size_t seeds = p->base < DISKANN_ENTRY_SEEDS ? p->base : DISKANN_ENTRY_SEEDS;
    for (size_t j = 0; j < seeds; j++) {
        seen[p->order[j]] = epoch;
        fresh[nf++] = (uint32_t)p->order[j];
    }
    for (;;) {
        for (size_t i = 0; i < nf; i++) rows[i] = &p->data[fresh[i] * dim];
        gv_distance_gather(query, rows, nf, dim, type, dist);
        for (size_t i = 0; i < nf; i++) {
            size_t at = diskann_build_cand_insert(beam, &count, keep, fresh[i], dist[i]);
            if (at < next) next = at;
        }
        while (next < count && beam[next].expanded) next++;
        if (next == count || out == p->max_found) break;
        beam[next].expanded = 1;
        found[out] = beam[next].id;
        found_dist[out++] = beam[next].distance;
        const DiskANN_Node *node = &index->nodes[beam[next].id];
        for (size_t j = next + 1, ahead = 0; j < count && ahead < 2; j++) {
            if (beam[j].expanded) continue;
            const DiskANN_Node *soon = &index->nodes[beam[j].id];
            for (size_t b = 0; b < soon->neighbor_count * sizeof(size_t); b += 64)
                __builtin_prefetch((const char *)soon->neighbors + b, 0, 3);
            ahead++;
        }
        nf = 0;
        for (size_t j = 0; j < node->neighbor_count; j++) {
            size_t nb = node->neighbors[j];
            fresh[nf] = (uint32_t)nb;
            nf += seen[nb] != epoch;
            seen[nb] = epoch;
        }
        for (size_t j = 0; j < nf; j++) __builtin_prefetch(&p->data[(size_t)fresh[j] * dim], 0, 3);
    }
    p->nfound[r] = out;
}

/** @brief Worker for one phase of a build batch. */
static void *diskann_build_worker(void *arg) {
    DiskANN_BuildWork *w = (DiskANN_BuildWork *)arg;
    const DiskANN_Build *p = w->build;
    GV_DiskANNIndex *index = p->index;
    for (size_t r = w->start; r < w->end; r++) {
        switch (w->phase) {
        case DISKANN_BUILD_SEARCH:
            diskann_build_search(p, r, w->scratch);
            break;
        case DISKANN_BUILD_PRUNE:
            diskann_robust_prune(index, p->order[p->base + r], p->data, &p->found[r * p->max_found],
                                 &p->found_dist[r * p->max_found], p->nfound[r], 0);
            break;
        case DISKANN_BUILD_BACK_EDGES:
            if (p->edges[r].target % p->threads == w->thread)
                diskann_add_back_edge(index, p->edges[r].target, p->edges[r].source, diskann_nbr_cap(index), p->data);
            break;
        default:
            if (index->nodes[r].neighbor_count > index->max_degree)
                diskann_reprune_node(index, r, p->data, SIZE_MAX);
            break;
        }
    }
    return NULL;
}

/** @brief Run one build phase over [0, n); back-edges are split by target, everything else by range. */
static void diskann_build_run(DiskANN_BuildWork *wk, pthread_t *th, const DiskANN_Build *p, int phase, size_t n) {
    size_t spawned = 0;
    for (size_t t = 0; t < p->threads; t++) {
        int whole = phase == DISKANN_BUILD_BACK_EDGES;
        wk[t].build = p;
        wk[t].phase = phase;
        wk[t].thread = t;
        wk[t].start = whole ? 0 : n * t / p->threads;
        wk[t].end = whole ? n : n * (t + 1) / p->threads;
        if (t + 1 < p->threads && pthread_create(&th[spawned], NULL, diskann_build_worker, &wk[t]) == 0) spawned++;
        else diskann_build_worker(&wk[t]);
    }
    for (size_t t = 0; t < spawned; t++) pthread_join(th[t], NULL);
}

/**
 * @brief Link the nodes of @p order, the first as entry point, in batches: search, prune, then back-edges, each on every thread.
 * A batch at most doubles what is linked, for its nodes do not see each other.
 * @return 0 on success, -1 on allocation failure.
 */
static int diskann_build_graph(GV_DiskANNIndex *index, const float *data, const size_t *order, size_t threads) {
    size_t count = index->count;
    size_t batch = threads * DISKANN_BUILD_BATCH;
    if (batch > count) batch = count;
    size_t expand = index->build_beam_width * 2 < count ? index->build_beam_width * 2 : count;
    size_t degree = index->max_degree < expand ? index->max_degree : expand;
    size_t scratch = (diskann_build_scratch_bytes(index) + 63) & ~(size_t)63;
    DiskANN_Build p = { .index = index, .data = data, .order = order, .threads = threads, .max_found = expand };
    p.found = (size_t *)gv_alloc(batch * expand * sizeof(size_t));
    p.found_dist = (float *)gv_alloc(batch * expand * sizeof(float));
    p.nfound = (size_t *)gv_alloc(batch * sizeof(size_t));
    p.edges = (DiskANN_BackEdge *)gv_alloc(batch * degree * sizeof(DiskANN_BackEdge));
    pthread_t *th = (pthread_t *)gv_alloc(threads * sizeof(pthread_t));
    DiskANN_BuildWork *wk = (DiskANN_BuildWork *)gv_calloc(threads, sizeof(DiskANN_BuildWork));
    char *room = (char *)gv_alloc(threads * scratch);
    int rc = p.found && p.found_dist && p.nfound && p.edges && th && wk && room ? 0 : -1;
    for (size_t t = 0; rc == 0 && t < threads; t++) wk[t].scratch = room + t * scratch;

    size_t n = 0;
    for (p.base = 1; rc == 0 && p.base < count; p.base += n) {
        n = count - p.base < batch ? count - p.base : batch;
        if (n > p.base) n = p.base;
        diskann_build_run(wk, th, &p, DISKANN_BUILD_SEARCH, n);
        diskann_build_run(wk, th, &p, DISKANN_BUILD_PRUNE, n);
        size_t ne = 0;
        for (size_t r = 0; r < n; r++) {
            const DiskANN_Node *node = &index->nodes[order[p.base + r]];
            for (size_t j = 0; j < node->neighbor_count && j < degree; j++)
                p.edges[ne++] = (DiskANN_BackEdge){ node->neighbors[j], order[p.base + r] };
        }
        diskann_build_run(wk, th, &p, DISKANN_BUILD_BACK_EDGES, ne);
    }
    if (rc == 0) diskann_build_run(wk, th, &p, DISKANN_BUILD_TRIM, count);

    gv_free(room);
    gv_free(wk);
    gv_free(th);
    gv_free(p.edges);
    gv_free(p.nfound);
    gv_free(p.found_dist);
    gv_free(p.found);
    return rc;
}

static int diskann_build_locked(GV_DiskANNIndex *index, const float *data, size_t count,
                                size_t dimension, size_t num_threads) {
    if (!index || !data || count == 0) return -1;
    if (dimension != index->dimension) return -1;

    if (count > index->capacity) {
        DiskANN_Node *new_nodes = (DiskANN_Node *)gv_realloc(index->nodes, count * sizeof(DiskANN_Node));
        if (!new_nodes) return -1;
        memset(&new_nodes[index->capacity], 0, (count - index->capacity) * sizeof(DiskANN_Node));
        index->nodes = new_nodes;
        index->capacity = count;
    }

    for (size_t i = 0; i < index->count; i++) {
        gv_free(index->nodes[i].neighbors);
        index->nodes[i].neighbors = NULL;
        index->nodes[i].neighbor_count = 0;
    }
    gv_free(index->pq_codes);
    index->pq_codes = NULL;
    index->pq_codes_cap = 0;
    index->count = count;
    index->graph_flushed = 0;
    index->free_count = 0;
    index->deleted_count = 0;

    for (size_t i = 0; i < count; i++) {
        if (diskann_disk_write_vector(index, i, &data[i * dimension]) != 0) {
            return -1;
        }
    }

    index->medoid = diskann_compute_medoid(data, count, dimension);

    size_t pq_dim = index->pq_dim;
    (void)diskann_pq_train(&index->pq, data, count, dimension, pq_dim, num_threads);

    if (index->pq.trained) {
        if (diskann_codes_reserve(index, index->capacity) != 0) return -1;
        for (size_t i = 0; i < count; i++) {
            diskann_pq_encode(&index->pq, &data[i * dimension], index->pq_codes + i * index->pq.m);
        }
    }

    size_t *order = (size_t *)gv_alloc(count * sizeof(size_t));
    if (!order) return -1;
    uint64_t rng = DISKANN_BUILD_SEED ^ (uint64_t)count;
    for (size_t i = 0; i < count; i++) order[i] = i;
    order[0] = index->medoid;
    order[index->medoid] = 0;
    for (size_t i = count; i > 2; i--) {
        size_t j = 1 + (size_t)(diskann_rng_next(&rng) % (i - 1));
        size_t t = order[i - 1]; order[i - 1] = order[j]; order[j] = t;
    }
    for (size_t i = 0; i < count; i++) index->nodes[i] = (DiskANN_Node){0};

    int rc = diskann_build_graph(index, data, order, num_threads);
    gv_free(order);
    if (rc != 0) return -1;

    if (index->graph_on_disk && diskann_flush_graph(index) != 0) {
        return -1;
    }

    return 0;
}

static int diskann_insert_locked(GV_DiskANNIndex *index, const float *data, size_t dimension) {
    if (!index || !data) return -1;
    if (dimension != index->dimension) return -1;

    int flushed = (index->graph_on_disk && index->graph_flushed);

    if (index->count == 0) {
        if (diskann_disk_write_vector(index, 0, data) != 0) return -1;
        DiskANN_Node *first = &index->nodes[0];
        memset(first, 0, sizeof(DiskANN_Node));
        index->count = 1;
        if (flushed && diskann_graph_write_node(index, 0) != 0) {
            index->count = 0;
            return -1;
        }
        if (index->pq.trained && diskann_codes_reserve(index, index->capacity) == 0) {
            diskann_pq_encode(&index->pq, data, index->pq_codes);
        }
        index->medoid = 0;
        return 0;
    }

    int rc = -1;
    size_t max_results = index->build_beam_width * 2;
    if (max_results > index->count + 1) max_results = index->count + 1;

    size_t *search_results = (size_t *)gv_alloc(max_results * sizeof(size_t));
    float *search_distances = (float *)gv_alloc(max_results * sizeof(float));
    float *vec_buf = (float *)gv_alloc(dimension * sizeof(float));
    uint32_t *slot_buf = flushed
        ? (uint32_t *)gv_alloc((index->max_degree + 1) * sizeof(uint32_t)) : NULL;
    uint8_t *pq_code = index->pq.trained ? (uint8_t *)gv_alloc(index->pq.m) : NULL;
    if (!search_results || !search_distances || !vec_buf ||
        (flushed && !slot_buf) || (index->pq.trained && !pq_code)) {
        gv_free(pq_code);
        goto cleanup;
    }
    if (pq_code) diskann_pq_encode(&index->pq, data, pq_code);

    size_t new_id;
    int reused = 0;
    if (index->free_count > 0 && !index->disable_slot_reuse) {
        new_id = index->free_ids[--index->free_count];
        reused = 1;
        index->moves++;
    } else {
        if (index->count >= index->capacity) {
            size_t new_cap = index->capacity * 2;
            DiskANN_Node *new_nodes = (DiskANN_Node *)gv_realloc(index->nodes, new_cap * sizeof(DiskANN_Node));
            if (!new_nodes) { gv_free(pq_code); goto cleanup; }
            memset(&new_nodes[index->capacity], 0, (new_cap - index->capacity) * sizeof(DiskANN_Node));
            index->nodes = new_nodes;
            index->capacity = new_cap;
        }
        if (diskann_codes_reserve(index, index->capacity) != 0) { gv_free(pq_code); goto cleanup; }
        new_id = index->count;
    }

    if (diskann_disk_write_vector(index, new_id, data) != 0) {
        if (reused) diskann_freelist_push(index, new_id);
        gv_free(pq_code);
        goto cleanup;
    }

    DiskANN_Node *node = &index->nodes[new_id];
    if (reused) {
        gv_free(node->neighbors);
        index->deleted_count--;
    }
    memset(node, 0, sizeof(DiskANN_Node));
    if (pq_code && index->pq_codes) memcpy(index->pq_codes + new_id * index->pq.m, pq_code, index->pq.m);
    gv_free(pq_code);
    if (!reused) index->count++;

    size_t visited_count = 0;
    diskann_greedy_search(index, data, (index->build_beam_width + 1) / 2,
                           search_results, NULL, &visited_count, max_results, NULL, NULL);

    size_t valid_count = 0;
    for (size_t vi = 0; vi < visited_count; vi++) {
        if (search_results[vi] == new_id) continue;
        if (index->nodes[search_results[vi]].deleted) continue;

        float dist;
        if (index->pq_codes) {
            dist = diskann_pq_distance(&index->pq, data, diskann_code(index, search_results[vi]));
        } else if (diskann_disk_read_vector(index, search_results[vi], vec_buf) == 0) {
            dist = diskann_distance(index, data, vec_buf);
        } else {
            continue;
        }

        search_results[valid_count] = search_results[vi];
        search_distances[valid_count] = dist;
        valid_count++;
    }

    if (valid_count == 0 && !index->nodes[index->medoid].deleted) {
        float dist = 0.0f;
        if (index->pq_codes) {
            dist = diskann_pq_distance(&index->pq, data, diskann_code(index, index->medoid));
        } else if (diskann_disk_read_vector(index, index->medoid, vec_buf) == 0) {
            dist = diskann_distance(index, data, vec_buf);
        }
        search_results[0] = index->medoid;
        search_distances[0] = dist;
        valid_count = 1;
    }

    if (index->nodes[index->medoid].deleted) {
        index->medoid = new_id;
    }

    if (valid_count > 0) {
        diskann_robust_prune(index, new_id, NULL, search_results, search_distances, valid_count, 0);
    } else {
        node->neighbors = NULL;
        node->neighbor_count = 0;
    }

    if (flushed && diskann_graph_write_node(index, new_id) != 0) {
        gv_free(node->neighbors);
        node->neighbors = NULL;
        if (reused) {
            node->deleted = 1;
            index->deleted_count++;
            diskann_freelist_push(index, new_id);
        } else {
            index->count--;
        }
        goto cleanup;
    }

    for (size_t ni = 0; ni < node->neighbor_count; ni++) {
        size_t nb = node->neighbors[ni];
        if (nb >= index->count) continue;

        if (flushed) {
            (void)diskann_graph_append_neighbor(index, nb, new_id, slot_buf);
            continue;
        }

        diskann_add_back_edge(index, nb, new_id, index->max_degree, NULL);
    }

    if (flushed) {
        gv_free(node->neighbors);
        node->neighbors = NULL;
    }
    rc = 0;

cleanup:
    gv_free(slot_buf);
    gv_free(vec_buf);
    gv_free(search_distances);
    gv_free(search_results);
    return rc;
}

/**
 * @brief Score the live ids in visited by exact distance under metric, into refined.
 * @return Number of entries written, or -1 on allocation failure.
 */
static long diskann_rerank(GV_DiskANNIndex *index, const float *query, GV_DistanceType metric,
                           const size_t *visited, const float *exact, size_t visited_count,
                           DiskANN_Candidate *refined) {
    size_t dim = index->dimension;
    size_t vec_bytes = dim * sizeof(float);
    size_t *miss = (size_t *)gv_alloc((visited_count + 1) * sizeof(size_t));
    float *tmp = (float *)gv_alloc(vec_bytes ? vec_bytes : sizeof(float));
    if (!miss || !tmp) {
        gv_free(tmp);
        gv_free(miss);
        return -1;
    }

    size_t out = 0, nmiss = 0;
    for (size_t i = 0; i < visited_count; i++) {
        size_t vid = visited[i];
        if (vid >= index->count || index->nodes[vid].deleted) continue;
        if (exact && !isnan(exact[i])) {
            refined[out].index = vid;
            refined[out].expanded = 0;
            refined[out].distance = exact[i];
            out++;
        } else if (diskann_page_cache_lookup(index, vid, tmp, vec_bytes)) {
            refined[out].index = vid;
            refined[out].expanded = 0;
            refined[out].distance = diskann_distance_m(index, query, tmp, metric);
            out++;
        } else if (index->data_fd >= 0) {
            miss[nmiss++] = vid;
        }
    }

    if (nmiss > 0) {
        float *vecs = (float *)gv_alloc(nmiss * vec_bytes);
        GV_IoRead *reqs = (GV_IoRead *)gv_alloc(nmiss * sizeof(GV_IoRead));
        if (!vecs || !reqs) {
            gv_free(reqs);
            gv_free(vecs);
            gv_free(tmp);
            gv_free(miss);
            return -1;
        }
        for (size_t r = 0; r < nmiss; r++) {
            reqs[r] = (GV_IoRead){ index->data_fd, &vecs[r * dim], vec_bytes,
                                   diskann_node_off(index, miss[r]), 0 };
        }
        DISKANN_STAT_ADD(index->disk_reads, nmiss);
        (void)gv_io_read_batch(reqs, nmiss);
        for (size_t r = 0; r < nmiss; r++) {
            if (reqs[r].res != (long long)vec_bytes) continue;
            refined[out].index = miss[r];
            refined[out].expanded = 0;
            refined[out].distance = diskann_distance_m(index, query, &vecs[r * dim], metric);
            out++;
            diskann_page_cache_store(index, miss[r], &vecs[r * dim], vec_bytes);
        }
        gv_free(reqs);
        gv_free(vecs);
    }
    gv_free(tmp);
    gv_free(miss);
    return (long)out;
}

/** State of one pass over the codes of an allow-list. */
typedef struct {
    const GV_DiskANNIndex *index;
    const float *lut;
    DiskANN_Candidate *best;    /**< Ascending by distance. */
    size_t n;
    size_t cap;
    size_t ids[DISKANN_SCAN_BATCH];
    size_t pending;
    size_t scored;
} DiskANN_CodeScan;

/** @brief Measure the pending ids of @p s on their codes. */
static void diskann_code_scan_flush(DiskANN_CodeScan *s) {
    float d[DISKANN_SCAN_BATCH];
    if (s->pending == 0) return;
    diskann_pq_lut_distance_batch(&s->index->pq, s->lut, s->index->pq_codes, s->ids, s->pending, d);
    for (size_t i = 0; i < s->pending; i++) {
        if (s->n < s->cap || d[i] < s->best[s->n - 1].distance) diskann_cand_insert(s->best, &s->n, s->cap, s->ids[i], d[i]);
    }
    s->scored += s->pending;
    s->pending = 0;
}

static int diskann_code_scan_visit(uint64_t id, void *ctx) {
    DiskANN_CodeScan *s = (DiskANN_CodeScan *)ctx;
    if (id >= s->index->count || s->index->nodes[id].deleted) return 0;
    s->ids[s->pending++] = (size_t)id;
    if (s->pending == DISKANN_SCAN_BATCH) diskann_code_scan_flush(s);
    return 0;
}

/** @brief Write the @p cap allowed ids nearest @p query by code to @p out; the count, or -1 on OOM. */
static long diskann_scan_allowed_codes(const GV_DiskANNIndex *index, const float *query,
                                       const GV_IdBitmap *allowed, size_t *out, size_t cap) {
    DiskANN_CodeScan s = { .index = index, .cap = cap };
    float *lut = (float *)gv_alloc(index->pq.m * index->pq.ksub * sizeof(float));
    s.best = (DiskANN_Candidate *)gv_alloc((cap + 1) * sizeof(*s.best));
    long n = -1;
    if (lut && s.best) {
        diskann_pq_build_lut(&index->pq, query, lut);
        s.lut = lut;
        gv_id_bitmap_iterate(allowed, diskann_code_scan_visit, &s);
        diskann_code_scan_flush(&s);
        for (size_t i = 0; i < s.n; i++) out[i] = s.best[i].index;
        gv_search_work_add(0, s.scored);
        n = (long)s.n;
    }
    gv_free(lut);
    gv_free(s.best);
    return n;
}

typedef struct {
    const GV_DiskANNIndex *index;
    size_t *out;
    size_t n;
    size_t cap;
} DiskANN_IdList;

static int diskann_live_allowed_visit(uint64_t id, void *ctx) {
    DiskANN_IdList *l = (DiskANN_IdList *)ctx;
    if (l->n == l->cap) return 1;
    if (id < l->index->count && !l->index->nodes[id].deleted) l->out[l->n++] = (size_t)id;
    return 0;
}

/** @brief Write the live allowed ids to @p out; returns how many. */
static size_t diskann_live_allowed(const GV_DiskANNIndex *index, const GV_IdBitmap *allowed, size_t *out, size_t cap) {
    DiskANN_IdList l = { .index = index, .out = out, .cap = cap };
    gv_id_bitmap_iterate(allowed, diskann_live_allowed_visit, &l);
    return l.n;
}

static int diskann_search_locked(const GV_DiskANNIndex *index, const float *query, size_t dimension,
                       size_t k, GV_DiskANNResult *results, size_t beam_width,
                       const GV_IdBitmap *allowed, GV_DistanceType metric) {
    if (!index || !query || !results) return -1;
    if (dimension != index->dimension) return -1;
    if (index->count == 0 || k == 0) return 0;

    size_t beam = beam_width ? beam_width : index->search_beam_width;

    struct timespec ts_start, ts_end;
    clock_gettime(CLOCK_MONOTONIC, &ts_start);

    size_t max_visited = beam * 4;
    if (max_visited > index->count) max_visited = index->count;
    if (max_visited < k) max_visited = k;

    size_t *visited = (size_t *)gv_alloc(max_visited * (sizeof(size_t) + sizeof(float)));
    if (!visited) return -1;
    DiskANN_ExactOut ex = { (float *)(void *)(visited + max_visited), metric };
    DiskANN_ExactOut *exp = index->graph_colocated && index->graph_flushed ? &ex : NULL;

    size_t visited_count = 0, expanded = 0;
    uint64_t card = allowed ? gv_id_bitmap_cardinality(allowed) : 0;
    int coded = index->pq.trained && index->pq_codes != NULL;
    double expect = 2.0 * (double)beam * (double)card / (double)index->count;
    int scan = allowed && coded && (card <= DISKANN_SCAN_ROWS || expect < 2.0 * (double)k);
    if (!scan && diskann_greedy_search(index, query, beam, visited, exp, &visited_count, max_visited,
                                       allowed, &expanded) != 0) {
        gv_free(visited);
        return -1;
    }
    if (!scan && allowed) {
        scan = visited_count < k ? visited_count < card
                                 : coded && visited_count < DISKANN_FEW_FOUND * k && (double)visited_count < DISKANN_SPARSE_SHARE * (double)expanded *
                                                                        (double)card / (double)index->count;
    }
    if (scan) {
        size_t cap = beam > 4 * k ? beam : 4 * k;
        if (!coded || cap > card) cap = (size_t)card;
        exp = NULL;
        if (cap > max_visited) {
            size_t *grown = (size_t *)gv_realloc(visited, cap * sizeof(size_t));
            if (!grown) {
                gv_free(visited);
                return -1;
            }
            visited = grown;
        }
        long n = coded ? diskann_scan_allowed_codes(index, query, allowed, visited, cap)
                       : (long)diskann_live_allowed(index, allowed, visited, cap);
        if (n < 0) {
            gv_free(visited);
            return -1;
        }
        visited_count = (size_t)n;
    }

    DiskANN_Candidate *refined = (DiskANN_Candidate *)gv_alloc((visited_count + 1) * sizeof(DiskANN_Candidate));
    long scored = refined ? diskann_rerank((GV_DiskANNIndex *)index, query, metric, visited,
                                           exp ? ex.dist : NULL, visited_count, refined) : -1;
    gv_free(visited);
    if (scored < 0) {
        gv_free(refined);
        return -1;
    }
    size_t refined_count = (size_t)scored;
    gv_search_work_add(refined_count, 0);

    qsort(refined, refined_count, sizeof(DiskANN_Candidate), diskann_cand_compare);

    size_t result_count = refined_count < k ? refined_count : k;
    for (size_t i = 0; i < result_count; i++) {
        results[i].index = refined[i].index;
        results[i].distance = refined[i].distance;
    }

    gv_free(refined);

    clock_gettime(CLOCK_MONOTONIC, &ts_end);
    int64_t latency_ns = (int64_t)(ts_end.tv_sec - ts_start.tv_sec) * 1000000000LL +
                         (int64_t)(ts_end.tv_nsec - ts_start.tv_nsec);
    GV_DiskANNIndex *mutable_idx = (GV_DiskANNIndex *)index;
    DISKANN_STAT_ADD(mutable_idx->total_search_latency_ns, latency_ns > 0 ? latency_ns : 0);
    DISKANN_STAT_ADD(mutable_idx->total_searches, 1);

    return (int)result_count;
}

static int diskann_range_search_locked(const GV_DiskANNIndex *index, const float *query,
                                       size_t dimension, float radius, GV_DiskANNResult *results,
                                       size_t max_results, GV_DistanceType metric) {
    if (!index || !query || !results) return -1;
    if (dimension != index->dimension) return -1;
    if (index->count == 0 || max_results == 0) return 0;

    size_t beam = index->search_beam_width;
    size_t max_visited = beam * 4;
    if (max_visited < max_results) max_visited = max_results;
    if (max_visited > index->count) max_visited = index->count;

    size_t *visited = (size_t *)gv_alloc(max_visited * (sizeof(size_t) + sizeof(float)));
    if (!visited) return -1;
    DiskANN_ExactOut ex = { (float *)(void *)(visited + max_visited), metric };
    DiskANN_ExactOut *exp = index->graph_colocated && index->graph_flushed ? &ex : NULL;
    size_t visited_count = 0;
    if (diskann_greedy_search(index, query, beam, visited, exp, &visited_count, max_visited, NULL, NULL) != 0) {
        gv_free(visited);
        return -1;
    }

    DiskANN_Candidate *refined = (DiskANN_Candidate *)gv_alloc((visited_count + 1) * sizeof(DiskANN_Candidate));
    long scored = refined ? diskann_rerank((GV_DiskANNIndex *)index, query, metric, visited,
                                           exp ? ex.dist : NULL, visited_count, refined) : -1;
    gv_free(visited);
    if (scored < 0) {
        gv_free(refined);
        return -1;
    }
    size_t within = 0;
    for (size_t i = 0; i < (size_t)scored; i++) {
        if (refined[i].distance <= radius) refined[within++] = refined[i];
    }

    qsort(refined, within, sizeof(DiskANN_Candidate), diskann_cand_compare);
    size_t out = within < max_results ? within : max_results;
    for (size_t i = 0; i < out; i++) {
        results[i].index = refined[i].index;
        results[i].distance = refined[i].distance;
    }
    gv_free(refined);
    return (int)out;
}

static int diskann_update_locked(GV_DiskANNIndex *index, size_t id, const float *data,
                                 size_t dimension) {
    if (!index || !data) return -1;
    if (dimension != index->dimension) return -1;
    if (id >= index->count || index->nodes[id].deleted) return -1;

    index->moves++;
    if (diskann_disk_write_vector(index, id, data) != 0) return -1;

    if (index->pq_codes) diskann_pq_encode(&index->pq, data, index->pq_codes + id * index->pq.m);

    if (index->graph_flushed) return 0;

    size_t max_results = index->build_beam_width * 2;
    if (max_results > index->count) max_results = index->count;
    size_t *sr = (size_t *)gv_alloc(max_results * sizeof(size_t));
    float *sd = (float *)gv_alloc(max_results * sizeof(float));
    float *vb = (float *)gv_alloc(dimension * sizeof(float));
    if (!sr || !sd || !vb) { gv_free(vb); gv_free(sd); gv_free(sr); return -1; }

    size_t vc = 0;
    diskann_greedy_search(index, data, (index->build_beam_width + 1) / 2, sr, NULL, &vc, max_results, NULL, NULL);
    size_t valid = 0;
    for (size_t i = 0; i < vc; i++) {
        if (sr[i] == id || index->nodes[sr[i]].deleted) continue;
        float d;
        if (index->pq_codes) {
            d = diskann_pq_distance(&index->pq, data, diskann_code(index, sr[i]));
        } else if (diskann_disk_read_vector(index, sr[i], vb) == 0) {
            d = diskann_distance(index, data, vb);
        } else {
            continue;
        }
        sr[valid] = sr[i];
        sd[valid] = d;
        valid++;
    }
    if (valid > 0) diskann_robust_prune(index, id, NULL, sr, sd, valid, 0);

    DiskANN_Node *node = &index->nodes[id];
    for (size_t ni = 0; ni < node->neighbor_count; ni++) {
        size_t nb = node->neighbors[ni];
        if (nb < index->count) diskann_add_back_edge(index, nb, id, index->max_degree, NULL);
    }
    gv_free(vb);
    gv_free(sd);
    gv_free(sr);
    return 0;
}

static int diskann_delete_locked(GV_DiskANNIndex *index, size_t vector_index) {
    if (!index) return -1;
    if (vector_index >= index->count) return -1;
    if (index->nodes[vector_index].deleted) return -1;

    index->nodes[vector_index].deleted = 1;
    index->deleted_count++;
    diskann_freelist_push(index, vector_index);

    if (vector_index == index->medoid) {
        for (size_t i = 0; i < index->count; i++) {
            if (!index->nodes[i].deleted) {
                index->medoid = i;
                break;
            }
        }
    }

    return 0;
}

static int diskann_get_stats_locked(const GV_DiskANNIndex *index, GV_DiskANNStats *stats) {
    if (!index || !stats) return -1;

    memset(stats, 0, sizeof(GV_DiskANNStats));

    size_t active = 0;
    size_t edges = 0;
    size_t deleted = 0;
    for (size_t i = 0; i < index->count; i++) {
        if (index->nodes[i].deleted) {
            deleted++;
        } else {
            active++;
            edges += index->nodes[i].neighbor_count;
        }
    }

    stats->total_vectors = active;
    stats->graph_edges = edges;
    stats->deleted_vectors = deleted;
    stats->free_slots = index->free_count;
    stats->cache_hits = atomic_load_explicit(&index->cache.hits, memory_order_relaxed);
    stats->cache_misses = atomic_load_explicit(&index->cache.misses, memory_order_relaxed);
    stats->disk_reads = atomic_load_explicit(&index->disk_reads, memory_order_relaxed);
    uint64_t searches = atomic_load_explicit(&index->total_searches, memory_order_relaxed);
    stats->avg_search_latency_us = searches > 0
        ? (double)atomic_load_explicit(&index->total_search_latency_ns, memory_order_relaxed) / 1e3 / (double)searches
        : 0.0;

    size_t mem = index->count * sizeof(DiskANN_Node);
    for (size_t i = 0; i < index->count; i++) {
        if (index->nodes[i].neighbors) {
            mem += index->nodes[i].neighbor_count * sizeof(size_t);
        }
    }
    if (index->pq_codes) mem += index->pq_codes_cap * index->pq.m;
    if (index->pq.trained) {
        mem += index->pq.m * index->pq.ksub * index->pq.dsub * sizeof(float);
    }
    mem += diskann_cache_bytes((DiskANN_Cache *)&index->cache);
    stats->memory_usage_bytes = mem;

    stats->disk_usage_bytes = index->nodes_per_sector
        ? ((index->count + index->nodes_per_sector - 1) / index->nodes_per_sector) * index->sector_size
        : index->count * index->node_span;
    if (index->graph_flushed && !index->graph_colocated) {
        stats->disk_usage_bytes += index->count * index->graph_slot_bytes;
    }

    return 0;
}

/** @brief Copy node @p id's neighbour ids (at most diskann_nbr_cap()) into @p out; 0 on success. */
static int diskann_neighbors_copy(const GV_DiskANNIndex *index, size_t id, uint32_t *slot,
                                  size_t *out, size_t *count) {
    if (index->graph_flushed) return diskann_graph_read_node(index, id, slot, out, count);
    const DiskANN_Node *n = &index->nodes[id];
    size_t c = n->neighbors ? n->neighbor_count : 0;
    if (c > diskann_nbr_cap(index)) c = diskann_nbr_cap(index);
    if (c) memcpy(out, n->neighbors, c * sizeof(size_t));
    *count = c;
    return 0;
}

/** @brief FreshDiskANN delete consolidation: re-prune live nodes around deleted neighbours. */
static int diskann_consolidate_locked(GV_DiskANNIndex *index) {
    if (!index) return -1;
    if (index->count == 0 || index->deleted_count == 0) return 0;

    size_t cap = diskann_nbr_cap(index);
    size_t maxc = cap * (cap + 1);
    size_t *own = (size_t *)gv_alloc(cap * sizeof(size_t));
    size_t *tmp = (size_t *)gv_alloc(cap * sizeof(size_t));
    size_t *cands = (size_t *)gv_alloc(maxc * sizeof(size_t));
    uint32_t *slot = (uint32_t *)gv_alloc((index->max_degree + 1) * sizeof(uint32_t));
    int rc = (own && tmp && cands && slot) ? 0 : -1;

    for (size_t p = 0; rc == 0 && p < index->count; p++) {
        if (index->nodes[p].deleted) continue;
        size_t n_own = 0;
        if (diskann_neighbors_copy(index, p, slot, own, &n_own) != 0) { rc = -1; break; }
        int touched = 0;
        for (size_t j = 0; j < n_own && !touched; j++) {
            touched = own[j] >= index->count || index->nodes[own[j]].deleted;
        }
        if (!touched) continue;

        uint32_t ep = 0;
        uint32_t *seen = diskann_visit_begin(index->count, &ep);
        if (!seen) { rc = -1; break; }
        seen[p] = ep;
        size_t nc = 0;
        for (size_t j = 0; j < n_own; j++) {
            size_t id = own[j];
            if (id >= index->count || seen[id] == ep) continue;
            seen[id] = ep;
            if (!index->nodes[id].deleted) {
                cands[nc++] = id;
                continue;
            }
            size_t nd = 0;
            if (diskann_neighbors_copy(index, id, slot, tmp, &nd) != 0) continue;
            for (size_t t = 0; t < nd; t++) {
                size_t x = tmp[t];
                if (x >= index->count || seen[x] == ep || index->nodes[x].deleted) continue;
                seen[x] = ep;
                cands[nc++] = x;
            }
        }
        DiskANN_Node *node = &index->nodes[p];
        node->settled = 0;
        if (nc > 0) {
            diskann_robust_prune(index, p, NULL, cands, NULL, nc, 0);
        } else if (!index->graph_flushed) {
            node->neighbor_count = 0;
        } else {
            gv_free(node->neighbors);
            node->neighbors = NULL;
            node->neighbor_count = 0;
        }
        if (index->graph_flushed) {
            if (node->neighbors || node->neighbor_count == 0) {
                if (diskann_graph_write_node(index, p) != 0) rc = -1;
            }
            gv_free(node->neighbors);
            node->neighbors = NULL;
        }
    }

    gv_free(slot);
    gv_free(cands);
    gv_free(tmp);
    gv_free(own);
    return rc;
}

void diskann_attach_page_cache(GV_DiskANNIndex *index, GV_DiskPageCache *cache)
{
    static atomic_ullong last_id;
    if (!index) return;
    diskann_lock(index);
    index->shared_page_cache = cache;
    index->shared_cache_id = atomic_fetch_add_explicit(&last_id, 1, memory_order_relaxed);
    diskann_unlock(index);
}

static size_t diskann_count_locked(const GV_DiskANNIndex *index) {
    if (!index) return 0;
    size_t active = 0;
    for (size_t i = 0; i < index->count; i++) {
        if (!index->nodes[i].deleted) active++;
    }
    return active;
}

/** @brief Flush @p fd's data to stable storage; 0 on success (or when fd < 0). */
static int diskann_fsync_fd(int fd) {
    if (fd < 0) return 0;
    return gv_fsync_fd(fd);
}

/** @brief Write the index header, codebooks and per-node records to @p f. */
static int diskann_write_index(const GV_DiskANNIndex *index, FILE *f) {
    if (write_u32(f, DISKANN_MAGIC) != 0) return -1;
    if (write_u32(f, DISKANN_VERSION) != 0) return -1;
    if (write_u64(f, (uint64_t)index->dimension) != 0) return -1;
    if (write_u64(f, (uint64_t)index->count) != 0) return -1;
    if (write_u64(f, (uint64_t)index->max_degree) != 0) return -1;
    if (write_f32(f, index->alpha) != 0) return -1;
    if (write_u64(f, (uint64_t)index->build_beam_width) != 0) return -1;
    if (write_u64(f, (uint64_t)index->search_beam_width) != 0) return -1;
    if (write_u64(f, (uint64_t)index->sector_size) != 0) return -1;
    if (write_u64(f, (uint64_t)index->medoid) != 0) return -1;
    if (write_u32(f, (uint32_t)index->graph_on_disk) != 0) return -1;
    if (write_u32(f, (uint32_t)index->metric) != 0) return -1;
    if (write_u32(f, (uint32_t)index->packed) != 0) return -1;

    if (write_u32(f, (uint32_t)index->pq.trained) != 0) return -1;
    if (index->pq.trained) {
        if (write_u64(f, (uint64_t)index->pq.m) != 0) return -1;
        if (write_u64(f, (uint64_t)index->pq.dsub) != 0) return -1;
        if (write_u64(f, (uint64_t)index->pq.ksub) != 0) return -1;
        if (write_floats(f, index->pq.codebooks, index->pq.m * index->pq.ksub * index->pq.dsub) != 0) return -1;
    }

    size_t *nbr_scratch = NULL;
    uint32_t *slot_buf = NULL;
    if (index->graph_flushed) {
        nbr_scratch = (size_t *)gv_alloc((index->max_degree + 1) * sizeof(size_t));
        slot_buf = (uint32_t *)gv_alloc((index->max_degree + 1) * sizeof(uint32_t));
        if (!nbr_scratch || !slot_buf) { gv_free(slot_buf); gv_free(nbr_scratch); return -1; }
    }
    int rc = 0;
    uint32_t has_pq = (index->pq_codes && index->pq.trained) ? 1 : 0;
    for (size_t i = 0; rc == 0 && i < index->count; i++) {
        const DiskANN_Node *node = &index->nodes[i];
        size_t nbr_count = node->neighbor_count;
        const size_t *nbrs = node->neighbors;
        if (index->graph_flushed) {
            if (diskann_graph_read_node(index, i, slot_buf, nbr_scratch, &nbr_count) != 0) { rc = -1; break; }
            nbrs = nbr_scratch;
        } else if (!nbrs) {
            nbr_count = 0;
        }
        if (write_u32(f, (uint32_t)node->deleted) != 0 || write_u64(f, (uint64_t)nbr_count) != 0) { rc = -1; break; }
        for (size_t j = 0; j < nbr_count; j++) {
            if (write_u64(f, (uint64_t)nbrs[j]) != 0) { rc = -1; break; }
        }
        if (rc == 0 && (write_u32(f, has_pq) != 0 ||
                        (has_pq && write_bytes(f, diskann_code(index, i), index->pq.m) != 0))) rc = -1;
    }
    gv_free(slot_buf);
    gv_free(nbr_scratch);
    if (rc != 0) return -1;

    uint32_t path_len = index->data_path ? (uint32_t)strlen(index->data_path) : 0;
    if (write_u32(f, path_len) != 0) return -1;
    if (path_len && fwrite(index->data_path, 1, path_len, f) != path_len) return -1;
    return 0;
}

/** @brief Make the vector/graph files durable, then atomically replace @p filepath with the index. */
static int diskann_save_locked(const GV_DiskANNIndex *index, const char *filepath) {
    if (!index || !filepath) return -1;
    if (diskann_fsync_fd(index->data_fd) != 0) return -1;
    if (index->graph_fd >= 0 && !index->graph_colocated && diskann_fsync_fd(index->graph_fd) != 0) return -1;
    if (index->data_path && gv_fsync_parent_dir(index->data_path) != 0) return -1;

    GV_AtomicFile af;
    FILE *f = gv_atomic_open(&af, filepath);
    if (!f) return -1;
    return gv_atomic_commit(&af, diskann_write_index(index, f) == 0);
}

int diskann_write(const GV_DiskANNIndex *index, FILE *out) {
    if (!index || !out) return -1;
    diskann_rdlock(index);
    int rc = diskann_write_index(index, out);
    diskann_unlock(index);
    return rc;
}

int diskann_restore_vector(GV_DiskANNIndex *index, size_t id, const float *data, size_t dimension, int deleted) {
    if (!index || !data) return -1;
    diskann_lock(index);
    int rc = dimension == index->dimension && id < index->count && index->nodes[id].deleted == (deleted != 0)
                 ? diskann_disk_write_vector(index, id, data) : -1;
    diskann_unlock(index);
    return rc;
}

int diskann_is_quantized(const GV_DiskANNIndex *index) {
    return index && index->pq.trained;
}

GV_DiskANNIndex *diskann_load(const char *filepath, const GV_DiskANNConfig *config) {
    if (!filepath) return NULL;

    FILE *f = fopen(filepath, "rb");
    if (!f) return NULL;

    uint32_t magic = 0, version = 0;
    if (read_u32(f, &magic) != 0 || magic != DISKANN_MAGIC) goto fail;
    if (read_u32(f, &version) != 0 ||
        version < DISKANN_VERSION_MIN || version > DISKANN_VERSION) goto fail;

    uint64_t dimension = 0, count = 0, max_degree = 0;
    uint64_t build_bw = 0, search_bw = 0, sector_size = 0, medoid = 0;
    float alpha = 0.0f;

    if (read_u64(f, &dimension) != 0) goto fail;
    if (read_u64(f, &count) != 0) goto fail;
    if (read_u64(f, &max_degree) != 0) goto fail;
    if (read_f32(f, &alpha) != 0) goto fail;
    if (read_u64(f, &build_bw) != 0) goto fail;
    if (read_u64(f, &search_bw) != 0) goto fail;
    if (read_u64(f, &sector_size) != 0) goto fail;
    if (read_u64(f, &medoid) != 0) goto fail;

    uint32_t graph_on_disk = 0;
    if (version >= 2) {
        if (read_u32(f, &graph_on_disk) != 0) goto fail;
    }

    uint32_t metric = (uint32_t)GV_DISTANCE_EUCLIDEAN;
    if (version >= 3) {
        if (read_u32(f, &metric) != 0) goto fail;
    }

    uint32_t packed = 0;
    if (version >= 4) {
        if (read_u32(f, &packed) != 0 || packed > 1) goto fail;
    }

    if (dimension == 0 || dimension > (1u << 20) || max_degree == 0 || max_degree > DISKANN_MAX_DEGREE_LIMIT ||
        metric > (uint32_t)GV_DISTANCE_JACCARD || (count > 0 && medoid >= count) || count > (uint64_t)SIZE_MAX / 64) {
        goto fail;
    }
    uint64_t nbr_limit = max_degree + (max_degree * 3 + 9) / 10;

    GV_DiskANNConfig load_config;
    diskann_config_init(&load_config);
    load_config.metric = (GV_DistanceType)metric;
    load_config.max_degree = (size_t)max_degree;
    load_config.alpha = alpha;
    load_config.build_beam_width = (size_t)build_bw;
    load_config.search_beam_width = (size_t)search_bw;
    load_config.sector_size = (size_t)sector_size;
    load_config.graph_on_disk = (int)graph_on_disk;

    if (config) {
        if (config->data_path) load_config.data_path = config->data_path;
        if (config->cache_size_mb > 0) load_config.cache_size_mb = config->cache_size_mb;
        if (config->search_beam_width > 0) load_config.search_beam_width = config->search_beam_width;
        if (config->graph_on_disk) load_config.graph_on_disk = 1;
        if (config->force_in_memory) load_config.graph_on_disk = 0;
        if (config->disable_slot_reuse) load_config.disable_slot_reuse = 1;
    }

    uint32_t pq_trained = 0;
    if (read_u32(f, &pq_trained) != 0) goto fail;

    uint64_t pq_m = 0, pq_dsub = 0, pq_ksub = 0;
    float *pq_codebooks = NULL;

    if (pq_trained) {
        if (read_u64(f, &pq_m) != 0) goto fail;
        if (read_u64(f, &pq_dsub) != 0) goto fail;
        if (read_u64(f, &pq_ksub) != 0) goto fail;

        if (pq_m == 0 || pq_dsub == 0 || pq_ksub == 0) goto fail;
        if (pq_ksub > 256) goto fail;
        if (pq_m > dimension || pq_dsub > dimension || pq_m * pq_dsub != dimension) goto fail;

        uint64_t cb64 = pq_m;
        if (cb64 > (uint64_t)SIZE_MAX / pq_ksub) goto fail;
        cb64 *= pq_ksub;
        if (cb64 > (uint64_t)SIZE_MAX / pq_dsub) goto fail;
        cb64 *= pq_dsub;
        if (cb64 > (uint64_t)SIZE_MAX / sizeof(float)) goto fail;

        size_t cb_size = (size_t)cb64;
        pq_codebooks = (float *)gv_alloc(cb_size * sizeof(float));
        if (!pq_codebooks) goto fail;
        if (read_floats(f, pq_codebooks, cb_size) != 0) {
            gv_free(pq_codebooks);
            goto fail;
        }
    }

    typedef struct {
        uint32_t deleted;
        uint64_t neighbor_count;
        size_t *neighbors;
        uint8_t *pq_code;
    } TempNode;

    TempNode *temp_nodes = NULL;
    if (count > 0) {
        temp_nodes = (TempNode *)gv_calloc((size_t)count, sizeof(TempNode));
        if (!temp_nodes) {
            gv_free(pq_codebooks);
            goto fail;
        }
    }

    for (size_t i = 0; i < (size_t)count; i++) {
        if (read_u32(f, &temp_nodes[i].deleted) != 0 || temp_nodes[i].deleted > 1) goto fail_temp;
        if (read_u64(f, &temp_nodes[i].neighbor_count) != 0) goto fail_temp;

        if (temp_nodes[i].neighbor_count > 0) {
            uint64_t nc = temp_nodes[i].neighbor_count;
            if (nc > count || nc > nbr_limit) goto fail_temp;
            if (nc > (uint64_t)SIZE_MAX / sizeof(size_t)) goto fail_temp;
            temp_nodes[i].neighbors = (size_t *)gv_alloc((size_t)nc * sizeof(size_t));
            if (!temp_nodes[i].neighbors) goto fail_temp;

            for (size_t j = 0; j < (size_t)temp_nodes[i].neighbor_count; j++) {
                uint64_t nb = 0;
                if (read_u64(f, &nb) != 0 || nb >= count) goto fail_temp;
                temp_nodes[i].neighbors[j] = (size_t)nb;
            }
        }

        uint32_t has_pq = 0;
        if (read_u32(f, &has_pq) != 0 || has_pq > 1 || (has_pq && !pq_trained)) goto fail_temp;
        if (has_pq) {
            temp_nodes[i].pq_code = (uint8_t *)gv_alloc((size_t)pq_m);
            if (!temp_nodes[i].pq_code) goto fail_temp;
            if (read_bytes(f, temp_nodes[i].pq_code, (size_t)pq_m) != 0) goto fail_temp;
            for (size_t j = 0; j < (size_t)pq_m; j++) {
                if (temp_nodes[i].pq_code[j] >= pq_ksub) goto fail_temp;
            }
        }
    }

    uint32_t stored_path_len = 0;
    if (read_u32(f, &stored_path_len) != 0) goto fail_temp;

    char *stored_path = NULL;
    if (stored_path_len > 0) {
        stored_path = (char *)gv_alloc(stored_path_len + 1);
        if (!stored_path) goto fail_temp;
        if (fread(stored_path, 1, stored_path_len, f) != stored_path_len) {
            gv_free(stored_path);
            goto fail_temp;
        }
        stored_path[stored_path_len] = '\0';
    }

    if (!load_config.data_path && stored_path) {
        load_config.data_path = stored_path;
    }

    fclose(f);
    f = NULL;

    GV_DiskANNIndex *index = diskann_create((size_t)dimension, &load_config);
    gv_free(stored_path);
    if (index && !packed) {
        diskann_layout(index, 0);
        if (index->graph_fd >= 0) {
            close(index->graph_fd);
            index->graph_fd = -1;
            index->graph_colocated = 0;
            if (diskann_graph_open(index) != 0) {
                diskann_destroy(index);
                index = NULL;
            }
        }
    }

    if (!index) {
        if (temp_nodes) {
            for (size_t i = 0; i < (size_t)count; i++) {
                gv_free(temp_nodes[i].neighbors);
                gv_free(temp_nodes[i].pq_code);
            }
            gv_free(temp_nodes);
        }
        gv_free(pq_codebooks);
        return NULL;
    }

    if (pq_trained) {
        index->pq.m = (size_t)pq_m;
        index->pq.dsub = (size_t)pq_dsub;
        index->pq.ksub = (size_t)pq_ksub;
        index->pq.codebooks = pq_codebooks;
        index->pq.trained = 1;
        diskann_pq_transpose(&index->pq);
    } else {
        gv_free(pq_codebooks);
    }

    if ((size_t)count > index->capacity) {
        DiskANN_Node *new_nodes = (DiskANN_Node *)gv_realloc(index->nodes, (size_t)count * sizeof(DiskANN_Node));
        if (!new_nodes) {
            if (temp_nodes) {
                for (size_t i = 0; i < (size_t)count; i++) {
                    gv_free(temp_nodes[i].neighbors);
                    gv_free(temp_nodes[i].pq_code);
                }
                gv_free(temp_nodes);
            }
            diskann_destroy(index);
            return NULL;
        }
        memset(&new_nodes[index->capacity], 0, ((size_t)count - index->capacity) * sizeof(DiskANN_Node));
        index->nodes = new_nodes;
        index->capacity = (size_t)count;
    }
    if (diskann_codes_reserve(index, index->capacity) != 0) {
        for (size_t i = 0; i < (size_t)count; i++) {
            gv_free(temp_nodes[i].neighbors);
            gv_free(temp_nodes[i].pq_code);
        }
        gv_free(temp_nodes);
        diskann_destroy(index);
        return NULL;
    }

    index->count = (size_t)count;
    index->medoid = (size_t)medoid;

    for (size_t i = 0; i < (size_t)count; i++) {
        index->nodes[i].deleted = (int)temp_nodes[i].deleted;
        index->nodes[i].neighbor_count = (size_t)temp_nodes[i].neighbor_count;
        index->nodes[i].neighbors = temp_nodes[i].neighbors;
        if (temp_nodes[i].pq_code && index->pq_codes)
            memcpy(index->pq_codes + i * index->pq.m, temp_nodes[i].pq_code, index->pq.m);
        gv_free(temp_nodes[i].pq_code);
        temp_nodes[i].neighbors = NULL;
        temp_nodes[i].pq_code = NULL;
        if (index->nodes[i].deleted) {
            index->deleted_count++;
            diskann_freelist_push(index, i);
        }
    }
    for (size_t i = 0; i < (size_t)count; i++) {
        DiskANN_Node *n = &index->nodes[i];
        if (!n->neighbors || n->neighbor_count >= diskann_nbr_cap(index)) continue;
        size_t *nn = (size_t *)gv_realloc(n->neighbors, diskann_nbr_cap(index) * sizeof(size_t));
        if (!nn) {
            gv_free(temp_nodes);
            diskann_destroy(index);
            return NULL;
        }
        n->neighbors = nn;
    }

    gv_free(temp_nodes);

    if (index->graph_on_disk && diskann_flush_graph(index) != 0) {
        diskann_destroy(index);
        return NULL;
    }

    return index;

fail_temp:
    if (temp_nodes) {
        for (size_t i = 0; i < (size_t)count; i++) {
            gv_free(temp_nodes[i].neighbors);
            gv_free(temp_nodes[i].pq_code);
        }
        gv_free(temp_nodes);
    }
    gv_free(pq_codebooks);
fail:
    if (f) fclose(f);
    return NULL;
}

int diskann_build(GV_DiskANNIndex *index, const float *data, size_t count, size_t dimension) {
    return diskann_build_parallel(index, data, count, dimension, 1);
}

int diskann_build_parallel(GV_DiskANNIndex *index, const float *data, size_t count,
                           size_t dimension, size_t num_threads) {
    if (!index) return -1;
    if (num_threads == 0) num_threads = 1;
    diskann_lock(index);
    int rc = diskann_build_locked(index, data, count, dimension, num_threads);
    diskann_unlock(index);
    return rc;
}

int diskann_insert(GV_DiskANNIndex *index, const float *data, size_t dimension) {
    if (!index) return -1;
    diskann_lock(index);
    int rc = diskann_insert_locked(index, data, dimension);
    diskann_unlock(index);
    return rc;
}

int diskann_search(const GV_DiskANNIndex *index, const float *query, size_t dimension,
                   size_t k, GV_DiskANNResult *results) {
    return diskann_search_filtered(index, query, dimension, k, results, NULL, 0);
}

int diskann_search_ex(const GV_DiskANNIndex *index, const float *query, size_t dimension,
                      size_t k, GV_DiskANNResult *results, size_t beam_width) {
    return diskann_search_filtered(index, query, dimension, k, results, NULL, beam_width);
}

int diskann_search_filtered(const GV_DiskANNIndex *index, const float *query, size_t dimension,
                            size_t k, GV_DiskANNResult *results,
                            const GV_IdBitmap *allowed, size_t beam_width) {
    if (!index) return -1;
    diskann_rdlock(index);
    int rc = diskann_search_locked(index, query, dimension, k, results, beam_width, allowed, index->metric);
    diskann_unlock(index);
    return rc;
}

int diskann_search_metric(const GV_DiskANNIndex *index, const float *query, size_t dimension,
                          size_t k, GV_DiskANNResult *results, const GV_IdBitmap *allowed,
                          size_t beam_width, GV_DistanceType metric) {
    if (!index) return -1;
    diskann_rdlock(index);
    int rc = diskann_search_locked(index, query, dimension, k, results, beam_width, allowed, metric);
    diskann_unlock(index);
    return rc;
}

int diskann_range_search(const GV_DiskANNIndex *index, const float *query, size_t dimension,
                         float radius, GV_DiskANNResult *results, size_t max_results,
                         GV_DistanceType metric) {
    if (!index) return -1;
    diskann_rdlock(index);
    int rc = diskann_range_search_locked(index, query, dimension, radius, results, max_results, metric);
    diskann_unlock(index);
    return rc;
}

int diskann_update(GV_DiskANNIndex *index, size_t id, const float *data, size_t dimension) {
    if (!index) return -1;
    diskann_lock(index);
    int rc = diskann_update_locked(index, id, data, dimension);
    diskann_unlock(index);
    return rc;
}

int diskann_delete(GV_DiskANNIndex *index, size_t vector_index) {
    if (!index) return -1;
    diskann_lock(index);
    int rc = diskann_delete_locked(index, vector_index);
    diskann_unlock(index);
    return rc;
}

int diskann_get_stats(const GV_DiskANNIndex *index, GV_DiskANNStats *stats) {
    if (!index) return -1;
    diskann_rdlock(index);
    int rc = diskann_get_stats_locked(index, stats);
    diskann_unlock(index);
    return rc;
}

int diskann_save(const GV_DiskANNIndex *index, const char *filepath) {
    if (!index) return -1;
    diskann_rdlock(index);
    int rc = diskann_save_locked(index, filepath);
    diskann_unlock(index);
    return rc;
}

size_t diskann_count(const GV_DiskANNIndex *index) {
    if (!index) return 0;
    diskann_rdlock(index);
    size_t n = diskann_count_locked(index);
    diskann_unlock(index);
    return n;
}

int diskann_consolidate(GV_DiskANNIndex *index) {
    if (!index) return -1;
    diskann_lock(index);
    int rc = diskann_consolidate_locked(index);
    diskann_unlock(index);
    return rc;
}
