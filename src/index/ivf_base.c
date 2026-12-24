#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "index/ivf_base.h"
#include "index/ivf_parallel.h"
#include "core/config.h"
#include "core/heap.h"
#include "core/memory.h"
#include "core/scope.h"
#include "core/simd_target.h"
#include "core/utils.h"
#include "schema/vector.h"
#include "schema/metadata.h"
#include "search/filter.h"
#include "storage/db_index_ops.h"

#if GV_HAVE_TARGET_AVX2
#include <immintrin.h>
#endif

#define IVF_DIST_BLOCK 256u
#define IVF_SCORE_BLOCK 64u
#define IVF_FILTER_RERANK 8u
#define IVF_IDLE_ROWS 128u
#define IVF_COLUMN_DIMS 32u  /**< Up to this many dimensions k-means scans centroids by column. */
#define IVF_TRAIN_ROWS_PER_LIST 256u
#define IVF_TEST_DIMS 400.0
#define IVF_APPROX_DIMS 5u

void ivf_fill_result(GV_SearchResult *out, const GV_Vector *vec, size_t id, float dist) {
    GV_Vector *copy = vector_create_from_data(vec->dimension, vec->data);
    if (copy) vector_copy_metadata(copy, vec);
    out->vector = copy;
    out->distance = dist;
    out->is_sparse = 0;
    out->sparse_vector = NULL;
    out->id = id;
}

int ivf_write_entry(FILE *out, size_t id, int deleted, const GV_Vector *vec, size_t dim) {
    if (write_u32(out, (uint32_t)id) != 0) return -1;
    if (write_u32(out, (uint32_t)deleted) != 0) return -1;
    if (fwrite(vec->data, sizeof(float), dim, out) != dim) return -1;
    return write_metadata(out, vec->metadata);
}

int ivf_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0 && b > SIZE_MAX / a) return -1;
    *out = a * b;
    return 0;
}

int ivf_mul3_size(size_t a, size_t b, size_t c, size_t *out) {
    size_t ab;
    if (ivf_mul_size(a, b, &ab) != 0) return -1;
    return ivf_mul_size(ab, c, out);
}

int ivf_load_sizes_plausible(FILE *in, size_t nlist, size_t centroid_bytes, int trained) {
    if (!in) return 0;
    if (!trained && centroid_bytes > ((size_t)1 << 30)) return 0;
    long here = ftell(in);
    if (here < 0 || fseek(in, 0, SEEK_END) != 0) return 1;
    long end = ftell(in);
    if (fseek(in, here, SEEK_SET) != 0 || end < here) return 0;
    uint64_t left = (uint64_t)(end - here);
    if ((uint64_t)nlist > left / 4) return 0;
    if (trained && (uint64_t)centroid_bytes > left) return 0;
    return 1;
}

size_t ivf_load_id_limit(FILE *in, size_t min_entry) {
    size_t limit = (size_t)1 << 26;
    long here = in ? ftell(in) : -1;
    if (here < 0 || min_entry == 0 || fseek(in, 0, SEEK_END) != 0) return limit;
    long end = ftell(in);
    if (fseek(in, here, SEEK_SET) != 0 || end < here) return 0;
    uint64_t entries = (uint64_t)(end - here) / min_entry;
    return entries > (UINT64_C(1) << 32) ? (size_t)UINT32_MAX : (size_t)(entries * 4 + 1024);
}

int ivf_metric_valid(uint32_t metric) {
    return metric <= (uint32_t)GV_DISTANCE_JACCARD;
}

void ivf_normalize(float *v, size_t dim) {
    float norm = 0.0f;
    for (size_t j = 0; j < dim; ++j) norm += v[j] * v[j];
    if (norm > 0.0f) {
        norm = 1.0f / sqrtf(norm);
        for (size_t j = 0; j < dim; ++j) v[j] *= norm;
    }
}

const float *ivf_coarse_query(const float *q, size_t dim, int normalize, float *scratch) {
    if (!normalize || !scratch) return q;
    memcpy(scratch, q, dim * sizeof(float));
    ivf_normalize(scratch, dim);
    return scratch;
}

float *ivf_prepare_training_buffer(const float *data, size_t count, size_t dim,
                                   int use_cosine) {
    size_t bytes;
    if (ivf_mul3_size(count, dim, sizeof(float), &bytes) != 0) return NULL;
    float *buf = (float *)gv_alloc(bytes ? bytes : sizeof(float));
    if (!buf) return NULL;
    if (bytes) memcpy(buf, data, bytes);
    if (use_cosine) {
        for (size_t i = 0; i < count; ++i) ivf_normalize(buf + i * dim, dim);
    }
    return buf;
}

int ivf_train_lists(const float *data, size_t count, size_t dim, size_t nlist, size_t iters, float *out) {
    size_t take = nlist * IVF_TRAIN_ROWS_PER_LIST, bytes;
    if (nlist < GV_IVF_AUTO_MIN_LISTS * 2 || count <= take) {
        return ivf_train_centroids_parallel(data, count, dim, nlist, iters, out);
    }
    if (ivf_mul3_size(take, dim, sizeof(float), &bytes) != 0) return -1;
    float *rows = (float *)gv_alloc(bytes);
    if (!rows) return -1;
    uint32_t rng = 0x9E3779B9u ^ (uint32_t)count;
    double step = (double)count / (double)take;
    for (size_t i = 0; i < take; ++i) {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        size_t at = (size_t)(((double)i + (double)rng / 4294967296.0) * step);
        memcpy(rows + i * dim, data + (at < count ? at : count - 1) * dim, dim * sizeof(float));
    }
    int rc = ivf_train_centroids_parallel(rows, take, dim, nlist, iters, out);
    gv_free(rows);
    return rc;
}

float *ivf_train_coarse(const float *data, size_t count, size_t dim, size_t nlist, size_t iters,
                        int use_cosine) {
    float *train_buf = ivf_prepare_training_buffer(data, count, dim, use_cosine);
    float *centroids = (float *)gv_alloc(nlist * dim * sizeof(float));
    int rc = (train_buf && centroids) ? ivf_train_lists(train_buf, count, dim, nlist, iters, centroids) : -1;
    gv_free(train_buf);
    if (rc != 0) {
        gv_free(centroids);
        return NULL;
    }
    return centroids;
}

/** @brief Nearest of @p n contiguous rows to @p vec by squared L2; writes that distance to *out_d. */
static size_t ivf_argmin_rows(const float *vec, const float *rows, size_t n, size_t dim, float *out_d) {
    float d[IVF_DIST_BLOCK];
    float best = INFINITY;
    size_t best_i = 0;
    for (size_t base = 0; base < n; base += IVF_DIST_BLOCK) {
        size_t m = n - base < IVF_DIST_BLOCK ? n - base : IVF_DIST_BLOCK;
        gv_l2sq_rows(vec, rows + base * dim, m, dim, d);
        for (size_t j = 0; j < m; ++j) {
            if (d[j] < best) { best = d[j]; best_i = base + j; }
        }
    }
    if (out_d) *out_d = best;
    return best_i;
}

size_t ivf_nearest_centroid(const float *vec, const float *centroids,
                            size_t nlist, size_t dim) {
    if (nlist == 0) return 0;
    return ivf_argmin_rows(vec, centroids, nlist, dim, NULL);
}

size_t ivf_nearest_codeword(const float *sub, const float *codebook, size_t ksub, size_t dsub) {
    if (ksub == 0) return 0;
    return ivf_argmin_rows(sub, codebook, ksub, dsub, NULL);
}

#define IVF_COLUMN_LANES 16u

/** @brief Squared distances from @p x to columns [@p i, @p n), and the smallest of them and @p least. */
static float ivf_columns_from(const float *x, const float *cols, size_t n, size_t dim, size_t i, float *dist, float least) {
    float low[IVF_COLUMN_LANES];
    for (size_t j = 0; j < IVF_COLUMN_LANES; ++j) low[j] = least;
    for (; i + IVF_COLUMN_LANES <= n; i += IVF_COLUMN_LANES) {
        float sum[IVF_COLUMN_LANES] = {0};
        for (size_t d = 0; d < dim; ++d) {
            const float *col = cols + d * n + i;
            for (size_t j = 0; j < IVF_COLUMN_LANES; ++j) sum[j] += (x[d] - col[j]) * (x[d] - col[j]);
        }
        for (size_t j = 0; j < IVF_COLUMN_LANES; ++j) low[j] = sum[j] < low[j] ? sum[j] : low[j];
        memcpy(dist + i, sum, sizeof(sum));
    }
    for (size_t j = 0; j < IVF_COLUMN_LANES; ++j) least = low[j] < least ? low[j] : least;
    for (; i < n; ++i) {
        float sum = 0.0f;
        for (size_t d = 0; d < dim; ++d) sum += (x[d] - cols[d * n + i]) * (x[d] - cols[d * n + i]);
        dist[i] = sum;
        least = sum < least ? sum : least;
    }
    return least;
}

#if GV_HAVE_TARGET_AVX2
/** @brief ivf_columns_from() for the leading whole groups of 64 columns; returns how many columns that was. */
GV_TARGET_AVX2 static size_t ivf_columns_avx2(const float *x, const float *cols, size_t n, size_t dim, float *dist, float *least) {
    __m256 low = _mm256_set1_ps(*least);
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0;
        const float *c = cols + i;
        for (size_t d = 0; d < dim; ++d, c += n) {
            __m256 v = _mm256_set1_ps(x[d]);
            __m256 t0 = _mm256_sub_ps(v, _mm256_loadu_ps(c)), t1 = _mm256_sub_ps(v, _mm256_loadu_ps(c + 8));
            __m256 t2 = _mm256_sub_ps(v, _mm256_loadu_ps(c + 16)), t3 = _mm256_sub_ps(v, _mm256_loadu_ps(c + 24));
            s0 = _mm256_fmadd_ps(t0, t0, s0); s1 = _mm256_fmadd_ps(t1, t1, s1);
            s2 = _mm256_fmadd_ps(t2, t2, s2); s3 = _mm256_fmadd_ps(t3, t3, s3);
            t0 = _mm256_sub_ps(v, _mm256_loadu_ps(c + 32)); t1 = _mm256_sub_ps(v, _mm256_loadu_ps(c + 40));
            t2 = _mm256_sub_ps(v, _mm256_loadu_ps(c + 48)); t3 = _mm256_sub_ps(v, _mm256_loadu_ps(c + 56));
            s4 = _mm256_fmadd_ps(t0, t0, s4); s5 = _mm256_fmadd_ps(t1, t1, s5);
            s6 = _mm256_fmadd_ps(t2, t2, s6); s7 = _mm256_fmadd_ps(t3, t3, s7);
        }
        const __m256 sums[8] = { s0, s1, s2, s3, s4, s5, s6, s7 };
        for (size_t g = 0; g < 8; ++g) {
            _mm256_storeu_ps(dist + i + 8 * g, sums[g]);
            low = _mm256_min_ps(sums[g], low);
        }
    }
    float l[8];
    _mm256_storeu_ps(l, low);
    for (size_t j = 0; j < 8; ++j) *least = l[j] < *least ? l[j] : *least;
    return i;
}
#endif

size_t ivf_nearest_column(const float *x, const float *cols, size_t n, size_t dim, float *dist, float *best) {
    float least = INFINITY;
    size_t i = 0;
#if GV_HAVE_TARGET_AVX2
    if (gv_cpu_has_avx2_fma()) i = ivf_columns_avx2(x, cols, n, dim, dist, &least);
#endif
    least = ivf_columns_from(x, cols, n, dim, i, dist, least);
    for (i = 0; i + 1 < n && dist[i] != least; ++i) {}
    if (best) *best = least;
    return i;
}

/** @brief Write @p n rows of @p dim floats to @p cols one dimension after another. */
static void ivf_rows_to_columns(const float *rows, size_t n, size_t dim, float *cols) {
    for (size_t i = 0; i < n; ++i)
        for (size_t d = 0; d < dim; ++d) cols[d * n + i] = rows[i * dim + d];
}

size_t ivf_codebooks_floats(size_t m, size_t ksub, size_t dsub) {
    size_t n;
    return ivf_mul3_size(m, ksub, dsub, &n) == 0 && ivf_mul_size(n, 2, &n) == 0 && n <= SIZE_MAX / sizeof(float) ? n : 0;
}

void ivf_codebooks_columns(float *codebooks, size_t m, size_t ksub, size_t dsub) {
    size_t one = ksub * dsub;
    for (size_t j = 0; j < m; ++j) ivf_rows_to_columns(codebooks + j * one, ksub, dsub, codebooks + (m + j) * one);
}

void ivf_pq_encode(const float *codebooks, size_t m, size_t ksub, size_t dsub, const float *x, uint8_t *codes) {
    size_t one = ksub * dsub;
    float dist[IVF_DIST_BLOCK];
    for (size_t j = 0; j < m; ++j, x += dsub) {
        codes[j] = (uint8_t)(dsub <= IVF_COLUMN_DIMS
                                 ? ivf_nearest_column(x, codebooks + (m + j) * one, ksub, dsub, dist, NULL)
                                 : ivf_nearest_codeword(x, codebooks + j * one, ksub, dsub));
    }
}

void ivf_assign_to_list(const float *data, size_t count, size_t dim,
                        const float *centroids, size_t nlist, int *assign) {
    for (size_t i = 0; i < count; i++) {
        assign[i] = nlist ? (int)ivf_argmin_rows(data + i * dim, centroids, nlist, dim, NULL) : -1;
    }
}

int ivf_lists_new(size_t nlist, size_t dim, size_t list_size, float **centroids, void **lists) {
    size_t bytes;
    if (nlist == 0 || ivf_mul3_size(nlist, dim, sizeof(float), &bytes) != 0) return -1;
    float *c = (float *)gv_alloc(bytes);
    void *l = gv_calloc(nlist, list_size);
    if (!c || !l) {
        gv_free(c);
        gv_free(l);
        return -1;
    }
    *centroids = c;
    *lists = l;
    return 0;
}

size_t ivf_auto_nlist(size_t count) {
    size_t n = (size_t)(4.0 * sqrt((double)count));
    if (n > count / 16) n = count / 16;
    if (n > GV_IVF_AUTO_MAX_LISTS) n = GV_IVF_AUTO_MAX_LISTS;
    return n < GV_IVF_AUTO_MIN_LISTS ? GV_IVF_AUTO_MIN_LISTS : n;
}

size_t ivf_resolve_nprobe(size_t nprobe, size_t nlist) {
    if (nlist == 0) return nprobe;
    if (nprobe == 0) {
        nprobe = (size_t)(sqrt((double)nlist) / 2.0);
        if (nprobe < GV_IVF_DEFAULT_NPROBE) nprobe = GV_IVF_DEFAULT_NPROBE;
    }
    if (nprobe > nlist) nprobe = nlist;
    return nprobe;
}

typedef struct { float dist; size_t id; } IvfProbe;

GV_HEAP_DEFINE(ivf_probe_heap, IvfProbe)

size_t ivf_select_probes_metric(const float *query, const float *centroids, size_t nlist,
                                size_t dim, size_t nprobe, GV_DistanceType metric, size_t *out) {
    if (!query || !centroids || !out || nlist == 0 || nprobe == 0) return 0;
    if (nprobe > nlist) nprobe = nlist;
    IvfProbe stack_heap[64];
    IvfProbe *heap = nprobe <= 64 ? stack_heap : (IvfProbe *)gv_alloc(nprobe * sizeof(IvfProbe));
    if (!heap) return 0;
    float d[IVF_DIST_BLOCK];
    size_t n = 0;
    for (size_t base = 0; base < nlist; base += IVF_DIST_BLOCK) {
        size_t m = nlist - base < IVF_DIST_BLOCK ? nlist - base : IVF_DIST_BLOCK;
        if (metric == GV_DISTANCE_COSINE) {
            gv_distance_rows(query, centroids + base * dim, m, dim, GV_DISTANCE_COSINE, d);
        } else {
            gv_l2sq_rows(query, centroids + base * dim, m, dim, d);
        }
        for (size_t j = 0; j < m; ++j) {
            ivf_probe_heap_push(heap, &n, nprobe, (IvfProbe){isnan(d[j]) ? INFINITY : d[j], base + j});
        }
    }
    size_t written = n;
    while (n > 0) {
        out[n - 1] = heap[0].id;
        heap[0] = heap[n - 1];
        n--;
        if (n > 0) ivf_probe_heap_sift_down(heap, n, 0);
    }
    if (heap != stack_heap) gv_free(heap);
    return written;
}

size_t ivf_select_probes(const float *query, const float *centroids, size_t nlist,
                         size_t dim, size_t nprobe, size_t *out) {
    return ivf_select_probes_metric(query, centroids, nlist, dim, nprobe, GV_DISTANCE_EUCLIDEAN, out);
}

size_t ivf_assign_list(const float *vec, const float *centroids, size_t nlist, size_t dim,
                       int use_cosine) {
    if (!use_cosine) return ivf_nearest_centroid(vec, centroids, nlist, dim);
    float stack_buf[256];
    float *scratch = dim <= 256 ? stack_buf : (float *)gv_alloc(dim * sizeof(float));
    if (!scratch) return ivf_nearest_centroid(vec, centroids, nlist, dim);
    const float *cq = ivf_coarse_query(vec, dim, 1, scratch);
    size_t best = ivf_nearest_centroid(cq, centroids, nlist, dim);
    if (scratch != stack_buf) gv_free(scratch);
    return best;
}

GV_IVFRowTest ivf_row_test(const char *fk, const char *fv) {
    GV_SearchOverride o = gv_search_override_get();
    GV_IVFRowTest t = {.key = fk ? fk : o.filter_key, .value = fk ? fv : o.filter_value, .expr = o.filter};
    t.active = (t.key && t.value) || t.expr;
    return t;
}

int ivf_row_pass(const GV_IVFRowTest *t, const GV_Metadata *meta) {
    if (!t->active) return 1;
    return metadata_match(meta, t->key, t->value) && (!t->expr || filter_eval_metadata(t->expr, meta) == 1);
}

typedef struct { float dist; } IvfBest;
GV_HEAP_DEFINE(ivf_best_heap, IvfBest)

int ivf_walk_init(GV_IVFWalk *w, const float *q, const float *centroids, size_t nlist, size_t dim,
                  size_t nprobe, int use_cosine, GV_DistanceType metric, size_t k,
                  const char *fk, const char *fv) {
    memset(w, 0, sizeof(*w));
    w->test = ivf_row_test(fk, fv);
    w->nprobe = ivf_resolve_nprobe(nprobe, nlist);
    w->k = k;
    size_t want = w->test.active ? nlist : w->nprobe;
    w->order = (size_t *)gv_alloc((want ? want : 1) * sizeof(size_t));
    if (w->test.active) w->best = (float *)gv_alloc(k * sizeof(float));
    float *scratch = NULL;
    int unit = use_cosine && metric != GV_DISTANCE_COSINE;
    if (unit) scratch = (float *)gv_alloc(dim * sizeof(float));
    if (!w->order || (w->test.active && !w->best) || (unit && !scratch)) {
        gv_free(scratch);
        ivf_walk_free(w);
        return -1;
    }
    w->n = unit ? ivf_select_probes(ivf_coarse_query(q, dim, 1, scratch), centroids, nlist, dim, want, w->order)
                : ivf_select_probes_metric(q, centroids, nlist, dim, want, metric, w->order);
    gv_free(scratch);
    return 0;
}

int ivf_idle(GV_IVFIdle *s, size_t lists) {
    if (s->improved) {
        s->idle_rows = s->idle_lists = 0;
    } else if (s->rows > 0) {
        s->idle_rows += s->rows;
        s->idle_lists++;
    }
    s->rows = 0;
    s->improved = 0;
    return s->idle_lists >= lists && s->idle_rows >= IVF_IDLE_ROWS;
}

int ivf_walk_next(GV_IVFWalk *w, size_t *list) {
    if (w->skipped) w->idle.rows += (size_t)((double)w->skipped * (double)w->passed / (double)w->tested);
    w->skipped = 0;
    int idle = ivf_idle(&w->idle, GV_IVF_IDLE_LISTS);
    if (w->pos >= w->n || (w->pos >= w->nprobe && w->nbest >= w->k && idle)) return 0;
    *list = w->order[w->pos++];
    return 1;
}

void ivf_walk_score(GV_IVFWalk *w, float d) {
    if (!w->test.active) return;
    w->idle.rows++;
    if (w->nbest >= w->k && !(d < w->best[0])) return;
    w->idle.improved = 1;
    ivf_best_heap_push((IvfBest *)(void *)w->best, &w->nbest, w->k, (IvfBest){d});
}

int ivf_walk_pass(GV_IVFWalk *w, const GV_Metadata *meta) {
    if (!w->test.active) return 1;
    int pass = ivf_row_pass(&w->test, meta);
    w->tested++;
    w->passed += (size_t)pass;
    return pass;
}

int ivf_walk_distance_first(const GV_IVFWalk *w, size_t dims) {
    return w->test.active && w->nbest >= w->k &&
           (double)dims * (double)(w->tested - w->passed) < IVF_TEST_DIMS * (double)w->tested;
}

void ivf_walk_free(GV_IVFWalk *w) {
    gv_free(w->order);
    gv_free(w->best);
    w->order = NULL;
    w->best = NULL;
}

/** Squared L2 from `c` to every row of `data`, folded into mind[] as a running minimum. */
static void ivf_update_min_dist(const float *data, size_t count, size_t dim,
                                const float *c, float *mind) {
    float d[IVF_DIST_BLOCK];
    for (size_t base = 0; base < count; base += IVF_DIST_BLOCK) {
        size_t m = count - base < IVF_DIST_BLOCK ? count - base : IVF_DIST_BLOCK;
        gv_l2sq_rows(c, data + base * dim, m, dim, d);
        for (size_t j = 0; j < m; ++j) {
            if (d[j] < mind[base + j]) mind[base + j] = d[j];
        }
    }
}

/** k-means++ seeding: each next centroid is drawn with probability proportional to D(x)^2. */
static void ivf_kmeanspp_seed(const float *data, size_t count, size_t dim, size_t k,
                              float *centroids, float *mind, uint32_t *rng) {
    for (size_t i = 0; i < count; ++i) mind[i] = INFINITY;
    size_t first = (size_t)gv_xorshift32(rng) % count;
    memcpy(centroids, data + first * dim, dim * sizeof(float));
    ivf_update_min_dist(data, count, dim, centroids, mind);
    for (size_t c = 1; c < k; ++c) {
        double total = 0.0;
        for (size_t i = 0; i < count; ++i) total += mind[i];
        size_t pick = (size_t)gv_xorshift32(rng) % count;
        if (total > 0.0) {
            double r = ((double)gv_xorshift32(rng) / 4294967296.0) * total;
            double acc = 0.0;
            for (size_t i = 0; i < count; ++i) {
                if (mind[i] <= 0.0f) continue;
                acc += mind[i];
                pick = i;
                if (acc >= r) break;
            }
        }
        memcpy(centroids + c * dim, data + pick * dim, dim * sizeof(float));
        ivf_update_min_dist(data, count, dim, centroids + c * dim, mind);
    }
}

int ivf_train_centroids(const float *data, size_t count, size_t dim,
                        size_t nlist, size_t iters, float *out_centroids) {
    if (count < nlist || !data || !out_centroids) return -1;
    if (nlist == 0 || dim == 0) return 0;

    size_t cdim;
    if (ivf_mul_size(nlist, dim, &cdim) != 0 || cdim > SIZE_MAX / sizeof(double)) return -1;

    int *assign = (int *)gv_alloc(count * sizeof(int));
    float *mind = (float *)gv_alloc(count * sizeof(float));
    double *sums = (double *)gv_alloc(cdim * sizeof(double));
    size_t *counts = (size_t *)gv_alloc(nlist * sizeof(size_t));
    float *cols = dim <= IVF_COLUMN_DIMS ? (float *)gv_alloc((cdim + nlist) * sizeof(float)) : NULL;
    if (!assign || !mind || !sums || !counts) {
        gv_free(cols); gv_free(assign); gv_free(mind); gv_free(sums); gv_free(counts);
        return -1;
    }

    uint32_t rng = 0x2545F491u ^ (uint32_t)count ^ ((uint32_t)dim << 16) ^ (uint32_t)nlist;
    ivf_kmeanspp_seed(data, count, dim, nlist, out_centroids, mind, &rng);

    for (size_t iter = 0; iter < iters; iter++) {
        memset(sums, 0, cdim * sizeof(double));
        memset(counts, 0, nlist * sizeof(size_t));
        if (cols) ivf_rows_to_columns(out_centroids, nlist, dim, cols);
        for (size_t i = 0; i < count; i++) {
            const float *vec = data + i * dim;
            float d;
            size_t c = cols ? ivf_nearest_column(vec, cols, nlist, dim, cols + cdim, &d)
                            : ivf_argmin_rows(vec, out_centroids, nlist, dim, &d);
            assign[i] = (int)c;
            mind[i] = d;
            double *s = sums + c * dim;
            for (size_t j = 0; j < dim; j++) s[j] += vec[j];
            counts[c]++;
        }
        for (size_t c = 0; c < nlist; c++) {
            if (counts[c] == 0) continue;
            double inv = 1.0 / (double)counts[c];
            for (size_t j = 0; j < dim; j++) out_centroids[c * dim + j] = (float)(sums[c * dim + j] * inv);
        }
        for (size_t c = 0; c < nlist; c++) {
            if (counts[c] != 0) continue;
            size_t worst = 0;
            float worst_d = 0.0f;
            for (size_t i = 0; i < count; ++i) {
                if (mind[i] > worst_d && counts[assign[i]] > 1) { worst_d = mind[i]; worst = i; }
            }
            if (worst_d <= 0.0f) break;
            memcpy(out_centroids + c * dim, data + worst * dim, dim * sizeof(float));
            counts[assign[worst]]--;
            counts[c] = 1;
            assign[worst] = (int)c;
            mind[worst] = 0.0f;
        }
    }

    gv_free(cols);
    gv_free(assign);
    gv_free(mind);
    gv_free(sums);
    gv_free(counts);
    return 0;
}

/** One codebook per slice of dsub columns, trained independently. */
typedef struct {
    const float *data;
    size_t count, dim, dsub, ksub, iters;
    float *out;
    int failed;
    size_t first;    /**< Slice of task 0. */
} IvfCodebookJob;

/** @brief Train the codebook of the slice of task @p t. */
static void ivf_codebook_task(void *ctx, size_t t) {
    IvfCodebookJob *job = (IvfCodebookJob *)ctx;
    size_t j = job->first + t;
    size_t dsub = job->dsub, k = job->ksub < job->count ? job->ksub : job->count;
    float *sub = (float *)gv_alloc(job->count * dsub * sizeof(float)), *cb = job->out + j * job->ksub * dsub;
    for (size_t i = 0; sub && i < job->count; ++i) {
        memcpy(sub + i * dsub, job->data + i * job->dim + j * dsub, dsub * sizeof(float));
    }
    if (!sub || ivf_train_centroids(sub, job->count, dsub, k, job->iters, cb) != 0) {
        __atomic_store_n(&job->failed, 1, __ATOMIC_RELAXED);
    } else {
        for (size_t c = k; c < job->ksub; ++c) memcpy(cb + c * dsub, cb + (c % k) * dsub, dsub * sizeof(float));
    }
    gv_free(sub);
}

/** Trains one slice per core at a time, so searches that wait for the pool get it in between. */
int ivf_train_codebooks(const float *data, size_t count, size_t dim, size_t m,
                        size_t ksub, size_t iters, float *out) {
    if (!data || !out || count == 0 || m == 0 || ksub == 0 || dim % m != 0) return -1;
    size_t bytes;
    if (ivf_mul3_size(count, dim / m, sizeof(float), &bytes) != 0) return -1;
    IvfCodebookJob job = { data, count, dim, dim / m, ksub, iters, out, 0, 0 };
    size_t step = (size_t)gv_get_cpu_count();
    if (step == 0) step = 1;
    for (; job.first < m && !job.failed; job.first += step)
        gv_search_pool_run(m - job.first < step ? m - job.first : step, ivf_codebook_task, &job);
    return job.failed ? -1 : 0;
}

int ivf_loc_reserve(GV_IVFLocMap *m, size_t id) {
    if (id < m->cap) return 0;
    size_t nc = m->cap ? m->cap : 1024;
    while (nc <= id) {
        if (nc > SIZE_MAX / 2 / sizeof(GV_IVFLoc)) return -1;
        nc *= 2;
    }
    GV_IVFLoc *nl = (GV_IVFLoc *)gv_realloc(m->loc, nc * sizeof(GV_IVFLoc));
    if (!nl) return -1;
    memset(nl + m->cap, 0xFF, (nc - m->cap) * sizeof(GV_IVFLoc));
    m->loc = nl;
    m->cap = nc;
    return 0;
}

int ivf_loc_set(GV_IVFLocMap *m, size_t id, size_t list, size_t slot) {
    if (ivf_loc_reserve(m, id) != 0) return -1;
    m->loc[id].list = list;
    m->loc[id].slot = slot;
    return 0;
}

int ivf_loc_get(const GV_IVFLocMap *m, size_t id, size_t *list, size_t *slot) {
    if (id >= m->cap || m->loc[id].list == SIZE_MAX) return -1;
    *list = m->loc[id].list;
    *slot = m->loc[id].slot;
    return 0;
}

void ivf_loc_clear(GV_IVFLocMap *m, size_t id) {
    if (id < m->cap) m->loc[id].list = m->loc[id].slot = SIZE_MAX;
}

void ivf_loc_free(GV_IVFLocMap *m) {
    gv_free(m->loc);
    m->loc = NULL;
    m->cap = 0;
}

int ivf_set_size(GV_IVFEntrySet *s, size_t nlist) {
    if (s->nlist == nlist) return 0;
    if (s->nlist != 0) return -1;
    if (ivf_lists_new(nlist, s->dim, sizeof(GV_IVFEntryList), &s->centroids, (void **)&s->lists) != 0) return -1;
    s->nlist = nlist;
    return 0;
}

int ivf_set_init(GV_IVFEntrySet *s, size_t dim, size_t nlist, int use_cosine,
                 GV_IVFPayloadFree payload_free) {
    memset(s, 0, sizeof(*s));
    if (dim == 0) return -1;
    s->dim = dim;
    s->use_cosine = use_cosine ? 1 : 0;
    s->payload_free = payload_free;
    return nlist ? ivf_set_size(s, nlist) : 0;
}

/** @brief Free one entry's vector and payload. */
static void ivf_entry_release(const GV_IVFEntrySet *s, GV_IVFEntry *e) {
    vector_destroy(e->vector);
    if (e->payload && s->payload_free && s->code_size == 0) s->payload_free(e->payload);
    e->vector = NULL;
    e->payload = NULL;
}

/** @brief Free @p n lists and their entries. */
static void ivf_lists_free(const GV_IVFEntrySet *s, GV_IVFEntryList *lists, size_t n) {
    if (!lists) return;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < lists[i].size; ++j) ivf_entry_release(s, &lists[i].items[j]);
        gv_free(lists[i].items);
        gv_free(lists[i].codes);
    }
    gv_free(lists);
}

void ivf_set_free(GV_IVFEntrySet *s) {
    if (!s) return;
    ivf_lists_free(s, s->lists, s->nlist);
    gv_free(s->centroids);
    ivf_loc_free(&s->loc);
    memset(s, 0, sizeof(*s));
}

/** @brief Give @p l room for @p cap entries and, when the set has a code_size, their codes. */
static int ivf_list_resize(const GV_IVFEntrySet *s, GV_IVFEntryList *l, size_t cap) {
    size_t code_bytes;
    if (cap > SIZE_MAX / sizeof(GV_IVFEntry) || ivf_mul_size(cap, s->code_size, &code_bytes) != 0) return -1;
    GV_IVFEntry *ni = (GV_IVFEntry *)gv_realloc(l->items, cap * sizeof(GV_IVFEntry));
    if (!ni) return -1;
    l->items = ni;
    if (code_bytes) {
        uint8_t *nc = (uint8_t *)gv_realloc(l->codes, code_bytes);
        if (!nc) return -1;
        l->codes = nc;
        for (size_t j = 0; j < l->size; ++j) l->items[j].payload = nc + j * s->code_size;
    }
    l->cap = cap;
    return 0;
}

/** @brief Ensure @p l can hold one more entry. */
static int ivf_list_reserve(const GV_IVFEntrySet *s, GV_IVFEntryList *l) {
    if (l->size < l->cap) return 0;
    size_t nc = l->cap ? l->cap * 2 : 8;
    return nc < l->cap ? -1 : ivf_list_resize(s, l, nc);
}

/** @brief Store @p e at @p slot of @p l, copying its code there when the set has a code_size. */
static void ivf_list_put(const GV_IVFEntrySet *s, GV_IVFEntryList *l, size_t slot, const GV_IVFEntry *e) {
    l->items[slot] = *e;
    if (s->code_size == 0 || !e->payload) return;
    l->items[slot].payload = memcpy(l->codes + slot * s->code_size, e->payload, s->code_size);
}

int ivf_set_add(GV_IVFEntrySet *s, size_t list, GV_Vector *vec, void *payload, size_t id, int deleted) {
    if (!s || !vec || list >= s->nlist) return -1;
    GV_IVFEntryList *l = &s->lists[list];
    if (ivf_list_reserve(s, l) != 0 || ivf_loc_set(&s->loc, id, list, l->size) != 0) return -1;
    GV_IVFEntry e = {.vector = vec, .payload = payload, .id = id, .deleted = deleted ? 1 : 0};
    ivf_list_put(s, l, l->size++, &e);
    if (s->code_size && payload && s->payload_free) s->payload_free(payload);
    if (!deleted) s->live++;
    if (id >= s->next_id) s->next_id = id + 1;
    return 0;
}

GV_IVFEntry *ivf_set_find(GV_IVFEntrySet *s, size_t id, size_t *list) {
    size_t li, slot;
    if (!s || ivf_loc_get(&s->loc, id, &li, &slot) != 0) return NULL;
    if (li >= s->nlist || slot >= s->lists[li].size || s->lists[li].items[slot].id != id) return NULL;
    if (list) *list = li;
    return &s->lists[li].items[slot];
}

int ivf_set_delete(GV_IVFEntrySet *s, size_t id) {
    GV_IVFEntry *e = ivf_set_find(s, id, NULL);
    if (!e || e->deleted) return -1;
    e->deleted = 1;
    s->live--;
    return 0;
}

int ivf_set_move(GV_IVFEntrySet *s, size_t id, size_t target) {
    size_t li, slot;
    if (!s || target >= s->nlist || ivf_loc_get(&s->loc, id, &li, &slot) != 0) return -1;
    if (li == target) return 0;
    GV_IVFEntryList *dst = &s->lists[target];
    if (ivf_list_reserve(s, dst) != 0) return -1;
    GV_IVFEntryList *src = &s->lists[li];
    ivf_list_put(s, dst, dst->size, &src->items[slot]);
    s->loc.loc[id].list = target;
    s->loc.loc[id].slot = dst->size;
    dst->size++;
    size_t last = src->size - 1;
    if (slot != last) {
        ivf_list_put(s, src, slot, &src->items[last]);
        s->loc.loc[src->items[slot].id].slot = slot;
    }
    src->size--;
    return 0;
}

size_t ivf_set_assign(const GV_IVFEntrySet *s, const float *centroids, const float *vec) {
    return ivf_assign_list(vec, centroids, s->nlist, s->dim, s->use_cosine);
}

float *ivf_set_snapshot_live(const GV_IVFEntrySet *s, size_t *out_count) {
    if (!s || !out_count) return NULL;
    size_t bytes;
    if (s->live == 0 || ivf_mul3_size(s->live, s->dim, sizeof(float), &bytes) != 0) return NULL;
    float *buf = (float *)gv_alloc(bytes);
    if (!buf) return NULL;
    size_t pos = 0;
    for (size_t c = 0; c < s->nlist; ++c) {
        const GV_IVFEntryList *l = &s->lists[c];
        for (size_t j = 0; j < l->size && pos < s->live; ++j) {
            if (l->items[j].deleted) continue;
            float *dst = buf + pos * s->dim;
            memcpy(dst, l->items[j].vector->data, s->dim * sizeof(float));
            if (s->use_cosine) ivf_normalize(dst, s->dim);
            pos++;
        }
    }
    *out_count = pos;
    return buf;
}

int ivf_set_install_centroids(GV_IVFEntrySet *s, const float *centroids, size_t nlist) {
    if (ivf_set_size(s, nlist) != 0) return -1;
    if (s->next_id > 0) return ivf_set_apply_centroids(s, centroids);
    memcpy(s->centroids, centroids, s->nlist * s->dim * sizeof(float));
    return 0;
}

int ivf_set_apply_centroids(GV_IVFEntrySet *s, const float *centroids) {
    if (!s || !centroids) return -1;
    GV_IVFEntryList *nl = (GV_IVFEntryList *)gv_calloc(s->nlist, sizeof(GV_IVFEntryList));
    if (!nl) return -1;
    size_t *target = s->live ? (size_t *)gv_alloc(s->live * sizeof(size_t)) : NULL;
    if (s->live && !target) { gv_free(nl); return -1; }
    size_t pos = 0;
    for (size_t c = 0; c < s->nlist; ++c) {
        const GV_IVFEntryList *l = &s->lists[c];
        for (size_t j = 0; j < l->size; ++j) {
            if (l->items[j].deleted) continue;
            size_t t = ivf_set_assign(s, centroids, l->items[j].vector->data);
            target[pos++] = t;
            nl[t].size++;
        }
    }
    for (size_t t = 0; t < s->nlist; ++t) {
        size_t want = nl[t].size;
        nl[t].size = 0;
        if (want == 0 || ivf_list_resize(s, &nl[t], want) == 0) continue;
        for (size_t u = 0; u < s->nlist; ++u) nl[u].size = 0;
        ivf_lists_free(s, nl, s->nlist);
        gv_free(target);
        return -1;
    }
    pos = 0;
    for (size_t c = 0; c < s->nlist; ++c) {
        GV_IVFEntryList *l = &s->lists[c];
        for (size_t j = 0; j < l->size; ++j) {
            GV_IVFEntry *e = &l->items[j];
            if (e->deleted) {
                ivf_loc_clear(&s->loc, e->id);
                ivf_entry_release(s, e);
                continue;
            }
            size_t t = target[pos++];
            s->loc.loc[e->id].list = t;
            s->loc.loc[e->id].slot = nl[t].size;
            ivf_list_put(s, &nl[t], nl[t].size++, e);
        }
        gv_free(l->items);
        gv_free(l->codes);
    }
    gv_free(target);
    gv_free(s->lists);
    s->lists = nl;
    memcpy(s->centroids, centroids, s->nlist * s->dim * sizeof(float));
    return 0;
}

float ivf_set_inertia(const GV_IVFEntrySet *s) {
    if (!s) return -1.0f;
    float *scratch = (float *)gv_alloc(s->dim * sizeof(float));
    if (!scratch) return -1.0f;
    double sum = 0.0;
    size_t count = 0;
    for (size_t c = 0; c < s->nlist; ++c) {
        const float *centroid = s->centroids + c * s->dim;
        const GV_IVFEntryList *l = &s->lists[c];
        for (size_t j = 0; j < l->size; ++j) {
            if (l->items[j].deleted) continue;
            const float *v = ivf_coarse_query(l->items[j].vector->data, s->dim, s->use_cosine, scratch);
            sum += (double)gv_l2sq_raw(v, centroid, s->dim);
            count++;
        }
    }
    gv_free(scratch);
    return count ? (float)(sum / (double)count) : 0.0f;
}

typedef struct {
    float dist;
    const GV_IVFEntry *entry;
} IvfSetItem;

GV_HEAP_DEFINE(ivf_set_heap, IvfSetItem)

/** @brief Sort the heap in place, nearest first. */
static void ivf_set_heap_drain(IvfSetItem *heap, size_t n) {
    for (size_t i = n; i > 1; --i) {
        IvfSetItem farthest = heap[0];
        heap[0] = heap[i - 1];
        heap[i - 1] = farthest;
        ivf_set_heap_sift_down(heap, i - 1, 0);
    }
}

int ivf_set_search(const GV_IVFEntrySet *s, const float *q, size_t k, size_t nprobe, size_t rerank,
                   GV_DistanceType dt, const char *fk, const char *fv,
                   GV_IVFApproxFn approx, void *ctx, GV_SearchResult *results) {
    if (!s || !q || !results || !approx) return -1;
    if (k == 0 || s->live == 0) return 0;
    if (gv_search_override_nprobe()) nprobe = gv_search_override_nprobe();
    if (k > s->live) k = s->live;
    GV_IVFWalk w;
    if (ivf_walk_init(&w, q, s->centroids, s->nlist, s->dim, nprobe, s->use_cosine, dt, k, fk, fv) != 0) return -1;
    if (w.test.active && rerank < k * IVF_FILTER_RERANK) rerank = k * IVF_FILTER_RERANK;
    size_t cap = rerank > k ? rerank : k;
    IvfSetItem *heap = (IvfSetItem *)gv_alloc(cap * sizeof(IvfSetItem));
    if (!heap) {
        ivf_walk_free(&w);
        return -1;
    }
    size_t hn = 0;
    for (size_t li; ivf_walk_next(&w, &li);) {
        const GV_IVFEntryList *l = &s->lists[li];
        int late = hn == cap && ivf_walk_distance_first(&w, IVF_APPROX_DIMS * s->dim);
        const GV_IVFEntry *pend[IVF_SCORE_BLOCK];
        float d[IVF_SCORE_BLOCK];
        size_t np = 0;
        for (size_t j = 0; j < l->size; ++j) {
            const GV_IVFEntry *e = &l->items[j];
            if (!e->deleted && (late || !w.test.active || ivf_walk_pass(&w, e->vector->metadata))) pend[np++] = e;
            if (np == 0 || (np < IVF_SCORE_BLOCK && j + 1 < l->size)) continue;
            approx(ctx, pend, np, d);
            for (size_t i = 0; i < np; ++i) {
                if (isnan(d[i]) ||
                    (late && !ivf_walk_near_pass(&w, d[i], heap[0].dist, pend[i]->vector->metadata))) continue;
                ivf_walk_score(&w, d[i]);
                ivf_set_heap_push(heap, &hn, cap, (IvfSetItem){d[i], pend[i]});
            }
            np = 0;
        }
    }
    ivf_walk_free(&w);
    if (rerank > 0) {
        const float *rows[IVF_SCORE_BLOCK];
        float d[IVF_SCORE_BLOCK];
        size_t kept = 0;
        for (size_t at = 0, n; at < hn; at += n) {
            n = hn - at < IVF_SCORE_BLOCK ? hn - at : IVF_SCORE_BLOCK;
            for (size_t i = 0; i < n; ++i) rows[i] = heap[at + i].entry->vector->data;
            gv_distance_gather(q, rows, n, s->dim, dt, d);
            for (size_t i = 0; i < n; ++i) {
                IvfSetItem it = heap[at + i];
                if (!isnan(d[i])) it.dist = d[i];
                ivf_set_heap_push(heap, &kept, k, it);
            }
        }
        hn = kept;
    }
    ivf_set_heap_drain(heap, hn);
    for (size_t i = 0; i < hn; ++i) {
        ivf_fill_result(&results[i], heap[i].entry->vector, heap[i].entry->id, heap[i].dist);
    }
    gv_free(heap);
    return (int)hn;
}

int ivf_set_range_search(const GV_IVFEntrySet *s, const float *q, float radius, size_t max_results,
                         size_t nprobe, GV_DistanceType dt, const char *fk, const char *fv,
                         GV_SearchResult *results) {
    if (!s || !q || !results) return -1;
    if (max_results == 0 || s->live == 0) return 0;
    if (gv_search_override_nprobe()) nprobe = gv_search_override_nprobe();
    if (max_results > s->live) max_results = s->live;
    GV_IVFWalk w;
    if (ivf_walk_init(&w, q, s->centroids, s->nlist, s->dim, nprobe, s->use_cosine, dt, 1, fk, fv) != 0) return -1;
    IvfSetItem *heap = (IvfSetItem *)gv_alloc(max_results * sizeof(IvfSetItem));
    if (!heap) {
        ivf_walk_free(&w);
        return -1;
    }
    size_t hn = 0;
    for (size_t li; ivf_walk_next(&w, &li);) {
        const GV_IVFEntryList *l = &s->lists[li];
        for (size_t j = 0; j < l->size; ++j) {
            const GV_IVFEntry *e = &l->items[j];
            if (e->deleted || !ivf_row_pass(&w.test, e->vector->metadata)) continue;
            float d = gv_distance_raw(q, e->vector->data, s->dim, dt);
            if (isnan(d)) continue;
            ivf_walk_score(&w, d);
            if (d > radius) continue;
            w.idle.improved = 1;
            ivf_set_heap_push(heap, &hn, max_results, (IvfSetItem){d, e});
        }
    }
    ivf_walk_free(&w);
    ivf_set_heap_drain(heap, hn);
    for (size_t i = 0; i < hn; ++i) ivf_fill_result(&results[i], heap[i].entry->vector, heap[i].entry->id, heap[i].dist);
    gv_free(heap);
    return (int)hn;
}

int ivf_set_save_lists(const GV_IVFEntrySet *s, FILE *out, GV_IVFPayloadWrite wp, void *ctx) {
    if (write_u32(out, (uint32_t)s->nlist) != 0) return -1;
    for (size_t i = 0; i < s->nlist; ++i) {
        const GV_IVFEntryList *l = &s->lists[i];
        if (write_u32(out, (uint32_t)l->size) != 0) return -1;
        for (size_t j = 0; j < l->size; ++j) {
            const GV_IVFEntry *e = &l->items[j];
            if (write_u32(out, (uint32_t)e->id) != 0 || write_u32(out, (uint32_t)e->deleted) != 0) return -1;
            if (fwrite(e->vector->data, sizeof(float), s->dim, out) != s->dim) return -1;
            if (wp && wp(ctx, out, e) != 0) return -1;
            if (write_metadata(out, e->vector->metadata) != 0) return -1;
        }
    }
    return 0;
}

int ivf_set_load_lists(GV_IVFEntrySet *s, FILE *in, GV_IVFPayloadRead rp, void *ctx) {
    uint32_t num_lists = 0;
    if (read_u32(in, &num_lists) != 0 || num_lists != s->nlist) return -1;
    size_t min_entry;
    if (ivf_mul_size(s->dim, sizeof(float), &min_entry) != 0) return -1;
    min_entry += 8;
    size_t id_limit = ivf_load_id_limit(in, min_entry);
    for (size_t i = 0; i < s->nlist; ++i) {
        uint32_t list_count = 0;
        if (read_u32(in, &list_count) != 0) return -1;
        size_t need;
        if (ivf_mul_size(list_count, min_entry, &need) != 0 || !ivf_load_sizes_plausible(in, 0, need, 1)) return -1;
        for (uint32_t j = 0; j < list_count; ++j) {
            uint32_t id = 0, deleted = 0;
            if (read_u32(in, &id) != 0 || read_u32(in, &deleted) != 0 || deleted > 1 ||
                id >= id_limit)
                return -1;
            size_t li, slot;
            if (ivf_loc_get(&s->loc, id, &li, &slot) == 0) return -1;
            GV_Vector *vec = vector_create(s->dim);
            if (!vec) return -1;
            if (fread(vec->data, sizeof(float), s->dim, in) != s->dim) { vector_destroy(vec); return -1; }
            void *payload = NULL;
            if (rp && rp(ctx, in, vec->data, &payload) != 0) { vector_destroy(vec); return -1; }
            if (read_metadata_into_vector(in, vec) != 0 ||
                ivf_set_add(s, i, vec, payload, id, (int)deleted) != 0) {
                if (payload && s->payload_free) s->payload_free(payload);
                vector_destroy(vec);
                return -1;
            }
        }
    }
    return 0;
}
