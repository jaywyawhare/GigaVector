#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "index/ivf_base.h"
#include "core/memory.h"
#include "core/scope.h"
#include "core/utils.h"
#include "schema/vector.h"
#include "schema/metadata.h"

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

float ivf_vec_distance(const float *a, const float *b, size_t dim, GV_DistanceType type) {
    GV_Vector va = {.dimension = dim, .data = (float *)a, .metadata = NULL};
    GV_Vector vb = {.dimension = dim, .data = (float *)b, .metadata = NULL};
    return distance(&va, &vb, type);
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

/** Nearest centroid of `vec` (L2, batch4 SIMD); writes the L2 distance to *out_dist when non-NULL. */
static size_t ivf_argmin_centroid(const float *vec, const float *centroids, size_t nlist,
                                  size_t dim, float *out_dist) {
    float best = INFINITY;
    size_t best_i = 0;
    size_t c = 0;
    for (; c + 4 <= nlist; c += 4) {
        float d[4];
        gv_distance_batch4(vec, centroids + c * dim, centroids + (c + 1) * dim,
                           centroids + (c + 2) * dim, centroids + (c + 3) * dim,
                           dim, GV_DISTANCE_EUCLIDEAN, &d[0], &d[1], &d[2], &d[3]);
        for (size_t j = 0; j < 4; ++j) {
            if (d[j] < best) { best = d[j]; best_i = c + j; }
        }
    }
    for (; c < nlist; ++c) {
        float d = ivf_vec_distance(vec, centroids + c * dim, dim, GV_DISTANCE_EUCLIDEAN);
        if (d < best) { best = d; best_i = c; }
    }
    if (out_dist) *out_dist = best;
    return best_i;
}

size_t ivf_nearest_centroid(const float *vec, const float *centroids,
                            size_t nlist, size_t dim) {
    if (nlist == 0) return 0;
    return ivf_argmin_centroid(vec, centroids, nlist, dim, NULL);
}

void ivf_assign_to_list(const float *data, size_t count, size_t dim,
                        const float *centroids, size_t nlist, int *assign) {
    for (size_t i = 0; i < count; i++) {
        assign[i] = nlist ? (int)ivf_argmin_centroid(data + i * dim, centroids, nlist, dim, NULL) : -1;
    }
}

typedef struct { float dist; size_t id; } IvfProbe;

/** Restore the max-heap property (by dist) below position i. */
static void ivf_probe_sift_down(IvfProbe *h, size_t n, size_t i) {
    for (;;) {
        size_t l = 2 * i + 1, r = l + 1, m = i;
        if (l < n && h[l].dist > h[m].dist) m = l;
        if (r < n && h[r].dist > h[m].dist) m = r;
        if (m == i) return;
        IvfProbe t = h[i]; h[i] = h[m]; h[m] = t;
        i = m;
    }
}

/** Offer (dist,id) to a bounded max-heap holding the `cap` smallest entries. */
static void ivf_probe_push(IvfProbe *h, size_t *n, size_t cap, float dist, size_t id) {
    if (*n < cap) {
        size_t i = (*n)++;
        h[i].dist = dist; h[i].id = id;
        while (i > 0) {
            size_t p = (i - 1) / 2;
            if (h[p].dist >= h[i].dist) break;
            IvfProbe t = h[i]; h[i] = h[p]; h[p] = t;
            i = p;
        }
    } else if (dist < h[0].dist) {
        h[0].dist = dist; h[0].id = id;
        ivf_probe_sift_down(h, *n, 0);
    }
}

size_t ivf_select_probes(const float *query, const float *centroids, size_t nlist,
                         size_t dim, size_t nprobe, size_t *out) {
    if (!query || !centroids || !out || nlist == 0 || nprobe == 0) return 0;
    if (nprobe > nlist) nprobe = nlist;
    IvfProbe stack_heap[64];
    IvfProbe *heap = nprobe <= 64 ? stack_heap : (IvfProbe *)gv_alloc(nprobe * sizeof(IvfProbe));
    if (!heap) return 0;
    size_t n = 0;
    size_t c = 0;
    for (; c + 4 <= nlist; c += 4) {
        float d[4];
        gv_distance_batch4(query, centroids + c * dim, centroids + (c + 1) * dim,
                           centroids + (c + 2) * dim, centroids + (c + 3) * dim,
                           dim, GV_DISTANCE_EUCLIDEAN, &d[0], &d[1], &d[2], &d[3]);
        for (size_t j = 0; j < 4; ++j) ivf_probe_push(heap, &n, nprobe, d[j], c + j);
    }
    for (; c < nlist; ++c) {
        ivf_probe_push(heap, &n, nprobe,
                       ivf_vec_distance(query, centroids + c * dim, dim, GV_DISTANCE_EUCLIDEAN), c);
    }
    size_t written = n;
    while (n > 0) {
        out[n - 1] = heap[0].id;
        heap[0] = heap[n - 1];
        n--;
        if (n > 0) ivf_probe_sift_down(heap, n, 0);
    }
    if (heap != stack_heap) gv_free(heap);
    return written;
}

size_t ivf_assign_list(const float *vec, const float *centroids, size_t nlist, size_t dim,
                       int use_cosine) {
    float stack_buf[256];
    float *scratch = dim <= 256 ? stack_buf : (float *)gv_alloc(dim * sizeof(float));
    const float *cq = ivf_coarse_query(vec, dim, use_cosine, scratch);
    size_t best = ivf_nearest_centroid(cq, centroids, nlist, dim);
    if (scratch != stack_buf) gv_free(scratch);
    return best;
}

size_t *ivf_probe_lists(const float *q, const float *centroids, size_t nlist, size_t dim,
                        size_t nprobe, int normalize, size_t *np) {
    if (gv_search_override_nprobe()) nprobe = gv_search_override_nprobe();
    if (nprobe == 0) nprobe = 1;
    if (nprobe > nlist) nprobe = nlist;
    size_t *probes = (size_t *)gv_alloc(nprobe * sizeof(size_t));
    float *scratch = (float *)gv_alloc(dim * sizeof(float));
    if (!probes || !scratch) { gv_free(probes); gv_free(scratch); return NULL; }
    const float *cq = ivf_coarse_query(q, dim, normalize, scratch);
    *np = ivf_select_probes(cq, centroids, nlist, dim, nprobe, probes);
    gv_free(scratch);
    return probes;
}

/** Squared L2 from `c` to every row of `data`, folded into mind[] as a running minimum. */
static void ivf_update_min_dist(const float *data, size_t count, size_t dim,
                                const float *c, float *mind) {
    size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        float d[4];
        gv_distance_batch4(c, data + i * dim, data + (i + 1) * dim, data + (i + 2) * dim,
                           data + (i + 3) * dim, dim, GV_DISTANCE_EUCLIDEAN,
                           &d[0], &d[1], &d[2], &d[3]);
        for (size_t j = 0; j < 4; ++j) {
            float sq = d[j] * d[j];
            if (sq < mind[i + j]) mind[i + j] = sq;
        }
    }
    for (; i < count; ++i) {
        float d = ivf_vec_distance(c, data + i * dim, dim, GV_DISTANCE_EUCLIDEAN);
        if (d * d < mind[i]) mind[i] = d * d;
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
    if (!assign || !mind || !sums || !counts) {
        gv_free(assign); gv_free(mind); gv_free(sums); gv_free(counts);
        return -1;
    }

    uint32_t rng = 0x2545F491u ^ (uint32_t)count ^ ((uint32_t)dim << 16) ^ (uint32_t)nlist;
    ivf_kmeanspp_seed(data, count, dim, nlist, out_centroids, mind, &rng);

    for (size_t iter = 0; iter < iters; iter++) {
        memset(sums, 0, cdim * sizeof(double));
        memset(counts, 0, nlist * sizeof(size_t));
        for (size_t i = 0; i < count; i++) {
            const float *vec = data + i * dim;
            float d;
            size_t c = ivf_argmin_centroid(vec, out_centroids, nlist, dim, &d);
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

    gv_free(assign);
    gv_free(mind);
    gv_free(sums);
    gv_free(counts);
    return 0;
}
