#define _POSIX_C_SOURCE 200112L

#include "index/rabitq.h"
#include "index/ivf_base.h"
#include "core/memory.h"
#include "core/scope.h"
#include "core/utils.h"
#include "core/heap.h"
#include "schema/vector.h"
#include "schema/metadata.h"
#include "storage/soa_storage.h"
#include "search/distance.h"

#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>

#define RABITQ_MAGIC_V1        0x52425451UL
#define RABITQ_MAGIC_V2        0x32515452UL
#define RABITQ_FORMAT          2u
#define RABITQ_ROUNDS          3
#define RABITQ_TRAIN_MIN       1024
#define RABITQ_RETRAIN_GROWTH  4
#define RABITQ_MAX_AUTO_NLIST  4096
#define RABITQ_DEFAULT_RERANK  10
#define RABITQ_MIN_NPROBE      8
#define RABITQ_SAMPLE_PER_LIST 64
#define RABITQ_SAMPLE_MIN      16384
#define RABITQ_TRAIN_ITERS     10

typedef struct {
    uint32_t list;
    float rnorm;
    float x0;
    float onorm;
} RBQRow;

typedef struct {
    size_t *ids;
    size_t count;
    size_t cap;
} RBQList;

typedef struct {
    size_t           dim;
    size_t           padded_dim;
    size_t           code_words;
    float           *signs;
    GV_SoAStorage   *storage;
    int              owns_storage;
    size_t           nlist;
    float           *centroids;
    RBQList         *lists;
    size_t           trained_at;
    uint64_t        *codes;
    RBQRow          *rows;
    size_t           count;
    size_t           cap;
    GV_RaBitQConfig  config;
} GV_RaBitQIndex;

typedef struct { float dist; size_t idx; } RBQCandidate;
GV_HEAP_DEFINE(rbq_heap, RBQCandidate)

static size_t next_pow2_ge64(size_t n) {
    size_t p = 64;
    while (p < n) p <<= 1;
    return p;
}

/** @brief Deterministic +-1 sign vector from @p seed (LCG). */
static void generate_signs(float *signs, size_t n, uint64_t seed) {
    uint64_t s = seed ^ 0x6c62272e07bb0142ULL;
    for (size_t i = 0; i < n; i++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        signs[i] = (s >> 63) ? 1.0f : -1.0f;
    }
}

/** @brief In-place orthonormal Walsh-Hadamard transform (n a power of 2). */
static void wht(float *x, size_t n) {
    for (size_t len = 1; len < n; len <<= 1) {
        for (size_t i = 0; i < n; i += len << 1) {
            for (size_t j = i; j < i + len; j++) {
                float u = x[j], v = x[j + len];
                x[j]       = u + v;
                x[j + len] = u - v;
            }
        }
    }
    float inv = 1.0f / sqrtf((float)n);
    for (size_t i = 0; i < n; i++) x[i] *= inv;
}

/** @brief Random orthogonal rotation of @p src (dim floats, zero padded) into @p dst (padded_dim floats). */
static void rbq_rotate(const GV_RaBitQIndex *idx, const float *src, float *dst) {
    size_t d = idx->padded_dim;
    memcpy(dst, src, idx->dim * sizeof(float));
    if (d > idx->dim) memset(dst + idx->dim, 0, (d - idx->dim) * sizeof(float));
    for (size_t r = 0; r < RABITQ_ROUNDS; r++) {
        const float *sg = idx->signs + r * d;
        for (size_t i = 0; i < d; i++) dst[i] *= sg[i];
        wht(dst, d);
    }
}

/** @brief Pack sign bits (>= 0 -> 1) of @p x into padded_dim / 64 words. */
static void binarize(const float *x, uint64_t *codes, size_t padded_dim) {
    for (size_t w = 0; w < padded_dim / 64; w++) {
        uint64_t word = 0;
        const float *base = x + w * 64;
        for (int b = 0; b < 64; b++) {
            if (base[b] >= 0.0f) word |= (1ULL << b);
        }
        codes[w] = word;
    }
}

/** @brief Centroid of list @p l. */
static const float *rbq_centroid(const GV_RaBitQIndex *idx, size_t l) {
    return idx->centroids + l * idx->dim;
}

/** @brief List whose centroid is nearest @p v. */
static size_t rbq_assign(const GV_RaBitQIndex *idx, const float *v) {
    return idx->nlist <= 1 ? 0 : ivf_nearest_centroid(v, idx->centroids, idx->nlist, idx->dim);
}

/** @brief Encode @p o against list @p l into @p code / @p row; @p res and @p rot are dim / padded_dim scratch. */
static void rbq_encode(const GV_RaBitQIndex *idx, const float *o, size_t l, float *res, float *rot,
                       uint64_t *code, RBQRow *row) {
    const float *c = rbq_centroid(idx, l);
    float rn2 = 0.0f, on2 = 0.0f;
    for (size_t j = 0; j < idx->dim; j++) {
        res[j] = o[j] - c[j];
        rn2 += res[j] * res[j];
        on2 += o[j] * o[j];
    }
    float rn = sqrtf(rn2);
    if (rn > 0.0f) {
        float inv = 1.0f / rn;
        for (size_t j = 0; j < idx->dim; j++) res[j] *= inv;
    }
    rbq_rotate(idx, res, rot);
    binarize(rot, code, idx->padded_dim);
    float s = 0.0f;
    for (size_t i = 0; i < idx->padded_dim; i++) s += fabsf(rot[i]);
    float x0 = s / sqrtf((float)idx->padded_dim);
    row->list = (uint32_t)l;
    row->rnorm = rn;
    row->x0 = (rn > 0.0f && x0 > 0.0f) ? x0 : 1.0f;
    row->onorm = sqrtf(on2);
}

/** @brief Make room for @p extra more ids in list @p L. */
static int rbq_list_reserve(RBQList *L, size_t extra) {
    if (L->count + extra <= L->cap) return 0;
    size_t nc = L->cap ? L->cap : 16;
    while (nc < L->count + extra) {
        if (nc > SIZE_MAX / 2 / sizeof(size_t)) return -1;
        nc *= 2;
    }
    size_t *n = (size_t *)gv_realloc(L->ids, nc * sizeof(size_t));
    if (!n) return -1;
    L->ids = n;
    L->cap = nc;
    return 0;
}

/** @brief Remove @p id from list @p L (order not kept). */
static void rbq_list_remove(RBQList *L, size_t id) {
    for (size_t i = 0; i < L->count; i++) {
        if (L->ids[i] == id) {
            L->ids[i] = L->ids[--L->count];
            return;
        }
    }
}

static void rbq_lists_free(RBQList *lists, size_t nlist) {
    if (!lists) return;
    for (size_t l = 0; l < nlist; l++) gv_free(lists[l].ids);
    gv_free(lists);
}

/** @brief Grow the per-row arrays to hold @p need rows. */
static int rbq_reserve_rows(GV_RaBitQIndex *idx, size_t need) {
    if (need <= idx->cap) return 0;
    size_t nc = idx->cap ? idx->cap : 256;
    while (nc < need) nc *= 2;
    if (nc > SIZE_MAX / (idx->code_words * sizeof(uint64_t)) || nc > SIZE_MAX / sizeof(RBQRow)) return -1;
    uint64_t *codes = (uint64_t *)gv_realloc(idx->codes, nc * idx->code_words * sizeof(uint64_t));
    if (!codes) return -1;
    idx->codes = codes;
    RBQRow *rows = (RBQRow *)gv_realloc(idx->rows, nc * sizeof(RBQRow));
    if (!rows) return -1;
    idx->rows = rows;
    idx->cap = nc;
    return 0;
}

/** @brief Install a single zero centroid (the untrained state). */
static int rbq_set_untrained(GV_RaBitQIndex *idx) {
    float *c = (float *)gv_calloc(idx->dim, sizeof(float));
    RBQList *lists = (RBQList *)gv_calloc(1, sizeof(RBQList));
    if (!c || !lists) { gv_free(c); gv_free(lists); return -1; }
    gv_free(idx->centroids);
    rbq_lists_free(idx->lists, idx->nlist);
    idx->centroids = c;
    idx->lists = lists;
    idx->nlist = 1;
    idx->trained_at = 0;
    return 0;
}

/** @brief Encode storage rows [idx->count, storage->count) and append them to their lists. */
static int rbq_append_rows(GV_RaBitQIndex *idx) {
    size_t n = idx->storage->count;
    if (n <= idx->count) return 0;
    if (rbq_reserve_rows(idx, n) != 0) return -1;
    float *buf = (float *)gv_alloc((idx->dim + idx->padded_dim) * sizeof(float));
    if (!buf) return -1;
    int rc = 0;
    for (size_t i = idx->count; i < n; i++) {
        const float *v = soa_storage_get_data(idx->storage, i);
        if (!v) { rc = -1; break; }
        size_t l = rbq_assign(idx, v);
        int live = soa_storage_is_deleted(idx->storage, i) != 1;
        if (live && rbq_list_reserve(&idx->lists[l], 1) != 0) { rc = -1; break; }
        rbq_encode(idx, v, l, buf, buf + idx->dim, idx->codes + i * idx->code_words, &idx->rows[i]);
        if (live) idx->lists[l].ids[idx->lists[l].count++] = i;
        idx->count = i + 1;
    }
    gv_free(buf);
    return rc;
}

/** @brief Train @p nlist centroids on the live rows and re-encode every row; state is unchanged on failure. */
static int rbq_train(GV_RaBitQIndex *idx, size_t nlist) {
    size_t n = idx->count, dim = idx->dim, cw = idx->code_words;
    size_t live = 0;
    for (size_t i = 0; i < n; i++) live += soa_storage_is_deleted(idx->storage, i) != 1;
    if (nlist < 2 || live < nlist) return -1;
    size_t ns = nlist * RABITQ_SAMPLE_PER_LIST;
    if (ns < RABITQ_SAMPLE_MIN) ns = RABITQ_SAMPLE_MIN;
    if (ns > live) ns = live;
    size_t cbytes;
    if (ivf_mul3_size(nlist, dim, sizeof(float), &cbytes) != 0) return -1;

    float *sample = (float *)gv_alloc(ns * dim * sizeof(float));
    float *cent = (float *)gv_alloc(cbytes);
    uint64_t *codes = (uint64_t *)gv_alloc((idx->cap ? idx->cap : 1) * cw * sizeof(uint64_t));
    RBQRow *rows = (RBQRow *)gv_alloc((idx->cap ? idx->cap : 1) * sizeof(RBQRow));
    RBQList *lists = (RBQList *)gv_calloc(nlist, sizeof(RBQList));
    float *buf = (float *)gv_alloc((dim + idx->padded_dim) * sizeof(float));
    int rc = -1;
    if (!sample || !cent || !codes || !rows || !lists || !buf) goto out;

    size_t taken = 0, seen = 0;
    for (size_t i = 0; i < n && taken < ns; i++) {
        if (soa_storage_is_deleted(idx->storage, i) == 1) continue;
        if ((seen++ * ns) / live < taken) continue;
        memcpy(sample + taken * dim, soa_storage_get_data(idx->storage, i), dim * sizeof(float));
        taken++;
    }
    if (taken < nlist || ivf_train_centroids(sample, taken, dim, nlist, RABITQ_TRAIN_ITERS, cent) != 0) goto out;

    GV_RaBitQIndex tmp = *idx;
    tmp.centroids = cent;
    tmp.nlist = nlist;
    size_t *counts = (size_t *)gv_calloc(nlist, sizeof(size_t));
    if (!counts) goto out;
    for (size_t i = 0; i < n; i++) {
        const float *v = soa_storage_get_data(idx->storage, i);
        size_t l = rbq_assign(&tmp, v);
        rbq_encode(&tmp, v, l, buf, buf + dim, codes + i * cw, &rows[i]);
        if (soa_storage_is_deleted(idx->storage, i) != 1) counts[l]++;
    }
    for (size_t l = 0; l < nlist; l++) {
        if (counts[l] == 0) continue;
        lists[l].ids = (size_t *)gv_alloc(counts[l] * sizeof(size_t));
        if (!lists[l].ids) { gv_free(counts); goto out; }
        lists[l].cap = counts[l];
    }
    gv_free(counts);
    for (size_t i = 0; i < n; i++) {
        if (soa_storage_is_deleted(idx->storage, i) == 1) continue;
        RBQList *L = &lists[rows[i].list];
        L->ids[L->count++] = i;
    }

    gv_free(idx->centroids);
    gv_free(idx->codes);
    gv_free(idx->rows);
    rbq_lists_free(idx->lists, idx->nlist);
    idx->centroids = cent;
    idx->codes = codes;
    idx->rows = rows;
    idx->lists = lists;
    idx->nlist = nlist;
    idx->trained_at = n;
    cent = NULL;
    codes = NULL;
    rows = NULL;
    lists = NULL;
    rc = 0;

out:
    gv_free(buf);
    rbq_lists_free(lists, nlist);
    gv_free(rows);
    gv_free(codes);
    gv_free(cent);
    gv_free(sample);
    return rc;
}

/** @brief Auto list count for @p n rows. */
static size_t rbq_auto_nlist(size_t n) {
    size_t r = (size_t)sqrt((double)n);
    if (r < 2) r = 2;
    return r > RABITQ_MAX_AUTO_NLIST ? RABITQ_MAX_AUTO_NLIST : r;
}

/** @brief Train (or retrain after enough growth) when the row count calls for it; failures keep the current lists. */
static void rbq_maybe_train(GV_RaBitQIndex *idx) {
    size_t n = idx->count;
    if (idx->config.nlist > 1) {
        size_t need = idx->config.nlist * 4;
        if (need < RABITQ_TRAIN_MIN) need = RABITQ_TRAIN_MIN;
        if (idx->trained_at == 0 && n >= need) (void)rbq_train(idx, idx->config.nlist);
        return;
    }
    if (idx->config.nlist == 1 || n < RABITQ_TRAIN_MIN) return;
    if (idx->trained_at != 0 && n / RABITQ_RETRAIN_GROWTH < idx->trained_at) return;
    size_t want = rbq_auto_nlist(n);
    if (idx->trained_at != 0 && want <= idx->nlist) {
        idx->trained_at = n;
        return;
    }
    (void)rbq_train(idx, want);
}

void *rabitq_create(size_t dimension, const GV_RaBitQConfig *config,
                    GV_SoAStorage *soa_storage) {
    if (dimension == 0 || dimension > SIZE_MAX / 2 / sizeof(float)) return NULL;
    if (soa_storage && soa_storage->dimension != dimension) return NULL;

    GV_RaBitQIndex *idx = (GV_RaBitQIndex *)gv_calloc(1, sizeof(GV_RaBitQIndex));
    if (!idx) return NULL;

    idx->dim        = dimension;
    idx->padded_dim = next_pow2_ge64(dimension);
    idx->code_words = idx->padded_dim / 64;

    if (config) {
        idx->config = *config;
    } else {
        idx->config.seed = 42;
    }
    if (idx->config.rerank_factor == 0) idx->config.rerank_factor = RABITQ_DEFAULT_RERANK;

    idx->signs = (float *)gv_alloc(RABITQ_ROUNDS * idx->padded_dim * sizeof(float));
    if (!idx->signs || rbq_set_untrained(idx) != 0) {
        rabitq_destroy(idx);
        return NULL;
    }
    generate_signs(idx->signs, RABITQ_ROUNDS * idx->padded_dim, idx->config.seed);

    if (soa_storage) {
        idx->storage = soa_storage;
    } else {
        idx->storage = soa_storage_create(dimension, 0);
        if (!idx->storage) { rabitq_destroy(idx); return NULL; }
        idx->owns_storage = 1;
    }
    return idx;
}

int rabitq_insert(void *index, GV_Vector *vector) {
    if (!index || !vector || !vector->data) return -1;
    GV_RaBitQIndex *idx = (GV_RaBitQIndex *)index;
    if (vector->dimension != idx->dim) return -1;

    if (rbq_append_rows(idx) != 0) return -1;
    if (idx->storage->count == SIZE_MAX || rbq_reserve_rows(idx, idx->storage->count + 1) != 0) return -1;
    size_t l = rbq_assign(idx, vector->data);
    if (rbq_list_reserve(&idx->lists[l], 1) != 0) return -1;
    float *buf = (float *)gv_alloc((idx->dim + idx->padded_dim) * sizeof(float));
    if (!buf) return -1;

    size_t vi = soa_storage_add(idx->storage, vector->data, vector->metadata);
    if (vi == (size_t)-1) { gv_free(buf); return -1; }
    vector->metadata = NULL;

    rbq_encode(idx, soa_storage_get_data(idx->storage, vi), l, buf, buf + idx->dim,
               idx->codes + vi * idx->code_words, &idx->rows[vi]);
    idx->lists[l].ids[idx->lists[l].count++] = vi;
    idx->count = vi + 1;
    gv_free(buf);

    vector_destroy(vector);
    rbq_maybe_train(idx);
    return 0;
}

/** @brief Owned copy of row @p vi into @p r. */
static void fill_result(const GV_RaBitQIndex *idx, size_t vi, float dist, GV_SearchResult *r) {
    r->id = vi;
    r->distance = dist;
    r->is_sparse = 0;
    r->sparse_vector = NULL;
    GV_Vector *copy = vector_create_from_data(idx->dim, soa_storage_get_data(idx->storage, vi));
    if (copy) copy->metadata = metadata_copy(soa_storage_get_metadata(idx->storage, vi));
    r->vector = copy;
}

/** @brief Fill @p lut ((padded_dim / 8) x 256) with the sum of @p qr over the set bits of every byte value. */
static void rbq_build_lut(const float *qr, size_t padded_dim, float *lut) {
    for (size_t g = 0; g < padded_dim / 8; g++) {
        float *t = lut + g * 256;
        const float *q = qr + g * 8;
        t[0] = 0.0f;
        for (unsigned v = 1; v < 256; v++) t[v] = t[v & (v - 1)] + q[__builtin_ctz(v)];
    }
}

/** @brief Sum of the rotated query over the code's set bits. */
static float rbq_code_dot(const uint64_t *code, size_t code_words, const float *lut) {
    float s = 0.0f;
    for (size_t w = 0; w < code_words; w++) {
        uint64_t word = code[w];
        const float *t = lut + w * 8 * 256;
        for (size_t b = 0; b < 8; b++) s += t[b * 256 + ((word >> (8 * b)) & 0xFF)];
    }
    return s;
}

/** @brief Estimated distance under @p metric from the estimated squared L2 @p l2 and the vector norms. */
static float rbq_metric_score(GV_DistanceType metric, float l2, float onorm, float qnorm) {
    float ip = 0.5f * (onorm * onorm + qnorm * qnorm - l2);
    switch (metric) {
        case GV_DISTANCE_DOT_PRODUCT: return -ip;
        case GV_DISTANCE_COSINE: return (onorm > 0.0f && qnorm > 0.0f) ? 1.0f - ip / (onorm * qnorm) : 1.0f;
        default: return l2;
    }
}

int rabitq_search(void *index, const GV_Vector *query, size_t k,
                  GV_SearchResult *results, GV_DistanceType distance_type,
                  const char *filter_key, const char *filter_value) {
    if (!index || !query || !query->data || !results) return -1;
    GV_RaBitQIndex *idx = (GV_RaBitQIndex *)index;
    if (query->dimension != idx->dim || (unsigned)distance_type > GV_DISTANCE_JACCARD) return -1;
    if (k == 0) return 0;

    size_t n = idx->storage->count < idx->count ? idx->storage->count : idx->count;
    if (n == 0) return 0;

    size_t rerank_k = 0;
    if (__builtin_mul_overflow(idx->config.rerank_factor, k, &rerank_k) || rerank_k > n) rerank_k = n;
    if (rerank_k < k) rerank_k = k;

    size_t nlist = idx->nlist;
    size_t nprobe = gv_search_override_nprobe();
    if (nprobe == 0) nprobe = idx->config.nprobe;
    if (nprobe == 0) {
        nprobe = nlist / 8;
        if (nprobe < RABITQ_MIN_NPROBE) nprobe = RABITQ_MIN_NPROBE;
    }
    if (nprobe > nlist) nprobe = nlist;

    size_t dim = idx->dim, d = idx->padded_dim, cw = idx->code_words;
    size_t lut_floats = (d / 8) * 256;
    size_t *order = (size_t *)gv_alloc(nlist * sizeof(size_t));
    float *scratch = (float *)gv_alloc((dim + d + lut_floats) * sizeof(float));
    RBQCandidate *heap = (RBQCandidate *)gv_alloc(rerank_k * sizeof(RBQCandidate));
    if (!order || !scratch || !heap) {
        gv_free(order); gv_free(scratch); gv_free(heap);
        return -1;
    }
    float *res = scratch, *qr = scratch + dim, *lut = scratch + dim + d;

    size_t nord = 1;
    order[0] = 0;
    if (nlist > 1) nord = ivf_select_probes(query->data, idx->centroids, nlist, dim, nlist, order);
    if (nord == 0) {
        gv_free(order); gv_free(scratch); gv_free(heap);
        return -1;
    }

    float q2 = 0.0f;
    for (size_t j = 0; j < dim; j++) q2 += query->data[j] * query->data[j];
    float qnorm = sqrtf(q2);
    float inv_sqrt_d = 1.0f / sqrtf((float)d);
    int filtered = filter_key && filter_value;

    size_t heap_sz = 0;
    for (size_t li = 0; li < nord; li++) {
        if (li >= nprobe && heap_sz >= k) break;
        const RBQList *L = &idx->lists[order[li]];
        if (L->count == 0) continue;
        const float *c = rbq_centroid(idx, order[li]);
        float qc2 = 0.0f;
        for (size_t j = 0; j < dim; j++) {
            res[j] = query->data[j] - c[j];
            qc2 += res[j] * res[j];
        }
        float qc = sqrtf(qc2);
        float sumq = 0.0f;
        if (qc > 0.0f) {
            float inv = 1.0f / qc;
            for (size_t j = 0; j < dim; j++) res[j] *= inv;
            rbq_rotate(idx, res, qr);
            for (size_t i = 0; i < d; i++) sumq += qr[i];
            rbq_build_lut(qr, d, lut);
        }
        for (size_t t = 0; t < L->count; t++) {
            size_t id = L->ids[t];
            if (id >= n || soa_storage_is_deleted(idx->storage, id) == 1) continue;
            if (filtered && !metadata_match(soa_storage_get_metadata(idx->storage, id), filter_key, filter_value)) {
                continue;
            }
            const RBQRow *row = &idx->rows[id];
            float l2 = row->rnorm * row->rnorm + qc2;
            if (qc > 0.0f && row->rnorm > 0.0f) {
                float ip = (2.0f * rbq_code_dot(idx->codes + id * cw, cw, lut) - sumq) * inv_sqrt_d;
                l2 -= 2.0f * row->rnorm * qc * (ip / row->x0);
            }
            rbq_heap_push(heap, &heap_sz, rerank_k, (RBQCandidate){
                rbq_metric_score(distance_type, l2, row->onorm, qnorm), id });
        }
    }
    gv_free(order);
    gv_free(scratch);

    if (heap_sz == 0) { gv_free(heap); return 0; }

    RBQCandidate *top = (RBQCandidate *)gv_alloc(k * sizeof(RBQCandidate));
    if (!top) { gv_free(heap); return -1; }
    size_t top_sz = 0;
    for (size_t i = 0; i < heap_sz; i++) {
        size_t vi = heap[i].idx;
        float dist = gv_distance_raw(query->data, soa_storage_get_data(idx->storage, vi), dim, distance_type);
        if (isnan(dist)) continue;
        rbq_heap_push(top, &top_sz, k, (RBQCandidate){ dist, vi });
    }
    gv_free(heap);

    int found = (int)top_sz;
    for (int i = found - 1; i >= 0; i--) {
        fill_result(idx, top[0].idx, top[0].dist, &results[i]);
        top[0] = top[--top_sz];
        if (top_sz > 0) rbq_heap_sift_down(top, top_sz, 0);
    }
    gv_free(top);
    return found;
}

int rabitq_range_search(void *index, const GV_Vector *query, float radius,
                        GV_SearchResult *results, size_t max_results,
                        GV_DistanceType distance_type,
                        const char *filter_key, const char *filter_value) {
    if (!index || !query || !query->data || !results || isnan(radius) ||
        (radius < 0.0f && distance_type != GV_DISTANCE_DOT_PRODUCT)) return -1;
    GV_RaBitQIndex *idx = (GV_RaBitQIndex *)index;
    if (query->dimension != idx->dim || (unsigned)distance_type > GV_DISTANCE_JACCARD) return -1;
    if (max_results == 0) return 0;

    size_t found = 0;
    size_t n = idx->storage->count;
    for (size_t i = 0; i < n && found < max_results; i++) {
        if (soa_storage_is_deleted(idx->storage, i) == 1) continue;
        if (filter_key && filter_value &&
            !metadata_match(soa_storage_get_metadata(idx->storage, i), filter_key, filter_value)) continue;
        float d = gv_distance_raw(query->data, soa_storage_get_data(idx->storage, i), idx->dim, distance_type);
        if (d <= radius) fill_result(idx, i, d, &results[found++]);
    }
    return (int)found;
}

int rabitq_delete(void *index, size_t vector_index) {
    if (!index) return -1;
    GV_RaBitQIndex *idx = (GV_RaBitQIndex *)index;
    if (vector_index >= idx->storage->count) return -1;
    return soa_storage_mark_deleted(idx->storage, vector_index);
}

int rabitq_update(void *index, size_t vector_index,
                  const float *new_data, size_t dimension) {
    if (!index || !new_data) return -1;
    GV_RaBitQIndex *idx = (GV_RaBitQIndex *)index;
    if (dimension != idx->dim) return -1;
    if (vector_index >= idx->storage->count || soa_storage_is_deleted(idx->storage, vector_index) != 0) return -1;
    if (vector_index >= idx->count) return soa_storage_update_data(idx->storage, vector_index, new_data);

    size_t old_l = idx->rows[vector_index].list;
    size_t l = rbq_assign(idx, new_data);
    if (l != old_l && rbq_list_reserve(&idx->lists[l], 1) != 0) return -1;
    float *buf = (float *)gv_alloc((idx->dim + idx->padded_dim) * sizeof(float));
    if (!buf) return -1;
    int rc = soa_storage_update_data(idx->storage, vector_index, new_data);
    if (rc == 0) {
        rbq_encode(idx, new_data, l, buf, buf + idx->dim,
                   idx->codes + vector_index * idx->code_words, &idx->rows[vector_index]);
        if (l != old_l) {
            rbq_list_remove(&idx->lists[old_l], vector_index);
            idx->lists[l].ids[idx->lists[l].count++] = vector_index;
        }
    }
    gv_free(buf);
    return rc;
}

size_t rabitq_count(const void *index) {
    if (!index) return 0;
    const GV_RaBitQIndex *idx = (const GV_RaBitQIndex *)index;
    return idx->storage ? soa_storage_count(idx->storage) : idx->count;
}

void rabitq_destroy(void *index) {
    if (!index) return;
    GV_RaBitQIndex *idx = (GV_RaBitQIndex *)index;
    gv_free(idx->signs);
    gv_free(idx->centroids);
    rbq_lists_free(idx->lists, idx->nlist);
    gv_free(idx->codes);
    gv_free(idx->rows);
    if (idx->owns_storage && idx->storage)
        soa_storage_destroy(idx->storage);
    gv_free(idx);
}

int rabitq_save(const void *index, FILE *out, uint32_t version) {
    if (!index || !out) return -1;
    const GV_RaBitQIndex *idx = (const GV_RaBitQIndex *)index;
    if (!idx->storage) return -1;

    if (write_u32(out, RABITQ_MAGIC_V2) != 0 || write_u32(out, RABITQ_FORMAT) != 0) return -1;
    if (write_u64(out, (uint64_t)idx->dim) != 0 ||
        write_u64(out, idx->config.seed) != 0 ||
        write_u64(out, (uint64_t)idx->config.rerank_factor) != 0 ||
        write_u64(out, (uint64_t)idx->config.nlist) != 0 ||
        write_u64(out, (uint64_t)idx->config.nprobe) != 0 ||
        write_u64(out, (uint64_t)idx->count) != 0 ||
        write_u64(out, (uint64_t)idx->nlist) != 0 ||
        write_u64(out, (uint64_t)idx->trained_at) != 0) return -1;
    if (write_floats(out, idx->centroids, idx->nlist * idx->dim) != 0) return -1;
    for (size_t i = 0; i < idx->count; i++) {
        const RBQRow *r = &idx->rows[i];
        if (write_u32(out, r->list) != 0 || write_f32(out, r->rnorm) != 0 ||
            write_f32(out, r->x0) != 0 || write_f32(out, r->onorm) != 0) return -1;
        for (size_t w = 0; w < idx->code_words; w++) {
            if (write_u64(out, idx->codes[i * idx->code_words + w]) != 0) return -1;
        }
    }
    return soa_storage_save(idx->storage, out, version);
}

/** @brief Read and discard @p bytes from @p in. */
static int rbq_skip(FILE *in, uint64_t bytes) {
    char buf[4096];
    while (bytes > 0) {
        size_t chunk = bytes < sizeof(buf) ? (size_t)bytes : sizeof(buf);
        if (fread(buf, 1, chunk, in) != chunk) return -1;
        bytes -= chunk;
    }
    return 0;
}

/** @brief Legacy (single global code, no centroids) payload after the magic: rows are re-encoded from storage. */
static int rbq_load_v1(void **index_ptr, FILE *in, size_t dimension, uint32_t version,
                       GV_SoAStorage *storage) {
    uint64_t dim, seed, rf, cnt, cap, cw;
    if (read_u64(in, &dim) != 0 || read_u64(in, &seed) != 0 || read_u64(in, &rf) != 0 ||
        read_u64(in, &cnt) != 0 || read_u64(in, &cap) != 0 || read_u64(in, &cw) != 0) return -1;
    if (dim == 0 || dim > SIZE_MAX / 2 / sizeof(float) || (dimension != 0 && (size_t)dim != dimension)) return -1;
    if (cnt > cap || rf > 1024) return -1;
    if (cw != next_pow2_ge64((size_t)dim) / 64 || cap > UINT64_MAX / (cw * sizeof(uint64_t) + 1)) return -1;

    GV_RaBitQConfig cfg = { .seed = seed, .rerank_factor = (size_t)rf };
    GV_RaBitQIndex *idx = (GV_RaBitQIndex *)rabitq_create((size_t)dim, &cfg, storage);
    if (!idx) return -1;
    if (rbq_skip(in, cap * cw * sizeof(uint64_t) + cap) != 0 || soa_storage_load(idx->storage, in, version) != 0 ||
        rbq_append_rows(idx) != 0) {
        rabitq_destroy(idx);
        return -1;
    }
    rbq_maybe_train(idx);
    *index_ptr = idx;
    return 0;
}

int rabitq_load(void **index_ptr, FILE *in, size_t dimension,
                uint32_t version, GV_SoAStorage *storage) {
    if (!index_ptr || !in) return -1;
    *index_ptr = NULL;

    uint32_t magic = 0;
    if (read_u32(in, &magic) != 0) return -1;
    if (magic == RABITQ_MAGIC_V1) return rbq_load_v1(index_ptr, in, dimension, version, storage);
    if (magic != RABITQ_MAGIC_V2) return -1;

    uint32_t format = 0;
    uint64_t dim, seed, rf, cfg_nlist, cfg_nprobe, cnt, nlist, trained_at;
    if (read_u32(in, &format) != 0 || format != RABITQ_FORMAT) return -1;
    if (read_u64(in, &dim) != 0 || read_u64(in, &seed) != 0 || read_u64(in, &rf) != 0 ||
        read_u64(in, &cfg_nlist) != 0 || read_u64(in, &cfg_nprobe) != 0 || read_u64(in, &cnt) != 0 ||
        read_u64(in, &nlist) != 0 || read_u64(in, &trained_at) != 0) return -1;
    if (dim == 0 || dim > SIZE_MAX / 2 / sizeof(float) || (dimension != 0 && (size_t)dim != dimension)) return -1;
    if (rf > 1024 || nlist == 0 || nlist > UINT32_MAX || cfg_nlist > UINT32_MAX || cfg_nprobe > UINT32_MAX ||
        cnt > 100000000u || trained_at > cnt || (nlist == 1) != (trained_at == 0)) return -1;
    size_t cw = next_pow2_ge64((size_t)dim) / 64;
    size_t cbytes, rbytes;
    if (ivf_mul3_size((size_t)nlist, (size_t)dim, sizeof(float), &cbytes) != 0 ||
        ivf_mul_size((size_t)cnt, 16 + cw * sizeof(uint64_t), &rbytes) != 0 || cbytes > SIZE_MAX - rbytes ||
        !ivf_load_sizes_plausible(in, 0, cbytes + rbytes, 1)) return -1;

    GV_RaBitQConfig cfg = { .seed = seed, .rerank_factor = (size_t)rf,
                            .nlist = (size_t)cfg_nlist, .nprobe = (size_t)cfg_nprobe };
    GV_RaBitQIndex *idx = (GV_RaBitQIndex *)rabitq_create((size_t)dim, &cfg, storage);
    if (!idx) return -1;

    RBQList *lists = (RBQList *)gv_calloc((size_t)nlist, sizeof(RBQList));
    float *cent = (float *)gv_alloc(cbytes);
    if (!lists || !cent || read_floats(in, cent, (size_t)(nlist * dim)) != 0 ||
        rbq_reserve_rows(idx, cnt ? (size_t)cnt : 1) != 0) goto fail;
    for (size_t i = 0; i < nlist * dim; i++) if (!isfinite(cent[i])) goto fail;
    rbq_lists_free(idx->lists, idx->nlist);
    gv_free(idx->centroids);
    idx->lists = lists;
    idx->centroids = cent;
    idx->nlist = (size_t)nlist;
    idx->trained_at = (size_t)trained_at;
    lists = NULL;
    cent = NULL;

    for (size_t i = 0; i < (size_t)cnt; i++) {
        RBQRow *r = &idx->rows[i];
        if (read_u32(in, &r->list) != 0 || read_f32(in, &r->rnorm) != 0 ||
            read_f32(in, &r->x0) != 0 || read_f32(in, &r->onorm) != 0) goto fail;
        if (r->list >= nlist || !isfinite(r->rnorm) || !isfinite(r->x0) || !isfinite(r->onorm) ||
            r->rnorm < 0.0f || !(r->x0 > 0.0f) || r->onorm < 0.0f) goto fail;
        for (size_t w = 0; w < idx->code_words; w++) {
            if (read_u64(in, &idx->codes[i * idx->code_words + w]) != 0) goto fail;
        }
    }
    if (soa_storage_load(idx->storage, in, version) != 0 || idx->storage->count < cnt) goto fail;
    for (size_t i = 0; i < (size_t)cnt; i++) {
        if (soa_storage_is_deleted(idx->storage, i) == 1) continue;
        RBQList *L = &idx->lists[idx->rows[i].list];
        if (rbq_list_reserve(L, 1) != 0) goto fail;
        L->ids[L->count++] = i;
    }
    idx->count = (size_t)cnt;
    if (rbq_append_rows(idx) != 0) goto fail;
    rbq_maybe_train(idx);
    *index_ptr = idx;
    return 0;

fail:
    gv_free(cent);
    rbq_lists_free(lists, (size_t)nlist);
    rabitq_destroy(idx);
    return -1;
}

GV_SoAStorage *rabitq_get_storage(const void *index) {
    return index ? ((const GV_RaBitQIndex *)index)->storage : NULL;
}

int rabitq_get_config(const void *index, GV_RaBitQConfig *out) {
    if (index == NULL || out == NULL) return -1;
    *out = ((const GV_RaBitQIndex *)index)->config;
    return 0;
}

int rabitq_index_storage_rows(void *index) {
    if (index == NULL) return -1;
    GV_RaBitQIndex *idx = (GV_RaBitQIndex *)index;
    if (rbq_append_rows(idx) != 0) return -1;
    rbq_maybe_train(idx);
    return 0;
}
