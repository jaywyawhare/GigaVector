#define _POSIX_C_SOURCE 200112L

#include "index/rabitq.h"
#include "index/ivf_base.h"
#include "index/ivf_parallel.h"
#include "index/rabitq_code.h"
#include "core/memory.h"
#include "core/scope.h"
#include "core/utils.h"
#include "core/heap.h"
#include "schema/vector.h"
#include "schema/metadata.h"
#include "storage/db_index_ops.h"
#include "storage/soa_storage.h"
#include "search/distance.h"

#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>

#define RABITQ_MAGIC_V1        0x52425451UL
#define RABITQ_MAGIC_V2        0x32515452UL
#define RABITQ_FORMAT          3u
#define RABITQ_TRAIN_MIN       1024
#define RABITQ_RETRAIN_GROWTH  4
#define RABITQ_MAX_AUTO_NLIST  4096
#define RABITQ_MIN_NPROBE      8
#define RABITQ_SAMPLE_PER_LIST 64
#define RABITQ_SAMPLE_MIN      16384
#define RABITQ_TRAIN_ITERS     10
#define RABITQ_ENCODE_BATCH    16384
#define RABITQ_ENCODE_TASK     256
#define RABITQ_NO_LIST         UINT32_MAX
#define RABITQ_V2_RERANK       10u

/** Rows of one coarse list; codes are packed as gv_rbq_pack leaves them. */
typedef struct {
    size_t *ids;
    GV_RbqFactor *factors;
    uint8_t *codes;
    size_t count;
    size_t cap;
} RBQList;

typedef struct {
    size_t           dim;
    size_t           bits;
    GV_RbqCodec     *codec;
    GV_SoAStorage   *storage;
    int              owns_storage;
    size_t           nlist;
    float           *centroids;
    float           *rot_centroids;
    RBQList         *lists;
    size_t           trained_at;
    uint8_t         *pack;        /**< Scratch of writers: one block of plain codes, one more code. */
    uint32_t        *row_list;    /**< List of each row, RABITQ_NO_LIST when it is in none. */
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

/** @brief List whose centroid is nearest @p v. */
static size_t rbq_assign(const GV_RaBitQIndex *idx, const float *v) {
    return idx->nlist <= 1 ? 0 : ivf_nearest_centroid(v, idx->centroids, idx->nlist, idx->dim);
}

/** @brief Encode @p v against list @p l; @p rot is scratch for bits floats. */
static void rbq_encode(const GV_RaBitQIndex *idx, const float *v, size_t l, float *rot, uint8_t *code, GV_RbqFactor *f) {
    gv_rbq_rotate(idx->codec, v, rot);
    gv_rbq_encode(idx->codec, rot, idx->rot_centroids + l * idx->bits, code, f);
}

/** @brief Make room for @p extra more rows in list @p L. */
static int rbq_list_reserve(const GV_RaBitQIndex *idx, RBQList *L, size_t extra) {
    if (extra > SIZE_MAX - L->count) return -1;
    size_t need = L->count + extra;
    if (need <= L->cap) return 0;
    size_t nc = L->cap + L->cap / 2;
    if (nc < need) nc = need;
    nc = (nc + GV_RBQ_BLOCK - 1) / GV_RBQ_BLOCK * GV_RBQ_BLOCK;
    if (nc < need || nc > SIZE_MAX / (idx->bits / 8 + sizeof(GV_RbqFactor))) return -1;
    size_t *ids = (size_t *)gv_realloc(L->ids, nc * sizeof(size_t));
    if (!ids) return -1;
    L->ids = ids;
    GV_RbqFactor *factors = (GV_RbqFactor *)gv_realloc(L->factors, nc * sizeof(GV_RbqFactor));
    if (!factors) return -1;
    L->factors = factors;
    uint8_t *codes = (uint8_t *)gv_realloc(L->codes, nc * (idx->bits / 8));
    if (!codes) return -1;
    L->codes = codes;
    L->cap = nc;
    return 0;
}

/** @brief Repack the block holding @p slot for a list of @p count rows, storing @p code there unless it is NULL. */
static void rbq_list_repack(GV_RaBitQIndex *idx, RBQList *L, size_t slot, const uint8_t *code, size_t count) {
    size_t bytes = idx->bits / 8, base = slot / GV_RBQ_BLOCK * GV_RBQ_BLOCK;
    size_t n = count - base < GV_RBQ_BLOCK ? count - base : GV_RBQ_BLOCK;
    for (size_t i = 0; i < n; i++) {
        uint8_t *to = idx->pack + i * bytes;
        if (code && base + i == slot) memcpy(to, code, bytes);
        else gv_rbq_unpack(idx->bits, L->codes, L->count, base + i, to);
    }
    gv_rbq_pack(idx->bits, idx->pack, n, L->codes + base * bytes);
}

/** @brief Append a row to list @p l, which already has room for it. */
static void rbq_list_add(GV_RaBitQIndex *idx, size_t l, size_t id, const uint8_t *code, const GV_RbqFactor *f) {
    RBQList *L = &idx->lists[l];
    L->ids[L->count] = id;
    L->factors[L->count] = *f;
    rbq_list_repack(idx, L, L->count, code, L->count + 1);
    L->count++;
    idx->row_list[id] = (uint32_t)l;
}

/** @brief Position of @p id in list @p L, or its count when it is not there. */
static size_t rbq_list_find(const RBQList *L, size_t id) {
    size_t i = 0;
    while (i < L->count && L->ids[i] != id) i++;
    return i;
}

/** @brief Remove slot @p i of list @p L by moving the last row into it. */
static void rbq_list_remove(GV_RaBitQIndex *idx, RBQList *L, size_t i) {
    if (i >= L->count) return;
    size_t last = L->count - 1;
    if (i != last) {
        uint8_t *code = idx->pack + GV_RBQ_BLOCK * (idx->bits / 8);
        gv_rbq_unpack(idx->bits, L->codes, L->count, last, code);
        rbq_list_repack(idx, L, i, code, L->count);
        L->ids[i] = L->ids[last];
        L->factors[i] = L->factors[last];
    }
    if (last % GV_RBQ_BLOCK != 0) rbq_list_repack(idx, L, last - 1, NULL, last);
    L->count = last;
}

static void rbq_lists_free(RBQList *lists, size_t nlist) {
    if (!lists) return;
    for (size_t l = 0; l < nlist; l++) {
        gv_free(lists[l].ids);
        gv_free(lists[l].factors);
        gv_free(lists[l].codes);
    }
    gv_free(lists);
}

/** @brief Grow the row map to hold @p need rows. */
static int rbq_reserve_rows(GV_RaBitQIndex *idx, size_t need) {
    if (need <= idx->cap) return 0;
    size_t nc = idx->cap + idx->cap / 2 + 256;
    if (nc < need) nc = need;
    if (nc > SIZE_MAX / sizeof(uint32_t)) return -1;
    uint32_t *map = (uint32_t *)gv_realloc(idx->row_list, nc * sizeof(uint32_t));
    if (!map) return -1;
    for (size_t i = idx->cap; i < nc; i++) map[i] = RABITQ_NO_LIST;
    idx->row_list = map;
    idx->cap = nc;
    return 0;
}

/** @brief Take ownership of @p centroids and use them with empty lists; the index is unchanged on failure. */
static int rbq_set_centroids(GV_RaBitQIndex *idx, float *centroids, size_t nlist) {
    size_t bytes;
    float *rot = ivf_mul3_size(nlist, idx->bits, sizeof(float), &bytes) == 0 ? (float *)gv_alloc(bytes) : NULL;
    RBQList *lists = (RBQList *)gv_calloc(nlist, sizeof(RBQList));
    if (!centroids || !rot || !lists) {
        gv_free(rot);
        gv_free(lists);
        return -1;
    }
    for (size_t l = 0; l < nlist; l++) gv_rbq_rotate(idx->codec, centroids + l * idx->dim, rot + l * idx->bits);
    rbq_lists_free(idx->lists, idx->nlist);
    gv_free(idx->centroids);
    gv_free(idx->rot_centroids);
    idx->centroids = centroids;
    idx->rot_centroids = rot;
    idx->lists = lists;
    idx->nlist = nlist;
    return 0;
}

typedef struct {
    const GV_RaBitQIndex *idx;
    size_t first;
    size_t n;
    uint8_t *codes;
    GV_RbqFactor *factors;
    uint32_t *lists;
    int failed;
} RBQEncodeJob;

/** @brief Assign and encode one block of storage rows; deleted rows get no list. */
static void rbq_encode_task(void *ctx, size_t t) {
    RBQEncodeJob *j = (RBQEncodeJob *)ctx;
    const GV_RaBitQIndex *idx = j->idx;
    size_t end = (t + 1) * RABITQ_ENCODE_TASK < j->n ? (t + 1) * RABITQ_ENCODE_TASK : j->n;
    float *rot = (float *)gv_alloc(idx->bits * sizeof(float));
    for (size_t i = t * RABITQ_ENCODE_TASK; i < end; i++) {
        const float *v = soa_storage_get_data(idx->storage, j->first + i);
        if (!rot || !v) {
            __atomic_store_n(&j->failed, 1, __ATOMIC_RELAXED);
            break;
        }
        j->lists[i] = RABITQ_NO_LIST;
        if (soa_storage_is_deleted(idx->storage, j->first + i) == 1) continue;
        size_t l = rbq_assign(idx, v);
        rbq_encode(idx, v, l, rot, j->codes + i * (idx->bits / 8), &j->factors[i]);
        j->lists[i] = (uint32_t)l;
    }
    gv_free(rot);
}

/** @brief Encode storage rows [idx->count, storage->count) and append them to their lists. */
static int rbq_append_rows(GV_RaBitQIndex *idx) {
    size_t n = idx->storage->count, bytes = idx->bits / 8;
    if (n <= idx->count) return 0;
    if (rbq_reserve_rows(idx, n) != 0) return -1;
    size_t batch = n - idx->count < RABITQ_ENCODE_BATCH ? n - idx->count : RABITQ_ENCODE_BATCH;
    RBQEncodeJob job = { .idx = idx,
                         .codes = (uint8_t *)gv_alloc(batch * bytes),
                         .factors = (GV_RbqFactor *)gv_alloc(batch * sizeof(GV_RbqFactor)),
                         .lists = (uint32_t *)gv_alloc(batch * sizeof(uint32_t)) };
    int rc = job.codes && job.factors && job.lists ? 0 : -1;
    while (rc == 0 && idx->count < n) {
        job.first = idx->count;
        job.n = n - idx->count < batch ? n - idx->count : batch;
        gv_search_pool_run((job.n + RABITQ_ENCODE_TASK - 1) / RABITQ_ENCODE_TASK, rbq_encode_task, &job);
        if (job.failed) rc = -1;
        for (size_t i = 0; i < job.n && rc == 0; i++) {
            if (job.lists[i] != RABITQ_NO_LIST) {
                if (rbq_list_reserve(idx, &idx->lists[job.lists[i]], 1) != 0) {
                    rc = -1;
                    break;
                }
                rbq_list_add(idx, job.lists[i], job.first + i, job.codes + i * bytes, &job.factors[i]);
            } else {
                idx->row_list[job.first + i] = RABITQ_NO_LIST;
            }
            idx->count = job.first + i + 1;
        }
    }
    gv_free(job.codes);
    gv_free(job.factors);
    gv_free(job.lists);
    return rc;
}

/** @brief Train @p nlist centroids on the live rows and re-encode every row; state is unchanged on failure. */
static int rbq_train(GV_RaBitQIndex *idx, size_t nlist) {
    size_t n = idx->count, dim = idx->dim, live = 0, cbytes;
    for (size_t i = 0; i < n; i++) live += soa_storage_is_deleted(idx->storage, i) != 1;
    if (nlist < 2 || live < nlist) return -1;
    size_t ns = nlist * RABITQ_SAMPLE_PER_LIST;
    if (ns < RABITQ_SAMPLE_MIN) ns = RABITQ_SAMPLE_MIN;
    if (ns > live) ns = live;
    if (ivf_mul3_size(nlist, dim, sizeof(float), &cbytes) != 0) return -1;

    float *sample = (float *)gv_alloc(ns * dim * sizeof(float));
    float *cent = (float *)gv_alloc(cbytes);
    size_t taken = 0, seen = 0;
    for (size_t i = 0; sample && i < n && taken < ns; i++) {
        if (soa_storage_is_deleted(idx->storage, i) == 1) continue;
        if ((seen++ * ns) / live < taken) continue;
        memcpy(sample + taken * dim, soa_storage_get_data(idx->storage, i), dim * sizeof(float));
        taken++;
    }
    int rc = sample && cent && taken >= nlist
                 ? ivf_train_centroids_parallel(sample, taken, dim, nlist, RABITQ_TRAIN_ITERS, cent) : -1;
    gv_free(sample);

    GV_RaBitQIndex next = *idx;
    next.centroids = NULL;
    next.rot_centroids = NULL;
    next.lists = NULL;
    next.row_list = NULL;
    next.nlist = next.count = next.cap = 0;
    if (rc == 0) rc = rbq_set_centroids(&next, cent, nlist);
    if (rc == 0) cent = NULL;
    if (rc == 0) rc = rbq_append_rows(&next);
    gv_free(cent);
    GV_RaBitQIndex *drop = rc == 0 ? idx : &next;
    rbq_lists_free(drop->lists, drop->nlist);
    gv_free(drop->centroids);
    gv_free(drop->rot_centroids);
    gv_free(drop->row_list);
    if (rc == 0) {
        next.trained_at = n;
        *idx = next;
    }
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

    idx->dim = dimension;
    if (config) {
        idx->config = *config;
    } else {
        idx->config.seed = 42;
    }
    idx->codec = gv_rbq_codec_create(dimension, idx->config.seed);
    float *zero = (float *)gv_calloc(dimension, sizeof(float));
    if (idx->codec) {
        idx->bits = gv_rbq_bits(idx->codec);
        idx->pack = (uint8_t *)gv_alloc((GV_RBQ_BLOCK + 1) * (idx->bits / 8));
    }
    if (!zero || !idx->pack || rbq_set_centroids(idx, zero, 1) != 0) {
        gv_free(zero);
        rabitq_destroy(idx);
        return NULL;
    }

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
    if (rbq_list_reserve(idx, &idx->lists[l], 1) != 0) return -1;
    uint8_t *buf = (uint8_t *)gv_alloc(idx->bits * sizeof(float) + idx->bits / 8);
    if (!buf) return -1;
    GV_RbqFactor f;
    uint8_t *code = buf + idx->bits * sizeof(float);
    rbq_encode(idx, vector->data, l, (float *)(void *)buf, code, &f);

    size_t vi = soa_storage_add(idx->storage, vector->data, vector->metadata);
    if (vi == (size_t)-1) { gv_free(buf); return -1; }
    vector->metadata = NULL;
    rbq_list_add(idx, l, vi, code, &f);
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

/** @brief Rank key under @p metric of a squared L2 distance @p l2 to a vector of norm @p onorm. */
static float rbq_metric_key(GV_DistanceType metric, float l2, float onorm, float qnorm) {
    float ip = 0.5f * (onorm * onorm + qnorm * qnorm - l2);
    switch (metric) {
        case GV_DISTANCE_DOT_PRODUCT: return -ip;
        case GV_DISTANCE_COSINE: return (onorm > 0.0f && qnorm > 0.0f) ? 1.0f - ip / (onorm * qnorm) : 1.0f;
        default: return l2;
    }
}

/** A row that may belong to the result, by lower bound and estimate of its rank key. */
typedef struct { float low; float est; size_t id; } RBQPick;

/** State of one search: candidates by lower bound, and the k smallest upper bounds that prune them. */
typedef struct {
    RBQPick *cand;
    size_t n;
    size_t cap;
    RBQCandidate *high;
    size_t nhigh;
    size_t k;
    int bounded;
} RBQPicker;

/** @brief Keep @p id when its lower bound can still reach the k nearest; -1 on OOM. */
static int rbq_pick(RBQPicker *p, size_t id, float low, float est, float high) {
    if (p->bounded && p->nhigh == p->k && low > p->high[0].dist) return 0;
    if (p->n == p->cap) {
        size_t cap = p->cap ? p->cap * 2 : 1024;
        RBQPick *t = (RBQPick *)gv_realloc(p->cand, cap * sizeof(*t));
        if (!t) return -1;
        p->cand = t;
        p->cap = cap;
    }
    p->cand[p->n++] = (RBQPick){ isnan(low) ? -INFINITY : low, isnan(est) ? -INFINITY : est, id };
    if (isfinite(high)) rbq_heap_push(p->high, &p->nhigh, p->k, (RBQCandidate){ high, id });
    return 0;
}

static int rbq_cand_cmp(const void *a, const void *b) {
    float x = ((const RBQCandidate *)a)->dist, y = ((const RBQCandidate *)b)->dist;
    return (x > y) - (x < y);
}

static int rbq_pick_low_cmp(const void *a, const void *b) {
    float x = ((const RBQPick *)a)->low, y = ((const RBQPick *)b)->low;
    return (x > y) - (x < y);
}

static int rbq_pick_est_cmp(const void *a, const void *b) {
    float x = ((const RBQPick *)a)->est, y = ((const RBQPick *)b)->est;
    return (x > y) - (x < y);
}

/** Rows a search may return: a key == value pair, or a bit per allowed row. */
typedef struct {
    const char *key;
    const char *value;
    uint64_t *bits;
    int active;
} RBQFilter;

/** @brief Build a filter over @p n rows; 0 or -1 on OOM. */
static int rbq_filter_init(RBQFilter *f, size_t n, const char *key, const char *value, const GV_IdBitmap *allow) {
    *f = (RBQFilter){ .key = key, .value = value, .active = (key && value) || allow };
    if (!allow) return 0;
    f->bits = (uint64_t *)gv_calloc(n / 64 + 1, sizeof(uint64_t));
    if (!f->bits) return -1;
    gv_id_bitmap_to_bits(allow, f->bits, n);
    return 0;
}

/** @brief 1 when live row @p id passes @p f. */
static int rbq_filter_pass(const RBQFilter *f, const GV_SoAStorage *rows, size_t id) {
    if (f->bits && !(f->bits[id >> 6] >> (id & 63) & 1)) return 0;
    if (soa_storage_is_deleted(rows, id) == 1) return 0;
    return !(f->key && f->value) || metadata_match(soa_storage_get_metadata(rows, id), f->key, f->value);
}

/** @brief Body of rabitq_search and rabitq_search_allowed. */
static int rbq_knn(void *index, const GV_Vector *query, size_t k, GV_SearchResult *results,
                   GV_DistanceType distance_type, const char *filter_key, const char *filter_value,
                   const GV_IdBitmap *allow) {
    if (!index || !query || !query->data || !results) return -1;
    GV_RaBitQIndex *idx = (GV_RaBitQIndex *)index;
    if (query->dimension != idx->dim || (unsigned)distance_type > GV_DISTANCE_JACCARD) return -1;
    if (k == 0) return 0;

    size_t n = idx->storage->count < idx->count ? idx->storage->count : idx->count;
    if (n == 0) return 0;
    if (k > n) k = n;

    size_t max_rerank = SIZE_MAX;
    if (idx->config.rerank_factor && __builtin_mul_overflow(idx->config.rerank_factor, k, &max_rerank)) max_rerank = SIZE_MAX;

    size_t nlist = idx->nlist;
    size_t nprobe = gv_search_override_nprobe();
    if (nprobe == 0) nprobe = idx->config.nprobe;
    if (nprobe == 0) {
        nprobe = nlist / 8;
        if (nprobe < RABITQ_MIN_NPROBE) nprobe = RABITQ_MIN_NPROBE;
    }
    if (nprobe > nlist) nprobe = nlist;

    size_t dim = idx->dim, longest = 0;
    for (size_t l = 0; l < nlist; l++) if (idx->lists[l].count > longest) longest = idx->lists[l].count;
    int bounded = distance_type == GV_DISTANCE_EUCLIDEAN || distance_type == GV_DISTANCE_DOT_PRODUCT ||
                  distance_type == GV_DISTANCE_COSINE;
    size_t *order = (size_t *)gv_alloc(nlist * sizeof(size_t));
    float *scratch = (float *)gv_alloc((idx->bits + 2 * longest) * sizeof(float));
    RBQCandidate *top = (RBQCandidate *)gv_alloc(k * sizeof(RBQCandidate));
    RBQPicker pick = { .bounded = bounded, .high = (RBQCandidate *)gv_alloc(k * sizeof(RBQCandidate)), .k = k };
    GV_RbqQuery rq = { 0 };
    int found = -1;
    RBQFilter filter = { 0 };
    GV_IVFIdle idle = { 0 };
    if (rbq_filter_init(&filter, n, filter_key, filter_value, allow) != 0) goto out;
    if (!order || !scratch || !top || !pick.high || gv_rbq_query_init(&rq, idx->codec) != 0) goto out;

    float *rot = scratch, *est = scratch + idx->bits, *low = est + longest;
    gv_rbq_rotate(idx->codec, query->data, rot);
    size_t nord = 1;
    order[0] = 0;
    if (nlist > 1) nord = ivf_select_probes(query->data, idx->centroids, nlist, dim, nlist, order);
    if (nord == 0) goto out;

    float q2 = 0.0f;
    for (size_t j = 0; j < dim; j++) q2 += query->data[j] * query->data[j];
    float qnorm = sqrtf(q2);

    for (size_t li = 0; li < nord; li++) {
        int done = ivf_idle(&idle, GV_IVF_IDLE_LISTS) || !filter.active;
        if (li >= nprobe && pick.n >= k && done) break;
        const RBQList *L = &idx->lists[order[li]];
        if (L->count == 0) continue;
        gv_rbq_query_center(&rq, idx->codec, rot, idx->rot_centroids + order[li] * idx->bits);
        gv_rbq_scan(&rq, idx->bits, L->codes, L->factors, L->count, est, low);
        gv_search_work_add(0, L->count);
        for (size_t t = 0; t < L->count; t++) {
            size_t id = L->ids[t];
            float lo = rbq_metric_key(distance_type, low[t], L->factors[t].norm, qnorm);
            float hi = rbq_metric_key(distance_type, 2.0f * est[t] - low[t], L->factors[t].norm, qnorm);
            if (!bounded) {
                lo = est[t];
                hi = est[t];
            }
            if (id >= n) continue;
            unsigned pass = filter.bits ? (unsigned)(filter.bits[id >> 6] >> (id & 63) & 1) : 1u;
            idle.rows += pass;
            if (!pass | (bounded && pick.nhigh == k && lo > pick.high[0].dist)) continue;
            if (!rbq_filter_pass(&filter, idx->storage, id)) continue;
            if (pick.nhigh < k || 0.5f * (lo + hi) < pick.high[0].dist) idle.improved = 1;
            if (rbq_pick(&pick, id, lo, 0.5f * (lo + hi), hi) != 0) goto out;
        }
    }

    if (pick.n > max_rerank) {
        qsort(pick.cand, pick.n, sizeof(*pick.cand), rbq_pick_est_cmp);
        pick.n = max_rerank;
    }
    if (pick.n > 1) qsort(pick.cand, pick.n, sizeof(*pick.cand), rbq_pick_low_cmp);
    size_t top_sz = 0, reranked = 0;
    for (size_t i = 0; i < pick.n; i++, reranked++) {
        if (bounded && top_sz == k) {
            float worst = distance_type == GV_DISTANCE_EUCLIDEAN ? top[0].dist * top[0].dist : top[0].dist;
            if (pick.cand[i].low > worst) break;
        }
        size_t vi = pick.cand[i].id;
        float dist = gv_distance_raw(query->data, soa_storage_get_data(idx->storage, vi), dim, distance_type);
        if (!isnan(dist)) rbq_heap_push(top, &top_sz, k, (RBQCandidate){ dist, vi });
    }
    gv_search_work_add(reranked, 0);
    qsort(top, top_sz, sizeof(*top), rbq_cand_cmp);
    for (size_t i = 0; i < top_sz; i++) fill_result(idx, top[i].idx, top[i].dist, &results[i]);
    found = (int)top_sz;

out:
    gv_rbq_query_free(&rq);
    gv_free(filter.bits);
    gv_free(order);
    gv_free(scratch);
    gv_free(top);
    gv_free(pick.high);
    gv_free(pick.cand);
    return found;
}

int rabitq_search(void *index, const GV_Vector *query, size_t k,
                  GV_SearchResult *results, GV_DistanceType distance_type,
                  const char *filter_key, const char *filter_value) {
    return rbq_knn(index, query, k, results, distance_type, filter_key, filter_value, NULL);
}

int rabitq_search_allowed(void *index, const GV_Vector *query, size_t k, GV_SearchResult *results,
                          GV_DistanceType distance_type, const GV_IdBitmap *allow) {
    return rbq_knn(index, query, k, results, distance_type, NULL, NULL, allow);
}

/** @brief Exact range scan keeping the @p max_results nearest rows. */
static int rbq_range(void *index, const GV_Vector *query, float radius, GV_SearchResult *results,
                     size_t max_results, GV_DistanceType distance_type,
                     const char *filter_key, const char *filter_value, const GV_IdBitmap *allow) {
    if (!index || !query || !query->data || !results || isnan(radius) ||
        (radius < 0.0f && distance_type != GV_DISTANCE_DOT_PRODUCT)) return -1;
    GV_RaBitQIndex *idx = (GV_RaBitQIndex *)index;
    if (query->dimension != idx->dim || (unsigned)distance_type > GV_DISTANCE_JACCARD) return -1;
    if (max_results == 0) return 0;

    size_t n = idx->storage->count, found = 0, scored = 0;
    if (n == 0) return 0;
    if (max_results > n) max_results = n;
    RBQFilter filter;
    RBQCandidate *top = (RBQCandidate *)gv_alloc(max_results * sizeof(RBQCandidate));
    if (rbq_filter_init(&filter, n, filter_key, filter_value, allow) != 0 || !top) {
        gv_free(top);
        gv_free(filter.bits);
        return -1;
    }
    for (size_t i = 0; i < n; i++) {
        if (!rbq_filter_pass(&filter, idx->storage, i)) continue;
        float d = gv_distance_raw(query->data, soa_storage_get_data(idx->storage, i), idx->dim, distance_type);
        scored++;
        if (d <= radius) rbq_heap_push(top, &found, max_results, (RBQCandidate){ d, i });
    }
    gv_search_work_add(scored, 0);
    qsort(top, found, sizeof(*top), rbq_cand_cmp);
    for (size_t i = 0; i < found; i++) fill_result(idx, top[i].idx, top[i].dist, &results[i]);
    gv_free(top);
    gv_free(filter.bits);
    return (int)found;
}

int rabitq_range_search(void *index, const GV_Vector *query, float radius,
                        GV_SearchResult *results, size_t max_results,
                        GV_DistanceType distance_type,
                        const char *filter_key, const char *filter_value) {
    return rbq_range(index, query, radius, results, max_results, distance_type, filter_key, filter_value, NULL);
}

int rabitq_range_search_allowed(void *index, const GV_Vector *query, float radius, GV_SearchResult *results,
                                size_t max_results, GV_DistanceType distance_type, const GV_IdBitmap *allow) {
    return rbq_range(index, query, radius, results, max_results, distance_type, NULL, NULL, allow);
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

    uint32_t old_l = idx->row_list[vector_index];
    size_t l = rbq_assign(idx, new_data);
    if (rbq_list_reserve(idx, &idx->lists[l], 1) != 0) return -1;
    uint8_t *buf = (uint8_t *)gv_alloc(idx->bits * sizeof(float) + idx->bits / 8);
    if (!buf) return -1;
    GV_RbqFactor f;
    uint8_t *code = buf + idx->bits * sizeof(float);
    rbq_encode(idx, new_data, l, (float *)(void *)buf, code, &f);
    int rc = soa_storage_update_data(idx->storage, vector_index, new_data);
    if (rc == 0) {
        if (old_l != RABITQ_NO_LIST) {
            RBQList *old = &idx->lists[old_l];
            rbq_list_remove(idx, old, rbq_list_find(old, vector_index));
        }
        rbq_list_add(idx, l, vector_index, code, &f);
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
    gv_rbq_codec_destroy(idx->codec);
    gv_free(idx->pack);
    gv_free(idx->centroids);
    gv_free(idx->rot_centroids);
    rbq_lists_free(idx->lists, idx->nlist);
    gv_free(idx->row_list);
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
    for (size_t l = 0; l < idx->nlist; l++) {
        const RBQList *L = &idx->lists[l];
        size_t cb = gv_rbq_codes_size(idx->bits, L->count);
        if (write_u64(out, (uint64_t)L->count) != 0) return -1;
        for (size_t i = 0; i < L->count; i++) if (write_u64(out, (uint64_t)L->ids[i]) != 0) return -1;
        if (write_floats(out, (const float *)(const void *)L->factors, L->count * 4) != 0 ||
            (cb > 0 && fwrite(L->codes, 1, cb, out) != cb)) return -1;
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

/** @brief Read list @p l, refusing ids that are out of range or already in a list. */
static int rbq_load_list(GV_RaBitQIndex *idx, FILE *in, size_t l, size_t rows) {
    RBQList *L = &idx->lists[l];
    uint64_t n, id;
    size_t bytes;
    if (read_u64(in, &n) != 0 || n > rows || ivf_mul_size((size_t)n, 8 + sizeof(GV_RbqFactor), &bytes) != 0 ||
        !ivf_load_sizes_plausible(in, 0, bytes + gv_rbq_codes_size(idx->bits, (size_t)n), 1) ||
        rbq_list_reserve(idx, L, (size_t)n) != 0) return -1;
    for (size_t i = 0; i < (size_t)n; i++) {
        if (read_u64(in, &id) != 0 || id >= rows || idx->row_list[id] != RABITQ_NO_LIST) return -1;
        idx->row_list[id] = (uint32_t)l;
        L->ids[i] = (size_t)id;
    }
    size_t cb = gv_rbq_codes_size(idx->bits, (size_t)n);
    if (read_floats(in, (float *)(void *)L->factors, (size_t)n * 4) != 0 ||
        (cb > 0 && fread(L->codes, 1, cb, in) != cb)) return -1;
    for (size_t i = 0; i < (size_t)n; i++) {
        const GV_RbqFactor *f = &L->factors[i];
        if (!isfinite(f->add) || !isfinite(f->rescale) || !isfinite(f->err) || !isfinite(f->norm)) return -1;
    }
    L->count = (size_t)n;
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
    if (read_u32(in, &format) != 0 || format < 2u || format > RABITQ_FORMAT) return -1;
    if (read_u64(in, &dim) != 0 || read_u64(in, &seed) != 0 || read_u64(in, &rf) != 0 ||
        read_u64(in, &cfg_nlist) != 0 || read_u64(in, &cfg_nprobe) != 0 || read_u64(in, &cnt) != 0 ||
        read_u64(in, &nlist) != 0 || read_u64(in, &trained_at) != 0) return -1;
    if (dim == 0 || dim > SIZE_MAX / 2 / sizeof(float) || (dimension != 0 && (size_t)dim != dimension)) return -1;
    if (rf > 1024 || nlist == 0 || nlist > UINT32_MAX || cfg_nlist > UINT32_MAX || cfg_nprobe > UINT32_MAX ||
        cnt > 100000000u || trained_at > cnt || (nlist == 1) != (trained_at == 0)) return -1;
    size_t cw = next_pow2_ge64((size_t)dim) / 64;
    size_t cbytes, rbytes;
    if (ivf_mul3_size((size_t)nlist, (size_t)dim, sizeof(float), &cbytes) != 0 ||
        ivf_mul_size((size_t)cnt, format == 2u ? 16 + cw * sizeof(uint64_t) : 0, &rbytes) != 0 || cbytes > SIZE_MAX - rbytes ||
        !ivf_load_sizes_plausible(in, 0, cbytes + rbytes, 1)) return -1;

    if (format == 2u && rf == RABITQ_V2_RERANK) rf = 0;
    GV_RaBitQConfig cfg = { .seed = seed, .rerank_factor = (size_t)rf,
                            .nlist = (size_t)cfg_nlist, .nprobe = (size_t)cfg_nprobe };
    GV_RaBitQIndex *idx = (GV_RaBitQIndex *)rabitq_create((size_t)dim, &cfg, storage);
    if (!idx) return -1;

    float *cent = (float *)gv_alloc(cbytes);
    int ok = cent && read_floats(in, cent, (size_t)(nlist * dim)) == 0;
    for (size_t i = 0; ok && i < nlist * dim; i++) ok = isfinite(cent[i]);
    if (!ok || rbq_set_centroids(idx, cent, (size_t)nlist) != 0) {
        gv_free(cent);
        rabitq_destroy(idx);
        return -1;
    }
    idx->trained_at = (size_t)trained_at;
    if (format == 2u) {
        ok = rbq_skip(in, (uint64_t)rbytes) == 0 && soa_storage_load(idx->storage, in, version) == 0 &&
             idx->storage->count >= cnt;
    } else {
        ok = rbq_reserve_rows(idx, cnt ? (size_t)cnt : 1) == 0;
        for (size_t l = 0; ok && l < nlist; l++) ok = rbq_load_list(idx, in, l, (size_t)cnt) == 0;
        if (ok) idx->count = (size_t)cnt;
        ok = ok && soa_storage_load(idx->storage, in, version) == 0 && idx->storage->count >= cnt;
    }
    if (!ok || rbq_append_rows(idx) != 0) {
        rabitq_destroy(idx);
        return -1;
    }
    rbq_maybe_train(idx);
    *index_ptr = idx;
    return 0;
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
