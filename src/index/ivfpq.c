#include <float.h>
#include "core/memory.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include "core/compat.h"

#include "index/ivfpq.h"
#include "index/ivf_base.h"
#include "index/opq.h"
#include "search/distance.h"
#include "core/scope.h"
#include "schema/vector.h"
#include "schema/metadata.h"
#include "core/heap.h"
#include "core/utils.h"

#define GV_IVFPQ_FILE_MAGIC   0x3251505649564700ULL
#define GV_IVFPQ_FILE_FORMAT  3u

struct GV_IVFPQEntry;
typedef struct {
    float dist;
    struct GV_IVFPQEntry *entry;
} GV_IVFPQHeapItem;

GV_HEAP_DEFINE(ivfpq_heap, GV_IVFPQHeapItem)

typedef struct GV_IVFPQEntry {
    uint8_t *codes;
    GV_Vector *vector;
    GV_ScalarQuantVector *scalar_quant;
    int deleted;
    size_t vector_index;
} GV_IVFPQEntry;

typedef struct {
    GV_IVFPQEntry *entries;
    uint8_t *codes_soa;
    size_t count;
    size_t capacity;
} GV_IVFPQList;

typedef struct {
    size_t dimension;
    size_t nlist;
    size_t m;
    size_t subdim;
    uint8_t nbits;
    size_t codebook_size;
    size_t nprobe;
    size_t train_iters;
    int trained;
    size_t default_rerank;
    int use_cosine;
    int use_scalar_quant;
    GV_ScalarQuantConfig scalar_quant_config;
    GV_ScalarQuantVector *scalar_quant_template;
    float oversampling_factor;
    float *coarse;
    float *pq;
    int use_opq;
    GV_OPQ *opq;
    GV_IVFPQList *lists;
    pthread_rwlock_t rwlock;
    pthread_mutex_t *list_mutex;
    size_t count;
    GV_IVFLocMap loc;
} GV_IVFPQIndex;

/** Rotate @p residual in place by the OPQ matrix; returns -1 on OOM, 0 otherwise. */
static int ivfpq_opq_rotate(const GV_IVFPQIndex *idx, float *residual) {
    if (!idx->opq) return 0;
    float *scratch = (float *)gv_alloc(idx->dimension * sizeof(float));
    if (!scratch) return -1;
    opq_rotate(idx->opq, residual, scratch);
    memcpy(residual, scratch, idx->dimension * sizeof(float));
    gv_free(scratch);
    return 0;
}

/** Quantize @p data into @p sqv->quantized using its min/max ranges. */
static void ivfpq_sq_fill(const GV_IVFPQIndex *idx, GV_ScalarQuantVector *sqv, const float *data) {
    memset(sqv->quantized, 0, sqv->bytes_per_vector);
    size_t max_quant = (1ULL << sqv->bits) - 1;
    for (size_t i = 0; i < idx->dimension; ++i) {
        float min_val = sqv->per_dimension ? sqv->min_vals[i] : sqv->min_vals[0];
        float max_val = sqv->per_dimension ? sqv->max_vals[i] : sqv->max_vals[0];
        float range = max_val - min_val;
        if (range <= 0.0f) continue;
        float normalized = (data[i] - min_val) / range;
        normalized = (normalized < 0.0f) ? 0.0f : (normalized > 1.0f) ? 1.0f : normalized;
        size_t q = (size_t)(normalized * max_quant + 0.5f);
        if (q > max_quant) q = max_quant;
        if (sqv->bits == 4) {
            sqv->quantized[i / 2] |= (uint8_t)(q << (4 - (i % 2) * 4));
        } else if (sqv->bits == 8) {
            sqv->quantized[i] = (uint8_t)q;
        } else if (sqv->bits == 16) {
            ((uint16_t *)sqv->quantized)[i] = (uint16_t)q;
        }
    }
}

/** Allocate a scalar-quantized copy of @p data from the trained template; NULL on OOM. */
static GV_ScalarQuantVector *ivfpq_sq_make(const GV_IVFPQIndex *idx, const float *data) {
    const GV_ScalarQuantVector *tmpl = idx->scalar_quant_template;
    if (!tmpl) return NULL;
    GV_ScalarQuantVector *sqv = (GV_ScalarQuantVector *)gv_calloc(1, sizeof(GV_ScalarQuantVector));
    if (!sqv) return NULL;
    sqv->dimension = idx->dimension;
    sqv->bits = idx->scalar_quant_config.bits;
    sqv->per_dimension = idx->scalar_quant_config.per_dimension;
    sqv->bytes_per_vector = tmpl->bytes_per_vector;
    size_t nvals = sqv->per_dimension ? idx->dimension : 1;
    sqv->min_vals = (float *)gv_alloc(nvals * sizeof(float));
    sqv->max_vals = (float *)gv_alloc(nvals * sizeof(float));
    sqv->quantized = (uint8_t *)gv_alloc(sqv->bytes_per_vector ? sqv->bytes_per_vector : 1);
    if (!sqv->min_vals || !sqv->max_vals || !sqv->quantized) {
        scalar_quant_vector_destroy(sqv);
        return NULL;
    }
    memcpy(sqv->min_vals, tmpl->min_vals, nvals * sizeof(float));
    memcpy(sqv->max_vals, tmpl->max_vals, nvals * sizeof(float));
    ivfpq_sq_fill(idx, sqv, data);
    return sqv;
}

void *gv_ivfpq_create(size_t dimension, const GV_IVFPQConfig *config) {
    if (dimension == 0) return NULL;
    GV_IVFPQIndex *idx = (GV_IVFPQIndex *)gv_calloc(1, sizeof(GV_IVFPQIndex));
    if (!idx) return NULL;
    idx->dimension = dimension;
    size_t def_m = (dimension >= 64) ? 8 : (dimension >= 32 ? 4 : 2);
    idx->nlist = (config && config->nlist) ? config->nlist : 64;
    idx->m = (config && config->m) ? config->m : def_m;
    idx->nbits = (config && config->nbits) ? config->nbits : 8;
    idx->nprobe = config ? config->nprobe : 0;
    idx->train_iters = (config && config->train_iters) ? config->train_iters : 25;
    idx->default_rerank = (config && config->default_rerank) ? config->default_rerank : 200;
    idx->use_cosine = (config ? config->use_cosine : 0);
    idx->use_scalar_quant = (config && config->use_scalar_quant) ? 1 : 0;
    idx->oversampling_factor = (config && config->oversampling_factor > 0.0f) ? config->oversampling_factor : 3.0f;
    idx->use_opq = (config && config->use_opq && !idx->use_cosine && !idx->use_scalar_quant) ? 1 : 0;
    if (idx->use_scalar_quant && config) {
        idx->scalar_quant_config = config->scalar_quant_config;
    }
    if (idx->m == 0 || idx->dimension % idx->m != 0) {
        gv_free(idx);
        return NULL;
    }
    idx->subdim = idx->dimension / idx->m;
    if (idx->nbits == 0 || idx->nbits > 8) {
        gv_free(idx);
        return NULL;
    }
    idx->codebook_size = 1u << idx->nbits;
    idx->nprobe = ivf_resolve_nprobe(idx->nprobe, idx->nlist);
    size_t coarse_bytes, pq_bytes;
    if (ivf_mul3_size(idx->nlist, idx->dimension, sizeof(float), &coarse_bytes) != 0 ||
        ivf_mul3_size(idx->m * idx->codebook_size, idx->subdim, sizeof(float), &pq_bytes) != 0) {
        gv_free(idx);
        return NULL;
    }
    idx->coarse = (float *)gv_alloc(coarse_bytes);
    idx->pq = (float *)gv_alloc(pq_bytes);
    idx->lists = (GV_IVFPQList *)gv_calloc(idx->nlist, sizeof(GV_IVFPQList));
    idx->list_mutex = (pthread_mutex_t *)gv_calloc(idx->nlist, sizeof(pthread_mutex_t));
    if (!idx->coarse || !idx->pq || !idx->lists || !idx->list_mutex) {
        gv_free(idx->coarse);
        gv_free(idx->pq);
        gv_free(idx->lists);
        gv_free(idx->list_mutex);
        gv_free(idx);
        return NULL;
    }
    pthread_rwlock_init(&idx->rwlock, NULL);
    for (size_t i = 0; i < idx->nlist; ++i) {
        pthread_mutex_init(&idx->list_mutex[i], NULL);
    }
    return idx;
}

/** Trained parameters swapped in as a unit so a failed (re)train leaves the index untouched. */
typedef struct {
    float *coarse;
    float *pq;
    GV_OPQ *opq;
    GV_ScalarQuantVector *sq;
} GV_IVFPQParams;

/** @brief Exchange the index's trained parameters with @p p. */
static void ivfpq_swap_params(GV_IVFPQIndex *idx, GV_IVFPQParams *p) {
    float *c = idx->coarse; idx->coarse = p->coarse; p->coarse = c;
    float *q = idx->pq; idx->pq = p->pq; p->pq = q;
    GV_OPQ *o = idx->opq; idx->opq = p->opq; p->opq = o;
    GV_ScalarQuantVector *t = idx->scalar_quant_template;
    idx->scalar_quant_template = p->sq;
    p->sq = t;
}

/** @brief Free parameters held in @p p. */
static void ivfpq_params_free(GV_IVFPQParams *p) {
    gv_free(p->coarse);
    gv_free(p->pq);
    opq_free(p->opq);
    if (p->sq) scalar_quant_vector_destroy(p->sq);
    memset(p, 0, sizeof(*p));
}

/** @brief Train coarse centroids, OPQ, PQ codebooks and the SQ template into @p p. */
static int ivfpq_train_params(const GV_IVFPQIndex *idx, const float *data, size_t count, GV_IVFPQParams *p) {
    const size_t dim = idx->dimension;
    memset(p, 0, sizeof(*p));
    float *train_buf = ivf_prepare_training_buffer(data, count, dim, idx->use_cosine);
    p->coarse = (float *)gv_alloc(idx->nlist * dim * sizeof(float));
    p->pq = (float *)gv_alloc(idx->m * idx->codebook_size * idx->subdim * sizeof(float));
    int rc = (train_buf && p->coarse && p->pq) ? 0 : -1;
    if (rc == 0) rc = ivf_train_centroids(train_buf, count, dim, idx->nlist, idx->train_iters, p->coarse);
    if (rc == 0 && idx->use_scalar_quant) {
        GV_ScalarQuantConfig sq_cfg = idx->scalar_quant_config;
        p->sq = scalar_quantize_train(train_buf, count, dim, &sq_cfg);
        if (!p->sq) rc = -1;
    }
    if (rc == 0) {
        for (size_t i = 0; i < count; ++i) {
            float *v = train_buf + i * dim;
            const float *centroid = p->coarse + ivf_nearest_centroid(v, p->coarse, idx->nlist, dim) * dim;
            for (size_t j = 0; j < dim; ++j) v[j] -= centroid[j];
        }
    }
    if (rc == 0 && idx->use_opq) {
        p->opq = opq_train(dim, idx->m, train_buf, count);
        float *scratch = p->opq ? (float *)gv_alloc(dim * sizeof(float)) : NULL;
        if (p->opq && !scratch) rc = -1;
        for (size_t i = 0; rc == 0 && p->opq && i < count; ++i) {
            opq_rotate(p->opq, train_buf + i * dim, scratch);
            memcpy(train_buf + i * dim, scratch, dim * sizeof(float));
        }
        gv_free(scratch);
    }
    if (rc == 0) rc = ivf_train_codebooks(train_buf, count, dim, idx->m, idx->codebook_size, idx->train_iters, p->pq);
    gv_free(train_buf);
    if (rc != 0) ivfpq_params_free(p);
    return rc;
}

static int ivfpq_encode_in_list(const GV_IVFPQIndex *idx, const float *vec, size_t list_id, uint8_t *codes);
static int ivfpq_list_reserve(GV_IVFPQIndex *idx, GV_IVFPQList *list, size_t need);
static int ivfpq_list_push(GV_IVFPQIndex *idx, size_t list_id, const GV_IVFPQEntry *ent);

/** @brief Re-route and re-encode every stored entry under the current parameters; all-or-nothing. */
static int ivfpq_reencode_all(GV_IVFPQIndex *idx) {
    size_t n = 0;
    for (size_t l = 0; l < idx->nlist; ++l) n += idx->lists[l].count;
    if (n == 0) return 0;
    GV_IVFPQEntry *all = (GV_IVFPQEntry *)gv_alloc(n * sizeof(GV_IVFPQEntry));
    size_t *target = (size_t *)gv_alloc(n * sizeof(size_t));
    uint8_t *codes = (uint8_t *)gv_alloc(n * idx->m);
    GV_ScalarQuantVector **sq = (GV_ScalarQuantVector **)gv_calloc(n, sizeof(GV_ScalarQuantVector *));
    GV_IVFPQList *nl = (GV_IVFPQList *)gv_calloc(idx->nlist, sizeof(GV_IVFPQList));
    size_t *need = (size_t *)gv_calloc(idx->nlist, sizeof(size_t));
    int rc = (all && target && codes && sq && nl && need) ? 0 : -1;
    size_t k = 0;
    for (size_t l = 0; rc == 0 && l < idx->nlist; ++l) {
        for (size_t e = 0; e < idx->lists[l].count; ++e) all[k++] = idx->lists[l].entries[e];
    }
    for (size_t i = 0; rc == 0 && i < n; ++i) {
        const float *v = all[i].vector->data;
        target[i] = ivf_nearest_centroid(v, idx->coarse, idx->nlist, idx->dimension);
        need[target[i]]++;
        if (ivfpq_encode_in_list(idx, v, target[i], codes + i * idx->m) != 0) rc = -1;
        if (rc == 0 && idx->scalar_quant_template) {
            sq[i] = ivfpq_sq_make(idx, v);
            if (!sq[i]) rc = -1;
        }
    }
    for (size_t l = 0; rc == 0 && l < idx->nlist; ++l) {
        if (need[l] && ivfpq_list_reserve(idx, &nl[l], need[l]) != 0) rc = -1;
    }
    if (rc != 0) {
        for (size_t l = 0; nl && l < idx->nlist; ++l) { gv_free(nl[l].entries); gv_free(nl[l].codes_soa); }
        for (size_t i = 0; sq && i < n; ++i) if (sq[i]) scalar_quant_vector_destroy(sq[i]);
    } else {
        for (size_t l = 0; l < idx->nlist; ++l) {
            gv_free(idx->lists[l].entries);
            gv_free(idx->lists[l].codes_soa);
        }
        gv_free(idx->lists);
        idx->lists = nl;
        nl = NULL;
        for (size_t i = 0; i < n; ++i) {
            memcpy(all[i].codes, codes + i * idx->m, idx->m);
            if (all[i].scalar_quant) scalar_quant_vector_destroy(all[i].scalar_quant);
            all[i].scalar_quant = sq[i];
            (void)ivfpq_list_push(idx, target[i], &all[i]);
        }
    }
    gv_free(nl);
    gv_free(need);
    gv_free(sq);
    gv_free(codes);
    gv_free(target);
    gv_free(all);
    return rc;
}

int gv_ivfpq_train(void *index_ptr, const float *data, size_t count) {
    GV_IVFPQIndex *idx = (GV_IVFPQIndex *)index_ptr;
    if (idx == NULL || data == NULL) return -1;
    if (count < idx->nlist || count < idx->m) return -1;
    GV_IVFPQParams p;
    if (ivfpq_train_params(idx, data, count, &p) != 0) return -1;
    pthread_rwlock_wrlock(&idx->rwlock);
    ivfpq_swap_params(idx, &p);
    int rc = ivfpq_reencode_all(idx);
    if (rc != 0) ivfpq_swap_params(idx, &p);
    else idx->trained = 1;
    pthread_rwlock_unlock(&idx->rwlock);
    ivfpq_params_free(&p);
    return rc;
}

/** PQ-encode the residual of @p vec against list @p list_id's centroid into @p codes. */
static int ivfpq_encode_in_list(const GV_IVFPQIndex *idx, const float *vec, size_t list_id, uint8_t *codes) {
    const float *centroid = idx->coarse + list_id * idx->dimension;
    float *res = (float *)gv_alloc(idx->dimension * sizeof(float));
    if (!res) return -1;
    for (size_t j = 0; j < idx->dimension; ++j) res[j] = vec[j] - centroid[j];
    if (ivfpq_opq_rotate(idx, res) != 0) { gv_free(res); return -1; }
    for (size_t m = 0; m < idx->m; ++m) {
        const float *codebook = idx->pq + m * idx->codebook_size * idx->subdim;
        codes[m] = (uint8_t)ivf_nearest_codeword(res + m * idx->subdim, codebook,
                                                 idx->codebook_size, idx->subdim);
    }
    gv_free(res);
    return 0;
}

/** Resolve vector id vi to its live entry; returns NULL if absent or deleted. */
static GV_IVFPQEntry *ivfpq_find(GV_IVFPQIndex *idx, size_t vi, size_t *list_id, size_t *slot) {
    size_t l, e;
    if (ivf_loc_get(&idx->loc, vi, &l, &e) != 0) return NULL;
    if (l >= idx->nlist || e >= idx->lists[l].count) return NULL;
    GV_IVFPQEntry *ent = &idx->lists[l].entries[e];
    if (ent->vector_index != vi || ent->deleted) return NULL;
    *list_id = l;
    *slot = e;
    return ent;
}

/** Grow @p list so it can hold @p need entries, restriding the SoA code blocks. */
static int ivfpq_list_reserve(GV_IVFPQIndex *idx, GV_IVFPQList *list, size_t need) {
    if (need <= list->capacity) return 0;
    size_t newcap = list->capacity ? list->capacity : 16;
    while (newcap < need) {
        if (newcap > SIZE_MAX / 2) return -1;
        newcap *= 2;
    }
    size_t ent_bytes, code_bytes;
    if (ivf_mul_size(newcap, sizeof(GV_IVFPQEntry), &ent_bytes) != 0 ||
        ivf_mul_size(newcap, idx->m, &code_bytes) != 0) return -1;
    GV_IVFPQEntry *newents = (GV_IVFPQEntry *)gv_realloc(list->entries, ent_bytes);
    if (!newents) return -1;
    list->entries = newents;
    uint8_t *newcodes = (uint8_t *)gv_alloc(code_bytes);
    if (!newcodes) return -1;
    if (list->codes_soa != NULL && list->count > 0) {
        for (size_t m = 0; m < idx->m; ++m) {
            memcpy(newcodes + m * newcap, list->codes_soa + m * list->capacity, list->count);
        }
    }
    gv_free(list->codes_soa);
    list->codes_soa = newcodes;
    list->capacity = newcap;
    return 0;
}

/** Append @p ent (taking ownership of its buffers) to list @p list_id and index its location. */
static int ivfpq_list_push(GV_IVFPQIndex *idx, size_t list_id, const GV_IVFPQEntry *ent) {
    GV_IVFPQList *list = &idx->lists[list_id];
    if (ivfpq_list_reserve(idx, list, list->count + 1) != 0) return -1;
    if (ivf_loc_set(&idx->loc, ent->vector_index, list_id, list->count) != 0) return -1;
    list->entries[list->count] = *ent;
    for (size_t m = 0; m < idx->m; ++m) {
        list->codes_soa[m * list->capacity + list->count] = ent->codes[m];
    }
    list->count++;
    return 0;
}

/** Remove slot @p slot from list @p list_id by moving the last entry into it (buffers not freed). */
static void ivfpq_list_remove(GV_IVFPQIndex *idx, size_t list_id, size_t slot) {
    GV_IVFPQList *list = &idx->lists[list_id];
    size_t last = list->count - 1;
    if (slot != last) {
        list->entries[slot] = list->entries[last];
        for (size_t m = 0; m < idx->m; ++m) {
            list->codes_soa[m * list->capacity + slot] = list->codes_soa[m * list->capacity + last];
        }
        ivf_loc_set(&idx->loc, list->entries[slot].vector_index, list_id, slot);
    }
    list->count--;
}

int gv_ivfpq_insert(void *index_ptr, GV_Vector *vector) {
    GV_IVFPQIndex *idx = (GV_IVFPQIndex *)index_ptr;
    if (idx == NULL || vector == NULL || vector->data == NULL ||
        vector->dimension != idx->dimension || idx->trained == 0) {
        return -1;
    }
    pthread_rwlock_wrlock(&idx->rwlock);
    if (idx->use_cosine) ivf_normalize(vector->data, idx->dimension);
    GV_IVFPQEntry ent = {.vector = vector, .deleted = 0, .vector_index = idx->count};
    ent.codes = (uint8_t *)gv_alloc(idx->m);
    size_t list_id = ivf_nearest_centroid(vector->data, idx->coarse, idx->nlist, idx->dimension);
    if (!ent.codes || ivfpq_encode_in_list(idx, vector->data, list_id, ent.codes) != 0) {
        gv_free(ent.codes);
        pthread_rwlock_unlock(&idx->rwlock);
        return -1;
    }
    if (idx->use_scalar_quant) ent.scalar_quant = ivfpq_sq_make(idx, vector->data);
    pthread_mutex_lock(&idx->list_mutex[list_id]);
    int rc = ivfpq_list_push(idx, list_id, &ent);
    pthread_mutex_unlock(&idx->list_mutex[list_id]);
    if (rc != 0) {
        gv_free(ent.codes);
        if (ent.scalar_quant) scalar_quant_vector_destroy(ent.scalar_quant);
        pthread_rwlock_unlock(&idx->rwlock);
        return -1;
    }
    idx->count++;
    pthread_rwlock_unlock(&idx->rwlock);
    return 0;
}

size_t gv_ivfpq_count(const void *index_ptr) {
    if (index_ptr == NULL) return 0;
    return ((const GV_IVFPQIndex *)index_ptr)->count;
}

int gv_ivfpq_is_trained(const void *index_ptr) {
    if (index_ptr == NULL) return 0;
    return ((const GV_IVFPQIndex *)index_ptr)->trained;
}

#define IVFPQ_FILTER_RERANK 8u

/** Number of lists to probe: explicit, then thread override, then the index default. */
static size_t ivfpq_nprobe(const GV_IVFPQIndex *idx, size_t nprobe_override) {
    size_t nprobe = nprobe_override ? nprobe_override
                  : gv_search_override_nprobe() ? gv_search_override_nprobe() : idx->nprobe;
    return ivf_resolve_nprobe(nprobe, idx->nlist);
}

/** Walk the lists for @p q (already normalised when the index or metric is cosine), wanting @p k rows. */
static int ivfpq_walk(const GV_IVFPQIndex *idx, const float *q, GV_DistanceType metric,
                      size_t nprobe, size_t k, GV_IVFWalk *w) {
    GV_DistanceType rank = metric == GV_DISTANCE_COSINE ? GV_DISTANCE_COSINE : GV_DISTANCE_EUCLIDEAN;
    return ivf_walk_init(w, q, idx->coarse, idx->nlist, idx->dimension, nprobe, 0, rank, k, NULL, NULL);
}

/** Exact distance of @p ent to @p q under @p metric (SQ8 estimate when enabled and meaningful). */
static float ivfpq_exact_distance(const GV_IVFPQIndex *idx, const GV_IVFPQEntry *ent,
                                  const float *q, GV_DistanceType metric) {
    if (idx->use_scalar_quant && ent->scalar_quant != NULL &&
        (metric == GV_DISTANCE_EUCLIDEAN || metric == GV_DISTANCE_COSINE)) {
        float d = scalar_quant_distance(q, ent->scalar_quant, (int)metric);
        if (d >= 0.0f) return d;
    }
    return gv_distance_raw(q, ent->vector->data, idx->dimension, metric);
}

/** Position of the first live row of @p list passing @p test, or its count. */
static size_t ivfpq_first_match(const GV_IVFPQList *list, const GV_IVFRowTest *test) {
    size_t e = 0;
    while (e < list->count && (list->entries[e].deleted || !ivf_row_pass(test, list->entries[e].vector->metadata))) e++;
    return e;
}

int gv_ivfpq_search(void *index_ptr, const GV_Vector *query, size_t k,
                    GV_SearchResult *results, GV_DistanceType distance_type,
                    size_t nprobe_override, size_t rerank_top) {
    GV_IVFPQIndex *idx = (GV_IVFPQIndex *)index_ptr;
    if (idx == NULL || query == NULL || query->data == NULL || results == NULL ||
        query->dimension != idx->dimension || idx->trained == 0) {
        return -1;
    }
    if (k == 0) return 0;
    pthread_rwlock_rdlock(&idx->rwlock);
    if (idx->count == 0) {
        pthread_rwlock_unlock(&idx->rwlock);
        return 0;
    }
    int cosine = (idx->use_cosine || (distance_type == GV_DISTANCE_COSINE)) && idx->opq == NULL;
    GV_DistanceType rerank_metric = (idx->use_cosine || distance_type == GV_DISTANCE_COSINE)
                                        ? GV_DISTANCE_COSINE : distance_type;
    const size_t nprobe = ivfpq_nprobe(idx, nprobe_override);
    const size_t idx_m = idx->m;
    const size_t idx_subdim = idx->subdim;
    const size_t idx_cbsz = idx->codebook_size;
    const size_t idx_dim = idx->dimension;

    size_t oversampled_k = (size_t)(k * idx->oversampling_factor + 0.5f);
    if (oversampled_k < k) oversampled_k = k;
    size_t rr_target = (rerank_top > 0) ? rerank_top : idx->default_rerank;
    int filtered = ivf_row_test(NULL, NULL).active;
    if (filtered && k <= SIZE_MAX / IVFPQ_FILTER_RERANK && rr_target < k * IVFPQ_FILTER_RERANK) {
        rr_target = k * IVFPQ_FILTER_RERANK;
    }
    if (rr_target > oversampled_k) oversampled_k = rr_target;
    if (cosine && k <= SIZE_MAX / 8 && oversampled_k < k * 8) oversampled_k = k * 8;
    if (oversampled_k > idx->count) oversampled_k = idx->count;
    if (k > oversampled_k) k = oversampled_k;

    size_t lut_n = idx_m * idx_cbsz;
    size_t bytes = (lut_n + 2 * idx_dim) * sizeof(float) +
                   oversampled_k * (sizeof(GV_IVFPQHeapItem) + sizeof(float) + sizeof(GV_IVFPQEntry *));
    unsigned char *block = (unsigned char *)gv_alloc(bytes);
    if (!block) {
        pthread_rwlock_unlock(&idx->rwlock);
        return -1;
    }
    GV_IVFPQHeapItem *heap = (GV_IVFPQHeapItem *)block;
    GV_IVFPQEntry **beste = (GV_IVFPQEntry **)(heap + oversampled_k);
    float *lut = (float *)(void *)(beste + oversampled_k);
    float *qres = lut + lut_n;
    float *qbuf = qres + idx_dim;
    float *bestd = qbuf + idx_dim;

    const float *qdata = ivf_coarse_query(query->data, idx_dim, cosine || idx->use_cosine, qbuf);
    GV_IVFWalk w;
    if (ivfpq_walk(idx, qdata, distance_type, nprobe, k, &w) != 0) {
        gv_free(block);
        pthread_rwlock_unlock(&idx->rwlock);
        return -1;
    }

    size_t hsize = 0, scored = 0;
    for (size_t lid; ivf_walk_next(&w, &lid);) {
        size_t first = 0;
        if (filtered) first = ivfpq_first_match(&idx->lists[lid], &w.test);
        if (first >= idx->lists[lid].count) continue;
        const float *centroid = idx->coarse + lid * idx_dim;

        float list_base = 0.0f;
        if (cosine) {
            for (size_t j = 0; j < idx_dim; ++j) list_base -= qdata[j] * centroid[j];
        } else {
            for (size_t j = 0; j < idx_dim; ++j) qres[j] = qdata[j] - centroid[j];
            if (ivfpq_opq_rotate(idx, qres) != 0) continue;
        }

        for (size_t m = 0; m < idx_m; ++m) {
            const float *cb = idx->pq + m * idx_cbsz * idx_subdim;
            float *lut_row = lut + m * idx_cbsz;
            const float *subq = (cosine ? qdata : qres) + m * idx_subdim;
            if (cosine) gv_distance_rows(subq, cb, idx_cbsz, idx_subdim, GV_DISTANCE_DOT_PRODUCT, lut_row);
            else gv_l2sq_rows(subq, cb, idx_cbsz, idx_subdim, lut_row);
        }

        GV_IVFPQList *list = &idx->lists[lid];
        const uint8_t *codes_soa = list->codes_soa;
        const size_t cap = list->capacity;
        GV_IVFPQEntry *entries = list->entries;
        int late = hsize == oversampled_k && ivf_walk_distance_first(&w, idx_m);
        for (size_t e = first; e < list->count; ++e) {
            if (entries[e].deleted != 0) continue;
            if (filtered && !late && !ivf_walk_pass(&w, entries[e].vector->metadata)) continue;
            const uint8_t *base = codes_soa + e;
            float d = list_base;
            size_t m = 0;
            for (; m + 4 <= idx_m; m += 4) {
                d += lut[(m + 0) * idx_cbsz + base[(m + 0) * cap]];
                d += lut[(m + 1) * idx_cbsz + base[(m + 1) * cap]];
                d += lut[(m + 2) * idx_cbsz + base[(m + 2) * cap]];
                d += lut[(m + 3) * idx_cbsz + base[(m + 3) * cap]];
            }
            for (; m < idx_m; ++m) d += lut[m * idx_cbsz + base[m * cap]];
            scored++;
            if (late && !ivf_walk_near_pass(&w, d, heap[0].dist, entries[e].vector->metadata)) continue;
            ivf_walk_score(&w, d);
            ivfpq_heap_push(heap, &hsize, oversampled_k, (GV_IVFPQHeapItem){d, &entries[e]});
        }
    }

    ivf_walk_free(&w);

    size_t found = hsize;
    for (size_t i = found; i-- > 0;) {
        bestd[i] = heap[0].dist;
        beste[i] = heap[0].entry;
        heap[0] = heap[hsize - 1];
        hsize--;
        if (hsize > 0) ivfpq_heap_sift_down(heap, hsize, 0);
    }

    size_t rr = rr_target;
    if (rr == 0 && idx->oversampling_factor > 1.0f) rr = found;
    if (rr < k) rr = k;
    if (rr > found) rr = found;
    for (size_t i = 0; i < rr; ++i) {
        bestd[i] = ivfpq_exact_distance(idx, beste[i], qdata, rerank_metric);
    }
    gv_search_work_add(rr, scored);
    size_t result_count = (k < rr) ? k : rr;
    for (size_t i = 0; i < result_count; ++i) {
        size_t minj = i;
        for (size_t j = i + 1; j < rr; ++j) {
            if (bestd[j] < bestd[minj]) minj = j;
        }
        if (minj != i) {
            float td = bestd[i]; bestd[i] = bestd[minj]; bestd[minj] = td;
            GV_IVFPQEntry *te = beste[i]; beste[i] = beste[minj]; beste[minj] = te;
        }
        results[i].distance = bestd[i];
        results[i].id = beste[i]->vector_index;
        results[i].is_sparse = 0;
        results[i].sparse_vector = NULL;
        GV_Vector *copy = vector_create_from_data(beste[i]->vector->dimension, beste[i]->vector->data);
        if (copy) vector_apply_metadata(copy, beste[i]->vector->metadata);
        results[i].vector = copy;
    }

    gv_free(block);
    pthread_rwlock_unlock(&idx->rwlock);
    return (int)result_count;
}

/** Free an entry's owned buffers. */
static void ivfpq_entry_free(GV_IVFPQEntry *ent) {
    gv_free(ent->codes);
    if (ent->scalar_quant != NULL) scalar_quant_vector_destroy(ent->scalar_quant);
    vector_destroy(ent->vector);
}

void gv_ivfpq_destroy(void *index_ptr) {
    GV_IVFPQIndex *idx = (GV_IVFPQIndex *)index_ptr;
    if (!idx) return;
    pthread_rwlock_wrlock(&idx->rwlock);
    if (idx->lists) {
        for (size_t i = 0; i < idx->nlist; ++i) {
            GV_IVFPQList *list = &idx->lists[i];
            if (list->entries) {
                for (size_t e = 0; e < list->count; ++e) ivfpq_entry_free(&list->entries[e]);
                gv_free(list->entries);
            }
            gv_free(list->codes_soa);
        }
    }
    if (idx->scalar_quant_template != NULL) {
        scalar_quant_vector_destroy(idx->scalar_quant_template);
    }
    gv_free(idx->lists);
    if (idx->list_mutex) {
        for (size_t i = 0; i < idx->nlist; ++i) {
            pthread_mutex_destroy(&idx->list_mutex[i]);
        }
    }
    pthread_rwlock_unlock(&idx->rwlock);
    pthread_rwlock_destroy(&idx->rwlock);
    gv_free(idx->list_mutex);
    gv_free(idx->coarse);
    gv_free(idx->pq);
    ivf_loc_free(&idx->loc);
    opq_free(idx->opq);
    gv_free(idx);
}

/** @brief Write the SQ rerank flag, config and (when trained) template ranges, folding them into *crc. */
static int ivfpq_write_sq(const GV_IVFPQIndex *idx, FILE *out, uint32_t *crc) {
    uint8_t hdr[3] = {(uint8_t)(idx->use_scalar_quant ? 1 : 0), idx->scalar_quant_config.bits,
                      (uint8_t)(idx->scalar_quant_config.per_dimension ? 1 : 0)};
    const GV_ScalarQuantVector *t = idx->scalar_quant_template;
    uint8_t has_tmpl = (idx->use_scalar_quant && t) ? 1 : 0;
    if (write_bytes(out, hdr, sizeof(hdr)) != 0 || write_u8(out, has_tmpl) != 0) return -1;
    *crc = gv_crc32_update(*crc, hdr, sizeof(hdr));
    *crc = gv_crc32_update(*crc, &has_tmpl, 1);
    if (!has_tmpl) return 0;
    size_t nvals = t->per_dimension ? idx->dimension : 1;
    if (write_floats(out, t->min_vals, nvals) != 0 || write_floats(out, t->max_vals, nvals) != 0) return -1;
    *crc = gv_crc32_update(*crc, t->min_vals, nvals * sizeof(float));
    *crc = gv_crc32_update(*crc, t->max_vals, nvals * sizeof(float));
    return 0;
}

/** @brief Read the block written by ivfpq_write_sq into @p idx. */
static int ivfpq_read_sq(GV_IVFPQIndex *idx, FILE *in, uint32_t *crc) {
    uint8_t hdr[3] = {0, 0, 0}, has_tmpl = 0;
    if (read_bytes(in, hdr, sizeof(hdr)) != 0 || read_u8(in, &has_tmpl) != 0) return -1;
    *crc = gv_crc32_update(*crc, hdr, sizeof(hdr));
    *crc = gv_crc32_update(*crc, &has_tmpl, 1);
    if (hdr[0] > 1 || hdr[2] > 1 || has_tmpl > hdr[0]) return -1;
    if (hdr[0] && hdr[1] != 4 && hdr[1] != 8 && hdr[1] != 16) return -1;
    idx->use_scalar_quant = hdr[0];
    idx->scalar_quant_config.bits = hdr[1];
    idx->scalar_quant_config.per_dimension = hdr[2];
    if (!has_tmpl) return 0;
    size_t nvals = hdr[2] ? idx->dimension : 1;
    GV_ScalarQuantVector *t = (GV_ScalarQuantVector *)gv_calloc(1, sizeof(GV_ScalarQuantVector));
    if (!t) return -1;
    t->dimension = idx->dimension;
    t->bits = hdr[1];
    t->per_dimension = hdr[2];
    t->bytes_per_vector = scalar_quant_bytes_needed(idx->dimension, hdr[1]);
    t->min_vals = (float *)gv_alloc(nvals * sizeof(float));
    t->max_vals = (float *)gv_alloc(nvals * sizeof(float));
    if (!t->min_vals || !t->max_vals || read_floats(in, t->min_vals, nvals) != 0 ||
        read_floats(in, t->max_vals, nvals) != 0) {
        scalar_quant_vector_destroy(t);
        return -1;
    }
    *crc = gv_crc32_update(*crc, t->min_vals, nvals * sizeof(float));
    *crc = gv_crc32_update(*crc, t->max_vals, nvals * sizeof(float));
    idx->scalar_quant_template = t;
    return 0;
}

int gv_ivfpq_save(const void *index_ptr, FILE *out, uint32_t version) {
    const GV_IVFPQIndex *idx = (const GV_IVFPQIndex *)index_ptr;
    if (idx == NULL || out == NULL) return -1;
    (void)version;
    uint32_t crc = gv_crc32_init();
    const uint64_t magic = GV_IVFPQ_FILE_MAGIC;
    const uint32_t format = GV_IVFPQ_FILE_FORMAT;
    if (write_u64(out, magic) != 0) return -1;
    crc = gv_crc32_update(crc, &magic, sizeof(magic));
    if (write_u32(out, format) != 0) return -1;
    crc = gv_crc32_update(crc, &format, sizeof(format));
    if (write_size(out, idx->dimension) != 0) return -1;
    crc = gv_crc32_update(crc, &idx->dimension, sizeof(size_t));
    if (write_size(out, idx->nlist) != 0) return -1;
    crc = gv_crc32_update(crc, &idx->nlist, sizeof(size_t));
    if (write_size(out, idx->m) != 0) return -1;
    crc = gv_crc32_update(crc, &idx->m, sizeof(size_t));
    if (write_u8(out, idx->nbits) != 0) return -1;
    crc = gv_crc32_update(crc, &idx->nbits, sizeof(uint8_t));
    if (write_size(out, idx->nprobe) != 0) return -1;
    crc = gv_crc32_update(crc, &idx->nprobe, sizeof(size_t));
    if (write_size(out, idx->train_iters) != 0) return -1;
    crc = gv_crc32_update(crc, &idx->train_iters, sizeof(size_t));
    if (write_size(out, idx->default_rerank) != 0) return -1;
    crc = gv_crc32_update(crc, &idx->default_rerank, sizeof(size_t));
    if (write_u32(out, (uint32_t)idx->use_cosine) != 0) return -1;
    crc = gv_crc32_update(crc, &idx->use_cosine, sizeof(int));
    uint32_t has_opq = (idx->opq != NULL) ? 1u : 0u;
    if (write_u32(out, has_opq) != 0) return -1;
    crc = gv_crc32_update(crc, &has_opq, sizeof(uint32_t));
    if (has_opq) {
        size_t rsz = idx->dimension * idx->dimension;
        if (write_floats(out, opq_matrix(idx->opq), rsz) != 0) return -1;
        crc = gv_crc32_update(crc, opq_matrix(idx->opq), rsz * sizeof(float));
    }
    if (write_f32(out, idx->oversampling_factor) != 0) return -1;
    crc = gv_crc32_update(crc, &idx->oversampling_factor, sizeof(float));
    if (write_u32(out, (uint32_t)idx->trained) != 0) return -1;
    crc = gv_crc32_update(crc, &idx->trained, sizeof(int));
    if (idx->trained) {
        size_t coarse_sz = idx->nlist * idx->dimension;
        size_t pq_sz = idx->m * idx->codebook_size * idx->subdim;
        if (write_floats(out, idx->coarse, coarse_sz) != 0) return -1;
        crc = gv_crc32_update(crc, idx->coarse, coarse_sz * sizeof(float));
        if (write_floats(out, idx->pq, pq_sz) != 0) return -1;
        crc = gv_crc32_update(crc, idx->pq, pq_sz * sizeof(float));
    }
    if (ivfpq_write_sq(idx, out, &crc) != 0) return -1;
    if (write_size(out, idx->count) != 0) return -1;
    crc = gv_crc32_update(crc, &idx->count, sizeof(size_t));
    for (size_t i = 0; i < idx->nlist; ++i) {
        GV_IVFPQList *list = &idx->lists[i];
        if (write_size(out, list->count) != 0) return -1;
        crc = gv_crc32_update(crc, &list->count, sizeof(size_t));
        for (size_t e = 0; e < list->count; ++e) {
            GV_IVFPQEntry *ent = &list->entries[e];
            if (write_bytes(out, ent->codes, idx->m) != 0) return -1;
            crc = gv_crc32_update(crc, ent->codes, idx->m * sizeof(uint8_t));
            if (write_floats(out, ent->vector->data, ent->vector->dimension) != 0) return -1;
            crc = gv_crc32_update(crc, ent->vector->data, ent->vector->dimension * sizeof(float));
            const GV_Metadata *meta = ent->vector->metadata;
            uint32_t mcount = 0;
            for (const GV_Metadata *c = meta; c != NULL; c = c->next) mcount++;
            if (write_u32(out, mcount) != 0) return -1;
            crc = gv_crc32_update(crc, &mcount, sizeof(uint32_t));
            for (const GV_Metadata *c = meta; c != NULL; c = c->next) {
                uint32_t klen = (uint32_t)strlen(c->key);
                uint32_t vlen = (uint32_t)strlen(c->value);
                if (write_str(out, c->key, klen) != 0) return -1;
                if (write_str(out, c->value, vlen) != 0) return -1;
                crc = gv_crc32_update(crc, &klen, sizeof(uint32_t));
                crc = gv_crc32_update(crc, c->key, klen);
                crc = gv_crc32_update(crc, &vlen, sizeof(uint32_t));
                crc = gv_crc32_update(crc, c->value, vlen);
            }
            uint64_t vi = (uint64_t)ent->vector_index;
            uint8_t del = ent->deleted ? 1 : 0;
            if (write_u64(out, vi) != 0 || write_u8(out, del) != 0) return -1;
            crc = gv_crc32_update(crc, &vi, sizeof(vi));
            crc = gv_crc32_update(crc, &del, sizeof(del));
        }
    }
    crc = gv_crc32_finish(crc);
    if (write_u32(out, crc) != 0) return -1;
    return 0;
}

/** Read one entry's metadata block into @p vec, folding it into *crc. */
static int ivfpq_read_metadata(FILE *in, GV_Vector *vec, uint32_t *crc) {
    uint32_t mcount = 0;
    if (read_u32(in, &mcount) != 0) return -1;
    *crc = gv_crc32_update(*crc, &mcount, sizeof(uint32_t));
    for (uint32_t mi = 0; mi < mcount; ++mi) {
        uint32_t klen = 0, vlen = 0;
        char *k = NULL, *v = NULL;
        if (read_u32(in, &klen) != 0 || read_str(in, &k, klen) != 0) { gv_free(k); return -1; }
        if (read_u32(in, &vlen) != 0 || read_str(in, &v, vlen) != 0) { gv_free(k); gv_free(v); return -1; }
        int rc = vector_set_metadata(vec, k, v);
        *crc = gv_crc32_update(*crc, &klen, sizeof(uint32_t));
        *crc = gv_crc32_update(*crc, k, klen);
        *crc = gv_crc32_update(*crc, &vlen, sizeof(uint32_t));
        *crc = gv_crc32_update(*crc, v, vlen);
        gv_free(k);
        gv_free(v);
        if (rc != 0) return -1;
    }
    return 0;
}

int gv_ivfpq_load(void **index_ptr, FILE *in, size_t dimension, uint32_t version) {
    if (index_ptr == NULL || in == NULL) return -1;
    size_t dim = 0, nlist = 0, m = 0, nprobe = 0, train_iters = 0, default_rerank = 0;
    uint8_t nbits = 0;
    int trained = 0, use_cosine = 0;
    float oversampling_factor = 1.0f;
    uint32_t crc = gv_crc32_init();

    uint64_t first = 0;
    if (read_u64(in, &first) != 0) return -1;
    int extended = (first == GV_IVFPQ_FILE_MAGIC);
    uint32_t format = 0;
    if (extended) {
        crc = gv_crc32_update(crc, &first, sizeof(first));
        if (read_u32(in, &format) != 0 || format < 2 || format > GV_IVFPQ_FILE_FORMAT) return -1;
        crc = gv_crc32_update(crc, &format, sizeof(format));
        if (read_size(in, &dim) != 0) return -1;
    } else {
        if (first > (uint64_t)SIZE_MAX) return -1;
        dim = (size_t)first;
    }
    crc = gv_crc32_update(crc, &dim, sizeof(size_t));
    if (dim != dimension || dim == 0) return -1;
    if (read_size(in, &nlist) != 0) return -1;
    crc = gv_crc32_update(crc, &nlist, sizeof(size_t));
    if (read_size(in, &m) != 0) return -1;
    crc = gv_crc32_update(crc, &m, sizeof(size_t));
    if (read_u8(in, &nbits) != 0) return -1;
    crc = gv_crc32_update(crc, &nbits, sizeof(uint8_t));
    if (read_size(in, &nprobe) != 0) return -1;
    crc = gv_crc32_update(crc, &nprobe, sizeof(size_t));
    if (read_size(in, &train_iters) != 0) return -1;
    crc = gv_crc32_update(crc, &train_iters, sizeof(size_t));
    if (read_size(in, &default_rerank) != 0) return -1;
    crc = gv_crc32_update(crc, &default_rerank, sizeof(size_t));
    {
        uint32_t u = 0;
        if (read_u32(in, &u) != 0 || u > 1) return -1;
        use_cosine = (int)u;
    }
    crc = gv_crc32_update(crc, &use_cosine, sizeof(int));
    size_t tmp_sz;
    if (nlist == 0 || m == 0 || nbits == 0 || nbits > 8 || dim % m != 0 ||
        ivf_mul3_size(nlist, dim, sizeof(float), &tmp_sz) != 0 ||
        ivf_mul3_size(dim, dim, sizeof(float), &tmp_sz) != 0) {
        return -1;
    }
    if (ivf_mul3_size(nlist, dim, sizeof(float), &tmp_sz) != 0 ||
        !ivf_load_sizes_plausible(in, 0, tmp_sz, 0)) {
        return -1;
    }
    uint32_t has_opq = 0;
    float *opq_R = NULL;
    if (extended || version >= 6) {
        if (read_u32(in, &has_opq) != 0 || has_opq > 1) return -1;
        crc = gv_crc32_update(crc, &has_opq, sizeof(uint32_t));
        if (has_opq) {
            size_t rsz = dim * dim;
            opq_R = (float *)gv_alloc(rsz * sizeof(float));
            if (!opq_R || read_floats(in, opq_R, rsz) != 0) { gv_free(opq_R); return -1; }
            crc = gv_crc32_update(crc, opq_R, rsz * sizeof(float));
        }
    }
    if (read_f32(in, &oversampling_factor) != 0) { gv_free(opq_R); return -1; }
    crc = gv_crc32_update(crc, &oversampling_factor, sizeof(float));
    {
        uint32_t u = 0;
        if (read_u32(in, &u) != 0 || u > 1) { gv_free(opq_R); return -1; }
        trained = (int)u;
    }
    crc = gv_crc32_update(crc, &trained, sizeof(int));

    GV_IVFPQConfig cfg = {.nlist = nlist, .m = m, .nbits = nbits, .nprobe = nprobe, .train_iters = train_iters,
                          .default_rerank = default_rerank, .use_cosine = use_cosine,
                          .oversampling_factor = oversampling_factor};
    void *idx_ptr = gv_ivfpq_create(dim, &cfg);
    if (!idx_ptr) { gv_free(opq_R); return -1; }
    GV_IVFPQIndex *idx = (GV_IVFPQIndex *)idx_ptr;
    if (has_opq && opq_R) {
        idx->opq = opq_from_matrix(dim, opq_R);
        if (!idx->opq) { gv_free(opq_R); gv_ivfpq_destroy(idx_ptr); return -1; }
        idx->use_opq = 1;
    }
    gv_free(opq_R);
    idx->trained = trained;
    if (trained) {
        size_t coarse_sz = idx->nlist * idx->dimension;
        size_t pq_sz = idx->m * idx->codebook_size * idx->subdim;
        if (read_floats(in, idx->coarse, coarse_sz) != 0) goto fail;
        crc = gv_crc32_update(crc, idx->coarse, coarse_sz * sizeof(float));
        if (read_floats(in, idx->pq, pq_sz) != 0) goto fail;
        crc = gv_crc32_update(crc, idx->pq, pq_sz * sizeof(float));
    }
    if (format >= 3 && ivfpq_read_sq(idx, in, &crc) != 0) goto fail;
    size_t total = 0;
    if (read_size(in, &total) != 0) goto fail;
    crc = gv_crc32_update(crc, &total, sizeof(size_t));
    {
        size_t entry_min, need;
        if (ivf_mul_size(dim, sizeof(float), &entry_min) != 0) goto fail;
        entry_min += idx->m + sizeof(uint32_t) + (extended ? 9 : 0);
        if (ivf_mul_size(total, entry_min, &need) != 0 || !ivf_load_sizes_plausible(in, 0, need, 1)) goto fail;
    }
    size_t loaded_total = 0;
    for (size_t i = 0; i < idx->nlist; ++i) {
        size_t lcount = 0;
        if (read_size(in, &lcount) != 0) goto fail;
        crc = gv_crc32_update(crc, &lcount, sizeof(size_t));
        if (lcount > total - loaded_total) goto fail;
        GV_IVFPQList *list = &idx->lists[i];
        if (lcount > 0 && ivfpq_list_reserve(idx, list, lcount) != 0) goto fail;
        for (size_t e = 0; e < lcount; ++e) {
            GV_IVFPQEntry ent = {0};
            ent.codes = (uint8_t *)gv_alloc(idx->m);
            ent.vector = vector_create(dim);
            if (!ent.codes || !ent.vector ||
                read_bytes(in, ent.codes, idx->m) != 0 ||
                read_floats(in, ent.vector->data, dim) != 0) {
                gv_free(ent.codes);
                vector_destroy(ent.vector);
                goto fail;
            }
            crc = gv_crc32_update(crc, ent.codes, idx->m * sizeof(uint8_t));
            crc = gv_crc32_update(crc, ent.vector->data, dim * sizeof(float));
            int bad_code = 0;
            for (size_t c = 0; c < idx->m; ++c) bad_code |= ent.codes[c] >= idx->codebook_size;
            if (bad_code) {
                gv_free(ent.codes);
                vector_destroy(ent.vector);
                goto fail;
            }
            if (ivfpq_read_metadata(in, ent.vector, &crc) != 0) {
                gv_free(ent.codes);
                vector_destroy(ent.vector);
                goto fail;
            }
            if (idx->use_cosine) ivf_normalize(ent.vector->data, dim);
            ent.vector_index = loaded_total + e;
            if (extended) {
                uint64_t vi = 0;
                uint8_t del = 0;
                size_t dup_l, dup_s;
                if (read_u64(in, &vi) != 0 || read_u8(in, &del) != 0 || del > 1 ||
                    vi >= (uint64_t)total || ivf_loc_get(&idx->loc, (size_t)vi, &dup_l, &dup_s) == 0) {
                    gv_free(ent.codes);
                    vector_destroy(ent.vector);
                    goto fail;
                }
                crc = gv_crc32_update(crc, &vi, sizeof(vi));
                crc = gv_crc32_update(crc, &del, sizeof(del));
                ent.vector_index = (size_t)vi;
                ent.deleted = del;
            }
            if (idx->scalar_quant_template) {
                ent.scalar_quant = ivfpq_sq_make(idx, ent.vector->data);
                if (!ent.scalar_quant) {
                    gv_free(ent.codes);
                    vector_destroy(ent.vector);
                    goto fail;
                }
            }
            if (ivfpq_list_push(idx, i, &ent) != 0) {
                ivfpq_entry_free(&ent);
                goto fail;
            }
        }
        loaded_total += lcount;
    }
    if (loaded_total != total) goto fail;
    idx->count = total;
    uint32_t stored_crc = 0;
    if (read_u32(in, &stored_crc) != 0) goto fail;
    if (gv_crc32_finish(crc) != stored_crc) goto fail;
    *index_ptr = idx_ptr;
    return 0;

fail:
    gv_ivfpq_destroy(idx_ptr);
    return -1;
}

int gv_ivfpq_range_search(void *index_ptr, const GV_Vector *query, float radius,
                          GV_SearchResult *results, size_t max_results,
                          GV_DistanceType distance_type) {
    GV_IVFPQIndex *idx = (GV_IVFPQIndex *)index_ptr;
    if (idx == NULL || query == NULL || query->data == NULL || results == NULL || isnan(radius) ||
        query->dimension != idx->dimension || idx->trained == 0) {
        return -1;
    }
    if (radius < 0.0f && distance_type != GV_DISTANCE_DOT_PRODUCT) return -1;
    if (max_results == 0) return 0;

    pthread_rwlock_rdlock(&idx->rwlock);
    if (idx->count == 0) {
        pthread_rwlock_unlock(&idx->rwlock);
        return 0;
    }
    int cosine = idx->use_cosine || distance_type == GV_DISTANCE_COSINE;
    GV_DistanceType metric = cosine ? GV_DISTANCE_COSINE : distance_type;
    size_t nprobe = ivfpq_nprobe(idx, 0);
    if (max_results > idx->count) max_results = idx->count;
    float *qbuf = (float *)gv_alloc(idx->dimension * sizeof(float));
    GV_IVFPQHeapItem *heap = (GV_IVFPQHeapItem *)gv_alloc(max_results * sizeof(GV_IVFPQHeapItem));
    if (!qbuf || !heap) {
        gv_free(qbuf); gv_free(heap);
        pthread_rwlock_unlock(&idx->rwlock);
        return -1;
    }
    const float *q = ivf_coarse_query(query->data, idx->dimension, cosine, qbuf);
    GV_IVFWalk w;
    if (ivfpq_walk(idx, q, distance_type, nprobe, 1, &w) != 0) {
        gv_free(qbuf); gv_free(heap);
        pthread_rwlock_unlock(&idx->rwlock);
        return -1;
    }

    size_t hsize = 0;
    for (size_t lid; ivf_walk_next(&w, &lid);) {
        GV_IVFPQList *list = &idx->lists[lid];
        for (size_t e = 0; e < list->count; ++e) {
            GV_IVFPQEntry *ent = &list->entries[e];
            if (ent->deleted || ent->vector == NULL || !ivf_row_pass(&w.test, ent->vector->metadata)) continue;
            float d = ivfpq_exact_distance(idx, ent, q, metric);
            if (isnan(d)) continue;
            ivf_walk_score(&w, d);
            if (d > radius) continue;
            w.idle.improved = 1;
            ivfpq_heap_push(heap, &hsize, max_results, (GV_IVFPQHeapItem){d, ent});
        }
    }

    size_t n = hsize;
    for (size_t i = n; i-- > 0;) {
        GV_IVFPQEntry *ent = heap[0].entry;
        GV_Vector *copy = vector_create_from_data(ent->vector->dimension, ent->vector->data);
        if (copy) vector_apply_metadata(copy, ent->vector->metadata);
        results[i].vector = copy;
        results[i].distance = heap[0].dist;
        results[i].id = ent->vector_index;
        results[i].is_sparse = 0;
        results[i].sparse_vector = NULL;
        heap[0] = heap[hsize - 1];
        hsize--;
        if (hsize > 0) ivfpq_heap_sift_down(heap, hsize, 0);
    }

    gv_free(heap);
    ivf_walk_free(&w);
    gv_free(qbuf);
    pthread_rwlock_unlock(&idx->rwlock);
    return (int)n;
}

int gv_ivfpq_delete(void *index_ptr, size_t entry_index) {
    if (index_ptr == NULL) {
        return -1;
    }
    GV_IVFPQIndex *idx = (GV_IVFPQIndex *)index_ptr;
    pthread_rwlock_wrlock(&idx->rwlock);
    size_t list_id = 0, e = 0;
    GV_IVFPQEntry *ent = ivfpq_find(idx, entry_index, &list_id, &e);
    if (ent != NULL) {
        pthread_mutex_lock(&idx->list_mutex[list_id]);
        ent->deleted = 1;
        pthread_mutex_unlock(&idx->list_mutex[list_id]);
    }
    pthread_rwlock_unlock(&idx->rwlock);
    return ent != NULL ? 0 : -1;
}

int gv_ivfpq_update(void *index_ptr, size_t entry_index, const float *new_data, size_t dimension) {
    if (index_ptr == NULL || new_data == NULL) return -1;
    GV_IVFPQIndex *idx = (GV_IVFPQIndex *)index_ptr;
    if (dimension != idx->dimension) return -1;

    float *vec = (float *)gv_alloc(dimension * sizeof(float));
    uint8_t *codes = (uint8_t *)gv_alloc(idx->m);
    if (!vec || !codes) {
        gv_free(vec);
        gv_free(codes);
        return -1;
    }
    memcpy(vec, new_data, dimension * sizeof(float));
    if (idx->use_cosine) ivf_normalize(vec, dimension);

    pthread_rwlock_wrlock(&idx->rwlock);
    size_t list_id = 0, e = 0;
    GV_IVFPQEntry *ent = idx->trained ? ivfpq_find(idx, entry_index, &list_id, &e) : NULL;
    size_t target = ent ? ivf_nearest_centroid(vec, idx->coarse, idx->nlist, idx->dimension) : 0;
    int rc = (ent && ivfpq_encode_in_list(idx, vec, target, codes) == 0) ? 0 : -1;
    if (rc == 0 && target != list_id &&
        ivfpq_list_reserve(idx, &idx->lists[target], idx->lists[target].count + 1) != 0) {
        rc = -1;
    }
    if (rc == 0) {
        memcpy(ent->vector->data, vec, dimension * sizeof(float));
        memcpy(ent->codes, codes, idx->m);
        if (ent->scalar_quant != NULL) ivfpq_sq_fill(idx, ent->scalar_quant, vec);
        if (target == list_id) {
            GV_IVFPQList *list = &idx->lists[list_id];
            for (size_t m = 0; m < idx->m; ++m) list->codes_soa[m * list->capacity + e] = codes[m];
        } else {
            GV_IVFPQEntry moved = *ent;
            ivfpq_list_remove(idx, list_id, e);
            (void)ivfpq_list_push(idx, target, &moved);
        }
    }
    pthread_rwlock_unlock(&idx->rwlock);
    gv_free(vec);
    gv_free(codes);
    return rc;
}
