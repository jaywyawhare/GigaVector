#include <float.h>
#include "core/memory.h"
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "index/sparse_index.h"
#include "schema/metadata.h"
#include "core/utils.h"
#include "core/heap.h"
#include "core/log.h"
#include "multimodal/maxscore.h"

#define SPARSE_K1 1.5
#define SPARSE_B 0.75

struct GV_SparseIndex {
    size_t dimension;
    size_t count;
    size_t capacity;
    GV_SparseVector **vectors;
    GV_PostList **postings; /**< Live vectors per dimension, NULL where there never was one. */
    double *doc_len;        /**< Sum of the values per vector, at least 0. */
    double *doc_norm;       /**< L2 norm per vector. */
    float *len;             /**< doc_len and 1 / doc_norm in single precision for the windowed search. */
    float *inv_norm;
    float *min_len;         /**< Bounds of the two over each window of vectors; removals leave them loose. */
    float *max_inv_norm;
    double avg_doc_len;
    int use_bm25;           /**< Non-zero to use BM25 scoring for the dot product. */
    int *deleted;
    size_t live_count;
    double total_doc_len;   /**< Sum of doc_len over live vectors. */
    size_t negative;        /**< Live vectors with a negative value, which BM25 bounds do not cover. */
    size_t odd;             /**< Live vectors with a value that is not finite. */
};

typedef struct {
    float dist;
    size_t id;
} GV_SparseHit;

GV_HEAP_DEFINE(sparse_heap, GV_SparseHit)

/** Entries of one vector by ascending dimension, repeated dimensions added up. */
typedef struct {
    const GV_SparseEntry *e;
    GV_SparseEntry *own;
    size_t n;
    double len, norm;
    int negative, odd;
} SparseDoc;

/** One search: the weight of every query entry and what the exact score needs. */
typedef struct {
    const GV_SparseIndex *index;
    GV_MsTerm *terms;
    double *weights;        /**< Query value, times the inverse document frequency under BM25. */
    size_t n;
    int bm25, cosine;
    double avgdl, qnorm;
} SparseQuery;

/** @brief Compare hits by ascending distance, then id. */
static int sparse_hit_cmp(const void *a, const void *b) {
    const GV_SparseHit *x = a, *y = b;
    return x->dist != y->dist ? (x->dist > y->dist) - (x->dist < y->dist) : (x->id > y->id) - (x->id < y->id);
}

/** @brief Compare entries by dimension. */
static int sparse_entry_cmp(const void *a, const void *b) {
    uint32_t x = ((const GV_SparseEntry *)a)->index, y = ((const GV_SparseEntry *)b)->index;
    return (x > y) - (x < y);
}

/** @brief Prepare the entries of @p v below @p dimension for indexing; free d->own. 0 or -1. */
static int sparse_doc_make(const GV_SparseVector *v, size_t dimension, SparseDoc *d) {
    *d = (SparseDoc){.e = v->entries, .n = v->nnz};
    size_t i = 0;
    while (i < v->nnz && v->entries[i].index < dimension && (i == 0 || v->entries[i].index > v->entries[i - 1].index)) i++;
    if (i < v->nnz) {
        d->e = d->own = (GV_SparseEntry *)gv_alloc(v->nnz * sizeof(*d->own));
        if (!d->own) return -1;
        memcpy(d->own, v->entries, v->nnz * sizeof(*d->own));
        qsort(d->own, v->nnz, sizeof(*d->own), sparse_entry_cmp);
        d->n = 0;
        for (i = 0; i < v->nnz && d->own[i].index < dimension; i++) {
            if (d->n > 0 && d->own[d->n - 1].index == d->own[i].index) d->own[d->n - 1].value += d->own[i].value;
            else d->own[d->n++] = d->own[i];
        }
    }
    for (i = 0; i < d->n; i++) {
        double x = (double)d->e[i].value;
        d->len += x;
        d->norm += x * x;
        d->negative |= x < 0.0;
        d->odd |= !isfinite(x);
    }
    d->len = d->len > 0.0 ? d->len : 0.0;
    d->norm = sqrt(d->norm);
    return 0;
}

/** @brief Remove the postings of @p vid for the first @p n entries of @p d; 0 or -1. */
static int sparse_unpost(GV_SparseIndex *index, uint32_t vid, const SparseDoc *d, size_t n) {
    int rc = 0;
    for (size_t i = 0; i < n; i++)
        if (gv_post_remove(index->postings[d->e[i].index], vid) < 0) rc = -1;
    return rc;
}

/** @brief Add the postings @p vid does not have yet; 0, or -1 with none left. */
static int sparse_post(GV_SparseIndex *index, uint32_t vid, const SparseDoc *d) {
    for (size_t i = 0; i < d->n; i++) {
        GV_PostList **l = &index->postings[d->e[i].index];
        GV_Post p = {.val = gv_post_bits(d->e[i].value), .impact = d->e[i].value};
        if (!*l) *l = (GV_PostList *)gv_calloc(1, sizeof(**l));
        if (!*l || gv_post_add(*l, vid, &p) < 0) {
            (void)sparse_unpost(index, vid, d, i);
            return -1;
        }
    }
    return 0;
}

/** @brief Count @p vid with entries @p d in (@p sign 1) or out (-1) of the collection statistics. */
static void sparse_count(GV_SparseIndex *index, const SparseDoc *d, int sign) {
    index->live_count += (size_t)sign;
    index->negative += (size_t)(sign * d->negative);
    index->odd += (size_t)(sign * d->odd);
    index->total_doc_len += sign * d->len;
    if (index->total_doc_len < 0.0 || index->live_count == 0) index->total_doc_len = 0.0;
    index->avg_doc_len = index->live_count > 0 ? index->total_doc_len / (double)index->live_count : 0.0;
}

/** @brief Store length and norm of @p vid and widen the bounds of its window. */
static void sparse_measure(GV_SparseIndex *index, size_t vid, const SparseDoc *d) {
    size_t w = vid / GV_MS_WINDOW;
    index->doc_len[vid] = d->len;
    index->doc_norm[vid] = d->norm;
    index->len[vid] = (float)d->len;
    index->inv_norm[vid] = d->norm > 0.0 ? (float)(1.0 / d->norm) : 0.0f;
    if (index->len[vid] < index->min_len[w]) index->min_len[w] = index->len[vid];
    if (index->inv_norm[vid] > index->max_inv_norm[w]) index->max_inv_norm[w] = index->inv_norm[vid];
}

/** @brief Read a write_metadata() block onto @p sv's metadata list. */
static int sparse_read_metadata(FILE *in, GV_SparseVector *sv) {
    GV_Vector holder = { 0, NULL, sv->metadata };
    int rc = read_metadata_into_vector(in, &holder);
    sv->metadata = holder.metadata;
    return rc;
}

/** @brief Deep copy of @p sv (entries and metadata), or NULL on OOM. */
static GV_SparseVector *sparse_vector_copy(const GV_SparseVector *sv) {
    GV_SparseVector *c = (GV_SparseVector *)gv_calloc(1, sizeof(GV_SparseVector));
    if (!c) return NULL;
    c->dimension = sv->dimension;
    c->nnz = sv->nnz;
    if (sv->nnz > 0) {
        c->entries = (GV_SparseEntry *)gv_alloc(sv->nnz * sizeof(GV_SparseEntry));
        if (!c->entries) { gv_free(c); return NULL; }
        memcpy(c->entries, sv->entries, sv->nnz * sizeof(GV_SparseEntry));
    }
    if (sv->metadata) {
        c->metadata = metadata_copy(sv->metadata);
        if (!c->metadata) { sparse_vector_destroy(c); return NULL; }
    }
    return c;
}

/** @brief Grow the array @p p of elements of @p size bytes to @p n; 0 or -1 with it unchanged. */
static int sparse_grow(void **p, size_t n, size_t size) {
    void *q = n <= SIZE_MAX / size ? gv_realloc(*p, n * size) : NULL;
    if (q) *p = q;
    return q ? 0 : -1;
}

/** @brief Room for @p cap vectors; 0 or -1. */
static int sparse_reserve(GV_SparseIndex *index, size_t cap) {
    size_t from = (index->capacity + GV_MS_WINDOW - 1) / GV_MS_WINDOW, to = (cap + GV_MS_WINDOW - 1) / GV_MS_WINDOW;
    if (sparse_grow((void **)&index->vectors, cap, sizeof(*index->vectors)) != 0 ||
        sparse_grow((void **)&index->deleted, cap, sizeof(*index->deleted)) != 0 ||
        sparse_grow((void **)&index->doc_len, cap, sizeof(*index->doc_len)) != 0 ||
        sparse_grow((void **)&index->doc_norm, cap, sizeof(*index->doc_norm)) != 0 ||
        sparse_grow((void **)&index->len, cap, sizeof(*index->len)) != 0 ||
        sparse_grow((void **)&index->inv_norm, cap, sizeof(*index->inv_norm)) != 0 ||
        sparse_grow((void **)&index->min_len, to, sizeof(*index->min_len)) != 0 ||
        sparse_grow((void **)&index->max_inv_norm, to, sizeof(*index->max_inv_norm)) != 0)
        return -1;
    for (size_t w = from; w < to; w++) {
        index->min_len[w] = FLT_MAX;
        index->max_inv_norm[w] = 0.0f;
    }
    index->capacity = cap;
    return 0;
}

GV_SparseIndex *sparse_index_create(size_t dimension) {
    if (dimension == 0) {
        return NULL;
    }
    GV_SparseIndex *idx = (GV_SparseIndex *)gv_calloc(1, sizeof(GV_SparseIndex));
    if (!idx) return NULL;
    idx->dimension = dimension;
    idx->use_bm25 = 1;
    idx->postings = (GV_PostList **)gv_calloc(dimension, sizeof(*idx->postings));
    if (!idx->postings || sparse_reserve(idx, 1024) != 0) {
        sparse_index_destroy(idx);
        return NULL;
    }
    return idx;
}

void sparse_index_set_bm25(GV_SparseIndex *index, int enabled) {
    if (index) index->use_bm25 = enabled ? 1 : 0;
}

void sparse_index_destroy(GV_SparseIndex *index) {
    if (!index) return;
    for (size_t i = 0; index->postings && i < index->dimension; ++i) {
        if (index->postings[i]) gv_post_free(index->postings[i]);
        gv_free(index->postings[i]);
    }
    for (size_t i = 0; i < index->count; ++i) sparse_vector_destroy(index->vectors[i]);
    gv_free(index->postings);
    gv_free(index->doc_len);
    gv_free(index->doc_norm);
    gv_free(index->len);
    gv_free(index->inv_norm);
    gv_free(index->min_len);
    gv_free(index->max_inv_norm);
    gv_free(index->deleted);
    gv_free(index->vectors);
    gv_free(index);
}

size_t sparse_index_slot_count(const GV_SparseIndex *index) {
    return index ? index->count : 0;
}

GV_Metadata *sparse_index_get_metadata(const GV_SparseIndex *index, size_t vector_index) {
    if (index == NULL || vector_index >= index->count || index->deleted[vector_index] != 0 ||
        index->vectors[vector_index] == NULL) {
        return NULL;
    }
    return index->vectors[vector_index]->metadata;
}

int sparse_index_add(GV_SparseIndex *index, GV_SparseVector *vector) {
    if (!index || !vector || vector->dimension != index->dimension || index->count >= UINT32_MAX - 1) {
        return -1;
    }
    size_t vid = index->count;
    if (vid == index->capacity && sparse_reserve(index, index->capacity * 2) != 0) return -1;
    SparseDoc d;
    int rc = sparse_doc_make(vector, index->dimension, &d);
    if (rc == 0) rc = sparse_post(index, (uint32_t)vid, &d);
    if (rc == 0) {
        sparse_measure(index, vid, &d);
        sparse_count(index, &d, 1);
        index->vectors[vid] = vector;
        index->deleted[vid] = 0;
        index->count++;
    }
    gv_free(d.own);
    return rc;
}

/** @brief Distance of a matching vector from its score as summed in query order. */
static float sparse_distance(const SparseQuery *q, size_t vid, float score) {
    if (!q->cosine) return -score;
    double denom = q->qnorm * q->index->doc_norm[vid];
    return denom > 0.0 ? (float)(1.0 - (double)score / denom) : 1.0f;
}

/** @brief Add what term @p t contributes to vector @p vid with @p value to @p score; 0 when it does not count. */
static int sparse_contribute(const SparseQuery *q, size_t t, size_t vid, float value, float *score) {
    if (q->bm25) {
        double tf = (double)value, dl = q->index->doc_len[vid] > 0.0 ? q->index->doc_len[vid] : q->avgdl;
        double denom = tf + SPARSE_K1 * (1.0 - SPARSE_B + SPARSE_B * dl / q->avgdl);
        if (denom <= 0.0) return 0;
        *score += (float)(q->weights[t] * (tf * (SPARSE_K1 + 1.0) / denom));
        return 1;
    }
    *score += (float)q->weights[t] * value;
    return 1;
}

/** @brief Exact ranking score of vector @p vid for gv_ms_search(): its distance, negated. */
static double sparse_exact(const void *ctx, uint32_t vid) {
    const SparseQuery *q = ctx;
    float score = 0.0f;
    uint32_t bi, at;
    for (size_t t = 0; t < q->n; t++) {
        const GV_PostList *l = q->terms[t].pl;
        if (gv_post_find(l, vid, &bi, &at))
            (void)sparse_contribute(q, t, vid, gv_post_float(gv_post_val(&l->blk[bi], at)), &score);
    }
    return -(double)sparse_distance(q, vid, score);
}

/** @brief Resolve the entries of @p query that have postings; 0 or -1, free terms and weights either way. */
static int sparse_query_make(const GV_SparseIndex *index, const GV_SparseVector *query, int cosine, SparseQuery *q) {
    *q = (SparseQuery){.index = index, .bm25 = index->use_bm25 && !cosine, .cosine = cosine,
                       .avgdl = index->avg_doc_len > 0.0 ? index->avg_doc_len : 1.0};
    q->terms = (GV_MsTerm *)gv_calloc(query->nnz + 1, sizeof(*q->terms));
    q->weights = (double *)gv_calloc(query->nnz + 1, sizeof(*q->weights));
    if (!q->terms || !q->weights) return -1;
    for (size_t i = 0; i < query->nnz; ++i) q->qnorm += (double)query->entries[i].value * (double)query->entries[i].value;
    q->qnorm = sqrt(q->qnorm);
    for (size_t i = 0; i < query->nnz; ++i) {
        const GV_PostList *l = query->entries[i].index < index->dimension ? index->postings[query->entries[i].index] : NULL;
        if (!l || l->count == 0) continue;
        double w = (double)query->entries[i].value, df = (double)l->count, scale = 1.0;
        if (q->bm25) {
            w *= log(((double)index->live_count - df + 0.5) / (df + 0.5) + 1.0);
            scale = SPARSE_K1 + 1.0;
        } else if (cosine) {
            scale = q->qnorm > 0.0 ? 1.0 / q->qnorm : 0.0;
        }
        q->weights[q->n] = w;
        q->terms[q->n++] = (GV_MsTerm){.pl = l, .weight = (float)(w * scale)};
    }
    return 0;
}

/** @brief Score every matching vector, for values the bounds do not cover; hits in @p out, their number or -1. */
static int sparse_scan(const SparseQuery *q, size_t k, GV_MsHit *out) {
    size_t n = q->index->count, kept = 0;
    float *score = (float *)gv_calloc(n, sizeof(*score));
    uint8_t *seen = (uint8_t *)gv_calloc(n, 1);
    GV_SparseHit *heap = (GV_SparseHit *)gv_alloc(k * sizeof(*heap));
    int rc = score && seen && heap ? 0 : -1;
    for (size_t t = 0; rc == 0 && t < q->n; t++) {
        for (uint32_t bi = 0; bi < q->terms[t].pl->n; bi++) {
            const GV_PostBlock *b = &q->terms[t].pl->blk[bi];
            uint32_t docs[GV_POST_BLOCK], vals[GV_POST_BLOCK];
            gv_post_unpack(b, docs, vals);
            for (uint32_t i = 0; i < b->count; i++)
                seen[docs[i]] |= (uint8_t)sparse_contribute(q, t, docs[i], gv_post_float(vals[i]), &score[docs[i]]);
        }
    }
    for (size_t v = 0; rc == 0 && v < n; v++) {
        if (!seen[v]) continue;
        score[v] = sparse_distance(q, v, score[v]);
        if (isnan(score[v])) score[v] = FLT_MAX;
        sparse_heap_push(heap, &kept, k, (GV_SparseHit){.dist = score[v], .id = v});
    }
    if (rc == 0 && kept > 0) {
        float last = heap[0].dist;
        size_t better = 0, ties;
        for (size_t i = 0; i < kept; i++) better += heap[i].dist < last;
        ties = kept - better;
        kept = 0;
        for (size_t v = 0; v < n; v++) {
            if (!seen[v] || score[v] > last || (score[v] == last && ties == 0)) continue;
            ties -= score[v] == last;
            heap[kept++] = (GV_SparseHit){.dist = score[v], .id = v};
        }
        qsort(heap, kept, sizeof(*heap), sparse_hit_cmp);
        for (size_t i = 0; i < kept; i++) out[i] = (GV_MsHit){.doc = (uint32_t)heap[i].id, .score = -(double)heap[i].dist};
        rc = (int)kept;
    }
    gv_free(heap);
    gv_free(seen);
    gv_free(score);
    return rc;
}

/** @brief The best @p k vectors for @p q into @p out; their number or -1. */
static int sparse_top(const SparseQuery *q, size_t k, GV_MsHit *out) {
    const GV_SparseIndex *index = q->index;
    int finite = index->odd == 0;
    for (size_t t = 0; t < q->n; t++) finite &= isfinite(q->terms[t].weight) != 0;
    if (!finite || (q->bm25 && index->negative > 0)) return sparse_scan(q, k, out);
    GV_MsQuery m = {.terms = q->terms, .n = q->n, .k = k, .exact = sparse_exact, .ctx = q,
                    .kind = q->bm25 ? GV_MS_TF : q->cosine ? GV_MS_COSINE : GV_MS_DOT,
                    .norm0 = (float)(SPARSE_K1 * (1.0 - SPARSE_B)), .norm1 = (float)(SPARSE_K1 * SPARSE_B / q->avgdl),
                    .per_doc = q->cosine ? index->inv_norm : index->len,
                    .per_window = q->cosine ? index->max_inv_norm : index->min_len};
    return gv_ms_search(&m, out);
}

int sparse_index_search(const GV_SparseIndex *index, const GV_SparseVector *query,
                           size_t k, GV_SearchResult *results, GV_DistanceType distance_type) {
    if (!index || !query || !results || query->dimension != index->dimension) {
        return -1;
    }
    if (distance_type != GV_DISTANCE_DOT_PRODUCT && distance_type != GV_DISTANCE_COSINE) {
        return -1;
    }
    if (index->count == 0 || k == 0) {
        return 0;
    }
    if (k > index->count) k = index->count;

    SparseQuery q;
    GV_MsHit *hits = (GV_MsHit *)gv_alloc(k * sizeof(*hits));
    int n = sparse_query_make(index, query, distance_type == GV_DISTANCE_COSINE, &q) == 0 && hits ? sparse_top(&q, k, hits) : -1;
    for (size_t i = 0; n >= 0 && i < k; ++i)
        results[i] = (GV_SearchResult){.is_sparse = 1, .distance = FLT_MAX};
    for (int i = 0; i < n; ++i) {
        GV_SparseVector *copy = sparse_vector_copy(index->vectors[hits[i].doc]);
        if (!copy) {
            for (int j = 0; j < i; ++j) sparse_vector_destroy((GV_SparseVector *)results[j].sparse_vector);
            for (int j = 0; j < i; ++j) results[j].sparse_vector = NULL;
            n = -1;
            break;
        }
        results[i].sparse_vector = copy;
        results[i].distance = -(float)hits[i].score;
        results[i].id = hits[i].doc;
    }
    gv_free(hits);
    gv_free(q.terms);
    gv_free(q.weights);
    return n;
}

int sparse_index_save(const GV_SparseIndex *index, FILE *out, uint32_t version) {
    if (index == NULL || out == NULL) {
        return -1;
    }

    for (size_t vid = 0; vid < index->count; ++vid) {
        GV_SparseVector *sv = index->vectors[vid];
        if (sv == NULL) {
            return -1;
        }

        if (write_size(out, sv->nnz) != 0) {
            return -1;
        }
        for (size_t i = 0; i < sv->nnz; ++i) {
            uint32_t idx = sv->entries[i].index;
            float val = sv->entries[i].value;
            if (write_u32(out, idx) != 0) {
                return -1;
            }
            if (write_floats(out, &val, 1) != 0) {
                return -1;
            }
        }

        if (write_metadata(out, sv->metadata) != 0) {
            return -1;
        }

        if (version >= 5) {
            if (write_u32(out, (uint32_t)(index->deleted[vid] != 0)) != 0) {
                return -1;
            }
        }
    }
    return 0;
}

/** @brief Read one vector written by sparse_index_save and add it to @p idx; 0 or -1. */
static int sparse_load_vector(GV_SparseIndex *idx, FILE *in, uint32_t version) {
    size_t nnz = 0;
    if (read_size(in, &nnz) != 0 || nnz > idx->dimension) return -1;

    uint32_t *indices = NULL;
    float *values = NULL;
    int ok = 1;
    if (nnz > 0) {
        indices = (uint32_t *)gv_alloc(nnz * sizeof(uint32_t));
        values = (float *)gv_alloc(nnz * sizeof(float));
        ok = indices != NULL && values != NULL;
    }
    for (size_t i = 0; ok && i < nnz; ++i) {
        ok = read_u32(in, &indices[i]) == 0 && read_floats(in, &values[i], 1) == 0;
    }
    GV_SparseVector *sv = ok ? sparse_vector_create(idx->dimension, indices, values, nnz) : NULL;
    gv_free(indices);
    gv_free(values);
    if (!sv) return -1;

    uint32_t was_deleted = 0;
    if (sparse_read_metadata(in, sv) != 0 ||
        (version >= 5 && read_u32(in, &was_deleted) != 0) ||
        was_deleted > 1 || sparse_index_add(idx, sv) != 0) {
        sparse_vector_destroy(sv);
        return -1;
    }
    if (was_deleted) sparse_index_delete(idx, idx->count - 1);
    return 0;
}

int sparse_index_load(GV_SparseIndex **index_out, FILE *in,
                         size_t dimension, size_t count, uint32_t version) {
    if (index_out == NULL || in == NULL || dimension == 0) {
        return -1;
    }

    GV_SparseIndex *idx = sparse_index_create(dimension);
    if (!idx) {
        return -1;
    }
    for (size_t v = 0; v < count; ++v) {
        if (sparse_load_vector(idx, in, version) != 0) {
            sparse_index_destroy(idx);
            return -1;
        }
    }

    *index_out = idx;
    return 0;
}

int sparse_index_delete(GV_SparseIndex *index, size_t vector_index) {
    if (index == NULL || vector_index >= index->count || index->deleted[vector_index] != 0) {
        return -1;
    }
    SparseDoc d;
    if (sparse_doc_make(index->vectors[vector_index], index->dimension, &d) != 0) return -1;
    int rc = sparse_unpost(index, (uint32_t)vector_index, &d, d.n);
    if (rc == 0) {
        sparse_count(index, &d, -1);
        index->deleted[vector_index] = 1;
    } else {
        (void)sparse_post(index, (uint32_t)vector_index, &d);
    }
    gv_free(d.own);
    return rc;
}

int sparse_index_set_metadata(GV_SparseIndex *index, size_t vector_index,
                              const char *key, const char *value) {
    if (index == NULL || key == NULL || value == NULL ||
        vector_index >= index->count) {
        return -1;
    }
    if (index->deleted[vector_index] != 0) {
        return -1;
    }
    GV_SparseVector *sv = index->vectors[vector_index];
    if (sv == NULL) {
        return -1;
    }
    GV_Vector meta_holder = { 0, NULL, sv->metadata };
    if (vector_set_metadata(&meta_holder, key, value) != 0) {
        return -1;
    }
    sv->metadata = meta_holder.metadata;
    return 0;
}

int sparse_index_update(GV_SparseIndex *index, size_t vector_index, GV_SparseVector *new_vector) {
    if (index == NULL || new_vector == NULL || vector_index >= index->count || index->deleted[vector_index] != 0 ||
        new_vector->dimension != index->dimension) {
        return -1;
    }
    SparseDoc was = {0}, now = {0};
    uint32_t vid = (uint32_t)vector_index;
    int made = sparse_doc_make(index->vectors[vid], index->dimension, &was) == 0 &&
               sparse_doc_make(new_vector, index->dimension, &now) == 0;
    int rc = made && sparse_unpost(index, vid, &was, was.n) == 0 && sparse_post(index, vid, &now) == 0 ? 0 : -1;
    if (made && rc != 0) {
        if (sparse_post(index, vid, &was) != 0) GV_LOG_ERROR("sparse_index_update: out of memory, vector %u is not searchable", vid);
    }
    if (rc == 0) {
        sparse_count(index, &was, -1);
        sparse_count(index, &now, 1);
        sparse_measure(index, vid, &now);
        sparse_vector_destroy(index->vectors[vid]);
        index->vectors[vid] = new_vector;
    }
    gv_free(was.own);
    gv_free(now.own);
    return rc;
}
