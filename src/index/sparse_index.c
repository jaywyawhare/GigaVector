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

typedef struct GV_SparsePosting {
    size_t vector_id;
    float value;
    struct GV_SparsePosting *next;
} GV_SparsePosting;

struct GV_SparseIndex {
    size_t dimension;
    size_t count;
    size_t capacity;
    GV_SparseVector **vectors;
    GV_SparsePosting **postings; /* array of length dimension */
    double *df;                  /* document frequency per dimension */
    double *doc_len;             /* document length per vector (sum of values) */
    double *doc_norm;  /**< L2 norm per vector, cached for cosine scoring */
    double avg_doc_len;
    int use_bm25;                /* non-zero to use BM25 scoring */
    int *deleted;                /* Deletion flags: 1 if deleted, 0 if active */
    size_t live_count;           /* Number of non-deleted vectors (effective N) */
    double total_doc_len;        /* Sum of doc_len over live vectors */
};

typedef struct {
    float dist;
    size_t id;
} GV_SparseHit;

GV_HEAP_DEFINE(sparse_heap, GV_SparseHit)

static _Thread_local float    *sp_ts_scores = NULL;
static _Thread_local uint32_t *sp_ts_mark = NULL;
static _Thread_local size_t   *sp_ts_touched = NULL;
static _Thread_local size_t    sp_ts_cap = 0;
static _Thread_local uint32_t  sp_ts_epoch = 0;

/** Release this thread's search scratch when the thread exits. */
static void sp_ts_cleanup(void *unused) {
    (void)unused;
    gv_free(sp_ts_scores);  sp_ts_scores = NULL;
    gv_free(sp_ts_mark);    sp_ts_mark = NULL;
    gv_free(sp_ts_touched); sp_ts_touched = NULL;
    sp_ts_cap = 0;
}
GV_TLS_KEY_DEFINE(sp_ts_key, sp_ts_once, sp_ts_key_make, sp_ts_cleanup)
static _Thread_local int sp_ts_registered = 0;

/** Grow this thread's score/mark/touched scratch to n ids and start a fresh epoch. */
static int sparse_scratch_prepare(size_t n) {
    if (!sp_ts_registered) {
        GV_TLS_KEY_ENSURE(sp_ts_once, sp_ts_key_make);
        pthread_setspecific(sp_ts_key, (void *)1);
        sp_ts_registered = 1;
    }
    if (n > sp_ts_cap) {
        float *ns = (float *)gv_realloc(sp_ts_scores, n * sizeof(float));
        if (ns) sp_ts_scores = ns;
        uint32_t *nm = (uint32_t *)gv_realloc(sp_ts_mark, n * sizeof(uint32_t));
        if (nm) sp_ts_mark = nm;
        size_t *nt = (size_t *)gv_realloc(sp_ts_touched, n * sizeof(size_t));
        if (nt) sp_ts_touched = nt;
        if (!ns || !nm || !nt) return -1;
        memset(sp_ts_mark + sp_ts_cap, 0, (n - sp_ts_cap) * sizeof(uint32_t));
        sp_ts_cap = n;
    }
    if (++sp_ts_epoch == 0) {
        memset(sp_ts_mark, 0, sp_ts_cap * sizeof(uint32_t));
        sp_ts_epoch = 1;
    }
    return 0;
}

/** Compare hits by ascending distance. */
static int sparse_hit_cmp(const void *a, const void *b) {
    float da = ((const GV_SparseHit *)a)->dist, db = ((const GV_SparseHit *)b)->dist;
    return (da > db) - (da < db);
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

GV_SparseIndex *sparse_index_create(size_t dimension) {
    if (dimension == 0) {
        return NULL;
    }
    GV_SparseIndex *idx = (GV_SparseIndex *)gv_calloc(1, sizeof(GV_SparseIndex));
    if (!idx) return NULL;
    idx->dimension = dimension;
    idx->capacity = 1024;
    idx->vectors = (GV_SparseVector **)gv_calloc(idx->capacity, sizeof(GV_SparseVector *));
    idx->deleted = (int *)gv_calloc(idx->capacity, sizeof(int));
    if (!idx->vectors || !idx->deleted) {
        gv_free(idx->vectors);
        gv_free(idx->deleted);
        gv_free(idx);
        return NULL;
    }
    idx->postings = (GV_SparsePosting **)gv_calloc(dimension, sizeof(GV_SparsePosting *));
    if (!idx->postings) {
        gv_free(idx->deleted);
        gv_free(idx->vectors);
        gv_free(idx);
        return NULL;
    }
    idx->df = (double *)gv_calloc(dimension, sizeof(double));
    if (!idx->df) {
        gv_free(idx->postings);
        gv_free(idx->deleted);
        gv_free(idx->vectors);
        gv_free(idx);
        return NULL;
    }
    idx->doc_len = (double *)gv_calloc(idx->capacity, sizeof(double));
    idx->doc_norm = (double *)gv_calloc(idx->capacity, sizeof(double));
    if (!idx->doc_len || !idx->doc_norm) {
        gv_free(idx->doc_norm);
        gv_free(idx->doc_len);
        gv_free(idx->df);
        gv_free(idx->postings);
        gv_free(idx->deleted);
        gv_free(idx->vectors);
        gv_free(idx);
        return NULL;
    }
    idx->avg_doc_len = 0.0;
    idx->use_bm25 = 1;
    return idx;
}

void sparse_index_set_bm25(GV_SparseIndex *index, int enabled) {
    if (index) index->use_bm25 = enabled ? 1 : 0;
}

static void sparse_postings_free(GV_SparsePosting **postings, size_t dimension) {
    if (!postings) return;
    for (size_t i = 0; i < dimension; ++i) {
        GV_SparsePosting *p = postings[i];
        while (p) {
            GV_SparsePosting *n = p->next;
            gv_free(p);
            p = n;
        }
    }
}

void sparse_index_destroy(GV_SparseIndex *index) {
    if (!index) return;
    sparse_postings_free(index->postings, index->dimension);
    gv_free(index->postings);
    gv_free(index->df);
    gv_free(index->doc_len);
    gv_free(index->doc_norm);
    gv_free(index->deleted);
    if (index->vectors) {
        for (size_t i = 0; i < index->count; ++i) {
            sparse_vector_destroy(index->vectors[i]);
        }
    }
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

/** @brief L2 norm of a sparse vector's values. */
static double sparse_l2_norm(const GV_SparseVector *v) {
    double sum = 0.0;
    for (size_t i = 0; v && i < v->nnz; ++i) {
        sum += (double)v->entries[i].value * (double)v->entries[i].value;
    }
    return sqrt(sum);
}

int sparse_index_add(GV_SparseIndex *index, GV_SparseVector *vector) {
    if (!index || !vector) {
        return -1;
    }
    if (vector->dimension != index->dimension) {
        return -1;
    }
    if (index->count == index->capacity) {
        size_t oldcap = index->capacity;
        size_t newcap = index->capacity * 2;

        /* Grow each array, committing every successful realloc back into the
         * struct IMMEDIATELY so the struct never points at a freed block.
         * gv_realloc returns a valid pointer on success and leaves the old
         * block intact on failure, so we never free a buffer we intend to
         * keep. On partial failure the arrays we did grow stay committed
         * (they simply have spare capacity) and we return -1 without touching
         * index->capacity so the effective capacity stays at oldcap. */
        GV_SparseVector **tmp_vec =
            (GV_SparseVector **)gv_realloc(index->vectors, newcap * sizeof(GV_SparseVector *));
        if (!tmp_vec) {
            return -1;
        }
        index->vectors = tmp_vec;

        double *tmp_len = (double *)gv_realloc(index->doc_len, newcap * sizeof(double));
        if (!tmp_len) {
            return -1;
        }
        index->doc_len = tmp_len;
        double *tmp_norm = (double *)gv_realloc(index->doc_norm, newcap * sizeof(double));
        if (!tmp_norm) {
            return -1;
        }
        index->doc_norm = tmp_norm;

        int *tmp_deleted = (int *)gv_realloc(index->deleted, newcap * sizeof(int));
        if (!tmp_deleted) {
            return -1;
        }
        index->deleted = tmp_deleted;

        /* zero-init new doc_len and deleted regions */
        memset(index->doc_len + oldcap, 0, (newcap - oldcap) * sizeof(double));
        memset(index->deleted + oldcap, 0, (newcap - oldcap) * sizeof(int));
        index->capacity = newcap;
    }

    size_t vid = index->count;
    index->vectors[vid] = vector;

    /* compute document length (sum of values) and update postings/df */
    double dl = 0.0;
    for (size_t i = 0; i < vector->nnz; ++i) {
        uint32_t dim = vector->entries[i].index;
        float val = vector->entries[i].value;
        if (dim >= index->dimension) {
            continue;
        }
        dl += (double)val;

        GV_SparsePosting *p = (GV_SparsePosting *)gv_alloc(sizeof(GV_SparsePosting));
        if (!p) {
            /* Roll back every posting/df we already added for THIS vector so
             * shared BM25 state stays consistent. Each posting we added is the
             * current head of postings[dim] (we prepend), so pop the head for
             * dim == entries[j].index and undo the matching df increment. */
            for (size_t j = 0; j < i; ++j) {
                uint32_t rdim = vector->entries[j].index;
                if (rdim >= index->dimension) {
                    continue;
                }
                GV_SparsePosting *head = index->postings[rdim];
                if (head != NULL && head->vector_id == vid) {
                    index->postings[rdim] = head->next;
                    gv_free(head);
                    index->df[rdim] -= 1.0;
                }
            }
            /* vid was never committed (count not yet incremented); clear the
             * speculative slot so it is not treated as a live vector. */
            index->vectors[vid] = NULL;
            return -1;
        }
        p->vector_id = vid;
        p->value = val;
        p->next = index->postings[dim];
        index->postings[dim] = p;

        index->df[dim] += 1.0;
    }
    index->doc_len[vid] = dl > 0.0 ? dl : 0.0;
    index->doc_norm[vid] = sparse_l2_norm(vector);
    index->deleted[vid] = 0;

    index->count++;

    /* Maintain BM25 aggregates over LIVE documents only. live_count is the
     * effective N used by search; avg_doc_len is derived from the running
     * total_doc_len so deletes can adjust it consistently. */
    index->live_count++;
    index->total_doc_len += index->doc_len[vid];
    index->avg_doc_len = index->live_count > 0
                             ? index->total_doc_len / (double)index->live_count
                             : 0.0;

    return 0;
}

int sparse_index_search(const GV_SparseIndex *index, const GV_SparseVector *query,
                           size_t k, GV_SearchResult *results, GV_DistanceType distance_type) {
    if (!index || !query || !results) {
        return -1;
    }
    if (query->dimension != index->dimension) {
        return -1;
    }
    /* Sparse scoring is defined only for dot-product / cosine. Reject other
     * metrics up front instead of silently skipping every candidate and
     * returning an empty (but "successful") result. */
    if (distance_type != GV_DISTANCE_DOT_PRODUCT && distance_type != GV_DISTANCE_COSINE) {
        return -1;
    }
    if (index->count == 0 || k == 0) {
        return 0;
    }

    if (k > index->count) {
        k = index->count;
    }

    if (sparse_scratch_prepare(index->count) != 0) {
        return -1;
    }
    float *scores = sp_ts_scores;
    uint32_t *mark = sp_ts_mark;
    size_t *touched = sp_ts_touched;
    uint32_t epoch = sp_ts_epoch;
    size_t ntouched = 0;

    int as_cosine = distance_type == GV_DISTANCE_COSINE;
    int bm25 = index->use_bm25 && !as_cosine;
    for (size_t i = 0; i < query->nnz; ++i) {
        uint32_t dim = query->entries[i].index;
        float qv = query->entries[i].value;
        if (dim >= index->dimension) continue;
        GV_SparsePosting *p = index->postings[dim];

        double idf = 0.0, avgdl = 1.0;
        const double k1 = 1.5;
        const double b = 0.75;
        if (bm25) {
            double df = index->df[dim];
            double N = (double)index->live_count;
            if (df <= 0.0 || N <= 0.0) {
                continue;
            }
            idf = log((N - df + 0.5) / (df + 0.5) + 1.0);
            avgdl = index->avg_doc_len > 0.0 ? index->avg_doc_len : 1.0;
        }

        for (; p; p = p->next) {
            size_t vid = p->vector_id;
            if (index->deleted[vid] != 0) continue;
            float contrib;
            if (bm25) {
                double tf = (double)p->value;
                double dl = index->doc_len[vid] > 0.0 ? index->doc_len[vid] : avgdl;
                double denom = tf + k1 * (1.0 - b + b * dl / avgdl);
                if (denom <= 0.0) continue;
                contrib = (float)(qv * (idf * (tf * (k1 + 1.0) / denom)));
            } else {
                contrib = qv * p->value;
            }
            if (mark[vid] != epoch) {
                mark[vid] = epoch;
                scores[vid] = 0.0f;
                touched[ntouched++] = vid;
            }
            scores[vid] += contrib;
        }
    }

    GV_SparseHit *heap = (GV_SparseHit *)gv_alloc(k * sizeof(GV_SparseHit));
    if (!heap) {
        return -1;
    }
    double qnorm = 0.0;
    if (as_cosine) {
        for (size_t i = 0; i < query->nnz; ++i) {
            qnorm += (double)query->entries[i].value * (double)query->entries[i].value;
        }
        qnorm = sqrt(qnorm);
    }
    size_t filled = 0;
    for (size_t t = 0; t < ntouched; ++t) {
        size_t vid = touched[t];
        float dist = -scores[vid];
        if (as_cosine) {
            double denom = qnorm * index->doc_norm[vid];
            dist = denom > 0.0 ? (float)(1.0 - (double)scores[vid] / denom) : 1.0f;
        }
        sparse_heap_push(heap, &filled, k, (GV_SparseHit){ .dist = dist, .id = vid });
    }
    qsort(heap, filled, sizeof(GV_SparseHit), sparse_hit_cmp);

    for (size_t i = 0; i < filled; ++i) {
        GV_SparseVector *copy = sparse_vector_copy(index->vectors[heap[i].id]);
        if (!copy) {
            for (size_t j = 0; j < i; ++j) sparse_vector_destroy((GV_SparseVector *)results[j].sparse_vector);
            for (size_t j = 0; j < k; ++j) results[j].sparse_vector = NULL;
            gv_free(heap);
            return -1;
        }
        results[i].sparse_vector = copy;
        results[i].vector = NULL;
        results[i].is_sparse = 1;
        results[i].distance = heap[i].dist;
        results[i].id = heap[i].id;
    }
    for (size_t i = filled; i < k; ++i) {
        results[i].vector = NULL;
        results[i].sparse_vector = NULL;
        results[i].is_sparse = 1;
        results[i].distance = FLT_MAX;
    }
    gv_free(heap);
    return (int)filled;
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

        /* v5+: persist the soft-delete flag so deletes survive save/load. */
        if (version >= 5) {
            if (write_u32(out, (uint32_t)(index->deleted[vid] != 0)) != 0) {
                return -1;
            }
        }
    }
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
        size_t nnz = 0;
        if (read_size(in, &nnz) != 0) {
            sparse_index_destroy(idx);
            return -1;
        }

        if (nnz > dimension) {
            sparse_index_destroy(idx);
            return -1;
        }
        uint32_t *indices = NULL;
        float *values = NULL;
        if (nnz > 0) {
            indices = (uint32_t *)gv_alloc(nnz * sizeof(uint32_t));
            values = (float *)gv_alloc(nnz * sizeof(float));
            if (!indices || !values) {
                gv_free(indices);
                gv_free(values);
                sparse_index_destroy(idx);
                return -1;
            }
            for (size_t i = 0; i < nnz; ++i) {
                if (read_u32(in, &indices[i]) != 0) {
                    gv_free(indices);
                    gv_free(values);
                    sparse_index_destroy(idx);
                    return -1;
                }
                if (read_floats(in, &values[i], 1) != 0) {
                    gv_free(indices);
                    gv_free(values);
                    sparse_index_destroy(idx);
                    return -1;
                }
            }
        }

        GV_SparseVector *sv = sparse_vector_create(dimension, indices, values, nnz);
        gv_free(indices);
        gv_free(values);
        if (!sv) {
            sparse_index_destroy(idx);
            return -1;
        }

        if (sparse_read_metadata(in, sv) != 0) {
            sparse_vector_destroy(sv);
            sparse_index_destroy(idx);
            return -1;
        }

        /* v5+: restore the soft-delete flag (written after metadata). */
        uint32_t was_deleted = 0;
        if (version >= 5) {
            if (read_u32(in, &was_deleted) != 0) {
                sparse_vector_destroy(sv);
                sparse_index_destroy(idx);
                return -1;
            }
        }

        if (sparse_index_add(idx, sv) != 0) {
            sparse_vector_destroy(sv);
            sparse_index_destroy(idx);
            return -1;
        }
        /* sparse_index_add appended at slot (idx->count - 1). */
        if (was_deleted > 1) {
            sparse_index_destroy(idx);
            return -1;
        }
        if (was_deleted) {
            sparse_index_delete(idx, idx->count - 1);
        }
    }

    *index_out = idx;
    return 0;
}

int sparse_index_delete(GV_SparseIndex *index, size_t vector_index) {
    if (index == NULL || vector_index >= index->count) {
        return -1;
    }

    if (index->deleted[vector_index] != 0) {
        return -1;
    }

    index->deleted[vector_index] = 1;

    /* Subtract this document's contribution from the BM25 aggregates so
     * scoring stays consistent (df, effective N, and avg_doc_len). The
     * postings themselves are left in place but are skipped at search time via
     * the deleted[] flag. Guard against underflow. */
    GV_SparseVector *sv = index->vectors[vector_index];
    if (sv != NULL) {
        for (size_t i = 0; i < sv->nnz; ++i) {
            uint32_t dim = sv->entries[i].index;
            if (dim >= index->dimension) continue;
            if (index->df[dim] > 0.0) {
                index->df[dim] -= 1.0;
            }
        }
    }

    if (index->live_count > 0) {
        index->live_count--;
    }
    index->total_doc_len -= index->doc_len[vector_index];
    if (index->total_doc_len < 0.0) {
        index->total_doc_len = 0.0;
    }
    index->avg_doc_len = index->live_count > 0
                             ? index->total_doc_len / (double)index->live_count
                             : 0.0;

    return 0;
}

int sparse_index_set_metadata(GV_SparseIndex *index, size_t vector_index,
                              const char *key, const char *value) {
    if (index == NULL || key == NULL || value == NULL ||
        vector_index >= index->count) {
        return -1;
    }
    if (index->deleted != NULL && index->deleted[vector_index] != 0) {
        return -1;
    }
    GV_SparseVector *sv = index->vectors[vector_index];
    if (sv == NULL) {
        return -1;
    }
    /* Attach onto the real GV_SparseVector::metadata field via a scratch
     * GV_Vector (see sparse_read_metadata) to avoid the type-pun that would
     * corrupt the ::entries slot. */
    GV_Vector meta_holder = { 0, NULL, sv->metadata };
    if (vector_set_metadata(&meta_holder, key, value) != 0) {
        return -1;
    }
    sv->metadata = meta_holder.metadata;
    return 0;
}

int sparse_index_update(GV_SparseIndex *index, size_t vector_index, GV_SparseVector *new_vector) {
    if (index == NULL || new_vector == NULL || vector_index >= index->count) {
        return -1;
    }

    if (index->deleted[vector_index] != 0) {
        return -1;
    }

    if (new_vector->dimension != index->dimension) {
        return -1;
    }

    GV_SparseVector *old_vector = index->vectors[vector_index];
    if (old_vector == NULL) {
        return -1;
    }

    /* Remove old vector from postings and update document frequency */
    for (size_t i = 0; i < old_vector->nnz; ++i) {
        uint32_t dim = old_vector->entries[i].index;
        if (dim >= index->dimension) continue;
        
        GV_SparsePosting **p = &index->postings[dim];
        while (*p != NULL) {
            if ((*p)->vector_id == vector_index) {
                GV_SparsePosting *to_remove = *p;
                *p = to_remove->next;
                gv_free(to_remove);
                break;
            }
            p = &((*p)->next);
        }
        index->df[dim] -= 1.0;
    }

    /* Update document length */
    double old_dl = index->doc_len[vector_index];
    double new_dl = 0.0;
    for (size_t i = 0; i < new_vector->nnz; ++i) {
        new_dl += (double)new_vector->entries[i].value;
    }
    index->doc_len[vector_index] = new_dl > 0.0 ? new_dl : 0.0;
    index->doc_norm[vector_index] = sparse_l2_norm(new_vector);

    /* Update the running total over live documents and recompute avg_doc_len.
     * The document being updated is live (deleted was checked above), so its
     * old length is part of total_doc_len. */
    index->total_doc_len += index->doc_len[vector_index] - old_dl;
    if (index->total_doc_len < 0.0) {
        index->total_doc_len = 0.0;
    }
    index->avg_doc_len = index->live_count > 0
                             ? index->total_doc_len / (double)index->live_count
                             : 0.0;

    /* Add new vector to postings and update document frequency */
    for (size_t i = 0; i < new_vector->nnz; ++i) {
        uint32_t dim = new_vector->entries[i].index;
        if (dim >= index->dimension) continue;
        
        GV_SparsePosting *p = (GV_SparsePosting *)gv_alloc(sizeof(GV_SparsePosting));
        if (p == NULL) {
            return -1;
        }
        p->vector_id = vector_index;
        p->value = new_vector->entries[i].value;
        p->next = index->postings[dim];
        index->postings[dim] = p;
        index->df[dim] += 1.0;
    }

    /* Replace the vector */
    sparse_vector_destroy(old_vector);
    index->vectors[vector_index] = new_vector;

    return 0;
}
