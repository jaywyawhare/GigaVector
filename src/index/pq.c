#include <stdio.h>
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <float.h>

#include "index/pq.h"
#include "index/opq.h"
#include "search/distance.h"
#include "schema/vector.h"
#include "schema/metadata.h"
#include "core/utils.h"
#include "core/heap.h"

typedef struct {
    uint8_t *codes;        /* m bytes for nbits=8 */
    float *raw_data;       /* dimension floats for exact reranking */
    GV_Metadata *metadata;
    int deleted;
    size_t id;
} GV_PQEntry;

typedef struct {
    size_t dimension;
    size_t m;              /* Number of sub-quantizers */
    uint8_t nbits;         /* Bits per sub-quantizer code */
    size_t ksub;           /* 2^nbits = codes per sub-quantizer */
    size_t dsub;           /* dimension / m */
    float *codebooks;      /* m * ksub * dsub floats */
    GV_PQEntry *entries;   /* Dynamic array of entries */
    size_t entry_count;
    size_t entry_capacity;
    int trained;
    size_t train_iters;
    int use_opq;           /* learn/apply an OPQ rotation before PQ */
    GV_OPQ *opq;           /* rotation (NULL until trained with use_opq) */
    float *rot_scratch;    /* dimension floats: reused rotation output */
} GV_PQIndex;

typedef struct { float dist; size_t idx; } GV_PQHeapItem;
GV_HEAP_DEFINE(pq_heap, GV_PQHeapItem)

/** Order heap items by ascending distance. */
static int pq_item_cmp(const void *a, const void *b) {
    float da = ((const GV_PQHeapItem *)a)->dist, db = ((const GV_PQHeapItem *)b)->dist;
    return (da > db) - (da < db);
}

/* Squared Euclidean distance between sub-vectors */
static float pq_subvec_distance_sq(const float *a, const float *b, size_t dsub) {
    float sum = 0.0f;
    for (size_t i = 0; i < dsub; i++) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

#define GV_PQ_RERANK_FACTOR 20

static void pq_train_subquantizer(float *codebook, const float *subvecs,
                                     size_t count, size_t dsub, size_t ksub,
                                     size_t train_iters) {
    if (count == 0 || ksub == 0) return;

    for (size_t k = 0; k < ksub && k < count; k++) {
        size_t idx = (k * count) / ksub; /* Spread evenly */
        memcpy(&codebook[k * dsub], &subvecs[idx * dsub], dsub * sizeof(float));
    }

    for (size_t k = count; k < ksub; k++) {
        memset(&codebook[k * dsub], 0, dsub * sizeof(float));
    }

    uint32_t *assignments = (uint32_t *)gv_alloc(count * sizeof(uint32_t));
    if (!assignments) return;

    for (size_t iter = 0; iter < train_iters; iter++) {
        for (size_t i = 0; i < count; i++) {
            float min_dist = FLT_MAX;
            uint32_t best_k = 0;
            for (size_t k = 0; k < ksub; k++) {
                float dist = pq_subvec_distance_sq(&subvecs[i * dsub], &codebook[k * dsub], dsub);
                if (dist < min_dist) {
                    min_dist = dist;
                    best_k = k;
                }
            }
            assignments[i] = best_k;
        }

        float *new_centroids = (float *)gv_calloc(ksub * dsub, sizeof(float));
        uint32_t *counts = (uint32_t *)gv_calloc(ksub, sizeof(uint32_t));
        if (!new_centroids || !counts) {
            gv_free(new_centroids);
            gv_free(counts);
            break;
        }

        for (size_t i = 0; i < count; i++) {
            uint32_t k = assignments[i];
            counts[k]++;
            for (size_t d = 0; d < dsub; d++) {
                new_centroids[k * dsub + d] += subvecs[i * dsub + d];
            }
        }

        for (size_t k = 0; k < ksub; k++) {
            if (counts[k] > 0) {
                for (size_t d = 0; d < dsub; d++) {
                    codebook[k * dsub + d] = new_centroids[k * dsub + d] / counts[k];
                }
            }
        }

        gv_free(new_centroids);
        gv_free(counts);
    }

    gv_free(assignments);
}

static void pq_encode(const GV_PQIndex *idx, const float *data, uint8_t *codes) {
    if (idx->opq) {                       /* rotate into OPQ space before quantizing */
        opq_rotate(idx->opq, data, idx->rot_scratch);
        data = idx->rot_scratch;
    }
    for (size_t m_i = 0; m_i < idx->m; m_i++) {
        const float *subvec = &data[m_i * idx->dsub];
        const float *subcodebook = &idx->codebooks[m_i * idx->ksub * idx->dsub];

        float min_dist = FLT_MAX;
        uint8_t best_code = 0;

        for (size_t k = 0; k < idx->ksub; k++) {
            float dist = pq_subvec_distance_sq(subvec, &subcodebook[k * idx->dsub], idx->dsub);
            if (dist < min_dist) {
                min_dist = dist;
                best_code = (uint8_t)k;
            }
        }

        codes[m_i] = best_code;
    }
}

void *pq_create(size_t dimension, const GV_PQConfig *config) {
    if (dimension == 0) return NULL;

    GV_PQIndex *idx = (GV_PQIndex *)gv_calloc(1, sizeof(GV_PQIndex));
    if (!idx) return NULL;

    idx->dimension = dimension;

    if (config) {
        idx->m = config->m;
        idx->nbits = config->nbits;
        idx->train_iters = config->train_iters;
        idx->use_opq = config->use_opq;
    } else {
        idx->m = 8;
        idx->nbits = 8;
        idx->train_iters = 15;
    }

    if (idx->m == 0 || idx->nbits == 0 || idx->nbits > 8) {
        gv_free(idx);
        return NULL;
    }

    if (dimension % idx->m != 0) {
        gv_free(idx);
        return NULL;
    }

    idx->ksub = 1 << idx->nbits; /* 2^nbits */
    idx->dsub = dimension / idx->m;
    idx->trained = 0;

    idx->codebooks = (float *)gv_calloc(idx->m * idx->ksub * idx->dsub, sizeof(float));
    if (!idx->codebooks) {
        gv_free(idx);
        return NULL;
    }

    if (idx->use_opq) {
        idx->rot_scratch = (float *)gv_alloc(dimension * sizeof(float));
        if (!idx->rot_scratch) { gv_free(idx->codebooks); gv_free(idx); return NULL; }
    }

    idx->entry_capacity = 128;
    idx->entries = (GV_PQEntry *)gv_calloc(idx->entry_capacity, sizeof(GV_PQEntry));
    if (!idx->entries) {
        gv_free(idx->rot_scratch);
        gv_free(idx->codebooks);
        gv_free(idx);
        return NULL;
    }
    idx->entry_count = 0;

    return idx;
}

int pq_train(void *index, const float *data, size_t count) {
    if (!index || !data || count == 0) return -1;
    GV_PQIndex *idx = (GV_PQIndex *)index;

    /* OPQ: learn a rotation, then train codebooks on the rotated training set so
     * the sub-quantizers see balanced, axis-aligned variance. Encode/search apply
     * the same rotation, so ADC distances remain valid. */
    const float *train_data = data;
    float *rotated = NULL;
    if (idx->use_opq) {
        opq_free(idx->opq);
        idx->opq = opq_train(idx->dimension, idx->m, data, count);
        if (idx->opq) {
            rotated = (float *)gv_alloc(count * idx->dimension * sizeof(float));
            if (rotated) {
                for (size_t i = 0; i < count; i++)
                    opq_rotate(idx->opq, data + i * idx->dimension, rotated + i * idx->dimension);
                train_data = rotated;
            } else {
                /* Rotation-scratch OOM: drop OPQ entirely so the codebooks
                 * (trained on un-rotated `data`) stay consistent with encode/
                 * search, which rotate only when idx->opq != NULL. Otherwise
                 * codes would be built un-rotated but queried rotated -> garbage. */
                opq_free(idx->opq);
                idx->opq = NULL;
            }
        }
    }

    float *subvecs = (float *)gv_alloc(count * idx->dsub * sizeof(float));
    if (!subvecs) { gv_free(rotated); return -1; }

    for (size_t m_i = 0; m_i < idx->m; m_i++) {
        for (size_t i = 0; i < count; i++) {
            memcpy(&subvecs[i * idx->dsub],
                   &train_data[i * idx->dimension + m_i * idx->dsub],
                   idx->dsub * sizeof(float));
        }

        float *subcodebook = &idx->codebooks[m_i * idx->ksub * idx->dsub];
        pq_train_subquantizer(subcodebook, subvecs, count, idx->dsub, idx->ksub, idx->train_iters);
    }

    gv_free(subvecs);
    gv_free(rotated);
    idx->trained = 1;
    return 0;
}

int pq_insert(void *index, GV_Vector *vector) {
    if (!index || !vector) return -1;
    GV_PQIndex *idx = (GV_PQIndex *)index;

    if (!idx->trained) return -1;
    if (vector->dimension != idx->dimension) return -1;

    if (idx->entry_count >= idx->entry_capacity) {
        size_t new_capacity = idx->entry_capacity * 2;
        GV_PQEntry *new_entries = (GV_PQEntry *)gv_realloc(idx->entries, new_capacity * sizeof(GV_PQEntry));
        if (!new_entries) return -1;
        memset(&new_entries[idx->entry_capacity], 0, (new_capacity - idx->entry_capacity) * sizeof(GV_PQEntry));
        idx->entries = new_entries;
        idx->entry_capacity = new_capacity;
    }

    GV_PQEntry *entry = &idx->entries[idx->entry_count];

    entry->codes = (uint8_t *)gv_alloc(idx->m * sizeof(uint8_t));
    if (!entry->codes) return -1;

    pq_encode(idx, vector->data, entry->codes);

    entry->raw_data = (float *)gv_alloc(idx->dimension * sizeof(float));
    if (!entry->raw_data) {
        gv_free(entry->codes);
        return -1;
    }
    memcpy(entry->raw_data, vector->data, idx->dimension * sizeof(float));

    entry->metadata = vector->metadata;
    vector->metadata = NULL;

    entry->deleted = 0;
    entry->id = idx->entry_count;

    idx->entry_count++;

    vector_destroy(vector);
    return 0;
}

/** @brief Fill the m x ksub ADC table of squared sub-vector distances for @p query. */
static int pq_build_adc_table(const GV_PQIndex *idx, const GV_Vector *query, float *table) {
    const float *qdata = query->data;
    float *qrot = NULL;
    if (idx->opq) {
        qrot = (float *)gv_alloc(idx->dimension * sizeof(float));
        if (!qrot) return -1;
        opq_rotate(idx->opq, query->data, qrot);
        qdata = qrot;
    }
    for (size_t m_i = 0; m_i < idx->m; m_i++) {
        const float *query_subvec = &qdata[m_i * idx->dsub];
        const float *subcodebook = &idx->codebooks[m_i * idx->ksub * idx->dsub];
        for (size_t k_i = 0; k_i < idx->ksub; k_i++) {
            table[m_i * idx->ksub + k_i] =
                pq_subvec_distance_sq(query_subvec, &subcodebook[k_i * idx->dsub], idx->dsub);
        }
    }
    gv_free(qrot);
    return 0;
}

static float pq_adc_distance(const GV_PQIndex *idx, const float *table, size_t entry) {
    float d = 0.0f;
    const uint8_t *codes = idx->entries[entry].codes;
    for (size_t m_i = 0; m_i < idx->m; m_i++) d += table[m_i * idx->ksub + codes[m_i]];
    return d;
}

static int pq_entry_live(const GV_PQIndex *idx, size_t i, const char *filter_key,
                         const char *filter_value) {
    if (idx->entries[i].deleted) return 0;
    if (filter_key && filter_value && !metadata_match(idx->entries[i].metadata, filter_key, filter_value)) {
        return 0;
    }
    return 1;
}

static float pq_exact_distance(const GV_PQIndex *idx, size_t entry, const GV_Vector *query,
                               GV_DistanceType distance_type) {
    GV_Vector raw = { .data = idx->entries[entry].raw_data, .dimension = idx->dimension, .metadata = NULL };
    return distance(&raw, query, distance_type);
}

static void pq_emit_result(const GV_PQIndex *idx, size_t entry, float dist, GV_SearchResult *out) {
    GV_Vector *v = vector_create_from_data(idx->dimension, idx->entries[entry].raw_data);
    if (v) vector_apply_metadata(v, idx->entries[entry].metadata);
    out->vector = v;
    out->distance = dist;
    out->is_sparse = 0;
    out->sparse_vector = NULL;
    out->id = entry;
}

/** @brief k-NN over the PQ index, by ADC with exact rerank or by exact scan when @p exact is set. */
static int pq_knn_impl(void *index, const GV_Vector *query, size_t k, GV_SearchResult *results,
                       GV_DistanceType distance_type, const char *filter_key,
                       const char *filter_value, int exact) {
    if (!index || !query || !results) return -1;
    GV_PQIndex *idx = (GV_PQIndex *)index;

    if (query->dimension != idx->dimension || (unsigned)distance_type > GV_DISTANCE_JACCARD) return -1;
    if (k == 0) return 0;
    if (!idx->trained || idx->entry_count == 0) return 0;

    GV_PQHeapItem *candidates = (GV_PQHeapItem *)gv_alloc(k * sizeof(GV_PQHeapItem));
    if (!candidates) return -1;
    size_t cand_count = 0;

    if (exact) {
        for (size_t i = 0; i < idx->entry_count; i++) {
            if (!pq_entry_live(idx, i, filter_key, filter_value)) continue;
            float d = pq_exact_distance(idx, i, query, distance_type);
            if (isnan(d)) continue;
            pq_heap_push(candidates, &cand_count, k, (GV_PQHeapItem){d, i});
        }
    } else {
        float *distance_table = (float *)gv_alloc(idx->m * idx->ksub * sizeof(float));
        if (!distance_table || pq_build_adc_table(idx, query, distance_table) != 0) {
            gv_free(distance_table);
            gv_free(candidates);
            return -1;
        }
        size_t oversample_k = k * GV_PQ_RERANK_FACTOR;
        if (oversample_k > idx->entry_count) oversample_k = idx->entry_count;
        if (oversample_k < k) oversample_k = k;

        GV_PQHeapItem *heap = (GV_PQHeapItem *)gv_alloc(oversample_k * sizeof(GV_PQHeapItem));
        if (!heap) {
            gv_free(distance_table);
            gv_free(candidates);
            return -1;
        }
        size_t heap_size = 0;
        for (size_t i = 0; i < idx->entry_count; i++) {
            if (!pq_entry_live(idx, i, filter_key, filter_value)) continue;
            pq_heap_push(heap, &heap_size, oversample_k,
                         (GV_PQHeapItem){pq_adc_distance(idx, distance_table, i), i});
        }
        gv_free(distance_table);
        for (size_t i = 0; i < heap_size; i++) {
            float d = pq_exact_distance(idx, heap[i].idx, query, distance_type);
            pq_heap_push(candidates, &cand_count, k, (GV_PQHeapItem){d, heap[i].idx});
        }
        gv_free(heap);
    }
    qsort(candidates, cand_count, sizeof(GV_PQHeapItem), pq_item_cmp);

    int n = (int)(cand_count < k ? cand_count : k);
    for (int i = 0; i < n; i++) pq_emit_result(idx, candidates[i].idx, candidates[i].dist, &results[i]);
    gv_free(candidates);
    return n;
}

int pq_search(void *index, const GV_Vector *query, size_t k,
                 GV_SearchResult *results, GV_DistanceType distance_type,
                 const char *filter_key, const char *filter_value) {
    return pq_knn_impl(index, query, k, results, distance_type, filter_key, filter_value, 0);
}

int pq_search_exact(void *index, const GV_Vector *query, size_t k,
                    GV_SearchResult *results, GV_DistanceType distance_type,
                    const char *filter_key, const char *filter_value) {
    return pq_knn_impl(index, query, k, results, distance_type, filter_key, filter_value, 1);
}

/** @brief Range search over the PQ index, ADC-pruned unless @p exact is set. */
static int pq_range_impl(void *index, const GV_Vector *query, float radius,
                         GV_SearchResult *results, size_t max_results,
                         GV_DistanceType distance_type, const char *filter_key,
                         const char *filter_value, int exact) {
    if (!index || !query || !results || isnan(radius) ||
        (radius < 0.0f && distance_type != GV_DISTANCE_DOT_PRODUCT)) return -1;
    GV_PQIndex *idx = (GV_PQIndex *)index;

    if (query->dimension != idx->dimension || (unsigned)distance_type > GV_DISTANCE_JACCARD) return -1;
    if (max_results == 0) return 0;
    if (!idx->trained || idx->entry_count == 0) return 0;

    float *distance_table = NULL;
    int adc_prune = !exact && distance_type == GV_DISTANCE_EUCLIDEAN;
    if (adc_prune) {
        distance_table = (float *)gv_alloc(idx->m * idx->ksub * sizeof(float));
        if (!distance_table || pq_build_adc_table(idx, query, distance_table) != 0) {
            gv_free(distance_table);
            return -1;
        }
    }
    float slack = radius * 1.5f;

    size_t found = 0;
    for (size_t i = 0; i < idx->entry_count && found < max_results; i++) {
        if (!pq_entry_live(idx, i, filter_key, filter_value)) continue;
        if (adc_prune && pq_adc_distance(idx, distance_table, i) > slack * slack) continue;
        float exact_dist = pq_exact_distance(idx, i, query, distance_type);
        if (!(exact_dist <= radius)) continue;
        pq_emit_result(idx, i, exact_dist, &results[found]);
        if (!results[found].vector) continue;
        found++;
    }

    gv_free(distance_table);
    return (int)found;
}

int pq_range_search(void *index, const GV_Vector *query, float radius,
                       GV_SearchResult *results, size_t max_results,
                       GV_DistanceType distance_type,
                       const char *filter_key, const char *filter_value) {
    return pq_range_impl(index, query, radius, results, max_results, distance_type,
                         filter_key, filter_value, 0);
}

int pq_range_search_exact(void *index, const GV_Vector *query, float radius,
                          GV_SearchResult *results, size_t max_results,
                          GV_DistanceType distance_type,
                          const char *filter_key, const char *filter_value) {
    return pq_range_impl(index, query, radius, results, max_results, distance_type,
                         filter_key, filter_value, 1);
}

int pq_is_trained(const void *index) {
    if (!index) return 0;
    const GV_PQIndex *idx = (const GV_PQIndex *)index;
    return idx->trained;
}

size_t pq_count(const void *index) {
    if (!index) return 0;
    const GV_PQIndex *idx = (const GV_PQIndex *)index;
    size_t count = 0;
    for (size_t i = 0; i < idx->entry_count; i++) {
        if (!idx->entries[i].deleted) count++;
    }
    return count;
}

int pq_delete(void *index, size_t entry_index) {
    if (!index) return -1;
    GV_PQIndex *idx = (GV_PQIndex *)index;
    if (entry_index >= idx->entry_count) return -1;
    idx->entries[entry_index].deleted = 1;
    return 0;
}

int pq_update(void *index, size_t entry_index, const float *new_data, size_t dimension) {
    if (!index || !new_data) return -1;
    GV_PQIndex *idx = (GV_PQIndex *)index;

    if (!idx->trained) return -1;
    if (dimension != idx->dimension) return -1;
    if (entry_index >= idx->entry_count) return -1;
    if (idx->entries[entry_index].deleted) return -1;

    GV_PQEntry *entry = &idx->entries[entry_index];

    pq_encode(idx, new_data, entry->codes);
    memcpy(entry->raw_data, new_data, idx->dimension * sizeof(float));

    return 0;
}

int pq_save(const void *index, FILE *out, uint32_t version) {
    if (!index || !out) return -1;
    const GV_PQIndex *idx = (const GV_PQIndex *)index;
    (void)version;

    if (write_u32(out, (uint32_t)idx->dimension) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->m) != 0) return -1;
    if (write_u8(out, idx->nbits) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->train_iters) != 0) return -1;
    if (write_u32(out, (uint32_t)idx->trained) != 0) return -1;

    /* OPQ rotation: flag + dim×dim matrix so a reloaded index rotates identically. */
    uint32_t has_opq = (idx->opq != NULL) ? 1u : 0u;
    if (write_u32(out, has_opq) != 0) return -1;
    if (has_opq) {
        size_t rsz = idx->dimension * idx->dimension;
        if (fwrite(opq_matrix(idx->opq), sizeof(float), rsz, out) != rsz) return -1;
    }

    size_t codebook_size = idx->m * idx->ksub * idx->dsub;
    if (fwrite(idx->codebooks, sizeof(float), codebook_size, out) != codebook_size) return -1;

    if (idx->entry_count > UINT32_MAX || idx->dimension > UINT32_MAX) return -1;
    if (write_u32(out, (uint32_t)idx->entry_count) != 0) return -1;

    for (size_t i = 0; i < idx->entry_count; i++) {
        const GV_PQEntry *entry = &idx->entries[i];

        if (write_u32(out, (uint32_t)entry->deleted) != 0) return -1;
        if (write_u32(out, (uint32_t)entry->id) != 0) return -1;

        if (fwrite(entry->codes, sizeof(uint8_t), idx->m, out) != idx->m) return -1;

        if (fwrite(entry->raw_data, sizeof(float), idx->dimension, out) != idx->dimension) return -1;

        uint32_t meta_count = 0;
        GV_Metadata *cur = entry->metadata;
        while (cur) { meta_count++; cur = cur->next; }
        if (write_u32(out, meta_count) != 0) return -1;

        cur = entry->metadata;
        while (cur) {
            uint32_t klen = cur->key ? (uint32_t)strlen(cur->key) : 0;
            uint32_t vlen = cur->value ? (uint32_t)strlen(cur->value) : 0;
            if (write_str(out, cur->key ? cur->key : "", klen) != 0) return -1;
            if (write_str(out, cur->value ? cur->value : "", vlen) != 0) return -1;
            cur = cur->next;
        }
    }

    return 0;
}

int pq_load(void **index_ptr, FILE *in, size_t dimension, uint32_t version) {
    if (!index_ptr || !in) return -1;
    (void)version;

    uint32_t file_dim = 0, m = 0, train_iters = 0, trained = 0, entry_count = 0;
    uint8_t nbits = 0;

    if (read_u32(in, &file_dim) != 0) return -1;
    if (read_u32(in, &m) != 0) return -1;
    if (read_u8(in, &nbits) != 0) return -1;
    if (read_u32(in, &train_iters) != 0) return -1;
    if (read_u32(in, &trained) != 0) return -1;

    if (file_dim == 0 || (dimension != 0 && dimension != (size_t)file_dim)) return -1;
    if (trained > 1) return -1;

    GV_PQConfig config = {
        .m = (size_t)m,
        .nbits = nbits,
        .train_iters = (size_t)train_iters
    };

    void *index = pq_create((size_t)file_dim, &config);
    if (!index) return -1;

    GV_PQIndex *idx = (GV_PQIndex *)index;

    /* OPQ rotation (must precede codebooks, matching pq_save). */
    uint32_t has_opq = 0;
    if (read_u32(in, &has_opq) != 0) { pq_destroy(index); return -1; }
    if (has_opq) {
        size_t rsz = 0, rbytes = 0;
        if (has_opq != 1 || __builtin_mul_overflow((size_t)file_dim, (size_t)file_dim, &rsz) ||
            __builtin_mul_overflow(rsz, sizeof(float), &rbytes)) {
            pq_destroy(index);
            return -1;
        }
        float *R = (float *)gv_alloc(rbytes);
        if (!R || fread(R, sizeof(float), rsz, in) != rsz) { gv_free(R); pq_destroy(index); return -1; }
        idx->opq = opq_from_matrix((size_t)file_dim, R);
        gv_free(R);
        idx->use_opq = 1;
        if (!idx->rot_scratch) idx->rot_scratch = (float *)gv_alloc((size_t)file_dim * sizeof(float));
        if (!idx->opq || !idx->rot_scratch) { pq_destroy(index); return -1; }
    }

    size_t codebook_size = idx->m * idx->ksub * idx->dsub;
    if (fread(idx->codebooks, sizeof(float), codebook_size, in) != codebook_size) {
        pq_destroy(index);
        return -1;
    }

    idx->trained = (int)trained;

    if (read_u32(in, &entry_count) != 0) {
        pq_destroy(index);
        return -1;
    }

    if (entry_count > idx->entry_capacity) {
        size_t ebytes = 0;
        if (__builtin_mul_overflow((size_t)entry_count, sizeof(GV_PQEntry), &ebytes)) {
            pq_destroy(index);
            return -1;
        }
        GV_PQEntry *new_entries = (GV_PQEntry *)gv_realloc(idx->entries, ebytes);
        if (!new_entries) {
            pq_destroy(index);
            return -1;
        }
        memset(&new_entries[idx->entry_capacity], 0, (entry_count - idx->entry_capacity) * sizeof(GV_PQEntry));
        idx->entries = new_entries;
        idx->entry_capacity = entry_count;
    }

    for (uint32_t i = 0; i < entry_count; i++) {
        GV_PQEntry *entry = &idx->entries[i];
        /* Account for this entry NOW (the slot is zeroed, so its codes/raw_data/
         * metadata are NULL until set) so a mid-entry error path's pq_destroy
         * frees whatever was already allocated instead of leaking it. */
        idx->entry_count = i + 1;

        uint32_t deleted = 0, id = 0;
        if (read_u32(in, &deleted) != 0) { pq_destroy(index); return -1; }
        if (read_u32(in, &id) != 0) { pq_destroy(index); return -1; }

        if (deleted > 1) { pq_destroy(index); return -1; }
        entry->deleted = (int)deleted;
        entry->id = (size_t)id;

        entry->codes = (uint8_t *)gv_alloc(idx->m * sizeof(uint8_t));
        if (!entry->codes) { pq_destroy(index); return -1; }
        if (fread(entry->codes, sizeof(uint8_t), idx->m, in) != idx->m) {
            pq_destroy(index);
            return -1;
        }
        /* Validate each code against the codebook size (ksub). For nbits<8 a
         * corrupt/truncated file could hold a byte >= ksub, which later indexes
         * distance_table[m*ksub + code] / centroids out of bounds. */
        for (size_t c = 0; c < idx->m; c++) {
            if (entry->codes[c] >= idx->ksub) { pq_destroy(index); return -1; }
        }

        entry->raw_data = (float *)gv_alloc(idx->dimension * sizeof(float));
        if (!entry->raw_data) { pq_destroy(index); return -1; }
        if (fread(entry->raw_data, sizeof(float), idx->dimension, in) != idx->dimension) {
            pq_destroy(index);
            return -1;
        }

        uint32_t meta_count = 0;
        if (read_u32(in, &meta_count) != 0) { pq_destroy(index); return -1; }

        entry->metadata = NULL;
        for (uint32_t m_idx = 0; m_idx < meta_count; m_idx++) {
            uint32_t klen = 0, vlen = 0;
            char *key = NULL, *value = NULL;
            if (read_u32(in, &klen) != 0) { pq_destroy(index); return -1; }
            if (read_str(in, &key, klen) != 0) { pq_destroy(index); return -1; }
            if (read_u32(in, &vlen) != 0) { gv_free(key); pq_destroy(index); return -1; }
            if (read_str(in, &value, vlen) != 0) { gv_free(key); pq_destroy(index); return -1; }

            GV_Metadata *node = (GV_Metadata *)gv_alloc(sizeof(GV_Metadata));
            if (!node) { gv_free(key); gv_free(value); pq_destroy(index); return -1; }
            node->key = key;
            node->value = value;
            node->next = entry->metadata;
            entry->metadata = node;
        }

        /* entry_count already advanced to i+1 at the top of the loop. */
    }

    *index_ptr = index;
    return 0;
}

double pq_avg_quantization_error(const void *index) {
    const GV_PQIndex *idx = (const GV_PQIndex *)index;
    if (!idx || !idx->trained || idx->entry_count == 0) return -1.0;

    float *rot = idx->opq ? (float *)gv_alloc(idx->dimension * sizeof(float)) : NULL;
    double total = 0.0;
    size_t n = 0;
    for (size_t e = 0; e < idx->entry_count; e++) {
        if (idx->entries[e].deleted) continue;
        const float *v = idx->entries[e].raw_data;
        if (idx->opq) { opq_rotate(idx->opq, v, rot); v = rot; }
        double err = 0.0;
        for (size_t m_i = 0; m_i < idx->m; m_i++) {
            const float *subvec = &v[m_i * idx->dsub];
            const float *centroid = &idx->codebooks[m_i * idx->ksub * idx->dsub +
                                                     idx->entries[e].codes[m_i] * idx->dsub];
            err += pq_subvec_distance_sq(subvec, centroid, idx->dsub);
        }
        total += err;
        n++;
    }
    gv_free(rot);
    return n ? total / (double)n : -1.0;
}

void pq_destroy(void *index) {
    if (!index) return;
    GV_PQIndex *idx = (GV_PQIndex *)index;

    gv_free(idx->codebooks);
    opq_free(idx->opq);
    gv_free(idx->rot_scratch);

    for (size_t i = 0; i < idx->entry_count; i++) {
        gv_free(idx->entries[i].codes);
        gv_free(idx->entries[i].raw_data);
        metadata_free(idx->entries[i].metadata);
    }
    gv_free(idx->entries);

    gv_free(idx);
}

size_t pq_next_id(const void *index) {
    return index ? ((const GV_PQIndex *)index)->entry_count : 0;
}
