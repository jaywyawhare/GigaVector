/**
 * @file mmr.c
 * @brief Maximal Marginal Relevance (MMR) reranking implementation.
 *
 * MMR iteratively selects results that balance relevance to the query against
 * diversity (dissimilarity to already-selected items):
 *
 *   score = lambda * relevance(d, q) - (1 - lambda) * max_similarity(d, S)
 *
 * where S is the set of documents already selected.
 */

#include "search/mmr.h"
#include "core/memory.h"
#include "search/distance.h"
#include "core/scope.h"
#include "storage/database.h"
#include "storage/db_index_ops.h"
#include "core/types.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

static const GV_MMRConfig DEFAULT_CONFIG = {
    .lambda        = 0.7f,
    .distance_type = 1       /* GV_DISTANCE_COSINE */
};

void mmr_config_init(GV_MMRConfig *config) {
    if (!config) return;
    *config = DEFAULT_CONFIG;
}

/**
 * @brief Normalise an array of similarity scores to [0, 1] using min-max scaling.
 *
 * If all values are identical, they are set to 1.0.
 */
static void normalize_scores(float *scores, size_t count) {
    if (count == 0) return;

    float min_val = scores[0];
    float max_val = scores[0];
    for (size_t i = 1; i < count; i++) {
        if (scores[i] < min_val) min_val = scores[i];
        if (scores[i] > max_val) max_val = scores[i];
    }

    float range = max_val - min_val;
    if (range < 1e-12f) {
        /* All scores are effectively equal */
        for (size_t i = 0; i < count; i++) {
            scores[i] = 1.0f;
        }
        return;
    }

    for (size_t i = 0; i < count; i++) {
        scores[i] = (scores[i] - min_val) / range;
    }
}

static int mmr_rerank_impl(const float *query, size_t dimension,
                           const float *candidates, const size_t *candidate_indices,
                           const float *candidate_distances, size_t candidate_count,
                           size_t k, const GV_MMRConfig *config,
                           GV_MMRResult *results) {
    /* Argument validation */
    if (!query || !candidates || !candidate_indices || !candidate_distances || !results) {
        return -1;
    }
    if (dimension == 0 || candidate_count == 0 || k == 0) {
        return -1;
    }

    GV_MMRConfig cfg;
    if (config) {
        cfg = *config;
    } else {
        cfg = DEFAULT_CONFIG;
    }

    /* Clamp lambda to [0, 1] */
    if (cfg.lambda < 0.0f) cfg.lambda = 0.0f;
    if (cfg.lambda > 1.0f) cfg.lambda = 1.0f;

    GV_DistanceType dist_type = (GV_DistanceType)cfg.distance_type;

    /* Limit k to candidate_count */
    if (k > candidate_count) k = candidate_count;

    /* Compute and normalise relevance scores */
    int relevance_on_heap = 0;
    float *relevance = (float *)gv_tls_alloc_or_heap(
        candidate_count * sizeof(float), sizeof(float), &relevance_on_heap);
    if (!relevance) return -1;

    for (size_t i = 0; i < candidate_count; i++) {
        relevance[i] = gv_distance_to_similarity(candidate_distances[i], dist_type);
    }
    normalize_scores(relevance, candidate_count);

    int scratch_on_heap = 0;
    float *scratch = (float *)gv_tls_calloc_or_heap(
        candidate_count * 3, sizeof(float), &scratch_on_heap);
    if (!scratch) {
        gv_tls_free_or_heap(relevance, relevance_on_heap);
        return -1;
    }
    float *max_sim = scratch;
    float *norms = scratch + candidate_count;
    float *picked = norms + candidate_count;
    int cosine = dist_type == GV_DISTANCE_COSINE;
    if (cosine) {
        for (size_t i = 0; i < candidate_count; i++) {
            const float *v = candidates + i * dimension;
            norms[i] = sqrtf(-gv_distance_raw(v, v, dimension, GV_DISTANCE_DOT_PRODUCT));
        }
    }

    size_t selected_count = 0;
    for (; selected_count < k; selected_count++) {
        float best_mmr = -FLT_MAX;
        size_t best_idx = 0;
        int found = 0;
        for (size_t i = 0; i < candidate_count; i++) {
            if (picked[i] != 0.0f) continue;
            float mmr = cfg.lambda * relevance[i] - (1.0f - cfg.lambda) * max_sim[i];
            if (!found || mmr > best_mmr) {
                best_mmr = mmr;
                best_idx = i;
                found = 1;
            }
        }
        if (!found) break;

        picked[best_idx] = 1.0f;
        results[selected_count].index     = candidate_indices[best_idx];
        results[selected_count].score     = best_mmr;
        results[selected_count].relevance = relevance[best_idx];
        results[selected_count].diversity = 1.0f - max_sim[best_idx];

        const float *vec_s = candidates + best_idx * dimension;
        for (size_t i = 0; i < candidate_count; i++) {
            if (picked[i] != 0.0f) continue;
            const float *vec_i = candidates + i * dimension;
            float dist;
            if (cosine) {
                float denom = norms[i] * norms[best_idx];
                dist = denom == 0.0f ? 1.0f
                     : 1.0f + gv_distance_raw(vec_i, vec_s, dimension, GV_DISTANCE_DOT_PRODUCT) / denom;
            } else {
                dist = gv_distance_raw(vec_i, vec_s, dimension, dist_type);
            }
            float sim = gv_distance_to_similarity(dist, dist_type);
            if (sim > max_sim[i]) max_sim[i] = sim;
        }
    }

    gv_tls_free_or_heap(relevance, relevance_on_heap);
    gv_tls_free_or_heap(scratch, scratch_on_heap);

    return (int)selected_count;
}

int mmr_rerank(const float *query, size_t dimension,
                  const float *candidates, const size_t *candidate_indices,
                  const float *candidate_distances, size_t candidate_count,
                  size_t k, const GV_MMRConfig *config,
                  GV_MMRResult *results) {
    size_t mark = gv_tls_arena_mark();
    int rc = mmr_rerank_impl(query, dimension, candidates, candidate_indices,
                             candidate_distances, candidate_count, k, config, results);
    gv_tls_arena_rewind(mark);
    return rc;
}

static int mmr_search_impl(const void *db_ptr, const float *query, size_t dimension,
                           size_t k, size_t oversample, const GV_MMRConfig *config,
                           GV_MMRResult *results) {
    /* Argument validation */
    const GV_Database *db = (const GV_Database *)db_ptr;
    if (!db || !query || !results) return -1;
    if (dimension == 0 || k == 0) return -1;
    if (dimension != database_dimension(db)) return -1;

    GV_MMRConfig cfg;
    if (config) {
        cfg = *config;
    } else {
        cfg = DEFAULT_CONFIG;
    }

    /* Ensure a sane oversample factor */
    if (oversample < 1) oversample = 1;

    size_t fetch_k = k * oversample;
    if (fetch_k / oversample != k) fetch_k = k;

    GV_SearchResult *search_res =
        (GV_SearchResult *)gv_calloc(fetch_k, sizeof(GV_SearchResult));
    if (!search_res) return -1;

    int found = db_search_ids(db, query, fetch_k, search_res, (GV_DistanceType)cfg.distance_type);
    if (found <= 0) {
        gv_free(search_res);
        return (found == 0) ? 0 : -1;
    }

    size_t candidate_count = (size_t)found;

    int vec_on_heap = 0;
    int idx_on_heap = 0;
    int dist_on_heap = 0;
    int ok_on_heap = 0;
    float *cand_vectors = (float *)gv_tls_alloc_or_heap(
        candidate_count * dimension * sizeof(float), sizeof(float), &vec_on_heap);
    size_t *cand_indices = (size_t *)gv_tls_alloc_or_heap(
        candidate_count * sizeof(size_t), sizeof(size_t), &idx_on_heap);
    float *cand_distances = (float *)gv_tls_alloc_or_heap(
        candidate_count * sizeof(float), sizeof(float), &dist_on_heap);
    unsigned char *cand_ok = (unsigned char *)gv_tls_alloc_or_heap(
        candidate_count, 1, &ok_on_heap);

    int rc = -1;
    size_t valid = 0;
    if (cand_vectors && cand_indices && cand_distances && cand_ok) {
        for (size_t i = 0; i < candidate_count; i++) {
            cand_indices[i] = search_res[i].id;
            cand_distances[i] = search_res[i].distance;
        }
        if (db_copy_vectors(db, cand_indices, candidate_count, cand_vectors, cand_ok) == 0) {
            for (size_t i = 0; i < candidate_count; i++) {
                if (!cand_ok[i]) continue;
                if (valid != i) {
                    memcpy(cand_vectors + valid * dimension, cand_vectors + i * dimension,
                           dimension * sizeof(float));
                    cand_indices[valid] = cand_indices[i];
                    cand_distances[valid] = cand_distances[i];
                }
                valid++;
            }
            rc = 0;
        }
    }
    gv_free(search_res);

    if (rc != 0 || valid == 0) {
        gv_tls_free_or_heap(cand_vectors, vec_on_heap);
        gv_tls_free_or_heap(cand_indices, idx_on_heap);
        gv_tls_free_or_heap(cand_distances, dist_on_heap);
        gv_tls_free_or_heap(cand_ok, ok_on_heap);
        return rc;
    }

    /* Apply MMR reranking */
    int result_count = mmr_rerank_impl(query, dimension,
                                     cand_vectors, cand_indices,
                                     cand_distances, valid,
                                     k, &cfg, results);

    gv_tls_free_or_heap(cand_vectors, vec_on_heap);
    gv_tls_free_or_heap(cand_indices, idx_on_heap);
    gv_tls_free_or_heap(cand_distances, dist_on_heap);
    gv_tls_free_or_heap(cand_ok, ok_on_heap);

    return result_count;
}

int mmr_search(const void *db_ptr, const float *query, size_t dimension,
                  size_t k, size_t oversample, const GV_MMRConfig *config,
                  GV_MMRResult *results) {
    size_t mark = gv_tls_arena_mark();
    int rc = mmr_search_impl(db_ptr, query, dimension, k, oversample, config, results);
    gv_tls_arena_rewind(mark);
    return rc;
}
