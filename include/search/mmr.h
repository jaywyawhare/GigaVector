/**
 * @file mmr.h
 * @brief Maximal Marginal Relevance (MMR) reranking for diversity-aware search.
 *
 * score = lambda * relevance(d, q) - (1 - lambda) * max_similarity(d, S), where S is the set already selected.
 */

#ifndef GIGAVECTOR_GV_MMR_H
#define GIGAVECTOR_GV_MMR_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GV_Database GV_Database;

typedef struct {
    float lambda;       /**< Trade-off: 0.0 = full diversity, 1.0 = full relevance (default: 0.7). */
    int distance_type;  /**< Distance metric (GV_DistanceType value, default: GV_DISTANCE_COSINE). */
} GV_MMRConfig;

typedef struct {
    size_t index;       /**< Original candidate index (from candidate_indices). */
    float score;        /**< Combined MMR score. */
    float relevance;    /**< Relevance component (similarity to query). */
    float diversity;    /**< Diversity component (dissimilarity to selected set). */
} GV_MMRResult;

/**
 * @brief Initialize an MMR configuration with default values.
 *
 * Sets lambda to 0.7 and distance_type to GV_DISTANCE_COSINE (1).
 *
 * @param config Configuration to initialize; must be non-NULL.
 */
void mmr_config_init(GV_MMRConfig *config);

/**
 * @brief Pick up to @p k candidates by MMR; distances are normalised to [0, 1] first.
 * @param query               Query vector data (dimension floats).
 * @param dimension           Number of components in each vector.
 * @param candidates          Contiguous candidate vector data
 *                            (candidate_count * dimension floats).
 * @param candidate_indices   Original database indices for each candidate.
 * @param candidate_distances Pre-computed distances from the query for each candidate.
 * @param candidate_count     Number of candidates.
 * @param k                   Number of results to select (<= candidate_count).
 * @param config              MMR configuration; NULL to use defaults.
 * @param results             Output array of at least @p k elements.
 * @return Number of results written (0 to k), or -1 on error.
 */
int mmr_rerank(const float *query, size_t dimension,
                  const float *candidates, const size_t *candidate_indices,
                  const float *candidate_distances, size_t candidate_count,
                  size_t k, const GV_MMRConfig *config,
                  GV_MMRResult *results);

/**
 * @brief k-NN search for @p k * @p oversample candidates followed by mmr_rerank().
 * @param db        Database to search; must be non-NULL.
 * @param query     Query vector data (dimension floats).
 * @param dimension Number of components in the query; must match db dimension.
 * @param k         Number of diverse results to return.
 * @param oversample Oversampling factor (e.g. 4 fetches 4*k candidates).
 * @param config    MMR configuration; NULL to use defaults.
 * @param results   Output array of at least @p k elements.
 * @return Number of results written (0 to k), or -1 on error.
 */
int mmr_search(const void *db, const float *query, size_t dimension,
                  size_t k, size_t oversample, const GV_MMRConfig *config,
                  GV_MMRResult *results);

#ifdef __cplusplus
}
#endif

#endif
