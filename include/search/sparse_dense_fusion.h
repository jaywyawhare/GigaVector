#ifndef GIGAVECTOR_GV_SPARSE_DENSE_FUSION_H
#define GIGAVECTOR_GV_SPARSE_DENSE_FUSION_H

#include <stddef.h>
#include <stdint.h>
#include "search/distance.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file sparse_dense_fusion.h
 * @brief Learned sparse + dense vector fusion for hybrid retrieval.
 *
 * Combines results from a learned sparse index (SPLADE-style) with a dense
 * vector index (HNSW, flat, etc.) using configurable fusion strategies.
 */

typedef enum {
    GV_SPARSE_DENSE_FUSION_RRF,          /**< Reciprocal Rank Fusion. */
    GV_SPARSE_DENSE_FUSION_WEIGHTED_RRF, /**< Weighted RRF with separate sparse/dense weights. */
    GV_SPARSE_DENSE_FUSION_LINEAR,       /**< Linear combination of normalised scores. */
    GV_SPARSE_DENSE_FUSION_CONVEX        /**< Convex combination: alpha*dense + (1-alpha)*sparse. */
} GV_SparseDenseFusionType;

typedef struct {
    GV_SparseDenseFusionType type;   /**< Fusion strategy. */
    float sparse_weight;             /**< Weight for sparse results (default 0.5). */
    float dense_weight;              /**< Weight for dense results (default 0.5). */
    int   rrf_k;                     /**< RRF constant k (default 60). */
    int   inputs_are_distances;      /**< Non-zero when inputs are lower-is-better distances. */
    GV_DistanceType dense_metric;    /**< Metric of the dense distances (default EUCLIDEAN). */
    uint64_t sparse_epoch;           /**< db_compaction_epoch() when the sparse index was built; GV_SPARSE_EPOCH_UNCHECKED (default) skips the check. */
} GV_SparseDenseFusionConfig;

/** Sentinel for GV_SparseDenseFusionConfig.sparse_epoch: do not verify slot numbering. */
#define GV_SPARSE_EPOCH_UNCHECKED UINT64_MAX

/**
 * @brief Initialise a fusion config with sensible defaults.
 *
 * Defaults: RRF, sparse_weight 0.5, dense_weight 0.5, rrf_k 60.
 *
 * @param config Configuration to initialise.
 */
void sparse_dense_fusion_config_init(GV_SparseDenseFusionConfig *config);

/**
 * @brief Fuse sparse and dense search results into a unified ranking.
 *
 *
 * @param sparse_results  Sparse search results (sorted by score desc).
 * @param sparse_count    Number of sparse results.
 * @param dense_results   Dense search results (sorted by score desc).
 * @param dense_count     Number of dense results.
 * @param fused           Output fused results (pre-allocated, capacity >= max_fused).
 * @param max_fused       Capacity of fused array.
 * @param config          Fusion configuration (NULL for defaults).
 * @return Number of fused results written, or -1 on error.
 */
int sparse_dense_fuse(const GV_SearchResult *sparse_results, size_t sparse_count,
                      const GV_SearchResult *dense_results, size_t dense_count,
                      GV_SearchResult *fused, size_t max_fused,
                      const GV_SparseDenseFusionConfig *config);

/**
 * @brief Convenience: run a learned-sparse and a dense search, then fuse.
 *
 * @param sparse_index    GV_LearnedSparseIndex handle (may be NULL to skip the sparse leg).
 * @param dense_index     GV_Database handle (may be NULL to skip the dense leg).
 * @param sparse_terms    Vocabulary token ids as decimal strings.
 * @param sparse_weights  Learned weight of each term.
 * @param sparse_term_count Number of terms.
 * @param dense_query     Dense query vector.
 * @param dimension       Dense query dimension (must match the database).
 * @param k               Number of final results desired.
 * @param fused           Output (>= k elements); distance is the negated fused score.
 * @param config          Fusion configuration (NULL for defaults). When config->sparse_epoch is
 *                        set, the call fails with -1 if the database compacted since then
 *                        (learned-sparse doc indices are slot indices).
 * @return Number of results written, or -1 on error.
 */
int sparse_dense_search(void *sparse_index, void *dense_index,
                        const char **sparse_terms, const float *sparse_weights,
                        size_t sparse_term_count,
                        const float *dense_query, size_t dimension,
                        size_t k, GV_SearchResult *fused,
                        const GV_SparseDenseFusionConfig *config);

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_GV_SPARSE_DENSE_FUSION_H */
