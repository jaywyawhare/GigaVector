#ifndef GIGAVECTOR_GV_HYBRID_SEARCH_H
#define GIGAVECTOR_GV_HYBRID_SEARCH_H

#include <stddef.h>
#include <stdint.h>

#include "core/types.h"
#include "search/distance.h"
#include "multimodal/bm25.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file hybrid_search.h
 * @brief Hybrid search combining vector similarity and BM25 text relevance.
 *
 * Provides fusion algorithms to combine dense vector search with sparse
 * text search for improved retrieval quality.
 */

struct GV_Database;
typedef struct GV_Database GV_Database;

typedef enum {
    GV_FUSION_LINEAR = 0,           /**< Weighted linear combination. */
    GV_FUSION_RRF = 1,              /**< Reciprocal Rank Fusion. */
    GV_FUSION_WEIGHTED_RRF = 2,     /**< RRF with custom weights. */
    GV_FUSION_DBSF = 3              /**< Distribution-based score fusion. */
} GV_FusionType;

typedef struct {
    GV_FusionType fusion_type;      /**< Score fusion method (default: LINEAR). */
    double vector_weight;           /**< Weight for vector scores (default: 0.5). */
    double text_weight;             /**< Weight for text scores (default: 0.5). */
    double rrf_k;                   /**< RRF constant k (default: 60). */
    GV_DistanceType distance_type;  /**< Vector distance metric (default: COSINE). */
    size_t prefetch_k;              /**< Results to fetch from each source (default: k*3). */
} GV_HybridConfig;

typedef struct {
    size_t vector_index;            /**< Vector/Document index. */
    double combined_score;          /**< Combined fusion score. */
    double vector_score;            /**< Original vector similarity score. */
    double text_score;              /**< Original BM25 text score. */
    size_t vector_rank;             /**< Rank from vector search (0 if not found). */
    size_t text_rank;               /**< Rank from text search (0 if not found). */
} GV_HybridResult;

typedef struct {
    size_t vector_candidates;       /**< Candidates the vector search returned. */
    size_t text_candidates;         /**< Candidates the text search returned. */
    size_t unique_candidates;       /**< Unique candidates after merge. */
    double vector_search_time_ms;   /**< Vector search time. */
    double text_search_time_ms;     /**< Text search time. */
    double fusion_time_ms;          /**< Fusion time. */
    double total_time_ms;           /**< Total search time. */
} GV_HybridStats;

typedef struct GV_HybridSearcher GV_HybridSearcher;

/**
 * @brief Set the defaults: linear fusion, weights 0.5 and 0.5, rrf_k 60, cosine, prefetch_k 0 (k * 3).
 *
 * @param config Configuration to initialize.
 */
void hybrid_config_init(GV_HybridConfig *config);

/**
 * @brief Create a hybrid searcher.
 *
 * @param db Vector database.
 * @param bm25 BM25 text index over the row numbers of @p db, or NULL to use the text index the database
 *             owns (db_text_enable()), which follows deletes and compaction by itself.
 * @param config Hybrid configuration (NULL for defaults).
 * @return Hybrid searcher instance, or NULL on error (also without any text index).
 */
GV_HybridSearcher *hybrid_create(GV_Database *db, GV_BM25Index *bm25,
                                     const GV_HybridConfig *config);

/**
 * @brief Destroy a hybrid searcher.
 *
 * Does not destroy the underlying database or BM25 index.
 *
 * @param searcher Hybrid searcher instance (safe to call with NULL).
 */
void hybrid_destroy(GV_HybridSearcher *searcher);

/**
 * @brief Perform hybrid search with vector and text query.
 *
 * @param searcher Hybrid searcher.
 * @param query_vector Query vector (can be NULL for text-only).
 * @param query_text Query text (can be NULL for vector-only).
 * @param k Number of results to return.
 * @param results Output results array (must be pre-allocated with k elements).
 * @return Number of results found, or -1 on error (also when BM25 is stale after a compaction).
 */
int hybrid_search(GV_HybridSearcher *searcher, const float *query_vector,
                     const char *query_text, size_t k, GV_HybridResult *results);

/**
 * @brief Perform hybrid search with statistics.
 *
 * @param searcher Hybrid searcher.
 * @param query_vector Query vector.
 * @param query_text Query text.
 * @param k Number of results.
 * @param results Output results array.
 * @param stats Output statistics.
 * @return Number of results found, or -1 on error.
 */
int hybrid_search_with_stats(GV_HybridSearcher *searcher, const float *query_vector,
                                 const char *query_text, size_t k,
                                 GV_HybridResult *results, GV_HybridStats *stats);

/**
 * @brief Hybrid search over the rows that pass a filter.
 *
 * Both sides apply the filter before ranking, and rows the vector index misses are found by an exact scan, so a
 * query with a vector returns k rows whenever k rows match.
 * @param opts Text matching options and an optional row filter that also applies to the vector side (NULL for defaults).
 * @param filter_expr Metadata filter as in db_search_with_filter_expr() (NULL for none).
 * @param stats Output statistics (NULL if not needed).
 * @return Number of results found, or -1 on error.
 */
int hybrid_search_opts(GV_HybridSearcher *searcher, const float *query_vector, const char *query_text, size_t k,
                       const GV_TextSearchOptions *opts, const char *filter_expr, GV_HybridResult *results,
                       GV_HybridStats *stats);

/**
 * @brief Bind @p searcher to a BM25 index built against the database's current slot numbering.
 * @return 0 on success, -1 on NULL arguments.
 */
int hybrid_set_bm25(GV_HybridSearcher *searcher, GV_BM25Index *bm25);

/**
 * @brief Perform vector-only search through hybrid searcher.
 *
 * @param searcher Hybrid searcher.
 * @param query_vector Query vector.
 * @param k Number of results.
 * @param results Output results array.
 * @return Number of results found, or -1 on error.
 */
int hybrid_search_vector_only(GV_HybridSearcher *searcher, const float *query_vector,
                                  size_t k, GV_HybridResult *results);

/**
 * @brief Perform text-only search through hybrid searcher.
 *
 * @param searcher Hybrid searcher.
 * @param query_text Query text.
 * @param k Number of results.
 * @param results Output results array.
 * @return Number of results found, or -1 on error.
 */
int hybrid_search_text_only(GV_HybridSearcher *searcher, const char *query_text,
                                size_t k, GV_HybridResult *results);

/**
 * @brief Update hybrid configuration.
 *
 * @param searcher Hybrid searcher.
 * @param config New configuration.
 * @return 0 on success, -1 on error.
 */
int hybrid_set_config(GV_HybridSearcher *searcher, const GV_HybridConfig *config);

/**
 * @brief Get current hybrid configuration.
 *
 * @param searcher Hybrid searcher.
 * @param config Output configuration.
 * @return 0 on success, -1 on error.
 */
int hybrid_get_config(const GV_HybridSearcher *searcher, GV_HybridConfig *config);

/**
 * @brief Set fusion weights.
 *
 * Convenience function to update weights without full config.
 * Weights will be normalized to sum to 1.0.
 *
 * @param searcher Hybrid searcher.
 * @param vector_weight Weight for vector scores.
 * @param text_weight Weight for text scores.
 * @return 0 on success, -1 on error.
 */
int hybrid_set_weights(GV_HybridSearcher *searcher, double vector_weight,
                           double text_weight);

/**
 * @brief Compute linear fusion score.
 *
 * @param vector_score Normalized vector score (0-1).
 * @param text_score Normalized text score (0-1).
 * @param vector_weight Vector weight.
 * @param text_weight Text weight.
 * @return Combined score.
 */
double hybrid_linear_fusion(double vector_score, double text_score,
                                double vector_weight, double text_weight);

/**
 * @brief Compute RRF (Reciprocal Rank Fusion) score.
 *
 * @param vector_rank Rank from vector search (1-based, 0 if not found).
 * @param text_rank Rank from text search (1-based, 0 if not found).
 * @param k RRF constant (typically 60).
 * @return Combined RRF score.
 */
double hybrid_rrf_fusion(size_t vector_rank, size_t text_rank, double k);

/**
 * @brief Normalize a score to 0-1 range.
 *
 * @param score Raw score.
 * @param min_score Minimum score in result set.
 * @param max_score Maximum score in result set.
 * @return Normalized score (0-1).
 */
double hybrid_normalize_score(double score, double min_score, double max_score);

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_GV_HYBRID_SEARCH_H */
