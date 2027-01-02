#ifndef GIGAVECTOR_GV_HNSW_FILTERED_H
#define GIGAVECTOR_GV_HNSW_FILTERED_H

#include <stddef.h>
#include <stdint.h>
#include "core/id_bitmap.h"
#include "search/distance.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GV_HNSW_FILTER_INDEX_METRIC ((GV_DistanceType)-1)

typedef struct {
    size_t k;
    GV_DistanceType distance_type; /**< GV_HNSW_FILTER_INDEX_METRIC ranks by the index metric */
    size_t ef_search;
    size_t max_candidates;
} GV_HNSWFilteredConfig;

/** @brief k-NN restricted to rows in @p allowed_set (NULL = all); returns the count or -1. */
int gv_hnsw_search_filtered(void *index, const float *query, size_t dimension,
                            size_t k, const GV_IdBitmap *allowed_set,
                            GV_SearchResult *results,
                            const GV_HNSWFilteredConfig *config);

int gv_hnsw_range_search_filtered(void *index, const float *query, size_t dimension,
                                  float radius, const GV_IdBitmap *allowed_set,
                                  GV_SearchResult *results, size_t max_results,
                                  const GV_HNSWFilteredConfig *config);

/**
 * @brief k-NN returning ids and distances only (result vectors stay NULL).
 * @return number of results written, or -1 on error.
 */
int gv_hnsw_search_ids(void *index, const float *query, size_t dimension, size_t k,
                       size_t ef, GV_DistanceType distance_type, const GV_IdBitmap *allowed,
                       GV_SearchResult *results);

/**
 * @brief Unfiltered k-NN for @p nq queries at once, sharing the reading of rows between them.
 *
 * Scans clusters of rows instead of walking the graph, over as many rows as it takes to match the recall of a
 * walk with @p ef. Needs shared access; runs on the search worker pool.
 * @param results nq * k zeroed entries; query i's hits start at i * k, ids and distances only.
 * @param counts Hits of each query.
 * @return 0 when answered, 1 when separate searches are the better choice, -1 on error.
 */
int gv_hnsw_search_batch_ids(void *index, const float *queries, size_t nq, size_t k, size_t ef,
                             GV_DistanceType distance_type, GV_SearchResult *results, int *counts);

#ifdef __cplusplus
}
#endif
#endif
