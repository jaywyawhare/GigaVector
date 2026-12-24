#ifndef GIGAVECTOR_GV_SCORE_THRESHOLD_H
#define GIGAVECTOR_GV_SCORE_THRESHOLD_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct GV_Database GV_Database;

typedef struct {
    size_t index;
    float distance;
} GV_ThresholdResult;

/**
 * @brief k-NN search that returns only results with distance <= @p score_threshold, whatever the metric.
 * @param db Database to search.
 * @param query_data Query vector.
 * @param k Maximum results to return.
 * @param distance_type Distance metric.
 * @param score_threshold Maximum distance_compute(or minimum similarity) threshold.
 * @param results Output array of at least k elements.
 * @return Number of results passing threshold (0 to k), or -1 on error.
 */
int db_search_with_threshold(const void *db, const float *query_data, size_t k,
                                 int distance_type, float score_threshold,
                                 GV_ThresholdResult *results);

/**
 * Apply threshold filter to existing search results in-place.
 * Returns new count after filtering.
 */
size_t threshold_filter(GV_ThresholdResult *results, size_t count,
                            float threshold, int distance_type);

/**
 * @brief Count how many ascending @p distances to keep before the @p jumps-th sharp relevance drop.
 * @return Number to keep; @p count when there is no such drop.
 */
size_t gv_autocut(const float *distances, size_t count, int jumps);

/** @brief 1 when distance <= threshold; cosine and dot product distances are already "lower is closer". */
int threshold_passes(float distance, float threshold, int distance_type);

#ifdef __cplusplus
}
#endif
#endif
