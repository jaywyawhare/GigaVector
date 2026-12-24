#ifndef GIGAVECTOR_GV_RECALL_H
#define GIGAVECTOR_GV_RECALL_H

#include <stddef.h>

#include "search/distance.h"
#include "storage/database.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double recall;   /**< Mean recall@k over all queries, in [0, 1]. */
    size_t queries;  /**< Number of queries evaluated. */
    size_t k;        /**< Neighbours requested per query (clamped to vector count). */
} GV_RecallReport;

/**
 * @brief Mean recall@k of db_search against a brute-force scan of the live vectors.
 * @param db      Database to evaluate; must be non-NULL and non-empty.
 * @param queries Row-major query matrix of @p nq × @p dim floats.
 * @param nq      Number of queries (> 0).
 * @param dim     Query dimension (must equal the database dimension).
 * @param k       Neighbours per query (> 0; clamped to the stored vector count).
 * @param metric  Distance metric to use for both ground truth and ANN.
 * @param out     Output report; must be non-NULL.
 * @return 0 on success, -1 on invalid arguments or an empty database.
 */
int db_evaluate_recall(const GV_Database *db, const float *queries, size_t nq,
                       size_t dim, size_t k, GV_DistanceType metric,
                       GV_RecallReport *out);

#ifdef __cplusplus
}
#endif

#endif
