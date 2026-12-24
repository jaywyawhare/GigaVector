#ifndef GIGAVECTOR_INDEX_IVF_PARALLEL_H
#define GIGAVECTOR_INDEX_IVF_PARALLEL_H

#include <stddef.h>

/**
 * @brief Train @p nlist centroids on the shared worker pool.
 *
 * Small problems go to ivf_train_centroids. Larger ones start from a two-level clustering and finish
 * with at most @p iters full Lloyd iterations, stopping early once few rows change their centroid.
 *
 * @return 0 on success, -1 on OOM or invalid arguments.
 */
int ivf_train_centroids_parallel(const float *data, size_t count, size_t dim, size_t nlist, size_t iters,
                                 float *out_centroids);

/** @brief Nearest centroid (L2) of each row of @p data, computed on the shared worker pool. */
void ivf_assign_parallel(const float *data, size_t count, size_t dim, const float *centroids, size_t nlist,
                         int *assign);

#endif
