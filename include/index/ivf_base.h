#ifndef GIGAVECTOR_INDEX_IVF_BASE_H
#define GIGAVECTOR_INDEX_IVF_BASE_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include "core/types.h"
#include "search/distance.h"

/** @brief Write the nearest (L2) centroid of each of the @p count rows of @p data to @p assign. */
void ivf_assign_to_list(const float *data, size_t count, size_t dim,
                        const float *centroids, size_t nlist, int *assign);

/** @brief Index of the centroid nearest @p vec (L2). */
size_t ivf_nearest_centroid(const float *vec, const float *centroids,
                            size_t nlist, size_t dim);

/**
 * @brief Train @p nlist centroids with k-means++ seeding and @p iters Lloyd iterations.
 * @return 0 on success, -1 on OOM or invalid arguments.
 */
int ivf_train_centroids(const float *data, size_t count, size_t dim,
                        size_t nlist, size_t iters, float *out_centroids);

/**
 * @brief Copy @p data into a gv_alloc'd buffer, L2-normalising rows when @p use_cosine is set.
 * @return The caller-owned buffer, or NULL on OOM/overflow.
 */
float *ivf_prepare_training_buffer(const float *data, size_t count, size_t dim,
                                   int use_cosine);

/* Serialize one inverted-list entry to `out`: id, deleted flag, `dim` floats of
   vector data, then write_metadata(). For variants that store raw floats;
   quantizing variants write their payload then call write_metadata() directly. */
int ivf_write_entry(FILE *out, size_t id, int deleted, const GV_Vector *vec, size_t dim);

/* Populate a GV_SearchResult from an inverted-list entry's stored vector: deep-
   copies `vec` (data + metadata) into out->vector, and sets distance/id/flags.
   Shared by the IVF variants' result assembly. */
void ivf_fill_result(GV_SearchResult *out, const GV_Vector *vec, size_t id, float dist);

/** @brief Store a*b in *out; returns 0, or -1 on size_t overflow. */
int ivf_mul_size(size_t a, size_t b, size_t *out);

/** @brief Store a*b*c in *out; returns 0, or -1 on size_t overflow. */
int ivf_mul3_size(size_t a, size_t b, size_t c, size_t *out);

/** @brief Check that the rest of @p in can hold @p nlist list headers and @p centroid_bytes of centroids. */
int ivf_load_sizes_plausible(FILE *in, size_t nlist, size_t centroid_bytes, int trained);

/** @brief L2-normalise @p v in place (no-op for a zero vector). */
void ivf_normalize(float *v, size_t dim);

/** @brief Return @p q, or its normalised copy in @p scratch when @p normalize is set. */
const float *ivf_coarse_query(const float *q, size_t dim, int normalize, float *scratch);

/** @brief Distance between two float arrays under metric @p type. */
float ivf_vec_distance(const float *a, const float *b, size_t dim, GV_DistanceType type);

/** @brief Write the ids of the @p nprobe centroids nearest @p query to @p out, nearest first; returns the count. */
size_t ivf_select_probes(const float *query, const float *centroids, size_t nlist,
                         size_t dim, size_t nprobe, size_t *out);

/** @brief Return 1 when @p metric is a known GV_DistanceType value. */
int ivf_metric_valid(uint32_t metric);

/** @brief Nearest centroid of @p vec, normalising it first when @p use_cosine is set. */
size_t ivf_assign_list(const float *vec, const float *centroids, size_t nlist, size_t dim,
                       int use_cosine);

/** @brief Ids of the lists to probe for @p q as a gv_alloc'd array (count in *np), or NULL. */
size_t *ivf_probe_lists(const float *q, const float *centroids, size_t nlist, size_t dim,
                        size_t nprobe, int normalize, size_t *np);

#endif
