#ifndef GIGAVECTOR_GV_DISTANCE_H
#define GIGAVECTOR_GV_DISTANCE_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "core/types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    GV_DISTANCE_EUCLIDEAN = 0,
    GV_DISTANCE_COSINE = 1,
    GV_DISTANCE_DOT_PRODUCT = 2,
    GV_DISTANCE_MANHATTAN = 3,
    GV_DISTANCE_HAMMING = 4,
    GV_DISTANCE_JACCARD = 5   /**< 1 - Tanimoto coefficient; exact binary Jaccard for {0,1} vectors. */
} GV_DistanceType;

/**
 * @brief Calculate Euclidean distance between two vectors.
 *
 * @param a First vector; must be non-NULL with matching dimension.
 * @param b Second vector; must be non-NULL with matching dimension.
 * @return Euclidean distance (non-negative), or NAN on invalid arguments.
 */
float distance_euclidean(const GV_Vector *a, const GV_Vector *b);

/**
 * @brief Calculate cosine distance (1 - cosine similarity) between two vectors.
 *
 * Returns a value in [0, 2] where 0 means identical direction. A zero-norm
 * input yields 1.
 *
 * @param a First vector; must be non-NULL with matching dimension.
 * @param b Second vector; must be non-NULL with matching dimension.
 * @return Cosine distance in [0, 2], or NAN on invalid arguments.
 */
float distance_cosine(const GV_Vector *a, const GV_Vector *b);

/**
 * @brief Calculate dot product between two vectors.
 *
 * Returns negative dot product as distance (higher dot product = lower distance).
 * This allows dot product to be used in similarity search where lower distance
 * indicates higher similarity.
 *
 * @param a First vector; must be non-NULL with matching dimension.
 * @param b Second vector; must be non-NULL with matching dimension.
 * @return Negative dot product (distance), or NAN on invalid arguments.
 */
float distance_dot_product(const GV_Vector *a, const GV_Vector *b);

/**
 * @brief Calculate Manhattan (L1) distance between two vectors.
 *
 * @param a First vector; must be non-NULL with matching dimension.
 * @param b Second vector; must be non-NULL with matching dimension.
 * @return Manhattan distance (non-negative), or NAN on invalid arguments.
 */
float distance_manhattan(const GV_Vector *a, const GV_Vector *b);

/**
 * @brief Calculate Hamming distance between two vectors.
 *
 * Treats each float component as a binary value (> 0.0 = 1, <= 0.0 = 0)
 * and counts the number of positions where the binary values differ.
 *
 * @param a First vector; must be non-NULL with matching dimension.
 * @param b Second vector; must be non-NULL with matching dimension.
 * @return Hamming distance (non-negative integer as float), or NAN on invalid arguments.
 */
float distance_hamming(const GV_Vector *a, const GV_Vector *b);

/**
 * @brief Jaccard/Tanimoto distance: 1 - dot(a,b) / (|a|^2 + |b|^2 - dot(a,b)).
 *
 * The continuous Tanimoto coefficient generalises the Jaccard index; for binary
 * {0,1} vectors it is exactly 1 - |A∩B|/|A∪B|. Two all-zero vectors are treated
 * as identical (distance 0). Used for fingerprints, one-hot, and sparse-set vectors.
 *
 * @return Distance in [0, 1] (0 = identical), or NAN on invalid arguments.
 */
float distance_jaccard(const GV_Vector *a, const GV_Vector *b);

/**
 * @brief Calculate distance using the specified metric type.
 *
 * @param a First vector; must be non-NULL.
 * @param b Second vector; must be non-NULL.
 * @param type Distance metric to use.
 * @return Distance value (interpretation depends on metric), or NAN on error
 *         (NULL/empty/mismatched vectors or unknown metric). DOT_PRODUCT distances
 *         are legitimately negative, so test errors with isnan(), never `< 0`.
 */
float distance(const GV_Vector *a, const GV_Vector *b, GV_DistanceType type);

/**
 * @brief Calculate distance using the scalar (non-SIMD) implementation.
 *
 * Same result as ::distance but forces the portable scalar code path,
 * bypassing SIMD dispatch. Used when an index is configured with SIMD
 * disabled (e.g. GV_FlatConfig.use_simd == 0) for deterministic math.
 *
 * @param a First vector; must be non-NULL.
 * @param b Second vector; must be non-NULL.
 * @param type Distance metric to use.
 * @return Distance value (interpretation depends on metric), or NAN on error
 *         (NULL/empty/mismatched vectors or unknown metric). DOT_PRODUCT distances
 *         are legitimately negative, so test errors with isnan(), never `< 0`.
 */
float distance_scalar(const GV_Vector *a, const GV_Vector *b, GV_DistanceType type);

/** @brief Map a @p type distance to a similarity in [0, 1] where larger means closer. */
static inline float gv_distance_to_similarity(float dist, GV_DistanceType type) {
    switch (type) {
        case GV_DISTANCE_COSINE:
            return 1.0f - dist / 2.0f;
        case GV_DISTANCE_DOT_PRODUCT:
            return 1.0f / (1.0f + expf(dist));
        default:
            return 1.0f / (1.0f + (dist < 0.0f ? 0.0f : dist));
    }
}

/** @brief Compute a.b, |a|^2 and |b|^2 of two @p dim float arrays in one pass. */
void gv_dot_norms(const float *a, const float *b, size_t dim,
                  float *dot, float *na, float *nb);

/**
 * @brief Compute one query's distance to four candidate vectors at once.
 *
 * Results are identical to four ::distance calls (same metric, same values),
 * but EUCLIDEAN/COSINE/DOT_PRODUCT/MANHATTAN use four independent SIMD
 * accumulators so FMA latency is hidden across the four candidates - a
 * throughput win over four sequential calls. Metrics without a batched kernel
 * (HAMMING/JACCARD) fall back to four ::distance calls, so the result is always
 * correct. All pointers are raw contiguous float arrays of length @p dim.
 */
void gv_distance_batch4(const float *q,
                        const float *v0, const float *v1,
                        const float *v2, const float *v3,
                        size_t dim, GV_DistanceType type,
                        float *d0, float *d1, float *d2, float *d3);

/** @brief ::distance over two raw @p dim float arrays (NAN on error). */
float gv_distance_raw(const float *a, const float *b, size_t dim, GV_DistanceType type);

/** @brief Squared L2 distance of two raw @p dim float arrays, SIMD dispatched (no sqrt). */
float gv_l2sq_raw(const float *a, const float *b, size_t dim);

/** Squared-L2 kernel over two raw float arrays of the given dimension. */
typedef float (*GV_L2sqKernel)(const float *a, const float *b, size_t dim);

/** @brief The ::gv_l2sq_raw kernel this CPU uses for @p dim, resolved once so hot loops skip dispatch. */
GV_L2sqKernel gv_l2sq_kernel(size_t dim);

/** @brief ::gv_distance_batch4 returning squared L2 for EUCLIDEAN; other metrics are unchanged. */
void gv_distance_batch4_sq(const float *q,
                           const float *v0, const float *v1,
                           const float *v2, const float *v3,
                           size_t dim, GV_DistanceType type,
                           float *d0, float *d1, float *d2, float *d3);

/**
 * Weighted squared distances sum_j w[j] * (qn[j] - c[j])^2 from one shifted query @p qn to
 * @p n 8-bit codes, written to @p out.
 */
typedef void (*GV_SQ8Kernel)(const float *qn, const float *w, const uint8_t *const *codes, size_t n,
                             size_t dim, float *out);

/** @brief The ::GV_SQ8Kernel this CPU uses, resolved once. */
GV_SQ8Kernel gv_sq8_kernel(void);

/** @brief Squared L2 distances from @p q to @p n contiguous row-major @p dim vectors at @p rows into @p out. */
void gv_l2sq_rows(const float *q, const float *rows, size_t n, size_t dim, float *out);

/**
 * @brief Cosine distance 1 - a.b for vectors already normalized to unit length.
 *
 * Skips the norm accumulation of ::distance_cosine. For batched scans over a
 * cosine-normalized store, run the DOT_PRODUCT kernels (::gv_distance_rows,
 * ::gv_distance_gather, ::gv_distance_batch4) and add 1.0f to each result:
 * DOT returns -a.b, so -a.b + 1 is the same cosine distance. NAN on NULL/zero dim.
 */
float gv_distance_cosine_unit(const float *a, const float *b, size_t dim);

/** @brief Distances from @p q to @p n vectors given by pointer; COSINE computes |q| once per call. */
void gv_distance_gather(const float *q, const float *const *vecs, size_t n, size_t dim,
                        GV_DistanceType type, float *out);

/** @brief Distances from @p q to @p n contiguous row-major vectors at @p base; COSINE computes |q| once per call. */
void gv_distance_rows(const float *q, const float *base, size_t n, size_t dim,
                      GV_DistanceType type, float *out);

/** @brief Cosine similarity of two @p dim float arrays; 0 when either norm is near zero. */
static inline float cosine_similarity(const float *a, const float *b, size_t dim) {
    float dot, na, nb;
    gv_dot_norms(a, b, dim, &dot, &na, &nb);
    if (na < 1e-12f || nb < 1e-12f) return 0.0f;
    return dot / (sqrtf(na) * sqrtf(nb));
}

#ifdef __cplusplus
}
#endif

#endif
