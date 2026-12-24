#ifndef GIGAVECTOR_GV_HNSW_SKETCH_H
#define GIGAVECTOR_GV_HNSW_SKETCH_H

#include <stddef.h>
#include <stdint.h>

#include "search/distance.h"

/**
 * @file hnsw_sketch.h
 * @brief One-bit sketches of the HNSW nodes still waiting for links, so queries can skip most of that tail.
 *
 * Each row keeps the signs of its randomly rotated offset from a centre plus the RaBitQ correction
 * terms. The sketch yields a lower bound on the distance that fails with probability below 1e-3 per row.
 */

/** Per-row correction terms of a sketch. */
typedef struct {
    float norm2;  /**< Squared length of the row's offset from the centre. */
    float scale;  /**< Turns a sign dot product into an inner product estimate. */
    float err;    /**< Bound on the estimate's error per unit of query offset length. */
    float ones;   /**< Set bits in the code. */
    float cdot;   /**< Inner product of the row with the centre. */
    float len;    /**< Length of the row itself. */
} GV_HNSWSketchRow;

typedef struct {
    size_t dim;
    size_t bits;   /**< Code length, @c dim rounded up to a multiple of 64. */
    size_t words;
    size_t base;   /**< Node id of row 0. */
    size_t n;
    size_t cap;
    float *center;
    float center2; /**< Squared length of the centre. */
    float *signs;
    uint64_t *codes;
    GV_HNSWSketchRow *rows;
} GV_HNSWSketch;

/** A query prepared for one sketch; free with gv_hnsw_sketch_query_free. */
typedef struct {
    const GV_HNSWSketch *sk;
    GV_DistanceType metric;
    uint64_t *planes; /**< Four bit planes of the quantised rotated query. */
    float lo, step, sum;
    float q2, qnorm, qcdot, qlen;
} GV_HNSWSketchQuery;

/** @brief Empty sketch for @p dim floats around @p center (copied), its row 0 at node @p base; NULL on failure. */
GV_HNSWSketch *gv_hnsw_sketch_create(size_t dim, const float *center, size_t base);

/** @brief Free @p sk (NULL is fine). */
void gv_hnsw_sketch_free(GV_HNSWSketch *sk);

/** @brief Make room for @p n rows in total; returns 0 or -1. */
int gv_hnsw_sketch_reserve(GV_HNSWSketch *sk, size_t n);

/** @brief Sketch vector @p v as row @p row, which must be below the reserved size; distinct rows may be set in parallel. */
int gv_hnsw_sketch_set(GV_HNSWSketch *sk, size_t row, const float *v);

/** @brief Drop the first @p rows rows. */
void gv_hnsw_sketch_drop(GV_HNSWSketch *sk, size_t rows);

/** @brief 1 when sketches can bound @p metric. */
int gv_hnsw_sketch_supports(GV_DistanceType metric);

/** @brief Prepare @p q against @p sk; returns 0 or -1. */
int gv_hnsw_sketch_query(GV_HNSWSketchQuery *out, const GV_HNSWSketch *sk, const float *q, GV_DistanceType metric);

/** @brief Release a prepared query. */
void gv_hnsw_sketch_query_free(GV_HNSWSketchQuery *q);

/** @brief Lower bounds (squared L2 for EUCLIDEAN) for rows [@p from, @p from + @p n) into @p out. */
void gv_hnsw_sketch_bounds(const GV_HNSWSketchQuery *q, size_t from, size_t n, float *out);

#endif
