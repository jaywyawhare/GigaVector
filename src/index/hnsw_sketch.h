#ifndef GIGAVECTOR_GV_HNSW_SKETCH_H
#define GIGAVECTOR_GV_HNSW_SKETCH_H

#include <stddef.h>
#include <stdint.h>

#include "search/distance.h"
#include "storage/page_file.h"

/**
 * @file hnsw_sketch.h
 * @brief One-bit sketches of HNSW nodes: a walk estimates distances from them, a scan skips far nodes by them.
 *
 * Each row keeps the signs of its randomly rotated offset from a centre plus the RaBitQ correction
 * terms. The sketch yields an estimate of the distance, and a lower bound on it that fails with probability
 * below 1e-3 per row. Rows are written to snapshots as they are, so the rotation and the layout are file format.
 */

/** Correction terms of a row, stored right behind its code. */
typedef struct {
    float norm2;  /**< Squared length of the row's offset from the centre. */
    float scale;  /**< Turns a sign dot product into an inner product estimate. */
    float err;    /**< Bound on the estimate's error per unit of query offset length. */
    float ones;   /**< Set bits in the code. */
    float cdot;   /**< Inner product of the row with the centre. */
    float len;    /**< Length of the row itself. */
    uint64_t tag; /**< Owner's word, left alone by gv_hnsw_sketch_set(). */
} GV_HNSWSketchRow;

typedef struct {
    size_t dim;
    size_t bits;   /**< Code length, @c dim rounded up to a multiple of 64. */
    size_t words;
    size_t stride; /**< Bytes from one row to the next, whole cache lines. */
    size_t base;   /**< Node id of row 0. */
    size_t n;
    size_t cap;
    float *center;
    float center2; /**< Squared length of the centre. */
    float *signs;
    float err;     /**< Mean error bound of a sample of rows. */
    float err_len; /**< The same as a share of each row's length. */
    uint8_t *rows;
    GV_PageFile *pf;    /**< Snapshot behind @c region, not counted as a reference. */
    GV_PfRegion region; /**< Mapping rows points at, or empty. */
} GV_HNSWSketch;

/** @brief Code of row @p row. */
static inline uint8_t *gv_hnsw_sketch_code(const GV_HNSWSketch *sk, size_t row) {
    return sk->rows + row * sk->stride;
}

/** @brief Correction terms behind the code @p code of a row of @p sk. */
static inline GV_HNSWSketchRow *gv_hnsw_sketch_terms(const GV_HNSWSketch *sk, const uint8_t *code) {
    return (GV_HNSWSketchRow *)(uintptr_t)(code + sk->bits / 8);
}

/** A query prepared for one sketch; free with gv_hnsw_sketch_query_free. */
typedef struct {
    const GV_HNSWSketch *sk;
    GV_DistanceType metric;
    uint64_t *planes; /**< Four bit planes of the quantised rotated query, each padded to whole vectors. */
    float lo, step, sum;
    float q2, qnorm, qcdot, qlen;
    float spread; /**< Typical standard error of an estimate. */
} GV_HNSWSketchQuery;

/** @brief Bytes one row of @p dim floats takes: code, correction terms and padding to whole cache lines. */
size_t gv_hnsw_sketch_stride(size_t dim);

/** @brief Empty sketch for @p dim floats around @p center (copied), its row 0 at node @p base; NULL on failure. */
GV_HNSWSketch *gv_hnsw_sketch_create(size_t dim, const float *center, size_t base);

/** @brief Free @p sk (NULL is fine). */
void gv_hnsw_sketch_free(GV_HNSWSketch *sk);

/** @brief Make room for @p n rows in total; returns 0 or -1. */
int gv_hnsw_sketch_reserve(GV_HNSWSketch *sk, size_t n);

/** @brief Write the sketch of vector @p v, code and correction terms but not the tag, at @p code; 0 or -1. */
int gv_hnsw_sketch_encode(const GV_HNSWSketch *sk, const float *v, uint8_t *code);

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

/** @brief Estimated distances (squared L2 for EUCLIDEAN) of the @p n rows whose codes are at @p codes into @p out. */
void gv_hnsw_sketch_estimates(const GV_HNSWSketchQuery *q, const uint8_t *const *codes, size_t n, float *out);

#endif
