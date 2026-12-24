/**
 * @file quant_rerank.h
 * @brief Two-stage search: ANN retrieval, then reranking by asymmetric quantized distance.
 */

#ifndef GIGAVECTOR_GV_QUANT_RERANK_H
#define GIGAVECTOR_GV_QUANT_RERANK_H

#include <stddef.h>
#include <stdint.h>
#include "specialized/quantization.h"
#include "core/types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GV_Database GV_Database;

/** @brief Reranking configuration; the caller owns the codebook and codes and calls quant_encode after each insert. */
typedef struct {
    GV_QuantCodebook *codebook;   /**< Trained quantization codebook. */
    const uint8_t    *codes;      /**< Flat array: one code_stride-byte block per vector. */
    size_t            code_stride; /**< Bytes per encoded vector (from quant_code_size()). */
    size_t            codes_count; /**< Number of encoded vectors in codes[]; candidates with a SoA id >= this are skipped to prevent OOB reads. */
    size_t            oversample_factor; /**< Stage-1 retrieves oversample_factor*k candidates. */
    int               distance_type;     /**< GV_DistanceType for stage-1 ANN search. */
} GV_QuantRerankConfig;

/**
 * @brief Single result from the quantization-aware reranking pipeline.
 */
typedef struct {
    size_t index;         /**< Vector index in the database. */
    float  approx_score;  /**< Stage-1 ANN distance (lower = more similar). */
    float  rerank_score;  /**< Stage-2 asymmetric quant_distance() value. */
} GV_QuantRerankResult;

/**
 * @brief Set oversample_factor = 4 and Euclidean distance; codebook, codes and code_stride are left for the caller.
 * @param cfg Configuration to initialise; must be non-NULL.
 */
void quant_rerank_config_init(GV_QuantRerankConfig *cfg);

/**
 * @brief Fetch oversample_factor * k ANN candidates and keep the top k by quantized distance, ascending.
 * @param db    Database handle; must be non-NULL.
 * @param query Query vector (dimension floats); must be non-NULL.
 * @param k     Number of final results to return.
 * @param cfg   Reranking configuration; must be non-NULL with a valid codebook and codes.
 * @param out   Output array of at least @p k GV_QuantRerankResult elements.
 * @return Number of results written (0 to k), or -1 on error.
 */
int quant_rerank_search(GV_Database *db, const float *query, size_t k,
                        const GV_QuantRerankConfig *cfg,
                        GV_QuantRerankResult *out);

/**
 * @brief Rerank @p oversample * @p k ANN candidates by exact float32 distance in the database's default metric.
 * @param db         Database handle; must be non-NULL.
 * @param query      Query vector; must be non-NULL.
 * @param k          Number of final results.
 * @param oversample Stage-1 retrieves oversample*k candidates (minimum 1).
 * @param out        Output array of at least @p k GV_SearchResult elements.
 * @return Number of results written (0 to k), or -1 on error.
 */
int gv_db_search_with_rerank(GV_Database *db, const float *query, size_t k,
                              size_t oversample, GV_SearchResult *out);

#ifdef __cplusplus
}
#endif

#endif
