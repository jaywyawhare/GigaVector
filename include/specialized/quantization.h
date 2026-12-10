#ifndef GIGAVECTOR_GV_QUANTIZATION_H
#define GIGAVECTOR_GV_QUANTIZATION_H

#include <stddef.h>
#include <stdint.h>
#include "search/distance.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Quantization type controlling the number of bits per dimension.
 */
typedef enum {
    GV_QUANT_BINARY  = 0, /**< 1-bit: sign-based binary quantization.          */
    GV_QUANT_TERNARY = 1, /**< 1.5-bit: ternary {-1, 0, +1}, stored as 2 bits.*/
    GV_QUANT_2BIT    = 2, /**< 2-bit: 4 uniform levels per dimension.          */
    GV_QUANT_4BIT    = 3, /**< 4-bit: 16 uniform levels per dimension.         */
    GV_QUANT_8BIT    = 4  /**< 8-bit: 256 uniform levels per dimension.        */
} GV_QuantType;

/**
 * @brief Quantization mode controlling how queries and stored vectors interact.
 */
typedef enum {
    GV_QUANT_SYMMETRIC  = 0, /**< Both query and stored vectors are quantized.  */
    GV_QUANT_ASYMMETRIC = 1  /**< Query stays float32; only stored is quantized.*/
} GV_QuantMode;

typedef struct {
    GV_QuantType type;        /**< Quantization bit-width.                      */
    GV_QuantMode mode;        /**< Symmetric or asymmetric distance mode.       */
    int          use_rabitq;  /**< Non-zero to enable RaBitQ (binary mode only).*/
    uint64_t     rabitq_seed; /**< Seed for the RaBitQ random rotation matrix.  */
} GV_QuantConfig;

typedef struct GV_QuantCodebook GV_QuantCodebook;

/**
 * @brief Initialise a quantization config to safe defaults.
 *
 * Sets type to GV_QUANT_8BIT, mode to GV_QUANT_SYMMETRIC,
 * use_rabitq to 0, and rabitq_seed to 0.
 *
 * @param config Configuration to initialise; must be non-NULL.
 */
void quant_config_init(GV_QuantConfig *config);

/**
 * @brief Train a quantization codebook from a set of vectors.
 *
 * Computes per-dimension statistics (min/max for asymmetric, mean/std for
 * symmetric) required for encoding.  For RaBitQ mode a seeded random
 * orthogonal rotation matrix is also generated and stored in the codebook.
 *
 * @param vectors   Row-major training data (count * dimension floats).
 * @param count     Number of training vectors.
 * @param dimension Vector dimensionality.
 * @param config    Quantization configuration.
 * @return Newly allocated codebook, or NULL on error.
 */
GV_QuantCodebook *quant_train(const float *vectors, size_t count,
                                 size_t dimension,
                                 const GV_QuantConfig *config);

/**
 * @brief Encode a single float vector into quantized codes.
 *
 * @param cb        Trained codebook.
 * @param vector    Input vector (dimension floats).
 * @param dimension Vector dimensionality (must match codebook).
 * @param codes     Output buffer; must be at least quant_code_size() bytes.
 * @return 0 on success, -1 on error.
 */
int quant_encode(const GV_QuantCodebook *cb, const float *vector,
                    size_t dimension, uint8_t *codes);

/**
 * @brief Decode quantized codes back to an approximate float vector.
 *
 * @param cb        Trained codebook.
 * @param codes     Encoded data (quant_code_size() bytes).
 * @param dimension Vector dimensionality (must match codebook).
 * @param output    Output buffer (dimension floats).
 * @return 0 on success, -1 on error.
 */
int quant_decode(const GV_QuantCodebook *cb, const uint8_t *codes,
                    size_t dimension, float *output);

/**
 * @brief Compute asymmetric distance: raw float query vs quantized codes.
 *
 * In asymmetric mode a per-dimension lookup table is built from the codebook
 * so that the query is never quantized, preserving accuracy.
 *
 * @param cb        Trained codebook.
 * @param query     Raw query vector (dimension floats).
 * @param dimension Vector dimensionality (must match codebook).
 * @param codes     Encoded database vector.
 * @return Euclidean (true L2) distance, Hamming distance for binary codes, or -1.0f on error.
 */
float quant_distance(const GV_QuantCodebook *cb, const float *query,
                        size_t dimension, const uint8_t *codes);

/** @brief Query prepared once per search: encoded query or per-dimension lookup tables. */
typedef struct {
    const GV_QuantCodebook *cb;
    size_t   dimension;
    size_t   levels;
    uint8_t *qcodes;
    float   *dist_table;
    float   *aux_table;      /**< Per-level squared reconstruction (COSINE / JACCARD). */
    float    query_norm_sq;  /**< Squared query norm. */
    GV_DistanceType metric;
} GV_QuantQuery;

/** @brief Prepare @p query for quant_distance_prepared under EUCLIDEAN; 0 on success, -1 on error. */
int quant_prepare_query(const GV_QuantCodebook *cb, const float *query,
                        size_t dimension, GV_QuantQuery *out);

/** @brief Prepare @p query for asymmetric lower-is-better distances under @p metric; 0 on success, -1 on error. */
int quant_prepare_query_metric(const GV_QuantCodebook *cb, const float *query, size_t dimension,
                               GV_DistanceType metric, GV_QuantQuery *out);

/** @brief Distance of a prepared query to one code under the prepared metric; NAN on error. */
float quant_distance_prepared(const GV_QuantQuery *query, const uint8_t *codes);

/** @brief One-shot asymmetric distance under @p metric; NAN on error. */
float quant_distance_metric(const GV_QuantCodebook *cb, const float *query, size_t dimension,
                            const uint8_t *codes, GV_DistanceType metric);

/** @brief Release a prepared query's buffers. */
void quant_query_destroy(GV_QuantQuery *query);

/**
 * @brief Compute symmetric distance: both operands are quantized codes.
 *
 * Works directly on packed codes, using Hamming distance for binary/RaBitQ
 * and reconstructed-value comparison for higher bit-widths.
 *
 * @param cb      Trained codebook.
 * @param codes_a First encoded vector.
 * @param codes_b Second encoded vector.
 * @param dimension Vector dimensionality (must match codebook).
 * @return Euclidean (true L2) distance (or Hamming for binary), or -1.0f on error.
 */
float quant_distance_qq(const GV_QuantCodebook *cb,
                           const uint8_t *codes_a, const uint8_t *codes_b,
                           size_t dimension);

/**
 * @brief Return the number of bytes needed to store one encoded vector.
 *
 * @param cb        Trained codebook.
 * @param dimension Vector dimensionality.
 * @return Bytes per encoded vector, or 0 on error.
 */
size_t quant_code_size(const GV_QuantCodebook *cb, size_t dimension);

/**
 * @brief Save a codebook to a file path.
 *
 * @param cb   Codebook to save.
 * @param path Output file path.
 * @return 0 on success, -1 on error.
 */
int quant_codebook_save(const GV_QuantCodebook *cb, const char *path);

/**
 * @brief Load a codebook from a file path.
 *
 * @param path Input file path.
 * @return Loaded codebook, or NULL on error.
 */
GV_QuantCodebook *quant_codebook_load(const char *path);

/**
 * @brief Destroy a codebook and free all associated memory.
 *
 * Safe to call with NULL.
 *
 * @param cb Codebook to destroy.
 */
void quant_codebook_destroy(GV_QuantCodebook *cb);

/**
 * @brief Compute the memory compression ratio vs float32.
 *
 * Returns sizeof(float)*dimension / code_size.  For example 8-bit
 * quantization of 128-d vectors yields a ratio of 4.0.
 *
 * @param cb        Trained codebook.
 * @param dimension Vector dimensionality.
 * @return Compression ratio (>= 1.0), or 0.0f on error.
 */
float quant_memory_ratio(const GV_QuantCodebook *cb, size_t dimension);

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_GV_QUANTIZATION_H */
