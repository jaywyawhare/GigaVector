#ifndef GIGAVECTOR_RABITQ_CODE_H
#define GIGAVECTOR_RABITQ_CODE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file rabitq_code.h
 * @brief 1-bit RaBitQ codes relative to a centroid, scanned 32 at a time with byte shuffles.
 */

#define GV_RBQ_BLOCK     32u  /**< Codes per packed block. */
#define GV_RBQ_TAIL_PACK 8u   /**< A tail of at least this many codes is packed too; fewer stay one after another. */

typedef struct GV_RbqCodec GV_RbqCodec;

/** Per-vector terms of the squared-L2 estimate. */
typedef struct {
    float add;      /**< Squared distance to the centroid. */
    float rescale;  /**< Factor of the binary inner product. */
    float err;      /**< Error bound per unit of query-to-centroid distance. */
    float norm;     /**< Norm of the original vector. */
} GV_RbqFactor;

/** Query state against one centroid, reused between centroids. */
typedef struct {
    float *residual;  /**< bits floats. */
    uint8_t *lut;     /**< bits / 4 tables of 16 bytes. */
    float delta;      /**< Value of one table unit. */
    float bias;       /**< Sum of the table minima. */
    float sum;        /**< Sum of the residual. */
    float dist2;      /**< Squared distance from the query to the centroid. */
    void *base;
} GV_RbqQuery;

/** @brief Codec for @p dim floats with the rotation drawn from @p seed; NULL on failure. */
GV_RbqCodec *gv_rbq_codec_create(size_t dim, uint64_t seed);
void gv_rbq_codec_destroy(GV_RbqCodec *codec);

/** @brief Bits per code: the dimension rounded up to a multiple of 64. */
size_t gv_rbq_bits(const GV_RbqCodec *codec);

/** @brief Seed the codec was created with. */
uint64_t gv_rbq_seed(const GV_RbqCodec *codec);

/** @brief Bytes the packed codes of @p n vectors take. */
size_t gv_rbq_codes_size(size_t bits, size_t n);

/** @brief Apply the orthogonal rotation: dim floats in, gv_rbq_bits floats out. */
void gv_rbq_rotate(const GV_RbqCodec *codec, const float *in, float *out);

/** @brief Encode a rotated vector against a rotated centroid into bits / 8 bytes. */
void gv_rbq_encode(const GV_RbqCodec *codec, const float *rot_vec, const float *rot_centroid, uint8_t *code,
                   GV_RbqFactor *factor);

/** @brief Lay out @p n codes of bits / 8 bytes each for gv_rbq_scan. */
void gv_rbq_pack(size_t bits, const uint8_t *codes, size_t n, uint8_t *out);

/** @brief Inverse of gv_rbq_pack for code @p i. */
void gv_rbq_unpack(size_t bits, const uint8_t *packed, size_t n, size_t i, uint8_t *code);

int gv_rbq_query_init(GV_RbqQuery *q, const GV_RbqCodec *codec);
void gv_rbq_query_free(GV_RbqQuery *q);

/** @brief Point @p q at one centroid; both inputs are rotated. */
void gv_rbq_query_center(GV_RbqQuery *q, const GV_RbqCodec *codec, const float *rot_query, const float *rot_centroid);

/**
 * @brief Estimate the squared L2 distance of @p n packed codes.
 * @param est Estimates.
 * @param low Lower bounds, 1.9 standard deviations under the estimate (about 97 % hold).
 */
void gv_rbq_scan(const GV_RbqQuery *q, size_t bits, const uint8_t *packed, const GV_RbqFactor *factors, size_t n,
                 float *est, float *low);

/** @brief gv_rbq_scan without SIMD, for tests. */
void gv_rbq_scan_scalar(const GV_RbqQuery *q, size_t bits, const uint8_t *packed, const GV_RbqFactor *factors,
                        size_t n, float *est, float *low);

#ifdef __cplusplus
}
#endif

#endif
