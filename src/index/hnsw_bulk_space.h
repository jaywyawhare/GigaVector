#ifndef GIGAVECTOR_GV_HNSW_BULK_SPACE_H
#define GIGAVECTOR_GV_HNSW_BULK_SPACE_H

#include <stddef.h>
#include <stdint.h>

/**
 * @file hnsw_bulk_space.h
 * @brief Short codes the bulk HNSW linker finds candidates with: rows projected on the directions a sample varies most in.
 *
 * What a row loses in the projection is kept as one number, its squared length outside those directions. A distance is
 * the one between codes plus both of these, as if the lost parts were at right angles.
 */

#define GV_BULK_SPACE_MIN_DIM 256u
#define GV_BULK_SPACE_SAMPLE 4096u
#define GV_BULK_SPACE_ASKS 64u
#define GV_BULK_SPACE_RUN 4u

/** Projection fitted to a sample; all its numbers are fixed once gv_bulk_space_fit() returned 1. */
typedef struct {
    size_t dim, wide;   /**< Length of a row, and the same rounded up to whole blocks. */
    size_t k;           /**< Directions kept, also the bytes of a code. */
    size_t rows;        /**< Sample rows in @c sample. */
    float *sample;      /**< GV_BULK_SPACE_SAMPLE rows of @c wide, freed by the fit. */
    float *mean;
    float *basis;       /**< Directions, sixteen interleaved at a time. */
    float *lo;
    float inv, step2;   /**< Codes per unit, and the squared unit one step of a code is worth. */
} GV_BulkSpace;

/** @brief Room for a sample of @p dim wide rows, or NULL when such rows gain nothing or memory is short. */
GV_BulkSpace *gv_bulk_space_new(size_t dim);

/** @brief Add @p x times @p scale to the sample; the first GV_BULK_SPACE_ASKS rows only check the result. */
void gv_bulk_space_add(GV_BulkSpace *sp, const float *x, float scale);

/** @brief Choose the directions; 1 when a code ranks a row's nearest well enough to stand in for it, else 0. */
int gv_bulk_space_fit(GV_BulkSpace *sp);

/** @brief Put @p x times @p scale as row @p at of the GV_BULK_SPACE_RUN rows of @c wide floats at @p room. */
void gv_bulk_space_row(const GV_BulkSpace *sp, const float *x, float scale, float *room, size_t at);

/** @brief Codes of the first @p n rows at @p room, and in @p base their squared lengths plus what the projection lost. */
void gv_bulk_space_encode(const GV_BulkSpace *sp, const float *room, size_t n, uint8_t *codes, float *base);

void gv_bulk_space_free(GV_BulkSpace *sp);

#endif
