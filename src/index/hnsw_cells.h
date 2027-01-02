#ifndef GIGAVECTOR_GV_HNSW_CELLS_H
#define GIGAVECTOR_GV_HNSW_CELLS_H

#include <stddef.h>
#include <stdint.h>

/**
 * @file hnsw_cells.h
 * @brief Many-by-many dot products of 7-bit codes, split out so tests can compare them with plain arithmetic.
 */

#define GV_CELL_MAX_QUERIES 6u

/** A way to pack code rows and multiply packed queries with packed rows. */
typedef struct {
    size_t queries;   /**< Queries in one tile. */
    /** Pack @p n rows of @p dim codes, zero-padded to @p stride (a multiple of 32) and to an even row count. */
    void (*pack)(const uint8_t *const *rows, size_t n, size_t dim, size_t stride, uint8_t *out);
    /** Dot products of a packed query tile with @p nr packed rows, a multiple of 8; query i's are at @p out + i * nr. */
    void (*dots)(const uint8_t *q, const uint8_t *r, size_t nr, size_t stride, int32_t *out);
} GV_CellKernel;

/** @brief The fastest kernel this CPU has. */
const GV_CellKernel *gv_cell_kernel(void);

/** @brief The kernel every CPU can run. */
const GV_CellKernel *gv_cell_kernel_plain(void);

#endif
