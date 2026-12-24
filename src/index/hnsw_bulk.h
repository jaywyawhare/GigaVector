#ifndef GIGAVECTOR_GV_HNSW_BULK_H
#define GIGAVECTOR_GV_HNSW_BULK_H

#include <stddef.h>
#include <stdint.h>

#include "index/hnsw_bulk_link.h"

/**
 * @file hnsw_bulk.h
 * @brief All-pairs kernel of the bulk HNSW linker, split out so tests can compare it with plain arithmetic.
 */

#define GV_BULK_TILE_A 3u
#define GV_BULK_ALIGN 32u

/**
 * Dot products of three code rows with @p nb contiguous rows of @p stride bytes, @p nb a multiple of four.
 * Codes are 0 to 127, @p stride a multiple of 32; @p out holds three runs of @p nb.
 */
typedef void (*GV_BulkDots)(const uint8_t *const a[GV_BULK_TILE_A], const uint8_t *b, size_t nb, size_t stride,
                            int32_t *out);

/** @brief The fastest ::GV_BulkDots this CPU has. */
GV_BulkDots gv_bulk_dots(void);

/** @brief The portable ::GV_BulkDots. */
void gv_bulk_dots_plain(const uint8_t *const a[GV_BULK_TILE_A], const uint8_t *b, size_t nb, size_t stride,
                        int32_t *out);

#endif
