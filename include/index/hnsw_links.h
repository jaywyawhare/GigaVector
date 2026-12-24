#ifndef GIGAVECTOR_GV_HNSW_LINKS_H
#define GIGAVECTOR_GV_HNSW_LINKS_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/**
 * @file hnsw_links.h
 * @brief Side file holding only the links of an HNSW graph, so a reopen from the log alone need not rebuild them.
 *
 * The file is a cache: losing it, or finding it stale, costs linking time and never data.
 */

/** An in-progress links file. */
typedef struct {
    FILE *out;
    uint32_t crc;
    size_t count;   /**< Nodes the file will hold. */
    size_t next;    /**< First node not copied yet. */
    uint8_t *buf;
    size_t len, cap;
} GV_HNSWLinksWriter;

/** @brief Start a links file for snapshot generation @p gen; shared access to @p index. Returns 0 or -1. */
int gv_hnsw_links_begin(GV_HNSWLinksWriter *w, const void *index, uint64_t gen, FILE *out);

/** @brief Copy up to @p n more nodes into memory; shared access. Returns 1 while nodes remain, 0 at the end, -1 on error. */
int gv_hnsw_links_copy(GV_HNSWLinksWriter *w, const void *index, size_t n);

/** @brief Write out what gv_hnsw_links_copy gathered; needs no access to the index. Returns 0 or -1. */
int gv_hnsw_links_flush(GV_HNSWLinksWriter *w);

/** @brief Write the checksum when @p ok and release the writer. Returns 0 only for a complete file. */
int gv_hnsw_links_end(GV_HNSWLinksWriter *w, int ok);

/**
 * @brief Install the links of @p in into @p index; exclusive access, before anything links concurrently.
 *
 * Nodes whose vector differs from the one the links were built for, the rows in @p changed and nodes
 * nothing points at stay pending.
 * @param verify_from First storage row whose vector is compared; earlier rows came from the snapshot.
 * @return Number of nodes linked from the file, or -1 when it is damaged or belongs to other data.
 */
long gv_hnsw_links_adopt(void *index, FILE *in, uint64_t gen, size_t verify_from, const size_t *changed,
                         size_t n_changed);

#endif
