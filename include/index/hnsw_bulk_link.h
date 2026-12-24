#ifndef GIGAVECTOR_GV_HNSW_BULK_LINK_H
#define GIGAVECTOR_GV_HNSW_BULK_LINK_H

#include <stddef.h>

/**
 * @file hnsw_bulk_link.h
 * @brief Links a large set of pending HNSW nodes at once: overlapping clusters, all-pairs distances, then selection.
 *
 * Several threads share one job, each with its own lane. A lane alternates gv_hnsw_bulk_fetch, which needs shared
 * access to the index, with gv_hnsw_bulk_crunch, which needs none, so writers get in between.
 */

typedef struct GV_HNSWBulk GV_HNSWBulk;
typedef struct GV_HNSWBulkLane GV_HNSWBulkLane;

/** What gv_hnsw_bulk_fetch found. */
enum {
    GV_BULK_FAILED = -1,
    GV_BULK_DONE = 0,
    GV_BULK_WORK = 1, /**< Call gv_hnsw_bulk_crunch next. */
    GV_BULK_WAIT = 2  /**< Other lanes hold the last units of this phase; try again shortly. */
};

/** @brief Plan linking every pending node of @p index; NULL when one-by-one linking is better or memory is short. Shared access. */
GV_HNSWBulk *gv_hnsw_bulk_plan(void *index);

/** @brief Free a job once all its lanes are closed. */
void gv_hnsw_bulk_free(GV_HNSWBulk *job);

/** @brief Open a lane for the calling thread; NULL when memory is short. */
GV_HNSWBulkLane *gv_hnsw_bulk_open(GV_HNSWBulk *job);

/** @brief Close a lane; closing it with work in hand fails the job. */
void gv_hnsw_bulk_close(GV_HNSWBulkLane *lane);

/** @brief Take the next unit and read what it needs; shared access to the index. */
int gv_hnsw_bulk_fetch(GV_HNSWBulkLane *lane);

/** @brief Compute the unit fetched last if all of it was read; needs no access to the index. Returns 1 when the lane is free. */
int gv_hnsw_bulk_crunch(GV_HNSWBulkLane *lane);

/** @brief Run a whole job on @p threads threads; the caller has exclusive access to the index. Returns 0 or -1. */
int gv_hnsw_bulk_run(GV_HNSWBulk *job, size_t threads);

#endif
