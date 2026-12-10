#ifndef GIGAVECTOR_GV_FUSION_H
#define GIGAVECTOR_GV_FUSION_H

#include <stddef.h>
#include "core/types.h"
#include "search/distance.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GV_FUSE_MAX_LISTS 4

typedef enum {
    GV_FUSE_RRF = 0,           /**< sum 1 / (k + rank). */
    GV_FUSE_WEIGHTED_RRF = 1,  /**< sum w / (k + rank). */
    GV_FUSE_LINEAR = 2,        /**< sum w * min-max-normalised score. */
    GV_FUSE_DBSF = 3           /**< sum w * (mean +- 3 sigma)-normalised score. */
} GV_FuseMethod;

typedef struct {
    size_t id;
    float  score;
} GV_FuseItem;

typedef struct {
    const GV_FuseItem *items;
    size_t count;
    double weight;
} GV_FuseList;

typedef struct {
    size_t id;
    double fused;                      /**< Fused score, higher is better. */
    double raw[GV_FUSE_MAX_LISTS];     /**< Raw per-list score (0 when absent). */
    size_t rank[GV_FUSE_MAX_LISTS];    /**< 1-based per-list rank (0 when absent). */
} GV_FusedHit;

/**
 * @brief Fuse up to GV_FUSE_MAX_LISTS ranked lists into @p out, sorted by fused score.
 * @return Number of hits written, or -1 on error.
 */
int gv_fuse(const GV_FuseList *lists, size_t nlists, GV_FuseMethod method, double rrf_k,
            GV_FusedHit *out, size_t max_out);

/** @brief One reciprocal-rank term: weight / (k + rank). */
double gv_fuse_rrf_term(double rank, double k, double weight);

/** @brief Min-max normalisation onto [0, 1]; 0.5 when the range is empty. */
double gv_fuse_minmax(double v, double lo, double hi);

/**
 * @brief Convert search results into higher-is-better fusion items.
 * @param is_distance Non-zero when @c distance is a @p metric distance, 0 when already a score.
 */
void gv_fuse_items_from_results(const GV_SearchResult *results, size_t n, int is_distance,
                                GV_DistanceType metric, GV_FuseItem *out);

#ifdef __cplusplus
}
#endif

#endif
