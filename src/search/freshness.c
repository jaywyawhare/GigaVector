/**
 * @file freshness.c
 * @brief Vector Freshness Scoring implementation.
 *
 * Blends vector similarity scores with time-decay freshness signals so that
 * recently inserted (or updated) vectors rank higher when freshness_weight > 0.
 */

#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "search/freshness.h"
#include "core/heap.h"
#include "core/memory.h"
#include "search/ranking.h"
#include "search/distance.h"
#include "storage/database.h"
#include "storage/db_index_ops.h"
#include "core/sim_time.h"
#include "core/types.h"

/** Default oversample multiplier: retrieve this many candidates before re-ranking. */
#define GV_FRESHNESS_OVERSAMPLE_FACTOR 4

/* M_LN2 may not be available on all platforms. */
#ifndef M_LN2
#define M_LN2 0.6931471805599453
#endif

/**
 * Compute a normalised age in units of half_life_ms.
 * Returns 0.0 if the vector was inserted now; 1.0 after one half-life.
 */
static double compute_age_ratio(uint64_t insert_time_ms, uint64_t now_ms,
                                double half_life_ms)
{
    if (half_life_ms <= 0.0) return 0.0;
    double age_ms = (now_ms >= insert_time_ms)
                    ? (double)(now_ms - insert_time_ms)
                    : 0.0;
    return age_ms / half_life_ms;
}

float freshness_score(uint64_t insert_time_ms, uint64_t now_ms,
                      double half_life_ms, GV_RankOp decay_type)
{
    double t = compute_age_ratio(insert_time_ms, now_ms, half_life_ms);

    switch (decay_type) {
        case GV_RANK_DECAY_GAUSS: {
            /* exp(-0.5 * t^2 * ln2) - equals 0.5 at t=1 */
            double v = exp(-0.5 * t * t * M_LN2);
            return (float)(v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v));
        }
        case GV_RANK_DECAY_LINEAR: {
            /* max(0, 1 - t * ln2) - equals 0 before t = 1/ln2 */
            double v = 1.0 - t * M_LN2;
            return (float)(v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v));
        }
        case GV_RANK_DECAY_EXP:
        default: {
            /* exp(-ln2 * t) - equals 0.5 at t=1 */
            double v = exp(-M_LN2 * t);
            return (float)(v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v));
        }
    }
}

float freshness_blend(float vector_score, float freshness,
                      float score_weight, float freshness_weight)
{
    return score_weight * vector_score + freshness_weight * freshness;
}

/** Order results by final score descending, then by vector index. */
static int cmp_freshness_result_desc(const void *a, const void *b)
{
    const GV_FreshnessResult *ra = (const GV_FreshnessResult *)a;
    const GV_FreshnessResult *rb = (const GV_FreshnessResult *)b;
    if (ra->final_score > rb->final_score) return -1;
    if (ra->final_score < rb->final_score) return  1;
    return (ra->index > rb->index) - (ra->index < rb->index);
}

static int freshness_search_impl(const GV_Database *db,
                                  const float *query, size_t k,
                                  const GV_FreshnessParams *params,
                                  const char *filter_key, const char *filter_value,
                                  GV_FreshnessResult *out)
{
    if (!db || !query || k == 0 || !params || !out) return -1;
    if (!db->soa_storage) return -1;

    size_t fetch_k = k > SIZE_MAX / GV_FRESHNESS_OVERSAMPLE_FACTOR
                         ? k : k * GV_FRESHNESS_OVERSAMPLE_FACTOR;
    GV_DistanceType metric = (GV_DistanceType)params->distance_type;
    if ((int)metric < GV_DISTANCE_EUCLIDEAN || metric > GV_DISTANCE_JACCARD)
        metric = db_default_metric(db);

    GV_SearchResult *raw = (GV_SearchResult *)gv_calloc(fetch_k, sizeof(GV_SearchResult));
    size_t *ids = (size_t *)gv_alloc(fetch_k * sizeof(size_t));
    uint64_t *ts = (uint64_t *)gv_alloc(fetch_k * sizeof(uint64_t));
    GV_FreshnessResult *tmp = (GV_FreshnessResult *)gv_alloc(fetch_k * sizeof(GV_FreshnessResult));
    int rc = -1;
    if (!raw || !ids || !ts || !tmp) goto out;

    GV_DbSearchSpec spec;
    db_search_spec_init(&spec, db, metric);
    spec.materialize = 0;
    if (filter_key != NULL && filter_value != NULL) {
        spec.filter_key = filter_key;
        spec.filter_value = filter_value;
    }
    int nfound = db_search_spec(db, query, fetch_k, raw, &spec);
    if (nfound <= 0) {
        rc = nfound;
        goto out;
    }

    for (int i = 0; i < nfound; ++i) ids[i] = raw[i].id;
    if (db_get_insert_timestamps(db, ids, (size_t)nfound, ts) != 0) goto out;

    uint64_t now_ms = gv_time_now_ms();
    double half_life_ms = params->half_life_sec * 1000.0;
    for (int i = 0; i < nfound; ++i) {
        float fs = freshness_score(ts[i], now_ms, half_life_ms, params->decay_type);
        float similarity = gv_distance_to_similarity(raw[i].distance, metric);
        tmp[i].index               = ids[i];
        tmp[i].final_score         = freshness_blend(similarity, fs,
                                                     (float)params->score_weight,
                                                     (float)params->freshness_weight);
        tmp[i].vector_score        = similarity;
        tmp[i].freshness_score     = fs;
        tmp[i].insert_timestamp_ms = ts[i];
    }

    size_t write_count = gv_topk_select(tmp, (size_t)nfound, sizeof(GV_FreshnessResult), k,
                                        cmp_freshness_result_desc);
    memcpy(out, tmp, write_count * sizeof(GV_FreshnessResult));
    rc = (int)write_count;
out:
    gv_free(raw);
    gv_free(ids);
    gv_free(ts);
    gv_free(tmp);
    return rc;
}

int db_search_with_freshness(const void *db, const float *query, size_t k,
                              const GV_FreshnessParams *params,
                              GV_FreshnessResult *out)
{
    return freshness_search_impl((const GV_Database *)db, query, k,
                                  params, NULL, NULL, out);
}

int db_search_filtered_with_freshness(const void *db, const float *query, size_t k,
                                       const GV_FreshnessParams *params,
                                       const char *filter_key, const char *filter_value,
                                       GV_FreshnessResult *out)
{
    return freshness_search_impl((const GV_Database *)db, query, k,
                                  params, filter_key, filter_value, out);
}
