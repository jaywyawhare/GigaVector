#ifndef GIGAVECTOR_STORAGE_DB_INDEX_OPS_H
#define GIGAVECTOR_STORAGE_DB_INDEX_OPS_H

#include <stddef.h>
#include <stdint.h>

#include "storage/database.h"
#include "core/id_bitmap.h"
#include "search/filter.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    GV_IXCAP_SOA         = 1u << 0, /**< Result ids address db->soa_storage rows. */
    GV_IXCAP_KV          = 1u << 1, /**< knn/range accept a native key == value filter. */
    GV_IXCAP_ALLOW       = 1u << 2, /**< knn walks only the ids of an allow-list bitmap. */
    GV_IXCAP_RANGE_ALLOW = 1u << 3, /**< range walks only the ids of an allow-list bitmap. */
    GV_IXCAP_IDS_ONLY    = 1u << 4, /**< knn can skip the per-result vector copy. */
    GV_IXCAP_EXPR        = 1u << 5  /**< knn/range test filter expressions on the index's own metadata. */
};

#define GV_PROBE_ALL ((size_t)1 << 24) /**< nprobe that asks for an exact scan of every list. */

typedef struct {
    const GV_Vector *query;
    GV_DistanceType metric;
    const char *filter_key;     /**< Native key == value filter (only when GV_IXCAP_KV). */
    const char *filter_value;
    const GV_Filter *filter;    /**< Filter expression (only when GV_IXCAP_EXPR). */
    const GV_IdBitmap *allow;   /**< Allow-list (only when GV_IXCAP_ALLOW / GV_IXCAP_RANGE_ALLOW). */
    size_t ef;                  /**< Beam width for graph indexes; 0 = index default. */
    size_t nprobe;              /**< IVF lists to probe; 0 = index default. */
    size_t rerank;              /**< IVFPQ exact rerank depth; 0 = index default. */
    int exhaustive;             /**< Probe every list / maximise recall. */
    int ids_only;               /**< Caller needs id + distance only. */
} GV_IndexQuery;

typedef struct {
    GV_IndexType type;
    const char *name;
    unsigned caps;
    int (*ready)(const GV_Database *db);
    int (*knn)(const GV_Database *db, const GV_IndexQuery *q, size_t k, GV_SearchResult *out);
    int (*range)(const GV_Database *db, const GV_IndexQuery *q, float radius,
                 GV_SearchResult *out, size_t max_results);
} GV_IndexOps;

/** @brief Adapter for the database's index type, or NULL when it has none (e.g. SPARSE). */
const GV_IndexOps *db_index_ops(const GV_Database *db);

typedef struct {
    GV_DistanceType metric;
    const char *filter_key;     /**< Optional key == value equality filter. */
    const char *filter_value;
    const GV_Filter *filter;    /**< Optional compiled filter expression. */
    uint64_t snapshot;          /**< MVCC read version (see db_search_spec_init). */
    int materialize;            /**< 1: results own a vector + metadata copy; 0: id + distance only. */
    int exhaustive;             /**< Force exact search regardless of db settings. */
    size_t nprobe;              /**< IVF overrides (0 = default). */
    size_t rerank;
    const GV_IdBitmap *allow;   /**< Optional resolved row filter, used instead of the filters above. */
} GV_DbSearchSpec;

/** @brief Default spec: @p metric, latest committed snapshot, no filter, materialized results. */
void db_search_spec_init(GV_DbSearchSpec *spec, const GV_Database *db, GV_DistanceType metric);

/**
 * @brief Filtered, MVCC-visible k-NN sorted by distance; caller holds the read lock.
 * @return Result count (0..k) or -1 on error.
 */
int db_search_exec_locked(const GV_Database *db, const float *query, size_t k,
                          GV_SearchResult *out, const GV_DbSearchSpec *spec);

/**
 * @brief db_search_exec_locked for @p nq queries in one shared exact scan; query i fills out[i * k] and counts[i].
 * @return 0, -1 on error, or 1 with nothing done when @p db does not answer @p spec by scanning its rows.
 */
int db_search_scan_locked(const GV_Database *db, const float *queries, size_t nq, size_t k,
                          GV_SearchResult *out, const GV_DbSearchSpec *spec, int *counts);

/**
 * @brief db_search_exec_locked for @p nq unfiltered queries that share the reading of rows, at the recall of separate ones.
 * @return 0, -1 on error, or 1 with nothing done when separate searches should answer.
 */
int db_search_group_locked(const GV_Database *db, const float *queries, size_t nq, size_t k,
                           GV_SearchResult *out, const GV_DbSearchSpec *spec, int *counts);

/** @brief Range search counterpart of db_search_exec_locked; caller holds db->rwlock (read). */
int db_range_exec_locked(const GV_Database *db, const float *query, float radius,
                         GV_SearchResult *out, size_t max_results, const GV_DbSearchSpec *spec);

/** @brief Locked k-NN returning id + distance only (MVCC-visible, nothing to free). */
int db_search_ids(const GV_Database *db, const float *query, size_t k,
                  GV_SearchResult *out, GV_DistanceType metric);

/** @brief db_search_with_filter_expr returning id + distance only (nothing to free). */
int db_search_ids_with_filter_expr(const GV_Database *db, const float *query, size_t k,
                                   GV_SearchResult *out, GV_DistanceType metric,
                                   const char *filter_expr);

/** @brief Locked k-NN with a spec; takes the read lock and updates query stats. */
int db_search_spec(const GV_Database *db, const float *query, size_t k,
                   GV_SearchResult *out, const GV_DbSearchSpec *spec);

/** @brief Metric the database was built for: COSINE when vectors are pre-normalised, else EUCLIDEAN. */
GV_DistanceType db_default_metric(const GV_Database *db);

/** @brief Current vector count, under the read lock. */
size_t db_count(const GV_Database *db);

/** @brief Copy the vectors of @p ids into @p out (n x dim); ok[i] = 1 when row i was copied. */
int db_copy_vectors(const GV_Database *db, const size_t *ids, size_t n, float *out,
                    unsigned char *ok);

/** @brief Insertion timestamps (ms) of @p ids; 0 for unknown ids. */
int db_get_insert_timestamps(const GV_Database *db, const size_t *ids, size_t n, uint64_t *out);

/** @brief Evaluate @p filter against each id's metadata; match[i] is 1, 0, or -1 on error. */
int db_filter_match_ids(const GV_Database *db, const GV_Filter *filter, const size_t *ids,
                        size_t n, int *match);

/** @brief Duplicate the @p key metadata value of each id into out[i] (NULL when absent); caller frees. */
int db_metadata_values_copy(const GV_Database *db, const size_t *ids, size_t n,
                            const char *key, char **out);

typedef void (*GV_SearchPoolTask)(void *ctx, size_t task);

/** @brief Run @p ntasks tasks on the shared search worker pool, inline for as long as it is busy. */
void gv_search_pool_run(size_t ntasks, GV_SearchPoolTask fn, void *ctx);

/** @brief How many runs have found the pool busy so far. */
size_t gv_search_pool_refused(void);

#ifdef __cplusplus
}
#endif

#endif
