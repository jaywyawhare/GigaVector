#include <stdint.h>
#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#include "core/types.h"
#include "core/memory.h"
#include "core/scope.h"
#include "storage/database.h"
#include "storage/db_internal.h"
#include "storage/db_index_ops.h"
#include "search/distance.h"
#include "search/filter.h"
#include "schema/vector.h"
#include "index/sparse_index.h"
#include "storage/sparse_vector.h"
#include "storage/tiered_storage.h"

void db_note_accesses(const GV_Database *db, const GV_SearchResult *r, int n) {
    if (n <= 0 || !db->tiering_enabled || !db->tiered_storage) return;
    for (int i = 0; i < n; i++) gv_db_record_vector_access((GV_Database *)db, r[i].id);
}

int db_search_at_version(const GV_Database *db, const float *query_data, size_t k,
                         GV_SearchResult *results, GV_DistanceType distance_type,
                         uint64_t snapshot) {
    if (db == NULL || query_data == NULL || results == NULL || k == 0) return -1;
    GV_DbSearchSpec spec;
    db_search_spec_init(&spec, db, distance_type);
    spec.snapshot = snapshot;
    return db_search_spec(db, query_data, k, results, &spec);
}

int db_search(const GV_Database *db, const float *query_data, size_t k,
              GV_SearchResult *results, GV_DistanceType distance_type) {
    if (db == NULL || query_data == NULL || results == NULL || k == 0) return -1;
    GV_DbSearchSpec spec;
    db_search_spec_init(&spec, db, distance_type);
    return db_search_spec(db, query_data, k, results, &spec);
}

int db_search_scored(const GV_Database *db, const float *query_data, size_t k,
                     GV_SearchResult *results, GV_DistanceType distance_type) {
    if (db == NULL || query_data == NULL || results == NULL || k == 0) return -1;
    return db_search_ids(db, query_data, k, results, distance_type);
}

int db_search_ivfpq_opts(const GV_Database *db, const float *query_data, size_t k,
                            GV_SearchResult *results, GV_DistanceType distance_type,
                            size_t nprobe_override, size_t rerank_top) {
    if (db == NULL || query_data == NULL || results == NULL || k == 0) return -1;
    GV_DbSearchSpec spec;
    db_search_spec_init(&spec, db, distance_type);
    if (db->index_type == GV_INDEX_TYPE_IVFPQ) {
        spec.nprobe = nprobe_override;
        spec.rerank = rerank_top;
    }
    return db_search_spec(db, query_data, k, results, &spec);
}

typedef struct {
    const GV_Database *db;
    const float *queries;
    GV_SearchResult *results;
    uint64_t *latency_us;
    int *counts;
    size_t qcount;
    size_t chunk;
    size_t k;
    GV_DbSearchSpec spec;
    GV_SearchOverride override;
    int error;
} BatchSearchJob;

/** @brief Pool task: run one chunk of the batch under the caller's read lock. */
static void db_batch_search_task(void *ctx, size_t task) {
    BatchSearchJob *job = (BatchSearchJob *)ctx;
    size_t dim = job->db->dimension;
    size_t begin = task * job->chunk;
    size_t end = begin + job->chunk < job->qcount ? begin + job->chunk : job->qcount;
    GV_SearchOverride prev = gv_search_override_set(job->override);
    for (size_t i = begin; i < end; i++) {
        size_t mark = gv_tls_arena_mark();
        uint64_t t0 = db_get_time_us();
        int r = db_search_exec_locked(job->db, job->queries + i * dim, job->k,
                                      job->results + i * job->k, &job->spec);
        job->latency_us[i] = db_get_time_us() - t0;
        gv_tls_arena_rewind(mark);
        if (job->counts != NULL) job->counts[i] = r > 0 ? r : 0;
        if (r < 0) __atomic_store_n(&job->error, 1, __ATOMIC_RELAXED);
    }
    gv_search_override_restore(prev);
}

/** @brief Shared body of db_search_batch and db_search_batch_ids; returns the total hit count. */
static int db_search_batch_run(const GV_Database *db, const float *queries, size_t qcount, size_t k,
                               GV_SearchResult *results, GV_DistanceType distance_type,
                               int materialize, int *counts) {
    if (db == NULL || queries == NULL || results == NULL || qcount == 0 || k == 0) {
        return -1;
    }
    if (qcount > SIZE_MAX / k) return -1;
    memset(results, 0, qcount * k * sizeof(GV_SearchResult));

    BatchSearchJob job;
    memset(&job, 0, sizeof(job));
    job.latency_us = (uint64_t *)gv_calloc(qcount, sizeof(uint64_t));
    if (job.latency_us == NULL) return -1;
    job.db = db;
    job.queries = queries;
    job.results = results;
    job.counts = counts;
    job.qcount = qcount;
    job.k = k;
    job.override = (GV_SearchOverride){ .ef_search = gv_search_override_ef(),
                                        .nprobe = gv_search_override_nprobe() };
    long ncpu = gv_get_cpu_count();
    size_t lanes = ncpu > 0 ? (size_t)ncpu * 4 : 4;
    job.chunk = (qcount + lanes - 1) / lanes;
    if (job.chunk == 0) job.chunk = 1;
    size_t ntasks = (qcount + job.chunk - 1) / job.chunk;

    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    __atomic_add_fetch(&((GV_Database *)db)->total_queries, qcount, __ATOMIC_RELAXED);
    db_search_spec_init(&job.spec, db, distance_type);
    job.spec.materialize = materialize;
    int *hits_of = counts != NULL ? counts : (int *)gv_calloc(qcount, sizeof(int));
    uint64_t t0 = db_get_time_us();
    int scan = hits_of ? db_search_scan_locked(db, queries, qcount, k, results, &job.spec, hits_of) : -1;
    if (scan > 0) scan = db_search_group_locked(db, queries, qcount, k, results, &job.spec, hits_of);
    if (counts == NULL) gv_free(hits_of);
    for (size_t i = 0; scan == 0 && i < qcount; i++) job.latency_us[i] = (db_get_time_us() - t0) / qcount;
    if (scan < 0) job.error = 1;
    if (scan > 0) gv_search_pool_run(ntasks, db_batch_search_task, &job);
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);

    for (size_t i = 0; i < qcount; i++) db_record_latency((GV_Database *)db, job.latency_us[i], 0);
    gv_free(job.latency_us);

    if (job.error) {
        gv_search_results_free(results, qcount * k);
        return -1;
    }
    size_t total = 0;
    for (size_t q = 0; q < qcount; q++) {
        size_t hits = 0;
        if (counts != NULL) {
            hits = (size_t)counts[q];
        } else {
            while (hits < k && results[q * k + hits].vector != NULL) hits++;
        }
        db_note_accesses(db, results + q * k, (int)hits);
        total += hits;
    }
    if (counts == NULL) return (int)(qcount * k);
    return (int)(total > (size_t)INT32_MAX ? INT32_MAX : total);
}

int db_search_batch(const GV_Database *db, const float *queries, size_t qcount, size_t k,
                       GV_SearchResult *results, GV_DistanceType distance_type) {
    return db_search_batch_run(db, queries, qcount, k, results, distance_type, 1, NULL);
}

int db_search_batch_ids(const GV_Database *db, const float *queries, size_t qcount, size_t k,
                        GV_SearchResult *results, GV_DistanceType distance_type, int *counts) {
    if (counts == NULL) return -1;
    return db_search_batch_run(db, queries, qcount, k, results, distance_type, 0, counts);
}

void gv_search_results_free(GV_SearchResult *results, size_t count) {
    if (!results) return;
    for (size_t i = 0; i < count; i++) {
        if (results[i].vector) {
            vector_destroy((GV_Vector *)results[i].vector);
            results[i].vector = NULL;
        }
        if (results[i].is_sparse && results[i].sparse_vector) {
            sparse_vector_destroy((GV_SparseVector *)results[i].sparse_vector);
            results[i].sparse_vector = NULL;
        }
    }
}

int db_search_filtered(const GV_Database *db, const float *query_data, size_t k,
                          GV_SearchResult *results, GV_DistanceType distance_type,
                          const char *filter_key, const char *filter_value) {
    if (db == NULL || query_data == NULL || results == NULL || k == 0) {
        return -1;
    }
    GV_DbSearchSpec spec;
    db_search_spec_init(&spec, db, distance_type);
    if (filter_key != NULL && filter_value != NULL) {
        spec.filter_key = filter_key;
        spec.filter_value = filter_value;
    }
    return db_search_spec(db, query_data, k, results, &spec);
}

/** @brief Parse @p filter_expr and run a filtered k-NN, materialized or id + distance only. */
static int db_search_filter_expr_impl(const GV_Database *db, const float *query_data, size_t k,
                                      GV_SearchResult *results, GV_DistanceType distance_type,
                                      const char *filter_expr, int materialize) {
    if (db == NULL || query_data == NULL || results == NULL || k == 0 || filter_expr == NULL) {
        return -1;
    }
    GV_Filter *filter = filter_parse(filter_expr);
    if (filter == NULL) {
        return -1;
    }
    GV_DbSearchSpec spec;
    db_search_spec_init(&spec, db, distance_type);
    spec.materialize = materialize;
    const char *key = NULL, *value = NULL;
    if (filter_single_equality(filter, &key, &value)) {
        spec.filter_key = key;
        spec.filter_value = value;
    } else {
        spec.filter = filter;
    }
    int n = db_search_spec(db, query_data, k, results, &spec);
    filter_destroy(filter);
    return n;
}

int db_search_with_filter_expr(const GV_Database *db, const float *query_data, size_t k,
                                  GV_SearchResult *results, GV_DistanceType distance_type,
                                  const char *filter_expr) {
    return db_search_filter_expr_impl(db, query_data, k, results, distance_type, filter_expr, 1);
}

int db_search_ids_with_filter_expr(const GV_Database *db, const float *query_data, size_t k,
                                   GV_SearchResult *results, GV_DistanceType distance_type,
                                   const char *filter_expr) {
    return db_search_filter_expr_impl(db, query_data, k, results, distance_type, filter_expr, 0);
}

void db_set_exact_search_threshold(GV_Database *db, size_t threshold) {
    if (db == NULL) {
        return;
    }
    db->exact_search_threshold = threshold;
}

void db_set_force_exact_search(GV_Database *db, int enabled) {
    if (db == NULL) {
        return;
    }
    db->force_exact_search = enabled ? 1 : 0;
}

void db_set_batch_clusters(GV_Database *db, int enabled) {
    if (db == NULL) return;
    db_write_lock(db);
    db->batch_clusters = enabled ? 1 : 0;
    pthread_rwlock_unlock(&db->rwlock);
}

int db_search_sparse(const GV_Database *db, const uint32_t *indices, const float *values,
                        size_t nnz, size_t k, GV_SearchResult *results, GV_DistanceType distance_type) {
    if (db == NULL || db->index_type != GV_INDEX_TYPE_SPARSE || results == NULL || k == 0) {
        return -1;
    }
    if ((indices == NULL || values == NULL) && nnz > 0) {
        return -1;
    }
    GV_SparseVector *query = sparse_vector_create(db->dimension, indices, values, nnz);
    if (query == NULL) {
        return -1;
    }
    uint64_t start_us = db_get_time_us();
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    __atomic_add_fetch(&((GV_Database *)db)->total_queries, 1, __ATOMIC_RELAXED);
    int r = db->sparse_index ? sparse_index_search(db->sparse_index, query, k, results, distance_type) : 0;
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    sparse_vector_destroy(query);
    db_record_latency((GV_Database *)db, db_get_time_us() - start_us, 0);
    return r;
}

/** @brief Radius is valid unless NaN, or negative for a metric whose distances cannot be. */
static int db_radius_ok(float radius, GV_DistanceType metric) {
    if (isnan(radius)) return 0;
    return radius >= 0.0f || metric == GV_DISTANCE_DOT_PRODUCT;
}


/** @brief Shared body of both range searches. */
static int db_range_run(const GV_Database *db, const float *query_data, float radius,
                        GV_SearchResult *results, size_t max_results, GV_DistanceType distance_type,
                        const char *filter_key, const char *filter_value, int materialize) {
    if (db == NULL || query_data == NULL || results == NULL || max_results == 0 ||
        !db_radius_ok(radius, distance_type)) {
        return -1;
    }
    GV_DbSearchSpec spec;
    db_search_spec_init(&spec, db, distance_type);
    if (filter_key != NULL && filter_value != NULL) {
        spec.filter_key = filter_key;
        spec.filter_value = filter_value;
    }
    spec.materialize = materialize;
    size_t mark = gv_tls_arena_mark();
    uint64_t start_us = db_get_time_us();
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    __atomic_add_fetch(&((GV_Database *)db)->total_range_queries, 1, __ATOMIC_RELAXED);
    int r = db_range_exec_locked(db, query_data, radius, results, max_results, &spec);
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    gv_tls_arena_rewind(mark);
    db_record_latency((GV_Database *)db, db_get_time_us() - start_us, 0);
    db_note_accesses(db, results, r);
    return r;
}

int db_range_search(const GV_Database *db, const float *query_data, float radius,
                       GV_SearchResult *results, size_t max_results, GV_DistanceType distance_type) {
    return db_range_run(db, query_data, radius, results, max_results, distance_type, NULL, NULL, 1);
}

int db_range_search_ids(const GV_Database *db, const float *query_data, float radius,
                        GV_SearchResult *results, size_t max_results, GV_DistanceType distance_type) {
    return db_range_run(db, query_data, radius, results, max_results, distance_type, NULL, NULL, 0);
}

int db_range_search_filtered(const GV_Database *db, const float *query_data, float radius,
                                 GV_SearchResult *results, size_t max_results,
                                 GV_DistanceType distance_type,
                                 const char *filter_key, const char *filter_value) {
    return db_range_run(db, query_data, radius, results, max_results, distance_type,
                        filter_key, filter_value, 1);
}
