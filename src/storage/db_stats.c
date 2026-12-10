#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <time.h>

#include "storage/db_internal.h"
#include "core/memory.h"
#include "storage/soa_storage.h"
#include "storage/wal.h"
#include "index/kdtree.h"
#include "core/compat.h"

void db_set_cosine_normalized(GV_Database *db, int enabled) {
    if (db == NULL) {
        return;
    }
    db->cosine_normalized = enabled ? 1 : 0;
}

void db_get_stats(const GV_Database *db, GV_DBStats *out) {
    if (db == NULL || out == NULL) {
        return;
    }
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    out->total_inserts = __atomic_load_n(&db->total_inserts, __ATOMIC_RELAXED);
    out->total_queries = __atomic_load_n(&db->total_queries, __ATOMIC_RELAXED);
    out->total_range_queries = __atomic_load_n(&db->total_range_queries, __ATOMIC_RELAXED);
    out->total_wal_records = __atomic_load_n(&db->total_wal_records, __ATOMIC_RELAXED);
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
}

size_t db_estimate_vector_memory(size_t dimension) {
    size_t data_size = dimension * sizeof(float);
    size_t metadata_overhead = 64; /* average metadata bytes per vector */
    size_t storage_overhead = sizeof(int) + sizeof(void *);
    return data_size + metadata_overhead + storage_overhead;
}

void db_update_memory_usage(GV_Database *db) {
    if (db == NULL) {
        return;
    }

    size_t total_memory = 0;

    total_memory += sizeof(GV_Database);

    if (db->soa_storage != NULL) {
        size_t vector_memory = db_estimate_vector_memory(db->soa_storage->dimension);
        total_memory += sizeof(GV_SoAStorage);
        total_memory += db->soa_storage->count * vector_memory;
        total_memory += db->soa_storage->capacity *
                        (sizeof(GV_Metadata *) + 3 * sizeof(uint64_t) + sizeof(uint8_t));
    }

    if (db->index_type == GV_INDEX_TYPE_KDTREE) {
        total_memory += db->count * (sizeof(GV_KDNode) + sizeof(size_t));
    } else if (db->index_type == GV_INDEX_TYPE_HNSW) {
        total_memory += db->count * (sizeof(void *) * 2); /* rough estimate */
    } else if (db->index_type == GV_INDEX_TYPE_IVFPQ) {
        total_memory += db->count * (sizeof(void *) * 2); /* rough estimate */
    }

    if (db->metadata_index != NULL) {
        total_memory += db->count * 100; /* rough estimate: 100 bytes per entry */
    }

    __atomic_store_n(&db->current_memory_bytes, total_memory, __ATOMIC_RELAXED);
}

uint64_t db_get_time_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

#define DB_LATENCY_BUCKETS 8

static int db_init_latency_histogram(GV_LatencyHistogram *hist, size_t bucket_count) {
    memset(hist, 0, sizeof(*hist));
    uint64_t *buckets = (uint64_t *)gv_calloc(bucket_count, sizeof(uint64_t));
    double *bounds = (double *)gv_alloc(bucket_count * sizeof(double));
    if (buckets == NULL || bounds == NULL) {
        gv_free(buckets);
        gv_free(bounds);
        return -1;
    }
    for (size_t i = 0; i < bucket_count; ++i) {
        bounds[i] = pow(10.0, (double)(i + 1));
    }
    hist->buckets = buckets;
    hist->bucket_boundaries = bounds;
    hist->bucket_count = bucket_count;
    return 0;
}

static void db_free_latency_histogram(GV_LatencyHistogram *hist) {
    gv_free(hist->buckets);
    gv_free(hist->bucket_boundaries);
    memset(hist, 0, sizeof(*hist));
}

void db_stats_init(GV_Database *db) {
    memset(&db->query_rate, 0, sizeof(db->query_rate));
    memset(&db->insert_rate, 0, sizeof(db->insert_rate));
    memset(&db->recall_metrics, 0, sizeof(db->recall_metrics));
    (void)db_init_latency_histogram(&db->insert_latency_hist, DB_LATENCY_BUCKETS);
    (void)db_init_latency_histogram(&db->search_latency_hist, DB_LATENCY_BUCKETS);
}

void db_stats_fini(GV_Database *db) {
    db_free_latency_histogram(&db->insert_latency_hist);
    db_free_latency_histogram(&db->search_latency_hist);
}

/** @brief Record one latency sample with relaxed atomics. */
static void db_add_latency_sample(GV_LatencyHistogram *hist, uint64_t latency_us) {
    if (hist->buckets == NULL || hist->bucket_count == 0) {
        return;
    }
    __atomic_add_fetch(&hist->total_samples, 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&hist->sum_latency_us, latency_us, __ATOMIC_RELAXED);

    size_t b = hist->bucket_count - 1;
    for (size_t i = 0; i < hist->bucket_count; ++i) {
        if (latency_us <= (uint64_t)hist->bucket_boundaries[i]) {
            b = i;
            break;
        }
    }
    __atomic_add_fetch(&hist->buckets[b], 1, __ATOMIC_RELAXED);
}

/** @brief Count one event in the lock-free per-second window. */
static void rate_window_record(GV_RateWindow *w, uint64_t now_us) {
    uint64_t sec = now_us / 1000000u;
    size_t i = (size_t)(sec % GV_RATE_WINDOW_S);
    uint64_t zero = 0;
    __atomic_compare_exchange_n(&w->first_us, &zero, now_us, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    uint64_t seen = __atomic_load_n(&w->second[i], __ATOMIC_ACQUIRE);
    if (seen < sec &&
        __atomic_compare_exchange_n(&w->second[i], &seen, sec, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        __atomic_store_n(&w->count[i], 0, __ATOMIC_RELEASE);
    }
    __atomic_add_fetch(&w->count[i], 1, __ATOMIC_RELAXED);
}

double db_rate_window_rate(const GV_RateWindow *w, uint64_t now_us) {
    uint64_t first = __atomic_load_n(&w->first_us, __ATOMIC_RELAXED);
    if (first == 0 || now_us < first) return 0.0;
    uint64_t sec = now_us / 1000000u;
    uint64_t total = 0;
    for (size_t i = 0; i < GV_RATE_WINDOW_S; i++) {
        uint64_t s = __atomic_load_n(&w->second[i], __ATOMIC_ACQUIRE);
        if (s <= sec && sec - s < GV_RATE_WINDOW_S) total += __atomic_load_n(&w->count[i], __ATOMIC_RELAXED);
    }
    if (total == 0) return 0.0;
    double span = (double)(GV_RATE_WINDOW_S - 1) + (double)(now_us % 1000000u) / 1e6;
    double alive = (double)(now_us - first) / 1e6;
    if (alive < 1.0) alive = 1.0;
    return (double)total / (alive < span ? alive : span);
}

void db_record_latency_at(GV_Database *db, uint64_t latency_us, int is_insert, uint64_t now_us) {
    if (db == NULL) {
        return;
    }
    if (is_insert) {
        db_add_latency_sample(&db->insert_latency_hist, latency_us);
        rate_window_record(&db->insert_rate, now_us);
    } else {
        db_add_latency_sample(&db->search_latency_hist, latency_us);
        rate_window_record(&db->query_rate, now_us);
    }
}

void db_record_latency(GV_Database *db, uint64_t latency_us, int is_insert) {
    db_record_latency_at(db, latency_us, is_insert, db_get_time_us());
}

int db_latency_snapshot(const GV_Database *db, int is_insert, GV_LatencyHistogram *out) {
    if (db == NULL || out == NULL) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    const GV_LatencyHistogram *h = is_insert ? &db->insert_latency_hist : &db->search_latency_hist;
    if (h->buckets == NULL || h->bucket_count == 0 ||
        __atomic_load_n(&h->total_samples, __ATOMIC_RELAXED) == 0) {
        return 0;
    }
    if (db_init_latency_histogram(out, h->bucket_count) != 0) {
        return -1;
    }
    memcpy(out->bucket_boundaries, h->bucket_boundaries, h->bucket_count * sizeof(double));
    for (size_t i = 0; i < h->bucket_count; i++) {
        out->buckets[i] = __atomic_load_n(&h->buckets[i], __ATOMIC_RELAXED);
    }
    out->total_samples = __atomic_load_n(&h->total_samples, __ATOMIC_RELAXED);
    out->sum_latency_us = __atomic_load_n(&h->sum_latency_us, __ATOMIC_RELAXED);
    return 0;
}

void db_record_recall(GV_Database *db, double recall) {
    if (db == NULL || recall < 0.0 || recall > 1.0) {
        return;
    }

    pthread_mutex_lock(&db->observability_mutex);

    db->recall_metrics.total_queries++;

    double total = db->recall_metrics.avg_recall * (double)(db->recall_metrics.total_queries - 1) + recall;
    db->recall_metrics.avg_recall = total / (double)db->recall_metrics.total_queries;

    if (db->recall_metrics.total_queries == 1) {
        db->recall_metrics.min_recall = recall;
        db->recall_metrics.max_recall = recall;
    } else {
        if (recall < db->recall_metrics.min_recall) {
            db->recall_metrics.min_recall = recall;
        }
        if (recall > db->recall_metrics.max_recall) {
            db->recall_metrics.max_recall = recall;
        }
    }

    pthread_mutex_unlock(&db->observability_mutex);
}

int db_get_detailed_stats(const GV_Database *db, GV_DetailedStats *out) {
    if (db == NULL || out == NULL) {
        return -1;
    }

    memset(out, 0, sizeof(GV_DetailedStats));

    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    pthread_mutex_lock((pthread_mutex_t *)&db->observability_mutex);

    out->basic_stats.total_inserts = __atomic_load_n(&db->total_inserts, __ATOMIC_RELAXED);
    out->basic_stats.total_queries = __atomic_load_n(&db->total_queries, __ATOMIC_RELAXED);
    out->basic_stats.total_range_queries = __atomic_load_n(&db->total_range_queries, __ATOMIC_RELAXED);
    out->basic_stats.total_wal_records = __atomic_load_n(&db->total_wal_records, __ATOMIC_RELAXED);

    GV_Database *db_nonconst = (GV_Database *)db;
    (void)db_latency_snapshot(db, 1, &out->insert_latency);
    (void)db_latency_snapshot(db, 0, &out->search_latency);

    uint64_t now_us = db_get_time_us();
    out->queries_per_second = db_rate_window_rate(&db->query_rate, now_us);
    out->inserts_per_second = db_rate_window_rate(&db->insert_rate, now_us);
    out->last_qps_update_time = now_us;

    db_update_memory_usage((GV_Database *)db);
    out->memory.total_bytes = db->current_memory_bytes;

    if (db->soa_storage != NULL) {
        size_t vector_memory = db_estimate_vector_memory(db->soa_storage->dimension);
        out->memory.soa_storage_bytes = sizeof(GV_SoAStorage) +
            db->soa_storage->count * vector_memory +
            db->soa_storage->capacity * (sizeof(GV_Metadata *) + sizeof(int));
    }

    if (db->index_type == GV_INDEX_TYPE_KDTREE) {
        out->memory.index_bytes = db->count * (sizeof(void *) * 3); /* rough estimate */
    } else if (db->index_type == GV_INDEX_TYPE_HNSW || db->index_type == GV_INDEX_TYPE_IVFPQ) {
        out->memory.index_bytes = db->count * (sizeof(void *) * 2); /* rough estimate */
    }

    if (db->metadata_index != NULL) {
        out->memory.metadata_index_bytes = db->count * 100; /* rough estimate */
    }

    out->memory.wal_bytes = (size_t)wal_size(db->wal);

    out->recall.total_queries = db_nonconst->recall_metrics.total_queries;
    out->recall.avg_recall = db_nonconst->recall_metrics.avg_recall;
    out->recall.min_recall = db_nonconst->recall_metrics.min_recall;
    out->recall.max_recall = db_nonconst->recall_metrics.max_recall;

    if (db->soa_storage != NULL) {
        size_t deleted_count = db->soa_storage->deleted_count;
        out->deleted_vector_count = deleted_count;
        out->deleted_ratio = (db->soa_storage->count > 0) ?
            (double)deleted_count / (double)db->soa_storage->count : 0.0;
    }

    if (out->deleted_ratio > 0.5) {
        out->health_status = -2; /* Unhealthy */
    } else if (out->deleted_ratio > 0.2) {
        out->health_status = -1; /* Degraded */
    } else {
        out->health_status = 0; /* Healthy */
    }

    pthread_mutex_unlock((pthread_mutex_t *)&db->observability_mutex);
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);

    return 0;
}

void db_free_detailed_stats(GV_DetailedStats *stats) {
    if (stats == NULL) {
        return;
    }

    if (stats->insert_latency.buckets != NULL) {
        gv_free(stats->insert_latency.buckets);
        stats->insert_latency.buckets = NULL;
    }
    if (stats->insert_latency.bucket_boundaries != NULL) {
        gv_free(stats->insert_latency.bucket_boundaries);
        stats->insert_latency.bucket_boundaries = NULL;
    }
    if (stats->search_latency.buckets != NULL) {
        gv_free(stats->search_latency.buckets);
        stats->search_latency.buckets = NULL;
    }
    if (stats->search_latency.bucket_boundaries != NULL) {
        gv_free(stats->search_latency.bucket_boundaries);
        stats->search_latency.bucket_boundaries = NULL;
    }
}

int db_health_check(const GV_Database *db) {
    if (db == NULL) {
        return -2; /* Unhealthy */
    }

    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);

    int health = 0; /* Healthy by default */

    if (db->soa_storage != NULL) {
        double deleted_ratio = (db->soa_storage->count > 0) ?
            (double)db->soa_storage->deleted_count / (double)db->soa_storage->count : 0.0;

        if (deleted_ratio > 0.5) {
            health = -2; /* Unhealthy */
        } else if (deleted_ratio > 0.2) {
            health = -1; /* Degraded */
        }
    }

    if (db->resource_limits.max_memory_bytes > 0) {
        db_update_memory_usage((GV_Database *)db);
        if (db->current_memory_bytes > db->resource_limits.max_memory_bytes) {
            health = -1; /* Degraded */
        }
    }

    if (db->resource_limits.max_vectors > 0) {
        if (db->count > db->resource_limits.max_vectors) {
            health = -1; /* Degraded */
        }
    }

    if (db->wal != NULL && wal_is_failed(db->wal)) {
        health = -2;
    }

    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);

    return health;
}
