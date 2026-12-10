#include <pthread.h>
#include <stdint.h>

#include "storage/db_internal.h"

/** @brief max_vectors/max_memory check shared by the locked and public entry points. */
static int db_capacity_ok(GV_Database *db, size_t live, size_t additional_vectors,
                          size_t additional_memory) {
    size_t max_vectors = __atomic_load_n(&db->resource_limits.max_vectors, __ATOMIC_RELAXED);
    size_t max_memory = __atomic_load_n(&db->resource_limits.max_memory_bytes, __ATOMIC_RELAXED);
    if (max_vectors > 0 && (additional_vectors > max_vectors || live > max_vectors - additional_vectors)) {
        return 0;
    }
    if (max_memory > 0) {
        size_t cur = __atomic_load_n(&db->current_memory_bytes, __ATOMIC_RELAXED);
        if (additional_memory > max_memory || cur > max_memory - additional_memory) return 0;
    }
    return 1;
}

int db_check_resource_limits(GV_Database *db, size_t additional_vectors, size_t additional_memory) {
    if (db == NULL) {
        return -1;
    }
    if (additional_memory == 0) {
        size_t limit = __atomic_load_n(&db->resource_limits.max_concurrent_operations, __ATOMIC_RELAXED);
        if (limit > 0 && __atomic_load_n(&db->current_concurrent_ops, __ATOMIC_ACQUIRE) >= limit) {
            return -1;
        }
    }
    size_t live = additional_vectors > 0 ? __atomic_load_n(&db->count, __ATOMIC_ACQUIRE) : 0;
    return db_capacity_ok(db, live, additional_vectors, additional_memory) ? 0 : -1;
}

int db_check_capacity_locked(GV_Database *db, size_t additional_vectors) {
    if (db == NULL) return -1;
    size_t per_vec = db_estimate_vector_memory(db->dimension);
    size_t add_mem = (additional_vectors > 0 && per_vec > SIZE_MAX / additional_vectors)
                         ? SIZE_MAX : per_vec * additional_vectors;
    return db_capacity_ok(db, db->count, additional_vectors, add_mem) ? 0 : -1;
}

int db_try_begin_op(GV_Database *db) {
    if (db == NULL) return -1;
    size_t limit = __atomic_load_n(&db->resource_limits.max_concurrent_operations, __ATOMIC_RELAXED);
    size_t cur = __atomic_load_n(&db->current_concurrent_ops, __ATOMIC_RELAXED);
    do {
        if (limit > 0 && cur >= limit) return -1;
    } while (!__atomic_compare_exchange_n(&db->current_concurrent_ops, &cur, cur + 1, 1,
                                          __ATOMIC_ACQ_REL, __ATOMIC_RELAXED));
    return 0;
}

void db_increment_concurrent_ops(GV_Database *db) {
    if (db == NULL) {
        return;
    }
    __atomic_add_fetch(&db->current_concurrent_ops, 1, __ATOMIC_ACQ_REL);
}

void db_decrement_concurrent_ops(GV_Database *db) {
    if (db == NULL) {
        return;
    }
    size_t cur = __atomic_load_n(&db->current_concurrent_ops, __ATOMIC_RELAXED);
    while (cur > 0 && !__atomic_compare_exchange_n(&db->current_concurrent_ops, &cur, cur - 1, 1,
                                                   __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
    }
}

int db_set_resource_limits(GV_Database *db, const GV_ResourceLimits *limits) {
    if (db == NULL || limits == NULL) {
        return -1;
    }

    pthread_mutex_lock(&db->resource_mutex);
    __atomic_store_n(&db->resource_limits.max_memory_bytes, limits->max_memory_bytes, __ATOMIC_RELAXED);
    __atomic_store_n(&db->resource_limits.max_vectors, limits->max_vectors, __ATOMIC_RELAXED);
    __atomic_store_n(&db->resource_limits.max_concurrent_operations,
                     limits->max_concurrent_operations, __ATOMIC_RELAXED);
    pthread_mutex_unlock(&db->resource_mutex);

    db_update_memory_usage(db);

    return 0;
}

void db_get_resource_limits(const GV_Database *db, GV_ResourceLimits *limits) {
    if (db == NULL || limits == NULL) {
        return;
    }

    pthread_mutex_lock((pthread_mutex_t *)&db->resource_mutex);
    limits->max_memory_bytes = db->resource_limits.max_memory_bytes;
    limits->max_vectors = db->resource_limits.max_vectors;
    limits->max_concurrent_operations = db->resource_limits.max_concurrent_operations;
    pthread_mutex_unlock((pthread_mutex_t *)&db->resource_mutex);
}

size_t db_get_memory_usage(const GV_Database *db) {
    if (db == NULL) {
        return 0;
    }

    db_update_memory_usage((GV_Database *)db);

    pthread_mutex_lock((pthread_mutex_t *)&db->resource_mutex);
    size_t usage = db->current_memory_bytes;
    pthread_mutex_unlock((pthread_mutex_t *)&db->resource_mutex);

    return usage;
}

size_t db_get_concurrent_operations(const GV_Database *db) {
    if (db == NULL) {
        return 0;
    }

    size_t ops = __atomic_load_n(&db->current_concurrent_ops, __ATOMIC_ACQUIRE);

    return ops;
}
