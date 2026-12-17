/*
 * tiered_storage.c - Tiered hot/warm/cold storage management for GigaVector.
 *
 * Strategy:
 *   HOT:  age < hot_max_age_seconds
 *   WARM: hot_max_age_seconds <= age < warm_max_age_seconds
 *   COLD: age >= warm_max_age_seconds
 *
 * The manager keeps a per-slot insertion timestamp (microseconds since epoch).
 * Classification is performed on-demand from the current wall-clock time.
 * Tiers are a classification only: rows stay in the database's SoA storage;
 * callers (stats, compact_store, eviction policies) act on the reported tier.
 */

#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <time.h>
#include <sys/time.h>

#include "storage/tiered_storage.h"
#include "core/memory.h"
#include "storage/database.h"
#include "storage/soa_storage.h"
#include "storage/db_internal.h"

struct GV_TieredStorageManager {
    uint64_t      *insert_times_us; /**< Per-slot insertion timestamp (us since epoch). */
    uint32_t      *access_counts;   /**< Per-slot access counter (Phase 4). */
    uint64_t      *last_access_us;  /**< Per-slot last-access timestamp (us; 0 = never). */
    size_t         capacity;        /**< Allocated slots. */
    uint64_t       hot_cutoff_us;   /**< Age-HOT rows inserted before this are WARM (hot_max_vectors cap); 0 = no cap. */
    pthread_rwlock_t lock;          /**< Shared for per-slot atomic updates, exclusive to grow or remap the arrays. */
};

static uint64_t ts_now_us(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (uint64_t)tv.tv_sec * 1000000ULL + (uint64_t)tv.tv_usec;
}

/** Grow the manager's parallel per-slot arrays to cover at least @p required slots; exclusive lock held. */
static int ts_grow(GV_TieredStorageManager *mgr, size_t required) {
    if (required <= mgr->capacity) return 0;
    size_t new_cap = mgr->capacity ? mgr->capacity * 2 : 64;
    while (new_cap < required) new_cap *= 2;

    uint64_t *new_ins = (uint64_t *)gv_realloc(mgr->insert_times_us, new_cap * sizeof(uint64_t));
    if (!new_ins) return -1;
    mgr->insert_times_us = new_ins;
    uint32_t *new_acc = (uint32_t *)gv_realloc(mgr->access_counts, new_cap * sizeof(uint32_t));
    if (!new_acc) return -1;
    mgr->access_counts = new_acc;
    uint64_t *new_last = (uint64_t *)gv_realloc(mgr->last_access_us, new_cap * sizeof(uint64_t));
    if (!new_last) return -1;
    mgr->last_access_us = new_last;

    memset(mgr->insert_times_us + mgr->capacity, 0, (new_cap - mgr->capacity) * sizeof(uint64_t));
    memset(mgr->access_counts   + mgr->capacity, 0, (new_cap - mgr->capacity) * sizeof(uint32_t));
    memset(mgr->last_access_us  + mgr->capacity, 0, (new_cap - mgr->capacity) * sizeof(uint64_t));
    mgr->capacity = new_cap;
    return 0;
}

/** @brief Take the lock shared with @p vec_id inside the arrays, growing them first when needed; -1 on OOM. */
static int ts_lock_slot(GV_TieredStorageManager *mgr, size_t vec_id) {
    pthread_rwlock_rdlock(&mgr->lock);
    if (vec_id < mgr->capacity) return 0;
    pthread_rwlock_unlock(&mgr->lock);
    pthread_rwlock_wrlock(&mgr->lock);
    int rc = ts_grow(mgr, vec_id + 1);
    pthread_rwlock_unlock(&mgr->lock);
    if (rc != 0) return -1;
    pthread_rwlock_rdlock(&mgr->lock);
    return 0;
}

GV_TieredStorageManager *tiered_storage_create(size_t initial_capacity) {
    GV_TieredStorageManager *mgr =
        (GV_TieredStorageManager *)gv_calloc(1, sizeof(GV_TieredStorageManager));
    if (!mgr) return NULL;

    if (initial_capacity == 0) initial_capacity = 64;
    mgr->insert_times_us = (uint64_t *)gv_calloc(initial_capacity, sizeof(uint64_t));
    mgr->access_counts   = (uint32_t *)gv_calloc(initial_capacity, sizeof(uint32_t));
    mgr->last_access_us  = (uint64_t *)gv_calloc(initial_capacity, sizeof(uint64_t));
    if (!mgr->insert_times_us || !mgr->access_counts || !mgr->last_access_us ||
        pthread_rwlock_init(&mgr->lock, NULL) != 0) {
        gv_free(mgr->insert_times_us);
        gv_free(mgr->access_counts);
        gv_free(mgr->last_access_us);
        gv_free(mgr);
        return NULL;
    }
    mgr->capacity = initial_capacity;
    return mgr;
}

void tiered_storage_destroy(GV_TieredStorageManager *mgr) {
    if (!mgr) return;
    pthread_rwlock_destroy(&mgr->lock);
    gv_free(mgr->insert_times_us);
    gv_free(mgr->access_counts);
    gv_free(mgr->last_access_us);
    gv_free(mgr);
}

int tiered_storage_record_insert(GV_TieredStorageManager *mgr,
                                  size_t vec_id,
                                  uint64_t insert_time_us) {
    if (!mgr) return -1;
    if (ts_lock_slot(mgr, vec_id) != 0) return -1;
    __atomic_store_n(&mgr->insert_times_us[vec_id], insert_time_us, __ATOMIC_RELAXED);
    __atomic_store_n(&mgr->access_counts[vec_id], 0, __ATOMIC_RELAXED);
    __atomic_store_n(&mgr->last_access_us[vec_id], 0, __ATOMIC_RELAXED);
    pthread_rwlock_unlock(&mgr->lock);
    return 0;
}

int tiered_storage_set_insert_time(GV_TieredStorageManager *mgr,
                                    size_t vec_id,
                                    uint64_t insert_time_us) {
    if (!mgr) return -1;
    pthread_rwlock_rdlock(&mgr->lock);
    int rc = -1;
    if (vec_id < mgr->capacity) {
        __atomic_store_n(&mgr->insert_times_us[vec_id], insert_time_us, __ATOMIC_RELAXED);
        rc = 0;
    }
    pthread_rwlock_unlock(&mgr->lock);
    return rc;
}

int tiered_storage_record_access(GV_TieredStorageManager *mgr,
                                 size_t vec_id,
                                 uint64_t access_time_us) {
    if (!mgr) return -1;
    if (access_time_us == 0) access_time_us = ts_now_us();
    if (ts_lock_slot(mgr, vec_id) != 0) return -1;
    uint32_t c = __atomic_load_n(&mgr->access_counts[vec_id], __ATOMIC_RELAXED);
    while (c != UINT32_MAX &&
           !__atomic_compare_exchange_n(&mgr->access_counts[vec_id], &c, c + 1, 1,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    }
    __atomic_store_n(&mgr->last_access_us[vec_id], access_time_us, __ATOMIC_RELAXED);
    pthread_rwlock_unlock(&mgr->lock);
    return 0;
}

int tiered_storage_get_access(const GV_TieredStorageManager *mgr,
                              size_t vec_id,
                              uint32_t *access_count_out,
                              uint64_t *last_access_us_out) {
    if (!mgr) return -1;
    GV_TieredStorageManager *m = (GV_TieredStorageManager *)mgr;
    pthread_rwlock_rdlock(&m->lock);
    if (vec_id >= m->capacity) {
        pthread_rwlock_unlock(&m->lock);
        return -1;
    }
    if (access_count_out)   *access_count_out   = __atomic_load_n(&m->access_counts[vec_id], __ATOMIC_RELAXED);
    if (last_access_us_out) *last_access_us_out = __atomic_load_n(&m->last_access_us[vec_id], __ATOMIC_RELAXED);
    pthread_rwlock_unlock(&m->lock);
    return 0;
}

int tiered_storage_remap(GV_TieredStorageManager *mgr, const size_t *index_map,
                         size_t old_count, size_t new_count) {
    if (!mgr || (old_count > 0 && !index_map)) return -1;
    pthread_rwlock_wrlock(&mgr->lock);
    size_t cap = new_count > 64 ? new_count : 64;
    uint64_t *ins = (uint64_t *)gv_calloc(cap, sizeof(uint64_t));
    uint32_t *acc = (uint32_t *)gv_calloc(cap, sizeof(uint32_t));
    uint64_t *last = (uint64_t *)gv_calloc(cap, sizeof(uint64_t));
    if (!ins || !acc || !last) {
        gv_free(ins);
        gv_free(acc);
        gv_free(last);
        pthread_rwlock_unlock(&mgr->lock);
        return -1;
    }
    size_t limit = old_count < mgr->capacity ? old_count : mgr->capacity;
    for (size_t i = 0; i < limit; i++) {
        size_t j = index_map[i];
        if (j == (size_t)-1 || j >= new_count) continue;
        ins[j] = mgr->insert_times_us[i];
        acc[j] = mgr->access_counts[i];
        last[j] = mgr->last_access_us[i];
    }
    gv_free(mgr->insert_times_us);
    gv_free(mgr->access_counts);
    gv_free(mgr->last_access_us);
    mgr->insert_times_us = ins;
    mgr->access_counts = acc;
    mgr->last_access_us = last;
    mgr->capacity = cap;
    pthread_rwlock_unlock(&mgr->lock);
    return 0;
}

GV_StorageTier tiered_storage_classify(const GV_Database *db, size_t vec_id) {
    if (!db || !db->tiered_storage || !db->tiering_enabled)
        return GV_TIER_HOT;

    GV_TieredStorageManager *mgr = db->tiered_storage;

    pthread_rwlock_rdlock(&mgr->lock);
    if (vec_id >= mgr->capacity) {
        pthread_rwlock_unlock(&mgr->lock);
        return GV_TIER_HOT;
    }
    uint64_t insert_us  = __atomic_load_n(&mgr->insert_times_us[vec_id], __ATOMIC_RELAXED);
    uint32_t acc_count  = __atomic_load_n(&mgr->access_counts[vec_id], __ATOMIC_RELAXED);
    uint64_t last_acc   = __atomic_load_n(&mgr->last_access_us[vec_id], __ATOMIC_RELAXED);
    uint64_t hot_cutoff = __atomic_load_n(&mgr->hot_cutoff_us, __ATOMIC_RELAXED);
    pthread_rwlock_unlock(&mgr->lock);

    uint64_t now_us = ts_now_us();

    /* Phase 4 recency promotion: a vector accessed within the recency window is
     * part of the hot working set and stays HOT regardless of insertion age. */
    if (db->access_recency_window_seconds > 0 && last_acc > 0) {
        uint64_t since_sec = (now_us > last_acc) ? (now_us - last_acc) / 1000000ULL : 0;
        if (since_sec < db->access_recency_window_seconds) return GV_TIER_HOT;
    }

    /* A zero timestamp means we have no record - treat as HOT. */
    if (insert_us == 0) return GV_TIER_HOT;

    uint64_t age_sec = (now_us > insert_us) ? (now_us - insert_us) / 1000000ULL : 0;

    GV_StorageTier base;
    if (db->warm_max_age_seconds > 0 && age_sec >= db->warm_max_age_seconds)
        base = GV_TIER_COLD;
    else if (db->hot_max_age_seconds > 0 && age_sec >= db->hot_max_age_seconds)
        base = GV_TIER_WARM;
    else if (db->hot_max_vectors > 0 && hot_cutoff > 0 && insert_us < hot_cutoff)
        base = GV_TIER_WARM;
    else
        base = GV_TIER_HOT;

    /* Phase 4 frequency promotion: a frequently-accessed vector is moved one
     * tier warmer than its age alone would place it (COLD->WARM, WARM->HOT). */
    if (db->hot_min_access_count > 0 && acc_count >= db->hot_min_access_count && base != GV_TIER_HOT)
        base = (GV_StorageTier)(base - 1);

    return base;
}

int tiered_storage_get_tier(const GV_Database *db, size_t vec_id,
                              GV_StorageTier *out) {
    if (!db || !out) return -1;
    if (!db->tiering_enabled || !db->tiered_storage) return -1;
    *out = tiered_storage_classify(db, vec_id);
    return 0;
}

/** @brief qsort comparator: descending uint64. */
static int ts_cmp_desc(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x < y) - (x > y);
}

/** @brief Recompute the hot_max_vectors cutoff: the insert time of the newest hot_max_vectors age-HOT rows. */
static void ts_update_hot_cutoff(const GV_Database *db, const GV_SoAStorage *rows) {
    GV_TieredStorageManager *mgr = db->tiered_storage;
    uint64_t cutoff = 0;
    size_t n = soa_storage_count(rows);
    if (db->hot_max_vectors > 0 && n > db->hot_max_vectors) {
        uint64_t now_us = ts_now_us();
        uint64_t *times = (uint64_t *)gv_alloc(n * sizeof(uint64_t));
        if (times != NULL) {
            size_t hot = 0;
            pthread_rwlock_rdlock(&mgr->lock);
            for (size_t i = 0; i < n && i < mgr->capacity; ++i) {
                if (soa_storage_is_deleted(rows, i) == 1) continue;
                uint64_t t = __atomic_load_n(&mgr->insert_times_us[i], __ATOMIC_RELAXED);
                if (t == 0) continue;
                uint64_t age_sec = now_us > t ? (now_us - t) / 1000000ULL : 0;
                if (db->hot_max_age_seconds == 0 || age_sec < db->hot_max_age_seconds) times[hot++] = t;
            }
            pthread_rwlock_unlock(&mgr->lock);
            if (hot > db->hot_max_vectors) {
                qsort(times, hot, sizeof(uint64_t), ts_cmp_desc);
                cutoff = times[db->hot_max_vectors - 1];
            }
            gv_free(times);
        }
    }
    __atomic_store_n(&mgr->hot_cutoff_us, cutoff, __ATOMIC_RELAXED);
}

void tiered_storage_promote(const GV_Database *db,
                             size_t *hot_count,
                             size_t *warm_count,
                             size_t *cold_count) {
    size_t h = 0, w = 0, c = 0;
    GV_SoAStorage *rows = db ? db_row_store(db) : NULL;

    if (!db || !db->tiering_enabled || !db->tiered_storage || !rows) {
        if (hot_count)  *hot_count  = h;
        if (warm_count) *warm_count = w;
        if (cold_count) *cold_count = c;
        return;
    }

    ts_update_hot_cutoff(db, rows);
    size_t n = soa_storage_count(rows);
    for (size_t i = 0; i < n; ++i) {
        if (soa_storage_is_deleted(rows, i) == 1) continue;
        GV_StorageTier t = tiered_storage_classify(db, i);
        if      (t == GV_TIER_HOT)  ++h;
        else if (t == GV_TIER_WARM) ++w;
        else                         ++c;
    }

    if (hot_count)  *hot_count  = h;
    if (warm_count) *warm_count = w;
    if (cold_count) *cold_count = c;
}

/** @brief Create the database's tier manager if missing; caller holds the write lock. */
static int ts_ensure_manager_locked(GV_Database *db) {
    if (db->tiered_storage) return 0;
    GV_SoAStorage *rows = db_row_store(db);
    size_t cap = rows ? soa_storage_count(rows) : 64;
    if (cap == 0) cap = 64;
    db->tiered_storage = tiered_storage_create(cap);
    return db->tiered_storage ? 0 : -1;
}

int gv_db_set_tiering_config(GV_Database *db,
                               uint64_t hot_max_age_sec,
                               uint64_t warm_max_age_sec,
                               size_t hot_max_vectors) {
    if (!db) return -1;
    pthread_rwlock_wrlock(&db->rwlock);
    if (ts_ensure_manager_locked(db) != 0) {
        pthread_rwlock_unlock(&db->rwlock);
        return -1;
    }
    db->hot_max_age_seconds  = hot_max_age_sec;
    db->warm_max_age_seconds = warm_max_age_sec;
    db->hot_max_vectors      = hot_max_vectors;
    db->tiering_enabled      = 1;
    pthread_rwlock_unlock(&db->rwlock);
    return 0;
}

int gv_db_set_access_tiering_policy(GV_Database *db,
                                    uint64_t access_recency_window_sec,
                                    uint32_t hot_min_access_count) {
    if (!db) return -1;
    pthread_rwlock_wrlock(&db->rwlock);
    if (ts_ensure_manager_locked(db) != 0) {
        pthread_rwlock_unlock(&db->rwlock);
        return -1;
    }
    db->access_recency_window_seconds = access_recency_window_sec;
    db->hot_min_access_count          = hot_min_access_count;
    db->tiering_enabled               = 1;
    pthread_rwlock_unlock(&db->rwlock);
    return 0;
}

int gv_db_record_vector_access(GV_Database *db, size_t vec_id) {
    if (!db || !db->tiering_enabled || !db->tiered_storage) return 0; /* no-op when disabled */
    return tiered_storage_record_access(db->tiered_storage, vec_id, 0);
}

int gv_db_get_vector_tier(const GV_Database *db, size_t vec_id,
                            GV_StorageTier *out) {
    return tiered_storage_get_tier(db, vec_id, out);
}

int gv_db_tiering_stats(const GV_Database *db,
                          size_t *hot_count,
                          size_t *warm_count,
                          size_t *cold_count) {
    if (!db) return -1;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    int rc = -1;
    if (db->tiering_enabled && db->tiered_storage) {
        tiered_storage_promote(db, hot_count, warm_count, cold_count);
        rc = 0;
    }
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    return rc;
}
