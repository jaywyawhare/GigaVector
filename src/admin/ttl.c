/**
 * @file ttl.c
 * @brief TTL (Time-to-Live) implementation.
 */

#include "admin/ttl.h"
#include "core/memory.h"
#include "storage/database.h"
#include "core/utils.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "core/compat.h"
#include <pthread.h>

/**
 * @brief TTL entry for a vector.
 */
typedef struct GV_TTLEntry {
    size_t vector_index;           /**< Index of the vector. */
    uint64_t expire_at;            /**< Unix timestamp when vector expires. */
    struct GV_TTLEntry *next;      /**< Next entry in hash bucket. */
    size_t heap_pos;
    int expiring;
} GV_TTLEntry;

#define TTL_NOT_IN_HEAP ((size_t)-1)

#define TTL_INITIAL_BUCKETS 1024

/**
 * @brief TTL manager internal structure.
 */
struct GV_TTLManager {
    GV_TTLConfig config;

    GV_TTLEntry **buckets;
    size_t bucket_count;
    size_t entry_count;
    GV_TTLEntry **heap;
    size_t heap_size;
    size_t heap_cap;
    pthread_mutex_t mutex;

    uint64_t total_expired;
    uint64_t last_cleanup_time;

    /* Background cleanup */
    pthread_t cleanup_thread;
    int cleanup_running;
    int cleanup_stop_requested;
    pthread_cond_t cleanup_cond;
    GV_Database *cleanup_db;
};

/** Bucket of @p vector_index in a power-of-two table of @p bucket_count buckets. */
static size_t hash_index(size_t vector_index, size_t bucket_count) {
    return (size_t)gv_mix64((uint64_t)vector_index) & (bucket_count - 1);
}

/** Double the bucket table once entries reach one per bucket. */
static void maybe_grow(GV_TTLManager *mgr) {
    if (mgr->entry_count < mgr->bucket_count) return;
    size_t new_count = mgr->bucket_count * 2;
    GV_TTLEntry **nb = gv_calloc(new_count, sizeof(GV_TTLEntry *));
    if (!nb) return;
    for (size_t i = 0; i < mgr->bucket_count; i++) {
        GV_TTLEntry *entry = mgr->buckets[i];
        while (entry) {
            GV_TTLEntry *next = entry->next;
            size_t b = hash_index(entry->vector_index, new_count);
            entry->next = nb[b];
            nb[b] = entry;
            entry = next;
        }
    }
    gv_free(mgr->buckets);
    mgr->buckets = nb;
    mgr->bucket_count = new_count;
}

static void heap_place(GV_TTLManager *mgr, size_t i, GV_TTLEntry *e) {
    mgr->heap[i] = e;
    e->heap_pos = i;
}

static void heap_sift_up(GV_TTLManager *mgr, size_t i) {
    GV_TTLEntry *e = mgr->heap[i];
    while (i > 0) {
        size_t parent = (i - 1) / 2;
        if (mgr->heap[parent]->expire_at <= e->expire_at) break;
        heap_place(mgr, i, mgr->heap[parent]);
        i = parent;
    }
    heap_place(mgr, i, e);
}

static void heap_sift_down(GV_TTLManager *mgr, size_t i) {
    GV_TTLEntry *e = mgr->heap[i];
    for (;;) {
        size_t l = 2 * i + 1, r = l + 1, m = i;
        uint64_t best = e->expire_at;
        if (l < mgr->heap_size && mgr->heap[l]->expire_at < best) { m = l; best = mgr->heap[l]->expire_at; }
        if (r < mgr->heap_size && mgr->heap[r]->expire_at < best) m = r;
        if (m == i) break;
        heap_place(mgr, i, mgr->heap[m]);
        i = m;
    }
    heap_place(mgr, i, e);
}

/** @brief Insert @p e into the expiry heap; -1 if the heap cannot grow. */
static int heap_push(GV_TTLManager *mgr, GV_TTLEntry *e) {
    if (mgr->heap_size == mgr->heap_cap) {
        size_t nc = mgr->heap_cap ? mgr->heap_cap * 2 : TTL_INITIAL_BUCKETS;
        GV_TTLEntry **nh = gv_realloc(mgr->heap, nc * sizeof(GV_TTLEntry *));
        if (!nh) return -1;
        mgr->heap = nh;
        mgr->heap_cap = nc;
    }
    heap_place(mgr, mgr->heap_size++, e);
    heap_sift_up(mgr, e->heap_pos);
    return 0;
}

/** @brief Remove @p e from the expiry heap in O(log n). */
static void heap_remove(GV_TTLManager *mgr, GV_TTLEntry *e) {
    size_t i = e->heap_pos;
    if (i == TTL_NOT_IN_HEAP) return;
    e->heap_pos = TTL_NOT_IN_HEAP;
    GV_TTLEntry *last = mgr->heap[--mgr->heap_size];
    if (i == mgr->heap_size) return;
    heap_place(mgr, i, last);
    heap_sift_up(mgr, i);
    heap_sift_down(mgr, last->heap_pos);
}

/** @brief Restore heap order after @p e's expire_at changed. */
static void heap_update(GV_TTLManager *mgr, GV_TTLEntry *e) {
    if (e->heap_pos == TTL_NOT_IN_HEAP) return;
    heap_sift_up(mgr, e->heap_pos);
    heap_sift_down(mgr, e->heap_pos);
}

static const GV_TTLConfig DEFAULT_CONFIG = {
    .default_ttl_seconds = 0,
    .cleanup_interval_seconds = 60,
    .lazy_expiration = 1,
    .max_expired_per_cleanup = 1000
};

void ttl_config_init(GV_TTLConfig *config) {
    if (!config) return;
    *config = DEFAULT_CONFIG;
}

GV_TTLManager *ttl_create(const GV_TTLConfig *config) {
    GV_TTLManager *mgr = gv_calloc(1, sizeof(GV_TTLManager));
    if (!mgr) return NULL;

    mgr->config = config ? *config : DEFAULT_CONFIG;

    mgr->bucket_count = TTL_INITIAL_BUCKETS;
    mgr->buckets = gv_calloc(mgr->bucket_count, sizeof(GV_TTLEntry *));
    if (!mgr->buckets) {
        gv_free(mgr);
        return NULL;
    }

    if (pthread_mutex_init(&mgr->mutex, NULL) != 0) {
        gv_free(mgr->buckets);
        gv_free(mgr);
        return NULL;
    }

    if (pthread_cond_init(&mgr->cleanup_cond, NULL) != 0) {
        pthread_mutex_destroy(&mgr->mutex);
        gv_free(mgr->buckets);
        gv_free(mgr);
        return NULL;
    }

    return mgr;
}

void ttl_destroy(GV_TTLManager *mgr) {
    if (!mgr) return;

    ttl_stop_background_cleanup(mgr);

    for (size_t i = 0; i < mgr->bucket_count; i++) {
        GV_TTLEntry *entry = mgr->buckets[i];
        while (entry) {
            GV_TTLEntry *next = entry->next;
            gv_free(entry);
            entry = next;
        }
    }
    gv_free(mgr->buckets);
    gv_free(mgr->heap);

    pthread_cond_destroy(&mgr->cleanup_cond);
    pthread_mutex_destroy(&mgr->mutex);
    gv_free(mgr);
}

static GV_TTLEntry *find_entry(GV_TTLManager *mgr, size_t vector_index) {
    size_t bucket = hash_index(vector_index, mgr->bucket_count);
    GV_TTLEntry *entry = mgr->buckets[bucket];
    while (entry) {
        if (entry->vector_index == vector_index) {
            return entry;
        }
        entry = entry->next;
    }
    return NULL;
}

static int remove_entry(GV_TTLManager *mgr, size_t vector_index) {
    size_t bucket = hash_index(vector_index, mgr->bucket_count);
    GV_TTLEntry **pp = &mgr->buckets[bucket];

    while (*pp) {
        if ((*pp)->vector_index == vector_index) {
            GV_TTLEntry *to_free = *pp;
            *pp = (*pp)->next;
            heap_remove(mgr, to_free);
            gv_free(to_free);
            mgr->entry_count--;
            return 0;
        }
        pp = &(*pp)->next;
    }
    return -1;
}

static uint64_t current_time_unix(void) {
    return (uint64_t)time(NULL);
}

int ttl_set(GV_TTLManager *mgr, size_t vector_index, uint64_t ttl_seconds) {
    if (!mgr) return -1;

    if (ttl_seconds == 0) {
        return ttl_remove(mgr, vector_index);
    }

    uint64_t expire_at = current_time_unix() + ttl_seconds;
    return ttl_set_absolute(mgr, vector_index, expire_at);
}

int ttl_set_absolute(GV_TTLManager *mgr, size_t vector_index, uint64_t expire_at_unix) {
    if (!mgr) return -1;

    if (expire_at_unix == 0) {
        return ttl_remove(mgr, vector_index);
    }

    pthread_mutex_lock(&mgr->mutex);

    GV_TTLEntry *entry = find_entry(mgr, vector_index);
    if (entry) {
        int claimed = entry->expiring;
        if (!claimed) {
            entry->expire_at = expire_at_unix;
            heap_update(mgr, entry);
        }
        pthread_mutex_unlock(&mgr->mutex);
        return claimed ? -1 : 0;
    }

    entry = gv_alloc(sizeof(GV_TTLEntry));
    if (!entry) {
        pthread_mutex_unlock(&mgr->mutex);
        return -1;
    }

    entry->vector_index = vector_index;
    entry->expire_at = expire_at_unix;
    entry->expiring = 0;
    entry->heap_pos = TTL_NOT_IN_HEAP;
    if (heap_push(mgr, entry) != 0) {
        pthread_mutex_unlock(&mgr->mutex);
        gv_free(entry);
        return -1;
    }

    size_t bucket = hash_index(vector_index, mgr->bucket_count);
    entry->next = mgr->buckets[bucket];
    mgr->buckets[bucket] = entry;
    mgr->entry_count++;
    maybe_grow(mgr);

    pthread_mutex_unlock(&mgr->mutex);
    return 0;
}

int ttl_get(const GV_TTLManager *mgr, size_t vector_index, uint64_t *expire_at) {
    if (!mgr || !expire_at) return -1;

    pthread_mutex_lock((pthread_mutex_t *)&mgr->mutex);

    GV_TTLEntry *entry = find_entry((GV_TTLManager *)mgr, vector_index);
    if (entry) {
        *expire_at = entry->expire_at;
    } else {
        *expire_at = 0;
    }

    pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
    return 0;
}

int ttl_remove(GV_TTLManager *mgr, size_t vector_index) {
    if (!mgr) return -1;

    pthread_mutex_lock(&mgr->mutex);
    GV_TTLEntry *entry = find_entry(mgr, vector_index);
    int result = (entry && !entry->expiring) ? remove_entry(mgr, vector_index) : -1;
    pthread_mutex_unlock(&mgr->mutex);

    return result;
}

int ttl_is_expired(const GV_TTLManager *mgr, size_t vector_index) {
    if (!mgr) return -1;

    pthread_mutex_lock((pthread_mutex_t *)&mgr->mutex);

    GV_TTLEntry *entry = find_entry((GV_TTLManager *)mgr, vector_index);
    int expired = 0;
    if (entry) {
        expired = (entry->expire_at <= current_time_unix()) ? 1 : 0;
    }

    pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
    return expired;
}

int ttl_get_remaining(const GV_TTLManager *mgr, size_t vector_index, uint64_t *remaining_seconds) {
    if (!mgr || !remaining_seconds) return -1;

    pthread_mutex_lock((pthread_mutex_t *)&mgr->mutex);

    GV_TTLEntry *entry = find_entry((GV_TTLManager *)mgr, vector_index);
    if (entry) {
        uint64_t now = current_time_unix();
        if (entry->expire_at > now) {
            *remaining_seconds = entry->expire_at - now;
        } else {
            *remaining_seconds = 0;
        }
    } else {
        *remaining_seconds = 0;
    }

    pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
    return 0;
}

int ttl_cleanup_expired(GV_TTLManager *mgr, GV_Database *db) {
    if (!mgr || !db) return -1;

    pthread_mutex_lock(&mgr->mutex);

    uint64_t now = current_time_unix();
    size_t expired_count = 0;
    size_t max_expire = mgr->config.max_expired_per_cleanup;
    if (max_expire == 0) {
        mgr->last_cleanup_time = now;
        pthread_mutex_unlock(&mgr->mutex);
        return 0;
    }

    size_t *expired_indices = gv_alloc(max_expire * sizeof(size_t));
    if (!expired_indices) {
        pthread_mutex_unlock(&mgr->mutex);
        return -1;
    }

    while (expired_count < max_expire && mgr->heap_size > 0 && mgr->heap[0]->expire_at <= now) {
        GV_TTLEntry *entry = mgr->heap[0];
        heap_remove(mgr, entry);
        entry->expiring = 1;
        expired_indices[expired_count++] = entry->vector_index;
    }

    pthread_mutex_unlock(&mgr->mutex);

    int deleted_count = 0;
    for (size_t i = 0; i < expired_count; i++) {
        int deleted = db_delete_vector_by_index(db, expired_indices[i]) == 0;
        pthread_mutex_lock(&mgr->mutex);
        if (deleted) {
            remove_entry(mgr, expired_indices[i]);
            mgr->total_expired++;
            deleted_count++;
        } else {
            GV_TTLEntry *entry = find_entry(mgr, expired_indices[i]);
            if (entry) {
                entry->expiring = 0;
                if (heap_push(mgr, entry) != 0) remove_entry(mgr, expired_indices[i]);
            }
        }
        pthread_mutex_unlock(&mgr->mutex);
    }

    gv_free(expired_indices);

    pthread_mutex_lock(&mgr->mutex);
    mgr->last_cleanup_time = now;
    pthread_mutex_unlock(&mgr->mutex);

    return deleted_count;
}

static void *cleanup_thread_func(void *arg) {
    GV_TTLManager *mgr = (GV_TTLManager *)arg;

    pthread_mutex_lock(&mgr->mutex);

    while (!mgr->cleanup_stop_requested) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_sec += mgr->config.cleanup_interval_seconds;

        int rc = pthread_cond_timedwait(&mgr->cleanup_cond, &mgr->mutex, &ts);

        if (mgr->cleanup_stop_requested) {
            break;
        }

        if (rc == 0 || rc == ETIMEDOUT) {
            pthread_mutex_unlock(&mgr->mutex);
            ttl_cleanup_expired(mgr, mgr->cleanup_db);
            pthread_mutex_lock(&mgr->mutex);
        }
    }

    pthread_mutex_unlock(&mgr->mutex);
    return NULL;
}

int ttl_start_background_cleanup(GV_TTLManager *mgr, GV_Database *db) {
    if (!mgr || !db) return -1;

    pthread_mutex_lock(&mgr->mutex);

    if (mgr->cleanup_running) {
        pthread_mutex_unlock(&mgr->mutex);
        return -1;
    }

    mgr->cleanup_db = db;
    mgr->cleanup_stop_requested = 0;
    mgr->cleanup_running = 1;

    pthread_mutex_unlock(&mgr->mutex);

    if (pthread_create(&mgr->cleanup_thread, NULL, cleanup_thread_func, mgr) != 0) {
        pthread_mutex_lock(&mgr->mutex);
        mgr->cleanup_running = 0;
        pthread_mutex_unlock(&mgr->mutex);
        return -1;
    }

    return 0;
}

void ttl_stop_background_cleanup(GV_TTLManager *mgr) {
    if (!mgr) return;

    pthread_mutex_lock(&mgr->mutex);

    if (!mgr->cleanup_running) {
        pthread_mutex_unlock(&mgr->mutex);
        return;
    }

    mgr->cleanup_stop_requested = 1;
    pthread_cond_signal(&mgr->cleanup_cond);

    pthread_mutex_unlock(&mgr->mutex);

    pthread_join(mgr->cleanup_thread, NULL);

    pthread_mutex_lock(&mgr->mutex);
    mgr->cleanup_running = 0;
    mgr->cleanup_db = NULL;
    pthread_mutex_unlock(&mgr->mutex);
}

int ttl_is_background_cleanup_running(const GV_TTLManager *mgr) {
    if (!mgr) return -1;

    pthread_mutex_lock((pthread_mutex_t *)&mgr->mutex);
    int running = mgr->cleanup_running;
    pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);

    return running;
}

int ttl_get_stats(const GV_TTLManager *mgr, GV_TTLStats *stats) {
    if (!mgr || !stats) return -1;

    pthread_mutex_lock((pthread_mutex_t *)&mgr->mutex);

    stats->total_vectors_with_ttl = mgr->entry_count;
    stats->total_expired = mgr->total_expired;
    stats->last_cleanup_time = mgr->last_cleanup_time;

    stats->next_expiration_time = mgr->heap_size ? mgr->heap[0]->expire_at : 0;

    pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
    return 0;
}

int ttl_set_bulk(GV_TTLManager *mgr, const size_t *indices, size_t count, uint64_t ttl_seconds) {
    if (!mgr || !indices || count == 0) return -1;

    int success_count = 0;
    for (size_t i = 0; i < count; i++) {
        if (ttl_set(mgr, indices[i], ttl_seconds) == 0) {
            success_count++;
        }
    }

    return success_count;
}

int ttl_get_expiring_before(const GV_TTLManager *mgr, uint64_t before_unix,
                                size_t *indices, size_t max_indices) {
    if (!mgr || !indices || max_indices == 0) return -1;

    pthread_mutex_lock((pthread_mutex_t *)&mgr->mutex);

    size_t found = 0;
    size_t *stack = mgr->heap_size ? gv_alloc(mgr->heap_size * sizeof(size_t)) : NULL;
    size_t sp = 0;
    if (stack) stack[sp++] = 0;
    while (sp > 0 && found < max_indices) {
        size_t i = stack[--sp];
        const GV_TTLEntry *entry = mgr->heap[i];
        if (entry->expire_at >= before_unix) continue;
        indices[found++] = entry->vector_index;
        size_t l = 2 * i + 1;
        if (l + 1 < mgr->heap_size) stack[sp++] = l + 1;
        if (l < mgr->heap_size) stack[sp++] = l;
    }
    gv_free(stack);

    pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
    return (int)found;
}
