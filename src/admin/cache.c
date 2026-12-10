/**
 * @file cache.c
 * @brief Client-side query result caching implementation.
 */

#include "admin/cache.h"
#include "core/memory.h"
#include "core/utils.h"

#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <time.h>

typedef struct CacheEntry {
    uint64_t key_hash;          /* Hash of query vector + params */
    float *query_data;          /* Cached query vector (for collision check) */
    size_t dimension;
    size_t k;
    int distance_type;

    size_t *indices;
    float *distances;
    size_t count;

    uint64_t created_at;        /* seconds */
    uint64_t last_access;
    uint64_t access_count;      /* for LFU */
    uint64_t generation;

    size_t memory_size;

    struct CacheEntry *lru_prev;  /* Doubly-linked list for LRU ordering */
    struct CacheEntry *lru_next;
    struct CacheEntry *hash_next;

    struct FreqNode *freq;
    struct CacheEntry *f_prev;
    struct CacheEntry *f_next;
} CacheEntry;

typedef struct FreqNode {
    uint64_t count;
    CacheEntry *head, *tail;
    struct FreqNode *prev, *next;
} FreqNode;

#define CACHE_BUCKETS 1024

struct GV_Cache {
    GV_CacheConfig config;

    CacheEntry *buckets[CACHE_BUCKETS];

    /* LRU doubly-linked list (head = most recently used) */
    CacheEntry *lru_head;
    CacheEntry *lru_tail;

    FreqNode *freq_head;

    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint64_t invalidations;
    size_t current_entries;
    size_t current_memory;

    uint64_t generation;

    pthread_mutex_t lock;
};

/** Hash a query vector and its search parameters eight bytes at a time. */
static uint64_t compute_cache_key(const float *query_data, size_t dimension,
                                   size_t k, int distance_type) {
    const unsigned char *bytes = (const unsigned char *)query_data;
    size_t len = dimension * sizeof(float);
    uint64_t hash = gv_mix64(((uint64_t)k << 8) ^ (uint64_t)(unsigned)distance_type ^ ((uint64_t)len << 32));
    size_t i = 0;
    for (; i + sizeof(uint64_t) <= len; i += sizeof(uint64_t)) {
        uint64_t word;
        memcpy(&word, bytes + i, sizeof(word));
        hash = gv_mix64(hash ^ word);
    }
    if (i < len) {
        uint64_t word = 0;
        memcpy(&word, bytes + i, len - i);
        hash = gv_mix64(hash ^ word);
    }
    return hash;
}

static size_t bucket_idx(uint64_t hash) {
    return hash % CACHE_BUCKETS;
}

static uint64_t current_time_seconds(void) {
    return (uint64_t)time(NULL);
}

static int entries_match(const CacheEntry *entry, const float *query_data,
                         size_t dimension, size_t k, int distance_type) {
    if (entry->dimension != dimension) return 0;
    if (entry->k != k) return 0;
    if (entry->distance_type != distance_type) return 0;
    return memcmp(entry->query_data, query_data, dimension * sizeof(float)) == 0;
}

static size_t entry_memory_size(size_t dimension, size_t count) {
    return sizeof(CacheEntry) +
           dimension * sizeof(float) +
           count * sizeof(size_t) +
           count * sizeof(float);
}

static void lru_remove(GV_Cache *cache, CacheEntry *entry) {
    if (entry->lru_prev) entry->lru_prev->lru_next = entry->lru_next;
    else cache->lru_head = entry->lru_next;

    if (entry->lru_next) entry->lru_next->lru_prev = entry->lru_prev;
    else cache->lru_tail = entry->lru_prev;

    entry->lru_prev = NULL;
    entry->lru_next = NULL;
}

/* Move entry to front (most recently used) of LRU list */
static void lru_touch(GV_Cache *cache, CacheEntry *entry) {
    lru_remove(cache, entry);

    entry->lru_next = cache->lru_head;
    entry->lru_prev = NULL;
    if (cache->lru_head) cache->lru_head->lru_prev = entry;
    cache->lru_head = entry;
    if (!cache->lru_tail) cache->lru_tail = entry;
}

static void freq_unlink_node(GV_Cache *cache, FreqNode *n) {
    if (n->prev) n->prev->next = n->next; else cache->freq_head = n->next;
    if (n->next) n->next->prev = n->prev;
    gv_free(n);
}

/** @brief Push @p e at the head of bucket @p n. */
static void freq_push(FreqNode *n, CacheEntry *e) {
    e->freq = n;
    e->f_prev = NULL;
    e->f_next = n->head;
    if (n->head) n->head->f_prev = e; else n->tail = e;
    n->head = e;
}

/** @brief Detach @p e from its bucket without freeing an emptied bucket. */
static void freq_detach(CacheEntry *e) {
    FreqNode *n = e->freq;
    if (e->f_prev) e->f_prev->f_next = e->f_next; else n->head = e->f_next;
    if (e->f_next) e->f_next->f_prev = e->f_prev; else n->tail = e->f_prev;
    e->f_prev = e->f_next = NULL;
    e->freq = NULL;
}

/** @brief Allocate a bucket for @p count linked after @p after (NULL = at the front). */
static FreqNode *freq_new_after(GV_Cache *cache, FreqNode *after, uint64_t count) {
    FreqNode *n = gv_calloc(1, sizeof(FreqNode));
    if (!n) return NULL;
    n->count = count;
    n->prev = after;
    n->next = after ? after->next : cache->freq_head;
    if (n->next) n->next->prev = n;
    if (after) after->next = n; else cache->freq_head = n;
    return n;
}

/** @brief Place a fresh entry in the count-1 bucket in O(1). */
static int freq_insert(GV_Cache *cache, CacheEntry *e) {
    FreqNode *n = cache->freq_head;
    if (!n || n->count != 1) n = freq_new_after(cache, NULL, 1);
    if (!n) return -1;
    freq_push(n, e);
    return 0;
}

/** @brief Move @p e to the next-higher count bucket in O(1); stays put if allocation fails. */
static void freq_bump(GV_Cache *cache, CacheEntry *e) {
    FreqNode *cur = e->freq;
    if (!cur) return;
    FreqNode *next = cur->next;
    if (!next || next->count != cur->count + 1) {
        next = freq_new_after(cache, cur, cur->count + 1);
        if (!next) return;
    }
    freq_detach(e);
    freq_push(next, e);
    if (!cur->head) freq_unlink_node(cache, cur);
}

static void freq_remove(GV_Cache *cache, CacheEntry *e) {
    FreqNode *n = e->freq;
    if (!n) return;
    freq_detach(e);
    if (!n->head) freq_unlink_node(cache, n);
}

static void hash_remove(GV_Cache *cache, CacheEntry *entry) {
    size_t bi = bucket_idx(entry->key_hash);
    CacheEntry *prev = NULL;
    CacheEntry *cur = cache->buckets[bi];

    while (cur) {
        if (cur == entry) {
            if (prev) prev->hash_next = cur->hash_next;
            else cache->buckets[bi] = cur->hash_next;
            entry->hash_next = NULL;
            return;
        }
        prev = cur;
        cur = cur->hash_next;
    }
}

static void free_entry(CacheEntry *entry) {
    if (!entry) return;
    gv_free(entry->query_data);
    gv_free(entry->indices);
    gv_free(entry->distances);
    gv_free(entry);
}

/** @brief Unlink @p entry from every index, update accounting and free it. */
static void drop_entry(GV_Cache *cache, CacheEntry *entry) {
    lru_remove(cache, entry);
    hash_remove(cache, entry);
    freq_remove(cache, entry);
    cache->current_entries--;
    cache->current_memory -= entry->memory_size;
    free_entry(entry);
}

/** @brief Evict one entry according to the cache policy. */
static void evict_one(GV_Cache *cache) {
    CacheEntry *victim = cache->lru_tail;
    if (cache->config.policy != GV_CACHE_LRU && cache->freq_head)
        victim = cache->freq_head->tail;
    if (!victim) return;
    cache->evictions++;
    drop_entry(cache, victim);
}

/** @brief True once enough mutations happened since the entry was cached. */
static int is_stale(const GV_Cache *cache, const CacheEntry *entry) {
    uint64_t limit = cache->config.invalidate_after_mutations;
    if (limit == 0) limit = 1;
    return cache->generation - entry->generation >= limit;
}

static int is_expired(const GV_Cache *cache, const CacheEntry *entry) {
    if (cache->config.ttl_seconds == 0) return 0;
    return (current_time_seconds() - entry->created_at) > cache->config.ttl_seconds;
}

static const GV_CacheConfig DEFAULT_CONFIG = {
    .max_entries = 1024,
    .max_memory_bytes = 64 * 1024 * 1024,  /* 64MB */
    .ttl_seconds = 60,
    .invalidate_after_mutations = 0,
    .policy = GV_CACHE_LRU
};

void cache_config_init(GV_CacheConfig *config) {
    if (!config) return;
    *config = DEFAULT_CONFIG;
}

GV_Cache *cache_create(const GV_CacheConfig *config) {
    GV_Cache *cache = gv_calloc(1, sizeof(GV_Cache));
    if (!cache) return NULL;

    cache->config = config ? *config : DEFAULT_CONFIG;

    if (pthread_mutex_init(&cache->lock, NULL) != 0) {
        gv_free(cache);
        return NULL;
    }

    return cache;
}

void cache_destroy(GV_Cache *cache) {
    if (!cache) return;

    for (size_t i = 0; i < CACHE_BUCKETS; i++) {
        CacheEntry *cur = cache->buckets[i];
        while (cur) {
            CacheEntry *next = cur->hash_next;
            free_entry(cur);
            cur = next;
        }
    }
    while (cache->freq_head) {
        FreqNode *next = cache->freq_head->next;
        gv_free(cache->freq_head);
        cache->freq_head = next;
    }

    pthread_mutex_destroy(&cache->lock);
    gv_free(cache);
}

int cache_lookup(GV_Cache *cache, const float *query_data, size_t dimension,
                    size_t k, int distance_type, GV_CachedResult *result) {
    if (!cache || !query_data || !result || dimension == 0 || k == 0) return -1;

    uint64_t hash = compute_cache_key(query_data, dimension, k, distance_type);

    pthread_mutex_lock(&cache->lock);

    size_t bi = bucket_idx(hash);

    CacheEntry *cur = cache->buckets[bi];

    while (cur) {
        if (cur->key_hash == hash && entries_match(cur, query_data, dimension, k, distance_type)) {
            if (is_expired(cache, cur) || is_stale(cache, cur)) {
                cache->invalidations++;
                drop_entry(cache, cur);

                cache->misses++;
                pthread_mutex_unlock(&cache->lock);
                return 0;
            }

            result->count = cur->count;
            result->indices = gv_alloc(cur->count * sizeof(size_t));
            result->distances = gv_alloc(cur->count * sizeof(float));
            if (!result->indices || !result->distances) {
                gv_free(result->indices);
                gv_free(result->distances);
                result->indices = NULL;
                result->distances = NULL;
                result->count = 0;
                pthread_mutex_unlock(&cache->lock);
                return -1;
            }
            memcpy(result->indices, cur->indices, cur->count * sizeof(size_t));
            memcpy(result->distances, cur->distances, cur->count * sizeof(float));

            cur->last_access = current_time_seconds();
            cur->access_count++;
            lru_touch(cache, cur);
            freq_bump(cache, cur);

            cache->hits++;
            pthread_mutex_unlock(&cache->lock);
            return 1;
        }
        cur = cur->hash_next;
    }

    cache->misses++;
    pthread_mutex_unlock(&cache->lock);
    return 0;
}

uint64_t cache_generation(const GV_Cache *cache) {
    if (!cache) return 0;
    pthread_mutex_lock((pthread_mutex_t *)&cache->lock);
    uint64_t generation = cache->generation;
    pthread_mutex_unlock((pthread_mutex_t *)&cache->lock);
    return generation;
}

int cache_store(GV_Cache *cache, uint64_t generation,
                   const float *query_data, size_t dimension,
                   size_t k, int distance_type,
                   const size_t *indices, const float *distances, size_t count) {
    if (!cache || !query_data || !indices || !distances || dimension == 0) return -1;

    size_t mem_needed = entry_memory_size(dimension, count);
    uint64_t hash = compute_cache_key(query_data, dimension, k, distance_type);

    pthread_mutex_lock(&cache->lock);

    if (generation != cache->generation) {
        pthread_mutex_unlock(&cache->lock);
        return 1;
    }

    while (cache->current_entries >= cache->config.max_entries && cache->current_entries > 0) {
        evict_one(cache);
    }
    while (cache->current_memory + mem_needed > cache->config.max_memory_bytes &&
           cache->current_entries > 0) {
        evict_one(cache);
    }

    CacheEntry *entry = gv_calloc(1, sizeof(CacheEntry));
    if (!entry) {
        pthread_mutex_unlock(&cache->lock);
        return -1;
    }

    entry->key_hash = hash;
    entry->dimension = dimension;
    entry->k = k;
    entry->distance_type = distance_type;

    entry->query_data = gv_alloc(dimension * sizeof(float));
    if (!entry->query_data) {
        gv_free(entry);
        pthread_mutex_unlock(&cache->lock);
        return -1;
    }
    memcpy(entry->query_data, query_data, dimension * sizeof(float));

    entry->count = count;
    entry->indices = gv_alloc(count * sizeof(size_t));
    entry->distances = gv_alloc(count * sizeof(float));
    if (!entry->indices || !entry->distances) {
        gv_free(entry->query_data);
        gv_free(entry->indices);
        gv_free(entry->distances);
        gv_free(entry);
        pthread_mutex_unlock(&cache->lock);
        return -1;
    }
    memcpy(entry->indices, indices, count * sizeof(size_t));
    memcpy(entry->distances, distances, count * sizeof(float));

    entry->created_at = current_time_seconds();
    entry->last_access = entry->created_at;
    entry->access_count = 1;
    entry->generation = generation;
    entry->memory_size = mem_needed;
    if (cache->config.policy != GV_CACHE_LRU && freq_insert(cache, entry) != 0) {
        free_entry(entry);
        pthread_mutex_unlock(&cache->lock);
        return -1;
    }

    /* Replace any existing entry with the same key */
    size_t bi = bucket_idx(entry->key_hash);
    for (CacheEntry *cur = cache->buckets[bi]; cur; cur = cur->hash_next) {
        if (cur->key_hash == entry->key_hash &&
            entries_match(cur, query_data, dimension, k, distance_type)) {
            drop_entry(cache, cur);
            break;
        }
    }

    entry->hash_next = cache->buckets[bi];
    cache->buckets[bi] = entry;

    /* Add to LRU front */
    entry->lru_prev = NULL;
    entry->lru_next = cache->lru_head;
    if (cache->lru_head) cache->lru_head->lru_prev = entry;
    cache->lru_head = entry;
    if (!cache->lru_tail) cache->lru_tail = entry;

    cache->current_entries++;
    cache->current_memory += mem_needed;

    pthread_mutex_unlock(&cache->lock);
    return 0;
}

/** Drop every entry; the caller holds cache->lock. */
static void flush_locked(GV_Cache *cache) {
    for (size_t i = 0; i < CACHE_BUCKETS; i++) {
        CacheEntry *cur = cache->buckets[i];
        while (cur) {
            CacheEntry *next = cur->hash_next;
            cache->invalidations++;
            free_entry(cur);
            cur = next;
        }
        cache->buckets[i] = NULL;
    }
    while (cache->freq_head) {
        FreqNode *next = cache->freq_head->next;
        gv_free(cache->freq_head);
        cache->freq_head = next;
    }
    cache->lru_head = NULL;
    cache->lru_tail = NULL;
    cache->current_entries = 0;
    cache->current_memory = 0;
}

void cache_notify_mutation(GV_Cache *cache) {
    if (!cache) return;

    pthread_mutex_lock(&cache->lock);
    cache->generation++;
    pthread_mutex_unlock(&cache->lock);
}

void cache_invalidate_all(GV_Cache *cache) {
    if (!cache) return;

    pthread_mutex_lock(&cache->lock);
    cache->generation++;
    flush_locked(cache);
    pthread_mutex_unlock(&cache->lock);
}

void cache_free_result(GV_CachedResult *result) {
    if (!result) return;
    gv_free(result->indices);
    gv_free(result->distances);
    result->indices = NULL;
    result->distances = NULL;
    result->count = 0;
}

int cache_get_stats(const GV_Cache *cache, GV_CacheStats *stats) {
    if (!cache || !stats) return -1;

    /* Cast away const for mutex lock */
    pthread_mutex_lock(&((GV_Cache *)cache)->lock);

    stats->hits = cache->hits;
    stats->misses = cache->misses;
    stats->evictions = cache->evictions;
    stats->invalidations = cache->invalidations;
    stats->current_entries = cache->current_entries;
    stats->current_memory = cache->current_memory;

    uint64_t total = cache->hits + cache->misses;
    stats->hit_rate = total > 0 ? (double)cache->hits / (double)total : 0.0;

    pthread_mutex_unlock(&((GV_Cache *)cache)->lock);
    return 0;
}

void cache_reset_stats(GV_Cache *cache) {
    if (!cache) return;

    pthread_mutex_lock(&cache->lock);
    cache->hits = 0;
    cache->misses = 0;
    cache->evictions = 0;
    cache->invalidations = 0;
    pthread_mutex_unlock(&cache->lock);
}
