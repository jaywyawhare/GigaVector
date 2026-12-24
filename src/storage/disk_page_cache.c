/**
 * @file disk_page_cache.c
 * @brief Shared LRU byte cache for on-disk index pages (DiskANN, posting segments).
 */

#include "storage/disk_page_cache.h"
#include "core/memory.h"
#include "core/utils.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#define GV_DISK_PAGE_CACHE_BUCKETS 1024u
#define GV_DISK_PAGE_CACHE_SHARDS 16u
#define GV_DISK_PAGE_CACHE_SHARD_MIN (4u * 1024u * 1024u)
#define GV_DISK_PAGE_CACHE_OFFER_EVERY 8u /**< A full shard takes one in this many offered pages. */

typedef struct DiskPageLookupScratch {
    uint8_t *data;
    size_t cap;
} DiskPageLookupScratch;

static void disk_page_scratch_destroy(void *p)
{
    DiskPageLookupScratch *s = (DiskPageLookupScratch *)p;
    if (!s) return;
    gv_free(s->data);
    gv_free(s);
}

GV_TLS_KEY_DEFINE(g_scratch_key, g_scratch_once, disk_page_scratch_key_create, disk_page_scratch_destroy)

static uint8_t *disk_page_scratch_get(size_t len)
{
    GV_TLS_KEY_ENSURE(g_scratch_once, disk_page_scratch_key_create);
    DiskPageLookupScratch *s = (DiskPageLookupScratch *)pthread_getspecific(g_scratch_key);
    if (!s) {
        s = (DiskPageLookupScratch *)gv_calloc(1, sizeof(*s));
        if (!s) return NULL;
        if (pthread_setspecific(g_scratch_key, s) != 0) {
            gv_free(s);
            return NULL;
        }
    }
    if (s->cap < len) {
        uint8_t *tmp = (uint8_t *)gv_realloc(s->data, len);
        if (!tmp) return NULL;
        s->data = tmp;
        s->cap = len;
    }
    return s->data;
}

struct GV_DiskPageRef {
    void *key;
    size_t key_len;
    uint8_t *data;
    size_t len;
    GV_DiskPageRef *lru_prev;
    GV_DiskPageRef *lru_next;
    GV_DiskPageRef *hash_next;
    uint32_t hash;
    int spare;
    int refs;
};

typedef struct {
    pthread_mutex_t lock;
    GV_DiskPageRef **buckets;
    size_t nbuckets;
    GV_DiskPageRef *lru_head;
    GV_DiskPageRef *lru_tail;
    size_t count;
    size_t used_bytes;
    size_t max_bytes;
    size_t hits;
    size_t misses;
} DiskPageShard;

struct GV_DiskPageCache {
    DiskPageShard shards[GV_DISK_PAGE_CACHE_SHARDS];
    size_t shard_count;
    size_t max_bytes;
};

void gv_disk_page_ref_release(GV_DiskPageRef *ref)
{
    if (!ref || __atomic_sub_fetch(&ref->refs, 1, __ATOMIC_ACQ_REL) != 0) return;
    gv_free(ref->key);
    gv_free(ref->data);
    gv_free(ref);
}

const uint8_t *gv_disk_page_ref_data(const GV_DiskPageRef *ref, size_t *len_out)
{
    if (len_out) *len_out = ref ? ref->len : 0;
    return ref ? ref->data : NULL;
}

/** @brief Unlink @p node from the recency list of @p s. */
static void shard_lru_remove(DiskPageShard *s, GV_DiskPageRef *node)
{
    if (node->lru_prev) node->lru_prev->lru_next = node->lru_next;
    else s->lru_head = node->lru_next;
    if (node->lru_next) node->lru_next->lru_prev = node->lru_prev;
    else s->lru_tail = node->lru_prev;
    node->lru_prev = node->lru_next = NULL;
}

/** @brief Make the unlinked @p node the most recent one of @p s. */
static void shard_lru_push(DiskPageShard *s, GV_DiskPageRef *node)
{
    node->lru_prev = NULL;
    node->lru_next = s->lru_head;
    if (s->lru_head) s->lru_head->lru_prev = node;
    s->lru_head = node;
    if (!s->lru_tail) s->lru_tail = node;
}

/** @brief Chain of @p s that holds @p hash. */
static inline GV_DiskPageRef **bucket_of(const DiskPageShard *s, uint32_t hash)
{
    return &s->buckets[hash / GV_DISK_PAGE_CACHE_SHARDS % s->nbuckets];
}

/** @brief Double the bucket array once chains average more than one block; without memory they just grow longer. */
static void shard_grow(DiskPageShard *s)
{
    if (s->count < s->nbuckets) return;
    DiskPageShard bigger = *s;
    bigger.nbuckets = s->nbuckets * 2;
    bigger.buckets = (GV_DiskPageRef **)gv_calloc(bigger.nbuckets, sizeof(*bigger.buckets));
    if (!bigger.buckets) return;
    for (GV_DiskPageRef *n = s->lru_head; n; n = n->lru_next) {
        GV_DiskPageRef **bucket = bucket_of(&bigger, n->hash);
        n->hash_next = *bucket;
        *bucket = n;
    }
    gv_free(s->buckets);
    s->buckets = bigger.buckets;
    s->nbuckets = bigger.nbuckets;
}

/** @brief Drop @p node from the shard and give up the shard's reference. */
static void shard_drop(DiskPageShard *s, GV_DiskPageRef *node)
{
    GV_DiskPageRef **pp = bucket_of(s, node->hash);
    while (*pp && *pp != node) pp = &(*pp)->hash_next;
    if (*pp) *pp = node->hash_next;
    shard_lru_remove(s, node);
    s->used_bytes -= node->len;
    s->count--;
    gv_disk_page_ref_release(node);
}

/** @brief Evict least recently used blocks until the shard fits its budget. */
static void shard_evict(DiskPageShard *s)
{
    while (s->lru_tail && s->used_bytes > s->max_bytes) shard_drop(s, s->lru_tail);
}

/** @brief Block stored under the key, or NULL; the shard lock is held. */
static GV_DiskPageRef *shard_find(const DiskPageShard *s, uint32_t hash, const void *key, size_t key_len)
{
    GV_DiskPageRef *n = *bucket_of(s, hash);
    while (n && (n->hash != hash || n->key_len != key_len || memcmp(n->key, key, key_len) != 0)) n = n->hash_next;
    return n;
}

static DiskPageShard *shard_of(GV_DiskPageCache *cache, uint32_t hash)
{
    return &cache->shards[hash % GV_DISK_PAGE_CACHE_SHARDS % cache->shard_count];
}

/** @brief Unlinked block with one reference that owns @p data; NULL with @p data freed on failure. */
static GV_DiskPageRef *page_node_new(uint32_t hash, const void *key, size_t key_len, uint8_t *data, size_t len)
{
    GV_DiskPageRef *n = (GV_DiskPageRef *)gv_calloc(1, sizeof(*n));
    void *k = n ? gv_alloc(key_len ? key_len : 1) : NULL;
    if (!k) {
        gv_free(n);
        gv_free(data);
        return NULL;
    }
    memcpy(k, key, key_len);
    n->key = k;
    n->key_len = key_len;
    n->data = data;
    n->len = len;
    n->hash = hash;
    n->refs = 1;
    return n;
}

/** @brief Store @p node, adding the shard's reference; the shard lock is held. */
static void shard_store(DiskPageShard *s, GV_DiskPageRef *node)
{
    shard_grow(s);
    GV_DiskPageRef **bucket = bucket_of(s, node->hash);
    __atomic_add_fetch(&node->refs, 1, __ATOMIC_RELAXED);
    node->hash_next = *bucket;
    *bucket = node;
    shard_lru_push(s, node);
    s->count++;
    s->used_bytes += node->len;
    shard_evict(s);
}

GV_DiskPageCache *gv_disk_page_cache_create(size_t max_bytes)
{
    GV_DiskPageCache *cache = (GV_DiskPageCache *)gv_calloc(1, sizeof(GV_DiskPageCache));
    if (!cache) return NULL;
    size_t want = max_bytes / GV_DISK_PAGE_CACHE_SHARDS >= GV_DISK_PAGE_CACHE_SHARD_MIN ? GV_DISK_PAGE_CACHE_SHARDS : 1;
    for (size_t i = 0; i < want; ++i) {
        DiskPageShard *s = &cache->shards[i];
        s->buckets = (GV_DiskPageRef **)gv_calloc(GV_DISK_PAGE_CACHE_BUCKETS, sizeof(*s->buckets));
        if (!s->buckets || pthread_mutex_init(&s->lock, NULL) != 0) {
            gv_free(s->buckets);
            gv_disk_page_cache_destroy(cache);
            return NULL;
        }
        s->nbuckets = GV_DISK_PAGE_CACHE_BUCKETS;
        cache->shard_count = i + 1;
    }
    cache->max_bytes = max_bytes;
    for (size_t i = 0; i < want; ++i) cache->shards[i].max_bytes = max_bytes / want;
    return cache;
}

void gv_disk_page_cache_destroy(GV_DiskPageCache *cache)
{
    if (!cache) return;
    for (size_t i = 0; i < cache->shard_count; ++i) {
        DiskPageShard *s = &cache->shards[i];
        while (s->lru_head) shard_drop(s, s->lru_head);
        gv_free(s->buckets);
        pthread_mutex_destroy(&s->lock);
    }
    gv_free(cache);
}

void gv_disk_page_cache_set_max_bytes(GV_DiskPageCache *cache, size_t max_bytes)
{
    if (!cache) return;
    __atomic_store_n(&cache->max_bytes, max_bytes, __ATOMIC_RELAXED);
    for (size_t i = 0; i < cache->shard_count; ++i) {
        DiskPageShard *s = &cache->shards[i];
        pthread_mutex_lock(&s->lock);
        s->max_bytes = max_bytes / cache->shard_count;
        shard_evict(s);
        pthread_mutex_unlock(&s->lock);
    }
}

void gv_disk_page_cache_get_stats(const GV_DiskPageCache *cache, GV_DiskPageCacheStats *out)
{
    if (!cache || !out) return;
    memset(out, 0, sizeof(*out));
    out->max_bytes = __atomic_load_n(&cache->max_bytes, __ATOMIC_RELAXED);
    for (size_t i = 0; i < cache->shard_count; ++i) {
        DiskPageShard *s = (DiskPageShard *)&cache->shards[i];
        pthread_mutex_lock(&s->lock);
        out->cache_hits += s->hits;
        out->cache_misses += s->misses;
        out->cached_entries += s->count;
        out->used_bytes += s->used_bytes;
        pthread_mutex_unlock(&s->lock);
    }
}

GV_DiskPageRef *gv_disk_page_cache_acquire(GV_DiskPageCache *cache, const void *key, size_t key_len)
{
    if (!cache || !key) return NULL;
    uint32_t hash = gv_fnv1a((const char *)key, key_len);
    DiskPageShard *s = shard_of(cache, hash);
    pthread_mutex_lock(&s->lock);
    GV_DiskPageRef *n = shard_find(s, hash, key, key_len);
    if (n) {
        __atomic_add_fetch(&n->refs, 1, __ATOMIC_RELAXED);
        s->hits++;
        shard_lru_remove(s, n);
        shard_lru_push(s, n);
    } else {
        s->misses++;
    }
    pthread_mutex_unlock(&s->lock);
    return n;
}

GV_DiskPageRef *gv_disk_page_cache_adopt(GV_DiskPageCache *cache, const void *key, size_t key_len, uint8_t *data,
                                         size_t len)
{
    if (!cache || !key || !data) {
        gv_free(data);
        return NULL;
    }
    uint32_t hash = gv_fnv1a((const char *)key, key_len);
    GV_DiskPageRef *node = page_node_new(hash, key, key_len, data, len);
    if (!node) return NULL;
    DiskPageShard *s = shard_of(cache, hash);
    pthread_mutex_lock(&s->lock);
    GV_DiskPageRef *old = shard_find(s, hash, key, key_len);
    if (old) __atomic_add_fetch(&old->refs, 1, __ATOMIC_RELAXED);
    else if (len <= s->max_bytes) shard_store(s, node);
    pthread_mutex_unlock(&s->lock);
    if (!old) return node;
    gv_disk_page_ref_release(node);
    return old;
}

/** @brief 1 when @p len more bytes fit at the cost of spare pages only, 0 otherwise; the shard lock is held. */
static int shard_make_room(DiskPageShard *s, size_t len)
{
    while (s->used_bytes + len > s->max_bytes) {
        if (!s->lru_tail || !s->lru_tail->spare) return 0;
        shard_drop(s, s->lru_tail);
    }
    return 1;
}

void gv_disk_page_cache_offer(GV_DiskPageCache *cache, const void *key, size_t key_len, const uint8_t *data, size_t len)
{
    if (!cache || !key || !data || len == 0) return;
    uint32_t hash = gv_fnv1a((const char *)key, key_len);
    DiskPageShard *s = shard_of(cache, hash);
    pthread_mutex_lock(&s->lock);
    int full = s->used_bytes + len > s->max_bytes;
    int wanted = !full || (s->lru_tail && s->lru_tail->spare && s->misses % GV_DISK_PAGE_CACHE_OFFER_EVERY == 0);
    pthread_mutex_unlock(&s->lock);
    if (!wanted) return;
    uint8_t *copy = (uint8_t *)gv_alloc(len);
    if (!copy) return;
    memcpy(copy, data, len);
    GV_DiskPageRef *node = page_node_new(hash, key, key_len, copy, len);
    if (!node) return;
    node->spare = 1;
    pthread_mutex_lock(&s->lock);
    if (!shard_find(s, hash, key, key_len) && shard_make_room(s, len)) shard_store(s, node);
    pthread_mutex_unlock(&s->lock);
    gv_disk_page_ref_release(node);
}

const uint8_t *gv_disk_page_cache_lookup(GV_DiskPageCache *cache, const char *key, size_t *len_out)
{
    if (!cache || !key) return NULL;
    GV_DiskPageRef *ref = gv_disk_page_cache_acquire(cache, key, strlen(key));
    if (!ref) return NULL;
    uint8_t *scratch = disk_page_scratch_get(ref->len);
    if (scratch) {
        memcpy(scratch, ref->data, ref->len);
        if (len_out) *len_out = ref->len;
    }
    gv_disk_page_ref_release(ref);
    return scratch;
}

int gv_disk_page_cache_insert(GV_DiskPageCache *cache, const char *key,
                              const uint8_t *data, size_t len)
{
    if (!cache || !key || !data || len == 0) return -1;
    size_t key_len = strlen(key);
    uint32_t hash = gv_fnv1a(key, key_len);
    DiskPageShard *s = shard_of(cache, hash);
    if (__atomic_load_n(&cache->max_bytes, __ATOMIC_RELAXED) == 0) return -1;
    uint8_t *copy = (uint8_t *)gv_alloc(len);
    if (!copy) return -1;
    memcpy(copy, data, len);
    GV_DiskPageRef *node = page_node_new(hash, key, key_len, copy, len);
    if (!node) return -1;
    pthread_mutex_lock(&s->lock);
    GV_DiskPageRef *old = shard_find(s, hash, key, key_len);
    if (old) shard_drop(s, old);
    shard_store(s, node);
    pthread_mutex_unlock(&s->lock);
    gv_disk_page_ref_release(node);
    return 0;
}

void gv_disk_page_cache_remove_key(GV_DiskPageCache *cache, const void *key, size_t key_len)
{
    if (!cache || !key) return;
    uint32_t hash = gv_fnv1a((const char *)key, key_len);
    DiskPageShard *s = shard_of(cache, hash);
    pthread_mutex_lock(&s->lock);
    GV_DiskPageRef *n = shard_find(s, hash, key, key_len);
    if (n) shard_drop(s, n);
    pthread_mutex_unlock(&s->lock);
}

void gv_disk_page_cache_remove(GV_DiskPageCache *cache, const char *key)
{
    if (key) gv_disk_page_cache_remove_key(cache, key, strlen(key));
}
