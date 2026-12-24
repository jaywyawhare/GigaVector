#ifndef GIGAVECTOR_GV_DISK_PAGE_CACHE_H
#define GIGAVECTOR_GV_DISK_PAGE_CACHE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GV_DiskPageCache GV_DiskPageCache;

typedef struct {
    size_t cache_hits;
    size_t cache_misses;
    size_t cached_entries;
    size_t used_bytes;
    size_t max_bytes;
} GV_DiskPageCacheStats;

GV_DiskPageCache *gv_disk_page_cache_create(size_t max_bytes);
void gv_disk_page_cache_destroy(GV_DiskPageCache *cache);

void gv_disk_page_cache_set_max_bytes(GV_DiskPageCache *cache, size_t max_bytes);
void gv_disk_page_cache_get_stats(const GV_DiskPageCache *cache, GV_DiskPageCacheStats *out);

/**
 * @brief Cached bytes under @p key, NULL on a miss or without memory; safe to call from any thread.
 *
 * The bytes are a copy in a buffer of the calling thread, valid until that thread's next lookup or its exit.
 * The caller must not free it.
 */
const uint8_t *gv_disk_page_cache_lookup(GV_DiskPageCache *cache, const char *key, size_t *len_out);

/**
 * @brief Insert or replace an entry (copies @p data).
 */
int gv_disk_page_cache_insert(GV_DiskPageCache *cache, const char *key,
                              const uint8_t *data, size_t len);

void gv_disk_page_cache_remove(GV_DiskPageCache *cache, const char *key);

/** A cached block held by a reader; it stays valid until released, even if the cache evicts it. */
typedef struct GV_DiskPageRef GV_DiskPageRef;

/** @brief Pin the block stored under a binary key; NULL on a miss. */
GV_DiskPageRef *gv_disk_page_cache_acquire(GV_DiskPageCache *cache, const void *key, size_t key_len);

/**
 * @brief Hand @p data (from gv_alloc) to the cache and return it pinned.
 *
 * The cache owns @p data even when it is too large to be kept. A block already stored under the key
 * wins and @p data is freed. NULL on allocation failure, with @p data freed.
 */
GV_DiskPageRef *gv_disk_page_cache_adopt(GV_DiskPageCache *cache, const void *key, size_t key_len, uint8_t *data,
                                         size_t len);

/**
 * @brief Keep a copy of @p data for as long as no block stored by the other calls needs the room.
 *
 * Meant for small pages that are cheap to read again: they fill what the blocks leave free, displace
 * only each other, and once the cache is full most offers are declined.
 */
void gv_disk_page_cache_offer(GV_DiskPageCache *cache, const void *key, size_t key_len, const uint8_t *data, size_t len);

/** @brief Bytes of a pinned block. */
const uint8_t *gv_disk_page_ref_data(const GV_DiskPageRef *ref, size_t *len_out);

void gv_disk_page_ref_release(GV_DiskPageRef *ref);

/** @brief gv_disk_page_cache_remove for a binary key. */
void gv_disk_page_cache_remove_key(GV_DiskPageCache *cache, const void *key, size_t key_len);

#ifdef __cplusplus
}
#endif

#endif
