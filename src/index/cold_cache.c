/**
 * @file cold_cache.c
 * @brief Bounded on-disk block cache: append-only regions recycled oldest first, index rebuilt from sidecar files.
 */

#include "cold_internal.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include "core/file_lock.h"
#include "core/log.h"
#include "core/memory.h"
#include "core/utils.h"

#ifdef _WIN32
#include <direct.h>
#define cold_mkdir(p) _mkdir(p)
#else
#define cold_mkdir(p) mkdir((p), 0700)
#endif

#define CACHE_REGIONS      16
#define CACHE_MIN_REGION   ((uint64_t)1 << 20)
#define CACHE_MAGIC        0x31494347u
#define CACHE_HEADER_BYTES 24
#define CACHE_RECORD_BYTES 48
#define CACHE_NONE         UINT32_MAX

typedef struct {
    ColdCacheKey key;
    uint64_t pos;
    uint32_t len;
    uint32_t region;
    uint64_t seq;
    uint32_t next;
} CacheEntry;

typedef struct {
    FILE *data;
    FILE *reader;            /**< @ref data opened again: on Windows a positional read moves the file position. */
    FILE *index;
    uint64_t seq;
    uint64_t used;
    int broken;
} CacheRegion;

struct ColdCache {
    pthread_mutex_t mu;
    pthread_mutex_t write_mu;
    char *dir;
    int lock_fd;
    uint64_t region_bytes;
    CacheRegion region[CACHE_REGIONS];
    size_t current;
    uint64_t next_seq;
    CacheEntry *entries;
    uint32_t count;
    uint32_t cap;
    uint32_t *buckets;
    uint32_t nbuckets;
};

static uint32_t cache_bucket(const ColdCache *c, const ColdCacheKey *k) {
    return (uint32_t)gv_mix64(k->id.lo ^ ((uint64_t)k->part << 32 | k->off)) & (c->nbuckets - 1);
}

static int cache_key_eq(const ColdCacheKey *a, const ColdCacheKey *b) {
    return id_eq(a->id, b->id) && a->part == b->part && a->off == b->off;
}

/** @brief 1 while the region @p e was written to has not been recycled. */
static int cache_live(const ColdCache *c, const CacheEntry *e) {
    return e->len != 0 && c->region[e->region].seq == e->seq;
}

/** @brief Drop dead entries and rebuild the hash table, doubling it when still more than half full; 0 or -1. */
static int cache_rehash(ColdCache *c) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < c->count; i++) {
        if (cache_live(c, &c->entries[i])) c->entries[n++] = c->entries[i];
    }
    c->count = n;
    if (!c->entries || n > c->cap / 2) {
        uint32_t cap = c->cap ? c->cap * 2 : 1024;
        if (cap < c->cap) return -1;
        CacheEntry *e = (CacheEntry *)gv_realloc(c->entries, cap * sizeof(*e));
        if (!e) return -1;
        c->entries = e;
        uint32_t *b = (uint32_t *)gv_realloc(c->buckets, cap * sizeof(*b));
        if (!b) return -1;
        c->buckets = b;
        c->cap = c->nbuckets = cap;
    }
    memset(c->buckets, 0xFF, c->nbuckets * sizeof(*c->buckets));
    for (uint32_t i = 0; i < n; i++) {
        uint32_t *head = &c->buckets[cache_bucket(c, &c->entries[i].key)];
        c->entries[i].next = *head;
        *head = i;
    }
    return 0;
}

/** @brief Index of the live entry for @p key, or CACHE_NONE. */
static uint32_t cache_lookup(const ColdCache *c, const ColdCacheKey *key) {
    if (!c->nbuckets) return CACHE_NONE;
    for (uint32_t i = c->buckets[cache_bucket(c, key)]; i != CACHE_NONE; i = c->entries[i].next) {
        if (cache_key_eq(&c->entries[i].key, key) && cache_live(c, &c->entries[i])) return i;
    }
    return CACHE_NONE;
}

/** @brief Add or replace an entry; 0 or -1. */
static int cache_insert(ColdCache *c, CacheEntry e) {
    uint32_t at = cache_lookup(c, &e.key);
    if (at != CACHE_NONE) {
        e.next = c->entries[at].next;
        c->entries[at] = e;
        return 0;
    }
    if (c->count == c->cap && cache_rehash(c) != 0) return -1;
    uint32_t *head = &c->buckets[cache_bucket(c, &e.key)];
    e.next = *head;
    c->entries[c->count] = e;
    *head = c->count++;
    return 0;
}

static void cache_record_encode(uint8_t *p, const CacheEntry *e) {
    memset(p, 0, CACHE_RECORD_BYTES);
    gv_put_u64(p, e->key.id.hi);
    gv_put_u64(p + 8, e->key.id.lo);
    gv_put_u32(p + 16, e->key.part);
    gv_put_u32(p + 20, e->key.off);
    gv_put_u64(p + 24, e->pos);
    gv_put_u32(p + 32, e->len);
    gv_put_u32(p + 44, gv_cold_crc(p, 44));
}

/** @brief Empty region @p r and give it the next sequence number; 0 or -1. Caller holds write_mu. */
static int cache_recycle(ColdCache *c, size_t r) {
    CacheRegion *g = &c->region[r];
    pthread_mutex_lock(&c->mu);
    g->seq = c->next_seq++;
    g->used = 0;
    pthread_mutex_unlock(&c->mu);
    uint8_t h[CACHE_HEADER_BYTES] = {0};
    gv_put_u32(h, CACHE_MAGIC);
    gv_put_u64(h + 8, g->seq);
    gv_put_u32(h + 20, gv_cold_crc(h, 20));
    g->broken = fseek(g->index, 0, SEEK_SET) != 0 || fseek(g->data, 0, SEEK_SET) != 0 || ftruncate(fileno(g->index), 0) != 0 ||
                ftruncate(fileno(g->data), 0) != 0 || fwrite(h, 1, sizeof(h), g->index) != sizeof(h) || fflush(g->index) != 0;
    return g->broken ? -1 : 0;
}

/** @brief Load the index of region @p r written by an earlier run; an unreadable one is left empty (seq 0). */
static void cache_load_region(ColdCache *c, size_t r) {
    CacheRegion *g = &c->region[r];
    uint8_t h[CACHE_HEADER_BYTES], rec[CACHE_RECORD_BYTES];
    struct stat st;
    if (fstat(fileno(g->data), &st) != 0) return;
    if (fseek(g->index, 0, SEEK_SET) != 0) return;
    if (fread(h, 1, sizeof(h), g->index) != sizeof(h) || gv_get_u32(h) != CACHE_MAGIC ||
        gv_get_u32(h + 20) != gv_cold_crc(h, 20) || gv_get_u64(h + 8) == 0)
        return;
    g->seq = gv_get_u64(h + 8);
    long good = CACHE_HEADER_BYTES;
    while (fread(rec, 1, sizeof(rec), g->index) == sizeof(rec) && gv_get_u32(rec + 44) == gv_cold_crc(rec, 44)) {
        CacheEntry e = {.key = {{gv_get_u64(rec), gv_get_u64(rec + 8)}, gv_get_u32(rec + 16), gv_get_u32(rec + 20)},
                        .pos = gv_get_u64(rec + 24), .len = gv_get_u32(rec + 32), .region = (uint32_t)r, .seq = g->seq};
        if (e.pos != g->used || e.pos + e.len > (uint64_t)st.st_size || e.pos + e.len > c->region_bytes) break;
        if (cache_insert(c, e) != 0) break;
        g->used = e.pos + e.len;
        good += CACHE_RECORD_BYTES;
    }
    if (fseek(g->index, good, SEEK_SET) != 0 || ftruncate(fileno(g->index), good) != 0 ||
        ftruncate(fileno(g->data), (off_t)g->used) != 0 || fseek(g->data, 0, SEEK_END) != 0)
        g->broken = 1;
}

/** @brief Open "<dir>/<name>" for reading and writing without discarding its contents. */
static FILE *cache_open_file(const char *dir, const char *name) {
    size_t n = strlen(dir) + strlen(name) + 2;
    char *path = (char *)gv_alloc(n);
    if (!path) return NULL;
    snprintf(path, n, "%s/%s", dir, name);
    FILE *f = fopen(path, "r+b");
    if (!f && errno == ENOENT) f = fopen(path, "w+b");
    gv_free(path);
    return f;
}

ColdCache *gv_cold_cache_open(const char *dir, uint64_t max_bytes) {
    (void)cold_mkdir(dir);
    ColdCache *c = (ColdCache *)gv_calloc(1, sizeof(*c));
    if (!c) return NULL;
    pthread_mutex_init(&c->mu, NULL);
    pthread_mutex_init(&c->write_mu, NULL);
    c->lock_fd = -1;
    c->region_bytes = max_bytes / CACHE_REGIONS;
    if (c->region_bytes < CACHE_MIN_REGION) c->region_bytes = CACHE_MIN_REGION;
    c->next_seq = 1;
    c->dir = gv_dup_cstr(dir);
    size_t n = strlen(dir) + 6;
    char *lock = (char *)gv_alloc(n);
    if (!c->dir || !lock || cache_rehash(c) != 0) {
        gv_free(lock);
        gv_cold_cache_close(c);
        return NULL;
    }
    snprintf(lock, n, "%s/lock", dir);
    c->lock_fd = gv_file_lock(lock, 0);
    gv_free(lock);
    if (c->lock_fd < 0) {
        GV_LOG_ERROR("cold cache: %s is unusable or in use by another handle", dir);
        gv_cold_cache_close(c);
        return NULL;
    }
    uint64_t newest = 0;
    for (size_t r = 0; r < CACHE_REGIONS; r++) {
        char name[32];
        snprintf(name, sizeof(name), "region-%02u.data", (unsigned)r);
        c->region[r].data = cache_open_file(dir, name);
        c->region[r].reader = cache_open_file(dir, name);
        snprintf(name, sizeof(name), "region-%02u.index", (unsigned)r);
        c->region[r].index = cache_open_file(dir, name);
        if (!c->region[r].data || !c->region[r].reader || !c->region[r].index) {
            gv_cold_cache_close(c);
            return NULL;
        }
        cache_load_region(c, r);
        if (c->region[r].seq > newest) {
            newest = c->region[r].seq;
            c->current = r;
        }
    }
    c->next_seq = newest + 1;
    if ((newest == 0 || c->region[c->current].broken) && cache_recycle(c, c->current) != 0) {
        gv_cold_cache_close(c);
        return NULL;
    }
    return c;
}

void gv_cold_cache_close(ColdCache *c) {
    if (!c) return;
    for (size_t r = 0; r < CACHE_REGIONS; r++) {
        if (c->region[r].data) fclose(c->region[r].data);
        if (c->region[r].reader) fclose(c->region[r].reader);
        if (c->region[r].index) fclose(c->region[r].index);
    }
    if (c->lock_fd >= 0) gv_file_unlock(c->lock_fd);
    pthread_mutex_destroy(&c->mu);
    pthread_mutex_destroy(&c->write_mu);
    gv_free(c->entries);
    gv_free(c->buckets);
    gv_free(c->dir);
    gv_free(c);
}

int gv_cold_cache_find(ColdCache *c, const ColdCacheKey *key, ColdCacheHit *hit) {
    pthread_mutex_lock(&c->mu);
    uint32_t i = cache_lookup(c, key);
    if (i != CACHE_NONE) {
        const CacheEntry *e = &c->entries[i];
        *hit = (ColdCacheHit){fileno(c->region[e->region].reader), e->pos, e->len};
    }
    pthread_mutex_unlock(&c->mu);
    return i != CACHE_NONE;
}

uint32_t gv_cold_cache_max_block(const ColdCache *c) {
    return c->region_bytes > COLD_MAX_BLOCK ? COLD_MAX_BLOCK : (uint32_t)c->region_bytes;
}

void gv_cold_cache_put(ColdCache *c, const ColdCacheKey *key, const void *data, uint32_t len) {
    if (len == 0 || len > gv_cold_cache_max_block(c)) return;
    pthread_mutex_lock(&c->write_mu);
    CacheRegion *g = &c->region[c->current];
    if (g->broken || g->used + len > c->region_bytes) {
        c->current = (c->current + 1) % CACHE_REGIONS;
        g = &c->region[c->current];
        if (cache_recycle(c, c->current) != 0) {
            pthread_mutex_unlock(&c->write_mu);
            return;
        }
    }
    CacheEntry e = {.key = *key, .pos = g->used, .len = len, .region = (uint32_t)c->current, .seq = g->seq};
    uint8_t rec[CACHE_RECORD_BYTES];
    cache_record_encode(rec, &e);
    if (fwrite(data, 1, len, g->data) != len || fflush(g->data) != 0 ||
        fwrite(rec, 1, sizeof(rec), g->index) != sizeof(rec) || fflush(g->index) != 0) {
        g->broken = 1;
    } else {
        pthread_mutex_lock(&c->mu);
        g->used += len;
        (void)cache_insert(c, e);
        pthread_mutex_unlock(&c->mu);
    }
    pthread_mutex_unlock(&c->write_mu);
}

void gv_cold_cache_drop(ColdCache *c, const ColdCacheKey *key) {
    pthread_mutex_lock(&c->mu);
    uint32_t i = cache_lookup(c, key);
    if (i != CACHE_NONE) c->entries[i].len = 0;
    pthread_mutex_unlock(&c->mu);
}
