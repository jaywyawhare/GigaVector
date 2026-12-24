#define _POSIX_C_SOURCE 200809L

#include <pthread.h>
#include "core/memory.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "core/compat.h"
#include "core/utils.h"
#include "core/atomic_file.h"

#include "specialized/point_id.h"
#include "security/crypto.h"

#ifndef _WIN32
#include <unistd.h>
#else
#include <io.h>
#define fsync(fd) _commit(fd)
#endif

#define GV_POINTID_DEFAULT_CAPACITY 64
#define GV_POINTID_LOAD_FACTOR      0.7
#define GV_POINTID_UUID_BUF_MIN     37

#define FNV_OFFSET_BASIS UINT64_C(14695981039346656037)
#define FNV_PRIME        UINT64_C(1099511628211)

static uint64_t fnv1a_hash(const char *str)
{
    const uint8_t *p = (const uint8_t *)str;
    uint64_t hash = FNV_OFFSET_BASIS;
    while (*p) {
        hash ^= (uint64_t)*p++;
        hash *= FNV_PRIME;
    }
    return hash;
}

typedef struct {
    char    *string_id;
    size_t   internal_index;
    uint64_t hash;
    int      occupied;
} GV_PointIDEntry;

typedef struct {
    char  **ids;
    size_t  capacity;
} GV_ReverseMap;

#define GV_POINTID_REC 24u

/** Snapshot entries; replaced or removed ones are marked dead and live entries move to the hash table. */
typedef struct {
    GV_PageFile *pf;
    const uint8_t *recs;    /**< Per entry, by internal index: u64 hash, u64 internal index, u64 name offset. */
    const uint8_t *slots;   /**< Open-addressing table of u32 entry + 1. */
    const char *names;
    size_t n, mask, ndead;
    uint8_t *dead;
    uint64_t *index;        /**< Per entry internal index since a renumbering, or NULL while recs has it. */
} GV_PointIDBase;

struct GV_PointIDMap {
    GV_PointIDBase   base;
    GV_PointIDEntry *buckets;
    size_t           capacity;
    size_t           count;
    GV_ReverseMap    reverse;
    pthread_rwlock_t rwlock;
    size_t           views;
    char           **graveyard;
    size_t           buried, graves;
};

static size_t next_pow2(size_t n)
{
    if (n == 0) return 1;
    n--;
    n |= n >> 1;
    n |= n >> 2;
    n |= n >> 4;
    n |= n >> 8;
    n |= n >> 16;
#if SIZE_MAX > 0xFFFFFFFFU
    n |= n >> 32;
#endif
    return n + 1;
}

/**
 * @brief Locate the bucket for @p key, or the first empty slot.
 *
 * @param buckets   Bucket array.
 * @param capacity  Number of buckets.
 * @param key       NUL-terminated string to look up.
 * @param hash      Precomputed FNV-1a hash of @p key.
 * @param out_idx   Output: bucket index.
 * @return 1 if the key was found (exact match), 0 if the slot is empty.
 */
static int find_bucket(const GV_PointIDEntry *buckets, size_t capacity,
                       const char *key, uint64_t hash, size_t *out_idx)
{
    size_t mask = capacity - 1;
    size_t idx  = (size_t)(hash & mask);

    for (size_t i = 0; i < capacity; i++) {
        size_t probe = (idx + i) & mask;
        const GV_PointIDEntry *e = &buckets[probe];

        if (!e->occupied) {
            *out_idx = probe;
            return 0;
        }
        if (e->hash == hash && strcmp(e->string_id, key) == 0) {
            *out_idx = probe;
            return 1;
        }
    }

    *out_idx = 0;
    return 0;
}

/** @brief Name of snapshot entry @p i. */
static const char *base_name(const GV_PointIDBase *b, size_t i)
{
    return b->names + gv_get_u64(b->recs + i * GV_POINTID_REC + 16);
}

/** @brief Internal index of snapshot entry @p i. */
static size_t base_index(const GV_PointIDBase *b, size_t i)
{
    return b->index != NULL ? (size_t)b->index[i] : (size_t)gv_get_u64(b->recs + i * GV_POINTID_REC + 8);
}

/** @brief Free a name no table points at, or keep it while a view may still read it. */
static void id_release(GV_PointIDMap *map, char *id)
{
    if (map->views > 0) {
        if (map->buried == map->graves) {
            size_t cap = map->graves ? map->graves * 2 : 64;
            char **g = (char **)gv_realloc(map->graveyard, cap * sizeof(char *));
            if (g == NULL) return;
            map->graveyard = g;
            map->graves = cap;
        }
        map->graveyard[map->buried++] = id;
        return;
    }
    gv_free(id);
}

/** @brief Live snapshot entry for @p key, or SIZE_MAX. */
static size_t base_find(const GV_PointIDBase *b, const char *key, uint64_t hash)
{
    if (b->n == 0) return SIZE_MAX;
    for (size_t k = 0, at = (size_t)hash & b->mask; k <= b->mask; k++, at = (at + 1) & b->mask) {
        uint32_t e = gv_get_u32(b->slots + at * 4);
        if (e == 0) break;
        if (gv_get_u64(b->recs + (size_t)(e - 1) * GV_POINTID_REC) == hash && strcmp(base_name(b, e - 1), key) == 0)
            return b->dead[e - 1] ? SIZE_MAX : e - 1;
    }
    return SIZE_MAX;
}

/** @brief Name of the first live snapshot entry with internal index @p index, or NULL. */
static const char *base_reverse(const GV_PointIDBase *b, size_t index)
{
    size_t lo = 0, hi = b->n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (base_index(b, mid) < index) lo = mid + 1;
        else hi = mid;
    }
    for (; lo < b->n && base_index(b, lo) == index; lo++)
        if (!b->dead[lo]) return base_name(b, lo);
    return NULL;
}

/** @brief Stop serving snapshot entry @p i. */
static void base_kill(GV_PointIDBase *b, size_t i)
{
    b->dead[i] = 1;
    b->ndead++;
}

static int reverse_ensure(GV_ReverseMap *rev, size_t needed_index)
{
    if (needed_index < rev->capacity) {
        return 0;
    }

    if (needed_index == SIZE_MAX) return -1;
    size_t new_cap = rev->capacity == 0 ? 64 : rev->capacity;
    while (new_cap <= needed_index) {
        if (new_cap > SIZE_MAX / 2) { new_cap = needed_index + 1; break; }
        new_cap *= 2;
    }

    char **new_ids = (char **)gv_realloc(rev->ids, new_cap * sizeof(char *));
    if (!new_ids) {
        return -1;
    }

    memset(new_ids + rev->capacity, 0, (new_cap - rev->capacity) * sizeof(char *));

    rev->ids      = new_ids;
    rev->capacity = new_cap;
    return 0;
}

static int map_resize(GV_PointIDMap *map, size_t new_capacity)
{
    new_capacity = next_pow2(new_capacity);

    GV_PointIDEntry *new_buckets = (GV_PointIDEntry *)gv_calloc(new_capacity,
                                                              sizeof(GV_PointIDEntry));
    if (!new_buckets) {
        return -1;
    }

    for (size_t i = 0; i < map->capacity; i++) {
        GV_PointIDEntry *old = &map->buckets[i];
        if (!old->occupied) {
            continue;
        }

        size_t new_idx;
        find_bucket(new_buckets, new_capacity, old->string_id, old->hash, &new_idx);

        new_buckets[new_idx] = *old;
    }

    gv_free(map->buckets);
    map->buckets  = new_buckets;
    map->capacity = new_capacity;
    return 0;
}

GV_PointIDMap *point_id_create(size_t initial_capacity)
{
    if (initial_capacity == 0) {
        initial_capacity = GV_POINTID_DEFAULT_CAPACITY;
    }
    initial_capacity = next_pow2(initial_capacity);

    GV_PointIDMap *map = (GV_PointIDMap *)gv_calloc(1, sizeof(GV_PointIDMap));
    if (!map) {
        return NULL;
    }

    if (pthread_rwlock_init(&map->rwlock, NULL) != 0) {
        gv_free(map);
        return NULL;
    }

    map->buckets = (GV_PointIDEntry *)gv_calloc(initial_capacity, sizeof(GV_PointIDEntry));
    if (!map->buckets) {
        pthread_rwlock_destroy(&map->rwlock);
        gv_free(map);
        return NULL;
    }

    map->capacity = initial_capacity;
    return map;
}

void point_id_destroy(GV_PointIDMap *map)
{
    if (!map) {
        return;
    }

    for (size_t i = 0; i < map->capacity; i++) {
        if (map->buckets[i].occupied) {
            gv_free(map->buckets[i].string_id);
        }
    }

    for (size_t i = 0; i < map->buried; i++) gv_free(map->graveyard[i]);
    gv_free(map->graveyard);
    gv_free(map->buckets);
    gv_free(map->reverse.ids);
    gv_free(map->base.dead);
    gv_free(map->base.index);
    gv_pf_unref(map->base.pf);
    pthread_rwlock_destroy(&map->rwlock);
    gv_free(map);
}

int point_id_set(GV_PointIDMap *map, const char *string_id, size_t internal_index)
{
    if (!map || !string_id) {
        return -1;
    }

    pthread_rwlock_wrlock(&map->rwlock);

    if ((double)(map->count + 1) / (double)map->capacity > GV_POINTID_LOAD_FACTOR) {
        if (map_resize(map, map->capacity * 2) != 0) {
            pthread_rwlock_unlock(&map->rwlock);
            return -1;
        }
    }

    uint64_t hash = fnv1a_hash(string_id);
    size_t   idx;
    int      found = find_bucket(map->buckets, map->capacity, string_id, hash, &idx);

    if (found) {
        size_t old_index = map->buckets[idx].internal_index;

        if (old_index < map->reverse.capacity && map->reverse.ids[old_index] == map->buckets[idx].string_id) {
            map->reverse.ids[old_index] = NULL;
        }

        map->buckets[idx].internal_index = internal_index;

        if (reverse_ensure(&map->reverse, internal_index) == 0) {
            map->reverse.ids[internal_index] = map->buckets[idx].string_id;
        }

        pthread_rwlock_unlock(&map->rwlock);
        return 0;
    }

    char *id_copy = gv_dup_cstr(string_id);
    if (!id_copy) {
        pthread_rwlock_unlock(&map->rwlock);
        return -1;
    }

    size_t in_base = base_find(&map->base, string_id, hash);
    if (in_base != SIZE_MAX) base_kill(&map->base, in_base);

    map->buckets[idx].string_id      = id_copy;
    map->buckets[idx].internal_index = internal_index;
    map->buckets[idx].hash           = hash;
    map->buckets[idx].occupied       = 1;
    map->count++;

    if (reverse_ensure(&map->reverse, internal_index) == 0) {
        map->reverse.ids[internal_index] = id_copy;
    }

    pthread_rwlock_unlock(&map->rwlock);
    return 0;
}

int point_id_get(const GV_PointIDMap *map, const char *string_id, size_t *out_index)
{
    if (!map || !string_id || !out_index) {
        return -1;
    }

    pthread_rwlock_rdlock((pthread_rwlock_t *)&map->rwlock);

    uint64_t hash = fnv1a_hash(string_id);
    size_t   idx;
    int      found = find_bucket(map->buckets, map->capacity, string_id, hash, &idx);

    if (found) {
        *out_index = map->buckets[idx].internal_index;
        pthread_rwlock_unlock((pthread_rwlock_t *)&map->rwlock);
        return 0;
    }
    size_t in_base = base_find(&map->base, string_id, hash);
    if (in_base != SIZE_MAX) {
        *out_index = base_index(&map->base, in_base);
        pthread_rwlock_unlock((pthread_rwlock_t *)&map->rwlock);
        return 0;
    }

    pthread_rwlock_unlock((pthread_rwlock_t *)&map->rwlock);
    return -1;
}

/** @brief Name of @p internal_index, or NULL; caller holds the lock. */
static const char *reverse_find(const GV_PointIDMap *map, size_t internal_index)
{
    const char *id = internal_index < map->reverse.capacity ? map->reverse.ids[internal_index] : NULL;
    return id ? id : base_reverse(&map->base, internal_index);
}

/** @brief Drop @p string_id; caller holds the write lock. */
static int remove_locked(GV_PointIDMap *map, const char *string_id)
{
    uint64_t hash = fnv1a_hash(string_id);
    size_t   idx;
    int      found = find_bucket(map->buckets, map->capacity, string_id, hash, &idx);

    if (!found) {
        size_t in_base = base_find(&map->base, string_id, hash);
        if (in_base != SIZE_MAX) base_kill(&map->base, in_base);
        return in_base != SIZE_MAX ? 0 : -1;
    }

    size_t rev_idx = map->buckets[idx].internal_index;
    if (rev_idx < map->reverse.capacity && map->reverse.ids[rev_idx] == map->buckets[idx].string_id) {
        map->reverse.ids[rev_idx] = NULL;
    }

    id_release(map, map->buckets[idx].string_id);

    map->buckets[idx].string_id = NULL;
    map->buckets[idx].occupied  = 0;
    map->count--;

    size_t mask = map->capacity - 1;
    size_t probe = (idx + 1) & mask;
    while (map->buckets[probe].occupied) {
        GV_PointIDEntry tmp = map->buckets[probe];
        map->buckets[probe].string_id = NULL;
        map->buckets[probe].occupied  = 0;
        map->count--;

        size_t new_idx;
        find_bucket(map->buckets, map->capacity, tmp.string_id, tmp.hash, &new_idx);
        map->buckets[new_idx] = tmp;
        map->count++;

        if (tmp.internal_index < map->reverse.capacity) {
            map->reverse.ids[tmp.internal_index] = map->buckets[new_idx].string_id;
        }

        probe = (probe + 1) & mask;
    }

    return 0;
}

int point_id_remove(GV_PointIDMap *map, const char *string_id)
{
    if (!map || !string_id) {
        return -1;
    }
    pthread_rwlock_wrlock(&map->rwlock);
    int rc = remove_locked(map, string_id);
    pthread_rwlock_unlock(&map->rwlock);
    return rc;
}

int point_id_remove_index(GV_PointIDMap *map, size_t internal_index)
{
    if (!map) return -1;
    pthread_rwlock_wrlock(&map->rwlock);
    const char *id = reverse_find(map, internal_index);
    int rc = id != NULL ? remove_locked(map, id) : -1;
    pthread_rwlock_unlock(&map->rwlock);
    return rc;
}

int point_id_remap_reserve(GV_PointIDMap *map)
{
    if (!map || map->base.n == 0 || map->base.index != NULL) return 0;
    uint64_t *index = (uint64_t *)gv_alloc(map->base.n * sizeof(uint64_t));
    if (index == NULL) return -1;
    for (size_t i = 0; i < map->base.n; i++) index[i] = base_index(&map->base, i);
    pthread_rwlock_wrlock(&map->rwlock);
    map->base.index = index;
    pthread_rwlock_unlock(&map->rwlock);
    return 0;
}

int point_id_remap(GV_PointIDMap *map, const uint8_t *drop, const size_t *to, size_t rows)
{
    if (!map) return 0;
    pthread_rwlock_wrlock(&map->rwlock);
    int rc = map->base.n == 0 || map->base.index != NULL ? 0 : -1;
    char **gone = NULL;
    size_t n_gone = 0, cap = 0;
    for (size_t i = 0; rc == 0 && i < map->capacity; i++) {
        const GV_PointIDEntry *e = &map->buckets[i];
        if (!e->occupied || (e->internal_index < rows && !drop[e->internal_index])) continue;
        if (n_gone == cap) {
            char **g = (char **)gv_realloc(gone, (cap = cap ? cap * 2 : 64) * sizeof(char *));
            if (g == NULL) rc = -1;
            else gone = g;
        }
        if (rc == 0) gone[n_gone++] = e->string_id;
    }
    for (size_t i = 0; rc == 0 && i < n_gone; i++) (void)remove_locked(map, gone[i]);
    gv_free(gone);
    for (size_t i = 0; rc == 0 && i < map->capacity; i++)
        if (map->buckets[i].occupied) map->buckets[i].internal_index = to[map->buckets[i].internal_index];
    for (size_t i = 0; rc == 0 && i < map->reverse.capacity; i++) {
        char *id = map->reverse.ids[i];
        map->reverse.ids[i] = NULL;
        if (id != NULL && i < rows && !drop[i]) map->reverse.ids[to[i]] = id;
    }
    for (size_t i = 0; rc == 0 && i < map->base.n; i++) {
        size_t at = (size_t)map->base.index[i];
        if (!map->base.dead[i] && (at >= rows || drop[at])) base_kill(&map->base, i);
        map->base.index[i] = at < rows ? to[at] : UINT64_MAX;
    }
    pthread_rwlock_unlock(&map->rwlock);
    return rc;
}


int point_id_has(const GV_PointIDMap *map, const char *string_id)
{
    if (!map || !string_id) {
        return -1;
    }

    pthread_rwlock_rdlock((pthread_rwlock_t *)&map->rwlock);

    uint64_t hash = fnv1a_hash(string_id);
    size_t   idx;
    int      found = find_bucket(map->buckets, map->capacity, string_id, hash, &idx) ||
                     base_find(&map->base, string_id, hash) != SIZE_MAX;

    pthread_rwlock_unlock((pthread_rwlock_t *)&map->rwlock);
    return found ? 1 : 0;
}

const char *point_id_reverse_lookup(const GV_PointIDMap *map, size_t internal_index)
{
    if (!map) {
        return NULL;
    }

    pthread_rwlock_rdlock((pthread_rwlock_t *)&map->rwlock);

    const char *result = reverse_find(map, internal_index);

    pthread_rwlock_unlock((pthread_rwlock_t *)&map->rwlock);
    return result;
}

int point_id_reverse_lookup_copy(const GV_PointIDMap *map, size_t internal_index,
                                 char *out, size_t out_size)
{
    if (!map || !out || out_size == 0) {
        return -1;
    }

    pthread_rwlock_rdlock((pthread_rwlock_t *)&map->rwlock);

    int rc = -1;
    const char *id = reverse_find(map, internal_index);
    if (id != NULL) {
        size_t len = strlen(id);
        if (len < out_size) {
            memcpy(out, id, len + 1);
            rc = 0;
        }
    }

    pthread_rwlock_unlock((pthread_rwlock_t *)&map->rwlock);
    return rc;
}

int point_id_generate_uuid(char *buf, size_t buf_size)
{
    if (!buf || buf_size < GV_POINTID_UUID_BUF_MIN) {
        return -1;
    }

    uint8_t bytes[16];
    int have_random = gv_secure_random_bytes(bytes, sizeof(bytes)) == 0;

    if (!have_random) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        uint64_t seed = (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
        seed ^= (uint64_t)(uintptr_t)buf;

        for (int i = 0; i < 16; i++) {
            seed = seed * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
            bytes[i] = (uint8_t)(seed >> 33);
        }
    }

    bytes[6] = (bytes[6] & 0x0F) | 0x40;
    bytes[8] = (bytes[8] & 0x3F) | 0x80;

    snprintf(buf, buf_size,
             "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
             bytes[0],  bytes[1],  bytes[2],  bytes[3],
             bytes[4],  bytes[5],
             bytes[6],  bytes[7],
             bytes[8],  bytes[9],
             bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15]);

    return 0;
}

size_t point_id_count(const GV_PointIDMap *map)
{
    if (!map) {
        return 0;
    }

    pthread_rwlock_rdlock((pthread_rwlock_t *)&map->rwlock);
    size_t n = map->count + map->base.n - map->base.ndead;
    pthread_rwlock_unlock((pthread_rwlock_t *)&map->rwlock);

    return n;
}

int point_id_iterate(const GV_PointIDMap *map,
                         int (*callback)(const char *id, size_t index, void *ctx),
                         void *ctx)
{
    if (!map || !callback) {
        return -1;
    }

    pthread_rwlock_rdlock((pthread_rwlock_t *)&map->rwlock);

    for (size_t i = 0; i < map->capacity; i++) {
        const GV_PointIDEntry *e = &map->buckets[i];
        if (!e->occupied) {
            continue;
        }

        int rc = callback(e->string_id, e->internal_index, ctx);
        if (rc != 0) {
            pthread_rwlock_unlock((pthread_rwlock_t *)&map->rwlock);
            return rc;
        }
    }
    int rc = 0;
    for (size_t i = 0; rc == 0 && i < map->base.n; i++) {
        if (!map->base.dead[i]) rc = callback(base_name(&map->base, i), base_index(&map->base, i), ctx);
    }

    pthread_rwlock_unlock((pthread_rwlock_t *)&map->rwlock);
    return rc;
}

/** @brief Write one sidecar entry; 1 on success. */
static int save_entry(FILE *fp, const char *id, size_t index)
{
    size_t slen = strlen(id);
    return write_size(fp, slen) == 0 && (slen == 0 || fwrite(id, 1, slen, fp) == slen) &&
           write_size(fp, index) == 0;
}

GV_PointIDMap *point_id_load(const char *filepath)
{
    if (!filepath) {
        return NULL;
    }

    FILE *fp = fopen(filepath, "rb");
    if (!fp) {
        return NULL;
    }

    size_t count = 0;
    if (read_size(fp, &count) != 0) {
        fclose(fp);
        return NULL;
    }

    size_t needed = (size_t)((double)count / GV_POINTID_LOAD_FACTOR) + 1;

    GV_PointIDMap *map = point_id_create(needed);
    if (!map) {
        fclose(fp);
        return NULL;
    }

    for (size_t i = 0; i < count; i++) {
        size_t slen = 0;
        if (read_size(fp, &slen) != 0) {
            goto fail;
        }

        if (slen > (size_t)100 * 1024 * 1024) {
            goto fail;
        }

        char *id_buf = (char *)gv_alloc(slen + 1);
        if (!id_buf) {
            goto fail;
        }

        if (slen > 0 && fread(id_buf, 1, slen, fp) != slen) {
            gv_free(id_buf);
            goto fail;
        }
        id_buf[slen] = '\0';

        size_t internal_index = 0;
        if (read_size(fp, &internal_index) != 0) {
            gv_free(id_buf);
            goto fail;
        }

        if (point_id_set(map, id_buf, internal_index) != 0) {
            gv_free(id_buf);
            goto fail;
        }

        gv_free(id_buf);
    }

    fclose(fp);
    return map;

fail:
    fclose(fp);
    point_id_destroy(map);
    return NULL;
}

typedef struct {
    const char *id;
    uint64_t hash;
    size_t index;
    int owner;
} IdRec;

struct GV_PointIDView {
    IdRec *r;
    size_t n;
    size_t cap;
};

/** @brief Order by internal index, the name reverse lookups return first. */
static int idrec_cmp(const void *a, const void *b)
{
    const IdRec *x = (const IdRec *)a, *y = (const IdRec *)b;
    if (x->index != y->index) return x->index < y->index ? -1 : 1;
    if (x->owner != y->owner) return y->owner - x->owner;
    return strcmp(x->id, y->id);
}

/** @brief Give @p v room for @p n entries in memory that is already backed by pages; 0 or -1. */
static int view_room(GV_PointIDView *v, size_t n)
{
    if (n <= v->cap) return 0;
    IdRec *r = (IdRec *)gv_alloc(n * sizeof(IdRec));
    if (r == NULL) return -1;
    memset(r, 0, n * sizeof(IdRec));
    gv_free(v->r);
    v->r = r;
    v->cap = n;
    return 0;
}

GV_PointIDView *point_id_view_create(const GV_PointIDMap *map)
{
    GV_PointIDView *v = (GV_PointIDView *)gv_calloc(1, sizeof(*v));
    size_t n = point_id_count(map);
    if (v == NULL || view_room(v, n + n / 16 + 1) != 0) {
        gv_free(v);
        return NULL;
    }
    return v;
}

int point_id_view_take(GV_PointIDView *v, GV_PointIDMap *map)
{
    if (!v) return -1;
    if (!map) return 0;
    pthread_rwlock_wrlock(&map->rwlock);
    const GV_PointIDBase *b = &map->base;
    int rc = view_room(v, map->count + b->n - b->ndead);
    for (size_t i = 0; rc == 0 && i < map->capacity; i++) {
        const GV_PointIDEntry *e = &map->buckets[i];
        if (!e->occupied) continue;
        int owner = e->internal_index < map->reverse.capacity && map->reverse.ids[e->internal_index] == e->string_id;
        v->r[v->n++] = (IdRec){e->string_id, e->hash, e->internal_index, owner};
    }
    for (size_t i = 0; rc == 0 && i < b->n; i++)
        if (!b->dead[i]) v->r[v->n++] = (IdRec){base_name(b, i), gv_get_u64(b->recs + i * GV_POINTID_REC), base_index(b, i), 0};
    if (rc == 0) map->views++;
    pthread_rwlock_unlock(&map->rwlock);
    return rc;
}

void point_id_view_free(GV_PointIDView *v, GV_PointIDMap *map, int taken)
{
    char **graves = NULL;
    size_t n = 0;
    if (map && taken) {
        pthread_rwlock_wrlock(&map->rwlock);
        if (--map->views == 0) {
            graves = map->graveyard;
            n = map->buried;
            map->graveyard = NULL;
            map->buried = map->graves = 0;
        }
        pthread_rwlock_unlock(&map->rwlock);
    }
    for (size_t i = 0; i < n; i++) gv_free(graves[i]);
    gv_free(graves);
    if (v) gv_free(v->r);
    gv_free(v);
}

size_t point_id_view_count(const GV_PointIDView *v) { return v ? v->n : 0; }

int point_id_view_save(const GV_PointIDView *v, const char *filepath)
{
    GV_AtomicFile af;
    FILE *fp = v && filepath ? gv_atomic_open(&af, filepath) : NULL;
    if (!fp) return -1;
    int ok = write_size(fp, v->n) == 0;
    for (size_t i = 0; ok && i < v->n; i++) ok = save_entry(fp, v->r[i].id, v->r[i].index);
    return gv_atomic_commit(&af, ok);
}

int point_id_save(const GV_PointIDMap *map, const char *filepath)
{
    if (!map || !filepath) return -1;
    GV_PointIDMap *m = (GV_PointIDMap *)(uintptr_t)map;
    GV_PointIDView *v = point_id_view_create(map);
    int taken = point_id_view_take(v, m) == 0;
    int rc = taken ? point_id_view_save(v, filepath) : -1;
    point_id_view_free(v, m, taken);
    return rc;
}

int point_id_view_write(GV_PointIDView *v, GV_PfWriter *w, uint32_t first_id)
{
    size_t n = v->n, slots = 8;
    if (n >= UINT32_MAX / 4) return -1;
    while (slots < n * 2) slots *= 2;
    uint8_t *table = (uint8_t *)gv_calloc(slots, 4);
    if (table == NULL) return -1;
    if (n > 1) qsort(v->r, n, sizeof(IdRec), idrec_cmp);

    gv_pfw_begin(w, first_id, 64);
    uint64_t at = 0;
    for (size_t i = 0; i < n; i++) {
        gv_pfw_u64(w, v->r[i].hash);
        gv_pfw_u64(w, v->r[i].index);
        gv_pfw_u64(w, at);
        at += strlen(v->r[i].id) + 1;
        size_t s = (size_t)v->r[i].hash & (slots - 1);
        while (gv_get_u32(table + s * 4) != 0) s = (s + 1) & (slots - 1);
        gv_put_u32(table + s * 4, (uint32_t)i + 1);
    }
    gv_pfw_begin(w, first_id + 1, 64);
    gv_pfw_write(w, table, slots * 4);
    gv_pfw_begin(w, first_id + 2, 64);
    for (size_t i = 0; i < n; i++) gv_pfw_write(w, v->r[i].id, strlen(v->r[i].id) + 1);
    gv_pfw_write(w, "", 1);
    gv_free(table);
    return 0;
}

GV_PointIDMap *point_id_map_sections(GV_PageFile *pf, uint32_t first_id)
{
    uint64_t len[3];
    const uint8_t *sec[3];
    for (uint32_t i = 0; i < 3; i++) {
        sec[i] = (const uint8_t *)gv_pf_section(pf, first_id + i, &len[i], NULL, 1);
        if (sec[i] == NULL || gv_pf_verify_section(pf, first_id + i) != 0) return NULL;
    }
    size_t n = (size_t)(len[0] / GV_POINTID_REC), slots = (size_t)(len[1] / 4);
    if (len[0] % GV_POINTID_REC || len[1] % 4 || slots <= n || (slots & (slots - 1)) || len[2] == 0 ||
        sec[2][len[2] - 1] != 0)
        return NULL;
    for (size_t i = 0; i < n; i++) {
        const uint8_t *r = sec[0] + i * GV_POINTID_REC;
        if (gv_get_u64(r + 16) >= len[2] || (i > 0 && gv_get_u64(r + 8) < gv_get_u64(r - GV_POINTID_REC + 8)))
            return NULL;
    }
    for (size_t i = 0; i < slots; i++)
        if (gv_get_u32(sec[1] + i * 4) > n) return NULL;
    GV_PointIDMap *map = point_id_create(0);
    uint8_t *dead = (uint8_t *)gv_calloc(n + 1, 1);
    if (map == NULL || dead == NULL) {
        point_id_destroy(map);
        gv_free(dead);
        return NULL;
    }
    map->base = (GV_PointIDBase){.pf = gv_pf_ref(pf), .recs = sec[0], .slots = sec[1], .names = (const char *)sec[2],
                                 .n = n, .mask = slots - 1, .dead = dead};
    return map;
}
