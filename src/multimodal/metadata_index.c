/**
 * @file metadata_index.c
 * @brief Inverted index from metadata key and value to the vectors carrying it.
 */
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

#include "core/memory.h"
#include "core/numfmt.h"
#include "core/utils.h"
#include "core/id_bitmap.h"
#include "multimodal/metadata_index.h"
#include "core/types.h"

#define GV_METADATA_INDEX_HASH_SIZE 64

struct GV_MetadataKeyGroup;

typedef struct GV_MetadataKVEntry {
    const char *key;
    char *value;
    GV_IdBitmap *ids;
    uint32_t hash;
    double num;
    unsigned char has_num;
    unsigned char full_num;
    struct GV_MetadataKVEntry *next;
    struct GV_MetadataKeyGroup *group;
    struct GV_MetadataKVEntry *key_prev;
    struct GV_MetadataKVEntry *key_next;
} GV_MetadataKVEntry;

/** A numeric value in a group's sorted array; entry is NULL once the value is gone. */
typedef struct {
    double num;
    GV_MetadataKVEntry *entry;
    uint64_t only;             /**< The entry's id when it holds exactly one, else UINT64_MAX. */
} GV_MetadataNum;

#define MIDX_NUM_TAIL 1024u

typedef struct GV_MetadataKeyGroup {
    char *key;
    uint32_t hash;
    size_t count;
    size_t rows;               /**< Ids over all built entries. */
    GV_MetadataKVEntry *head;
    GV_MetadataNum *nums;      /**< NULL until a range asks for the key; sorted below nsorted, newest last. */
    size_t nnums, nsorted, num_cap, num_gone;
    struct GV_MetadataKeyGroup *next;
} GV_MetadataKeyGroup;

#define MIDX_KEY_BYTES 24u
#define MIDX_ENTRY_BYTES 32u

/** Snapshot sections holding the entries nobody has asked for yet. */
typedef struct {
    GV_PageFile *pf;
    const uint8_t *keys;   /**< Per key, by hash: u32 hash, first entry, entry count, 0; u64 name offset. */
    const uint8_t *ents;   /**< Per entry: u32 hash, key, bitmap bytes, 0; u64 value offset, bitmap offset or the only id. */
    const uint8_t *slots;  /**< Open-addressing table of u32 entry + 1. */
    const uint8_t *blob;
    uint32_t nkeys, nents, mask;
    uint32_t *key_left;    /**< Entries per key not built yet. */
    uint8_t *taken;        /**< 1 once the entry was built (it may have been dropped since). */
    size_t left;
} GV_MetadataBase;

/** Posting entries that currently hold one vector id. */
typedef struct GV_MetadataRev {
    size_t id;
    GV_MetadataKVEntry **ents;
    size_t n, cap;
    struct GV_MetadataRev *next;
} GV_MetadataRev;

struct GV_MetadataIndex {
    GV_MetadataKVEntry **buckets;
    size_t bucket_count;
    size_t total_entries;
    GV_MetadataKeyGroup **key_buckets;
    size_t key_bucket_count;
    size_t total_keys;
    pthread_mutex_t mu;    /**< Serialises readers that build entries from base. */
    GV_MetadataBase *base;
    GV_MetadataRev **rev_buckets;
    size_t rev_bucket_count;
    size_t rev_count;
    int rev_ok;            /**< 0 once a reverse-map update ran out of memory. */
};

/** @brief Hash of a key=value pair. */
static uint32_t metadata_index_hash_pair(const char *key, const char *value) {
    return hash_str(key) ^ (hash_str(value) << 1);
}

GV_MetadataIndex *metadata_index_create(void) {
    GV_MetadataIndex *index = (GV_MetadataIndex *)gv_calloc(1, sizeof(GV_MetadataIndex));
    if (index == NULL) {
        return NULL;
    }
    index->bucket_count = GV_METADATA_INDEX_HASH_SIZE;
    index->key_bucket_count = GV_METADATA_INDEX_HASH_SIZE;
    index->rev_bucket_count = GV_METADATA_INDEX_HASH_SIZE;
    index->rev_ok = 1;
    index->buckets = (GV_MetadataKVEntry **)gv_calloc(index->bucket_count, sizeof(*index->buckets));
    index->key_buckets =
        (GV_MetadataKeyGroup **)gv_calloc(index->key_bucket_count, sizeof(*index->key_buckets));
    index->rev_buckets = (GV_MetadataRev **)gv_calloc(index->rev_bucket_count, sizeof(*index->rev_buckets));
    if (index->buckets == NULL || index->key_buckets == NULL || index->rev_buckets == NULL) {
        gv_free(index->buckets);
        gv_free(index->key_buckets);
        gv_free(index->rev_buckets);
        gv_free(index);
        return NULL;
    }
    pthread_mutex_init(&index->mu, NULL);
    return index;
}

void metadata_index_destroy(GV_MetadataIndex *index) {
    if (index == NULL) {
        return;
    }
    for (size_t i = 0; index->key_buckets != NULL && i < index->key_bucket_count; ++i) {
        GV_MetadataKeyGroup *g = index->key_buckets[i];
        while (g != NULL) {
            GV_MetadataKeyGroup *gnext = g->next;
            GV_MetadataKVEntry *e = g->head;
            while (e != NULL) {
                GV_MetadataKVEntry *enext = e->key_next;
                gv_free(e->value);
                gv_id_bitmap_free(e->ids);
                gv_free(e);
                e = enext;
            }
            gv_free(g->key);
            gv_free(g->nums);
            gv_free(g);
            g = gnext;
        }
    }
    gv_free(index->key_buckets);
    gv_free(index->buckets);
    for (size_t i = 0; index->rev_buckets != NULL && i < index->rev_bucket_count; ++i) {
        GV_MetadataRev *r = index->rev_buckets[i];
        while (r != NULL) {
            GV_MetadataRev *next = r->next;
            gv_free(r->ents);
            gv_free(r);
            r = next;
        }
    }
    gv_free(index->rev_buckets);
    if (index->base != NULL) {
        gv_pf_unref(index->base->pf);
        gv_free(index->base->key_left);
        gv_free(index->base->taken);
        gv_free(index->base);
    }
    pthread_mutex_destroy(&index->mu);
    gv_free(index);
}

/** @brief Double the pair hash table; returns 0, or -1 on OOM (table stays valid). */
static int metadata_index_grow(GV_MetadataIndex *index) {
    size_t ncount = index->bucket_count * 2;
    GV_MetadataKVEntry **nb = (GV_MetadataKVEntry **)gv_calloc(ncount, sizeof(*nb));
    if (nb == NULL) {
        return -1;
    }
    for (size_t i = 0; i < index->bucket_count; ++i) {
        GV_MetadataKVEntry *entry = index->buckets[i];
        while (entry != NULL) {
            GV_MetadataKVEntry *next = entry->next;
            size_t b = entry->hash & (ncount - 1);
            entry->next = nb[b];
            nb[b] = entry;
            entry = next;
        }
    }
    gv_free(index->buckets);
    index->buckets = nb;
    index->bucket_count = ncount;
    return 0;
}

/** @brief Double the key-group hash table; returns 0, or -1 on OOM (table stays valid). */
static int metadata_index_grow_keys(GV_MetadataIndex *index) {
    size_t ncount = index->key_bucket_count * 2;
    GV_MetadataKeyGroup **nb = (GV_MetadataKeyGroup **)gv_calloc(ncount, sizeof(*nb));
    if (nb == NULL) {
        return -1;
    }
    for (size_t i = 0; i < index->key_bucket_count; ++i) {
        GV_MetadataKeyGroup *g = index->key_buckets[i];
        while (g != NULL) {
            GV_MetadataKeyGroup *next = g->next;
            size_t b = g->hash & (ncount - 1);
            g->next = nb[b];
            nb[b] = g;
            g = next;
        }
    }
    gv_free(index->key_buckets);
    index->key_buckets = nb;
    index->key_bucket_count = ncount;
    return 0;
}

/** @brief Double the reverse-id hash table; returns 0, or -1 on OOM (table stays valid). */
static int metadata_index_grow_rev(GV_MetadataIndex *index) {
    size_t ncount = index->rev_bucket_count * 2;
    GV_MetadataRev **nb = (GV_MetadataRev **)gv_calloc(ncount, sizeof(*nb));
    if (nb == NULL) {
        return -1;
    }
    for (size_t i = 0; i < index->rev_bucket_count; ++i) {
        GV_MetadataRev *r = index->rev_buckets[i];
        while (r != NULL) {
            GV_MetadataRev *next = r->next;
            size_t b = hash_u64(r->id, ncount);
            r->next = nb[b];
            nb[b] = r;
            r = next;
        }
    }
    gv_free(index->rev_buckets);
    index->rev_buckets = nb;
    index->rev_bucket_count = ncount;
    return 0;
}

/** @brief Reverse-map node of @p id, creating it when @p create is set. */
static GV_MetadataRev *metadata_rev_node(GV_MetadataIndex *index, size_t id, int create) {
    size_t b = hash_u64(id, index->rev_bucket_count);
    for (GV_MetadataRev *r = index->rev_buckets[b]; r != NULL; r = r->next) {
        if (r->id == id) return r;
    }
    if (!create) return NULL;
    if ((index->rev_count + 1) * 4 > index->rev_bucket_count * 3) {
        (void)metadata_index_grow_rev(index);
        b = hash_u64(id, index->rev_bucket_count);
    }
    GV_MetadataRev *r = (GV_MetadataRev *)gv_calloc(1, sizeof(*r));
    if (r == NULL) {
        index->rev_ok = 0;
        return NULL;
    }
    r->id = id;
    r->next = index->rev_buckets[b];
    index->rev_buckets[b] = r;
    index->rev_count++;
    return r;
}

/** @brief Record that @p entry holds @p id. */
static void metadata_rev_add(GV_MetadataIndex *index, size_t id, GV_MetadataKVEntry *entry) {
    if (!index->rev_ok) return;
    GV_MetadataRev *r = metadata_rev_node(index, id, 1);
    if (r == NULL) return;
    for (size_t i = 0; i < r->n; i++)
        if (r->ents[i] == entry) return;
    if (r->n == r->cap) {
        size_t cap = r->cap ? r->cap * 2 : 4;
        GV_MetadataKVEntry **n = (GV_MetadataKVEntry **)gv_realloc(r->ents, cap * sizeof(*n));
        if (n == NULL) {
            index->rev_ok = 0;
            return;
        }
        r->ents = n;
        r->cap = cap;
    }
    r->ents[r->n++] = entry;
}

/** @brief Drop @p entry from the reverse map of @p id. */
static void metadata_rev_del(GV_MetadataIndex *index, size_t id, GV_MetadataKVEntry *entry) {
    GV_MetadataRev *r = metadata_rev_node(index, id, 0);
    if (r == NULL) return;
    for (size_t i = 0; i < r->n; i++) {
        if (r->ents[i] != entry) continue;
        r->ents[i] = r->ents[--r->n];
        break;
    }
    if (r->n != 0) return;
    GV_MetadataRev **pp = &index->rev_buckets[hash_u64(id, index->rev_bucket_count)];
    while (*pp != NULL && *pp != r) pp = &(*pp)->next;
    if (*pp == r) *pp = r->next;
    index->rev_count--;
    gv_free(r->ents);
    gv_free(r);
}

/** @brief Bitmap iterator that records @p entry under each id. */
static int metadata_rev_add_id(uint64_t id, void *ctx) {
    GV_MetadataKVEntry *entry = ((void **)ctx)[0];
    metadata_rev_add(((void **)ctx)[1], (size_t)id, entry);
    return 0;
}

/** @brief Find the group for @p key, creating it when @p create is set. */
static GV_MetadataKeyGroup *metadata_index_group(GV_MetadataIndex *index, const char *key,
                                                 int create) {
    uint32_t hash = hash_str(key);
    for (GV_MetadataKeyGroup *g = index->key_buckets[hash & (index->key_bucket_count - 1)];
         g != NULL; g = g->next) {
        if (g->hash == hash && strcmp(g->key, key) == 0) {
            return g;
        }
    }
    if (!create) {
        return NULL;
    }
    if ((index->total_keys + 1) * 4 > index->key_bucket_count * 3) {
        (void)metadata_index_grow_keys(index);
    }
    GV_MetadataKeyGroup *g = (GV_MetadataKeyGroup *)gv_calloc(1, sizeof(*g));
    if (g == NULL) {
        return NULL;
    }
    g->key = gv_dup_cstr(key);
    if (g->key == NULL) {
        gv_free(g);
        return NULL;
    }
    g->hash = hash;
    size_t b = hash & (index->key_bucket_count - 1);
    g->next = index->key_buckets[b];
    index->key_buckets[b] = g;
    index->total_keys++;
    return g;
}

/** @brief Unlink and free an empty key group. */
static void metadata_index_drop_group(GV_MetadataIndex *index, GV_MetadataKeyGroup *g) {
    GV_MetadataKeyGroup **pp = &index->key_buckets[g->hash & (index->key_bucket_count - 1)];
    while (*pp != NULL && *pp != g) {
        pp = &(*pp)->next;
    }
    if (*pp == g) {
        *pp = g->next;
    }
    index->total_keys--;
    gv_free(g->key);
    gv_free(g->nums);
    gv_free(g);
}

static int metadata_only_id(uint64_t id, void *ctx) {
    *(uint64_t *)ctx = id;
    return 1;
}

/** @brief Sorted-array record of @p e. */
static GV_MetadataNum metadata_num_of(GV_MetadataKVEntry *e) {
    GV_MetadataNum n = { e->num, e, UINT64_MAX };
    if (gv_id_bitmap_cardinality(e->ids) == 1) (void)gv_id_bitmap_iterate(e->ids, metadata_only_id, &n.only);
    return n;
}

/** @brief First of the @p n records of @p v at or above @p x, or above it with @p after. */
static size_t metadata_num_bound(const GV_MetadataNum *v, size_t n, double x, int after) {
    size_t lo = 0;
    while (lo < n) {
        size_t mid = lo + (n - lo) / 2;
        if (v[mid].num < x || (after && v[mid].num == x)) lo = mid + 1;
        else n = mid;
    }
    return lo;
}

/** @brief Drop the sorted array of @p g; the next range rebuilds it. */
static void metadata_nums_drop(GV_MetadataKeyGroup *g) {
    gv_free(g->nums);
    g->nums = NULL;
    g->nnums = g->nsorted = g->num_cap = g->num_gone = 0;
}

/** @brief Record of @p e in its group's array, or NULL. */
static GV_MetadataNum *metadata_num_find(const GV_MetadataKVEntry *e) {
    GV_MetadataKeyGroup *g = e->group;
    if (g->nums == NULL || !e->has_num || e->num != e->num) return NULL;
    for (size_t i = metadata_num_bound(g->nums, g->nsorted, e->num, 0); i < g->nsorted && g->nums[i].num == e->num; ++i)
        if (g->nums[i].entry == e) return &g->nums[i];
    for (size_t i = g->nsorted; i < g->nnums; ++i)
        if (g->nums[i].entry == e) return &g->nums[i];
    return NULL;
}

/** @brief Bring the sorted array up to date after the ids of @p e changed. */
static void metadata_num_refresh(GV_MetadataKVEntry *e) {
    GV_MetadataNum *n = metadata_num_find(e);
    if (n != NULL) *n = metadata_num_of(e);
}

/** @brief Append @p e to its group's array when there is one; on failure the array is dropped. */
static void metadata_num_append(GV_MetadataKVEntry *e) {
    GV_MetadataKeyGroup *g = e->group;
    if (g->nums == NULL || !e->has_num || e->num != e->num) return;
    if (g->nnums == g->num_cap) {
        size_t cap = g->num_cap + g->num_cap / 2 + 64;
        GV_MetadataNum *n = (GV_MetadataNum *)gv_realloc(g->nums, cap * sizeof(*n));
        if (n == NULL) {
            metadata_nums_drop(g);
            return;
        }
        g->nums = n;
        g->num_cap = cap;
    }
    g->nums[g->nnums++] = metadata_num_of(e);
}

/** @brief Order records by number. */
static int metadata_num_cmp(const void *a, const void *b) {
    double x = ((const GV_MetadataNum *)a)->num, y = ((const GV_MetadataNum *)b)->num;
    return (x > y) - (x < y);
}

/** @brief Build the sorted array of @p g, or fold a long tail and many gaps into it; index->mu held. */
static int metadata_nums_ready(GV_MetadataKeyGroup *g) {
    if (g->nums == NULL) {
        g->nums = (GV_MetadataNum *)gv_alloc(g->count * sizeof(*g->nums));
        if (g->nums == NULL) return -1;
        g->num_cap = g->count;
        for (GV_MetadataKVEntry *e = g->head; e != NULL; e = e->key_next)
            if (e->has_num && e->num == e->num) g->nums[g->nnums++] = metadata_num_of(e);
    } else if (g->nnums - g->nsorted <= MIDX_NUM_TAIL + g->nsorted / 64 && g->num_gone <= g->nnums / 2) {
        return 0;
    }
    size_t n = 0;
    for (size_t i = 0; i < g->nnums; ++i)
        if (g->nums[i].entry != NULL) g->nums[n++] = g->nums[i];
    qsort(g->nums, n, sizeof(*g->nums), metadata_num_cmp);
    g->nnums = g->nsorted = n;
    g->num_gone = 0;
    return 0;
}

/** @brief Unlink and free an entry; drops its key group when it was the last value. */
static void metadata_index_drop_entry(GV_MetadataIndex *index, GV_MetadataKVEntry *entry) {
    GV_MetadataKVEntry **pp = &index->buckets[entry->hash & (index->bucket_count - 1)];
    while (*pp != NULL && *pp != entry) {
        pp = &(*pp)->next;
    }
    if (*pp == entry) {
        *pp = entry->next;
    }
    GV_MetadataKeyGroup *g = entry->group;
    GV_MetadataNum *num = metadata_num_find(entry);
    if (num != NULL) {
        num->entry = NULL;
        g->num_gone++;
    }
    if (entry->key_prev != NULL) {
        entry->key_prev->key_next = entry->key_next;
    } else {
        g->head = entry->key_next;
    }
    if (entry->key_next != NULL) {
        entry->key_next->key_prev = entry->key_prev;
    }
    g->count--;
    index->total_entries--;
    gv_free(entry->value);
    gv_id_bitmap_free(entry->ids);
    gv_free(entry);
    if (g->count == 0) {
        metadata_index_drop_group(index, g);
    }
}

/** @brief Look up a built key=value entry; NULL when absent. */
static GV_MetadataKVEntry *metadata_index_find_live(const GV_MetadataIndex *index, const char *key,
                                                    const char *value, uint32_t hash) {
    for (GV_MetadataKVEntry *e = index->buckets[hash & (index->bucket_count - 1)]; e != NULL;
         e = e->next) {
        if (e->hash == hash && strcmp(e->key, key) == 0 && strcmp(e->value, value) == 0) {
            return e;
        }
    }
    return NULL;
}

/** @brief Insert an entry for key=value, which is absent, holding @p ids (taken, also on failure); NULL on OOM. */
static GV_MetadataKVEntry *metadata_index_insert(GV_MetadataIndex *index, const char *key, const char *value,
                                                 GV_IdBitmap *ids) {
    GV_MetadataKVEntry *entry = NULL;
    GV_MetadataKeyGroup *g = metadata_index_group(index, key, 1);
    if (g == NULL) {
        gv_id_bitmap_free(ids);
        return NULL;
    }
    if ((index->total_entries + 1) * 4 > index->bucket_count * 3) {
        (void)metadata_index_grow(index);
    }
    entry = (GV_MetadataKVEntry *)gv_calloc(1, sizeof(GV_MetadataKVEntry));
    if (entry != NULL) {
        entry->value = gv_dup_cstr(value);
        entry->ids = ids;
    }
    if (entry == NULL || entry->value == NULL || entry->ids == NULL) {
        gv_id_bitmap_free(ids);
        if (entry != NULL) {
            gv_free(entry->value);
            gv_free(entry);
        }
        if (g->count == 0) {
            metadata_index_drop_group(index, g);
        }
        return NULL;
    }
    char *end = NULL;
    entry->num = gv_strtod_c(entry->value, &end);
    entry->has_num = end != entry->value;
    entry->full_num = entry->has_num && *end == '\0';
    entry->key = g->key;
    entry->group = g;
    entry->hash = metadata_index_hash_pair(key, value);
    size_t b = entry->hash & (index->bucket_count - 1);
    entry->next = index->buckets[b];
    index->buckets[b] = entry;
    entry->key_next = g->head;
    if (g->head != NULL) {
        g->head->key_prev = entry;
    }
    g->head = entry;
    g->count++;
    g->rows += (size_t)gv_id_bitmap_cardinality(ids);
    index->total_entries++;
    metadata_num_append(entry);
    void *ctx[2] = { entry, index };
    if (index->rev_ok) (void)gv_id_bitmap_iterate(ids, metadata_rev_add_id, ctx);
    return entry;
}

/** @brief Build entry @p b from the snapshot; index->mu held. NULL when malformed or out of memory. */
static GV_MetadataKVEntry *metadata_base_take(GV_MetadataIndex *index, uint32_t b) {
    GV_MetadataBase *base = index->base;
    const uint8_t *e = base->ents + (size_t)b * MIDX_ENTRY_BYTES;
    uint32_t key = gv_get_u32(e + 4), len = gv_get_u32(e + 8);
    uint64_t ids_at = gv_get_u64(e + 24);
    GV_IdBitmap *ids = len ? gv_id_bitmap_deserialize(base->blob + ids_at, len) : gv_id_bitmap_create();
    if (ids != NULL && len == 0 && gv_id_bitmap_add(ids, ids_at) != 0) {
        gv_id_bitmap_free(ids);
        ids = NULL;
    }
    const char *name = (const char *)base->blob + gv_get_u64(base->keys + (size_t)key * MIDX_KEY_BYTES + 16);
    GV_MetadataKVEntry *entry =
        ids ? metadata_index_insert(index, name, (const char *)base->blob + gv_get_u64(e + 16), ids) : NULL;
    if (entry == NULL) {
        (void)gv_pf_reject(base->pf, ids_at);
        return NULL;
    }
    base->taken[b] = 1;
    base->key_left[key]--;
    __atomic_sub_fetch(&base->left, 1, __ATOMIC_RELAXED);
    return entry;
}

/** @brief Unbuilt snapshot entry for key=value, or UINT32_MAX. */
static uint32_t metadata_base_find(const GV_MetadataBase *base, const char *key, const char *value, uint32_t hash) {
    for (uint32_t at = hash & base->mask, n = 0; n <= base->mask; at = (at + 1) & base->mask, ++n) {
        uint32_t b = gv_get_u32(base->slots + (size_t)at * 4);
        if (b == 0) break;
        const uint8_t *e = base->ents + (size_t)(b - 1) * MIDX_ENTRY_BYTES;
        if (gv_get_u32(e) != hash) continue;
        const uint8_t *k = base->keys + (size_t)gv_get_u32(e + 4) * MIDX_KEY_BYTES;
        if (strcmp((const char *)base->blob + gv_get_u64(e + 16), value) == 0 &&
            strcmp((const char *)base->blob + gv_get_u64(k + 16), key) == 0)
            return base->taken[b - 1] ? UINT32_MAX : b - 1;
    }
    return UINT32_MAX;
}

/** @brief Look up the key=value entry; NULL when absent. */
static GV_MetadataKVEntry *metadata_index_find(const GV_MetadataIndex *index, const char *key,
                                               const char *value) {
    if (index == NULL || key == NULL || value == NULL) {
        return NULL;
    }
    uint32_t hash = metadata_index_hash_pair(key, value);
    if (index->base == NULL) {
        return metadata_index_find_live(index, key, value, hash);
    }
    GV_MetadataIndex *mut = (GV_MetadataIndex *)(uintptr_t)index;
    pthread_mutex_lock(&mut->mu);
    GV_MetadataKVEntry *entry = metadata_index_find_live(index, key, value, hash);
    if (entry == NULL) {
        uint32_t b = metadata_base_find(index->base, key, value, hash);
        if (b != UINT32_MAX) entry = metadata_base_take(mut, b);
    }
    pthread_mutex_unlock(&mut->mu);
    return entry;
}

/** @brief Build every entry of snapshot key @p k; index->mu held; 0 or -1. */
static int metadata_base_take_key(GV_MetadataIndex *index, uint32_t k) {
    GV_MetadataBase *base = index->base;
    uint32_t first = gv_get_u32(base->keys + (size_t)k * MIDX_KEY_BYTES + 4);
    for (uint32_t b = first; base->key_left[k] > 0; ++b)
        if (!base->taken[b] && metadata_base_take(index, b) == NULL) return -1;
    return 0;
}

/** @brief Group of @p key with every one of its entries built; NULL when absent. */
static GV_MetadataKeyGroup *metadata_index_full_group(const GV_MetadataIndex *index, const char *key) {
    GV_MetadataIndex *mut = (GV_MetadataIndex *)(uintptr_t)index;
    if (index->base == NULL) return metadata_index_group(mut, key, 0);
    const GV_MetadataBase *base = index->base;
    uint32_t hash = hash_str(key), lo = 0, hi = base->nkeys;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (gv_get_u32(base->keys + (size_t)mid * MIDX_KEY_BYTES) < hash) lo = mid + 1;
        else hi = mid;
    }
    pthread_mutex_lock(&mut->mu);
    for (; lo < base->nkeys; ++lo) {
        const uint8_t *k = base->keys + (size_t)lo * MIDX_KEY_BYTES;
        if (gv_get_u32(k) != hash) break;
        if (strcmp((const char *)base->blob + gv_get_u64(k + 16), key) == 0) (void)metadata_base_take_key(mut, lo);
    }
    GV_MetadataKeyGroup *g = metadata_index_group(mut, key, 0);
    pthread_mutex_unlock(&mut->mu);
    return g;
}

/** @brief Build every entry still in the snapshot; 0 or -1. */
static int metadata_index_build_all(const GV_MetadataIndex *index) {
    if (index->base == NULL) return 0;
    GV_MetadataIndex *mut = (GV_MetadataIndex *)(uintptr_t)index;
    int rc = 0;
    pthread_mutex_lock(&mut->mu);
    for (uint32_t k = 0; rc == 0 && index->base->left > 0 && k < index->base->nkeys; ++k)
        rc = metadata_base_take_key(mut, k);
    pthread_mutex_unlock(&mut->mu);
    return rc;
}

int metadata_index_add(GV_MetadataIndex *index, const char *key, const char *value, size_t vector_index) {
    if (index == NULL || key == NULL || value == NULL) {
        return -1;
    }
    GV_MetadataKVEntry *entry = metadata_index_find(index, key, value);
    if (entry == NULL) entry = metadata_index_insert(index, key, value, gv_id_bitmap_create());
    if (entry == NULL) {
        return -1;
    }
    if (gv_id_bitmap_contains(entry->ids, (uint64_t)vector_index)) return 0;
    if (gv_id_bitmap_add(entry->ids, (uint64_t)vector_index) != 0) {
        if (gv_id_bitmap_cardinality(entry->ids) == 0) {
            metadata_index_drop_entry(index, entry);
        }
        return -1;
    }
    entry->group->rows++;
    metadata_num_refresh(entry);
    metadata_rev_add(index, vector_index, entry);
    return 0;
}

/** @brief Drop @p vector_index from @p entry, and the entry when it was its last id. */
static void metadata_index_entry_remove(GV_MetadataIndex *index, GV_MetadataKVEntry *entry, size_t vector_index) {
    if (gv_id_bitmap_contains(entry->ids, (uint64_t)vector_index) &&
        gv_id_bitmap_remove(entry->ids, (uint64_t)vector_index) == 0) {
        entry->group->rows--;
        if (index->rev_ok) metadata_rev_del(index, vector_index, entry);
    }
    if (gv_id_bitmap_cardinality(entry->ids) == 0) {
        metadata_index_drop_entry(index, entry);
    } else {
        metadata_num_refresh(entry);
    }
}

int metadata_index_remove(GV_MetadataIndex *index, const char *key, const char *value, size_t vector_index) {
    if (index == NULL || key == NULL || value == NULL) {
        return -1;
    }
    GV_MetadataKVEntry *entry = metadata_index_find(index, key, value);
    if (entry == NULL) {
        return 0;
    }
    metadata_index_entry_remove(index, entry, vector_index);
    return 0;
}

typedef struct {
    size_t *out;
    size_t  max;
    size_t  n;
} MetaQueryCtx;

/** @brief Bitmap iterator that appends ids until the output is full. */
static int metadata_query_collect(uint64_t id, void *ctx) {
    MetaQueryCtx *q = (MetaQueryCtx *)ctx;
    if (q->n >= q->max) return 1;
    q->out[q->n++] = (size_t)id;
    return 0;
}

int metadata_index_query(const GV_MetadataIndex *index, const char *key, const char *value,
                         size_t *out_indices, size_t max_indices) {
    if (index == NULL || key == NULL || value == NULL || out_indices == NULL || max_indices == 0) {
        return -1;
    }
    GV_MetadataKVEntry *entry = metadata_index_find(index, key, value);
    if (entry == NULL) {
        return 0;
    }
    MetaQueryCtx q = { out_indices, max_indices, 0 };
    gv_id_bitmap_iterate(entry->ids, metadata_query_collect, &q);
    return (int)q.n;
}

const GV_IdBitmap *metadata_index_query_bitmap(const GV_MetadataIndex *index,
                                               const char *key, const char *value) {
    GV_MetadataKVEntry *entry = metadata_index_find(index, key, value);
    return entry ? entry->ids : NULL;
}

size_t metadata_index_count(const GV_MetadataIndex *index, const char *key, const char *value) {
    GV_MetadataKVEntry *entry = metadata_index_find(index, key, value);
    return entry ? (size_t)gv_id_bitmap_cardinality(entry->ids) : 0;
}

/** @brief Fill the reverse map from every built entry; 0 or -1. */
static int metadata_rev_build(GV_MetadataIndex *index) {
    index->rev_ok = 1;
    for (size_t i = 0; i < index->key_bucket_count; ++i) {
        for (GV_MetadataKeyGroup *g = index->key_buckets[i]; g != NULL; g = g->next) {
            for (GV_MetadataKVEntry *e = g->head; e != NULL; e = e->key_next) {
                void *ctx[2] = { e, index };
                if (gv_id_bitmap_iterate(e->ids, metadata_rev_add_id, ctx) != 0 || !index->rev_ok) {
                    index->rev_ok = 0;
                    return 0;
                }
            }
        }
    }
    return 0;
}

int metadata_index_remove_vector(GV_MetadataIndex *index, size_t vector_index) {
    if (index == NULL || metadata_index_build_all(index) != 0) {
        return -1;
    }
    if (!index->rev_ok) (void)metadata_rev_build(index);
    if (index->rev_ok) {
        GV_MetadataRev *r = metadata_rev_node(index, vector_index, 0);
        size_t n = r ? r->n : 0;
        GV_MetadataKVEntry **ents = n ? (GV_MetadataKVEntry **)gv_alloc(n * sizeof(*ents)) : NULL;
        if (n && ents == NULL) return -1;
        if (n) memcpy(ents, r->ents, n * sizeof(*ents));
        for (size_t i = 0; i < n; i++) metadata_index_entry_remove(index, ents[i], vector_index);
        gv_free(ents);
        return 0;
    }
    for (size_t i = 0; i < index->key_bucket_count; ++i) {
        GV_MetadataKeyGroup *g = index->key_buckets[i];
        while (g != NULL) {
            GV_MetadataKeyGroup *gnext = g->next;
            GV_MetadataKVEntry *e = g->head;
            while (e != NULL) {
                GV_MetadataKVEntry *enext = e->key_next;
                if (gv_id_bitmap_contains(e->ids, (uint64_t)vector_index)) metadata_index_entry_remove(index, e, vector_index);
                e = enext;
            }
            g = gnext;
        }
    }
    return 0;
}

int metadata_index_copy_vector(const GV_MetadataIndex *from_index, size_t from_vector_index,
                               GV_MetadataIndex *to_index, size_t to_vector_index) {
    if (from_index == NULL || to_index == NULL || metadata_index_build_all(from_index) != 0) {
        return -1;
    }
    for (size_t i = 0; i < from_index->key_bucket_count; ++i) {
        for (GV_MetadataKeyGroup *g = from_index->key_buckets[i]; g != NULL; g = g->next) {
            for (GV_MetadataKVEntry *e = g->head; e != NULL; e = e->key_next) {
                if (gv_id_bitmap_contains(e->ids, (uint64_t)from_vector_index) &&
                    metadata_index_add(to_index, e->key, e->value, to_vector_index) != 0) {
                    return -1;
                }
            }
        }
    }
    return 0;
}

int metadata_index_update(GV_MetadataIndex *index, size_t vector_index,
                          const void *old_metadata, const void *new_metadata) {
    if (index == NULL) {
        return -1;
    }
    for (const GV_Metadata *cur = (const GV_Metadata *)old_metadata; cur != NULL; cur = cur->next) {
        if (cur->key != NULL && cur->value != NULL) {
            metadata_index_remove(index, cur->key, cur->value, vector_index);
        }
    }
    int rc = 0;
    for (const GV_Metadata *cur = (const GV_Metadata *)new_metadata; cur != NULL; cur = cur->next) {
        if (cur->key != NULL && cur->value != NULL &&
            metadata_index_add(index, cur->key, cur->value, vector_index) != 0) {
            rc = -1;
        }
    }
    return rc;
}

int metadata_index_foreach_key(const GV_MetadataIndex *index, const char *key,
                               int (*fn)(const char *value, const GV_IdBitmap *ids, void *ctx),
                               void *ctx) {
    if (index == NULL || key == NULL || fn == NULL) {
        return -1;
    }
    GV_MetadataKeyGroup *g = metadata_index_full_group(index, key);
    for (GV_MetadataKVEntry *e = g ? g->head : NULL; e != NULL; e = e->key_next) {
        if (fn(e->value, e->ids, ctx) != 0) {
            break;
        }
    }
    return 0;
}

int metadata_index_foreach_key_parsed(const GV_MetadataIndex *index, const char *key,
                                      int (*fn)(const GV_MetadataIndexValue *value,
                                                const GV_IdBitmap *ids, void *ctx),
                                      void *ctx) {
    if (index == NULL || key == NULL || fn == NULL) {
        return -1;
    }
    GV_MetadataKeyGroup *g = metadata_index_full_group(index, key);
    for (GV_MetadataKVEntry *e = g ? g->head : NULL; e != NULL; e = e->key_next) {
        GV_MetadataIndexValue v = { e->value, e->num, e->has_num, e->full_num };
        if (fn(&v, e->ids, ctx) != 0) {
            break;
        }
    }
    return 0;
}

/** @brief Add the ids of record @p n to @p out. */
static int metadata_num_collect(const GV_MetadataNum *n, int full_only, GV_IdBits *out) {
    if (n->entry == NULL || (full_only && !n->entry->full_num)) return 0;
    return n->only != UINT64_MAX ? gv_id_bits_add(out, n->only) : gv_id_bits_or(out, n->entry->ids);
}

/** @brief Group of @p key with its sorted array ready and the sorted records of the interval in [*@p from, *@p to); NULL when absent, *@p rc -1 on OOM. */
static const GV_MetadataKeyGroup *metadata_num_span(const GV_MetadataIndex *index, const char *key, double lo, double hi,
                                                    int open, size_t *from, size_t *to, int *rc) {
    *rc = 0;
    if (lo != lo || hi != hi) return NULL;
    GV_MetadataKeyGroup *g = metadata_index_full_group(index, key);
    if (g == NULL) return NULL;
    GV_MetadataIndex *mut = (GV_MetadataIndex *)(uintptr_t)index;
    pthread_mutex_lock(&mut->mu);
    *rc = metadata_nums_ready(g);
    pthread_mutex_unlock(&mut->mu);
    if (*rc != 0) return NULL;
    *from = metadata_num_bound(g->nums, g->nsorted, lo, open & 1);
    *to = metadata_num_bound(g->nums, g->nsorted, hi, !(open & 2));
    return g;
}

/** @brief Add ids of values of @p key whose number is @p x; 0 or -1. */
static int metadata_num_point(const GV_MetadataIndex *index, const char *key, double x, int open, GV_IdBits *out) {
    GV_MetadataKeyGroup *g = metadata_index_full_group(index, key);
    int rc = 0;
    for (GV_MetadataKVEntry *e = g ? g->head : NULL; e != NULL && rc == 0; e = e->key_next) {
        if (!e->has_num || e->num != x || ((open & 4) && !e->full_num)) continue;
        uint64_t only = UINT64_MAX;
        if (gv_id_bitmap_cardinality(e->ids) == 1) (void)gv_id_bitmap_iterate(e->ids, metadata_only_id, &only);
        rc = only != UINT64_MAX ? gv_id_bits_add(out, only) : gv_id_bits_or(out, e->ids);
    }
    return rc;
}

int metadata_index_range(const GV_MetadataIndex *index, const char *key, double lo, double hi, int open,
                         GV_IdBits *out) {
    if (index == NULL || key == NULL || out == NULL) return -1;
    if (lo != lo || hi != hi) return 0;
    if (lo == hi && open == 0) {
        GV_MetadataKeyGroup *g = metadata_index_full_group(index, key);
        if (g == NULL) return 0;
        if (g->nums == NULL) return metadata_num_point(index, key, lo, open, out);
    }
    size_t from, to;
    int rc;
    const GV_MetadataKeyGroup *g = metadata_num_span(index, key, lo, hi, open, &from, &to, &rc);
    if (g == NULL) return rc;
    for (size_t i = from; i < to && rc == 0; ++i) rc = metadata_num_collect(&g->nums[i], open & 4, out);
    for (size_t i = g->nsorted; i < g->nnums && rc == 0; ++i) {
        double x = g->nums[i].num;
        if ((open & 1 ? x > lo : x >= lo) && (open & 2 ? x < hi : x <= hi))
            rc = metadata_num_collect(&g->nums[i], open & 4, out);
    }
    return rc;
}

size_t metadata_index_range_values(const GV_MetadataIndex *index, const char *key, double lo, double hi, int open) {
    if (index == NULL || key == NULL || lo != lo || hi != hi) return 0;
    if (lo == hi && open == 0) {
        GV_MetadataKeyGroup *g = metadata_index_full_group(index, key);
        size_t n = 0;
        if (g != NULL && g->nums == NULL) {
            for (GV_MetadataKVEntry *e = g->head; e != NULL; e = e->key_next)
                n += e->has_num && e->num == lo && (!(open & 4) || e->full_num);
            return n;
        }
    }
    size_t from, to;
    int rc;
    const GV_MetadataKeyGroup *g = metadata_num_span(index, key, lo, hi, open, &from, &to, &rc);
    return g == NULL ? 0 : (to > from ? to - from : 0) + (g->nnums - g->nsorted);
}

typedef struct {
    const GV_IdBitmap *in;
    GV_IdBits *out;
    size_t n;
} GV_MetadataPick;

/** @brief Take @p id when it is wanted. */
static int metadata_pick_id(uint64_t id, void *ctx) {
    GV_MetadataPick *p = (GV_MetadataPick *)ctx;
    if (p->in != NULL && !gv_id_bitmap_contains(p->in, id)) return 0;
    p->n++;
    return gv_id_bits_add(p->out, id);
}

/** @brief Take the wanted ids of record @p n; 0 or -1. */
static int metadata_pick_num(const GV_MetadataNum *n, GV_MetadataPick *p) {
    if (n->entry == NULL) return 0;
    return n->only != UINT64_MAX ? metadata_pick_id(n->only, p) : gv_id_bitmap_iterate(n->entry->ids, metadata_pick_id, p);
}

int metadata_index_extreme(const GV_MetadataIndex *index, const char *key, int greatest, size_t k, const GV_IdBitmap *in,
                           size_t budget, GV_IdBits *out, size_t *rows) {
    if (index == NULL || key == NULL || out == NULL || k == 0) return -1;
    size_t from, to;
    int rc;
    const GV_MetadataKeyGroup *g = metadata_num_span(index, key, -INFINITY, INFINITY, 0, &from, &to, &rc);
    if (g == NULL) return rc;
    if (g->nnums - g->num_gone != g->count) return 0;
    *rows = g->rows;
    GV_MetadataPick p = { in, out, 0 };
    double last = greatest ? -INFINITY : INFINITY;
    size_t left = to - from;
    for (; left > 0 && rc == 0; --left, --budget) {
        const GV_MetadataNum *n = &g->nums[greatest ? from + left - 1 : to - left];
        if (p.n >= k && n->num != last) break;
        if (budget == 0) return 0;
        last = n->num;
        rc = metadata_pick_num(n, &p);
    }
    if (p.n < k) last = greatest ? -INFINITY : INFINITY;
    for (size_t i = g->nsorted; i < g->nnums && rc == 0; ++i)
        if (greatest ? g->nums[i].num >= last : g->nums[i].num <= last) rc = metadata_pick_num(&g->nums[i], &p);
    return rc != 0 ? -1 : p.n >= k;
}

size_t metadata_index_key_values(const GV_MetadataIndex *index, const char *key) {
    const GV_MetadataKeyGroup *g = index && key ? metadata_index_full_group(index, key) : NULL;
    return g ? g->count : 0;
}

size_t metadata_index_entry_count(const GV_MetadataIndex *index) {
    if (index == NULL) return 0;
    return index->total_entries + (index->base ? __atomic_load_n(&index->base->left, __ATOMIC_RELAXED) : 0);
}

/** @brief Order key groups by hash. */
static int metadata_group_cmp(const void *a, const void *b) {
    const GV_MetadataKeyGroup *x = *(GV_MetadataKeyGroup *const *)a, *y = *(GV_MetadataKeyGroup *const *)b;
    return (x->hash > y->hash) - (x->hash < y->hash);
}

/** @brief Write the string @p v with its terminator and return its offset in the section. */
static uint64_t metadata_put_str(GV_PfWriter *w, const char *v) {
    uint64_t at = gv_pfw_section_pos(w);
    gv_pfw_write(w, v, strlen(v) + 1);
    return at;
}

int metadata_index_write(const GV_MetadataIndex *index, GV_PfWriter *w, uint32_t first_id) {
    if (metadata_index_build_all(index) != 0 || index->total_entries >= UINT32_MAX / 4) return -1;
    size_t nk = index->total_keys, ne = index->total_entries, slots = 8;
    while (slots < ne * 2) slots *= 2;
    GV_MetadataKeyGroup **groups = (GV_MetadataKeyGroup **)gv_alloc((nk ? nk : 1) * sizeof(*groups));
    uint8_t *keys = (uint8_t *)gv_calloc(nk ? nk : 1, MIDX_KEY_BYTES);
    uint8_t *ents = (uint8_t *)gv_calloc(ne ? ne : 1, MIDX_ENTRY_BYTES);
    uint8_t *table = (uint8_t *)gv_calloc(slots, 4);
    int rc = groups && keys && ents && table ? 0 : -1;
    size_t k = 0;
    for (size_t i = 0; rc == 0 && i < index->key_bucket_count; ++i)
        for (GV_MetadataKeyGroup *g = index->key_buckets[i]; g != NULL; g = g->next) groups[k++] = g;
    if (rc == 0) qsort(groups, nk, sizeof(*groups), metadata_group_cmp);

    gv_pfw_begin(w, first_id, 64);
    uint32_t b = 0;
    for (size_t i = 0; rc == 0 && i < nk; ++i) {
        uint8_t *kr = keys + i * MIDX_KEY_BYTES;
        gv_put_u32(kr, groups[i]->hash);
        gv_put_u32(kr + 4, b);
        gv_put_u32(kr + 8, (uint32_t)groups[i]->count);
        gv_put_u64(kr + 16, metadata_put_str(w, groups[i]->key));
        for (const GV_MetadataKVEntry *e = groups[i]->head; rc == 0 && e != NULL; e = e->key_next, ++b) {
            uint8_t *er = ents + (size_t)b * MIDX_ENTRY_BYTES;
            uint8_t *bits = NULL;
            size_t len = 0;
            uint64_t ids_at = 0;
            gv_put_u32(er, e->hash);
            gv_put_u32(er + 4, (uint32_t)i);
            gv_put_u64(er + 16, metadata_put_str(w, e->value));
            if (gv_id_bitmap_cardinality(e->ids) == 1) {
                (void)gv_id_bitmap_iterate(e->ids, metadata_only_id, &ids_at);
            } else if (gv_id_bitmap_serialize(e->ids, &bits, &len) == 0 && len > 0 && len <= UINT32_MAX) {
                ids_at = gv_pfw_section_pos(w);
                gv_pfw_write(w, bits, len);
            } else {
                rc = -1;
            }
            gv_free(bits);
            gv_put_u32(er + 8, (uint32_t)len);
            gv_put_u64(er + 24, ids_at);
            size_t at = e->hash & (slots - 1);
            while (gv_get_u32(table + at * 4) != 0) at = (at + 1) & (slots - 1);
            gv_put_u32(table + at * 4, b + 1);
        }
    }
    gv_pfw_write(w, "", 1);
    gv_pfw_begin(w, first_id + 1, 64);
    if (rc == 0) gv_pfw_write(w, keys, nk * MIDX_KEY_BYTES);
    gv_pfw_begin(w, first_id + 2, 64);
    if (rc == 0) gv_pfw_write(w, ents, ne * MIDX_ENTRY_BYTES);
    gv_pfw_begin(w, first_id + 3, 64);
    if (rc == 0) gv_pfw_write(w, table, slots * 4);
    gv_free(groups);
    gv_free(keys);
    gv_free(ents);
    gv_free(table);
    return rc;
}

/** @brief Check every offset in the snapshot tables once so lookups need no checks; 0 or -1. */
static int metadata_base_check(GV_MetadataBase *base, uint64_t blob_len) {
    if (blob_len == 0 || base->blob[blob_len - 1] != 0) return -1;
    uint32_t next = 0;
    for (uint32_t k = 0; k < base->nkeys; ++k) {
        const uint8_t *kr = base->keys + (size_t)k * MIDX_KEY_BYTES;
        uint32_t first = gv_get_u32(kr + 4), count = gv_get_u32(kr + 8);
        if (first != next || count == 0 || count > base->nents - first || gv_get_u64(kr + 16) >= blob_len) return -1;
        for (uint32_t b = first; b < first + count; ++b) {
            const uint8_t *e = base->ents + (size_t)b * MIDX_ENTRY_BYTES;
            uint32_t len = gv_get_u32(e + 8);
            uint64_t at = gv_get_u64(e + 24);
            if (gv_get_u32(e + 4) != k || gv_get_u64(e + 16) >= blob_len ||
                (len > 0 && (at > blob_len || len > blob_len - at)))
                return -1;
        }
        base->key_left[k] = count;
        next = first + count;
    }
    for (size_t i = 0; i <= base->mask; ++i)
        if (gv_get_u32(base->slots + i * 4) > base->nents) return -1;
    return next == base->nents ? 0 : -1;
}

GV_MetadataIndex *metadata_index_map(GV_PageFile *pf, uint32_t first_id) {
    uint64_t len[4];
    const uint8_t *sec[4];
    for (uint32_t i = 0; i < 4; ++i) {
        sec[i] = (const uint8_t *)gv_pf_section(pf, first_id + i, &len[i], NULL, 1);
        if (sec[i] == NULL || gv_pf_verify_section(pf, first_id + i) != 0) return NULL;
    }
    uint64_t slots = len[3] / 4;
    if (len[1] % MIDX_KEY_BYTES || len[2] % MIDX_ENTRY_BYTES || len[3] % 4 || slots == 0 || (slots & (slots - 1)) ||
        slots > UINT32_MAX || len[2] / MIDX_ENTRY_BYTES >= slots || len[1] / MIDX_KEY_BYTES > UINT32_MAX)
        return NULL;
    GV_MetadataIndex *index = metadata_index_create();
    GV_MetadataBase *base = index ? (GV_MetadataBase *)gv_calloc(1, sizeof(*base)) : NULL;
    if (base == NULL) {
        metadata_index_destroy(index);
        return NULL;
    }
    index->base = base;
    index->rev_ok = 0;
    base->pf = gv_pf_ref(pf);
    base->blob = sec[0];
    base->keys = sec[1];
    base->ents = sec[2];
    base->slots = sec[3];
    base->nkeys = (uint32_t)(len[1] / MIDX_KEY_BYTES);
    base->nents = (uint32_t)(len[2] / MIDX_ENTRY_BYTES);
    base->mask = (uint32_t)slots - 1;
    base->left = base->nents;
    base->key_left = (uint32_t *)gv_calloc((size_t)base->nkeys + 1, sizeof(uint32_t));
    base->taken = (uint8_t *)gv_calloc((size_t)base->nents + 1, 1);
    if (base->key_left == NULL || base->taken == NULL || metadata_base_check(base, len[0]) != 0) {
        metadata_index_destroy(index);
        return NULL;
    }
    return index;
}
