/**
 * metadata_index.c - inverted index mapping metadata (key=value) -> the set of
 * vectors carrying it, used to accelerate filtered search.
 *
 * Posting lists are roaring-lite bitmaps (GV_IdBitmap). Entries live in a
 * key=value hash table for equality lookups and are also linked into a per-key
 * group so range scans visit only that key's values, each with its number
 * parsed once at insert time. Entries whose posting empties are freed.
 */
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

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

typedef struct GV_MetadataKeyGroup {
    char *key;
    uint32_t hash;
    size_t count;
    GV_MetadataKVEntry *head;
    struct GV_MetadataKeyGroup *next;
} GV_MetadataKeyGroup;

struct GV_MetadataIndex {
    GV_MetadataKVEntry **buckets;
    size_t bucket_count;
    size_t total_entries;
    GV_MetadataKeyGroup **key_buckets;
    size_t key_bucket_count;
    size_t total_keys;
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
    index->buckets = (GV_MetadataKVEntry **)gv_calloc(index->bucket_count, sizeof(*index->buckets));
    index->key_buckets =
        (GV_MetadataKeyGroup **)gv_calloc(index->key_bucket_count, sizeof(*index->key_buckets));
    if (index->buckets == NULL || index->key_buckets == NULL) {
        gv_free(index->buckets);
        gv_free(index->key_buckets);
        gv_free(index);
        return NULL;
    }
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
            gv_free(g);
            g = gnext;
        }
    }
    gv_free(index->key_buckets);
    gv_free(index->buckets);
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
    gv_free(g);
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

/** @brief Look up the key=value entry; NULL when absent. */
static GV_MetadataKVEntry *metadata_index_find(const GV_MetadataIndex *index, const char *key,
                                               const char *value) {
    if (index == NULL || key == NULL || value == NULL) {
        return NULL;
    }
    uint32_t hash = metadata_index_hash_pair(key, value);
    for (GV_MetadataKVEntry *e = index->buckets[hash & (index->bucket_count - 1)]; e != NULL;
         e = e->next) {
        if (e->hash == hash && strcmp(e->key, key) == 0 && strcmp(e->value, value) == 0) {
            return e;
        }
    }
    return NULL;
}

/** @brief Look up or insert the key=value entry; NULL on OOM. */
static GV_MetadataKVEntry *metadata_index_find_or_create(GV_MetadataIndex *index, const char *key,
                                                         const char *value) {
    GV_MetadataKVEntry *entry = metadata_index_find(index, key, value);
    if (entry != NULL) {
        return entry;
    }
    GV_MetadataKeyGroup *g = metadata_index_group(index, key, 1);
    if (g == NULL) {
        return NULL;
    }
    if ((index->total_entries + 1) * 4 > index->bucket_count * 3) {
        (void)metadata_index_grow(index);
    }
    entry = (GV_MetadataKVEntry *)gv_calloc(1, sizeof(GV_MetadataKVEntry));
    if (entry != NULL) {
        entry->value = gv_dup_cstr(value);
        entry->ids = gv_id_bitmap_create();
    }
    if (entry == NULL || entry->value == NULL || entry->ids == NULL) {
        if (entry != NULL) {
            gv_free(entry->value);
            gv_id_bitmap_free(entry->ids);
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
    index->total_entries++;
    return entry;
}

int metadata_index_add(GV_MetadataIndex *index, const char *key, const char *value, size_t vector_index) {
    if (index == NULL || key == NULL || value == NULL) {
        return -1;
    }
    GV_MetadataKVEntry *entry = metadata_index_find_or_create(index, key, value);
    if (entry == NULL) {
        return -1;
    }
    if (gv_id_bitmap_add(entry->ids, (uint64_t)vector_index) != 0) {
        if (gv_id_bitmap_cardinality(entry->ids) == 0) {
            metadata_index_drop_entry(index, entry);
        }
        return -1;
    }
    return 0;
}

int metadata_index_remove(GV_MetadataIndex *index, const char *key, const char *value, size_t vector_index) {
    if (index == NULL || key == NULL || value == NULL) {
        return -1;
    }
    GV_MetadataKVEntry *entry = metadata_index_find(index, key, value);
    if (entry == NULL) {
        return 0;
    }
    gv_id_bitmap_remove(entry->ids, (uint64_t)vector_index);
    if (gv_id_bitmap_cardinality(entry->ids) == 0) {
        metadata_index_drop_entry(index, entry);
    }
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

int metadata_index_remove_vector(GV_MetadataIndex *index, size_t vector_index) {
    if (index == NULL) {
        return -1;
    }
    for (size_t i = 0; i < index->key_bucket_count; ++i) {
        GV_MetadataKeyGroup *g = index->key_buckets[i];
        while (g != NULL) {
            GV_MetadataKeyGroup *gnext = g->next;
            GV_MetadataKVEntry *e = g->head;
            while (e != NULL) {
                GV_MetadataKVEntry *enext = e->key_next;
                if (gv_id_bitmap_contains(e->ids, (uint64_t)vector_index) &&
                    gv_id_bitmap_remove(e->ids, (uint64_t)vector_index) == 0 &&
                    gv_id_bitmap_cardinality(e->ids) == 0) {
                    metadata_index_drop_entry(index, e);
                }
                e = enext;
            }
            g = gnext;
        }
    }
    return 0;
}

int metadata_index_copy_vector(const GV_MetadataIndex *from_index, size_t from_vector_index,
                               GV_MetadataIndex *to_index, size_t to_vector_index) {
    if (from_index == NULL || to_index == NULL) {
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
    GV_MetadataKeyGroup *g = metadata_index_group((GV_MetadataIndex *)index, key, 0);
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
    GV_MetadataKeyGroup *g = metadata_index_group((GV_MetadataIndex *)index, key, 0);
    for (GV_MetadataKVEntry *e = g ? g->head : NULL; e != NULL; e = e->key_next) {
        GV_MetadataIndexValue v = { e->value, e->num, e->has_num, e->full_num };
        if (fn(&v, e->ids, ctx) != 0) {
            break;
        }
    }
    return 0;
}

size_t metadata_index_entry_count(const GV_MetadataIndex *index) {
    return index ? index->total_entries : 0;
}
