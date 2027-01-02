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
    unsigned char whole;       /**< One record stands for all its ids in the group's numeric order. */
    struct GV_MetadataKVEntry *next;
    struct GV_MetadataKeyGroup *group;
    struct GV_MetadataKVEntry *key_prev;
    struct GV_MetadataKVEntry *key_next;
} GV_MetadataKVEntry;

#define MIDX_BLOCK 256u                       /**< Records in a full block. */
#define MIDX_LISTED 16u                       /**< Most ids of a value that get a record each. */
#define MIDX_CUTS 32u
#define MIDX_CUT_ROWS 2048u                   /**< Fewest rows between two cuts. */
#define MIDX_PARTIAL ((uint64_t)1 << 63)      /**< Record of a value with text after the number. */
#define MIDX_WHOLE ((uint64_t)1 << 62)        /**< Record that points to an entry. */

/** A number and a row that holds it, or the entry of a value that many rows hold; ordered by both. */
typedef struct {
    double num;
    uint64_t ref;
} GV_MetadataNum;

/** A run of the numeric order; @c low is at or below its records and above those of the run before. */
typedef struct {
    GV_MetadataNum low;
    GV_MetadataNum *v;
    size_t n;
} GV_MetadataBlock;

/** Rows of a key by number, with the rows below some numbers as ready sets. */
typedef struct {
    GV_MetadataBlock *blocks;
    size_t nblocks, cap;
    size_t records;
    size_t ncuts;
    double cut[MIDX_CUTS + 1]; /**< Ascending; the last is infinity. */
    GV_IdBits below[MIDX_CUTS + 1];
    size_t changes, settled;   /**< Ids added or removed since the cuts were chosen, and how many may be. */
} GV_MetadataOrder;

typedef struct GV_MetadataKeyGroup {
    char *key;
    uint32_t hash;
    size_t count;
    size_t rows;               /**< Ids over all built entries. */
    size_t unordered, nans;    /**< Entries that are no number, and those among them that parse to NaN. */
    GV_MetadataKVEntry *head;
    GV_MetadataOrder *order;   /**< NULL until a range asks for the key. */
    GV_IdBits *present;        /**< Rows that have the key; NULL until asked for, or when @c multi. */
    int multi;                 /**< Some row was seen with two values, so row sets cannot be subtracted. */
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

/** One posting that holds a row id, and the next one of the same id (0 for none). */
typedef struct {
    GV_MetadataKVEntry *entry;
    uint32_t next;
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
    GV_MetadataRev *rev;   /**< Postings by row id, slot 0 unused; NULL until a vector is removed by id alone. */
    uint32_t *rev_head;    /**< First rev slot of each id below rev_ids. */
    size_t rev_ids, rev_used, rev_cap;
    uint32_t rev_free;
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
    pthread_mutex_init(&index->mu, NULL);
    return index;
}

/** @brief Free the cuts of @p o. */
static void metadata_cuts_drop(GV_MetadataOrder *o) {
    for (size_t i = 0; i < o->ncuts; ++i) gv_free(o->below[i].bits);
    memset(o->below, 0, sizeof(o->below));
    o->ncuts = 0;
}

/** @brief Drop the numeric order of @p g; the next range builds it again. */
static void metadata_order_drop(GV_MetadataKeyGroup *g) {
    if (g->order == NULL) return;
    metadata_cuts_drop(g->order);
    for (size_t i = 0; i < g->order->nblocks; ++i) gv_free(g->order->blocks[i].v);
    gv_free(g->order->blocks);
    gv_free(g->order);
    g->order = NULL;
}

/** @brief Drop the set of rows that have the key of @p g. */
static void metadata_present_drop(GV_MetadataKeyGroup *g) {
    if (g->present != NULL) gv_free(g->present->bits);
    gv_free(g->present);
    g->present = NULL;
}

/** @brief Forget the postings by row id; the next removal by id builds them again. */
static void metadata_rev_drop(GV_MetadataIndex *index) {
    gv_free(index->rev);
    gv_free(index->rev_head);
    index->rev = NULL;
    index->rev_head = NULL;
    index->rev_ids = index->rev_used = index->rev_cap = 0;
    index->rev_free = 0;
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
            metadata_order_drop(g);
            metadata_present_drop(g);
            gv_free(g);
            g = gnext;
        }
    }
    gv_free(index->key_buckets);
    gv_free(index->buckets);
    metadata_rev_drop(index);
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

/** @brief Record that @p entry holds @p id; 0, or -1 on OOM. */
static int metadata_rev_add(GV_MetadataIndex *index, size_t id, GV_MetadataKVEntry *entry) {
    if (id >= index->rev_ids) {
        size_t n = id < index->rev_ids * 2 ? index->rev_ids * 2 : id + 1;
        uint32_t *head = n <= SIZE_MAX / sizeof(*head) ? (uint32_t *)gv_realloc(index->rev_head, n * sizeof(*head)) : NULL;
        if (head == NULL) return -1;
        memset(head + index->rev_ids, 0, (n - index->rev_ids) * sizeof(*head));
        index->rev_head = head;
        index->rev_ids = n;
    }
    uint32_t at = index->rev_free;
    if (at != 0) {
        index->rev_free = index->rev[at].next;
    } else {
        if (index->rev_used + 1 >= index->rev_cap) {
            size_t cap = index->rev_cap * 2 + 64;
            GV_MetadataRev *rev = cap <= UINT32_MAX ? (GV_MetadataRev *)gv_realloc(index->rev, cap * sizeof(*rev)) : NULL;
            if (rev == NULL) return -1;
            index->rev = rev;
            index->rev_cap = cap;
        }
        at = (uint32_t)++index->rev_used;
    }
    index->rev[at] = (GV_MetadataRev){ entry, index->rev_head[id] };
    index->rev_head[id] = at;
    return 0;
}

/** @brief Forget that @p entry holds @p id. */
static void metadata_rev_del(GV_MetadataIndex *index, size_t id, const GV_MetadataKVEntry *entry) {
    uint32_t *link = &index->rev_head[id], at;
    while ((at = *link) != 0 && index->rev[at].entry != entry) link = &index->rev[at].next;
    if (at == 0) return;
    *link = index->rev[at].next;
    index->rev[at].next = index->rev_free;
    index->rev_free = at;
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
    metadata_order_drop(g);
    metadata_present_drop(g);
    gv_free(g);
}

static int metadata_only_id(uint64_t id, void *ctx) {
    *(uint64_t *)ctx = id;
    return 1;
}

/** @brief 1 when @p e has a place in the numeric order of its key. */
static int metadata_ordered(const GV_MetadataKVEntry *e) { return e->has_num && e->num == e->num; }

/** @brief 1 when @p a comes before @p b. */
static int metadata_num_less(GV_MetadataNum a, GV_MetadataNum b) {
    return a.num < b.num || (a.num == b.num && a.ref < b.ref);
}

/** @brief qsort order of records. */
static int metadata_num_cmp(const void *a, const void *b) {
    const GV_MetadataNum *x = (const GV_MetadataNum *)a, *y = (const GV_MetadataNum *)b;
    return x->num != y->num ? (x->num > y->num ? 1 : -1) : (x->ref > y->ref) - (x->ref < y->ref);
}

/** @brief Record of @p e itself. */
static GV_MetadataNum metadata_whole_num(GV_MetadataKVEntry *e) {
    return (GV_MetadataNum){ e->num, (uint64_t)(uintptr_t)e | MIDX_WHOLE | (e->full_num ? 0 : MIDX_PARTIAL) };
}

/** @brief Record of row @p id under @p e. */
static GV_MetadataNum metadata_row_num(const GV_MetadataKVEntry *e, uint64_t id) {
    return (GV_MetadataNum){ e->num, id | (e->full_num ? 0 : MIDX_PARTIAL) };
}

/** @brief Entry that record @p r stands for, NULL when it is a row. */
static const GV_MetadataKVEntry *metadata_num_entry(const GV_MetadataNum *r) {
    return r->ref & MIDX_WHOLE ? (const GV_MetadataKVEntry *)(uintptr_t)(r->ref & ~(MIDX_WHOLE | MIDX_PARTIAL)) : NULL;
}

/** Position in a numeric order; the end is the last block's end. */
typedef struct {
    size_t block, at;
} GV_MetadataPos;

/** @brief Position of the first record that is not before @p x. */
static GV_MetadataPos metadata_order_find(const GV_MetadataOrder *o, GV_MetadataNum x) {
    size_t lo = 0, hi = o->nblocks;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (metadata_num_less(o->blocks[mid].low, x)) lo = mid + 1;
        else hi = mid;
    }
    if (lo == 0) return (GV_MetadataPos){ 0, 0 };
    const GV_MetadataBlock *b = &o->blocks[lo - 1];
    size_t at = 0, n = b->n;
    while (at < n) {
        size_t mid = at + (n - at) / 2;
        if (metadata_num_less(b->v[mid], x)) at = mid + 1;
        else n = mid;
    }
    return (GV_MetadataPos){ lo - 1, at };
}

/** @brief Position of the first record at or above @p x, or above it with @p after. */
static GV_MetadataPos metadata_order_bound(const GV_MetadataOrder *o, double x, int after) {
    return metadata_order_find(o, (GV_MetadataNum){ x, after ? UINT64_MAX : 0 });
}

/** @brief Insert block @p b before block @p at; 0 or -1. */
static int metadata_order_block(GV_MetadataOrder *o, size_t at, GV_MetadataBlock b) {
    if (o->nblocks == o->cap) {
        size_t cap = o->cap * 2 + 4;
        GV_MetadataBlock *nb = (GV_MetadataBlock *)gv_realloc(o->blocks, cap * sizeof(*nb));
        if (nb == NULL) return -1;
        o->blocks = nb;
        o->cap = cap;
    }
    memmove(&o->blocks[at + 1], &o->blocks[at], (o->nblocks - at) * sizeof(b));
    o->blocks[at] = b;
    o->nblocks++;
    return 0;
}

/** @brief Add record @p r; 0 or -1. */
static int metadata_order_put(GV_MetadataOrder *o, GV_MetadataNum r) {
    GV_MetadataPos p = metadata_order_find(o, r);
    if (o->nblocks == 0 || o->blocks[p.block].n == MIDX_BLOCK) {
        GV_MetadataBlock b = { r, (GV_MetadataNum *)gv_alloc(MIDX_BLOCK * sizeof(r)), 0 };
        size_t keep = p.block + 1 == o->nblocks && p.at == MIDX_BLOCK ? MIDX_BLOCK : MIDX_BLOCK / 2;
        if (b.v == NULL || metadata_order_block(o, o->nblocks ? p.block + 1 : 0, b) != 0) {
            gv_free(b.v);
            return -1;
        }
        GV_MetadataBlock *full = &o->blocks[p.block], *fresh = full + 1;
        if (o->nblocks > 1) {
            fresh->n = MIDX_BLOCK - keep;
            full->n = keep;
            memcpy(fresh->v, full->v + keep, fresh->n * sizeof(r));
            if (fresh->n > 0) fresh->low = fresh->v[0];
            if (p.at > keep || fresh->n == 0) p = (GV_MetadataPos){ p.block + 1, p.at - keep };
        }
    }
    GV_MetadataBlock *b = &o->blocks[p.block];
    memmove(&b->v[p.at + 1], &b->v[p.at], (b->n - p.at) * sizeof(r));
    b->v[p.at] = r;
    b->n++;
    if (p.at == 0 && metadata_num_less(r, b->low)) b->low = r;
    o->records++;
    return 0;
}

/** @brief Remove record @p r. */
static void metadata_order_take(GV_MetadataOrder *o, GV_MetadataNum r) {
    GV_MetadataPos p = metadata_order_find(o, r);
    if (p.block < o->nblocks && p.at == o->blocks[p.block].n) p = (GV_MetadataPos){ p.block + 1, 0 };
    if (p.block >= o->nblocks) return;
    GV_MetadataBlock *b = &o->blocks[p.block];
    if (p.at >= b->n || b->v[p.at].num != r.num || b->v[p.at].ref != r.ref) return;
    memmove(&b->v[p.at], &b->v[p.at + 1], (--b->n - p.at) * sizeof(r));
    o->records--;
    if (b->n > 0) return;
    gv_free(b->v);
    memmove(b, b + 1, (--o->nblocks - p.block) * sizeof(*b));
}

typedef struct {
    GV_MetadataOrder *order;
    GV_MetadataNum *out;       /**< Where to append records, NULL to change the order itself. */
    GV_MetadataKVEntry *entry;
    size_t n;
    int add;
} GV_MetadataRecords;

/** @brief Add or remove the record of one row of an entry. */
static int metadata_record_row(uint64_t id, void *ctx) {
    GV_MetadataRecords *c = (GV_MetadataRecords *)ctx;
    GV_MetadataNum r = metadata_row_num(c->entry, id);
    if (id >= MIDX_WHOLE) return -1;
    if (c->out != NULL) c->out[c->n++] = r;
    else if (!c->add) metadata_order_take(c->order, r);
    else return metadata_order_put(c->order, r);
    return 0;
}

/** @brief Bring the row sets of the group of @p e up to date after it gained (@p add) or lost row @p id. */
static void metadata_group_track(GV_MetadataKVEntry *e, uint64_t id, int add) {
    GV_MetadataKeyGroup *g = e->group;
    if (g->present != NULL) {
        if (add && gv_id_bits_has(g->present, id)) g->multi = 1;
        if (!add) gv_id_bits_remove(g->present, id);
        else if (gv_id_bits_add(g->present, id) != 0) metadata_present_drop(g);
        if (g->multi) metadata_present_drop(g);
    }
    GV_MetadataOrder *o = g->order;
    if (o == NULL || !metadata_ordered(e)) return;
    if (g->present == NULL && o->ncuts > 0) metadata_cuts_drop(o);
    o->changes++;
    int rc = 0;
    for (size_t i = 0; rc == 0 && i < o->ncuts; ++i) {
        if (!(e->num < o->cut[i])) continue;
        if (add) rc = gv_id_bits_add(&o->below[i], id);
        else gv_id_bits_remove(&o->below[i], id);
    }
    uint64_t card = gv_id_bitmap_cardinality(e->ids);
    GV_MetadataRecords c = { o, NULL, e, 0, add };
    if (rc == 0 && !e->whole && card <= MIDX_LISTED) {
        rc = metadata_record_row(id, &c);
    } else if (rc == 0 && !e->whole) {
        c.add = 0;
        (void)gv_id_bitmap_iterate(e->ids, metadata_record_row, &c);
        e->whole = 1;
        rc = metadata_order_put(o, metadata_whole_num(e));
    } else if (rc == 0 && card <= MIDX_LISTED / 2) {
        c.add = 1;
        metadata_order_take(o, metadata_whole_num(e));
        e->whole = 0;
        rc = gv_id_bitmap_iterate(e->ids, metadata_record_row, &c);
    }
    if (rc != 0) metadata_order_drop(g);
}

/** @brief Find the rows that have the key of @p g, and whether one of them has two values; index->mu held. */
static void metadata_present_ready(GV_MetadataKeyGroup *g) {
    if (g->present != NULL || g->multi) return;
    g->present = (GV_IdBits *)gv_calloc(1, sizeof(*g->present));
    int rc = g->present ? 0 : -1;
    for (const GV_MetadataKVEntry *e = g->head; rc == 0 && e != NULL; e = e->key_next) rc = gv_id_bits_or(g->present, e->ids);
    if (rc == 0 && gv_id_bits_count(g->present) != g->rows) g->multi = 1;
    if (rc != 0 || g->multi) metadata_present_drop(g);
}

/** @brief Add the rows of record @p r to @p out; 0 or -1. */
static int metadata_num_collect(const GV_MetadataNum *r, GV_IdBits *out) {
    const GV_MetadataKVEntry *e = metadata_num_entry(r);
    return e ? gv_id_bits_or(out, e->ids) : gv_id_bits_add(out, r->ref & ~MIDX_PARTIAL);
}

/** @brief Choose numbers that split the rows of @p g evenly and gather the rows below each; no cuts on OOM. */
static void metadata_cuts_ready(GV_MetadataKeyGroup *g) {
    GV_MetadataOrder *o = g->order;
    if (o->settled > 0 && o->changes <= o->settled) return;
    metadata_cuts_drop(o);
    o->changes = 0;
    o->settled = g->rows / 4 + MIDX_CUT_ROWS;
    metadata_present_ready(g);
    size_t want = g->rows / MIDX_CUT_ROWS < MIDX_CUTS ? g->rows / MIDX_CUT_ROWS : MIDX_CUTS, seen = 0;
    if (g->present == NULL || want < 2 || o->records < 2 * want) return;
    GV_IdBits run = { 0 };
    double last = -INFINITY;
    int rc = 0;
    for (size_t i = 0; rc == 0 && i < o->nblocks; ++i) {
        const GV_MetadataBlock *b = &o->blocks[i];
        for (size_t j = 0; rc == 0 && j < b->n && b->v[j].num < INFINITY; ++j) {
            if (o->ncuts < want && seen >= (o->ncuts + 1) * (g->rows / (want + 1)) && b->v[j].num > last) {
                rc = gv_id_bits_or_diff(&o->below[o->ncuts], &run, NULL);
                o->cut[o->ncuts++] = b->v[j].num;
            }
            last = b->v[j].num;
            const GV_MetadataKVEntry *e = metadata_num_entry(&b->v[j]);
            seen += e ? (size_t)gv_id_bitmap_cardinality(e->ids) : 1;
            if (rc == 0) rc = metadata_num_collect(&b->v[j], &run);
        }
    }
    if (rc == 0) rc = gv_id_bits_or_diff(&o->below[o->ncuts], &run, NULL);
    o->cut[o->ncuts++] = INFINITY;
    gv_free(run.bits);
    if (rc != 0) metadata_cuts_drop(o);
}

/** @brief Build the numeric order of @p g unless there is one; index->mu held; 0 or -1. */
static int metadata_order_ready(GV_MetadataKeyGroup *g) {
    if (g->order != NULL) {
        metadata_cuts_ready(g);
        return 0;
    }
    size_t records = 0;
    for (GV_MetadataKVEntry *e = g->head; e != NULL; e = e->key_next) {
        uint64_t card = gv_id_bitmap_cardinality(e->ids);
        e->whole = card > MIDX_LISTED;
        if (metadata_ordered(e)) records += e->whole ? 1 : (size_t)card;
    }
    GV_MetadataOrder *o = (GV_MetadataOrder *)gv_calloc(1, sizeof(*o));
    GV_MetadataNum *all = (GV_MetadataNum *)gv_alloc((records ? records : 1) * sizeof(*all));
    GV_MetadataRecords c = { o, all, NULL, 0, 1 };
    int rc = o && all ? 0 : -1;
    for (GV_MetadataKVEntry *e = g->head; rc == 0 && e != NULL; e = e->key_next) {
        if (!metadata_ordered(e)) continue;
        c.entry = e;
        if (e->whole) all[c.n++] = metadata_whole_num(e);
        else rc = gv_id_bitmap_iterate(e->ids, metadata_record_row, &c);
    }
    if (rc == 0) qsort(all, c.n, sizeof(*all), metadata_num_cmp);
    const size_t fill = MIDX_BLOCK - MIDX_BLOCK / 4;
    for (size_t at = 0; rc == 0 && at < c.n; at += fill) {
        GV_MetadataBlock b = { all[at], (GV_MetadataNum *)gv_alloc(MIDX_BLOCK * sizeof(*all)), c.n - at < fill ? c.n - at : fill };
        rc = b.v ? metadata_order_block(o, o->nblocks, b) : -1;
        if (rc != 0) gv_free(b.v);
        else memcpy(b.v, all + at, b.n * sizeof(*all));
    }
    gv_free(all);
    g->order = o;
    if (rc != 0) {
        metadata_order_drop(g);
        return -1;
    }
    o->records = c.n;
    metadata_cuts_ready(g);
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
    if (entry->key_prev != NULL) {
        entry->key_prev->key_next = entry->key_next;
    } else {
        g->head = entry->key_next;
    }
    if (entry->key_next != NULL) {
        entry->key_next->key_prev = entry->key_prev;
    }
    g->count--;
    g->unordered -= !metadata_ordered(entry);
    g->nans -= entry->has_num && entry->num != entry->num;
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
    g->unordered += !metadata_ordered(entry);
    g->nans += entry->has_num && entry->num != entry->num;
    index->total_entries++;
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
    metadata_group_track(entry, (uint64_t)vector_index, 1);
    if (index->rev != NULL && metadata_rev_add(index, vector_index, entry) != 0) metadata_rev_drop(index);
    return 0;
}

/** @brief Drop @p vector_index from @p entry, and the entry when it was its last id. */
static void metadata_index_entry_remove(GV_MetadataIndex *index, GV_MetadataKVEntry *entry, size_t vector_index) {
    if (gv_id_bitmap_contains(entry->ids, (uint64_t)vector_index) &&
        gv_id_bitmap_remove(entry->ids, (uint64_t)vector_index) == 0) {
        entry->group->rows--;
        metadata_group_track(entry, (uint64_t)vector_index, 0);
        if (index->rev != NULL) metadata_rev_del(index, vector_index, entry);
    }
    if (gv_id_bitmap_cardinality(entry->ids) == 0) {
        metadata_index_drop_entry(index, entry);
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

typedef struct {
    GV_MetadataIndex *index;
    GV_MetadataKVEntry *entry;
} GV_MetadataRevBuild;

/** @brief Bitmap iterator that records one id of an entry. */
static int metadata_rev_add_id(uint64_t id, void *ctx) {
    GV_MetadataRevBuild *b = (GV_MetadataRevBuild *)ctx;
    return metadata_rev_add(b->index, (size_t)id, b->entry);
}

/** @brief Gather the postings by row id, every entry being built; on OOM there are none. */
static void metadata_rev_build(GV_MetadataIndex *index) {
    int rc = 0;
    for (size_t i = 0; i < index->key_bucket_count; ++i) {
        for (GV_MetadataKeyGroup *g = index->key_buckets[i]; g != NULL; g = g->next) {
            for (GV_MetadataKVEntry *e = g->head; rc == 0 && e != NULL; e = e->key_next) {
                GV_MetadataRevBuild b = { index, e };
                rc = gv_id_bitmap_iterate(e->ids, metadata_rev_add_id, &b);
            }
        }
    }
    if (rc != 0) metadata_rev_drop(index);
}

int metadata_index_remove_vector(GV_MetadataIndex *index, size_t vector_index) {
    if (index == NULL || metadata_index_build_all(index) != 0) {
        return -1;
    }
    if (index->rev == NULL) metadata_rev_build(index);
    if (index->rev != NULL) {
        while (vector_index < index->rev_ids && index->rev_head[vector_index] != 0)
            metadata_index_entry_remove(index, index->rev[index->rev_head[vector_index]].entry, vector_index);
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

/** An end of a range and the nearest cut; cut 0 is the start of the order, with no rows below it. */
typedef struct {
    GV_MetadataPos at, near;
    size_t cut, between;       /**< Records between the two. */
} GV_MetadataEdge;

/** What a range reads: the records between its ends, or the rows between two cuts and the records up to the ends. */
typedef struct {
    const GV_MetadataOrder *o;
    GV_MetadataEdge lo, hi;
    int cuts;
    size_t work;
} GV_MetadataSpan;

/** @brief 1 when @p a comes before @p b. */
static int metadata_pos_less(GV_MetadataPos a, GV_MetadataPos b) {
    return a.block < b.block || (a.block == b.block && a.at < b.at);
}

/** @brief Records between @p a and @p b, taking every block between them as equally full. */
static size_t metadata_records_between(const GV_MetadataOrder *o, GV_MetadataPos a, GV_MetadataPos b) {
    if (metadata_pos_less(b, a)) return metadata_records_between(o, b, a);
    if (a.block == b.block) return b.at - a.at;
    return o->blocks[a.block].n - a.at + (b.block - a.block - 1) * (o->records / o->nblocks) + b.at;
}

/** @brief The end at number @p x, past the records that hold it with @p after. */
static GV_MetadataEdge metadata_edge(const GV_MetadataOrder *o, double x, int after) {
    GV_MetadataEdge e = { .at = metadata_order_bound(o, x, after) };
    while (e.cut < o->ncuts && o->cut[e.cut] <= x) e.cut++;
    if (e.cut > 0) e.near = metadata_order_bound(o, o->cut[e.cut - 1], 0);
    e.between = metadata_records_between(o, e.near, e.at);
    if (e.cut == o->ncuts) return e;
    GV_MetadataPos above = metadata_order_bound(o, o->cut[e.cut], 0);
    size_t between = metadata_records_between(o, e.at, above);
    return between < e.between ? (GV_MetadataEdge){ e.at, above, e.cut + 1, between } : e;
}

/** @brief Find the numeric order of @p key and the part of it in the interval; 1, 0 when there is none, -1 on OOM. */
static int metadata_span_find(const GV_MetadataIndex *index, const char *key, double lo, double hi, int open,
                              GV_MetadataSpan *s) {
    GV_MetadataKeyGroup *g = lo <= hi ? metadata_index_full_group(index, key) : NULL;
    if (g == NULL) return 0;
    GV_MetadataIndex *mut = (GV_MetadataIndex *)(uintptr_t)index;
    pthread_mutex_lock(&mut->mu);
    int rc = metadata_order_ready(g);
    pthread_mutex_unlock(&mut->mu);
    if (rc != 0) return -1;
    const GV_MetadataOrder *o = g->order;
    if (o->nblocks == 0) return 0;
    *s = (GV_MetadataSpan){ .o = o, .lo = metadata_edge(o, lo, open & 1), .hi = metadata_edge(o, hi, !(open & 2)) };
    if (metadata_pos_less(s->hi.at, s->lo.at)) s->hi.at = s->lo.at;
    size_t each = g->rows / o->records, dense = g->rows / 64, words = o->ncuts ? o->below[o->ncuts - 1].words : 0;
    size_t weight = 1 + (each < dense ? each : dense);
    size_t all = metadata_records_between(o, s->lo.at, s->hi.at) * weight;
    size_t ends = (s->lo.between + s->hi.between) * weight + words / 4;
    s->cuts = !(open & 4) && s->lo.cut < s->hi.cut && ends < all && !metadata_pos_less(s->hi.at, s->lo.near);
    s->work = (s->cuts ? ends : all) / MIDX_LISTED + 1;
    return 1;
}

/** @brief Add the rows of the records in [@p from, @p to) to @p out, or remove them; 0 or -1. */
static int metadata_records_apply(const GV_MetadataOrder *o, GV_MetadataPos from, GV_MetadataPos to, int add, int full_only,
                                  GV_IdBits *out) {
    for (; from.block < o->nblocks && from.block <= to.block; from = (GV_MetadataPos){ from.block + 1, 0 }) {
        const GV_MetadataBlock *b = &o->blocks[from.block];
        size_t end = from.block == to.block ? to.at : b->n;
        for (size_t i = from.at; i < end; ++i) {
            const GV_MetadataNum *r = &b->v[i];
            if (full_only && (r->ref & MIDX_PARTIAL)) continue;
            if (add) {
                if (metadata_num_collect(r, out) != 0) return -1;
            } else if (r->ref & MIDX_WHOLE) {
                gv_id_bits_clear(out, metadata_num_entry(r)->ids);
            } else {
                gv_id_bits_remove(out, r->ref & ~MIDX_PARTIAL);
            }
        }
    }
    return 0;
}

/** @brief Correct @p out, which ends (@p add) or starts at the cut of @p e, to do so at @p e itself; 0 or -1. */
static int metadata_edge_apply(const GV_MetadataOrder *o, const GV_MetadataEdge *e, int add, GV_IdBits *out) {
    if (metadata_pos_less(e->near, e->at)) return metadata_records_apply(o, e->near, e->at, add, 0, out);
    return metadata_records_apply(o, e->at, e->near, !add, 0, out);
}

int metadata_index_range(const GV_MetadataIndex *index, const char *key, double lo, double hi, int open,
                         GV_IdBits *out) {
    if (index == NULL || key == NULL || out == NULL) return -1;
    GV_MetadataSpan s;
    int found = metadata_span_find(index, key, lo, hi, open, &s);
    if (found <= 0) return found;
    if (!s.cuts) return metadata_records_apply(s.o, s.lo.at, s.hi.at, 1, open & 4, out);
    GV_IdBits rows = { 0 };
    int rc = gv_id_bits_or_diff(&rows, &s.o->below[s.hi.cut - 1], s.lo.cut ? &s.o->below[s.lo.cut - 1] : NULL);
    if (rc == 0) rc = metadata_edge_apply(s.o, &s.hi, 1, &rows);
    if (rc == 0) rc = metadata_edge_apply(s.o, &s.lo, 0, &rows);
    if (rc == 0 && out->words == 0) {
        *out = rows;
        return 0;
    }
    if (rc == 0) rc = gv_id_bits_or_diff(out, &rows, NULL);
    gv_free(rows.bits);
    return rc;
}

size_t metadata_index_range_values(const GV_MetadataIndex *index, const char *key, double lo, double hi, int open) {
    GV_MetadataSpan s;
    return index && key && metadata_span_find(index, key, lo, hi, open, &s) > 0 ? s.work : 0;
}

size_t metadata_index_nan_values(const GV_MetadataIndex *index, const char *key) {
    const GV_MetadataKeyGroup *g = index && key ? metadata_index_full_group(index, key) : NULL;
    return g ? g->nans : 0;
}

size_t metadata_index_present_values(const GV_MetadataIndex *index, const char *key) {
    const GV_MetadataKeyGroup *g = index && key ? metadata_index_full_group(index, key) : NULL;
    if (g == NULL) return 0;
    GV_MetadataIndex *mut = (GV_MetadataIndex *)(uintptr_t)index;
    pthread_mutex_lock(&mut->mu);
    size_t n = g->present ? g->present->words / 64 + 1 : g->count;
    pthread_mutex_unlock(&mut->mu);
    return n;
}

const GV_IdBits *metadata_index_present(const GV_MetadataIndex *index, const char *key) {
    static const GV_IdBits none = { 0 };
    GV_MetadataKeyGroup *g = index && key ? metadata_index_full_group(index, key) : NULL;
    if (g == NULL) return &none;
    GV_MetadataIndex *mut = (GV_MetadataIndex *)(uintptr_t)index;
    pthread_mutex_lock(&mut->mu);
    metadata_present_ready(g);
    const GV_IdBits *present = g->present;
    pthread_mutex_unlock(&mut->mu);
    return present;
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
    const GV_MetadataKVEntry *e = metadata_num_entry(n);
    return e ? gv_id_bitmap_iterate(e->ids, metadata_pick_id, p) : metadata_pick_id(n->ref & ~MIDX_PARTIAL, p);
}

int metadata_index_extreme(const GV_MetadataIndex *index, const char *key, int greatest, size_t k, const GV_IdBitmap *in,
                           size_t budget, GV_IdBits *out, size_t *rows) {
    if (index == NULL || key == NULL || out == NULL || k == 0) return -1;
    GV_MetadataSpan s;
    int found = metadata_span_find(index, key, -INFINITY, INFINITY, 0, &s);
    if (found <= 0) return found;
    const GV_MetadataKeyGroup *g = metadata_index_full_group(index, key);
    if (g->unordered > 0) return 0;
    *rows = g->rows;
    GV_MetadataPick p = { in, out, 0 };
    double last = NAN;
    for (size_t i = 0; i < s.o->nblocks; ++i) {
        const GV_MetadataBlock *b = &s.o->blocks[greatest ? s.o->nblocks - 1 - i : i];
        for (size_t j = 0; j < b->n; ++j) {
            const GV_MetadataNum *n = &b->v[greatest ? b->n - 1 - j : j];
            if (n->num != last) {
                if (p.n >= k) return 1;
                if (budget-- == 0) return 0;
                last = n->num;
            }
            if (metadata_pick_num(n, &p) != 0) return -1;
        }
    }
    return p.n >= k;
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
