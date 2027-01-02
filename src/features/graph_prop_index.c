#include "features/graph_db_internal.h"
#include "core/memory.h"
#include "core/utils.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define INITIAL_CAPACITY 64
#define LOAD_FACTOR_NUM  7
#define LOAD_FACTOR_DEN 10
#define ORD_ITEMS 256        /**< values per block of an order */
#define ORD_SCAN_SHARE 16    /**< a range of more than this part of the table is read from the table */

typedef struct {
    char         *key;
    GV_PropValue  value;
    uint64_t     *node_ids;
    size_t        node_count;
    size_t        node_cap;
    GV_GdbIdSlots *node_at;
    uint64_t     *edge_ids;
    size_t        edge_count;
    size_t        edge_cap;
    GV_GdbIdSlots *edge_at;
    uint32_t      hash;
    int           occupied;
} PropEntry;

/** A value of an order; its heap members belong to the entry. num sorts like the value as far as it goes. */
typedef struct {
    GV_PropValue v;
    double       num;
    uint32_t     hash;
    uint32_t     number : 1, ids : 31;
} OrdItem;

/** Values in ascending order, never empty; cls and num are those of the first. */
typedef struct {
    OrdItem *it;
    size_t   ids;
    double   num;
    uint32_t n, cls;
} OrdBlock;

/** The values that hold ids under one key. */
typedef struct {
    char     *key;
    OrdBlock *b;
    size_t    n, cap;
} PropOrder;

typedef struct { size_t b, i; } OrdPos;
typedef enum { ORD_BELOW, ORD_UPTO, ORD_EXACT } OrdHow;

struct GV_GraphPropIndex {
    PropEntry *entries;
    size_t     capacity;
    size_t     count;
    PropOrder *orders;
    size_t     n_orders, cap_orders;
    int        lost;             /**< the orders missed a change and are gone for good */
    GV_PropNumberFn number;
};

static uint32_t hash_prop_value(GV_PropValue v)
{
    union {
        int64_t  i;
        double   f;
        int      b;
        uint64_t u;
    } conv = {0};

    switch (v.type) {
    case GV_PROP_NULL:
        return 0;
    case GV_PROP_STRING:
        return v.as.s ? gv_fnv1a(v.as.s, strlen(v.as.s)) : 0;
    case GV_PROP_INT64:
        conv.i = v.as.i;
        return gv_fnv1a(&conv.u, sizeof(conv.u));
    case GV_PROP_FLOAT64:
        conv.f = v.as.f == 0.0 ? 0.0 : v.as.f;
        return gv_fnv1a(&conv.u, sizeof(conv.u));
    case GV_PROP_BOOL:
        conv.b = v.as.b;
        return gv_fnv1a(&conv.u, sizeof(conv.u));
    case GV_PROP_BLOB:
        return v.as.blob.data && v.as.blob.len > 0
                   ? gv_fnv1a(v.as.blob.data, v.as.blob.len)
                   : 0;
    default:
        return 0;
    }
}

static uint32_t compute_hash(const char *key, GV_PropValue value)
{
    uint32_t h = gv_fnv1a(key, strlen(key));
    h ^= hash_prop_value(value) * 0x01000193u;
    return h;
}

static uint32_t ord_class(const OrdItem *it)
{
    return (uint32_t)it->v.type * 2 + it->number;
}

static OrdItem ord_item(const GV_GraphPropIndex *idx, GV_PropValue v, uint32_t hash)
{
    OrdItem it = {.v = v, .hash = hash};
    if (v.type == GV_PROP_INT64) it.num = (double)v.as.i;
    else if (v.type == GV_PROP_FLOAT64) it.num = isnan(v.as.f) ? INFINITY : v.as.f;
    else if (v.type == GV_PROP_BOOL) it.num = v.as.b;
    else if (v.type == GV_PROP_STRING && v.as.s) {
        const unsigned char *s = (const unsigned char *)v.as.s;
        it.number = idx->number && idx->number(v.as.s, &it.num);
        if (!it.number) it.num = 0;
        for (int i = 0; !it.number && i < 6; i++) it.num = it.num * 256 + (*s ? *s++ : 0);
    }
    return it;
}

/** @brief Order of two values; numbers held as text compare as numbers. */
static int ord_value_cmp(const OrdItem *a, const OrdItem *b)
{
    uint32_t x = ord_class(a), y = ord_class(b);
    if (x != y) return x < y ? -1 : 1;
    if (a->num != b->num) return a->num < b->num ? -1 : 1;
    return a->number ? 0 : gv_prop_compare(a->v, b->v);
}

/** @brief Whether @p a sorts before @p x: by value, by value or equal to it, or by everything that tells two entries apart. */
static int ord_before(const OrdItem *a, const OrdItem *x, OrdHow how)
{
    int c = ord_value_cmp(a, x);
    if (how == ORD_UPTO) return c <= 0;
    if (c == 0 && how == ORD_EXACT) c = gv_prop_compare(a->v, x->v);
    if (c == 0 && how == ORD_EXACT) return a->hash < x->hash;
    return c < 0;
}

/** @brief First value of @p o that does not sort before @p x. */
static OrdPos ord_find(const PropOrder *o, const OrdItem *x, OrdHow how)
{
    uint32_t cls = ord_class(x);
    size_t lo = 0, hi = o->n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        const OrdBlock *b = &o->b[mid];
        int before = b->cls != cls ? b->cls < cls : b->num != x->num ? b->num < x->num : ord_before(&b->it[0], x, how);
        if (before) lo = mid + 1;
        else hi = mid;
    }
    if (lo == 0) return (OrdPos){0, 0};
    const OrdBlock *b = &o->b[lo - 1];
    size_t from = 1, to = b->n;
    while (from < to) {
        size_t mid = from + (to - from) / 2;
        if (ord_before(&b->it[mid], x, how)) from = mid + 1;
        else to = mid;
    }
    return from == b->n ? (OrdPos){lo, 0} : (OrdPos){lo - 1, from};
}

static void ord_first(OrdBlock *b)
{
    b->num = b->it[0].num;
    b->cls = ord_class(&b->it[0]);
}

/** @brief Drop all orders: ranges are read from the table from now on. */
static void ord_lose(GV_GraphPropIndex *idx)
{
    for (size_t i = 0; i < idx->n_orders; i++) {
        for (size_t b = 0; b < idx->orders[i].n; b++) gv_free(idx->orders[i].b[b].it);
        gv_free(idx->orders[i].b);
        gv_free(idx->orders[i].key);
    }
    gv_free(idx->orders);
    idx->orders = NULL;
    idx->n_orders = idx->cap_orders = 0;
    idx->lost = 1;
}

/** @brief Make room for block @p at; 0 or -1. */
static int ord_block_add(PropOrder *o, size_t at)
{
    OrdItem *it = (OrdItem *)gv_alloc(ORD_ITEMS * sizeof(OrdItem));
    if (!it || gv_array_reserve(&o->b, sizeof(*o->b), o->n, &o->cap) != 0) {
        gv_free(it);
        return -1;
    }
    memmove(&o->b[at + 1], &o->b[at], (o->n - at) * sizeof(*o->b));
    o->b[at] = (OrdBlock){.it = it};
    o->n++;
    return 0;
}

/** @brief Put @p x at @p p, where ord_find() says it belongs; 0 or -1. */
static int ord_insert(PropOrder *o, OrdPos p, const OrdItem *x)
{
    if (o->n == 0 && ord_block_add(o, 0) != 0) return -1;
    if (p.i == 0 && p.b > 0) p = (OrdPos){p.b - 1, o->b[p.b - 1].n};
    if (o->b[p.b].n == ORD_ITEMS) {
        size_t keep = p.b + 1 == o->n && p.i == ORD_ITEMS ? ORD_ITEMS : ORD_ITEMS / 2;
        if (ord_block_add(o, p.b + 1) != 0) return -1;
        OrdBlock *b = &o->b[p.b], *next = b + 1;
        next->n = ORD_ITEMS - (uint32_t)keep;
        memcpy(next->it, b->it + keep, next->n * sizeof(*b->it));
        for (uint32_t i = 0; i < next->n; i++) next->ids += next->it[i].ids;
        b->n = (uint32_t)keep;
        b->ids -= next->ids;
        if (next->n) ord_first(next);
        if (p.i > keep || keep == ORD_ITEMS) p = (OrdPos){p.b + 1, p.i - keep};
    }
    OrdBlock *b = &o->b[p.b];
    memmove(&b->it[p.i + 1], &b->it[p.i], (b->n - p.i) * sizeof(*b->it));
    b->it[p.i] = *x;
    b->ids += x->ids;
    b->n++;
    ord_first(b);
    return 0;
}

static void ord_remove(PropOrder *o, OrdPos p)
{
    OrdBlock *b = &o->b[p.b];
    memmove(&b->it[p.i], &b->it[p.i + 1], (b->n - p.i - 1) * sizeof(*b->it));
    b->n--;
    size_t gone = b->n == 0 ? p.b : o->n;
    if (b->n) ord_first(b);
    for (size_t l = p.b ? p.b - 1 : 0; l <= p.b && l + 1 < o->n && gone == o->n; l++) {
        OrdBlock *x = &o->b[l], *y = x + 1;
        if (x->n + y->n > ORD_ITEMS / 2) continue;
        memcpy(x->it + x->n, y->it, y->n * sizeof(*y->it));
        x->n += y->n;
        x->ids += y->ids;
        gone = l + 1;
    }
    if (gone == o->n) return;
    gv_free(o->b[gone].it);
    memmove(&o->b[gone], &o->b[gone + 1], (o->n - gone - 1) * sizeof(*o->b));
    o->n--;
}

static PropOrder *ord_of(const GV_GraphPropIndex *idx, const char *key)
{
    for (size_t i = 0; i < idx->n_orders; i++)
        if (strcmp(idx->orders[i].key, key) == 0) return &idx->orders[i];
    return NULL;
}

/** @brief Note that @p delta ids were added to, or with a negative number taken from, the entry @p e. */
static void ord_change(GV_GraphPropIndex *idx, const PropEntry *e, long delta)
{
    if (idx->lost || delta == 0) return;
    PropOrder *o = ord_of(idx, e->key);
    if (!o) {
        char *key = gv_dup_cstr(e->key);
        if (!key || gv_array_reserve(&idx->orders, sizeof(*o), idx->n_orders, &idx->cap_orders) != 0) {
            gv_free(key);
            ord_lose(idx);
            return;
        }
        o = &idx->orders[idx->n_orders++];
        *o = (PropOrder){.key = key};
    }
    OrdItem x = ord_item(idx, e->value, e->hash);
    OrdPos p = ord_find(o, &x, ORD_EXACT);
    OrdItem *at = p.b < o->n ? &o->b[p.b].it[p.i] : NULL;
    if (at && !ord_before(&x, at, ORD_EXACT)) {
        at->ids = (uint32_t)(at->ids + delta) & 0x7FFFFFFFu;
        o->b[p.b].ids += (size_t)delta;
        if (at->ids == 0) ord_remove(o, p);
        return;
    }
    x.ids = (uint32_t)delta & 0x7FFFFFFFu;
    if (delta < 0 || ord_insert(o, p, &x) != 0) ord_lose(idx);
}

/** @brief Ends of the range [@p min, @p max] of @p o, a null bound being open. */
static void ord_range(const GV_GraphPropIndex *idx, const PropOrder *o, GV_PropValue min, GV_PropValue max, OrdPos *from, OrdPos *to)
{
    OrdItem lo = ord_item(idx, min, 0), hi = ord_item(idx, max, 0);
    *from = min.type == GV_PROP_NULL ? (OrdPos){0, 0} : ord_find(o, &lo, ORD_BELOW);
    *to = max.type == GV_PROP_NULL ? (OrdPos){o->n, 0} : ord_find(o, &hi, ORD_UPTO);
}

static int ord_reached(OrdPos p, OrdPos end)
{
    return p.b > end.b || (p.b == end.b && p.i >= end.i);
}

static OrdPos ord_next(const PropOrder *o, OrdPos p)
{
    return p.i + 1 < o->b[p.b].n ? (OrdPos){p.b, p.i + 1} : (OrdPos){p.b + 1, 0};
}

static void prop_entry_free(PropEntry *e)
{
    if (!e) return;
    gv_free(e->key);
    e->key = NULL;
    gv_prop_free(&e->value);
    gv_free(e->node_ids);
    e->node_ids = NULL;
    e->node_count = 0;
    e->node_cap = 0;
    gdb_ids_slots_free(&e->node_at);
    gv_free(e->edge_ids);
    e->edge_ids = NULL;
    e->edge_count = 0;
    e->edge_cap = 0;
    gdb_ids_slots_free(&e->edge_at);
    e->hash = 0;
    e->occupied = 0;
}

static void grow(GV_GraphPropIndex *idx)
{
    size_t old_cap = idx->capacity;
    size_t old_count = idx->count;
    PropEntry *old = idx->entries;

    idx->capacity = old_cap == 0 ? INITIAL_CAPACITY : old_cap * 2;
    idx->entries = (PropEntry *)gv_calloc(idx->capacity, sizeof(PropEntry));
    idx->count = 0;

    if (!idx->entries) {
        idx->entries = old;
        idx->capacity = old_cap;
        idx->count = old_count;
        return;
    }

    for (size_t i = 0; i < old_cap; i++) {
        if (old[i].occupied) {
            size_t pos = old[i].hash % idx->capacity;
            while (idx->entries[pos].occupied) {
                pos = (pos + 1) % idx->capacity;
            }
            idx->entries[pos] = old[i];
            idx->count++;
            memset(&old[i], 0, sizeof(PropEntry));
        }
    }
    gv_free(old);
}

/** @brief Entry of @p key and @p value, or the free slot where it belongs; NULL when the table is full. */
static PropEntry *find_slot(const GV_GraphPropIndex *idx, uint32_t hash,
                            const char *key, GV_PropValue value)
{
    if (idx->capacity == 0) return NULL;
    size_t pos = hash % idx->capacity;
    for (size_t i = 0; i < idx->capacity; i++) {
        PropEntry *e = &idx->entries[pos];
        if (!e->occupied) return e;
        if (e->hash == hash && strcmp(e->key, key) == 0 &&
            gv_prop_compare(e->value, value) == 0) {
            return e;
        }
        pos = (pos + 1) % idx->capacity;
    }
    return NULL;
}

static PropEntry *find_existing(const GV_GraphPropIndex *idx, uint32_t hash,
                                const char *key, GV_PropValue value)
{
    PropEntry *e = find_slot(idx, hash, key, value);
    return e && e->occupied ? e : NULL;
}

GV_GraphPropIndex *graph_prop_index_create(void)
{
    GV_GraphPropIndex *idx = (GV_GraphPropIndex *)gv_calloc(1, sizeof(GV_GraphPropIndex));
    return idx;
}

void graph_prop_index_destroy(GV_GraphPropIndex *idx)
{
    if (!idx) return;
    if (idx->entries) {
        for (size_t i = 0; i < idx->capacity; i++) {
            if (idx->entries[i].occupied) {
                prop_entry_free(&idx->entries[i]);
            }
        }
        gv_free(idx->entries);
    }
    ord_lose(idx);
    gv_free(idx);
}

/** @brief Entry that holds the new id, or NULL. */
static PropEntry *add_id(GV_GraphPropIndex *idx, const char *key, GV_PropValue value,
                         uint64_t id, int is_edge)
{
    if (idx->capacity == 0 ||
        idx->count >= idx->capacity * LOAD_FACTOR_NUM / LOAD_FACTOR_DEN) {
        grow(idx);
    }

    uint32_t h = compute_hash(key, value);
    PropEntry *e = find_slot(idx, h, key, value);

    if (!e) return NULL;

    if (!e->occupied) {
        e->key = gv_strdup(key);
        if (!e->key) return NULL;
        e->value = gv_prop_clone(value);
        if (gv_prop_compare(e->value, value) != 0) {
            prop_entry_free(e);
            return NULL;
        }
        e->hash = h;
        e->occupied = 1;
        idx->count++;
    }

    uint64_t **ids = is_edge ? &e->edge_ids : &e->node_ids;
    size_t *count = is_edge ? &e->edge_count : &e->node_count;
    if (gv_array_reserve(ids, sizeof(**ids), *count, is_edge ? &e->edge_cap : &e->node_cap) != 0) return NULL;
    gdb_ids_added(is_edge ? e->edge_at : e->node_at, id, *count);
    (*ids)[(*count)++] = id;
    return e;
}

static int add_entry(GV_GraphPropIndex *idx, const char *key, GV_PropValue value,
                     uint64_t id, int is_edge)
{
    if (!idx || !key) return -1;
    const PropEntry *e = add_id(idx, key, value, id, is_edge);
    if (e) ord_change(idx, e, 1);
    else ord_lose(idx);
    return e ? 0 : -1;
}

int graph_prop_index_add_node(GV_GraphPropIndex *idx, const char *key,
                              GV_PropValue value, uint64_t node_id)
{
    return add_entry(idx, key, value, node_id, 0);
}

int graph_prop_index_add_edge(GV_GraphPropIndex *idx, const char *key,
                              GV_PropValue value, uint64_t edge_id)
{
    return add_entry(idx, key, value, edge_id, 1);
}

static int remove_entry(GV_GraphPropIndex *idx, const char *key, GV_PropValue value,
                        uint64_t id, int is_edge)
{
    if (!idx || !key || idx->capacity == 0) return -1;

    uint32_t h = compute_hash(key, value);
    PropEntry *e = find_existing(idx, h, key, value);
    if (!e) return -1;

    int rc = is_edge ? gdb_ids_remove(e->edge_ids, &e->edge_count, &e->edge_at, id)
                     : gdb_ids_remove(e->node_ids, &e->node_count, &e->node_at, id);
    if (rc != 0) return rc;
    ord_change(idx, e, -1);

    if (e->node_count == 0 && e->edge_count == 0) {
        size_t cap = idx->capacity;
        size_t hole = (size_t)(e - idx->entries);
        prop_entry_free(e);
        idx->count--;
        for (size_t j = (hole + 1) % cap; idx->entries[j].occupied; j = (j + 1) % cap) {
            size_t home = idx->entries[j].hash % cap;
            if ((j + cap - home) % cap >= (j + cap - hole) % cap) {
                idx->entries[hole] = idx->entries[j];
                memset(&idx->entries[j], 0, sizeof(PropEntry));
                hole = j;
            }
        }
    }
    return 0;
}

int graph_prop_index_remove_node(GV_GraphPropIndex *idx, const char *key,
                                 GV_PropValue value, uint64_t node_id)
{
    return remove_entry(idx, key, value, node_id, 0);
}

int graph_prop_index_remove_edge(GV_GraphPropIndex *idx, const char *key,
                                 GV_PropValue value, uint64_t edge_id)
{
    return remove_entry(idx, key, value, edge_id, 1);
}

static int find_entries(const GV_GraphPropIndex *idx, const char *key,
                        GV_PropValue value, uint64_t *out_ids, size_t max_count,
                        int is_edge)
{
    if (!idx || !key || idx->capacity == 0) return 0;

    uint32_t h = compute_hash(key, value);
    PropEntry *e = find_existing(idx, h, key, value);
    if (!e) return 0;

    size_t count = is_edge ? e->edge_count : e->node_count;
    const uint64_t *src = is_edge ? e->edge_ids : e->node_ids;
    size_t n = count < max_count ? count : max_count;
    if (out_ids) {
        for (size_t i = 0; i < n; i++) out_ids[i] = src[i];
    }
    return (int)n;
}

int graph_prop_index_find_exact(const GV_GraphPropIndex *idx, const char *key,
                                GV_PropValue value, uint64_t *out_ids,
                                size_t max_count)
{
    return find_entries(idx, key, value, out_ids, max_count, 0);
}

int graph_prop_index_find_edges_exact(const GV_GraphPropIndex *idx, const char *key,
                                      GV_PropValue value, uint64_t *out_ids,
                                      size_t max_count)
{
    return find_entries(idx, key, value, out_ids, max_count, 1);
}

typedef struct {
    GV_PropValue value;
    uint64_t     id;
} RangeEntry;

static int range_entry_cmp(const void *a, const void *b)
{
    const RangeEntry *ra = (const RangeEntry *)a;
    const RangeEntry *rb = (const RangeEntry *)b;
    return gv_prop_compare(ra->value, rb->value);
}

static int entry_place_cmp(const void *a, const void *b)
{
    uintptr_t x = (uintptr_t)*(PropEntry *const *)a, y = (uintptr_t)*(PropEntry *const *)b;
    return (x > y) - (x < y);
}

/** @brief Entry of the value at @p p. */
static PropEntry *ord_entry(const GV_GraphPropIndex *idx, const PropOrder *o, OrdPos p)
{
    const OrdItem *it = &o->b[p.b].it[p.i];
    return find_existing(idx, it->hash, o->key, it->v);
}

/**
 * @brief Entries of a range in the order they have in the table, for the caller to free, when they are few; else NULL.
 * With ids that differ and no more of them than asked for, those go to @p out_ids right away and *@p done is how many.
 */
static PropEntry **range_entries(const GV_GraphPropIndex *idx, const char *key, GV_PropValue min_val, GV_PropValue max_val,
                                 uint64_t *out_ids, size_t max_count, int is_edge, size_t *n, int *done)
{
    const PropOrder *o = idx->lost ? NULL : ord_of(idx, key);
    OrdPos from, to, p;
    size_t got = 0;
    *done = idx->lost ? -1 : 0;
    *n = 0;
    if (!o || max_count == 0) return NULL;
    ord_range(idx, o, min_val, max_val, &from, &to);
    for (p = from; !ord_reached(p, to) && got < max_count; p = ord_next(o, p)) {
        const PropEntry *e = ord_entry(idx, o, p);
        size_t count = !e ? 0 : is_edge ? e->edge_count : e->node_count;
        OrdPos q = ord_next(o, p);
        if (count == 0) continue;
        if (count > 1 || (!ord_reached(q, to) && ord_value_cmp(&o->b[p.b].it[p.i], &o->b[q.b].it[q.i]) == 0)) break;
        if (out_ids) out_ids[got] = is_edge ? e->edge_ids[0] : e->node_ids[0];
        got++;
    }
    *done = (int)got;
    if (ord_reached(p, to) || got == max_count) return NULL;
    *done = -1;
    size_t most = idx->capacity / ORD_SCAN_SHARE;
    for (p = from; !ord_reached(p, to) && *n <= most; p = ord_next(o, p)) ++*n;
    PropEntry **list = *n <= most ? (PropEntry **)gv_alloc(*n * sizeof(*list)) : NULL;
    if (!list) return NULL;
    *n = 0;
    for (p = from; !ord_reached(p, to); p = ord_next(o, p))
        if ((list[*n] = ord_entry(idx, o, p)) != NULL) ++*n;
    qsort(list, *n, sizeof(*list), entry_place_cmp);
    return list;
}

static int find_range_impl(const GV_GraphPropIndex *idx, const char *key,
                           GV_PropValue min_val, GV_PropValue max_val,
                           uint64_t *out_ids, size_t max_count, int is_edge)
{
    if (!idx || !key || idx->capacity == 0) return 0;

    int has_min = (min_val.type != GV_PROP_NULL);
    int has_max = (max_val.type != GV_PROP_NULL);
    if (!has_min && !has_max) return 0;

    size_t few;
    int done;
    PropEntry **list = range_entries(idx, key, min_val, max_val, out_ids, max_count, is_edge, &few, &done);
    if (done >= 0) return done;

    size_t collect_cap = 64;
    RangeEntry *collected = (RangeEntry *)gv_alloc(collect_cap * sizeof(RangeEntry));
    if (!collected) { gv_free(list); return 0; }
    size_t collected_count = 0;

    for (size_t i = 0; i < (list ? few : idx->capacity); i++) {
        const PropEntry *e = list ? list[i] : &idx->entries[i];
        if (!e->occupied) continue;
        if (strcmp(e->key, key) != 0) continue;

        int in_range = 1;
        if (has_min && gv_prop_compare(e->value, min_val) < 0) in_range = 0;
        if (has_max && gv_prop_compare(e->value, max_val) > 0) in_range = 0;
        if (!in_range) continue;

        uint64_t *ids = is_edge ? e->edge_ids : e->node_ids;
        size_t count = is_edge ? e->edge_count : e->node_count;

        if (collected_count + count > collect_cap) {
            collect_cap = (collected_count + count) * 2;
            RangeEntry *tmp = (RangeEntry *)gv_realloc(
                collected, collect_cap * sizeof(RangeEntry));
            if (!tmp) { gv_free(collected); gv_free(list); return 0; }
            collected = tmp;
        }

        for (size_t j = 0; j < count; j++) {
            collected[collected_count].value = e->value;
            collected[collected_count].id = ids[j];
            collected_count++;
        }
    }

    gv_free(list);
    qsort(collected, collected_count, sizeof(RangeEntry), range_entry_cmp);

    size_t n = collected_count < max_count ? collected_count : max_count;
    if (out_ids) {
        for (size_t i = 0; i < n; i++) out_ids[i] = collected[i].id;
    }

    gv_free(collected);
    return (int)n;
}

int graph_prop_index_find_range(const GV_GraphPropIndex *idx, const char *key,
                                GV_PropValue min_val, GV_PropValue max_val,
                                uint64_t *out_ids, size_t max_count)
{
    return find_range_impl(idx, key, min_val, max_val, out_ids, max_count, 0);
}

int graph_prop_index_find_edges_range(const GV_GraphPropIndex *idx, const char *key,
                                      GV_PropValue min_val, GV_PropValue max_val,
                                      uint64_t *out_ids, size_t max_count)
{
    return find_range_impl(idx, key, min_val, max_val, out_ids, max_count, 1);
}

void graph_prop_index_order_numbers(GV_GraphPropIndex *idx, GV_PropNumberFn number)
{
    if (idx && idx->count == 0) idx->number = number;
}

long graph_prop_index_range_nodes(const GV_GraphPropIndex *idx, const char *key, GV_PropValue min, GV_PropValue max,
                                  uint64_t *out_ids, size_t max_count)
{
    if (!idx || !key || idx->lost) return -1;
    const PropOrder *o = ord_of(idx, key);
    OrdPos p, to;
    size_t n = 0;
    if (!o) return 0;
    ord_range(idx, o, min, max, &p, &to);
    while (!ord_reached(p, to) && n <= max_count) {
        const OrdBlock *b = &o->b[p.b];
        if (!out_ids) {
            int whole = p.i == 0 && p.b < to.b;
            n += whole ? b->ids : b->it[p.i].ids;
            p = whole ? (OrdPos){p.b + 1, 0} : ord_next(o, p);
            continue;
        }
        const PropEntry *e = ord_entry(idx, o, p);
        for (size_t i = 0; e && i < e->node_count; i++, n++) if (n < max_count) out_ids[n] = e->node_ids[i];
        p = ord_next(o, p);
    }
    return (long)n;
}

static size_t count_ids(const GV_GraphPropIndex *idx, int is_edge)
{
    size_t total = 0;
    for (size_t i = 0; idx && i < idx->capacity; i++) {
        const PropEntry *e = &idx->entries[i];
        if (e->occupied) total += is_edge ? e->edge_count : e->node_count;
    }
    return total;
}

size_t graph_prop_index_node_count(const GV_GraphPropIndex *idx)
{
    return count_ids(idx, 0);
}

size_t graph_prop_index_edge_count(const GV_GraphPropIndex *idx)
{
    return count_ids(idx, 1);
}

static int write_prop_value(FILE *out, GV_PropValue v)
{
    int t = (int)v.type;
    if (fwrite(&t, sizeof(t), 1, out) != 1) return -1;
    switch (v.type) {
    case GV_PROP_NULL:
        break;
    case GV_PROP_INT64:
        if (fwrite(&v.as.i, sizeof(v.as.i), 1, out) != 1) return -1;
        break;
    case GV_PROP_FLOAT64:
        if (fwrite(&v.as.f, sizeof(v.as.f), 1, out) != 1) return -1;
        break;
    case GV_PROP_BOOL:
        if (fwrite(&v.as.b, sizeof(v.as.b), 1, out) != 1) return -1;
        break;
    case GV_PROP_STRING: {
        uint32_t len = v.as.s ? (uint32_t)strlen(v.as.s) : 0;
        if (fwrite(&len, sizeof(len), 1, out) != 1) return -1;
        if (len > 0 && fwrite(v.as.s, 1, len, out) != len) return -1;
        break;
    }
    case GV_PROP_BLOB: {
        uint32_t len = (uint32_t)v.as.blob.len;
        if (fwrite(&len, sizeof(len), 1, out) != 1) return -1;
        if (len > 0 && fwrite(v.as.blob.data, 1, len, out) != len) return -1;
        break;
    }
    }
    return 0;
}

/** @brief Read @p len payload bytes, bounded by what is left in the file; NULL on failure. */
static uint8_t *read_payload(FILE *in, uint32_t len, int nul)
{
    long left = gdb_file_left(in);
    if (left < 0 || (uint64_t)len > (uint64_t)left) return NULL;
    uint8_t *buf = (uint8_t *)gv_alloc((size_t)len + (nul ? 1 : 0));
    if (!buf) return NULL;
    if (len > 0 && fread(buf, 1, len, in) != len) {
        gv_free(buf);
        return NULL;
    }
    if (nul) buf[len] = '\0';
    return buf;
}

static int read_prop_value(FILE *in, GV_PropValue *v)
{
    int t;
    memset(v, 0, sizeof(*v));
    if (fread(&t, sizeof(t), 1, in) != 1) return -1;
    switch (t) {
    case GV_PROP_NULL:
        break;
    case GV_PROP_INT64:
        if (fread(&v->as.i, sizeof(v->as.i), 1, in) != 1) return -1;
        break;
    case GV_PROP_FLOAT64:
        if (fread(&v->as.f, sizeof(v->as.f), 1, in) != 1) return -1;
        break;
    case GV_PROP_BOOL:
        if (fread(&v->as.b, sizeof(v->as.b), 1, in) != 1) return -1;
        break;
    case GV_PROP_STRING: {
        uint32_t len;
        if (fread(&len, sizeof(len), 1, in) != 1) return -1;
        v->as.s = (char *)read_payload(in, len, 1);
        if (!v->as.s) return -1;
        break;
    }
    case GV_PROP_BLOB: {
        uint32_t len;
        if (fread(&len, sizeof(len), 1, in) != 1) return -1;
        if (len > 0) {
            v->as.blob.data = read_payload(in, len, 0);
            if (!v->as.blob.data) return -1;
        }
        v->as.blob.len = len;
        break;
    }
    default:
        return -1;
    }
    v->type = (GV_PropType)t;
    return 0;
}

int graph_prop_index_save(const GV_GraphPropIndex *idx, FILE *out)
{
    if (!idx || !out) return -1;

    uint64_t cap = idx->capacity;
    uint64_t cnt = idx->count;
    if (fwrite(&cap, sizeof(cap), 1, out) != 1) return -1;
    if (fwrite(&cnt, sizeof(cnt), 1, out) != 1) return -1;

    for (size_t i = 0; i < idx->capacity; i++) {
        const PropEntry *e = &idx->entries[i];
        int occ = e->occupied;
        if (fwrite(&occ, sizeof(occ), 1, out) != 1) return -1;
        if (!occ) continue;

        if (fwrite(&e->hash, sizeof(e->hash), 1, out) != 1) return -1;

        if (write_prop_value(out, e->value) != 0) return -1;

        uint64_t nc = e->node_count;
        uint64_t ec = e->edge_count;
        if (fwrite(&nc, sizeof(nc), 1, out) != 1) return -1;
        if (nc > 0 && fwrite(e->node_ids, sizeof(uint64_t), nc, out) != nc) return -1;
        if (fwrite(&ec, sizeof(ec), 1, out) != 1) return -1;
        if (ec > 0 && fwrite(e->edge_ids, sizeof(uint64_t), ec, out) != ec) return -1;

        uint32_t klen = e->key ? (uint32_t)strlen(e->key) : 0;
        if (fwrite(&klen, sizeof(klen), 1, out) != 1) return -1;
        if (klen > 0 && fwrite(e->key, 1, klen, out) != klen) return -1;
    }
    return 0;
}

/** @brief Read a u64 count followed by that many ids, bounded by the remaining file size. */
static int read_ids(FILE *in, uint64_t **ids, size_t *count, size_t *cap)
{
    uint64_t n;
    if (fread(&n, sizeof(n), 1, in) != 1) return -1;
    if (n == 0) return 0;
    long left = gdb_file_left(in);
    if (left < 0 || n > (uint64_t)left / sizeof(uint64_t)) return -1;
    *ids = (uint64_t *)gv_alloc((size_t)n * sizeof(uint64_t));
    if (!*ids) return -1;
    *count = (size_t)n;
    *cap = (size_t)n;
    return fread(*ids, sizeof(uint64_t), (size_t)n, in) == (size_t)n ? 0 : -1;
}

int graph_prop_index_load(GV_GraphPropIndex **out, FILE *in)
{
    if (!out || !in) return -1;

    GV_GraphPropIndex *idx = graph_prop_index_create();
    if (!idx) return -1;
    PropEntry tmp;
    memset(&tmp, 0, sizeof(tmp));

    uint64_t cap, cnt;
    if (fread(&cap, sizeof(cap), 1, in) != 1) goto fail;
    if (fread(&cnt, sizeof(cnt), 1, in) != 1) goto fail;
    long left = gdb_file_left(in);
    if (left < 0 || cap > (uint64_t)left / sizeof(int) || cnt > cap ||
        (cnt > 0 && cap == 0))
        goto fail;

    if (cap > 0) {
        idx->entries = (PropEntry *)gv_calloc((size_t)cap, sizeof(PropEntry));
        if (!idx->entries) goto fail;
        idx->capacity = (size_t)cap;
    }

    for (uint64_t i = 0; i < cap; i++) {
        int occ;
        if (fread(&occ, sizeof(occ), 1, in) != 1) goto fail;
        if (!occ) continue;
        if (idx->count >= cnt) goto fail;

        uint32_t stored_hash, klen;
        if (fread(&stored_hash, sizeof(stored_hash), 1, in) != 1) goto fail;
        if (read_prop_value(in, &tmp.value) != 0) goto fail;
        if (read_ids(in, &tmp.node_ids, &tmp.node_count, &tmp.node_cap) != 0) goto fail;
        if (read_ids(in, &tmp.edge_ids, &tmp.edge_count, &tmp.edge_cap) != 0) goto fail;
        if (fread(&klen, sizeof(klen), 1, in) != 1) goto fail;
        tmp.key = (char *)read_payload(in, klen, 1);
        if (!tmp.key) goto fail;

        tmp.hash = compute_hash(tmp.key, tmp.value);
        tmp.occupied = 1;
        size_t pos = tmp.hash % idx->capacity;
        while (idx->entries[pos].occupied) {
            PropEntry *e = &idx->entries[pos];
            if (e->hash == tmp.hash && strcmp(e->key, tmp.key) == 0 &&
                gv_prop_compare(e->value, tmp.value) == 0)
                goto fail;
            pos = (pos + 1) % idx->capacity;
        }
        idx->entries[pos] = tmp;
        ord_change(idx, &tmp, (long)(tmp.node_count + tmp.edge_count));
        memset(&tmp, 0, sizeof(tmp));
        idx->count++;
    }

    *out = idx;
    return 0;

fail:
    prop_entry_free(&tmp);
    graph_prop_index_destroy(idx);
    return -1;
}
