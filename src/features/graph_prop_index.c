#include "features/graph_db_internal.h"
#include "core/id_map.h"
#include "core/memory.h"
#include "core/utils.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define INITIAL_CAPACITY 64
#define LOAD_FACTOR_NUM  7
#define LOAD_FACTOR_DEN 10

typedef struct {
    char         *key;
    GV_PropValue  value;
    uint64_t     *node_ids;
    size_t        node_count;
    size_t        node_cap;
    GV_IdMap      node_at;
    uint64_t     *edge_ids;
    size_t        edge_count;
    size_t        edge_cap;
    GV_IdMap      edge_at;
    uint32_t      hash;
    int           occupied;
} PropEntry;

struct GV_GraphPropIndex {
    PropEntry *entries;
    size_t     capacity;
    size_t     count;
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
    gv_id_map_free(&e->node_at);
    gv_free(e->edge_ids);
    e->edge_ids = NULL;
    e->edge_count = 0;
    e->edge_cap = 0;
    gv_id_map_free(&e->edge_at);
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

/** @brief Remember that @p id sits at @p slot; 0, or -1 on OOM. */
static int map_put_id(GV_IdMap *at, uint64_t id, size_t slot)
{
    if (gv_id_map_get(at, id) != GV_ID_MAP_NONE) return 0;
    return gv_id_map_put(at, id, slot);
}

/** @brief Fill @p at from @p ids; 0, or -1 on OOM. */
static int map_fill(GV_IdMap *at, const uint64_t *ids, size_t count)
{
    gv_id_map_free(at);
    if (count && gv_id_map_reserve(at, count) != 0) return -1;
    for (size_t i = 0; i < count; i++)
        if (map_put_id(at, ids[i], i) != 0) return -1;
    return 0;
}

/** @brief Swap-remove @p id from @p ids, using @p at when it is filled; 0, or -1 when absent. */
static int remove_id(uint64_t *ids, size_t *count, GV_IdMap *at, uint64_t id)
{
    size_t i = at->cap ? gv_id_map_get(at, id) : GV_ID_MAP_NONE;
    if (i == GV_ID_MAP_NONE || i >= *count || ids[i] != id) {
        i = 0;
        while (i < *count && ids[i] != id) i++;
        if (i == *count) return -1;
    }
    uint64_t moved = ids[--(*count)];
    ids[i] = moved;
    if (at->cap) {
        gv_id_map_remove(at, id);
        if (i < *count && moved != id) (void)gv_id_map_put(at, moved, i);
    }
    return 0;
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
    gv_free(idx);
}

static int add_entry(GV_GraphPropIndex *idx, const char *key, GV_PropValue value,
                     uint64_t id, int is_edge)
{
    if (!idx || !key) return -1;

    if (idx->capacity == 0 ||
        idx->count >= idx->capacity * LOAD_FACTOR_NUM / LOAD_FACTOR_DEN) {
        grow(idx);
    }

    uint32_t h = compute_hash(key, value);
    PropEntry *e = find_slot(idx, h, key, value);

    if (!e) return -1;

    if (!e->occupied) {
        e->key = gv_strdup(key);
        if (!e->key) return -1;
        e->value = gv_prop_clone(value);
        e->hash = h;
        e->occupied = 1;
        idx->count++;
    }

    uint64_t **ids = is_edge ? &e->edge_ids : &e->node_ids;
    size_t *count = is_edge ? &e->edge_count : &e->node_count;
    GV_IdMap *at = is_edge ? &e->edge_at : &e->node_at;
    if (gv_array_reserve(ids, sizeof(**ids), *count, is_edge ? &e->edge_cap : &e->node_cap) != 0) return -1;
    (*ids)[*count] = id;
    (void)map_put_id(at, id, *count);
    (*count)++;
    return 0;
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

    int rc = is_edge ? remove_id(e->edge_ids, &e->edge_count, &e->edge_at, id)
                     : remove_id(e->node_ids, &e->node_count, &e->node_at, id);
    if (rc != 0) return rc;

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

static int find_range_impl(const GV_GraphPropIndex *idx, const char *key,
                           GV_PropValue min_val, GV_PropValue max_val,
                           uint64_t *out_ids, size_t max_count, int is_edge)
{
    if (!idx || !key || idx->capacity == 0) return 0;

    int has_min = (min_val.type != GV_PROP_NULL);
    int has_max = (max_val.type != GV_PROP_NULL);
    if (!has_min && !has_max) return 0;

    size_t collect_cap = 64;
    RangeEntry *collected = (RangeEntry *)gv_alloc(collect_cap * sizeof(RangeEntry));
    if (!collected) return 0;
    size_t collected_count = 0;

    for (size_t i = 0; i < idx->capacity; i++) {
        const PropEntry *e = &idx->entries[i];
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
            if (!tmp) { gv_free(collected); return 0; }
            collected = tmp;
        }

        for (size_t j = 0; j < count; j++) {
            collected[collected_count].value = e->value;
            collected[collected_count].id = ids[j];
            collected_count++;
        }
    }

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

int graph_prop_index_visit_nodes(const GV_GraphPropIndex *idx, const char *key,
                                 int (*fn)(void *ctx, GV_PropValue value, uint64_t node_id),
                                 void *ctx)
{
    if (!idx || !key || !fn || idx->capacity == 0) return 0;
    for (size_t i = 0; i < idx->capacity; i++) {
        const PropEntry *e = &idx->entries[i];
        if (!e->occupied || strcmp(e->key, key) != 0) continue;
        for (size_t j = 0; j < e->node_count; j++) {
            int rc = fn(ctx, e->value, e->node_ids[j]);
            if (rc) return rc;
        }
    }
    return 0;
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
        if (map_fill(&tmp.node_at, tmp.node_ids, tmp.node_count) != 0) goto fail;
        if (map_fill(&tmp.edge_at, tmp.edge_ids, tmp.edge_count) != 0) goto fail;
        size_t pos = tmp.hash % idx->capacity;
        while (idx->entries[pos].occupied) {
            PropEntry *e = &idx->entries[pos];
            if (e->hash == tmp.hash && strcmp(e->key, tmp.key) == 0 &&
                gv_prop_compare(e->value, tmp.value) == 0)
                goto fail;
            pos = (pos + 1) % idx->capacity;
        }
        idx->entries[pos] = tmp;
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
