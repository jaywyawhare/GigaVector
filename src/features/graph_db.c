/**
 * @file graph_db.c
 * @brief Property graph storage: entries, adjacency, labels, properties, write-ahead logging and transactions.
 */

#define _POSIX_C_SOURCE 200112L

#include "features/graph_db.h"
#include "core/memory.h"
#include "core/utils.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <float.h>
#include <math.h>
#include <pthread.h>

#include "features/graph_db_internal.h"
#include "gv_wal_codec.h"

#define DEFAULT_NODE_BUCKETS 4096
#define DEFAULT_EDGE_BUCKETS 8192
#define INITIAL_ADJ_CAP      4
#define IDS_SCAN_MAX         64
#define IDS_FILL_COST        64

void gdb_journal_break_locked(GV_GraphDB *g)
{
    g->edge_journal_len = 0;
    g->journal_base_version = g->mutation_count;
}

static void journal_edge_locked(GV_GraphDB *g, uint64_t u, uint64_t v,
                                int removed)
{
    if (!g || u == 0 || v == 0) return;
    if (g->edge_journal_len >= GV_EDGE_JOURNAL_MAX) {
        gdb_journal_break_locked(g);
        return;
    }
    if (gv_array_reserve(&g->edge_journal, sizeof(*g->edge_journal), g->edge_journal_len,
                          &g->edge_journal_cap) != 0) {
        gdb_journal_break_locked(g);
        return;
    }
    GV_GraphEdgeDelta *d = &g->edge_journal[g->edge_journal_len++];
    d->version = g->mutation_count;
    d->source  = u;
    d->target  = v;
    d->removed = (uint8_t)(removed ? 1 : 0);
}

int gdb_wal_active(const GV_GraphDB *g)
{
    return g && g->wal_file != NULL && !g->wal_replaying;
}

int gdb_wal_suppress(GV_GraphDB *g, int on)
{
    int prev = g->wal_replaying;
    g->wal_replaying = on;
    return prev;
}

void gdb_wal_enc_id(GV_WalBuf *b, uint8_t op, uint64_t id)
{
    gv_wal_init(b);
    gv_wal_put_u8(b, op);
    gv_wal_put_u64(b, id);
}

void gdb_wal_enc_add_node(GV_WalBuf *b, uint64_t id, const char *label)
{
    gdb_wal_enc_id(b, GV_GWAL_OP_ADD_NODE, id);
    gv_wal_put_str(b, label);
}

void gdb_wal_enc_add_edge(GV_WalBuf *b, uint64_t id, uint64_t src,
                          uint64_t dst, const char *label, float weight)
{
    gdb_wal_enc_id(b, GV_GWAL_OP_ADD_EDGE, id);
    gv_wal_put_u64(b, src);
    gv_wal_put_u64(b, dst);
    gv_wal_put_str(b, label);
    gv_wal_put_f32(b, weight);
}

void gdb_wal_enc_set_prop(GV_WalBuf *b, uint8_t op, uint64_t id,
                          const char *key, const char *value)
{
    gdb_wal_enc_id(b, op, id);
    gv_wal_put_str(b, key);
    gv_wal_put_str(b, value);
}

void gdb_wal_enc_set_prop_typed(GV_WalBuf *b, uint8_t op, uint64_t id,
                                const char *key, GV_PropValue v)
{
    char *repr = gv_prop_to_string(v);
    gdb_wal_enc_id(b, op, id);
    gv_wal_put_str(b, key);
    gv_wal_put_u8(b, (uint8_t)v.type);
    gv_wal_put_str(b, repr ? repr : "");
    if (!repr) b->overflow = 1;
    gv_free(repr);
}

void gdb_wal_enc_remove_prop(GV_WalBuf *b, uint8_t op, uint64_t id, const char *key)
{
    gdb_wal_enc_id(b, op, id);
    gv_wal_put_str(b, key);
}

void gdb_wal_enc_retarget(GV_WalBuf *b, uint64_t id, uint64_t src, uint64_t dst)
{
    gdb_wal_enc_id(b, GV_GWAL_OP_RETARGET_EDGE, id);
    gv_wal_put_u64(b, src);
    gv_wal_put_u64(b, dst);
}

/** @brief Append+fsync an encoded record (write lock held) and release it; 0 when logged or no log is attached. */
static int gwal_commit(GV_GraphDB *g, GV_WalBuf *b)
{
    int rc = gdb_wal_active(g) ? gv_wal_append_frame(g->wal_file, b) : 0;
    gv_wal_free(b);
    return rc;
}

int gdb_wal_log_batch(GV_GraphDB *g, GV_WalBuf *recs, size_t n)
{
    int rc = (gdb_wal_active(g) && n > 0) ? gv_wal_append_batch(g->wal_file, recs, n) : 0;
    for (size_t i = 0; i < n; i++) gv_wal_free(&recs[i]);
    return rc;
}

/** @brief Write-ahead a single-id record (remove ops). */
static int gwal_log_id(GV_GraphDB *g, uint8_t op, uint64_t id)
{
    if (!gdb_wal_active(g)) return 0;
    GV_WalBuf b;
    gdb_wal_enc_id(&b, op, id);
    return gwal_commit(g, &b);
}

void gdb_graph_wal_close(GV_GraphDB *g)
{
    if (g->wal_file) {
        fclose(g->wal_file);
        g->wal_file = NULL;
    }
    gv_free(g->wal_path);
    g->wal_path = NULL;
}


void gdb_prop_list_free(GV_GraphProp *head)
{
    while (head) {
        GV_GraphProp *next = head->next;
        gv_free(head->key);
        gv_prop_free(&head->value);
        gv_free(head);
        head = next;
    }
}

GV_GraphProp *gdb_prop_find(GV_GraphProp *head, const char *key)
{
    while (head) {
        if (head->key && strcmp(head->key, key) == 0) return head;
        head = head->next;
    }
    return NULL;
}

/** @brief Set a property to a typed value, taking ownership of its heap members. */
static int set_prop_typed(GV_GraphProp **head, size_t *count,
                          const char *key, GV_PropValue value)
{
    GV_GraphProp *existing = gdb_prop_find(*head, key);
    if (existing) {
        gv_prop_free(&existing->value);
        existing->value = value;
        return 0;
    }
    GV_GraphProp *prop = (GV_GraphProp *)gv_calloc(1, sizeof(GV_GraphProp));
    if (!prop) { gv_prop_free(&value); return -1; }
    prop->key = gv_dup_cstr(key);
    if (!prop->key) {
        gv_free(prop);
        gv_prop_free(&value);
        return -1;
    }
    prop->value = value;
    prop->next = *head;
    *head = prop;
    (*count)++;
    return 0;
}

/** @brief Unlink and free property @p key. @return 0 on success, -1 if absent. */
static int remove_prop(GV_GraphProp **head, size_t *count, const char *key)
{
    GV_GraphProp *prev = NULL;
    for (GV_GraphProp *p = *head; p; prev = p, p = p->next) {
        if (p->key && strcmp(p->key, key) == 0) {
            if (prev) prev->next = p->next;
            else *head = p->next;
            gv_free(p->key);
            gv_prop_free(&p->value);
            gv_free(p);
            if (*count) (*count)--;
            return 0;
        }
    }
    return -1;
}

NodeEntry *gdb_bucket_node(const GV_GraphDB *g, uint64_t node_id)
{
    size_t idx = hash_u64(node_id, g->node_bucket_count);
    NodeEntry *e = __atomic_load_n(&g->node_buckets[idx], __ATOMIC_ACQUIRE);
    while (e && e->node.node_id != node_id) e = e->next;
    return e;
}

EdgeEntry *gdb_bucket_edge(const GV_GraphDB *g, uint64_t edge_id)
{
    size_t idx = hash_u64(edge_id, g->edge_bucket_count);
    EdgeEntry *e = __atomic_load_n(&g->edge_buckets[idx], __ATOMIC_ACQUIRE);
    while (e && e->edge.edge_id != edge_id) e = e->next;
    return e;
}

NodeEntry *gdb_find_node_entry(const GV_GraphDB *g, uint64_t node_id)
{
    NodeEntry *e = gdb_bucket_node(g, node_id);
    return e || !g->base ? e : gdb_base_node((GV_GraphDB *)(uintptr_t)g, node_id);
}

EdgeEntry *gdb_find_edge_entry(const GV_GraphDB *g, uint64_t edge_id)
{
    EdgeEntry *e = gdb_bucket_edge(g, edge_id);
    return e || !g->base ? e : gdb_base_edge((GV_GraphDB *)(uintptr_t)g, edge_id);
}

static LabelEntry *find_label_entry(const GV_GraphDB *g, const char *label)
{
    size_t idx = hash_str(label) % g->label_bucket_count;
    LabelEntry *e = g->label_buckets[idx];
    while (e) {
        if (strcmp(e->label, label) == 0) return e;
        e = e->next;
    }
    return NULL;
}

/** @brief Index entry of @p label, created empty when absent; NULL on allocation failure. */
static LabelEntry *obtain_label_entry(GV_GraphDB *g, const char *label)
{
    LabelEntry *e = find_label_entry(g, label);
    if (e) return e;
    e = (LabelEntry *)gv_calloc(1, sizeof(LabelEntry));
    if (!e) return NULL;
    e->label = gv_dup_cstr(label);
    if (!e->label) {
        gv_free(e);
        return NULL;
    }
    size_t idx = hash_str(label) % g->label_bucket_count;
    e->next = g->label_buckets[idx];
    g->label_buckets[idx] = e;
    return e;
}

int gdb_label_index_borrow(GV_GraphDB *g, const char *label, uint64_t *ids, size_t count)
{
    LabelEntry *e = obtain_label_entry(g, label);
    if (!e || e->count > 0) return -1;
    e->ids = ids;
    e->count = count;
    e->scattered = 1;
    return 0;
}

int gdb_label_index_add(GV_GraphDB *g, const char *label, uint64_t node_id)
{
    LabelEntry *e = obtain_label_entry(g, label);
    if (!e || gv_array_reserve(&e->ids, sizeof(*e->ids), e->count, &e->cap) != 0) return -1;
    gdb_ids_added(e->at, node_id, e->count);
    e->scattered |= e->count > 0 && e->ids[e->count - 1] > node_id;
    e->ids[e->count++] = node_id;
    return 0;
}

void gdb_ids_added(GV_GdbIdSlots *at, uint64_t id, size_t slot)
{
    if (at && at->map.cap && gv_id_map_put(&at->map, id, slot) != 0) gv_id_map_free(&at->map);
}

void gdb_ids_slots_free(GV_GdbIdSlots **at)
{
    if (*at) gv_id_map_free(&(*at)->map);
    gv_free(*at);
    *at = NULL;
}

/** @brief Fill the slots of the @p count ids at @p ids; 0 or -1. */
static int ids_slots_fill(GV_GdbIdSlots *s, const uint64_t *ids, size_t count)
{
    if (gv_id_map_reserve(&s->map, count) != 0) return -1;
    for (size_t i = count; i-- > 0;) (void)gv_id_map_put(&s->map, ids[i], i);
    return 0;
}

int gdb_ids_remove(uint64_t *ids, size_t *count, GV_GdbIdSlots **at, uint64_t id)
{
    if (!*at && *count > IDS_SCAN_MAX) *at = (GV_GdbIdSlots *)gv_calloc(1, sizeof(**at));
    GV_GdbIdSlots *s = *at;
    if (s && !s->map.cap && s->scanned / IDS_FILL_COST > *count) (void)ids_slots_fill(s, ids, *count);
    size_t i = s ? gv_id_map_get(&s->map, id) : GV_ID_MAP_NONE;
    if (i >= *count || ids[i] != id) {
        for (i = 0; i < *count && ids[i] != id;) i++;
        if (s) s->scanned += i;
    }
    if (i == *count) return -1;
    uint64_t moved = ids[--*count];
    ids[i] = moved;
    if (s) gv_id_map_remove(&s->map, id);
    if (i < *count) gdb_ids_added(s, moved, i);
    return 0;
}

static void label_index_remove(GV_GraphDB *g, const char *label, uint64_t node_id)
{
    LabelEntry *e = find_label_entry(g, label);
    if (!e || e->count == 0) return;
    e->scattered |= e->ids[e->count - 1] != node_id;
    (void)gdb_ids_remove(e->ids, &e->count, &e->at, node_id);
}

/** @brief Place of node @p id among all nodes: its bucket, then its turn there. */
static uint64_t bucket_place(const GV_GraphDB *g, uint64_t id)
{
    size_t b = hash_u64(id, g->node_bucket_count);
    uint64_t turn = 0;
    const NodeEntry *e = g->node_buckets[b];
    for (; e && e->node.node_id != id; e = e->next) turn++;
    return e ? (uint64_t)b << 24 | turn : UINT64_MAX;
}

int gdb_places(const GV_GraphDB *g, const char *label, const uint64_t *ids, size_t n, uint64_t *places)
{
    LabelEntry *e = label ? find_label_entry(g, label) : NULL;
    if (label && e && e->scattered) {
        pthread_mutex_t *mu = (pthread_mutex_t *)(uintptr_t)&g->pr_mu;
        pthread_mutex_lock(mu);
        if (!e->at) e->at = (GV_GdbIdSlots *)gv_calloc(1, sizeof(*e->at));
        int rc = e->at && (e->at->map.cap || ids_slots_fill(e->at, e->ids, e->count) == 0) ? 0 : -1;
        pthread_mutex_unlock(mu);
        if (rc != 0) return -1;
    }
    for (size_t i = 0; i < n; i++) {
        if (!label) places[i] = bucket_place(g, ids[i]);
        else if (!e) places[i] = UINT64_MAX;
        else places[i] = e->scattered ? (uint64_t)gv_id_map_get(&e->at->map, ids[i]) : ids[i];
    }
    return 0;
}

const uint64_t *gdb_label_ids(const GV_GraphDB *g, const char *label, size_t *count)
{
    LabelEntry *e = label ? find_label_entry(g, label) : NULL;
    *count = e ? e->count : 0;
    return e && e->count ? e->ids : NULL;
}

void gdb_set_ext_hooks(GV_GraphDB *g, GV_GdbNodeFreeFn nf, GV_GdbEdgeFreeFn ef, void *ctx)
{
    g->on_node_free = nf;
    g->on_edge_free = ef;
    g->hook_ctx = ctx;
}

static void grow_node_table(GV_GraphDB *g)
{
    if (g->node_count <= g->node_bucket_count) return;
    size_t new_count = g->node_bucket_count * 2;
    NodeEntry **nb = (NodeEntry **)gv_calloc(new_count, sizeof(NodeEntry *));
    if (!nb) return;
    for (size_t b = 0; b < g->node_bucket_count; b++) {
        NodeEntry *e = g->node_buckets[b];
        while (e) {
            NodeEntry *next = e->next;
            size_t idx = hash_u64(e->node.node_id, new_count);
            e->next = nb[idx];
            nb[idx] = e;
            e = next;
        }
    }
    gv_free(g->node_buckets);
    g->node_buckets = nb;
    g->node_bucket_count = new_count;
}

static void grow_edge_table(GV_GraphDB *g)
{
    if (g->edge_count <= g->edge_bucket_count) return;
    size_t new_count = g->edge_bucket_count * 2;
    EdgeEntry **eb = (EdgeEntry **)gv_calloc(new_count, sizeof(EdgeEntry *));
    if (!eb) return;
    for (size_t b = 0; b < g->edge_bucket_count; b++) {
        EdgeEntry *e = g->edge_buckets[b];
        while (e) {
            EdgeEntry *next = e->next;
            size_t idx = hash_u64(e->edge.edge_id, new_count);
            e->next = eb[idx];
            eb[idx] = e;
            e = next;
        }
    }
    gv_free(g->edge_buckets);
    g->edge_buckets = eb;
    g->edge_bucket_count = new_count;
}

/** @brief Take @p e, which is in the table, out of its bucket. */
static void node_unlink(GV_GraphDB *g, const NodeEntry *e)
{
    NodeEntry **p = &g->node_buckets[hash_u64(e->node.node_id, g->node_bucket_count)];
    while (*p != e) p = &(*p)->next;
    *p = e->next;
}

static void edge_unlink(GV_GraphDB *g, const EdgeEntry *e)
{
    EdgeEntry **p = &g->edge_buckets[hash_u64(e->edge.edge_id, g->edge_bucket_count)];
    while (*p != e) p = &(*p)->next;
    *p = e->next;
}

static void free_node_internals(const GV_GraphDB *g, GV_GraphNode *node);
static void free_edge_internals(const GV_GraphDB *g, GV_GraphEdge *edge);
static void adj_remove(const GV_GraphDB *g, GV_GraphNode *n, int in, uint64_t edge_id);
static int remove_edge_internal(GV_GraphDB *g, uint64_t edge_id);
static int graph_remove_node_internal(GV_GraphDB *g, uint64_t node_id);

/** @brief Nonzero when another entity than @p id holds @p v as the unique value of @p key under @p label. */
static int schema_unique_taken(const GV_GraphDB *g, int is_edge, uint64_t id, const char *label,
                               const char *key, GV_PropValue v)
{
    uint64_t owner;
    return graph_schema_has_constraint(g->schema, label, key, !is_edge, GV_SCHEMA_CONSTRAINT_UNIQUE) &&
           graph_schema_unique_owner(g->schema, label, key, !is_edge, v, &owner) == 0 && owner != id;
}

/** @brief Check a property set (@p v) or removal (@p v NULL) against the attached schema; 0 if allowed. */
static int schema_check_prop(const GV_GraphDB *g, int is_edge, uint64_t id,
                             char *const *labels, size_t nl, const char *key,
                             const GV_PropValue *v)
{
    if (!g->schema) return 0;
    int is_node = !is_edge;
    for (size_t i = 0; i < nl; i++) {
        const char *l = labels[i];
        if (!v) {
            if (graph_schema_has_constraint(g->schema, l, key, is_node,
                                            GV_SCHEMA_CONSTRAINT_REQUIRED))
                return -1;
            continue;
        }
        if (graph_schema_validate_prop(g->schema, l, is_node, key, *v, NULL, 0) != 0)
            return -1;
        if (schema_unique_taken(g, is_edge, id, l, key, *v)) return -1;
    }
    return 0;
}

/** @brief Move unique registrations of @p key under one label from @p oldv to @p newv (either may be NULL). */
static void schema_unique_swap(GV_GraphDB *g, int is_edge, uint64_t id, const char *label,
                               const char *key, const GV_PropValue *oldv,
                               const GV_PropValue *newv)
{
    int is_node = !is_edge;
    if (!graph_schema_has_constraint(g->schema, label, key, is_node, GV_SCHEMA_CONSTRAINT_UNIQUE))
        return;
    uint64_t owner;
    if (oldv && graph_schema_unique_owner(g->schema, label, key, is_node, *oldv, &owner) == 0 &&
        owner == id)
        graph_schema_unregister_unique(g->schema, label, key, is_node, *oldv);
    if (newv) (void)graph_schema_register_unique(g->schema, label, key, is_node, *newv, id);
}

/** @brief Nonzero when node property @p key is covered by the property index. */
static int pidx_has_key(const GV_GraphDB *g, const char *key)
{
    if (!g->prop_index) return 0;
    for (size_t i = 0; i < g->prop_index_nkeys; i++)
        if (strcmp(g->prop_index_keys[i], key) == 0) return 1;
    return 0;
}

/** @brief Drop the property index (queries fall back to scanning). */
static void pidx_drop(GV_GraphDB *g)
{
    graph_prop_index_destroy(g->prop_index);
    g->prop_index = NULL;
    for (size_t i = 0; i < g->prop_index_nkeys; i++) gv_free(g->prop_index_keys[i]);
    gv_free(g->prop_index_keys);
    g->prop_index_keys = NULL;
    g->prop_index_nkeys = 0;
}

/** @brief Apply a property change to the schema registrations and the node property index. */
static void prop_hooks(GV_GraphDB *g, int is_edge, uint64_t id, char *const *labels,
                       size_t nl, const char *key, const GV_PropValue *oldv,
                       const GV_PropValue *newv)
{
    if (g->schema)
        for (size_t i = 0; i < nl; i++)
            schema_unique_swap(g, is_edge, id, labels[i], key, oldv, newv);
    if (!is_edge && pidx_has_key(g, key)) {
        if (oldv) (void)graph_prop_index_remove_node(g->prop_index, key, *oldv, id);
        if (newv && graph_prop_index_add_node(g->prop_index, key, *newv, id) != 0)
            pidx_drop(g);
    }
}

/** @brief Release every schema registration and index entry held by an entity about to be removed. */
static void prop_hooks_remove_all(GV_GraphDB *g, int is_edge, uint64_t id, char *const *labels,
                                  size_t nl, const GV_GraphProp *props)
{
    if (!g->schema && (is_edge || !g->prop_index)) return;
    for (const GV_GraphProp *p = props; p; p = p->next)
        prop_hooks(g, is_edge, id, labels, nl, p->key, &p->value, NULL);
}

/** @brief New parallel arrays of the keys and values of up to @p count properties, still owned by the list; 0 or -1. */
static int props_split(const GV_GraphProp *props, size_t count, const char ***keys, GV_PropValue **vals, size_t *n)
{
    *n = 0;
    *keys = (const char **)gv_alloc((count ? count : 1) * sizeof(char *));
    *vals = (GV_PropValue *)gv_alloc((count ? count : 1) * sizeof(GV_PropValue));
    if (!*keys || !*vals) return -1;
    for (const GV_GraphProp *p = props; p && *n < count; p = p->next, (*n)++) {
        (*keys)[*n] = p->key;
        (*vals)[*n] = p->value;
    }
    return 0;
}

static int schema_check_label_add(GV_GraphDB *g, int is_edge, uint64_t id,
                                  const GV_GraphProp *props, size_t prop_count,
                                  const char *label)
{
    if (!g->schema) return 0;
    const char **keys;
    GV_PropValue *vals;
    size_t n;
    int rc = props_split(props, prop_count, &keys, &vals, &n);
    for (size_t i = 0; rc == 0 && i < n; i++)
        if (schema_unique_taken(g, is_edge, id, label, keys[i], vals[i])) rc = -1;
    if (rc == 0)
        rc = is_edge ? graph_schema_validate_edge(g->schema, label, keys, vals, n, NULL, 0)
                     : graph_schema_validate_node(g->schema, label, keys, vals, n, NULL, 0);
    gv_free(keys);
    gv_free(vals);
    return rc;
}

/** @brief Register, or without @p add release, the unique values among @p props under one label. */
static void schema_label_changed(GV_GraphDB *g, int is_edge, int add, uint64_t id,
                                 const GV_GraphProp *props, const char *label)
{
    if (!g->schema) return;
    for (const GV_GraphProp *p = props; p; p = p->next)
        schema_unique_swap(g, is_edge, id, label, p->key, add ? NULL : &p->value, add ? &p->value : NULL);
}

#define GV_SLAB_SLOTS 512

typedef struct NodeSlab {
    struct NodeSlab *next;
    size_t used;
    NodeEntry slots[GV_SLAB_SLOTS];
} NodeSlab;

typedef struct EdgeSlab {
    struct EdgeSlab *next;
    size_t used;
    EdgeEntry slots[GV_SLAB_SLOTS];
} EdgeSlab;

NodeEntry *gdb_node_pool_alloc(GV_GraphDB *g)
{
    if (g->node_free) {
        NodeEntry *e = g->node_free;
        g->node_free = e->next_free;
        memset(e, 0, sizeof(*e));
        e->in_use = 1;
        return e;
    }
    NodeSlab *head = g->node_slabs;
    if (!head || head->used == GV_SLAB_SLOTS) {
        head = (NodeSlab *)gv_alloc(sizeof(NodeSlab));
        if (!head) return NULL;
        head->used = 0;
        head->next = g->node_slabs;
        g->node_slabs = head;
    }
    NodeEntry *e = &head->slots[head->used++];
    memset(e, 0, sizeof(*e));
    e->in_use = 1;
    return e;
}

void gdb_node_pool_free(GV_GraphDB *g, NodeEntry *e)
{
    if (!e) return;
    if (e->ext && g->on_node_free) g->on_node_free(g->hook_ctx, &e->node, e->ext);
    e->ext = NULL;
    free_node_internals(g, &e->node);
    e->in_use = 0;
    e->next_free = g->node_free;
    g->node_free = e;
}

EdgeEntry *gdb_edge_pool_alloc(GV_GraphDB *g)
{
    if (g->edge_free) {
        EdgeEntry *e = g->edge_free;
        g->edge_free = e->next_free;
        memset(e, 0, sizeof(*e));
        e->in_use = 1;
        return e;
    }
    EdgeSlab *head = g->edge_slabs;
    if (!head || head->used == GV_SLAB_SLOTS) {
        head = (EdgeSlab *)gv_alloc(sizeof(EdgeSlab));
        if (!head) return NULL;
        head->used = 0;
        head->next = g->edge_slabs;
        g->edge_slabs = head;
    }
    EdgeEntry *e = &head->slots[head->used++];
    memset(e, 0, sizeof(*e));
    e->in_use = 1;
    return e;
}

void gdb_edge_pool_free(GV_GraphDB *g, EdgeEntry *e)
{
    if (!e) return;
    if (e->ext && g->on_edge_free) g->on_edge_free(g->hook_ctx, &e->edge, e->ext);
    e->ext = NULL;
    free_edge_internals(g, &e->edge);
    e->in_use = 0;
    e->next_free = g->edge_free;
    g->edge_free = e;
}

void gdb_evict_entries(GV_GraphDB *g, int edges, int (*give_back)(GV_GraphDB *g, const void *entry))
{
    if (edges) g->edge_free = NULL;
    else g->node_free = NULL;
    for (EdgeSlab **at = &g->edge_slabs; edges && *at;) {
        EdgeSlab *s = *at;
        size_t used = 0;
        EdgeEntry *before = g->edge_free;
        for (size_t i = 0; i < s->used; i++) {
            EdgeEntry *e = &s->slots[i];
            if (e->in_use && !give_back(g, e)) { used++; continue; }
            if (e->in_use) {
                edge_unlink(g, e);
                gdb_edge_pool_free(g, e);
            } else {
                e->next_free = g->edge_free;
                g->edge_free = e;
            }
        }
        if (used) { at = &s->next; continue; }
        g->edge_free = before;
        *at = s->next;
        gv_free(s);
    }
    for (NodeSlab **at = &g->node_slabs; !edges && *at;) {
        NodeSlab *s = *at;
        size_t used = 0;
        NodeEntry *before = g->node_free;
        for (size_t i = 0; i < s->used; i++) {
            NodeEntry *e = &s->slots[i];
            if (e->in_use && !give_back(g, e)) { used++; continue; }
            if (e->in_use) {
                node_unlink(g, e);
                gdb_node_pool_free(g, e);
            } else {
                e->next_free = g->node_free;
                g->node_free = e;
            }
        }
        if (used) { at = &s->next; continue; }
        g->node_free = before;
        *at = s->next;
        gv_free(s);
    }
}

size_t gdb_live_entries(const GV_GraphDB *g, int edges, void **out, size_t max)
{
    size_t n = 0;
    for (const NodeSlab *s = edges ? NULL : g->node_slabs; s; s = s->next)
        for (size_t i = s->used; i-- > 0;)
            if (s->slots[i].in_use && n++ < max) out[n - 1] = (void *)(uintptr_t)&s->slots[i];
    for (const EdgeSlab *s = edges ? g->edge_slabs : NULL; s; s = s->next)
        for (size_t i = s->used; i-- > 0;)
            if (s->slots[i].in_use && n++ < max) out[n - 1] = (void *)(uintptr_t)&s->slots[i];
    for (size_t i = 0, j = n < max ? n : max; i + 1 < j; i++) {
        void *t = out[i];
        out[i] = out[--j];
        out[j] = t;
    }
    return n;
}

int gdb_loose_add(GV_GraphDB *g, uint64_t node_id, uint64_t edge_id)
{
    if (gv_array_reserve(&g->loose, sizeof(*g->loose), g->loose_n, &g->loose_cap) != 0) return -1;
    size_t prev = gv_id_map_get(&g->loose_at, node_id);
    g->loose[g->loose_n] = (GV_GdbLoose){edge_id, prev == GV_ID_MAP_NONE ? GV_GDB_LOOSE_DONE : prev};
    if (gv_id_map_put(&g->loose_at, node_id, g->loose_n) != 0) return -1;
    g->loose_n++;
    return 0;
}

/** @brief List the edges that waited for the new node @p e at it, oldest first; 0, or -1 with them still waiting. */
static int loose_link(GV_GraphDB *g, NodeEntry *e)
{
    uint64_t id = e->node.node_id;
    size_t last = gv_id_map_get(&g->loose_at, id), n = 0;
    if (last == GV_ID_MAP_NONE || last == GV_GDB_LOOSE_DONE) return 0;
    for (size_t i = last; i != GV_GDB_LOOSE_DONE; i = g->loose[i].prev) n++;
    uint64_t *ids = (uint64_t *)gv_alloc(n * sizeof(*ids));
    GV_GdbSeen seen;
    if (!ids || gdb_seen_init(&seen, 0, n) != 0) { gv_free(ids); return -1; }
    size_t at = n;
    for (size_t i = last; i != GV_GDB_LOOSE_DONE; i = g->loose[i].prev) ids[--at] = g->loose[i].edge_id;
    int rc = 0;
    for (size_t i = 0; rc == 0 && i < n; i++) {
        const EdgeEntry *ee = gdb_find_edge_entry(g, ids[i]);
        int fresh = ee ? gdb_seen_add(&seen, ids[i]) : 0;
        if (fresh < 0) rc = -1;
        if (fresh <= 0) continue;
        GV_GdbEdgeTag tag = {gdb_intern_number(ee->edge.label), ee->edge.weight};
        if (ee->edge.source_id == id) rc = gdb_adj_add(g, &e->node, 0, ids[i], ee->edge.target_id, tag);
        if (rc == 0 && ee->edge.target_id == id) rc = gdb_adj_add(g, &e->node, 1, ids[i], ee->edge.source_id, tag);
    }
    if (rc == 0) (void)gv_id_map_put(&g->loose_at, id, GV_GDB_LOOSE_DONE);
    gdb_seen_free(&seen);
    gv_free(ids);
    return rc;
}

/** @brief Insert a node with an explicit id (write lock held); 0 on success. */
static int insert_node_with_id(GV_GraphDB *g, uint64_t id, const char *label)
{
    if (!label) return -1;
    NodeEntry *entry = gdb_node_pool_alloc(g);
    if (!entry) return -1;
    entry->dirty = 1;
    entry->node.node_id = id;
    entry->node.label = gdb_intern(g, label);
    if (!entry->node.label) {
        gdb_node_pool_free(g, entry);
        return -1;
    }
    gdb_labels_borrow(&entry->node.label, &entry->node.labels, &entry->node.label_count, &entry->node.label_cap);
    size_t idx = hash_u64(id, g->node_bucket_count);
    entry->next = g->node_buckets[idx];
    g->node_buckets[idx] = entry;
    g->node_count++;
    if (id >= g->next_node_id) g->next_node_id = id + 1;
    if (gdb_label_index_add(g, entry->node.label, id) != 0 || loose_link(g, entry) != 0) {
        label_index_remove(g, entry->node.label, id);
        g->node_count--;
        node_unlink(g, entry);
        gdb_node_pool_free(g, entry);
        return -1;
    }
    grow_node_table(g);
    return 0;
}

static int insert_edge_with_id(GV_GraphDB *g, uint64_t id, uint64_t source,
                               uint64_t target, const char *label, float weight)
{
    NodeEntry *src_node = gdb_find_node_entry(g, source);
    NodeEntry *tgt_node = gdb_find_node_entry(g, target);
    if (!label) return -1;

    EdgeEntry *entry = gdb_edge_pool_alloc(g);
    if (!entry) return -1;
    entry->dirty = 1;
    entry->edge.edge_id = id;
    entry->edge.source_id = source;
    entry->edge.target_id = target;
    entry->edge.label = gdb_intern(g, label);
    entry->edge.weight = weight;
    if (!entry->edge.label) {
        gdb_edge_pool_free(g, entry);
        return -1;
    }
    gdb_labels_borrow(&entry->edge.label, &entry->edge.labels, &entry->edge.label_count, &entry->edge.label_cap);
    GV_GdbEdgeTag tag = {gdb_intern_number(entry->edge.label), weight};

    size_t idx = hash_u64(id, g->edge_bucket_count);
    entry->next = g->edge_buckets[idx];
    g->edge_buckets[idx] = entry;
    g->edge_count++;

    int out_ok = src_node ? gdb_adj_add(g, &src_node->node, 0, id, target, tag) == 0 : gdb_loose_add(g, source, id) == 0;
    int in_ok = out_ok && (tgt_node ? gdb_adj_add(g, &tgt_node->node, 1, id, source, tag) == 0
                                    : source == target || gdb_loose_add(g, target, id) == 0);
    if (!in_ok) {
        if (out_ok && src_node)
            adj_remove(g, &src_node->node, 0, id);
        edge_unlink(g, entry);
        g->edge_count--;
        gdb_edge_pool_free(g, entry);
        return -1;
    }
    if (id >= g->next_edge_id) g->next_edge_id = id + 1;
    grow_edge_table(g);
    return 0;
}

const uint8_t *gdb_get_typed_prop(const uint8_t *p, const uint8_t *end, char **key, GV_PropValue *v)
{
    uint8_t type = 0;
    char *repr = NULL;
    if ((p = gv_wal_get_str(p, end, key)) == NULL ||
        (p = gv_wal_get_u8(p, end, &type)) == NULL ||
        (p = gv_wal_get_str(p, end, &repr)) == NULL) {
        gv_free(repr);
        return NULL;
    }
    *v = type == GV_PROP_NULL ? gv_prop_null() : gv_prop_parse(repr, (GV_PropType)type);
    gv_free(repr);
    return p;
}

/** @brief Replay one WAL record onto the graph (write lock held); unknown ops are ignored. */
void gdb_gwal_apply_record(GV_GraphDB *g, uint8_t op,
                              const uint8_t *p, const uint8_t *end)
{
    char *s1 = NULL, *s2 = NULL;
    uint64_t id, a, b;
    float w;
    GV_PropValue v;

    switch (op) {
    case GV_GWAL_OP_ADD_NODE:
        if ((p = gv_wal_get_u64(p, end, &id)) != NULL &&
            (p = gv_wal_get_str(p, end, &s1)) != NULL &&
            !gdb_find_node_entry(g, id))
            gdb_node_insert_locked(g, id, s1);
        break;
    case GV_GWAL_OP_REMOVE_NODE:
        if ((p = gv_wal_get_u64(p, end, &id)) != NULL)
            gdb_node_remove_locked(g, id);
        break;
    case GV_GWAL_OP_ADD_EDGE:
        if ((p = gv_wal_get_u64(p, end, &id)) != NULL &&
            (p = gv_wal_get_u64(p, end, &a)) != NULL &&
            (p = gv_wal_get_u64(p, end, &b)) != NULL &&
            (p = gv_wal_get_str(p, end, &s1)) != NULL &&
            (p = gv_wal_get_f32(p, end, &w)) != NULL &&
            !gdb_find_edge_entry(g, id))
            gdb_edge_insert_locked(g, id, a, b, s1, w);
        break;
    case GV_GWAL_OP_REMOVE_EDGE:
        if ((p = gv_wal_get_u64(p, end, &id)) != NULL)
            gdb_edge_remove_locked(g, id);
        break;
    case GV_GWAL_OP_SET_NODE_PROP:
    case GV_GWAL_OP_SET_EDGE_PROP:
        if ((p = gv_wal_get_u64(p, end, &id)) != NULL &&
            (p = gv_wal_get_str(p, end, &s1)) != NULL &&
            (p = gv_wal_get_str(p, end, &s2)) != NULL) {
            v = gv_prop_string(s2);
            if (op == GV_GWAL_OP_SET_NODE_PROP) gdb_node_prop_set_locked(g, id, s1, v);
            else gdb_edge_prop_set_locked(g, id, s1, v);
        }
        break;
    case GV_GWAL_OP_SET_NODE_PROP_TYPED:
    case GV_GWAL_OP_SET_EDGE_PROP_TYPED:
        if ((p = gv_wal_get_u64(p, end, &id)) != NULL &&
            (p = gdb_get_typed_prop(p, end, &s1, &v)) != NULL) {
            if (op == GV_GWAL_OP_SET_NODE_PROP_TYPED) gdb_node_prop_set_locked(g, id, s1, v);
            else gdb_edge_prop_set_locked(g, id, s1, v);
        }
        break;
    case GV_GWAL_OP_REMOVE_NODE_PROP:
    case GV_GWAL_OP_REMOVE_EDGE_PROP:
        if ((p = gv_wal_get_u64(p, end, &id)) != NULL &&
            (p = gv_wal_get_str(p, end, &s1)) != NULL) {
            if (op == GV_GWAL_OP_REMOVE_NODE_PROP) gdb_node_prop_remove_locked(g, id, s1);
            else gdb_edge_prop_remove_locked(g, id, s1);
        }
        break;
    case GV_GWAL_OP_ADD_NODE_LABEL:
    case GV_GWAL_OP_REMOVE_NODE_LABEL:
    case GV_GWAL_OP_ADD_EDGE_LABEL:
    case GV_GWAL_OP_REMOVE_EDGE_LABEL:
        if ((p = gv_wal_get_u64(p, end, &id)) != NULL &&
            (p = gv_wal_get_str(p, end, &s1)) != NULL)
            gdb_label_mutate_locked(g, op >= GV_GWAL_OP_ADD_EDGE_LABEL,
                                    op == GV_GWAL_OP_ADD_NODE_LABEL ||
                                    op == GV_GWAL_OP_ADD_EDGE_LABEL, id, s1);
        break;
    case GV_GWAL_OP_RETARGET_EDGE:
        if ((p = gv_wal_get_u64(p, end, &id)) != NULL &&
            (p = gv_wal_get_u64(p, end, &a)) != NULL &&
            (p = gv_wal_get_u64(p, end, &b)) != NULL)
            gdb_edge_retarget_locked(g, id, a, b);
        break;
    default:
        break;
    }
    gv_free(s1);
    gv_free(s2);
}

/** @brief Tags of the adjacency array @p arr: behind its slots, or in the base when borrowed (may be NULL). */
static GV_GdbEdgeTag *adj_tags(const GV_GraphDB *g, GV_GraphEdgeRef *arr, size_t cap)
{
    return cap ? (GV_GdbEdgeTag *)(void *)(arr + cap) : g->base ? gdb_base_tags(g, arr) : NULL;
}

/** @brief Ensure room for one more ref in a list of @p n, copying a borrowed one. @return 0 on success, -1 on OOM. */
static int adj_reserve(const GV_GraphDB *g, GV_GraphNode *n, int in)
{
    GV_GraphEdgeRef **arr = in ? &n->in_edges : &n->out_edges;
    size_t count = in ? n->in_count : n->out_count, *cap = in ? &n->in_cap : &n->out_cap;
    if (count < *cap) return 0;
    size_t nc = *cap ? *cap * 2 : INITIAL_ADJ_CAP;
    while (nc <= count) nc *= 2;
    GV_GraphEdgeRef *grown = (GV_GraphEdgeRef *)gv_alloc(nc * GV_GDB_ADJ_SLOT);
    if (!grown) return -1;
    const GV_GdbEdgeTag *old = count ? adj_tags(g, *arr, *cap) : NULL;
    GV_GdbEdgeTag *tags = (GV_GdbEdgeTag *)(void *)(grown + nc);
    if (count) memcpy(grown, *arr, count * sizeof(*grown));
    if (old) memcpy(tags, old, count * sizeof(*tags));
    for (size_t i = 0; !old && i < count; i++) tags[i] = gdb_edge_tag(g, grown[i].edge_id);
    if (*cap) gv_free(*arr);
    *arr = grown;
    *cap = nc;
    return 0;
}

int gdb_adj_add(const GV_GraphDB *g, GV_GraphNode *n, int in, uint64_t edge_id, uint64_t neighbor_id, GV_GdbEdgeTag tag)
{
    if (adj_reserve(g, n, in) != 0) return -1;
    GV_GraphEdgeRef *arr = in ? n->in_edges : n->out_edges;
    size_t i = in ? n->in_count++ : n->out_count++;
    arr[i] = (GV_GraphEdgeRef){.edge_id = edge_id, .neighbor_id = neighbor_id};
    adj_tags(g, arr, in ? n->in_cap : n->out_cap)[i] = tag;
    return 0;
}

static void adj_remove(const GV_GraphDB *g, GV_GraphNode *n, int in, uint64_t edge_id)
{
    GV_GraphEdgeRef *arr = in ? n->in_edges : n->out_edges;
    size_t *count = in ? &n->in_count : &n->out_count;
    for (size_t i = 0; i < *count; i++) {
        if (arr[i].edge_id != edge_id) continue;
        GV_GdbEdgeTag *tags = adj_tags(g, arr, in ? n->in_cap : n->out_cap);
        size_t last = --*count;
        arr[i] = arr[last];
        if (tags) tags[i] = tags[last];
        return;
    }
}

/** @brief Store the primary label of @p e in the refs at both of its ends. */
static void adj_retag(const GV_GraphDB *g, const GV_GraphEdge *e)
{
    for (int in = 0; in < 2; in++) {
        NodeEntry *ne = gdb_find_node_entry(g, in ? e->target_id : e->source_id);
        if (!ne) continue;
        GV_GraphEdgeRef *arr = in ? ne->node.in_edges : ne->node.out_edges;
        size_t count = in ? ne->node.in_count : ne->node.out_count;
        GV_GdbEdgeTag *tags = count ? adj_tags(g, arr, in ? ne->node.in_cap : ne->node.out_cap) : NULL;
        for (size_t i = 0; tags && i < count; i++)
            if (arr[i].edge_id == e->edge_id) tags[i].label = gdb_intern_number(e->label);
    }
}

/** @brief Intern-table slot holding @p s, or the empty slot where it belongs. */
static size_t strtab_slot(const GV_GraphDB *g, const char *s)
{
    size_t mask = g->strtab_cap - 1, h = hash_str(s) & mask;
    while (g->strtab[h] && strcmp(g->strtab[h], s) != 0) h = (h + 1) & mask;
    return h;
}

char *gdb_intern(GV_GraphDB *g, const char *s)
{
    if (g->strtab_last && strcmp(g->strtab_last, s) == 0) return g->strtab_last;
    if ((g->strtab_count + 1) * 2 > g->strtab_cap) {
        size_t ncap = g->strtab_cap ? g->strtab_cap * 2 : 16;
        char **old = g->strtab;
        size_t ocap = g->strtab_cap;
        char **names = ncap <= UINT32_MAX ? (char **)gv_realloc((void *)g->strtab_names, ncap / 2 * sizeof(char *)) : NULL;
        if (names) g->strtab_names = names;
        g->strtab = names ? (char **)gv_calloc(ncap, sizeof(char *)) : NULL;
        if (!g->strtab) {
            g->strtab = old;
            return NULL;
        }
        g->strtab_cap = ncap;
        for (size_t i = 0; i < ocap; i++)
            if (old[i]) g->strtab[strtab_slot(g, old[i])] = old[i];
        gv_free(old);
    }
    size_t h = strtab_slot(g, s);
    if (!g->strtab[h]) {
        size_t len = strlen(s) + 1;
        uint32_t number = (uint32_t)g->strtab_count;
        char *d = (char *)gv_alloc(sizeof(number) + len);
        if (!d) return NULL;
        memcpy(d, &number, sizeof(number));
        memcpy(d + sizeof(number), s, len);
        g->strtab[h] = g->strtab_names[g->strtab_count++] = d + sizeof(number);
    }
    g->strtab_last = g->strtab[h];
    g->strtab_last_len = strlen(g->strtab_last);
    return g->strtab[h];
}

uint32_t gdb_label_number(const GV_GraphDB *g, const char *s)
{
    size_t h = g->strtab_cap ? strtab_slot(g, s) : 0;
    return g->strtab_cap && g->strtab[h] ? gdb_intern_number(g->strtab[h]) : GV_GDB_NO_LABEL;
}

/** @brief Free @p p unless it is one of @p g's interned strings. */
static void gdb_str_free(const GV_GraphDB *g, char *p)
{
    if (!p) return;
    if (g->strtab_cap && g->strtab[strtab_slot(g, p)] == p) return;
    gv_free(p);
}

/** @brief Free an owned label array; a borrowed one (cap 0, see ::gdb_labels_borrow) owns nothing. */
static void free_labels(const GV_GraphDB *g, char **labels, size_t count, size_t cap)
{
    if (cap == 0) return;
    for (size_t i = 0; i < count; i++) gdb_str_free(g, labels[i]);
    gv_free(labels);
}

static void free_node_internals(const GV_GraphDB *g, GV_GraphNode *node)
{
    gdb_str_free(g, node->label);
    free_labels(g, node->labels, node->label_count, node->label_cap);
    gdb_prop_list_free(node->properties);
    if (node->out_cap) gv_free(node->out_edges);
    if (node->in_cap) gv_free(node->in_edges);
}

static void free_edge_internals(const GV_GraphDB *g, GV_GraphEdge *edge)
{
    gdb_str_free(g, edge->label);
    free_labels(g, edge->labels, edge->label_count, edge->label_cap);
    gdb_prop_list_free(edge->properties);
}

static int remove_edge_internal(GV_GraphDB *g, uint64_t edge_id)
{
    EdgeEntry *e = gdb_find_edge_entry(g, edge_id);
    if (!e) return -1;

    NodeEntry *src = gdb_find_node_entry(g, e->edge.source_id);
    if (src) {
        adj_remove(g, &src->node, 0, edge_id);
    }

    NodeEntry *tgt = gdb_find_node_entry(g, e->edge.target_id);
    if (tgt) {
        adj_remove(g, &tgt->node, 1, edge_id);
    }

    edge_unlink(g, e);
    prop_hooks_remove_all(g, 1, edge_id, e->edge.labels, e->edge.label_count,
                          e->edge.properties);
    gdb_edge_pool_free(g, e);
    g->edge_count--;
    return 0;
}


int gdb_node_insert_locked(GV_GraphDB *g, uint64_t id, const char *label)
{
    if (id == 0 || gdb_find_node_entry(g, id)) return -1;
    if (insert_node_with_id(g, id, label) != 0) return -1;
    g->mutation_count++;
    gdb_journal_break_locked(g);
    return 0;
}

int gdb_node_remove_locked(GV_GraphDB *g, uint64_t id)
{
    if (graph_remove_node_internal(g, id) != 0) return -1;
    g->mutation_count++;
    gdb_journal_break_locked(g);
    return 0;
}

int gdb_edge_insert_locked(GV_GraphDB *g, uint64_t id, uint64_t src, uint64_t dst,
                           const char *label, float weight)
{
    if (id == 0 || gdb_find_edge_entry(g, id)) return -1;
    if (insert_edge_with_id(g, id, src, dst, label, weight) != 0) return -1;
    g->mutation_count++;
    journal_edge_locked(g, src, dst, 0);
    return 0;
}

int gdb_edge_remove_locked(GV_GraphDB *g, uint64_t id)
{
    EdgeEntry *e = gdb_find_edge_entry(g, id);
    if (!e) return -1;
    uint64_t src = e->edge.source_id, dst = e->edge.target_id;
    if (remove_edge_internal(g, id) != 0) return -1;
    g->mutation_count++;
    journal_edge_locked(g, src, dst, 1);
    return 0;
}

int gdb_edge_retarget_locked(GV_GraphDB *g, uint64_t id, uint64_t src, uint64_t dst)
{
    EdgeEntry *e = gdb_find_edge_entry(g, id);
    if (!e) return -1;
    NodeEntry *ns = gdb_find_node_entry(g, src);
    NodeEntry *nt = gdb_find_node_entry(g, dst);
    if ((ns ? adj_reserve(g, &ns->node, 0) : gdb_loose_add(g, src, id)) != 0 ||
        (nt ? adj_reserve(g, &nt->node, 1) : gdb_loose_add(g, dst, id)) != 0)
        return -1;
    NodeEntry *os = gdb_find_node_entry(g, e->edge.source_id);
    NodeEntry *ot = gdb_find_node_entry(g, e->edge.target_id);
    GV_GdbEdgeTag tag = {gdb_intern_number(e->edge.label), e->edge.weight};
    e->dirty = 1;
    if (os) adj_remove(g, &os->node, 0, id);
    if (ot) adj_remove(g, &ot->node, 1, id);
    e->edge.source_id = src;
    e->edge.target_id = dst;
    if (ns) gdb_adj_add(g, &ns->node, 0, id, dst, tag);
    if (nt) gdb_adj_add(g, &nt->node, 1, id, src, tag);
    g->mutation_count++;
    gdb_journal_break_locked(g);
    return 0;
}

/** @brief Set a property on a node or edge (write lock held), keeping schema and index state in step. */
static int entity_prop_set_locked(GV_GraphDB *g, int is_edge, uint64_t id, const char *key,
                                  GV_PropValue v)
{
    GV_GraphProp **head;
    size_t *count;
    char **labels;
    size_t nl;
    NodeEntry *ne = (!is_edge && key) ? gdb_find_node_entry(g, id) : NULL;
    EdgeEntry *ee = (is_edge && key) ? gdb_find_edge_entry(g, id) : NULL;
    if ((!ne && !ee) || (v.type == GV_PROP_STRING && !v.as.s)) { gv_prop_free(&v); return -1; }
    if (ne) { head = &ne->node.properties; count = &ne->node.prop_count;
              labels = ne->node.labels; nl = ne->node.label_count; }
    else    { head = &ee->edge.properties; count = &ee->edge.prop_count;
              labels = ee->edge.labels; nl = ee->edge.label_count; }
    if (ne) ne->dirty = 1;
    else ee->dirty = 1;
    GV_GraphProp *old = gdb_prop_find(*head, key);
    if (old) prop_hooks(g, is_edge, id, labels, nl, key, &old->value, NULL);
    int rc = set_prop_typed(head, count, key, v);
    if (rc == 0) {
        GV_GraphProp *np = gdb_prop_find(*head, key);
        if (np) prop_hooks(g, is_edge, id, labels, nl, key, NULL, &np->value);
        g->mutation_count++;
    }
    return rc;
}

/** @brief Remove a property from a node or edge (write lock held), keeping schema and index state in step. */
static int entity_prop_remove_locked(GV_GraphDB *g, int is_edge, uint64_t id, const char *key)
{
    NodeEntry *ne = (!is_edge && key) ? gdb_find_node_entry(g, id) : NULL;
    EdgeEntry *ee = (is_edge && key) ? gdb_find_edge_entry(g, id) : NULL;
    if (!ne && !ee) return -1;
    GV_GraphProp **head = ne ? &ne->node.properties : &ee->edge.properties;
    size_t *count = ne ? &ne->node.prop_count : &ee->edge.prop_count;
    GV_GraphProp *old = gdb_prop_find(*head, key);
    if (!old) return -1;
    if (ne) ne->dirty = 1;
    else ee->dirty = 1;
    prop_hooks(g, is_edge, id, ne ? ne->node.labels : ee->edge.labels,
               ne ? ne->node.label_count : ee->edge.label_count, key, &old->value, NULL);
    remove_prop(head, count, key);
    g->mutation_count++;
    return 0;
}

int gdb_node_prop_set_locked(GV_GraphDB *g, uint64_t id, const char *key, GV_PropValue v)
{
    return entity_prop_set_locked(g, 0, id, key, v);
}

int gdb_edge_prop_set_locked(GV_GraphDB *g, uint64_t id, const char *key, GV_PropValue v)
{
    return entity_prop_set_locked(g, 1, id, key, v);
}

int gdb_node_prop_remove_locked(GV_GraphDB *g, uint64_t id, const char *key)
{
    return entity_prop_remove_locked(g, 0, id, key);
}

int gdb_edge_prop_remove_locked(GV_GraphDB *g, uint64_t id, const char *key)
{
    return entity_prop_remove_locked(g, 1, id, key);
}

uint64_t *gdb_collect_all_node_ids(const GV_GraphDB *g, size_t *out_count)
{
    if (g->node_count == 0) {
        *out_count = 0;
        return NULL;
    }
    uint64_t *ids = (uint64_t *)gv_alloc(g->node_count * sizeof(uint64_t));
    if (!ids) {
        *out_count = 0;
        return NULL;
    }
    size_t idx = 0;
    gdb_base_lock(g);
    for (size_t b = 0; b < g->node_bucket_count; b++) {
        NodeEntry *e = g->node_buckets[b];
        while (e) {
            if (idx < g->node_count) {
                ids[idx++] = e->node.node_id;
            }
            e = e->next;
        }
    }
    idx += gdb_base_node_ids(g, ids + idx, g->node_count - idx);
    gdb_base_unlock(g);
    *out_count = idx;
    return ids;
}


uint64_t graph_version(const GV_GraphDB *g)
{
    if (!g) return 0;
    graph_read_lock(g);
    uint64_t v = g->mutation_count;
    graph_read_unlock(g);
    return v;
}

int graph_edge_deltas_since(const GV_GraphDB *g, uint64_t since_version,
                            GV_GraphEdgeDelta *out, size_t cap,
                            size_t *out_len)
{
    if (!g || !out_len) return -1;
    *out_len = 0;
    graph_read_lock(g);
    if (g->journal_base_version > since_version) {
        graph_read_unlock(g);
        return -1;
    }
    size_t avail = 0;
    for (size_t i = 0; i < g->edge_journal_len; i++)
        if (g->edge_journal[i].version > since_version) avail++;
    *out_len = avail;
    if (out) {
        size_t copied = 0;
        for (size_t i = 0; i < g->edge_journal_len && copied < cap; i++) {
            if (g->edge_journal[i].version > since_version)
                out[copied++] = g->edge_journal[i];
        }
    }
    graph_read_unlock(g);
    return 0;
}

GV_GraphReadTxn *graph_read_txn_begin(GV_GraphDB *g)
{
    if (!g) return NULL;
    GV_GraphReadTxn *txn =
        (GV_GraphReadTxn *)gv_calloc(1, sizeof(GV_GraphReadTxn));
    if (!txn) return NULL;
    graph_read_lock(g);
    txn->g = g;
    txn->version_at_begin = g->mutation_count;
    return txn;
}

void graph_read_txn_end(GV_GraphReadTxn *txn)
{
    if (!txn) return;
    if (txn->g) graph_read_unlock(txn->g);
    gv_free(txn);
}

uint64_t graph_read_txn_version(const GV_GraphReadTxn *txn)
{
    return txn ? txn->version_at_begin : 0;
}

const GV_GraphNode *graph_read_txn_get_node(GV_GraphReadTxn *txn,
                                            uint64_t node_id)
{
    if (!txn || !txn->g) return NULL;
    NodeEntry *e = gdb_find_node_entry(txn->g, node_id);
    return e ? &e->node : NULL;
}

const char *graph_read_txn_get_node_prop(GV_GraphReadTxn *txn,
                                         uint64_t node_id, const char *key)
{
    if (!txn || !txn->g || !key) return NULL;
    GV_PropValue v = gv_prop_null();
    return gdb_get_prop(txn->g, 0, node_id, key, &v) && v.type == GV_PROP_STRING ? v.as.s : NULL;
}

const GV_GraphEdge *graph_read_txn_get_edge(GV_GraphReadTxn *txn,
                                            uint64_t edge_id)
{
    if (!txn || !txn->g) return NULL;
    EdgeEntry *e = gdb_find_edge_entry(txn->g, edge_id);
    return e ? &e->edge : NULL;
}

/** @brief Copy up to @p max_count ids of the nodes labelled @p label (lock held); returns how many. */
static int copy_label_ids(const GV_GraphDB *g, const char *label, uint64_t *out_ids, size_t max_count)
{
    size_t n;
    const uint64_t *ids = gdb_label_ids(g, label, &n);
    if (n > max_count) n = max_count;
    if (n) memcpy(out_ids, ids, n * sizeof(*ids));
    return (int)n;
}

int graph_read_txn_find_nodes_by_label(GV_GraphReadTxn *txn, const char *label,
                                       uint64_t *out_ids, size_t max_count)
{
    if (!txn || !txn->g || !label || !out_ids) return -1;
    return copy_label_ids(txn->g, label, out_ids, max_count);
}


/** @brief Take the lock for a change and bound the records loaded so far. */
static void change_lock(GV_GraphDB *g)
{
    pthread_rwlock_wrlock(&g->rwlock);
    gdb_base_trim(g);
}

int graph_set_record_limit(GV_GraphDB *g, size_t limit)
{
    if (!g) return -1;
    pthread_rwlock_wrlock(&g->rwlock);
    g->record_limit = limit;
    gdb_base_trim(g);
    pthread_rwlock_unlock(&g->rwlock);
    return 0;
}

struct GV_GraphWriteTxn {
    GV_GraphDB *g;
    uint8_t *buf;
    size_t   len;
    size_t   cap;
    uint64_t *staged_nodes;
    char    **staged_labels;/**< Labels parallel to staged_nodes. */
    size_t   n_staged;
    size_t   cap_staged;
    uint64_t first_edge;    /**< Edges from this id on were added inside this txn. */
    GV_GdbSeen removed[2];  /**< Ids of the nodes and of the edges removed inside this txn. */
};

/** @brief Where the txn keeps the id of its new node @p id, or NULL; ids are staged in ascending order. */
static const uint64_t *gtxn_staged_node(const GV_GraphWriteTxn *t, uint64_t id)
{
    return t->n_staged ? (const uint64_t *)bsearch(&id, t->staged_nodes, t->n_staged, sizeof(id), gdb_u64_cmp) : NULL;
}

/** @brief Schema check of a staged node property set against committed or staged labels. */
static int gtxn_schema_check(const GV_GraphWriteTxn *t, int is_edge, uint64_t id,
                             const char *key, const char *value)
{
    const GV_GraphDB *g = t->g;
    if (!g->schema) return 0;
    GV_PropValue v = gv_prop_string(value);
    if (!v.as.s) return -1;
    int rc = 0;
    if (is_edge) {
        EdgeEntry *ee = gdb_find_edge_entry(g, id);
        if (ee) rc = schema_check_prop(g, 1, id, ee->edge.labels, ee->edge.label_count, key, &v);
    } else {
        NodeEntry *ne = gdb_find_node_entry(g, id);
        if (ne) {
            rc = schema_check_prop(g, 0, id, ne->node.labels, ne->node.label_count, key, &v);
        } else {
            const uint64_t *at = gtxn_staged_node(t, id);
            if (at) rc = schema_check_prop(g, 0, id, &t->staged_labels[at - t->staged_nodes], 1, key, &v);
        }
    }
    gv_prop_free(&v);
    return rc;
}

/** @brief Append one encoded record to the txn's batch and release @p b; 0 or -1. */
static int gtxn_stage(GV_GraphWriteTxn *t, GV_WalBuf *b)
{
    size_t size = gv_wal_plain_size(b), need = t->len + size;
    int rc = size > 0 ? 0 : -1;
    if (rc == 0 && need > t->cap) {
        size_t nc = t->cap ? t->cap : 256;
        while (nc < need) nc *= 2;
        uint8_t *nb = (uint8_t *)gv_realloc(t->buf, nc);
        if (nb) {
            t->buf = nb;
            t->cap = nc;
        } else {
            rc = -1;
        }
    }
    if (rc == 0) t->len += gv_wal_put_plain(t->buf + t->len, b);
    gv_wal_free(b);
    return rc;
}

GV_GraphWriteTxn *graph_write_txn_begin(GV_GraphDB *g)
{
    if (!g) return NULL;
    GV_GraphWriteTxn *t =
        (GV_GraphWriteTxn *)gv_calloc(1, sizeof(GV_GraphWriteTxn));
    if (!t) return NULL;
    change_lock(g);
    t->g = g;
    t->first_edge = g->next_edge_id;
    return t;
}

/** @brief Stage the removal of node or edge @p id and note it; 0 or -1. */
static int gtxn_stage_remove(GV_GraphWriteTxn *t, int is_edge, uint64_t id)
{
    GV_GdbSeen *s = &t->removed[is_edge];
    if ((!s->slots && gdb_seen_init(s, 0, 0) != 0) || gdb_seen_add(s, id) < 0) return -1;
    GV_WalBuf b;
    gdb_wal_enc_id(&b, is_edge ? GV_GWAL_OP_REMOVE_EDGE : GV_GWAL_OP_REMOVE_NODE, id);
    return gtxn_stage(t, &b);
}

/** @brief Whether edge @p id, @p e when it is committed, still exists after what the txn staged so far. */
static int gtxn_has_edge(const GV_GraphWriteTxn *t, uint64_t id, const EdgeEntry *e)
{
    const GV_GdbSeen *nodes = &t->removed[0], *edges = &t->removed[1];
    if (edges->slots && gdb_seen_has(edges, id)) return 0;
    if (!e) return id >= t->first_edge && id < t->g->next_edge_id;
    return !nodes->slots || (!gdb_seen_has(nodes, e->edge.source_id) && !gdb_seen_has(nodes, e->edge.target_id));
}

static void gtxn_finish(GV_GraphWriteTxn *t)
{
    if (!t) return;
    pthread_rwlock_unlock(&t->g->rwlock);
    gv_free(t->buf);
    for (size_t i = 0; i < t->n_staged; i++) gv_free(t->staged_labels[i]);
    gv_free(t->staged_labels);
    gv_free(t->staged_nodes);
    gdb_seen_free(&t->removed[0]);
    gdb_seen_free(&t->removed[1]);
    gv_free(t);
}

uint64_t graph_write_txn_add_node(GV_GraphWriteTxn *t, const char *label)
{
    if (!t || !label) return 0;
    GV_GraphDB *g = t->g;
    if (t->n_staged >= t->cap_staged) {
        size_t nc = t->cap_staged ? t->cap_staged * 2 : 8;
        uint64_t *ns = (uint64_t *)gv_realloc((void *)t->staged_nodes, nc * sizeof(uint64_t));
        if (!ns) return 0;
        t->staged_nodes = ns;
        char **nl = (char **)gv_realloc((void *)t->staged_labels, nc * sizeof(char *));
        if (!nl) return 0;
        t->staged_labels = nl;
        t->cap_staged = nc;
    }
    char *lbl = gv_dup_cstr(label);
    if (!lbl) return 0;
    uint64_t id = g->next_node_id++;
    GV_WalBuf b;
    gdb_wal_enc_add_node(&b, id, lbl);
    if (gtxn_stage(t, &b) != 0) {
        gv_free(lbl);
        return 0;
    }
    t->staged_nodes[t->n_staged] = id;
    t->staged_labels[t->n_staged++] = lbl;
    return id;
}

int graph_write_txn_remove_node(GV_GraphWriteTxn *t, uint64_t node_id)
{
    if (!t) return -1;
    if (!gdb_find_node_entry(t->g, node_id) && !gtxn_staged_node(t, node_id))
        return -1;
    return gtxn_stage_remove(t, 0, node_id);
}

uint64_t graph_write_txn_add_edge(GV_GraphWriteTxn *t, uint64_t source,
                                  uint64_t target, const char *label,
                                  float weight)
{
    if (!t || !label) return 0;
    GV_GraphDB *g = t->g;
    if ((!gdb_find_node_entry(g, source) && !gtxn_staged_node(t, source)) ||
        (!gdb_find_node_entry(g, target) && !gtxn_staged_node(t, target)))
        return 0;
    uint64_t id = g->next_edge_id++;
    GV_WalBuf b;
    gdb_wal_enc_add_edge(&b, id, source, target, label, weight);
    return gtxn_stage(t, &b) == 0 ? id : 0;
}

int graph_write_txn_remove_edge(GV_GraphWriteTxn *t, uint64_t edge_id)
{
    if (!t) return -1;
    return gtxn_stage_remove(t, 1, edge_id);
}

int graph_write_txn_set_node_prop(GV_GraphWriteTxn *t, uint64_t node_id,
                                  const char *key, const char *value)
{
    if (!t || !key || !value) return -1;
    if (!gdb_find_node_entry(t->g, node_id) && !gtxn_staged_node(t, node_id))
        return -1;
    if (gtxn_schema_check(t, 0, node_id, key, value) != 0) return -1;
    GV_WalBuf b;
    gdb_wal_enc_set_prop(&b, GV_GWAL_OP_SET_NODE_PROP, node_id, key, value);
    return gtxn_stage(t, &b);
}

int graph_write_txn_set_edge_prop(GV_GraphWriteTxn *t, uint64_t edge_id,
                                  const char *key, const char *value)
{
    if (!t || !key || !value) return -1;
    if (!gdb_find_edge_entry(t->g, edge_id)) return -1;
    if (gtxn_schema_check(t, 1, edge_id, key, value) != 0) return -1;
    GV_WalBuf b;
    gdb_wal_enc_set_prop(&b, GV_GWAL_OP_SET_EDGE_PROP, edge_id, key, value);
    return gtxn_stage(t, &b);
}

int graph_write_txn_set_edge_interval(GV_GraphWriteTxn *t, uint64_t edge_id, const GV_GraphInterval *iv)
{
    if (!t || !iv || edge_id == 0 || iv->valid_from >= iv->valid_to || iv->recorded_from >= iv->recorded_to) return -1;
    const struct { const char *key; int64_t at, none; } side[] = {
        {"valid_from", iv->valid_from, GV_GRAPH_TIME_MIN}, {"valid_to", iv->valid_to, GV_GRAPH_TIME_MAX},
        {"recorded_from", iv->recorded_from, GV_GRAPH_TIME_MIN}, {"recorded_to", iv->recorded_to, GV_GRAPH_TIME_MAX}};
    const EdgeEntry *e = gdb_find_edge_entry(t->g, edge_id);
    if (!gtxn_has_edge(t, edge_id, e)) return -1;
    for (int i = 0; e && i < 4; i++) {
        GV_PropValue v = gv_prop_int64(side[i].at);
        if (side[i].at != side[i].none &&
            schema_check_prop(t->g, 1, edge_id, e->edge.labels, e->edge.label_count, side[i].key, &v) != 0) return -1;
    }
    size_t mark = t->len;
    for (int i = 0; i < 4; i++) {
        GV_WalBuf b;
        if (side[i].at == side[i].none) gdb_wal_enc_remove_prop(&b, GV_GWAL_OP_REMOVE_EDGE_PROP, edge_id, side[i].key);
        else gdb_wal_enc_set_prop_typed(&b, GV_GWAL_OP_SET_EDGE_PROP_TYPED, edge_id, side[i].key, gv_prop_int64(side[i].at));
        if (gtxn_stage(t, &b) != 0) {
            t->len = mark;
            return -1;
        }
    }
    return 0;
}

int graph_set_edge_interval(GV_GraphDB *g, uint64_t edge_id, const GV_GraphInterval *iv)
{
    GV_GraphWriteTxn *t = graph_write_txn_begin(g);
    if (!t) return -1;
    if (gdb_find_edge_entry(g, edge_id) && graph_write_txn_set_edge_interval(t, edge_id, iv) == 0)
        return graph_write_txn_commit(t);
    graph_write_txn_abort(t);
    return -1;
}

int graph_write_txn_commit(GV_GraphWriteTxn *t)
{
    if (!t) return -1;
    GV_GraphDB *g = t->g;

    if (gdb_wal_active(g) && t->len > 0 && gv_wal_append_txn(g->wal_file, t->buf, t->len) != 0) {
        gtxn_finish(t);
        return -1;
    }

    g->wal_replaying = 1;
    size_t off = 0;
    while (off < t->len) {
        size_t used = gdb_gwal_parse_record(g, t->buf + off, t->len - off);
        if (used == 0) break;
        off += used;
    }
    g->wal_replaying = 0;
    g->mutation_count++;
    gdb_journal_break_locked(g);

    gtxn_finish(t);
    return 0;
}

void graph_write_txn_abort(GV_GraphWriteTxn *t)
{
    gtxn_finish(t);
}

static _Thread_local const GV_GraphDB *gv_rd_held_g = NULL;
static _Thread_local unsigned         gv_rd_depth   = 0;

void graph_read_lock(const GV_GraphDB *g)
{
    if (!g) return;
    if (gv_rd_held_g == g) { gv_rd_depth++; return; }
    pthread_rwlock_rdlock((pthread_rwlock_t *)&g->rwlock);
    if (gv_rd_held_g == NULL) { gv_rd_held_g = g; gv_rd_depth = 1; }
}

void graph_read_unlock(const GV_GraphDB *g)
{
    if (!g) return;
    if (gv_rd_held_g == g) {
        if (--gv_rd_depth > 0) return;
        gv_rd_held_g = NULL;
    }
    pthread_rwlock_unlock((pthread_rwlock_t *)&g->rwlock);
}

const GV_GraphNode *graph_get_node_unlocked(const GV_GraphDB *g, uint64_t node_id)
{
    if (!g) return NULL;
    NodeEntry *e = gdb_find_node_entry(g, node_id);
    return e ? &e->node : NULL;
}

const GV_GraphEdge *graph_get_edge_unlocked(const GV_GraphDB *g, uint64_t edge_id)
{
    if (!g) return NULL;
    EdgeEntry *e = gdb_find_edge_entry(g, edge_id);
    return e ? &e->edge : NULL;
}

void graph_config_init(GV_GraphDBConfig *config)
{
    if (!config) return;
    config->node_bucket_count = DEFAULT_NODE_BUCKETS;
    config->edge_bucket_count = DEFAULT_EDGE_BUCKETS;
    config->enforce_referential_integrity = 1;
}

static pthread_mutex_t g_graph_uid_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_graph_uid_next = 0;

uint64_t gdb_graph_uid(const GV_GraphDB *g)
{
    return g ? g->uid : 0;
}

GV_GraphDB *graph_create(const GV_GraphDBConfig *config)
{
    GV_GraphDBConfig cfg;
    if (config) {
        cfg = *config;
    } else {
        graph_config_init(&cfg);
    }
    if (cfg.node_bucket_count == 0) cfg.node_bucket_count = DEFAULT_NODE_BUCKETS;
    if (cfg.edge_bucket_count == 0) cfg.edge_bucket_count = DEFAULT_EDGE_BUCKETS;

    GV_GraphDB *g = (GV_GraphDB *)gv_calloc(1, sizeof(GV_GraphDB));
    if (!g) return NULL;

    g->node_bucket_count = cfg.node_bucket_count;
    g->edge_bucket_count = cfg.edge_bucket_count;
    g->enforce_referential_integrity = cfg.enforce_referential_integrity;
    g->next_node_id = 1;
    g->next_edge_id = 1;
    pthread_mutex_lock(&g_graph_uid_mu);
    g->uid = ++g_graph_uid_next;
    pthread_mutex_unlock(&g_graph_uid_mu);

    g->node_buckets = (NodeEntry **)gv_calloc(g->node_bucket_count,
                                            sizeof(NodeEntry *));
    g->edge_buckets = (EdgeEntry **)gv_calloc(g->edge_bucket_count,
                                           sizeof(EdgeEntry *));
    g->label_bucket_count = g->node_bucket_count;
    g->label_buckets = (LabelEntry **)gv_calloc(g->label_bucket_count,
                                             sizeof(LabelEntry *));
    g->record_limit = GV_GDB_RECORD_LIMIT;
    int have_mu = g->node_buckets && g->edge_buckets && g->label_buckets && pthread_mutex_init(&g->pr_mu, NULL) == 0;
    if (!have_mu || pthread_rwlock_init(&g->rwlock, NULL) != 0) {
        if (have_mu) pthread_mutex_destroy(&g->pr_mu);
        gv_free(g->node_buckets);
        gv_free(g->edge_buckets);
        gv_free(g->label_buckets);
        gv_free(g);
        return NULL;
    }
    return g;
}

void graph_destroy(GV_GraphDB *g)
{
    if (!g) return;

    gv_csr_cache_forget(g->uid);

    for (struct NodeSlab *ns = g->node_slabs; ns; ) {
        struct NodeSlab *next = ns->next;
        for (size_t i = 0; i < ns->used; i++)
            if (ns->slots[i].in_use) {
                NodeEntry *ne = &ns->slots[i];
                if (ne->ext && g->on_node_free) g->on_node_free(g->hook_ctx, &ne->node, ne->ext);
                free_node_internals(g, &ne->node);
            }
        gv_free(ns);
        ns = next;
    }
    gv_free(g->node_buckets);

    for (struct EdgeSlab *es = g->edge_slabs; es; ) {
        struct EdgeSlab *next = es->next;
        for (size_t i = 0; i < es->used; i++)
            if (es->slots[i].in_use) {
                EdgeEntry *ee = &es->slots[i];
                if (ee->ext && g->on_edge_free) g->on_edge_free(g->hook_ctx, &ee->edge, ee->ext);
                free_edge_internals(g, &ee->edge);
            }
        gv_free(es);
        es = next;
    }
    gv_free(g->edge_buckets);

    gv_free(g->edge_journal);
    g->edge_journal = NULL;

    for (size_t b = 0; b < g->label_bucket_count; b++) {
        LabelEntry *e = g->label_buckets[b];
        while (e) {
            LabelEntry *next = e->next;
            gv_free(e->label);
            if (e->cap) gv_free(e->ids);
            gdb_ids_slots_free(&e->at);
            gv_free(e);
            e = next;
        }
    }
    gv_free(g->label_buckets);

    for (size_t i = 0; i < g->strtab_count; i++) gv_free(g->strtab_names[i] - sizeof(uint32_t));
    gv_free((void *)g->strtab_names);
    gv_free((void *)g->strtab);

    gdb_base_free(g);
    gv_free(g->loose);
    gv_id_map_free(&g->loose_at);
    gdb_graph_wal_close(g);
    pidx_drop(g);
    gv_free(g->pr_ids);
    gv_free(g->pr_scores);

    pthread_mutex_destroy(&g->pr_mu);
    pthread_rwlock_destroy(&g->rwlock);
    gv_free(g);
}

/** @brief Write-ahead then insert node @p id (write lock held). Returns @p id, or 0 on failure. */
static uint64_t add_node_logged(GV_GraphDB *g, uint64_t id, const char *label)
{
    if (gdb_wal_active(g)) {
        GV_WalBuf b;
        gdb_wal_enc_add_node(&b, id, label);
        if (gwal_commit(g, &b) != 0) return 0;
    }
    if (gdb_node_insert_locked(g, id, label) != 0) {
        if (id >= g->next_node_id) g->next_node_id = id + 1;
        (void)gwal_log_id(g, GV_GWAL_OP_REMOVE_NODE, id);
        return 0;
    }
    return id;
}

uint64_t graph_add_node(GV_GraphDB *g, const char *label)
{
    if (!g || !label) return 0;

    change_lock(g);
    uint64_t id = add_node_logged(g, g->next_node_id, label);
    pthread_rwlock_unlock(&g->rwlock);
    return id;
}

uint64_t graph_add_node_with_id(GV_GraphDB *g, uint64_t node_id, const char *label)
{
    if (!g || !label || node_id == 0) return 0;

    change_lock(g);
    uint64_t id = gdb_find_node_entry(g, node_id) ? 0
                                              : add_node_logged(g, node_id, label);
    pthread_rwlock_unlock(&g->rwlock);
    return id;
}

static int graph_remove_node_internal(GV_GraphDB *g, uint64_t node_id)
{
    NodeEntry *ne = gdb_find_node_entry(g, node_id);
    if (!ne) {
        return -1;
    }

    while (ne->node.out_count > 0) {
        uint64_t eid = ne->node.out_edges[0].edge_id;
        if (remove_edge_internal(g, eid) != 0) adj_remove(g, &ne->node, 0, eid);
    }

    while (ne->node.in_count > 0) {
        uint64_t eid = ne->node.in_edges[0].edge_id;
        if (remove_edge_internal(g, eid) != 0) adj_remove(g, &ne->node, 1, eid);
    }

    for (size_t i = 0; i < ne->node.label_count; i++)
        label_index_remove(g, ne->node.labels[i], node_id);
    if (ne->node.label_count == 0 && ne->node.label)
        label_index_remove(g, ne->node.label, node_id);
    prop_hooks_remove_all(g, 0, node_id, ne->node.labels, ne->node.label_count, ne->node.properties);
    node_unlink(g, ne);
    gdb_node_pool_free(g, ne);
    g->node_count--;
    return 0;
}

int graph_remove_node(GV_GraphDB *g, uint64_t node_id)
{
    if (!g) return -1;

    change_lock(g);
    int rc = -1;
    if (gdb_find_node_entry(g, node_id) &&
        gwal_log_id(g, GV_GWAL_OP_REMOVE_NODE, node_id) == 0)
        rc = gdb_node_remove_locked(g, node_id);
    pthread_rwlock_unlock(&g->rwlock);
    return rc;
}

const GV_GraphNode *graph_get_node(const GV_GraphDB *g, uint64_t node_id)
{
    if (!g) return NULL;

    graph_read_lock(g);
    const GV_GraphNode *result = graph_get_node_unlocked(g, node_id);
    graph_read_unlock(g);
    return result;
}

/** @brief Log (when attached) then apply a property set/remove on a node or edge; takes ownership of @p v. */
static int prop_mutate(GV_GraphDB *g, int is_edge, uint64_t id, const char *key,
                       GV_PropValue *v)
{
    change_lock(g);
    NodeEntry *ne = is_edge ? NULL : gdb_find_node_entry(g, id);
    EdgeEntry *ee = is_edge ? gdb_find_edge_entry(g, id) : NULL;
    int rc = (ne || ee) ? 0 : -1;
    if (rc == 0 && g->schema)
        rc = schema_check_prop(g, is_edge, id, ne ? ne->node.labels : ee->edge.labels,
                               ne ? ne->node.label_count : ee->edge.label_count, key, v);
    if (rc == 0 && gdb_wal_active(g)) {
        GV_WalBuf b;
        if (!v)
            gdb_wal_enc_remove_prop(&b, is_edge ? GV_GWAL_OP_REMOVE_EDGE_PROP
                                                : GV_GWAL_OP_REMOVE_NODE_PROP, id, key);
        else if (v->type == GV_PROP_STRING)
            gdb_wal_enc_set_prop(&b, is_edge ? GV_GWAL_OP_SET_EDGE_PROP
                                             : GV_GWAL_OP_SET_NODE_PROP, id, key, v->as.s);
        else
            gdb_wal_enc_set_prop_typed(&b, is_edge ? GV_GWAL_OP_SET_EDGE_PROP_TYPED
                                                   : GV_GWAL_OP_SET_NODE_PROP_TYPED, id, key, *v);
        rc = gwal_commit(g, &b);
    }
    if (rc == 0) {
        if (!v) rc = is_edge ? gdb_edge_prop_remove_locked(g, id, key)
                             : gdb_node_prop_remove_locked(g, id, key);
        else    rc = is_edge ? gdb_edge_prop_set_locked(g, id, key, *v)
                             : gdb_node_prop_set_locked(g, id, key, *v);
    } else if (v) {
        gv_prop_free(v);
    }
    pthread_rwlock_unlock(&g->rwlock);
    return rc;
}

int graph_set_node_prop(GV_GraphDB *g, uint64_t node_id,
                           const char *key, const char *value)
{
    if (!g || !key || !value) return -1;
    GV_PropValue v = gv_prop_string(value);
    return prop_mutate(g, 0, node_id, key, &v);
}

/** @brief Property value borrowed from the graph, null when absent. */
static GV_PropValue get_prop(const GV_GraphDB *g, int is_edge, uint64_t id, const char *key)
{
    GV_PropValue r = gv_prop_null();
    if (!g || !key) return r;
    graph_read_lock(g);
    (void)gdb_get_prop(g, is_edge, id, key, &r);
    graph_read_unlock(g);
    return r;
}

const char *graph_get_node_prop(const GV_GraphDB *g, uint64_t node_id,
                                   const char *key)
{
    GV_PropValue v = get_prop(g, 0, node_id, key);
    return v.type == GV_PROP_STRING ? v.as.s : NULL;
}

/** @brief Owned copy of a text property of a node or edge, or NULL. */
static char *copy_prop(const GV_GraphDB *g, int is_edge, uint64_t id, const char *key)
{
    if (!g || !key) return NULL;
    GV_PropValue v = gv_prop_null();
    graph_read_lock(g);
    char *s = gdb_get_prop(g, is_edge, id, key, &v) && v.type == GV_PROP_STRING ? gv_dup_cstr(v.as.s) : NULL;
    graph_read_unlock(g);
    return s;
}

char *graph_copy_node_prop(const GV_GraphDB *g, uint64_t node_id, const char *key)
{
    return copy_prop(g, 0, node_id, key);
}

char *graph_copy_edge_prop(const GV_GraphDB *g, uint64_t edge_id, const char *key)
{
    return copy_prop(g, 1, edge_id, key);
}

char *graph_copy_node_label(const GV_GraphDB *g, uint64_t node_id)
{
    if (!g) return NULL;
    graph_read_lock(g);
    const NodeEntry *e = gdb_find_node_entry(g, node_id);
    char *s = e ? gv_dup_cstr(e->node.label) : NULL;
    graph_read_unlock(g);
    return s;
}

int graph_copy_edge(const GV_GraphDB *g, uint64_t edge_id, uint64_t *source, uint64_t *target, float *weight, char **label)
{
    if (!g) return -1;
    graph_read_lock(g);
    const EdgeEntry *e = gdb_find_edge_entry(g, edge_id);
    char *s = e && label ? gv_dup_cstr(e->edge.label) : NULL;
    int rc = e && (s || !label) ? 0 : -1;
    if (rc == 0 && source) *source = e->edge.source_id;
    if (rc == 0 && target) *target = e->edge.target_id;
    if (rc == 0 && weight) *weight = e->edge.weight;
    if (rc == 0 && label) *label = s;
    graph_read_unlock(g);
    return rc;
}

int graph_find_nodes_by_label(const GV_GraphDB *g, const char *label,
                                 uint64_t *out_ids, size_t max_count)
{
    if (!g || !label || !out_ids) return -1;

    graph_read_lock(g);
    int count = copy_label_ids(g, label, out_ids, max_count);
    graph_read_unlock(g);
    return count;
}

uint64_t graph_add_edge(GV_GraphDB *g, uint64_t source, uint64_t target,
                           const char *label, float weight)
{
    if (!g || !label) return 0;

    change_lock(g);
    if (g->enforce_referential_integrity &&
        (!gdb_find_node_entry(g, source) || !gdb_find_node_entry(g, target))) {
        pthread_rwlock_unlock(&g->rwlock);
        return 0;
    }

    uint64_t id = g->next_edge_id;
    if (gdb_wal_active(g)) {
        GV_WalBuf b;
        gdb_wal_enc_add_edge(&b, id, source, target, label, weight);
        if (gwal_commit(g, &b) != 0) {
            pthread_rwlock_unlock(&g->rwlock);
            return 0;
        }
    }
    if (gdb_edge_insert_locked(g, id, source, target, label, weight) != 0) {
        if (id >= g->next_edge_id) g->next_edge_id = id + 1;
        (void)gwal_log_id(g, GV_GWAL_OP_REMOVE_EDGE, id);
        id = 0;
    }
    pthread_rwlock_unlock(&g->rwlock);
    return id;
}

int graph_remove_edge(GV_GraphDB *g, uint64_t edge_id)
{
    if (!g) return -1;

    change_lock(g);
    int rc = -1;
    if (gdb_find_edge_entry(g, edge_id) &&
        gwal_log_id(g, GV_GWAL_OP_REMOVE_EDGE, edge_id) == 0)
        rc = gdb_edge_remove_locked(g, edge_id);
    pthread_rwlock_unlock(&g->rwlock);
    return rc;
}

const GV_GraphEdge *graph_get_edge(const GV_GraphDB *g, uint64_t edge_id)
{
    if (!g) return NULL;

    graph_read_lock(g);
    const GV_GraphEdge *result = graph_get_edge_unlocked(g, edge_id);
    graph_read_unlock(g);
    return result;
}

int graph_set_edge_prop(GV_GraphDB *g, uint64_t edge_id,
                           const char *key, const char *value)
{
    if (!g || !key || !value) return -1;
    GV_PropValue v = gv_prop_string(value);
    return prop_mutate(g, 1, edge_id, key, &v);
}

const char *graph_get_edge_prop(const GV_GraphDB *g, uint64_t edge_id,
                                   const char *key)
{
    GV_PropValue v = get_prop(g, 1, edge_id, key);
    return v.type == GV_PROP_STRING ? v.as.s : NULL;
}

void gdb_labels_borrow(char **legacy, char ***labels, size_t *count, size_t *cap)
{
    *labels = legacy;
    *count = 1;
    *cap = 0;
}

/** @brief Nonzero when @p label is in the label array. */
static int labels_contain(char *const *labels, size_t count, const char *label)
{
    for (size_t i = 0; i < count; i++)
        if (strcmp(labels[i], label) == 0) return 1;
    return 0;
}

int gdb_labels_add(char ***labels, size_t *count, size_t *cap, const char *label)
{
    if (labels_contain(*labels, *count, label)) return 1;
    if (gv_array_reserve(labels, sizeof(**labels), *count, cap) != 0) return -1;
    char *dup = gv_dup_cstr(label);
    if (!dup) return -1;
    (*labels)[(*count)++] = dup;
    return 0;
}

/** @brief Point the single-label field at the interned labels[0]; -1 on OOM (old value kept). */
static int sync_legacy_label(GV_GraphDB *g, char **label, char **labels, size_t count)
{
    if (count == 0 || strcmp(*label, labels[0]) == 0) return 0;
    char *s = gdb_intern(g, labels[0]);
    if (!s) return -1;
    *label = s;
    return 0;
}

/** @brief Remove a label, keeping order so labels[0] stays primary. @return 0 on success, -1 if absent. */
static int labels_remove(const GV_GraphDB *g, char **labels, size_t *count, const char *label)
{
    for (size_t i = 0; i < *count; i++) {
        if (strcmp(labels[i], label) == 0) {
            gdb_str_free(g, labels[i]);
            memmove(&labels[i], &labels[i + 1], (*count - i - 1) * sizeof(char *));
            (*count)--;
            return 0;
        }
    }
    return -1;
}

int gdb_label_mutate_locked(GV_GraphDB *g, int is_edge, int add, uint64_t id, const char *label)
{
    char ***labels;
    char **legacy;
    size_t *count, *cap;
    const GV_GraphProp *props;
    if (is_edge) {
        EdgeEntry *e = gdb_find_edge_entry(g, id);
        if (!e) return -1;
        e->dirty = 1;
        labels = &e->edge.labels; count = &e->edge.label_count; cap = &e->edge.label_cap;
        legacy = &e->edge.label; props = e->edge.properties;
    } else {
        NodeEntry *e = gdb_find_node_entry(g, id);
        if (!e) return -1;
        e->dirty = 1;
        labels = &e->node.labels; count = &e->node.label_count; cap = &e->node.label_cap;
        legacy = &e->node.label; props = e->node.properties;
    }
    if (add) {
        if (labels_contain(*labels, *count, label)) return -1;
        if (!is_edge && gdb_label_index_add(g, label, id) != 0) return -1;
        if (gdb_labels_add(labels, count, cap, label) != 0) {
            if (!is_edge) label_index_remove(g, label, id);
            return -1;
        }
    } else {
        if (*count <= 1 || !labels_contain(*labels, *count, label)) return -1;
        labels_remove(g, *labels, count, label);
        if (sync_legacy_label(g, legacy, *labels, *count) != 0) {
            gdb_labels_add(labels, count, cap, label);
            return -1;
        }
        if (is_edge) adj_retag(g, &gdb_find_edge_entry(g, id)->edge);
        else label_index_remove(g, label, id);
    }
    schema_label_changed(g, is_edge, add, id, props, label);
    g->mutation_count++;
    if (is_edge) gdb_journal_break_locked(g);
    return 0;
}

/** @brief Validate, write ahead and apply a label add/remove on a node or edge. */
static int label_mutate(GV_GraphDB *g, int is_edge, int add, uint64_t id, const char *label)
{
    if (!g || !label) return -1;
    change_lock(g);
    int rc = -1;
    char **labels = NULL;
    size_t count = 0;
    const GV_GraphProp *props = NULL;
    size_t prop_count = 0;
    if (is_edge) {
        EdgeEntry *e = gdb_find_edge_entry(g, id);
        if (e) { labels = e->edge.labels; count = e->edge.label_count;
                 props = e->edge.properties; prop_count = e->edge.prop_count; rc = 0; }
    } else {
        NodeEntry *e = gdb_find_node_entry(g, id);
        if (e) { labels = e->node.labels; count = e->node.label_count;
                 props = e->node.properties; prop_count = e->node.prop_count; rc = 0; }
    }
    if (rc == 0) {
        int present = labels_contain(labels, count, label);
        if (add ? present : (!present || count <= 1)) rc = -1;
    }
    if (rc == 0 && add &&
        schema_check_label_add(g, is_edge, id, props, prop_count, label) != 0)
        rc = -1;
    if (rc == 0 && gdb_wal_active(g)) {
        uint8_t op = is_edge ? (add ? GV_GWAL_OP_ADD_EDGE_LABEL : GV_GWAL_OP_REMOVE_EDGE_LABEL)
                             : (add ? GV_GWAL_OP_ADD_NODE_LABEL : GV_GWAL_OP_REMOVE_NODE_LABEL);
        GV_WalBuf b;
        gdb_wal_enc_id(&b, op, id);
        gv_wal_put_str(&b, label);
        rc = gwal_commit(g, &b);
    }
    if (rc == 0) rc = gdb_label_mutate_locked(g, is_edge, add, id, label);
    pthread_rwlock_unlock(&g->rwlock);
    return rc;
}

int graph_node_add_label(GV_GraphDB *g, uint64_t node_id, const char *label)
{
    return label_mutate(g, 0, 1, node_id, label);
}

int graph_node_remove_label(GV_GraphDB *g, uint64_t node_id, const char *label)
{
    return label_mutate(g, 0, 0, node_id, label);
}

int graph_node_has_label(const GV_GraphNode *node, const char *label)
{
    if (!node || !label) return 0;
    if (labels_contain(node->labels, node->label_count, label)) return 1;
    return node->label && strcmp(node->label, label) == 0 ? 1 : 0;
}

int graph_edge_add_label(GV_GraphDB *g, uint64_t edge_id, const char *label)
{
    return label_mutate(g, 1, 1, edge_id, label);
}

int graph_edge_remove_label(GV_GraphDB *g, uint64_t edge_id, const char *label)
{
    return label_mutate(g, 1, 0, edge_id, label);
}

static int set_scalar_prop(GV_GraphDB *g, int is_edge, uint64_t id, const char *key, GV_PropValue v)
{
    return g && key ? prop_mutate(g, is_edge, id, key, &v) : -1;
}

int graph_set_node_prop_int64(GV_GraphDB *g, uint64_t node_id,
                               const char *key, int64_t value)
{ return set_scalar_prop(g, 0, node_id, key, gv_prop_int64(value)); }

int graph_set_node_prop_float64(GV_GraphDB *g, uint64_t node_id,
                                 const char *key, double value)
{ return set_scalar_prop(g, 0, node_id, key, gv_prop_float64(value)); }

int graph_set_node_prop_bool(GV_GraphDB *g, uint64_t node_id,
                              const char *key, int value)
{ return set_scalar_prop(g, 0, node_id, key, gv_prop_bool(value)); }

int graph_set_edge_prop_int64(GV_GraphDB *g, uint64_t edge_id,
                               const char *key, int64_t value)
{ return set_scalar_prop(g, 1, edge_id, key, gv_prop_int64(value)); }

int graph_set_edge_prop_float64(GV_GraphDB *g, uint64_t edge_id,
                                 const char *key, double value)
{ return set_scalar_prop(g, 1, edge_id, key, gv_prop_float64(value)); }

int graph_set_edge_prop_bool(GV_GraphDB *g, uint64_t edge_id,
                              const char *key, int value)
{ return set_scalar_prop(g, 1, edge_id, key, gv_prop_bool(value)); }

int64_t graph_get_node_prop_int64(const GV_GraphDB *g, uint64_t node_id,
                                   const char *key, int64_t fallback)
{
    GV_PropValue v = get_prop(g, 0, node_id, key);
    return v.type == GV_PROP_INT64 ? v.as.i : fallback;
}

double graph_get_node_prop_float64(const GV_GraphDB *g, uint64_t node_id,
                                    const char *key, double fallback)
{
    GV_PropValue v = get_prop(g, 0, node_id, key);
    return v.type == GV_PROP_FLOAT64 ? v.as.f : fallback;
}

int graph_get_node_prop_bool(const GV_GraphDB *g, uint64_t node_id,
                              const char *key, int fallback)
{
    GV_PropValue v = get_prop(g, 0, node_id, key);
    return v.type == GV_PROP_BOOL ? v.as.b : fallback;
}

int64_t graph_get_edge_prop_int64(const GV_GraphDB *g, uint64_t edge_id,
                                   const char *key, int64_t fallback)
{
    GV_PropValue v = get_prop(g, 1, edge_id, key);
    return v.type == GV_PROP_INT64 ? v.as.i : fallback;
}

double graph_get_edge_prop_float64(const GV_GraphDB *g, uint64_t edge_id,
                                    const char *key, double fallback)
{
    GV_PropValue v = get_prop(g, 1, edge_id, key);
    return v.type == GV_PROP_FLOAT64 ? v.as.f : fallback;
}

int graph_get_edge_prop_bool(const GV_GraphDB *g, uint64_t edge_id,
                              const char *key, int fallback)
{
    GV_PropValue v = get_prop(g, 1, edge_id, key);
    return v.type == GV_PROP_BOOL ? v.as.b : fallback;
}

/** Nodes found so far whose value lies between two bounds of its type. */
typedef struct {
    GV_PropValue min, max;
    uint64_t *ids;
    size_t n, cap;
} PropScan;

static int prop_in_range(void *ctx, uint64_t id, const GV_PropValue *v)
{
    PropScan *s = (PropScan *)ctx;
    if (v->type != s->min.type || gv_prop_compare(*v, s->min) < 0 || gv_prop_compare(*v, s->max) > 0) return 0;
    s->ids[s->n++] = id;
    return s->n == s->cap;
}

/** A property being indexed, and whether that failed. */
typedef struct {
    GV_GraphPropIndex *index;
    const char *key;
    int rc;
} PropBuild;

static int prop_index_one(void *ctx, uint64_t id, const GV_PropValue *v)
{
    PropBuild *b = (PropBuild *)ctx;
    b->rc = graph_prop_index_add_node(b->index, b->key, *v, id) == 0 ? 0 : -1;
    return b->rc;
}

int graph_find_nodes_by_prop(const GV_GraphDB *g, const char *key,
                             GV_PropValue min_val, GV_PropValue max_val,
                             uint64_t *out_ids, size_t max_count)
{
    if (!g || !key || !out_ids) return -1;
    graph_read_lock(g);
    int count = 0;
    if (min_val.type != GV_PROP_NULL && min_val.type == max_val.type && pidx_has_key(g, key)) {
        int nan = min_val.type == GV_PROP_FLOAT64 && isnan(min_val.as.f);
        count = !nan && gv_prop_compare(min_val, max_val) == 0
                    ? graph_prop_index_find_exact(g->prop_index, key, min_val, out_ids, max_count)
                    : graph_prop_index_find_range(g->prop_index, key, min_val, max_val, out_ids, max_count);
        graph_read_unlock(g);
        return count;
    }
    PropScan scan = {min_val, max_val, out_ids, 0, max_count};
    if (max_count > 0) gdb_each_node_prop(g, key, prop_in_range, &scan);
    count = (int)scan.n;
    graph_read_unlock(g);
    return count;
}

int graph_index_node_prop(GV_GraphDB *g, const char *key)
{
    if (!g || !key) return -1;
    change_lock(g);
    int rc = 0;
    if (!pidx_has_key(g, key)) {
        char **keys = (char **)gv_realloc((void *)g->prop_index_keys,
                                          (g->prop_index_nkeys + 1) * sizeof(char *));
        if (keys) g->prop_index_keys = keys;
        char *dup = keys ? gv_dup_cstr(key) : NULL;
        if (!g->prop_index && dup) g->prop_index = graph_prop_index_create();
        if (!dup || !g->prop_index) {
            gv_free(dup);
            rc = -1;
        } else {
            g->prop_index_keys[g->prop_index_nkeys++] = dup;
            PropBuild build = {g->prop_index, dup, 0};
            gdb_each_node_prop(g, dup, prop_index_one, &build);
            rc = build.rc;
            if (rc != 0) pidx_drop(g);
        }
    }
    pthread_rwlock_unlock(&g->rwlock);
    return rc;
}

/** @brief Register (or with @p undo release) unique values of one entity; -1 on a conflict. */
static int schema_attach_entity(GV_GraphSchema *s, int is_edge, uint64_t id,
                                char *const *labels, size_t nl, const GV_GraphProp *props,
                                int undo)
{
    int is_node = !is_edge;
    for (size_t i = 0; i < nl; i++)
        for (const GV_GraphProp *p = props; p; p = p->next) {
            if (!undo && graph_schema_validate_prop(s, labels[i], is_node, p->key, p->value,
                                                    NULL, 0) != 0)
                return -1;
            if (!graph_schema_has_constraint(s, labels[i], p->key, is_node,
                                             GV_SCHEMA_CONSTRAINT_UNIQUE))
                continue;
            uint64_t owner;
            if (undo) {
                if (graph_schema_unique_owner(s, labels[i], p->key, is_node, p->value, &owner) == 0 &&
                    owner == id)
                    graph_schema_unregister_unique(s, labels[i], p->key, is_node, p->value);
            } else if (graph_schema_register_unique(s, labels[i], p->key, is_node, p->value,
                                                    id) != 0) {
                return -1;
            }
        }
    return 0;
}

/** @brief Run schema_attach_entity over every node and edge; -1 at the first failure. */
static int schema_attach_all(const GV_GraphDB *g, GV_GraphSchema *s, int undo)
{
    int rc = 0;
    for (size_t b = 0; b < g->node_bucket_count; b++)
        for (NodeEntry *e = g->node_buckets[b]; e; e = e->next)
            if (schema_attach_entity(s, 0, e->node.node_id, e->node.labels,
                                     e->node.label_count, e->node.properties, undo) != 0)
                rc = -1;
    for (size_t b = 0; b < g->edge_bucket_count; b++)
        for (EdgeEntry *e = g->edge_buckets[b]; e; e = e->next)
            if (schema_attach_entity(s, 1, e->edge.edge_id, e->edge.labels,
                                     e->edge.label_count, e->edge.properties, undo) != 0)
                rc = -1;
    return rc;
}

int graph_set_schema(GV_GraphDB *g, GV_GraphSchema *schema)
{
    if (!g) return -1;
    change_lock(g);
    int rc = 0;
    if (schema && gdb_base_load_all(g, GV_GDB_NODES | GV_GDB_EDGES) != 0) {
        rc = -1;
    } else if (schema && schema_attach_all(g, schema, 0) != 0) {
        schema_attach_all(g, schema, 1);
        rc = -1;
    } else {
        g->schema = schema;
    }
    pthread_rwlock_unlock(&g->rwlock);
    return rc;
}

int graph_validate_node(const GV_GraphDB *g, uint64_t node_id, char *error_buf,
                        size_t error_buf_len)
{
    if (!g) return -1;
    graph_read_lock(g);
    NodeEntry *e = gdb_find_node_entry(g, node_id);
    int rc = e ? 0 : -1;
    if (e && g->schema) {
        const char **keys;
        GV_PropValue *vals;
        size_t n;
        rc = props_split(e->node.properties, e->node.prop_count, &keys, &vals, &n);
        for (size_t i = 0; rc == 0 && i < e->node.label_count; i++)
            rc = graph_schema_validate_node(g->schema, e->node.labels[i], keys, vals, n,
                                            error_buf, error_buf_len);
        gv_free(keys);
        gv_free(vals);
    }
    graph_read_unlock(g);
    return rc;
}

/** @brief Copy up to @p max_count ids of the out (or with @p in the in) edges of a node; how many, or -1. */
static int copy_edge_ids(const GV_GraphDB *g, uint64_t node_id, int in, uint64_t *out_ids, size_t max_count)
{
    if (!g || !out_ids) return -1;

    GV_GdbAdj adj;
    int rc = -1;
    graph_read_lock(g);
    if (gdb_node_adj(g, node_id, &adj) == 0) {
        const GV_GraphEdgeRef *refs = in ? adj.in : adj.out;
        size_t n = in ? adj.in_count : adj.out_count;
        if (n > max_count) n = max_count;
        for (size_t i = 0; i < n; i++) out_ids[i] = refs[i].edge_id;
        rc = (int)n;
    }
    graph_read_unlock(g);
    return rc;
}

int graph_get_edges_out(const GV_GraphDB *g, uint64_t node_id,
                           uint64_t *out_ids, size_t max_count)
{
    return copy_edge_ids(g, node_id, 0, out_ids, max_count);
}

int graph_get_edges_in(const GV_GraphDB *g, uint64_t node_id,
                          uint64_t *out_ids, size_t max_count)
{
    return copy_edge_ids(g, node_id, 1, out_ids, max_count);
}

int graph_get_neighbors(const GV_GraphDB *g, uint64_t node_id,
                           uint64_t *out_ids, size_t max_count)
{
    if (!g || !out_ids) return -1;

    graph_read_lock(g);

    GV_GdbAdj e;
    if (gdb_node_adj(g, node_id, &e) != 0) {
        graph_read_unlock(g);
        return -1;
    }

    size_t total_refs = e.out_count + e.in_count;
    GV_GdbSeen seen;
    if (gdb_seen_init(&seen, g->next_node_id, total_refs) != 0) {
        graph_read_unlock(g);
        return -1;
    }

    size_t count = gdb_seen_collect(&seen, e.out, e.out_count, out_ids, 0, max_count);
    count = gdb_seen_collect(&seen, e.in, e.in_count, out_ids, count, max_count);

    gdb_seen_free(&seen);
    graph_read_unlock(g);
    return (int)count;
}

int graph_get_out_neighbors_typed(const GV_GraphDB *g, uint64_t node_id,
                                  const char *predicate,
                                  uint64_t *out_ids, size_t max_count)
{
    if (!g || !out_ids) return -1;

    graph_read_lock(g);

    GV_GdbAdj e;
    if (gdb_node_adj(g, node_id, &e) != 0) {
        graph_read_unlock(g);
        return -1;
    }

    int count = 0;
    uint32_t want = predicate ? gdb_label_number(g, predicate) : 0;
    size_t n = predicate && want == GV_GDB_NO_LABEL ? 0 : e.out_count;
    for (size_t i = 0; i < n && (size_t)count < max_count; i++) {
        if (predicate && (e.out_tag ? e.out_tag[i] : gdb_edge_tag(g, e.out[i].edge_id)).label != want) continue;
        out_ids[count++] = e.out[i].neighbor_id;
    }

    graph_read_unlock(g);
    return count;
}


size_t graph_node_count(const GV_GraphDB *g)
{
    if (!g) return 0;
    graph_read_lock(g);
    size_t count = g->node_count;
    graph_read_unlock(g);
    return count;
}

size_t graph_edge_count(const GV_GraphDB *g)
{
    if (!g) return 0;
    graph_read_lock(g);
    size_t count = g->edge_count;
    graph_read_unlock(g);
    return count;
}
