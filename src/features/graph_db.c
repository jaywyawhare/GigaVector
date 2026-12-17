/**
 * @file graph_db.c
 * @brief Full graph database layer implementation for GigaVector.
 *
 * Implements a property-graph model backed by hash-table storage with chaining,
 * dynamic adjacency lists, thread-safe access via pthread_rwlock_t, traversal
 * algorithms (BFS, DFS, Dijkstra, all-paths), graph analytics (PageRank,
 * clustering coefficient, connected components), and binary persistence.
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
#include <pthread.h>

#include "features/graph_db_internal.h"
#include "gv_wal_codec.h"

#define DEFAULT_NODE_BUCKETS 4096
#define DEFAULT_EDGE_BUCKETS 8192
#define INITIAL_ADJ_CAP      4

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
    if (g->edge_journal_len == g->edge_journal_cap) {
        size_t nc = g->edge_journal_cap ? g->edge_journal_cap * 2 : 64;
        GV_GraphEdgeDelta *t = (GV_GraphEdgeDelta *)gv_realloc(
            g->edge_journal, nc * sizeof(GV_GraphEdgeDelta));
        if (!t) { gdb_journal_break_locked(g); return; }
        g->edge_journal = t;
        g->edge_journal_cap = nc;
    }
    GV_GraphEdgeDelta *d = &g->edge_journal[g->edge_journal_len++];
    d->version = g->mutation_count;
    d->source  = u;
    d->target  = v;
    d->removed = (uint8_t)(removed ? 1 : 0);
}

/** @brief Nonzero when mutations must be written ahead to the attached log. */
static int gwal_active(const GV_GraphDB *g)
{
    return g->wal_file != NULL && !g->wal_replaying;
}

int gdb_wal_active(const GV_GraphDB *g)
{
    return g && gwal_active(g);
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

/** @brief Encode a label add/remove record: u64 id, str label. */
static void gwal_enc_label(GV_WalBuf *b, uint8_t op, uint64_t id, const char *label)
{
    gdb_wal_enc_id(b, op, id);
    gv_wal_put_str(b, label);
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
    int rc = gwal_active(g) ? gv_wal_append_frame(g->wal_file, b) : 0;
    gv_wal_free(b);
    return rc;
}

int gdb_wal_log_batch(GV_GraphDB *g, GV_WalBuf *recs, size_t n)
{
    int rc = (gwal_active(g) && n > 0) ? gv_wal_append_batch(g->wal_file, recs, n) : 0;
    for (size_t i = 0; i < n; i++) gv_wal_free(&recs[i]);
    return rc;
}

/** @brief Write-ahead a single-id record (remove ops). */
static int gwal_log_id(GV_GraphDB *g, uint8_t op, uint64_t id)
{
    if (!gwal_active(g)) return 0;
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


static void free_prop_list(GV_GraphProp *head)
{
    while (head) {
        GV_GraphProp *next = head->next;
        gv_free(head->key);
        gv_prop_free(&head->value);
        gv_free(head);
        head = next;
    }
}

/**
 * @brief Find a property by key in a linked list.
 */
GV_GraphProp *gdb_prop_find(GV_GraphProp *head, const char *key)
{
    while (head) {
        if (head->key && strcmp(head->key, key) == 0) return head;
        head = head->next;
    }
    return NULL;
}

/**
 * @brief Borrowed string view of a property, valid until it is mutated or freed.
 * @return The internal string for GV_PROP_STRING props, NULL for other types.
 */
static const char *prop_borrow_string(const GV_GraphProp *p)
{
    return (p && p->value.type == GV_PROP_STRING) ? p->value.as.s : NULL;
}

/**
 * @brief Set or overwrite a property in a linked list.
 * @return 0 on success, -1 on allocation failure.
 */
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

int gdb_set_prop(GV_GraphProp **head, size_t *count,
                    const char *key, const char *value)
{
    GV_PropValue v = gv_prop_string(value);
    if (v.type == GV_PROP_STRING && !v.as.s) return -1; /* strdup failed */
    return set_prop_typed(head, count, key, v);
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

NodeEntry *gdb_find_node_entry(const GV_GraphDB *g, uint64_t node_id)
{
    size_t idx = hash_u64(node_id, g->node_bucket_count);
    NodeEntry *e = g->node_buckets[idx];
    while (e) {
        if (e->node.node_id == node_id) return e;
        e = e->next;
    }
    return NULL;
}

EdgeEntry *gdb_find_edge_entry(const GV_GraphDB *g, uint64_t edge_id)
{
    size_t idx = hash_u64(edge_id, g->edge_bucket_count);
    EdgeEntry *e = g->edge_buckets[idx];
    while (e) {
        if (e->edge.edge_id == edge_id) return e;
        e = e->next;
    }
    return NULL;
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

int gdb_label_index_add(GV_GraphDB *g, const char *label, uint64_t node_id)
{
    LabelEntry *e = find_label_entry(g, label);
    if (!e) {
        e = (LabelEntry *)gv_calloc(1, sizeof(LabelEntry));
        if (!e) return -1;
        e->label = gv_dup_cstr(label);
        if (!e->label) {
            gv_free(e);
            return -1;
        }
        size_t idx = hash_str(label) % g->label_bucket_count;
        e->next = g->label_buckets[idx];
        g->label_buckets[idx] = e;
    }
    if (e->count >= e->cap) {
        size_t new_cap = e->cap ? e->cap * 2 : 4;
        uint64_t *tmp = (uint64_t *)gv_realloc(e->ids, new_cap * sizeof(uint64_t));
        if (!tmp) return -1;
        e->ids = tmp;
        e->cap = new_cap;
    }
    e->ids[e->count++] = node_id;
    return 0;
}

static void label_index_remove(GV_GraphDB *g, const char *label, uint64_t node_id)
{
    LabelEntry *e = find_label_entry(g, label);
    if (!e) return;
    for (size_t i = 0; i < e->count; i++) {
        if (e->ids[i] == node_id) {
            e->ids[i] = e->ids[e->count - 1];
            e->count--;
            break;
        }
    }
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

/* Double a chained table once load factor exceeds 1.0 so lookups stay O(1). */
static int grow_node_table(GV_GraphDB *g)
{
    if (g->node_count <= g->node_bucket_count) return 0;
    size_t new_count = g->node_bucket_count * 2;
    NodeEntry **nb = (NodeEntry **)gv_calloc(new_count, sizeof(NodeEntry *));
    if (!nb) return 0; /* keep serving from the old table on OOM */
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
    return 0;
}

static int grow_edge_table(GV_GraphDB *g)
{
    if (g->edge_count <= g->edge_bucket_count) return 0;
    size_t new_count = g->edge_bucket_count * 2;
    EdgeEntry **eb = (EdgeEntry **)gv_calloc(new_count, sizeof(EdgeEntry *));
    if (!eb) return 0;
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
    return 0;
}

static void free_node_internals(const GV_GraphDB *g, GV_GraphNode *node);
static void free_edge_internals(const GV_GraphDB *g, GV_GraphEdge *edge);
int gdb_adj_add(GV_GraphEdgeRef **arr, size_t *count, size_t *cap,
                   uint64_t edge_id, uint64_t neighbor_id);
static void adj_remove(GV_GraphEdgeRef *arr, size_t *count, uint64_t edge_id);
static int adj_reserve(GV_GraphEdgeRef **arr, size_t count, size_t *cap);
static int remove_edge_internal(GV_GraphDB *g, uint64_t edge_id);
static int graph_remove_node_internal(GV_GraphDB *g, uint64_t node_id);

/* ── Schema enforcement and node property index maintenance ─────────── */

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
        uint64_t owner;
        if (graph_schema_has_constraint(g->schema, l, key, is_node, GV_SCHEMA_CONSTRAINT_UNIQUE) &&
            graph_schema_unique_owner(g->schema, l, key, is_node, *v, &owner) == 0 &&
            owner != id)
            return -1;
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

static int schema_check_label_add(GV_GraphDB *g, int is_edge, uint64_t id,
                                  const GV_GraphProp *props, size_t prop_count,
                                  const char *label)
{
    if (!g->schema) return 0;
    const char **keys = (const char **)gv_alloc((prop_count ? prop_count : 1) * sizeof(char *));
    GV_PropValue *vals = (GV_PropValue *)gv_alloc((prop_count ? prop_count : 1) * sizeof(GV_PropValue));
    int rc = (keys && vals) ? 0 : -1;
    size_t n = 0;
    for (const GV_GraphProp *p = props; rc == 0 && p && n < prop_count; p = p->next, n++) {
        keys[n] = p->key;
        vals[n] = p->value;
        uint64_t owner;
        if (graph_schema_has_constraint(g->schema, label, p->key, !is_edge,
                                        GV_SCHEMA_CONSTRAINT_UNIQUE) &&
            graph_schema_unique_owner(g->schema, label, p->key, !is_edge, p->value, &owner) == 0 &&
            owner != id)
            rc = -1;
    }
    if (rc == 0)
        rc = is_edge ? graph_schema_validate_edge(g->schema, label, keys, vals, n, NULL, 0)
                     : graph_schema_validate_node(g->schema, label, keys, vals, n, NULL, 0);
    gv_free(keys);
    gv_free(vals);
    return rc;
}

static void schema_label_added(GV_GraphDB *g, int is_edge, uint64_t id,
                               const GV_GraphProp *props, const char *label)
{
    if (!g->schema) return;
    for (const GV_GraphProp *p = props; p; p = p->next)
        schema_unique_swap(g, is_edge, id, label, p->key, NULL, &p->value);
}

static void schema_label_removed(GV_GraphDB *g, int is_edge, uint64_t id,
                                 const GV_GraphProp *props, const char *label)
{
    if (!g->schema) return;
    for (const GV_GraphProp *p = props; p; p = p->next)
        schema_unique_swap(g, is_edge, id, label, p->key, &p->value, NULL);
}

/* ── Slab record pools (step 1 of the page-store migration) ─────────────
 * Nodes/edges live in fixed-size slabs instead of one heap allocation per
 * record: allocation/free is O(1) with immediate slot reuse, memory is
 * contiguous per slab (locality for bucket chains), and the per-object
 * allocator traffic disappears. Slab addresses are stable forever, so the
 * interior-pointer contract of graph_get_node/graph_get_edge is unchanged.
 * A `in_use` byte per record lets destroy free internals only for live
 * records. Step 2 (page IDs + mmap paging) can replace the slab storage
 * without touching any caller. */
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

/* Freelist links through the entry's own storage (records are far larger
 * than a pointer). */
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

/** @brief Insert a node with an explicit id (write lock held); 0 on success. */
static int insert_node_with_id(GV_GraphDB *g, uint64_t id, const char *label)
{
    if (!label) return -1;
    NodeEntry *entry = gdb_node_pool_alloc(g);
    if (!entry) return -1;
    entry->node.node_id = id;
    entry->node.label = gv_dup_cstr(label);
    if (!entry->node.label ||
        gdb_labels_add(&entry->node.labels, &entry->node.label_count,
                       &entry->node.label_cap, label) < 0) {
        gdb_node_pool_free(g, entry);
        return -1;
    }
    size_t idx = hash_u64(id, g->node_bucket_count);
    entry->next = g->node_buckets[idx];
    g->node_buckets[idx] = entry;
    g->node_count++;
    if (id >= g->next_node_id) g->next_node_id = id + 1;
    if (gdb_label_index_add(g, entry->node.label, id) != 0) {
        label_index_remove(g, entry->node.label, id);
        g->node_count--;
        /* unlink from bucket */
        idx = hash_u64(id, g->node_bucket_count);
        NodeEntry *prev = NULL, *cur = g->node_buckets[idx];
        while (cur && cur->node.node_id != id) { prev = cur; cur = cur->next; }
        if (cur) {
            if (prev) prev->next = cur->next;
            else g->node_buckets[idx] = cur->next;
        }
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
    entry->edge.edge_id = id;
    entry->edge.source_id = source;
    entry->edge.target_id = target;
    entry->edge.label = gv_dup_cstr(label);
    entry->edge.weight = weight;
    if (!entry->edge.label ||
        gdb_labels_add(&entry->edge.labels, &entry->edge.label_count,
                       &entry->edge.label_cap, label) < 0) {
        gdb_edge_pool_free(g, entry);
        return -1;
    }

    size_t idx = hash_u64(id, g->edge_bucket_count);
    entry->next = g->edge_buckets[idx];
    g->edge_buckets[idx] = entry;
    g->edge_count++;

    int out_ok = !src_node ||
                 gdb_adj_add(&src_node->node.out_edges, &src_node->node.out_count,
                         &src_node->node.out_cap, id, target) == 0;
    int in_ok = out_ok &&
                (!tgt_node ||
                 gdb_adj_add(&tgt_node->node.in_edges, &tgt_node->node.in_count,
                         &tgt_node->node.in_cap, id, source) == 0);
    if (!in_ok) {
        /* Undo the out-edge if it was added (the old code decremented the
         * target's in_count even though the failed in-edge add never
         * incremented it, corrupting a legitimate in-edge and leaving a
         * dangling out-edge ref to the about-to-be-freed entry). */
        if (out_ok && src_node)
            adj_remove(src_node->node.out_edges, &src_node->node.out_count, id);
        g->edge_buckets[idx] = entry->next;
        g->edge_count--;
        gdb_edge_pool_free(g, entry);
        return -1;
    }
    if (id >= g->next_edge_id) g->next_edge_id = id + 1;
    grow_edge_table(g);
    return 0;
}

/** @brief Decode "str key, u8 type, str repr" into an owned typed value; NULL on truncation. */
static const uint8_t *gwal_get_typed(const uint8_t *p, const uint8_t *end,
                                     char **key, GV_PropValue *v)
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
            (p = gwal_get_typed(p, end, &s1, &v)) != NULL) {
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

int gdb_adj_add(GV_GraphEdgeRef **arr, size_t *count, size_t *cap,
                   uint64_t edge_id, uint64_t neighbor_id)
{
    if (*count >= *cap) {
        size_t new_cap = (*cap == 0) ? INITIAL_ADJ_CAP : (*cap * 2);
        GV_GraphEdgeRef *tmp = (GV_GraphEdgeRef *)gv_realloc(
            *arr, new_cap * sizeof(GV_GraphEdgeRef));
        if (!tmp) return -1;
        *arr = tmp;
        *cap = new_cap;
    }
    (*arr)[*count].edge_id = edge_id;
    (*arr)[*count].neighbor_id = neighbor_id;
    (*count)++;
    return 0;
}

/** @brief Ensure room for one more adjacency entry. @return 0 on success, -1 on OOM. */
static int adj_reserve(GV_GraphEdgeRef **arr, size_t count, size_t *cap)
{
    if (count < *cap) return 0;
    size_t new_cap = (*cap == 0) ? INITIAL_ADJ_CAP : (*cap * 2);
    GV_GraphEdgeRef *tmp = (GV_GraphEdgeRef *)gv_realloc(*arr, new_cap * sizeof(GV_GraphEdgeRef));
    if (!tmp) return -1;
    *arr = tmp;
    *cap = new_cap;
    return 0;
}

static void adj_remove(GV_GraphEdgeRef *arr, size_t *count, uint64_t edge_id)
{
    for (size_t i = 0; i < *count; i++) {
        if (arr[i].edge_id == edge_id) {
            arr[i] = arr[*count - 1];
            (*count)--;
            return;
        }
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
        g->strtab = (char **)gv_calloc(ncap, sizeof(char *));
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
        char *d = gv_dup_cstr(s);
        if (!d) return NULL;
        g->strtab[h] = d;
        g->strtab_count++;
    }
    g->strtab_last = g->strtab[h];
    g->strtab_last_len = strlen(g->strtab_last);
    return g->strtab[h];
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
    free_prop_list(node->properties);
    gv_free(node->out_edges);
    gv_free(node->in_edges);
}

static void free_edge_internals(const GV_GraphDB *g, GV_GraphEdge *edge)
{
    gdb_str_free(g, edge->label);
    free_labels(g, edge->labels, edge->label_count, edge->label_cap);
    free_prop_list(edge->properties);
}

static int remove_edge_internal(GV_GraphDB *g, uint64_t edge_id)
{
    size_t idx = hash_u64(edge_id, g->edge_bucket_count);
    EdgeEntry *prev = NULL;
    EdgeEntry *e = g->edge_buckets[idx];
    while (e) {
        if (e->edge.edge_id == edge_id) break;
        prev = e;
        e = e->next;
    }
    if (!e) return -1;

    NodeEntry *src = gdb_find_node_entry(g, e->edge.source_id);
    if (src) {
        adj_remove(src->node.out_edges, &src->node.out_count, edge_id);
    }

    NodeEntry *tgt = gdb_find_node_entry(g, e->edge.target_id);
    if (tgt) {
        adj_remove(tgt->node.in_edges, &tgt->node.in_count, edge_id);
    }

    if (prev) {
        prev->next = e->next;
    } else {
        g->edge_buckets[idx] = e->next;
    }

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
    if ((ns && adj_reserve(&ns->node.out_edges, ns->node.out_count, &ns->node.out_cap) != 0) ||
        (nt && adj_reserve(&nt->node.in_edges, nt->node.in_count, &nt->node.in_cap) != 0))
        return -1;
    NodeEntry *os = gdb_find_node_entry(g, e->edge.source_id);
    NodeEntry *ot = gdb_find_node_entry(g, e->edge.target_id);
    if (os) adj_remove(os->node.out_edges, &os->node.out_count, id);
    if (ot) adj_remove(ot->node.in_edges, &ot->node.in_count, id);
    e->edge.source_id = src;
    e->edge.target_id = dst;
    if (ns) gdb_adj_add(&ns->node.out_edges, &ns->node.out_count, &ns->node.out_cap, id, dst);
    if (nt) gdb_adj_add(&nt->node.in_edges, &nt->node.in_count, &nt->node.in_cap, id, src);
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

int gdb_visited_init(VisitedSet *vs, size_t capacity)
{
    if (capacity < 16) capacity = 16;
    vs->slots = (uint64_t *)gv_alloc(capacity * sizeof(uint64_t));
    vs->occupied = (int *)gv_calloc(capacity, sizeof(int));
    if (!vs->slots || !vs->occupied) {
        gv_free(vs->slots);
        gv_free(vs->occupied);
        return -1;
    }
    vs->capacity = capacity;
    vs->count = 0;
    return 0;
}

void gdb_visited_free(VisitedSet *vs)
{
    gv_free(vs->slots);
    gv_free(vs->occupied);
    vs->slots = NULL;
    vs->occupied = NULL;
}

int gdb_visited_contains(const VisitedSet *vs, uint64_t id)
{
    size_t idx = (size_t)(id * 2654435761ULL) % vs->capacity;
    for (size_t i = 0; i < vs->capacity; i++) {
        size_t pos = (idx + i) % vs->capacity;
        if (!vs->occupied[pos]) return 0;
        if (vs->slots[pos] == id) return 1;
    }
    return 0;
}

int gdb_visited_insert(VisitedSet *vs, uint64_t id)
{
    /* Rehash if load factor > 0.7 */
    if (vs->count * 10 > vs->capacity * 7) {
        size_t new_cap = vs->capacity * 2;
        uint64_t *new_slots = (uint64_t *)gv_alloc(new_cap * sizeof(uint64_t));
        int *new_occ = (int *)gv_calloc(new_cap, sizeof(int));
        if (!new_slots || !new_occ) {
            gv_free(new_slots);
            gv_free(new_occ);
            return -1;
        }
        for (size_t i = 0; i < vs->capacity; i++) {
            if (vs->occupied[i]) {
                uint64_t val = vs->slots[i];
                size_t h = (size_t)(val * 2654435761ULL) % new_cap;
                for (size_t j = 0; j < new_cap; j++) {
                    size_t p = (h + j) % new_cap;
                    if (!new_occ[p]) {
                        new_slots[p] = val;
                        new_occ[p] = 1;
                        break;
                    }
                }
            }
        }
        gv_free(vs->slots);
        gv_free(vs->occupied);
        vs->slots = new_slots;
        vs->occupied = new_occ;
        vs->capacity = new_cap;
    }

    size_t idx = (size_t)(id * 2654435761ULL) % vs->capacity;
    for (size_t i = 0; i < vs->capacity; i++) {
        size_t pos = (idx + i) % vs->capacity;
        if (!vs->occupied[pos]) {
            vs->slots[pos] = id;
            vs->occupied[pos] = 1;
            vs->count++;
            return 1; /* inserted */
        }
        if (vs->slots[pos] == id) return 0; /* already present */
    }
    return -1; /* should not happen */
}

/** @brief Record id at depth; returns 1 new, 2 reached shallower, 0 not shallower, -1 on OOM. */
int gdb_visited_relax(VisitedSet *vs, uint64_t id, size_t depth)
{
    int tag = depth >= (size_t)INT_MAX - 1 ? INT_MAX : (int)depth + 1;
    int rc = gdb_visited_insert(vs, id);
    if (rc < 0) return -1;
    size_t idx = (size_t)(id * 2654435761ULL) % vs->capacity;
    for (size_t i = 0; i < vs->capacity; i++) {
        size_t pos = (idx + i) % vs->capacity;
        if (vs->slots[pos] != id) continue;
        if (rc == 1 || tag < vs->occupied[pos]) {
            vs->occupied[pos] = tag;
            return rc == 1 ? 1 : 2;
        }
        return 0;
    }
    return -1;
}


size_t gdb_idmap_lookup(const uint64_t *keys, const int *occ,
                           const size_t *idx_arr, size_t cap, uint64_t key)
{
    size_t h = (size_t)(key * 2654435761ULL) % cap;
    for (size_t j = 0; j < cap; j++) {
        size_t p = (h + j) % cap;
        if (!occ[p]) return (size_t)-1;
        if (keys[p] == key) return idx_arr[p];
    }
    return (size_t)-1;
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
    for (size_t b = 0; b < g->node_bucket_count; b++) {
        NodeEntry *e = g->node_buckets[b];
        while (e) {
            if (idx < g->node_count) {
                ids[idx++] = e->node.node_id;
            }
            e = e->next;
        }
    }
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
        return -1;   /* coverage broken: full rebuild required */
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
    NodeEntry *e = gdb_find_node_entry(txn->g, node_id);
    if (!e) return NULL;
    GV_GraphProp *p = gdb_prop_find(e->node.properties, key);
    return prop_borrow_string(p);
}

const GV_GraphEdge *graph_read_txn_get_edge(GV_GraphReadTxn *txn,
                                            uint64_t edge_id)
{
    if (!txn || !txn->g) return NULL;
    EdgeEntry *e = gdb_find_edge_entry(txn->g, edge_id);
    return e ? &e->edge : NULL;
}

int graph_read_txn_find_nodes_by_label(GV_GraphReadTxn *txn, const char *label,
                                       uint64_t *out_ids, size_t max_count)
{
    if (!txn || !txn->g || !label || !out_ids) return -1;
    LabelEntry *le = find_label_entry(txn->g, label);
    if (!le) return 0;
    int count = 0;
    for (size_t i = 0; i < le->count; i++) {
        if ((size_t)count < max_count) out_ids[count] = le->ids[i];
        count++;
    }
    return (count > (int)max_count) ? (int)max_count : count;
}


/* ── Write transactions: staged mutations, atomic commit ──────────────── */

struct GV_GraphWriteTxn {
    GV_GraphDB *g;
    uint8_t *buf;          /* concatenated [op][len][payload] frames */
    size_t   len;
    size_t   cap;
    uint64_t *staged_nodes;/* ids of nodes created inside this txn */
    char    **staged_labels;/* their labels, parallel to staged_nodes */
    size_t   n_staged;
    size_t   cap_staged;
    int      finished;
};

static int gtxn_has_staged_node(const GV_GraphWriteTxn *t, uint64_t id)
{
    for (size_t i = 0; i < t->n_staged; i++)
        if (t->staged_nodes[i] == id) return 1;
    return 0;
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
            for (size_t i = 0; i < t->n_staged; i++)
                if (t->staged_nodes[i] == id)
                    rc = schema_check_prop(g, 0, id, &t->staged_labels[i], 1, key, &v);
        }
    }
    gv_prop_free(&v);
    return rc;
}

static int gtxn_stage_frame(GV_GraphWriteTxn *t, const GV_WalBuf *b)
{
    if (!t || b->overflow || b->len == 0) return -1;
    size_t need = t->len + 5 + (b->len - 1);
    if (need > t->cap) {
        size_t nc = t->cap ? t->cap : 256;
        while (nc < need) nc *= 2;
        uint8_t *nb = (uint8_t *)gv_realloc(t->buf, nc);
        if (!nb) return -1;
        t->buf = nb;
        t->cap = nc;
    }
    t->buf[t->len++] = b->buf[0];
    uint32_t plen = (uint32_t)(b->len - 1);
    for (int i = 0; i < 4; i++) t->buf[t->len++] = (uint8_t)(plen >> (8 * i));
    if (b->len > 1) {
        memcpy(t->buf + t->len, b->buf + 1, b->len - 1);
        t->len += b->len - 1;
    }
    return 0;
}

/** @brief Append one encoded record to the txn's batch and release @p b. */
static int gtxn_stage(GV_GraphWriteTxn *t, GV_WalBuf *b)
{
    int rc = gtxn_stage_frame(t, b);
    gv_wal_free(b);
    return rc;
}

GV_GraphWriteTxn *graph_write_txn_begin(GV_GraphDB *g)
{
    if (!g) return NULL;
    GV_GraphWriteTxn *t =
        (GV_GraphWriteTxn *)gv_calloc(1, sizeof(GV_GraphWriteTxn));
    if (!t) return NULL;
    pthread_rwlock_wrlock(&g->rwlock);   /* held for the txn's lifetime */
    t->g = g;
    return t;
}

static void gtxn_finish(GV_GraphWriteTxn *t)
{
    if (!t) return;
    if (t->g) pthread_rwlock_unlock(&t->g->rwlock);
    gv_free(t->buf);
    for (size_t i = 0; i < t->n_staged; i++) gv_free(t->staged_labels[i]);
    gv_free(t->staged_labels);
    gv_free(t->staged_nodes);
    gv_free(t);
}

uint64_t graph_write_txn_add_node(GV_GraphWriteTxn *t, const char *label)
{
    if (!t || !t->g || t->finished || !label) return 0;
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
    if (!t || !t->g || t->finished) return -1;
    /* Validate against committed state or nodes staged earlier in this txn;
     * staged removes of missing nodes are no-ops at apply time. */
    if (!gdb_find_node_entry(t->g, node_id) && !gtxn_has_staged_node(t, node_id))
        return -1;
    GV_WalBuf b;
    gdb_wal_enc_id(&b, GV_GWAL_OP_REMOVE_NODE, node_id);
    return gtxn_stage(t, &b);
}

uint64_t graph_write_txn_add_edge(GV_GraphWriteTxn *t, uint64_t source,
                                  uint64_t target, const char *label,
                                  float weight)
{
    if (!t || !t->g || t->finished || !label) return 0;
    GV_GraphDB *g = t->g;
    /* Endpoints may be nodes staged earlier in this transaction. */
    if ((!gdb_find_node_entry(g, source) && !gtxn_has_staged_node(t, source)) ||
        (!gdb_find_node_entry(g, target) && !gtxn_has_staged_node(t, target)))
        return 0;
    char *lbl = gv_dup_cstr(label);
    if (!lbl) return 0;
    uint64_t id = g->next_edge_id++;
    GV_WalBuf b;
    gdb_wal_enc_add_edge(&b, id, source, target, lbl, weight);
    int rc = gtxn_stage(t, &b);
    gv_free(lbl);
    return rc == 0 ? id : 0;
}

int graph_write_txn_remove_edge(GV_GraphWriteTxn *t, uint64_t edge_id)
{
    if (!t || !t->g || t->finished) return -1;
    /* No existence check: the edge may have been staged earlier in this
     * transaction; removing a missing edge applies as a no-op anyway. */
    GV_WalBuf b;
    gdb_wal_enc_id(&b, GV_GWAL_OP_REMOVE_EDGE, edge_id);
    return gtxn_stage(t, &b);
}

int graph_write_txn_set_node_prop(GV_GraphWriteTxn *t, uint64_t node_id,
                                  const char *key, const char *value)
{
    if (!t || !t->g || t->finished || !key || !value) return -1;
    if (!gdb_find_node_entry(t->g, node_id) && !gtxn_has_staged_node(t, node_id))
        return -1;
    if (gtxn_schema_check(t, 0, node_id, key, value) != 0) return -1;
    GV_WalBuf b;
    gdb_wal_enc_set_prop(&b, GV_GWAL_OP_SET_NODE_PROP, node_id, key, value);
    return gtxn_stage(t, &b);
}

int graph_write_txn_set_edge_prop(GV_GraphWriteTxn *t, uint64_t edge_id,
                                  const char *key, const char *value)
{
    if (!t || !t->g || t->finished || !key || !value) return -1;
    if (!gdb_find_edge_entry(t->g, edge_id)) return -1;
    if (gtxn_schema_check(t, 1, edge_id, key, value) != 0) return -1;
    GV_WalBuf b;
    gdb_wal_enc_set_prop(&b, GV_GWAL_OP_SET_EDGE_PROP, edge_id, key, value);
    return gtxn_stage(t, &b);
}

int graph_write_txn_commit(GV_GraphWriteTxn *t)
{
    if (!t || t->finished) { gtxn_finish(t); return -1; }
    GV_GraphDB *g = t->g;

    /* 1. Write-ahead: the whole transaction as one checksummed TXN frame with a
     *    single fsync, so replay applies all of it or none of it. */
    if (gwal_active(g) && t->len > 0) {
        if (gv_wal_append_txn(g->wal_file, t->buf, t->len) != 0) {
            t->finished = 1;
            gtxn_finish(t);
            return -1;
        }
    }

    /* 2. Apply in order under the lock we already hold; suppress per-op
     *    logging since the batch was just written ahead. */
    g->wal_replaying = 1;
    size_t off = 0;
    while (off < t->len) {
        size_t used = gdb_gwal_parse_record(g, t->buf + off, t->len - off);
        if (used == 0) break;   /* cannot happen with well-formed staging */
        off += used;
    }
    g->wal_replaying = 0;
    g->mutation_count++;
    gdb_journal_break_locked(g);

    t->finished = 1;
    gtxn_finish(t);
    return 0;
}

void graph_write_txn_abort(GV_GraphWriteTxn *t)
{
    if (!t || t->finished) { gtxn_finish(t); return; }
    /* IDs consumed by staged adds leave gaps - same semantics as failed
     * non-transactional inserts. Nothing else to undo: nothing was applied. */
    t->finished = 1;
    gtxn_finish(t);
}

/* Per-thread recursion counting for the read lock.
 *
 * The pinned-snapshot analytics layer (gv_ga_build) holds the read lock for the
 * duration of a computation, and some algorithms nest another gv_ga_build (or a
 * locking accessor like graph_node_count) inside that span. A plain recursive
 * pthread_rwlock_rdlock() deadlocks on a writer-preferring implementation
 * (notably macOS/ARM): the second rdlock blocks behind a queued writer that is
 * itself waiting for this thread's first rdlock. Counting recursion per thread
 * so only the outermost acquire touches the OS lock avoids that entirely, and
 * keeps concurrent readers on other threads working as before.
 *
 * Single-graph recursion is tracked (the common case); a thread that nests read
 * locks across two different graphs falls back to a direct acquire. */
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

/* Unlocked accessors for callers that already hold the read lock - the
 * pinned-snapshot analytics layer (GV_GAContext) uses these so a whole
 * algorithm run sees one consistent snapshot without recursive locking. */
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
    if (!g->node_buckets || !g->edge_buckets || !g->label_buckets) {
        gv_free(g->node_buckets);
        gv_free(g->edge_buckets);
        gv_free(g->label_buckets);
        gv_free(g);
        return NULL;
    }

    if (pthread_mutex_init(&g->pr_mu, NULL) != 0) {
        gv_free(g->node_buckets);
        gv_free(g->edge_buckets);
        gv_free(g->label_buckets);
        gv_free(g);
        return NULL;
    }
    if (pthread_rwlock_init(&g->rwlock, NULL) != 0) {
        pthread_mutex_destroy(&g->pr_mu);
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
            gv_free(e->ids);
            gv_free(e);
            e = next;
        }
    }
    gv_free(g->label_buckets);

    for (size_t i = 0; i < g->strtab_cap; i++) gv_free(g->strtab[i]);
    gv_free(g->strtab);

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
    if (gwal_active(g)) {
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

    pthread_rwlock_wrlock(&g->rwlock);
    uint64_t id = add_node_logged(g, g->next_node_id, label);
    pthread_rwlock_unlock(&g->rwlock);
    return id;
}

uint64_t graph_add_node_with_id(GV_GraphDB *g, uint64_t node_id, const char *label)
{
    if (!g || !label || node_id == 0) return 0;

    pthread_rwlock_wrlock(&g->rwlock);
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
        remove_edge_internal(g, eid);
    }

    while (ne->node.in_count > 0) {
        uint64_t eid = ne->node.in_edges[0].edge_id;
        remove_edge_internal(g, eid);
    }

    size_t idx = hash_u64(node_id, g->node_bucket_count);
    NodeEntry *prev = NULL;
    NodeEntry *cur = g->node_buckets[idx];
    while (cur) {
        if (cur->node.node_id == node_id) break;
        prev = cur;
        cur = cur->next;
    }
    if (cur) {
        for (size_t i = 0; i < cur->node.label_count; i++)
            label_index_remove(g, cur->node.labels[i], node_id);
        if (cur->node.label_count == 0 && cur->node.label)
            label_index_remove(g, cur->node.label, node_id);
        prop_hooks_remove_all(g, 0, node_id, cur->node.labels, cur->node.label_count,
                              cur->node.properties);
        if (prev) {
            prev->next = cur->next;
        } else {
            g->node_buckets[idx] = cur->next;
        }
        gdb_node_pool_free(g, cur);
        g->node_count--;
    }

    return 0;
}

int graph_remove_node(GV_GraphDB *g, uint64_t node_id)
{
    if (!g) return -1;

    pthread_rwlock_wrlock(&g->rwlock);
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
    NodeEntry *e = gdb_find_node_entry(g, node_id);
    const GV_GraphNode *result = e ? &e->node : NULL;
    graph_read_unlock(g);
    return result;
}

/** @brief Log (when attached) then apply a property set/remove on a node or edge; takes ownership of @p v. */
static int prop_mutate(GV_GraphDB *g, int is_edge, uint64_t id, const char *key,
                       GV_PropValue *v)
{
    pthread_rwlock_wrlock(&g->rwlock);
    NodeEntry *ne = is_edge ? NULL : gdb_find_node_entry(g, id);
    EdgeEntry *ee = is_edge ? gdb_find_edge_entry(g, id) : NULL;
    int rc = (ne || ee) ? 0 : -1;
    if (rc == 0 && g->schema)
        rc = schema_check_prop(g, is_edge, id, ne ? ne->node.labels : ee->edge.labels,
                               ne ? ne->node.label_count : ee->edge.label_count, key, v);
    if (rc == 0 && gwal_active(g)) {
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

const char *graph_get_node_prop(const GV_GraphDB *g, uint64_t node_id,
                                   const char *key)
{
    if (!g || !key) return NULL;

    graph_read_lock(g);
    NodeEntry *e = gdb_find_node_entry(g, node_id);
    const char *result = NULL;
    if (e) {
        GV_GraphProp *p = gdb_prop_find(e->node.properties, key);
        if (p) result = prop_borrow_string(p);
    }
    graph_read_unlock(g);
    return result;
}

int graph_find_nodes_by_label(const GV_GraphDB *g, const char *label,
                                 uint64_t *out_ids, size_t max_count)
{
    if (!g || !label || !out_ids) return -1;

    graph_read_lock(g);

    int count = 0;
    LabelEntry *le = find_label_entry(g, label);
    if (le) {
        for (size_t i = 0; i < le->count; i++) {
            if ((size_t)count < max_count) {
                out_ids[count] = le->ids[i];
            }
            count++;
        }
    }

    graph_read_unlock(g);
    return (count > (int)max_count) ? (int)max_count : count;
}

uint64_t graph_add_edge(GV_GraphDB *g, uint64_t source, uint64_t target,
                           const char *label, float weight)
{
    if (!g || !label) return 0;

    pthread_rwlock_wrlock(&g->rwlock);
    if (g->enforce_referential_integrity &&
        (!gdb_find_node_entry(g, source) || !gdb_find_node_entry(g, target))) {
        pthread_rwlock_unlock(&g->rwlock);
        return 0;
    }

    uint64_t id = g->next_edge_id;
    if (gwal_active(g)) {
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

    pthread_rwlock_wrlock(&g->rwlock);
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
    EdgeEntry *e = gdb_find_edge_entry(g, edge_id);
    const GV_GraphEdge *result = e ? &e->edge : NULL;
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
    if (!g || !key) return NULL;

    graph_read_lock(g);
    EdgeEntry *e = gdb_find_edge_entry(g, edge_id);
    const char *result = NULL;
    if (e) {
        GV_GraphProp *p = gdb_prop_find(e->edge.properties, key);
        if (p) result = prop_borrow_string(p);
    }
    graph_read_unlock(g);
    return result;
}

/* ── Multi-label support ─────────────────────────────────────────────── */

void gdb_labels_borrow(char **legacy, char ***labels, size_t *count, size_t *cap)
{
    *labels = legacy;
    *count = 1;
    *cap = 0;
}

int gdb_labels_add(char ***labels, size_t *count, size_t *cap, const char *label)
{
    for (size_t i = 0; i < *count; i++) {
        if (strcmp((*labels)[i], label) == 0) return 1;
    }
    if (*count >= *cap) {
        size_t newcap = *cap ? *cap * 2 : 4;
        char **grown;
        if (*cap == 0 && *count > 0) {
            grown = (char **)gv_alloc(newcap * sizeof(char *));
            if (grown) memcpy(grown, *labels, *count * sizeof(char *));
        } else {
            grown = (char **)gv_realloc(*labels, newcap * sizeof(char *));
        }
        if (!grown) return -1;
        *labels = grown;
        *cap = newcap;
    }
    char *dup = gv_dup_cstr(label);
    if (!dup) return -1;
    (*labels)[(*count)++] = dup;
    return 0;
}

/** @brief Point the legacy single-label field at a fresh copy of labels[0]; -1 on OOM (old value kept). */
static int sync_legacy_label(const GV_GraphDB *g, char **label, char **labels, size_t count)
{
    if (count == 0 || (*label && strcmp(*label, labels[0]) == 0)) return 0;
    char *dup = gv_dup_cstr(labels[0]);
    if (!dup) return -1;
    gdb_str_free(g, *label);
    *label = dup;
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

/** @brief Nonzero when @p label is in the label array. */
static int labels_contain(char *const *labels, size_t count, const char *label)
{
    for (size_t i = 0; i < count; i++)
        if (strcmp(labels[i], label) == 0) return 1;
    return 0;
}

static int schema_check_label_add(GV_GraphDB *g, int is_edge, uint64_t id,
                                  const GV_GraphProp *props, size_t prop_count,
                                  const char *label);
static void schema_label_added(GV_GraphDB *g, int is_edge, uint64_t id,
                               const GV_GraphProp *props, const char *label);
static void schema_label_removed(GV_GraphDB *g, int is_edge, uint64_t id,
                                 const GV_GraphProp *props, const char *label);

int gdb_label_mutate_locked(GV_GraphDB *g, int is_edge, int add, uint64_t id, const char *label)
{
    char ***labels;
    char **legacy;
    size_t *count, *cap;
    const GV_GraphProp *props;
    if (is_edge) {
        EdgeEntry *e = gdb_find_edge_entry(g, id);
        if (!e) return -1;
        labels = &e->edge.labels; count = &e->edge.label_count; cap = &e->edge.label_cap;
        legacy = &e->edge.label; props = e->edge.properties;
    } else {
        NodeEntry *e = gdb_find_node_entry(g, id);
        if (!e) return -1;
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
        schema_label_added(g, is_edge, id, props, label);
    } else {
        if (*count <= 1 || !labels_contain(*labels, *count, label)) return -1;
        labels_remove(g, *labels, count, label);
        if (sync_legacy_label(g, legacy, *labels, *count) != 0) {
            gdb_labels_add(labels, count, cap, label);
            return -1;
        }
        if (!is_edge) label_index_remove(g, label, id);
        schema_label_removed(g, is_edge, id, props, label);
    }
    g->mutation_count++;
    if (is_edge) gdb_journal_break_locked(g);
    return 0;
}

/** @brief Validate, write ahead and apply a label add/remove on a node or edge. */
static int label_mutate(GV_GraphDB *g, int is_edge, int add, uint64_t id, const char *label)
{
    if (!g || !label) return -1;
    pthread_rwlock_wrlock(&g->rwlock);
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
    if (rc == 0 && gwal_active(g)) {
        uint8_t op = is_edge ? (add ? GV_GWAL_OP_ADD_EDGE_LABEL : GV_GWAL_OP_REMOVE_EDGE_LABEL)
                             : (add ? GV_GWAL_OP_ADD_NODE_LABEL : GV_GWAL_OP_REMOVE_NODE_LABEL);
        GV_WalBuf b;
        gwal_enc_label(&b, op, id, label);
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

/* ── Typed property setters/getters ──────────────────────────────────── */

static int node_set_prop_typed(GV_GraphDB *g, uint64_t node_id,
                               const char *key, GV_PropValue v)
{
    if (!g || !key) { gv_prop_free(&v); return -1; }
    return prop_mutate(g, 0, node_id, key, &v);
}

static int edge_set_prop_typed(GV_GraphDB *g, uint64_t edge_id,
                               const char *key, GV_PropValue v)
{
    if (!g || !key) { gv_prop_free(&v); return -1; }
    return prop_mutate(g, 1, edge_id, key, &v);
}

int graph_set_node_prop_int64(GV_GraphDB *g, uint64_t node_id,
                               const char *key, int64_t value)
{ return node_set_prop_typed(g, node_id, key, gv_prop_int64(value)); }

int graph_set_node_prop_float64(GV_GraphDB *g, uint64_t node_id,
                                 const char *key, double value)
{ return node_set_prop_typed(g, node_id, key, gv_prop_float64(value)); }

int graph_set_node_prop_bool(GV_GraphDB *g, uint64_t node_id,
                              const char *key, int value)
{ return node_set_prop_typed(g, node_id, key, gv_prop_bool(value)); }

int graph_set_edge_prop_int64(GV_GraphDB *g, uint64_t edge_id,
                               const char *key, int64_t value)
{ return edge_set_prop_typed(g, edge_id, key, gv_prop_int64(value)); }

int graph_set_edge_prop_float64(GV_GraphDB *g, uint64_t edge_id,
                                 const char *key, double value)
{ return edge_set_prop_typed(g, edge_id, key, gv_prop_float64(value)); }

int graph_set_edge_prop_bool(GV_GraphDB *g, uint64_t edge_id,
                              const char *key, int value)
{ return edge_set_prop_typed(g, edge_id, key, gv_prop_bool(value)); }

static GV_PropValue node_get_prop(const GV_GraphDB *g, uint64_t node_id,
                                  const char *key)
{
    GV_PropValue r = gv_prop_null();
    if (!g || !key) return r;
    graph_read_lock(g);
    NodeEntry *e = gdb_find_node_entry(g, node_id);
    if (e) {
        GV_GraphProp *p = gdb_prop_find(e->node.properties, key);
        if (p) r = p->value;
    }
    graph_read_unlock(g);
    return r;
}

static GV_PropValue edge_get_prop(const GV_GraphDB *g, uint64_t edge_id,
                                  const char *key)
{
    GV_PropValue r = gv_prop_null();
    if (!g || !key) return r;
    graph_read_lock(g);
    EdgeEntry *e = gdb_find_edge_entry(g, edge_id);
    if (e) {
        GV_GraphProp *p = gdb_prop_find(e->edge.properties, key);
        if (p) r = p->value;
    }
    graph_read_unlock(g);
    return r;
}

int64_t graph_get_node_prop_int64(const GV_GraphDB *g, uint64_t node_id,
                                   const char *key, int64_t fallback)
{
    GV_PropValue v = node_get_prop(g, node_id, key);
    return v.type == GV_PROP_INT64 ? v.as.i : fallback;
}

double graph_get_node_prop_float64(const GV_GraphDB *g, uint64_t node_id,
                                    const char *key, double fallback)
{
    GV_PropValue v = node_get_prop(g, node_id, key);
    return v.type == GV_PROP_FLOAT64 ? v.as.f : fallback;
}

int graph_get_node_prop_bool(const GV_GraphDB *g, uint64_t node_id,
                              const char *key, int fallback)
{
    GV_PropValue v = node_get_prop(g, node_id, key);
    return v.type == GV_PROP_BOOL ? v.as.b : fallback;
}

int64_t graph_get_edge_prop_int64(const GV_GraphDB *g, uint64_t edge_id,
                                   const char *key, int64_t fallback)
{
    GV_PropValue v = edge_get_prop(g, edge_id, key);
    return v.type == GV_PROP_INT64 ? v.as.i : fallback;
}

double graph_get_edge_prop_float64(const GV_GraphDB *g, uint64_t edge_id,
                                    const char *key, double fallback)
{
    GV_PropValue v = edge_get_prop(g, edge_id, key);
    return v.type == GV_PROP_FLOAT64 ? v.as.f : fallback;
}

int graph_get_edge_prop_bool(const GV_GraphDB *g, uint64_t edge_id,
                              const char *key, int fallback)
{
    GV_PropValue v = edge_get_prop(g, edge_id, key);
    return v.type == GV_PROP_BOOL ? v.as.b : fallback;
}

int graph_find_nodes_by_prop(const GV_GraphDB *g, const char *key,
                             GV_PropValue min_val, GV_PropValue max_val,
                             uint64_t *out_ids, size_t max_count)
{
    if (!g || !key || !out_ids) return -1;
    graph_read_lock(g);
    int count = 0;
    if (min_val.type != GV_PROP_NULL && min_val.type == max_val.type && pidx_has_key(g, key)) {
        count = graph_prop_index_find_range(g->prop_index, key, min_val, max_val,
                                            out_ids, max_count);
        graph_read_unlock(g);
        return count;
    }
    for (size_t b = 0; b < g->node_bucket_count && (size_t)count < max_count; b++) {
        for (NodeEntry *e = g->node_buckets[b]; e && (size_t)count < max_count; e = e->next) {
            GV_GraphProp *p = gdb_prop_find(e->node.properties, key);
            if (!p || p->value.type != min_val.type) continue;
            if (gv_prop_compare(p->value, min_val) < 0) continue;
            if (gv_prop_compare(p->value, max_val) > 0) continue;
            out_ids[count++] = e->node.node_id;
        }
    }
    graph_read_unlock(g);
    return count;
}

int graph_index_node_prop(GV_GraphDB *g, const char *key)
{
    if (!g || !key) return -1;
    pthread_rwlock_wrlock(&g->rwlock);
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
            for (size_t b = 0; b < g->node_bucket_count && rc == 0; b++)
                for (NodeEntry *e = g->node_buckets[b]; e && rc == 0; e = e->next) {
                    GV_GraphProp *p = gdb_prop_find(e->node.properties, key);
                    if (p && graph_prop_index_add_node(g->prop_index, key, p->value,
                                                       e->node.node_id) != 0)
                        rc = -1;
                }
            if (rc != 0) pidx_drop(g);
        }
    }
    pthread_rwlock_unlock(&g->rwlock);
    return rc;
}

/** @brief Register (or with @p undo release) unique values of one entity; -1 on a conflict. */
static int schema_attach_entity(GV_GraphDB *g, GV_GraphSchema *s, int is_edge, uint64_t id,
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
    (void)g;
    return 0;
}

/** @brief Run schema_attach_entity over every node and edge; -1 at the first failure. */
static int schema_attach_all(GV_GraphDB *g, GV_GraphSchema *s, int undo)
{
    int rc = 0;
    for (size_t b = 0; b < g->node_bucket_count; b++)
        for (NodeEntry *e = g->node_buckets[b]; e; e = e->next)
            if (schema_attach_entity(g, s, 0, e->node.node_id, e->node.labels,
                                     e->node.label_count, e->node.properties, undo) != 0)
                rc = -1;
    for (size_t b = 0; b < g->edge_bucket_count; b++)
        for (EdgeEntry *e = g->edge_buckets[b]; e; e = e->next)
            if (schema_attach_entity(g, s, 1, e->edge.edge_id, e->edge.labels,
                                     e->edge.label_count, e->edge.properties, undo) != 0)
                rc = -1;
    return rc;
}

int graph_set_schema(GV_GraphDB *g, GV_GraphSchema *schema)
{
    if (!g) return -1;
    pthread_rwlock_wrlock(&g->rwlock);
    int rc = 0;
    if (schema && schema_attach_all(g, schema, 0) != 0) {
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
        size_t n = e->node.prop_count;
        const char **keys = (const char **)gv_alloc((n ? n : 1) * sizeof(char *));
        GV_PropValue *vals = (GV_PropValue *)gv_alloc((n ? n : 1) * sizeof(GV_PropValue));
        if (!keys || !vals) rc = -1;
        size_t k = 0;
        for (const GV_GraphProp *p = e->node.properties; rc == 0 && p && k < n; p = p->next, k++) {
            keys[k] = p->key;
            vals[k] = p->value;
        }
        for (size_t i = 0; rc == 0 && i < e->node.label_count; i++)
            rc = graph_schema_validate_node(g->schema, e->node.labels[i], keys, vals, k,
                                            error_buf, error_buf_len);
        gv_free(keys);
        gv_free(vals);
    }
    graph_read_unlock(g);
    return rc;
}

int graph_get_edges_out(const GV_GraphDB *g, uint64_t node_id,
                           uint64_t *out_ids, size_t max_count)
{
    if (!g || !out_ids) return -1;

    graph_read_lock(g);

    NodeEntry *e = gdb_find_node_entry(g, node_id);
    if (!e) {
        graph_read_unlock(g);
        return -1;
    }

    size_t n = e->node.out_count;
    if (n > max_count) n = max_count;
    for (size_t i = 0; i < n; i++) {
        out_ids[i] = e->node.out_edges[i].edge_id;
    }

    graph_read_unlock(g);
    return (int)n;
}

int graph_get_edges_in(const GV_GraphDB *g, uint64_t node_id,
                          uint64_t *out_ids, size_t max_count)
{
    if (!g || !out_ids) return -1;

    graph_read_lock(g);

    NodeEntry *e = gdb_find_node_entry(g, node_id);
    if (!e) {
        graph_read_unlock(g);
        return -1;
    }

    size_t n = e->node.in_count;
    if (n > max_count) n = max_count;
    for (size_t i = 0; i < n; i++) {
        out_ids[i] = e->node.in_edges[i].edge_id;
    }

    graph_read_unlock(g);
    return (int)n;
}

int graph_get_neighbors(const GV_GraphDB *g, uint64_t node_id,
                           uint64_t *out_ids, size_t max_count)
{
    if (!g || !out_ids) return -1;

    graph_read_lock(g);

    NodeEntry *e = gdb_find_node_entry(g, node_id);
    if (!e) {
        graph_read_unlock(g);
        return -1;
    }

    size_t total_refs = e->node.out_count + e->node.in_count;
    VisitedSet seen;
    if (gdb_visited_init(&seen, total_refs > 16 ? total_refs * 2 : 32) != 0) {
        graph_read_unlock(g);
        return -1;
    }

    int count = 0;
    for (size_t i = 0; i < e->node.out_count && (size_t)count < max_count; i++) {
        uint64_t nid = e->node.out_edges[i].neighbor_id;
        if (gdb_visited_insert(&seen, nid) == 1) {
            out_ids[count++] = nid;
        }
    }
    for (size_t i = 0; i < e->node.in_count && (size_t)count < max_count; i++) {
        uint64_t nid = e->node.in_edges[i].neighbor_id;
        if (gdb_visited_insert(&seen, nid) == 1) {
            out_ids[count++] = nid;
        }
    }

    gdb_visited_free(&seen);
    graph_read_unlock(g);
    return count;
}

int graph_get_out_neighbors_typed(const GV_GraphDB *g, uint64_t node_id,
                                  const char *predicate,
                                  uint64_t *out_ids, size_t max_count)
{
    if (!g || !out_ids) return -1;

    graph_read_lock(g);

    NodeEntry *e = gdb_find_node_entry(g, node_id);
    if (!e) {
        graph_read_unlock(g);
        return -1;
    }

    int count = 0;
    for (size_t i = 0; i < e->node.out_count && (size_t)count < max_count; i++) {
        if (predicate) {
            EdgeEntry *ee = gdb_find_edge_entry(g, e->node.out_edges[i].edge_id);
            const char *lbl = ee ? ee->edge.label : NULL;
            if (!lbl || strcmp(lbl, predicate) != 0) continue;
        }
        out_ids[count++] = e->node.out_edges[i].neighbor_id;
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
