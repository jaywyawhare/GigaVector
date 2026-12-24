/**
 * @file graph_db_paged.c
 * @brief GVGR v5 and v4: a graph snapshot that is mapped at open and turned into entries record by record on first use.
 */
#define _POSIX_C_SOURCE 200112L

#include "features/graph_db_internal.h"
#include "core/memory.h"
#include "core/utils.h"
#include "gv_wal_codec.h"
#include "storage/page_file.h"

#include <stdlib.h>
#include <string.h>

#define GDB_PAGED_NATIVE (GV_LITTLE_ENDIAN && SIZE_MAX > UINT32_MAX)
#define GDB_NO_AUX UINT64_MAX
#define GDB_HEAD_BYTES 40u

enum {
    SEC_HEAD = 1, SEC_NODE_AUX, SEC_NODES, SEC_OUT, SEC_IN, SEC_EDGE_AUX, SEC_EDGES, SEC_LABEL_IDS, SEC_LABELS, SEC_STRINGS,
    SEC_OUT_TAG, SEC_IN_TAG
};

typedef struct {
    uint64_t id;
    uint64_t out, in;
    uint32_t out_count, in_count;
    uint32_t label, pad;
    uint64_t aux;
} NodeRec;

typedef struct {
    uint64_t id;
    uint64_t source, target;
    uint32_t label;
    float weight;
    uint64_t aux;
} EdgeRec;

typedef struct {
    uint32_t label, pad;
    uint64_t count;
} LabelRec;

/**
 * Records of one kind, sorted by id, and which of them became entries. A blob is u32 count, (str key, u8 type,
 * str repr)*, u32 count, str label*; a str is u32 length and bytes, followed in v5 by a zero byte.
 */
typedef struct {
    const uint8_t *recs;
    size_t stride;
    size_t n;
    size_t left;
    size_t loaded;
    uint64_t *taken;
    const uint8_t *aux;
    uint64_t aux_len;
    uint32_t nul;
} RecTable;

struct GV_GdbBase {
    GV_PageFile *pf;
    pthread_mutex_t mu;
    RecTable nodes, edges;
    GV_GraphEdgeRef *out, *in;
    GV_GdbEdgeTag *out_tag, *in_tag;
    uint64_t n_out, n_in;
    char **labels;
    uint32_t n_labels;
};

static uint64_t rec_id(const RecTable *t, size_t i) {
    return gv_get_u64(t->recs + i * t->stride);
}

/** @brief Position of @p id in @p t, or SIZE_MAX. */
static size_t rec_find(const RecTable *t, uint64_t id) {
    if (t->n == 0 || id < rec_id(t, 0)) return SIZE_MAX;
    uint64_t guess = id - rec_id(t, 0);
    if (guess < t->n && rec_id(t, (size_t)guess) == id) return (size_t)guess;
    size_t lo = 0, hi = guess < t->n ? (size_t)guess : t->n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        uint64_t v = rec_id(t, mid);
        if (v == id) return mid;
        if (v < id) lo = mid + 1;
        else hi = mid;
    }
    return SIZE_MAX;
}

static int rec_taken(const RecTable *t, size_t i) {
    return (int)((__atomic_load_n(&t->taken[i >> 6], __ATOMIC_ACQUIRE) >> (i & 63)) & 1u);
}

static void rec_take(RecTable *t, size_t i) {
    __atomic_fetch_or(&t->taken[i >> 6], (uint64_t)1 << (i & 63), __ATOMIC_RELEASE);
    __atomic_store_n(&t->left, t->left - 1, __ATOMIC_RELEASE);
    t->loaded++;
}

static void rec_give_back(RecTable *t, size_t i) {
    t->taken[i >> 6] &= ~((uint64_t)1 << (i & 63));
    t->left++;
}

/** @brief The length-prefixed property and label blob at @p off; NULL when out of range. */
static const uint8_t *rec_aux(const RecTable *t, uint64_t off, uint32_t *len) {
    if (off > t->aux_len) return NULL;
    const uint8_t *end = t->aux + t->aux_len;
    const uint8_t *p = gv_wal_get_u32(t->aux + off, end, len);
    return p != NULL && *len <= (size_t)(end - p) ? p : NULL;
}

typedef struct {
    const char *key, *val;
    uint32_t key_len, val_len;
    uint8_t type;
} AuxProp;

/** @brief Read a blob string without copying it; NULL when truncated. */
static const uint8_t *aux_str(const uint8_t *p, const uint8_t *end, uint32_t nul, const char **s, uint32_t *n) {
    if ((p = gv_wal_get_u32(p, end, n)) == NULL || (uint64_t)*n + nul > (uint64_t)(end - p) || (nul && p[*n] != 0))
        return NULL;
    *s = (const char *)p;
    return p + *n + nul;
}

static const uint8_t *aux_prop(const uint8_t *p, const uint8_t *end, uint32_t nul, AuxProp *a) {
    if ((p = aux_str(p, end, nul, &a->key, &a->key_len)) == NULL || (p = gv_wal_get_u8(p, end, &a->type)) == NULL)
        return NULL;
    return aux_str(p, end, nul, &a->val, &a->val_len);
}

static char *dup_bytes(const char *s, uint32_t n) {
    char *d = (char *)gv_alloc((size_t)n + 1);
    if (d == NULL) return NULL;
    memcpy(d, s, n);
    d[n] = '\0';
    return d;
}

/** @brief Decode a property and label blob; 0, or -1 when malformed or out of memory. */
static int aux_decode(const RecTable *t, uint64_t off, GV_GraphProp **props, size_t *n_props,
                      char ***labels, size_t *n_labels, size_t *cap) {
    if (off == GDB_NO_AUX) return 0;
    uint32_t len, n;
    const uint8_t *p = rec_aux(t, off, &len);
    const uint8_t *end = p ? p + len : NULL;
    if (p == NULL || (p = gv_wal_get_u32(p, end, &n)) == NULL) return -1;
    for (GV_GraphProp **tail = props; n > 0; n--) {
        AuxProp a;
        if ((p = aux_prop(p, end, t->nul, &a)) == NULL) return -1;
        GV_GraphProp *prop = (GV_GraphProp *)gv_calloc(1, sizeof(*prop));
        if (prop == NULL) return -1;
        *tail = prop;
        tail = &prop->next;
        (*n_props)++;
        prop->key = dup_bytes(a.key, a.key_len);
        char *repr = dup_bytes(a.val, a.val_len);
        if (repr && a.type == GV_PROP_STRING) {
            prop->value.type = GV_PROP_STRING;
            prop->value.as.s = repr;
        } else if (repr) {
            prop->value = a.type == GV_PROP_NULL ? gv_prop_null() : gv_prop_parse(repr, (GV_PropType)a.type);
            gv_free(repr);
        }
        if (prop->key == NULL || repr == NULL || (prop->value.type == GV_PROP_STRING && prop->value.as.s == NULL))
            return -1;
    }
    if ((p = gv_wal_get_u32(p, end, &n)) == NULL) return -1;
    for (; n > 0; n--) {
        const char *s;
        uint32_t sl;
        p = aux_str(p, end, t->nul, &s, &sl);
        char *l = p ? dup_bytes(s, sl) : NULL;
        int rc = l ? gdb_labels_add(labels, n_labels, cap, l) : -1;
        gv_free(l);
        if (rc < 0) return -1;
    }
    return 0;
}

/** @brief Value of @p key in a blob without copying it: 1 found, 0 absent, -1 when only an entry can hold it. */
static int aux_get(const RecTable *t, uint64_t off, const char *key, GV_PropValue *v) {
    uint32_t len, n;
    size_t key_len = strlen(key);
    if (off == GDB_NO_AUX) return 0;
    const uint8_t *p = rec_aux(t, off, &len);
    const uint8_t *end = p ? p + len : NULL;
    if (p == NULL || (p = gv_wal_get_u32(p, end, &n)) == NULL) return -1;
    for (; n > 0; n--) {
        AuxProp a;
        if ((p = aux_prop(p, end, t->nul, &a)) == NULL) return -1;
        if (a.key_len != key_len || memcmp(a.key, key, key_len) != 0) continue;
        char num[64];
        switch (a.type) {
        case GV_PROP_NULL:
            *v = gv_prop_null();
            return 1;
        case GV_PROP_STRING:
            v->type = GV_PROP_STRING;
            v->as.s = (char *)(uintptr_t)a.val;
            return t->nul ? 1 : -1;
        case GV_PROP_INT64:
        case GV_PROP_FLOAT64:
        case GV_PROP_BOOL:
            if (a.val_len >= sizeof(num)) return -1;
            memcpy(num, a.val, a.val_len);
            num[a.val_len] = '\0';
            *v = gv_prop_parse(num, (GV_PropType)a.type);
            if (v->type != GV_PROP_STRING) return 1;
            gv_prop_free(v);
            return -1;
        default:
            return -1;
        }
    }
    return 0;
}

static const NodeRec *node_rec(const struct GV_GdbBase *b, size_t i) {
    return (const NodeRec *)(const void *)b->nodes.recs + i;
}

static const EdgeRec *edge_rec(const struct GV_GdbBase *b, size_t i) {
    return (const EdgeRec *)(const void *)b->edges.recs + i;
}

/** @brief 1 when the label and adjacency ranges of node record @p r lie inside the snapshot. */
static int node_rec_ok(const struct GV_GdbBase *b, const NodeRec *r) {
    return r->label < b->n_labels && r->out <= b->n_out && r->out_count <= b->n_out - r->out &&
           r->in <= b->n_in && r->in_count <= b->n_in - r->in;
}

/** @brief Turn node record @p i into a published entry (base lock held); NULL on failure. */
static NodeEntry *node_load(GV_GraphDB *g, size_t i) {
    struct GV_GdbBase *b = g->base;
    const NodeRec *r = node_rec(b, i);
    if (!node_rec_ok(b, r)) return NULL;
    NodeEntry *e = gdb_node_pool_alloc(g);
    if (e == NULL) return NULL;
    GV_GraphNode *n = &e->node;
    n->node_id = r->id;
    n->label = b->labels[r->label];
    gdb_labels_borrow(&n->label, &n->labels, &n->label_count, &n->label_cap);
    n->out_edges = r->out_count ? b->out + r->out : NULL;
    n->out_count = r->out_count;
    n->in_edges = r->in_count ? b->in + r->in : NULL;
    n->in_count = r->in_count;
    if (aux_decode(&b->nodes, r->aux, &n->properties, &n->prop_count, &n->labels, &n->label_count,
                   &n->label_cap) != 0) {
        gdb_node_pool_free(g, e);
        return NULL;
    }
    NodeEntry **slot = &g->node_buckets[hash_u64(r->id, g->node_bucket_count)];
    e->next = *slot;
    __atomic_store_n(slot, e, __ATOMIC_RELEASE);
    rec_take(&b->nodes, i);
    return e;
}

/** @brief Turn edge record @p i into a published entry (base lock held); NULL on failure. */
static EdgeEntry *edge_load(GV_GraphDB *g, size_t i) {
    struct GV_GdbBase *b = g->base;
    const EdgeRec *r = edge_rec(b, i);
    if (r->label >= b->n_labels) return NULL;
    EdgeEntry *e = gdb_edge_pool_alloc(g);
    if (e == NULL) return NULL;
    GV_GraphEdge *d = &e->edge;
    d->edge_id = r->id;
    d->source_id = r->source;
    d->target_id = r->target;
    d->weight = r->weight;
    d->label = b->labels[r->label];
    gdb_labels_borrow(&d->label, &d->labels, &d->label_count, &d->label_cap);
    if (aux_decode(&b->edges, r->aux, &d->properties, &d->prop_count, &d->labels, &d->label_count,
                   &d->label_cap) != 0) {
        gdb_edge_pool_free(g, e);
        return NULL;
    }
    EdgeEntry **slot = &g->edge_buckets[hash_u64(r->id, g->edge_bucket_count)];
    e->next = *slot;
    __atomic_store_n(slot, e, __ATOMIC_RELEASE);
    rec_take(&b->edges, i);
    return e;
}

NodeEntry *gdb_base_node(GV_GraphDB *g, uint64_t id) {
    struct GV_GdbBase *b = g->base;
    if (__atomic_load_n(&b->nodes.left, __ATOMIC_ACQUIRE) == 0) return gdb_bucket_node(g, id);
    size_t i = rec_find(&b->nodes, id);
    if (i == SIZE_MAX) return NULL;
    pthread_mutex_lock(&b->mu);
    NodeEntry *e = rec_taken(&b->nodes, i) ? gdb_bucket_node(g, id) : node_load(g, i);
    pthread_mutex_unlock(&b->mu);
    return e;
}

EdgeEntry *gdb_base_edge(GV_GraphDB *g, uint64_t id) {
    struct GV_GdbBase *b = g->base;
    if (__atomic_load_n(&b->edges.left, __ATOMIC_ACQUIRE) == 0) return gdb_bucket_edge(g, id);
    size_t i = rec_find(&b->edges, id);
    if (i == SIZE_MAX) return NULL;
    pthread_mutex_lock(&b->mu);
    EdgeEntry *e = rec_taken(&b->edges, i) ? gdb_bucket_edge(g, id) : edge_load(g, i);
    pthread_mutex_unlock(&b->mu);
    return e;
}

/** @brief Position of record @p id while it has no entry, or SIZE_MAX. */
static size_t rec_untaken(const RecTable *t, uint64_t id) {
    if (__atomic_load_n(&t->left, __ATOMIC_ACQUIRE) == 0) return SIZE_MAX;
    size_t i = rec_find(t, id);
    return i == SIZE_MAX || rec_taken(t, i) ? SIZE_MAX : i;
}

int gdb_node_adj(const GV_GraphDB *g, uint64_t id, GV_GdbAdj *adj) {
    const struct GV_GdbBase *b = g->base;
    size_t i = b ? rec_untaken(&b->nodes, id) : SIZE_MAX;
    if (i != SIZE_MAX) {
        const NodeRec *r = node_rec(b, i);
        if (!node_rec_ok(b, r)) return -1;
        *adj = (GV_GdbAdj){b->out + r->out, b->in + r->in, b->out_tag ? b->out_tag + r->out : NULL,
                           b->in_tag ? b->in_tag + r->in : NULL, r->out_count, r->in_count};
        return 0;
    }
    const NodeEntry *e = gdb_bucket_node(g, id);
    if (e == NULL) return -1;
    const GV_GraphNode *n = &e->node;
    *adj = (GV_GdbAdj){n->out_edges, n->in_edges, NULL, NULL, n->out_count, n->in_count};
    adj->out_tag = n->out_cap ? (const GV_GdbEdgeTag *)(const void *)(n->out_edges + n->out_cap)
                              : gdb_base_tags(g, n->out_edges);
    adj->in_tag = n->in_cap ? (const GV_GdbEdgeTag *)(const void *)(n->in_edges + n->in_cap)
                            : gdb_base_tags(g, n->in_edges);
    return 0;
}

GV_GdbEdgeTag *gdb_base_tags(const GV_GraphDB *g, const GV_GraphEdgeRef *refs) {
    const struct GV_GdbBase *b = g->base;
    if (b == NULL || b->out_tag == NULL || refs == NULL) return NULL;
    uintptr_t p = (uintptr_t)refs, out = (uintptr_t)b->out, in = (uintptr_t)b->in;
    if (p >= out && p < out + b->n_out * sizeof(*refs)) return b->out_tag + (refs - b->out);
    return p >= in && p < in + b->n_in * sizeof(*refs) ? b->in_tag + (refs - b->in) : NULL;
}

GV_GdbEdgeTag gdb_edge_tag(const GV_GraphDB *g, uint64_t id) {
    const struct GV_GdbBase *b = g->base;
    GV_GdbEdgeTag none = {GV_GDB_NO_LABEL, 1.0f};
    size_t i = b ? rec_untaken(&b->edges, id) : SIZE_MAX;
    if (i != SIZE_MAX) {
        const EdgeRec *r = edge_rec(b, i);
        return r->label < b->n_labels ? (GV_GdbEdgeTag){gdb_intern_number(b->labels[r->label]), r->weight} : none;
    }
    const EdgeEntry *e = gdb_bucket_edge(g, id);
    return e ? (GV_GdbEdgeTag){gdb_intern_number(e->edge.label), e->edge.weight} : none;
}

int gdb_get_prop(const GV_GraphDB *g, int is_edge, uint64_t id, const char *key, GV_PropValue *v) {
    const struct GV_GdbBase *b = g->base;
    const RecTable *t = !b ? NULL : is_edge ? &b->edges : &b->nodes;
    size_t i = t ? rec_untaken(t, id) : SIZE_MAX;
    if (i != SIZE_MAX) {
        int rc = aux_get(t, is_edge ? edge_rec(b, i)->aux : node_rec(b, i)->aux, key, v);
        if (rc >= 0) return rc;
    }
    const GV_GraphProp *head = NULL;
    if (is_edge) {
        const EdgeEntry *e = gdb_find_edge_entry(g, id);
        if (e) head = e->edge.properties;
    } else {
        const NodeEntry *e = gdb_find_node_entry(g, id);
        if (e) head = e->node.properties;
    }
    const GV_GraphProp *p = gdb_prop_find((GV_GraphProp *)(uintptr_t)head, key);
    if (p) *v = p->value;
    return p != NULL;
}

void gdb_node_adj_block(const GV_GraphDB *g, const uint64_t *ids, size_t n, GV_GdbAdj *adj) {
    const RecTable *t = g->base && __atomic_load_n(&g->base->nodes.left, __ATOMIC_ACQUIRE) > 0 ? &g->base->nodes : NULL;
    uint64_t first = t && t->n > 0 ? rec_id(t, 0) : 0;
    for (size_t i = 0; i < n; i++) {
        if (t && ids[i] - first < t->n) __builtin_prefetch(t->recs + (size_t)(ids[i] - first) * t->stride);
        else __builtin_prefetch(&g->node_buckets[hash_u64(ids[i], g->node_bucket_count)]);
    }
    for (size_t i = 0; t == NULL && i < n; i++) {
        const NodeEntry *e = __atomic_load_n(&g->node_buckets[hash_u64(ids[i], g->node_bucket_count)], __ATOMIC_ACQUIRE);
        __builtin_prefetch(e);
        if (e) __builtin_prefetch(&e->node.in_count);
    }
    for (size_t i = 0; i < n; i++) {
        if (gdb_node_adj(g, ids[i], &adj[i]) != 0) adj[i] = (GV_GdbAdj){0};
        __builtin_prefetch(adj[i].out);
        __builtin_prefetch(adj[i].in);
    }
}

int gdb_base_load_all(const GV_GraphDB *cg, int what) {
    GV_GraphDB *g = (GV_GraphDB *)(uintptr_t)cg;
    struct GV_GdbBase *b = g->base;
    if (b == NULL) return 0;
    int nodes = (what & GV_GDB_NODES) && __atomic_load_n(&b->nodes.left, __ATOMIC_ACQUIRE) > 0;
    int edges = (what & GV_GDB_EDGES) && __atomic_load_n(&b->edges.left, __ATOMIC_ACQUIRE) > 0;
    if (!nodes && !edges) return 0;
    int rc = 0;
    pthread_mutex_lock(&b->mu);
    for (size_t i = 0; nodes && rc == 0 && b->nodes.left > 0 && i < b->nodes.n; i++)
        if (!rec_taken(&b->nodes, i) && node_load(g, i) == NULL) rc = -1;
    for (size_t i = 0; edges && rc == 0 && b->edges.left > 0 && i < b->edges.n; i++)
        if (!rec_taken(&b->edges, i) && edge_load(g, i) == NULL) rc = -1;
    pthread_mutex_unlock(&b->mu);
    return rc;
}

/** @brief Leave an unchanged node to its record again: 1, or 0 when the entry must stay. */
static int node_give_back(GV_GraphDB *g, const void *entry) {
    const NodeEntry *e = (const NodeEntry *)entry;
    const GV_GraphNode *n = &e->node;
    struct GV_GdbBase *b = g->base;
    if (e->dirty || e->ext || n->out_cap || n->in_cap) return 0;
    size_t i = rec_find(&b->nodes, n->node_id);
    if (i == SIZE_MAX) return 0;
    const NodeRec *r = node_rec(b, i);
    if (n->out_count != r->out_count || n->in_count != r->in_count) return 0;
    rec_give_back(&b->nodes, i);
    return 1;
}

/** @brief Leave an unchanged edge to its record again: 1, or 0 when the entry must stay. */
static int edge_give_back(GV_GraphDB *g, const void *entry) {
    const EdgeEntry *e = (const EdgeEntry *)entry;
    size_t i = e->dirty || e->ext ? SIZE_MAX : rec_find(&g->base->edges, e->edge.edge_id);
    if (i == SIZE_MAX) return 0;
    rec_give_back(&g->base->edges, i);
    return 1;
}

void gdb_base_trim(GV_GraphDB *g) {
    struct GV_GdbBase *b = g->base;
    if (b == NULL || b->nodes.loaded + b->edges.loaded <= g->record_limit) return;
    size_t live = g->node_count - b->nodes.left + g->edge_count - b->edges.left;
    if (b->nodes.loaded + b->edges.loaded <= live / 4) return;
    gdb_evict_entries(g, 0, node_give_back);
    gdb_evict_entries(g, 1, edge_give_back);
    b->nodes.loaded = b->edges.loaded = 0;
}

void gdb_each_node_prop(const GV_GraphDB *g, const char *key, GV_GdbPropFn fn, void *ctx) {
    const RecTable *t = g->base ? &g->base->nodes : NULL;
    GV_PropValue v = gv_prop_null();
    for (size_t i = 0; t && i < t->n; i++) {
        uint64_t id = rec_id(t, i);
        if (gdb_get_prop(g, 0, id, key, &v) && fn(ctx, id, &v) != 0) return;
    }
    for (size_t b = 0; b < g->node_bucket_count; b++)
        for (const NodeEntry *e = __atomic_load_n(&g->node_buckets[b], __ATOMIC_ACQUIRE); e; e = e->next) {
            const GV_GraphProp *p = gdb_prop_find(e->node.properties, key);
            if (p && (!t || rec_find(t, e->node.node_id) == SIZE_MAX) && fn(ctx, e->node.node_id, &p->value) != 0) return;
        }
}

void gdb_base_lock(const GV_GraphDB *g) {
    if (g->base) pthread_mutex_lock(&g->base->mu);
}

void gdb_base_unlock(const GV_GraphDB *g) {
    if (g->base) pthread_mutex_unlock(&g->base->mu);
}

size_t gdb_base_node_ids(const GV_GraphDB *g, uint64_t *out, size_t max) {
    size_t n = 0;
    const RecTable *t = g->base ? &g->base->nodes : NULL;
    for (size_t i = 0; t && t->left > 0 && i < t->n && n < max; i++)
        if (!rec_taken(t, i)) out[n++] = rec_id(t, i);
    return n;
}

void gdb_base_free(GV_GraphDB *g) {
    struct GV_GdbBase *b = g->base;
    if (b == NULL) return;
    g->base = NULL;
    gv_pf_unref(b->pf);
    pthread_mutex_destroy(&b->mu);
    gv_free(b->nodes.taken);
    gv_free(b->edges.taken);
    gv_free(b->labels);
    gv_free(b);
}

/** @brief Append @p s as a blob string. */
static void put_str(GV_WalBuf *b, const char *s, size_t n) {
    if (n > UINT32_MAX) b->overflow = 1;
    gv_wal_put_u32(b, (uint32_t)n);
    gv_wal_put_bytes(b, s, n);
    gv_wal_put_u8(b, 0);
}

/** Label strings numbered in order of first use while a snapshot is written. */
typedef struct {
    const char **names;
    size_t n, cap;
    uint32_t *slots;
    size_t slot_count;
    uint32_t last;
    int oom;
} LabelTab;

/** @brief Number of @p s in @p t, adding it when new. */
static uint32_t label_id(LabelTab *t, const char *s) {
    if (s == NULL) s = "";
    if (t->n > 0 && (t->names[t->last] == s || strcmp(t->names[t->last], s) == 0)) return t->last;
    if (t->oom) return 0;
    if ((t->n + 1) * 2 > t->slot_count) {
        size_t nc = t->slot_count ? t->slot_count * 2 : 64;
        uint32_t *ns = (uint32_t *)gv_calloc(nc, sizeof(uint32_t));
        const char **nn = ns ? (const char **)gv_realloc((void *)t->names, nc / 2 * sizeof(*nn)) : NULL;
        if (nn) t->names = nn;
        if (nn == NULL || nc > UINT32_MAX) {
            gv_free(ns);
            t->oom = 1;
            return 0;
        }
        for (size_t i = 0; i < t->n; i++) {
            size_t h = hash_str(nn[i]) & (nc - 1);
            while (ns[h]) h = (h + 1) & (nc - 1);
            ns[h] = (uint32_t)i + 1;
        }
        gv_free(t->slots);
        t->slots = ns;
        t->slot_count = nc;
    }
    size_t h = hash_str(s) & (t->slot_count - 1);
    for (; t->slots[h]; h = (h + 1) & (t->slot_count - 1))
        if (strcmp(t->names[t->slots[h] - 1], s) == 0) return t->last = t->slots[h] - 1;
    t->names[t->n] = s;
    t->slots[h] = (uint32_t)++t->n;
    return t->last = (uint32_t)t->n - 1;
}

/** One record to write: an entry, or with @p e NULL the base record carrying the same id. */
typedef struct {
    uint64_t id;
    const void *e;
    uint64_t aux;
} SaveItem;

static int item_cmp(const void *a, const void *b) {
    uint64_t x = ((const SaveItem *)a)->id, y = ((const SaveItem *)b)->id;
    return (x > y) - (x < y);
}

/** @brief Every node (or edge) of @p g sorted by id; NULL on failure. Entries loaded later equal their records. */
static SaveItem *save_items(const GV_GraphDB *g, int edges, size_t total) {
    SaveItem *it = (SaveItem *)gv_alloc((total ? total : 1) * sizeof(*it));
    void **live = (void **)gv_alloc((total ? total : 1) * sizeof(*live));
    if (it == NULL || live == NULL) {
        gv_free(it);
        gv_free(live);
        return NULL;
    }
    gdb_base_lock(g);
    const RecTable *t = !g->base ? NULL : edges ? &g->base->edges : &g->base->nodes;
    size_t left = t ? t->left : 0;
    size_t n = gdb_live_entries(g, edges, live, total);
    int sorted = 1;
    if (n + left == total) {
        SaveItem *hi = it + left;
        for (size_t i = 0; i < n; i++) {
            hi[i].e = live[i];
            hi[i].id = edges ? ((const EdgeEntry *)live[i])->edge.edge_id : ((const NodeEntry *)live[i])->node.node_id;
            if (i > 0 && hi[i].id <= hi[i - 1].id) sorted = 0;
        }
        if (!sorted) qsort(hi, n, sizeof(*hi), item_cmp);
        size_t w = 0, k = 0;
        for (size_t i = 0; left > 0 && i < t->n; i++) {
            if (rec_taken(t, i)) continue;
            uint64_t id = rec_id(t, i);
            while (k < n && hi[k].id < id) it[w++] = hi[k++];
            it[w++] = (SaveItem){.id = id};
        }
    }
    gdb_base_unlock(g);
    gv_free(live);
    if (n + left != total) {
        gv_free(it);
        return NULL;
    }
    return it;
}

/** @brief Write the blob collected in @p b; its offset. */
static uint64_t aux_flush(GV_PfWriter *w, GV_WalBuf *b) {
    uint64_t at = gv_pfw_section_pos(w);
    if (b->overflow || b->len > UINT32_MAX) {
        b->overflow = 1;
        return GDB_NO_AUX;
    }
    gv_pfw_u32(w, (uint32_t)b->len);
    gv_pfw_write(w, b->buf, b->len);
    return at;
}

/** @brief Write the blob of @p props and the labels after the first; its offset, or GDB_NO_AUX when empty. */
static uint64_t aux_write(GV_PfWriter *w, GV_WalBuf *b, const GV_GraphProp *props, char *const *labels, size_t nl) {
    if (props == NULL && nl <= 1) return GDB_NO_AUX;
    uint32_t n = 0;
    for (const GV_GraphProp *p = props; p; p = p->next) n++;
    b->len = 0;
    gv_wal_put_u32(b, n);
    for (const GV_GraphProp *p = props; p; p = p->next) {
        char *tmp = p->value.type == GV_PROP_STRING ? NULL : gv_prop_to_string(p->value);
        const char *repr = p->value.type == GV_PROP_STRING ? p->value.as.s : tmp;
        put_str(b, p->key, strlen(p->key));
        gv_wal_put_u8(b, (uint8_t)p->value.type);
        put_str(b, repr, repr ? strlen(repr) : 0);
        if (repr == NULL) b->overflow = 1;
        gv_free(tmp);
    }
    gv_wal_put_u32(b, nl > 1 ? (uint32_t)(nl - 1) : 0);
    for (size_t i = 1; i < nl; i++) put_str(b, labels[i], strlen(labels[i]));
    return aux_flush(w, b);
}

/** @brief Copy the blob of a base record, adding the zero bytes a v4 blob lacks; its new offset. */
static uint64_t aux_copy(GV_PfWriter *w, GV_WalBuf *b, const RecTable *t, uint64_t off) {
    uint32_t len, n = 0;
    if (off == GDB_NO_AUX) return off;
    const uint8_t *p = rec_aux(t, off, &len);
    const uint8_t *end = p ? p + len : NULL;
    b->len = 0;
    if (p && t->nul) {
        gv_wal_put_bytes(b, p, len);
        return aux_flush(w, b);
    }
    if (p && (p = gv_wal_get_u32(p, end, &n)) != NULL) gv_wal_put_u32(b, n);
    for (; p && n > 0; n--) {
        AuxProp a;
        if ((p = aux_prop(p, end, 0, &a)) == NULL) break;
        put_str(b, a.key, a.key_len);
        gv_wal_put_u8(b, a.type);
        put_str(b, a.val, a.val_len);
    }
    if (p && (p = gv_wal_get_u32(p, end, &n)) != NULL) gv_wal_put_u32(b, n);
    for (; p && n > 0; n--) {
        const char *s;
        uint32_t sl;
        if ((p = aux_str(p, end, 0, &s, &sl)) != NULL) put_str(b, s, sl);
    }
    if (p == NULL) b->overflow = 1;
    return aux_flush(w, b);
}

static const NodeRec *base_node_rec(const GV_GraphDB *g, uint64_t id) {
    size_t i = rec_find(&g->base->nodes, id);
    return (const NodeRec *)(const void *)g->base->nodes.recs + (i == SIZE_MAX ? 0 : i);
}

static const EdgeRec *base_edge_rec(const GV_GraphDB *g, uint64_t id) {
    size_t i = rec_find(&g->base->edges, id);
    return (const EdgeRec *)(const void *)g->base->edges.recs + (i == SIZE_MAX ? 0 : i);
}

/** @brief Write the tags of @p c refs with labels numbered as in the file; @p number caches that numbering. */
static void write_tags(const GV_GraphDB *g, GV_PfWriter *w, LabelTab *lt, uint32_t *number,
                       const GV_GraphEdgeRef *refs, const GV_GdbEdgeTag *tags, size_t c) {
    GV_GdbEdgeTag buf[256];
    for (size_t at = 0; at < c;) {
        size_t n = 0;
        for (; n < 256 && at < c; n++, at++) {
            buf[n] = tags ? tags[at] : gdb_edge_tag(g, refs[at].edge_id);
            uint32_t l = buf[n].label;
            if (l >= g->strtab_count) continue;
            if (number[l] == UINT32_MAX) number[l] = label_id(lt, g->strtab_names[l]);
            buf[n].label = number[l];
        }
        gv_pfw_write(w, buf, n * sizeof(*buf));
    }
}

/** @brief Write the node sections; 0 or -1. */
static int write_nodes(const GV_GraphDB *g, GV_PfWriter *w, LabelTab *lt, GV_WalBuf *b) {
    size_t n = g->node_count;
    SaveItem *it = save_items(g, 0, n);
    if (it == NULL) return -1;
    gv_pfw_begin(w, SEC_NODE_AUX, 8);
    for (size_t i = 0; i < n; i++) {
        const NodeEntry *e = (const NodeEntry *)it[i].e;
        if (!e && !node_rec_ok(g->base, base_node_rec(g, it[i].id))) {
            gv_free(it);
            return -1;
        }
        it[i].aux = e ? aux_write(w, b, e->node.properties, e->node.labels, e->node.label_count)
                      : aux_copy(w, b, &g->base->nodes, base_node_rec(g, it[i].id)->aux);
    }
    gv_pfw_begin(w, SEC_NODES, 64);
    uint64_t out = 0, in = 0;
    int rc = 0;
    for (size_t i = 0; i < n; i++) {
        const NodeEntry *e = (const NodeEntry *)it[i].e;
        size_t no, ni;
        const char *label;
        if (e) {
            no = e->node.out_count;
            ni = e->node.in_count;
            label = e->node.label;
        } else {
            const NodeRec *o = base_node_rec(g, it[i].id);
            no = o->out_count;
            ni = o->in_count;
            label = g->base->labels[o->label];
        }
        NodeRec r = {.id = it[i].id, .out = out, .in = in, .out_count = (uint32_t)no, .in_count = (uint32_t)ni,
                     .label = label_id(lt, label), .aux = it[i].aux};
        if (no > UINT32_MAX || ni > UINT32_MAX) rc = -1;
        gv_pfw_write(w, &r, sizeof(r));
        out += no;
        in += ni;
    }
    uint32_t *number = (uint32_t *)gv_alloc((g->strtab_count + 1) * sizeof(uint32_t));
    if (number) memset(number, 0xff, (g->strtab_count + 1) * sizeof(uint32_t));
    else rc = -1;
    for (int pass = 0; rc == 0 && pass < 4; pass++) {
        static const uint32_t secs[] = {SEC_OUT, SEC_IN, SEC_OUT_TAG, SEC_IN_TAG};
        gv_pfw_begin(w, secs[pass], 64);
        for (size_t i = 0; i < n; i++) {
            GV_GdbAdj a;
            if (gdb_node_adj(g, it[i].id, &a) != 0) {
                rc = -1;
                break;
            }
            const GV_GraphEdgeRef *refs = pass & 1 ? a.in : a.out;
            size_t c = pass & 1 ? a.in_count : a.out_count;
            if (c > 0 && pass < 2) gv_pfw_write(w, refs, c * sizeof(*refs));
            else if (c > 0) write_tags(g, w, lt, number, refs, pass & 1 ? a.in_tag : a.out_tag, c);
        }
    }
    gv_free(number);
    gv_free(it);
    return rc;
}

/** @brief Write the edge sections; 0 or -1. */
static int write_edges(const GV_GraphDB *g, GV_PfWriter *w, LabelTab *lt, GV_WalBuf *b) {
    size_t n = g->edge_count;
    SaveItem *it = save_items(g, 1, n);
    if (it == NULL) return -1;
    gv_pfw_begin(w, SEC_EDGE_AUX, 8);
    for (size_t i = 0; i < n; i++) {
        const EdgeEntry *e = (const EdgeEntry *)it[i].e;
        if (!e && base_edge_rec(g, it[i].id)->label >= g->base->n_labels) {
            gv_free(it);
            return -1;
        }
        it[i].aux = e ? aux_write(w, b, e->edge.properties, e->edge.labels, e->edge.label_count)
                      : aux_copy(w, b, &g->base->edges, base_edge_rec(g, it[i].id)->aux);
    }
    gv_pfw_begin(w, SEC_EDGES, 64);
    for (size_t i = 0; i < n; i++) {
        const EdgeEntry *e = (const EdgeEntry *)it[i].e;
        EdgeRec r;
        if (e) {
            r = (EdgeRec){.source = e->edge.source_id, .target = e->edge.target_id, .weight = e->edge.weight,
                          .label = label_id(lt, e->edge.label)};
        } else {
            r = *base_edge_rec(g, it[i].id);
            r.label = label_id(lt, g->base->labels[r.label]);
        }
        r.id = it[i].id;
        r.aux = it[i].aux;
        gv_pfw_write(w, &r, sizeof(r));
    }
    gv_free(it);
    return 0;
}

int gdb_paged_supported(void) {
    return GDB_PAGED_NATIVE;
}

int gdb_paged_write(const GV_GraphDB *g, FILE *f) {
    GV_PfWriter w;
    LabelTab lt = {0};
    GV_WalBuf b;
    if (gv_pfw_open(&w, f) != 0) return -1;
    gv_wal_init(&b);
    gv_pfw_begin(&w, SEC_HEAD, 64);
    gv_pfw_write(&w, GV_GRAPH_MAGIC, GV_GRAPH_MAGIC_LEN);
    gv_pfw_u32(&w, GV_GRAPH_VERSION_PAGED);
    gv_pfw_u64(&w, (uint64_t)g->node_count);
    gv_pfw_u64(&w, (uint64_t)g->edge_count);
    gv_pfw_u64(&w, g->next_node_id);
    gv_pfw_u64(&w, g->next_edge_id);
    int rc = write_nodes(g, &w, &lt, &b);
    if (rc == 0) rc = write_edges(g, &w, &lt, &b);
    for (int pass = 0; pass < 2; pass++) {
        gv_pfw_begin(&w, pass == 0 ? SEC_LABEL_IDS : SEC_LABELS, 64);
        for (size_t s = 0; s < g->label_bucket_count; s++)
            for (const LabelEntry *e = g->label_buckets[s]; e; e = e->next) {
                if (e->count == 0) continue;
                LabelRec r = {.label = label_id(&lt, e->label), .count = e->count};
                if (pass == 0) gv_pfw_write(&w, e->ids, e->count * sizeof(*e->ids));
                else gv_pfw_write(&w, &r, sizeof(r));
            }
    }
    gv_pfw_begin(&w, SEC_STRINGS, 8);
    gv_pfw_u32(&w, (uint32_t)lt.n);
    for (size_t i = 0; i < lt.n; i++) gv_pfw_str(&w, lt.names[i]);
    if (lt.oom || b.overflow) rc = -1;
    gv_wal_free(&b);
    gv_free((void *)lt.names);
    gv_free(lt.slots);
    return gv_pfw_finish(&w) == 0 ? rc : -1;
}

/** @brief Load and verify a record table with its blobs; 0 or -1. */
static int table_open(GV_PageFile *pf, RecTable *t, uint32_t recs, uint32_t aux, size_t stride, uint64_t n,
                      uint32_t nul) {
    const void *p, *a;
    uint64_t want;
    if (n > SIZE_MAX / stride) return -1;
    (void)gv_pf_section(pf, aux, &want, NULL, 0);
    if (gv_pf_load(pf, recs, n * stride, &p) != 0 || gv_pf_load(pf, aux, want, &a) != 0) return -1;
    *t = (RecTable){.recs = (const uint8_t *)p, .stride = stride, .n = (size_t)n, .left = (size_t)n,
                    .aux = (const uint8_t *)a, .aux_len = want, .nul = nul};
    t->taken = (uint64_t *)gv_calloc((size_t)n / 64 + 1, sizeof(uint64_t));
    return t->taken ? 0 : -1;
}

/** @brief Load and verify an array section of @p size byte elements; NULL on failure. */
static void *array_open(GV_PageFile *pf, uint32_t id, size_t size, uint64_t *n) {
    const void *p;
    uint64_t len;
    *n = 0;
    (void)gv_pf_section(pf, id, &len, NULL, 0);
    if (len % size != 0 || gv_pf_load(pf, id, len, &p) != 0) return NULL;
    *n = len / size;
    return (void *)(uintptr_t)p;
}

/** @brief Whether the ids of @p t rise from record to record, as lookups need. */
static int ids_rise(const RecTable *t) {
    int bad = 0;
    for (size_t i = 1; i < t->n; i++) bad |= rec_id(t, i) <= rec_id(t, i - 1);
    return !bad;
}

/** @brief Whether every one of @p n tags has a label below @p labels. */
static int tags_ok(const GV_GdbEdgeTag *t, uint64_t n, uint32_t labels) {
    uint32_t bad = 0;
    for (uint64_t i = 0; i < n; i++) bad |= t[i].label >= labels;
    return !bad;
}

/** @brief List every edge that one of its ends misses at that end, or note it when the end does not exist; 0 or -1. */
static int base_complete(GV_GraphDB *g) {
    struct GV_GdbBase *b = g->base;
    int rc = 0;
    for (int in = 0; rc == 0 && in < 2; in++) {
        const GV_GraphEdgeRef *refs = in ? b->in : b->out;
        uint64_t n = in ? b->n_in : b->n_out;
        if (n == b->edges.n) continue;
        GV_GdbSeen listed;
        if (gdb_seen_init(&listed, 0, (size_t)n) != 0) return -1;
        for (uint64_t i = 0; rc == 0 && i < n; i++) if (gdb_seen_add(&listed, refs[i].edge_id) < 0) rc = -1;
        for (size_t i = 0; rc == 0 && i < b->edges.n; i++) {
            const EdgeRec *r = edge_rec(b, i);
            uint64_t end = in ? r->target : r->source;
            if (gdb_seen_has(&listed, r->id)) continue;
            if (rec_find(&b->nodes, end) == SIZE_MAX) {
                if (!in || r->source != end) rc = gdb_loose_add(g, end, r->id);
                continue;
            }
            NodeEntry *e = gdb_find_node_entry(g, end);
            if (e) e->dirty = 1;
            rc = e ? gdb_adj_add(g, &e->node, in, r->id, in ? r->source : r->target, gdb_edge_tag(g, r->id)) : -1;
        }
        gdb_seen_free(&listed);
    }
    return rc;
}

/** @brief Attach label strings, label index and records of @p pf to the empty graph @p g; 0 or -1. */
static int base_attach(GV_GraphDB *g, GV_PageFile *pf, uint64_t nodes, uint64_t edges, uint32_t version) {
    struct GV_GdbBase *b = (struct GV_GdbBase *)gv_calloc(1, sizeof(*b));
    if (b == NULL) return -1;
    if (pthread_mutex_init(&b->mu, NULL) != 0) {
        gv_free(b);
        return -1;
    }
    g->base = b;
    b->pf = gv_pf_ref(pf);
    uint64_t n_ids = 0, n_labels = 0, n_str = 0;
    b->out = (GV_GraphEdgeRef *)array_open(pf, SEC_OUT, sizeof(GV_GraphEdgeRef), &b->n_out);
    b->in = (GV_GraphEdgeRef *)array_open(pf, SEC_IN, sizeof(GV_GraphEdgeRef), &b->n_in);
    uint32_t v5 = version >= GV_GRAPH_VERSION_PAGED;
    if (v5) {
        uint64_t no, ni;
        b->out_tag = (GV_GdbEdgeTag *)array_open(pf, SEC_OUT_TAG, sizeof(GV_GdbEdgeTag), &no);
        b->in_tag = (GV_GdbEdgeTag *)array_open(pf, SEC_IN_TAG, sizeof(GV_GdbEdgeTag), &ni);
        if (!b->out_tag || !b->in_tag || no != b->n_out || ni != b->n_in) return -1;
    }
    uint64_t *ids = (uint64_t *)array_open(pf, SEC_LABEL_IDS, sizeof(uint64_t), &n_ids);
    const LabelRec *lr = (const LabelRec *)array_open(pf, SEC_LABELS, sizeof(LabelRec), &n_labels);
    const uint8_t *s = (const uint8_t *)array_open(pf, SEC_STRINGS, 1, &n_str);
    if (!b->out || !b->in || !ids || !lr || !s ||
        table_open(pf, &b->nodes, SEC_NODES, SEC_NODE_AUX, sizeof(NodeRec), nodes, v5) != 0 ||
        table_open(pf, &b->edges, SEC_EDGES, SEC_EDGE_AUX, sizeof(EdgeRec), edges, v5) != 0)
        return -1;
    const uint8_t *end = s + n_str;
    uint32_t count;
    if ((s = gv_wal_get_u32(s, end, &count)) == NULL || count > (size_t)(end - s) / 4) return -1;
    b->labels = (char **)gv_calloc((size_t)count + 1, sizeof(char *));
    if (b->labels == NULL) return -1;
    for (uint32_t i = 0; i < count; i++) {
        char *l = NULL;
        s = gv_wal_get_str(s, end, &l);
        b->labels[i] = s ? gdb_intern(g, l) : NULL;
        gv_free(l);
        if (b->labels[i] == NULL || (v5 && gdb_intern_number(b->labels[i]) != i)) return -1;
    }
    b->n_labels = count;
    if (!ids_rise(&b->nodes) || !ids_rise(&b->edges) ||
        (v5 && (!tags_ok(b->out_tag, b->n_out, count) || !tags_ok(b->in_tag, b->n_in, count))))
        return -1;
    uint64_t at = 0;
    for (uint64_t i = 0; i < n_labels; i++) {
        if (lr[i].label >= count || lr[i].count > n_ids - at ||
            gdb_label_index_borrow(g, b->labels[lr[i].label], ids + at, (size_t)lr[i].count) != 0)
            return -1;
        at += lr[i].count;
    }
    g->node_count = (size_t)nodes;
    g->edge_count = (size_t)edges;
    return at == n_ids ? 0 : -1;
}

/** @brief Bucket count that keeps chains short for @p n records. */
static size_t buckets_for(size_t least, uint64_t n) {
    while (least < n * 2 && least < ((size_t)1 << 30)) least *= 2;
    return least;
}

GV_GraphDB *gdb_paged_read(FILE *f, const GV_GdbLoadOps *ops) {
    if (!GDB_PAGED_NATIVE) return NULL;
    GV_PageFile *pf = gv_pf_open(f, "graph snapshot");
    const void *head;
    GV_GraphDB *g = NULL;
    if (pf && gv_pf_load(pf, SEC_HEAD, GDB_HEAD_BYTES, &head) == 0) {
        const uint8_t *h = (const uint8_t *)head;
        uint64_t nodes = gv_get_u64(h + 8), edges = gv_get_u64(h + 16), nlen, elen;
        (void)gv_pf_section(pf, SEC_NODES, &nlen, NULL, 0);
        (void)gv_pf_section(pf, SEC_EDGES, &elen, NULL, 0);
        uint32_t version = gv_get_u32(h + 4);
        GV_GraphDBConfig cfg;
        graph_config_init(&cfg);
        cfg.node_bucket_count = buckets_for(cfg.node_bucket_count, nlen / sizeof(NodeRec));
        cfg.edge_bucket_count = buckets_for(cfg.edge_bucket_count, elen / sizeof(EdgeRec));
        g = graph_create(&cfg);
        if (g && ops) gdb_set_ext_hooks(g, ops->on_node_free, ops->on_edge_free, ops->hook_ctx);
        if (g && ((version != GV_GRAPH_VERSION_PAGED && version != GV_GRAPH_VERSION_V4) ||
                  base_attach(g, pf, nodes, edges, version) != 0 ||
                  (ops && gdb_base_load_all(g, GV_GDB_NODES | GV_GDB_EDGES) != 0))) {
            graph_destroy(g);
            g = NULL;
        }
        if (g) {
            g->next_node_id = gv_get_u64(h + 24);
            g->next_edge_id = gv_get_u64(h + 32);
            if (base_complete(g) != 0) {
                graph_destroy(g);
                g = NULL;
            }
        }
        if (g) {
            gv_pf_opened(pf, 0);
        }
    }
    gv_pf_unref(pf);
    return g;
}
