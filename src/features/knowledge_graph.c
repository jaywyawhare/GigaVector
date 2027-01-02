#define _POSIX_C_SOURCE 200112L

/**
 * @file knowledge_graph.c
 * @brief Knowledge graph over the graph DB: entities are nodes and relations are edges, plus the indexes, views and
 * WAL records that only the knowledge graph has.
 */

#include "features/knowledge_graph.h"
#include "gv_wal_codec.h"
#include "core/memory.h"
#include "core/id_bitmap.h"
#include "core/utils.h"
#include "storage/database.h"

#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <stdio.h>
#include <time.h>
#include <pthread.h>
#include <limits.h>
#include "features/knowledge_graph_internal.h"
#include "features/cypher_internal.h"

uint64_t kg_hash_string(const char *str) {
    return gv_hash_bytes(str, strlen(str));
}

/** @brief Hash of a property value's string form (chunk-index keying). */
static uint64_t kg_prop_hash(GV_PropValue v) {
    char *s = gv_prop_to_string(v);
    uint64_t h = kg_hash_string(s ? s : "");
    gv_free(s);
    return h;
}

/** @brief True when a property value's string form equals @p s. */
static int kg_prop_str_eq(GV_PropValue v, const char *s) {
    char *ps = gv_prop_to_string(v);
    int eq = ps && s && strcmp(ps, s) == 0;
    gv_free(ps);
    return eq;
}

/** @brief Borrowed string of a GV_PROP_STRING property, else NULL. */
static const char *kg_prop_borrow(const GV_GraphProp *p) {
    return p && p->value.type == GV_PROP_STRING ? p->value.as.s : NULL;
}

KG_IndexEntry *kg_index_find(KG_IndexEntry **table, size_t buckets, uint64_t key) {
    for (KG_IndexEntry *e = table[(size_t)(key % buckets)]; e; e = e->next)
        if (e->key == key) return e;
    return NULL;
}

const char *kg_predicate_text(const GV_KnowledgeGraph *kg, const KG_IndexEntry *e) {
    EdgeEntry *ee = e->mixed || e->list.count == 0 ? NULL : gdb_find_edge_entry(kg->g, e->list.ids[0]);
    return ee ? ee->edge.label : NULL;
}

size_t kg_predicate_count_locked(const GV_KnowledgeGraph *kg, const char *pred) {
    if (!kg) return 0;
    if (!pred) return kg->g->edge_count;
    KG_IndexEntry *e = kg_index_find(kg->predicate_index, kg->rel_bucket_count, kg_hash_string(pred));
    const char *text = e ? kg_predicate_text(kg, e) : NULL;
    if (text) return strcmp(text, pred) == 0 ? e->list.count : 0;
    size_t n = 0;
    for (size_t i = 0; e && i < e->list.count; i++) {
        EdgeEntry *ee = gdb_find_edge_entry(kg->g, e->list.ids[i]);
        n += ee && strcmp(ee->edge.label, pred) == 0;
    }
    return n;
}

static void kg_index_add(KG_IndexEntry **table, size_t buckets, uint64_t key, uint64_t id) {
    KG_IndexEntry *e = kg_index_find(table, buckets, key);
    if (!e) {
        e = (KG_IndexEntry *)gv_calloc(1, sizeof(KG_IndexEntry));
        if (!e) return;
        e->key = key;
        size_t idx = (size_t)(key % buckets);
        e->next = table[idx];
        table[idx] = e;
    }
    if (gv_array_reserve(&e->list.ids, sizeof(uint64_t), e->list.count, &e->list.capacity) != 0) return;
    gdb_ids_added(e->list.at, id, e->list.count);
    e->list.ids[e->list.count++] = id;
}

static void kg_index_remove(KG_IndexEntry **table, size_t buckets, uint64_t key, uint64_t id) {
    KG_IndexEntry *e = kg_index_find(table, buckets, key);
    if (e) (void)gdb_ids_remove(e->list.ids, &e->list.count, &e->list.at, id);
}

/** @brief Free every entry of @p table, leaving the (zeroed) bucket array. */
static void kg_index_clear(KG_IndexEntry **table, size_t buckets) {
    if (!table) return;
    for (size_t i = 0; i < buckets; i++) {
        KG_IndexEntry *e = table[i];
        while (e) {
            KG_IndexEntry *next = e->next;
            gv_free(e->list.ids);
            gdb_ids_slots_free(&e->list.at);
            gv_free(e);
            e = next;
        }
        table[i] = NULL;
    }
}

/** @brief Move every entry of an index table into a fresh table of @p new_count buckets. */
static void kg_index_relink(KG_IndexEntry **old, size_t old_count,
                            KG_IndexEntry **nt, size_t new_count) {
    for (size_t b = 0; b < old_count; b++) {
        KG_IndexEntry *e = old[b];
        while (e) {
            KG_IndexEntry *next = e->next;
            size_t idx = (size_t)(e->key % new_count);
            e->next = nt[idx];
            nt[idx] = e;
            e = next;
        }
    }
    gv_free(old);
}

/** @brief Double the KG index tables until their load factor is at most one. */
static void kg_maybe_grow(GV_KnowledgeGraph *kg) {
    while (kg->g->node_count > kg->name_bucket_count) {
        if (kg->name_bucket_count > SIZE_MAX / 2) break;
        size_t nc = kg->name_bucket_count * 2;
        KG_IndexEntry **ni = (KG_IndexEntry **)gv_calloc(nc, sizeof(KG_IndexEntry *));
        if (!ni) break;
        kg_index_relink(kg->name_index, kg->name_bucket_count, ni, nc);
        kg->name_index = ni;
        kg->name_bucket_count = nc;
    }
    while (kg->g->edge_count > kg->rel_bucket_count) {
        if (kg->rel_bucket_count > SIZE_MAX / 2) break;
        size_t nc = kg->rel_bucket_count * 2;
        KG_IndexEntry **pi = (KG_IndexEntry **)gv_calloc(nc, sizeof(KG_IndexEntry *));
        KG_IndexEntry **ci = (KG_IndexEntry **)gv_calloc(nc, sizeof(KG_IndexEntry *));
        if (pi && ci) {
            kg_index_relink(kg->predicate_index, kg->rel_bucket_count, pi, nc);
            kg->predicate_index = pi;
            kg_index_relink(kg->chunk_index, kg->rel_bucket_count, ci, nc);
            kg->chunk_index = ci;
            kg->rel_bucket_count = nc;
        } else {
            gv_free(pi);
            gv_free(ci);
            break;
        }
    }
}

static void kg_name_index_add(GV_KnowledgeGraph *kg, const char *name, uint64_t id) {
    if (name) kg_index_add(kg->name_index, kg->name_bucket_count, kg_hash_string(name), id);
}

static void kg_name_index_remove(GV_KnowledgeGraph *kg, const char *name, uint64_t id) {
    if (name) kg_index_remove(kg->name_index, kg->name_bucket_count, kg_hash_string(name), id);
}

/** @brief Add/remove (@p add) relation @p e's predicate and chunk_id postings. */
static void kg_relation_index(GV_KnowledgeGraph *kg, const GV_GraphEdge *e, int add) {
    uint64_t ph = kg_hash_string(e->label ? e->label : "");
    GV_GraphProp *cp = gdb_prop_find(e->properties, "chunk_id");
    void (*update)(KG_IndexEntry **, size_t, uint64_t, uint64_t) = add ? kg_index_add : kg_index_remove;
    if (add) {
        KG_IndexEntry *same = kg_index_find(kg->predicate_index, kg->rel_bucket_count, ph);
        const char *text = same && same->list.count ? kg_predicate_text(kg, same) : NULL;
        if (text && strcmp(text, e->label ? e->label : "") != 0) same->mixed = 1;
    }
    update(kg->predicate_index, kg->rel_bucket_count, ph, e->edge_id);
    if (cp && cp->value.type != GV_PROP_NULL)
        update(kg->chunk_index, kg->rel_bucket_count, kg_prop_hash(cp->value), e->edge_id);
}

static uint64_t kg_now_epoch(void) {
    return (uint64_t)time(NULL);
}

/** @brief Re-alias the entity view onto node @p n (after any mutation of it). */
static void kg_entity_view_sync(KG_EntityExt *x, const GV_GraphNode *n) {
    x->view.entity_id  = n->node_id;
    x->view.type       = n->label;
    x->view.properties = n->properties;
    x->view.prop_count = n->prop_count;
    x->view.name       = (char *)kg_prop_borrow(gdb_prop_find(n->properties, KG_NAME_KEY));
}

/** @brief Re-alias the relation view onto edge @p e. */
static void kg_relation_view_sync(KG_RelationExt *x, const GV_GraphEdge *e) {
    x->view.relation_id = e->edge_id;
    x->view.subject_id  = e->source_id;
    x->view.object_id   = e->target_id;
    x->view.predicate   = e->label;
    x->view.weight      = e->weight;
    x->view.properties  = e->properties;
}

KG_EntityExt *kg_entity_ext(const GV_KnowledgeGraph *kg, uint64_t entity_id) {
    NodeEntry *ne = gdb_find_node_entry(kg->g, entity_id);
    return ne ? (KG_EntityExt *)ne->ext : NULL;
}

KG_RelationExt *kg_relation_ext(const GV_KnowledgeGraph *kg, uint64_t relation_id) {
    EdgeEntry *ee = gdb_find_edge_entry(kg->g, relation_id);
    return ee ? (KG_RelationExt *)ee->ext : NULL;
}

KG_EntityExt *kg_entity_ext_ensure(NodeEntry *ne) {
    KG_EntityExt *x = (KG_EntityExt *)ne->ext;
    if (!x) {
        x = (KG_EntityExt *)gv_calloc(1, sizeof(KG_EntityExt));
        if (!x) return NULL;
        x->view.created_at = kg_now_epoch();
        x->view.confidence = 1.0f;
        ne->ext = x;
    }
    kg_entity_view_sync(x, &ne->node);
    return x;
}

KG_RelationExt *kg_relation_ext_ensure(EdgeEntry *ee) {
    KG_RelationExt *x = (KG_RelationExt *)ee->ext;
    if (!x) {
        x = (KG_RelationExt *)gv_calloc(1, sizeof(KG_RelationExt));
        if (!x) return NULL;
        x->view.created_at = kg_now_epoch();
        ee->ext = x;
    }
    kg_relation_view_sync(x, &ee->edge);
    return x;
}

/** @brief Put @p x into the similarity set when its embedding matches the configured dimension. */
static int kg_emb_register(GV_KnowledgeGraph *kg, KG_EntityExt *x) {
    if (x->emb_slot_plus1) return 0;
    size_t dim = kg->config.embedding_dimension;
    if (dim == 0 || !x->view.embedding || x->view.dimension != dim) return -1;
    if (gv_array_reserve(&kg->emb_nodes, sizeof(*kg->emb_nodes), kg->embedding_count, &kg->embedding_cap) != 0)
        return -1;
    kg->emb_nodes[kg->embedding_count++] = x;
    x->emb_slot_plus1 = kg->embedding_count;
    return 0;
}

/** @brief Drop @p x from the similarity set in O(1) (swap-remove). */
static void kg_emb_unregister(GV_KnowledgeGraph *kg, KG_EntityExt *x) {
    if (!x->emb_slot_plus1) return;
    size_t i = x->emb_slot_plus1 - 1, last = kg->embedding_count - 1;
    if (i != last) {
        kg->emb_nodes[i] = kg->emb_nodes[last];
        kg->emb_nodes[i]->emb_slot_plus1 = i + 1;
    }
    kg->embedding_count--;
    x->emb_slot_plus1 = 0;
}

int kg_embedding_set(GV_KnowledgeGraph *kg, KG_EntityExt *x, const float *emb, size_t dim) {
    if (!emb || dim == 0 || kg->config.embedding_dimension == 0) return -1;
    if (!x->view.embedding || x->view.dimension != dim) {
        float *nb = (float *)gv_alloc(dim * sizeof(float));
        if (!nb) return -1;
        kg_emb_unregister(kg, x);
        gv_free(x->view.embedding);
        x->view.embedding = nb;
        x->view.dimension = dim;
    }
    if (x->view.embedding != emb) memcpy(x->view.embedding, emb, dim * sizeof(float));
    return kg->indexing ? kg_emb_register(kg, x) : 0;
}

const float *kg_embedding_get(const GV_KnowledgeGraph *kg, uint64_t entity_id) {
    const KG_EntityExt *x = kg_entity_ext(kg, entity_id);
    return x && x->emb_slot_plus1 ? x->view.embedding : NULL;
}

/** @brief Position of @p key among the indexed keys plus one, or 0. */
static size_t kg_pidx_key_indexed(const GV_KnowledgeGraph *kg, const char *key) {
    if (!kg->prop_index || !key) return 0;
    for (size_t i = 0; i < kg->prop_index_nkeys; i++)
        if (strcmp(kg->prop_index_keys[i], key) == 0) return i + 1;
    return 0;
}

/** @brief Whether @p s may be a number but is not a whole one of at most 15 digits without padding. */
static int kg_number_is_odd(const char *s) {
    const char *p = s;
    while (isspace((unsigned char)*p)) p++;
    if (!isdigit((unsigned char)*p) && *p != '-' && *p != '+' && *p != '.') return 0;
    p = s + (*s == '-');
    size_t n = strspn(p, "0123456789");
    return n == 0 || n > 15 || p[n] != 0 || (*p == '0' && (n > 1 || p != s));
}

int kg_prop_index_plain_locked(const GV_KnowledgeGraph *kg, const char *key) {
    size_t slot = kg ? kg_pidx_key_indexed(kg, key) : 0;
    return slot && !kg->prop_index_odd[slot - 1];
}

/** @brief Non-owning string view of @p s as a property value (index keying). */
static GV_PropValue kg_pidx_view(const char *s) {
    GV_PropValue v;
    memset(&v, 0, sizeof(v));
    v.type = GV_PROP_STRING;
    v.as.s = (char *)s;
    return v;
}

/** @brief Add/remove (@p add) the index posting for entity @p id under key=@p val. */
static void kg_pidx_update(GV_KnowledgeGraph *kg, uint64_t id, const char *key,
                           GV_PropValue val, int add) {
    size_t slot = kg_pidx_key_indexed(kg, key);
    if (!slot) return;
    char *str = gv_prop_to_string(val);
    if (!str) {
        kg->prop_index_odd[slot - 1] = 2;
        return;
    }
    if (add && kg_number_is_odd(str)) kg->prop_index_odd[slot - 1] |= 1;
    if (add) graph_prop_index_add_node(kg->prop_index, key, kg_pidx_view(str), id);
    else graph_prop_index_remove_node(kg->prop_index, key, kg_pidx_view(str), id);
    gv_free(str);
}

/** @brief Add/remove (@p add) every index posting held by node @p n. */
static void kg_pidx_entity(GV_KnowledgeGraph *kg, const GV_GraphNode *n, int add) {
    if (!kg->prop_index) return;
    for (const GV_GraphProp *p = n->properties; p; p = p->next)
        if (p->key) kg_pidx_update(kg, n->node_id, p->key, p->value, add);
}

int kg_create_prop_index_locked(GV_KnowledgeGraph *kg, const char *key) {
    if (!kg || !key || !*key) return -1;
    if (kg_pidx_key_indexed(kg, key)) return 0;
    if (!kg->prop_index) {
        if (!(kg->prop_index = graph_prop_index_create())) return -1;
        graph_prop_index_order_numbers(kg->prop_index, cy_is_num);
    }
    char **nk = (char **)gv_realloc(kg->prop_index_keys,
                                    (kg->prop_index_nkeys + 1) * sizeof(char *));
    if (!nk) return -1;
    kg->prop_index_keys = nk;
    unsigned char *odd = (unsigned char *)gv_realloc(kg->prop_index_odd, kg->prop_index_nkeys + 1);
    if (!odd) return -1;
    kg->prop_index_odd = odd;
    odd[kg->prop_index_nkeys] = 0;
    if (!(nk[kg->prop_index_nkeys] = gv_dup_cstr(key))) return -1;
    kg->prop_index_nkeys++;
    GV_GraphDB *g = kg->g;
    for (size_t b = 0; b < g->node_bucket_count; b++)
        for (NodeEntry *n = g->node_buckets[b]; n; n = n->next) {
            GV_GraphProp *p = gdb_prop_find(n->node.properties, key);
            if (p) kg_pidx_update(kg, n->node.node_id, key, p->value, 1);
        }
    return 0;
}

int kg_drop_prop_index_locked(GV_KnowledgeGraph *kg, const char *key) {
    if (!kg || !key) return -1;
    size_t i = 0;
    while (i < kg->prop_index_nkeys && strcmp(kg->prop_index_keys[i], key) != 0) i++;
    if (i == kg->prop_index_nkeys) return -1;
    GV_GraphDB *g = kg->g;
    for (size_t b = 0; b < g->node_bucket_count; b++)
        for (NodeEntry *n = g->node_buckets[b]; n; n = n->next) {
            GV_GraphProp *p = gdb_prop_find(n->node.properties, key);
            if (p) kg_pidx_update(kg, n->node.node_id, key, p->value, 0);
        }
    gv_free(kg->prop_index_keys[i]);
    kg->prop_index_keys[i] = kg->prop_index_keys[--kg->prop_index_nkeys];
    kg->prop_index_odd[i] = kg->prop_index_odd[kg->prop_index_nkeys];
    if (kg->prop_index_nkeys == 0) {
        graph_prop_index_destroy(kg->prop_index);
        kg->prop_index = NULL;
    }
    return 0;
}

int kg_create_prop_index(GV_KnowledgeGraph *kg, const char *key) {
    if (!kg) return -1;
    KG_WRLOCK(kg);
    int rc = kg_create_prop_index_locked(kg, key);
    KG_WRUNLOCK(kg);
    return rc;
}

int kg_drop_prop_index(GV_KnowledgeGraph *kg, const char *key) {
    if (!kg) return -1;
    KG_WRLOCK(kg);
    int rc = kg_drop_prop_index_locked(kg, key);
    KG_WRUNLOCK(kg);
    return rc;
}

long kg_prop_index_count_locked(const GV_KnowledgeGraph *kg, const char *key,
                                const char *value) {
    if (!kg || !value || !kg_pidx_key_indexed(kg, key)) return -1;
    int n = graph_prop_index_find_exact(kg->prop_index, key, kg_pidx_view(value),
                                        NULL, SIZE_MAX);
    return n < 0 ? 0 : (long)n;
}

size_t kg_find_entities_by_prop_locked(const GV_KnowledgeGraph *kg, const char *key,
                                       const char *value, uint64_t *out_ids,
                                       size_t max_count) {
    if (!kg || !value || !out_ids || !kg_pidx_key_indexed(kg, key)) return 0;
    int n = graph_prop_index_find_exact(kg->prop_index, key, kg_pidx_view(value),
                                        out_ids, max_count);
    return n < 0 ? 0 : (size_t)n;
}

long kg_prop_range_locked(const GV_KnowledgeGraph *kg, const char *key, const char *lo, const char *hi,
                          uint64_t *out_ids, size_t max_count) {
    size_t slot = kg && strcmp(key, KG_NAME_KEY) != 0 ? kg_pidx_key_indexed(kg, key) : 0;
    if (!slot || (kg->prop_index_odd[slot - 1] & 2)) return -1;
    return graph_prop_index_range_nodes(kg->prop_index, key, lo ? kg_pidx_view(lo) : gv_prop_null(),
                                        hi ? kg_pidx_view(hi) : gv_prop_null(), out_ids, max_count);
}

void kg_on_node_free(void *ctx, GV_GraphNode *node, void *ext) {
    GV_KnowledgeGraph *kg = (GV_KnowledgeGraph *)ctx;
    KG_EntityExt *x = (KG_EntityExt *)ext;
    if (kg->indexing) {
        kg_name_index_remove(kg, kg_prop_borrow(gdb_prop_find(node->properties, KG_NAME_KEY)),
                             node->node_id);
        kg_pidx_entity(kg, node, 0);
        kg_vindex_update(kg, node, NULL, NULL);
    }
    kg_emb_unregister(kg, x);
    gv_free(x->view.embedding);
    gv_free(x);
}

void kg_on_edge_free(void *ctx, GV_GraphEdge *edge, void *ext) {
    GV_KnowledgeGraph *kg = (GV_KnowledgeGraph *)ctx;
    if (kg->indexing) kg_relation_index(kg, edge, 0);
    gv_free(ext);
}

void kg_install_hooks(GV_KnowledgeGraph *kg, GV_GraphDB *g) {
    gdb_set_ext_hooks(g, kg_on_node_free, kg_on_edge_free, kg);
}

void kg_rebuild_indexes(GV_KnowledgeGraph *kg) {
    GV_GraphDB *g = kg->g;
    kg->indexing = 0;
    kg_index_clear(kg->name_index, kg->name_bucket_count);
    kg_index_clear(kg->predicate_index, kg->rel_bucket_count);
    kg_index_clear(kg->chunk_index, kg->rel_bucket_count);
    for (size_t i = 0; i < kg->embedding_count; i++) kg->emb_nodes[i]->emb_slot_plus1 = 0;
    kg->embedding_count = 0;
    kg->indexing = 1;
    kg_maybe_grow(kg);
    for (size_t b = 0; b < g->node_bucket_count; b++)
        for (NodeEntry *n = g->node_buckets[b]; n; n = n->next) {
            KG_EntityExt *x = kg_entity_ext_ensure(n);
            if (!x) continue;
            kg_name_index_add(kg, x->view.name, n->node.node_id);
            kg_emb_register(kg, x);
            kg_pidx_entity(kg, &n->node, 1);
        }
    for (size_t b = 0; b < g->edge_bucket_count; b++)
        for (EdgeEntry *e = g->edge_buckets[b]; e; e = e->next)
            if (kg_relation_ext_ensure(e)) kg_relation_index(kg, &e->edge, 1);
    kg_vindex_rebuild(kg);
}

void kg_config_init(GV_KGConfig *config) {
    if (!config) return;
    config->entity_bucket_count     = 4096;
    config->relation_bucket_count   = 8192;
    config->embedding_dimension     = 128;
    config->similarity_threshold    = 0.7f;
    config->link_prediction_threshold = 0.8f;
    config->max_entities            = 1000000;
}

GV_KnowledgeGraph *kg_alloc_shell(const GV_KGConfig *config) {
    GV_KGConfig cfg;
    if (config) cfg = *config;
    else kg_config_init(&cfg);
    if (cfg.entity_bucket_count == 0) cfg.entity_bucket_count = 4096;
    if (cfg.relation_bucket_count == 0) cfg.relation_bucket_count = 8192;

    GV_KnowledgeGraph *kg = (GV_KnowledgeGraph *)gv_calloc(1, sizeof(GV_KnowledgeGraph));
    if (!kg) return NULL;
    kg->config = cfg;
    kg->name_bucket_count = cfg.entity_bucket_count;
    kg->rel_bucket_count = cfg.relation_bucket_count;
    kg->name_index = (KG_IndexEntry **)gv_calloc(kg->name_bucket_count, sizeof(KG_IndexEntry *));
    kg->predicate_index = (KG_IndexEntry **)gv_calloc(kg->rel_bucket_count, sizeof(KG_IndexEntry *));
    kg->chunk_index = (KG_IndexEntry **)gv_calloc(kg->rel_bucket_count, sizeof(KG_IndexEntry *));
    if (!kg->name_index || !kg->predicate_index || !kg->chunk_index) {
        gv_free(kg->name_index);
        gv_free(kg->predicate_index);
        gv_free(kg->chunk_index);
        gv_free(kg);
        return NULL;
    }
    return kg;
}

GV_KnowledgeGraph *kg_create(const GV_KGConfig *config) {
    GV_KnowledgeGraph *kg = kg_alloc_shell(config);
    if (!kg) return NULL;
    GV_GraphDBConfig gcfg;
    graph_config_init(&gcfg);
    gcfg.node_bucket_count = kg->config.entity_bucket_count;
    gcfg.edge_bucket_count = kg->config.relation_bucket_count;
    kg->g = graph_create(&gcfg);
    if (!kg->g) {
        kg_destroy(kg);
        return NULL;
    }
    kg_install_hooks(kg, kg->g);
    kg->indexing = 1;
    return kg;
}

void kg_destroy(GV_KnowledgeGraph *kg) {
    if (!kg) return;
    kg->indexing = 0;
    graph_destroy(kg->g);
    kg_index_clear(kg->name_index, kg->name_bucket_count);
    kg_index_clear(kg->predicate_index, kg->rel_bucket_count);
    kg_index_clear(kg->chunk_index, kg->rel_bucket_count);
    gv_free(kg->name_index);
    gv_free(kg->predicate_index);
    gv_free(kg->chunk_index);
    gv_free(kg->emb_nodes);
    gv_free(kg->vdb_pending_del);
    kg_vindex_free_all(kg);
    graph_prop_index_destroy(kg->prop_index);
    for (size_t i = 0; i < kg->prop_index_nkeys; i++) gv_free(kg->prop_index_keys[i]);
    gv_free(kg->prop_index_keys);
    gv_free(kg->prop_index_odd);
    gv_free(kg->legacy_path);
    gv_free(kg);
}

const GV_GraphDB *kg_graph(const GV_KnowledgeGraph *kg) {
    return kg ? kg->g : NULL;
}

/** @brief Remember @p entity_id for kg_vdb_flush; caller holds the write lock. */
static void kg_vdb_queue_delete(GV_KnowledgeGraph *kg, uint64_t entity_id) {
    if (kg->vdb && gv_array_reserve(&kg->vdb_pending_del, sizeof(uint64_t), kg->vdb_pending_n,
                                     &kg->vdb_pending_cap) == 0)
        kg->vdb_pending_del[kg->vdb_pending_n++] = entity_id;
}

/** @brief Id of entity @p eid's row in the vector DB. */
static const char *kg_vdb_key(char kid[48], uint64_t eid) {
    snprintf(kid, 48, KG_VDB_PREFIX "%llu", (unsigned long long)eid);
    return kid;
}

/** @brief Delete the vdb row of every entity in @p ids. */
static void kg_vdb_delete_ids(GV_Database *db, const uint64_t *ids, size_t n) {
    for (size_t i = 0; db && i < n; i++) {
        char kid[48];
        db_delete_by_id(db, kg_vdb_key(kid, ids[i]));
    }
}

static void kg_vdb_flush(GV_KnowledgeGraph *kg) {
    KG_WRLOCK(kg);
    GV_Database *db = kg->vdb;
    uint64_t *ids = kg->vdb_pending_del;
    size_t n = kg->vdb_pending_n;
    kg->vdb_pending_del = NULL;
    kg->vdb_pending_n = kg->vdb_pending_cap = 0;
    KG_WRUNLOCK(kg);
    kg_vdb_delete_ids(db, ids, n);
    gv_free(ids);
}

/** @brief Upsert entity @p eid's vector into @p db, then retract it if the entity vanished meanwhile. */
static void kg_vdb_mirror(GV_KnowledgeGraph *kg, GV_Database *db, uint64_t eid,
                          const float *emb, size_t dim) {
    char kid[48];
    if (db_upsert_by_id(db, kg_vdb_key(kid, eid), emb, dim, NULL, NULL, 0) != 0) return;
    KG_RDLOCK(kg);
    int gone = kg->vdb != db || gdb_find_node_entry(kg->g, eid) == NULL;
    KG_RDUNLOCK(kg);
    if (gone) db_delete_by_id(db, kid);
}

void kg_unlock_write(GV_KnowledgeGraph *kg) {
    int flush = kg->vdb_pending_n > 0;
    KG_WRUNLOCK(kg);
    if (flush) kg_vdb_flush(kg);
}

GV_IdBitmap *kg_predicate_relation_set(const GV_KnowledgeGraph *kg, const char *predicate) {
    if (!kg || !predicate) return NULL;
    GV_IdBitmap *bm = gv_id_bitmap_create();
    if (!bm) return NULL;
    KG_RDLOCK(kg);
    KG_IndexEntry *e = kg_index_find(kg->predicate_index, kg->rel_bucket_count,
                                     kg_hash_string(predicate));
    for (size_t i = 0; e && i < e->list.count; i++) {
        EdgeEntry *ee = gdb_find_edge_entry(kg->g, e->list.ids[i]);
        if (ee && strcmp(ee->edge.label, predicate) == 0) gv_id_bitmap_add(bm, e->list.ids[i]);
    }
    KG_RDUNLOCK(kg);
    return bm;
}

GV_IdBitmap *kg_entity_neighbor_set(const GV_KnowledgeGraph *kg, uint64_t entity_id,
                                    int direction) {
    if (!kg) return NULL;
    GV_IdBitmap *bm = gv_id_bitmap_create();
    if (!bm) return NULL;
    KG_RDLOCK(kg);
    NodeEntry *n = gdb_find_node_entry(kg->g, entity_id);
    if (n) {
        if (direction == 0 || direction == 2)
            for (size_t i = 0; i < n->node.out_count; i++)
                gv_id_bitmap_add(bm, n->node.out_edges[i].neighbor_id);
        if (direction == 1 || direction == 2)
            for (size_t i = 0; i < n->node.in_count; i++)
                gv_id_bitmap_add(bm, n->node.in_edges[i].neighbor_id);
    }
    KG_RDUNLOCK(kg);
    return bm;
}

int kg_insert_entity_with_id(GV_KnowledgeGraph *kg, uint64_t eid, const char *name,
                             const char *type, const float *embedding, size_t dimension) {
    if (!name || !type) return -1;
    GV_GraphDB *g = kg->g;
    if (gdb_node_insert_locked(g, eid, type) != 0) return -1;
    NodeEntry *ne = gdb_find_node_entry(g, eid);
    KG_EntityExt *x = NULL;
    if (gdb_node_prop_set_locked(g, eid, KG_NAME_KEY, gv_prop_string(name)) != 0 ||
        !(x = kg_entity_ext_ensure(ne))) {
        gdb_node_remove_locked(g, eid);
        return -1;
    }
    if (embedding && dimension > 0) kg_embedding_set(kg, x, embedding, dimension);
    if (kg->indexing) {
        kg_name_index_add(kg, x->view.name, eid);
        kg_maybe_grow(kg);
    }
    return 0;
}

int kg_insert_relation_with_id(GV_KnowledgeGraph *kg, uint64_t rid, uint64_t subject,
                               const char *predicate, uint64_t object, float weight) {
    GV_GraphDB *g = kg->g;
    if (!predicate || !gdb_find_node_entry(g, subject) || !gdb_find_node_entry(g, object))
        return -1;
    if (gdb_edge_insert_locked(g, rid, subject, object, predicate, weight) != 0) return -1;
    EdgeEntry *ee = gdb_find_edge_entry(g, rid);
    if (!kg_relation_ext_ensure(ee)) {
        gdb_edge_remove_locked(g, rid);
        return -1;
    }
    if (kg->indexing) {
        kg_relation_index(kg, &ee->edge, 1);
        kg_maybe_grow(kg);
    }
    return 0;
}

/** @brief Reject "name" removal or a non-string name (the name property is the entity name). */
static int kg_name_rule_ok(const char *key, const GV_PropValue *v) {
    if (strcmp(key, KG_NAME_KEY) != 0) return 1;
    return v && v->type == GV_PROP_STRING && v->as.s;
}

/** @brief Set (taking @p v) or remove (NULL) an entity property and refresh every index on it. */
static int kg_entity_prop_apply(GV_KnowledgeGraph *kg, uint64_t entity_id, const char *key,
                                GV_PropValue *v) {
    NodeEntry *ne = key ? gdb_find_node_entry(kg->g, entity_id) : NULL;
    GV_GraphProp *old = ne ? gdb_prop_find(ne->node.properties, key) : NULL;
    if (!ne || !kg_name_rule_ok(key, v) || (!v && !old)) {
        if (v) gv_prop_free(v);
        return -1;
    }
    int is_name = strcmp(key, KG_NAME_KEY) == 0;
    if (old && kg->indexing) {
        kg_pidx_update(kg, entity_id, key, old->value, 0);
        if (is_name) kg_name_index_remove(kg, kg_prop_borrow(old), entity_id);
    }
    int rc = v ? gdb_node_prop_set_locked(kg->g, entity_id, key, *v)
               : gdb_node_prop_remove_locked(kg->g, entity_id, key);
    GV_GraphProp *cur = gdb_prop_find(ne->node.properties, key);
    if (cur && kg->indexing) {
        kg_pidx_update(kg, entity_id, key, cur->value, 1);
        if (is_name) kg_name_index_add(kg, kg_prop_borrow(cur), entity_id);
    }
    if (rc == 0 && kg->indexing)
        kg_vindex_update(kg, &ne->node, key, kg_prop_borrow(cur));
    if (ne->ext) kg_entity_view_sync((KG_EntityExt *)ne->ext, &ne->node);
    return rc;
}

/** @brief Set (taking @p v) or remove (NULL) a relation property and refresh the chunk index. */
static int kg_relation_prop_apply(GV_KnowledgeGraph *kg, uint64_t relation_id, const char *key,
                                  GV_PropValue *v) {
    EdgeEntry *ee = key ? gdb_find_edge_entry(kg->g, relation_id) : NULL;
    GV_GraphProp *old = ee ? gdb_prop_find(ee->edge.properties, key) : NULL;
    if (!ee || (!v && !old)) {
        if (v) gv_prop_free(v);
        return -1;
    }
    int is_chunk = strcmp(key, "chunk_id") == 0;
    if (is_chunk && old && old->value.type != GV_PROP_NULL && kg->indexing)
        kg_index_remove(kg->chunk_index, kg->rel_bucket_count, kg_prop_hash(old->value),
                        relation_id);
    int rc = v ? gdb_edge_prop_set_locked(kg->g, relation_id, key, *v)
               : gdb_edge_prop_remove_locked(kg->g, relation_id, key);
    GV_GraphProp *cur = is_chunk ? gdb_prop_find(ee->edge.properties, key) : NULL;
    if (cur && cur->value.type != GV_PROP_NULL && kg->indexing)
        kg_index_add(kg->chunk_index, kg->rel_bucket_count, kg_prop_hash(cur->value),
                     relation_id);
    if (ee->ext) kg_relation_view_sync((KG_RelationExt *)ee->ext, &ee->edge);
    return rc;
}

/** @brief Entity @p id's incident relation ids (out then in, self-loops once); caller frees. */
static size_t kg_incident_edges(const GV_KnowledgeGraph *kg, uint64_t id, uint64_t **out) {
    NodeEntry *ne = gdb_find_node_entry(kg->g, id);
    *out = NULL;
    if (!ne || ne->node.out_count + ne->node.in_count == 0) return 0;
    uint64_t *ids = (uint64_t *)gv_alloc((ne->node.out_count + ne->node.in_count) *
                                         sizeof(uint64_t));
    if (!ids) return 0;
    size_t n = 0;
    for (size_t i = 0; i < ne->node.out_count; i++) ids[n++] = ne->node.out_edges[i].edge_id;
    for (size_t i = 0; i < ne->node.in_count; i++) {
        uint64_t eid = ne->node.in_edges[i].edge_id;
        if (ne->node.in_edges[i].neighbor_id == id) continue;
        ids[n++] = eid;
    }
    *out = ids;
    return n;
}

int kg_merge_entities_internal(GV_KnowledgeGraph *kg, uint64_t keep_id, uint64_t merge_id) {
    GV_GraphDB *g = kg->g;
    if (keep_id == merge_id) return -1;
    NodeEntry *keep = gdb_find_node_entry(g, keep_id);
    NodeEntry *merge = gdb_find_node_entry(g, merge_id);
    if (!keep || !merge) return -1;

    for (GV_GraphProp *p = merge->node.properties; p; p = p->next) {
        if (!p->key || gdb_prop_find(keep->node.properties, p->key)) continue;
        GV_PropValue v = gv_prop_clone(p->value);
        kg_entity_prop_apply(kg, keep_id, p->key, &v);
    }

    uint64_t *eids = NULL;
    size_t n = kg_incident_edges(kg, merge_id, &eids);
    for (size_t i = 0; i < n; i++) {
        EdgeEntry *ee = gdb_find_edge_entry(g, eids[i]);
        if (!ee) continue;
        uint64_t s = ee->edge.source_id == merge_id ? keep_id : ee->edge.source_id;
        uint64_t o = ee->edge.target_id == merge_id ? keep_id : ee->edge.target_id;
        if (gdb_edge_retarget_locked(g, eids[i], s, o) == 0 && ee->ext)
            kg_relation_view_sync((KG_RelationExt *)ee->ext, &ee->edge);
    }
    gv_free(eids);
    return gdb_node_remove_locked(g, merge_id);
}

/** @brief Encode the graph records a merge decomposes into (same order as the apply). */
static int kg_merge_log(GV_KnowledgeGraph *kg, uint64_t keep_id, uint64_t merge_id) {
    GV_GraphDB *g = kg->g;
    if (!gdb_wal_active(g)) return 0;
    NodeEntry *keep = gdb_find_node_entry(g, keep_id);
    NodeEntry *merge = gdb_find_node_entry(g, merge_id);
    uint64_t *eids = NULL;
    size_t ne = kg_incident_edges(kg, merge_id, &eids);
    size_t cap = merge->node.prop_count + ne + 1, n = 0;
    GV_WalBuf *recs = (GV_WalBuf *)gv_calloc(cap, sizeof(GV_WalBuf));
    if (!recs) { gv_free(eids); return -1; }
    for (GV_GraphProp *p = merge->node.properties; p && n < cap - ne - 1; p = p->next) {
        if (!p->key || gdb_prop_find(keep->node.properties, p->key)) continue;
        gdb_wal_enc_set_prop_typed(&recs[n++], GV_GWAL_OP_SET_NODE_PROP_TYPED, keep_id,
                                   p->key, p->value);
    }
    for (size_t i = 0; i < ne; i++) {
        EdgeEntry *ee = gdb_find_edge_entry(g, eids[i]);
        uint64_t s = ee->edge.source_id == merge_id ? keep_id : ee->edge.source_id;
        uint64_t o = ee->edge.target_id == merge_id ? keep_id : ee->edge.target_id;
        gdb_wal_enc_retarget(&recs[n++], eids[i], s, o);
    }
    gdb_wal_enc_id(&recs[n++], GV_GWAL_OP_REMOVE_NODE, merge_id);
    int rc = gdb_wal_log_batch(g, recs, n);
    gv_free(recs);
    gv_free(eids);
    return rc;
}

int kg_merge_entities(GV_KnowledgeGraph *kg, uint64_t keep_id, uint64_t merge_id) {
    if (!kg || keep_id == merge_id) return -1;
    KG_WRLOCK(kg);
    int rc = -1;
    if (gdb_find_node_entry(kg->g, keep_id) && gdb_find_node_entry(kg->g, merge_id) &&
        kg_merge_log(kg, keep_id, merge_id) == 0)
        rc = kg_merge_entities_internal(kg, keep_id, merge_id);
    if (rc == 0) kg_vdb_queue_delete(kg, merge_id);
    kg_unlock_write(kg);
    return rc;
}

/** @brief Log one record (when a WAL is attached) and release it. */
static int kg_log1(GV_KnowledgeGraph *kg, GV_WalBuf *b) {
    return gdb_wal_log_batch(kg->g, b, 1);
}

/** @brief Encode the KG-only SET_EMBEDDING record. */
static void kg_wal_enc_embedding(GV_WalBuf *b, uint64_t id, const float *emb, size_t dim) {
    gdb_wal_enc_id(b, KG_WAL_OP_SET_EMBEDDING, id);
    gv_wal_put_u32(b, (uint32_t)dim);
    gv_wal_put_bytes(b, emb, dim * sizeof(float));
}

/** @brief Log then insert a new entity; caller holds the write lock. Returns its id or 0. */
static uint64_t kg_add_entity_wlocked(GV_KnowledgeGraph *kg, const char *name,
                                      const char *type, const float *embedding,
                                      size_t dimension) {
    GV_GraphDB *g = kg->g;
    if (g->node_count >= kg->config.max_entities) return 0;
    uint64_t eid = g->next_node_id;
    int has_emb = embedding && dimension > 0 && kg->config.embedding_dimension > 0;
    if (gdb_wal_active(g)) {
        GV_WalBuf recs[3];
        size_t n = 0;
        gdb_wal_enc_add_node(&recs[n++], eid, type);
        gdb_wal_enc_set_prop(&recs[n++], GV_GWAL_OP_SET_NODE_PROP, eid, KG_NAME_KEY, name);
        if (has_emb) kg_wal_enc_embedding(&recs[n++], eid, embedding, dimension);
        if (gdb_wal_log_batch(g, recs, n) != 0) return 0;
    }
    if (kg_insert_entity_with_id(kg, eid, name, type, has_emb ? embedding : NULL,
                                 has_emb ? dimension : 0) != 0) {
        if (eid >= g->next_node_id) g->next_node_id = eid + 1;
        GV_WalBuf b;
        gdb_wal_enc_id(&b, GV_GWAL_OP_REMOVE_NODE, eid);
        (void)kg_log1(kg, &b);
        return 0;
    }
    return eid;
}

uint64_t kg_add_entity_locked(GV_KnowledgeGraph *kg, const char *name, const char *type) {
    if (!kg || !name || !type) return 0;
    return kg_add_entity_wlocked(kg, name, type, NULL, 0);
}

uint64_t kg_add_entity(GV_KnowledgeGraph *kg, const char *name, const char *type,
                       const float *embedding, size_t dimension) {
    if (!kg || !name || !type) return 0;
    KG_WRLOCK(kg);
    uint64_t eid = kg_add_entity_wlocked(kg, name, type, embedding, dimension);
    GV_Database *db = kg->vdb;
    int mirror = eid != 0 && db != NULL && embedding && dimension > 0 &&
                 kg->config.embedding_dimension > 0;
    KG_WRUNLOCK(kg);
    if (mirror) kg_vdb_mirror(kg, db, eid, embedding, dimension);
    return eid;
}

int kg_set_entity_embedding(GV_KnowledgeGraph *kg, uint64_t entity_id, const float *embedding,
                            size_t dimension) {
    if (!kg || !embedding || dimension == 0) return -1;
    KG_WRLOCK(kg);
    KG_EntityExt *x = kg_entity_ext(kg, entity_id);
    int rc = -1;
    if (x && kg->config.embedding_dimension == dimension) {
        rc = 0;
        if (gdb_wal_active(kg->g)) {
            GV_WalBuf b;
            kg_wal_enc_embedding(&b, entity_id, embedding, dimension);
            rc = kg_log1(kg, &b);
        }
        if (rc == 0) rc = kg_embedding_set(kg, x, embedding, dimension);
    }
    GV_Database *db = kg->vdb;
    KG_WRUNLOCK(kg);
    if (rc == 0 && db != NULL) kg_vdb_mirror(kg, db, entity_id, embedding, dimension);
    return rc;
}

int kg_remove_entity_locked(GV_KnowledgeGraph *kg, uint64_t entity_id) {
    if (!kg || !gdb_find_node_entry(kg->g, entity_id)) return -1;
    GV_WalBuf b;
    if (gdb_wal_active(kg->g)) {
        gdb_wal_enc_id(&b, GV_GWAL_OP_REMOVE_NODE, entity_id);
        if (kg_log1(kg, &b) != 0) return -1;
    }
    int rc = gdb_node_remove_locked(kg->g, entity_id);
    if (rc == 0) kg_vdb_queue_delete(kg, entity_id);
    return rc;
}

int kg_remove_entity(GV_KnowledgeGraph *kg, uint64_t entity_id) {
    if (!kg) return -1;
    KG_WRLOCK(kg);
    int rc = kg_remove_entity_locked(kg, entity_id);
    kg_unlock_write(kg);
    return rc;
}

uint64_t kg_add_relation_locked(GV_KnowledgeGraph *kg, uint64_t subject,
                                const char *predicate, uint64_t object, float weight) {
    if (!kg || !predicate) return 0;
    GV_GraphDB *g = kg->g;
    if (!gdb_find_node_entry(g, subject) || !gdb_find_node_entry(g, object)) return 0;
    uint64_t rid = g->next_edge_id;
    GV_WalBuf b;
    if (gdb_wal_active(g)) {
        gdb_wal_enc_add_edge(&b, rid, subject, object, predicate, weight);
        if (kg_log1(kg, &b) != 0) return 0;
    }
    if (kg_insert_relation_with_id(kg, rid, subject, predicate, object, weight) != 0) {
        if (rid >= g->next_edge_id) g->next_edge_id = rid + 1;
        if (gdb_wal_active(g)) {
            gdb_wal_enc_id(&b, GV_GWAL_OP_REMOVE_EDGE, rid);
            (void)kg_log1(kg, &b);
        }
        return 0;
    }
    return rid;
}

uint64_t kg_add_relation(GV_KnowledgeGraph *kg, uint64_t subject, const char *predicate,
                         uint64_t object, float weight) {
    if (!kg || !predicate) return 0;
    KG_WRLOCK(kg);
    uint64_t rid = kg_add_relation_locked(kg, subject, predicate, object, weight);
    KG_WRUNLOCK(kg);
    return rid;
}

/** @brief Log then remove relation @p relation_id; caller holds the write lock. */
int kg_remove_relation_locked(GV_KnowledgeGraph *kg, uint64_t relation_id) {
    if (!gdb_find_edge_entry(kg->g, relation_id)) return -1;
    GV_WalBuf b;
    if (gdb_wal_active(kg->g)) {
        gdb_wal_enc_id(&b, GV_GWAL_OP_REMOVE_EDGE, relation_id);
        if (kg_log1(kg, &b) != 0) return -1;
    }
    return gdb_edge_remove_locked(kg->g, relation_id);
}

int kg_remove_relation(GV_KnowledgeGraph *kg, uint64_t relation_id) {
    if (!kg) return -1;
    KG_WRLOCK(kg);
    int rc = kg_remove_relation_locked(kg, relation_id);
    KG_WRUNLOCK(kg);
    return rc;
}

/**
 * @brief Validate, log and apply a property mutation (lock held).
 * @param v value to set (ownership taken), or NULL to remove @p key.
 */
static int kg_prop_logged(GV_KnowledgeGraph *kg, int is_rel, uint64_t id, const char *key,
                          GV_PropValue *v) {
    GV_GraphDB *g = kg->g;
    int ok;
    if (is_rel) {
        EdgeEntry *ee = gdb_find_edge_entry(g, id);
        ok = ee && (v || gdb_prop_find(ee->edge.properties, key));
    } else {
        NodeEntry *ne = gdb_find_node_entry(g, id);
        ok = ne && kg_name_rule_ok(key, v) && (v || gdb_prop_find(ne->node.properties, key));
    }
    if (ok && gdb_wal_active(g)) {
        GV_WalBuf b;
        if (!v)
            gdb_wal_enc_remove_prop(&b, is_rel ? GV_GWAL_OP_REMOVE_EDGE_PROP
                                               : GV_GWAL_OP_REMOVE_NODE_PROP, id, key);
        else if (v->type == GV_PROP_STRING)
            gdb_wal_enc_set_prop(&b, is_rel ? GV_GWAL_OP_SET_EDGE_PROP
                                            : GV_GWAL_OP_SET_NODE_PROP, id, key, v->as.s);
        else
            gdb_wal_enc_set_prop_typed(&b, is_rel ? GV_GWAL_OP_SET_EDGE_PROP_TYPED
                                                  : GV_GWAL_OP_SET_NODE_PROP_TYPED, id, key, *v);
        ok = kg_log1(kg, &b) == 0;
    }
    if (!ok) {
        if (v) gv_prop_free(v);
        return -1;
    }
    return is_rel ? kg_relation_prop_apply(kg, id, key, v) : kg_entity_prop_apply(kg, id, key, v);
}

/** @brief Write-lock wrapper around kg_prop_logged. */
static int kg_prop_logged_locking(GV_KnowledgeGraph *kg, int is_rel, uint64_t id,
                                  const char *key, GV_PropValue v) {
    if (!kg || !key) { gv_prop_free(&v); return -1; }
    KG_WRLOCK(kg);
    int rc = kg_prop_logged(kg, is_rel, id, key, &v);
    KG_WRUNLOCK(kg);
    return rc;
}

/** @brief Remove a property under the write lock. */
static int kg_prop_drop(GV_KnowledgeGraph *kg, int is_rel, uint64_t id, const char *key) {
    if (!kg || !key) return -1;
    KG_WRLOCK(kg);
    int rc = kg_prop_logged(kg, is_rel, id, key, NULL);
    KG_WRUNLOCK(kg);
    return rc;
}

int kg_set_entity_prop_locked(GV_KnowledgeGraph *kg, uint64_t entity_id,
                              const char *key, const char *value) {
    if (!kg || !key || !value) return -1;
    GV_PropValue v = gv_prop_string(value);
    return kg_prop_logged(kg, 0, entity_id, key, &v);
}

int kg_set_relation_prop_locked(GV_KnowledgeGraph *kg, uint64_t relation_id,
                                const char *key, const char *value) {
    if (!kg || !key || !value) return -1;
    GV_PropValue v = gv_prop_string(value);
    return kg_prop_logged(kg, 1, relation_id, key, &v);
}

int kg_remove_entity_prop_locked(GV_KnowledgeGraph *kg, uint64_t entity_id, const char *key) {
    if (!kg || !key) return -1;
    return kg_prop_logged(kg, 0, entity_id, key, NULL);
}

int kg_remove_relation_prop_locked(GV_KnowledgeGraph *kg, uint64_t relation_id,
                                   const char *key) {
    if (!kg || !key) return -1;
    return kg_prop_logged(kg, 1, relation_id, key, NULL);
}

int kg_set_entity_prop(GV_KnowledgeGraph *kg, uint64_t entity_id,
                       const char *key, const char *value) {
    if (!kg || !key || !value) return -1;
    return kg_prop_logged_locking(kg, 0, entity_id, key, gv_prop_string(value));
}

int kg_set_relation_prop(GV_KnowledgeGraph *kg, uint64_t relation_id,
                         const char *key, const char *value) {
    if (!kg || !key || !value) return -1;
    return kg_prop_logged_locking(kg, 1, relation_id, key, gv_prop_string(value));
}

int kg_remove_entity_prop(GV_KnowledgeGraph *kg, uint64_t entity_id, const char *key) {
    return kg_prop_drop(kg, 0, entity_id, key);
}

int kg_remove_relation_prop(GV_KnowledgeGraph *kg, uint64_t relation_id, const char *key) {
    return kg_prop_drop(kg, 1, relation_id, key);
}

int kg_set_entity_prop_int64(GV_KnowledgeGraph *kg, uint64_t entity_id,
                             const char *key, int64_t value)
{ return kg_prop_logged_locking(kg, 0, entity_id, key, gv_prop_int64(value)); }

int kg_set_entity_prop_float64(GV_KnowledgeGraph *kg, uint64_t entity_id,
                               const char *key, double value)
{ return kg_prop_logged_locking(kg, 0, entity_id, key, gv_prop_float64(value)); }

int kg_set_entity_prop_bool(GV_KnowledgeGraph *kg, uint64_t entity_id,
                            const char *key, int value)
{ return kg_prop_logged_locking(kg, 0, entity_id, key, gv_prop_bool(value)); }

int kg_set_relation_prop_int64(GV_KnowledgeGraph *kg, uint64_t relation_id,
                               const char *key, int64_t value)
{ return kg_prop_logged_locking(kg, 1, relation_id, key, gv_prop_int64(value)); }

int kg_set_relation_prop_float64(GV_KnowledgeGraph *kg, uint64_t relation_id,
                                 const char *key, double value)
{ return kg_prop_logged_locking(kg, 1, relation_id, key, gv_prop_float64(value)); }

int kg_set_relation_prop_bool(GV_KnowledgeGraph *kg, uint64_t relation_id,
                              const char *key, int value)
{ return kg_prop_logged_locking(kg, 1, relation_id, key, gv_prop_bool(value)); }

/** @brief Property @p key of an entity or relation, or NULL; caller holds the lock. */
static const GV_GraphProp *kg_prop_locked(const GV_KnowledgeGraph *kg, int is_rel, uint64_t id, const char *key) {
    if (!kg || !key) return NULL;
    if (is_rel) {
        EdgeEntry *ee = gdb_find_edge_entry(kg->g, id);
        return ee ? gdb_prop_find(ee->edge.properties, key) : NULL;
    }
    NodeEntry *ne = gdb_find_node_entry(kg->g, id);
    return ne ? gdb_prop_find(ne->node.properties, key) : NULL;
}

/** @brief Scalar value of an entity or relation property; null when it is absent, a string or a blob. */
static GV_PropValue kg_prop_get(const GV_KnowledgeGraph *kg, int is_rel, uint64_t id,
                                const char *key) {
    GV_PropValue r = gv_prop_null();
    if (!kg || !key) return r;
    KG_RDLOCK(kg);
    const GV_GraphProp *p = kg_prop_locked(kg, is_rel, id, key);
    if (p && p->value.type != GV_PROP_STRING && p->value.type != GV_PROP_BLOB) r = p->value;
    KG_RDUNLOCK(kg);
    return r;
}

int64_t kg_get_entity_prop_int64(const GV_KnowledgeGraph *kg, uint64_t entity_id,
                                 const char *key, int64_t fallback) {
    GV_PropValue v = kg_prop_get(kg, 0, entity_id, key);
    return v.type == GV_PROP_INT64 ? v.as.i : fallback;
}

double kg_get_entity_prop_float64(const GV_KnowledgeGraph *kg, uint64_t entity_id,
                                  const char *key, double fallback) {
    GV_PropValue v = kg_prop_get(kg, 0, entity_id, key);
    return v.type == GV_PROP_FLOAT64 ? v.as.f : fallback;
}

int kg_get_entity_prop_bool(const GV_KnowledgeGraph *kg, uint64_t entity_id,
                            const char *key, int fallback) {
    GV_PropValue v = kg_prop_get(kg, 0, entity_id, key);
    return v.type == GV_PROP_BOOL ? v.as.b : fallback;
}

int64_t kg_get_relation_prop_int64(const GV_KnowledgeGraph *kg, uint64_t relation_id,
                                   const char *key, int64_t fallback) {
    GV_PropValue v = kg_prop_get(kg, 1, relation_id, key);
    return v.type == GV_PROP_INT64 ? v.as.i : fallback;
}

double kg_get_relation_prop_float64(const GV_KnowledgeGraph *kg, uint64_t relation_id,
                                    const char *key, double fallback) {
    GV_PropValue v = kg_prop_get(kg, 1, relation_id, key);
    return v.type == GV_PROP_FLOAT64 ? v.as.f : fallback;
}

int kg_get_relation_prop_bool(const GV_KnowledgeGraph *kg, uint64_t relation_id,
                              const char *key, int fallback) {
    GV_PropValue v = kg_prop_get(kg, 1, relation_id, key);
    return v.type == GV_PROP_BOOL ? v.as.b : fallback;
}

void kg_lock_read(const GV_KnowledgeGraph *kg) {
    KG_RDLOCK(kg);
}

void kg_lock_write(GV_KnowledgeGraph *kg) {
    KG_WRLOCK(kg);
}

void kg_unlock_read(const GV_KnowledgeGraph *kg) {
    KG_RDUNLOCK(kg);
}

const GV_KGEntity *kg_get_entity_locked(const GV_KnowledgeGraph *kg, uint64_t entity_id) {
    KG_EntityExt *x = kg ? kg_entity_ext(kg, entity_id) : NULL;
    return x ? &x->view : NULL;
}

const GV_KGEntity *kg_get_entity(const GV_KnowledgeGraph *kg, uint64_t entity_id) {
    if (!kg) return NULL;
    KG_RDLOCK(kg);
    const GV_KGEntity *e = kg_get_entity_locked(kg, entity_id);
    KG_RDUNLOCK(kg);
    return e;
}

const GV_KGRelation *kg_get_relation_locked(const GV_KnowledgeGraph *kg, uint64_t relation_id) {
    KG_RelationExt *x = kg ? kg_relation_ext(kg, relation_id) : NULL;
    return x ? &x->view : NULL;
}

const GV_KGRelation *kg_get_relation(const GV_KnowledgeGraph *kg, uint64_t relation_id) {
    if (!kg) return NULL;
    KG_RDLOCK(kg);
    const GV_KGRelation *r = kg_get_relation_locked(kg, relation_id);
    KG_RDUNLOCK(kg);
    return r;
}

const char *kg_get_entity_prop_locked(const GV_KnowledgeGraph *kg, uint64_t entity_id,
                                      const char *key) {
    return kg_prop_borrow(kg_prop_locked(kg, 0, entity_id, key));
}

const char *kg_get_relation_prop_locked(const GV_KnowledgeGraph *kg, uint64_t relation_id,
                                        const char *key) {
    return kg_prop_borrow(kg_prop_locked(kg, 1, relation_id, key));
}

const char *kg_get_entity_prop(const GV_KnowledgeGraph *kg, uint64_t entity_id,
                               const char *key) {
    if (!kg || !key) return NULL;
    KG_RDLOCK(kg);
    const char *v = kg_get_entity_prop_locked(kg, entity_id, key);
    KG_RDUNLOCK(kg);
    return v;
}

/** @brief Deep copy of property list @p src in order; 0 on success. */
static int kg_props_copy(const GV_GraphProp *src, GV_GraphProp **out) {
    GV_GraphProp *head = NULL, **tail = &head;
    for (; src; src = src->next) {
        GV_GraphProp *p = (GV_GraphProp *)gv_calloc(1, sizeof(GV_GraphProp));
        if (!p) goto fail;
        *tail = p;
        tail = &p->next;
        p->key = gv_dup_cstr(src->key);
        p->value = gv_prop_clone(src->value);
        if ((src->key && !p->key) ||
            (src->value.type == GV_PROP_STRING && src->value.as.s && !p->value.as.s) ||
            (src->value.type == GV_PROP_BLOB && src->value.as.blob.len && !p->value.as.blob.data))
            goto fail;
    }
    *out = head;
    return 0;
fail:
    gdb_prop_list_free(head);
    *out = NULL;
    return -1;
}

int kg_get_entity_copy(GV_KnowledgeGraph *kg, uint64_t id, GV_KGEntity *out) {
    if (!kg || !out) return -1;
    memset(out, 0, sizeof(*out));
    KG_RDLOCK(kg);
    const GV_KGEntity *e = kg_get_entity_locked(kg, id);
    int rc = e ? 0 : -1;
    if (e) {
        out->entity_id = e->entity_id;
        out->created_at = e->created_at;
        out->confidence = e->confidence;
        out->prop_count = e->prop_count;
        out->name = e->name ? gv_dup_cstr(e->name) : NULL;
        out->type = e->type ? gv_dup_cstr(e->type) : NULL;
        if (e->embedding && e->dimension) {
            out->embedding = (float *)gv_alloc(e->dimension * sizeof(float));
            if (out->embedding) {
                memcpy(out->embedding, e->embedding, e->dimension * sizeof(float));
                out->dimension = e->dimension;
            }
        }
        if ((e->name && !out->name) || (e->type && !out->type) ||
            (e->embedding && e->dimension && !out->embedding) ||
            kg_props_copy(e->properties, &out->properties) != 0)
            rc = -1;
    }
    KG_RDUNLOCK(kg);
    if (rc != 0) kg_entity_free_copy(out);
    return rc;
}

void kg_entity_free_copy(GV_KGEntity *e) {
    if (!e) return;
    gv_free(e->name);
    gv_free(e->type);
    gv_free(e->embedding);
    gdb_prop_list_free(e->properties);
    memset(e, 0, sizeof(*e));
}

int kg_get_relation_copy(GV_KnowledgeGraph *kg, uint64_t id, GV_KGRelation *out) {
    if (!kg || !out) return -1;
    memset(out, 0, sizeof(*out));
    KG_RDLOCK(kg);
    const GV_KGRelation *r = kg_get_relation_locked(kg, id);
    int rc = r ? 0 : -1;
    if (r) {
        out->relation_id = r->relation_id;
        out->subject_id = r->subject_id;
        out->object_id = r->object_id;
        out->weight = r->weight;
        out->created_at = r->created_at;
        out->predicate = r->predicate ? gv_dup_cstr(r->predicate) : NULL;
        if ((r->predicate && !out->predicate) ||
            kg_props_copy(r->properties, &out->properties) != 0)
            rc = -1;
    }
    KG_RDUNLOCK(kg);
    if (rc != 0) kg_relation_free_copy(out);
    return rc;
}

void kg_relation_free_copy(GV_KGRelation *r) {
    if (!r) return;
    gv_free(r->predicate);
    gdb_prop_list_free(r->properties);
    memset(r, 0, sizeof(*r));
}

char *kg_get_entity_prop_copy(GV_KnowledgeGraph *kg, uint64_t id, const char *key) {
    if (!kg || !key) return NULL;
    KG_RDLOCK(kg);
    const char *v = kg_get_entity_prop_locked(kg, id, key);
    char *copy = v ? gv_dup_cstr(v) : NULL;
    KG_RDUNLOCK(kg);
    return copy;
}

size_t kg_entity_count_locked(const GV_KnowledgeGraph *kg) {
    return kg ? kg->g->node_count : 0;
}

size_t kg_name_count_locked(const GV_KnowledgeGraph *kg, const char *name) {
    if (!kg || !name) return 0;
    KG_IndexEntry *e = kg_index_find(kg->name_index, kg->name_bucket_count, kg_hash_string(name));
    return e ? e->list.count : 0;
}

size_t kg_type_count_locked(const GV_KnowledgeGraph *kg, const char *type) {
    size_t n = 0;
    if (kg && type) (void)gdb_label_ids(kg->g, type, &n);
    return n;
}

size_t kg_find_entities_by_name_locked(const GV_KnowledgeGraph *kg, const char *name,
                                       uint64_t *out_ids, size_t max_count) {
    if (!kg || !name || !out_ids) return 0;
    size_t found = 0;
    KG_IndexEntry *e = kg_index_find(kg->name_index, kg->name_bucket_count, kg_hash_string(name));
    for (size_t i = 0; e && i < e->list.count && found < max_count; i++) {
        KG_EntityExt *x = kg_entity_ext(kg, e->list.ids[i]);
        if (x && x->view.name && strcmp(x->view.name, name) == 0) out_ids[found++] = e->list.ids[i];
    }
    return found;
}

size_t kg_find_entities_by_type_locked(const GV_KnowledgeGraph *kg, const char *type,
                                       uint64_t *out_ids, size_t max_count) {
    if (!kg || !type || !out_ids) return 0;
    size_t n = 0;
    const uint64_t *ids = gdb_label_ids(kg->g, type, &n);
    if (n > max_count) n = max_count;
    if (n) memcpy(out_ids, ids, n * sizeof(uint64_t));
    return n;
}

int kg_find_entities_by_type(const GV_KnowledgeGraph *kg, const char *type,
                             uint64_t *out_ids, size_t max_count) {
    if (!kg || !type || !out_ids || max_count == 0) return -1;
    KG_RDLOCK(kg);
    size_t found = kg_find_entities_by_type_locked(kg, type, out_ids, max_count);
    KG_RDUNLOCK(kg);
    return (int)found;
}

int kg_find_entities_by_name(const GV_KnowledgeGraph *kg, const char *name,
                             uint64_t *out_ids, size_t max_count) {
    if (!kg || !name || !out_ids || max_count == 0) return -1;
    KG_RDLOCK(kg);
    size_t found = kg_find_entities_by_name_locked(kg, name, out_ids, max_count);
    KG_RDUNLOCK(kg);
    return (int)found;
}

size_t kg_all_entity_ids_locked(const GV_KnowledgeGraph *kg, uint64_t *out_ids,
                                size_t max_count) {
    size_t found = 0;
    if (!kg || !out_ids) return 0;
    const GV_GraphDB *g = kg->g;
    for (size_t b = 0; b < g->node_bucket_count && found < max_count; b++)
        for (NodeEntry *n = g->node_buckets[b]; n && found < max_count; n = n->next)
            out_ids[found++] = n->node.node_id;
    return found;
}

int kg_all_entity_ids(const GV_KnowledgeGraph *kg, uint64_t *out_ids, size_t max_count) {
    if (!kg || !out_ids || max_count == 0) return -1;
    KG_RDLOCK(kg);
    size_t found = kg_all_entity_ids_locked(kg, out_ids, max_count);
    KG_RDUNLOCK(kg);
    return (int)found;
}

void kg_fill_triple(const GV_KnowledgeGraph *kg, const GV_GraphEdge *e, GV_KGTriple *t) {
    t->subject_id = e->source_id;
    t->object_id  = e->target_id;
    t->predicate  = gv_dup_cstr(e->label);
    t->score      = e->weight;
    KG_EntityExt *sx = kg_entity_ext(kg, e->source_id);
    KG_EntityExt *ox = kg_entity_ext(kg, e->target_id);
    t->subject_name = gv_dup_cstr(sx && sx->view.name ? sx->view.name : "?");
    t->object_name  = gv_dup_cstr(ox && ox->view.name ? ox->view.name : "?");
}

static int kg_triple_matches(const GV_GraphEdge *e, const uint64_t *subject,
                             const char *predicate, const uint64_t *object) {
    if (subject && e->source_id != *subject) return 0;
    if (object && e->target_id != *object) return 0;
    if (predicate && strcmp(e->label, predicate) != 0) return 0;
    return 1;
}

/** @brief Emit matching triples from adjacency refs @p refs of one node. */
static size_t kg_triples_from_refs(const GV_KnowledgeGraph *kg, const GV_GraphEdgeRef *refs,
                                   size_t n, const uint64_t *subject, const char *predicate,
                                   const uint64_t *object, GV_KGTriple *out, size_t max_count) {
    size_t found = 0;
    for (size_t i = 0; i < n && found < max_count; i++) {
        EdgeEntry *ee = gdb_find_edge_entry(kg->g, refs[i].edge_id);
        if (ee && kg_triple_matches(&ee->edge, subject, predicate, object))
            kg_fill_triple(kg, &ee->edge, &out[found++]);
    }
    return found;
}

int kg_query_triples(const GV_KnowledgeGraph *kg, const uint64_t *subject,
                     const char *predicate, const uint64_t *object,
                     GV_KGTriple *out, size_t max_count) {
    if (!kg || !out || max_count == 0) return -1;
    KG_RDLOCK(kg);
    const GV_GraphDB *g = kg->g;
    size_t found = 0;
    if (subject || object) {
        NodeEntry *ne = gdb_find_node_entry(g, subject ? *subject : *object);
        const GV_GraphEdgeRef *refs = !ne ? NULL : subject ? ne->node.out_edges : ne->node.in_edges;
        size_t n = !ne ? 0 : subject ? ne->node.out_count : ne->node.in_count;
        found = kg_triples_from_refs(kg, refs, n, subject, predicate, object, out, max_count);
    } else if (predicate) {
        KG_IndexEntry *pe = kg_index_find(kg->predicate_index, kg->rel_bucket_count,
                                          kg_hash_string(predicate));
        for (size_t i = 0; pe && i < pe->list.count && found < max_count; i++) {
            EdgeEntry *ee = gdb_find_edge_entry(g, pe->list.ids[i]);
            if (ee && strcmp(ee->edge.label, predicate) == 0)
                kg_fill_triple(kg, &ee->edge, &out[found++]);
        }
    } else {
        for (size_t b = 0; b < g->edge_bucket_count && found < max_count; b++)
            for (EdgeEntry *e = g->edge_buckets[b]; e && found < max_count; e = e->next)
                kg_fill_triple(kg, &e->edge, &out[found++]);
    }
    KG_RDUNLOCK(kg);
    return (int)found;
}

void kg_free_triples(GV_KGTriple *triples, size_t count) {
    if (!triples) return;
    for (size_t i = 0; i < count; i++) {
        gv_free(triples[i].subject_name);
        gv_free(triples[i].predicate);
        gv_free(triples[i].object_name);
    }
}

/** @brief Snapshot ids and vectors of embedded entities (all, or those absent from sorted @p skip); caller holds the write lock. */
static size_t kg_emb_snapshot(const GV_KnowledgeGraph *kg, const uint64_t *skip, size_t n_skip,
                              uint64_t **ids_out, float **vecs_out) {
    size_t n = kg->embedding_count, dim = kg->config.embedding_dimension, m = 0;
    *ids_out = NULL;
    *vecs_out = NULL;
    if (n == 0 || dim == 0) return 0;
    uint64_t *ids = (uint64_t *)gv_alloc(n * sizeof(uint64_t));
    float *vecs = (float *)gv_alloc(n * dim * sizeof(float));
    if (!ids || !vecs) {
        gv_free(ids);
        gv_free(vecs);
        return 0;
    }
    for (size_t i = 0; i < n; i++) {
        uint64_t id = kg->emb_nodes[i]->view.entity_id;
        if (skip && bsearch(&id, skip, n_skip, sizeof(uint64_t), gdb_u64_cmp)) continue;
        ids[m] = id;
        memcpy(vecs + m * dim, kg->emb_nodes[i]->view.embedding, dim * sizeof(float));
        m++;
    }
    *ids_out = ids;
    *vecs_out = vecs;
    return m;
}

void kg_attach_vector_db(GV_KnowledgeGraph *kg, struct GV_Database *db) {
    if (!kg) return;
    size_t dim = kg->config.embedding_dimension;
    KG_WRLOCK(kg);
    GV_Database *old = kg->vdb;
    uint64_t *old_del = kg->vdb_pending_del;
    size_t old_n = kg->vdb_pending_n;
    kg->vdb_pending_del = NULL;
    kg->vdb_pending_n = kg->vdb_pending_cap = 0;
    kg->vdb = NULL;
    uint64_t *ids = NULL;
    float *vecs = NULL;
    size_t n = db ? kg_emb_snapshot(kg, NULL, 0, &ids, &vecs) : 0;
    KG_WRUNLOCK(kg);
    kg_vdb_delete_ids(old, old_del, old_n);
    gv_free(old_del);
    if (!db) {
        gv_free(ids);
        gv_free(vecs);
        return;
    }
    for (size_t i = 0; i < n; i++) {
        char kid[48];
        db_upsert_by_id(db, kg_vdb_key(kid, ids[i]), vecs + i * dim, dim, NULL, NULL, 0);
    }
    gv_free(vecs);
    if (n > 1) qsort(ids, n, sizeof(uint64_t), gdb_u64_cmp);

    KG_WRLOCK(kg);
    uint64_t *add_ids = NULL;
    float *add_vecs = NULL;
    size_t add_n = kg_emb_snapshot(kg, ids, n, &add_ids, &add_vecs);
    size_t gone_n = 0;
    for (size_t i = 0; i < n; i++)
        if (!gdb_find_node_entry(kg->g, ids[i])) ids[gone_n++] = ids[i];
    kg->vdb = db;
    KG_WRUNLOCK(kg);
    kg_vdb_delete_ids(db, ids, gone_n);
    for (size_t i = 0; i < add_n; i++) kg_vdb_mirror(kg, db, add_ids[i], add_vecs + i * dim, dim);
    gv_free(ids);
    gv_free(add_ids);
    gv_free(add_vecs);
}

uint64_t kg_add_relation_with_chunk(GV_KnowledgeGraph *kg, uint64_t subject,
                                    const char *predicate, uint64_t object,
                                    float weight, const char *chunk_id) {
    uint64_t rid = kg_add_relation(kg, subject, predicate, object, weight);
    if (rid != 0 && chunk_id != NULL) kg_set_relation_prop(kg, rid, "chunk_id", chunk_id);
    return rid;
}

uint64_t kg_add_relation_with_props(GV_KnowledgeGraph *kg, uint64_t subject,
                                    const char *predicate, uint64_t object,
                                    float weight,
                                    const GV_KGPropKV *props, size_t n_props) {
    uint64_t rid = kg_add_relation(kg, subject, predicate, object, weight);
    if (rid != 0 && props != NULL) {
        for (size_t i = 0; i < n_props; i++)
            if (props[i].key && props[i].value)
                kg_set_relation_prop(kg, rid, props[i].key, props[i].value);
    }
    return rid;
}

/** @brief Relation @p id when it carries chunk_id == @p chunk_id (hash-collision check). */
static EdgeEntry *kg_chunk_edge(const GV_KnowledgeGraph *kg, uint64_t id, const char *chunk_id) {
    EdgeEntry *ee = gdb_find_edge_entry(kg->g, id);
    GV_GraphProp *p = ee ? gdb_prop_find(ee->edge.properties, "chunk_id") : NULL;
    return p && kg_prop_str_eq(p->value, chunk_id) ? ee : NULL;
}

int kg_query_triples_by_chunk(const GV_KnowledgeGraph *kg, const char *chunk_id,
                              GV_KGTriple *out, size_t max_count) {
    if (!kg || !chunk_id || !out || max_count == 0) return -1;
    KG_RDLOCK(kg);
    size_t found = 0;
    KG_IndexEntry *ce = kg_index_find(kg->chunk_index, kg->rel_bucket_count,
                                      kg_hash_string(chunk_id));
    for (size_t i = 0; ce && i < ce->list.count && found < max_count; i++) {
        EdgeEntry *ee = kg_chunk_edge(kg, ce->list.ids[i], chunk_id);
        if (ee) kg_fill_triple(kg, &ee->edge, &out[found++]);
    }
    KG_RDUNLOCK(kg);
    return (int)found;
}

int kg_remove_relations_by_chunk(GV_KnowledgeGraph *kg, const char *chunk_id) {
    if (!kg || !chunk_id) return -1;
    KG_WRLOCK(kg);
    KG_IndexEntry *ce = kg_index_find(kg->chunk_index, kg->rel_bucket_count,
                                      kg_hash_string(chunk_id));
    size_t n = ce ? ce->list.count : 0, m = 0;
    uint64_t *ids = n ? (uint64_t *)gv_alloc(n * sizeof(uint64_t)) : NULL;
    if (n && !ids) {
        KG_WRUNLOCK(kg);
        return -1;
    }
    for (size_t i = 0; i < n; i++)
        if (kg_chunk_edge(kg, ce->list.ids[i], chunk_id)) ids[m++] = ce->list.ids[i];
    int rc = 0;
    if (m && gdb_wal_active(kg->g)) {
        GV_WalBuf *recs = (GV_WalBuf *)gv_calloc(m, sizeof(GV_WalBuf));
        if (!recs) rc = -1;
        for (size_t i = 0; recs && i < m; i++)
            gdb_wal_enc_id(&recs[i], GV_GWAL_OP_REMOVE_EDGE, ids[i]);
        if (recs && gdb_wal_log_batch(kg->g, recs, m) != 0) rc = -1;
        gv_free(recs);
    }
    size_t removed = 0;
    for (size_t i = 0; rc == 0 && i < m; i++)
        if (gdb_edge_remove_locked(kg->g, ids[i]) == 0) removed++;
    gv_free(ids);
    KG_WRUNLOCK(kg);
    return rc != 0 ? -1 : (int)removed;
}
