/**
 * @file knowledge_graph_query.c
 * @brief Search, entity resolution, link prediction, spreading activation, context expansion and stats of the
 * knowledge graph.
 */
#define _POSIX_C_SOURCE 200112L

#include "features/knowledge_graph.h"
#include "features/knowledge_graph_internal.h"
#include "core/memory.h"
#include "core/id_bitmap.h"
#include "core/id_map.h"
#include "core/heap.h"
#include "core/utils.h"
#include "core/types.h"
#include "storage/database.h"
#include "search/distance.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <pthread.h>
#include <limits.h>
#include <math.h>

#define KG_DUP_BLOCK 256 /**< Pairs whose distance is computed in one go. */
#define KG_DUP_PLAIN 4   /**< Entities compared before the unit vectors of all are worth making. */

/** @brief Edge record behind an adjacency ref (NULL if it vanished). */
static const GV_GraphEdge *kg_ref_edge(const GV_KnowledgeGraph *kg, const GV_GraphEdgeRef *r) {
    EdgeEntry *ee = gdb_find_edge_entry(kg->g, r->edge_id);
    return ee ? &ee->edge : NULL;
}

static int kg_are_connected(const GV_KnowledgeGraph *kg, uint64_t a, uint64_t b) {
    NodeEntry *ne = gdb_find_node_entry(kg->g, a);
    if (!ne) return 0;
    for (size_t i = 0; i < ne->node.out_count; i++)
        if (ne->node.out_edges[i].neighbor_id == b) return 1;
    for (size_t i = 0; i < ne->node.in_count; i++)
        if (ne->node.in_edges[i].neighbor_id == b) return 1;
    return 0;
}

/** @brief Number of a's neighbour occurrences that are also neighbours of b. */
static size_t kg_shared_neighbors(const GV_KnowledgeGraph *kg, uint64_t a, uint64_t b) {
    NodeEntry *na = gdb_find_node_entry(kg->g, a);
    NodeEntry *nb = gdb_find_node_entry(kg->g, b);
    if (!na || !nb) return 0;
    GV_IdBitmap *bset = gv_id_bitmap_create();
    if (!bset) return 0;
    for (size_t i = 0; i < nb->node.out_count; i++)
        gv_id_bitmap_add(bset, nb->node.out_edges[i].neighbor_id);
    for (size_t i = 0; i < nb->node.in_count; i++)
        gv_id_bitmap_add(bset, nb->node.in_edges[i].neighbor_id);
    size_t shared = 0;
    for (size_t i = 0; i < na->node.out_count; i++)
        shared += gv_id_bitmap_contains(bset, na->node.out_edges[i].neighbor_id) ? 1 : 0;
    for (size_t i = 0; i < na->node.in_count; i++)
        shared += gv_id_bitmap_contains(bset, na->node.in_edges[i].neighbor_id) ? 1 : 0;
    gv_id_bitmap_free(bset);
    return shared;
}

/** @brief True if the entity participates in at least one relation with @p predicate. */
static int kg_entity_has_predicate(const GV_KnowledgeGraph *kg, uint64_t entity_id,
                                   const char *predicate) {
    NodeEntry *ne = gdb_find_node_entry(kg->g, entity_id);
    if (!ne) return 0;
    for (int side = 0; side < 2; side++) {
        size_t n = side == 0 ? ne->node.out_count : ne->node.in_count;
        const GV_GraphEdgeRef *refs = side == 0 ? ne->node.out_edges : ne->node.in_edges;
        for (size_t i = 0; i < n; i++) {
            const GV_GraphEdge *e = kg_ref_edge(kg, &refs[i]);
            if (e && strcmp(e->label, predicate) == 0) return 1;
        }
    }
    return 0;
}

typedef struct {
    uint64_t id;
    float    score;
} KG_ScorePair;

static int kg_score_cmp_desc(const void *a, const void *b) {
    float sa = ((const KG_ScorePair *)a)->score;
    float sb = ((const KG_ScorePair *)b)->score;
    if (sa > sb) return -1;
    if (sa < sb) return  1;
    return 0;
}

/** @brief Append a scored id, growing the buffer; returns 0 on success. */
static int kg_pairs_push(KG_ScorePair **pairs, size_t *count, size_t *cap,
                         uint64_t id, float score) {
    if (gv_array_reserve(pairs, sizeof(**pairs), *count, cap) != 0) return -1;
    (*pairs)[*count].id = id;
    (*pairs)[*count].score = score;
    (*count)++;
    return 0;
}

/** @brief Fill @p out with owned copies of entity @p id's name and type. */
static void kg_fill_result(const GV_KnowledgeGraph *kg, uint64_t id, float similarity, GV_KGSearchResult *out) {
    const KG_EntityExt *x = kg_entity_ext(kg, id);
    out->entity_id  = id;
    out->name       = x ? gv_dup_cstr(x->view.name) : NULL;
    out->type       = x ? gv_dup_cstr(x->view.type) : NULL;
    out->similarity = similarity;
}

/** @brief Write the top @p k of @p pairs as search results; returns the count. */
static int kg_emit_results(const GV_KnowledgeGraph *kg, KG_ScorePair *pairs, size_t n,
                           size_t k, GV_KGSearchResult *results) {
    size_t rc = gv_topk_select(pairs, n, sizeof(KG_ScorePair), k, kg_score_cmp_desc);
    for (size_t i = 0; i < rc; i++) kg_fill_result(kg, pairs[i].id, pairs[i].score, &results[i]);
    return (int)rc;
}

int kg_expand_context(const GV_KnowledgeGraph *kg,
                      const uint64_t *seeds, size_t n_seeds,
                      size_t radius, GV_KGTriple *out, size_t max_count) {
    if (!kg || !out || max_count == 0 || radius == 0) return -1;
    if (n_seeds > 0 && !seeds) return -1;

    KG_RDLOCK(kg);
    GV_IdBitmap *vset = gv_id_bitmap_create();
    GV_IdBitmap *rset = gv_id_bitmap_create();
    size_t f_cap = n_seeds ? n_seeds : 1, nf_cap = 64;
    uint64_t *frontier = (uint64_t *)gv_alloc(f_cap * sizeof(uint64_t));
    uint64_t *next_f = (uint64_t *)gv_alloc(nf_cap * sizeof(uint64_t));
    if (!vset || !rset || !frontier || !next_f) {
        gv_id_bitmap_free(vset); gv_id_bitmap_free(rset);
        gv_free(frontier); gv_free(next_f);
        KG_RDUNLOCK(kg);
        return -1;
    }

    size_t f_len = 0;
    for (size_t i = 0; i < n_seeds; i++) {
        uint64_t id = seeds[i];
        if (!gdb_find_node_entry(kg->g, id) || gv_id_bitmap_contains(vset, id)) continue;
        if (gv_id_bitmap_add(vset, id) != 0) continue;
        frontier[f_len++] = id;
    }

    size_t total_found = 0;
    for (size_t hop = 0; hop < radius && total_found < max_count; hop++) {
        size_t nf_len = 0;
        for (size_t i = 0; i < f_len && total_found < max_count; i++) {
            NodeEntry *ne = gdb_find_node_entry(kg->g, frontier[i]);
            if (!ne) continue;
            for (int dir = 0; dir < 2 && total_found < max_count; dir++) {
                size_t ecnt = dir == 0 ? ne->node.out_count : ne->node.in_count;
                const GV_GraphEdgeRef *refs = dir == 0 ? ne->node.out_edges : ne->node.in_edges;
                for (size_t k = 0; k < ecnt && total_found < max_count; k++) {
                    const GV_GraphEdge *e = kg_ref_edge(kg, &refs[k]);
                    if (!e || gv_id_bitmap_contains(rset, e->edge_id)) continue;
                    if (gv_id_bitmap_add(rset, e->edge_id) != 0) continue;
                    kg_fill_triple(kg, e, &out[total_found++]);
                    uint64_t nb = refs[k].neighbor_id;
                    if (gv_id_bitmap_contains(vset, nb)) continue;
                    if (gv_array_reserve(&next_f, sizeof(uint64_t), nf_len, &nf_cap) != 0) continue;
                    if (gv_id_bitmap_add(vset, nb) != 0) continue;
                    next_f[nf_len++] = nb;
                }
            }
        }
        uint64_t *tmp = frontier; frontier = next_f; next_f = tmp;
        size_t tcap = f_cap; f_cap = nf_cap; nf_cap = tcap;
        f_len = nf_len;
        if (f_len == 0) break;
    }

    gv_id_bitmap_free(vset);
    gv_id_bitmap_free(rset);
    gv_free(frontier);
    gv_free(next_f);
    KG_RDUNLOCK(kg);
    return (int)total_found;
}

int kg_query_reverse(const GV_KnowledgeGraph *kg, uint64_t object,
                     const char *predicate, GV_KGTriple *out, size_t max_count) {
    return kg_query_triples(kg, NULL, predicate, &object, out, max_count);
}

typedef struct {
    const char *entity_type;
    const char *predicate;
} KG_HitFilter;

/** @brief Live KG entity id named by vdb hit @p hit, or 0 (caller holds the KG read lock). */
static uint64_t kg_vdb_hit_entity(const GV_KnowledgeGraph *kg, GV_Database *vdb,
                                  const GV_SearchResult *hit) {
    char sid[64];
    const size_t plen = sizeof(KG_VDB_PREFIX) - 1;
    if (db_get_id_by_index_copy(vdb, hit->id, sid, sizeof(sid)) != 0 ||
        strncmp(sid, KG_VDB_PREFIX, plen) != 0) return 0;
    uint64_t eid = strtoull(sid + plen, NULL, 10);
    return kg_entity_ext(kg, eid) ? eid : 0;
}

/** @brief True when entity @p x passes the type and predicate filter. */
static int kg_hit_filter_ok(const GV_KnowledgeGraph *kg, const KG_EntityExt *x,
                            const KG_HitFilter *f) {
    if (!f) return 1;
    if (f->entity_type && x->view.type && strcmp(x->view.type, f->entity_type) != 0) return 0;
    return !f->predicate || kg_entity_has_predicate(kg, x->view.entity_id, f->predicate);
}

/** @brief Fill @p results from vdb hits that name a live KG entity passing @p f; returns the count written (<= k). */
static size_t kg_collect_vdb_hits(const GV_KnowledgeGraph *kg, GV_Database *vdb,
                                  const GV_SearchResult *sr, int n_sr, size_t k,
                                  const KG_HitFilter *f, GV_KGSearchResult *results, int fill) {
    size_t out = 0;
    for (int i = 0; i < n_sr && out < k; i++) {
        uint64_t eid = kg_vdb_hit_entity(kg, vdb, &sr[i]);
        KG_EntityExt *x = eid ? kg_entity_ext(kg, eid) : NULL;
        if (!x || !kg_hit_filter_ok(kg, x, f)) continue;
        if (fill) kg_fill_result(kg, eid, 1.0f - sr[i].distance, &results[out]);
        out++;
    }
    return out;
}

/** @brief Top-@p k entities from the attached vector DB, post-filtered by @p f, refetching wider until k pass or the DB is exhausted. */
static int kg_vdb_search(const GV_KnowledgeGraph *kg, GV_Database *vdb, const float *query,
                         size_t k, const KG_HitFilter *f, GV_KGSearchResult *results) {
    size_t fetch = k * 4 < 32 ? 32 : k * 4;
    for (;;) {
        GV_SearchResult *sr = (GV_SearchResult *)gv_calloc(fetch, sizeof(GV_SearchResult));
        if (!sr) return -1;
        int n_sr = db_search_scored(vdb, query, fetch, sr, GV_DISTANCE_COSINE);
        if (n_sr < 0) { gv_free(sr); return -1; }
        int exhausted = (size_t)n_sr < fetch || fetch >= ((size_t)1 << 24);
        KG_RDLOCK(kg);
        size_t live = kg_collect_vdb_hits(kg, vdb, sr, n_sr, k, f, results, 0);
        size_t out = 0;
        if (live >= k || exhausted)
            out = kg_collect_vdb_hits(kg, vdb, sr, n_sr, k, f, results, 1);
        KG_RDUNLOCK(kg);
        gv_free(sr);
        if (live >= k || exhausted) return (int)out;
        fetch *= 4;
    }
}

/** @brief Attached vector DB, or NULL. */
static GV_Database *kg_vdb_get(const GV_KnowledgeGraph *kg) {
    KG_RDLOCK(kg);
    GV_Database *vdb = kg->vdb;
    KG_RDUNLOCK(kg);
    return vdb;
}

/** @brief Whether scoring @p ncand filtered entities beats the full scan, or with @p vdb the vector search for @p k. */
static int kg_filter_wins(const GV_KnowledgeGraph *kg, const GV_Database *vdb, size_t ncand, size_t k) {
    if (!vdb) return ncand <= kg->embedding_count / 8;
    return ncand <= 256 || ncand / 32 <= k || ncand <= kg->embedding_count / 32;
}

/** @brief Set the bit of the embedding slot of entity @p id, if it has one. */
static void kg_slot_add(const GV_KnowledgeGraph *kg, uint64_t *slots, uint64_t id) {
    const KG_EntityExt *x = kg_entity_ext(kg, id);
    if (x && x->emb_slot_plus1) slots[(x->emb_slot_plus1 - 1) / 64] |= 1ULL << ((x->emb_slot_plus1 - 1) % 64);
}

/** @brief One bit per embedding slot for the at most *@p n entities that could pass @p f, from its rarer index; NULL when a full search is better or on OOM. */
static uint64_t *kg_filter_slots(const GV_KnowledgeGraph *kg, const GV_Database *vdb,
                                 const KG_HitFilter *f, size_t k, size_t *n) {
    if (!f || (!f->entity_type && !f->predicate)) return NULL;
    size_t typed = SIZE_MAX, ends = SIZE_MAX;
    const uint64_t *ids = f->entity_type ? gdb_label_ids(kg->g, f->entity_type, &typed) : NULL;
    if (f->predicate) ends = kg_predicate_count_locked(kg, f->predicate) * 2;
    size_t ncand = typed < ends ? typed : ends;
    uint64_t *slots = kg_filter_wins(kg, vdb, ncand, k)
                          ? (uint64_t *)gv_calloc(kg->embedding_count / 64 + 1, sizeof(uint64_t)) : NULL;
    if (!slots) return NULL;
    *n = ncand;
    if (typed < ends) {
        for (size_t i = 0; i < typed; i++) kg_slot_add(kg, slots, ids[i]);
        return slots;
    }
    KG_IndexEntry *e = kg_index_find(kg->predicate_index, kg->rel_bucket_count, kg_hash_string(f->predicate));
    for (size_t i = 0; ncand && e && i < e->list.count; i++) {
        const EdgeEntry *ee = gdb_find_edge_entry(kg->g, e->list.ids[i]);
        if (!ee || strcmp(ee->edge.label, f->predicate) != 0) continue;
        kg_slot_add(kg, slots, ee->edge.source_id);
        kg_slot_add(kg, slots, ee->edge.target_id);
    }
    return slots;
}

/** @brief First embedding slot from @p i on, among the set bits of @p slots unless that is NULL; at least the embedding count when there is none. */
static size_t kg_slot_from(const GV_KnowledgeGraph *kg, const uint64_t *slots, size_t i) {
    while (slots && i < kg->embedding_count) {
        uint64_t rest = slots[i / 64] >> (i % 64);
        if (rest) return i + (size_t)__builtin_ctzll(rest);
        i = (i / 64 + 1) * 64;
    }
    return i;
}

/** @brief Nonzero when two neighbours among the @p n sorted @p pairs share a score. */
static int kg_pairs_tied(const KG_ScorePair *pairs, size_t n) {
    for (size_t i = 1; i < n; i++)
        if (pairs[i].score == pairs[i - 1].score) return 1;
    return 0;
}

/** @brief Top-@p k entities by cosine similarity among those passing @p f (NULL for all). */
static int kg_search_embedded(const GV_KnowledgeGraph *kg, const float *query_embedding, size_t dimension,
                              size_t k, const KG_HitFilter *f, GV_KGSearchResult *results) {
    if (!kg || !query_embedding || !results || k == 0) return -1;
    if (kg->config.embedding_dimension == 0) return 0;
    if (dimension != kg->config.embedding_dimension) return -1;

    GV_Database *vdb = kg_vdb_get(kg);
    KG_RDLOCK(kg);
    size_t n = kg->embedding_count;
    uint64_t *slots = kg_filter_slots(kg, vdb, f, k, &n);
    if (vdb && !slots) {
        KG_RDUNLOCK(kg);
        return kg_vdb_search(kg, vdb, query_embedding, k, f, results);
    }
    KG_ScorePair *pairs = n ? (KG_ScorePair *)gv_alloc(n * sizeof(KG_ScorePair)) : NULL;
    if (!pairs) {
        KG_RDUNLOCK(kg);
        gv_free(slots);
        return n ? -1 : 0;
    }
    size_t kept = 0;
    for (size_t i = kg_slot_from(kg, slots, 0); i < kg->embedding_count; i = kg_slot_from(kg, slots, i + 1)) {
        const KG_EntityExt *x = kg->emb_nodes[i];
        if (!kg_hit_filter_ok(kg, x, f)) continue;
        pairs[kept].id = x->view.entity_id;
        pairs[kept++].score = vdb ? 1.0f - gv_distance_raw(query_embedding, x->view.embedding, dimension, GV_DISTANCE_COSINE)
                                  : cosine_similarity(query_embedding, x->view.embedding, dimension);
    }
    if (vdb) kept = gv_topk_select(pairs, kept, sizeof(*pairs), k < kept ? k + 1 : kept, kg_score_cmp_desc);
    int tied = vdb && kg_pairs_tied(pairs, kept);
    int rc = tied ? 0 : kg_emit_results(kg, pairs, kept, k, results);
    gv_free(pairs);
    gv_free(slots);
    KG_RDUNLOCK(kg);
    return tied ? kg_vdb_search(kg, vdb, query_embedding, k, f, results) : rc;
}

int kg_search_similar(const GV_KnowledgeGraph *kg,
                      const float *query_embedding, size_t dimension,
                      size_t k, GV_KGSearchResult *results) {
    return kg_search_embedded(kg, query_embedding, dimension, k, NULL, results);
}

int kg_search_by_text(const GV_KnowledgeGraph *kg, const char *text,
                      const float *text_embedding, size_t dimension,
                      size_t k, GV_KGSearchResult *results) {
    if (!kg || !text || !results || k == 0) return -1;

    KG_RDLOCK(kg);
    KG_ScorePair *pairs = NULL;
    size_t pair_count = 0, cap = 0;
    size_t dim = kg->config.embedding_dimension;
    const GV_GraphDB *g = kg->g;
    for (size_t b = 0; b < g->node_bucket_count; b++) {
        for (NodeEntry *n = g->node_buckets[b]; n; n = n->next) {
            const KG_EntityExt *x = (const KG_EntityExt *)n->ext;
            if (!x) continue;
            float score = 0.0f;
            if (x->view.name) {
                if (strcmp(x->view.name, text) == 0) score += 1.0f;
                else if (strstr(x->view.name, text)) score += 0.5f;
            }
            if (text_embedding && dim > 0 && dimension == dim &&
                x->view.embedding && x->view.dimension == dim)
                score += cosine_similarity(text_embedding, x->view.embedding, dim);
            if (score > 0.0f &&
                kg_pairs_push(&pairs, &pair_count, &cap, n->node.node_id, score) != 0)
                break;
        }
    }
    int rc = kg_emit_results(kg, pairs, pair_count, k, results);
    gv_free(pairs);
    KG_RDUNLOCK(kg);
    return rc;
}

void kg_free_search_results(GV_KGSearchResult *results, size_t count) {
    if (!results) return;
    for (size_t i = 0; i < count; i++) {
        gv_free(results[i].name);
        gv_free(results[i].type);
    }
}

uint64_t kg_resolve_entity_id(GV_KnowledgeGraph *kg, const char *name,
                              const char *type, const float *embedding,
                              size_t dimension) {
    if (!kg || !name || !type) return 0;

    KG_RDLOCK(kg);
    uint64_t found = 0;
    KG_IndexEntry *ne = kg_index_find(kg->name_index, kg->name_bucket_count,
                                      kg_hash_string(name));
    for (size_t i = 0; ne && i < ne->list.count && !found; i++) {
        KG_EntityExt *x = kg_entity_ext(kg, ne->list.ids[i]);
        if (x && x->view.name && x->view.type &&
            strcmp(x->view.name, name) == 0 && strcmp(x->view.type, type) == 0)
            found = ne->list.ids[i];
    }

    if (!found && embedding && dimension > 0 && kg->config.embedding_dimension > 0 &&
        dimension == kg->config.embedding_dimension) {
        float best_sim = 0.0f;
        uint64_t best_id = 0;
        KG_HitFilter f = { type, NULL };
        size_t n = 0;
        uint64_t *slots = kg_filter_slots(kg, NULL, &f, 1, &n);
        for (size_t i = kg_slot_from(kg, slots, 0); i < kg->embedding_count; i = kg_slot_from(kg, slots, i + 1)) {
            KG_EntityExt *x = kg->emb_nodes[i];
            if (!x->view.type || strcmp(x->view.type, type) != 0) continue;
            float sim = cosine_similarity(embedding, x->view.embedding, dimension);
            if (sim > best_sim) {
                best_sim = sim;
                best_id = x->view.entity_id;
            }
        }
        gv_free(slots);
        if (best_sim >= kg->config.similarity_threshold && best_id != 0) found = best_id;
    }
    KG_RDUNLOCK(kg);
    return found ? found : kg_add_entity(kg, name, type, embedding, dimension);
}

int kg_resolve_entity(GV_KnowledgeGraph *kg, const char *name,
                      const char *type, const float *embedding,
                      size_t dimension) {
    uint64_t id = kg_resolve_entity_id(kg, name, type, embedding, dimension);
    if (id > (uint64_t)INT_MAX) return INT_MAX;
    return (int)id;
}

/** @brief First @p head numbers of every embedding scaled to length one, in slot order; NULL on OOM. */
static float *kg_unit_heads(const GV_KnowledgeGraph *kg, size_t head) {
    size_t dim = kg->config.embedding_dimension, n = kg->embedding_count;
    float *out = n > SIZE_MAX / sizeof(float) / head ? NULL : (float *)gv_alloc(n * head * sizeof(float));
    for (size_t i = 0; out && i < n; i++) {
        const float *v = kg->emb_nodes[i]->view.embedding;
        float dot, na, nb;
        gv_dot_norms(v, v, dim, &dot, &na, &nb);
        float scale = na < 1e-12f ? 0.0f : 1.0f / sqrtf(na);
        for (size_t d = 0; d < head; d++) out[i * head + d] = v[d] * scale;
    }
    return out;
}

int kg_find_duplicates(const GV_KnowledgeGraph *kg, float threshold,
                       GV_KGLinkPrediction *out, size_t max_count) {
    if (!kg || !out || max_count == 0) return -1;
    if (kg->config.embedding_dimension == 0) return 0;

    KG_RDLOCK(kg);
    size_t found = 0;
    size_t dim = kg->config.embedding_dimension;
    size_t n = kg->embedding_count;
    size_t head = threshold >= 0.9f && dim >= 32 ? dim / 4 : dim;
    float *heads = NULL, gaps[KG_DUP_BLOCK], limit = 2.0f - 2.0f * threshold + 1e-3f;
    for (size_t i = 0; i < n && found < max_count; i++) {
        if (i == KG_DUP_PLAIN) heads = kg_unit_heads(kg, head);
        for (size_t j = i + 1; j < n && found < max_count; j++) {
            size_t at = (j - i - 1) % KG_DUP_BLOCK;
            if (heads && at == 0)
                gv_l2sq_rows(heads + i * head, heads + j * head, n - j < KG_DUP_BLOCK ? n - j : KG_DUP_BLOCK, head, gaps);
            if (heads && gaps[at] > limit) continue;
            float sim = cosine_similarity(kg->emb_nodes[i]->view.embedding,
                                          kg->emb_nodes[j]->view.embedding, dim);
            if (sim >= threshold) {
                out[found].entity_a = kg->emb_nodes[i]->view.entity_id;
                out[found].entity_b = kg->emb_nodes[j]->view.entity_id;
                out[found].predicted_predicate = gv_dup_cstr("duplicate");
                out[found].confidence = sim;
                found++;
            }
        }
    }
    gv_free(heads);
    KG_RDUNLOCK(kg);
    return (int)found;
}

/** @brief Link-prediction score of @p other_id for @p entity_id at similarity @p sim; 0 when it does not qualify. */
static int kg_link_score(const GV_KnowledgeGraph *kg, uint64_t entity_id, uint64_t other_id,
                         float sim, float *score) {
    if (other_id == entity_id || sim < kg->config.link_prediction_threshold ||
        kg_are_connected(kg, entity_id, other_id)) return 0;
    size_t shared = kg_shared_neighbors(kg, entity_id, other_id);
    float boost = shared > 0 ? 0.1f * (float)shared : 0.0f;
    if (boost > 0.2f) boost = 0.2f;
    *score = sim + boost > 1.0f ? 1.0f : sim + boost;
    return 1;
}

/** @brief Write the top @p k candidates as "related_to" predictions; returns the count. */
static int kg_emit_links(uint64_t entity_id, KG_ScorePair *cand, size_t n, size_t k,
                         GV_KGLinkPrediction *results) {
    size_t rc = gv_topk_select(cand, n, sizeof(KG_ScorePair), k, kg_score_cmp_desc);
    for (size_t i = 0; i < rc; i++) {
        results[i].entity_a = entity_id;
        results[i].entity_b = cand[i].id;
        results[i].predicted_predicate = gv_dup_cstr("related_to");
        results[i].confidence = cand[i].score;
    }
    return (int)rc;
}

/** @brief Link prediction through the attached vector DB: widen the fetch until no unseen hit can beat the k-th score. */
static int kg_predict_links_vdb(const GV_KnowledgeGraph *kg, GV_Database *vdb,
                                uint64_t entity_id, size_t k, GV_KGLinkPrediction *results) {
    size_t dim = kg->config.embedding_dimension;
    float *src = (float *)gv_alloc(dim * sizeof(float));
    if (!src) return -1;
    KG_RDLOCK(kg);
    const float *e = kg_embedding_get(kg, entity_id);
    if (e) memcpy(src, e, dim * sizeof(float));
    KG_RDUNLOCK(kg);
    if (!e) {
        gv_free(src);
        return 0;
    }
    size_t fetch = (k + 1) * 4 < 32 ? 32 : (k + 1) * 4;
    for (;;) {
        GV_SearchResult *sr = (GV_SearchResult *)gv_calloc(fetch, sizeof(GV_SearchResult));
        KG_ScorePair *cand = (KG_ScorePair *)gv_alloc(fetch * sizeof(KG_ScorePair));
        int n_sr = sr && cand ? db_search_scored(vdb, src, fetch, sr, GV_DISTANCE_COSINE) : -1;
        if (n_sr < 0) {
            gv_free(sr);
            gv_free(cand);
            gv_free(src);
            return -1;
        }
        int done = (size_t)n_sr < fetch || fetch >= ((size_t)1 << 24);
        float last_sim = 1.0f;
        size_t nc = 0;
        KG_RDLOCK(kg);
        for (int i = 0; i < n_sr; i++) {
            float sim = 1.0f - sr[i].distance, score;
            last_sim = sim;
            if (sim < kg->config.link_prediction_threshold) { done = 1; break; }
            uint64_t other = kg_vdb_hit_entity(kg, vdb, &sr[i]);
            if (other && kg_link_score(kg, entity_id, other, sim, &score)) {
                cand[nc].id = other;
                cand[nc].score = score;
                nc++;
            }
        }
        KG_RDUNLOCK(kg);
        gv_free(sr);
        size_t top = gv_topk_select(cand, nc, sizeof(KG_ScorePair), k, kg_score_cmp_desc);
        if (top >= k && cand[k - 1].score >= last_sim + 0.2f) done = 1;
        int rc = done ? kg_emit_links(entity_id, cand, top, k, results) : 0;
        gv_free(cand);
        if (done) {
            gv_free(src);
            return rc;
        }
        fetch *= 4;
    }
}

int kg_predict_links(const GV_KnowledgeGraph *kg, uint64_t entity_id,
                     size_t k, GV_KGLinkPrediction *results) {
    if (!kg || !results || k == 0) return -1;
    if (kg->config.embedding_dimension == 0) return 0;

    GV_Database *vdb = kg_vdb_get(kg);
    if (vdb != NULL) return kg_predict_links_vdb(kg, vdb, entity_id, k, results);

    KG_RDLOCK(kg);
    size_t dim = kg->config.embedding_dimension;
    const float *src_emb = kg_embedding_get(kg, entity_id);
    if (!src_emb) {
        KG_RDUNLOCK(kg);
        return 0;
    }
    KG_ScorePair *cand = NULL;
    size_t cand_count = 0, cap = 0;
    for (size_t i = 0; i < kg->embedding_count; i++) {
        uint64_t other_id = kg->emb_nodes[i]->view.entity_id;
        float score, sim = cosine_similarity(src_emb, kg->emb_nodes[i]->view.embedding, dim);
        if (!kg_link_score(kg, entity_id, other_id, sim, &score)) continue;
        if (kg_pairs_push(&cand, &cand_count, &cap, other_id, score) != 0) break;
    }
    KG_RDUNLOCK(kg);
    int rc = kg_emit_links(entity_id, cand, cand_count, k, results);
    gv_free(cand);
    return rc;
}

int kg_for_each_hop_locked(const GV_KnowledgeGraph *kg, uint64_t entity_id,
                           int dir, const char *predicate,
                           GV_KGHopVisitor visit, void *ctx) {
    if (!kg || !visit) return -1;
    GV_GdbAdj adj;
    if (gdb_node_adj(kg->g, entity_id, &adj) != 0) return 0;
    uint32_t want = predicate ? gdb_label_number(kg->g, predicate) : 0;
    if (want == GV_GDB_NO_LABEL) return 0;

    int count = 0;
    for (int side = 0; side < 2; side++) {
        if ((side == 0 && dir < 0) || (side == 1 && dir > 0)) continue;
        const GV_GraphEdgeRef *refs = side ? adj.in : adj.out;
        const GV_GdbEdgeTag *tags = side ? adj.in_tag : adj.out_tag;
        size_t n = side ? adj.in_count : adj.out_count;
        for (size_t i = 0; i < n; i++) {
            GV_GdbEdgeTag t = tags ? tags[i] : gdb_edge_tag(kg->g, refs[i].edge_id);
            if (t.label == GV_GDB_NO_LABEL || (predicate && t.label != want)) continue;
            GV_KGHop hop = {.relation_id = refs[i].edge_id, .neighbor_id = refs[i].neighbor_id,
                            .predicate = kg->g->strtab_names[t.label], .weight = t.weight, .outgoing = side == 0};
            count++;
            if (visit(&hop, ctx)) return count;
        }
    }
    return count;
}

int kg_for_each_hop(const GV_KnowledgeGraph *kg, uint64_t entity_id,
                    int dir, const char *predicate,
                    GV_KGHopVisitor visit, void *ctx) {
    if (!kg || !visit) return -1;
    KG_RDLOCK(kg);
    int count = kg_for_each_hop_locked(kg, entity_id, dir, predicate, visit, ctx);
    KG_RDUNLOCK(kg);
    return count;
}

int kg_get_neighbors(const GV_KnowledgeGraph *kg, uint64_t entity_id,
                     uint64_t *out_ids, size_t max_count) {
    if (!kg || !out_ids || max_count == 0) return -1;
    return graph_get_neighbors(kg->g, entity_id, out_ids, max_count);
}

int kg_traverse(const GV_KnowledgeGraph *kg, uint64_t start,
                size_t max_depth, uint64_t *out_ids, size_t max_count) {
    if (!kg || !out_ids || max_count == 0) return -1;
    return graph_bfs(kg->g, start, max_depth, out_ids, max_count);
}

int kg_shortest_path(const GV_KnowledgeGraph *kg, uint64_t from,
                     uint64_t to, uint64_t *path_ids, size_t max_len) {
    if (!kg) return -1;
    return graph_shortest_path_hops(kg->g, from, to, path_ids, max_len);
}

static int kg_is_causal_predicate(const char *predicate) {
    if (!predicate) return 0;
    return strcmp(predicate, "causes") == 0 ||
           strcmp(predicate, "caused_by") == 0 ||
           strcmp(predicate, "enables") == 0 ||
           strcmp(predicate, "prevents") == 0;
}

typedef struct {
    float  act;
    size_t depth;
    size_t out_idx;
} KG_ActNode;

typedef struct {
    uint64_t id;
    float    act;
    size_t   depth;
} KG_ActItem;

typedef struct {
    GV_IdMap    map;
    KG_ActNode *nodes;
    size_t      n_nodes, nodes_cap;
    KG_ActItem *queue;
    size_t      q_head, q_tail, q_cap;
    GV_KGActivation *out;
    size_t      out_count, max_out;
} KG_ActState;

/** @brief Record activation @p act at @p depth for @p id; enqueue it only when it improves the best seen. -1 on OOM. */
static int kg_act_offer(KG_ActState *st, uint64_t id, float act, size_t depth) {
    size_t slot = gv_id_map_get(&st->map, id);
    if (slot != GV_ID_MAP_NONE) {
        KG_ActNode *nd = &st->nodes[slot];
        if (act < nd->act || (act == nd->act && depth >= nd->depth)) return 0;
        if (act > nd->act) {
            nd->act = act;
            if (nd->out_idx != SIZE_MAX) st->out[nd->out_idx].activation = act;
        }
        if (depth < nd->depth) nd->depth = depth;
    } else {
        if (gv_array_reserve(&st->nodes, sizeof(*st->nodes), st->n_nodes, &st->nodes_cap) != 0) return -1;
        if (gv_id_map_put(&st->map, id, st->n_nodes) != 0) return -1;
        KG_ActNode *nd = &st->nodes[st->n_nodes++];
        nd->act = act;
        nd->depth = depth;
        nd->out_idx = SIZE_MAX;
        if (st->out_count < st->max_out) {
            nd->out_idx = st->out_count;
            st->out[st->out_count].entity_id = id;
            st->out[st->out_count].activation = act;
            st->out_count++;
        }
    }
    if (st->q_tail == st->q_cap && st->q_head > 0) {
        memmove(st->queue, st->queue + st->q_head, (st->q_tail - st->q_head) * sizeof(KG_ActItem));
        st->q_tail -= st->q_head;
        st->q_head = 0;
    }
    if (gv_array_reserve(&st->queue, sizeof(*st->queue), st->q_tail, &st->q_cap) != 0) return -1;
    st->queue[st->q_tail].id = id;
    st->queue[st->q_tail].act = act;
    st->queue[st->q_tail].depth = depth;
    st->q_tail++;
    return 0;
}

int kg_spreading_activation(const GV_KnowledgeGraph *kg,
                            const uint64_t *seed_entities, size_t seed_count,
                            size_t max_depth, float causal_boost,
                            GV_KGActivation *out, size_t max_out) {
    if (!kg || !seed_entities || seed_count == 0 || !out || max_out == 0) return -1;
    if (causal_boost < 1.0f) causal_boost = 1.0f;

    KG_ActState st;
    memset(&st, 0, sizeof(st));
    st.out = out;
    st.max_out = max_out;

    KG_RDLOCK(kg);
    int rc = 0;
    for (size_t s = 0; s < seed_count && rc == 0; s++)
        if (gdb_find_node_entry(kg->g, seed_entities[s]))
            rc = kg_act_offer(&st, seed_entities[s], 1.0f, 0);

    while (rc == 0 && st.q_head < st.q_tail) {
        KG_ActItem it = st.queue[st.q_head++];
        size_t slot = gv_id_map_get(&st.map, it.id);
        if (slot != GV_ID_MAP_NONE && st.nodes[slot].act > it.act) continue;
        if (it.depth >= max_depth || it.act < 0.05f) continue;

        NodeEntry *ne = gdb_find_node_entry(kg->g, it.id);
        if (!ne) continue;
        for (int dir = 0; dir < 2 && rc == 0; dir++) {
            size_t ecnt = dir == 0 ? ne->node.out_count : ne->node.in_count;
            const GV_GraphEdgeRef *refs = dir == 0 ? ne->node.out_edges : ne->node.in_edges;
            for (size_t i = 0; i < ecnt && rc == 0; i++) {
                const GV_GraphEdge *e = kg_ref_edge(kg, &refs[i]);
                if (!e) continue;
                float edge = 0.7f * e->weight;
                if (kg_is_causal_predicate(e->label)) edge *= causal_boost;
                float nact = it.act * edge;
                if (nact < 0.05f) continue;
                rc = kg_act_offer(&st, refs[i].neighbor_id, nact, it.depth + 1);
            }
        }
    }
    KG_RDUNLOCK(kg);

    gv_id_map_free(&st.map);
    gv_free(st.nodes);
    gv_free(st.queue);
    return rc != 0 ? -1 : (int)st.out_count;
}

int kg_extract_subgraph(const GV_KnowledgeGraph *kg, uint64_t center,
                        size_t radius, GV_KGSubgraph *subgraph) {
    if (!kg || !subgraph) return -1;
    memset(subgraph, 0, sizeof(GV_KGSubgraph));

    KG_RDLOCK(kg);
    const GV_GraphDB *g = kg->g;
    GV_GdbReach bfs;
    if (!gdb_find_node_entry(g, center) || gdb_reach_init(&bfs, g, center, NULL, 0, 0) != 0) {
        KG_RDUNLOCK(kg);
        return -1;
    }
    if (gdb_reach_run(g, &bfs, GV_GDB_OUT | GV_GDB_IN, radius) != 0) {
        gdb_reach_free(&bfs);
        KG_RDUNLOCK(kg);
        return -1;
    }

    uint64_t *ents = (uint64_t *)gv_alloc(bfs.count * sizeof(uint64_t));
    size_t rel_cap = 256, rel_count = 0;
    uint64_t *rels = (uint64_t *)gv_alloc(rel_cap * sizeof(uint64_t));
    if (!ents || !rels) {
        gv_free(ents);
        gv_free(rels);
        gdb_reach_free(&bfs);
        KG_RDUNLOCK(kg);
        return -1;
    }
    memcpy(ents, bfs.ids, bfs.count * sizeof(uint64_t));
    for (size_t i = 0; i < bfs.count; i++) {
        NodeEntry *ne = gdb_find_node_entry(g, bfs.ids[i]);
        for (size_t k = 0; ne && k < ne->node.out_count; k++) {
            if (!gdb_seen_has(&bfs.seen, ne->node.out_edges[k].neighbor_id)) continue;
            if (gv_array_reserve(&rels, sizeof(uint64_t), rel_count, &rel_cap) != 0) break;
            rels[rel_count++] = ne->node.out_edges[k].edge_id;
        }
    }
    subgraph->entity_ids = ents;
    subgraph->entity_count = bfs.count;
    subgraph->relation_ids = rels;
    subgraph->relation_count = rel_count;
    gdb_reach_free(&bfs);
    KG_RDUNLOCK(kg);
    return 0;
}

void kg_free_subgraph(GV_KGSubgraph *subgraph) {
    if (!subgraph) return;
    gv_free(subgraph->entity_ids);
    gv_free(subgraph->relation_ids);
    subgraph->entity_ids = NULL;
    subgraph->relation_ids = NULL;
    subgraph->entity_count = 0;
    subgraph->relation_count = 0;
}

int kg_hybrid_search(const GV_KnowledgeGraph *kg,
                     const float *query_embedding, size_t dimension,
                     const char *entity_type, const char *predicate_filter,
                     size_t k, GV_KGSearchResult *results) {
    KG_HitFilter filter = { entity_type, predicate_filter };
    return kg_search_embedded(kg, query_embedding, dimension, k, &filter, results);
}

/** @brief Visit every distinct predicate (via the predicate index) until @p fn returns non-zero. */
static size_t kg_each_predicate(const GV_KnowledgeGraph *kg,
                                int (*fn)(void *ctx, const char *pred), void *ctx) {
    size_t distinct = 0;
    for (size_t b = 0; b < kg->rel_bucket_count; b++) {
        for (KG_IndexEntry *e = kg->predicate_index[b]; e; e = e->next) {
            const char *seen[8], *only = kg_predicate_text(kg, e);
            size_t ns = 0;
            if (only) {
                distinct++;
                if (fn && fn(ctx, only)) return distinct;
                continue;
            }
            for (size_t i = 0; i < e->list.count; i++) {
                EdgeEntry *ee = gdb_find_edge_entry(kg->g, e->list.ids[i]);
                if (!ee) continue;
                size_t j = 0;
                while (j < ns && strcmp(seen[j], ee->edge.label) != 0) j++;
                if (j < ns) continue;
                if (ns < 8) seen[ns++] = ee->edge.label;
                distinct++;
                if (fn && fn(ctx, ee->edge.label)) return distinct;
            }
        }
    }
    return distinct;
}

/** @brief Visit every non-empty entity type (graph label index) until @p fn returns non-zero. */
static size_t kg_each_type(const GV_KnowledgeGraph *kg,
                           int (*fn)(void *ctx, const char *type), void *ctx) {
    size_t distinct = 0;
    const GV_GraphDB *g = kg->g;
    for (size_t b = 0; b < g->label_bucket_count; b++)
        for (LabelEntry *e = g->label_buckets[b]; e; e = e->next) {
            if (e->count == 0) continue;
            distinct++;
            if (fn && fn(ctx, e->label)) return distinct;
        }
    return distinct;
}

int kg_get_stats(const GV_KnowledgeGraph *kg, GV_KGStats *stats) {
    if (!kg || !stats) return -1;
    KG_RDLOCK(kg);
    memset(stats, 0, sizeof(GV_KGStats));
    stats->entity_count    = kg->g->node_count;
    stats->relation_count  = kg->g->edge_count;
    stats->triple_count    = kg->g->edge_count;
    stats->embedding_count = kg->embedding_count;
    stats->type_count      = kg_each_type(kg, NULL, NULL);
    stats->predicate_count = kg_each_predicate(kg, NULL, NULL);
    KG_RDUNLOCK(kg);
    return 0;
}

float kg_entity_centrality(const GV_KnowledgeGraph *kg, uint64_t entity_id) {
    if (!kg) return -1.0f;
    KG_RDLOCK(kg);
    NodeEntry *ne = gdb_find_node_entry(kg->g, entity_id);
    float c = -1.0f;
    if (ne) {
        size_t total = kg->g->node_count;
        c = total <= 1 ? 0.0f
                       : (float)(ne->node.in_count + ne->node.out_count) / (float)(total - 1);
    }
    KG_RDUNLOCK(kg);
    return c;
}

typedef struct {
    char  **out;
    size_t  n;
    size_t  max;
} KG_StrSink;

static int kg_str_sink(void *ctx, const char *s) {
    KG_StrSink *k = (KG_StrSink *)ctx;
    char *d = gv_dup_cstr(s);
    if (d) k->out[k->n++] = d;
    return k->n >= k->max;
}

int kg_get_entity_types_locked(const GV_KnowledgeGraph *kg, char **out_types,
                               size_t max_count) {
    if (!kg || !out_types || max_count == 0) return -1;
    KG_StrSink sink = { out_types, 0, max_count };
    kg_each_type(kg, kg_str_sink, &sink);
    return (int)sink.n;
}

int kg_get_entity_types(const GV_KnowledgeGraph *kg, char **out_types, size_t max_count) {
    if (!kg || !out_types || max_count == 0) return -1;
    KG_RDLOCK(kg);
    int found = kg_get_entity_types_locked(kg, out_types, max_count);
    KG_RDUNLOCK(kg);
    return found;
}

int kg_get_predicates_locked(const GV_KnowledgeGraph *kg, char **out_predicates,
                             size_t max_count) {
    if (!kg || !out_predicates || max_count == 0) return -1;
    KG_StrSink sink = { out_predicates, 0, max_count };
    kg_each_predicate(kg, kg_str_sink, &sink);
    return (int)sink.n;
}

int kg_get_predicates(const GV_KnowledgeGraph *kg, char **out_predicates, size_t max_count) {
    if (!kg || !out_predicates || max_count == 0) return -1;
    KG_RDLOCK(kg);
    int found = kg_get_predicates_locked(kg, out_predicates, max_count);
    KG_RDUNLOCK(kg);
    return found;
}
