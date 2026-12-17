/**
  * @file knowledge_graph_query.c
  * @brief KG search, reasoning and analytics over the graph-DB core:
  *        similarity/text/hybrid search, entity resolution, link prediction,
  *        hop visiting, spreading activation, context expansion, stats. BFS
  *        traversal, hop-count shortest path, neighbours and subgraph BFS are
  *        the graph DB's own implementations.
  */
#define _POSIX_C_SOURCE 200112L

#include "features/knowledge_graph.h"
#include "features/knowledge_graph_internal.h"
#include "core/memory.h"
#include "core/id_bitmap.h"
#include "core/utils.h"
#include "core/types.h"
#include "storage/database.h"
#include "search/distance.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <pthread.h>
#include <limits.h>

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
    if (*count >= *cap) {
        size_t nc = *cap ? *cap * 2 : 256;
        KG_ScorePair *t = (KG_ScorePair *)gv_realloc(*pairs, nc * sizeof(KG_ScorePair));
        if (!t) return -1;
        *pairs = t;
        *cap = nc;
    }
    (*pairs)[*count].id = id;
    (*pairs)[*count].score = score;
    (*count)++;
    return 0;
}

/** @brief Restore the min-heap (by score) property below slot @p p of a @p k-element heap. */
static void kg_pairs_sift(KG_ScorePair *h, size_t k, size_t p) {
    for (;;) {
        size_t l = 2 * p + 1, m = p;
        if (l < k && h[l].score < h[m].score) m = l;
        if (l + 1 < k && h[l + 1].score < h[m].score) m = l + 1;
        if (m == p) return;
        KG_ScorePair t = h[p]; h[p] = h[m]; h[m] = t;
        p = m;
    }
}

/** @brief Move the @p k best-scoring pairs to pairs[0..k) in descending order via a k-heap; returns min(k, n). */
static size_t kg_pairs_topk(KG_ScorePair *pairs, size_t n, size_t k) {
    if (k > n) k = n;
    if (k == 0) return 0;
    if (k < n) {
        for (size_t r = k / 2; r-- > 0;) kg_pairs_sift(pairs, k, r);
        for (size_t i = k; i < n; i++) {
            if (pairs[i].score <= pairs[0].score) continue;
            pairs[0] = pairs[i];
            kg_pairs_sift(pairs, k, 0);
        }
    }
    if (k > 1) qsort(pairs, k, sizeof(KG_ScorePair), kg_score_cmp_desc);
    return k;
}

/** @brief Write the top @p k of @p pairs as search results; returns the count. */
static int kg_emit_results(const GV_KnowledgeGraph *kg, KG_ScorePair *pairs, size_t n,
                           size_t k, GV_KGSearchResult *results) {
    size_t rc = kg_pairs_topk(pairs, n, k);
    for (size_t i = 0; i < rc; i++) {
        KG_EntityExt *x = kg_entity_ext(kg, pairs[i].id);
        results[i].entity_id  = pairs[i].id;
        results[i].name       = x && x->view.name ? gv_dup_cstr(x->view.name) : NULL;
        results[i].type       = x && x->view.type ? gv_dup_cstr(x->view.type) : NULL;
        results[i].similarity = pairs[i].score;
    }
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
                    if (nf_len >= nf_cap) {
                        uint64_t *tmp = (uint64_t *)gv_realloc(next_f, nf_cap * 2 * sizeof(uint64_t));
                        if (!tmp) continue;
                        next_f = tmp;
                        nf_cap *= 2;
                    }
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
        if (fill) {
            results[out].entity_id  = eid;
            results[out].name       = gv_dup_cstr(x->view.name);
            results[out].type       = gv_dup_cstr(x->view.type);
            results[out].similarity = 1.0f - sr[i].distance;
        }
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

int kg_search_similar(const GV_KnowledgeGraph *kg,
                      const float *query_embedding, size_t dimension,
                      size_t k, GV_KGSearchResult *results) {
    if (!kg || !query_embedding || !results || k == 0) return -1;
    if (kg->config.embedding_dimension == 0) return 0;
    if (dimension != kg->config.embedding_dimension) return -1;

    GV_Database *vdb = kg_vdb_get(kg);
    if (vdb != NULL) return kg_vdb_search(kg, vdb, query_embedding, k, NULL, results);

    KG_RDLOCK(kg);
    size_t n = kg->embedding_count;
    if (n == 0) {
        KG_RDUNLOCK(kg);
        return 0;
    }
    KG_ScorePair *pairs = (KG_ScorePair *)gv_alloc(n * sizeof(KG_ScorePair));
    if (!pairs) {
        KG_RDUNLOCK(kg);
        return -1;
    }
    size_t dim = kg->config.embedding_dimension;
    for (size_t i = 0; i < n; i++) {
        pairs[i].id = kg->emb_nodes[i]->view.entity_id;
        pairs[i].score = cosine_similarity(query_embedding, kg->emb_nodes[i]->view.embedding, dim);
    }
    int rc = kg_emit_results(kg, pairs, n, k, results);
    gv_free(pairs);
    KG_RDUNLOCK(kg);
    return rc;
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
        for (size_t i = 0; i < kg->embedding_count; i++) {
            KG_EntityExt *x = kg->emb_nodes[i];
            if (!x->view.type || strcmp(x->view.type, type) != 0) continue;
            float sim = cosine_similarity(embedding, x->view.embedding, dimension);
            if (sim > best_sim) {
                best_sim = sim;
                best_id = x->view.entity_id;
            }
        }
        if (best_sim >= kg->config.similarity_threshold && best_id != 0) found = best_id;
    }
    KG_RDUNLOCK(kg);
    return found ? found : kg_add_entity(kg, name, type, embedding, dimension);
}

/*
 * Legacy int-returning wrapper. Entity IDs are 64-bit and may not fit in an
 * int; clamp any value that does not fit a non-negative int to INT_MAX.
 * 0 remains the error/not-found sentinel (entity IDs start at 1).
 */
int kg_resolve_entity(GV_KnowledgeGraph *kg, const char *name,
                      const char *type, const float *embedding,
                      size_t dimension) {
    uint64_t id = kg_resolve_entity_id(kg, name, type, embedding, dimension);
    if (id > (uint64_t)INT_MAX) return INT_MAX;
    return (int)id;
}

int kg_find_duplicates(const GV_KnowledgeGraph *kg, float threshold,
                       GV_KGLinkPrediction *out, size_t max_count) {
    if (!kg || !out || max_count == 0) return -1;
    if (kg->config.embedding_dimension == 0) return 0;

    KG_RDLOCK(kg);
    size_t found = 0;
    size_t dim = kg->config.embedding_dimension;
    size_t n = kg->embedding_count;
    for (size_t i = 0; i < n && found < max_count; i++) {
        for (size_t j = i + 1; j < n && found < max_count; j++) {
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
    size_t rc = kg_pairs_topk(cand, n, k);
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
        size_t top = kg_pairs_topk(cand, nc, k);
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
    NodeEntry *ne = gdb_find_node_entry(kg->g, entity_id);
    if (!ne) return 0;

    int count = 0;
    GV_KGHop hop;
    for (int side = 0; side < 2; side++) {
        if ((side == 0 && dir < 0) || (side == 1 && dir > 0)) continue;
        size_t ecnt = side == 0 ? ne->node.out_count : ne->node.in_count;
        const GV_GraphEdgeRef *refs = side == 0 ? ne->node.out_edges : ne->node.in_edges;
        for (size_t i = 0; i < ecnt; i++) {
            const GV_GraphEdge *e = kg_ref_edge(kg, &refs[i]);
            if (!e || (predicate && strcmp(e->label, predicate) != 0)) continue;
            hop.relation_id = e->edge_id;
            hop.neighbor_id = refs[i].neighbor_id;
            hop.predicate = e->label;
            hop.weight = e->weight;
            hop.outgoing = side == 0;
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

typedef struct {
    uint64_t *keys;
    size_t   *vals;
    size_t    mask;
    size_t    used;
} KG_SlotMap;

/** @brief Empty id->slot map with room for 8 keys. */
static int kg_slotmap_init(KG_SlotMap *m) {
    m->keys = (uint64_t *)gv_calloc(16, sizeof(uint64_t));
    m->vals = (size_t *)gv_alloc(16 * sizeof(size_t));
    m->mask = 15;
    m->used = 0;
    if (!m->keys || !m->vals) { gv_free(m->keys); gv_free(m->vals); return -1; }
    return 0;
}

static void kg_slotmap_free(KG_SlotMap *m) {
    gv_free(m->keys);
    gv_free(m->vals);
}

/** @brief Probe position of @p id: its slot when present, else the empty slot where it belongs. */
static size_t kg_slotmap_probe(const KG_SlotMap *m, uint64_t id) {
    size_t h = (size_t)(id * 0x9E3779B97F4A7C15ULL) & m->mask;
    while (m->keys[h] && m->keys[h] != id) h = (h + 1) & m->mask;
    return h;
}

/** @brief Slot value of @p id, or SIZE_MAX when absent. */
static size_t kg_slotmap_get(const KG_SlotMap *m, uint64_t id) {
    size_t h = kg_slotmap_probe(m, id);
    return m->keys[h] ? m->vals[h] : SIZE_MAX;
}

/** @brief Insert absent @p id -> @p val, doubling the table at 50% load; 0 on success. */
static int kg_slotmap_put(KG_SlotMap *m, uint64_t id, size_t val) {
    if ((m->used + 1) * 2 > m->mask + 1) {
        size_t cap = (m->mask + 1) * 2;
        KG_SlotMap n = { (uint64_t *)gv_calloc(cap, sizeof(uint64_t)),
                         (size_t *)gv_alloc(cap * sizeof(size_t)), cap - 1, m->used };
        if (!n.keys || !n.vals) { kg_slotmap_free(&n); return -1; }
        for (size_t i = 0; i <= m->mask; i++) {
            if (!m->keys[i]) continue;
            size_t h = kg_slotmap_probe(&n, m->keys[i]);
            n.keys[h] = m->keys[i];
            n.vals[h] = m->vals[i];
        }
        kg_slotmap_free(m);
        *m = n;
    }
    size_t h = kg_slotmap_probe(m, id);
    m->keys[h] = id;
    m->vals[h] = val;
    m->used++;
    return 0;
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
    KG_SlotMap  map;
    KG_ActNode *nodes;
    size_t      n_nodes, nodes_cap;
    KG_ActItem *queue;
    size_t      q_head, q_tail, q_cap;
    GV_KGActivation *out;
    size_t      out_count, max_out;
} KG_ActState;

/** @brief Record activation @p act at @p depth for @p id; enqueue it only when it improves the best seen. -1 on OOM. */
static int kg_act_offer(KG_ActState *st, uint64_t id, float act, size_t depth) {
    size_t slot = kg_slotmap_get(&st->map, id);
    if (slot != SIZE_MAX) {
        KG_ActNode *nd = &st->nodes[slot];
        if (act < nd->act || (act == nd->act && depth >= nd->depth)) return 0;
        if (act > nd->act) {
            nd->act = act;
            if (nd->out_idx != SIZE_MAX) st->out[nd->out_idx].activation = act;
        }
        if (depth < nd->depth) nd->depth = depth;
    } else {
        if (st->n_nodes == st->nodes_cap) {
            size_t nc = st->nodes_cap ? st->nodes_cap * 2 : 64;
            KG_ActNode *t = (KG_ActNode *)gv_realloc(st->nodes, nc * sizeof(KG_ActNode));
            if (!t) return -1;
            st->nodes = t;
            st->nodes_cap = nc;
        }
        if (kg_slotmap_put(&st->map, id, st->n_nodes) != 0) return -1;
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
    if (st->q_tail == st->q_cap) {
        if (st->q_head > 0) {
            memmove(st->queue, st->queue + st->q_head,
                    (st->q_tail - st->q_head) * sizeof(KG_ActItem));
            st->q_tail -= st->q_head;
            st->q_head = 0;
        }
        if (st->q_tail == st->q_cap) {
            size_t nc = st->q_cap ? st->q_cap * 2 : 64;
            KG_ActItem *t = (KG_ActItem *)gv_realloc(st->queue, nc * sizeof(KG_ActItem));
            if (!t) return -1;
            st->queue = t;
            st->q_cap = nc;
        }
    }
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
    if (kg_slotmap_init(&st.map) != 0) return -1;

    KG_RDLOCK(kg);
    int rc = 0;
    for (size_t s = 0; s < seed_count && rc == 0; s++)
        if (gdb_find_node_entry(kg->g, seed_entities[s]))
            rc = kg_act_offer(&st, seed_entities[s], 1.0f, 0);

    while (rc == 0 && st.q_head < st.q_tail) {
        KG_ActItem it = st.queue[st.q_head++];
        size_t slot = kg_slotmap_get(&st.map, it.id);
        if (slot != SIZE_MAX && st.nodes[slot].act > it.act) continue;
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

    kg_slotmap_free(&st.map);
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
    GV_GdbBfs bfs;
    if (!gdb_find_node_entry(g, center) || gdb_bfs_init(&bfs, g->node_count + 1) != 0) {
        KG_RDUNLOCK(kg);
        return -1;
    }
    gdb_bfs_run(g, center, radius, 0, &bfs);

    uint64_t *ents = (uint64_t *)gv_alloc(bfs.count * sizeof(uint64_t));
    size_t rel_cap = 256, rel_count = 0;
    uint64_t *rels = (uint64_t *)gv_alloc(rel_cap * sizeof(uint64_t));
    if (!ents || !rels) {
        gv_free(ents);
        gv_free(rels);
        gdb_bfs_free(&bfs);
        KG_RDUNLOCK(kg);
        return -1;
    }
    memcpy(ents, bfs.ids, bfs.count * sizeof(uint64_t));
    for (size_t i = 0; i < bfs.count; i++) {
        NodeEntry *ne = gdb_find_node_entry(g, bfs.ids[i]);
        for (size_t k = 0; ne && k < ne->node.out_count; k++) {
            if (!gdb_visited_contains(&bfs.seen, ne->node.out_edges[k].neighbor_id)) continue;
            if (rel_count >= rel_cap) {
                uint64_t *tmp = (uint64_t *)gv_realloc(rels, rel_cap * 2 * sizeof(uint64_t));
                if (!tmp) break;
                rels = tmp;
                rel_cap *= 2;
            }
            rels[rel_count++] = ne->node.out_edges[k].edge_id;
        }
    }
    subgraph->entity_ids = ents;
    subgraph->entity_count = bfs.count;
    subgraph->relation_ids = rels;
    subgraph->relation_count = rel_count;
    gdb_bfs_free(&bfs);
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
    if (!kg || !query_embedding || !results || k == 0) return -1;
    if (kg->config.embedding_dimension == 0) return 0;
    if (dimension != kg->config.embedding_dimension) return -1;

    KG_HitFilter filter = { entity_type, predicate_filter };
    GV_Database *vdb = kg_vdb_get(kg);
    if (vdb != NULL) return kg_vdb_search(kg, vdb, query_embedding, k, &filter, results);

    KG_RDLOCK(kg);
    size_t dim = kg->config.embedding_dimension;
    KG_ScorePair *pairs = NULL;
    size_t pair_count = 0, cap = 0;
    for (size_t i = 0; i < kg->embedding_count; i++) {
        KG_EntityExt *x = kg->emb_nodes[i];
        if (!kg_hit_filter_ok(kg, x, &filter)) continue;
        float sim = cosine_similarity(query_embedding, x->view.embedding, dim);
        if (kg_pairs_push(&pairs, &pair_count, &cap, x->view.entity_id, sim) != 0) break;
    }
    int rc = kg_emit_results(kg, pairs, pair_count, k, results);
    gv_free(pairs);
    KG_RDUNLOCK(kg);
    return rc;
}

/** @brief Visit every distinct predicate (via the predicate index) until @p fn returns non-zero. */
static size_t kg_each_predicate(const GV_KnowledgeGraph *kg,
                                int (*fn)(void *ctx, const char *pred), void *ctx) {
    size_t distinct = 0;
    for (size_t b = 0; b < kg->rel_bucket_count; b++) {
        for (KG_IndexEntry *e = kg->predicate_index[b]; e; e = e->next) {
            const char *seen[8];
            size_t ns = 0;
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
