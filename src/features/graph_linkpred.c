/**
 * @file graph_linkpred.c
 * @brief Similarity and link prediction over undirected neighbourhoods, held as sorted arrays of distinct node ids.
 */

#include "features/graph_algos.h"
#include "features/graph_db_internal.h"
#include "core/memory.h"

#include <math.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>

/** A sorted, deduplicated undirected neighborhood N(x). */
typedef struct {
    uint64_t *ids;   /**< Ascending, unique, excludes x itself (may be NULL if count==0). */
    size_t    count;
} GV_Nbhd;

static void nbhd_free(GV_Nbhd *n) {
    if (!n) return;
    gv_free(n->ids);
    n->ids = NULL;
    n->count = 0;
}

/** @brief Append the neighbours of @p node other than @p skip to @p buf at @p n; returns the new count. */
static size_t nbhd_append(const GV_GdbAdj *node, uint64_t skip, uint64_t *buf, size_t n) {
    for (size_t i = 0; i < node->out_count; i++) {
        uint64_t nid = node->out[i].neighbor_id;
        if (nid != skip) buf[n++] = nid;
    }
    for (size_t i = 0; i < node->in_count; i++) {
        uint64_t nid = node->in[i].neighbor_id;
        if (nid != skip) buf[n++] = nid;
    }
    return n;
}

/** @brief Move @p buf with @p n ids into @p out, sorted and without duplicates. */
static void nbhd_take(uint64_t *buf, size_t n, GV_Nbhd *out) {
    if (n == 0) {
        gv_free(buf);
        return;
    }
    qsort(buf, n, sizeof(*buf), gdb_u64_cmp);
    size_t uniq = 1;
    for (size_t i = 1; i < n; i++) {
        if (buf[i] != buf[uniq - 1]) buf[uniq++] = buf[i];
    }
    out->ids = buf;
    out->count = uniq;
}

/** @brief Neighbourhood of node @p self in @p out, empty when @p node is NULL; 0 or -1. */
static int nbhd_build(const GV_GdbAdj *node, uint64_t self, GV_Nbhd *out) {
    out->ids = NULL;
    out->count = 0;
    if (!node) return 0;

    size_t raw = node->out_count + node->in_count;
    if (raw == 0) return 0;

    uint64_t *buf = gv_alloc(raw * sizeof(*buf));
    if (!buf) return -1;
    nbhd_take(buf, nbhd_append(node, self, buf, 0), out);
    return 0;
}

/** @brief Number of ids two sorted, deduplicated neighborhoods share. */
static size_t nbhd_intersection_size(const GV_Nbhd *a, const GV_Nbhd *b) {
    size_t i = 0, j = 0, c = 0;
    while (i < a->count && j < b->count) {
        if (a->ids[i] < b->ids[j]) {
            i++;
        } else if (a->ids[i] > b->ids[j]) {
            j++;
        } else {
            c++; i++; j++;
        }
    }
    return c;
}

/** @brief Size of the union of two neighborhoods that share @p inter ids. */
static size_t nbhd_union_size(const GV_Nbhd *a, const GV_Nbhd *b, size_t inter) {
    return a->count + b->count - inter;
}

/** Undirected degree deg(c) = |N(c)|. */
static size_t undirected_degree(const GV_GraphDB *g, uint64_t id) {
    GV_GdbAdj adj;
    GV_Nbhd n;
    if (nbhd_build(gdb_adj_of(g, id, &adj), id, &n) != 0) return 0;
    size_t deg = n.count;
    nbhd_free(&n);
    return deg;
}

/** @brief Neighbourhoods of @p a and @p b: 0, -1 when a node is absent, -2 when out of memory. */
static int prep_pair(const GV_GraphDB *g, uint64_t a, uint64_t b,
                     GV_Nbhd *na, GV_Nbhd *nb) {
    na->ids = NULL; na->count = 0;
    nb->ids = NULL; nb->count = 0;

    GV_GdbAdj pa_adj;
    const GV_GdbAdj *pa = gdb_adj_of(g, a, &pa_adj);
    GV_GdbAdj pb_adj;
    const GV_GdbAdj *pb = gdb_adj_of(g, b, &pb_adj);
    if (!pa || !pb) return -1;

    if (nbhd_build(pa, a, na) != 0) return -2;
    if (nbhd_build(pb, b, nb) != 0) { nbhd_free(na); return -2; }
    return 0;
}

/** @brief Sum of @p weight_for_deg over the degrees of the common neighbours. */
static double intersection_degree_sum(const GV_GraphDB *g,
                                      const GV_Nbhd *a, const GV_Nbhd *b,
                                      double (*weight_for_deg)(size_t deg)) {
    size_t i = 0, j = 0;
    double acc = 0.0;
    while (i < a->count && j < b->count) {
        if (a->ids[i] < b->ids[j]) {
            i++;
        } else if (a->ids[i] > b->ids[j]) {
            j++;
        } else {
            size_t deg = undirected_degree(g, a->ids[i]);
            acc += weight_for_deg(deg);
            i++; j++;
        }
    }
    return acc;
}

static double adamic_adar_term(size_t deg) {
    if (deg <= 1) return 0.0;
    double l = log((double)deg);
    if (l <= 0.0) return 0.0;
    return 1.0 / l;
}

static double resource_alloc_term(size_t deg) {
    if (deg == 0) return 0.0;
    return 1.0 / (double)deg;
}

typedef double (*NbhdMeasure)(const GV_GraphDB *g, const GV_Nbhd *a, const GV_Nbhd *b);

static double common_neighbors(const GV_GraphDB *g, const GV_Nbhd *a, const GV_Nbhd *b) {
    (void)g;
    return (double)nbhd_intersection_size(a, b);
}

static double total_neighbors(const GV_GraphDB *g, const GV_Nbhd *a, const GV_Nbhd *b) {
    (void)g;
    return (double)nbhd_union_size(a, b, nbhd_intersection_size(a, b));
}

static double preferential_attachment(const GV_GraphDB *g, const GV_Nbhd *a, const GV_Nbhd *b) {
    (void)g;
    return (double)a->count * (double)b->count;
}

static double jaccard_similarity(const GV_GraphDB *g, const GV_Nbhd *a, const GV_Nbhd *b) {
    (void)g;
    size_t inter = nbhd_intersection_size(a, b);
    size_t uni = nbhd_union_size(a, b, inter);
    return (uni == 0) ? 0.0 : (double)inter / (double)uni;
}

static double cosine_neighborhood(const GV_GraphDB *g, const GV_Nbhd *a, const GV_Nbhd *b) {
    (void)g;
    if (a->count == 0 || b->count == 0) return 0.0;
    return (double)nbhd_intersection_size(a, b) / sqrt((double)a->count * (double)b->count);
}

static double adamic_adar(const GV_GraphDB *g, const GV_Nbhd *a, const GV_Nbhd *b) {
    return intersection_degree_sum(g, a, b, adamic_adar_term);
}

static double resource_allocation(const GV_GraphDB *g, const GV_Nbhd *a, const GV_Nbhd *b) {
    return intersection_degree_sum(g, a, b, resource_alloc_term);
}

static NbhdMeasure measure_fn(GV_GraphSimMeasure measure) {
    switch (measure) {
        case GV_GSIM_COSINE:                  return cosine_neighborhood;
        case GV_GSIM_COMMON_NEIGHBORS:        return common_neighbors;
        case GV_GSIM_ADAMIC_ADAR:             return adamic_adar;
        case GV_GSIM_RESOURCE_ALLOCATION:     return resource_allocation;
        case GV_GSIM_PREFERENTIAL_ATTACHMENT: return preferential_attachment;
        case GV_GSIM_JACCARD:
        default:                              return jaccard_similarity;
    }
}

/** @brief Measure of nodes @p a and @p b under one read lock; -1.0 when one is absent, 0.0 when out of memory. */
static double pair_measure(const GV_GraphDB *g, uint64_t a, uint64_t b, NbhdMeasure measure) {
    if (!g) return -1.0;
    GV_Nbhd na, nb;
    graph_read_lock(g);
    int rc = prep_pair(g, a, b, &na, &nb);
    double v = rc == 0 ? measure(g, &na, &nb) : rc == -1 ? -1.0 : 0.0;
    graph_read_unlock(g);
    if (rc == 0) {
        nbhd_free(&na);
        nbhd_free(&nb);
    }
    return v;
}

double graph_common_neighbors(const GV_GraphDB *g, uint64_t a, uint64_t b) {
    return pair_measure(g, a, b, common_neighbors);
}

double graph_total_neighbors(const GV_GraphDB *g, uint64_t a, uint64_t b) {
    return pair_measure(g, a, b, total_neighbors);
}

double graph_preferential_attachment(const GV_GraphDB *g, uint64_t a, uint64_t b) {
    return pair_measure(g, a, b, preferential_attachment);
}

double graph_jaccard_similarity(const GV_GraphDB *g, uint64_t a, uint64_t b) {
    return pair_measure(g, a, b, jaccard_similarity);
}

double graph_cosine_neighborhood(const GV_GraphDB *g, uint64_t a, uint64_t b) {
    return pair_measure(g, a, b, cosine_neighborhood);
}

double graph_adamic_adar(const GV_GraphDB *g, uint64_t a, uint64_t b) {
    return pair_measure(g, a, b, adamic_adar);
}

double graph_resource_allocation(const GV_GraphDB *g, uint64_t a, uint64_t b) {
    return pair_measure(g, a, b, resource_allocation);
}

typedef struct {
    uint64_t node_id;
    double   score;
} GV_ScoredNode;

static int cmp_scored_desc(const void *pa, const void *pb) {
    const GV_ScoredNode *a = pa;
    const GV_ScoredNode *b = pb;
    if (a->score > b->score) return -1;
    if (a->score < b->score) return 1;
    if (a->node_id < b->node_id) return -1;
    if (a->node_id > b->node_id) return 1;
    return 0;
}

/** @brief 1 if @p a ranks below @p b (lower score, or equal score and larger id). */
static int scored_worse(const GV_ScoredNode *a, const GV_ScoredNode *b) {
    return cmp_scored_desc(a, b) > 0;
}

/** @brief Offer @p x to a size-@p k heap whose root is the worst kept entry. */
static void topk_offer(GV_ScoredNode *h, size_t *n, size_t k, GV_ScoredNode x) {
    size_t i;
    if (*n < k) {
        i = (*n)++;
        while (i > 0) {
            size_t p = (i - 1) / 2;
            if (!scored_worse(&x, &h[p])) break;
            h[i] = h[p];
            i = p;
        }
        h[i] = x;
        return;
    }
    if (!scored_worse(&h[0], &x)) return;
    i = 0;
    for (;;) {
        size_t c = 2 * i + 1;
        if (c >= *n) break;
        if (c + 1 < *n && scored_worse(&h[c + 1], &h[c])) c++;
        if (!scored_worse(&h[c], &x)) break;
        h[i] = h[c];
        i = c;
    }
    h[i] = x;
}

/** @brief Distinct nodes adjacent to a neighbour of @p node, without @p node itself; 0 or -1. */
static int build_candidates(const GV_GraphDB *g, uint64_t node, const GV_Nbhd *nself, GV_Nbhd *out) {
    out->ids = NULL;
    out->count = 0;

    GV_GdbAdj nb;
    size_t cap = 0;
    for (size_t i = 0; i < nself->count; i++)
        if (gdb_adj_of(g, nself->ids[i], &nb)) cap += nb.out_count + nb.in_count;
    if (cap == 0) return 0;

    uint64_t *buf = gv_alloc(cap * sizeof(*buf));
    if (!buf) return -1;

    size_t n = 0;
    for (size_t i = 0; i < nself->count; i++)
        if (gdb_adj_of(g, nself->ids[i], &nb)) n = nbhd_append(&nb, node, buf, n);
    nbhd_take(buf, n, out);
    return 0;
}

int graph_topk_similar(const GV_GraphDB *g, uint64_t node, GV_GraphSimMeasure measure,
                       size_t k, GV_GraphNodeScores *out) {
    if (!out) return -1;
    out->node_ids = NULL;
    out->scores = NULL;
    out->count = 0;
    if (!g) return -1;

    graph_read_lock(g);

    GV_GdbAdj adj;
    GV_Nbhd nself = {0}, cands = {0};
    GV_ScoredNode *scored = NULL;
    size_t found = 0;
    int rc = nbhd_build(gdb_adj_of(g, node, &adj), node, &nself);
    if (rc == 0) rc = build_candidates(g, node, &nself, &cands);
    size_t cap = k < cands.count ? k : cands.count;
    if (rc == 0 && cap > 0 && !(scored = gv_alloc(cap * sizeof(*scored)))) rc = -1;

    NbhdMeasure score = measure_fn(measure);
    for (size_t i = 0; rc == 0 && scored && i < cands.count; i++) {
        GV_Nbhd nc;
        if (!gdb_adj_of(g, cands.ids[i], &adj)) continue;
        rc = nbhd_build(&adj, cands.ids[i], &nc);
        if (rc != 0) break;
        topk_offer(scored, &found, cap, (GV_ScoredNode){ cands.ids[i], score(g, &nself, &nc) });
        nbhd_free(&nc);
    }
    graph_read_unlock(g);
    nbhd_free(&cands);
    nbhd_free(&nself);

    if (rc == 0 && found > 0) {
        qsort(scored, found, sizeof(*scored), cmp_scored_desc);
        out->node_ids = gv_alloc(found * sizeof(*out->node_ids));
        out->scores = gv_alloc(found * sizeof(*out->scores));
        if (!out->node_ids || !out->scores) {
            graph_node_scores_free(out);
            rc = -1;
        }
    }
    for (size_t i = 0; rc == 0 && i < found; i++) {
        out->node_ids[i] = scored[i].node_id;
        out->scores[i] = scored[i].score;
    }
    if (rc == 0) out->count = found;
    gv_free(scored);
    return rc;
}
