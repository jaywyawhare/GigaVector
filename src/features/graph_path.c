/** @file graph_path.c
 *  @brief Shortest paths, cycle detection, minimum spanning forest and maximum flow. */
#include "features/graph_minheap.h"
#include "features/graph_algos.h"
#include "features/graph_csr.h"
#include "features/graph_db_internal.h"
#include "core/heap.h"
#include "core/id_map.h"
#include "core/memory.h"

#include <math.h>
#include <float.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>

int graph_single_source_shortest_path(const GV_GraphDB *g, uint64_t source,
                                      int weighted, int directed,
                                      GV_GraphNodeScores *out) {
    if (!g || !out) return -1;
    out->node_ids = NULL; out->scores = NULL; out->count = 0;

    GV_GAContext *ctx = gv_ga_build(g);
    if (!ctx) return -1;
    size_t N = gv_ga_count(ctx);
    if (N == 0) { gv_ga_free(ctx); return 0; }

    if (gdb_ga_scores(ctx, out) != 0) {
        gv_ga_free(ctx);
        return -1;
    }
    double *scores = out->scores;
    for (size_t i = 0; i < N; i++) scores[i] = INFINITY;

    size_t src = gv_ga_index(ctx, source);
    if (src == (size_t)-1) {
        gv_ga_free(ctx);
        return 0;
    }
    scores[src] = 0.0;

    GV_CSR *adj = gv_csr_build_ex(g, ctx, directed ? GV_CSR_OUT : GV_CSR_UNDIRECTED,
                                  (weighted ? GV_CSR_WEIGHTED : 0u) | GV_CSR_KEEP_PARALLEL);
    if (!adj) {
        graph_node_scores_free(out);
        gv_ga_free(ctx);
        return -1;
    }
    const size_t *rp = adj->row_ptr;
    const uint32_t *ci = adj->col_idx;

    if (weighted) {
        MinHeap heap;
        if (mh_init(&heap, N) != 0) {
            gv_csr_free(adj);
            graph_node_scores_free(out);
            gv_ga_free(ctx);
            return -1;
        }
        mh_push(&heap, src, 0.0);
        size_t u;
        while ((u = mh_pop(&heap)) != (size_t)-1) {
            double du = scores[u];
            for (size_t k = rp[u]; k < rp[u + 1]; k++) {
                double w = adj->val[k] > 0.0f ? (double)adj->val[k] : 0.0;
                size_t v = ci[k];
                double nd = du + w;
                if (nd < scores[v]) { scores[v] = nd; mh_push(&heap, v, nd); }
            }
        }
        mh_free(&heap);
    } else {
        size_t *queue = (size_t *)gv_alloc(N * sizeof(size_t));
        if (!queue) {
            gv_csr_free(adj);
            graph_node_scores_free(out);
            gv_ga_free(ctx);
            return -1;
        }
        size_t head = 0, tail = 0;
        queue[tail++] = src;
        while (head < tail) {
            size_t u = queue[head++];
            double du = scores[u];
            for (size_t k = rp[u]; k < rp[u + 1]; k++) {
                size_t v = ci[k];
                if (scores[v] == INFINITY) { scores[v] = du + 1.0; queue[tail++] = v; }
            }
        }
        gv_free(queue);
    }
    gv_csr_free(adj);

    gv_ga_free(ctx);
    return 0;
}

typedef struct {
    uint64_t id;
    uint64_t pred_edge;
    double dist;
    size_t pred;
    int closed;
} PathNode;

typedef struct {
    double dist;
    size_t slot;
} PathItem;

GV_MIN_HEAP_DEFINE(path_heap, PathItem)

/** Nodes reached by a weighted search from one end, stored in order of discovery. */
typedef struct {
    GV_IdMap slot;
    PathNode *nodes;
    size_t count, cap;
    PathItem *heap;
    size_t heap_n, heap_cap;
} PathSide;

/** @brief Offer node @p id at distance @p d (queued under @p key); its slot, or SIZE_MAX when out of memory. */
static size_t path_offer(PathSide *s, uint64_t id, double d, double key, size_t pred, uint64_t edge) {
    size_t v = gv_id_map_get(&s->slot, id);
    if (v == GV_ID_MAP_NONE) {
        v = s->count;
        if (gv_array_reserve((void **)&s->nodes, sizeof(PathNode), v, &s->cap) != 0 || gv_id_map_put(&s->slot, id, v) != 0)
            return SIZE_MAX;
        s->count++;
    }
    s->nodes[v] = (PathNode){.id = id, .pred_edge = edge, .dist = d, .pred = pred};
    if (gv_array_reserve((void **)&s->heap, sizeof(PathItem), s->heap_n, &s->heap_cap) != 0) return SIZE_MAX;
    path_heap_push(s->heap, &s->heap_n, s->heap_cap, (PathItem){key, v});
    return v;
}

/** @brief Drop queue items of settled nodes; 1 while an open node is on top. */
static int path_open(PathSide *s) {
    while (s->heap_n > 0 && s->nodes[s->heap[0].slot].closed) {
        s->heap[0] = s->heap[--s->heap_n];
        path_heap_sift_down(s->heap, s->heap_n, 0);
    }
    return s->heap_n > 0;
}

static void path_side_free(PathSide *s) {
    gv_id_map_free(&s->slot);
    gv_free(s->nodes);
    gv_free(s->heap);
}

/** @brief Copy the path source..@p f of @p fwd joined to @p b..target of @p bwd into @p path; 0 or -1. */
static int path_emit(const PathSide *fwd, size_t f, const PathSide *bwd, size_t b, GV_GraphPath *path) {
    size_t hops = 0, head = 0;
    for (size_t s = f; s != 0; s = fwd->nodes[s].pred) head++;
    hops = head;
    for (size_t s = b; s != 0; s = bwd->nodes[s].pred) hops++;
    path->node_ids = (uint64_t *)gv_alloc((hops + 1) * sizeof(uint64_t));
    path->edge_ids = hops ? (uint64_t *)gv_alloc(hops * sizeof(uint64_t)) : NULL;
    if (!path->node_ids || (hops && !path->edge_ids)) {
        graph_free_path(path);
        return -1;
    }
    size_t s = f;
    for (size_t i = head; i > 0; i--, s = fwd->nodes[s].pred) {
        path->node_ids[i] = fwd->nodes[s].id;
        path->edge_ids[i - 1] = fwd->nodes[s].pred_edge;
    }
    path->node_ids[0] = fwd->nodes[0].id;
    s = b;
    for (size_t i = head; i < hops; i++) {
        path->edge_ids[i] = bwd->nodes[s].pred_edge;
        s = bwd->nodes[s].pred;
        path->node_ids[i + 1] = bwd->nodes[s].id;
    }
    path->length = hops;
    path->total_weight = (float)(fwd->nodes[f].dist + bwd->nodes[b].dist);
    return 0;
}

/**
 * @brief Cheapest path over out edges: from both ends without a heuristic, else A* from the source, which opens a
 * settled node again when a cheaper way to it turns up. Negative weights count as 0.
 */
int graph_astar(const GV_GraphDB *g, uint64_t from, uint64_t to,
                GV_GraphHeuristic heuristic, void *user, GV_GraphPath *path) {
    if (path) memset(path, 0, sizeof(*path));
    if (!g || !path) return -1;
    graph_read_lock(g);
    PathSide side[2] = {{{0}, NULL, 0, 0, NULL, 0, 0}, {{0}, NULL, 0, 0, NULL, 0, 0}};
    GV_GdbAdj adj;
    double best = from == to ? 0.0 : INFINITY;
    size_t meet[2] = {0, 0};
    int rc = gdb_node_adj(g, from, &adj) != 0 || gdb_node_adj(g, to, &adj) != 0 ? -1 : 0;
    if (rc == 0 && (path_offer(&side[0], from, 0.0, 0.0, 0, 0) != 0 || path_offer(&side[1], to, 0.0, 0.0, 0, 0) != 0)) rc = -1;
    while (rc == 0 && from != to && path_open(&side[0]) && path_open(&side[1])) {
        if (heuristic ? side[0].heap[0].slot == meet[0] && meet[0] != 0
                      : side[0].heap[0].dist + side[1].heap[0].dist >= best) break;
        int back = !heuristic && side[1].heap_n < side[0].heap_n;
        PathSide *s = &side[back], *o = &side[!back];
        size_t u = s->heap[0].slot;
        s->nodes[u].closed = 1;
        double du = s->nodes[u].dist;
        if (gdb_node_adj(g, s->nodes[u].id, &adj) != 0) continue;
        const GV_GraphEdgeRef *refs = back ? adj.in : adj.out;
        const GV_GdbEdgeTag *tags = back ? adj.in_tag : adj.out_tag;
        size_t n = back ? adj.in_count : adj.out_count;
        for (size_t e = 0; e < n; e++) {
            double w = (double)(tags ? tags[e] : gdb_edge_tag(g, refs[e].edge_id)).weight;
            double d = du + (w < 0.0 ? 0.0 : w);
            if (!heuristic && !(d < best)) continue;
            size_t v = gv_id_map_get(&s->slot, refs[e].neighbor_id);
            if (v == GV_ID_MAP_NONE ? !(d < INFINITY) : !(d < s->nodes[v].dist)) continue;
            double h = heuristic ? heuristic(refs[e].neighbor_id, to, user) : 0.0;
            v = path_offer(s, refs[e].neighbor_id, d, d + (h >= 0.0 ? h : 0.0), u, refs[e].edge_id);
            if (v == SIZE_MAX) {
                rc = -1;
                break;
            }
            size_t ov = gv_id_map_get(&o->slot, refs[e].neighbor_id);
            GV_GdbAdj joint;
            if (ov == GV_ID_MAP_NONE || !(d + o->nodes[ov].dist < best) || !gdb_adj_of(g, o->nodes[ov].id, &joint)) continue;
            best = d + o->nodes[ov].dist;
            meet[back] = v;
            meet[!back] = ov;
        }
    }
    if (rc == 0) rc = best < INFINITY ? path_emit(&side[0], meet[0], &side[1], meet[1], path) : -1;
    path_side_free(&side[0]);
    path_side_free(&side[1]);
    graph_read_unlock(g);
    return rc;
}

int graph_detect_cycle(const GV_GraphDB *g, int *is_dag, GV_GraphPath *cycle_out) {
    if (cycle_out) {
        cycle_out->node_ids = NULL; cycle_out->edge_ids = NULL;
        cycle_out->length = 0; cycle_out->total_weight = 0.0f;
    }
    if (!g) return -1;

    GV_GAContext *ctx = gv_ga_build(g);
    if (!ctx) return -1;
    size_t N = gv_ga_count(ctx);
    if (N == 0) { if (is_dag) *is_dag = 1; gv_ga_free(ctx); return 0; }

    uint8_t *color = (uint8_t *)gv_calloc(N, sizeof(uint8_t));
    size_t  *parent = (size_t *)gv_alloc(N * sizeof(size_t));
    size_t  *st_node = (size_t *)gv_alloc(N * sizeof(size_t));
    size_t  *st_iter = (size_t *)gv_alloc(N * sizeof(size_t));
    if (!color || !parent || !st_node || !st_iter) {
        gv_free(color); gv_free(parent); gv_free(st_node); gv_free(st_iter);
        gv_ga_free(ctx);
        return -1;
    }
    for (size_t i = 0; i < N; i++) parent[i] = (size_t)-1;

    int acyclic = 1;
    size_t cyc_from = (size_t)-1, cyc_to = (size_t)-1;

    for (size_t start = 0; start < N && acyclic; start++) {
        if (color[start] != 0) continue;
        size_t sp = 0;
        st_node[sp] = start;
        st_iter[sp] = 0;
        color[start] = 1;
        sp++;

        while (sp > 0 && acyclic) {
            size_t u = st_node[sp - 1];
            GV_GdbAdj nu_adj;
            const GV_GdbAdj *nu = gv_ga_adj(ctx, gv_ga_id(ctx, u), &nu_adj);
            size_t oc = nu ? nu->out_count : 0;

            if (st_iter[sp - 1] < oc) {
                size_t ei = st_iter[sp - 1]++;
                size_t v = gv_ga_index(ctx, nu->out[ei].neighbor_id);
                if (v == (size_t)-1) continue;
                if (color[v] == 0) {
                    color[v] = 1;
                    parent[v] = u;
                    st_node[sp] = v;
                    st_iter[sp] = 0;
                    sp++;
                } else if (color[v] == 1) {
                    acyclic = 0;
                    cyc_from = u;
                    cyc_to = v;
                }
            } else {
                color[u] = 2;
                sp--;
            }
        }
    }

    if (is_dag) *is_dag = acyclic;

    int rc = 0;
    if (!acyclic && cycle_out) {
        size_t maxlen = N;
        size_t *chain = (size_t *)gv_alloc(maxlen * sizeof(size_t));
        if (!chain) { rc = -1; }
        else {
            size_t len = 0;
            size_t w = cyc_from;
            chain[len++] = w;
            while (w != cyc_to && parent[w] != (size_t)-1 && len < maxlen) {
                w = parent[w];
                chain[len++] = w;
            }
            uint64_t *node_ids = (uint64_t *)gv_alloc(len * sizeof(uint64_t));
            if (!node_ids) { rc = -1; }
            else {
                for (size_t i = 0; i < len; i++)
                    node_ids[i] = gv_ga_id(ctx, chain[len - 1 - i]);
                cycle_out->node_ids = node_ids;
                cycle_out->edge_ids = NULL;
                cycle_out->length = len;
                cycle_out->total_weight = 0.0f;
            }
            gv_free(chain);
        }
    }

    gv_free(color); gv_free(parent); gv_free(st_node); gv_free(st_iter);
    gv_ga_free(ctx);
    return rc;
}

typedef struct {
    uint64_t edge_id;
    double   weight;
    size_t   u, v;
} MSFEdge;

static int msf_cmp(const void *a, const void *b) {
    const MSFEdge *ea = (const MSFEdge *)a;
    const MSFEdge *eb = (const MSFEdge *)b;
    if (ea->weight < eb->weight) return -1;
    if (ea->weight > eb->weight) return 1;
    if (ea->edge_id < eb->edge_id) return -1;
    if (ea->edge_id > eb->edge_id) return 1;
    return 0;
}

static size_t uf_find(size_t *par, size_t x) {
    while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; }
    return x;
}

int graph_minimum_spanning_forest(const GV_GraphDB *g, GV_GraphEdgeSet *out) {
    if (!g || !out) return -1;
    out->edge_ids = NULL; out->count = 0; out->total_weight = 0.0;

    GV_GAContext *ctx = gv_ga_build(g);
    if (!ctx) return -1;
    size_t N = gv_ga_count(ctx);
    if (N == 0) { gv_ga_free(ctx); return 0; }

    size_t total_edges = 0;
    for (size_t i = 0; i < N; i++) {
        GV_GdbAdj ni_adj;
        const GV_GdbAdj *ni = gv_ga_adj(ctx, gv_ga_id(ctx, i), &ni_adj);
        if (ni) total_edges += ni->out_count;
    }

    MSFEdge *edges = NULL;
    if (total_edges > 0) {
        edges = (MSFEdge *)gv_alloc(total_edges * sizeof(MSFEdge));
        if (!edges) { gv_ga_free(ctx); return -1; }
    }

    size_t ecount = 0;
    for (size_t i = 0; i < N; i++) {
        GV_GdbAdj ni_adj;
        const GV_GdbAdj *ni = gv_ga_adj(ctx, gv_ga_id(ctx, i), &ni_adj);
        if (!ni) continue;
        for (size_t e = 0; e < ni->out_count; e++) {
            size_t v = gv_ga_index(ctx, ni->out[e].neighbor_id);
            if (v == (size_t)-1) continue;
            double w = gv_ga_weight(ctx, ni, 0, e);
            edges[ecount].edge_id = ni->out[e].edge_id;
            edges[ecount].weight = w;
            edges[ecount].u = i;
            edges[ecount].v = v;
            ecount++;
        }
    }

    if (ecount > 1) qsort(edges, ecount, sizeof(MSFEdge), msf_cmp);

    size_t *par  = (size_t *)gv_alloc(N * sizeof(size_t));
    size_t *rank = (size_t *)gv_calloc(N, sizeof(size_t));
    uint64_t *chosen = (ecount > 0) ? (uint64_t *)gv_alloc(ecount * sizeof(uint64_t)) : NULL;
    if (!par || !rank || (ecount > 0 && !chosen)) {
        gv_free(par); gv_free(rank); gv_free(chosen); gv_free(edges);
        gv_ga_free(ctx);
        return -1;
    }
    for (size_t i = 0; i < N; i++) par[i] = i;

    size_t chosen_count = 0;
    double total_w = 0.0;
    for (size_t k = 0; k < ecount; k++) {
        size_t ru = uf_find(par, edges[k].u);
        size_t rv = uf_find(par, edges[k].v);
        if (ru == rv) continue;
        if (rank[ru] < rank[rv]) { size_t t = ru; ru = rv; rv = t; }
        par[rv] = ru;
        if (rank[ru] == rank[rv]) rank[ru]++;
        chosen[chosen_count++] = edges[k].edge_id;
        total_w += edges[k].weight;
    }

    uint64_t *edge_ids = NULL;
    if (chosen_count > 0) {
        edge_ids = (uint64_t *)gv_alloc(chosen_count * sizeof(uint64_t));
        if (!edge_ids) {
            gv_free(par); gv_free(rank); gv_free(chosen); gv_free(edges);
            gv_ga_free(ctx);
            return -1;
        }
        memcpy(edge_ids, chosen, chosen_count * sizeof(uint64_t));
    }

    out->edge_ids = edge_ids;
    out->count = chosen_count;
    out->total_weight = total_w;

    gv_free(par); gv_free(rank); gv_free(chosen); gv_free(edges);
    gv_ga_free(ctx);
    return 0;
}

/** @brief Maximum flow (Edmonds-Karp) over a sparse residual arc list built from the weighted OUT CSR. */
double graph_max_flow(const GV_GraphDB *g, uint64_t source, uint64_t sink) {
    if (!g) return -1.0;
    if (source == sink) return -1.0;

    GV_GAContext *ctx = gv_ga_build(g);
    if (!ctx) return -1.0;
    size_t N = gv_ga_count(ctx);
    if (N == 0) { gv_ga_free(ctx); return -1.0; }

    size_t s = gv_ga_index(ctx, source);
    size_t t = gv_ga_index(ctx, sink);
    if (s == (size_t)-1 || t == (size_t)-1) { gv_ga_free(ctx); return -1.0; }

    GV_CSR *out = gv_csr_build(g, ctx, GV_CSR_OUT, 1);
    if (!out) { gv_ga_free(ctx); return -1.0; }

    size_t A = 2 * out->nnz;
    size_t *head   = (size_t *)gv_alloc((A ? A : 1) * sizeof(size_t));
    double *cap    = (double *)gv_alloc((A ? A : 1) * sizeof(double));
    size_t *adj    = (size_t *)gv_alloc((A ? A : 1) * sizeof(size_t));
    size_t *adj_ptr = (size_t *)gv_calloc(N + 1, sizeof(size_t));
    size_t *parent = (size_t *)gv_alloc(N * sizeof(size_t));
    size_t *queue  = (size_t *)gv_alloc(N * sizeof(size_t));
    if (!head || !cap || !adj || !adj_ptr || !parent || !queue) {
        gv_free(head); gv_free(cap); gv_free(adj); gv_free(adj_ptr);
        gv_free(parent); gv_free(queue);
        gv_csr_free(out);
        gv_ga_free(ctx);
        return -1.0;
    }

    for (size_t u = 0; u < N; u++) {
        for (size_t k = out->row_ptr[u]; k < out->row_ptr[u + 1]; k++) {
            size_t v = out->col_idx[k];
            double c = out->val[k] > 0.0f ? (double)out->val[k] : 0.0;
            head[2 * k] = v;     cap[2 * k] = v == u ? 0.0 : c;
            head[2 * k + 1] = u; cap[2 * k + 1] = 0.0;
            adj_ptr[u + 1]++;
            adj_ptr[v + 1]++;
        }
    }
    for (size_t u = 0; u < N; u++) adj_ptr[u + 1] += adj_ptr[u];
    for (size_t u = 0; u < N; u++) {
        for (size_t k = out->row_ptr[u]; k < out->row_ptr[u + 1]; k++) {
            adj[adj_ptr[u]++] = 2 * k;
            adj[adj_ptr[out->col_idx[k]]++] = 2 * k + 1;
        }
    }
    for (size_t u = N; u > 0; u--) adj_ptr[u] = adj_ptr[u - 1];
    adj_ptr[0] = 0;

    double max_flow = 0.0;
    for (;;) {
        for (size_t i = 0; i < N; i++) parent[i] = (size_t)-1;
        size_t qh = 0, qt = 0;
        queue[qt++] = s;
        parent[s] = A;
        while (qh < qt && parent[t] == (size_t)-1) {
            size_t u = queue[qh++];
            for (size_t i = adj_ptr[u]; i < adj_ptr[u + 1]; i++) {
                size_t a = adj[i], v = head[a];
                if (parent[v] != (size_t)-1 || !(cap[a] > 0.0)) continue;
                parent[v] = a;
                queue[qt++] = v;
            }
        }
        if (parent[t] == (size_t)-1) break;

        double bottleneck = DBL_MAX;
        for (size_t v = t; v != s; v = head[parent[v] ^ 1]) {
            if (cap[parent[v]] < bottleneck) bottleneck = cap[parent[v]];
        }
        if (!(bottleneck > 0.0) || bottleneck == DBL_MAX) break;

        for (size_t v = t; v != s; v = head[parent[v] ^ 1]) {
            cap[parent[v]] -= bottleneck;
            cap[parent[v] ^ 1] += bottleneck;
        }
        max_flow += bottleneck;
    }

    gv_free(head); gv_free(cap); gv_free(adj); gv_free(adj_ptr);
    gv_free(parent); gv_free(queue);
    gv_csr_free(out);
    gv_ga_free(ctx);
    return max_flow;
}
