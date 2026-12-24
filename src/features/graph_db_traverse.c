/**
 * @file graph_db_traverse.c
 * @brief Depth-first search, all paths, cached PageRank, degrees, connected components and clustering.
 */
#define _POSIX_C_SOURCE 200112L

#include "features/graph_db_internal.h"
#include "features/graph_algos.h"
#include "core/memory.h"
#include "core/id_map.h"
#include "core/utils.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <pthread.h>

typedef struct {
    uint64_t id;
    size_t   depth;
    size_t   next;   /**< Next adjacency slot: out_edges first, then in_edges. */
} DfsFrame;

int graph_dfs(const GV_GraphDB *g, uint64_t start, size_t max_depth,
                 uint64_t *out_ids, size_t max_count)
{
    if (!g || !out_ids) return -1;

    graph_read_lock(g);
    GV_GdbAdj first;
    if (gdb_node_adj(g, start, &first) != 0) {
        graph_read_unlock(g);
        return -1;
    }

    GV_IdMap depths = {0};
    size_t cap = 64;
    DfsFrame *stack = (DfsFrame *)gv_alloc(cap * sizeof(DfsFrame));
    if (!stack || gv_id_map_put(&depths, start, 0) != 0) {
        gv_free(stack);
        graph_read_unlock(g);
        return -1;
    }

    size_t count = 0, top = 0;
    if (count < max_count) out_ids[count] = start;
    count++;
    stack[top++] = (DfsFrame){ start, 0, 0 };

    while (top > 0 && count < max_count) {
        DfsFrame *fr = &stack[top - 1];
        GV_GdbAdj ne;
        int open = fr->depth < max_depth && gdb_node_adj(g, fr->id, &ne) == 0;
        size_t deg = open ? ne.out_count + ne.in_count : 0;
        if (fr->next >= deg) {
            top--;
            continue;
        }
        size_t k = fr->next++;
        uint64_t nid = k < ne.out_count ? ne.out[k].neighbor_id
                                              : ne.in[k - ne.out_count].neighbor_id;
        size_t d = fr->depth + 1;
        size_t known = gv_id_map_get(&depths, nid);
        if (known <= d && known != GV_ID_MAP_NONE) continue;
        if (gv_id_map_put(&depths, nid, d) != 0) break;
        if (known == GV_ID_MAP_NONE) out_ids[count++] = nid;
        if (top == cap) {
            DfsFrame *ns = (DfsFrame *)gv_realloc(stack, cap * 2 * sizeof(DfsFrame));
            if (!ns) break;
            stack = ns;
            cap *= 2;
        }
        stack[top++] = (DfsFrame){ nid, d, 0 };
    }

    gv_id_map_free(&depths);
    gv_free(stack);
    graph_read_unlock(g);
    return (int)(count < max_count ? count : max_count);
}

/** @brief Dijkstra shortest path: graph_astar with no heuristic. */
int graph_shortest_path(const GV_GraphDB *g, uint64_t from, uint64_t to,
                           GV_GraphPath *path)
{
    return graph_astar(g, from, to, NULL, NULL, path);
}

static int build_path(const GV_GraphDB *g,
                      const uint64_t *node_stack, const uint64_t *edge_stack,
                      size_t depth, GV_GraphPath *out)
{
    out->length = depth;
    out->node_ids = (uint64_t *)gv_alloc((depth + 1) * sizeof(uint64_t));
    out->edge_ids = depth > 0 ? (uint64_t *)gv_alloc(depth * sizeof(uint64_t)) : NULL;
    if (!out->node_ids || (depth > 0 && !out->edge_ids)) {
        graph_free_path(out);
        return -1;
    }
    memcpy(out->node_ids, node_stack, (depth + 1) * sizeof(uint64_t));
    if (depth > 0) {
        memcpy(out->edge_ids, edge_stack, depth * sizeof(uint64_t));
    }

    out->total_weight = 0.0f;
    for (size_t i = 0; i < depth; i++) {
        out->total_weight += gdb_edge_tag(g, edge_stack[i]).weight;
    }
    return 0;
}

static int is_on_path(const uint64_t *node_stack, size_t depth, uint64_t id)
{
    for (size_t i = 0; i <= depth; i++) {
        if (node_stack[i] == id) return 1;
    }
    return 0;
}

int graph_all_paths(const GV_GraphDB *g, uint64_t from, uint64_t to,
                       size_t max_depth, GV_GraphPath *paths, size_t max_paths)
{
    if (!g || !paths) return -1;

    graph_read_lock(g);

    GV_GdbAdj end;
    if (gdb_node_adj(g, from, &end) != 0 || gdb_node_adj(g, to, &end) != 0) {
        graph_read_unlock(g);
        return -1;
    }
    if (max_depth > g->node_count) max_depth = g->node_count;

    uint64_t *node_stack = (uint64_t *)gv_alloc((max_depth + 2) * sizeof(uint64_t));
    uint64_t *edge_stack = (uint64_t *)gv_alloc((max_depth + 1) * sizeof(uint64_t));
    size_t   *next = (size_t *)gv_alloc((max_depth + 1) * sizeof(size_t));
    if (!node_stack || !edge_stack || !next) {
        gv_free(node_stack);
        gv_free(edge_stack);
        gv_free(next);
        graph_read_unlock(g);
        return -1;
    }

    size_t path_count = 0;
    node_stack[0] = from;
    if (from == to) {
        if (max_paths > 0 && build_path(g, node_stack, edge_stack, 0, &paths[0]) == 0)
            path_count = 1;
    } else {
        size_t depth = 0;
        next[0] = 0;
        for (;;) {
            if (path_count >= max_paths) break;
            GV_GdbAdj ne;
            if (depth >= max_depth || gdb_node_adj(g, node_stack[depth], &ne) != 0 ||
                next[depth] >= ne.out_count) {
                if (depth == 0) break;
                depth--;
                continue;
            }
            size_t i = next[depth]++;
            uint64_t nid = ne.out[i].neighbor_id;
            if (is_on_path(node_stack, depth, nid)) continue;
            node_stack[depth + 1] = nid;
            edge_stack[depth] = ne.out[i].edge_id;
            if (nid == to) {
                if (build_path(g, node_stack, edge_stack, depth + 1, &paths[path_count]) == 0)
                    path_count++;
                continue;
            }
            depth++;
            next[depth] = 0;
        }
    }

    gv_free(node_stack);
    gv_free(edge_stack);
    gv_free(next);
    graph_read_unlock(g);
    return (int)path_count;
}

void graph_free_path(GV_GraphPath *path)
{
    if (!path) return;
    gv_free(path->node_ids);
    gv_free(path->edge_ids);
    path->node_ids = NULL;
    path->edge_ids = NULL;
    path->length = 0;
    path->total_weight = 0.0f;
}

typedef struct {
    uint64_t id;
    float    score;
} PrPair;

static int pr_pair_cmp(const void *a, const void *b)
{
    uint64_t x = ((const PrPair *)a)->id, y = ((const PrPair *)b)->id;
    return x < y ? -1 : x > y;
}

/** @brief Look @p node_id up in the cache when it matches; 1 on hit. Caller holds pr_mu. */
static int pr_cache_lookup(const GV_GraphDB *g, uint64_t version, size_t iterations,
                           float damping, uint64_t node_id, float *out)
{
    if (!g->pr_ids || g->pr_version != version || g->pr_iterations != iterations ||
        g->pr_damping != damping)
        return 0;
    size_t lo = 0, hi = g->pr_count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (g->pr_ids[mid] < node_id) lo = mid + 1;
        else hi = mid;
    }
    *out = (lo < g->pr_count && g->pr_ids[lo] == node_id) ? g->pr_scores[lo] : 0.0f;
    return 1;
}

/** @brief PageRank of one node from graph_pagerank_all, cached per graph version. */
float graph_pagerank(const GV_GraphDB *g, uint64_t node_id,
                        size_t iterations, float damping)
{
    if (!g || iterations == 0) return 0.0f;
    GV_GraphDB *mg = (GV_GraphDB *)g;
    uint64_t version = graph_version(g);
    float result = 0.0f;

    pthread_mutex_lock(&mg->pr_mu);
    int hit = pr_cache_lookup(g, version, iterations, damping, node_id, &result);
    pthread_mutex_unlock(&mg->pr_mu);
    if (hit) return result;

    GV_GraphNodeScores all;
    if (graph_pagerank_all(g, iterations, damping, &all) != 0) return 0.0f;
    PrPair *pairs = all.count ? (PrPair *)gv_alloc(all.count * sizeof(PrPair)) : NULL;
    uint64_t *ids = all.count ? (uint64_t *)gv_alloc(all.count * sizeof(uint64_t)) : NULL;
    float *scores = all.count ? (float *)gv_alloc(all.count * sizeof(float)) : NULL;
    for (size_t i = 0; i < all.count; i++)
        if (all.node_ids[i] == node_id) { result = (float)all.scores[i]; break; }
    if (pairs && ids && scores) {
        for (size_t i = 0; i < all.count; i++)
            pairs[i] = (PrPair){ all.node_ids[i], (float)all.scores[i] };
        qsort(pairs, all.count, sizeof(PrPair), pr_pair_cmp);
        for (size_t i = 0; i < all.count; i++) {
            ids[i] = pairs[i].id;
            scores[i] = pairs[i].score;
        }
        pthread_mutex_lock(&mg->pr_mu);
        if (!mg->pr_ids || mg->pr_version <= version) {
            gv_free(mg->pr_ids);
            gv_free(mg->pr_scores);
            mg->pr_ids = ids;
            mg->pr_scores = scores;
            mg->pr_count = all.count;
            mg->pr_version = version;
            mg->pr_iterations = iterations;
            mg->pr_damping = damping;
            ids = NULL;
            scores = NULL;
        }
        pthread_mutex_unlock(&mg->pr_mu);
    }
    gv_free(pairs);
    gv_free(ids);
    gv_free(scores);
    graph_node_scores_free(&all);
    return result;
}

/** @brief Number of edges of a node along @p dirs; 0 when there is no such node. */
static size_t degree_along(const GV_GraphDB *g, uint64_t node_id, int dirs)
{
    if (!g) return 0;
    GV_GdbAdj e;
    graph_read_lock(g);
    if (gdb_node_adj(g, node_id, &e) != 0) e = (GV_GdbAdj){0};
    graph_read_unlock(g);
    return (dirs & GV_GDB_OUT ? e.out_count : 0) + (dirs & GV_GDB_IN ? e.in_count : 0);
}

size_t graph_degree(const GV_GraphDB *g, uint64_t node_id)
{
    return degree_along(g, node_id, GV_GDB_OUT | GV_GDB_IN);
}

size_t graph_in_degree(const GV_GraphDB *g, uint64_t node_id)
{
    return degree_along(g, node_id, GV_GDB_IN);
}

size_t graph_out_degree(const GV_GraphDB *g, uint64_t node_id)
{
    return degree_along(g, node_id, GV_GDB_OUT);
}

int graph_connected_components(const GV_GraphDB *g,
                                  uint64_t *component_ids, size_t max_count)
{
    if (!g || !component_ids) return -1;

    graph_read_lock(g);

    size_t N = g->node_count;
    if (N == 0) {
        graph_read_unlock(g);
        return 0;
    }
    if (max_count < N) {
        graph_read_unlock(g);
        return -1;
    }

    size_t id_count = 0;
    uint64_t *all_ids = gdb_collect_all_node_ids(g, &id_count);
    if (!all_ids) {
        graph_read_unlock(g);
        return -1;
    }

    for (size_t i = 0; i < id_count; i++) {
        component_ids[i] = 0;
    }

    GV_IdMap index = {0};
    uint64_t *queue = (uint64_t *)gv_alloc(id_count * sizeof(uint64_t));
    int ok = queue && gv_id_map_reserve(&index, id_count) == 0;
    for (size_t i = 0; ok && i < id_count; i++) ok = gv_id_map_put(&index, all_ids[i], i) == 0;
    if (!ok) {
        gv_free(all_ids); gv_free(queue); gv_id_map_free(&index);
        graph_read_unlock(g);
        return -1;
    }

    uint64_t comp_id = 0;

    for (size_t i = 0; i < id_count; i++) {
        if (component_ids[i] != 0) continue;

        comp_id++;
        size_t q_head = 0, q_tail = 0;
        queue[q_tail++] = all_ids[i];
        component_ids[i] = comp_id;

        while (q_head < q_tail) {
            uint64_t cur = queue[q_head++];
            GV_GdbAdj ne;
            if (gdb_node_adj(g, cur, &ne) != 0) continue;

            for (int dir = 0; dir < 2; dir++) {
                const GV_GraphEdgeRef *refs = dir == 0 ? ne.out : ne.in;
                size_t n = dir == 0 ? ne.out_count : ne.in_count;
                for (size_t e = 0; e < n; e++) {
                    size_t at = gv_id_map_get(&index, refs[e].neighbor_id);
                    if (at == GV_ID_MAP_NONE || component_ids[at] != 0) continue;
                    component_ids[at] = comp_id;
                    queue[q_tail++] = refs[e].neighbor_id;
                }
            }
        }
    }

    gv_free(all_ids);
    gv_id_map_free(&index);
    gv_free(queue);
    graph_read_unlock(g);
    return (int)comp_id;
}

float graph_clustering_coefficient(const GV_GraphDB *g, uint64_t node_id)
{
    if (!g) return 0.0f;

    graph_read_lock(g);

    GV_GdbAdj ne;
    if (gdb_node_adj(g, node_id, &ne) != 0) {
        graph_read_unlock(g);
        return 0.0f;
    }

    size_t total_refs = ne.out_count + ne.in_count;
    if (total_refs < 2) {
        graph_read_unlock(g);
        return 0.0f;
    }

    uint64_t *neighbors = (uint64_t *)gv_alloc(total_refs * sizeof(uint64_t));
    if (!neighbors) {
        graph_read_unlock(g);
        return 0.0f;
    }

    GV_GdbSeen seen;
    if (gdb_seen_init(&seen, g->next_node_id, total_refs) != 0) {
        gv_free(neighbors);
        graph_read_unlock(g);
        return 0.0f;
    }

    size_t k = gdb_seen_collect(&seen, ne.out, ne.out_count, neighbors, 0, total_refs);
    k = gdb_seen_collect(&seen, ne.in, ne.in_count, neighbors, k, total_refs);

    if (k < 2) {
        gdb_seen_free(&seen);
        gv_free(neighbors);
        graph_read_unlock(g);
        return 0.0f;
    }

    size_t edge_count_among = 0;
    for (size_t i = 0; i < k; i++) {
        GV_GdbAdj nne;
        if (gdb_node_adj(g, neighbors[i], &nne) != 0) continue;
        GV_GdbSeen linked;
        if (gdb_seen_init(&linked, g->next_node_id, 0) != 0)
            continue;
        for (int dir = 0; dir < 2; dir++) {
            size_t n = dir == 0 ? nne.out_count : nne.in_count;
            const GV_GraphEdgeRef *refs = dir == 0 ? nne.out : nne.in;
            for (size_t e = 0; e < n; e++) {
                uint64_t t = refs[e].neighbor_id;
                if (t == node_id || t == neighbors[i] || !gdb_seen_has(&seen, t))
                    continue;
                if (gdb_seen_add(&linked, t) == 1) edge_count_among++;
            }
        }
        gdb_seen_free(&linked);
    }
    edge_count_among /= 2;

    size_t possible = k * (k - 1) / 2;
    float cc = (possible > 0) ? (float)edge_count_among / (float)possible : 0.0f;
    if (cc > 1.0f) cc = 1.0f;

    gdb_seen_free(&seen);
    gv_free(neighbors);
    graph_read_unlock(g);
    return cc;
}
