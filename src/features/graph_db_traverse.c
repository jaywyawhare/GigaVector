/**
  * @file graph_db_traverse.c
  * @brief Graph traversal and analytics: BFS/DFS, Dijkstra, all-paths,
  *        PageRank, degree, connected components, clustering (split from graph_db.c).
  */
#define _POSIX_C_SOURCE 200112L

#include "features/graph_db_internal.h"
#include "features/graph_algos.h"
#include "core/memory.h"
#include "core/utils.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <pthread.h>

int graph_bfs(const GV_GraphDB *g, uint64_t start, size_t max_depth,
                 uint64_t *out_ids, size_t max_count)
{
    if (!g || !out_ids) return -1;

    graph_read_lock(g);
    if (!gdb_find_node_entry(g, start)) {
        graph_read_unlock(g);
        return -1;
    }
    GV_GdbBfs bfs;
    if (gdb_bfs_init(&bfs, 64) != 0) {
        graph_read_unlock(g);
        return -1;
    }
    gdb_bfs_run(g, start, max_depth, 0, &bfs);
    size_t n = bfs.count < max_count ? bfs.count : max_count;
    memcpy(out_ids, bfs.ids, n * sizeof(uint64_t));
    gdb_bfs_free(&bfs);
    graph_read_unlock(g);
    return (int)n;
}

typedef struct {
    uint64_t id;
    size_t   depth;
    size_t   next;   /* next adjacency slot: out_edges first, then in_edges */
} DfsFrame;

int graph_dfs(const GV_GraphDB *g, uint64_t start, size_t max_depth,
                 uint64_t *out_ids, size_t max_count)
{
    if (!g || !out_ids) return -1;

    graph_read_lock(g);
    if (!gdb_find_node_entry(g, start)) {
        graph_read_unlock(g);
        return -1;
    }

    VisitedSet visited;
    size_t cap = 64;
    DfsFrame *stack = (DfsFrame *)gv_alloc(cap * sizeof(DfsFrame));
    if (!stack || gdb_visited_init(&visited, 64) != 0) {
        gv_free(stack);
        graph_read_unlock(g);
        return -1;
    }

    size_t count = 0, top = 0;
    gdb_visited_relax(&visited, start, 0);
    if (count < max_count) out_ids[count] = start;
    count++;
    stack[top++] = (DfsFrame){ start, 0, 0 };

    while (top > 0 && count < max_count) {
        DfsFrame *fr = &stack[top - 1];
        NodeEntry *ne = fr->depth < max_depth ? gdb_find_node_entry(g, fr->id) : NULL;
        size_t deg = ne ? ne->node.out_count + ne->node.in_count : 0;
        if (fr->next >= deg) {
            top--;
            continue;
        }
        size_t k = fr->next++;
        uint64_t nid = k < ne->node.out_count ? ne->node.out_edges[k].neighbor_id
                                              : ne->node.in_edges[k - ne->node.out_count].neighbor_id;
        size_t d = fr->depth + 1;
        int ins = gdb_visited_relax(&visited, nid, d);
        if (ins < 0) break;
        if (ins == 0) continue;
        if (ins == 1) out_ids[count++] = nid;
        if (top == cap) {
            DfsFrame *ns = (DfsFrame *)gv_realloc(stack, cap * 2 * sizeof(DfsFrame));
            if (!ns) break;
            stack = ns;
            cap *= 2;
        }
        stack[top++] = (DfsFrame){ nid, d, 0 };
    }

    gdb_visited_free(&visited);
    gv_free(stack);
    graph_read_unlock(g);
    return (int)(count < max_count ? count : max_count);
}

/** @brief Dijkstra shortest path: graph_astar with no heuristic. */
int graph_shortest_path(const GV_GraphDB *g, uint64_t from, uint64_t to,
                           GV_GraphPath *path)
{
    if (!path) return -1;
    memset(path, 0, sizeof(GV_GraphPath));
    return graph_astar(g, from, to, NULL, NULL, path);
}

static int build_path(const GV_GraphDB *g,
                      const uint64_t *node_stack, const uint64_t *edge_stack,
                      size_t depth, GV_GraphPath *out)
{
    (void)g;
    out->length = depth;
    out->node_ids = (uint64_t *)gv_alloc((depth + 1) * sizeof(uint64_t));
    out->edge_ids = depth > 0 ? (uint64_t *)gv_alloc(depth * sizeof(uint64_t)) : NULL;
    if (!out->node_ids || (depth > 0 && !out->edge_ids)) {
        gv_free(out->node_ids);
        gv_free(out->edge_ids);
        memset(out, 0, sizeof(GV_GraphPath));
        return -1;
    }
    memcpy(out->node_ids, node_stack, (depth + 1) * sizeof(uint64_t));
    if (depth > 0) {
        memcpy(out->edge_ids, edge_stack, depth * sizeof(uint64_t));
    }

    out->total_weight = 0.0f;
    for (size_t i = 0; i < depth; i++) {
        EdgeEntry *ee = gdb_find_edge_entry(g, edge_stack[i]);
        if (ee) out->total_weight += ee->edge.weight;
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

    if (!gdb_find_node_entry(g, from) || !gdb_find_node_entry(g, to)) {
        graph_read_unlock(g);
        return -1;
    }
    /* A simple path visits each node at most once. */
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
            NodeEntry *ne = depth < max_depth ? gdb_find_node_entry(g, node_stack[depth]) : NULL;
            if (!ne || next[depth] >= ne->node.out_count) {
                if (depth == 0) break;
                depth--;
                continue;
            }
            size_t i = next[depth]++;
            uint64_t nid = ne->node.out_edges[i].neighbor_id;
            if (is_on_path(node_stack, depth, nid)) continue;
            node_stack[depth + 1] = nid;
            edge_stack[depth] = ne->node.out_edges[i].edge_id;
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

    /* Computed without pr_mu: graph_pagerank_all takes the graph read lock, and
     * holding pr_mu across it could deadlock against a reader queued behind a writer. */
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

size_t graph_degree(const GV_GraphDB *g, uint64_t node_id)
{
    if (!g) return 0;
    graph_read_lock(g);
    NodeEntry *e = gdb_find_node_entry(g, node_id);
    size_t deg = e ? (e->node.in_count + e->node.out_count) : 0;
    graph_read_unlock(g);
    return deg;
}

size_t graph_in_degree(const GV_GraphDB *g, uint64_t node_id)
{
    if (!g) return 0;
    graph_read_lock(g);
    NodeEntry *e = gdb_find_node_entry(g, node_id);
    size_t deg = e ? e->node.in_count : 0;
    graph_read_unlock(g);
    return deg;
}

size_t graph_out_degree(const GV_GraphDB *g, uint64_t node_id)
{
    if (!g) return 0;
    graph_read_lock(g);
    NodeEntry *e = gdb_find_node_entry(g, node_id);
    size_t deg = e ? e->node.out_count : 0;
    graph_read_unlock(g);
    return deg;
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

    size_t map_cap = id_count * 3;
    uint64_t *map_keys = (uint64_t *)gv_alloc(map_cap * sizeof(uint64_t));
    int *map_occ = (int *)gv_calloc(map_cap, sizeof(int));
    size_t *map_idx = (size_t *)gv_alloc(map_cap * sizeof(size_t));

    if (!map_keys || !map_occ || !map_idx) {
        gv_free(all_ids); gv_free(map_keys); gv_free(map_occ); gv_free(map_idx);
        graph_read_unlock(g);
        return -1;
    }

    for (size_t i = 0; i < id_count; i++) {
        size_t h = (size_t)(all_ids[i] * 2654435761ULL) % map_cap;
        for (size_t j = 0; j < map_cap; j++) {
            size_t p = (h + j) % map_cap;
            if (!map_occ[p]) {
                map_keys[p] = all_ids[i];
                map_occ[p] = 1;
                map_idx[p] = i;
                break;
            }
        }
    }

    uint64_t *queue = (uint64_t *)gv_alloc(id_count * sizeof(uint64_t));
    if (!queue) {
        gv_free(all_ids); gv_free(map_keys); gv_free(map_occ); gv_free(map_idx);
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
            NodeEntry *ne = gdb_find_node_entry(g, cur);
            if (!ne) continue;

            for (size_t e = 0; e < ne->node.out_count; e++) {
                uint64_t nid = ne->node.out_edges[e].neighbor_id;
                size_t nidx = gdb_idmap_lookup(map_keys, map_occ, map_idx,
                                           map_cap, nid);
                if (nidx != (size_t)-1 && component_ids[nidx] == 0) {
                    component_ids[nidx] = comp_id;
                    queue[q_tail++] = nid;
                }
            }
            for (size_t e = 0; e < ne->node.in_count; e++) {
                uint64_t nid = ne->node.in_edges[e].neighbor_id;
                size_t nidx = gdb_idmap_lookup(map_keys, map_occ, map_idx,
                                           map_cap, nid);
                if (nidx != (size_t)-1 && component_ids[nidx] == 0) {
                    component_ids[nidx] = comp_id;
                    queue[q_tail++] = nid;
                }
            }
        }
    }

    gv_free(all_ids);
    gv_free(map_keys);
    gv_free(map_occ);
    gv_free(map_idx);
    gv_free(queue);
    graph_read_unlock(g);
    return (int)comp_id;
}

float graph_clustering_coefficient(const GV_GraphDB *g, uint64_t node_id)
{
    if (!g) return 0.0f;

    graph_read_lock(g);

    NodeEntry *ne = gdb_find_node_entry(g, node_id);
    if (!ne) {
        graph_read_unlock(g);
        return 0.0f;
    }

    size_t total_refs = ne->node.out_count + ne->node.in_count;
    if (total_refs < 2) {
        graph_read_unlock(g);
        return 0.0f;
    }

    uint64_t *neighbors = (uint64_t *)gv_alloc(total_refs * sizeof(uint64_t));
    if (!neighbors) {
        graph_read_unlock(g);
        return 0.0f;
    }

    VisitedSet seen;
    if (gdb_visited_init(&seen, total_refs * 2 + 16) != 0) {
        gv_free(neighbors);
        graph_read_unlock(g);
        return 0.0f;
    }

    size_t k = 0;
    for (size_t i = 0; i < ne->node.out_count; i++) {
        uint64_t nid = ne->node.out_edges[i].neighbor_id;
        if (gdb_visited_insert(&seen, nid) == 1) {
            neighbors[k++] = nid;
        }
    }
    for (size_t i = 0; i < ne->node.in_count; i++) {
        uint64_t nid = ne->node.in_edges[i].neighbor_id;
        if (gdb_visited_insert(&seen, nid) == 1) {
            neighbors[k++] = nid;
        }
    }
    gdb_visited_free(&seen);

    if (k < 2) {
        gv_free(neighbors);
        graph_read_unlock(g);
        return 0.0f;
    }

    VisitedSet nbr_set;
    if (gdb_visited_init(&nbr_set, k * 3 + 16) != 0) {
        gv_free(neighbors);
        graph_read_unlock(g);
        return 0.0f;
    }
    for (size_t i = 0; i < k; i++) {
        gdb_visited_insert(&nbr_set, neighbors[i]);
    }

    /* Count each unordered neighbour pair once, however many parallel or
     * reciprocal edges join it, so the coefficient stays within [0, 1]. */
    size_t edge_count_among = 0;
    for (size_t i = 0; i < k; i++) {
        NodeEntry *nne = gdb_find_node_entry(g, neighbors[i]);
        if (!nne) continue;
        VisitedSet linked;
        if (gdb_visited_init(&linked, (nne->node.out_count + nne->node.in_count) * 2 + 16) != 0)
            continue;
        for (int dir = 0; dir < 2; dir++) {
            size_t n = dir == 0 ? nne->node.out_count : nne->node.in_count;
            const GV_GraphEdgeRef *refs = dir == 0 ? nne->node.out_edges : nne->node.in_edges;
            for (size_t e = 0; e < n; e++) {
                uint64_t t = refs[e].neighbor_id;
                if (t == node_id || t == neighbors[i] || !gdb_visited_contains(&nbr_set, t))
                    continue;
                if (gdb_visited_insert(&linked, t) == 1) edge_count_among++;
            }
        }
        gdb_visited_free(&linked);
    }
    edge_count_among /= 2;

    size_t possible = k * (k - 1) / 2;
    float cc = (possible > 0) ? (float)edge_count_among / (float)possible : 0.0f;
    if (cc > 1.0f) cc = 1.0f;

    gdb_visited_free(&nbr_set);
    gv_free(neighbors);
    graph_read_unlock(g);
    return cc;
}


int gdb_bfs_init(GV_GdbBfs *b, size_t cap)
{
    if (cap == 0) cap = 1;
    memset(b, 0, sizeof(*b));
    b->ids    = (uint64_t *)gv_alloc(cap * sizeof(uint64_t));
    b->depth  = (size_t *)gv_alloc(cap * sizeof(size_t));
    b->parent = (size_t *)gv_alloc(cap * sizeof(size_t));
    if (!b->ids || !b->depth || !b->parent ||
        gdb_visited_init(&b->seen, cap * 2) != 0) {
        gv_free(b->ids); gv_free(b->depth); gv_free(b->parent);
        memset(b, 0, sizeof(*b));
        return -1;
    }
    b->cap = cap;
    return 0;
}

void gdb_bfs_free(GV_GdbBfs *b)
{
    gv_free(b->ids);
    gv_free(b->depth);
    gv_free(b->parent);
    if (b->seen.slots) gdb_visited_free(&b->seen);
    memset(b, 0, sizeof(*b));
}

/** @brief Record a newly discovered node with its depth and parent slot; 0 on success. */
static int gdb_bfs_push(GV_GdbBfs *b, uint64_t id, size_t depth, size_t parent)
{
    if (b->count >= b->cap) {
        size_t nc = b->cap * 2;
        uint64_t *v = (uint64_t *)gv_realloc(b->ids, nc * sizeof(uint64_t));
        if (v) b->ids = v;
        size_t *d = (size_t *)gv_realloc(b->depth, nc * sizeof(size_t));
        if (d) b->depth = d;
        size_t *p = (size_t *)gv_realloc(b->parent, nc * sizeof(size_t));
        if (p) b->parent = p;
        if (!v || !d || !p) return -1;
        b->cap = nc;
    }
    if (gdb_visited_insert(&b->seen, id) < 0) return -1;
    b->ids[b->count] = id;
    b->depth[b->count] = depth;
    b->parent[b->count] = parent;
    b->count++;
    return 0;
}

int gdb_bfs_run(const GV_GraphDB *g, uint64_t start, size_t max_depth, uint64_t stop_at,
                GV_GdbBfs *b)
{
    if (gdb_bfs_push(b, start, 0, 0) != 0) return 0;
    for (size_t front = 0; front < b->count; front++) {
        if (b->depth[front] >= max_depth) continue;
        NodeEntry *ne = gdb_find_node_entry(g, b->ids[front]);
        if (!ne) continue;
        for (int dir = 0; dir < 2; dir++) {
            size_t n = dir == 0 ? ne->node.out_count : ne->node.in_count;
            const GV_GraphEdgeRef *refs = dir == 0 ? ne->node.out_edges : ne->node.in_edges;
            for (size_t k = 0; k < n; k++) {
                uint64_t nbr = refs[k].neighbor_id;
                if (gdb_visited_contains(&b->seen, nbr)) continue;
                if (gdb_bfs_push(b, nbr, b->depth[front] + 1, front) != 0) return 0;
                if (nbr == stop_at) return 1;
            }
        }
    }
    return 0;
}

int graph_shortest_path_hops(const GV_GraphDB *g, uint64_t from, uint64_t to,
                             uint64_t *path_ids, size_t max_len)
{
    if (!g || !path_ids || max_len == 0) return -1;
    graph_read_lock(g);
    if (!gdb_find_node_entry(g, from) || !gdb_find_node_entry(g, to)) {
        graph_read_unlock(g);
        return -1;
    }
    if (from == to) {
        path_ids[0] = from;
        graph_read_unlock(g);
        return 1;
    }
    GV_GdbBfs bfs;
    if (gdb_bfs_init(&bfs, g->node_count + 1) != 0) {
        graph_read_unlock(g);
        return -1;
    }
    int rc = -1;
    if (gdb_bfs_run(g, from, max_len - 1, to, &bfs)) {
        size_t path_len = bfs.depth[bfs.count - 1] + 1;
        size_t out_len = path_len < max_len ? path_len : max_len;
        size_t slot = bfs.count - 1;
        for (size_t i = path_len; i-- > 0; slot = bfs.parent[slot])
            if (i < out_len) path_ids[i] = bfs.ids[slot];
        rc = (int)out_len;
    }
    gdb_bfs_free(&bfs);
    graph_read_unlock(g);
    return rc;
}
