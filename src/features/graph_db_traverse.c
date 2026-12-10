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

    size_t queue_cap = g->node_count > 64 ? g->node_count : 64;
    uint64_t *q_ids = (uint64_t *)gv_alloc(queue_cap * sizeof(uint64_t));
    size_t *q_depths = (size_t *)gv_alloc(queue_cap * sizeof(size_t));
    if (!q_ids || !q_depths) {
        gv_free(q_ids);
        gv_free(q_depths);
        graph_read_unlock(g);
        return -1;
    }

    VisitedSet visited;
    if (gdb_visited_init(&visited, queue_cap * 2) != 0) {
        gv_free(q_ids);
        gv_free(q_depths);
        graph_read_unlock(g);
        return -1;
    }

    size_t q_head = 0, q_tail = 0;
    int result_count = 0;

    q_ids[q_tail] = start;
    q_depths[q_tail] = 0;
    q_tail++;
    gdb_visited_insert(&visited, start);

    while (q_head < q_tail) {
        uint64_t cur_id = q_ids[q_head];
        size_t cur_depth = q_depths[q_head];
        q_head++;

        if ((size_t)result_count < max_count) {
            out_ids[result_count] = cur_id;
        }
        result_count++;

        if (cur_depth < max_depth) {
            NodeEntry *ne = gdb_find_node_entry(g, cur_id);
            if (ne) {
                for (size_t i = 0; i < ne->node.out_count; i++) {
                    uint64_t nid = ne->node.out_edges[i].neighbor_id;
                    if (gdb_visited_insert(&visited, nid) == 1) {
                        if (q_tail >= queue_cap) {
                            size_t new_cap = queue_cap * 2;
                            uint64_t *nqi = (uint64_t *)gv_realloc(
                                q_ids, new_cap * sizeof(uint64_t));
                            size_t *nqd = (size_t *)gv_realloc(
                                q_depths, new_cap * sizeof(size_t));
                            if (!nqi || !nqd) {
                                gv_free(nqi ? nqi : q_ids);
                                gv_free(nqd ? nqd : q_depths);
                                /* Null both so bfs_done's cleanup can't free the
                                 * same (already-freed) blocks again - the prior
                                 * `q_ids = nqi` left a freed pointer live. */
                                q_ids = NULL;
                                q_depths = NULL;
                                goto bfs_done;
                            }
                            q_ids = nqi;
                            q_depths = nqd;
                            queue_cap = new_cap;
                        }
                        q_ids[q_tail] = nid;
                        q_depths[q_tail] = cur_depth + 1;
                        q_tail++;
                    }
                }
                /* Incoming neighbors (treat as undirected for BFS) */
                for (size_t i = 0; i < ne->node.in_count; i++) {
                    uint64_t nid = ne->node.in_edges[i].neighbor_id;
                    if (gdb_visited_insert(&visited, nid) == 1) {
                        if (q_tail >= queue_cap) {
                            size_t new_cap = queue_cap * 2;
                            uint64_t *nqi = (uint64_t *)gv_realloc(
                                q_ids, new_cap * sizeof(uint64_t));
                            size_t *nqd = (size_t *)gv_realloc(
                                q_depths, new_cap * sizeof(size_t));
                            if (!nqi || !nqd) {
                                gv_free(nqi ? nqi : q_ids);
                                gv_free(nqd ? nqd : q_depths);
                                /* Null both so bfs_done's cleanup can't free the
                                 * same (already-freed) blocks again - the prior
                                 * `q_ids = nqi` left a freed pointer live. */
                                q_ids = NULL;
                                q_depths = NULL;
                                goto bfs_done;
                            }
                            q_ids = nqi;
                            q_depths = nqd;
                            queue_cap = new_cap;
                        }
                        q_ids[q_tail] = nid;
                        q_depths[q_tail] = cur_depth + 1;
                        q_tail++;
                    }
                }
            }
        }
    }

bfs_done:
    gdb_visited_free(&visited);
    gv_free(q_ids);
    gv_free(q_depths);
    graph_read_unlock(g);

    return (result_count > (int)max_count) ? (int)max_count : result_count;
}

static void dfs_recurse(const GV_GraphDB *g, uint64_t node_id,
                        size_t depth, size_t max_depth,
                        VisitedSet *visited,
                        uint64_t *out_ids, size_t max_count, int *count)
{
    if ((size_t)*count < max_count) {
        out_ids[*count] = node_id;
    }
    (*count)++;

    if (depth >= max_depth) return;

    NodeEntry *ne = gdb_find_node_entry(g, node_id);
    if (!ne) return;

    for (size_t i = 0; i < ne->node.out_count; i++) {
        uint64_t nid = ne->node.out_edges[i].neighbor_id;
        if (gdb_visited_insert(visited, nid) == 1) {
            dfs_recurse(g, nid, depth + 1, max_depth,
                        visited, out_ids, max_count, count);
        }
    }
    for (size_t i = 0; i < ne->node.in_count; i++) {
        uint64_t nid = ne->node.in_edges[i].neighbor_id;
        if (gdb_visited_insert(visited, nid) == 1) {
            dfs_recurse(g, nid, depth + 1, max_depth,
                        visited, out_ids, max_count, count);
        }
    }
}

int graph_dfs(const GV_GraphDB *g, uint64_t start, size_t max_depth,
                 uint64_t *out_ids, size_t max_count)
{
    if (!g || !out_ids) return -1;

    graph_read_lock(g);

    if (!gdb_find_node_entry(g, start)) {
        graph_read_unlock(g);
        return -1;
    }

    size_t vis_cap = g->node_count > 16 ? g->node_count * 2 : 32;
    VisitedSet visited;
    if (gdb_visited_init(&visited, vis_cap) != 0) {
        graph_read_unlock(g);
        return -1;
    }

    gdb_visited_insert(&visited, start);
    int count = 0;
    dfs_recurse(g, start, 0, max_depth, &visited, out_ids, max_count, &count);

    gdb_visited_free(&visited);
    graph_read_unlock(g);

    return (count > (int)max_count) ? (int)max_count : count;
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

static void all_paths_dfs(const GV_GraphDB *g,
                          uint64_t cur, uint64_t to,
                          size_t depth, size_t max_depth,
                          uint64_t *node_stack, uint64_t *edge_stack,
                          GV_GraphPath *paths, size_t max_paths,
                          int *path_count)
{
    if (cur == to) {
        if ((size_t)*path_count < max_paths) {
            build_path(g, node_stack, edge_stack, depth, &paths[*path_count]);
        }
        (*path_count)++;
        return;
    }

    if (depth >= max_depth) return;
    if ((size_t)*path_count >= max_paths) return;

    NodeEntry *ne = gdb_find_node_entry(g, cur);
    if (!ne) return;

    for (size_t i = 0; i < ne->node.out_count; i++) {
        uint64_t nid = ne->node.out_edges[i].neighbor_id;
        uint64_t eid = ne->node.out_edges[i].edge_id;

        if (is_on_path(node_stack, depth, nid)) continue;

        node_stack[depth + 1] = nid;
        edge_stack[depth] = eid;

        all_paths_dfs(g, nid, to, depth + 1, max_depth,
                      node_stack, edge_stack,
                      paths, max_paths, path_count);

        if ((size_t)*path_count >= max_paths) return;
    }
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

    uint64_t *node_stack = (uint64_t *)gv_alloc((max_depth + 2) * sizeof(uint64_t));
    uint64_t *edge_stack = (uint64_t *)gv_alloc((max_depth + 1) * sizeof(uint64_t));
    if (!node_stack || !edge_stack) {
        gv_free(node_stack);
        gv_free(edge_stack);
        graph_read_unlock(g);
        return -1;
    }

    node_stack[0] = from;
    int path_count = 0;

    all_paths_dfs(g, from, to, 0, max_depth,
                  node_stack, edge_stack,
                  paths, max_paths, &path_count);

    gv_free(node_stack);
    gv_free(edge_stack);
    graph_read_unlock(g);

    return (path_count > (int)max_paths) ? (int)max_paths : path_count;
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

/** @brief PageRank of one node, read from graph_pagerank_all. */
float graph_pagerank(const GV_GraphDB *g, uint64_t node_id,
                        size_t iterations, float damping)
{
    if (!g || iterations == 0) return 0.0f;
    GV_GraphNodeScores all;
    if (graph_pagerank_all(g, iterations, damping, &all) != 0) return 0.0f;
    float result = 0.0f;
    for (size_t i = 0; i < all.count; i++) {
        if (all.node_ids[i] == node_id) { result = (float)all.scores[i]; break; }
    }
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

    size_t edge_count_among = 0;
    for (size_t i = 0; i < k; i++) {
        NodeEntry *nne = gdb_find_node_entry(g, neighbors[i]);
        if (!nne) continue;

        for (size_t e = 0; e < nne->node.out_count; e++) {
            uint64_t tgt = nne->node.out_edges[e].neighbor_id;
            if (tgt != node_id && gdb_visited_contains(&nbr_set, tgt)) {
                edge_count_among++;
            }
        }
        for (size_t e = 0; e < nne->node.in_count; e++) {
            uint64_t src = nne->node.in_edges[e].neighbor_id;
            if (src != node_id && gdb_visited_contains(&nbr_set, src)) {
                edge_count_among++;
            }
        }
    }

    /* Each undirected edge is counted twice (once from each endpoint) */
    edge_count_among /= 2;

    /* Possible edges = k*(k-1)/2 for undirected */
    size_t possible = k * (k - 1) / 2;
    float cc = (possible > 0) ? (float)edge_count_among / (float)possible : 0.0f;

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
    if (gdb_bfs_run(g, from, max_len, to, &bfs)) {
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
