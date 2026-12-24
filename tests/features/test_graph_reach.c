/**
 * @file test_graph_reach.c
 * @brief Traversals and shortest paths against a plain edge list, over built, mapped, partly loaded and edited graphs.
 */
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "features/graph_algos.h"
#include "features/graph_db.h"
#include "features/graph_db_internal.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg)                                               \
    do {                                                                \
        if (!(cond)) {                                                  \
            fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__);     \
            return -1;                                                  \
        }                                                               \
    } while (0)

#define MAX_NODES 700
#define MAX_EDGES 9000

static const char *const LABELS[] = {"A", "B", "C"};

typedef struct {
    uint64_t id, src, dst;
    float w;
    int label;
} RefEdge;

/** The expected graph: node ids and live edges. */
typedef struct {
    uint64_t ids[MAX_NODES];
    int n;
    RefEdge e[MAX_EDGES];
    int m;
} Ref;

static uint64_t g_rng = 7;

static uint32_t rnd(uint32_t n) {
    return (uint32_t)((gv_test_xorshift64(&g_rng) >> 16) % n);
}

static int ref_pos(const Ref *r, uint64_t id) {
    for (int i = 0; i < r->n; i++)
        if (r->ids[i] == id) return i;
    return -1;
}

static int add_edge(GV_GraphDB *g, Ref *r, uint64_t s, uint64_t d, int label, float w) {
    uint64_t id = graph_add_edge(g, s, d, LABELS[label], w);
    if (id == 0 || r->m == MAX_EDGES) return -1;
    r->e[r->m++] = (RefEdge){id, s, d, w, label};
    return 0;
}

/** @brief Skewed random graph with self loops and parallel edges; ids are packed or, with @p spread, far apart. */
static GV_GraphDB *build(Ref *r, int n, int m, uint64_t spread) {
    GV_GraphDB *g = graph_create(NULL);
    r->n = n;
    r->m = 0;
    for (int i = 0; g && i < n; i++) {
        r->ids[i] = (uint64_t)(i + 1) * spread;
        if (graph_add_node_with_id(g, r->ids[i], "N") == 0) return NULL;
    }
    for (int i = 0; g && i < m; i++) {
        uint32_t hub = rnd(4) == 0 ? rnd(n < 3 ? (uint32_t)n : 3) : rnd((uint32_t)n);
        if (add_edge(g, r, r->ids[hub], r->ids[rnd((uint32_t)n)], (int)rnd(3), (float)rnd(20) * 0.25f - 0.5f) != 0) return NULL;
    }
    return g;
}

/** @brief Distances from node @p s by relaxation until nothing changes; hops ignore direction, costs follow it. */
static void ref_dist(const Ref *r, int s, int hops, double *d) {
    static int src[MAX_EDGES], dst[MAX_EDGES];
    for (int i = 0; i < r->m; i++) {
        src[i] = ref_pos(r, r->e[i].src);
        dst[i] = ref_pos(r, r->e[i].dst);
    }
    for (int i = 0; i < r->n; i++) d[i] = INFINITY;
    d[s] = 0;
    for (int changed = 1; changed;) {
        changed = 0;
        for (int i = 0; i < r->m; i++) {
            double w = hops ? 1.0 : r->e[i].w < 0 ? 0.0 : (double)r->e[i].w;
            if (d[src[i]] + w < d[dst[i]]) { d[dst[i]] = d[src[i]] + w; changed = 1; }
            if (hops && d[dst[i]] + w < d[src[i]]) { d[src[i]] = d[dst[i]] + w; changed = 1; }
        }
    }
}

static int linked(const Ref *r, uint64_t a, uint64_t b) {
    for (int i = 0; i < r->m; i++)
        if ((r->e[i].src == a && r->e[i].dst == b) || (r->e[i].src == b && r->e[i].dst == a)) return 1;
    return 0;
}

static const RefEdge *ref_edge(const Ref *r, uint64_t id) {
    for (int i = 0; i < r->m; i++)
        if (r->e[i].id == id) return &r->e[i];
    return NULL;
}

/** @brief The admissible estimate 0 forces the one-sided search. */
static double no_estimate(uint64_t node, uint64_t goal, void *user) {
    (void)node; (void)goal; (void)user;
    return 0.0;
}

static int check_bfs(const GV_GraphDB *g, const Ref *r, int s, const double *hops) {
    uint64_t out[MAX_NODES + 8];
    for (size_t depth = 0; depth < 5; depth++) {
        int want = 0, seen[MAX_NODES] = {0};
        for (int i = 0; i < r->n; i++) want += hops[i] <= (double)depth;
        int n = graph_bfs(g, r->ids[s], depth, out, MAX_NODES);
        ASSERT(n == want && out[0] == r->ids[s], "bfs reaches exactly the nodes within depth");
        for (int i = 0; i < n; i++) {
            int p = ref_pos(r, out[i]);
            ASSERT(p >= 0 && !seen[p] && hops[p] <= (double)depth, "bfs reports a reachable node once");
            ASSERT(i == 0 || hops[ref_pos(r, out[i - 1])] <= hops[p], "bfs goes level by level");
            seen[p] = 1;
        }
        for (int cap = 0; cap <= want + 1; cap = cap * 2 + 1) {
            uint64_t part[MAX_NODES + 8];
            memset(part, 0xee, sizeof(part));
            int k = graph_bfs(g, r->ids[s], depth, part, (size_t)cap);
            ASSERT(k == (cap < want ? cap : want), "bfs stops at the capacity");
            ASSERT(memcmp(part, out, (size_t)k * 8) == 0 && part[k] == 0xeeeeeeeeeeeeeeeeULL, "a capped bfs is a prefix");
        }
    }
    return 0;
}

static int check_paths(const GV_GraphDB *g, const Ref *r, int s, int t, const double *hops, const double *cost) {
    uint64_t p[MAX_NODES];
    int n = graph_shortest_path_hops(g, r->ids[s], r->ids[t], p, MAX_NODES);
    ASSERT(n == (hops[t] < INFINITY ? (int)hops[t] + 1 : -1), "hop count is minimal");
    for (int i = 0; i + 1 < n; i++) ASSERT(linked(r, p[i], p[i + 1]), "path follows edges");
    ASSERT(n < 0 || (p[0] == r->ids[s] && p[n - 1] == r->ids[t]), "path joins its ends");
    if (n > 1) {
        ASSERT(graph_shortest_path_hops(g, r->ids[s], r->ids[t], p, (size_t)n) == n, "a path of exactly max_len");
        ASSERT(graph_shortest_path_hops(g, r->ids[s], r->ids[t], p, (size_t)n - 1) == -1, "a longer path is refused");
    }
    for (int mode = 0; mode < 2; mode++) {
        GV_GraphPath w;
        int rc = mode ? graph_astar(g, r->ids[s], r->ids[t], no_estimate, NULL, &w)
                      : graph_shortest_path(g, r->ids[s], r->ids[t], &w);
        ASSERT(rc == (cost[t] < INFINITY ? 0 : -1), "cheapest path exists when reachable");
        if (rc != 0) continue;
        double sum = 0;
        for (size_t i = 0; i < w.length; i++) {
            const RefEdge *e = ref_edge(r, w.edge_ids[i]);
            ASSERT(e && e->src == w.node_ids[i] && e->dst == w.node_ids[i + 1], "cheapest path follows out edges");
            sum += e->w < 0 ? 0.0 : (double)e->w;
        }
        ASSERT(w.node_ids[0] == r->ids[s] && w.node_ids[w.length] == r->ids[t], "cheapest path joins its ends");
        ASSERT(sum == cost[t] && fabs((double)w.total_weight - cost[t]) < 1e-4, "cost is minimal");
        graph_free_path(&w);
    }
    return 0;
}

static int id_cmp(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static int check_typed(const GV_GraphDB *g, const Ref *r, int s) {
    for (int l = 0; l < 4; l++) {
        uint64_t want[MAX_EDGES], got[MAX_EDGES];
        int n = 0;
        for (int i = 0; i < r->m; i++)
            if (r->e[i].src == r->ids[s] && (l == 3 || r->e[i].label == l)) want[n++] = r->e[i].dst;
        ASSERT(graph_get_out_neighbors_typed(g, r->ids[s], l == 3 ? NULL : LABELS[l], got, MAX_EDGES) == n, "typed degree");
        qsort(want, (size_t)n, 8, id_cmp);
        qsort(got, (size_t)n, 8, id_cmp);
        ASSERT(n == 0 || memcmp(want, got, (size_t)n * 8) == 0, "typed neighbours");
    }
    uint64_t none[1];
    ASSERT(graph_get_out_neighbors_typed(g, r->ids[s], "never used", none, 1) == 0, "unknown label");
    return 0;
}

static int check_all(const GV_GraphDB *g, const Ref *r) {
    double hops[MAX_NODES], cost[MAX_NODES];
    for (int q = 0; q < 6; q++) {
        int s = q < 2 && q < r->n ? q : (int)rnd((uint32_t)r->n);
        ref_dist(r, s, 1, hops);
        ref_dist(r, s, 0, cost);
        if (check_bfs(g, r, s, hops) != 0 || check_typed(g, r, s) != 0) return -1;
        for (int k = 0; k < 12; k++)
            if (check_paths(g, r, s, k == 0 ? s : (int)rnd((uint32_t)r->n), hops, cost) != 0) return -1;
        GV_GraphNodeScores all;
        ASSERT(graph_single_source_shortest_path(g, r->ids[s], 1, 1, &all) == 0, "single source distances");
        for (size_t i = 0; i < all.count; i++) {
            double want = cost[ref_pos(r, all.node_ids[i])];
            ASSERT(want == all.scores[i], "single source distance");
        }
        graph_node_scores_free(&all);
    }
    return 0;
}

/** @brief Random inserts, removals and relabels applied to the graph and to the expected edge list. */
static int edit(GV_GraphDB *g, Ref *r) {
    for (int i = 0; i < 120; i++) {
        int k = (int)rnd((uint32_t)r->m);
        switch (rnd(4)) {
        case 0:
            ASSERT(graph_remove_edge(g, r->e[k].id) == 0, "remove edge");
            r->e[k] = r->e[--r->m];
            break;
        case 1: {
            int l = (r->e[k].label + 1) % 3;
            ASSERT(graph_edge_add_label(g, r->e[k].id, LABELS[l]) == 0 &&
                   graph_edge_remove_label(g, r->e[k].id, LABELS[r->e[k].label]) == 0, "replace the primary label");
            r->e[k].label = l;
            break;
        }
        default:
            ASSERT(add_edge(g, r, r->ids[rnd(3)], r->ids[rnd((uint32_t)r->n)], (int)rnd(3), (float)rnd(9)) == 0, "add edge");
        }
    }
    uint64_t gone = r->ids[r->n - 1];
    ASSERT(graph_remove_node(g, gone) == 0, "remove node");
    r->n--;
    for (int i = 0; i < r->m;)
        if (r->e[i].src == gone || r->e[i].dst == gone) r->e[i] = r->e[--r->m];
        else i++;
    return 0;
}

static int test_reference(void) {
    static const struct { int n, m; uint64_t spread; } shapes[] = {
        {1, 0, 1}, {2, 1, 1}, {40, 30, 1}, {200, 500, 1}, {600, 5000, 1}, {600, 1500, 1000003}};
    static Ref r;
    char path[512], wal[600];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_reach", ".gvg") == 0, "temp path");
    snprintf(wal, sizeof(wal), "%s.wal", path);
    for (size_t k = 0; k < sizeof(shapes) / sizeof(shapes[0]); k++) {
        GV_GraphDB *g = build(&r, shapes[k].n, shapes[k].m, shapes[k].spread);
        ASSERT(g && check_all(g, &r) == 0, "built graph");
        ASSERT(graph_save(g, path) == 0, "save");
        graph_destroy(g);
        g = graph_load(path);
        ASSERT(g && check_all(g, &r) == 0, "freshly mapped graph");
        for (int i = 0; i < r.n; i += 3) ASSERT(graph_get_node(g, r.ids[i]) != NULL, "load a node");
        for (int i = 0; i < r.m; i += 5) ASSERT(graph_get_edge(g, r.e[i].id)->weight == r.e[i].w, "load an edge");
        ASSERT(check_all(g, &r) == 0, "partly loaded graph");
        for (int round = 0; r.m > 100 && round < 3; round++) {
            ASSERT(edit(g, &r) == 0 && check_all(g, &r) == 0, "edited graph");
            ASSERT(graph_save(g, path) == 0, "save the edits");
            if (round == 1) continue;
            graph_destroy(g);
            g = graph_load(path);
            ASSERT(g && check_all(g, &r) == 0, "reopened edits");
        }
        graph_destroy(g);
        remove(path);
        remove(wal);
    }
    return 0;
}

static int test_dangling_and_missing(void) {
    GV_GraphDBConfig cfg;
    graph_config_init(&cfg);
    cfg.enforce_referential_integrity = 0;
    GV_GraphDB *g = graph_create(&cfg);
    uint64_t a = graph_add_node(g, "N"), b = graph_add_node(g, "N"), out[8];
    ASSERT(graph_add_edge(g, a, 900, "L", 1.0f) && graph_add_edge(g, a, 0, "L", 1.0f) && graph_add_edge(g, 900, b, "L", 1.0f),
           "edges to ids without a node");
    ASSERT(graph_bfs(g, a, 3, out, 8) == 3, "an id without a node is reached but not expanded");
    ASSERT(graph_shortest_path_hops(g, a, b, out, 8) == -1, "no path through a missing node");
    GV_GraphPath p;
    ASSERT(graph_shortest_path(g, a, b, &p) == -1, "no cheapest path through a missing node");
    ASSERT(graph_bfs(g, 555, 1, out, 8) == -1 && graph_shortest_path_hops(g, a, 555, out, 8) == -1 &&
           graph_shortest_path(g, 555, a, &p) == -1, "missing ends are refused");
    ASSERT(graph_bfs(g, a, 1, NULL, 8) == -1 && graph_shortest_path_hops(g, a, b, out, 0) == -1, "bad arguments");
    graph_destroy(g);
    return 0;
}

static int test_seen(void) {
    static const uint64_t limits[] = {0, 1, 100, 5000, 1u << 20, UINT64_MAX};
    for (size_t l = 0; l < sizeof(limits) / sizeof(limits[0]); l++) {
        static uint8_t have[8192];
        GV_GdbSeen s;
        memset(have, 0, sizeof(have));
        ASSERT(gdb_seen_init(&s, limits[l], l) == 0, "init");
        for (int i = 0; i < 20000; i++) {
            uint32_t v = rnd(8192);
            uint64_t id = v < 4096 ? v : (uint64_t)v << 40;
            ASSERT(gdb_seen_has(&s, id) == have[v] && gdb_seen_add(&s, id) == !have[v] && gdb_seen_has(&s, id), "set semantics");
            have[v] = 1;
        }
        gdb_seen_free(&s);
    }
    return 0;
}

typedef struct {
    GV_GraphDB *g;
    int seed, failed;
} Reader;

static void *reader_main(void *arg) {
    Reader *r = arg;
    uint64_t out[MAX_NODES];
    for (int i = 0; i < 150; i++) {
        uint64_t s = (uint64_t)((i * 7 + r->seed * 31) % 300) + 1, t = (uint64_t)((i * 13 + 5) % 300) + 1;
        GV_GraphPath p;
        if (graph_bfs(r->g, s, 2, out, MAX_NODES) < 1 || graph_get_out_neighbors_typed(r->g, s, "A", out, MAX_NODES) < 0 ||
            graph_shortest_path_hops(r->g, s, t, out, MAX_NODES) == 0)
            r->failed = 1;
        if (graph_shortest_path(r->g, s, t, &p) == 0) graph_free_path(&p);
        if (!graph_get_node(r->g, t)) r->failed = 1;
    }
    return NULL;
}

static int test_concurrent(void) {
    static Ref r;
    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_reachc", ".gvg") == 0, "temp path");
    GV_GraphDB *g = build(&r, 300, 1500, 1);
    ASSERT(g && graph_save(g, path) == 0, "save");
    graph_destroy(g);
    g = graph_load(path);
    ASSERT(g, "load");
    pthread_t th[4];
    Reader rd[4];
    for (int t = 0; t < 4; t++) {
        rd[t] = (Reader){g, t, 0};
        ASSERT(pthread_create(&th[t], NULL, reader_main, &rd[t]) == 0, "thread");
    }
    int bad = 0;
    for (int i = 0; i < 300; i++) {
        char label[16];
        snprintf(label, sizeof(label), "new-%d", i % 40);
        uint64_t e = graph_add_edge(g, r.ids[i % 5], r.ids[i], label, 1.0f);
        bad |= e == 0 || (i % 3 == 0 && graph_remove_edge(g, e) != 0);
    }
    for (int t = 0; t < 4; t++) {
        pthread_join(th[t], NULL);
        bad |= rd[t].failed;
    }
    ASSERT(!bad, "readers and a writer share a mapped graph");
    graph_destroy(g);
    remove(path);
    snprintf(path + strlen(path), 5, ".wal");
    remove(path);
    return 0;
}

typedef struct { double left[64]; } Estimate;

static double uneven_estimate(uint64_t node, uint64_t goal, void *user) {
    (void)goal;
    return ((const Estimate *)user)->left[node];
}

/** An estimate that never exceeds the real distance, but jumps from node to node, still gives a cheapest path. */
static int test_uneven_estimate(void) {
    uint32_t x = 7;
    for (int round = 0; round < 300; round++) {
        GV_GraphDB *g = graph_create(NULL);
        enum { K = 14 };
        for (int i = 0; i < K; i++) graph_add_node(g, "N");
        for (int i = 0; i < 40; i++) {
            x = x * 1103515245u + 12345u;
            if (!graph_add_edge(g, 1 + (x >> 6) % K, 1 + (x >> 12) % K, "E", 1.0f + (float)((x >> 18) % 9))) return -1;
        }
        Estimate est = {{0}};
        for (uint64_t s = 1; s <= K; s++) {
            GV_GraphPath p;
            if (graph_astar(g, s, K, NULL, NULL, &p) != 0) continue;
            x = x * 1103515245u + 12345u;
            est.left[s] = (x >> 9) & 1 ? p.total_weight : 0.0;
            graph_free_path(&p);
        }
        for (uint64_t s = 1; s <= K; s++) {
            GV_GraphPath p, q;
            int a = graph_astar(g, s, K, NULL, NULL, &p), b = graph_astar(g, s, K, uneven_estimate, &est, &q);
            if (a != b || (a == 0 && p.total_weight != q.total_weight)) return -1;
            if (a == 0) { graph_free_path(&p); graph_free_path(&q); }
        }
        graph_destroy(g);
    }
    return 0;
}

/** A node that is created after edges to and from it lists them, so searches from either side agree. */
static int test_late_nodes(void) {
    for (unsigned seed = 1; seed <= 40; seed++) {
        GV_GraphDBConfig cfg;
        graph_config_init(&cfg);
        cfg.enforce_referential_integrity = 0;
        GV_GraphDB *late = graph_create(&cfg), *early = graph_create(&cfg);
        enum { K = 60 };
        uint32_t x = seed * 2654435761u;
        for (uint64_t i = 1; i <= K; i++) {
            ASSERT(graph_add_node_with_id(early, i, "N") != 0, "node");
            ASSERT(i % 3 == 0 || graph_add_node_with_id(late, i, "N") != 0, "node");
        }
        for (int e = 0; e < 90; e++) {
            x = x * 1103515245u + 12345u;
            uint64_t s = 1 + (x >> 8) % K, t = 1 + (x >> 18) % K;
            ASSERT(graph_add_edge(early, s, t, "E", 1.0f) == graph_add_edge(late, s, t, "E", 1.0f), "edge");
        }
        for (uint64_t i = 3; i <= K; i += 3) ASSERT(graph_add_node_with_id(late, i, "N") != 0, "late node");
        for (uint64_t s = 1; s <= K; s++) {
            ASSERT(graph_in_degree(early, s) == graph_in_degree(late, s) && graph_out_degree(early, s) == graph_out_degree(late, s), "degrees");
            for (uint64_t t = 1; t <= K; t++) {
                uint64_t p[K + 1], q[K + 1];
                int n = graph_shortest_path_hops(early, s, t, p, K + 1), m = graph_shortest_path_hops(late, s, t, q, K + 1);
                ASSERT(n == m, "path length");
                for (int i = 1; i < m; i++) {
                    uint64_t out[K * 2];
                    int c = graph_get_neighbors(late, q[i - 1], out, K * 2), hit = 0;
                    for (int j = 0; j < c; j++) hit |= out[j] == q[i];
                    ASSERT(hit, "every step of the path is an edge");
                }
            }
        }
        graph_destroy(late);
        graph_destroy(early);
    }
    return 0;
}

int main(void) {
    static const struct { const char *name; int (*fn)(void); } tests[] = {
        {"test_reference", test_reference},
        {"test_dangling_and_missing", test_dangling_and_missing},
        {"test_uneven_estimate", test_uneven_estimate},
        {"test_late_nodes", test_late_nodes},
        {"test_seen", test_seen},
        {"test_concurrent", test_concurrent},
    };
    size_t passed = 0, n = sizeof(tests) / sizeof(tests[0]);
    for (size_t i = 0; i < n; i++) {
        int rc = tests[i].fn();
        printf("%s %s\n", rc == 0 ? "OK  " : "FAIL", tests[i].name);
        passed += rc == 0;
    }
    printf("%zu/%zu tests passed\n", passed, n);
    return passed == n ? 0 : 1;
}
