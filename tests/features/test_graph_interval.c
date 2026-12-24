#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "features/graph_db.h"
#include "core/utils.h"
#include "../test_tmp.h"

#define NODES 60
#define EDGES 900
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); return 1; } } while (0)

typedef struct { uint64_t s, t; int knows, gone; GV_GraphInterval iv; } Edge;
static Edge g_edge[EDGES * 2 + 1];
static size_t g_count;

static uint32_t g_rng = 2463534242u;
static uint32_t rnd(void) { return gv_xorshift32(&g_rng) >> 3; }

static GV_GraphInterval any_interval(void) {
    int64_t a = (int64_t)(rnd() % 100) - 50, b = (int64_t)(rnd() % 100);
    return (GV_GraphInterval){rnd() % 4 ? a : GV_GRAPH_TIME_MIN, rnd() % 4 ? a + 1 + rnd() % 40 : GV_GRAPH_TIME_MAX,
                              rnd() % 4 ? b : GV_GRAPH_TIME_MIN, rnd() % 2 ? b + 1 + rnd() % 40 : GV_GRAPH_TIME_MAX};
}

static int same_interval(const GV_GraphInterval *a, const GV_GraphInterval *b) {
    return a->valid_from == b->valid_from && a->valid_to == b->valid_to && a->recorded_from == b->recorded_from &&
           a->recorded_to == b->recorded_to;
}

static int holds(const Edge *e, GV_GraphAsOf at, int typed) {
    return !e->gone && (!typed || e->knows) && e->iv.valid_from <= at.valid && at.valid < e->iv.valid_to &&
           e->iv.recorded_from <= at.recorded && at.recorded < e->iv.recorded_to;
}

static int id_cmp(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

/** Every answer for a few points in time equals the one read off the list. */
static int agrees(const GV_GraphDB *g) {
    GV_GraphInterval iv;
    for (size_t e = 1; e <= g_count; e++) {
        CHECK(graph_get_edge_interval(g, e, &iv) == (g_edge[e].gone ? -1 : 0));
        CHECK(g_edge[e].gone || same_interval(&iv, &g_edge[e].iv));
    }
    for (int q = 0; q < 12; q++) {
        GV_GraphAsOf at = {(int64_t)(rnd() % 160) - 60, (int64_t)(rnd() % 150)};
        int typed = q % 2, dirs = 1 + q % 3;
        for (uint64_t n = 1; n <= NODES; n++) {
            uint64_t want[EDGES * 2], got[EDGES * 2], via[EDGES * 2];
            int w = 0, k = graph_get_neighbors_as_of(g, n, dirs, typed ? "KNOWS" : NULL, at, got, via, EDGES * 2);
            for (int in = 0; in < 2; in++)
                for (size_t e = 1; e <= g_count; e++)
                    if ((dirs & (in ? GV_GRAPH_IN : GV_GRAPH_OUT)) && holds(&g_edge[e], at, typed) && (in ? g_edge[e].t : g_edge[e].s) == n)
                        want[w++] = e;
            CHECK(k == w);
            for (int i = 0; i < k; i++) CHECK(got[i] == (g_edge[via[i]].s == n ? g_edge[via[i]].t : g_edge[via[i]].s));
            qsort(want, (size_t)w, 8, id_cmp);
            qsort(via, (size_t)k, 8, id_cmp);
            CHECK(memcmp(want, via, (size_t)w * 8) == 0);
        }
        for (uint64_t n = 1; n <= 8; n++) {
            int dist[NODES + 1], total = 1;
            uint64_t got[NODES];
            for (int i = 0; i <= NODES; i++) dist[i] = -1;
            dist[n] = 0;
            for (int d = 0; d < 3; d++)
                for (size_t e = 1; e <= g_count; e++) {
                    const Edge *x = &g_edge[e];
                    if (!holds(x, at, typed)) continue;
                    if ((dirs & GV_GRAPH_OUT) && dist[x->s] == d && dist[x->t] < 0) { dist[x->t] = d + 1; total++; }
                    if ((dirs & GV_GRAPH_IN) && dist[x->t] == d && dist[x->s] < 0) { dist[x->s] = d + 1; total++; }
                }
            CHECK(graph_bfs_as_of(g, n, dirs, typed ? "KNOWS" : NULL, 3, at, got, NODES) == total && got[0] == n);
            for (int i = 1; i < total; i++) CHECK(dist[got[i]] >= dist[got[i - 1]]);
            CHECK(graph_bfs_as_of(g, n, dirs, NULL, 3, at, got, 1) == 1);
        }
    }
    return 0;
}

static int add(GV_GraphDB *g, int with_interval) {
    Edge *e = &g_edge[++g_count];
    *e = (Edge){1 + rnd() % NODES, 1 + rnd() % NODES, (int)(rnd() % 2), 0,
                {GV_GRAPH_TIME_MIN, GV_GRAPH_TIME_MAX, GV_GRAPH_TIME_MIN, GV_GRAPH_TIME_MAX}};
    CHECK(graph_add_edge(g, e->s, e->t, e->knows ? "KNOWS" : "OWNS", 1.0f) == g_count);
    if (with_interval) {
        e->iv = any_interval();
        CHECK(graph_set_edge_interval(g, g_count, &e->iv) == 0);
    }
    return 0;
}

static int test_random(void) {
    char path[512], wal[600];
    gv_test_make_temp_path(path, sizeof path, "gv_iv", ".gvg");
    snprintf(wal, sizeof wal, "%s.wal", path);
    remove(path);
    remove(wal);
    GV_GraphDB *g = graph_create(NULL);
    for (int i = 0; i < NODES; i++) CHECK(graph_add_node(g, "P") != 0);
    for (int i = 0; i < EDGES; i++) CHECK(add(g, i % 5 != 0) == 0);
    CHECK(agrees(g) == 0);
    CHECK(graph_save(g, path) == 0);
    graph_destroy(g);
    g = graph_load(path);
    CHECK(g && agrees(g) == 0);
    CHECK(graph_wal_attach(g, path) == 0 && graph_set_record_limit(g, 50) == 0);
    for (int i = 0; i < 400; i++) {
        size_t e = 1 + rnd() % g_count;
        if (i % 4 == 0) CHECK(add(g, i % 8 == 0) == 0);
        else if (i % 4 == 1) { CHECK(graph_remove_edge(g, e) == (g_edge[e].gone ? -1 : 0)); g_edge[e].gone = 1; }
        else {
            GV_GraphInterval iv = any_interval();
            CHECK(graph_set_edge_interval(g, e, &iv) == (g_edge[e].gone ? -1 : 0));
            g_edge[e].iv = iv;
        }
    }
    CHECK(agrees(g) == 0);
    size_t old = 3;
    while (g_edge[old].gone) old++;
    GV_GraphInterval closed = {0, 10, 0, 70}, open = {0, 20, 70, GV_GRAPH_TIME_MAX}, empty = {5, 5, 0, 1};
    GV_GraphWriteTxn *t = graph_write_txn_begin(g);
    CHECK(graph_write_txn_set_edge_interval(t, old, &closed) == 0);
    uint64_t id = graph_write_txn_add_edge(t, g_edge[old].s, g_edge[old].t, "KNOWS", 1.0f);
    CHECK(id == g_count + 1 && graph_write_txn_set_edge_interval(t, id, &open) == 0);
    CHECK(graph_write_txn_set_edge_interval(t, id, &empty) == -1 && graph_write_txn_set_edge_interval(t, id + 1, &open) == -1);
    CHECK(graph_write_txn_commit(t) == 0);
    g_edge[old].iv = closed;
    g_edge[++g_count] = (Edge){g_edge[old].s, g_edge[old].t, 1, 0, open};
    CHECK(agrees(g) == 0);
    CHECK(graph_set_edge_interval(g, old, &empty) == -1 && graph_set_edge_interval(g, 0, &open) == -1 &&
          graph_set_edge_interval(g, g_count + 5, &open) == -1 && graph_set_edge_interval(NULL, old, &open) == -1);
    t = graph_write_txn_begin(g);
    CHECK(graph_write_txn_set_edge_interval(t, old, &open) == 0);
    graph_write_txn_abort(t);
    graph_destroy(g);
    g = graph_load(path);
    CHECK(g && agrees(g) == 0);
    uint64_t x[4];
    GV_GraphAsOf at = {0, 0};
    CHECK(graph_get_neighbors_as_of(g, 9999, GV_GRAPH_OUT, NULL, at, x, NULL, 4) == -1);
    CHECK(graph_bfs_as_of(g, 9999, GV_GRAPH_OUT, NULL, 2, at, x, 4) == -1);
    CHECK(graph_get_neighbors_as_of(g, 1, GV_GRAPH_OUT, "none", at, x, NULL, 4) == 0);
    graph_destroy(g);
    remove(path);
    remove(wal);
    return 0;
}

/** Edges with no end hold at every time up to GV_GRAPH_TIME_MAX. */
static int test_no_end(void) {
    GV_GraphDB *g = graph_create(NULL);
    uint64_t a = graph_add_node(g, "N"), b = graph_add_node(g, "N"), c = graph_add_node(g, "N"), out[4];
    uint64_t e = graph_add_edge(g, a, b, "E", 1.0f), f = graph_add_edge(g, b, c, "E", 1.0f);
    GV_GraphInterval open = {5, GV_GRAPH_TIME_MAX, 5, GV_GRAPH_TIME_MAX};
    int64_t at[] = {5, 100, GV_GRAPH_TIME_MAX - 1, GV_GRAPH_TIME_MAX};
    int bad = !e || graph_set_edge_interval(g, f, &open) != 0;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            GV_GraphAsOf t = {at[i], at[j]};
            bad |= graph_get_neighbors_as_of(g, a, 3, NULL, t, out, NULL, 4) != 1 || out[0] != b;
            bad |= graph_get_neighbors_as_of(g, b, 1, NULL, t, out, NULL, 4) != 1 || out[0] != c;
            bad |= graph_bfs_as_of(g, a, 3, NULL, 5, t, out, 4) < 2;
        }
    graph_destroy(g);
    return bad;
}

/** A transaction refuses an interval for an edge that is gone, or that it removed itself. */
static int test_txn_interval(void) {
    GV_GraphDB *g = graph_create(NULL);
    uint64_t a = graph_add_node(g, "N"), b = graph_add_node(g, "N"), c = graph_add_node(g, "N");
    uint64_t e = graph_add_edge(g, a, b, "E", 1.0f), f = graph_add_edge(g, a, b, "E", 1.0f), h = graph_add_edge(g, a, c, "E", 1.0f);
    GV_GraphInterval iv = {1, 2, 1, 2}, got;
    int bad = graph_remove_edge(g, e) != 0;
    GV_GraphWriteTxn *t = graph_write_txn_begin(g);
    bad |= graph_write_txn_set_edge_interval(t, e, &iv) != -1;
    bad |= graph_write_txn_remove_edge(t, f) != 0 || graph_write_txn_set_edge_interval(t, f, &iv) != -1;
    bad |= graph_write_txn_remove_node(t, c) != 0 || graph_write_txn_set_edge_interval(t, h, &iv) != -1;
    uint64_t n = graph_write_txn_add_edge(t, a, b, "E", 1.0f);
    bad |= !n || graph_write_txn_set_edge_interval(t, n, &iv) != 0 || graph_write_txn_set_edge_interval(t, n + 1, &iv) != -1;
    bad |= graph_write_txn_commit(t) != 0;
    bad |= graph_get_edge_interval(g, n, &got) != 0 || !same_interval(&got, &iv);
    graph_destroy(g);
    return bad;
}

int main(void) {
    int bad = test_random();
    printf("random %s\n", bad ? "FAILED" : "ok");
    int end = test_no_end(), txn = test_txn_interval();
    printf("no end %s, transaction %s\n", end ? "FAILED" : "ok", txn ? "FAILED" : "ok");
    bad |= end | txn;
    return bad;
}
