#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "features/graph_db.h"
#include "features/graph_algos.h"

#if defined(__CPROVER__) || defined(__CPROVER)
uint64_t nondet_u64(void);
double   nondet_double(void);
#  define ASSUME(c) __CPROVER_assume(c)
#else
static uint64_t g_seed = 0x9E3779B97F4A7C15ULL;
static uint64_t nondet_u64(void) {
    g_seed ^= g_seed << 13; g_seed ^= g_seed >> 7; g_seed ^= g_seed << 17;
    return g_seed;
}
static double nondet_double(void) { return (double)(nondet_u64() % 100); }
#  define ASSUME(c) do { if (!(c)) return 0; } while (0)
#endif

#define NODES 3
#define MAXE  4

int main(void) {
    GV_GraphDBConfig cfg;
    graph_config_init(&cfg);
    GV_GraphDB *g = graph_create(&cfg);
    if (!g) return 0;

    uint64_t n[NODES];
    for (unsigned i = 0; i < NODES; i++) {
        n[i] = graph_add_node(g, "n");
        if (n[i] == 0) { graph_destroy(g); return 0; }
    }

    unsigned a = (unsigned)(nondet_u64() % NODES);
    unsigned b = (unsigned)(nondet_u64() % NODES);
    ASSUME(a != b);

    uint64_t e = graph_add_edge(g, n[a], n[b], "rel", 1.0f);
    if (e != 0) {
        uint64_t outs[MAXE], ins[MAXE];
        int no = graph_get_edges_out(g, n[a], outs, MAXE);
        int ni = graph_get_edges_in(g, n[b], ins, MAXE);

        int found_out = 0, found_in = 0;
        for (int i = 0; i < no; i++) if (outs[i] == e) found_out = 1;
        for (int i = 0; i < ni; i++) if (ins[i] == e) found_in = 1;
        assert(found_out);
        assert(found_in);

        if (graph_remove_edge(g, e) == 0) {
            no = graph_get_edges_out(g, n[a], outs, MAXE);
            ni = graph_get_edges_in(g, n[b], ins, MAXE);
            for (int i = 0; i < no; i++) assert(outs[i] != e);
            for (int i = 0; i < ni; i++) assert(ins[i] != e);
        }
    }

    (void)graph_add_edge(g, n[0], n[1], "rel", 1.0f);
    (void)graph_add_edge(g, n[1], n[2], "rel", 1.0f);

    GV_GraphNodeScores sc;
    memset(&sc, 0, sizeof(sc));
    if (graph_single_source_shortest_path(g, n[0], 0, 1, &sc) == 0) {
        for (size_t i = 0; i < sc.count; i++) {
            double dv = sc.scores[i];
            assert(!(dv < 0.0));
            assert(dv == dv || isinf(dv));
            if (sc.node_ids[i] == n[0]) assert(dv == 0.0);
            if (sc.node_ids[i] == n[3]) assert(isinf(dv));
        }
        graph_node_scores_free(&sc);
    }

    graph_destroy(g);
    return 0;
}
