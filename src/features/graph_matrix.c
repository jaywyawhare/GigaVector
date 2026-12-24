/** @file graph_matrix.c
 *  @brief K-hop reachability and spreading activation as sparse matrix-vector products (graph_csr.h). */
#include "features/graph_algos.h"
#include "features/graph_csr.h"
#include "features/graph_db_internal.h"
#include "core/memory.h"

#include <string.h>

int graph_khop_reachable(const GV_GraphDB *g, const uint64_t *sources, size_t num_sources,
                         size_t k, int directed, GV_GraphNodeScores *out) {
    if (!g || !out || (num_sources > 0 && !sources)) return -1;
    memset(out, 0, sizeof(*out));

    GV_GAContext *ctx = gv_ga_build(g);
    if (!ctx) return -1;
    size_t N = gv_ga_count(ctx);
    if (N == 0) { gv_ga_free(ctx); return 0; }

    GV_CSR *M = gv_csr_build(g, ctx, directed ? GV_CSR_IN : GV_CSR_UNDIRECTED, 0);
    uint8_t *reached  = (uint8_t *)gv_calloc(N, sizeof(uint8_t));
    uint8_t *frontier = (uint8_t *)gv_calloc(N, sizeof(uint8_t));
    uint8_t *next     = (uint8_t *)gv_calloc(N, sizeof(uint8_t));
    if (!M || !reached || !frontier || !next || gdb_ga_scores(ctx, out) != 0) {
        gv_csr_free(M); gv_free(reached); gv_free(frontier); gv_free(next);
        gv_ga_free(ctx);
        return -1;
    }

    for (size_t s = 0; s < num_sources; s++) {
        size_t idx = gv_ga_index(ctx, sources[s]);
        if (idx != (size_t)-1) { frontier[idx] = 1; reached[idx] = 1; }
    }

    for (size_t hop = 0; hop < k; hop++) {
        gv_csr_bool_spmv(M, frontier, next);
        int anynew = 0;
        for (size_t i = 0; i < N; i++) {
            if (next[i] && !reached[i]) { reached[i] = 1; next[i] = 1; anynew = 1; }
            else next[i] = 0;
        }
        uint8_t *tmp = frontier; frontier = next; next = tmp;
        if (!anynew) break;
    }

    for (size_t i = 0; i < N; i++) out->scores[i] = reached[i] ? 1.0 : 0.0;

    gv_csr_free(M); gv_free(reached); gv_free(frontier); gv_free(next);
    gv_ga_free(ctx);
    return 0;
}

int graph_spread_activation(const GV_GraphDB *g, const uint64_t *seeds, size_t num_seeds,
                            size_t iters, double decay, int directed, int weighted,
                            GV_GraphNodeScores *out) {
    if (!g || !out || (num_seeds > 0 && !seeds)) return -1;
    memset(out, 0, sizeof(*out));
    if (iters == 0) iters = 3;
    if (decay <= 0.0) decay = 0.5;

    GV_GAContext *ctx = gv_ga_build(g);
    if (!ctx) return -1;
    size_t N = gv_ga_count(ctx);
    if (N == 0) { gv_ga_free(ctx); return 0; }

    GV_CSR *M    = gv_csr_build(g, ctx, directed ? GV_CSR_IN : GV_CSR_UNDIRECTED, weighted);
    double *a    = (double *)gv_calloc(N, sizeof(double));
    double *delt = (double *)gv_calloc(N, sizeof(double));
    if (!M || !a || !delt || gdb_ga_scores(ctx, out) != 0) {
        gv_csr_free(M); gv_free(a); gv_free(delt);
        gv_ga_free(ctx);
        return -1;
    }
    double *tot = out->scores;

    for (size_t s = 0; s < num_seeds; s++) {
        size_t idx = gv_ga_index(ctx, seeds[s]);
        if (idx != (size_t)-1) { a[idx] += 1.0; tot[idx] += 1.0; }
    }

    for (size_t it = 0; it < iters; it++) {
        gv_csr_spmv(M, a, delt);
        for (size_t i = 0; i < N; i++) delt[i] *= decay;
        for (size_t i = 0; i < N; i++) tot[i] += delt[i];
        double *tmp = a; a = delt; delt = tmp;
    }

    gv_csr_free(M); gv_free(a); gv_free(delt); gv_ga_free(ctx);
    return 0;
}
