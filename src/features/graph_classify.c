/**
 * @file graph_classify.c
 * @brief Greedy graph coloring and greedy maximal independent set, both over undirected neighbours in dense-index order.
 */
#include "features/graph_algos.h"
#include "features/graph_db_internal.h"
#include "core/memory.h"

#include <string.h>
#include <stdint.h>

/** @brief Set used[c] to @p value for every color c among the @p n neighbours @p refs of node @p self. */
static void mark_colors(const GV_GAContext *ctx, const GV_GraphEdgeRef *refs, size_t n, size_t self,
                        const GV_GraphNodeLabels *colors, uint8_t *used, uint8_t value) {
    for (size_t e = 0; e < n; e++) {
        size_t ni = gv_ga_index(ctx, refs[e].neighbor_id);
        if (ni == (size_t)-1 || ni == self) continue;
        int64_t nc = colors->labels[ni];
        if (nc >= 0 && (size_t)nc < colors->count) used[nc] = value;
    }
}

int graph_coloring(const GV_GraphDB *g, GV_GraphNodeLabels *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));

    GV_GAContext *ctx = gv_ga_build(g);
    if (!ctx) return -1;

    size_t N = gv_ga_count(ctx);
    if (N == 0) {
        gv_ga_free(ctx);
        return 0;
    }

    uint8_t *used = (uint8_t *)gv_calloc(N, sizeof(uint8_t));
    if (!used || gdb_ga_labels(ctx, out) != 0) {
        gv_free(used);
        gv_ga_free(ctx);
        return -1;
    }
    for (size_t i = 0; i < N; i++) out->labels[i] = -1;

    for (size_t i = 0; i < N; i++) {
        GV_GdbAdj adj;
        int found = gv_ga_adj(ctx, out->node_ids[i], &adj) != NULL;

        if (found) {
            mark_colors(ctx, adj.out, adj.out_count, i, out, used, 1);
            mark_colors(ctx, adj.in, adj.in_count, i, out, used, 1);
        }

        size_t c = 0;
        while (c < N && used[c]) c++;
        out->labels[i] = (int64_t)c;
        if (c + 1 > out->num_labels) out->num_labels = c + 1;

        if (found) {
            mark_colors(ctx, adj.out, adj.out_count, i, out, used, 0);
            mark_colors(ctx, adj.in, adj.in_count, i, out, used, 0);
        }
    }

    gv_free(used);
    gv_ga_free(ctx);
    return 0;
}

/** @brief 1 when one of the @p n neighbours @p refs of node @p self has a nonzero score. */
static int any_scored(const GV_GAContext *ctx, const GV_GraphEdgeRef *refs, size_t n, size_t self, const double *scores) {
    for (size_t e = 0; e < n; e++) {
        size_t ni = gv_ga_index(ctx, refs[e].neighbor_id);
        if (ni != (size_t)-1 && ni != self && scores[ni] != 0.0) return 1;
    }
    return 0;
}

int graph_maximal_independent_set(const GV_GraphDB *g, GV_GraphNodeScores *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));

    GV_GAContext *ctx = gv_ga_build(g);
    if (!ctx) return -1;

    size_t N = gv_ga_count(ctx);
    int rc = N == 0 ? 0 : gdb_ga_scores(ctx, out);
    for (size_t i = 0; rc == 0 && i < N; i++) {
        GV_GdbAdj adj;
        int blocked = gv_ga_adj(ctx, out->node_ids[i], &adj) &&
                      (any_scored(ctx, adj.out, adj.out_count, i, out->scores) ||
                       any_scored(ctx, adj.in, adj.in_count, i, out->scores));
        out->scores[i] = blocked ? 0.0 : 1.0;
    }

    gv_ga_free(ctx);
    return rc;
}
