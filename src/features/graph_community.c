/**
 * graph_community.c - community detection / clustering algorithms for the
 * graph-algorithms layer (graph_algos.h):
 *
 *   - graph_label_propagation      Label Propagation (LPA), undirected
 *   - graph_louvain                multi-level Louvain modularity maximization
 *   - graph_leiden                 Leiden (Louvain + connectivity refinement)
 *   - graph_triangle_count         per-node & total undirected triangle counts
 *   - graph_kcore                  k-core decomposition (core numbers), undirected
 *   - graph_strongly_connected_components  Tarjan SCC (directed, iterative)
 *
 * Conventions (see graph_algos.h / graph_algos_util.c):
 *   - Work over a dense node index [0, N) via GV_GAContext.
 *   - Undirected neighbors = deduplicated union of a node's out_edges and
 *     in_edges neighbor_ids, mapped to dense indices (skip absent / self-loops).
 *   - Results memset to 0, node_ids[i]=gv_ga_id(ctx,i), count=N, num_labels=K.
 *   - N==0 -> zeroed struct + return 0. Alloc failure -> free all + return -1.
 *   - Deterministic (dense-index order, no rand/time). All loops are capped.
 *   - Read-only w.r.t. the graph; no leaks on any path.
 */
#include "features/graph_algos.h"
#include "features/graph_csr.h"
#include "core/memory.h"
#include "core/compat.h"

#include <math.h>
#include <string.h>
#include <stdint.h>
#include <pthread.h>
#include <stdlib.h>

typedef struct {
    size_t   *off;
    size_t   *adj;
    double   *wt;
    size_t    N;
    size_t    M;
} GV_UAdj;

static void uadj_free(GV_UAdj *a) {
    if (!a) return;
    gv_free(a->off);
    gv_free(a->adj);
    gv_free(a->wt);
    a->off = NULL; a->adj = NULL; a->wt = NULL; a->N = 0; a->M = 0;
}

/** @brief Widen the shared simple undirected CSR (graph_csr.c) into a GV_UAdj. @return 0 or -1. */
static int uadj_build(const GV_GraphDB *g, GV_GAContext *ctx, GV_UAdj *a) {
    memset(a, 0, sizeof(*a));
    size_t N = gv_ga_count(ctx);
    a->N = N;
    if (N == 0) return 0;

    GV_CSR *m = gv_csr_build_ex(g, ctx, GV_CSR_UNDIRECTED,
                                GV_CSR_WEIGHTED | GV_CSR_NO_SELF_LOOPS);
    if (!m) return -1;
    a->M = m->nnz;
    a->off = (size_t *)gv_alloc((N + 1) * sizeof(size_t));
    a->adj = (size_t *)gv_alloc((a->M ? a->M : 1) * sizeof(size_t));
    a->wt  = (double *)gv_alloc((a->M ? a->M : 1) * sizeof(double));
    if (!a->off || !a->adj || !a->wt) { gv_csr_free(m); uadj_free(a); return -1; }
    memcpy(a->off, m->row_ptr, (N + 1) * sizeof(size_t));
    for (size_t k = 0; k < a->M; k++) {
        a->adj[k] = m->col_idx[k];
        a->wt[k] = m->val ? (double)m->val[k] : 1.0;
    }
    gv_csr_free(m);
    return 0;
}

static size_t compact_labels(int64_t *labels, size_t N,
                             int64_t *map_key, size_t *map_val, uint8_t *occ,
                             size_t cap) {
    size_t K = 0;
    for (size_t i = 0; i < N; i++) {
        int64_t raw = labels[i];
        uint64_t h = (uint64_t)raw * 11400714819323198485ULL;
        size_t start = (size_t)(h % cap);
        size_t found = (size_t)-1;
        for (size_t j = 0; j < cap; j++) {
            size_t p = (start + j) % cap;
            if (!occ[p]) {
                occ[p] = 1;
                map_key[p] = raw;
                map_val[p] = K;
                found = K;
                K++;
                break;
            }
            if (map_key[p] == raw) { found = map_val[p]; break; }
        }
        labels[i] = (int64_t)found;
    }
    return K;
}

int graph_label_propagation(const GV_GraphDB *g, size_t max_iters,
                            GV_GraphNodeLabels *out) {
    if (!g || !out) return -1;
    memset(out, 0, sizeof(*out));
    if (max_iters == 0) max_iters = 100;

    GV_GAContext *ctx = gv_ga_build(g);
    if (!ctx) return -1;
    size_t N = gv_ga_count(ctx);
    if (N == 0) { gv_ga_free(ctx); return 0; }

    GV_UAdj adj;
    if (uadj_build(g, ctx, &adj) != 0) { gv_ga_free(ctx); return -1; }

    uint64_t *node_ids = (uint64_t *)gv_alloc(N * sizeof(uint64_t));
    int64_t  *labels   = (int64_t *)gv_alloc(N * sizeof(int64_t));
    int64_t  *cand     = (int64_t *)gv_alloc((N ? N : 1) * sizeof(int64_t));
    double   *votes    = (double *)gv_alloc((N ? N : 1) * sizeof(double));
    size_t   *vpos     = (size_t *)gv_alloc(N * sizeof(size_t));
    size_t   *vstamp   = (size_t *)gv_calloc(N, sizeof(size_t));
    if (!node_ids || !labels || !cand || !votes || !vpos || !vstamp) {
        gv_free(node_ids); gv_free(labels); gv_free(cand);
        gv_free(votes); gv_free(vpos); gv_free(vstamp);
        uadj_free(&adj); gv_ga_free(ctx);
        return -1;
    }

    for (size_t i = 0; i < N; i++) {
        node_ids[i] = gv_ga_id(ctx, i);
        labels[i]   = (int64_t)i;
    }

    for (size_t iter = 0; iter < max_iters; iter++) {
        int changed = 0;
        for (size_t u = 0; u < N; u++) {
            size_t deg = adj.off[u + 1] - adj.off[u];
            if (deg == 0) continue;

            size_t nc = 0;
            size_t pass = u + 1;
            for (size_t k = adj.off[u]; k < adj.off[u + 1]; k++) {
                size_t v = adj.adj[k];
                int64_t lv = labels[v];
                size_t key = (size_t)lv;
                if (vstamp[key] == pass) {
                    votes[vpos[key]] += 1.0;
                } else {
                    vstamp[key] = pass;
                    vpos[key] = nc;
                    cand[nc] = lv;
                    votes[nc] = 1.0;
                    nc++;
                }
            }

            int64_t best = labels[u];
            double  best_v = -1.0;
            for (size_t c = 0; c < nc; c++) {
                if (votes[c] > best_v ||
                    (votes[c] == best_v && cand[c] < best)) {
                    best_v = votes[c];
                    best = cand[c];
                }
            }
            if (best != labels[u]) { labels[u] = best; changed = 1; }
        }
        if (!changed) break;
    }

    gv_free(cand); gv_free(votes); gv_free(vpos); gv_free(vstamp);
    uadj_free(&adj);

    size_t cap = N * 2 + 1;
    int64_t *map_key = (int64_t *)gv_alloc(cap * sizeof(int64_t));
    size_t  *map_val = (size_t *)gv_alloc(cap * sizeof(size_t));
    uint8_t *occ     = (uint8_t *)gv_calloc(cap, sizeof(uint8_t));
    if (!map_key || !map_val || !occ) {
        gv_free(map_key); gv_free(map_val); gv_free(occ);
        gv_free(node_ids); gv_free(labels);
        gv_ga_free(ctx);
        return -1;
    }
    size_t K = compact_labels(labels, N, map_key, map_val, occ, cap);
    gv_free(map_key); gv_free(map_val); gv_free(occ);
    gv_ga_free(ctx);

    out->node_ids   = node_ids;
    out->labels     = labels;
    out->count      = N;
    out->num_labels = K;
    return 0;
}

typedef struct {
    size_t *off;
    size_t *adj;
    double *wt;
    double *selfw;
    size_t  N;
    size_t  M;
} GV_LGraph;

static void lgraph_free(GV_LGraph *lg) {
    if (!lg) return;
    gv_free(lg->off); gv_free(lg->adj); gv_free(lg->wt); gv_free(lg->selfw);
    memset(lg, 0, sizeof(*lg));
}

static GV_LGraph lgraph_from_uadj(const GV_UAdj *ua) {
    GV_LGraph lg;
    lg.N = ua->N; lg.M = ua->M;
    lg.off = NULL; lg.adj = NULL; lg.wt = NULL; lg.selfw = NULL;
    if (ua->N == 0) return lg;
    lg.off = (size_t *)gv_alloc((ua->N + 1) * sizeof(size_t));
    lg.adj = (size_t *)gv_alloc((ua->M ? ua->M : 1) * sizeof(size_t));
    lg.wt  = (double *)gv_alloc((ua->M ? ua->M : 1) * sizeof(double));
    lg.selfw = (double *)gv_calloc(ua->N, sizeof(double));
    if (!lg.off || !lg.adj || !lg.wt || !lg.selfw) {
        lgraph_free(&lg);
        return lg;
    }
    memcpy(lg.off, ua->off, (ua->N + 1) * sizeof(size_t));
    memcpy(lg.adj, ua->adj, ua->M * sizeof(size_t));
    memcpy(lg.wt,  ua->wt,  ua->M * sizeof(double));
    return lg;
}

static void lgraph_init_singletons(const GV_LGraph *lg, int64_t *labels,
                                   double *k, double *sigma, double *two_m) {
    double tm = 0.0;
    for (size_t i = 0; i < lg->N; i++) {
        double ki = lg->selfw[i];
        for (size_t e = lg->off[i]; e < lg->off[i + 1]; e++) ki += lg->wt[e];
        k[i] = ki;
        sigma[i] = ki;
        labels[i] = (int64_t)i;
        tm += ki;
    }
    *two_m = tm;
}

static int local_move_round(const GV_LGraph *lg, int64_t *labels,
                            double *k, double *sigma, double two_m,
                            int64_t *cand, double *cw, size_t *cpos,
                            size_t *cstamp) {
    int moved = 0;
    memset(cstamp, 0, lg->N * sizeof(size_t));
    for (size_t u = 0; u < lg->N; u++) {
        int64_t cur = labels[u];
        sigma[cur] -= k[u];

        size_t nc = 0;
        size_t pass = u + 1;
        for (size_t e = lg->off[u]; e < lg->off[u + 1]; e++) {
            int64_t c = labels[lg->adj[e]];
            size_t key = (size_t)c;
            if (cstamp[key] == pass) {
                cw[cpos[key]] += lg->wt[e];
            } else {
                cstamp[key] = pass;
                cpos[key] = nc;
                cand[nc] = c;
                cw[nc] = lg->wt[e];
                nc++;
            }
        }

        double w_cur = 0.0;
        if (cstamp[(size_t)cur] == pass) w_cur += cw[cpos[(size_t)cur]];
        double best_gain = w_cur - sigma[cur] * k[u] / two_m;
        int64_t best_c = cur;

        for (size_t c = 0; c < nc; c++) {
            int64_t cid = cand[c];
            if (cid == cur) continue;
            double gain = cw[c] - sigma[cid] * k[u] / two_m;
            if (gain > best_gain || (gain == best_gain && cid < best_c)) {
                best_gain = gain;
                best_c = cid;
            }
        }

        sigma[best_c] += k[u];
        if (best_c != cur) { labels[u] = best_c; moved = 1; }
    }
    return moved;
}

static void refine_partitions(const GV_LGraph *lg, const int64_t *comm,
                              int64_t *sub, size_t max_rounds,
                              double *k, double *sigma,
                              int64_t *cand, double *cw, size_t *cpos,
                              size_t *cstamp, size_t *bfs_queue,
                              size_t *bfs_stamp) {
    const size_t N = lg->N;
    double two_m = 0.0;
    for (size_t i = 0; i < N; i++) {
        double ki = lg->selfw[i];
        for (size_t e = lg->off[i]; e < lg->off[i + 1]; e++) ki += lg->wt[e];
        k[i] = ki;
        sigma[i] = ki;
        sub[i] = (int64_t)i;
        two_m += ki;
    }
    if (two_m <= 0.0) return;
    memset(bfs_stamp, 0, N * sizeof(size_t));

    for (size_t round = 0; round < max_rounds; round++) {
        int moved = 0;
        memset(cstamp, 0, N * sizeof(size_t));
        memset(bfs_stamp, 0, N * sizeof(size_t));
        for (size_t u = 0; u < N; u++) {
            int64_t s = sub[u];
            int64_t cu = comm[u];

            size_t nc = 0;
            size_t pass = N + u + 1;
            double same_w = 0.0;
            size_t same_deg = 0;
            for (size_t e = lg->off[u]; e < lg->off[u + 1]; e++) {
                size_t v = lg->adj[e];
                if (comm[v] != cu) continue;
                if (sub[v] == s) {
                    same_w += lg->wt[e];
                    same_deg++;
                    continue;
                }
                int64_t t = sub[v];
                size_t key = (size_t)t;
                if (cstamp[key] == pass) {
                    cw[cpos[key]] += lg->wt[e];
                } else {
                    cstamp[key] = pass;
                    cpos[key] = nc;
                    cand[nc] = t;
                    cw[nc] = lg->wt[e];
                    nc++;
                }
            }
            if (nc == 0) continue;

            if (same_deg >= 2) {
                size_t first = (size_t)-1;
                for (size_t e = lg->off[u]; e < lg->off[u + 1]; e++) {
                    size_t v = lg->adj[e];
                    if (comm[v] == cu && sub[v] == s) { first = v; break; }
                }
                if (first != (size_t)-1) {
                    size_t bpass = N + u + 1;
                    size_t qh = 0, qt = 0;
                    bfs_stamp[first] = bpass;
                    bfs_queue[qt++] = first;
                    while (qh < qt) {
                        size_t x = bfs_queue[qh++];
                        for (size_t e = lg->off[x]; e < lg->off[x + 1]; e++) {
                            size_t y = lg->adj[e];
                            if (y == u || sub[y] != s || bfs_stamp[y] == bpass)
                                continue;
                            bfs_stamp[y] = bpass;
                            bfs_queue[qt++] = y;
                        }
                    }
                    int connected = 1;
                    for (size_t e = lg->off[u]; e < lg->off[u + 1]; e++) {
                        size_t v = lg->adj[e];
                        if (comm[v] == cu && sub[v] == s &&
                            bfs_stamp[v] != bpass) {
                            connected = 0;
                            break;
                        }
                    }
                    if (!connected) continue;
                }
            }

            double base = same_w - sigma[s] * k[u] / two_m;
            int64_t best_t = s;
            double best_gain = base;
            for (size_t c = 0; c < nc; c++) {
                int64_t t = cand[c];
                double gain = cw[c] - sigma[t] * k[u] / two_m;
                if (gain > best_gain || (gain == best_gain && t < best_t)) {
                    best_gain = gain;
                    best_t = t;
                }
            }
            if (best_t == s || best_gain <= base) continue;

            sigma[s] -= k[u];
            sigma[best_t] += k[u];
            sub[u] = best_t;
            moved = 1;
        }
        if (!moved) break;
    }

    size_t cap = N * 2 + 1;
    int64_t *map_key = (int64_t *)gv_alloc(cap * sizeof(int64_t));
    size_t  *map_val = (size_t *)gv_alloc(cap * sizeof(size_t));
    uint8_t *occ     = (uint8_t *)gv_calloc(cap, sizeof(uint8_t));
    if (map_key && map_val && occ)
        compact_labels(sub, N, map_key, map_val, occ, cap);
    gv_free(map_key); gv_free(map_val); gv_free(occ);
}

static int lgraph_aggregate(const GV_LGraph *lg, const int64_t *part,
                            GV_LGraph *out) {
    memset(out, 0, sizeof(*out));
    size_t K = 0;
    for (size_t i = 0; i < lg->N; i++)
        if ((size_t)part[i] + 1 > K) K = (size_t)part[i] + 1;
    if (K == 0) return 0;

    out->N = K;
    out->off = (size_t *)gv_calloc(K + 1, sizeof(size_t));
    out->selfw = (double *)gv_calloc(K, sizeof(double));
    if (!out->off || !out->selfw) { lgraph_free(out); return -1; }

    size_t *slot  = (size_t *)gv_alloc(K * sizeof(size_t));
    size_t *stamp = (size_t *)gv_calloc(K, sizeof(size_t));
    if (!slot || !stamp) {
        gv_free(slot); gv_free(stamp); lgraph_free(out);
        return -1;
    }
    for (size_t u = 0; u < lg->N; u++) {
        size_t pu = (size_t)part[u];
        size_t pass = pu + 1;
        out->selfw[pu] += lg->selfw[u];
        for (size_t e = lg->off[u]; e < lg->off[u + 1]; e++) {
            size_t pv = (size_t)part[lg->adj[e]];
            if (pv == pu) { out->selfw[pu] += lg->wt[e]; continue; }
            if (stamp[pv] != pass) { stamp[pv] = pass; out->off[pu + 1]++; }
        }
    }
    for (size_t c = 0; c < K; c++) out->off[c + 1] += out->off[c];
    out->M = out->off[K];

    out->adj = (size_t *)gv_alloc((out->M ? out->M : 1) * sizeof(size_t));
    out->wt  = (double *)gv_alloc((out->M ? out->M : 1) * sizeof(double));
    if (!out->adj || !out->wt) {
        gv_free(slot); gv_free(stamp); lgraph_free(out);
        return -1;
    }
    memset(stamp, 0, K * sizeof(size_t));

    size_t *fill = (size_t *)gv_calloc(K, sizeof(size_t));
    if (!fill) {
        gv_free(slot); gv_free(stamp); lgraph_free(out);
        return -1;
    }
    for (size_t u = 0; u < lg->N; u++) {
        size_t pu = (size_t)part[u];
        size_t pass = pu + 1;
        size_t base = out->off[pu];
        for (size_t e = lg->off[u]; e < lg->off[u + 1]; e++) {
            size_t pv = (size_t)part[lg->adj[e]];
            if (pv == pu) continue;
            if (stamp[pv] == pass) {
                out->wt[base + slot[pv]] += lg->wt[e];
            } else {
                stamp[pv] = pass;
                slot[pv] = fill[pu];
                fill[pu]++;
                out->adj[base + slot[pv]] = pv;
                out->wt[base + slot[pv]] = lg->wt[e];
            }
        }
    }
    gv_free(fill); gv_free(slot); gv_free(stamp);

    return 0;
}

static int modularity_levels(const GV_GraphDB *g, size_t max_levels,
                             int use_refine, GV_GraphNodeLabels *out) {
    if (!g || !out) return -1;
    memset(out, 0, sizeof(*out));
    if (max_levels == 0) max_levels = 10;

    GV_GAContext *ctx = gv_ga_build(g);
    if (!ctx) return -1;
    size_t N = gv_ga_count(ctx);
    if (N == 0) { gv_ga_free(ctx); return 0; }

    GV_UAdj ua;
    if (uadj_build(g, ctx, &ua) != 0) { gv_ga_free(ctx); return -1; }

    uint64_t *node_ids = (uint64_t *)gv_alloc(N * sizeof(uint64_t));
    if (!node_ids) { uadj_free(&ua); gv_ga_free(ctx); return -1; }
    for (size_t i = 0; i < N; i++) node_ids[i] = gv_ga_id(ctx, i);

    double   *k       = (double *)gv_alloc(N * sizeof(double));
    double   *sigma   = (double *)gv_alloc(N * sizeof(double));
    int64_t  *cand    = (int64_t *)gv_alloc(N * sizeof(int64_t));
    double   *cw      = (double *)gv_alloc(N * sizeof(double));
    size_t   *cpos    = (size_t *)gv_alloc(N * sizeof(size_t));
    size_t   *cstamp  = (size_t *)gv_calloc(N, sizeof(size_t));
    size_t   *bfs_q   = (size_t *)gv_alloc(N * sizeof(size_t));
    size_t   *bfs_st  = (size_t *)gv_calloc(N, sizeof(size_t));
    int64_t **parts   = (int64_t **)gv_calloc(max_levels + 1, sizeof(int64_t *));
    int ok = k && sigma && cand && cw && cpos && cstamp && bfs_q && bfs_st &&
             parts;

    GV_LGraph cur;
    memset(&cur, 0, sizeof(cur));
    size_t nparts = 0;
    int64_t *labels = NULL, *sub = NULL, *comm = NULL, *fold = NULL;

    if (ok) {
        cur = lgraph_from_uadj(&ua);
        ok = cur.off != NULL;
    }
    if (ok) {
        labels = (int64_t *)gv_alloc(cur.N * sizeof(int64_t));
        sub    = (int64_t *)gv_alloc(cur.N * sizeof(int64_t));
        comm   = (int64_t *)gv_alloc(cur.N * sizeof(int64_t));
        ok = labels && sub && comm;
    }

    if (ok) {
        for (size_t lvl = 0; lvl < max_levels; lvl++) {
            double two_m;
            lgraph_init_singletons(&cur, labels, k, sigma, &two_m);
            if (two_m <= 0.0) break;

            int changed = 0;
            size_t max_pass = cur.N > 1000 ? cur.N : 1000;
            for (size_t pass = 0; pass < max_pass; pass++) {
                if (!local_move_round(&cur, labels, k, sigma, two_m,
                                      cand, cw, cpos, cstamp))
                    break;
                changed = 1;
            }

            const int64_t *level_part = labels;
            if (use_refine && changed) {
                memcpy(comm, labels, cur.N * sizeof(int64_t));
                refine_partitions(&cur, comm, sub, max_levels,
                                  k, sigma, cand, cw, cpos, cstamp,
                                  bfs_q, bfs_st);
                level_part = sub;
            } else if (!changed) {
                parts[nparts] = (int64_t *)gv_alloc(cur.N * sizeof(int64_t));
                if (!parts[nparts]) { ok = 0; break; }
                memcpy(parts[nparts], labels, cur.N * sizeof(int64_t));
                nparts++;
                break;
            }

            parts[nparts] = (int64_t *)gv_alloc(cur.N * sizeof(int64_t));
            if (!parts[nparts]) { ok = 0; break; }
            memcpy(parts[nparts], level_part, cur.N * sizeof(int64_t));
            nparts++;

            size_t K = 0;
            for (size_t i = 0; i < cur.N; i++)
                if ((size_t)level_part[i] + 1 > K) K = (size_t)level_part[i] + 1;
            if (K == cur.N) break;

            GV_LGraph next;
            if (lgraph_aggregate(&cur, level_part, &next) != 0) { ok = 0; break; }
            lgraph_free(&cur);
            cur = next;

            gv_free(labels); gv_free(sub); gv_free(comm);
            labels = (int64_t *)gv_alloc(cur.N * sizeof(int64_t));
            sub    = (int64_t *)gv_alloc(cur.N * sizeof(int64_t));
            comm   = (int64_t *)gv_alloc(cur.N * sizeof(int64_t));
            if (!labels || !sub || !comm) { ok = 0; break; }
        }
    }

    lgraph_free(&cur);
    gv_free(k); gv_free(sigma); gv_free(cand); gv_free(cw);
    gv_free(cpos); gv_free(cstamp); gv_free(bfs_q); gv_free(bfs_st);
    gv_free(labels); gv_free(sub); gv_free(comm);
    uadj_free(&ua);
    gv_ga_free(ctx);

    fold = (int64_t *)gv_alloc((N ? N : 1) * sizeof(int64_t));
    if (!ok || !fold) {
        for (size_t l = 0; l < max_levels + 1; l++) gv_free(parts[l]);
        gv_free(parts);
        gv_free(fold);
        gv_free(node_ids);
        return -1;
    }
    if (nparts == 0) {
        for (size_t i = 0; i < N; i++) fold[i] = (int64_t)i;
    } else {
        for (size_t i = 0; i < N; i++) {
            int64_t c = parts[0][i];
            for (size_t l = 1; l < nparts; l++)
                c = parts[l][(size_t)c];
            fold[i] = c;
        }
    }
    for (size_t l = 0; l < max_levels + 1; l++) gv_free(parts[l]);
    gv_free(parts);

    size_t cap = N * 2 + 1;
    int64_t *map_key = (int64_t *)gv_alloc(cap * sizeof(int64_t));
    size_t  *map_val = (size_t *)gv_alloc(cap * sizeof(size_t));
    uint8_t *occ     = (uint8_t *)gv_calloc(cap, sizeof(uint8_t));
    if (!map_key || !map_val || !occ) {
        gv_free(map_key); gv_free(map_val); gv_free(occ);
        gv_free(fold); gv_free(node_ids);
        return -1;
    }
    size_t K = compact_labels(fold, N, map_key, map_val, occ, cap);
    gv_free(map_key); gv_free(map_val); gv_free(occ);

    out->node_ids   = node_ids;
    out->labels     = fold;
    out->count      = N;
    out->num_labels = K;
    return 0;
}

/** Louvain modularity-maximizing community detection, multi-level: iterates
 *  local moves then aggregates the graph, repeating until modularity stops
 *  improving (at most max_levels aggregations). Treated as undirected. */
int graph_louvain(const GV_GraphDB *g, size_t max_levels, GV_GraphNodeLabels *out) {
    return modularity_levels(g, max_levels, 0, out);
}

/** Leiden community detection: like multi-level Louvain but each aggregation
 *  is preceded by a refinement phase that re-partitions communities into
 *  internally-connected sub-communities (restricted local moving with a
 *  cut-vertex guard), guaranteeing well-connected communities. Deterministic. */
int graph_leiden(const GV_GraphDB *g, size_t max_levels, GV_GraphNodeLabels *out) {
    return modularity_levels(g, max_levels, 1, out);
}
typedef struct {
    size_t   *mark;
    double   *partial;
    uint64_t  triangles;
} TriWorker;

typedef struct {
    const GV_GraphDB *g;
    const GV_GAContext *ctx;
    size_t N;
    GV_UAdj *adj;
    TriWorker *workers;
    size_t next_node;
    int    ok;
} TriJob;

static void triangle_run_node(TriJob *job, size_t u, size_t t) {
    GV_UAdj *adj = job->adj;
    TriWorker *wk = &job->workers[t];
    size_t pass = u + 1;
    for (size_t e = adj->off[u]; e < adj->off[u + 1]; e++) wk->mark[adj->adj[e]] = pass;

    for (size_t e = adj->off[u]; e < adj->off[u + 1]; e++) {
        size_t v = adj->adj[e];
        if (v <= u) continue;
        for (size_t f = adj->off[v]; f < adj->off[v + 1]; f++) {
            size_t x = adj->adj[f];
            if (x <= v) continue;
            if (wk->mark[x] == pass) {
                wk->partial[u]++;
                wk->partial[v]++;
                wk->partial[x]++;
                wk->triangles++;
            }
        }
    }
}

typedef struct {
    TriJob *job;
    size_t  slot;
} TriSlotArg;

static void *triangle_worker(void *arg) {
    TriSlotArg *sa = (TriSlotArg *)arg;
    TriJob *job = sa->job;
    size_t t = sa->slot;
    for (;;) {
        size_t u = __atomic_fetch_add(&job->next_node, 1, __ATOMIC_RELAXED);
        if (u >= job->N || !job->ok) break;
        triangle_run_node(job, u, t);
    }
    return NULL;
}

int graph_triangle_count(const GV_GraphDB *g, GV_GraphNodeScores *out, uint64_t *total) {
    if (total) *total = 0;
    if (!g || !out) return -1;
    memset(out, 0, sizeof(*out));

    GV_GAContext *ctx = gv_ga_build(g);
    if (!ctx) return -1;
    size_t N = gv_ga_count(ctx);
    if (N == 0) { gv_ga_free(ctx); return 0; }

    GV_UAdj adj;
    if (uadj_build(g, ctx, &adj) != 0) { gv_ga_free(ctx); return -1; }

    long ncpu_long = gv_get_cpu_count();
    size_t nthreads = (size_t)ncpu_long;
    if (nthreads > N) nthreads = N;

    TriJob job;
    memset(&job, 0, sizeof(job));
    job.g = g; job.ctx = ctx; job.N = N; job.adj = &adj; job.ok = 1;

    int ok = 1;
    job.workers = (TriWorker *)gv_calloc(nthreads, sizeof(TriWorker));
    pthread_t *threads = (pthread_t *)gv_calloc(nthreads, sizeof(pthread_t));
    TriSlotArg *args = (TriSlotArg *)gv_calloc(nthreads, sizeof(TriSlotArg));
    if (!job.workers || !threads || !args) ok = 0;

    for (size_t t = 0; ok && t < nthreads; t++) {
        job.workers[t].mark = (size_t *)gv_calloc(N, sizeof(size_t));
        job.workers[t].partial = (double *)gv_calloc(N, sizeof(double));
        if (!job.workers[t].mark || !job.workers[t].partial) { ok = 0; break; }
    }

    if (ok) {
        for (size_t t = 0; t < nthreads; t++) {
            args[t].job = &job;
            args[t].slot = t;
            if (t == nthreads - 1) break;
            if (pthread_create(&threads[t], NULL, triangle_worker,
                               &args[t]) != 0) {
                nthreads = t + 1;
                break;
            }
        }
        triangle_worker(&args[nthreads - 1]);
        for (size_t t = 0; t < nthreads - 1; t++)
            pthread_join(threads[t], NULL);
    }

    uint64_t *node_ids = (uint64_t *)gv_alloc((N ? N : 1) * sizeof(uint64_t));
    double   *scores   = (double *)gv_calloc(N ? N : 1, sizeof(double));
    if (!node_ids || !scores) ok = 0;

    uint64_t tri_total = 0;
    if (ok && node_ids && scores) {
        for (size_t i = 0; i < N; i++) node_ids[i] = gv_ga_id(ctx, i);
        for (size_t t = 0; t < nthreads; t++) {
            tri_total += job.workers[t].triangles;
            for (size_t i = 0; i < N; i++) scores[i] += job.workers[t].partial[i];
        }
    }

    if (job.workers) {
        for (size_t t = 0; t < nthreads; t++) {
            gv_free(job.workers[t].mark);
            gv_free(job.workers[t].partial);
        }
    }
    gv_free(job.workers); gv_free(threads); gv_free(args);
    uadj_free(&adj);
    gv_ga_free(ctx);

    if (!ok) {
        gv_free(node_ids); gv_free(scores);
        return -1;
    }

    out->node_ids = node_ids;
    out->scores   = scores;
    out->count    = N;
    if (total) *total = tri_total;
    return 0;
}

int graph_kcore(const GV_GraphDB *g, GV_GraphNodeLabels *out) {
    if (!g || !out) return -1;
    memset(out, 0, sizeof(*out));

    GV_GAContext *ctx = gv_ga_build(g);
    if (!ctx) return -1;
    size_t N = gv_ga_count(ctx);
    if (N == 0) { gv_ga_free(ctx); return 0; }

    GV_UAdj adj;
    if (uadj_build(g, ctx, &adj) != 0) { gv_ga_free(ctx); return -1; }

    uint64_t *node_ids = (uint64_t *)gv_alloc(N * sizeof(uint64_t));
    int64_t  *labels   = (int64_t *)gv_alloc(N * sizeof(int64_t));
    size_t   *deg      = (size_t *)gv_alloc(N * sizeof(size_t));
    size_t   *pos      = (size_t *)gv_alloc(N * sizeof(size_t));
    size_t   *vert     = (size_t *)gv_alloc(N * sizeof(size_t));
    if (!node_ids || !labels || !deg || !pos || !vert) {
        gv_free(node_ids); gv_free(labels); gv_free(deg);
        gv_free(pos); gv_free(vert);
        uadj_free(&adj); gv_ga_free(ctx);
        return -1;
    }

    size_t maxdeg = 0;
    for (size_t u = 0; u < N; u++) {
        node_ids[u] = gv_ga_id(ctx, u);
        deg[u] = adj.off[u + 1] - adj.off[u];
        if (deg[u] > maxdeg) maxdeg = deg[u];
    }

    size_t *bin = (size_t *)gv_calloc(maxdeg + 1, sizeof(size_t));
    if (!bin) {
        gv_free(node_ids); gv_free(labels); gv_free(deg);
        gv_free(pos); gv_free(vert);
        uadj_free(&adj); gv_ga_free(ctx);
        return -1;
    }

    for (size_t u = 0; u < N; u++) bin[deg[u]]++;
    size_t start = 0;
    for (size_t d = 0; d <= maxdeg; d++) {
        size_t cnt = bin[d];
        bin[d] = start;
        start += cnt;
    }
    for (size_t u = 0; u < N; u++) {
        pos[u] = bin[deg[u]];
        vert[pos[u]] = u;
        bin[deg[u]]++;
    }
    for (size_t d = maxdeg; d > 0; d--) bin[d] = bin[d - 1];
    bin[0] = 0;

    for (size_t i = 0; i < N; i++) {
        size_t u = vert[i];
        labels[u] = (int64_t)deg[u];
        for (size_t e = adj.off[u]; e < adj.off[u + 1]; e++) {
            size_t v = adj.adj[e];
            if (deg[v] > deg[u]) {
                size_t dv = deg[v];
                size_t pv = pos[v];
                size_t pw = bin[dv];
                size_t w = vert[pw];
                if (u != w && pv != pw) {
                    vert[pv] = w; pos[w] = pv;
                    vert[pw] = v; pos[v] = pw;
                }
                bin[dv]++;
                deg[v]--;
            }
        }
    }

    size_t K = (size_t)0;
    for (size_t u = 0; u < N; u++) {
        if ((size_t)labels[u] + 1 > K) K = (size_t)labels[u] + 1;
    }

    gv_free(bin);
    gv_free(deg); gv_free(pos); gv_free(vert);
    uadj_free(&adj);
    gv_ga_free(ctx);

    out->node_ids   = node_ids;
    out->labels     = labels;
    out->count      = N;
    out->num_labels = K;
    return 0;
}

int graph_strongly_connected_components(const GV_GraphDB *g, GV_GraphNodeLabels *out) {
    if (!g || !out) return -1;
    memset(out, 0, sizeof(*out));

    GV_GAContext *ctx = gv_ga_build(g);
    if (!ctx) return -1;
    size_t N = gv_ga_count(ctx);
    if (N == 0) { gv_ga_free(ctx); return 0; }

    size_t *doff = (size_t *)gv_calloc(N + 1, sizeof(size_t));
    if (!doff) { gv_ga_free(ctx); return -1; }
    for (size_t u = 0; u < N; u++) {
        const GV_GraphNode *node = gv_ga_node(ctx, gv_ga_id(ctx, u));
        size_t cnt = 0;
        if (node) {
            for (size_t e = 0; e < node->out_count; e++) {
                size_t v = gv_ga_index(ctx, node->out_edges[e].neighbor_id);
                if (v == (size_t)-1 || v == u) continue;
                cnt++;
            }
        }
        doff[u + 1] = cnt;
    }
    for (size_t u = 0; u < N; u++) doff[u + 1] += doff[u];
    size_t M = doff[N];

    size_t *dadj = (size_t *)gv_alloc((M ? M : 1) * sizeof(size_t));
    if (!dadj) { gv_free(doff); gv_ga_free(ctx); return -1; }
    for (size_t u = 0; u < N; u++) {
        const GV_GraphNode *node = gv_ga_node(ctx, gv_ga_id(ctx, u));
        size_t w = doff[u];
        if (node) {
            for (size_t e = 0; e < node->out_count; e++) {
                size_t v = gv_ga_index(ctx, node->out_edges[e].neighbor_id);
                if (v == (size_t)-1 || v == u) continue;
                dadj[w++] = v;
            }
        }
    }

    uint64_t *node_ids = (uint64_t *)gv_alloc(N * sizeof(uint64_t));
    int64_t  *labels   = (int64_t *)gv_alloc(N * sizeof(int64_t));
    size_t   *index    = (size_t *)gv_alloc(N * sizeof(size_t));
    size_t   *lowlink  = (size_t *)gv_alloc(N * sizeof(size_t));
    uint8_t  *onstack  = (uint8_t *)gv_calloc(N, sizeof(uint8_t));
    uint8_t  *visited  = (uint8_t *)gv_calloc(N, sizeof(uint8_t));
    size_t   *tstack   = (size_t *)gv_alloc(N * sizeof(size_t));
    size_t   *wnode    = (size_t *)gv_alloc(N * sizeof(size_t));
    size_t   *wedge    = (size_t *)gv_alloc(N * sizeof(size_t));
    if (!node_ids || !labels || !index || !lowlink || !onstack ||
        !visited || !tstack || !wnode || !wedge) {
        gv_free(node_ids); gv_free(labels); gv_free(index); gv_free(lowlink);
        gv_free(onstack); gv_free(visited); gv_free(tstack);
        gv_free(wnode); gv_free(wedge);
        gv_free(doff); gv_free(dadj); gv_ga_free(ctx);
        return -1;
    }
    for (size_t i = 0; i < N; i++) { node_ids[i] = gv_ga_id(ctx, i); labels[i] = -1; }

    size_t next_index = 0;
    size_t tsp = 0;
    size_t comp = 0;

    for (size_t s = 0; s < N; s++) {
        if (visited[s]) continue;

        size_t wsp = 0;
        wnode[wsp] = s;
        wedge[wsp] = 0;
        wsp++;
        index[s] = next_index; lowlink[s] = next_index; next_index++;
        visited[s] = 1;
        tstack[tsp++] = s; onstack[s] = 1;

        while (wsp > 0) {
            size_t u = wnode[wsp - 1];
            size_t ei = wedge[wsp - 1];
            size_t e_begin = doff[u];
            size_t e_end   = doff[u + 1];

            if (e_begin + ei < e_end) {
                size_t v = dadj[e_begin + ei];
                wedge[wsp - 1] = ei + 1;
                if (!visited[v]) {
                    index[v] = next_index; lowlink[v] = next_index; next_index++;
                    visited[v] = 1;
                    tstack[tsp++] = v; onstack[v] = 1;
                    wnode[wsp] = v; wedge[wsp] = 0; wsp++;
                } else if (onstack[v]) {
                    if (index[v] < lowlink[u]) lowlink[u] = index[v];
                }
            } else {
                if (lowlink[u] == index[u]) {
                    for (;;) {
                        size_t w = tstack[--tsp];
                        onstack[w] = 0;
                        labels[w] = (int64_t)comp;
                        if (w == u) break;
                    }
                    comp++;
                }
                wsp--;
                if (wsp > 0) {
                    size_t parent = wnode[wsp - 1];
                    if (lowlink[u] < lowlink[parent]) lowlink[parent] = lowlink[u];
                }
            }
        }
    }

    size_t K = comp;

    gv_free(index); gv_free(lowlink); gv_free(onstack); gv_free(visited);
    gv_free(tstack); gv_free(wnode); gv_free(wedge);
    gv_free(doff); gv_free(dadj);
    gv_ga_free(ctx);

    out->node_ids   = node_ids;
    out->labels     = labels;
    out->count      = N;
    out->num_labels = K;
    return 0;
}
