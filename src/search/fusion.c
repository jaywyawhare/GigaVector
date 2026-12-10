#include <math.h>
#include <string.h>

#include "search/fusion.h"
#include "core/heap.h"
#include "core/id_map.h"
#include "core/memory.h"

double gv_fuse_rrf_term(double rank, double k, double weight) {
    return weight / (k + rank);
}

double gv_fuse_minmax(double v, double lo, double hi) {
    if (hi <= lo) return 0.5;
    return (v - lo) / (hi - lo);
}

/** @brief Distribution-based normalisation: mean - 3 sigma .. mean + 3 sigma onto [0, 1], clamped. */
static double fuse_dbsf(double v, double sum, double sumsq, size_t n) {
    if (n == 0) return 0.0;
    double mean = sum / (double)n;
    double var = sumsq / (double)n - mean * mean;
    if (!(var > 0.0)) return 0.5;
    double sigma = sqrt(var);
    double x = (v - (mean - 3.0 * sigma)) / (6.0 * sigma);
    return x < 0.0 ? 0.0 : (x > 1.0 ? 1.0 : x);
}

void gv_fuse_items_from_results(const GV_SearchResult *results, size_t n, int is_distance,
                                GV_DistanceType metric, GV_FuseItem *out) {
    for (size_t i = 0; i < n; i++) {
        out[i].id = results[i].id;
        out[i].score = is_distance ? gv_distance_to_similarity(results[i].distance, metric)
                                   : results[i].distance;
    }
}

typedef struct {
    GV_FusedHit hit;
    size_t order;
} FuseCand;

/** Order by fused score descending, then by first appearance. */
static int fuse_cand_cmp(const void *a, const void *b) {
    const FuseCand *x = (const FuseCand *)a, *y = (const FuseCand *)b;
    if (y->hit.fused > x->hit.fused) return 1;
    if (y->hit.fused < x->hit.fused) return -1;
    return (x->order > y->order) - (x->order < y->order);
}

int gv_fuse(const GV_FuseList *lists, size_t nlists, GV_FuseMethod method, double rrf_k,
            GV_FusedHit *out, size_t max_out) {
    if ((nlists > 0 && lists == NULL) || nlists > GV_FUSE_MAX_LISTS || (max_out > 0 && out == NULL))
        return -1;
    size_t total = 0;
    for (size_t l = 0; l < nlists; l++) {
        if (lists[l].count > 0 && lists[l].items == NULL) return -1;
        total += lists[l].count;
    }
    if (total == 0 || max_out == 0) return 0;

    FuseCand *cands = (FuseCand *)gv_calloc(total, sizeof(FuseCand));
    GV_IdMap map = {0};
    if (!cands || gv_id_map_reserve(&map, total) != 0) {
        gv_free(cands);
        gv_id_map_free(&map);
        return -1;
    }

    double lo[GV_FUSE_MAX_LISTS], hi[GV_FUSE_MAX_LISTS], sum[GV_FUSE_MAX_LISTS], sumsq[GV_FUSE_MAX_LISTS];
    size_t ncand = 0;
    for (size_t l = 0; l < nlists; l++) {
        lo[l] = INFINITY;
        hi[l] = -INFINITY;
        sum[l] = sumsq[l] = 0.0;
        for (size_t i = 0; i < lists[l].count; i++) {
            const GV_FuseItem *it = &lists[l].items[i];
            double sc = it->score;
            if (sc < lo[l]) lo[l] = sc;
            if (sc > hi[l]) hi[l] = sc;
            sum[l] += sc;
            sumsq[l] += sc * sc;
            size_t pos = gv_id_map_get(&map, (uint64_t)it->id);
            if (pos == GV_ID_MAP_NONE) {
                pos = ncand++;
                (void)gv_id_map_put(&map, (uint64_t)it->id, pos);
                cands[pos].hit.id = it->id;
                cands[pos].order = pos;
            }
            if (cands[pos].hit.rank[l] == 0) {
                cands[pos].hit.rank[l] = i + 1;
                cands[pos].hit.raw[l] = sc;
            }
        }
    }
    gv_id_map_free(&map);

    for (size_t c = 0; c < ncand; c++) {
        GV_FusedHit *h = &cands[c].hit;
        double f = 0.0;
        for (size_t l = 0; l < nlists; l++) {
            if (h->rank[l] == 0) continue;
            double w = lists[l].weight;
            switch (method) {
            case GV_FUSE_RRF:          f += gv_fuse_rrf_term((double)h->rank[l], rrf_k, 1.0); break;
            case GV_FUSE_WEIGHTED_RRF: f += gv_fuse_rrf_term((double)h->rank[l], rrf_k, w); break;
            case GV_FUSE_LINEAR:       f += w * gv_fuse_minmax(h->raw[l], lo[l], hi[l]); break;
            case GV_FUSE_DBSF:         f += w * fuse_dbsf(h->raw[l], sum[l], sumsq[l], lists[l].count); break;
            }
        }
        h->fused = f;
    }

    size_t n = gv_topk_select(cands, ncand, sizeof(FuseCand), max_out, fuse_cand_cmp);
    for (size_t i = 0; i < n; i++) out[i] = cands[i].hit;
    gv_free(cands);
    return (int)n;
}
