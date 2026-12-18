#include <math.h>
#include "core/memory.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <stdint.h>
#include <limits.h>

#include "index/hnsw.h"
#include "hnsw_internal.h"
#include "core/scope.h"
#include "search/distance.h"
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#ifndef _WIN32
#include <sys/mman.h>
#include <sys/stat.h>
#endif
#include "schema/metadata.h"
#include "schema/vector.h"
#include "specialized/binary_quant.h"
#include "storage/soa_storage.h"
#include "core/utils.h"

#define GV_HNSW_MAGIC 0x57534E48u
#define GV_HNSW_FORMAT 5u
#define GV_HNSW_FORMAT_MIN 2u
#define GV_HNSW_MAX_EF ((size_t)1 << 24)

static _Thread_local GV_HNSWScratch ts_scratch;

static void hnsw_scratch_free(GV_HNSWScratch *s);

static void ts_scratch_cleanup(void *unused) {
    (void)unused;
    hnsw_scratch_free(&ts_scratch);
}
GV_TLS_KEY_DEFINE(ts_scratch_key, ts_scratch_once, ts_scratch_key_make, ts_scratch_cleanup)

static _Thread_local int ts_scratch_registered = 0;
static void ts_scratch_register(void) {
    if (ts_scratch_registered) return;
    GV_TLS_KEY_ENSURE(ts_scratch_once, ts_scratch_key_make);
    pthread_setspecific(ts_scratch_key, (void *)1); /* non-NULL -> destructor fires */
    ts_scratch_registered = 1;
}

/** Draw a node level from the HNSW geometric distribution with a uniform in (0, 1). */
static size_t calculate_level(GV_HNSWIndex *index) {
    double r = ((double)gv_xorshift32(&index->rand_seed) + 1.0) / 4294967297.0;
    double mL = 1.0 / log((double)(index->M < 2 ? 2 : index->M));
    size_t level = (size_t)(-log(r) * mL);
    return (level > index->maxLevel) ? index->maxLevel : level;
}

static void build_cum_nb_per_level(GV_HNSWIndex *index) {
    for (size_t l = 0; l <= index->max_level_alloc; ++l) {
        if (l == 0) {
            index->cum_nb_per_level[l] = 0;
        } else if (l == 1) {
            index->cum_nb_per_level[l] = 2 * index->M;
        } else {
            index->cum_nb_per_level[l] = index->cum_nb_per_level[l - 1] + index->M;
        }
    }
}

static inline size_t nb_slots_for_level(const GV_HNSWIndex *index, size_t level) {
    if (level + 1 <= index->max_level_alloc) {
        return index->cum_nb_per_level[level + 1];
    }
    return 2 * index->M + level * index->M;
}

#define nb_begin gv_hnsw_nb_begin
#define max_nb_at_level gv_hnsw_max_nb

static inline size_t count_neighbors(const GV_HNSWIndex *index, size_t node_idx, size_t level) {
    int32_t *start = nb_begin(index, node_idx, level);
    size_t max_n = max_nb_at_level(index, level);
    size_t cnt = 0;
    for (size_t i = 0; i < max_n; ++i) {
        if (gv_hnsw_nb_load(&start[i]) < 0) break;
        cnt++;
    }
    return cnt;
}

static inline void prefetch_L2(const void *addr) {
    __builtin_prefetch(addr, 0, 2);
}

#define HVEC(ix, node) ((ix)->nodes[(node)].vec)

/** @brief Comparison distance: squared L2 for EUCLIDEAN (same order, no sqrt), the metric itself otherwise. */
static inline float hnsw_cmp(const GV_HNSWIndex *ix, const float *a, const float *b, GV_DistanceType dt) {
    return dt == GV_DISTANCE_EUCLIDEAN ? ix->l2sq(a, b, ix->dimension) : gv_distance_raw(a, b, ix->dimension, dt);
}

/** @brief Reported distance for a comparison distance from ::hnsw_cmp. */
static inline float hnsw_report(GV_DistanceType dt, float d) {
    return dt == GV_DISTANCE_EUCLIDEAN ? sqrtf(d) : d;
}

static void hnsw_scratch_free(GV_HNSWScratch *s) {
    gv_free(s->visited);
    gv_free(s->cand);
    gv_free(s->res);
    gv_free(s->aux);
    gv_free(s->sqq);
    memset(s, 0, sizeof(*s));
}

/** Grow @p s to track @p nodes visited ids and hold @p ef results; returns 0 or -1. */
static int hnsw_scratch_reserve(GV_HNSWScratch *s, size_t nodes, size_t ef) {
    if (nodes > s->vcap) {
        size_t nc = nodes + (nodes >> 2) + 16;
        uint16_t *nv = s->visited ? (uint16_t *)gv_realloc(s->visited, nc * sizeof(uint16_t))
                                  : (uint16_t *)gv_calloc(nc, sizeof(uint16_t));
        if (!nv) return -1;
        if (s->visited) memset(nv + s->vcap, 0, (nc - s->vcap) * sizeof(uint16_t));
        s->visited = nv;
        s->vcap = nc;
    }
    if (ef + 1 > s->res_cap) {
        GV_HNSWPair *nr = (GV_HNSWPair *)gv_realloc(s->res, (ef + 1) * sizeof(GV_HNSWPair));
        if (!nr) return -1;
        s->res = nr;
        s->res_cap = ef + 1;
    }
    if (ef + 1 > s->aux_cap) {
        GV_HNSWPair *na = (GV_HNSWPair *)gv_realloc(s->aux, (ef + 1) * sizeof(GV_HNSWPair));
        if (!na) return -1;
        s->aux = na;
        s->aux_cap = ef + 1;
    }
    size_t want = 2 * ef + 64;
    if (s->cand_cap < want) {
        GV_HNSWPair *nc = (GV_HNSWPair *)gv_realloc(s->cand, want * sizeof(GV_HNSWPair));
        if (!nc) return -1;
        s->cand = nc;
        s->cand_cap = want;
    }
    return 0;
}

static inline void hnsw_scratch_next_epoch(GV_HNSWScratch *s) {
    if (++s->epoch == 0) {
        memset(s->visited, 0, s->vcap * sizeof(uint16_t));
        s->epoch = 1;
    }
}

static int cand_push(GV_HNSWScratch *s, size_t *n, size_t id, float d) {
    if (*n == s->cand_cap) {
        size_t nc = s->cand_cap ? s->cand_cap * 2 : 64;
        GV_HNSWPair *nb = (GV_HNSWPair *)gv_realloc(s->cand, nc * sizeof(GV_HNSWPair));
        if (!nb) return -1;
        s->cand = nb;
        s->cand_cap = nc;
    }
    GV_HNSWPair *h = s->cand;
    size_t i = (*n)++;
    while (i > 0) {
        size_t p = (i - 1) >> 1;
        if (h[p].d <= d) break;
        h[i] = h[p];
        i = p;
    }
    h[i].d = d;
    h[i].id = id;
    return 0;
}

static GV_HNSWPair cand_pop(GV_HNSWScratch *s, size_t *n) {
    GV_HNSWPair *h = s->cand;
    GV_HNSWPair top = h[0];
    GV_HNSWPair last = h[--(*n)];
    size_t m = *n, i = 0;
    if (m == 0) return top;
    for (;;) {
        size_t c = 2 * i + 1;
        if (c >= m) break;
        if (c + 1 < m && h[c + 1].d < h[c].d) c++;
        if (h[c].d >= last.d) break;
        h[i] = h[c];
        i = c;
    }
    h[i] = last;
    return top;
}

/** Push into a bounded max-heap keeping the @p cap smallest distances. */
static void res_push(GV_HNSWPair *h, size_t *n, size_t cap, size_t id, float d) {
    size_t i;
    if (*n < cap) {
        i = (*n)++;
        while (i > 0) {
            size_t p = (i - 1) >> 1;
            if (h[p].d >= d) break;
            h[i] = h[p];
            i = p;
        }
    } else if (cap > 0 && d < h[0].d) {
        size_t m = *n;
        i = 0;
        for (;;) {
            size_t c = 2 * i + 1;
            if (c >= m) break;
            if (c + 1 < m && h[c + 1].d > h[c].d) c++;
            if (h[c].d <= d) break;
            h[i] = h[c];
            i = c;
        }
    } else {
        return;
    }
    h[i].d = d;
    h[i].id = id;
}

static int pair_cmp(const void *a, const void *b) {
    const GV_HNSWPair *x = (const GV_HNSWPair *)a, *y = (const GV_HNSWPair *)b;
    if (x->d < y->d) return -1;
    if (x->d > y->d) return 1;
    return (x->id > y->id) - (x->id < y->id);
}

typedef struct {
    const GV_HNSWIndex *index;
    const float *q;
    GV_DistanceType dt;
    const GV_BinaryVector *qbin;
    const GV_IdBitmap *allowed;
    const char *fkey;
    const char *fval;
    size_t exclude;
    int acorn;
    const float *sqq;
} HQuery;

/** @brief Code of node @p node. */
static inline const uint8_t *hnsw_code(const GV_HNSWIndex *ix, size_t node) {
    return ix->sq + node * ix->dimension;
}

/** @brief Shift @p q into code space in @p s's buffer; NULL when the index has no codes. */
static const float *hnsw_sq_query(const GV_HNSWIndex *ix, GV_HNSWScratch *s, const float *q) {
    if (!__atomic_load_n(&ix->sq_ready, __ATOMIC_ACQUIRE)) return NULL;
    if (s->sqq_cap < ix->dimension) {
        float *nq = (float *)gv_realloc(s->sqq, ix->dimension * sizeof(float));
        if (!nq) return NULL;
        s->sqq = nq;
        s->sqq_cap = ix->dimension;
    }
    for (size_t j = 0; j < ix->dimension; ++j) s->sqq[j] = (q[j] - ix->sq_lo[j]) * ix->sq_inv[j];
    return s->sqq;
}

/** @brief Replace the distances of @p n pairs with exact ones from @p q. */
static void hnsw_exact(const GV_HNSWIndex *ix, const float *q, GV_HNSWPair *p, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        gv_distance_batch4_sq(q, HVEC(ix, p[i].id), HVEC(ix, p[i + 1].id), HVEC(ix, p[i + 2].id),
                              HVEC(ix, p[i + 3].id), ix->dimension, ix->distance_type,
                              &p[i].d, &p[i + 1].d, &p[i + 2].d, &p[i + 3].d);
    }
    for (; i < n; ++i) p[i].d = hnsw_cmp(ix, q, HVEC(ix, p[i].id), ix->distance_type);
}

static inline float hq_dist(const HQuery *hq, size_t node) {
    const GV_HNSWIndex *ix = hq->index;
    if (hq->sqq) {
        const uint8_t *c = hnsw_code(ix, node);
        float d;
        ix->sq_kernel(hq->sqq, ix->sq_w, &c, 1, ix->dimension, &d);
        return d;
    }
    if (hq->qbin) {
        const GV_BinaryVector *bv = ix->nodes[node].binary_vector;
        return bv ? (float)binary_hamming_distance_fast(hq->qbin, bv) : (float)ix->dimension;
    }
    return hnsw_cmp(ix, hq->q, HVEC(ix, node), hq->dt);
}

/** Distances from the query to @p m nodes, four at a time on the float path. */
static void hq_dist_many(const HQuery *hq, const size_t *ids, size_t m, float *out) {
    const GV_HNSWIndex *ix = hq->index;
    size_t j = 0;
    if (hq->sqq) {
        const uint8_t *codes[2 * GV_HNSW_MAX_M];
        for (size_t at = 0; at < m; at += 2 * GV_HNSW_MAX_M) {
            size_t n = m - at < 2 * GV_HNSW_MAX_M ? m - at : 2 * GV_HNSW_MAX_M;
            for (size_t i = 0; i < n; ++i) codes[i] = hnsw_code(ix, ids[at + i]);
            ix->sq_kernel(hq->sqq, ix->sq_w, codes, n, ix->dimension, out + at);
        }
        return;
    }
    if (!hq->qbin) {
        for (; j + 4 <= m; j += 4) {
            gv_distance_batch4_sq(hq->q, HVEC(ix, ids[j]), HVEC(ix, ids[j + 1]),
                             HVEC(ix, ids[j + 2]), HVEC(ix, ids[j + 3]), ix->dimension, hq->dt,
                             &out[j], &out[j + 1], &out[j + 2], &out[j + 3]);
        }
    }
    for (; j < m; ++j) out[j] = hq_dist(hq, ids[j]);
}

static inline int hq_eligible(const HQuery *hq, size_t node) {
    const GV_HNSWNode *n = &hq->index->nodes[node];
    if (n->deleted || node == hq->exclude) return 0;
    if (hq->allowed && !gv_id_bitmap_contains(hq->allowed, (uint64_t)n->vector_index)) return 0;
    if (hq->fkey) {
        GV_Metadata *meta = soa_storage_get_metadata(hq->index->soa_storage, n->vector_index);
        const char *v = metadata_get_direct(meta, hq->fkey);
        if (!v || !hq->fval || strcmp(v, hq->fval) != 0) return 0;
    }
    return 1;
}

/** Greedy descent from @p cur down to just above @p stop_level. */
static size_t hnsw_greedy(const GV_HNSWIndex *ix, const float *q, GV_DistanceType dt,
                          size_t cur, size_t stop_level) {
    size_t top = ix->nodes[cur].level;
    for (size_t lc = top; lc > stop_level; --lc) {
        float cd = hnsw_cmp(ix, q, HVEC(ix, cur), dt);
        int improved = 1;
        while (improved) {
            improved = 0;
            if (ix->nodes[cur].level < lc) break;
            const int32_t *nbs = nb_begin(ix, cur, lc);
            size_t mx = max_nb_at_level(ix, lc);
            for (size_t i = 0; i < mx; ++i) {
                int32_t nb = gv_hnsw_nb_load(&nbs[i]);
                if (nb < 0) break;
                if ((size_t)nb >= ix->count || ix->nodes[nb].level < lc) continue;
                float d = hnsw_cmp(ix, q, HVEC(ix, (size_t)nb), dt);
                if (d < cd) { cd = d; cur = (size_t)nb; improved = 1; }
            }
        }
    }
    return cur;
}

/**
 * @brief ACORN two-hop step: reach past neighbours the filter rejects to their own neighbours.
 *
 * A restrictive filter disconnects the eligible subgraph; expanding through the
 * rejected nodes keeps the walk moving toward eligible ones.
 */
static int hnsw_acorn_expand(const HQuery *hq, GV_HNSWScratch *s, size_t lc, const size_t *hop1,
                             size_t m1, size_t ef, size_t *cn, size_t *rn) {
    const GV_HNSWIndex *ix = hq->index;
    size_t ids[2 * GV_HNSW_MAX_M];
    float ds[2 * GV_HNSW_MAX_M];
    size_t mx = max_nb_at_level(ix, lc);
    for (size_t h = 0; h < m1; ++h) {
        if (hq_eligible(hq, hop1[h])) continue;
        const int32_t *nbs = nb_begin(ix, hop1[h], lc);
        size_t m = 0;
        for (size_t i = 0; i < mx; ++i) {
            int32_t nb = gv_hnsw_nb_load(&nbs[i]);
            if (nb < 0) break;
            if ((size_t)nb >= ix->count || ix->nodes[nb].level < lc) continue;
            if (s->visited[nb] == s->epoch) continue;
            s->visited[nb] = s->epoch;
            ids[m++] = (size_t)nb;
        }
        if (m == 0) continue;
        hq_dist_many(hq, ids, m, ds);
        for (size_t j = 0; j < m; ++j) {
            if (*rn < ef || ds[j] < s->res[0].d) {
                if (cand_push(s, cn, ids[j], ds[j]) != 0) return -1;
                if (hq_eligible(hq, ids[j])) res_push(s->res, rn, ef, ids[j], ds[j]);
            }
        }
    }
    return 0;
}

/** Best-first search of layer @p lc from @p seeds, keeping eligible nodes in s->res. */
static int hnsw_search_layer(const HQuery *hq, GV_HNSWScratch *s, size_t lc,
                             const GV_HNSWPair *seeds, size_t nseeds, size_t ef, size_t *out_n) {
    const GV_HNSWIndex *ix = hq->index;
    size_t ids[2 * GV_HNSW_MAX_M];
    float ds[2 * GV_HNSW_MAX_M];
    size_t cn = 0, rn = 0;
    hnsw_scratch_next_epoch(s);
    for (size_t i = 0; i < nseeds; ++i) {
        size_t id = seeds[i].id;
        if (s->visited[id] == s->epoch) continue;
        s->visited[id] = s->epoch;
        if (cand_push(s, &cn, id, seeds[i].d) != 0) return -1;
        if (hq_eligible(hq, id)) res_push(s->res, &rn, ef, id, seeds[i].d);
    }
    while (cn > 0) {
        GV_HNSWPair c = cand_pop(s, &cn);
        if (rn >= ef && c.d > s->res[0].d) break;
        const int32_t *nbs = nb_begin(ix, c.id, lc);
        size_t mx = max_nb_at_level(ix, lc);
        size_t m = 0;
        for (size_t i = 0; i < mx; ++i) {
            int32_t nb = gv_hnsw_nb_load(&nbs[i]);
            if (nb < 0) break;
            if ((size_t)nb >= ix->count || (lc > 0 && ix->nodes[nb].level < lc)) continue;
            if (s->visited[nb] == s->epoch) continue;
            s->visited[nb] = s->epoch;
            if (hq->sqq) {
                const char *cp = (const char *)hnsw_code(ix, (size_t)nb);
                for (size_t o = 0; o < ix->dimension && o < 256; o += 64) prefetch_L2(cp + o);
            } else {
                prefetch_L2(HVEC(ix, (size_t)nb));
            }
            ids[m++] = (size_t)nb;
        }
        if (m == 0) continue;
        hq_dist_many(hq, ids, m, ds);
        for (size_t j = 0; j < m; ++j) {
            if (rn < ef || ds[j] < s->res[0].d) {
                if (cand_push(s, &cn, ids[j], ds[j]) != 0) return -1;
                if (hq_eligible(hq, ids[j])) res_push(s->res, &rn, ef, ids[j], ds[j]);
            }
        }
        if (hq->acorn && hnsw_acorn_expand(hq, s, lc, ids, m, ef, &cn, &rn) != 0) return -1;
    }
    *out_n = rn;
    return 0;
}

/** HNSW diversity heuristic over ascending @p cands; pruned candidates are dropped so lists keep headroom. */
static size_t hnsw_select(const GV_HNSWIndex *ix, const GV_HNSWPair *cands, size_t n,
                          size_t max_sel, size_t self, size_t *sel) {
    size_t sn = 0;
    size_t limit = n;
    for (size_t ci = 0; ci < limit && sn < max_sel; ++ci) {
        size_t cn = cands[ci].id;
        if (cn == self || ix->nodes[cn].deleted) continue;
        const float *cd = HVEC(ix, cn);
        int keep = 1;
        for (size_t si = 0; si < sn; ++si) {
            if (sel[si] == cn ||
                hnsw_cmp(ix, cd, HVEC(ix, sel[si]), ix->distance_type) < cands[ci].d) {
                keep = 0;
                break;
            }
        }
        if (keep) sel[sn++] = cn;
    }
    return sn;
}

/** Distances from node @p from to @p m other nodes under the build metric. */
static void hnsw_node_dists(const GV_HNSWIndex *ix, size_t from, const size_t *ids, size_t m, float *out) {
    HQuery hq = {.index = ix, .q = HVEC(ix, from), .dt = ix->distance_type, .exclude = SIZE_MAX};
    hq_dist_many(&hq, ids, m, out);
}

/** Re-select @p from's level-@p level list out of its current links plus @p extra candidates. */
static void hnsw_reselect(GV_HNSWIndex *ix, size_t from, size_t level,
                          const size_t *extra, size_t n_extra) {
    enum { CAP = 4 * GV_HNSW_MAX_M + 1 };
    size_t ids[CAP];
    float ds[CAP];
    GV_HNSWPair c[CAP];
    size_t sel[2 * GV_HNSW_MAX_M];
    int32_t *start = nb_begin(ix, from, level);
    size_t max_n = max_nb_at_level(ix, level);
    size_t n = 0;
    for (size_t i = 0; i < max_n; ++i) {
        int32_t v = gv_hnsw_nb_load(&start[i]);
        if (v < 0) break;
        size_t nb = (size_t)v;
        if (nb == from || ix->nodes[nb].deleted) continue;
        ids[n++] = nb;
    }
    for (size_t e = 0; e < n_extra && n < CAP; ++e) {
        size_t nb = extra[e];
        if (nb == from || nb >= ix->count || ix->nodes[nb].deleted || ix->nodes[nb].level < level) continue;
        int dup = 0;
        for (size_t j = 0; j < n; ++j) {
            if (ids[j] == nb) { dup = 1; break; }
        }
        if (!dup) ids[n++] = nb;
    }
    hnsw_node_dists(ix, from, ids, n, ds);
    for (size_t i = 0; i < n; ++i) { c[i].id = ids[i]; c[i].d = ds[i]; }
    /* cppcheck-suppress uninitvar */
    qsort(c, n, sizeof(GV_HNSWPair), pair_cmp);
    size_t sn = hnsw_select(ix, c, n, max_n, from, sel);
    for (size_t i = 0; i < max_n; ++i) gv_hnsw_nb_store(&start[i], i < sn ? (int32_t)sel[i] : -1);
}

/** Add the edge from->to at @p level, pruning when the list is full; caller holds from's stripe. */
static void add_link(GV_HNSWIndex *ix, size_t from, size_t to, size_t level) {
    int32_t *start = nb_begin(ix, from, level);
    size_t max_n = max_nb_at_level(ix, level);
    for (size_t i = 0; i < max_n; ++i) {
        int32_t v = gv_hnsw_nb_load(&start[i]);
        if (v == (int32_t)to) return;
        if (v < 0) {
            gv_hnsw_nb_store(&start[i], (int32_t)to);
            return;
        }
    }
    for (size_t i = 0; i < max_n; ++i) {
        if (ix->nodes[gv_hnsw_nb_load(&start[i])].deleted) {
            gv_hnsw_nb_store(&start[i], (int32_t)to);
            return;
        }
    }
    hnsw_reselect(ix, from, level, &to, 1);
}

static inline pthread_mutex_t *hnsw_stripe(GV_HNSWIndex *ix, size_t node) {
    return &ix->link_mu[node & (GV_HNSW_LOCK_STRIPES - 1u)].mu;
}

/** add_link under @p from's stripe mutex. */
static void add_link_locked(GV_HNSWIndex *ix, size_t from, size_t to, size_t level) {
    pthread_mutex_t *mu = hnsw_stripe(ix, from);
    pthread_mutex_lock(mu);
    add_link(ix, from, to, level);
    pthread_mutex_unlock(mu);
}

/** @brief 1 when a level-0 neighbour of @p node other than @p skip links back to it. */
static int hnsw_backlinked(const GV_HNSWIndex *ix, size_t node, size_t skip) {
    const int32_t *own = nb_begin(ix, node, 0);
    size_t mx = max_nb_at_level(ix, 0);
    for (size_t i = 0; i < mx; ++i) {
        int32_t y = gv_hnsw_nb_load(&own[i]);
        if (y < 0) break;
        if ((size_t)y == skip || ix->nodes[y].deleted) continue;
        const int32_t *ys = nb_begin(ix, (size_t)y, 0);
        for (size_t j = 0; j < mx; ++j) {
            int32_t v = gv_hnsw_nb_load(&ys[j]);
            if (v < 0) break;
            if ((size_t)v == node) return 1;
        }
    }
    return 0;
}

/**
 * @brief Give @p node an in-edge when concurrent linking left it unreferenced.
 *
 * Nodes linked at the same time cannot see each other, so a neighbour's pruning can
 * drop a newcomer that no sibling links to. The nearest neighbour with room, or with
 * an entry still referenced elsewhere, takes @p node back.
 */
static void hnsw_rescue(GV_HNSWIndex *ix, size_t node) {
    if (node == gv_hnsw_ep_load(ix) || ix->nodes[node].deleted || hnsw_backlinked(ix, node, SIZE_MAX)) return;
    const int32_t *own = nb_begin(ix, node, 0);
    size_t mx = max_nb_at_level(ix, 0);
    for (size_t i = 0; i < mx; ++i) {
        int32_t y = gv_hnsw_nb_load(&own[i]);
        if (y < 0) break;
        if (ix->nodes[y].deleted) continue;
        pthread_mutex_t *mu = hnsw_stripe(ix, (size_t)y);
        pthread_mutex_lock(mu);
        int32_t *ys = nb_begin(ix, (size_t)y, 0);
        size_t victim = SIZE_MAX;
        float worst = -1.0f;
        for (size_t j = 0; j < mx; ++j) {
            int32_t v = gv_hnsw_nb_load(&ys[j]);
            if (v < 0 || v == (int32_t)node) {
                if (v < 0) gv_hnsw_nb_store(&ys[j], (int32_t)node);
                pthread_mutex_unlock(mu);
                return;
            }
            float d = hnsw_cmp(ix, HVEC(ix, (size_t)y), HVEC(ix, (size_t)v), ix->distance_type);
            if (d > worst && hnsw_backlinked(ix, (size_t)v, (size_t)y)) {
                worst = d;
                victim = j;
            }
        }
        if (victim < mx) gv_hnsw_nb_store(&ys[victim], (int32_t)node);
        pthread_mutex_unlock(mu);
        if (victim < mx) return;
    }
}

/** Remove @p target from @p from's level-@p level list, keeping it compact. */
static int hnsw_unlink(GV_HNSWIndex *ix, size_t from, size_t target, size_t level) {
    int32_t *start = nb_begin(ix, from, level);
    size_t max_n = max_nb_at_level(ix, level);
    size_t w = 0, i = 0;
    int found = 0;
    for (; i < max_n; ++i) {
        int32_t v = gv_hnsw_nb_load(&start[i]);
        if (v < 0) break;
        if ((size_t)v == target) { found = 1; continue; }
        gv_hnsw_nb_store(&start[w++], v);
    }
    for (; w < i; ++w) gv_hnsw_nb_store(&start[w], -1);
    return found;
}

/** Link @p node into every layer up to min(its level, ep level), entering at @p ep. */
static int hnsw_connect(GV_HNSWIndex *ix, size_t node, size_t ep) {
    const float *nv = HVEC(ix, node);
    size_t level = ix->nodes[node].level;
    size_t ep_level = ix->nodes[ep].level;
    size_t efc = __atomic_load_n(&ix->efConstruction, __ATOMIC_RELAXED);
    ts_scratch_register();
    GV_HNSWScratch *s = &ts_scratch;
    if (hnsw_scratch_reserve(s, ix->count, efc) != 0) return -1;
    HQuery hq = {.index = ix, .q = nv, .dt = ix->distance_type, .exclude = node};
    hq.sqq = hnsw_sq_query(ix, s, nv);
    size_t cur = (ep_level > level) ? hnsw_greedy(ix, nv, ix->distance_type, ep, level) : ep;
    size_t top = level < ep_level ? level : ep_level;
    size_t sel[2 * GV_HNSW_MAX_M];

    GV_HNSWPair *seeds = s->aux;
    seeds[0].id = cur;
    seeds[0].d = hq_dist(&hq, cur);
    size_t nseeds = 1;
    for (size_t lc = top + 1; lc-- > 0; ) {
        size_t rn = 0;
        if (hq.sqq && lc < top)
            for (size_t i = 0; i < nseeds; ++i) seeds[i].d = hq_dist(&hq, seeds[i].id);
        if (hnsw_search_layer(&hq, s, lc, seeds, nseeds, efc, &rn) != 0) return -1;
        if (rn == 0) continue;
        memcpy(seeds, s->res, rn * sizeof(GV_HNSWPair));
        nseeds = rn;
        if (hq.sqq) hnsw_exact(ix, nv, seeds, nseeds);
        qsort(seeds, nseeds, sizeof(GV_HNSWPair), pair_cmp);
        size_t max_n = max_nb_at_level(ix, lc);
        size_t sn = hnsw_select(ix, seeds, nseeds, ix->M < max_n ? ix->M : max_n, node, sel);
        int32_t *start = nb_begin(ix, node, lc);
        pthread_mutex_t *mu = hnsw_stripe(ix, node);
        pthread_mutex_lock(mu);
        if (gv_hnsw_nb_load(&start[0]) < 0) {
            for (size_t i = 0; i < max_n; ++i) gv_hnsw_nb_store(&start[i], i < sn ? (int32_t)sel[i] : -1);
        } else {
            hnsw_reselect(ix, node, lc, sel, sn);
        }
        pthread_mutex_unlock(mu);
        for (size_t i = 0; i < sn; ++i) add_link_locked(ix, sel[i], node, lc);
    }
    return 0;
}

/** @brief Level cap the geometric level draw for @p M stays under for up to INT32_MAX nodes. */
static size_t hnsw_auto_max_level(size_t M) {
    double per = log((double)(M < 2 ? 2 : M));
    size_t lv = (size_t)ceil(log((double)INT32_MAX) / per) + 1;
    return lv > GV_HNSW_MAX_LEVEL ? GV_HNSW_MAX_LEVEL : lv;
}

void *gv_hnsw_create(size_t dimension, const GV_HNSWConfig *config, GV_SoAStorage *soa_storage) {
    if (dimension == 0 || dimension > SIZE_MAX / sizeof(float)) return NULL;

    GV_HNSWIndex *index = (GV_HNSWIndex *)gv_calloc(1, sizeof(GV_HNSWIndex));
    if (!index) return NULL;

    index->dimension = dimension;
    index->l2sq = gv_l2sq_kernel(dimension);
    index->M = (config && config->M > 0) ? config->M : 16;
    if (index->M > GV_HNSW_MAX_M) index->M = GV_HNSW_MAX_M;
    index->efConstruction = (config && config->efConstruction > 0) ? config->efConstruction : 200;
    if (index->efConstruction > GV_HNSW_MAX_EF) index->efConstruction = GV_HNSW_MAX_EF;
    index->efSearch = (config && config->efSearch > 0) ? config->efSearch : 50;
    if (index->efSearch > GV_HNSW_MAX_EF) index->efSearch = GV_HNSW_MAX_EF;
    index->maxLevel = (config && config->maxLevel > 0) ? config->maxLevel : hnsw_auto_max_level(index->M);
    if (index->maxLevel > GV_HNSW_MAX_LEVEL) index->maxLevel = GV_HNSW_MAX_LEVEL;
    index->use_binary_quant = (config && config->use_binary_quant) ? 1 : 0;
    index->quant_rerank = (config && config->quant_rerank > 0) ? config->quant_rerank : 0;
    index->use_acorn = (config && config->use_acorn) ? 1 : 0;
    index->acorn_hops = (config && config->acorn_hops > 0 && config->acorn_hops <= 2) ? config->acorn_hops : 1;
    index->distance_type = config ? config->distance_type : GV_DISTANCE_EUCLIDEAN;
    if ((unsigned)index->distance_type > (unsigned)GV_DISTANCE_JACCARD) index->distance_type = GV_DISTANCE_EUCLIDEAN;
    index->sq_mode = config ? config->sq8 : 0;
    index->sq_kernel = gv_sq8_kernel();
    index->rand_seed = 0x9e3779b9u; /* fixed: identical inserts build identical graphs */
    index->entry_point = SIZE_MAX;
    index->count = 0;
    index->nodes_capacity = 1024;

    index->nodes = (GV_HNSWNode *)gv_calloc(index->nodes_capacity, sizeof(GV_HNSWNode));
    if (!index->nodes) { gv_free(index); return NULL; }

    index->max_level_alloc = index->maxLevel + 1;
    index->cum_nb_per_level = (size_t *)gv_calloc(index->max_level_alloc + 1, sizeof(size_t));
    if (!index->cum_nb_per_level) { gv_free(index->nodes); gv_free(index); return NULL; }
    build_cum_nb_per_level(index);

    size_t nb_per_node_l0 = 2 * index->M;
    index->neighbors_capacity = index->nodes_capacity * nb_per_node_l0;
    index->neighbors_size = 0;
    index->neighbors = (int32_t *)gv_alloc(index->neighbors_capacity * sizeof(int32_t));
    index->offsets = (size_t *)gv_calloc(index->nodes_capacity, sizeof(size_t));
    if (!index->neighbors || !index->offsets) {
        gv_free(index->neighbors); gv_free(index->offsets);
        gv_free(index->cum_nb_per_level); gv_free(index->nodes); gv_free(index);
        return NULL;
    }
    memset(index->neighbors, 0xFF, index->neighbors_capacity * sizeof(int32_t));

    index->link_mu = (GV_HNSWStripe *)gv_aligned_alloc(GV_HNSW_LOCK_STRIPES * sizeof(GV_HNSWStripe), 64);
    if (!index->link_mu) {
        gv_free(index->neighbors); gv_free(index->offsets);
        gv_free(index->cum_nb_per_level); gv_free(index->nodes); gv_free(index);
        return NULL;
    }
    for (size_t i = 0; i < GV_HNSW_LOCK_STRIPES; ++i) pthread_mutex_init(&index->link_mu[i].mu, NULL);
    pthread_mutex_init(&index->ep_mu, NULL);

    if (soa_storage) {
        index->soa_storage = soa_storage;
        index->soa_storage_owned = 0;
    } else {
        index->soa_storage = soa_storage_create(dimension, 1024);
        if (!index->soa_storage) {
            gv_hnsw_destroy(index);
            return NULL;
        }
        index->soa_storage_owned = 1;
    }
    return index;
}

void gv_hnsw_set_ef_construction(void *index_ptr, size_t ef) {
    if (!index_ptr || ef == 0) return;
    if (ef > GV_HNSW_MAX_EF) ef = GV_HNSW_MAX_EF;
    __atomic_store_n(&((GV_HNSWIndex *)index_ptr)->efConstruction, ef, __ATOMIC_RELAXED);
}
void gv_hnsw_set_ef_search(void *index_ptr, size_t ef) {
    if (!index_ptr || ef == 0) return;
    if (ef > GV_HNSW_MAX_EF) ef = GV_HNSW_MAX_EF;
    __atomic_store_n(&((GV_HNSWIndex *)index_ptr)->efSearch, ef, __ATOMIC_RELAXED);
}
size_t gv_hnsw_get_ef_search(const void *index_ptr) {
    return index_ptr ? __atomic_load_n(&((const GV_HNSWIndex *)index_ptr)->efSearch, __ATOMIC_RELAXED) : 0;
}
size_t gv_hnsw_get_ef_construction(const void *index_ptr) {
    return index_ptr ? __atomic_load_n(&((const GV_HNSWIndex *)index_ptr)->efConstruction, __ATOMIC_RELAXED) : 0;
}

int gv_hnsw_get_config(const void *index_ptr, GV_HNSWConfig *out) {
    const GV_HNSWIndex *index = (const GV_HNSWIndex *)index_ptr;
    if (!index || !out) return -1;
    out->M = index->M;
    out->efConstruction = __atomic_load_n(&index->efConstruction, __ATOMIC_RELAXED);
    out->efSearch = __atomic_load_n(&index->efSearch, __ATOMIC_RELAXED);
    out->maxLevel = index->maxLevel;
    out->use_binary_quant = index->use_binary_quant;
    out->quant_rerank = index->quant_rerank;
    out->use_acorn = index->use_acorn;
    out->acorn_hops = index->acorn_hops;
    out->distance_type = index->distance_type;
    out->sq8 = index->sq_mode;
    return 0;
}

/** Grow the node arrays to hold at least @p total nodes. */
static int hnsw_grow_nodes(GV_HNSWIndex *index, size_t total) {
    if (total <= index->nodes_capacity) return 0;
    if (total > (size_t)INT32_MAX) return -1;
    size_t new_cap = total + (total >> 2);
    if (new_cap > (size_t)INT32_MAX) new_cap = (size_t)INT32_MAX;
    GV_HNSWNode *new_nodes = (GV_HNSWNode *)gv_realloc(index->nodes, new_cap * sizeof(GV_HNSWNode));
    if (!new_nodes) return -1;
    memset(new_nodes + index->nodes_capacity, 0, (new_cap - index->nodes_capacity) * sizeof(GV_HNSWNode));
    index->nodes = new_nodes;
    size_t *new_off = (size_t *)gv_realloc(index->offsets, new_cap * sizeof(size_t));
    if (!new_off) return -1;
    index->offsets = new_off;
    if (index->sq) {
        uint8_t *nsq = (uint8_t *)gv_realloc(index->sq, new_cap * index->dimension);
        if (!nsq) return -1;
        index->sq = nsq;
    }
    index->nodes_capacity = new_cap;
    return 0;
}

int gv_hnsw_reserve(void *index_ptr, size_t n) {
    if (!index_ptr || n == 0) return -1;
    GV_HNSWIndex *index = (GV_HNSWIndex *)index_ptr;
    if (n > (size_t)INT32_MAX - index->count) return -1;
    size_t total = index->count + n;
    if (hnsw_grow_nodes(index, total) != 0) return -1;

    size_t nb_per_node = 2 * index->M;
    size_t nb_needed = index->neighbors_size + n * nb_per_node;
    if (nb_needed > index->neighbors_capacity) {
        size_t new_cap = nb_needed + (nb_needed >> 2);
        int32_t *new_nb = (int32_t *)gv_realloc(index->neighbors, new_cap * sizeof(int32_t));
        if (!new_nb) return -1;
        memset(new_nb + index->neighbors_capacity, 0xFF, (new_cap - index->neighbors_capacity) * sizeof(int32_t));
        index->neighbors = new_nb;
        index->neighbors_capacity = new_cap;
    }

    if (index->soa_storage_owned && index->soa_storage) {
        if (total > index->soa_storage->capacity) {
            size_t new_cap = total + (total >> 2);
            if (soa_storage_reserve(index->soa_storage, new_cap) != 0) return -1;
        }
    }
    return 0;
}

static int alloc_node_neighbors(GV_HNSWIndex *index, size_t node_idx, size_t level) {
    size_t slots_needed = nb_slots_for_level(index, level);
    size_t offset = index->neighbors_size;
    size_t new_size = offset + slots_needed;

    if (new_size > index->neighbors_capacity) {
        size_t new_cap = index->neighbors_capacity * 2;
        if (new_cap < new_size) new_cap = new_size;
        int32_t *new_nb = (int32_t *)gv_realloc(index->neighbors, new_cap * sizeof(int32_t));
        if (!new_nb) return -1;
        memset(new_nb + index->neighbors_capacity, 0xFF, (new_cap - index->neighbors_capacity) * sizeof(int32_t));
        index->neighbors = new_nb;
        index->neighbors_capacity = new_cap;
    }
    memset(index->neighbors + offset, 0xFF, slots_needed * sizeof(int32_t));
    index->offsets[node_idx] = offset;
    index->neighbors_size = new_size;
    return 0;
}

/** Record that storage row vi is held by node so delete can find it in O(1). */
static int hnsw_map_vec(GV_HNSWIndex *index, size_t vi, size_t node) {
    if (vi >= index->node_of_vec_cap) {
        size_t nc = index->node_of_vec_cap ? index->node_of_vec_cap : 1024;
        while (nc <= vi) nc *= 2;
        size_t *nm = (size_t *)gv_realloc(index->node_of_vec, nc * sizeof(size_t));
        if (!nm) return -1;
        memset(nm + index->node_of_vec_cap, 0xFF, (nc - index->node_of_vec_cap) * sizeof(size_t));
        index->node_of_vec = nm;
        index->node_of_vec_cap = nc;
    }
    index->node_of_vec[vi] = node;
    return 0;
}

#define GV_HNSW_SQ_TRAIN 4096u
#define GV_HNSW_SQ_SAMPLE 65536u
#define GV_HNSW_SQ_MIN_DIM 64u

/** @brief 1 when @p ix should walk its graph on 8-bit codes. */
static int hnsw_sq_wanted(const GV_HNSWIndex *ix) {
    if (ix->sq_mode < 0 || ix->use_binary_quant || ix->distance_type != GV_DISTANCE_EUCLIDEAN) return 0;
    return ix->sq_mode > 0 || ix->dimension >= GV_HNSW_SQ_MIN_DIM;
}

/** @brief Write node @p node's code from its float vector. */
static void hnsw_sq_encode(GV_HNSWIndex *ix, size_t node) {
    const float *v = HVEC(ix, node);
    uint8_t *c = ix->sq + node * ix->dimension;
    for (size_t j = 0; j < ix->dimension; ++j) {
        float x = (v[j] - ix->sq_lo[j]) * ix->sq_inv[j] + 0.5f;
        c[j] = x <= 0.0f ? 0 : x >= 255.0f ? 255 : (uint8_t)x;
    }
}

typedef struct {
    GV_HNSWIndex *ix;
    size_t from, to;
} SQRange;

/** @brief Encode a node range on a worker thread. */
static void *hnsw_sq_encode_run(void *arg) {
    SQRange *r = (SQRange *)arg;
    for (size_t i = r->from; i < r->to; ++i) hnsw_sq_encode(r->ix, i);
    return NULL;
}

/** @brief Install codes with origin @p lo and scale @p inv (dim floats each, taken), encode every node, then publish. */
static int hnsw_sq_apply(GV_HNSWIndex *ix, float *lo) {
    size_t dim = ix->dimension, n = ix->count;
    uint8_t *sq = (uint8_t *)gv_alloc((ix->nodes_capacity ? ix->nodes_capacity : 1) * dim);
    if (!sq) {
        gv_free(lo);
        return -1;
    }
    float *inv = lo + dim, *w = lo + 2 * dim;
    for (size_t j = 0; j < dim; ++j) {
        if (!isfinite(lo[j]) || !isfinite(inv[j]) || inv[j] < 0.0f) lo[j] = inv[j] = 0.0f;
        w[j] = inv[j] > 0.0f ? 1.0f / (inv[j] * inv[j]) : 0.0f;
    }
    gv_free(ix->sq);
    gv_free(ix->sq_lo);
    ix->sq = sq;
    ix->sq_lo = lo;
    ix->sq_inv = inv;
    ix->sq_w = w;
    size_t threads = n >= GV_HNSW_SQ_SAMPLE ? 8 : 1;
    pthread_t th[8];
    SQRange rg[8];
    size_t spawned = 0;
    for (size_t t = 0; t < threads; ++t) rg[t] = (SQRange){ix, n * t / threads, n * (t + 1) / threads};
    for (size_t t = 1; t < threads; ++t) {
        if (pthread_create(&th[spawned], NULL, hnsw_sq_encode_run, &rg[t]) == 0) spawned++;
        else hnsw_sq_encode_run(&rg[t]);
    }
    hnsw_sq_encode_run(&rg[0]);
    for (size_t t = 0; t < spawned; ++t) pthread_join(th[t], NULL);
    __atomic_store_n(&ix->sq_ready, 1, __ATOMIC_RELEASE);
    return 0;
}

/** @brief Fit per-dimension code ranges on a node sample and install them. */
static int hnsw_sq_train(GV_HNSWIndex *ix) {
    size_t dim = ix->dimension, n = ix->count;
    if (n == 0 || !hnsw_sq_wanted(ix)) return 0;
    float *lo = (float *)gv_alloc(3 * dim * sizeof(float));
    float *hi = (float *)gv_alloc(dim * sizeof(float));
    if (!lo || !hi) {
        gv_free(lo);
        gv_free(hi);
        return -1;
    }
    for (size_t j = 0; j < dim; ++j) {
        lo[j] = INFINITY;
        hi[j] = -INFINITY;
    }
    size_t step = n > GV_HNSW_SQ_SAMPLE ? n / GV_HNSW_SQ_SAMPLE : 1;
    for (size_t i = 0; i < n; i += step) {
        const float *v = HVEC(ix, i);
        for (size_t j = 0; j < dim; ++j) {
            if (!isfinite(v[j])) continue;
            if (v[j] < lo[j]) lo[j] = v[j];
            if (v[j] > hi[j]) hi[j] = v[j];
        }
    }
    float *inv = lo + dim;
    for (size_t j = 0; j < dim; ++j) {
        float span = hi[j] - lo[j];
        inv[j] = isfinite(span) && span > 0.0f ? 255.0f / span : 0.0f;
        if (!isfinite(lo[j])) lo[j] = 0.0f;
    }
    gv_free(hi);
    return hnsw_sq_apply(ix, lo);
}

/** Initialise node @p node_idx for storage row @p vi at @p level (no links yet). */
static int hnsw_init_node(GV_HNSWIndex *index, size_t node_idx, size_t vi, size_t level) {
    index->nodes[node_idx].vector_index = vi;
    index->nodes[node_idx].vec = soa_storage_get_data(index->soa_storage, vi);
    index->nodes[node_idx].binary_vector = NULL;
    index->nodes[node_idx].level = level;
    index->nodes[node_idx].deleted = 0;
    if (index->nodes[node_idx].vec == NULL) return -1;
    if (index->sq_ready) hnsw_sq_encode(index, node_idx);
    if (index->use_binary_quant) {
        index->nodes[node_idx].binary_vector = binary_quantize(index->nodes[node_idx].vec, index->dimension);
        if (!index->nodes[node_idx].binary_vector) return -1;
    }
    if (hnsw_map_vec(index, vi, node_idx) != 0 || alloc_node_neighbors(index, node_idx, level) != 0) {
        if (vi < index->node_of_vec_cap) index->node_of_vec[vi] = SIZE_MAX;
        if (index->nodes[node_idx].binary_vector) binary_vector_destroy(index->nodes[node_idx].binary_vector);
        index->nodes[node_idx].binary_vector = NULL;
        return -1;
    }
    return 0;
}

/** @brief Lower the watermark below which every node is linked to at most @p node. */
static void hnsw_floor_lower(GV_HNSWIndex *ix, size_t node) {
    size_t cur = __atomic_load_n(&ix->link_floor, __ATOMIC_RELAXED);
    while (node < cur &&
           !__atomic_compare_exchange_n(&ix->link_floor, &cur, node, 1, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {
    }
}

/** @brief Raise the link watermark past every node that is now linked. */
static void hnsw_floor_advance(GV_HNSWIndex *ix) {
    size_t cur = __atomic_load_n(&ix->link_floor, __ATOMIC_ACQUIRE);
    size_t f = cur;
    while (f < ix->count && __atomic_load_n(&ix->nodes[f].link_state, __ATOMIC_ACQUIRE) == GV_HNSW_LINKED) ++f;
    while (f > cur &&
           !__atomic_compare_exchange_n(&ix->link_floor, &cur, f, 1, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {
    }
}

/** Allocate an unlinked node for storage row @p vector_index; the first node becomes the entry point. */
static int hnsw_reserve_node(GV_HNSWIndex *index, size_t vector_index, size_t *out_node) {
    size_t level = calculate_level(index);
    size_t node_idx = index->count;

    if (hnsw_grow_nodes(index, node_idx + 1) != 0 ||
        hnsw_init_node(index, node_idx, vector_index, level) != 0) {
        soa_storage_mark_deleted(index->soa_storage, vector_index);
        return -1;
    }
    if (index->entry_point == SIZE_MAX) {
        index->nodes[node_idx].link_state = GV_HNSW_LINKED;
        gv_hnsw_ep_store(index, node_idx);
    } else {
        index->nodes[node_idx].link_state = GV_HNSW_PENDING;
        __atomic_add_fetch(&index->n_unlinked, 1, __ATOMIC_RELAXED);
        hnsw_floor_lower(index, node_idx);
    }
    index->count = node_idx + 1;
    *out_node = node_idx;
    if (!index->sq_ready && index->count >= GV_HNSW_SQ_TRAIN) (void)hnsw_sq_train(index);
    return 0;
}

/** Publish the final link state of a claimed node (release pairs with hnsw_wait_linked). */
static void hnsw_finish_link(GV_HNSWIndex *ix, size_t node, int ok) {
    if (ok) {
        __atomic_store_n(&ix->nodes[node].link_state, (uint8_t)GV_HNSW_LINKED, __ATOMIC_RELEASE);
        __atomic_sub_fetch(&ix->n_unlinked, 1, __ATOMIC_RELEASE);
    } else {
        __atomic_add_fetch(&ix->n_link_failed, 1, __ATOMIC_RELAXED);
        __atomic_store_n(&ix->nodes[node].link_state, (uint8_t)GV_HNSW_LINK_FAILED, __ATOMIC_RELEASE);
    }
}

/** Link a node this thread claimed (state LINKING); shared access suffices. */
static int hnsw_link_claimed(GV_HNSWIndex *ix, size_t node) {
    if (ix->nodes[node].deleted) return 0;
    size_t level = ix->nodes[node].level;
    size_t ep = gv_hnsw_ep_load(ix);
    int hold = 0;
    if (ep == SIZE_MAX || ep == node || level > ix->nodes[ep].level) {
        pthread_mutex_lock(&ix->ep_mu);
        hold = 1;
        ep = gv_hnsw_ep_load(ix);
        if (ep == SIZE_MAX || ep == node) {
            gv_hnsw_ep_store(ix, node);
            pthread_mutex_unlock(&ix->ep_mu);
            return 0;
        }
        if (level <= ix->nodes[ep].level) {
            pthread_mutex_unlock(&ix->ep_mu);
            hold = 0;
        }
    }
    int rc = hnsw_connect(ix, node, ep);
    if (hold) {
        if (rc == 0) gv_hnsw_ep_store(ix, node);
        pthread_mutex_unlock(&ix->ep_mu);
    }
    return rc;
}

/** Claim @p node if it is PENDING or LINK_FAILED; returns 1 when this thread now owns it. */
static int hnsw_try_claim(GV_HNSWIndex *ix, size_t node) {
    uint8_t *st = &ix->nodes[node].link_state;
    uint8_t cur = __atomic_load_n(st, __ATOMIC_ACQUIRE);
    while (cur == GV_HNSW_PENDING || cur == GV_HNSW_LINK_FAILED) {
        if (__atomic_compare_exchange_n(st, &cur, (uint8_t)GV_HNSW_LINKING, 0,
                                        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            if (cur == GV_HNSW_LINK_FAILED) __atomic_sub_fetch(&ix->n_link_failed, 1, __ATOMIC_RELAXED);
            return 1;
        }
    }
    return 0;
}

/** Spin (yielding) until another thread's claim on @p node is released. */
static void hnsw_wait_linked(GV_HNSWIndex *ix, size_t node) {
    while (__atomic_load_n(&ix->nodes[node].link_state, __ATOMIC_ACQUIRE) == GV_HNSW_LINKING) {
        sched_yield();
    }
}

/** Claim, link and publish one node; with @p wait, also wait out another thread's claim. */
static int hnsw_link_node(GV_HNSWIndex *ix, size_t node, int wait) {
    if (hnsw_try_claim(ix, node)) {
        int rc = hnsw_link_claimed(ix, node);
        hnsw_finish_link(ix, node, rc == 0);
        return rc;
    }
    if (wait) hnsw_wait_linked(ix, node);
    return 0;
}

/** Link every unlinked node; with @p wait, also wait for nodes other threads are linking. */
static int hnsw_link_all(GV_HNSWIndex *ix, int wait) {
    int rc = 0;
    if (__atomic_load_n(&ix->n_unlinked, __ATOMIC_ACQUIRE) == 0) return 0;
    for (size_t i = 0; i < ix->count; ++i) {
        if (__atomic_load_n(&ix->nodes[i].link_state, __ATOMIC_RELAXED) == GV_HNSW_LINKED) continue;
        if (hnsw_link_node(ix, i, wait) != 0) rc = -1;
    }
    return rc;
}

/** Single-call insert for exclusive callers: a failed link leaves an unreachable tombstone. */
static int hnsw_insert_impl(GV_HNSWIndex *index, size_t vector_index) {
    size_t node = 0;
    if (hnsw_reserve_node(index, vector_index, &node) != 0) return -1;
    if (hnsw_link_node(index, node, 0) == 0) {
        hnsw_floor_advance(index);
        return 0;
    }
    index->nodes[node].deleted = 1;
    index->nodes[node].link_state = GV_HNSW_LINKED;
    __atomic_sub_fetch(&index->n_unlinked, 1, __ATOMIC_RELAXED);
    __atomic_sub_fetch(&index->n_link_failed, 1, __ATOMIC_RELAXED);
    soa_storage_mark_deleted(index->soa_storage, vector_index);
    hnsw_floor_advance(index);
    return -1;
}

/** Append @p vector's row (taking its metadata on success); returns the row or SIZE_MAX. */
static size_t hnsw_add_row(GV_HNSWIndex *index, GV_Vector *vector) {
    GV_Metadata *metadata = vector->metadata;
    vector->metadata = NULL;
    size_t vector_index = soa_storage_add(index->soa_storage, vector->data, metadata);
    if (vector_index == (size_t)-1) { vector->metadata = metadata; return SIZE_MAX; }
    return vector_index;
}

int gv_hnsw_insert(void *index_ptr, GV_Vector *vector) {
    if (!index_ptr || !vector) return -1;
    GV_HNSWIndex *index = (GV_HNSWIndex *)index_ptr;
    if (vector->dimension != index->dimension) return -1;
    size_t vector_index = hnsw_add_row(index, vector);
    if (vector_index == SIZE_MAX) return -1;
    return hnsw_insert_impl(index, vector_index);
}

int gv_hnsw_insert_raw(void *index_ptr, const float *data, size_t dimension) {
    if (!index_ptr || !data || dimension == 0) return -1;
    GV_HNSWIndex *index = (GV_HNSWIndex *)index_ptr;
    if (dimension != index->dimension) return -1;

    size_t vector_index = soa_storage_add(index->soa_storage, data, NULL);
    if (vector_index == (size_t)-1) return -1;

    return hnsw_insert_impl(index, vector_index);
}

int gv_hnsw_insert_deferred(void *index_ptr, GV_Vector *vector, size_t *out_vector_index) {
    if (!index_ptr || !vector || !vector->data) return -1;
    GV_HNSWIndex *index = (GV_HNSWIndex *)index_ptr;
    if (vector->dimension != index->dimension) return -1;
    size_t vector_index = hnsw_add_row(index, vector);
    if (vector_index == SIZE_MAX) return -1;
    size_t node = 0;
    if (hnsw_reserve_node(index, vector_index, &node) != 0) return -1;
    if (out_vector_index) *out_vector_index = vector_index;
    return 0;
}

int gv_hnsw_link_vector(void *index_ptr, size_t vector_index) {
    GV_HNSWIndex *index = (GV_HNSWIndex *)index_ptr;
    if (!index) return -1;
    if (vector_index >= index->node_of_vec_cap) return 0;
    size_t node = index->node_of_vec[vector_index];
    if (node >= index->count || index->nodes[node].vector_index != vector_index) return 0;
    int rc = hnsw_link_node(index, node, 1);
    if (__atomic_load_n(&index->n_link_failed, __ATOMIC_RELAXED) > 0) (void)hnsw_link_all(index, 0);
    hnsw_floor_advance(index);
    return rc;
}

int gv_hnsw_link_pending(void *index_ptr) {
    if (!index_ptr) return -1;
    int rc = hnsw_link_all((GV_HNSWIndex *)index_ptr, 1);
    hnsw_floor_advance((GV_HNSWIndex *)index_ptr);
    return rc;
}

/** Linked-node count below which linking stays serial, so early nodes never race over a near-empty graph. */
#define GV_HNSW_SERIAL_SEED 1024u

typedef struct {
    GV_HNSWIndex *ix;
    const size_t *vecs;
    size_t n;
    size_t next;
    int failed;
    int rescue;
} LinkJob;

/** Link worker: pulls the next storage row (or node, when @c vecs is NULL) off a shared counter. */
static void *link_worker(void *arg) {
    LinkJob *j = (LinkJob *)arg;
    for (;;) {
        size_t i = __atomic_fetch_add(&j->next, 1, __ATOMIC_RELAXED);
        if (i >= j->n) break;
        size_t node = i;
        if (j->vecs != NULL) {
            size_t vi = j->vecs[i];
            if (vi >= j->ix->node_of_vec_cap) continue;
            node = j->ix->node_of_vec[vi];
            if (node >= j->ix->count || j->ix->nodes[node].vector_index != vi) continue;
        }
        if (j->rescue) {
            if (__atomic_load_n(&j->ix->nodes[node].link_state, __ATOMIC_ACQUIRE) == GV_HNSW_LINKED)
                hnsw_rescue(j->ix, node);
            continue;
        }
        if (__atomic_load_n(&j->ix->nodes[node].link_state, __ATOMIC_ACQUIRE) == GV_HNSW_LINKED) continue;
        if (hnsw_link_node(j->ix, node, 1) != 0) __atomic_store_n(&j->failed, 1, __ATOMIC_RELAXED);
    }
    return NULL;
}

/** @brief Process the next item of @p job on the calling thread. */
static void link_job_run_one(LinkJob *job) {
    size_t end = job->n, at = job->next;
    job->n = at + 1;
    link_worker(job);
    job->n = end;
    job->next = at + 1;
}

/** @brief Run @p job on up to @p num_threads threads (0 = one per CPU), at most one per 16 items. */
static void link_job_run(LinkJob *job, size_t num_threads) {
    if (num_threads == 0) {
        long c = sysconf(_SC_NPROCESSORS_ONLN);
        num_threads = c > 0 ? (size_t)c : 1;
    }
    if (num_threads > 64) num_threads = 64;
    if (num_threads > job->n / 16) num_threads = job->n / 16;
    pthread_t th[64];
    size_t spawned = 0;
    for (size_t t = 1; t < num_threads; ++t) {
        if (pthread_create(&th[spawned], NULL, link_worker, job) != 0) break;
        spawned++;
    }
    link_worker(job);
    for (size_t t = 0; t < spawned; ++t) pthread_join(th[t], NULL);
}

int gv_hnsw_link_vectors(void *index_ptr, const size_t *vector_indices, size_t n, size_t num_threads) {
    GV_HNSWIndex *ix = (GV_HNSWIndex *)index_ptr;
    if (!ix) return -1;
    LinkJob job = {.ix = ix, .vecs = vector_indices, .n = vector_indices ? n : ix->count};
    while (job.next < job.n && ix->count - __atomic_load_n(&ix->n_unlinked, __ATOMIC_ACQUIRE) < GV_HNSW_SERIAL_SEED)
        link_job_run_one(&job);
    link_job_run(&job, num_threads);
    if (__atomic_load_n(&ix->n_link_failed, __ATOMIC_RELAXED) > 0) (void)hnsw_link_all(ix, 0);
    LinkJob fix = {.ix = ix, .vecs = job.vecs, .n = job.n, .rescue = 1};
    link_job_run(&fix, num_threads);
    hnsw_floor_advance(ix);
    return job.failed ? -1 : 0;
}

size_t gv_hnsw_link_some(void *index_ptr, size_t budget, size_t num_threads) {
    GV_HNSWIndex *ix = (GV_HNSWIndex *)index_ptr;
    if (!ix || budget == 0 || __atomic_load_n(&ix->n_unlinked, __ATOMIC_ACQUIRE) == 0) return 0;
    size_t *vecs = (size_t *)gv_alloc(budget * sizeof(size_t));
    if (!vecs) return 0;
    size_t floor = __atomic_load_n(&ix->link_floor, __ATOMIC_ACQUIRE), m = 0;
    for (size_t i = floor; i < ix->count && m < budget; ++i) {
        uint8_t st = __atomic_load_n(&ix->nodes[i].link_state, __ATOMIC_ACQUIRE);
        if (st == GV_HNSW_PENDING || st == GV_HNSW_LINK_FAILED) vecs[m++] = ix->nodes[i].vector_index;
    }
    if (m > 0) (void)gv_hnsw_link_vectors(ix, vecs, m, num_threads);
    else hnsw_floor_advance(ix);
    gv_free(vecs);
    return m;
}

/** @brief Scan every node at or above the link watermark directly, so rows awaiting links or rescue are found exactly. */
static void hnsw_scan_unlinked(const HQuery *hq, GV_HNSWScratch *s, size_t ef, size_t *rn) {
    const GV_HNSWIndex *ix = hq->index;
    size_t ids[64];
    float ds[64];
    size_t m = 0;
    for (size_t i = __atomic_load_n(&ix->link_floor, __ATOMIC_ACQUIRE); i < ix->count; ++i) {
        if (s->visited[i] == s->epoch || !hq_eligible(hq, i)) continue;
        s->visited[i] = s->epoch;
        ids[m++] = i;
        if (m == 64) {
            hq_dist_many(hq, ids, m, ds);
            for (size_t j = 0; j < m; ++j) res_push(s->res, rn, ef, ids[j], ds[j]);
            m = 0;
        }
    }
    if (m > 0) {
        hq_dist_many(hq, ids, m, ds);
        for (size_t j = 0; j < m; ++j) res_push(s->res, rn, ef, ids[j], ds[j]);
    }
}

size_t gv_hnsw_unlinked_count(const void *index_ptr) {
    if (!index_ptr) return 0;
    return __atomic_load_n(&((const GV_HNSWIndex *)index_ptr)->n_unlinked, __ATOMIC_ACQUIRE);
}

typedef struct {
    const HQuery *hq;
    GV_HNSWScratch *s;
    size_t *rn;
    size_t cap;
} HBrute;

static int hnsw_brute_visit(uint64_t id, void *ctx) {
    HBrute *b = (HBrute *)ctx;
    const GV_HNSWIndex *ix = b->hq->index;
    if (id >= ix->node_of_vec_cap) return 0;
    size_t node = ix->node_of_vec[id];
    if (node >= ix->count || ix->nodes[node].vector_index != id) return 0;
    if (!hq_eligible(b->hq, node)) return 0;
    float d = hnsw_cmp(ix, b->hq->q, HVEC(ix, node), b->hq->dt);
    res_push(b->s->res, b->rn, b->cap, node, d);
    return 0;
}

static void hnsw_free_results(GV_SearchResult *results, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (results[i].vector) vector_destroy((GV_Vector *)results[i].vector);
        results[i].vector = NULL;
    }
}

int gv_hnsw_knn_internal(GV_HNSWIndex *index, const float *query, size_t k, size_t ef,
                         GV_DistanceType distance_type, const GV_IdBitmap *allowed,
                         const char *filter_key, const char *filter_value,
                         int out_mode, GV_SearchResult *results) {
    if (!index || !query || !results) return -1;
    if ((unsigned)distance_type > (unsigned)GV_DISTANCE_JACCARD) return -1;
    if (k == 0) return 0;
    memset(results, 0, k * sizeof(GV_SearchResult));
    size_t entry = gv_hnsw_ep_load(index);
    if (index->count == 0) return 0;

    if (ef == 0) ef = gv_search_override_ef() ? gv_search_override_ef() : __atomic_load_n(&index->efSearch, __ATOMIC_RELAXED);
    if ((filter_key || allowed) && index->use_acorn) {
        size_t factor = index->acorn_hops + 1;
        if (factor > 3) factor = 3;
        if (ef <= GV_HNSW_MAX_EF / factor) ef *= factor;
    }
    if (ef < k) ef = k;

    ts_scratch_register();
    GV_HNSWScratch *s = &ts_scratch;
    if (hnsw_scratch_reserve(s, index->count, ef) != 0) return -1;

    HQuery hq = {.index = index, .q = query, .dt = distance_type, .allowed = allowed,
                 .fkey = filter_key, .fval = filter_value, .exclude = SIZE_MAX,
                 .acorn = (filter_key || allowed) && index->use_acorn};
    GV_BinaryVector *qbin = NULL;
    int exact = 1;
    size_t rn = 0;

    if (allowed && gv_id_bitmap_cardinality(allowed) <= (uint64_t)ef * 2 * index->M) {
        HBrute b = {.hq = &hq, .s = s, .rn = &rn, .cap = ef};
        gv_id_bitmap_iterate(allowed, hnsw_brute_visit, &b);
    } else if (entry == SIZE_MAX) {
        hnsw_scratch_next_epoch(s);
        hnsw_scan_unlinked(&hq, s, ef, &rn);
    } else {
        size_t cur = hnsw_greedy(index, query, distance_type, entry, 0);
        if (distance_type == index->distance_type) hq.sqq = hnsw_sq_query(index, s, query);
        if (hq.sqq) exact = 0;
        if (index->use_binary_quant) {
            qbin = binary_quantize(query, index->dimension);
            if (!qbin) return -1;
            hq.qbin = qbin;
            exact = 0;
        }
        GV_HNSWPair seed = {.d = hq_dist(&hq, cur), .id = cur};
        if (hnsw_search_layer(&hq, s, 0, &seed, 1, ef, &rn) != 0) {
            if (qbin) binary_vector_destroy(qbin);
            return -1;
        }
        if (__atomic_load_n(&index->link_floor, __ATOMIC_ACQUIRE) < index->count) hnsw_scan_unlinked(&hq, s, ef, &rn);
    }

    GV_HNSWPair *sorted = s->aux;
    memcpy(sorted, s->res, rn * sizeof(GV_HNSWPair));
    if (hq.sqq) {
        hnsw_exact(index, query, sorted, rn);
        exact = 1;
    }
    qsort(sorted, rn, sizeof(GV_HNSWPair), pair_cmp);
    if (!exact) {
        size_t rr = index->quant_rerank > k ? index->quant_rerank : k;
        if (rr > rn) rr = rn;
        for (size_t i = 0; i < rr; ++i) {
            sorted[i].d = hnsw_cmp(index, query, HVEC(index, sorted[i].id), distance_type);
        }
        qsort(sorted, rr, sizeof(GV_HNSWPair), pair_cmp);
        rn = rr;
        binary_vector_destroy(qbin);
    }

    size_t out = rn < k ? rn : k;
    const size_t dim = index->dimension;
    for (size_t i = 0; i < out; ++i) {
        size_t cn = sorted[i].id;
        size_t vi = index->nodes[cn].vector_index;
        results[i].distance = hnsw_report(distance_type, sorted[i].d);
        results[i].id = vi;
        if (out_mode == GV_HNSW_OUT_IDS) continue;
        GV_Vector *rv = (GV_Vector *)gv_alloc(sizeof(GV_Vector));
        float *data = (float *)gv_alloc(dim * sizeof(float));
        if (!rv || !data) {
            gv_free(rv);
            gv_free(data);
            hnsw_free_results(results, i);
            return -1;
        }
        memcpy(data, HVEC(index, cn), dim * sizeof(float));
        rv->data = data;
        rv->dimension = dim;
        rv->metadata = out_mode == GV_HNSW_OUT_VECTOR_META
                           ? metadata_copy(soa_storage_get_metadata(index->soa_storage, vi)) : NULL;
        results[i].vector = rv;
    }
    return (int)out;
}

int gv_hnsw_search(void *index_ptr, const GV_Vector *query, size_t k,
                   GV_SearchResult *results, GV_DistanceType distance_type,
                   const char *filter_key, const char *filter_value) {
    if (!index_ptr || !query || !query->data || !results) return -1;
    GV_HNSWIndex *index = (GV_HNSWIndex *)index_ptr;
    if (query->dimension != index->dimension) return -1;
    return gv_hnsw_knn_internal(index, query->data, k, 0, distance_type, NULL,
                                filter_key, filter_key ? filter_value : NULL,
                                GV_HNSW_OUT_VECTOR_META, results);
}


typedef struct {
    GV_HNSWIndex *index;
    size_t next;
    size_t end;
    int failed;
} PBShared;

/** Build worker: claims node ids off a shared counter and links each one concurrently. */
static void *pb_worker(void *arg) {
    PBShared *p = (PBShared *)arg;
    for (;;) {
        size_t i = __atomic_fetch_add(&p->next, 1, __ATOMIC_RELAXED);
        if (i >= p->end) break;
        if (hnsw_link_node(p->index, i, 0) != 0) __atomic_store_n(&p->failed, 1, __ATOMIC_RELAXED);
    }
    return NULL;
}

int gv_hnsw_build_parallel(void *index_ptr, size_t num_threads) {
    GV_HNSWIndex *index = (GV_HNSWIndex *)index_ptr;
    if (!index || !index->soa_storage) return -1;
    size_t N = index->soa_storage->count;
    if (index->count != 0) return -1;  /* only builds an empty graph */
    if (N == 0) return 0;
    if (N > (size_t)INT32_MAX) return -1;
    if (num_threads == 0) num_threads = 1;
    if (num_threads > 64) num_threads = 64;

    if (gv_hnsw_reserve(index, N) != 0) return -1;
    for (size_t i = 0; i < N; ++i) {
        if (hnsw_init_node(index, i, i, calculate_level(index)) != 0) return -1;
        if (soa_storage_is_deleted(index->soa_storage, i) == 1) index->nodes[i].deleted = 1;
        index->nodes[i].link_state = i == 0 ? GV_HNSW_LINKED : GV_HNSW_PENDING;
        index->count = i + 1;
    }
    gv_hnsw_ep_store(index, 0);
    __atomic_store_n(&index->n_unlinked, N - 1, __ATOMIC_RELEASE);
    hnsw_floor_lower(index, 1);
    if (N >= GV_HNSW_SQ_TRAIN) (void)hnsw_sq_train(index);

    size_t seed = N < GV_HNSW_SERIAL_SEED ? N : GV_HNSW_SERIAL_SEED;
    int rc = 0;
    for (size_t i = 1; i < seed; ++i) {
        if (hnsw_link_node(index, i, 0) != 0) rc = -1;
    }
    PBShared sh = {.index = index, .next = seed, .end = N};
    pthread_t th[64];
    size_t spawned = 0;
    for (size_t t = 1; t < num_threads && seed < N; ++t) {
        if (pthread_create(&th[spawned], NULL, pb_worker, &sh) != 0) break;
        spawned++;
    }
    pb_worker(&sh);
    for (size_t t = 0; t < spawned; ++t) pthread_join(th[t], NULL);
    if (sh.failed) rc = -1;
    LinkJob fix = {.ix = index, .n = N, .rescue = 1};
    link_job_run(&fix, num_threads);
    hnsw_floor_advance(index);
    return rc;
}

void gv_hnsw_destroy(void *index_ptr) {
    if (!index_ptr) return;
    GV_HNSWIndex *index = (GV_HNSWIndex *)index_ptr;
    for (size_t i = 0; i < index->count; ++i) {
        if (index->nodes[i].binary_vector)
            binary_vector_destroy(index->nodes[i].binary_vector);
    }
    gv_free(index->nodes);
    gv_free(index->neighbors);
    gv_free(index->offsets);
    gv_free(index->cum_nb_per_level);
    if (index->soa_storage && index->soa_storage_owned)
        soa_storage_destroy(index->soa_storage);
    if (index->link_mu) {
        for (size_t i = 0; i < GV_HNSW_LOCK_STRIPES; ++i) pthread_mutex_destroy(&index->link_mu[i].mu);
        pthread_mutex_destroy(&index->ep_mu);
        gv_aligned_free(index->link_mu);
    }
    gv_free(index->node_of_vec);
    gv_free(index->sq);
    gv_free(index->sq_lo);
    gv_free(index);
}

size_t gv_hnsw_count(const void *index_ptr) {
    if (!index_ptr) return 0;
    return ((const GV_HNSWIndex *)index_ptr)->count;
}

int gv_hnsw_delete(void *index_ptr, size_t node_index) {
    if (!index_ptr) return -1;
    GV_HNSWIndex *index = (GV_HNSWIndex *)index_ptr;
    if (node_index >= index->count) return -1;
    if (index->nodes[node_index].deleted) return -1;
    index->nodes[node_index].deleted = 1;
    return 0;
}

int gv_hnsw_delete_by_vector_index(void *index_ptr, size_t vector_index) {
    if (!index_ptr) return -1;
    GV_HNSWIndex *index = (GV_HNSWIndex *)index_ptr;
    if (index->soa_storage == NULL || vector_index >= index->node_of_vec_cap) return -1;
    size_t node = index->node_of_vec[vector_index];
    if (node >= index->count || index->nodes[node].vector_index != vector_index) return -1;
    if (gv_hnsw_delete(index_ptr, node) != 0) return -1;
    return soa_storage_mark_deleted(index->soa_storage, vector_index);
}

int gv_hnsw_update_by_vector_index(void *index_ptr, size_t vector_index, const float *new_data, size_t dimension) {
    if (!index_ptr) return -1;
    GV_HNSWIndex *index = (GV_HNSWIndex *)index_ptr;
    if (vector_index >= index->node_of_vec_cap) return -1;
    size_t node = index->node_of_vec[vector_index];
    if (node >= index->count || index->nodes[node].vector_index != vector_index) return -1;
    return gv_hnsw_update(index_ptr, node, new_data, dimension);
}

int gv_hnsw_update(void *index_ptr, size_t node_index, const float *new_data, size_t dimension) {
    if (!index_ptr || !new_data) return -1;
    GV_HNSWIndex *index = (GV_HNSWIndex *)index_ptr;
    if (node_index >= index->count || dimension != index->dimension) return -1;
    if (index->nodes[node_index].deleted) return -1;

    GV_BinaryVector *nbv = NULL;
    if (index->use_binary_quant) {
        nbv = binary_quantize(new_data, dimension);
        if (!nbv) return -1;
    }
    if (soa_storage_update_data(index->soa_storage, index->nodes[node_index].vector_index, new_data) != 0) {
        if (nbv) binary_vector_destroy(nbv);
        return -1;
    }
    if (nbv) {
        if (index->nodes[node_index].binary_vector)
            binary_vector_destroy(index->nodes[node_index].binary_vector);
        index->nodes[node_index].binary_vector = nbv;
    }
    if (index->sq_ready) hnsw_sq_encode(index, node_index);
    if (index->count == 1) return 0;

    size_t level = index->nodes[node_index].level;
    size_t old[2 * GV_HNSW_MAX_M];
    size_t ep = SIZE_MAX;
    for (size_t l = level + 1; l-- > 0; ) {
        int32_t *start = nb_begin(index, node_index, l);
        size_t max_n = max_nb_at_level(index, l);
        size_t n_old = 0;
        for (size_t i = 0; i < max_n && start[i] >= 0; ++i) old[n_old++] = (size_t)start[i];
        for (size_t i = 0; i < max_n; ++i) start[i] = -1;
        if (ep == SIZE_MAX && n_old > 0) ep = old[0];
        for (size_t i = 0; i < n_old; ++i) {
            if (hnsw_unlink(index, old[i], node_index, l)) hnsw_reselect(index, old[i], l, old, n_old);
        }
    }

    if (index->entry_point != node_index) {
        ep = index->entry_point;
    } else if (ep == SIZE_MAX) {
        for (size_t i = 0; i < index->count && ep == SIZE_MAX; ++i) {
            if (i != node_index) ep = i;
        }
    }
    if (ep == SIZE_MAX) return 0;
    uint8_t st = index->nodes[node_index].link_state;
    if (hnsw_connect(index, node_index, ep) != 0) {
        if (gv_hnsw_ep_load(index) == node_index) gv_hnsw_ep_store(index, ep);
        if (st == GV_HNSW_LINKED) {
            hnsw_floor_lower(index, node_index);
            __atomic_add_fetch(&index->n_unlinked, 1, __ATOMIC_RELAXED);
            __atomic_add_fetch(&index->n_link_failed, 1, __ATOMIC_RELAXED);
            __atomic_store_n(&index->nodes[node_index].link_state, (uint8_t)GV_HNSW_LINK_FAILED,
                             __ATOMIC_RELEASE);
        }
        return -1;
    }
    if (st != GV_HNSW_LINKED) {
        if (st == GV_HNSW_LINK_FAILED) __atomic_sub_fetch(&index->n_link_failed, 1, __ATOMIC_RELAXED);
        __atomic_sub_fetch(&index->n_unlinked, 1, __ATOMIC_RELAXED);
        index->nodes[node_index].link_state = GV_HNSW_LINKED;
        if (level > index->nodes[ep].level) gv_hnsw_ep_store(index, node_index);
    }
    return 0;
}


#define GV_HNSW_SECTION_ALIGN 4096u

/** @brief Write @p n int32 values little-endian through a bounce buffer. */
static int write_i32s(FILE *out, const int32_t *v, size_t n) {
    uint8_t buf[4096];
    while (n > 0) {
        size_t k = n < sizeof(buf) / 4 ? n : sizeof(buf) / 4;
        for (size_t j = 0; j < k; ++j) gv_put_u32(buf + 4 * j, (uint32_t)gv_hnsw_nb_load(&v[j]));
        if (fwrite(buf, 4, k, out) != k) return -1;
        v += k;
        n -= k;
    }
    return 0;
}

/**
 * @brief Format 4 body: node table, per-row metadata, raw neighbor slots, then the vectors of every
 * storage row as one page-aligned block so a loader can map them instead of copying.
 */
static int hnsw_save_sections(const GV_HNSWIndex *index, FILE *out) {
    const GV_SoAStorage *st = index->soa_storage;
    size_t rows = soa_storage_count(st);
    for (size_t i = 0; i < index->count; ++i)
        if (write_u8(out, (uint8_t)index->nodes[i].level) != 0) return -1;
    for (size_t i = 0; i < index->count; ++i)
        if (write_u8(out, (uint8_t)(index->nodes[i].deleted ? 1 : 0)) != 0) return -1;
    for (size_t i = 0; i < index->count; ++i)
        if (write_u32(out, (uint32_t)index->nodes[i].vector_index) != 0) return -1;
    for (size_t r = 0; r < rows; ++r)
        if (write_metadata(out, soa_storage_get_metadata(st, r)) != 0) return -1;
    for (size_t i = 0; i < index->count; ++i)
        if (write_i32s(out, nb_begin(index, i, 0), nb_slots_for_level(index, index->nodes[i].level)) != 0)
            return -1;

    long pos = ftell(out);
    uint32_t pad = pos < 0 ? 0u : (uint32_t)((GV_HNSW_SECTION_ALIGN - ((size_t)pos + 4u) % GV_HNSW_SECTION_ALIGN) %
                                             GV_HNSW_SECTION_ALIGN);
    static const uint8_t zeros[GV_HNSW_SECTION_ALIGN];
    if (write_u32(out, pad) != 0 || fwrite(zeros, 1, pad, out) != pad) return -1;
    for (size_t r = 0, n = 0; r < rows; r += n) {
        const float *run = soa_storage_run(st, r, &n);
        if (n > rows - r) n = rows - r;
        if (write_floats(out, run, n * index->dimension) != 0) return -1;
    }
    int ready = __atomic_load_n(&index->sq_ready, __ATOMIC_ACQUIRE);
    if (write_u32(out, (uint32_t)index->sq_mode) != 0 || write_u32(out, (uint32_t)ready) != 0) return -1;
    if (ready && (write_floats(out, index->sq_lo, index->dimension) != 0 ||
                  write_floats(out, index->sq_inv, index->dimension) != 0))
        return -1;
    return 0;
}

int gv_hnsw_save(const void *index_ptr, FILE *out, uint32_t version) {
    if (!index_ptr || !out) return -1;
    if (gv_hnsw_unlinked_count(index_ptr) > 0) {
        (void)gv_hnsw_link_vectors((void *)(uintptr_t)index_ptr, NULL, 0, 0);
        (void)hnsw_link_all((GV_HNSWIndex *)(uintptr_t)index_ptr, 1);
    }
    const GV_HNSWIndex *index = (const GV_HNSWIndex *)index_ptr;
    int modern = version >= 7;

    if (modern) {
        if (write_u32(out, GV_HNSW_MAGIC) != 0) return -1;
        if (write_u32(out, GV_HNSW_FORMAT) != 0) return -1;
    }
    if (write_u32(out, (uint32_t)index->M) != 0) return -1;
    if (write_u32(out, (uint32_t)__atomic_load_n(&index->efConstruction, __ATOMIC_RELAXED)) != 0) return -1;
    if (write_u32(out, (uint32_t)__atomic_load_n(&index->efSearch, __ATOMIC_RELAXED)) != 0) return -1;
    if (write_u32(out, (uint32_t)index->maxLevel) != 0) return -1;
    if (write_u64(out, (uint64_t)index->count) != 0) return -1;

    size_t entry = gv_hnsw_ep_load(index);
    uint64_t ep = (entry == SIZE_MAX) ? UINT64_MAX : (uint64_t)entry;
    if (write_u64(out, ep) != 0) return -1;

    if (version >= 6) {
        if (write_u32(out, (uint32_t)index->use_binary_quant) != 0) return -1;
        if (write_u32(out, (uint32_t)index->use_acorn) != 0) return -1;
        if (write_u32(out, (uint32_t)index->acorn_hops) != 0) return -1;
        if (write_u32(out, (uint32_t)index->distance_type) != 0) return -1;
    }
    if (modern && write_u32(out, (uint32_t)(index->quant_rerank > UINT32_MAX ? UINT32_MAX : index->quant_rerank)) != 0)
        return -1;
    if (modern && write_u64(out, (uint64_t)soa_storage_count(index->soa_storage)) != 0) return -1;
    if (modern) return hnsw_save_sections(index, out);

    for (size_t i = 0; i < index->count; ++i) {
        if (write_u32(out, (uint32_t)index->nodes[i].level) != 0) return -1;
        if (modern && write_u8(out, (uint8_t)(index->nodes[i].deleted ? 1 : 0)) != 0) return -1;
        if (modern && write_u64(out, (uint64_t)index->nodes[i].vector_index) != 0) return -1;
        const float *vd = soa_storage_get_data(index->soa_storage, index->nodes[i].vector_index);
        if (!vd) return -1;
        if (write_floats(out, vd, index->dimension) != 0) return -1;
        if (version >= 2) {
            GV_Metadata *meta = soa_storage_get_metadata(index->soa_storage, index->nodes[i].vector_index);
            if (write_metadata(out, meta) != 0) return -1;
        }
    }

    for (size_t i = 0; i < index->count; ++i) {
        for (size_t l = 0; l <= index->nodes[i].level; ++l) {
            size_t nc = count_neighbors(index, i, l);
            if (write_u32(out, (uint32_t)nc) != 0) return -1;
            const int32_t *start = nb_begin(index, i, l);
            for (size_t j = 0; j < nc; ++j) {
                int32_t v = gv_hnsw_nb_load(&start[j]);
                int rc = modern ? write_u32(out, (uint32_t)v) : write_u64(out, (uint64_t)v);
                if (rc != 0) return -1;
            }
        }
    }
    return 0;
}

/** @brief Fill storage with deleted zero rows up to @p target rows; -1 if it already holds more. */
static int hnsw_pad_rows(GV_SoAStorage *st, size_t target, const float *zero) {
    if (soa_storage_count(st) > target) return -1;
    while (soa_storage_count(st) < target) {
        size_t vi = soa_storage_add(st, zero, NULL);
        if (vi == (size_t)-1 || soa_storage_mark_deleted(st, vi) != 0) return -1;
    }
    return 0;
}


/** @brief Map the next @p rows vectors of @p in into empty storage @p st; -1 when mapping is unavailable, -2 on a hard failure. */
static int hnsw_map_rows(GV_SoAStorage *st, FILE *in, size_t rows, int pin) {
#if !defined(_WIN32) && GV_LITTLE_ENDIAN
    int fd = fileno(in);
    long off = ftell(in);
    long page = sysconf(_SC_PAGESIZE);
    if (fd < 0 || off < 0 || page <= 0 || off % page != 0) return -1;
    if (st->dimension > SIZE_MAX / sizeof(float) / rows) return -2;
    size_t len = rows * st->dimension * sizeof(float);
    struct stat sb;
    if (fstat(fd, &sb) != 0 || (uint64_t)sb.st_size < (uint64_t)off + len || len > (size_t)LONG_MAX - (size_t)off)
        return -1;
    void *m = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, (off_t)off);
    if (m == MAP_FAILED) return -1;
#ifdef MADV_POPULATE_READ
    (void)madvise(m, len, MADV_POPULATE_READ);
#endif
    if (soa_storage_adopt_rows(st, (float *)m, rows, m, len) != 0) return -2;
    if (pin) soa_storage_pin(st);
    return fseek(in, off + (long)len, SEEK_SET) == 0 ? 0 : -2;
#else
    (void)st;
    (void)in;
    (void)rows;
    (void)pin;
    return -1;
#endif
}

/** @brief Load a format 4 body (see hnsw_save_sections) into the empty index @p h. */
static int hnsw_load_sections(GV_HNSWIndex *h, FILE *in, size_t count, size_t rows, uint32_t fmt) {
    GV_SoAStorage *st = h->soa_storage;
    size_t base = soa_storage_count(st), dim = h->dimension;
    int rc = -1;
    uint8_t *lev = (uint8_t *)gv_alloc(count ? count : 1);
    uint8_t *del = (uint8_t *)gv_alloc(count ? count : 1);
    uint32_t *row = (uint32_t *)gv_alloc((count ? count : 1) * sizeof(uint32_t));
    GV_Metadata **meta = (GV_Metadata **)gv_calloc(rows ? rows : 1, sizeof(GV_Metadata *));
    float *vd = NULL;
    if (!lev || !del || !row || !meta) goto out;
    if (count > 0 && (fread(lev, 1, count, in) != count || fread(del, 1, count, in) != count ||
                      fread(row, sizeof(uint32_t), count, in) != count))
        goto out;
    for (size_t i = 0; i < count; ++i) {
        row[i] = gv_get_u32((const uint8_t *)&row[i]);
        if (lev[i] > h->maxLevel || del[i] > 1 || row[i] >= rows) goto out;
    }
    for (size_t r = 0; r < rows; ++r) {
        GV_Vector tmp = {.data = NULL, .dimension = dim, .metadata = NULL};
        int bad = read_metadata_into_vector(in, &tmp) != 0;
        meta[r] = tmp.metadata;
        if (bad) goto out;
    }

    if (count > 0 && hnsw_grow_nodes(h, count) != 0) goto out;
    size_t total = 0;
    for (size_t i = 0; i < count; ++i) {
        h->offsets[i] = total;
        total += nb_slots_for_level(h, lev[i]);
    }
    if (total > h->neighbors_capacity) {
        int32_t *nb = (int32_t *)gv_realloc(h->neighbors, total * sizeof(int32_t));
        if (!nb) goto out;
        h->neighbors = nb;
        h->neighbors_capacity = total;
    }
    if (total > 0 && fread(h->neighbors, sizeof(int32_t), total, in) != total) goto out;
    for (size_t k = 0; k < total; ++k) h->neighbors[k] = (int32_t)gv_get_u32((const uint8_t *)&h->neighbors[k]);
    h->neighbors_size = total;

    uint32_t pad = 0;
    if (read_u32(in, &pad) != 0 || pad >= GV_HNSW_SECTION_ALIGN || fseek(in, (long)pad, SEEK_CUR) != 0) goto out;
    int mapped = base == 0 && rows > 0 ? hnsw_map_rows(st, in, rows, !hnsw_sq_wanted(h) || count < GV_HNSW_SQ_TRAIN) : -1;
    if (mapped == -2) goto out;
    if (mapped != 0) {
        vd = (float *)gv_alloc(dim * sizeof(float));
        if (!vd) goto out;
        for (size_t r = 0; r < rows; ++r)
            if (read_floats(in, vd, dim) != 0 || soa_storage_add(st, vd, NULL) != base + r) goto out;
    }
    for (size_t r = 0; r < rows; ++r) {
        if (meta[r] && soa_storage_update_metadata(st, base + r, meta[r]) != 0) goto out;
        meta[r] = NULL;
    }

    for (size_t i = 0; i < count; ++i) {
        size_t vi = base + row[i];
        if (vi < h->node_of_vec_cap && h->node_of_vec[vi] != SIZE_MAX) goto out;
        GV_HNSWNode *nd = &h->nodes[i];
        nd->vector_index = vi;
        nd->vec = soa_storage_get_data(st, vi);
        nd->level = lev[i];
        nd->deleted = 0;
        nd->binary_vector = NULL;
        if (!nd->vec || hnsw_map_vec(h, vi, i) != 0) goto out;
        if (h->use_binary_quant && !(nd->binary_vector = binary_quantize(nd->vec, dim))) goto out;
        h->count = i + 1;
    }
    for (size_t i = 0; i < count; ++i) {
        for (size_t l = 0; l <= lev[i]; ++l) {
            int32_t *slot = nb_begin(h, i, l);
            size_t mx = max_nb_at_level(h, l), w = 0;
            for (size_t j = 0; j < mx; ++j) {
                int32_t v = slot[j];
                if (v < 0) continue;
                if ((size_t)v >= count) goto out;
                if ((size_t)v != i && lev[v] >= l) slot[w++] = v;
            }
            for (; w < mx; ++w) slot[w] = -1;
        }
        if (del[i]) {
            h->nodes[i].deleted = 1;
            soa_storage_mark_deleted(st, h->nodes[i].vector_index);
        }
    }
    for (size_t r = 0; r < rows; ++r) {
        size_t vi = base + r;
        if (vi >= h->node_of_vec_cap || h->node_of_vec[vi] == SIZE_MAX) soa_storage_mark_deleted(st, vi);
    }
    if (fmt >= 5) {
        uint32_t mode = 0, ready = 0;
        if (read_u32(in, &mode) != 0 || read_u32(in, &ready) != 0 || ready > 1) goto out;
        h->sq_mode = (int32_t)mode < 0 ? -1 : (int32_t)mode > 0 ? 1 : 0;
        if (!hnsw_sq_wanted(h)) soa_storage_pin(st);
        if (ready) {
            float *lo = (float *)gv_alloc(3 * dim * sizeof(float));
            if (!lo) goto out;
            if (read_floats(in, lo, dim) != 0 || read_floats(in, lo + dim, dim) != 0) {
                gv_free(lo);
                goto out;
            }
            if (count > 0 && hnsw_sq_wanted(h) && hnsw_sq_apply(h, lo) != 0) goto out;
            if (!h->sq_lo) gv_free(lo);
        }
    }
    rc = 0;

out:
    if (meta) {
        for (size_t r = 0; r < rows; ++r) {
            GV_Vector tmp = {.data = NULL, .dimension = dim, .metadata = meta[r]};
            if (meta[r]) vector_clear_metadata(&tmp);
        }
    }
    gv_free(meta);
    gv_free(vd);
    gv_free(row);
    gv_free(del);
    gv_free(lev);
    return rc;
}

int gv_hnsw_load(void **index_ptr, FILE *in, size_t dimension, uint32_t version,
                 GV_SoAStorage *soa_storage) {
    if (!index_ptr || !in || dimension == 0) return -1;
    *index_ptr = NULL;

    uint32_t first = 0, M = 0, efConstruction = 0, efSearch = 0, maxLevel = 0;
    uint64_t count = 0, entry_point_idx = 0, rows = 0;
    uint32_t fmt = 0;
    int modern = 0;
    if (read_u32(in, &first) != 0) return -1;
    if (first == GV_HNSW_MAGIC) {
        if (read_u32(in, &fmt) != 0 || fmt < GV_HNSW_FORMAT_MIN || fmt > GV_HNSW_FORMAT) return -1;
        modern = 1;
        if (read_u32(in, &M) != 0) return -1;
    } else {
        M = first;
    }
    if (read_u32(in, &efConstruction) != 0) return -1;
    if (read_u32(in, &efSearch) != 0) return -1;
    if (read_u32(in, &maxLevel) != 0) return -1;
    if (read_u64(in, &count) != 0) return -1;
    if (read_u64(in, &entry_point_idx) != 0) return -1;

    uint32_t ubq = 0, uac = 0, ahops = 0, dtype = 0, qrr = 0;
    if (modern || version >= 6) {
        if (read_u32(in, &ubq) != 0) return -1;
        if (read_u32(in, &uac) != 0) return -1;
        if (read_u32(in, &ahops) != 0) return -1;
        if (read_u32(in, &dtype) != 0) return -1;
    }
    if (modern && read_u32(in, &qrr) != 0) return -1;
    int keep_ids = modern && fmt >= 3;
    if (keep_ids && (read_u64(in, &rows) != 0 || rows < count || rows > (uint64_t)INT32_MAX)) return -1;

    if (M == 0 || M > GV_HNSW_MAX_M || maxLevel == 0 || maxLevel > GV_HNSW_MAX_LEVEL) return -1;
    if (efConstruction > GV_HNSW_MAX_EF || efSearch > GV_HNSW_MAX_EF) return -1;
    if (ubq > 1 || uac > 1 || ahops > 2 || dtype > (uint32_t)GV_DISTANCE_JACCARD) return -1;
    if (count > (uint64_t)INT32_MAX) return -1;
    if (dimension > SIZE_MAX / sizeof(float) || (count > 0 && dimension * sizeof(float) > SIZE_MAX / (size_t)count))
        return -1;
    if (entry_point_idx != UINT64_MAX && entry_point_idx >= count) return -1;

    GV_HNSWConfig config = {.M = M, .efConstruction = efConstruction, .efSearch = efSearch, .maxLevel = maxLevel,
                            .use_binary_quant = (int)ubq, .quant_rerank = qrr, .use_acorn = (int)uac,
                            .acorn_hops = (size_t)ahops, .distance_type = (GV_DistanceType)dtype};
    void *idx = gv_hnsw_create(dimension, &config, soa_storage);
    if (!idx) return -1;
    GV_HNSWIndex *hnsw = (GV_HNSWIndex *)idx;

    if (modern && fmt >= 4) {
        if (hnsw_load_sections(hnsw, in, (size_t)count, (size_t)rows, fmt) != 0) {
            gv_hnsw_destroy(idx);
            return -1;
        }
        goto finish;
    }
    if (count == 0) { *index_ptr = idx; return 0; }
    if (hnsw_grow_nodes(hnsw, (size_t)count) != 0) { gv_hnsw_destroy(idx); return -1; }

    size_t base = soa_storage_count(hnsw->soa_storage);
    float *vd = (float *)gv_alloc(dimension * sizeof(float));
    float *zero = keep_ids ? (float *)gv_calloc(dimension, sizeof(float)) : NULL;
    uint8_t *nbuf = NULL;
    if (!vd || (keep_ids && !zero)) { gv_free(vd); gv_free(zero); gv_hnsw_destroy(idx); return -1; }
    for (size_t i = 0; i < (size_t)count; ++i) {
        uint32_t lev = 0;
        uint8_t del = 0;
        uint64_t want = 0;
        if (read_u32(in, &lev) != 0 || lev > (uint32_t)hnsw->maxLevel) goto fail;
        if (modern && (read_u8(in, &del) != 0 || del > 1)) goto fail;
        if (keep_ids && (read_u64(in, &want) != 0 || want >= rows)) goto fail;
        if (keep_ids && hnsw_pad_rows(hnsw->soa_storage, base + (size_t)want, zero) != 0) goto fail;
        if (read_floats(in, vd, dimension) != 0) goto fail;

        GV_Metadata *meta = NULL;
        if (version >= 2 || modern) {
            GV_Vector tmp = {.data = vd, .dimension = dimension, .metadata = NULL};
            if (read_metadata_into_vector(in, &tmp) != 0) goto fail;
            meta = tmp.metadata;
        }

        size_t vi = soa_storage_add(hnsw->soa_storage, vd, meta);
        if (vi == (size_t)-1) { metadata_free(meta); goto fail; }
        if (keep_ids && vi != base + (size_t)want) goto fail;
        if (hnsw_init_node(hnsw, i, vi, lev) != 0) goto fail;
        hnsw->count = i + 1;
        if (del) {
            hnsw->nodes[i].deleted = 1;
            soa_storage_mark_deleted(hnsw->soa_storage, vi);
        }
    }
    if (keep_ids && hnsw_pad_rows(hnsw->soa_storage, base + (size_t)rows, zero) != 0) goto fail;
    gv_free(vd);
    gv_free(zero);
    vd = NULL;
    zero = NULL;

    nbuf = modern ? (uint8_t *)gv_alloc(max_nb_at_level(hnsw, 0) * sizeof(uint32_t)) : NULL;
    if (modern && !nbuf) goto fail;
    for (size_t i = 0; i < (size_t)count; ++i) {
        for (size_t l = 0; l <= hnsw->nodes[i].level; ++l) {
            uint32_t nc = 0;
            if (read_u32(in, &nc) != 0) goto fail;
            size_t max_n = max_nb_at_level(hnsw, l);
            if (modern ? nc > max_n : (uint64_t)nc > count) goto fail;
            if (modern && nc > 0 && fread(nbuf, sizeof(uint32_t), nc, in) != nc) goto fail;
            int32_t *start = nb_begin(hnsw, i, l);
            size_t w = 0;
            for (uint32_t j = 0; j < nc; ++j) {
                uint64_t ni = 0;
                if (modern) {
                    ni = gv_get_u32(nbuf + (size_t)j * sizeof(uint32_t));
                } else if (read_u64(in, &ni) != 0) {
                    goto fail;
                }
                if (ni >= count) goto fail;
                if (ni == i || w >= max_n || hnsw->nodes[ni].level < l) continue;
                start[w++] = (int32_t)ni;
            }
        }
    }

    gv_free(nbuf);
    nbuf = NULL;
finish:
    if (hnsw->count == 0) {
        *index_ptr = idx;
        return 0;
    }
    if (entry_point_idx == UINT64_MAX) entry_point_idx = 0;
    hnsw->entry_point = (size_t)entry_point_idx;
    for (size_t i = 0; i < hnsw->count; ++i) {
        if (hnsw->nodes[i].level > hnsw->nodes[hnsw->entry_point].level) hnsw->entry_point = i;
    }
    hnsw_floor_advance(hnsw);
    if (!hnsw->sq_ready && hnsw->count >= GV_HNSW_SQ_TRAIN) (void)hnsw_sq_train(hnsw);
    *index_ptr = idx;
    return 0;

fail:
    gv_free(nbuf);
    gv_free(vd);
    gv_free(zero);
    gv_hnsw_destroy(idx);
    return -1;
}

int gv_hnsw_range_search(void *index_ptr, const GV_Vector *query, float radius,
                         GV_SearchResult *results, size_t max_results,
                         GV_DistanceType distance_type,
                         const char *filter_key, const char *filter_value) {
    GV_HNSWIndex *index = (GV_HNSWIndex *)index_ptr;
    if (!index || !query || !results || !query->data || query->dimension != index->dimension) return -1;
    if (isnan(radius) || (radius < 0.0f && distance_type != GV_DISTANCE_DOT_PRODUCT)) return -1;
    if (max_results == 0 || index->count == 0 || gv_hnsw_ep_load(index) == SIZE_MAX) return 0;

    int n = gv_hnsw_knn_internal(index, query->data, max_results, 0, distance_type, NULL,
                                 filter_key, filter_key ? filter_value : NULL,
                                 GV_HNSW_OUT_VECTOR_META, results);
    if (n <= 0) return n;
    size_t out = 0;
    while (out < (size_t)n && results[out].distance <= radius) out++;
    hnsw_free_results(results + out, (size_t)n - out);
    return (int)out;
}
