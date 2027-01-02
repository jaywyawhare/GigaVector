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
#include "index/hnsw_bulk_link.h"
#include "storage/soa_watch.h"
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
#include "core/config.h"
#include "core/simd_target.h"
#include "core/utils.h"
#include "core/compat.h"
#include "core/log.h"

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
    pthread_setspecific(ts_scratch_key, (void *)1);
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

/** @brief Vector of node @p node, or zeros when its snapshot page is damaged. */
static inline const float *hnsw_vec(const GV_HNSWIndex *ix, size_t node) {
    const GV_HNSWNode *n = &ix->nodes[node];
    if (gv_pf_pending(ix->pf) && soa_storage_touch(ix->soa_storage, n->vector_index) != 0)
        return ix->soa_storage->pf_zero;
    return n->vec;
}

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
    gv_free(s->pass);
    gv_free(s->pool);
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

/** @brief Room in @p s for @p cap candidates of a walk on sketches; 0 or -1. */
static int hnsw_pool_reserve(GV_HNSWScratch *s, size_t cap) {
    if (cap <= s->pool_cap) return 0;
    GV_HNSWSlot *np = (GV_HNSWSlot *)gv_realloc(s->pool, cap * sizeof(GV_HNSWSlot));
    if (!np) return -1;
    s->pool = np;
    s->pool_cap = cap;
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
    const uint64_t *pass;
    size_t pass_bits;
    int in_order;
    const void *sqq;
    size_t *work;
} HQuery;

#define GV_HNSW_SQ_ONE_STEP 16.0
#define GV_HNSW_SQ_ONE_TOP 127.0f

/** @brief Code of node @p node. */
static inline const uint8_t *hnsw_code(const GV_HNSWIndex *ix, size_t node) {
    if (gv_pf_pending(ix->pf) && node < ix->pf_sq_nodes &&
        gv_pf_touch_slow(ix->pf, ix->pf_sq_off + (uint64_t)node * ix->dimension, ix->dimension) != 0)
        return (const uint8_t *)ix->soa_storage->pf_zero;
    return ix->sq + node * ix->dimension;
}

/** @brief Factor codes scale @p v by: a cosine index codes unit vectors, so half a squared distance is a cosine distance. */
static float hnsw_sq_unit(const GV_HNSWIndex *ix, const float *v) {
    if (ix->distance_type != GV_DISTANCE_COSINE) return 1.0f;
    float dot, len2, same;
    gv_dot_norms(v, v, ix->dimension, &dot, &len2, &same);
    return len2 > 0.0f && isfinite(len2) ? 1.0f / sqrtf(len2) : 0.0f;
}

/** @brief Codes (v * unit - lo) * inv of @p v, rounded and held to [0, @p top]. */
static inline __attribute__((always_inline)) void sq_round_body(const float *v, float unit, const float *lo, const float *inv,
                                                                 float top, size_t dim, uint8_t *c) {
    for (size_t j = 0; j < dim; ++j) {
        float x = (v[j] * unit - lo[j]) * inv[j] + 0.5f;
        x = x > 0.0f ? x : 0.0f;
        c[j] = (uint8_t)(int)(x < top ? x : top);
    }
}

#if GV_HAVE_TARGET_AVX2
GV_TARGET_AVX2 static void sq_round_avx2(const float *v, float unit, const float *lo, const float *inv, float top, size_t dim,
                                         uint8_t *c) {
    sq_round_body(v, unit, lo, inv, top, dim, c);
}
#endif

/** @brief Round the vector @p v to codes at @p c: 7 bits when one step is shared, else 8. */
static void hnsw_sq_round(const GV_HNSWIndex *ix, const float *v, uint8_t *c) {
    const float top = ix->sq_step2 > 0.0f ? GV_HNSW_SQ_ONE_TOP : 255.0f, unit = hnsw_sq_unit(ix, v);
#if GV_HAVE_TARGET_AVX2
    if (gv_cpu_has_avx2_fma()) {
        sq_round_avx2(v, unit, ix->sq_lo, ix->sq_inv, top, ix->dimension, c);
        return;
    }
#endif
    sq_round_body(v, unit, ix->sq_lo, ix->sq_inv, top, ix->dimension, c);
}

/** @brief Room in @p s for a query and a node in code space (dim floats each); 0 on success. */
static int hnsw_sq_room(const GV_HNSWIndex *ix, GV_HNSWScratch *s) {
    if (s->sqq_cap >= 2 * ix->dimension) return 0;
    float *nq = (float *)gv_realloc(s->sqq, 2 * ix->dimension * sizeof(float));
    if (!nq) return -1;
    s->sqq = nq;
    s->sqq_cap = 2 * ix->dimension;
    return 0;
}

/** @brief Bring @p q into code space in @p s's buffer; NULL when the index has no codes. */
static const void *hnsw_sq_query(const GV_HNSWIndex *ix, GV_HNSWScratch *s, const float *q) {
    if (!__atomic_load_n(&ix->sq_ready, __ATOMIC_ACQUIRE) || hnsw_sq_room(ix, s) != 0) return NULL;
    if (ix->sq_step2 > 0.0f) {
        hnsw_sq_round(ix, q, (uint8_t *)s->sqq);
    } else {
        const float unit = hnsw_sq_unit(ix, q);
        for (size_t j = 0; j < ix->dimension; ++j) s->sqq[j] = (q[j] * unit - ix->sq_lo[j]) * ix->sq_inv[j];
    }
    return s->sqq;
}

#define HNSW_ZERO_ROWS_MAX 16u

/**
 * @brief 1 when codes order the rows for metric @p dt as exact distances do: they measure it, or every row has one length.
 * All-zero rows then look nearer than they are to an angle or a dot product, so a few of them only widen the beam.
 */
static int hnsw_codes_serve(const GV_HNSWIndex *ix, GV_DistanceType dt) {
    if (dt == ix->distance_type && dt != GV_DISTANCE_DOT_PRODUCT) return 1;
    if (dt != GV_DISTANCE_EUCLIDEAN && dt != GV_DISTANCE_COSINE && dt != GV_DISTANCE_DOT_PRODUCT) return 0;
    const GV_SoAStorage *st = ix->soa_storage;
    return soa_storage_norms(st) == GV_SOA_NORMS_SHARED && st->zero_rows <= (dt == GV_DISTANCE_EUCLIDEAN ? 0 : HNSW_ZERO_ROWS_MAX);
}

/** @brief Turn @p hq into a query of the metric the codes measure and bring it into code space, when they serve its metric. */
static void hnsw_use_codes(HQuery *hq, GV_HNSWScratch *s) {
    const GV_HNSWIndex *ix = hq->index;
    if (!hnsw_codes_serve(ix, hq->dt)) return;
    GV_DistanceType walk = ix->distance_type == GV_DISTANCE_COSINE ? GV_DISTANCE_COSINE : GV_DISTANCE_EUCLIDEAN;
    const float *q = hq->q;
    if (hq->dt != walk && walk == GV_DISTANCE_EUCLIDEAN) {
        float dot, len2, same;
        gv_dot_norms(q, q, ix->dimension, &dot, &len2, &same);
        float scale = sqrtf(ix->soa_storage->norm2 / len2);
        if (!isfinite(scale) || !(scale > 0.0f) || hnsw_sq_room(ix, s) != 0) return;
        float *scaled = s->sqq + ix->dimension;
        for (size_t j = 0; j < ix->dimension; ++j) scaled[j] = q[j] * scale;
        q = scaled;
    }
    hq->sqq = hnsw_sq_query(ix, s, q);
    if (!hq->sqq) return;
    hq->q = q;
    hq->dt = walk;
}

/** @brief Start reading node @p node's vector, or its code with @p code, when the snapshot page is still unread. */
static void hnsw_readahead(const GV_HNSWIndex *ix, size_t node, int code) {
    if (!code) soa_storage_readahead(ix->soa_storage, ix->nodes[node].vector_index);
    else if (node < ix->pf_sq_nodes)
        gv_pf_readahead(ix->pf, ix->pf_sq_off + (uint64_t)node * ix->dimension, ix->dimension);
}

/** @brief Node @p node as a code-space query; valid until the next call on this thread. */
static const void *hnsw_sq_node(const GV_HNSWIndex *ix, GV_HNSWScratch *s, size_t node) {
    const uint8_t *c = hnsw_code(ix, node);
    if (ix->sq_step2 > 0.0f) return c;
    float *f = s->sqq + ix->dimension;
    for (size_t j = 0; j < ix->dimension; ++j) f[j] = (float)c[j];
    return f;
}

/** @brief Distances on the scale of the index metric from the code-space query @p sqq to @p n codes. */
static inline void hnsw_sq_dists(const GV_HNSWIndex *ix, const void *sqq, const uint8_t *const *codes,
                                 size_t n, float *out) {
    if (ix->sq_step2 > 0.0f) ix->sq_int((const uint8_t *)sqq, ix->sq_step2, codes, n, ix->dimension, out);
    else ix->sq_kernel((const float *)sqq, ix->sq_w, codes, n, ix->dimension, out);
}

/** @brief Replace the distances of @p n pairs with exact ones of metric @p dt from @p q. */
static void hnsw_exact(const GV_HNSWIndex *ix, const float *q, GV_DistanceType dt, GV_HNSWPair *p, size_t n) {
    size_t i = 0;
    for (size_t j = 0; j < n && gv_pf_pending(ix->pf); ++j) hnsw_readahead(ix, p[j].id, 0);
    for (; i + 4 <= n; i += 4) {
        gv_distance_batch4_sq(q, hnsw_vec(ix, p[i].id), hnsw_vec(ix, p[i + 1].id), hnsw_vec(ix, p[i + 2].id),
                              hnsw_vec(ix, p[i + 3].id), ix->dimension, dt,
                              &p[i].d, &p[i + 1].d, &p[i + 2].d, &p[i + 3].d);
    }
    for (; i < n; ++i) p[i].d = hnsw_cmp(ix, q, hnsw_vec(ix, p[i].id), dt);
}

static inline float hq_dist(const HQuery *hq, size_t node) {
    const GV_HNSWIndex *ix = hq->index;
    if (hq->work) ++*hq->work;
    if (hq->sqq) {
        const uint8_t *c = hnsw_code(ix, node);
        float d;
        hnsw_sq_dists(ix, hq->sqq, &c, 1, &d);
        return d;
    }
    if (hq->qbin) {
        const GV_BinaryVector *bv = ix->nodes[node].binary_vector;
        return bv ? (float)binary_hamming_distance_fast(hq->qbin, bv) : (float)ix->dimension;
    }
    return hnsw_cmp(ix, hq->q, hnsw_vec(ix, node), hq->dt);
}

/** Distances from the query to @p m nodes, four at a time on the float path. */
static void hq_dist_many(const HQuery *hq, const size_t *ids, size_t m, float *out) {
    const GV_HNSWIndex *ix = hq->index;
    size_t j = 0;
    if (hq->work && (hq->sqq || !hq->qbin)) *hq->work += hq->sqq ? m : m / 4 * 4;
    for (size_t i = 0; m > 1 && !hq->qbin && i < m && gv_pf_pending(ix->pf); ++i)
        hnsw_readahead(ix, ids[i], hq->sqq != NULL);
    if (hq->sqq) {
        const uint8_t *codes[2 * GV_HNSW_MAX_M];
        for (size_t at = 0; at < m; at += 2 * GV_HNSW_MAX_M) {
            size_t n = m - at < 2 * GV_HNSW_MAX_M ? m - at : 2 * GV_HNSW_MAX_M;
            for (size_t i = 0; i < n; ++i) codes[i] = hnsw_code(ix, ids[at + i]);
            hnsw_sq_dists(ix, hq->sqq, codes, n, out + at);
        }
        return;
    }
    if (!hq->qbin) {
        for (; j + 4 <= m; j += 4) {
            gv_distance_batch4_sq(hq->q, hnsw_vec(ix, ids[j]), hnsw_vec(ix, ids[j + 1]),
                             hnsw_vec(ix, ids[j + 2]), hnsw_vec(ix, ids[j + 3]), ix->dimension, hq->dt,
                             &out[j], &out[j + 1], &out[j + 2], &out[j + 3]);
        }
    }
    for (; j < m; ++j) out[j] = hq_dist(hq, ids[j]);
}

/** @brief Start loading what a distance to @p node will read, without verifying its snapshot page yet. */
static inline void hq_prefetch(const HQuery *hq, size_t node) {
    const GV_HNSWIndex *ix = hq->index;
    if (!hq->sqq) {
        prefetch_L2(ix->nodes[node].vec);
        return;
    }
    const char *cp = (const char *)ix->sq + node * ix->dimension;
    for (size_t o = 0; o < ix->dimension && o < 256; o += 64) prefetch_L2(cp + o);
}

/** @brief 1 when the filter bits allow @p node, deleted or not. */
static inline int hq_passes(const HQuery *hq, size_t node) {
    size_t row = hq->in_order ? node : hq->index->nodes[node].vector_index;
    return row < hq->pass_bits && (hq->pass[row >> 6] >> (row & 63) & 1);
}

static inline int hq_eligible(const HQuery *hq, size_t node) {
    const GV_HNSWNode *n = &hq->index->nodes[node];
    if (hq->pass) {
        return hq_passes(hq, node) && !n->deleted;
    }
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
static size_t hnsw_greedy(const HQuery *hq, size_t cur, size_t stop_level) {
    const GV_HNSWIndex *ix = hq->index;
    size_t ids[2 * GV_HNSW_MAX_M];
    float ds[2 * GV_HNSW_MAX_M];
    float cd = hq_dist(hq, cur);
    for (size_t lc = ix->nodes[cur].level; lc > stop_level; --lc) {
        int improved = 1;
        while (improved) {
            improved = 0;
            if (ix->nodes[cur].level < lc) break;
            const int32_t *nbs = nb_begin(ix, cur, lc);
            size_t mx = max_nb_at_level(ix, lc), m = 0;
            for (size_t i = 0; i < mx; ++i) {
                int32_t nb = gv_hnsw_nb_load(&nbs[i]);
                if (nb < 0) break;
                if ((size_t)nb >= ix->count || ix->nodes[nb].level < lc) continue;
                hq_prefetch(hq, (size_t)nb);
                ids[m++] = (size_t)nb;
            }
            hq_dist_many(hq, ids, m, ds);
            for (size_t i = 0; i < m; ++i) {
                if (ds[i] < cd) { cd = ds[i]; cur = ids[i]; improved = 1; }
            }
        }
    }
    return cur;
}

/** @brief Start a new walk of at most @p ef results at @p seeds; 0 or -1. */
static int hnsw_push_seeds(const HQuery *hq, GV_HNSWScratch *s, const GV_HNSWPair *seeds, size_t nseeds, size_t ef,
                           size_t *cn, size_t *rn) {
    hnsw_scratch_next_epoch(s);
    for (size_t i = 0; i < nseeds; ++i) {
        size_t id = seeds[i].id;
        if (s->visited[id] == s->epoch) continue;
        s->visited[id] = s->epoch;
        if (cand_push(s, cn, id, seeds[i].d) != 0) return -1;
        if (hq_eligible(hq, id)) res_push(s->res, rn, ef, id, seeds[i].d);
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
    if (hnsw_push_seeds(hq, s, seeds, nseeds, ef, &cn, &rn) != 0) return -1;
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
            hq_prefetch(hq, (size_t)nb);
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
    }
    *out_n = rn;
    return 0;
}

#define HNSW_WALK_SLACK 0.75f
#define HNSW_REFINE_SLACK 2.0f
#define HNSW_REFINE_STEP 16u
#define HNSW_BLUR_MAX 0.25f
#define HNSW_AHEAD 2u
#define HNSW_SORTED_BEAM 1024u

/** Candidates of a walk on sketches, nearest estimate first; the first @c ef results among them set the limit. */
typedef struct {
    GV_HNSWSlot *slot;
    size_t n, cap;
    size_t at;       /**< No unopened candidate lies before this one. */
    size_t ef, rn;   /**< Results wanted, and held in the scratch heap. */
    float limit;     /**< Farther candidates are dropped. */
    float slack;     /**< How far past the last result a candidate is still worth opening. */
    int cut;         /**< 1 once candidates were dropped for lack of room. */
} HPool;

/** Nodes waiting for their estimates, whose sketches are on their way to the cache. */
typedef struct {
    size_t ids[2 * GV_HNSW_MAX_M];
    size_t n;
} HBatch;

/** @brief Sketch of @p node, or NULL when it has none or its snapshot page is damaged. */
static inline const uint8_t *hnsw_sketch_of(const GV_HNSWIndex *ix, size_t covered, size_t node) {
    const GV_HNSWSketch *sk = ix->tail;
    if (node >= covered) return NULL;
    if (gv_pf_pending(ix->pf) && node < ix->pf_sk_nodes &&
        gv_pf_touch_slow(ix->pf, ix->pf_sk_off + (uint64_t)node * sk->stride, sk->stride) != 0) return NULL;
    return gv_hnsw_sketch_code(sk, node);
}

/** @brief Start of @p node's links, read from its sketch, which is in the cache by then, when it has one. */
static inline const int32_t *hnsw_links_of(const GV_HNSWIndex *ix, size_t covered, size_t node) {
    const uint8_t *code = hnsw_sketch_of(ix, covered, node);
    if (!code) return nb_begin(ix, node, 0);
    size_t at = (size_t)(gv_hnsw_sketch_terms(ix->tail, code)->tag & ~GV_HNSW_TAG_DELETED);
    return at <= ix->neighbors_size - 2 * ix->M ? ix->neighbors + at : nb_begin(ix, node, 0);
}

/** @brief 1 when @p node may be a result; only filters look beyond its sketch @p code. */
static inline int hq_wanted(const HQuery *hq, size_t node, const uint8_t *code) {
    if (!code || hq->pass) return hq_eligible(hq, node);
    return !(gv_hnsw_sketch_terms(hq->index->tail, code)->tag & GV_HNSW_TAG_DELETED) && node != hq->exclude;
}

/** @brief Put @p node at distance @p d in its place among the candidates and tighten the limit. */
static void hnsw_pool_add(HPool *p, GV_HNSWPair *res, size_t node, float d, int wanted) {
    size_t lo = 0, len = p->n;
    while (len > 0) {
        size_t half = (len + 1) / 2;
        lo = p->slot[lo + half - 1].d <= d ? lo + half : lo;
        len -= half;
    }
    if (p->n == p->cap) p->n--;
    memmove(p->slot + lo + 1, p->slot + lo, (p->n - lo) * sizeof(*p->slot));
    p->slot[lo] = (GV_HNSWSlot){d, (uint32_t)node};
    p->n++;
    if (lo < p->at) p->at = lo;
    if (wanted) res_push(res, &p->rn, p->ef, node, d);
    if (p->rn == p->ef) p->limit = res[0].d + p->slack;
    if (p->n == p->cap && p->slot[p->n - 1].d < p->limit) {
        p->limit = p->slot[p->n - 1].d;
        p->cut = 1;
    }
    while (p->n > 0 && p->slot[p->n - 1].d > p->limit) p->n--;
}

/** @brief Estimate the distances of @p b and add the nodes within the limit to the candidates. */
static void hnsw_pool_take(const HQuery *hq, const GV_HNSWSketchQuery *sq, size_t covered, GV_HNSWPair *res, HPool *p,
                           const HBatch *b) {
    const GV_HNSWIndex *ix = hq->index;
    const uint8_t *code[2 * GV_HNSW_MAX_M], *known[2 * GV_HNSW_MAX_M];
    float ds[2 * GV_HNSW_MAX_M], own;
    size_t m = 0;
    for (size_t i = 0; i < b->n; ++i) {
        code[i] = hnsw_sketch_of(ix, covered, b->ids[i]);
        if (code[i]) known[m++] = code[i];
    }
    gv_hnsw_sketch_estimates(sq, known, m, ds);
    *hq->work += m;
    for (size_t i = 0, j = 0; i < b->n; ++i) {
        own = code[i] ? ds[j++] : hq_dist(hq, b->ids[i]);
        if (own < p->limit) hnsw_pool_add(p, res, b->ids[i], own, hq_wanted(hq, b->ids[i], code[i]));
    }
}

/** @brief First unopened candidate from slot @p i on, or the pool's length. */
static inline size_t hnsw_pool_next(const HPool *p, size_t i) {
    while (i < p->n && (p->slot[i].id & GV_HNSW_OPENED)) ++i;
    return i;
}

/** @brief Collect the layer-0 neighbours of @p node that this walk has not seen. */
static void hnsw_gather_new(const GV_HNSWIndex *ix, GV_HNSWScratch *s, const int32_t *nbs, HBatch *b) {
    const size_t mx = max_nb_at_level(ix, 0);
    uint16_t *seen = s->visited;
    const uint16_t epoch = s->epoch;
    size_t n = 0;
    for (size_t i = 0; i < mx; ++i) {
        int32_t nb = gv_hnsw_nb_load(&nbs[i]);
        if (nb < 0) break;
        if ((size_t)nb >= ix->count) continue;
        b->ids[n] = (size_t)nb;
        n += seen[nb] != epoch;
        seen[nb] = epoch;
    }
    b->n = n;
}

/** @brief Start loading the sketches of @p b, and the links of the next candidates to open. */
static void hnsw_walk_prefetch(const GV_HNSWIndex *ix, size_t covered, const HBatch *b, const HPool *p) {
    const GV_HNSWSketch *sk = ix->tail;
    for (size_t i = 0; i < b->n; ++i) {
        const char *code = (const char *)gv_hnsw_sketch_code(sk, b->ids[i]);
        for (size_t o = 0; b->ids[i] < covered && o < sk->stride && o < 512; o += 64) __builtin_prefetch(code + o);
    }
    for (size_t i = hnsw_pool_next(p, p->at), k = 0; i < p->n && k < HNSW_AHEAD; i = hnsw_pool_next(p, i + 1), ++k) {
        const char *nbs = (const char *)hnsw_links_of(ix, covered, p->slot[i].id);
        for (size_t o = 0; o < max_nb_at_level(ix, 0) * sizeof(int32_t); o += 64) __builtin_prefetch(nbs + o);
    }
}

/** @brief Measure the candidates on 8-bit codes, nearest estimate first, until no later one can be among the @p keep nearest; leaves those in s->res. */
static size_t hnsw_refine(const HQuery *hq, GV_HNSWScratch *s, size_t covered, const HPool *p, float slack, size_t keep) {
    size_t ids[HNSW_REFINE_STEP], rn = 0;
    float ds[HNSW_REFINE_STEP];
    for (size_t i = 0; i < p->n && !(rn == keep && p->slot[i].d - slack > s->res[0].d);) {
        size_t m = 0;
        for (; i < p->n && m < HNSW_REFINE_STEP; ++i) {
            size_t node = p->slot[i].id & ~GV_HNSW_OPENED;
            if (!hq_wanted(hq, node, hnsw_sketch_of(hq->index, covered, node))) continue;
            hq_prefetch(hq, node);
            ids[m++] = node;
        }
        hq_dist_many(hq, ids, m, ds);
        for (size_t j = 0; j < m; ++j) res_push(s->res, &rn, keep, ids[j], ds[j]);
    }
    return rn;
}

/**
 * @brief Best-first search of layer 0 by sketch estimates, leaving the @p keep nearest by 8-bit codes in s->res.
 *
 * One node is opened ahead: its neighbours' sketches load while those of the node before are measured.
 * @return 0, -1 on OOM, or 1 when another walk should answer: sketches do not serve this query, too few candidates are
 * eligible, or the neighbours lie closer together than sketches can tell apart.
 */
static int hnsw_search_sketched(const HQuery *hq, GV_HNSWScratch *s, const GV_HNSWPair *seeds, size_t nseeds, size_t ef,
                                size_t keep, size_t *out_n) {
    const GV_HNSWIndex *ix = hq->index;
    if (!hq->sqq || hq->qbin || hq->fkey || ef > HNSW_SORTED_BEAM || (hq->allowed && !hq->pass) || !__atomic_load_n(&ix->tail_all, __ATOMIC_ACQUIRE)) return 1;
    const size_t covered = __atomic_load_n(&ix->tail->n, __ATOMIC_ACQUIRE);
    if (covered < ix->count / 2) return 1;
    size_t cap = (hq->pass ? 8 : 4) * ef + nseeds + 64;
    if (hnsw_pool_reserve(s, cap) != 0) return -1;
    GV_HNSWSketchQuery sq;
    if (gv_hnsw_sketch_query(&sq, ix->tail, hq->q, hq->dt) != 0) return 1;
    HPool p = {.slot = s->pool, .cap = cap, .ef = ef, .limit = INFINITY, .slack = HNSW_WALK_SLACK * sq.spread};
    HBatch batch[2];
    batch[0].n = batch[1].n = 0;
    hnsw_scratch_next_epoch(s);
    for (size_t i = 0; i < nseeds; ++i) {
        if (s->visited[seeds[i].id] == s->epoch) continue;
        s->visited[seeds[i].id] = s->epoch;
        hnsw_pool_add(&p, s->res, seeds[i].id, seeds[i].d, hq_eligible(hq, seeds[i].id));
    }
    for (unsigned t = 0;; ++t) {
        HBatch *fresh = &batch[t & 1], *due = &batch[~t & 1];
        fresh->n = 0;
        p.at = hnsw_pool_next(&p, p.at);
        if (p.at < p.n) {
            size_t node = p.slot[p.at].id;
            p.slot[p.at].id |= GV_HNSW_OPENED;
            hnsw_gather_new(ix, s, hnsw_links_of(ix, covered, node), fresh);
        } else if (due->n == 0) {
            break;
        }
        hnsw_walk_prefetch(ix, covered, fresh, &p);
        hnsw_pool_take(hq, &sq, covered, s->res, &p, due);
        due->n = 0;
    }
    gv_hnsw_sketch_query_free(&sq);
    if (p.cut && p.rn < ef) return 1;
    const float slack = HNSW_REFINE_SLACK * sq.spread;
    *out_n = hnsw_refine(hq, s, covered, &p, slack, keep);
    if (*out_n == keep && sq.spread > HNSW_BLUR_MAX * s->res[0].d) return 1;
    if (*out_n == keep && keep < ef && s->res[0].d < ix->sq_noise) *out_n = hnsw_refine(hq, s, covered, &p, slack, ef);
    return 0;
}

/** @brief Search layer 0 from @p seed for the nearest @p ef eligible nodes, or enough of them for @p k results; 0 or -1. */
static int hnsw_search_base(const HQuery *hq, GV_HNSWScratch *s, const GV_HNSWPair *seed, size_t k, size_t ef, size_t *rn) {
    size_t zeros = hq->index->soa_storage->zero_rows, keep = k + k / 2 + 4 + (zeros < HNSW_ZERO_ROWS_MAX ? zeros : HNSW_ZERO_ROWS_MAX);
    if (keep > ef) keep = ef;
    int rc = hnsw_search_sketched(hq, s, seed, 1, ef, keep, rn);
    return rc > 0 ? hnsw_search_layer(hq, s, 0, seed, 1, ef, rn) : rc;
}

/** Nodes gathered around one expanded node. */
typedef struct {
    size_t ids[2 * GV_HNSW_MAX_M];
    size_t n;
    size_t bridge[2 * GV_HNSW_MAX_M];
    size_t nbridge;
    size_t seen;
    size_t passed;
} HFrontier;

/** @brief Split the layer-0 neighbours of @p node into unscored allowed nodes and unopened bridges. */
static void hnsw_gather(const HQuery *hq, GV_HNSWScratch *s, size_t node, HFrontier *f) {
    const GV_HNSWIndex *ix = hq->index;
    const int32_t *nbs = nb_begin(ix, node, 0);
    size_t mx = max_nb_at_level(ix, 0);
    f->n = f->nbridge = f->seen = f->passed = 0;
    for (size_t i = 0; i < mx; ++i) {
        int32_t nb = gv_hnsw_nb_load(&nbs[i]);
        if (nb < 0) break;
        if ((size_t)nb >= ix->count) continue;
        int ok = hq_passes(hq, (size_t)nb);
        f->seen++;
        f->passed += (size_t)ok;
        if (s->visited[nb] == s->epoch) continue;
        if (ok) f->ids[f->n++] = (size_t)nb;
        else f->bridge[f->nbridge++] = (size_t)nb;
    }
    for (size_t i = 0; i < f->n; ++i) {
        s->visited[f->ids[i]] = s->epoch;
        hq_prefetch(hq, f->ids[i]);
    }
}

/** @brief Add the allowed neighbours of the bridges of @p f until it holds @p cap nodes. */
static void hnsw_cross_bridges(const HQuery *hq, GV_HNSWScratch *s, HFrontier *f, size_t cap) {
    const GV_HNSWIndex *ix = hq->index;
    for (size_t h = 0; h < f->nbridge; ++h) prefetch_L2(nb_begin(ix, f->bridge[h], 0));
    size_t mx = max_nb_at_level(ix, 0);
    for (size_t h = 0; h < f->nbridge && f->n < cap; ++h) {
        const int32_t *nbs = nb_begin(ix, f->bridge[h], 0);
        size_t i = 0;
        for (; i < mx && f->n < cap; ++i) {
            int32_t nb = gv_hnsw_nb_load(&nbs[i]);
            if (nb < 0) break;
            if ((size_t)nb >= ix->count || !hq_passes(hq, (size_t)nb) || s->visited[nb] == s->epoch) continue;
            s->visited[nb] = s->epoch;
            hq_prefetch(hq, (size_t)nb);
            f->ids[f->n++] = (size_t)nb;
        }
        if (f->n < cap) s->visited[f->bridge[h]] = s->epoch;
    }
}

#define HNSW_ONE_HOP_RATE 0.4
#define HNSW_PLAIN_SHARE 0.75
#define HNSW_SELECTIVE 0.1

/**
 * @brief Best-first search of layer 0 that measures allowed nodes only where the filter is selective.
 * @return 0, 1 when the walk ran dry or passed @p budget distances and an exact scan should answer, -1 on OOM.
 */
static int hnsw_search_allowed(const HQuery *hq, GV_HNSWScratch *s, const GV_HNSWPair *seeds, size_t nseeds,
                               size_t ef, size_t budget, size_t *out_n) {
    HFrontier f;
    float ds[2 * GV_HNSW_MAX_M];
    size_t cn = 0, rn = 0, m0 = max_nb_at_level(hq->index, 0);
    if (hnsw_push_seeds(hq, s, seeds, nseeds, ef, &cn, &rn) != 0) return -1;
    while (cn > 0) {
        GV_HNSWPair c = cand_pop(s, &cn);
        if (rn >= ef && c.d > s->res[0].d) break;
        if (*hq->work > budget) return 1;
        hnsw_gather(hq, s, c.id, &f);
        size_t from = f.n;
        if ((double)f.passed >= HNSW_ONE_HOP_RATE * (double)f.seen) {
            for (size_t i = 0; i < f.nbridge; ++i) {
                s->visited[f.bridge[i]] = s->epoch;
                f.ids[f.n++] = f.bridge[i];
            }
        } else {
            hnsw_cross_bridges(hq, s, &f, m0);
            from = f.n;
        }
        if (f.n == 0) continue;
        hq_dist_many(hq, f.ids, f.n, ds);
        for (size_t j = 0; j < f.n; ++j) {
            if (rn >= ef && ds[j] >= s->res[0].d) continue;
            if (cand_push(s, &cn, f.ids[j], ds[j]) != 0) return -1;
            if (j < from && !hq->index->nodes[f.ids[j]].deleted) res_push(s->res, &rn, ef, f.ids[j], ds[j]);
        }
    }
    *out_n = rn;
    return rn < ef;
}

/** @brief 1 when some node of @p sel is nearer to @p cand than @p d, on codes when @p s is given. */
static int hnsw_covered(const GV_HNSWIndex *ix, GV_HNSWScratch *s, size_t cand, float d,
                        const size_t *sel, size_t sn) {
    const float *cv = s ? NULL : hnsw_vec(ix, cand);
    const void *cc = s ? hnsw_sq_node(ix, s, cand) : NULL;
    for (size_t at = 0; at < sn; at += 4) {
        size_t m = sn - at < 4 ? sn - at : 4;
        const uint8_t *codes[4];
        float ds[4];
        for (size_t i = 0; i < m; ++i) {
            if (sel[at + i] == cand) return 1;
            if (s) codes[i] = hnsw_code(ix, sel[at + i]);
            else if (hnsw_cmp(ix, cv, hnsw_vec(ix, sel[at + i]), ix->distance_type) < d) return 1;
        }
        if (!s) continue;
        hnsw_sq_dists(ix, cc, codes, m, ds);
        for (size_t i = 0; i < m; ++i) {
            if (ds[i] < d) return 1;
        }
    }
    return 0;
}

/** HNSW diversity heuristic over ascending @p cands; pruned candidates are dropped so lists keep headroom. */
static size_t hnsw_select(const GV_HNSWIndex *ix, GV_HNSWScratch *s, const GV_HNSWPair *cands, size_t n,
                          size_t max_sel, size_t self, size_t *sel) {
    size_t sn = 0;
    for (size_t ci = 0; ci < n && sn < max_sel; ++ci) {
        size_t cn = cands[ci].id;
        if (cn == self || ix->nodes[cn].deleted) continue;
        if (!hnsw_covered(ix, s, cn, cands[ci].d, sel, sn)) sel[sn++] = cn;
    }
    return sn;
}

/** @brief Sort @p p, measured on codes from @p q; pairs too close for codes to order are measured exactly first and drop @p s. */
static GV_HNSWScratch *hnsw_sort_near(const GV_HNSWIndex *ix, GV_HNSWScratch *s, const float *q,
                                      GV_HNSWPair *p, size_t n) {
    float nearby = INFINITY;
    for (size_t i = 0; s && i < n; ++i) nearby = p[i].d < nearby ? p[i].d : nearby;
    if (s && nearby < ix->sq_noise) {
        hnsw_exact(ix, q, ix->distance_type, p, n);
        s = NULL;
    }
    qsort(p, n, sizeof(GV_HNSWPair), pair_cmp);
    return s;
}

/** @brief 1 when slot @p i of the link list @p nb can take a link: it is past the end or repeats the first link. */
static inline int hnsw_slot_free(const int32_t *nb, size_t i) {
    int32_t v = gv_hnsw_nb_load(&nb[i]);
    return v < 0 || (i > 0 && v == gv_hnsw_nb_load(&nb[0]));
}

/**
 * @brief Turn the list @p nb of @p max_n slots into the links @p sel under readers that walk it without a lock.
 *
 * A link that stays keeps its slot, so no reader can pass over it. New links take the slots of dropped ones, and a
 * slot left over in the middle repeats the first link until hnsw_slot_free() hands it out.
 */
static void hnsw_replace_links(int32_t *nb, size_t max_n, const size_t *sel, size_t sn) {
    uint8_t stays[2 * GV_HNSW_MAX_M] = {0};
    size_t fresh[2 * GV_HNSW_MAX_M], nf = 0, end = 0, at = 0;
    for (size_t k = 0; k < sn; ++k) {
        size_t i = 0;
        while (i < max_n && gv_hnsw_nb_load(&nb[i]) != (int32_t)sel[k]) ++i;
        if (i == max_n) {
            fresh[nf++] = sel[k];
            continue;
        }
        stays[i] = 1;
        end = i + 1 > end ? i + 1 : end;
    }
    for (size_t i = 0; i < max_n; ++i) {
        if (stays[i]) continue;
        if (at < nf) gv_hnsw_nb_store(&nb[i], (int32_t)fresh[at++]);
        else if (i >= end) gv_hnsw_nb_store(&nb[i], -1);
        else if (i > 0) gv_hnsw_nb_store(&nb[i], gv_hnsw_nb_load(&nb[0]));
    }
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

/** @brief Room made in the list @p sel of @p *sn links from @p from: a new slot, or that of the farthest link others back up. */
static size_t hnsw_make_room(const GV_HNSWIndex *ix, size_t from, const size_t *sel, size_t *sn, size_t max_n) {
    if (*sn < max_n) return (*sn)++;
    for (size_t i = max_n; i-- > 0;)
        if (hnsw_backlinked(ix, sel[i], from)) return i;
    return max_n;
}

/** @brief Add to the choice @p sel for @p from those of its @p n links @p ids that no other node is seen to link to. */
static size_t hnsw_keep_reachable(const GV_HNSWIndex *ix, size_t from, const size_t *ids, size_t n, size_t *sel, size_t sn,
                                  size_t max_n) {
    for (size_t j = 0; j < n; ++j) {
        size_t i = 0;
        while (i < sn && sel[i] != ids[j]) ++i;
        if (i < sn || hnsw_backlinked(ix, ids[j], from)) continue;
        size_t at = hnsw_make_room(ix, from, sel, &sn, max_n);
        if (at < max_n) sel[at] = ids[j];
    }
    return sn;
}

/** Re-select @p from's level-@p level list out of its current links plus the distinct @p extra candidates. */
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
        if (nb == from || ix->nodes[nb].deleted || (i > 0 && hnsw_slot_free(start, i))) continue;
        ids[n++] = nb;
    }
    size_t had = n;
    for (size_t e = 0; e < n_extra && n < CAP; ++e) {
        size_t nb = extra[e];
        if (nb == from || nb >= ix->count || ix->nodes[nb].deleted || ix->nodes[nb].level < level) continue;
        int dup = 0;
        for (size_t j = 0; j < had; ++j) {
            if (ids[j] == nb) { dup = 1; break; }
        }
        if (!dup) ids[n++] = nb;
    }
    HQuery hq = {.index = ix, .q = hnsw_vec(ix, from), .dt = ix->distance_type, .exclude = SIZE_MAX};
    ts_scratch_register();
    GV_HNSWScratch *s = &ts_scratch;
    if (!__atomic_load_n(&ix->sq_ready, __ATOMIC_ACQUIRE) || !hnsw_codes_serve(ix, ix->distance_type) ||
        hnsw_sq_room(ix, s) != 0) s = NULL;
    if (s) hq.sqq = hnsw_sq_node(ix, s, from);
    hq_dist_many(&hq, ids, n, ds);
    for (size_t i = 0; i < n; ++i) { c[i].id = ids[i]; c[i].d = ds[i]; }
    /* cppcheck-suppress uninitvar */
    s = hnsw_sort_near(ix, s, hq.q, c, n);
    size_t sn = hnsw_select(ix, s, c, n, max_n, from, sel);
    if (level > 0) {
        hnsw_replace_links(start, max_n, sel, sn);
        return;
    }
    for (int again = 0; again < 2; ++again) {
        size_t kept = hnsw_keep_reachable(ix, from, ids, had, sel, sn, max_n);
        if (again && kept == sn) break;
        sn = kept;
        hnsw_replace_links(start, max_n, sel, sn);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
    }
}

/** @brief Slot of @p from's level-@p level list that holds @p to, else its first free one, else the list length. */
static size_t hnsw_link_slot(const GV_HNSWIndex *ix, size_t from, size_t to, size_t level) {
    const int32_t *nb = nb_begin(ix, from, level);
    size_t max_n = max_nb_at_level(ix, level), i = 0, free_at = max_n;
    for (; i < max_n; ++i) {
        int32_t v = gv_hnsw_nb_load(&nb[i]);
        if (v == (int32_t)to) return i;
        if (free_at == max_n && hnsw_slot_free(nb, i)) free_at = i;
        if (v < 0) break;
    }
    return free_at;
}

/** Add the edge from->to at @p level, pruning when the list is full; caller holds from's stripe. */
static void add_link(GV_HNSWIndex *ix, size_t from, size_t to, size_t level) {
    int32_t *start = nb_begin(ix, from, level);
    size_t max_n = max_nb_at_level(ix, level), at = hnsw_link_slot(ix, from, to, level);
    for (size_t i = 0; at == max_n && i < max_n; ++i)
        if (ix->nodes[gv_hnsw_nb_load(&start[i])].deleted) at = i;
    if (at < max_n) gv_hnsw_nb_store(&start[at], (int32_t)to);
    else hnsw_reselect(ix, from, level, &to, 1);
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

void gv_hnsw_offer_links(GV_HNSWIndex *ix, size_t from, size_t level, const size_t *cand, size_t n) {
    pthread_mutex_t *mu = hnsw_stripe(ix, from);
    pthread_mutex_lock(mu);
    hnsw_reselect(ix, from, level, cand, n);
    pthread_mutex_unlock(mu);
}

void gv_hnsw_fill_link(GV_HNSWIndex *ix, size_t from, size_t to, size_t level, size_t keep) {
    pthread_mutex_t *mu = hnsw_stripe(ix, from);
    pthread_mutex_lock(mu);
    size_t i = hnsw_link_slot(ix, from, to, level);
    if (i + keep < max_nb_at_level(ix, level)) gv_hnsw_nb_store(nb_begin(ix, from, level) + i, (int32_t)to);
    pthread_mutex_unlock(mu);
}

void gv_hnsw_force_link(GV_HNSWIndex *ix, size_t from, size_t to, size_t level) {
    pthread_mutex_t *mu = hnsw_stripe(ix, from);
    pthread_mutex_lock(mu);
    size_t i = hnsw_link_slot(ix, from, to, level), last = max_nb_at_level(ix, level) - 1;
    gv_hnsw_nb_store(nb_begin(ix, from, level) + (i < last ? i : last), (int32_t)to);
    pthread_mutex_unlock(mu);
}

int gv_hnsw_swap_link(GV_HNSWIndex *ix, size_t from, size_t slot, int32_t old, size_t to) {
    pthread_mutex_t *mu = hnsw_stripe(ix, from);
    int32_t *nb = nb_begin(ix, from, 0);
    pthread_mutex_lock(mu);
    int same = gv_hnsw_nb_load(&nb[slot]) == old && (old >= 0 || slot == 0 || gv_hnsw_nb_load(&nb[slot - 1]) >= 0);
    if (same) gv_hnsw_nb_store(&nb[slot], (int32_t)to);
    pthread_mutex_unlock(mu);
    return same;
}

/** @brief Give @p node an in-edge when concurrent linking left it unreferenced. */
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
            if (v == (int32_t)node || hnsw_slot_free(ys, j)) {
                gv_hnsw_nb_store(&ys[j], (int32_t)node);
                pthread_mutex_unlock(mu);
                return;
            }
            float d = hnsw_cmp(ix, hnsw_vec(ix, (size_t)y), hnsw_vec(ix, (size_t)v), ix->distance_type);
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
    const float *nv = hnsw_vec(ix, node);
    size_t level = ix->nodes[node].level;
    size_t ep_level = ix->nodes[ep].level;
    size_t efc = __atomic_load_n(&ix->efConstruction, __ATOMIC_RELAXED);
    ts_scratch_register();
    GV_HNSWScratch *s = &ts_scratch;
    if (hnsw_scratch_reserve(s, ix->count, efc) != 0) return -1;
    size_t work = 0;
    HQuery hq = {.index = ix, .q = nv, .dt = ix->distance_type, .exclude = node, .work = &work};
    hnsw_use_codes(&hq, s);
    size_t cur = (ep_level > level) ? hnsw_greedy(&hq, ep, level) : ep;
    size_t top = level < ep_level ? level : ep_level;
    size_t few[2 * GV_HNSW_MAX_M], *own = top == 0 ? few : (size_t *)gv_alloc((top + 1) * sizeof(few));
    size_t few_n = 0, *own_n = top == 0 ? &few_n : (size_t *)gv_calloc(top + 1, sizeof(size_t));
    int rc = own && own_n ? 0 : -1;

    GV_HNSWPair *seeds = s->aux;
    seeds[0].id = cur;
    seeds[0].d = hq_dist(&hq, cur);
    size_t nseeds = 1;
    for (size_t lc = top + 1; rc == 0 && lc-- > 0; ) {
        size_t rn = 0, *sel = own + lc * (sizeof(few) / sizeof(few[0]));
        rc = lc == 0 ? hnsw_search_sketched(&hq, s, seeds, nseeds, efc, efc, &rn) : 1;
        if (rc > 0) rc = hnsw_search_layer(&hq, s, lc, seeds, nseeds, efc, &rn);
        if (rc != 0 || rn == 0) continue;
        memcpy(seeds, s->res, rn * sizeof(GV_HNSWPair));
        nseeds = rn;
        GV_HNSWScratch *sq = hnsw_sort_near(ix, hq.sqq ? s : NULL, nv, seeds, nseeds);
        size_t max_n = max_nb_at_level(ix, lc);
        size_t sn = hnsw_select(ix, sq, seeds, nseeds, ix->M < max_n ? ix->M : max_n, node, sel);
        int32_t *start = nb_begin(ix, node, lc);
        pthread_mutex_t *mu = hnsw_stripe(ix, node);
        pthread_mutex_lock(mu);
        if (gv_hnsw_nb_load(&start[0]) < 0) {
            for (size_t i = 0; i < max_n; ++i) gv_hnsw_nb_store(&start[i], i < sn ? (int32_t)sel[i] : -1);
        } else {
            hnsw_reselect(ix, node, lc, sel, sn);
        }
        pthread_mutex_unlock(mu);
        own_n[lc] = sn;
        if (hq.sqq && !sq && lc > 0)
            for (size_t i = 0; i < nseeds; ++i) seeds[i].d = hq_dist(&hq, seeds[i].id);
    }
    for (size_t lc = 0; rc == 0 && lc <= top; ++lc)
        for (size_t i = 0; i < own_n[lc]; ++i) add_link_locked(ix, own[lc * (sizeof(few) / sizeof(few[0])) + i], node, lc);
    if (top > 0) {
        gv_free(own);
        gv_free(own_n);
    }
    return rc;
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
    index->sq_int = gv_sq8_int_kernel();
    index->rand_seed = 0x9e3779b9u;
    index->entry_point = SIZE_MAX;
    index->count = 0;
    index->nodes_capacity = 1024;

    index->nodes = (GV_HNSWNode *)gv_calloc(index->nodes_capacity, sizeof(GV_HNSWNode));
    if (!index->nodes) goto fail;

    index->max_level_alloc = index->maxLevel + 1;
    index->cum_nb_per_level = (size_t *)gv_calloc(index->max_level_alloc + 1, sizeof(size_t));
    if (!index->cum_nb_per_level) goto fail;
    build_cum_nb_per_level(index);

    size_t nb_per_node_l0 = 2 * index->M;
    index->neighbors_capacity = index->nodes_capacity * nb_per_node_l0;
    index->neighbors_size = 0;
    index->neighbors = (int32_t *)gv_alloc(index->neighbors_capacity * sizeof(int32_t));
    index->offsets = (size_t *)gv_calloc(index->nodes_capacity, sizeof(size_t));
    if (!index->neighbors || !index->offsets) goto fail;
    memset(index->neighbors, 0xFF, index->neighbors_capacity * sizeof(int32_t));

    index->link_mu = (GV_HNSWStripe *)gv_aligned_alloc(GV_HNSW_LOCK_STRIPES * sizeof(GV_HNSWStripe), 64);
    if (!index->link_mu) goto fail;
    for (size_t i = 0; i < GV_HNSW_LOCK_STRIPES; ++i) pthread_mutex_init(&index->link_mu[i].mu, NULL);
    pthread_mutex_init(&index->ep_mu, NULL);

    if (soa_storage) {
        index->soa_storage = soa_storage;
        index->soa_storage_owned = 0;
    } else {
        index->soa_storage = soa_storage_create(dimension, 1024);
        if (!index->soa_storage) goto fail;
        index->soa_storage_owned = 1;
    }
    return index;

fail:
    gv_hnsw_destroy(index);
    return NULL;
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

/** @brief Resize an array of @p old_n bytes that may live in the snapshot mapping @p rg; NULL on failure. */
static void *hnsw_regrow(GV_HNSWIndex *ix, GV_PfRegion *rg, void *p, size_t old_n, size_t new_n) {
    if (rg->addr == NULL) return gv_realloc(p, new_n);
    void *q = gv_alloc(new_n);
    if (q == NULL) return NULL;
    memcpy(q, p, old_n < new_n ? old_n : new_n);
    gv_pf_region_free(ix->pf, rg);
    return q;
}

/** @brief Free an array that may live in the snapshot mapping @p rg. */
static void hnsw_release(GV_HNSWIndex *ix, GV_PfRegion *rg, void *p) {
    if (rg->addr != NULL) gv_pf_region_free(ix->pf, rg);
    else gv_free(p);
}

void gv_hnsw_replace_neighbors(GV_HNSWIndex *ix, int32_t *nb, size_t slots) {
    hnsw_release(ix, &ix->nb_region, ix->neighbors);
    ix->neighbors = nb;
    ix->neighbors_size = ix->neighbors_capacity = slots;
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
        uint8_t *nsq = (uint8_t *)hnsw_regrow(index, &index->sq_region, index->sq,
                                              index->count * index->dimension, new_cap * index->dimension);
        if (!nsq) return -1;
        index->sq = nsq;
    }
    index->nodes_capacity = new_cap;
    return 0;
}

/** @brief Resize the link array to @p cap slots; 0 or -1. */
static int hnsw_grow_neighbors(GV_HNSWIndex *index, size_t cap) {
    int32_t *nb = (int32_t *)hnsw_regrow(index, &index->nb_region, index->neighbors,
                                         index->neighbors_capacity * sizeof(int32_t), cap * sizeof(int32_t));
    if (!nb) return -1;
    index->neighbors = nb;
    index->neighbors_capacity = cap;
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
    if (nb_needed > index->neighbors_capacity && hnsw_grow_neighbors(index, nb_needed + (nb_needed >> 2)) != 0) return -1;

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
        if (hnsw_grow_neighbors(index, new_cap) != 0) return -1;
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
    if (ix->sq_mode < 0 || ix->use_binary_quant || !hnsw_codes_serve(ix, ix->distance_type) ||
        ix->distance_type > GV_DISTANCE_DOT_PRODUCT) return 0;
    return ix->sq_mode > 0 || ix->dimension >= GV_HNSW_SQ_MIN_DIM;
}

/** @brief Write node @p node's code from its float vector. */
static void hnsw_sq_encode(GV_HNSWIndex *ix, size_t node) {
    hnsw_sq_round(ix, hnsw_vec(ix, node), ix->sq + node * ix->dimension);
}

typedef struct {
    GV_HNSWIndex *ix;
    void (*fn)(GV_HNSWIndex *, size_t);
    size_t from, to;
} NodeRange;

/** @brief Visit a node range on a worker thread. */
static void *hnsw_range_run(void *arg) {
    NodeRange *r = (NodeRange *)arg;
    /* cppcheck-suppress uninitvar */
    for (size_t i = r->from; i < r->to; ++i) r->fn(r->ix, i);
    return NULL;
}

/** @brief Call @p fn on every node of [@p from, @p to), on eight threads when the range is large. */
static void hnsw_for_nodes(GV_HNSWIndex *ix, size_t from, size_t to, void (*fn)(GV_HNSWIndex *, size_t)) {
    size_t n = to - from, threads = n >= GV_HNSW_SQ_SAMPLE ? 8 : 1, spawned = 0;
    pthread_t th[8];
    NodeRange rg[8];
    for (size_t t = 0; t < threads; ++t) rg[t] = (NodeRange){ix, fn, from + n * t / threads, from + n * (t + 1) / threads};
    for (size_t t = 1; t < threads; ++t) {
        if (pthread_create(&th[spawned], NULL, hnsw_range_run, &rg[t]) == 0) spawned++;
        else hnsw_range_run(&rg[t]);
    }
    hnsw_range_run(&rg[0]);
    for (size_t t = 0; t < spawned; ++t) pthread_join(th[t], NULL);
}

/** @brief Take the origins at @p lo, the scales behind them and room for weights as @p ix's code space, one shared step when @p one. */
static void hnsw_sq_space(GV_HNSWIndex *ix, float *lo, int one) {
    size_t dim = ix->dimension;
    float *inv = lo + dim, *w = inv + dim, sum = 0.0f;
    const float half = ix->distance_type == GV_DISTANCE_COSINE ? 0.5f : 1.0f;
    for (size_t j = 0; j < dim; ++j) {
        w[j] = inv[j] > 0.0f ? half / (inv[j] * inv[j]) : 0.0f;
        sum += w[j];
    }
    ix->sq_step2 = one ? w[0] : 0.0f;
    ix->sq_noise = 4.0f * sum;
    ix->sq_lo = lo;
    ix->sq_inv = inv;
    ix->sq_w = w;
}

/** @brief Install the code space at @p lo (taken, see ::hnsw_sq_space), encode every node, then publish; 0 or -1. */
static int hnsw_sq_apply(GV_HNSWIndex *ix, float *lo, int one) {
    size_t dim = ix->dimension, n = ix->count;
    uint8_t *sq = (uint8_t *)gv_alloc((ix->nodes_capacity ? ix->nodes_capacity : 1) * dim);
    if (!sq) {
        gv_free(lo);
        return -1;
    }
    float *inv = lo + dim;
    for (size_t j = 0; j < dim; ++j) {
        if (!isfinite(lo[j]) || !isfinite(inv[j]) || inv[j] < 0.0f) lo[j] = inv[j] = 0.0f;
        one = one && inv[j] == inv[0] && inv[j] > 0.0f;
    }
    hnsw_release(ix, &ix->sq_region, ix->sq);
    gv_free(ix->sq_lo);
    ix->pf_sq_nodes = 0;
    ix->sq = sq;
    hnsw_sq_space(ix, lo, one);
    hnsw_for_nodes(ix, 0, n, hnsw_sq_encode);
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
        const float *v = hnsw_vec(ix, i), unit = hnsw_sq_unit(ix, v);
        for (size_t j = 0; j < dim; ++j) {
            float x = v[j] * unit;
            if (!isfinite(x)) continue;
            if (x < lo[j]) lo[j] = x;
            if (x > hi[j]) hi[j] = x;
        }
    }
    float *inv = lo + dim, widest = 0.0f;
    double sum2 = 0.0;
    for (size_t j = 0; j < dim; ++j) {
        float span = hi[j] - lo[j];
        if (!isfinite(lo[j])) lo[j] = 0.0f;
        hi[j] = isfinite(span) ? span : 0.0f;
        inv[j] = hi[j] > 0.0f ? 255.0f / hi[j] : 0.0f;
        sum2 += (double)hi[j] * hi[j];
        if (hi[j] > widest) widest = hi[j];
    }
    int one = widest > 0.0f && isfinite(GV_HNSW_SQ_ONE_TOP / widest) && sum2 * GV_HNSW_SQ_ONE_STEP >= (double)dim * widest * widest;
    if (one) {
        for (size_t j = 0; j < dim; ++j) {
            lo[j] -= 0.5f * (widest - hi[j]);
            inv[j] = GV_HNSW_SQ_ONE_TOP / widest;
        }
    }
    gv_free(hi);
    return hnsw_sq_apply(ix, lo, one);
}

/** Initialise node @p node_idx for storage row @p vi at @p level (no links yet). */
static int hnsw_init_node(GV_HNSWIndex *index, size_t node_idx, size_t vi, size_t level) {
    index->nodes[node_idx].vector_index = vi;
    index->nodes[node_idx].vec = soa_storage_get_data(index->soa_storage, vi);
    index->nodes[node_idx].binary_vector = NULL;
    index->nodes[node_idx].level = level;
    index->nodes[node_idx].deleted = 0;
    if (index->nodes[node_idx].vec == NULL) return -1;
    if (index->sq_ready && !index->bulk) hnsw_sq_encode(index, node_idx);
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

void gv_hnsw_floor_settle(GV_HNSWIndex *ix) {
    size_t cur = __atomic_load_n(&ix->link_floor, __ATOMIC_ACQUIRE);
    size_t f = cur;
    while (f < ix->count && gv_hnsw_linked(ix, f)) ++f;
    while (f > cur &&
           !__atomic_compare_exchange_n(&ix->link_floor, &cur, f, 1, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {
    }
}

#define GV_HNSW_TAIL_MIN 512u
#define GV_HNSW_TAIL_KEEP 65536u

/** @brief Sketch node @p node, which the tail already has room for. */
static void hnsw_tail_set(GV_HNSWIndex *ix, size_t node) {
    GV_HNSWSketch *sk = ix->tail;
    GV_HNSWSketchRow *r = gv_hnsw_sketch_terms(sk, gv_hnsw_sketch_code(sk, node - sk->base));
    if (gv_hnsw_sketch_set(sk, node - sk->base, hnsw_vec(ix, node)) != 0) *r = (GV_HNSWSketchRow){.err = INFINITY};
    r->tag = gv_hnsw_tag(ix, node);
}

void gv_hnsw_tail_release(void *index_ptr) {
    GV_HNSWIndex *ix = (GV_HNSWIndex *)index_ptr;
    if (!ix || ix->tail_all) return;
    gv_hnsw_sketch_free(ix->tail);
    ix->tail = NULL;
}

int gv_hnsw_tail_idle(const void *index_ptr) {
    const GV_HNSWIndex *ix = (const GV_HNSWIndex *)index_ptr;
    return ix && ix->tail && !__atomic_load_n(&ix->tail_all, __ATOMIC_ACQUIRE) && ix->tail->cap > GV_HNSW_TAIL_KEEP &&
           __atomic_load_n(&ix->n_unlinked, __ATOMIC_ACQUIRE) == 0;
}

/** @brief Empty sketches with room for every node from @p from on, centred on the mean of a sample of them; NULL on failure. */
static GV_HNSWSketch *hnsw_tail_create(const GV_HNSWIndex *ix, size_t from) {
    size_t n = ix->count - from, dim = ix->dimension;
    float *mean = (float *)gv_calloc(dim, sizeof(float));
    if (!mean) return NULL;
    size_t step = n > GV_HNSW_TAIL_MIN ? n / GV_HNSW_TAIL_MIN : 1, seen = 0;
    for (size_t i = from; i < ix->count; i += step) {
        const float *v = hnsw_vec(ix, i);
        int ok = 1;
        for (size_t j = 0; j < dim && ok; ++j) ok = isfinite(v[j]);
        for (size_t j = 0; j < dim && ok; ++j) mean[j] += v[j];
        seen += (size_t)ok;
    }
    for (size_t j = 0; j < dim && seen > 0; ++j) mean[j] /= (float)seen;
    GV_HNSWSketch *sk = gv_hnsw_sketch_create(dim, mean, from);
    gv_free(mean);
    if (sk && gv_hnsw_sketch_reserve(sk, n) != 0) {
        gv_hnsw_sketch_free(sk);
        return NULL;
    }
    return sk;
}

/** @brief Give every node from the link watermark on room for a sketch. */
static void hnsw_tail_start(GV_HNSWIndex *ix) {
    ix->tail = hnsw_tail_create(ix, __atomic_load_n(&ix->link_floor, __ATOMIC_ACQUIRE));
}

#define GV_HNSW_SKETCH_MIN_DIM 192u
#define GV_HNSW_SKETCH_PROBES 64u
#define GV_HNSW_SKETCH_REGROW 8u

/** @brief 1 when walks of @p ix should go by sketches of all its nodes. */
static int hnsw_sketch_wanted(const GV_HNSWIndex *ix) {
    return __atomic_load_n(&ix->sq_ready, __ATOMIC_ACQUIRE) && !ix->use_binary_quant && ix->dimension >= GV_HNSW_SKETCH_MIN_DIM;
}

/** @brief Learn from some nodes how far estimates of @p sk are off; 0 or -1. */
static int hnsw_sketch_probe(const GV_HNSWIndex *ix, GV_HNSWSketch *sk) {
    size_t step = ix->count > GV_HNSW_SKETCH_PROBES ? ix->count / GV_HNSW_SKETCH_PROBES : 1, seen = 0;
    double err = 0.0, rel = 0.0;
    for (size_t i = 0; i < ix->count; i += step) {
        if (gv_hnsw_sketch_set(sk, 0, hnsw_vec(ix, i)) != 0) return -1;
        const GV_HNSWSketchRow *r = gv_hnsw_sketch_terms(sk, sk->rows);
        if (!isfinite(r->err) || !(r->len > 0.0f)) continue;
        err += r->err;
        rel += r->err / r->len;
        seen++;
    }
    if (seen == 0) return -1;
    sk->err = (float)(err / (double)seen);
    sk->err_len = (float)(rel / (double)seen);
    return 0;
}

/** @brief Publish empty sketches for all nodes unless another thread did; shared access suffices while there are none. */
static void hnsw_sketch_start(GV_HNSWIndex *ix) {
    if (__atomic_exchange_n(&ix->tail_busy, 1, __ATOMIC_ACQUIRE)) return;
    if (!__atomic_load_n(&ix->tail_all, __ATOMIC_RELAXED) && !ix->tail) {
        GV_HNSWSketch *sk = hnsw_tail_create(ix, 0);
        int ok = sk && hnsw_sketch_probe(ix, sk) == 0;
        __atomic_store_n(&ix->tail_at, ix->count, __ATOMIC_RELEASE);
        if (ok) {
            __atomic_store_n(&ix->tail, sk, __ATOMIC_RELEASE);
            __atomic_store_n(&ix->tail_all, 1, __ATOMIC_RELEASE);
        } else {
            gv_hnsw_sketch_free(sk);
        }
    }
    __atomic_store_n(&ix->tail_busy, 0, __ATOMIC_RELEASE);
}

/** @brief Start sketching all nodes when walks should use that, anew once the index has outgrown the centre; exclusive access. */
static void hnsw_sketch_renew(GV_HNSWIndex *ix) {
    if (!hnsw_sketch_wanted(ix) || ix->count / GV_HNSW_SKETCH_REGROW < ix->tail_at || gv_pf_pending(ix->pf)) return;
    gv_hnsw_sketch_free(ix->tail);
    ix->tail = NULL;
    ix->tail_all = 0;
    ix->pf_sk_nodes = 0;
    hnsw_sketch_start(ix);
}

/** @brief Sketch every node that has none, on several threads; exclusive access. */
static void hnsw_sketch_rest(GV_HNSWIndex *ix) {
    hnsw_sketch_renew(ix);
    if (!ix->tail_all) return;
    if (gv_hnsw_sketch_reserve(ix->tail, ix->count) != 0) return;
    hnsw_for_nodes(ix, ix->tail->n, ix->count, hnsw_tail_set);
    ix->tail->n = ix->count;
}

/** @brief Make room to sketch the newest node; gv_hnsw_tail_extend fills it in later. */
static void hnsw_tail_add(GV_HNSWIndex *ix) {
    if (ix->use_binary_quant) return;
    hnsw_sketch_renew(ix);
    if (ix->tail_all) {
        (void)gv_hnsw_sketch_reserve(ix->tail, ix->count);
        return;
    }
    GV_HNSWSketch *sk = ix->tail;
    size_t floor = __atomic_load_n(&ix->link_floor, __ATOMIC_ACQUIRE);
    if (sk && (floor + 1 >= ix->count || floor < sk->base)) {
        gv_hnsw_tail_release(ix);
        sk = NULL;
    }
    if (!sk) {
        if (ix->count - floor >= GV_HNSW_TAIL_MIN) hnsw_tail_start(ix);
        return;
    }
    if (floor - sk->base > sk->n) {
        sk->base = floor;
        sk->n = 0;
    } else if (floor - sk->base > sk->n / 2) {
        gv_hnsw_sketch_drop(sk, floor - sk->base);
    }
    if (gv_hnsw_sketch_reserve(sk, ix->count - sk->base) != 0) gv_hnsw_tail_release(ix);
}

#define GV_HNSW_TAIL_RUN 128u
#define GV_HNSW_QUERY_RUN 32u

/** @brief gv_hnsw_tail_extend for at most @p run nodes. */
static void hnsw_tail_more(GV_HNSWIndex *ix, size_t run) {
    GV_HNSWSketch *sk = __atomic_load_n(&ix->tail, __ATOMIC_ACQUIRE);
    if (!sk) return;
    size_t from = sk->base + __atomic_load_n(&sk->n, __ATOMIC_RELAXED), to = sk->base + sk->cap;
    if (to > ix->count) to = ix->count;
    if (to < from + 64 || __atomic_exchange_n(&ix->tail_busy, 1, __ATOMIC_ACQUIRE)) return;
    from = sk->base + __atomic_load_n(&sk->n, __ATOMIC_RELAXED);
    if (to > from + run) to = from + run;
    for (size_t i = from; i < to; ++i) hnsw_tail_set(ix, i);
    if (to > from) __atomic_store_n(&sk->n, to - sk->base, __ATOMIC_RELEASE);
    __atomic_store_n(&ix->tail_busy, 0, __ATOMIC_RELEASE);
}

void gv_hnsw_tail_extend(void *index_ptr) {
    if (index_ptr) hnsw_tail_more((GV_HNSWIndex *)index_ptr, GV_HNSW_TAIL_RUN);
}

/** @brief Let a query sketch a few nodes of an index that came without sketches, once its file is verified. */
static void hnsw_sketch_catch_up(GV_HNSWIndex *ix) {
    if (!hnsw_sketch_wanted(ix) || ix->count < GV_HNSW_SQ_TRAIN || gv_pf_pending(ix->pf)) return;
    if (!__atomic_load_n(&ix->tail_at, __ATOMIC_ACQUIRE) && !__atomic_load_n(&ix->tail, __ATOMIC_ACQUIRE)) hnsw_sketch_start(ix);
    if (__atomic_load_n(&ix->tail_all, __ATOMIC_ACQUIRE)) hnsw_tail_more(ix, GV_HNSW_QUERY_RUN);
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
    if (index->bulk) return 0;
    if (!index->sq_ready && index->count >= GV_HNSW_SQ_TRAIN) (void)hnsw_sq_train(index);
    hnsw_tail_add(index);
    return 0;
}

void gv_hnsw_bulk_begin(void *index_ptr) {
    GV_HNSWIndex *index = (GV_HNSWIndex *)index_ptr;
    if (!index || index->bulk) return;
    gv_hnsw_tail_release(index);
    index->bulk = 1;
    index->bulk_from = index->count;
}

void gv_hnsw_bulk_end(void *index_ptr) {
    GV_HNSWIndex *index = (GV_HNSWIndex *)index_ptr;
    if (!index || !index->bulk) return;
    index->bulk = 0;
    if (index->sq_ready) hnsw_for_nodes(index, index->bulk_from, index->count, hnsw_sq_encode);
    else if (index->count >= GV_HNSW_SQ_TRAIN) (void)hnsw_sq_train(index);
    hnsw_sketch_rest(index);
    size_t floor = __atomic_load_n(&index->link_floor, __ATOMIC_ACQUIRE);
    if (index->use_binary_quant || index->tail_all || index->count - floor < GV_HNSW_TAIL_MIN) return;
    hnsw_tail_start(index);
    if (!index->tail) return;
    hnsw_for_nodes(index, floor, index->count, hnsw_tail_set);
    index->tail->n = index->count - floor;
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

/** @brief A neighbour of @p node on its highest linked level to enter the graph at, or SIZE_MAX. */
static size_t hnsw_other_entry(const GV_HNSWIndex *ix, size_t node) {
    for (size_t lv = ix->nodes[node].level + 1; lv-- > 0;) {
        int32_t v = gv_hnsw_nb_load(nb_begin(ix, node, lv));
        if (v >= 0) return (size_t)v;
    }
    return SIZE_MAX;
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
            ep = hnsw_other_entry(ix, node);
            return ep == SIZE_MAX ? 0 : hnsw_connect(ix, node, ep);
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

void gv_hnsw_raise_entry(GV_HNSWIndex *ix, size_t node) {
    pthread_mutex_lock(&ix->ep_mu);
    size_t ep = gv_hnsw_ep_load(ix);
    if (!ix->nodes[node].deleted &&
        (ep == SIZE_MAX || ix->nodes[ep].deleted || ix->nodes[node].level > ix->nodes[ep].level)) gv_hnsw_ep_store(ix, node);
    pthread_mutex_unlock(&ix->ep_mu);
}

void gv_hnsw_publish(GV_HNSWIndex *ix, size_t node) {
    const GV_HNSWNode *nd = &ix->nodes[node];
    if (!nd->deleted && (nd->moved || gv_hnsw_nb_load(nb_begin(ix, node, 0)) < 0)) return;
    if (hnsw_try_claim(ix, node)) hnsw_finish_link(ix, node, 1);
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
        gv_hnsw_floor_settle(index);
        gv_hnsw_tail_extend(index);
        return 0;
    }
    (void)gv_hnsw_delete(index, node);
    index->nodes[node].link_state = GV_HNSW_LINKED;
    __atomic_sub_fetch(&index->n_unlinked, 1, __ATOMIC_RELAXED);
    __atomic_sub_fetch(&index->n_link_failed, 1, __ATOMIC_RELAXED);
    soa_storage_mark_deleted(index->soa_storage, vector_index);
    gv_hnsw_floor_settle(index);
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
    size_t node = gv_hnsw_node_of(index, vector_index);
    if (node == SIZE_MAX) return 0;
    int rc = hnsw_link_node(index, node, 1);
    if (__atomic_load_n(&index->n_link_failed, __ATOMIC_RELAXED) > 0) (void)hnsw_link_all(index, 0);
    gv_hnsw_floor_settle(index);
    return rc;
}

int gv_hnsw_link_pending(void *index_ptr) {
    if (!index_ptr) return -1;
    int rc = hnsw_link_all((GV_HNSWIndex *)index_ptr, 1);
    gv_hnsw_floor_settle((GV_HNSWIndex *)index_ptr);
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
    int rescue;     /**< Give linked nodes lost in-edges back instead of linking pending ones. */
} LinkJob;

/** Link worker: pulls the next storage row (or node, when @c vecs is NULL) off a shared counter. */
static void *link_worker(void *arg) {
    LinkJob *j = (LinkJob *)arg;
    for (;;) {
        size_t i = __atomic_fetch_add(&j->next, 1, __ATOMIC_RELAXED);
        if (i >= j->n) break;
        size_t node = i;
        if (j->vecs != NULL) {
            node = gv_hnsw_node_of(j->ix, j->vecs[i]);
            if (node == SIZE_MAX) continue;
        }
        if (gv_hnsw_linked(j->ix, node)) {
            if (j->rescue) hnsw_rescue(j->ix, node);
        } else if (!j->rescue && hnsw_link_node(j->ix, node, 1) != 0) {
            __atomic_store_n(&j->failed, 1, __ATOMIC_RELAXED);
        }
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
        long c = gv_get_cpu_count();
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
    gv_hnsw_floor_settle(ix);
    return job.failed ? -1 : 0;
}

int gv_hnsw_link_next(void *index_ptr) {
    GV_HNSWIndex *ix = (GV_HNSWIndex *)index_ptr;
    if (!ix || __atomic_load_n(&ix->n_unlinked, __ATOMIC_ACQUIRE) == 0) return 0;
    for (size_t i = __atomic_load_n(&ix->link_floor, __ATOMIC_ACQUIRE); i < ix->count; ++i) {
        if (!hnsw_try_claim(ix, i)) continue;
        int rc = hnsw_link_claimed(ix, i);
        if (rc == 0) hnsw_rescue(ix, i);
        hnsw_finish_link(ix, i, rc == 0);
        gv_hnsw_floor_settle(ix);
        return rc == 0 ? 1 : -1;
    }
    gv_hnsw_floor_settle(ix);
    return 0;
}

size_t gv_hnsw_link_floor(const void *index_ptr) {
    return index_ptr ? __atomic_load_n(&((const GV_HNSWIndex *)index_ptr)->link_floor, __ATOMIC_ACQUIRE) : 0;
}

void gv_hnsw_rescue_range(void *index_ptr, size_t from, size_t to) {
    GV_HNSWIndex *ix = (GV_HNSWIndex *)index_ptr;
    if (!ix) return;
    for (size_t i = from; i < to && i < ix->count; ++i)
        if (gv_hnsw_linked(ix, i)) hnsw_rescue(ix, i);
}

int gv_hnsw_seeded(const void *index_ptr) {
    const GV_HNSWIndex *ix = (const GV_HNSWIndex *)index_ptr;
    return ix && ix->count - __atomic_load_n(&ix->n_unlinked, __ATOMIC_ACQUIRE) >= GV_HNSW_SERIAL_SEED;
}

/** Result heap of a tail scan plus the nearest few of it, whose worst distance is the pruning limit. */
typedef struct {
    GV_HNSWPair *res, *nearby;
    size_t *rn;
    size_t ef, near_n, near_cap;
} TailHeaps;

/** @brief Measure the @p m nodes of @p ids and keep the nearest. */
static void hnsw_push_many(const HQuery *hq, TailHeaps *h, const size_t *ids, size_t m) {
    float ds[64];
    hq_dist_many(hq, ids, m, ds);
    for (size_t j = 0; j < m; ++j) {
        res_push(h->res, h->rn, h->ef, ids[j], ds[j]);
        res_push(h->nearby, &h->near_n, h->near_cap, ids[j], ds[j]);
    }
}

/** @brief Scan every node at or above the link watermark, skipping rows whose sketch proves them too far. */
static void hnsw_scan_unlinked(const HQuery *hq, GV_HNSWScratch *s, size_t from, size_t k, size_t ef, size_t *rn) {
    const GV_HNSWIndex *ix = hq->index;
    const GV_HNSWSketch *sk = hq->qbin ? NULL : __atomic_load_n(&ix->tail, __ATOMIC_ACQUIRE);
    size_t ids[64], m = 0;
    float low[64];
    TailHeaps h = {.res = s->res, .nearby = s->aux, .rn = rn, .ef = ef, .near_cap = k + k / 2 + 4 < ef ? k + k / 2 + 4 : ef};
    for (size_t j = 0; j < *rn; ++j) res_push(h.nearby, &h.near_n, h.near_cap, s->res[j].id, s->res[j].d);
    GV_HNSWSketchQuery sq;
    const size_t sketched = sk ? sk->base + __atomic_load_n(&sk->n, __ATOMIC_ACQUIRE) : 0;
    if (sk && (from < sk->base || from >= sketched ||
               gv_hnsw_sketch_query(&sq, sk, hq->q, hq->dt) != 0)) sk = NULL;
    for (size_t at = from; at < ix->count; at += 64) {
        size_t n = ix->count - at < 64 ? ix->count - at : 64;
        int bound = sk && at + n <= sketched && h.near_n == h.near_cap;
        if (bound) gv_hnsw_sketch_bounds(&sq, at - sk->base, n, low);
        for (size_t j = 0; j < n; ++j) {
            size_t i = at + j;
            if ((bound && low[j] > h.nearby[0].d) || s->visited[i] == s->epoch || !hq_eligible(hq, i)) continue;
            s->visited[i] = s->epoch;
            prefetch_L2(hq->sqq ? (const void *)hnsw_code(ix, i) : (const void *)hnsw_vec(ix, i));
            ids[m++] = i;
            if (m < 64) continue;
            hnsw_push_many(hq, &h, ids, m);
            m = 0;
        }
    }
    if (m > 0) hnsw_push_many(hq, &h, ids, m);
    if (sk) gv_hnsw_sketch_query_free(&sq);
}

int gv_hnsw_fits_metric(const void *index_ptr, GV_DistanceType metric) {
    const GV_HNSWIndex *ix = (const GV_HNSWIndex *)index_ptr;
    return !ix || metric == ix->distance_type || !__atomic_load_n(&ix->sq_ready, __ATOMIC_ACQUIRE) ||
           soa_storage_norms(ix->soa_storage) == GV_SOA_NORMS_UNKNOWN || hnsw_codes_serve(ix, metric);
}

GV_DistanceType gv_hnsw_metric(const void *index_ptr) {
    return index_ptr ? ((const GV_HNSWIndex *)index_ptr)->distance_type : GV_DISTANCE_EUCLIDEAN;
}

size_t gv_hnsw_unlinked_count(const void *index_ptr) {
    if (!index_ptr) return 0;
    return __atomic_load_n(&((const GV_HNSWIndex *)index_ptr)->n_unlinked, __ATOMIC_ACQUIRE);
}

#define HNSW_BRUTE_BATCH 32u

typedef struct {
    const HQuery *hq;
    GV_HNSWScratch *s;
    size_t *rn;
    size_t cap;
    size_t ids[HNSW_BRUTE_BATCH];
    size_t n;
} HBrute;

/** @brief Measure the pending nodes of @p b. */
static void hnsw_brute_flush(HBrute *b) {
    float ds[HNSW_BRUTE_BATCH];
    if (b->n == 0) return;
    hq_dist_many(b->hq, b->ids, b->n, ds);
    for (size_t i = 0; i < b->n; ++i) res_push(b->s->res, b->rn, b->cap, b->ids[i], ds[i]);
    b->n = 0;
}

static int hnsw_brute_visit(uint64_t id, void *ctx) {
    HBrute *b = (HBrute *)ctx;
    const GV_HNSWIndex *ix = b->hq->index;
    size_t node = gv_hnsw_node_of(ix, id);
    if (node == SIZE_MAX || !hq_eligible(b->hq, node)) return 0;
    hq_prefetch(b->hq, node);
    b->ids[b->n++] = node;
    if (b->n == HNSW_BRUTE_BATCH) hnsw_brute_flush(b);
    return 0;
}

/** @brief Measure every allowed node, on 8-bit codes when @p hq has them, keeping the @p cap nearest. */
static void hnsw_scan_allowed(HQuery *hq, GV_HNSWScratch *s, size_t cap, size_t *rn) {
    if (hq->work && !hq->sqq) {
        gv_search_work_add(0, *hq->work);
        *hq->work = 0;
    }
    hq->qbin = NULL;
    *rn = 0;
    HBrute b = {.hq = hq, .s = s, .rn = rn, .cap = cap};
    gv_id_bitmap_iterate(hq->allowed, hnsw_brute_visit, &b);
    hnsw_brute_flush(&b);
}

#define GV_HNSW_FILTER_SEEDS 32u
#define HNSW_WALK_PER_EF 18.0
#define HNSW_WALK_SPREAD 4
#define HNSW_FILTER_BEAM 50u
#define HNSW_WALK_MISS_DIMS 1500.0
#define HNSW_WALK_SPARSE 0.025
#define HNSW_WALK_THIN 0.06
#define HNSW_PLAIN_PER_SLOT 20.0

/** @brief 1 when every node holds the storage row of its own number, so row bits can be read by node. */
static int hnsw_in_order(GV_HNSWIndex *ix) {
    size_t from = __atomic_load_n(&ix->in_order, __ATOMIC_RELAXED), n = from;
    while (n < ix->count && ix->nodes[n].vector_index == n) n++;
    if (n > from) __atomic_store_n(&ix->in_order, n, __ATOMIC_RELAXED);
    return n >= ix->count;
}

/** @brief Share of the nodes within two links of @p node, itself left out, that pass the filter. */
static double hnsw_local_rate(const HQuery *hq, size_t node) {
    const GV_HNSWIndex *ix = hq->index;
    const int32_t *nbs = nb_begin(ix, node, 0);
    size_t mx = max_nb_at_level(ix, 0), seen = 0, passed = 0;
    for (size_t i = 0; i < mx && nbs[i] >= 0; ++i) if ((size_t)nbs[i] < ix->count) prefetch_L2(nb_begin(ix, (size_t)nbs[i], 0));
    for (size_t i = 0; i < mx; ++i) {
        int32_t a = gv_hnsw_nb_load(&nbs[i]);
        if (a < 0) break;
        if ((size_t)a >= ix->count) continue;
        const int32_t *next = nb_begin(ix, (size_t)a, 0);
        for (size_t j = 0; j < mx; ++j) {
            int32_t b = gv_hnsw_nb_load(&next[j]);
            if (b < 0) break;
            if ((size_t)b >= ix->count || (size_t)b == node) continue;
            seen++;
            passed += (size_t)hq_passes(hq, (size_t)b);
        }
    }
    return seen ? (double)passed / (double)seen : 1.0;
}

/** @brief Expand @p allowed into the row bits of @p s; 0 or -1. */
static int hnsw_pass_bits(const GV_HNSWIndex *ix, GV_HNSWScratch *s, const GV_IdBitmap *allowed) {
    size_t words = ix->node_of_vec_cap / 64 + 1;
    if (words > s->pass_cap) {
        uint64_t *np = (uint64_t *)gv_realloc(s->pass, words * sizeof(uint64_t));
        if (!np) return -1;
        s->pass = np;
        s->pass_cap = words;
    }
    memset(s->pass, 0, words * sizeof(uint64_t));
    gv_id_bitmap_to_bits(allowed, s->pass, ix->node_of_vec_cap);
    return 0;
}

/** @brief Measure linked allowed nodes spread over the filter, so a walk can start inside it; returns how many. */
static size_t hnsw_filter_seeds(const HQuery *hq, GV_HNSWPair *out) {
    const GV_HNSWIndex *ix = hq->index;
    uint64_t rows[GV_HNSW_FILTER_SEEDS];
    size_t ids[GV_HNSW_FILTER_SEEDS], m = 0;
    float ds[GV_HNSW_FILTER_SEEDS];
    size_t n = gv_id_bitmap_sample(hq->allowed, GV_HNSW_FILTER_SEEDS, rows);
    for (size_t i = 0; i < n; ++i) {
        size_t node = gv_hnsw_node_of(ix, rows[i]);
        if (node == SIZE_MAX || !hq_eligible(hq, node) || !gv_hnsw_linked(ix, node)) continue;
        hq_prefetch(hq, node);
        ids[m++] = node;
    }
    /* cppcheck-suppress uninitvar */
    hq_dist_many(hq, ids, m, ds);
    for (size_t i = 0; i < m; ++i) out[i] = (GV_HNSWPair){ds[i], ids[i]};
    return m;
}

/** @brief Share of allowed nodes around the two of the @p n filter seeds nearest to the query. */
static double hnsw_seed_rate(const HQuery *hq, const GV_HNSWPair *seeds, size_t n) {
    size_t a = 0, b = SIZE_MAX;
    if (n == 0) return 0.0;
    for (size_t i = 1; i < n; ++i) {
        if (seeds[i].d < seeds[a].d) {
            b = a;
            a = i;
        } else if (b == SIZE_MAX || seeds[i].d < seeds[b].d) {
            b = i;
        }
    }
    double rate = hnsw_local_rate(hq, seeds[a].id);
    return b == SIZE_MAX ? rate : (rate + hnsw_local_rate(hq, seeds[b].id)) / 2;
}

/** @brief Free the vectors of @p n results. */
static void hnsw_free_results(GV_SearchResult *results, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (results[i].vector) vector_destroy((GV_Vector *)results[i].vector);
        results[i].vector = NULL;
    }
}

int gv_hnsw_cut_radius(GV_SearchResult *results, int n, float radius) {
    int out = 0;
    while (out < n && results[out].distance <= radius) out++;
    if (out < n) hnsw_free_results(results + out, (size_t)(n - out));
    return n < 0 ? n : out;
}

/** @brief Beam a filtered walk needs where an unfiltered one uses @p ef: short beams are doubled, up to the default. */
static size_t hnsw_filter_beam(size_t ef) {
    if (ef >= HNSW_FILTER_BEAM) return ef;
    return 2 * ef < HNSW_FILTER_BEAM ? 2 * ef : HNSW_FILTER_BEAM;
}

/** @brief Beam of a search that asked for @p ef: 0 means the thread's override, else the index default. */
static size_t hnsw_beam(const GV_HNSWIndex *index, size_t ef) {
    if (ef == 0) ef = gv_search_override_ef();
    return ef ? ef : __atomic_load_n(&index->efSearch, __ATOMIC_RELAXED);
}

/** @brief Largest allow-list that measuring every row answers sooner than a selective filtered walk of beam @p ef. */
static size_t hnsw_scan_limit(const GV_HNSWIndex *index, size_t k, size_t ef) {
    ef = hnsw_beam(index, ef);
    if (ef < k) ef = k;
    if (ef < HNSW_FILTER_BEAM) ef = HNSW_FILTER_BEAM;
    double limit = (double)ef * HNSW_WALK_PER_EF * (1.0 + HNSW_WALK_MISS_DIMS / (double)index->dimension);
    return limit < (double)(SIZE_MAX / 2) ? (size_t)limit : SIZE_MAX / 2;
}

int gv_hnsw_scan_wins(const void *index, size_t k, uint64_t allowed) {
    return allowed <= hnsw_scan_limit(index, k, 0) / HNSW_WALK_SPREAD;
}

/**
 * @brief Filtered search where few of the rows around the query pass: a walk over allowed nodes, or what it cannot reach.
 * @return 0, 1 when a scan of the allowed nodes should answer, -1 on OOM.
 */
static int hnsw_search_selective(HQuery *hq, GV_HNSWScratch *s, GV_HNSWPair *seeds, size_t k, size_t ef, double share,
                                 double local, size_t *rn) {
    size_t card = (size_t)gv_id_bitmap_cardinality(hq->allowed);
    if (card <= hnsw_scan_limit(hq->index, k, ef)) return 1;
    size_t n = hnsw_filter_seeds(hq, seeds + 1);
    double around = hnsw_seed_rate(hq, seeds + 1, n);
    if (around < HNSW_WALK_SPARSE) {
        if (share <= 0.0 || (double)card <= HNSW_PLAIN_PER_SLOT * (double)ef / share) return 1;
        int rc = hnsw_search_layer(hq, s, 0, seeds, 1, ef, rn);
        return rc == 0 && *rn < k ? 1 : rc;
    }
    size_t wide = hnsw_filter_beam(ef) * (size_t)(1 + (share < HNSW_SELECTIVE) + (local < 0.5 * share || around < HNSW_WALK_THIN));
    return hnsw_search_allowed(hq, s, seeds, 1 + n, wide, card / 2, rn);
}

int gv_hnsw_knn_internal(GV_HNSWIndex *index, const float *query, size_t k, size_t ef,
                         GV_DistanceType distance_type, const GV_IdBitmap *allowed,
                         const char *filter_key, const char *filter_value,
                         int out_mode, GV_SearchResult *results) {
    if (!index || !query || !results) return -1;
    if ((unsigned)distance_type > (unsigned)GV_DISTANCE_JACCARD) return -1;
    if (k == 0) return 0;
    memset(results, 0, k * sizeof(GV_SearchResult));
    size_t floor = __atomic_load_n(&index->link_floor, __ATOMIC_ACQUIRE);
    size_t entry = gv_hnsw_ep_load(index);
    if (index->count == 0) return 0;

    ef = hnsw_beam(index, ef);
    if ((filter_key || allowed) && index->use_acorn) {
        size_t factor = index->acorn_hops + 1;
        if (factor > 3) factor = 3;
        if (ef <= GV_HNSW_MAX_EF / factor) ef *= factor;
    }
    if (ef < k) ef = k;
    if (distance_type != index->distance_type || distance_type == GV_DISTANCE_DOT_PRODUCT) {
        soa_storage_learn_norms(index->soa_storage);
        if (hnsw_codes_serve(index, distance_type)) ef += index->soa_storage->zero_rows;
    }

    ts_scratch_register();
    GV_HNSWScratch *s = &ts_scratch;
    if (hnsw_scratch_reserve(s, index->count, allowed ? hnsw_filter_beam(ef) * 3 : ef) != 0) return -1;

    size_t work = 0;
    HQuery hq = {.index = index, .q = query, .dt = distance_type, .allowed = allowed, .work = &work,
                 .fkey = filter_key, .fval = filter_value, .exclude = SIZE_MAX};
    GV_BinaryVector *qbin = NULL;
    int exact = 1;
    size_t rn = 0;

    if (allowed && gv_id_bitmap_cardinality(allowed) <= hnsw_scan_limit(index, k, ef) / HNSW_WALK_SPREAD) {
        hnsw_scan_allowed(&hq, s, ef, &rn);
    } else if (entry == SIZE_MAX) {
        hnsw_scratch_next_epoch(s);
        hnsw_scan_unlinked(&hq, s, floor, k, ef, &rn);
    } else {
        hnsw_use_codes(&hq, s);
        if (hq.sqq) hnsw_sketch_catch_up(index);
        size_t cur = hnsw_greedy(&hq, entry, 0);
        if (hq.sqq) exact = 0;
        if (index->use_binary_quant) {
            qbin = binary_quantize(query, index->dimension);
            if (!qbin) return -1;
            hq.qbin = qbin;
            exact = 0;
        }
        GV_HNSWPair seeds[1 + GV_HNSW_FILTER_SEEDS] = {{.d = hq_dist(&hq, cur), .id = cur}};
        int rc = 0;
        if (allowed && hnsw_pass_bits(index, s, allowed) == 0) {
            hq.pass = s->pass;
            hq.pass_bits = index->node_of_vec_cap;
            hq.in_order = hnsw_in_order(index);
            double share = (double)gv_id_bitmap_cardinality(allowed) / (double)index->count;
            double local = hnsw_local_rate(&hq, cur);
            if (local >= HNSW_ONE_HOP_RATE || share >= HNSW_PLAIN_SHARE) {
                rc = hnsw_search_base(&hq, s, seeds, k, ef, &rn);
                if (rc == 0 && rn < k) rc = 1;
            } else {
                rc = hnsw_search_selective(&hq, s, seeds, k, ef, share, local, &rn);
            }
        } else {
            rc = hnsw_search_base(&hq, s, seeds, k, ef, &rn);
        }
        if (rc < 0) {
            if (qbin) binary_vector_destroy(qbin);
            return -1;
        }
        if (rc > 0) {
            hnsw_scan_allowed(&hq, s, hnsw_filter_beam(ef), &rn);
            floor = index->count;
            exact = !hq.sqq;
        }
        if (floor < index->count) hnsw_scan_unlinked(&hq, s, floor, k, ef, &rn);
    }

    GV_HNSWPair *sorted = s->aux;
    size_t found = rn;
    memcpy(sorted, s->res, rn * sizeof(GV_HNSWPair));
    if (hq.sqq) {
        hnsw_exact(index, query, distance_type, sorted, rn);
        exact = 1;
    }
    qsort(sorted, rn, sizeof(GV_HNSWPair), pair_cmp);
    if (!exact) {
        size_t rr = index->quant_rerank > k ? index->quant_rerank : k;
        if (rr > rn) rr = rn;
        for (size_t i = 0; i < rr; ++i) {
            sorted[i].d = hnsw_cmp(index, query, hnsw_vec(index, sorted[i].id), distance_type);
        }
        qsort(sorted, rr, sizeof(GV_HNSWPair), pair_cmp);
        rn = rr;
    }
    if (qbin) binary_vector_destroy(qbin);

    gv_search_work_add(hq.sqq || hq.qbin ? found : work, hq.sqq || hq.qbin ? work : 0);
    if (gv_pf_damaged(index->pf)) return -1;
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
        memcpy(data, hnsw_vec(index, cn), dim * sizeof(float));
        if (gv_pf_damaged(index->pf)) {
            gv_free(rv);
            gv_free(data);
            hnsw_free_results(results, i);
            return -1;
        }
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

int gv_hnsw_build_parallel(void *index_ptr, size_t num_threads) {
    GV_HNSWIndex *index = (GV_HNSWIndex *)index_ptr;
    if (!index || !index->soa_storage) return -1;
    size_t N = index->soa_storage->count;
    if (index->count != 0) return -1;
    if (N == 0) return 0;
    if (N > (size_t)INT32_MAX) return -1;
    if (num_threads == 0) num_threads = 1;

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
    hnsw_sketch_rest(index);

    GV_HNSWBulk *job = gv_hnsw_bulk_plan(index);
    if (job && gv_hnsw_bulk_run(job, num_threads) != 0) GV_LOG_WARN("hnsw: bulk linking stopped - linking the rest one by one");
    gv_hnsw_bulk_free(job);

    size_t seed = N < GV_HNSW_SERIAL_SEED ? N : GV_HNSW_SERIAL_SEED;
    int rc = 0;
    for (size_t i = 1; i < seed; ++i) {
        if (hnsw_link_node(index, i, 0) != 0) rc = -1;
    }
    LinkJob rest = {.ix = index, .n = N, .next = seed};
    if (seed < N) link_job_run(&rest, num_threads);
    if (rest.failed) rc = -1;
    LinkJob fix = {.ix = index, .n = N, .rescue = 1};
    link_job_run(&fix, num_threads);
    gv_hnsw_floor_settle(index);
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
    hnsw_release(index, &index->nb_region, index->neighbors);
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
    hnsw_release(index, &index->sq_region, index->sq);
    gv_free(index->sq_lo);
    gv_hnsw_sketch_free(index->tail);
    gv_pf_unref(index->pf);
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
    if (index->tail_all && node_index < index->tail->n)
        gv_hnsw_sketch_terms(index->tail, gv_hnsw_sketch_code(index->tail, node_index))->tag |= GV_HNSW_TAG_DELETED;
    return 0;
}

int gv_hnsw_delete_by_vector_index(void *index_ptr, size_t vector_index) {
    if (!index_ptr) return -1;
    GV_HNSWIndex *index = (GV_HNSWIndex *)index_ptr;
    size_t node = gv_hnsw_node_of(index, vector_index);
    if (node == SIZE_MAX || gv_hnsw_delete(index_ptr, node) != 0) return -1;
    return soa_storage_mark_deleted(index->soa_storage, vector_index);
}

int gv_hnsw_update_by_vector_index(void *index_ptr, size_t vector_index, const float *new_data, size_t dimension) {
    if (!index_ptr) return -1;
    GV_HNSWIndex *index = (GV_HNSWIndex *)index_ptr;
    size_t node = gv_hnsw_node_of(index, vector_index);
    return node == SIZE_MAX ? -1 : gv_hnsw_update(index_ptr, node, new_data, dimension);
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
    if (index->tail && node_index >= index->tail->base && node_index < index->tail->base + index->tail->n)
        hnsw_tail_set(index, node_index);
    if (index->nodes[node_index].link_state == GV_HNSW_PENDING) index->nodes[node_index].moved = 1;
    if (index->count == 1 || index->nodes[node_index].link_state == GV_HNSW_PENDING) return 0;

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
        /* cppcheck-suppress uninitvar */
        if (fwrite(buf, 4, k, out) != k) return -1;
        v += k;
        n -= k;
    }
    return 0;
}

/** @brief What a file says of the codes: 0 none, 1 a step per dimension, 2 one shared step. */
static int hnsw_sq_state(const GV_HNSWIndex *ix) {
    if (!__atomic_load_n(&ix->sq_ready, __ATOMIC_ACQUIRE)) return 0;
    return ix->sq_step2 > 0.0f ? 2 : 1;
}

/** @brief Format 5 body: node table, metadata, neighbor slots, page-aligned vectors, then the code space. */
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
    int ready = hnsw_sq_state(index);
    if (write_u32(out, (uint32_t)index->sq_mode) != 0 || write_u32(out, (uint32_t)ready) != 0) return -1;
    if (ready && (write_floats(out, index->sq_lo, index->dimension) != 0 ||
                  write_floats(out, index->sq_inv, index->dimension) != 0))
        return -1;
    return 0;
}

/** @brief Link what is still pending before @p index_ptr is written. */
static void hnsw_link_rest(const void *index_ptr) {
    if (gv_hnsw_unlinked_count(index_ptr) == 0) return;
    (void)gv_hnsw_link_vectors((void *)(uintptr_t)index_ptr, NULL, 0, 0);
    (void)hnsw_link_all((GV_HNSWIndex *)(uintptr_t)index_ptr, 1);
}

int gv_hnsw_save(const void *index_ptr, FILE *out, uint32_t version) {
    if (!index_ptr || !out) return -1;
    hnsw_link_rest(index_ptr);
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
    if (modern) {
        if (write_u32(out, (uint32_t)(index->quant_rerank > UINT32_MAX ? UINT32_MAX : index->quant_rerank)) != 0) return -1;
        if (write_u64(out, (uint64_t)soa_storage_count(index->soa_storage)) != 0) return -1;
        return hnsw_save_sections(index, out);
    }

    for (size_t i = 0; i < index->count; ++i) {
        if (write_u32(out, (uint32_t)index->nodes[i].level) != 0) return -1;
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
                if (write_u64(out, (uint64_t)gv_hnsw_nb_load(&start[j])) != 0) return -1;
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

/** @brief Load a format 4 or 5 body (see hnsw_save_sections) into the empty index @p h. */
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
    if (total > h->neighbors_capacity && hnsw_grow_neighbors(h, total) != 0) goto out;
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
        if (read_u32(in, &mode) != 0 || read_u32(in, &ready) != 0 || ready > 2) goto out;
        h->sq_mode = (int32_t)mode < 0 ? -1 : (int32_t)mode > 0 ? 1 : 0;
        if (!hnsw_sq_wanted(h)) soa_storage_pin(st);
        if (ready) {
            float *lo = (float *)gv_alloc(3 * dim * sizeof(float));
            if (!lo) goto out;
            if (read_floats(in, lo, dim) != 0 || read_floats(in, lo + dim, dim) != 0) {
                gv_free(lo);
                goto out;
            }
            if (count > 0 && hnsw_sq_wanted(h) && hnsw_sq_apply(h, lo, ready == 2) != 0) goto out;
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
    gv_hnsw_floor_settle(hnsw);
    if (!hnsw->sq_ready && hnsw->count >= GV_HNSW_SQ_TRAIN) (void)hnsw_sq_train(hnsw);
    hnsw_sketch_rest(hnsw);
    *index_ptr = idx;
    return 0;

fail:
    gv_free(nbuf);
    gv_free(vd);
    gv_free(zero);
    gv_hnsw_destroy(idx);
    return -1;
}

enum {
    HNSW_SEC_HEAD = 16,
    HNSW_SEC_LEVELS,
    HNSW_SEC_DELETED,
    HNSW_SEC_ROWS,
    HNSW_SEC_LINKS,
    HNSW_SEC_VECTORS,
    HNSW_SEC_CODES,
    HNSW_SEC_META_OFF,
    HNSW_SEC_META,
    HNSW_SEC_SKETCHES,
    HNSW_SEC_SKETCH_HEAD
};

#define HNSW_HEAD_WORDS 20u

/** @brief Put @p node's slots of every level at @p out, keeping only links to the first @p count nodes the loader accepts; returns their bytes. */
static size_t hnsw_put_links(const GV_HNSWIndex *ix, size_t node, size_t count, uint8_t *out) {
    size_t at = 0;
    for (size_t l = 0; l <= ix->nodes[node].level; ++l) {
        const int32_t *slot = nb_begin(ix, node, l);
        size_t mx = max_nb_at_level(ix, l), n = 0;
        for (size_t j = 0; j < mx; ++j) {
            int32_t v = gv_hnsw_nb_load(&slot[j]);
            if (v < 0 || (size_t)v == node || (size_t)v >= count || ix->nodes[v].level < l) continue;
            gv_put_u32(out + at + 4 * n++, (uint32_t)v);
        }
        memset(out + at + 4 * n, 0xFF, 4 * (mx - n));
        at += 4 * mx;
    }
    return at;
}

#define HNSW_SNAP_BYTES ((size_t)1 << 18)

int gv_hnsw_snapshot_take(const void *index_ptr, GV_HNSWSnapshot *s) {
    const GV_HNSWIndex *ix = (const GV_HNSWIndex *)index_ptr;
    memset(s, 0, sizeof(*s));
    if (!ix) return -1;
    s->index = ix;
    s->nodes = ix->count;
    s->entry_point = gv_hnsw_ep_load(ix);
    s->codes = hnsw_sq_state(ix);
    if (s->codes && __atomic_load_n(&ix->tail_all, __ATOMIC_ACQUIRE) && __atomic_load_n(&ix->tail->n, __ATOMIC_ACQUIRE) >= ix->count / 2)
        s->sketches = __atomic_load_n(&ix->tail_at, __ATOMIC_ACQUIRE);
    s->norms = soa_storage_norms(ix->soa_storage);
    s->norm2 = s->norms == GV_SOA_NORMS_SHARED ? ix->soa_storage->norm2 : 0.0f;
    s->zero_rows = s->norms == GV_SOA_NORMS_SHARED ? ix->soa_storage->zero_rows : 0;
    return 0;
}

/** @brief Levels and rows of the snapshot's nodes, which never change once a node exists. */
static void hnsw_snap_nodes(const GV_HNSWSnapshot *s, const GV_ReadGate *gate, uint8_t *lev, uint8_t *row) {
    const GV_HNSWIndex *ix = (const GV_HNSWIndex *)s->index;
    for (size_t i = 0; i < s->nodes;) {
        size_t end = s->nodes - i < HNSW_SNAP_BYTES / 16 ? s->nodes : i + HNSW_SNAP_BYTES / 16;
        gate->enter(gate->ctx);
        for (; i < end; ++i) {
            lev[i] = (uint8_t)ix->nodes[i].level;
            gv_put_u32(row + 4 * i, (uint32_t)ix->nodes[i].vector_index);
        }
        gate->leave(gate->ctx);
    }
}

/** @brief Write the links of the snapshot's nodes, a buffer of @p cap bytes at a time. */
static void hnsw_snap_links(const GV_HNSWSnapshot *s, const GV_ReadGate *gate, const uint8_t *lev, uint8_t *buf, size_t cap,
                            GV_PfWriter *w) {
    const GV_HNSWIndex *ix = (const GV_HNSWIndex *)s->index;
    gv_pfw_begin(w, HNSW_SEC_LINKS, GV_PF_MAP_ALIGN);
    for (size_t i = 0; i < s->nodes;) {
        size_t at = 0;
        gate->enter(gate->ctx);
        for (; i < s->nodes && at + 4 * nb_slots_for_level(ix, lev[i]) <= cap; ++i)
            at += hnsw_put_links(ix, i, s->nodes, buf + at);
        gate->leave(gate->ctx);
        gv_pfw_write(w, buf, at);
    }
}

/** @brief Write the codes of the snapshot's nodes, encoding rows changed since from their old vectors; 0 or -1. */
static int hnsw_snap_codes(const GV_HNSWSnapshot *s, const GV_SoAWatch *watch, const GV_ReadGate *gate, uint8_t *buf,
                           size_t cap, GV_PfWriter *w) {
    const GV_HNSWIndex *ix = (const GV_HNSWIndex *)s->index;
    size_t dim = ix->dimension, step = cap / dim > 0 ? cap / dim : 1;
    gv_pfw_begin(w, HNSW_SEC_CODES, GV_PF_MAP_ALIGN);
    int rc = 0;
    for (size_t i = 0; rc == 0 && i < s->nodes; i += step) {
        size_t n = s->nodes - i < step ? s->nodes - i : step;
        gate->enter(gate->ctx);
        for (size_t k = 0; k < n; ++k) {
            const float *old = soa_watch_old_vector(watch, ix->nodes[i + k].vector_index);
            if (old != NULL) hnsw_sq_round(ix, old, buf + k * dim);
            else memcpy(buf + k * dim, hnsw_code(ix, i + k), dim);
        }
        if (watch->failed || gv_pf_damaged(ix->pf)) rc = -1;
        gate->leave(gate->ctx);
        if (rc == 0) gv_pfw_write(w, buf, n * dim);
    }
    return rc;
}

#define HNSW_SNAP_SKETCHES 256u

/**
 * @brief Write the sketches of the snapshot's nodes, making the missing and changed ones from their vectors; 0 or -1.
 *
 * The head comes last and only when the centre stayed the same throughout; rows without a head are ignored.
 */
static int hnsw_snap_sketches(const GV_HNSWSnapshot *s, const GV_SoAWatch *watch, const GV_ReadGate *gate, const uint8_t *lev,
                              const uint8_t *row, const uint8_t *deleted, GV_PfWriter *w) {
    GV_HNSWIndex *ix = (GV_HNSWIndex *)(uintptr_t)s->index;
    size_t stride = gv_hnsw_sketch_stride(ix->dimension), head_n = ix->dimension + 2, links = 0;
    uint8_t *buf = (uint8_t *)gv_calloc(HNSW_SNAP_SKETCHES, stride);
    float *head = (float *)gv_alloc(head_n * sizeof(float));
    int rc = buf && head ? 0 : -1, same = 1;
    gv_pfw_begin(w, HNSW_SEC_SKETCHES, GV_PF_MAP_ALIGN);
    for (size_t i = 0; rc == 0 && same && i < s->nodes; i += HNSW_SNAP_SKETCHES) {
        size_t n = s->nodes - i < HNSW_SNAP_SKETCHES ? s->nodes - i : HNSW_SNAP_SKETCHES;
        gate->enter(gate->ctx);
        same = ix->tail_all && ix->tail_at == s->sketches;
        const GV_HNSWSketch *sk = ix->tail;
        size_t covered = same ? __atomic_load_n(&sk->n, __ATOMIC_ACQUIRE) : 0;
        for (size_t k = 0; same && rc == 0 && k < n; ++k) {
            uint8_t *to = buf + k * stride;
            uint32_t vi = gv_get_u32(row + 4 * (i + k));
            const float *old = soa_watch_old_vector(watch, vi);
            const uint8_t *have = old ? NULL : hnsw_sketch_of(ix, covered, i + k);
            if (have) memcpy(to, have, stride);
            else rc = gv_hnsw_sketch_encode(sk, old ? old : hnsw_vec(ix, i + k), to);
            gv_hnsw_sketch_terms(sk, to)->tag = (uint64_t)links | (deleted[vi] ? GV_HNSW_TAG_DELETED : 0);
            links += nb_slots_for_level(ix, lev[i + k]);
        }
        if (same && i == 0 && head) {
            memcpy(head, sk->center, ix->dimension * sizeof(float));
            head[ix->dimension] = sk->err;
            head[ix->dimension + 1] = sk->err_len;
        }
        if (watch->failed || gv_pf_damaged(ix->pf)) rc = -1;
        gate->leave(gate->ctx);
        if (rc == 0 && same) gv_pfw_write(w, buf, n * stride);
    }
    if (rc == 0 && same && s->nodes > 0) {
        gv_pfw_begin(w, HNSW_SEC_SKETCH_HEAD, 64);
        gv_pfw_u32(w, (uint32_t)s->sketches);
        gv_pfw_write(w, head, head_n * sizeof(float));
    }
    gv_free(buf);
    gv_free(head);
    return rc;
}

int gv_hnsw_snapshot_write(const GV_HNSWSnapshot *s, const GV_SoAWatch *watch, const uint8_t *deleted,
                           const GV_ReadGate *gate, GV_PfWriter *w,
                           int (*on_meta)(void *ctx, size_t row, const uint8_t *p, size_t len), void *ctx) {
    const GV_HNSWIndex *ix = (const GV_HNSWIndex *)s->index;
    size_t n = s->nodes, rows = watch->rows, dim = ix->dimension, slots = 0;
    size_t cap = 4 * nb_slots_for_level(ix, ix->maxLevel);
    if (cap < HNSW_SNAP_BYTES) cap = HNSW_SNAP_BYTES;
    if (cap < dim) cap = dim;
    uint8_t *lev = (uint8_t *)gv_alloc(n + 1), *row = (uint8_t *)gv_alloc(4 * n + 4), *buf = (uint8_t *)gv_alloc(cap);
    int rc = lev && row && buf ? 0 : -1;
    if (rc == 0) {
        hnsw_snap_nodes(s, gate, lev, row);
        for (size_t i = 0; i < n; ++i) slots += nb_slots_for_level(ix, lev[i]);
        uint32_t head[HNSW_HEAD_WORDS] = {
            GV_HNSW_MAGIC, (uint32_t)ix->M, (uint32_t)__atomic_load_n(&ix->efConstruction, __ATOMIC_RELAXED),
            (uint32_t)__atomic_load_n(&ix->efSearch, __ATOMIC_RELAXED), (uint32_t)ix->maxLevel, (uint32_t)n,
            (uint32_t)rows, n > 0 ? (uint32_t)(s->entry_point == SIZE_MAX ? 0 : s->entry_point) : UINT32_MAX,
            (uint32_t)ix->use_binary_quant, (uint32_t)ix->use_acorn, (uint32_t)ix->acorn_hops,
            (uint32_t)ix->distance_type, (uint32_t)(ix->quant_rerank > UINT32_MAX ? UINT32_MAX : ix->quant_rerank),
            (uint32_t)ix->sq_mode, (uint32_t)s->codes, (uint32_t)((uint64_t)slots >> 32), (uint32_t)slots,
            (uint32_t)s->norms, 0, s->zero_rows};
        memcpy(&head[18], &s->norm2, sizeof(s->norm2));
        gv_pfw_begin(w, HNSW_SEC_HEAD, 64);
        for (size_t i = 0; i < HNSW_HEAD_WORDS; ++i) gv_pfw_u32(w, head[i]);
        if (s->codes) gv_pfw_write(w, ix->sq_lo, 2 * dim * sizeof(float));
        gv_pfw_begin(w, HNSW_SEC_LEVELS, 64);
        gv_pfw_write(w, lev, n);
        gv_pfw_begin(w, HNSW_SEC_DELETED, 64);
        for (size_t i = 0; i < n; ++i) gv_pfw_write(w, &deleted[gv_get_u32(row + 4 * i)], 1);
        gv_pfw_begin(w, HNSW_SEC_ROWS, 64);
        gv_pfw_write(w, row, 4 * n);
        hnsw_snap_links(s, gate, lev, buf, cap, w);
        if (s->codes) rc = hnsw_snap_codes(s, watch, gate, buf, cap, w);
        if (rc == 0 && s->sketches) rc = hnsw_snap_sketches(s, watch, gate, lev, row, deleted, w);
    }
    gv_free(lev);
    gv_free(row);
    gv_free(buf);
    if (rc == 0)
        rc = soa_watch_write_sections(ix->soa_storage, watch, gate, w, HNSW_SEC_VECTORS, HNSW_SEC_META_OFF, HNSW_SEC_META,
                                      on_meta, ctx);
    return rc != 0 || w->err || gv_pf_damaged(ix->pf) ? -1 : 0;
}

/** @brief Gate of a caller that already excludes writers. */
static void hnsw_no_gate(void *ctx) { (void)ctx; }

int gv_hnsw_save_sections(const void *index_ptr, GV_PfWriter *w) {
    if (!index_ptr || !w) return -1;
    hnsw_link_rest(index_ptr);
    const GV_HNSWIndex *ix = (const GV_HNSWIndex *)index_ptr;
    GV_HNSWSnapshot s;
    GV_SoAWatch watch;
    const GV_ReadGate gate = {hnsw_no_gate, hnsw_no_gate, NULL};
    if (gv_pf_verify_all(ix->pf) != 0 || gv_hnsw_snapshot_take(ix, &s) != 0 ||
        soa_watch_begin(ix->soa_storage, &watch, 1) != 0)
        return -1;
    uint8_t *deleted = (uint8_t *)gv_alloc(watch.rows + 1);
    if (deleted) soa_storage_copy_deleted(ix->soa_storage, watch.rows, deleted);
    int rc = deleted ? gv_hnsw_snapshot_write(&s, &watch, deleted, &gate, w, NULL, NULL) : -1;
    gv_free(deleted);
    soa_watch_end(ix->soa_storage, &watch);
    return rc;
}

/** @brief Build the in-memory node table of @p h from its verified sections; 0 or -1. */
static int hnsw_map_nodes(GV_HNSWIndex *h, size_t n, size_t rows, size_t slots, const uint8_t *lev,
                          const uint8_t *del, const uint8_t *row) {
    GV_SoAStorage *st = h->soa_storage;
    if (hnsw_grow_nodes(h, n) != 0 || hnsw_map_vec(h, rows - 1, SIZE_MAX) != 0) return -1;
    size_t total = 0;
    for (size_t i = 0; i < n; ++i) {
        size_t vi = gv_get_u32(row + 4 * i);
        if (lev[i] > h->maxLevel || del[i] > 1 || vi >= rows || h->node_of_vec[vi] != SIZE_MAX) return -1;
        h->node_of_vec[vi] = i;
        size_t off;
        const GV_SoASegment *g = soa_storage_seg(st, vi, &off);
        h->nodes[i] = (GV_HNSWNode){.vector_index = vi, .vec = g->data + off * h->dimension,
                                    .level = lev[i], .deleted = del[i]};
        h->offsets[i] = total;
        total += nb_slots_for_level(h, lev[i]);
        if (del[i]) soa_storage_mark_deleted(st, vi);
        h->count = i + 1;
    }
    if (total != slots) return -1;
    if (n < rows)
        for (size_t r = 0; r < rows; ++r)
            if (h->node_of_vec[r] == SIZE_MAX) soa_storage_mark_deleted(st, r);
    return 0;
}

/** @brief 1 when every upper-level link points at a node that has that level. */
static int hnsw_links_valid(const GV_HNSWIndex *h, const uint8_t *lev) {
    for (size_t i = 0; i < h->count; ++i) {
        for (size_t l = 1; l <= lev[i]; ++l) {
            const int32_t *slot = nb_begin(h, i, l);
            for (size_t j = 0; j < h->M && slot[j] >= 0; ++j)
                if (lev[slot[j]] < l) return 0;
        }
    }
    return 1;
}

/** @brief Map the sketches of the @p n nodes of @p h when the file has them; 0 or -1. */
static int hnsw_map_sketches(GV_HNSWIndex *h, GV_PageFile *pf, size_t n) {
    uint64_t len;
    const size_t dim = h->dimension, head_len = 4 + (dim + 2) * sizeof(float);
    const void *head;
    if (!hnsw_sketch_wanted(h) || gv_pf_section(pf, HNSW_SEC_SKETCH_HEAD, &len, NULL, 0) == NULL) return 0;
    if (gv_pf_load(pf, HNSW_SEC_SKETCH_HEAD, head_len, &head) != 0) return -1;
    const uint8_t *at = (const uint8_t *)head;
    float *v = (float *)gv_alloc((dim + 2) * sizeof(float));
    if (!v) return -1;
    memcpy(v, at + 4, (dim + 2) * sizeof(float));
    int ok = gv_get_u32(at) > 0;
    for (size_t j = 0; j < dim + 2; ++j) ok = ok && isfinite(v[j]);
    GV_HNSWSketch *sk = ok ? gv_hnsw_sketch_create(dim, v, 0) : NULL;
    if (sk) {
        sk->err = v[dim];
        sk->err_len = v[dim + 1];
        sk->pf = pf;
    }
    gv_free(v);
    if (!sk || gv_pf_section(pf, HNSW_SEC_SKETCHES, &len, &h->pf_sk_off, 0) == NULL || len != (uint64_t)n * sk->stride ||
        gv_pf_region(pf, HNSW_SEC_SKETCHES, h->nodes_capacity * sk->stride, &sk->region) != 0) {
        gv_hnsw_sketch_free(sk);
        return -1;
    }
    sk->rows = (uint8_t *)sk->region.addr;
    sk->n = n;
    sk->cap = h->nodes_capacity;
    gv_pf_schedule(pf, HNSW_SEC_SKETCHES, &sk->region, 1);
    h->pf_sk_nodes = n;
    h->tail = sk;
    h->tail_at = gv_get_u32(at);
    h->tail_all = 1;
    return 0;
}

/** @brief Map links, codes and vectors of @p h and build its node table; 0 or -1. */
static int hnsw_map_sections(GV_HNSWIndex *h, GV_PageFile *pf, const uint8_t *head, size_t n, size_t rows) {
    size_t dim = h->dimension;
    const void *lev, *del, *row;
    uint64_t len;
    size_t slots = (size_t)(((uint64_t)gv_get_u32(head + 60) << 32) | gv_get_u32(head + 64));
    uint32_t ready = gv_get_u32(head + 56);
    if (slots > SIZE_MAX / 8 || gv_pf_limit_i32(pf, HNSW_SEC_LINKS, (int32_t)n) != 0) return -1;
    size_t cap = slots + slots / 4;
    if (gv_pf_load(pf, HNSW_SEC_LEVELS, n, &lev) != 0 || gv_pf_load(pf, HNSW_SEC_DELETED, n, &del) != 0 ||
        gv_pf_load(pf, HNSW_SEC_ROWS, (uint64_t)n * 4, &row) != 0 ||
        soa_storage_adopt_file(h->soa_storage, pf, rows, HNSW_SEC_VECTORS, HNSW_SEC_META_OFF, HNSW_SEC_META) != 0 ||
        gv_pf_section(pf, HNSW_SEC_LINKS, &len, NULL, 0) == NULL || len != (uint64_t)slots * 4 ||
        gv_pf_verify_section(pf, HNSW_SEC_LINKS) != 0 ||
        gv_pf_region(pf, HNSW_SEC_LINKS, cap * 4, &h->nb_region) != 0)
        return -1;
    gv_free(h->neighbors);
    h->neighbors = (int32_t *)h->nb_region.addr;
    h->neighbors_size = slots;
    h->neighbors_capacity = h->nb_region.len / 4;
    if (hnsw_map_nodes(h, n, rows, slots, (const uint8_t *)lev, (const uint8_t *)del, (const uint8_t *)row) != 0 ||
        !hnsw_links_valid(h, (const uint8_t *)lev))
        return -1;
    gv_pf_schedule(pf, HNSW_SEC_LINKS, &h->nb_region, 1);

    uint32_t norms = gv_get_u32(head + 68), norm_bits = gv_get_u32(head + 72);
    float norm2;
    memcpy(&norm2, &norm_bits, sizeof(norm2));
    if (norms <= GV_SOA_NORMS_MIXED) soa_storage_set_norms(h->soa_storage, (GV_SoANorms)norms, norm2, gv_get_u32(head + 76));
    if (ready && hnsw_sq_wanted(h)) {
        float *lo = (float *)gv_alloc(3 * dim * sizeof(float));
        if (!lo) return -1;
        memcpy(lo, head + 4 * HNSW_HEAD_WORDS, 2 * dim * sizeof(float));
        hnsw_sq_space(h, lo, ready == 2);
        for (size_t j = 0; j < dim; ++j) {
            if (!isfinite(lo[j]) || !isfinite(h->sq_inv[j]) || h->sq_inv[j] < 0.0f) return -1;
            if (ready == 2 && (h->sq_inv[j] != h->sq_inv[0] || h->sq_inv[j] <= 0.0f)) return -1;
        }
        if (gv_pf_section(pf, HNSW_SEC_CODES, &len, &h->pf_sq_off, 0) == NULL || len != (uint64_t)n * dim ||
            gv_pf_region(pf, HNSW_SEC_CODES, h->nodes_capacity * dim, &h->sq_region) != 0)
            return -1;
        h->sq = (uint8_t *)h->sq_region.addr;
        h->pf_sq_nodes = n;
        gv_pf_schedule(pf, HNSW_SEC_CODES, &h->sq_region, 1);
        __atomic_store_n(&h->sq_ready, 1, __ATOMIC_RELEASE);
        if (hnsw_map_sketches(h, pf, n) != 0) return -1;
    }
    gv_pf_schedule(pf, HNSW_SEC_VECTORS, &h->soa_storage->pf_region, !h->sq_ready);
    for (size_t i = 0; h->use_binary_quant && i < n; ++i)
        if (!(h->nodes[i].binary_vector = binary_quantize(hnsw_vec(h, i), dim))) return -1;
    return gv_pf_damaged(pf) ? -1 : 0;
}

int gv_hnsw_load_sections(void **index_ptr, GV_PageFile *pf, size_t dimension, GV_SoAStorage *soa) {
    if (!index_ptr || !pf || !soa || dimension == 0 || dimension > SIZE_MAX / 64) return -1;
    *index_ptr = NULL;
    uint64_t len;
    const uint8_t *head = (const uint8_t *)gv_pf_section(pf, HNSW_SEC_HEAD, &len, NULL, 1);
    if (!head || len < 4 * HNSW_HEAD_WORDS || gv_pf_load(pf, HNSW_SEC_HEAD, len, &(const void *){NULL}) != 0) return -1;
    uint32_t v[HNSW_HEAD_WORDS];
    for (size_t i = 0; i < HNSW_HEAD_WORDS; ++i) v[i] = gv_get_u32(head + 4 * i);
    size_t n = v[5], rows = v[6];
    if (v[0] != GV_HNSW_MAGIC || v[1] == 0 || v[1] > GV_HNSW_MAX_M || v[4] == 0 || v[4] > GV_HNSW_MAX_LEVEL ||
        v[2] > GV_HNSW_MAX_EF || v[3] > GV_HNSW_MAX_EF || v[8] > 1 || v[9] > 1 || v[10] > 2 ||
        v[11] > (uint32_t)GV_DISTANCE_JACCARD || rows > (size_t)INT32_MAX || n > rows || v[14] > 2 ||
        (n > 0 ? v[7] >= n : v[7] != UINT32_MAX) ||
        len != 4 * HNSW_HEAD_WORDS + (v[14] ? 2 * (uint64_t)dimension * sizeof(float) : 0))
        return -1;
    int32_t mode = (int32_t)v[13];
    GV_HNSWConfig config = {.M = v[1], .efConstruction = v[2], .efSearch = v[3], .maxLevel = v[4],
                            .use_binary_quant = (int)v[8], .quant_rerank = v[12], .use_acorn = (int)v[9],
                            .acorn_hops = v[10], .distance_type = (GV_DistanceType)v[11],
                            .sq8 = mode < 0 ? -1 : mode > 0};
    GV_HNSWIndex *h = (GV_HNSWIndex *)gv_hnsw_create(dimension, &config, soa);
    if (!h) return -1;
    h->pf = gv_pf_ref(pf);
    if (rows > 0 && hnsw_map_sections(h, pf, head, n, rows) != 0) goto fail;
    if (n > 0) h->entry_point = v[7];
    gv_hnsw_floor_settle(h);
    *index_ptr = h;
    return 0;

fail:
    gv_hnsw_destroy(h);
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
    return gv_hnsw_cut_radius(results, n, radius);
}
