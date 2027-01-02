#include <float.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <string.h>
#include <unistd.h>

#include "hnsw_bulk.h"
#include "hnsw_bulk_space.h"
#include "hnsw_internal.h"
#include "core/compat.h"
#include "core/config.h"
#include "core/memory.h"
#include "core/simd_target.h"
#include "core/utils.h"

#ifdef BK_PROF
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
double bkT[32]; unsigned long long bkC[8];
static double bkt(void){struct timespec t;clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return t.tv_sec*1e6+t.tv_nsec/1e3;}
static void bka(int i,double d){double o,n;__atomic_load(&bkT[i],&o,0);do{n=o+d;}while(!__atomic_compare_exchange(&bkT[i],&o,&n,0,0,0));}
static const char*bknm[]={"fit-sample","prep","lead","assign-fetch","cluster-fetch","pick","back","dups","reach","flip","floor","end","","","","","cluster-crunch","assign-crunch","fit/advance","","  leaf copy","  leaf pairs","  leaf offers","  split cross","  pick hubs","  pick select","  pick sift"};
__attribute__((destructor)) static void bkdump(void){for(int i=0;i<32;i++)if(bkT[i]>0)fprintf(stderr,"%-24s %8.3f s\n",bknm[i],bkT[i]/1e6);}
#define T0(v) double v=bkt()
#define TA(i,v) bka(i,bkt()-v)
#else
#define T0(v)
#define TA(i,v)
#endif
#define BK_MIN_NODES 8192u
#define BK_MAX_DIM 65536u
#define BK_MAX_EFC 512u
#define BK_BITS 12u
#define BK_SPARE 24u
#define BK_BLOCK 24u
#ifdef BK_PROF
static size_t kleaf=1024,kf0,kf1,klk;
__attribute__((constructor)) static void kinit2(void){if(getenv("BKLEAF"))kleaf=(size_t)atoi(getenv("BKLEAF"));if(getenv("BKF0"))kf0=(size_t)atoi(getenv("BKF0"));if(getenv("BKF1"))kf1=(size_t)atoi(getenv("BKF1"));if(getenv("BKLK"))klk=(size_t)atoi(getenv("BKLK"));}
#define BK_LEAF_MAX kleaf
#else
#define BK_LEAF_MAX 1024u
#endif
#define BK_LEAF_AIM (BK_LEAF_MAX / 2)
#define BK_LEAF_MIN (BK_LEAF_MAX / 4)
#define BK_CLUSTER_AIM 4096u
#define BK_CLUSTER_MAX 32768u
#define BK_LEADERS_MAX 4096u
#define BK_NEAR_MAX 16u
#define BK_DEPTH_MAX 6u
#define BK_ROWS 1024u
#define BK_THREADS_MAX 64u
#define BK_WALK 1024u
#define BK_LATELY 64u

enum { BK_FIT, BK_PREP, BK_LEAD, BK_ASSIGN, BK_CLUSTER, BK_PICK, BK_BACK, BK_DUPS, BK_REACH, BK_FLIP, BK_FLOOR, BK_END };

/** Bounded candidate list of one point: at most one candidate per direction hash, the nearest ones when full. */
typedef struct {
    float farthest;      /**< Largest distance once full, infinity before. */
    uint16_t n;
    uint8_t lock;
} BkPool;

/** Coarse codes of a group of points: (x * scale - lo) * inv, with the squared length each point adds to a distance. */
typedef struct {
    float *lo;
    float inv, step2;
} BkCoder;

/** Rows a kernel reads: codes by pointer, plus the terms that turn dot products into distances. */
typedef struct {
    const uint8_t **row;
    float *base;
} BkView;

struct GV_HNSWBulk {
    GV_HNSWIndex *ix;   /**< Only valid while the caller holds the index: never read it in crunch. */
    GV_DistanceType metric;
    size_t dim, stride, count, m;
    size_t fan0, fan1, leaf_k;
    GV_BulkDots dots;
    GV_BulkSpace *space; /**< Short codes candidates are found with, NULL when each cluster makes its own from whole rows. */
    uint8_t *codes;      /**< Code of each member in that space. */
    float *base;         /**< What each member adds to a distance there. */
    uint32_t *node;     /**< Node of each member. */
    float *proj;        /**< BK_BITS projections of each member. */
    uint64_t *hash;     /**< Hash of each member's vector. */
    float *scale;       /**< Factor codes scale each member by, negative for rows the job leaves out. */
    float *len;         /**< Length of each member for inner products, 1 for other metrics. */
    uint8_t *level;
    float *planes;      /**< BK_BITS x dim directions. */
    float *origin;      /**< Vector projections start at: some row for distances between points, so one large column cancels, else zero. */
    uint32_t *dup;      /**< Pairs (kept member, exact copy), grouped by the kept one. */
    size_t n_dup;
    size_t top;         /**< A member on the highest level. */
    uint32_t *from;     /**< Node each node was reached from, UINT32_MAX before. */
    uint32_t *queue;
    size_t walked, reached, lost; /**< Queue positions, and the next node to check for being unreached. */
    int gained;

    pthread_mutex_t mu;
    int phase, failed;
    size_t next, done, units;

    size_t run_level, n;
    uint32_t *set;      /**< Members of the level being linked. */
    size_t slots;       /**< Candidates a pool holds. */
    size_t pool_bytes;
    uint8_t *pools;
    size_t leaders;
    BkCoder lead_coder;
    uint8_t *lead_codes;
    BkView lead;
    uint16_t *nearby;     /**< fan0 leaders of each point. */
    uint32_t *hub;        /**< Members spread over the level that every pick may bridge to. */
    size_t hubs;
    uint8_t *hub_codes;   /**< Codes of the hubs in the space, and what each adds to a distance. */
    float *hub_base;
    size_t *cluster;    /**< clusters + 1 offsets into cluster_of. */
    size_t clusters;
    uint32_t *cluster_of;
};

struct GV_HNSWBulkLane {
    GV_HNSWBulk *b;
    int busy, phase, ready;
    size_t unit;
    size_t n, got, from; /**< Rows of the unit, rows read, first row in cluster_of. */
    size_t cap;
    uint8_t *codes;
    uint32_t *ids;       /**< Position in the set of each row. */
    float *base, *len;
    BkCoder coder;
    float *room;         /**< One row, for the space. */
    uint8_t *leaf, *lead;
    float *pair_d;
    uint32_t *pair_i;
    float *lim, *leaf_base, *leaf_len;
    uint32_t *edges;
    uint32_t *edge_at;
    uint32_t *mark;      /**< Last merge that saw each row. */
    uint32_t merge;
    const uint8_t **rows;
    uint32_t seed;
};

#define BK_INLINE static inline __attribute__((always_inline))

/** @brief Codes of vector @p x at @p c; returns the sum of their squares. */
BK_INLINE float bk_encode_body(const BkCoder *co, const float *x, float scale, size_t dim, uint8_t *c) {
    uint32_t sum = 0;
    for (size_t j = 0; j < dim; ++j) {
        float v = (x[j] * scale - co->lo[j]) * co->inv + 0.5f;
        v = v > 0.0f ? v : 0.0f;
        v = v < 127.0f ? v : 127.0f;
        c[j] = (uint8_t)(int)v;
    }
    for (size_t j = 0; j < dim; ++j) sum += (uint32_t)c[j] * c[j];
    return (float)sum;
}

/** @brief Inner products of @p x less @p from with BK_BITS rows of @p planes, and the squared length of @p x. */
BK_INLINE float bk_project_body(const float *x, const float *from, const float *planes, size_t dim, float *out) {
    float len[8] = {0}, sum = 0.0f;
    for (size_t p = 0; p < BK_BITS; ++p) {
        const float *w = planes + p * dim;
        float s[16] = {0};
        size_t j = 0;
        for (; j + 16 <= dim; j += 16)
            for (size_t k = 0; k < 16; ++k) s[k] += (x[j + k] - from[j + k]) * w[j + k];
        for (; j < dim; ++j) s[0] += (x[j] - from[j]) * w[j];
        out[p] = 0.0f;
        for (size_t k = 0; k < 16; ++k) out[p] += s[k];
    }
    size_t j = 0;
    for (; j + 8 <= dim; j += 8)
        for (size_t k = 0; k < 8; ++k) len[k] += x[j + k] * x[j + k];
    for (; j < dim; ++j) len[0] += x[j] * x[j];
    for (size_t k = 0; k < 8; ++k) sum += len[k];
    return sum;
}

/** @brief Insert (@p d, @p id) into the ascending list of @p k distances at @p nd. */
BK_INLINE void bk_near_push(float *nd, uint32_t *ni, size_t k, float *lim, float d, uint32_t id) {
    size_t j = k - 1;
    for (; j > 0 && nd[j - 1] > d; --j) {
        nd[j] = nd[j - 1];
        ni[j] = ni[j - 1];
    }
    nd[j] = d;
    ni[j] = id;
    *lim = nd[k - 1];
}

typedef float BkVec __attribute__((vector_size(32)));
typedef int32_t BkInts __attribute__((vector_size(32)));

/** @brief One bit per column set in the lanes of the three masks at @p m. */
BK_INLINE uint32_t bk_bits(const BkInts *m) {
    const BkInts bit = {1, 2, 4, 8, 16, 32, 64, 128};
    BkInts all = (m[0] & bit) | (m[1] & (bit << 8)) | (m[2] & (bit << 16));
    uint64_t w[4];
    memcpy(w, &all, sizeof(w));
    w[0] |= w[1] | w[2] | w[3];
    return (uint32_t)(w[0] | w[0] >> 32);
}

/** @brief Distances of one row to a block of columns; returns the columns nearer than @p lim and in @p back those nearer than their own limit. */
BK_INLINE uint32_t bk_block(const int32_t *dot, float step2, float base, float len, const float *cbase, const float *clen,
                            float lim, const float *clim, float *ds, uint32_t *back) {
    BkInts to[3], from[3];
    for (size_t v = 0; v < 3; ++v) {
        BkVec d, cb, cl, own;
        BkInts n;
        memcpy(&n, dot + 8 * v, sizeof(n));
        memcpy(&cb, cbase + 8 * v, sizeof(cb));
        memcpy(&cl, clen + 8 * v, sizeof(cl));
        memcpy(&own, clim + 8 * v, sizeof(own));
        d = (cb + base - __builtin_convertvector(n, BkVec) * (2.0f * step2)) * (cl * len);
        to[v] = (BkInts)(d < lim);
        from[v] = (BkInts)(d < own);
        memcpy(ds + 8 * v, &d, sizeof(d));
    }
    *back = bk_bits(from);
    return bk_bits(to);
}

/** @brief The @p k nearest rows of the lane's leaf to each of its @p n rows, from every pair once. */
BK_INLINE void bk_pairs_body(GV_HNSWBulkLane *l, size_t n, size_t k, GV_BulkDots dots, size_t stride) {
    int32_t out[GV_BULK_TILE_A * BK_BLOCK];
    float ds[BK_BLOCK];
    for (size_t jb = 0; jb < n; jb += BK_BLOCK) {
        const uint8_t *cols = l->leaf + jb * stride;
        for (size_t i = 0; i < n && i < jb + BK_BLOCK; i += GV_BULK_TILE_A) {
            const uint8_t *a[GV_BULK_TILE_A];
            for (size_t r = 0; r < GV_BULK_TILE_A; ++r) a[r] = l->leaf + (i + r) * stride;
            dots(a, cols, BK_BLOCK, stride, out);
            for (size_t x = i; x < i + GV_BULK_TILE_A && x < n; ++x) {
                uint32_t back, to = bk_block(out + (x - i) * BK_BLOCK, l->coder.step2, l->leaf_base[x], l->leaf_len[x],
                                             l->leaf_base + jb, l->leaf_len + jb, l->lim[x], l->lim + jb, ds, &back);
                uint32_t later = x < jb ? UINT32_MAX : x - jb >= BK_BLOCK - 1 ? 0 : UINT32_MAX << (x - jb + 1);
                for (to &= later; to; to &= to - 1) {
                    size_t j = (size_t)__builtin_ctz(to);
                    if (ds[j] < l->lim[x]) bk_near_push(l->pair_d + x * k, l->pair_i + x * k, k, &l->lim[x], ds[j], (uint32_t)(jb + j));
                }
                for (back &= later; back; back &= back - 1) {
                    size_t j = (size_t)__builtin_ctz(back), y = jb + j;
                    bk_near_push(l->pair_d + y * k, l->pair_i + y * k, k, &l->lim[y], ds[j], (uint32_t)x);
                }
            }
        }
    }
}

/** @brief The @p k nearest of @p nc columns to each of @p n rows, into the lane's pair lists. */
BK_INLINE void bk_cross_body(GV_HNSWBulkLane *l, const BkView *v, size_t n, const uint8_t *cols, const BkView *c, size_t nc,
                             size_t k, float step2, GV_BulkDots dots, size_t stride) {
    float one[BK_BLOCK], none[BK_BLOCK];
    for (size_t j = 0; j < BK_BLOCK; ++j) {
        one[j] = 1.0f;
        none[j] = -INFINITY;
    }
    int32_t out[GV_BULK_TILE_A * BK_BLOCK];
    float ds[BK_BLOCK];
    for (size_t jb = 0; jb < nc; jb += BK_BLOCK) {
        for (size_t i = 0; i < n; i += GV_BULK_TILE_A) {
            const uint8_t *a[GV_BULK_TILE_A];
            for (size_t r = 0; r < GV_BULK_TILE_A; ++r) a[r] = v->row[i + r < n ? i + r : i];
            dots(a, cols + jb * stride, BK_BLOCK, stride, out);
            for (size_t x = i; x < i + GV_BULK_TILE_A && x < n; ++x) {
                uint32_t back, to = bk_block(out + (x - i) * BK_BLOCK, step2, v->base[x], 1.0f, c->base + jb, one, l->lim[x],
                                             none, ds, &back);
                for (size_t j; to && (j = (size_t)__builtin_ctz(to), 1); to &= to - 1)
                    if (ds[j] < l->lim[x])
                        bk_near_push(l->pair_d + x * k, l->pair_i + x * k, k, &l->lim[x], ds[j], (uint32_t)(jb + j));
            }
        }
    }
}

/** @brief Offer candidate @p id at distance @p d and direction @p h to a pool of @p slots. */
BK_INLINE void bk_offer_body(BkPool *p, size_t slots, uint32_t id, float d, uint16_t h) {
    float *ds = (float *)(p + 1);
    uint32_t *ids = (uint32_t *)(void *)(ds + slots);
    uint16_t *hs = (uint16_t *)(ids + slots);
    if (d >= p->farthest) return;
    unsigned hit = 0;
    size_t at = p->n;
    for (size_t i = 0; i < p->n; ++i) hit |= hs[i] == h;
    if (hit) {
        for (at = 0; hs[at] != h; ++at) {
        }
        if (ds[at] <= d) return;
    } else if (p->n == slots) {
        for (at = 0; ds[at] != p->farthest; ++at) {
        }
    } else {
        p->n++;
    }
    ds[at] = d;
    ids[at] = id;
    hs[at] = h;
    if (p->n < slots) return;
    float farthest = ds[0];
    for (size_t i = 1; i < slots; ++i) farthest = farthest > ds[i] ? farthest : ds[i];
    p->farthest = farthest;
}

/** @brief Direction hash of the step from projections @p from to @p to. */
BK_INLINE uint16_t bk_hash(const float *from, const float *to) {
    uint32_t bits = 0;
    for (size_t j = 0; j < BK_BITS; ++j) bits |= (uint32_t)(to[j] >= from[j]) << j;
    return (uint16_t)bits;
}

/** @brief Offer the @p n (candidate, distance) edges at @p e to member @p to's pool. */
BK_INLINE void bk_offers_body(const GV_HNSWBulk *b, const GV_HNSWBulkLane *l, BkPool *p, uint32_t to, const uint32_t *e, size_t n) {
    const float *own = b->proj + (size_t)to * BK_BITS;
    for (size_t i = 0; i < n; ++i) {
        uint32_t cand = l->ids[e[2 * i]];
        float d;
        memcpy(&d, &e[2 * i + 1], sizeof(d));
        uint32_t id = b->set[cand];
        if (d >= p->farthest) continue;
        bk_offer_body(p, b->slots, id, d, bk_hash(own, b->proj + (size_t)id * BK_BITS));
    }
}

typedef struct {
    float (*encode)(const BkCoder *, const float *, float, size_t, uint8_t *);
    float (*project)(const float *, const float *, const float *, size_t, float *);
    void (*pairs)(GV_HNSWBulkLane *, size_t, size_t, GV_BulkDots, size_t);
    void (*cross)(GV_HNSWBulkLane *, const BkView *, size_t, const uint8_t *, const BkView *, size_t, size_t, float, GV_BulkDots,
                  size_t);
    void (*offers)(const GV_HNSWBulk *, const GV_HNSWBulkLane *, BkPool *, uint32_t, const uint32_t *, size_t);
} BkOps;

#define BK_DEFINE(name, attr)                                                                                              \
    attr static float bk_encode_##name(const BkCoder *co, const float *x, float s, size_t dim, uint8_t *c) {               \
        return bk_encode_body(co, x, s, dim, c);                                                                           \
    }                                                                                                                      \
    attr static float bk_project_##name(const float *x, const float *from, const float *pl, size_t dim, float *out) {      \
        return bk_project_body(x, from, pl, dim, out);                                                                     \
    }                                                                                                                      \
    attr static void bk_pairs_##name(GV_HNSWBulkLane *l, size_t n, size_t k, GV_BulkDots dots, size_t stride) {            \
        bk_pairs_body(l, n, k, dots, stride);                                                                              \
    }                                                                                                                      \
    attr static void bk_cross_##name(GV_HNSWBulkLane *l, const BkView *v, size_t n, const uint8_t *cols, const BkView *c,  \
                                     size_t nc, size_t k, float step2, GV_BulkDots dots, size_t stride) {                  \
        bk_cross_body(l, v, n, cols, c, nc, k, step2, dots, stride);                                                       \
    }                                                                                                                      \
    attr static void bk_offers_##name(const GV_HNSWBulk *b, const GV_HNSWBulkLane *l, BkPool *p, uint32_t to,              \
                                      const uint32_t *e, size_t n) {                                                       \
        bk_offers_body(b, l, p, to, e, n);                                                                                 \
    }                                                                                                                      \
    static const BkOps bk_ops_##name = {bk_encode_##name, bk_project_##name, bk_pairs_##name, bk_cross_##name,             \
                                        bk_offers_##name};

BK_DEFINE(base, )
#if GV_HAVE_TARGET_AVX2
BK_DEFINE(avx2, GV_TARGET_AVX2)
#endif

/** @brief Kernels for this CPU. */
static const BkOps *bk_ops(void) {
#if GV_HAVE_TARGET_AVX2
    if (gv_cpu_has_avx2_fma()) return &bk_ops_avx2;
#endif
    return &bk_ops_base;
}

/** @brief Bytes of one pool of @p slots candidates. */
static size_t bk_pool_bytes(size_t slots) {
    return sizeof(BkPool) + slots * (sizeof(float) + sizeof(uint32_t) + sizeof(uint16_t));
}

static inline BkPool *bk_pool(const GV_HNSWBulk *b, size_t i) { return (BkPool *)(void *)(b->pools + i * b->pool_bytes); }

/** @brief Fan-out and leaf links for the effort @p efc asks for; -1 when only one-by-one linking gives it. */
static int bk_effort(GV_HNSWBulk *b, size_t efc) {
    static const struct { size_t efc, fan0, fan1, k; } table[] = {{64, 5, 2, 4}, {128, 6, 2, 6}, {256, 8, 2, 6}, {BK_MAX_EFC, 12, 3, 6}};
    for (size_t i = 0; i < sizeof(table) / sizeof(table[0]); ++i) {
        if (efc > table[i].efc) continue;
        b->fan0 = table[i].fan0;
        b->fan1 = table[i].fan1;
        b->leaf_k = table[i].k;
#ifdef BK_PROF
        if(kf0)b->fan0=kf0; if(kf1)b->fan1=kf1; if(klk)b->leaf_k=klk;
#endif
        return 0;
    }
    return -1;
}

/** @brief Allocate the arrays that live as long as the job and list its members; returns 0 or -1. */
static int bk_members(GV_HNSWBulk *b) {
    const GV_HNSWIndex *ix = b->ix;
    size_t m = b->m, dim = b->dim;
    b->node = (uint32_t *)gv_alloc(m * sizeof(uint32_t));
    b->proj = (float *)gv_alloc(m * BK_BITS * sizeof(float));
    b->hash = (uint64_t *)gv_alloc(m * sizeof(uint64_t));
    b->scale = (float *)gv_alloc(m * sizeof(float));
    b->len = (float *)gv_alloc(m * sizeof(float));
    b->level = (uint8_t *)gv_alloc(m);
    b->set = (uint32_t *)gv_alloc(m * sizeof(uint32_t));
    b->pools = (uint8_t *)gv_alloc(m * b->pool_bytes);
    b->planes = (float *)gv_alloc(BK_BITS * dim * sizeof(float));
    b->origin = (float *)gv_calloc(dim, sizeof(float));
    if (!b->node || !b->proj || !b->hash || !b->scale || !b->len || !b->level || !b->set || !b->pools || !b->planes || !b->origin) return -1;
    size_t at = 0;
    for (size_t i = 0; i < b->count; ++i) {
        __atomic_store_n(&ix->nodes[i].moved, 0, __ATOMIC_RELAXED);
        if (ix->nodes[i].deleted) continue;
        b->node[at] = (uint32_t)i;
        b->level[at++] = (uint8_t)ix->nodes[i].level;
    }
    if (b->metric == GV_DISTANCE_EUCLIDEAN) memcpy(b->origin, soa_storage_row(ix->soa_storage, ix->nodes[b->node[0]].vector_index), dim * sizeof(float));
    uint32_t seed = 0x6a09e667u;
    for (size_t i = 0; i < BK_BITS * dim; ++i) {
        float s = 0.0f;
        for (int t = 0; t < 6; ++t) s += (float)gv_xorshift32(&seed) * (1.0f / 4294967296.0f) - 0.5f;
        b->planes[i] = s;
    }
    return 0;
}

/** @brief Work units of phase @p phase. */
static size_t bk_units(const GV_HNSWBulk *b, int phase) {
    switch (phase) {
        case BK_PREP: return (b->m + 255) / 256;
        case BK_FIT:
        case BK_LEAD:
        case BK_REACH:
        case BK_FLOOR: return 1;
        case BK_ASSIGN: return b->leaders > 1 ? (b->n + BK_ROWS - 1) / BK_ROWS : 0;
        case BK_CLUSTER: return b->clusters;
        case BK_PICK: return (b->n + 31) / 32;
        case BK_BACK: return (b->n + 63) / 64;
        case BK_DUPS: return (b->n_dup + 255) / 256;
        case BK_FLIP: return (b->count + 4095) / 4096;
        default: return 0;
    }
}

/** @brief Rows of @p ix waiting for links that no earlier job had to leave out. */
static size_t bk_fresh(const GV_HNSWIndex *ix) {
    size_t n = 0;
    for (size_t i = 0; i < ix->count; ++i)
        n += __atomic_load_n(&ix->nodes[i].link_state, __ATOMIC_RELAXED) != GV_HNSW_LINKED &&
             __atomic_load_n(&ix->nodes[i].moved, __ATOMIC_RELAXED) != GV_HNSW_LEFT_OUT;
    return n;
}

GV_HNSWBulk *gv_hnsw_bulk_plan(void *index) {
    GV_HNSWIndex *ix = (GV_HNSWIndex *)index;
    if (!ix || ix->count > (size_t)INT32_MAX || ix->dimension > BK_MAX_DIM) return NULL;
    if (ix->distance_type != GV_DISTANCE_EUCLIDEAN && ix->distance_type != GV_DISTANCE_COSINE &&
        ix->distance_type != GV_DISTANCE_DOT_PRODUCT) return NULL;
    size_t pending = __atomic_load_n(&ix->n_unlinked, __ATOMIC_ACQUIRE);
    if (pending < BK_MIN_NODES || pending < ix->count / 5) return NULL;
    pending = bk_fresh(ix);
    if (pending < BK_MIN_NODES || pending < ix->count / 5) return NULL;
    GV_HNSWBulk *b = (GV_HNSWBulk *)gv_calloc(1, sizeof(*b));
    if (!b) return NULL;
    b->ix = ix;
    b->metric = ix->distance_type;
    b->dim = ix->dimension;
    b->stride = (ix->dimension + GV_BULK_ALIGN - 1) / GV_BULK_ALIGN * GV_BULK_ALIGN;
    b->count = ix->count;
    for (size_t i = 0; i < b->count; ++i) b->m += !ix->nodes[i].deleted;
    b->slots = 4 * ix->M < 32 ? 32 : 4 * ix->M > 256 ? 256 : 4 * ix->M;
    b->pool_bytes = bk_pool_bytes(b->slots);
    b->dots = gv_bulk_dots();
    b->space = gv_bulk_space_new(b->dim);
    b->phase = b->space ? BK_FIT : BK_PREP;
    pthread_mutex_init(&b->mu, NULL);
    size_t need = b->m * (b->pool_bytes + 168), have = gv_mem_available();
    if (b->m < BK_MIN_NODES || bk_effort(b, __atomic_load_n(&ix->efConstruction, __ATOMIC_RELAXED)) != 0 ||
        (have > 0 && have / 5 * 4 < need + (size_t)gv_get_cpu_count() * 8 * BK_CLUSTER_AIM * b->stride / 4) ||
        bk_members(b) != 0) {
        gv_hnsw_bulk_free(b);
        return NULL;
    }
    b->units = bk_units(b, b->phase);
    return b;
}

/** @brief Drop what belongs to the level just linked. */
static void bk_run_free(GV_HNSWBulk *b) {
    gv_free(b->lead_coder.lo);
    gv_free(b->lead_codes);
    gv_free(b->lead.base);
    gv_free(b->nearby);
    gv_free(b->hub);
    gv_free(b->hub_codes);
    gv_free(b->hub_base);
    gv_free(b->cluster);
    gv_free(b->cluster_of);
    b->lead_coder.lo = b->lead.base = NULL;
    b->lead_codes = NULL;
    b->nearby = NULL;
    b->hub = NULL;
    b->hub_codes = NULL;
    b->hub_base = NULL;
    b->hubs = 0;
    b->cluster = NULL;
    b->cluster_of = NULL;
}

void gv_hnsw_bulk_free(GV_HNSWBulk *b) {
    if (!b) return;
    bk_run_free(b);
    gv_bulk_space_free(b->space);
    gv_free(b->codes);
    gv_free(b->base);
    gv_free(b->node);
    gv_free(b->proj);
    gv_free(b->hash);
    gv_free(b->scale);
    gv_free(b->len);
    gv_free(b->level);
    gv_free(b->planes);
    gv_free(b->origin);
    gv_free(b->dup);
    gv_free(b->from);
    gv_free(b->queue);
    gv_free(b->set);
    gv_free(b->pools);
    pthread_mutex_destroy(&b->mu);
    gv_free(b);
}

GV_HNSWBulkLane *gv_hnsw_bulk_open(GV_HNSWBulk *b) {
    if (!b) return NULL;
    GV_HNSWBulkLane *l = (GV_HNSWBulkLane *)gv_calloc(1, sizeof(*l));
    if (!l) return NULL;
    size_t rows = BK_LEAF_MAX + BK_SPARE;
    l->b = b;
    l->leaf = (uint8_t *)gv_alloc(rows * b->stride);
    l->lead = (uint8_t *)gv_alloc(rows * b->stride);
    l->leaf_base = (float *)gv_alloc(rows * sizeof(float));
    l->leaf_len = (float *)gv_alloc(rows * sizeof(float));
    l->edges = (uint32_t *)gv_alloc(BK_LEAF_MAX * BK_NEAR_MAX * 4 * sizeof(uint32_t));
    l->edge_at = (uint32_t *)gv_alloc((rows + 1) * sizeof(uint32_t));
    l->coder.lo = (float *)gv_alloc(b->dim * 2 * sizeof(float));
    if (b->space) l->room = (float *)gv_calloc(GV_BULK_SPACE_RUN * b->space->wide, sizeof(float));
    if ((l->room || !b->space) && l->leaf && l->lead && l->leaf_base && l->leaf_len && l->edges && l->edge_at && l->coder.lo) return l;
    gv_hnsw_bulk_close(l);
    return NULL;
}

/** @brief Stop the job: every lane's next fetch reports failure. */
static void bk_fail(GV_HNSWBulk *b) {
    pthread_mutex_lock(&b->mu);
    b->failed = 1;
    pthread_mutex_unlock(&b->mu);
}

/** @brief Free the arrays bk_lane_room() sizes. */
static void bk_lane_drop(GV_HNSWBulkLane *l) {
    gv_free(l->codes);
    gv_free(l->ids);
    gv_free(l->base);
    gv_free(l->len);
    gv_free(l->rows);
    gv_free(l->pair_d);
    gv_free(l->pair_i);
    gv_free(l->lim);
    gv_free(l->mark);
}

void gv_hnsw_bulk_close(GV_HNSWBulkLane *l) {
    if (!l) return;
    if (l->busy) bk_fail(l->b);
    bk_lane_drop(l);
    gv_free(l->leaf);
    gv_free(l->lead);
    gv_free(l->leaf_base);
    gv_free(l->leaf_len);
    gv_free(l->edges);
    gv_free(l->edge_at);
    gv_free(l->coder.lo);
    gv_free(l->room);
    gv_free(l);
}

/** @brief Room in the lane for a cluster of @p n rows; returns 0 or -1. */
static int bk_lane_room(GV_HNSWBulkLane *l, size_t n) {
    if (n <= l->cap) return 0;
    size_t cap = n + n / 4, rows = cap + BK_SPARE;
    bk_lane_drop(l);
    l->cap = 0;
    l->codes = (uint8_t *)gv_alloc(rows * l->b->stride);
    l->ids = (uint32_t *)gv_alloc(rows * sizeof(uint32_t));
    l->base = (float *)gv_alloc(rows * sizeof(float));
    l->len = (float *)gv_alloc(rows * sizeof(float));
    l->rows = (const uint8_t **)gv_alloc(rows * sizeof(*l->rows));
    l->pair_d = (float *)gv_alloc(rows * BK_NEAR_MAX * sizeof(float));
    l->pair_i = (uint32_t *)gv_alloc(rows * BK_NEAR_MAX * sizeof(uint32_t));
    l->lim = (float *)gv_alloc(rows * sizeof(float));
    l->mark = (uint32_t *)gv_calloc(rows, sizeof(uint32_t));
    l->merge = 0;
    if (!l->codes || !l->ids || !l->base || !l->len || !l->rows || !l->pair_d || !l->pair_i || !l->lim ||
        !l->mark) return -1;
    l->cap = cap;
    return 0;
}

/** @brief Vector of member @p g. */
static inline const float *bk_vec(const GV_HNSWBulk *b, size_t g) {
    return soa_storage_row(b->ix->soa_storage, b->ix->nodes[b->node[g]].vector_index);
}

/** @brief Fit @p co to at most BK_ROWS / 8 of the @p n members named by @p ids; returns 0, or -1 when their distances overflow. */
static int bk_coder_fit(const GV_HNSWBulk *b, BkCoder *co, const uint32_t *ids, size_t n) {
    float *lo = co->lo, *hi = co->lo + b->dim, widest = 0.0f;
    if (b->space) {
        co->step2 = b->space->step2;
        return 0;
    }
    size_t step = n > BK_ROWS / 8 ? n / (BK_ROWS / 8) : 1;
    for (size_t j = 0; j < b->dim; ++j) {
        lo[j] = INFINITY;
        hi[j] = -INFINITY;
    }
    for (size_t i = 0; i < n; i += step) {
        const float *x = bk_vec(b, b->set[ids[i]]);
        float s = b->scale[b->set[ids[i]]];
        for (size_t j = 0; j < b->dim; ++j) {
            float v = x[j] * s;
            lo[j] = v < lo[j] ? v : lo[j];
            hi[j] = v > hi[j] ? v : hi[j];
        }
    }
    for (size_t j = 0; j < b->dim; ++j) {
        float span = hi[j] - lo[j];
        if (!isfinite(span)) lo[j] = span = 0.0f;
        widest = span > widest ? span : widest;
    }
    for (size_t j = 0; j < b->dim; ++j) lo[j] -= 0.5f * (widest - (hi[j] - lo[j] > 0.0f ? hi[j] - lo[j] : 0.0f));
    co->inv = widest > 0.0f && isfinite(127.0f / widest) ? 127.0f / widest : 0.0f;
    co->step2 = co->inv > 0.0f ? 1.0f / (co->inv * co->inv) : 0.0f;
    return isfinite(co->step2 * (4.0f * 127.0f * 127.0f) * (float)b->dim) ? 0 : -1;
}

/** @brief Encode member @p g with @p co into row @p c; returns its squared length in that space. */
static float bk_encode(const GV_HNSWBulk *b, const BkCoder *co, size_t g, uint8_t *c) {
    if (b->space) {
        memcpy(c, b->codes + g * b->stride, b->stride);
        return b->base[g];
    }
    float sq = bk_ops()->encode(co, bk_vec(b, g), b->scale[g], b->dim, c);
    memset(c + b->dim, 0, b->stride - b->dim);
    return co->step2 * sq;
}

/** @brief Hash of the bytes of the @p dim values at @p x. */
static uint64_t bk_row_hash(const float *x, size_t dim) {
    uint64_t h = dim, w;
    size_t j = 0;
    for (; j + 2 <= dim; j += 2) {
        memcpy(&w, x + j, sizeof(w));
        h = (h ^ w) * 0x9e3779b97f4a7c15ull;
        h ^= h >> 32;
    }
    if (j < dim) {
        uint32_t last;
        memcpy(&last, x + j, sizeof(last));
        h ^= last;
    }
    return gv_mix64(h);
}

/** @brief 1 when all @p dim values at @p x are zero. */
static int bk_zero(const float *x, size_t dim) {
    size_t j = 0;
    while (j < dim && x[j] == 0.0f) ++j;
    return j == dim;
}

/** @brief Factor codes scale a row of squared length @p len2 by. */
static float bk_scale(const GV_HNSWBulk *b, float len2) {
    if (b->metric == GV_DISTANCE_EUCLIDEAN) return 1.0f;
    return len2 > 0.0f ? 1.0f / sqrtf(len2) : 0.0f;
}

/** @brief Copy the rows the space is fitted to: a few spread over the members to check it with, then the rest. */
static void bk_sample(GV_HNSWBulk *b) {
    float p[BK_BITS];
    size_t most = b->m / 2 < GV_BULK_SPACE_SAMPLE ? b->m / 2 : GV_BULK_SPACE_SAMPLE;
    for (size_t i = 0; i < most; ++i) {
        size_t rest = most - GV_BULK_SPACE_ASKS, at = i < GV_BULK_SPACE_ASKS ? b->m * i / GV_BULK_SPACE_ASKS
                                                                             : b->m * (2 * (i - GV_BULK_SPACE_ASKS) + 1) / (2 * rest);
        const float *x = bk_vec(b, at);
        float s = bk_scale(b, bk_ops()->project(x, b->origin, b->planes, b->dim, p));
        if (isfinite(s)) gv_bulk_space_add(b->space, x, s);
    }
}

/** @brief Fit the space, or drop it when it ranks neighbours badly. */
static void bk_fit(GV_HNSWBulk *b) {
    size_t stride = 0;
    if (gv_bulk_space_fit(b->space)) {
        stride = b->space->k;
        b->codes = (uint8_t *)gv_alloc(b->m * stride);
        b->base = (float *)gv_alloc(b->m * sizeof(float));
    }
    if (b->codes && b->base) {
        b->stride = stride;
        return;
    }
    gv_bulk_space_free(b->space);
    b->space = NULL;
}

/** @brief Norms, hashes and projections of 256 members; rows whose squared length no float holds well are left out. */
static void bk_prep(GV_HNSWBulkLane *l, size_t unit) {
    GV_HNSWBulk *b = l->b;
    size_t to = (unit + 1) * 256 < b->m ? (unit + 1) * 256 : b->m;
    int l2 = b->metric == GV_DISTANCE_EUCLIDEAN;
    float least = l2 ? 1e-28f : FLT_MIN * 4.0f * (float)b->dim, most = l2 ? FLT_MAX / (16.0f * (float)b->dim) : FLT_MAX;
    for (size_t g = unit * 256; g < to; ++g) {
        const float *x = bk_vec(b, g);
        float *p = b->proj + g * BK_BITS;
        float len2 = bk_ops()->project(x, b->origin, b->planes, b->dim, p), s = bk_scale(b, len2);
        for (size_t j = 0; j < BK_BITS && b->metric == GV_DISTANCE_COSINE; ++j) p[j] *= s;
        b->len[g] = b->metric == GV_DISTANCE_DOT_PRODUCT ? sqrtf(len2) : 1.0f;
        b->hash[g] = bk_row_hash(x, b->dim);
        b->scale[g] = s;
        if (b->space) {
            size_t at = g % GV_BULK_SPACE_RUN;
            gv_bulk_space_row(b->space, x, s, l->room, at);
            if (at + 1 == GV_BULK_SPACE_RUN || g + 1 == to)
                gv_bulk_space_encode(b->space, l->room, at + 1, b->codes + (g - at) * b->stride, b->base + (g - at));
        }
        if ((len2 >= least && len2 <= most) || (len2 < least && bk_zero(x, b->dim))) continue;
        b->scale[g] = -1.0f;
        __atomic_store_n(&b->ix->nodes[b->node[g]].moved, GV_HNSW_LEFT_OUT, __ATOMIC_RELAXED);
    }
}

#define BK_HUBS_MAX 128u
#define BK_BRIDGES 16u
#define BK_FLAT_ROWS 4096u
#define BK_FLAT_ASK 63u
#define BK_FLAT_RATIO 0.75f
#define BK_FLAT_FAN0 10u
#define BK_FLAT_FAN1 3u

/** @brief 1 when a sample's nearest rows are about as far as its average ones, so clusters say little; 0, or -1 without memory. */
static int bk_flat(const GV_HNSWBulk *b) {
    size_t n = b->n < BK_FLAT_ROWS ? b->n / 4 * 4 : BK_FLAT_ROWS;
    if (n < BK_FLAT_ASK) return 0;
    BkCoder co = {.lo = (float *)gv_alloc(2 * b->dim * sizeof(float))};
    uint32_t *pick = (uint32_t *)gv_alloc(n * sizeof(uint32_t));
    uint8_t *codes = (uint8_t *)gv_alloc(n * b->stride);
    float *base = (float *)gv_alloc(n * sizeof(float)), ratio = 0.0f;
    int32_t *dots = (int32_t *)gv_alloc(GV_BULK_TILE_A * n * sizeof(int32_t));
    int rc = co.lo && pick && codes && base && dots ? 0 : -1;
    for (size_t i = 0; i < n && rc == 0; ++i) pick[i] = (uint32_t)(b->n * i / n);
    if (rc == 0) rc = bk_coder_fit(b, &co, pick, n);
    if (rc == 0) {
        for (size_t i = 0; i < n; ++i) base[i] = bk_encode(b, &co, b->set[pick[i]], codes + i * b->stride);
        for (size_t at = 0; at < BK_FLAT_ASK; ++at) {
            size_t t = at % GV_BULK_TILE_A;
            if (t == 0) {
                const uint8_t *ask[GV_BULK_TILE_A];
                for (size_t k = 0; k < GV_BULK_TILE_A; ++k) ask[k] = codes + (at + k) * b->stride;
                b->dots(ask, codes, n, b->stride, dots);
            }
            float nearby = INFINITY, sum = 0.0f;
            for (size_t j = 0; j < n; ++j) {
                if (j == at) continue;
                float d = base[at] + base[j] - 2.0f * co.step2 * (float)dots[t * n + j];
                nearby = d < nearby ? d : nearby;
                sum += d;
            }
            ratio += sum > 0.0f ? nearby * (float)(n - 1) / sum : 0.0f;
        }
        rc = ratio > BK_FLAT_RATIO * (float)BK_FLAT_ASK;
    }
    gv_free(co.lo);
    gv_free(pick);
    gv_free(codes);
    gv_free(base);
    gv_free(dots);
    return rc;
}

/** @brief Put each row in more clusters when the data has none of its own. */
static int bk_widen(GV_HNSWBulk *b) {
    int flat = b->fan0 < BK_FLAT_FAN0 || b->fan1 < BK_FLAT_FAN1 ? bk_flat(b) : 0;
    if (flat <= 0) return flat;
    if (b->fan0 < BK_FLAT_FAN0) b->fan0 = BK_FLAT_FAN0;
    b->fan1 = BK_FLAT_FAN1;
    gv_free(b->nearby);
    b->nearby = (uint16_t *)gv_alloc(b->n * b->fan0 * sizeof(uint16_t));
    return b->nearby ? 0 : -1;
}

/** @brief Pick the leaders of this level, encode them and keep up to BK_HUBS_MAX of them, or of its members, as hubs. */
static int bk_leaders(GV_HNSWBulk *b) {
    size_t n = b->leaders, rows = (n + BK_BLOCK - 1) / BK_BLOCK * BK_BLOCK;
    if (n < 2) {
        n = b->n / 32 < 16 ? 16 : b->n / 32;
        if (n > b->n) n = b->n;
        if (n > BK_HUBS_MAX) n = BK_HUBS_MAX;
    } else if (b->run_level == 0 && bk_widen(b) != 0) {
        return -1;
    }
    uint32_t seed = 0x1f83d9abu, *pick = b->hub = (uint32_t *)gv_alloc(n * sizeof(uint32_t));
    if (!pick) return -1;
    for (size_t i = 0; i < n; ++i) {
        size_t from = b->n * i / n, span = b->n * (i + 1) / n - from;
        pick[i] = (uint32_t)(from + gv_xorshift32(&seed) % span);
    }
    int rc = 0;
    if (b->leaders > 1) {
        b->lead_coder.lo = (float *)gv_alloc(2 * b->dim * sizeof(float));
        b->lead_codes = (uint8_t *)gv_calloc(rows, b->stride);
        b->lead.base = (float *)gv_alloc(rows * sizeof(float));
        if (!b->lead_coder.lo || !b->lead_codes || !b->lead.base) return -1;
        for (size_t i = 0; i < rows; ++i) b->lead.base[i] = INFINITY;
        rc = bk_coder_fit(b, &b->lead_coder, pick, n);
        for (size_t i = 0; i < n && rc == 0; ++i)
            b->lead.base[i] = bk_encode(b, &b->lead_coder, b->set[pick[i]], b->lead_codes + i * b->stride);
    }
    b->hubs = n < BK_HUBS_MAX ? n : BK_HUBS_MAX;
    for (size_t i = 0; i < b->hubs; ++i) pick[i] = b->set[pick[n * i / b->hubs]];
    if (!b->space || rc != 0) return rc;
    b->hub_codes = (uint8_t *)gv_calloc(b->hubs + 3, b->stride);
    b->hub_base = (float *)gv_alloc(b->hubs * sizeof(float));
    if (!b->hub_codes || !b->hub_base) return -1;
    for (size_t i = 0; i < b->hubs; ++i) b->hub_base[i] = bk_encode(b, &b->lead_coder, pick[i], b->hub_codes + i * b->stride);
    return 0;
}

/** @brief Read up to BK_ROWS more rows of the lane's unit into codes. */
static void bk_gather(GV_HNSWBulkLane *l) {
    GV_HNSWBulk *b = l->b;
    const BkCoder *co = l->phase == BK_ASSIGN ? &b->lead_coder : &l->coder;
    size_t to = l->got + BK_ROWS < l->n ? l->got + BK_ROWS : l->n;
    for (size_t i = l->got; i < to; ++i) {
        l->base[i] = bk_encode(b, co, b->set[l->ids[i]], l->codes + i * b->stride);
        l->len[i] = b->len[b->set[l->ids[i]]];
    }
    l->got = to;
    l->ready = l->got == l->n;
}

/** @brief Start @p n empty lists of @p k. */
static void bk_near_reset(GV_HNSWBulkLane *l, size_t n, size_t k) {
    for (size_t i = 0; i < n * k; ++i) {
        l->pair_d[i] = INFINITY;
        l->pair_i[i] = UINT32_MAX;
    }
    for (size_t i = 0; i < n + BK_SPARE; ++i) l->lim[i] = i < n ? INFINITY : -INFINITY;
}

/** @brief Link the @p n rows of the lane's cluster named by @p idx to their nearest in both directions. */
static void bk_leaf(GV_HNSWBulkLane *l, const uint32_t *idx, size_t n) {
    GV_HNSWBulk *b = l->b;
    size_t k = b->leaf_k < n - 1 ? b->leaf_k : n - 1;
    if (n < 2) return;
    T0(t0);
    for (size_t i = 0; i < n; ++i) {
        memcpy(l->leaf + i * b->stride, l->codes + (size_t)idx[i] * b->stride, b->stride);
        l->leaf_base[i] = l->base[idx[i]];
        l->leaf_len[i] = l->len[idx[i]];
        if (b->metric == GV_DISTANCE_DOT_PRODUCT) l->leaf_base[i] -= 1.0f;
    }
    memset(l->leaf + n * b->stride, 0, BK_SPARE * b->stride);
    for (size_t i = n; i < n + BK_SPARE; ++i) {
        l->leaf_base[i] = INFINITY;
        l->leaf_len[i] = 1.0f;
    }
    bk_near_reset(l, n, k);
#ifdef BK_PROF
    if (!getenv("BKNOLIM"))
#endif
    for (size_t i = 0; i < n; ++i) l->lim[i] = bk_pool(b, l->ids[idx[i]])->farthest;
    for (size_t i = 0; i < n * k; ++i) l->pair_d[i] = l->lim[i / k];
    TA(20, t0);T0(t1);
    bk_ops()->pairs(l, n, k, b->dots, b->stride);
    TA(21, t1);T0(t2);

    uint32_t *at = l->edge_at;
    memset(at, 0, (n + 1) * sizeof(*at));
    for (size_t i = 0; i < n * k; ++i) {
        if (l->pair_i[i] >= n) continue;
        at[i / k]++;
        at[l->pair_i[i]]++;
    }
    uint32_t sum = 0;
    for (size_t i = 0; i <= n; ++i) {
        uint32_t c = at[i];
        at[i] = sum;
        sum += c;
    }
    for (size_t i = 0; i < n * k; ++i) {
        uint32_t x = (uint32_t)(i / k), y = l->pair_i[i], *e;
        if (y >= n) continue;
        e = l->edges + 2 * (size_t)at[x]++;
        e[0] = idx[y];
        memcpy(&e[1], &l->pair_d[i], sizeof(float));
        e = l->edges + 2 * (size_t)at[y]++;
        e[0] = idx[x];
        memcpy(&e[1], &l->pair_d[i], sizeof(float));
    }
    for (size_t i = 0, from = 0; i < n; from = at[i++]) {
        uint32_t pos = l->ids[idx[i]];
        BkPool *p = bk_pool(b, pos);
        for (size_t at2 = 0; i + 2 < n && at2 < b->pool_bytes; at2 += 64)
            __builtin_prefetch((const char *)bk_pool(b, l->ids[idx[i + 2]]) + at2, 1);
        while (__atomic_exchange_n(&p->lock, 1, __ATOMIC_ACQUIRE)) sched_yield();
        bk_ops()->offers(b, l, p, b->set[pos], l->edges + 2 * from, at[i] - from);
        __atomic_store_n(&p->lock, 0, __ATOMIC_RELEASE);
    }
    TA(22, t2);
}

/** @brief Turn per-point leader lists into member lists; @p off gets @p leaders + 1 offsets. */
static void bk_invert(const uint32_t *nearby, size_t n, size_t fan, size_t leaders, const uint32_t *idx, uint32_t *off,
                      uint32_t *out) {
    memset(off, 0, (leaders + 2) * sizeof(*off));
    for (size_t i = 0; i < n * fan; ++i)
        if (nearby[i] < leaders) off[nearby[i] + 2]++;
    for (size_t c = 2; c < leaders + 2; ++c) off[c] += off[c - 1];
    for (size_t i = 0; i < n * fan; ++i)
        if (nearby[i] < leaders) out[off[nearby[i] + 1]++] = idx[i / fan];
}

/** @brief Drop repeated rows from the @p n in @p idx; returns how many stay. */
static size_t bk_distinct(GV_HNSWBulkLane *l, uint32_t *idx, size_t n) {
    size_t kept = 0;
    uint32_t stamp = ++l->merge;
    for (size_t i = 0; i < n; ++i) {
        if (l->mark[idx[i]] == stamp) continue;
        l->mark[idx[i]] = stamp;
        idx[kept++] = idx[i];
    }
    return kept;
}

/** @brief Split the rows @p idx around random leaders until the pieces fit a leaf; returns 0 or -1. */
static int bk_split(GV_HNSWBulkLane *l, uint32_t *idx, size_t n, size_t depth) {
    GV_HNSWBulk *b = l->b;
    if (n <= BK_LEAF_MAX) {
        bk_leaf(l, idx, n);
        return 0;
    }
    if (depth >= BK_DEPTH_MAX) {
        for (size_t i = 0; i < n; i += BK_LEAF_MAX) bk_leaf(l, idx + i, n - i < BK_LEAF_MAX ? n - i : BK_LEAF_MAX);
        return 0;
    }
    size_t fan = depth == 0 ? b->fan0 : depth == 1 ? b->fan1 : 1;
    size_t leaders = n * fan / BK_LEAF_AIM + 1;
    if (leaders < 2 * fan) leaders = 2 * fan;
    if (leaders > BK_LEAF_MAX) leaders = BK_LEAF_MAX;
    BkView v = {l->rows, (float *)gv_alloc(n * sizeof(float))}, c = {NULL, l->leaf_base};
    uint32_t *off = (uint32_t *)gv_alloc((leaders + 2 + n * fan) * sizeof(uint32_t));
    if (!v.base || !off) {
        gv_free(v.base);
        gv_free(off);
        return -1;
    }
    uint32_t *out = off + leaders + 2;
    for (size_t i = 0; i < n; ++i) {
        v.row[i] = l->codes + (size_t)idx[i] * b->stride;
        v.base[i] = l->base[idx[i]];
    }
    for (size_t i = 0; i < leaders + BK_SPARE; ++i) {
        size_t from = n * i / leaders, span = n * (i + 1) / leaders - from;
        size_t pick = i < leaders ? from + gv_xorshift32(&l->seed) % span : 0;
        memcpy(l->lead + i * b->stride, v.row[pick], b->stride);
        c.base[i] = i < leaders ? v.base[pick] : INFINITY;
    }
    bk_near_reset(l, n, fan);
    T0(t0);
    bk_ops()->cross(l, &v, n, l->lead, &c, leaders, fan, l->coder.step2, b->dots, b->stride);
    TA(23, t0);
    bk_invert(l->pair_i, n, fan, leaders, idx, off, out);
    gv_free(v.base);
    int rc = 0;
    for (size_t at = 0; at < leaders && rc == 0;) {
        size_t end = at + 1, from = off[at];
        while (end < leaders && off[end] - from < BK_LEAF_MIN && off[end + 1] - from <= BK_LEAF_MAX) ++end;
        size_t got = off[end] - from;
        if (end > at + 1) got = bk_distinct(l, out + from, got);
        if (got > 0) rc = bk_split(l, out + from, got, got > n - n / 8 ? BK_DEPTH_MAX : depth + 1);
        at = end;
    }
    gv_free(off);
    return rc;
}

/** @brief Clusters of the whole level from the leaders each point chose. */
static int bk_clusters(GV_HNSWBulk *b) {
    b->cluster = (size_t *)gv_calloc(b->leaders + 2, sizeof(size_t));
    if (!b->cluster) return -1;
    if (b->leaders < 2) {
        b->cluster[1] = b->n;
        b->clusters = 1;
        return 0;
    }
    size_t total = b->n * b->fan0, *off = b->cluster;
    b->cluster_of = (uint32_t *)gv_alloc(total * sizeof(uint32_t));
    if (!b->cluster_of) return -1;
    for (size_t i = 0; i < total; ++i)
        if (b->nearby[i] < b->leaders) off[b->nearby[i] + 2]++;
    for (size_t c = 2; c < b->leaders + 2; ++c) off[c] += off[c - 1];
    uint32_t *moved = (uint32_t *)gv_alloc(2 * b->n * sizeof(uint32_t));
    size_t *first = (size_t *)gv_calloc(b->leaders + 2, sizeof(size_t));
    if (moved && first) {
        uint32_t *was = moved + b->n;
        memcpy(was, b->set, b->n * sizeof(uint32_t));
        for (size_t i = 0; i < b->n; ++i) first[(b->nearby[i * b->fan0] < b->leaders ? b->nearby[i * b->fan0] : b->leaders) + 1]++;
        for (size_t c = 1; c < b->leaders + 2; ++c) first[c] += first[c - 1];
        for (size_t i = 0; i < b->n; ++i) {
            moved[i] = (uint32_t)first[b->nearby[i * b->fan0] < b->leaders ? b->nearby[i * b->fan0] : b->leaders]++;
            b->set[moved[i]] = was[i];
        }
    }
    for (size_t i = 0; i < total; ++i)
        if (b->nearby[i] < b->leaders)
            b->cluster_of[off[b->nearby[i] + 1]++] = moved && first ? moved[i / b->fan0] : (uint32_t)(i / b->fan0);
    gv_free(moved);
    gv_free(first);
    gv_free(b->nearby);
    b->nearby = NULL;
    size_t *cut = (size_t *)gv_alloc((b->leaders + total / BK_CLUSTER_MAX + 2) * sizeof(size_t)), n = 0;
    if (!cut) return -1;
    for (size_t c = 0; c < b->leaders; ++c)
        for (size_t at = off[c]; at < off[c + 1]; at += BK_CLUSTER_MAX) cut[n++] = at;
    cut[n] = off[b->leaders];
    gv_free(off);
    b->cluster = cut;
    b->clusters = n;
    return n > 0 ? 0 : -1;
}

/** @brief Start linking level @p level; returns 0, 1 when fewer than two members reach it, or -1. */
static int bk_level(GV_HNSWBulk *b, size_t level) {
    size_t n = 0;
    bk_run_free(b);
    for (size_t i = 0; i < b->n; ++i)
        if (b->level[b->set[i]] >= level) b->set[n++] = b->set[i];
    b->n = n;
    b->run_level = level;
    if (n > 0) b->top = b->node[b->set[0]];
    if (n < 2) return 1;
    for (size_t i = 0; i < n; ++i) {
        BkPool *p = bk_pool(b, i);
        p->farthest = INFINITY;
        p->n = 0;
        p->lock = 0;
    }
    b->leaders = n <= 2 * BK_CLUSTER_AIM ? 1 : n * b->fan0 / BK_CLUSTER_AIM;
    if (b->leaders > BK_LEADERS_MAX) b->leaders = BK_LEADERS_MAX;
    if (b->leaders < 2) return 0;
    b->nearby = (uint16_t *)gv_alloc(n * b->fan0 * sizeof(uint16_t));
    return b->nearby ? 0 : -1;
}

/** @brief Keep one member per distinct hash, the one on the highest level, in the set and pair the others with it. */
static int bk_dedupe(GV_HNSWBulk *b) {
    size_t cap = 16;
    while (cap < 2 * b->m) cap *= 2;
    uint32_t *table = (uint32_t *)gv_alloc(cap * sizeof(uint32_t)), *keep = (uint32_t *)gv_alloc(b->m * sizeof(uint32_t));
    if (!table || !keep) {
        gv_free(table);
        gv_free(keep);
        return -1;
    }
    memset(table, 0xFF, cap * sizeof(uint32_t));
    for (size_t g = 0; g < b->m; ++g) {
        if (b->scale[g] < 0.0f) continue;
        size_t at = b->hash[g] & (cap - 1);
        while (table[at] != UINT32_MAX && b->hash[table[at]] != b->hash[g]) at = (at + 1) & (cap - 1);
        if (table[at] == UINT32_MAX) table[at] = (uint32_t)g;
        keep[g] = (uint32_t)at;
        if (table[at] == g) continue;
        b->n_dup++;
        if (b->level[g] > b->level[table[at]]) table[at] = (uint32_t)g;
    }
    b->n = 0;
    for (size_t g = 0; g < b->m; ++g) {
        keep[g] = b->scale[g] < 0.0f ? (uint32_t)g : table[keep[g]];
        if (keep[g] == g && b->scale[g] >= 0.0f) b->set[b->n++] = (uint32_t)g;
    }
    int rc = b->n > 0 ? 0 : -1;
    if (rc == 0 && b->n_dup > 0) {
        b->dup = (uint32_t *)gv_alloc(2 * b->n_dup * sizeof(uint32_t));
        rc = b->dup ? 0 : -1;
        memset(table, 0, b->m * sizeof(uint32_t));
        for (size_t g = 0; g < b->m; ++g) table[keep[g]] += keep[g] != g;
        for (size_t g = 0, sum = 0; g < b->m; ++g) {
            uint32_t c = table[g];
            table[g] = (uint32_t)sum;
            sum += c;
        }
        for (size_t g = 0; g < b->m && rc == 0; ++g) {
            if (keep[g] == g) continue;
            uint32_t *d = b->dup + 2 * (size_t)table[keep[g]]++;
            d[0] = keep[g];
            d[1] = (uint32_t)g;
        }
    }
    gv_free(table);
    gv_free(keep);
    return rc;
}

/** @brief Serial work between phases; returns the next phase or -1. */
static int bk_advance(GV_HNSWBulk *b) {
    int rc;
    switch (b->phase) {
        case BK_PREP:
            if (bk_dedupe(b) != 0) return -1;
            rc = bk_level(b, 0);
            return rc < 0 ? -1 : rc > 0 ? BK_DUPS : BK_LEAD;
        case BK_LEAD:
            if (b->leaders > 1) return BK_ASSIGN;
            return bk_clusters(b) != 0 ? -1 : BK_CLUSTER;
        case BK_ASSIGN:
            return bk_clusters(b) != 0 ? -1 : BK_CLUSTER;
        case BK_BACK:
            rc = bk_level(b, b->run_level + 1);
            if (rc > 0) {
                bk_run_free(b);
                gv_free(b->pools);
                b->pools = NULL;
            }
            return rc < 0 ? -1 : rc == 0 ? BK_LEAD : BK_DUPS;
        default:
            return b->phase + 1;
    }
}

/** @brief Give one unit to @p l; returns a fetch code. */
static int bk_claim(GV_HNSWBulkLane *l) {
    GV_HNSWBulk *b = l->b;
    pthread_mutex_lock(&b->mu);
    int rc = b->failed ? GV_BULK_FAILED : b->next < b->units ? GV_BULK_WORK : b->phase == BK_END ? GV_BULK_DONE : GV_BULK_WAIT;
    if (rc == GV_BULK_WORK) {
        l->unit = b->next++;
        l->phase = b->phase;
        l->busy = 1;
        l->ready = 0;
        l->n = l->got = 0;
    }
    pthread_mutex_unlock(&b->mu);
    return rc;
}

/** @brief Report the lane's unit done; the last one of a phase starts the next. */
static void bk_finish(GV_HNSWBulkLane *l) {
    GV_HNSWBulk *b = l->b;
    l->busy = 0;
    pthread_mutex_lock(&b->mu);
    int last = ++b->done == b->units && !b->failed;
    pthread_mutex_unlock(&b->mu);
    if (!last) return;
    for (int again = 1; again;) {
        int phase = bk_advance(b);
        pthread_mutex_lock(&b->mu);
        if (phase < 0) b->failed = 1;
        else b->phase = phase;
        b->next = b->done = 0;
        b->units = phase < 0 ? 0 : bk_units(b, phase);
        again = phase >= 0 && phase != BK_END && b->units == 0;
        pthread_mutex_unlock(&b->mu);
    }
}

/** @brief Size the lane for its unit and list the unit's points; returns 0 or -1. */
static int bk_begin(GV_HNSWBulkLane *l) {
    GV_HNSWBulk *b = l->b;
    if (l->phase == BK_ASSIGN) {
        l->from = l->unit * BK_ROWS;
        l->n = b->n - l->from < BK_ROWS ? b->n - l->from : BK_ROWS;
    } else {
        l->from = b->cluster[l->unit];
        l->n = b->cluster[l->unit + 1] - l->from;
        l->seed = 0x9e3779b9u ^ (uint32_t)((l->unit + 1) * 0x01000193u);
    }
    if (bk_lane_room(l, l->n) != 0) return -1;
    for (size_t i = 0; i < l->n; ++i)
        l->ids[i] = l->phase == BK_ASSIGN || !b->cluster_of ? (uint32_t)(l->from + i) : b->cluster_of[l->from + i];
    return l->phase == BK_CLUSTER ? bk_coder_fit(b, &l->coder, l->ids, l->n) : 0;
}

/** @brief Fill point @p i's list to three quarters with its nearest candidates @p cand: by inner product a few long vectors cover all others. */
static void bk_fill(const GV_HNSWBulk *b, size_t i, const size_t *cand) {
    const BkPool *p = bk_pool(b, i);
    const float *ds = (const float *)(p + 1);
    uint16_t order[256];
    for (size_t j = 0; j < p->n; ++j) {
        size_t at = j;
        for (; at > 0 && ds[order[at - 1]] > ds[j]; --at) order[at] = order[at - 1];
        order[at] = (uint16_t)j;
    }
    for (size_t j = 0; j < p->n; ++j)
        gv_hnsw_fill_link(b->ix, b->node[b->set[i]], cand[order[j]], b->run_level, gv_hnsw_max_nb(b->ix, b->run_level) / 4);
}

/** @brief Offer the hubs nearest to member @p self after its @p n pool candidates, so links to other clusters can win; returns the new length. */
static size_t bk_bridges(const GV_HNSWBulk *b, size_t self, uint32_t *cand, float *ds, size_t n) {
    const float *rows[BK_HUBS_MAX];
    float dist[BK_HUBS_MAX], best[BK_BRIDGES];
    uint32_t hub[BK_BRIDGES];
    size_t got = 0, pool = n;
    if (b->hubs == 0) return n;
    if (b->space) {
        int32_t dots[GV_BULK_TILE_A * (BK_HUBS_MAX + 4)];
        const uint8_t *own = b->codes + self * b->stride, *ask[GV_BULK_TILE_A] = {own, own, own};
        float less = b->metric == GV_DISTANCE_DOT_PRODUCT ? 2.0f : 0.0f;
        b->dots(ask, b->hub_codes, (b->hubs + 3) / 4 * 4, b->stride, dots);
        for (size_t h = 0; h < b->hubs; ++h)
            dist[h] = (b->base[self] + b->hub_base[h] - less - 2.0f * b->space->step2 * (float)dots[h]) * b->len[self] * b->len[b->hub[h]];
    } else {
        for (size_t h = 0; h < b->hubs; ++h) rows[h] = bk_vec(b, b->hub[h]);
        gv_distance_gather(bk_vec(b, self), rows, b->hubs, b->dim, b->metric, dist);
    }
    for (size_t h = 0; h < b->hubs; ++h) {
        float d = dist[h];
        if (b->hub[h] == self || (got == BK_BRIDGES && !(d < best[got - 1]))) continue;
        size_t at = got < BK_BRIDGES ? got++ : got - 1;
        for (; at > 0 && best[at - 1] > d; --at) {
            best[at] = best[at - 1];
            hub[at] = hub[at - 1];
        }
        best[at] = d;
        hub[at] = b->hub[h];
    }
    for (size_t i = 0; i < got; ++i) {
        size_t j = 0;
        while (j < pool && cand[j] != hub[i]) ++j;
        if (j < pool) continue;
        ds[n] = best[i];
        cand[n++] = hub[i];
    }
    return n;
}

#define BK_SIFT_MAX 48u
#define BK_SIFT_SLACK 0.9f
#ifdef BK_PROF
static float kslack=BK_SIFT_SLACK; static size_t kmax=BK_SIFT_MAX; static unsigned long long ksum,kn;
__attribute__((constructor)) static void kinit(void){if(getenv("BKR"))kslack=(float)atof(getenv("BKR"));if(getenv("BKC"))kmax=(size_t)atoi(getenv("BKC"));}
__attribute__((destructor)) static void kfin(void){fprintf(stderr,"sifted avg %.1f\n",kn?(double)ksum/(double)kn:0);}
#undef BK_SIFT_MAX
#undef BK_SIFT_SLACK
#define BK_SIFT_MAX kmax
#define BK_SIFT_SLACK kslack
#endif

/** @brief Drop from the @p n candidates @p cand at distances @p ds those clearly nearer to a nearer one by their codes; returns how many stay. */
static size_t bk_sift(GV_HNSWBulkLane *l, uint32_t *cand, const float *ds, size_t n) {
    const GV_HNSWBulk *b = l->b;
    const float twice = 2.0f * b->space->step2;
    int32_t dots[GV_BULK_TILE_A * (256 + 8)];
    uint16_t order[256 + BK_BRIDGES];
    uint32_t stay[256 + BK_BRIDGES];
    size_t kept = 0;
    for (size_t j = 0; j < n; ++j) {
        size_t at = j;
        for (; at > 0 && ds[order[at - 1]] > ds[j]; --at) order[at] = order[at - 1];
        order[at] = (uint16_t)j;
        for (size_t i = 0; i < b->stride; i += 64) __builtin_prefetch(b->codes + (size_t)cand[j] * b->stride + i);
    }
    for (size_t i = 0; i < n && kept < BK_SIFT_MAX; i += GV_BULK_TILE_A) {
        size_t m = n - i < GV_BULK_TILE_A ? n - i : GV_BULK_TILE_A, rows = (kept + GV_BULK_TILE_A + 3) / 4 * 4, was = kept;
        const uint8_t *ask[GV_BULK_TILE_A];
        size_t fresh[GV_BULK_TILE_A];
        for (size_t t = 0; t < GV_BULK_TILE_A; ++t) {
            ask[t] = b->codes + (size_t)cand[order[t < m ? i + t : i]] * b->stride;
            memcpy(l->leaf + (was + t) * b->stride, ask[t], b->stride);
        }
        b->dots(ask, l->leaf, rows, b->stride, dots);
        for (size_t t = 0; t < m; ++t) {
            size_t at = order[i + t];
            const int32_t *dot = dots + t * rows;
            float own = b->base[cand[at]], most = BK_SIFT_SLACK * ds[at];
            int covered = 0;
            for (size_t j = 0; j < was; ++j) covered |= own + l->leaf_base[j] - twice * (float)dot[j] < most;
            for (size_t j = was; j < kept; ++j) covered |= own + l->leaf_base[j] - twice * (float)dot[was + fresh[j - was]] < most;
            if (covered) continue;
            fresh[kept - was] = t;
            l->leaf_base[kept] = own;
            stay[kept++] = cand[at];
        }
        for (size_t j = was; j < kept; ++j)
            if (fresh[j - was] != j - was) memcpy(l->leaf + j * b->stride, ask[fresh[j - was]], b->stride);
    }
    memcpy(cand, stay, kept * sizeof(*cand));
    return kept;
}

/** @brief Choose the links of 32 members from their pools and from bridges to other clusters. */
static void bk_pick(GV_HNSWBulkLane *l, size_t unit) {
    GV_HNSWBulk *b = l->b;
    uint32_t cand[256 + BK_BRIDGES];
    float ds[256 + BK_BRIDGES];
    size_t node[256 + BK_BRIDGES];
    size_t to = (unit + 1) * 32 < b->n ? (unit + 1) * 32 : b->n;
    for (size_t i = unit * 32; i < to; ++i) {
        const BkPool *p = bk_pool(b, i);
        const float *pd = (const float *)(p + 1);
        memcpy(cand, pd + b->slots, p->n * sizeof(*cand));
        memcpy(ds, pd, p->n * sizeof(*ds));
        T0(t0);
        size_t n = bk_bridges(b, b->set[i], cand, ds, p->n);
        TA(24, t0);T0(t1);
        if (b->space && b->metric != GV_DISTANCE_DOT_PRODUCT) n = bk_sift(l, cand, ds, n);
        TA(26, t1);T0(t2);
#ifdef BK_PROF
        ksum+=n;kn++;
#endif
        for (size_t j = 0; j < n; ++j) node[j] = b->node[cand[j]];
        gv_hnsw_offer_links(b->ix, b->node[b->set[i]], b->run_level, node, n);
        TA(25, t2);
        if (b->metric == GV_DISTANCE_DOT_PRODUCT) bk_fill(b, i, node);
    }
}

/** @brief Link the neighbours of 64 members back to them where there is room. */
static void bk_back(GV_HNSWBulk *b, size_t unit) {
    size_t to = (unit + 1) * 64 < b->n ? (unit + 1) * 64 : b->n, level = b->run_level;
    for (size_t i = unit * 64; i < to; ++i) {
        size_t node = b->node[b->set[i]];
        const int32_t *nb = gv_hnsw_nb_begin(b->ix, node, level);
        for (size_t j = 0; j < gv_hnsw_max_nb(b->ix, level); ++j) {
            int32_t v = gv_hnsw_nb_load(&nb[j]);
            if (v < 0) break;
            gv_hnsw_fill_link(b->ix, (size_t)v, node, level, 0);
        }
    }
}

/** @brief 1 when member @p g still holds the vector of member @p kept. */
static int bk_copy(const GV_HNSWBulk *b, size_t kept, size_t g) {
    return memcmp(bk_vec(b, kept), bk_vec(b, g), b->dim * sizeof(float)) == 0;
}

/** @brief Chain 256 exact copies behind the member kept for them, each also holding that member's links; changed ones wait for a later link. */
static void bk_dups(GV_HNSWBulk *b, size_t unit) {
    size_t to = (unit + 1) * 256 < b->n_dup ? (unit + 1) * 256 : b->n_dup;
    for (size_t i = unit * 256; i < to; ++i) {
        const uint32_t *d = b->dup + 2 * i;
        if (!bk_copy(b, d[0], d[1])) continue;
        size_t kept = b->node[d[0]], node = b->node[d[1]], top = b->level[d[1]], prev = kept;
        for (size_t j = i; j > 0 && prev == kept && b->dup[2 * j - 2] == d[0]; --j)
            if (bk_copy(b, d[0], b->dup[2 * j - 1])) prev = b->node[b->dup[2 * j - 1]];
        gv_hnsw_force_link(b->ix, node, prev, 0);
        gv_hnsw_force_link(b->ix, prev, node, 0);
        for (size_t lv = 0; lv <= top; ++lv) {
            const int32_t *nb = gv_hnsw_nb_begin(b->ix, kept, lv);
            gv_hnsw_fill_link(b->ix, node, kept, lv, 1);
            for (size_t j = 0; j < gv_hnsw_max_nb(b->ix, lv); ++j) {
                int32_t v = gv_hnsw_nb_load(&nb[j]);
                if (v < 0) break;
                if ((size_t)v != node) gv_hnsw_fill_link(b->ix, node, (size_t)v, lv, 1);
            }
        }
    }
}

/** @brief 1 when @p node got no links from this job and waits for a later one. */
static int bk_left(const GV_HNSWBulk *b, size_t node) {
    return !gv_hnsw_linked(b->ix, node) && gv_hnsw_nb_load(gv_hnsw_nb_begin(b->ix, node, 0)) < 0;
}

/** @brief Queue node @p to as reached from @p by. */
static void bk_reach(GV_HNSWBulk *b, size_t to, size_t by) {
    if (to >= b->count || b->from[to] != UINT32_MAX) return;
    b->from[to] = (uint32_t)by;
    b->queue[b->reached++] = (uint32_t)to;
}

/** @brief Link reached node @p v to unreached @p node on a free slot or in place of an edge the walk did not need. */
static int bk_attach_to(GV_HNSWBulk *b, size_t v, size_t node) {
    if (v >= b->count || b->from[v] == UINT32_MAX || b->ix->nodes[v].deleted) return 0;
    const int32_t *nb = gv_hnsw_nb_begin(b->ix, v, 0);
    size_t slot = 0, mx = gv_hnsw_max_nb(b->ix, 0);
    while (slot < mx && gv_hnsw_nb_load(&nb[slot]) >= 0) ++slot;
    int32_t old = -1;
    if (slot == mx) {
        for (; slot > 0; --slot) {
            old = gv_hnsw_nb_load(&nb[slot - 1]);
            if (old >= 0 && (size_t)old < b->count && b->from[old] != (uint32_t)v) break;
        }
        if (slot-- == 0) return 0;
    }
    if (!gv_hnsw_swap_link(b->ix, v, slot, old, node)) return 0;
    bk_reach(b, node, v);
    return 1;
}

/** @brief Give unreached @p node an in-edge from a neighbour, a neighbour's neighbour or else a node reached lately. */
static int bk_attach(GV_HNSWBulk *b, size_t node) {
    const int32_t *own = gv_hnsw_nb_begin(b->ix, node, 0);
    size_t mx = gv_hnsw_max_nb(b->ix, 0);
    int32_t v, w;
    for (size_t i = 0; i < mx && (v = gv_hnsw_nb_load(&own[i])) >= 0; ++i)
        if (bk_attach_to(b, (size_t)v, node)) return 1;
    for (size_t i = 0; i < mx && (v = gv_hnsw_nb_load(&own[i])) >= 0; ++i) {
        const int32_t *nb = gv_hnsw_nb_begin(b->ix, (size_t)v, 0);
        for (size_t j = 0; j < mx && (w = gv_hnsw_nb_load(&nb[j])) >= 0; ++j)
            if ((size_t)w != node && bk_attach_to(b, (size_t)w, node)) return 1;
    }
    for (size_t i = b->reached; i > 0 && i + BK_LATELY > b->reached; --i)
        if (bk_attach_to(b, b->queue[i - 1], node)) return 1;
    return 0;
}

/** @brief Walk BK_WALK nodes further from the entry point, attaching what the walk missed; 1 when finished, -1 on failure. */
static int bk_walk(GV_HNSWBulk *b) {
    if (!b->from) {
        b->from = (uint32_t *)gv_alloc(b->count * sizeof(uint32_t));
        b->queue = (uint32_t *)gv_alloc(b->count * sizeof(uint32_t));
        if (!b->from || !b->queue) return -1;
        memset(b->from, 0xFF, b->count * sizeof(uint32_t));
        gv_hnsw_raise_entry(b->ix, b->top);
        size_t ep = gv_hnsw_ep_load(b->ix);
        bk_reach(b, ep < b->count ? ep : b->top, b->count);
    }
    for (size_t step = 0; step < BK_WALK; ++step) {
        if (b->walked < b->reached) {
            size_t node = b->queue[b->walked++];
            for (size_t lv = 0; lv <= b->ix->nodes[node].level; ++lv) {
                const int32_t *nb = gv_hnsw_nb_begin(b->ix, node, lv);
                int32_t v;
                for (size_t j = 0; j < gv_hnsw_max_nb(b->ix, lv) && (v = gv_hnsw_nb_load(&nb[j])) >= 0; ++j)
                    bk_reach(b, (size_t)v, node);
            }
            if (b->walked + 4 < b->reached)
                __builtin_prefetch(gv_hnsw_nb_begin(b->ix, b->queue[b->walked + 4], 0));
        } else if (b->lost < b->count) {
            size_t node = b->lost++;
            if (b->from[node] == UINT32_MAX && !b->ix->nodes[node].deleted && !bk_left(b, node)) b->gained |= bk_attach(b, node);
        } else if (b->gained) {
            b->gained = 0;
            b->lost = 0;
        } else {
            return 1;
        }
    }
    return 0;
}

/** @brief Do a unit that only touches the index. */
static void bk_direct(GV_HNSWBulkLane *l) {
    GV_HNSWBulk *b = l->b;
    switch (l->phase) {
        case BK_FIT: bk_sample(b); break;
        case BK_PREP: bk_prep(l, l->unit); break;
        case BK_LEAD: if (bk_leaders(b) != 0) bk_fail(b); break;
        case BK_PICK: bk_pick(l, l->unit); break;
        case BK_BACK: bk_back(b, l->unit); break;
        case BK_DUPS: bk_dups(b, l->unit); break;
        case BK_FLOOR: gv_hnsw_floor_settle(b->ix); break;
        default:
            for (size_t i = l->unit * 4096; i < (l->unit + 1) * 4096 && i < b->count; ++i) gv_hnsw_publish(b->ix, i);
            break;
    }
}

static int bkf(GV_HNSWBulkLane *l) {
    if (!l->busy) {
        int rc = bk_claim(l);
        if (rc != GV_BULK_WORK) return rc;
        if (l->phase != BK_ASSIGN && l->phase != BK_CLUSTER && l->phase != BK_REACH) {
            bk_direct(l);
            l->ready = 1;
            return GV_BULK_WORK;
        }
        if (l->phase != BK_REACH && bk_begin(l) != 0) {
            bk_fail(l->b);
            return GV_BULK_FAILED;
        }
    }
    if (l->phase == BK_REACH) {
        l->ready = bk_walk(l->b);
        if (l->ready >= 0) return GV_BULK_WORK;
        bk_fail(l->b);
        return GV_BULK_FAILED;
    }
    bk_gather(l);
    return GV_BULK_WORK;
}

static int bkcr(GV_HNSWBulkLane *l);
int gv_hnsw_bulk_fetch(GV_HNSWBulkLane *l){T0(t);int rc=bkf(l);TA(l->phase,t);return rc;}
int gv_hnsw_bulk_crunch(GV_HNSWBulkLane *l){T0(t);int ph=l->phase;(void)ph;int rc=bkcr(l);TA(ph==BK_CLUSTER?16:ph==BK_ASSIGN?17:18,t);return rc;}
static int bkcr(GV_HNSWBulkLane *l) {
    GV_HNSWBulk *b = l->b;
    if (!l->busy || !l->ready) return 0;
    if (l->phase == BK_FIT) bk_fit(b);
    if (l->phase == BK_ASSIGN) {
        BkView v = {l->rows, l->base};
        for (size_t i = 0; i < l->n; ++i) l->rows[i] = l->codes + i * b->stride;
        bk_near_reset(l, l->n, b->fan0);
        bk_ops()->cross(l, &v, l->n, b->lead_codes, &b->lead, b->leaders, b->fan0, b->lead_coder.step2, b->dots, b->stride);
        for (size_t i = 0; i < l->n * b->fan0; ++i)
            b->nearby[l->from * b->fan0 + i] = l->pair_i[i] < b->leaders ? (uint16_t)l->pair_i[i] : UINT16_MAX;
    } else if (l->phase == BK_CLUSTER) {
        uint32_t *idx = (uint32_t *)gv_alloc((l->n + 1) * sizeof(uint32_t));
        int rc = idx ? 0 : -1;
        for (size_t i = 0; i < l->n && idx; ++i) idx[i] = (uint32_t)i;
        if (idx) rc = bk_split(l, idx, l->n, b->leaders > 1 ? 1 : 0);
        gv_free(idx);
        if (rc != 0) bk_fail(b);
    }
    bk_finish(l);
    return 1;
}

/** @brief Work on a job until it ends. */
static void *bk_thread(void *arg) {
    GV_HNSWBulkLane *l = gv_hnsw_bulk_open((GV_HNSWBulk *)arg);
    int rc;
    while (l && (rc = gv_hnsw_bulk_fetch(l)) > 0) {
        if (rc == GV_BULK_WORK) (void)gv_hnsw_bulk_crunch(l);
        else usleep(50);
    }
    gv_hnsw_bulk_close(l);
    return NULL;
}

int gv_hnsw_bulk_run(GV_HNSWBulk *b, size_t threads) {
    pthread_t th[BK_THREADS_MAX];
    size_t spawned = 0;
    if (!b) return -1;
    for (size_t t = 1; t < threads && t < BK_THREADS_MAX; ++t) {
        if (pthread_create(&th[spawned], NULL, bk_thread, b) != 0) break;
        spawned++;
    }
    bk_thread(b);
    for (size_t t = 0; t < spawned; ++t) pthread_join(th[t], NULL);
    return b->phase == BK_END && !b->failed ? 0 : -1;
}
