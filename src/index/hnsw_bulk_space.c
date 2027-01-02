#include <math.h>
#include <string.h>

#include "hnsw_bulk_space.h"
#include "core/memory.h"
#include "core/simd_target.h"
#include "core/utils.h"
#ifdef BK_PROF
#include <stdio.h>
#include <stdlib.h>
#endif

#define SP_LANES 8u
#define SP_ROWS GV_BULK_SPACE_RUN
#define SP_MIX (2 * SP_LANES)
#define SP_MOST 256u
#define SP_ROUNDS 2u
#define SP_NEAR 10u
#define SP_AMONG 32u
#define SP_ENOUGH 0.97f
#define SP_SPAN 1.25f

typedef float SpVec __attribute__((vector_size(32)));

#define SP_INLINE static inline __attribute__((always_inline))

/** @brief Inner products of SP_ROWS rows, @p wide apart, with the SP_MIX interleaved directions at @p w; runs of SP_MOST in @p out. */
SP_INLINE void sp_tile_body(const float *x, const float *w, size_t wide, float *out) {
    SpVec s[SP_ROWS][2] = {{{0}}};
    for (size_t j = 0; j < wide; ++j, w += SP_MIX) {
        SpVec d[2];
        memcpy(d, w, sizeof(d));
        for (size_t i = 0; i < SP_ROWS; ++i) {
            s[i][0] += d[0] * x[i * wide + j];
            s[i][1] += d[1] * x[i * wide + j];
        }
    }
    for (size_t i = 0; i < SP_ROWS; ++i) memcpy(out + i * SP_MOST, s[i], sizeof(s[i]));
}

/** @brief Inner product of @p a and @p b. */
SP_INLINE float sp_dot_body(const float *a, const float *b, size_t wide) {
    SpVec s[4] = {{0}};
    float sum = 0.0f;
    for (size_t j = 0; j < wide; j += SP_LANES) {
        SpVec x, y;
        memcpy(&x, a + j, sizeof(x));
        memcpy(&y, b + j, sizeof(y));
        s[j / SP_LANES % 4] += x * y;
    }
    for (size_t k = 0; k < SP_LANES; ++k) sum += s[0][k] + s[1][k] + s[2][k] + s[3][k];
    return sum;
}

/** @brief Add @p c[i] times each of the eight rows at @p x, @p wide apart, to @p to. */
SP_INLINE void sp_mix_body(float *to, const float *x, const float *c, size_t wide) {
    for (size_t j = 0; j < wide; j += SP_LANES) {
        SpVec t, v[SP_LANES];
        memcpy(&t, to + j, sizeof(t));
        for (size_t i = 0; i < SP_LANES; ++i) {
            memcpy(&v[i], x + i * wide + j, sizeof(v[i]));
            t += v[i] * c[i];
        }
        memcpy(to + j, &t, sizeof(t));
    }
}

typedef struct {
    void (*tile)(const float *, const float *, size_t, float *);
    float (*dot)(const float *, const float *, size_t);
    void (*mix)(float *, const float *, const float *, size_t);
} SpOps;

#define SP_DEFINE(name, attr)                                                                                     \
    attr static void sp_tile_##name(const float *x, const float *w, size_t n, float *o) { sp_tile_body(x, w, n, o); }    \
    attr static float sp_dot_##name(const float *a, const float *b, size_t n) { return sp_dot_body(a, b, n); }    \
    attr static void sp_mix_##name(float *t, const float *x, const float *c, size_t n) { sp_mix_body(t, x, c, n); }      \
    static const SpOps sp_ops_##name = {sp_tile_##name, sp_dot_##name, sp_mix_##name};

SP_DEFINE(base, )
#if GV_HAVE_TARGET_AVX2
SP_DEFINE(avx2, GV_TARGET_AVX2)
#endif

/** @brief Kernels for this CPU. */
static const SpOps *sp_ops(void) {
#if GV_HAVE_TARGET_AVX2
    if (gv_cpu_has_avx2_fma()) return &sp_ops_avx2;
#endif
    return &sp_ops_base;
}

GV_BulkSpace *gv_bulk_space_new(size_t dim) {
    if (dim < GV_BULK_SPACE_MIN_DIM) return NULL;
    GV_BulkSpace *sp = (GV_BulkSpace *)gv_calloc(1, sizeof(*sp));
    if (!sp) return NULL;
    sp->dim = dim;
    sp->wide = (dim + SP_LANES - 1) / SP_LANES * SP_LANES;
    sp->sample = (float *)gv_calloc(GV_BULK_SPACE_SAMPLE * sp->wide, sizeof(float));
    sp->mean = (float *)gv_calloc(sp->wide, sizeof(float));
    sp->lo = (float *)gv_alloc(SP_MOST * sizeof(float));
    if (sp->sample && sp->mean && sp->lo) return sp;
    gv_bulk_space_free(sp);
    return NULL;
}

void gv_bulk_space_free(GV_BulkSpace *sp) {
    if (!sp) return;
    gv_free(sp->sample);
    gv_free(sp->mean);
    gv_free(sp->basis);
    gv_free(sp->lo);
    gv_free(sp);
}

void gv_bulk_space_add(GV_BulkSpace *sp, const float *x, float scale) {
    if (sp->rows == GV_BULK_SPACE_SAMPLE) return;
    float *to = sp->sample + sp->rows++ * sp->wide;
    for (size_t j = 0; j < sp->dim; ++j) to[j] = x[j] * scale;
}

/** @brief Make the @p k rows of @p wide at @p q orthonormal, in order; rows that depend on earlier ones become zero. */
static void sp_orthonormal(const SpOps *ops, float *q, size_t k, size_t wide) {
    for (size_t i = 0; i < k; ++i) {
        float *v = q + i * wide, was = ops->dot(v, v, wide), len = was;
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t p = 0; p < i; ++p) {
                const float *u = q + p * wide;
                float d = ops->dot(u, v, wide);
                for (size_t j = 0; j < wide; ++j) v[j] -= d * u[j];
            }
        }
        len = ops->dot(v, v, wide);
        float s = len > 1e-8f * was && len > 0.0f ? 1.0f / sqrtf(len) : 0.0f;
        for (size_t j = 0; j < wide; ++j) v[j] *= s;
    }
}

/** @brief Interleave the @p k directions of @p wide at @p q into @p out, SP_MIX at a time. */
static void sp_pack(const float *q, size_t k, size_t wide, float *out) {
    for (size_t p = 0; p < k; p += SP_MIX)
        for (size_t j = 0; j < wide; ++j)
            for (size_t i = 0; i < SP_MIX; ++i) *out++ = q[(p + i) * wide + j];
}

/** @brief Inner products of the @p n rows at @p x, a multiple of SP_ROWS, with @p k packed directions; runs of SP_MOST in @p out. */
static void sp_project(const SpOps *ops, const float *x, size_t n, const float *basis, size_t k, size_t wide, float *out) {
    for (size_t i = 0; i < n; i += SP_ROWS)
        for (size_t p = 0; p < k; p += SP_MIX) ops->tile(x + i * wide, basis + p * wide, wide, out + i * SP_MOST + p);
}

/** @brief Fill @p q with @p n values around zero. */
static void sp_noise(float *q, size_t n, uint32_t seed) {
    for (size_t i = 0; i < n; ++i) {
        q[i] = 0.0f;
        for (int t = 0; t < 4; ++t) q[i] += (float)gv_xorshift32(&seed) * (1.0f / 4294967296.0f) - 0.5f;
    }
}

/** @brief Insert @p d into the ascending list of @p n at @p best, dropping its last. */
static void sp_keep(float *best, uint32_t *ids, size_t n, float d, uint32_t id) {
    if (!(d < best[n - 1])) return;
    size_t at = n - 1;
    for (; at > 0 && best[at - 1] > d; --at) {
        best[at] = best[at - 1];
        ids[at] = ids[at - 1];
    }
    best[at] = d;
    ids[at] = id;
}

/** @brief Share of the check rows' nearest sample rows that the first @p k projections @p p rank among their nearest few. */
static float sp_quality(const GV_BulkSpace *sp, const SpOps *ops, const float *p, const float *len, size_t k, const uint32_t *truth) {
    size_t hits = 0;
    for (size_t a = 0; a < GV_BULK_SPACE_ASKS; ++a) {
        float best[SP_AMONG];
        uint32_t ids[SP_AMONG];
        for (size_t i = 0; i < SP_AMONG; ++i) best[i] = INFINITY;
        for (size_t i = GV_BULK_SPACE_ASKS; i < sp->rows; ++i)
            sp_keep(best, ids, SP_AMONG, len[i] - 2.0f * ops->dot(p + a * SP_MOST, p + i * SP_MOST, k), (uint32_t)i);
        for (size_t i = 0; i < SP_NEAR; ++i)
            for (size_t j = 0; j < SP_AMONG; ++j) hits += best[j] < INFINITY && ids[j] == truth[a * SP_NEAR + i];
    }
    return (float)hits / (float)(GV_BULK_SPACE_ASKS * SP_NEAR);
}

/** @brief The SP_NEAR nearest other sample rows of each check row. */
static void sp_truth(const GV_BulkSpace *sp, const SpOps *ops, const float *len, uint32_t *truth) {
    for (size_t a = 0; a < GV_BULK_SPACE_ASKS; ++a) {
        float best[SP_NEAR];
        for (size_t i = 0; i < SP_NEAR; ++i) {
            best[i] = INFINITY;
            truth[a * SP_NEAR + i] = UINT32_MAX;
        }
        for (size_t i = GV_BULK_SPACE_ASKS; i < sp->rows; ++i)
            sp_keep(best, truth + a * SP_NEAR, SP_NEAR,
                    len[i] - 2.0f * ops->dot(sp->sample + a * sp->wide, sp->sample + i * sp->wide, sp->wide), (uint32_t)i);
    }
}

/** @brief Turn the @p k directions at @p q into as many random mixes, so that each holds a like share of the spread. */
static int sp_spin(const SpOps *ops, float *q, size_t k, size_t wide) {
    float *r = (float *)gv_alloc(k * k * sizeof(float)), *out = (float *)gv_calloc(k * wide, sizeof(float));
    if (r && out) {
        sp_noise(r, k * k, 0x510e527fu);
        sp_orthonormal(ops, r, k, k);
        for (size_t p = 0; p < k; ++p)
            for (size_t i = 0; i < k; i += SP_LANES) ops->mix(out + p * wide, q + i * wide, r + p * k + i, wide);
        memcpy(q, out, k * wide * sizeof(float));
    }
    int rc = r && out ? 0 : -1;
    gv_free(r);
    gv_free(out);
    return rc;
}

/** @brief Fit the range of the codes to the sample, projected into @p ps. */
static int sp_range(GV_BulkSpace *sp, const SpOps *ops, float *ps) {
    float hi[SP_MOST], widest = 0.0f;
    for (size_t j = 0; j < sp->k; ++j) {
        sp->lo[j] = INFINITY;
        hi[j] = -INFINITY;
    }
    sp_project(ops, sp->sample, sp->rows, sp->basis, sp->k, sp->wide, ps);
    for (size_t i = 0; i < sp->rows; ++i) {
        const float *p = ps + i * SP_MOST;
        for (size_t j = 0; j < sp->k; ++j) {
            sp->lo[j] = p[j] < sp->lo[j] ? p[j] : sp->lo[j];
            hi[j] = p[j] > hi[j] ? p[j] : hi[j];
        }
    }
    for (size_t j = 0; j < sp->k; ++j) widest = hi[j] - sp->lo[j] > widest ? hi[j] - sp->lo[j] : widest;
    widest *= SP_SPAN;
    for (size_t j = 0; j < sp->k; ++j) sp->lo[j] = 0.5f * (sp->lo[j] + hi[j] - widest);
    sp->inv = 127.0f / widest;
    sp->step2 = 1.0f / (sp->inv * sp->inv);
    return widest > 0.0f && isfinite(sp->inv) && isfinite(sp->step2 * 127.0f * 127.0f * 4.0f * (float)sp->k) ? 0 : -1;
}

int gv_bulk_space_fit(GV_BulkSpace *sp) {
    const SpOps *ops = sp_ops();
    size_t n = sp->rows / SP_LANES * SP_LANES, wide = sp->wide, got = 0;
    float *s = sp->sample;
    sp->rows = n;
    if (n < GV_BULK_SPACE_SAMPLE / 2) return 0;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < wide; ++j) sp->mean[j] += s[i * wide + j];
    for (size_t j = 0; j < wide; ++j) sp->mean[j] /= (float)n;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < wide; ++j) s[i * wide + j] -= sp->mean[j];

    float *q = (float *)gv_alloc(SP_MOST * wide * sizeof(float)), *pack = (float *)gv_alloc(SP_MOST * wide * sizeof(float));
    float *p = (float *)gv_alloc(n * SP_MOST * sizeof(float)), *len = (float *)gv_alloc(n * sizeof(float));
    uint32_t *truth = (uint32_t *)gv_alloc(GV_BULK_SPACE_ASKS * SP_NEAR * sizeof(uint32_t));
    if (!q || !pack || !p || !len || !truth) goto done;
    float most = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        len[i] = ops->dot(s + i * wide, s + i * wide, wide);
        most = len[i] > most ? len[i] : most;
    }
    if (!(most > 1e-20f && most < 1e20f)) goto done;
    sp_noise(q, SP_MOST * wide, 0x9b05688cu);
    for (size_t round = 0; round < SP_ROUNDS; ++round) {
        sp_pack(q, SP_MOST, wide, pack);
        sp_project(ops, s, n, pack, SP_MOST, wide, p);
        memset(q, 0, SP_MOST * wide * sizeof(float));
        for (size_t i = GV_BULK_SPACE_ASKS; i + SP_LANES <= n; i += SP_LANES) {
            for (size_t d = 0; d < SP_MOST; ++d) {
                float c[SP_LANES];
                for (size_t t = 0; t < SP_LANES; ++t) c[t] = p[(i + t) * SP_MOST + d];
                ops->mix(q + d * wide, s + i * wide, c, wide);
            }
        }
        sp_orthonormal(ops, q, SP_MOST, wide);
    }
    sp_pack(q, SP_MOST, wide, pack);
    sp_project(ops, s, n, pack, SP_MOST, wide, p);
    sp_truth(sp, ops, len, truth);
    for (size_t k = 64; k <= SP_MOST && k <= sp->dim / 2 && !got; k += 64) {
        float share = sp_quality(sp, ops, p, len, k, truth);
#ifdef BK_PROF
        printf("space k=%zu share=%.4f\n", k, share);
#endif
        if (share >= SP_ENOUGH) got = k;
    }
#ifdef BK_PROF
    if (getenv("BKK")) got = (size_t)atoi(getenv("BKK"));
#endif
    if (got && sp_spin(ops, q, got, wide) == 0 && (sp->basis = (float *)gv_alloc(got * wide * sizeof(float))) != NULL) {
        sp->k = got;
        sp_pack(q, got, wide, sp->basis);
        if (sp_range(sp, ops, p) != 0) sp->k = 0;
    }
done:
    gv_free(q);
    gv_free(pack);
    gv_free(p);
    gv_free(len);
    gv_free(truth);
    gv_free(sp->sample);
    sp->sample = NULL;
    return sp->k > 0;
}

void gv_bulk_space_row(const GV_BulkSpace *sp, const float *x, float scale, float *room, size_t at) {
    float *to = room + at * sp->wide;
    for (size_t j = 0; j < sp->dim; ++j) to[j] = x[j] * scale - sp->mean[j];
    memset(to + sp->dim, 0, (sp->wide - sp->dim) * sizeof(float));
}

void gv_bulk_space_encode(const GV_BulkSpace *sp, const float *room, size_t n, uint8_t *codes, float *base) {
    const SpOps *ops = sp_ops();
    float ps[SP_ROWS * SP_MOST];
    sp_project(ops, room, SP_ROWS, sp->basis, sp->k, sp->wide, ps);
    for (size_t i = 0; i < n; ++i) {
        const float *p = ps + i * SP_MOST, *x = room + i * sp->wide;
        uint8_t *code = codes + i * sp->k;
        uint32_t sum = 0;
        for (size_t j = 0; j < sp->k; ++j) {
            float v = (p[j] - sp->lo[j]) * sp->inv + 0.5f;
            v = v > 0.0f ? v : 0.0f;
            v = v < 127.0f ? v : 127.0f;
            code[j] = (uint8_t)(int)v;
        }
        for (size_t j = 0; j < sp->k; ++j) sum += (uint32_t)code[j] * code[j];
        float lost = ops->dot(x, x, sp->wide) - ops->dot(p, p, sp->k);
        base[i] = sp->step2 * (float)sum + (lost > 0.0f ? lost : 0.0f);
    }
}
