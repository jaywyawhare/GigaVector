#include <math.h>
#include "core/memory.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <stdint.h>
#include <limits.h>
#include "core/simd_target.h"
#if GV_HAVE_TARGET_AVX2
#include <immintrin.h>
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define GV_HNSW_HAVE_NEON 1
#endif

#include "index/hnsw.h"
#include "hnsw_internal.h"
#include "core/scope.h"
#include "search/distance.h"
#include "core/config.h"   /* cpu_has_feature for runtime SIMD dispatch */
#include <pthread.h>
#include <sched.h>
#include "schema/metadata.h"
#include "schema/vector.h"
#include "specialized/binary_quant.h"
#include "storage/soa_storage.h"
#include "core/utils.h"

#define GV_HNSW_MAGIC 0x57534E48u
#define GV_HNSW_FORMAT 2u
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

static inline float hnsw_l2_scalar(const float *a, const float *b, size_t dim) {
    float sum = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

#if GV_HAVE_TARGET_AVX2
GV_TARGET_AVX2 static inline float hnsw_l2_avx2(const float *a, const float *b, size_t dim) {
    __m256 acc = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 diff = _mm256_sub_ps(va, vb);
        acc = _mm256_fmadd_ps(diff, diff, acc);
    }
    float tmp[8];
    _mm256_storeu_ps(tmp, acc);
    float sum = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
    for (; i < dim; ++i) { float d = a[i] - b[i]; sum += d * d; }
    return sum;
}

GV_TARGET_AVX2 static inline float hnsw_dot_avx2(const float *a, const float *b, size_t dim) {
    __m256 acc = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc = _mm256_fmadd_ps(va, vb, acc);
    }
    float tmp[8];
    _mm256_storeu_ps(tmp, acc);
    float sum = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
    for (; i < dim; ++i) sum += a[i] * b[i];
    return sum;
}
#endif

#ifdef GV_HNSW_HAVE_NEON
static inline float hnsw_l2_neon(const float *a, const float *b, size_t dim) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        float32x4_t diff = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        acc = vfmaq_f32(acc, diff, diff);
    }
    float sum = vaddvq_f32(acc);
    for (; i < dim; ++i) { float d = a[i] - b[i]; sum += d * d; }
    return sum;
}

static inline float hnsw_dot_neon(const float *a, const float *b, size_t dim) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float sum = vaddvq_f32(acc);
    for (; i < dim; ++i) sum += a[i] * b[i];
    return sum;
}
#endif

#if GV_HAVE_TARGET_AVX2
/** Fused a.b, |a|^2, |b|^2 for COSINE with AVX2/FMA (dim >= 8). */
GV_TARGET_AVX2 static void hnsw_cos_sums_avx2(const float *a, const float *b, size_t dim,
                                              float *out_dot, float *out_na, float *out_nb) {
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    __m256 vdot = _mm256_setzero_ps(), vna = _mm256_setzero_ps(), vnb = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        vdot = _mm256_fmadd_ps(va, vb, vdot);
        vna = _mm256_fmadd_ps(va, va, vna);
        vnb = _mm256_fmadd_ps(vb, vb, vnb);
    }
    float td[8], tna[8], tnb[8];
    _mm256_storeu_ps(td, vdot); _mm256_storeu_ps(tna, vna); _mm256_storeu_ps(tnb, vnb);
    for (int j = 0; j < 8; ++j) { dot += td[j]; na += tna[j]; nb += tnb[j]; }
    for (; i < dim; ++i) { dot += a[i]*b[i]; na += a[i]*a[i]; nb += b[i]*b[i]; }
    *out_dot = dot; *out_na = na; *out_nb = nb;
}

/** Squared L2 from x to four candidates with AVX2/FMA (dim >= 8). */
GV_TARGET_AVX2 static void hnsw_l2_batch4_avx2(const float *x,
                                               const float *y0, const float *y1,
                                               const float *y2, const float *y3,
                                               size_t dim,
                                               float *d0, float *d1, float *d2, float *d3) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 v0 = _mm256_sub_ps(vx, _mm256_loadu_ps(y0 + i));
        __m256 v1 = _mm256_sub_ps(vx, _mm256_loadu_ps(y1 + i));
        __m256 v2 = _mm256_sub_ps(vx, _mm256_loadu_ps(y2 + i));
        __m256 v3 = _mm256_sub_ps(vx, _mm256_loadu_ps(y3 + i));
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        acc1 = _mm256_fmadd_ps(v1, v1, acc1);
        acc2 = _mm256_fmadd_ps(v2, v2, acc2);
        acc3 = _mm256_fmadd_ps(v3, v3, acc3);
    }
    float t0[8], t1[8], t2[8], t3[8];
    _mm256_storeu_ps(t0, acc0); _mm256_storeu_ps(t1, acc1);
    _mm256_storeu_ps(t2, acc2); _mm256_storeu_ps(t3, acc3);
    *d0 = t0[0]+t0[1]+t0[2]+t0[3]+t0[4]+t0[5]+t0[6]+t0[7];
    *d1 = t1[0]+t1[1]+t1[2]+t1[3]+t1[4]+t1[5]+t1[6]+t1[7];
    *d2 = t2[0]+t2[1]+t2[2]+t2[3]+t2[4]+t2[5]+t2[6]+t2[7];
    *d3 = t3[0]+t3[1]+t3[2]+t3[3]+t3[4]+t3[5]+t3[6]+t3[7];
    for (; i < dim; ++i) {
        float q0 = x[i]-y0[i], q1 = x[i]-y1[i], q2 = x[i]-y2[i], q3 = x[i]-y3[i];
        *d0 += q0*q0; *d1 += q1*q1; *d2 += q2*q2; *d3 += q3*q3;
    }
}

/** Dot products of x with four candidates with AVX2/FMA (dim >= 8). */
GV_TARGET_AVX2 static void hnsw_dot_batch4_avx2(const float *x,
                                                const float *y0, const float *y1,
                                                const float *y2, const float *y3,
                                                size_t dim,
                                                float *o0, float *o1, float *o2, float *o3) {
    float p0 = 0, p1 = 0, p2 = 0, p3 = 0;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(y0 + i), a0);
        a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(y1 + i), a1);
        a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(y2 + i), a2);
        a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(y3 + i), a3);
    }
    float t0[8], t1[8], t2[8], t3[8];
    _mm256_storeu_ps(t0, a0); _mm256_storeu_ps(t1, a1);
    _mm256_storeu_ps(t2, a2); _mm256_storeu_ps(t3, a3);
    for (int j = 0; j < 8; ++j) { p0 += t0[j]; p1 += t1[j]; p2 += t2[j]; p3 += t3[j]; }
    for (; i < dim; ++i) { p0 += x[i]*y0[i]; p1 += x[i]*y1[i]; p2 += x[i]*y2[i]; p3 += x[i]*y3[i]; }
    *o0 = p0; *o1 = p1; *o2 = p2; *o3 = p3;
}

/** Dot products and norms of x and four candidates for COSINE with AVX2/FMA (dim >= 8). */
GV_TARGET_AVX2 static void hnsw_cos_batch4_avx2(const float *x,
                                                const float *y0, const float *y1,
                                                const float *y2, const float *y3,
                                                size_t dim, float out_dt[4], float *out_nx,
                                                float out_n[4]) {
    float dt0 = 0, dt1 = 0, dt2 = 0, dt3 = 0;
    float nx = 0, n0 = 0, n1 = 0, n2 = 0, n3 = 0;
    __m256 vdt0 = _mm256_setzero_ps(), vdt1 = _mm256_setzero_ps();
    __m256 vdt2 = _mm256_setzero_ps(), vdt3 = _mm256_setzero_ps();
    __m256 vnx = _mm256_setzero_ps(), vn0 = _mm256_setzero_ps();
    __m256 vn1 = _mm256_setzero_ps(), vn2 = _mm256_setzero_ps(), vn3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 w0 = _mm256_loadu_ps(y0 + i), w1 = _mm256_loadu_ps(y1 + i);
        __m256 w2 = _mm256_loadu_ps(y2 + i), w3 = _mm256_loadu_ps(y3 + i);
        vdt0 = _mm256_fmadd_ps(vx, w0, vdt0); vdt1 = _mm256_fmadd_ps(vx, w1, vdt1);
        vdt2 = _mm256_fmadd_ps(vx, w2, vdt2); vdt3 = _mm256_fmadd_ps(vx, w3, vdt3);
        vnx = _mm256_fmadd_ps(vx, vx, vnx);
        vn0 = _mm256_fmadd_ps(w0, w0, vn0); vn1 = _mm256_fmadd_ps(w1, w1, vn1);
        vn2 = _mm256_fmadd_ps(w2, w2, vn2); vn3 = _mm256_fmadd_ps(w3, w3, vn3);
    }
    float a[8];
    _mm256_storeu_ps(a, vdt0); for (int j=0;j<8;++j) dt0 += a[j];
    _mm256_storeu_ps(a, vdt1); for (int j=0;j<8;++j) dt1 += a[j];
    _mm256_storeu_ps(a, vdt2); for (int j=0;j<8;++j) dt2 += a[j];
    _mm256_storeu_ps(a, vdt3); for (int j=0;j<8;++j) dt3 += a[j];
    _mm256_storeu_ps(a, vnx); for (int j=0;j<8;++j) nx += a[j];
    _mm256_storeu_ps(a, vn0); for (int j=0;j<8;++j) n0 += a[j];
    _mm256_storeu_ps(a, vn1); for (int j=0;j<8;++j) n1 += a[j];
    _mm256_storeu_ps(a, vn2); for (int j=0;j<8;++j) n2 += a[j];
    _mm256_storeu_ps(a, vn3); for (int j=0;j<8;++j) n3 += a[j];
    for (; i < dim; ++i) {
        float vx = x[i];
        dt0 += vx*y0[i]; dt1 += vx*y1[i]; dt2 += vx*y2[i]; dt3 += vx*y3[i];
        nx += vx*vx; n0 += y0[i]*y0[i]; n1 += y1[i]*y1[i]; n2 += y2[i]*y2[i]; n3 += y3[i]*y3[i];
    }
    out_dt[0] = dt0; out_dt[1] = dt1; out_dt[2] = dt2; out_dt[3] = dt3;
    *out_nx = nx;
    out_n[0] = n0; out_n[1] = n1; out_n[2] = n2; out_n[3] = n3;
}

/** L1 distances from x to four candidates with AVX2 (dim >= 8). */
GV_TARGET_AVX2 static void hnsw_l1_batch4_avx2(const float *x,
                                               const float *y0, const float *y1,
                                               const float *y2, const float *y3,
                                               size_t dim,
                                               float *o0, float *o1, float *o2, float *o3) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        a0 = _mm256_add_ps(a0, _mm256_and_ps(absmask, _mm256_sub_ps(vx, _mm256_loadu_ps(y0 + i))));
        a1 = _mm256_add_ps(a1, _mm256_and_ps(absmask, _mm256_sub_ps(vx, _mm256_loadu_ps(y1 + i))));
        a2 = _mm256_add_ps(a2, _mm256_and_ps(absmask, _mm256_sub_ps(vx, _mm256_loadu_ps(y2 + i))));
        a3 = _mm256_add_ps(a3, _mm256_and_ps(absmask, _mm256_sub_ps(vx, _mm256_loadu_ps(y3 + i))));
    }
    float t0[8], t1[8], t2[8], t3[8];
    _mm256_storeu_ps(t0, a0); _mm256_storeu_ps(t1, a1);
    _mm256_storeu_ps(t2, a2); _mm256_storeu_ps(t3, a3);
    for (int j = 0; j < 8; ++j) { s0 += t0[j]; s1 += t1[j]; s2 += t2[j]; s3 += t3[j]; }
    for (; i < dim; ++i) {
        float vx = x[i];
        s0 += fabsf(vx-y0[i]); s1 += fabsf(vx-y1[i]); s2 += fabsf(vx-y2[i]); s3 += fabsf(vx-y3[i]);
    }
    *o0 = s0; *o1 = s1; *o2 = s2; *o3 = s3;
}
#endif

/** @brief 1 when the NEON kernels are compiled in. */
static int hnsw_neon_ok(void) {
#ifdef GV_HNSW_HAVE_NEON
    return 1;
#else
    return 0;
#endif
}

/** Return 1 when the AVX2+FMA kernels may run on this CPU. */
static int hnsw_avx2_ok(void) {
#if GV_HAVE_TARGET_AVX2
    return gv_cpu_has_avx2_fma();
#else
    return 0;
#endif
}

static float hnsw_raw_distance(const float *a, const float *b, size_t dim,
                                   GV_DistanceType dtype) {
    int use_avx = hnsw_avx2_ok() && dim >= 8;
    int use_neon = hnsw_neon_ok() && dim >= 4;
    (void)use_avx;
    (void)use_neon;
    switch (dtype) {
    case GV_DISTANCE_EUCLIDEAN:
    default:
#if GV_HAVE_TARGET_AVX2
        if (use_avx) return hnsw_l2_avx2(a, b, dim);
#endif
#ifdef GV_HNSW_HAVE_NEON
        if (use_neon) return hnsw_l2_neon(a, b, dim);
#endif
        return hnsw_l2_scalar(a, b, dim);
    case GV_DISTANCE_COSINE: {
        float dot = 0.0f, na = 0.0f, nb = 0.0f;
#if GV_HAVE_TARGET_AVX2
        if (use_avx) {
            hnsw_cos_sums_avx2(a, b, dim, &dot, &na, &nb);
        } else
#endif
#ifdef GV_HNSW_HAVE_NEON
        if (use_neon) {
            float32x4_t vdot = vdupq_n_f32(0.0f), vna = vdupq_n_f32(0.0f), vnb = vdupq_n_f32(0.0f);
            size_t i = 0;
            for (; i + 4 <= dim; i += 4) {
                float32x4_t va = vld1q_f32(a + i);
                float32x4_t vb = vld1q_f32(b + i);
                vdot = vfmaq_f32(vdot, va, vb);
                vna = vfmaq_f32(vna, va, va);
                vnb = vfmaq_f32(vnb, vb, vb);
            }
            dot += vaddvq_f32(vdot); na += vaddvq_f32(vna); nb += vaddvq_f32(vnb);
            for (; i < dim; ++i) { dot += a[i]*b[i]; na += a[i]*a[i]; nb += b[i]*b[i]; }
        } else
#endif
        { for (size_t i = 0; i < dim; ++i) { dot += a[i]*b[i]; na += a[i]*a[i]; nb += b[i]*b[i]; } }
        float denom = sqrtf(na) * sqrtf(nb);
        return (denom > 0.0f) ? (1.0f - dot / denom) : 1.0f;
    }
    case GV_DISTANCE_DOT_PRODUCT:
#if GV_HAVE_TARGET_AVX2
        if (use_avx) return -hnsw_dot_avx2(a, b, dim);
#endif
#ifdef GV_HNSW_HAVE_NEON
        if (use_neon) return -hnsw_dot_neon(a, b, dim);
#endif
        { float d = 0; for (size_t i = 0; i < dim; ++i) d += a[i]*b[i]; return -d; }
    case GV_DISTANCE_MANHATTAN: {
        float sum = 0.0f;
        for (size_t i = 0; i < dim; ++i) { float d = a[i] - b[i]; sum += (d < 0) ? -d : d; }
        return sum;
    }
    case GV_DISTANCE_HAMMING:
    case GV_DISTANCE_JACCARD: {
        GV_Vector va = {.dimension = dim, .data = (float *)a, .metadata = NULL};
        GV_Vector vb = {.dimension = dim, .data = (float *)b, .metadata = NULL};
        return distance(&va, &vb, dtype);
    }
    }
}

static inline void hnsw_l2_batch4(const float *x,
                                       const float *y0, const float *y1,
                                       const float *y2, const float *y3,
                                       size_t dim,
                                       float *d0, float *d1, float *d2, float *d3) {
#if GV_HAVE_TARGET_AVX2
    if (hnsw_avx2_ok() && dim >= 8) {
        hnsw_l2_batch4_avx2(x, y0, y1, y2, y3, dim, d0, d1, d2, d3);
        return;
    }
#endif
#ifdef GV_HNSW_HAVE_NEON
    if (hnsw_neon_ok() && dim >= 4) {
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
        size_t i = 0;
        for (; i + 4 <= dim; i += 4) {
            float32x4_t vx = vld1q_f32(x + i);
            float32x4_t v0 = vsubq_f32(vx, vld1q_f32(y0 + i));
            float32x4_t v1 = vsubq_f32(vx, vld1q_f32(y1 + i));
            float32x4_t v2 = vsubq_f32(vx, vld1q_f32(y2 + i));
            float32x4_t v3 = vsubq_f32(vx, vld1q_f32(y3 + i));
            acc0 = vfmaq_f32(acc0, v0, v0); acc1 = vfmaq_f32(acc1, v1, v1);
            acc2 = vfmaq_f32(acc2, v2, v2); acc3 = vfmaq_f32(acc3, v3, v3);
        }
        *d0 = vaddvq_f32(acc0); *d1 = vaddvq_f32(acc1);
        *d2 = vaddvq_f32(acc2); *d3 = vaddvq_f32(acc3);
        for (; i < dim; ++i) {
            float q0 = x[i]-y0[i], q1 = x[i]-y1[i], q2 = x[i]-y2[i], q3 = x[i]-y3[i];
            *d0 += q0*q0; *d1 += q1*q1; *d2 += q2*q2; *d3 += q3*q3;
        }
        return;
    }
#endif
    *d0 = *d1 = *d2 = *d3 = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        float q0 = x[i]-y0[i], q1 = x[i]-y1[i], q2 = x[i]-y2[i], q3 = x[i]-y3[i];
        *d0 += q0*q0; *d1 += q1*q1; *d2 += q2*q2; *d3 += q3*q3;
    }
}

/* Compute new_vec's distance to four candidate vectors at once, for any
 * metric, returning values identical to four hnsw_raw_distance() calls. Only
 * EUCLIDEAN was batched before; COSINE/DOT_PRODUCT (the common embedding
 * metrics) now get the same 4-wide AVX2 treatment, and MANHATTAN falls back to
 * scalar per-lane. Callers MUST flush at exactly 4 for every metric - the old
 * code only reset its 4-slot accumulator for EUCLIDEAN, so a 5th candidate
 * overflowed the stack buffer on any other metric. */
static inline void hnsw_dist_batch4(const float *x,
                                    const float *y0, const float *y1,
                                    const float *y2, const float *y3,
                                    size_t dim, GV_DistanceType dtype,
                                    float *d0, float *d1, float *d2, float *d3) {
    switch (dtype) {
    case GV_DISTANCE_HAMMING:
    case GV_DISTANCE_JACCARD:
        *d0 = hnsw_raw_distance(x, y0, dim, dtype);
        *d1 = hnsw_raw_distance(x, y1, dim, dtype);
        *d2 = hnsw_raw_distance(x, y2, dim, dtype);
        *d3 = hnsw_raw_distance(x, y3, dim, dtype);
        return;
    case GV_DISTANCE_EUCLIDEAN:
    default:
        hnsw_l2_batch4(x, y0, y1, y2, y3, dim, d0, d1, d2, d3);
        return;
    case GV_DISTANCE_DOT_PRODUCT: {
        float p0 = 0, p1 = 0, p2 = 0, p3 = 0;
#if GV_HAVE_TARGET_AVX2
        if (hnsw_avx2_ok() && dim >= 8) {
            hnsw_dot_batch4_avx2(x, y0, y1, y2, y3, dim, &p0, &p1, &p2, &p3);
        } else
#endif
#ifdef GV_HNSW_HAVE_NEON
        if (hnsw_neon_ok() && dim >= 4) {
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            size_t i = 0;
            for (; i + 4 <= dim; i += 4) {
                float32x4_t vx = vld1q_f32(x + i);
                a0 = vfmaq_f32(a0, vx, vld1q_f32(y0 + i));
                a1 = vfmaq_f32(a1, vx, vld1q_f32(y1 + i));
                a2 = vfmaq_f32(a2, vx, vld1q_f32(y2 + i));
                a3 = vfmaq_f32(a3, vx, vld1q_f32(y3 + i));
            }
            p0 += vaddvq_f32(a0); p1 += vaddvq_f32(a1); p2 += vaddvq_f32(a2); p3 += vaddvq_f32(a3);
            for (; i < dim; ++i) { p0 += x[i]*y0[i]; p1 += x[i]*y1[i]; p2 += x[i]*y2[i]; p3 += x[i]*y3[i]; }
        } else
#endif
        { for (size_t i = 0; i < dim; ++i) { p0 += x[i]*y0[i]; p1 += x[i]*y1[i]; p2 += x[i]*y2[i]; p3 += x[i]*y3[i]; } }
        *d0 = -p0; *d1 = -p1; *d2 = -p2; *d3 = -p3;
        return;
    }
    case GV_DISTANCE_COSINE: {
        float dt0 = 0, dt1 = 0, dt2 = 0, dt3 = 0;
        float nx = 0, n0 = 0, n1 = 0, n2 = 0, n3 = 0;
#if GV_HAVE_TARGET_AVX2
        if (hnsw_avx2_ok() && dim >= 8) {
            float dt[4], nn[4];
            hnsw_cos_batch4_avx2(x, y0, y1, y2, y3, dim, dt, &nx, nn);
            dt0 = dt[0]; dt1 = dt[1]; dt2 = dt[2]; dt3 = dt[3];
            n0 = nn[0]; n1 = nn[1]; n2 = nn[2]; n3 = nn[3];
        } else
#endif
#ifdef GV_HNSW_HAVE_NEON
        if (hnsw_neon_ok() && dim >= 4) {
            float32x4_t vdt0 = vdupq_n_f32(0.0f), vdt1 = vdupq_n_f32(0.0f);
            float32x4_t vdt2 = vdupq_n_f32(0.0f), vdt3 = vdupq_n_f32(0.0f);
            float32x4_t vnx = vdupq_n_f32(0.0f), vn0 = vdupq_n_f32(0.0f);
            float32x4_t vn1 = vdupq_n_f32(0.0f), vn2 = vdupq_n_f32(0.0f), vn3 = vdupq_n_f32(0.0f);
            size_t i = 0;
            for (; i + 4 <= dim; i += 4) {
                float32x4_t vx = vld1q_f32(x + i);
                float32x4_t w0 = vld1q_f32(y0 + i), w1 = vld1q_f32(y1 + i);
                float32x4_t w2 = vld1q_f32(y2 + i), w3 = vld1q_f32(y3 + i);
                vdt0 = vfmaq_f32(vdt0, vx, w0); vdt1 = vfmaq_f32(vdt1, vx, w1);
                vdt2 = vfmaq_f32(vdt2, vx, w2); vdt3 = vfmaq_f32(vdt3, vx, w3);
                vnx = vfmaq_f32(vnx, vx, vx);
                vn0 = vfmaq_f32(vn0, w0, w0); vn1 = vfmaq_f32(vn1, w1, w1);
                vn2 = vfmaq_f32(vn2, w2, w2); vn3 = vfmaq_f32(vn3, w3, w3);
            }
            dt0 += vaddvq_f32(vdt0); dt1 += vaddvq_f32(vdt1);
            dt2 += vaddvq_f32(vdt2); dt3 += vaddvq_f32(vdt3);
            nx += vaddvq_f32(vnx);
            n0 += vaddvq_f32(vn0); n1 += vaddvq_f32(vn1);
            n2 += vaddvq_f32(vn2); n3 += vaddvq_f32(vn3);
            for (; i < dim; ++i) {
                float vx = x[i];
                dt0 += vx*y0[i]; dt1 += vx*y1[i]; dt2 += vx*y2[i]; dt3 += vx*y3[i];
                nx += vx*vx; n0 += y0[i]*y0[i]; n1 += y1[i]*y1[i]; n2 += y2[i]*y2[i]; n3 += y3[i]*y3[i];
            }
        } else
#endif
        {
            for (size_t i = 0; i < dim; ++i) {
                float vx = x[i];
                dt0 += vx*y0[i]; dt1 += vx*y1[i]; dt2 += vx*y2[i]; dt3 += vx*y3[i];
                nx += vx*vx; n0 += y0[i]*y0[i]; n1 += y1[i]*y1[i]; n2 += y2[i]*y2[i]; n3 += y3[i]*y3[i];
            }
        }
        float snx = sqrtf(nx);
        float e0 = snx * sqrtf(n0), e1 = snx * sqrtf(n1);
        float e2 = snx * sqrtf(n2), e3 = snx * sqrtf(n3);
        *d0 = (e0 > 0.0f) ? (1.0f - dt0/e0) : 1.0f;
        *d1 = (e1 > 0.0f) ? (1.0f - dt1/e1) : 1.0f;
        *d2 = (e2 > 0.0f) ? (1.0f - dt2/e2) : 1.0f;
        *d3 = (e3 > 0.0f) ? (1.0f - dt3/e3) : 1.0f;
        return;
    }
    case GV_DISTANCE_MANHATTAN: {
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#if GV_HAVE_TARGET_AVX2
        if (hnsw_avx2_ok() && dim >= 8) {
            hnsw_l1_batch4_avx2(x, y0, y1, y2, y3, dim, &s0, &s1, &s2, &s3);
        } else
#endif
#ifdef GV_HNSW_HAVE_NEON
        if (hnsw_neon_ok() && dim >= 4) {
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            size_t i = 0;
            for (; i + 4 <= dim; i += 4) {
                float32x4_t vx = vld1q_f32(x + i);
                a0 = vaddq_f32(a0, vabsq_f32(vsubq_f32(vx, vld1q_f32(y0 + i))));
                a1 = vaddq_f32(a1, vabsq_f32(vsubq_f32(vx, vld1q_f32(y1 + i))));
                a2 = vaddq_f32(a2, vabsq_f32(vsubq_f32(vx, vld1q_f32(y2 + i))));
                a3 = vaddq_f32(a3, vabsq_f32(vsubq_f32(vx, vld1q_f32(y3 + i))));
            }
            s0 += vaddvq_f32(a0); s1 += vaddvq_f32(a1); s2 += vaddvq_f32(a2); s3 += vaddvq_f32(a3);
            for (; i < dim; ++i) {
                float vx = x[i];
                s0 += fabsf(vx-y0[i]); s1 += fabsf(vx-y1[i]); s2 += fabsf(vx-y2[i]); s3 += fabsf(vx-y3[i]);
            }
        } else
#endif
        {
            for (size_t i = 0; i < dim; ++i) {
                float vx = x[i];
                s0 += fabsf(vx-y0[i]); s1 += fabsf(vx-y1[i]); s2 += fabsf(vx-y2[i]); s3 += fabsf(vx-y3[i]);
            }
        }
        *d0 = s0; *d1 = s1; *d2 = s2; *d3 = s3;
        return;
    }
    }
}

static inline void prefetch_L2(const void *addr) {
#if GV_HAVE_TARGET_AVX2
    _mm_prefetch((const char *)addr, _MM_HINT_T1);
#else
    (void)addr;
#endif
}

#define HVEC(ix, node) ((ix)->nodes[(node)].vec)

static void hnsw_scratch_free(GV_HNSWScratch *s) {
    gv_free(s->visited);
    gv_free(s->cand);
    gv_free(s->res);
    gv_free(s->aux);
    memset(s, 0, sizeof(*s));
}

/** Grow @p s to track @p nodes visited ids and hold @p ef results; returns 0 or -1. */
static int hnsw_scratch_reserve(GV_HNSWScratch *s, size_t nodes, size_t ef) {
    if (nodes > s->vcap) {
        size_t nc = nodes + (nodes >> 2) + 16;
        uint32_t *nv = (uint32_t *)gv_realloc(s->visited, nc * sizeof(uint32_t));
        if (!nv) return -1;
        memset(nv + s->vcap, 0, (nc - s->vcap) * sizeof(uint32_t));
        s->visited = nv;
        s->vcap = nc;
    }
    if (ef + 1 > s->res_cap) {
        GV_HNSWPair *nr = (GV_HNSWPair *)gv_realloc(s->res, (ef + 1) * sizeof(GV_HNSWPair));
        if (!nr) return -1;
        s->res = nr;
        s->res_cap = ef + 1;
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
        memset(s->visited, 0, s->vcap * sizeof(uint32_t));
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
} HQuery;

static inline float hq_dist(const HQuery *hq, size_t node) {
    const GV_HNSWIndex *ix = hq->index;
    if (hq->qbin) {
        const GV_BinaryVector *bv = ix->nodes[node].binary_vector;
        return bv ? (float)binary_hamming_distance_fast(hq->qbin, bv) : (float)ix->dimension;
    }
    return hnsw_raw_distance(hq->q, HVEC(ix, node), ix->dimension, hq->dt);
}

/** Distances from the query to @p m nodes, four at a time on the float path. */
static void hq_dist_many(const HQuery *hq, const size_t *ids, size_t m, float *out) {
    const GV_HNSWIndex *ix = hq->index;
    size_t j = 0;
    if (!hq->qbin) {
        for (; j + 4 <= m; j += 4) {
            hnsw_dist_batch4(hq->q, HVEC(ix, ids[j]), HVEC(ix, ids[j + 1]),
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
        float cd = hnsw_raw_distance(q, HVEC(ix, cur), ix->dimension, dt);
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
                float d = hnsw_raw_distance(q, HVEC(ix, (size_t)nb), ix->dimension, dt);
                if (d < cd) { cd = d; cur = (size_t)nb; improved = 1; }
            }
        }
    }
    return cur;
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
            if ((size_t)nb >= ix->count || ix->nodes[nb].level < lc) continue;
            if (s->visited[nb] == s->epoch) continue;
            s->visited[nb] = s->epoch;
            prefetch_L2(HVEC(ix, (size_t)nb));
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

/** HNSW diversity heuristic over ascending @p cands, back-filled with the closest pruned ones. */
static size_t hnsw_select(const GV_HNSWIndex *ix, const GV_HNSWPair *cands, size_t n,
                          size_t max_sel, size_t self, size_t *sel) {
    size_t sn = 0;
    size_t limit = n < 3 * max_sel ? n : 3 * max_sel;
    for (size_t ci = 0; ci < limit && sn < max_sel; ++ci) {
        size_t cn = cands[ci].id;
        if (cn == self || ix->nodes[cn].deleted) continue;
        const float *cd = HVEC(ix, cn);
        int keep = 1;
        for (size_t si = 0; si < sn; ++si) {
            if (sel[si] == cn ||
                hnsw_raw_distance(cd, HVEC(ix, sel[si]), ix->dimension, ix->distance_type) < cands[ci].d) {
                keep = 0;
                break;
            }
        }
        if (keep) sel[sn++] = cn;
    }
    for (size_t ci = 0; ci < limit && sn < max_sel; ++ci) {
        size_t cn = cands[ci].id;
        if (cn == self || ix->nodes[cn].deleted) continue;
        int dup = 0;
        for (size_t si = 0; si < sn; ++si) {
            if (sel[si] == cn) { dup = 1; break; }
        }
        if (!dup) sel[sn++] = cn;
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
    return &ix->link_mu[node & (GV_HNSW_LOCK_STRIPES - 1u)];
}

/** add_link under @p from's stripe mutex. */
static void add_link_locked(GV_HNSWIndex *ix, size_t from, size_t to, size_t level) {
    pthread_mutex_t *mu = hnsw_stripe(ix, from);
    pthread_mutex_lock(mu);
    add_link(ix, from, to, level);
    pthread_mutex_unlock(mu);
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
    size_t cur = (ep_level > level) ? hnsw_greedy(ix, nv, ix->distance_type, ep, level) : ep;
    size_t top = level < ep_level ? level : ep_level;
    size_t sel[2 * GV_HNSW_MAX_M];

    GV_HNSWPair *seeds = s->aux;
    seeds[0].id = cur;
    seeds[0].d = hnsw_raw_distance(nv, HVEC(ix, cur), ix->dimension, ix->distance_type);
    size_t nseeds = 1;
    for (size_t lc = top + 1; lc-- > 0; ) {
        size_t rn = 0;
        if (hnsw_search_layer(&hq, s, lc, seeds, nseeds, efc, &rn) != 0) return -1;
        if (rn == 0) continue;
        memcpy(seeds, s->res, rn * sizeof(GV_HNSWPair));
        nseeds = rn;
        qsort(seeds, nseeds, sizeof(GV_HNSWPair), pair_cmp);
        size_t max_n = max_nb_at_level(ix, lc);
        size_t sn = hnsw_select(ix, seeds, nseeds, max_n, node, sel);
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

void *gv_hnsw_create(size_t dimension, const GV_HNSWConfig *config, GV_SoAStorage *soa_storage) {
    if (dimension == 0 || dimension > SIZE_MAX / sizeof(float)) return NULL;

    GV_HNSWIndex *index = (GV_HNSWIndex *)gv_calloc(1, sizeof(GV_HNSWIndex));
    if (!index) return NULL;

    index->dimension = dimension;
    index->M = (config && config->M > 0) ? config->M : 16;
    if (index->M > GV_HNSW_MAX_M) index->M = GV_HNSW_MAX_M;
    index->efConstruction = (config && config->efConstruction > 0) ? config->efConstruction : 200;
    if (index->efConstruction > GV_HNSW_MAX_EF) index->efConstruction = GV_HNSW_MAX_EF;
    index->efSearch = (config && config->efSearch > 0) ? config->efSearch : 50;
    if (index->efSearch > GV_HNSW_MAX_EF) index->efSearch = GV_HNSW_MAX_EF;
    index->maxLevel = (config && config->maxLevel > 0) ? config->maxLevel : 16;
    if (index->maxLevel > GV_HNSW_MAX_LEVEL) index->maxLevel = GV_HNSW_MAX_LEVEL;
    index->use_binary_quant = (config && config->use_binary_quant) ? 1 : 0;
    index->quant_rerank = (config && config->quant_rerank > 0) ? config->quant_rerank : 0;
    index->use_acorn = (config && config->use_acorn) ? 1 : 0;
    index->acorn_hops = (config && config->acorn_hops > 0 && config->acorn_hops <= 2) ? config->acorn_hops : 1;
    index->distance_type = config ? config->distance_type : GV_DISTANCE_EUCLIDEAN;
    if ((unsigned)index->distance_type > (unsigned)GV_DISTANCE_JACCARD) index->distance_type = GV_DISTANCE_EUCLIDEAN;
    index->rand_seed = (uint32_t)(uintptr_t)index ^ 0xdeadbeefu;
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

    index->link_mu = (pthread_mutex_t *)gv_alloc(GV_HNSW_LOCK_STRIPES * sizeof(pthread_mutex_t));
    if (!index->link_mu) {
        gv_free(index->neighbors); gv_free(index->offsets);
        gv_free(index->cum_nb_per_level); gv_free(index->nodes); gv_free(index);
        return NULL;
    }
    for (size_t i = 0; i < GV_HNSW_LOCK_STRIPES; ++i) pthread_mutex_init(&index->link_mu[i], NULL);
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

/** Initialise node @p node_idx for storage row @p vi at @p level (no links yet). */
static int hnsw_init_node(GV_HNSWIndex *index, size_t node_idx, size_t vi, size_t level) {
    index->nodes[node_idx].vector_index = vi;
    index->nodes[node_idx].vec = soa_storage_get_data(index->soa_storage, vi);
    index->nodes[node_idx].binary_vector = NULL;
    index->nodes[node_idx].level = level;
    index->nodes[node_idx].deleted = 0;
    if (index->nodes[node_idx].vec == NULL) return -1;
    if (index->use_binary_quant) {
        index->nodes[node_idx].binary_vector = binary_quantize(index->nodes[node_idx].vec, index->dimension);
        if (!index->nodes[node_idx].binary_vector) return -1;
    }
    if (hnsw_map_vec(index, vi, node_idx) != 0 || alloc_node_neighbors(index, node_idx, level) != 0) {
        if (index->nodes[node_idx].binary_vector) binary_vector_destroy(index->nodes[node_idx].binary_vector);
        index->nodes[node_idx].binary_vector = NULL;
        return -1;
    }
    return 0;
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
    }
    index->count = node_idx + 1;
    *out_node = node_idx;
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
    if (hnsw_link_node(index, node, 0) == 0) return 0;
    index->nodes[node].deleted = 1;
    index->nodes[node].link_state = GV_HNSW_LINKED;
    __atomic_sub_fetch(&index->n_unlinked, 1, __ATOMIC_RELAXED);
    __atomic_sub_fetch(&index->n_link_failed, 1, __ATOMIC_RELAXED);
    soa_storage_mark_deleted(index->soa_storage, vector_index);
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
    return rc;
}

int gv_hnsw_link_pending(void *index_ptr) {
    if (!index_ptr) return -1;
    return hnsw_link_all((GV_HNSWIndex *)index_ptr, 1);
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
    float d = hnsw_raw_distance(b->hq->q, HVEC(ix, node), ix->dimension, b->hq->dt);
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
                         int copy_metadata, GV_SearchResult *results) {
    if (!index || !query || !results) return -1;
    if ((unsigned)distance_type > (unsigned)GV_DISTANCE_JACCARD) return -1;
    if (k == 0) return 0;
    memset(results, 0, k * sizeof(GV_SearchResult));
    size_t entry = gv_hnsw_ep_load(index);
    if (index->count == 0 || entry == SIZE_MAX) return 0;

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
                 .fkey = filter_key, .fval = filter_value, .exclude = SIZE_MAX};
    GV_BinaryVector *qbin = NULL;
    int exact = 1;
    size_t rn = 0;

    if (allowed && gv_id_bitmap_cardinality(allowed) <= (uint64_t)ef * 2 * index->M) {
        HBrute b = {.hq = &hq, .s = s, .rn = &rn, .cap = ef};
        gv_id_bitmap_iterate(allowed, hnsw_brute_visit, &b);
    } else {
        size_t cur = hnsw_greedy(index, query, distance_type, entry, 0);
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
    }

    GV_HNSWPair *sorted = s->aux;
    memcpy(sorted, s->res, rn * sizeof(GV_HNSWPair));
    qsort(sorted, rn, sizeof(GV_HNSWPair), pair_cmp);
    if (!exact) {
        size_t rr = index->quant_rerank > k ? index->quant_rerank : k;
        if (rr > rn) rr = rn;
        for (size_t i = 0; i < rr; ++i) {
            sorted[i].d = hnsw_raw_distance(query, HVEC(index, sorted[i].id), index->dimension, distance_type);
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
        rv->metadata = copy_metadata ? metadata_copy(soa_storage_get_metadata(index->soa_storage, vi)) : NULL;
        float d = sorted[i].d;
        if (distance_type == GV_DISTANCE_EUCLIDEAN) d = sqrtf(d > 0.0f ? d : 0.0f);
        results[i].vector = rv;
        results[i].distance = d;
        results[i].id = vi;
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
                                filter_key, filter_key ? filter_value : NULL, 1, results);
}

/* Parallel bulk build - race-free "parallel search + serial link": every node
 * is pre-allocated with an empty neighbour list (so an un-linked node has no
 * in-links and is unreachable). Per batch, worker threads search the
 * already-linked subgraph READ-ONLY (each with its own scratch) to collect
 * candidate neighbours; a single thread then applies the links. */
#define GV_PB_CAND_CAP 96

typedef struct { GV_HNSWPair *c; size_t *cnt; } PCand;
typedef struct {
    GV_HNSWIndex *index;
    const size_t *levels;
    PCand *pc;
    size_t start, end, frozen_entry, nparts;
    pthread_mutex_t mu;
    pthread_cond_t go, done;
    uint64_t gen;
    size_t pending;
    int stop;
    int failed;
} PBPool;
typedef struct { PBPool *pool; GV_HNSWScratch s; size_t part; } PBWork;

/** Collect per-level candidates for node @p i against the frozen graph. */
static int pb_collect(GV_HNSWIndex *index, size_t i, size_t level, size_t ep, GV_HNSWScratch *s, PCand *c) {
    const float *nv = HVEC(index, i);
    HQuery hq = {.index = index, .q = nv, .dt = index->distance_type, .exclude = i};
    size_t ep_level = index->nodes[ep].level;
    size_t cur = (ep_level > level) ? hnsw_greedy(index, nv, index->distance_type, ep, level) : ep;
    size_t top = level < ep_level ? level : ep_level;
    for (size_t lc = 0; lc <= level; ++lc) c->cnt[lc] = 0;
    GV_HNSWPair *seeds = s->aux;
    seeds[0].id = cur;
    seeds[0].d = hnsw_raw_distance(nv, HVEC(index, cur), index->dimension, index->distance_type);
    size_t nseeds = 1;
    for (size_t lc = top + 1; lc-- > 0; ) {
        size_t rn = 0;
        if (hnsw_search_layer(&hq, s, lc, seeds, nseeds, __atomic_load_n(&index->efConstruction, __ATOMIC_RELAXED), &rn) != 0) return -1;
        if (rn == 0) continue;
        memcpy(seeds, s->res, rn * sizeof(GV_HNSWPair));
        nseeds = rn;
        qsort(seeds, nseeds, sizeof(GV_HNSWPair), pair_cmp);
        size_t n = rn < GV_PB_CAND_CAP ? rn : GV_PB_CAND_CAP;
        memcpy(c->c + lc * GV_PB_CAND_CAP, seeds, n * sizeof(GV_HNSWPair));
        c->cnt[lc] = n;
    }
    return 0;
}

/** Search candidates for this worker's slice of the current batch. */
static void pb_run_slice(PBPool *p, PBWork *w) {
    size_t bsz = p->end - p->start;
    size_t per = (bsz + p->nparts - 1) / p->nparts;
    size_t lo = p->start + w->part * per, hi = lo + per;
    if (hi > p->end) hi = p->end;
    for (size_t i = lo; i < hi; ++i) {
        if (pb_collect(p->index, i, p->levels[i], p->frozen_entry, &w->s, &p->pc[i - p->start]) != 0) {
            __atomic_store_n(&p->failed, 1, __ATOMIC_RELAXED);
            return;
        }
    }
}

/** Persistent build worker: runs one slice per published batch until stopped. */
static void *pb_worker(void *arg) {
    PBWork *w = (PBWork *)arg;
    PBPool *p = w->pool;
    uint64_t seen = 0;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (p->gen == seen && !p->stop) pthread_cond_wait(&p->go, &p->mu);
        if (p->stop) { pthread_mutex_unlock(&p->mu); break; }
        seen = p->gen;
        pthread_mutex_unlock(&p->mu);
        pb_run_slice(p, w);
        pthread_mutex_lock(&p->mu);
        if (--p->pending == 0) pthread_cond_signal(&p->done);
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

/** Serial link of node i using its precomputed per-level candidate lists. */
static void pb_link_node(GV_HNSWIndex *index, size_t i, size_t level, const PCand *c) {
    size_t sel[2 * GV_HNSW_MAX_M];
    for (size_t lc = 0; lc <= level; ++lc) {
        size_t max_n = max_nb_at_level(index, lc);
        size_t sn = hnsw_select(index, c->c + lc * GV_PB_CAND_CAP, c->cnt[lc], max_n, i, sel);
        int32_t *start = nb_begin(index, i, lc);
        for (size_t k = 0; k < sn; ++k) start[k] = (int32_t)sel[k];
        for (size_t k = 0; k < sn; ++k) add_link(index, sel[k], i, lc);
    }
}

int gv_hnsw_build_parallel(void *index_ptr, size_t num_threads) {
    GV_HNSWIndex *index = (GV_HNSWIndex *)index_ptr;
    if (!index || !index->soa_storage) return -1;
    size_t N = index->soa_storage->count;
    if (index->count != 0) return -1;  /* only builds an empty graph */
    if (N == 0) return 0;
    if (N > (size_t)INT32_MAX) return -1;
    if (num_threads == 0) num_threads = 1;

    if (gv_hnsw_reserve(index, N) != 0) return -1;
    size_t *levels = (size_t *)gv_alloc(N * sizeof(size_t));
    if (!levels) return -1;
    size_t maxlvl = 0;
    for (size_t i = 0; i < N; ++i) {
        size_t lv = calculate_level(index);
        levels[i] = lv; if (lv > maxlvl) maxlvl = lv;
        if (hnsw_init_node(index, i, i, lv) != 0) {
            index->count = i;
            gv_free(levels);
            return -1;
        }
        index->count = i + 1;
        if (soa_storage_is_deleted(index->soa_storage, i) == 1) index->nodes[i].deleted = 1;
    }
    index->entry_point = 0;

    (void)hnsw_avx2_ok();

    size_t batch_mult = 16;
    { const char *e = getenv("GV_PB_BATCH_MULT"); if (e) { long m = strtol(e, NULL, 10); if (m > 0) batch_mult = (size_t)m; } }
    size_t batch = num_threads * batch_mult; if (batch < 16) batch = 16;
    if (batch > N - 1) batch = N - 1;
    size_t nt = num_threads; if (nt > 64) nt = 64; if (nt > batch) nt = batch; if (nt == 0) nt = 1;

    int rc = 0;
    PBPool pool = { .index = index, .levels = levels };
    PBWork wk[64];
    pthread_t th[64];
    size_t spawned = 0, scratch_ok = 0;
    size_t cand_stride = (maxlvl + 1) * GV_PB_CAND_CAP;
    GV_HNSWPair *cand_c = batch ? (GV_HNSWPair *)gv_alloc(batch * cand_stride * sizeof(GV_HNSWPair)) : NULL;
    size_t *cand_cnt = batch ? (size_t *)gv_alloc(batch * (maxlvl + 1) * sizeof(size_t)) : NULL;
    pool.pc = batch ? (PCand *)gv_alloc(batch * sizeof(PCand)) : NULL;
    if (batch && (!cand_c || !cand_cnt || !pool.pc)) rc = -1;
    for (size_t k = 0; rc == 0 && k < batch; ++k) {
        pool.pc[k].c = cand_c + k * cand_stride;
        pool.pc[k].cnt = cand_cnt + k * (maxlvl + 1);
    }
    while (rc == 0 && scratch_ok < nt) {
        memset(&wk[scratch_ok], 0, sizeof(PBWork));
        wk[scratch_ok].pool = &pool;
        if (hnsw_scratch_reserve(&wk[scratch_ok].s, N, __atomic_load_n(&index->efConstruction, __ATOMIC_RELAXED)) != 0) {
            hnsw_scratch_free(&wk[scratch_ok].s);
            rc = -1;
        } else {
            scratch_ok++;
        }
    }
    if (rc == 0) {
        pthread_mutex_init(&pool.mu, NULL);
        pthread_cond_init(&pool.go, NULL);
        pthread_cond_init(&pool.done, NULL);
        for (size_t t = 1; t < nt; ++t) {
            wk[spawned + 1].part = spawned + 1;
            if (pthread_create(&th[spawned], NULL, pb_worker, &wk[spawned + 1]) != 0) break;
            spawned++;
        }
        pool.nparts = spawned + 1;
        wk[0].part = 0;
        for (size_t start = 1; start < N && rc == 0; start += batch) {
            size_t end = start + batch; if (end > N) end = N;
            pthread_mutex_lock(&pool.mu);
            pool.start = start; pool.end = end; pool.frozen_entry = index->entry_point;
            pool.pending = spawned;
            pool.gen++;
            pthread_cond_broadcast(&pool.go);
            pthread_mutex_unlock(&pool.mu);
            pb_run_slice(&pool, &wk[0]);
            pthread_mutex_lock(&pool.mu);
            while (pool.pending > 0) pthread_cond_wait(&pool.done, &pool.mu);
            pthread_mutex_unlock(&pool.mu);
            if (__atomic_load_n(&pool.failed, __ATOMIC_RELAXED)) { rc = -1; break; }
            for (size_t i = start; i < end; ++i) {
                pb_link_node(index, i, levels[i], &pool.pc[i - start]);
                if (levels[i] > index->nodes[index->entry_point].level) index->entry_point = i;
            }
        }
        pthread_mutex_lock(&pool.mu);
        pool.stop = 1;
        pthread_cond_broadcast(&pool.go);
        pthread_mutex_unlock(&pool.mu);
        for (size_t t = 0; t < spawned; ++t) pthread_join(th[t], NULL);
        pthread_cond_destroy(&pool.done);
        pthread_cond_destroy(&pool.go);
        pthread_mutex_destroy(&pool.mu);
    }
    for (size_t t = 0; t < scratch_ok; ++t) hnsw_scratch_free(&wk[t].s);
    gv_free(pool.pc);
    gv_free(cand_cnt);
    gv_free(cand_c);
    gv_free(levels);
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
        for (size_t i = 0; i < GV_HNSW_LOCK_STRIPES; ++i) pthread_mutex_destroy(&index->link_mu[i]);
        pthread_mutex_destroy(&index->ep_mu);
        gv_free(index->link_mu);
    }
    gv_free(index->node_of_vec);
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
    if (hnsw_connect(index, node_index, ep) != 0) return -1;
    uint8_t st = index->nodes[node_index].link_state;
    if (st != GV_HNSW_LINKED) {
        if (st == GV_HNSW_LINK_FAILED) __atomic_sub_fetch(&index->n_link_failed, 1, __ATOMIC_RELAXED);
        __atomic_sub_fetch(&index->n_unlinked, 1, __ATOMIC_RELAXED);
        index->nodes[node_index].link_state = GV_HNSW_LINKED;
        if (level > index->nodes[ep].level) gv_hnsw_ep_store(index, node_index);
    }
    return 0;
}

int gv_hnsw_save(const void *index_ptr, FILE *out, uint32_t version) {
    if (!index_ptr || !out) return -1;
    (void)hnsw_link_all((GV_HNSWIndex *)(uintptr_t)index_ptr, 1);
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

    for (size_t i = 0; i < index->count; ++i) {
        if (write_u32(out, (uint32_t)index->nodes[i].level) != 0) return -1;
        if (modern && write_u8(out, (uint8_t)(index->nodes[i].deleted ? 1 : 0)) != 0) return -1;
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

int gv_hnsw_load(void **index_ptr, FILE *in, size_t dimension, uint32_t version,
                 GV_SoAStorage *soa_storage) {
    if (!index_ptr || !in || dimension == 0) return -1;
    *index_ptr = NULL;

    uint32_t first = 0, M = 0, efConstruction = 0, efSearch = 0, maxLevel = 0;
    uint64_t count = 0, entry_point_idx = 0;
    int modern = 0;
    if (read_u32(in, &first) != 0) return -1;
    if (first == GV_HNSW_MAGIC) {
        uint32_t fmt = 0;
        if (read_u32(in, &fmt) != 0 || fmt != GV_HNSW_FORMAT) return -1;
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

    if (count == 0) { *index_ptr = idx; return 0; }
    if (hnsw_grow_nodes(hnsw, (size_t)count) != 0) { gv_hnsw_destroy(idx); return -1; }

    float *vd = (float *)gv_alloc(dimension * sizeof(float));
    if (!vd) { gv_hnsw_destroy(idx); return -1; }
    for (size_t i = 0; i < (size_t)count; ++i) {
        uint32_t lev = 0;
        uint8_t del = 0;
        if (read_u32(in, &lev) != 0 || lev > (uint32_t)hnsw->maxLevel) goto fail;
        if (modern && (read_u8(in, &del) != 0 || del > 1)) goto fail;
        if (read_floats(in, vd, dimension) != 0) goto fail;

        GV_Metadata *meta = NULL;
        if (version >= 2 || modern) {
            GV_Vector tmp = {.data = vd, .dimension = dimension, .metadata = NULL};
            if (read_metadata_into_vector(in, &tmp) != 0) goto fail;
            meta = tmp.metadata;
        }

        size_t vi = soa_storage_add(hnsw->soa_storage, vd, meta);
        if (vi == (size_t)-1) goto fail;
        if (hnsw_init_node(hnsw, i, vi, lev) != 0) goto fail;
        hnsw->count = i + 1;
        if (del) {
            hnsw->nodes[i].deleted = 1;
            soa_storage_mark_deleted(hnsw->soa_storage, vi);
        }
    }
    gv_free(vd);
    vd = NULL;

    for (size_t i = 0; i < (size_t)count; ++i) {
        for (size_t l = 0; l <= hnsw->nodes[i].level; ++l) {
            uint32_t nc = 0;
            if (read_u32(in, &nc) != 0) goto fail;
            size_t max_n = max_nb_at_level(hnsw, l);
            if (modern ? nc > max_n : (uint64_t)nc > count) goto fail;
            int32_t *start = nb_begin(hnsw, i, l);
            size_t w = 0;
            for (uint32_t j = 0; j < nc; ++j) {
                uint64_t ni = 0;
                if (modern) {
                    uint32_t v = 0;
                    if (read_u32(in, &v) != 0) goto fail;
                    ni = v;
                } else if (read_u64(in, &ni) != 0) {
                    goto fail;
                }
                if (ni >= count) goto fail;
                if (ni == i || w >= max_n || hnsw->nodes[ni].level < l) continue;
                start[w++] = (int32_t)ni;
            }
        }
    }

    if (entry_point_idx == UINT64_MAX) entry_point_idx = 0;
    hnsw->entry_point = (size_t)entry_point_idx;
    for (size_t i = 0; i < hnsw->count; ++i) {
        if (hnsw->nodes[i].level > hnsw->nodes[hnsw->entry_point].level) hnsw->entry_point = i;
    }
    *index_ptr = idx;
    return 0;

fail:
    gv_free(vd);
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
                                 filter_key, filter_key ? filter_value : NULL, 1, results);
    if (n <= 0) return n;
    size_t out = 0;
    while (out < (size_t)n && results[out].distance <= radius) out++;
    hnsw_free_results(results + out, (size_t)n - out);
    return (int)out;
}
