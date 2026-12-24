#include <math.h>
#include <string.h>

#include "search/distance.h"
#include "core/config.h"
#include "core/simd_target.h"

#if GV_HAVE_TARGET_AVX2
#include <immintrin.h>
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define GV_HAVE_NEON 1
#endif

#if GV_HAVE_TARGET_AVX2
/** Horizontal sum of an 8-lane vector. */
GV_TARGET_AVX2 static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_extractf128_ps(v, 0);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
#endif

#if GV_HAVE_TARGET_SSE42
/** Horizontal sum of a 4-lane vector. */
GV_TARGET_SSE42 static inline float hsum128_ps(__m128 v) {
    v = _mm_hadd_ps(v, v);
    v = _mm_hadd_ps(v, v);
    return _mm_cvtss_f32(v);
}
#endif

#ifdef GV_HAVE_NEON
/** Dot product of two float arrays using NEON with two accumulators. */
static float vector_dot_neon(const float *a, const float *b, size_t dimension) {
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8 <= dimension; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(&a[i]), vld1q_f32(&b[i]));
        acc1 = vfmaq_f32(acc1, vld1q_f32(&a[i + 4]), vld1q_f32(&b[i + 4]));
    }
    for (; i + 4 <= dimension; i += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(&a[i]), vld1q_f32(&b[i]));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < dimension; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

/** Squared L2 distance of two float arrays using NEON with two accumulators. */
static float l2sq_neon(const float *a, const float *b, size_t dimension) {
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8 <= dimension; i += 8) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(&a[i]), vld1q_f32(&b[i]));
        float32x4_t d1 = vsubq_f32(vld1q_f32(&a[i + 4]), vld1q_f32(&b[i + 4]));
        acc0 = vfmaq_f32(acc0, d0, d0);
        acc1 = vfmaq_f32(acc1, d1, d1);
    }
    for (; i + 4 <= dimension; i += 4) {
        float32x4_t diff = vsubq_f32(vld1q_f32(&a[i]), vld1q_f32(&b[i]));
        acc0 = vfmaq_f32(acc0, diff, diff);
    }
    float sum_sq_diff = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < dimension; ++i) {
        float diff = a[i] - b[i];
        sum_sq_diff += diff * diff;
    }
    return sum_sq_diff;
}

/** Manhattan distance of two float arrays using NEON. */
static float distance_manhattan_neon(const float *a, const float *b, size_t dimension) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= dimension; i += 4) {
        float32x4_t diff = vsubq_f32(vld1q_f32(&a[i]), vld1q_f32(&b[i]));
        acc = vaddq_f32(acc, vabsq_f32(diff));
    }
    float sum = vaddvq_f32(acc);
    for (; i < dimension; ++i) {
        float diff = a[i] - b[i];
        sum += (diff < 0.0f) ? -diff : diff;
    }
    return sum;
}

/** Fused single pass computing a.b, |a|^2 and |b|^2 with NEON. */
static void dot_norms_neon(const float *a, const float *b, size_t dimension,
                           float *out_dot, float *out_na, float *out_nb) {
    float32x4_t vdot = vdupq_n_f32(0.0f), vna = vdupq_n_f32(0.0f), vnb = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= dimension; i += 4) {
        float32x4_t x = vld1q_f32(&a[i]);
        float32x4_t y = vld1q_f32(&b[i]);
        vdot = vfmaq_f32(vdot, x, y);
        vna  = vfmaq_f32(vna, x, x);
        vnb  = vfmaq_f32(vnb, y, y);
    }
    float dot = vaddvq_f32(vdot), na = vaddvq_f32(vna), nb = vaddvq_f32(vnb);
    for (; i < dimension; i++) {
        float x = a[i], y = b[i];
        dot += x * y; na += x * x; nb += y * y;
    }
    *out_dot = dot; *out_na = na; *out_nb = nb;
}
#endif /* GV_HAVE_NEON */

#if GV_HAVE_TARGET_AVX512
/** Dot product of two float arrays using AVX-512 with two accumulators. */
GV_TARGET_AVX512 static float vector_dot_avx512(const float *a, const float *b, size_t dimension) {
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= dimension; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(&a[i]), _mm512_loadu_ps(&b[i]), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(&a[i + 16]), _mm512_loadu_ps(&b[i + 16]), acc1);
    }
    for (; i + 16 <= dimension; i += 16) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(&a[i]), _mm512_loadu_ps(&b[i]), acc0);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < dimension; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

/** Squared L2 distance of two float arrays using AVX-512 with two accumulators. */
GV_TARGET_AVX512 static float l2sq_avx512(const float *a, const float *b, size_t dimension) {
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= dimension; i += 32) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(&a[i]), _mm512_loadu_ps(&b[i]));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(&a[i + 16]), _mm512_loadu_ps(&b[i + 16]));
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);
        acc1 = _mm512_fmadd_ps(d1, d1, acc1);
    }
    for (; i + 16 <= dimension; i += 16) {
        __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(&a[i]), _mm512_loadu_ps(&b[i]));
        acc0 = _mm512_fmadd_ps(diff, diff, acc0);
    }
    float sum_sq_diff = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < dimension; ++i) {
        float diff = a[i] - b[i];
        sum_sq_diff += diff * diff;
    }
    return sum_sq_diff;
}
#endif

#if GV_HAVE_TARGET_AVX2
/** Dot product of two float arrays using AVX2/FMA with four accumulators. */
GV_TARGET_AVX2 static float vector_dot_avx2(const float *a, const float *b, size_t dimension) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= dimension; i += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i]), _mm256_loadu_ps(&b[i]), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i + 8]), _mm256_loadu_ps(&b[i + 8]), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i + 16]), _mm256_loadu_ps(&b[i + 16]), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i + 24]), _mm256_loadu_ps(&b[i + 24]), acc3);
    }
    for (; i + 8 <= dimension; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i]), _mm256_loadu_ps(&b[i]), acc0);
    }
    float sum = hsum256_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
    for (; i < dimension; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

/** Squared L2 distance of two float arrays using AVX2/FMA with four accumulators. */
GV_TARGET_AVX2 static float l2sq_avx2(const float *a, const float *b, size_t dimension) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= dimension; i += 32) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(&a[i]), _mm256_loadu_ps(&b[i]));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(&a[i + 8]), _mm256_loadu_ps(&b[i + 8]));
        __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(&a[i + 16]), _mm256_loadu_ps(&b[i + 16]));
        __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(&a[i + 24]), _mm256_loadu_ps(&b[i + 24]));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
        acc2 = _mm256_fmadd_ps(d2, d2, acc2);
        acc3 = _mm256_fmadd_ps(d3, d3, acc3);
    }
    for (; i + 8 <= dimension; i += 8) {
        __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(&a[i]), _mm256_loadu_ps(&b[i]));
        acc0 = _mm256_fmadd_ps(diff, diff, acc0);
    }
    float sum_sq_diff = hsum256_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
    for (; i < dimension; ++i) {
        float diff = a[i] - b[i];
        sum_sq_diff += diff * diff;
    }
    return sum_sq_diff;
}

/** Fused single pass computing a.b, |a|^2 and |b|^2 with AVX2/FMA. */
GV_TARGET_AVX2 static void dot_norms_avx2(const float *a, const float *b, size_t dimension,
                                          float *out_dot, float *out_na, float *out_nb) {
    __m256 vdot = _mm256_setzero_ps(), vna = _mm256_setzero_ps(), vnb = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= dimension; i += 8) {
        __m256 x = _mm256_loadu_ps(&a[i]);
        __m256 y = _mm256_loadu_ps(&b[i]);
        vdot = _mm256_fmadd_ps(x, y, vdot);
        vna  = _mm256_fmadd_ps(x, x, vna);
        vnb  = _mm256_fmadd_ps(y, y, vnb);
    }
    float dot = hsum256_ps(vdot), na = hsum256_ps(vna), nb = hsum256_ps(vnb);
    for (; i < dimension; i++) {
        float x = a[i], y = b[i];
        dot += x * y; na += x * x; nb += y * y;
    }
    *out_dot = dot; *out_na = na; *out_nb = nb;
}
#endif

#if GV_HAVE_TARGET_SSE42
/** Dot product of two float arrays using SSE with two accumulators. */
GV_TARGET_SSE42 static float vector_dot_sse(const float *a, const float *b, size_t dimension) {
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= dimension; i += 8) {
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(&a[i]), _mm_loadu_ps(&b[i])));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_loadu_ps(&a[i + 4]), _mm_loadu_ps(&b[i + 4])));
    }
    for (; i + 4 <= dimension; i += 4) {
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(&a[i]), _mm_loadu_ps(&b[i])));
    }
    float sum = hsum128_ps(_mm_add_ps(acc0, acc1));
    for (; i < dimension; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

/** Squared L2 distance of two float arrays using SSE with two accumulators. */
GV_TARGET_SSE42 static float l2sq_sse(const float *a, const float *b, size_t dimension) {
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= dimension; i += 8) {
        __m128 d0 = _mm_sub_ps(_mm_loadu_ps(&a[i]), _mm_loadu_ps(&b[i]));
        __m128 d1 = _mm_sub_ps(_mm_loadu_ps(&a[i + 4]), _mm_loadu_ps(&b[i + 4]));
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(d0, d0));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(d1, d1));
    }
    for (; i + 4 <= dimension; i += 4) {
        __m128 diff = _mm_sub_ps(_mm_loadu_ps(&a[i]), _mm_loadu_ps(&b[i]));
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(diff, diff));
    }
    float sum_sq_diff = hsum128_ps(_mm_add_ps(acc0, acc1));
    for (; i < dimension; ++i) {
        float diff = a[i] - b[i];
        sum_sq_diff += diff * diff;
    }
    return sum_sq_diff;
}
#endif

/** Scalar dot product of two float arrays. */
static float vector_dot_scalar(const float *a, const float *b, size_t dimension) {
    float sum = 0.0f;
    for (size_t i = 0; i < dimension; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

/** Scalar fused pass computing a.b, |a|^2 and |b|^2. */
static void dot_norms_scalar(const float *a, const float *b, size_t dimension,
                             float *out_dot, float *out_na, float *out_nb) {
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    for (size_t i = 0; i < dimension; i++) {
        float x = a[i], y = b[i];
        dot += x * y; na += x * x; nb += y * y;
    }
    *out_dot = dot; *out_na = na; *out_nb = nb;
}

/** @brief Dot product of two @p dim float arrays on the widest available kernel. */
static float dot_raw(const float *a, const float *b, size_t dim) {
    unsigned feats = gv_cpu_features();
    (void)feats;
#if GV_HAVE_TARGET_AVX512
    if ((feats & GV_CPU_FEATURE_AVX512F) && dim >= 32) {
        return vector_dot_avx512(a, b, dim);
    }
#endif
#if GV_HAVE_TARGET_AVX2
    if ((feats & GV_CPU_FEATURE_AVX2) && (feats & GV_CPU_FEATURE_FMA) && dim >= 16) {
        return vector_dot_avx2(a, b, dim);
    }
#endif
#if GV_HAVE_TARGET_SSE42
    if ((feats & GV_CPU_FEATURE_SSE4_2) && dim >= 8) {
        return vector_dot_sse(a, b, dim);
    }
#endif
#ifdef GV_HAVE_NEON
    if ((feats & GV_CPU_FEATURE_NEON) && dim >= 4) {
        return vector_dot_neon(a, b, dim);
    }
#endif
    return vector_dot_scalar(a, b, dim);
}

/** Compute a.b, |a|^2 and |b|^2 in one fused pass on the widest available kernel. */
void gv_dot_norms(const float *a, const float *b, size_t dim,
                  float *dot, float *na, float *nb) {
    unsigned feats = gv_cpu_features();
    (void)feats;
#if GV_HAVE_TARGET_AVX2
    if ((feats & GV_CPU_FEATURE_AVX2) && (feats & GV_CPU_FEATURE_FMA) && dim >= 8) {
        dot_norms_avx2(a, b, dim, dot, na, nb);
        return;
    }
#endif
#ifdef GV_HAVE_NEON
    if ((feats & GV_CPU_FEATURE_NEON) && dim >= 4) {
        dot_norms_neon(a, b, dim, dot, na, nb);
        return;
    }
#endif
    dot_norms_scalar(a, b, dim, dot, na, nb);
}

/** Cosine distance from precomputed a.b, |a|^2 and |b|^2; 1 when either norm is zero. */
static float cosine_from_sums(float dot, float na, float nb) {
    if (na == 0.0f || nb == 0.0f) return 1.0f;
    return 1.0f - dot / (sqrtf(na) * sqrtf(nb));
}

/** Scalar squared L2 distance of two float arrays. */
static float l2sq_scalar(const float *a, const float *b, size_t dimension) {
    float sum_sq_diff = 0.0f;
    for (size_t i = 0; i < dimension; ++i) {
        float diff = a[i] - b[i];
        sum_sq_diff += diff * diff;
    }
    return sum_sq_diff;
}

/**
 * @brief Validate a dense vector pair for a distance computation: both non-NULL
 *        with data, and equal non-zero dimension.
 */
static inline int dist_args_ok(const GV_Vector *a, const GV_Vector *b) {
    return a != NULL && b != NULL && a->data != NULL && b->data != NULL &&
           a->dimension == b->dimension && a->dimension != 0;
}

/** @brief Squared L2 distance of two @p dim float arrays on the widest available kernel. */
GV_L2sqKernel gv_l2sq_kernel(size_t dim) {
    unsigned feats = gv_cpu_features();
    (void)feats;
    (void)dim;
#if GV_HAVE_TARGET_AVX512
    if ((feats & GV_CPU_FEATURE_AVX512F) && dim >= 16) return l2sq_avx512;
#endif
#if GV_HAVE_TARGET_AVX2
    if ((feats & GV_CPU_FEATURE_AVX2) && (feats & GV_CPU_FEATURE_FMA) && dim >= 8) return l2sq_avx2;
#endif
#if GV_HAVE_TARGET_SSE42
    if ((feats & GV_CPU_FEATURE_SSE4_2) && dim >= 4) return l2sq_sse;
#endif
#ifdef GV_HAVE_NEON
    if ((feats & GV_CPU_FEATURE_NEON) && dim >= 4) return l2sq_neon;
#endif
    return l2sq_scalar;
}

/** @brief Squared L2 distance of two @p dim float arrays on the widest available kernel. */
float gv_l2sq_raw(const float *a, const float *b, size_t dim) {
    return gv_l2sq_kernel(dim)(a, b, dim);
}

/** @brief Euclidean distance of two vectors, NAN on invalid arguments. */
float distance_euclidean(const GV_Vector *a, const GV_Vector *b) {
    if (!dist_args_ok(a, b)) return NAN;
    return sqrtf(gv_l2sq_raw(a->data, b->data, a->dimension));
}

float distance_cosine(const GV_Vector *a, const GV_Vector *b) {
    if (!dist_args_ok(a, b)) return NAN;

    float dot, na, nb;
    gv_dot_norms(a->data, b->data, a->dimension, &dot, &na, &nb);
    return cosine_from_sums(dot, na, nb);
}

#if GV_HAVE_TARGET_AVX2
GV_TARGET_AVX2 static float distance_manhattan_avx2(const float *a, const float *b, size_t dimension) {
    __m256 sum_vec = _mm256_setzero_ps();
    __m256 sign_mask = _mm256_set1_ps(-0.0f);
    size_t i = 0;
    
    for (; i + 8 <= dimension; i += 8) {
        __m256 va = _mm256_loadu_ps(&a[i]);
        __m256 vb = _mm256_loadu_ps(&b[i]);
        __m256 diff = _mm256_sub_ps(va, vb);
        __m256 abs_diff = _mm256_andnot_ps(sign_mask, diff);
        sum_vec = _mm256_add_ps(sum_vec, abs_diff);
    }
    
    float sum = 0.0f;
    __m128 sum_low = _mm256_extractf128_ps(sum_vec, 0);
    __m128 sum_high = _mm256_extractf128_ps(sum_vec, 1);
    __m128 sum_128 = _mm_add_ps(sum_low, sum_high);
    sum_128 = _mm_hadd_ps(sum_128, sum_128);
    sum_128 = _mm_hadd_ps(sum_128, sum_128);
    sum = _mm_cvtss_f32(sum_128);
    
    for (; i < dimension; ++i) {
        float diff = a[i] - b[i];
        sum += (diff < 0.0f) ? -diff : diff;
    }
    
    return sum;
}
#endif

#if GV_HAVE_TARGET_SSE42
GV_TARGET_SSE42 static float distance_manhattan_sse(const float *a, const float *b, size_t dimension) {
    __m128 sum_vec = _mm_setzero_ps();
    __m128 sign_mask = _mm_set1_ps(-0.0f);
    size_t i = 0;
    
    for (; i + 4 <= dimension; i += 4) {
        __m128 va = _mm_loadu_ps(&a[i]);
        __m128 vb = _mm_loadu_ps(&b[i]);
        __m128 diff = _mm_sub_ps(va, vb);
        __m128 abs_diff = _mm_andnot_ps(sign_mask, diff);
        sum_vec = _mm_add_ps(sum_vec, abs_diff);
    }
    
    float sum = 0.0f;
    sum_vec = _mm_hadd_ps(sum_vec, sum_vec);
    sum_vec = _mm_hadd_ps(sum_vec, sum_vec);
    sum = _mm_cvtss_f32(sum_vec);
    
    for (; i < dimension; ++i) {
        float diff = a[i] - b[i];
        sum += (diff < 0.0f) ? -diff : diff;
    }
    
    return sum;
}
#endif

static float distance_manhattan_scalar(const float *a, const float *b, size_t dimension) {
    float sum = 0.0f;
    for (size_t i = 0; i < dimension; ++i) {
        float diff = a[i] - b[i];
        sum += (diff < 0.0f) ? -diff : diff;
    }
    return sum;
}

float distance_manhattan(const GV_Vector *a, const GV_Vector *b) {
    if (!dist_args_ok(a, b)) return NAN;

    unsigned feats = gv_cpu_features();
    (void)feats;
#if GV_HAVE_TARGET_AVX2
    if ((feats & GV_CPU_FEATURE_AVX2) && (feats & GV_CPU_FEATURE_FMA)) {
        return distance_manhattan_avx2(a->data, b->data, a->dimension);
    }
#endif
#if GV_HAVE_TARGET_SSE42
    if (feats & GV_CPU_FEATURE_SSE4_2) {
        return distance_manhattan_sse(a->data, b->data, a->dimension);
    }
#endif
#ifdef GV_HAVE_NEON
    if ((feats & GV_CPU_FEATURE_NEON) && a->dimension >= 4) {
        return distance_manhattan_neon(a->data, b->data, a->dimension);
    }
#endif
    return distance_manhattan_scalar(a->data, b->data, a->dimension);
}

float distance_dot_product(const GV_Vector *a, const GV_Vector *b) {
    if (!dist_args_ok(a, b)) return NAN;

    return -dot_raw(a->data, b->data, a->dimension);
}

#if GV_HAVE_TARGET_AVX2
GV_TARGET_AVX2 static float distance_hamming_avx2(const float *a, const float *b, size_t dimension) {
    const __m256 zero = _mm256_setzero_ps();
    int diff = 0;
    size_t i = 0;
    for (; i + 8 <= dimension; i += 8) {
        int ma = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(&a[i]), zero, _CMP_GT_OQ));
        int mb = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(&b[i]), zero, _CMP_GT_OQ));
        diff += __builtin_popcount((unsigned)(ma ^ mb));
    }
    for (; i < dimension; i++)
        diff += ((a[i] > 0.0f) ? 1 : 0) ^ ((b[i] > 0.0f) ? 1 : 0);
    return (float)diff;
}
#endif

/** @brief Branchless scalar Hamming distance over the sign bits of two float arrays. */
static float hamming_scalar(const float *a, const float *b, size_t dimension) {
    int diff = 0;
    for (size_t i = 0; i < dimension; i++) {
        diff += ((a[i] > 0.0f) ? 1 : 0) ^ ((b[i] > 0.0f) ? 1 : 0);
    }
    return (float)diff;
}

/** @brief Hamming distance of two vectors, NAN on invalid arguments. */
float distance_hamming(const GV_Vector *a, const GV_Vector *b) {
    if (!dist_args_ok(a, b)) return NAN;

#if GV_HAVE_TARGET_AVX2
    unsigned feats = gv_cpu_features();
    if ((feats & GV_CPU_FEATURE_AVX2) && (feats & GV_CPU_FEATURE_FMA)) {
        return distance_hamming_avx2(a->data, b->data, a->dimension);
    }
#endif
    return hamming_scalar(a->data, b->data, a->dimension);
}

/** @brief Tanimoto distance from a.b, |a|^2 and |b|^2; 0 when both vectors are zero. */
static float jaccard_from_sums(float dot, float na, float nb) {
    float denom = na + nb - dot;
    if (denom <= 0.0f) return 0.0f;
    float t = dot / denom;
    if (t > 1.0f) t = 1.0f; else if (t < 0.0f) t = 0.0f;
    return 1.0f - t;
}

/** @brief Jaccard/Tanimoto distance of two vectors, NAN on invalid arguments. */
float distance_jaccard(const GV_Vector *a, const GV_Vector *b) {
    if (!dist_args_ok(a, b)) return NAN;

    float dot, na, nb;
    gv_dot_norms(a->data, b->data, a->dimension, &dot, &na, &nb);
    return jaccard_from_sums(dot, na, nb);
}

float distance(const GV_Vector *a, const GV_Vector *b, GV_DistanceType type) {
    if (a == NULL || b == NULL) {
        return NAN;
    }

    switch (type) {
        case GV_DISTANCE_EUCLIDEAN:
            return distance_euclidean(a, b);
        case GV_DISTANCE_COSINE:
            return distance_cosine(a, b);
        case GV_DISTANCE_DOT_PRODUCT:
            return distance_dot_product(a, b);
        case GV_DISTANCE_MANHATTAN:
            return distance_manhattan(a, b);
        case GV_DISTANCE_HAMMING:
            return distance_hamming(a, b);
        case GV_DISTANCE_JACCARD:
            return distance_jaccard(a, b);
        default:
            return NAN;
    }
}

float distance_scalar(const GV_Vector *a, const GV_Vector *b, GV_DistanceType type) {
    if (!dist_args_ok(a, b)) return NAN;

    switch (type) {
        case GV_DISTANCE_EUCLIDEAN:
            return sqrtf(l2sq_scalar(a->data, b->data, a->dimension));
        case GV_DISTANCE_MANHATTAN:
            return distance_manhattan_scalar(a->data, b->data, a->dimension);
        case GV_DISTANCE_DOT_PRODUCT:
            return -vector_dot_scalar(a->data, b->data, a->dimension);
        case GV_DISTANCE_COSINE: {
            float dot, na, nb;
            dot_norms_scalar(a->data, b->data, a->dimension, &dot, &na, &nb);
            return cosine_from_sums(dot, na, nb);
        }
        case GV_DISTANCE_HAMMING:
            return hamming_scalar(a->data, b->data, a->dimension);
        case GV_DISTANCE_JACCARD: {
            float dot, na, nb;
            dot_norms_scalar(a->data, b->data, a->dimension, &dot, &na, &nb);
            return jaccard_from_sums(dot, na, nb);
        }
        default:
            return NAN;
    }
}

/** @brief Raw-array distance for the batch fallbacks; squared L2 when @p squared and EUCLIDEAN. */
static float raw_one(const float *q, const float *v, size_t dim, GV_DistanceType type, int squared) {
    if (squared && type == GV_DISTANCE_EUCLIDEAN) return gv_l2sq_raw(q, v, dim);
    return gv_distance_raw(q, v, dim, type);
}

/** @brief Four ::distance calls for a metric or CPU without a batched kernel. */
static void dist_batch4_fallback(const float *q,
                                 const float *v0, const float *v1,
                                 const float *v2, const float *v3,
                                 size_t dim, GV_DistanceType type, int squared,
                                 float *d0, float *d1, float *d2, float *d3) {
    *d0 = raw_one(q, v0, dim, type, squared);
    *d1 = raw_one(q, v1, dim, type, squared);
    *d2 = raw_one(q, v2, dim, type, squared);
    *d3 = raw_one(q, v3, dim, type, squared);
}

#if GV_HAVE_TARGET_AVX2 || defined(GV_HAVE_NEON)
/**
 * @brief Fold the [i, dim) scalar remainder of the four candidates into the
 *        sums the SIMD body accumulated; COSINE also folds the query and
 *        candidate norms. Shared by the AVX2 and NEON batch bodies.
 */
static void batch4_scalar_tail(const float *q,
                               const float *v0, const float *v1,
                               const float *v2, const float *v3,
                               size_t i, size_t dim, GV_DistanceType type,
                               float *s0, float *s1, float *s2, float *s3,
                               float *q2, float *c0, float *c1, float *c2, float *c3) {
    for (; i < dim; ++i) {
        float x = q[i], y0 = v0[i], y1 = v1[i], y2 = v2[i], y3 = v3[i];
        if (type == GV_DISTANCE_EUCLIDEAN) {
            *s0 += (x-y0)*(x-y0); *s1 += (x-y1)*(x-y1); *s2 += (x-y2)*(x-y2); *s3 += (x-y3)*(x-y3);
        } else if (type == GV_DISTANCE_MANHATTAN) {
            *s0 += fabsf(x-y0); *s1 += fabsf(x-y1); *s2 += fabsf(x-y2); *s3 += fabsf(x-y3);
        } else {
            *s0 += x*y0; *s1 += x*y1; *s2 += x*y2; *s3 += x*y3;
            if (type == GV_DISTANCE_COSINE) {
                *q2 += x*x; *c0 += y0*y0; *c1 += y1*y1; *c2 += y2*y2; *c3 += y3*y3;
            }
        }
    }
}

/**
 * @brief Convert the four accumulated sums (plus norms for COSINE) into the
 *        final per-candidate distances. Shared by the AVX2 and NEON batch bodies.
 */
static void batch4_finalize(GV_DistanceType type, int squared,
                            float s0, float s1, float s2, float s3,
                            float q2, float c0, float c1, float c2, float c3,
                            float *d0, float *d1, float *d2, float *d3) {
    switch (type) {
    case GV_DISTANCE_MANHATTAN:
        *d0 = s0; *d1 = s1; *d2 = s2; *d3 = s3;
        return;
    case GV_DISTANCE_DOT_PRODUCT:
        *d0 = -s0; *d1 = -s1; *d2 = -s2; *d3 = -s3;
        return;
    case GV_DISTANCE_COSINE: {
        float nqn = sqrtf(q2);
        float e0 = nqn * sqrtf(c0), e1 = nqn * sqrtf(c1);
        float e2 = nqn * sqrtf(c2), e3 = nqn * sqrtf(c3);
        *d0 = (e0 == 0.0f) ? 1.0f : 1.0f - s0/e0;
        *d1 = (e1 == 0.0f) ? 1.0f : 1.0f - s1/e1;
        *d2 = (e2 == 0.0f) ? 1.0f : 1.0f - s2/e2;
        *d3 = (e3 == 0.0f) ? 1.0f : 1.0f - s3/e3;
        return;
    }
    case GV_DISTANCE_EUCLIDEAN:
    default:
        if (squared) {
            *d0 = s0; *d1 = s1; *d2 = s2; *d3 = s3;
        } else {
            *d0 = sqrtf(s0); *d1 = sqrtf(s1); *d2 = sqrtf(s2); *d3 = sqrtf(s3);
        }
        return;
    }
}
#endif /* GV_HAVE_TARGET_AVX2 || GV_HAVE_NEON */

#if GV_HAVE_TARGET_AVX2
/** @brief AVX2/FMA four-candidate batch (dim >= 8); a non-negative @p qn2 is a precomputed COSINE |q|^2. */
GV_TARGET_AVX2 static void dist_batch4_avx2(const float *q,
                                            const float *v0, const float *v1,
                                            const float *v2, const float *v3,
                                            size_t dim, GV_DistanceType type, int squared, float qn2,
                                            float *d0, float *d1, float *d2, float *d3) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 nq = _mm256_setzero_ps();
    __m256 n0 = _mm256_setzero_ps(), n1 = _mm256_setzero_ps();
    __m256 n2 = _mm256_setzero_ps(), n3 = _mm256_setzero_ps();
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const int need_qn = (type == GV_DISTANCE_COSINE) && !(qn2 >= 0.0f);

    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 vq = _mm256_loadu_ps(q + i);
        __m256 w0 = _mm256_loadu_ps(v0 + i), w1 = _mm256_loadu_ps(v1 + i);
        __m256 w2 = _mm256_loadu_ps(v2 + i), w3 = _mm256_loadu_ps(v3 + i);
        if (type == GV_DISTANCE_EUCLIDEAN) {
            __m256 e0 = _mm256_sub_ps(vq, w0), e1 = _mm256_sub_ps(vq, w1);
            __m256 e2 = _mm256_sub_ps(vq, w2), e3 = _mm256_sub_ps(vq, w3);
            a0 = _mm256_fmadd_ps(e0, e0, a0); a1 = _mm256_fmadd_ps(e1, e1, a1);
            a2 = _mm256_fmadd_ps(e2, e2, a2); a3 = _mm256_fmadd_ps(e3, e3, a3);
        } else if (type == GV_DISTANCE_MANHATTAN) {
            a0 = _mm256_add_ps(a0, _mm256_and_ps(absmask, _mm256_sub_ps(vq, w0)));
            a1 = _mm256_add_ps(a1, _mm256_and_ps(absmask, _mm256_sub_ps(vq, w1)));
            a2 = _mm256_add_ps(a2, _mm256_and_ps(absmask, _mm256_sub_ps(vq, w2)));
            a3 = _mm256_add_ps(a3, _mm256_and_ps(absmask, _mm256_sub_ps(vq, w3)));
        } else {
            a0 = _mm256_fmadd_ps(vq, w0, a0); a1 = _mm256_fmadd_ps(vq, w1, a1);
            a2 = _mm256_fmadd_ps(vq, w2, a2); a3 = _mm256_fmadd_ps(vq, w3, a3);
            if (type == GV_DISTANCE_COSINE) {
                if (need_qn) nq = _mm256_fmadd_ps(vq, vq, nq);
                n0 = _mm256_fmadd_ps(w0, w0, n0); n1 = _mm256_fmadd_ps(w1, w1, n1);
                n2 = _mm256_fmadd_ps(w2, w2, n2); n3 = _mm256_fmadd_ps(w3, w3, n3);
            }
        }
    }
    float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1), s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
    float q2 = 0, c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    if (type == GV_DISTANCE_COSINE) {
        q2 = hsum256_ps(nq);
        c0 = hsum256_ps(n0); c1 = hsum256_ps(n1); c2 = hsum256_ps(n2); c3 = hsum256_ps(n3);
    }
    batch4_scalar_tail(q, v0, v1, v2, v3, i, dim, type,
                       &s0, &s1, &s2, &s3, &q2, &c0, &c1, &c2, &c3);
    if (type == GV_DISTANCE_COSINE && !need_qn) q2 = qn2;
    batch4_finalize(type, squared, s0, s1, s2, s3, q2, c0, c1, c2, c3, d0, d1, d2, d3);
}
#endif

#ifdef GV_HAVE_NEON
/** @brief NEON counterpart of dist_batch4_avx2 (dim >= 4). */
static void dist_batch4_neon(const float *q,
                             const float *v0, const float *v1,
                             const float *v2, const float *v3,
                             size_t dim, GV_DistanceType type, int squared, float qn2,
                             float *d0, float *d1, float *d2, float *d3) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    float32x4_t nq = vdupq_n_f32(0.0f);
    float32x4_t n0 = vdupq_n_f32(0.0f), n1 = vdupq_n_f32(0.0f);
    float32x4_t n2 = vdupq_n_f32(0.0f), n3 = vdupq_n_f32(0.0f);
    const int need_qn = (type == GV_DISTANCE_COSINE) && !(qn2 >= 0.0f);

    size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        float32x4_t vq = vld1q_f32(q + i);
        float32x4_t w0 = vld1q_f32(v0 + i), w1 = vld1q_f32(v1 + i);
        float32x4_t w2 = vld1q_f32(v2 + i), w3 = vld1q_f32(v3 + i);
        if (type == GV_DISTANCE_EUCLIDEAN) {
            float32x4_t e0 = vsubq_f32(vq, w0), e1 = vsubq_f32(vq, w1);
            float32x4_t e2 = vsubq_f32(vq, w2), e3 = vsubq_f32(vq, w3);
            a0 = vfmaq_f32(a0, e0, e0); a1 = vfmaq_f32(a1, e1, e1);
            a2 = vfmaq_f32(a2, e2, e2); a3 = vfmaq_f32(a3, e3, e3);
        } else if (type == GV_DISTANCE_MANHATTAN) {
            a0 = vaddq_f32(a0, vabsq_f32(vsubq_f32(vq, w0)));
            a1 = vaddq_f32(a1, vabsq_f32(vsubq_f32(vq, w1)));
            a2 = vaddq_f32(a2, vabsq_f32(vsubq_f32(vq, w2)));
            a3 = vaddq_f32(a3, vabsq_f32(vsubq_f32(vq, w3)));
        } else {
            a0 = vfmaq_f32(a0, vq, w0); a1 = vfmaq_f32(a1, vq, w1);
            a2 = vfmaq_f32(a2, vq, w2); a3 = vfmaq_f32(a3, vq, w3);
            if (type == GV_DISTANCE_COSINE) {
                if (need_qn) nq = vfmaq_f32(nq, vq, vq);
                n0 = vfmaq_f32(n0, w0, w0); n1 = vfmaq_f32(n1, w1, w1);
                n2 = vfmaq_f32(n2, w2, w2); n3 = vfmaq_f32(n3, w3, w3);
            }
        }
    }
    float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
    float q2 = 0, c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    if (type == GV_DISTANCE_COSINE) {
        q2 = vaddvq_f32(nq);
        c0 = vaddvq_f32(n0); c1 = vaddvq_f32(n1); c2 = vaddvq_f32(n2); c3 = vaddvq_f32(n3);
    }
    batch4_scalar_tail(q, v0, v1, v2, v3, i, dim, type,
                       &s0, &s1, &s2, &s3, &q2, &c0, &c1, &c2, &c3);
    if (type == GV_DISTANCE_COSINE && !need_qn) q2 = qn2;
    batch4_finalize(type, squared, s0, s1, s2, s3, q2, c0, c1, c2, c3, d0, d1, d2, d3);
}
#endif

/** @brief Dispatch one four-candidate batch; @p squared skips the EUCLIDEAN sqrt, @p qn2 >= 0 is a precomputed COSINE |q|^2. */
static void batch4_dispatch(const float *q,
                            const float *v0, const float *v1,
                            const float *v2, const float *v3,
                            size_t dim, GV_DistanceType type, int squared, float qn2,
                            float *d0, float *d1, float *d2, float *d3) {
    int supported = (type == GV_DISTANCE_EUCLIDEAN || type == GV_DISTANCE_DOT_PRODUCT ||
                     type == GV_DISTANCE_COSINE || type == GV_DISTANCE_MANHATTAN);
    unsigned feats = gv_cpu_features();
    (void)feats; (void)supported; (void)qn2;
#if GV_HAVE_TARGET_AVX2
    if ((feats & GV_CPU_FEATURE_AVX2) && (feats & GV_CPU_FEATURE_FMA) && dim >= 8 && supported) {
        dist_batch4_avx2(q, v0, v1, v2, v3, dim, type, squared, qn2, d0, d1, d2, d3);
        return;
    }
#endif
#ifdef GV_HAVE_NEON
    if ((feats & GV_CPU_FEATURE_NEON) && dim >= 4 && supported) {
        dist_batch4_neon(q, v0, v1, v2, v3, dim, type, squared, qn2, d0, d1, d2, d3);
        return;
    }
#endif
    dist_batch4_fallback(q, v0, v1, v2, v3, dim, type, squared, d0, d1, d2, d3);
}

/** @brief Four-candidate distance batch; see distance.h. */
void gv_distance_batch4(const float *q,
                        const float *v0, const float *v1,
                        const float *v2, const float *v3,
                        size_t dim, GV_DistanceType type,
                        float *d0, float *d1, float *d2, float *d3) {
    batch4_dispatch(q, v0, v1, v2, v3, dim, type, 0, -1.0f, d0, d1, d2, d3);
}

void gv_distance_batch4_sq(const float *q,
                           const float *v0, const float *v1,
                           const float *v2, const float *v3,
                           size_t dim, GV_DistanceType type,
                           float *d0, float *d1, float *d2, float *d3) {
    batch4_dispatch(q, v0, v1, v2, v3, dim, type, 1, -1.0f, d0, d1, d2, d3);
}

#ifndef GV_HAVE_NEON
/** @brief Portable ::GV_SQ8Kernel. */
static void sq8_scalar(const float *qn, const float *w, const uint8_t *const *codes, size_t n,
                       size_t dim, float *out) {
    for (size_t k = 0; k < n; ++k) {
        const uint8_t *c = codes[k];
        float acc = 0.0f;
        for (size_t j = 0; j < dim; ++j) {
            float d = qn[j] - (float)c[j];
            acc += w[j] * d * d;
        }
        out[k] = acc;
    }
}
#endif

#if GV_HAVE_TARGET_AVX2
/** @brief Eight 8-bit codes at @p c widened to floats. */
GV_TARGET_AVX2 static inline __m256 sq8_load8(const uint8_t *c) {
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)c)));
}

/** @brief AVX2 ::GV_SQ8Kernel, four codes per pass so query and weight loads are shared. */
GV_TARGET_AVX2 static void sq8_avx2(const float *qn, const float *w, const uint8_t *const *codes,
                                    size_t n, size_t dim, float *out) {
    size_t k = 0, d8 = dim & ~(size_t)7;
    for (; k + 4 <= n; k += 4) {
        const uint8_t *c0 = codes[k], *c1 = codes[k + 1], *c2 = codes[k + 2], *c3 = codes[k + 3];
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (size_t j = 0; j < d8; j += 8) {
            __m256 q = _mm256_loadu_ps(qn + j), ww = _mm256_loadu_ps(w + j);
            __m256 e0 = _mm256_sub_ps(q, sq8_load8(c0 + j));
            __m256 e1 = _mm256_sub_ps(q, sq8_load8(c1 + j));
            __m256 e2 = _mm256_sub_ps(q, sq8_load8(c2 + j));
            __m256 e3 = _mm256_sub_ps(q, sq8_load8(c3 + j));
            a0 = _mm256_fmadd_ps(_mm256_mul_ps(e0, ww), e0, a0);
            a1 = _mm256_fmadd_ps(_mm256_mul_ps(e1, ww), e1, a1);
            a2 = _mm256_fmadd_ps(_mm256_mul_ps(e2, ww), e2, a2);
            a3 = _mm256_fmadd_ps(_mm256_mul_ps(e3, ww), e3, a3);
        }
        float r[4] = {hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2), hsum256_ps(a3)};
        for (size_t j = d8; j < dim; ++j) {
            for (int i = 0; i < 4; ++i) {
                float e = qn[j] - (float)codes[k + i][j];
                r[i] += w[j] * e * e;
            }
        }
        memcpy(out + k, r, sizeof(r));
    }
    for (; k < n; ++k) {
        const uint8_t *c = codes[k];
        __m256 a = _mm256_setzero_ps();
        for (size_t j = 0; j < d8; j += 8) {
            __m256 e = _mm256_sub_ps(_mm256_loadu_ps(qn + j), sq8_load8(c + j));
            a = _mm256_fmadd_ps(_mm256_mul_ps(e, _mm256_loadu_ps(w + j)), e, a);
        }
        float r = hsum256_ps(a);
        for (size_t j = d8; j < dim; ++j) {
            float e = qn[j] - (float)c[j];
            r += w[j] * e * e;
        }
        out[k] = r;
    }
}
#endif

#ifdef GV_HAVE_NEON
/** @brief NEON ::GV_SQ8Kernel. */
static void sq8_neon(const float *qn, const float *w, const uint8_t *const *codes, size_t n,
                     size_t dim, float *out) {
    size_t d16 = dim & ~(size_t)15;
    for (size_t k = 0; k < n; ++k) {
        const uint8_t *c = codes[k];
        float32x4_t a[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
        for (size_t j = 0; j < d16; j += 16) {
            uint8x16_t b = vld1q_u8(c + j);
            uint16x8_t lo = vmovl_u8(vget_low_u8(b)), hi = vmovl_high_u8(b);
            uint32x4_t u[4] = {vmovl_u16(vget_low_u16(lo)), vmovl_high_u16(lo),
                               vmovl_u16(vget_low_u16(hi)), vmovl_high_u16(hi)};
            for (size_t i = 0; i < 4; ++i) {
                float32x4_t e = vsubq_f32(vld1q_f32(qn + j + i * 4), vcvtq_f32_u32(u[i]));
                a[i] = vfmaq_f32(a[i], vmulq_f32(e, vld1q_f32(w + j + i * 4)), e);
            }
        }
        float r = vaddvq_f32(vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3])));
        for (size_t j = d16; j < dim; ++j) {
            float e = qn[j] - (float)c[j];
            r += w[j] * e * e;
        }
        out[k] = r;
    }
}
#endif

GV_SQ8Kernel gv_sq8_kernel(void) {
#if GV_HAVE_TARGET_AVX2
    unsigned feats = gv_cpu_features();
    if ((feats & GV_CPU_FEATURE_AVX2) && (feats & GV_CPU_FEATURE_FMA)) return sq8_avx2;
#endif
#ifdef GV_HAVE_NEON
    return sq8_neon;
#else
    return sq8_scalar;
#endif
}

/** @brief Sum of squared code differences over [@p from, @p dim). */
static inline uint64_t sq8_int_tail(const uint8_t *q, const uint8_t *c, size_t from, size_t dim) {
    uint64_t acc = 0;
    for (size_t j = from; j < dim; ++j) {
        int d = (int)q[j] - (int)c[j];
        acc += (uint64_t)(d * d);
    }
    return acc;
}

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
/** @brief NEON ::GV_SQ8IntKernel. */
static void sq8_int_neon(const uint8_t *q, float step2, const uint8_t *const *codes, size_t n,
                         size_t dim, float *out) {
    size_t d16 = dim & ~(size_t)15;
    for (size_t k = 0; k < n; ++k) {
        uint32x4_t acc = vdupq_n_u32(0);
        for (size_t j = 0; j < d16; j += 16) {
            uint8x16_t e = vabdq_u8(vld1q_u8(q + j), vld1q_u8(codes[k] + j));
#ifdef __ARM_FEATURE_DOTPROD
            acc = vdotq_u32(acc, e, e);
#else
            acc = vpadalq_u16(acc, vmull_u8(vget_low_u8(e), vget_low_u8(e)));
            acc = vpadalq_u16(acc, vmull_u8(vget_high_u8(e), vget_high_u8(e)));
#endif
        }
        uint64x2_t w = vpaddlq_u32(acc);
        uint64_t sum = vgetq_lane_u64(w, 0) + vgetq_lane_u64(w, 1) + sq8_int_tail(q, codes[k], d16, dim);
        out[k] = step2 * (float)sum;
    }
}
#else
/** @brief Portable ::GV_SQ8IntKernel. */
static void sq8_int_scalar(const uint8_t *q, float step2, const uint8_t *const *codes, size_t n,
                           size_t dim, float *out) {
    for (size_t k = 0; k < n; ++k) out[k] = step2 * (float)sq8_int_tail(q, codes[k], 0, dim);
}
#endif

#if GV_HAVE_TARGET_AVX2
/** @brief Sum of the eight unsigned lanes of @p v. */
GV_TARGET_AVX2 static inline uint64_t hsum256_u32(__m256i v) {
    uint32_t s[8];
    uint64_t sum = 0;
    _mm256_storeu_si256((__m256i *)s, v);
    for (int i = 0; i < 8; ++i) sum += s[i];
    return sum;
}

/** @brief Absolute differences of the 32 codes at @p q and @p c. */
GV_TARGET_AVX2 static inline __m256i absdiff_codes(const uint8_t *q, const uint8_t *c) {
    return _mm256_abs_epi8(_mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)q),
                                           _mm256_loadu_si256((const __m256i *)c)));
}

/** @brief AVX2 ::GV_SQ8IntKernel. */
GV_TARGET_AVX2 static void sq8_int_avx2(const uint8_t *q, float step2, const uint8_t *const *codes,
                                        size_t n, size_t dim, float *out) {
    const __m256i one = _mm256_set1_epi16(1);
    size_t d32 = dim & ~(size_t)31;
    for (size_t k = 0; k < n; ++k) {
        __m256i a = _mm256_setzero_si256();
        for (size_t j = 0; j < d32; j += 32) {
            __m256i e = absdiff_codes(q + j, codes[k] + j);
            a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16(e, e), one));
        }
        out[k] = step2 * (float)(hsum256_u32(a) + sq8_int_tail(q, codes[k], d32, dim));
    }
}

/** @brief AVX2 ::GV_SQ8IntKernel for codes of 0 to 255. */
GV_TARGET_AVX2 static void sq8_full_avx2(const uint8_t *q, float step2, const uint8_t *const *codes,
                                         size_t n, size_t dim, float *out) {
    const __m256i zero = _mm256_setzero_si256();
    size_t d32 = dim & ~(size_t)31;
    for (size_t k = 0; k < n; ++k) {
        __m256i a = zero, b = zero;
        for (size_t j = 0; j < d32; j += 32) {
            __m256i x = _mm256_loadu_si256((const __m256i *)(q + j));
            __m256i y = _mm256_loadu_si256((const __m256i *)(codes[k] + j));
            __m256i e = _mm256_or_si256(_mm256_subs_epu8(x, y), _mm256_subs_epu8(y, x));
            __m256i lo = _mm256_unpacklo_epi8(e, zero), hi = _mm256_unpackhi_epi8(e, zero);
            a = _mm256_add_epi32(a, _mm256_madd_epi16(lo, lo));
            b = _mm256_add_epi32(b, _mm256_madd_epi16(hi, hi));
        }
        out[k] = step2 * (float)(hsum256_u32(a) + hsum256_u32(b) + sq8_int_tail(q, codes[k], d32, dim));
    }
}

#if GV_HAVE_TARGET_AVX_VNNI
/** @brief AVX-VNNI ::GV_SQ8IntKernel. */
GV_TARGET_AVX_VNNI static void sq8_int_vnni(const uint8_t *q, float step2, const uint8_t *const *codes,
                                            size_t n, size_t dim, float *out) {
    size_t d64 = dim & ~(size_t)63;
    for (size_t k = 0; k < n; ++k) {
        __m256i a = _mm256_setzero_si256(), b = a;
        for (size_t j = 0; j < d64; j += 64) {
            __m256i e = absdiff_codes(q + j, codes[k] + j), f = absdiff_codes(q + j + 32, codes[k] + j + 32);
            a = _mm256_dpbusd_avx_epi32(a, e, e);
            b = _mm256_dpbusd_avx_epi32(b, f, f);
        }
        out[k] = step2 * (float)(hsum256_u32(_mm256_add_epi32(a, b)) + sq8_int_tail(q, codes[k], d64, dim));
    }
}
#endif
#endif

GV_SQ8IntKernel gv_sq8_int_kernel(void) {
#if GV_HAVE_TARGET_AVX2
#if GV_HAVE_TARGET_AVX_VNNI
    if (gv_cpu_features() & GV_CPU_FEATURE_AVX_VNNI) return sq8_int_vnni;
#endif
    if (gv_cpu_features() & GV_CPU_FEATURE_AVX2) return sq8_int_avx2;
#endif
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    return sq8_int_neon;
#else
    return sq8_int_scalar;
#endif
}

GV_SQ8IntKernel gv_sq8_full_kernel(void) {
#if GV_HAVE_TARGET_AVX2
    if (gv_cpu_features() & GV_CPU_FEATURE_AVX2) return sq8_full_avx2;
#endif
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    return sq8_int_neon;
#else
    return sq8_int_scalar;
#endif
}

/** @brief ::distance over two raw @p dim float arrays. */
float gv_distance_raw(const float *a, const float *b, size_t dim, GV_DistanceType type) {
    GV_Vector va = {0}, vb = {0};
    va.dimension = dim; va.data = (float *)a;
    vb.dimension = dim; vb.data = (float *)b;
    return distance(&va, &vb, type);
}

/** @brief Cosine distance 1 - a.b for unit-norm @p a and @p b. */
float gv_distance_cosine_unit(const float *a, const float *b, size_t dim) {
    if (a == NULL || b == NULL || dim == 0) return NAN;
    return 1.0f - dot_raw(a, b, dim);
}

/** @brief |q|^2 for a COSINE scan so the batch kernels skip it; -1 for other metrics. */
static float scan_query_norm2(const float *q, size_t dim, GV_DistanceType type) {
    if (type != GV_DISTANCE_COSINE || q == NULL || dim == 0) return -1.0f;
    return dot_raw(q, q, dim);
}

/** @brief Distances from @p q to @p n vectors given by pointer. */
void gv_distance_gather(const float *q, const float *const *vecs, size_t n, size_t dim,
                        GV_DistanceType type, float *out) {
    float qn2 = scan_query_norm2(q, dim, type);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        batch4_dispatch(q, vecs[i], vecs[i + 1], vecs[i + 2], vecs[i + 3], dim, type, 0, qn2,
                        &out[i], &out[i + 1], &out[i + 2], &out[i + 3]);
    }
    for (; i < n; ++i) out[i] = gv_distance_raw(q, vecs[i], dim, type);
}

/** @brief Distances from @p q to @p n contiguous row-major vectors starting at @p base. */
void gv_distance_rows(const float *q, const float *base, size_t n, size_t dim,
                      GV_DistanceType type, float *out) {
    float qn2 = scan_query_norm2(q, dim, type);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float *r = base + i * dim;
        batch4_dispatch(q, r, r + dim, r + 2 * dim, r + 3 * dim, dim, type, 0, qn2,
                        &out[i], &out[i + 1], &out[i + 2], &out[i + 3]);
    }
    for (; i < n; ++i) out[i] = gv_distance_raw(q, base + i * dim, dim, type);
}

/** @brief Squared L2 distances from @p q to @p n contiguous row-major vectors. */
void gv_l2sq_rows(const float *q, const float *rows, size_t n, size_t dim, float *out) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float *r = rows + i * dim;
        batch4_dispatch(q, r, r + dim, r + 2 * dim, r + 3 * dim, dim, GV_DISTANCE_EUCLIDEAN, 1, -1.0f,
                        &out[i], &out[i + 1], &out[i + 2], &out[i + 3]);
    }
    for (; i < n; ++i) out[i] = gv_l2sq_raw(q, rows + i * dim, dim);
}
