#include <math.h>
#include <string.h>

#include "hnsw_sketch.h"
#include "core/config.h"
#include "core/memory.h"
#include "core/simd_target.h"
#include "core/utils.h"

#if GV_HAVE_TARGET_AVX2
#include <immintrin.h>
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#define SK_ROUNDS 4u
#define SK_PLANES 4u
#define SK_EPS 3.3f
#define SK_BYTE_ROUNDS 31u

/** @brief Body of the in-place orthonormal Walsh-Hadamard transform, inlined into one function per instruction set. */
static inline __attribute__((always_inline)) void sk_wht_body(float *x, size_t n) {
    for (size_t i = 0; i < n; i += 8) {
        float a[8], b[8];
        for (size_t j = 0; j < 4; ++j) {
            a[j] = x[i + j] + x[i + j + 4];
            a[j + 4] = x[i + j] - x[i + j + 4];
        }
        for (size_t j = 0; j < 8; j += 4) {
            b[j] = a[j] + a[j + 2];
            b[j + 1] = a[j + 1] + a[j + 3];
            b[j + 2] = a[j] - a[j + 2];
            b[j + 3] = a[j + 1] - a[j + 3];
        }
        for (size_t j = 0; j < 8; j += 2) {
            x[i + j] = b[j] + b[j + 1];
            x[i + j + 1] = b[j] - b[j + 1];
        }
    }
    for (size_t len = 8; len < n; len <<= 1) {
        for (size_t i = 0; i < n; i += len << 1) {
            float *a = x + i, *b = x + i + len;
            for (size_t j = 0; j < len; ++j) {
                float u = a[j], v = b[j];
                a[j] = u + v;
                b[j] = u - v;
            }
        }
    }
    float inv = 1.0f / sqrtf((float)n);
    for (size_t i = 0; i < n; ++i) x[i] *= inv;
}

static void sk_wht_base(float *x, size_t n) { sk_wht_body(x, n); }

#if GV_HAVE_TARGET_AVX2
GV_TARGET_AVX2 static void sk_wht_avx2(float *x, size_t n) { sk_wht_body(x, n); }
#endif

/** @brief In-place orthonormal Walsh-Hadamard transform; @p n is a power of two of at least 64. */
static void sk_wht(float *x, size_t n) {
#if GV_HAVE_TARGET_AVX2
    if (gv_cpu_has_avx2_fma()) {
        sk_wht_avx2(x, n);
        return;
    }
#endif
    sk_wht_base(x, n);
}

/** @brief Random orthogonal rotation in place: sign flips and transforms alternating over both ends of @p x. */
static void sk_rotate(const GV_HNSWSketch *sk, float *x) {
    size_t p = 64;
    while (p * 2 <= sk->bits) p *= 2;
    for (size_t r = 0; r < SK_ROUNDS; ++r) {
        const float *sg = sk->signs + r * sk->bits;
        for (size_t i = 0; i < sk->bits; ++i) x[i] *= sg[i];
        sk_wht(r % 2 ? x + (sk->bits - p) : x, p);
    }
}

GV_HNSWSketch *gv_hnsw_sketch_create(size_t dim, const float *center, size_t base) {
    if (dim == 0 || dim > (size_t)1 << 24) return NULL;
    GV_HNSWSketch *sk = (GV_HNSWSketch *)gv_calloc(1, sizeof(*sk));
    if (!sk) return NULL;
    sk->dim = dim;
    sk->bits = (dim + 63) / 64 * 64;
    sk->words = sk->bits / 64;
    sk->base = base;
    sk->center = (float *)gv_alloc(dim * sizeof(float));
    sk->signs = (float *)gv_alloc(SK_ROUNDS * sk->bits * sizeof(float));
    if (!sk->center || !sk->signs) {
        gv_hnsw_sketch_free(sk);
        return NULL;
    }
    memcpy(sk->center, center, dim * sizeof(float));
    for (size_t j = 0; j < dim; ++j) sk->center2 += center[j] * center[j];
    uint32_t seed = 0x2545f491u;
    for (size_t i = 0; i < SK_ROUNDS * sk->bits; ++i) sk->signs[i] = gv_xorshift32(&seed) >> 31 ? 1.0f : -1.0f;
    return sk;
}

void gv_hnsw_sketch_free(GV_HNSWSketch *sk) {
    if (!sk) return;
    gv_free(sk->center);
    gv_free(sk->signs);
    gv_free(sk->codes);
    gv_free(sk->rows);
    gv_free(sk);
}

int gv_hnsw_sketch_reserve(GV_HNSWSketch *sk, size_t n) {
    if (n <= sk->cap) return 0;
    size_t cap = sk->cap * 2 > n ? sk->cap * 2 : n;
    if (cap > SIZE_MAX / (sk->words * sizeof(uint64_t))) return -1;
    uint64_t *codes = (uint64_t *)gv_realloc(sk->codes, cap * sk->words * sizeof(uint64_t));
    if (!codes) return -1;
    sk->codes = codes;
    GV_HNSWSketchRow *rows = (GV_HNSWSketchRow *)gv_realloc(sk->rows, cap * sizeof(*rows));
    if (!rows) return -1;
    sk->rows = rows;
    sk->cap = cap;
    return 0;
}

#define SK_LANES 8u

/** @brief Offset of @p v from the centre into @p u, with the squared offset, centre product and squared length in @p out. */
static inline __attribute__((always_inline)) void sk_offset_body(const float *v, const float *c, size_t dim, float *u,
                                                                 float out[3]) {
    float n2[SK_LANES] = {0}, cd[SK_LANES] = {0}, l2[SK_LANES] = {0};
    size_t j = 0;
    for (; j + SK_LANES <= dim; j += SK_LANES) {
        for (size_t k = 0; k < SK_LANES; ++k) {
            float x = v[j + k], y = c[j + k], d = x - y;
            u[j + k] = d;
            n2[k] += d * d;
            cd[k] += x * y;
            l2[k] += x * x;
        }
    }
    for (; j < dim; ++j) {
        u[j] = v[j] - c[j];
        n2[0] += u[j] * u[j];
        cd[0] += v[j] * c[j];
        l2[0] += v[j] * v[j];
    }
    out[0] = out[1] = out[2] = 0.0f;
    for (size_t k = 0; k < SK_LANES; ++k) {
        out[0] += n2[k];
        out[1] += cd[k];
        out[2] += l2[k];
    }
}

static void sk_offset_base(const float *v, const float *c, size_t dim, float *u, float out[3]) {
    sk_offset_body(v, c, dim, u, out);
}

/** @brief Pack the signs of @p bits floats into @p code (set when not negative); returns the sum of magnitudes. */
static float sk_signs_base(const float *u, size_t bits, uint64_t *code) {
    float abs1 = 0.0f;
    for (size_t w = 0; w < bits / 64; ++w) {
        code[w] = 0;
        for (size_t b = 0; b < 64; ++b) {
            float x = u[w * 64 + b];
            abs1 += fabsf(x);
            code[w] |= (uint64_t)(x >= 0.0f) << b;
        }
    }
    return abs1;
}

#if GV_HAVE_TARGET_AVX2
GV_TARGET_AVX2 static void sk_offset_avx2(const float *v, const float *c, size_t dim, float *u, float out[3]) {
    sk_offset_body(v, c, dim, u, out);
}

/** @brief AVX2 ::sk_signs_base. */
GV_TARGET_AVX2 static float sk_signs_avx2(const float *u, size_t bits, uint64_t *code) {
    const __m256 zero = _mm256_setzero_ps(), sign = _mm256_set1_ps(-0.0f);
    __m256 sum = zero;
    for (size_t w = 0; w < bits / 64; ++w) {
        code[w] = 0;
        for (size_t b = 0; b < 64; b += 8) {
            __m256 x = _mm256_loadu_ps(u + w * 64 + b);
            sum = _mm256_add_ps(sum, _mm256_andnot_ps(sign, x));
            code[w] |= (uint64_t)(unsigned)_mm256_movemask_ps(_mm256_cmp_ps(x, zero, _CMP_GE_OQ)) << b;
        }
    }
    float l[8], abs1 = 0.0f;
    _mm256_storeu_ps(l, sum);
    for (size_t k = 0; k < 8; ++k) abs1 += l[k];
    return abs1;
}
#endif

int gv_hnsw_sketch_set(GV_HNSWSketch *sk, size_t row, const float *v) {
    float stack[2048];
    float *u = sk->bits <= 2048 ? stack : (float *)gv_alloc(sk->bits * sizeof(float));
    if (!u) return -1;
    void (*offset)(const float *, const float *, size_t, float *, float *) = sk_offset_base;
    float (*signs)(const float *, size_t, uint64_t *) = sk_signs_base;
#if GV_HAVE_TARGET_AVX2
    if (gv_cpu_has_avx2_fma()) {
        offset = sk_offset_avx2;
        signs = sk_signs_avx2;
    }
#endif
    float sums[3];
    offset(v, sk->center, sk->dim, u, sums);
    for (size_t j = sk->dim; j < sk->bits; ++j) u[j] = 0.0f;
    sk_rotate(sk, u);
    uint64_t *code = sk->codes + row * sk->words;
    float abs1 = signs(u, sk->bits, code);
    unsigned ones = 0;
    for (size_t w = 0; w < sk->words; ++w) ones += gv_popcount64(code[w]);
    GV_HNSWSketchRow r = {.norm2 = sums[0], .cdot = sums[1], .len = sqrtf(sums[2]), .ones = (float)ones};
    if (abs1 > 0.0f && isfinite(r.norm2)) {
        float rho2 = abs1 * abs1 / ((float)sk->bits * r.norm2);
        if (rho2 > 1.0f) rho2 = 1.0f;
        r.scale = r.norm2 / abs1;
        r.err = SK_EPS * sqrtf(r.norm2 * (1.0f - rho2) / (rho2 * (float)(sk->bits - 1)));
    } else {
        r.err = INFINITY;
    }
    sk->rows[row] = r;
    if (u != stack) gv_free(u);
    return 0;
}

void gv_hnsw_sketch_drop(GV_HNSWSketch *sk, size_t rows) {
    if (rows > sk->n) rows = sk->n;
    sk->n -= rows;
    sk->base += rows;
    memmove(sk->codes, sk->codes + rows * sk->words, sk->n * sk->words * sizeof(uint64_t));
    memmove(sk->rows, sk->rows + rows, sk->n * sizeof(*sk->rows));
}

int gv_hnsw_sketch_supports(GV_DistanceType metric) {
    return metric == GV_DISTANCE_EUCLIDEAN || metric == GV_DISTANCE_DOT_PRODUCT || metric == GV_DISTANCE_COSINE;
}

int gv_hnsw_sketch_query(GV_HNSWSketchQuery *out, const GV_HNSWSketch *sk, const float *q, GV_DistanceType metric) {
    memset(out, 0, sizeof(*out));
    if (!gv_hnsw_sketch_supports(metric)) return -1;
    float *u = (float *)gv_calloc(sk->bits, sizeof(float));
    out->planes = (uint64_t *)gv_calloc(SK_PLANES * sk->words, sizeof(uint64_t));
    if (!u || !out->planes) {
        gv_free(u);
        gv_hnsw_sketch_query_free(out);
        return -1;
    }
    out->sk = sk;
    out->metric = metric;
    float len2 = 0.0f;
    for (size_t j = 0; j < sk->dim; ++j) {
        u[j] = q[j] - sk->center[j];
        out->q2 += u[j] * u[j];
        out->qcdot += q[j] * sk->center[j];
        len2 += q[j] * q[j];
    }
    out->qnorm = sqrtf(out->q2);
    out->qlen = sqrtf(len2);
    sk_rotate(sk, u);
    float lo = u[0], hi = u[0];
    for (size_t i = 0; i < sk->bits; ++i) {
        if (u[i] < lo) lo = u[i];
        if (u[i] > hi) hi = u[i];
    }
    const float top = (float)((1u << SK_PLANES) - 1u);
    float step = hi > lo ? (hi - lo) / top : 1.0f;
    out->lo = lo;
    out->step = step;
    for (size_t i = 0; i < sk->bits; ++i) {
        float x = (u[i] - lo) / step + 0.5f;
        unsigned k = x >= top ? (unsigned)top : x > 0.0f ? (unsigned)x : 0u;
        for (size_t p = 0; p < SK_PLANES; ++p) out->planes[p * sk->words + i / 64] |= (uint64_t)((k >> p) & 1u) << (i % 64);
        out->sum += lo + step * (float)k;
    }
    gv_free(u);
    return isfinite(out->q2) && isfinite(step) ? 0 : (gv_hnsw_sketch_query_free(out), -1);
}

void gv_hnsw_sketch_query_free(GV_HNSWSketchQuery *q) {
    gv_free(q->planes);
    q->planes = NULL;
}

/** @brief Plane-weighted count of the bits shared by each of @p n codes and the query planes. */
static void sk_dots_scalar(const uint64_t *codes, size_t words, size_t n, const uint64_t *planes, uint32_t *out) {
    for (size_t i = 0; i < n; ++i, codes += words) {
        uint32_t acc = 0;
        for (size_t p = 0; p < SK_PLANES; ++p) {
            uint32_t c = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
            size_t w = 0;
            uint32x4_t sum = vdupq_n_u32(0);
            for (; w + 2 <= words; w += 2) {
                uint8x16_t x = vreinterpretq_u8_u64(vandq_u64(vld1q_u64(codes + w), vld1q_u64(planes + p * words + w)));
                sum = vpadalq_u16(sum, vpaddlq_u8(vcntq_u8(x)));
            }
            c = vaddvq_u32(sum);
            for (; w < words; ++w) c += gv_popcount64(codes[w] & planes[p * words + w]);
#else
            for (size_t w = 0; w < words; ++w) c += gv_popcount64(codes[w] & planes[p * words + w]);
#endif
            acc += c << p;
        }
        out[i] = acc;
    }
}

#if GV_HAVE_TARGET_AVX2
/** @brief AVX2 ::sk_dots_scalar counting bits through a nibble table. */
GV_TARGET_AVX2 static void sk_dots_avx2(const uint64_t *codes, size_t words, size_t n, const uint64_t *planes,
                                        uint32_t *out) {
    const __m256i tab = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
                                         0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i low = _mm256_set1_epi8(0x0f), zero = _mm256_setzero_si256();
    size_t w4 = words & ~(size_t)3;
    for (size_t i = 0; i < n; ++i, codes += words) {
        uint32_t acc = 0;
        __m256i total = zero;
        for (size_t at = 0; at < w4; at += 4 * SK_BYTE_ROUNDS) {
            size_t end = w4 - at < 4 * SK_BYTE_ROUNDS ? w4 : at + 4 * SK_BYTE_ROUNDS;
            __m256i sum[SK_PLANES] = {zero, zero, zero, zero};
            for (size_t w = at; w < end; w += 4) {
                __m256i c = _mm256_loadu_si256((const __m256i *)(codes + w));
                for (size_t p = 0; p < SK_PLANES; ++p) {
                    __m256i x = _mm256_and_si256(c, _mm256_loadu_si256((const __m256i *)(planes + p * words + w)));
                    __m256i lo = _mm256_shuffle_epi8(tab, _mm256_and_si256(x, low));
                    __m256i hi = _mm256_shuffle_epi8(tab, _mm256_and_si256(_mm256_srli_epi16(x, 4), low));
                    sum[p] = _mm256_add_epi8(sum[p], _mm256_add_epi8(lo, hi));
                }
            }
            for (size_t p = 0; p < SK_PLANES; ++p)
                total = _mm256_add_epi64(total, _mm256_slli_epi64(_mm256_sad_epu8(sum[p], zero), (int)p));
        }
        for (size_t w = w4; w < words; ++w)
            for (size_t p = 0; p < SK_PLANES; ++p)
                acc += (uint32_t)gv_popcount64(codes[w] & planes[p * words + w]) << p;
        uint64_t lanes[4];
        _mm256_storeu_si256((__m256i *)lanes, total);
        out[i] = acc + (uint32_t)(lanes[0] + lanes[1] + lanes[2] + lanes[3]);
    }
}
#endif

void gv_hnsw_sketch_bounds(const GV_HNSWSketchQuery *q, size_t from, size_t n, float *out) {
    const GV_HNSWSketch *sk = q->sk;
    void (*dots)(const uint64_t *, size_t, size_t, const uint64_t *, uint32_t *) = sk_dots_scalar;
#if GV_HAVE_TARGET_AVX2
    if (gv_cpu_has_avx2_fma()) dots = sk_dots_avx2;
#endif
    uint32_t acc[64];
    for (size_t at = 0; at < n; at += 64) {
        size_t m = n - at < 64 ? n - at : 64;
        const GV_HNSWSketchRow *r = sk->rows + from + at;
        dots(sk->codes + (from + at) * sk->words, sk->words, m, q->planes, acc);
        for (size_t i = 0; i < m; ++i) {
            float s = 2.0f * (q->lo * r[i].ones + q->step * (float)acc[i]) - q->sum;
            float ip = s * r[i].scale + r[i].err * q->qnorm;
            if (q->metric == GV_DISTANCE_EUCLIDEAN) {
                out[at + i] = r[i].norm2 + q->q2 - 2.0f * ip;
                continue;
            }
            float dot = ip + q->qcdot + r[i].cdot - sk->center2;
            float len = q->qlen * r[i].len;
            out[at + i] = q->metric == GV_DISTANCE_DOT_PRODUCT ? -dot : len > 0.0f ? 1.0f - dot / len : -INFINITY;
        }
    }
}
