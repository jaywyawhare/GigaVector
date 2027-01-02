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
#define SK_LINE 64u
#define SK_BATCH 64u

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

/** @brief Body of ::sk_rotate, inlined into one function per instruction set. */
static inline __attribute__((always_inline)) void sk_rotate_body(const GV_HNSWSketch *sk, float *x) {
    size_t p = 64;
    while (p * 2 <= sk->bits) p *= 2;
    for (size_t r = 0; r < SK_ROUNDS; ++r) {
        const float *sg = sk->signs + r * sk->bits;
        for (size_t i = 0; i < sk->bits; ++i) x[i] *= sg[i];
        sk_wht_body(r % 2 ? x + (sk->bits - p) : x, p);
    }
}

static void sk_rotate_base(const GV_HNSWSketch *sk, float *x) { sk_rotate_body(sk, x); }

#if GV_HAVE_TARGET_AVX2
GV_TARGET_AVX2 static void sk_rotate_avx2(const GV_HNSWSketch *sk, float *x) { sk_rotate_body(sk, x); }
#endif

/** @brief Random orthogonal rotation in place: sign flips and transforms alternating over both ends of @p x. */
static void sk_rotate(const GV_HNSWSketch *sk, float *x) {
#if GV_HAVE_TARGET_AVX2
    if (gv_cpu_has_avx2_fma()) {
        sk_rotate_avx2(sk, x);
        return;
    }
#endif
    sk_rotate_base(sk, x);
}

size_t gv_hnsw_sketch_stride(size_t dim) {
    return ((dim + 63) / 64 * 8 + sizeof(GV_HNSWSketchRow) + SK_LINE - 1) / SK_LINE * SK_LINE;
}

GV_HNSWSketch *gv_hnsw_sketch_create(size_t dim, const float *center, size_t base) {
    if (dim == 0 || dim > (size_t)1 << 24) return NULL;
    GV_HNSWSketch *sk = (GV_HNSWSketch *)gv_calloc(1, sizeof(*sk));
    if (!sk) return NULL;
    sk->dim = dim;
    sk->bits = (dim + 63) / 64 * 64;
    sk->words = sk->bits / 64;
    sk->stride = gv_hnsw_sketch_stride(dim);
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

/** @brief Release the rows, mapped or not. */
static void sk_drop_rows(GV_HNSWSketch *sk) {
    if (sk->region.addr != NULL) gv_pf_region_free(sk->pf, &sk->region);
    else gv_aligned_free(sk->rows);
    sk->rows = NULL;
}

void gv_hnsw_sketch_free(GV_HNSWSketch *sk) {
    if (!sk) return;
    gv_free(sk->center);
    gv_free(sk->signs);
    sk_drop_rows(sk);
    gv_free(sk);
}

int gv_hnsw_sketch_reserve(GV_HNSWSketch *sk, size_t n) {
    if (n <= sk->cap) return 0;
    size_t cap = sk->cap * 2 > n ? sk->cap * 2 : n;
    if (cap > SIZE_MAX / sk->stride) return -1;
    uint8_t *rows = (uint8_t *)gv_aligned_alloc(cap * sk->stride, SK_LINE);
    if (!rows) return -1;
    if (sk->n > 0) memcpy(rows, sk->rows, sk->n * sk->stride);
    sk_drop_rows(sk);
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

/** @brief ::sk_offset_body in the best instruction set of this CPU. */
static void sk_offset(const float *v, const float *c, size_t dim, float *u, float out[3]) {
#if GV_HAVE_TARGET_AVX2
    if (gv_cpu_has_avx2_fma()) {
        sk_offset_avx2(v, c, dim, u, out);
        return;
    }
#endif
    sk_offset_base(v, c, dim, u, out);
}

int gv_hnsw_sketch_encode(const GV_HNSWSketch *sk, const float *v, uint8_t *at) {
    float stack[2048];
    float *u = sk->bits <= 2048 ? stack : (float *)gv_alloc(sk->bits * sizeof(float));
    if (!u) return -1;
    float (*signs)(const float *, size_t, uint64_t *) = sk_signs_base;
#if GV_HAVE_TARGET_AVX2
    if (gv_cpu_has_avx2_fma()) signs = sk_signs_avx2;
#endif
    float sums[3];
    sk_offset(v, sk->center, sk->dim, u, sums);
    for (size_t j = sk->dim; j < sk->bits; ++j) u[j] = 0.0f;
    sk_rotate(sk, u);
    uint64_t *code = (uint64_t *)(void *)at;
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
    GV_HNSWSketchRow *to = gv_hnsw_sketch_terms(sk, at);
    r.tag = to->tag;
    *to = r;
    if (u != stack) gv_free(u);
    return 0;
}

int gv_hnsw_sketch_set(GV_HNSWSketch *sk, size_t row, const float *v) {
    return gv_hnsw_sketch_encode(sk, v, gv_hnsw_sketch_code(sk, row));
}

void gv_hnsw_sketch_drop(GV_HNSWSketch *sk, size_t rows) {
    if (rows > sk->n) rows = sk->n;
    sk->n -= rows;
    sk->base += rows;
    memmove(sk->rows, sk->rows + rows * sk->stride, sk->n * sk->stride);
}

int gv_hnsw_sketch_supports(GV_DistanceType metric) {
    return metric == GV_DISTANCE_EUCLIDEAN || metric == GV_DISTANCE_DOT_PRODUCT || metric == GV_DISTANCE_COSINE;
}

/** @brief Smallest and largest of the @p n floats at @p u, @p n a multiple of ::SK_LANES. */
static inline __attribute__((always_inline)) void sk_range_body(const float *u, size_t n, float *lo, float *hi) {
    float a[SK_LANES], b[SK_LANES];
    for (size_t k = 0; k < SK_LANES; ++k) a[k] = b[k] = u[k];
    for (size_t i = SK_LANES; i < n; i += SK_LANES) {
        for (size_t k = 0; k < SK_LANES; ++k) {
            a[k] = u[i + k] < a[k] ? u[i + k] : a[k];
            b[k] = u[i + k] > b[k] ? u[i + k] : b[k];
        }
    }
    *lo = a[0];
    *hi = b[0];
    for (size_t k = 1; k < SK_LANES; ++k) {
        *lo = a[k] < *lo ? a[k] : *lo;
        *hi = b[k] > *hi ? b[k] : *hi;
    }
}

/** @brief Quantise the @p bits floats at @p u to four bits each, as planes of @p row words; fills lo, step and sum of @p q. */
static inline __attribute__((always_inline)) void sk_planes_body(GV_HNSWSketchQuery *q, const float *u, size_t bits, size_t row) {
    const float top = (float)((1u << SK_PLANES) - 1u);
    float hi;
    sk_range_body(u, bits, &q->lo, &hi);
    q->step = hi > q->lo ? (hi - q->lo) / top : 1.0f;
    const float lo = q->lo, inv = 1.0f / q->step;
    uint32_t total = 0;
    for (size_t w = 0; w < bits / 64; ++w) {
        uint8_t c[64];
        for (size_t b = 0; b < 64; ++b) {
            float x = (u[w * 64 + b] - lo) * inv + 0.5f;
            x = x > 0.0f ? x : 0.0f;
            c[b] = (uint8_t)(int)(x < top ? x : top);
        }
        for (size_t b = 0; b < 64; ++b) total += c[b];
        for (size_t p = 0; p < SK_PLANES; ++p) {
            uint64_t bitsw = 0;
            for (size_t b = 0; b < 8; ++b)
                bitsw |= ((gv_get_u64(c + 8 * b) >> p & 0x0101010101010101u) * 0x0102040810204080u >> 56) << (8 * b);
            q->planes[p * row + w] = bitsw;
        }
    }
    q->sum = lo * (float)bits + q->step * (float)total;
}

static void sk_planes_base(GV_HNSWSketchQuery *q, const float *u, size_t bits, size_t row) { sk_planes_body(q, u, bits, row); }

#if GV_HAVE_TARGET_AVX2
GV_TARGET_AVX2 static void sk_planes_avx2(GV_HNSWSketchQuery *q, const float *u, size_t bits, size_t row) {
    sk_planes_body(q, u, bits, row);
}
#endif

/** @brief Words of one query plane: a code's words rounded up to a whole vector. */
static inline size_t sk_plane_words(const GV_HNSWSketch *sk) { return (sk->words + 3) / 4 * 4; }

int gv_hnsw_sketch_query(GV_HNSWSketchQuery *out, const GV_HNSWSketch *sk, const float *q, GV_DistanceType metric) {
    memset(out, 0, sizeof(*out));
    if (!gv_hnsw_sketch_supports(metric)) return -1;
    size_t row = sk_plane_words(sk);
    out->planes = (uint64_t *)gv_calloc(1, SK_PLANES * row * sizeof(uint64_t) + sk->bits * sizeof(float));
    if (!out->planes) return -1;
    float *u = (float *)(void *)(out->planes + SK_PLANES * row), sums[3];
    out->sk = sk;
    out->metric = metric;
    sk_offset(q, sk->center, sk->dim, u, sums);
    out->q2 = sums[0];
    out->qcdot = sums[1];
    out->qnorm = sqrtf(sums[0]);
    out->qlen = sqrtf(sums[2]);
    if (!isfinite(out->q2) || !isfinite(sums[2])) {
        gv_hnsw_sketch_query_free(out);
        return -1;
    }
    sk_rotate(sk, u);
    void (*planes)(GV_HNSWSketchQuery *, const float *, size_t, size_t) = sk_planes_base;
#if GV_HAVE_TARGET_AVX2
    if (gv_cpu_has_avx2_fma()) planes = sk_planes_avx2;
#endif
    planes(out, u, sk->bits, row);
    out->spread = metric == GV_DISTANCE_COSINE ? (out->qlen > 0.0f ? sk->err_len / out->qlen : 0.0f)
                : metric == GV_DISTANCE_EUCLIDEAN ? 2.0f * sk->err : sk->err;
    out->spread *= out->qnorm / SK_EPS;
    return 0;
}

void gv_hnsw_sketch_query_free(GV_HNSWSketchQuery *q) {
    gv_free(q->planes);
    q->planes = NULL;
}

/** @brief Plane-weighted count of the bits each of the @p n codes shares with the query planes. */
typedef void (*SkDots)(const uint8_t *const *codes, size_t words, size_t n, const uint64_t *planes, uint32_t *out);

/** @brief Portable ::SkDots, with NEON where there is one. */
static void sk_dots_scalar(const uint8_t *const *codes, size_t words, size_t n, const uint64_t *planes, uint32_t *out) {
    const size_t row = (words + 3) / 4 * 4;
    for (size_t i = 0; i < n; ++i) {
        const uint64_t *code = (const uint64_t *)(const void *)codes[i];
        uint32_t acc = 0;
        for (size_t p = 0; p < SK_PLANES; ++p) {
            const uint64_t *plane = planes + p * row;
            uint32_t c = 0;
            size_t w = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
            uint32x4_t sum = vdupq_n_u32(0);
            for (; w + 2 <= words; w += 2) {
                uint8x16_t x = vreinterpretq_u8_u64(vandq_u64(vld1q_u64(code + w), vld1q_u64(plane + w)));
                sum = vpadalq_u16(sum, vpaddlq_u8(vcntq_u8(x)));
            }
            c = vaddvq_u32(sum);
#endif
            for (; w < words; ++w) c += gv_popcount64(code[w] & plane[w]);
            acc += c << p;
        }
        out[i] = acc;
    }
}

#if GV_HAVE_TARGET_AVX2
/** @brief AVX2 ::SkDots counting bits through a nibble table, the planes folded into one weighted byte sum. */
GV_TARGET_AVX2 static void sk_dots_avx2(const uint8_t *const *codes, size_t words, size_t n, const uint64_t *planes,
                                        uint32_t *out) {
    static const int64_t ends[8] = {-1, -1, -1, -1, 0, 0, 0, 0};
    const __m256i tab = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
                                         0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i low = _mm256_set1_epi8(0x0f), zero = _mm256_setzero_si256();
    const __m256i weigh[SK_PLANES] = {tab, _mm256_slli_epi16(tab, 1), _mm256_slli_epi16(tab, 2), _mm256_slli_epi16(tab, 3)};
    const size_t row = (words + 3) / 4 * 4;
    const __m256i last = _mm256_loadu_si256((const __m256i *)(ends + (row - words)));
    for (size_t i = 0; i < n; ++i) {
        const uint64_t *code = (const uint64_t *)(const void *)codes[i];
        __m256i total = zero;
        for (size_t w = 0; w < row; w += 4) {
            __m256i c = w + 4 < row ? _mm256_loadu_si256((const __m256i *)(code + w))
                                    : _mm256_maskload_epi64((const long long *)(code + w), last);
            __m256i lo = _mm256_and_si256(c, low), hi = _mm256_and_si256(_mm256_srli_epi16(c, 4), low), sum = zero;
            for (size_t p = 0; p < SK_PLANES; ++p) {
                __m256i q = _mm256_loadu_si256((const __m256i *)(planes + p * row + w));
                __m256i a = _mm256_shuffle_epi8(weigh[p], _mm256_and_si256(lo, q));
                __m256i b = _mm256_shuffle_epi8(weigh[p], _mm256_and_si256(hi, _mm256_srli_epi16(q, 4)));
                sum = _mm256_add_epi8(sum, _mm256_add_epi8(a, b));
            }
            total = _mm256_add_epi64(total, _mm256_sad_epu8(sum, zero));
        }
        __m128i half = _mm_add_epi64(_mm256_castsi256_si128(total), _mm256_extracti128_si256(total, 1));
        out[i] = (uint32_t)_mm_cvtsi128_si32(half) + (uint32_t)_mm_cvtsi128_si32(_mm_unpackhi_epi64(half, half));
    }
}
#endif

/** @brief Distances of up to ::SK_BATCH rows: estimates, or with @p bound lower bounds. */
static inline __attribute__((always_inline)) void sk_measure(const GV_HNSWSketchQuery *q, const uint8_t *const *codes, size_t n,
                                                             int bound, float *out) {
    const GV_HNSWSketch *sk = q->sk;
    SkDots dots = sk_dots_scalar;
#if GV_HAVE_TARGET_AVX2
    if (gv_cpu_has_avx2_fma()) dots = sk_dots_avx2;
#endif
    uint32_t acc[SK_BATCH];
    dots(codes, sk->words, n, q->planes, acc);
    for (size_t i = 0; i < n; ++i) {
        const GV_HNSWSketchRow *r = gv_hnsw_sketch_terms(sk, codes[i]);
        float ip = (2.0f * (q->lo * r->ones + q->step * (float)acc[i]) - q->sum) * r->scale;
        if (bound) ip += r->err * q->qnorm;
        if (q->metric == GV_DISTANCE_EUCLIDEAN) {
            out[i] = r->norm2 + q->q2 - 2.0f * ip;
            continue;
        }
        float dot = ip + q->qcdot + r->cdot - sk->center2, len = q->qlen * r->len;
        out[i] = q->metric == GV_DISTANCE_DOT_PRODUCT ? -dot : len > 0.0f ? 1.0f - dot / len : bound ? -INFINITY : 1.0f;
    }
}

void gv_hnsw_sketch_bounds(const GV_HNSWSketchQuery *q, size_t from, size_t n, float *out) {
    const uint8_t *codes[SK_BATCH];
    for (size_t at = 0; at < n; at += SK_BATCH) {
        size_t m = n - at < SK_BATCH ? n - at : SK_BATCH;
        for (size_t i = 0; i < m; ++i) codes[i] = gv_hnsw_sketch_code(q->sk, from + at + i);
        sk_measure(q, codes, m, 1, out + at);
    }
}

void gv_hnsw_sketch_estimates(const GV_HNSWSketchQuery *q, const uint8_t *const *codes, size_t n, float *out) {
    for (size_t at = 0; at < n; at += SK_BATCH) sk_measure(q, codes + at, n - at < SK_BATCH ? n - at : SK_BATCH, 0, out + at);
}
