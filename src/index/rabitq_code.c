/**
 * @file rabitq_code.c
 * @brief 1-bit RaBitQ encoding and the 32-codes-at-a-time scan kernels.
 */

#include "index/rabitq_code.h"

#include <math.h>
#include <string.h>

#include "core/config.h"
#include "core/memory.h"
#include "core/simd_target.h"
#include "core/utils.h"

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define RBQ_NEON 1
#elif GV_HAVE_TARGET_AVX2
#include <immintrin.h>
#endif

#define RBQ_ROUNDS     4u
#define RBQ_EPSILON    1.9f
#define RBQ_SUM_GROUPS 256u
#define RBQ_ROUND_SLACK 1e-5f

#if !defined(RBQ_NEON) && GV_HAVE_TARGET_AVX2
#define RBQ_AVX2 1
#else
#define RBQ_AVX2 0
#endif
#define RBQ_INLINE static inline __attribute__((always_inline))

struct GV_RbqCodec {
    size_t dim;
    size_t bits;
    size_t span;
    uint64_t seed;
    float *signs;
};

/** Entry k of row j is all ones when bit j of k is set. */
static const uint8_t rbq_bit_mask[4][16] = {
    { 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255 },
    { 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255 },
    { 0, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 0, 255, 255, 255, 255 },
    { 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255 }
};

GV_RbqCodec *gv_rbq_codec_create(size_t dim, uint64_t seed) {
    if (dim == 0 || dim > SIZE_MAX / 64 / sizeof(float)) return NULL;
    GV_RbqCodec *c = (GV_RbqCodec *)gv_calloc(1, sizeof(*c));
    if (!c) return NULL;
    c->dim = dim;
    c->seed = seed;
    c->bits = (dim + 63) / 64 * 64;
    c->span = 64;
    while (c->span * 2 <= c->bits) c->span *= 2;
    c->signs = (float *)gv_alloc(RBQ_ROUNDS * c->bits * sizeof(float));
    if (!c->signs) {
        gv_free(c);
        return NULL;
    }
    for (size_t i = 0; i < RBQ_ROUNDS * c->bits; i++) c->signs[i] = (gv_mix64(seed + i * 0x9e3779b97f4a7c15ull) >> 63) ? 1.0f : -1.0f;
    return c;
}

void gv_rbq_codec_destroy(GV_RbqCodec *codec) {
    if (!codec) return;
    gv_free(codec->signs);
    gv_free(codec);
}

size_t gv_rbq_bits(const GV_RbqCodec *codec) { return codec->bits; }

uint64_t gv_rbq_seed(const GV_RbqCodec *codec) { return codec->seed; }

/** @brief Orthonormal Walsh-Hadamard transform of @p n (a power of two, at least 64) floats. */
RBQ_INLINE void rbq_wht(float *restrict x, size_t n) {
    float inv = 1.0f / sqrtf((float)n);
    for (size_t i = 0; i < n; i += 8) {
        float a[8], b[8];
        for (size_t j = 0; j < 4; j++) {
            a[j] = x[i + j] + x[i + j + 4];
            a[j + 4] = x[i + j] - x[i + j + 4];
        }
        for (size_t j = 0; j < 8; j++) b[j] = (j & 2) ? a[j - 2] - a[j] : a[j] + a[j + 2];
        for (size_t j = 0; j < 8; j++) x[i + j] = ((j & 1) ? b[j - 1] - b[j] : b[j] + b[j + 1]) * inv;
    }
    size_t len = 8;
    for (; len * 4 <= n; len *= 4) {
        for (size_t i = 0; i < n; i += len * 4) {
            float *restrict p0 = x + i, *restrict p1 = p0 + len, *restrict p2 = p1 + len, *restrict p3 = p2 + len;
            for (size_t j = 0; j < len; j++) {
                float s0 = p0[j] + p1[j], d0 = p0[j] - p1[j], s1 = p2[j] + p3[j], d1 = p2[j] - p3[j];
                p0[j] = s0 + s1;
                p1[j] = d0 + d1;
                p2[j] = s0 - s1;
                p3[j] = d0 - d1;
            }
        }
    }
    if (len < n) {
        float *restrict lo = x, *restrict hi = x + len;
        for (size_t j = 0; j < len; j++) {
            float u = lo[j], v = hi[j];
            lo[j] = u + v;
            hi[j] = u - v;
        }
    }
}

RBQ_INLINE void rbq_rotate_body(const GV_RbqCodec *codec, float *restrict out) {
    size_t n = codec->bits, span = codec->span, half = n / 2;
    for (size_t r = 0; r < RBQ_ROUNDS; r++) {
        const float *restrict sg = codec->signs + r * n;
        for (size_t i = 0; i < n; i++) out[i] *= sg[i];
        rbq_wht((r & 1) ? out + (n - span) : out, span);
        if (span == n) continue;
        float *restrict a = out, *restrict b = out + half;
        for (size_t i = 0; i < half; i++) {
            float u = a[i], v = b[i];
            a[i] = (u + v) * 0.70710678f;
            b[i] = (u - v) * 0.70710678f;
        }
    }
}

typedef float RbqF8 __attribute__((vector_size(32)));
typedef int32_t RbqI8 __attribute__((vector_size(32)));
typedef uint8_t RbqB16 __attribute__((vector_size(16)));

/** @brief Sum of the eight lanes. */
RBQ_INLINE float rbq_hsum(const RbqF8 *v) {
    const RbqF8 x = *v;
    return ((x[0] + x[4]) + (x[1] + x[5])) + ((x[2] + x[6]) + (x[3] + x[7]));
}

/** @brief Residual sums (squares, magnitudes, squares of the vector) and sign bits of a rotated vector. */
RBQ_INLINE void rbq_encode_body(const float *v, const float *c, size_t n, uint8_t *code, float out[3]) {
    const RbqI8 bits = { 1, 2, 4, 8, 16, 32, 64, 128 }, abs_mask = (RbqI8){ 0 } + INT32_MAX;
    const RbqF8 zero = { 0 };
    RbqF8 r2 = zero, mag = zero, n2 = zero;
    for (size_t b = 0; b < n / 8; b++) {
        RbqF8 x, y;
        memcpy(&x, v + b * 8, sizeof(x));
        memcpy(&y, c + b * 8, sizeof(y));
        RbqF8 r = x - y;
        r2 += r * r;
        n2 += x * x;
        mag += (RbqF8)((RbqI8)r & abs_mask);
        RbqI8 set = (RbqI8)(r >= zero) & bits;
        code[b] = (uint8_t)((set[0] | set[1] | set[2] | set[3]) | (set[4] | set[5] | set[6] | set[7]));
    }
    out[0] = rbq_hsum(&r2);
    out[1] = rbq_hsum(&mag);
    out[2] = rbq_hsum(&n2);
}

/** @brief Residual, its sums, and the per-group tables of integer partial sums. */
RBQ_INLINE void rbq_center_body(GV_RbqQuery *q, size_t n, const float *v, const float *c) {
    const RbqI8 abs_mask = (RbqI8){ 0 } + INT32_MAX;
    const RbqF8 zero = { 0 };
    RbqF8 d2 = zero, sum = zero, top = zero;
    for (size_t i = 0; i < n; i += 8) {
        RbqF8 x, y;
        memcpy(&x, v + i, sizeof(x));
        memcpy(&y, c + i, sizeof(y));
        x -= y;
        memcpy(q->residual + i, &x, sizeof(x));
        d2 += x * x;
        sum += x;
        RbqF8 m = (RbqF8)((RbqI8)x & abs_mask);
        RbqI8 more = (RbqI8)(m > top);
        top = (RbqF8)(((RbqI8)m & more) | ((RbqI8)top & ~more));
    }
    float max = 0.0f;
    for (size_t j = 0; j < 8; j++) max = top[j] > max ? top[j] : max;
    q->dist2 = rbq_hsum(&d2);
    q->sum = rbq_hsum(&sum);
    q->delta = max / 63.0f;
    const RbqF8 scale = zero + (max > 0.0f ? 63.0f / max : 0.0f), half = zero + 64.5f;
    RbqB16 mask[4];
    memcpy(mask, rbq_bit_mask, sizeof(mask));
    int32_t low = 0;
    for (size_t g = 0; g < n / 4; g += 2) {
        RbqF8 x;
        memcpy(&x, q->residual + g * 4, sizeof(x));
        RbqI8 s = __builtin_convertvector(x * scale + half, RbqI8) - 64;
        RbqI8 neg = -(s & (RbqI8)(s < 0));
        for (size_t h = 0; h < 8; h += 4) {
            int32_t off = neg[h] + neg[h + 1] + neg[h + 2] + neg[h + 3];
            RbqB16 t = (RbqB16){ 0 } + (uint8_t)off;
            t += ((RbqB16){ 0 } + (uint8_t)s[h]) & mask[0];
            t += ((RbqB16){ 0 } + (uint8_t)s[h + 1]) & mask[1];
            t += ((RbqB16){ 0 } + (uint8_t)s[h + 2]) & mask[2];
            t += ((RbqB16){ 0 } + (uint8_t)s[h + 3]) & mask[3];
            memcpy(q->lut + (g + h / 4) * 16, &t, sizeof(t));
            low += off;
        }
    }
    q->bias = -(float)low * q->delta;
}

#if RBQ_AVX2
GV_TARGET_AVX2 static void rbq_rotate_avx2(const GV_RbqCodec *codec, float *out) { rbq_rotate_body(codec, out); }
GV_TARGET_AVX2 static void rbq_encode_avx2(const float *v, const float *c, size_t n, uint8_t *code, float out[3]) {
    rbq_encode_body(v, c, n, code, out);
}
GV_TARGET_AVX2 static void rbq_center_avx2(GV_RbqQuery *q, size_t n, const float *v, const float *c) {
    rbq_center_body(q, n, v, c);
}
#define RBQ_DISPATCH(avx2_call, body_call)          \
    do {                                            \
        if (gv_cpu_has_avx2_fma()) avx2_call;       \
        else body_call;                             \
    } while (0)
#else
#define RBQ_DISPATCH(avx2_call, body_call) body_call
#endif

void gv_rbq_rotate(const GV_RbqCodec *codec, const float *in, float *out) {
    memcpy(out, in, codec->dim * sizeof(float));
    memset(out + codec->dim, 0, (codec->bits - codec->dim) * sizeof(float));
    RBQ_DISPATCH(rbq_rotate_avx2(codec, out), rbq_rotate_body(codec, out));
}

void gv_rbq_encode(const GV_RbqCodec *codec, const float *rot_vec, const float *rot_centroid, uint8_t *code,
                   GV_RbqFactor *factor) {
    size_t n = codec->bits;
    float s[3];
    RBQ_DISPATCH(rbq_encode_avx2(rot_vec, rot_centroid, n, code, s), rbq_encode_body(rot_vec, rot_centroid, n, code, s));
    float r2 = s[0], mag = s[1];
    *factor = (GV_RbqFactor){ .add = r2, .rescale = 0.0f, .err = 0.0f, .norm = sqrtf(s[2]) };
    if (!(mag > 0.0f) || !(r2 > 0.0f)) return;
    float x0 = mag / sqrtf(r2 * (float)n);
    float tail = (1.0f - x0 * x0) / (x0 * x0 * (float)(n - 1));
    factor->rescale = -2.0f * r2 / mag;
    factor->err = 2.0f * sqrtf(r2) * RBQ_EPSILON * sqrtf(tail > 0.0f ? tail : 0.0f);
}

size_t gv_rbq_codes_size(size_t bits, size_t n) {
    size_t tail = n % GV_RBQ_BLOCK;
    if (tail >= GV_RBQ_TAIL_PACK) tail = GV_RBQ_BLOCK;
    return (n - n % GV_RBQ_BLOCK + tail) * (bits / 8);
}

/** @brief Codes of @p n stored in packed blocks; the rest are stored one after another. */
static size_t rbq_packed_count(size_t n) {
    return n % GV_RBQ_BLOCK >= GV_RBQ_TAIL_PACK ? n : n - n % GV_RBQ_BLOCK;
}

void gv_rbq_pack(size_t bits, const uint8_t *codes, size_t n, uint8_t *out) {
    size_t bytes = bits / 8, packed = rbq_packed_count(n);
    memset(out, 0, gv_rbq_codes_size(bits, n));
    for (size_t i = 0; i < packed; i++) {
        uint8_t *blk = out + i / GV_RBQ_BLOCK * GV_RBQ_BLOCK * bytes;
        size_t slot = i % GV_RBQ_BLOCK, at = slot & 15;
        unsigned shift = slot < 16 ? 0 : 4;
        const uint8_t *c = codes + i * bytes;
        for (size_t b = 0; b < bytes; b++) {
            blk[b * 32 + at] |= (uint8_t)((c[b] & 15u) << shift);
            blk[b * 32 + 16 + at] |= (uint8_t)((c[b] >> 4) << shift);
        }
    }
    if (packed < n) memcpy(out + packed * bytes, codes + packed * bytes, (n - packed) * bytes);
}

void gv_rbq_unpack(size_t bits, const uint8_t *packed, size_t n, size_t i, uint8_t *code) {
    size_t bytes = bits / 8;
    if (i >= rbq_packed_count(n)) {
        memcpy(code, packed + i * bytes, bytes);
        return;
    }
    const uint8_t *blk = packed + i / GV_RBQ_BLOCK * GV_RBQ_BLOCK * bytes;
    size_t slot = i % GV_RBQ_BLOCK, at = slot & 15;
    unsigned shift = slot < 16 ? 0 : 4;
    for (size_t b = 0; b < bytes; b++) {
        code[b] = (uint8_t)(((blk[b * 32 + at] >> shift) & 15u) | (((blk[b * 32 + 16 + at] >> shift) & 15u) << 4));
    }
}

int gv_rbq_query_init(GV_RbqQuery *q, const GV_RbqCodec *codec) {
    memset(q, 0, sizeof(*q));
    q->base = gv_alloc(codec->bits * sizeof(float) + codec->bits / 4 * 16 + 64);
    if (!q->base) return -1;
    q->residual = (float *)(((uintptr_t)q->base + 63) & ~(uintptr_t)63);
    q->lut = (uint8_t *)(q->residual + codec->bits);
    return 0;
}

void gv_rbq_query_free(GV_RbqQuery *q) {
    gv_free(q->base);
    memset(q, 0, sizeof(*q));
}

void gv_rbq_query_center(GV_RbqQuery *q, const GV_RbqCodec *codec, const float *rot_query, const float *rot_centroid) {
    RBQ_DISPATCH(rbq_center_avx2(q, codec->bits, rot_query, rot_centroid),
                 rbq_center_body(q, codec->bits, rot_query, rot_centroid));
}

/** @brief Turn table sums into estimates and lower bounds. */
RBQ_INLINE void rbq_finish(const GV_RbqQuery *q, const uint32_t *restrict sums,
                           const GV_RbqFactor *restrict f, size_t n, float *restrict est,
                           float *restrict low) {
    float two_delta = 2.0f * q->delta, base = 2.0f * q->bias - q->sum, d2 = q->dist2, d = sqrtf(d2);
    for (size_t i = 0; i < n; i++) {
        float e = f[i].add + d2 + f[i].rescale * (two_delta * (float)sums[i] + base);
        est[i] = e;
        low[i] = e - f[i].err * d - RBQ_ROUND_SLACK * (f[i].add + d2);
    }
}

/** @brief Table sums of codes stored one after another. */
static void rbq_sums_plain(const uint8_t *lut, size_t bytes, const uint8_t *codes, size_t n, uint32_t *sums) {
    for (size_t i = 0; i < n; i++) {
        const uint8_t *c = codes + i * bytes;
        uint32_t s = 0;
        for (size_t b = 0; b < bytes; b++) s += lut[b * 32 + (c[b] & 15u)] + lut[b * 32 + 16 + (c[b] >> 4)];
        sums[i] = s;
    }
}

/** @brief Table sums of one packed block. */
static void rbq_sums_block_scalar(const uint8_t *lut, size_t groups, const uint8_t *blk, uint32_t *sums) {
    memset(sums, 0, GV_RBQ_BLOCK * sizeof(uint32_t));
    for (size_t g = 0; g < groups; g++) {
        for (size_t i = 0; i < 16; i++) {
            sums[i] += lut[g * 16 + (blk[g * 16 + i] & 15u)];
            sums[i + 16] += lut[g * 16 + (blk[g * 16 + i] >> 4)];
        }
    }
}

#ifdef RBQ_NEON
/** @brief rbq_sums_block_scalar with NEON table lookups. */
static void rbq_sums_block(const uint8_t *lut, size_t groups, const uint8_t *blk, uint32_t *sums) {
    const uint8x16_t low4 = vdupq_n_u8(15);
    uint32x4_t total[8];
    for (int i = 0; i < 8; i++) total[i] = vdupq_n_u32(0);
    for (size_t at = 0; at < groups; at += RBQ_SUM_GROUPS) {
        size_t end = at + RBQ_SUM_GROUPS < groups ? at + RBQ_SUM_GROUPS : groups;
        uint16x8_t a0 = vdupq_n_u16(0), a1 = a0, a2 = a0, a3 = a0;
        for (size_t g = at; g < end; g++) {
            uint8x16_t t = vld1q_u8(lut + g * 16), c = vld1q_u8(blk + g * 16);
            uint8x16_t x = vqtbl1q_u8(t, vandq_u8(c, low4)), y = vqtbl1q_u8(t, vshrq_n_u8(c, 4));
            a0 = vaddw_u8(a0, vget_low_u8(x));
            a1 = vaddw_high_u8(a1, x);
            a2 = vaddw_u8(a2, vget_low_u8(y));
            a3 = vaddw_high_u8(a3, y);
        }
        uint16x8_t a[4] = { a0, a1, a2, a3 };
        for (int i = 0; i < 4; i++) {
            total[i * 2] = vaddw_u16(total[i * 2], vget_low_u16(a[i]));
            total[i * 2 + 1] = vaddw_high_u16(total[i * 2 + 1], a[i]);
        }
    }
    for (int i = 0; i < 8; i++) vst1q_u32(sums + i * 4, total[i]);
}
#elif RBQ_AVX2
/** @brief rbq_sums_block_scalar with AVX2 shuffles, two groups per step. */
GV_TARGET_AVX2 static void rbq_sums_block_avx2(const uint8_t *lut, size_t groups, const uint8_t *blk, uint32_t *sums) {
    const __m256i low4 = _mm256_set1_epi8(15);
    __m256i total[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(),
                         _mm256_setzero_si256() };
    for (size_t at = 0; at < groups; at += RBQ_SUM_GROUPS) {
        size_t end = at + RBQ_SUM_GROUPS < groups ? at + RBQ_SUM_GROUPS : groups;
        __m256i even0 = _mm256_setzero_si256(), odd0 = even0, even1 = even0, odd1 = even0;
        for (size_t g = at; g < end; g += 2) {
            __m256i t = _mm256_loadu_si256((const __m256i *)(lut + g * 16));
            __m256i c = _mm256_loadu_si256((const __m256i *)(blk + g * 16));
            __m256i x = _mm256_shuffle_epi8(t, _mm256_and_si256(c, low4));
            __m256i y = _mm256_shuffle_epi8(t, _mm256_and_si256(_mm256_srli_epi16(c, 4), low4));
            even0 = _mm256_add_epi16(even0, x);
            odd0 = _mm256_add_epi16(odd0, _mm256_srli_epi16(x, 8));
            even1 = _mm256_add_epi16(even1, y);
            odd1 = _mm256_add_epi16(odd1, _mm256_srli_epi16(y, 8));
        }
        even0 = _mm256_sub_epi16(even0, _mm256_slli_epi16(odd0, 8));
        even1 = _mm256_sub_epi16(even1, _mm256_slli_epi16(odd1, 8));
        __m128i e0 = _mm_add_epi16(_mm256_castsi256_si128(even0), _mm256_extracti128_si256(even0, 1));
        __m128i o0 = _mm_add_epi16(_mm256_castsi256_si128(odd0), _mm256_extracti128_si256(odd0, 1));
        __m128i e1 = _mm_add_epi16(_mm256_castsi256_si128(even1), _mm256_extracti128_si256(even1, 1));
        __m128i o1 = _mm_add_epi16(_mm256_castsi256_si128(odd1), _mm256_extracti128_si256(odd1, 1));
        total[0] = _mm256_add_epi32(total[0], _mm256_cvtepu16_epi32(_mm_unpacklo_epi16(e0, o0)));
        total[1] = _mm256_add_epi32(total[1], _mm256_cvtepu16_epi32(_mm_unpackhi_epi16(e0, o0)));
        total[2] = _mm256_add_epi32(total[2], _mm256_cvtepu16_epi32(_mm_unpacklo_epi16(e1, o1)));
        total[3] = _mm256_add_epi32(total[3], _mm256_cvtepu16_epi32(_mm_unpackhi_epi16(e1, o1)));
    }
    for (int i = 0; i < 4; i++) _mm256_storeu_si256((__m256i *)(sums + i * 8), total[i]);
}

GV_TARGET_AVX2 static void rbq_finish_avx2(const GV_RbqQuery *q, const uint32_t *sums, const GV_RbqFactor *f,
                                           size_t n, float *est, float *low) {
    rbq_finish(q, sums, f, n, est, low);
}
#endif

/** @brief Scan with the SIMD kernels when @p simd is set and the CPU has them. */
static void rbq_scan(const GV_RbqQuery *q, size_t bits, const uint8_t *packed, const GV_RbqFactor *factors, size_t n,
                     float *est, float *low, int simd) {
    size_t bytes = bits / 8, end = rbq_packed_count(n);
    uint32_t sums[GV_RBQ_BLOCK];
#if RBQ_AVX2
    if (simd) simd = gv_cpu_has_avx2_fma();
#endif
    for (size_t i = 0; i < n; i += GV_RBQ_BLOCK) {
        size_t m = n - i < GV_RBQ_BLOCK ? n - i : GV_RBQ_BLOCK;
        const uint8_t *blk = packed + i * bytes;
        if (i >= end) rbq_sums_plain(q->lut, bytes, blk, m, sums);
#ifdef RBQ_NEON
        else if (simd) rbq_sums_block(q->lut, bits / 4, blk, sums);
#elif RBQ_AVX2
        else if (simd) rbq_sums_block_avx2(q->lut, bits / 4, blk, sums);
#endif
        else rbq_sums_block_scalar(q->lut, bits / 4, blk, sums);
#if RBQ_AVX2
        if (simd) {
            rbq_finish_avx2(q, sums, factors + i, m, est + i, low + i);
            continue;
        }
#endif
        rbq_finish(q, sums, factors + i, m, est + i, low + i);
    }
}

void gv_rbq_scan(const GV_RbqQuery *q, size_t bits, const uint8_t *packed, const GV_RbqFactor *factors, size_t n,
                 float *est, float *low) {
    rbq_scan(q, bits, packed, factors, n, est, low, 1);
}

void gv_rbq_scan_scalar(const GV_RbqQuery *q, size_t bits, const uint8_t *packed, const GV_RbqFactor *factors,
                        size_t n, float *est, float *low) {
    rbq_scan(q, bits, packed, factors, n, est, low, 0);
}
