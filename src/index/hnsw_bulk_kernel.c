#include "hnsw_bulk.h"
#include "core/config.h"
#include "core/simd_target.h"

#if GV_HAVE_TARGET_AVX2
#include <immintrin.h>
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

void gv_bulk_dots_plain(const uint8_t *const a[GV_BULK_TILE_A], const uint8_t *b, size_t nb, size_t stride,
                        int32_t *out) {
    for (size_t i = 0; i < GV_BULK_TILE_A; ++i) {
        for (size_t j = 0; j < nb; ++j) {
            const uint8_t *x = a[i], *y = b + j * stride;
            int32_t sum = 0;
            for (size_t k = 0; k < stride; ++k) sum += (int32_t)x[k] * (int32_t)y[k];
            out[i * nb + j] = sum;
        }
    }
}

#if GV_HAVE_TARGET_AVX2
/** @brief Sums of the eight lanes of each of @p s[0..3], as four integers at @p out. */
GV_TARGET_AVX2 static inline void bulk_sum4(const __m256i s[4], int32_t *out) {
    __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(s[0], s[1]), _mm256_hadd_epi32(s[2], s[3]));
    _mm_storeu_si128((__m128i *)out, _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)));
}

/** @brief AVX2 ::GV_BulkDots; pairs of products of 7-bit codes fit 16 bits. */
GV_TARGET_AVX2 static void bulk_dots_avx2(const uint8_t *const a[GV_BULK_TILE_A], const uint8_t *b, size_t nb,
                                          size_t stride, int32_t *out) {
    const __m256i one = _mm256_set1_epi16(1);
    for (size_t j = 0; j < nb; j += 4) {
        const uint8_t *y = b + j * stride;
        for (size_t i = 0; i < GV_BULK_TILE_A; ++i) {
            __m256i s[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
            for (size_t k = 0; k < stride; k += 32) {
                __m256i x = _mm256_loadu_si256((const __m256i *)(a[i] + k));
                for (size_t r = 0; r < 4; ++r) {
                    __m256i p = _mm256_maddubs_epi16(x, _mm256_loadu_si256((const __m256i *)(y + r * stride + k)));
                    s[r] = _mm256_add_epi32(s[r], _mm256_madd_epi16(p, one));
                }
            }
            bulk_sum4(s, out + i * nb + j);
        }
    }
}

#if GV_HAVE_TARGET_AVX_VNNI
/** @brief AVX-VNNI ::GV_BulkDots, twelve running sums at a time. */
GV_TARGET_AVX_VNNI static void bulk_dots_vnni(const uint8_t *const a[GV_BULK_TILE_A], const uint8_t *b, size_t nb,
                                              size_t stride, int32_t *out) {
    const uint8_t *a0 = a[0], *a1 = a[1], *a2 = a[2];
    for (size_t j = 0; j < nb; j += 4) {
        const uint8_t *b0 = b + j * stride, *b1 = b0 + stride, *b2 = b1 + stride, *b3 = b2 + stride;
        __m256i s00 = _mm256_setzero_si256(), s01 = s00, s02 = s00, s03 = s00, s10 = s00, s11 = s00, s12 = s00, s13 = s00,
                s20 = s00, s21 = s00, s22 = s00, s23 = s00;
        for (size_t k = 0; k < stride; k += 32) {
            __m256i x0 = _mm256_loadu_si256((const __m256i *)(a0 + k));
            __m256i x1 = _mm256_loadu_si256((const __m256i *)(a1 + k));
            __m256i x2 = _mm256_loadu_si256((const __m256i *)(a2 + k));
            __m256i v = _mm256_loadu_si256((const __m256i *)(b0 + k));
            s00 = _mm256_dpbusd_avx_epi32(s00, x0, v);
            s10 = _mm256_dpbusd_avx_epi32(s10, x1, v);
            s20 = _mm256_dpbusd_avx_epi32(s20, x2, v);
            v = _mm256_loadu_si256((const __m256i *)(b1 + k));
            s01 = _mm256_dpbusd_avx_epi32(s01, x0, v);
            s11 = _mm256_dpbusd_avx_epi32(s11, x1, v);
            s21 = _mm256_dpbusd_avx_epi32(s21, x2, v);
            v = _mm256_loadu_si256((const __m256i *)(b2 + k));
            s02 = _mm256_dpbusd_avx_epi32(s02, x0, v);
            s12 = _mm256_dpbusd_avx_epi32(s12, x1, v);
            s22 = _mm256_dpbusd_avx_epi32(s22, x2, v);
            v = _mm256_loadu_si256((const __m256i *)(b3 + k));
            s03 = _mm256_dpbusd_avx_epi32(s03, x0, v);
            s13 = _mm256_dpbusd_avx_epi32(s13, x1, v);
            s23 = _mm256_dpbusd_avx_epi32(s23, x2, v);
        }
        const __m256i r0[4] = {s00, s01, s02, s03}, r1[4] = {s10, s11, s12, s13}, r2[4] = {s20, s21, s22, s23};
        bulk_sum4(r0, out + j);
        bulk_sum4(r1, out + nb + j);
        bulk_sum4(r2, out + 2 * nb + j);
    }
}
#endif
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
/** @brief NEON ::GV_BulkDots. */
static void bulk_dots_neon(const uint8_t *const a[GV_BULK_TILE_A], const uint8_t *b, size_t nb, size_t stride,
                           int32_t *out) {
    for (size_t j = 0; j < nb; j += 4) {
        const uint8_t *y = b + j * stride;
        uint32x4_t s[GV_BULK_TILE_A][4];
        for (size_t i = 0; i < GV_BULK_TILE_A; ++i)
            for (size_t r = 0; r < 4; ++r) s[i][r] = vdupq_n_u32(0);
        for (size_t k = 0; k < stride; k += 16) {
            uint8x16_t x[GV_BULK_TILE_A] = {vld1q_u8(a[0] + k), vld1q_u8(a[1] + k), vld1q_u8(a[2] + k)};
            for (size_t r = 0; r < 4; ++r) {
                uint8x16_t v = vld1q_u8(y + r * stride + k);
                for (size_t i = 0; i < GV_BULK_TILE_A; ++i) {
#ifdef __ARM_FEATURE_DOTPROD
                    s[i][r] = vdotq_u32(s[i][r], x[i], v);
#else
                    s[i][r] = vpadalq_u16(s[i][r], vmull_u8(vget_low_u8(x[i]), vget_low_u8(v)));
                    s[i][r] = vpadalq_u16(s[i][r], vmull_u8(vget_high_u8(x[i]), vget_high_u8(v)));
#endif
                }
            }
        }
        for (size_t i = 0; i < GV_BULK_TILE_A; ++i)
            for (size_t r = 0; r < 4; ++r) out[i * nb + j + r] = (int32_t)vaddvq_u32(s[i][r]);
    }
}
#endif

GV_BulkDots gv_bulk_dots(void) {
#if GV_HAVE_TARGET_AVX2
#if GV_HAVE_TARGET_AVX_VNNI
    if (gv_cpu_features() & GV_CPU_FEATURE_AVX_VNNI) return bulk_dots_vnni;
#endif
    if (gv_cpu_has_avx2_fma()) return bulk_dots_avx2;
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
    return bulk_dots_neon;
#else
    return gv_bulk_dots_plain;
#endif
}
