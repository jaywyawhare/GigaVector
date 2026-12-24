#include <stddef.h>
#include <stdint.h>

#include "core/crc32.h"
#include "core/utils.h"

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)) && \
    !defined(__CPROVER__)
#include <immintrin.h>
#define GV_CRC32_CLMUL 1

/** @brief Fold whole 16-byte blocks of @p p (len >= 64, multiple of 16) into @p crc with carry-less multiply. */
__attribute__((target("pclmul,sse4.1")))
static uint32_t crc32_clmul(uint32_t crc, const uint8_t *p, size_t len) {
    const __m128i k12 = _mm_set_epi64x(0x1c6e41596LL, 0x154442bd4LL);
    const __m128i k34 = _mm_set_epi64x(0x0ccaa009eLL, 0x1751997d0LL);
    const __m128i k5 = _mm_set_epi64x(0, 0x163cd6124LL);
    const __m128i poly = _mm_set_epi64x(0x1f7011641LL, 0x1db710641LL);
    const __m128i mask32 = _mm_set_epi32(0, 0, 0, -1);

    __m128i x1 = _mm_loadu_si128((const __m128i *)p);
    __m128i x2 = _mm_loadu_si128((const __m128i *)(p + 16));
    __m128i x3 = _mm_loadu_si128((const __m128i *)(p + 32));
    __m128i x4 = _mm_loadu_si128((const __m128i *)(p + 48));
    x1 = _mm_xor_si128(x1, _mm_cvtsi32_si128((int)crc));
    p += 64;
    len -= 64;

    while (len >= 64) {
#define GV_FOLD(x, off)                                                                      \
    x = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x, k12, 0x00),                     \
                                    _mm_clmulepi64_si128(x, k12, 0x11)),                    \
                      _mm_loadu_si128((const __m128i *)(p + (off))))
        GV_FOLD(x1, 0);
        GV_FOLD(x2, 16);
        GV_FOLD(x3, 32);
        GV_FOLD(x4, 48);
#undef GV_FOLD
        p += 64;
        len -= 64;
    }

#define GV_FOLD34(x, next) \
    _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x, k34, 0x00), _mm_clmulepi64_si128(x, k34, 0x11)), next)
    x1 = GV_FOLD34(x1, x2);
    x1 = GV_FOLD34(x1, x3);
    x1 = GV_FOLD34(x1, x4);
    while (len >= 16) {
        x1 = GV_FOLD34(x1, _mm_loadu_si128((const __m128i *)p));
        p += 16;
        len -= 16;
    }
#undef GV_FOLD34

    x1 = _mm_xor_si128(_mm_clmulepi64_si128(x1, k34, 0x10), _mm_srli_si128(x1, 8));
    x1 = _mm_xor_si128(_mm_clmulepi64_si128(_mm_and_si128(x1, mask32), k5, 0x00), _mm_srli_si128(x1, 4));
    __m128i t = _mm_clmulepi64_si128(_mm_and_si128(x1, mask32), poly, 0x10);
    t = _mm_clmulepi64_si128(_mm_and_si128(t, mask32), poly, 0x00);
    return (uint32_t)_mm_extract_epi32(_mm_xor_si128(t, x1), 1);
}
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32) && !defined(__CPROVER__)
#include <arm_acle.h>
#include <string.h>
#define GV_CRC32_ARM 1

/** @brief Fold whole 8-byte words of @p p into @p crc with the CRC32 instructions. */
static uint32_t crc32_arm(uint32_t crc, const uint8_t *p, size_t len) {
    for (; len >= 8; p += 8, len -= 8) {
        uint64_t w;
        memcpy(&w, p, 8);
        crc = __crc32d(crc, w);
    }
    return crc;
}
#endif

uint32_t gv_crc32_update_bulk(uint32_t crc, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
#ifdef GV_CRC32_CLMUL
    if (len >= 64 && __builtin_cpu_supports("pclmul") && __builtin_cpu_supports("sse4.1")) {
        size_t whole = len & ~(size_t)15;
        crc = crc32_clmul(crc, p, whole);
        p += whole;
        len -= whole;
    }
#endif
#ifdef GV_CRC32_ARM
    size_t words = len & ~(size_t)7;
    crc = crc32_arm(crc, p, words);
    p += words;
    len -= words;
#endif
    return gv_crc32_update(crc, p, len);
}
