#ifndef GV_SIMD_TARGET_H
#define GV_SIMD_TARGET_H

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define GV_HAVE_TARGET_AVX2   1
#define GV_HAVE_TARGET_AVX512 1
#define GV_HAVE_TARGET_SSE42  1
#define GV_TARGET_AVX2   __attribute__((target("avx2,fma")))
#define GV_TARGET_AVX512 __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")))
#define GV_TARGET_SSE42  __attribute__((target("sse4.2,popcnt")))
#else
#define GV_HAVE_TARGET_AVX2   0
#define GV_HAVE_TARGET_AVX512 0
#define GV_HAVE_TARGET_SSE42  0
#define GV_TARGET_AVX2
#define GV_TARGET_AVX512
#define GV_TARGET_SSE42
#endif

#endif
