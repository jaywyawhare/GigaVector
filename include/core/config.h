#ifndef GIGAVECTOR_GV_CONFIG_H
#define GIGAVECTOR_GV_CONFIG_H

#include <limits.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief CPU feature flags for SIMD support.
 */
typedef enum {
    GV_CPU_FEATURE_NONE = 0,
    GV_CPU_FEATURE_SSE = 1 << 0,
    GV_CPU_FEATURE_SSE2 = 1 << 1,
    GV_CPU_FEATURE_SSE3 = 1 << 2,
    GV_CPU_FEATURE_SSE4_1 = 1 << 3,
    GV_CPU_FEATURE_SSE4_2 = 1 << 4,
    GV_CPU_FEATURE_AVX = 1 << 5,
    GV_CPU_FEATURE_AVX2 = 1 << 6,
    GV_CPU_FEATURE_FMA = 1 << 7,
    GV_CPU_FEATURE_AVX512F = 1 << 8,   /**< Set only when AVX-512 F, BW, DQ and VL are all usable. */
    GV_CPU_FEATURE_NEON = 1 << 9,
    GV_CPU_FEATURE_AVX_VNNI = 1 << 10  /**< VEX-encoded (256-bit) dot products of 8-bit integers. */
} GV_CPUFeature;

/**
 * @brief Detect available CPU features at runtime.
 *
 * @return Bitmask of available CPU features.
 */
unsigned int cpu_detect_features(void);

/**
 * @brief Check if a specific CPU feature is available.
 *
 * @param feature Feature to check.
 * @return 1 if available, 0 otherwise.
 */
int cpu_has_feature(GV_CPUFeature feature);

/**
 * @brief CPU feature bitmask for hot SIMD dispatch, cached per translation unit with relaxed atomics.
 *
 * @return Bitmask of available CPU features.
 */
static inline unsigned int gv_cpu_features(void) {
    static unsigned int cached = UINT_MAX;
    unsigned int f = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (f == UINT_MAX) {
        f = cpu_detect_features();
        __atomic_store_n(&cached, f, __ATOMIC_RELAXED);
    }
    return f;
}

/** @brief 1 when the CPU supports both AVX2 and FMA, else 0. */
static inline int gv_cpu_has_avx2_fma(void) {
    const unsigned int need = GV_CPU_FEATURE_AVX2 | GV_CPU_FEATURE_FMA;
    return (gv_cpu_features() & need) == need;
}

/** @brief Bytes of memory new allocations can use without swapping, within a container's limit; 0 when unknown. */
size_t gv_mem_available(void);

#ifdef __cplusplus
}
#endif

#endif

