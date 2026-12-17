/**
 * @file config.c
 * @brief Runtime CPU feature detection.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "core/config.h"
#include "core/compat.h"

#ifdef __linux__
#include <sched.h>
#endif

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#  define GV_ARCH_X86 1
#  ifdef _MSC_VER
#    include <intrin.h>
#  endif
#endif

static unsigned int s_features = (unsigned int)-1; /* sentinel: not yet detected */

#ifdef GV_ARCH_X86
static void cpuid(unsigned int leaf, unsigned int subleaf,
                  unsigned int *eax, unsigned int *ebx,
                  unsigned int *ecx, unsigned int *edx) {
#ifdef _MSC_VER
    int regs[4];
    __cpuidex(regs, (int)leaf, (int)subleaf);
    *eax = (unsigned int)regs[0];
    *ebx = (unsigned int)regs[1];
    *ecx = (unsigned int)regs[2];
    *edx = (unsigned int)regs[3];
#else
    __asm__ volatile (
        "cpuid"
        : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
        : "a"(leaf), "c"(subleaf)
    );
#endif
}
#endif /* GV_ARCH_X86 */

unsigned int cpu_detect_features(void) {
    /* Lazily detected once and cached. Accessed atomically so concurrent
     * first-time callers (e.g. parallel searches) don't data-race the cache;
     * detection is idempotent, so a rare concurrent recompute is harmless. */
    unsigned int cached = __atomic_load_n(&s_features, __ATOMIC_ACQUIRE);
    if (cached != (unsigned int)-1) {
        return cached;
    }

    unsigned int features = GV_CPU_FEATURE_NONE;

#ifdef GV_ARCH_X86
    unsigned int eax, ebx, ecx, edx;

    cpuid(1, 0, &eax, &ebx, &ecx, &edx); /* leaf 1 */

    if (edx & (1u << 25)) features |= GV_CPU_FEATURE_SSE;
    if (edx & (1u << 26)) features |= GV_CPU_FEATURE_SSE2;
    if (ecx & (1u <<  0)) features |= GV_CPU_FEATURE_SSE3;
    if (ecx & (1u << 19)) features |= GV_CPU_FEATURE_SSE4_1;
    if (ecx & (1u << 20)) features |= GV_CPU_FEATURE_SSE4_2;

    /* AVX/AVX-512 need OS XSAVE state (XCR0), not just CPUID bits: in WSL2/Hyper-V
     * the CPU may advertise AVX while YMM/ZMM save-restore is not enabled, so
     * executing AVX would SIGILL. Check OSXSAVE, read XCR0 via xgetbv, and only
     * enable a feature if the OS allocated the required extended register state. */
    int osxsave = (ecx & (1u << 27)) != 0;
    uint64_t xcr0 = 0;
    if (osxsave) {
#ifdef _MSC_VER
        xcr0 = _xgetbv(0);
#else
        unsigned int xcr0_lo, xcr0_hi;
        __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
        xcr0 = ((uint64_t)xcr0_hi << 32) | (uint64_t)xcr0_lo;
#endif
    }
    /* XMM (bit 1) + YMM (bit 2) state must both be enabled for AVX/FMA/AVX2. */
    int avx_os = osxsave && ((xcr0 & 0x6u) == 0x6u);
    if ((ecx & (1u << 28)) && avx_os) features |= GV_CPU_FEATURE_AVX;
    if ((ecx & (1u << 12)) && avx_os) features |= GV_CPU_FEATURE_FMA;

    cpuid(0, 0, &eax, &ebx, &ecx, &edx); /* get max leaf */
    if (eax >= 7) {
        cpuid(7, 0, &eax, &ebx, &ecx, &edx);
        if ((ebx & (1u <<  5)) && avx_os) features |= GV_CPU_FEATURE_AVX2;
        /* GV_TARGET_AVX512 code is built for F+BW+DQ+VL, so report AVX512F only when all
         * four are present, plus opmask/ZMM_Hi256/Hi16_ZMM state (XCR0 bits 5-7). */
        const unsigned int avx512_bits = (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);
        if ((ebx & avx512_bits) == avx512_bits && osxsave && ((xcr0 & 0xe6u) == 0xe6u))
            features |= GV_CPU_FEATURE_AVX512F;
    }
#endif /* GV_ARCH_X86 */

#if defined(__aarch64__) && defined(__ARM_NEON)
    features |= GV_CPU_FEATURE_NEON;
#endif

    __atomic_store_n(&s_features, features, __ATOMIC_RELEASE);
    return features;
}

int cpu_has_feature(GV_CPUFeature feature) {
    return (cpu_detect_features() & (unsigned int)feature) != 0;
}

#ifdef __linux__
/** CPUs implied by a cgroup quota of @p quota us per @p period us (rounded up), or 0 when unlimited/invalid. */
static long gv_quota_cpus(long long quota, long long period) {
    if (quota <= 0 || period <= 0) return 0;
    long long n = (quota + period - 1) / period;
    return n > 0 ? (long)n : 1;
}

/** Tightest cgroup v2 cpu.max limit along this process's cgroup path, 0 when none. */
static long gv_cgroup_v2_cpus(void) {
    FILE *f = fopen("/proc/self/cgroup", "r");
    if (!f) return 0;
    char line[4096];
    char rel[4096] = "";
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "0::", 3) == 0) {
            snprintf(rel, sizeof(rel), "%s", line + 3);
            rel[strcspn(rel, "\n")] = '\0';
            break;
        }
    }
    fclose(f);
    long best = 0;
    char path[4200];
    for (;;) {
        snprintf(path, sizeof(path), "/sys/fs/cgroup%s/cpu.max", rel);
        FILE *m = fopen(path, "r");
        if (m) {
            char line[64];
            if (fgets(line, sizeof(line), m) && strncmp(line, "max", 3) != 0) {
                char *end = NULL;
                long long quota = strtoll(line, &end, 10);
                long long period = end != line ? strtoll(end, NULL, 10) : 0;
                long n = gv_quota_cpus(quota, period);
                if (n > 0 && (best == 0 || n < best)) best = n;
            }
            fclose(m);
        }
        char *slash = strrchr(rel, '/');
        if (!slash || rel[0] == '\0') break;
        *slash = '\0';
    }
    return best;
}

/** Read one integer from the file at @p path into @p out; 0 on success, -1 otherwise. */
static int gv_read_ll_file(const char *path, long long *out) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    char line[64];
    int rc = -1;
    if (fgets(line, sizeof(line), f)) {
        char *end = NULL;
        *out = strtoll(line, &end, 10);
        if (end != line) rc = 0;
    }
    fclose(f);
    return rc;
}

/** cgroup v1 CFS quota limit, 0 when none. */
static long gv_cgroup_v1_cpus(void) {
    static const char *const dirs[] = {"/sys/fs/cgroup/cpu", "/sys/fs/cgroup/cpu,cpuacct"};
    for (size_t i = 0; i < sizeof(dirs) / sizeof(dirs[0]); i++) {
        char path[128];
        long long quota = 0, period = 0;
        snprintf(path, sizeof(path), "%s/cpu.cfs_quota_us", dirs[i]);
        if (gv_read_ll_file(path, &quota) != 0) continue;
        snprintf(path, sizeof(path), "%s/cpu.cfs_period_us", dirs[i]);
        if (gv_read_ll_file(path, &period) != 0) continue;
        return gv_quota_cpus(quota, period);
    }
    return 0;
}
#endif

/** Uncached CPU-count probe behind gv_get_cpu_count. */
static long gv_probe_cpu_count(void) {
#ifdef _WIN32
    DWORD n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (n == 0) {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        n = si.dwNumberOfProcessors;
    }
    return n > 0 ? (long)n : 1;
#else
    long ncpu = 0;
#if defined(_SC_NPROCESSORS_ONLN)
    ncpu = sysconf(_SC_NPROCESSORS_ONLN);
#endif
    if (ncpu < 1) ncpu = 1;
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        long aff = (long)CPU_COUNT(&set);
        if (aff > 0 && aff < ncpu) ncpu = aff;
    }
    long quota = gv_cgroup_v2_cpus();
    if (quota == 0) quota = gv_cgroup_v1_cpus();
    if (quota > 0 && quota < ncpu) ncpu = quota;
#endif
    return ncpu;
#endif
}

long gv_get_cpu_count(void) {
    static long s_cpu_count;
    long n = __atomic_load_n(&s_cpu_count, __ATOMIC_RELAXED);
    if (n > 0) return n;
    n = gv_probe_cpu_count();
    if (n < 1) n = 1;
    __atomic_store_n(&s_cpu_count, n, __ATOMIC_RELAXED);
    return n;
}
