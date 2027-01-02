#ifndef GV_BENCH_UTIL_H
#define GV_BENCH_UTIL_H

#include <stdint.h>
#include <time.h>
#ifdef __APPLE__
#include <libproc.h>
#endif

/** @brief Monotonic seconds. */
static inline double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

/** @brief Monotonic milliseconds. */
static inline double now_ms(void) { return now_s() * 1e3; }

/** @brief Monotonic microseconds. */
static inline double now_us(void) { return now_s() * 1e6; }

/** @brief qsort order of doubles, ascending. */
static inline int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/** @brief Next value of the 64-bit xorshift state @p s. */
static inline uint64_t bench_xorshift64(uint64_t *s) {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    return *s;
}

/** @brief Cycles and instructions process @p pid has used; zeros where the system does not say. */
static inline void process_work(int pid, double *cycles, double *instr) {
    *cycles = *instr = 0.0;
#ifdef __APPLE__
    struct rusage_info_v4 r;
    if (proc_pid_rusage(pid, RUSAGE_INFO_V4, (rusage_info_t *)&r) != 0) return;
    *cycles = (double)r.ri_cycles;
    *instr = (double)r.ri_instructions;
#else
    (void)pid;
#endif
}

#endif
