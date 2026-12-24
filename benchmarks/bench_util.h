#ifndef GV_BENCH_UTIL_H
#define GV_BENCH_UTIL_H

#include <stdint.h>
#include <time.h>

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

#endif
