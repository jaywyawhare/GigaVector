#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "features/geo.h"

#if defined(__CPROVER__) || defined(__CPROVER)
double __VERIFIER_nondet_double(void);

double sin(double x) {
    (void)x;
    double r = __VERIFIER_nondet_double();
    __CPROVER_assume(r >= -1.0 && r <= 1.0);
    return r;
}
double cos(double x) {
    (void)x;
    double r = __VERIFIER_nondet_double();
    __CPROVER_assume(r >= -1.0 && r <= 1.0);
    return r;
}
double sqrt(double x) {
    double r = __VERIFIER_nondet_double();
    __CPROVER_assume(r >= 0.0);
    __CPROVER_assume(x < 0.0 || r * r <= x + 1e-9);
    return r;
}
double asin(double x) {
    (void)x;
    double r = __VERIFIER_nondet_double();
    __CPROVER_assume(r >= -1.5707963267948966 && r <= 1.5707963267948966);
    return r;
}
#endif

#if defined(__CPROVER__) || defined(__CPROVER)
uint64_t nondet_u64(void);
size_t   nondet_size(void);
float    nondet_float(void);
double   nondet_double(void);
#  define ASSUME(c) __CPROVER_assume(c)
#else
static uint64_t g_seed = 0x9E3779B97F4A7C15ULL;
static uint64_t nondet_u64(void) {
    g_seed ^= g_seed << 13; g_seed ^= g_seed >> 7; g_seed ^= g_seed << 17;
    return g_seed;
}
static size_t nondet_size(void) { return (size_t)(nondet_u64() % 8); }
static float nondet_float(void) {
    return (float)((int)(nondet_u64() % 2000) - 1000) / 100.0f;
}
static double nondet_double(void) { return (double)nondet_float(); }
#  define ASSUME(c) do { if (!(c)) return 0; } while (0)
#endif

#define MAX_KM 20038.0

int main(void) {
    double lat1 = nondet_double(), lng1 = nondet_double();
    double lat2 = nondet_double(), lng2 = nondet_double();
    ASSUME(lat1 >= -90.0 && lat1 <= 90.0);
    ASSUME(lat2 >= -90.0 && lat2 <= 90.0);
    ASSUME(lng1 >= -180.0 && lng1 <= 180.0);
    ASSUME(lng2 >= -180.0 && lng2 <= 180.0);

    double d = geo_distance_km(lat1, lng1, lat2, lng2);

    assert(d == d);
    assert(d >= 0.0);
    assert(d <= MAX_KM + 1.0);

    double r = geo_distance_km(lat2, lng2, lat1, lng1);
    double diff = d - r;
    if (diff < 0) diff = -diff;
    assert(diff < 1e-6);

    double self = geo_distance_km(lat1, lng1, lat1, lng1);
    assert(self == self);
    assert(self < 1e-6);

    return 0;
}
