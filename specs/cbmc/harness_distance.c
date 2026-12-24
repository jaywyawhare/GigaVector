#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "search/distance.h"
#include "schema/vector.h"

#if defined(__CPROVER__) || defined(__CPROVER)
uint64_t nondet_u64(void);
float    nondet_float(void);
size_t   nondet_size(void);
unsigned char nondet_uchar(void);
#  define ASSUME(c) __CPROVER_assume(c)
#else
static uint64_t g_seed = 0x9E3779B97F4A7C15ULL;
static uint64_t nondet_u64(void) {
    g_seed ^= g_seed << 13; g_seed ^= g_seed >> 7; g_seed ^= g_seed << 17;
    return g_seed;
}
static float nondet_float(void) {
    return (float)((int)(nondet_u64() % 2000) - 1000) / 100.0f;
}
static size_t nondet_size(void) { return (size_t)(nondet_u64() % 8); }
static unsigned char nondet_uchar(void) { return (unsigned char)(nondet_u64() & 0xFF); }
#  define ASSUME(c) do { if (!(c)) return 0; } while (0)
#endif

#define DIM 4
#define EPS 1e-3f

static int close_enough(float a, float b) {
    if (isnan(a) && isnan(b)) return 1;
    float d = a - b;
    if (d < 0) d = -d;
    float scale = (a < 0 ? -a : a) + (b < 0 ? -b : b) + 1.0f;
    return d <= EPS * scale;
}

int main(void) {
    float da[DIM], db[DIM];
    for (unsigned i = 0; i < DIM; i++) {
        da[i] = nondet_float();
        db[i] = nondet_float();
        ASSUME(da[i] > -1.0e18f && da[i] < 1.0e18f);
        ASSUME(db[i] > -1.0e18f && db[i] < 1.0e18f);
    }

    GV_Vector a, b;
    memset(&a, 0, sizeof(a));
    memset(&b, 0, sizeof(b));
    a.data = da; a.dimension = DIM;
    b.data = db; b.dimension = DIM;

    const GV_DistanceType types[] = {
        GV_DISTANCE_EUCLIDEAN, GV_DISTANCE_DOT_PRODUCT, GV_DISTANCE_MANHATTAN,
    };

    for (unsigned t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
        float fast = distance(&a, &b, types[t]);
        float ref  = distance_scalar(&a, &b, types[t]);
        assert(close_enough(fast, ref));
    }

    float self = distance(&a, &a, GV_DISTANCE_EUCLIDEAN);
    assert(self >= -EPS);
    assert(close_enough(self, 0.0f));

    float ab = distance(&a, &b, GV_DISTANCE_EUCLIDEAN);
    float ba = distance(&b, &a, GV_DISTANCE_EUCLIDEAN);
    assert(close_enough(ab, ba));

    return 0;
}
