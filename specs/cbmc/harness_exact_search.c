#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "index/exact_search.h"
#include "schema/vector.h"

#if defined(__CPROVER__) || defined(__CPROVER)
uint64_t nondet_u64(void);
size_t   nondet_size(void);
float    nondet_float(void);
unsigned char nondet_uchar(void);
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
static unsigned char nondet_uchar(void) { return (unsigned char)(nondet_u64() & 0xFF); }
#  define ASSUME(c) do { if (!(c)) return 0; } while (0)
#endif

#define DIM   2
#define N     3
#define K     2

int main(void) {
    float storage[N][DIM];
    GV_Vector vecs[N];
    GV_Vector *ptrs[N];
    for (unsigned i = 0; i < N; i++) {
        for (unsigned j = 0; j < DIM; j++) {
            storage[i][j] = nondet_float();
            ASSUME(storage[i][j] > -1.0e18f && storage[i][j] < 1.0e18f);
        }
        memset(&vecs[i], 0, sizeof(vecs[i]));
        vecs[i].data = storage[i];
        vecs[i].dimension = DIM;
        ptrs[i] = &vecs[i];
    }

    float qd[DIM];
    for (unsigned j = 0; j < DIM; j++) {
        qd[j] = nondet_float();
        ASSUME(qd[j] > -1.0e18f && qd[j] < 1.0e18f);
    }
    GV_Vector q;
    memset(&q, 0, sizeof(q));
    q.data = qd; q.dimension = DIM;

    GV_SearchResult res[K];
    memset(res, 0, sizeof(res));
    int n = exact_knn_search_vectors(ptrs, N, &q, K, res, GV_DISTANCE_EUCLIDEAN);

    if (n <= 0) return 0;
    assert(n <= K);
    assert((size_t)n <= N);

    for (int i = 0; i < n; i++)
        assert(res[i].id < N);

    for (int i = 1; i < n; i++)
        assert(res[i - 1].distance <= res[i].distance);

    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
            assert(res[i].id != res[j].id);

#if !defined(__CPROVER__) && !defined(__CPROVER)
    float worst = res[n - 1].distance;
    for (unsigned c = 0; c < N; c++) {
        int returned = 0;
        for (int i = 0; i < n; i++)
            if (res[i].id == c) returned = 1;
        if (!returned) {
            float d2 = 0.0f;
            for (unsigned j = 0; j < DIM; j++) {
                float t = storage[c][j] - qd[j];
                d2 += t * t;
            }
            assert(d2 >= worst * worst - 1e-2f);
        }
    }
#endif
    return 0;
}
