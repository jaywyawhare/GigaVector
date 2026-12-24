#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "core/types.h"
#include "index/hnsw.h"
#include "storage/soa_storage.h"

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

#define DIM 2
#define N   4
#define K   3

int main(void) {
    GV_SoAStorage *st = soa_storage_create(DIM, N);
    if (!st) return 0;

    GV_HNSWConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.M = 2;
    cfg.efConstruction = 4;
    cfg.maxLevel = 2;
    cfg.distance_type = GV_DISTANCE_EUCLIDEAN;

    void *ix = gv_hnsw_create(DIM, &cfg, st);
    if (!ix) { soa_storage_destroy(st); return 0; }

    unsigned inserted = 0;
    for (unsigned i = 0; i < N; i++) {
        float v[DIM];
        for (unsigned j = 0; j < DIM; j++) {
            v[j] = nondet_float();
            ASSUME(v[j] == v[j]);
        }
        if (gv_hnsw_insert_raw(ix, v, DIM) == 0) inserted++;
    }
    if (inserted == 0) { soa_storage_destroy(st); return 0; }

    float qd[DIM];
    for (unsigned j = 0; j < DIM; j++) {
        qd[j] = nondet_float();
        ASSUME(qd[j] == qd[j]);
    }
    GV_Vector q;
    memset(&q, 0, sizeof(q));
    q.data = qd; q.dimension = DIM;

    GV_SearchResult res[K];
    memset(res, 0, sizeof(res));
    int n = gv_hnsw_search(ix, &q, K, res, GV_DISTANCE_EUCLIDEAN, NULL, NULL);

    if (n > 0) {
        assert(n <= K);
        assert((unsigned)n <= inserted);

        for (int i = 0; i < n; i++) {
            assert(res[i].id < inserted);
            assert(res[i].distance == res[i].distance);
            assert(res[i].distance >= 0.0f);
        }
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++)
                assert(res[i].id != res[j].id);
        for (int i = 1; i < n; i++)
            assert(res[i - 1].distance <= res[i].distance + 1e-4f);
    }

    soa_storage_destroy(st);
    return 0;
}
