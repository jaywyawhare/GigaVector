#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "search/mmr.h"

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
#define NCAND 2
#define K     1

int main(void) {
    float qd[DIM];
    for (unsigned j = 0; j < DIM; j++) {
        qd[j] = nondet_float();
        ASSUME(qd[j] > -1.0e18f && qd[j] < 1.0e18f);
    }

    float cand[NCAND * DIM];
    size_t cidx[NCAND];
    float cdist[NCAND];
    for (unsigned i = 0; i < NCAND; i++) {
        for (unsigned j = 0; j < DIM; j++) {
            cand[i * DIM + j] = nondet_float();
            ASSUME(cand[i * DIM + j] > -1.0e18f && cand[i * DIM + j] < 1.0e18f);
        }
        cidx[i] = i;
        cdist[i] = nondet_float();
        ASSUME(cdist[i] == cdist[i] && cdist[i] >= 0.0f && cdist[i] <= 100.0f);
    }

    GV_MMRConfig cfg;
    mmr_config_init(&cfg);

    GV_MMRResult out[K];
    memset(out, 0, sizeof(out));
    int n = mmr_rerank(qd, DIM, cand, cidx, cdist, NCAND, K, &cfg, out);

    if (n <= 0) return 0;

    assert(n <= K);

    for (int i = 0; i < n; i++) {
        int found = 0;
        for (unsigned c = 0; c < NCAND; c++)
            if (out[i].index == cidx[c]) found = 1;
        assert(found);

        assert(out[i].score == out[i].score);
        assert(out[i].relevance == out[i].relevance);
        assert(out[i].diversity == out[i].diversity);
    }

    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
            assert(out[i].index != out[j].index);

    for (int i = 1; i < n; i++)
        assert(out[i - 1].score >= out[i].score - 1e-3f);

    return 0;
}
