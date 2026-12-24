#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "features/graph_csr.h"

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

#define N   2
#define NNZ 2

int main(void) {
    size_t   row_ptr[N + 1];
    uint32_t col_idx[NNZ];
    float    val[NNZ];

    row_ptr[0] = 0;
    for (unsigned i = 1; i <= N; i++) {
        size_t step = (size_t)(nondet_u64() % 3);
        row_ptr[i] = row_ptr[i - 1] + step;
        ASSUME(row_ptr[i] <= NNZ);
    }
    for (unsigned e = 0; e < NNZ; e++) {
        col_idx[e] = (uint32_t)(nondet_u64() % N);
        val[e] = nondet_float();
        ASSUME(val[e] > -1.0e9f && val[e] < 1.0e9f);
    }

    GV_CSR m;
    memset(&m, 0, sizeof(m));
    m.n = N;
    m.nnz = row_ptr[N];
    m.row_ptr = row_ptr;
    m.col_idx = col_idx;
    m.val = val;

    for (unsigned i = 0; i < N; i++)
        assert(row_ptr[i] <= row_ptr[i + 1]);
    assert(row_ptr[N] == m.nnz);
    for (size_t e = 0; e < m.nnz; e++)
        assert(col_idx[e] < m.n);

    double x[N], y[N];
    for (unsigned i = 0; i < N; i++) {
        x[i] = (double)nondet_float();
        ASSUME(x[i] > -1.0e9 && x[i] < 1.0e9);
        y[i] = 0.0;
    }
    gv_csr_spmv(&m, x, y);
    for (unsigned i = 0; i < N; i++)
        assert(y[i] == y[i]);

    gv_csr_spmv_transpose(&m, x, y);
    for (unsigned i = 0; i < N; i++)
        assert(y[i] == y[i]);

    double sums[N];
    gv_csr_row_sums(&m, sums);
    for (unsigned i = 0; i < N; i++) {
        double manual = 0.0;
        for (size_t e = row_ptr[i]; e < row_ptr[i + 1]; e++) manual += (double)val[e];
        assert(sums[i] == sums[i]);
        double diff = sums[i] - manual;
        if (diff < 0) diff = -diff;
        assert(diff < 1e-3);
    }
    return 0;
}
