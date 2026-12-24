#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "storage/compression.h"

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

#define IN_MAX  5

int main(void) {
    GV_CompressionConfig cfg;
    compression_config_init(&cfg);
    GV_Compressor *comp = compression_create(&cfg);
    if (!comp) return 0;

    size_t len = nondet_size();
    ASSUME(len <= IN_MAX);

    unsigned char in[IN_MAX];
    for (size_t i = 0; i < IN_MAX; i++) in[i] = nondet_uchar();

    size_t bound = gv_compress_bound(comp, len);
    ASSUME(bound <= 4 * IN_MAX + 64);
    assert(bound >= len);

    unsigned char *cbuf = (unsigned char *)malloc(bound ? bound : 1);
    if (!cbuf) { compression_destroy(comp); return 0; }

    size_t clen = gv_compress(comp, in, len, cbuf, bound);
    if (clen > 0) {
        assert(clen <= bound);

        unsigned char out[IN_MAX];
        size_t dlen = gv_decompress(comp, cbuf, clen, out, IN_MAX);
        if (dlen > 0) {
            assert(dlen == len);
            for (size_t i = 0; i < len; i++)
                assert(out[i] == in[i]);
        }
    }

    unsigned char garbage[IN_MAX];
    for (size_t i = 0; i < IN_MAX; i++) garbage[i] = nondet_uchar();
    unsigned char sink[IN_MAX];
    (void)gv_decompress(comp, garbage, len, sink, IN_MAX);

    free(cbuf);
    compression_destroy(comp);
    return 0;
}
