#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "api/grpc.h"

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

#define BUF_BOUND 8

int main(void) {
    size_t len = nondet_size();
    ASSUME(len <= BUF_BOUND);

    uint8_t buf[BUF_BOUND];
    for (size_t i = 0; i < BUF_BOUND; i++) buf[i] = nondet_uchar();

    GV_GrpcMessage msg;
    memset(&msg, 0, sizeof(msg));
    int rc = grpc_decode_frame(buf, len, BUF_BOUND, &msg);

    if (rc == 0) {
        assert(msg.payload_len <= len);
        assert((size_t)msg.length <= BUF_BOUND);
    }
    return 0;
}
