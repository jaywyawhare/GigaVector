#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "core/crc32.h"
#include "core/utils.h"

#define ASSERT(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL: %s\n", msg); \
            return -1; \
        } \
    } while (0)

/** Every length and alignment up to a few blocks gives the table CRC, from any seed. */
static int test_bulk_matches_table(void) {
    enum { N = 4096 };
    static uint8_t buf[N + 64];
    uint32_t x = 12345u;
    for (size_t i = 0; i < sizeof(buf); i++) buf[i] = (uint8_t)(gv_xorshift32(&x) >> 24);
    for (size_t off = 0; off < 16; off++) {
        for (size_t len = 0; len <= 600; len++) {
            uint32_t seed = gv_xorshift32(&x);
            ASSERT(gv_crc32_update_bulk(seed, buf + off, len) == gv_crc32_update(seed, buf + off, len),
                   "bulk CRC differs from table CRC");
        }
    }
    ASSERT(gv_crc32_update_bulk(0, buf, N) == gv_crc32_update(0, buf, N), "large buffer");
    return 0;
}

/** Feeding a buffer in uneven pieces gives the one-shot CRC, and the check value of "123456789" holds. */
static int test_chained_and_check_value(void) {
    static uint8_t buf[10000];
    for (size_t i = 0; i < sizeof(buf); i++) buf[i] = (uint8_t)(i * 31u + 7u);
    uint32_t c = gv_crc32_init();
    size_t pos = 0, step = 1;
    while (pos < sizeof(buf)) {
        size_t n = step < sizeof(buf) - pos ? step : sizeof(buf) - pos;
        c = gv_crc32_update_bulk(c, buf + pos, n);
        pos += n;
        step = step * 3 + 1;
    }
    ASSERT(gv_crc32_finish(c) == gv_crc32(buf, sizeof(buf)), "chained CRC");
    ASSERT(gv_crc32_finish(gv_crc32_update_bulk(gv_crc32_init(), "123456789", 9)) == 0xCBF43926u, "check value");
    return 0;
}

int main(void) {
    if (test_bulk_matches_table() != 0) return 1;
    if (test_chained_and_check_value() != 0) return 1;
    return 0;
}
