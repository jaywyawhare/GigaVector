#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "storage/wal.h"

#if defined(__CPROVER__) || defined(__CPROVER)
uint8_t nondet_u8(void);
size_t  nondet_size(void);
#  define ASSUME(c) __CPROVER_assume(c)
#else
#  define ASSUME(c) do { if (!(c)) return 0; } while (0)
static uint8_t nondet_u8(void) { return 0; }
static size_t  nondet_size(void) { return 0; }
#endif

#define BUF_BOUND 6
#define WAL_DIM    4

static int noop_insert(void *ctx, const float *data, size_t dimension,
                       const char *const *keys, const char *const *vals,
                       size_t n) {
    (void)ctx; (void)data; (void)dimension; (void)keys; (void)vals; (void)n;
    return 0;
}
static int noop_delete(void *ctx, size_t idx) { (void)ctx; (void)idx; return 0; }
static int noop_update(void *ctx, size_t idx, const float *data, size_t dim,
                       const char *const *keys, const char *const *vals, size_t n) {
    (void)ctx; (void)idx; (void)data; (void)dim; (void)keys; (void)vals; (void)n;
    return 0;
}
static int noop_ivfdisk(void *ctx, uint64_t head, uint64_t vid,
                        const float *data, size_t dim) {
    (void)ctx; (void)head; (void)vid; (void)data; (void)dim;
    return 0;
}

int main(void) {
    size_t len = nondet_size();
    ASSUME(len <= BUF_BOUND);

    uint8_t buf[BUF_BOUND];
    for (size_t i = 0; i < BUF_BOUND; i++) buf[i] = nondet_u8();

    (void)wal_apply_record_buffer(buf, len, 1, WAL_DIM,
                                  noop_insert, noop_delete, noop_update,
                                  noop_ivfdisk, NULL);
    (void)wal_apply_record_buffer(buf, len, 0, WAL_DIM,
                                  noop_insert, noop_delete, noop_update,
                                  noop_ivfdisk, NULL);
    return 0;
}
