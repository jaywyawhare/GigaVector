/**
 * @file fuzz_wal_apply.c
 * @brief libFuzzer harness for wal_apply_record_buffer (WAL record parser).
 *
 * Build: make fuzz-wal-apply  (requires clang)
 * Run:   build/fuzz/fuzz_wal_apply tests/fuzz/corpus/wal -runs=10000
 */

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "storage/wal.h"

#define FUZZ_MAX_INPUT (256 * 1024)
#define FUZZ_DIM 8
#include "fuzz_common.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size == 0 || size > FUZZ_MAX_INPUT) return 0;

    (void)wal_apply_record_buffer(data, size, 1, FUZZ_DIM,
                                  fuzz_wal_insert, fuzz_wal_delete, fuzz_wal_update, NULL, NULL);
    (void)wal_apply_record_buffer(data, size, 0, FUZZ_DIM,
                                  fuzz_wal_insert, fuzz_wal_delete, fuzz_wal_update, NULL, NULL);
    return 0;
}
