/**
 * @file fuzz_wal_replay.c
 * @brief libFuzzer harness for wal_replay_rich (full WAL file parser).
 *
 * Writes arbitrary input to a temp file and attempts replay with noop callbacks.
 */

#include <stddef.h>
#include "core/memory.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "storage/database.h"
#include "storage/wal.h"
#include "../test_tmp.h"

#define FUZZ_MAX_INPUT (64 * 1024)
#define FUZZ_DIM 4
#include "fuzz_common.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size == 0 || size > FUZZ_MAX_INPUT) return 0;

    char path[256];
    if (gv_test_make_temp_path(path, sizeof(path), "gv_fuzz_wal", ".wal") != 0) return 0;

    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    if (fwrite(data, 1, size, f) != size) {
        fclose(f);
        remove(path);
        return 0;
    }
    fclose(f);

    (void)wal_replay_rich(path, FUZZ_DIM, fuzz_wal_insert, fuzz_wal_delete, fuzz_wal_update,
                          NULL, NULL, (uint32_t)GV_INDEX_TYPE_FLAT);
    remove(path);
    return 0;
}
