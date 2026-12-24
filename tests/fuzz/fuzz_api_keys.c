/**
 * @file fuzz_api_keys.c
 * @brief libFuzzer harness for the API keys file: any content loads or fails cleanly.
 */
#include <stdint.h>
#include <stdio.h>

#include "api/api_keys.h"
#include "../test_tmp.h"

#define FUZZ_MAX_INPUT (64 * 1024)

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    static char path[256];
    if (size > FUZZ_MAX_INPUT) return 0;
    if (!path[0] && gv_test_make_temp_path(path, sizeof(path), "gv_fuzz_keys", ".json") != 0) return 0;
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    size_t put = fwrite(data, 1, size, f);
    if (fclose(f) != 0 || put != size) return 0;
    GV_ApiKeys keys;
    char why[128];
    if (api_keys_load(path, &keys, why, sizeof(why)) == 0) api_keys_free(&keys);
    return 0;
}
