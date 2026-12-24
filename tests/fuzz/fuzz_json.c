/**
 * @file fuzz_json.c
 * @brief libFuzzer harness for the JSON parser (src/features/json.c).
 *
 * Build: make fuzz  (requires clang)
 * Run:   build/fuzz/fuzz_json tests/fuzz/corpus/json -runs=100000
 */

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "core/memory.h"
#include "features/json.h"

#define FUZZ_MAX_INPUT (64 * 1024)
#include "fuzz_common.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size > FUZZ_MAX_INPUT) return 0;

    char *str = (char *)gv_alloc(size + 1);
    if (!str) return 0;
    if (size) memcpy(str, data, size);
    str[size] = '\0';

    GV_JsonError err = GV_JSON_OK;
    GV_JsonValue *value = gv_json_parse(str, &err);
    if (value) {
        gv_json_free(value);
    }
    gv_json_free(gv_json_parse_strict(str, &err));

    gv_free(str);
    return 0;
}
