/**
 * @file fuzz_xs_datetime.c
 * @brief libFuzzer harness for gv_parse_xs_datetime (core/datetime.h).
 *
 * Build: make fuzz  (requires clang)
 * Run:   build/fuzz/fuzz_xs_datetime tests/fuzz/corpus/xs_datetime -runs=100000
 */

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "core/datetime.h"

#define FUZZ_MAX_INPUT 128
#define YEAR_10000_EPOCH 253402300800ULL

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size > FUZZ_MAX_INPUT) return 0;
    char text[FUZZ_MAX_INPUT + 1];
    memcpy(text, data, size);
    text[size] = '\0';

    uint64_t t = gv_parse_xs_datetime(text);
    if (t != gv_parse_xs_datetime(text)) abort();
    if (t == 0) return 0;
    if (t >= YEAR_10000_EPOCH + 86400) abort();

    if (size >= 19 && text[19] != '+' && text[19] != '-' && text[19] != '.') {
        int hh = (text[11] - '0') * 10 + (text[12] - '0');
        int mi = (text[14] - '0') * 10 + (text[15] - '0');
        int ss = (text[17] - '0') * 10 + (text[18] - '0');
        if (ss < 60 && t % 86400 != (uint64_t)(hh * 3600 + mi * 60 + ss)) abort();
    }
    return 0;
}
