/**
 * @file fuzz_posting_segment.c
 * @brief libFuzzer harness for posting_segment_parse_buffer.
 */

#include <stddef.h>
#include "core/memory.h"
#include <stdint.h>
#include <stdlib.h>

#include "storage/posting_list.h"

#define FUZZ_MAX_INPUT (512 * 1024)
#define FUZZ_MAX_DIM 256
#include "fuzz_common.h"

static int noop_visit(void *ctx, const GV_PostingEntry *entry)
{
    (void)ctx;
    (void)entry;
    return 0;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    if (size == 0 || size > FUZZ_MAX_INPUT) return 0;
    (void)posting_segment_parse_buffer(data, size, FUZZ_MAX_DIM, noop_visit, NULL);
    (void)posting_segment_parse_buffer(data, size, 0, noop_visit, NULL);
    return 0;
}
