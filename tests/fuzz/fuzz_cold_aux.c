/**
 * @file fuzz_cold_aux.c
 * @brief libFuzzer harness for the cold index's attribute and text blocks. The first byte picks the decoder.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../../src/index/cold_internal.h"

#define FUZZ_MAX_INPUT (512 * 1024)
#define FUZZ_ROWS 5000
#include "fuzz_common.h"

static int odd_length(const void *arg, const char *value) {
    (void)arg;
    return (int)(strlen(value) & 1);
}

static void fuzz_dict(const uint8_t *data, size_t size) {
    static const char *const terms[] = {"alpha", "beta", "common", "zz"};
    for (size_t i = 0; i < sizeof(terms) / sizeof(*terms); i++) {
        ColdTerm t;
        if (gv_cold_dict_find(data, size, terms[i], &t) <= 0 || t.df > FUZZ_ROWS) continue;
        if (t.is_inline) {
            ColdPost *p = malloc((size_t)t.df * sizeof(*p) + 1);
            if (p) (void)gv_cold_posts_decode(t.data.p, (size_t)(t.data.end - t.data.p), (uint32_t)t.df, UINT32_MAX, FUZZ_ROWS, p);
            free(p);
        } else {
            ColdPostBlock *b = malloc((size_t)((t.df + COLD_POSTINGS - 1) / COLD_POSTINGS) * sizeof(*b) + 1);
            if (b) (void)gv_cold_post_blocks(&t, FUZZ_ROWS, b);
            free(b);
        }
    }
    ColdOut regions = {0};
    (void)gv_cold_dict_regions(data, size, &regions);
    gv_free(regions.buf);
}

static void count_slot(void *arg, uint32_t row, uint32_t slot) {
    if (row >= FUZZ_ROWS || slot >= 2 * FUZZ_ROWS) abort();
    ++*(size_t *)arg;
}

/** The first byte picks the directory format the block belongs to. */
static void fuzz_values(const uint8_t *data, size_t size, uint64_t *bits) {
    static uint64_t scratch[FUZZ_ROWS / 64 + 2];
    size_t found = 0;
    if (size < 1) return;
    ColdAux a = {.rows = FUZZ_ROWS, .format = 1 + (*data & 1)};
    data++, size--;
    (void)gv_cold_values_scan(data, size, &a, odd_length, NULL, bits);
    (void)gv_cold_values_scan(data, size, &a, NULL, NULL, bits);
    if (a.format < 2) return;
    ColdKey k = {.slot_max = FUZZ_ROWS / 4, .nslots = FUZZ_ROWS};
    ColdValueBlock b = {0};
    (void)gv_cold_values_slots(data, size, &a, &k, &b, odd_length, NULL, scratch, count_slot, &found);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    static uint64_t bits[FUZZ_ROWS / 64 + 1];
    if (size < 2 || size > FUZZ_MAX_INPUT) return 0;
    int kind = *data++ % 6;
    size--;
    if (kind == 0) {
        uint8_t *copy = (uint8_t *)gv_alloc(size);
        if (!copy) return 0;
        memcpy(copy, data, size);
        gv_cold_aux_free(gv_cold_aux_decode(copy, size, 8, 64));
    } else if (kind == 1) {
        fuzz_values(data, size, bits);
    } else if (kind == 2) {
        fuzz_dict(data, size);
    } else if (kind == 3) {
        ColdPost posts[COLD_POSTINGS];
        (void)gv_cold_posts_decode(data, size, COLD_POSTINGS, UINT32_MAX, FUZZ_ROWS, posts);
        (void)gv_cold_posts_decode(data, size, 3, 4000, FUZZ_ROWS, posts);
    } else if (kind == 4) {
        gv_cold_aux_free(gv_cold_aux_from_log(data, size, 4));
    } else {
        ColdIn in = {data, data + size, 0};
        (void)gv_cold_rows_decode(&in, FUZZ_ROWS, bits);
    }
    return 0;
}
