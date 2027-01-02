#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "multimodal/metadata_index.h"
#include "core/types.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while (0)

static int test_create_destroy(void) {
    GV_MetadataIndex *idx = metadata_index_create();
    ASSERT(idx != NULL, "create metadata index");
    metadata_index_destroy(idx);
    return 0;
}

static int test_add_and_query(void) {
    GV_MetadataIndex *idx = metadata_index_create();
    ASSERT(idx != NULL, "create");

    ASSERT(metadata_index_add(idx, "color", "red", 0) == 0, "add 0 red");
    ASSERT(metadata_index_add(idx, "color", "red", 5) == 0, "add 5 red");
    ASSERT(metadata_index_add(idx, "color", "blue", 1) == 0, "add 1 blue");
    ASSERT(metadata_index_add(idx, "color", "red", 10) == 0, "add 10 red");
    ASSERT(metadata_index_add(idx, "shape", "circle", 0) == 0, "add 0 circle");

    ASSERT(metadata_index_count(idx, "color", "red") == 3, "3 red vectors");
    ASSERT(metadata_index_count(idx, "color", "blue") == 1, "1 blue vector");
    ASSERT(metadata_index_count(idx, "shape", "circle") == 1, "1 circle vector");
    ASSERT(metadata_index_count(idx, "color", "green") == 0, "0 green");

    size_t out[10];
    int n = metadata_index_query(idx, "color", "red", out, 10);
    ASSERT(n == 3, "query returns 3");
    int found0 = 0, found5 = 0, found10 = 0;
    for (int i = 0; i < n; i++) {
        if (out[i] == 0) found0 = 1;
        if (out[i] == 5) found5 = 1;
        if (out[i] == 10) found10 = 1;
    }
    ASSERT(found0 && found5 && found10, "all red indices present");

    metadata_index_destroy(idx);
    return 0;
}

static int test_remove_specific(void) {
    GV_MetadataIndex *idx = metadata_index_create();
    metadata_index_add(idx, "tag", "a", 1);
    metadata_index_add(idx, "tag", "a", 2);
    metadata_index_add(idx, "tag", "a", 3);

    ASSERT(metadata_index_count(idx, "tag", "a") == 3, "3 before remove");
    metadata_index_remove(idx, "tag", "a", 2);
    ASSERT(metadata_index_count(idx, "tag", "a") == 2, "2 after remove");

    size_t out[10];
    int n = metadata_index_query(idx, "tag", "a", out, 10);
    ASSERT(n == 2, "query returns 2");
    for (int i = 0; i < n; i++) {
        ASSERT(out[i] != 2, "removed index should not appear");
    }

    metadata_index_destroy(idx);
    return 0;
}

static int test_remove_vector(void) {
    GV_MetadataIndex *idx = metadata_index_create();
    metadata_index_add(idx, "color", "red", 7);
    metadata_index_add(idx, "shape", "square", 7);
    metadata_index_add(idx, "color", "red", 8);

    metadata_index_remove_vector(idx, 7);
    ASSERT(metadata_index_count(idx, "color", "red") == 1, "1 red after remove_vector");
    ASSERT(metadata_index_count(idx, "shape", "square") == 0, "0 square after remove_vector");

    metadata_index_destroy(idx);
    return 0;
}

/** Removal by id alone stays right while pairs are added and removed around it. */
static int test_remove_vector_interleaved(void) {
    enum { ROWS = 500, KEYS = 4 };
    static int held[ROWS][KEYS];
    GV_MetadataIndex *idx = metadata_index_create();
    char key[8], val[16];
    unsigned rng = 1;
    for (int step = 0; step < 20000; step++) {
        rng = rng * 1664525u + 1013904223u;
        size_t row = (rng >> 8) % ROWS;
        int k = (int)(rng >> 20) % KEYS;
        if (step > 4000 && step % 5 == 0) {
            ASSERT(metadata_index_remove_vector(idx, row) == 0, "remove vector");
            for (int j = 0; j < KEYS; j++) held[row][j] = 0;
            continue;
        }
        snprintf(key, sizeof(key), "k%d", k);
        if (held[row][k]) {
            snprintf(val, sizeof(val), "%d", held[row][k]);
            ASSERT(metadata_index_remove(idx, key, val, row) == 0, "remove pair");
            held[row][k] = 0;
        } else {
            held[row][k] = 1 + step % 40;
            snprintf(val, sizeof(val), "%d", held[row][k]);
            ASSERT(metadata_index_add(idx, key, val, row) == 0, "add pair");
        }
    }
    for (int k = 0; k < KEYS; k++) {
        snprintf(key, sizeof(key), "k%d", k);
        for (int v = 1; v <= 40; v++) {
            snprintf(val, sizeof(val), "%d", v);
            const GV_IdBitmap *ids = metadata_index_query_bitmap(idx, key, val);
            for (size_t row = 0; row < ROWS; row++)
                ASSERT(gv_id_bitmap_contains(ids, row) == (held[row][k] == v), "posting matches the rows");
        }
    }
    for (size_t row = 0; row < ROWS; row++) ASSERT(metadata_index_remove_vector(idx, row) == 0, "remove the rest");
    ASSERT(metadata_index_entry_count(idx) == 0, "nothing left");
    metadata_index_destroy(idx);
    return 0;
}

static int test_query_max_limit(void) {
    GV_MetadataIndex *idx = metadata_index_create();
    for (size_t i = 0; i < 20; i++) {
        metadata_index_add(idx, "k", "v", i);
    }
    ASSERT(metadata_index_count(idx, "k", "v") == 20, "20 total");

    size_t out[5];
    int n = metadata_index_query(idx, "k", "v", out, 5);
    ASSERT(n == 5, "capped at max_indices=5");

    metadata_index_destroy(idx);
    return 0;
}

static int test_nonexistent_query(void) {
    GV_MetadataIndex *idx = metadata_index_create();
    size_t out[10];
    int n = metadata_index_query(idx, "nope", "nada", out, 10);
    ASSERT(n == 0, "empty query returns 0");
    metadata_index_destroy(idx);
    return 0;
}

typedef struct {
    double sum;
    size_t n;
    size_t numeric;
} ParsedCtx;

static int parsed_visit(const GV_MetadataIndexValue *v, const GV_IdBitmap *ids, void *ctx) {
    ParsedCtx *p = (ParsedCtx *)ctx;
    p->n++;
    if (v->full_num) {
        p->numeric++;
        p->sum += v->num * (double)gv_id_bitmap_cardinality(ids);
    }
    return 0;
}

static int test_update_frees_empty_entries(void) {
    GV_MetadataIndex *idx = metadata_index_create();
    ASSERT(idx != NULL, "create");
    GV_Metadata m2 = { (char *)"price", (char *)"12.5", NULL };
    GV_Metadata m1 = { (char *)"color", (char *)"red", &m2 };
    GV_Metadata n1 = { (char *)"color", (char *)"blue", NULL };
    for (size_t i = 0; i < 100; i++) {
        ASSERT(metadata_index_update(idx, i, NULL, &m1) == 0, "insert row");
    }
    ASSERT(metadata_index_entry_count(idx) == 2, "two entries");
    ASSERT(metadata_index_add(idx, "price", "7", 500) == 0, "add numeric");

    ParsedCtx pc = { 0.0, 0, 0 };
    ASSERT(metadata_index_foreach_key_parsed(idx, "price", parsed_visit, &pc) == 0, "foreach parsed");
    ASSERT(pc.n == 2 && pc.numeric == 2, "only the price values are visited");
    ASSERT(pc.sum == 12.5 * 100 + 7, "cached numbers match");

    for (size_t i = 0; i < 100; i++) {
        ASSERT(metadata_index_update(idx, i, &m1, i % 2 ? &n1 : NULL) == 0, "update row");
    }
    ASSERT(metadata_index_count(idx, "color", "red") == 0, "red emptied");
    ASSERT(metadata_index_query_bitmap(idx, "color", "red") == NULL, "red entry freed");
    ASSERT(metadata_index_count(idx, "color", "blue") == 50, "50 blue");
    ASSERT(metadata_index_entry_count(idx) == 2, "blue + price=7 remain");

    metadata_index_remove_vector(idx, 500);
    pc.n = 0;
    metadata_index_foreach_key_parsed(idx, "price", parsed_visit, &pc);
    ASSERT(pc.n == 0, "price key group freed");
    ASSERT(metadata_index_entry_count(idx) == 1, "only blue remains");

    ASSERT(metadata_index_add(idx, "price", "3", 1) == 0, "key group recreated");
    ASSERT(metadata_index_count(idx, "price", "3") == 1, "recreated entry queryable");

    metadata_index_destroy(idx);
    return 0;
}

static int test_many_keys_grow(void) {
    GV_MetadataIndex *idx = metadata_index_create();
    char key[32], val[32];
    for (size_t i = 0; i < 2000; i++) {
        snprintf(key, sizeof(key), "k%zu", i % 300);
        snprintf(val, sizeof(val), "%zu", i);
        ASSERT(metadata_index_add(idx, key, val, i) == 0, "add");
    }
    for (size_t i = 0; i < 2000; i++) {
        snprintf(key, sizeof(key), "k%zu", i % 300);
        snprintf(val, sizeof(val), "%zu", i);
        ASSERT(metadata_index_count(idx, key, val) == 1, "lookup after growth");
    }
    for (size_t i = 0; i < 2000; i++) {
        snprintf(key, sizeof(key), "k%zu", i % 300);
        snprintf(val, sizeof(val), "%zu", i);
        ASSERT(metadata_index_remove(idx, key, val, i) == 0, "remove");
    }
    ASSERT(metadata_index_entry_count(idx) == 0, "all entries freed");
    metadata_index_destroy(idx);
    return 0;
}

enum { RANGE_ROWS = 20000 };

/** Value of a row: whole numbers over @p span, some with text after them, now and then a word or NaN. */
static void range_value(unsigned r, unsigned span, char *out, size_t cap) {
    if (r % 211 == 0) snprintf(out, cap, "%s", r % 2 ? "word" : "nan");
    else snprintf(out, cap, r % 17 == 0 ? "%dkg" : "%d", (int)(r / 251 % span) - (int)span / 4);
}

static int range_matches(const char *val, double lo, double hi, int open) {
    char *end;
    double x = strtod(val, &end);
    if (end == val || ((open & 4) && *end)) return 0;
    return (open & 1 ? x > lo : x >= lo) && (open & 2 ? x < hi : x <= hi);
}

/** Ranges stay equal to a scan of the rows over inserts, updates and removals, for few and many values. */
static int range_check(unsigned span, int twice) {
    static char held[RANGE_ROWS][16];
    GV_MetadataIndex *idx = metadata_index_create();
    unsigned rng = span;
    memset(held, 0, sizeof(held));
    for (int step = 0; step < 60; step++) {
        for (int i = 0; i < (step ? 300 : RANGE_ROWS); i++) {
            rng = rng * 1664525u + 1013904223u;
            size_t row = step ? (rng >> 7) % RANGE_ROWS : (size_t)i;
            if (held[row][0]) ASSERT(metadata_index_remove(idx, "n", held[row], row) == 0, "remove");
            held[row][0] = 0;
            if (rng >> 29 == 0) continue;
            range_value((rng >> 3) + (unsigned)step * 7919u, span, held[row], sizeof(held[row]));
            ASSERT(metadata_index_add(idx, "n", held[row], row) == 0, "add");
        }
        if (twice && step == 30) ASSERT(metadata_index_add(idx, "n", "1e9", 3) == 0 && held[3][0], "second value of a row");
        rng = rng * 1664525u + 1013904223u;
        double lo = (double)((rng >> 5) % span) - span / 4.0, hi = lo + (double)((rng >> 11) % span);
        if (step % 5 == 0) lo = -INFINITY;
        if (step % 7 == 0) hi = INFINITY;
        int open = step % 8;
        GV_IdBits got = {0};
        ASSERT(metadata_index_range(idx, "n", lo, hi, open, &got) == 0, "range");
        for (size_t row = 0; row < RANGE_ROWS; row++) {
            int want = held[row][0] && range_matches(held[row], lo, hi, open);
            if (twice && step >= 30 && row == 3 && range_matches("1e9", lo, hi, open)) want = 1;
            ASSERT(gv_id_bits_has(&got, row) == want, "range equals the rows");
        }
        gv_id_bitmap_free(gv_id_bits_finish(&got, 0));
        const GV_IdBits *present = metadata_index_present(idx, "n");
        ASSERT((present == NULL) == (twice && step >= 30), "a row with two values has no row set");
        for (size_t row = 0; present && row < RANGE_ROWS; row++)
            ASSERT(gv_id_bits_has(present, row) == (held[row][0] != 0), "present equals the rows");
    }
    metadata_index_destroy(idx);
    return 0;
}

static int test_ranges_match_rows(void) {
    ASSERT(range_check(100000, 0) == 0, "many values");
    ASSERT(range_check(3000, 0) == 0, "values around the listing limit");
    ASSERT(range_check(5, 0) == 0, "few values");
    ASSERT(range_check(100000, 1) == 0, "a row with two values");
    return 0;
}

static int test_extreme_rows(void) {
    GV_MetadataIndex *idx = metadata_index_create();
    char val[16];
    for (size_t i = 0; i < 5000; i++) {
        snprintf(val, sizeof(val), "%zu", i * 7919 % 5000 / 2);
        ASSERT(metadata_index_add(idx, "n", val, i) == 0, "add");
    }
    for (int greatest = 0; greatest < 2; greatest++) {
        GV_IdBits got = {0};
        size_t rows = 0, n = 0;
        ASSERT(metadata_index_extreme(idx, "n", greatest, 5, NULL, 100, &got, &rows) == 1 && rows == 5000, "extreme");
        for (size_t i = 0; i < 5000; i++) {
            size_t v = i * 7919 % 5000 / 2;
            ASSERT(gv_id_bits_has(&got, i) == (greatest ? v >= 2497 : v <= 2), "nearest the end, ties included");
            n += (size_t)gv_id_bits_has(&got, i);
        }
        ASSERT(n == 6, "six rows over three values");
        ASSERT(metadata_index_extreme(idx, "n", greatest, 50, NULL, 10, &got, &rows) == 0, "budget used up");
        gv_id_bitmap_free(gv_id_bits_finish(&got, 0));
    }
    metadata_index_destroy(idx);
    return 0;
}

int main(void) {
    int failures = 0;
    struct { const char *name; int (*fn)(void); } tests[] = {
        {"create_destroy", test_create_destroy},
        {"add_and_query", test_add_and_query},
        {"remove_specific", test_remove_specific},
        {"remove_vector", test_remove_vector},
        {"remove_vector_interleaved", test_remove_vector_interleaved},
        {"update_frees_empty_entries", test_update_frees_empty_entries},
        {"many_keys_grow", test_many_keys_grow},
        {"query_max_limit", test_query_max_limit},
        {"nonexistent_query", test_nonexistent_query},
        {"ranges_match_rows", test_ranges_match_rows},
        {"extreme_rows", test_extreme_rows},
    };
    size_t n = sizeof(tests) / sizeof(tests[0]);
    for (size_t i = 0; i < n; i++) {
        printf("  %s ... ", tests[i].name);
        if (tests[i].fn() == 0) printf("OK\n"); else { printf("FAILED\n"); failures++; }
    }
    if (failures) { fprintf(stderr, "%d test(s) failed\n", failures); return 1; }
    printf("All metadata_index tests passed (%zu tests)\n", n);
    return 0;
}
