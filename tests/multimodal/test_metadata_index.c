#include <stdio.h>
#include <string.h>
#include "multimodal/metadata_index.h"
#include "core/id_bitmap.h"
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

#define RANGE_ROWS 6000

/** @brief Value text @p v of the range test: numbers, and dates that all read as the number 2024. */
static void range_value(char *out, size_t size, unsigned v) {
    if (v % 3 == 0) snprintf(out, size, "2024-%05u", v);
    else snprintf(out, size, "%u", v);
}

/** @brief 1 when a range over @p idx finds exactly the rows whose value in @p held lies in [lo, hi]. */
static int range_matches(const GV_MetadataIndex *idx, const unsigned *held, double lo, double hi) {
    GV_IdBits bits = { 0 };
    if (metadata_index_range(idx, "ts", lo, hi, 0, &bits) != 0) return 0;
    GV_IdBitmap *got = gv_id_bits_finish(&bits, 1);
    int ok = got != NULL;
    for (size_t i = 0; ok && i < RANGE_ROWS; i++) {
        double num = held[i] % 3 == 0 ? 2024 : held[i];
        int want = held[i] != 0 && num >= lo && num <= hi;
        ok = gv_id_bitmap_contains(got, i) == want;
    }
    gv_id_bitmap_free(got);
    return ok;
}

static int test_range_follows_writes(void) {
    static unsigned held[RANGE_ROWS];
    GV_MetadataIndex *idx = metadata_index_create();
    ASSERT(idx != NULL, "create");
    unsigned seed = 1;
    char text[32];
    for (size_t step = 0; step < 40000; step++) {
        seed = seed * 1103515245u + 12345u;
        size_t row = (seed >> 8) % RANGE_ROWS;
        if (held[row] != 0) {
            range_value(text, sizeof(text), held[row]);
            ASSERT(metadata_index_remove(idx, "ts", text, row) == 0, "remove");
        }
        seed = seed * 1103515245u + 12345u;
        held[row] = (seed >> 8) % 4 == 0 ? 0 : 1 + (seed >> 10) % 9000;
        if (held[row] != 0) {
            range_value(text, sizeof(text), held[row]);
            ASSERT(metadata_index_add(idx, "ts", text, row) == 0, "add");
        }
        if (step % 997 == 0) {
            ASSERT(range_matches(idx, held, 1000, 3000), "range with the shared number");
            ASSERT(range_matches(idx, held, 2024, 2024), "range of the shared number");
            ASSERT(range_matches(idx, held, 5000, 9000), "range without it");
        }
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
        {"range_follows_writes", test_range_follows_writes},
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
