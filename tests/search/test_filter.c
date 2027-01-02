#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gigavector.h"
#include "core/id_bitmap.h"
#include "multimodal/metadata_index.h"
#include "search/filter.h"
#include "storage/db_index_ops.h"

#define ASSERT(cond, msg)         \
    do {                          \
        if (!(cond)) {            \
            fprintf(stderr, "FAIL: %s\n", msg); \
            return -1;            \
        }                         \
    } while (0)

static int test_filter_parse_simple(void) {
    GV_Filter *filter = filter_parse("category == \"A\"");
    ASSERT(filter != NULL, "parse simple filter");
    
    filter_destroy(filter);
    return 0;
}

static int test_filter_parse_and(void) {
    GV_Filter *filter = filter_parse("category == \"A\" AND score >= 0.5");
    ASSERT(filter != NULL, "parse AND filter");
    
    filter_destroy(filter);
    return 0;
}

static int test_filter_parse_or(void) {
    GV_Filter *filter = filter_parse("country == \"US\" OR country == \"CA\"");
    ASSERT(filter != NULL, "parse OR filter");
    
    filter_destroy(filter);
    return 0;
}

static int test_filter_parse_not(void) {
    GV_Filter *filter = filter_parse("NOT status == \"deleted\"");
    ASSERT(filter != NULL, "parse NOT filter");
    
    filter_destroy(filter);
    return 0;
}

static int test_filter_parse_parentheses(void) {
    GV_Filter *filter = filter_parse("(country == \"US\" OR country == \"CA\") AND NOT status == \"deleted\"");
    ASSERT(filter != NULL, "parse parentheses filter");
    
    filter_destroy(filter);
    return 0;
}

static int test_filter_parse_contains(void) {
    GV_Filter *filter = filter_parse("tag CONTAINS \"news\"");
    ASSERT(filter != NULL, "parse CONTAINS filter");
    
    filter_destroy(filter);
    return 0;
}

static int test_filter_parse_prefix(void) {
    GV_Filter *filter = filter_parse("prefix PREFIX \"user:\"");
    if (filter == NULL) {
        return 0;
    }
    
    filter_destroy(filter);
    return 0;
}

static int test_filter_parse_invalid(void) {
    GV_Filter *filter = filter_parse("invalid syntax !@#$");
    ASSERT(filter == NULL, "invalid filter should return NULL");
    
    filter_destroy(filter);
    return 0;
}

static int test_filter_eval_simple(void) {
    GV_Filter *filter = filter_parse("category == \"A\"");
    ASSERT(filter != NULL, "parse filter");
    
    float v_data[2] = {1.0f, 2.0f};
    GV_Vector *v = vector_create_from_data(2, v_data);
    ASSERT(v != NULL, "create vector");
    
    ASSERT(vector_set_metadata(v, "category", "A") == 0, "set metadata");
    
    int result = filter_eval(filter, v);
    ASSERT(result == 1, "filter should match");
    
    vector_destroy(v);
    filter_destroy(filter);
    return 0;
}

static int test_filter_eval_no_match(void) {
    GV_Filter *filter = filter_parse("category == \"B\"");
    ASSERT(filter != NULL, "parse filter");
    
    float v_data[2] = {1.0f, 2.0f};
    GV_Vector *v = vector_create_from_data(2, v_data);
    ASSERT(v != NULL, "create vector");
    
    ASSERT(vector_set_metadata(v, "category", "A") == 0, "set metadata");
    
    int result = filter_eval(filter, v);
    ASSERT(result == 0, "filter should not match");
    
    vector_destroy(v);
    filter_destroy(filter);
    return 0;
}

static int test_filter_eval_numeric(void) {
    GV_Filter *filter = filter_parse("score >= 0.5");
    ASSERT(filter != NULL, "parse numeric filter");
    
    float v_data[2] = {1.0f, 2.0f};
    GV_Vector *v = vector_create_from_data(2, v_data);
    ASSERT(v != NULL, "create vector");
    
    ASSERT(vector_set_metadata(v, "score", "0.7") == 0, "set numeric metadata");
    
    int result = filter_eval(filter, v);
    ASSERT(result == 1, "numeric filter should match");
    
    vector_destroy(v);
    filter_destroy(filter);
    return 0;
}

static int test_filter_in_database(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    
    float v1[2] = {0.0f, 1.0f};
    float v2[2] = {0.0f, 2.0f};
    float v3[2] = {0.0f, 3.0f};
    
    ASSERT(db_add_vector_with_metadata(db, v1, 2, "color", "red") == 0, "add red");
    ASSERT(db_add_vector_with_metadata(db, v2, 2, "color", "blue") == 0, "add blue");
    ASSERT(db_add_vector_with_metadata(db, v3, 2, "color", "red") == 0, "add red 2");
    
    float q[2] = {0.0f, 1.1f};
    GV_SearchResult res[3];
    int n = db_search_with_filter_expr(db, q, 3, res, GV_DISTANCE_EUCLIDEAN, "color == \"red\"");
    ASSERT(n > 0, "filtered search with expression");

    gv_search_results_free(res, (size_t)n);

    db_close(db);
    return 0;
}

static int test_filter_destroy_null(void) {
    filter_destroy(NULL);
    return 0;
}

static int test_filter_in_operator(void) {
    GV_Filter *filter = filter_parse("country IN [\"US\", \"CA\", \"GB\"]");
    ASSERT(filter != NULL, "parse IN filter");
    float d[2] = {1.0f, 2.0f};
    GV_Vector *v = vector_create_from_data(2, d);
    ASSERT(vector_set_metadata(v, "country", "CA") == 0, "set metadata");
    ASSERT(filter_eval(filter, v) == 1, "IN should match member");
    ASSERT(vector_set_metadata(v, "country", "FR") == 0, "set metadata 2");
    ASSERT(filter_eval(filter, v) == 0, "IN should not match non-member");
    vector_destroy(v);
    filter_destroy(filter);
    filter = filter_parse("level IN [1, 2, 3]");
    ASSERT(filter != NULL, "parse numeric IN");
    GV_Vector *v2 = vector_create_from_data(2, d);
    ASSERT(vector_set_metadata(v2, "level", "2") == 0, "set numeric metadata");
    ASSERT(filter_eval(filter, v2) == 1, "numeric IN matches");
    vector_destroy(v2);
    filter_destroy(filter);
    return 0;
}

static int test_filter_between_operator(void) {
    GV_Filter *filter = filter_parse("score BETWEEN 0.5 AND 1.5");
    ASSERT(filter != NULL, "parse BETWEEN filter");
    float d[2] = {1.0f, 2.0f};
    GV_Vector *v = vector_create_from_data(2, d);
    ASSERT(vector_set_metadata(v, "score", "1.0") == 0, "set metadata");
    ASSERT(filter_eval(filter, v) == 1, "BETWEEN matches in range");
    ASSERT(vector_set_metadata(v, "score", "0.25") == 0, "set below");
    ASSERT(filter_eval(filter, v) == 0, "BETWEEN excludes below range");
    ASSERT(vector_set_metadata(v, "score", "2.0") == 0, "set above");
    ASSERT(filter_eval(filter, v) == 0, "BETWEEN excludes above range");
    ASSERT(vector_set_metadata(v, "score", "0.5") == 0, "set lower bound");
    ASSERT(filter_eval(filter, v) == 1, "BETWEEN is inclusive of bounds");
    vector_destroy(v);
    filter_destroy(filter);
    return 0;
}

static int test_filter_georadius_operator(void) {
    GV_Filter *filter = filter_parse("loc GEORADIUS 37.7749, -122.4194, 50000");
    ASSERT(filter != NULL, "parse GEORADIUS filter");
    float d[2] = {1.0f, 2.0f};
    GV_Vector *v = vector_create_from_data(2, d);
    ASSERT(vector_set_metadata(v, "loc", "37.8044,-122.2712") == 0, "set near loc");
    ASSERT(filter_eval(filter, v) == 1, "GEORADIUS matches nearby point");
    ASSERT(vector_set_metadata(v, "loc", "34.0522,-118.2437") == 0, "set far loc");
    ASSERT(filter_eval(filter, v) == 0, "GEORADIUS excludes far point");
    ASSERT(vector_set_metadata(v, "loc", "not-a-coord") == 0, "set bad loc");
    ASSERT(filter_eval(filter, v) == 0, "GEORADIUS rejects malformed coord");
    vector_destroy(v);
    filter_destroy(filter);
    return 0;
}

static int test_filter_geobbox_operator(void) {
    GV_Filter *filter = filter_parse("loc GEOBBOX 37.0, -123.0, 38.5, -121.5");
    ASSERT(filter != NULL, "parse GEOBBOX filter");
    float d[2] = {1.0f, 2.0f};
    GV_Vector *v = vector_create_from_data(2, d);
    ASSERT(vector_set_metadata(v, "loc", "37.7749,-122.4194") == 0, "set inside loc");
    ASSERT(filter_eval(filter, v) == 1, "GEOBBOX matches point inside box");
    ASSERT(vector_set_metadata(v, "loc", "34.0522,-118.2437") == 0, "set outside loc");
    ASSERT(filter_eval(filter, v) == 0, "GEOBBOX excludes point outside box");
    vector_destroy(v);
    filter_destroy(filter);
    GV_Filter *bad = filter_parse("loc GEOBBOX 38.5, -121.5, 37.0, -123.0");
    ASSERT(bad == NULL, "GEOBBOX rejects min > max");
    return 0;
}

static int test_filter_is_null_operator(void) {
    GV_Filter *fnull = filter_parse("optional IS NULL");
    ASSERT(fnull != NULL, "parse IS NULL");
    GV_Filter *fnn = filter_parse("name IS NOT NULL");
    ASSERT(fnn != NULL, "parse IS NOT NULL");
    float d[2] = {1.0f, 2.0f};
    GV_Vector *v = vector_create_from_data(2, d);
    ASSERT(vector_set_metadata(v, "name", "Alice") == 0, "set name");
    ASSERT(filter_eval(fnull, v) == 1, "absent key IS NULL");
    ASSERT(filter_eval(fnn, v) == 1, "present key IS NOT NULL");
    ASSERT(vector_set_metadata(v, "optional", "x") == 0, "set optional");
    ASSERT(filter_eval(fnull, v) == 0, "present key not IS NULL");
    vector_destroy(v);
    filter_destroy(fnull);
    filter_destroy(fnn);
    return 0;
}

static int test_filter_number_lexing(void) {
    GV_Filter *f = filter_parse("score > 1e3");
    ASSERT(f != NULL, "exponent literal parses");
    float d[2] = {1.0f, 2.0f};
    GV_Vector *v = vector_create_from_data(2, d);
    ASSERT(v != NULL, "vector");
    ASSERT(vector_set_metadata(v, "score", "1500") == 0, "set score");
    ASSERT(filter_eval(f, v) == 1, "1500 > 1e3");
    ASSERT(vector_set_metadata(v, "score", "999") == 0, "set score low");
    ASSERT(filter_eval(f, v) == 0, "999 is not > 1e3");
    filter_destroy(f);

    f = filter_parse("score >= -2.5E-1");
    ASSERT(f != NULL, "signed exponent literal parses");
    ASSERT(vector_set_metadata(v, "score", "-0.25") == 0, "set boundary");
    ASSERT(filter_eval(f, v) == 1, "-0.25 >= -2.5E-1");
    filter_destroy(f);
    vector_destroy(v);

    const char *bad[] = {
        "score > 1.2.3", "score > -", "score > 1e", "score > 1e+", "score > 12abc",
        "score > .", "score BETWEEN 1 AND 2x", "loc GEORADIUS 1.0.0, 2, 3", "score > 1e999",
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        GV_Filter *b = filter_parse(bad[i]);
        if (b != NULL) {
            fprintf(stderr, "FAIL: malformed number accepted: %s\n", bad[i]);
            filter_destroy(b);
            return -1;
        }
    }
    return 0;
}

static const char *const g_odd_values[] = { "", "abc", "12abc", " 7", "7 ", "7.0", "7", "-3", "-0", "0", "1e2", "nan",
                                            "inf", "-inf", "0x10", "+5", ".5", "100000000000000000000", "9007199254740993" };

static uint32_t next_random(uint32_t *s) { *s = *s * 1664525u + 1013904223u; return *s >> 8; }

/** Every numeric filter answered from the index matches a row by row evaluation while values come and go. */
static int test_numeric_bitmap_matches_rows(void) {
    enum { ROWS = 4000 };
    static char value[ROWS][32];
    static const char *const exprs[] = {
        "v >= 7", "v > 7", "v < 7", "v <= 7", "v == 7", "v > 200 AND v < 230", "v < -100000", "v BETWEEN 5 AND 100",
        "v BETWEEN 100 AND 5", "v IN [7, 12, \"abc\", 1500]", "v == \"7\"", "v >= 0 OR v == \"abc\"",
        "v >= 5 AND v <= 100 AND v != 7", "v >= 5 AND v > 5 AND v < 9 AND v <= 9", "v > 200 AND v < 100",
        "v BETWEEN 5 AND 900 AND (v < 20 AND v >= 6 OR v == 7)", "v == 7 AND v > 7"
    };
    uint32_t rng = 9;
    GV_MetadataIndex *mi = metadata_index_create();
    ASSERT(mi != NULL, "metadata index");
    for (int round = 0; round < 40; round++) {
        for (int c = 0; c < (round == 0 ? 2 * ROWS : 400); c++) {
            size_t row = next_random(&rng) % ROWS;
            if (value[row][0] != '\0') {
                ASSERT(metadata_index_remove(mi, "v", value[row], row) == 0, "remove");
                value[row][0] = '\0';
            }
            if (next_random(&rng) % 4 == 0) continue;
            if (next_random(&rng) % 10 == 0) {
                snprintf(value[row], sizeof(value[row]), "%s", g_odd_values[next_random(&rng) % (sizeof(g_odd_values) / sizeof(*g_odd_values))]);
            } else {
                snprintf(value[row], sizeof(value[row]), "%u", next_random(&rng) % 3000);
            }
            if (value[row][0] != '\0') ASSERT(metadata_index_add(mi, "v", value[row], row) == 0, "add");
        }
        for (size_t e = 0; e < sizeof(exprs) / sizeof(exprs[0]); e++) {
            GV_Filter *f = filter_parse(exprs[e]);
            if (f == NULL) fprintf(stderr, "cannot parse %s\n", exprs[e]);
            ASSERT(f != NULL, "parse");
            int exact = 0;
            GV_IdBitmap *bm = filter_build_bitmap(f, mi, &exact);
            ASSERT(bm != NULL && exact == 1, "numeric filters are answered exactly");
            for (size_t row = 0; row < ROWS; row++) {
                GV_Metadata m = { .key = "v", .value = value[row], .next = NULL };
                int want = value[row][0] != '\0' && filter_eval_metadata(f, &m) == 1;
                if (want != gv_id_bitmap_contains(bm, row)) fprintf(stderr, "%s on '%s'\n", exprs[e], value[row]);
                ASSERT(want == gv_id_bitmap_contains(bm, row), "index and row evaluation agree");
            }
            gv_id_bitmap_free(bm);
            filter_destroy(f);
        }
    }
    metadata_index_destroy(mi);
    return 0;
}

/** Chains of conditions of very different cost find the rows that a row by row evaluation finds. */
static int test_and_chains_match_rows(void) {
    enum { ROWS = 5000 };
    static const char *const exprs[] = {
        "cat == \"c3\" AND v > 1", "v > 1 AND cat == \"c3\"", "cat == \"c3\" AND v >= 100 AND v < 900 AND flag == 1",
        "v == 77 AND NOT (flag == 1)", "cat == \"c3\" AND NOT (flag == 1) AND v < 2900", "cat == \"none\" AND v > 1",
        "cat == \"c3\" AND (v > 1 OR flag == 0)", "(cat == \"c3\" AND v > 1) OR (cat == \"c4\" AND v != 5)",
        "cat != \"c3\" AND v < 40 AND v CONTAINS \"1\"", "NOT (cat == \"c3\") AND flag IS NULL",
        "v > 1 AND v > 2 AND cat != \"a\" AND cat != \"b\" AND cat != \"c\" AND cat != \"d\" AND cat != \"e\" AND cat != \"f\" AND "
        "cat != \"g\" AND cat != \"h\" AND cat != \"i\" AND cat != \"j\" AND cat != \"k\" AND cat != \"l\" AND cat != \"m\" AND "
        "cat != \"n\" AND cat != \"o\" AND cat != \"p\" AND v < 50"
    };
    static size_t got[ROWS];
    uint32_t rng = 5;
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "open");
    for (int i = 0; i < ROWS; i++) {
        char cat[16], v[16], flag[16];
        const char *keys[] = { "cat", "v", "flag" }, *values[] = { cat, v, flag };
        snprintf(cat, sizeof(cat), "c%u", next_random(&rng) % 100);
        snprintf(v, sizeof(v), "%u", next_random(&rng) % 3000);
        snprintf(flag, sizeof(flag), "%u", next_random(&rng) % 2);
        float x[2] = { (float)i, 1.0f };
        ASSERT(db_add_vector_with_rich_metadata(db, x, 2, keys, values, 2 + next_random(&rng) % 2) == 0, "add");
    }
    for (size_t i = 0; i < ROWS; i += 7) ASSERT(db_delete_vector_by_index(db, i) == 0, "delete");
    for (size_t e = 0; e < sizeof(exprs) / sizeof(exprs[0]); e++) {
        GV_Filter *f = filter_parse(exprs[e]);
        ASSERT(f != NULL, "parse");
        int n = db_find_by_filter(db, exprs[e], got, ROWS), at = 0;
        for (size_t i = 0; i < ROWS; i++) {
            float x[2];
            GV_Metadata *m = NULL;
            int want = db_get_vector_copy(db, i, x, 2, &m) == 0 && filter_eval_metadata(f, m) == 1;
            metadata_free(m);
            if (!want) continue;
            if (at >= n || got[at] != i) fprintf(stderr, "%s misses row %zu\n", exprs[e], i);
            ASSERT(at < n && got[at++] == i, "same rows");
        }
        ASSERT(at == n && db_count_by_filter(db, exprs[e]) == n, "no other rows");
        filter_destroy(f);
    }
    db_close(db);
    return 0;
}

/** Negative, IS NULL and numeric conditions give the rows that a row by row evaluation gives, to finds and to searches. */
static int test_negative_filters_match_rows(void) {
    enum { ROWS = 3000 };
    static const char *const exprs[] = {
        "opt IS NULL", "opt IS NOT NULL", "none IS NULL", "NOT (none IS NULL)", "NOT cat == \"c5\"", "cat != \"c5\"", "v != 7",
        "NOT v == 7", "NOT v != 7", "NOT v < 2990", "v == 7.0", "v IN [7, 9, \"abc\"]", "NOT v IN [7, 9]", "NOT NOT v < 9",
        "cat == \"c5\" AND opt IS NULL", "opt IS NULL AND NOT cat == \"c5\"", "opt IS NULL OR v == 7",
        "NOT (cat == \"c5\" OR v < 2900)", "NOT (opt == \"x\" AND v >= 20)", "cat == \"c5\" AND NOT v BETWEEN 5 AND 2900"
    };
    static GV_SearchResult hits[ROWS];
    static size_t got[ROWS];
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "open");
    for (int i = 0; i < ROWS; i++) {
        char cat[16], v[16];
        const char *keys[] = { "cat", "v", "opt" }, *values[] = { cat, v, i % 200 == 1 ? "" : "x" };
        snprintf(cat, sizeof(cat), "c%d", i % 50);
        snprintf(v, sizeof(v), i % 90 == 4 ? "%dabc" : "%d", i);
        float x[2] = { (float)i, 1.0f };
        ASSERT(db_add_vector_with_rich_metadata(db, x, 2, keys, values, i % 100 == 0 ? 2 : 3) == 0, "add");
    }
    for (size_t i = 0; i < ROWS; i += 7) ASSERT(db_delete_vector_by_index(db, i) == 0, "delete");
    for (size_t e = 0; e < sizeof(exprs) / sizeof(exprs[0]); e++) {
        GV_Filter *f = filter_parse(exprs[e]);
        ASSERT(f != NULL, "parse");
        float q[2] = { 0.0f, 1.0f };
        int n = db_find_by_filter(db, exprs[e], got, ROWS), at = 0;
        int k = db_search_ids_with_filter_expr(db, q, ROWS, hits, GV_DISTANCE_EUCLIDEAN, exprs[e]);
        if (n != k) fprintf(stderr, "%s finds %d rows, searches %d\n", exprs[e], n, k);
        ASSERT(n == k && db_count_by_filter(db, exprs[e]) == n, "same number of rows");
        for (size_t i = 0; i < ROWS; i++) {
            float x[2];
            GV_Metadata *m = NULL;
            int want = db_get_vector_copy(db, i, x, 2, &m) == 0 && filter_eval_metadata(f, m) == 1;
            metadata_free(m);
            if (!want) continue;
            ASSERT(at < n && got[at] == i && hits[at].id == i, "same rows");
            at++;
        }
        ASSERT(at == n, "no other rows");
        filter_destroy(f);
    }
    db_close(db);
    return 0;
}

int main(void) {
    int rc = 0;
    rc |= test_numeric_bitmap_matches_rows();
    rc |= test_and_chains_match_rows();
    rc |= test_negative_filters_match_rows();
    rc |= test_filter_number_lexing();
    rc |= test_filter_parse_simple();
    rc |= test_filter_parse_and();
    rc |= test_filter_parse_or();
    rc |= test_filter_parse_not();
    rc |= test_filter_parse_parentheses();
    rc |= test_filter_parse_contains();
    rc |= test_filter_parse_prefix();
    rc |= test_filter_parse_invalid();
    rc |= test_filter_eval_simple();
    rc |= test_filter_eval_no_match();
    rc |= test_filter_eval_numeric();
    rc |= test_filter_in_database();
    rc |= test_filter_in_operator();
    rc |= test_filter_between_operator();
    rc |= test_filter_georadius_operator();
    rc |= test_filter_geobbox_operator();
    rc |= test_filter_is_null_operator();
    rc |= test_filter_destroy_null();
    return rc;
}

