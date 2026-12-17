#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gigavector.h"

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

    /* db_search_with_filter_expr transfers ownership of each result's vector copy to the caller. */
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
    /* numeric IN */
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
    /* San Francisco (37.7749, -122.4194) center, 50 km radius. */
    GV_Filter *filter = filter_parse("loc GEORADIUS 37.7749, -122.4194, 50000");
    ASSERT(filter != NULL, "parse GEORADIUS filter");
    float d[2] = {1.0f, 2.0f};
    GV_Vector *v = vector_create_from_data(2, d);
    /* Oakland (~13 km away) -> inside */
    ASSERT(vector_set_metadata(v, "loc", "37.8044,-122.2712") == 0, "set near loc");
    ASSERT(filter_eval(filter, v) == 1, "GEORADIUS matches nearby point");
    /* Los Angeles (~560 km away) -> outside */
    ASSERT(vector_set_metadata(v, "loc", "34.0522,-118.2437") == 0, "set far loc");
    ASSERT(filter_eval(filter, v) == 0, "GEORADIUS excludes far point");
    /* malformed metadata -> no match (not a crash) */
    ASSERT(vector_set_metadata(v, "loc", "not-a-coord") == 0, "set bad loc");
    ASSERT(filter_eval(filter, v) == 0, "GEORADIUS rejects malformed coord");
    vector_destroy(v);
    filter_destroy(filter);
    return 0;
}

static int test_filter_geobbox_operator(void) {
    /* Box roughly covering the SF Bay Area. */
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
    /* reversed bounds are rejected at parse time */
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
    /* "optional" absent -> IS NULL true, IS NOT NULL (on name) true */
    ASSERT(filter_eval(fnull, v) == 1, "absent key IS NULL");
    ASSERT(filter_eval(fnn, v) == 1, "present key IS NOT NULL");
    /* now give optional a value -> IS NULL false */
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

int main(void) {
    int rc = 0;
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

