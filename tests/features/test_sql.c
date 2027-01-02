#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "features/sql.h"
#include "multimodal/metadata_index.h"
#include "storage/database.h"
#include "storage/db_internal.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

#define DIM 4

static GV_Database *create_test_db(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    if (!db) return NULL;

    float v0[] = {1.0f, 0.0f, 0.0f, 0.0f};
    float v1[] = {0.0f, 1.0f, 0.0f, 0.0f};
    float v2[] = {0.0f, 0.0f, 1.0f, 0.0f};
    float v3[] = {0.5f, 0.5f, 0.5f, 0.5f};

    db_add_vector_with_metadata(db, v0, DIM, "category", "science");
    db_add_vector_with_metadata(db, v1, DIM, "category", "tech");
    db_add_vector_with_metadata(db, v2, DIM, "category", "science");
    db_add_vector_with_metadata(db, v3, DIM, "category", "tech");

    return db;
}

static int test_create_destroy(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "db open should succeed");

    GV_SQLEngine *eng = sql_create(db);
    ASSERT(eng != NULL, "sql_create should return non-NULL");

    sql_destroy(eng);
    sql_destroy(NULL);

    db_close(db);
    return 0;
}

static int test_select_all(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "create_test_db should succeed");

    GV_SQLEngine *eng = sql_create(db);
    ASSERT(eng != NULL, "sql engine create should succeed");

    GV_SQLResult result;
    memset(&result, 0, sizeof(result));
    int rc = sql_execute(eng, "SELECT * FROM vectors LIMIT 10", &result);
    ASSERT(rc == 0, "SELECT * LIMIT 10 should succeed");
    ASSERT(result.row_count <= 10, "result should have at most 10 rows");

    sql_free_result(&result);
    sql_destroy(eng);
    db_close(db);
    return 0;
}

static int test_ann_query(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "create_test_db should succeed");

    GV_SQLEngine *eng = sql_create(db);
    ASSERT(eng != NULL, "sql engine create should succeed");

    GV_SQLResult result;
    memset(&result, 0, sizeof(result));
    int rc = sql_execute(eng,
        "SELECT * FROM vectors ANN(query=[1.0,0.0,0.0,0.0], k=3, metric=cosine)",
        &result);
    ASSERT(rc == 0, "ANN query should succeed");
    ASSERT(result.row_count >= 1, "ANN should return at least 1 result");
    ASSERT(result.row_count <= 3, "ANN should return at most k=3 results");

    sql_free_result(&result);
    sql_destroy(eng);
    db_close(db);
    return 0;
}

static int test_explain(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "create_test_db should succeed");

    GV_SQLEngine *eng = sql_create(db);
    ASSERT(eng != NULL, "sql engine create should succeed");

    char plan[1024];
    memset(plan, 0, sizeof(plan));
    int rc = sql_explain(eng,
        "SELECT * FROM vectors ANN(query=[1.0,0.0,0.0,0.0], k=3)",
        plan, sizeof(plan));
    ASSERT(rc == 0, "explain should succeed");
    ASSERT(strlen(plan) > 0, "plan should be non-empty");

    sql_destroy(eng);
    db_close(db);
    return 0;
}

static int test_explain_small_buffer(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "create_test_db should succeed");

    GV_SQLEngine *eng = sql_create(db);
    ASSERT(eng != NULL, "sql engine create should succeed");

    char plan[48];
    memset(plan, 'Z', sizeof(plan));
    int rc = sql_explain(eng,
        "SELECT * FROM vectors ANN(query=[1.0,0.0,0.0,0.0], k=3)",
        plan, 40);
    ASSERT(rc == 0, "explain into a small buffer should succeed");
    ASSERT(strlen(plan) == 39, "truncated plan fills the buffer");
    ASSERT(plan[40] == 'Z' && plan[47] == 'Z', "explain must not write past plan_size");

    sql_destroy(eng);
    db_close(db);
    return 0;
}

static int test_last_error(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "create_test_db should succeed");

    GV_SQLEngine *eng = sql_create(db);
    ASSERT(eng != NULL, "sql engine create should succeed");

    GV_SQLResult result;
    memset(&result, 0, sizeof(result));
    int rc = sql_execute(eng, "THIS IS NOT VALID SQL AT ALL", &result);
    ASSERT(rc == -1, "invalid SQL should return -1");

    const char *err = sql_last_error(eng);
    ASSERT(err != NULL, "last_error should return non-NULL");
    ASSERT(strlen(err) > 0, "error message should be non-empty");

    sql_free_result(&result);
    sql_destroy(eng);
    db_close(db);
    return 0;
}

static int test_free_result_empty(void) {
    GV_SQLResult result;
    memset(&result, 0, sizeof(result));
    sql_free_result(&result);
    ASSERT(result.row_count == 0, "freed result should have row_count 0");
    return 0;
}

static int test_select_where(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "create_test_db should succeed");

    GV_SQLEngine *eng = sql_create(db);
    ASSERT(eng != NULL, "sql engine create should succeed");

    GV_SQLResult result;
    memset(&result, 0, sizeof(result));
    int rc = sql_execute(eng,
        "SELECT * FROM vectors WHERE category = 'science' LIMIT 10",
        &result);
    ASSERT(rc == 0, "SELECT with WHERE should succeed");
    ASSERT(result.row_count <= 10, "should return at most LIMIT results");

    sql_free_result(&result);
    sql_destroy(eng);
    db_close(db);
    return 0;
}

static int test_select_projection_list(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "create_test_db should succeed");

    GV_SQLEngine *eng = sql_create(db);
    ASSERT(eng != NULL, "sql engine create should succeed");

    GV_SQLResult result;
    memset(&result, 0, sizeof(result));
    int rc = sql_execute(eng,
        "SELECT category, score FROM vectors WHERE category = 'science' LIMIT 2",
        &result);
    ASSERT(rc == 0, "SELECT with projection list should parse and execute");
    ASSERT(result.row_count <= 2, "should respect LIMIT");

    sql_free_result(&result);
    sql_destroy(eng);
    db_close(db);
    return 0;
}

static int test_semicolon_and_not_equal_angle(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "create_test_db should succeed");

    GV_SQLEngine *eng = sql_create(db);
    ASSERT(eng != NULL, "sql engine create should succeed");

    GV_SQLResult result;
    memset(&result, 0, sizeof(result));
    int rc = sql_execute(eng,
        "SELECT * FROM vectors WHERE category <> 'science' LIMIT 10;",
        &result);
    ASSERT(rc == 0, "SELECT with <> and trailing semicolon should succeed");
    ASSERT(result.row_count == 2, "two tech rows should match category <> science");

    sql_free_result(&result);
    sql_destroy(eng);
    db_close(db);
    return 0;
}

static int test_order_by_function_syntax(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "create_test_db should succeed");

    GV_SQLEngine *eng = sql_create(db);
    ASSERT(eng != NULL, "sql engine create should succeed");

    GV_SQLResult result;
    memset(&result, 0, sizeof(result));
    int rc = sql_execute(eng,
        "SELECT * FROM vectors ANN(query=[1.0,0.0,0.0,0.0], k=3) "
        "ORDER BY vector_distance(query=[1.0,0.0,0.0,0.0]) DESC LIMIT 2",
        &result);
    ASSERT(rc == 0, "ORDER BY function-style expression should parse");
    ASSERT(result.row_count <= 2, "should respect LIMIT");

    sql_free_result(&result);
    sql_destroy(eng);
    db_close(db);
    return 0;
}

static int test_explain_trailing_semicolon(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "create_test_db should succeed");

    GV_SQLEngine *eng = sql_create(db);
    ASSERT(eng != NULL, "sql engine create should succeed");

    char plan[1024];
    memset(plan, 0, sizeof(plan));
    int rc = sql_explain(eng,
        "SELECT * FROM vectors WHERE category = 'science';",
        plan, sizeof(plan));
    ASSERT(rc == 0, "EXPLAIN with trailing semicolon should succeed");
    ASSERT(strlen(plan) > 0, "plan should be non-empty");

    sql_destroy(eng);
    db_close(db);
    return 0;
}

static int test_delete(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "create_test_db should succeed");

    GV_SQLEngine *eng = sql_create(db);
    ASSERT(eng != NULL, "sql engine create should succeed");

    GV_SQLResult result;
    memset(&result, 0, sizeof(result));
    int rc = sql_execute(eng, "DELETE FROM vectors WHERE category = 'science'", &result);
    ASSERT(rc == 0, "DELETE should succeed");
    ASSERT(result.row_count == 1, "DELETE should return one summary row");
    ASSERT(result.indices[0] == 2, "should delete two science vectors");

    sql_free_result(&result);
    sql_destroy(eng);
    db_close(db);
    return 0;
}

static int test_update(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "create_test_db should succeed");

    GV_SQLEngine *eng = sql_create(db);
    ASSERT(eng != NULL, "sql engine create should succeed");

    GV_SQLResult result;
    memset(&result, 0, sizeof(result));
    int rc = sql_execute(eng,
        "UPDATE vectors SET status = 'archived' WHERE category = 'tech'",
        &result);
    ASSERT(rc == 0, "UPDATE should succeed");
    ASSERT(result.row_count == 1, "UPDATE should return one summary row");
    ASSERT(result.indices[0] == 2, "should update two tech vectors");

    sql_free_result(&result);
    sql_destroy(eng);
    db_close(db);
    return 0;
}

static int test_projection_columns(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "create_test_db should succeed");

    GV_SQLEngine *eng = sql_create(db);
    ASSERT(eng != NULL, "sql engine create should succeed");

    GV_SQLResult result;
    memset(&result, 0, sizeof(result));
    int rc = sql_execute(eng,
        "SELECT category FROM vectors WHERE category = 'science' LIMIT 10",
        &result);
    ASSERT(rc == 0, "projection SELECT should succeed");
    ASSERT(result.column_count == 1, "should have one projected column");
    ASSERT(result.column_names != NULL, "column names should be allocated");
    ASSERT(strcmp(result.column_names[0], "category") == 0, "column name should be category");
    ASSERT(result.row_count == 2, "two science rows should match");
    ASSERT(result.column_values != NULL, "column values should be allocated");
    ASSERT(strcmp(result.column_values[0], "science") == 0, "first projected value");

    sql_free_result(&result);
    sql_destroy(eng);
    db_close(db);
    return 0;
}

static int test_order_by_metadata(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "create_test_db should succeed");

    GV_SQLEngine *eng = sql_create(db);
    ASSERT(eng != NULL, "sql engine create should succeed");

    GV_SQLResult result;
    memset(&result, 0, sizeof(result));
    int rc = sql_execute(eng,
        "SELECT category FROM vectors ORDER BY category DESC LIMIT 1",
        &result);
    ASSERT(rc == 0, "ORDER BY metadata should succeed");
    ASSERT(result.row_count == 1, "LIMIT 1 should return one row");
    ASSERT(result.column_values != NULL, "column values should be allocated");
    ASSERT(strcmp(result.column_values[0], "tech") == 0,
           "DESC on category should return tech first");

    sql_free_result(&result);
    sql_destroy(eng);
    db_close(db);
    return 0;
}

static int test_order_by_vector_distance_desc(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "create_test_db should succeed");

    GV_SQLEngine *eng = sql_create(db);
    ASSERT(eng != NULL, "sql engine create should succeed");

    GV_SQLResult result;
    memset(&result, 0, sizeof(result));
    int rc = sql_execute(eng,
        "SELECT index, distance FROM vectors "
        "ANN(query=[1.0,0.0,0.0,0.0], k=4) "
        "ORDER BY vector_distance(query=[1.0,0.0,0.0,0.0]) DESC LIMIT 1",
        &result);
    ASSERT(rc == 0, "ORDER BY vector_distance DESC should succeed");
    ASSERT(result.row_count == 1, "LIMIT 1 should return one row");
    ASSERT(result.distances != NULL, "distances should be populated");
    ASSERT(result.column_count == 2, "should project index and distance");
    ASSERT(result.distances[0] >= 0.0f, "distance should be non-negative");

    sql_free_result(&result);
    sql_destroy(eng);
    db_close(db);
    return 0;
}

static GV_Database *create_scored_db(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    if (!db) return NULL;
    const char *scores[] = {"10", "20", "30", "40"};
    for (int i = 0; i < 4; i++) {
        float v[DIM] = {(float)i, 0.0f, 0.0f, 0.0f};
        db_add_vector_with_metadata(db, v, DIM, "score", scores[i]);
    }
    return db;
}

static int test_offset(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "create_test_db should succeed");
    GV_SQLEngine *eng = sql_create(db);
    ASSERT(eng != NULL, "sql engine create should succeed");
    GV_SQLResult r;

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT * FROM vectors LIMIT 2 OFFSET 1", &r) == 0, "LIMIT/OFFSET should succeed");
    ASSERT(r.row_count == 2, "LIMIT 2 OFFSET 1 should yield 2 rows");
    sql_free_result(&r);

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT * FROM vectors OFFSET 3", &r) == 0, "OFFSET 3 should succeed");
    ASSERT(r.row_count == 1, "OFFSET 3 of 4 rows should yield 1 row");
    sql_free_result(&r);

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT * FROM vectors OFFSET 10", &r) == 0, "OFFSET past end should succeed");
    ASSERT(r.row_count == 0, "OFFSET beyond count should yield 0 rows");
    sql_free_result(&r);

    sql_destroy(eng); db_close(db);
    return 0;
}

static int test_where_in(void) {
    GV_Database *db = create_test_db();
    GV_SQLEngine *eng = sql_create(db);
    ASSERT(db && eng, "setup");
    GV_SQLResult r;

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT COUNT(*) FROM vectors WHERE category IN ('science','tech')", &r) == 0, "IN should succeed");
    ASSERT(r.indices && r.indices[0] == 4, "IN two categories matches all 4");
    sql_free_result(&r);

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT COUNT(*) FROM vectors WHERE category IN ('science')", &r) == 0, "IN one should succeed");
    ASSERT(r.indices && r.indices[0] == 2, "IN ('science') matches 2");
    sql_free_result(&r);

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT COUNT(*) FROM vectors WHERE category IN ('nope')", &r) == 0, "IN none should succeed");
    ASSERT(r.indices && r.indices[0] == 0, "IN ('nope') matches 0");
    sql_free_result(&r);

    sql_destroy(eng); db_close(db);
    return 0;
}

static int test_where_between(void) {
    GV_Database *db = create_scored_db();
    GV_SQLEngine *eng = sql_create(db);
    ASSERT(db && eng, "setup");
    GV_SQLResult r;

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT COUNT(*) FROM vectors WHERE score BETWEEN 20 AND 30", &r) == 0, "BETWEEN should succeed");
    ASSERT(r.indices && r.indices[0] == 2, "score BETWEEN 20 AND 30 matches 2 (20,30)");
    sql_free_result(&r);

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT COUNT(*) FROM vectors WHERE score BETWEEN 100 AND 200", &r) == 0, "BETWEEN empty should succeed");
    ASSERT(r.indices && r.indices[0] == 0, "BETWEEN out of range matches 0");
    sql_free_result(&r);

    sql_destroy(eng); db_close(db);
    return 0;
}

static int test_where_is_null(void) {
    GV_Database *db = create_test_db();
    float vn[DIM] = {9.0f, 9.0f, 9.0f, 9.0f};
    { int _r = db_add_vector(db, vn, DIM); (void)_r; }
    GV_SQLEngine *eng = sql_create(db);
    ASSERT(db && eng, "setup");
    GV_SQLResult r;

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT COUNT(*) FROM vectors WHERE category IS NULL", &r) == 0, "IS NULL should succeed");
    ASSERT(r.indices && r.indices[0] == 1, "one row lacks category");
    sql_free_result(&r);

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT COUNT(*) FROM vectors WHERE category IS NOT NULL", &r) == 0, "IS NOT NULL should succeed");
    ASSERT(r.indices && r.indices[0] == 4, "four rows have category");
    sql_free_result(&r);

    sql_destroy(eng); db_close(db);
    return 0;
}

static int test_aggregates(void) {
    GV_Database *db = create_scored_db();
    GV_SQLEngine *eng = sql_create(db);
    ASSERT(db && eng, "setup");
    GV_SQLResult r;

    struct { const char *q; double want; } cases[] = {
        {"SELECT SUM(score) FROM vectors", 100.0},
        {"SELECT MIN(score) FROM vectors", 10.0},
        {"SELECT MAX(score) FROM vectors", 40.0},
        {"SELECT AVG(score) FROM vectors", 25.0},
    };
    for (int i = 0; i < 4; i++) {
        memset(&r, 0, sizeof(r));
        ASSERT(sql_execute(eng, cases[i].q, &r) == 0, "aggregate should succeed");
        ASSERT(r.row_count == 1 && r.column_count == 1, "aggregate is single-cell");
        ASSERT(r.column_values && r.column_values[0], "aggregate value present");
        double got = atof(r.column_values[0]);
        ASSERT(got == cases[i].want, "aggregate value matches expected");
        sql_free_result(&r);
    }

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT SUM(score) FROM vectors WHERE score >= 30", &r) == 0, "filtered SUM should succeed");
    ASSERT(r.column_values && atof(r.column_values[0]) == 70.0, "SUM(score) where score>=30 == 70");
    sql_free_result(&r);

    sql_destroy(eng); db_close(db);
    return 0;
}

static int test_insert(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    GV_SQLEngine *eng = sql_create(db);
    ASSERT(db && eng, "setup");
    GV_SQLResult r;

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng,
        "INSERT INTO vectors (vector, category) VALUES ([1.0,0.0,0.0,0.0], 'science')", &r) == 0,
        "INSERT with metadata should succeed");
    ASSERT(r.indices && r.indices[0] == 1, "one row inserted");
    sql_free_result(&r);

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "INSERT INTO vectors VALUES ([0.0,1.0,0.0,0.0])", &r) == 0,
        "bare INSERT should succeed");
    sql_free_result(&r);

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT COUNT(*) FROM vectors", &r) == 0, "count should succeed");
    ASSERT(r.indices && r.indices[0] == 2, "two rows after two inserts");
    sql_free_result(&r);

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT COUNT(*) FROM vectors WHERE category = 'science'", &r) == 0, "filter should succeed");
    ASSERT(r.indices && r.indices[0] == 1, "inserted metadata is queryable");
    sql_free_result(&r);

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "INSERT INTO vectors VALUES ([1.0,2.0])", &r) != 0,
        "wrong-dimension INSERT should fail");

    sql_destroy(eng); db_close(db);
    return 0;
}

static GV_Database *create_grouped_db(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    if (!db) return NULL;
    struct { const char *cat; const char *score; } rows[] = {
        {"science","10"}, {"tech","20"}, {"science","30"}, {"tech","40"}, {"science","5"},
    };
    for (int i = 0; i < 5; i++) {
        float v[DIM] = {(float)i, 0.0f, 0.0f, 0.0f};
        const char *keys[] = {"category", "score"};
        const char *vals[] = {rows[i].cat, rows[i].score};
        db_add_vector_with_rich_metadata(db, v, DIM, keys, vals, 2);
    }
    return db;
}

static int sql_row_with(const GV_SQLResult *r, size_t col, const char *v) {
    for (size_t i = 0; i < r->row_count; i++)
        if (strcmp(r->column_values[i * r->column_count + col], v) == 0) return (int)i;
    return -1;
}

static int test_group_by(void) {
    GV_Database *db = create_grouped_db();
    GV_SQLEngine *eng = sql_create(db);
    ASSERT(db && eng, "setup");
    GV_SQLResult r;

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT category, COUNT(*) FROM vectors GROUP BY category ORDER BY category", &r) == 0,
           "GROUP BY COUNT should succeed");
    ASSERT(r.row_count == 2 && r.column_count == 2, "two groups, two columns");
    int si = sql_row_with(&r, 0, "science"), ti = sql_row_with(&r, 0, "tech");
    ASSERT(si >= 0 && ti >= 0, "both groups present");
    ASSERT(strcmp(r.column_values[si*2+1], "3") == 0, "science count 3");
    ASSERT(strcmp(r.column_values[ti*2+1], "2") == 0, "tech count 2");
    sql_free_result(&r);

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT category, SUM(score) FROM vectors GROUP BY category", &r) == 0, "GROUP BY SUM");
    si = sql_row_with(&r, 0, "science"); ti = sql_row_with(&r, 0, "tech");
    ASSERT(atof(r.column_values[si*2+1]) == 45.0, "science SUM 45");
    ASSERT(atof(r.column_values[ti*2+1]) == 60.0, "tech SUM 60");
    sql_free_result(&r);

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT category, AVG(score) FROM vectors GROUP BY category", &r) == 0, "GROUP BY AVG");
    si = sql_row_with(&r, 0, "science"); ti = sql_row_with(&r, 0, "tech");
    ASSERT(atof(r.column_values[si*2+1]) == 15.0, "science AVG 15");
    ASSERT(atof(r.column_values[ti*2+1]) == 30.0, "tech AVG 30");
    sql_free_result(&r);

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT category, MIN(score) AS lo, MAX(score) AS hi FROM vectors GROUP BY category", &r) == 0,
           "GROUP BY MIN/MAX");
    ASSERT(r.column_count == 3 && strcmp(r.column_names[1], "lo") == 0 && strcmp(r.column_names[2], "hi") == 0,
           "aliases applied");
    si = sql_row_with(&r, 0, "science"); ti = sql_row_with(&r, 0, "tech");
    ASSERT(atof(r.column_values[si*3+1]) == 5.0 && atof(r.column_values[si*3+2]) == 30.0, "science min5 max30");
    ASSERT(atof(r.column_values[ti*3+1]) == 20.0 && atof(r.column_values[ti*3+2]) == 40.0, "tech min20 max40");
    sql_free_result(&r);

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT category, COUNT(*) FROM vectors GROUP BY category HAVING COUNT(*) > 2", &r) == 0,
           "HAVING should succeed");
    ASSERT(r.row_count == 1 && strcmp(r.column_values[0], "science") == 0, "HAVING keeps only science");
    sql_free_result(&r);

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT category, SUM(score) FROM vectors GROUP BY category HAVING SUM(score) >= 60", &r) == 0,
           "HAVING SUM should succeed");
    ASSERT(r.row_count == 1 && strcmp(r.column_values[0], "tech") == 0, "HAVING SUM>=60 keeps tech");
    sql_free_result(&r);

    sql_destroy(eng); db_close(db);
    return 0;
}

static int test_multi_aggregate_no_group(void) {
    GV_Database *db = create_grouped_db();
    GV_SQLEngine *eng = sql_create(db);
    ASSERT(db && eng, "setup");
    GV_SQLResult r;

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT COUNT(*), SUM(score), MIN(score), MAX(score), AVG(score) FROM vectors", &r) == 0,
           "multi-aggregate without GROUP BY should succeed");
    ASSERT(r.row_count == 1 && r.column_count == 5, "one row, five aggregate columns");
    ASSERT(strcmp(r.column_values[0], "5") == 0, "COUNT = 5");
    ASSERT(strcmp(r.column_values[1], "105") == 0, "SUM = 105");
    ASSERT(strcmp(r.column_values[2], "5") == 0, "MIN = 5");
    ASSERT(strcmp(r.column_values[3], "40") == 0, "MAX = 40");
    ASSERT(strcmp(r.column_values[4], "21") == 0, "AVG = 21");
    sql_free_result(&r);

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT SUM(score) AS total, COUNT(*) AS n FROM vectors", &r) == 0,
           "aliased multi-aggregate should succeed");
    ASSERT(r.column_count == 2 && strcmp(r.column_names[0], "total") == 0 && strcmp(r.column_names[1], "n") == 0,
           "aliases applied to aggregate columns");
    sql_free_result(&r);

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT COUNT(*), SUM(score) FROM vectors WHERE category = 'tech'", &r) == 0,
           "filtered multi-aggregate should succeed");
    ASSERT(strcmp(r.column_values[0], "2") == 0 && strcmp(r.column_values[1], "60") == 0, "tech: count 2, sum 60");
    sql_free_result(&r);

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT category, COUNT(*) FROM vectors", &r) != 0,
           "mixed agg/plain without GROUP BY should fail");

    sql_destroy(eng); db_close(db);
    return 0;
}

static int test_distinct(void) {
    GV_Database *db = create_grouped_db();
    GV_SQLEngine *eng = sql_create(db);
    ASSERT(db && eng, "setup");
    GV_SQLResult r;

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT DISTINCT category FROM vectors", &r) == 0, "DISTINCT should succeed");
    ASSERT(r.row_count == 2, "two distinct categories");
    ASSERT(sql_row_with(&r, 0, "science") >= 0 && sql_row_with(&r, 0, "tech") >= 0, "both categories present");
    sql_free_result(&r);

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT category FROM vectors", &r) == 0, "non-distinct should succeed");
    ASSERT(r.row_count == 5, "all five rows without DISTINCT");
    sql_free_result(&r);

    sql_destroy(eng); db_close(db);
    return 0;
}

static int test_distinct_before_limit(void) {
    GV_Database *db = create_grouped_db();
    GV_SQLEngine *eng = sql_create(db);
    ASSERT(db && eng, "setup");
    GV_SQLResult r;

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT DISTINCT category FROM vectors ORDER BY score LIMIT 2", &r) == 0,
           "DISTINCT ORDER BY LIMIT should succeed");
    ASSERT(r.row_count == 2, "LIMIT applies after DISTINCT: two distinct rows");
    ASSERT(strcmp(r.column_values[0], "science") == 0, "lowest score first");
    ASSERT(strcmp(r.column_values[1], "tech") == 0, "second distinct value kept");
    sql_free_result(&r);

    memset(&r, 0, sizeof(r));
    ASSERT(sql_execute(eng, "SELECT DISTINCT category FROM vectors ORDER BY score LIMIT 5 OFFSET 1", &r) == 0,
           "DISTINCT OFFSET should succeed");
    ASSERT(r.row_count == 1, "OFFSET applies after DISTINCT");
    ASSERT(strcmp(r.column_values[0], "tech") == 0, "offset skips first distinct row");
    sql_free_result(&r);

    sql_destroy(eng); db_close(db);
    return 0;
}

static int sql_count_rows(GV_SQLEngine *eng, const char *q) {
    GV_SQLResult r;
    memset(&r, 0, sizeof(r));
    if (sql_execute(eng, q, &r) != 0) return -1;
    int n = (int)r.row_count;
    sql_free_result(&r);
    return n;
}

static int test_like_wildcards(void) {
    GV_Database *db = create_grouped_db();
    GV_SQLEngine *eng = sql_create(db);
    ASSERT(db && eng, "setup");
    ASSERT(sql_count_rows(eng, "SELECT * FROM vectors WHERE category LIKE 'sc_ence'") == 3, "underscore matches one char");
    ASSERT(sql_count_rows(eng, "SELECT * FROM vectors WHERE category LIKE '%ci%n%'") == 3, "inner percent");
    ASSERT(sql_count_rows(eng, "SELECT * FROM vectors WHERE category LIKE 's%e'") == 3, "prefix and suffix around percent");
    ASSERT(sql_count_rows(eng, "SELECT * FROM vectors WHERE category LIKE 't__h'") == 2, "two underscores");
    ASSERT(sql_count_rows(eng, "SELECT * FROM vectors WHERE category LIKE 't_h'") == 0, "underscore is exactly one char");
    ASSERT(sql_count_rows(eng, "SELECT * FROM vectors WHERE category LIKE '%'") == 5, "lone percent matches all");
    ASSERT(sql_count_rows(eng, "SELECT * FROM vectors WHERE category LIKE 'tech%'") == 2, "trailing percent");
    ASSERT(sql_count_rows(eng, "SELECT * FROM vectors WHERE category LIKE 'x%'") == 0, "no match");
    sql_destroy(eng); db_close(db);
    return 0;
}

static int test_string_escapes(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "db open");
    float v[DIM] = {1.0f, 0.0f, 0.0f, 0.0f};
    db_add_vector_with_metadata(db, v, DIM, "category", "it's");
    GV_SQLEngine *eng = sql_create(db);
    ASSERT(eng != NULL, "engine");
    ASSERT(sql_count_rows(eng, "SELECT * FROM vectors WHERE category = 'it''s'") == 1, "doubled quote");
    ASSERT(sql_count_rows(eng, "SELECT * FROM vectors WHERE category = 'it\\'s'") == 1, "backslash-escaped quote");
    ASSERT(sql_count_rows(eng, "SELECT * FROM vectors WHERE category = \"it's\"") == 1, "double-quoted literal");
    ASSERT(sql_count_rows(eng, "SELECT * FROM vectors WHERE category = 'its'") == 0, "plain literal mismatch");
    sql_destroy(eng); db_close(db);
    return 0;
}

static GV_Database *create_skewed_db(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    if (!db) return NULL;
    for (int i = 0; i < 200; i++) {
        int rare = i % 20 == 0;
        float v[DIM] = { rare ? -1.0f : 1.0f, (float)i * 0.001f, 0.0f, 0.0f };
        char score[16];
        snprintf(score, sizeof(score), "%d", i % 7);
        const char *keys[] = { "tag", "score" };
        const char *vals[] = { rare ? "rare" : "common", score };
        if (db_add_vector_with_rich_metadata(db, v, DIM, keys, vals, 2) != 0) {
            db_close(db);
            return NULL;
        }
    }
    return db;
}

static int check_all_tag(const GV_SQLResult *r, const char *tag) {
    for (size_t i = 0; i < r->row_count; i++)
        if (!r->metadata_jsons[i] || !strstr(r->metadata_jsons[i], tag)) return 0;
    return 1;
}

static int test_ann_where_returns_k(void) {
    GV_Database *db = create_skewed_db();
    ASSERT(db != NULL, "skewed db should build");
    GV_SQLEngine *eng = sql_create(db);
    ASSERT(eng != NULL, "sql engine create should succeed");

    static const char *const queries[] = {
        "SELECT * FROM vectors ANN(query=[1.0,0.0,0.0,0.0], k=5, metric=euclidean) WHERE tag = 'rare'",
        "SELECT * FROM vectors ANN(query=[1.0,0.0,0.0,0.0], k=5, metric=euclidean) WHERE tag LIKE '%are'",
        "SELECT * FROM vectors ANN(query=[1.0,0.0,0.0,0.0], k=5, metric=euclidean) WHERE tag = 'rare' AND tag LIKE '%are'",
        "SELECT * FROM vectors ANN(query=[1.0,0.0,0.0,0.0], k=5, metric=dot) WHERE tag IN ('rare')",
    };
    for (size_t q = 0; q < sizeof(queries) / sizeof(queries[0]); q++) {
        GV_SQLResult result;
        memset(&result, 0, sizeof(result));
        int rc = sql_execute(eng, queries[q], &result);
        ASSERT(rc == 0, "ANN + WHERE should succeed");
        ASSERT(result.row_count == 5, "ANN + selective WHERE must return k rows when k matches exist");
        ASSERT(check_all_tag(&result, "\"rare\""), "every ANN + WHERE row must satisfy WHERE");
        for (size_t i = 1; i < result.row_count; i++)
            ASSERT(result.distances[i - 1] <= result.distances[i], "ANN rows must be distance-ordered");
        sql_free_result(&result);
    }

    GV_SQLResult result;
    memset(&result, 0, sizeof(result));
    int rc = sql_execute(eng,
        "SELECT * FROM vectors ANN(query=[1.0,0.0,0.0,0.0], k=3, metric=dot) WHERE tag = 'common'",
        &result);
    ASSERT(rc == 0, "dot-product ANN + WHERE should succeed");
    ASSERT(result.row_count == 3, "negative dot distances are valid results");
    ASSERT(result.distances[0] < 0.0f, "dot-product distance is the negated dot product");
    sql_free_result(&result);

    memset(&result, 0, sizeof(result));
    rc = sql_execute(eng,
        "SELECT * FROM vectors ANN(query=[1.0,0.0,0.0,0.0], k=50, metric=euclidean) WHERE tag = 'rare'",
        &result);
    ASSERT(rc == 0, "ANN + WHERE with k above match count should succeed");
    ASSERT(result.row_count == 10, "ANN + WHERE returns every match when fewer than k exist");
    sql_free_result(&result);

    sql_destroy(eng);
    db_close(db);
    return 0;
}

static int test_where_index_pushdown(void) {
    GV_Database *db = create_skewed_db();
    ASSERT(db != NULL, "skewed db should build");
    GV_SQLEngine *eng = sql_create(db);
    ASSERT(eng != NULL, "sql engine create should succeed");

    GV_SQLResult result;
    memset(&result, 0, sizeof(result));
    int rc = sql_execute(eng, "SELECT COUNT(*) FROM vectors WHERE tag = 'rare' AND score >= 3", &result);
    ASSERT(rc == 0, "indexed AND numeric WHERE should succeed");
    size_t expect = 0;
    for (int i = 0; i < 200; i += 20) if (i % 7 >= 3) expect++;
    ASSERT(result.indices[0] == expect, "indexed WHERE must match the full-scan semantics");
    sql_free_result(&result);

    memset(&result, 0, sizeof(result));
    rc = sql_execute(eng, "SELECT * FROM vectors WHERE tag = 'rare' OR tag = 'none'", &result);
    ASSERT(rc == 0, "indexed OR WHERE should succeed");
    ASSERT(result.row_count == 10, "OR of postings returns the union");
    for (size_t i = 1; i < result.row_count; i++)
        ASSERT(result.indices[i - 1] < result.indices[i], "indexed scan keeps ascending row order");
    sql_free_result(&result);

    char plan[1024];
    rc = sql_explain(eng, "SELECT * FROM vectors WHERE tag = 'rare'", plan, sizeof(plan));
    ASSERT(rc == 0, "explain should succeed");
    ASSERT(strstr(plan, "METADATA_INDEX") != NULL, "equality WHERE should be served by the metadata index");

    sql_destroy(eng);
    db_close(db);
    return 0;
}

/** @brief Run @p query and compare rows and cells with @p want, the answer of the same query over an unindexed database. */
static int same_answer(GV_SQLEngine *indexed, GV_SQLEngine *plain, const char *query)
{
    GV_SQLResult a, b;
    memset(&a, 0, sizeof(a));
    memset(&b, 0, sizeof(b));
    int ok = sql_execute(indexed, query, &a) == 0 && sql_execute(plain, query, &b) == 0 && a.row_count == b.row_count &&
             a.column_count == b.column_count;
    for (size_t i = 0; ok && i < a.row_count; i++) {
        ok = a.indices[i] == b.indices[i];
        if (ok && a.metadata_jsons) ok = strcmp(a.metadata_jsons[i], b.metadata_jsons[i]) == 0;
        for (size_t c = 0; ok && a.column_values && c < a.column_count; c++)
            ok = strcmp(a.column_values[i * a.column_count + c], b.column_values[i * a.column_count + c]) == 0;
    }
    if (!ok) fprintf(stderr, "answers differ: %s (%zu and %zu rows) %s\n", query, a.row_count, b.row_count, sql_last_error(indexed));
    sql_free_result(&a);
    sql_free_result(&b);
    return ok;
}

/** Every plan that uses the metadata index answers like a scan of all rows, before and after rows change. */
static int test_index_plans_match_scan(void) {
    static const char *const queries[] = {
        "SELECT COUNT(*) FROM v", "SELECT COUNT(*) FROM v WHERE n = 40", "SELECT * FROM v WHERE n = 40",
        "SELECT n FROM v WHERE n BETWEEN 10 AND 20", "SELECT n FROM v WHERE n > 10 AND n <= 20 AND tag = 't3'",
        "SELECT COUNT(*) FROM v WHERE tag != 't3'", "SELECT COUNT(*) FROM v WHERE NOT tag = 't3'",
        "SELECT n FROM v WHERE tag = 't3' AND NOT n < 100", "SELECT COUNT(*) FROM v WHERE tag LIKE 't1%'",
        "SELECT COUNT(*) FROM v WHERE tag LIKE '%2'", "SELECT COUNT(*) FROM v WHERE opt IS NULL",
        "SELECT COUNT(*) FROM v WHERE opt IS NOT NULL AND n < 50", "SELECT n FROM v WHERE n IN (1, 2, 3) OR tag IN ('t1', 't2')",
        "SELECT n FROM v WHERE n > 5 LIMIT 7", "SELECT n FROM v WHERE n = 41 LIMIT 7 OFFSET 3", "SELECT n FROM v WHERE tag > 't5' LIMIT 4",
        "SELECT tag, COUNT(*) FROM v GROUP BY tag", "SELECT opt, COUNT(*) FROM v GROUP BY opt", "SELECT opt, COUNT(*) FROM v WHERE n < 60 GROUP BY opt",
        "SELECT tag, COUNT(*) FROM v GROUP BY tag HAVING COUNT(*) > 95 ORDER BY tag DESC LIMIT 3", "SELECT tag, AVG(n) FROM v GROUP BY tag",
        "SELECT none, COUNT(*) FROM v GROUP BY none", "SELECT tag, opt, COUNT(*) FROM v GROUP BY tag, opt",
        "SELECT DISTINCT tag FROM v", "SELECT DISTINCT opt FROM v", "SELECT DISTINCT tag FROM v ORDER BY tag DESC LIMIT 2",
        "SELECT DISTINCT tag FROM v ORDER BY n", "SELECT DISTINCT tag FROM v WHERE n < 30 LIMIT 5 OFFSET 2", "SELECT DISTINCT tag, opt FROM v",
        "SELECT n FROM v ORDER BY n LIMIT 5", "SELECT n FROM v ORDER BY n DESC LIMIT 5", "SELECT opt FROM v ORDER BY opt LIMIT 5",
        "SELECT opt FROM v ORDER BY opt DESC LIMIT 40", "SELECT u FROM v ORDER BY u DESC LIMIT 5 OFFSET 2", "SELECT u FROM v ORDER BY u LIMIT 5",
        "SELECT mixed FROM v ORDER BY mixed DESC LIMIT 5", "SELECT u FROM v WHERE tag = 't3' ORDER BY u DESC LIMIT 5",
        "SELECT u FROM v WHERE n < 100 ORDER BY u LIMIT 5", "SELECT MAX(u) FROM v", "SELECT MIN(u), MAX(n), COUNT(*) FROM v", "SELECT MAX(mixed) FROM v",
        "SELECT DISTINCT tag FROM v ORDER BY u DESC LIMIT 3", "SELECT DISTINCT tag FROM v ORDER BY u LIMIT 3",
        "SELECT SUM(n), AVG(n) FROM v", "SELECT SUM(u) FROM v", "SELECT SUM(mixed), AVG(opt) FROM v", "SELECT SUM(distance) FROM v",
        "SELECT COUNT(*) FROM v WHERE u < 2e5", "SELECT u FROM v WHERE n < 1e2 ORDER BY opt LIMIT 9",
        "SELECT MAX(opt), SUM(n) FROM v", "SELECT MIN(none) FROM v", "SELECT MAX(u) FROM v WHERE tag = 't3'"
    };
    enum { ROWS = 2000 };
    GV_Database *db[2];
    GV_SQLEngine *eng[2];
    uint32_t rng = 11;
    for (int d = 0; d < 2; d++) {
        db[d] = db_open(NULL, 2, GV_INDEX_TYPE_FLAT);
        eng[d] = sql_create(db[d]);
        ASSERT(db[d] != NULL && eng[d] != NULL, "open");
    }
    metadata_index_destroy(db[1]->metadata_index);
    db[1]->metadata_index = NULL;
    for (int round = 0; round < 3; round++) {
        for (int i = 0; i < (round == 0 ? ROWS : 50); i++) {
            char tag[16], n[16], u[16], mixed[16], opt[16];
            const char *keys[] = { "tag", "n", "u", "mixed", "opt" }, *values[] = { tag, n, u, mixed, opt };
            rng = rng * 1664525u + 1013904223u;
            snprintf(tag, sizeof(tag), "t%u", (rng >> 8) % 20);
            snprintf(n, sizeof(n), "%u", (rng >> 12) % 200);
            snprintf(u, sizeof(u), "%u.5", (rng >> 7) % 1000000);
            snprintf(mixed, sizeof(mixed), i % 50 == 0 ? "x%d" : "%d", i);
            snprintf(opt, sizeof(opt), "%s", i % 3 == 0 ? "" : i % 3 == 1 ? "7" : "-8");
            for (int d = 0; d < 2; d++) {
                float x[2] = { (float)i, 1.0f };
                ASSERT(db_add_vector_with_rich_metadata(db[d], x, 2, keys, values, i % 4 == 0 ? 4 : 5) == 0, "add");
                if (i % 40 == 0) {
                    const char *twice[] = { "tag", "tag", "n" }, *last[] = { "t3", "t4", n };
                    ASSERT(db_add_vector_with_rich_metadata(db[d], x, 2, twice, last, 3) == 0, "add a key twice");
                }
            }
        }
        for (size_t q = 0; q < sizeof(queries) / sizeof(*queries); q++) ASSERT(same_answer(eng[0], eng[1], queries[q]), "same answer");
        ASSERT(same_answer(eng[0], eng[1], round ? "DELETE FROM v WHERE n BETWEEN 30 AND 45" : "DELETE FROM v WHERE n = 40"), "delete");
        ASSERT(same_answer(eng[0], eng[1], "UPDATE v SET n = '41' WHERE n > 190"), "update");
    }
    for (int d = 0; d < 2; d++) {
        sql_destroy(eng[d]);
        db_close(db[d]);
    }
    return 0;
}

/** DISTINCT ordered by another key keeps the group of the row that comes first, also when that row was added last. */
static int test_distinct_order_by_other_key(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_FLAT);
    GV_SQLEngine *eng = sql_create(db);
    const char *keys[] = { "c", "m" }, *rows[][2] = { { "a", "10" }, { "b", "20" }, { "a", "30" }, { "b", "5" } };
    const char *queries[] = { "SELECT DISTINCT c FROM v ORDER BY m DESC LIMIT 1", "SELECT DISTINCT c FROM v ORDER BY m LIMIT 1" };
    float x[2] = { 1.0f, 2.0f };
    GV_SQLResult r;
    for (int i = 0; i < 102; i++) {
        if (i == 100) {
            ASSERT(sql_execute(eng, queries[0], &r) == 0, "read before the last rows");
            sql_free_result(&r);
        }
        ASSERT(db_add_vector_with_rich_metadata(db, x, 2, keys, rows[i < 100 ? i % 2 : i - 98], 2) == 0, "add");
    }
    for (int i = 0; i < 2; i++) {
        ASSERT(sql_execute(eng, queries[i], &r) == 0 && r.row_count == 1, "one group");
        ASSERT(strcmp(r.column_values[0], i ? "b" : "a") == 0, "group of the first row");
        sql_free_result(&r);
    }
    sql_destroy(eng);
    db_close(db);
    return 0;
}

static int test_delete_counts(void) {
    GV_Database *db = create_skewed_db();
    ASSERT(db != NULL, "skewed db should build");
    GV_SQLEngine *eng = sql_create(db);
    ASSERT(eng != NULL, "sql engine create should succeed");

    GV_SQLResult result;
    int rc;
    memset(&result, 0, sizeof(result));
    rc = sql_execute(eng, "UPDATE vectors SET flag = 'x' WHERE tag = 'common' AND score = 1", &result);
    ASSERT(rc == 0, "UPDATE should succeed");
    size_t upd = 0;
    for (int i = 0; i < 200; i++) if (i % 20 != 0 && i % 7 == 1) upd++;
    ASSERT(result.indices[0] == upd, "UPDATE counts exactly the matching rows");
    sql_free_result(&result);

    memset(&result, 0, sizeof(result));
    rc = sql_execute(eng, "SELECT COUNT(*) FROM vectors WHERE flag = 'x'", &result);
    ASSERT(rc == 0 && result.indices[0] == upd, "updated metadata is visible through the index");
    sql_free_result(&result);

    memset(&result, 0, sizeof(result));
    rc = sql_execute(eng, "DELETE FROM vectors WHERE tag = 'rare' AND score = 0", &result);
    ASSERT(rc == 0, "DELETE should succeed");
    size_t first = 0;
    for (int i = 0; i < 200; i += 20) if (i % 7 == 0) first++;
    ASSERT(result.indices[0] == first, "DELETE counts exactly the matching rows");
    sql_free_result(&result);

    memset(&result, 0, sizeof(result));
    rc = sql_execute(eng, "DELETE FROM vectors WHERE tag = 'rare'", &result);
    ASSERT(rc == 0, "second DELETE should succeed");
    ASSERT(result.indices[0] == 10 - first, "already-deleted rows are not counted again");
    sql_free_result(&result);

    memset(&result, 0, sizeof(result));
    rc = sql_execute(eng, "DELETE FROM vectors WHERE tag = 'rare'", &result);
    ASSERT(rc == 0, "empty DELETE should succeed");
    ASSERT(result.indices[0] == 0, "DELETE with no live matches reports zero");
    sql_free_result(&result);

    sql_destroy(eng);
    db_close(db);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"Testing sql create/destroy...", test_create_destroy},
        {"Testing sql SELECT all...", test_select_all},
        {"Testing sql ANN query...", test_ann_query},
        {"Testing sql explain...", test_explain},
        {"Testing sql explain small buffer...", test_explain_small_buffer},
        {"Testing sql last error...", test_last_error},
        {"Testing sql free_result empty...", test_free_result_empty},
        {"Testing sql SELECT WHERE...", test_select_where},
        {"Testing sql SELECT projection list...", test_select_projection_list},
        {"Testing sql semicolon and <> ...", test_semicolon_and_not_equal_angle},
        {"Testing sql ORDER BY function syntax...", test_order_by_function_syntax},
        {"Testing sql EXPLAIN semicolon...", test_explain_trailing_semicolon},
        {"Testing sql DELETE...", test_delete},
        {"Testing sql UPDATE...", test_update},
        {"Testing sql projection columns...", test_projection_columns},
        {"Testing sql ORDER BY metadata...", test_order_by_metadata},
        {"Testing sql ORDER BY vector_distance DESC...", test_order_by_vector_distance_desc},
        {"Testing sql OFFSET...", test_offset},
        {"Testing sql WHERE IN...", test_where_in},
        {"Testing sql WHERE BETWEEN...", test_where_between},
        {"Testing sql WHERE IS NULL...", test_where_is_null},
        {"Testing sql aggregates SUM/MIN/MAX/AVG...", test_aggregates},
        {"Testing sql GROUP BY / HAVING...", test_group_by},
        {"Testing sql multi-aggregate without GROUP BY...", test_multi_aggregate_no_group},
        {"Testing sql DISTINCT...", test_distinct},
        {"Testing sql DISTINCT before ORDER/LIMIT...", test_distinct_before_limit},
        {"Testing sql LIKE wildcards...", test_like_wildcards},
        {"Testing sql string escapes...", test_string_escapes},
        {"Testing sql INSERT...", test_insert},
        {"Testing sql ANN + WHERE returns k...", test_ann_where_returns_k},
        {"Testing sql WHERE metadata-index pushdown...", test_where_index_pushdown},
        {"Testing sql index plans against a scan...", test_index_plans_match_scan},
        {"Testing sql DISTINCT ORDER BY another key...", test_distinct_order_by_other_key},
        {"Testing sql DELETE/UPDATE counts...", test_delete_counts},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    return passed == n ? 0 : 1;
}
