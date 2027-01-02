#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "storage/database.h"
#include "storage/bulk_import.h"
#include "../test_tmp.h"

static int failures = 0;
#define ASSERT(c, m) do { if (!(c)) { printf("FAIL: %s\n", (m)); failures++; } \
                          else { printf("ok: %s\n", (m)); } } while (0)

/** @brief 1 when row @p slot carries metadata @p key == @p want (NULL: absent). */
static int meta_is(GV_Database *db, size_t slot, const char *key, const char *want) {
    const char *got = db_get_metadata_value(db, slot, key);
    if (want == NULL) return got == NULL;
    if (got != NULL && strcmp(got, want) == 0) return 1;
    printf("  %s: got %s, want %s\n", key, got ? got : "(null)", want);
    return 0;
}

/** @brief Every metadata type survives, with and without an id, through both importers and a round trip. */
static void test_jsonl_values(void) {
    char in[512], out[512];
    gv_test_make_temp_path(in, sizeof(in), "gv_imp_vals", ".jsonl");
    gv_test_make_temp_path(out, sizeof(out), "gv_imp_out", ".jsonl");
    FILE *f = fopen(in, "w");
    fputs("{\"vector\":[1,0],\"metadata\":{\"s\":\"x\",\"i\":7,\"big\":9007199254740993,\"neg\":-3,\"f\":0.1,"
          "\"t\":true,\"no\":false,\"gone\":null,\"a\":[1,\"b\"],\"o\":{\"k\":2}}}\n", f);
    fputs("{\"id\":\"d\",\"vector\":[0,1],\"metadata\":{\"i\":7}}\n", f);
    fputs("{\"id\":42,\"vector\":[1,1]}\n", f);
    fputs("{\"id\":\"d\",\"vector\":[0,2],\"metadata\":{\"i\":8}}\n", f);
    fputs("{\"id\":{\"x\":1},\"vector\":[1,1]}\n", f);
    fputs("{\"vector\":[1,1],\"metadata\":[1]}\n", f);
    fputs("[1,2]\n", f);
    fclose(f);
    for (int which = 0; which < 2; which++) {
        GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_FLAT);
        if (which == 0) {
            GV_ImportReport r;
            ASSERT(db_import_jsonl(db, in, &r) == 0 && r.imported == 4 && r.errors == 3, "typed jsonl counts (4/3)");
        } else {
            ASSERT(db_import_json(db, in) == 4, "db_import_json counts the same rows");
        }
        ASSERT(meta_is(db, 0, "s", "x") && meta_is(db, 0, "i", "7") && meta_is(db, 0, "neg", "-3") &&
               meta_is(db, 0, "f", "0.1") && meta_is(db, 0, "t", "true") && meta_is(db, 0, "no", "false") &&
               meta_is(db, 0, "gone", NULL), "scalars kept on a row without an id");
        ASSERT(meta_is(db, 0, "big", "9007199254740993"), "64-bit integer kept exactly");
        ASSERT(meta_is(db, 0, "a", "[1,\"b\"]") && meta_is(db, 0, "o", "{\"k\":2}"), "nested values kept as JSON");
        size_t at = 0;
        float v[2];
        ASSERT(db_get_by_id(db, "42", v, 2, NULL, NULL) == 0, "integer id resolvable");
        ASSERT(db_get_by_id(db, "d", v, 2, NULL, &at) == 0 && v[1] == 2.0f && meta_is(db, at, "i", "8"),
               "a repeated id replaces the row");
        ASSERT(db_export_json(db, out) == 3, "export live rows");
        GV_Database *back = db_open(NULL, 2, GV_INDEX_TYPE_FLAT);
        ASSERT(db_import_json(back, out) == 3 && db_get_by_id(back, "d", v, 2, NULL, NULL) == 0,
               "ids survive export and import");
        db_close(back);
        db_close(db);
    }
    remove(in);
    remove(out);
}

/** @brief Rows, refusals and repeated ids count the same when a file spans several insert chunks. */
static void test_long_files(void) {
    char path[2][512];
    gv_test_make_temp_path(path[0], sizeof(path[0]), "gv_imp_long", ".csv");
    gv_test_make_temp_path(path[1], sizeof(path[1]), "gv_imp_long", ".jsonl");
    for (int json = 0; json < 2; json++) {
        FILE *f = fopen(path[json], "w");
        for (int i = 0; i < 1000; i++) {
            if (i % 100 == 50) fputs(json ? "{\"vector\":[1]}\n" : "bad,1\n", f);
            else fprintf(f, json ? "{\"id\":\"r%d\",\"vector\":[%d,1],\"metadata\":{\"n\":%d}}\n" : "r%d,%d,1\n", i % 300, i, i);
        }
        fclose(f);
        GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_HNSW);
        GV_ImportReport r = {0, 0, 0};
        int rc = json ? db_import_jsonl(db, path[json], &r) : db_import_csv(db, path[json], ',', 0, 0, &r);
        ASSERT(rc == 0 && r.imported == 990 && r.errors == 10, "counts across chunks");
        ASSERT(database_live_count(db) == 297, "one live row per id");
        float v[2];
        size_t at = 0;
        ASSERT(db_get_by_id(db, "r7", v, 2, NULL, &at) == 0 && v[0] == 907.0f, "the last row of an id wins");
        if (json) ASSERT(meta_is(db, at, "n", "907"), "with its metadata");
        db_close(db);
        remove(path[json]);
    }
}

int main(void) {
    test_jsonl_values();
    test_long_files();
    const size_t D = 4;
    GV_Database *db = db_open(NULL, D, GV_INDEX_TYPE_HNSW);
    ASSERT(db != NULL, "open db");

    char csv_path[512], jsonl_path[512], nope_path[512];
    gv_test_make_temp_path(csv_path, sizeof(csv_path), "gv_imp", ".csv");
    gv_test_make_temp_path(jsonl_path, sizeof(jsonl_path), "gv_imp", ".jsonl");
    gv_test_make_temp_path(nope_path, sizeof(nope_path), "gv_nope", ".csv");

    FILE *f = fopen(csv_path, "w");
    fputs("id,x0,x1,x2,x3\n", f);
    fputs("a,1,0,0,0\n", f);
    fputs("b,0,1,0,0\n", f);
    fputs("c,0,0,1,0\n", f);
    fputs("# comment line\n", f);
    fputs("bad,1,2\n", f);
    fclose(f);

    GV_ImportReport r;
    ASSERT(db_import_csv(db, csv_path, ',', 1, 0, &r) == 0, "csv import ok");
    ASSERT(r.imported == 3 && r.skipped == 1 && r.errors == 1, "csv counts (3/1/1)");
    size_t idx;
    ASSERT(db_get_index_by_id(db, "b", &idx) == 0, "csv id 'b' resolvable");

    FILE *j = fopen(jsonl_path, "w");
    fputs("{\"id\":\"d\",\"vector\":[0,0,0,1],\"metadata\":{\"cat\":\"x\"}}\n", j);
    fputs("{\"vector\":[1,1,0,0]}\n", j);
    fputs("\n", j);
    fputs("{\"vector\":[1,2]}\n", j);
    fputs("not json\n", j);
    fclose(j);

    GV_ImportReport r2;
    ASSERT(db_import_jsonl(db, jsonl_path, &r2) == 0, "jsonl import ok");
    ASSERT(r2.imported == 2 && r2.skipped == 1 && r2.errors == 2, "jsonl counts (2/1/2)");
    ASSERT(db_get_index_by_id(db, "d", &idx) == 0, "jsonl id 'd' resolvable");

    ASSERT(db_import_csv(NULL, csv_path, ',', 1, 0, &r) == -1, "null db -> -1");
    ASSERT(db_import_csv(db, nope_path, ',', 1, 0, &r) == -1, "missing file -> -1");

    db_close(db);
    remove(csv_path); remove(jsonl_path);
    printf(failures ? "\nSOME TESTS FAILED (%d)\n" : "\nALL BULK-IMPORT TESTS PASSED\n", failures);
    return failures ? 1 : 0;
}
