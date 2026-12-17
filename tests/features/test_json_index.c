#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <stdint.h>
#include <sys/stat.h>
#include "features/json_index.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static int test_create_destroy(void) {
    GV_JSONPathIndex *idx = json_index_create();
    ASSERT(idx != NULL, "json index creation");
    json_index_destroy(idx);
    json_index_destroy(NULL);
    return 0;
}

static int test_add_remove_path(void) {
    GV_JSONPathIndex *idx = json_index_create();
    ASSERT(idx != NULL, "index creation");

    GV_JSONPathConfig pcfg;
    pcfg.path = "name";
    pcfg.type = GV_JP_STRING;
    int rc = json_index_add_path(idx, &pcfg);
    ASSERT(rc == 0, "add path 'name'");

    pcfg.path = "age";
    pcfg.type = GV_JP_INT;
    rc = json_index_add_path(idx, &pcfg);
    ASSERT(rc == 0, "add path 'age'");

    rc = json_index_remove_path(idx, "name");
    ASSERT(rc == 0, "remove path 'name'");

    rc = json_index_remove_path(idx, "nonexistent");
    ASSERT(rc == -1, "remove non-existent path should return -1");

    json_index_destroy(idx);
    return 0;
}

static int test_insert_lookup_string(void) {
    GV_JSONPathIndex *idx = json_index_create();
    ASSERT(idx != NULL, "index creation");

    GV_JSONPathConfig pcfg;
    pcfg.path = "city";
    pcfg.type = GV_JP_STRING;
    json_index_add_path(idx, &pcfg);

    const char *json1 = "{\"city\": \"Seattle\"}";
    const char *json2 = "{\"city\": \"Portland\"}";
    const char *json3 = "{\"city\": \"Seattle\"}";

    int rc = json_index_insert(idx, 0, json1);
    ASSERT(rc == 0, "insert json1 at vector_index 0");
    rc = json_index_insert(idx, 1, json2);
    ASSERT(rc == 0, "insert json2 at vector_index 1");
    rc = json_index_insert(idx, 2, json3);
    ASSERT(rc == 0, "insert json3 at vector_index 2");

    size_t out[10];
    int found = json_index_lookup_string(idx, "city", "Seattle", out, 10);
    ASSERT(found == 2, "lookup 'Seattle' should return 2 results");

    found = json_index_lookup_string(idx, "city", "Portland", out, 10);
    ASSERT(found == 1, "lookup 'Portland' should return 1 result");
    ASSERT(out[0] == 1, "Portland result should be vector_index 1");

    json_index_destroy(idx);
    return 0;
}

static int test_insert_lookup_int_range(void) {
    GV_JSONPathIndex *idx = json_index_create();
    ASSERT(idx != NULL, "index creation");

    GV_JSONPathConfig pcfg;
    pcfg.path = "score";
    pcfg.type = GV_JP_INT;
    json_index_add_path(idx, &pcfg);

    json_index_insert(idx, 0, "{\"score\": 10}");
    json_index_insert(idx, 1, "{\"score\": 50}");
    json_index_insert(idx, 2, "{\"score\": 90}");
    json_index_insert(idx, 3, "{\"score\": 30}");

    size_t out[10];
    int found = json_index_lookup_int_range(idx, "score", 20, 60, out, 10);
    ASSERT(found == 2, "int range [20,60] should match 2 entries (30 and 50)");

    found = json_index_lookup_int_range(idx, "score", 0, 100, out, 10);
    ASSERT(found == 4, "int range [0,100] should match all 4 entries");

    json_index_destroy(idx);
    return 0;
}

static int test_remove_entries(void) {
    GV_JSONPathIndex *idx = json_index_create();
    ASSERT(idx != NULL, "index creation");

    GV_JSONPathConfig pcfg;
    pcfg.path = "tag";
    pcfg.type = GV_JP_STRING;
    json_index_add_path(idx, &pcfg);

    json_index_insert(idx, 0, "{\"tag\": \"alpha\"}");
    json_index_insert(idx, 1, "{\"tag\": \"beta\"}");

    ASSERT(json_index_count(idx, "tag") == 2, "count should be 2 before remove");

    int rc = json_index_remove(idx, 0);
    ASSERT(rc == 0, "remove vector_index 0");
    ASSERT(json_index_count(idx, "tag") == 1, "count should be 1 after remove");

    json_index_destroy(idx);
    return 0;
}

static int test_count(void) {
    GV_JSONPathIndex *idx = json_index_create();
    ASSERT(idx != NULL, "index creation");

    size_t c = json_index_count(idx, "no_such_path");
    ASSERT(c == 0, "count on unregistered path should be 0");

    GV_JSONPathConfig pcfg;
    pcfg.path = "x";
    pcfg.type = GV_JP_FLOAT;
    json_index_add_path(idx, &pcfg);

    ASSERT(json_index_count(idx, "x") == 0, "count on empty path should be 0");

    json_index_insert(idx, 0, "{\"x\": 1.5}");
    ASSERT(json_index_count(idx, "x") == 1, "count after one insert should be 1");

    json_index_destroy(idx);
    return 0;
}

static int test_save_load(void) {
    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "test_json_index", ".bin") == 0,
           "make temp path");
    GV_JSONPathIndex *idx = json_index_create();
    ASSERT(idx != NULL, "index creation");

    GV_JSONPathConfig pcfg;
    pcfg.path = "name";
    pcfg.type = GV_JP_STRING;
    json_index_add_path(idx, &pcfg);

    json_index_insert(idx, 0, "{\"name\": \"alice\"}");
    json_index_insert(idx, 1, "{\"name\": \"bob\"}");

    int rc = json_index_save(idx, path);
    ASSERT(rc == 0, "save index");
    json_index_destroy(idx);

    GV_JSONPathIndex *loaded = json_index_load(path);
    ASSERT(loaded != NULL, "load index");
    ASSERT(json_index_count(loaded, "name") == 2, "loaded index should have 2 entries");

    size_t out[10];
    int found = json_index_lookup_string(loaded, "name", "alice", out, 10);
    ASSERT(found == 1, "lookup 'alice' in loaded index should return 1");

    json_index_destroy(loaded);
    unlink(path);
    return 0;
}

/** @brief Write a GV_JPI v1 header plus one path whose body is @p body. */
static int write_crafted(const char *path, uint32_t type, const unsigned char *body, size_t body_len) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    unsigned char hdr[] = { 'G', 'V', '_', 'J', 'P', 'I', 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 'x' };
    unsigned char t[4] = { (unsigned char)type, 0, 0, 0 };
    int ok = fwrite(hdr, 1, sizeof(hdr), f) == sizeof(hdr) && fwrite(t, 1, 4, f) == 4 &&
             fwrite(body, 1, body_len, f) == body_len;
    return (fclose(f) == 0 && ok) ? 0 : -1;
}

static int test_load_rejects_crafted(void) {
    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "test_json_index_bad", ".bin") == 0, "temp path");

    unsigned char huge_cnt[8] = { 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x0f };
    ASSERT(write_crafted(path, 0, huge_cnt, sizeof(huge_cnt)) == 0, "write huge count");
    ASSERT(json_index_load(path) == NULL, "huge entry count rejected");

    unsigned char huge_slen[20] = { 1, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0, 0, 0, 0, 0 };
    ASSERT(write_crafted(path, 0, huge_slen, sizeof(huge_slen)) == 0, "write huge slen");
    ASSERT(json_index_load(path) == NULL, "UINT32_MAX string length rejected");

    unsigned char empty[8] = { 0 };
    ASSERT(write_crafted(path, 99, empty, sizeof(empty)) == 0, "write bad type");
    ASSERT(json_index_load(path) == NULL, "unknown type rejected");

    unsigned char short_body[24] = { 2, 0, 0, 0, 0, 0, 0, 0,  9, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0,
    };
    ASSERT(write_crafted(path, 1, short_body, sizeof(short_body)) == 0, "write truncated int path");
    ASSERT(json_index_load(path) == NULL, "truncated int entries rejected");

    ASSERT(write_crafted(path, 1, empty, sizeof(empty)) == 0, "write empty int path");
    GV_JSONPathIndex *ok = json_index_load(path);
    ASSERT(ok != NULL && json_index_count(ok, "x") == 0, "well-formed empty path loads");
    json_index_destroy(ok);
    unlink(path);
    return 0;
}

static int test_save_failure_keeps_old(void) {
    char dir[512], path[600];
    ASSERT(gv_test_make_temp_path(dir, sizeof(dir), "test_json_index_dir", "") == 0, "temp dir");
    ASSERT(gv_test_mkdir(dir) == 0, "mkdir");
    snprintf(path, sizeof(path), "%s/idx.bin", dir);

    GV_JSONPathIndex *idx = json_index_create();
    GV_JSONPathConfig pcfg = { .path = "n", .type = GV_JP_INT };
    ASSERT(idx && json_index_add_path(idx, &pcfg) == 0, "add path");
    ASSERT(json_index_insert(idx, 0, "{\"n\": 1}") == 0, "insert");
    ASSERT(json_index_save(idx, path) == 0, "first save");
    ASSERT(json_index_insert(idx, 1, "{\"n\": 2}") == 0, "insert 2");
#ifndef _WIN32
    if (geteuid() != 0 && chmod(dir, 0500) == 0) {
        ASSERT(json_index_save(idx, path) != 0, "save reports failure when temp file cannot be created");
        chmod(dir, 0700);
    }
#endif
    json_index_destroy(idx);

    GV_JSONPathIndex *r = json_index_load(path);
    size_t n = r ? json_index_count(r, "n") : 0;
    json_index_destroy(r);
    unlink(path);
    rmdir(dir);
    ASSERT(n == 1, "previous file intact");
    return 0;
}

static int test_float_range_lookup(void) {
    GV_JSONPathIndex *idx = json_index_create();
    ASSERT(idx != NULL, "index creation");

    GV_JSONPathConfig pcfg;
    pcfg.path = "weight";
    pcfg.type = GV_JP_FLOAT;
    json_index_add_path(idx, &pcfg);

    json_index_insert(idx, 0, "{\"weight\": 1.5}");
    json_index_insert(idx, 1, "{\"weight\": 3.7}");
    json_index_insert(idx, 2, "{\"weight\": 5.2}");

    size_t out[10];
    int found = json_index_lookup_float_range(idx, "weight", 2.0, 4.0, out, 10);
    ASSERT(found == 1, "float range [2.0,4.0] should match 1 entry (3.7)");
    ASSERT(out[0] == 1, "matched entry should be vector_index 1");

    json_index_destroy(idx);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

/** @brief Removal drops exactly one slot's entries across types, before and after a reload. */
static int test_remove_many(void) {
    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "test_json_rm", ".bin") == 0, "temp path");
    GV_JSONPathIndex *idx = json_index_create();
    ASSERT(idx != NULL, "create");
    GV_JSONPathConfig c1 = { .path = "n", .type = GV_JP_INT };
    GV_JSONPathConfig c2 = { .path = "s", .type = GV_JP_STRING };
    GV_JSONPathConfig c3 = { .path = "b", .type = GV_JP_BOOL };
    ASSERT(json_index_add_path(idx, &c1) == 0 && json_index_add_path(idx, &c2) == 0 &&
           json_index_add_path(idx, &c3) == 0, "add paths");
    const size_t N = 3000;
    char doc[128];
    for (size_t i = 0; i < N; i++) {
        snprintf(doc, sizeof(doc), "{\"n\": %zu, \"s\": \"v%zu\", \"b\": %s}",
                 i % 7, i % 5, (i & 1) ? "true" : "false");
        ASSERT(json_index_insert(idx, i, doc) == 0, "insert");
    }
    for (size_t i = 0; i < N; i += 3) ASSERT(json_index_remove(idx, i) == 0, "remove");
    size_t live = N - (N + 2) / 3;
    ASSERT(json_index_count(idx, "n") == live && json_index_count(idx, "s") == live &&
           json_index_count(idx, "b") == live, "counts after remove");

    ASSERT(json_index_save(idx, path) == 0, "save");
    json_index_destroy(idx);
    idx = json_index_load(path);
    ASSERT(idx != NULL, "load");
    for (size_t i = 1; i < N; i += 3) ASSERT(json_index_remove(idx, i) == 0, "remove after load");
    live -= (N + 1) / 3;
    ASSERT(json_index_count(idx, "n") == live && json_index_count(idx, "s") == live, "counts after reload");

    size_t *out = malloc(N * sizeof(size_t));
    ASSERT(out != NULL, "alloc");
    int n = json_index_lookup_int_range(idx, "n", 0, 6, out, N);
    ASSERT(n == (int)live, "range sees every survivor");
    for (int k = 0; k < n; k++) ASSERT(out[k] % 3 == 2, "only untouched slots remain");
    n = json_index_lookup_string(idx, "s", "v2", out, N);
    for (int k = 0; k < n; k++) ASSERT(out[k] % 5 == 2 && out[k] % 3 == 2, "string lookup survivors");
    free(out);
    json_index_destroy(idx);
    remove(path);
    return 0;
}

int main(void) {
    TestCase tests[] = {
        {"Testing create/destroy...",          test_create_destroy},
        {"Testing add/remove path...",         test_add_remove_path},
        {"Testing insert/lookup string...",    test_insert_lookup_string},
        {"Testing insert/lookup int range...", test_insert_lookup_int_range},
        {"Testing remove entries...",          test_remove_entries},
        {"Testing count...",                   test_count},
        {"Testing save/load...",               test_save_load},
        {"Testing float range lookup...",      test_float_range_lookup},
        {"Testing load rejects crafted files...", test_load_rejects_crafted},
        {"Testing failed save keeps old file...", test_save_failure_keeps_old},
        {"Testing remove many...",             test_remove_many},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    return passed == n ? 0 : 1;
}
