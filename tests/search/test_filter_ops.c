#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "search/filter_ops.h"
#include "storage/database.h"
#include "search/distance.h"
#include "admin/cdc.h"
#include "../test_tmp.h"

#define DIM 4

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static GV_Database *make_db_at(const char *path) {
    GV_Database *db = db_open(path, DIM, GV_INDEX_TYPE_FLAT);
    if (!db) return NULL;

    float v0[] = {1.0f, 0.0f, 0.0f, 0.0f};
    float v1[] = {0.0f, 1.0f, 0.0f, 0.0f};
    float v2[] = {0.0f, 0.0f, 1.0f, 0.0f};
    float v3[] = {0.0f, 0.0f, 0.0f, 1.0f};
    float v4[] = {0.5f, 0.5f, 0.0f, 0.0f};

    db_add_vector_with_metadata(db, v0, DIM, "color", "red");
    db_add_vector_with_metadata(db, v1, DIM, "color", "blue");
    db_add_vector_with_metadata(db, v2, DIM, "color", "red");
    db_add_vector_with_metadata(db, v3, DIM, "color", "green");
    db_add_vector_with_metadata(db, v4, DIM, "color", "blue");

    return db;
}

static GV_Database *make_db(void) { return make_db_at(NULL); }

static int test_count_by_filter(void) {
    GV_Database *db = make_db();
    ASSERT(db != NULL, "make_db should succeed");

    int count = db_count_by_filter(db, "color == \"red\"");
    ASSERT(count == 2, "should have 2 red vectors");

    count = db_count_by_filter(db, "color == \"blue\"");
    ASSERT(count == 2, "should have 2 blue vectors");

    count = db_count_by_filter(db, "color == \"green\"");
    ASSERT(count == 1, "should have 1 green vector");

    count = db_count_by_filter(db, "color == \"purple\"");
    ASSERT(count == 0, "should have 0 purple vectors");

    db_close(db);
    return 0;
}

static int test_find_by_filter(void) {
    GV_Database *db = make_db();
    ASSERT(db != NULL, "make_db should succeed");

    size_t indices[10];
    int n = db_find_by_filter(db, "color == \"red\"", indices, 10);
    ASSERT(n == 2, "should find 2 red vectors");
    /* Indices 0 and 2 are red */
    int found0 = 0, found2 = 0;
    for (int i = 0; i < n; i++) {
        if (indices[i] == 0) found0 = 1;
        if (indices[i] == 2) found2 = 1;
    }
    ASSERT(found0 && found2, "should find indices 0 and 2 for red");

    db_close(db);
    return 0;
}

static int test_delete_by_filter(void) {
    GV_Database *db = make_db();
    ASSERT(db != NULL, "make_db should succeed");

    int deleted = db_delete_by_filter(db, "color == \"green\"");
    ASSERT(deleted == 1, "should delete 1 green vector");

    int count = db_count_by_filter(db, "color == \"green\"");
    ASSERT(count == 0, "no green vectors should remain after delete");

    db_close(db);
    return 0;
}

static int test_update_metadata_by_filter(void) {
    GV_Database *db = make_db();
    ASSERT(db != NULL, "make_db should succeed");

    const char *keys[] = {"color"};
    const char *vals[] = {"yellow"};
    int updated = db_update_metadata_by_filter(db, "color == \"red\"",
                                                   keys, vals, 1);
    ASSERT(updated == 2, "should update metadata on exactly 2 red vectors");

    int count = db_count_by_filter(db, "color == \"yellow\"");
    ASSERT(count == 2, "should now have 2 yellow vectors");

    count = db_count_by_filter(db, "color == \"red\"");
    ASSERT(count == 0, "should have 0 red vectors after update");

    db_close(db);
    return 0;
}

static int test_update_by_filter(void) {
    GV_Database *db = make_db();
    ASSERT(db != NULL, "make_db should succeed");

    float new_data[] = {0.25f, 0.25f, 0.25f, 0.25f};
    int updated = db_update_by_filter(db, "color == \"blue\"", new_data, DIM);
    ASSERT(updated == 2, "should update 2 blue vectors");

    const float *v1 = database_get_vector(db, 1);
    if (v1) {
        ASSERT(v1[0] > 0.2f && v1[0] < 0.3f, "updated vector should have new data");
    }

    db_close(db);
    return 0;
}

static int test_filter_no_match(void) {
    GV_Database *db = make_db();
    ASSERT(db != NULL, "make_db should succeed");

    int deleted = db_delete_by_filter(db, "color == \"nonexistent\"");
    ASSERT(deleted == 0, "deleting non-matching filter should delete 0");

    size_t indices[10];
    int n = db_find_by_filter(db, "color == \"nonexistent\"", indices, 10);
    ASSERT(n == 0, "finding non-matching filter should return 0");

    db_close(db);
    return 0;
}

static int test_find_max_count(void) {
    GV_Database *db = make_db();
    ASSERT(db != NULL, "make_db should succeed");

    size_t indices[1];
    int n = db_find_by_filter(db, "color == \"red\"", indices, 1);
    ASSERT(n == 1, "should return at most max_count results");

    db_close(db);
    return 0;
}

static int test_mutations_emit_cdc_after_commit(void) {
    GV_Database *db = make_db();
    ASSERT(db != NULL, "make_db should succeed");
    GV_CDCConfig cfg;
    cdc_config_init(&cfg);
    GV_CDCStream *stream = cdc_create(&cfg);
    ASSERT(stream != NULL, "cdc stream");
    db_set_cdc_stream(db, stream);
    GV_CDCCursor cur = cdc_get_cursor(stream);

    ASSERT(db_delete_by_filter(db, "color == \"red\"") == 2, "delete 2 red rows");
    GV_CDCEvent ev[8];
    int n = cdc_poll(stream, &cur, ev, 8);
    int ok = n == 2;
    size_t seen = 0;
    for (int i = 0; ok && i < n; i++) {
        if (ev[i].type != GV_CDC_DELETE || (ev[i].vector_index != 0 && ev[i].vector_index != 2)) ok = 0;
        seen |= (size_t)1 << ev[i].vector_index;
    }
    if (n > 0) cdc_free_events(ev, (size_t)n);
    ASSERT(ok && seen == ((1u << 0) | (1u << 2)), "one DELETE event per deleted red row");

    float nd[DIM] = {0.1f, 0.2f, 0.3f, 0.4f};
    ASSERT(db_update_by_filter(db, "color == \"blue\"", nd, DIM) == 2, "update 2 blue rows");
    n = cdc_poll(stream, &cur, ev, 8);
    ok = n == 2;
    for (int i = 0; ok && i < n; i++) {
        if (ev[i].type != GV_CDC_UPDATE || (ev[i].vector_index != 1 && ev[i].vector_index != 4)) ok = 0;
    }
    if (n > 0) cdc_free_events(ev, (size_t)n);
    ASSERT(ok, "one UPDATE event per updated blue row");

    ASSERT(db_update_by_filter(db, "color == \"blue\"", nd, DIM + 1) == -1, "dimension mismatch rejected");

    db_set_cdc_stream(db, NULL);
    cdc_destroy(stream);
    db_close(db);
    return 0;
}

static int test_filter_mutations_persist(void) {
    char path[512], wal[600];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_filter_ops", ".db") == 0, "temp path");
    snprintf(wal, sizeof(wal), "%s.wal", path);
    remove(path);
    remove(wal);

    GV_Database *db = make_db_at(path);
    ASSERT(db != NULL, "open persistent db");
    float nd[DIM] = {0.25f, 0.25f, 0.25f, 0.25f};
    ASSERT(db_delete_by_filter(db, "color == \"green\"") == 1, "delete green");
    ASSERT(db_update_by_filter(db, "color == \"blue\"", nd, DIM) == 2, "update blue");
    const char *k[] = {"tag"};
    const char *v[] = {"x"};
    ASSERT(db_update_metadata_by_filter(db, "color == \"red\"", k, v, 1) == 2, "tag red");
    db_close(db);

    db = db_open(path, DIM, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "reopen persistent db");
    int green = db_count_by_filter(db, "color == \"green\"");
    int tagged = db_count_by_filter(db, "tag == \"x\"");
    const float *v1 = database_get_vector(db, 1);
    int data_ok = v1 != NULL && v1[0] > 0.2f && v1[0] < 0.3f;
    db_close(db);
    remove(path);
    remove(wal);
    ASSERT(green == 0, "delete survives reopen");
    ASSERT(tagged == 2, "metadata update survives reopen");
    ASSERT(data_ok, "vector update survives reopen");
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"Testing filter count by filter...",            test_count_by_filter},
        {"Testing filter find by filter...",             test_find_by_filter},
        {"Testing filter delete by filter...",           test_delete_by_filter},
        {"Testing filter update metadata by filter...",  test_update_metadata_by_filter},
        {"Testing filter update vector by filter...",    test_update_by_filter},
        {"Testing filter no match...",                   test_filter_no_match},
        {"Testing filter find max count...",             test_find_max_count},
        {"Testing filter mutations emit CDC...",         test_mutations_emit_cdc_after_commit},
        {"Testing filter mutations persist...",          test_filter_mutations_persist},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    return passed == n ? 0 : 1;
}
