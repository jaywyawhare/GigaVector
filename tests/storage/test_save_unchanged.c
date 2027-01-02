/** A save of an unchanged database keeps its files; every kind of change, and any tampering, is written again. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifndef _WIN32
#include <unistd.h>
#endif

#include "index/ivf_retrain.h"
#include "storage/database.h"
#include "storage/db_internal.h"
#include "storage/db_text.h"
#include "../test_tmp.h"

#define CHECK(c)                                                                          \
    do {                                                                                  \
        if (!(c)) {                                                                       \
            fprintf(stderr, "FAIL line %d (index type %d): %s\n", __LINE__, g_type, #c);  \
            exit(1);                                                                      \
        }                                                                                 \
    } while (0)

#define DIM 16
#define ROWS 600

static int g_type, g_steps;
static char g_path[512];
static float g_rows[ROWS + 64][DIM];

static void count_step(const char *step) { g_steps += strcmp(step, "prepared") == 0; }

/** Save and report whether a snapshot was written. */
static int saved(GV_Database *db) {
    g_steps = 0;
    CHECK(db_save(db, NULL) == 0);
    return g_steps;
}

static void side(char *out, const char *suffix) { snprintf(out, 600, "%s%s", g_path, suffix); }

static void clean(void) {
    char p[600];
    static const char *const s[] = {"", ".wal", ".wal.links", ".ids", ".text", ".lock", ".diskann", ".diskann.index", ".old"};
    for (size_t i = 0; i < sizeof(s) / sizeof(s[0]); i++) {
        side(p, s[i]);
        remove(p);
    }
}

static GV_Database *open_db(void) {
    GV_Database *db = db_open(g_path, DIM, (GV_IndexType)g_type);
    CHECK(db != NULL);
    return db;
}

static int keeps_metadata(void) { return g_type != GV_INDEX_TYPE_IVFFLAT; }

static GV_Database *build(void) {
    clean();
    GV_Database *db = open_db();
    if (g_type == GV_INDEX_TYPE_IVFFLAT) CHECK(db_ivfflat_train(db, g_rows[0], ROWS, DIM) == 0);
    for (int i = 0; i < ROWS; i++) {
        char id[32];
        snprintf(id, sizeof(id), "p%d", i);
        CHECK(db_add_vector_with_id(db, id, g_rows[i], DIM) == 0);
    }
    CHECK(saved(db));
    return db;
}

/** Both the unchanged save and the copies of it must leave the same bytes and the same search results. */
static void test_unchanged(void) {
    GV_Database *db = build();
    size_t n0, n1;
    unsigned char *a = gv_test_read_file(g_path, &n0);
    CHECK(!saved(db) && !saved(db) && db_wal_checkpoint(db) == 0 && !g_steps);
    unsigned char *b = gv_test_read_file(g_path, &n1);
    CHECK(a && b && n0 == n1 && memcmp(a, b, n0) == 0);
    free(a);
    free(b);
    char other[600];
    side(other, ".old");
    g_steps = 0;
    CHECK(db_save(db, other) == 0 && g_steps == 1);
    CHECK(!saved(db));
    GV_SearchResult want[5], got[5];
    memset(want, 0, sizeof(want));
    memset(got, 0, sizeof(got));
    int n = db_search(db, g_rows[3], 5, want, GV_DISTANCE_EUCLIDEAN);
    db_close(db);
    db = open_db();
    CHECK(saved(db) == (g_type != GV_INDEX_TYPE_HNSW));
    CHECK(!saved(db));
    CHECK(n > 0 && db_search(db, g_rows[3], 5, got, GV_DISTANCE_EUCLIDEAN) == n);
    for (int i = 0; i < n; i++) CHECK(want[i].id == got[i].id && want[i].distance == got[i].distance);
    db_close(db);
}

/** Every change is in the snapshot itself: the log is taken away before the reopen. */
static void test_changes(void) {
    GV_Database *db = build();
    float v[DIM];
    const char *k = "color", *red = "red";
    CHECK(db_update_vector(db, 5, g_rows[ROWS + 1], DIM) == 0 && saved(db) && !saved(db));
    CHECK(db_add_vector_with_id(db, "new", g_rows[ROWS + 2], DIM) == 0 && saved(db) && !saved(db));
    CHECK(db_delete_vector_by_index(db, 7) == 0 && saved(db) && !saved(db));
    if (keeps_metadata()) CHECK(db_update_vector_metadata(db, 9, &k, &red, 1) == 0 && saved(db) && !saved(db));
    CHECK(db_delete_vector_by_index(db, 7) != 0 && !saved(db));

    CHECK(db_set_wal(db, NULL) == 0 && db_update_vector(db, 11, g_rows[ROWS + 3], DIM) == 0);
    CHECK(saved(db) && saved(db));
    char wal[600];
    side(wal, ".wal");
    CHECK(db_set_wal(db, NULL) == 0 && db_update_vector(db, 12, g_rows[ROWS + 4], DIM) == 0);
    CHECK(db_set_wal(db, wal) == 0 && saved(db) && !saved(db));
    /* An IVF index counts only live rows once it is loaded, and one row is deleted. */
    size_t count = database_count(db) - (g_type == GV_INDEX_TYPE_IVFFLAT);
    db_close(db);
    remove(wal);
    db = open_db();
    CHECK(database_count(db) == count);
    if (keeps_metadata()) {
        CHECK(db_get_vector_copy(db, 5, v, DIM, NULL) == 0 && memcmp(v, g_rows[ROWS + 1], sizeof(v)) == 0);
        CHECK(db_get_vector_copy(db, 11, v, DIM, NULL) == 0 && memcmp(v, g_rows[ROWS + 3], sizeof(v)) == 0);
        CHECK(db_get_vector_copy(db, 12, v, DIM, NULL) == 0 && memcmp(v, g_rows[ROWS + 4], sizeof(v)) == 0);
        CHECK(database_is_deleted(db, 7) == 1);
        const char *c = db_get_metadata_value(db, 9, k);
        CHECK(c != NULL && strcmp(c, red) == 0);
    }
    db_close(db);
}

static void test_unlogged(void) {
    GV_Database *db = build();
    if (g_type == GV_INDEX_TYPE_HNSW) CHECK(db_set_ef_construction(db, 77) == 0 && saved(db) && !saved(db));
    if (g_type == GV_INDEX_TYPE_IVFFLAT) {
        CHECK(ivf_retrain_trigger(db) == 0);
        ivf_retrain_stop(db);
        CHECK(saved(db) && !saved(db));
    }
    if (g_type == GV_INDEX_TYPE_HNSW || g_type == GV_INDEX_TYPE_FLAT) {
        char text[600];
        side(text, ".text");
        CHECK(db_text_enable(db, GV_ID_META_KEY, NULL) == 0 && saved(db) && !saved(db));
        CHECK(remove(text) == 0 && saved(db) && !saved(db));
        db_close(db);
        db = open_db();
        CHECK(db_text_field(db, NULL, 0) > 0);
        CHECK(db_text_disable(db) == 0 && saved(db) && !saved(db));
    }
    db_close(db);
}

/** A snapshot that was removed, replaced or cut is not mistaken for the one this database wrote. */
static void test_tampering(void) {
    GV_Database *db = build();
    char old[600];
    size_t n;
    side(old, ".old");
    CHECK(remove(g_path) == 0 && saved(db) && !saved(db));
    unsigned char *a = gv_test_read_file(g_path, &n);
    CHECK(rename(g_path, old) == 0 && gv_test_write_file(g_path, a, n) == 0 && saved(db) && !saved(db));
    CHECK(gv_test_write_file(g_path, a, n / 2) == 0 && saved(db) && !saved(db));
    free(a);
    db_close(db);
    db = open_db();
    CHECK(database_count(db) == ROWS);
    db_close(db);
}

/** A DiskANN graph that could not be written is tried again by the next save. */
static void test_graph_retry(void) {
#ifndef _WIN32
    clean();
    g_type = GV_INDEX_TYPE_DISKANN;
    GV_Database *db = open_db();
    for (int i = 0; i < ROWS; i++) CHECK(db_add_vector(db, g_rows[i], DIM) == 0);
    CHECK(saved(db));
    db_close(db);
    db = open_db(); /* the graph is quantized, and so saved, once it has been built from the rows */
    char graph[600];
    struct stat st;
    side(graph, ".diskann.index");
    (void)remove(graph);
    CHECK(mkdir(graph, 0700) == 0);
    CHECK(saved(db) && saved(db));
    CHECK(rmdir(graph) == 0);
    CHECK(saved(db) && !saved(db));
    CHECK(stat(graph, &st) == 0 && S_ISREG(st.st_mode));
    db_close(db);
#endif
}

/** A record left in the log by a crash makes the next save write it. */
static void test_after_replay(void) {
    GV_Database *db = build();
    CHECK(db_update_vector(db, 1, g_rows[ROWS + 5], DIM) == 0);
    db_close(db);
    db = open_db();
    CHECK(saved(db) && !saved(db));
    db_close(db);
}

int main(void) {
#ifdef _WIN32
    return 0;
#endif
    static const int types[] = {GV_INDEX_TYPE_HNSW, GV_INDEX_TYPE_FLAT,   GV_INDEX_TYPE_KDTREE, GV_INDEX_TYPE_LSH,
                                GV_INDEX_TYPE_RABITQ, GV_INDEX_TYPE_IVFFLAT};
    unsigned s = 9;
    for (int i = 0; i < ROWS + 64; i++)
        for (int j = 0; j < DIM; j++) g_rows[i][j] = (float)((s = s * 1664525u + 1013904223u) >> 16) / 65536.0f;
    gv_test_make_temp_path(g_path, sizeof(g_path), "gv_save_unchanged", ".gvdb");
    db_maint_step_hook = count_step;
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
        g_type = types[t];
        test_unchanged();
        test_changes();
        test_unlogged();
        test_tampering();
        test_after_replay();
    }
    test_graph_retry();
    clean();
    printf("test_save_unchanged: all passed\n");
    return 0;
}
