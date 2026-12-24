#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "storage/database.h"
#include "storage/db_internal.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

#define DIM 16
#define N 120

static void fill(float *v, size_t dim, float seed) {
    for (size_t i = 0; i < dim; i++) v[i] = sinf(seed + (float)i * 0.3f);
}

static int test_db_diskann_lifecycle(void) {
    char path[512];
    gv_test_make_temp_path(path, sizeof(path), "gv_db_diskann", ".db");

    GV_Database *db = db_open(path, DIM, GV_INDEX_TYPE_DISKANN);
    ASSERT(db != NULL, "db_open DISKANN failed");

    float data[N * DIM];
    for (size_t i = 0; i < N; i++) {
        fill(&data[i * DIM], DIM, (float)i);
        ASSERT(db_add_vector(db, &data[i * DIM], DIM) == 0, "db_add_vector failed");
    }

    GV_SearchResult res[5];
    memset(res, 0, sizeof(res));
    int found = db_search(db, &data[10 * DIM], 5, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(found > 0, "db_search returned results");
    ASSERT(res[0].id == 10, "self-query returns its own id");
    gv_search_results_free(res, (size_t)found);

    ASSERT(db_delete_vector_by_index(db, 10) == 0, "delete failed");
    memset(res, 0, sizeof(res));
    found = db_search(db, &data[10 * DIM], 5, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(found > 0, "search after delete");
    ASSERT(res[0].id != 10, "deleted id not returned");
    gv_search_results_free(res, (size_t)found);

    ASSERT(db_save(db, path) == 0, "db_save failed");
    db_close(db);

    GV_Database *db2 = db_open(path, DIM, GV_INDEX_TYPE_DISKANN);
    ASSERT(db2 != NULL, "reopen DISKANN failed");
    memset(res, 0, sizeof(res));
    found = db_search(db2, &data[20 * DIM], 5, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(found > 0, "search after reopen");
    ASSERT(res[0].id == 20, "reopened self-query returns its own id");
    gv_search_results_free(res, (size_t)found);
    memset(res, 0, sizeof(res));
    found = db_search(db2, &data[10 * DIM], 5, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(found > 0, "search deleted after reopen");
    ASSERT(res[0].id != 10, "deleted id stays deleted after reopen");
    gv_search_results_free(res, (size_t)found);

    db_close(db2);
    remove(path);
    char side[600];
    snprintf(side, sizeof(side), "%s.diskann", path); remove(side);
    snprintf(side, sizeof(side), "%s.diskann.index", path); remove(side);
    snprintf(side, sizeof(side), "%s.wal", path); remove(side);
    return 0;
}

static int test_db_diskann_features(void) {
    char path[512];
    gv_test_make_temp_path(path, sizeof(path), "gv_db_diskann_feat", ".db");

    GV_Database *db = db_open(path, DIM, GV_INDEX_TYPE_DISKANN);
    ASSERT(db != NULL, "db_open DISKANN failed");

    float data[N * DIM];
    for (size_t i = 0; i < N; i++) {
        fill(&data[i * DIM], DIM, (float)i);
        const char *cat = (i % 2 == 0) ? "a" : "b";
        ASSERT(db_add_vector_with_metadata(db, &data[i * DIM], DIM, "category", cat) == 0,
               "metadata add failed");
    }

    GV_SearchResult res[8];
    int found = db_search_filtered(db, &data[12 * DIM], 5, res, GV_DISTANCE_EUCLIDEAN,
                                   "category", "a");
    ASSERT(found > 0, "filtered search returned results");
    for (int i = 0; i < found; i++) ASSERT(res[i].id % 2 == 0, "filtered hit is category a");
    gv_search_results_free(res, (size_t)found);

    found = db_search_with_filter_expr(db, &data[12 * DIM], 5, res, GV_DISTANCE_EUCLIDEAN,
                                       "category == \"a\"");
    ASSERT(found > 0, "filter-expr search returned results");
    for (int i = 0; i < found; i++) ASSERT(res[i].id % 2 == 0, "filter-expr hit is category a");
    gv_search_results_free(res, (size_t)found);

    found = db_range_search(db, &data[20 * DIM], 10.0f, res, 8, GV_DISTANCE_EUCLIDEAN);
    ASSERT(found > 0, "range search returned results");
    int saw_self = 0;
    for (int i = 0; i < found; i++) if (res[i].id == 20) saw_self = 1;
    ASSERT(saw_self, "range search includes the query vector");
    gv_search_results_free(res, (size_t)found);

    ASSERT(db_update_vector(db, 30, &data[5 * DIM], DIM) == 0, "update failed");
    found = db_search(db, &data[5 * DIM], 3, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(found > 0, "search after update");
    int saw_updated = 0;
    for (int i = 0; i < found; i++) if (res[i].id == 30) saw_updated = 1;
    ASSERT(saw_updated, "updated vector is found at its new location");
    gv_search_results_free(res, (size_t)found);

    db_close(db);
    remove(path);
    char side[600];
    snprintf(side, sizeof(side), "%s.diskann", path); remove(side);
    snprintf(side, sizeof(side), "%s.diskann.index", path); remove(side);
    snprintf(side, sizeof(side), "%s.diskann.graph", path); remove(side);
    snprintf(side, sizeof(side), "%s.wal", path); remove(side);
    return 0;
}

#define ROWS 1200
#define GRAPH ".diskann.index"

/** @brief Vector of row @p i in the version @p v of the data. */
static void row(float *x, size_t i, unsigned v) {
    for (size_t d = 0; d < DIM; d++) x[d] = (float)((i * 2654435761u + d * 40503u + v * 9176u) % 10007u) / 1000.0f;
}

/** @brief Add rows [@p from, @p to) of version @p v in one batch; 0 or -1. */
static int add_rows(GV_Database *db, size_t from, size_t to, unsigned v) {
    float *x = (float *)malloc((to - from) * DIM * sizeof(float));
    if (x == NULL) return -1;
    for (size_t i = from; i < to; i++) row(x + (i - from) * DIM, i, v);
    int rc = db_add_vectors(db, x, to - from, DIM);
    free(x);
    return rc;
}

/** @brief Read the whole file @p path + @p suffix; NULL when it is not there. */
static char *slurp(const char *path, const char *suffix, size_t *n) {
    char p[700];
    snprintf(p, sizeof(p), "%s%s", path, suffix);
    FILE *f = fopen(p, "rb");
    if (f == NULL) return NULL;
    fseek(f, 0, SEEK_END);
    *n = (size_t)ftell(f);
    rewind(f);
    char *b = (char *)malloc(*n + 1);
    if (b != NULL && fread(b, 1, *n, f) != *n) { free(b); b = NULL; }
    fclose(f);
    return b;
}

static int spill(const char *path, const char *suffix, const char *b, size_t n) {
    char p[700];
    snprintf(p, sizeof(p), "%s%s", path, suffix);
    FILE *f = fopen(p, "wb");
    if (f == NULL) return -1;
    int ok = fwrite(b, 1, n, f) == n;
    return fclose(f) == 0 && ok ? 0 : -1;
}

static void remove_db(const char *path) {
    static const char *const names[] = {"", ".diskann", GRAPH, ".wal", ".lock", ".ids", ".text"};
    char p[700];
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
        snprintf(p, sizeof(p), "%s%s", path, names[i]);
        remove(p);
    }
}

/** @brief Every 13th row finds itself at distance 0 when it is live, and is never returned when deleted. */
static int rows_found(GV_Database *db, unsigned v) {
    size_t n = database_count(db);
    for (size_t i = 0; i < n; i += 13) {
        float x[DIM];
        GV_SearchResult r[3];
        memset(r, 0, sizeof(r));
        row(x, i, v);
        int got = db_search(db, x, 3, r, GV_DISTANCE_EUCLIDEAN);
        int hit = got > 0 && r[0].id == i && r[0].distance < 1e-3f, gone = database_is_deleted(db, i) == 1;
        gv_search_results_free(r, got > 0 ? (size_t)got : 0);
        if (hit == gone) { fprintf(stderr, "row %zu: found %d, deleted %d\n", i, hit, gone); return 0; }
    }
    return 1;
}

/** @brief A database of ROWS rows of version @p v whose graph was built at an open, then @p more rows, saved and closed. */
static int make_saved(const char *path, unsigned v, size_t more) {
    GV_Database *db = db_open(path, DIM, GV_INDEX_TYPE_DISKANN);
    ASSERT(db != NULL, "create");
    ASSERT(add_rows(db, 0, ROWS, v) == 0, "add");
    ASSERT(db_save(db, NULL) == 0, "save");
    db_close(db);
    db = db_open(path, DIM, GV_INDEX_TYPE_DISKANN);
    ASSERT(db != NULL && db->diskann_built == ROWS, "the first reopen builds the graph");
    ASSERT(add_rows(db, ROWS, ROWS + more, v) == 0, "add");
    ASSERT(db_delete_vector_by_index(db, 26) == 0 && db_save(db, NULL) == 0, "delete and save");
    db_close(db);
    return 0;
}

/** @brief Open @p path, check its rows and that its graph was @p kept or built again. */
static int opens(const char *path, unsigned v, size_t rows, int kept) {
    GV_Database *db = db_open(path, DIM, GV_INDEX_TYPE_DISKANN);
    ASSERT(db != NULL, "open");
    if (database_count(db) != rows || db->diskann_built != (kept ? ROWS : rows))
        fprintf(stderr, "%zu rows, graph of %zu\n", database_count(db), db->diskann_built);
    ASSERT(database_count(db) == rows && db->diskann_built == (kept ? ROWS : rows), "the graph is kept only when it fits");
    ASSERT(rows_found(db, v), "right answers");
    db_close(db);
    return 0;
}

static int test_db_diskann_graph_kept(void) {
    char path[512];
    gv_test_make_temp_path(path, sizeof(path), "gv_db_diskann_keep", ".db");
    remove_db(path);
    ASSERT(make_saved(path, 0, 10) == 0, "setup");
    ASSERT(opens(path, 0, ROWS + 10, 1) == 0 && opens(path, 0, ROWS + 10, 1) == 0, "kept");

    size_t n = 0;
    char *data = slurp(path, ".diskann", &n);
    ASSERT(data != NULL, "vector file");
    memset(data, 0x41, n);
    ASSERT(spill(path, ".diskann", data, n) == 0 && opens(path, 0, ROWS + 10, 1) == 0, "vectors come from the snapshot");
    free(data);

    GV_Database *db = db_open(path, DIM, GV_INDEX_TYPE_DISKANN);
    ASSERT(db != NULL, "open");
    ASSERT(add_rows(db, ROWS + 10, ROWS + 30, 0) == 0, "add");
    ASSERT(db_delete_vector_by_index(db, 39) == 0, "delete");
    db_close(db);
    ASSERT(opens(path, 0, ROWS + 30, 1) == 0, "the log is replayed onto the kept graph");

    db = db_open(path, DIM, GV_INDEX_TYPE_DISKANN);
    ASSERT(db != NULL, "open");
    ASSERT(add_rows(db, ROWS + 30, 2 * ROWS + 40, 0) == 0, "add");
    ASSERT(db_save(db, NULL) == 0, "save");
    db_close(db);
    ASSERT(opens(path, 0, 2 * ROWS + 40, 0) == 0, "a graph that more than doubled is built again");
    remove_db(path);

    ASSERT(make_saved(path, 0, 10) == 0, "setup");
    for (size_t part = 0; part < 2; part++) {
        size_t from = part * 200, to = part == 0 ? 200 : ROWS + 10;
        db = db_open(path, DIM, GV_INDEX_TYPE_DISKANN);
        ASSERT(db != NULL && db->diskann_built == ROWS && db->diskann_moved == (part == 0 ? 0 : 199), "a few updates keep the graph");
        for (size_t i = from; i < to; i++) {
            float x[DIM];
            row(x, i, 3);
            ASSERT(i == 26 || db_update_vector(db, i, x, DIM) == 0, "update");
        }
        ASSERT(db_save(db, NULL) == 0, "save");
        db_close(db);
    }
    ASSERT(opens(path, 3, ROWS + 10, 0) == 0, "a graph whose rows were rewritten is built again");
    remove_db(path);
    return 0;
}

static int test_db_diskann_graph_refused(void) {
    char path[512], other[512];
    size_t n = 0, m = 0;
    gv_test_make_temp_path(path, sizeof(path), "gv_db_diskann_refuse", ".db");
    gv_test_make_temp_path(other, sizeof(other), "gv_db_diskann_other", ".db");
    remove_db(path);
    remove_db(other);
    ASSERT(make_saved(path, 0, 10) == 0 && make_saved(other, 1, 10) == 0, "setup");
    char *good = slurp(path, GRAPH, &n), *foreign = slurp(other, GRAPH, &m);
    ASSERT(good != NULL && foreign != NULL, "saved graphs");
    ASSERT(spill(path, GRAPH, foreign, m) == 0 && opens(path, 0, ROWS + 10, 0) == 0, "a graph of other rows");
    for (int i = 0; i <= 12; i++) {
        size_t at = i == 12 ? n - 1 : (size_t)i * (n / 12);
        good[at] ^= 0x10;
        ASSERT(spill(path, GRAPH, good, n) == 0 && opens(path, 0, ROWS + 10, 0) == 0, "a flipped bit");
        good[at] ^= 0x10;
    }
    ASSERT(spill(path, GRAPH, good, n / 2) == 0 && opens(path, 0, ROWS + 10, 0) == 0, "a cut file");
    ASSERT(spill(path, GRAPH, good, 0) == 0 && opens(path, 0, ROWS + 10, 0) == 0, "an empty file");
    ASSERT(spill(path, GRAPH, good, n) == 0 && opens(path, 0, ROWS + 10, 1) == 0, "the right one again");

    GV_Database *db = db_open(path, DIM, GV_INDEX_TYPE_DISKANN);
    ASSERT(db != NULL && db_delete_vector_by_index(db, 52) == 0 && db_save(db, NULL) == 0, "a newer snapshot");
    db_close(db);
    ASSERT(spill(path, GRAPH, good, n) == 0 && opens(path, 0, ROWS + 10, 0) == 0, "the graph of an older snapshot");
    free(good);
    free(foreign);
    remove_db(path);
    remove_db(other);
    return 0;
}

int main(void) {
    int passed = 0;
    if (test_db_diskann_graph_kept() != 0 || test_db_diskann_graph_refused() != 0) return 1;
    fprintf(stderr, "Testing db DISKANN lifecycle...\n");
    if (test_db_diskann_lifecycle() != 0) { fprintf(stderr, "\n%d/2 tests passed\n", passed); return 1; }
    passed++;
    fprintf(stderr, "Testing db DISKANN features (filter/range/update)...\n");
    if (test_db_diskann_features() != 0) { fprintf(stderr, "\n%d/2 tests passed\n", passed); return 1; }
    passed++;
    fprintf(stderr, "\n%d/2 tests passed\n", passed);
    return 0;
}
