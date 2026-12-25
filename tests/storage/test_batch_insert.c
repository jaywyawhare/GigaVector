#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gigavector.h"
#include "index/hnsw.h"
#include "../test_tmp.h"

static int failures = 0;
#define CHECK(c, m) do { if (!(c)) { fprintf(stderr, "FAIL: %s\n", (m)); failures++; } } while (0)

#define DIM 4

static void mkvec(float *v, int seed) {
    for (int i = 0; i < DIM; i++) v[i] = (float)(seed + 1) * (float)(i + 1);
}

static int meta_is(const GV_Database *db, size_t idx, const char *key, const char *want) {
    const char *got = db_get_metadata_value(db, idx, key);
    return got != NULL && strcmp(got, want) == 0;
}

static void test_mixed_batch_and_replay(void) {
    char db_path[512];
    gv_test_make_temp_path(db_path, sizeof(db_path), "gv_batch_mixed", ".gv");
    gv_test_remove_db(db_path);

    GV_Database *db = db_open(db_path, DIM, GV_INDEX_TYPE_FLAT);
    CHECK(db != NULL, "open flat db");
    if (db == NULL) return;

    float a[DIM], b[DIM], c[DIM], nan_v[DIM];
    mkvec(a, 0); mkvec(b, 1); mkvec(c, 2); mkvec(nan_v, 3);
    nan_v[2] = NAN;
    const char *ka[2] = { "color", "size" };
    const char *va[2] = { "red", "large" };
    const char *kc[1] = { "color" };
    const char *vc[1] = { "blue" };

    GV_BatchItem items[6] = {
        { a, DIM, ka, va, 2 },
        { b, DIM - 1, NULL, NULL, 0 },
        { nan_v, DIM, NULL, NULL, 0 },
        { b, DIM, NULL, NULL, 0 },
        { c, DIM, NULL, NULL, 1 },
        { c, DIM, kc, vc, 1 },
    };
    size_t idx[6] = { 0 };
    int st[6] = { 0 };
    CHECK(db_add_vectors_ex(db, items, 6, idx, st) == 3, "three of six inserted");
    CHECK(st[0] == GV_BATCH_OK && st[3] == GV_BATCH_OK && st[5] == GV_BATCH_OK, "valid items OK");
    CHECK(st[1] == GV_BATCH_EINVAL, "dimension mismatch is EINVAL");
    CHECK(st[2] == GV_BATCH_ENONFINITE, "NaN is ENONFINITE");
    CHECK(st[4] == GV_BATCH_EINVAL, "metadata count without arrays is EINVAL");
    CHECK(idx[0] == 0 && idx[3] == 1 && idx[5] == 2, "accepted items take consecutive slots");
    CHECK(database_count(db) == 3, "count reflects inserted items only");
    CHECK(meta_is(db, idx[0], "color", "red") && meta_is(db, idx[0], "size", "large"),
          "rich metadata stored");
    CHECK(meta_is(db, idx[5], "color", "blue"), "single metadata stored");
    db_close(db);

    db = db_open(db_path, DIM, GV_INDEX_TYPE_FLAT);
    CHECK(db != NULL, "reopen replays the WAL");
    if (db != NULL) {
        CHECK(database_live_count(db) == 3, "three live rows after replay");
        const float *got = database_get_vector(db, 1);
        CHECK(got != NULL && memcmp(got, b, sizeof(b)) == 0, "slot 1 holds item 3");
        got = database_get_vector(db, 2);
        CHECK(got != NULL && memcmp(got, c, sizeof(c)) == 0, "slot 2 holds item 5");
        CHECK(meta_is(db, 0, "size", "large"), "metadata survives replay");
        CHECK(meta_is(db, 2, "color", "blue"), "metadata of last item survives replay");
        db_close(db);
    }
    gv_test_remove_db(db_path);
}

static void test_limit_per_item(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    CHECK(db != NULL, "open in-memory db");
    if (db == NULL) return;
    GV_ResourceLimits lim = { 0, 2, 0 };
    CHECK(db_set_resource_limits(db, &lim) == 0, "set limits");

    float v[3][DIM];
    GV_BatchItem items[3];
    for (int i = 0; i < 3; i++) {
        mkvec(v[i], i);
        items[i] = (GV_BatchItem){ v[i], DIM, NULL, NULL, 0 };
    }
    int st[3] = { 0 };
    CHECK(db_add_vectors_ex(db, items, 3, NULL, st) == 2, "two fit under the limit");
    CHECK(st[0] == GV_BATCH_OK && st[1] == GV_BATCH_OK, "first two OK");
    CHECK(st[2] == GV_BATCH_ELIMIT, "third hits the limit");
    db_close(db);
}

static void test_multi_chunk_hnsw(void) {
    enum { N = 600 };
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_HNSW);
    CHECK(db != NULL, "open hnsw db");
    if (db == NULL) return;
    float *data = (float *)malloc(sizeof(float) * N * DIM);
    GV_BatchItem *items = (GV_BatchItem *)malloc(sizeof(GV_BatchItem) * N);
    size_t *idx = (size_t *)malloc(sizeof(size_t) * N);
    int *st = (int *)malloc(sizeof(int) * N);
    if (data == NULL || items == NULL || idx == NULL || st == NULL) {
        CHECK(0, "alloc");
    } else {
        for (int i = 0; i < N; i++) {
            mkvec(data + i * DIM, i);
            items[i] = (GV_BatchItem){ data + i * DIM, DIM, NULL, NULL, 0 };
        }
        CHECK(db_add_vectors_ex(db, items, N, idx, st) == N, "all items inserted");
        int ordered = 1;
        for (int i = 0; i < N; i++) {
            if (st[i] != GV_BATCH_OK || idx[i] != (size_t)i) ordered = 0;
        }
        CHECK(ordered, "slots follow item order across chunks");
        CHECK(database_count(db) == N, "count matches");
    }
    free(data); free(items); free(idx); free(st);
    db_close(db);
}

static void test_wrappers(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    CHECK(db != NULL, "open in-memory db");
    if (db == NULL) return;
    float data[3 * DIM];
    for (int i = 0; i < 3; i++) mkvec(data + i * DIM, i);
    const char *keys[3] = { "k", NULL, "k" };
    const char *vals[3] = { "v0", NULL, "v2" };
    CHECK(db_add_vectors_with_metadata(db, data, keys, vals, 3, DIM) == 0, "metadata wrapper");
    CHECK(meta_is(db, 0, "k", "v0") && meta_is(db, 2, "k", "v2"), "wrapper metadata stored");
    CHECK(db_get_metadata_value(db, 1, "k") == NULL, "NULL pair skipped");
    CHECK(db_add_vectors(db, data, 3, DIM) == 0, "plain wrapper");
    CHECK(database_count(db) == 6, "six rows");
    CHECK(db_add_vectors_ex(db, NULL, 0, NULL, NULL) == 0, "empty batch is a no-op");
    CHECK(db_add_vectors_ex(NULL, NULL, 1, NULL, NULL) == -1, "NULL db rejected");
    db_close(db);
}

/** @brief Fill @p v with seeded pseudo-random values in [-1, 1). */
static void rndvec(float *v, size_t dim, unsigned *seed) {
    for (size_t i = 0; i < dim; i++) {
        *seed = *seed * 1103515245u + 12345u;
        v[i] = (float)((*seed >> 8) & 0xffff) / 32768.0f - 1.0f;
    }
}

/** @brief A batch puts its rows in the lists that adding them one by one would, around refused and repeated rows. */
static void test_ivf_batch_lists(void) {
    enum { D = 16, ROWS = 300, TRAIN = 1024 };
    static const struct {
        GV_IndexType type;
        int (*train)(GV_Database *, const float *, size_t, size_t);
    } kinds[] = {
        { GV_INDEX_TYPE_IVFFLAT, db_ivfflat_train },
        { GV_INDEX_TYPE_IVFSQ8, db_ivfsq8_train },
        { GV_INDEX_TYPE_IVFTURBOQUANT, db_ivfturboquant_train },
        { GV_INDEX_TYPE_IVFPQ, db_ivfpq_train },
    };
    static float data[TRAIN][D];
    static GV_BatchItem items[ROWS];
    unsigned seed = 7;
    for (int i = 0; i < TRAIN; i++) rndvec(data[i], D, &seed);
    memcpy(data[41], data[40], sizeof(data[40]));
    for (int i = 0; i < ROWS; i++) items[i] = (GV_BatchItem){ data[i], i % 50 == 3 ? D - 1 : D, NULL, NULL, 0 };

    for (size_t t = 0; t < 2 * sizeof(kinds) / sizeof(kinds[0]); t++) {
        GV_Database *db[2];
        for (int b = 0; b < 2; b++) {
            db[b] = db_open(NULL, D, kinds[t / 2].type);
            if (t % 2) db_set_cosine_normalized(db[b], 1);
            CHECK(kinds[t / 2].train(db[b], data[0], TRAIN, D) == 0, "train");
        }
        CHECK(db_add_vectors_ex(db[0], items, ROWS, NULL, NULL) == ROWS - ROWS / 50, "batch");
        for (int i = 0; i < ROWS; i++) {
            if (items[i].dimension == D) CHECK(db_add_vector(db[1], items[i].data, D) == 0, "single");
        }
        for (int q = 0; q < ROWS; q++) {
            GV_SearchResult r[2][5];
            int n[2];
            for (int b = 0; b < 2; b++) n[b] = db_search(db[b], data[q], 5, r[b], GV_DISTANCE_EUCLIDEAN);
            int same = n[0] == n[1] && n[0] > 0;
            for (int i = 0; same && i < n[0]; i++) same = r[0][i].id == r[1][i].id && r[0][i].distance == r[1][i].distance;
            CHECK(same, "batch and single inserts find the same rows");
            for (int b = 0; b < 2; b++) if (n[b] > 0) gv_search_results_free(r[b], (size_t)n[b]);
        }
        db_close(db[0]);
        db_close(db[1]);
    }
}

static void test_async_indexing(void) {
    enum { N = 4000, D = 32 };
    float *data = (float *)malloc(sizeof(float) * N * D);
    GV_BatchItem *items = (GV_BatchItem *)malloc(sizeof(GV_BatchItem) * N);
    if (data == NULL || items == NULL) { CHECK(0, "alloc"); free(data); free(items); return; }
    unsigned seed = 9;
    for (int i = 0; i < N; i++) {
        rndvec(data + i * D, D, &seed);
        items[i] = (GV_BatchItem){ data + i * D, D, NULL, NULL, 0 };
    }
    for (int async = 1; async >= 0; async--) {
        GV_Database *db = db_open(NULL, D, GV_INDEX_TYPE_HNSW);
        CHECK(db != NULL, "async: open");
        if (db == NULL) break;
        db_set_async_indexing(db, async);
        gv_hnsw_set_ef_search(db->hnsw_index, 400);
        CHECK(db_add_vectors_ex(db, items, N, NULL, NULL) == N, "async: batch inserted");
        if (!async) CHECK(gv_hnsw_unlinked_count(db->hnsw_index) == 0, "sync: linked on return");
        int misses = 0;
        for (int i = 0; i < N; i += 37) {
            GV_SearchResult r[1];
            int got = db_search(db, data + i * D, 1, r, GV_DISTANCE_EUCLIDEAN);
            if (got != 1 || r[0].id != (size_t)i || r[0].distance > 1e-5f) misses++;
            if (got > 0) gv_search_results_free(r, (size_t)got);
        }
        CHECK(misses <= 2, "async: inserted rows are found right after the batch returns");
        CHECK(db_wait_indexed(db) == 0 && gv_hnsw_unlinked_count(db->hnsw_index) == 0, "async: drains");
        CHECK(db_add_vectors_ex(db, items, 512, NULL, NULL) == 512, "async: second batch");
        db_close(db);
    }
    free(data);
    free(items);
}

int main(void) {
    test_mixed_batch_and_replay();
    test_limit_per_item();
    test_multi_chunk_hnsw();
    test_wrappers();
    test_ivf_batch_lists();
    test_async_indexing();
    if (failures == 0) printf("test_batch_insert: all passed\n");
    return failures ? 1 : 0;
}
