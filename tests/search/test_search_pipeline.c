#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gigavector.h"
#include "storage/database.h"
#include "storage/transaction.h"
#include "search/filter.h"
#include "search/fusion.h"
#include "search/sparse_dense_fusion.h"
#include "multimodal/learned_sparse.h"
#include "specialized/quantization.h"
#include "specialized/embedded.h"

#define ASSERT(cond, msg)                         \
    do {                                          \
        if (!(cond)) {                            \
            fprintf(stderr, "FAIL: %s\n", msg);   \
            return -1;                            \
        }                                         \
    } while (0)

static int test_snapshot_search_overfetches_past_newer_rows(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_HNSW);
    ASSERT(db != NULL, "db open");
    db_set_exact_search_threshold(db, 0);

    GV_DBTxn *t1 = db_begin(db);
    ASSERT(t1 != NULL, "begin t1");
    float distant[2] = {50.0f, 50.0f};
    ASSERT(db_txn_add_vector(t1, distant, 2) == 0, "txn add far");
    ASSERT(db_commit(t1) == 0, "commit t1");
    uint64_t snap = db->commit_version;

    GV_DBTxn *t2 = db_begin(db);
    ASSERT(t2 != NULL, "begin t2");
    for (int i = 0; i < 40; i++) {
        float v[2] = {(float)i * 0.01f, 0.0f};
        ASSERT(db_txn_add_vector(t2, v, 2) == 0, "txn add near");
    }
    ASSERT(db_commit(t2) == 0, "commit t2");

    float q[2] = {0.0f, 0.0f};
    GV_SearchResult res[4];
    int n = db_search_at_version(db, q, 4, res, GV_DISTANCE_EUCLIDEAN, snap);
    ASSERT(n == 1, "snapshot sees exactly the one row committed before it");
    ASSERT(res[0].id == 0, "snapshot hit is the far row");
    gv_search_results_free(res, (size_t)n);
    db_close(db);
    return 0;
}

static int test_dot_range_allows_negative_radius(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    float a[2] = {1.0f, 0.0f}, b[2] = {2.0f, 0.0f}, c[2] = {-1.0f, 0.0f};
    ASSERT(db_add_vector(db, a, 2) == 0 && db_add_vector(db, b, 2) == 0 && db_add_vector(db, c, 2) == 0,
           "add vectors");
    float q[2] = {1.0f, 0.0f};
    GV_SearchResult res[4];
    int n = db_range_search(db, q, -0.5f, res, 4, GV_DISTANCE_DOT_PRODUCT);
    ASSERT(n == 2, "negative DOT radius keeps the two positive-dot rows");
    for (int i = 0; i < n; i++) ASSERT(res[i].distance < 0.0f, "DOT distances are negated dots");
    gv_search_results_free(res, (size_t)n);
    ASSERT(db_range_search(db, q, -0.5f, res, 4, GV_DISTANCE_EUCLIDEAN) == -1,
           "negative radius rejected for EUCLIDEAN");
    db_close(db);
    return 0;
}

static GV_Database *make_priced_db(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_KDTREE);
    if (!db) return NULL;
    for (int i = 0; i < 30; i++) {
        float v[2] = {(float)i, 0.0f};
        char price[16];
        snprintf(price, sizeof(price), "%d", i);
        if (db_add_vector_with_metadata(db, v, 2, "price", price) != 0) {
            db_close(db);
            return NULL;
        }
    }
    return db;
}

static int test_filter_expr_numeric_range(void) {
    GV_Database *db = make_priced_db();
    ASSERT(db != NULL, "make db");
    float q[2] = {0.0f, 0.0f};
    GV_SearchResult res[30];
    int n = db_search_with_filter_expr(db, q, 30, res, GV_DISTANCE_EUCLIDEAN,
                                       "price >= 10 AND price < 20");
    ASSERT(n == 10, "numeric range returns exactly the 10 matching rows");
    for (int i = 0; i < n; i++) {
        ASSERT(res[i].id >= 10 && res[i].id < 20, "hit inside the range");
        if (i > 0) ASSERT(res[i - 1].distance <= res[i].distance, "best first");
    }
    gv_search_results_free(res, (size_t)n);
    db_close(db);
    return 0;
}

static int test_filter_build_bitmap_exactness(void) {
    GV_Database *db = make_priced_db();
    ASSERT(db != NULL, "make db");
    ASSERT(db->metadata_index != NULL, "metadata index present");

    GV_Filter *f = filter_parse("price >= 25");
    ASSERT(f != NULL, "parse range");
    int exact = -1;
    GV_IdBitmap *bm = filter_build_bitmap(f, db->metadata_index, &exact);
    ASSERT(bm != NULL, "range builds a bitmap");
    ASSERT(exact == 1, "pure range bitmap is exact");
    ASSERT(gv_id_bitmap_cardinality(bm) == 5, "ids 25..29");
    ASSERT(gv_id_bitmap_contains(bm, 25) && !gv_id_bitmap_contains(bm, 24), "boundaries");
    gv_id_bitmap_free(bm);
    filter_destroy(f);

    f = filter_parse("NOT price == \"3\"");
    ASSERT(f != NULL, "parse NOT");
    ASSERT(filter_build_bitmap(f, db->metadata_index, &exact) == NULL, "NOT cannot be bounded");
    filter_destroy(f);

    const char *k = NULL, *v = NULL;
    f = filter_parse("price == \"7\"");
    ASSERT(f && filter_single_equality(f, &k, &v) == 1, "lone equality detected");
    ASSERT(strcmp(k, "price") == 0 && strcmp(v, "7") == 0, "equality key/value");
    filter_destroy(f);
    db_close(db);
    return 0;
}

static int test_fuse_distance_inputs(void) {
    GV_SearchResult sparse[2], dense[2];
    memset(sparse, 0, sizeof(sparse));
    memset(dense, 0, sizeof(dense));
    sparse[0].id = 1; sparse[0].distance = -9.0f;
    sparse[1].id = 2; sparse[1].distance = -1.0f;
    dense[0].id = 1; dense[0].distance = -5.0f;
    dense[1].id = 3; dense[1].distance = -4.0f;

    GV_SparseDenseFusionConfig cfg;
    sparse_dense_fusion_config_init(&cfg);
    cfg.type = GV_SPARSE_DENSE_FUSION_LINEAR;
    cfg.inputs_are_distances = 1;
    cfg.dense_metric = GV_DISTANCE_DOT_PRODUCT;
    GV_SearchResult out[4];
    int n = sparse_dense_fuse(sparse, 2, dense, 2, out, 4, &cfg);
    ASSERT(n == 3, "three unique ids");
    ASSERT(out[0].id == 1, "negative DOT distances are best, not dropped");
    for (int i = 1; i < n; i++) ASSERT(out[i - 1].distance >= out[i].distance, "fused desc");
    return 0;
}

static int test_sparse_dense_search(void) {
    GV_LearnedSparseConfig lc;
    ls_config_init(&lc);
    lc.vocab_size = 16;
    GV_LearnedSparseIndex *ls = ls_create(&lc);
    ASSERT(ls != NULL, "ls create");
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    for (int i = 0; i < 4; i++) {
        GV_LSSparseEntry e = {(uint32_t)(i + 1), 1.0f};
        ASSERT(ls_insert(ls, &e, 1) >= 0, "ls insert");
        float v[2] = {(float)i, 0.0f};
        ASSERT(db_add_vector(db, v, 2) == 0, "db add");
    }
    const char *terms[] = {"3"};
    float weights[] = {2.0f};
    float q[2] = {2.0f, 0.0f};
    GV_SearchResult out[2];
    int n = sparse_dense_search(ls, db, terms, weights, 1, q, 2, 2, out, NULL);
    ASSERT(n == 2, "fused two results");
    ASSERT(out[0].id == 2, "doc 2 wins both legs");
    ASSERT(out[0].distance <= out[1].distance, "lower is better on output");

    const char *bad[] = {"x3"};
    ASSERT(sparse_dense_search(ls, db, bad, weights, 1, q, 2, 2, out, NULL) == -1, "malformed term");
    ASSERT(sparse_dense_search(NULL, NULL, terms, weights, 1, q, 2, 2, out, NULL) == -1, "no legs");
    db_close(db);
    ls_destroy(ls);
    return 0;
}

static int test_quant_metric_distances(void) {
    enum { D = 4, N = 8 };
    float train[N * D];
    for (int i = 0; i < N * D; i++) train[i] = (float)((i * 7) % 5) / 4.0f;
    GV_QuantConfig qc;
    quant_config_init(&qc);
    qc.mode = GV_QUANT_ASYMMETRIC;
    GV_QuantCodebook *cb = quant_train(train, N, D, &qc);
    ASSERT(cb != NULL, "train");
    uint8_t codes[64];
    ASSERT(quant_code_size(cb, D) <= sizeof(codes), "code size");
    float v[D] = {1.0f, 1.0f, 1.0f, 1.0f};
    ASSERT(quant_encode(cb, v, D, codes) == 0, "encode");
    float dot = quant_distance_metric(cb, v, D, codes, GV_DISTANCE_DOT_PRODUCT);
    float cos = quant_distance_metric(cb, v, D, codes, GV_DISTANCE_COSINE);
    float l2 = quant_distance_metric(cb, v, D, codes, GV_DISTANCE_EUCLIDEAN);
    ASSERT(dot < -3.0f, "DOT is the negated dot product (negative)");
    ASSERT(fabsf(cos) < 0.05f, "COSINE of a vector with itself is ~0");
    ASSERT(l2 >= 0.0f && l2 < 0.5f, "EUCLIDEAN is a small true L2");
    ASSERT(fabsf(quant_distance(cb, v, D, codes) - l2) < 1e-4f, "quant_distance matches EUCLIDEAN");
    quant_codebook_destroy(cb);
    return 0;
}

static int test_embedded_cosine_zero_vector(void) {
    GV_EmbeddedConfig cfg;
    embedded_config_init(&cfg);
    cfg.dimension = 3;
    GV_EmbeddedDB *db = embedded_open(&cfg);
    ASSERT(db != NULL, "embedded open");
    float z[3] = {0.0f, 0.0f, 0.0f};
    ASSERT(embedded_add(db, z) >= 0, "add zero vector");
    float q[3] = {1.0f, 0.0f, 0.0f};
    GV_EmbeddedResult r[1];
    ASSERT(embedded_search(db, q, 1, GV_DISTANCE_COSINE, r) == 1, "search");
    ASSERT(fabsf(r[0].distance - 1.0f) < 1e-6f, "cosine distance to a zero vector is 1");
    embedded_close(db);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"Testing snapshot search over-fetch...",       test_snapshot_search_overfetches_past_newer_rows},
        {"Testing DOT range with negative radius...",   test_dot_range_allows_negative_radius},
        {"Testing filter-expr numeric range...",        test_filter_expr_numeric_range},
        {"Testing filter bitmap exactness...",          test_filter_build_bitmap_exactness},
        {"Testing fusion of distance inputs...",        test_fuse_distance_inputs},
        {"Testing sparse_dense_search...",              test_sparse_dense_search},
        {"Testing quant metric distances...",           test_quant_metric_distances},
        {"Testing embedded cosine zero vector...",      test_embedded_cosine_zero_vector},
    };
    int n = (int)(sizeof(tests) / sizeof(tests[0]));
    int passed = 0;
    for (int i = 0; i < n; i++) {
        printf("%s ", tests[i].name);
        if (tests[i].fn() == 0) {
            printf("PASS\n");
            passed++;
        } else {
            printf("FAIL\n");
        }
    }
    return passed == n ? 0 : 1;
}
