#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "search/hybrid_search.h"
#include "multimodal/bm25.h"
#include "core/id_bitmap.h"
#include "schema/metadata.h"
#include "storage/database.h"
#include "storage/db_internal.h"
#include "storage/db_text.h"
#include "storage/soa_storage.h"
#include "search/distance.h"

#define DIM 4

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static GV_Database *make_db(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    if (!db) return NULL;
    float v0[] = {1.0f, 0.0f, 0.0f, 0.0f};
    float v1[] = {0.0f, 1.0f, 0.0f, 0.0f};
    float v2[] = {0.0f, 0.0f, 1.0f, 0.0f};
    { int _r = db_add_vector(db, v0, DIM); (void)_r; }
    { int _r = db_add_vector(db, v1, DIM); (void)_r; }
    { int _r = db_add_vector(db, v2, DIM); (void)_r; }
    return db;
}

static GV_BM25Index *make_bm25(void) {
    GV_BM25Index *bm = bm25_create(NULL);
    if (!bm) return NULL;
    bm25_add_document(bm, 0, "alpha bravo charlie");
    bm25_add_document(bm, 1, "delta echo foxtrot");
    bm25_add_document(bm, 2, "alpha delta gamma");
    return bm;
}

static int test_config_defaults(void) {
    GV_HybridConfig cfg;
    hybrid_config_init(&cfg);
    ASSERT(cfg.fusion_type == GV_FUSION_LINEAR, "default fusion should be LINEAR");
    ASSERT(fabs(cfg.vector_weight - 0.5) < 0.01, "default vector_weight should be 0.5");
    ASSERT(fabs(cfg.text_weight - 0.5) < 0.01, "default text_weight should be 0.5");
    ASSERT(fabs(cfg.rrf_k - 60.0) < 0.01, "default rrf_k should be 60");
    return 0;
}

static int test_create_destroy(void) {
    GV_Database *db = make_db();
    GV_BM25Index *bm = make_bm25();
    ASSERT(db != NULL && bm != NULL, "setup should succeed");

    GV_HybridSearcher *hs = hybrid_create(db, bm, NULL);
    ASSERT(hs != NULL, "hybrid_create should succeed");

    hybrid_destroy(hs);
    hybrid_destroy(NULL);
    bm25_destroy(bm);
    db_close(db);
    return 0;
}

static int test_linear_fusion_util(void) {
    double score = hybrid_linear_fusion(0.8, 0.6, 0.7, 0.3);
    ASSERT(fabs(score - 0.74) < 0.001, "linear fusion should compute correctly");
    return 0;
}

static int test_rrf_fusion_util(void) {
    double score = hybrid_rrf_fusion(1, 2, 60.0);
    double expected = 1.0 / (60.0 + 1.0) + 1.0 / (60.0 + 2.0);
    ASSERT(fabs(score - expected) < 0.0001, "RRF fusion should compute correctly");

    double score2 = hybrid_rrf_fusion(3, 0, 60.0);
    double expected2 = 1.0 / (60.0 + 3.0);
    ASSERT(fabs(score2 - expected2) < 0.0001, "RRF with one missing rank should work");
    return 0;
}

static int test_normalize_score(void) {
    double n = hybrid_normalize_score(5.0, 2.0, 10.0);
    ASSERT(fabs(n - 0.375) < 0.001, "normalize should map to [0,1]");

    double n2 = hybrid_normalize_score(5.0, 5.0, 5.0);
    ASSERT(n2 >= 0.0 && n2 <= 1.0, "normalize with equal min/max should be in [0,1]");
    return 0;
}

static int test_set_weights(void) {
    GV_Database *db = make_db();
    GV_BM25Index *bm = make_bm25();
    GV_HybridSearcher *hs = hybrid_create(db, bm, NULL);
    ASSERT(hs != NULL, "create should succeed");

    int rc = hybrid_set_weights(hs, 0.8, 0.2);
    ASSERT(rc == 0, "set_weights should succeed");

    GV_HybridConfig cfg;
    rc = hybrid_get_config(hs, &cfg);
    ASSERT(rc == 0, "get_config should succeed");
    ASSERT(fabs(cfg.vector_weight - 0.8) < 0.01, "vector_weight should be 0.8");
    ASSERT(fabs(cfg.text_weight - 0.2) < 0.01, "text_weight should be 0.2");

    hybrid_destroy(hs);
    bm25_destroy(bm);
    db_close(db);
    return 0;
}

static int test_hybrid_search_basic(void) {
    GV_Database *db = make_db();
    GV_BM25Index *bm = make_bm25();
    GV_HybridSearcher *hs = hybrid_create(db, bm, NULL);
    ASSERT(hs != NULL, "create should succeed");

    float query[] = {1.0f, 0.0f, 0.0f, 0.0f};
    GV_HybridResult results[3];
    int n = hybrid_search(hs, query, "alpha", 3, results);
    ASSERT(n >= 0, "hybrid search should not fail");

    hybrid_destroy(hs);
    bm25_destroy(bm);
    db_close(db);
    return 0;
}

static int test_set_config(void) {
    GV_Database *db = make_db();
    GV_BM25Index *bm = make_bm25();
    GV_HybridSearcher *hs = hybrid_create(db, bm, NULL);
    ASSERT(hs != NULL, "create should succeed");

    GV_HybridConfig cfg;
    hybrid_config_init(&cfg);
    cfg.fusion_type = GV_FUSION_RRF;
    cfg.rrf_k = 30.0;
    int rc = hybrid_set_config(hs, &cfg);
    ASSERT(rc == 0, "set_config should succeed");

    GV_HybridConfig out;
    rc = hybrid_get_config(hs, &out);
    ASSERT(rc == 0, "get_config should succeed");
    ASSERT(out.fusion_type == GV_FUSION_RRF, "fusion type should be RRF");

    hybrid_destroy(hs);
    bm25_destroy(bm);
    db_close(db);
    return 0;
}

static int test_stats_report_real_counts(void) {
    GV_Database *db = make_db();
    GV_BM25Index *bm = make_bm25();
    GV_HybridSearcher *hs = hybrid_create(db, bm, NULL);
    ASSERT(hs != NULL, "create should succeed");
    float query[] = {1.0f, 0.0f, 0.0f, 0.0f};
    GV_HybridResult results[3];
    GV_HybridStats st;
    memset(&st, 0, sizeof(st));
    int n = hybrid_search_with_stats(hs, query, "alpha", 3, results, &st);
    ASSERT(n > 0, "hybrid search succeeds");
    ASSERT(st.vector_candidates == 3, "vector candidates = rows returned, not prefetch_k");
    ASSERT(st.text_candidates == 2, "text candidates = docs matching alpha");
    hybrid_destroy(hs);
    bm25_destroy(bm);
    db_close(db);
    return 0;
}

static int test_text_fails_closed_after_compaction(void) {
    GV_Database *db = make_db();
    GV_BM25Index *bm = make_bm25();
    GV_HybridSearcher *hs = hybrid_create(db, bm, NULL);
    ASSERT(hs != NULL, "create should succeed");
    uint64_t before = db_compaction_epoch(db);
    ASSERT(db_delete_vector_by_index(db, 0) == 0, "delete row 0");
    (void)db_compact(db);
    float query[] = {0.0f, 1.0f, 0.0f, 0.0f};
    GV_HybridResult results[3];
    if (db_compaction_epoch(db) != before) {
        ASSERT(hybrid_search(hs, query, "alpha", 3, results) == -1, "stale BM25 ids rejected");
        ASSERT(hybrid_search(hs, query, NULL, 3, results) >= 0, "vector-only still served");
        ASSERT(hybrid_set_bm25(hs, bm) == 0, "rebind BM25");
        ASSERT(hybrid_search(hs, query, "alpha", 3, results) >= 0, "text served after rebind");
    } else {
        ASSERT(hybrid_search(hs, query, "alpha", 3, results) >= 0, "no renumbering, text served");
    }
    ASSERT(hybrid_set_bm25(NULL, bm) == -1 && hybrid_set_bm25(hs, NULL) == -1, "NULL args rejected");
    hybrid_destroy(hs);
    bm25_destroy(bm);
    db_close(db);
    return 0;
}

#define ROWS 3000

static float value(int row, int d) { return (float)(((unsigned)row * 2654435761u >> (d * 5)) & 255) + 1.0f; }

/** Every 100th row is "rare", every other one "even"; the word of row i is w(i % 50), rows of the last tenth have no text. */
static GV_Database *make_big(GV_IndexType type) {
    GV_Database *db = db_open(NULL, DIM, type);
    const char *keys[] = {"kind", "body"};
    for (int i = 0; db && i < ROWS; i++) {
        float v[DIM];
        char body[64];
        const char *vals[] = {i % 100 == 0 ? "rare" : i % 2 == 0 ? "even" : "odd", body};
        for (int d = 0; d < DIM; d++) v[d] = value(i, d);
        snprintf(body, sizeof(body), "w%d common text", i % 50);
        if (db_add_vector_with_rich_metadata(db, v, DIM, keys, vals, i < ROWS - ROWS / 10 ? 2 : 1) != 0) return NULL;
    }
    return db;
}

static const char *kind_of(const GV_Database *db, size_t row) {
    const char *k = metadata_find(soa_storage_get_metadata(db_row_store(db), row), "kind");
    return k ? k : "";
}

static int filtered_on(GV_IndexType type) {
    GV_Database *db = make_big(type);
    ASSERT(db && hybrid_create(db, NULL, NULL) == NULL, "no text index to use yet");
    ASSERT(db_text_enable(db, "body", NULL) == 0, "enable");
    GV_HybridSearcher *hs = hybrid_create(db, NULL, NULL);
    ASSERT(hs != NULL, "the database's own text index");
    static GV_HybridResult r[200];
    float q[DIM] = {200.0f, 3.0f, 90.0f, 40.0f};
    const char *texts[] = {"w0", "common w7", "absent", NULL};
    for (int t = 0; t < 4; t++) {
        for (size_t k = 1; k <= 200; k = k * 3 + 1) {
            size_t rare = k < 30 ? k : 30;
            ASSERT(hybrid_search_opts(hs, q, texts[t], k, NULL, "kind == \"rare\"", r, NULL) == (int)rare, "all rare rows");
            for (size_t i = 0; i < rare; i++) ASSERT(strcmp(kind_of(db, r[i].vector_index), "rare") == 0, "filter holds");
            ASSERT(hybrid_search_opts(hs, q, texts[t], k, NULL, "kind == \"even\"", r, NULL) == (int)k, "k even rows");
            for (size_t i = 0; i < k; i++) ASSERT(strcmp(kind_of(db, r[i].vector_index), "even") == 0, "filter holds");
        }
    }
    ASSERT(hybrid_search_opts(hs, NULL, "common", 5, NULL, "kind == \"none\"", r, NULL) == 0, "nothing matches");
    ASSERT(hybrid_search_opts(hs, q, "common", 5, NULL, "kind ==", r, NULL) == -1, "bad filter");

    GV_TextSearchOptions o;
    text_search_options_init(&o);
    GV_IdBitmap *allow = gv_id_bitmap_create();
    for (uint64_t i = 7; i < ROWS; i += 50) gv_id_bitmap_add(allow, i);
    o.allow = allow;
    int n = hybrid_search_opts(hs, q, "w7", 20, &o, "kind == \"odd\"", r, NULL);
    ASSERT(n == 20, "bitmap and filter");
    for (int i = 0; i < n; i++) ASSERT(r[i].vector_index % 50 == 7, "bitmap holds");
    gv_id_bitmap_free(allow);

    if (db_compact_supported(db)) {
        for (size_t i = 0; i < 1000; i++) ASSERT(db_delete_vector_by_index(db, i) == 0, "delete");
        ASSERT(db_compact(db) == 0, "compact");
        n = hybrid_search(hs, NULL, "w7", 40, r);
        ASSERT(n == 34, "rows with the word that are left");
        for (int i = 0; i < n; i++) {
            const char *b = metadata_find(soa_storage_get_metadata(db_row_store(db), r[i].vector_index), "body");
            ASSERT(b && strncmp(b, "w7 ", 3) == 0, "text follows the rows through compaction");
        }
    }
    ASSERT(db_text_disable(db) == 0 && hybrid_search(hs, q, "w7", 5, r) == -1, "text index gone");
    ASSERT(hybrid_search(hs, q, NULL, 5, r) == 5, "vector only");
    hybrid_destroy(hs);
    db_close(db);
    return 0;
}

static int test_filtered_flat(void) { return filtered_on(GV_INDEX_TYPE_FLAT); }
static int test_filtered_hnsw(void) { return filtered_on(GV_INDEX_TYPE_HNSW); }
static int test_filtered_lsh(void) { return filtered_on(GV_INDEX_TYPE_LSH); }

static int test_filtered_external(void) {
    GV_Database *db = make_big(GV_INDEX_TYPE_HNSW);
    GV_BM25Index *bm = bm25_create(NULL);
    ASSERT(db && bm, "setup");
    for (size_t i = 0; i < ROWS; i++) ASSERT(bm25_add_document(bm, i, i % 3 ? "alpha" : "alpha bravo") == 0, "add");
    GV_HybridSearcher *hs = hybrid_create(db, bm, NULL);
    GV_HybridResult r[40];
    ASSERT(hs && hybrid_search_opts(hs, NULL, "bravo", 40, NULL, "kind == \"rare\"", r, NULL) == 10, "text side filtered");
    ASSERT(db_delete_vector_by_index(db, 300) == 0, "delete");
    int n = hybrid_search_opts(hs, NULL, "bravo", 40, NULL, "kind == \"rare\"", r, NULL);
    ASSERT(n == 9, "deleted row dropped");
    ASSERT(hybrid_search(hs, NULL, "bravo", 40, r) == 40, "unfiltered");
    hybrid_destroy(hs);
    bm25_destroy(bm);
    db_close(db);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"Testing hybrid config defaults...",      test_config_defaults},
        {"Testing hybrid create/destroy...",       test_create_destroy},
        {"Testing hybrid linear fusion util...",   test_linear_fusion_util},
        {"Testing hybrid RRF fusion util...",      test_rrf_fusion_util},
        {"Testing hybrid normalize score...",      test_normalize_score},
        {"Testing hybrid set weights...",          test_set_weights},
        {"Testing hybrid search basic...",         test_hybrid_search_basic},
        {"Testing hybrid set config...",           test_set_config},
        {"Testing hybrid stats counts...",         test_stats_report_real_counts},
        {"Testing hybrid compaction fail-closed...", test_text_fails_closed_after_compaction},
        {"filtered flat", test_filtered_flat},
        {"filtered hnsw", test_filtered_hnsw},
        {"filtered lsh", test_filtered_lsh},
        {"filtered external bm25", test_filtered_external},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
        else fprintf(stderr, "FAILED %s\n", tests[i].name);
    }
    return passed == n ? 0 : 1;
}
