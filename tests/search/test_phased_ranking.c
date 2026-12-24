#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "search/phased_ranking.h"
#include "storage/database.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

#define DIM 4

static GV_Database *create_test_db(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    if (!db) return NULL;

    float v0[] = {1.0f, 0.0f, 0.0f, 0.0f};
    float v1[] = {0.9f, 0.1f, 0.0f, 0.0f};
    float v2[] = {0.0f, 1.0f, 0.0f, 0.0f};
    float v3[] = {0.0f, 0.0f, 1.0f, 0.0f};
    float v4[] = {0.5f, 0.5f, 0.5f, 0.5f};

    { int _r = db_add_vector(db, v0, DIM); (void)_r; }
    { int _r = db_add_vector(db, v1, DIM); (void)_r; }
    { int _r = db_add_vector(db, v2, DIM); (void)_r; }
    { int _r = db_add_vector(db, v3, DIM); (void)_r; }
    { int _r = db_add_vector(db, v4, DIM); (void)_r; }

    return db;
}

static float test_rerank_callback(size_t index, float current_score,
                                   const void *user_data) {
    (void)index;
    const float *bonus = (const float *)user_data;
    return current_score + (*bonus);
}

static int test_create_destroy(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "db open should succeed");

    GV_Pipeline *pipe = pipeline_create(db);
    ASSERT(pipe != NULL, "pipeline_create should return non-NULL");
    ASSERT(pipeline_phase_count(pipe) == 0, "new pipeline should have 0 phases");

    pipeline_destroy(pipe);
    pipeline_destroy(NULL);

    db_close(db);
    return 0;
}

static int test_add_ann_phase(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "db open should succeed");

    GV_Pipeline *pipe = pipeline_create(db);
    ASSERT(pipe != NULL, "pipeline create should succeed");

    GV_PhaseConfig ann;
    memset(&ann, 0, sizeof(ann));
    ann.type = GV_PHASE_ANN;
    ann.output_k = 100;
    ann.params.ann.distance_type = 1;
    ann.params.ann.ef_search = 0;

    int idx = pipeline_add_phase(pipe, &ann);
    ASSERT(idx >= 0, "add_phase ANN should succeed");
    ASSERT(pipeline_phase_count(pipe) == 1, "phase count should be 1");

    pipeline_destroy(pipe);
    db_close(db);
    return 0;
}

static int test_multi_phase(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "db open should succeed");

    GV_Pipeline *pipe = pipeline_create(db);
    ASSERT(pipe != NULL, "pipeline create should succeed");

    GV_PhaseConfig ann;
    memset(&ann, 0, sizeof(ann));
    ann.type = GV_PHASE_ANN;
    ann.output_k = 50;
    ann.params.ann.distance_type = 1;
    int rc = pipeline_add_phase(pipe, &ann);
    ASSERT(rc >= 0, "add ANN phase should succeed");

    GV_PhaseConfig mmr;
    memset(&mmr, 0, sizeof(mmr));
    mmr.type = GV_PHASE_RERANK_MMR;
    mmr.output_k = 20;
    mmr.params.mmr.lambda = 0.7f;
    rc = pipeline_add_phase(pipe, &mmr);
    ASSERT(rc >= 0, "add MMR phase should succeed");

    ASSERT(pipeline_phase_count(pipe) == 2, "phase count should be 2");

    pipeline_destroy(pipe);
    db_close(db);
    return 0;
}

static int test_clear_phases(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "db open should succeed");

    GV_Pipeline *pipe = pipeline_create(db);
    ASSERT(pipe != NULL, "pipeline create should succeed");

    GV_PhaseConfig ann;
    memset(&ann, 0, sizeof(ann));
    ann.type = GV_PHASE_ANN;
    ann.output_k = 50;
    pipeline_add_phase(pipe, &ann);
    ASSERT(pipeline_phase_count(pipe) == 1, "phase count should be 1 before clear");

    pipeline_clear_phases(pipe);
    ASSERT(pipeline_phase_count(pipe) == 0, "phase count should be 0 after clear");

    pipeline_destroy(pipe);
    db_close(db);
    return 0;
}

static int test_execute(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "create_test_db should succeed");

    GV_Pipeline *pipe = pipeline_create(db);
    ASSERT(pipe != NULL, "pipeline create should succeed");

    GV_PhaseConfig ann;
    memset(&ann, 0, sizeof(ann));
    ann.type = GV_PHASE_ANN;
    ann.output_k = 10;
    ann.params.ann.distance_type = 0;
    pipeline_add_phase(pipe, &ann);

    float query[] = {1.0f, 0.0f, 0.0f, 0.0f};
    GV_PhasedResult results[5];
    int n = pipeline_execute(pipe, query, DIM, 5, results);
    ASSERT(n >= 0, "execute should return non-negative result count");
    ASSERT(n <= 5, "execute should return at most 5 results");

    for (int i = 0; i < n; i++) {
        ASSERT(results[i].index < 5, "result index should be within DB range");
        ASSERT(results[i].phase_reached >= 0, "phase_reached should be >= 0");
    }

    pipeline_destroy(pipe);
    db_close(db);
    return 0;
}

static int test_execute_callback(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "create_test_db should succeed");

    GV_Pipeline *pipe = pipeline_create(db);
    ASSERT(pipe != NULL, "pipeline create should succeed");

    GV_PhaseConfig ann;
    memset(&ann, 0, sizeof(ann));
    ann.type = GV_PHASE_ANN;
    ann.output_k = 10;
    ann.params.ann.distance_type = 0;
    pipeline_add_phase(pipe, &ann);

    float bonus = 100.0f;
    GV_PhaseConfig cb;
    memset(&cb, 0, sizeof(cb));
    cb.type = GV_PHASE_RERANK_CALLBACK;
    cb.output_k = 3;
    cb.params.callback.fn = test_rerank_callback;
    cb.params.callback.data = &bonus;
    pipeline_add_phase(pipe, &cb);

    float query[] = {1.0f, 0.0f, 0.0f, 0.0f};
    GV_PhasedResult results[3];
    int n = pipeline_execute(pipe, query, DIM, 3, results);
    ASSERT(n >= 0, "execute with callback should return non-negative");
    for (int i = 1; i < n; i++) {
        ASSERT(results[i - 1].score >= results[i].score,
               "callback phase sees similarities, so results are best-first");
    }
    ASSERT(n == 0 || results[0].score >= bonus, "callback score adds a non-negative similarity to the bonus");

    pipeline_destroy(pipe);
    db_close(db);
    return 0;
}

static int test_stats(void) {
    GV_Database *db = create_test_db();
    ASSERT(db != NULL, "create_test_db should succeed");

    GV_Pipeline *pipe = pipeline_create(db);
    ASSERT(pipe != NULL, "pipeline create should succeed");

    GV_PhaseConfig ann;
    memset(&ann, 0, sizeof(ann));
    ann.type = GV_PHASE_ANN;
    ann.output_k = 10;
    ann.params.ann.distance_type = 0;
    pipeline_add_phase(pipe, &ann);

    float query[] = {1.0f, 0.0f, 0.0f, 0.0f};
    GV_PhasedResult results[5];
    pipeline_execute(pipe, query, DIM, 5, results);

    GV_PipelineStats stats;
    memset(&stats, 0, sizeof(stats));
    int rc = pipeline_get_stats(pipe, &stats);
    ASSERT(rc == 0, "get_stats should succeed");
    ASSERT(stats.phase_count == 1, "stats should report 1 phase");
    ASSERT(stats.total_latency_ms >= 0.0, "total latency should be non-negative");

    pipeline_free_stats(&stats);

    pipeline_destroy(pipe);
    db_close(db);
    return 0;
}

static int add_text_phase(GV_Pipeline *pipe, GV_PhaseType type, const char *text) {
    GV_PhaseConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.type = type;
    if (type == GV_PHASE_FILTER) cfg.params.filter.filter_expr = text;
    else cfg.params.expr.expression = text;
    return pipeline_add_phase(pipe, &cfg);
}

static int test_expression_reads_metadata(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "open");
    const char *pop[] = {"1", "50", "n/a", "7.5"};
    for (int i = 0; i < 4; i++) {
        float v[2] = {(float)i, 0.0f};
        ASSERT(db_add_vector_with_metadata(db, v, 2, "popularity", pop[i]) == 0, "add");
    }
    GV_Pipeline *pipe = pipeline_create(db);
    GV_PhaseConfig ann;
    memset(&ann, 0, sizeof(ann));
    ann.type = GV_PHASE_ANN;
    ann.output_k = 4;
    ASSERT(pipeline_add_phase(pipe, &ann) == 0, "ann");
    ASSERT(add_text_phase(pipe, GV_PHASE_RERANK_EXPR, "0.1 * _score + * 2") == -1, "bad expression refused");
    ASSERT(add_text_phase(pipe, GV_PHASE_FILTER, "popularity >") == -1, "bad filter refused");
    ASSERT(pipeline_phase_count(pipe) == 1, "refused phases are not added");
    ASSERT(add_text_phase(pipe, GV_PHASE_RERANK_EXPR, "0.1 * _score + popularity") == 1, "expression");
    float q[2] = {0.0f, 0.0f};
    GV_PhasedResult out[4];
    ASSERT(pipeline_execute(pipe, q, 2, 4, out) == 4, "execute");
    ASSERT(out[0].index == 1 && out[1].index == 3 && out[2].index == 0 && out[3].index == 2, "ordered by popularity");
    ASSERT(out[0].score > 50.0f && out[3].score < 1.0f, "field values enter the score");
    pipeline_destroy(pipe);
    db_close(db);
    return 0;
}

static float only_third(size_t index, float score, const void *data) {
    (void)score; (void)data;
    return index == 3 ? 5.0f : (float)index;
}

static int test_mmr_after_rescoring(void) {
    for (int metric = 0; metric < 4; metric++) {
        GV_Database *db = create_test_db();
        GV_Pipeline *pipe = pipeline_create(db);
        GV_PhaseConfig cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.type = GV_PHASE_ANN;
        cfg.output_k = 5;
        cfg.params.ann.distance_type = metric;
        ASSERT(pipeline_add_phase(pipe, &cfg) == 0, "ann");
        memset(&cfg, 0, sizeof(cfg));
        cfg.type = GV_PHASE_RERANK_CALLBACK;
        cfg.params.callback.fn = only_third;
        ASSERT(pipeline_add_phase(pipe, &cfg) == 1, "callback");
        memset(&cfg, 0, sizeof(cfg));
        cfg.type = GV_PHASE_RERANK_MMR;
        cfg.params.mmr.lambda = 1.0f;
        ASSERT(pipeline_add_phase(pipe, &cfg) == 2, "mmr");
        float q[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        GV_PhasedResult out[5];
        ASSERT(pipeline_execute(pipe, q, 4, 5, out) == 5, "execute");
        ASSERT(out[0].index == 3 && out[1].index == 4 && out[4].index == 0, "mmr keeps the callback's order");
        pipeline_destroy(pipe);
        db_close(db);
    }
    return 0;
}

static int test_free_stats_null(void) {
    GV_PipelineStats stats;
    memset(&stats, 0, sizeof(stats));
    pipeline_free_stats(&stats);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"Testing pipeline create/destroy...", test_create_destroy},
        {"Testing pipeline add ANN phase...", test_add_ann_phase},
        {"Testing pipeline multi-phase...", test_multi_phase},
        {"Testing pipeline clear phases...", test_clear_phases},
        {"Testing pipeline execute...", test_execute},
        {"Testing pipeline execute callback...", test_execute_callback},
        {"Testing pipeline stats...", test_stats},
        {"Testing pipeline free_stats null...", test_free_stats_null},
        {"Testing pipeline expression over metadata...", test_expression_reads_metadata},
        {"Testing pipeline mmr after rescoring...", test_mmr_after_rescoring},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    return passed == n ? 0 : 1;
}
