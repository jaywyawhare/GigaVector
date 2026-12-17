#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "gigavector.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg)         \
    do {                          \
        if (!(cond)) {            \
            fprintf(stderr, "FAIL: %s\n", msg); \
            return -1;            \
        }                         \
    } while (0)

static int test_ivfpq_basic(void) {
    GV_Database *db = db_open(NULL, 8, GV_INDEX_TYPE_IVFPQ);
    if (db == NULL) {
        return 0;
    }
    
    float train_data[256 * 8];
    for (int i = 0; i < 256; i++) {
        for (int j = 0; j < 8; j++) {
            train_data[i * 8 + j] = (float)((i + j) % 10) / 10.0f;
        }
    }
    
    if (db_ivfpq_train(db, train_data, 256, 8) != 0) {
        db_close(db);
        return 0;
    }
    
    float v[8] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    if (db_add_vector(db, v, 8) != 0) {
        db_close(db);
        return 0;
    }
    
    float q[8] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    GV_SearchResult res[1];
    int n = db_search(db, q, 1, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n >= 0, "search after training");
    gv_search_results_free(res, n > 0 ? (size_t)n : 0);
    db_close(db);
    return 0;
}

static int test_ivfpq_config(void) {
    GV_IVFPQConfig config = {0};
    config.nlist = 16;
    config.m = 4;
    config.nbits = 8;
    config.nprobe = 4;
    config.train_iters = 10;
    
    GV_Database *db = db_open_with_ivfpq_config(NULL, 8, GV_INDEX_TYPE_IVFPQ, &config);
    if (db == NULL) {
        return 0;
    }
    
    float train_data[256 * 8];
    for (int i = 0; i < 256; i++) {
        for (int j = 0; j < 8; j++) {
            train_data[i * 8 + j] = (float)((i + j) % 10) / 10.0f;
        }
    }
    
    if (db_ivfpq_train(db, train_data, 256, 8) != 0) {
        db_close(db);
        return 0;
    }
    
    float v[8] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    if (db_add_vector(db, v, 8) != 0) {
        db_close(db);
        return 0;
    }
    
    db_close(db);
    return 0;
}

static int test_ivfpq_large_dataset(void) {
    GV_Database *db = db_open(NULL, 16, GV_INDEX_TYPE_IVFPQ);
    if (db == NULL) {
        return 0;
    }
    
    float train_data[512 * 16];
    for (int i = 0; i < 512; i++) {
        for (int j = 0; j < 16; j++) {
            train_data[i * 16 + j] = (float)((i + j) % 20) / 20.0f;
        }
    }
    
    ASSERT(db_ivfpq_train(db, train_data, 512, 16) == 0, "train with large dataset");
    
    for (int i = 0; i < 100; i++) {
        float v[16];
        for (int j = 0; j < 16; j++) {
            v[j] = (float)((i + j) % 20) / 20.0f;
        }
        ASSERT(db_add_vector(db, v, 16) == 0, "add vector in large dataset");
    }
    
    float q[16];
    for (int j = 0; j < 16; j++) {
        q[j] = 0.5f;
    }
    GV_SearchResult res[5];
    int n = db_search(db, q, 5, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n == 5, "search in large dataset");
    gv_search_results_free(res, n > 0 ? (size_t)n : 0);
    db_close(db);
    return 0;
}

static int test_ivfpq_range_search(void) {
    GV_Database *db = db_open(NULL, 8, GV_INDEX_TYPE_IVFPQ);
    if (db == NULL) {
        return 0;
    }
    
    float train_data[256 * 8];
    for (int i = 0; i < 256; i++) {
        for (int j = 0; j < 8; j++) {
            train_data[i * 8 + j] = (float)((i + j) % 10) / 10.0f;
        }
    }
    
    ASSERT(db_ivfpq_train(db, train_data, 256, 8) == 0, "train");
    
    for (int i = 0; i < 10; i++) {
        float v[8];
        for (int j = 0; j < 8; j++) {
            v[j] = (float)i / 10.0f;
        }
        ASSERT(db_add_vector(db, v, 8) == 0, "add vector");
    }
    
    float q[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    GV_SearchResult res[10];
    int n = db_range_search(db, q, 1.0f, res, 10, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n > 0, "range search found results");
    gv_search_results_free(res, n > 0 ? (size_t)n : 0);
    db_close(db);
    return 0;
}

static int test_ivfpq_persistence(void) {
    char path_buf[512];
    gv_test_make_temp_path(path_buf, sizeof(path_buf), "tmp_ivfpq_db", ".bin");
    const char *path = path_buf;
    gv_test_remove_db(path);
    
    GV_Database *db = db_open(path, 8, GV_INDEX_TYPE_IVFPQ);
    if (db == NULL) {
        return 0;
    }
    
    float train_data[256 * 8];
    for (int i = 0; i < 256; i++) {
        for (int j = 0; j < 8; j++) {
            train_data[i * 8 + j] = (float)((i + j) % 10) / 10.0f;
        }
    }
    
    if (db_ivfpq_train(db, train_data, 256, 8) != 0) {
        db_close(db);
        gv_test_remove_db(path);
        return 0;
    }
    
    float v[8] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    if (db_add_vector(db, v, 8) != 0) {
        db_close(db);
        gv_test_remove_db(path);
        return 0;
    }
    if (db_save(db, NULL) != 0) {
        db_close(db);
        gv_test_remove_db(path);
        return 0;
    }
    db_close(db);
    
    GV_Database *db2 = db_open(path, 8, GV_INDEX_TYPE_IVFPQ);
    if (db2 == NULL) {
        gv_test_remove_db(path);
        return 0;
    }
    
    float q[8] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    GV_SearchResult res[1];
    int n = db_search(db2, q, 1, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n >= 0, "search after reload");
    gv_search_results_free(res, n > 0 ? (size_t)n : 0);
    db_close(db2);
    gv_test_remove_db(path);
    return 0;
}

static int test_ivfpq_untrained_error(void) {
    GV_Database *db = db_open(NULL, 8, GV_INDEX_TYPE_IVFPQ);
    if (db == NULL) {
        return 0;
    }
    
    float v[8] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    int rc = db_add_vector(db, v, 8);
    ASSERT(rc < 0, "add vector without training should fail");
    
    db_close(db);
    return 0;
}


/** Build a trained IVFPQ (dim 8, m 2, 4 lists) holding 300 deterministic vectors. */
static void *build_direct_ivfpq(void) {
    GV_IVFPQConfig cfg = {.nlist = 4, .m = 2, .nbits = 4, .nprobe = 4, .train_iters = 8, .default_rerank = 32};
    void *idx = gv_ivfpq_create(8, &cfg);
    if (!idx) return NULL;
    static float data[300 * 8];
    for (size_t i = 0; i < 300 * 8; i++) data[i] = (float)((i * 53) % 97) / 31.0f - 1.5f;
    if (gv_ivfpq_train(idx, data, 300) != 0) { gv_ivfpq_destroy(idx); return NULL; }
    for (size_t i = 0; i < 300; i++) {
        GV_Vector *v = vector_create_from_data(8, data + i * 8);
        if (!v || gv_ivfpq_insert(idx, v) != 0) { vector_destroy(v); gv_ivfpq_destroy(idx); return NULL; }
    }
    return idx;
}

/** Public EUCLIDEAN distances are true sqrt-L2 (not the squared ADC value). */
static int test_ivfpq_sqrt_distances(void) {
    void *idx = build_direct_ivfpq();
    ASSERT(idx != NULL, "build ivfpq");
    float q[8] = {0.3f, -0.2f, 0.9f, 0.1f, -0.7f, 0.4f, 0.0f, 0.6f};
    GV_Vector *query = vector_create_from_data(8, q);
    GV_SearchResult res[5];
    memset(res, 0, sizeof(res));
    int n = gv_ivfpq_search(idx, query, 5, res, GV_DISTANCE_EUCLIDEAN, 0, 0);
    ASSERT(n == 5, "ivfpq search 5");
    for (int i = 0; i < n; i++) {
        float sq = 0.0f;
        for (int d = 0; d < 8; d++) { float df = q[d] - res[i].vector->data[d]; sq += df * df; }
        ASSERT(fabsf(res[i].distance - sqrtf(sq)) < 1e-4f, "distance is sqrt L2");
        if (i > 0) ASSERT(res[i - 1].distance <= res[i].distance, "ascending");
    }
    gv_search_results_free(res, (size_t)n);

    float big[8] = {5, 5, 5, 5, 5, 5, 5, 5};
    GV_Vector *bq = vector_create_from_data(8, big);
    memset(res, 0, sizeof(res));
    n = gv_ivfpq_search(idx, bq, 3, res, GV_DISTANCE_DOT_PRODUCT, 0, 0);
    ASSERT(n == 3 && res[0].distance < 0.0f, "dot product negative distance kept");
    gv_search_results_free(res, (size_t)n);
    ASSERT(gv_ivfpq_search(idx, bq, 0, res, GV_DISTANCE_EUCLIDEAN, 0, 0) == 0, "k=0 -> 0");
    vector_destroy(bq);
    vector_destroy(query);
    gv_ivfpq_destroy(idx);
    return 0;
}

/** Deletes and vector ids survive save/load. */
static int test_ivfpq_delete_persists(void) {
    void *idx = build_direct_ivfpq();
    ASSERT(idx != NULL, "build ivfpq");
    ASSERT(gv_ivfpq_delete(idx, 7) == 0, "delete 7");
    FILE *f = tmpfile();
    ASSERT(f != NULL, "tmpfile");
    ASSERT(gv_ivfpq_save(idx, f, 7) == 0, "save");
    rewind(f);
    void *loaded = NULL;
    ASSERT(gv_ivfpq_load(&loaded, f, 8, 7) == 0 && loaded != NULL, "load");
    fclose(f);

    static float data[300 * 8];
    for (size_t i = 0; i < 300 * 8; i++) data[i] = (float)((i * 53) % 97) / 31.0f - 1.5f;
    GV_Vector *query = vector_create_from_data(8, data + 7 * 8);
    GV_SearchResult res[10];
    memset(res, 0, sizeof(res));
    int n = gv_ivfpq_search(loaded, query, 10, res, GV_DISTANCE_EUCLIDEAN, 0, 0);
    ASSERT(n > 0, "search after load");
    for (int i = 0; i < n; i++) {
        ASSERT(res[i].id != 7, "deleted row stays deleted after reload");
        ASSERT(res[i].id < 300, "id in range");
    }
    gv_search_results_free(res, (size_t)n);
    GV_Vector *q8 = vector_create_from_data(8, data + 8 * 8);
    memset(res, 0, sizeof(res));
    n = gv_ivfpq_search(loaded, q8, 1, res, GV_DISTANCE_EUCLIDEAN, 0, 300);
    ASSERT(n == 1 && res[0].distance < 1e-4f, "exact match found");
    ASSERT(memcmp(res[0].vector->data, data + 8 * 8, 8 * sizeof(float)) == 0, "id maps to inserted vector");
    gv_search_results_free(res, (size_t)n);
    vector_destroy(q8);
    vector_destroy(query);
    gv_ivfpq_destroy(loaded);
    gv_ivfpq_destroy(idx);
    return 0;
}

static float ivfpq_test_l2(const float *a, const float *b) {
    float sq = 0.0f;
    for (int d = 0; d < 8; d++) { float df = a[d] - b[d]; sq += df * df; }
    return sqrtf(sq);
}

/** Build a trained IVFPQ whose rerank uses 8-bit scalar quantization. */
static void *build_sq_ivfpq(float *data) {
    GV_IVFPQConfig cfg = {.nlist = 4, .m = 2, .nbits = 4, .nprobe = 4, .train_iters = 8,
                          .default_rerank = 64, .use_scalar_quant = 1,
                          .scalar_quant_config = {.bits = 8, .per_dimension = 1}};
    void *idx = gv_ivfpq_create(8, &cfg);
    if (!idx) return NULL;
    for (size_t i = 0; i < 300 * 8; i++) data[i] = (float)((i * 53) % 97) / 31.0f - 1.5f;
    if (gv_ivfpq_train(idx, data, 300) != 0) { gv_ivfpq_destroy(idx); return NULL; }
    for (size_t i = 0; i < 300; i++) {
        GV_Vector *v = vector_create_from_data(8, data + i * 8);
        if (!v || gv_ivfpq_insert(idx, v) != 0) { vector_destroy(v); gv_ivfpq_destroy(idx); return NULL; }
    }
    return idx;
}

/** SQ rerank distances track the true distance of each returned vector. */
static int ivfpq_check_sq_rerank(void *idx, const float *data) {
    const size_t probes[4] = {0, 50, 123, 299};
    for (size_t p = 0; p < 4; p++) {
        const float *qd = data + probes[p] * 8;
        GV_Vector *q = vector_create_from_data(8, qd);
        ASSERT(q != NULL, "query");
        GV_SearchResult res[5];
        memset(res, 0, sizeof(res));
        int n = gv_ivfpq_search(idx, q, 5, res, GV_DISTANCE_EUCLIDEAN, 4, 64);
        ASSERT(n == 5, "sq rerank search returns k");
        ASSERT(ivfpq_test_l2(qd, res[0].vector->data) < 1e-4f, "exact copy ranked first");
        for (int i = 0; i < n; i++) {
            float truth = ivfpq_test_l2(qd, res[i].vector->data);
            ASSERT(fabsf(res[i].distance - truth) < 0.05f, "sq estimate close to true distance");
        }
        gv_search_results_free(res, (size_t)n);
        vector_destroy(q);
    }
    return 0;
}

static int test_ivfpq_sq_rerank_after_train(void) {
    static float data[300 * 8];
    void *idx = build_sq_ivfpq(data);
    ASSERT(idx != NULL, "build sq ivfpq");
    ASSERT(ivfpq_check_sq_rerank(idx, data) == 0, "sq rerank before reload");

    FILE *f = tmpfile();
    ASSERT(f != NULL, "tmpfile");
    ASSERT(gv_ivfpq_save(idx, f, 7) == 0, "save");
    rewind(f);
    void *loaded = NULL;
    ASSERT(gv_ivfpq_load(&loaded, f, 8, 7) == 0 && loaded != NULL, "load");
    fclose(f);
    ASSERT(ivfpq_check_sq_rerank(loaded, data) == 0, "sq rerank after reload");
    gv_ivfpq_destroy(loaded);
    gv_ivfpq_destroy(idx);
    return 0;
}

/** Find id 5 by exact match on @p v; returns 1 when it is there. */
static int ivfpq_has_exact(void *idx, const float *v) {
    GV_Vector *q = vector_create_from_data(8, v);
    if (!q) return 0;
    GV_SearchResult res[1];
    memset(res, 0, sizeof(res));
    int n = gv_ivfpq_search(idx, q, 1, res, GV_DISTANCE_EUCLIDEAN, 4, 300);
    int hit = n == 1 && res[0].id == 5 && ivfpq_test_l2(v, res[0].vector->data) < 1e-4f;
    if (n > 0) gv_search_results_free(res, (size_t)n);
    vector_destroy(q);
    return hit;
}

/** An update that fails on any allocation leaves the entry intact under its old value. */
static int test_ivfpq_update_alloc_failure(void) {
    static float data[300 * 8];
    void *idx = build_sq_ivfpq(data);
    ASSERT(idx != NULL, "build sq ivfpq");
    float cur[8];
    for (int d = 0; d < 8; d++) cur[d] = -1.4f + 0.35f * (float)d + 0.0137f;
    ASSERT(gv_ivfpq_update(idx, 5, cur, 8) == 0, "give id 5 a unique value");
    ASSERT(ivfpq_has_exact(idx, cur), "unique value found");
    int succeeded = 0;
    for (long n = 0; n < 64 && !succeeded; n++) {
        float next[8];
        for (int d = 0; d < 8; d++) next[d] = -1.4f + 0.35f * (float)d + 0.002f * (float)(n + 1);
        gv_alloc_set_fail_after(n);
        int rc = gv_ivfpq_update(idx, 5, next, 8);
        gv_alloc_reset_fail();
        if (rc == 0) {
            memcpy(cur, next, sizeof(cur));
            succeeded = 1;
        } else {
            ASSERT(!ivfpq_has_exact(idx, next), "failed update left no new copy");
        }
        ASSERT(ivfpq_has_exact(idx, cur), "entry keeps its current value");
        ASSERT(gv_ivfpq_count(idx) == 300, "count unchanged");
    }
    ASSERT(succeeded, "update eventually succeeds");
    gv_ivfpq_destroy(idx);
    return 0;
}

int main(void) {
    int rc = 0;
    rc |= test_ivfpq_basic();
    rc |= test_ivfpq_config();
    rc |= test_ivfpq_large_dataset();
    rc |= test_ivfpq_range_search();
    rc |= test_ivfpq_sqrt_distances();
    rc |= test_ivfpq_delete_persists();
    rc |= test_ivfpq_persistence();
    rc |= test_ivfpq_untrained_error();
    rc |= test_ivfpq_sq_rerank_after_train();
    rc |= test_ivfpq_update_alloc_failure();
    return rc;
}

