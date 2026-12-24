#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include "gigavector.h"
#include "../test_tmp.h"

#define ASSERT(cond) do { if (!(cond)) { fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond); return -1; } } while (0)

static int test_ivfsq8_create_destroy(void) {
    GV_IVFSQ8Config config = {
        .nlist = 4,
        .nprobe = 2,
        .train_iters = 10,
        .use_cosine = 0,
        .per_dimension = 0,
        .default_rerank = 50
    };

    void *index = ivfsq8_create(8, &config);
    ASSERT(index != NULL);
    ivfsq8_destroy(index);

    void *index2 = ivfsq8_create(16, NULL);
    ASSERT(index2 != NULL);
    ivfsq8_destroy(index2);

    return 0;
}

static int test_ivfsq8_train_insert_search(void) {
    const size_t dim = 8;
    const size_t ntrain = 100;
    const size_t ninsert = 50;
    const size_t k = 5;

    GV_IVFSQ8Config config = {
        .nlist = 4,
        .nprobe = 2,
        .train_iters = 10,
        .use_cosine = 0,
        .per_dimension = 0,
        .default_rerank = 50
    };

    void *index = ivfsq8_create(dim, &config);
    ASSERT(index != NULL);

    float train_data[100 * 8];
    for (size_t i = 0; i < ntrain; i++) {
        for (size_t j = 0; j < dim; j++) {
            train_data[i * dim + j] = (float)(i * dim + j) / 100.0f;
        }
    }

    ASSERT(ivfsq8_train(index, train_data, ntrain) == 0);

    for (size_t i = 0; i < ninsert; i++) {
        float vec[8];
        for (size_t j = 0; j < dim; j++) {
            vec[j] = (float)(i * dim + j) / 100.0f;
        }
        GV_Vector *v = vector_create_from_data(dim, vec);
        ASSERT(v != NULL);
        ASSERT(ivfsq8_insert(index, v) == 0);
    }

    ASSERT(ivfsq8_count(index) == ninsert);

    float query_data[8] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
    GV_Vector *query = vector_create_from_data(dim, query_data);
    ASSERT(query != NULL);

    GV_SearchResult results[5];
    memset(results, 0, sizeof(results));
    int found = ivfsq8_search(index, query, k, results, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(found > 0);
    ASSERT(found <= (int)k);

    for (int i = 0; i < found; i++) {
        ASSERT(results[i].distance >= 0.0f);
        if (i > 0) {
            ASSERT(results[i].distance >= results[i - 1].distance);
        }
        if (results[i].vector) {
            vector_destroy((GV_Vector *)results[i].vector);
        }
    }

    vector_destroy(query);
    ivfsq8_destroy(index);
    return 0;
}

static int test_ivfsq8_db_integration(void) {
    const size_t dim = 8;
    const size_t ntrain = 100;
    const size_t ninsert = 30;

    GV_Database *db = db_open(NULL, dim, GV_INDEX_TYPE_IVFSQ8);
    ASSERT(db != NULL);

    float train_data[100 * 8];
    for (size_t i = 0; i < ntrain; i++) {
        for (size_t j = 0; j < dim; j++) {
            train_data[i * dim + j] = (float)(i * dim + j) / 100.0f;
        }
    }

    ASSERT(db_ivfsq8_train(db, train_data, ntrain, dim) == 0);

    for (size_t i = 0; i < ninsert; i++) {
        float vec[8];
        for (size_t j = 0; j < dim; j++) {
            vec[j] = (float)(i * dim + j) / 100.0f;
        }
        ASSERT(db_add_vector(db, vec, dim) == 0);
    }

    float query[8] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
    GV_SearchResult results[5];
    memset(results, 0, sizeof(results));
    int found = db_search(db, query, 5, results, GV_DISTANCE_EUCLIDEAN);
    ASSERT(found > 0);
    ASSERT(found <= 5);

    for (int i = 0; i < found; i++) {
        ASSERT(results[i].distance >= 0.0f);
        if (results[i].vector) {
            vector_destroy((GV_Vector *)results[i].vector);
        }
    }

    db_close(db);
    return 0;
}

static int test_ivfsq8_save_load(void) {
    char filepath_buf[512];
    gv_test_make_temp_path(filepath_buf, sizeof(filepath_buf), "test_ivfsq8_save", ".db");
    const char *filepath = filepath_buf;
    const size_t dim = 8;
    const size_t ntrain = 100;
    const size_t ninsert = 30;

    gv_test_remove_db(filepath);

    GV_Database *db = db_open(NULL, dim, GV_INDEX_TYPE_IVFSQ8);
    ASSERT(db != NULL);

    float train_data[100 * 8];
    for (size_t i = 0; i < ntrain; i++) {
        for (size_t j = 0; j < dim; j++) {
            train_data[i * dim + j] = (float)(i * dim + j) / 100.0f;
        }
    }
    ASSERT(db_ivfsq8_train(db, train_data, ntrain, dim) == 0);

    for (size_t i = 0; i < ninsert; i++) {
        float vec[8];
        for (size_t j = 0; j < dim; j++) {
            vec[j] = (float)(i * dim + j) / 100.0f;
        }
        ASSERT(db_add_vector(db, vec, dim) == 0);
    }

    float query[8] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
    GV_SearchResult results_before[5];
    memset(results_before, 0, sizeof(results_before));
    int found_before = db_search(db, query, 5, results_before, GV_DISTANCE_EUCLIDEAN);
    ASSERT(found_before > 0);

    float saved_dist[5];
    for (int i = 0; i < found_before; i++) {
        saved_dist[i] = results_before[i].distance;
        if (results_before[i].vector) {
            vector_destroy((GV_Vector *)results_before[i].vector);
        }
    }

    ASSERT(db_save(db, filepath) == 0);
    db_close(db);

    GV_Database *db2 = db_open(filepath, dim, GV_INDEX_TYPE_IVFSQ8);
    ASSERT(db2 != NULL);

    GV_SearchResult results_after[5];
    memset(results_after, 0, sizeof(results_after));
    int found_after = db_search(db2, query, 5, results_after, GV_DISTANCE_EUCLIDEAN);
    ASSERT(found_after > 0);
    ASSERT(found_before == found_after);

    for (int i = 0; i < found_before; i++) {
        float diff = fabsf(saved_dist[i] - results_after[i].distance);
        ASSERT(diff < 1e-4f);
        if (results_after[i].vector) {
            vector_destroy((GV_Vector *)results_after[i].vector);
        }
    }

    db_close(db2);
    gv_test_remove_db(filepath);
    return 0;
}


/** DOT_PRODUCT distances (negated dots) are negative here and must still be returned. */
static int test_ivfsq8_negative_and_sqrt(void) {
    GV_IVFSQ8Config config = { .nlist = 4, .nprobe = 4, .train_iters = 10, .use_cosine = 0, .per_dimension = 0, .default_rerank = 0 };
    void *index = ivfsq8_create(8, &config);
    ASSERT(index != NULL);
    float data[64 * 8];
    for (size_t i = 0; i < 64 * 8; i++) data[i] = (float)((i * 29) % 19) / 5.0f;
    ASSERT(ivfsq8_train(index, data, 64) == 0);
    for (size_t i = 0; i < 64; i++) {
        GV_Vector *v = vector_create_from_data(8, data + i * 8);
        ASSERT(v != NULL);
        ASSERT(ivfsq8_insert(index, v) == 0);
    }
    float q[8] = {2, 2, 2, 2, 2, 2, 2, 2};
    GV_Vector *query = vector_create_from_data(8, q);
    GV_SearchResult results[4];
    memset(results, 0, sizeof(results));
    int n = ivfsq8_search(index, query, 4, results, GV_DISTANCE_DOT_PRODUCT, NULL, NULL);
    ASSERT(n == 4);
    for (int i = 0; i < n; i++) ASSERT(results[i].distance < 0.0f);
    gv_search_results_free(results, (size_t)n);

    memset(results, 0, sizeof(results));
    n = ivfsq8_search(index, query, 4, results, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(n == 4);
    for (int i = 0; i < n; i++) {
        float sq = 0.0f;
        for (int d = 0; d < 8; d++) { float df = q[d] - results[i].vector->data[d]; sq += df * df; }
        ASSERT(fabsf(results[i].distance - sqrtf(sq)) <= 0.5f * sqrtf(sq) + 0.05f);
    }
    gv_search_results_free(results, (size_t)n);
    ASSERT(ivfsq8_search(index, query, 0, results, GV_DISTANCE_EUCLIDEAN, NULL, NULL) == 0);
    vector_destroy(query);
    ivfsq8_destroy(index);
    return 0;
}

/** @brief 1 when the nearest result of @p index to @p q is as near as the best of the @p n rows. */
static int finds_nearest(void *index, const float *rows, size_t n, size_t dim, const float *q, GV_DistanceType dt) {
    float best = INFINITY;
    for (size_t i = 0; i < n; i++) {
        float d = gv_distance_raw(q, rows + i * dim, dim, dt);
        if (d < best) best = d;
    }
    GV_Vector *query = vector_create_from_data(dim, q);
    GV_SearchResult r[5];
    int got = ivfsq8_search(index, query, 5, r, dt, NULL, NULL);
    int ok = got == 5 && fabsf(r[0].distance - best) <= 0.02f * (1.0f + fabsf(best));
    for (int i = 1; i < got; i++) ok &= r[i].distance >= r[i - 1].distance;
    if (got > 0) gv_search_results_free(r, (size_t)got);
    vector_destroy(query);
    return ok;
}

/** Every metric, step layout and rerank setting ranks well, also for queries outside the trained range and after moves. */
static int test_ivfsq8_ranking(void) {
    enum { N = 600, D = 37 };
    static float rows[N * D], q[3][D];
    srand(7);
    for (size_t i = 0; i < N * D; i++) rows[i] = (float)rand() / (float)RAND_MAX * 2.0f - 1.0f;
    for (size_t i = 0; i < N; i++) rows[i * D + 5] = 0.25f;
    for (size_t i = 0; i < D; i++) {
        q[0][i] = rows[17 * D + i] + 0.01f;
        q[1][i] = rows[40 * D + i] * 3.0f;
        q[2][i] = (float)rand() / (float)RAND_MAX - 0.5f;
    }
    for (int mode = 0; mode < 4; mode++) {
        GV_IVFSQ8Config config = { .nlist = 4, .nprobe = 4, .train_iters = 5, .per_dimension = mode & 1,
                                   .default_rerank = mode & 2 ? 50 : 0 };
        void *index = ivfsq8_create(D, &config);
        ASSERT(index != NULL && ivfsq8_train(index, rows, N) == 0);
        for (size_t i = 0; i < N; i++) ASSERT(ivfsq8_insert(index, vector_create_from_data(D, rows + i * D)) == 0);
        for (size_t i = 0; i < 50; i++) {
            ASSERT(ivfsq8_update(index, i, rows + (N - 1 - i) * D, D) == 0);
            ASSERT(ivfsq8_update(index, N - 1 - i, rows + i * D, D) == 0);
        }
        for (int pass = 0; pass < 2; pass++) {
            for (int i = 0; i < 3; i++) {
                ASSERT(finds_nearest(index, rows, N, D, q[i], GV_DISTANCE_EUCLIDEAN));
                ASSERT(finds_nearest(index, rows, N, D, q[i], GV_DISTANCE_COSINE));
                ASSERT(finds_nearest(index, rows, N, D, q[i], GV_DISTANCE_DOT_PRODUCT));
                ASSERT(finds_nearest(index, rows, N, D, q[i], GV_DISTANCE_MANHATTAN));
            }
            FILE *f = tmpfile();
            void *loaded = NULL;
            ASSERT(f != NULL && ivfsq8_save(index, f, 1) == 0);
            rewind(f);
            ASSERT(ivfsq8_load(&loaded, f, D, 1) == 0);
            fclose(f);
            ivfsq8_destroy(index);
            index = loaded;
        }
        ASSERT(ivfsq8_train(index, rows, N) == 0);
        ASSERT(finds_nearest(index, rows, N, D, q[0], GV_DISTANCE_EUCLIDEAN));
        ivfsq8_destroy(index);
    }
    return 0;
}

int main(void) {
    int rc = 0;
    rc |= test_ivfsq8_create_destroy();
    rc |= test_ivfsq8_train_insert_search();
    rc |= test_ivfsq8_db_integration();
    rc |= test_ivfsq8_save_load();
    rc |= test_ivfsq8_negative_and_sqrt();
    rc |= test_ivfsq8_ranking();
    return rc;
}
