#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include "gigavector.h"
#include "../test_tmp.h"

#define ASSERT(cond) do { if (!(cond)) { fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond); return -1; } } while (0)

#define DIM 16
#define M   4
#define TRAIN_COUNT 200
#define INSERT_COUNT 50

static void generate_training_data(float *data, size_t count, size_t dim) {
    for (size_t i = 0; i < count; i++) {
        for (size_t j = 0; j < dim; j++) {
            data[i * dim + j] = sinf((float)(i * dim + j));
        }
    }
}

static int test_pq_create_destroy(void) {
    GV_PQConfig config = {0};
    config.m           = M;
    config.nbits       = 8;
    config.train_iters = 10;

    void *index = pq_create(DIM, &config);
    ASSERT(index != NULL);

    pq_destroy(index);
    return 0;
}

static int test_pq_train_insert_search(void) {
    GV_PQConfig config = {0};
    config.m           = M;
    config.nbits       = 8;
    config.train_iters = 10;

    void *index = pq_create(DIM, &config);
    ASSERT(index != NULL);

    float train_data[TRAIN_COUNT * DIM];
    generate_training_data(train_data, TRAIN_COUNT, DIM);
    ASSERT(pq_train(index, train_data, TRAIN_COUNT) == 0);

    for (size_t i = 0; i < INSERT_COUNT; i++) {
        GV_Vector *vec = vector_create_from_data(DIM, &train_data[i * DIM]);
        ASSERT(vec != NULL);
        ASSERT(pq_insert(index, vec) == 0);
        /* Note: pq_insert takes ownership of the vector */
    }
    ASSERT(pq_count(index) == INSERT_COUNT);

    float query[DIM];
    for (size_t j = 0; j < DIM; j++) {
        query[j] = sinf((float)j);
    }
    GV_Vector *qvec = vector_create_from_data(DIM, query);
    ASSERT(qvec != NULL);

    GV_SearchResult results[5];
    memset(results, 0, sizeof(results));
    int count = pq_search(index, qvec, 5, results, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(count > 0);

    for (int i = 0; i < count; i++) vector_destroy((GV_Vector *)results[i].vector);
    vector_destroy(qvec);
    pq_destroy(index);
    return 0;
}

static int test_pq_is_trained(void) {
    GV_PQConfig config = {0};
    config.m           = M;
    config.nbits       = 8;
    config.train_iters = 10;

    void *index = pq_create(DIM, &config);
    ASSERT(index != NULL);

    ASSERT(pq_is_trained(index) == 0);

    float train_data[TRAIN_COUNT * DIM];
    generate_training_data(train_data, TRAIN_COUNT, DIM);
    ASSERT(pq_train(index, train_data, TRAIN_COUNT) == 0);

    ASSERT(pq_is_trained(index) == 1);

    pq_destroy(index);
    return 0;
}

static int test_pq_range_search(void) {
    GV_PQConfig config = {0};
    config.m           = M;
    config.nbits       = 8;
    config.train_iters = 10;

    void *index = pq_create(DIM, &config);
    ASSERT(index != NULL);

    float train_data[TRAIN_COUNT * DIM];
    generate_training_data(train_data, TRAIN_COUNT, DIM);
    ASSERT(pq_train(index, train_data, TRAIN_COUNT) == 0);

    for (size_t i = 0; i < INSERT_COUNT; i++) {
        GV_Vector *vec = vector_create_from_data(DIM, &train_data[i * DIM]);
        ASSERT(vec != NULL);
        ASSERT(pq_insert(index, vec) == 0);
        /* pq_insert takes ownership of vec */
    }

    float query[DIM];
    for (size_t j = 0; j < DIM; j++) {
        query[j] = sinf((float)j);
    }
    GV_Vector *qvec = vector_create_from_data(DIM, query);
    ASSERT(qvec != NULL);

    GV_SearchResult results[INSERT_COUNT];
    memset(results, 0, sizeof(results));
    int count = pq_range_search(index, qvec, 100.0f, results, INSERT_COUNT,
                                   GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(count > 0);

    for (int i = 0; i < count; i++) {
        ASSERT(results[i].distance <= 100.0f);
    }

    for (int i = 0; i < count; i++) vector_destroy((GV_Vector *)results[i].vector);
    vector_destroy(qvec);
    pq_destroy(index);
    return 0;
}

static int test_pq_delete_update(void) {
    GV_PQConfig config = {0};
    config.m           = M;
    config.nbits       = 8;
    config.train_iters = 10;

    void *index = pq_create(DIM, &config);
    ASSERT(index != NULL);

    float train_data[TRAIN_COUNT * DIM];
    generate_training_data(train_data, TRAIN_COUNT, DIM);
    ASSERT(pq_train(index, train_data, TRAIN_COUNT) == 0);

    for (size_t i = 0; i < INSERT_COUNT; i++) {
        GV_Vector *vec = vector_create_from_data(DIM, &train_data[i * DIM]);
        ASSERT(vec != NULL);
        ASSERT(pq_insert(index, vec) == 0);
        /* pq_insert takes ownership of vec */
    }
    ASSERT(pq_count(index) == INSERT_COUNT);

    ASSERT(pq_delete(index, 0) == 0);

    float new_data[DIM];
    for (size_t j = 0; j < DIM; j++) {
        new_data[j] = 1.0f;
    }
    ASSERT(pq_update(index, 1, new_data, DIM) == 0);

    pq_destroy(index);
    return 0;
}

static int test_pq_db_integration(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_PQ);
    ASSERT(db != NULL);

    float train_data[TRAIN_COUNT * DIM];
    generate_training_data(train_data, TRAIN_COUNT, DIM);
    ASSERT(db_pq_train(db, train_data, TRAIN_COUNT, DIM) == 0);

    for (size_t i = 0; i < INSERT_COUNT; i++) {
        ASSERT(db_add_vector(db, &train_data[i * DIM], DIM) == 0);
    }

    float query[DIM];
    for (size_t j = 0; j < DIM; j++) {
        query[j] = sinf((float)j);
    }

    GV_SearchResult results[5];
    memset(results, 0, sizeof(results));
    int count = db_search(db, query, 5, results, GV_DISTANCE_EUCLIDEAN);
    ASSERT(count > 0);

    gv_search_results_free(results, (size_t)count);
    db_close(db);
    return 0;
}

static int test_pq_save_load(void) {
    char filepath_buf[512];
    gv_test_make_temp_path(filepath_buf, sizeof(filepath_buf), "test_pq_save", ".db");
    const char *filepath = filepath_buf;

    gv_test_remove_db(filepath);

    GV_Database *db = db_open(filepath, DIM, GV_INDEX_TYPE_PQ);
    ASSERT(db != NULL);

    float train_data[TRAIN_COUNT * DIM];
    generate_training_data(train_data, TRAIN_COUNT, DIM);
    ASSERT(db_pq_train(db, train_data, TRAIN_COUNT, DIM) == 0);

    for (size_t i = 0; i < INSERT_COUNT; i++) {
        ASSERT(db_add_vector(db, &train_data[i * DIM], DIM) == 0);
    }

    ASSERT(db_save(db, filepath) == 0);
    db_close(db);

    GV_Database *db2 = db_open(filepath, DIM, GV_INDEX_TYPE_PQ);
    ASSERT(db2 != NULL);

    float query[DIM];
    for (size_t j = 0; j < DIM; j++) {
        query[j] = sinf((float)j);
    }

    GV_SearchResult results[5];
    memset(results, 0, sizeof(results));
    int count = db_search(db2, query, 5, results, GV_DISTANCE_EUCLIDEAN);
    ASSERT(count > 0);

    gv_search_results_free(results, (size_t)count);
    db_close(db2);

    gv_test_remove_db(filepath);
    return 0;
}

static int test_pq_exact_distances(void) {
    GV_PQConfig config = { .m = M, .nbits = 4, .train_iters = 5 };
    void *index = pq_create(DIM, &config);
    ASSERT(index != NULL);
    float train[TRAIN_COUNT * DIM];
    generate_training_data(train, TRAIN_COUNT, DIM);
    for (size_t i = 0; i < TRAIN_COUNT * DIM; i++) train[i] = fabsf(train[i]) + 1.0f;
    ASSERT(pq_train(index, train, TRAIN_COUNT) == 0);
    for (size_t i = 0; i < 20; i++) {
        GV_Vector *v = vector_create_from_data(DIM, &train[i * DIM]);
        ASSERT(v != NULL && pq_insert(index, v) == 0);
    }
    GV_Vector *q = vector_create_from_data(DIM, &train[0]);
    ASSERT(q != NULL);
    GV_SearchResult res[3];
    memset(res, 0, sizeof(res));
    int n = pq_search(index, q, 3, res, GV_DISTANCE_DOT_PRODUCT, NULL, NULL);
    ASSERT(n == 3);
    for (int i = 0; i < n; i++) {
        float dot = 0.0f;
        const float *row = &train[res[i].id * DIM];
        for (size_t j = 0; j < DIM; j++) dot += row[j] * train[j];
        ASSERT(res[i].distance < 0.0f);
        ASSERT(fabsf(res[i].distance + dot) < 1e-3f * fabsf(dot));
    }
    gv_search_results_free(res, (size_t)n);
    memset(res, 0, sizeof(res));
    n = pq_search(index, q, 1, res, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(n == 1 && res[0].id == 0 && fabsf(res[0].distance) < 1e-4f);
    gv_search_results_free(res, (size_t)n);
    vector_destroy(q);
    pq_destroy(index);
    return 0;
}

static int test_pq_exact_mode(void) {
    GV_PQConfig config = { .m = M, .nbits = 4, .train_iters = 5 };
    void *index = pq_create(DIM, &config);
    ASSERT(index != NULL);
    float train[TRAIN_COUNT * DIM];
    generate_training_data(train, TRAIN_COUNT, DIM);
    ASSERT(pq_train(index, train, TRAIN_COUNT) == 0);
    for (size_t i = 0; i < TRAIN_COUNT; i++) {
        GV_Vector *v = vector_create_from_data(DIM, &train[i * DIM]);
        ASSERT(v != NULL && pq_insert(index, v) == 0);
    }
    float query[DIM];
    for (size_t j = 0; j < DIM; j++) query[j] = cosf((float)j * 0.7f);
    GV_Vector *q = vector_create_from_data(DIM, query);
    ASSERT(q != NULL);

    float best[5];
    for (int i = 0; i < 5; i++) best[i] = INFINITY;
    for (size_t i = 0; i < TRAIN_COUNT; i++) {
        float d = 0.0f;
        for (size_t j = 0; j < DIM; j++) {
            float diff = train[i * DIM + j] - query[j];
            d += diff * diff;
        }
        d = sqrtf(d);
        for (int a = 0; a < 5; a++) {
            if (d < best[a]) {
                for (int b = 4; b > a; b--) best[b] = best[b - 1];
                best[a] = d;
                break;
            }
        }
    }

    GV_SearchResult res[5];
    memset(res, 0, sizeof(res));
    ASSERT(pq_search_exact(index, q, 0, res, GV_DISTANCE_EUCLIDEAN, NULL, NULL) == 0);
    int n = pq_search_exact(index, q, 5, res, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(n == 5);
    for (int i = 0; i < n; i++) ASSERT(fabsf(res[i].distance - best[i]) < 1e-4f);
    gv_search_results_free(res, (size_t)n);

    GV_SearchResult rres[TRAIN_COUNT];
    memset(rres, 0, sizeof(rres));
    n = pq_range_search_exact(index, q, best[4], rres, TRAIN_COUNT, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(n >= 5);
    gv_search_results_free(rres, (size_t)n);

    vector_destroy(q);
    pq_destroy(index);
    return 0;
}

static int test_pq_db_force_exact(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_PQ);
    ASSERT(db != NULL);
    float train[TRAIN_COUNT * DIM];
    generate_training_data(train, TRAIN_COUNT, DIM);
    ASSERT(db_pq_train(db, train, TRAIN_COUNT, DIM) == 0);
    for (size_t i = 0; i < TRAIN_COUNT; i++) ASSERT(db_add_vector(db, &train[i * DIM], DIM) == 0);
    db_set_force_exact_search(db, 1);
    GV_SearchResult res[1];
    memset(res, 0, sizeof(res));
    int n = db_search(db, &train[37 * DIM], 1, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n == 1 && fabsf(res[0].distance) < 1e-4f);
    gv_search_results_free(res, (size_t)n);
    db_close(db);
    return 0;
}

int main(void) {
    int rc = 0;

    rc |= test_pq_exact_distances();
    rc |= test_pq_create_destroy();
    rc |= test_pq_train_insert_search();
    rc |= test_pq_is_trained();
    rc |= test_pq_range_search();
    rc |= test_pq_delete_update();
    rc |= test_pq_db_integration();
    rc |= test_pq_save_load();
    rc |= test_pq_exact_mode();
    rc |= test_pq_db_force_exact();

    return rc != 0;
}
