#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include "gigavector.h"
#include "../test_tmp.h"

#define ASSERT(cond) do { if (!(cond)) { fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond); return -1; } } while (0)

static int test_ivfflat_create_destroy(void) {
    GV_IVFFlatConfig config = {
        .nlist      = 4,
        .nprobe     = 2,
        .train_iters = 10,
        .use_cosine = 0
    };

    void *index = ivfflat_create(8, &config);
    ASSERT(index != NULL);

    ivfflat_destroy(index);

    void *index2 = ivfflat_create(16, NULL);
    ASSERT(index2 != NULL);
    ivfflat_destroy(index2);

    return 0;
}

static int test_ivfflat_train_insert_search(void) {
    const size_t dim = 8;
    const size_t ntrain = 100;
    const size_t ninsert = 50;
    const size_t k = 5;

    GV_IVFFlatConfig config = {
        .nlist      = 4,
        .nprobe     = 2,
        .train_iters = 10,
        .use_cosine = 0
    };

    void *index = ivfflat_create(dim, &config);
    ASSERT(index != NULL);

    float train_data[100 * 8];
    for (size_t i = 0; i < ntrain; i++) {
        for (size_t j = 0; j < dim; j++) {
            train_data[i * dim + j] = (float)(i * dim + j) / 100.0f;
        }
    }

    int rc = ivfflat_train(index, train_data, ntrain);
    ASSERT(rc == 0);

    for (size_t i = 0; i < ninsert; i++) {
        float vec[8];
        for (size_t j = 0; j < dim; j++) {
            vec[j] = (float)(i * dim + j) / 100.0f;
        }
        GV_Vector *v = vector_create_from_data(dim, vec);
        ASSERT(v != NULL);
        rc = ivfflat_insert(index, v);
        ASSERT(rc == 0);
    }

    ASSERT(ivfflat_count(index) == ninsert);

    float query_data[8] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
    GV_Vector *query = vector_create_from_data(dim, query_data);
    ASSERT(query != NULL);

    GV_SearchResult results[5];
    memset(results, 0, sizeof(results));
    int found = ivfflat_search(index, query, k, results, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(found > 0);
    ASSERT(found <= (int)k);

    for (int i = 0; i < found; i++) {
        ASSERT(results[i].distance >= 0.0f);
        if (i > 0) {
            ASSERT(results[i].distance >= results[i - 1].distance);
        }
    }

    for (int i = 0; i < found; i++) vector_destroy((GV_Vector *)results[i].vector);
    vector_destroy(query);
    ivfflat_destroy(index);
    return 0;
}

static int test_ivfflat_is_trained(void) {
    const size_t dim = 8;
    GV_IVFFlatConfig config = {
        .nlist      = 4,
        .nprobe     = 2,
        .train_iters = 10,
        .use_cosine = 0
    };

    void *index = ivfflat_create(dim, &config);
    ASSERT(index != NULL);

    ASSERT(ivfflat_is_trained(index) == 0);

    float train_data[100 * 8];
    for (size_t i = 0; i < 100; i++) {
        for (size_t j = 0; j < dim; j++) {
            train_data[i * dim + j] = (float)(i * dim + j) / 100.0f;
        }
    }
    int rc = ivfflat_train(index, train_data, 100);
    ASSERT(rc == 0);

    ASSERT(ivfflat_is_trained(index) == 1);

    ivfflat_destroy(index);
    return 0;
}

static int test_ivfflat_range_search(void) {
    const size_t dim = 8;
    const size_t ntrain = 100;
    const size_t ninsert = 50;

    GV_IVFFlatConfig config = {
        .nlist      = 4,
        .nprobe     = 4, /* probe all lists for thorough range search */
        .train_iters = 10,
        .use_cosine = 0
    };

    void *index = ivfflat_create(dim, &config);
    ASSERT(index != NULL);

    float train_data[100 * 8];
    for (size_t i = 0; i < ntrain; i++) {
        for (size_t j = 0; j < dim; j++) {
            train_data[i * dim + j] = (float)(i * dim + j) / 100.0f;
        }
    }
    ASSERT(ivfflat_train(index, train_data, ntrain) == 0);

    for (size_t i = 0; i < ninsert; i++) {
        float vec[8];
        for (size_t j = 0; j < dim; j++) {
            vec[j] = (float)i / (float)ninsert;
        }
        GV_Vector *v = vector_create_from_data(dim, vec);
        ASSERT(v != NULL);
        ASSERT(ivfflat_insert(index, v) == 0);
    }

    float query_data[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    GV_Vector *query = vector_create_from_data(dim, query_data);
    ASSERT(query != NULL);

    GV_SearchResult results[50];
    memset(results, 0, sizeof(results));
    float radius = 5.0f;
    int found = ivfflat_range_search(index, query, radius, results, 50,
                                         GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(found >= 0);

    for (int i = 0; i < found; i++) {
        ASSERT(results[i].distance <= radius);
    }

    for (int i = 0; i < found; i++) vector_destroy((GV_Vector *)results[i].vector);
    vector_destroy(query);
    ivfflat_destroy(index);
    return 0;
}

static int test_ivfflat_delete_update(void) {
    const size_t dim = 8;
    const size_t ntrain = 100;
    const size_t ninsert = 20;

    GV_IVFFlatConfig config = {
        .nlist      = 4,
        .nprobe     = 2,
        .train_iters = 10,
        .use_cosine = 0
    };

    void *index = ivfflat_create(dim, &config);
    ASSERT(index != NULL);

    float train_data[100 * 8];
    for (size_t i = 0; i < ntrain; i++) {
        for (size_t j = 0; j < dim; j++) {
            train_data[i * dim + j] = (float)(i * dim + j) / 100.0f;
        }
    }
    ASSERT(ivfflat_train(index, train_data, ntrain) == 0);

    for (size_t i = 0; i < ninsert; i++) {
        float vec[8];
        for (size_t j = 0; j < dim; j++) {
            vec[j] = (float)(i + 1) * 0.1f;
        }
        GV_Vector *v = vector_create_from_data(dim, vec);
        ASSERT(v != NULL);
        ASSERT(ivfflat_insert(index, v) == 0);
    }
    ASSERT(ivfflat_count(index) == ninsert);

    int rc = ivfflat_delete(index, 0);
    ASSERT(rc == 0);
    ASSERT(ivfflat_count(index) == ninsert - 1);

    float new_data[8] = {9.0f, 9.0f, 9.0f, 9.0f, 9.0f, 9.0f, 9.0f, 9.0f};
    rc = ivfflat_update(index, 1, new_data, dim);
    ASSERT(rc == 0);
    ASSERT(ivfflat_count(index) == ninsert - 1);

    ivfflat_destroy(index);
    return 0;
}

static int test_ivfflat_db_integration(void) {
    const size_t dim = 8;
    const size_t ntrain = 100;
    const size_t ninsert = 30;

    GV_Database *db = db_open(NULL, dim, GV_INDEX_TYPE_IVFFLAT);
    ASSERT(db != NULL);

    float train_data[100 * 8];
    for (size_t i = 0; i < ntrain; i++) {
        for (size_t j = 0; j < dim; j++) {
            train_data[i * dim + j] = (float)(i * dim + j) / 100.0f;
        }
    }

    int rc = db_ivfflat_train(db, train_data, ntrain, dim);
    ASSERT(rc == 0);

    for (size_t i = 0; i < ninsert; i++) {
        float vec[8];
        for (size_t j = 0; j < dim; j++) {
            vec[j] = (float)(i * dim + j) / 100.0f;
        }
        rc = db_add_vector(db, vec, dim);
        ASSERT(rc == 0);
    }

    float query[8] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
    GV_SearchResult results[5];
    memset(results, 0, sizeof(results));
    int found = db_search(db, query, 5, results, GV_DISTANCE_EUCLIDEAN);
    ASSERT(found > 0);
    ASSERT(found <= 5);

    for (int i = 0; i < found; i++) {
        ASSERT(results[i].distance >= 0.0f);
    }

    gv_search_results_free(results, (size_t)found);
    db_close(db);
    return 0;
}

static int test_ivfflat_save_load(void) {
    char filepath_buf[512];
    gv_test_make_temp_path(filepath_buf, sizeof(filepath_buf), "test_ivfflat_save", ".db");
    const char *filepath = filepath_buf;
    const size_t dim = 8;
    const size_t ntrain = 100;
    const size_t ninsert = 30;

    gv_test_remove_db(filepath);

    GV_Database *db = db_open(NULL, dim, GV_INDEX_TYPE_IVFFLAT);
    ASSERT(db != NULL);

    float train_data[100 * 8];
    for (size_t i = 0; i < ntrain; i++) {
        for (size_t j = 0; j < dim; j++) {
            train_data[i * dim + j] = (float)(i * dim + j) / 100.0f;
        }
    }
    ASSERT(db_ivfflat_train(db, train_data, ntrain, dim) == 0);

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

    ASSERT(db_save(db, filepath) == 0);
    db_close(db);

    GV_Database *db2 = db_open(filepath, dim, GV_INDEX_TYPE_IVFFLAT);
    ASSERT(db2 != NULL);

    GV_SearchResult results_after[5];
    memset(results_after, 0, sizeof(results_after));
    int found_after = db_search(db2, query, 5, results_after, GV_DISTANCE_EUCLIDEAN);
    ASSERT(found_after > 0);

    ASSERT(found_before == found_after);

    for (int i = 0; i < found_before; i++) {
        float diff = fabsf(results_before[i].distance - results_after[i].distance);
        ASSERT(diff < 1e-5f);
    }

    gv_search_results_free(results_before, (size_t)found_before);
    gv_search_results_free(results_after, (size_t)found_after);
    db_close(db2);

    gv_test_remove_db(filepath);

    return 0;
}


/** Build a trained 4-list IVF-Flat over 64 deterministic 8-d vectors (ids 0..63). */
static void *build_small_ivfflat(int use_cosine) {
    GV_IVFFlatConfig config = { .nlist = 4, .nprobe = 4, .train_iters = 10, .use_cosine = use_cosine };
    void *index = ivfflat_create(8, &config);
    if (!index) return NULL;
    float data[64 * 8];
    for (size_t i = 0; i < 64 * 8; i++) data[i] = (float)((i * 37) % 23) / 7.0f - 1.0f;
    if (ivfflat_train(index, data, 64) != 0) { ivfflat_destroy(index); return NULL; }
    for (size_t i = 0; i < 64; i++) {
        GV_Vector *v = vector_create_from_data(8, data + i * 8);
        if (!v || ivfflat_insert(index, v) != 0) { vector_destroy(v); ivfflat_destroy(index); return NULL; }
    }
    return index;
}

/** DOT_PRODUCT distances are negated dots and can be negative. */
static int test_ivfflat_dot_product_negative(void) {
    void *index = build_small_ivfflat(0);
    ASSERT(index != NULL);
    float q[8] = {3, 3, 3, 3, 3, 3, 3, 3};
    GV_Vector *query = vector_create_from_data(8, q);
    GV_SearchResult results[5];
    memset(results, 0, sizeof(results));
    int n = ivfflat_search(index, query, 5, results, GV_DISTANCE_DOT_PRODUCT, NULL, NULL);
    ASSERT(n == 5);
    ASSERT(results[0].distance < 0.0f);
    for (int i = 1; i < n; i++) ASSERT(results[i - 1].distance <= results[i].distance);
    gv_search_results_free(results, (size_t)n);

    memset(results, 0, sizeof(results));
    n = ivfflat_range_search(index, query, -1.0f, results, 5, GV_DISTANCE_DOT_PRODUCT, NULL, NULL);
    ASSERT(n > 0);
    for (int i = 0; i < n; i++) ASSERT(results[i].distance <= -1.0f);
    gv_search_results_free(results, (size_t)n);
    vector_destroy(query);
    ivfflat_destroy(index);
    return 0;
}

/** Euclidean results are true (sqrt) L2 and deleted rows never come back. */
static int test_ivfflat_sqrt_l2_and_delete(void) {
    void *index = build_small_ivfflat(0);
    ASSERT(index != NULL);
    float q[8] = {0.5f, -0.25f, 0.1f, 0.0f, 0.3f, -0.6f, 0.2f, 0.9f};
    GV_Vector *query = vector_create_from_data(8, q);
    GV_SearchResult results[3];
    memset(results, 0, sizeof(results));
    int n = ivfflat_search(index, query, 3, results, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(n == 3);
    for (int i = 0; i < n; i++) {
        float sq = 0.0f;
        for (int d = 0; d < 8; d++) { float df = q[d] - results[i].vector->data[d]; sq += df * df; }
        ASSERT(fabsf(results[i].distance - sqrtf(sq)) < 1e-4f);
    }
    size_t victim = results[0].id;
    gv_search_results_free(results, (size_t)n);
    ASSERT(ivfflat_delete(index, victim) == 0);
    memset(results, 0, sizeof(results));
    n = ivfflat_search(index, query, 3, results, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    for (int i = 0; i < n; i++) ASSERT(results[i].id != victim);
    gv_search_results_free(results, (size_t)n);

    ASSERT(ivfflat_search(index, query, 0, results, GV_DISTANCE_EUCLIDEAN, NULL, NULL) == 0);
    vector_destroy(query);
    ivfflat_destroy(index);
    return 0;
}

/** A cosine index must probe with the normalised query. */
static int test_ivfflat_cosine_unnormalized_query(void) {
    void *index = build_small_ivfflat(1);
    ASSERT(index != NULL);
    ivfflat_set_nprobe(index, 1);
    float q1[8] = {0.2f, 0.1f, -0.3f, 0.4f, 0.0f, 0.5f, -0.1f, 0.2f};
    float q2[8];
    for (int d = 0; d < 8; d++) q2[d] = q1[d] * 250.0f;
    GV_Vector *a = vector_create_from_data(8, q1);
    GV_Vector *b = vector_create_from_data(8, q2);
    GV_SearchResult ra[4], rb[4];
    memset(ra, 0, sizeof(ra));
    memset(rb, 0, sizeof(rb));
    int na = ivfflat_search(index, a, 4, ra, GV_DISTANCE_COSINE, NULL, NULL);
    int nb = ivfflat_search(index, b, 4, rb, GV_DISTANCE_COSINE, NULL, NULL);
    ASSERT(na == nb && na > 0);
    for (int i = 0; i < na; i++) {
        ASSERT(memcmp(ra[i].vector->data, rb[i].vector->data, 8 * sizeof(float)) == 0);
        ASSERT(fabsf(ra[i].distance - rb[i].distance) < 1e-4f);
    }
    gv_search_results_free(ra, (size_t)na);
    gv_search_results_free(rb, (size_t)nb);
    vector_destroy(a);
    vector_destroy(b);
    ivfflat_destroy(index);
    return 0;
}

/** The loader rejects a header whose nlist*dim would overflow. */
static int test_ivfflat_load_rejects_overflow(void) {
    FILE *f = tmpfile();
    ASSERT(f != NULL);
    uint32_t hdr[7] = {0x40000000u, 0xFFFFFFFFu, 1, 1, 0, 1, 0};
    for (int i = 0; i < 7; i++) ASSERT(fwrite(&hdr[i], sizeof(uint32_t), 1, f) == 1);
    rewind(f);
    void *loaded = NULL;
    ASSERT(ivfflat_load(&loaded, f, 0, 7) == -1);
    ASSERT(loaded == NULL);
    fclose(f);
    return 0;
}

int main(void) {
    int rc = 0;
    rc |= test_ivfflat_create_destroy();
    rc |= test_ivfflat_train_insert_search();
    rc |= test_ivfflat_is_trained();
    rc |= test_ivfflat_range_search();
    rc |= test_ivfflat_delete_update();
    rc |= test_ivfflat_db_integration();
    rc |= test_ivfflat_save_load();
    rc |= test_ivfflat_dot_product_negative();
    rc |= test_ivfflat_sqrt_l2_and_delete();
    rc |= test_ivfflat_cosine_unnormalized_query();
    rc |= test_ivfflat_load_rejects_overflow();
    return rc;
}
