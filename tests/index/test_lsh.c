#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include "gigavector.h"
#include "../test_tmp.h"

#define ASSERT(cond) do { if (!(cond)) { fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond); return -1; } } while (0)

static int test_lsh_create_destroy(void) {
    const size_t dim = 8;
    GV_LSHConfig config = {0};
    config.num_tables = 4;
    config.num_hash_bits = 8;
    config.seed = 42;

    GV_SoAStorage *storage = soa_storage_create(dim, 0);
    ASSERT(storage != NULL);

    void *index = lsh_create(dim, &config, storage);
    ASSERT(index != NULL);

    lsh_destroy(index);
    soa_storage_destroy(storage);

    return 0;
}

static int test_lsh_insert_search(void) {
    const size_t dim = 8;
    const int num_vectors = 20;
    GV_LSHConfig config = {0};
    config.num_tables = 4;
    config.num_hash_bits = 8;
    config.seed = 42;

    GV_SoAStorage *storage = soa_storage_create(dim, 0);
    ASSERT(storage != NULL);

    void *index = lsh_create(dim, &config, storage);
    ASSERT(index != NULL);

    for (int i = 0; i < num_vectors; i++) {
        float data[8];
        for (int j = 0; j < (int)dim; j++) {
            data[j] = (float)(i * (int)dim + j) / 10.0f;
        }
        GV_Vector *vec = vector_create_from_data(dim, data);
        ASSERT(vec != NULL);
        int rc = lsh_insert(index, vec);
        ASSERT(rc == 0);
        /* lsh_insert takes ownership - do NOT destroy vec */
    }

    ASSERT(lsh_count(index) == (size_t)num_vectors);

    float query_data[8];
    for (int j = 0; j < (int)dim; j++) {
        query_data[j] = (float)j / 10.0f;
    }
    GV_Vector *query = vector_create_from_data(dim, query_data);
    ASSERT(query != NULL);

    GV_SearchResult results[5];
    memset(results, 0, sizeof(results));
    int count = lsh_search(index, query, 5, results, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(count > 0);

    for (int i = 0; i < count; i++) vector_destroy((GV_Vector *)results[i].vector);
    vector_destroy(query);
    lsh_destroy(index);
    soa_storage_destroy(storage);

    return 0;
}

static int test_lsh_range_search(void) {
    const size_t dim = 8;
    const int num_vectors = 20;
    GV_LSHConfig config = {0};
    config.num_tables = 4;
    config.num_hash_bits = 8;
    config.seed = 42;

    GV_SoAStorage *storage = soa_storage_create(dim, 0);
    ASSERT(storage != NULL);

    void *index = lsh_create(dim, &config, storage);
    ASSERT(index != NULL);

    for (int i = 0; i < num_vectors; i++) {
        float data[8];
        for (int j = 0; j < (int)dim; j++) {
            data[j] = (float)(i * (int)dim + j) / 10.0f;
        }
        GV_Vector *vec = vector_create_from_data(dim, data);
        ASSERT(vec != NULL);
        ASSERT(lsh_insert(index, vec) == 0);
        /* lsh_insert takes ownership - do NOT destroy vec */
    }

    float query_data[8] = {0.0f, 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f};
    GV_Vector *query = vector_create_from_data(dim, query_data);
    ASSERT(query != NULL);

    GV_SearchResult results[20];
    memset(results, 0, sizeof(results));
    int count = lsh_range_search(index, query, 50.0f, results, 20,
                                    GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(count >= 0);

    for (int i = 0; i < count; i++) {
        ASSERT(results[i].distance <= 50.0f);
    }

    for (int i = 0; i < count; i++) vector_destroy((GV_Vector *)results[i].vector);
    vector_destroy(query);
    lsh_destroy(index);
    soa_storage_destroy(storage);

    return 0;
}

static int test_lsh_delete(void) {
    const size_t dim = 8;
    GV_LSHConfig config = {0};
    config.num_tables = 4;
    config.num_hash_bits = 8;
    config.seed = 42;

    GV_SoAStorage *storage = soa_storage_create(dim, 0);
    ASSERT(storage != NULL);

    void *index = lsh_create(dim, &config, storage);
    ASSERT(index != NULL);

    for (int i = 0; i < 5; i++) {
        float data[8];
        for (int j = 0; j < (int)dim; j++) {
            data[j] = (float)(i * (int)dim + j) / 10.0f;
        }
        GV_Vector *vec = vector_create_from_data(dim, data);
        ASSERT(vec != NULL);
        ASSERT(lsh_insert(index, vec) == 0);
        /* lsh_insert takes ownership - do NOT destroy vec */
    }

    ASSERT(lsh_count(index) == 5);

    int rc = lsh_delete(index, 2);
    ASSERT(rc == 0);

    lsh_destroy(index);
    soa_storage_destroy(storage);

    return 0;
}

static int test_lsh_update(void) {
    const size_t dim = 8;
    GV_LSHConfig config = {0};
    config.num_tables = 4;
    config.num_hash_bits = 8;
    config.seed = 42;

    GV_SoAStorage *storage = soa_storage_create(dim, 0);
    ASSERT(storage != NULL);

    void *index = lsh_create(dim, &config, storage);
    ASSERT(index != NULL);

    float data[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    GV_Vector *vec = vector_create_from_data(dim, data);
    ASSERT(vec != NULL);
    ASSERT(lsh_insert(index, vec) == 0);
    /* lsh_insert takes ownership - do NOT destroy vec */

    ASSERT(lsh_count(index) == 1);

    float new_data[8] = {10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f, 70.0f, 80.0f};
    int rc = lsh_update(index, 0, new_data, dim);
    ASSERT(rc == 0);

    lsh_destroy(index);
    soa_storage_destroy(storage);

    return 0;
}

static int test_lsh_db_integration(void) {
    const size_t dim = 8;

    GV_Database *db = db_open(NULL, dim, GV_INDEX_TYPE_LSH);
    if (db == NULL) {
        return 0;
    }

    for (int i = 0; i < 20; i++) {
        float data[8];
        for (int j = 0; j < (int)dim; j++) {
            data[j] = (float)(i * (int)dim + j) / 10.0f;
        }
        ASSERT(db_add_vector(db, data, dim) == 0);
    }

    float query[8] = {0.0f, 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f};
    GV_SearchResult results[5];
    memset(results, 0, sizeof(results));
    int count = db_search(db, query, 5, results, GV_DISTANCE_EUCLIDEAN);
    ASSERT(count > 0);

    for (int i = 0; i < count; i++) {
        ASSERT(results[i].distance >= 0.0f);
    }

    gv_search_results_free(results, (size_t)count);
    db_close(db);

    return 0;
}

static int test_lsh_save_load(void) {
    char filepath_buf[512];
    gv_test_make_temp_path(filepath_buf, sizeof(filepath_buf), "test_lsh_save", ".db");
    const char *filepath = filepath_buf;
    const size_t dim = 8;

    gv_test_remove_db(filepath);

    GV_Database *db = db_open(NULL, dim, GV_INDEX_TYPE_LSH);
    if (db == NULL) {
        return 0;
    }

    for (int i = 0; i < 10; i++) {
        float data[8];
        for (int j = 0; j < (int)dim; j++) {
            data[j] = (float)(i * (int)dim + j) / 10.0f;
        }
        ASSERT(db_add_vector(db, data, dim) == 0);
    }

    ASSERT(db_save(db, filepath) == 0);
    db_close(db);

    GV_Database *db2 = db_open(filepath, dim, GV_INDEX_TYPE_LSH);
    ASSERT(db2 != NULL);

    float query[8] = {0.0f, 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f};
    GV_SearchResult results[5];
    memset(results, 0, sizeof(results));
    int count = db_search(db2, query, 5, results, GV_DISTANCE_EUCLIDEAN);
    ASSERT(count > 0);

    gv_search_results_free(results, (size_t)count);
    db_close(db2);

    gv_test_remove_db(filepath);

    return 0;
}

static int test_lsh_metadata_filter(void) {
    const size_t dim = 8;

    GV_Database *db = db_open(NULL, dim, GV_INDEX_TYPE_LSH);
    if (db == NULL) {
        return 0;
    }

    for (int i = 0; i < 10; i++) {
        float data[8];
        for (int j = 0; j < (int)dim; j++) {
            data[j] = (float)(i * (int)dim + j) / 10.0f;
        }
        const char *value = (i % 2 == 0) ? "even" : "odd";
        ASSERT(db_add_vector_with_metadata(db, data, dim, "category", value) == 0);
    }

    float query[8] = {0.0f, 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f};
    GV_SearchResult results[10];
    memset(results, 0, sizeof(results));
    int count = db_search_filtered(db, query, 5, results, GV_DISTANCE_EUCLIDEAN,
                                      "category", "even");
    ASSERT(count > 0);

    for (int i = 0; i < count; i++) {
        if (results[i].vector != NULL && results[i].vector->metadata != NULL) {
            GV_Metadata *md = results[i].vector->metadata;
            int found = 0;
            while (md != NULL) {
                if (strcmp(md->key, "category") == 0 && strcmp(md->value, "even") == 0) {
                    found = 1;
                    break;
                }
                md = md->next;
            }
            ASSERT(found);
        }
    }

    gv_search_results_free(results, (size_t)count);
    db_close(db);

    return 0;
}

static int test_lsh_dot_product_negative(void) {
    const size_t dim = 8;
    GV_LSHConfig config = { .num_tables = 4, .num_hash_bits = 4, .seed = 7 };
    void *index = lsh_create(dim, &config, NULL);
    ASSERT(index != NULL);
    float v[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    GV_Vector *vec = vector_create_from_data(dim, v);
    ASSERT(vec != NULL && lsh_insert(index, vec) == 0);
    GV_Vector *q = vector_create_from_data(dim, v);
    ASSERT(q != NULL);
    GV_SearchResult res[1];
    memset(res, 0, sizeof(res));
    int n = lsh_search(index, q, 1, res, GV_DISTANCE_DOT_PRODUCT, NULL, NULL);
    ASSERT(n == 1);
    ASSERT(fabsf(res[0].distance + 204.0f) < 1e-3f);
    gv_search_results_free(res, (size_t)n);
    memset(res, 0, sizeof(res));
    n = lsh_range_search(index, q, -100.0f, res, 1, GV_DISTANCE_DOT_PRODUCT, NULL, NULL);
    ASSERT(n == 1);
    gv_search_results_free(res, (size_t)n);
    vector_destroy(q);
    lsh_destroy(index);
    return 0;
}

int main(void) {
    int rc = 0;

    rc |= test_lsh_dot_product_negative();
    rc |= test_lsh_create_destroy();
    rc |= test_lsh_insert_search();
    rc |= test_lsh_range_search();
    rc |= test_lsh_delete();
    rc |= test_lsh_update();
    rc |= test_lsh_db_integration();
    rc |= test_lsh_save_load();
    rc |= test_lsh_metadata_filter();

    return rc != 0;
}
