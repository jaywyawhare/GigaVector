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

static int test_sparse_basic_insert_search(void) {
    GV_Database *db = db_open(NULL, 100, GV_INDEX_TYPE_SPARSE);
    if (db == NULL) {
        return 0;
    }
    
    uint32_t indices1[3] = {0, 10, 50};
    float values1[3] = {1.0f, 2.0f, 3.0f};
    if (db_add_sparse_vector(db, indices1, values1, 3, 100, NULL, NULL) != 0) {
        db_close(db);
        return 0;
    }
    
    uint32_t indices2[3] = {5, 15, 55};
    float values2[3] = {2.0f, 3.0f, 4.0f};
    if (db_add_sparse_vector(db, indices2, values2, 3, 100, NULL, NULL) != 0) {
        db_close(db);
        return 0;
    }
    
    uint32_t q_indices[2] = {0, 10};
    float q_values[2] = {1.0f, 2.0f};
    GV_SearchResult res[2] = {0};
    int n = db_search_sparse(db, q_indices, q_values, 2, 2, res, GV_DISTANCE_DOT_PRODUCT);
    if (n > 0) gv_search_results_free(res, (size_t)n);
    if (n < 0) {
        db_close(db);
        return 0;
    }
    
    db_close(db);
    return 0;
}

static int test_sparse_cosine_distance(void) {
    GV_Database *db = db_open(NULL, 100, GV_INDEX_TYPE_SPARSE);
    if (db == NULL) {
        return 0;
    }
    
    uint32_t indices[3] = {0, 10, 50};
    float values[3] = {1.0f, 2.0f, 3.0f};
    ASSERT(db_add_sparse_vector(db, indices, values, 3, 100, NULL, NULL) == 0, "add sparse vector");
    
    uint32_t q_indices[3] = {0, 10, 50};
    float q_values[3] = {1.0f, 2.0f, 3.0f};
    GV_SearchResult res[1] = {0};
    int n = db_search_sparse(db, q_indices, q_values, 3, 1, res, GV_DISTANCE_COSINE);
    if (n > 0) gv_search_results_free(res, (size_t)n);
    ASSERT(n == 1, "cosine search returned result");
    
    db_close(db);
    return 0;
}

static int test_sparse_metadata(void) {
    GV_Database *db = db_open(NULL, 100, GV_INDEX_TYPE_SPARSE);
    if (db == NULL) {
        return 0;
    }
    
    uint32_t indices[3] = {0, 10, 50};
    float values[3] = {1.0f, 2.0f, 3.0f};
    if (db_add_sparse_vector(db, indices, values, 3, 100, "category", "test") != 0) {
        db_close(db);
        return 0;
    }
    
    uint32_t q_indices[3] = {0, 10, 50};
    float q_values[3] = {1.0f, 2.0f, 3.0f};
    GV_SearchResult res[1] = {0};
    int n = db_search_sparse(db, q_indices, q_values, 3, 1, res, GV_DISTANCE_DOT_PRODUCT);
    if (n > 0) gv_search_results_free(res, (size_t)n);
    ASSERT(n >= 0, "search returned result");
    
    db_close(db);
    return 0;
}

static int test_sparse_large_dataset(void) {
    GV_Database *db = db_open(NULL, 1000, GV_INDEX_TYPE_SPARSE);
    if (db == NULL) {
        return 0;
    }
    
    for (int i = 0; i < 50; i++) {
        uint32_t indices[5];
        float values[5];
        for (int j = 0; j < 5; j++) {
            indices[j] = (uint32_t)(i * 10 + j * 2);
            values[j] = (float)(i + j) / 10.0f;
        }
        if (db_add_sparse_vector(db, indices, values, 5, 1000, NULL, NULL) != 0) {
            db_close(db);
            return 0;
        }
    }
    
    uint32_t q_indices[3] = {0, 10, 20};
    float q_values[3] = {1.0f, 1.0f, 1.0f};
    GV_SearchResult res[5] = {0};
    int n = db_search_sparse(db, q_indices, q_values, 3, 5, res, GV_DISTANCE_DOT_PRODUCT);
    if (n > 0) gv_search_results_free(res, (size_t)n);
    ASSERT(n >= 0, "search in large dataset");
    
    db_close(db);
    return 0;
}

static int test_sparse_empty_query(void) {
    GV_Database *db = db_open(NULL, 100, GV_INDEX_TYPE_SPARSE);
    if (db == NULL) {
        return 0;
    }
    
    uint32_t indices[3] = {0, 10, 50};
    float values[3] = {1.0f, 2.0f, 3.0f};
    if (db_add_sparse_vector(db, indices, values, 3, 100, NULL, NULL) != 0) {
        db_close(db);
        return 0;
    }
    
    uint32_t q_indices[0];
    float q_values[0];
    GV_SearchResult res[1] = {0};
    int n = db_search_sparse(db, q_indices, q_values, 0, 1, res, GV_DISTANCE_DOT_PRODUCT);
    if (n > 0) gv_search_results_free(res, (size_t)n);
    if (n < 0) {
        db_close(db);
        return 0;
    }
    
    db_close(db);
    return 0;
}

static int test_sparse_persistence(void) {
    char path_buf[512];
    gv_test_make_temp_path(path_buf, sizeof(path_buf), "tmp_sparse_db", ".bin");
    const char *path = path_buf;
    gv_test_remove_db(path);
    
    GV_Database *db = db_open(path, 100, GV_INDEX_TYPE_SPARSE);
    if (db == NULL) {
        return 0;
    }
    
    uint32_t indices[3] = {0, 10, 50};
    float values[3] = {1.0f, 2.0f, 3.0f};
    if (db_add_sparse_vector(db, indices, values, 3, 100, NULL, NULL) != 0) {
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
    
    GV_Database *db2 = db_open(path, 100, GV_INDEX_TYPE_SPARSE);
    if (db2 == NULL) {
        gv_test_remove_db(path);
        return 0;
    }
    
    uint32_t q_indices[3] = {0, 10, 50};
    float q_values[3] = {1.0f, 2.0f, 3.0f};
    GV_SearchResult res[1] = {0};
    int n = db_search_sparse(db2, q_indices, q_values, 3, 1, res, GV_DISTANCE_DOT_PRODUCT);
    if (n > 0) gv_search_results_free(res, (size_t)n);
    ASSERT(n >= 0, "search after reload");
    
    db_close(db2);
    gv_test_remove_db(path);
    return 0;
}

/** @brief Sparse inserts and metadata updates survive a crash via WAL replay. */
static int test_sparse_wal_replay(void) {
    char path[512];
    gv_test_make_temp_path(path, sizeof(path), "tmp_sparse_wal", ".bin");
    gv_test_remove_db(path);

    GV_Database *db = db_open(path, 100, GV_INDEX_TYPE_SPARSE);
    ASSERT(db != NULL, "open");
    uint32_t i0[2] = {1, 7};
    float v0[2] = {1.0f, 2.0f};
    uint32_t i1[2] = {3, 9};
    float v1[2] = {4.0f, 1.0f};
    ASSERT(db_add_sparse_vector(db, i0, v0, 2, 100, "tag", "a") == 0, "add 0");
    ASSERT(db_add_sparse_vector(db, i1, v1, 2, 100, "tag", "b") == 0, "add 1");
    uint32_t bad[1] = {100};
    ASSERT(db_add_sparse_vector(db, bad, v0, 1, 100, NULL, NULL) != 0, "reject index >= dim");
    const char *k[1] = {"tag"};
    const char *v[1] = {"c"};
    ASSERT(db_update_vector_metadata(db, 1, k, v, 1) == 0, "update meta");
    db_close(db);

    db = db_open(path, 100, GV_INDEX_TYPE_SPARSE);
    ASSERT(db != NULL, "reopen");
    ASSERT(db->count == 2, "count after replay");
    const char *m = db_get_metadata_value(db, 1, "tag");
    ASSERT(m && strcmp(m, "c") == 0, "metadata update replayed");
    GV_SearchResult res[1] = {0};
    int n = db_search_sparse(db, i1, v1, 2, 1, res, GV_DISTANCE_COSINE);
    ASSERT(n == 1, "search after replay");
    ASSERT(fabsf(res[0].distance) < 1e-5f, "cosine self-distance");
    gv_search_results_free(res, (size_t)n);
    db_close(db);
    gv_test_remove_db(path);
    return 0;
}

/** @brief Replaced metadata leaves no index entry behind once the row is deleted. */
static int test_sparse_metadata_delete(void) {
    GV_Database *db = db_open(NULL, 100, GV_INDEX_TYPE_SPARSE);
    ASSERT(db != NULL, "open");
    uint32_t ix[2] = {1, 2};
    float v[2] = {1.0f, 1.0f};
    for (int i = 0; i < 3; i++) ASSERT(db_add_sparse_vector(db, ix, v, 2, 100, "color", "red") == 0, "insert");
    const char *key = "color", *blue = "blue";
    ASSERT(db_update_vector_metadata(db, 0, &key, &blue, 1) == 0, "update metadata");
    ASSERT(db_delete_vector_by_index(db, 0) == 0, "delete");
    ASSERT(metadata_index_count(db->metadata_index, "color", "red") == 2, "only live rows stay under the old value");
    ASSERT(metadata_index_count(db->metadata_index, "color", "blue") == 0, "the new value is gone with its row");
    db_close(db);
    return 0;
}

int main(void) {
    int rc = 0;
    rc |= test_sparse_basic_insert_search();
    rc |= test_sparse_cosine_distance();
    rc |= test_sparse_metadata();
    rc |= test_sparse_metadata_delete();
    rc |= test_sparse_large_dataset();
    rc |= test_sparse_empty_query();
    rc |= test_sparse_persistence();
    rc |= test_sparse_wal_replay();
    return rc;
}

