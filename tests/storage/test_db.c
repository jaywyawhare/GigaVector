#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <math.h>

#include "gigavector.h"
#include "core/scope.h"
#include "storage/db_index_ops.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg)         \
    do {                          \
        if (!(cond)) {            \
            fprintf(stderr, "FAIL: %s\n", msg); \
            return -1;            \
        }                         \
    } while (0)

static int test_open_close(void) {
    GV_Database *db = db_open(NULL, 3, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open failed");
    db_close(db);
    return 0;
}

static int test_add_and_search(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open failed");

    float v1[2] = {1.0f, 2.0f};
    ASSERT(db_add_vector(db, v1, 2) == 0, "add vector");

    GV_SearchResult res[1];
    float q[2] = {1.0f, 2.0f};
    int n = db_search(db, q, 1, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n == 1, "search count");
    ASSERT(res[0].distance == 0.0f, "distance zero");

    gv_search_results_free(res, (size_t)n);
    db_close(db);
    return 0;
}

static int test_save_load_and_wal(void) {
    char path_buf[512];
    gv_test_make_temp_path(path_buf, sizeof(path_buf), "tmp_db", ".bin");
    const char *path = path_buf;
    char wal_path[528];
    snprintf(wal_path, sizeof(wal_path), "%s.wal", path);
    gv_test_remove_db(path);

    GV_Database *db = db_open(path, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "open with path");
    ASSERT(db_set_wal(db, wal_path) == 0, "enable wal");

    float v[2] = {0.1f, 0.2f};
    ASSERT(db_add_vector_with_metadata(db, v, 2, "tag", "a") == 0, "add with metadata");
    ASSERT(db_save(db, NULL) == 0, "save");
    db_close(db);

    GV_Database *db2 = db_open(path, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(db2 != NULL, "reopen");
    float q[2] = {0.1f, 0.2f};
    GV_SearchResult res[1];
    int n = db_search(db2, q, 1, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n == 1, "search after reload");
    ASSERT(res[0].distance == 0.0f, "distance after reload");
    gv_search_results_free(res, (size_t)n);
    db_close(db2);

    gv_test_remove_db(path);
    return 0;
}

static int test_all_index_types(void) {
    GV_IndexType types[] = {GV_INDEX_TYPE_KDTREE, GV_INDEX_TYPE_HNSW, GV_INDEX_TYPE_IVFPQ};
    
    for (int t = 0; t < 3; t++) {
        GV_Database *db = db_open(NULL, 8, types[t]);
        if (db == NULL) {
            continue;
        }
        
        if (types[t] == GV_INDEX_TYPE_IVFPQ) {
            float train_data[256 * 8];
            for (int i = 0; i < 256; i++) {
                for (int j = 0; j < 8; j++) {
                    train_data[i * 8 + j] = (float)((i + j) % 10) / 10.0f;
                }
            }
            ASSERT(db_ivfpq_train(db, train_data, 256, 8) == 0, "train IVFPQ");
        }
        
        float v[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
        ASSERT(db_add_vector(db, v, 8) == 0, "add vector");
        
        float q[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
        GV_SearchResult res[1];
        int n = db_search(db, q, 1, res, GV_DISTANCE_EUCLIDEAN);
        ASSERT(n == 1, "search with index type");

        gv_search_results_free(res, (size_t)n);
        db_close(db);
    }
    return 0;
}

static int test_all_distance_metrics(void) {
    GV_Database *db = db_open(NULL, 3, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    
    float v[3] = {1.0f, 2.0f, 3.0f};
    ASSERT(db_add_vector(db, v, 3) == 0, "add vector");
    
    float q[3] = {1.0f, 2.0f, 3.0f};
    GV_SearchResult res[1];
    
    int n = db_search(db, q, 1, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n == 1, "euclidean search");
    gv_search_results_free(res, (size_t)n);

    n = db_search(db, q, 1, res, GV_DISTANCE_COSINE);
    ASSERT(n == 1, "cosine search");
    gv_search_results_free(res, (size_t)n);

    n = db_search(db, q, 1, res, GV_DISTANCE_DOT_PRODUCT);
    ASSERT(n == 1, "dot product search");
    gv_search_results_free(res, (size_t)n);

    n = db_search(db, q, 1, res, GV_DISTANCE_MANHATTAN);
    ASSERT(n == 1, "manhattan search");
    gv_search_results_free(res, (size_t)n);

    db_close(db);
    return 0;
}

static int test_rich_metadata(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    
    float v[2] = {1.0f, 2.0f};
    const char *keys[] = {"tag", "owner", "source"};
    const char *values[] = {"a", "b", "demo"};
    ASSERT(db_add_vector_with_rich_metadata(db, v, 2, keys, values, 3) == 0, "add with rich metadata");
    
    float q[2] = {1.0f, 2.0f};
    GV_SearchResult res[1];
    int n = db_search(db, q, 1, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n == 1, "search");
    ASSERT(res[0].vector != NULL, "result vector");
    ASSERT(res[0].vector->metadata != NULL, "result metadata");

    gv_search_results_free(res, (size_t)n);
    db_close(db);
    return 0;
}

static int test_filtered_search(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    
    float v1[2] = {0.0f, 1.0f};
    float v2[2] = {0.0f, 2.0f};
    float v3[2] = {0.0f, 3.0f};
    
    ASSERT(db_add_vector_with_metadata(db, v1, 2, "color", "red") == 0, "add red");
    ASSERT(db_add_vector_with_metadata(db, v2, 2, "color", "blue") == 0, "add blue");
    ASSERT(db_add_vector_with_metadata(db, v3, 2, "color", "red") == 0, "add red 2");
    
    float q[2] = {0.0f, 1.1f};
    GV_SearchResult res[2];
    int n = db_search_filtered(db, q, 2, res, GV_DISTANCE_EUCLIDEAN, "color", "red");
    ASSERT(n > 0, "filtered search");

    gv_search_results_free(res, (size_t)n);
    db_close(db);
    return 0;
}

static int test_range_search(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    
    float v1[2] = {0.0f, 0.0f};
    float v2[2] = {1.0f, 0.0f};
    float v3[2] = {2.0f, 0.0f};
    float v4[2] = {10.0f, 0.0f};
    
    ASSERT(db_add_vector(db, v1, 2) == 0, "add vector 1");
    ASSERT(db_add_vector(db, v2, 2) == 0, "add vector 2");
    ASSERT(db_add_vector(db, v3, 2) == 0, "add vector 3");
    ASSERT(db_add_vector(db, v4, 2) == 0, "add vector 4");
    
    float q[2] = {0.0f, 0.0f};
    GV_SearchResult res[10];
    int n = db_range_search(db, q, 2.5f, res, 10, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n >= 3, "range search");

    for (int i = 0; i < n; i++) {
        if (res[i].vector) vector_destroy((GV_Vector *)res[i].vector);
    }
    db_close(db);
    return 0;
}

static int test_batch_operations(void) {
    GV_Database *db = db_open(NULL, 3, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    
    float vectors[10 * 3];
    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 3; j++) {
            vectors[i * 3 + j] = (float)(i * 3 + j);
        }
    }
    
    ASSERT(db_add_vectors(db, vectors, 10, 3) == 0, "batch add vectors");
    
    float queries[3 * 3];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            queries[i * 3 + j] = (float)(i * 3 + j);
        }
    }
    
    GV_SearchResult results[3 * 2];
    int n = db_search_batch(db, queries, 3, 2, results, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n == 6, "batch search");

    gv_search_results_free(results, (size_t)n);
    db_close(db);
    return 0;
}

static int test_delete_vector(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    
    float v1[2] = {1.0f, 2.0f};
    float v2[2] = {3.0f, 4.0f};
    float v3[2] = {5.0f, 6.0f};
    
    ASSERT(db_add_vector(db, v1, 2) == 0, "add vector 1");
    ASSERT(db_add_vector(db, v2, 2) == 0, "add vector 2");
    ASSERT(db_add_vector(db, v3, 2) == 0, "add vector 3");
    
    int delete_result = db_delete_vector_by_index(db, 1);
    if (delete_result != 0) {
        db_close(db);
        return 0;
    }
    
    float q[2] = {3.0f, 4.0f};
    GV_SearchResult res[3];
    int n = db_search(db, q, 3, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n >= 0, "search after delete");

    if (n > 0) gv_search_results_free(res, (size_t)n);
    db_close(db);
    return 0;
}

static int test_update_vector(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    
    float v[2] = {1.0f, 2.0f};
    ASSERT(db_add_vector(db, v, 2) == 0, "add vector");
    
    float new_v[2] = {10.0f, 20.0f};
    int update_result = db_update_vector(db, 0, new_v, 2);
    if (update_result != 0) {
        db_close(db);
        return 0;
    }
    
    float q[2] = {10.0f, 20.0f};
    GV_SearchResult res[1];
    int n = db_search(db, q, 1, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n >= 0, "search updated vector");

    if (n > 0) gv_search_results_free(res, (size_t)n);
    db_close(db);
    return 0;
}

static int test_update_metadata(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    
    float v[2] = {1.0f, 2.0f};
    ASSERT(db_add_vector_with_metadata(db, v, 2, "tag", "old") == 0, "add with metadata");
    
    const char *keys[] = {"tag", "owner"};
    const char *values[] = {"new", "user"};
    int update_result = db_update_vector_metadata(db, 0, keys, values, 2);
    db_close(db);
    if (update_result != 0) {
        return 0;
    }
    
    return 0;
}

static int test_stats(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    
    float v[2] = {1.0f, 2.0f};
    ASSERT(db_add_vector(db, v, 2) == 0, "add vector");
    
    GV_DBStats stats;
    db_get_stats(db, &stats);
    ASSERT(stats.total_inserts >= 1, "stats total inserts");
    
    float q[2] = {1.0f, 2.0f};
    GV_SearchResult res[1];
    int sn = db_search(db, q, 1, res, GV_DISTANCE_EUCLIDEAN);
    if (sn > 0) gv_search_results_free(res, (size_t)sn);

    db_get_stats(db, &stats);
    ASSERT(stats.total_queries >= 1, "stats total queries");
    
    db_close(db);
    return 0;
}

static int test_error_handling(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    
    float v[3] = {1.0f, 2.0f, 3.0f};
    ASSERT(db_add_vector(db, v, 3) < 0, "wrong dimension should fail");
    
    float v2[2] = {1.0f, 2.0f};
    ASSERT(db_add_vector(NULL, v2, 2) < 0, "NULL db should fail");
    
    ASSERT(db_search(NULL, v2, 1, NULL, GV_DISTANCE_EUCLIDEAN) < 0, "NULL db search should fail");
    
    ASSERT(db_delete_vector_by_index(db, 999) < 0, "delete non-existent index should fail");
    
    db_close(db);
    return 0;
}

static int test_wal_operations(void) {
    char path_buf[512];
    gv_test_make_temp_path(path_buf, sizeof(path_buf), "tmp_wal_test", ".bin");
    const char *path = path_buf;
    char wal_path[528];
    snprintf(wal_path, sizeof(wal_path), "%s.wal", path);
    gv_test_remove_db(path);
    
    GV_Database *db = db_open(path, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    
    ASSERT(db_set_wal(db, wal_path) == 0, "set WAL");
    
    float v[2] = {1.0f, 2.0f};
    ASSERT(db_add_vector_with_metadata(db, v, 2, "tag", "test") == 0, "add with metadata");
    
    db_disable_wal(db);
    
    db_close(db);
    
    gv_test_remove_db(path);
    return 0;
}

static int test_exact_search_threshold(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");
    
    db_set_exact_search_threshold(db, 10);
    db_set_force_exact_search(db, 1);
    
    float v[2] = {1.0f, 2.0f};
    ASSERT(db_add_vector(db, v, 2) == 0, "add vector");
    
    float q[2] = {1.0f, 2.0f};
    GV_SearchResult res[1];
    int n = db_search(db, q, 1, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n == 1, "search with exact threshold");

    gv_search_results_free(res, (size_t)n);
    db_close(db);
    return 0;
}

enum { MT_DIM = 64, MT_N = 5000, MT_Q = 20, MT_K = 10 };
enum { MT_SAME, MT_ZEROS, MT_MIXED };

static int mt_cmp(const void *a, const void *b) {
    const GV_SearchResult *x = a, *y = b;
    return x->distance != y->distance ? (x->distance > y->distance) - (x->distance < y->distance) : (x->id > y->id) - (x->id < y->id);
}

/** @brief Fill @p rows with clustered vectors of one length, with a few zero rows, or of five lengths. */
static void mt_rows(float *rows, int kind) {
    srand(5);
    for (size_t i = 0; i < MT_N + MT_Q; i++) {
        float *v = rows + i * MT_DIM, len2 = 0.0f;
        for (size_t j = 0; j < MT_DIM; j++) {
            v[j] = sinf((float)((i % 25 + 1) * (j + 3))) + 0.9f * ((float)rand() / (float)RAND_MAX - 0.5f);
            len2 += v[j] * v[j];
        }
        float scale = 3.0f / sqrtf(len2);
        if (kind == MT_MIXED) scale *= (float)(1 + i % 5);
        if (kind == MT_ZEROS && i % 1500 == 7 && i < MT_N) scale = 0.0f;
        for (size_t j = 0; j < MT_DIM; j++) v[j] *= scale;
    }
}

/** @brief Search @p db by @p metric and by radius, check every distance and the recall, and report whether codes were used. */
static int mt_check(const GV_Database *db, const float *rows, GV_DistanceType metric, int *coded) {
    static GV_SearchResult all[MT_N];
    size_t hits = 0;
    (void)gv_search_work_take();
    for (size_t q = 0; q < MT_Q; q++) {
        const float *query = rows + (MT_N + q) * MT_DIM;
        for (size_t i = 0; i < MT_N; i++) {
            all[i].id = i;
            all[i].distance = gv_distance_raw(query, rows + i * MT_DIM, MT_DIM, metric);
        }
        qsort(all, MT_N, sizeof(all[0]), mt_cmp);
        GV_SearchResult r[2 * MT_K];
        GV_SearchOverride prev = gv_search_override_set((GV_SearchOverride){.ef_search = 100});
        int n = db_search_ids(db, query, MT_K, r, metric);
        float radius = all[MT_K / 2].distance;
        int near_n = db_range_search_ids(db, query, radius, r + MT_K, MT_K, metric);
        gv_search_override_restore(prev);
        ASSERT(n == MT_K && near_n > 0, "metric: result count");
        for (int i = 0; i < n; i++) {
            float want = gv_distance_raw(query, rows + r[i].id * MT_DIM, MT_DIM, metric);
            ASSERT(fabsf(r[i].distance - want) <= 1e-4f * (1.0f + fabsf(want)), "metric: reported distance is exact");
            ASSERT(i == 0 || mt_cmp(&r[i - 1], &r[i]) < 0, "metric: results in order");
            for (int j = 0; j < MT_K; j++) hits += r[i].id == all[j].id;
        }
        for (int i = 0; i < near_n; i++) ASSERT(r[MT_K + i].distance <= radius, "metric: radius holds");
    }
    *coded = gv_search_work_take().coded > 0;
    if ((double)hits < 0.9 * MT_K * MT_Q) fprintf(stderr, "metric %d: %zu hits\n", (int)metric, hits);
    ASSERT((double)hits >= 0.9 * MT_K * MT_Q, "metric: recall");
    return 0;
}

/** @brief Every search metric on an index built for every metric, before and after a reopen and a row of another length. */
static int test_build_metric(void) {
    static const GV_DistanceType M[] = {GV_DISTANCE_EUCLIDEAN, GV_DISTANCE_COSINE, GV_DISTANCE_DOT_PRODUCT};
    float *rows = malloc(sizeof(float) * (MT_N + MT_Q) * MT_DIM);
    ASSERT(rows != NULL, "metric: alloc");
    ASSERT(db_open_with_metric(NULL, 4, GV_INDEX_TYPE_HNSW, (GV_DistanceType)17) == NULL, "metric: unknown one refused");
    for (int kind = MT_SAME; kind <= MT_MIXED; kind++) {
        mt_rows(rows, kind);
        for (int b = 0; b < 3; b++) {
            char path[256];
            ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_metric", ".db") == 0, "metric: path");
            GV_Database *db = db_open_with_metric(path, MT_DIM, GV_INDEX_TYPE_HNSW, M[b]);
            ASSERT(db != NULL && db_add_vectors(db, rows, MT_N, MT_DIM) == 0 && db_wait_indexed(db) == 0, "metric: build");
            for (int opened = 0; opened < 2; opened++) {
                GV_HNSWConfig cfg;
                ASSERT(gv_hnsw_get_config(db->hnsw_index, &cfg) == 0 && cfg.distance_type == M[b], "metric: index keeps it");
                for (int m = 0; m < 3; m++) {
                    int coded, want = kind == MT_SAME || (M[m] == M[b] && M[b] != GV_DISTANCE_DOT_PRODUCT) ||
                                      (kind == MT_ZEROS && M[m] != GV_DISTANCE_EUCLIDEAN);
                    if (kind == MT_MIXED && b != m) continue;
                    ASSERT(mt_check(db, rows, M[m], &coded) == 0, "metric: search");
                    if (coded != want) fprintf(stderr, "kind %d build %d search %d reopened %d\n", kind, b, m, opened);
                    ASSERT(coded == want, "metric: 8-bit walk used exactly when it ranks alike");
                }
                if (opened) break;
                ASSERT(db_wal_checkpoint(db) == 0, "metric: save");
                db_close(db);
                db = db_open(path, MT_DIM, GV_INDEX_TYPE_HNSW);
                ASSERT(db != NULL, "metric: reopen");
            }
            if (kind == MT_SAME) {
                float keep[MT_DIM];
                memcpy(keep, rows + 9 * MT_DIM, sizeof(keep));
                for (size_t j = 0; j < MT_DIM; j++) rows[9 * MT_DIM + j] *= 4.0f;
                ASSERT(db_update_vector(db, 9, rows + 9 * MT_DIM, MT_DIM) == 0, "metric: update");
                int coded;
                int other = (b + 1) % 3;
                ASSERT(mt_check(db, rows, M[other], &coded) == 0 && !coded, "metric: another length ends the shortcut");
                memcpy(rows + 9 * MT_DIM, keep, sizeof(keep));
            }
            db_close(db);
            gv_test_remove_db(path);
        }
    }
    free(rows);
    return 0;
}

int main(void) {
    int rc = 0;
    rc |= test_build_metric();
    rc |= test_open_close();
    rc |= test_add_and_search();
    rc |= test_save_load_and_wal();
    rc |= test_all_index_types();
    rc |= test_all_distance_metrics();
    rc |= test_rich_metadata();
    rc |= test_filtered_search();
    rc |= test_range_search();
    rc |= test_batch_operations();
    rc |= test_delete_vector();
    rc |= test_update_vector();
    rc |= test_update_metadata();
    rc |= test_stats();
    rc |= test_error_handling();
    rc |= test_wal_operations();
    rc |= test_exact_search_threshold();
    return rc;
}

