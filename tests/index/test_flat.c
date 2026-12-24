#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <pthread.h>

#include "gigavector.h"
#include "core/heap.h"
#include "storage/db_index_ops.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg)         \
    do {                          \
        if (!(cond)) {            \
            fprintf(stderr, "FAIL: %s\n", msg); \
            return -1;            \
        }                         \
    } while (0)

static int test_flat_create_destroy(void) {
    GV_SoAStorage *storage = soa_storage_create(4, 0);
    ASSERT(storage != NULL, "soa storage creation");

    void *index = flat_create(4, NULL, storage);
    ASSERT(index != NULL, "flat index creation");

    flat_destroy(index);
    soa_storage_destroy(storage);
    return 0;
}

static int test_flat_insert_search(void) {
    GV_SoAStorage *storage = soa_storage_create(4, 0);
    ASSERT(storage != NULL, "soa storage creation");

    void *index = flat_create(4, NULL, storage);
    ASSERT(index != NULL, "flat index creation");

    float vectors[5][4] = {
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 1.0f},
        {1.0f, 1.0f, 1.0f, 1.0f}
    };

    for (int i = 0; i < 5; i++) {
        GV_Vector *v = vector_create_from_data(4, vectors[i]);
        ASSERT(v != NULL, "vector creation");
        ASSERT(flat_insert(index, v) == 0, "flat insert");
    }

    ASSERT(flat_count(index) == 5, "flat count after insert");

    float query[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    GV_Vector *qv = vector_create_from_data(4, query);
    ASSERT(qv != NULL, "query vector creation");

    GV_SearchResult results[3];
    int n = flat_search(index, qv, 3, results, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(n > 0, "flat search returned results");
    ASSERT(flat_search(index, qv, 0, results, GV_DISTANCE_EUCLIDEAN, NULL, NULL) == 0,
           "k=0 returns no results");
    ASSERT(flat_search(index, NULL, 3, results, GV_DISTANCE_EUCLIDEAN, NULL, NULL) == -1,
           "NULL query rejected");

    for (int i = 1; i < n; i++) {
        ASSERT(results[i].distance >= results[i - 1].distance,
               "results sorted by distance");
    }

    gv_search_results_free(results, (size_t)n);
    vector_destroy(qv);
    flat_destroy(index);
    soa_storage_destroy(storage);
    return 0;
}

static int test_flat_exact_results(void) {
    GV_SoAStorage *storage = soa_storage_create(4, 0);
    ASSERT(storage != NULL, "soa storage creation");

    void *index = flat_create(4, NULL, storage);
    ASSERT(index != NULL, "flat index creation");

    float v1[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float v2[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    float v3[4] = {9.0f, 10.0f, 11.0f, 12.0f};

    GV_Vector *vec1 = vector_create_from_data(4, v1);
    GV_Vector *vec2 = vector_create_from_data(4, v2);
    GV_Vector *vec3 = vector_create_from_data(4, v3);
    ASSERT(vec1 != NULL && vec2 != NULL && vec3 != NULL, "vector creation");

    ASSERT(flat_insert(index, vec1) == 0, "insert vec1");
    ASSERT(flat_insert(index, vec2) == 0, "insert vec2");
    ASSERT(flat_insert(index, vec3) == 0, "insert vec3");

    GV_Vector *qv = vector_create_from_data(4, v1);
    ASSERT(qv != NULL, "query vector creation");

    GV_SearchResult results[3];
    int n = flat_search(index, qv, 3, results, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(n > 0, "flat search returned results");

    ASSERT(results[0].distance < 1e-5f, "exact match has near-zero distance");

    gv_search_results_free(results, (size_t)n);
    vector_destroy(qv);
    flat_destroy(index);
    soa_storage_destroy(storage);
    return 0;
}

static int test_flat_range_search(void) {
    GV_SoAStorage *storage = soa_storage_create(4, 0);
    ASSERT(storage != NULL, "soa storage creation");

    void *index = flat_create(4, NULL, storage);
    ASSERT(index != NULL, "flat index creation");

    float v1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float v2[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float v3[4] = {2.0f, 0.0f, 0.0f, 0.0f};
    float v4[4] = {10.0f, 0.0f, 0.0f, 0.0f};

    GV_Vector *vec1 = vector_create_from_data(4, v1);
    GV_Vector *vec2 = vector_create_from_data(4, v2);
    GV_Vector *vec3 = vector_create_from_data(4, v3);
    GV_Vector *vec4 = vector_create_from_data(4, v4);
    ASSERT(vec1 && vec2 && vec3 && vec4, "vector creation");

    ASSERT(flat_insert(index, vec1) == 0, "insert vec1");
    ASSERT(flat_insert(index, vec2) == 0, "insert vec2");
    ASSERT(flat_insert(index, vec3) == 0, "insert vec3");
    ASSERT(flat_insert(index, vec4) == 0, "insert vec4");

    float query[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    GV_Vector *qv = vector_create_from_data(4, query);
    ASSERT(qv != NULL, "query vector creation");

    GV_SearchResult results[10];
    int n = flat_range_search(index, qv, 2.5f, results, 10, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(n >= 0, "range search did not fail");

    for (int i = 0; i < n; i++) {
        ASSERT(results[i].distance <= 2.5f, "result within radius");
    }

    gv_search_results_free(results, (size_t)n);
    vector_destroy(qv);
    flat_destroy(index);
    soa_storage_destroy(storage);
    return 0;
}

static int test_flat_delete(void) {
    GV_SoAStorage *storage = soa_storage_create(4, 0);
    ASSERT(storage != NULL, "soa storage creation");

    void *index = flat_create(4, NULL, storage);
    ASSERT(index != NULL, "flat index creation");

    float v1[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float v2[4] = {0.0f, 1.0f, 0.0f, 0.0f};
    float v3[4] = {0.0f, 0.0f, 1.0f, 0.0f};

    GV_Vector *vec1 = vector_create_from_data(4, v1);
    GV_Vector *vec2 = vector_create_from_data(4, v2);
    GV_Vector *vec3 = vector_create_from_data(4, v3);
    ASSERT(vec1 && vec2 && vec3, "vector creation");

    ASSERT(flat_insert(index, vec1) == 0, "insert vec1");
    ASSERT(flat_insert(index, vec2) == 0, "insert vec2");
    ASSERT(flat_insert(index, vec3) == 0, "insert vec3");

    size_t count_before = flat_count(index);
    ASSERT(count_before == 3, "count before delete");

    ASSERT(flat_delete(index, 1) == 0, "delete vector at index 1");

    GV_Vector *qv = vector_create_from_data(4, v2);
    ASSERT(qv != NULL, "query vector creation");

    GV_SearchResult results[3];
    int n = flat_search(index, qv, 3, results, GV_DISTANCE_EUCLIDEAN, NULL, NULL);

    int found_deleted = 0;
    for (int i = 0; i < n; i++) {
        if (results[i].distance < 1e-5f) {
            found_deleted = 1;
        }
    }
    ASSERT(!found_deleted, "deleted vector not returned in search");

    gv_search_results_free(results, (size_t)n);
    vector_destroy(qv);
    flat_destroy(index);
    soa_storage_destroy(storage);
    return 0;
}

static int test_flat_update(void) {
    GV_SoAStorage *storage = soa_storage_create(4, 0);
    ASSERT(storage != NULL, "soa storage creation");

    void *index = flat_create(4, NULL, storage);
    ASSERT(index != NULL, "flat index creation");

    float v1[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float v2[4] = {0.0f, 1.0f, 0.0f, 0.0f};

    GV_Vector *vec1 = vector_create_from_data(4, v1);
    GV_Vector *vec2 = vector_create_from_data(4, v2);
    ASSERT(vec1 && vec2, "vector creation");

    ASSERT(flat_insert(index, vec1) == 0, "insert vec1");
    ASSERT(flat_insert(index, vec2) == 0, "insert vec2");

    GV_Vector *qv = vector_create_from_data(4, v1);
    ASSERT(qv != NULL, "query vector creation");

    GV_SearchResult results[2];
    int n = flat_search(index, qv, 1, results, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(n == 1, "search found 1 result");
    float dist_before = results[0].distance;
    gv_search_results_free(results, (size_t)n);
    ASSERT(dist_before < 1e-5f, "exact match before update");

    float new_data[4] = {100.0f, 100.0f, 100.0f, 100.0f};
    ASSERT(flat_update(index, 0, new_data, 4) == 0, "update vector 0");

    n = flat_search(index, qv, 1, results, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(n == 1, "search found 1 result after update");
    float dist_after = results[0].distance;
    gv_search_results_free(results, (size_t)n);
    ASSERT(dist_after > 1e-5f, "updated vector no longer matches original query");

    vector_destroy(qv);
    flat_destroy(index);
    soa_storage_destroy(storage);
    return 0;
}

static int test_flat_save_load(void) {
    char path_buf[512];
    gv_test_make_temp_path(path_buf, sizeof(path_buf), "test_flat_save", ".db");
    const char *path = path_buf;
    gv_test_remove_db(path);

    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "db open with flat index");

    float v1[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float v2[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    float v3[4] = {9.0f, 10.0f, 11.0f, 12.0f};

    ASSERT(db_add_vector(db, v1, 4) == 0, "add vector 1");
    ASSERT(db_add_vector(db, v2, 4) == 0, "add vector 2");
    ASSERT(db_add_vector(db, v3, 4) == 0, "add vector 3");

    ASSERT(db_save(db, path) == 0, "save database to file");
    db_close(db);

    GV_Database *db2 = db_open(path, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db2 != NULL, "reopen database from file");

    float query[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    GV_SearchResult results[3];
    int n = db_search(db2, query, 3, results, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n > 0, "search returned results after reload");
    ASSERT(results[0].distance < 1e-5f, "exact match found after reload");

    gv_search_results_free(results, (size_t)n);
    db_close(db2);
    gv_test_remove_db(path);
    return 0;
}

static int test_flat_metadata_filter(void) {
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "db open with flat index");

    float v1[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float v2[4] = {0.0f, 1.0f, 0.0f, 0.0f};
    float v3[4] = {0.0f, 0.0f, 1.0f, 0.0f};
    float v4[4] = {0.0f, 0.0f, 0.0f, 1.0f};

    ASSERT(db_add_vector_with_metadata(db, v1, 4, "category", "A") == 0, "add vector with category A");
    ASSERT(db_add_vector_with_metadata(db, v2, 4, "category", "B") == 0, "add vector with category B");
    ASSERT(db_add_vector_with_metadata(db, v3, 4, "category", "A") == 0, "add vector with category A");
    ASSERT(db_add_vector_with_metadata(db, v4, 4, "category", "B") == 0, "add vector with category B");

    float query[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    GV_SearchResult results[4];
    int n = db_search_filtered(db, query, 4, results, GV_DISTANCE_EUCLIDEAN, "category", "A");
    ASSERT(n > 0, "filtered search returned results");

    ASSERT(n <= 2, "filtered search returned at most 2 category-A results");

    gv_search_results_free(results, (size_t)n);
    db_close(db);
    return 0;
}

static int test_flat_dot_product_negative(void) {
    void *index = flat_create(4, NULL, NULL);
    ASSERT(index != NULL, "flat index creation");
    float rows[3][4] = {{2, 0, 0, 0}, {1, 0, 0, 0}, {-1, 0, 0, 0}};
    for (int i = 0; i < 3; i++) {
        GV_Vector *v = vector_create_from_data(4, rows[i]);
        ASSERT(v && flat_insert(index, v) == 0, "insert");
    }
    float q[4] = {1, 0, 0, 0};
    GV_Vector *qv = vector_create_from_data(4, q);
    GV_SearchResult res[3];
    memset(res, 0, sizeof(res));
    int n = flat_search(index, qv, 3, res, GV_DISTANCE_DOT_PRODUCT, NULL, NULL);
    ASSERT(n == 3, "dot product keeps negative-distance hits");
    ASSERT(res[0].id == 0 && fabsf(res[0].distance + 2.0f) < 1e-5f, "best hit is -2");
    ASSERT(res[1].distance < 0.0f, "second hit negative");
    gv_search_results_free(res, (size_t)n);

    memset(res, 0, sizeof(res));
    n = flat_range_search(index, qv, -0.5f, res, 3, GV_DISTANCE_DOT_PRODUCT, NULL, NULL);
    ASSERT(n == 2, "negative radius accepted for dot product");
    gv_search_results_free(res, (size_t)n);
    ASSERT(flat_range_search(index, qv, -0.5f, res, 3, GV_DISTANCE_EUCLIDEAN, NULL, NULL) == -1,
           "negative radius rejected for euclidean");
    vector_destroy(qv);
    flat_destroy(index);
    return 0;
}

typedef struct { float dist; size_t idx; } SerialItem;
GV_HEAP_DEFINE(serial_heap, SerialItem)

/** @brief The one-thread scan written out: rows in fours, the rest one by one. */
static size_t serial_scan(const GV_SoAStorage *st, const GV_Vector *q, size_t k, const float *radius, int simd,
                          GV_DistanceType type, const char *key, const char *value, SerialItem *heap) {
    size_t n = 0, bi = 0, ids[4];
    const float *rows[4];
    for (size_t i = 0; i < st->count; i++) {
        if (soa_storage_is_deleted(st, i) == 1) continue;
        if (key && !metadata_match(soa_storage_get_metadata(st, i), key, value)) continue;
        ids[bi] = i;
        rows[bi++] = soa_storage_get_data(st, i);
        if (simd && !radius && bi < 4) continue;
        float d[4];
        if (bi == 4) {
            gv_distance_batch4(q->data, rows[0], rows[1], rows[2], rows[3], q->dimension, type, &d[0], &d[1], &d[2], &d[3]);
        } else {
            GV_Vector v = { .dimension = q->dimension, .data = (float *)rows[0] };
            d[0] = simd ? distance(q, &v, type) : distance_scalar(q, &v, type);
        }
        for (size_t j = 0; j < bi; j++) {
            if (!radius || d[j] <= *radius) serial_heap_push(heap, &n, k, (SerialItem){ d[j], ids[j] });
        }
        bi = 0;
    }
    for (size_t j = 0; j < bi; j++) {
        GV_Vector v = { .dimension = q->dimension, .data = (float *)rows[j] };
        serial_heap_push(heap, &n, k, (SerialItem){ distance(q, &v, type), ids[j] });
    }
    for (size_t left = n; left > 1;) {
        SerialItem top = heap[0];
        heap[0] = heap[--left];
        serial_heap_sift_down(heap, left, 0);
        heap[left] = top;
    }
    return n;
}

typedef struct {
    void *index;
    const GV_SoAStorage *storage;
    int simd;
    int failed;
} ParallelCase;

/** @brief Compare one search with the serial scan, bit for bit; 0 when equal. */
static int parallel_check(const ParallelCase *c, const GV_Vector *q, size_t k, const float *radius,
                          GV_DistanceType type, const char *key) {
    GV_SearchResult *res = (GV_SearchResult *)calloc(k, sizeof(*res));
    SerialItem *want = (SerialItem *)malloc(k * sizeof(*want));
    int bad = !res || !want;
    if (!bad) {
        size_t n = serial_scan(c->storage, q, k, radius, c->simd, type, key, "a", want);
        int got = radius ? flat_range_search(c->index, q, *radius, res, k, type, key, "a")
                         : flat_search_scored(c->index, q, k, res, type, key, "a");
        bad = got < 0 || (size_t)got != n;
        for (size_t i = 0; !bad && i < n; i++) {
            bad = res[i].id != want[i].idx || memcmp(&res[i].distance, &want[i].dist, sizeof(float)) != 0;
        }
        if (got > 0) gv_search_results_free(res, (size_t)got);
    }
    free(res);
    free(want);
    return bad;
}

/** @brief Pool task and thread body: a few searches that must match the serial scan. */
static void parallel_task(void *ctx, size_t t) {
    ParallelCase *c = (ParallelCase *)ctx;
    float data[37];
    for (size_t d = 0; d < 37; d++) data[d] = (float)((t * 7 + d) % 3);
    GV_Vector q = { .dimension = 37, .data = data };
    for (int i = 0; i < 3; i++) {
        if (parallel_check(c, &q, 10, NULL, GV_DISTANCE_EUCLIDEAN, NULL)) __atomic_store_n(&c->failed, 1, __ATOMIC_RELAXED);
    }
}

static void *parallel_thread(void *arg) {
    parallel_task(arg, 1);
    return NULL;
}

/** @brief A scan split over cores returns what one core would: ties, filter, deleted rows, any metric. */
static int test_flat_parallel_same_results(void) {
    enum { DIM = 37, ROWS = 60013 };
    static const GV_DistanceType types[] = { GV_DISTANCE_EUCLIDEAN, GV_DISTANCE_COSINE, GV_DISTANCE_DOT_PRODUCT,
                                             GV_DISTANCE_MANHATTAN };
    GV_SoAStorage *st = soa_storage_create(DIM, 0);
    GV_FlatConfig scalar = { .use_simd = 0 };
    void *simd = flat_create(DIM, NULL, st), *plain = flat_create(DIM, &scalar, st);
    ASSERT(st && simd && plain, "create");
    uint32_t seed = 7;
    float row[DIM];
    for (size_t i = 0; i < ROWS; i++) {
        for (size_t d = 0; d < DIM; d++) {
            seed = seed * 1664525u + 1013904223u;
            row[d] = i % 2 ? (float)((seed >> 24) % 2) : (float)(seed >> 16) / 65536.0f;
            if (i + 8 >= ROWS) row[d] *= 0.01f;
        }
        GV_Vector *v = vector_create_from_data(DIM, row);
        ASSERT(v && vector_set_metadata(v, "tag", i % 3 ? "a" : "b") == 0 && flat_insert(simd, v) == 0, "insert");
    }
    ParallelCase cases[] = { { simd, st, 1, 0 }, { plain, st, 0, 0 } };
    float zero[DIM] = { 0 }, ones[DIM];
    for (size_t d = 0; d < DIM; d++) ones[d] = 1.0f;
    const float *queries[] = { zero, ones, row };
    size_t ks[] = { 1, 10, 200, ROWS };
    for (size_t gone = 0; gone < 2; gone++) {
        if (gone > 0) ASSERT(flat_delete(simd, ROWS - 1 - gone * 2) == 0 && flat_delete(simd, gone * 977) == 0, "delete");
        for (size_t c = 0; c < 2; c++) {
            for (size_t i = 0; i < 3 * 4 * 4; i++) {
                GV_Vector q = { .dimension = DIM, .data = (float *)queries[i % 3] };
                GV_DistanceType type = types[i / 3 % 4];
                size_t k = ks[i / 12];
                if (k == ROWS && (c == 1 || gone > 0)) continue;
                float radius = type == GV_DISTANCE_COSINE ? 0.3f : type == GV_DISTANCE_DOT_PRODUCT ? -8.0f : 4.0f;
                ASSERT(parallel_check(&cases[c], &q, k, NULL, type, NULL) == 0, "k-NN as serial");
                ASSERT(parallel_check(&cases[c], &q, k, NULL, type, "tag") == 0, "filtered k-NN as serial");
                ASSERT(parallel_check(&cases[c], &q, k, &radius, type, "tag") == 0, "range as serial");
            }
        }
    }
    for (size_t i = 0; i < 40; i++) {
        for (size_t d = 0; d < DIM; d++) row[d] = (float)((i * 31 + d * 17) % 101) * 0.0001f;
        GV_Vector q = { .dimension = DIM, .data = row };
        ASSERT(parallel_check(&cases[0], &q, 10, NULL, GV_DISTANCE_EUCLIDEAN, NULL) == 0, "last rows as serial");
    }
    gv_search_pool_run(16, parallel_task, &cases[0]);
    pthread_t th[4];
    for (int i = 0; i < 4; i++) ASSERT(pthread_create(&th[i], NULL, parallel_thread, &cases[0]) == 0, "thread");
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    ASSERT(cases[0].failed == 0, "searches inside the pool and side by side");
    flat_destroy(plain);
    flat_destroy(simd);
    soa_storage_destroy(st);
    return 0;
}

int main(void) {
    int rc = 0;
    rc |= test_flat_dot_product_negative();
    rc |= test_flat_create_destroy();
    rc |= test_flat_insert_search();
    rc |= test_flat_exact_results();
    rc |= test_flat_range_search();
    rc |= test_flat_delete();
    rc |= test_flat_update();
    rc |= test_flat_save_load();
    rc |= test_flat_metadata_filter();
    rc |= test_flat_parallel_same_results();
    return rc;
}
