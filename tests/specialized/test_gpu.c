#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include "specialized/gpu.h"
#include "storage/database.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static int test_gpu_available(void) {
    int avail = gpu_available();
    ASSERT(avail == 0 || avail == 1, "gpu_available should return 0 or 1");
    return 0;
}

static int test_gpu_device_count(void) {
    int count = gpu_device_count();
    ASSERT(count >= 0, "gpu_device_count should return >= 0");

    if (!gpu_available()) {
        ASSERT(count == 0, "device_count should be 0 when GPU not available");
    }
    return 0;
}

static int test_gpu_config_init(void) {
    GV_GPUConfig config;
    memset(&config, 0xFF, sizeof(config));
    gpu_config_init(&config);

    ASSERT(config.device_id == -1, "default device_id should be -1 (auto)");
    ASSERT(config.max_vectors_per_batch > 0, "default max_vectors_per_batch should be positive");
    ASSERT(config.max_query_batch_size > 0, "default max_query_batch_size should be positive");
    ASSERT(config.enable_tensor_cores == 1, "default enable_tensor_cores should be 1");
    ASSERT(config.enable_async_transfers == 1, "default enable_async_transfers should be 1");
    ASSERT(config.stream_count > 0, "default stream_count should be positive");
    ASSERT(config.memory.initial_size > 0, "default initial memory pool size should be positive");
    ASSERT(config.memory.max_size >= config.memory.initial_size,
           "max memory should be >= initial memory");
    ASSERT(config.memory.allow_growth == 1, "default allow_growth should be 1");
    return 0;
}

static int test_gpu_config_init_twice(void) {
    GV_GPUConfig c1, c2;
    memset(&c1, 0xAA, sizeof(c1));
    memset(&c2, 0x55, sizeof(c2));
    gpu_config_init(&c1);
    gpu_config_init(&c2);
    ASSERT(c1.device_id == c2.device_id, "device_id should match");
    ASSERT(c1.max_vectors_per_batch == c2.max_vectors_per_batch, "max_vectors_per_batch should match");
    ASSERT(c1.max_query_batch_size == c2.max_query_batch_size, "max_query_batch_size should match");
    ASSERT(c1.enable_tensor_cores == c2.enable_tensor_cores, "enable_tensor_cores should match");
    ASSERT(c1.stream_count == c2.stream_count, "stream_count should match");
    ASSERT(c1.memory.initial_size == c2.memory.initial_size, "memory.initial_size should match");
    ASSERT(c1.memory.max_size == c2.memory.max_size, "memory.max_size should match");
    return 0;
}

static int test_gpu_create_no_gpu(void) {
    /* gpu_create provides a CPU fallback, so it may return a valid context even with no GPU */
    GV_GPUConfig config;
    gpu_config_init(&config);
    GV_GPUContext *ctx = gpu_create(&config);
    /* Context may be non-NULL (CPU fallback) or NULL (allocation failure) */
    if (ctx) {
        gpu_destroy(ctx);
    }

    ctx = gpu_create(NULL);
    if (ctx) {
        gpu_destroy(ctx);
    }
    return 0;
}

static int test_gpu_destroy_null(void) {
    gpu_destroy(NULL);
    return 0;
}

static int test_gpu_get_error_null(void) {
    const char *err = gpu_get_error(NULL);
    (void)err; /* Just ensure no crash */
    return 0;
}

static int test_gpu_get_device_info_invalid(void) {
    GV_GPUDeviceInfo info;
    memset(&info, 0, sizeof(info));

    int rc = gpu_get_device_info(0, NULL);
    ASSERT(rc == -1, "get_device_info with NULL info should return -1");

    /* Without CUDA, get_device_info returns CPU fallback info (rc=0) for any device_id; with CUDA, invalid IDs return -1 */
    rc = gpu_get_device_info(-1, &info);
    if (gpu_available()) {
        ASSERT(rc == -1, "get_device_info with device_id=-1 should return -1 with GPU");
    } else {
        ASSERT(rc == 0, "get_device_info with fallback should return 0");
        ASSERT(strlen(info.name) > 0, "fallback device info should have a name");
    }

    memset(&info, 0, sizeof(info));
    rc = gpu_get_device_info(9999, &info);
    if (gpu_available()) {
        ASSERT(rc == -1, "get_device_info with device_id=9999 should return -1 with GPU");
    } else {
        ASSERT(rc == 0, "get_device_info fallback for any device_id returns 0");
    }
    return 0;
}

static int test_gpu_synchronize_null(void) {
    int rc = gpu_synchronize(NULL);
    ASSERT(rc == -1, "gpu_synchronize(NULL) should return -1");
    return 0;
}

static int test_gpu_get_stats_null(void) {
    GV_GPUStats stats;
    memset(&stats, 0xFF, sizeof(stats));
    int rc = gpu_get_stats(NULL, &stats);
    ASSERT(rc == -1, "gpu_get_stats(NULL, ...) should return -1");

    rc = gpu_get_stats(NULL, NULL);
    ASSERT(rc == -1, "gpu_get_stats(NULL, NULL) should return -1");
    return 0;
}

static int test_gpu_reset_stats_null(void) {
    int rc = gpu_reset_stats(NULL);
    ASSERT(rc == -1, "gpu_reset_stats(NULL) should return -1");
    return 0;
}

static int test_gpu_index_create_null(void) {
    float vectors[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    GV_GPUIndex *idx = gpu_index_create(NULL, vectors, 2, 4);
    ASSERT(idx == NULL, "gpu_index_create with NULL ctx should return NULL");
    return 0;
}

static int test_gpu_index_destroy_null(void) {
    gpu_index_destroy(NULL);
    return 0;
}

static int test_gpu_index_info_null(void) {
    size_t count, dim, mem;
    int rc = gpu_index_info(NULL, &count, &dim, &mem);
    ASSERT(rc == -1, "gpu_index_info(NULL, ...) should return -1");
    return 0;
}

static int test_gpu_knn_search_null(void) {
    float query[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float db_vecs[8] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    GV_GPUSearchParams params;
    memset(&params, 0, sizeof(params));
    params.k = 1;
    size_t indices[1];
    float distances[1];

    int rc = gpu_knn_search(NULL, query, 1, db_vecs, 2, 4, &params, indices, distances);
    ASSERT(rc == -1, "gpu_knn_search with NULL ctx should return -1");
    return 0;
}

static int test_gpu_compute_distances_null(void) {
    float q[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float db[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float out[1];

    int rc = gpu_compute_distances(NULL, q, 1, db, 1, 4, GV_GPU_EUCLIDEAN, out);
    ASSERT(rc == -1, "gpu_compute_distances with NULL ctx should return -1");
    return 0;
}

static int test_gpu_distance_metric_values(void) {
    ASSERT(GV_GPU_EUCLIDEAN == 0, "GV_GPU_EUCLIDEAN should be 0");
    ASSERT(GV_GPU_COSINE == 1, "GV_GPU_COSINE should be 1");
    ASSERT(GV_GPU_DOT_PRODUCT == 2, "GV_GPU_DOT_PRODUCT should be 2");
    ASSERT(GV_GPU_MANHATTAN == 3, "GV_GPU_MANHATTAN should be 3");
    return 0;
}

static int test_gpu_batch_add_null(void) {
    float vecs[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    int rc = gpu_batch_add(NULL, NULL, vecs, 1);
    ASSERT(rc == -1, "gpu_batch_add with NULL ctx and db should return -1");
    return 0;
}

static int test_gpu_index_search_null(void) {
    float query[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    GV_GPUSearchParams params;
    memset(&params, 0, sizeof(params));
    params.k = 1;
    size_t indices[1];
    float distances[1];

    int rc = gpu_index_search(NULL, query, &params, indices, distances);
    ASSERT(rc == -1, "gpu_index_search with NULL index should return -1");
    return 0;
}

#define KN_DIM 8u
#define KN_N 700u
#define KN_Q 5u
#define KN_K 10u

/** @brief Deterministic pseudo-random float in [-1, 1). */
static float kn_rand(unsigned *state) {
    *state = *state * 1103515245u + 12345u;
    return (float)((*state >> 8) & 0xFFFF) / 32768.0f - 1.0f;
}

/** @brief Brute-force distance matching the gpu metric contract. */
static float kn_dist(const float *a, const float *b, GV_GPUDistanceMetric m) {
    float s = 0, dot = 0, na = 0, nb = 0;
    for (unsigned d = 0; d < KN_DIM; d++) {
        float diff = a[d] - b[d];
        s += (m == GV_GPU_MANHATTAN) ? (diff < 0 ? -diff : diff) : diff * diff;
        dot += a[d] * b[d];
        na += a[d] * a[d];
        nb += b[d] * b[d];
    }
    if (m == GV_GPU_DOT_PRODUCT) return -dot;
    if (m == GV_GPU_COSINE) return 1.0f - dot / (sqrtf(na) * sqrtf(nb));
    return m == GV_GPU_MANHATTAN ? s : sqrtf(s);
}

static int test_gpu_knn_matches_bruteforce(void) {
    static float base[KN_N * KN_DIM];
    float queries[KN_Q * KN_DIM];
    unsigned st = 7;
    for (unsigned i = 0; i < KN_N * KN_DIM; i++) base[i] = kn_rand(&st);
    for (unsigned i = 0; i < KN_Q * KN_DIM; i++) queries[i] = kn_rand(&st);

    GV_GPUContext *ctx = gpu_create(NULL);
    ASSERT(ctx != NULL, "create ctx");
    for (int m = GV_GPU_EUCLIDEAN; m <= GV_GPU_MANHATTAN; m++) {
        GV_GPUSearchParams p = { .metric = (GV_GPUDistanceMetric)m, .k = KN_K };
        size_t idx[KN_Q * KN_K];
        float dist[KN_Q * KN_K];
        ASSERT(gpu_knn_search(ctx, queries, KN_Q, base, KN_N, KN_DIM, &p, idx, dist) == 0, "knn");
        for (unsigned q = 0; q < KN_Q; q++) {
            for (unsigned j = 0; j < KN_K; j++) {
                ASSERT(idx[q * KN_K + j] < KN_N, "result index in range");
                float want = kn_dist(queries + q * KN_DIM, base + idx[q * KN_K + j] * KN_DIM,
                                     (GV_GPUDistanceMetric)m);
                ASSERT(fabsf(want - dist[q * KN_K + j]) < 1e-4f, "reported distance matches");
                if (j) ASSERT(dist[q * KN_K + j - 1] <= dist[q * KN_K + j], "sorted ascending");
            }
            float kth = dist[q * KN_K + KN_K - 1];
            unsigned closer = 0;
            for (unsigned v = 0; v < KN_N; v++) {
                if (kn_dist(queries + q * KN_DIM, base + v * KN_DIM, (GV_GPUDistanceMetric)m) < kth - 1e-5f)
                    closer++;
            }
            ASSERT(closer < KN_K, "no unreported vector is closer than the k-th result");
        }
    }

    GV_GPUSearchParams big = { .metric = GV_GPU_EUCLIDEAN, .k = 6 };
    size_t idx6[6];
    float dist6[6];
    ASSERT(gpu_knn_search(ctx, queries, 1, base, 4, KN_DIM, &big, idx6, dist6) == 0,
           "k larger than vector count succeeds");
    for (unsigned j = 0; j < 4; j++) ASSERT(idx6[j] < 4, "first rows are real results");
    ASSERT(idx6[4] == (size_t)-1 && idx6[5] == (size_t)-1, "tail padded with -1");
    ASSERT(dist6[4] == FLT_MAX, "tail distance padded with FLT_MAX");
    gpu_destroy(ctx);
    return 0;
}

static int test_gpu_db_live_rows_only(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "open db");
    float rows[4][2] = {{0, 0}, {1, 0}, {5, 5}, {9, 1}};
    for (int i = 0; i < 4; i++) ASSERT(db_add_vector(db, rows[i], 2) == 0, "add");
    ASSERT(db_delete_vector_by_index(db, 0) == 0, "delete row 0");

    GV_GPUContext *ctx = gpu_create(NULL);
    ASSERT(ctx != NULL, "create ctx");
    float q[2] = {0, 0};
    size_t idx[5];
    float dist[5];
    ASSERT(gpu_batch_search(ctx, db, q, 1, 5, idx, dist) == 0, "batch search with k > live");
    ASSERT(idx[0] == 1 && idx[1] == 2 && idx[2] == 3, "deleted row skipped, db ids returned");
    ASSERT(idx[3] == (size_t)-1 && idx[4] == (size_t)-1, "padding past live rows");

    float q2[2] = {1, 1};
    ASSERT(gpu_batch_search_ex(ctx, db, q2, 1, 1, GV_GPU_COSINE, idx, dist) == 0, "cosine batch");
    ASSERT(idx[0] == 2, "cosine nearest is the diagonal row");

    GV_GPUIndex *gi = gpu_index_from_db(ctx, db);
    ASSERT(gi != NULL, "index from db");
    size_t n = 0;
    ASSERT(gpu_index_info(gi, &n, NULL, NULL) == 0 && n == 3, "index holds live rows only");
    GV_GPUSearchParams p = { .metric = GV_GPU_EUCLIDEAN, .k = 1 };
    ASSERT(gpu_index_search(gi, q, &p, idx, dist) == 1 && idx[0] == 1, "index returns db id");
    size_t rm = 1;
    ASSERT(gpu_index_remove(gi, &rm, 1) == 0, "remove by db id");
    ASSERT(gpu_index_search(gi, q, &p, idx, dist) == 1 && idx[0] == 2, "removed id gone");
    float extra[2] = {0.1f, 0.0f};
    ASSERT(gpu_index_add(gi, extra, 1) == 0, "append");
    ASSERT(gpu_index_search(gi, q, &p, idx, dist) == 1 && idx[0] == 4, "appended row continues ids");
    gpu_index_destroy(gi);

    gpu_destroy(ctx);
    db_close(db);
    return 0;
}

static int test_gpu_train_ivfpq_args(void) {
    GV_GPUContext *ctx = gpu_create(NULL);
    ASSERT(ctx != NULL, "create ctx");
    float v[64 * 4];
    unsigned st = 3;
    for (unsigned i = 0; i < 64 * 4; i++) v[i] = kn_rand(&st);
    float cents[4 * 4];
    float books[2 * 16 * 2];
    ASSERT(gpu_train_ivfpq(ctx, v, 64, 4, 4, 3, 4, cents, books) == -1, "dim not divisible rejected");
    ASSERT(gpu_train_ivfpq(ctx, v, 64, 4, 4, 2, 64, cents, books) == -1, "oversized bits rejected");
    ASSERT(gpu_train_ivfpq(ctx, v, 64, 4, 4, 2, 4, cents, books) == 0, "train succeeds");
    for (unsigned i = 0; i < 2 * 16 * 2; i++) ASSERT(isfinite(books[i]), "codebooks finite");
    gpu_destroy(ctx);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"Testing gpu_available...", test_gpu_available},
        {"Testing gpu_device_count...", test_gpu_device_count},
        {"Testing gpu_config_init...", test_gpu_config_init},
        {"Testing gpu_config_init_twice...", test_gpu_config_init_twice},
        {"Testing gpu_create_no_gpu...", test_gpu_create_no_gpu},
        {"Testing gpu_destroy_null...", test_gpu_destroy_null},
        {"Testing gpu_get_error_null...", test_gpu_get_error_null},
        {"Testing gpu_get_device_info_invalid...", test_gpu_get_device_info_invalid},
        {"Testing gpu_synchronize_null...", test_gpu_synchronize_null},
        {"Testing gpu_get_stats_null...", test_gpu_get_stats_null},
        {"Testing gpu_reset_stats_null...", test_gpu_reset_stats_null},
        {"Testing gpu_index_create_null...", test_gpu_index_create_null},
        {"Testing gpu_index_destroy_null...", test_gpu_index_destroy_null},
        {"Testing gpu_index_info_null...", test_gpu_index_info_null},
        {"Testing gpu_knn_search_null...", test_gpu_knn_search_null},
        {"Testing gpu_compute_distances_null...", test_gpu_compute_distances_null},
        {"Testing gpu_distance_metric_values...", test_gpu_distance_metric_values},
        {"Testing gpu_batch_add_null...", test_gpu_batch_add_null},
        {"Testing gpu_index_search_null...", test_gpu_index_search_null},
        {"Testing gpu_knn_matches_bruteforce...", test_gpu_knn_matches_bruteforce},
        {"Testing gpu_db_live_rows_only...", test_gpu_db_live_rows_only},
        {"Testing gpu_train_ivfpq_args...", test_gpu_train_ivfpq_args},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        printf("  %s ", tests[i].name);
        if (tests[i].fn() == 0) {
            printf("OK\n");
            passed++;
        } else {
            printf("FAILED\n");
        }
    }
    printf("\n%d/%d tests passed\n", passed, n);
    return passed == n ? 0 : 1;
}
