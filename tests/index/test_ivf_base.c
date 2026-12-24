/**
 * test_ivf_base.c - direct tests for src/index/ivf_base.c kmeans/assignment.
 *
 * Covers ivf_train_centroids and ivf_assign_to_list:
 *   - empty input / invalid args
 *   - count < nlist (rejected)
 *   - degenerate / duplicate points
 *   - a normal assignment sanity check (well-separated clusters).
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "index/ivf_base.h"
#include "index/ivfflat.h"
#include "index/ivfpq.h"
#include "index/ivfsq8.h"
#include "index/ivfturboquant.h"
#include "schema/vector.h"

#define ASSERT(cond, msg) do { \
    if (!(cond)) { fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, msg); return -1; } \
} while (0)

/** @brief The column kernel finds what a plain loop finds, for group sizes that do and do not fill its blocks. */
static int test_nearest_column_matches_loop(void) {
    static const size_t sizes[] = { 1, 7, 16, 63, 64, 65, 200, 256 }, dims[] = { 1, 5, 16, 32 };
    static float cols[256 * 32];
    float x[32], dist[256], best;
    srand(5);
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); ++s) {
        for (size_t t = 0; t < sizeof(dims) / sizeof(dims[0]); ++t) {
            size_t n = sizes[s], dim = dims[t];
            for (size_t i = 0; i < n * dim; ++i) cols[i] = (float)(rand() % 64);
            for (int r = 0; r < 20; ++r) {
                size_t want = 0;
                float least = INFINITY;
                for (size_t d = 0; d < dim; ++d) x[d] = (float)(rand() % 64);
                for (size_t i = 0; i < n; ++i) {
                    float sum = 0.0f;
                    for (size_t d = 0; d < dim; ++d) sum += (x[d] - cols[d * n + i]) * (x[d] - cols[d * n + i]);
                    if (sum < least) { least = sum; want = i; }
                }
                ASSERT(ivf_nearest_column(x, cols, n, dim, dist, &best) == want, "first nearest column");
                ASSERT(best == least && dist[want] == least, "its distance");
            }
        }
    }
    x[0] = NAN;
    ASSERT(ivf_nearest_column(x, cols, 64, 1, dist, &best) < 64, "NaN stays in range");
    return 0;
}

static int test_invalid_args(void) {
    float centroids[4 * 2];
    float data[2 * 2] = {0, 0, 1, 1};

    ASSERT(ivf_train_centroids(data, 2, 2, 4, 5, centroids) == -1, "count<nlist rejected");
    ASSERT(ivf_train_centroids(NULL, 4, 2, 2, 5, centroids) == -1, "NULL data rejected");
    ASSERT(ivf_train_centroids(data, 4, 2, 2, 5, NULL) == -1, "NULL out rejected");
    return 0;
}

static int test_empty_input(void) {
    float centroids[1];
    float dummy = 0.0f;
    ASSERT(ivf_train_centroids(&dummy, 0, 2, 0, 5, centroids) == 0, "count==nlist==0 ok");
    ASSERT(ivf_train_centroids(&dummy, 0, 2, 1, 5, centroids) == -1, "0<1 rejected");
    return 0;
}

static int test_duplicate_points(void) {
    const size_t dim = 3, count = 6, nlist = 2;
    float data[6 * 3];
    for (size_t i = 0; i < count; i++) {
        data[i * dim + 0] = 5.0f;
        data[i * dim + 1] = -2.0f;
        data[i * dim + 2] = 7.0f;
    }
    float centroids[2 * 3];
    ASSERT(ivf_train_centroids(data, count, dim, nlist, 10, centroids) == 0, "train dup ok");

    ASSERT(fabsf(centroids[0] - 5.0f) < 1e-4f, "centroid0 x");
    ASSERT(fabsf(centroids[1] + 2.0f) < 1e-4f, "centroid0 y");
    ASSERT(fabsf(centroids[2] - 7.0f) < 1e-4f, "centroid0 z");

    int assign[6];
    ivf_assign_to_list(data, count, dim, centroids, nlist, assign);
    for (size_t i = 0; i < count; i++) {
        ASSERT(assign[i] >= 0 && assign[i] < (int)nlist, "assign in range");
    }
    return 0;
}

static int test_normal_assignment(void) {
    const size_t dim = 2, nlist = 2;
    float data[8 * 2] = {
        0.0f, 0.0f,   0.1f, -0.1f,   -0.1f, 0.1f,   0.2f, 0.2f,
        100.0f, 100.0f, 100.1f, 99.9f, 99.9f, 100.1f, 100.2f, 100.2f
    };
    const size_t count = 8;
    float centroids[2 * 2];
    ASSERT(ivf_train_centroids(data, count, dim, nlist, 25, centroids) == 0, "train ok");

    int assign[8];
    ivf_assign_to_list(data, count, dim, centroids, nlist, assign);

    for (size_t i = 1; i < 4; i++) ASSERT(assign[i] == assign[0], "cluster A coherent");
    for (size_t i = 5; i < 8; i++) ASSERT(assign[i] == assign[4], "cluster B coherent");
    ASSERT(assign[0] != assign[4], "clusters separated");

    int a_list = assign[0];
    const float *ca = centroids + (size_t)a_list * dim;
    const float *cb = centroids + (size_t)(1 - a_list) * dim;
    ASSERT(fabsf(ca[0]) < 1.0f && fabsf(ca[1]) < 1.0f, "cluster A centroid near origin");
    ASSERT(fabsf(cb[0] - 100.0f) < 1.0f && fabsf(cb[1] - 100.0f) < 1.0f, "cluster B centroid near 100");

    float qa[2] = {0.0f, 0.0f}, qb[2] = {100.0f, 100.0f};
    int ra, rb;
    ivf_assign_to_list(qa, 1, dim, centroids, nlist, &ra);
    ivf_assign_to_list(qb, 1, dim, centroids, nlist, &rb);
    ASSERT(ra == a_list, "query A -> list A");
    ASSERT(rb == (1 - a_list), "query B -> list B");
    return 0;
}

static int test_nlist_equals_count(void) {
    const size_t dim = 2, count = 3, nlist = 3;
    float data[3 * 2] = {0, 0, 10, 10, -10, -10};
    float centroids[3 * 2];
    ASSERT(ivf_train_centroids(data, count, dim, nlist, 5, centroids) == 0, "train ok");

    int assign[3];
    ivf_assign_to_list(data, count, dim, centroids, nlist, assign);
    ASSERT(assign[0] != assign[1] && assign[1] != assign[2] && assign[0] != assign[2],
           "distinct assignments");
    return 0;
}


/** Every centroid owns points even on heavily skewed data. */
static int test_no_empty_clusters(void) {
    const size_t dim = 2, count = 10, nlist = 3;
    float data[10 * 2] = {
        1, 1,  1, 1,  1, 1,  1, 1,  1, 1,  1, 1,  1, 1,  1, 1,
        50, -50,  -50, 50
    };
    float centroids[3 * 2];
    ASSERT(ivf_train_centroids(data, count, dim, nlist, 10, centroids) == 0, "train skewed ok");
    int assign[10];
    ivf_assign_to_list(data, count, dim, centroids, nlist, assign);
    int used[3] = {0, 0, 0};
    for (size_t i = 0; i < count; i++) used[assign[i]] = 1;
    ASSERT(used[0] && used[1] && used[2], "all clusters non-empty");
    ASSERT(assign[8] != assign[9] && assign[8] != assign[0], "outliers own their clusters");
    return 0;
}

/** Probe selection returns the nearest centroids in ascending distance order. */
static int test_select_probes(void) {
    const size_t dim = 2, nlist = 6;
    float centroids[6 * 2] = {10, 0,  1, 0,  5, 0,  -3, 0,  0.5f, 0,  7, 0};
    float q[2] = {0, 0};
    size_t out[3];
    ASSERT(ivf_select_probes(q, centroids, nlist, dim, 3, out) == 3, "three probes");
    ASSERT(out[0] == 4 && out[1] == 1 && out[2] == 3, "probe order");
    size_t all[6];
    ASSERT(ivf_select_probes(q, centroids, nlist, dim, 99, all) == 6, "nprobe clamped to nlist");
    return 0;
}

static int test_mul_overflow(void) {
    size_t out = 0;
    ASSERT(ivf_mul_size((size_t)1 << 20, 4, &out) == 0 && out == ((size_t)1 << 22), "mul ok");
    ASSERT(ivf_mul_size(SIZE_MAX / 2 + 1, 2, &out) == -1, "mul overflow");
    ASSERT(ivf_mul3_size(SIZE_MAX / 4, 2, 4, &out) == -1, "mul3 overflow");
    return 0;
}

/** Cosine probes rank centroids by angle, so a far centroid in the query's direction wins. */
static int test_cosine_probe_by_angle(void) {
    float centroids[2 * 2] = {0.f, 100.f, 0.5f, 0.f};
    float q[2] = {0.f, 1.f};
    size_t out = 9;
    ASSERT(ivf_select_probes_metric(q, centroids, 2, 2, 1, GV_DISTANCE_COSINE, &out) == 1 && out == 0,
           "cosine probe picks the same-direction centroid");
    ASSERT(ivf_select_probes_metric(q, centroids, 2, 2, 1, GV_DISTANCE_EUCLIDEAN, &out) == 1 && out == 1,
           "euclidean probe picks the nearest centroid");
    return 0;
}

/** IVF-Flat built without use_cosine still probes the right list for a cosine query on raw data. */
static int test_ivfflat_cosine_non_normalized(void) {
    GV_IVFFlatConfig cfg = {.nlist = 2, .nprobe = 1, .train_iters = 10, .use_cosine = 0};
    void *idx = ivfflat_create(2, &cfg);
    ASSERT(idx != NULL, "create ivfflat");
    float data[40 * 2];
    for (size_t i = 0; i < 20; ++i) {
        data[i * 2] = 0.01f * (float)i;
        data[i * 2 + 1] = 50.f + (float)i;
        data[(20 + i) * 2] = 0.5f + 0.01f * (float)i;
        data[(20 + i) * 2 + 1] = 0.01f * (float)i;
    }
    ASSERT(ivfflat_train(idx, data, 40) == 0, "train ivfflat");
    for (size_t i = 0; i < 40; ++i) {
        GV_Vector *v = vector_create_from_data(2, data + i * 2);
        ASSERT(v != NULL && ivfflat_insert(idx, v) == 0, "insert");
    }
    float qd[2] = {0.f, 1.f};
    GV_Vector *q = vector_create_from_data(2, qd);
    ASSERT(q != NULL, "query");
    GV_SearchResult res[1];
    memset(res, 0, sizeof(res));
    int n = ivfflat_search(idx, q, 1, res, GV_DISTANCE_COSINE, NULL, NULL);
    ASSERT(n == 1, "cosine search finds a result");
    ASSERT(res[0].id < 20, "result comes from the same-direction list");
    ASSERT(res[0].distance < 1e-3f, "cosine distance near zero");
    if (res[0].vector) vector_destroy((GV_Vector *)res[0].vector);
    vector_destroy(q);
    ivfflat_destroy(idx);
    return 0;
}

static void *auto_flat(size_t dim) { return ivfflat_create(dim, NULL); }
static void *auto_sq8(size_t dim) { return ivfsq8_create(dim, NULL); }
static void *auto_turbo(size_t dim) { return ivfturboquant_create(dim, NULL); }
static void *auto_pq(size_t dim) { return gv_ivfpq_create(dim, NULL); }

static int auto_pq_search(void *idx, const GV_Vector *q, size_t k, GV_SearchResult *r, GV_DistanceType dt,
                          const char *key, const char *value) {
    (void)key;
    (void)value;
    return gv_ivfpq_search(idx, q, k, r, dt, 0, 0);
}

/** Every IVF index left without a list count takes one from its training set and keeps it across a save. */
static int test_automatic_lists(void) {
    enum { DIM = 16, ROWS = 4096 };
    ASSERT(ivf_auto_nlist(1) == 64 && ivf_auto_nlist(500) == 64, "small training sets");
    ASSERT(ivf_auto_nlist(ROWS) == 256 && ivf_auto_nlist(10000000) == 1024, "large training sets");
    ASSERT(ivf_resolve_nprobe(0, 64) == 4 && ivf_resolve_nprobe(0, 1024) == 16 && ivf_resolve_nprobe(0, 2) == 2,
           "default probes grow with the lists");
    ASSERT(ivf_resolve_nprobe(1, 1024) == 1 && ivf_resolve_nprobe(9, 0) == 9, "a chosen nprobe stays");

    static float data[ROWS * DIM];
    uint32_t seed = 7;
    for (size_t i = 0; i < ROWS * DIM; ++i) {
        seed = seed * 1664525u + 1013904223u;
        data[i] = (float)(seed >> 8) / 16777216.0f;
    }
    static const struct {
        void *(*create)(size_t dim);
        int (*train)(void *, const float *, size_t);
        int (*insert)(void *, GV_Vector *);
        int (*search)(void *, const GV_Vector *, size_t, GV_SearchResult *, GV_DistanceType, const char *, const char *);
        int (*save)(const void *, FILE *, uint32_t);
        int (*load)(void **, FILE *, size_t, uint32_t);
        void (*destroy)(void *);
    } kinds[] = {
        {auto_flat, ivfflat_train, ivfflat_insert, ivfflat_search, ivfflat_save, ivfflat_load, ivfflat_destroy},
        {auto_sq8, ivfsq8_train, ivfsq8_insert, ivfsq8_search, ivfsq8_save, ivfsq8_load, ivfsq8_destroy},
        {auto_turbo, ivfturboquant_train, ivfturboquant_insert, ivfturboquant_search,
         ivfturboquant_save, ivfturboquant_load, ivfturboquant_destroy},
        {auto_pq, gv_ivfpq_train, gv_ivfpq_insert, auto_pq_search, gv_ivfpq_save, gv_ivfpq_load, gv_ivfpq_destroy},
    };
    for (size_t t = 0; t < sizeof(kinds) / sizeof(kinds[0]); ++t) {
        void *idx = kinds[t].create(DIM);
        ASSERT(idx != NULL, "create without a list count");
        for (int trained = 0; trained < 2; ++trained) {
            if (trained) {
                ASSERT(kinds[t].train(idx, data, ROWS) == 0, "train");
                for (size_t i = 0; i < ROWS; ++i) {
                    GV_Vector *v = vector_create_from_data(DIM, data + i * DIM);
                    ASSERT(v != NULL && kinds[t].insert(idx, v) == 0, "insert");
                }
            }
            FILE *f = tmpfile();
            ASSERT(f != NULL && kinds[t].save(idx, f, 5) == 0, "save");
            rewind(f);
            kinds[t].destroy(idx);
            idx = NULL;
            ASSERT(kinds[t].load(&idx, f, DIM, 5) == 0 && idx != NULL, "load");
            fclose(f);
        }
        size_t found = 0;
        for (size_t i = 0; i < ROWS; i += 64) {
            GV_Vector q = {.dimension = DIM, .data = data + i * DIM};
            GV_SearchResult r[1] = {0};
            ASSERT(kinds[t].search(idx, &q, 1, r, GV_DISTANCE_EUCLIDEAN, NULL, NULL) == 1, "search");
            found += r[0].id == i;
            vector_destroy((GV_Vector *)r[0].vector);
        }
        ASSERT(found == ROWS / 64, "each row finds itself");
        if (t == 0) {
            ASSERT(ivfflat_nlist(idx) == 256 && ivfflat_get_nprobe(idx) == 8, "lists and probes from 4096 rows");
        }
        kinds[t].destroy(idx);
    }
    return 0;
}

int main(void) {
    int rc = 0;
    rc |= test_nearest_column_matches_loop();
    rc |= test_invalid_args();
    rc |= test_empty_input();
    rc |= test_duplicate_points();
    rc |= test_normal_assignment();
    rc |= test_nlist_equals_count();
    rc |= test_no_empty_clusters();
    rc |= test_select_probes();
    rc |= test_mul_overflow();
    rc |= test_cosine_probe_by_angle();
    rc |= test_ivfflat_cosine_non_normalized();
    rc |= test_automatic_lists();
    if (rc == 0) printf("All ivf_base tests PASSED.\n");
    return rc != 0;
}
