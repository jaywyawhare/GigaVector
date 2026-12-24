#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "index/hnsw.h"
#include "index/hnsw_filtered.h"
#include "core/id_bitmap.h"
#include "core/memory.h"
#include "core/utils.h"
#include "search/distance.h"
#include "storage/soa_storage.h"
#include "schema/vector.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static float vectors[100][32];

static void generate_vectors(int n, int dim) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < dim; ++j) {
            vectors[i][j] = (float)(i * dim + j) * 0.01f;
        }
    }
}

static int test_filtered_search_basic(void) {
    const int N = 100, dim = 32;
    generate_vectors(N, dim);

    GV_HNSWConfig cfg = { .M = 8, .efConstruction = 64, .efSearch = 32 };
    void *index = gv_hnsw_create(dim, &cfg, NULL);
    ASSERT(index != NULL, "create index");

    for (int i = 0; i < N; ++i)
        ASSERT(gv_hnsw_insert_raw(index, vectors[i], dim) == 0, "insert");

    GV_IdBitmap *allowed = gv_id_bitmap_create();
    ASSERT(allowed != NULL, "create bitmap");
    for (int i = 0; i < 50; ++i)
        gv_id_bitmap_add(allowed, (uint64_t)i);

    float query[32];
    for (int j = 0; j < dim; ++j) query[j] = vectors[0][j];

    GV_HNSWFilteredConfig fc = { .k = 10, .distance_type = GV_DISTANCE_EUCLIDEAN, .ef_search = 32, .max_candidates = 0 };
    GV_SearchResult results[10];
    int n = gv_hnsw_search_filtered(index, query, dim, 10, allowed, results, &fc);
    ASSERT(n > 0, "filtered search should return results");
    ASSERT(n <= 10, "result count <= k");

    for (int i = 0; i < n; ++i) {
        ASSERT(results[i].id < 50, "all results must be in allowed set");
        if (results[i].vector) vector_destroy((GV_Vector *)results[i].vector);
    }

    gv_id_bitmap_free(allowed);
    gv_hnsw_destroy(index);
    return 0;
}

static int test_filtered_search_vs_unfiltered(void) {
    const int N = 100, dim = 32;
    generate_vectors(N, dim);

    GV_HNSWConfig cfg = { .M = 8, .efConstruction = 64, .efSearch = 32 };
    void *index = gv_hnsw_create(dim, &cfg, NULL);
    ASSERT(index != NULL, "create index");

    for (int i = 0; i < N; ++i)
        ASSERT(gv_hnsw_insert_raw(index, vectors[i], dim) == 0, "insert");

    float query[32];
    for (int j = 0; j < dim; ++j) query[j] = vectors[50][j];

    GV_SearchResult unfiltered[10];
    GV_Vector qv = { .data = query, .dimension = dim, .metadata = NULL };
    int n_all = gv_hnsw_search(index, &qv, 10, unfiltered, GV_DISTANCE_EUCLIDEAN, NULL, NULL);

    GV_IdBitmap *allowed = gv_id_bitmap_create();
    for (int i = 60; i < 100; ++i)
        gv_id_bitmap_add(allowed, (uint64_t)i);

    GV_HNSWFilteredConfig fc = { .k = 10, .distance_type = GV_DISTANCE_EUCLIDEAN, .ef_search = 32, .max_candidates = 0 };
    GV_SearchResult filtered[10];
    int n_filt = gv_hnsw_search_filtered(index, query, dim, 10, allowed, filtered, &fc);

    ASSERT(n_filt > 0, "filtered search should return results");
    for (int i = 0; i < n_filt; ++i) {
        ASSERT(filtered[i].id >= 60 && filtered[i].id < 100,
               "filtered results must be in [60,100)");
        if (filtered[i].vector) vector_destroy((GV_Vector *)filtered[i].vector);
    }

    for (int i = 0; i < n_all; ++i) {
        if (unfiltered[i].vector) vector_destroy((GV_Vector *)unfiltered[i].vector);
    }

    gv_id_bitmap_free(allowed);
    gv_hnsw_destroy(index);
    return 0;
}

static int test_range_search_filtered(void) {
    const int N = 50, dim = 8;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < dim; ++j)
            vectors[i][j] = (float)i + (float)j * 0.1f;
    }

    GV_HNSWConfig cfg = { .M = 8, .efConstruction = 64, .efSearch = 32 };
    void *index = gv_hnsw_create(dim, &cfg, NULL);
    ASSERT(index != NULL, "create index");

    for (int i = 0; i < N; ++i)
        ASSERT(gv_hnsw_insert_raw(index, vectors[i], dim) == 0, "insert");

    GV_IdBitmap *allowed = gv_id_bitmap_create();
    for (int i = 0; i < 25; ++i)
        gv_id_bitmap_add(allowed, (uint64_t)i);

    float query[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    GV_SearchResult results[25];
    int n = gv_hnsw_range_search_filtered(index, query, dim, 5.0f, allowed, results, 25, NULL);
    ASSERT(n >= 0, "range search completed");

    for (int i = 0; i < n; ++i) {
        ASSERT(results[i].id < 25, "range results in allowed set");
        ASSERT(results[i].distance <= 5.0f, "distance within radius");
        if (results[i].vector) vector_destroy((GV_Vector *)results[i].vector);
    }

    gv_id_bitmap_free(allowed);
    gv_hnsw_destroy(index);
    return 0;
}

static int test_no_allowed_nodes(void) {
    const int N = 10, dim = 8;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < dim; ++j) vectors[i][j] = (float)(i * dim + j);
    }

    GV_HNSWConfig cfg = { .M = 8, .efConstruction = 64, .efSearch = 16 };
    void *index = gv_hnsw_create(dim, &cfg, NULL);
    ASSERT(index != NULL, "create index");
    for (int i = 0; i < N; ++i)
        ASSERT(gv_hnsw_insert_raw(index, vectors[i], dim) == 0, "insert");

    GV_IdBitmap *allowed = gv_id_bitmap_create();
    float query[8] = {0};
    GV_HNSWFilteredConfig fc = { .k = 5, .distance_type = GV_DISTANCE_EUCLIDEAN, .ef_search = 16, .max_candidates = 0 };
    GV_SearchResult results[5];
    int n = gv_hnsw_search_filtered(index, query, dim, 5, allowed, results, &fc);
    ASSERT(n == 0, "empty bitmap should return 0 results");

    gv_id_bitmap_free(allowed);
    gv_hnsw_destroy(index);
    return 0;
}

static int test_null_bitmap_no_filter(void) {
    const int N = 20, dim = 8;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < dim; ++j) vectors[i][j] = (float)(i * dim + j);
    }

    GV_HNSWConfig cfg = { .M = 8, .efConstruction = 64, .efSearch = 32 };
    void *index = gv_hnsw_create(dim, &cfg, NULL);
    ASSERT(index != NULL, "create index");
    for (int i = 0; i < N; ++i)
        ASSERT(gv_hnsw_insert_raw(index, vectors[i], dim) == 0, "insert");

    float query[8] = {0};
    GV_HNSWFilteredConfig fc = { .k = 5, .distance_type = GV_DISTANCE_EUCLIDEAN, .ef_search = 32, .max_candidates = 0 };
    GV_SearchResult results[5];
    int n = gv_hnsw_search_filtered(index, query, dim, 5, NULL, results, &fc);
    ASSERT(n == 5, "null bitmap should return k results");

    for (int i = 0; i < n; ++i) {
        if (results[i].vector) vector_destroy((GV_Vector *)results[i].vector);
    }
    gv_hnsw_destroy(index);
    return 0;
}

enum { CN = 12000, CD = 16, CCLUSTERS = 60, CQ = 40, CK = 10 };

/** Fill @p out with rows around shared centres. */
static void clustered(float *out, size_t n, uint32_t seed) {
    uint32_t rng = seed;
    for (size_t i = 0; i < n; ++i) {
        uint32_t crng = (gv_xorshift32(&rng) % CCLUSTERS) * 7919u + 13u;
        for (size_t d = 0; d < CD; ++d) {
            float centre = (float)(gv_xorshift32(&crng) % 2000) / 1000.f - 1.f;
            out[i * CD + d] = centre + 0.7f * ((float)(gv_xorshift32(&rng) % 2000) / 1000.f - 1.f);
        }
    }
}

typedef struct { float d; size_t id; } Near;
static int near_cmp(const void *a, const void *b) {
    float x = ((const Near *)a)->d, y = ((const Near *)b)->d;
    return (x > y) - (x < y);
}

/** Recall@10 of rows at ids first.. under random filters and filters that favour or avoid the query's surroundings. */
static int check_filtered_recall(void *index, const float *data, size_t first, const uint8_t *dead) {
    const double rates[] = { 0.001, 0.02, 0.1, 0.3, 0.6, 0.95 };
    float *queries = gv_alloc(CQ * CD * sizeof(float));
    Near *order = gv_alloc(CN * sizeof(Near));
    ASSERT(queries && order, "alloc");
    clustered(queries, CQ, 4242);
    for (size_t r = 0; r < sizeof(rates) / sizeof(rates[0]); ++r) {
        for (int corr = 0; corr < 3; ++corr) {
            size_t hits = 0, total = 0;
            for (size_t q = 0; q < CQ; ++q) {
                const float *qv = queries + q * CD;
                for (size_t i = 0; i < CN; ++i) order[i] = (Near){ gv_l2sq_raw(qv, data + i * CD, CD), i };
                qsort(order, CN, sizeof(*order), near_cmp);
                GV_IdBitmap *allowed = gv_id_bitmap_create();
                size_t want = (size_t)(rates[r] * CN), have = 0;
                float kth = 0.0f;
                for (size_t i = 0; i < CN && allowed; ++i) {
                    size_t id = order[i].id;
                    int in = corr == 0 ? (id * 2654435761u % 100000u) < rates[r] * 100000.0 : corr == 1 ? i < want : i >= CN - want;
                    if (!in) continue;
                    ASSERT(gv_id_bitmap_add(allowed, first + id) == 0, "allow");
                    if (dead[id] || have == CK) continue;
                    kth = order[i].d;
                    have++;
                }
                GV_HNSWFilteredConfig fc = { .k = CK, .distance_type = GV_DISTANCE_EUCLIDEAN, .ef_search = 50 };
                GV_SearchResult res[CK];
                int n = gv_hnsw_search_filtered(index, qv, CD, CK, allowed, res, &fc);
                ASSERT(n == (int)have, "a filter returns k rows whenever k live rows match");
                for (int i = 0; i < n; ++i) {
                    ASSERT(gv_id_bitmap_contains(allowed, res[i].id) && !dead[res[i].id - first], "allowed live rows only");
                    ASSERT(i == 0 || res[i].distance >= res[i - 1].distance, "ascending");
                    hits += res[i].distance * res[i].distance <= kth * 1.0001f;
                    vector_destroy((GV_Vector *)res[i].vector);
                }
                total += have;
                gv_id_bitmap_free(allowed);
            }
            double recall = total ? (double)hits / (double)total : 1.0;
            if (recall < 0.95) fprintf(stderr, "rate %g corr %d recall %.3f\n", rates[r], corr, recall);
            ASSERT(recall >= 0.95, "filtered recall");
        }
    }
    gv_free(queries);
    gv_free(order);
    return 0;
}

/** The same with rows whose storage number differs from their node number, and with deleted rows still allowed. */
static int test_filtered_recall_by_rate(void) {
    float *data = gv_alloc(CN * CD * sizeof(float));
    uint8_t *dead = gv_calloc(CN, 1);
    ASSERT(data && dead, "alloc");
    clustered(data, CN, 17);
    for (size_t first = 0; first < 6; first += 5) {
        GV_SoAStorage *soa = soa_storage_create(CD, 0);
        ASSERT(soa != NULL, "storage");
        for (size_t i = 0; i < first; ++i) ASSERT(soa_storage_add(soa, data, NULL) == i, "row without a node");
        GV_HNSWConfig cfg = { .M = 16, .efConstruction = 100, .efSearch = 50 };
        void *index = gv_hnsw_create(CD, &cfg, soa);
        ASSERT(index != NULL, "create");
        for (size_t i = 0; i < CN; ++i) ASSERT(gv_hnsw_insert_raw(index, data + i * CD, CD) == 0, "insert");
        memset(dead, 0, CN);
        int rc = check_filtered_recall(index, data, first, dead);
        for (size_t i = 3; i < CN && rc == 0; i += 11) {
            ASSERT(gv_hnsw_delete_by_vector_index(index, first + i) == 0, "delete");
            dead[i] = 1;
        }
        if (rc == 0) rc = check_filtered_recall(index, data, first, dead);
        gv_hnsw_destroy(index);
        soa_storage_destroy(soa);
        if (rc != 0) return rc;
    }
    gv_free(data);
    gv_free(dead);
    return 0;
}

int main(void) {
    int rc = 0;
    rc |= test_filtered_recall_by_rate();
    rc |= test_filtered_search_basic();
    rc |= test_filtered_search_vs_unfiltered();
    rc |= test_range_search_filtered();
    rc |= test_no_allowed_nodes();
    rc |= test_null_bitmap_no_filter();
    if (rc == 0) printf("All HNSW filtered tests passed.\n");
    return rc;
}
