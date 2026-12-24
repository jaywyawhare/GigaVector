#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "gigavector.h"
#include "index/hnsw.h"
#include "index/hnsw_filtered.h"
#include "core/id_bitmap.h"
#include "storage/soa_storage.h"
#include "schema/metadata.h"
#include "../test_tmp.h"
#include "../../src/index/hnsw_internal.h"
#include "search/distance.h"

#define ASSERT(cond, msg)         \
    do {                          \
        if (!(cond)) {            \
            fprintf(stderr, "FAIL: %s\n", msg); \
            return -1;            \
        }                         \
    } while (0)

static int test_hnsw_basic_insert_search(void) {
    GV_Database *db = db_open(NULL, 3, GV_INDEX_TYPE_HNSW);
    if (db == NULL) {
        return 0;
    }
    
    float v1[3] = {1.0f, 2.0f, 3.0f};
    float v2[3] = {4.0f, 5.0f, 6.0f};
    float v3[3] = {7.0f, 8.0f, 9.0f};
    
    ASSERT(db_add_vector(db, v1, 3) == 0, "add vector 1");
    ASSERT(db_add_vector(db, v2, 3) == 0, "add vector 2");
    ASSERT(db_add_vector(db, v3, 3) == 0, "add vector 3");
    
    float q[3] = {1.0f, 2.0f, 3.0f};
    GV_SearchResult res[3];
    int n = db_search(db, q, 3, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n > 0, "search returned results");
    if (n > 0 && res[0].vector != NULL) {
        ASSERT(res[0].distance >= 0.0f, "distance is non-negative");
    }

    gv_search_results_free(res, (size_t)n);
    db_close(db);
    return 0;
}

static int test_hnsw_config(void) {
    GV_HNSWConfig config = {0};
    config.M = 8;
    config.efConstruction = 100;
    config.efSearch = 20;
    config.use_binary_quant = 0;
    
    GV_Database *db = db_open_with_hnsw_config(NULL, 4, GV_INDEX_TYPE_HNSW, &config);
    if (db == NULL) {
        return 0;
    }
    
    float v[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    ASSERT(db_add_vector(db, v, 4) == 0, "add vector with custom config");
    
    float q[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    GV_SearchResult res[1];
    int n = db_search(db, q, 1, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n == 1, "search with custom config");

    gv_search_results_free(res, (size_t)n);
    db_close(db);
    return 0;
}

static int test_hnsw_large_dataset(void) {
    GV_Database *db = db_open(NULL, 8, GV_INDEX_TYPE_HNSW);
    if (db == NULL) {
        return 0;
    }

    for (int i = 0; i < 100; i++) {
        float v[8];
        for (int j = 0; j < 8; j++) {
            v[j] = (float)(i * 8 + j) / 100.0f;
        }
        ASSERT(db_add_vector(db, v, 8) == 0, "add vector in large dataset");
    }

    float q[8] = {0.0f, 0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f, 0.07f};
    GV_SearchResult res[5];
    int n = db_search(db, q, 5, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n == 5, "search in large dataset");
    if (n >= 1) {
        ASSERT(res[0].distance < 1e-5f, "nearest neighbor is correct");
    }

    gv_search_results_free(res, (size_t)n);
    db_close(db);
    return 0;
}

static int test_hnsw_filtered_search(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_HNSW);
    if (db == NULL) {
        return 0;
    }
    
    float v1[2] = {1.0f, 2.0f};
    float v2[2] = {3.0f, 4.0f};
    float v3[2] = {5.0f, 6.0f};
    
    ASSERT(db_add_vector_with_metadata(db, v1, 2, "color", "red") == 0, "add red vector");
    ASSERT(db_add_vector_with_metadata(db, v2, 2, "color", "blue") == 0, "add blue vector");
    ASSERT(db_add_vector_with_metadata(db, v3, 2, "color", "red") == 0, "add red vector 2");
    
    float q[2] = {1.0f, 2.0f};
    GV_SearchResult res[2];
    int n = db_search_filtered(db, q, 2, res, GV_DISTANCE_EUCLIDEAN, "color", "red");
    ASSERT(n > 0, "filtered search returned results");

    gv_search_results_free(res, (size_t)n);
    db_close(db);
    return 0;
}

/** A filter matching a quarter of the vectors must still fill k. */
static int test_hnsw_filtered_fills_k(void) {
    const size_t dim = 8, count = 400, k = 10;
    GV_Database *db = db_open(NULL, dim, GV_INDEX_TYPE_HNSW);
    if (db == NULL) {
        return 0;
    }
    static const char *cats[4] = {"docs", "code", "images", "audio"};
    unsigned seed = 7;
    float v[8];
    for (size_t i = 0; i < count; i++) {
        for (size_t d = 0; d < dim; d++) {
            seed = seed * 1103515245u + 12345u;
            v[d] = (float)((seed >> 16) & 0x7fff) / 32768.0f;
        }
        ASSERT(db_add_vector_with_metadata(db, v, dim, "category", cats[i % 4]) == 0, "add vector");
    }
    float q[8] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    GV_SearchResult res[10];
    int n = db_search_filtered(db, q, k, res, GV_DISTANCE_EUCLIDEAN, "category", "docs");
    ASSERT(n == (int)k, "selective filter still returns k results");
    for (int i = 0; i < n; i++) {
        const char *c = vector_get_metadata(res[i].vector, "category");
        ASSERT(c != NULL && strcmp(c, "docs") == 0, "every hit matches the filter");
        ASSERT(i == 0 || res[i - 1].distance <= res[i].distance, "hits sorted by distance");
    }
    gv_search_results_free(res, (size_t)n);
    db_close(db);
    return 0;
}

static int test_hnsw_range_search(void) {
    GV_Database *db = db_open(NULL, 2, GV_INDEX_TYPE_HNSW);
    if (db == NULL) {
        return 0;
    }
    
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
    ASSERT(n >= 0, "range search found vectors");

    if (n > 0) gv_search_results_free(res, (size_t)n);
    db_close(db);
    return 0;
}

static int test_hnsw_persistence(void) {
    char path[256];
    if (gv_test_make_temp_path(path, sizeof(path), "gv_hnsw_persist", ".bin") != 0) return 0;
    remove(path);

    GV_Database *db = db_open(path, 3, GV_INDEX_TYPE_HNSW);
    if (db == NULL) {
        return 0;
    }

    float v[3] = {1.0f, 2.0f, 3.0f};
    ASSERT(db_add_vector(db, v, 3) == 0, "add vector");
    ASSERT(db_save(db, NULL) == 0, "save database");
    db_close(db);

    GV_Database *db2 = db_open(path, 3, GV_INDEX_TYPE_HNSW);
    ASSERT(db2 != NULL, "reopen database");

    float q[3] = {1.0f, 2.0f, 3.0f};
    GV_SearchResult res[1];
    int n = db_search(db2, q, 1, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n == 1, "search after reload");
    if (n == 1 && res[0].vector != NULL) {
        ASSERT(res[0].distance < 1e-5f, "nearest neighbor is exact match after reload");
    }

    gv_search_results_free(res, (size_t)n);
    db_close(db2);
    remove(path);
    return 0;
}

static int test_hnsw_all_distances(void) {
    GV_Database *db = db_open(NULL, 3, GV_INDEX_TYPE_HNSW);
    if (db == NULL) {
        return 0;
    }
    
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

    db_close(db);
    return 0;
}

static int test_hnsw_non_euclidean_batch_metrics(void) {
    const GV_DistanceType metrics[3] = { GV_DISTANCE_COSINE, GV_DISTANCE_DOT_PRODUCT, GV_DISTANCE_MANHATTAN };
    const size_t dim = 32, n = 300;

    for (size_t mi = 0; mi < 3; ++mi) {
        GV_HNSWConfig config = {0};
        config.M = 16;
        config.efConstruction = 100;
        config.efSearch = 50;
        config.distance_type = metrics[mi];

        GV_Database *db = db_open_with_hnsw_config(NULL, dim, GV_INDEX_TYPE_HNSW, &config);
        if (db == NULL) {
            return 0;
        }

        float v[32];
        for (size_t i = 0; i < n; ++i) {
            for (size_t d = 0; d < dim; ++d) v[d] = (float)rand() / (float)RAND_MAX - 0.5f;
            ASSERT(db_add_vector(db, v, dim) == 0, "non-euclidean batch: add vector");
        }

        float q[32];
        for (size_t d = 0; d < dim; ++d) q[d] = (float)rand() / (float)RAND_MAX - 0.5f;
        GV_SearchResult res[10];
        int got = db_search(db, q, 10, res, metrics[mi]);
        ASSERT(got > 0, "non-euclidean batch: search returned results");
        gv_search_results_free(res, (size_t)got);

        db_close(db);
    }
    return 0;
}

static void free_hits(GV_SearchResult *res, int n) {
    for (int i = 0; i < n; ++i) {
        if (res[i].vector) vector_destroy((GV_Vector *)res[i].vector);
    }
}

static void fill_random(float *v, size_t dim, unsigned int *seed) {
    for (size_t d = 0; d < dim; ++d) {
        *seed = *seed * 1103515245u + 12345u;
        v[d] = (float)((*seed >> 8) & 0xFFFF) / 65535.0f - 0.5f;
    }
}

/** Deleted rows, including the entry point, stay deleted after save/load. */
static int test_hnsw_deletes_survive_reload(void) {
    const size_t dim = 8, n = 60;
    char path[256];
    if (gv_test_make_temp_path(path, sizeof(path), "gv_hnsw_tomb", ".bin") != 0) return 0;
    GV_HNSWConfig cfg = {0};
    cfg.M = 8;
    void *idx = gv_hnsw_create(dim, &cfg, NULL);
    ASSERT(idx != NULL, "tomb: create");
    float vecs[60][8];
    unsigned int seed = 7;
    for (size_t i = 0; i < n; ++i) {
        fill_random(vecs[i], dim, &seed);
        ASSERT(gv_hnsw_insert_raw(idx, vecs[i], dim) == 0, "tomb: insert");
    }
    for (size_t i = 0; i <= 3; ++i) ASSERT(gv_hnsw_delete_by_vector_index(idx, i) == 0, "tomb: delete rows 0..3");

    FILE *f = fopen(path, "wb");
    ASSERT(f != NULL, "tomb: open for write");
    ASSERT(gv_hnsw_save(idx, f, 7) == 0, "tomb: save");
    fclose(f);
    gv_hnsw_destroy(idx);

    void *loaded = NULL;
    f = fopen(path, "rb");
    ASSERT(f != NULL, "tomb: open for read");
    ASSERT(gv_hnsw_load(&loaded, f, dim, 7, NULL) == 0, "tomb: load");
    fclose(f);
    remove(path);

    GV_Vector q = {.dimension = dim, .data = vecs[3], .metadata = NULL};
    GV_SearchResult res[10];
    int got = gv_hnsw_search(loaded, &q, 10, res, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(got > 0, "tomb: search after reload returns live rows");
    for (int i = 0; i < got; ++i) ASSERT(res[i].id > 3, "tomb: deleted rows stay deleted after reload");
    free_hits(res, got);
    ASSERT(gv_hnsw_delete_by_vector_index(loaded, 3) != 0, "tomb: row 3 already deleted after reload");
    gv_hnsw_destroy(loaded);
    return 0;
}

/** Legacy (pre-magic) sections still load. */
static int test_hnsw_legacy_format_loads(void) {
    const size_t dim = 4;
    char path[256];
    if (gv_test_make_temp_path(path, sizeof(path), "gv_hnsw_legacy", ".bin") != 0) return 0;
    void *idx = gv_hnsw_create(dim, NULL, NULL);
    ASSERT(idx != NULL, "legacy: create");
    float v[4] = {1, 2, 3, 4}, w[4] = {4, 3, 2, 1};
    ASSERT(gv_hnsw_insert_raw(idx, v, dim) == 0 && gv_hnsw_insert_raw(idx, w, dim) == 0, "legacy: insert");
    FILE *f = fopen(path, "wb");
    ASSERT(f != NULL, "legacy: open");
    ASSERT(gv_hnsw_save(idx, f, 6) == 0, "legacy: save v6");
    fclose(f);
    gv_hnsw_destroy(idx);
    void *loaded = NULL;
    f = fopen(path, "rb");
    ASSERT(f != NULL, "legacy: reopen");
    ASSERT(gv_hnsw_load(&loaded, f, dim, 6, NULL) == 0, "legacy: load v6");
    fclose(f);
    remove(path);
    ASSERT(gv_hnsw_count(loaded) == 2, "legacy: count");
    gv_hnsw_destroy(loaded);
    return 0;
}

/** Loader must reject out-of-range M and node counts instead of allocating/overflowing. */
static int test_hnsw_loader_rejects_bad_header(void) {
    char path[256];
    if (gv_test_make_temp_path(path, sizeof(path), "gv_hnsw_bad", ".bin") != 0) return 0;
    const uint32_t hdr_m[2][6] = {{0x57534E48u, 2u, 100000u, 200u, 50u, 16u},
                                  {0x57534E48u, 2u, 16u, 200u, 50u, 16u}};
    const uint64_t counts[2] = {1, (uint64_t)1 << 40};
    for (int t = 0; t < 2; ++t) {
        FILE *f = fopen(path, "wb");
        ASSERT(f != NULL, "bad: open");
        fwrite(hdr_m[t], sizeof(uint32_t), 6, f);
        uint64_t ep = 0;
        fwrite(&counts[t], sizeof(uint64_t), 1, f);
        fwrite(&ep, sizeof(uint64_t), 1, f);
        uint32_t tail[5] = {0, 0, 1, 0, 0};
        fwrite(tail, sizeof(uint32_t), 5, f);
        fclose(f);
        void *loaded = NULL;
        f = fopen(path, "rb");
        ASSERT(f != NULL, "bad: reopen");
        ASSERT(gv_hnsw_load(&loaded, f, 4, 7, NULL) != 0, "bad: loader rejects corrupt header");
        ASSERT(loaded == NULL, "bad: no index on failure");
        fclose(f);
    }
    remove(path);
    return 0;
}

/** Public EUCLIDEAN distances are true L2 (not squared), and range compares in those units. */
static int test_hnsw_euclidean_sqrt(void) {
    void *idx = gv_hnsw_create(2, NULL, NULL);
    ASSERT(idx != NULL, "sqrt: create");
    float a[2] = {0, 0}, b[2] = {3, 4};
    ASSERT(gv_hnsw_insert_raw(idx, a, 2) == 0 && gv_hnsw_insert_raw(idx, b, 2) == 0, "sqrt: insert");
    GV_Vector q = {.dimension = 2, .data = a, .metadata = NULL};
    GV_SearchResult res[2];
    int got = gv_hnsw_search(idx, &q, 2, res, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(got == 2, "sqrt: two hits");
    ASSERT(fabsf(res[1].distance - 5.0f) < 1e-4f, "sqrt: distance is 5, not 25");
    free_hits(res, got);
    got = gv_hnsw_range_search(idx, &q, 4.9f, res, 2, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(got == 1, "sqrt: radius 4.9 excludes the point at 5");
    free_hits(res, got);
    got = gv_hnsw_range_search(idx, &q, 5.0f, res, 2, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(got == 2, "sqrt: radius 5 includes it");
    free_hits(res, got);
    gv_hnsw_destroy(idx);
    return 0;
}

/** DOT_PRODUCT distances are negative and must still be returned (and a negative radius accepted). */
static int test_hnsw_dot_product_negative(void) {
    GV_HNSWConfig cfg = {0};
    cfg.distance_type = GV_DISTANCE_DOT_PRODUCT;
    void *idx = gv_hnsw_create(2, &cfg, NULL);
    ASSERT(idx != NULL, "dot: create");
    float a[2] = {1, 1}, b[2] = {2, 2};
    ASSERT(gv_hnsw_insert_raw(idx, a, 2) == 0 && gv_hnsw_insert_raw(idx, b, 2) == 0, "dot: insert");
    GV_Vector q = {.dimension = 2, .data = a, .metadata = NULL};
    GV_SearchResult res[2];
    int got = gv_hnsw_search(idx, &q, 2, res, GV_DISTANCE_DOT_PRODUCT, NULL, NULL);
    ASSERT(got == 2, "dot: both hits returned");
    ASSERT(res[0].distance < 0.0f && res[0].id == 1, "dot: best hit has the most negative distance");
    free_hits(res, got);
    got = gv_hnsw_range_search(idx, &q, -3.0f, res, 2, GV_DISTANCE_DOT_PRODUCT, NULL, NULL);
    ASSERT(got == 1 && res[0].id == 1, "dot: negative radius keeps only -4");
    free_hits(res, got);
    gv_hnsw_destroy(idx);
    return 0;
}

/** An updated node is reachable from its new neighbourhood. */
static int test_hnsw_update_relinks(void) {
    const size_t dim = 8, n = 300;
    GV_HNSWConfig cfg = {0};
    cfg.M = 8;
    cfg.efSearch = 64;
    void *idx = gv_hnsw_create(dim, &cfg, NULL);
    ASSERT(idx != NULL, "update: create");
    float v[8];
    unsigned int seed = 11;
    for (size_t i = 0; i < n; ++i) {
        fill_random(v, dim, &seed);
        if (i >= 250) for (size_t d = 0; d < dim; ++d) v[d] += 20.0f;
        ASSERT(gv_hnsw_insert_raw(idx, v, dim) == 0, "update: insert");
    }
    float moved[8];
    for (size_t d = 0; d < dim; ++d) moved[d] = 20.0f + 0.01f * (float)d;
    ASSERT(gv_hnsw_update_by_vector_index(idx, 5, moved, dim) == 0, "update: move row 5 into the probe cluster");
    GV_Vector q = {.dimension = dim, .data = moved, .metadata = NULL};
    GV_SearchResult res[1];
    int got = gv_hnsw_search(idx, &q, 1, res, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(got == 1 && res[0].id == 5 && res[0].distance < 1e-4f, "update: moved row is found at its new location");
    free_hits(res, got);
    gv_hnsw_destroy(idx);
    return 0;
}

/** M above the old silent clamp of 32 is honoured. */
static int test_hnsw_large_m_and_filtered_metric(void) {
    GV_HNSWConfig cfg = {0};
    cfg.M = 64;
    cfg.distance_type = GV_DISTANCE_COSINE;
    void *idx = gv_hnsw_create(2, &cfg, NULL);
    ASSERT(idx != NULL, "bigM: create");
    GV_HNSWConfig got_cfg;
    ASSERT(gv_hnsw_get_config(idx, &got_cfg) == 0 && got_cfg.M == 64, "bigM: M=64 kept");
    float a[2] = {1, 0}, b[2] = {10, 0};
    ASSERT(gv_hnsw_insert_raw(idx, a, 2) == 0 && gv_hnsw_insert_raw(idx, b, 2) == 0, "bigM: insert");
    GV_HNSWFilteredConfig fc = {.k = 2, .distance_type = GV_DISTANCE_EUCLIDEAN, .ef_search = 16};
    GV_SearchResult res[2];
    int got = gv_hnsw_search_filtered(idx, a, 2, 2, NULL, res, &fc);
    ASSERT(got == 2 && fabsf(res[1].distance - 9.0f) < 1e-4f, "bigM: explicit EUCLIDEAN honoured on a cosine index");
    free_hits(res, got);
    fc.distance_type = GV_HNSW_FILTER_INDEX_METRIC;
    got = gv_hnsw_search_filtered(idx, a, 2, 2, NULL, res, &fc);
    ASSERT(got == 2 && res[1].distance < 1e-4f, "bigM: index metric (cosine) used by sentinel");
    free_hits(res, got);
    gv_hnsw_destroy(idx);
    return 0;
}

/** Binary-quant search must return exact-metric distances, not Hamming counts. */
static int test_hnsw_binary_quant_exact_distances(void) {
    GV_HNSWConfig cfg = {0};
    cfg.use_binary_quant = 1;
    void *idx = gv_hnsw_create(4, &cfg, NULL);
    ASSERT(idx != NULL, "bq: create");
    float a[4] = {1, 1, 1, 1}, b[4] = {1, 1, 1, 3};
    ASSERT(gv_hnsw_insert_raw(idx, a, 4) == 0 && gv_hnsw_insert_raw(idx, b, 4) == 0, "bq: insert");
    GV_Vector q = {.dimension = 4, .data = a, .metadata = NULL};
    GV_SearchResult res[2];
    int got = gv_hnsw_search(idx, &q, 2, res, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(got == 2 && fabsf(res[1].distance - 2.0f) < 1e-4f, "bq: second hit has exact L2 distance 2");
    free_hits(res, got);
    gv_hnsw_destroy(idx);
    return 0;
}

/** Save/load keeps storage row ids even when a row has no graph node (gap left by a failed insert). */
static int test_hnsw_save_load_keeps_ids(void) {
    const size_t dim = 4;
    char path[256];
    if (gv_test_make_temp_path(path, sizeof(path), "gv_hnsw_ids", ".bin") != 0) return 0;
    GV_SoAStorage *st = soa_storage_create(dim, 16);
    ASSERT(st != NULL, "ids: storage");
    void *idx = gv_hnsw_create(dim, NULL, st);
    ASSERT(idx != NULL, "ids: create");
    float rows[5][4] = {{1, 0, 0, 0}, {9, 9, 9, 9}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
    ASSERT(gv_hnsw_insert_raw(idx, rows[0], dim) == 0, "ids: insert row 0");
    size_t gap = soa_storage_add(st, rows[1], NULL);
    ASSERT(gap == 1 && soa_storage_mark_deleted(st, gap) == 0, "ids: nodeless tombstoned row 1");
    for (size_t i = 2; i < 5; ++i) ASSERT(gv_hnsw_insert_raw(idx, rows[i], dim) == 0, "ids: insert");

    FILE *f = fopen(path, "wb");
    ASSERT(f != NULL, "ids: open");
    ASSERT(gv_hnsw_save(idx, f, 7) == 0, "ids: save");
    fclose(f);
    gv_hnsw_destroy(idx);
    soa_storage_destroy(st);

    GV_SoAStorage *st2 = soa_storage_create(dim, 16);
    ASSERT(st2 != NULL, "ids: storage 2");
    void *loaded = NULL;
    f = fopen(path, "rb");
    ASSERT(f != NULL, "ids: reopen");
    ASSERT(gv_hnsw_load(&loaded, f, dim, 7, st2) == 0, "ids: load");
    fclose(f);
    remove(path);
    ASSERT(soa_storage_count(st2) == 5, "ids: row count restored");
    ASSERT(soa_storage_is_deleted(st2, 1) == 1, "ids: gap row stays deleted");

    for (size_t i = 2; i < 5; ++i) {
        GV_Vector q = {.dimension = dim, .data = rows[i], .metadata = NULL};
        GV_SearchResult res[1];
        int got = gv_hnsw_search(loaded, &q, 1, res, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
        ASSERT(got == 1 && res[0].id == i && res[0].distance < 1e-5f, "ids: row keeps its id");
        free_hits(res, got);
        got = gv_hnsw_search_ids(loaded, rows[i], dim, 1, 0, GV_DISTANCE_EUCLIDEAN, NULL, res);
        ASSERT(got == 1 && res[0].id == i && res[0].vector == NULL, "ids: ids-only search");
    }
    ASSERT(gv_hnsw_delete_by_vector_index(loaded, 3) == 0, "ids: delete by original id");
    gv_hnsw_destroy(loaded);
    soa_storage_destroy(st2);
    return 0;
}

/** @brief Load @p path through a real file (mmap) or a memory stream (copy fallback). */
static void *load_fmt4(const char *path, const char *buf, size_t len, size_t dim, GV_SoAStorage *st) {
    FILE *f = buf ? gv_test_memstream(buf, len) : fopen(path, "rb");
    if (!f) return NULL;
    void *idx = NULL;
    if (gv_hnsw_load(&idx, f, dim, 7, st) != 0) idx = NULL;
    fclose(f);
    return idx;
}

/** Format 4 round trip across several storage segments, via mmap and via the copy fallback. */
static int test_hnsw_format4_mapped_and_copied(void) {
    const size_t dim = 1024, n = 5000;
    char path[256];
    if (gv_test_make_temp_path(path, sizeof(path), "gv_hnsw_fmt4", ".bin") != 0) return 0;
    GV_HNSWConfig cfg = {0};
    cfg.M = 8;
    cfg.efConstruction = 32;
    GV_SoAStorage *st = soa_storage_create(dim, 0);
    void *idx = gv_hnsw_create(dim, &cfg, st);
    ASSERT(st && idx, "fmt4: create");
    float *v = (float *)malloc(n * dim * sizeof(float));
    ASSERT(v != NULL, "fmt4: alloc");
    unsigned int seed = 3;
    for (size_t i = 0; i < n; ++i) {
        fill_random(v + i * dim, dim, &seed);
        GV_Vector gv = {.dimension = dim, .data = v + i * dim, .metadata = NULL};
        char val[32];
        snprintf(val, sizeof(val), "r%zu", i);
        if (i % 7 == 0) ASSERT(vector_set_metadata(&gv, "tag", val) == 0, "fmt4: metadata");
        if (i % 7 == 0) ASSERT(vector_set_metadata(&gv, "k2", "x") == 0, "fmt4: metadata 2");
        ASSERT(gv_hnsw_insert(idx, &gv) == 0, "fmt4: insert");
    }
    for (size_t i = 10; i < 20; ++i) ASSERT(gv_hnsw_delete_by_vector_index(idx, i) == 0, "fmt4: delete");

    FILE *f = fopen(path, "wb");
    ASSERT(f != NULL, "fmt4: open");
    ASSERT(gv_hnsw_save(idx, f, 7) == 0, "fmt4: save");
    fclose(f);
    f = fopen(path, "rb");
    ASSERT(f != NULL, "fmt4: reopen");
    fseek(f, 0, SEEK_END);
    size_t len = (size_t)ftell(f);
    rewind(f);
    char *buf = (char *)malloc(len);
    ASSERT(buf && fread(buf, 1, len, f) == len, "fmt4: slurp");
    fclose(f);

    for (int mode = 0; mode < 2; ++mode) {
        GV_SoAStorage *st2 = soa_storage_create(dim, 0);
        void *loaded = load_fmt4(path, mode ? buf : NULL, len, dim, st2);
        ASSERT(loaded != NULL, "fmt4: load");
        ASSERT(soa_storage_count(st2) == n, "fmt4: rows restored");
        for (size_t i = 0; i < n; i += 97)
            ASSERT(memcmp(soa_storage_get_data(st2, i), v + i * dim, dim * sizeof(float)) == 0, "fmt4: row bytes");
        for (size_t i = 0; i < n; i += 7) {
            GV_Vector mv = {.dimension = dim, .metadata = soa_storage_get_metadata(st2, i)};
            char val[32];
            snprintf(val, sizeof(val), "r%zu", i);
            const char *tag = vector_get_metadata(&mv, "tag");
            ASSERT(tag && strcmp(tag, val) == 0 && vector_get_metadata(&mv, "k2"), "fmt4: metadata restored");
        }
        ASSERT(soa_storage_get_metadata(st2, 1) == NULL, "fmt4: rows without metadata stay bare");
        for (size_t i = 0; i < n; i += 211) {
            GV_Vector q = {.dimension = dim, .data = v + i * dim, .metadata = NULL};
            GV_SearchResult res[5], want[5];
            int got = gv_hnsw_search(loaded, &q, 5, res, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
            int exp = gv_hnsw_search(idx, &q, 5, want, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
            ASSERT(got == 5 && exp == 5, "fmt4: search");
            for (int r = 0; r < 5; ++r)
                ASSERT(res[r].id == want[r].id && res[r].distance == want[r].distance, "fmt4: same hits as before save");
            free_hits(res, got);
            free_hits(want, exp);
        }
        ASSERT(gv_hnsw_delete_by_vector_index(loaded, 15) != 0, "fmt4: tombstone kept");
        ASSERT(gv_hnsw_update_by_vector_index(loaded, 4000, v, dim) == 0, "fmt4: update a loaded row");
        ASSERT(memcmp(soa_storage_get_data(st2, 4000), v, dim * sizeof(float)) == 0, "fmt4: update visible");
        float extra[1024];
        fill_random(extra, dim, &seed);
        ASSERT(gv_hnsw_insert_raw(loaded, extra, dim) == 0, "fmt4: insert after load");
        ASSERT(soa_storage_count(st2) == n + 1, "fmt4: append after loaded rows");
        gv_hnsw_destroy(loaded);
        soa_storage_destroy(st2);
    }

    GV_SoAStorage *st3 = soa_storage_create(dim, 0);
    void *again = load_fmt4(path, NULL, 0, dim, st3);
    ASSERT(again != NULL, "fmt4: reload after private writes");
    ASSERT(memcmp(soa_storage_get_data(st3, 4000), v + 4000 * dim, dim * sizeof(float)) == 0,
           "fmt4: writes to a mapped row never reach the file");
    gv_hnsw_destroy(again);
    soa_storage_destroy(st3);

    remove(path);
    free(buf);
    free(v);
    gv_hnsw_destroy(idx);
    soa_storage_destroy(st);
    return 0;
}

/** @brief Walk on 8-bit codes under @p metric: recall against floats, exact distances, reload, update and insert. */
static int test_hnsw_sq8(GV_DistanceType metric) {
    enum { DIM = 96, N = 6000, NQ = 40, K = 10, CL = 20 };
    float *rows = (float *)malloc(sizeof(float) * N * DIM);
    float *cent = (float *)malloc(sizeof(float) * CL * DIM);
    float *qs = (float *)malloc(sizeof(float) * NQ * DIM);
    float *unit = (float *)malloc(sizeof(float) * (N + NQ) * DIM), *unit_qs = unit + N * DIM;
    int cosine = metric == GV_DISTANCE_COSINE;
    ASSERT(rows && cent && qs && unit, "sq8: alloc");
    unsigned int seed = 11;
    fill_random(cent, CL * DIM, &seed);
    for (size_t i = 0; i < N; ++i) {
        fill_random(rows + i * DIM, DIM, &seed);
        for (size_t j = 0; j < DIM; ++j) rows[i * DIM + j] = cent[(i % CL) * DIM + j] + 0.2f * rows[i * DIM + j];
    }
    for (size_t q = 0; q < NQ; ++q) {
        fill_random(qs + q * DIM, DIM, &seed);
        for (size_t j = 0; j < DIM; ++j) qs[q * DIM + j] = rows[(q * 131) * DIM + j] + 0.05f * qs[q * DIM + j];
    }
    for (size_t i = 0; i < N + NQ; ++i) {
        float *v = i < N ? rows + i * DIM : qs + (i - N) * DIM, len2 = 0.0f;
        for (size_t j = 0; j < DIM; ++j) len2 += v[j] * v[j];
        for (size_t j = 0; j < DIM; ++j) {
            unit[i * DIM + j] = cosine ? v[j] / sqrtf(len2) : v[j];
            if (cosine) v[j] *= (float)(1 + i % 5);
        }
    }
    double recall[2] = {0, 0};
    int modes[2] = {1, -1};
    char path[256];
    if (gv_test_make_temp_path(path, sizeof(path), "gv_hnsw_sq8", ".bin") != 0) return 0;
    for (int m = 0; m < 2; ++m) {
        GV_SoAStorage *st = soa_storage_create(DIM, N);
        for (size_t i = 0; i < N; ++i) ASSERT(soa_storage_add(st, rows + i * DIM, NULL) == i, "sq8: add row");
        GV_HNSWConfig cfg = {0};
        cfg.M = 16;
        cfg.efConstruction = 100;
        cfg.sq8 = modes[m];
        cfg.distance_type = metric;
        void *idx = gv_hnsw_create(DIM, &cfg, st);
        ASSERT(idx != NULL && gv_hnsw_build_parallel(idx, 4) == 0, "sq8: build");
        GV_HNSWConfig got = {0};
        ASSERT(gv_hnsw_get_config(idx, &got) == 0 && got.sq8 == modes[m], "sq8: config round trip");
        size_t hits = 0, ids[NQ][K];
        for (size_t q = 0; q < NQ; ++q) {
            GV_SearchResult r[K];
            size_t truth[K];
            int n = gv_hnsw_search_ids(idx, qs + q * DIM, DIM, K, 64, metric, NULL, r);
            ASSERT(n == K, "sq8: full result list");
            float nearby[K];
            gv_test_nearest_l2(unit, N, DIM, unit_qs + q * DIM, K, nearby, truth);
            for (int a = 0; a < n; ++a) {
                ids[q][a] = r[a].id;
                for (int b = 0; b < K; ++b) hits += r[a].id == truth[b];
            }
            float exact = 0.0f;
            for (size_t j = 0; j < DIM; ++j) {
                float e = unit[r[0].id * DIM + j] - unit_qs[q * DIM + j];
                exact += e * e;
            }
            ASSERT(fabsf(r[0].distance - (cosine ? 0.5f * exact : sqrtf(exact))) < 1e-3f, "sq8: reported distances are exact");
        }
        recall[m] = (double)hits / (NQ * K);
        if (m == 0) {
            FILE *f = fopen(path, "wb");
            ASSERT(f && gv_hnsw_save(idx, f, 7) == 0, "sq8: save");
            fclose(f);
            GV_SoAStorage *st2 = soa_storage_create(DIM, 0);
            void *loaded = load_fmt4(path, NULL, 0, DIM, st2);
            ASSERT(loaded != NULL, "sq8: load");
            for (size_t q = 0; q < NQ; ++q) {
                GV_SearchResult r[K];
                int n = gv_hnsw_search_ids(loaded, qs + q * DIM, DIM, K, 64, metric, NULL, r);
                ASSERT(n == K, "sq8: loaded result count");
                for (int a = 0; a < n; ++a) ASSERT(r[a].id == ids[q][a], "sq8: same hits after reload");
            }
            float probe[DIM];
            for (size_t j = 0; j < DIM; ++j) probe[j] = rows[4000 * DIM + j] + 0.01f;
            ASSERT(gv_hnsw_update_by_vector_index(loaded, 17, probe, DIM) == 0, "sq8: update");
            GV_SearchResult r[K];
            ASSERT(gv_hnsw_search_ids(loaded, probe, DIM, 1, 64, metric, NULL, r) == 1 &&
                   r[0].id == 17 && r[0].distance < 1e-4f, "sq8: updated row found by its new vector");
            for (size_t j = 0; j < DIM; ++j) probe[j] = rows[2500 * DIM + j] - 0.01f;
            ASSERT(gv_hnsw_insert_raw(loaded, probe, DIM) == 0, "sq8: insert after load");
            ASSERT(gv_hnsw_search_ids(loaded, probe, DIM, 1, 64, metric, NULL, r) == 1 &&
                   r[0].id == N && r[0].distance < 1e-4f, "sq8: inserted row found");
            gv_hnsw_destroy(loaded);
            soa_storage_destroy(st2);
            remove(path);
        }
        gv_hnsw_destroy(idx);
        soa_storage_destroy(st);
    }
    ASSERT(recall[0] >= 0.9 && recall[0] >= recall[1] - 0.05, "sq8: recall holds against the float graph");
    free(rows);
    free(cent);
    free(qs);
    free(unit);
    return 0;
}

/** @brief The code-to-code kernel equals a plain loop at every tail length and at the largest differences. */
static int test_hnsw_code_kernel(void) {
    static const size_t dims[] = {1, 15, 16, 31, 32, 33, 64, 100, 768, 1537};
    uint8_t *q = malloc(1537), *c = malloc(5 * 1537);
    ASSERT(q && c, "code kernel: alloc");
    for (size_t d = 0; d < sizeof(dims) / sizeof(dims[0]); ++d) {
        for (int extreme = 0; extreme < 2; ++extreme) {
            const uint8_t *codes[5];
            float out[5];
            for (size_t j = 0; j < dims[d]; ++j) q[j] = extreme ? 127 : (uint8_t)(rand() & 127);
            for (size_t j = 0; j < 5 * dims[d]; ++j) c[j] = extreme ? 0 : (uint8_t)(rand() & 127);
            for (size_t k = 0; k < 5; ++k) codes[k] = c + k * dims[d];
            gv_sq8_int_kernel()(q, 0.5f, codes, 5, dims[d], out);
            for (size_t k = 0; k < 5; ++k) {
                double want = 0.0;
                for (size_t j = 0; j < dims[d]; ++j) want += 0.5 * (q[j] - codes[k][j]) * (q[j] - codes[k][j]);
                ASSERT(fabs(out[k] - want) <= 1e-6 * want + 1e-6, "code kernel: matches the plain sum");
            }
        }
    }
    free(q);
    free(c);
    return 0;
}

/** @brief Recall holds when one dimension dwarfs the rest and when rows crowd closer together than a code step. */
static int test_hnsw_code_shapes(void) {
    enum { DIM = 96, N = 6000, K = 10, NQ = 40, CROWD = 60 };
    float *rows = malloc(sizeof(float) * N * DIM);
    ASSERT(rows, "code shapes: alloc");
    for (int shape = 0; shape < 2; ++shape) {
        for (size_t i = 0; i < N; ++i) {
            const float *nearby = rows + (i - i % CROWD) * DIM;
            for (size_t j = 0; j < DIM; ++j) {
                float x = (float)rand() / (float)RAND_MAX - 0.5f;
                if (shape == 0) x *= j == 3 ? 5000.0f : 1.0f;
                else if (i % CROWD) x = nearby[j] + 1e-4f * x;
                rows[i * DIM + j] = x;
            }
        }
        GV_SoAStorage *st = soa_storage_create(DIM, N);
        for (size_t i = 0; i < N; ++i) ASSERT(soa_storage_add(st, rows + i * DIM, NULL) == i, "code shapes: add row");
        int found[2] = {0, 0};
        for (int floats = 0; floats < 2; ++floats) {
            GV_HNSWConfig cfg = {.M = 16, .efConstruction = 200, .efSearch = 50, .maxLevel = 16, .sq8 = floats ? -1 : 1};
            void *idx = gv_hnsw_create(DIM, &cfg, st);
            ASSERT(idx && gv_hnsw_build_parallel(idx, 1) == 0, "code shapes: build");
            for (size_t q = 0; q < NQ; ++q) {
                const float *x = rows + q * (N / NQ) * DIM;
                GV_SearchResult r[K];
                float best[K];
                for (size_t k = 0; k < K; ++k) best[k] = INFINITY;
                for (size_t i = 0; i < N; ++i) {
                    float d = gv_distance_raw(x, rows + i * DIM, DIM, GV_DISTANCE_EUCLIDEAN);
                    for (size_t k = 0; k < K; ++k) {
                        if (d < best[k]) { float t = best[k]; best[k] = d; d = t; }
                    }
                }
                int n = gv_hnsw_search_ids(idx, x, DIM, K, 200, GV_DISTANCE_EUCLIDEAN, NULL, r);
                ASSERT(n == K, "code shapes: full result list");
                for (int a = 0; a < n; ++a) found[floats] += r[a].distance <= best[K - 1] * 1.0001f + 1e-6f;
            }
            char path[512];
            if (!floats && gv_test_make_temp_path(path, sizeof(path), "gv_hnsw_shapes", ".bin") == 0) {
                GV_SearchResult r1[K], r2[K];
                GV_SoAStorage *st2 = soa_storage_create(DIM, 0);
                void *loaded = NULL;
                FILE *f = fopen(path, "wb");
                ASSERT(f && gv_hnsw_save(idx, f, 7) == 0 && fclose(f) == 0, "code shapes: save");
                f = fopen(path, "rb");
                ASSERT(f && gv_hnsw_load(&loaded, f, DIM, 7, st2) == 0, "code shapes: load");
                fclose(f);
                ASSERT(gv_hnsw_search_ids(idx, rows, DIM, K, 64, GV_DISTANCE_EUCLIDEAN, NULL, r1) == K &&
                       gv_hnsw_search_ids(loaded, rows, DIM, K, 64, GV_DISTANCE_EUCLIDEAN, NULL, r2) == K, "code shapes: reload finds");
                for (int a = 0; a < K; ++a) ASSERT(r1[a].id == r2[a].id, "code shapes: same hits after reload");
                gv_hnsw_destroy(loaded);
                soa_storage_destroy(st2);

                GV_PfWriter w;
                f = fopen(path, "wb");
                ASSERT(f && gv_pfw_open(&w, f) == 0 && gv_hnsw_save_sections(idx, &w) == 0 && gv_pfw_finish(&w) == 0 &&
                       fclose(f) == 0, "code shapes: save sections");
                f = fopen(path, "rb");
                GV_PageFile *pf = f ? gv_pf_open(f, path) : NULL;
                st2 = soa_storage_create(DIM, 0);
                ASSERT(pf && gv_hnsw_load_sections(&loaded, pf, DIM, st2) == 0, "code shapes: map sections");
                gv_pf_opened(pf, 0);
                fclose(f);
                const GV_HNSWIndex *a0 = idx, *b0 = loaded;
                ASSERT((a0->sq_step2 > 0.0f) == (shape == 1), "code shapes: only even ranges share a step");
                ASSERT(b0->sq_ready && b0->sq_step2 == a0->sq_step2 && b0->sq_noise == a0->sq_noise,
                       "code shapes: mapped codes keep their shape");
                ASSERT(gv_hnsw_search_ids(loaded, rows, DIM, K, 64, GV_DISTANCE_EUCLIDEAN, NULL, r2) == K, "code shapes: mapped finds");
                for (int a = 0; a < K; ++a) ASSERT(r1[a].id == r2[a].id, "code shapes: same hits after mapping");
                gv_hnsw_destroy(loaded);
                soa_storage_destroy(st2);
                gv_pf_unref(pf);
                remove(path);
            }
            gv_hnsw_destroy(idx);
        }
        printf("  code shape %d: hits %d, on floats %d of %d\n", shape, found[0], found[1], NQ * K);
        ASSERT(found[0] >= found[1] - NQ * K / 7, "code shapes: recall");
        soa_storage_destroy(st);
    }
    free(rows);
    return 0;
}

int main(void) {
    int rc = 0;
    rc |= test_hnsw_basic_insert_search();
    rc |= test_hnsw_config();
    rc |= test_hnsw_large_dataset();
    rc |= test_hnsw_filtered_search();
    rc |= test_hnsw_filtered_fills_k();
    rc |= test_hnsw_range_search();
    rc |= test_hnsw_persistence();
    rc |= test_hnsw_format4_mapped_and_copied();
    rc |= test_hnsw_all_distances();
    rc |= test_hnsw_non_euclidean_batch_metrics();
    rc |= test_hnsw_deletes_survive_reload();
    rc |= test_hnsw_legacy_format_loads();
    rc |= test_hnsw_loader_rejects_bad_header();
    rc |= test_hnsw_euclidean_sqrt();
    rc |= test_hnsw_dot_product_negative();
    rc |= test_hnsw_update_relinks();
    rc |= test_hnsw_large_m_and_filtered_metric();
    rc |= test_hnsw_binary_quant_exact_distances();
    rc |= test_hnsw_save_load_keeps_ids();
    rc |= test_hnsw_sq8(GV_DISTANCE_EUCLIDEAN);
    rc |= test_hnsw_sq8(GV_DISTANCE_COSINE);
    rc |= test_hnsw_code_kernel();
    rc |= test_hnsw_code_shapes();
    return rc;
}

