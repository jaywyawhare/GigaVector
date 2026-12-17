#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <math.h>
#include <stdint.h>
#include "specialized/embedded.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

#define DIM 4
static int test_config_init(void) {
    GV_EmbeddedConfig cfg;
    memset(&cfg, 0xFF, sizeof(cfg));
    embedded_config_init(&cfg);

    ASSERT(cfg.dimension == 0, "default dimension should be 0 (caller sets it)");
    ASSERT(cfg.index_type == GV_EMBEDDED_INDEX_FLAT, "default index_type should be FLAT");
    ASSERT(cfg.max_vectors == 0, "default max_vectors should be 0 (unlimited)");
    ASSERT(cfg.memory_limit_mb == 64, "default memory_limit_mb should be 64");
    ASSERT(cfg.mmap_storage == 0, "default mmap_storage should be 0");
    ASSERT(cfg.storage_path == NULL, "default storage_path should be NULL");
    ASSERT(cfg.quantize == 0, "default quantize should be 0");
    return 0;
}

static int test_open_close(void) {
    GV_EmbeddedConfig cfg;
    embedded_config_init(&cfg);
    cfg.dimension = DIM;

    GV_EmbeddedDB *db = embedded_open(&cfg);
    ASSERT(db != NULL, "embedded db open");
    ASSERT(embedded_count(db) == 0, "empty db should have count 0");

    embedded_close(db);
    embedded_close(NULL);
    return 0;
}

static int test_add_count(void) {
    GV_EmbeddedConfig cfg;
    embedded_config_init(&cfg);
    cfg.dimension = DIM;

    GV_EmbeddedDB *db = embedded_open(&cfg);
    ASSERT(db != NULL, "db open");

    float v1[DIM] = {1.0f, 0.0f, 0.0f, 0.0f};
    float v2[DIM] = {0.0f, 1.0f, 0.0f, 0.0f};

    int idx1 = embedded_add(db, v1);
    ASSERT(idx1 >= 0, "add v1 should succeed");
    int idx2 = embedded_add(db, v2);
    ASSERT(idx2 >= 0, "add v2 should succeed");
    ASSERT(embedded_count(db) == 2, "count should be 2");

    embedded_close(db);
    return 0;
}

static int test_add_with_id_and_get(void) {
    GV_EmbeddedConfig cfg;
    embedded_config_init(&cfg);
    cfg.dimension = DIM;

    GV_EmbeddedDB *db = embedded_open(&cfg);
    ASSERT(db != NULL, "db open");

    float vec[DIM] = {3.0f, 1.4f, 1.5f, 9.2f};
    int rc = embedded_add_with_id(db, 5, vec);
    ASSERT(rc == 0, "add with id=5 should succeed");

    float out[DIM] = {0};
    rc = embedded_get(db, 5, out);
    ASSERT(rc == 0, "get id=5 should succeed");
    ASSERT(fabsf(out[0] - 3.0f) < 1e-6f, "retrieved vector[0] should match");
    ASSERT(fabsf(out[3] - 9.2f) < 1e-6f, "retrieved vector[3] should match");

    embedded_close(db);
    return 0;
}

static int test_search(void) {
    GV_EmbeddedConfig cfg;
    embedded_config_init(&cfg);
    cfg.dimension = DIM;

    GV_EmbeddedDB *db = embedded_open(&cfg);
    ASSERT(db != NULL, "db open");

    float vectors[5][DIM] = {
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 1.0f},
        {1.0f, 1.0f, 1.0f, 1.0f},
    };
    for (int i = 0; i < 5; i++) {
        embedded_add(db, vectors[i]);
    }

    float query[DIM] = {1.0f, 0.0f, 0.0f, 0.0f};
    GV_EmbeddedResult results[3];
    memset(results, 0, sizeof(results));

    int found = embedded_search(db, query, 3, 0, results);
    ASSERT(found > 0, "search should return at least 1 result");
    ASSERT(results[0].index == 0, "nearest neighbor should be index 0");
    ASSERT(results[0].distance < 0.01f, "distance to exact match should be near 0");

    embedded_close(db);
    return 0;
}

static int test_delete_compact(void) {
    GV_EmbeddedConfig cfg;
    embedded_config_init(&cfg);
    cfg.dimension = DIM;

    GV_EmbeddedDB *db = embedded_open(&cfg);
    ASSERT(db != NULL, "db open");

    float v[DIM] = {1.0f, 2.0f, 3.0f, 4.0f};
    embedded_add(db, v);
    embedded_add(db, v);
    embedded_add(db, v);
    ASSERT(embedded_count(db) == 3, "count should be 3 before delete");

    int rc = embedded_delete(db, 1);
    ASSERT(rc == 0, "delete index 1 should succeed");
    ASSERT(embedded_count(db) == 2, "count should be 2 after delete");

    rc = embedded_compact(db);
    ASSERT(rc == 0, "compact should succeed");

    embedded_close(db);
    return 0;
}

static int test_save_load(void) {
    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "test_embedded", ".bin") == 0,
           "make temp path");
    GV_EmbeddedConfig cfg;
    embedded_config_init(&cfg);
    cfg.dimension = DIM;

    GV_EmbeddedDB *db = embedded_open(&cfg);
    ASSERT(db != NULL, "db open");

    float v[DIM] = {1.0f, 2.0f, 3.0f, 4.0f};
    embedded_add(db, v);
    embedded_add(db, v);

    int rc = embedded_save(db, path);
    ASSERT(rc == 0, "save should succeed");
    embedded_close(db);

    GV_EmbeddedDB *loaded = embedded_load(path);
    ASSERT(loaded != NULL, "load should succeed");
    ASSERT(embedded_count(loaded) == 2, "loaded db should have 2 vectors");

    float out[DIM] = {0};
    rc = embedded_get(loaded, 0, out);
    ASSERT(rc == 0, "get from loaded db should succeed");
    ASSERT(fabsf(out[0] - 1.0f) < 1e-6f, "loaded vector data should match");

    embedded_close(loaded);
    unlink(path);
    return 0;
}

static int test_memory_usage(void) {
    GV_EmbeddedConfig cfg;
    embedded_config_init(&cfg);
    cfg.dimension = DIM;

    GV_EmbeddedDB *db = embedded_open(&cfg);
    ASSERT(db != NULL, "db open");

    size_t mem_before = embedded_memory_usage(db);

    float v[DIM] = {1.0f, 2.0f, 3.0f, 4.0f};
    for (int i = 0; i < 100; i++) {
        embedded_add(db, v);
    }

    size_t mem_after = embedded_memory_usage(db);
    ASSERT(mem_after >= mem_before, "memory usage should not decrease after adding vectors");

    embedded_close(db);
    return 0;
}

static uint64_t emb_test_rng = 0x9E3779B97F4A7C15ULL;

static float emb_test_rand(void) {
    emb_test_rng ^= emb_test_rng << 13;
    emb_test_rng ^= emb_test_rng >> 7;
    emb_test_rng ^= emb_test_rng << 17;
    return (float)(emb_test_rng >> 40) / (float)(1ULL << 24) - 0.5f;
}

static GV_EmbeddedDB *open_typed(size_t dim, int type) {
    GV_EmbeddedConfig cfg;
    embedded_config_init(&cfg);
    cfg.dimension = dim;
    cfg.index_type = type;
    cfg.memory_limit_mb = 256;
    return embedded_open(&cfg);
}

static double hnsw_recall(GV_EmbeddedDB *hnsw, GV_EmbeddedDB *flat, size_t dim, int metric,
                          const float *queries, size_t nq, size_t k) {
    GV_EmbeddedResult got[16], want[16];
    size_t hit = 0, total = 0;
    for (size_t q = 0; q < nq; q++) {
        int ng = embedded_search(hnsw, queries + q * dim, k, metric, got);
        int nw = embedded_search(flat, queries + q * dim, k, metric, want);
        if (ng < 0 || nw < 0) return -1.0;
        for (int i = 0; i < nw; i++) {
            for (int j = 0; j < ng; j++) {
                if (got[j].index == want[i].index) { hit++; break; }
            }
        }
        total += (size_t)nw;
    }
    return total ? (double)hit / (double)total : 0.0;
}

static int test_hnsw_recall(void) {
    enum { N = 3000, D = 16, NQ = 50, K = 10 };
    GV_EmbeddedDB *hnsw = open_typed(D, GV_EMBEDDED_INDEX_HNSW);
    GV_EmbeddedDB *flat = open_typed(D, GV_EMBEDDED_INDEX_FLAT);
    ASSERT(hnsw && flat, "open hnsw and flat");

    float v[D];
    for (int i = 0; i < N; i++) {
        for (int d = 0; d < D; d++) v[d] = emb_test_rand();
        ASSERT(embedded_add(hnsw, v) == i, "hnsw add");
        ASSERT(embedded_add(flat, v) == i, "flat add");
    }
    static float queries[NQ * D];
    for (int i = 0; i < NQ * D; i++) queries[i] = emb_test_rand();

    double r = hnsw_recall(hnsw, flat, D, 0, queries, NQ, K);
    ASSERT(r >= 0.9, "hnsw euclidean recall@10 should be >= 0.9");
    r = hnsw_recall(hnsw, flat, D, 1, queries, NQ, K);
    ASSERT(r >= 0.8, "hnsw cosine recall@10 should be >= 0.8");

    for (int i = 0; i < N; i += 7) {
        ASSERT(embedded_delete(hnsw, (size_t)i) == 0, "hnsw delete");
        ASSERT(embedded_delete(flat, (size_t)i) == 0, "flat delete");
    }
    r = hnsw_recall(hnsw, flat, D, 0, queries, NQ, K);
    ASSERT(r >= 0.9, "hnsw recall after deletes should be >= 0.9");

    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "test_embedded_hnsw", ".bin") == 0, "temp path");
    ASSERT(embedded_save(hnsw, path) == 0, "save hnsw");
    GV_EmbeddedDB *loaded = embedded_load(path);
    unlink(path);
    ASSERT(loaded != NULL, "load hnsw");
    GV_EmbeddedResult a[K], b[K];
    for (int q = 0; q < NQ; q++) {
        int na = embedded_search(hnsw, queries + q * D, K, 0, a);
        int nb = embedded_search(loaded, queries + q * D, K, 0, b);
        ASSERT(na == nb, "loaded graph returns the same count");
        for (int i = 0; i < na; i++) ASSERT(a[i].index == b[i].index, "loaded graph returns the same ids");
    }

    ASSERT(embedded_compact(hnsw) == 0, "compact hnsw");
    ASSERT(embedded_compact(flat) == 0, "compact flat");
    r = hnsw_recall(hnsw, flat, D, 0, queries, NQ, K);
    ASSERT(r >= 0.9, "hnsw recall after compact should be >= 0.9");

    embedded_close(loaded);
    embedded_close(hnsw);
    embedded_close(flat);
    return 0;
}

static int patch_and_load(const char *src, const char *dst, long offset, const void *bytes,
                          size_t len, long truncate_to) {
    FILE *f = fopen(src, "rb");
    if (!f) return -1;
    static unsigned char buf[1 << 16];
    size_t n = fread(buf, 1, sizeof(buf), f);
    fclose(f);
    if (offset >= 0 && (size_t)offset + len <= n) memcpy(buf + offset, bytes, len);
    if (truncate_to >= 0 && (size_t)truncate_to < n) n = (size_t)truncate_to;
    f = fopen(dst, "wb");
    if (!f) return -1;
    fwrite(buf, 1, n, f);
    fclose(f);
    GV_EmbeddedDB *db = embedded_load(dst);
    int loaded = db != NULL;
    embedded_close(db);
    return loaded;
}

static int test_load_rejects_corrupt(void) {
    GV_EmbeddedDB *db = open_typed(DIM, GV_EMBEDDED_INDEX_HNSW);
    ASSERT(db != NULL, "db open");
    float vs[3][DIM] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}};
    for (int i = 0; i < 3; i++) ASSERT(embedded_add(db, vs[i]) == i, "add");

    char good[512], bad[512];
    ASSERT(gv_test_make_temp_path(good, sizeof(good), "test_embedded_good", ".bin") == 0, "temp path");
    ASSERT(gv_test_make_temp_path(bad, sizeof(bad), "test_embedded_bad", ".bin") == 0, "temp path");
    ASSERT(embedded_save(db, good) == 0, "save");
    embedded_close(db);

    /* header 48 bytes, bitmap 1, vectors 48, then M@97 ef@105 entry@113 node0.nc@121 node0.id0@125 */
    const long count_off = 16, m_off = 97, entry_off = 113, id_off = 125;
    uint64_t huge = 0x00FFFFFFFFFFFFFFULL, zero = 0, big_m = 1000, bad_id = 77;
    ASSERT(patch_and_load(good, bad, -1, NULL, 0, -1) == 1, "untouched copy loads");
    ASSERT(patch_and_load(good, bad, count_off, &huge, 8, -1) == 0, "huge count rejected");
    ASSERT(patch_and_load(good, bad, m_off, &zero, 8, -1) == 0, "M == 0 rejected");
    ASSERT(patch_and_load(good, bad, m_off, &big_m, 8, -1) == 0, "oversized M rejected");
    ASSERT(patch_and_load(good, bad, entry_off, &bad_id, 8, -1) == 0, "entry out of range rejected");
    ASSERT(patch_and_load(good, bad, id_off, &bad_id, 8, -1) == 0, "neighbour id out of range rejected");
    ASSERT(patch_and_load(good, bad, -1, NULL, 0, 60) == 0, "truncated vectors rejected");
    ASSERT(patch_and_load(good, bad, -1, NULL, 0, 123) == 0, "truncated graph rejected");

    unlink(good);
    unlink(bad);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"Testing config init...",          test_config_init},
        {"Testing open/close...",           test_open_close},
        {"Testing add/count...",            test_add_count},
        {"Testing add with id and get...",  test_add_with_id_and_get},
        {"Testing search...",               test_search},
        {"Testing delete/compact...",       test_delete_compact},
        {"Testing save/load...",            test_save_load},
        {"Testing memory usage...",         test_memory_usage},
        {"Testing hnsw recall...",          test_hnsw_recall},
        {"Testing corrupt load...",         test_load_rejects_corrupt},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    return passed == n ? 0 : 1;
}
