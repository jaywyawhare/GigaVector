/**
 * test_diskann_disk.c - disk-backed DiskANN build/save/reload/search.
 *
 * Unlike test_diskann.c (which only uses in-memory data_path=NULL), this test
 * sets config.data_path to a real on-disk file so the on-disk vector storage
 * path is exercised, then saves the index, reloads it from the snapshot, and
 * searches the reloaded index. Uses tests/test_tmp.h for all temp paths and
 * cleans up fully.
 */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "index/diskann.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { \
    if (!(cond)) { fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, msg); return -1; } \
} while (0)

#define DIM 8
#define BUILD_COUNT 128

static void fill_vector(float *vec, size_t dim, float seed) {
    for (size_t i = 0; i < dim; i++) {
        vec[i] = sinf(seed + (float)i * 0.5f);
    }
}

static void generate_batch(float *data, size_t count, size_t dim) {
    for (size_t i = 0; i < count; i++) {
        fill_vector(&data[i * dim], dim, (float)i);
    }
}

static int test_diskann_disk_roundtrip(void) {
    char dir[512];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_diskann_disk") == 0, "mkdtemp");

    char data_path[640];
    int n = snprintf(data_path, sizeof(data_path), "%s/vectors.bin", dir);
    ASSERT(n > 0 && (size_t)n < sizeof(data_path), "data_path fits");

    char snap_path[512];
    int fd = gv_test_mkstemp(snap_path, sizeof(snap_path), "gv_diskann_snap");
    ASSERT(fd >= 0, "mkstemp snap");
    close(fd);
    unlink(snap_path);

    GV_DiskANNConfig config;
    diskann_config_init(&config);
    config.data_path = data_path;
    config.cache_size_mb = 4;

    GV_DiskANNIndex *idx = diskann_create(DIM, &config);
    ASSERT(idx != NULL, "create (disk-backed)");

    float data[BUILD_COUNT * DIM];
    generate_batch(data, BUILD_COUNT, DIM);
    ASSERT(diskann_build(idx, data, BUILD_COUNT, DIM) == 0, "build");
    ASSERT(diskann_count(idx) == BUILD_COUNT, "count after build");

    float query[DIM];
    fill_vector(query, DIM, 3.0f);
    GV_DiskANNResult before[5];
    memset(before, 0, sizeof(before));
    int nbefore = diskann_search(idx, query, DIM, 5, before);
    ASSERT(nbefore > 0, "search before save");

    ASSERT(diskann_save(idx, snap_path) == 0, "save");
    diskann_destroy(idx);

    GV_DiskANNConfig lconfig;
    diskann_config_init(&lconfig);
    lconfig.data_path = data_path;
    lconfig.cache_size_mb = 4;
    GV_DiskANNIndex *loaded = diskann_load(snap_path, &lconfig);
    ASSERT(loaded != NULL, "load");
    ASSERT(diskann_count(loaded) == BUILD_COUNT, "count after reload");

    GV_DiskANNResult after[5];
    memset(after, 0, sizeof(after));
    int nafter = diskann_search(loaded, query, DIM, 5, after);
    ASSERT(nafter > 0, "search after reload");
    ASSERT(after[0].distance >= 0.0f, "distance non-negative");
    ASSERT(before[0].index == after[0].index, "top-1 stable across save/reload");

    diskann_destroy(loaded);

    unlink(snap_path);
    gv_test_rmrf(dir);
    return 0;
}

static int test_diskann_disk_cached_nodes_follow_writes(void) {
    char dir[512], data_path[640];
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_diskann_nodes") == 0, "mkdtemp");
    snprintf(data_path, sizeof(data_path), "%s/vectors.bin", dir);
    GV_DiskANNConfig config;
    diskann_config_init(&config);
    config.data_path = data_path;
    config.graph_on_disk = 1;
    config.cache_size_mb = 4;
    GV_DiskANNIndex *idx = diskann_create(DIM, &config);
    ASSERT(idx != NULL, "create");
    float data[BUILD_COUNT * DIM], q[DIM];
    generate_batch(data, BUILD_COUNT, DIM);
    ASSERT(diskann_build(idx, data, BUILD_COUNT, DIM) == 0, "build");

    GV_DiskANNResult r[5];
    GV_DiskANNStats cold, warm;
    for (size_t i = 0; i < BUILD_COUNT; i++) ASSERT(diskann_search(idx, &data[i * DIM], DIM, 5, r) == 5, "fill the cache");
    ASSERT(diskann_get_stats(idx, &cold) == 0, "stats");
    for (size_t i = 0; i < BUILD_COUNT; i++) ASSERT(diskann_search(idx, &data[i * DIM], DIM, 5, r) == 5, "repeat");
    ASSERT(diskann_get_stats(idx, &warm) == 0, "stats");
    ASSERT(warm.disk_reads == cold.disk_reads, "cached nodes need no disk read");

    for (size_t i = 0; i < DIM; i++) q[i] = 5.0f + (float)i;
    ASSERT(diskann_insert(idx, q, DIM) == 0, "insert after the graph went to disk");
    ASSERT(diskann_search(idx, q, DIM, 5, r) == 5, "search the new row");
    ASSERT(r[0].index == BUILD_COUNT && r[0].distance < 1e-5f, "new back edges are seen, not the cached lists");
    for (size_t i = 0; i < DIM; i++) q[i] += 0.5f;
    ASSERT(diskann_update(idx, BUILD_COUNT, q, DIM) == 0, "update");
    ASSERT(diskann_search(idx, q, DIM, 5, r) == 5, "search the updated row");
    ASSERT(r[0].index == BUILD_COUNT && r[0].distance < 1e-5f, "the updated vector is seen, not the cached one");
    diskann_destroy(idx);
    gv_test_rmrf(dir);
    return 0;
}

int main(void) {
    int rc = 0;
    rc |= test_diskann_disk_cached_nodes_follow_writes();
    rc |= test_diskann_disk_roundtrip();
    if (rc == 0) printf("All DiskANN disk-backed tests PASSED.\n");
    return rc != 0;
}
