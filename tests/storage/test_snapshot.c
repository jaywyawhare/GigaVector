#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "storage/snapshot.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static int test_manager_create_destroy(void) {
    GV_SnapshotManager *mgr = snapshot_manager_create(10);
    ASSERT(mgr != NULL, "snapshot_manager_create returned NULL");
    snapshot_manager_destroy(mgr);
    return 0;
}

static int test_create_and_open_snapshot(void) {
    GV_SnapshotManager *mgr = snapshot_manager_create(10);
    ASSERT(mgr != NULL, "create manager");

    float vectors[8] = {1.0f, 2.0f, 3.0f, 4.0f,
                         5.0f, 6.0f, 7.0f, 8.0f};
    uint64_t sid = snapshot_create(mgr, 2, vectors, 4, "test-snap-1");
    ASSERT(sid > 0, "snapshot_create should return nonzero id");

    GV_Snapshot *snap = snapshot_open(mgr, sid);
    ASSERT(snap != NULL, "snapshot_open should return non-NULL");
    ASSERT(snapshot_count(snap) == 2, "snapshot count should be 2");
    ASSERT(snapshot_dimension(snap) == 4, "snapshot dimension should be 4");

    snapshot_close(snap);
    snapshot_manager_destroy(mgr);
    return 0;
}

static int test_snapshot_get_vector(void) {
    GV_SnapshotManager *mgr = snapshot_manager_create(10);
    ASSERT(mgr != NULL, "create manager");

    float vectors[8] = {10.0f, 20.0f, 30.0f, 40.0f,
                         50.0f, 60.0f, 70.0f, 80.0f};
    uint64_t sid = snapshot_create(mgr, 2, vectors, 4, "get-vec-test");
    GV_Snapshot *snap = snapshot_open(mgr, sid);
    ASSERT(snap != NULL, "open snapshot");

    const float *v0 = snapshot_get_vector(snap, 0);
    ASSERT(v0 != NULL, "get_vector(0) should not be NULL");
    ASSERT(v0[0] == 10.0f && v0[3] == 40.0f, "vector 0 data should match");

    const float *v1 = snapshot_get_vector(snap, 1);
    ASSERT(v1 != NULL, "get_vector(1) should not be NULL");
    ASSERT(v1[0] == 50.0f && v1[3] == 80.0f, "vector 1 data should match");

    const float *v2 = snapshot_get_vector(snap, 2);
    ASSERT(v2 == NULL, "get_vector out-of-bounds should return NULL");

    snapshot_close(snap);
    snapshot_manager_destroy(mgr);
    return 0;
}

static int test_vector_outlives_delete(void) {
    GV_SnapshotManager *mgr = snapshot_manager_create(4);
    ASSERT(mgr != NULL, "create manager");
    float a[64], b[64];
    for (int i = 0; i < 64; i++) {
        a[i] = (float)i;
        b[i] = -1.0f;
    }
    uint64_t sid = snapshot_create(mgr, 4, a, 16, "held");
    GV_Snapshot *snap = snapshot_open(mgr, sid);
    ASSERT(snap != NULL, "open snapshot");
    const float *row = snapshot_get_vector(snap, 1);
    ASSERT(row != NULL, "get vector");
    ASSERT(snapshot_delete(mgr, sid) == 0, "delete while open");
    ASSERT(snapshot_get_vector(snap, 1) == NULL, "deleted snapshot hands out nothing new");
    for (int i = 0; i < 4; i++) ASSERT(snapshot_create(mgr, 4, b, 16, "next") > 0, "reuse the memory");
    ASSERT(memcmp(row, a + 16, 16 * sizeof(float)) == 0, "vector intact until the snapshot is closed");
    snapshot_manager_destroy(mgr);
    ASSERT(memcmp(row, a + 16, 16 * sizeof(float)) == 0, "also after the manager is gone");
    snapshot_close(snap);
    return 0;
}

static int test_snapshot_list(void) {
    GV_SnapshotManager *mgr = snapshot_manager_create(10);
    ASSERT(mgr != NULL, "create manager");

    float v1[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float v2[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    snapshot_create(mgr, 1, v1, 4, "snap-a");
    snapshot_create(mgr, 1, v2, 4, "snap-b");

    GV_SnapshotInfo infos[10];
    int count = snapshot_list(mgr, infos, 10);
    ASSERT(count == 2, "should list 2 snapshots");
    ASSERT(infos[0].vector_count == 1, "first snapshot vector_count == 1");
    ASSERT(infos[1].vector_count == 1, "second snapshot vector_count == 1");

    snapshot_manager_destroy(mgr);
    return 0;
}

static int test_snapshot_delete(void) {
    GV_SnapshotManager *mgr = snapshot_manager_create(10);
    ASSERT(mgr != NULL, "create manager");

    float v[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    uint64_t sid = snapshot_create(mgr, 1, v, 4, "to-delete");
    ASSERT(sid > 0, "create snapshot");

    int rc = snapshot_delete(mgr, sid);
    ASSERT(rc == 0, "delete should succeed");

    GV_Snapshot *snap = snapshot_open(mgr, sid);
    ASSERT(snap == NULL, "opening deleted snapshot should return NULL");

    snapshot_manager_destroy(mgr);
    return 0;
}

static int test_snapshot_delete_reclaims(void) {
    GV_SnapshotManager *mgr = snapshot_manager_create(2);
    ASSERT(mgr != NULL, "create manager");
    float v[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    uint64_t keep = snapshot_create(mgr, 1, v, 4, "keep");
    ASSERT(keep > 0, "create kept snapshot");
    for (int i = 0; i < 50; i++) {
        uint64_t sid = snapshot_create(mgr, 1, v, 4, "churn");
        ASSERT(sid > 0, "churn create succeeds after deletes free their slot");
        ASSERT(snapshot_delete(mgr, sid) == 0, "churn delete");
    }
    GV_SnapshotInfo infos[4];
    ASSERT(snapshot_list(mgr, infos, 4) == 1, "only the kept snapshot is listed");
    ASSERT(infos[0].snapshot_id == keep, "kept snapshot id intact");
    GV_Snapshot *snap = snapshot_open(mgr, keep);
    ASSERT(snap != NULL, "kept snapshot still opens");
    const float *row = snapshot_get_vector(snap, 0);
    ASSERT(row != NULL && row[2] == 3.0f, "kept snapshot data intact after compaction");
    snapshot_close(snap);
    snapshot_manager_destroy(mgr);
    return 0;
}

static int test_snapshot_load_truncated(void) {
    GV_SnapshotManager *mgr = snapshot_manager_create(4);
    ASSERT(mgr != NULL, "create manager");
    float v[64];
    for (int i = 0; i < 64; i++) v[i] = (float)i;
    ASSERT(snapshot_create(mgr, 16, v, 4, "trunc") > 0, "create snapshot");
    FILE *tmp = tmpfile();
    ASSERT(tmp != NULL, "tmpfile");
    ASSERT(snapshot_save(mgr, tmp) == 0, "save");
    long full = ftell(tmp);
    rewind(tmp);
    char *bytes = (char *)malloc((size_t)full);
    ASSERT(bytes != NULL && fread(bytes, 1, (size_t)full, tmp) == (size_t)full, "read back");
    fclose(tmp);
    FILE *cut = tmpfile();
    ASSERT(cut != NULL, "tmpfile cut");
    fwrite(bytes, 1, (size_t)full - 8, cut);
    rewind(cut);
    GV_SnapshotManager *loaded = NULL;
    ASSERT(snapshot_load(&loaded, cut) == -1, "truncated float payload rejected without leaking");
    fclose(cut);
    free(bytes);
    snapshot_manager_destroy(mgr);
    return 0;
}

static int test_snapshot_save_load(void) {
    GV_SnapshotManager *mgr = snapshot_manager_create(10);
    ASSERT(mgr != NULL, "create manager");

    float v[4] = {1.5f, 2.5f, 3.5f, 4.5f};
    uint64_t sid = snapshot_create(mgr, 1, v, 4, "persist-test");
    ASSERT(sid > 0, "create snapshot");

    FILE *tmp = tmpfile();
    ASSERT(tmp != NULL, "tmpfile() failed");

    int rc = snapshot_save(mgr, tmp);
    ASSERT(rc == 0, "save should succeed");

    rewind(tmp);

    GV_SnapshotManager *loaded = NULL;
    rc = snapshot_load(&loaded, tmp);
    ASSERT(rc == 0, "load should succeed");
    ASSERT(loaded != NULL, "loaded manager should be non-NULL");

    GV_Snapshot *snap = snapshot_open(loaded, sid);
    ASSERT(snap != NULL, "open loaded snapshot");
    ASSERT(snapshot_count(snap) == 1, "loaded snapshot count == 1");
    const float *vl = snapshot_get_vector(snap, 0);
    ASSERT(vl != NULL, "loaded vector not NULL");
    ASSERT(vl[0] == 1.5f && vl[3] == 4.5f, "loaded data matches");

    snapshot_close(snap);
    snapshot_manager_destroy(loaded);
    snapshot_manager_destroy(mgr);
    fclose(tmp);
    return 0;
}

static int test_snapshot_empty(void) {
    GV_SnapshotManager *mgr = snapshot_manager_create(10);
    ASSERT(mgr != NULL, "create manager");

    uint64_t sid = snapshot_create(mgr, 0, NULL, 4, "empty");
    ASSERT(sid > 0, "empty snapshot should get valid id");

    GV_Snapshot *snap = snapshot_open(mgr, sid);
    ASSERT(snap != NULL, "open empty snapshot");
    ASSERT(snapshot_count(snap) == 0, "empty snapshot count == 0");

    snapshot_close(snap);
    snapshot_manager_destroy(mgr);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"Testing manager create/destroy...", test_manager_create_destroy},
        {"Testing create and open snapshot...", test_create_and_open_snapshot},
        {"Testing snapshot get vector...", test_snapshot_get_vector},
        {"Testing vector held across a delete...", test_vector_outlives_delete},
        {"Testing snapshot list...", test_snapshot_list},
        {"Testing snapshot delete...", test_snapshot_delete},
        {"Testing snapshot delete reclaims slots...", test_snapshot_delete_reclaims},
        {"Testing truncated snapshot load...", test_snapshot_load_truncated},
        {"Testing snapshot save/load...", test_snapshot_save_load},
        {"Testing empty snapshot...", test_snapshot_empty},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    return passed == n ? 0 : 1;
}
