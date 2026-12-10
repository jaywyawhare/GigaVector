#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/memory.h"
#include "index/kdtree.h"
#include "storage/soa_storage.h"
#include "schema/vector.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static int test_kdtree_insert_null(void) {
    GV_SoAStorage *storage = soa_storage_create(4, 0);
    ASSERT(storage != NULL, "create storage");
    int rc = kdtree_insert(NULL, storage, 0, 0);
    ASSERT(rc == -1, "null root fails");
    soa_storage_destroy(storage);
    return 0;
}

static int test_kdtree_insert_oob(void) {
    GV_SoAStorage *storage = soa_storage_create(4, 0);
    ASSERT(storage != NULL, "create storage");
    float data[4] = {1,2,3,4};
    soa_storage_add(storage, data, NULL);
    GV_KDNode *root = NULL;
    int rc = kdtree_insert(&root, storage, 10, 0);
    ASSERT(rc == -1, "out of bounds index fails");
    soa_storage_destroy(storage);
    return 0;
}

static int test_kdtree_insert_basic(void) {
    GV_SoAStorage *storage = soa_storage_create(4, 0);
    ASSERT(storage != NULL, "create storage");
    float d1[4] = {1,2,3,4};
    float d2[4] = {4,3,2,1};
    soa_storage_add(storage, d1, NULL);
    soa_storage_add(storage, d2, NULL);
    GV_KDNode *root = NULL;
    int rc = kdtree_insert(&root, storage, 0, 0);
    ASSERT(rc == 0, "insert first");
    kdtree_destroy_recursive(root);
    soa_storage_destroy(storage);
    return 0;
}

static int test_kdtree_destroy_null(void) {
    kdtree_destroy_recursive(NULL);
    return 0;
}

static int test_kdtree_destroy_recursive(void) {
    GV_SoAStorage *storage = soa_storage_create(2, 0);
    float d1[2] = {1,2};
    float d2[2] = {3,4};
    soa_storage_add(storage, d1, NULL);
    soa_storage_add(storage, d2, NULL);
    GV_KDNode *root = NULL;
    kdtree_insert(&root, storage, 0, 0);
    kdtree_insert(&root, storage, 1, 0);
    kdtree_destroy_recursive(root);
    soa_storage_destroy(storage);
    return 0;
}

static int test_kdtree_range_below_deleted_root(void) {
    GV_SoAStorage *storage = soa_storage_create(2, 0);
    ASSERT(storage != NULL, "storage");
    float pts[3][2] = {{5, 5}, {1, 1}, {9, 9}};
    GV_KDNode *root = NULL;
    for (size_t i = 0; i < 3; i++) {
        ASSERT(soa_storage_add(storage, pts[i], NULL) == i, "add");
        ASSERT(kdtree_insert(&root, storage, i, 0) == 0, "insert");
    }
    ASSERT(soa_storage_mark_deleted(storage, 0) == 0, "tombstone root row");
    float q[2] = {1, 1};
    GV_Vector qv = { .dimension = 2, .data = q, .metadata = NULL };
    GV_SearchResult res[3];
    int n = kdtree_range_search(root, storage, &qv, 0.5f, res, 3, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n == 1 && res[0].id == 1, "child of deleted root still found");
    for (int i = 0; i < n; i++) vector_destroy((GV_Vector *)res[i].vector);
    n = kdtree_knn_search(NULL, storage, &qv, 3, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n == 0, "empty tree yields 0 results");
    ASSERT(kdtree_knn_search(root, storage, &qv, 0, res, GV_DISTANCE_EUCLIDEAN) == 0, "k=0 yields 0");
    ASSERT(kdtree_range_search(root, storage, &qv, 0.5f, res, 0, GV_DISTANCE_EUCLIDEAN) == 0,
           "max_results=0 yields 0");
    kdtree_destroy_recursive(root);
    soa_storage_destroy(storage);
    return 0;
}

static int test_kdtree_load_rejects_bad_axis(void) {
    GV_SoAStorage *storage = soa_storage_create(2, 0);
    ASSERT(storage != NULL, "storage");
    FILE *f = tmpfile();
    ASSERT(f != NULL, "tmpfile");
    unsigned char present = 1;
    unsigned int axis = 7;
    fwrite(&present, 1, 1, f);
    fwrite(&axis, sizeof(axis), 1, f);
    rewind(f);
    GV_KDNode *root = NULL;
    ASSERT(kdtree_load_recursive(&root, storage, f, 2, 7) == -1, "axis >= dim rejected");
    ASSERT(root == NULL, "no partial tree left behind");
    fclose(f);
    soa_storage_destroy(storage);
    return 0;
}

/** Walks over a degenerate chain from sorted inserts are iterative. */
static int test_kdtree_degenerate_chain_no_recursion(void) {
    const size_t n = 400000;
    GV_SoAStorage *storage = soa_storage_create(1, 0);
    ASSERT(storage != NULL, "storage");
    GV_KDNode *root = NULL;
    GV_KDNode **slot = &root;
    for (size_t i = 0; i < n; i++) {
        float v = (float)i;
        ASSERT(soa_storage_add(storage, &v, NULL) == i, "add");
        GV_KDNode *node = (GV_KDNode *)gv_calloc(1, sizeof(GV_KDNode));
        ASSERT(node != NULL, "node");
        node->vector_index = i;
        *slot = node;
        slot = &node->right;
    }
    float extra = (float)n;
    ASSERT(soa_storage_add(storage, &extra, NULL) == n, "add extra");
    ASSERT(kdtree_insert(&root, storage, n, 0) == 0, "insert at the end of a deep chain");

    float q[1] = { (float)n + 0.25f };
    GV_Vector qv = { .dimension = 1, .data = q, .metadata = NULL };
    GV_SearchResult res[3];
    int got = kdtree_knn_search(root, storage, &qv, 3, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(got == 3 && res[0].id == n && res[1].id == n - 1, "knn over deep chain");
    for (int i = 0; i < got; i++) vector_destroy((GV_Vector *)res[i].vector);

    q[0] = (float)(n / 2);
    got = kdtree_range_search(root, storage, &qv, 1.5f, res, 3, GV_DISTANCE_EUCLIDEAN);
    ASSERT(got == 3, "range over deep chain");
    for (int i = 0; i < got; i++) vector_destroy((GV_Vector *)res[i].vector);

    FILE *f = tmpfile();
    ASSERT(f != NULL, "tmpfile");
    ASSERT(kdtree_save_recursive(root, storage, f, 2) == 0, "save deep chain");
    rewind(f);
    GV_SoAStorage *loaded_storage = soa_storage_create(1, 0);
    ASSERT(loaded_storage != NULL, "loaded storage");
    GV_KDNode *loaded = NULL;
    ASSERT(kdtree_load_recursive(&loaded, loaded_storage, f, 1, 2) == 0, "load deep chain");
    ASSERT(loaded_storage->count == n + 1, "all nodes loaded");
    fclose(f);
    kdtree_destroy_recursive(loaded);
    soa_storage_destroy(loaded_storage);

    ASSERT(kdtree_delete(&root, storage, 0) == 0, "delete root of deep chain");
    q[0] = 0.0f;
    got = kdtree_knn_search(root, storage, &qv, 1, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(got == 1 && res[0].id == 1, "deleted root no longer returned");
    for (int i = 0; i < got; i++) vector_destroy((GV_Vector *)res[i].vector);

    kdtree_destroy_recursive(root);
    soa_storage_destroy(storage);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"kdtree_insert_null", test_kdtree_insert_null},
        {"kdtree_insert_oob", test_kdtree_insert_oob},
        {"kdtree_insert_basic", test_kdtree_insert_basic},
        {"kdtree_destroy_null", test_kdtree_destroy_null},
        {"kdtree_destroy_recursive", test_kdtree_destroy_recursive},
        {"kdtree_range_below_deleted_root", test_kdtree_range_below_deleted_root},
        {"kdtree_load_rejects_bad_axis", test_kdtree_load_rejects_bad_axis},
        {"kdtree_degenerate_chain_no_recursion", test_kdtree_degenerate_chain_no_recursion},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) passed++;
    }
    printf("%d/%d tests passed\n", passed, n);
    return (passed == n) ? 0 : 1;
}