#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/memory.h"
#include "index/kdtree.h"
#include "search/distance.h"
#include "storage/soa_storage.h"
#include "schema/vector.h"
#include "schema/metadata.h"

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

/** @brief Links on the longest path below @p node, which the caller expects to be short. */
static size_t tree_depth(const GV_KDNode *node) {
    if (node == NULL) return 0;
    size_t l = tree_depth(node->left), r = tree_depth(node->right);
    return 1 + (l > r ? l : r);
}

/** Sorted, equal and half-constant rows keep a shallow tree, also after a load, and every row can be deleted. */
static int test_kdtree_stays_shallow(void) {
    enum { N = 20000 };
    for (int shape = 0; shape < 3; shape++) {
        GV_SoAStorage *storage = soa_storage_create(2, 0);
        ASSERT(storage != NULL, "storage");
        GV_KDNode *root = NULL;
        for (size_t i = 0; i < N; i++) {
            float v[2] = { shape == 1 ? 1.0f : (float)i, shape == 0 ? (float)i : 1.0f };
            ASSERT(soa_storage_add(storage, v, NULL) == i, "add");
            ASSERT(kdtree_insert(&root, storage, i, 0) == 0, "insert");
        }
        ASSERT(tree_depth(root) <= 40, "tree grown by inserts is shallow");

        FILE *f = tmpfile();
        GV_SoAStorage *again = soa_storage_create(2, 0);
        GV_KDNode *loaded = NULL;
        ASSERT(f != NULL && again != NULL && kdtree_save_recursive(root, storage, f, 2) == 0, "save");
        rewind(f);
        ASSERT(kdtree_load_recursive(&loaded, again, f, 2, 2) == 0, "load");
        ASSERT(tree_depth(loaded) <= 20, "loaded tree is balanced");
        fclose(f);
        kdtree_destroy_recursive(loaded);
        soa_storage_destroy(again);

        for (size_t i = 0; i < N; i++) ASSERT(kdtree_delete(&root, storage, (i * 7919) % N) == 0, "delete");
        ASSERT(root == NULL, "every node was found and unlinked");
        soa_storage_destroy(storage);
    }
    return 0;
}

/** Update relinks the node without tombstoning the row: the row stays live at its new position. */
static int test_kdtree_update_keeps_vector(void) {
    GV_SoAStorage *storage = soa_storage_create(2, 0);
    ASSERT(storage != NULL, "storage");
    GV_KDNode *root = NULL;
    for (size_t i = 0; i < 20; i++) {
        float p[2] = { (float)i, (float)(i % 5) };
        ASSERT(soa_storage_add(storage, p, NULL) == i, "add");
        ASSERT(kdtree_insert(&root, storage, i, 0) == 0, "insert");
    }
    float moved[2] = { 100.0f, 100.0f };
    ASSERT(kdtree_update(&root, storage, 7, moved) == 0, "update");
    ASSERT(soa_storage_is_deleted(storage, 7) == 0, "updated row is not tombstoned");
    ASSERT(soa_storage_get_data(storage, 7)[0] == 100.0f, "row holds the new data");

    GV_Vector qv = { .dimension = 2, .data = moved, .metadata = NULL };
    GV_SearchResult res[1];
    int got = kdtree_knn_search(root, storage, &qv, 1, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(got == 1 && res[0].id == 7 && res[0].distance < 1e-5f, "row found at its new position");
    vector_destroy((GV_Vector *)res[0].vector);

    float old_pos[2] = { 7.0f, 2.0f };
    qv.data = old_pos;
    got = kdtree_knn_search(root, storage, &qv, 1, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(got == 1 && res[0].id != 7, "old position no longer matches row 7");
    vector_destroy((GV_Vector *)res[0].vector);

    ASSERT(kdtree_update(&root, storage, 7, old_pos) == 0, "second update");
    got = kdtree_knn_search(root, storage, &qv, 1, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(got == 1 && res[0].id == 7, "row moved back");
    vector_destroy((GV_Vector *)res[0].vector);

    ASSERT(kdtree_delete(&root, storage, 3) == 0, "delete");
    ASSERT(kdtree_update(&root, storage, 3, moved) == -1, "update of a deleted row fails");

    kdtree_destroy_recursive(root);
    soa_storage_destroy(storage);
    return 0;
}

/** Save/load keeps row ids, tombstones and metadata, and the rebuilt tree finds every live row. */
static int test_kdtree_save_load_keeps_ids(void) {
    const size_t n = 300;
    GV_SoAStorage *storage = soa_storage_create(3, 0);
    ASSERT(storage != NULL, "storage");
    GV_KDNode *root = NULL;
    unsigned int s = 9u;
    for (size_t i = 0; i < n; i++) {
        float p[3];
        for (int j = 0; j < 3; j++) { s = s * 1664525u + 1013904223u; p[j] = (float)(s >> 8) / 65536.0f; }
        GV_Vector holder = { .dimension = 3, .data = NULL, .metadata = NULL };
        char val[16];
        snprintf(val, sizeof(val), "v%zu", i);
        ASSERT(vector_set_metadata(&holder, "tag", val) == 0, "metadata");
        ASSERT(soa_storage_add(storage, p, holder.metadata) == i, "add");
        ASSERT(kdtree_insert(&root, storage, i, 0) == 0, "insert");
    }
    for (size_t i = 0; i < n; i += 4) ASSERT(kdtree_delete(&root, storage, i) == 0, "delete");

    FILE *f = tmpfile();
    ASSERT(f != NULL, "tmpfile");
    ASSERT(kdtree_save_recursive(root, storage, f, 7) == 0, "save");
    rewind(f);
    GV_SoAStorage *ls = soa_storage_create(3, 0);
    GV_KDNode *loaded = NULL;
    ASSERT(ls != NULL && kdtree_load_recursive(&loaded, ls, f, 3, 7) == 0, "load");
    fclose(f);
    ASSERT(ls->count == n, "every row (live and deleted) keeps its slot");

    for (size_t i = 0; i < n; i++) {
        ASSERT(soa_storage_is_deleted(ls, i) == (i % 4 == 0), "tombstone kept");
        ASSERT(memcmp(soa_storage_get_data(ls, i), soa_storage_get_data(storage, i), 3 * sizeof(float)) == 0,
               "row data kept at the same id");
        if (i % 4 == 0) continue;
        GV_Vector qv = { .dimension = 3, .data = (float *)soa_storage_get_data(ls, i), .metadata = NULL };
        GV_SearchResult res[1];
        int got = kdtree_knn_search(loaded, ls, &qv, 1, res, GV_DISTANCE_EUCLIDEAN);
        ASSERT(got == 1 && res[0].id == i, "rebuilt tree returns the original id");
        char want[16];
        snprintf(want, sizeof(want), "v%zu", i);
        ASSERT(res[0].vector && strcmp(vector_get_metadata(res[0].vector, "tag"), want) == 0, "metadata kept");
        vector_destroy((GV_Vector *)res[0].vector);
    }

    kdtree_destroy_recursive(loaded);
    kdtree_destroy_recursive(root);
    soa_storage_destroy(ls);
    soa_storage_destroy(storage);
    return 0;
}

/** @brief 1 when the k nearest live rows found through the tree have the distances an exhaustive check finds. */
static int same_as_brute(const GV_KDNode *root, const GV_SoAStorage *st, const float *q, int metric, const char *key) {
    enum { K = 7 };
    float best[K];
    size_t n = 0;
    for (size_t i = 0; i < st->count; ++i) {
        if (soa_storage_is_deleted(st, i) || (key && i % 5 != 2)) continue;
        float d = gv_distance_raw(soa_storage_get_data(st, i), q, st->dimension, (GV_DistanceType)metric);
        if (n == K && d >= best[K - 1]) continue;
        size_t at = n < K ? n++ : K - 1;
        for (; at > 0 && best[at - 1] > d; --at) best[at] = best[at - 1];
        best[at] = d;
    }
    GV_Vector qv = { .dimension = st->dimension, .data = (float *)q, .metadata = NULL };
    GV_SearchResult res[K];
    int got = kdtree_knn_search_filtered(root, st, &qv, K, res, (GV_DistanceType)metric, key, key ? "2" : NULL);
    int ok = got == (int)n;
    for (int i = 0; i < got; ++i) {
        ok = ok && res[i].distance == best[i] && !soa_storage_is_deleted(st, res[i].id) && (!key || res[i].id % 5 == 2);
        vector_destroy((GV_Vector *)res[i].vector);
    }
    return ok;
}

static int test_kdtree_knn_matches_brute_force(void) {
    enum { N = 700, DMAX = 24 };
    static const size_t dims[] = { 1, 3, 9, DMAX };
    srand(11);
    for (size_t t = 0; t < sizeof(dims) / sizeof(dims[0]); ++t) {
        GV_SoAStorage *st = soa_storage_create(dims[t], 0);
        GV_KDNode *root = NULL;
        float v[DMAX];
        for (size_t i = 0; i < N; ++i) {
            char tag[8];
            snprintf(tag, sizeof(tag), "%zu", i % 5);
            GV_Vector holder = { .dimension = dims[t], .data = v, .metadata = NULL };
            for (size_t j = 0; j < dims[t]; ++j) v[j] = (float)rand() / (float)RAND_MAX - 0.5f;
            ASSERT(vector_set_metadata(&holder, "g", tag) == 0, "metadata");
            size_t row = soa_storage_add(st, v, holder.metadata);
            ASSERT(row == i && kdtree_insert(&root, st, row, 0) == 0, "insert row");
        }
        for (size_t i = 0; i < N; i += 3) ASSERT(kdtree_delete(&root, st, i) >= 0, "delete row");
        for (int m = GV_DISTANCE_EUCLIDEAN; m <= GV_DISTANCE_MANHATTAN; ++m) {
            for (int r = 0; r < 20; ++r) {
                for (size_t j = 0; j < dims[t]; ++j) v[j] = (float)rand() / (float)RAND_MAX - 0.5f;
                ASSERT(same_as_brute(root, st, v, m, NULL), "nearest rows match");
                ASSERT(same_as_brute(root, st, v, m, "g"), "filtered nearest rows match");
            }
        }
        kdtree_destroy_recursive(root);
        soa_storage_destroy(st);
    }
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
        {"kdtree_stays_shallow", test_kdtree_stays_shallow},
        {"kdtree_update_keeps_vector", test_kdtree_update_keeps_vector},
        {"kdtree_save_load_keeps_ids", test_kdtree_save_load_keeps_ids},
        {"kdtree_knn_matches_brute_force", test_kdtree_knn_matches_brute_force},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) passed++;
    }
    printf("%d/%d tests passed\n", passed, n);
    return (passed == n) ? 0 : 1;
}