#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "index/sparse_index.h"
#include "storage/sparse_vector.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static int test_sparse_index_create(void) {
    GV_SparseIndex *idx = sparse_index_create(100);
    ASSERT(idx != NULL, "create sparse index");
    sparse_index_destroy(idx);
    return 0;
}

static int test_sparse_index_create_zero_dim(void) {
    GV_SparseIndex *idx = sparse_index_create(0);
    ASSERT(idx == NULL, "zero dimension fails");
    return 0;
}

static int test_sparse_index_destroy_null(void) {
    sparse_index_destroy(NULL);
    return 0;
}

static int test_sparse_index_add_null(void) {
    GV_SparseIndex *idx = sparse_index_create(10);
    ASSERT(idx != NULL, "create index");
    int rc = sparse_index_add(idx, NULL);
    ASSERT(rc == -1, "add null vector fails");
    sparse_index_destroy(idx);
    return 0;
}

static int test_sparse_index_add(void) {
    GV_SparseIndex *idx = sparse_index_create(10);
    ASSERT(idx != NULL, "create index");
    uint32_t idx_arr[2] = {1, 5};
    float val_arr[2] = {1.0f, 2.0f};
    GV_SparseVector *sv = sparse_vector_create(10, idx_arr, val_arr, 2);
    ASSERT(sv != NULL, "create sparse vector");
    int rc = sparse_index_add(idx, sv);
    ASSERT(rc == 0, "add succeeds");
    sparse_index_destroy(idx);
    return 0;
}

static int test_sparse_index_add_dimension_mismatch(void) {
    GV_SparseIndex *idx = sparse_index_create(10);
    ASSERT(idx != NULL, "create index");
    uint32_t idx_arr[2] = {1, 5};
    float val_arr[2] = {1.0f, 2.0f};
    GV_SparseVector *sv = sparse_vector_create(100, idx_arr, val_arr, 2);
    int rc = sparse_index_add(idx, sv);
    ASSERT(rc == -1, "dimension mismatch fails");
    sparse_vector_destroy(sv);
    sparse_index_destroy(idx);
    return 0;
}

static int test_sparse_index_delete(void) {
    GV_SparseIndex *idx = sparse_index_create(10);
    ASSERT(idx != NULL, "create index");
    uint32_t idx_arr[2] = {1, 5};
    float val_arr[2] = {1.0f, 2.0f};
    GV_SparseVector *sv = sparse_vector_create(10, idx_arr, val_arr, 2);
    sparse_index_add(idx, sv);
    int rc = sparse_index_delete(idx, 0);
    ASSERT(rc == 0, "delete succeeds");
    sparse_index_destroy(idx);
    return 0;
}

static int test_sparse_index_delete_oob(void) {
    GV_SparseIndex *idx = sparse_index_create(10);
    int rc = sparse_index_delete(idx, 100);
    ASSERT(rc == -1, "delete oob fails");
    sparse_index_destroy(idx);
    return 0;
}

typedef int (*test_fn)(void);
/** @brief Build an index holding {1:1,5:2} and {1:4} with BM25 disabled. */
static GV_SparseIndex *make_two_vector_index(void) {
    GV_SparseIndex *idx = sparse_index_create(10);
    if (!idx) return NULL;
    sparse_index_set_bm25(idx, 0);
    uint32_t ia[2] = {1, 5};
    float va[2] = {1.0f, 2.0f};
    uint32_t ib[1] = {1};
    float vb[1] = {4.0f};
    GV_SparseVector *a = sparse_vector_create(10, ia, va, 2);
    GV_SparseVector *b = sparse_vector_create(10, ib, vb, 1);
    if (!a || !b || sparse_index_add(idx, a) != 0 || sparse_index_add(idx, b) != 0) {
        sparse_index_destroy(idx);
        return NULL;
    }
    return idx;
}

/** @brief Search results own deep copies that outlive the index. */
static int test_sparse_index_search_owned_copy(void) {
    GV_SparseIndex *idx = make_two_vector_index();
    ASSERT(idx != NULL, "build index");
    uint32_t qi[2] = {1, 5};
    float qv[2] = {1.0f, 1.0f};
    GV_SparseVector *q = sparse_vector_create(10, qi, qv, 2);
    ASSERT(q != NULL, "query");
    GV_SearchResult res[2];
    memset(res, 0, sizeof(res));
    int n = sparse_index_search(idx, q, 2, res, GV_DISTANCE_DOT_PRODUCT);
    ASSERT(n == 2, "two results");
    sparse_index_destroy(idx);
    for (int i = 0; i < n; i++) {
        ASSERT(res[i].is_sparse && res[i].sparse_vector != NULL, "sparse result present");
        ASSERT(res[i].sparse_vector->nnz > 0 && res[i].sparse_vector->entries != NULL, "copy readable after destroy");
    }
    ASSERT(res[1].id == 0 && res[1].sparse_vector->nnz == 2, "second hit is the first vector");
    ASSERT(res[1].sparse_vector->entries[1].index == 5 && res[1].sparse_vector->entries[1].value == 2.0f,
           "copied entries match");
    for (int i = 0; i < n; i++) sparse_vector_destroy((GV_SparseVector *)res[i].sparse_vector);
    sparse_vector_destroy(q);
    return 0;
}

/** @brief With BM25 off, DOT scores are the negated raw dot product and COSINE is raw cosine. */
static int test_sparse_index_dot_vs_cosine(void) {
    GV_SparseIndex *idx = make_two_vector_index();
    ASSERT(idx != NULL, "build index");
    uint32_t qi[2] = {1, 5};
    float qv[2] = {1.0f, 1.0f};
    GV_SparseVector *q = sparse_vector_create(10, qi, qv, 2);
    ASSERT(q != NULL, "query");

    GV_SearchResult dot[2];
    memset(dot, 0, sizeof(dot));
    ASSERT(sparse_index_search(idx, q, 2, dot, GV_DISTANCE_DOT_PRODUCT) == 2, "dot search");
    ASSERT(dot[0].id == 1 && fabsf(dot[0].distance + 4.0f) < 1e-5f, "dot ranks {1:4} first with -4");
    ASSERT(dot[1].id == 0 && fabsf(dot[1].distance + 3.0f) < 1e-5f, "dot gives {1:1,5:2} -3");

    GV_SearchResult cos[2];
    memset(cos, 0, sizeof(cos));
    ASSERT(sparse_index_search(idx, q, 2, cos, GV_DISTANCE_COSINE) == 2, "cosine search");
    float expect = 1.0f - 3.0f / (sqrtf(5.0f) * sqrtf(2.0f));
    ASSERT(cos[0].id == 0 && fabsf(cos[0].distance - expect) < 1e-4f, "cosine ranks {1:1,5:2} first");
    ASSERT(cos[1].id == 1 && fabsf(cos[1].distance - (1.0f - 1.0f / sqrtf(2.0f))) < 1e-4f, "cosine of {1:4}");

    for (int i = 0; i < 2; i++) {
        sparse_vector_destroy((GV_SparseVector *)dot[i].sparse_vector);
        sparse_vector_destroy((GV_SparseVector *)cos[i].sparse_vector);
    }
    sparse_vector_destroy(q);
    sparse_index_destroy(idx);
    return 0;
}

typedef struct { const char *name; test_fn fn; } TestCase;

int main(void) {
    TestCase tests[] = {
        {"sparse_index_create", test_sparse_index_create},
        {"sparse_index_create_zero_dim", test_sparse_index_create_zero_dim},
        {"sparse_index_destroy_null", test_sparse_index_destroy_null},
        {"sparse_index_add_null", test_sparse_index_add_null},
        {"sparse_index_add", test_sparse_index_add},
        {"sparse_index_add_dimension_mismatch", test_sparse_index_add_dimension_mismatch},
        {"sparse_index_delete", test_sparse_index_delete},
        {"sparse_index_delete_oob", test_sparse_index_delete_oob},
        {"sparse_index_search_owned_copy", test_sparse_index_search_owned_copy},
        {"sparse_index_dot_vs_cosine", test_sparse_index_dot_vs_cosine},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) passed++;
    }
    printf("%d/%d tests passed\n", passed, n);
    return (passed == n) ? 0 : 1;
}