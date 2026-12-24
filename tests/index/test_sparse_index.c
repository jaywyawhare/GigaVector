#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "core/utils.h"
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

#define RD 220
#define RN 5200
#define RNNZ 24
#define RK 70

/** One row of the plain model: repeated dimensions already added up. */
typedef struct {
    int live, n;
    uint32_t dim[RNNZ];
    float val[RNNZ];
    double len, norm;
} Row;

typedef struct {
    float dist;
    size_t id;
} Hit;

static uint32_t g_rng = 4711;
static uint32_t rnd(uint32_t n) { return gv_xorshift32(&g_rng) % n; }

/** Values repeat a lot so that many scores tie; @p mode 1 adds negative ones, 2 shuffled and repeated dimensions. */
static GV_SparseVector *make_row(Row *r, int mode) {
    uint32_t dim[RNNZ + 1];
    float val[RNNZ + 1];
    int n = 0, want = (int)rnd(RNNZ);
    memset(r, 0, sizeof(*r));
    for (uint32_t d = rnd(4); d < RD && n < want; d += 1 + rnd(1 + d / 3)) {
        dim[n] = d;
        val[n] = (float)(1 + rnd(6)) * 0.37f;
        if (mode == 1 && rnd(4) == 0) val[n] = -val[n];
        n++;
    }
    for (int i = 0; i < n; i++) {
        r->dim[i] = dim[i];
        r->val[i] = val[i];
    }
    r->n = n;
    if (mode == 2 && n > 1) {
        dim[n] = dim[0];
        val[n++] = 0.25f;
        r->val[0] += 0.25f;
        for (int i = n - 1; i > 0; i--) {
            int j = (int)rnd((uint32_t)i + 1);
            uint32_t d = dim[i];
            float v = val[i];
            dim[i] = dim[j], val[i] = val[j];
            dim[j] = d, val[j] = v;
        }
    }
    for (int i = 0; i < r->n; i++) {
        r->len += (double)r->val[i];
        r->norm += (double)r->val[i] * (double)r->val[i];
    }
    r->len = r->len > 0.0 ? r->len : 0.0;
    r->norm = sqrt(r->norm);
    r->live = 1;
    return sparse_vector_create(RD, dim, val, (size_t)n);
}

static int hit_cmp(const void *a, const void *b) {
    const Hit *x = a, *y = b;
    return x->dist != y->dist ? (x->dist > y->dist ? 1 : -1) : (x->id > y->id) - (x->id < y->id);
}

/** @brief Score every row in query order, as the index did before it skipped anything. */
static size_t model_search(const Row *rows, size_t n, const GV_SparseVector *q, int bm25, int cosine, Hit *out) {
    double df[RD] = {0}, live = 0, total = 0, qnorm = 0;
    size_t hits = 0;
    for (size_t r = 0; r < n; r++) {
        if (!rows[r].live) continue;
        live++;
        total += rows[r].len;
        for (int i = 0; i < rows[r].n; i++) df[rows[r].dim[i]]++;
    }
    double avgdl = live > 0 && total / live > 0 ? total / live : 1.0;
    for (size_t t = 0; t < q->nnz; t++) qnorm += (double)q->entries[t].value * (double)q->entries[t].value;
    qnorm = sqrt(qnorm);
    for (size_t r = 0; r < n; r++) {
        float s = 0.0f;
        int seen = 0;
        for (size_t t = 0; rows[r].live && t < q->nnz; t++) {
            uint32_t d = q->entries[t].index;
            for (int i = 0; i < rows[r].n; i++) {
                if (rows[r].dim[i] != d) continue;
                if (bm25) {
                    double tf = (double)rows[r].val[i], dl = rows[r].len > 0 ? rows[r].len : avgdl;
                    double idf = log((live - df[d] + 0.5) / (df[d] + 0.5) + 1.0);
                    double den = tf + 1.5 * (1.0 - 0.75 + 0.75 * dl / avgdl);
                    if (den <= 0) continue;
                    s += (float)((double)q->entries[t].value * idf * (tf * 2.5 / den));
                } else {
                    s += q->entries[t].value * rows[r].val[i];
                }
                seen = 1;
            }
        }
        if (!seen) continue;
        double den = qnorm * rows[r].norm;
        out[hits].dist = !cosine ? -s : den > 0 ? (float)(1.0 - (double)s / den) : 1.0f;
        out[hits++].id = r;
    }
    qsort(out, hits, sizeof(*out), hit_cmp);
    return hits;
}

static int same_as_model(const GV_SparseIndex *idx, const Row *rows, size_t n, int bm25, int neg_query) {
    static Hit want[RN];
    static GV_SearchResult got[RK];
    for (int t = 0; t < 40; t++) {
        Row unused;
        GV_SparseVector *q = make_row(&unused, neg_query && t % 3 == 0 ? 1 : 0);
        int cosine = t % 4 == 3;
        size_t k = t % 5 == 0 ? 1 : t % 5 == 1 ? RK : 10;
        size_t w = model_search(rows, n, q, bm25 && !cosine, cosine, want);
        int g = sparse_index_search(idx, q, k, got, cosine ? GV_DISTANCE_COSINE : GV_DISTANCE_DOT_PRODUCT);
        if (w > k) w = k;
        ASSERT(g == (int)w, "same number of hits as the model");
        for (int i = 0; i < g; i++) {
            if (got[i].id != want[i].id || got[i].distance != want[i].dist)
                fprintf(stderr, "query %d hit %d: %zu %.9g, want %zu %.9g\n", t, i, got[i].id, (double)got[i].distance,
                        want[i].id, (double)want[i].dist);
            ASSERT(got[i].id == want[i].id && got[i].distance == want[i].dist, "same hits as the model");
            sparse_vector_destroy((GV_SparseVector *)got[i].sparse_vector);
        }
        sparse_vector_destroy(q);
    }
    return 0;
}

/** @brief The pruned search returns exactly what scoring every row does, through writes and a reload. */
static int random_model(int mode, int bm25) {
    static Row rows[RN];
    GV_SparseIndex *idx = sparse_index_create(RD);
    ASSERT(idx != NULL, "create");
    sparse_index_set_bm25(idx, bm25);
    for (size_t i = 0; i < RN; i++) ASSERT(sparse_index_add(idx, make_row(&rows[i], mode)) == 0, "add");
    ASSERT(same_as_model(idx, rows, RN, bm25, 1) == 0, "after adding");
    for (int i = 0; i < 1500; i++) {
        size_t r = rnd(RN);
        if (!rows[r].live) {
            ASSERT(sparse_index_delete(idx, r) == -1, "deleted once");
        } else if (i % 3 == 0) {
            rows[r].live = 0;
            ASSERT(sparse_index_delete(idx, r) == 0, "delete");
        } else {
            ASSERT(sparse_index_update(idx, r, make_row(&rows[r], mode)) == 0, "update");
        }
    }
    ASSERT(same_as_model(idx, rows, RN, bm25, 1) == 0, "after updates and deletes");
    FILE *f = tmpfile();
    GV_SparseIndex *back = NULL;
    ASSERT(f && sparse_index_save(idx, f, 5) == 0 && fseek(f, 0, SEEK_SET) == 0 &&
           sparse_index_load(&back, f, RD, sparse_index_slot_count(idx), 5) == 0, "save and load");
    fclose(f);
    sparse_index_set_bm25(back, bm25);
    ASSERT(same_as_model(back, rows, RN, bm25, 1) == 0, "after loading");
    for (size_t r = 0; r < RN; r++)
        if (rows[r].live) ASSERT(sparse_index_delete(back, r) == 0, "empty it");
    memset(rows, 0, sizeof(rows));
    ASSERT(same_as_model(back, rows, RN, bm25, 1) == 0, "nothing left");
    sparse_index_destroy(back);
    sparse_index_destroy(idx);
    return 0;
}

static int test_model_bm25(void) { return random_model(0, 1); }
static int test_model_dot(void) { return random_model(0, 0); }
static int test_model_negative_bm25(void) { return random_model(1, 1); }
static int test_model_negative_dot(void) { return random_model(1, 0); }
static int test_model_unordered(void) { return random_model(2, 1); }

/** @brief Values that are not numbers must not crash the search or hide the other rows. */
static int test_not_finite(void) {
    GV_SparseIndex *idx = make_two_vector_index();
    uint32_t d[2] = {1, 5};
    float bad[2] = {NAN, INFINITY}, one[2] = {1.0f, 1.0f};
    ASSERT(idx && sparse_index_add(idx, sparse_vector_create(10, d, bad, 2)) == 0, "add");
    GV_SparseVector *q = sparse_vector_create(10, d, one, 2);
    GV_SearchResult r[3];
    int n = sparse_index_search(idx, q, 3, r, GV_DISTANCE_DOT_PRODUCT);
    ASSERT(n == 3, "all rows");
    for (int i = 0; i < n; i++) sparse_vector_destroy((GV_SparseVector *)r[i].sparse_vector);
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
        {"model_bm25", test_model_bm25},
        {"model_dot", test_model_dot},
        {"model_negative_bm25", test_model_negative_bm25},
        {"model_negative_dot", test_model_negative_dot},
        {"model_unordered", test_model_unordered},
        {"not_finite", test_not_finite},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) passed++;
        else fprintf(stderr, "FAILED %s\n", tests[i].name);
    }
    printf("%d/%d tests passed\n", passed, n);
    return (passed == n) ? 0 : 1;
}
