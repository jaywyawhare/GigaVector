#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/memory.h"
#include "core/scope.h"
#include "core/utils.h"
#include "search/distance.h"
#include "storage/database.h"
#include "storage/transaction.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL %s: %s (line %d)\n", g_name, msg, __LINE__); return -1; } } while (0)

enum { N = 6000, DIM = 16, K = 10, CLUSTERS = 40 };

static const char *g_name = "";
static float g_rows[N * DIM];

/** A filter as a key == value pair (value set) or an expression, and the rows it allows. */
typedef struct {
    const char *key;
    const char *value;
    const char *expr;
    int (*allows)(size_t row);
} Rule;

static int is_rare(size_t i) { return i % 240 == 7; }
static int is_third(size_t i) { return i % 3 == 0; }
static int is_far(size_t i) { return i % CLUSTERS >= CLUSTERS / 2; }
static int in_span(size_t i) { return i >= 100 && i < 130; }
static int any_row(size_t i) { return i < N; }
static int far_or_rare(size_t i) { return is_far(i) || is_rare(i); }

static const Rule g_rules[] = {
    { "rare", "1", NULL, is_rare },
    { "third", "1", NULL, is_third },
    { "far", "1", NULL, is_far },
    { NULL, NULL, "rare == \"1\"", is_rare },
    { NULL, NULL, "num >= 100 AND num < 130", in_span },
    { NULL, NULL, "far == \"1\" OR rare == \"1\"", far_or_rare },
};
enum { NRULES = sizeof(g_rules) / sizeof(g_rules[0]) };

static void make_rows(void) {
    uint32_t rng = 77;
    for (size_t i = 0; i < N; i++) {
        uint32_t c = (uint32_t)(i % CLUSTERS), crng = c * 7919u + 13u;
        for (size_t d = 0; d < DIM; d++) {
            float centre = (float)(gv_xorshift32(&crng) % 2000) / 1000.f - 1.f;
            g_rows[i * DIM + d] = centre + 0.6f * ((float)(gv_xorshift32(&rng) % 2000) / 1000.f - 1.f);
        }
    }
}

static int load_rows(GV_Database *db) {
    for (size_t i = 0; i < N; i++) {
        const char *keys[4], *values[4];
        char num[16];
        size_t m = 0;
        snprintf(num, sizeof(num), "%zu", i);
        keys[m] = "num"; values[m++] = num;
        if (is_rare(i)) { keys[m] = "rare"; values[m++] = "1"; }
        if (is_third(i)) { keys[m] = "third"; values[m++] = "1"; }
        if (is_far(i)) { keys[m] = "far"; values[m++] = "1"; }
        GV_BatchItem item = { g_rows + i * DIM, DIM, keys, values, m };
        if (db_add_vectors_ex(db, &item, 1, NULL, NULL) != 1) return -1;
    }
    return db_wait_indexed(db);
}

typedef struct { float d; size_t id; } Hit;

static int hit_cmp(const void *a, const void *b) {
    const Hit *x = a, *y = b;
    return x->d != y->d ? (x->d < y->d ? -1 : 1) : (x->id > y->id) - (x->id < y->id);
}

/** @brief Allowed rows by distance from @p q; returns how many. */
static size_t exact(const float *q, const Rule *r, size_t gone, Hit *out) {
    size_t n = 0;
    for (size_t i = 0; i < N; i++) {
        if (i != gone && r->allows(i)) out[n++] = (Hit){ gv_distance_raw(q, g_rows + i * DIM, DIM, GV_DISTANCE_EUCLIDEAN), i };
    }
    qsort(out, n, sizeof(*out), hit_cmp);
    return n;
}

static int run_knn(GV_Database *db, const float *q, const Rule *r, GV_SearchResult *res) {
    return r->expr ? db_search_with_filter_expr(db, q, K, res, GV_DISTANCE_EUCLIDEAN, r->expr)
                   : db_search_filtered(db, q, K, res, GV_DISTANCE_EUCLIDEAN, r->key, r->value);
}

/** @brief Check order, membership and count of one answer and add its true hits to *hits. */
static int check_answer(const GV_SearchResult *res, int n, const Rule *r, size_t gone, const Hit *want, size_t nwant, size_t *hits) {
    ASSERT(n == (int)nwant, "every match up to k is returned");
    for (int i = 0; i < n; i++) {
        ASSERT(r->allows(res[i].id) && res[i].id != gone, "only allowed live rows");
        ASSERT(i == 0 || res[i - 1].distance <= res[i].distance, "ascending distance");
        *hits += nwant > 0 && res[i].distance <= want[nwant - 1].d * 1.0001f;
    }
    return 0;
}

static int check_db(GV_Database *db, size_t gone, double min_recall) {
    static Hit want[N];
    for (size_t f = 0; f < NRULES; f++) {
        const Rule *r = &g_rules[f];
        size_t hits = 0, total = 0;
        for (size_t q = 0; q < 30; q++) {
            float qv[DIM];
            for (size_t d = 0; d < DIM; d++) qv[d] = g_rows[(q * CLUSTERS + q % (CLUSTERS / 2)) * DIM + d] + 0.05f;
            size_t nw = exact(qv, r, gone, want);
            GV_SearchResult res[K];
            int n = run_knn(db, qv, r, res);
            size_t top = nw < K ? nw : K;
            int bad = check_answer(res, n, r, gone, want, top, &hits);
            if (n > 0) for (int i = 0; i < n; i++) gv_search_results_free(&res[i], 1);
            if (bad) return -1;
            total += top;
        }
        double recall = (double)hits / (double)total;
        if (recall < min_recall) fprintf(stderr, "%s rule %zu recall %.3f\n", g_name, f, recall);
        ASSERT(recall >= min_recall, "recall under a filter");
    }
    return 0;
}

/** @brief A capped unfiltered range search returns the nearest rows in order. */
static int check_plain_range(GV_Database *db, size_t gone, double min_recall) {
    static const Rule all = { NULL, NULL, NULL, any_row };
    static Hit want[N];
    size_t hits = 0;
    for (size_t q = 0; q < 20; q++) {
        const float *qv = g_rows + (q * CLUSTERS + q) * DIM;
        exact(qv, &all, gone, want);
        GV_SearchResult res[5];
        int n = db_range_search(db, qv, want[60].d, res, 5, GV_DISTANCE_EUCLIDEAN);
        int bad = check_answer(res, n, &all, gone, want, 5, &hits);
        for (int i = 0; i < n; i++) gv_search_results_free(&res[i], 1);
        if (bad) return -1;
    }
    ASSERT((double)hits >= min_recall * 100.0, "a capped range keeps the nearest rows");
    return 0;
}

/** @brief A capped range search returns the nearest rows, and an open one every match. */
static int check_range(GV_Database *db, size_t gone, double min_recall) {
    static Hit want[N];
    size_t hits = 0, total = 0;
    for (size_t q = 0; q < 20; q++) {
        const float *qv = g_rows + (q * CLUSTERS + q % (CLUSTERS / 2)) * DIM;
        size_t nw = exact(qv, &g_rules[1], gone, want);
        ASSERT(nw > 40, "enough matches");
        GV_SearchResult res[64];
        int n = db_range_search_filtered(db, qv, want[40].d, res, 5, GV_DISTANCE_EUCLIDEAN, "third", "1");
        int bad = check_answer(res, n, &g_rules[1], gone, want, 5, &hits);
        for (int i = 0; i < n; i++) gv_search_results_free(&res[i], 1);
        if (bad) return -1;
        total += 5;

        nw = exact(qv, &g_rules[0], gone, want);
        n = db_range_search_filtered(db, qv, 1000.0f, res, 64, GV_DISTANCE_EUCLIDEAN, "rare", "1");
        size_t all = 0;
        bad = check_answer(res, n, &g_rules[0], gone, want, nw, &all);
        for (int i = 0; i < n; i++) gv_search_results_free(&res[i], 1);
        if (bad) return -1;
    }
    double recall = (double)hits / (double)total;
    if (recall < min_recall) fprintf(stderr, "%s range recall %.3f\n", g_name, recall);
    ASSERT(recall >= min_recall, "a capped range keeps the nearest rows");
    return 0;
}

static GV_Database *open_type(GV_IndexType type, const char *path) {
    GV_IVFFlatConfig flat = { .nlist = 64, .nprobe = 6, .train_iters = 8 };
    GV_IVFPQConfig pq = { .nlist = 64, .m = 8, .nbits = 8, .nprobe = 6, .train_iters = 8 };
    GV_IVFSQ8Config sq = { .nlist = 64, .nprobe = 6, .train_iters = 8, .default_rerank = 40 };
    GV_IVFTurboQuantConfig tq = { .nlist = 64, .nprobe = 6, .train_iters = 8, .default_rerank = 40,
                                  .turbo = { .bits = 8, .projections = 4, .seed = 42, .use_qjl = 1, .rotation = GV_TURBOQUANT_ROTATION_AUTO } };
    GV_Database *db = NULL;
    int rc = 0;
    switch (type) {
    case GV_INDEX_TYPE_IVFFLAT:
        db = db_open_with_ivfflat_config(NULL, DIM, type, &flat);
        rc = db ? db_ivfflat_train(db, g_rows, N, DIM) : -1;
        break;
    case GV_INDEX_TYPE_IVFPQ:
        db = db_open_with_ivfpq_config(NULL, DIM, type, &pq);
        rc = db ? db_ivfpq_train(db, g_rows, N, DIM) : -1;
        break;
    case GV_INDEX_TYPE_IVFSQ8:
        db = db_open_with_ivfsq8_config(NULL, DIM, type, &sq);
        rc = db ? db_ivfsq8_train(db, g_rows, N, DIM) : -1;
        break;
    case GV_INDEX_TYPE_IVFTURBOQUANT:
        db = db_open_with_ivfturboquant_config(NULL, DIM, type, &tq);
        rc = db ? db_ivfturboquant_train(db, g_rows, N, DIM) : -1;
        break;
    case GV_INDEX_TYPE_PQ:
        db = db_open(NULL, DIM, type);
        rc = db ? db_pq_train(db, g_rows, N, DIM) : -1;
        break;
    case GV_INDEX_TYPE_IVFDISK:
        db = db_open(path, DIM, type);
        rc = db ? db_ivfdisk_train(db, g_rows, N, DIM) : -1;
        break;
    default:
        db = db_open(type == GV_INDEX_TYPE_DISKANN ? path : NULL, DIM, type);
        break;
    }
    if (rc != 0 || db == NULL) {
        db_close(db);
        return NULL;
    }
    db_set_exact_search_threshold(db, 0);
    return db;
}

static int test_type(const char *name, GV_IndexType type, double min_recall) {
    char dir[512], path[600];
    g_name = name;
    ASSERT(gv_test_mkdtemp(dir, sizeof(dir), "gv_filtered") == 0, "temp dir");
    snprintf(path, sizeof(path), "%s/db.gv", dir);
    GV_Database *db = open_type(type, path);
    ASSERT(db != NULL, "open");
    int rc = load_rows(db);
    if (rc == 0) rc = check_db(db, SIZE_MAX, min_recall);
    if (rc == 0) rc = check_range(db, SIZE_MAX, min_recall);
    if (rc == 0) rc = check_plain_range(db, SIZE_MAX, min_recall);
    if (rc == 0 && db_delete_vector_by_index(db, 7) != 0) rc = -1;
    if (rc == 0) rc = check_db(db, 7, min_recall);
    if (rc == 0) rc = check_range(db, 7, min_recall);
    db_close(db);
    return rc;
}

/** @brief Distances one filtered or plain query for WIDE rows takes. */
static uint64_t query_work(GV_Database *db, const char *key) {
    enum { WIDE = 100 };
    GV_SearchResult res[WIDE];
    (void)gv_search_work_take();
    int n = db_search_filtered(db, g_rows, WIDE, res, GV_DISTANCE_EUCLIDEAN, key, key ? "1" : NULL);
    for (int i = 0; i < n; i++) gv_search_results_free(&res[i], 1);
    GV_SearchWork w = gv_search_work_take();
    return n == WIDE ? w.exact + w.coded : UINT64_MAX;
}

/** @brief A commit must not make every later search fetch more, and hidden rows must still be replaced. */
static int test_commit_keeps_search_cheap(void) {
    g_name = "transactions";
    GV_Database *db = open_type(GV_INDEX_TYPE_HNSW, NULL);
    ASSERT(db != NULL && load_rows(db) == 0, "open");
    uint64_t plain = query_work(db, NULL), filtered = query_work(db, "third");
    GV_DBTxn *t = db_begin(db);
    float far_away[DIM];
    for (size_t d = 0; d < DIM; d++) far_away[d] = 50.0f;
    ASSERT(t && db_txn_add_vector(t, far_away, DIM) == 0 && db_commit(t) == GV_TXN_OK, "commit an insert");
    ASSERT(query_work(db, NULL) <= plain + 64, "plain search costs the same after a commit");
    ASSERT(query_work(db, "third") <= filtered + 64, "filtered search costs the same after a commit");

    GV_DBTxn *reader = db_begin(db), *del = db_begin(db);
    ASSERT(reader && del, "begin");
    GV_SearchResult before[K], after[K];
    int n = db_search(db, g_rows, K, before, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n == K && before[0].id == 0, "nearest rows");
    for (int i = 0; i < 5; i++) ASSERT(db_txn_delete(del, before[i].id) == 0, "stage delete");
    ASSERT(db_commit(del) == GV_TXN_OK, "commit deletes under a reader");
    n = db_search(db, g_rows, K, after, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n == K, "deleted rows are replaced");
    for (int i = 0; i < K; i++) for (int j = 0; j < 5; j++) ASSERT(after[i].id != before[j].id, "deleted rows are hidden");
    for (int i = 0; i < 5; i++) ASSERT(after[i].id == before[i + 5].id, "the rest keep their order");
    for (int i = 0; i < n; i++) gv_search_results_free(&after[i], 1);
    n = db_txn_search(reader, g_rows, K, after, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n == K && after[0].id == before[0].id && after[4].id == before[4].id, "the older snapshot still sees them");
    for (int i = 0; i < K; i++) { gv_search_results_free(&after[i], 1); gv_search_results_free(&before[i], 1); }
    db_rollback(reader);
    db_close(db);
    return 0;
}

typedef struct { GV_Database *db; int seed; int failed; } Reader;

static void *read_filtered(void *arg) {
    Reader *r = arg;
    static const char *const exprs[] = { "num >= 100 AND num < 130", "num > 2000", "third == \"1\"", "num < 4000 AND far == \"1\"" };
    for (int i = 0; i < 60; i++) {
        GV_SearchResult res[K];
        const float *q = g_rows + (size_t)((r->seed * 97 + i * 31) % N) * DIM;
        int n = db_search_with_filter_expr(r->db, q, K, res, GV_DISTANCE_EUCLIDEAN, exprs[(i + r->seed) % 4]);
        if (n != K) r->failed = 1;
        for (int j = 0; j < n; j++) gv_search_results_free(&res[j], 1);
    }
    return NULL;
}

/** @brief Filtered readers share the lazily sorted values and the graph with a writer. */
static int test_concurrent_filters(void) {
    g_name = "concurrent";
    GV_Database *db = open_type(GV_INDEX_TYPE_HNSW, NULL);
    ASSERT(db != NULL && load_rows(db) == 0, "open");
    pthread_t th[4];
    Reader readers[4];
    for (int i = 0; i < 4; i++) {
        readers[i] = (Reader){ db, i, 0 };
        ASSERT(pthread_create(&th[i], NULL, read_filtered, &readers[i]) == 0, "thread");
    }
    int bad = 0;
    for (size_t i = 0; i < 300; i++) {
        const char *key = "num";
        char num[16];
        snprintf(num, sizeof(num), "%zu", N + i);
        const char *value = num;
        GV_BatchItem item = { g_rows + i * DIM, DIM, &key, &value, 1 };
        bad |= db_add_vectors_ex(db, &item, 1, NULL, NULL) != 1;
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        bad |= readers[i].failed;
    }
    db_close(db);
    ASSERT(!bad, "readers and the writer succeed");
    return 0;
}

/** @brief The @p k live rows nearest to @p q, by a plain scan; rows with i % 100 != 0 are deleted. */
static void nearest_left(const float *q, size_t k, size_t *out) {
    float best[K];
    size_t n = 0;
    for (size_t i = 0; i < N; i += 100) {
        float d = gv_distance_raw(q, g_rows + i * DIM, DIM, GV_DISTANCE_EUCLIDEAN);
        size_t at = n < k ? n++ : k;
        while (at > 0 && best[at - 1] > d) {
            if (at < k) { best[at] = best[at - 1]; out[at] = out[at - 1]; }
            at--;
        }
        if (at < k) { best[at] = d; out[at] = i; }
    }
}

/** @brief Once most rows are deleted a search finds exactly the nearest ones left, without measuring the deleted ones. */
static int test_mostly_deleted(void) {
    g_name = "mostly deleted";
    GV_Database *db = open_type(GV_INDEX_TYPE_HNSW, NULL);
    ASSERT(db != NULL && load_rows(db) == 0 && db_wait_indexed(db) == 0, "open");
    for (size_t i = 0; i < N; i++)
        if (i % 100 != 0) ASSERT(db_delete_vector_by_index(db, i) == 0, "delete");
    size_t want[K];
    GV_SearchResult r[2 * K];
    for (size_t q = 0; q < 20; q++) {
        nearest_left(g_rows + q * DIM, K, want);
        (void)gv_search_work_take();
        ASSERT(db_search(db, g_rows + q * DIM, K, r, GV_DISTANCE_EUCLIDEAN) == K, "k rows");
        ASSERT(gv_search_work_take().exact <= N / 100, "only live rows are measured");
        for (size_t i = 0; i < K; i++) ASSERT(r[i].id == want[i], "nearest live rows in order");
        gv_search_results_free(r, K);
        ASSERT(db_range_search(db, g_rows + q * DIM, 1e6f, r, K, GV_DISTANCE_EUCLIDEAN) == K, "range");
        for (size_t i = 0; i < K; i++) ASSERT(r[i].id == want[i], "range returns the same rows");
        gv_search_results_free(r, K);
    }
    ASSERT(db_search_batch(db, g_rows, 2, K, r, GV_DISTANCE_EUCLIDEAN) == 2 * K, "batch");
    for (size_t i = 0; i < K; i++) ASSERT(r[K + i].id % 100 == 0, "batch returns live rows");
    gv_search_results_free(r, 2 * K);
    db_close(db);
    return 0;
}

int main(void) {
    make_rows();
    int rc = 0;
    rc |= test_type("hnsw", GV_INDEX_TYPE_HNSW, 0.97);
    rc |= test_type("flat", GV_INDEX_TYPE_FLAT, 1.0);
    rc |= test_type("ivfdisk", GV_INDEX_TYPE_IVFDISK, 0.95);
    rc |= test_type("rabitq", GV_INDEX_TYPE_RABITQ, 0.9);
    rc |= test_type("diskann", GV_INDEX_TYPE_DISKANN, 0.95);
    rc |= test_type("ivfflat", GV_INDEX_TYPE_IVFFLAT, 0.9);
    rc |= test_type("ivfsq8", GV_INDEX_TYPE_IVFSQ8, 0.9);
    rc |= test_type("ivfpq", GV_INDEX_TYPE_IVFPQ, 0.85);
    rc |= test_type("ivfturboquant", GV_INDEX_TYPE_IVFTURBOQUANT, 0.85);
    rc |= test_type("pq", GV_INDEX_TYPE_PQ, 0.9);
    rc |= test_type("kdtree", GV_INDEX_TYPE_KDTREE, 1.0);
    rc |= test_commit_keeps_search_cheap();
    rc |= test_concurrent_filters();
    rc |= test_mostly_deleted();
    if (rc == 0) printf("All filtered search tests passed.\n");
    return rc != 0;
}
