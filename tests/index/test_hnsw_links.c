#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gigavector.h"
#include "index/hnsw.h"
#include "index/hnsw_filtered.h"
#include "index/hnsw_links.h"
#include "storage/db_index_ops.h"
#include "storage/db_internal.h"
#include "../../src/index/hnsw_internal.h"
#include "../test_tmp.h"

#define CHECK(cond, msg)                        \
    do {                                        \
        if (!(cond)) {                          \
            fprintf(stderr, "FAIL: %s\n", msg); \
            return -1;                          \
        }                                       \
    } while (0)

#define DIM 96
#define ROWS 6000
#define FEW 1200
#define K 10

static uint32_t g_seed = 12345;

static float rnd(void) {
    g_seed = g_seed * 1664525u + 1013904223u;
    return (float)(g_seed >> 8) / 16777216.0f - 0.5f;
}

/** Fill @p v: kind 0 dense, 1 sparse, 2 clustered far from the origin. */
static void fill(float *v, size_t dim, int kind) {
    float c = kind == 2 ? 5.0f + (float)(g_seed % 7u) : 0.0f;
    for (size_t j = 0; j < dim; ++j) v[j] = kind == 1 ? (rnd() > 0.45f ? rnd() * 4.0f : 0.0f) : c + rnd();
}

static float ref_dist(const float *a, const float *b, size_t dim, GV_DistanceType t) {
    float l2 = 0, dot = 0, na = 0, nb = 0;
    for (size_t j = 0; j < dim; ++j) {
        l2 += (a[j] - b[j]) * (a[j] - b[j]);
        dot += a[j] * b[j];
        na += a[j] * a[j];
        nb += b[j] * b[j];
    }
    if (t == GV_DISTANCE_EUCLIDEAN) return l2;
    if (t == GV_DISTANCE_DOT_PRODUCT) return -dot;
    return 1.0f - dot / sqrtf(na * nb);
}

static int test_sketch_bounds(void) {
    const size_t dims[] = {64, 100, 768};
    const GV_DistanceType metrics[] = {GV_DISTANCE_EUCLIDEAN, GV_DISTANCE_DOT_PRODUCT, GV_DISTANCE_COSINE};
    enum { N = 400, NQ = 20 };
    for (size_t d = 0; d < 3; ++d) {
        size_t dim = dims[d];
        float *v = malloc(N * dim * sizeof(float)), *c = calloc(dim, sizeof(float));
        for (int kind = 0; kind < 3; ++kind) {
            for (size_t i = 0; i < N; ++i) fill(v + i * dim, dim, kind);
            memset(c, 0, dim * sizeof(float));
            for (size_t i = 0; i < N; ++i)
                for (size_t j = 0; j < dim; ++j) c[j] += v[i * dim + j] / N;
            memcpy(v, c, dim * sizeof(float));
            GV_HNSWSketch *sk = gv_hnsw_sketch_create(dim, c, 0);
            CHECK(sk && gv_hnsw_sketch_reserve(sk, N) == 0, "sketch: create");
            for (size_t i = 0; i < N; ++i) CHECK(gv_hnsw_sketch_set(sk, i, v + i * dim) == 0, "sketch: set");
            sk->n = N;
            int bad = 0, sharp = 0, under = 0;
            for (int q = 0; q < NQ; ++q) {
                float *qv = v + (size_t)(q * 17 + 1) * dim, low[N];
                for (size_t m = 0; m < 3; ++m) {
                    GV_HNSWSketchQuery sq;
                    CHECK(gv_hnsw_sketch_query(&sq, sk, qv, metrics[m]) == 0, "sketch: query");
                    gv_hnsw_sketch_bounds(&sq, 0, N, low);
                    const uint8_t *codes[N];
                    float est[N];
                    for (size_t i = 0; i < N; ++i) codes[i] = gv_hnsw_sketch_code(sk, i);
                    gv_hnsw_sketch_estimates(&sq, codes, N, est);
                    for (size_t i = 0; i < N; ++i) under += est[i] + 1e-4f * (1.0f + fabsf(est[i])) < low[i];
                    gv_hnsw_sketch_query_free(&sq);
                    for (size_t i = 0; i < N; ++i) {
                        float t = ref_dist(qv, v + i * dim, dim, metrics[m]);
                        bad += low[i] > t + 1e-3f * (1.0f + fabsf(t));
                        sharp += m == 0 && low[i] > 0.3f * t;
                    }
                }
            }
            if (bad > 3 * N * NQ / 200) fprintf(stderr, "dim %zu kind %d: %d of %d above\n", dim, kind, bad, 3 * N * NQ);
            CHECK(bad <= 3 * N * NQ / 200, "sketch: bounds stay below the distance");
            CHECK(under == 0, "sketch: estimates are not below the bounds");
            CHECK(dim < 768 || sharp > N * NQ / 2, "sketch: bounds are useful at 768 dimensions");
            gv_hnsw_sketch_drop(sk, 10);
            CHECK(sk->n == N - 10 && sk->base == 10, "sketch: drop moves the base");
            gv_hnsw_sketch_free(sk);
        }
        free(v);
        free(c);
    }
    return 0;
}

static float g_rows[ROWS][DIM];

static void make_rows(void) {
    static float centre[64][DIM];
    for (int c = 0; c < 64; ++c) fill(centre[c], DIM, 0);
    for (int i = 0; i < ROWS; ++i) {
        int c = (int)(((unsigned)i * 2654435761u) >> 26);
        for (int j = 0; j < DIM; ++j) g_rows[i][j] = centre[c][j] + 0.4f * rnd();
    }
}

/** Recall@K of @p db (or @p index) over the first @p n rows. */
static double recall(GV_Database *db, void *index, size_t n) {
    int hit = 0, nq = 40;
    for (int q = 0; q < nq; ++q) {
        const float *qv = g_rows[(size_t)q * 97 % n];
        float best[K];
        gv_test_nearest_l2(g_rows[0], n, DIM, qv, K, best, NULL);
        GV_SearchResult res[K];
        memset(res, 0, sizeof(res));
        GV_Vector v = {DIM, (float *)qv, NULL};
        int got = db ? db_search(db, qv, K, res, GV_DISTANCE_EUCLIDEAN)
                     : gv_hnsw_search(index, &v, K, res, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
        for (int i = 0; i < got; ++i) hit += res[i].distance <= sqrtf(best[K - 1]) + 1e-4f;
        gv_search_results_free(res, K);
    }
    return hit / (double)(nq * K);
}

/** Index over g_rows[0..n) with nothing linked past the first @p linked rows. */
static void *deferred_index(size_t linked, size_t n) {
    void *ix = gv_hnsw_create(DIM, NULL, NULL);
    for (size_t i = 0; ix && i < n; ++i) {
        GV_Vector v = {DIM, g_rows[i], NULL};
        if (gv_hnsw_insert_deferred(ix, &v, NULL) != 0) return NULL;
        if (i + 1 == linked && gv_hnsw_link_vectors(ix, NULL, 0, 4) != 0) return NULL;
    }
    return ix;
}

static int test_tail_scan(void) {
    void *ix = deferred_index(2000, ROWS);
    CHECK(ix && gv_hnsw_unlinked_count(ix) == ROWS - 2000, "tail: pending rows");
    const GV_HNSWSketch *tail = ((const GV_HNSWIndex *)ix)->tail;
    CHECK(tail && tail->n == 0, "tail: inserts leave the sketches to others");
    CHECK(recall(NULL, ix, ROWS) >= 0.99, "tail: recall with nothing sketched");
    for (int i = 0; i < 5; ++i) gv_hnsw_tail_extend(ix);
    CHECK(tail->n > 0 && tail->base + tail->n < ROWS, "tail: part of it is sketched");
    CHECK(recall(NULL, ix, ROWS) >= 0.99, "tail: recall with a partly sketched tail");
    for (int i = 0; i < ROWS; ++i) gv_hnsw_tail_extend(ix);
    CHECK(tail->base + tail->n + 64 > ROWS, "tail: sketches catch up");
    CHECK(recall(NULL, ix, ROWS) >= 0.99, "tail: recall with a pending tail");
    CHECK(gv_hnsw_update(ix, ROWS - 1, g_rows[0], DIM) == 0, "tail: update of a pending row");
    GV_Vector q = {DIM, g_rows[0], NULL};
    GV_SearchResult two[2];
    CHECK(gv_hnsw_search(ix, &q, 2, two, GV_DISTANCE_EUCLIDEAN, NULL, NULL) == 2, "tail: search");
    CHECK(two[0].distance < 1e-4f && two[1].distance < 1e-4f, "tail: updated pending row is found");
    gv_search_results_free(two, 2);
    CHECK(gv_hnsw_update(ix, ROWS - 1, g_rows[ROWS - 1], DIM) == 0, "tail: update back");
    while (gv_hnsw_link_next(ix) > 0) {
    }
    CHECK(gv_hnsw_unlinked_count(ix) == 0 && recall(NULL, ix, ROWS) >= 0.98, "tail: drained");
    gv_hnsw_tail_release(ix);
    gv_hnsw_destroy(ix);
    return 0;
}

/** @brief Links overtake the sketches between inserts: the tail moves on to the pending rows and stays searchable. */
static int test_tail_overtaken(void) {
    void *ix = deferred_index(2000, 4000);
    CHECK(ix, "overtaken: index");
    const GV_HNSWIndex *h = (const GV_HNSWIndex *)ix;
    for (int i = 0; i < 3; ++i) gv_hnsw_tail_extend(ix);
    for (int i = 0; i < 1000; ++i) CHECK(gv_hnsw_link_next(ix) > 0, "overtaken: link");
    CHECK(h->tail->base + h->tail->n < gv_hnsw_link_floor(ix), "overtaken: links are past the sketches");
    for (size_t i = 4000; i < 5000; ++i) {
        GV_Vector v = {DIM, g_rows[i], NULL};
        CHECK(gv_hnsw_insert_deferred(ix, &v, NULL) == 0, "overtaken: insert");
        gv_hnsw_tail_extend(ix);
    }
    CHECK(h->tail->base >= 3000 && h->tail->base + h->tail->n > 4000, "overtaken: sketches restart at the watermark");
    CHECK(recall(NULL, ix, 5000) >= 0.98, "overtaken: recall");
    gv_hnsw_destroy(ix);
    return 0;
}

enum { WALK_ROUNDS = 20000 };

/** A reader walking one node's links while they are chosen anew. */
typedef struct {
    const GV_HNSWIndex *ix;
    int32_t want;   /**< Link the reader looks for. */
    int round;      /**< 0 while the writer prepares the next one. */
    int seen_round;
    uint8_t missed[WALK_ROUNDS + 1];
} Walk;

static int walk_finds(const GV_HNSWIndex *ix, int32_t want) {
    const int32_t *nb = gv_hnsw_nb_begin(ix, 0, 0);
    for (size_t i = 0; i < gv_hnsw_max_nb(ix, 0); ++i) {
        int32_t v = gv_hnsw_nb_load(&nb[i]);
        if (v < 0) return 0;
        if (v == want) return 1;
    }
    return 0;
}

static void *walk_run(void *arg) {
    Walk *w = (Walk *)arg;
    for (int r; (r = __atomic_load_n(&w->round, __ATOMIC_ACQUIRE)) <= WALK_ROUNDS;) {
        if (r == 0) continue;
        int32_t want = __atomic_load_n(&w->want, __ATOMIC_RELAXED);
        int ok = walk_finds(w->ix, want);
        if (!ok && __atomic_load_n(&w->round, __ATOMIC_ACQUIRE) == r) w->missed[r] = 1;
        __atomic_store_n(&w->seen_round, r, __ATOMIC_RELEASE);
    }
    return NULL;
}

/** @brief A link that is there before and after a node's links are chosen anew is there for every reader in between. */
static int test_links_stay_visible(void) {
    void *ix = deferred_index(2000, 2000);
    CHECK(ix, "walk: index");
    GV_HNSWIndex *h = (GV_HNSWIndex *)ix;
    static Walk w;
    static uint8_t stayed[WALK_ROUNDS + 1];
    w.ix = h;
    w.want = gv_hnsw_nb_load(gv_hnsw_nb_begin(h, 0, 0));
    w.round = w.seen_round = 0;
    pthread_t th;
    CHECK(pthread_create(&th, NULL, walk_run, &w) == 0, "walk: thread");
    for (int r = 1; r <= WALK_ROUNDS; ++r) {
        const int32_t *nb = gv_hnsw_nb_begin(h, 0, 0);
        size_t n = 0, cand[6];
        while (n < gv_hnsw_max_nb(h, 0) && gv_hnsw_nb_load(&nb[n]) >= 0) ++n;
        for (size_t i = 0; i < n; i += 2) {
            size_t other = 1 + (size_t)((rnd() + 0.5f) * 1998.0f);
            if (!walk_finds(h, (int32_t)other)) gv_hnsw_swap_link(h, 0, i, gv_hnsw_nb_load(&nb[i]), other);
        }
        __atomic_store_n(&w.want, gv_hnsw_nb_load(&nb[(size_t)r % n]), __ATOMIC_RELAXED);
        __atomic_store_n(&w.round, r, __ATOMIC_RELEASE);
        while (__atomic_load_n(&w.seen_round, __ATOMIC_ACQUIRE) != r) {
        }
        for (size_t i = 0; i < 6; ++i) cand[i] = 1 + (size_t)((rnd() + 0.5f) * 1998.0f);
        gv_hnsw_offer_links(h, 0, 0, cand, 6);
        if (r % 5 == 0 && (int32_t)cand[0] != w.want) gv_hnsw_fill_link(h, 0, cand[0], 0, 0);
        stayed[r] = (uint8_t)walk_finds(h, w.want);
        __atomic_store_n(&w.round, r == WALK_ROUNDS ? r + 1 : 0, __ATOMIC_RELEASE);
    }
    pthread_join(th, NULL);
    int kept = 0, missed = 0;
    for (int r = 1; r <= WALK_ROUNDS; ++r) {
        kept += stayed[r];
        missed += stayed[r] && w.missed[r];
    }
    printf("walk: %d links stayed, readers missed %d\n", kept, missed);
    CHECK(kept > WALK_ROUNDS / 10, "walk: links stay");
    CHECK(missed == 0, "walk: a link that stays is never out of sight");
    gv_hnsw_destroy(ix);
    return 0;
}

static int write_links(const char *path, void *ix, uint64_t gen) {
    GV_HNSWLinksWriter w;
    FILE *f = fopen(path, "wb");
    if (!f || gv_hnsw_links_begin(&w, ix, gen, f) != 0) return -1;
    int more;
    while ((more = gv_hnsw_links_copy(&w, ix, 100)) > 0)
        if (gv_hnsw_links_flush(&w) != 0) return -1;
    int rc = gv_hnsw_links_end(&w, more == 0);
    return fclose(f) == 0 ? rc : -1;
}

static long adopt(const char *path, void *ix, uint64_t gen, const size_t *changed, size_t n) {
    FILE *f = fopen(path, "rb");
    if (!f) return -2;
    long rc = gv_hnsw_links_adopt(ix, f, gen, 0, changed, n);
    fclose(f);
    return rc;
}

static int test_links_file(void) {
    char path[256];
    gv_test_make_temp_path(path, sizeof(path), "links", ".bin");
    void *a = deferred_index(4000, 5000);
    CHECK(a && write_links(path, a, 7) == 0, "links: write");
    gv_hnsw_destroy(a);

    void *b = deferred_index(0, ROWS);
    size_t changed[2] = {5, 77};
    CHECK(adopt(path, b, 8, NULL, 0) == -1, "links: other generation refused");
    long n = adopt(path, b, 7, changed, 2);
    CHECK(n > 3900 && n <= 3998, "links: linked rows adopted, changed ones left out");
    CHECK(gv_hnsw_unlinked_count(b) == ROWS - (size_t)n, "links: the rest stays pending");
    CHECK(recall(NULL, b, ROWS) >= 0.98, "links: searchable before linking");
    CHECK(gv_hnsw_link_vectors(b, NULL, 0, 4) == 0 && gv_hnsw_unlinked_count(b) == 0, "links: rest linked");
    CHECK(recall(NULL, b, ROWS) >= 0.98, "links: recall after linking the rest");
    gv_hnsw_destroy(b);

    void *shorter = deferred_index(0, 3000);
    CHECK(adopt(path, shorter, 7, NULL, 0) > 2900, "links: rows the log lost are ignored");
    CHECK(recall(NULL, shorter, 3000) >= 0.98, "links: shorter index searchable");
    gv_hnsw_destroy(shorter);

    float keep[DIM];
    void *other = gv_hnsw_create(DIM, NULL, NULL);
    for (int i = 0; i < 5000; ++i) {
        fill(keep, DIM, 0);
        GV_Vector v = {DIM, keep, NULL};
        CHECK(gv_hnsw_insert_deferred(other, &v, NULL) == 0, "links: other data");
    }
    CHECK(adopt(path, other, 7, NULL, 0) == -1, "links: other vectors refused");
    CHECK(gv_hnsw_unlinked_count(other) == 4999, "links: a refused file changes nothing");

    CHECK(gv_test_flip_byte(path, 5000, 0x10) == 0, "links: damage");
    CHECK(adopt(path, other, 7, NULL, 0) == -1, "links: damaged file refused");
    CHECK(gv_test_write_file(path, "short", 5) == 0, "links: truncate");
    CHECK(adopt(path, other, 7, NULL, 0) == -1, "links: truncated file refused");
    gv_hnsw_destroy(other);
    remove(path);
    return 0;
}

static int add_rows(GV_Database *db, size_t from, size_t n) { return db_add_vectors(db, g_rows[from], n, DIM); }

static int test_reopen_from_log(void) {
    char path[256], wal[300], links[320], lock[300];
    gv_test_make_temp_path(path, sizeof(path), "links_db", ".db");
    snprintf(wal, sizeof(wal), "%s.wal", path);
    snprintf(links, sizeof(links), "%s.wal.links", path);
    snprintf(lock, sizeof(lock), "%s.lock", path);
    GV_Database *db = db_open(path, DIM, GV_INDEX_TYPE_HNSW);
    CHECK(db && add_rows(db, 0, 5000) == 0 && db_wait_indexed(db) == 0, "reopen: first load");
    CHECK(db_delete_vector_by_index(db, 4321) == 0, "reopen: delete");
    if (gv_test_file_exists(links)) db_links_checkpoint(db);
    db_close(db);
    CHECK(gv_test_file_exists(links), "reopen: close leaves a links file");

    db = db_open(path, DIM, GV_INDEX_TYPE_HNSW);
    CHECK(db && db_count(db) == 5000, "reopen: rows replayed");
    CHECK(gv_hnsw_unlinked_count(db->hnsw_index) < 200, "reopen: links reused");
    CHECK(recall(db, NULL, 5000) >= 0.97, "reopen: recall");
    CHECK(add_rows(db, 5000, 1000) == 0, "reopen: more rows");
    CHECK(db_update_vector(db, 10, g_rows[11], DIM) == 0 && db_update_vector(db, 10, g_rows[10], DIM) == 0,
          "reopen: updates");
    db_close(db);

    CHECK(gv_test_write_file(links, "junk", 4) == 0, "reopen: damage links");
    db = db_open(path, DIM, GV_INDEX_TYPE_HNSW);
    CHECK(db && db_count(db) == ROWS, "reopen: damaged links cost no rows");
    CHECK(recall(db, NULL, ROWS) >= 0.97, "reopen: queryable while linking");
    CHECK(db_wait_indexed(db) == 0 && gv_hnsw_unlinked_count(db->hnsw_index) == 0, "reopen: linked again");
    CHECK(recall(db, NULL, ROWS) >= 0.97, "reopen: recall after linking");
    CHECK(db_save(db, NULL) == 0, "reopen: save");
    db_close(db);

    db = db_open(path, DIM, GV_INDEX_TYPE_HNSW);
    CHECK(db && db_count(db) == ROWS && gv_hnsw_unlinked_count(db->hnsw_index) == 0, "reopen: from snapshot");
    CHECK(add_rows(db, 0, FEW) == 0 && db_wait_indexed(db) == 0, "reopen: rows on top of the snapshot");
    db_links_checkpoint(db);
    db_close(db);

    db = db_open(path, DIM, GV_INDEX_TYPE_HNSW);
    CHECK(db && db_count(db) == ROWS + FEW, "reopen: snapshot and log rows");
    CHECK(gv_hnsw_unlinked_count(db->hnsw_index) < 200, "reopen: links reused over a mapped snapshot");
    CHECK(((const GV_HNSWIndex *)db->hnsw_index)->nb_region.addr == NULL, "reopen: the mapped links were released");
    GV_SearchResult hit[2];
    CHECK(db_search(db, g_rows[42], 2, hit, GV_DISTANCE_EUCLIDEAN) == 2, "reopen: search over a mapped snapshot");
    CHECK(hit[0].distance < 1e-4f && hit[1].distance < 1e-4f, "reopen: finds the row and its copy");
    gv_search_results_free(hit, 2);
    CHECK(add_rows(db, 0, 100) == 0 && db_save(db, NULL) == 0, "reopen: write and save after reuse");
    db_close(db);
    remove(path);
    remove(wal);
    remove(links);
    remove(lock);
    return 0;
}

enum { WIDE = 256, WIDE_ROWS = 5000, WIDE_QUERIES = 40 };

/** @brief Rows in clusters of @p per around centres one unit apart a dimension, @p spread wide. */
static float *wide_rows(size_t per, float spread) {
    float *v = malloc(sizeof(float) * WIDE_ROWS * WIDE), c[WIDE];
    for (size_t i = 0; v && i < WIDE_ROWS; ++i) {
        if (i % per == 0) fill(c, WIDE, 0);
        for (size_t j = 0; j < WIDE; ++j) v[i * WIDE + j] = c[j] + spread * rnd();
    }
    return v;
}

/** @brief Recall@K of @p ix over the live ones of @p rows by @p metric; -1 when a deleted row comes back. */
static double wide_recall(void *ix, const float *rows, const uint8_t *dead, size_t ef, GV_DistanceType metric) {
    int hit = 0;
    for (size_t q = 0; q < WIDE_QUERIES; ++q) {
        const float *x = rows + q * 113 % WIDE_ROWS * WIDE;
        float best[K];
        for (int k = 0; k < K; ++k) best[k] = INFINITY;
        for (size_t i = 0; i < WIDE_ROWS; ++i) {
            float d = dead && dead[i] ? INFINITY : gv_distance_raw(x, rows + i * WIDE, WIDE, metric);
            for (int k = 0; k < K; ++k)
                if (d < best[k]) { float u = best[k]; best[k] = d; d = u; }
        }
        GV_SearchResult r[K];
        int n = gv_hnsw_search_ids(ix, x, WIDE, K, ef, metric, NULL, r);
        for (int i = 0; i < n; ++i) {
            if (dead && dead[r[i].id]) return -1.0;
            hit += r[i].distance <= best[K - 1] + 1e-4f * (1.0f + fabsf(best[K - 1]));
        }
    }
    return hit / (double)(WIDE_QUERIES * K);
}

static void *wide_index(const float *rows, GV_DistanceType metric, int sq8) {
    GV_HNSWConfig cfg = {.M = 16, .efConstruction = 100, .efSearch = 50, .distance_type = metric, .sq8 = sq8};
    void *ix = gv_hnsw_create(WIDE, &cfg, NULL);
    for (size_t i = 0; ix && i < WIDE_ROWS; ++i)
        if (gv_hnsw_insert_raw(ix, rows + i * WIDE, WIDE) != 0) return NULL;
    return ix;
}

/** @brief 1 when every sketch of @p h is the one its vector, links and deleted flag call for. */
static int sketches_true(const GV_HNSWIndex *h) {
    size_t stride = h->tail->stride, code = h->tail->bits / 8;
    uint8_t *want = calloc(1, stride);
    int ok = want != NULL;
    for (size_t i = 0; ok && i < h->tail->n; ++i) {
        const uint8_t *have = gv_hnsw_sketch_code(h->tail, i);
        ok = gv_hnsw_sketch_encode(h->tail, soa_storage_row(h->soa_storage, h->nodes[i].vector_index), want) == 0 &&
             memcmp(have, want, code) == 0 && gv_hnsw_sketch_terms(h->tail, have)->tag == gv_hnsw_tag(h, i) &&
             gv_hnsw_sketch_terms(h->tail, have)->norm2 == gv_hnsw_sketch_terms(h->tail, want)->norm2;
    }
    free(want);
    return ok;
}

/** @brief Save @p ix as sections and map it again into @p st; NULL on failure. */
static void *remap(void *ix, GV_SoAStorage *st) {
    char path[256];
    void *back = NULL;
    GV_PfWriter w;
    gv_test_make_temp_path(path, sizeof(path), "sketches", ".bin");
    FILE *f = fopen(path, "wb");
    if (!f || gv_pfw_open(&w, f) != 0 || gv_hnsw_save_sections(ix, &w) != 0 || gv_pfw_finish(&w) != 0 || fclose(f) != 0) return NULL;
    f = fopen(path, "rb");
    GV_PageFile *pf = f ? gv_pf_open(f, path) : NULL;
    if (pf && gv_hnsw_load_sections(&back, pf, WIDE, st) != 0) back = NULL;
    if (pf) {
        gv_pf_opened(pf, 0);
        gv_pf_unref(pf);
    }
    if (f) fclose(f);
    remove(path);
    return back;
}

/** @brief Walks on sketches keep their recall and their rows right through deletes, updates, snapshots and old files. */
static int test_sketch_walk(void) {
    const GV_DistanceType metrics[] = {GV_DISTANCE_EUCLIDEAN, GV_DISTANCE_COSINE};
    float *rows = wide_rows(50, 1.0f);
    CHECK(rows, "sketch walk: rows");
    for (int m = 0; m < 2; ++m) {
        static uint8_t dead[WIDE_ROWS];
        memset(dead, 0, sizeof(dead));
        void *ix = wide_index(rows, metrics[m], 0);
        GV_HNSWIndex *h = (GV_HNSWIndex *)ix;
        CHECK(ix && h->tail_all && h->tail->n + 64 > WIDE_ROWS, "sketch walk: inserts leave sketches behind");
        CHECK(sketches_true(h), "sketch walk: sketches match rows");
        CHECK(wide_recall(ix, rows, NULL, 50, metrics[m]) >= 0.95, "sketch walk: recall");
        for (size_t i = 0; i < WIDE_ROWS; i += 3) {
            CHECK(gv_hnsw_delete_by_vector_index(ix, i) == 0, "sketch walk: delete");
            dead[i] = 1;
        }
        CHECK(wide_recall(ix, rows, dead, 50, metrics[m]) >= 0.95, "sketch walk: recall without the deleted rows");
        float keep[WIDE];
        memcpy(keep, rows + 7 * WIDE, sizeof(keep));
        for (size_t j = 0; j < WIDE; ++j) rows[7 * WIDE + j] = rows[4001 * WIDE + j] + 0.01f * rnd();
        CHECK(gv_hnsw_update_by_vector_index(ix, 7, rows + 7 * WIDE, WIDE) == 0, "sketch walk: update");
        GV_SearchResult r[1];
        CHECK(gv_hnsw_search_ids(ix, rows + 7 * WIDE, WIDE, 1, 50, metrics[m], NULL, r) == 1 && r[0].id == 7,
              "sketch walk: updated row is found at its new place");
        CHECK(sketches_true(h), "sketch walk: sketches follow deletes and updates");

        for (int old = 0; old < 2; ++old) {
            h->tail_all = !old;
            GV_SoAStorage *st = soa_storage_create(WIDE, 0);
            void *back = remap(ix, st);
            h->tail_all = 1;
            GV_HNSWIndex *b = (GV_HNSWIndex *)back;
            CHECK(back && b->tail_all == !old, "sketch walk: a file has sketches when its index had");
            CHECK(old || (b->tail->n == WIDE_ROWS && sketches_true(b)), "sketch walk: mapped sketches are complete");
            CHECK(wide_recall(back, rows, dead, 50, metrics[m]) >= 0.95, "sketch walk: recall after reopening");
            for (int i = 0; i < 200; ++i) (void)wide_recall(back, rows, dead, 10, metrics[m]);
            CHECK(b->tail_all && b->tail->n + 64 > WIDE_ROWS && sketches_true(b), "sketch walk: queries sketch an old file");
            for (size_t i = 0; i < 200; ++i) CHECK(gv_hnsw_insert_raw(back, rows + i * WIDE, WIDE) == 0, "sketch walk: insert after reopening");
            CHECK(b->tail->n + 64 > b->count && sketches_true(b), "sketch walk: new rows are sketched too");
            gv_hnsw_destroy(back);
            soa_storage_destroy(st);
        }
        gv_hnsw_destroy(ix);
        memcpy(rows + 7 * WIDE, keep, sizeof(keep));
    }
    free(rows);
    return 0;
}

/** @brief Rows crowded closer together than sketches or codes can tell apart are found as well as on floats. */
static int test_sketch_crowds(void) {
    const float spread[] = {0.05f, 0.001f};
    for (int c = 0; c < 2; ++c) {
        float *rows = wide_rows(60, spread[c]);
        void *ix = rows ? wide_index(rows, GV_DISTANCE_EUCLIDEAN, 0) : NULL, *floats = rows ? wide_index(rows, GV_DISTANCE_EUCLIDEAN, -1) : NULL;
        CHECK(ix && floats && ((GV_HNSWIndex *)ix)->tail_all, "crowds: index");
        double got = wide_recall(ix, rows, NULL, 100, GV_DISTANCE_EUCLIDEAN), want = wide_recall(floats, rows, NULL, 100, GV_DISTANCE_EUCLIDEAN);
        printf("crowds %g: recall %.3f, on floats %.3f\n", (double)spread[c], got, want);
        CHECK(got >= want - 0.03, "crowds: recall holds against the float graph");
        gv_hnsw_destroy(ix);
        gv_hnsw_destroy(floats);
        free(rows);
    }
    return 0;
}

int main(void) {
    make_rows();
    int failed = 0;
    failed |= test_sketch_bounds();
    failed |= test_sketch_walk();
    failed |= test_sketch_crowds();
    failed |= test_tail_scan();
    failed |= test_tail_overtaken();
    failed |= test_links_stay_visible();
    failed |= test_links_file();
    failed |= test_reopen_from_log();
    if (!failed) printf("hnsw links: all tests passed\n");
    return failed ? 1 : 0;
}
