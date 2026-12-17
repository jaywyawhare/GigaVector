#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gigavector.h"
#include "index/hnsw.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg)                         \
    do {                                          \
        if (!(cond)) {                            \
            fprintf(stderr, "FAIL: %s\n", msg);   \
            return -1;                            \
        }                                         \
    } while (0)

#define DIM 16
#define N_WRITERS 4
#define N_READERS 4
#define PER_WRITER 400
#define N_SEED 64
#define TOTAL (N_SEED + N_WRITERS * PER_WRITER)
#define K 10
#define N_QUERIES 100

static float g_vecs[TOTAL][DIM];

static void fill_random(float *v, size_t dim, unsigned int *seed) {
    for (size_t i = 0; i < dim; ++i) {
        *seed = *seed * 1103515245u + 12345u;
        v[i] = (float)((*seed >> 8) & 0xFFFF) / 65536.0f;
    }
}

static float l2(const float *a, const float *b) {
    float s = 0.0f;
    for (size_t i = 0; i < DIM; ++i) { float d = a[i] - b[i]; s += d * d; }
    return sqrtf(s);
}

/** Recall@K of @p got against a brute-force scan of all TOTAL vectors. */
static double recall_of(const float *q, const GV_SearchResult *res, int got) {
    float best[K];
    for (int i = 0; i < K; ++i) best[i] = INFINITY;
    for (size_t r = 0; r < TOTAL; ++r) {
        float d = l2(q, g_vecs[r]);
        if (d >= best[K - 1]) continue;
        int j = K - 1;
        while (j > 0 && best[j - 1] > d) { best[j] = best[j - 1]; --j; }
        best[j] = d;
    }
    int hit = 0;
    for (int i = 0; i < got && i < K; ++i) {
        if (res[i].distance <= best[K - 1] + 1e-4f) hit++;
    }
    return (double)hit / K;
}

typedef struct {
    GV_Database *db;
    int id;
    volatile int *stop;
    int failed;
    int searches;
} Worker;

static void *writer(void *arg) {
    Worker *w = (Worker *)arg;
    for (int i = 0; i < PER_WRITER; ++i) {
        if (db_add_vector(w->db, g_vecs[N_SEED + w->id * PER_WRITER + i], DIM) != 0) {
            w->failed = 1;
            return NULL;
        }
    }
    return NULL;
}

static void *reader(void *arg) {
    Worker *w = (Worker *)arg;
    unsigned int seed = 1000u + (unsigned int)w->id;
    float q[DIM];
    while (!__atomic_load_n(w->stop, __ATOMIC_ACQUIRE)) {
        fill_random(q, DIM, &seed);
        GV_SearchResult res[K];
        int n = db_search(w->db, q, K, res, GV_DISTANCE_EUCLIDEAN);
        if (n < 0) { w->failed = 1; return NULL; }
        for (int j = 0; j < n; ++j) {
            float d = res[j].distance;
            if (!(d >= 0.0f) || isinf(d) || (j > 0 && d < res[j - 1].distance)) w->failed = 1;
            if (res[j].vector && fabsf(l2(q, res[j].vector->data) - d) > 1e-3f) w->failed = 1;
        }
        gv_search_results_free(res, (size_t)(n > 0 ? n : 0));
        w->searches++;
    }
    return NULL;
}

/** N writers insert through the db API while M readers search. */
static int test_db_concurrent_insert_search(void) {
    unsigned int seed = 42;
    for (size_t i = 0; i < TOTAL; ++i) fill_random(g_vecs[i], DIM, &seed);

    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_HNSW);
    if (db == NULL) return 0;
    for (int i = 0; i < N_SEED; ++i) ASSERT(db_add_vector(db, g_vecs[i], DIM) == 0, "seed insert");

    volatile int stop = 0;
    pthread_t wt[N_WRITERS], rt[N_READERS];
    Worker wa[N_WRITERS], ra[N_READERS];
    memset(wa, 0, sizeof(wa));
    memset(ra, 0, sizeof(ra));
    for (int i = 0; i < N_READERS; ++i) {
        ra[i].db = db; ra[i].id = i; ra[i].stop = &stop;
        ASSERT(pthread_create(&rt[i], NULL, reader, &ra[i]) == 0, "spawn reader");
    }
    for (int i = 0; i < N_WRITERS; ++i) {
        wa[i].db = db; wa[i].id = i; wa[i].stop = &stop;
        ASSERT(pthread_create(&wt[i], NULL, writer, &wa[i]) == 0, "spawn writer");
    }
    for (int i = 0; i < N_WRITERS; ++i) pthread_join(wt[i], NULL);
    __atomic_store_n(&stop, 1, __ATOMIC_RELEASE);
    for (int i = 0; i < N_READERS; ++i) pthread_join(rt[i], NULL);

    for (int i = 0; i < N_WRITERS; ++i) ASSERT(!wa[i].failed, "every concurrent insert succeeded");
    int searches = 0;
    for (int i = 0; i < N_READERS; ++i) {
        ASSERT(!ra[i].failed, "concurrent searches return well-formed, ordered results");
        searches += ra[i].searches;
    }
    ASSERT(searches > 0, "readers ran during the inserts");
    ASSERT(database_count(db) == TOTAL, "count equals seed + all inserts");
    ASSERT(db_wait_indexed(db) == 0, "background linking drains");
    ASSERT(gv_hnsw_unlinked_count(db->hnsw_index) == 0, "every node is linked after db_wait_indexed");

    gv_hnsw_set_ef_search(db->hnsw_index, 128);
    double sum = 0.0;
    unsigned int qs = 777;
    for (int qi = 0; qi < N_QUERIES; ++qi) {
        float q[DIM];
        fill_random(q, DIM, &qs);
        GV_SearchResult res[K];
        int n = db_search(db, q, K, res, GV_DISTANCE_EUCLIDEAN);
        ASSERT(n == K, "post-insert search returns k results");
        sum += recall_of(q, res, n);
        gv_search_results_free(res, (size_t)n);
    }
    double recall = sum / N_QUERIES;
    if (recall < 0.9) fprintf(stderr, "recall@%d = %.3f\n", K, recall);
    ASSERT(recall >= 0.9, "recall@10 vs brute force >= 0.9 after concurrent build");
    db_close(db);
    return 0;
}

typedef struct {
    void *idx;
    pthread_rwlock_t *lock;
    int id;
    volatile int *stop;
    int failed;
} IdxWorker;

static void *idx_writer(void *arg) {
    IdxWorker *w = (IdxWorker *)arg;
    for (int i = 0; i < PER_WRITER; ++i) {
        GV_Vector v = {.dimension = DIM, .data = g_vecs[N_SEED + w->id * PER_WRITER + i], .metadata = NULL};
        size_t vi = 0;
        pthread_rwlock_wrlock(w->lock);
        int rc = gv_hnsw_insert_deferred(w->idx, &v, &vi);
        pthread_rwlock_unlock(w->lock);
        if (rc != 0) { w->failed = 1; return NULL; }
        pthread_rwlock_rdlock(w->lock);
        rc = gv_hnsw_link_vector(w->idx, vi);
        pthread_rwlock_unlock(w->lock);
        if (rc != 0) { w->failed = 1; return NULL; }
    }
    return NULL;
}

static void *idx_reader(void *arg) {
    IdxWorker *w = (IdxWorker *)arg;
    unsigned int seed = 99u + (unsigned int)w->id;
    float q[DIM];
    while (!__atomic_load_n(w->stop, __ATOMIC_ACQUIRE)) {
        fill_random(q, DIM, &seed);
        GV_Vector qv = {.dimension = DIM, .data = q, .metadata = NULL};
        GV_SearchResult res[K];
        pthread_rwlock_rdlock(w->lock);
        int n = gv_hnsw_search(w->idx, &qv, K, res, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
        size_t cnt = gv_hnsw_count(w->idx);
        pthread_rwlock_unlock(w->lock);
        if (n < 0) { w->failed = 1; return NULL; }
        for (int j = 0; j < n; ++j) {
            if (res[j].id >= cnt) w->failed = 1;
            if (res[j].vector) vector_destroy((GV_Vector *)res[j].vector);
        }
    }
    return NULL;
}

/** Deferred insert under an exclusive lock, then link and search under a shared one. */
static int test_index_two_phase_protocol(void) {
    GV_HNSWConfig cfg = {0};
    cfg.M = 16;
    cfg.efConstruction = 100;
    void *idx = gv_hnsw_create(DIM, &cfg, NULL);
    ASSERT(idx != NULL, "create");
    for (int i = 0; i < N_SEED; ++i) ASSERT(gv_hnsw_insert_raw(idx, g_vecs[i], DIM) == 0, "seed");

    pthread_rwlock_t lock;
    pthread_rwlockattr_t attr;
    pthread_rwlockattr_init(&attr);
#ifdef __GLIBC__
    pthread_rwlockattr_setkind_np(&attr, PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP);
#endif
    pthread_rwlock_init(&lock, &attr);
    pthread_rwlockattr_destroy(&attr);
    volatile int stop = 0;
    pthread_t wt[N_WRITERS], rt[N_READERS];
    IdxWorker wa[N_WRITERS], ra[N_READERS];
    memset(wa, 0, sizeof(wa));
    memset(ra, 0, sizeof(ra));
    for (int i = 0; i < N_READERS; ++i) {
        ra[i].idx = idx; ra[i].lock = &lock; ra[i].id = i; ra[i].stop = &stop;
        ASSERT(pthread_create(&rt[i], NULL, idx_reader, &ra[i]) == 0, "spawn idx reader");
    }
    for (int i = 0; i < N_WRITERS; ++i) {
        wa[i].idx = idx; wa[i].lock = &lock; wa[i].id = i; wa[i].stop = &stop;
        ASSERT(pthread_create(&wt[i], NULL, idx_writer, &wa[i]) == 0, "spawn idx writer");
    }
    for (int i = 0; i < N_WRITERS; ++i) pthread_join(wt[i], NULL);
    __atomic_store_n(&stop, 1, __ATOMIC_RELEASE);
    for (int i = 0; i < N_READERS; ++i) pthread_join(rt[i], NULL);
    pthread_rwlock_destroy(&lock);

    for (int i = 0; i < N_WRITERS; ++i) ASSERT(!wa[i].failed, "deferred insert + link succeeded");
    for (int i = 0; i < N_READERS; ++i) ASSERT(!ra[i].failed, "shared-mode search saw only valid ids");
    ASSERT(gv_hnsw_count(idx) == TOTAL, "index count");
    ASSERT(gv_hnsw_unlinked_count(idx) == 0, "no node left pending");

    gv_hnsw_set_ef_search(idx, 128);
    double sum = 0.0;
    unsigned int qs = 4242;
    for (int qi = 0; qi < N_QUERIES; ++qi) {
        float q[DIM];
        fill_random(q, DIM, &qs);
        GV_Vector qv = {.dimension = DIM, .data = q, .metadata = NULL};
        GV_SearchResult res[K];
        int n = gv_hnsw_search(idx, &qv, K, res, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
        ASSERT(n == K, "index search returns k");
        sum += recall_of(q, res, n);
        for (int j = 0; j < n; ++j) vector_destroy((GV_Vector *)res[j].vector);
    }
    ASSERT(sum / N_QUERIES >= 0.9, "index recall@10 >= 0.9 after concurrent two-phase build");
    gv_hnsw_destroy(idx);
    return 0;
}

/** Pending nodes are unreachable until linked, save drains them, and update/delete handle them. */
static int test_pending_nodes(void) {
    const size_t n = 200;
    GV_HNSWConfig cfg = {0};
    cfg.M = 8;
    void *idx = gv_hnsw_create(DIM, &cfg, NULL);
    ASSERT(idx != NULL, "pending: create");
    for (size_t i = 0; i < n; ++i) {
        GV_Vector v = {.dimension = DIM, .data = g_vecs[i], .metadata = NULL};
        size_t vi = 0;
        ASSERT(gv_hnsw_insert_deferred(idx, &v, &vi) == 0 && vi == i, "pending: deferred insert");
    }
    ASSERT(gv_hnsw_unlinked_count(idx) == n - 1, "pending: all but the entry node pending");

    GV_Vector q = {.dimension = DIM, .data = g_vecs[n - 1], .metadata = NULL};
    GV_SearchResult res[K];
    int got = gv_hnsw_search(idx, &q, K, res, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(got == K && res[0].id == n - 1 && res[0].distance < 1e-6f, "pending: unlinked rows are found exactly");
    for (int i = 0; i < got; ++i) vector_destroy((GV_Vector *)res[i].vector);

    ASSERT(gv_hnsw_delete_by_vector_index(idx, 5) == 0, "pending: delete a pending node");
    float upd[DIM];
    memcpy(upd, g_vecs[n - 1], sizeof(upd));
    upd[0] += 0.001f;
    ASSERT(gv_hnsw_update_by_vector_index(idx, 7, upd, DIM) == 0, "pending: update a pending node links it");
    ASSERT(gv_hnsw_link_vector(idx, 7) == 0, "pending: linking an already-linked node is a no-op");

    char path[256];
    if (gv_test_make_temp_path(path, sizeof(path), "gv_hnsw_pending", ".bin") != 0) {
        gv_hnsw_destroy(idx);
        return 0;
    }
    FILE *f = fopen(path, "wb");
    ASSERT(f != NULL, "pending: open for write");
    ASSERT(gv_hnsw_save(idx, f, 7) == 0, "pending: save");
    fclose(f);
    ASSERT(gv_hnsw_unlinked_count(idx) == 0, "pending: save linked every pending node");
    gv_hnsw_destroy(idx);

    void *loaded = NULL;
    f = fopen(path, "rb");
    ASSERT(f != NULL, "pending: open for read");
    ASSERT(gv_hnsw_load(&loaded, f, DIM, 7, NULL) == 0, "pending: load");
    fclose(f);
    remove(path);

    got = gv_hnsw_search(loaded, &q, K, res, GV_DISTANCE_EUCLIDEAN, NULL, NULL);
    ASSERT(got == K, "pending: reloaded graph reaches the formerly pending nodes");
    int saw_target = 0, saw_deleted = 0;
    for (int i = 0; i < got; ++i) {
        if (res[i].id == n - 1 || res[i].id == 7) saw_target = 1;
        if (res[i].id == 5) saw_deleted = 1;
        vector_destroy((GV_Vector *)res[i].vector);
    }
    ASSERT(saw_target, "pending: nearest formerly-pending rows are found");
    ASSERT(!saw_deleted, "pending: deleted pending row never returned");
    gv_hnsw_destroy(loaded);
    return 0;
}

int main(void) {
    int rc = 0;
    rc |= test_db_concurrent_insert_search();
    rc |= test_index_two_phase_protocol();
    rc |= test_pending_nodes();
    if (rc == 0) printf("test_hnsw_concurrent_insert: OK\n");
    return rc == 0 ? 0 : 1;
}
