#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../src/index/hnsw_cells.h"
#include "../../src/index/hnsw_internal.h"
#include "core/scope.h"
#include "core/utils.h"
#include "schema/vector.h"
#include "storage/database.h"

#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)

enum { N = 10500, D = 256, Q = 400, K = 10, CLUSTERS = 60 };

static uint32_t seed = 12345;

static float unit(void) { return (float)(gv_xorshift32(&seed) >> 8) / 16777216.0f - 0.5f; }

/** @brief @p n rows around shared centers, mostly along a few directions, as embeddings are. */
static float *rows(size_t n, const float *centers, const float *dirs) {
    float *v = (float *)malloc(n * D * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        const float *c = centers + gv_xorshift32(&seed) % CLUSTERS * D;
        for (size_t j = 0; j < D; j++) v[i * D + j] = c[j] + 0.1f * unit();
        for (size_t a = 0; a < 24; a++) {
            float w = 0.5f * unit();
            for (size_t j = 0; j < D; j++) v[i * D + j] += w * dirs[a * D + j];
        }
    }
    return v;
}

static void test_kernel(void) {
    const GV_CellKernel *ks[2] = {gv_cell_kernel(), gv_cell_kernel_plain()};
    for (size_t dim = 1; dim <= 200; dim += 13) {
        const size_t stride = (dim + 31) & ~(size_t)31;
        uint8_t a[GV_CELL_MAX_QUERIES * 200], b[24 * 200];
        for (size_t i = 0; i < sizeof(a); i++) a[i] = (uint8_t)(i % 5 ? gv_xorshift32(&seed) & 127 : 127);
        for (size_t i = 0; i < sizeof(b); i++) b[i] = (uint8_t)(i % 7 ? gv_xorshift32(&seed) & 127 : 127);
        for (int k = 0; k < 2; k++) {
            const size_t t = ks[k]->queries;
            const uint8_t *ra[GV_CELL_MAX_QUERIES], *rb[24];
            for (size_t i = 0; i < t; i++) ra[i] = a + i * dim;
            for (size_t i = 0; i < 24; i++) rb[i] = b + i * dim;
            uint8_t *pa = aligned_alloc(64, 8 * 256), *pb = aligned_alloc(64, 24 * 256);
            int32_t out[GV_CELL_MAX_QUERIES * 24];
            ks[k]->pack(ra, t, dim, stride, pa);
            ks[k]->pack(rb, 24, dim, stride, pb);
            ks[k]->dots(pa, pb, 24, stride, out);
            for (size_t i = 0; i < t; i++) {
                for (size_t r = 0; r < 24; r++) {
                    int32_t want = 0;
                    for (size_t j = 0; j < dim; j++) want += ra[i][j] * rb[r][j];
                    CHECK(out[i * 24 + r] == want);
                }
            }
            free(pa);
            free(pb);
        }
    }
}

static float exact(const float *a, const float *b, GV_DistanceType m) {
    double dot = 0, na = 0, nb = 0, l2 = 0;
    for (size_t j = 0; j < D; j++) {
        dot += (double)a[j] * b[j];
        na += (double)a[j] * a[j];
        nb += (double)b[j] * b[j];
        l2 += ((double)a[j] - b[j]) * ((double)a[j] - b[j]);
    }
    return (float)(m == GV_DISTANCE_COSINE ? 1.0 - dot / sqrt(na * nb) : sqrt(l2));
}

/** @brief Hits of @p r that are within the distance of the true K-th neighbour. */
static size_t good(const GV_Database *db, const float *q, const GV_SearchResult *r, int n, GV_DistanceType m) {
    GV_SearchResult t[K];
    db_set_force_exact_search((GV_Database *)db, 1);
    int tn = db_search_scored(db, q, K, t, m);
    db_set_force_exact_search((GV_Database *)db, 0);
    size_t hit = 0;
    for (int i = 0; i < n; i++) hit += tn > 0 && r[i].distance <= t[tn - 1].distance + 1e-5f;
    return hit;
}

typedef struct {
    const GV_Database *db;
    const float *q;
    GV_DistanceType m;
    int loops;
} Batcher;

static void *batcher(void *arg) {
    Batcher *b = (Batcher *)arg;
    GV_SearchResult *r = malloc(Q * K * sizeof(*r));
    int n[Q];
    for (int i = 0; i < b->loops; i++) {
        CHECK(db_search_batch_ids(b->db, b->q, Q, K, r, b->m, n) >= 0);
        for (size_t j = 0; j < Q; j++) {
            CHECK(n[j] == K);
            for (int h = 1; h < K; h++) CHECK(r[j * K + h].distance >= r[j * K + h - 1].distance);
        }
    }
    free(r);
    return NULL;
}

static void test_batches(GV_DistanceType m) {
    float *centers = malloc(CLUSTERS * D * sizeof(float)), *dirs = malloc(24 * D * sizeof(float));
    for (size_t i = 0; i < CLUSTERS * D; i++) centers[i] = unit();
    for (size_t i = 0; i < 24 * D; i++) dirs[i] = unit();
    float *v = rows(N, centers, dirs), *q = rows(Q, centers, dirs);
    GV_HNSWConfig cfg = {.M = 8, .efConstruction = 40, .efSearch = 200, .maxLevel = 16, .distance_type = m};
    GV_Database *db = db_open_with_hnsw_config(NULL, D, GV_INDEX_TYPE_HNSW, &cfg);
    CHECK(db && db_add_vectors(db, v, N, D) == 0);
    GV_SearchResult *walk = malloc(Q * K * sizeof(*walk)), *scan = malloc(Q * K * sizeof(*scan));
    int wn[Q], sn[Q];
    CHECK(db_search_batch_ids(db, q, Q, K, walk, m, wn) >= 0);
    for (int i = 0; i < 10; i++) CHECK(db_search_batch_ids(db, q, Q, K, scan, m, sn) >= 0);
    const GV_HNSWIndex *ix = (const GV_HNSWIndex *)db->hnsw_index;
    CHECK(ix->cells == NULL);

    db_set_batch_clusters(db, 1);
    Batcher warm = {db, q, m, 4};
    pthread_t th[3];
    for (int i = 0; i < 3; i++) CHECK(pthread_create(&th[i], NULL, batcher, &warm) == 0);
    for (int i = 0; i < 3; i++) pthread_join(th[i], NULL);
    (void)gv_search_work_take();
    CHECK(ix->cells != NULL);
    CHECK(db_search_batch_ids(db, q, Q, K, scan, m, sn) >= 0);
    CHECK(gv_search_work_take().exact == Q * (K + K / 2 + 10));
    size_t w = 0, s = 0;
    for (size_t i = 0; i < Q; i++) {
        w += good(db, q + i * D, walk + i * K, wn[i], m);
        s += good(db, q + i * D, scan + i * K, sn[i], m);
        for (int j = 0; j < sn[i]; j++)
            CHECK(fabsf(scan[i * K + j].distance - exact(q + i * D, v + scan[i * K + j].id * D, m)) < 1e-3f);
    }
    printf("metric %d: walk %.4f scan %.4f\n", (int)m, (double)w / (Q * K), (double)s / (Q * K));
    CHECK(s + Q * K / 100 >= w);

    pthread_t busy;
    Batcher more = {db, q, m, 4};
    CHECK(pthread_create(&busy, NULL, batcher, &more) == 0);
    size_t gone = scan[0].id, moved = scan[K].id;
    float far[D];
    for (size_t j = 0; j < D; j++) far[j] = j % 2 ? 9.0f : -9.0f;
    CHECK(db_delete_vector_by_index(db, gone) == 0);
    CHECK(db_update_vector(db, moved, far, D) == 0);
    CHECK(db_add_vector(db, q + 2 * D, D) == 0);
    pthread_join(busy, NULL);
    CHECK(db_search_batch_ids(db, q, Q, K, scan, m, sn) >= 0);
    for (size_t i = 0; i < Q * K; i++) CHECK(scan[i].id != gone && scan[i].id != moved);
    CHECK(scan[2 * K].id == N);
    memcpy(q, far, sizeof(far));
    CHECK(db_search_batch_ids(db, q, Q, K, scan, m, sn) >= 0);
    CHECK(scan[0].id == moved);
    db_close(db);
    free(centers);
    free(dirs);
    free(v);
    free(q);
    free(walk);
    free(scan);
}

int main(void) {
    test_kernel();
    test_batches(GV_DISTANCE_EUCLIDEAN);
    test_batches(GV_DISTANCE_COSINE);
    printf("ok\n");
    return 0;
}
