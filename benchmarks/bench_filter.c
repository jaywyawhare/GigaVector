/**
 * Filtered search benchmark: recall@10, latency and distance counts by pass rate and filter correlation.
 *
 * Usage: bench_filter TYPE [n] [dim] [queries] [path] [ef] [nprobe] [reps]
 *   TYPE  hnsw ivfdisk ivfflat ivfpq ivfsq8 rabitq diskann
 *   path  snapshot to reuse; it is built and saved when missing ("-" keeps hnsw in memory)
 *
 * Rows are clustered around low-rank centres. Each pass rate has a random filter and a region filter, which
 * passes the rows nearest an anchor. Held-out queries near the anchor are positively correlated with the
 * region filter, those farthest from it negatively. Ground truth is an exact scan of the passing rows.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gigavector.h"
#include "core/memory.h"
#include "core/scope.h"
#include "core/utils.h"
#include "search/distance.h"
#include "bench_util.h"

#define K 10u
#define RANK 32u
#define CLUSTERS 400u
#define NRATES 7u

static const double rates[NRATES] = { 0.0001, 0.001, 0.01, 0.05, 0.20, 0.50, 0.90 };
static const char *const corr_name[3] = { "random", "positive", "negative" };

typedef struct { float d; uint32_t id; } Near;

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static double unit(void) {
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    return (double)((rng * 2685821657736338717ull) >> 11) / 9007199254740992.0;
}

static float gauss(void) {
    return (float)(sqrt(-2.0 * log(1.0 - unit())) * cos(6.283185307179586 * unit()));
}

static int near_cmp(const void *a, const void *b) {
    const Near *x = a, *y = b;
    return x->d != y->d ? (x->d > y->d) - (x->d < y->d) : (x->id > y->id) - (x->id < y->id);
}

/** @brief Fill @p n rows drawn around the shared cluster centres. */
static void fill(float *out, size_t n, size_t dim, const float *basis, const float *centres) {
    for (size_t i = 0; i < n; i++) {
        const float *c = centres + (size_t)(unit() * unit() * CLUSTERS) * RANK;
        float *v = out + i * dim;
        for (size_t j = 0; j < dim; j++) v[j] = 0.05f * gauss();
        for (size_t r = 0; r < RANK; r++) {
            float z = c[r] + 0.6f * gauss();
            const float *b = basis + r * dim;
            for (size_t j = 0; j < dim; j++) v[j] += z * b[j];
        }
    }
}

/** @brief Order @p n rows of @p data by distance from @p q. */
static Near *by_distance(const float *q, const float *data, size_t n, size_t dim) {
    Near *o = gv_alloc(n * sizeof(*o));
    for (size_t i = 0; i < n; i++) o[i] = (Near){ gv_l2sq_raw(q, data + i * dim, dim), (uint32_t)i };
    qsort(o, n, sizeof(*o), near_cmp);
    return o;
}

static GV_Database *open_db(const char *type, const char *path, size_t dim, int *saved) {
    FILE *f = path ? fopen(path, "rb") : NULL;
    *saved = f != NULL;
    if (f) fclose(f);
    GV_IVFFlatConfig flat = { .nlist = 256, .nprobe = 16, .train_iters = 10 };
    GV_IVFPQConfig pq = { .nlist = 256, .m = dim / 8, .nbits = 8, .nprobe = 16, .train_iters = 10, .default_rerank = 100 };
    GV_IVFSQ8Config sq = { .nlist = 256, .nprobe = 16, .train_iters = 10, .default_rerank = 100 };
    if (!strcmp(type, "hnsw")) return db_open(path, dim, GV_INDEX_TYPE_HNSW);
    if (!strcmp(type, "ivfdisk")) return db_open(path, dim, GV_INDEX_TYPE_IVFDISK);
    if (!strcmp(type, "rabitq")) return db_open(path, dim, GV_INDEX_TYPE_RABITQ);
    if (!strcmp(type, "diskann")) return db_open(path, dim, GV_INDEX_TYPE_DISKANN);
    if (!strcmp(type, "ivfflat")) return db_open_with_ivfflat_config(path, dim, GV_INDEX_TYPE_IVFFLAT, &flat);
    if (!strcmp(type, "ivfpq")) return db_open_with_ivfpq_config(path, dim, GV_INDEX_TYPE_IVFPQ, &pq);
    if (!strcmp(type, "ivfsq8")) return db_open_with_ivfsq8_config(path, dim, GV_INDEX_TYPE_IVFSQ8, &sq);
    return NULL;
}

static int train(GV_Database *db, const float *data, size_t n, size_t dim) {
    size_t m = n < 40000 ? n : 40000;
    switch (db->index_type) {
    case GV_INDEX_TYPE_IVFDISK: return db_ivfdisk_train(db, data, m, dim);
    case GV_INDEX_TYPE_IVFFLAT: return db_ivfflat_train(db, data, m, dim);
    case GV_INDEX_TYPE_IVFPQ: return db_ivfpq_train(db, data, m, dim);
    case GV_INDEX_TYPE_IVFSQ8: return db_ivfsq8_train(db, data, m, dim);
    default: return 0;
    }
}

/** @brief Insert every row with one key per filter it passes; pass[f] is a byte per row. */
static int load(GV_Database *db, const float *data, size_t n, size_t dim, uint8_t *const *pass) {
    enum { CHUNK = 4096 };
    static char names[2 * NRATES][8];
    const char *keys[CHUNK * 2 * NRATES], *ones[2 * NRATES];
    GV_BatchItem items[CHUNK];
    for (size_t f = 0; f < 2 * NRATES; f++) {
        snprintf(names[f], sizeof(names[f]), "f%zu", f);
        ones[f] = "1";
    }
    for (size_t at = 0; at < n; at += CHUNK) {
        size_t m = n - at < CHUNK ? n - at : CHUNK;
        for (size_t i = 0; i < m; i++) {
            const char **k = keys + i * 2 * NRATES;
            size_t c = 0;
            for (size_t f = 0; f < 2 * NRATES; f++) if (pass[f][at + i]) k[c++] = names[f];
            items[i] = (GV_BatchItem){ data + (at + i) * dim, dim, k, ones, c };
        }
        if (db_add_vectors_ex(db, items, m, NULL, NULL) != (int)m) return -1;
    }
    return db_wait_indexed(db);
}

int main(int argc, char **argv) {
    const char *type = argc > 1 ? argv[1] : "hnsw";
    size_t n = argc > 2 ? strtoull(argv[2], NULL, 10) : 200000, dim = argc > 3 ? strtoull(argv[3], NULL, 10) : 256;
    size_t nq = argc > 4 ? strtoull(argv[4], NULL, 10) : 200, pool = nq * 50;
    const char *path = argc > 5 && strcmp(argv[5], "-") ? argv[5] : NULL;
    size_t ef = argc > 6 ? strtoull(argv[6], NULL, 10) : 0, nprobe = argc > 7 ? strtoull(argv[7], NULL, 10) : 0;
    size_t reps = argc > 8 ? strtoull(argv[8], NULL, 10) : 3;

    float *basis = gv_alloc(RANK * dim * sizeof(float)), *centres = gv_alloc(CLUSTERS * RANK * sizeof(float));
    float *data = gv_alloc(n * dim * sizeof(float)), *poolv = gv_alloc(pool * dim * sizeof(float));
    for (size_t i = 0; i < RANK * dim; i++) basis[i] = gauss() / sqrtf((float)dim);
    for (size_t i = 0; i < CLUSTERS * RANK; i++) centres[i] = gauss();
    fill(data, n, dim, basis, centres);
    fill(poolv, pool, dim, basis, centres);

    Near *rows = by_distance(poolv, data, n, dim), *qs = by_distance(poolv, poolv, pool, dim);
    uint8_t *pass[2 * NRATES];
    size_t npass[2 * NRATES] = { 0 };
    for (size_t r = 0; r < NRATES; r++) {
        pass[r] = gv_calloc(n, 1);
        pass[r + NRATES] = gv_calloc(n, 1);
        npass[r + NRATES] = (size_t)(rates[r] * (double)n);
        for (size_t i = 0; i < n; i++) npass[r] += pass[r][i] = unit() < rates[r];
        for (size_t i = 0; i < npass[r + NRATES]; i++) pass[r + NRATES][rows[i].id] = 1;
    }

    int saved = 0;
    double t0 = now_us();
    GV_Database *db = open_db(type, path, dim, &saved);
    if (!db || (!saved && (train(db, data, n, dim) != 0 || load(db, data, n, dim, pass) != 0))) {
        fprintf(stderr, "build failed\n");
        return 1;
    }
    if (!saved && path && db_save(db, path) != 0) fprintf(stderr, "save failed\n");
    printf("%s n=%zu dim=%zu queries=%zu ef=%zu nprobe=%zu %s in %.1fs\n", type, n, dim, nq, ef, nprobe,
           saved ? "opened" : "built", (now_us() - t0) / 1e6);
    printf("%7s %-9s %8s %7s %6s %9s %9s %9s %9s\n", "pass%", "corr", "matches", "recall", "full", "p50us", "p99us",
           "exact", "coded");

    GV_SearchResult res[K];
    double *lat = gv_alloc(nq * sizeof(double)), *runs = gv_alloc(nq * (reps ? reps : 1) * sizeof(double));
    float *dist = gv_alloc(n * sizeof(float));
    uint32_t *truth = gv_alloc(3 * nq * (2 * NRATES + 1) * K * sizeof(uint32_t));
    size_t *ntruth = gv_calloc(3 * nq * (2 * NRATES + 1), sizeof(size_t));
#define QUERY(c, q) (poolv + ((c) == 0 ? (size_t)((q) * 50 + 1) : (c) == 1 ? (size_t)qs[(q) + 1].id : (size_t)qs[pool - 1 - (q)].id) * dim)
    for (size_t c = 0; c < 3; c++) {
        for (size_t q = 0; q < nq; q++) {
            gv_l2sq_rows(QUERY(c, q), data, n, dim, dist);
            for (size_t f = 0; f <= 2 * NRATES; f++) {
                if (f < 2 * NRATES ? (c == 0) != (f < NRATES) : c != 0) continue;
                Near best[K];
                size_t nb = 0;
                for (size_t i = 0; i < n; i++) {
                    if (f < 2 * NRATES && !pass[f][i]) continue;
                    if (nb == K && dist[i] >= best[K - 1].d) continue;
                    size_t at = nb < K ? nb++ : K - 1;
                    while (at > 0 && best[at - 1].d > dist[i]) { best[at] = best[at - 1]; at--; }
                    best[at] = (Near){ dist[i], (uint32_t)i };
                }
                size_t slot = (c * nq + q) * (2 * NRATES + 1) + f;
                ntruth[slot] = nb;
                for (size_t i = 0; i < nb; i++) truth[slot * K + i] = best[i].id;
            }
        }
    }
    GV_SearchOverride prev = gv_search_override_set((GV_SearchOverride){ .ef_search = ef, .nprobe = nprobe });
    for (size_t r = 0; r <= NRATES; r++) {
        for (size_t c = 0; c < (r == NRATES ? 1u : 3u); c++) {
            size_t f = r == NRATES ? 2 * NRATES : c == 0 ? r : r + NRATES;
            char key[8];
            snprintf(key, sizeof(key), "f%zu", f);
            const char *fk = r == NRATES ? NULL : key;
            size_t hit = 0, want = 0, got = 0;
            GV_SearchWork work = { 0, 0 };
            for (size_t i = 0; i < reps; i++) {
                for (size_t q = 0; q < nq; q++) {
                    (void)gv_search_work_take();
                    double s = now_us();
                    int found = db_search_filtered(db, QUERY(c, q), K, res, GV_DISTANCE_EUCLIDEAN, fk, fk ? "1" : NULL);
                    runs[q * reps + i] = now_us() - s;
                    GV_SearchWork w = gv_search_work_take();
                    size_t slot = (c * nq + q) * (2 * NRATES + 1) + f;
                    for (int j = 0; j < found; j++) {
                        for (size_t t = 0; i == 0 && t < ntruth[slot]; t++) hit += truth[slot * K + t] == res[j].id;
                        vector_destroy((GV_Vector *)res[j].vector);
                    }
                    if (i > 0) continue;
                    want += ntruth[slot];
                    got += found > 0 ? (size_t)found : 0;
                    work.exact += w.exact;
                    work.coded += w.coded;
                }
            }
            for (size_t q = 0; q < nq; q++) {
                qsort(runs + q * reps, reps, sizeof(double), cmp_double);
                lat[q] = runs[q * reps + reps / 2];
            }
            qsort(lat, nq, sizeof(double), cmp_double);
            printf("%7.2f %-9s %8zu %7.4f %6.3f %9.1f %9.1f %9.0f %9.0f\n", r == NRATES ? 100.0 : rates[r] * 100,
                   corr_name[c], fk ? npass[f] : n, want ? (double)hit / (double)want : 1.0,
                   want ? (double)got / (double)want : 1.0, lat[nq / 2], lat[nq * 99 / 100],
                   (double)work.exact / (double)nq, (double)work.coded / (double)nq);
            fflush(stdout);
        }
    }
    gv_search_override_restore(prev);
    db_close(db);
    return 0;
}
