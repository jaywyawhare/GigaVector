/** @file Fixed-workload recall@k and QPS per index type, written as JSON for scripts/check_bench.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "core/memory.h"
#include "index/diskann.h"
#include "storage/database.h"

enum { N = 20000, DIM = 64, NQ = 200, K = 10, CLUSTERS = 32, TRAIN = 5000 };

static uint64_t rng = 0x9E3779B97F4A7C15ULL;

/** @brief xorshift64* step. */
static uint64_t next_u64(void) {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return rng * 2685821657736338717ULL;
}

/** @brief Uniform float in [-1, 1). */
static float next_signed(void) {
    return (float)((next_u64() >> 40) / (double)(1 << 23)) - 1.0f;
}

/** @brief Monotonic clock in seconds. */
static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

/** @brief Fill @p n points drawn around @p centers with a bell-shaped spread. */
static void fill_clustered(float *out, size_t n, const float *centers) {
    for (size_t i = 0; i < n; i++) {
        const float *c = centers + (next_u64() % CLUSTERS) * DIM;
        for (size_t d = 0; d < DIM; d++) {
            float noise = (next_signed() + next_signed() + next_signed()) * 0.1f;
            out[i * DIM + d] = c[d] + noise;
        }
    }
}

/** @brief Exact top-K ids per query by full scan, nearest first. */
static void ground_truth(const float *data, const float *queries, size_t *gt) {
    float best_d[K];
    for (size_t q = 0; q < NQ; q++) {
        size_t *best = gt + q * K;
        for (size_t j = 0; j < K; j++) { best_d[j] = INFINITY; best[j] = SIZE_MAX; }
        for (size_t i = 0; i < N; i++) {
            float d = 0.0f;
            for (size_t c = 0; c < DIM; c++) {
                float e = queries[q * DIM + c] - data[i * DIM + c];
                d += e * e;
            }
            if (d >= best_d[K - 1]) continue;
            size_t j = K - 1;
            while (j > 0 && best_d[j - 1] > d) { best_d[j] = best_d[j - 1]; best[j] = best[j - 1]; j--; }
            best_d[j] = d;
            best[j] = i;
        }
    }
}

/** @brief Count how many of @p got appear in the exact top-K row. */
static size_t overlap(const size_t *exact, const size_t *got, int n) {
    size_t hits = 0;
    for (int j = 0; j < n; j++)
        for (size_t e = 0; e < K; e++)
            if (got[j] == exact[e]) { hits++; break; }
    return hits;
}

typedef struct {
    const char *name;
    double recall;
    double qps;
    double build_s;
} BenchRow;

/** @brief Build a database index, then time and score NQ searches through db_search. */
static int bench_db(BenchRow *row, GV_IndexType type, const float *data,
                    const float *queries, const size_t *gt) {
    GV_Database *db = db_open(NULL, DIM, type);
    if (!db) return -1;
    double t0 = now_s();
    int rc = 0;
    switch (type) {
    case GV_INDEX_TYPE_IVFPQ: rc = db_ivfpq_train(db, data, TRAIN, DIM); break;
    case GV_INDEX_TYPE_IVFFLAT: rc = db_ivfflat_train(db, data, TRAIN, DIM); break;
    case GV_INDEX_TYPE_IVFSQ8: rc = db_ivfsq8_train(db, data, TRAIN, DIM); break;
    default: break;
    }
    if (rc != 0 || db_add_vectors(db, data, N, DIM) != 0) { db_close(db); return -1; }
    row->build_s = now_s() - t0;

    GV_SearchResult res[K];
    size_t ids[K];
    size_t hits = 0;
    t0 = now_s();
    for (size_t q = 0; q < NQ; q++) {
        int n = db_search(db, queries + q * DIM, K, res, GV_DISTANCE_EUCLIDEAN);
        if (n < 0) { db_close(db); return -1; }
        for (int j = 0; j < n; j++) ids[j] = res[j].id;
        gv_search_results_free(res, (size_t)n);
        hits += overlap(gt + q * K, ids, n);
    }
    double elapsed = now_s() - t0;
    row->qps = NQ / elapsed;
    row->recall = (double)hits / (double)(NQ * K);
    db_close(db);
    return 0;
}

/** @brief In-memory DiskANN through its standalone API. */
static int bench_diskann(BenchRow *row, const float *data, const float *queries, const size_t *gt) {
    GV_DiskANNConfig cfg;
    diskann_config_init(&cfg);
    cfg.force_in_memory = 1;
    cfg.graph_on_disk = 0;
    GV_DiskANNIndex *idx = diskann_create(DIM, &cfg);
    if (!idx) return -1;
    double t0 = now_s();
    if (diskann_build(idx, data, N, DIM) != 0) { diskann_destroy(idx); return -1; }
    row->build_s = now_s() - t0;

    GV_DiskANNResult res[K];
    size_t ids[K];
    size_t hits = 0;
    t0 = now_s();
    for (size_t q = 0; q < NQ; q++) {
        int n = diskann_search(idx, queries + q * DIM, DIM, K, res);
        if (n < 0) { diskann_destroy(idx); return -1; }
        for (int j = 0; j < n; j++) ids[j] = res[j].index;
        hits += overlap(gt + q * K, ids, n);
    }
    row->qps = NQ / (now_s() - t0);
    row->recall = (double)hits / (double)(NQ * K);
    diskann_destroy(idx);
    return 0;
}

int main(int argc, char **argv) {
    const char *out_path = argc > 1 ? argv[1] : NULL;
    float *centers = gv_alloc(sizeof(float) * CLUSTERS * DIM);
    float *data = gv_alloc(sizeof(float) * N * DIM);
    float *queries = gv_alloc(sizeof(float) * NQ * DIM);
    size_t *gt = gv_alloc(sizeof(size_t) * NQ * K);
    if (!centers || !data || !queries || !gt) { fprintf(stderr, "oom\n"); return 1; }
    for (size_t i = 0; i < CLUSTERS * DIM; i++) centers[i] = next_signed();
    fill_clustered(data, N, centers);
    fill_clustered(queries, NQ, centers);
    ground_truth(data, queries, gt);

    static const struct { const char *name; GV_IndexType type; } db_cases[] = {
        {"flat", GV_INDEX_TYPE_FLAT},       {"hnsw", GV_INDEX_TYPE_HNSW},
        {"ivfflat", GV_INDEX_TYPE_IVFFLAT}, {"ivfpq", GV_INDEX_TYPE_IVFPQ},
        {"ivfsq8", GV_INDEX_TYPE_IVFSQ8},   {"rabitq", GV_INDEX_TYPE_RABITQ},
    };
    enum { NCASES = sizeof(db_cases) / sizeof(db_cases[0]) + 1 };
    BenchRow rows[NCASES];
    int failed = 0;
    for (size_t i = 0; i + 1 < NCASES; i++) {
        rows[i] = (BenchRow){.name = db_cases[i].name};
        if (bench_db(&rows[i], db_cases[i].type, data, queries, gt) != 0) {
            fprintf(stderr, "%s: benchmark failed\n", rows[i].name);
            failed = 1;
            rows[i].recall = -1.0;
        }
    }
    rows[NCASES - 1] = (BenchRow){.name = "diskann"};
    if (bench_diskann(&rows[NCASES - 1], data, queries, gt) != 0) {
        fprintf(stderr, "diskann: benchmark failed\n");
        failed = 1;
        rows[NCASES - 1].recall = -1.0;
    }

    fprintf(stderr, "%-8s %8s %10s %8s  (N=%d dim=%d q=%d k=%d)\n",
            "index", "recall", "qps", "build_s", N, DIM, NQ, K);
    for (size_t i = 0; i < NCASES; i++)
        fprintf(stderr, "%-8s %8.4f %10.0f %8.2f\n",
                rows[i].name, rows[i].recall, rows[i].qps, rows[i].build_s);

    FILE *out = out_path ? fopen(out_path, "w") : stdout;
    if (!out) { perror(out_path); return 1; }
    fprintf(out, "{\n  \"workload\": {\"n\": %d, \"dim\": %d, \"queries\": %d, \"k\": %d},\n  \"indexes\": {\n",
            N, DIM, NQ, K);
    for (size_t i = 0; i < NCASES; i++)
        fprintf(out, "    \"%s\": {\"recall\": %.4f, \"qps\": %.0f, \"build_s\": %.3f}%s\n",
                rows[i].name, rows[i].recall, rows[i].qps, rows[i].build_s,
                i + 1 < NCASES ? "," : "");
    fprintf(out, "  }\n}\n");
    if (out != stdout) fclose(out);

    gv_free(gt);
    gv_free(queries);
    gv_free(data);
    gv_free(centers);
    return failed;
}
