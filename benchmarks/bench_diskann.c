/**
 * @file bench_diskann.c
 * @brief DiskANN out-of-core search benchmark, configured by BENCH_DISKANN_* environment variables.
 */

#define _GNU_SOURCE
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "index/diskann.h"

#define K 10u

static size_t g_n, g_dim, g_q, g_threads, g_beam, g_cache_mb;
static char g_dir[512], g_data_path[600], g_index_path[600];
static float *g_queries;
static size_t *g_gt;

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}

static size_t env_size(const char *name, size_t fallback) {
    const char *v = getenv(name);
    return (v && *v) ? (size_t)strtoull(v, NULL, 10) : fallback;
}

static uint64_t rng_state = 0x9e3779b97f4a7c15ull;
static double rng_unit(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (double)(rng_state >> 11) / (double)(1ull << 53);
}
static float rng_gauss(void) {
    double u = rng_unit() + 1e-12, v = rng_unit();
    return (float)(sqrt(-2.0 * log(u)) * cos(6.283185307179586 * v));
}

#define LATENT 16

/** Fill n vectors from 64 clusters, each a low-rank linear manifold plus small noise. */
static void make_data(float *out, size_t n, size_t dim, const float *centers, const float *bases) {
    for (size_t i = 0; i < n; i++) {
        size_t c = (size_t)(rng_unit() * 64) % 64;
        float z[LATENT];
        for (size_t l = 0; l < LATENT; l++) z[l] = rng_gauss();
        const float *basis = &bases[c * dim * LATENT];
        for (size_t d = 0; d < dim; d++) {
            float v = centers[c * dim + d] + 0.02f * rng_gauss();
            for (size_t l = 0; l < LATENT; l++) v += basis[d * LATENT + l] * z[l];
            out[i * dim + d] = v;
        }
    }
}

static float l2(const float *a, const float *b, size_t dim) {
    float s = 0;
    for (size_t d = 0; d < dim; d++) { float t = a[d] - b[d]; s += t * t; }
    return s;
}

typedef struct { const float *data; size_t lo, hi; } GtJob;

static void *gt_worker(void *arg) {
    GtJob *j = arg;
    for (size_t q = j->lo; q < j->hi; q++) {
        float best_d[K];
        size_t best_i[K];
        for (size_t t = 0; t < K; t++) { best_d[t] = INFINITY; best_i[t] = 0; }
        for (size_t i = 0; i < g_n; i++) {
            float d = l2(&g_queries[q * g_dim], &j->data[i * g_dim], g_dim);
            if (d >= best_d[K - 1]) continue;
            size_t p = K - 1;
            while (p > 0 && best_d[p - 1] > d) { best_d[p] = best_d[p - 1]; best_i[p] = best_i[p - 1]; p--; }
            best_d[p] = d;
            best_i[p] = i;
        }
        memcpy(&g_gt[q * K], best_i, sizeof(best_i));
    }
    return NULL;
}

static void evict_file(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return;
    fdatasync(fd);
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
}

static GV_DiskANNConfig make_config(void) {
    GV_DiskANNConfig cfg;
    diskann_config_init(&cfg);
    cfg.data_path = g_data_path;
    cfg.cache_size_mb = g_cache_mb;
    cfg.graph_on_disk = getenv("BENCH_DISKANN_INMEM") ? 0 : 1;
    cfg.force_in_memory = getenv("BENCH_DISKANN_INMEM") ? 1 : 0;
    cfg.search_beam_width = g_beam;
    return cfg;
}

static GV_DiskANNIndex *open_cold(void) {
    GV_DiskANNConfig cfg = make_config();
    GV_DiskANNIndex *idx = diskann_load(g_index_path, &cfg);
    if (!idx) return NULL;
    char graph[700];
    snprintf(graph, sizeof(graph), "%s.graph", g_data_path);
    evict_file(g_data_path);
    evict_file(graph);
    return idx;
}

typedef struct {
    GV_DiskANNIndex *idx;
    size_t lo, hi;
    double *lat;
    size_t hits;
    size_t lost;
} RunJob;

static void *run_worker(void *arg) {
    RunJob *j = arg;
    GV_DiskANNResult res[K];
    for (size_t q = j->lo; q < j->hi; q++) {
        double t0 = now_us();
        int n = diskann_search(j->idx, &g_queries[q * g_dim], g_dim, K, res);
        j->lat[q] = now_us() - t0;
        size_t before = j->hits;
        for (int r = 0; r < n; r++)
            for (size_t t = 0; t < K; t++)
                if (res[r].index == g_gt[q * K + t]) { j->hits++; break; }
        if (j->hits == before) j->lost++;
    }
    return NULL;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void run_phase(const char *name, GV_DiskANNIndex *idx, size_t threads) {
    double *lat = calloc(g_q, sizeof(double));
    RunJob *jobs = calloc(threads, sizeof(RunJob));
    pthread_t *tids = calloc(threads, sizeof(pthread_t));
    GV_DiskANNStats before, after;
    diskann_get_stats(idx, &before);
    struct rusage ru0, ru1;
    getrusage(RUSAGE_SELF, &ru0);
    double t0 = now_us();
    for (size_t t = 0; t < threads; t++) {
        jobs[t] = (RunJob){ idx, g_q * t / threads, g_q * (t + 1) / threads, lat, 0, 0 };
        pthread_create(&tids[t], NULL, run_worker, &jobs[t]);
    }
    size_t hits = 0, lost = 0;
    for (size_t t = 0; t < threads; t++) { pthread_join(tids[t], NULL); hits += jobs[t].hits; lost += jobs[t].lost; }
    double wall = now_us() - t0;
    getrusage(RUSAGE_SELF, &ru1);
    diskann_get_stats(idx, &after);
    double usr = (ru1.ru_utime.tv_sec - ru0.ru_utime.tv_sec) * 1e6 + (ru1.ru_utime.tv_usec - ru0.ru_utime.tv_usec);
    double sys = (ru1.ru_stime.tv_sec - ru0.ru_stime.tv_sec) * 1e6 + (ru1.ru_stime.tv_usec - ru0.ru_stime.tv_usec);
    qsort(lat, g_q, sizeof(double), cmp_double);
    printf("%-5s thr=%-2zu QPS=%8.1f p50=%7.1fus p99=%8.1fus recall@10=%.4f reads/q=%6.1f usr/q=%6.1fus sys/q=%6.1fus flt/q=%6.1f lost=%zu\n",
           name, threads, g_q / (wall / 1e6), lat[g_q / 2], lat[g_q * 99 / 100],
           (double)hits / (double)(g_q * K),
           (double)(after.disk_reads - before.disk_reads) / (double)g_q, usr / g_q, sys / g_q,
           (double)(ru1.ru_minflt - ru0.ru_minflt) / (double)g_q, lost);
    fflush(stdout);
    free(lat);
    free(jobs);
    free(tids);
}

int main(void) {
    g_n = env_size("BENCH_DISKANN_N", 200000);
    g_dim = env_size("BENCH_DISKANN_DIM", 128);
    g_q = env_size("BENCH_DISKANN_Q", 1000);
    g_threads = env_size("BENCH_DISKANN_THREADS", 8);
    g_beam = env_size("BENCH_DISKANN_BEAM", 64);
    g_cache_mb = env_size("BENCH_DISKANN_CACHE_MB", 8);
    const char *dir = getenv("BENCH_DISKANN_DIR");
    snprintf(g_dir, sizeof(g_dir), "%s", dir && *dir ? dir : "./diskann_bench");
    mkdir(g_dir, 0755);
    snprintf(g_data_path, sizeof(g_data_path), "%s/m16_data_%zu_%zu.bin", g_dir, g_n, g_dim);
    snprintf(g_index_path, sizeof(g_index_path), "%s/m16_index_%zu_%zu.gvd", g_dir, g_n, g_dim);

    float *centers = malloc(64 * g_dim * sizeof(float));
    for (size_t i = 0; i < 64 * g_dim; i++) centers[i] = 2.0f * rng_gauss();
    float *bases = malloc(64 * g_dim * LATENT * sizeof(float));
    for (size_t i = 0; i < 64 * g_dim * LATENT; i++) bases[i] = 0.25f * rng_gauss();
    float *data = malloc(g_n * g_dim * sizeof(float));
    make_data(data, g_n, g_dim, centers, bases);
    g_queries = malloc(g_q * g_dim * sizeof(float));
    make_data(g_queries, g_q, g_dim, centers, bases);
    free(bases);

    struct stat st;
    if (stat(g_index_path, &st) != 0 || stat(g_data_path, &st) != 0) {
        GV_DiskANNConfig cfg = make_config();
        GV_DiskANNIndex *idx = diskann_create(g_dim, &cfg);
        double t0 = now_us();
        if (!idx || diskann_build_parallel(idx, data, g_n, g_dim, 8) != 0 ||
            diskann_save(idx, g_index_path) != 0) {
            fprintf(stderr, "build failed\n");
            return 1;
        }
        printf("built %zu x %zu in %.1fs\n", g_n, g_dim, (now_us() - t0) / 1e6);
        diskann_destroy(idx);
    }

    g_gt = malloc(g_q * K * sizeof(size_t));
    GtJob gj[8];
    pthread_t gt_t[8];
    for (int t = 0; t < 8; t++) {
        gj[t] = (GtJob){ data, g_q * t / 8, g_q * (t + 1) / 8 };
        pthread_create(&gt_t[t], NULL, gt_worker, &gj[t]);
    }
    for (int t = 0; t < 8; t++) pthread_join(gt_t[t], NULL);
    free(data);

    printf("n=%zu dim=%zu q=%zu beam=%zu cache=%zuMB\n", g_n, g_dim, g_q, g_beam, g_cache_mb);
    GV_DiskANNIndex *idx = open_cold();
    if (!idx) { fprintf(stderr, "load failed\n"); return 1; }
    run_phase("cold", idx, 1);
    run_phase("warm", idx, 1);
    run_phase("warm", idx, g_threads);
    diskann_destroy(idx);
    idx = open_cold();
    run_phase("cold", idx, g_threads);
    diskann_destroy(idx);

    free(g_gt);
    free(g_queries);
    free(centers);
    return 0;
}
