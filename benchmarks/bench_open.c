/**
 * @file bench_open.c
 * @brief Open-to-first-answer benchmark: snapshot, BM25 and graph files, cold and warm.
 *
 * bench_open build DIR N [DIM]        write a clustered dataset, held-out queries and exact ground truth
 * bench_open open DIR cold|warm [LABEL]
 * bench_open resave DIR               load every file and save it again in the current formats
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include "features/graph_db.h"
#include "multimodal/bm25.h"
#include "storage/database.h"
#include "bench_util.h"

#define K 10
#define Q 1000
#define GTQ 200
#define EDGES_PER_NODE 5
#define NCLUST 256
#define VOCAB 30000
#define TERMS 30

typedef struct {
    uint64_t n, dim;
} Meta;

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;

/** @brief Next 64-bit pseudo-random value. */
static uint64_t rnd(void) {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return rng_state * 2685821657736338717ULL;
}

/** @brief Uniform value in (0, 1). */
static double unif(void) { return ((double)(rnd() >> 11) + 0.5) / 9007199254740992.0; }

/** @brief Standard normal value. */
static float gauss(void) { return (float)(sqrt(-2.0 * log(unif())) * cos(6.283185307179586 * unif())); }

/** @brief Abort with @p what. */
static void die(const char *what) {
    fprintf(stderr, "bench_open: %s failed\n", what);
    exit(1);
}

/** @brief Fill @p v with a unit vector near centroid @p c. */
static void make_vec(const float *cent, size_t c, size_t dim, float *v) {
    double s = 0;
    float sigma = 1.0f / sqrtf((float)dim);
    for (size_t j = 0; j < dim; ++j) {
        v[j] = cent[c * dim + j] + sigma * gauss();
        s += (double)v[j] * v[j];
    }
    s = 1.0 / sqrt(s);
    for (size_t j = 0; j < dim; ++j) v[j] = (float)(v[j] * s);
}

/** @brief Write @p count Zipf-distributed words into @p out. */
static void make_text(char *out, size_t cap, int count) {
    size_t at = 0;
    for (int i = 0; i < count; ++i) {
        unsigned w = (unsigned)exp(unif() * log((double)VOCAB)) - 1u;
        at += (size_t)snprintf(out + at, cap - at, "%sw%ux", i ? " " : "", w);
    }
}

/** @brief Current resident set in MB, split into anonymous and file pages. */
static void rss_mb(double *anon, double *file) {
    FILE *f = fopen("/proc/self/status", "r");
    char line[256];
    long kb;
    *anon = *file = 0;
    while (f && fgets(line, sizeof line, f)) {
        if (sscanf(line, "RssAnon: %ld", &kb) == 1) *anon = (double)kb / 1024;
        if (sscanf(line, "RssFile: %ld", &kb) == 1) *file = (double)kb / 1024;
    }
    if (f) {
        fclose(f);
        return;
    }
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) *anon = (double)ru.ru_maxrss / (1024.0 * 1024.0);
}

/** @brief Percentile @p p of @p n samples (sorted in place). */
static double pct(double *v, size_t n, double p) {
    qsort(v, n, sizeof(double), cmp_double);
    return v[(size_t)((double)(n - 1) * p)];
}

/** @brief Drop @p path's clean pages from the page cache. */
static void drop_cache(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return;
    (void)fsync(fd);
#ifdef POSIX_FADV_DONTNEED
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    close(fd);
}

/** @brief Read all of @p path into the page cache. */
static void warm_cache(const char *path) {
    static char buf[1 << 20];
    int fd = open(path, O_RDONLY);
    if (fd < 0) return;
    while (read(fd, buf, sizeof buf) > 0) {
    }
    close(fd);
}

static const char *const FILES[] = {"vec.gvdb", "vec.gvdb.ids", "text.bm25", "graph.gvg"};

/** @brief Compose DIR/name. */
static const char *at(char *buf, const char *dir, const char *name) {
    snprintf(buf, 1024, "%s/%s", dir, name);
    return buf;
}

typedef struct {
    const float *base, *qv;
    size_t n, dim, from, to;
    int32_t *gt;
} GtJob;

/** @brief Exact top-K for a range of queries. */
static void *gt_run(void *arg) {
    GtJob *j = arg;
    for (size_t q = j->from; q < j->to; ++q) {
        float d[K];
        int32_t id[K];
        int m = 0;
        for (size_t i = 0; i < j->n; ++i) {
            const float *a = j->base + i * j->dim, *b = j->qv + q * j->dim;
            float s = 0;
            for (size_t x = 0; x < j->dim; ++x) s += (a[x] - b[x]) * (a[x] - b[x]);
            if (m == K && s >= d[K - 1]) continue;
            int p = m < K ? m++ : K - 1;
            for (; p > 0 && d[p - 1] > s; --p) {
                d[p] = d[p - 1];
                id[p] = id[p - 1];
            }
            d[p] = s;
            id[p] = (int32_t)i;
        }
        memcpy(j->gt + q * K, id, sizeof id);
    }
    return NULL;
}

/** @brief Build every file under @p dir. */
static void build(const char *dir, size_t n, size_t dim) {
    char p[1024], text[1024], t[16], c[16];
    mkdir(dir, 0755);
    float *cent = malloc(NCLUST * dim * sizeof(float));
    float *base = malloc(n * dim * sizeof(float)), *qv = malloc(Q * dim * sizeof(float));
    int32_t *gt = calloc(GTQ * K, sizeof(int32_t));
    if (!cent || !base || !qv || !gt) die("allocation");
    for (size_t i = 0; i < NCLUST; ++i) {
        double s = 0;
        for (size_t j = 0; j < dim; ++j) {
            cent[i * dim + j] = gauss();
            s += (double)cent[i * dim + j] * cent[i * dim + j];
        }
        for (size_t j = 0; j < dim; ++j) cent[i * dim + j] = (float)(cent[i * dim + j] / sqrt(s));
    }
    for (size_t i = 0; i < n; ++i) make_vec(cent, rnd() % NCLUST, dim, base + i * dim);
    for (size_t i = 0; i < Q; ++i) make_vec(cent, rnd() % NCLUST, dim, qv + i * dim);

    pthread_t th[8];
    GtJob jb[8];
    for (size_t i = 0; i < 8; ++i) {
        jb[i] = (GtJob){base, qv, n, dim, GTQ * i / 8, GTQ * (i + 1) / 8, gt};
        if (pthread_create(&th[i], NULL, gt_run, &jb[i]) != 0) die("pthread_create");
    }
    for (size_t i = 0; i < 8; ++i) pthread_join(th[i], NULL);

    FILE *f = fopen(at(p, dir, "bench.meta"), "wb");
    Meta m = {n, dim};
    if (!f || fwrite(&m, sizeof m, 1, f) != 1 || fwrite(qv, sizeof(float), Q * dim, f) != Q * dim ||
        fwrite(gt, sizeof(int32_t), GTQ * K, f) != GTQ * K || fclose(f) != 0)
        die("write queries");

    GV_Database *db = db_open(at(p, dir, "vec.gvdb"), dim, GV_INDEX_TYPE_HNSW);
    if (!db) die("db_open");
    db_set_bulk_load(db, 1);
    if (db_add_vectors_parallel(db, base, n, dim, 0) != 0) die("insert");
    free(base);
    const char *keys[2] = {"tenant", "cat"}, *vals[2] = {t, c};
    for (size_t i = 0; i < n; ++i) {
        snprintf(t, sizeof t, "%u", (unsigned)(rnd() % 100));
        snprintf(c, sizeof c, "%u", (unsigned)(rnd() % 10));
        if (db_update_vector_metadata(db, i, keys, vals, 2) != 0) die("metadata");
    }
    db_set_bulk_load(db, 0);
    if (db_save(db, NULL) != 0) die("db_save");
    db_close(db);

    GV_BM25Index *bm = bm25_create(NULL);
    for (size_t i = 0; i < n; ++i) {
        make_text(text, sizeof text, TERMS);
        if (bm25_add_document(bm, i, text) != 0) die("bm25");
    }
    if (bm25_save(bm, at(p, dir, "text.bm25")) != 0) die("bm25_save");
    bm25_destroy(bm);

    GV_GraphDBConfig gc;
    graph_config_init(&gc);
    gc.node_bucket_count = 1u << 20;
    gc.edge_bucket_count = 1u << 22;
    GV_GraphDB *g = graph_create(&gc);
    for (size_t i = 0; i < n; ++i)
        if (graph_add_node_with_id(g, i + 1, "Doc") == 0) die("node");
    for (size_t i = 0; i < n * EDGES_PER_NODE; ++i)
        if (graph_add_edge(g, i / EDGES_PER_NODE + 1, rnd() % n + 1, "CITES", 1.0f) == 0) die("edge");
    if (graph_save(g, at(p, dir, "graph.gvg")) != 0) die("graph_save");
    graph_destroy(g);
    printf("built n=%zu dim=%zu in %s\n", n, dim, dir);
}

/** @brief Load and rewrite every file in the current formats. */
static void resave(const char *dir, size_t dim) {
    char p[1024];
    double t0 = now_ms();
    GV_Database *db = db_open(at(p, dir, "vec.gvdb"), dim, GV_INDEX_TYPE_HNSW);
    if (!db) die("db_open");
    double t1 = now_ms();
    if (db_save(db, NULL) != 0) die("db_save");
    double t2 = now_ms();
    db_close(db);
    GV_BM25Index *bm = bm25_load(at(p, dir, "text.bm25"));
    double t3 = now_ms();
    if (!bm || bm25_save(bm, p) != 0) die("bm25");
    double t4 = now_ms();
    bm25_destroy(bm);
    GV_GraphDB *g = graph_load(at(p, dir, "graph.gvg"));
    double t5 = now_ms();
    if (!g || graph_save(g, p) != 0) die("graph");
    double t6 = now_ms();
    graph_destroy(g);
    printf("resave ms: db open %.0f save %.0f, bm25 save %.0f, graph save %.0f\n", t1 - t0, t2 - t1, t4 - t3, t6 - t5);
}

/** @brief Run one ANN query, returning hits against @p gt when it is non-NULL. */
static int ann(GV_Database *db, const float *q, const char *tenant, const int32_t *gt) {
    GV_SearchResult r[K];
    int got = tenant ? db_search_filtered(db, q, K, r, GV_DISTANCE_EUCLIDEAN, "tenant", tenant)
                     : db_search(db, q, K, r, GV_DISTANCE_EUCLIDEAN);
    if (got <= 0) die("search");
    int hit = 0;
    for (int i = 0; gt && i < K; ++i)
        for (int j = 0; j < got; ++j) hit += r[j].id == (size_t)gt[i];
    gv_search_results_free(r, (size_t)got);
    return hit;
}

/** @brief Open every file and measure open, first answers, steady latency and memory. */
static void open_all(const char *dir, int cold, const char *label) {
    char p[1024], text[256];
    Meta m;
    FILE *f = fopen(at(p, dir, "bench.meta"), "rb");
    if (!f || fread(&m, sizeof m, 1, f) != 1) die("bench.meta");
    size_t dim = (size_t)m.dim, n = (size_t)m.n;
    float *qv = malloc(Q * dim * sizeof(float));
    int32_t *gt = malloc(GTQ * K * sizeof(int32_t));
    double *lat = malloc(Q * sizeof(double));
    if (!qv || !gt || !lat || fread(qv, sizeof(float), Q * dim, f) != Q * dim ||
        fread(gt, sizeof(int32_t), GTQ * K, f) != GTQ * K)
        die("queries");
    fclose(f);
    for (size_t i = 0; i < sizeof FILES / sizeof *FILES; ++i)
        (cold ? drop_cache : warm_cache)(at(p, dir, FILES[i]));

    double anon0, file0, anon1, file1, anon2, file2, load[1] = {0};
    (void)getloadavg(load, 1);
    rss_mb(&anon0, &file0);
    double t0 = now_ms();
    GV_Database *db = db_open(at(p, dir, "vec.gvdb"), dim, GV_INDEX_TYPE_HNSW);
    double t_db = now_ms();
    if (!db) die("db_open");
    ann(db, qv, NULL, NULL);
    double q_ann = now_ms();
    ann(db, qv + dim, "7", NULL);
    double q_filt = now_ms();
    GV_BM25Index *bm = bm25_load(at(p, dir, "text.bm25"));
    double t_bm = now_ms();
    if (!bm) die("bm25_load");
    GV_BM25Result br[K];
    if (bm25_search(bm, "w12x w250x w4000x", K, br) <= 0) die("bm25_search");
    double q_bm = now_ms();
    GV_GraphDB *g = graph_load(at(p, dir, "graph.gvg"));
    double t_g = now_ms();
    if (!g) die("graph_load");
    uint64_t nb[64];
    if (graph_get_out_neighbors_typed(g, n / 2 + 1, "CITES", nb, 64) <= 0) die("hop");
    double q_g = now_ms();
    rss_mb(&anon1, &file1);

    printf("{\"label\":\"%s\",\"n\":%zu,\"cache\":\"%s\",\"load\":%.1f,\"open_ms\":{\"db\":%.1f,\"bm25\":%.1f,\"graph\":%.1f,"
           "\"total\":%.1f},\"first_ms\":{\"ann\":%.2f,\"filtered\":%.2f,\"bm25\":%.2f,\"hop\":%.3f},"
           "\"open_to_all_answers_ms\":%.1f,",
           label, n, cold ? "cold" : "warm", load[0], t_db - t0, t_bm - q_filt, t_g - q_bm,
           t_db - t0 + t_bm - q_filt + t_g - q_bm, q_ann - t_db, q_filt - q_ann, q_bm - t_bm, q_g - t_g, q_g - t0);

    int hit = 0;
    double first100[100];
    for (size_t i = 0; i < Q; ++i) {
        double t = now_ms();
        hit += ann(db, qv + i * dim, NULL, i < GTQ ? gt + i * K : NULL);
        lat[i] = now_ms() - t;
        if (i < 100) first100[i] = lat[i];
    }
    printf("\"next1000_ms\":{\"p50_first100\":%.3f,\"p50\":%.3f,\"p99\":%.3f},\"recall\":%.4f,", pct(first100, 100, 0.5),
           pct(lat, Q, 0.5), pct(lat, Q, 0.99), (double)hit / (GTQ * K));
    for (size_t i = 0; i < Q; ++i) {
        make_text(text, sizeof text, 3);
        double t = now_ms();
        if (bm25_search(bm, text, K, br) < 0) die("bm25_search");
        lat[i] = now_ms() - t;
    }
    printf("\"bm25_p50\":%.3f,", pct(lat, Q, 0.5));
    for (size_t i = 0; i < Q; ++i) {
        double t = now_ms();
        if (graph_get_out_neighbors_typed(g, (i * 7919) % n + 1, "CITES", nb, 64) < 0) die("hop");
        lat[i] = now_ms() - t;
    }
    printf("\"hop_p50\":%.4f,", pct(lat, Q, 0.5));
    sleep(cold ? 4 : 2);
    for (size_t i = 0; i < Q; ++i) {
        double t = now_ms();
        ann(db, qv + i * dim, NULL, NULL);
        lat[i] = now_ms() - t;
    }
    rss_mb(&anon2, &file2);
    printf("\"steady_ms\":{\"p50\":%.3f,\"p99\":%.3f},\"rss_mb\":{\"open_anon\":%.0f,\"open_file\":%.0f,"
           "\"steady_anon\":%.0f,\"steady_file\":%.0f}}\n",
           pct(lat, Q, 0.5), pct(lat, Q, 0.99), anon1 - anon0, file1 - file0, anon2 - anon0, file2 - file0);
    graph_destroy(g);
    bm25_destroy(bm);
    db_close(db);
    free(qv);
    free(gt);
    free(lat);
}

int main(int argc, char **argv) {
    if (argc >= 4 && strcmp(argv[1], "build") == 0) {
        build(argv[2], strtoull(argv[3], NULL, 10), argc > 4 ? strtoull(argv[4], NULL, 10) : 768);
        return 0;
    }
    if (argc >= 3 && strcmp(argv[1], "resave") == 0) {
        resave(argv[2], argc > 3 ? strtoull(argv[3], NULL, 10) : 768);
        return 0;
    }
    if (argc >= 4 && strcmp(argv[1], "open") == 0) {
        open_all(argv[2], strcmp(argv[3], "cold") == 0, argc > 4 ? argv[4] : "current");
        return 0;
    }
    fprintf(stderr, "usage: %s build DIR N [DIM] | open DIR cold|warm [LABEL] | resave DIR [DIM]\n", argv[0]);
    return 2;
}
