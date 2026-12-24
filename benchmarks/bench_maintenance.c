#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "storage/database.h"
#include "storage/db_internal.h"
#include "storage/db_text.h"
#include "bench_util.h"

#define READERS 2
#define CLUSTERS 256
#define OPS_MAX 4000000u

typedef struct {
    double at, ms;
} Op;

typedef struct {
    GV_Database *db;
    size_t n, dim;
    uint64_t seed;
    int writer;
    Op *ops;
    size_t count, failed;
} Worker;

/** A step the maintenance reached. */
typedef struct {
    double at;
    const char *name;
} Step;

static float *g_centers;
static int g_text;    /**< Rows carry 40 words that a text index covers. */
static int g_stop;
static Step g_steps[32];
static size_t g_step_count;

static void on_step(const char *name) {
    if (g_step_count < sizeof(g_steps) / sizeof(g_steps[0])) g_steps[g_step_count++] = (Step){now_ms(), name};
}

static float uni(uint64_t *s) { return (float)(bench_xorshift64(s) >> 40) / 16777216.0f - 0.5f; }

/** @brief Forty words from a vocabulary of 20000, frequent ones first. */
static const char *words(char *out, uint64_t *s) {
    char *p = out;
    for (int i = 0; i < 40; ++i) {
        double u = (double)(bench_xorshift64(s) >> 11) / 9007199254740992.0;
        p += sprintf(p, "w%d ", (int)(20000.0 * u * u * u));
    }
    return out;
}

/** @brief Draw a vector near one of the shared cluster centres. */
static void draw(float *v, size_t dim, uint64_t *s) {
    const float *c = g_centers + (bench_xorshift64(s) % CLUSTERS) * dim;
    for (size_t j = 0; j < dim; ++j) v[j] = c[j] + 0.6f * uni(s);
}

static void *work(void *arg) {
    Worker *w = (Worker *)arg;
    float *v = (float *)malloc(w->dim * sizeof(float));
    GV_SearchResult res[10];
    char body[400];
    size_t next = 1;
    while (!__atomic_load_n(&g_stop, __ATOMIC_RELAXED) && w->count < OPS_MAX) {
        draw(v, w->dim, &w->seed);
        double t = now_ms();
        int rc;
        if (!w->writer) {
            rc = db_search(w->db, v, 10, res, GV_DISTANCE_EUCLIDEAN) == 10 ? 0 : -1;
        } else {
            unsigned kind = (unsigned)(bench_xorshift64(&w->seed) % 8);
            if (kind == 0) rc = db_update_vector(w->db, next, v, w->dim);
            else if (kind == 1) rc = db_delete_vector_by_index(w->db, next + 1);
            else if (g_text) rc = db_add_vector_with_metadata(w->db, v, w->dim, "body", words(body, &w->seed));
            else rc = db_add_vector_with_metadata(w->db, v, w->dim, "tag", "live");
            next = (next + 7) % (w->n / 2);
            if (kind <= 1) rc = 0;
        }
        w->ops[w->count++] = (Op){t, now_ms() - t};
        w->failed += rc != 0;
        if (!w->writer) gv_search_results_free(res, 10);
        else usleep(200);
    }
    free(v);
    return NULL;
}

/** @brief Print the latency of every operation overlapping [@p from, @p to). */
static void report(const char *what, const Worker *w, size_t n, double from, double to) {
    double *d = (double *)malloc(OPS_MAX * sizeof(double));
    size_t m = 0;
    for (size_t i = 0; i < n; ++i)
        for (size_t k = 0; k < w[i].count && m < OPS_MAX; ++k)
            if (w[i].ops[k].at < to && w[i].ops[k].at + w[i].ops[k].ms > from) d[m++] = w[i].ops[k].ms;
    qsort(d, m, sizeof(double), cmp_double);
    if (m > 0)
        printf("  %-14s ops %7zu  p50 %8.3f  p99 %8.3f  p99.9 %8.3f  max %9.3f ms\n", what, m, d[m / 2],
               d[m * 99 / 100], d[m * 999 / 1000], d[m - 1]);
    free(d);
}

/** @brief Print the slowest operation that overlaps each part of the maintenance. */
static void report_steps(const Worker *w, double from, double to) {
    for (size_t k = 0; k <= g_step_count; ++k) {
        double a = k > 0 ? g_steps[k - 1].at : from, b = k < g_step_count ? g_steps[k].at : to, worst[2] = {0, 0};
        for (size_t i = 0; i <= READERS; ++i)
            for (size_t j = 0; j < w[i].count; ++j)
                if (w[i].ops[j].at < b && w[i].ops[j].at + w[i].ops[j].ms > a && w[i].ops[j].ms > worst[w[i].writer])
                    worst[w[i].writer] = w[i].ops[j].ms;
        printf("  until %-18s %9.1f ms  slowest read %8.2f  write %8.2f ms\n",
               k < g_step_count ? g_steps[k].name : "end", b - a, worst[0], worst[1]);
    }
}

/** @brief A field of /proc/self/status in MiB, 0 where there is none. */
static long status_mb(const char *field) {
    char line[256];
    long kb = 0;
    FILE *f = fopen("/proc/self/status", "r");
    while (f && fgets(line, sizeof(line), f))
        if (strncmp(line, field, strlen(field)) == 0) kb = strtol(line + strlen(field) + 1, NULL, 10);
    if (f) fclose(f);
    return kb / 1024;
}

/** @brief Build the base file once: n rows, one in seven deleted. */
static int build(const char *path, size_t n, size_t dim) {
    float *v = (float *)malloc(n * dim * sizeof(float));
    uint64_t s = 7;
    if (!v) return -1;
    for (size_t i = 0; i < n; ++i) draw(v + i * dim, dim, &s);
    GV_Database *db = db_open(path, dim, GV_INDEX_TYPE_HNSW);
    if (!db) return -1;
    db_disable_wal(db);
    double t = now_ms();
    int rc = db_add_vectors_parallel(db, v, n, dim, 8);
    printf("build %.1f s\n", (now_ms() - t) / 1e3);
    free(v);
    const char *key = "tag", *val = "base";
    char body[400];
    if (rc == 0 && g_text) rc = db_text_enable(db, "body", NULL);
    for (size_t i = 0; rc == 0 && i < n; i += 1)
        if (g_text && i % 7 != 3) {
            const char *k = "body", *t = words(body, &s);
            rc = db_update_vector_metadata(db, i, &k, &t, 1);
        } else if (i % 7 == 3) rc = db_delete_vector_by_index(db, i);
        else if (i % 10 == 0) rc = db_update_vector_metadata(db, i, &key, &val, 1);
    if (rc == 0) rc = db_save(db, NULL);
    db_close(db);
    return rc;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <dir> <rows> <dim> <compact|save|idle> [text]\n", argv[0]);
        return 2;
    }
    size_t n = strtoul(argv[2], NULL, 10), dim = strtoul(argv[3], NULL, 10);
    const char *mode = argv[4];
    g_text = argc > 5 && strcmp(argv[5], "text") == 0;
    char base[1024], path[1024], wal[1100], text[2][1100];
    snprintf(base, sizeof(base), "%s/base%s-%zu-%zu.gvdb", argv[1], g_text ? "-text" : "", n, dim);
    snprintf(path, sizeof(path), "%s/work.gvdb", argv[1]);
    snprintf(wal, sizeof(wal), "%s.wal", path);
    g_centers = (float *)malloc(CLUSTERS * dim * sizeof(float));
    uint64_t s = 99;
    for (size_t j = 0; j < CLUSTERS * dim; ++j) g_centers[j] = uni(&s);
    if (access(base, R_OK) != 0 && build(base, n, dim) != 0) return 1;
    snprintf(text[0], sizeof(text[0]), "%s.text", base);
    snprintf(text[1], sizeof(text[1]), "%s.text", path);
    unlink(path);
    unlink(wal);
    unlink(text[1]);
    if (link(base, path) != 0 || (g_text && link(text[0], text[1]) != 0)) return 1;
    GV_Database *db = db_open(path, dim, GV_INDEX_TYPE_HNSW);
    if (!db || db_verify_snapshot(db) != 0 || db_warmup(db) != 0) return 1;
    long before = status_mb("RssAnon");

    Worker w[READERS + 1];
    pthread_t th[READERS + 1];
    for (size_t i = 0; i <= READERS; ++i) {
        w[i] = (Worker){.db = db, .n = n, .dim = dim, .seed = 1000 + i, .writer = i == READERS,
                        .ops = (Op *)malloc(OPS_MAX * sizeof(Op))};
        pthread_create(&th[i], NULL, work, &w[i]);
    }
    sleep(3);
    db_maint_step_hook = on_step;
    double t0 = now_ms();
    int rc = 0;
    long peak = before;
    if (strcmp(mode, "compact") == 0) rc = db_compact(db);
    else if (strcmp(mode, "save") == 0) rc = db_save(db, NULL);
    else sleep(5);
    double t1 = now_ms();
    peak = status_mb("VmHWM");
    sleep(2);
    __atomic_store_n(&g_stop, 1, __ATOMIC_RELAXED);
    for (size_t i = 0; i <= READERS; ++i) pthread_join(th[i], NULL);
    printf("%s rc %d took %.2f s, rows %zu live %zu, anon before %ld MB, peak rss %ld MB, failed ops %zu/%zu\n", mode, rc,
           (t1 - t0) / 1e3, database_count(db), database_live_count(db), before, peak,
           w[0].failed + w[1].failed, w[READERS].failed);
    report("read quiet", w, READERS, 0, t0);
    report("write quiet", &w[READERS], 1, 0, t0);
    report("read during", w, READERS, t0, t1);
    report("write during", &w[READERS], 1, t0, t1);
    report_steps(w, t0, t1);
    db_close(db);
    unlink(path);
    unlink(wal);
    unlink(text[1]);
    return rc != 0;
}
