/**
 * @file bench_throughput.c
 * @brief Searches per second, slowest 1%, recall and cycles per search by client count and batch size.
 *
 * Usage: bench_throughput <base.fbin> <query.fbin> <truth.ibin> <db file> <mode> <clients,...> <batch,...> <ef,...> [seconds]
 * Mode is "one" (single searches) or "batch". Files hold u32 rows, u32 columns, then the values. The cosine
 * index is built once and saved at the db file. BENCH_CLUSTERS turns batch clusters on. With BENCH_HOLD_OUT set, batches warm up on the first half of the
 * queries and are measured on the rest.
 */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "bench_util.h"
#include "core/scope.h"
#include "storage/database.h"

#define K 10u
#define MAX_LAT 2000000u

typedef struct {
    uint32_t n, d;
    void *v;
} Table;

typedef struct {
    const GV_Database *db;
    const Table *q, *gt;
    size_t batch, ef, at;
    double until;
    double *lat;
    size_t nlat, done, hits;
} Client;

/** @brief Read a whole fbin or ibin file. */
static Table load(const char *path) {
    Table t = {0, 0, NULL};
    FILE *f = fopen(path, "rb");
    if (!f || fread(&t.n, 4, 1, f) != 1 || fread(&t.d, 4, 1, f) != 1) exit(fprintf(stderr, "cannot read %s\n", path));
    size_t cells = (size_t)t.n * t.d;
    t.v = malloc(cells * 4);
    if (!t.v || fread(t.v, 4, cells, f) != cells) exit(fprintf(stderr, "short read of %s\n", path));
    fclose(f);
    return t;
}

/** @brief One client: searches back to back until its time is up. */
static void *client_run(void *arg) {
    Client *c = (Client *)arg;
    const float *qs = (const float *)c->q->v;
    const uint32_t *gt = (const uint32_t *)c->gt->v;
    size_t d = c->q->d, nq = c->q->n, b = c->batch ? c->batch : 1;
    GV_SearchResult *res = calloc(b * K, sizeof(*res));
    int *found = calloc(b, sizeof(int));
    float *buf = malloc(b * d * sizeof(float));
    GV_SearchOverride prev = gv_search_override_set((GV_SearchOverride){.ef_search = c->ef});
    for (double t = now_s(); t < c->until;) {
        for (size_t i = 0; i < b; i++) memcpy(buf + i * d, qs + (c->at + i) % nq * d, d * sizeof(float));
        double t0 = now_s();
        if (c->batch) {
            if (db_search_batch_ids(c->db, buf, b, K, res, GV_DISTANCE_COSINE, found) < 0) abort();
        } else {
            found[0] = db_search_scored(c->db, buf, K, res, GV_DISTANCE_COSINE);
        }
        t = now_s();
        if (c->nlat < MAX_LAT / 64) c->lat[c->nlat++] = (t - t0) * 1e3;
        for (size_t i = 0; i < b; i++) {
            const uint32_t *g = gt + (c->at + i) % nq * c->gt->d;
            for (int r = 0; r < found[i]; r++)
                for (size_t j = 0; j < K; j++) c->hits += res[i * K + (size_t)r].id == g[j];
        }
        c->at += b;
        c->done += b;
    }
    gv_search_override_restore(prev);
    free(res);
    free(found);
    free(buf);
    return NULL;
}

/** @brief Run one setting and print its line. */
static void run(const GV_Database *db, const Table *q, const Table *gt, size_t clients, size_t batch, size_t ef, double secs) {
    Client c[64];
    pthread_t th[64];
    double cy0, in0, cy1, in1;
    process_work(getpid(), &cy0, &in0);
    double t0 = now_s();
    for (size_t i = 0; i < clients; i++) {
        c[i] = (Client){.db = db, .q = q, .gt = gt, .batch = batch, .ef = ef, .at = i * q->n / clients, .until = t0 + secs,
                        .lat = malloc(MAX_LAT / 64 * sizeof(double))};
        pthread_create(&th[i], NULL, client_run, &c[i]);
    }
    for (size_t i = 0; i < clients; i++) pthread_join(th[i], NULL);
    double dt = now_s() - t0;
    process_work(getpid(), &cy1, &in1);
    size_t done = 0, hits = 0, nlat = 0;
    double *lat = malloc(clients * (MAX_LAT / 64) * sizeof(double));
    for (size_t i = 0; i < clients; i++) {
        done += c[i].done;
        hits += c[i].hits;
        memcpy(lat + nlat, c[i].lat, c[i].nlat * sizeof(double));
        nlat += c[i].nlat;
        free(c[i].lat);
    }
    qsort(lat, nlat, sizeof(double), cmp_double);
    printf("clients %2zu batch %4zu ef %4zu | %9.0f /s | p50 %8.3f p99 %8.3f ms | recall %.4f | %8.0f cycles %9.0f instr /search\n",
           clients, batch, ef, (double)done / dt, lat[nlat / 2], lat[nlat * 99 / 100], (double)hits / (double)(done * K),
           (cy1 - cy0) / (double)done, (in1 - in0) / (double)done);
    fflush(stdout);
    free(lat);
}

/** @brief Next number of the comma-separated list at *@p s, 0 at its end. */
static size_t next_num(const char **s) {
    if (!**s) return 0;
    char *end;
    size_t v = strtoull(*s, &end, 10);
    *s = *end ? end + 1 : end;
    return v;
}

int main(int argc, char **argv) {
    if (argc < 9) return fprintf(stderr, "usage: %s base query truth db one|batch clients batches efs [seconds]\n", argv[0]);
    Table q = load(argv[2]), gt = load(argv[3]);
    double secs = argc > 9 ? atof(argv[9]) : 1.5;
    GV_Database *db = NULL;
    FILE *there = fopen(argv[4], "rb");
    if (there) fclose(there);
    db = db_open(argv[4], q.d, GV_INDEX_TYPE_HNSW);
    if (!db) return fprintf(stderr, "cannot open %s\n", argv[4]);
    if (!there) {
        Table b = load(argv[1]);
        GV_HNSWConfig cfg = {.M = 16, .efConstruction = 200, .efSearch = 50, .maxLevel = 16,
                             .distance_type = GV_DISTANCE_COSINE};
        db_close(db);
        db = db_open_with_hnsw_config(argv[4], b.d, GV_INDEX_TYPE_HNSW, &cfg);
        double t0 = now_s();
        if (!db || db_add_vectors(db, (const float *)b.v, b.n, b.d) != 0) return fprintf(stderr, "build failed\n");
        printf("built %u x %u in %.1f s\n", b.n, b.d, now_s() - t0);
        if (db_save(db, argv[4]) != 0) return fprintf(stderr, "save failed\n");
        free(b.v);
    }
    db_set_batch_clusters(db, getenv("BENCH_CLUSTERS") != NULL);
    int batched = strcmp(argv[5], "batch") == 0;
    Table tail = q, tail_gt = gt;
    if (getenv("BENCH_HOLD_OUT")) {
        q.n /= 2;
        gt.n /= 2;
        tail.n -= q.n;
        tail.v = (float *)q.v + (size_t)q.n * q.d;
        tail_gt.v = (uint32_t *)gt.v + (size_t)gt.n * gt.d;
    }
    if (batched) {
        printf("warm up: ");
        run(db, &q, &gt, 1, q.n, 200, 2.0);
    }
    for (const char *es = argv[8]; *es;) {
        size_t ef = next_num(&es);
        for (const char *bs = argv[7]; *bs;) {
            size_t b = next_num(&bs);
            for (const char *cs = argv[6]; *cs;) run(db, &tail, &tail_gt, next_num(&cs), batched ? b : 0, ef, secs);
        }
    }
    db_close(db);
    free(q.v);
    free(gt.v);
    return 0;
}
