/**
 * Search cost by size: thread CPU time per query for every index type, metric, filter shape, k and delete share.
 *
 * Usage: bench_search_growth MODE TYPE N [DIM] [K]
 *   MODE  metrics   k=10 under each metric, plus a range search and a batch
 *         filters   selective, broad, NOT, range, prefix and combined filters
 *         topk      one search of K rows (default N/10)
 *         deletes   k=10 before and after deleting all but K rows (default 1000), and after db_compact_now
 *         region    the nearest 80% of the rows filtered out with NOT, then deleted
 *   TYPE  kdtree hnsw ivfpq flat ivfflat pq lsh ivfsq8 ivfturbo diskann ivfdisk rabitq
 *
 * Each line ends with a checksum of the ids and distances, so two builds can be compared.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "gigavector.h"
#include "core/memory.h"
#include "core/scope.h"
#include "search/distance.h"
#include "storage/db_index_ops.h"
#include "bench_util.h"

static const struct { const char *name; GV_IndexType type; } TYPES[] = {
    {"kdtree", GV_INDEX_TYPE_KDTREE}, {"hnsw", GV_INDEX_TYPE_HNSW}, {"ivfpq", GV_INDEX_TYPE_IVFPQ},
    {"flat", GV_INDEX_TYPE_FLAT}, {"ivfflat", GV_INDEX_TYPE_IVFFLAT}, {"pq", GV_INDEX_TYPE_PQ},
    {"lsh", GV_INDEX_TYPE_LSH}, {"ivfsq8", GV_INDEX_TYPE_IVFSQ8}, {"ivfturbo", GV_INDEX_TYPE_IVFTURBOQUANT},
    {"diskann", GV_INDEX_TYPE_DISKANN}, {"ivfdisk", GV_INDEX_TYPE_IVFDISK}, {"rabitq", GV_INDEX_TYPE_RABITQ},
};

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static const char *type_name;
static size_t rows, dims;

static double cpu_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static float uniform(void) { return (float)(bench_xorshift64(&rng) >> 40) / 16777216.0f; }

/** @brief Rows around 64 centres, so that an index has something to prune. */
static void fill(float *v, size_t n, size_t dim) {
    static float centres[64 * 1024];
    static int made;
    for (size_t i = 0; !made && i < 64 * 1024; i++) centres[i] = uniform() * 4.0f;
    made = 1;
    for (size_t i = 0; i < n; i++) {
        const float *c = centres + (bench_xorshift64(&rng) % 64) * dim;
        for (size_t j = 0; j < dim; j++) v[i * dim + j] = c[j] + uniform();
    }
}

/** @brief Hash of the ids in order, with the distance bits when @p dist is set. */
static uint64_t checksum(const GV_SearchResult *r, int n, int dist) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; i++) {
        uint32_t d;
        memcpy(&d, &r[i].distance, 4);
        h = (h ^ r[i].id) * 1099511628211ull;
        if (dist) h = (h ^ d) * 1099511628211ull;
    }
    return h;
}

typedef struct {
    const char *expr;      /**< Filter expression, or NULL. */
    float radius;          /**< Range search when positive. */
    GV_DistanceType metric;
} Query;

/** @brief Median thread CPU time of up to 9 runs, at most two seconds. */
static void run(const GV_Database *db, const char *label, const float *q, size_t k, Query s) {
    GV_SearchResult *r = gv_calloc(k, sizeof(*r));
    double t[9], spent = 0;
    int n = 0, c = 0;
    uint64_t ids = 0, sum = 0;
    while (c < 9 && (c < 1 || spent < 2e6)) {
        double t0 = cpu_us();
        if (s.radius > 0) n = db_range_search(db, q, s.radius, r, k, s.metric);
        else if (s.expr) n = db_search_with_filter_expr(db, q, k, r, s.metric, s.expr);
        else n = db_search(db, q, k, r, s.metric);
        t[c] = cpu_us() - t0;
        spent += t[c++];
        ids = checksum(r, n, 0);
        sum = checksum(r, n, 1);
        if (n > 0) gv_search_results_free(r, (size_t)n);
        memset(r, 0, k * sizeof(*r));
    }
    qsort(t, (size_t)c, sizeof(*t), cmp_double);
    printf("%-9s n=%-8zu d=%-4zu k=%-7zu %-22s %12.1f us  hits=%-7d ids=%016llx sum=%016llx\n", type_name, rows, dims, k, label,
           t[c / 2], n, (unsigned long long)ids, (unsigned long long)sum);
    fflush(stdout);
    gv_free(r);
}

static int train(GV_Database *db, const float *v, size_t n, size_t dim) {
    size_t m = n < 20000 ? n : 20000;
    switch (db->index_type) {
    case GV_INDEX_TYPE_IVFPQ: return db_ivfpq_train(db, v, m, dim);
    case GV_INDEX_TYPE_IVFFLAT: return db_ivfflat_train(db, v, m, dim);
    case GV_INDEX_TYPE_IVFSQ8: return db_ivfsq8_train(db, v, m, dim);
    case GV_INDEX_TYPE_IVFTURBOQUANT: return db_ivfturboquant_train(db, v, m, dim);
    case GV_INDEX_TYPE_PQ: return db_pq_train(db, v, m, dim);
    case GV_INDEX_TYPE_IVFDISK: return db_ivfdisk_train(db, v, m, dim);
    default: return 0;
    }
}

/** @brief Insert the rows with a unique number, a unique name and a group: one of ten, or "in" up to @p edge from @p q. */
static int load(GV_Database *db, const float *v, size_t n, size_t dim, int meta, const float *q, float edge) {
    enum { CHUNK = 2048 };
    static const char *const keys[3] = {"num", "name", "grp"};
    static char text[CHUNK][3][24];
    static const char *vals[CHUNK][3];
    static GV_BatchItem items[CHUNK];
    for (size_t at = 0; at < n; at += CHUNK) {
        size_t m = n - at < CHUNK ? n - at : CHUNK;
        for (size_t i = 0; i < m; i++) {
            snprintf(text[i][0], 24, "%zu", at + i);
            snprintf(text[i][1], 24, "user_%08zu", at + i);
            snprintf(text[i][2], 24, "g%zu", (at + i) % 10);
            if (edge > 0) strcpy(text[i][2], gv_l2sq_raw(q, v + (at + i) * dim, dim) < edge ? "in" : "out");
            for (size_t j = 0; j < 3; j++) vals[i][j] = text[i][j];
            items[i] = (GV_BatchItem){v + (at + i) * dim, dim, keys, vals[i], meta ? 3 : 0};
        }
        if (db_add_vectors_ex(db, items, m, NULL, NULL) != (int)m) return -1;
    }
    return db_wait_indexed(db);
}

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    const char *mode = argv[1], *path = NULL;
    size_t n = rows = strtoull(argv[3], NULL, 10), dim = dims = argc > 4 ? strtoull(argv[4], NULL, 10) : 32;
    size_t k = argc > 5 ? strtoull(argv[5], NULL, 10) : n / 10;
    GV_IndexType type = GV_INDEX_TYPE_FLAT;
    type_name = argv[2];
    for (size_t i = 0; i < sizeof(TYPES) / sizeof(*TYPES); i++) if (!strcmp(TYPES[i].name, type_name)) type = TYPES[i].type;
    char file[256];
    if (type == GV_INDEX_TYPE_DISKANN || type == GV_INDEX_TYPE_IVFDISK) {
        const char *dir = getenv("BENCH_DIR");
        snprintf(file, sizeof(file), "%s/sg.db", dir ? dir : ".");
        path = file;
    }
    float *v = gv_alloc(n * dim * sizeof(float)), *q = gv_alloc(64 * dim * sizeof(float));
    fill(v, n, dim);
    fill(q, 64, dim);
    GV_Database *db = db_open(path, dim, type);
    float edge = 0;
    if (!strcmp(mode, "region")) {
        double *d = gv_alloc(n * sizeof(*d));
        for (size_t i = 0; i < n; i++) d[i] = gv_l2sq_raw(q, v + i * dim, dim);
        qsort(d, n, sizeof(*d), cmp_double);
        edge = (float)d[n / 10 * 8];
        gv_free(d);
    }
    if (!db || train(db, v, n, dim) != 0 || load(db, v, n, dim, strcmp(mode, "topk") != 0, q, edge) != 0) {
        fprintf(stderr, "load failed\n");
        return 1;
    }
    const Query l2 = {NULL, 0, GV_DISTANCE_EUCLIDEAN};
    run(db, "warm-up", q, 10, l2);
    if (!strcmp(mode, "metrics")) {
        static const char *const names[] = {"euclidean", "cosine", "dot", "manhattan", "hamming", "jaccard"};
        static const GV_DistanceType all[] = {GV_DISTANCE_EUCLIDEAN, GV_DISTANCE_COSINE, GV_DISTANCE_DOT_PRODUCT,
                                              GV_DISTANCE_MANHATTAN, GV_DISTANCE_HAMMING, GV_DISTANCE_JACCARD};
        for (size_t m = 0; m < 6; m++) run(db, names[m], q, 10, (Query){NULL, 0, all[m]});
        float near = 1e30f;
        for (size_t i = 0; i < n; i++) {
            float d = gv_distance_raw(q, v + i * dim, dim, GV_DISTANCE_EUCLIDEAN);
            if (d < near) near = d;
        }
        run(db, "range", q, 100, (Query){NULL, near * 1.1f, GV_DISTANCE_EUCLIDEAN});
        GV_SearchResult *r = gv_calloc(640, sizeof(*r));
        double t0 = now_us();
        int got = db_search_batch(db, q, 64, 10, r, GV_DISTANCE_EUCLIDEAN);
        printf("%-9s n=%-8zu batch of 64, wall per query %.1f us (%d)\n", type_name, n, (now_us() - t0) / 64, got);
        gv_search_results_free(r, 640);
        gv_free(r);
    } else if (!strcmp(mode, "filters")) {
        char one[64], range[64], prefix[64], both[96], in[64];
        snprintf(one, sizeof(one), "name == \"user_%08zu\"", n / 2);
        snprintf(range, sizeof(range), "num >= %zu AND num < %zu", n / 2, n / 2 + 10);
        snprintf(prefix, sizeof(prefix), "name PREFIX \"user_%07zu\"", n / 20);
        snprintf(both, sizeof(both), "grp == \"g3\" AND num >= %zu AND num < %zu", n / 2, n / 2 + 100);
        snprintf(in, sizeof(in), "num IN [%zu, %zu]", n / 2, n / 3);
        const struct { const char *label, *expr; } f[] = {
            {"eq one row", one}, {"range ten rows", range}, {"prefix ten rows", prefix}, {"eq AND range", both},
            {"IN two rows", in}, {"eq tenth", "grp == \"g3\""}, {"NOT tenth", "NOT grp == \"g3\""},
            {"!= tenth", "grp != \"g3\""}, {"OR", "grp == \"g3\" OR grp == \"g4\""},
            {"IS NULL no row", "grp IS NULL"}, {"no row", "grp == \"none\""},
        };
        for (size_t i = 0; i < sizeof(f) / sizeof(*f); i++) run(db, f[i].label, q, 10, (Query){f[i].expr, 0, l2.metric});
    } else if (!strcmp(mode, "topk")) {
        run(db, "top-k", q, k, l2);
        run(db, "top-k cosine", q, k, (Query){NULL, 0, GV_DISTANCE_COSINE});
        run(db, "range, all rows", q, k, (Query){NULL, 1e20f, GV_DISTANCE_EUCLIDEAN});
        db_set_force_exact_search(db, 1);
        run(db, "top-k exact", q, k, l2);
    } else if (!strcmp(mode, "region")) {
        run(db, "out", q, 10, (Query){"grp == \"out\"", 0, l2.metric});
        run(db, "NOT in", q, 10, (Query){"NOT grp == \"in\"", 0, l2.metric});
        run(db, "!= in", q, 10, (Query){"grp != \"in\"", 0, l2.metric});
        for (size_t i = 0; i < n; i++)
            if (gv_l2sq_raw(q, v + i * dim, dim) < edge && db_delete_vector_by_index(db, i) != 0) return 1;
        run(db, "in deleted", q, 10, l2);
        printf("%-9s n=%-8zu db_compact_now = %d\n", type_name, n, db_compact_now(db));
        run(db, "after compaction", q, 10, l2);
    } else if (!strcmp(mode, "deletes")) {
        run(db, "before deletes", q, 10, l2);
        size_t left = argc > 5 ? k : n < 2000 ? n / 2 : 1000, step = n / left;
        for (size_t i = 0; i < n; i++) if (i % step != 0 && db_delete_vector_by_index(db, i) != 0) return 1;
        run(db, "after deletes", q, 10, l2);
        run(db, "after, cosine", q, 10, (Query){NULL, 0, GV_DISTANCE_COSINE});
        run(db, "after, range", q, 10, (Query){NULL, 1e20f, GV_DISTANCE_EUCLIDEAN});
        int rc = db_compact_now(db);
        printf("%-9s n=%-8zu db_compact_now = %d\n", type_name, n, rc);
        run(db, "after compaction", q, 10, l2);
    }
    db_close(db);
    gv_free(v);
    gv_free(q);
    return 0;
}
