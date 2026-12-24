/**
 * @file bench_graph.c
 * @brief Graph traversal latency on a power-law graph, built in memory or opened from a mapped snapshot.
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#endif

#include "features/graph_db.h"
#include "bench_util.h"

static const char *const TYPES[4] = {"KNOWS", "LIKES", "FOLLOWS", "CITES"};
static uint64_t g_seed = 88172645463325252ULL;

static void die(const char *what) {
    fprintf(stderr, "failed: %s\n", what);
    exit(1);
}

static uint64_t rnd(void) { return bench_xorshift64(&g_seed); }

static double unit(void) { return (double)(rnd() >> 11) / 9007199254740992.0; }

/** @brief Resident memory in MB, without file pages where the system reports them apart. */
static double anon_mb(void) {
#if defined(__APPLE__)
    task_vm_info_data_t v;
    mach_msg_type_number_t c = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&v, &c) != KERN_SUCCESS) return 0;
    return (double)v.phys_footprint / 1048576.0;
#else
    char line[256];
    double kb = 0;
    FILE *f = fopen("/proc/self/status", "r");
    while (f && fgets(line, sizeof line, f))
        if (strncmp(line, "RssAnon:", 8) == 0) kb = strtod(line + 8, NULL);
    if (f) fclose(f);
    return kb / 1024.0;
#endif
}

/** @brief Node id of popularity @p rank: ids of hubs are scattered over 1..n. */
static uint64_t id_of(uint64_t rank, uint64_t n) { return (rank * 2654435761ULL + 12345) % n + 1; }

static uint64_t skewed(uint64_t n, double power) {
    uint64_t r = (uint64_t)((double)n * pow(unit(), power));
    return id_of(r < n ? r : n - 1, n);
}

static GV_GraphDB *build(uint64_t n, uint64_t m) {
    GV_GraphDB *g = graph_create(NULL);
    double t = now_us();
    for (uint64_t i = 1; i <= n; i++)
        if (graph_add_node_with_id(g, i, i % 3 ? "Person" : "Page") == 0) die("node");
    for (uint64_t i = 0; i < m; i++) {
        uint64_t s = i % 2 ? skewed(n, 2.0) : rnd() % n + 1;
        if (graph_add_edge(g, s, skewed(n, 3.0), TYPES[rnd() % 4], 1.0f + (float)(rnd() % 1000) / 500.0f) == 0)
            die("edge");
    }
    for (uint64_t i = 1; i <= n; i += 4) {
        char v[32];
        snprintf(v, sizeof v, "user-%llu", (unsigned long long)i);
        if (graph_set_node_prop(g, i, "name", v) != 0) die("prop");
    }
    printf("build %.1f s, %.0f MB\n", (now_us() - t) / 1e6, anon_mb());
    return g;
}

static int dcmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void report(const char *tag, const char *name, double *us, size_t q, uint64_t sum) {
    double total = 0;
    for (size_t i = 0; i < q; i++) total += us[i];
    qsort(us, q, sizeof(*us), dcmp);
    printf("%-7s %-14s p50 %11.2f us  p99 %11.2f us  mean %11.2f us  check %llu\n", tag, name, us[q / 2], us[q * 99 / 100],
           total / (double)q, (unsigned long long)sum);
}

/** @brief Order-independent digest of an id list. */
static uint64_t digest(const uint64_t *ids, int n) {
    uint64_t h = (uint64_t)n;
    for (int i = 0; i < n; i++) h += ids[i] * 0x9E3779B97F4A7C15ULL ^ ids[i] >> 7;
    return h % 1000000007ULL;
}

static void run(GV_GraphDB *g, const char *tag, uint64_t n, int only_hops) {
    enum { Q1 = 20000, Q2 = 60, Q3 = 20, QS = 40 };
    double *us = malloc(Q1 * sizeof(double));
    uint64_t *ids = malloc((n + 1) * sizeof(uint64_t));
    uint64_t sum = 0;
    if (!us || !ids) die("memory");
    memset(ids, 1, (n + 1) * sizeof(uint64_t));
    g_seed = 42;
    for (int pass = 0; pass < 2; pass++) {
        sum = 0;
        for (size_t i = 0; i < Q1; i++) {
            uint64_t s = rnd() % n + 1;
            double t = now_us();
            int c = graph_get_out_neighbors_typed(g, s, "LIKES", ids, n);
            us[i] = now_us() - t;
            sum += digest(ids, c);
        }
        report(tag, pass ? "1hop typed 2nd" : "1hop typed", us, Q1, sum);
        sum = 0;
        for (size_t i = 0; i < Q1; i++) {
            uint64_t s = rnd() % n + 1;
            double t = now_us();
            int c = graph_get_out_neighbors_typed(g, s, NULL, ids, n);
            us[i] = now_us() - t;
            sum += digest(ids, c);
        }
        report(tag, pass ? "1hop any 2nd" : "1hop any", us, Q1, sum);
    }
    sum = 0;
    double a0 = anon_mb();
    for (size_t i = 0; i < Q1; i++) {
        uint64_t s = (rnd() % n) / 4 * 4 + 1;
        double t = now_us();
        const char *v = graph_get_node_prop(g, s, "name");
        us[i] = now_us() - t;
        sum += v ? strlen(v) : 0;
    }
    report(tag, "node prop", us, Q1, sum);
    printf("%-7s memory grown by %d property reads: %.1f MB\n", tag, Q1, anon_mb() - a0);
    if (only_hops) goto done;
    for (int depth = 2; depth <= 3; depth++) {
        size_t q = depth == 2 ? Q2 : Q3;
        sum = 0;
        uint64_t reached = 0;
        for (size_t i = 0; i < q; i++) {
            uint64_t s = id_of(i * 17 + 1, n);
            double t = now_us();
            int c = graph_bfs(g, s, (size_t)depth, ids, n);
            us[i] = now_us() - t;
            sum += digest(ids, c);
            reached += (uint64_t)c;
        }
        report(tag, depth == 2 ? "2hop hub" : "3hop hub", us, q, sum);
        printf("%-7s reached %llu nodes per query\n", tag, (unsigned long long)(reached / q));
    }
    sum = 0;
    for (size_t i = 0; i < Q1 / 20; i++) {
        uint64_t s = rnd() % n + 1;
        double t = now_us();
        int c = graph_bfs(g, s, 2, ids, 100);
        us[i] = now_us() - t;
        sum += (uint64_t)c;
    }
    report(tag, "2hop cap 100", us, Q1 / 20, sum);
    sum = 0;
    for (size_t i = 0; i < QS; i++) {
        uint64_t s = rnd() % n + 1, e = rnd() % n + 1;
        double t = now_us();
        int c = graph_shortest_path_hops(g, s, e, ids, 64);
        us[i] = now_us() - t;
        sum += (uint64_t)(c + 1) * (i + 1);
    }
    report(tag, "path hops", us, QS, sum);
    double w = 0;
    for (size_t i = 0; i < QS / 2; i++) {
        uint64_t s = rnd() % n + 1, e = rnd() % n + 1;
        GV_GraphPath p;
        double t = now_us();
        int c = graph_shortest_path(g, s, e, &p);
        us[i] = now_us() - t;
        if (c == 0) w += p.total_weight;
        graph_free_path(&p);
    }
    report(tag, "path weighted", us, QS / 2, (uint64_t)(w * 100.0 + 0.5));
    if (tag[0] == 'm') {
        for (size_t i = 0; i < Q3; i++) {
            uint64_t s = id_of(i * 17 + 1, n);
            if (graph_add_edge(g, s, rnd() % n + 1, "KNOWS", 1.0f) == 0) die("edge");
            double t = now_us();
            sum += (uint64_t)graph_bfs(g, s, 2, ids, n);
            us[i] = now_us() - t;
        }
        report(tag, "2hop + write", us, Q3, 0);
    }
done:
    printf("%-7s memory %.0f MB\n", tag, anon_mb());
    free(us);
    free(ids);
}

int main(int argc, char **argv) {
    if (argc >= 5 && strcmp(argv[1], "build") == 0) {
        uint64_t n = strtoull(argv[3], NULL, 10), m = strtoull(argv[4], NULL, 10);
        GV_GraphDB *g = build(n, m);
        double t = now_us();
        if (graph_save(g, argv[2]) != 0) die("save");
        printf("save %.2f s\n", (now_us() - t) / 1e6);
        run(g, "memory", n, argc > 5);
        graph_destroy(g);
        return 0;
    }
    if (argc >= 3 && strcmp(argv[1], "open") == 0) {
        double a = anon_mb(), t = now_us();
        GV_GraphDB *g = graph_load(argv[2]);
        if (!g) die("load");
        printf("open %.1f ms, %.0f MB\n", (now_us() - t) / 1e3, anon_mb() - a);
        run(g, "file", graph_node_count(g), argc > 3);
        graph_destroy(g);
        return 0;
    }
    fprintf(stderr, "usage: %s build FILE NODES EDGES [hops] | open FILE [hops]\n", argv[0]);
    return 2;
}
