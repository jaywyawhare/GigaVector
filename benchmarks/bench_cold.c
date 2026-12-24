#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../src/index/cold_internal.h"
#include "core/compat.h"
#include "latency_store.h"
#include "bench_util.h"

#define NQ 300
#define K 10
#define CENTERS 4096
#define BASES 64
#define RANK 24
#define CHUNK 8192
#define PREFIX "bench"
#define BODY_WORDS 30
#define BODY_BYTES 400
#define VOCABULARY 50000
#define ATTRS 6
#define MAX_CLIENTS 64

typedef struct {
    size_t n, dim, at;
    float *centers, *bases, *queries;
    GV_ColdHit *gt;
    size_t threads;
    uint64_t *ids;
    float *out;
    size_t rows;
    size_t stop;
    int zipf;
    struct Doc *mem;
} Gen;

typedef struct Doc {
    GV_TypedMetadata attr[ATTRS];
    char value[ATTRS][16];
    char body[BODY_BYTES];
} Doc;

typedef struct {
    const char *name;
    const char *filter;
    int vector;
    int text;
    int truth;
} Case;

static const Case cases[] = {
    {"vector", NULL, 1, 0, 0},
    {"half", "t0 == \"v1\"", 1, 0, 1},
    {"tenth", "t1 == \"v1\"", 1, 0, 2},
    {"percent", "t2 == \"v1\"", 1, 0, 3},
    {"permille", "t3 == \"v1\"", 1, 0, 4},
    {"ten-rows", "t4 == \"v1\"", 1, 0, 5},
    {"far-10%", "cluster < 130", 1, 0, 6},
    {"far-3%", "cluster >= 3910", 1, 0, 7},
    {"range-or", "cluster BETWEEN 1000 AND 1100 OR (t1 == \"v2\" AND NOT t0 == \"v0\")", 1, 0, 8},
    {"none", "t1 == \"nope\"", 1, 0, -1},
    {"text", NULL, 0, 1, -1},
    {"text-10%", "t1 == \"v1\"", 0, 1, -1},
    {"text-1%", "t2 == \"v1\"", 0, 1, -1},
    {"hybrid", NULL, 1, 1, -1},
    {"hybrid-10%", "t1 == \"v1\"", 1, 1, -1},
    {"hybrid-1%", "t2 == \"v1\"", 1, 1, -1},
};
#define NCASES (sizeof(cases) / sizeof(*cases))
#define TRUTHS 9

static double uni(uint64_t *s) {
    *s += 0x9E3779B97F4A7C15ULL;
    return ((double)(gv_mix64(*s) >> 11) + 0.5) / 9007199254740992.0;
}

static float gauss(uint64_t *s) {
    double a = 0;
    for (int i = 0; i < 6; i++) a += uni(s);
    return (float)((a - 3.0) * 1.4142135);
}

static size_t row_cluster(uint64_t *s) { return (size_t)(CENTERS * pow(uni(s), 1.5)); }

static void row_tags(size_t n, uint64_t id, uint64_t t[ATTRS]) {
    const uint64_t of[ATTRS - 1] = {2, 10, 100, 1000, n / 10 + 1};
    uint64_t h = gv_mix64(id ^ 0x5DEECE66DULL), s = gv_mix64(id);
    for (int i = 0; i < ATTRS - 1; i++) t[i] = (h = gv_mix64(h + 1)) % of[i];
    t[ATTRS - 1] = row_cluster(&s);
}

static int row_matches(const uint64_t t[ATTRS], int truth) {
    if (truth == 0) return 1;
    if (truth <= 5) return t[truth - 1] == 1;
    if (truth == 6) return t[5] < 130;
    if (truth == 7) return t[5] >= 3910;
    return (t[5] >= 1000 && t[5] <= 1100) || (t[1] == 2 && t[0] != 0);
}

static unsigned zipf(uint64_t *s, double from) { return (unsigned)(from * pow(VOCABULARY / from, uni(s))); }

static void body(char *out, uint64_t seed, int words, int zipfian, double from) {
    static const char *const common[] = {
        "vector", "database", "search", "neural", "network", "embedding", "graph",
        "raft", "consensus", "replication", "index", "query", "sparse", "dense",
        "fusion", "ranking", "distance", "cosine", "cluster", "quantize", "token",
        "semantic", "retrieval", "cache", "shard", "latency", "throughput", "kernel",
    };
    uint64_t s = gv_mix64(seed ^ 0xB0D1ULL);
    for (int i = 0; i < words; i++) {
        if (zipfian) out += sprintf(out, "%sw%x", i ? " " : "", zipf(&s, from));
        else out += sprintf(out, "%s%s", i ? " " : "", common[(size_t)(uni(&s) * 28)]);
    }
}

static void gen_row(const Gen *g, uint64_t seed, float *v) {
    uint64_t s = gv_mix64(seed);
    size_t c = row_cluster(&s), dim = g->dim;
    const float *basis = g->bases + (c % BASES) * RANK * dim;
    float iso = 0.35f / sqrtf((float)dim);
    for (size_t j = 0; j < dim; j++) v[j] = g->centers[c * dim + j] + iso * gauss(&s);
    for (size_t r = 0; r < RANK; r++) {
        float w = gauss(&s) * 0.6f / sqrtf(RANK);
        for (size_t j = 0; j < dim; j++) v[j] += w * basis[r * dim + j];
    }
}

static void gen_init(Gen *g, size_t n, size_t dim) {
    memset(g, 0, sizeof(*g));
    g->n = n;
    g->dim = dim;
    g->threads = (size_t)gv_get_cpu_count();
    if (g->threads > 10) g->threads = 10;
    g->centers = malloc(CENTERS * dim * 4);
    g->bases = malloc(BASES * RANK * dim * 4);
    g->queries = malloc(NQ * dim * 4);
    g->gt = malloc(TRUTHS * NQ * K * sizeof(GV_ColdHit));
    uint64_t s = 7;
    float f = 1.0f / sqrtf((float)dim);
    for (size_t i = 0; i < CENTERS * dim; i++) g->centers[i] = gauss(&s) * f;
    for (size_t i = 0; i < BASES * RANK * dim; i++) g->bases[i] = gauss(&s) * f;
    for (size_t i = 0; i < NQ; i++) gen_row(g, 0xABCDEF000000ULL + i, g->queries + i * dim);
    for (size_t i = 0; i < TRUTHS * NQ * K; i++) g->gt[i] = (GV_ColdHit){0, INFINITY};
}

static void gen_free(Gen *g) {
    free(g->centers);
    free(g->bases);
    free(g->queries);
    free(g->gt);
    free(g->mem);
}

static void gen_doc(const Gen *g, size_t i) {
    static const char *const names[ATTRS] = {"t0", "t1", "t2", "t3", "t4", "cluster"};
    Doc *d = &g->mem[i];
    uint64_t t[ATTRS];
    row_tags(g->n, g->at + i, t);
    for (int a = 0; a < ATTRS; a++) {
        d->attr[a] = (GV_TypedMetadata){.key = (char *)names[a], .next = a + 1 < ATTRS ? &d->attr[a + 1] : NULL};
        snprintf(d->value[a], sizeof(d->value[a]), "v%llu", (unsigned long long)t[a]);
        d->attr[a].value.type = a < ATTRS - 1 ? GV_META_TYPE_STRING : GV_META_TYPE_INT64;
        if (a < ATTRS - 1) d->attr[a].value.data.string_val = d->value[a];
        else d->attr[a].value.data.int_val = (int64_t)t[a];
    }
    body(d->body, g->at + i, BODY_WORDS, g->zipf, 1.0);
}

static int gen_block(void *arg, size_t b) {
    Gen *g = arg;
    for (size_t i = b * 64; i < (b + 1) * 64 && i < g->rows; i++) {
        g->ids[i] = g->at + i;
        gen_row(g, g->at + i, g->out + i * g->dim);
        if (g->mem) gen_doc(g, i);
    }
    return 0;
}

static int gt_query(void *arg, size_t q) {
    Gen *g = arg;
    float d[256];
    for (size_t at = 0; at < g->rows; at += 256) {
        size_t m = g->rows - at < 256 ? g->rows - at : 256;
        gv_l2sq_rows(g->queries + q * g->dim, g->out + at * g->dim, m, g->dim, d);
        for (size_t i = 0; i < m; i++) {
            uint64_t t[ATTRS];
            int tagged = 0;
            for (int f = 0; f < TRUTHS; f++) {
                GV_ColdHit *h = g->gt + (f * NQ + q) * K;
                if (d[i] >= h[K - 1].distance) continue;
                if (f && !tagged++) row_tags(g->n, g->ids[at + i], t);
                if (f && !row_matches(t, f)) continue;
                size_t p = K - 1;
                for (; p > 0 && h[p - 1].distance > d[i]; p--) h[p] = h[p - 1];
                h[p] = (GV_ColdHit){g->ids[at + i], d[i]};
            }
        }
    }
    return 0;
}

static long gen_next(void *arg, size_t max, uint64_t *ids, float *vectors) {
    Gen *g = arg;
    g->rows = g->stop - g->at < max ? g->stop - g->at : max;
    if (!g->rows) return 0;
    g->ids = ids;
    g->out = vectors;
    gv_cold_parallel(g->threads, (g->rows + 63) / 64, gen_block, g);
    gv_cold_parallel(g->threads, NQ, gt_query, g);
    g->at += g->rows;
    return (long)g->rows;
}

static long gen_next_docs(void *arg, size_t max, uint64_t *ids, float *vectors, GV_ColdDoc *docs) {
    Gen *g = arg;
    if (max > CHUNK) max = CHUNK;
    long n = gen_next(arg, max, ids, vectors);
    for (long i = 0; i < n; i++) docs[i] = (GV_ColdDoc){g->mem[i].attr, g->mem[i].body};
    return n;
}

static double pct(double *v, size_t n, double p) {
    qsort(v, n, sizeof(double), cmp_double);
    size_t i = (size_t)ceil(p * (double)n);
    return v[i ? i - 1 : 0];
}

static double hit_rate(const GV_ColdHit *h, int n, const GV_ColdHit *gt) {
    int ok = 0, of = 0;
    for (int j = 0; j < K; j++) {
        if (isinf(gt[j].distance)) continue;
        of++;
        for (int i = 0; i < n; i++) ok += h[i].id == gt[j].id;
    }
    return of ? (double)ok / of : n == 0;
}

static double cpu_ms(void) {
#ifdef CLOCK_THREAD_CPUTIME_ID
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
#else
    return 0;
#endif
}

static void rm_cache(const char *dir) {
    char cmd[2048];
    snprintf(cmd, sizeof(cmd), "%s/lock", dir);
    remove(cmd);
    for (int r = 0; r < 16; r++) {
        snprintf(cmd, sizeof(cmd), "%s/region-%02d.data", dir, r);
        remove(cmd);
        snprintf(cmd, sizeof(cmd), "%s/region-%02d.index", dir, r);
        remove(cmd);
    }
    rmdir(dir);
}

static void truth_path(char *out, size_t cap, const char *dir) {
    snprintf(out, cap, "%s.truth", dir);
}

static int load_truth(Gen *g, const char *dir) {
    char path[1024];
    truth_path(path, sizeof(path), dir);
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    memset(g, 0, sizeof(*g));
    int ok = fread(&g->n, sizeof(size_t), 1, f) == 1 && fread(&g->dim, sizeof(size_t), 1, f) == 1;
    g->queries = malloc(NQ * g->dim * 4);
    g->gt = calloc(TRUTHS * NQ * K, sizeof(GV_ColdHit));
    ok = ok && fread(g->queries, g->dim * 4, NQ, f) == NQ && fread(g->gt, sizeof(GV_ColdHit), NQ * K, f) == NQ * K;
    if (ok && fread(&g->zipf, sizeof(int), 1, f) == 1)
        ok = fread(g->gt + NQ * K, sizeof(GV_ColdHit), (TRUTHS - 1) * NQ * K, f) == (TRUTHS - 1) * NQ * K;
    fclose(f);
    return ok ? 0 : -1;
}

static void print_load(void) {
    double l[3] = {0};
    if (getloadavg(l, 3) > 0) printf("load average %.1f, %ld cpus\n", l[0], gv_get_cpu_count());
}

static int do_build(const char *dir, size_t n, size_t dim, size_t per_list, size_t segments, const char *text) {
    Gen g;
    gen_init(&g, n, dim);
    if (text) {
        g.zipf = strcmp(text, "zipf") == 0;
        g.mem = malloc(CHUNK * sizeof(Doc));
    }
    GV_ObjectStore *os = object_store_open_fs(dir);
    int err = cold_index_create(os, PREFIX, dim, GV_DISTANCE_EUCLIDEAN);
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s", dir);
    char *slash = strrchr(tmp, '/');
    if (slash) *slash = '\0';
    GV_ColdConfig cfg = {.rows_per_list = per_list, .tmp_dir = slash ? tmp : ".", .build_threads = 10};
    GV_ColdIndex *ci = err ? NULL : cold_index_open(os, PREFIX, &cfg, &err);
    double t = now_ms();
    for (size_t i = 1; ci && !err && i <= segments; i++) {
        g.stop = n * i / segments;
        err = text ? cold_index_build_docs(ci, gen_next_docs, &g) : cold_index_build(ci, gen_next, &g);
    }
    t = now_ms() - t;
    GV_ColdInfo info = {0};
    if (ci) cold_index_info(ci, &info);
    printf("build n=%zu dim=%zu rows_per_list=%zu segments=%zu text=%s rc=%d %.1f s (row generation and ground truth included), rows=%llu\n",
           n, dim, per_list, info.segments, text ? text : "none", err, t / 1e3, (unsigned long long)info.segment_rows);
    cold_index_close(ci);
    object_store_destroy(os);
    char path[1024];
    truth_path(path, sizeof(path), dir);
    FILE *f = fopen(path, "wb");
    if (f) {
        fwrite(&n, sizeof(n), 1, f);
        fwrite(&dim, sizeof(dim), 1, f);
        fwrite(g.queries, dim * 4, NQ, f);
        fwrite(g.gt, sizeof(GV_ColdHit), NQ * K, f);
        fwrite(&g.zipf, sizeof(int), 1, f);
        fwrite(g.gt + NQ * K, sizeof(GV_ColdHit), (TRUTHS - 1) * NQ * K, f);
        fclose(f);
    }
    gen_free(&g);
    return err;
}

typedef struct {
    GV_ColdIndex *ci;
    GV_ObjectStore *os;
    char cache[1100];
    const Gen *g;
    const Case *c;
    size_t from, to;
    double *ms, *open_ms, *cpu;
    double recall, trips, waves, gets, mb, shared_mb, cached_mb, hits, matched, postings;
} Client;

static void *client_main(void *arg) {
    Client *c = arg;
    for (size_t i = c->from; i < c->to; i++) {
        size_t q = i % NQ;
        char text[BODY_BYTES];
        GV_ColdHit h[K];
        GV_ColdMatch m[K];
        GV_ColdStats st = {0};
        body(text, 0x9E00000000ULL + q, 3, c->g->zipf, 20.0);
        GV_ColdIndex *ci = c->ci;
        double t = now_ms(), cpu = cpu_ms();
        if (!ci) {
            rm_cache(c->cache);
            t = now_ms();
            ci = cold_index_open(c->os, PREFIX, &(GV_ColdConfig){.cache_dir = c->cache}, NULL);
            c->open_ms[i] = now_ms() - t;
        }
        int n = cold_index_query(ci, &(GV_ColdQuery){.vector = c->c->vector ? c->g->queries + q * c->g->dim : NULL,
                                                     .text = c->c->text ? text : NULL, .filter = c->c->filter, .k = K}, m, &st);
        c->ms[i] = now_ms() - t;
        c->cpu[i] = cpu_ms() - cpu;
        if (!c->ci) cold_index_close(ci);
        if (n < 0) printf("query failed: %d\n", n);
        for (int j = 0; j < n; j++) h[j] = (GV_ColdHit){m[j].id, m[j].distance};
        if (c->c->truth >= 0) c->recall += hit_rate(h, n, c->g->gt + ((size_t)c->c->truth * NQ + q) * K);
        c->trips += st.round_trips + !c->ci;
        c->waves += st.waves + !c->ci;
        c->gets += st.gets;
        c->shared_mb += (double)st.bytes_shared / 1e6;
        c->mb += (double)st.bytes_fetched / 1e6;
        c->cached_mb += (double)st.bytes_cached / 1e6;
        c->hits += n;
        c->matched += (double)st.rows_matched;
        c->postings += (double)st.postings;
    }
    if (!c->ci) rm_cache(c->cache);
    return NULL;
}

static void run_case(const char *label, const Case *cs, const Gen *g, GV_ColdIndex *ci, GV_ObjectStore *os, const char *dir,
                     size_t nq, size_t clients) {
    static Client c[MAX_CLIENTS];
    pthread_t t[MAX_CLIENTS];
    double *ms = calloc(3 * nq, sizeof(double)), start = now_ms();
    Client sum = {0};
    for (size_t i = 0; i < clients; i++) {
        c[i] = (Client){.ci = ci, .os = os, .g = g, .c = cs, .from = nq * i / clients, .to = nq * (i + 1) / clients,
                        .ms = ms, .open_ms = ms + nq, .cpu = ms + 2 * nq};
        snprintf(c[i].cache, sizeof(c[i].cache), "%s.cache-cold%zu", dir, i);
        pthread_create(&t[i], NULL, client_main, &c[i]);
    }
    for (size_t i = 0; i < clients; i++) {
        pthread_join(t[i], NULL);
        sum.recall += c[i].recall / (double)nq;
        sum.trips += c[i].trips / (double)nq;
        sum.waves += c[i].waves / (double)nq;
        sum.gets += c[i].gets / (double)nq;
        sum.shared_mb += c[i].shared_mb / (double)nq;
        sum.mb += c[i].mb / (double)nq;
        sum.cached_mb += c[i].cached_mb / (double)nq;
        sum.hits += c[i].hits / (double)nq;
        sum.matched += c[i].matched / (double)nq;
        sum.postings += c[i].postings / (double)nq;
    }
    double wall = now_ms() - start;
    printf("%s %-10s clients=%zu p50=%.2f ms p99=%.2f ms cpu p50=%.2f", label, cs->name, clients, pct(ms, nq, 0.5), pct(ms, nq, 0.99),
           pct(ms + 2 * nq, nq, 0.5));
    if (!ci) printf(" open p50=%.0f", pct(ms + nq, nq, 0.5));
    if (cs->truth >= 0) printf(" recall@10=%.4f", sum.recall);
    printf(" qps=%.0f trips=%.2f waves=%.2f gets=%.0f MB=%.2f sharedMB=%.2f cachedMB=%.2f hits=%.1f matched=%.0f postings=%.0f\n", (double)nq / wall * 1e3,
           sum.trips, sum.waves, sum.gets, sum.mb, sum.shared_mb, sum.cached_mb, sum.hits, sum.matched, sum.postings);
    free(ms);
}

static void run_fresh(const char *label, const Case *cs, const Gen *g, GV_ObjectStore *os, const char *dir, size_t nq, size_t clients) {
    char cache[1100];
    snprintf(cache, sizeof(cache), "%s.cache-shared", dir);
    rm_cache(cache);
    GV_ColdIndex *ci = cold_index_open(os, PREFIX, &(GV_ColdConfig){.cache_dir = cache}, NULL);
    if (ci) run_case(label, cs, g, ci, os, dir, nq, clients);
    GV_ColdInfo info = {0};
    if (ci) cold_index_info(ci, &info);
    printf("  read buffers at most %.0f MB\n", (double)info.memory_peak / 1e6);
    cold_index_close(ci);
    rm_cache(cache);
}

static void run_cases(const char *label, const char *list, const Gen *g, GV_ColdIndex *ci, GV_ObjectStore *os, const char *dir,
                      size_t nq, size_t clients, int fresh) {
    for (size_t i = 0; i < NCASES; i++) {
        size_t len = strlen(cases[i].name);
        for (const char *p = strstr(list, cases[i].name); p; p = strstr(p + 1, cases[i].name)) {
            if ((p == list || p[-1] == ',') && (p[len] == ',' || !p[len])) {
                if (fresh) run_fresh(label, &cases[i], g, os, dir, nq, clients);
                else run_case(label, &cases[i], g, ci, os, dir, nq, clients);
                break;
            }
        }
    }
}

typedef struct {
    GV_ColdIndex *ci;
    const Gen *g;
    double recall[NQ];
    GV_ColdStats st[NQ];
} SweepJob;

static int sweep_query(void *arg, size_t q) {
    SweepJob *j = arg;
    GV_ColdHit h[K];
    int n = cold_index_search(j->ci, j->g->queries + q * j->g->dim, K, h, &j->st[q]);
    j->recall[q] = hit_rate(h, n, j->g->gt + q * K);
    return n < 0;
}

static int do_sweep(const char *dir, int argc, char **argv) {
    Gen g;
    if (load_truth(&g, dir) != 0) return 1;
    GV_ObjectStore *os = object_store_open_fs(dir);
    GV_ColdIndex *ci = cold_index_open(os, PREFIX, NULL, NULL);
    if (!ci) return 1;
    for (int i = 0; i < argc; i++) {
        size_t np = 0, rr = 0;
        sscanf(argv[i], "%zu:%zu", &np, &rr);
        cold_index_set_search(ci, np, rr);
        static SweepJob j;
        j.ci = ci;
        j.g = &g;
        double t = now_ms();
        int rc = gv_cold_parallel(6, NQ, sweep_query, &j);
        double recall = 0, gets = 0, mb = 0, rows = 0;
        for (size_t q = 0; q < NQ; q++) {
            recall += j.recall[q] / NQ;
            gets += (double)j.st[q].gets / NQ;
            mb += (double)j.st[q].bytes_fetched / 1e6 / NQ;
            rows += (double)j.st[q].rows_scanned / NQ;
        }
        printf("nprobe=%zu rerank=%zu rc=%d recall@10=%.4f gets=%.0f MB=%.2f rows=%.0f (%.1f s)\n", np, rr, rc, recall,
               gets, mb, rows, (now_ms() - t) / 1e3);
    }
    cold_index_close(ci);
    object_store_destroy(os);
    return 0;
}

static int do_cold(const char *dir, size_t nq, size_t clients, const char *list, int fresh) {
    Gen g;
    if (load_truth(&g, dir) != 0) return 1;
    GV_ObjectStore *fs = object_store_open_fs(dir);
    LatencyStore ls;
    GV_ObjectStore *os = latency_store_open(&ls, fs, latency_model_default());
    print_load();
    printf("COLD (simulated store) n=%zu dim=%zu, %s\n", g.n, g.dim, fresh ? "one new handle for all clients" : "open included");
    run_cases(fresh ? "shared" : "cold", list, &g, NULL, os, dir, nq, clients, fresh);
    print_load();
    object_store_destroy(os);
    object_store_destroy(fs);
    gen_free(&g);
    return 0;
}

static int do_warm(const char *dir, size_t nq, size_t clients, const char *list) {
    Gen g;
    if (load_truth(&g, dir) != 0) return 1;
    GV_ObjectStore *fs = object_store_open_fs(dir);
    LatencyStore ls;
    GV_ObjectStore *os = latency_store_open(&ls, fs, latency_model_default());
    char cache[1024];
    snprintf(cache, sizeof(cache), "%s.cache-warm", dir);
    GV_ColdConfig cfg = {.cache_dir = cache, .cache_bytes = (uint64_t)6 << 30};
    GV_ColdIndex *ci = cold_index_open(os, PREFIX, &cfg, NULL);
    double t = now_ms();
    int rc = ci ? cold_index_warm(ci, 0) : -1;
    printf("WARM n=%zu dim=%zu: hint rc=%d %.1f s, %.0f MB\n", g.n, g.dim, rc, (now_ms() - t) / 1e3, (double)ls.bytes / 1e6);
    cold_index_close(ci);
    ci = cold_index_open(os, PREFIX, &cfg, NULL);
    print_load();
    run_cases("first", list, &g, ci, os, dir, nq < NQ ? nq : NQ, clients, 0);
    for (int i = 0; i < 3; i++) run_cases("warm ", list, &g, ci, os, dir, nq, clients, 0);
    print_load();
    cold_index_close(ci);
    rm_cache(cache);
    object_store_destroy(os);
    object_store_destroy(fs);
    gen_free(&g);
    return 0;
}

typedef struct {
    char *keys[4096];
    size_t n;
} Keys;

static int add_key(void *arg, const char *key, uint64_t size, int64_t mtime) {
    Keys *k = arg;
    (void)size;
    (void)mtime;
    if (k->n < 4096) k->keys[k->n++] = strdup(key);
    return 0;
}

static int do_whole(const char *dir) {
    GV_ObjectStore *fs = object_store_open_fs(dir);
    LatencyStore ls;
    GV_ObjectStore *os = latency_store_open(&ls, fs, latency_model_default());
    Keys k = {0};
    object_store_list(os, PREFIX "/", add_key, &k);
    double t = now_ms();
    for (size_t i = 0; i < k.n; i++) {
        void *d;
        size_t len;
        if (object_store_get(os, k.keys[i], &d, &len) == 0) gv_free(d);
        free(k.keys[i]);
    }
    printf("BASELINE whole-object download (simulated store, one stream as object_store_get does): %.1f s for %.0f MB in %zu "
           "objects\n", (now_ms() - t) / 1e3, (double)ls.bytes / 1e6, k.n);
    object_store_destroy(os);
    object_store_destroy(fs);
    return 0;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc >= 6 && strcmp(argv[1], "build") == 0)
        return do_build(argv[2], strtoul(argv[3], NULL, 10), strtoul(argv[4], NULL, 10), strtoul(argv[5], NULL, 10),
                        argc >= 7 ? strtoul(argv[6], NULL, 10) : 1, argc >= 8 ? argv[7] : NULL);
    if (argc >= 4 && strcmp(argv[1], "sweep") == 0) return do_sweep(argv[2], argc - 3, argv + 3);
    size_t nq = argc >= 4 ? strtoul(argv[3], NULL, 10) : 100, clients = argc >= 5 ? strtoul(argv[4], NULL, 10) : 1;
    const char *list = argc >= 6 ? argv[5] : "vector";
    if (nq < 1 || clients < 1 || clients > MAX_CLIENTS) return 2;
    if (argc >= 3 && strcmp(argv[1], "cold") == 0) return do_cold(argv[2], nq, clients, list, 0);
    if (argc >= 3 && strcmp(argv[1], "shared") == 0) return do_cold(argv[2], nq, clients, list, 1);
    if (argc >= 3 && strcmp(argv[1], "warm") == 0) return do_warm(argv[2], nq, clients, list);
    if (argc >= 3 && strcmp(argv[1], "whole") == 0) return do_whole(argv[2]);
    fprintf(stderr, "usage: bench_cold build|sweep|cold|shared|warm|whole <dir> ...\n");
    return 2;
}
