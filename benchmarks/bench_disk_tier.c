/**
 * @file bench_disk_tier.c
 * @brief Larger-than-RAM IVFDISK benchmark: build, reopen, recall/latency sweep, thread scaling and churn.
 *
 * Usage: bench_disk_tier <dir> <n> <dim> <gen|build|search|churn|dbload|dbopen> [key=value ...]
 * dbload and dbopen go through the public database API; the others drive the index alone.
 */

#define _GNU_SOURCE
#include <dirent.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach/mach.h>
#endif

#include "index/index_maintenance.h"
#include "index/ivfdisk.h"
#include "search/distance.h"
#include "storage/database.h"
#include "bench_util.h"

#define K 10
#define NQ 1000
#define CLUSTERS 1000
#define LATENT 32
#define BLOCK 16384
#define MAX_THREADS 64

static const char *g_dir;
static size_t g_n, g_dim, g_threads;
static int g_argc;
static char **g_argv;

/** @brief Value of the "key=value" argument @p key, or @p dflt. */
static double opt(const char *key, double dflt) {
    size_t kl = strlen(key);
    for (int i = 5; i < g_argc; i++) {
        if (strncmp(g_argv[i], key, kl) == 0 && g_argv[i][kl] == '=') return atof(g_argv[i] + kl + 1);
    }
    return dflt;
}

/** @brief Anonymous and file-backed resident memory of this process in MB. */
static void memory_mb(double *anon, double *file) {
    *anon = *file = 0;
#ifdef __APPLE__
    task_vm_info_data_t vm;
    mach_msg_type_number_t c = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &c) == KERN_SUCCESS) {
        *anon = (double)vm.phys_footprint / 1048576.0;
        *file = (double)vm.external / 1048576.0;
    }
#else
    FILE *f = fopen("/proc/self/status", "r");
    char line[256];
    while (f && fgets(line, sizeof(line), f)) {
        if (strncmp(line, "RssAnon:", 8) == 0) *anon = atof(line + 8) / 1024.0;
        if (strncmp(line, "RssFile:", 8) == 0) *file = atof(line + 8) / 1024.0;
    }
    if (f) fclose(f);
#endif
}

static void report_memory(const char *what) {
    double a, f;
    memory_mb(&a, &f);
    printf("  %-24s anon %.0f MB, mapped file %.0f MB\n", what, a, f);
    fflush(stdout);
}

static void path_of(char *buf, size_t cap, const char *name) {
    snprintf(buf, cap, "%s/%s", g_dir, name);
}

typedef struct { uint64_t s; } Rng;
static uint64_t rng_next(Rng *r) {
    uint64_t z = (r->s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static float rng_unit(Rng *r) { return (float)((rng_next(r) >> 40) + 1) / 16777217.0f; }
static void rng_gauss(Rng *r, float *out, size_t n) {
    for (size_t i = 0; i < n; i += 2) {
        float m = sqrtf(-2.0f * logf(rng_unit(r))), a = 6.2831853f * rng_unit(r);
        out[i] = m * cosf(a);
        if (i + 1 < n) out[i + 1] = m * sinf(a);
    }
}

typedef struct { float *centers, *basis, *cum; } Model;

/** @brief Zipf-weighted clusters whose members lie on overlapping low-rank manifolds plus noise. */
static Model model_make(void) {
    Model m = { malloc(CLUSTERS * g_dim * 4), malloc((LATENT * 2) * g_dim * 4), malloc(CLUSTERS * 4) };
    Rng r = { 7 };
    rng_gauss(&r, m.basis, LATENT * 2 * g_dim);
    float z[LATENT * 2], tot = 0, spread = (float)opt("spread", 0.06);
    for (size_t c = 0; c < CLUSTERS; c++) {
        rng_gauss(&r, z, LATENT * 2);
        float *o = m.centers + c * g_dim;
        memset(o, 0, g_dim * 4);
        for (size_t l = 0; l < LATENT * 2; l++)
            for (size_t d = 0; d < g_dim; d++) o[d] += z[l] * m.basis[l * g_dim + d] * spread;
        tot += 1.0f / sqrtf((float)c + 10.0f);
        m.cum[c] = tot;
    }
    for (size_t c = 0; c < CLUSTERS; c++) m.cum[c] /= tot;
    return m;
}

static void model_rows(const Model *m, uint64_t seed, size_t n, float *out) {
    Rng r = { seed * 0x2545F4914F6CDD1Dull + 11 };
    for (size_t i = 0; i < n; i++) {
        float u = rng_unit(&r), z[LATENT * 2], *o = out + i * g_dim;
        size_t c = 0;
        while (c + 1 < CLUSTERS && m->cum[c] < u) c++;
        rng_gauss(&r, z, LATENT * 2);
        rng_gauss(&r, o, g_dim);
        for (size_t d = 0; d < g_dim; d++) o[d] = m->centers[c * g_dim + d] + 0.25f * o[d];
        for (size_t l = 0; l < LATENT * 2; l++) {
            float s = z[l] * 0.16f / sqrtf(1.0f + (float)((l * 7 + c) % (LATENT * 2)) * 0.15f);
            const float *b = m->basis + l * g_dim;
            for (size_t d = 0; d < g_dim; d++) o[d] += s * b[d];
        }
        float nn = 0;
        for (size_t d = 0; d < g_dim; d++) nn += o[d] * o[d];
        nn = 1.0f / sqrtf(nn);
        for (size_t d = 0; d < g_dim; d++) o[d] *= nn;
    }
}

typedef struct { void (*fn)(size_t t, void *ctx); void *ctx; size_t t; } Job;
static void *job_main(void *a) { Job *j = a; j->fn(j->t, j->ctx); return NULL; }
static void parallel(size_t nt, void (*fn)(size_t, void *), void *ctx) {
    pthread_t th[MAX_THREADS];
    Job j[MAX_THREADS];
    for (size_t t = 0; t < nt; t++) { j[t] = (Job){ fn, ctx, t }; pthread_create(&th[t], NULL, job_main, &j[t]); }
    for (size_t t = 0; t < nt; t++) pthread_join(th[t], NULL);
}

static Model g_model;
static int g_fd;
static size_t g_next;
static const float *g_base, *g_queries;
static uint32_t *g_gt;
static const uint8_t *g_dead;

static void gen_worker(size_t t, void *ctx) {
    (void)t; (void)ctx;
    float *buf = malloc(BLOCK * g_dim * 4);
    for (;;) {
        size_t b = __atomic_fetch_add(&g_next, 1, __ATOMIC_RELAXED), lo = b * BLOCK;
        if (lo >= g_n) break;
        size_t n = g_n - lo < BLOCK ? g_n - lo : BLOCK, bytes = n * g_dim * 4;
        model_rows(&g_model, b + 1, n, buf);
        if (pwrite(g_fd, buf, bytes, (off_t)(lo * g_dim * 4)) != (ssize_t)bytes) { perror("pwrite"); exit(1); }
    }
    free(buf);
}

/** @brief Exact top-K of each query over the live rows. */
static void gt_worker(size_t t, void *ctx) {
    (void)t; (void)ctx;
    float d[256];
    for (;;) {
        size_t q = __atomic_fetch_add(&g_next, 1, __ATOMIC_RELAXED);
        if (q >= NQ) return;
        float bd[K];
        uint32_t bi[K];
        for (int i = 0; i < K; i++) { bd[i] = INFINITY; bi[i] = UINT32_MAX; }
        for (size_t lo = 0; lo < g_n; lo += 256) {
            size_t n = g_n - lo < 256 ? g_n - lo : 256;
            gv_l2sq_rows(g_queries + q * g_dim, g_base + lo * g_dim, n, g_dim, d);
            for (size_t i = 0; i < n; i++) {
                if (d[i] >= bd[K - 1] || (g_dead && g_dead[lo + i])) continue;
                int p = K - 1;
                while (p > 0 && bd[p - 1] > d[i]) { bd[p] = bd[p - 1]; bi[p] = bi[p - 1]; p--; }
                bd[p] = d[i];
                bi[p] = (uint32_t)(lo + i);
            }
        }
        memcpy(g_gt + q * K, bi, sizeof(bi));
    }
}

static void *map_file(const char *name, size_t bytes, int prot) {
    char p[1024];
    path_of(p, sizeof(p), name);
    int fd = open(p, O_RDONLY);
    void *m = fd < 0 ? MAP_FAILED : mmap(NULL, bytes, prot, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) { perror(p); exit(1); }
    close(fd);
    return m;
}

static void write_file(const char *name, const void *data, size_t bytes) {
    char p[1024];
    path_of(p, sizeof(p), name);
    FILE *f = fopen(p, "wb");
    if (!f || fwrite(data, 1, bytes, f) != bytes || fclose(f) != 0) { perror(p); exit(1); }
}

static void open_data(void) {
    g_base = map_file("base.bin", g_n * g_dim * 4, PROT_READ);
    g_queries = map_file("query.bin", NQ * g_dim * 4, PROT_READ);
    g_gt = map_file("gt.bin", NQ * K * 4, PROT_READ);
}

static void cmd_gen(void) {
    double t0 = now_s();
    char p[1024];
    path_of(p, sizeof(p), "base.bin");
    g_model = model_make();
    g_fd = open(p, O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (g_fd < 0) { perror(p); exit(1); }
    parallel(g_threads, gen_worker, NULL);
    close(g_fd);
    float *q = malloc(NQ * g_dim * 4);
    model_rows(&g_model, 1u << 30, NQ, q);
    write_file("query.bin", q, NQ * g_dim * 4);
    g_queries = q;
    g_base = map_file("base.bin", g_n * g_dim * 4, PROT_READ);
    g_gt = malloc(NQ * K * 4);
    g_next = 0;
    parallel(g_threads, gt_worker, NULL);
    write_file("gt.bin", g_gt, NQ * K * 4);
    printf("gen: %zu x %zu and exact top-%d of %d held-out queries in %.1f s\n", g_n, g_dim, K, NQ, now_s() - t0);
}

static GV_IVFDiskConfig config(char *dir, size_t cap) {
    GV_IVFDiskConfig c;
    ivfdisk_config_init(&c);
    path_of(dir, cap, "idx.ivfdisk");
    c.data_dir = dir;
    if (opt("nlist", -1) >= 0) c.nlist = (size_t)opt("nlist", 0);
    if (opt("cache", -1) >= 0) c.cache_size_mb = (size_t)opt("cache", 0);
    if (opt("border", -1) >= 0) c.border_ratio = (float)opt("border", 0);
    if (opt("sq8", -1) >= 0) c.use_sq8 = (int)opt("sq8", 0);
    c.head_ratio = 0;
    return c;
}

static void save_head(const GV_IVFDiskIndex *ix) {
    char p[1024];
    path_of(p, sizeof(p), "head.bin");
    FILE *f = fopen(p, "wb");
    if (!f || ivfdisk_save(ix, f, 4) != 0 || fclose(f) != 0) { fprintf(stderr, "save failed\n"); exit(1); }
}

/** @brief Total size in MB of the posting files; optionally evict them from the page cache. */
static double index_files(int evict) {
    char d[1024];
    path_of(d, sizeof(d), "idx.ivfdisk/segments");
    DIR *dir = opendir(d);
    double mb = 0;
    struct dirent *e;
    while (dir && (e = readdir(dir))) {
        char p[2048];
        snprintf(p, sizeof(p), "%s/%s", d, e->d_name);
        struct stat st;
        if (stat(p, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size == 0) continue;
        mb += (double)st.st_size / 1048576.0;
        if (!evict) continue;
        int fd = open(p, O_RDONLY);
#ifdef __APPLE__
        void *m = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
        if (m != MAP_FAILED) { msync(m, (size_t)st.st_size, MS_INVALIDATE); munmap(m, (size_t)st.st_size); }
#else
        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        close(fd);
    }
    if (dir) closedir(dir);
    return mb;
}

static GV_IVFDiskIndex *reopen(void) {
    char dir[1024], p[1024];
    GV_IVFDiskConfig c = config(dir, sizeof(dir));
    path_of(p, sizeof(p), "head.bin");
    double t0 = now_s();
    FILE *f = fopen(p, "rb");
    GV_IVFDiskIndex *ix = NULL;
    if (!f || ivfdisk_load(&ix, f, g_dim, c.data_dir, 4) != 0) { fprintf(stderr, "load failed\n"); exit(1); }
    fclose(f);
    printf("reopen: %.3f s, nlist %zu, count %zu\n", now_s() - t0, ivfdisk_nlist(ix), ivfdisk_count(ix));
    return ix;
}

static void cmd_build(void) {
    char dir[1024];
    GV_IVFDiskConfig c = config(dir, sizeof(dir));
    GV_IVFDiskIndex *ix = ivfdisk_create(g_dim, &c);
    if (!ix) { fprintf(stderr, "create failed\n"); exit(1); }
    size_t ns = (size_t)opt("sample", 131072), batch = (size_t)opt("batch", 16384);
    if (ns > g_n) ns = g_n;
    float *s = malloc(ns * g_dim * 4);
    for (size_t i = 0; i < ns; i++) memcpy(s + i * g_dim, g_base + (i * g_n / ns) * g_dim, g_dim * 4);
    double t0 = now_s();
    if (ivfdisk_train(ix, s, ns) != 0) { fprintf(stderr, "train failed\n"); exit(1); }
    double t1 = now_s();
    free(s);
    size_t *ids = malloc(batch * sizeof(size_t));
    double peak = 0;
    for (size_t lo = 0; lo < g_n; lo += batch) {
        size_t n = g_n - lo < batch ? g_n - lo : batch;
        for (size_t i = 0; i < n; i++) ids[i] = lo + i;
        if (ivfdisk_insert_batch(ix, g_base + lo * g_dim, n, g_dim, ids) != 0) { fprintf(stderr, "insert failed\n"); exit(1); }
        double a, f;
        memory_mb(&a, &f);
        if (a > peak) peak = a;
    }
    double t2 = now_s();
    if (opt("maint", 1) > 0) {
        GV_IVFDiskMaintenanceConfig mc;
        ivfdisk_maintenance_config_init(&mc);
        mc.max_jobs_per_run = 1u << 30;
        GV_IVFDiskMaintenanceStats ms;
        for (int r = 0; r < 4; r++) {
            if (ivfdisk_maintenance_run(ix, &mc, &ms) != 0) { fprintf(stderr, "maintenance failed\n"); exit(1); }
            if (ms.jobs_run == 0) break;
            printf("  maintenance: %zu splits, %zu merges, %zu defrags\n", ms.splits, ms.merges, ms.defrags);
        }
    }
    double t3 = now_s();
    save_head(ix);
    printf("build: train %.1f s, insert %.1f s (%.0f vec/s), maintenance %.1f s, total %.1f s, peak anon %.0f MB, disk %.0f MB, nlist %zu\n",
           t1 - t0, t2 - t1, (double)g_n / (t2 - t1), t3 - t2, t3 - t0, peak, index_files(0), ivfdisk_nlist(ix));
    ivfdisk_destroy(ix);
    free(ids);
}

static int cmp_f(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

typedef struct { GV_IVFDiskIndex *ix; float *lat; size_t total, hits; } SearchJob;

static void search_worker(size_t t, void *ctx) {
    (void)t;
    SearchJob *j = ctx;
    for (;;) {
        size_t i = __atomic_fetch_add(&g_next, 1, __ATOMIC_RELAXED), q = i % NQ, hits = 0;
        if (i >= j->total) return;
        GV_SearchResult r[K];
        memset(r, 0, sizeof(r));
        double s = now_s();
        int n = ivfdisk_search(j->ix, g_queries + q * g_dim, K, r, GV_DISTANCE_EUCLIDEAN);
        j->lat[i] = (float)((now_s() - s) * 1e3);
        if (n < 0) { fprintf(stderr, "search failed\n"); exit(1); }
        for (int a = 0; a < n; a++)
            for (int b = 0; b < K; b++) hits += r[a].id == g_gt[q * K + (size_t)b];
        __atomic_fetch_add(&j->hits, hits, __ATOMIC_RELAXED);
    }
}

static void run_search(GV_IVFDiskIndex *ix, size_t nt, size_t total, const char *tag) {
    SearchJob j = { ix, malloc(total * sizeof(float)), total, 0 };
    g_next = 0;
    double t0 = now_s(), load[1] = { 0 };
    parallel(nt, search_worker, &j);
    double el = now_s() - t0;
    qsort(j.lat, total, sizeof(float), cmp_f);
    (void)getloadavg(load, 1);
    printf("  %-10s nprobe %4zu threads %2zu: recall@10 %.4f p50 %.3f ms p99 %.3f ms qps %.0f (load %.1f)\n", tag,
           ivfdisk_get_nprobe(ix), nt, (double)j.hits / (double)(total * K), j.lat[total / 2], j.lat[total * 99 / 100],
           (double)total / el, load[0]);
    fflush(stdout);
    free(j.lat);
}

static void cmd_search(void) {
    if (opt("evict", 0) > 0) printf("evicted %.0f MB of posting files\n", index_files(1));
    GV_IVFDiskIndex *ix = reopen();
    report_memory("after reopen");
    if (opt("evict", 0) > 0) run_search(ix, 1, (size_t)opt("coldq", 200), "cold");
    size_t reps = (size_t)opt("reps", 3);
    run_search(ix, g_threads, NQ, "warmup");
    size_t dflt = ivfdisk_get_nprobe(ix);
    if (opt("sweep", 1) > 0) {
        for (size_t p = 8; p <= 512 && p <= ivfdisk_nlist(ix); p *= 2) {
            ivfdisk_set_nprobe(ix, p);
            run_search(ix, 1, NQ, "sweep");
        }
        ivfdisk_set_nprobe(ix, dflt);
    }
    if (opt("nprobe", 0) > 0) ivfdisk_set_nprobe(ix, (size_t)opt("nprobe", 0));
    for (size_t r = 0; r < reps; r++) {
        run_search(ix, 1, NQ * 2, "warm");
        run_search(ix, g_threads, NQ * 10, "warm");
    }
    report_memory("after search");
    GV_IVFDiskStats st;
    ivfdisk_get_stats(ix, &st);
    printf("  cache %zu / %zu MB, hits %zu, misses %zu\n", st.cached_bytes >> 20, st.cache_capacity_bytes >> 20,
           st.cache_hits, st.cache_misses);
    ivfdisk_destroy(ix);
}

/** @brief Delete 10 % and overwrite 10 % of the rows, then measure recall against fresh ground truth. */
static void cmd_churn(void) {
    GV_IVFDiskIndex *ix = reopen();
    run_search(ix, g_threads, NQ, "before");
    size_t m = g_n / 10, step = (size_t)opt("churn_div", 1);
    m /= step;
    uint8_t *dead = calloc(g_n, 1);
    float *base = map_file("base.bin", g_n * g_dim * 4, PROT_READ | PROT_WRITE);
    float *fresh = malloc(BLOCK * g_dim * 4);
    double t0 = now_s();
    for (size_t i = 0; i < m; i++) {
        size_t id = i * 10;
        if (ivfdisk_delete(ix, id, base + id * g_dim) != 0) { fprintf(stderr, "delete failed\n"); exit(1); }
        dead[id] = 1;
    }
    double t1 = now_s(), upd = 0;
    g_model = model_make();
    for (size_t i = 0; i < m; i++) {
        size_t id = i * 10 + 5;
        if (i % BLOCK == 0) model_rows(&g_model, (1u << 28) + i, BLOCK, fresh);
        memcpy(base + id * g_dim, fresh + (i % BLOCK) * g_dim, g_dim * 4);
        double s = now_s();
        if (ivfdisk_update(ix, id, base + id * g_dim, g_dim) != 0) { fprintf(stderr, "update failed\n"); exit(1); }
        upd += now_s() - s;
    }
    printf("churn: %zu single deletes at %.0f/s, %zu single updates at %.0f/s\n", m, (double)m / (t1 - t0), m, (double)m / upd);
    g_dead = dead;
    g_base = base;
    g_gt = malloc(NQ * K * 4);
    g_next = 0;
    parallel(g_threads, gt_worker, NULL);
    run_search(ix, g_threads, NQ, "churned");
    GV_IVFDiskMaintenanceConfig mc;
    ivfdisk_maintenance_config_init(&mc);
    mc.max_jobs_per_run = 1u << 30;
    GV_IVFDiskMaintenanceStats ms;
    double t2 = now_s();
    if (ivfdisk_maintenance_run(ix, &mc, &ms) != 0) { fprintf(stderr, "maintenance failed\n"); exit(1); }
    printf("maintenance: %.1f s, %zu splits, %zu merges, %zu defrags, disk %.0f MB\n", now_s() - t2, ms.splits, ms.merges,
           ms.defrags, index_files(0));
    run_search(ix, g_threads, NQ, "maintained");
    run_search(ix, 1, NQ, "maintained");
    munmap(base, g_n * g_dim * 4);
    free(fresh);
    free(dead);
    report_memory("after churn");
    ivfdisk_destroy(ix);
}

/** @brief Bytes on disk of one file, or of every file under a directory, in MB. */
static double disk_mb(const char *path) {
    struct stat st;
    if (stat(path, &st) != 0) return 0;
    if (!S_ISDIR(st.st_mode)) return (double)st.st_blocks * 512.0 / 1048576.0;
    DIR *dir = opendir(path);
    double mb = 0;
    struct dirent *e;
    while (dir && (e = readdir(dir))) {
        if (e->d_name[0] == '.') continue;
        char p[2048];
        snprintf(p, sizeof(p), "%s/%s", path, e->d_name);
        mb += disk_mb(p);
    }
    if (dir) closedir(dir);
    return mb;
}

static void report_db_disk(const char *what, const char *path) {
    char p[2048], w[2048];
    snprintf(p, sizeof(p), "%s.ivfdisk", path);
    snprintf(w, sizeof(w), "%s.wal", path);
    printf("  %-24s snapshot %.0f MB, postings %.0f MB, wal %.0f MB\n", what, disk_mb(path), disk_mb(p), disk_mb(w));
    fflush(stdout);
}

typedef struct { GV_Database *db; float *lat; size_t total, hits; } DbSearchJob;

static void db_search_worker(size_t t, void *ctx) {
    (void)t;
    DbSearchJob *j = ctx;
    for (;;) {
        size_t i = __atomic_fetch_add(&g_next, 1, __ATOMIC_RELAXED), q = i % NQ, hits = 0;
        if (i >= j->total) return;
        GV_SearchResult r[K];
        memset(r, 0, sizeof(r));
        double s = now_s();
        int n = db_search(j->db, g_queries + q * g_dim, K, r, GV_DISTANCE_EUCLIDEAN);
        j->lat[i] = (float)((now_s() - s) * 1e3);
        if (n < 0) { fprintf(stderr, "search failed\n"); exit(1); }
        for (int a = 0; a < n; a++)
            for (int b = 0; b < K; b++) hits += r[a].id == g_gt[q * K + (size_t)b];
        gv_search_results_free(r, (size_t)n);
        __atomic_fetch_add(&j->hits, hits, __ATOMIC_RELAXED);
    }
}

static void run_db_search(GV_Database *db, size_t nt, size_t total, const char *tag) {
    DbSearchJob j = { db, malloc(total * sizeof(float)), total, 0 };
    g_next = 0;
    double t0 = now_s(), load[1] = { 0 };
    parallel(nt, db_search_worker, &j);
    double el = now_s() - t0;
    qsort(j.lat, total, sizeof(float), cmp_f);
    (void)getloadavg(load, 1);
    printf("  %-10s threads %2zu: recall@10 %.4f p50 %.3f ms p99 %.3f ms qps %.0f (load %.1f)\n", tag, nt,
           (double)j.hits / (double)(total * K), j.lat[total / 2], j.lat[total * 99 / 100], (double)total / el, load[0]);
    fflush(stdout);
    free(j.lat);
}

static GV_Database *bench_db_open(char *path, size_t cap) {
    GV_IVFDiskConfig c;
    ivfdisk_config_init(&c);
    if (opt("nlist", -1) >= 0) c.nlist = (size_t)opt("nlist", 0);
    if (opt("sq8", -1) >= 0) c.use_sq8 = (int)opt("sq8", 0);
    path_of(path, cap, "bench.db");
    double t0 = now_s();
    GV_Database *db = db_open_with_ivfdisk_config(path, g_dim, GV_INDEX_TYPE_IVFDISK, &c);
    if (!db) { fprintf(stderr, "open failed\n"); exit(1); }
    printf("open: %.3f s\n", now_s() - t0);
    return db;
}

/** @brief Read rows [@p lo, @p lo + @p n) of the generated data without mapping it. */
static void read_rows(int fd, size_t lo, size_t n, float *out) {
    size_t row = g_dim * 4, want = n * row;
    for (size_t at = 0; at < want;) {
        ssize_t r = pread(fd, (char *)out + at, want - at, (off_t)(lo * row + at));
        if (r <= 0) { perror("base.bin"); exit(1); }
        at += (size_t)r;
    }
}

static void cmd_dbload(void) {
    char path[1024], bp[1024];
    GV_Database *db = bench_db_open(path, sizeof(path));
    path_of(bp, sizeof(bp), "base.bin");
    int fd = open(bp, O_RDONLY);
    size_t ns = (size_t)opt("sample", 131072), batch = (size_t)opt("batch", 16384);
    if (ns > g_n) ns = g_n;
    float *s = mmap(NULL, ns * g_dim * 4, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (s == MAP_FAILED) { perror("mmap"); exit(1); }
    for (size_t i = 0; i < ns; i++) read_rows(fd, i * g_n / ns, 1, s + i * g_dim);
    double t0 = now_s();
    if (db_ivfdisk_train(db, s, ns, g_dim) != 0 || db_save(db, NULL) != 0) { fprintf(stderr, "train failed\n"); exit(1); }
    munmap(s, ns * g_dim * 4);
    double t1 = now_s(), peak = 0, file = 0, folding = 0;
    size_t every = (size_t)opt("every", 131072);
    float *rows = malloc(batch * g_dim * 4);
    for (size_t lo = 0; lo < g_n; lo += batch) {
        size_t n = g_n - lo < batch ? g_n - lo : batch;
        read_rows(fd, lo, n, rows);
        if (db_add_vectors(db, rows, n, g_dim) != 0) { fprintf(stderr, "insert failed\n"); exit(1); }
        double c0 = now_s(), a, f;
        if (every && (lo + n) % every < batch && db_compact(db) != 0) { fprintf(stderr, "compact failed\n"); exit(1); }
        folding += now_s() - c0;
        memory_mb(&a, &f);
        if (a > peak) peak = a;
        if (f > file) file = f;
    }
    free(rows);
    close(fd);
    double t2 = now_s();
    report_db_disk("after load", path);
    size_t runs = (size_t)opt("compactions", 80);
    for (size_t i = 0; i < runs; i++) {
        if (db_compact(db) != 0) { fprintf(stderr, "compact failed\n"); exit(1); }
    }
    double t3 = now_s();
    if (db_save(db, NULL) != 0) { fprintf(stderr, "save failed\n"); exit(1); }
    printf("dbload: train %.1f s, insert %.1f s (%.0f vec/s, %.1f s of it compacting), %zu compactions %.1f s, save %.1f s, peak anon in load %.0f MB, mapped file %.0f MB\n",
           t1 - t0, t2 - t1, (double)g_n / (t2 - t1), folding, runs, t3 - t2, now_s() - t3, peak, file);
    report_memory("after save");
    report_db_disk("after save", path);
    db_close(db);
}

/** @brief Rate of @p m single-row calls of kind @p op (0 insert, 1 update, 2 delete). */
static void db_single_ops(GV_Database *db, const float *rows, size_t m, int op) {
    static const char *name[] = { "inserts", "updates", "deletes" };
    double t0 = now_s();
    for (size_t i = 0; i < m; i++) {
        size_t id = (i * 7919 + (size_t)op) % g_n;
        int rc = op == 0 ? db_add_vector(db, rows + i * g_dim, g_dim)
                 : op == 1 ? db_update_vector(db, id, rows + i * g_dim, g_dim) : db_delete_vector_by_index(db, id);
        if (rc != 0) { fprintf(stderr, "%s failed at %zu\n", name[op], i); exit(1); }
    }
    printf("  single %s: %.0f/s\n", name[op], (double)m / (now_s() - t0));
    fflush(stdout);
}

static void cmd_dbopen(void) {
    char path[1024];
    GV_Database *db = bench_db_open(path, sizeof(path));
    report_memory("after open");
    size_t reps = (size_t)opt("reps", 3), m = (size_t)opt("ops", 2000);
    run_db_search(db, 1, 200, "first");
    run_db_search(db, g_threads, NQ, "warmup");
    for (size_t r = 0; r < reps; r++) {
        run_db_search(db, 1, NQ * 2, "warm");
        run_db_search(db, g_threads, NQ * 10, "warm");
    }
    report_memory("after search");
    if (m > 0) {
        float *rows = malloc(m * g_dim * 4);
        g_model = model_make();
        model_rows(&g_model, 1u << 29, m, rows);
        for (int op = 0; op < 3; op++) db_single_ops(db, rows, m, op);
        free(rows);
        run_db_search(db, 1, NQ, "written");
        report_memory("after writes");
    }
    double t0 = now_s();
    db_close(db);
    printf("close: %.3f s\n", now_s() - t0);
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <dir> <n> <dim> <gen|build|search|churn|dbload|dbopen> [key=value ...]\n", argv[0]);
        return 2;
    }
    g_argc = argc;
    g_argv = argv;
    g_dir = argv[1];
    g_n = strtoull(argv[2], NULL, 10);
    g_dim = strtoull(argv[3], NULL, 10);
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    g_threads = (size_t)opt("threads", cpus > 0 ? (double)cpus : 4);
    if (g_threads > MAX_THREADS) g_threads = MAX_THREADS;
    if (strcmp(argv[4], "gen") == 0) { cmd_gen(); return 0; }
    open_data();
    if (strcmp(argv[4], "dbload") == 0) cmd_dbload();
    else if (strcmp(argv[4], "dbopen") == 0) cmd_dbopen();
    else if (strcmp(argv[4], "build") == 0) cmd_build();
    else if (strcmp(argv[4], "search") == 0) cmd_search();
    else if (strcmp(argv[4], "churn") == 0) cmd_churn();
    else return 2;
    return 0;
}
