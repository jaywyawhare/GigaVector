/**
 * @file bench_footprint.c
 * @brief Memory, disk, load, open and search cost per row, by phase and by structure.
 *
 * Usage: bench_footprint <dir> <n> <dim> <load|open> [key=value ...]
 * <dir> holds base.bin, query.bin and gt.bin written by "bench_disk_tier <dir> <n> <dim> gen".
 *   index=hnsw|rabitq|ivfsq8|ivfturbo|ivfpq|ivfdisk|flat   batch=10000   meta=1 (id and three fields)
 *   open: cold=N drops the files from the page cache before each of N queries; compact=N runs N compactions and saves
 *   text=1 (40 word text field and its index)   cores=2 (what the library sees)   sq8=0|1|-1
 * Memory is the private footprint (compressed pages included); file-backed pages are listed apart.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <libproc.h>
#include <mach/mach.h>
#endif

#include "../src/index/hnsw_internal.h"
#include "index/ivfdisk.h"
#include "index/ivfsq8.h"
#include "index/ivfturboquant.h"
#include "storage/database.h"
#include "storage/db_text.h"
#include "bench_util.h"

#define K 10
#define NQ 1000
#define MB 1048576.0

static const char *g_dir;
static size_t g_n, g_dim;
static int g_argc;
static char **g_argv;
static long g_cores = 2;

/** @brief Report g_cores processors to the library, which has no setting for it on macOS. */
long sysconf(int name) {
    static long (*real)(int);
    if (!real) real = (long (*)(int))dlsym(RTLD_NEXT, "sysconf");
    return name == _SC_NPROCESSORS_ONLN ? g_cores : real(name);
}

static const char *opt_s(const char *key, const char *dflt) {
    size_t kl = strlen(key);
    for (int i = 5; i < g_argc; i++)
        if (strncmp(g_argv[i], key, kl) == 0 && g_argv[i][kl] == '=') return g_argv[i] + kl + 1;
    return dflt;
}
static double opt(const char *key, double dflt) {
    const char *s = opt_s(key, NULL);
    return s ? atof(s) : dflt;
}
static void die(const char *what) {
    fprintf(stderr, "bench_footprint: %s failed\n", what);
    exit(1);
}

/** @brief Private (@p anon) and file-backed (@p file) resident bytes. */
static void memory_now(double *anon, double *file) {
    *anon = *file = 0;
#ifdef __APPLE__
    task_vm_info_data_t vm;
    mach_msg_type_number_t c = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &c) == KERN_SUCCESS) {
        *anon = (double)vm.phys_footprint;
        *file = (double)vm.external;
    }
#else
    FILE *f = fopen("/proc/self/status", "r");
    char line[256];
    while (f && fgets(line, sizeof(line), f)) {
        if (strncmp(line, "RssAnon:", 8) == 0) *anon = atof(line + 8) * 1024.0;
        if (strncmp(line, "RssFile:", 8) == 0) *file = atof(line + 8) * 1024.0;
    }
    if (f) fclose(f);
#endif
}

static _Atomic long g_peak;
static atomic_int g_stop;

/** @brief Raise g_peak to the footprint every two milliseconds. */
static void *watch_main(void *arg) {
    (void)arg;
    while (!atomic_load(&g_stop)) {
        double a, f;
        memory_now(&a, &f);
        if ((long)a > atomic_load(&g_peak)) atomic_store(&g_peak, (long)a);
        usleep(2000);
    }
    return NULL;
}

static double cpu_s(void) {
    struct rusage r;
    getrusage(RUSAGE_SELF, &r);
    return (double)(r.ru_utime.tv_sec + r.ru_stime.tv_sec) + (double)(r.ru_utime.tv_usec + r.ru_stime.tv_usec) / 1e6;
}

static double g_wall, g_cpu;
static void phase_begin(void) {
    atomic_store(&g_peak, 0);
    g_wall = now_s();
    g_cpu = cpu_s();
}

/** @brief Print what the phase since phase_begin() took and holds. */
static void phase_end(const char *name) {
    double a, f, w = now_s() - g_wall, c = cpu_s() - g_cpu;
    memory_now(&a, &f);
    double peak = (double)atomic_load(&g_peak);
    if (a > peak) peak = a;
    printf("phase %-8s wall %8.2f s cpu %8.2f s | now %7.1f MB (%6.0f B/row) peak %7.1f MB (%6.0f B/row) file %7.1f MB\n",
           name, w, c, a / MB, a / (double)g_n, peak / MB, peak / (double)g_n, f / MB);
    fflush(stdout);
}

static void path_of(char *buf, size_t cap, const char *name) { snprintf(buf, cap, "%s/%s", g_dir, name); }

static double disk_bytes(const char *path) {
    struct stat st;
    if (lstat(path, &st) != 0) return 0;
    if (!S_ISDIR(st.st_mode)) return (double)st.st_blocks * 512.0;
    DIR *dir = opendir(path);
    double sum = 0;
    struct dirent *e;
    while (dir && (e = readdir(dir))) {
        if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0) continue;
        char p[2048];
        snprintf(p, sizeof(p), "%s/%s", path, e->d_name);
        sum += disk_bytes(p);
    }
    if (dir) closedir(dir);
    return sum;
}

/** @brief Disk blocks of every file the database owns. */
static void report_disk(const char *when) {
    DIR *dir = opendir(g_dir);
    struct dirent *e;
    double sum = 0;
    while (dir && (e = readdir(dir))) {
        if (strncmp(e->d_name, "fp.db", 5) != 0) continue;
        char p[2048];
        path_of(p, sizeof(p), e->d_name);
        double b = disk_bytes(p);
        sum += b;
        if (b > 0) printf("disk %-10s %-22s %8.1f MB (%6.0f B/row)\n", when, e->d_name, b / MB, b / (double)g_n);
    }
    if (dir) closedir(dir);
    printf("disk %-10s %-22s %8.1f MB (%6.0f B/row)\n", when, "TOTAL", sum / MB, sum / (double)g_n);
    fflush(stdout);
}

static void line(const char *what, double b) {
    printf("  part %-26s %8.1f MB %7.1f B/row\n", what, b / MB, b / (double)g_n);
}

/** @brief Bytes of each HNSW structure, by allocated capacity. */
static void report_parts(const GV_Database *db) {
    const GV_SoAStorage *s = db->soa_storage;
    if (s) {
        size_t heap_rows = s->capacity > s->pf_rows ? s->capacity - s->pf_rows : 0;
        line("float vectors (heap)", (double)heap_rows * (double)g_dim * 4);
        line("float vectors (snapshot)", (double)s->pf_rows * (double)g_dim * 4);
        line("row state (33 B)", (double)s->capacity * 33);
    }
    if (db->index_type == GV_INDEX_TYPE_HNSW && db->hnsw_index) {
        const GV_HNSWIndex *ix = (const GV_HNSWIndex *)db->hnsw_index;
        line(ix->sq_region.addr ? "8-bit codes (snapshot)" : "8-bit codes", ix->sq ? (double)ix->nodes_capacity * (double)g_dim : 0);
        line(ix->nb_region.addr ? "links (snapshot)" : "links allocated", (double)ix->neighbors_capacity * 4);
        size_t used = 0;
        for (size_t i = 0; i < ix->neighbors_size; i++) used += ix->neighbors[i] >= 0;
        line("links in use", (double)used * 4);
        line("node records", (double)ix->nodes_capacity * (sizeof(GV_HNSWNode) + sizeof(size_t)));
        line("row to node map", (double)ix->node_of_vec_cap * sizeof(size_t));
        line("tail sketches", ix->tail ? (double)ix->tail->cap * (double)(ix->tail->words * 8 + sizeof(GV_HNSWSketchRow)) : 0);
        line("link locks", GV_HNSW_LOCK_STRIPES * (double)sizeof(GV_HNSWStripe));
    }
    printf("  db_get_memory_usage says %.1f MB\n", (double)db_get_memory_usage(db) / MB);
}

static void *read_file(const char *name, size_t bytes) {
    char p[1024];
    path_of(p, sizeof(p), name);
    FILE *f = fopen(p, "rb");
    void *m = malloc(bytes);
    if (!f || !m || fread(m, 1, bytes, f) != bytes) die(name);
    fclose(f);
    return m;
}

static GV_IndexType index_type(void) {
    static const struct { const char *name; GV_IndexType t; } names[] = {
        {"hnsw", GV_INDEX_TYPE_HNSW}, {"rabitq", GV_INDEX_TYPE_RABITQ}, {"ivfsq8", GV_INDEX_TYPE_IVFSQ8},
        {"ivfturbo", GV_INDEX_TYPE_IVFTURBOQUANT}, {"ivfpq", GV_INDEX_TYPE_IVFPQ},
        {"ivfdisk", GV_INDEX_TYPE_IVFDISK}, {"flat", GV_INDEX_TYPE_FLAT}};
    const char *want = opt_s("index", "hnsw");
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++)
        if (strcmp(want, names[i].name) == 0) return names[i].t;
    die("index type");
    return GV_INDEX_TYPE_HNSW;
}

static GV_Database *open_db(void) {
    char p[1024];
    path_of(p, sizeof(p), "fp.db");
    GV_IndexType t = index_type();
    GV_Database *db;
    if (t == GV_INDEX_TYPE_HNSW) {
        GV_HNSWConfig c = {.M = (size_t)opt("m", 16), .efConstruction = (size_t)opt("efc", 200), .efSearch = 50,
                           .sq8 = (int)opt("sq8", 0)};
        db = db_open_with_hnsw_config(p, g_dim, t, &c);
    } else {
        db = db_open(p, g_dim, t);
    }
    if (!db) die("open");
    return db;
}

/** @brief Zeroed pages outside the heap, so that freeing them leaves nothing behind in the footprint. */
static void *pages(size_t bytes) {
    void *m = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (m == MAP_FAILED) die("mmap");
    return m;
}

static void train(GV_Database *db, int fd) {
    if (db->index_type == GV_INDEX_TYPE_HNSW || db->index_type == GV_INDEX_TYPE_RABITQ ||
        db->index_type == GV_INDEX_TYPE_FLAT) return;
    size_t ns = g_n < 50000 ? g_n : 50000, row = g_dim * 4;
    float *s = pages(ns * row);
    for (size_t i = 0; i < ns; i++)
        if (pread(fd, s + i * g_dim, row, (off_t)((i * (g_n / ns)) * row)) != (ssize_t)row) die("read");
    int rc = 0;
    GV_IndexType t = db->index_type;
    if (t == GV_INDEX_TYPE_IVFSQ8) rc = db_ivfsq8_train(db, s, ns, g_dim);
    if (t == GV_INDEX_TYPE_IVFTURBOQUANT) rc = db_ivfturboquant_train(db, s, ns, g_dim);
    if (t == GV_INDEX_TYPE_IVFPQ) rc = db_ivfpq_train(db, s, ns, g_dim);
    if (t == GV_INDEX_TYPE_IVFDISK) rc = db_ivfdisk_train(db, s, ns, g_dim);
    if (rc != 0) die("train");
    munmap(s, ns * row);
}

static void cmd_load(void) {
    char p[1024];
    path_of(p, sizeof(p), "base.bin");
    int fd = open(p, O_RDONLY);
    if (fd < 0) die("base.bin");
    size_t batch = (size_t)opt("batch", 10000), row = g_dim * 4;
    int meta = opt("meta", 0) > 0, text = opt("text", 0) > 0;
    phase_begin();
    GV_Database *db = open_db();
    if (text && db_text_enable(db, "body", NULL) != 0) die("text");
    phase_end("create");
    phase_begin();
    train(db, fd);
    phase_end("train");
    float *rows = pages(batch * row);
    GV_BatchItem *items = calloc(batch, sizeof(*items));
    char (*buf)[3][32] = malloc(batch * sizeof(*buf)), (*ids)[32] = malloc(batch * 32), (*body)[400] = malloc(batch * 400);
    const char *(*vals)[4] = malloc(batch * sizeof(*vals)), **idp = malloc(batch * sizeof(*idp));
    static const char *const keys[] = {"category", "price", "tenant", "body"};
    uint64_t rs = 88172645463325252ull;
    phase_begin();
    for (size_t lo = 0; lo < g_n; lo += batch) {
        size_t n = g_n - lo < batch ? g_n - lo : batch;
        if (pread(fd, rows, n * row, (off_t)(lo * row)) != (ssize_t)(n * row)) die("read");
        if (!meta && !text) {
            if (db_add_vectors(db, rows, n, g_dim) != 0) die("insert");
            continue;
        }
        for (size_t i = 0; i < n; i++) {
            snprintf(ids[i], 32, "doc-%012zu", lo + i);
            snprintf(buf[i][0], 32, "cat-%llu", (unsigned long long)(bench_xorshift64(&rs) % 50));
            snprintf(buf[i][1], 32, "%llu", (unsigned long long)(bench_xorshift64(&rs) % 10000));
            snprintf(buf[i][2], 32, "t%llu", (unsigned long long)(bench_xorshift64(&rs) % 1000));
            for (int j = 0; j < 3; j++) vals[i][j] = buf[i][j];
            if (text) {
                size_t at = 0;
                for (int w = 0; w < 40; w++) {
                    double u = (double)(bench_xorshift64(&rs) >> 11) / 9007199254740992.0;
                    at += (size_t)snprintf(body[i] + at, 400 - at, "w%d ", (int)(30000.0 * u * u * u));
                }
                vals[i][3] = body[i];
            }
            items[i] = (GV_BatchItem){rows + i * g_dim, g_dim, keys, vals[i], text ? 4 : 3};
            idp[i] = ids[i];
        }
        if (db_add_vectors_by_id(db, items, idp, GV_ID_ANY, n, NULL, NULL) != (int)n) die("insert");
    }
    munmap(rows, batch * row);
    phase_end("insert");
    report_disk("inserted");
    phase_begin();
    if (db_wait_indexed(db) != 0) die("index");
    phase_end("index");
    report_parts(db);
    phase_begin();
    if (db_save(db, NULL) != 0) die("save");
    phase_end("save");
    phase_begin();
    db_close(db);
    phase_end("close");
    report_disk("closed");
}

/** @brief One pass of @p total queries: recall, wall percentiles and CPU time per query. */
static double search_pass(GV_Database *db, const float *q, const uint32_t *gt, size_t total, const char *tag, double knob) {
    double *lat = malloc(total * sizeof(double));
    size_t hits = 0;
    struct timespec c0, c1;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c0);
    for (size_t i = 0; i < total; i++) {
        GV_SearchResult r[K];
        memset(r, 0, sizeof(r));
        size_t qi = i % NQ;
        double t = now_us();
        int n = db_search(db, q + qi * g_dim, K, r, GV_DISTANCE_EUCLIDEAN);
        lat[i] = now_us() - t;
        if (n < 0) die("search");
        for (int a = 0; a < n; a++)
            for (int b = 0; b < K; b++) hits += r[a].id == gt[qi * K + (size_t)b];
        gv_search_results_free(r, (size_t)n);
    }
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c1);
    qsort(lat, total, sizeof(double), cmp_double);
    double cpu = ((double)(c1.tv_sec - c0.tv_sec) * 1e6 + (double)(c1.tv_nsec - c0.tv_nsec) / 1e3) / (double)total;
    double rec = (double)hits / (double)(total * K);
    printf("search %-6s %5.0f recall %.4f cpu %8.1f us p50 %8.1f us p99 %9.1f us\n", tag, knob, rec, cpu,
           lat[total / 2], lat[total * 99 / 100]);
    fflush(stdout);
    free(lat);
    return rec;
}

/** @brief Bytes this process has read from disk. */
static double disk_read(void) {
#ifdef __APPLE__
    rusage_info_current ri;
    return proc_pid_rusage(getpid(), RUSAGE_INFO_CURRENT, (rusage_info_t *)&ri) == 0 ? (double)ri.ri_diskio_bytesread : 0;
#else
    return 0;
#endif
}

/** @brief Drop @p path, or every file below it, from the page cache. */
static void evict(const char *path) {
    struct stat st;
    if (stat(path, &st) != 0) return;
    if (S_ISDIR(st.st_mode)) {
        DIR *dir = opendir(path);
        struct dirent *e;
        while (dir && (e = readdir(dir))) {
            char p[2048];
            snprintf(p, sizeof(p), "%s/%s", path, e->d_name);
            if (e->d_name[0] != '.') evict(p);
        }
        if (dir) closedir(dir);
        return;
    }
    int fd = st.st_size > 0 ? open(path, O_RDONLY) : -1;
    if (fd < 0) return;
    void *m = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (m != MAP_FAILED) {
        msync(m, (size_t)st.st_size, MS_INVALIDATE);
        munmap(m, (size_t)st.st_size);
    }
    close(fd);
}

static void search_cold(GV_Database *db, const float *q, size_t n) {
    char a[1024], b[1024];
    path_of(a, sizeof(a), "fp.db");
    path_of(b, sizeof(b), "fp.db.ivfdisk");
    double *ms = malloc(n * sizeof(double)), got = 0;
    for (size_t i = 0; i < n; i++) {
        GV_SearchResult r[K];
        memset(r, 0, sizeof(r));
        evict(a);
        evict(b);
        double d0 = disk_read(), t = now_ms();
        int k = db_search(db, q + i * g_dim, K, r, GV_DISTANCE_EUCLIDEAN);
        ms[i] = now_ms() - t;
        got += disk_read() - d0;
        if (k < 0) die("search");
        gv_search_results_free(r, (size_t)k);
    }
    qsort(ms, n, sizeof(double), cmp_double);
    printf("cold   %zu queries: %.0f KB read each, p50 %.2f ms p99 %.2f ms\n", n, got / (double)n / 1024, ms[n / 2], ms[n * 99 / 100]);
    free(ms);
}

static void cmd_open(void) {
    float *q = read_file("query.bin", NQ * g_dim * 4);
    uint32_t *gt = read_file("gt.bin", NQ * K * 4);
    double a, f;
    memory_now(&a, &f);
    printf("harness holds %.1f MB\n", a / MB);
    phase_begin();
    GV_Database *db = open_db();
    phase_end("open");
    phase_begin();
    search_pass(db, q, gt, 1, "first", 0);
    phase_end("first");
    for (int i = (int)opt("compact", 0); i > 0; i--)
        if (db_compact(db) != 0) die("compact");
    if (opt("compact", 0) > 0) {
        if (db_save(db, NULL) != 0) die("save");
        report_disk("compacted");
    }
    phase_begin();
    if (db->index_type == GV_INDEX_TYPE_HNSW) {
        static const size_t efs[] = {10, 16, 24, 32, 48, 64, 96, 128, 200, 400};
        search_pass(db, q, gt, NQ, "warm", 50);
        for (size_t i = 0; i < sizeof(efs) / sizeof(efs[0]); i++) {
            gv_hnsw_set_ef_search(db->hnsw_index, efs[i]);
            search_pass(db, q, gt, NQ, "ef", (double)efs[i]);
        }
    } else {
        search_pass(db, q, gt, NQ, "warm", 0);
        search_pass(db, q, gt, NQ, "default", 0);
        for (size_t p = 4; p <= 256; p *= 2) {
            if (db->index_type == GV_INDEX_TYPE_IVFSQ8) ivfsq8_set_nprobe(db->hnsw_index, p);
            else if (db->index_type == GV_INDEX_TYPE_IVFTURBOQUANT) ivfturboquant_set_nprobe(db->hnsw_index, p);
            else if (db->index_type == GV_INDEX_TYPE_IVFDISK) ivfdisk_set_nprobe(db->hnsw_index, p);
            else break;
            search_pass(db, q, gt, NQ, "nprobe", (double)p);
        }
    }
    phase_end("search");
    if (opt("cold", 0) > 0) {
        if (db->index_type == GV_INDEX_TYPE_HNSW) gv_hnsw_set_ef_search(db->hnsw_index, (size_t)opt("coldef", 100));
        if (db->index_type == GV_INDEX_TYPE_IVFDISK) ivfdisk_set_nprobe(db->hnsw_index, (size_t)opt("coldprobe", 64));
        search_cold(db, q, (size_t)opt("cold", 0));
    }
    report_parts(db);
    db_close(db);
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <dir> <n> <dim> <load|open> [key=value ...]\n", argv[0]);
        return 2;
    }
    g_argc = argc;
    g_argv = argv;
    g_dir = argv[1];
    g_n = strtoull(argv[2], NULL, 10);
    g_dim = strtoull(argv[3], NULL, 10);
    g_cores = (long)opt("cores", 2);
    pthread_t th;
    if (pthread_create(&th, NULL, watch_main, NULL) != 0) die("thread");
    printf("## n=%zu dim=%zu %s index=%s raw vectors %.1f MB (%zu B/row)\n", g_n, g_dim, argv[4], opt_s("index", "hnsw"),
           (double)g_n * (double)g_dim * 4 / MB, g_dim * 4);
    if (strcmp(argv[4], "load") == 0) cmd_load();
    else if (strcmp(argv[4], "open") == 0) cmd_open();
    else return 2;
    atomic_store(&g_stop, 1);
    pthread_join(th, NULL);
    return 0;
}
