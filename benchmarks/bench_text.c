/**
 * @file bench_text.c
 * @brief Top-k text search over a Zipf corpus: latency per query length and k, throughput, index size.
 *
 * bench_text bm25|ft|sparse [NDOCS] [QUERIES] [SAVE_PATH]
 *
 * Half of the queries are runs of words from a document plus at least one very common word ("mixed"),
 * the other half are only common words ("common"). The checksum covers ids and scores of every answer.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>

#include "index/sparse_index.h"
#include "multimodal/bm25.h"
#include "multimodal/fulltext.h"
#include "bench_util.h"

#define VOCAB 400000u
#define TOPICS 500u
#define TOPIC_WORDS 2000u
#define MAX_DOC 400u
#define KMAX 100

typedef enum { ENGINE_BM25, ENGINE_FT, ENGINE_SPARSE } Engine;

typedef struct {
    Engine engine;
    GV_BM25Index *bm;
    GV_FTIndex *ft;
    GV_SparseIndex *sp;
} Index;

static double g_cdf[VOCAB];
static char (*g_words)[12];

/** @brief Next value of a splitmix64 stream. */
static uint64_t rnd(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

/** @brief Uniform value in (0, 1). */
static double unif(uint64_t *s) { return ((double)(rnd(s) >> 11) + 0.5) / 9007199254740992.0; }

/** @brief Zipf-Mandelbrot word rank. */
static uint32_t zipf(uint64_t *s) {
    double u = unif(s) * g_cdf[VOCAB - 1];
    uint32_t lo = 0, hi = VOCAB - 1;
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2;
        if (g_cdf[mid] < u) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

/** @brief Words of document @p d: a log-normal length, one in four words from the document's topic. */
static uint32_t make_doc(uint64_t d, uint32_t *w) {
    uint64_t s = d * 0x2545F4914F6CDD1Dull + 7;
    double g = sqrt(-2.0 * log(unif(&s))) * cos(6.283185307179586 * unif(&s));
    uint32_t len = (uint32_t)(50.0 * exp(0.5 * g)) + 4, topic = (uint32_t)(rnd(&s) % TOPICS);
    if (len > MAX_DOC) len = MAX_DOC;
    for (uint32_t i = 0; i < len; i++) {
        w[i] = zipf(&s);
        if (w[i] > 200 && (rnd(&s) & 3) == 0)
            w[i] = 200 + (uint32_t)(((uint64_t)topic * 7919u + (uint64_t)(unif(&s) * unif(&s) * TOPIC_WORDS) * 131u) % (VOCAB / 8));
    }
    return len;
}

/** @brief Query @p q: @p terms distinct words. */
static void make_query(uint64_t q, uint32_t terms, uint64_t ndocs, uint32_t *out) {
    uint64_t s = q * 0x9E3779B97F4A7C15ull + terms * 1013u + 99;
    uint32_t doc[MAX_DOC];
    uint32_t len = make_doc(rnd(&s) % ndocs, doc), at = (uint32_t)(rnd(&s) % len);
    for (uint32_t n = 0, tries = 0; n < terms; tries++) {
        uint32_t w = q % 2 ? (uint32_t)(rnd(&s) % 100) : n == 0 && terms > 1 ? (uint32_t)(rnd(&s) % 10)
                     : tries < 2 * len ? doc[(at + tries) % len] : zipf(&s);
        int dup = 0;
        for (uint32_t i = 0; i < n; i++) dup |= out[i] == w;
        if (!dup) out[n++] = w;
    }
}

static void die(const char *what) {
    fprintf(stderr, "bench_text: %s failed\n", what);
    exit(1);
}

static int cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

/** @brief Sparse vector of the distinct words of @p w, weighted by count and a pseudo-random factor. */
static GV_SparseVector *make_sparse(uint32_t *w, uint32_t n) {
    uint32_t idx[MAX_DOC], m = 0;
    float val[MAX_DOC];
    qsort(w, n, sizeof(*w), cmp_u32);
    for (uint32_t i = 0; i < n; i++) {
        if (m > 0 && idx[m - 1] == w[i]) {
            val[m - 1] += 0.5f;
            continue;
        }
        idx[m] = w[i];
        val[m++] = (0.2f + (float)((w[i] * 2654435761u + n * 40503u) % 1000u) / 1000.0f) * (float)(0.2 + log(2.0 + w[i]) / 6.0);
    }
    return sparse_vector_create(VOCAB, idx, val, m);
}

static void add_doc(Index *ix, uint64_t d) {
    uint32_t w[MAX_DOC];
    uint32_t n = make_doc(d, w);
    int rc;
    if (ix->engine == ENGINE_BM25) {
        const char *t[MAX_DOC];
        for (uint32_t i = 0; i < n; i++) t[i] = g_words[w[i]];
        rc = bm25_add_document_terms(ix->bm, (size_t)d, t, n);
    } else if (ix->engine == ENGINE_FT) {
        char text[MAX_DOC * 12];
        size_t at = 0;
        for (uint32_t i = 0; i < n; i++) at += (size_t)snprintf(text + at, sizeof(text) - at, "%s ", g_words[w[i]]);
        rc = ft_add_document(ix->ft, (size_t)d, text);
    } else {
        GV_SparseVector *v = make_sparse(w, n);
        rc = v ? sparse_index_add(ix->sp, v) : -1;
    }
    if (rc != 0) die("add");
}

/** @brief Run one query; returns a checksum of ids and scores. */
static uint64_t ask(const Index *ix, const uint32_t *w, uint32_t n, size_t k) {
    uint64_t h = 1469598103934665603ull;
    int found;
    if (ix->engine == ENGINE_BM25) {
        const char *t[16];
        GV_BM25Result r[KMAX];
        for (uint32_t i = 0; i < n; i++) t[i] = g_words[w[i]];
        found = bm25_search_terms(ix->bm, t, n, k, r);
        for (int i = 0; i < found; i++) h = (h ^ r[i].doc_id ^ (uint64_t)(r[i].score * 1e6)) * 1099511628211ull;
    } else if (ix->engine == ENGINE_FT) {
        char text[256];
        size_t at = 0;
        GV_FTResult r[KMAX];
        for (uint32_t i = 0; i < n; i++) at += (size_t)snprintf(text + at, sizeof(text) - at, "%s ", g_words[w[i]]);
        found = ft_search(ix->ft, text, k, r);
        for (int i = 0; i < found; i++) h = (h ^ (uint64_t)(r[i].score * 1e4)) * 1099511628211ull;
    } else {
        uint32_t idx[16];
        float val[16];
        GV_SearchResult r[KMAX];
        memset(r, 0, sizeof(r));
        memcpy(idx, w, n * sizeof(*idx));
        qsort(idx, n, sizeof(*idx), cmp_u32);
        for (uint32_t i = 0; i < n; i++) val[i] = 0.3f + (float)(idx[i] % 7u) * 0.2f;
        GV_SparseVector *q = sparse_vector_create(VOCAB, idx, val, n);
        found = q ? sparse_index_search(ix->sp, q, k, r, GV_DISTANCE_DOT_PRODUCT) : -1;
        sparse_vector_destroy(q);
        for (int i = 0; i < found; i++) {
            h = (h ^ (uint64_t)(int64_t)(r[i].distance * -1e4f)) * 1099511628211ull;
            sparse_vector_destroy((GV_SparseVector *)(uintptr_t)r[i].sparse_vector);
        }
    }
    if (found < 0) die("search");
    return h;
}

typedef struct {
    const Index *ix;
    const uint32_t *queries;
    uint32_t nq, terms;
    size_t k;
    uint32_t *next;
} Load;

static void *load_run(void *arg) {
    Load *l = arg;
    for (uint32_t q; (q = __atomic_fetch_add(l->next, 1, __ATOMIC_RELAXED)) < l->nq;)
        (void)ask(l->ix, l->queries + (size_t)q * 16, l->terms, l->k);
    return NULL;
}

/** @brief Queries per second with @p threads callers. */
static double throughput(const Index *ix, const uint32_t *queries, uint32_t nq, uint32_t terms, size_t k, int threads) {
    uint32_t next = 0;
    Load l = {ix, queries, nq, terms, k, &next};
    pthread_t th[16];
    double t0 = now_ms();
    for (int i = 0; i < threads; i++) pthread_create(&th[i], NULL, load_run, &l);
    for (int i = 0; i < threads; i++) pthread_join(th[i], NULL);
    return nq * 1e3 / (now_ms() - t0);
}

/** @brief Resident megabytes at the peak so far. */
static double peak_mb(void) {
    struct rusage u;
    getrusage(RUSAGE_SELF, &u);
#ifdef __APPLE__
    return (double)u.ru_maxrss / 1048576.0;
#else
    return (double)u.ru_maxrss / 1024.0;
#endif
}

int main(int argc, char **argv) {
    const char *name = argc > 1 ? argv[1] : "bm25";
    uint64_t ndocs = argc > 2 ? strtoull(argv[2], NULL, 10) : 1000000;
    uint32_t nq = argc > 3 ? (uint32_t)strtoul(argv[3], NULL, 10) : 200;
    static const uint32_t LENS[] = {1, 2, 5, 10};
    static const size_t KS[] = {10, 100};

    double sum = 0;
    for (uint32_t i = 0; i < VOCAB; i++) g_cdf[i] = sum += pow((double)i + 2.7, -1.05);
    g_words = malloc(sizeof(*g_words) * VOCAB);
    for (uint32_t i = 0; i < VOCAB; i++) snprintf(g_words[i], sizeof(g_words[i]), "w%ux", i);

    Index ix = {.engine = strcmp(name, "ft") == 0 ? ENGINE_FT : strcmp(name, "sparse") == 0 ? ENGINE_SPARSE : ENGINE_BM25};
    if (ix.engine == ENGINE_BM25) ix.bm = bm25_create(NULL);
    else if (ix.engine == ENGINE_FT) ix.ft = ft_create(NULL);
    else {
        ix.sp = sparse_index_create(VOCAB);
        sparse_index_set_bm25(ix.sp, 0);
    }
    if (!ix.bm && !ix.ft && !ix.sp) die("create");

    double t0 = now_ms();
    for (uint64_t d = 0; d < ndocs; d++) add_doc(&ix, d);
    double build = now_ms() - t0;
    printf("%s docs %llu build %.1f s (%.0f docs/s) peak rss %.0f MB\n", name, (unsigned long long)ndocs, build / 1e3,
           (double)ndocs * 1e3 / build, peak_mb());
    if (ix.bm) {
        GV_BM25Stats st;
        bm25_get_stats(ix.bm, &st);
        printf("postings %zu memory %.0f MB (%.1f bytes/posting)\n", st.total_postings, (double)st.memory_bytes / 1048576.0,
               (double)st.memory_bytes / (double)st.total_postings);
    }
    if (argc > 4 && !ix.sp) {
        struct stat sb;
        t0 = now_ms();
        if ((ix.bm ? bm25_save(ix.bm, argv[4]) : ft_save(ix.ft, argv[4])) != 0 || stat(argv[4], &sb) != 0) die("save");
        printf("save %.1f s, file %.0f MB\n", (now_ms() - t0) / 1e3, (double)sb.st_size / 1048576.0);
        remove(argv[4]);
    }
    fflush(stdout);

    printf("terms   k  kind        p50 ms   p99 ms    QPS x1    QPS x4  checksum\n");
    double *lat = malloc(nq * sizeof(*lat));
    uint32_t *queries = malloc((size_t)nq * 16 * sizeof(*queries));
    for (size_t t = 0; t < sizeof(LENS) / sizeof(LENS[0]); t++) {
        for (size_t c = 0; c < sizeof(KS) / sizeof(KS[0]); c++) {
            for (uint32_t kind = 0; kind < 2; kind++) {
                for (uint32_t q = 0; q < nq; q++) make_query(q * 2ull + kind, LENS[t], ndocs, queries + (size_t)q * 16);
                uint64_t sumh = 0;
                for (uint32_t q = 0; q < nq; q++) {
                    double s = now_ms();
                    uint64_t h = ask(&ix, queries + (size_t)q * 16, LENS[t], KS[c]);
                    lat[q] = now_ms() - s;
                    sumh = sumh * 31 + h;
                }
                qsort(lat, nq, sizeof(*lat), cmp_double);
                double q1 = throughput(&ix, queries, nq, LENS[t], KS[c], 1), q4 = throughput(&ix, queries, nq, LENS[t], KS[c], 4);
                printf("%5u %3zu  %-7s %9.3f %8.3f %9.0f %9.0f  %016llx\n", LENS[t], KS[c], kind ? "common" : "mixed", lat[nq / 2],
                       lat[(size_t)(nq * 0.99)], q1, q4, (unsigned long long)sumh);
                fflush(stdout);
            }
        }
    }
    bm25_destroy(ix.bm);
    ft_destroy(ix.ft);
    sparse_index_destroy(ix.sp);
    free(queries);
    free(lat);
    free(g_words);
    return 0;
}
