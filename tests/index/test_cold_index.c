#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/memory.h"
#include "index/cold_index.h"
#include "core/utils.h"
#include "../test_tmp.h"
#include "cold_probe.h"
#ifndef _WIN32
#include "../storage/fake_s3.h"
#include "core/http_client.h"
#endif

static int failures = 0;
#define ASSERT(c, m) do { if (!(c)) { printf("FAIL: %s (line %d)\n", (m), __LINE__); failures++; } \
                          else { printf("ok: %s\n", (m)); } } while (0)

#define DIM 48
#define K 10

static uint32_t rng_state = 1;
static float rnd(void) {
    return (float)gv_xorshift32(&rng_state) / 4294967296.0f - 0.5f;
}

static float *make_rows(size_t n, uint32_t seed) {
    float *v = malloc(n * DIM * sizeof(float)), c[40 * DIM];
    rng_state = 99;
    for (size_t i = 0; i < 40 * DIM; i++) c[i] = 4.0f * rnd();
    rng_state = seed;
    for (size_t i = 0; i < n; i++) {
        size_t k = (size_t)((rnd() + 0.5f) * 39.9f);
        for (size_t j = 0; j < DIM; j++) v[i * DIM + j] = c[k * DIM + j] + rnd();
    }
    return v;
}

typedef struct {
    const float *v;
    size_t n;
    size_t at;
    uint64_t base;
    long fail_at;
} Feed;

static long feed(void *arg, size_t max, uint64_t *ids, float *out) {
    Feed *f = arg;
    size_t m = f->n - f->at < max ? f->n - f->at : max;
    if (m > 777) m = 777;
    if (f->fail_at && (long)f->at >= f->fail_at) return -1;
    for (size_t i = 0; i < m; i++) ids[i] = f->base + f->at + i;
    memcpy(out, f->v + f->at * DIM, m * DIM * sizeof(float));
    f->at += m;
    return (long)m;
}

static double recall(GV_ColdIndex *ci, const float *rows, size_t n, const float *q, size_t nq, GV_DistanceType metric) {
    size_t ok = 0;
    for (size_t i = 0; i < nq; i++) {
        GV_ColdHit h[K];
        int got = cold_index_search(ci, q + i * DIM, K, h, NULL);
        if (got != K) return -1.0;
        for (int j = 0; j < K; j++) {
            float d = gv_distance_raw(q + i * DIM, rows + h[j].id * DIM, DIM, metric);
            if (fabsf(d - h[j].distance) > 1e-3f || (j && h[j].distance < h[j - 1].distance)) return -2.0;
            size_t closer = 0;
            for (size_t r = 0; r < n; r++) closer += gv_distance_raw(q + i * DIM, rows + r * DIM, DIM, metric) < d;
            ok += closer < K;
        }
    }
    return (double)ok / (double)(nq * K);
}

static int has(const GV_ColdHit *h, int n, uint64_t id) {
    for (int i = 0; i < n; i++) if (h[i].id == id) return 1;
    return 0;
}

static void test_metrics(void) {
    static const GV_DistanceType metrics[] = {GV_DISTANCE_EUCLIDEAN, GV_DISTANCE_COSINE, GV_DISTANCE_DOT_PRODUCT};
    size_t n = 6000;
    float *rows = make_rows(n, 5), *q = make_rows(30, 6);
    for (int m = 0; m < 3; m++) {
        char root[512];
        gv_test_mkdtemp(root, sizeof(root), "coldm");
        Probe p;
        GV_ObjectStore *os = probe_open(&p, root);
        ASSERT(cold_index_create(os, "ns", DIM, metrics[m]) == 0, "create");
        ASSERT(cold_index_create(os, "ns", DIM, metrics[m]) == GV_COLD_CONFLICT, "create refuses an existing index");
        GV_ColdConfig cfg = {.tmp_dir = root, .rows_per_list = 60, .build_threads = 3};
        GV_ColdIndex *ci = cold_index_open(os, "ns", &cfg, NULL);
        Feed f = {.v = rows, .n = n};
        ASSERT(ci && cold_index_build(ci, feed, &f) == 0, "build");
        cold_index_close(ci);
        atomic_store(&p.batches, 0);
        ci = cold_index_open(os, "ns", &cfg, NULL);
        ASSERT(atomic_load(&p.batches) == 1 && atomic_load(&p.gets) == 0, "open is one read");
        GV_ColdHit h[K];
        GV_ColdStats st;
        ASSERT(cold_index_search(ci, q, K, h, &st) == K && st.round_trips == 3, "a cold query is three batches");
        ASSERT(atomic_load(&p.batches) == 4 && st.gets == (uint32_t)atomic_load(&p.gets) &&
                   st.bytes_fetched == (uint64_t)atomic_load(&p.bytes), "stats match the store's view");
        double r = recall(ci, rows, n, q, 30, metrics[m]);
        printf("  metric %d recall %.3f\n", (int)metrics[m], r);
        ASSERT(r >= 0.95, "recall");
        cold_index_close(ci);
        probe_close(&p, os);
        gv_test_rmrf(root);
    }
    free(rows);
    free(q);
}

static void test_writes(void) {
    char root[512];
    gv_test_mkdtemp(root, sizeof(root), "coldw");
    GV_ObjectStore *os = object_store_open_fs(root);
    size_t n = 3000;
    float *rows = make_rows(n, 11);
    cold_index_create(os, "w", DIM, GV_DISTANCE_EUCLIDEAN);
    GV_ColdConfig cfg = {.tmp_dir = root, .rows_per_list = 50, .build_threads = 2};
    GV_ColdIndex *ci = cold_index_open(os, "w", &cfg, NULL), *other = cold_index_open(os, "w", &cfg, NULL);
    GV_ColdHit h[2 * K];
    GV_ColdStats st;
    GV_ColdInfo info;
    ASSERT(cold_index_search(ci, rows, K, h, &st) == 0, "an empty index has no hits");
    uint64_t ids[100];
    for (int i = 0; i < 100; i++) ids[i] = (uint64_t)i;
    ASSERT(cold_index_append(ci, ids, rows, 100) == 0, "append");
    ASSERT(cold_index_search(ci, rows + 7 * DIM, 3, h, &st) == 3 && h[0].id == 7 && h[0].distance < 1e-3f &&
               st.rows_exact == 100, "an append is searchable at once, exactly");
    ASSERT(cold_index_search(other, rows, 1, h, NULL) == 0 && cold_index_refresh(other) == 0 &&
               cold_index_search(other, rows, 1, h, NULL) == 1 && h[0].id == 0, "another handle sees it after refresh");
    uint64_t seven = 7;
    ASSERT(cold_index_delete(ci, &seven, 1) == 0 && cold_index_search(ci, rows + 7 * DIM, K, h, NULL) == K &&
               !has(h, K, 7), "a deleted pending row is gone");
    ASSERT(cold_index_append(ci, &seven, rows + 7 * DIM, 1) == 0 && cold_index_search(ci, rows + 7 * DIM, 1, h, NULL) == 1 &&
               h[0].id == 7, "a row can come back");

    Feed f = {.v = rows + 100 * DIM, .n = n - 100, .base = 100};
    ASSERT(cold_index_build(ci, feed, &f) == 0, "build takes pending rows along");
    cold_index_info(ci, &info);
    ASSERT(info.segments == 1 && info.segment_rows == n && info.pending_rows == 0 && info.pending_deletes == 0, "one segment holds all");

    uint64_t moved = 2000;
    ASSERT(cold_index_append(ci, &moved, rows, 1) == 0, "replace an indexed row");
    ASSERT(cold_index_search(ci, rows + 2000 * DIM, K, h, NULL) == K && !has(h, K, 2000), "the old version is hidden");
    ASSERT(cold_index_search(ci, rows, 2, h, NULL) == 2 && has(h, 2, 2000) && has(h, 2, 0), "the new version is found");
    uint64_t gone[3] = {5, 6, 999999};
    ASSERT(cold_index_delete(ci, gone, 3) == 0 && cold_index_search(ci, rows + 5 * DIM, K, h, NULL) == K && !has(h, K, 5),
           "a deleted indexed row is hidden");
    ASSERT(cold_index_compact(ci, 0) == 0, "compact");
    cold_index_info(ci, &info);
    ASSERT(info.segments == 2 && info.segment_rows == n + 1 && info.dead_rows == 3 && info.pending_rows == 0, "compaction records dead rows");
    ASSERT(cold_index_search(ci, rows + 2000 * DIM, K, h, NULL) == K && !has(h, K, 2000) &&
               cold_index_search(ci, rows + 5 * DIM, K, h, NULL) == K && !has(h, K, 5) &&
               cold_index_search(ci, rows, 2, h, NULL) == 2 && has(h, 2, 2000), "results survive compaction");
    uint64_t back = 5;
    ASSERT(cold_index_append(ci, &back, rows + 5 * DIM, 1) == 0 && cold_index_compact(ci, 0) == 0 &&
               cold_index_search(ci, rows + 5 * DIM, 1, h, NULL) == 1 && h[0].id == 5, "a dead id can be reused");
    uint64_t version;
    cold_index_info(ci, &info);
    version = info.version;
    ASSERT(cold_index_compact(ci, 0) == 0 && cold_index_info(ci, &info) == 0 && info.version == version, "nothing to compact changes nothing");
    ASSERT(cold_index_compact(ci, 1) == 0, "full compaction");
    cold_index_info(ci, &info);
    ASSERT(info.segments == 1 && info.segment_rows == n - 1 && info.dead_rows == 0, "full compaction drops dead rows");
    ASSERT(cold_index_search(ci, rows + 6 * DIM, K, h, NULL) == K && !has(h, K, 6) &&
               cold_index_search(ci, rows + 5 * DIM, 1, h, NULL) == 1 && h[0].id == 5, "results survive full compaction");
    ASSERT(cold_index_search(other, rows + 5 * DIM, 1, h, NULL) == 1, "a stale handle still reads its own version");
    long swept = cold_index_gc(ci, 3600);
    ASSERT(swept == 0, "gc spares young objects");
    swept = cold_index_gc(ci, 0);
    ASSERT(swept > 5 && cold_index_gc(ci, 0) == 0, "gc deletes superseded objects once");
    ASSERT(cold_index_search(ci, rows + 5 * DIM, 1, h, NULL) == 1 && h[0].id == 5, "gc keeps live objects");
    ASSERT(cold_index_search(other, rows + 9 * DIM, 1, h, NULL) == 1 && h[0].id == 9, "a handle whose objects are gone refreshes");

    uint64_t *all = malloc(n * sizeof(*all));
    for (size_t i = 0; i < n; i++) all[i] = i;
    ASSERT(cold_index_delete(ci, all, n - 20) == 0, "delete most rows");
    ASSERT(cold_index_search(ci, rows, 2 * K, h, NULL) == 2 * K, "the probe widens until k live rows are found");
    ASSERT(cold_index_delete(ci, all, n) == 0 && cold_index_search(ci, rows, K, h, NULL) == 0 && cold_index_compact(ci, 0) == 0 &&
               cold_index_info(ci, &info) == 0 && info.segments == 0, "deleting everything empties the index");
    float bad[DIM] = {0};
    bad[3] = NAN;
    ASSERT(cold_index_append(ci, all, bad, 1) != 0 && cold_index_search(ci, bad, 1, h, NULL) < 0, "NaN is refused");
    free(all);
    cold_index_close(ci);
    cold_index_close(other);
    object_store_destroy(os);
    free(rows);
    gv_test_rmrf(root);
}

typedef struct {
    GV_ObjectStore *os;
    int worker;
    const float *rows;
    int ok;
} Writer;

static void *writer_main(void *arg) {
    Writer *w = arg;
    GV_ColdIndex *ci = cold_index_open(w->os, "c", NULL, NULL);
    w->ok = ci != NULL;
    for (int i = 0; ci && i < 12; i++) {
        uint64_t id = (uint64_t)(w->worker * 100 + i);
        if (cold_index_append(ci, &id, w->rows + id * DIM, 1) != 0) w->ok = 0;
    }
    cold_index_close(ci);
    return NULL;
}

typedef struct {
    GV_ColdIndex *ci;
    const float *rows;
    atomic_int stop;
    atomic_int errors;
} Reader;

static void *reader_main(void *arg) {
    Reader *r = arg;
    for (int i = 0; !atomic_load(&r->stop); i++) {
        GV_ColdHit h[K];
        if (cold_index_search(r->ci, r->rows + (i % 400) * DIM, K, h, NULL) < 0) atomic_fetch_add(&r->errors, 1);
        if (i % 5 == 0 && cold_index_refresh(r->ci) != 0) atomic_fetch_add(&r->errors, 1);
    }
    return NULL;
}

static void test_concurrent(void) {
    char root[512], cache[600];
    gv_test_mkdtemp(root, sizeof(root), "coldc");
    snprintf(cache, sizeof(cache), "%s_cache", root);
    GV_ObjectStore *os = object_store_open_fs(root);
    float *rows = make_rows(400, 21);
    cold_index_create(os, "c", DIM, GV_DISTANCE_EUCLIDEAN);
    GV_ColdConfig cfg = {.cache_dir = cache, .rows_per_list = 10, .build_threads = 2};
    GV_ColdIndex *ci = cold_index_open(os, "c", &cfg, NULL);
    Reader rd = {.ci = ci, .rows = rows};
    pthread_t rt[2], wt[4];
    Writer w[4];
    for (int i = 0; i < 2; i++) pthread_create(&rt[i], NULL, reader_main, &rd);
    for (int i = 0; i < 4; i++) {
        w[i] = (Writer){os, i, rows, 0};
        pthread_create(&wt[i], NULL, writer_main, &w[i]);
    }
    int compacted = 0;
    for (int i = 0; i < 4; i++) compacted += cold_index_compact(ci, i == 3) == 0;
    int ok = 1;
    for (int i = 0; i < 4; i++) {
        pthread_join(wt[i], NULL);
        ok = ok && w[i].ok;
    }
    atomic_store(&rd.stop, 1);
    for (int i = 0; i < 2; i++) pthread_join(rt[i], NULL);
    ASSERT(ok && compacted == 4, "racing writers and a compactor all succeed");
    ASSERT(atomic_load(&rd.errors) == 0, "readers never fail meanwhile");
    cold_index_refresh(ci);
    int found = 0;
    for (int i = 0; i < 48; i++) {
        uint64_t id = (uint64_t)(i / 12 * 100 + i % 12);
        GV_ColdHit h[1];
        found += cold_index_search(ci, rows + id * DIM, 1, h, NULL) == 1 && h[0].id == id;
    }
    ASSERT(found == 48, "no racing append is lost");
    cold_index_close(ci);
    object_store_destroy(os);
    free(rows);
    gv_test_rmrf(root);
    gv_test_rmrf(cache);
}

typedef struct {
    GV_ObjectStore *os;
    const float *rows;
    const char *tmp;
    int rc;
} Rival;

static void rival_append(void *arg) {
    Rival *r = arg;
    uint64_t id = 5000;
    GV_ColdIndex *ci = cold_index_open(r->os, "f", NULL, NULL);
    r->rc = cold_index_append(ci, &id, r->rows, 1);
    cold_index_close(ci);
}

static void rival_compact(void *arg) {
    Rival *r = arg;
    GV_ColdConfig cfg = {.tmp_dir = r->tmp, .build_threads = 1};
    GV_ColdIndex *ci = cold_index_open(r->os, "f", &cfg, NULL);
    r->rc = cold_index_compact(ci, 0);
    cold_index_close(ci);
}

static void test_faults(void) {
    char root[512];
    gv_test_mkdtemp(root, sizeof(root), "coldf");
    Probe p;
    GV_ObjectStore *os = probe_open(&p, root);
    float *rows = make_rows(2000, 31);
    cold_index_create(os, "f", DIM, GV_DISTANCE_EUCLIDEAN);
    GV_ColdConfig cfg = {.tmp_dir = root, .rows_per_list = 50, .build_threads = 2};
    GV_ColdIndex *ci = cold_index_open(os, "f", &cfg, NULL);
    GV_ColdInfo info, after;
    GV_ColdHit h[K];
    uint64_t id = 1;

    atomic_store(&p.lose_reply, 1);
    ASSERT(cold_index_append(ci, &id, rows + DIM, 1) == 0, "a commit whose reply was lost is recognised");
    atomic_store(&p.drop_put_if, 1);
    id = 2;
    ASSERT(cold_index_append(ci, &id, rows + 2 * DIM, 1) == 0, "a commit that never arrived is sent again");
    cold_index_info(ci, &info);
    ASSERT(info.pending_rows == 2, "neither fault duplicates or drops a row");
    atomic_store(&p.fail_puts, 1);
    ASSERT(cold_index_append(ci, &id, rows, 1) == GV_COLD_ERROR, "a failed upload is an error");
    Feed f = {.v = rows, .n = 2000, .fail_at = 1500};
    ASSERT(cold_index_build(ci, feed, &f) == GV_COLD_ERROR, "a failing row source aborts the build");
    f = (Feed){.v = rows, .n = 2000};
    atomic_store(&p.fail_puts, 1);
    ASSERT(cold_index_build(ci, feed, &f) == GV_COLD_ERROR, "a failed part upload aborts the build");
    cold_index_info(ci, &after);
    ASSERT(after.version == info.version && cold_index_search(ci, rows + DIM, 1, h, NULL) == 1 && h[0].id == 1,
           "failed operations leave the index as it was");
    ASSERT(cold_index_gc(ci, 0) == 0, "an aborted build cleans up its parts");

    Rival r = {p.inner, rows + 1900 * DIM, root, -9};
    p.before_arg = &r;
    p.before_put_if = rival_append;
    f = (Feed){.v = rows, .n = 1000};
    ASSERT(cold_index_build(ci, feed, &f) == 0 && r.rc == 0, "a build rebases over a concurrent append");
    ASSERT(cold_index_search(ci, r.rows, 1, h, NULL) == 1 && h[0].id == 5000, "and keeps that append");
    p.before_put_if = rival_compact;
    f = (Feed){.v = rows + 1000 * DIM, .n = 500, .base = 1000};
    ASSERT(cold_index_build(ci, feed, &f) == GV_COLD_CONFLICT && r.rc == 0, "a build refuses to overwrite a rival's");
    f.at = 0;
    ASSERT(cold_index_build(ci, feed, &f) == 0 && cold_index_search(ci, rows + 1200 * DIM, 1, h, NULL) == 1 && h[0].id == 1200,
           "and succeeds when retried");
    atomic_store(&p.false_conflict, 1);
    f = (Feed){.v = rows + 1500 * DIM, .n = 500, .base = 1500};
    ASSERT(cold_index_build(ci, feed, &f) == 0, "a publish reported as a conflict after it landed is recognised");
    cold_index_close(ci);
    ci = cold_index_open(os, "f", &cfg, NULL);
    ASSERT(cold_index_search(ci, rows + 1700 * DIM, 1, h, NULL) == 1 && h[0].id == 1700, "and its segment is not deleted");
    cold_index_close(ci);

    ci = cold_index_open(os, "f", &cfg, NULL);
    atomic_store(&p.corrupt_next, 1);
    ASSERT(cold_index_search(ci, rows + 3 * DIM, 1, h, NULL) == 1 && h[0].id == 3 && atomic_load(&p.corrupt_next) == 0,
           "one damaged read is retried");
    cold_index_close(ci);
    for (int skip = 0; skip < 3; skip++) {
        ci = cold_index_open(os, "f", &cfg, NULL);
        atomic_store(&p.corrupt_next, 1000);
        ASSERT(cold_index_search(ci, rows + 3 * DIM, 1, h, NULL) == GV_COLD_ERROR, "persistent damage is refused");
        atomic_store(&p.corrupt_next, 0);
        cold_index_close(ci);
    }
    void *m = NULL;
    size_t len = 0;
    object_store_get(p.inner, "f/manifest", &m, &len);
    int err = 0, refused = 0, tried = 0;
    for (size_t at = 0; at < len; at += len / 40 + 1) {
        ((unsigned char *)m)[at] ^= 1;
        object_store_put(p.inner, "f/manifest", m, len);
        ((unsigned char *)m)[at] ^= 1;
        ci = cold_index_open(os, "f", &cfg, &err);
        refused += !ci && err == GV_COLD_ERROR;
        tried++;
        cold_index_close(ci);
    }
    for (size_t cut = 0; cut < len; cut += len / 20 + 1) {
        object_store_put(p.inner, "f/manifest", m, cut);
        ci = cold_index_open(os, "f", &cfg, &err);
        refused += !ci;
        tried++;
        cold_index_close(ci);
    }
    ASSERT(refused == tried, "a damaged or truncated manifest is refused");
    gv_free(m);
    ASSERT(!cold_index_open(os, "missing", &cfg, &err) && err == GV_COLD_NOT_FOUND, "a missing index is reported");
    probe_close(&p, os);
    free(rows);
    gv_test_rmrf(root);
}

/** @brief 1 when @p a and @p b hold the same @p n hits, padding aside. */
static int same_hits(const GV_ColdHit *a, const GV_ColdHit *b, size_t n) {
    size_t i = 0;
    while (i < n && a[i].id == b[i].id && a[i].distance == b[i].distance) i++;
    return i == n;
}

static void test_cache(void) {
    char root[512], cache[600], path[700];
    gv_test_mkdtemp(root, sizeof(root), "coldk");
    snprintf(cache, sizeof(cache), "%s_cache", root);
    Probe p;
    GV_ObjectStore *os = probe_open(&p, root);
    size_t n = 4000;
    float *rows = make_rows(n, 41);
    cold_index_create(os, "k", DIM, GV_DISTANCE_EUCLIDEAN);
    GV_ColdConfig cfg = {.cache_dir = cache, .cache_bytes = 32 << 20, .rows_per_list = 50, .build_threads = 2, .nprobe = 8};
    GV_ColdIndex *ci = cold_index_open(os, "k", &cfg, NULL);
    Feed f = {.v = rows, .n = n};
    ASSERT(ci && cold_index_build(ci, feed, &f) == 0, "build with a cache");
    int err = 0;
    ASSERT(!cold_index_open(os, "k", &cfg, &err) && err == GV_COLD_ERROR, "a cache directory serves one handle");
    GV_ColdHit h[K], h2[K];
    GV_ColdStats st;
    ASSERT(cold_index_search(ci, rows, K, h, &st) == K && st.round_trips == 3, "first query goes to the store");
    ASSERT(cold_index_search(ci, rows, K, h2, &st) == K && st.round_trips == 0 && st.bytes_cached > 0 &&
               same_hits(h, h2, K), "the same query is then served locally");
    ASSERT(cold_index_warm(ci, 0) == 0, "warm");
    cold_index_close(ci);
    ci = cold_index_open(os, "k", &cfg, NULL);
    atomic_store(&p.batches, 0);
    int local = 1;
    for (size_t i = 0; i < 50; i++)
        local = local && cold_index_search(ci, rows + i * 70 * DIM, K, h, &st) == K && st.round_trips == 0 && h[0].id == i * 70;
    ASSERT(local && atomic_load(&p.batches) == 0, "a warmed cache survives reopening and needs no store reads");
    cold_index_close(ci);

    snprintf(path, sizeof(path), "%s/region-00.data", cache);
    FILE *fp = fopen(path, "r+b");
    ASSERT(fp != NULL, "cache region exists");
    if (fp) {
        fseek(fp, 0, SEEK_END);
        long size = ftell(fp);
        for (long at = 0; at < size; at += 512) {
            fseek(fp, at, SEEK_SET);
            fputc(0xA5, fp);
        }
        fclose(fp);
    }
    ci = cold_index_open(os, "k", &cfg, NULL);
    int right = 1;
    for (size_t i = 0; i < 20; i++) right = right && cold_index_search(ci, rows + i * DIM, 1, h, &st) == 1 && h[0].id == i;
    ASSERT(right && atomic_load(&p.batches) > 0, "a damaged cache is refetched, never trusted");
    cold_index_close(ci);

    gv_test_rmrf(cache);
    cfg.cache_bytes = 1;
    ci = cold_index_open(os, "k", &cfg, NULL);
    for (int pass = 0; pass < 6; pass++) cold_index_warm(ci, 0);
    right = 1;
    for (size_t i = 0; i < n; i += 9) right = right && cold_index_search(ci, rows + i * DIM, 1, h, NULL) == 1 && h[0].id == i;
    ASSERT(right, "answers stay right while a tiny cache recycles");
    cold_index_close(ci);
    long total = 0;
    for (int r = 0; r < 16; r++) {
        snprintf(path, sizeof(path), "%s/region-%02d.data", cache, r);
        if (gv_test_file_exists(path)) total += gv_test_file_size(path);
    }
    ASSERT(total > 0 && total <= 16l << 20, "the cache stays within its limit");
    probe_close(&p, os);
    free(rows);
    gv_test_rmrf(root);
    gv_test_rmrf(cache);
}

#ifndef _WIN32
static void test_over_s3(void) {
    char root[512], url[64];
    gv_test_mkdtemp(root, sizeof(root), "colds3");
    static FakeS3 s;
    ASSERT(fake_s3_start(&s) == 0, "fake s3 starts");
    snprintf(url, sizeof(url), "http://127.0.0.1:%u", (unsigned)s.port);
    GV_S3Config c = {.endpoint = url, .region = FAKE_S3_REGION, .bucket = FAKE_S3_BUCKET, .access_key_id = FAKE_S3_AK,
                     .secret_access_key = FAKE_S3_SK, .path_style = 1, .max_connections = 16, .retry_base_ms = 1};
    GV_ObjectStore *os = object_store_open_s3(&c);
    float *rows = make_rows(2000, 51);
    ASSERT(cold_index_create(os, "a/b", DIM, GV_DISTANCE_COSINE) == 0, "create over s3");
    GV_ColdConfig cfg = {.tmp_dir = root, .rows_per_list = 50, .build_threads = 2};
    GV_ColdIndex *ci = cold_index_open(os, "a/b", &cfg, NULL);
    Feed f = {.v = rows, .n = 2000};
    ASSERT(ci && cold_index_build(ci, feed, &f) == 0, "build over s3");
    atomic_store(&s.fail_after_apply, 1);
    uint64_t id = 9000;
    ASSERT(cold_index_append(ci, &id, rows, 1) == 0, "append over s3");
    atomic_store(&s.fail_next, 3);
    atomic_store(&s.truncate_next, 3);
    double r = recall(ci, rows, 2000, rows + 100 * DIM, 20, GV_DISTANCE_COSINE);
    ASSERT(r >= 0.95, "recall over s3 with faults injected");
    ASSERT(cold_index_compact(ci, 1) == 0 && cold_index_gc(ci, 0) > 0, "compact and gc over s3");
    ASSERT(atomic_load(&s.bad_signature) == 0, "every request was signed");
    cold_index_close(ci);
    object_store_destroy(os);
    fake_s3_stop(&s);
    free(rows);
    gv_test_rmrf(root);
}
#endif

int main(void) {
    test_metrics();
    test_writes();
    test_concurrent();
    test_faults();
    test_cache();
#ifndef _WIN32
    if (gv_http_available()) test_over_s3();
#endif
    printf(failures ? "\nSOME TESTS FAILED (%d)\n" : "\nALL COLD INDEX TESTS PASSED\n", failures);
    return failures ? 1 : 0;
}
