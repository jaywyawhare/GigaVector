#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../../src/index/cold_state.h"
#include "../test_tmp.h"
#include "cold_probe.h"

static int failures = 0;
#define ASSERT(c, m) do { if (!(c)) { printf("FAIL: %s (line %d)\n", (m), __LINE__); failures++; } \
                          else { printf("ok: %s\n", (m)); } } while (0)

#define DIM 16
#define K 10

static float val(uint64_t id, int version, int j) {
    uint64_t c = id % 37 + 1, x = (id * 1103515245u + (uint64_t)j * 12345u + (uint64_t)version * 999331u) ^ (id >> 3);
    return (float)((c * 31 + (uint64_t)j * c) % 23) + (float)(x % 1000) / 400.0f;
}

static void row_vec(uint64_t id, int version, float *v) { for (int j = 0; j < DIM; j++) v[j] = val(id, version, j); }

typedef struct {
    uint64_t at, end;
    GV_TypedMetadata meta[1024][4];
    char value[1024][3][24];
    char body[1024][64];
} Feed;

static long feed(void *arg, size_t max, uint64_t *ids, float *out, GV_ColdDoc *docs) {
    Feed *f = arg;
    size_t n = 0;
    for (; n < max && n < 1024 && f->at < f->end; n++, f->at++) {
        static char *const names[] = {"percent", "tenth", "num"};
        uint64_t id = f->at, h = (id * 2654435761u) >> 7;
        ids[n] = id;
        row_vec(id, 0, out + n * DIM);
        snprintf(f->value[n][0], 24, "p%d", (int)(h % 100));
        snprintf(f->value[n][1], 24, "t%d", (int)(h / 100 % 10));
        f->meta[n][0] = (GV_TypedMetadata){.key = names[0], .value = {.type = GV_META_TYPE_STRING, .data.string_val = f->value[n][0]}, .next = &f->meta[n][1]};
        f->meta[n][1] = (GV_TypedMetadata){.key = names[1], .value = {.type = GV_META_TYPE_STRING, .data.string_val = f->value[n][1]}, .next = &f->meta[n][2]};
        f->meta[n][2] = (GV_TypedMetadata){.key = names[2], .value = typed_int((int64_t)id), .next = &f->meta[n][3]};
        f->meta[n][3] = (GV_TypedMetadata){.key = "odd", .value = typed_bool(id % 2)};
        snprintf(f->body[n], sizeof(f->body[n]), "common word%d rare%d", (int)(id % 50), (int)(id % 900));
        docs[n] = (GV_ColdDoc){f->meta[n], f->body[n]};
    }
    return (long)n;
}

static int build(GV_ColdIndex *ci, uint64_t from, uint64_t to) {
    Feed *f = calloc(1, sizeof(*f));
    f->at = from;
    f->end = to;
    int rc = cold_index_build_docs(ci, feed, f);
    free(f);
    return rc;
}

static const struct {
    const char *what;
    int vector;
    const char *text;
    const char *filter;
    uint32_t budget;
} kinds[] = {
    {"vector", 1, NULL, NULL, GV_COLD_TRIPS_VECTOR},
    {"vector, 1 in 100", 1, NULL, "percent == \"p7\"", GV_COLD_TRIPS_FILTER},
    {"vector, 1 in 10", 1, NULL, "tenth == \"t3\"", GV_COLD_TRIPS_FILTER},
    {"vector, one row", 1, NULL, "num == 4321", GV_COLD_TRIPS_FILTER},
    {"vector, a range", 1, NULL, "num >= 2000 AND num < 5000", GV_COLD_TRIPS_FILTER},
    {"vector, two keys", 1, NULL, "percent == \"p7\" OR num < 100", GV_COLD_TRIPS_FILTER},
    {"vector, nearly all", 1, NULL, "num > 5", GV_COLD_TRIPS_FILTER},
    {"text", 0, "common rare17 word3", NULL, GV_COLD_TRIPS_TEXT},
    {"text, 1 in 10", 0, "common rare17", "tenth == \"t3\"", GV_COLD_TRIPS_TEXT},
    {"hybrid", 1, "common rare17", NULL, GV_COLD_TRIPS_TEXT},
    {"hybrid, 1 in 100", 1, "common word3", "percent == \"p7\"", GV_COLD_TRIPS_TEXT},
};
#define NKINDS (sizeof(kinds) / sizeof(*kinds))

static int run_kind(GV_ColdIndex *ci, size_t kind, uint64_t q, GV_ColdMatch *h, GV_ColdStats *st) {
    float v[DIM];
    row_vec(q, 1, v);
    return cold_index_query(ci, &(GV_ColdQuery){.vector = kinds[kind].vector ? v : NULL, .text = kinds[kind].text,
                                                .filter = kinds[kind].filter, .k = K}, h, st);
}

static void test_budget(void) {
    char root[512], cache[600];
    gv_test_mkdtemp(root, sizeof(root), "coldb");
    snprintf(cache, sizeof(cache), "%s/cache", root);
    Probe p;
    GV_ObjectStore *os = probe_open(&p, root);
    GV_ColdConfig cfg = {.tmp_dir = root, .rows_per_list = 40, .build_threads = 2};
    cold_index_create(os, "b", DIM, GV_DISTANCE_EUCLIDEAN);
    GV_ColdIndex *ci = cold_index_open(os, "b", &cfg, NULL);
    ASSERT(build(ci, 0, 8000) == 0 && build(ci, 8000, 10000) == 0, "two segments");
    uint64_t gone[] = {3, 4321, 4400};
    float v[DIM];
    row_vec(4321, 0, v);
    ASSERT(cold_index_delete(ci, gone, 3) == 0 && cold_index_append(ci, gone, v, 1) == 0, "pending writes");
    cold_index_close(ci);
    for (size_t kind = 0; kind < NKINDS; kind++) {
        int within = 1, plain = 1, warm = 1, damage = 1, raised = 0;
        for (uint64_t q = 0; q < 12; q++) {
            GV_ColdMatch h[K], again[K];
            GV_ColdStats st;
            ci = cold_index_open(os, "b", &cfg, NULL);
            atomic_store(&p.batches, 0);
            int n = run_kind(ci, kind, q * 700, h, &st);
            within &= n >= 0 && st.round_trips <= st.round_trip_limit && (int)st.round_trips == atomic_load(&p.batches) &&
                      st.waves >= st.round_trips;
            plain &= st.round_trip_limit == kinds[kind].budget;
            cold_index_close(ci);
            for (int skip = 0; skip < 4; skip++) {
                ci = cold_index_open(os, "b", &cfg, NULL);
                atomic_store(&p.corrupt_skip, skip);
                atomic_store(&p.corrupt_next, 1);
                damage &= run_kind(ci, kind, q * 700, again, &st) == n && st.round_trips <= st.round_trip_limit &&
                          (n == 0 || h[0].id == again[0].id);
                raised += st.round_trip_limit > kinds[kind].budget;
                atomic_store(&p.corrupt_skip, 0);
                atomic_store(&p.corrupt_next, 0);
                cold_index_close(ci);
            }
            GV_ColdConfig cached = cfg;
            cached.cache_dir = cache;
            ci = cold_index_open(os, "b", &cached, NULL);
            for (int pass = 0; pass < 2; pass++) {
                warm &= run_kind(ci, kind, q * 700, again, &st) == n && st.round_trips <= st.round_trip_limit;
            }
            warm &= st.round_trips == 0;
            cold_index_close(ci);
            gv_test_rmrf(cache);
        }
        printf("  %s\n", kinds[kind].what);
        ASSERT(within, "a query stays within its round trips");
        ASSERT(plain, "and the limit is the published one");
        ASSERT(damage && raised > 0, "a reread is counted and raises the limit");
        ASSERT(warm, "a repeated query reads nothing");
    }
    probe_close(&p, os);
    gv_test_rmrf(root);
}

typedef struct {
    GV_ColdIndex *ci;
    atomic_int *gate;
    int clients;
    size_t kind;
    uint64_t q;
    int n;
    GV_ColdMatch h[K];
    GV_ColdStats st;
} Client;

static void *client_main(void *arg) {
    Client *c = arg;
    if (c->gate) atomic_fetch_add(c->gate, 1);
    while (c->gate && atomic_load(c->gate) < c->clients) gv_http_sleep_ms(1);
    c->n = run_kind(c->ci, c->kind, c->q, c->h, &c->st);
    return NULL;
}

static void test_sharing(void) {
    enum { CLIENTS = 16 };
    char root[512];
    gv_test_mkdtemp(root, sizeof(root), "colds");
    Probe p;
    GV_ObjectStore *os = probe_open(&p, root);
    GV_ColdConfig cfg = {.tmp_dir = root, .rows_per_list = 40, .build_threads = 2};
    cold_index_create(os, "s", DIM, GV_DISTANCE_COSINE);
    GV_ColdIndex *ci = cold_index_open(os, "s", &cfg, NULL);
    ASSERT(build(ci, 0, 6000) == 0, "build");
    cold_index_close(ci);
    static Client one, c[CLIENTS];
    pthread_t t[CLIENTS];
    for (int round = 0; round < 6; round++) {
        size_t kind = (size_t)round % 2 ? 10 : 1;
        one = (Client){.ci = cold_index_open(os, "s", &cfg, NULL), .kind = kind, .q = 77};
        client_main(&one);
        cold_index_close(one.ci);
        if (round == 4) cfg.memory_bytes = 2 * one.st.bytes_fetched;
        ci = cold_index_open(os, "s", &cfg, NULL);
        atomic_int gate = 0;
        atomic_store(&p.gets, 0);
        atomic_store(&p.delay_ms, 25);
        atomic_store(&p.corrupt_next, round == 2 || round == 3);
        for (int i = 0; i < CLIENTS; i++) {
            c[i] = (Client){.ci = ci, .gate = &gate, .clients = CLIENTS, .kind = kind, .q = 77};
            pthread_create(&t[i], NULL, client_main, &c[i]);
        }
        int same = 1, within = 1;
        uint64_t shared = 0;
        for (int i = 0; i < CLIENTS; i++) {
            pthread_join(t[i], NULL);
            same &= c[i].n == one.n;
            for (int j = 0; same && j < one.n; j++) same &= c[i].h[j].id == one.h[j].id;
            within &= c[i].st.round_trips <= c[i].st.round_trip_limit;
            shared += c[i].st.bytes_shared;
        }
        atomic_store(&p.delay_ms, 0);
        atomic_store(&p.corrupt_next, 0);
        GV_ColdInfo info;
        cold_index_info(ci, &info);
        printf("  round %d: %d gets for %d clients, %u for one; peak %llu bytes\n", round, atomic_load(&p.gets), CLIENTS, one.st.gets,
               (unsigned long long)info.memory_peak);
        ASSERT(same && within, "every client gets the right answer within its round trips");
        if (round < 4) ASSERT(shared > 0 && atomic_load(&p.gets) < (int)one.st.gets * CLIENTS / 4, "identical reads are shared");
        else ASSERT(info.memory_peak > 0 && info.memory_peak <= cfg.memory_bytes, "reads stay within the memory limit");
        cold_index_close(ci);
    }
    probe_close(&p, os);
    gv_test_rmrf(root);
}

#define ROWS 420

typedef struct {
    int version[ROWS];
} State;

static int holds(GV_ObjectStore *os, const State *s) {
    GV_ColdIndex *ci = cold_index_open(os, "f", NULL, NULL);
    if (!ci) return 0;
    static GV_ColdHit h[2 * ROWS];
    float q[DIM] = {0};
    int want = 0, ok = 1, n = cold_index_search(ci, q, 2 * ROWS, h, NULL);
    for (int i = 0; i < ROWS; i++) want += s->version[i] > 0;
    ok = n == want;
    for (int i = 0; ok && i < n; i++) {
        float v[DIM];
        ok = h[i].id < ROWS && s->version[h[i].id] > 0;
        if (!ok) break;
        row_vec(h[i].id, s->version[h[i].id] - 1, v);
        ok = fabsf(gv_distance_raw(q, v, DIM, GV_DISTANCE_EUCLIDEAN) - h[i].distance) < 1e-2f;
    }
    cold_index_close(ci);
    return ok;
}

static int put_rows(GV_ColdIndex *ci, uint64_t from, uint64_t n, int version) {
    uint64_t ids[ROWS];
    float *v = malloc(n * DIM * sizeof(float));
    for (uint64_t i = 0; i < n; i++) {
        ids[i] = from + i;
        row_vec(from + i, version - 1, v + i * DIM);
    }
    int rc = cold_index_append(ci, ids, v, n);
    free(v);
    return rc;
}

static int drop_rows(GV_ColdIndex *ci, uint64_t from, uint64_t n) {
    uint64_t ids[ROWS];
    for (uint64_t i = 0; i < n; i++) ids[i] = from + i;
    return cold_index_delete(ci, ids, n);
}

static void set(State *s, int from, int n, int version) { for (int i = from; i < from + n; i++) s->version[i] = version; }

static State prepare(GV_ObjectStore *os) {
    State s = {{0}};
    GV_ColdConfig cfg = {.rows_per_list = 20, .build_threads = 1, .max_segments = 100};
    GV_ColdIndex *ci = cold_index_open(os, "f", &cfg, NULL);
    int rc = build(ci, 0, 200) | build(ci, 200, 300) | build(ci, 300, 350);
    set(&s, 0, 350, 1);
    rc |= put_rows(ci, 10, 5, 2) | drop_rows(ci, 210, 5) | put_rows(ci, 350, 10, 1) | drop_rows(ci, 352, 1);
    set(&s, 10, 5, 2);
    set(&s, 210, 5, 0);
    set(&s, 350, 10, 1);
    set(&s, 352, 1, 0);
    ASSERT(rc == 0 && holds(os, &s), "prepared index");
    cold_index_close(ci);
    return s;
}

static int do_append(GV_ColdIndex *ci, State *after) {
    set(after, 5, 20, 3);
    set(after, 400, 10, 3);
    int rc = put_rows(ci, 5, 20, 3);
    return rc ? rc : put_rows(ci, 400, 10, 3);
}
static int do_delete(GV_ColdIndex *ci, State *after) {
    set(after, 100, 50, 0);
    return drop_rows(ci, 100, 50);
}
static int do_build(GV_ColdIndex *ci, State *after) {
    set(after, 340, 60, 1);
    return build(ci, 340, 400);
}
static int do_fold(GV_ColdIndex *ci, State *after) {
    (void)after;
    return cold_index_compact(ci, 0);
}
static int do_full(GV_ColdIndex *ci, State *after) {
    (void)after;
    return cold_index_compact(ci, 1);
}
static int do_gc(GV_ColdIndex *ci, State *after) {
    (void)after;
    long n = cold_index_gc(ci, 0);
    return n < 0 ? (int)n : 0;
}

static void test_every_step(void) {
    static const struct {
        const char *name;
        int (*run)(GV_ColdIndex *, State *);
    } ops[] = {{"append", do_append}, {"delete", do_delete}, {"build", do_build}, {"compact", do_fold}, {"full compact", do_full}, {"gc", do_gc}};
    for (size_t o = 0; o < sizeof(ops) / sizeof(*ops); o++) {
        int steps = 0, atomic = 1, again = 1, clean = 1;
        for (int after = 0; after < 2; after++) {
            for (int step = 1;; step++) {
                char root[512];
                gv_test_mkdtemp(root, sizeof(root), "coldf");
                Probe p;
                GV_ObjectStore *os = probe_open(&p, root);
                cold_index_create(os, "f", DIM, GV_DISTANCE_EUCLIDEAN);
                int quiet = failures;
                State before = prepare(os), then = before, half = before;
                if (o == 0) set(&half, 5, 20, 3);
                GV_ColdConfig cfg = {.tmp_dir = root, .rows_per_list = 20, .build_threads = 1, .max_segments = 2};
                GV_ColdIndex *ci = cold_index_open(os, "f", &cfg, NULL);
                p.fail_after = after;
                atomic_store(&p.fail_at, step);
                (void)ops[o].run(ci, &then);
                int fired = atomic_load(&p.fail_at) <= 0;
                atomic_store(&p.fail_at, 0);
                atomic &= holds(os, &before) || holds(os, &then) || holds(os, &half);
                State end = before;
                int rc = 0;
                for (int i = 0; i < 3 && (rc = ops[o].run(ci, &end)) != 0; i++) cold_index_refresh(ci);
                again &= rc == 0 && holds(os, &end);
                clean &= cold_index_gc(ci, 0) >= 0 && cold_index_gc(ci, 0) == 0 && holds(os, &end);
                cold_index_close(ci);
                probe_close(&p, os);
                gv_test_rmrf(root);
                steps++;
                if (!fired || failures > quiet) break;
            }
        }
        printf("  %s: %d failures injected\n", ops[o].name, steps - 2);
        ASSERT(steps > 4, "every store call of the operation was failed");
        ASSERT(atomic, "a failure leaves the old or the new state");
        ASSERT(again, "the operation succeeds when repeated");
        ASSERT(clean, "collection leaves exactly the live objects");
    }
}

static int count_key(void *arg, const char *key, uint64_t size, int64_t mtime) {
    (void)key;
    (void)size;
    (void)mtime;
    ++*(int *)arg;
    return 0;
}

static int objects(GV_ObjectStore *os, const char *prefix) {
    int n = 0;
    object_store_list(os, prefix, count_key, &n);
    return n;
}

static void test_segments(void) {
    char root[512];
    gv_test_mkdtemp(root, sizeof(root), "coldn");
    GV_ObjectStore *os = object_store_open_fs(root);
    State s = {{0}};
    size_t most = 0;
    int rc = cold_index_create(os, "f", DIM, GV_DISTANCE_EUCLIDEAN);
    GV_ColdIndex *ci = cold_index_open(os, "f", &(GV_ColdConfig){.tmp_dir = root, .rows_per_list = 20, .max_segments = 3}, NULL);
    for (int i = 0; i < 42; i++) {
        rc |= put_rows(ci, (uint64_t)i * 10, 10, 1) | cold_index_compact(ci, 0);
        set(&s, i * 10, 10, 1);
        GV_ColdInfo info;
        cold_index_info(ci, &info);
        if (info.segments > most) most = info.segments;
    }
    printf("  at most %zu segments\n", most);
    ASSERT(rc == 0 && most <= 3, "compaction bounds the number of segments");
    ASSERT(holds(os, &s), "and keeps every row");
    ASSERT(drop_rows(ci, 0, 300) == 0 && cold_index_compact(ci, 0) == 0, "delete most rows");
    set(&s, 0, 300, 0);
    ASSERT(holds(os, &s), "they are gone");
    ASSERT(cold_index_compact(ci, 0) == 0, "compact again");
    GV_ColdInfo info;
    cold_index_info(ci, &info);
    ASSERT(info.dead_rows * 2 < info.segment_rows && holds(os, &s), "segments of mostly dead rows are rewritten");
    cold_index_close(ci);
    object_store_destroy(os);
    gv_test_rmrf(root);
}

static void test_readers(void) {
    char root[512];
    gv_test_mkdtemp(root, sizeof(root), "coldr");
    Probe p;
    GV_ObjectStore *os = probe_open(&p, root);
    cold_index_create(os, "f", DIM, GV_DISTANCE_EUCLIDEAN);
    State s = prepare(os);
    GV_ColdIndex *ci = cold_index_open(os, "f", &(GV_ColdConfig){.tmp_dir = root, .rows_per_list = 20}, NULL);
    GV_ColdIndex *held = cold_index_open(os, "f", &(GV_ColdConfig){.lease_sec = 600}, NULL);
    ColdSnap *mine = gv_cold_snap_acquire(ci);
    ASSERT(held && cold_index_compact(ci, 1) == 0, "compact under an open reader");
    ASSERT(cold_index_gc(ci, 0) == 0, "nothing a reader uses is deleted");
    static GV_ColdHit h[2 * ROWS];
    float q[DIM] = {0};
    int want = 0;
    for (int i = 0; i < ROWS; i++) want += s.version[i] > 0;
    atomic_store(&p.batches, 0);
    GV_ColdStats st;
    ASSERT(cold_index_search(held, q, 2 * ROWS, h, &st) == want && atomic_load(&p.batches) == (int)st.round_trips,
           "the reader finishes without another manifest");
    cold_index_close(held);
    ASSERT(cold_index_gc(ci, 0) == 0, "nor what a running query of the same handle uses");
    gv_cold_snap_release(mine);
    ASSERT(cold_index_gc(ci, 3600) == 0, "objects that left the manifest just now are young whatever their age");
    long n = cold_index_gc(ci, 0);
    ASSERT(n > 5 && cold_index_gc(ci, 0) == 0 && holds(os, &s), "afterwards they go");

    ColdLease lease = {0};
    ASSERT(gv_cold_lease_build(ci, &lease, UINT64_MAX) == 0 && object_store_put(os, "f/0123456789abcdef0123456789abcdef.c000000", "x", 1) == 0,
           "a build uploads its first part");
    ASSERT(cold_index_gc(ci, 0) == 0, "parts of a running build stay");
    gv_cold_lease_end(ci, &lease);
    ASSERT(cold_index_gc(ci, 0) == 1, "parts of an abandoned build go");
    lease = (ColdLease){.expires = 1};
    ASSERT(gv_cold_lease_build(ci, &lease, 1) != 0, "a build whose lease lapsed cannot go on");
    ASSERT(object_store_put(os, "f/0123456789abcdef0123456789abcdef.lease", "junk", 4) == 0 && cold_index_gc(ci, 0) == GV_COLD_ERROR,
           "an unreadable lease stops collection");
    ASSERT(object_store_delete(os, "f/0123456789abcdef0123456789abcdef.lease") == 0 && objects(os, "f/") < 10, "few objects remain");
    cold_index_close(ci);
    probe_close(&p, os);
    gv_test_rmrf(root);
}

enum { BIG_N = 1200 };

static int big_right(GV_ColdIndex *ci, GV_DistanceType metric, const float *v, const char *filter, int step) {
    static GV_ColdMatch h[BIG_N];
    int ok = 1;
    for (int q = 1; q < BIG_N; q += 199) {
        float best = INFINITY;
        for (int i = q % step; i < BIG_N; i += step) best = fminf(best, gv_distance_raw(v + q * DIM, v + i * DIM, DIM, metric));
        char expr[32];
        snprintf(expr, sizeof(expr), filter ? filter : "", q % step);
        int n = cold_index_query(ci, &(GV_ColdQuery){.vector = v + q * DIM, .filter = filter ? expr : NULL, .k = BIG_N}, h, NULL);
        ok &= n == BIG_N / step && h[0].distance <= best + 1e-3f * fabsf(best);
        for (int i = 0; i < n; i++) ok &= isfinite(h[i].distance) && (int)h[i].id % step == (filter ? q % step : 0);
    }
    return ok;
}

static void test_large(void) {
    static const GV_DistanceType metric[] = {GV_DISTANCE_EUCLIDEAN, GV_DISTANCE_COSINE, GV_DISTANCE_DOT_PRODUCT};
    static const struct { float size; int rows; } mix[] = {{60000.0f, BIG_N}, {70000.0f, BIG_N}, {70000.0f, 1}, {1e10f, 20}, {1e18f, 1}, {1e18f, BIG_N}, {1e-20f, BIG_N}};
    static float v[BIG_N * DIM];
    static uint64_t ids[BIG_N];
    static GV_TypedMetadata meta[BIG_N];
    static GV_ColdDoc docs[BIG_N];
    int built = 1, right = 1, refused = 1;
    for (size_t t = 0; t < 3 * sizeof(mix) / sizeof(*mix); t++) {
        char root[512];
        gv_test_mkdtemp(root, sizeof(root), "coldb");
        GV_ObjectStore *os = object_store_open_fs(root);
        GV_ColdConfig cfg = {.tmp_dir = root, .rows_per_list = 40, .build_threads = 2};
        GV_DistanceType by = metric[t % 3];
        cold_index_create(os, "b", DIM, by);
        GV_ColdIndex *ci = cold_index_open(os, "b", &cfg, NULL);
        for (int i = 0; i < BIG_N; i++) {
            ids[i] = (uint64_t)i;
            meta[i] = (GV_TypedMetadata){.key = "t", .value = typed_int(i % 10)};
            docs[i].attributes = &meta[i];
            for (int j = 0; j < DIM; j++) v[i * DIM + j] = (i < mix[t / 3].rows ? mix[t / 3].size : 1.0f) * ((float)((i * 31 + j * j * 7 + i / 23 * j) % 97) / 97.0f + 0.01f);
        }
        int did = cold_index_append_docs(ci, ids, v, docs, BIG_N) == 0 && cold_index_compact(ci, 0) == 0;
        int found = big_right(ci, by, v, NULL, 1) && big_right(ci, by, v, "t == %d", 10);
        float farthest[DIM] = {1e19f};
        GV_ColdHit h;
        refused &= cold_index_append(ci, ids, farthest, 1) == GV_COLD_ERROR && cold_index_search(ci, farthest, 1, &h, NULL) == GV_COLD_ERROR;
        did &= cold_index_append_docs(ci, ids, v, docs, 1) == 0 && cold_index_compact(ci, 1) == 0 && cold_index_gc(ci, 0) > 0;
        cold_index_close(ci);
        ci = cold_index_open(os, "b", &cfg, NULL);
        found &= big_right(ci, by, v, NULL, 1) && big_right(ci, by, v, "t == %d", 10);
        if (!did || !found) printf("  metric %d, %d rows of size %g: written %d found %d\n", (int)by, mix[t / 3].rows, (double)mix[t / 3].size, did, found);
        built &= did;
        right &= found;
        cold_index_close(ci);
        object_store_destroy(os);
        gv_test_rmrf(root);
    }
    ASSERT(built, "rows of any size are compacted");
    ASSERT(right, "and found, near and by filter");
    ASSERT(refused, "rows and queries whose squares overflow are refused");
    ColdCodec c = {0};
    ColdOut out = {0};
    float bad[DIM] = {INFINITY}, center[DIM] = {0};
    gv_cold_codec_init(&c, DIM);
    ColdList l = {.codes = {0, 0, (uint32_t)gv_cold_codes_size(1, c.bits)}, .rows = 1, .vec_part = COLD_PART_VECTORS};
    ASSERT(gv_cold_group_encode(&c, &out, &l, bad, center, 1) == 0 && !gv_cold_group_decode(out.buf, out.len, DIM, c.bits, 3),
           "a group that cannot be read is told apart before it is published");
    gv_free(out.buf);
    float *r = calloc(2 * c.bits, sizeof(*r)), add, scale[2];
    uint8_t *code = calloc(2, c.bits / 2);
    for (size_t big = 0; big < 2; big++) {
        for (size_t i = 0; i < c.bits; i++) r[i] = ldexpf(i % 9 ? (float)(i % 5) - 2.0f : 6.0f, big ? 56 : 0);
        gv_cold_encode_wide(&c, r, r + c.bits, code + big * (c.bits / 2), &add, &scale[big]);
    }
    ASSERT(memcmp(code, code + c.bits / 2, c.bits / 2) == 0 && scale[1] == ldexpf(scale[0], 56), "long rows are coded as closely as short ones");
    free(r);
    free(code);
    gv_cold_codec_free(&c);
}

typedef struct {
    GV_ColdIndex *ci;
    ColdFetch f;
    int rc;
} Fetcher;

static void *fetch_main(void *arg) {
    Fetcher *f = arg;
    GV_ColdStats st = {0};
    f->rc = gv_cold_fetch_all(f->ci, &f->f, 1, &st);
    return NULL;
}

static void test_shared_damage(void) {
    char root[512];
    gv_test_mkdtemp(root, sizeof(root), "coldh");
    Probe p;
    GV_ObjectStore *os = probe_open(&p, root);
    cold_index_create(os, "s", DIM, GV_DISTANCE_EUCLIDEAN);
    GV_ColdIndex *ci = cold_index_open(os, "s", &(GV_ColdConfig){.tmp_dir = root}, NULL);
    ASSERT(build(ci, 0, 300) == 0, "build");
    ColdSnap *s = gv_cold_snap_acquire(ci);
    const ColdSeg *seg = s->segs[0].seg;
    uint8_t want[64], got[2][64];
    ColdFetch f = {.id = seg->id, .part = COLD_PART_VECTORS, .len = 64, .buf = want};
    GV_ColdStats st = {0};
    int ok = gv_cold_fetch_all(ci, &f, 1, &st) == 0;
    f.done = 0;
    Fetcher lead = {.ci = ci, .f = f}, other = lead;
    lead.f.buf = got[0];
    other.f.buf = got[1];
    other.f.check = CHECK_GIVEN;
    other.f.crc = gv_cold_crc(want, 64);
    pthread_t t[2];
    atomic_store(&p.hold, 1);
    pthread_create(&t[0], NULL, fetch_main, &lead);
    while (atomic_load(&p.hold) != 2) gv_http_sleep_ms(1);
    pthread_create(&t[1], NULL, fetch_main, &other);
    for (int joined = 0; !joined; gv_http_sleep_ms(1)) {
        pthread_mutex_lock(&ci->fetch_mu);
        for (size_t i = 0; i < ci->flights.cap; i++) {
            if (ci->flights.slots[i].val != GV_ID_MAP_NONE) joined |= gv_cold_flight_refs((const ColdFlight *)(uintptr_t)ci->flights.slots[i].val) == 2;
        }
        pthread_mutex_unlock(&ci->fetch_mu);
    }
    atomic_store(&p.hold, 0);
    for (int i = 0; i < 2; i++) pthread_join(t[i], NULL);
    ASSERT(ok && lead.rc == 0 && memcmp(got[0], want, 64) != 0, "the first reader got damaged bytes and leaves checking to later");
    ASSERT(other.rc == 0 && memcmp(got[1], want, 64) == 0, "the one that shared them and asked for a check read them again");
    gv_cold_snap_release(s);
    cold_index_close(ci);
    probe_close(&p, os);
    gv_test_rmrf(root);
}

static void test_disagreeing(void) {
    for (int mode = 0; mode < 2; mode++) {
        char root[512];
        gv_test_mkdtemp(root, sizeof(root), "coldx");
        GV_ObjectStore *os = object_store_open_fs(root);
        cold_index_create(os, "x", DIM, GV_DISTANCE_EUCLIDEAN);
        GV_ColdConfig cfg = {.tmp_dir = root, .rows_per_list = mode ? 100 : 40, .filter_copies = GV_COLD_NO_COPIES};
        GV_ColdIndex *ci = cold_index_open(os, "x", &cfg, NULL);
        int ok = build(ci, 0, 3000) == 0;
        if (!mode) {
            float *plain = malloc(3000 * DIM * sizeof(float));
            uint64_t *ids = malloc(3000 * sizeof(*ids));
            for (uint64_t i = 0; i < 3000; i++) row_vec(ids[i] = i, 0, plain + i * DIM);
            cold_index_close(ci);
            cold_index_create(os, "y", DIM, GV_DISTANCE_EUCLIDEAN);
            ci = cold_index_open(os, "y", &cfg, NULL);
            ok &= cold_index_append(ci, ids, plain, 3000) == 0 && cold_index_compact(ci, 0) == 0;
            free(plain);
            free(ids);
        }
        const char *at = mode ? "x" : "y";
        ColdSnap *s = gv_cold_snap_acquire(ci);
        const ColdSeg *seg = s->segs[0].seg;
        char *key = gv_cold_part_key(at, seg->id, 0);
        const char *name = mode ? key : "y/manifest";
        void *data;
        size_t len, one = gv_cold_codes_size(1, ci->codec.bits);
        uint32_t most = 0;
        ok &= object_store_get(os, key, &data, &len) == 0;
        for (uint32_t g = 0; g < seg->root.ngroups; g++) {
            uint32_t n = gv_get_u32((uint8_t *)data + seg->root.groups[g].off);
            if (n > most) most = n;
        }
        ok &= most < seg->root.nlist;
        gv_free(data);
        ok &= object_store_get(os, name, &data, &len) == 0;
        uint8_t *b = calloc(1, len + one);
        memcpy(b, data, len);
        gv_free(data);
        if (!mode) {
            for (size_t i = 0; i + seg->root_len <= len; i++) {
                if (memcmp(b + i, seg->root_bytes, seg->root_len) != 0) continue;
                gv_put_u32(b + i + 8, most);
                break;
            }
            gv_put_u32(b + len - 4, gv_cold_crc(b, len - 4));
        } else {
            gv_put_u32(b + len + one - 4, gv_cold_crc(b + len, one - 4));
            for (uint32_t g = 0; g < seg->root.ngroups; g++) {
                ColdAddr a = seg->root.groups[g];
                uint8_t *l = b + a.off + 4;
                for (uint32_t n = gv_get_u32(b + a.off); n-- > 0; l += COLD_LIST_BYTES) {
                    gv_put_u32(l, 0);
                    gv_put_u32(l + 4, (uint32_t)len);
                    gv_put_u32(l + 8, (uint32_t)one);
                    gv_put_u32(l + 12, 1);
                }
                gv_put_u32(b + a.off + a.len - 4, gv_cold_crc(b + a.off, a.len - 4));
            }
            len += one;
        }
        ok &= object_store_put(os, name, b, len) == 0;
        free(b);
        gv_free(key);
        gv_cold_snap_release(s);
        cold_index_close(ci);
        ci = cold_index_open(os, at, &cfg, NULL);
        int refused = 0;
        for (int i = 0; ci && i < 100; i++) {
            char expr[32];
            float q[DIM];
            GV_ColdMatch h[K];
            row_vec((uint64_t)i * 29, 0, q);
            snprintf(expr, sizeof(expr), mode ? "percent == \"p%d\"" : "NOT none == %d", i);
            refused += cold_index_query(ci, &(GV_ColdQuery){.vector = q, .filter = expr, .k = K, .nprobe = mode ? 1 : 1000}, h, NULL) == GV_COLD_ERROR;
        }
        printf("  %d refused\n", refused);
        ASSERT(ok && refused == 100, mode ? "groups with other rows than the directory are refused" : "more lists than the root counts are refused");
        cold_index_close(ci);
        object_store_destroy(os);
        gv_test_rmrf(root);
    }
}

static void test_widening(void) {
    char root[512];
    gv_test_mkdtemp(root, sizeof(root), "coldw");
    GV_ObjectStore *os = object_store_open_fs(root);
    cold_index_create(os, "w", DIM, GV_DISTANCE_EUCLIDEAN);
    GV_ColdIndex *ci = cold_index_open(os, "w", &(GV_ColdConfig){.tmp_dir = root, .rows_per_list = 40, .filter_copies = GV_COLD_NO_COPIES}, NULL);
    static uint64_t gone[20000];
    size_t n = 0;
    for (uint64_t i = 0; i < 19990; i++) if (i % 2) gone[n++] = i;
    ASSERT(build(ci, 0, 20000) == 0 && cold_index_delete(ci, gone, n) == 0, "build and delete most odd rows");
    ci->code_bytes = 8192;
    GV_ColdMatch h[K];
    GV_ColdStats st;
    float q[DIM];
    row_vec(1, 0, q);
    int got = cold_index_query(ci, &(GV_ColdQuery){.vector = q, .filter = "odd == true", .k = K}, h, &st);
    printf("  %d found in %u round trips\n", got, st.round_trips);
    ASSERT(got == 5 && st.round_trips > GV_COLD_TRIPS_FILTER && st.round_trips <= st.round_trip_limit, "the search widens until it has read every match");
    cold_index_close(ci);
    object_store_destroy(os);
    gv_test_rmrf(root);
}

static void close_index(void *arg) { cold_index_close(arg); }

static void rival_put(void *arg) {
    uint64_t id = 900;
    float v[DIM] = {1.0f};
    (void)cold_index_append(arg, &id, v, 1);
}

static void test_leases(void) {
    char root[512];
    gv_test_mkdtemp(root, sizeof(root), "coldl");
    Probe p;
    GV_ObjectStore *os = probe_open(&p, root);
    cold_index_create(os, "l", DIM, GV_DISTANCE_EUCLIDEAN);
    GV_ColdIndex *ci = cold_index_open(os, "l", &(GV_ColdConfig){.tmp_dir = root}, NULL);
    p.before_arg = cold_index_open(os, "l", &(GV_ColdConfig){.lease_sec = 100}, NULL);
    p.before_lease = close_index;
    ASSERT(cold_index_gc(ci, 0) == 0 && !p.before_lease, "a lease that ends while garbage is collected is no failure");
    int64_t now = (int64_t)time(NULL);
    ColdLease l = {0};
    int ok = gv_cold_lease_build(ci, &l, 1) == 0;
    l.expires = now + 1500;
    atomic_store(&p.fail_leases, 1);
    ASSERT(ok && gv_cold_lease_build(ci, &l, 1) == 0 && atomic_load(&p.fail_leases) == 0, "a failed renewal does not end a lease that still holds");
    l.expires = now + 60;
    atomic_store(&p.fail_leases, 1);
    ASSERT(gv_cold_lease_build(ci, &l, 1) != 0, "it does once little time is left");
    gv_cold_lease_end(ci, &l);
    GV_ColdIndex *held = cold_index_open(os, "l", &(GV_ColdConfig){.tmp_dir = root, .lease_sec = 100}, NULL);
    held->lease.expires = now + 2;
    atomic_store(&p.fail_leases, 1000);
    p.before_arg = ci;
    p.before_put_if = rival_put;
    uint64_t id = 5;
    float v[DIM] = {2.0f};
    GV_ColdHit h[K];
    ASSERT(cold_index_append(held, &id, v, 1) == 0 && cold_index_search(held, v, K, h, NULL) == 2, "a conflict is retried whatever becomes of the lease");
    atomic_store(&p.fail_leases, 0);
    cold_index_close(held);
    ASSERT(cold_index_compact(ci, 1) == 0 && cold_index_gc(ci, UINT64_MAX) == 0 && cold_index_gc(ci, (uint64_t)INT64_MAX + 2) == 0,
           "no object is older than the longest age");
    ASSERT(cold_index_gc(ci, 0) == 2, "the two logs go at age 0");
    cold_index_close(ci);
    probe_close(&p, os);
    gv_test_rmrf(root);
}

int main(void) {
    test_large();
    test_shared_damage();
    test_disagreeing();
    test_widening();
    test_leases();
    test_budget();
    test_sharing();
    test_segments();
    test_readers();
    test_every_step();
    printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures != 0;
}
