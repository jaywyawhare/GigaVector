/**
 * @file test_collections.c
 * @brief Collections: isolation, open limit, crash-safe drop, hostile names, and their REST routes.
 */
#include <pthread.h>
#include <sys/stat.h>

#include "admin/collections.h"
#include "api/api_policy.h"
#include "api/rest_internal.h"
#include "api/txn_registry.h"
#include "core/compat.h"
#include "storage/db_internal.h"
#include "storage/wal.h"
#include "../api/rest_step.h"
#include "../test_tmp.h"

static char g_dir[512];
static GV_ServerConfig g_cfg;

static int attach_text(GV_Database *db, const GV_CollectionSpec *s, void *ctx) {
    (void)ctx;
    return s->text_field[0] ? rest_text_enable(db, s->text_field) : 0;
}

static GV_Collections *reopen(size_t max_open) {
    GV_CollectionsConfig cfg = {max_open, attach_text, NULL};
    GV_Collections *c = collections_create(g_dir, &cfg);
    CHECK(c != NULL);
    return c;
}

/** @brief An empty directory of this test with a registry over it. */
static GV_Collections *fresh(size_t max_open) {
    CHECK(gv_test_make_temp_path(g_dir, sizeof(g_dir), "gv_coll", "") == 0);
    rmdir(g_dir);
    return reopen(max_open);
}

static GV_CollectionStatus make(GV_Collections *c, const char *name) {
    GV_CollectionSpec s;
    memset(&s, 0, sizeof(s));
    snprintf(s.name, sizeof(s.name), "%s", name);
    s.dimension = 2;
    s.index_type = GV_INDEX_TYPE_FLAT;
    return collections_make(c, &s);
}

static GV_CollectionStatus make_dim(GV_Collections *c, const char *name, size_t dim) {
    GV_CollectionSpec s;
    memset(&s, 0, sizeof(s));
    snprintf(s.name, sizeof(s.name), "%s", name);
    s.dimension = dim;
    s.index_type = GV_INDEX_TYPE_FLAT;
    return collections_make(c, &s);
}

static int file_there(const char *name) {
    char path[700];
    struct stat st;
    snprintf(path, sizeof(path), "%s/%s", g_dir, name);
    return stat(path, &st) == 0;
}

static void drop_all(GV_Collections *c) {
    char **names;
    size_t n;
    CHECK(collections_list(c, &names, &n) == 0);
    for (size_t i = 0; i < n; i++) {
        CHECK(collections_drop(c, names[i]) == GV_COLLECTION_OK);
        gv_free(names[i]);
    }
    gv_free(names);
    collections_destroy(c);
    CHECK(rmdir(g_dir) == 0);
}

static void test_names(void) {
    static const char *const bad[] = {"", "..", "a/b", "../a", "a.b", "a b", "con", "NUL", "Com1", "lpt9", "a\\b", "\xc3\xa9",
        "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"};
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) CHECK(!collection_name_valid(bad[i]));
    CHECK(!collection_name_valid(NULL));
    CHECK(collection_name_valid("a_B-9") && collection_name_valid("common") && collection_name_valid("com10"));
}

static void test_open_limit(void) {
    GV_Collections *c = fresh(2);
    const float v[2] = {1, 2};
    char name[16];
    for (int i = 0; i < 6; i++) {
        snprintf(name, sizeof(name), "c%d", i);
        CHECK(make(c, name) == GV_COLLECTION_OK);
        CHECK(collections_open_count(c) <= 2);
        GV_Collection *col;
        CHECK(collections_acquire(c, name, &col) == GV_COLLECTION_OK);
        for (int j = 0; j <= i; j++) CHECK(db_add_vector(collection_db(col), v, 2) == 0);
        collection_release(col);
    }
    for (int i = 0; i < 6; i++) {
        GV_Collection *col;
        snprintf(name, sizeof(name), "c%d", i);
        CHECK(collections_acquire(c, name, &col) == GV_COLLECTION_OK);
        CHECK(database_live_count(collection_db(col)) == (size_t)i + 1);
        collection_release(col);
        CHECK(collections_open_count(c) <= 2);
    }
    GV_Collection *a, *b, *d;
    CHECK(collections_acquire(c, "c0", &a) == GV_COLLECTION_OK);
    CHECK(collections_acquire(c, "c1", &b) == GV_COLLECTION_OK);
    CHECK(collections_acquire(c, "c2", &d) == GV_COLLECTION_BUSY);
    CHECK(make(c, "new") == GV_COLLECTION_BUSY);
    CHECK(collections_acquire(c, "zz", &d) == GV_COLLECTION_NOT_FOUND);
    CHECK(collections_acquire(c, "c0", &d) == GV_COLLECTION_OK);
    collection_release(d);
    collection_release(a);
    CHECK(collections_acquire(c, "c2", &d) == GV_COLLECTION_OK);
    collection_release(d);
    collection_release(b);
    drop_all(c);
}

static void test_drop_while_used(void) {
    GV_Collections *c = fresh(4);
    const float v[2] = {1, 2};
    GV_Collection *col, *again;
    CHECK(make(c, "a") == GV_COLLECTION_OK);
    CHECK(make(c, "a") == GV_COLLECTION_EXISTS);
    CHECK(collections_acquire(c, "a", &col) == GV_COLLECTION_OK);
    CHECK(collections_drop(c, "a") == GV_COLLECTION_OK);
    CHECK(collections_drop(c, "a") == GV_COLLECTION_NOT_FOUND);
    CHECK(collections_acquire(c, "a", &again) == GV_COLLECTION_NOT_FOUND);
    CHECK(make(c, "a") == GV_COLLECTION_BUSY);
    CHECK(db_add_vector(collection_db(col), v, 2) == 0);
    collection_release(col);
    CHECK(!file_there("a.gvdb") && !file_there("a.gvdb.wal") && !file_there("a.dropped") && !file_there("a.manifest.json"));
    CHECK(make(c, "a") == GV_COLLECTION_OK);
    CHECK(collections_acquire(c, "a", &col) == GV_COLLECTION_OK);
    CHECK(database_live_count(collection_db(col)) == 0);
    collection_release(col);
    drop_all(c);
}

static void test_crash_during_drop(void) {
    GV_Collections *c = fresh(4);
    char from[700], to[700];
    const float v[2] = {1, 2};
    GV_Collection *col;
    CHECK(make(c, "a") == GV_COLLECTION_OK && make(c, "ab") == GV_COLLECTION_OK);
    CHECK(collections_acquire(c, "a", &col) == GV_COLLECTION_OK);
    CHECK(db_add_vector(collection_db(col), v, 2) == 0);
    collection_release(col);
    collections_destroy(c);
    snprintf(from, sizeof(from), "%s/a.manifest.json", g_dir);
    snprintf(to, sizeof(to), "%s/a.dropped", g_dir);
    CHECK(rename(from, to) == 0);
    c = reopen(4);
    CHECK(!file_there("a.gvdb.wal") && !file_there("a.dropped") && file_there("ab.manifest.json"));
    CHECK(collections_acquire(c, "ab", &col) == GV_COLLECTION_OK);
    collection_release(col);
    CHECK(collections_acquire(c, "a", &col) == GV_COLLECTION_NOT_FOUND);
    drop_all(c);
}

/** @brief Write @p text as <dir>/<name>. */
static void plant(const char *name, const char *text) {
    char path[700];
    snprintf(path, sizeof(path), "%s/%s", g_dir, name);
    FILE *f = fopen(path, "wb");
    CHECK(f != NULL);
    if (!f) return;
    fputs(text, f);
    fclose(f);
}

static void test_bad_files(void) {
    GV_Collections *c = fresh(4);
    GV_Collection *col;
    plant("bad.manifest.json", "{\"name\":\"bad\",\"dimension\":-4}");
    plant("junk.manifest.json", "not json");
    plant("alias.manifest.json", "{\"name\":\"Alias\",\"dimension\":2}");
    plant("orphan.gvdb", "data without a manifest");
    CHECK(collections_acquire(c, "bad", &col) == GV_COLLECTION_ERROR);
    CHECK(collections_acquire(c, "junk", &col) == GV_COLLECTION_ERROR);
    CHECK(collections_acquire(c, "alias", &col) == GV_COLLECTION_NOT_FOUND);
    CHECK(make(c, "orphan") == GV_COLLECTION_EXISTS);
    CHECK(file_there("orphan.gvdb"));
    CHECK(collections_drop(c, "bad") == GV_COLLECTION_OK);
    CHECK(collections_drop(c, "junk") == GV_COLLECTION_OK);
    char path[700];
    snprintf(path, sizeof(path), "%s/orphan.gvdb", g_dir);
    CHECK(remove(path) == 0);
    snprintf(path, sizeof(path), "%s/alias.manifest.json", g_dir);
    CHECK(remove(path) == 0);
#ifndef _WIN32
    char outside[700], link[700];
    snprintf(outside, sizeof(outside), "%s.keep", g_dir);
    FILE *f = fopen(outside, "wb");
    if (f) fclose(f);
    CHECK(make(c, "l") == GV_COLLECTION_OK);
    snprintf(link, sizeof(link), "%s/l.gvdb.extra", g_dir);
    CHECK(symlink(outside, link) == 0);
    CHECK(collections_drop(c, "l") == GV_COLLECTION_OK);
    CHECK(!file_there("l.gvdb.extra"));
    CHECK(remove(outside) == 0);
#endif
    drop_all(c);
}

typedef struct {
    GV_Collections *c;
    int seed;
} Worker;

static void *churn(void *arg) {
    Worker *w = (Worker *)arg;
    const float v[2] = {1, 2};
    char name[16];
    for (int i = 0; i < 120; i++) {
        int n = (w->seed * 7 + i * 3) % 6;
        snprintf(name, sizeof(name), "n%d", n);
        GV_Collection *col = NULL;
        GV_CollectionStatus rc = i % 10 == 9 ? collections_drop(w->c, name) : collections_acquire(w->c, name, &col);
        if (col) {
            if (strcmp(collection_spec(col)->name, name) != 0 || db_add_vector(collection_db(col), v, 2) != 0) {
                fprintf(stderr, "write to %s failed\n", name);
                __atomic_add_fetch(&g_failed, 1, __ATOMIC_RELAXED);
            }
            collection_release(col);
        } else if (rc == GV_COLLECTION_NOT_FOUND) {
            rc = make(w->c, name);
        }
        if (rc == GV_COLLECTION_ERROR) fprintf(stderr, "step %d of %s failed\n", i, name);
        if (rc == GV_COLLECTION_ERROR) __atomic_add_fetch(&g_failed, 1, __ATOMIC_RELAXED);
    }
    return NULL;
}

static void test_concurrent_churn(void) {
    GV_Collections *c = fresh(3);
    pthread_t t[6];
    Worker w[6];
    for (int i = 0; i < 6; i++) {
        w[i] = (Worker){c, i};
        CHECK(pthread_create(&t[i], NULL, churn, &w[i]) == 0);
    }
    for (int i = 0; i < 6; i++) pthread_join(t[i], NULL);
    drop_all(c);
}

static void test_routes(void) {
    server_config_init(&g_cfg);
    GV_HandlerContext x;
    memset(&x, 0, sizeof(x));
    x.config = &g_cfg;
    x.db = db_open(NULL, 2, GV_INDEX_TYPE_FLAT);
    STEP(&x, "GET /collections", NULL, 404, "collections_disabled");
    STEP(&x, "GET /collections/a/vectors", NULL, 404, NULL);
    x.collections = fresh(2);
    x.txn_registry = txn_registry_create();
    STEP(&x, "GET /collections", NULL, 200, "\"count\":0");
    STEP(&x, "PUT /collections/a", "{\"dimension\":3,\"index\":\"flat\",\"text_field\":\"t\"}", 201, "\"dimension\":3");
    STEP(&x, "PUT /collections/a", "{\"dimension\":3}", 409, "collection_exists");
    STEP(&x, "PUT /collections/b", "{\"dimension\":2,\"max_vectors\":2}", 201, "\"index\":\"hnsw\"");
    STEP(&x, "PUT /collections/c", "{}", 400, NULL);
    STEP(&x, "PUT /collections/c", "{\"dimension\":1e9}", 400, NULL);
    STEP(&x, "PUT /collections/c", "{\"dimension\":2,\"index\":\"nope\"}", 400, NULL);
    STEP(&x, "PUT /collections/c", "{\"dimension\":8,\"index\":\"ivfpq\",\"text_field\":\"t\"}", 400, NULL);
    STEP(&x, "PUT /collections/..", "{\"dimension\":2}", 400, "invalid_name");
    STEP(&x, "PUT /collections/a.b", "{\"dimension\":2}", 400, "invalid_name");
    STEP(&x, "PUT /collections/../x", "{\"dimension\":2}", 404, NULL);
    STEP(&x, "POST /collections/a/vectors", "{\"id\":\"i\",\"data\":[1,2,3],\"metadata\":{\"t\":\"red fox\"}}", 201, NULL);
    STEP(&x, "POST /collections/b/vectors", "{\"id\":\"i\",\"data\":[1,2]}", 201, NULL);
    STEP(&x, "GET /collections/a/vectors/id/i", NULL, 200, "[1,2,3]");
    STEP(&x, "GET /collections/b/vectors/id/i", NULL, 200, "[1,2]");
    STEP(&x, "GET /vectors/id/i", NULL, 404, NULL);
    STEP(&x, "POST /collections/a/search/text", "{\"query\":\"fox\"}", 200, "\"id\":\"i\"");
    STEP(&x, "POST /collections/b/search/text", "{\"query\":\"fox\"}", 400, "text_search_disabled");
    STEP(&x, "POST /collections/nope/vectors", "{\"data\":[1,2]}", 404, "unknown_collection");
    STEP(&x, "POST /collections/nope/search", "{\"query\":[1,2]}", 404, "unknown_collection");
    STEP(&x, "GET /collections/nope", NULL, 404, "unknown_collection");
    STEP(&x, "DELETE /collections/nope", NULL, 404, "unknown_collection");
    CHECK(database_count(x.db) == 0);
    STEP(&x, "GET /collections/a", NULL, 200, "\"vector_count\":1");
    STEP(&x, "GET /collections", NULL, 200, "\"count\":2");
    STEP(&x, "POST /collections/a/save", "{}", 404, NULL);
    STEP(&x, "GET /collections/a/graph/stats", NULL, 404, NULL);
    STEP(&x, "GET /collections/a/collections/b", NULL, 404, NULL);
    STEP(&x, "POST /collections/a/compact", NULL, 200, NULL);
    STEP(&x, "POST /collections/b/vectors", "{\"id\":\"j\",\"data\":[1,2]}", 201, NULL);
    STEP(&x, "POST /collections/b/vectors", "{\"id\":\"k\",\"data\":[1,2]}", 500, NULL);

    GV_HttpResponse *r = rest_send(&x, "POST /collections/a/txn/begin", NULL);
    CHECK(r && r->status == 200);
    GV_JsonValue *j = gv_json_parse(r->body, NULL);
    char body[200];
    snprintf(body, sizeof(body), "{\"txn_id\":\"%s\",\"data\":[7,7,7]}", gv_json_get_string_path(j, "txn_id"));
    gv_json_free(j);
    rest_response_free(r);
    STEP(&x, "POST /txn/commit", body, 404, "unknown_txn");
    STEP(&x, "POST /collections/b/txn/rollback", body, 404, "unknown_txn");
    STEP(&x, "POST /collections/a/txn/vectors", body, 200, NULL);
    STEP(&x, "POST /collections/a/txn/commit", body, 200, NULL);
    STEP(&x, "GET /collections/a", NULL, 200, "\"vector_count\":2");
    STEP(&x, "POST /collections/a/txn/begin", NULL, 200, NULL);
    STEP(&x, "DELETE /collections/a", NULL, 200, NULL);
    STEP(&x, "GET /collections/a", NULL, 404, NULL);
    txn_registry_destroy(x.txn_registry);
    CHECK(!file_there("a.gvdb.wal"));
    drop_all(x.collections);
    db_close(x.db);
}

/** @brief With the logs in a directory of their own, a drop also removes the ones a checkpoint sealed. */
static void test_drop_sealed_log(void) {
    char logs[600], path[700], sealed[900];
    snprintf(logs, sizeof(logs), "%s_logs", g_dir);
    CHECK(gv_test_mkdir(logs) == 0 && gv_test_setenv("GV_WAL_DIR", logs) == 0);
    GV_Collections *c = fresh(4);
    CHECK(make(c, "a") == GV_COLLECTION_OK);
    snprintf(path, sizeof(path), "%s/a.gvdb", g_dir);
    char *wal = db_build_wal_path(path);
    CHECK(wal != NULL && strncmp(wal, logs, strlen(logs)) == 0 && wal_segment_path(wal, 0, sealed, sizeof(sealed)) == 0);
    FILE *f = fopen(sealed, "wb");
    CHECK(f != NULL && fclose(f) == 0);
    drop_all(c);
    struct stat st;
    CHECK(stat(sealed, &st) != 0 && stat(wal, &st) != 0);
    gv_free(wal);
    gv_test_unsetenv("GV_WAL_DIR");
    CHECK(gv_test_rmrf(logs) == 0);
}

/** @brief Drop/recreate churn must not leave describe spinning on a missing name. */
static void test_spec_cache_drop_churn(void) {
    GV_Collections *c = fresh(64);
    GV_CollectionSpec spec;
    char name[32];
    for (int r = 0; r < 8; r++) {
        for (int i = 0; i < 24; i++) {
            snprintf(name, sizeof(name), "r%dc%d", r, i);
            CHECK(make(c, name) == GV_COLLECTION_OK);
            CHECK(collections_describe(c, name, &spec) == GV_COLLECTION_OK);
            CHECK(strcmp(spec.name, name) == 0);
        }
        for (int i = 0; i < 24; i++) {
            snprintf(name, sizeof(name), "r%dc%d", r, i);
            CHECK(collections_drop(c, name) == GV_COLLECTION_OK);
            CHECK(collections_describe(c, name, &spec) == GV_COLLECTION_NOT_FOUND);
        }
        CHECK(collections_describe(c, "definitely-missing", &spec) == GV_COLLECTION_NOT_FOUND);
    }
    CHECK(make(c, "keep") == GV_COLLECTION_OK);
    CHECK(collections_describe(c, "keep", &spec) == GV_COLLECTION_OK);
    CHECK(collections_drop(c, "keep") == GV_COLLECTION_OK);
    CHECK(collections_describe(c, "keep", &spec) == GV_COLLECTION_NOT_FOUND);
    CHECK(make(c, "keep") == GV_COLLECTION_OK);
    CHECK(collections_describe(c, "keep", &spec) == GV_COLLECTION_OK);
    CHECK(strcmp(spec.name, "keep") == 0 && spec.dimension == 2);
    drop_all(c);
}

typedef struct {
    GV_Collections *c;
    int stop;
    int stale;
} SpecRace;

static int race_manifest_dim(size_t *dim) {
    char path[700], buf[4096];
    snprintf(path, sizeof(path), "%s/race.manifest.json", g_dir);
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    buf[n] = '\0';
    const char *p = strstr(buf, "\"dimension\"");
    if (!p) return -1;
    p = strchr(p, ':');
    if (!p) return -1;
    *dim = (size_t)strtoul(p + 1, NULL, 10);
    return *dim ? 0 : -1;
}

static void *spec_race_describe(void *arg) {
    SpecRace *r = (SpecRace *)arg;
    GV_CollectionSpec a, b;
    while (!__atomic_load_n(&r->stop, __ATOMIC_RELAXED)) {
        size_t before = 0, after = 0;
        int have_before = race_manifest_dim(&before) == 0;
        GV_CollectionStatus ra = collections_describe(r->c, "race", &a);
        GV_CollectionStatus rb = collections_describe(r->c, "race", &b);
        int have_after = race_manifest_dim(&after) == 0;
        if (have_before && have_after && before == after && ra == GV_COLLECTION_OK && rb == GV_COLLECTION_OK &&
            a.dimension == b.dimension && a.dimension != after) {
            __atomic_add_fetch(&r->stale, 1, __ATOMIC_RELAXED);
        }
    }
    return NULL;
}

/** @brief Concurrent drop/recreate must not leave describe returning a stale cached spec. */
static void test_spec_cache_stale_race(void) {
    GV_CollectionSpec spec;
    GV_Collections *c = fresh(1);
    CHECK(make_dim(c, "race", 4) == GV_COLLECTION_OK);
    CHECK(collections_describe(c, "race", &spec) == GV_COLLECTION_OK && spec.dimension == 4);
    CHECK(collections_drop(c, "race") == GV_COLLECTION_OK);
    CHECK(make_dim(c, "race", 8) == GV_COLLECTION_OK);
    CHECK(collections_describe(c, "race", &spec) == GV_COLLECTION_OK && spec.dimension == 8);
    CHECK(collections_drop(c, "race") == GV_COLLECTION_OK);
    drop_all(c);

    for (int round = 0; round < 3; round++) {
        c = fresh(1);
        CHECK(make_dim(c, "race", 4) == GV_COLLECTION_OK);
        CHECK(make_dim(c, "pad", 4) == GV_COLLECTION_OK);
        collections_destroy(c);
        c = reopen(1);
        SpecRace race = {c, 0, 0};
        pthread_t th[8];
        for (int i = 0; i < 8; i++) CHECK(pthread_create(&th[i], NULL, spec_race_describe, &race) == 0);
        for (int i = 0; i < 2000; i++) {
            CHECK(collections_drop(c, "race") == GV_COLLECTION_OK);
            CHECK(make_dim(c, "race", (i % 2) ? 8 : 4) == GV_COLLECTION_OK);
        }
        CHECK(collections_drop(c, "race") == GV_COLLECTION_OK);
        CHECK(make_dim(c, "race", 8) == GV_COLLECTION_OK);
        GV_Collection *pad = NULL;
        CHECK(collections_acquire(c, "pad", &pad) == GV_COLLECTION_OK);
        CHECK(collections_describe(c, "race", &spec) == GV_COLLECTION_OK && spec.dimension == 8);
        __atomic_store_n(&race.stop, 1, __ATOMIC_RELAXED);
        for (int i = 0; i < 8; i++) pthread_join(th[i], NULL);
        CHECK(collections_describe(c, "race", &spec) == GV_COLLECTION_OK && spec.dimension == 8);
        CHECK(__atomic_load_n(&race.stale, __ATOMIC_RELAXED) == 0);
        collection_release(pad);
        collections_destroy(c);
        c = reopen(1);
        CHECK(collections_describe(c, "race", &spec) == GV_COLLECTION_OK && spec.dimension == 8);
        drop_all(c);
    }
}

static int g_fail_attach;

static int attach_maybe_fail(GV_Database *db, const GV_CollectionSpec *s, void *ctx) {
    if (__atomic_load_n(&g_fail_attach, __ATOMIC_RELAXED)) {
        usleep(1000);
        return -1;
    }
    return attach_text(db, s, ctx);
}

typedef struct {
    GV_Collections *c;
    int stop;
} GhostDescribe;

static void *ghost_describe(void *arg) {
    GhostDescribe *g = (GhostDescribe *)arg;
    GV_CollectionSpec spec;
    while (!__atomic_load_n(&g->stop, __ATOMIC_RELAXED)) (void)collections_describe(g->c, "ghost", &spec);
    return NULL;
}

/** @brief A failed create must not leave describe returning a cached spec. */
static void test_spec_cache_failed_create(void) {
    CHECK(gv_test_make_temp_path(g_dir, sizeof(g_dir), "gv_coll", "") == 0);
    rmdir(g_dir);
    GV_CollectionsConfig cfg = {4, attach_maybe_fail, NULL};
    GV_Collections *c = collections_create(g_dir, &cfg);
    CHECK(c != NULL);
    GV_CollectionSpec spec;
    GV_Collection *col = NULL;
    char **names = NULL;
    size_t n = 0;

    __atomic_store_n(&g_fail_attach, 1, __ATOMIC_RELAXED);
    CHECK(make_dim(c, "ghost", 4) == GV_COLLECTION_ERROR);
    CHECK(collections_describe(c, "ghost", &spec) == GV_COLLECTION_NOT_FOUND);
    CHECK(collections_acquire(c, "ghost", &col) == GV_COLLECTION_NOT_FOUND);
    CHECK(collections_list(c, &names, &n) == 0 && n == 0);
    gv_free(names);

    for (int round = 0; round < 10; round++) {
        GhostDescribe race = {c, 0};
        pthread_t th[4];
        for (int i = 0; i < 4; i++) CHECK(pthread_create(&th[i], NULL, ghost_describe, &race) == 0);
        CHECK(make_dim(c, "ghost", 4) == GV_COLLECTION_ERROR);
        __atomic_store_n(&race.stop, 1, __ATOMIC_RELAXED);
        for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
        CHECK(collections_describe(c, "ghost", &spec) == GV_COLLECTION_NOT_FOUND);
        CHECK(collections_acquire(c, "ghost", &col) == GV_COLLECTION_NOT_FOUND);
        CHECK(collections_list(c, &names, &n) == 0 && n == 0);
        gv_free(names);
        CHECK(collections_describe(c, "ghost", &spec) == GV_COLLECTION_NOT_FOUND);
    }

    __atomic_store_n(&g_fail_attach, 0, __ATOMIC_RELAXED);
    CHECK(make_dim(c, "ghost", 8) == GV_COLLECTION_OK);
    CHECK(collections_describe(c, "ghost", &spec) == GV_COLLECTION_OK && spec.dimension == 8);
    drop_all(c);
}

int main(void) {
    RUN(test_names);
    RUN(test_open_limit);
    RUN(test_drop_while_used);
    RUN(test_crash_during_drop);
    RUN(test_drop_sealed_log);
    RUN(test_bad_files);
    RUN(test_concurrent_churn);
    RUN(test_spec_cache_drop_churn);
    RUN(test_spec_cache_stale_race);
    RUN(test_spec_cache_failed_create);
    RUN(test_routes);
    return g_failed ? 1 : 0;
}
