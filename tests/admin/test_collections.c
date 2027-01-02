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
#include "core/sim_time.h"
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

enum { LONG_ROWS = 40000 };

static void count_wake(void *ctx) {
    ++*(int *)ctx;
}

/** @brief Registry with room for one, holding "small" and "big", whose log is long enough for a snapshot. */
static GV_Collections *with_long_log(int *wakes) {
    GV_Collections *c = fresh(1);
    GV_Collection *col;
    float *rows = (float *)malloc(LONG_ROWS * 2 * sizeof(float));
    CHECK(rows != NULL);
    for (size_t i = 0; i < LONG_ROWS * 2; i++) rows[i] = (float)(i % 977);
    if (wakes) collections_set_saver(c, count_wake, wakes);
    CHECK(make(c, "small") == GV_COLLECTION_OK && make(c, "big") == GV_COLLECTION_OK);
    CHECK(collections_acquire(c, "big", &col) == GV_COLLECTION_OK);
    CHECK(db_add_vectors(collection_db(col), rows, LONG_ROWS, 2) == 0);
    CHECK(db_delete_vector_by_index(collection_db(col), 7) == 0);
    collection_release(col);
    free(rows);
    return c;
}

/** @brief Open and close @p name, checking its live rows. */
static void visit(GV_Collections *c, const char *name, size_t rows) {
    GV_Collection *col;
    CHECK(collections_acquire(c, name, &col) == GV_COLLECTION_OK);
    CHECK(database_live_count(collection_db(col)) == rows);
    collection_release(col);
}

/** @brief A collection with a long log stays usable, beyond the limit, until its background snapshot is done. */
static void test_park(void) {
    int wakes = 0;
    const float v[2] = {3, 4};
    GV_Collection *col;
    GV_Collections *c = with_long_log(&wakes);
    visit(c, "small", 0);
    CHECK(wakes == 1 && collections_open_count(c) == 2 && !file_there("big.gvdb"));
    CHECK(collections_acquire(c, "big", &col) == GV_COLLECTION_OK);
    CHECK(db_add_vector(collection_db(col), v, 2) == 0);
    collection_release(col);
    CHECK(make(c, "third") == GV_COLLECTION_OK && collections_open_count(c) == 2 && wakes == 1);
    collections_save_parked(c);
    CHECK(collections_open_count(c) == 1 && file_there("big.gvdb"));
    visit(c, "small", 0);
    visit(c, "big", LONG_ROWS);
    visit(c, "small", 0);
    CHECK(wakes == 1 && collections_open_count(c) == 1);
    collections_save_parked(c);
    drop_all(c);
}

/** @brief Without a saver, and after it is taken away, collections close with their log and lose nothing. */
static void test_close_without_snapshot(void) {
    int wakes = 0;
    GV_Collections *c = with_long_log(NULL);
    visit(c, "small", 0);
    CHECK(collections_open_count(c) == 1 && !file_there("big.gvdb"));
    visit(c, "big", LONG_ROWS - 1);
    collections_set_saver(c, count_wake, &wakes);
    visit(c, "small", 0);
    CHECK(wakes == 1 && collections_open_count(c) == 2);
    collections_set_saver(c, NULL, NULL);
    visit(c, "small", 0);
    visit(c, "big", LONG_ROWS - 1);
    CHECK(!file_there("big.gvdb"));
    collections_destroy(c);
    c = reopen(1);
    visit(c, "big", LONG_ROWS - 1);
    collections_set_saver(c, count_wake, &wakes);
    visit(c, "small", 0);
    collections_destroy(c);
    c = reopen(1);
    visit(c, "big", LONG_ROWS - 1);
    drop_all(c);
}

/** @brief A parked collection can be dropped; its files go once the saver gives it back. */
static void test_drop_parked(void) {
    int wakes = 0;
    GV_Collection *col;
    GV_Collections *c = with_long_log(&wakes);
    visit(c, "small", 0);
    CHECK(wakes == 1 && collections_drop(c, "big") == GV_COLLECTION_OK);
    CHECK(collections_acquire(c, "big", &col) == GV_COLLECTION_NOT_FOUND && make(c, "big") == GV_COLLECTION_BUSY);
    collections_save_parked(c);
    CHECK(!file_there("big.gvdb") && !file_there("big.gvdb.wal") && !file_there("big.dropped"));
    CHECK(make(c, "big") == GV_COLLECTION_OK);
    visit(c, "big", 0);
    drop_all(c);
}

#ifndef _WIN32
/** @brief A snapshot that cannot be written keeps the log and is not tried again at once. */
static void test_snapshot_fails(void) {
    int wakes = 0;
    GV_Collections *c = with_long_log(&wakes);
    if (geteuid() == 0) {
        drop_all(c);
        return;
    }
    visit(c, "small", 0);
    CHECK(chmod(g_dir, 0500) == 0);
    collections_save_parked(c);
    CHECK(chmod(g_dir, 0700) == 0);
    CHECK(collections_open_count(c) == 1 && !file_there("big.gvdb"));
    visit(c, "big", LONG_ROWS - 1);
    visit(c, "small", 0);
    CHECK(wakes == 1 && collections_open_count(c) == 1);
    drop_all(c);
}
#endif

enum { SAVED = 4, WRITERS = 4, BATCHES = 60, BATCH = 300 };

typedef struct {
    GV_Collections *c;
    int asked, stop;
    size_t saves;
} Saver;

static void ask_save(void *ctx) {
    __atomic_store_n(&((Saver *)ctx)->asked, 1, __ATOMIC_RELEASE);
}

static void *saver_main(void *arg) {
    Saver *s = (Saver *)arg;
    while (!__atomic_load_n(&s->stop, __ATOMIC_ACQUIRE)) {
        if (__atomic_exchange_n(&s->asked, 0, __ATOMIC_ACQ_REL)) {
            collections_save_parked(s->c);
            s->saves++;
        } else {
            gv_time_sleep_ms(1);
        }
    }
    return NULL;
}

typedef struct {
    GV_Collections *c;
    int id;
    int wrote[SAVED];
} SavedWriter;

/** @brief Write batches of uniquely named rows, read one back and search, over more collections than may be open. */
static void *write_saved(void *arg) {
    SavedWriter *w = (SavedWriter *)arg;
    float v[BATCH * 32];
    for (int b = 0; b < BATCHES; b++) {
        int n = (w->id + b) % SAVED;
        char name[16], ids[BATCH][24];
        GV_Collection *col = NULL;
        snprintf(name, sizeof(name), "s%d", n);
        GV_CollectionStatus rc;
        while ((rc = collections_acquire(w->c, name, &col)) == GV_COLLECTION_BUSY) gv_time_sleep_ms(1);
        if (rc != GV_COLLECTION_OK) {
            __atomic_add_fetch(&g_failed, 1, __ATOMIC_RELAXED);
            break;
        }
        GV_BatchItem items[BATCH];
        const char *id[BATCH];
        memset(items, 0, sizeof(items));
        for (int i = 0; i < BATCH; i++) {
            for (int d = 0; d < 32; d++) v[i * 32 + d] = (float)((w->id * 31 + b * 7 + i * 13 + d * d) % 101);
            snprintf(ids[i], sizeof(ids[i]), "%d-%d-%d", w->id, b, i);
            id[i] = ids[i];
            items[i].data = v + i * 32;
            items[i].dimension = 32;
        }
        GV_Database *db = collection_db(col);
        GV_SearchResult hit[3];
        memset(hit, 0, sizeof(hit));
        size_t slot;
        int bad = db_add_vectors_by_id(db, items, id, GV_ID_INSERT, BATCH, NULL, NULL) != BATCH ||
                  db_get_index_by_id(db, ids[5], &slot) != 0 || db_search(db, v, 3, hit, GV_DISTANCE_EUCLIDEAN) != 3;
        gv_search_results_free(hit, 3);
        if (bad) __atomic_add_fetch(&g_failed, 1, __ATOMIC_RELAXED);
        w->wrote[n]++;
        if (collections_open_count(w->c) > 3) __atomic_add_fetch(&g_failed, 1, __ATOMIC_RELAXED);
        collection_release(col);
    }
    return NULL;
}

/** @brief Nothing is lost or doubled while writes, searches, evictions and drops run beside background snapshots. */
static void test_writes_beside_snapshots(void) {
    GV_Collections *c = fresh(2);
    for (int n = 0; n < SAVED; n++) {
        GV_CollectionSpec s = {.dimension = 32, .index_type = n % 2 ? GV_INDEX_TYPE_FLAT : GV_INDEX_TYPE_HNSW};
        snprintf(s.name, sizeof(s.name), "s%d", n);
        CHECK(collections_make(c, &s) == GV_COLLECTION_OK);
    }
    Saver saver = {.c = c};
    pthread_t st, t[WRITERS];
    SavedWriter w[WRITERS];
    collections_set_saver(c, ask_save, &saver);
    CHECK(pthread_create(&st, NULL, saver_main, &saver) == 0);
    for (int i = 0; i < WRITERS; i++) {
        w[i] = (SavedWriter){.c = c, .id = i};
        CHECK(pthread_create(&t[i], NULL, write_saved, &w[i]) == 0);
    }
    for (int i = 0; i < 20; i++) {
        GV_CollectionStatus rc = make(c, "gone");
        CHECK(rc == GV_COLLECTION_OK || rc == GV_COLLECTION_BUSY || rc == GV_COLLECTION_EXISTS);
        (void)collections_drop(c, "gone");
        gv_time_sleep_ms(5);
    }
    for (int i = 0; i < WRITERS; i++) pthread_join(t[i], NULL);
    __atomic_store_n(&saver.stop, 1, __ATOMIC_RELEASE);
    pthread_join(st, NULL);
    collections_set_saver(c, NULL, NULL);
    CHECK(saver.saves > 0);
    collections_destroy(c);
    c = reopen(2);
    for (int n = 0; n < SAVED; n++) {
        char name[16], id[24];
        GV_Collection *col;
        size_t want = 0, slot;
        for (int i = 0; i < WRITERS; i++) want += (size_t)w[i].wrote[n] * BATCH;
        snprintf(name, sizeof(name), "s%d", n);
        CHECK(collections_acquire(c, name, &col) == GV_COLLECTION_OK);
        CHECK(database_live_count(collection_db(col)) == want);
        for (int i = 0; i < WRITERS; i++) {
            for (int b = 0; b < BATCHES; b++) {
                if ((i + b) % SAVED != n) continue;
                for (int r = 0; r < BATCH; r++) {
                    snprintf(id, sizeof(id), "%d-%d-%d", i, b, r);
                    CHECK(db_get_index_by_id(collection_db(col), id, &slot) == 0);
                }
            }
        }
        collection_release(col);
    }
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

/** @brief A registry sees what another one over the same directory dropped and made again. */
static void test_two_registries(void) {
    GV_Collections *a = fresh(4), *b = reopen(4);
    GV_CollectionSpec s;
    CHECK(make(b, "x") == GV_COLLECTION_OK);
    CHECK(collections_describe(a, "x", &s) == GV_COLLECTION_OK && s.dimension == 2);
    CHECK(collections_drop(b, "x") == GV_COLLECTION_OK);
    CHECK(collections_describe(a, "x", &s) == GV_COLLECTION_NOT_FOUND);
    memset(&s, 0, sizeof(s));
    snprintf(s.name, sizeof(s.name), "x");
    s.dimension = 7;
    s.index_type = GV_INDEX_TYPE_FLAT;
    CHECK(collections_make(b, &s) == GV_COLLECTION_OK);
    CHECK(collections_describe(a, "x", &s) == GV_COLLECTION_OK && s.dimension == 7);
    collections_destroy(a);
    drop_all(b);
}

int main(void) {
    RUN(test_names);
    RUN(test_open_limit);
    RUN(test_park);
    RUN(test_close_without_snapshot);
    RUN(test_drop_parked);
#ifndef _WIN32
    RUN(test_snapshot_fails);
#endif
    RUN(test_writes_beside_snapshots);
    RUN(test_drop_while_used);
    RUN(test_crash_during_drop);
    RUN(test_drop_sealed_log);
    RUN(test_bad_files);
    RUN(test_two_registries);
    RUN(test_concurrent_churn);
    RUN(test_routes);
    return g_failed ? 1 : 0;
}
