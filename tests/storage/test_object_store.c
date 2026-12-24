#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#include "storage/object_store.h"
#include "core/memory.h"
#include "storage/backup.h"
#include "storage/database.h"
#include "schema/metadata.h"
#include "../test_tmp.h"

static int failures = 0;
#define ASSERT(c, m) do { if (!(c)) { printf("FAIL: %s\n", (m)); failures++; } \
                          else { printf("ok: %s\n", (m)); } } while (0)

static int test_object_store_fs(void) {
    char root[512];
    gv_test_make_temp_path(root, sizeof(root), "osroot", "");
    GV_ObjectStore *os = object_store_open_fs(root);
    ASSERT(os != NULL, "open fs object store");
    if (!os) return -1;

    const char *payload = "hello object store";
    size_t plen = strlen(payload);
    ASSERT(object_store_put(os, "a/b/c.bin", payload, plen) == 0, "put key with slashes");
    ASSERT(object_store_exists(os, "a/b/c.bin") == 1, "exists after put");
    ASSERT(object_store_exists(os, "missing") == 0, "absent key not present");

    void *got = NULL; size_t glen = 0;
    ASSERT(object_store_get(os, "a/b/c.bin", &got, &glen) == 0, "get key");
    ASSERT(got && glen == plen && memcmp(got, payload, plen) == 0, "payload round-trips");
    gv_free(got);

    ASSERT(object_store_delete(os, "a/b/c.bin") == 0, "delete key");
    ASSERT(object_store_exists(os, "a/b/c.bin") == 0, "absent after delete");
    ASSERT(object_store_get(os, "a/b/c.bin", &got, &glen) != 0, "get after delete fails");

    object_store_destroy(os);
    return 0;
}

typedef struct {
    int count;
    int found;
} Seen;

static int on_key(void *arg, const char *key, uint64_t size, int64_t mtime) {
    Seen *s = (Seen *)arg;
    s->count++;
    if (strcmp(key, "r/one two") == 0 && size == 10 && mtime > 1600000000) s->found = 1;
    return 0;
}

static int stop_at_first(void *arg, const char *key, uint64_t size, int64_t mtime) {
    (void)key; (void)size; (void)mtime;
    return ++*(int *)arg;
}

static void test_ranges_and_conditions(void) {
    char root[512];
    gv_test_make_temp_path(root, sizeof(root), "osrange", "");
    GV_ObjectStore *os = object_store_open_fs(root);
    ASSERT(os != NULL, "open fs store for ranges");
    if (!os) return;
    object_store_put(os, "r/one two", "0123456789", 10);
    object_store_put(os, "r/b", "abcdef", 6);
    object_store_put(os, "x.1.2.3", "z", 1);
    char a[8], b[8], c[8];
    size_t n = 0;
    ASSERT(object_store_get_range(os, "r/one two", 3, 4, a, &n) == 0 && n == 4 && memcmp(a, "3456", 4) == 0, "fs range");
    ASSERT(object_store_get_range(os, "r/one two", 8, 4, a, &n) == 0 && n == 2, "fs range is short at the end");
    ASSERT(object_store_get_range(os, "missing", 0, 4, a, &n) == GV_OBJECT_NOT_FOUND && n == 0, "fs range of a missing key");
    GV_ObjectRange r[4] = {{.key = "r/one two", .off = 0, .len = 2, .buf = a}, {.key = "r/one two", .off = 5, .len = 2, .buf = b},
                           {.key = "r/b", .off = 2, .len = 3, .buf = c}, {.key = "missing", .len = 1, .buf = c + 4}};
    ASSERT(object_store_get_ranges(os, r, 3) == 0 && !memcmp(a, "01", 2) && !memcmp(b, "56", 2) && !memcmp(c, "cde", 3),
           "fs batch across keys");
    memset(a, 0, sizeof(a));
    ASSERT(object_store_get_ranges(os, r, 4) == GV_OBJECT_NOT_FOUND && r[3].status == GV_OBJECT_NOT_FOUND &&
               r[0].status == 0 && !memcmp(a, "01", 2), "one missing key does not spoil the rest");

    char t1[GV_OBJECT_ETAG_MAX], t2[GV_OBJECT_ETAG_MAX], t3[GV_OBJECT_ETAG_MAX];
    ASSERT(object_store_put_if_absent(os, "m", "v1", 2, t1) == 0, "fs put if absent");
    ASSERT(object_store_put_if_absent(os, "m", "v2", 2, NULL) == GV_OBJECT_CONFLICT, "fs put if absent refuses");
    void *data = NULL;
    size_t len = 0;
    ASSERT(object_store_get_tagged(os, "m", &data, &len, t2) == 0 && strcmp(t1, t2) == 0 && len == 2, "fs tag is stable");
    gv_free(data);
    ASSERT(object_store_put_if_match(os, "m", "v2", 2, t1, t3) == 0 && strcmp(t1, t3) != 0, "fs put if match");
    ASSERT(object_store_put_if_match(os, "m", "v3", 2, t1, NULL) == GV_OBJECT_CONFLICT, "fs stale tag refused");
    ASSERT(object_store_put_if_match(os, "none", "v3", 2, t1, NULL) == GV_OBJECT_CONFLICT, "fs if match needs the key");
    ASSERT(object_store_get_tagged(os, "none", &data, &len, t2) == GV_OBJECT_NOT_FOUND, "fs tagged get of a missing key");

    Seen s = {0};
    ASSERT(object_store_list(os, "r/", on_key, &s) == 0 && s.count == 2 && s.found, "fs list by prefix");
    memset(&s, 0, sizeof(s));
    ASSERT(object_store_list(os, NULL, on_key, &s) == 0 && s.count == 4, "fs list hides its lock file");
    int calls = 0;
    ASSERT(object_store_list(os, "", stop_at_first, &calls) == 0 && calls == 1, "fs list stops when asked");
    object_store_destroy(os);
    gv_test_rmrf(root);
}

typedef struct {
    GV_ObjectStore *os;
    int wins;
} CasArg;

static void *cas_main(void *p) {
    CasArg *a = (CasArg *)p;
    for (int i = 0; i < 50; i++) {
        for (;;) {
            void *data = NULL;
            size_t len = 0;
            char tag[GV_OBJECT_ETAG_MAX], next[32];
            if (object_store_get_tagged(a->os, "counter", &data, &len, tag) != 0) return NULL;
            int v = atoi((const char *)data);
            gv_free(data);
            int n = snprintf(next, sizeof(next), "%d", v + 1) + 1;
            int rc = object_store_put_if_match(a->os, "counter", next, (size_t)n, tag, NULL);
            if (rc == 0) break;
            if (rc != GV_OBJECT_CONFLICT) return NULL;
        }
        a->wins++;
    }
    return NULL;
}

static void test_cas_from_two_handles(void) {
    char root[512];
    gv_test_make_temp_path(root, sizeof(root), "oscas", "");
    CasArg a[2] = {{object_store_open_fs(root), 0}, {object_store_open_fs(root), 0}};
    ASSERT(a[0].os && a[1].os && object_store_put(a[0].os, "counter", "0", 2) == 0, "two handles on one root");
    pthread_t t[2];
    for (int i = 0; i < 2; i++) pthread_create(&t[i], NULL, cas_main, &a[i]);
    for (int i = 0; i < 2; i++) pthread_join(t[i], NULL);
    void *data = NULL;
    size_t len = 0;
    ASSERT(object_store_get(a[0].os, "counter", &data, &len) == 0 && atoi((char *)data) == 100 &&
               a[0].wins == 50 && a[1].wins == 50, "no conditional update is lost");
    gv_free(data);
    object_store_destroy(a[0].os);
    object_store_destroy(a[1].os);
    gv_test_rmrf(root);
}

static int mem_puts, mem_gets;
static int mem_put(void *c, const char *k, const void *d, size_t n) { (void)c; (void)k; (void)d; (void)n; mem_puts++; return 0; }
static int mem_get(void *c, const char *k, void **d, size_t *n) {
    (void)c;
    if (strcmp(k, "here") != 0) return -1;
    mem_gets++;
    *d = gv_strdup("0123456789");
    *n = 10;
    return 0;
}
static int mem_del(void *c, const char *k) { (void)c; (void)k; return 0; }
static int mem_exists(void *c, const char *k) { (void)c; return strcmp(k, "here") == 0; }

static void test_minimal_backend(void) {
    GV_ObjectStoreOps ops = {.put = mem_put, .get = mem_get, .del = mem_del, .exists = mem_exists};
    GV_ObjectStore *os = object_store_wrap(&ops);
    ASSERT(os != NULL, "a backend with only the original hooks wraps");
    if (!os) return;
    char a[8], b[8], tag[GV_OBJECT_ETAG_MAX];
    GV_ObjectRange r[2] = {{.key = "here", .off = 2, .len = 3, .buf = a}, {.key = "here", .off = 8, .len = 5, .buf = b}};
    ASSERT(object_store_get_ranges(os, r, 2) == 0 && r[0].got == 3 && !memcmp(a, "234", 3) && r[1].got == 2 &&
               !memcmp(b, "89", 2) && mem_gets == 1, "ranges fall back to one whole get per object");
    size_t n;
    ASSERT(object_store_get_range(os, "gone", 0, 2, a, &n) == GV_OBJECT_NOT_FOUND, "fallback reports a missing key");
    void *d;
    ASSERT(object_store_put_if_absent(os, "k", "v", 1, NULL) == GV_OBJECT_UNSUPPORTED && mem_puts == 0 &&
               object_store_get_tagged(os, "here", &d, &n, tag) == GV_OBJECT_UNSUPPORTED &&
               object_store_list(os, "", on_key, NULL) == GV_OBJECT_UNSUPPORTED, "missing hooks report unsupported");
    object_store_destroy(os);
}

static int test_backup_through_object_store(void) {
    char root[512], dbpath[512];
    gv_test_make_temp_path(root, sizeof(root), "osbackup", "");
    gv_test_make_temp_path(dbpath, sizeof(dbpath), "osdb", ".gvdb");
    remove(dbpath);

    GV_ObjectStore *os = object_store_open_fs(root);
    ASSERT(os != NULL, "open object store for backup");
    if (!os) return -1;

    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "open source db");
    float v1[4] = {1, 0, 0, 0}, v2[4] = {0, 1, 0, 0};
    db_add_vector_with_metadata(db, v1, 4, "tag", "red");
    ASSERT(db_add_vector(db, v2, 4) == 0, "add v2");

    GV_BackupResult *br = backup_to_object_store(db, os, "snap1", NULL);
    ASSERT(br && br->success, "backup to object store succeeds");
    if (br) backup_result_free(br);
    db_close(db);
    ASSERT(object_store_exists(os, "snap1") == 1, "backup object present");

    GV_BackupResult *rr = backup_restore_from_object_store(os, "snap1", dbpath, NULL);
    ASSERT(rr && rr->success, "restore from object store succeeds");
    if (rr) backup_result_free(rr);

    GV_Database *db2 = db_open(dbpath, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db2 != NULL, "reopen restored db");
    if (db2) {
        GV_SearchResult res[2];
        int n = db_search(db2, v1, 1, res, GV_DISTANCE_EUCLIDEAN);
        ASSERT(n == 1, "search restored db");
        if (n == 1) {
            const char *t = vector_get_metadata(res[0].vector, "tag");
            ASSERT(t && strcmp(t, "red") == 0, "restored metadata via object store");
        }
        gv_search_results_free(res, (size_t)(n > 0 ? n : 0));
        db_close(db2);
    }
    object_store_destroy(os);
    remove(dbpath);
    return 0;
}

int main(void) {
    test_object_store_fs();
    test_ranges_and_conditions();
    test_cas_from_two_handles();
    test_minimal_backend();
    test_backup_through_object_store();
    printf(failures ? "\nSOME TESTS FAILED (%d)\n" : "\nALL OBJECT-STORE TESTS PASSED\n", failures);
    return failures ? 1 : 0;
}
