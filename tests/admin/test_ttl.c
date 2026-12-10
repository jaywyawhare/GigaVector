#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "admin/ttl.h"
#include "storage/database.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static int test_config_init(void) {
    GV_TTLConfig cfg;
    memset(&cfg, 0xFF, sizeof(cfg));
    ttl_config_init(&cfg);
    ASSERT(cfg.default_ttl_seconds == 0,       "default_ttl_seconds should be 0");
    ASSERT(cfg.cleanup_interval_seconds == 60,  "cleanup_interval_seconds should be 60");
    ASSERT(cfg.lazy_expiration == 1,            "lazy_expiration should be 1");
    ASSERT(cfg.max_expired_per_cleanup == 1000, "max_expired_per_cleanup should be 1000");
    return 0;
}

static int test_create_destroy(void) {
    GV_TTLManager *mgr = ttl_create(NULL);
    ASSERT(mgr != NULL, "ttl_create(NULL) should succeed");
    ttl_destroy(mgr);

    GV_TTLConfig cfg;
    ttl_config_init(&cfg);
    cfg.default_ttl_seconds = 120;
    mgr = ttl_create(&cfg);
    ASSERT(mgr != NULL, "ttl_create with config should succeed");
    ttl_destroy(mgr);

    ttl_destroy(NULL);
    return 0;
}

static int test_set_and_get(void) {
    GV_TTLManager *mgr = ttl_create(NULL);
    ASSERT(mgr != NULL, "create");

    ASSERT(ttl_set(mgr, 5, 3600) == 0, "set ttl");

    uint64_t expire_at = 0;
    ASSERT(ttl_get(mgr, 5, &expire_at) == 0, "get ttl");
    ASSERT(expire_at > 0, "expire_at should be non-zero after set");

    uint64_t no_ttl = 999;
    ASSERT(ttl_get(mgr, 99, &no_ttl) == 0, "get ttl on unset index");
    ASSERT(no_ttl == 0, "expire_at should be 0 for unset index");

    ttl_destroy(mgr);
    return 0;
}

static int test_set_absolute(void) {
    GV_TTLManager *mgr = ttl_create(NULL);
    ASSERT(mgr != NULL, "create");

    uint64_t future = 9999999999ULL; /* far in the future */
    ASSERT(ttl_set_absolute(mgr, 0, future) == 0, "set_absolute");

    uint64_t expire_at = 0;
    ASSERT(ttl_get(mgr, 0, &expire_at) == 0, "get after set_absolute");
    ASSERT(expire_at == future, "expire_at should match the absolute time");

    ASSERT(ttl_set_absolute(mgr, 0, 0) == 0, "set_absolute 0 to remove");
    ASSERT(ttl_get(mgr, 0, &expire_at) == 0, "get after remove");
    ASSERT(expire_at == 0, "expire_at should be 0 after removal");

    ttl_destroy(mgr);
    return 0;
}

static int test_remove(void) {
    GV_TTLManager *mgr = ttl_create(NULL);
    ASSERT(mgr != NULL, "create");

    ASSERT(ttl_set(mgr, 10, 600) == 0, "set ttl");
    ASSERT(ttl_remove(mgr, 10) == 0,    "remove ttl");

    uint64_t expire_at = 999;
    ASSERT(ttl_get(mgr, 10, &expire_at) == 0, "get after remove");
    ASSERT(expire_at == 0, "expire_at should be 0 after remove");

    ttl_destroy(mgr);
    return 0;
}

static int test_is_expired(void) {
    GV_TTLManager *mgr = ttl_create(NULL);
    ASSERT(mgr != NULL, "create");

    /* Set expiration in the past */
    ASSERT(ttl_set_absolute(mgr, 1, 1) == 0, "set to past timestamp");
    int expired = ttl_is_expired(mgr, 1);
    ASSERT(expired == 1, "vector with past timestamp should be expired");

    /* Set expiration far in the future */
    ASSERT(ttl_set_absolute(mgr, 2, 9999999999ULL) == 0, "set to future timestamp");
    expired = ttl_is_expired(mgr, 2);
    ASSERT(expired == 0, "vector with future timestamp should not be expired");

    expired = ttl_is_expired(mgr, 42);
    ASSERT(expired == 0, "vector without TTL should not be expired");

    ttl_destroy(mgr);
    return 0;
}

static int test_get_remaining(void) {
    GV_TTLManager *mgr = ttl_create(NULL);
    ASSERT(mgr != NULL, "create");

    /* Set TTL far in the future => remaining should be positive */
    ASSERT(ttl_set(mgr, 0, 7200) == 0, "set 2h ttl");
    uint64_t rem = 0;
    ASSERT(ttl_get_remaining(mgr, 0, &rem) == 0, "get_remaining");
    ASSERT(rem > 0, "remaining should be positive for future TTL");

    /* Set TTL in the past */
    ASSERT(ttl_set_absolute(mgr, 1, 1) == 0, "set past");
    ASSERT(ttl_get_remaining(mgr, 1, &rem) == 0, "get_remaining past");
    ASSERT(rem == 0, "remaining should be 0 for expired");

    ttl_destroy(mgr);
    return 0;
}

static int test_bulk_and_stats(void) {
    GV_TTLManager *mgr = ttl_create(NULL);
    ASSERT(mgr != NULL, "create");

    size_t indices[] = {0, 1, 2, 3, 4};
    int set = ttl_set_bulk(mgr, indices, 5, 1800);
    ASSERT(set == 5, "set_bulk should return 5");

    GV_TTLStats stats;
    memset(&stats, 0, sizeof(stats));
    ASSERT(ttl_get_stats(mgr, &stats) == 0, "get_stats");
    ASSERT(stats.total_vectors_with_ttl == 5, "should have 5 vectors with ttl");

    ttl_destroy(mgr);
    return 0;
}

typedef int (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } TestCase;

static int test_cleanup_deletes_expired(void) {
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "open db");
    const float v[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    ASSERT(db_add_vector(db, v, 4) == 0, "add vector");

    GV_TTLManager *mgr = ttl_create(NULL);
    ASSERT(mgr != NULL, "create mgr");
    ASSERT(ttl_set_absolute(mgr, 0, 1) == 0, "expire vector 0 in the past");
    ASSERT(ttl_cleanup_expired(mgr, db) == 1, "cleanup deletes the expired vector");

    uint64_t at = 1;
    ASSERT(ttl_get(mgr, 0, &at) == 0 && at == 0, "entry removed after delete");
    ASSERT(ttl_cleanup_expired(mgr, db) == 0, "nothing left to expire");

    ttl_destroy(mgr);
    db_close(db);
    return 0;
}

static int test_failed_delete_releases_claim(void) {
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "open empty db");
    GV_TTLManager *mgr = ttl_create(NULL);
    ASSERT(mgr != NULL, "create mgr");

    ASSERT(ttl_set_absolute(mgr, 7, 1) == 0, "expire a vector the db does not hold");
    ASSERT(ttl_cleanup_expired(mgr, db) == 0, "delete fails, nothing counted");
    ASSERT(ttl_set(mgr, 7, 600) == 0, "claim released: ttl can be extended");
    ASSERT(ttl_remove(mgr, 7) == 0, "claim released: ttl can be removed");

    ttl_destroy(mgr);
    db_close(db);
    return 0;
}

static int test_cleanup_with_zero_batch(void) {
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "open db");
    GV_TTLConfig cfg;
    ttl_config_init(&cfg);
    cfg.max_expired_per_cleanup = 0;
    GV_TTLManager *mgr = ttl_create(&cfg);
    ASSERT(mgr != NULL, "create mgr");
    ASSERT(ttl_set_absolute(mgr, 0, 1) == 0, "set expired ttl");
    ASSERT(ttl_cleanup_expired(mgr, db) == 0, "zero batch is a no-op, not an error");
    ttl_destroy(mgr);
    db_close(db);
    return 0;
}

static int test_heap_order_tracks_updates(void) {
    GV_TTLManager *mgr = ttl_create(NULL);
    ASSERT(mgr != NULL, "create");
    for (size_t i = 0; i < 200; i++)
        ASSERT(ttl_set_absolute(mgr, i, 10000 + (i * 7919) % 1000) == 0, "set");
    GV_TTLStats st;
    ASSERT(ttl_get_stats(mgr, &st) == 0 && st.next_expiration_time == 10000, "min is 10000");

    ASSERT(ttl_set_absolute(mgr, 150, 500) == 0, "lower one entry");
    ASSERT(ttl_get_stats(mgr, &st) == 0 && st.next_expiration_time == 500, "lowered entry becomes min");
    ASSERT(ttl_set_absolute(mgr, 150, 99999) == 0, "raise it again");
    ASSERT(ttl_get_stats(mgr, &st) == 0 && st.next_expiration_time == 10000, "min restored after raise");

    ASSERT(ttl_remove(mgr, 0) == 0, "remove min entry");
    ASSERT(ttl_get_stats(mgr, &st) == 0 && st.next_expiration_time > 10000, "min moves after removal");
    ASSERT(st.total_vectors_with_ttl == 199, "count after removal");

    size_t out[256];
    int n = ttl_get_expiring_before(mgr, 10100, out, 256);
    int want = 0;
    for (size_t i = 1; i < 200; i++)
        if (i != 150 && 10000 + (i * 7919) % 1000 < 10100) want++;
    ASSERT(n == want, "expiring_before matches brute force");
    for (int i = 0; i < n; i++) {
        uint64_t at = 0;
        ttl_get(mgr, out[i], &at);
        ASSERT(at < 10100, "every reported entry is before the cutoff");
    }
    ttl_destroy(mgr);
    return 0;
}

int main(void) {
    TestCase tests[] = {
        {"Testing config_init...",       test_config_init},
        {"Testing create_destroy...",    test_create_destroy},
        {"Testing set_and_get...",       test_set_and_get},
        {"Testing set_absolute...",      test_set_absolute},
        {"Testing remove...",            test_remove},
        {"Testing is_expired...",        test_is_expired},
        {"Testing get_remaining...",     test_get_remaining},
        {"Testing bulk_and_stats...",    test_bulk_and_stats},
        {"Testing cleanup_deletes_expired...",    test_cleanup_deletes_expired},
        {"Testing failed_delete_releases_claim...", test_failed_delete_releases_claim},
        {"Testing cleanup_with_zero_batch...",    test_cleanup_with_zero_batch},
        {"Testing heap_order_tracks_updates...",  test_heap_order_tracks_updates},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    return passed == n ? 0 : 1;
}
