#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "admin/ttl.h"
#include "storage/database.h"
#include "../test_tmp.h"
#include <unistd.h>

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

    uint64_t future = 9999999999ULL;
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

    ASSERT(ttl_set_absolute(mgr, 1, 1) == 0, "set to past timestamp");
    int expired = ttl_is_expired(mgr, 1);
    ASSERT(expired == 1, "vector with past timestamp should be expired");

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

    ASSERT(ttl_set(mgr, 0, 7200) == 0, "set 2h ttl");
    uint64_t rem = 0;
    ASSERT(ttl_get_remaining(mgr, 0, &rem) == 0, "get_remaining");
    ASSERT(rem > 0, "remaining should be positive for future TTL");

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

/** @brief Open an in-memory KD-tree db holding @p n distinct 4-d vectors (row i starts with i). */
static GV_Database *open_db_with(size_t n) {
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_KDTREE);
    if (!db) return NULL;
    for (size_t i = 0; i < n; i++) {
        float v[4] = {(float)i, (float)i, (float)i, (float)i + 0.5f};
        if (db_add_vector(db, v, 4) != 0) { db_close(db); return NULL; }
    }
    return db;
}

static int test_user_delete_drops_ttl(void) {
    GV_Database *db = open_db_with(3);
    ASSERT(db != NULL, "open db");
    GV_TTLManager *mgr = ttl_create(NULL);
    ASSERT(mgr != NULL, "create mgr");

    ASSERT(ttl_set_absolute(mgr, 1, 1) == 0, "expired ttl on slot 1");
    ASSERT(db_delete_vector_by_index(db, 1) == 0, "user deletes slot 1");
    ASSERT(ttl_cleanup_expired(mgr, db) == 0, "nothing to delete: the row is already gone");
    uint64_t at = 1;
    ASSERT(ttl_get(mgr, 1, &at) == 0 && at == 0, "TTL of the deleted row is dropped");
    ASSERT(database_live_count(db) == 2, "other rows untouched");

    ttl_destroy(mgr);
    db_close(db);
    return 0;
}

static int test_compaction_remaps_ttl(void) {
    GV_Database *db = open_db_with(4);
    ASSERT(db != NULL, "open db");
    GV_TTLManager *mgr = ttl_create(NULL);
    ASSERT(mgr != NULL, "create mgr");
    ASSERT(ttl_bind_database(mgr, db) == 0, "bind");

    ASSERT(ttl_set_absolute(mgr, 3, 9999999999ULL) == 0, "future ttl on slot 3");
    ASSERT(db_delete_vector_by_index(db, 0) == 0, "delete slot 0");
    db->deleted_ratio_threshold = 0.01;
    ASSERT(db_compact(db) == 0, "compact");
    ASSERT(database_count(db) == 3, "compaction renumbered the rows");

    ASSERT(ttl_cleanup_expired(mgr, db) == 0, "nothing expired");
    uint64_t at = 0;
    ASSERT(ttl_get(mgr, 2, &at) == 0 && at == 9999999999ULL, "TTL followed its row to slot 2");
    ASSERT(ttl_get(mgr, 3, &at) == 0 && at == 0, "old slot 3 no longer carries a TTL");

    ASSERT(ttl_set_absolute(mgr, 2, 1) == 0, "expire the remapped row");
    ASSERT(ttl_cleanup_expired(mgr, db) == 1, "remapped row deleted");
    float out[4];
    ASSERT(db_get_vector_copy(db, 0, out, 4, NULL) == 0 && out[0] == 1.0f, "row 1 survives");
    ASSERT(db_get_vector_copy(db, 1, out, 4, NULL) == 0 && out[0] == 2.0f, "row 2 survives");
    ASSERT(db_get_vector_copy(db, 2, out, 4, NULL) == -2, "row 3 (the expired one) is deleted");

    ttl_destroy(mgr);
    db_close(db);
    return 0;
}

static int test_inplace_update_refreshes_before_expire(void) {
    GV_Database *db = open_db_with(1);
    ASSERT(db != NULL, "open db");
    GV_TTLManager *mgr = ttl_create(NULL);
    ASSERT(mgr != NULL, "create mgr");
    ASSERT(ttl_bind_database(mgr, db) == 0, "bind");

    ASSERT(ttl_set_absolute(mgr, 0, 1) == 0, "expired ttl on slot 0");
    const float updated[4] = {8.0f, 8.0f, 8.0f, 8.5f};
    ASSERT(db_update_vector(db, 0, updated, 4) == 0, "in-place update");
    ASSERT(ttl_cleanup_expired(mgr, db) == 1, "sync refreshes identity, then the expired row is deleted");
    ASSERT(database_live_count(db) == 0, "updated expired row is gone");

    ttl_destroy(mgr);
    db_close(db);
    return 0;
}

static int test_stale_entry_never_deletes_other_row(void) {
    GV_Database *db = open_db_with(4);
    ASSERT(db != NULL, "open db");
    GV_TTLManager *mgr = ttl_create(NULL);
    ASSERT(mgr != NULL, "create mgr");
    ASSERT(ttl_bind_database(mgr, db) == 0, "bind");

    ASSERT(ttl_set_absolute(mgr, 1, 1) == 0, "expired ttl on slot 1");
    ASSERT(db_delete_vector_by_index(db, 1) == 0, "delete slot 1");
    db->deleted_ratio_threshold = 0.01;
    ASSERT(db_compact(db) == 0, "compact: row 2 moves into slot 1");

    ASSERT(ttl_cleanup_expired(mgr, db) == 0, "the expired row is gone, nothing else deleted");
    ASSERT(database_live_count(db) == 3, "all surviving rows kept");

    ttl_destroy(mgr);
    db_close(db);
    return 0;
}

static int test_bound_set_rejects_dead_slot(void) {
    GV_Database *db = open_db_with(2);
    ASSERT(db != NULL, "open db");
    GV_TTLManager *mgr = ttl_create(NULL);
    ASSERT(mgr != NULL, "create mgr");
    ASSERT(ttl_bind_database(mgr, db) == 0, "bind");
    ASSERT(ttl_set(mgr, 5, 60) == -1, "slot out of range rejected");
    ASSERT(db_delete_vector_by_index(db, 0) == 0, "delete slot 0");
    ASSERT(ttl_set(mgr, 0, 60) == -1, "deleted slot rejected");
    ASSERT(ttl_set(mgr, 1, 60) == 0, "live slot accepted");
    ASSERT(ttl_bind_database(mgr, NULL) == 0, "unbind");
    ttl_destroy(mgr);
    db_close(db);
    return 0;
}

static int test_default_ttl_applies_to_new_rows(void) {
    GV_Database *db = open_db_with(2);
    ASSERT(db != NULL, "open db");
    GV_TTLConfig cfg;
    ttl_config_init(&cfg);
    cfg.default_ttl_seconds = 600;
    GV_TTLManager *mgr = ttl_create(&cfg);
    ASSERT(mgr != NULL, "create mgr");
    ASSERT(ttl_bind_database(mgr, db) == 0, "bind");

    const float v[4] = {9.0f, 9.0f, 9.0f, 9.0f};
    ASSERT(db_add_vector(db, v, 4) == 0, "insert after bind");
    ASSERT(ttl_cleanup_expired(mgr, db) == 0, "sync, nothing expired");

    uint64_t rem = 0;
    ASSERT(ttl_get_remaining(mgr, 2, &rem) == 0 && rem > 500, "new row got the default TTL");
    ASSERT(ttl_get_remaining(mgr, 0, &rem) == 0 && rem == 0, "pre-existing row has no TTL");

    ttl_destroy(mgr);
    db_close(db);
    return 0;
}

static int test_eager_mode_starts_background(void) {
    GV_Database *db = open_db_with(1);
    ASSERT(db != NULL, "open db");
    GV_TTLConfig cfg;
    ttl_config_init(&cfg);
    cfg.lazy_expiration = 0;
    GV_TTLManager *mgr = ttl_create(&cfg);
    ASSERT(mgr != NULL, "create mgr");
    ASSERT(ttl_is_background_cleanup_running(mgr) == 0, "not running before bind");
    ASSERT(ttl_bind_database(mgr, db) == 0, "bind");
    ASSERT(ttl_is_background_cleanup_running(mgr) == 1, "eager mode runs background cleanup");
    ASSERT(ttl_bind_database(mgr, NULL) == 0, "unbind");
    ASSERT(ttl_is_background_cleanup_running(mgr) == 0, "unbind stops it");
    ttl_destroy(mgr);
    db_close(db);
    return 0;
}

static int test_save_load_roundtrip(void) {
    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_test_ttl", ".ttl") == 0, "temp path");

    GV_TTLManager *mgr = ttl_create(NULL);
    ASSERT(mgr != NULL, "create");
    for (size_t i = 0; i < 50; i++)
        ASSERT(ttl_set_absolute(mgr, i * 3, 100000 + i) == 0, "set");
    ASSERT(ttl_save(mgr, path) == 0, "save");

    GV_TTLManager *copy = ttl_create(NULL);
    ASSERT(copy != NULL, "create copy");
    ASSERT(ttl_set_absolute(copy, 1, 5) == 0, "pre-existing entry is replaced by load");
    ASSERT(ttl_load(copy, path) == 0, "load");
    GV_TTLStats st;
    ASSERT(ttl_get_stats(copy, &st) == 0 && st.total_vectors_with_ttl == 50, "entry count");
    ASSERT(st.next_expiration_time == 100000, "heap rebuilt");
    uint64_t at = 0;
    ASSERT(ttl_get(copy, 1, &at) == 0 && at == 0, "old entry gone");
    ASSERT(ttl_get(copy, 49 * 3, &at) == 0 && at == 100049, "value preserved");

    ASSERT(gv_test_flip_byte(path, 60, 0x5A) == 0, "corrupt");
    ASSERT(ttl_load(copy, path) == -1, "corrupted file rejected");
    ASSERT(ttl_get_stats(copy, &st) == 0 && st.total_vectors_with_ttl == 50, "failed load keeps state");
    ASSERT(ttl_load(copy, "/nonexistent/dir/x.ttl") == -1, "missing file rejected");

    ttl_destroy(copy);
    ttl_destroy(mgr);
    unlink(path);
    return 0;
}

static int test_loaded_entries_remap_by_fingerprint(void) {
    char path[512];
    ASSERT(gv_test_make_temp_path(path, sizeof(path), "gv_test_ttl_fp", ".ttl") == 0, "temp path");
    GV_Database *db = open_db_with(4);
    ASSERT(db != NULL, "open db");
    GV_TTLManager *mgr = ttl_create(NULL);
    ASSERT(mgr != NULL, "create");
    ASSERT(ttl_bind_database(mgr, db) == 0, "bind");
    ASSERT(ttl_set_absolute(mgr, 3, 9999999999ULL) == 0, "ttl on slot 3");
    ASSERT(ttl_save(mgr, path) == 0, "save");
    ttl_destroy(mgr);

    ASSERT(db_delete_vector_by_index(db, 0) == 0, "delete slot 0");
    db->deleted_ratio_threshold = 0.01;
    ASSERT(db_compact(db) == 0, "compact while the manager is gone");

    mgr = ttl_create(NULL);
    ASSERT(mgr != NULL, "recreate");
    ASSERT(ttl_load(mgr, path) == 0, "load");
    ASSERT(ttl_cleanup_expired(mgr, db) == 0, "sync");
    uint64_t at = 0;
    ASSERT(ttl_get(mgr, 2, &at) == 0 && at == 9999999999ULL, "loaded TTL found its row at slot 2");
    ASSERT(ttl_get(mgr, 3, &at) == 0 && at == 0, "stale slot dropped");

    ttl_destroy(mgr);
    db_close(db);
    unlink(path);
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
        {"Testing user_delete_drops_ttl...",      test_user_delete_drops_ttl},
        {"Testing compaction_remaps_ttl...",      test_compaction_remaps_ttl},
        {"Testing inplace_update_refreshes_before_expire...", test_inplace_update_refreshes_before_expire},
        {"Testing stale_entry_never_deletes_other_row...", test_stale_entry_never_deletes_other_row},
        {"Testing bound_set_rejects_dead_slot...", test_bound_set_rejects_dead_slot},
        {"Testing default_ttl_applies_to_new_rows...", test_default_ttl_applies_to_new_rows},
        {"Testing eager_mode_starts_background...", test_eager_mode_starts_background},
        {"Testing save_load_roundtrip...",        test_save_load_roundtrip},
        {"Testing loaded_entries_remap_by_fingerprint...", test_loaded_entries_remap_by_fingerprint},
    };
    int n = sizeof(tests) / sizeof(tests[0]);
    int passed = 0;
    for (int i = 0; i < n; i++) {
        if (tests[i].fn() == 0) { passed++; }
    }
    return passed == n ? 0 : 1;
}
