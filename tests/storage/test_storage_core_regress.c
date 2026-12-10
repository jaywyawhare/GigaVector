#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gigavector.h"
#include "storage/wal.h"
#include "index/hnsw.h"
#include "index/flat.h"
#include "index/lsh.h"
#include "index/rabitq.h"
#include "../test_tmp.h"

static int failures = 0;
#define CHECK(c, m) do { if (!(c)) { fprintf(stderr, "FAIL: %s\n", (m)); failures++; } } while (0)

#define DIM 4

static void mkvec(float *v, int seed) {
    for (int i = 0; i < DIM; i++) v[i] = (float)(seed + 1) * (float)(i + 1);
}

static void cleanup(const char *db_path) {
    char p[600];
    remove(db_path);
    snprintf(p, sizeof(p), "%s.wal", db_path); remove(p);
    snprintf(p, sizeof(p), "%s.wal.ckptgen", db_path); remove(p);
    snprintf(p, sizeof(p), "%s.lock", db_path); remove(p);
    snprintf(p, sizeof(p), "%s.ids", db_path); remove(p);
}

static void test_slot_gap_replay(void) {
    char db_path[512], wal_path[600];
    gv_test_make_temp_path(db_path, sizeof(db_path), "gv_core_gap", ".gv");
    cleanup(db_path);
    snprintf(wal_path, sizeof(wal_path), "%s.wal", db_path);

    float a[DIM], b[DIM], c[DIM];
    mkvec(a, 0); mkvec(b, 1); mkvec(c, 2);
    GV_WAL *w = wal_open(wal_path, DIM, (uint32_t)GV_INDEX_TYPE_FLAT);
    CHECK(w != NULL, "open raw wal");
    if (w == NULL) return;
    CHECK(wal_append_insert_at(w, 0, a, DIM, NULL, NULL, 0) == 0, "log slot 0");
    CHECK(wal_append_insert_at(w, 2, b, DIM, NULL, NULL, 0) == 0, "log slot 2 (gap at 1)");
    const float *ins[1] = { c };
    uint64_t slots[1] = { 3 };
    uint64_t dels[1] = { 0 };
    CHECK(wal_append_txn_at(w, ins, slots, DIM, 1, dels, 1) == 0, "log txn (slot 3, delete 0)");
    wal_close(w);

    GV_Database *db = db_open(db_path, DIM, GV_INDEX_TYPE_FLAT);
    CHECK(db != NULL, "open replays the v4 log");
    if (db != NULL) {
        CHECK(database_is_deleted(db, 1) == 1, "gap slot replayed as a tombstone");
        CHECK(database_is_deleted(db, 0) == 1, "txn delete of slot 0 applied");
        const float *got = database_get_vector(db, 2);
        CHECK(got != NULL && memcmp(got, b, sizeof(b)) == 0, "slot 2 holds the slot-2 vector");
        got = database_get_vector(db, 3);
        CHECK(got != NULL && memcmp(got, c, sizeof(c)) == 0, "txn insert landed at slot 3");
        db_close(db);
    }
    cleanup(db_path);
}

static void test_invalid_delete_never_bricks(void) {
    char db_path[512], wal_path[600];
    gv_test_make_temp_path(db_path, sizeof(db_path), "gv_core_del", ".gv");
    cleanup(db_path);
    snprintf(wal_path, sizeof(wal_path), "%s.wal", db_path);

    GV_Database *db = db_open(db_path, DIM, GV_INDEX_TYPE_HNSW);
    CHECK(db != NULL, "open hnsw db");
    if (db == NULL) return;
    float v[DIM];
    for (int i = 0; i < 3; i++) { mkvec(v, i); CHECK(db_add_vector(db, v, DIM) == 0, "add"); }
    CHECK(db_delete_vector_by_index(db, 99) != 0, "delete of absent slot rejected");
    CHECK(db_delete_vector_by_index(db, 1) == 0, "delete slot 1");
    CHECK(db_delete_vector_by_index(db, 1) != 0, "second delete of slot 1 rejected");
    db_close(db);

    GV_WAL *w = wal_open(wal_path, DIM, (uint32_t)GV_INDEX_TYPE_HNSW);
    CHECK(w != NULL, "reopen raw wal");
    if (w != NULL) {
        CHECK(wal_append_delete(w, 99) == 0, "append legacy invalid delete");
        wal_close(w);
    }
    db = db_open(db_path, DIM, GV_INDEX_TYPE_HNSW);
    CHECK(db != NULL, "reopen succeeds despite invalid delete in log");
    if (db != NULL) {
        CHECK(database_live_count(db) == 2, "two live vectors after replay");
        CHECK(database_is_deleted(db, 1) == 1, "slot 1 still deleted");
        db_close(db);
    }
    cleanup(db_path);
}

static void test_export_keeps_wal(void) {
    char db_path[512], out_path[512];
    gv_test_make_temp_path(db_path, sizeof(db_path), "gv_core_exp", ".gv");
    gv_test_make_temp_path(out_path, sizeof(out_path), "gv_core_exp_out", ".gv");
    cleanup(db_path);
    cleanup(out_path);

    GV_Database *db = db_open(db_path, DIM, GV_INDEX_TYPE_FLAT);
    CHECK(db != NULL, "open flat db");
    if (db == NULL) return;
    float v[DIM];
    for (int i = 0; i < 3; i++) { mkvec(v, i); CHECK(db_add_vector(db, v, DIM) == 0, "add"); }
    CHECK(db_save(db, out_path) == 0, "export to another path");
    db_close(db);

    db = db_open(db_path, DIM, GV_INDEX_TYPE_FLAT);
    CHECK(db != NULL && database_live_count(db) == 3, "backing file recovers all rows from the WAL");
    if (db != NULL) db_close(db);
    GV_Database *exp = db_open(out_path, DIM, GV_INDEX_TYPE_FLAT);
    CHECK(exp != NULL && database_live_count(exp) == 3, "export holds all rows");
    if (exp != NULL) db_close(exp);
    cleanup(db_path);
    cleanup(out_path);
}

static void test_compaction_cosine_hnsw(void) {
    char db_path[512];
    gv_test_make_temp_path(db_path, sizeof(db_path), "gv_core_cmp", ".gv");
    cleanup(db_path);

    GV_HNSWConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.M = 8;
    cfg.efConstruction = 64;
    cfg.efSearch = 32;
    cfg.distance_type = GV_DISTANCE_COSINE;
    GV_Database *db = db_open_with_hnsw_config(db_path, DIM, GV_INDEX_TYPE_HNSW, &cfg);
    CHECK(db != NULL, "open cosine hnsw");
    if (db == NULL) return;
    float v[DIM];
    for (int i = 0; i < 20; i++) { mkvec(v, i); v[i % DIM] += 3.0f; CHECK(db_add_vector(db, v, DIM) == 0, "add"); }
    for (int i = 0; i < 5; i++) CHECK(db_delete_vector_by_index(db, (size_t)(i * 3)) == 0, "delete");
    CHECK(db_compact(db) == 0, "compact");
    CHECK(database_live_count(db) == 15, "15 rows after compaction");
    GV_HNSWConfig got;
    CHECK(gv_hnsw_get_config(db->hnsw_index, &got) == 0 && got.distance_type == GV_DISTANCE_COSINE,
          "rebuilt graph keeps the cosine metric");
    db_close(db);

    db = db_open(db_path, DIM, GV_INDEX_TYPE_HNSW);
    CHECK(db != NULL, "reopen after compaction");
    if (db != NULL) {
        CHECK(database_live_count(db) == 15, "compacted state persisted (no stale WAL replay)");
        GV_SearchResult r[4];
        mkvec(v, 1);
        int n = db_search(db, v, 4, r, GV_DISTANCE_COSINE);
        CHECK(n > 0, "search after reopen");
        for (int i = 0; i < n; i++) CHECK(r[i].id < 15, "result ids are renumbered");
        if (n > 0) gv_search_results_free(r, (size_t)n);
        db_close(db);
    }
    cleanup(db_path);
}

static void test_non_finite_rejected(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    CHECK(db != NULL, "open in-memory db");
    if (db == NULL) return;
    float ok[DIM] = {1, 2, 3, 4};
    float bad[DIM] = {1, NAN, 3, 4};
    float inf[DIM] = {1, 2, INFINITY, 4};
    CHECK(db_add_vector(db, ok, DIM) == 0, "finite vector accepted");
    CHECK(db_add_vector(db, bad, DIM) != 0, "NaN insert rejected");
    CHECK(db_add_vector_with_metadata(db, inf, DIM, "k", "v") != 0, "Inf insert rejected");
    CHECK(db_update_vector(db, 0, bad, DIM) != 0, "NaN update rejected");
    float batch[2 * DIM] = {1, 1, 1, 1, 1, 1, NAN, 1};
    CHECK(db_add_vectors(db, batch, 2, DIM) != 0, "batch with NaN rejected");
    CHECK(database_live_count(db) == 1, "nothing partial was inserted");
    db_close(db);
}

static void test_update_metadata_high_slot_after_delete(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    CHECK(db != NULL, "open flat");
    if (db == NULL) return;
    float v[DIM];
    for (int i = 0; i < 5; i++) { mkvec(v, i); CHECK(db_add_vector(db, v, DIM) == 0, "add"); }
    CHECK(db_delete_vector_by_index(db, 0) == 0 && db_delete_vector_by_index(db, 1) == 0, "delete 0,1");
    const char *k[1] = {"tag"}, *val[1] = {"x"};
    CHECK(db_update_vector_metadata(db, 4, k, val, 1) == 0, "update of high slot 4 after deletes");
    CHECK(db_update_vector_metadata(db, 1, k, val, 1) != 0, "update of deleted slot rejected");
    CHECK(db_update_vector_metadata(db, 5, k, val, 1) != 0, "update past the row store rejected");

    pthread_rwlock_wrlock(&db->rwlock);
    CHECK(db_update_vector_metadata_locked(db, 3, k, val, 1) == 0, "locked update");
    CHECK(db_delete_vector_by_index_locked(db, 3) == 0, "locked delete");
    CHECK(db_delete_vector_by_index_locked(db, 3) != 0, "locked double delete rejected");
    pthread_rwlock_unlock(&db->rwlock);
    CHECK(database_live_count(db) == 2, "two live rows remain");
    db_close(db);
}

/** @brief Insert 20, delete the even slots, compact, and check the rebuilt index answers. */
static void compact_and_check(GV_Database *db, const char *what) {
    float v[DIM];
    for (int i = 0; i < 20; i += 2) CHECK(db_delete_vector_by_index(db, (size_t)i) == 0, what);
    pthread_rwlock_wrlock(&db->rwlock);
    CHECK(db_compact_supported(db) == 1, what);
    CHECK(db_compact_soa_storage_locked(db) == 0, what);
    pthread_rwlock_unlock(&db->rwlock);
    CHECK(database_live_count(db) == 10, what);
    GV_SearchResult r[3];
    mkvec(v, 5);
    int n = db_search(db, v, 3, r, GV_DISTANCE_EUCLIDEAN);
    CHECK(n > 0, what);
    for (int i = 0; i < n; i++) CHECK(r[i].id < 10, what);
    if (n > 0) gv_search_results_free(r, (size_t)n);
}

static void test_compaction_flat_lsh_rabitq(void) {
    GV_IndexType types[3] = {GV_INDEX_TYPE_FLAT, GV_INDEX_TYPE_LSH, GV_INDEX_TYPE_RABITQ};
    float v[DIM];
    for (int t = 0; t < 3; t++) {
        GV_Database *db = db_open(NULL, DIM, types[t]);
        CHECK(db != NULL, "open in-memory");
        if (db == NULL) continue;
        for (int i = 0; i < 20; i++) { mkvec(v, i); CHECK(db_add_vector(db, v, DIM) == 0, "add"); }
        compact_and_check(db, "in-memory compaction");
        if (types[t] == GV_INDEX_TYPE_FLAT) {
            GV_FlatConfig fc;
            CHECK(flat_get_config(db->hnsw_index, &fc) == 0 && fc.use_simd == 1, "flat config kept");
        }
        db_close(db);

        char db_path[512];
        gv_test_make_temp_path(db_path, sizeof(db_path), "gv_core_cmp2", ".gv");
        cleanup(db_path);
        db = db_open(db_path, DIM, types[t]);
        CHECK(db != NULL, "open file db");
        if (db == NULL) continue;
        for (int i = 0; i < 20; i++) { mkvec(v, i); CHECK(db_add_vector(db, v, DIM) == 0, "add"); }
        CHECK(db_save(db, db_path) == 0, "save");
        db_close(db);
        db = db_open(db_path, DIM, types[t]);
        if (db == NULL) fprintf(stderr, "reopen failed for index type %d\n", (int)types[t]);
        CHECK(db != NULL, "reopen (index-owned rows)");
        if (db != NULL) {
            compact_and_check(db, "reloaded compaction");
            db_close(db);
            db = db_open(db_path, DIM, types[t]);
            CHECK(db != NULL && database_live_count(db) == 10, "compacted reload persisted");
            if (db != NULL) db_close(db);
        }
        cleanup(db_path);
    }
}

static void test_compaction_unsupported_noop(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_IVFFLAT);
    if (db == NULL) return;
    pthread_rwlock_rdlock(&db->rwlock);
    CHECK(db_compact_supported(db) == 0, "ivfflat compaction unsupported");
    pthread_rwlock_unlock(&db->rwlock);
    CHECK(db_compact(db) == 0, "db_compact is a no-op success");
    db_close(db);
}

static void test_latency_snapshot(void) {
    GV_Database *db = db_open(NULL, DIM, GV_INDEX_TYPE_FLAT);
    CHECK(db != NULL, "open");
    if (db == NULL) return;
    for (int i = 0; i < 7; i++) db_record_latency(db, (uint64_t)(i * 50), 0);
    GV_LatencyHistogram h;
    CHECK(db_latency_snapshot(db, 0, &h) == 0, "snapshot");
    CHECK(h.total_samples == 7, "all samples counted");
    uint64_t sum = 0;
    for (size_t i = 0; i < h.bucket_count; i++) sum += h.buckets[i];
    CHECK(sum == 7, "bucket counts add up");
    gv_free(h.buckets);
    gv_free(h.bucket_boundaries);
    db_close(db);
}

int main(void) {
    test_slot_gap_replay();
    test_invalid_delete_never_bricks();
    test_export_keeps_wal();
    test_compaction_cosine_hnsw();
    test_non_finite_rejected();
    test_update_metadata_high_slot_after_delete();
    test_compaction_flat_lsh_rabitq();
    test_compaction_unsupported_noop();
    test_latency_snapshot();
    if (failures == 0) printf("test_storage_core_regress: all passed\n");
    return failures ? 1 : 0;
}
