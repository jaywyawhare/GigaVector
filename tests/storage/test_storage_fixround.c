#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "storage/database.h"
#include "storage/transaction.h"
#include "storage/db_index_ops.h"
#include "admin/cdc.h"
#include "../test_tmp.h"

static int failures = 0;
#define ASSERT(c, m) do { if (!(c)) { printf("FAIL: %s\n", (m)); failures++; } \
                          else { printf("ok: %s\n", (m)); } } while (0)

#define D 4

static void vec(float *v, int seed) {
    for (int i = 0; i < D; i++) v[i] = (float)(seed * 10 + i + 1);
}

static int has_id(const GV_SearchResult *r, int n, size_t id) {
    for (int i = 0; i < n; i++) if (r[i].id == id) return 1;
    return 0;
}

/** Post-checkpoint WAL records must survive without the legacy .ckptgen sidecar. */
static void test_wal_gen_in_header(void) {
    char path[256], wal[300], cp[256], cpwal[300];
    gv_test_make_temp_path(path, sizeof(path), "gv_fix_gen", ".db");
    gv_test_make_temp_path(cp, sizeof(cp), "gv_fix_gen_copy", ".db");
    gv_test_remove_db(path);
    gv_test_remove_db(cp);
    snprintf(wal, sizeof(wal), "%s.wal", path);
    snprintf(cpwal, sizeof(cpwal), "%s.wal", cp);

    GV_Database *db = db_open(path, D, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "gen: open");
    if (!db) return;
    float v[D];
    for (int i = 0; i < 10; i++) { vec(v, i); ASSERT(db_add_vector(db, v, D) == 0, "add"); }
    ASSERT(db_save(db, NULL) == 0, "gen: checkpoint");
    for (int i = 10; i < 15; i++) { vec(v, i); ASSERT(db_add_vector(db, v, D) == 0, "add"); }
    ASSERT(gv_test_copy_file(path, cp) == 0 && gv_test_copy_file(wal, cpwal) == 0, "gen: copy snapshot + WAL (no sidecar)");
    db_close(db);

    GV_Database *db2 = db_open(cp, D, GV_INDEX_TYPE_FLAT);
    ASSERT(db2 != NULL && database_count(db2) == 15, "gen: post-checkpoint WAL records replayed");
    if (db2) db_close(db2);
    gv_test_remove_db(path);
    gv_test_remove_db(cp);
}

/** A txn delete GC cannot reclaim stays deleted after save+reopen without hard-deleting visible rows. */
static void test_txn_delete_survives_checkpoint(void) {
    char path[256];
    gv_test_make_temp_path(path, sizeof(path), "gv_fix_txn", ".db");
    gv_test_remove_db(path);
    GV_Database *db = db_open(path, D, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "txn: open");
    if (!db) return;
    float v[D];
    for (int i = 0; i < 3; i++) { vec(v, i); ASSERT(db_add_vector(db, v, D) == 0, "add"); }

    GV_DBTxn *old = db_begin(db);
    GV_DBTxn *t = db_begin(db);
    ASSERT(db_txn_delete(t, 1) == 0, "txn: stage delete of row 1");
    ASSERT(db_commit(t) == GV_TXN_OK, "txn: commit");
    ASSERT(db_save(db, NULL) == 0, "txn: checkpoint with an older snapshot open");

    GV_SearchResult res[4];
    vec(v, 1);
    int n = db_txn_search(old, v, 3, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n > 0 && has_id(res, n, 1), "txn: older snapshot still sees row 1 after db_save");
    gv_search_results_free(res, n > 0 ? (size_t)n : 0);
    db_rollback(old);
    db_close(db);

    GV_Database *db2 = db_open(path, D, GV_INDEX_TYPE_FLAT);
    ASSERT(db2 != NULL, "txn: reopen");
    if (db2) {
        n = db_search(db2, v, 3, res, GV_DISTANCE_EUCLIDEAN);
        ASSERT(n >= 0 && !has_id(res, n, 1), "txn: committed delete not resurrected by reopen");
        gv_search_results_free(res, n > 0 ? (size_t)n : 0);
        db_close(db2);
    }
    gv_test_remove_db(path);
}

/** A staged delete refers to pre-compaction slot ids; commit after a compaction must conflict. */
static void test_commit_after_compaction_conflicts(void) {
    GV_Database *db = db_open(NULL, D, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "epoch: open");
    if (!db) return;
    float v[D];
    for (int i = 0; i < 10; i++) { vec(v, i); ASSERT(db_add_vector(db, v, D) == 0, "add"); }
    for (size_t i = 0; i < 5; i++) (void)db_delete_vector_by_index(db, i);
    uint64_t e0 = db_compaction_epoch(db);
    GV_DBTxn *t = db_begin(db);
    ASSERT(db_txn_delete(t, 9) == 0, "epoch: stage delete of slot 9");
    ASSERT(db_compact(db) == 0, "epoch: compact");
    ASSERT(db_compaction_epoch(db) != e0, "epoch: compaction bumped the epoch");
    ASSERT(db_commit(t) == GV_TXN_CONFLICT, "epoch: commit across a compaction conflicts");
    db_close(db);
}

/** FLAT rows keep their metadata index after reopen, so filtered search still matches. */
static void test_flat_filter_after_reopen(void) {
    char path[256];
    gv_test_make_temp_path(path, sizeof(path), "gv_fix_flat", ".db");
    gv_test_remove_db(path);
    GV_Database *db = db_open(path, D, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "flat: open");
    if (!db) return;
    float v[D];
    vec(v, 1);
    (void)db_add_vector_with_metadata(db, v, D, "color", "red");
    vec(v, 2);
    (void)db_add_vector_with_metadata(db, v, D, "color", "blue");
    ASSERT(db_save(db, NULL) == 0, "flat: save");
    db_close(db);

    GV_Database *db2 = db_open(path, D, GV_INDEX_TYPE_FLAT);
    ASSERT(db2 != NULL, "flat: reopen");
    if (db2) {
        GV_SearchResult res[2];
        int n = db_search_filtered(db2, v, 2, res, GV_DISTANCE_EUCLIDEAN, "color", "red");
        ASSERT(n == 1 && res[0].id == 0, "flat: filtered search after reopen finds the red row");
        gv_search_results_free(res, n > 0 ? (size_t)n : 0);
        db_close(db2);
    }
    gv_test_remove_db(path);
}

/** A second handle on the same file in one process is refused. */
static void test_single_open_per_process(void) {
    char path[256];
    gv_test_make_temp_path(path, sizeof(path), "gv_fix_lock", ".db");
    gv_test_remove_db(path);
    GV_Database *a = db_open(path, D, GV_INDEX_TYPE_FLAT);
    ASSERT(a != NULL, "lock: first open");
    GV_Database *b = db_open(path, D, GV_INDEX_TYPE_FLAT);
    ASSERT(b == NULL, "lock: second open of the same path fails");
    if (b) db_close(b);
    if (a) db_close(a);
    GV_Database *c = db_open(path, D, GV_INDEX_TYPE_FLAT);
    ASSERT(c != NULL, "lock: reopen after close succeeds");
    if (c) db_close(c);
    gv_test_remove_db(path);
}

/** Reserved sequences become visible strictly in order, and db events arrive in apply order. */
static void test_cdc_order(void) {
    GV_CDCStream *s = cdc_create(NULL);
    ASSERT(s != NULL, "cdc: create");
    if (!s) return;
    uint64_t s1 = cdc_reserve(s), s2 = cdc_reserve(s);
    GV_CDCEvent ev;
    memset(&ev, 0, sizeof(ev));
    ev.type = GV_CDC_INSERT;
    ev.vector_index = 2;
    ASSERT(cdc_publish_reserved(s, s2, &ev) == 0, "cdc: publish later sequence first");
    GV_CDCCursor cur = cdc_cursor_from_sequence(1);
    GV_CDCEvent out[8];
    ASSERT(cdc_poll(s, &cur, out, 8) == 0, "cdc: later sequence hidden until the gap fills");
    ev.vector_index = 1;
    ASSERT(cdc_publish_reserved(s, s1, &ev) == 0, "cdc: publish earlier sequence");
    int n = cdc_poll(s, &cur, out, 8);
    ASSERT(n == 2 && out[0].vector_index == 1 && out[1].vector_index == 2, "cdc: both visible in order");
    cdc_free_events(out, n > 0 ? (size_t)n : 0);

    GV_Database *db = db_open(NULL, D, GV_INDEX_TYPE_FLAT);
    db_set_cdc_stream(db, s);
    float v[D];
    vec(v, 1);
    ASSERT(db_add_vector(db, v, D) == 0, "add");
    vec(v, 2);
    (void)db_update_vector(db, 0, v, D);
    (void)db_delete_vector_by_index(db, 0);
    n = cdc_poll(s, &cur, out, 8);
    ASSERT(n == 3 && out[0].type == GV_CDC_INSERT && out[1].type == GV_CDC_UPDATE &&
           out[2].type == GV_CDC_DELETE && out[0].sequence_number < out[1].sequence_number &&
           out[1].sequence_number < out[2].sequence_number, "cdc: insert, update, delete in order");
    cdc_free_events(out, n > 0 ? (size_t)n : 0);
    db_set_cdc_stream(db, NULL);
    db_close(db);
    cdc_destroy(s);
}

/** db_search_batch_ids reports per-query hit counts without materializing vectors. */
static void test_batch_ids(void) {
    GV_Database *db = db_open(NULL, D, GV_INDEX_TYPE_FLAT);
    float v[D];
    for (int i = 0; i < 5; i++) { vec(v, i); ASSERT(db_add_vector(db, v, D) == 0, "add"); }
    float q[2 * D];
    vec(q, 0);
    vec(q + D, 4);
    GV_SearchResult res[6];
    int counts[2] = { -1, -1 };
    int total = db_search_batch_ids(db, q, 2, 3, res, GV_DISTANCE_EUCLIDEAN, counts);
    ASSERT(total == 6 && counts[0] == 3 && counts[1] == 3, "batch ids: per-query counts");
    ASSERT(res[0].id == 0 && res[3].id == 4 && res[0].vector == NULL, "batch ids: ids only, nearest first");
    GV_SearchResult rr[8];
    int rn = db_range_search_ids(db, q, 1.0f, rr, 8, GV_DISTANCE_EUCLIDEAN);
    ASSERT(rn == 1 && rr[0].id == 0 && rr[0].vector == NULL, "range ids: ids only");
    db_close(db);
}

/** @brief 1 when a batch of @p nq queries returns exactly what single searches return. */
static int batch_matches_single(GV_Database *db, const float *q, size_t nq, size_t k, GV_DistanceType metric) {
    GV_SearchResult *batch = (GV_SearchResult *)calloc(nq * k, sizeof(*batch));
    GV_SearchResult *one = (GV_SearchResult *)calloc(k, sizeof(*one));
    int same = batch && one && db_search_batch(db, q, nq, k, batch, metric) == (int)(nq * k);
    for (size_t i = 0; same && i < nq; i++) {
        int n = db_search(db, q + i * D, k, one, metric);
        for (int j = 0; j < (int)k; j++) {
            const GV_SearchResult *b = &batch[i * k + (size_t)j];
            int tied = n > 1 && one[0].distance == one[n - 1].distance;
            same &= j < n ? (tied || b->id == one[j].id) && fabsf(b->distance - one[j].distance) < 1e-4f &&
                                b->vector != NULL &&
                                (tied || memcmp(b->vector->data, one[j].vector->data, D * sizeof(float)) == 0)
                          : b->vector == NULL;
        }
        gv_search_results_free(one, n > 0 ? (size_t)n : 0);
    }
    if (batch) gv_search_results_free(batch, nq * k);
    free(batch);
    free(one);
    return same;
}

/** A batch over a scanned index answers like single searches: many tasks, deleted rows, more hits than rows. */
static void test_batch_scan(void) {
    enum { N = 5000, NQ = 300 };
    float *rows = (float *)malloc((N + NQ) * D * sizeof(float));
    ASSERT(rows != NULL, "batch scan: rows");
    srand(3);
    for (size_t i = 0; i < (N + NQ) * D; i++) rows[i] = (float)rand() / (float)RAND_MAX - 0.4f;
    memset(rows + N * D, 0, D * sizeof(float));
    GV_IndexType types[] = { GV_INDEX_TYPE_FLAT, GV_INDEX_TYPE_HNSW };
    for (int t = 0; t < 2; t++) {
        GV_Database *db = db_open(NULL, D, types[t]);
        if (t == 1) db_set_force_exact_search(db, 1);
        ASSERT(batch_matches_single(db, rows + N * D, 3, 4, GV_DISTANCE_EUCLIDEAN), "batch scan: empty db");
        ASSERT(db_add_vectors(db, rows, 6, D) == 0, "batch scan: first rows");
        ASSERT(batch_matches_single(db, rows + N * D, 3, 9, GV_DISTANCE_EUCLIDEAN), "batch scan: k over the row count");
        ASSERT(db_add_vectors(db, rows + 6 * D, N - 6, D) == 0, "batch scan: rows");
        for (size_t i = 0; i < N; i += 7) ASSERT(db_delete_vector_by_index(db, i) == 0, "batch scan: delete");
        ASSERT(batch_matches_single(db, rows + N * D, NQ, 10, GV_DISTANCE_EUCLIDEAN), "batch scan: euclidean");
        ASSERT(batch_matches_single(db, rows + N * D, NQ, 10, GV_DISTANCE_COSINE), "batch scan: cosine");
        ASSERT(batch_matches_single(db, rows + N * D, 1, 10, GV_DISTANCE_DOT_PRODUCT), "batch scan: dot");
        db_close(db);
    }
    free(rows);
}

/** Training an index that already holds rows and has no retrain support is rejected. */
static void test_train_populated_rejected(void) {
    GV_Database *db = db_open(NULL, D, GV_INDEX_TYPE_PQ);
    if (!db) return;
    float data[256 * D];
    for (int i = 0; i < 256 * D; i++) data[i] = (float)((i * 37) % 101) / 10.0f;
    if (db_pq_train(db, data, 256, D) != 0) {
        printf("skip: PQ default config not trainable at D=%d\n", D);
        db_close(db);
        return;
    }
    ASSERT(db_add_vector(db, data, D) == 0, "train: insert after training");
    ASSERT(db_pq_train(db, data, 256, D) == -1, "train: retraining a populated PQ index is rejected");
    db_close(db);
}

int main(void) {
    test_wal_gen_in_header();
    test_txn_delete_survives_checkpoint();
    test_commit_after_compaction_conflicts();
    test_flat_filter_after_reopen();
    test_single_open_per_process();
    test_cdc_order();
    test_batch_ids();
    test_batch_scan();
    test_train_populated_rejected();
    if (failures == 0) printf("test_storage_fixround: all passed\n");
    return failures == 0 ? 0 : 1;
}
