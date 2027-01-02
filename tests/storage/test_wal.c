#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <pthread.h>
#include <sys/stat.h>

#include "gigavector.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg)         \
    do {                          \
        if (!(cond)) {            \
            fprintf(stderr, "FAIL: %s\n", msg); \
            return -1;            \
        }                         \
    } while (0)

typedef struct {
    int *count;
} ReplayCtx;

static int on_insert_basic_cb(void *ctx, const float *data, size_t dimension,
                              const char *metadata_key, const char *metadata_value) {
    (void)data;
    (void)dimension;
    (void)metadata_key;
    (void)metadata_value;
    if (!ctx) return -1;
    ReplayCtx *rctx = (ReplayCtx *)ctx;
    if (!rctx->count) return -1;
    (*rctx->count)++;
    return 0;
}

static int on_insert_rich_cb(void *ctx, const float *data, size_t dimension,
                             const char *const *metadata_keys, const char *const *metadata_values,
                             size_t metadata_count) {
    (void)data;
    (void)dimension;
    (void)metadata_keys;
    (void)metadata_values;
    (void)metadata_count;
    if (!ctx) return -1;
    ReplayCtx *rctx = (ReplayCtx *)ctx;
    if (!rctx->count) return -1;
    (*rctx->count)++;
    return 0;
}

typedef struct { int ins; int del; } TxnReplayCtx;
static int txn_ins_cb(void *ctx, const float *d, size_t dim,
                      const char *const *k, const char *const *v, size_t n) {
    (void)d; (void)dim; (void)k; (void)v; (void)n;
    ((TxnReplayCtx *)ctx)->ins++;
    return 0;
}
static int txn_del_cb(void *ctx, size_t idx) {
    (void)idx;
    ((TxnReplayCtx *)ctx)->del++;
    return 0;
}

static int test_wal_txn_replay(void) {
    char wal_path[256];
    if (gv_test_make_temp_path(wal_path, sizeof(wal_path), "gv_wal_txn", ".wal") != 0) return 0;
    remove(wal_path);

    GV_WAL *wal = wal_open(wal_path, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(wal != NULL, "wal open");
    float a[4] = {1, 2, 3, 4}, b[4] = {5, 6, 7, 8};
    const float *ins[2] = {a, b};
    uint64_t dels[1] = {7};
    ASSERT(wal_append_txn(wal, ins, 4, 2, dels, 1) == 0, "append atomic txn record");
    wal_close(wal);

    TxnReplayCtx c = {0, 0};
    int rc = wal_replay_rich(wal_path, 4, txn_ins_cb, txn_del_cb, NULL, NULL, &c, GV_INDEX_TYPE_FLAT);
    ASSERT(rc == 0, "replay of txn record succeeds");
    ASSERT(c.ins == 2 && c.del == 1, "txn record applied all-or-nothing: 2 inserts + 1 delete");
    remove(wal_path);
    return 0;
}

static int test_wal_txn_crash_atomic(void) {
    char wal_path[256];
    if (gv_test_make_temp_path(wal_path, sizeof(wal_path), "gv_wal_txncrash", ".wal") != 0) return 0;
    remove(wal_path);

    GV_WAL *wal = wal_open(wal_path, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(wal != NULL, "wal open");
    float base[4] = {9, 9, 9, 9};
    ASSERT(wal_append_insert(wal, base, 4, NULL, NULL) == 0, "base insert");
    float a0[4] = {1, 0, 0, 0}, a1[4] = {0, 1, 0, 0};
    const float *insA[2] = {a0, a1};
    ASSERT(wal_append_txn(wal, insA, 4, 2, NULL, 0) == 0, "commit txn A");
    uint64_t size_after_a = wal_size(wal);
    float b0[4] = {0, 0, 1, 0}, b1[4] = {0, 0, 0, 1};
    const float *insB[2] = {b0, b1};
    ASSERT(wal_append_txn(wal, insB, 4, 2, NULL, 0) == 0, "commit txn B");
    uint64_t size_after_b = wal_size(wal);
    wal_close(wal);
    ASSERT(size_after_b > size_after_a, "txn B grew the log");

    long torn = (long)size_after_a + (long)((size_after_b - size_after_a) / 2);
    ASSERT(truncate(wal_path, torn) == 0, "truncate to a partial txn B");

    TxnReplayCtx c = {0, 0};
    int rc = wal_replay_rich(wal_path, 4, txn_ins_cb, txn_del_cb, NULL, NULL, &c, GV_INDEX_TYPE_FLAT);
    ASSERT(rc == 0, "replay succeeds despite torn trailing txn");
    ASSERT(c.ins == 3, "base + txn A applied; torn txn B discarded in full");
    remove(wal_path);
    return 0;
}

static int test_wal_open_close(void) {
    char wal_path[256];
    if (gv_test_make_temp_path(wal_path, sizeof(wal_path), "gv_wal_open", ".wal") != 0) return 0;
    remove(wal_path);

    GV_WAL *wal = wal_open(wal_path, 3, GV_INDEX_TYPE_KDTREE);
    ASSERT(wal != NULL, "wal open");

    wal_close(wal);
    remove(wal_path);
    return 0;
}

static int test_wal_append_insert(void) {
    char wal_path[256];
    if (gv_test_make_temp_path(wal_path, sizeof(wal_path), "gv_wal_insert", ".wal") != 0) return 0;
    remove(wal_path);

    GV_WAL *wal = wal_open(wal_path, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(wal != NULL, "wal open");

    float v[2] = {1.0f, 2.0f};
    ASSERT(wal_append_insert(wal, v, 2, "tag", "test") == 0, "append insert");
    ASSERT(wal_append_insert(wal, v, 2, NULL, NULL) == 0, "append insert without metadata");

    wal_close(wal);
    remove(wal_path);
    return 0;
}

static int test_wal_append_insert_rich(void) {
    char wal_path[256];
    if (gv_test_make_temp_path(wal_path, sizeof(wal_path), "gv_wal_rich", ".wal") != 0) return 0;
    remove(wal_path);

    GV_WAL *wal = wal_open(wal_path, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(wal != NULL, "wal open");

    float v[2] = {1.0f, 2.0f};
    const char *keys[] = {"tag", "owner", "source"};
    const char *values[] = {"a", "b", "demo"};

    ASSERT(wal_append_insert_rich(wal, v, 2, keys, values, 3) == 0, "append insert rich");

    wal_close(wal);
    remove(wal_path);
    return 0;
}

static int test_wal_append_delete(void) {
    char wal_path[256];
    if (gv_test_make_temp_path(wal_path, sizeof(wal_path), "gv_wal_delete", ".wal") != 0) return 0;
    remove(wal_path);

    GV_WAL *wal = wal_open(wal_path, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(wal != NULL, "wal open");

    ASSERT(wal_append_delete(wal, 0) == 0, "append delete");

    wal_close(wal);
    remove(wal_path);
    return 0;
}

static int test_wal_append_update(void) {
    char wal_path[256];
    if (gv_test_make_temp_path(wal_path, sizeof(wal_path), "gv_wal_update", ".wal") != 0) return 0;
    remove(wal_path);

    GV_WAL *wal = wal_open(wal_path, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(wal != NULL, "wal open");

    float v[2] = {10.0f, 20.0f};
    const char *keys[] = {"tag"};
    const char *values[] = {"updated"};

    ASSERT(wal_append_update(wal, 0, v, 2, keys, values, 1) == 0, "append update");

    wal_close(wal);
    remove(wal_path);
    return 0;
}

static int test_wal_truncate(void) {
    char wal_path[256];
    if (gv_test_make_temp_path(wal_path, sizeof(wal_path), "gv_wal_trunc", ".wal") != 0) return 0;
    remove(wal_path);

    GV_WAL *wal = wal_open(wal_path, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(wal != NULL, "wal open");

    float v[2] = {1.0f, 2.0f};
    ASSERT(wal_append_insert(wal, v, 2, NULL, NULL) == 0, "append insert");
    ASSERT(wal_truncate(wal) == 0, "truncate wal");

    wal_close(wal);
    remove(wal_path);
    return 0;
}

static int test_wal_reset(void) {
    char wal_path[256];
    if (gv_test_make_temp_path(wal_path, sizeof(wal_path), "gv_wal_reset", ".wal") != 0) return 0;
    remove(wal_path);

    GV_WAL *wal = wal_open(wal_path, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(wal != NULL, "wal open");

    float v[2] = {1.0f, 2.0f};
    ASSERT(wal_append_insert(wal, v, 2, NULL, NULL) == 0, "append insert");

    wal_close(wal);

    ASSERT(wal_reset(wal_path) == 0, "reset wal");

    remove(wal_path);
    return 0;
}

static int test_wal_dump(void) {
    char wal_path[256];
    if (gv_test_make_temp_path(wal_path, sizeof(wal_path), "gv_wal_dump", ".wal") != 0) return 0;
    remove(wal_path);

    GV_WAL *wal = wal_open(wal_path, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(wal != NULL, "wal open");

    float v[2] = {1.0f, 2.0f};
    ASSERT(wal_append_insert(wal, v, 2, "tag", "test") == 0, "append insert");

    wal_close(wal);

    FILE *out = fopen("/dev/null", "w");
    if (out != NULL) {
        int dump_result = wal_dump(wal_path, 2, GV_INDEX_TYPE_KDTREE, out);
        fclose(out);
        ASSERT(dump_result == 0, "wal dump succeeded");
    }

    remove(wal_path);
    return 0;
}

static int test_wal_replay(void) {
    char wal_path[256];
    if (gv_test_make_temp_path(wal_path, sizeof(wal_path), "gv_wal_replay", ".wal") != 0) return 0;
    remove(wal_path);

    GV_WAL *wal = wal_open(wal_path, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(wal != NULL, "wal open");

    float v[2] = {1.0f, 2.0f};
    ASSERT(wal_append_insert(wal, v, 2, "tag", "test") == 0, "append insert");

    wal_close(wal);

    int replay_count = 0;
    ReplayCtx ctx = { .count = &replay_count };

    int replay_result = wal_replay(wal_path, 2, on_insert_basic_cb, &ctx, GV_INDEX_TYPE_KDTREE);
    ASSERT(replay_result == 0, "wal replay succeeded");
    ASSERT(replay_count == 1, "replay count is 1");

    remove(wal_path);
    return 0;
}

static int test_wal_replay_rich(void) {
    char wal_path[256];
    if (gv_test_make_temp_path(wal_path, sizeof(wal_path), "gv_wal_replay_rich", ".wal") != 0) return 0;
    remove(wal_path);

    GV_WAL *wal = wal_open(wal_path, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(wal != NULL, "wal open");

    float v[2] = {1.0f, 2.0f};
    const char *keys[] = {"tag", "owner"};
    const char *values[] = {"a", "b"};
    ASSERT(wal_append_insert_rich(wal, v, 2, keys, values, 2) == 0, "append insert rich");

    wal_close(wal);

    int replay_count = 0;
    ReplayCtx ctx = { .count = &replay_count };

    ASSERT(wal_replay_rich(wal_path, 2, on_insert_rich_cb, NULL, NULL, NULL, &ctx,
                           GV_INDEX_TYPE_KDTREE) == 0,
           "wal replay rich succeeded");
    ASSERT(replay_count == 1, "replay count is 1");

    remove(wal_path);
    return 0;
}

static int test_wal_fsync_truncate_ordering(void) {
    char wal_path[256];
    if (gv_test_make_temp_path(wal_path, sizeof(wal_path), "gv_wal_ordering", ".wal") != 0) return 0;
    remove(wal_path);

    GV_WAL *wal = wal_open(wal_path, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(wal != NULL, "wal open");

    const int N = 6;
    for (int i = 0; i < N; i++) {
        float v[2] = {(float)i, (float)(i + 1)};
        ASSERT(wal_append_insert(wal, v, 2, "tag", "seed") == 0, "append insert");
    }
    wal_close(wal);

    int clean = 0;
    ReplayCtx cctx = { .count = &clean };
    ASSERT(wal_replay(wal_path, 2, on_insert_basic_cb, &cctx, GV_INDEX_TYPE_KDTREE) == 0,
           "clean replay ok");
    ASSERT(clean == N, "clean replay saw all records");

    long sz = gv_test_file_size(wal_path);
    ASSERT(sz > 8, "wal non-trivial");

    ASSERT(truncate(wal_path, sz - 5) == 0, "truncate mid-record");

    int torn = 0;
    ReplayCtx tctx = { .count = &torn };
    int rc = wal_replay(wal_path, 2, on_insert_basic_cb, &tctx, GV_INDEX_TYPE_KDTREE);
    ASSERT(rc == 0, "torn-tail replay recovers (no crash, defined result)");
    ASSERT(torn < N, "torn trailing record dropped on recovery");
    ASSERT(torn >= N - 1, "only the torn tail is dropped; durable prefix survives");

    remove(wal_path);
    return 0;
}

static int test_wal_size(void) {
    char wal_path[256];
    if (gv_test_make_temp_path(wal_path, sizeof(wal_path), "gv_wal_size", ".wal") != 0) return 0;
    remove(wal_path);

    GV_WAL *wal = wal_open(wal_path, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(wal != NULL, "wal open");
    uint64_t hdr = wal_size(wal);
    ASSERT(hdr > 0, "header-only size is non-zero");

    float v[2] = {1.0f, 2.0f};
    for (int i = 0; i < 20; i++) {
        ASSERT(wal_append_insert(wal, v, 2, NULL, NULL) == 0, "append insert");
    }
    uint64_t grown = wal_size(wal);
    ASSERT(grown > hdr, "wal_size grows with appends");

    ASSERT(wal_truncate(wal) == 0, "truncate");
    uint64_t after = wal_size(wal);
    ASSERT(after < grown, "wal_size shrinks after truncate");

    wal_close(wal);
    remove(wal_path);
    return 0;
}

static int test_db_wal_checkpoint(void) {
    char db_path[256], wal_path[256];
    if (gv_test_make_temp_path(db_path, sizeof(db_path), "gv_ckpt_db", ".bin") != 0) return 0;
    if (gv_test_make_temp_path(wal_path, sizeof(wal_path), "gv_ckpt", ".wal") != 0) return 0;
    remove(db_path); remove(wal_path);

    GV_Database *db = db_open(db_path, 2, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "db open");
    ASSERT(db_set_wal(db, wal_path) == 0, "set wal");

    float v[2];
    for (int i = 0; i < 50; i++) {
        v[0] = (float)i; v[1] = (float)(i + 1);
        ASSERT(db_add_vector(db, v, 2) == 0, "add vector");
    }
    long grown = gv_test_file_size(wal_path);
    ASSERT(grown > 0, "wal grew on disk");

    int ck = db_wal_checkpoint_if_needed(db, 1);
    ASSERT(ck == 1, "checkpoint ran when over threshold");
    long after = gv_test_file_size(wal_path);
    ASSERT(after >= 0 && after < grown, "wal shrank after checkpoint");

    ASSERT(db_wal_checkpoint_if_needed(db, (size_t)1 << 30) == 0, "no checkpoint below threshold");

    GV_SearchResult res[1];
    int n = db_search(db, v, 1, res, GV_DISTANCE_EUCLIDEAN);
    ASSERT(n == 1, "data survives checkpoint");
    gv_search_results_free(res, (size_t)(n > 0 ? n : 0));

    db_disable_wal(db);
    db_close(db);
    gv_test_remove_db(db_path);
    remove(wal_path);

    GV_Database *mem = db_open(NULL, 2, GV_INDEX_TYPE_FLAT);
    ASSERT(mem != NULL, "open in-memory db");
    ASSERT(db_wal_checkpoint(mem) == -1, "in-memory checkpoint is a no-op failure");
    ASSERT(db_wal_checkpoint_if_needed(mem, 1) == 0, "in-memory checkpoint_if_needed is 0");
    db_close(mem);
    return 0;
}

static int test_wal_in_database(void) {
    char db_path[256], wal_path[256];
    if (gv_test_make_temp_path(db_path, sizeof(db_path), "gv_wal_db", ".bin") != 0) return 0;
    if (gv_test_make_temp_path(wal_path, sizeof(wal_path), "gv_wal_db", ".wal") != 0) return 0;
    remove(db_path);
    remove(wal_path);

    GV_Database *db = db_open(db_path, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(db != NULL, "db open");

    ASSERT(db_set_wal(db, wal_path) == 0, "set wal");

    float v[2] = {1.0f, 2.0f};
    ASSERT(db_add_vector_with_metadata(db, v, 2, "tag", "test") == 0, "add vector");

    int dump_result = db_wal_dump(db, stdout);
    if (dump_result != 0) {
        db_disable_wal(db);
        db_close(db);
        gv_test_remove_db(db_path);
        remove(wal_path);
        return 0;
    }

    db_disable_wal(db);
    db_close(db);

    gv_test_remove_db(db_path);
    remove(wal_path);
    return 0;
}

#define GC_THREADS 8
#define GC_PER 200

typedef struct {
    GV_WAL *wal;
    pthread_mutex_t *lock;
    int fails;
} GroupCommitArg;

/** @brief Append under a writer lock, then settle the fsync outside it, like the database does. */
static void *group_commit_writer(void *p) {
    GroupCommitArg *a = (GroupCommitArg *)p;
    float v[2] = {1.0f, 2.0f};
    for (int i = 0; i < GC_PER; i++) {
        pthread_mutex_lock(a->lock);
        int r = wal_append_insert_deferred(a->wal, v, 2, NULL, NULL);
        pthread_mutex_unlock(a->lock);
        if (r < 0 || (r == 1 && wal_fsync_deferred(a->wal) != 0)) a->fails++;
    }
    return NULL;
}

static int test_wal_group_commit(void) {
    char wal_path[256];
    if (gv_test_make_temp_path(wal_path, sizeof(wal_path), "gv_wal_gc", ".wal") != 0) return 0;
    remove(wal_path);
    GV_WAL *wal = wal_open(wal_path, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(wal != NULL, "wal open");
    pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    pthread_t th[GC_THREADS];
    GroupCommitArg args[GC_THREADS];
    for (int t = 0; t < GC_THREADS; t++) {
        args[t] = (GroupCommitArg){ wal, &lock, 0 };
        ASSERT(pthread_create(&th[t], NULL, group_commit_writer, &args[t]) == 0, "spawn writer");
    }
    int fails = 0;
    for (int t = 0; t < GC_THREADS; t++) {
        pthread_join(th[t], NULL);
        fails += args[t].fails;
    }
    ASSERT(fails == 0, "every grouped append became durable");
    wal_close(wal);
    int n = 0;
    ReplayCtx ctx = { .count = &n };
    ASSERT(wal_replay_rich(wal_path, 2, on_insert_rich_cb, NULL, NULL, NULL, &ctx,
                           GV_INDEX_TYPE_KDTREE) == 0, "replay grouped log");
    ASSERT(n == GC_THREADS * GC_PER, "every grouped record replays");
    remove(wal_path);
    return 0;
}

static int test_wal_sync_period(void) {
    char wal_path[256];
    if (gv_test_make_temp_path(wal_path, sizeof(wal_path), "gv_wal_period", ".wal") != 0) return 0;
    remove(wal_path);
    GV_WAL *wal = wal_open(wal_path, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(wal != NULL, "wal open");
    ASSERT(wal_get_sync_period_ms(wal) == 0, "per-write durability by default");
    ASSERT(wal_set_sync_period_ms(wal, 2) == 0, "enable timed sync");
    ASSERT(wal_get_sync_period_ms(wal) == 2, "period reported");
    float v[2] = {1.0f, 2.0f};
    for (int i = 0; i < 100; i++) ASSERT(wal_append_insert(wal, v, 2, NULL, NULL) == 0, "timed append");
    ASSERT(wal_append_insert_deferred(wal, v, 2, NULL, NULL) == 0, "timed deferred append owes nothing");
    usleep(10000);
    ASSERT(wal_set_sync_period_ms(wal, 0) == 0, "back to per-write durability");
    ASSERT(wal_append_insert(wal, v, 2, NULL, NULL) == 0, "durable append");
    ASSERT(wal_set_sync_period_ms(wal, 1) == 0, "timed again before close");
    ASSERT(wal_append_insert(wal, v, 2, NULL, NULL) == 0, "timed append before close");
    wal_close(wal);
    int n = 0;
    ReplayCtx ctx = { .count = &n };
    ASSERT(wal_replay_rich(wal_path, 2, on_insert_rich_cb, NULL, NULL, NULL, &ctx,
                           GV_INDEX_TYPE_KDTREE) == 0, "replay timed log");
    ASSERT(n == 103, "close syncs records the timer had not reached");
    remove(wal_path);
    return 0;
}

typedef struct {
    GV_Database *db;
    int fails;
} DbWriterArg;

/** @brief Insert 100 vectors into a shared database. */
static void *db_period_writer(void *p) {
    DbWriterArg *a = (DbWriterArg *)p;
    float v[2] = {0.5f, 0.25f};
    for (int i = 0; i < 100; i++)
        if (db_add_vector(a->db, v, 2) != 0) a->fails++;
    return NULL;
}

static int test_db_wal_sync_period(void) {
    char db_path[256];
    if (gv_test_make_temp_path(db_path, sizeof(db_path), "gv_wal_dbperiod", ".bin") != 0) return 0;
    gv_test_remove_db(db_path);
    for (unsigned ms = 0; ms <= 5; ms += 5) {
        GV_Database *db = db_open(db_path, 2, GV_INDEX_TYPE_FLAT);
        ASSERT(db != NULL, "db open");
        ASSERT(db_set_wal_sync_period_ms(db, ms) == 0, "set sync period");
        pthread_t th[4];
        DbWriterArg args[4];
        for (int t = 0; t < 4; t++) {
            args[t] = (DbWriterArg){ db, 0 };
            ASSERT(pthread_create(&th[t], NULL, db_period_writer, &args[t]) == 0, "spawn db writer");
        }
        int fails = 0;
        for (int t = 0; t < 4; t++) {
            pthread_join(th[t], NULL);
            fails += args[t].fails;
        }
        ASSERT(fails == 0, "concurrent inserts succeed");
        db_close(db);
    }
    GV_Database *db = db_open(db_path, 2, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "db reopen");
    ASSERT(database_count(db) == 800, "both rounds replay from the WAL");
    db_close(db);
    gv_test_remove_db(db_path);
    return 0;
}

#ifndef _WIN32
/** @brief Set the durable-prefix mark of a v6 log header, as a power loss before later syncs would. */
static int set_durable_mark(const char *path, uint64_t end) {
    FILE *f = fopen(path, "r+b");
    if (f == NULL) return -1;
    unsigned char le[8];
    for (int i = 0; i < 8; i++) le[i] = (unsigned char)(end >> (8 * i));
    int rc = (fseek(f, 24, SEEK_SET) == 0 && fwrite(le, 1, 8, f) == 8) ? 0 : -1;
    fclose(f);
    return rc;
}

/** @brief Replay @p path and return its insert count, or -1 when replay refuses the log. */
static int replay_count(const char *path) {
    int n = 0;
    ReplayCtx ctx = { .count = &n };
    if (wal_replay_rich(path, 2, on_insert_rich_cb, NULL, NULL, NULL, &ctx, GV_INDEX_TYPE_KDTREE) != 0)
        return -1;
    return n;
}

/** @brief Write four synced records and report the offset where each starts. */
static int write_four(const char *path, uint64_t at[5]) {
    remove(path);
    GV_WAL *wal = wal_open(path, 2, GV_INDEX_TYPE_KDTREE);
    if (wal == NULL) return -1;
    float v[2] = {1.0f, 2.0f};
    for (int i = 0; i < 4; i++) {
        at[i] = wal_size(wal);
        if (wal_append_insert(wal, v, 2, NULL, NULL) != 0) return -1;
    }
    at[4] = wal_size(wal);
    wal_close(wal);
    return 0;
}

static int test_wal_prealloc_recovery(void) {
    char p[256];
    if (gv_test_make_temp_path(p, sizeof(p), "gv_wal_prealloc", ".wal") != 0) return 0;
    uint64_t at[5];

    ASSERT(write_four(p, at) == 0, "write four records");
    struct stat st;
    ASSERT(stat(p, &st) == 0 && (uint64_t)st.st_size > at[4], "log is zero-filled past its records");
    ASSERT(replay_count(p) == 4, "clean preallocated log replays every record");

    ASSERT(write_four(p, at) == 0, "rewrite");
    ASSERT(gv_test_flip_byte(p, (long)at[3] + 6, 0x5A) == 0, "tear the last record");
    ASSERT(replay_count(p) == 3, "torn record past the durable mark is dropped");

    ASSERT(write_four(p, at) == 0, "rewrite");
    ASSERT(gv_test_flip_byte(p, (long)at[2] + 6, 0x5A) == 0, "tear the third record, keep the fourth");
    ASSERT(replay_count(p) == -1, "a tear the header marks durable is corruption");
    ASSERT(set_durable_mark(p, at[2]) == 0, "power loss before the third sync");
    GV_WAL *wal = wal_open(p, 2, GV_INDEX_TYPE_KDTREE);
    ASSERT(wal != NULL, "open settles the torn tail");
    float v[2] = {3.0f, 4.0f};
    ASSERT(wal_append_insert(wal, v, 2, NULL, NULL) == 0, "append after settling");
    wal_close(wal);
    ASSERT(replay_count(p) == 3, "unacknowledged record after the tear never comes back");

    ASSERT(write_four(p, at) == 0, "rewrite");
    ASSERT(gv_test_flip_byte(p, (long)at[0] + 6, 0x5A) == 0, "corrupt the first record");
    ASSERT(replay_count(p) == -1, "corruption inside the durable prefix is refused");
    ASSERT(wal_open(p, 2, GV_INDEX_TYPE_KDTREE) == NULL, "open refuses it too");
    remove(p);
    return 0;
}
#endif

/** @brief Sum each replayed row and the length of its first metadata value. */
static int on_insert_sum_cb(void *ctx, const float *data, size_t dimension, const char *const *keys,
                            const char *const *values, size_t count) {
    double *sum = (double *)ctx;
    (void)keys;
    for (size_t i = 0; i < dimension; i++) *sum += data[i];
    if (count > 0) *sum += (double)strlen(values[0]);
    return 0;
}

/** @brief Records that straddle, fill and exceed the 1 MiB read window all replay, and the log still takes appends. */
static int test_wal_replay_large(void) {
    char p[256];
    if (gv_test_make_temp_path(p, sizeof(p), "gv_wal_large", ".wal") != 0) return 0;
    enum { DIM = 16, ROWS = 6000, LONG = 1000000 };
    char *text = (char *)malloc(LONG + 1);
    ASSERT(text != NULL, "alloc");
    memset(text, 'x', LONG);
    text[LONG] = '\0';
    double want = 0.0, got = 0.0;
    for (int part = 0; part < 2; part++) {
        GV_WAL *wal = wal_open(p, DIM, GV_INDEX_TYPE_FLAT);
        ASSERT(wal != NULL, "open");
        for (int i = 0; i < ROWS; i++) {
            float v[DIM];
            for (int j = 0; j < DIM; j++) want += v[j] = (float)((i * 7 + j + part) % 101);
            const char *keys[] = {"a", "b", "c"}, *values[] = {text, text, text};
            size_t pairs = i % 2500 == 17 ? 3 : 0;
            if (pairs > 0) want += LONG;
            ASSERT(wal_append_insert_rich_deferred(wal, v, DIM, keys, values, pairs) >= 0, "append");
        }
        ASSERT(wal_fsync_deferred(wal) == 0, "sync");
        wal_close(wal);
    }
    ASSERT(wal_count_entries(p) == 2 * ROWS, "every record is counted");
    ASSERT(wal_replay_rich(p, DIM, on_insert_sum_cb, NULL, NULL, NULL, &got, GV_INDEX_TYPE_FLAT) == 0, "replay");
    ASSERT(got == want, "every value comes back");
    free(text);
    remove(p);
    return 0;
}

/** @brief Append inserts numbered @p from up to @p to, each with a different record length. */
static int append_numbered(GV_WAL *wal, int from, int to) {
    char text[32];
    for (int i = from; i < to; i++) {
        float v[2] = {(float)i, 0.5f};
        snprintf(text, sizeof(text), "%.*s", i % 29, "abcdefghijklmnopqrstuvwxyzabcd");
        if (wal_append_insert(wal, v, 2, "k", text) != 0) return -1;
    }
    return 0;
}

/** @brief Count the positions in [@p from, @p to) that read back as the insert of that number. */
static int count_numbered(const char *path, int from, int to) {
    int good = 0;
    for (int i = from; i < to; i++) {
        uint8_t type = 0, *rec = NULL;
        size_t len = 0;
        float got = -1.0f;
        if (wal_read_position(path, (uint64_t)i, &type, &rec, &len) != 0) continue;
        if (len > 9) memcpy(&got, rec + 5, sizeof(got));
        good += got == (float)i && len == (size_t)(30 + i % 29);
        gv_free(rec);
    }
    return good;
}

/** @brief Every entry reads back across rotations, a reopen, a dropped segment and a truncate. */
static int test_wal_read_across_rotation(void) {
    char p[256], seg[300];
    if (gv_test_make_temp_path(p, sizeof(p), "gv_wal_rotate", ".wal") != 0) return 0;
    GV_WAL *wal = wal_open(p, 2, GV_INDEX_TYPE_FLAT);
    ASSERT(wal != NULL, "open");
    wal_set_sync_interval(wal, 1000);
    ASSERT(append_numbered(wal, 0, 100) == 0 && count_numbered(p, 0, 100) == 100, "live log reads");
    ASSERT(wal_rotate_prepare(wal) == 0 && wal_rotate(wal) == 0, "rotate");
    ASSERT(append_numbered(wal, 100, 150) == 0 && count_numbered(p, 0, 150) == 150, "sealed and live logs read");
    ASSERT(wal_rotate_prepare(wal) == 0 && wal_rotate(wal) == 0, "rotate again");
    ASSERT(append_numbered(wal, 150, 170) == 0 && count_numbered(p, 100, 170) == 70, "the newer sealed log reads");
    ASSERT(wal_segment_path(p, 0, seg, sizeof(seg)) == 0 && wal_count_entries(seg) == 100, "the older one is counted");
    wal_close(wal);

    wal = wal_open(p, 2, GV_INDEX_TYPE_FLAT);
    ASSERT(wal != NULL && count_numbered(p, 100, 170) == 70, "both logs read after a reopen");
    wal_drop_segments(p, 1);
    ASSERT(wal_count_entries(seg) == 0 && count_numbered(p, 100, 170) == 70, "dropping the older log keeps the newer");
    wal_drop_segments(p, 2);
    ASSERT(wal_segment_path(p, 1, seg, sizeof(seg)) == 0 && wal_count_entries(seg) == 0, "a dropped log has no entries");
    ASSERT(count_numbered(p, 100, 170) == 20, "only the live log is left");
    ASSERT(wal_rotate_prepare(wal) == 0 && wal_rotate(wal) == 0 && count_numbered(p, 150, 170) == 20, "sealed log reads");
    ASSERT(wal_truncate_gen(wal, 9) == 0 && wal_count_entries(p) == 0, "truncate");
    ASSERT(append_numbered(wal, 170, 180) == 0 && count_numbered(p, 170, 180) == 10, "reads after a truncate");
    wal_close(wal);
    wal_drop_segments(p, 3);
    remove(p);
    return 0;
}

int main(void) {
    int rc = 0;
    rc |= test_wal_replay_large();
    rc |= test_wal_read_across_rotation();
    rc |= test_wal_open_close();
    rc |= test_wal_append_insert();
    rc |= test_wal_append_insert_rich();
    rc |= test_wal_append_delete();
    rc |= test_wal_append_update();
    rc |= test_wal_truncate();
    rc |= test_wal_reset();
    rc |= test_wal_dump();
    rc |= test_wal_replay();
    rc |= test_wal_replay_rich();
    rc |= test_wal_fsync_truncate_ordering();
    rc |= test_wal_size();
    rc |= test_db_wal_checkpoint();
    rc |= test_wal_txn_replay();
    rc |= test_wal_txn_crash_atomic();
    rc |= test_wal_in_database();
    rc |= test_wal_group_commit();
    rc |= test_wal_sync_period();
    rc |= test_db_wal_sync_period();
#ifndef _WIN32
    rc |= test_wal_prealloc_recovery();
#endif
    return rc;
}
