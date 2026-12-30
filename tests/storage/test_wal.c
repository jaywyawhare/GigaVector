#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <pthread.h>
#include <sys/stat.h>
#ifndef _WIN32
#include <fcntl.h>
#endif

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

#ifndef _WIN32
/** @brief Write @p n synced inserts and close the log. */
static int write_n_inserts(const char *path, int n) {
    GV_WAL *wal;
    remove(path);
    wal = wal_open(path, 2, GV_INDEX_TYPE_KDTREE);
    if (wal == NULL) return -1;
    for (int i = 0; i < n; i++) {
        float v[2] = {(float)i, (float)(i + 1)};
        if (wal_append_insert(wal, v, 2, NULL, NULL) != 0) {
            wal_close(wal);
            return -1;
        }
    }
    wal_close(wal);
    return 0;
}

/** @brief Write @p n inserts whose first and last records stay put and whose middle records use @p middle_base. */
static int write_n_middle_tags(const char *path, int n, int middle_base) {
    GV_WAL *wal;
    remove(path);
    wal = wal_open(path, 2, GV_INDEX_TYPE_KDTREE);
    if (wal == NULL) return -1;
    for (int i = 0; i < n; i++) {
        int tag = (i == 0 || i == n - 1) ? i : middle_base + i;
        float v[2] = {(float)tag, (float)i};
        if (wal_append_insert(wal, v, 2, NULL, NULL) != 0) {
            wal_close(wal);
            return -1;
        }
    }
    wal_close(wal);
    return 0;
}

/** @brief Write @p n dim-32 inserts with @p meta_len metadata bytes, optionally splitting record 1. */
static int write_n_dim32_meta(const char *path, int n, int meta_len, int split_record1) {
    GV_WAL *wal;
    float v[32];
    char *meta, *half;
    int i, j;

    remove(path);
    meta = (char *)malloc((size_t)meta_len + 1);
    half = (char *)malloc(26);
    if (meta == NULL || half == NULL) {
        free(meta);
        free(half);
        return -1;
    }
    memset(meta, 'm', (size_t)meta_len);
    meta[meta_len] = '\0';
    memset(half, 's', 25);
    half[25] = '\0';
    wal = wal_open(path, 32, GV_INDEX_TYPE_KDTREE);
    if (wal == NULL) {
        free(meta);
        free(half);
        return -1;
    }
    for (i = 0; i < n; i++) {
        for (j = 0; j < 32; j++) v[j] = (float)(i * 3 + j);
        if (split_record1 && i == 1) {
            if (wal_append_insert(wal, v, 32, "k", half) != 0 ||
                wal_append_insert(wal, v, 32, "k", half) != 0) {
                wal_close(wal);
                free(meta);
                free(half);
                return -1;
            }
            continue;
        }
        if (wal_append_insert(wal, v, 32, "k", meta) != 0) {
            wal_close(wal);
            free(meta);
            free(half);
            return -1;
        }
    }
    wal_close(wal);
    free(meta);
    free(half);
    return 0;
}

/** @brief Write four inserts whose middle metadata lengths are @p a and @p b. */
static int write_middle_meta(const char *path, const char *a, const char *b) {
    GV_WAL *wal;
    float v[2] = {1.0f, 2.0f};
    remove(path);
    wal = wal_open(path, 2, GV_INDEX_TYPE_KDTREE);
    if (wal == NULL) return -1;
    if (wal_append_insert(wal, v, 2, NULL, NULL) != 0 ||
        wal_append_insert(wal, v, 2, "k", a) != 0 ||
        wal_append_insert(wal, v, 2, "k", b) != 0 ||
        wal_append_insert(wal, v, 2, NULL, NULL) != 0) {
        wal_close(wal);
        return -1;
    }
    wal_close(wal);
    return 0;
}

/** @brief Replace the bytes of @p dst with those of @p src without changing the inode. */
static int overwrite_inplace(const char *dst, const char *src) {
    FILE *in = fopen(src, "rb");
    int fd;
    uint8_t buf[65536];
    size_t n, total = 0;
    if (in == NULL) return -1;
    fd = open(dst, O_WRONLY);
    if (fd < 0) {
        fclose(in);
        return -1;
    }
    while ((n = fread(buf, 1, sizeof(buf), in)) > 0) {
        size_t at = 0;
        while (at < n) {
            ssize_t w = write(fd, buf + at, n - at);
            if (w <= 0) {
                close(fd);
                fclose(in);
                return -1;
            }
            at += (size_t)w;
        }
        total += n;
    }
    close(fd);
    fclose(in);
    return total > 0 ? 0 : -1;
}

/** @brief Closed-WAL cache rebuilds after an in-place rewrite that keeps size, inode and mtime. */
static int test_wal_closed_overwrite_mtime(void) {
    char p[256], other[280];
    struct stat before, after;
    struct timespec ts[2];
    uint8_t type = 0, *rec = NULL;
    size_t len = 0;

    if (gv_test_make_temp_path(p, sizeof(p), "gv_wal_closed", ".wal") != 0) return 0;
    snprintf(other, sizeof(other), "%s.40", p);
    ASSERT(write_n_inserts(p, 5) == 0, "write a closed 5-record log");
    ASSERT(stat(p, &before) == 0, "stat the 5-record log");
    ASSERT(wal_count_entries(p) == 5, "count the 5-record log");
    ASSERT(wal_read_entry_at(p, 0, &type, &rec, &len) == 0, "read entry 0 to build the closed cache");
    gv_free(rec);

    ASSERT(write_n_inserts(other, 40) == 0, "write a 40-record log");
    ASSERT(overwrite_inplace(p, other) == 0, "overwrite the 5-record path in place");
#if defined(__APPLE__)
    ts[0] = before.st_atimespec;
    ts[1] = before.st_mtimespec;
#else
    ts[0] = before.st_atim;
    ts[1] = before.st_mtim;
#endif
    ASSERT(utimensat(AT_FDCWD, p, ts, 0) == 0, "restore the original mtime");
    ASSERT(stat(p, &after) == 0, "stat the rewritten log");
    ASSERT(before.st_ino == after.st_ino && before.st_size == after.st_size, "inode and size stay the same");
    ASSERT(wal_count_entries(p) == 40, "count follows the replacement log");
    rec = NULL;
    len = 0;
    ASSERT(wal_read_entry_at(p, 5, &type, &rec, &len) == 0, "entry 5 of the replacement log reads");
    gv_free(rec);
    remove(p);
    remove(other);
    return 0;
}

/** @brief Restore @p before's timestamps on @p path after an in-place rewrite. */
static int restore_mtime(const char *path, const struct stat *before) {
    struct timespec ts[2];
#if defined(__APPLE__)
    ts[0] = before->st_atimespec;
    ts[1] = before->st_mtimespec;
#else
    ts[0] = before->st_atim;
    ts[1] = before->st_mtim;
#endif
    return utimensat(AT_FDCWD, path, ts, 0);
}

/** @brief Closed-WAL cache follows a same-count middle rewrite that keeps size, inode and mtime. */
static int test_wal_closed_middle_rewrite(void) {
    char p[256], other[280];
    struct stat before, after;
    uint8_t type = 0, *rec = NULL, *want = NULL;
    size_t len = 0, want_len = 0;

    if (gv_test_make_temp_path(p, sizeof(p), "gv_wal_middle", ".wal") != 0) return 0;
    snprintf(other, sizeof(other), "%s.b", p);
    ASSERT(write_n_middle_tags(other, 8, 80) == 0, "write the replacement 8-record log");
    ASSERT(wal_read_entry_at(other, 3, &type, &want, &want_len) == 0, "save replacement entry 3");

    ASSERT(write_n_middle_tags(p, 8, 10) == 0, "write a closed 8-record log");
    ASSERT(stat(p, &before) == 0, "stat the 8-record log");
    ASSERT(wal_count_entries(p) == 8, "count the 8-record log");
    ASSERT(wal_read_entry_at(p, 0, &type, &rec, &len) == 0, "read entry 0 to prime the closed cache");
    gv_free(rec);
    rec = NULL;
    ASSERT(wal_read_entry_at(p, 3, &type, &rec, &len) == 0, "read entry 3 to prime the closed cache");
    ASSERT(len != want_len || memcmp(rec, want, len) != 0, "primed middle record differs from the replacement");
    gv_free(rec);
    rec = NULL;
    ASSERT(wal_read_entry_at(p, 7, &type, &rec, &len) == 0, "read entry 7 to prime the closed cache");
    gv_free(rec);

    ASSERT(overwrite_inplace(p, other) == 0, "overwrite the 8-record path in place");
    ASSERT(restore_mtime(p, &before) == 0, "restore the original mtime");
    ASSERT(stat(p, &after) == 0, "stat the rewritten log");
    ASSERT(before.st_ino == after.st_ino && before.st_size == after.st_size, "inode and size stay the same");
    ASSERT(wal_count_entries(p) == 8, "count stays 8 after the middle rewrite");
    rec = NULL;
    len = 0;
    ASSERT(wal_read_entry_at(p, 3, &type, &rec, &len) == 0, "entry 3 of the rewritten log reads");
    ASSERT(len == want_len && memcmp(rec, want, len) == 0, "entry 3 matches the replacement middle record");
    gv_free(rec);
    gv_free(want);
    remove(p);
    remove(other);
    return 0;
}

/** @brief Closed-WAL cache rebuilds when middle lengths change but first, last and last offset stay put. */
static int test_wal_closed_middle_length_rewrite(void) {
    char p[256], other[280];
    struct stat before, after;
    uint8_t type = 0, *rec = NULL, *want = NULL, *first = NULL, *last = NULL;
    size_t len = 0, want_len = 0, first_len = 0, last_len = 0;

    if (gv_test_make_temp_path(p, sizeof(p), "gv_wal_midlen", ".wal") != 0) return 0;
    snprintf(other, sizeof(other), "%s.b", p);
    ASSERT(write_middle_meta(other, "aaaaaaaa", "bb") == 0, "write the length-changed replacement log");
    ASSERT(wal_read_entry_at(other, 1, &type, &want, &want_len) == 0, "save replacement entry 1");

    ASSERT(write_middle_meta(p, "aa", "bbbbbbbb") == 0, "write a closed log with swapped middle lengths");
    ASSERT(stat(p, &before) == 0, "stat the original log");
    ASSERT(wal_read_entry_at(p, 0, &type, &first, &first_len) == 0, "read first record");
    ASSERT(wal_read_entry_at(p, 1, &type, &rec, &len) == 0, "read middle record");
    gv_free(rec);
    rec = NULL;
    ASSERT(wal_read_entry_at(p, 3, &type, &last, &last_len) == 0, "read last record");

    ASSERT(overwrite_inplace(p, other) == 0, "overwrite the path in place");
    ASSERT(restore_mtime(p, &before) == 0, "restore the original mtime");
    ASSERT(stat(p, &after) == 0, "stat the rewritten log");
    ASSERT(before.st_ino == after.st_ino && before.st_size == after.st_size, "inode and size stay the same");
    ASSERT(wal_count_entries(p) == 4, "count stays 4 after the length rewrite");
    rec = NULL;
    len = 0;
    ASSERT(wal_read_entry_at(p, 0, &type, &rec, &len) == 0, "first record still reads");
    ASSERT(len == first_len && memcmp(rec, first, len) == 0, "first record is unchanged");
    gv_free(rec);
    rec = NULL;
    ASSERT(wal_read_entry_at(p, 1, &type, &rec, &len) == 0, "middle record reads after the length rewrite");
    ASSERT(len == want_len && memcmp(rec, want, len) == 0, "middle record matches the replacement");
    gv_free(rec);
    rec = NULL;
    ASSERT(wal_read_entry_at(p, 3, &type, &rec, &len) == 0, "last record still reads");
    ASSERT(len == last_len && memcmp(rec, last, len) == 0, "last record is unchanged");
    gv_free(rec);
    gv_free(want);
    gv_free(first);
    gv_free(last);
    remove(p);
    remove(other);
    return 0;
}

/** @brief Closed-WAL cache rebuilds after an unsampled record is split and later offsets stay put. */
static int test_wal_closed_unsampled_split(void) {
    char p[256], other[280];
    struct stat before, after;
    uint8_t type = 0, *rec = NULL, *want20 = NULL, *want40 = NULL;
    size_t len = 0, want20_len = 0, want40_len = 0;

    if (gv_test_make_temp_path(p, sizeof(p), "gv_wal_split", ".wal") != 0) return 0;
    snprintf(other, sizeof(other), "%s.41", p);
    ASSERT(write_n_dim32_meta(other, 40, 200, 1) == 0, "write the 41-record split replacement");
    ASSERT(wal_count_entries(other) == 41, "replacement log has 41 records");
    ASSERT(wal_read_entry_at(other, 20, &type, &want20, &want20_len) == 0, "save replacement entry 20");
    ASSERT(wal_read_entry_at(other, 40, &type, &want40, &want40_len) == 0, "save replacement entry 40");

    ASSERT(write_n_dim32_meta(p, 40, 200, 0) == 0, "write a closed 40-record log");
    ASSERT(stat(p, &before) == 0, "stat the 40-record log");
    ASSERT(wal_count_entries(p) == 40, "count the 40-record log");
    ASSERT(wal_read_entry_at(p, 0, &type, &rec, &len) == 0, "read entry 0 to prime the closed cache");
    gv_free(rec);
    rec = NULL;

    ASSERT(overwrite_inplace(p, other) == 0, "overwrite the 40-record path in place");
    ASSERT(restore_mtime(p, &before) == 0, "restore the original mtime");
    ASSERT(stat(p, &after) == 0, "stat the rewritten log");
    ASSERT(before.st_ino == after.st_ino && before.st_size == after.st_size, "inode and size stay the same");
    ASSERT(wal_count_entries(p) == 41, "count follows the split replacement");
    ASSERT(wal_read_entry_at(p, 20, &type, &rec, &len) == 0, "entry 20 reads before the split record");
    ASSERT(len == want20_len && memcmp(rec, want20, len) == 0, "entry 20 matches the replacement");
    gv_free(rec);
    rec = NULL;
    ASSERT(wal_read_entry_at(p, 40, &type, &rec, &len) == 0, "entry 40 reads after the split");
    ASSERT(len == want40_len && memcmp(rec, want40, len) == 0, "entry 40 matches the replacement");
    gv_free(rec);
    gv_free(want20);
    gv_free(want40);
    remove(p);
    remove(other);
    return 0;
}

/** @brief 1 when @p after kept @p before's mtime. */
static int mtime_held(const struct stat *before, const struct stat *after) {
#if defined(__APPLE__)
    return before->st_mtimespec.tv_sec == after->st_mtimespec.tv_sec &&
           before->st_mtimespec.tv_nsec == after->st_mtimespec.tv_nsec;
#else
    return before->st_mtim.tv_sec == after->st_mtim.tv_sec &&
           before->st_mtim.tv_nsec == after->st_mtim.tv_nsec;
#endif
}

/** @brief Closed-WAL cache rebuilds after an unsampled split even when size, inode and mtime stay put. */
static int test_wal_closed_identity_held_split(void) {
    char p[256], other[280];
    struct stat before, after;
    uint8_t type = 0, *rec = NULL, *want20 = NULL, *want40 = NULL;
    size_t len = 0, want20_len = 0, want40_len = 0;

    if (gv_test_make_temp_path(p, sizeof(p), "gv_wal_held", ".wal") != 0) return 0;
    snprintf(other, sizeof(other), "%s.41", p);
    ASSERT(write_n_dim32_meta(other, 40, 200, 1) == 0, "write the 41-record split replacement");
    ASSERT(wal_count_entries(other) == 41, "replacement log has 41 records");
    ASSERT(wal_read_entry_at(other, 20, &type, &want20, &want20_len) == 0, "save replacement entry 20");
    ASSERT(wal_read_entry_at(other, 40, &type, &want40, &want40_len) == 0, "save replacement entry 40");

    ASSERT(write_n_dim32_meta(p, 40, 200, 0) == 0, "write a closed 40-record log");
    ASSERT(stat(p, &before) == 0, "stat the 40-record log");
    ASSERT(wal_count_entries(p) == 40, "count the 40-record log");
    ASSERT(wal_read_entry_at(p, 0, &type, &rec, &len) == 0, "read entry 0 to prime the closed cache");
    gv_free(rec);
    rec = NULL;

    ASSERT(overwrite_inplace(p, other) == 0, "overwrite the 40-record path in place");
    ASSERT(restore_mtime(p, &before) == 0, "restore the original mtime");
    ASSERT(stat(p, &after) == 0, "stat the rewritten log");
    ASSERT(before.st_ino == after.st_ino && before.st_size == after.st_size, "inode and size stay the same");
    ASSERT(mtime_held(&before, &after), "mtime stays the same so the cached identity is held");
    ASSERT(wal_count_entries(p) == 41, "count follows the split replacement");
    ASSERT(wal_read_entry_at(p, 20, &type, &rec, &len) == 0, "entry 20 reads before the split record");
    ASSERT(len == want20_len && memcmp(rec, want20, len) == 0, "entry 20 matches the replacement");
    gv_free(rec);
    rec = NULL;
    ASSERT(wal_read_entry_at(p, 40, &type, &rec, &len) == 0, "entry 40 reads after the split");
    ASSERT(len == want40_len && memcmp(rec, want40, len) == 0, "entry 40 matches the replacement");
    gv_free(rec);
    gv_free(want20);
    gv_free(want40);
    remove(p);
    remove(other);
    return 0;
}
#endif

int main(void) {
    int rc = 0;
    rc |= test_wal_replay_large();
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
    rc |= test_wal_closed_overwrite_mtime();
    rc |= test_wal_closed_middle_rewrite();
    rc |= test_wal_closed_middle_length_rewrite();
    rc |= test_wal_closed_unsampled_split();
    rc |= test_wal_closed_identity_held_split();
#endif
    return rc;
}
