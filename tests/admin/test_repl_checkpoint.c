#include <arpa/inet.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include "admin/replication.h"
#include "gigavector.h"
#include "storage/db_internal.h"
#include "storage/wal.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg)                                                  \
    do {                                                                   \
        if (!(cond)) {                                                     \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);   \
            return -1;                                                     \
        }                                                                  \
    } while (0)

enum { DIM = 4 };

typedef struct {
    char lpath[512], fpath[512], addr[64];
    GV_Database *ldb, *fdb;
    GV_ReplicationManager *leader, *follower;
    int next;
} Pair;

static void vec_of(float *v, int i) {
    v[0] = (float)i;
    v[1] = (float)(i * i % 101);
    v[2] = 1.0f;
    v[3] = 0.5f;
}

static int follower_start(Pair *p) {
    GV_ReplicationConfig c;
    replication_config_init(&c);
    c.node_id = "f";
    c.leader_address = p->addr;
    p->fdb = db_open(p->fpath, DIM, GV_INDEX_TYPE_FLAT);
    p->follower = p->fdb ? replication_create(p->fdb, &c) : NULL;
    return p->follower && replication_start(p->follower) == 0 ? 0 : -1;
}

static void follower_stop(Pair *p) {
    if (p->follower) {
        replication_stop(p->follower);
        replication_destroy(p->follower);
    }
    if (p->fdb) db_close(p->fdb);
    p->follower = NULL;
    p->fdb = NULL;
}

static int leader_start(Pair *p) {
    GV_ReplicationConfig c;
    replication_config_init(&c);
    c.node_id = "l";
    c.listen_address = p->addr;
    c.heartbeat_interval_ms = 50;
    p->ldb = db_open(p->lpath, DIM, GV_INDEX_TYPE_FLAT);
    p->leader = p->ldb ? replication_create(p->ldb, &c) : NULL;
    return p->leader && replication_add_follower(p->leader, "f", p->addr) == 0 && replication_start(p->leader) == 0 ? 0 : -1;
}

static void leader_stop(Pair *p) {
    replication_stop(p->leader);
    replication_destroy(p->leader);
    db_close(p->ldb);
}

static int start(Pair *p, const char *stem) {
    char name[64];
    memset(p, 0, sizeof(*p));
    snprintf(name, sizeof(name), "%s_l", stem);
    gv_test_make_temp_path(p->lpath, sizeof(p->lpath), name, ".gv");
    snprintf(name, sizeof(name), "%s_f", stem);
    gv_test_make_temp_path(p->fpath, sizeof(p->fpath), name, ".gv");
    gv_test_remove_db(p->lpath);
    gv_test_remove_db(p->fpath);
    snprintf(p->addr, sizeof(p->addr), "127.0.0.1:%d", gv_test_pick_port());
    return leader_start(p) == 0 && follower_start(p) == 0 ? 0 : -1;
}

static void stop(Pair *p) {
    follower_stop(p);
    leader_stop(p);
    gv_test_remove_db(p->lpath);
    gv_test_remove_db(p->fpath);
}

static int add(Pair *p, int n) {
    for (int i = 0; i < n; ++i) {
        float v[DIM];
        vec_of(v, p->next++);
        if (db_add_vector(p->ldb, v, DIM) != 0 || replication_leader_append_wal(p->leader, 1, 0) != 0) return -1;
    }
    return 0;
}

/** @brief Wait until the follower's rows equal the leader's, slot by slot; 0, or -1 after @p ms. */
static int same_soon(Pair *p, int ms) {
    for (int waited = 0;; waited += 20) {
        size_t n = database_count(p->ldb);
        int same = database_count(p->fdb) == n && database_live_count(p->fdb) == database_live_count(p->ldb);
        for (size_t i = 0; same && i < n; ++i) {
            float a[DIM], b[DIM];
            int ra = db_get_vector_copy(p->ldb, i, a, DIM, NULL), rb = db_get_vector_copy(p->fdb, i, b, DIM, NULL);
            same = ra == rb && (ra != 0 || memcmp(a, b, sizeof(a)) == 0);
        }
        if (same) return 0;
        if (waited >= ms) {
            fprintf(stderr, "leader has %zu rows, follower %zu\n", n, database_count(p->fdb));
            return -1;
        }
        usleep(20000);
    }
}

/** @brief A connected follower keeps up when the leader checkpoints between two writes. */
static int test_connected(void) {
    Pair p;
    ASSERT(start(&p, "gv_rc_live") == 0, "start");
    ASSERT(add(&p, 5) == 0 && same_soon(&p, 5000) == 0, "before the checkpoint");
    for (int round = 0; round < 3; ++round) {
        ASSERT(db_save(p.ldb, NULL) == 0 && add(&p, 3) == 0, "checkpoint and write on");
        ASSERT(same_soon(&p, 5000) == 0, "entries after the checkpoint arrive");
    }
    stop(&p);
    return 0;
}

/** @brief A follower that was away for one checkpoint reads the rest of the sealed log; after two it is told to start over. */
static int test_away(void) {
    Pair p;
    ASSERT(start(&p, "gv_rc_away") == 0, "start");
    ASSERT(add(&p, 5) == 0 && same_soon(&p, 5000) == 0, "in step");
    follower_stop(&p);
    ASSERT(add(&p, 2) == 0 && db_save(p.ldb, NULL) == 0 && add(&p, 2) == 0, "one checkpoint while away");
    ASSERT(follower_start(&p) == 0 && same_soon(&p, 5000) == 0, "catches up over the checkpoint");
#ifndef GV_TEST_OLD
    ASSERT(replication_needs_reseed(p.follower, NULL) == 0, "nothing missing");
#endif
    follower_stop(&p);
    ASSERT(add(&p, 2) == 0 && db_save(p.ldb, NULL) == 0 && add(&p, 2) == 0 && db_save(p.ldb, NULL) == 0 && add(&p, 1) == 0,
           "two checkpoints while away");
    ASSERT(follower_start(&p) == 0, "back");
#ifndef GV_TEST_OLD
    uint64_t first = 0, at = 0, end = 0;
    for (int i = 0; i < 250 && !replication_needs_reseed(p.follower, &first); ++i) usleep(20000);
    ASSERT(replication_needs_reseed(p.follower, &first) == 1, "told that entries are gone");
    replication_get_positions(p.follower, &at, NULL);
    replication_get_positions(p.leader, &end, NULL);
    printf("follower at %d, leader has %d to %d\n", (int)at, (int)first, (int)end);
    ASSERT(at == 9 && first == 11 && end == 14 && database_count(p.fdb) == 9, "nothing was skipped");
    ASSERT(replication_follower_set_position(p.leader, 3) != 0, "a leader has no such position");

    follower_stop(&p);
    gv_test_remove_db(p.fpath);
    ASSERT(db_save(p.ldb, p.fpath) == 0, "copy the leader");
    GV_ReplicationConfig c;
    replication_config_init(&c);
    c.node_id = "f";
    c.leader_address = p.addr;
    p.fdb = db_open(p.fpath, DIM, GV_INDEX_TYPE_FLAT);
    ASSERT(p.fdb != NULL && database_count(p.fdb) == 14, "the copy");
    p.follower = replication_create(p.fdb, &c);
    ASSERT(p.follower && replication_follower_set_position(p.follower, end) == 0 && replication_start(p.follower) == 0, "reseeded");
    ASSERT(add(&p, 3) == 0, "write on");
#endif
    ASSERT(same_soon(&p, 5000) == 0, "the follower has every row");
    stop(&p);
    return 0;
}

/** @brief Positions go on where they were when the leader restarts after a checkpoint. */
static int test_leader_restart(void) {
    Pair p;
    ASSERT(start(&p, "gv_rc_restart") == 0, "start");
    ASSERT(add(&p, 3) == 0 && same_soon(&p, 5000) == 0, "in step");
    leader_stop(&p);
    p.ldb = db_open(p.lpath, DIM, GV_INDEX_TYPE_FLAT);
    ASSERT(p.ldb != NULL && db_save(p.ldb, NULL) == 0, "checkpoint without replication");
    db_close(p.ldb);
    ASSERT(leader_start(&p) == 0 && add(&p, 4) == 0, "leader back, writes on");
    ASSERT(same_soon(&p, 8000) == 0, "entries keep their numbers");
    stop(&p);
    return 0;
}

/** @brief A compaction on the leader renumbers the follower the same way. */
static int test_compaction(void) {
    Pair p;
    ASSERT(start(&p, "gv_rc_compact") == 0, "start");
    ASSERT(add(&p, 40) == 0, "rows");
    for (int round = 0; round < 3; ++round) {
        for (size_t i = 1; i < 20; i += 3)
            ASSERT(db_delete_vector_by_index(p.ldb, i) == 0 && replication_leader_append_wal(p.leader, 1, 0) == 0, "delete");
        if (round == 1) {
            ASSERT(same_soon(&p, 5000) == 0, "in step");
            follower_stop(&p);
        }
        ASSERT(db_compact(p.ldb) == 0 && add(&p, 6) == 0, "compact and write on");
        float v[DIM];
        vec_of(v, 5000 + round);
        ASSERT(db_update_vector(p.ldb, 7, v, DIM) == 0 && replication_leader_append_wal(p.leader, 1, 0) == 0, "update");
        if (round == 1) ASSERT(follower_start(&p) == 0, "follower back");
        ASSERT(same_soon(&p, 5000) == 0, "same rows in the same slots");
    }
    stop(&p);
    return 0;
}

enum { LOG_MAX = 32 };

typedef struct {
    uint8_t *rec[LOG_MAX];
    size_t len[LOG_MAX];
    uint64_t n;
} Entries;

/**
 * @brief A log of the first @p rows of ten inserts, deletes of rows 3 and 4, and a compaction of ten slots that
 *        began between the two deletes.
 */
static int make_entries(Entries *e, int rows) {
    char path[512];
    uint8_t drop[10] = {[3] = 1}, type;
    gv_test_make_temp_path(path, sizeof(path), "gv_rc_entries", ".wal");
    remove(path);
    GV_WAL *w = wal_open(path, DIM, GV_INDEX_TYPE_FLAT);
    ASSERT(w != NULL, "scratch log");
    for (int i = 0; i < rows; ++i) {
        float v[DIM];
        vec_of(v, i);
        ASSERT(wal_append_insert_at(w, (uint64_t)i, v, DIM, NULL, NULL, 0) >= 0, "insert record");
    }
    ASSERT(wal_append_delete(w, 3) >= 0 && wal_append_delete(w, 4) >= 0 && wal_append_compact(w, drop, 10, NULL) == 0,
           "delete and compact records");
    wal_close(w);
    e->n = wal_count_entries(path);
    ASSERT(e->n == (uint64_t)rows + 3, "every record");
    for (uint64_t i = 0; i < e->n; ++i)
        ASSERT(wal_read_entry_at(path, i, &type, &e->rec[i], &e->len[i]) == 0, "read record");
    remove(path);
    return 0;
}

static void die_when_swapped(const char *step) {
    if (strcmp(step, "compact-swapped") == 0) _exit(7);
}

/** @brief Open the follower and hand it entries from @p from on; 0 or -1. */
static int follower_feed(Pair *p, const Entries *e, uint64_t from) {
    GV_ReplicationConfig c;
    replication_config_init(&c);
    c.node_id = "f";
    c.leader_address = "127.0.0.1:1";
    p->fdb = db_open(p->fpath, DIM, GV_INDEX_TYPE_FLAT);
    p->follower = p->fdb ? replication_create(p->fdb, &c) : NULL;
    for (uint64_t i = from; p->follower && i < e->n; ++i)
        if (replication_follower_apply_entry(p->follower, i, e->rec[i], e->len[i]) != 0) return -1;
    return p->follower ? 0 : -1;
}

/** @brief 1 when the rows are 0-2, a tombstone and 5-9, the last a tombstone too when only @p rows were sent. */
static int compacted_once(const GV_Database *db, int rows) {
    int want[] = {0, 1, 2, -1, 5, 6, 7, 8, rows == 10 ? 9 : -1};
    if (database_count(db) != 9) return 0;
    for (size_t i = 0; i < 9; ++i) {
        float v[DIM], w[DIM];
        int rc = db_get_vector_copy(db, i, v, DIM, NULL);
        vec_of(w, want[i]);
        if (want[i] < 0 ? rc != -2 : rc != 0 || memcmp(v, w, sizeof(v)) != 0) return 0;
    }
    return 1;
}

/** @brief A follower that dies after compacting, before it saved its position, does not compact again. */
static int redelivered(int rows) {
    Entries e;
    ASSERT(make_entries(&e, rows) == 0, "entries");
    for (int k = 0; k < 2; ++k) {
        Pair p;
        memset(&p, 0, sizeof(p));
        gv_test_make_temp_path(p.fpath, sizeof(p.fpath), "gv_rc_twice", ".gv");
        gv_test_remove_db(p.fpath);
        pid_t pid = fork();
        if (pid == 0) {
            if (k == 0) db_maint_step_hook = die_when_swapped;
            if (follower_feed(&p, &e, 0) != 0) _exit(1);
            _exit(7);
        }
        int st = 0;
        ASSERT(waitpid(pid, &st, 0) == pid && WIFEXITED(st) && WEXITSTATUS(st) == 7, "follower dies");
        p.fdb = db_open(p.fpath, DIM, GV_INDEX_TYPE_FLAT);
        ASSERT(p.fdb != NULL && compacted_once(p.fdb, rows), "the compaction is in the follower's own log");
        db_close(p.fdb);
        for (int round = 0; round < 2; ++round) {
            uint64_t from = k == 0 && round == 0 ? e.n - 1 : e.n;
            ASSERT(follower_feed(&p, &e, from) == 0, "entry sent again");
            uint64_t pos = 0;
            replication_get_positions(p.follower, &pos, NULL);
            ASSERT(pos == e.n && compacted_once(p.fdb, rows), "rows keep their slots");
            follower_stop(&p);
        }
        gv_test_remove_db(p.fpath);
    }
    for (uint64_t i = 0; i < e.n; ++i) gv_free(e.rec[i]);
    return 0;
}

static int test_compaction_redelivered(void) { return redelivered(10); }

/** @brief The same when the follower never got the last slot, so it starts with as many slots as the compaction keeps. */
static int test_compaction_short_follower(void) { return redelivered(9); }

int main(int argc, char **argv) {
    static const struct {
        const char *name;
        int (*run)(void);
    } tests[] = {{"connected", test_connected},
                 {"away", test_away},
                 {"leader_restart", test_leader_restart},
                 {"compaction", test_compaction},
                 {"compaction_redelivered", test_compaction_redelivered},
                 {"compaction_short_follower", test_compaction_short_follower}};
    int failed = 0;
    gv_test_setenv("GV_REPL_SECRET", "test-cluster-secret");
    for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); ++i) {
        if (argc > 1 && strcmp(argv[1], tests[i].name) != 0) continue;
        int rc = tests[i].run();
        printf("%s %s\n", rc == 0 ? "ok  " : "FAIL", tests[i].name);
        failed += rc != 0;
    }
    return failed ? 1 : 0;
}
