#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include "admin/replication.h"
#include "admin/repl_transport.h"
#include "schema/vector.h"
#include "storage/database.h"
#include "storage/wal.h"
#include "core/memory.h"
#include "../test_tmp.h"

#define ASSERT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return -1; } } while(0)

static int pick_port(void) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    bind(fd, (struct sockaddr *)&addr, sizeof(addr));
    socklen_t len = sizeof(addr);
    getsockname(fd, (struct sockaddr *)&addr, &len);
    close(fd);
    return ntohs(addr.sin_port);
}

static int test_tcp_wal_replication(void) {
    char leader_path[512];
    char follower_path[512];
    ASSERT(gv_test_make_temp_path(leader_path, sizeof(leader_path), "gv_tcp_leader", ".gv") == 0,
           "leader temp path");
    ASSERT(gv_test_make_temp_path(follower_path, sizeof(follower_path), "gv_tcp_follower", ".gv") == 0,
           "follower temp path");
    gv_test_remove_db(leader_path);
    gv_test_remove_db(follower_path);

    int port = pick_port();
    char addr[64];
    snprintf(addr, sizeof(addr), "127.0.0.1:%d", port);

    GV_Database *leader_db = db_open(leader_path, 4, GV_INDEX_TYPE_FLAT);
    GV_Database *follower_db = db_open(follower_path, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(leader_db != NULL && follower_db != NULL, "open dbs");

    GV_ReplicationConfig leader_cfg;
    replication_config_init(&leader_cfg);
    leader_cfg.node_id = "leader";
    leader_cfg.listen_address = addr;

    GV_ReplicationConfig follower_cfg;
    replication_config_init(&follower_cfg);
    follower_cfg.node_id = "follower-tcp";
    follower_cfg.leader_address = addr;

    GV_ReplicationManager *leader = replication_create(leader_db, &leader_cfg);
    GV_ReplicationManager *follower = replication_create(follower_db, &follower_cfg);
    ASSERT(leader != NULL && follower != NULL, "create replication");

    replication_add_follower(leader, "follower-tcp", addr);
    replication_start(leader);
    replication_start(follower);
    usleep(500000);

    float vec[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    ASSERT(db_add_vector(leader_db, vec, 4) == 0, "add vector on leader");
    fprintf(stderr, "calling leader_append_wal\n");
    ASSERT(replication_leader_append_wal(leader, 1, 0) == 0, "leader append wal");
    fprintf(stderr, "leader_append_wal returned\n");

    int synced = 0;
    for (int i = 0; i < 50; i++) {
        float q[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        GV_SearchResult out[1];
        if (db_search(follower_db, q, 1, out, GV_DISTANCE_EUCLIDEAN) > 0) {
            if (out[0].vector) vector_destroy((GV_Vector *)out[0].vector);
            synced = 1;
            break;
        }
        usleep(100000);
    }
    ASSERT(synced, "follower received WAL over TCP");

    replication_stop(follower);
    replication_stop(leader);
    replication_destroy(follower);
    replication_destroy(leader);
    db_close(follower_db);
    db_close(leader_db);
    gv_test_remove_db(leader_path);
    gv_test_remove_db(follower_path);
    return 0;
}

static int test_follower_commit_gating(void) {
    char lpath[512], fpath[512];
    ASSERT(gv_test_make_temp_path(lpath, sizeof(lpath), "gv_gate_leader", ".gv") == 0, "leader path");
    ASSERT(gv_test_make_temp_path(fpath, sizeof(fpath), "gv_gate_follower", ".gv") == 0, "follower path");
    gv_test_remove_db(lpath);
    gv_test_remove_db(fpath);
    GV_Database *ldb = db_open(lpath, 4, GV_INDEX_TYPE_FLAT);
    GV_Database *fdb = db_open(fpath, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(ldb && fdb, "open dbs");
    for (int i = 0; i < 2; i++) {
        float v[4] = {(float)i, 1.0f, 0.0f, 0.0f};
        ASSERT(db_add_vector(ldb, v, 4) == 0, "leader add");
    }
    uint8_t *rec[2] = {NULL, NULL};
    size_t rlen[2] = {0, 0};
    for (int i = 0; i < 2; i++) {
        uint8_t type = 0;
        ASSERT(wal_read_entry_at(db_wal_path(ldb), (uint64_t)i, &type, &rec[i], &rlen[i]) == 0,
               "read leader WAL record");
    }

    GV_ReplicationConfig cfg;
    replication_config_init(&cfg);
    cfg.node_id = "gated";
    cfg.leader_address = "127.0.0.1:1";
    GV_ReplicationManager *f = replication_create(fdb, &cfg);
    ASSERT(f != NULL, "create follower manager");

    uint64_t next = 0, wal = 0, commit = 0;
    GV_ReplFrameMeta m = {.index = 0, .term = 1, .prev_index = 0, .prev_term = 0,
                          .leader_term = 1, .leader_commit = 0};
    ASSERT(replication_follower_receive(f, &m, rec[0], rlen[0], &next) == 0 && next == 1,
           "entry 0 buffered");
    replication_get_positions(f, &wal, &commit);
    ASSERT(wal == 0 && commit == 0 && database_count(fdb) == 0, "uncommitted entry not applied or exposed");

    m = (GV_ReplFrameMeta){.index = 1, .term = 2, .prev_index = 1, .prev_term = 2,
                           .leader_term = 2, .leader_commit = 0};
    ASSERT(replication_follower_receive(f, &m, rec[1], rlen[1], &next) == -1 && next == 0,
           "prev_term mismatch rejected and uncommitted suffix truncated");

    m = (GV_ReplFrameMeta){.index = 0, .term = 2, .prev_index = 0, .prev_term = 0,
                           .leader_term = 1, .leader_commit = 1};
    ASSERT(replication_follower_receive(f, &m, rec[0], rlen[0], &next) == -2,
           "frame from a stale leader term refused");

    m.leader_term = 2;
    ASSERT(replication_follower_receive(f, &m, rec[0], rlen[0], &next) == 0 && next == 1,
           "entry 0 re-sent by the new leader and committed");
    replication_get_positions(f, &wal, &commit);
    ASSERT(wal == 1 && commit == 1 && database_count(fdb) == 1, "committed entry applied");

    m = (GV_ReplFrameMeta){.index = 1, .term = 2, .prev_index = 1, .prev_term = 2,
                           .leader_term = 2, .leader_commit = 1};
    ASSERT(replication_follower_receive(f, &m, rec[1], rlen[1], &next) == 0 && next == 2, "entry 1 buffered");
    ASSERT(database_count(fdb) == 1, "entry 1 waits for the commit point");
    ASSERT(replication_follower_heartbeat(f, 2, 2) == 0, "heartbeat advances the commit point");
    replication_get_positions(f, &wal, &commit);
    ASSERT(wal == 2 && database_count(fdb) == 2, "heartbeat commit applied the buffered entry");
    ASSERT(replication_follower_heartbeat(f, 1, 5) == -2, "stale heartbeat refused");

    replication_destroy(f);
    gv_free(rec[0]);
    gv_free(rec[1]);
    db_close(fdb);
    db_close(ldb);
    gv_test_remove_db(lpath);
    gv_test_remove_db(fpath);
    return 0;
}

/** @brief The TCP transport refuses to listen without a secret unless explicitly opted out. */
static int test_transport_requires_secret(void) {
    gv_test_unsetenv("GV_REPL_SECRET");
    char addr[64];
    snprintf(addr, sizeof(addr), "127.0.0.1:%d", pick_port());
    GV_Database *db = db_open(NULL, 4, GV_INDEX_TYPE_FLAT);
    ASSERT(db != NULL, "open db");
    GV_ReplicationConfig cfg;
    replication_config_init(&cfg);
    cfg.node_id = "secretless";
    cfg.listen_address = addr;
    GV_ReplicationManager *mgr = replication_create(db, &cfg);
    ASSERT(mgr != NULL, "create manager");
    GV_ReplTransport *t = repl_transport_create(mgr);
    ASSERT(t != NULL, "create transport");
    ASSERT(repl_transport_start(t) != 0, "no secret: transport refuses to start");
    ASSERT(repl_transport_set_auth(t, NULL, 1) == 0, "opt in to unauthenticated");
    ASSERT(repl_transport_start(t) == 0, "allow_unauthenticated starts");
    ASSERT(repl_transport_set_auth(t, "x", 0) != 0, "auth is fixed while running");
    repl_transport_stop(t);
    ASSERT(repl_transport_set_auth(t, "explicit-secret", 0) == 0, "explicit secret");
    ASSERT(repl_transport_start(t) == 0, "explicit secret starts");
    repl_transport_stop(t);
    repl_transport_destroy(t);
    replication_destroy(mgr);
    db_close(db);
    gv_test_setenv("GV_REPL_SECRET", "test-cluster-secret");
    return 0;
}

int main(void) {
    if (test_transport_requires_secret() != 0) return 1;
    gv_test_setenv("GV_REPL_SECRET", "test-cluster-secret");
    if (test_follower_commit_gating() != 0) return 1;
    return test_tcp_wal_replication();
}
