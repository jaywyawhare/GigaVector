/*
 * test_raft.c - Deterministic multi-node simulation of the Raft core.
 *
 * A virtual network delivers deep-copied messages between nodes with a one-step
 * latency and supports partitions (nodes only talk within their group). Drives
 * raft_tick()/raft_step() to exercise leader election, log replication, and
 * safety + liveness across partitions with an applied-log agreement oracle.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "admin/raft.h"

static int failures = 0;
#define ASSERT(c, m) do { if (!(c)) { printf("FAIL: %s\n", (m)); failures++; } \
                          else { printf("ok: %s\n", (m)); } } while (0)

#define MAXN 7
#define APPLY_CAP 256

/* One queued network message (owns a deep copy of entries). */
typedef struct {
    int to, from;
    GV_RaftMsg msg;
    GV_RaftEntry *entries; /* owned copy for AppendEntries */
} QMsg;

typedef struct {
    GV_Raft *nodes[MAXN];
    int      n;
    int      group[MAXN];      /* partition group id; same group => can communicate */
    QMsg     q[8192];
    size_t   qhead, qtail;
    /* applied log per node: list of first 8 bytes of each applied entry as uint64 */
    uint64_t applied[MAXN][APPLY_CAP];
    size_t   applied_n[MAXN];
} Sim;

static Sim g_sim;

static int node_index_by_id(int id) { return id; } /* ids are 0..n-1 */

static void sim_send(void *ctx, int to, const GV_RaftMsg *msg) {
    (void)ctx;
    if ((g_sim.qtail + 1) % 8192 == g_sim.qhead) return; /* queue full: drop */
    QMsg *qm = &g_sim.q[g_sim.qtail];
    qm->to = to;
    qm->from = msg->from;
    qm->msg = *msg;
    qm->entries = NULL;
    if ((msg->type == GV_RAFT_MSG_APPEND_ENTRIES || msg->type == GV_RAFT_MSG_INSTALL_SNAPSHOT) &&
        msg->n_entries > 0) {
        qm->entries = (GV_RaftEntry *)malloc(msg->n_entries * sizeof(GV_RaftEntry));
        for (size_t i = 0; i < msg->n_entries; i++) {
            qm->entries[i].term = msg->entries[i].term;
            qm->entries[i].len  = msg->entries[i].len;
            qm->entries[i].data = NULL;
            if (msg->entries[i].len) {
                qm->entries[i].data = malloc(msg->entries[i].len);
                memcpy(qm->entries[i].data, msg->entries[i].data, msg->entries[i].len);
            }
        }
        qm->msg.entries = qm->entries;
    }
    g_sim.qtail = (g_sim.qtail + 1) % 8192;
}

static void sim_apply(void *ctx, uint64_t index, const void *data, size_t len) {
    (void)index;
    int id = *(int *)ctx;
    if (g_sim.applied_n[id] >= APPLY_CAP) return;
    uint64_t v = 0;
    if (len >= sizeof(uint64_t)) memcpy(&v, data, sizeof(uint64_t));
    g_sim.applied[id][g_sim.applied_n[id]++] = v;
}

static int g_ids[MAXN];
static int g_snap_installs[MAXN];

static uint8_t g_snap_data[MAXN][64];
static size_t  g_snap_len[MAXN];

static int sim_install_snapshot(void *ctx, uint64_t index, uint64_t term, const void *data, size_t len) {
    (void)index; (void)term;
    int id = *(int *)ctx;
    g_snap_installs[id]++;
    g_snap_len[id] = len;
    if (len && len <= sizeof(g_snap_data[id])) memcpy(g_snap_data[id], data, len);
    return 0;
}

static void qmsg_free(QMsg *qm) {
    if (qm->entries) {
        for (size_t i = 0; i < qm->msg.n_entries; i++) free(qm->entries[i].data);
        free(qm->entries);
        qm->entries = NULL;
    }
}

/* Deliver every message queued at the start of this step (new sends wait). */
static void sim_deliver_round(void) {
    size_t count = (g_sim.qtail + 8192 - g_sim.qhead) % 8192;
    for (size_t k = 0; k < count; k++) {
        QMsg *qm = &g_sim.q[g_sim.qhead];
        g_sim.qhead = (g_sim.qhead + 1) % 8192;
        int fi = node_index_by_id(qm->from), ti = node_index_by_id(qm->to);
        /* Drop across partition boundaries. */
        if (g_sim.group[fi] == g_sim.group[ti]) {
            raft_step(g_sim.nodes[ti], qm->from, &qm->msg);
        }
        qmsg_free(qm);
    }
}

static void sim_run(int steps, uint32_t step_ms) {
    for (int s = 0; s < steps; s++) {
        for (int i = 0; i < g_sim.n; i++) raft_tick(g_sim.nodes[i], step_ms);
        sim_deliver_round();
    }
}

static int count_leaders(void) {
    int c = 0;
    for (int i = 0; i < g_sim.n; i++) if (raft_role(g_sim.nodes[i]) == GV_RAFT_LEADER) c++;
    return c;
}
static int find_leader_in_group(int grp) {
    for (int i = 0; i < g_sim.n; i++)
        if (g_sim.group[i] == grp && raft_role(g_sim.nodes[i]) == GV_RAFT_LEADER) return i;
    return -1;
}

static void sim_init_cfg(int n, uint32_t max_append_bytes) {
    memset(&g_sim, 0, sizeof(g_sim));
    g_sim.n = n;
    GV_RaftConfig cfg; raft_config_init(&cfg);
    cfg.election_timeout_min_ms = 150; cfg.election_timeout_max_ms = 300; cfg.heartbeat_ms = 50;
    if (max_append_bytes) cfg.max_append_bytes = max_append_bytes;
    for (int i = 0; i < n; i++) {
        g_ids[i] = i;
        int peers[MAXN]; size_t np = 0;
        for (int j = 0; j < n; j++) if (j != i) peers[np++] = j;
        GV_RaftCallbacks cb; memset(&cb, 0, sizeof(cb));
        cb.send = sim_send; cb.apply = sim_apply; cb.install_snapshot = sim_install_snapshot;
        cb.ctx = &g_ids[i];
        g_snap_installs[i] = 0;
        g_snap_len[i] = 0;
        g_sim.nodes[i] = raft_create(i, peers, np, &cfg, &cb);
        g_sim.group[i] = 0;
    }
}
static void sim_init(int n) { sim_init_cfg(n, 0); }

static int g_apply_fail_left;
static uint64_t g_checked_applied[8];
static size_t g_checked_n;

static int flaky_apply(void *ctx, uint64_t index, const void *data, size_t len) {
    (void)ctx; (void)data; (void)len;
    if (g_apply_fail_left > 0) { g_apply_fail_left--; return -1; }
    if (g_checked_n < 8) g_checked_applied[g_checked_n++] = index;
    return 0;
}

static void noop_send(void *ctx, int to, const GV_RaftMsg *msg) { (void)ctx; (void)to; (void)msg; }

static void sim_free(void) { for (int i = 0; i < g_sim.n; i++) raft_destroy(g_sim.nodes[i]); }

static void submit_to_leader(int leader, uint64_t val) {
    raft_submit(g_sim.nodes[leader], &val, sizeof(val), NULL);
}

/* ---- Log-durability test: persist_log + restore across a simulated crash ---- */
#define DUR_CAP 64
typedef struct {
    uint64_t term[DUR_CAP];
    void    *data[DUR_CAP];
    size_t   len[DUR_CAP];
    size_t   n;
    uint64_t cur_term;
    int      voted_for;
    size_t   applied;   /* count of entries handed to the apply callback */
    uint64_t fail_at;   /* persist_log returns failure at this 1-based index (0 = never) */
} DurStore;
static DurStore g_dur;

static void dur_persist(void *ctx, uint64_t t, int vf) {
    (void)ctx; g_dur.cur_term = t; g_dur.voted_for = vf;
}
static int dur_persist_log(void *ctx, uint64_t idx, uint64_t term,
                           const void *data, size_t len) {
    (void)ctx;
    if (g_dur.fail_at && idx == g_dur.fail_at) return -1; /* simulate a durable-write failure */
    if (idx == 0 || idx > DUR_CAP) return -1;
    size_t i = idx - 1;
    free(g_dur.data[i]);
    g_dur.data[i] = len ? malloc(len) : NULL;
    if (len) memcpy(g_dur.data[i], data, len);
    g_dur.term[i] = term; g_dur.len[i] = len;
    if (idx > g_dur.n) g_dur.n = idx;
    return 0;
}
static int dur_truncate(void *ctx, uint64_t keep) {
    (void)ctx;
    for (size_t i = keep; i < g_dur.n; i++) { free(g_dur.data[i]); g_dur.data[i] = NULL; }
    if (g_dur.n > keep) g_dur.n = keep;
    return 0;
}
static void dur_send(void *ctx, int to, const GV_RaftMsg *m) { (void)ctx; (void)to; (void)m; }
static void dur_apply(void *ctx, uint64_t i, const void *d, size_t l) {
    (void)ctx; (void)i; (void)d; (void)l; g_dur.applied++;
}

static void dur_reset(void) {
    for (size_t i = 0; i < DUR_CAP; i++) { free(g_dur.data[i]); g_dur.data[i] = NULL; }
    memset(&g_dur, 0, sizeof(g_dur));
}

static void test_durability(void) {
    dur_reset();
    GV_RaftConfig cfg; raft_config_init(&cfg);
    GV_RaftCallbacks cb; memset(&cb, 0, sizeof(cb));
    cb.send = dur_send; cb.apply = dur_apply; cb.persist = dur_persist;
    cb.persist_log = dur_persist_log; cb.truncate_log = dur_truncate;

    GV_Raft *r = raft_create(0, NULL, 0, &cfg, &cb);
    ASSERT(r != NULL, "durability: create single-node");
    raft_tick(r, cfg.election_timeout_max_ms + 10);
    ASSERT(raft_role(r) == GV_RAFT_LEADER, "durability: single node becomes leader");

    uint64_t v1 = 0xA1, v2 = 0xB2, v3 = 0xC3;
    raft_submit(r, &v1, sizeof(v1), NULL);
    raft_submit(r, &v2, sizeof(v2), NULL);
    raft_submit(r, &v3, sizeof(v3), NULL);
    ASSERT(raft_last_log_index(r) == 4, "durability: no-op + 3 entries in live log");
    ASSERT(g_dur.n == 4, "durability: no-op + 3 entries flushed via persist_log");
    ASSERT(g_dur.len[0] == 0, "durability: index 1 is the leader's empty no-op");
    uint64_t saved_term = raft_current_term(r);
    uint64_t committed = raft_commit_index(r);
    ASSERT(committed == 4, "durability: single node committed no-op + all 3");
    ASSERT(g_dur.applied == 3, "durability: no-op never handed to apply");
    raft_destroy(r); /* simulate process crash */

    /* Restart: reload the durable log into a fresh node. */
    GV_RaftEntry ents[DUR_CAP];
    for (size_t i = 0; i < g_dur.n; i++) {
        ents[i].term = g_dur.term[i]; ents[i].data = g_dur.data[i]; ents[i].len = g_dur.len[i];
    }
    g_dur.applied = 0;
    GV_Raft *r2 = raft_create(0, NULL, 0, &cfg, &cb);
    ASSERT(raft_restore(r2, g_dur.cur_term, g_dur.voted_for, committed, ents, g_dur.n) == 0,
           "durability: raft_restore succeeds");
    ASSERT(raft_last_log_index(r2) == 4, "durability: log recovered after restart (not lost)");
    ASSERT(raft_current_term(r2) == saved_term, "durability: term recovered");
    ASSERT(raft_log_term_at(r2, 4) == g_dur.term[3], "durability: entry 4 term matches");
    ASSERT(raft_commit_index(r2) == 4, "durability: commit index restored from persisted state");
    ASSERT(g_dur.applied == 3, "durability: committed prefix re-applied to state machine");
    raft_destroy(r2);

    /* Failure contract: if persist_log fails, the entry must not be acked. */
    dur_reset();
    g_dur.fail_at = 3;
    GV_Raft *r3 = raft_create(0, NULL, 0, &cfg, &cb);
    raft_tick(r3, cfg.election_timeout_max_ms + 10);
    ASSERT(raft_role(r3) == GV_RAFT_LEADER, "durability: node3 leader");
    ASSERT(raft_submit(r3, &v1, sizeof(v1), NULL) == 0, "durability: first submit ok");
    ASSERT(raft_submit(r3, &v2, sizeof(v2), NULL) == -1, "durability: submit rejected when persist fails");
    ASSERT(raft_last_log_index(r3) == 2, "durability: failed entry rolled back (not in log)");
    ASSERT(g_dur.n == 2, "durability: durable store has only the no-op and the successful entry");
    ASSERT(raft_submit(r3, NULL, 0, NULL) == -1, "durability: empty client entries are rejected");
    raft_destroy(r3);
    dur_reset();
}

int main(void) {
    /* ---- 0. Log durability (persist_log + restore) ---- */
    test_durability();

    /* ---- 1. Leader election (3 nodes, no partition) ---- */
    sim_init(3);
    sim_run(60, 10);
    ASSERT(count_leaders() == 1, "exactly one leader elected");
    int leader = find_leader_in_group(0);
    ASSERT(leader >= 0, "leader found");
    uint64_t term = raft_current_term(g_sim.nodes[leader]);
    int agree = 1;
    for (int i = 0; i < 3; i++) if (raft_current_term(g_sim.nodes[i]) != term) agree = 0;
    ASSERT(agree, "all nodes on the same term");

    /* ---- 2. Log replication + commit ---- */
    for (uint64_t v = 1; v <= 5; v++) submit_to_leader(leader, v);
    sim_run(60, 10);
    ASSERT(raft_commit_index(g_sim.nodes[leader]) == 6, "leader committed no-op + 5 entries");
    int all_committed = 1, logs_match = 1;
    for (int i = 0; i < 3; i++) {
        if (raft_commit_index(g_sim.nodes[i]) != 6) all_committed = 0;
        if (g_sim.applied_n[i] != 5) logs_match = 0;
        else for (size_t k = 0; k < 5; k++) if (g_sim.applied[i][k] != k + 1) logs_match = 0;
    }
    ASSERT(all_committed, "all nodes committed to index 6");
    ASSERT(logs_match, "all nodes applied 1..5 in order (agreement oracle)");
    sim_free();

    /* ---- 3. Partition safety + liveness (5 nodes) ---- */
    sim_init(5);
    sim_run(80, 10);
    ASSERT(count_leaders() == 1, "5-node cluster elects one leader");
    leader = find_leader_in_group(0);
    for (uint64_t v = 1; v <= 3; v++) submit_to_leader(leader, v);
    sim_run(60, 10);
    ASSERT(raft_commit_index(g_sim.nodes[leader]) == 4, "committed no-op + 3 before partition");

    /* Partition the leader + one follower into a minority group (2 vs 3). */
    int minority_a = leader;
    int minority_b = (leader + 1) % 5;
    g_sim.group[minority_a] = 1;
    g_sim.group[minority_b] = 1;   /* group 1 has 2 nodes (minority) */
    /* group 0 keeps the other 3 (majority). */

    /* Old leader tries to commit into the minority - must NOT commit. */
    uint64_t before = raft_commit_index(g_sim.nodes[minority_a]);
    submit_to_leader(minority_a, 100);
    sim_run(80, 10);
    ASSERT(raft_commit_index(g_sim.nodes[minority_a]) == before,
           "minority leader cannot advance commit");

    /* Majority elects a new leader at a higher term and commits new writes. */
    int new_leader = -1;
    for (int i = 0; i < 5; i++)
        if (g_sim.group[i] == 0 && raft_role(g_sim.nodes[i]) == GV_RAFT_LEADER) new_leader = i;
    ASSERT(new_leader >= 0, "majority elected a new leader");
    ASSERT(raft_current_term(g_sim.nodes[new_leader]) > term, "new leader has a higher term");
    for (uint64_t v = 10; v <= 12; v++) submit_to_leader(new_leader, v);
    sim_run(80, 10);
    ASSERT(raft_commit_index(g_sim.nodes[new_leader]) > before, "majority leader commits new entries");

    /* ---- 4. Heal: old leader steps down, logs reconcile ---- */
    for (int i = 0; i < 5; i++) g_sim.group[i] = 0;
    sim_run(150, 10);
    ASSERT(count_leaders() == 1, "single leader after heal");
    int final_leader = find_leader_in_group(0);
    uint64_t ci = raft_commit_index(g_sim.nodes[final_leader]);
    int converged = 1;
    for (int i = 0; i < 5; i++) {
        if (raft_commit_index(g_sim.nodes[i]) != ci) converged = 0;
        /* every node's committed prefix must have identical entry terms */
        for (uint64_t idx = 1; idx <= ci; idx++)
            if (raft_log_term_at(g_sim.nodes[i], idx) != raft_log_term_at(g_sim.nodes[final_leader], idx))
                converged = 0;
    }
    ASSERT(converged, "all nodes converge to identical committed log after heal");
    /* The stale write 100 from the deposed leader must never have been committed. */
    int stale_committed = 0;
    for (int i = 0; i < 5; i++)
        for (size_t k = 0; k < g_sim.applied_n[i]; k++)
            if (g_sim.applied[i][k] == 100) stale_committed = 1;
    ASSERT(!stale_committed, "uncommitted minority write never applied anywhere");
    sim_free();

    /* ---- 5. Single-node cluster commits immediately ---- */
    sim_init(1);
    sim_run(30, 10);
    ASSERT(raft_role(g_sim.nodes[0]) == GV_RAFT_LEADER, "single node becomes leader");
    submit_to_leader(0, 7);
    sim_run(2, 10);
    ASSERT(raft_commit_index(g_sim.nodes[0]) == 2, "single node commits immediately");
    sim_free();

    sim_init(3);
    sim_run(60, 10);
    leader = find_leader_in_group(0);
    ASSERT(leader >= 0, "snapshot: leader elected");
    int lagger = (leader + 1) % 3;
    g_sim.group[lagger] = 1;
    for (uint64_t v = 1; v <= 6; v++) submit_to_leader(leader, v);
    sim_run(40, 10);
    uint64_t snap_at = raft_applied_index(g_sim.nodes[leader]);
    uint64_t blob = 0x5EED;
    ASSERT(snap_at >= 7, "snapshot: majority committed while one node is partitioned");
    ASSERT(raft_compact(g_sim.nodes[leader], snap_at, &blob, sizeof(blob)) == 0, "snapshot: leader compacts");
    ASSERT(raft_snapshot_index(g_sim.nodes[leader]) == snap_at, "snapshot: snapshot index recorded");
    ASSERT(raft_log_term_at(g_sim.nodes[leader], 1) == 0, "snapshot: compacted prefix is gone");
    ASSERT(raft_compact(g_sim.nodes[leader], snap_at, &blob, sizeof(blob)) != 0,
           "snapshot: compacting at the same index again is rejected");
    for (int i = 0; i < 3; i++) {
        if (i == leader || i == lagger) continue;
        ASSERT(raft_applied_index(g_sim.nodes[i]) >= snap_at, "snapshot: majority follower applied");
        ASSERT(raft_compact(g_sim.nodes[i], snap_at, &blob, sizeof(blob)) == 0, "snapshot: follower compacts");
    }
    g_sim.group[lagger] = 0;
    sim_run(80, 10);
    ASSERT(g_snap_installs[lagger] >= 1, "snapshot: lagging follower received InstallSnapshot");
    ASSERT(raft_snapshot_index(g_sim.nodes[lagger]) == snap_at, "snapshot: follower adopted the snapshot");
    submit_to_leader(find_leader_in_group(0), 99);
    sim_run(40, 10);
    int caught_up = 1;
    uint64_t lci = raft_commit_index(g_sim.nodes[find_leader_in_group(0)]);
    for (int i = 0; i < 3; i++) if (raft_commit_index(g_sim.nodes[i]) != lci) caught_up = 0;
    ASSERT(caught_up && lci > snap_at, "snapshot: follower replicates entries after the snapshot");
    sim_free();
    sim_deliver_round();

    sim_init(3);
    sim_run(60, 10);
    leader = find_leader_in_group(0);
    int other = (leader + 1) % 3;
    g_sim.group[(leader + 2) % 3] = 1;
    submit_to_leader(leader, 42);
    sim_run(3, 10);
    g_sim.group[leader] = 2;
    g_sim.group[(leader + 2) % 3] = 0;
    sim_run(120, 10);
    int nl = find_leader_in_group(0);
    ASSERT(nl >= 0 && nl != leader, "no-op: a new leader is elected without the old one");
    int found42 = 0;
    for (size_t k = 0; k < g_sim.applied_n[nl]; k++) if (g_sim.applied[nl][k] == 42) found42 = 1;
    int other_has = raft_last_log_index(g_sim.nodes[other]) >= 2;
    ASSERT(other_has, "no-op: the entry reached the surviving follower before the cut");
    ASSERT(nl == other && found42,
           "no-op: an earlier-term entry held by the new leader commits without new client writes");
    ASSERT(raft_campaign(NULL) == -1, "campaign: NULL rejected");
    sim_free();
    sim_deliver_round();

    /* Chunked InstallSnapshot: a 40-byte snapshot crosses in 8-byte chunks. */
    sim_init_cfg(3, 8);
    sim_run(60, 10);
    leader = find_leader_in_group(0);
    ASSERT(leader >= 0, "chunked snapshot: leader elected");
    lagger = (leader + 1) % 3;
    g_sim.group[lagger] = 1;
    for (uint64_t v = 1; v <= 4; v++) submit_to_leader(leader, v);
    sim_run(40, 10);
    snap_at = raft_applied_index(g_sim.nodes[leader]);
    uint8_t big[40];
    for (size_t i = 0; i < sizeof(big); i++) big[i] = (uint8_t)(i * 7 + 1);
    ASSERT(raft_compact(g_sim.nodes[leader], snap_at, big, sizeof(big)) == 0,
           "chunked snapshot: leader compacts");
    g_sim.group[lagger] = 0;
    sim_run(120, 10);
    ASSERT(g_snap_installs[lagger] == 1, "chunked snapshot: installed exactly once");
    ASSERT(g_snap_len[lagger] == sizeof(big) && memcmp(g_snap_data[lagger], big, sizeof(big)) == 0,
           "chunked snapshot: reassembled byte-exact");
    ASSERT(raft_snapshot_index(g_sim.nodes[lagger]) == snap_at, "chunked snapshot: index adopted");
    sim_free();
    sim_deliver_round();

    /* apply_checked: a failing apply is retried on later ticks, in order, without skipping. */
    {
        GV_RaftCallbacks cb; memset(&cb, 0, sizeof(cb));
        cb.send = noop_send; cb.apply_checked = flaky_apply;
        GV_Raft *solo = raft_create(0, NULL, 0, NULL, &cb);
        ASSERT(solo != NULL, "apply_checked: create with only apply_checked");
        raft_campaign(solo);
        g_apply_fail_left = 3;
        g_checked_n = 0;
        uint64_t v = 5;
        uint64_t idx = 0;
        ASSERT(raft_submit(solo, &v, sizeof(v), &idx) == 0, "apply_checked: submit");
        ASSERT(raft_commit_index(solo) == idx && raft_applied_index(solo) < idx,
               "apply_checked: failed apply leaves the entry unapplied");
        for (int t = 0; t < 5; t++) raft_tick(solo, 1);
        ASSERT(raft_applied_index(solo) == idx && g_checked_n == 1 && g_checked_applied[0] == idx,
               "apply_checked: retried until applied exactly once");
        raft_destroy(solo);
    }

    /* drain any remaining queued messages' allocations */
    sim_deliver_round();

    printf(failures ? "\nSOME RAFT TESTS FAILED (%d)\n" : "\nALL RAFT TESTS PASSED\n", failures);
    return failures ? 1 : 0;
}
