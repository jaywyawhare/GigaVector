/*
 * raft.c - Raft consensus core (leader election + log replication).
 *
 * Transport-agnostic: driven by raft_tick() and raft_step(), emits messages via
 * the send callback. Implements the Raft safety rules - up-to-date vote check,
 * AppendEntries log-consistency check with conflict truncation, commit
 * advancement restricted to current-term entries replicated on a quorum, a
 * leader no-op at the start of every term, per-peer nextIndex/matchIndex
 * pipelining, and log compaction behind a snapshot (InstallSnapshot).
 *
 * See include/admin/raft.h for the API contract.
 */

#include <stdlib.h>
#include <string.h>

#include "admin/raft.h"
#include "core/memory.h"

#define RAFT_MAX_SNAPSHOT_BYTES ((uint64_t)1 << 31)

struct GV_Raft {
    int      id;
    int     *peers;
    size_t   n_peers;
    size_t   majority;      /* votes needed = floor(cluster/2) + 1 */

    /* Persistent state: current_term/voted_for are flushed via cb.persist, and
     * each log entry via cb.persist_log (truncations via cb.truncate_log), so a
     * durable host can reload it all with raft_restore() after a restart. */
    uint64_t current_term;
    int      voted_for;     /* -1 = none */
    GV_RaftEntry *log;
    size_t   log_len;
    size_t   log_cap;

    uint64_t snap_index;
    uint64_t snap_term;
    void    *snap_data;
    size_t   snap_len;

    /* Follower-side reassembly of a chunked InstallSnapshot. */
    uint64_t rx_index;
    uint64_t rx_term;
    size_t   rx_total;
    size_t   rx_len;
    uint8_t *rx_buf;

    /* Volatile state. */
    GV_RaftRole role;
    int      leader_id;
    uint64_t commit_index;
    uint64_t last_applied;

    uint64_t *next_index;
    uint64_t *match_index;
    uint64_t *match_scratch;
    uint8_t  *replicating;
    uint64_t *snap_offset;   /* per peer: next snapshot byte to send */

    size_t   votes_granted;
    uint8_t *voted_by;
    int      pre_voting;    /* follower probing for term+1 before campaigning */

    /* Timers (ms). */
    uint32_t election_elapsed;
    uint32_t election_timeout;
    uint32_t heartbeat_elapsed;
    uint32_t rng;

    GV_RaftConfig    cfg;
    GV_RaftCallbacks cb;
};

static uint32_t raft_rand(GV_Raft *r) {
    r->rng = r->rng * 1103515245u + 12345u;
    return (r->rng >> 16) & 0x7FFF;
}

static uint64_t last_log_index(const GV_Raft *r) { return r->snap_index + r->log_len; }

static GV_RaftEntry *entry_at(const GV_Raft *r, uint64_t index) {
    if (index <= r->snap_index || index > last_log_index(r)) return NULL;
    return &r->log[index - r->snap_index - 1];
}

static uint64_t log_term_at(const GV_Raft *r, uint64_t index) {
    if (index == r->snap_index) return r->snap_term;
    const GV_RaftEntry *e = entry_at(r, index);
    return e ? e->term : 0;
}

static uint64_t last_log_term(const GV_Raft *r) { return log_term_at(r, last_log_index(r)); }

static int peer_slot(const GV_Raft *r, int id) {
    for (size_t i = 0; i < r->n_peers; i++) if (r->peers[i] == id) return (int)i;
    return -1;
}

static void reset_election_timer(GV_Raft *r) {
    r->election_elapsed = 0;
    uint32_t lo = r->cfg.election_timeout_min_ms;
    uint32_t hi = r->cfg.election_timeout_max_ms;
    uint32_t span = (hi > lo) ? (hi - lo) : 1;
    r->election_timeout = lo + (raft_rand(r) % span);
}

/** @brief Durably record (term, vote), then adopt it; 0 on success. */
static int persist_state(GV_Raft *r, uint64_t term, int voted_for) {
    if (r->cb.persist_vote) {
        if (r->cb.persist_vote(r->cb.ctx, term, voted_for) != 0) return -1;
    } else if (r->cb.persist) {
        r->cb.persist(r->cb.ctx, term, voted_for);
    }
    r->current_term = term;
    r->voted_for = voted_for;
    return 0;
}

/** @brief Append one entry, persisting it first when @p do_persist is set. */
static int log_append_ex(GV_Raft *r, uint64_t term, const void *data, size_t len,
                         int do_persist) {
    if (r->log_len == r->log_cap) {
        size_t nc = r->log_cap ? r->log_cap * 2 : 16;
        GV_RaftEntry *nl = (GV_RaftEntry *)gv_realloc(r->log, nc * sizeof(GV_RaftEntry));
        if (!nl) return -1;
        r->log = nl; r->log_cap = nc;
    }
    void *copy = NULL;
    if (len) {
        copy = gv_alloc(len);
        if (!copy) return -1;
        memcpy(copy, data, len);
    }
    r->log[r->log_len].term = term;
    r->log[r->log_len].data = copy;
    r->log[r->log_len].len  = len;
    r->log_len++;
    if (do_persist && r->cb.persist_log &&
        r->cb.persist_log(r->cb.ctx, last_log_index(r), term, copy, len) != 0) {
        r->log_len--;
        gv_free(copy);
        r->log[r->log_len].data = NULL;
        return -1;
    }
    return 0;
}

static int log_append(GV_Raft *r, uint64_t term, const void *data, size_t len) {
    return log_append_ex(r, term, data, len, 1);
}

/** @brief Drop in-memory entries after index @p keep without touching the durable store. */
static void log_drop(GV_Raft *r, uint64_t keep) {
    while (r->log_len > 0 && last_log_index(r) > keep) {
        r->log_len--;
        gv_free(r->log[r->log_len].data);
        r->log[r->log_len].data = NULL;
    }
}

/** @brief Durably drop entries after @p keep, then drop them in memory. */
static int log_truncate(GV_Raft *r, uint64_t keep) {
    if (keep < r->snap_index) keep = r->snap_index;
    if (last_log_index(r) > keep && r->cb.truncate_log &&
        r->cb.truncate_log(r->cb.ctx, keep) != 0)
        return -1;
    log_drop(r, keep);
    return 0;
}

/** @brief Sync buffered appends; on failure roll the log back to @p durable_len. */
static int log_sync(GV_Raft *r, uint64_t durable_len) {
    if (last_log_index(r) <= durable_len || !r->cb.sync_log) return 0;
    if (r->cb.sync_log(r->cb.ctx) == 0) return 0;
    log_drop(r, durable_len);
    return -1;
}

/** @brief Drop the first @p n in-memory entries. */
static void log_drop_prefix(GV_Raft *r, size_t n) {
    if (n > r->log_len) n = r->log_len;
    for (size_t i = 0; i < n; i++) gv_free(r->log[i].data);
    memmove(r->log, r->log + n, (r->log_len - n) * sizeof(GV_RaftEntry));
    r->log_len -= n;
}

static void apply_committed(GV_Raft *r) {
    while (r->last_applied < r->commit_index) {
        uint64_t next = r->last_applied + 1;
        const GV_RaftEntry *e = entry_at(r, next);
        if (e && e->len) {
            if (r->cb.apply_checked) {
                if (r->cb.apply_checked(r->cb.ctx, next, e->data, e->len) != 0) return;
            } else if (r->cb.apply) {
                r->cb.apply(r->cb.ctx, next, e->data, e->len);
            }
        }
        r->last_applied = next;
    }
}

/** @brief Advance commit_index, record it and apply the new prefix. */
static void commit_to(GV_Raft *r, uint64_t index) {
    if (index <= r->commit_index) return;
    r->commit_index = index;
    if (r->cb.persist_commit) r->cb.persist_commit(r->cb.ctx, index);
    apply_committed(r);
}

/** @brief Step down to follower in @p term; -1 if the term could not be persisted. */
static int become_follower(GV_Raft *r, uint64_t term) {
    r->role = GV_RAFT_FOLLOWER;
    r->pre_voting = 0;
    if (term > r->current_term) return persist_state(r, term, -1);
    return 0;
}

static void send_request_vote(GV_Raft *r, int to) {
    GV_RaftMsg m; memset(&m, 0, sizeof(m));
    m.type = GV_RAFT_MSG_REQUEST_VOTE;
    m.term = r->current_term;
    m.from = r->id;
    m.last_log_index = last_log_index(r);
    m.last_log_term  = last_log_term(r);
    r->cb.send(r->cb.ctx, to, &m);
}

/** @brief Send the snapshot chunk at the peer's current offset (at most max_append_bytes). */
static void send_snapshot(GV_Raft *r, int slot) {
    uint64_t off = r->snap_offset[slot];
    if (off > r->snap_len) off = r->snap_offset[slot] = 0;
    size_t chunk = r->snap_len - (size_t)off;
    if (chunk > r->cfg.max_append_bytes) chunk = r->cfg.max_append_bytes;
    GV_RaftEntry e = { r->snap_term, chunk ? (uint8_t *)r->snap_data + off : NULL, chunk };
    GV_RaftMsg m; memset(&m, 0, sizeof(m));
    m.type = GV_RAFT_MSG_INSTALL_SNAPSHOT;
    m.term = r->current_term;
    m.from = r->id;
    m.last_log_index = r->snap_index;
    m.last_log_term  = r->snap_term;
    m.prev_log_index = off;
    m.prev_log_term  = r->snap_len;
    m.leader_commit  = r->commit_index;
    m.entries = &e;
    m.n_entries = 1;
    r->cb.send(r->cb.ctx, r->peers[slot], &m);
}

/** @brief Send one AppendEntries batch from next_index, or the snapshot if compacted. */
static void send_append_entries(GV_Raft *r, int slot) {
    uint64_t ni = r->next_index[slot];
    if (ni < 1) ni = 1;
    if (ni <= r->snap_index) { send_snapshot(r, slot); return; }
    uint64_t prev_index = ni - 1;
    GV_RaftMsg m; memset(&m, 0, sizeof(m));
    m.type = GV_RAFT_MSG_APPEND_ENTRIES;
    m.term = r->current_term;
    m.from = r->id;
    m.prev_log_index = prev_index;
    m.prev_log_term  = log_term_at(r, prev_index);
    m.leader_commit  = r->commit_index;
    if (ni <= last_log_index(r)) {
        const GV_RaftEntry *first = entry_at(r, ni);
        size_t avail = (size_t)(last_log_index(r) - ni + 1);
        size_t n = 1;
        size_t bytes = first->len;
        while (n < avail && n < r->cfg.max_append_entries &&
               bytes + first[n].len <= r->cfg.max_append_bytes)
            bytes += first[n++].len;
        m.entries   = first;
        m.n_entries = n;
    }
    r->cb.send(r->cb.ctx, r->peers[slot], &m);
    if (r->replicating[slot] && m.n_entries) r->next_index[slot] = ni + m.n_entries;
}

/** @brief Send pending batches to one peer, or an empty heartbeat when @p heartbeat is set. */
static void replicate_to(GV_Raft *r, int slot, int heartbeat) {
    if (!r->replicating[slot] || r->next_index[slot] <= r->snap_index) {
        send_append_entries(r, slot);
        return;
    }
    uint64_t window = (uint64_t)r->cfg.max_inflight_msgs * r->cfg.max_append_entries;
    int sent = 0;
    while (r->next_index[slot] <= last_log_index(r) &&
           r->next_index[slot] - 1 - r->match_index[slot] < window) {
        send_append_entries(r, slot);
        sent = 1;
    }
    if (!sent && heartbeat) send_append_entries(r, slot);
}

static void advance_commit(GV_Raft *r) {
    uint64_t *s = r->match_scratch;
    s[0] = last_log_index(r);
    for (size_t i = 0; i < r->n_peers; i++) {
        uint64_t v = r->match_index[i];
        size_t j = i + 1;
        while (j > 0 && s[j - 1] < v) { s[j] = s[j - 1]; j--; }
        s[j] = v;
    }
    uint64_t new_commit = s[r->majority - 1];
    if (new_commit > r->commit_index && log_term_at(r, new_commit) == r->current_term)
        commit_to(r, new_commit);
}

/** @brief Become leader: append this term's no-op and replicate. */
static void maybe_become_leader(GV_Raft *r) {
    if (r->votes_granted < r->majority) return;
    uint64_t durable = last_log_index(r);
    if (log_append(r, r->current_term, NULL, 0) != 0 || log_sync(r, durable) != 0) {
        r->role = GV_RAFT_FOLLOWER;
        return;
    }
    r->role = GV_RAFT_LEADER;
    r->leader_id = r->id;
    for (size_t i = 0; i < r->n_peers; i++) {
        r->next_index[i]  = last_log_index(r);
        r->match_index[i] = 0;
        r->replicating[i] = 0;
        r->snap_offset[i] = 0;
    }
    r->heartbeat_elapsed = 0;
    for (size_t i = 0; i < r->n_peers; i++) send_append_entries(r, (int)i);
    advance_commit(r);
}

static void become_candidate(GV_Raft *r) {
    reset_election_timer(r);
    r->pre_voting = 0;
    if (persist_state(r, r->current_term + 1, r->id) != 0) return;
    r->role = GV_RAFT_CANDIDATE;
    r->votes_granted = 1;   /* vote for self */
    if (r->voted_by && r->n_peers) memset(r->voted_by, 0, r->n_peers);
    r->leader_id = -1;
    for (size_t i = 0; i < r->n_peers; i++) send_request_vote(r, r->peers[i]);
    maybe_become_leader(r); /* single-node cluster elects immediately */
}

/** @brief Ask peers whether they would vote for us in term+1 without touching any durable state. */
static void become_pre_candidate(GV_Raft *r) {
    reset_election_timer(r);
    r->role = GV_RAFT_FOLLOWER;
    r->leader_id = -1;
    r->pre_voting = 1;
    r->votes_granted = 1;
    if (r->voted_by && r->n_peers) memset(r->voted_by, 0, r->n_peers);
    if (r->votes_granted >= r->majority) { become_candidate(r); return; }
    GV_RaftMsg m; memset(&m, 0, sizeof(m));
    m.type = GV_RAFT_MSG_PRE_VOTE;
    m.term = r->current_term + 1;
    m.from = r->id;
    m.last_log_index = last_log_index(r);
    m.last_log_term  = last_log_term(r);
    for (size_t i = 0; i < r->n_peers; i++) r->cb.send(r->cb.ctx, r->peers[i], &m);
}

/** @brief Candidate log is at least as up to date as ours (Raft section 5.4.1). */
static int log_up_to_date(const GV_Raft *r, const GV_RaftMsg *msg) {
    return msg->last_log_term > last_log_term(r) ||
           (msg->last_log_term == last_log_term(r) && msg->last_log_index >= last_log_index(r));
}

/** @brief Grant a pre-vote only for a newer term, an up-to-date log and no live leader; state is unchanged. */
static void handle_pre_vote(GV_Raft *r, const GV_RaftMsg *msg) {
    int leader_alive = r->role == GV_RAFT_LEADER ||
                       (r->leader_id >= 0 && r->election_elapsed < r->cfg.election_timeout_min_ms);
    GV_RaftMsg reply; memset(&reply, 0, sizeof(reply));
    reply.type = GV_RAFT_MSG_PRE_VOTE_RESP;
    reply.from = r->id;
    reply.vote_granted = msg->term > r->current_term && !leader_alive && log_up_to_date(r, msg);
    reply.term = reply.vote_granted ? msg->term : r->current_term;
    r->cb.send(r->cb.ctx, msg->from, &reply);
}

static void handle_pre_vote_resp(GV_Raft *r, const GV_RaftMsg *msg) {
    if (!r->pre_voting || r->role != GV_RAFT_FOLLOWER) return;
    if (!msg->vote_granted) {
        if (msg->term > r->current_term) become_follower(r, msg->term);
        return;
    }
    if (msg->term != r->current_term + 1) return;
    int slot = peer_slot(r, msg->from);
    if (slot < 0 || (r->voted_by && r->voted_by[slot])) return;
    if (r->voted_by) r->voted_by[slot] = 1;
    if (++r->votes_granted >= r->majority) become_candidate(r);
}

static void handle_request_vote(GV_Raft *r, const GV_RaftMsg *msg) {
    GV_RaftMsg reply; memset(&reply, 0, sizeof(reply));
    reply.type = GV_RAFT_MSG_REQUEST_VOTE_RESP;
    reply.from = r->id;

    if (msg->term < r->current_term) {
        reply.term = r->current_term;
        reply.vote_granted = 0;
        r->cb.send(r->cb.ctx, msg->from, &reply);
        return;
    }
    if (msg->term > r->current_term && become_follower(r, msg->term) != 0) return;

    int up_to_date = log_up_to_date(r, msg);
    int grant = 0;
    if ((r->voted_for == -1 || r->voted_for == msg->from) && up_to_date &&
        (r->voted_for == msg->from || persist_state(r, r->current_term, msg->from) == 0)) {
        grant = 1;
        reset_election_timer(r);
    }
    reply.term = r->current_term;
    reply.vote_granted = grant;
    r->cb.send(r->cb.ctx, msg->from, &reply);
}

static void handle_request_vote_resp(GV_Raft *r, const GV_RaftMsg *msg) {
    if (msg->term > r->current_term) { become_follower(r, msg->term); return; }
    if (r->role != GV_RAFT_CANDIDATE || msg->term != r->current_term) return;
    if (msg->vote_granted) {
        int slot = peer_slot(r, msg->from);
        if (slot < 0) return;
        if (r->voted_by && r->voted_by[slot]) return;
        if (r->voted_by) r->voted_by[slot] = 1;
        r->votes_granted++;
        maybe_become_leader(r);
    }
}

static void send_ae_reply(GV_Raft *r, int to, int success, uint64_t match) {
    GV_RaftMsg reply; memset(&reply, 0, sizeof(reply));
    reply.type = GV_RAFT_MSG_APPEND_ENTRIES_RESP;
    reply.from = r->id;
    reply.term = r->current_term;
    reply.success = success;
    reply.match_index = match;
    r->cb.send(r->cb.ctx, to, &reply);
}

static void handle_append_entries(GV_Raft *r, const GV_RaftMsg *msg) {
    if (msg->term < r->current_term) {
        send_ae_reply(r, msg->from, 0, 0);
        return;
    }
    if (become_follower(r, msg->term) != 0) return;
    r->leader_id = msg->from;
    reset_election_timer(r);

    uint64_t prev = msg->prev_log_index;
    uint64_t prev_term = msg->prev_log_term;
    const GV_RaftEntry *ents = msg->entries;
    size_t n_ents = msg->n_entries;

    if (prev < r->snap_index) {
        uint64_t skip = r->snap_index - prev;
        if (skip >= n_ents) {
            send_ae_reply(r, msg->from, 1, r->snap_index);
            return;
        }
        ents += skip;
        n_ents -= (size_t)skip;
        prev = r->snap_index;
        prev_term = r->snap_term;
    }

    if (prev > last_log_index(r) || log_term_at(r, prev) != prev_term) {
        uint64_t hint = last_log_index(r);
        if (prev <= hint) {
            uint64_t bad = log_term_at(r, prev);
            hint = prev ? prev - 1 : 0;
            while (hint > r->commit_index && log_term_at(r, hint) == bad) hint--;
        }
        send_ae_reply(r, msg->from, 0, hint);
        return;
    }

    uint64_t idx = prev;
    uint64_t durable_len = last_log_index(r);
    int append_ok = 1;
    for (size_t i = 0; i < n_ents && append_ok; i++) {
        idx++;
        const GV_RaftEntry *e = &ents[i];
        if (idx <= last_log_index(r)) {
            if (log_term_at(r, idx) != e->term) {
                if (log_truncate(r, idx - 1) != 0) {
                    append_ok = 0;
                } else {
                    if (durable_len > idx - 1) durable_len = idx - 1;
                    if (log_append(r, e->term, e->data, e->len) != 0) append_ok = 0;
                }
            }
        } else if (log_append(r, e->term, e->data, e->len) != 0) {
            append_ok = 0;
        }
    }
    if (log_sync(r, durable_len) != 0) {
        append_ok = 0;
        idx = durable_len + 1;
    }

    if (!append_ok) {
        send_ae_reply(r, msg->from, 0, idx - 1 < last_log_index(r) ? idx - 1 : last_log_index(r));
        return;
    }

    uint64_t last_new = prev + n_ents;
    if (msg->leader_commit > r->commit_index)
        commit_to(r, msg->leader_commit < last_new ? msg->leader_commit : last_new);

    send_ae_reply(r, msg->from, 1, last_new);
}

/** @brief Drop any partially received snapshot. */
static void snapshot_rx_reset(GV_Raft *r) {
    gv_free(r->rx_buf);
    r->rx_buf = NULL;
    r->rx_index = r->rx_term = 0;
    r->rx_total = r->rx_len = 0;
}

static void send_snapshot_reply(GV_Raft *r, int to, uint64_t snap_index, int success, uint64_t have) {
    GV_RaftMsg reply; memset(&reply, 0, sizeof(reply));
    reply.type = GV_RAFT_MSG_INSTALL_SNAPSHOT_RESP;
    reply.from = r->id;
    reply.term = r->current_term;
    reply.last_log_index = snap_index;
    reply.success = success;
    reply.match_index = have;
    r->cb.send(r->cb.ctx, to, &reply);
}

static void handle_install_snapshot(GV_Raft *r, const GV_RaftMsg *msg) {
    if (msg->term < r->current_term) {
        send_ae_reply(r, msg->from, 0, 0);
        return;
    }
    if (become_follower(r, msg->term) != 0) return;
    r->leader_id = msg->from;
    reset_election_timer(r);

    uint64_t si = msg->last_log_index;
    uint64_t st = msg->last_log_term;
    if (si <= r->commit_index) {
        send_ae_reply(r, msg->from, 1, si);
        return;
    }
    if (msg->n_entries != 1 || !msg->entries || !r->cb.install_snapshot) {
        send_ae_reply(r, msg->from, 0, r->commit_index);
        return;
    }
    const GV_RaftEntry *blob = &msg->entries[0];
    uint64_t off = msg->prev_log_index;
    uint64_t total = msg->prev_log_term;
    if (off == 0 && total == 0) total = blob->len;
    if (total > RAFT_MAX_SNAPSHOT_BYTES || off > total ||
        blob->len > total - off || (blob->len && !blob->data)) {
        send_ae_reply(r, msg->from, 0, r->commit_index);
        return;
    }

    int same = r->rx_index == si && r->rx_term == st && r->rx_total == (size_t)total;
    if (same && off + blob->len <= r->rx_len) {
        send_snapshot_reply(r, msg->from, si, 1, r->rx_len);
        return;
    }
    if (!same || off != r->rx_len) {
        if (off != 0) {
            send_snapshot_reply(r, msg->from, si, 0, same ? r->rx_len : 0);
            return;
        }
        snapshot_rx_reset(r);
        if (total) {
            r->rx_buf = (uint8_t *)gv_alloc((size_t)total);
            if (!r->rx_buf) { send_ae_reply(r, msg->from, 0, r->commit_index); return; }
        }
        r->rx_index = si;
        r->rx_term = st;
        r->rx_total = (size_t)total;
    }
    if (blob->len) memcpy(r->rx_buf + r->rx_len, blob->data, blob->len);
    r->rx_len += blob->len;
    if (r->rx_len < r->rx_total) {
        send_snapshot_reply(r, msg->from, si, 1, r->rx_len);
        return;
    }

    uint8_t *data = r->rx_buf;
    size_t len = r->rx_total;
    if (r->cb.install_snapshot(r->cb.ctx, si, st, data, len) != 0) {
        snapshot_rx_reset(r);
        send_ae_reply(r, msg->from, 0, r->commit_index);
        return;
    }
    r->rx_buf = NULL;
    snapshot_rx_reset(r);
    const GV_RaftEntry *at = entry_at(r, si);
    if (at && at->term == st) log_drop_prefix(r, (size_t)(si - r->snap_index));
    else log_drop_prefix(r, r->log_len);
    gv_free(r->snap_data);
    r->snap_data = data;
    r->snap_len = len;
    r->snap_index = si;
    r->snap_term = st;
    r->commit_index = si;
    r->last_applied = si;
    if (r->cb.persist_commit) r->cb.persist_commit(r->cb.ctx, si);
    send_ae_reply(r, msg->from, 1, si);
}

static void handle_install_snapshot_resp(GV_Raft *r, const GV_RaftMsg *msg) {
    if (msg->term > r->current_term) { become_follower(r, msg->term); return; }
    if (r->role != GV_RAFT_LEADER || msg->term != r->current_term) return;
    int slot = peer_slot(r, msg->from);
    if (slot < 0 || r->next_index[slot] > r->snap_index) return;
    if (msg->last_log_index != r->snap_index) {
        r->snap_offset[slot] = 0;
        return;
    }
    uint64_t have = msg->match_index > r->snap_len ? 0 : msg->match_index;
    if (msg->success && have <= r->snap_offset[slot]) return;
    r->snap_offset[slot] = have;
    send_snapshot(r, slot);
}

static void handle_append_entries_resp(GV_Raft *r, const GV_RaftMsg *msg) {
    if (msg->term > r->current_term) { become_follower(r, msg->term); return; }
    if (r->role != GV_RAFT_LEADER || msg->term != r->current_term) return;
    int slot = peer_slot(r, msg->from);
    if (slot < 0) return;

    r->snap_offset[slot] = 0;
    if (msg->success) {
        uint64_t m = msg->match_index > last_log_index(r) ? last_log_index(r) : msg->match_index;
        if (m > r->match_index[slot]) r->match_index[slot] = m;
        if (!r->replicating[slot]) {
            r->replicating[slot] = 1;
            r->next_index[slot] = r->match_index[slot] + 1;
        } else if (r->next_index[slot] < r->match_index[slot] + 1) {
            r->next_index[slot] = r->match_index[slot] + 1;
        }
        advance_commit(r);
        if (r->role == GV_RAFT_LEADER) replicate_to(r, slot, 0);
    } else {
        uint64_t ni = r->next_index[slot] > 1 ? r->next_index[slot] - 1 : 1;
        if (msg->match_index + 1 < ni) ni = msg->match_index + 1;
        if (ni < r->match_index[slot] + 1) ni = r->match_index[slot] + 1;
        r->next_index[slot] = ni;
        r->replicating[slot] = 0;
        send_append_entries(r, slot);
    }
}

void raft_config_init(GV_RaftConfig *cfg) {
    if (!cfg) return;
    cfg->election_timeout_min_ms = 150;
    cfg->election_timeout_max_ms = 300;
    cfg->heartbeat_ms = 50;
    cfg->max_append_entries = 64;
    cfg->max_append_bytes = 256u * 1024u;
    cfg->max_inflight_msgs = 8;
    cfg->pre_vote = 1;
}

static void raft_free_arrays(GV_Raft *r) {
    gv_free(r->peers); gv_free(r->next_index); gv_free(r->match_index);
    gv_free(r->voted_by); gv_free(r->replicating); gv_free(r->match_scratch);
    gv_free(r->snap_offset);
}

GV_Raft *raft_create(int id, const int *peers, size_t n_peers,
                     const GV_RaftConfig *cfg, const GV_RaftCallbacks *cb) {
    if (!cb || !cb->send || (!cb->apply && !cb->apply_checked)) return NULL;
    if (n_peers && !peers) return NULL;
    GV_Raft *r = (GV_Raft *)gv_calloc(1, sizeof(GV_Raft));
    if (!r) return NULL;
    r->id = id;
    r->n_peers = n_peers;
    if (n_peers) {
        r->peers       = (int *)gv_alloc(n_peers * sizeof(int));
        r->next_index  = (uint64_t *)gv_calloc(n_peers, sizeof(uint64_t));
        r->match_index = (uint64_t *)gv_calloc(n_peers, sizeof(uint64_t));
        r->voted_by    = (uint8_t *)gv_calloc(n_peers, sizeof(uint8_t));
        r->replicating = (uint8_t *)gv_calloc(n_peers, sizeof(uint8_t));
        r->snap_offset = (uint64_t *)gv_calloc(n_peers, sizeof(uint64_t));
    }
    r->match_scratch = (uint64_t *)gv_calloc(n_peers + 1, sizeof(uint64_t));
    if (!r->match_scratch || (n_peers && (!r->peers || !r->next_index || !r->match_index ||
                                          !r->voted_by || !r->replicating || !r->snap_offset))) {
        raft_free_arrays(r);
        gv_free(r);
        return NULL;
    }
    if (n_peers) memcpy(r->peers, peers, n_peers * sizeof(int));
    r->majority = (n_peers + 1) / 2 + 1;
    r->voted_for = -1;
    r->role = GV_RAFT_FOLLOWER;
    r->leader_id = -1;
    if (cfg) r->cfg = *cfg;
    else raft_config_init(&r->cfg);
    if (r->cfg.max_append_entries == 0) r->cfg.max_append_entries = 64;
    if (r->cfg.max_append_bytes == 0) r->cfg.max_append_bytes = 256u * 1024u;
    if (r->cfg.max_inflight_msgs == 0) r->cfg.max_inflight_msgs = 8;
    r->cb = *cb;
    r->rng = (uint32_t)id * 2654435761u + 1u;
    reset_election_timer(r);
    return r;
}

void raft_tick(GV_Raft *r, uint32_t ms) {
    if (!r) return;
    apply_committed(r);
    if (r->role == GV_RAFT_LEADER) {
        r->heartbeat_elapsed += ms;
        if (r->heartbeat_elapsed >= r->cfg.heartbeat_ms) {
            r->heartbeat_elapsed = 0;
            for (size_t i = 0; i < r->n_peers; i++) replicate_to(r, (int)i, 1);
        }
    } else {
        r->election_elapsed += ms;
        if (r->election_elapsed >= r->election_timeout) {
            if (r->cfg.pre_vote) become_pre_candidate(r);
            else become_candidate(r);
        }
    }
}

/** @brief Start an election now instead of waiting for the election timeout. */
int raft_campaign(GV_Raft *r) {
    if (!r) return -1;
    if (r->role != GV_RAFT_LEADER) become_candidate(r);
    return r->role == GV_RAFT_LEADER ? 0 : 1;
}

void raft_step(GV_Raft *r, int from, const GV_RaftMsg *msg) {
    if (!r || !msg) return;
    if (msg->from != from || msg->from == r->id || peer_slot(r, msg->from) < 0) return;
    switch (msg->type) {
        case GV_RAFT_MSG_REQUEST_VOTE:        handle_request_vote(r, msg); break;
        case GV_RAFT_MSG_REQUEST_VOTE_RESP:   handle_request_vote_resp(r, msg); break;
        case GV_RAFT_MSG_APPEND_ENTRIES:      handle_append_entries(r, msg); break;
        case GV_RAFT_MSG_APPEND_ENTRIES_RESP: handle_append_entries_resp(r, msg); break;
        case GV_RAFT_MSG_INSTALL_SNAPSHOT:    handle_install_snapshot(r, msg); break;
        case GV_RAFT_MSG_INSTALL_SNAPSHOT_RESP: handle_install_snapshot_resp(r, msg); break;
        case GV_RAFT_MSG_PRE_VOTE:            handle_pre_vote(r, msg); break;
        case GV_RAFT_MSG_PRE_VOTE_RESP:       handle_pre_vote_resp(r, msg); break;
        default: break;
    }
}

int raft_submit_batch(GV_Raft *r, const GV_RaftEntry *cmds, size_t n,
                      uint64_t *first_index_out) {
    if (!r || r->role != GV_RAFT_LEADER || n == 0 || !cmds) return -1;
    uint64_t durable_len = last_log_index(r);
    for (size_t i = 0; i < n; i++) {
        if (cmds[i].len == 0 || !cmds[i].data ||
            log_append(r, r->current_term, cmds[i].data, cmds[i].len) != 0) {
            log_drop(r, durable_len);
            return -1;
        }
    }
    if (log_sync(r, durable_len) != 0) return -1;
    if (first_index_out) *first_index_out = durable_len + 1;
    for (size_t i = 0; i < r->n_peers; i++) replicate_to(r, (int)i, 0);
    advance_commit(r); /* single-node clusters commit right away */
    return 0;
}

int raft_submit(GV_Raft *r, const void *data, size_t len, uint64_t *index_out) {
    GV_RaftEntry e = { 0, (void *)data, len };
    uint64_t first = 0;
    if (raft_submit_batch(r, &e, 1, &first) != 0) return -1;
    if (index_out) *index_out = first;
    return 0;
}

int raft_compact(GV_Raft *r, uint64_t index, const void *data, size_t len) {
    if (!r || index <= r->snap_index || index > r->last_applied || (len && !data)) return -1;
    void *copy = NULL;
    if (len) {
        copy = gv_alloc(len);
        if (!copy) return -1;
        memcpy(copy, data, len);
    }
    uint64_t term = log_term_at(r, index);
    log_drop_prefix(r, (size_t)(index - r->snap_index));
    gv_free(r->snap_data);
    r->snap_data = copy;
    r->snap_len = len;
    r->snap_index = index;
    r->snap_term = term;
    for (size_t i = 0; i < r->n_peers; i++) r->snap_offset[i] = 0;
    return 0;
}

int raft_restore_snapshot(GV_Raft *r, uint64_t index, uint64_t term,
                          const void *data, size_t len) {
    if (!r || r->log_len || r->snap_index || (len && !data)) return -1;
    void *copy = NULL;
    if (len) {
        copy = gv_alloc(len);
        if (!copy) return -1;
        memcpy(copy, data, len);
    }
    r->snap_data = copy;
    r->snap_len = len;
    r->snap_index = index;
    r->snap_term = term;
    r->commit_index = index;
    r->last_applied = index;
    return 0;
}

int raft_restore(GV_Raft *r, uint64_t current_term, int voted_for,
                 uint64_t commit_index, const GV_RaftEntry *entries,
                 size_t n_entries) {
    if (!r) return -1;
    if (n_entries && !entries) return -1;
    r->current_term = current_term;
    r->voted_for = voted_for;
    for (size_t i = 0; i < n_entries; i++) {
        if (log_append_ex(r, entries[i].term, entries[i].data, entries[i].len, 0) != 0)
            return -1;
    }
    if (commit_index > last_log_index(r)) commit_index = last_log_index(r);
    if (commit_index > r->commit_index) {
        r->commit_index = commit_index;
        apply_committed(r);
    }
    return 0;
}

GV_RaftRole raft_role(const GV_Raft *r)            { return r ? r->role : GV_RAFT_FOLLOWER; }
uint64_t    raft_current_term(const GV_Raft *r)    { return r ? r->current_term : 0; }
int         raft_leader_id(const GV_Raft *r)       { return r ? r->leader_id : -1; }
uint64_t    raft_commit_index(const GV_Raft *r)    { return r ? r->commit_index : 0; }
uint64_t    raft_last_log_index(const GV_Raft *r)  { return r ? last_log_index(r) : 0; }
int         raft_voted_for(const GV_Raft *r)       { return r ? r->voted_for : -1; }
uint64_t    raft_applied_index(const GV_Raft *r)   { return r ? r->last_applied : 0; }
uint64_t    raft_snapshot_index(const GV_Raft *r)  { return r ? r->snap_index : 0; }
uint64_t    raft_log_term_at(const GV_Raft *r, uint64_t index) { return r ? log_term_at(r, index) : 0; }

void raft_destroy(GV_Raft *r) {
    if (!r) return;
    for (size_t i = 0; i < r->log_len; i++) gv_free(r->log[i].data);
    gv_free(r->log);
    gv_free(r->snap_data);
    gv_free(r->rx_buf);
    raft_free_arrays(r);
    gv_free(r);
}
