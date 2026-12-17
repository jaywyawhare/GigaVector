#ifndef GIGAVECTOR_RAFT_H
#define GIGAVECTOR_RAFT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file raft.h
 * @brief A real Raft consensus core (leader election + log replication).
 *
 * This is a self-contained, transport-agnostic implementation of the Raft
 * algorithm (Ongaro & Ousterhout). It implements the parts the older simulated
 * replication lacked: per-entry {term,index} logs, RequestVote / AppendEntries
 * RPCs with the log-consistency check, commit advancement on a quorum of
 * matchIndex, randomised election timeouts, PreVote, chunked InstallSnapshot,
 * and the leader/candidate/follower state machine with the Raft safety rules.
 *
 * The core is driven by two entry points - raft_tick() (clock) and raft_step()
 * (an incoming message) - and emits outbound messages through a caller-supplied
 * send callback. That keeps it independent of any particular transport, so it
 * can run over TCP or inside a deterministic in-memory simulation for testing.
 *
 * Log indices are 1-based; index 0 is the empty sentinel.
 */

typedef enum {
    GV_RAFT_FOLLOWER  = 0,
    GV_RAFT_CANDIDATE = 1,
    GV_RAFT_LEADER    = 2
} GV_RaftRole;

typedef enum {
    GV_RAFT_MSG_REQUEST_VOTE       = 1,
    GV_RAFT_MSG_REQUEST_VOTE_RESP  = 2,
    GV_RAFT_MSG_APPEND_ENTRIES      = 3,
    GV_RAFT_MSG_APPEND_ENTRIES_RESP = 4,
    GV_RAFT_MSG_INSTALL_SNAPSHOT    = 5,
    GV_RAFT_MSG_INSTALL_SNAPSHOT_RESP = 6, /**< Chunk ack: match_index = snapshot bytes held, last_log_index = snapshot index. */
    GV_RAFT_MSG_PRE_VOTE            = 7, /**< Non-binding vote probe for term+1; changes no state on the receiver. */
    GV_RAFT_MSG_PRE_VOTE_RESP       = 8
} GV_RaftMsgType;

/** One replicated log entry. */
typedef struct {
    uint64_t term;   /**< Term in which the entry was created by a leader. */
    void    *data;   /**< Command payload (owned by the log). */
    size_t   len;    /**< Payload length. */
} GV_RaftEntry;

/**
 * A Raft RPC message. AppendEntries carries a (possibly empty) run of entries
 * and InstallSnapshot carries exactly one: a chunk of at most max_append_bytes of
 * the snapshot blob, at byte offset prev_log_index of a prev_log_term-byte blob
 * (offset 0 with total 0 means the entry is the whole blob); the pointer is
 * borrowed for the duration of the send/step call - a transport that queues the
 * message must deep-copy the entries of both message types.
 */
typedef struct {
    GV_RaftMsgType type;
    uint64_t term;            /**< Sender's currentTerm. */
    int      from;            /**< Sender node id. */

    /* RequestVote */
    uint64_t last_log_index;  /**< Candidate's last log index. */
    uint64_t last_log_term;   /**< Candidate's last log term. */

    /* RequestVoteResp */
    int      vote_granted;

    /* AppendEntries */
    uint64_t prev_log_index;
    uint64_t prev_log_term;
    uint64_t leader_commit;
    const GV_RaftEntry *entries;
    size_t   n_entries;

    /* AppendEntriesResp */
    int      success;
    uint64_t match_index;     /**< Follower's last replicated index, or a match hint on rejection. */
} GV_RaftMsg;

/**
 * Callbacks into the host environment.
 * - send:        deliver @p msg to node @p to (transport owns copying if it queues).
 * - apply:       a committed entry at @p index is ready to apply to the state machine.
 * - persist:     currentTerm/votedFor changed and should be made durable (may be NULL).
 * - persist_log: a log entry was appended at 1-based @p index and must be made
 *                durable BEFORE the append is acknowledged (may be NULL). Return
 *                0 on success, non-zero on a durable-write failure: the append is
 *                then rolled back and NOT acknowledged/committed, so a committed
 *                entry is never lost. On startup, replay the durable log via
 *                raft_restore() before the first tick.
 * - truncate_log:conflicting tail entries after 1-based @p keep_upto must be
 *                deleted from the durable store (may be NULL). Return 0 on
 *                success, non-zero on failure (the AppendEntries is then rejected).
 *
 * persist_log/truncate_log being NULL preserves the older in-memory-only
 * behaviour (no durability), which is fine for tests and simulations.
 *
 * ctx stays immediately after persist so older positional initializers
 * ({send, apply, persist, ctx}) keep assigning it correctly; the trailing
 * callbacks then default to NULL.
 */
typedef struct {
    void (*send)(void *ctx, int to, const GV_RaftMsg *msg);
    void (*apply)(void *ctx, uint64_t index, const void *data, size_t len);
    void (*persist)(void *ctx, uint64_t current_term, int voted_for);
    void *ctx;
    int  (*persist_log)(void *ctx, uint64_t index, uint64_t term,
                        const void *data, size_t len);
    int  (*truncate_log)(void *ctx, uint64_t keep_upto);
    int  (*persist_vote)(void *ctx, uint64_t current_term, int voted_for); /**< Durable persist; non-zero blocks the vote (may be NULL). */
    int  (*sync_log)(void *ctx); /**< Flush buffered persist_log writes once per batch; non-zero rolls it back (may be NULL). */
    int  (*install_snapshot)(void *ctx, uint64_t index, uint64_t term,
                             const void *data, size_t len); /**< Restore and persist a leader snapshot; non-zero rejects it (may be NULL). */
    void (*persist_commit)(void *ctx, uint64_t commit_index); /**< Lazily record the commit index (may be NULL). */
    int  (*apply_checked)(void *ctx, uint64_t index, const void *data, size_t len); /**< Used instead of apply when set; non-zero leaves the entry unapplied and retries it on the next tick. */
} GV_RaftCallbacks;

typedef struct {
    uint32_t election_timeout_min_ms; /**< Lower bound of the randomised election timeout. */
    uint32_t election_timeout_max_ms; /**< Upper bound (exclusive). */
    uint32_t heartbeat_ms;            /**< Leader heartbeat interval. */
    uint32_t max_append_entries;      /**< Max entries per AppendEntries (0 = default). */
    uint32_t max_append_bytes;        /**< Max payload bytes per AppendEntries (0 = default). */
    uint32_t max_inflight_msgs;       /**< Pipelined AppendEntries per follower (0 = default 8). */
    uint32_t pre_vote;                /**< Probe a majority before bumping the term so a rejoining node cannot depose a live leader (default 1). */
} GV_RaftConfig;

typedef struct GV_Raft GV_Raft;

/** Fill @p cfg with sensible defaults (150-300ms election, 50ms heartbeat). */
void raft_config_init(GV_RaftConfig *cfg);

/**
 * @brief Create a Raft node.
 * @param id This node's id.
 * @param peers Array of the OTHER nodes' ids.
 * @param n_peers Number of peers (cluster size = n_peers + 1).
 * @param cfg Timing config (NULL for defaults).
 * @param cb Host callbacks (send and apply required; persist optional).
 * @return Node handle, or NULL on error.
 */
GV_Raft *raft_create(int id, const int *peers, size_t n_peers,
                     const GV_RaftConfig *cfg, const GV_RaftCallbacks *cb);

/**
 * @brief Restore durable state into a freshly-created node on startup.
 *
 * Reloads the persisted currentTerm/votedFor and replays the durable log
 * (entries in ascending index order). Call this once, after raft_create() and
 * before the first raft_tick()/raft_step(). Replayed entries are NOT re-emitted
 * to persist_log (they are already durable).
 *
 * @p commit_index is the last index the host knows was committed (0 if unknown).
 * The entries up to it are re-applied to the state machine via the apply
 * callback, so a recovered node (notably a single-node cluster, which has no
 * leader to re-advance the commit index) does not come back with an empty state
 * machine. On a multi-node restart, pass 0 (or the persisted commit index) and
 * let the leader re-advance commitment; do not assume every durable entry is
 * committed, since the log may carry an uncommitted tail.
 *
 * Returns 0 on success, -1 on error.
 */
int raft_restore(GV_Raft *r, uint64_t current_term, int voted_for,
                 uint64_t commit_index, const GV_RaftEntry *entries,
                 size_t n_entries);

/**
 * @brief Restore a durable snapshot into a freshly-created node, before raft_restore().
 * @return 0 on success, -1 on error.
 */
int raft_restore_snapshot(GV_Raft *r, uint64_t index, uint64_t term,
                          const void *data, size_t len);

/** @brief Advance the internal clock by @p ms; may trigger elections/heartbeats. */
void raft_tick(GV_Raft *r, uint32_t ms);

/**
 * @brief Start an election immediately.
 * @return 0 if now leader, 1 if votes are pending, -1 on error.
 */
int raft_campaign(GV_Raft *r);

/** @brief Process an incoming message from node @p from. */
void raft_step(GV_Raft *r, int from, const GV_RaftMsg *msg);

/**
 * @brief Leader-only: append a non-empty client command to the log for replication.
 * @param index_out Output: the assigned 1-based log index (may be NULL).
 * @return 0 if accepted (this node is leader), -1 otherwise.
 */
int raft_submit(GV_Raft *r, const void *data, size_t len, uint64_t *index_out);

/**
 * @brief Leader-only: append @p n commands with a single durable sync.
 * @param first_index_out Output: index of the first appended command (may be NULL).
 * @return 0 if every command was accepted, -1 otherwise.
 */
int raft_submit_batch(GV_Raft *r, const GV_RaftEntry *cmds, size_t n,
                      uint64_t *first_index_out);

/**
 * @brief Drop log entries up to the applied @p index behind a durably persisted snapshot.
 * @return 0 on success, -1 on error.
 */
int raft_compact(GV_Raft *r, uint64_t index, const void *data, size_t len);

GV_RaftRole raft_role(const GV_Raft *r);
uint64_t    raft_current_term(const GV_Raft *r);
int         raft_leader_id(const GV_Raft *r);        /**< Believed leader, or -1. */
uint64_t    raft_commit_index(const GV_Raft *r);
uint64_t    raft_last_log_index(const GV_Raft *r);
int         raft_voted_for(const GV_Raft *r);
uint64_t    raft_applied_index(const GV_Raft *r);    /**< Highest index handed to the state machine. */
uint64_t    raft_snapshot_index(const GV_Raft *r);   /**< Index of the latest snapshot (0 = none). */

/** @brief Read the term of the log entry at 1-based @p index (0 if out of range or compacted). */
uint64_t    raft_log_term_at(const GV_Raft *r, uint64_t index);

/** @brief Destroy the node and free its log. Safe with NULL. */
void raft_destroy(GV_Raft *r);

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_RAFT_H */
