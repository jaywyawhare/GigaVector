#ifndef GIGAVECTOR_RAFT_H
#define GIGAVECTOR_RAFT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file raft.h
 * @brief Raft core: elections with PreVote, log replication, chunked InstallSnapshot.
 * Transport-agnostic: driven by raft_tick() and raft_step(), it sends through a callback.
 * Log indices are 1-based; 0 means none.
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
    GV_RAFT_MSG_INSTALL_SNAPSHOT_RESP = 6, /**< Snapshot chunk ack. */
    GV_RAFT_MSG_PRE_VOTE            = 7, /**< Non-binding vote probe for term+1. */
    GV_RAFT_MSG_PRE_VOTE_RESP       = 8
} GV_RaftMsgType;

/** One replicated log entry. */
typedef struct {
    uint64_t term;   /**< Term in which the entry was created by a leader. */
    void    *data;   /**< Command payload (owned by the log). */
    size_t   len;    /**< Payload length. */
} GV_RaftEntry;

/**
 * A Raft RPC message: AppendEntries carries a possibly empty run of entries, InstallSnapshot one chunk.
 * The entries are borrowed for the send/step call; a transport that queues a message must deep-copy them.
 */
typedef struct {
    GV_RaftMsgType type;
    uint64_t term;            /**< Sender's currentTerm. */
    int      from;            /**< Sender node id. */

    uint64_t last_log_index;  /**< Candidate's last log index. */
    uint64_t last_log_term;   /**< Candidate's last log term. */

    int      vote_granted;

    uint64_t prev_log_index;
    uint64_t prev_log_term;
    uint64_t leader_commit;
    const GV_RaftEntry *entries;
    size_t   n_entries;

    int      success;
    uint64_t match_index;     /**< Follower's last replicated index, or a match hint on rejection. */
} GV_RaftMsg;

/**
 * Callbacks into the host; any but send may be NULL, and without persist_log/truncate_log the log is in memory only.
 * - send:         deliver @p msg to node @p to; copy it to queue it.
 * - apply:        the entry at @p index is committed.
 * - persist:      make currentTerm/votedFor durable.
 * - persist_log:  make the entry at 1-based @p index durable BEFORE the append is acknowledged. Non-zero
 *                 rolls the append back, unacknowledged.
 * - truncate_log: durably delete the entries after 1-based @p keep_upto. Non-zero rejects the AppendEntries.
 * ctx must stay right after persist for positional initializers.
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
    int  (*apply_checked)(void *ctx, uint64_t index, const void *data, size_t len); /**< Replaces apply when set; non-zero retries the entry next tick. */
} GV_RaftCallbacks;

typedef struct {
    uint32_t election_timeout_min_ms; /**< Lower bound of the randomised election timeout. */
    uint32_t election_timeout_max_ms; /**< Upper bound (exclusive). */
    uint32_t heartbeat_ms;            /**< Leader heartbeat interval. */
    uint32_t max_append_entries;      /**< Max entries per AppendEntries (0 = default). */
    uint32_t max_append_bytes;        /**< Max payload bytes per AppendEntries (0 = default). */
    uint32_t max_inflight_msgs;       /**< Pipelined AppendEntries per follower (0 = default 8). */
    uint32_t pre_vote;                /**< Run PreVote before elections (default 1). */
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
 * @brief Reload term, vote and the durable log; call once, after raft_create() and before any tick or step.
 * The entries are in ascending order and are not passed to persist_log again. Entries up to @p commit_index
 * are applied again; pass 0 when unknown, since the log may end in an uncommitted tail.
 * @return 0 on success, -1 on error.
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

#endif
