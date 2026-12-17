/**
 * @file shard_rpc.h
 * @brief Minimal TCP transport for distributed k-NN search across shard nodes.
 *
 * Turns the in-process shard_search() into a networked one: a node runs
 * shard_rpc_serve() to answer search requests against its local shards, and a
 * coordinator calls shard_rpc_search() to query a remote node and merge the
 * results with its own (via the same distance-ordered top-k merge).
 *
 * Wire format is a fixed binary frame; a cluster is assumed homogeneous
 * (matching float/size endianness), as is typical for internal DB RPC.
 *
 * Authentication: when the listener has a shared secret (config or the
 * GV_CLUSTER_SECRET environment variable) every search and membership request
 * runs a challenge-response: the server sends a random nonce, the client MACs
 * the request with HMAC-SHA256 over both nonces, and the server MACs its reply
 * the same way. Every raft frame must end with HMAC-SHA256(secret, preceding
 * bytes) or the link is dropped. A listener without a secret only starts when
 * allow_unauthenticated is set explicitly.
 */

#ifndef GIGAVECTOR_GV_SHARD_RPC_H
#define GIGAVECTOR_GV_SHARD_RPC_H

#include <stddef.h>
#include <stdint.h>

#include "core/types.h"       /* GV_SearchResult */
#include "search/distance.h"  /* GV_DistanceType */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GV_ShardManager GV_ShardManager;
typedef struct GV_ShardRpcServer GV_ShardRpcServer;

/** Listener settings for shard_rpc_serve_ex(). */
typedef struct {
    const char *bind_addr;          /**< IPv4 address to bind; NULL or "" binds 127.0.0.1. */
    uint16_t port;                  /**< Port to bind (0 = ephemeral). */
    const unsigned char *secret;    /**< Shared cluster secret; NULL falls back to GV_CLUSTER_SECRET. */
    size_t secret_len;              /**< Length of @c secret in bytes. */
    int allow_unauthenticated;      /**< INSECURE opt-in: serve without any secret (default 0 refuses to start). */
    uint32_t lane_idle_timeout_ms;  /**< Close a raft link that stays silent this long (0 = 60000). */
} GV_ShardRpcConfig;

/** Client credentials for the *_auth calls; a NULL or empty secret falls back to GV_CLUSTER_SECRET. */
typedef struct {
    const unsigned char *secret;    /**< Shared cluster secret. */
    size_t secret_len;              /**< Length of @c secret in bytes. */
} GV_ShardRpcAuth;

/** @brief Fill @p cfg with defaults (loopback, ephemeral port, no secret, authentication required). */
void shard_rpc_config_init(GV_ShardRpcConfig *cfg);

/**
 * @brief Start a listener with explicit settings.
 * @return Server handle, or NULL on error or when no secret is available and
 *         allow_unauthenticated is not set.
 */
GV_ShardRpcServer *shard_rpc_serve_ex(GV_ShardManager *mgr, const GV_ShardRpcConfig *cfg);

/**
 * @brief Start a search-serving listener bound to a shard manager.
 *
 * A worker pool answers requests with shard_search() over @p mgr's local shards;
 * raft links get a dedicated thread each. Pass port 0 to bind an ephemeral port
 * (retrieve it with shard_rpc_server_port()). The secret comes from
 * GV_CLUSTER_SECRET; without it the call fails (use shard_rpc_serve_ex() with
 * allow_unauthenticated to opt out).
 *
 * @return Server handle, or NULL on error.
 */
GV_ShardRpcServer *shard_rpc_serve(GV_ShardManager *mgr,
                                   const char *bind_addr, uint16_t port);

/** @brief Actual listening port (useful after binding port 0). */
uint16_t shard_rpc_server_port(const GV_ShardRpcServer *server);

/**
 * @brief Fill @p out with this node's membership list (e.g. newline-separated
 *        "host:port" addresses). @return byte length written, or -1.
 */
typedef int (*GV_MembersProviderFn)(char *out, size_t out_sz, void *ctx);

/**
 * @brief Register a membership provider so the listener also answers peer
 *        membership pulls over the same port (used for gossip discovery).
 */
void shard_rpc_set_members_provider(GV_ShardRpcServer *server,
                                    GV_MembersProviderFn fn, void *ctx);

/**
 * @brief Pull a peer's membership list into @p out (NUL-terminated).
 * @return byte length, or -1 on error (peer unreachable / no provider).
 */
int shard_rpc_fetch_members(const char *host, uint16_t port,
                            char *out, size_t out_sz);

/** @brief shard_rpc_fetch_members() with an explicit connect/IO timeout in milliseconds. */
int shard_rpc_fetch_members_timeout(const char *host, uint16_t port,
                                    char *out, size_t out_sz, uint32_t timeout_ms);

/** @brief shard_rpc_fetch_members_timeout() with explicit credentials (@p auth may be NULL). */
int shard_rpc_fetch_members_auth(const char *host, uint16_t port, const GV_ShardRpcAuth *auth,
                                 char *out, size_t out_sz, uint32_t timeout_ms);

/** @brief Handler for an inbound raft message payload. */
typedef void (*GV_RaftMsgHandler)(const void *bytes, size_t len, void *ctx);

/** @brief Handler for an inbound raft message that also receives the sender's numeric IP. */
typedef void (*GV_RaftMsgHandlerEx)(const void *bytes, size_t len,
                                    const char *peer_ip, void *ctx);

/** @brief Register a handler for inbound raft messages; NULL unregisters and waits for in-flight calls. */
void shard_rpc_set_raft_handler(GV_ShardRpcServer *server,
                                GV_RaftMsgHandler fn, void *ctx);

/** @brief Like shard_rpc_set_raft_handler() but the handler also gets the peer IP. */
void shard_rpc_set_raft_handler_ex(GV_ShardRpcServer *server,
                                   GV_RaftMsgHandlerEx fn, void *ctx);

/**
 * @brief Fire-and-forget delivery of a serialized raft message to a peer.
 * @return 0 on success, -1 if the peer is unreachable.
 */
int shard_rpc_send_raft(const char *host, uint16_t port,
                        const void *bytes, size_t len);

/**
 * @brief Open a persistent raft link to a peer.
 * @param io_timeout_ms Write stall timeout (0 = none).
 * @return Connected socket, or -1.
 */
int shard_rpc_raft_connect(const char *host, uint16_t port, uint32_t connect_timeout_ms,
                           uint32_t io_timeout_ms);

/**
 * @brief Send one raft frame over a link from shard_rpc_raft_connect().
 * @return 0 on success, -1 if the link must be closed.
 */
int shard_rpc_raft_write(int fd, const void *bytes, size_t len);

/**
 * @brief Split "host:port" into @p host and @p port.
 * @return 0 on success, -1 on a malformed address.
 */
int shard_rpc_split_addr(const char *addr, char *host, size_t hostsz, uint16_t *port);

/** @brief Stop the listener, join its thread, and free the handle (NULL-safe). */
void shard_rpc_server_stop(GV_ShardRpcServer *server);

/**
 * @brief Query a remote shard node for its top-k neighbours.
 *
 * @param host          Remote host.
 * @param port          Remote shard_rpc port.
 * @param query         Query vector.
 * @param dim           Query dimension.
 * @param k             Number of neighbours to request.
 * @param distance_type Distance metric.
 * @param results       Output array of at least @p k elements; returned vectors
 *                      are owned by the caller (free with gv_search_results_free).
 * @return Number of neighbours written (0..k), or -1 on error.
 */
int shard_rpc_search(const char *host, uint16_t port,
                     const float *query, size_t dim, size_t k,
                     GV_DistanceType distance_type, GV_SearchResult *results);

/** @brief shard_rpc_search() with explicit credentials (@p auth may be NULL). */
int shard_rpc_search_auth(const char *host, uint16_t port, const GV_ShardRpcAuth *auth,
                          const float *query, size_t dim, size_t k,
                          GV_DistanceType distance_type, GV_SearchResult *results);

/**
 * @brief Distributed k-NN across a shard manager's local AND remote shards.
 *
 * Runs shard_search() over the manager's local shards, then fans out once to
 * each distinct remote node (a shard with no attached local DB, its
 * node_address being that node's shard_rpc endpoint "host:port") via
 * shard_rpc_search(), and merges everything into a global top-k. A remote node
 * that is unreachable is skipped, yielding partial (best-effort) results rather
 * than failing the whole query.
 *
 * @param mgr           Shard manager (mix of local and remote shards).
 * @param query         Query vector.
 * @param dim           Query dimension (needed to serialize remote requests).
 * @param k             Number of neighbours to return.
 * @param distance_type Distance metric.
 * @param results       Output array of at least @p k elements (caller frees via
 *                      gv_search_results_free).
 * @return Number of neighbours written (0..k), or -1 on error.
 */
int shard_rpc_search_distributed(GV_ShardManager *mgr, const float *query,
                                 size_t dim, size_t k,
                                 GV_DistanceType distance_type,
                                 GV_SearchResult *results);

/** @brief One remote node to query in shard_rpc_search_targets(). */
typedef struct {
    const char *address;   /**< "host:port" of the node's shard_rpc listener. */
    int         node_id;   /**< Id echoed into result_nodes. */
} GV_ShardRpcTarget;

/**
 * @brief k-NN over @p targets (and optionally local shards), merged into a global top-k.
 * @param include_local  Non-zero to also search @p mgr's local shards.
 * @param local_node_id  Node id reported for local hits.
 * @param result_nodes   Optional output of @p k node ids.
 * @return Number of neighbours written (0..k), or -1 on error.
 */
int shard_rpc_search_targets(GV_ShardManager *mgr, int include_local, int local_node_id,
                             const GV_ShardRpcTarget *targets, size_t n_targets,
                             const float *query, size_t dim, size_t k,
                             GV_DistanceType distance_type,
                             GV_SearchResult *results, int *result_nodes);

/** @brief shard_rpc_search_targets() with explicit credentials (@p auth may be NULL). */
int shard_rpc_search_targets_auth(GV_ShardManager *mgr, const GV_ShardRpcAuth *auth,
                                  int include_local, int local_node_id,
                                  const GV_ShardRpcTarget *targets, size_t n_targets,
                                  const float *query, size_t dim, size_t k,
                                  GV_DistanceType distance_type,
                                  GV_SearchResult *results, int *result_nodes);

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_GV_SHARD_RPC_H */
