/**
 * @file cluster.c
 * @brief Cluster management implementation.
 */

#include <stdatomic.h>
#include "admin/cluster.h"
#include "admin/shard_rpc.h"
#include "admin/raft.h"
#include "admin/raft_log.h"
#include "core/memory.h"
#include "core/utils.h"
#include "security/crypto.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <pthread.h>
#include <time.h>
#ifndef _WIN32
#include <unistd.h>
#include <netdb.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#endif
#include "core/compat.h"

#define MAX_NODES 64

typedef struct {
    char *node_id;
    char *address;
    GV_NodeRole role;
    GV_NodeState state;
    uint32_t *shard_ids;
    size_t shard_count;
    uint64_t last_heartbeat;
    uint64_t last_seen_ms;
    uint32_t shard_id;
    double load;
} NodeEntry;

#define RAFT_PEER_QUEUE_CAP      1024
#define RAFT_CONNECT_TIMEOUT_MS  500u
#define RAFT_IO_TIMEOUT_MS       2000u
#define RAFT_BACKOFF_MIN_MS      50u
#define RAFT_BACKOFF_MAX_MS      2000u
#define RAFT_TICK_MS             10u
#define RAFT_MAC_LEN             32u
#define RAFT_COMPACT_THRESHOLD   4096u
#define CLUSTER_COMMIT_WAIT_MS   5000u
#define CLUSTER_OP_ASSIGN_SHARD  1
#define CLUSTER_CMD_LEN          13u

typedef struct RaftFrame {
    struct RaftFrame *next;
    size_t len;
    uint8_t bytes[];
} RaftFrame;

typedef struct {
    struct GV_Cluster *c;
    int             id;
    char            host[256];
    uint16_t        port;
    char            ip[64];
    pthread_t       thread;
    int             started;
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    RaftFrame      *head, *tail;
    size_t          qlen;
    int             fd;
    int             stop;
    int             inited;  /**< mu and cv initialised. */
} RaftPeer;

typedef struct ClusterProposal {
    uint8_t  cmd[CLUSTER_CMD_LEN];
    uint64_t index;
    uint64_t term;
    int      state;
    struct ClusterProposal *next;
} ClusterProposal;

typedef struct { uint64_t shard; int node; } Placement;

struct GV_Cluster {
    GV_ClusterConfig config;
    char *local_node_id;
    GV_ShardManager *shard_mgr;
    GV_ShardRpcServer *rpc_server;   /* serves distributed search to peers */

    GV_Raft         *raft;
    pthread_mutex_t  raft_lock;
    pthread_t        raft_thread;
    _Atomic int      raft_running;
    char           **raft_addrs;     /* index -> "host:port" */
    size_t           raft_n;
    int              raft_my_index;
    RaftPeer        *raft_peers;
    GV_RaftLog      *raft_log;       /* durable log+vote when config.raft_data_dir is set (else NULL) */
    unsigned char   *secret;
    size_t           secret_len;
    ClusterProposal *pending_head, *pending_tail;

    Placement       *placement;
    size_t           placement_n, placement_cap;

    NodeEntry nodes[MAX_NODES];
    size_t node_count;

    pthread_t heartbeat_thread;
    int heartbeat_running;
    _Atomic int stop_requested;

    pthread_rwlock_t rwlock;
    pthread_mutex_t state_mutex;
    pthread_cond_t ready_cond;
    int is_ready;
};

static const GV_ClusterConfig DEFAULT_CONFIG = {
    .node_id = NULL,
    .listen_address = "0.0.0.0:7000",
    .seed_nodes = NULL,
    .role = GV_NODE_DATA,
    .heartbeat_interval_ms = 1000,
    .failure_timeout_ms = 5000,
    .raft_data_dir = NULL,
    .allow_unauthenticated = 0
};

void cluster_config_init(GV_ClusterConfig *config) {
    if (!config) return;
    *config = DEFAULT_CONFIG;
}

static uint64_t mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000u + (uint64_t)ts.tv_nsec / 1000000u;
}

static char *generate_node_id(void) {
    char id[64];
    snprintf(id, sizeof(id), "node-%lx-%d",
             (unsigned long)time(NULL), (int)getpid());
    return gv_dup_cstr(id);
}

static void cluster_gossip_pull(GV_Cluster *cluster);
static void cluster_raft_shutdown(GV_Cluster *cluster);

static NodeEntry *find_node(GV_Cluster *cluster, const char *node_id) {
    for (size_t i = 0; i < cluster->node_count; i++) {
        if (strcmp(cluster->nodes[i].node_id, node_id) == 0) {
            return &cluster->nodes[i];
        }
    }
    return NULL;
}

static NodeEntry *find_node_by_addr(GV_Cluster *cluster, const char *addr) {
    for (size_t i = 0; i < cluster->node_count; i++) {
        if (cluster->nodes[i].address && strcmp(cluster->nodes[i].address, addr) == 0)
            return &cluster->nodes[i];
    }
    return NULL;
}

/** @brief Register @p addr as a remote shard under an address-derived id. */
static uint32_t cluster_add_remote_shard(GV_Cluster *c, const char *addr) {
    uint32_t id = gv_fnv1a(addr, strlen(addr)) | 1u;
    for (int probe = 0; probe < 16; probe++, id += 2) {
        GV_ShardInfo info;
        if (shard_get_info(c->shard_mgr, id, &info) == 0) {
            int same = info.node_address && strcmp(info.node_address, addr) == 0;
            gv_free(info.node_address);
            if (same) return id;
            continue;
        }
        if (shard_add(c->shard_mgr, id, addr) == 0) return id;
    }
    return 0;
}

/** @brief Set a node's state and mirror it onto its shard (caller holds wrlock). */
static void cluster_set_node_state(GV_Cluster *c, NodeEntry *n, GV_NodeState st) {
    if (n->state == st) return;
    n->state = st;
    if (n->shard_id)
        shard_set_state(c->shard_mgr, n->shard_id,
                        st == GV_NODE_DEAD ? GV_SHARD_OFFLINE : GV_SHARD_ACTIVE);
}

static void *heartbeat_thread_func(void *arg) {
    GV_Cluster *cluster = (GV_Cluster *)arg;

    while (!cluster->stop_requested) {
        usleep(cluster->config.heartbeat_interval_ms * 1000);
        if (cluster->stop_requested) break;

        cluster_gossip_pull(cluster);

        pthread_rwlock_wrlock(&cluster->rwlock);
        uint64_t now = mono_ms();
        for (size_t i = 0; i < cluster->node_count; i++) {
            NodeEntry *n = &cluster->nodes[i];
            if (strcmp(n->node_id, cluster->local_node_id) == 0) {
                n->last_heartbeat = (uint64_t)time(NULL);
                n->last_seen_ms = now;
                continue;
            }
            if ((n->state == GV_NODE_ACTIVE || n->state == GV_NODE_JOINING) &&
                now > n->last_seen_ms && now - n->last_seen_ms > cluster->config.failure_timeout_ms)
                cluster_set_node_state(cluster, n, GV_NODE_DEAD);
        }
        pthread_rwlock_unlock(&cluster->rwlock);
    }
    return NULL;
}

GV_Cluster *cluster_create(const GV_ClusterConfig *config) {
    GV_Cluster *cluster = gv_calloc(1, sizeof(GV_Cluster));
    if (!cluster) return NULL;

    cluster->config = config ? *config : DEFAULT_CONFIG;
    cluster->local_node_id = cluster->config.node_id ? gv_dup_cstr(cluster->config.node_id)
                                                     : generate_node_id();

    cluster->shard_mgr = shard_manager_create(NULL);
    if (!cluster->local_node_id || !cluster->shard_mgr) goto fail_mgr;
    if (pthread_rwlock_init(&cluster->rwlock, NULL) != 0) goto fail_mgr;
    if (pthread_mutex_init(&cluster->state_mutex, NULL) != 0) goto fail_rw;
    if (pthread_cond_init(&cluster->ready_cond, NULL) != 0) goto fail_state;
    if (pthread_mutex_init(&cluster->raft_lock, NULL) != 0) {
        pthread_cond_destroy(&cluster->ready_cond);
        goto fail_state;
    }

    const char *secret = getenv("GV_CLUSTER_SECRET");
    if (secret && secret[0]) cluster_set_secret(cluster, secret);

    NodeEntry *local = &cluster->nodes[0];
    local->node_id = gv_dup_cstr(cluster->local_node_id);
    local->address = cluster->config.listen_address ? gv_dup_cstr(cluster->config.listen_address) : NULL;
    local->role = cluster->config.role;
    local->state = GV_NODE_JOINING;
    local->last_heartbeat = (uint64_t)time(NULL);
    local->last_seen_ms = mono_ms();
    cluster->node_count = 1;
    return cluster;

fail_state:
    pthread_mutex_destroy(&cluster->state_mutex);
fail_rw:
    pthread_rwlock_destroy(&cluster->rwlock);
fail_mgr:
    shard_manager_destroy(cluster->shard_mgr);
    gv_free(cluster->local_node_id);
    gv_free(cluster);
    return NULL;
}

void cluster_destroy(GV_Cluster *cluster) {
    if (!cluster) return;

    cluster_stop(cluster);

    if (cluster->rpc_server) {
        shard_rpc_server_stop(cluster->rpc_server);
        cluster->rpc_server = NULL;
    }
    cluster_raft_shutdown(cluster);

    for (size_t i = 0; i < cluster->node_count; i++) {
        gv_free(cluster->nodes[i].node_id);
        gv_free(cluster->nodes[i].address);
        gv_free(cluster->nodes[i].shard_ids);
    }

    pthread_cond_destroy(&cluster->ready_cond);
    pthread_mutex_destroy(&cluster->raft_lock);
    pthread_mutex_destroy(&cluster->state_mutex);
    pthread_rwlock_destroy(&cluster->rwlock);

    shard_manager_destroy(cluster->shard_mgr);
    gv_free(cluster->placement);
    if (cluster->secret) {
        memset(cluster->secret, 0, cluster->secret_len);
        gv_free(cluster->secret);
    }
    gv_free(cluster->local_node_id);
    gv_free(cluster);
}

int cluster_set_secret(GV_Cluster *cluster, const char *secret) {
    if (!cluster || cluster->raft || cluster->rpc_server) return -1;
    if (cluster->secret) {
        memset(cluster->secret, 0, cluster->secret_len);
        gv_free(cluster->secret);
        cluster->secret = NULL;
        cluster->secret_len = 0;
    }
    if (!secret || !secret[0]) return 0;
    size_t len = strlen(secret);
    cluster->secret = (unsigned char *)gv_alloc(len);
    if (!cluster->secret) return -1;
    memcpy(cluster->secret, secret, len);
    cluster->secret_len = len;
    return 0;
}

int cluster_attach_local_db(GV_Cluster *cluster, GV_Database *db) {
    if (!cluster || !db) return -1;
    shard_add(cluster->shard_mgr, 0, cluster->config.listen_address);
    return shard_attach_local(cluster->shard_mgr, 0, db);
}

uint16_t cluster_rpc_port(const GV_Cluster *cluster) {
    return (cluster && cluster->rpc_server)
        ? shard_rpc_server_port(cluster->rpc_server) : 0;
}

/* This node's advertised address: listen host + the actual bound RPC port. */
static void cluster_self_addr(GV_Cluster *c, char *out, size_t sz) {
    char host[256];
    uint16_t port;
    out[0] = '\0';
    if (!c->config.listen_address) return;
    if (shard_rpc_split_addr(c->config.listen_address, host, sizeof(host), &port) != 0) return;
    uint16_t rp = cluster_rpc_port(c);
    snprintf(out, sz, "%s:%u", host, (unsigned)(rp ? rp : port));
}

/* Membership provider: newline-separated addresses of self + live peers. */
static int cluster_members_cb(char *out, size_t sz, void *ctx) {
    GV_Cluster *c = (GV_Cluster *)ctx;
    char self[288];
    cluster_self_addr(c, self, sizeof(self));

    size_t off = 0;
    pthread_rwlock_rdlock(&c->rwlock);
    if (self[0] && off + 1 < sz)
        off += (size_t)snprintf(out + off, sz - off, "%s\n", self);
    for (size_t i = 0; i < c->node_count && off + 1 < sz; i++) {
        const NodeEntry *n = &c->nodes[i];
        if (!n->address || n->state == GV_NODE_DEAD) continue;
        if (strcmp(n->address, self) == 0) continue;
        off += (size_t)snprintf(out + off, sz - off, "%s\n", n->address);
    }
    pthread_rwlock_unlock(&c->rwlock);
    if (off >= sz) off = sz - 1;
    return (int)off;
}

/** @brief Add a peer entry + remote shard for @p addr (caller holds wrlock). */
static NodeEntry *cluster_add_peer_locked(GV_Cluster *c, const char *node_id, const char *addr,
                                          GV_NodeState state) {
    if (c->node_count >= MAX_NODES) return NULL;
    NodeEntry *e = &c->nodes[c->node_count];
    memset(e, 0, sizeof(*e));
    e->node_id = gv_dup_cstr(node_id);
    e->address = gv_dup_cstr(addr);
    if (!e->node_id || !e->address) {
        gv_free(e->node_id);
        gv_free(e->address);
        e->node_id = e->address = NULL;
        return NULL;
    }
    e->role = GV_NODE_DATA;
    e->state = state;
    e->last_heartbeat = (uint64_t)time(NULL);
    e->last_seen_ms = mono_ms();
    c->node_count++;
    e->shard_id = cluster_add_remote_shard(c, addr);
    return e;
}

static void cluster_learn_locked(GV_Cluster *c, const char *addr, const char *self) {
    if (!addr || !*addr) return;
    if (self && strcmp(addr, self) == 0) return;
    if (find_node_by_addr(c, addr)) return;
    char nid[300];
    snprintf(nid, sizeof(nid), "gossip-%.290s", addr);
    cluster_add_peer_locked(c, nid, addr, GV_NODE_ACTIVE);
}

static void cluster_gossip_pull(GV_Cluster *cluster) {
    char self[288];
    cluster_self_addr(cluster, self, sizeof(self));
    uint32_t timeout = cluster->config.heartbeat_interval_ms;
    if (timeout < 200) timeout = 200;
    if (timeout > 1000) timeout = 1000;

    char peers[MAX_NODES][288];
    size_t npeers = 0;
    pthread_rwlock_rdlock(&cluster->rwlock);
    for (size_t i = 0; i < cluster->node_count && npeers < MAX_NODES; i++) {
        const NodeEntry *n = &cluster->nodes[i];
        if (n->address && strcmp(n->address, self) != 0 &&
            strcmp(n->node_id, cluster->local_node_id) != 0)
            snprintf(peers[npeers++], sizeof(peers[0]), "%s", n->address);
    }
    pthread_rwlock_unlock(&cluster->rwlock);

    char *buf = (char *)gv_alloc(1 << 16);
    if (!buf) return;
    GV_ShardRpcAuth auth = { cluster->secret, cluster->secret_len };
    for (size_t i = 0; i < npeers && !cluster->stop_requested; i++) {
        char host[256];
        uint16_t port;
        if (shard_rpc_split_addr(peers[i], host, sizeof(host), &port) != 0) continue;
        if (shard_rpc_fetch_members_auth(host, port, &auth, buf, 1 << 16, timeout) < 0) continue;

        pthread_rwlock_wrlock(&cluster->rwlock);
        NodeEntry *n = find_node_by_addr(cluster, peers[i]);
        if (n) {
            n->last_seen_ms = mono_ms();
            n->last_heartbeat = (uint64_t)time(NULL);
            cluster_set_node_state(cluster, n, GV_NODE_ACTIVE);
        }
        char *save = NULL;
        for (char *line = strtok_r(buf, "\n", &save); line;
             line = strtok_r(NULL, "\n", &save)) {
            cluster_learn_locked(cluster, line, self);
        }
        pthread_rwlock_unlock(&cluster->rwlock);
    }
    gv_free(buf);
}

static size_t raft_put32(uint8_t *b, size_t o, uint32_t v) { memcpy(b + o, &v, 4); return o + 4; }
static size_t raft_put64(uint8_t *b, size_t o, uint64_t v) { memcpy(b + o, &v, 8); return o + 8; }
static size_t raft_get32(const uint8_t *b, size_t o, uint32_t *v) { memcpy(v, b + o, 4); return o + 4; }
static size_t raft_get64(const uint8_t *b, size_t o, uint64_t *v) { memcpy(v, b + o, 8); return o + 8; }

#define RAFT_FRAME_PREFIX 4u
#define RAFT_MSG_HEADER_BYTES 76u
#define RAFT_ENTRY_HEADER_BYTES 12u

/** @brief Serialized size of @p m in bytes. */
static size_t raft_msg_wire_size(const GV_RaftMsg *m) {
    size_t need = RAFT_MSG_HEADER_BYTES;
    for (size_t i = 0; i < m->n_entries; i++) need += RAFT_ENTRY_HEADER_BYTES + m->entries[i].len;
    return need;
}

/** @brief Serialize @p m into @p b, which must hold raft_msg_wire_size(m) bytes. */
static size_t raft_msg_serialize(const GV_RaftMsg *m, uint8_t *b) {
    size_t o = 0;
    o = raft_put32(b, o, (uint32_t)m->type);
    o = raft_put64(b, o, m->term);
    o = raft_put32(b, o, (uint32_t)m->from);
    o = raft_put64(b, o, m->last_log_index);
    o = raft_put64(b, o, m->last_log_term);
    o = raft_put32(b, o, (uint32_t)m->vote_granted);
    o = raft_put64(b, o, m->prev_log_index);
    o = raft_put64(b, o, m->prev_log_term);
    o = raft_put64(b, o, m->leader_commit);
    o = raft_put32(b, o, (uint32_t)m->success);
    o = raft_put64(b, o, m->match_index);
    o = raft_put32(b, o, (uint32_t)m->n_entries);
    for (size_t i = 0; i < m->n_entries; i++) {
        o = raft_put64(b, o, m->entries[i].term);
        o = raft_put32(b, o, (uint32_t)m->entries[i].len);
        if (m->entries[i].len) memcpy(b + o, m->entries[i].data, m->entries[i].len);
        o += m->entries[i].len;
    }
    return o;
}

/** @brief Deserialize into @p m; entries go to *ebuf_out (caller frees) and borrow payloads from @p b. */
static int raft_msg_deserialize(const uint8_t *b, size_t len, GV_RaftMsg *m,
                                GV_RaftEntry **ebuf_out) {
    *ebuf_out = NULL;
    if (len < RAFT_MSG_HEADER_BYTES) return -1;
    size_t o = 0;
    uint32_t t32;
    o = raft_get32(b, o, &t32); m->type = (GV_RaftMsgType)t32;
    o = raft_get64(b, o, &m->term);
    o = raft_get32(b, o, &t32); m->from = (int)t32;
    o = raft_get64(b, o, &m->last_log_index);
    o = raft_get64(b, o, &m->last_log_term);
    o = raft_get32(b, o, &t32); m->vote_granted = (int)t32;
    o = raft_get64(b, o, &m->prev_log_index);
    o = raft_get64(b, o, &m->prev_log_term);
    o = raft_get64(b, o, &m->leader_commit);
    o = raft_get32(b, o, &t32); m->success = (int)t32;
    o = raft_get64(b, o, &m->match_index);
    uint32_t ne;
    o = raft_get32(b, o, &ne);
    if (ne > (len - o) / RAFT_ENTRY_HEADER_BYTES) return -1;
    GV_RaftEntry *ebuf = NULL;
    if (ne) {
        ebuf = (GV_RaftEntry *)gv_alloc((size_t)ne * sizeof(GV_RaftEntry));
        if (!ebuf) return -1;
        *ebuf_out = ebuf;
    }
    for (uint32_t i = 0; i < ne; i++) {
        if (o + RAFT_ENTRY_HEADER_BYTES > len) return -1;
        o = raft_get64(b, o, &ebuf[i].term);
        uint32_t el;
        o = raft_get32(b, o, &el);
        if (el > len - o) return -1;
        ebuf[i].data = el ? (void *)(b + o) : NULL;
        ebuf[i].len = el;
        o += el;
    }
    m->entries = ne ? ebuf : NULL;
    m->n_entries = ne;
    return 0;
}

static void raft_peer_free_queue(RaftFrame *f) {
    while (f) { RaftFrame *n = f->next; gv_free(f); f = n; }
}

/** @brief Close the peer link. */
static void raft_peer_disconnect(RaftPeer *p) {
    pthread_mutex_lock(&p->mu);
    int fd = p->fd;
    p->fd = -1;
    pthread_mutex_unlock(&p->mu);
    if (fd >= 0) close(fd);
}

static void *raft_peer_thread(void *arg) {
    RaftPeer *p = (RaftPeer *)arg;
    uint32_t backoff = RAFT_BACKOFF_MIN_MS;
    uint64_t next_attempt = 0;
    pthread_mutex_lock(&p->mu);
    while (!p->stop) {
        while (!p->stop && !p->head) pthread_cond_wait(&p->cv, &p->mu);
        if (p->stop) break;
        RaftFrame *batch = p->head;
        p->head = p->tail = NULL;
        p->qlen = 0;
        int fd = p->fd;
        pthread_mutex_unlock(&p->mu);

        if (fd < 0 && mono_ms() >= next_attempt) {
            fd = shard_rpc_raft_connect(p->host, p->port, RAFT_CONNECT_TIMEOUT_MS, RAFT_IO_TIMEOUT_MS);
            if (fd >= 0) {
                backoff = RAFT_BACKOFF_MIN_MS;
                pthread_mutex_lock(&p->mu);
                if (p->stop) { pthread_mutex_unlock(&p->mu); close(fd); fd = -1; raft_peer_free_queue(batch); pthread_mutex_lock(&p->mu); break; }
                p->fd = fd;
                pthread_mutex_unlock(&p->mu);
            } else {
                next_attempt = mono_ms() + backoff;
                backoff = backoff * 2 > RAFT_BACKOFF_MAX_MS ? RAFT_BACKOFF_MAX_MS : backoff * 2;
            }
        }
        for (RaftFrame *f = batch; f && fd >= 0; f = f->next) {
            if (shard_rpc_raft_write(fd, f->bytes, f->len) != 0) {
                raft_peer_disconnect(p);
                fd = -1;
                next_attempt = mono_ms() + backoff;
            }
        }
        raft_peer_free_queue(batch);
        pthread_mutex_lock(&p->mu);
    }
    pthread_mutex_unlock(&p->mu);
    raft_peer_disconnect(p);
    return NULL;
}

/** @brief Raft send callback: frame the message and queue it on the peer's sender. */
static void raft_send_cb(void *ctx, int to, const GV_RaftMsg *msg) {
    GV_Cluster *c = (GV_Cluster *)ctx;
    if (to < 0 || (size_t)to >= c->raft_n || to == c->raft_my_index || !c->raft_peers) return;
    RaftPeer *p = &c->raft_peers[to];
    size_t body = raft_msg_wire_size(msg);
    size_t mac = c->secret ? RAFT_MAC_LEN : 0;
    RaftFrame *f = (RaftFrame *)gv_alloc(sizeof(RaftFrame) + RAFT_FRAME_PREFIX + body + mac);
    if (!f) return;
    f->next = NULL;
    raft_put32(f->bytes, 0, (uint32_t)to);
    size_t len = RAFT_FRAME_PREFIX + raft_msg_serialize(msg, f->bytes + RAFT_FRAME_PREFIX);
    if (mac && crypto_hmac_sha256(c->secret, c->secret_len, f->bytes, len, f->bytes + len) != 0) {
        gv_free(f);
        return;
    }
    f->len = len + mac;

    pthread_mutex_lock(&p->mu);
    if (p->stop || p->qlen >= RAFT_PEER_QUEUE_CAP) {
        pthread_mutex_unlock(&p->mu);
        gv_free(f);
        return;
    }
    if (p->tail) p->tail->next = f; else p->head = f;
    p->tail = f;
    p->qlen++;
    pthread_cond_signal(&p->cv);
    pthread_mutex_unlock(&p->mu);
}

/* Durable-state callbacks (used only when config.raft_data_dir is set). Each
 * returns 0/-1 so a failed fsync rolls back the append and is never acked. */
static int cluster_raft_persist_vote(void *ctx, uint64_t term, int voted_for) {
    GV_Cluster *c = (GV_Cluster *)ctx;
    return c->raft_log ? raft_log_set_meta(c->raft_log, term, voted_for) : 0;
}
static int cluster_raft_persist_log(void *ctx, uint64_t index, uint64_t term,
                                    const void *data, size_t len) {
    GV_Cluster *c = (GV_Cluster *)ctx;
    return c->raft_log ? raft_log_write(c->raft_log, index, term, data, len) : 0;
}
static int cluster_raft_sync_log(void *ctx) {
    GV_Cluster *c = (GV_Cluster *)ctx;
    return c->raft_log ? raft_log_sync(c->raft_log) : 0;
}
static int cluster_raft_truncate_log(void *ctx, uint64_t keep_upto) {
    GV_Cluster *c = (GV_Cluster *)ctx;
    return c->raft_log ? raft_log_truncate(c->raft_log, keep_upto) : 0;
}
static void cluster_raft_persist_commit(void *ctx, uint64_t commit_index) {
    GV_Cluster *c = (GV_Cluster *)ctx;
    if (c->raft_log) raft_log_set_commit(c->raft_log, commit_index);
}

/** @brief Binary-search the sorted placement; returns the insertion point and sets *found. */
static size_t placement_find(const GV_Cluster *c, uint64_t shard, int *found) {
    size_t lo = 0, hi = c->placement_n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (c->placement[mid].shard < shard) lo = mid + 1;
        else hi = mid;
    }
    *found = lo < c->placement_n && c->placement[lo].shard == shard;
    return lo;
}

/** @brief Upsert shard -> node in the sorted placement (caller holds raft_lock); -1 on allocation failure. */
static int placement_set(GV_Cluster *c, uint64_t shard, int node) {
    int found;
    size_t at = placement_find(c, shard, &found);
    if (found) { c->placement[at].node = node; return 0; }
    if (c->placement_n == c->placement_cap) {
        size_t nc = c->placement_cap ? c->placement_cap * 2 : 64;
        Placement *np = (Placement *)gv_realloc(c->placement, nc * sizeof(Placement));
        if (!np) return -1;
        c->placement = np;
        c->placement_cap = nc;
    }
    memmove(c->placement + at + 1, c->placement + at, (c->placement_n - at) * sizeof(Placement));
    c->placement[at].shard = shard;
    c->placement[at].node = node;
    c->placement_n++;
    return 0;
}

/** @brief Apply a committed entry to the placement (raft_lock held); non-zero makes raft retry it. */
static int cluster_raft_apply(void *ctx, uint64_t index, const void *data, size_t len) {
    (void)index;
    GV_Cluster *c = (GV_Cluster *)ctx;
    const uint8_t *b = (const uint8_t *)data;
    if (len < CLUSTER_CMD_LEN || b[0] != CLUSTER_OP_ASSIGN_SHARD) return 0;
    uint64_t shard;
    uint32_t node;
    memcpy(&shard, b + 1, 8);
    memcpy(&node, b + 9, 4);
    return placement_set(c, shard, (int)node);
}

/** @brief Serialize the placement as [u64 count]([u64 shard][u32 node])*. Caller frees. */
static uint8_t *placement_snapshot(const GV_Cluster *c, size_t *len_out) {
    size_t len = 8 + c->placement_n * 12;
    uint8_t *b = (uint8_t *)gv_alloc(len);
    if (!b) return NULL;
    uint64_t n = c->placement_n;
    memcpy(b, &n, 8);
    for (size_t i = 0; i < c->placement_n; i++) {
        uint32_t node = (uint32_t)c->placement[i].node;
        memcpy(b + 8 + i * 12, &c->placement[i].shard, 8);
        memcpy(b + 16 + i * 12, &node, 4);
    }
    *len_out = len;
    return b;
}

/** @brief Parse a placement snapshot into a fresh sorted array. */
static int placement_parse(const uint8_t *b, size_t len, Placement **out, size_t *n_out) {
    *out = NULL;
    *n_out = 0;
    if (len == 0) return 0;
    if (len < 8) return -1;
    uint64_t n;
    memcpy(&n, b, 8);
    if (n > (len - 8) / 12) return -1;
    if (n == 0) return 0;
    Placement *p = (Placement *)gv_alloc((size_t)n * sizeof(Placement));
    if (!p) return -1;
    for (uint64_t i = 0; i < n; i++) {
        uint32_t node;
        memcpy(&p[i].shard, b + 8 + i * 12, 8);
        memcpy(&node, b + 16 + i * 12, 4);
        p[i].node = (int)node;
        if (i > 0 && p[i].shard <= p[i - 1].shard) { gv_free(p); return -1; }
    }
    *out = p;
    *n_out = (size_t)n;
    return 0;
}

static void placement_replace(GV_Cluster *c, Placement *p, size_t n) {
    gv_free(c->placement);
    c->placement = p;
    c->placement_n = n;
    c->placement_cap = n;
}

/** @brief Follower side of InstallSnapshot: persist the snapshot, then swap the placement in. */
static int cluster_raft_install_snapshot(void *ctx, uint64_t index, uint64_t term,
                                         const void *data, size_t len) {
    GV_Cluster *c = (GV_Cluster *)ctx;
    Placement *p = NULL;
    size_t n = 0;
    if (placement_parse((const uint8_t *)data, len, &p, &n) != 0) return -1;
    if (c->raft_log && raft_log_install_snapshot(c->raft_log, index, term, data, len) != 0) {
        gv_free(p);
        return -1;
    }
    placement_replace(c, p, n);
    return 0;
}

/** @brief Snapshot the placement and compact the raft log when due (raft_lock held). */
static void cluster_raft_maybe_compact(GV_Cluster *c) {
    uint64_t applied = raft_applied_index(c->raft);
    if (applied - raft_snapshot_index(c->raft) < RAFT_COMPACT_THRESHOLD) return;
    size_t len = 0;
    uint8_t *snap = placement_snapshot(c, &len);
    if (!snap) return;
    uint64_t term = raft_log_term_at(c->raft, applied);
    if (!c->raft_log || raft_log_install_snapshot(c->raft_log, applied, term, snap, len) == 0)
        raft_compact(c->raft, applied, snap, len);
    gv_free(snap);
}

/** @brief Append every queued proposal in one raft batch (raft_lock held). */
static void cluster_raft_flush_proposals(GV_Cluster *c) {
    ClusterProposal *head = c->pending_head;
    if (!head) return;
    c->pending_head = c->pending_tail = NULL;
    size_t n = 0;
    for (ClusterProposal *p = head; p; p = p->next) n++;
    GV_RaftEntry *cmds = (GV_RaftEntry *)gv_alloc(n * sizeof(GV_RaftEntry));
    uint64_t first = 0;
    int ok = cmds != NULL;
    if (ok) {
        size_t i = 0;
        for (ClusterProposal *p = head; p; p = p->next, i++) {
            cmds[i].term = 0;
            cmds[i].data = p->cmd;
            cmds[i].len = CLUSTER_CMD_LEN;
        }
        ok = raft_submit_batch(c->raft, cmds, n, &first) == 0;
    }
    gv_free(cmds);
    uint64_t term = raft_current_term(c->raft);
    uint64_t i = 0;
    while (head) {
        ClusterProposal *next = head->next;
        head->next = NULL;
        if (ok) { head->index = first + i; head->term = term; head->state = 1; }
        else head->state = -1;
        head = next;
        i++;
    }
}

static void cluster_raft_reject_pending(GV_Cluster *c) {
    for (ClusterProposal *p = c->pending_head; p;) {
        ClusterProposal *next = p->next;
        p->next = NULL;
        p->state = -1;
        p = next;
    }
    c->pending_head = c->pending_tail = NULL;
}

/** @brief Verify, decode and step one inbound raft frame. */
static void cluster_raft_recv(const void *bytes, size_t len, const char *peer_ip, void *ctx) {
    GV_Cluster *c = (GV_Cluster *)ctx;
    const uint8_t *b = (const uint8_t *)bytes;
    size_t mac = c->secret ? RAFT_MAC_LEN : 0;
    if (len < RAFT_FRAME_PREFIX + RAFT_MSG_HEADER_BYTES + mac) return;
    size_t body = len - mac;
    if (mac) {
        unsigned char want[RAFT_MAC_LEN];
        if (crypto_hmac_sha256(c->secret, c->secret_len, b, body, want) != 0 ||
            crypto_constant_time_compare(want, b + body, RAFT_MAC_LEN) != 0)
            return;
    }
    uint32_t to;
    raft_get32(b, 0, &to);
    if ((int)to != c->raft_my_index) return;

    GV_RaftMsg m;
    memset(&m, 0, sizeof(m));
    GV_RaftEntry *entries = NULL;
    if (raft_msg_deserialize(b + RAFT_FRAME_PREFIX, body - RAFT_FRAME_PREFIX, &m, &entries) != 0 ||
        m.from < 0 || (size_t)m.from >= c->raft_n || m.from == c->raft_my_index) {
        gv_free(entries);
        return;
    }
    const char *want_ip = c->raft_peers[m.from].ip;
    if (want_ip[0] && peer_ip && peer_ip[0] && strcmp(want_ip, peer_ip) != 0) {
        gv_free(entries);
        return;
    }

    pthread_mutex_lock(&c->raft_lock);
    if (c->raft) raft_step(c->raft, m.from, &m);
    pthread_mutex_unlock(&c->raft_lock);
    gv_free(entries);
}

static void *raft_thread_func(void *arg) {
    GV_Cluster *c = (GV_Cluster *)arg;
    uint64_t last = mono_ms();
    while (atomic_load(&c->raft_running)) {
        usleep(RAFT_TICK_MS * 1000);
        uint64_t now = mono_ms();
        uint64_t elapsed = now - last;
        last = now;
        if (elapsed > 1000) elapsed = 1000;
        pthread_mutex_lock(&c->raft_lock);
        raft_tick(c->raft, (uint32_t)elapsed);
        if (raft_role(c->raft) == GV_RAFT_LEADER) cluster_raft_flush_proposals(c);
        else cluster_raft_reject_pending(c);
        cluster_raft_maybe_compact(c);
        pthread_mutex_unlock(&c->raft_lock);
    }
    return NULL;
}

/** @brief Resolve @p host to a numeric IPv4 string ("" if unresolvable). */
static void raft_resolve_ip(const char *host, char *out, size_t sz) {
    out[0] = '\0';
#ifndef _WIN32
    if (!host[0] || strcmp(host, "0.0.0.0") == 0) return;
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host, NULL, &hints, &res) == 0 && res) {
        inet_ntop(AF_INET, &((struct sockaddr_in *)res->ai_addr)->sin_addr, out, (socklen_t)sz);
        freeaddrinfo(res);
    }
#else
    (void)host; (void)sz;
#endif
}

static void raft_peers_stop(GV_Cluster *c) {
    if (!c->raft_peers) return;
    for (size_t i = 0; i < c->raft_n; i++) {
        RaftPeer *p = &c->raft_peers[i];
        if (!p->started) continue;
        pthread_mutex_lock(&p->mu);
        p->stop = 1;
#ifndef _WIN32
        if (p->fd >= 0) shutdown(p->fd, SHUT_RDWR);
#endif
        pthread_cond_broadcast(&p->cv);
        pthread_mutex_unlock(&p->mu);
    }
    for (size_t i = 0; i < c->raft_n; i++) {
        RaftPeer *p = &c->raft_peers[i];
        if (p->started) pthread_join(p->thread, NULL);
        if (p->inited) {
            raft_peer_free_queue(p->head);
            pthread_cond_destroy(&p->cv);
            pthread_mutex_destroy(&p->mu);
        }
    }
    gv_free(c->raft_peers);
    c->raft_peers = NULL;
}

static void cluster_raft_shutdown(GV_Cluster *c) {
    if (!c->raft) return;
    atomic_store(&c->raft_running, 0);
    pthread_join(c->raft_thread, NULL);
    if (c->rpc_server) shard_rpc_set_raft_handler_ex(c->rpc_server, NULL, NULL);

    pthread_mutex_lock(&c->raft_lock);
    cluster_raft_reject_pending(c);
    pthread_mutex_unlock(&c->raft_lock);
    raft_peers_stop(c);

    pthread_mutex_lock(&c->raft_lock);
    raft_destroy(c->raft);
    c->raft = NULL;
    for (size_t i = 0; i < c->raft_n; i++) gv_free(c->raft_addrs[i]);
    gv_free(c->raft_addrs);
    c->raft_addrs = NULL;
    c->raft_n = 0;
    pthread_mutex_unlock(&c->raft_lock);

    if (c->raft_log) { raft_log_close(c->raft_log); c->raft_log = NULL; }
}

/** @brief Undo a partially-built raft setup (no threads running yet). */
static void cluster_raft_abort(GV_Cluster *c) {
    raft_peers_stop(c);
    if (c->raft) { raft_destroy(c->raft); c->raft = NULL; }
    if (c->raft_log) { raft_log_close(c->raft_log); c->raft_log = NULL; }
    for (size_t i = 0; i < c->raft_n; i++) gv_free(c->raft_addrs[i]);
    gv_free(c->raft_addrs);
    c->raft_addrs = NULL;
    c->raft_n = 0;
    placement_replace(c, NULL, 0);
}

int cluster_enable_raft(GV_Cluster *cluster, const char *const *addrs,
                        size_t n, int my_index) {
    if (!cluster || !addrs || n < 1 || my_index < 0 || (size_t)my_index >= n) return -1;
    if (!cluster->rpc_server || cluster->raft) return -1;
    if (!cluster->secret && !cluster->config.allow_unauthenticated) return -1;
    if (cluster->config.raft_data_dir && !cluster->config.node_id) return -1;

    cluster->raft_addrs = (char **)gv_calloc(n, sizeof(char *));
    cluster->raft_peers = (RaftPeer *)gv_calloc(n, sizeof(RaftPeer));
    if (!cluster->raft_addrs || !cluster->raft_peers) {
        gv_free(cluster->raft_addrs); gv_free(cluster->raft_peers);
        cluster->raft_addrs = NULL; cluster->raft_peers = NULL;
        return -1;
    }
    cluster->raft_n = n;
    cluster->raft_my_index = my_index;
    for (size_t i = 0; i < n; i++) {
        cluster->raft_addrs[i] = gv_dup_cstr(addrs[i]);
        if (!cluster->raft_addrs[i]) { cluster_raft_abort(cluster); return -1; }
        RaftPeer *p = &cluster->raft_peers[i];
        p->c = cluster;
        p->id = (int)i;
        p->fd = -1;
        if ((int)i == my_index) continue;
        if (shard_rpc_split_addr(addrs[i], p->host, sizeof(p->host), &p->port) != 0) {
            cluster_raft_abort(cluster);
            return -1;
        }
        raft_resolve_ip(p->host, p->ip, sizeof(p->ip));
        pthread_mutex_init(&p->mu, NULL);
        pthread_cond_init(&p->cv, NULL);
        p->inited = 1;
    }

    if (cluster->config.raft_data_dir) {
        char lp[4096];
        int w = snprintf(lp, sizeof(lp), "%s/raft-%s.log", cluster->config.raft_data_dir,
                         cluster->config.node_id);
        if (w < 0 || (size_t)w >= sizeof(lp)) { cluster_raft_abort(cluster); return -1; }
        cluster->raft_log = raft_log_open(lp);
        if (!cluster->raft_log) { cluster_raft_abort(cluster); return -1; }
    }

    int *peers = (int *)gv_alloc((n > 1 ? n - 1 : 1) * sizeof(int));
    if (!peers) { cluster_raft_abort(cluster); return -1; }
    size_t np = 0;
    for (int i = 0; i < (int)n; i++) if (i != my_index) peers[np++] = i;

    GV_RaftConfig cfg;
    raft_config_init(&cfg);
    GV_RaftCallbacks cb = {
        .send = raft_send_cb,
        .apply_checked = cluster_raft_apply,
        .persist_vote = cluster_raft_persist_vote,
        .persist_log = cluster_raft_persist_log,
        .truncate_log = cluster_raft_truncate_log,
        .sync_log = cluster_raft_sync_log,
        .install_snapshot = cluster_raft_install_snapshot,
        .persist_commit = cluster_raft_persist_commit,
        .ctx = cluster,
    };
    cluster->raft = raft_create(my_index, peers, np, &cfg, &cb);
    gv_free(peers);
    if (!cluster->raft) { cluster_raft_abort(cluster); return -1; }

    if (cluster->raft_log) {
        GV_RaftLog *lg = cluster->raft_log;
        uint64_t si = raft_log_snapshot_index(lg);
        if (si) {
            size_t sl = 0;
            const void *sd = raft_log_snapshot_data(lg, &sl);
            Placement *p = NULL;
            size_t pn = 0;
            if (placement_parse((const uint8_t *)sd, sl, &p, &pn) != 0 ||
                raft_restore_snapshot(cluster->raft, si, raft_log_snapshot_term(lg), sd, sl) != 0) {
                gv_free(p);
                cluster_raft_abort(cluster);
                return -1;
            }
            placement_replace(cluster, p, pn);
        }
        if (raft_restore(cluster->raft, raft_log_term(lg), raft_log_voted_for(lg),
                         raft_log_commit(lg), raft_log_entries(lg), raft_log_count(lg)) != 0) {
            cluster_raft_abort(cluster);
            return -1;
        }
        raft_log_release_entries(lg);
    }

    for (size_t i = 0; i < n; i++) {
        RaftPeer *p = &cluster->raft_peers[i];
        if ((int)i == my_index) continue;
        if (pthread_create(&p->thread, NULL, raft_peer_thread, p) != 0) {
            cluster_raft_abort(cluster);
            return -1;
        }
        p->started = 1;
    }

    shard_rpc_set_raft_handler_ex(cluster->rpc_server, cluster_raft_recv, cluster);
    atomic_store(&cluster->raft_running, 1);
    if (pthread_create(&cluster->raft_thread, NULL, raft_thread_func, cluster) != 0) {
        atomic_store(&cluster->raft_running, 0);
        shard_rpc_set_raft_handler_ex(cluster->rpc_server, NULL, NULL);
        cluster_raft_abort(cluster);
        return -1;
    }
    return 0;
}

int cluster_raft_leader(GV_Cluster *cluster) {
    if (!cluster) return -1;
    pthread_mutex_lock(&cluster->raft_lock);
    int leader = cluster->raft ? raft_leader_id(cluster->raft) : -1;
    pthread_mutex_unlock(&cluster->raft_lock);
    return leader;
}

int cluster_is_raft_leader(GV_Cluster *cluster) {
    if (!cluster) return 0;
    pthread_mutex_lock(&cluster->raft_lock);
    int is_leader = cluster->raft && raft_role(cluster->raft) == GV_RAFT_LEADER;
    pthread_mutex_unlock(&cluster->raft_lock);
    return is_leader;
}

static void cluster_encode_assign(uint8_t *cmd, uint64_t shard_id, int node_index) {
    cmd[0] = CLUSTER_OP_ASSIGN_SHARD;
    memcpy(cmd + 1, &shard_id, 8);
    uint32_t node = (uint32_t)node_index;
    memcpy(cmd + 9, &node, 4);
}

/**
 * @brief Queue @p n proposals for the raft thread and wait for them to commit.
 * @return 0 committed, 1 still pending at the deadline, -1 rejected.
 */
static int cluster_propose_and_wait(GV_Cluster *c, ClusterProposal *props, size_t n) {
    pthread_mutex_lock(&c->raft_lock);
    if (!c->raft || raft_role(c->raft) != GV_RAFT_LEADER) {
        pthread_mutex_unlock(&c->raft_lock);
        return -1;
    }
    for (size_t i = 0; i < n; i++) {
        props[i].state = 0;
        props[i].next = NULL;
        if (c->pending_tail) c->pending_tail->next = &props[i]; else c->pending_head = &props[i];
        c->pending_tail = &props[i];
    }
    pthread_mutex_unlock(&c->raft_lock);

    uint64_t deadline = mono_ms() + CLUSTER_COMMIT_WAIT_MS;
    for (;;) {
        int rc = 0, unknown = 0;
        pthread_mutex_lock(&c->raft_lock);
        for (size_t i = 0; i < n && rc == 0; i++) {
            if (props[i].state < 0) { rc = -1; break; }
            if (props[i].state == 0) { rc = 1; break; }
            uint64_t idx = props[i].index;
            if (idx < raft_snapshot_index(c->raft)) { unknown = 1; continue; }
            uint64_t t = raft_log_term_at(c->raft, idx);
            if (t != props[i].term) rc = -1;
            else if (raft_commit_index(c->raft) < idx) rc = 1;
        }
        pthread_mutex_unlock(&c->raft_lock);
        if (rc == 0 && unknown) return 1;
        if (rc <= 0) return rc;
        if (mono_ms() >= deadline) {
            pthread_mutex_lock(&c->raft_lock);
            int queued = 0;
            for (size_t i = 0; i < n; i++) if (props[i].state == 0) queued = 1;
            if (queued) {
                ClusterProposal **pp = &c->pending_head;
                c->pending_tail = NULL;
                while (*pp) {
                    if (*pp >= props && *pp < props + n) *pp = (*pp)->next;
                    else { c->pending_tail = *pp; pp = &(*pp)->next; }
                }
            }
            pthread_mutex_unlock(&c->raft_lock);
            return queued ? -1 : 1;
        }
        usleep(2000);
    }
}

int cluster_assign_shard(GV_Cluster *cluster, uint64_t shard_id, int node_index) {
    if (!cluster || !cluster->raft || node_index < 0 || (size_t)node_index >= cluster->raft_n)
        return -1;
    ClusterProposal p;
    memset(&p, 0, sizeof(p));
    cluster_encode_assign(p.cmd, shard_id, node_index);
    return cluster_propose_and_wait(cluster, &p, 1);
}

int cluster_rebalance_shards(GV_Cluster *cluster, uint64_t num_shards) {
    if (!cluster || !cluster->raft || num_shards == 0 || cluster->raft_n == 0) return -1;
    if (num_shards > SIZE_MAX / sizeof(ClusterProposal)) return -1;
    ClusterProposal *props = (ClusterProposal *)gv_calloc((size_t)num_shards, sizeof(ClusterProposal));
    if (!props) return -1;
    for (uint64_t s = 0; s < num_shards; s++)
        cluster_encode_assign(props[s].cmd, s, (int)(s % (uint64_t)cluster->raft_n));
    int rc = cluster_propose_and_wait(cluster, props, (size_t)num_shards);
    gv_free(props);
    return rc;
}

int cluster_shard_owner(GV_Cluster *cluster, uint64_t shard_id) {
    return cluster_shard_route(cluster, shard_id, NULL, 0);
}

int cluster_shard_route(GV_Cluster *cluster, uint64_t shard_id, char *addr, size_t addr_sz) {
    if (addr && addr_sz) addr[0] = '\0';
    if (!cluster) return -1;
    int owner = -1;
    pthread_mutex_lock(&cluster->raft_lock);
    if (!cluster->raft) {
        pthread_mutex_unlock(&cluster->raft_lock);
        return -1;
    }
    int found;
    size_t at = placement_find(cluster, shard_id, &found);
    if (found) owner = cluster->placement[at].node;
    if (owner >= 0 && addr && addr_sz && (size_t)owner < cluster->raft_n)
        snprintf(addr, addr_sz, "%s", cluster->raft_addrs[owner]);
    pthread_mutex_unlock(&cluster->raft_lock);
    return owner;
}

int cluster_start(GV_Cluster *cluster) {
    if (!cluster) return -1;
    if (cluster->config.listen_address && !cluster->secret &&
        !cluster->config.allow_unauthenticated) {
        fprintf(stderr, "[GV_Cluster] refusing to start: no cluster secret (cluster_set_secret, "
                        "GV_CLUSTER_SECRET or allow_unauthenticated)\n");
        return -1;
    }

    pthread_rwlock_wrlock(&cluster->rwlock);

    if (cluster->heartbeat_running) {
        pthread_rwlock_unlock(&cluster->rwlock);
        return -1;
    }

    cluster->stop_requested = 0;
    cluster->heartbeat_running = 1;

    NodeEntry *local = find_node(cluster, cluster->local_node_id);
    if (local) local->state = GV_NODE_ACTIVE;

    if (cluster->config.seed_nodes && cluster->config.seed_nodes[0] != '\0') {
        char *seeds = gv_dup_cstr(cluster->config.seed_nodes);
        if (seeds) {
            char *saveptr = NULL;
            for (char *tok = strtok_r(seeds, ",", &saveptr); tok;
                 tok = strtok_r(NULL, ",", &saveptr)) {
                while (*tok == ' ' || *tok == '\t') tok++;
                char *end = tok + strlen(tok);
                while (end > tok && (end[-1] == ' ' || end[-1] == '\t')) *--end = '\0';
                if (*tok == '\0' || find_node_by_addr(cluster, tok)) continue;
                char seed_id[128];
                snprintf(seed_id, sizeof(seed_id), "seed-%.122s", tok);
                for (char *p = seed_id + 5; *p; p++)
                    if (*p == ':' || *p == '.') *p = '_';
                if (!find_node(cluster, seed_id))
                    cluster_add_peer_locked(cluster, seed_id, tok, GV_NODE_JOINING);
            }
            gv_free(seeds);
        }
    }

    pthread_rwlock_unlock(&cluster->rwlock);

    /* Auto-start the search RPC listener so peers can query this node's shards. */
    if (cluster->config.listen_address && !cluster->rpc_server) {
        char host[256];
        uint16_t port;
        if (shard_rpc_split_addr(cluster->config.listen_address, host,
                                 sizeof(host), &port) == 0) {
            GV_ShardRpcConfig rc;
            shard_rpc_config_init(&rc);
            rc.bind_addr = host;
            rc.port = port;
            rc.secret = cluster->secret;
            rc.secret_len = cluster->secret_len;
            rc.allow_unauthenticated = cluster->config.allow_unauthenticated;
            cluster->rpc_server = shard_rpc_serve_ex(cluster->shard_mgr, &rc);
            if (cluster->rpc_server) {
                shard_rpc_set_members_provider(cluster->rpc_server,
                                               cluster_members_cb, cluster);
            }
        }
    }

    if (pthread_create(&cluster->heartbeat_thread, NULL, heartbeat_thread_func, cluster) != 0) {
        pthread_rwlock_wrlock(&cluster->rwlock);
        cluster->heartbeat_running = 0;
        pthread_rwlock_unlock(&cluster->rwlock);
        return -1;
    }

    pthread_mutex_lock(&cluster->state_mutex);
    cluster->is_ready = 1;
    pthread_cond_broadcast(&cluster->ready_cond);
    pthread_mutex_unlock(&cluster->state_mutex);

    return 0;
}

int cluster_stop(GV_Cluster *cluster) {
    if (!cluster) return -1;

    pthread_rwlock_wrlock(&cluster->rwlock);
    if (!cluster->heartbeat_running) {
        pthread_rwlock_unlock(&cluster->rwlock);
        return 0;
    }
    cluster->stop_requested = 1;
    pthread_rwlock_unlock(&cluster->rwlock);

    pthread_join(cluster->heartbeat_thread, NULL);

    if (cluster->rpc_server) {
        shard_rpc_server_stop(cluster->rpc_server);
        cluster->rpc_server = NULL;
    }
    cluster_raft_shutdown(cluster);

    pthread_rwlock_wrlock(&cluster->rwlock);
    cluster->heartbeat_running = 0;
    NodeEntry *local = find_node(cluster, cluster->local_node_id);
    if (local) local->state = GV_NODE_LEAVING;
    pthread_rwlock_unlock(&cluster->rwlock);

    return 0;
}

static void copy_node_info(const NodeEntry *entry, GV_NodeInfo *info) {
    info->node_id = entry->node_id ? gv_dup_cstr(entry->node_id) : NULL;
    info->address = entry->address ? gv_dup_cstr(entry->address) : NULL;
    info->role = entry->role;
    info->state = entry->state;
    info->shard_ids = NULL;
    info->shard_count = 0;
    if (entry->shard_count > 0 && entry->shard_ids) {
        info->shard_ids = gv_alloc(entry->shard_count * sizeof(uint32_t));
        if (info->shard_ids) {
            memcpy(info->shard_ids, entry->shard_ids, entry->shard_count * sizeof(uint32_t));
            info->shard_count = entry->shard_count;
        }
    }
    info->last_heartbeat = entry->last_heartbeat;
    info->load = entry->load;
}

int cluster_get_local_node(GV_Cluster *cluster, GV_NodeInfo *info) {
    if (!cluster || !info) return -1;
    return cluster_get_node(cluster, cluster->local_node_id, info);
}

int cluster_get_node(GV_Cluster *cluster, const char *node_id, GV_NodeInfo *info) {
    if (!cluster || !node_id || !info) return -1;

    pthread_rwlock_rdlock(&cluster->rwlock);
    NodeEntry *entry = find_node(cluster, node_id);
    if (!entry) {
        pthread_rwlock_unlock(&cluster->rwlock);
        return -1;
    }
    copy_node_info(entry, info);
    pthread_rwlock_unlock(&cluster->rwlock);
    return 0;
}

int cluster_list_nodes(GV_Cluster *cluster, GV_NodeInfo **nodes, size_t *count) {
    if (!cluster || !nodes || !count) return -1;

    pthread_rwlock_rdlock(&cluster->rwlock);
    *count = cluster->node_count;
    if (*count == 0) {
        *nodes = NULL;
        pthread_rwlock_unlock(&cluster->rwlock);
        return 0;
    }
    *nodes = gv_alloc(*count * sizeof(GV_NodeInfo));
    if (!*nodes) {
        pthread_rwlock_unlock(&cluster->rwlock);
        return -1;
    }
    for (size_t i = 0; i < *count; i++) copy_node_info(&cluster->nodes[i], &(*nodes)[i]);
    pthread_rwlock_unlock(&cluster->rwlock);
    return 0;
}

void cluster_free_node_info(GV_NodeInfo *info) {
    if (!info) return;
    gv_free(info->node_id);
    gv_free(info->address);
    gv_free(info->shard_ids);
    memset(info, 0, sizeof(*info));
}

void cluster_free_node_list(GV_NodeInfo *nodes, size_t count) {
    if (!nodes) return;
    for (size_t i = 0; i < count; i++) cluster_free_node_info(&nodes[i]);
    gv_free(nodes);
}

int cluster_get_stats(GV_Cluster *cluster, GV_ClusterStats *stats) {
    if (!cluster || !stats) return -1;

    pthread_rwlock_rdlock(&cluster->rwlock);
    memset(stats, 0, sizeof(*stats));
    stats->total_nodes = cluster->node_count;
    double total_load = 0.0;
    for (size_t i = 0; i < cluster->node_count; i++) {
        if (cluster->nodes[i].state == GV_NODE_ACTIVE) stats->active_nodes++;
        total_load += cluster->nodes[i].load;
    }
    stats->avg_load = cluster->node_count > 0 ? total_load / cluster->node_count : 0.0;
    pthread_rwlock_unlock(&cluster->rwlock);

    GV_ShardInfo *shards;
    size_t shard_count;
    if (shard_list(cluster->shard_mgr, &shards, &shard_count) == 0) {
        stats->total_shards = shard_count;
        for (size_t i = 0; i < shard_count; i++) stats->total_vectors += shards[i].vector_count;
        shard_free_list(shards, shard_count);
    }
    return 0;
}

GV_ShardManager *cluster_get_shard_manager(GV_Cluster *cluster) {
    if (!cluster) return NULL;
    return cluster->shard_mgr;
}

int cluster_is_healthy(GV_Cluster *cluster) {
    if (!cluster) return -1;

    pthread_rwlock_rdlock(&cluster->rwlock);
    size_t active = 0;
    for (size_t i = 0; i < cluster->node_count; i++)
        if (cluster->nodes[i].state == GV_NODE_ACTIVE) active++;
    int healthy = !(cluster->node_count > 0 && active < (cluster->node_count + 1) / 2);
    pthread_rwlock_unlock(&cluster->rwlock);
    return healthy;
}

int cluster_wait_ready(GV_Cluster *cluster, uint32_t timeout_ms) {
    if (!cluster) return -1;
    uint64_t deadline = mono_ms() + timeout_ms;
    for (;;) {
        pthread_mutex_lock(&cluster->state_mutex);
        int ready = cluster->is_ready;
        pthread_mutex_unlock(&cluster->state_mutex);
        if (ready) return 0;
        if (mono_ms() >= deadline) return -1;
        usleep(1000);
    }
}

/**
 * @brief Search the live owners in the committed placement.
 * @return Result count, -1 on error, or -2 when no placement is in effect.
 */
static int cluster_search_placement(GV_Cluster *c, const float *q, size_t dim, size_t k,
                                    GV_SearchResult *results, GV_DistanceType dt, int *nodes) {
    if (!c->raft) return -2;
    size_t n = c->raft_n;
    uint8_t *owns = (uint8_t *)gv_calloc(n ? n : 1, 1);
    if (!owns) return -1;
    size_t owners = 0;
    pthread_mutex_lock(&c->raft_lock);
    for (size_t i = 0; i < c->placement_n; i++) {
        int node = c->placement[i].node;
        if (node >= 0 && (size_t)node < n && !owns[node]) { owns[node] = 1; owners++; }
    }
    pthread_mutex_unlock(&c->raft_lock);
    if (owners == 0) { gv_free(owns); return -2; }

    GV_ShardRpcTarget *targets = (GV_ShardRpcTarget *)gv_calloc(n, sizeof(GV_ShardRpcTarget));
    if (!targets) { gv_free(owns); return -1; }
    size_t nt = 0;
    pthread_rwlock_rdlock(&c->rwlock);
    for (size_t i = 0; i < n; i++) {
        if (!owns[i] || (int)i == c->raft_my_index) continue;
        const NodeEntry *ne = find_node_by_addr(c, c->raft_addrs[i]);
        if (ne && ne->state == GV_NODE_DEAD) continue;
        targets[nt].address = c->raft_addrs[i];
        targets[nt].node_id = (int)i;
        nt++;
    }
    pthread_rwlock_unlock(&c->rwlock);
    int include_local = owns[c->raft_my_index];
    GV_ShardRpcAuth auth = { c->secret, c->secret_len };
    int rc = shard_rpc_search_targets_auth(c->shard_mgr, &auth, include_local, c->raft_my_index,
                                           targets, nt, q, dim, k, dt, results, nodes);
    gv_free(targets);
    gv_free(owns);
    return rc;
}

int cluster_search_ex(GV_Cluster *cluster, const float *query_data, size_t dim,
                      size_t k, GV_SearchResult *results,
                      GV_DistanceType distance_type, int *result_nodes) {
    GV_ShardManager *mgr = cluster_get_shard_manager(cluster);
    if (!mgr || !query_data || !results || dim == 0 || k == 0) return -1;

    int rc = cluster_search_placement(cluster, query_data, dim, k, results,
                                      distance_type, result_nodes);
    if (rc != -2) return rc;

    GV_ShardInfo *shards = NULL;
    size_t nshards = 0;
    if (shard_list(mgr, &shards, &nshards) != 0) return -1;
    GV_ShardRpcTarget *targets =
        (GV_ShardRpcTarget *)gv_calloc(nshards ? nshards : 1, sizeof(GV_ShardRpcTarget));
    if (!targets) { shard_free_list(shards, nshards); return -1; }
    size_t nt = 0;
    for (size_t i = 0; i < nshards; i++) {
        if (shards[i].state == GV_SHARD_OFFLINE || !shards[i].node_address) continue;
        if (shard_get_local_db(mgr, shards[i].shard_id) != NULL) continue;
        int seen = 0;
        for (size_t j = 0; j < nt && !seen; j++)
            seen = strcmp(targets[j].address, shards[i].node_address) == 0;
        if (seen) continue;
        targets[nt].address = shards[i].node_address;
        targets[nt].node_id = (int)shards[i].shard_id;
        nt++;
    }
    GV_ShardRpcAuth auth = { cluster->secret, cluster->secret_len };
    rc = shard_rpc_search_targets_auth(mgr, &auth, 1, 0, targets, nt, query_data, dim, k,
                                       distance_type, results, result_nodes);
    gv_free(targets);
    shard_free_list(shards, nshards);
    return rc;
}

int cluster_search(GV_Cluster *cluster, const float *query_data, size_t dim,
                   size_t k, GV_SearchResult *results,
                   GV_DistanceType distance_type) {
    return cluster_search_ex(cluster, query_data, dim, k, results, distance_type, NULL);
}
