/**
 * @file shard_rpc.c
 * @brief TCP transport for distributed k-NN search (see shard_rpc.h).
 */

#ifdef _WIN32
/* This TCP transport relies on POSIX socket headers that are not available in
 * the MinGW/Windows build environment.  The Python wheel uses the library
 * directly (in-process) and never starts this network server, so provide an
 * in-process stub that preserves the API contract so the library still links
 * on Windows (the networked RPC features are never exercised there). */
#include "admin/shard_rpc.h"
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

struct GV_ShardRpcServer { int _unused; };

GV_ShardRpcServer *shard_rpc_serve(GV_ShardManager *mgr,
                                   const char *bind_addr, uint16_t port) {
    (void)mgr; (void)bind_addr; (void)port;
    return NULL;
}

uint16_t shard_rpc_server_port(const GV_ShardRpcServer *server) {
    (void)server;
    return 0;
}

void shard_rpc_set_members_provider(GV_ShardRpcServer *server,
                                    GV_MembersProviderFn fn, void *ctx) {
    (void)server; (void)fn; (void)ctx;
}

int shard_rpc_fetch_members(const char *host, uint16_t port,
                            char *out, size_t out_sz) {
    (void)host; (void)port; (void)out; (void)out_sz;
    return -1;
}

int shard_rpc_fetch_members_timeout(const char *host, uint16_t port,
                                    char *out, size_t out_sz, uint32_t timeout_ms) {
    (void)host; (void)port; (void)out; (void)out_sz; (void)timeout_ms;
    return -1;
}

void shard_rpc_set_raft_handler(GV_ShardRpcServer *server,
                                GV_RaftMsgHandler fn, void *ctx) {
    (void)server; (void)fn; (void)ctx;
}

int shard_rpc_send_raft(const char *host, uint16_t port,
                        const void *bytes, size_t len) {
    (void)host; (void)port; (void)bytes; (void)len;
    return -1;
}

void shard_rpc_server_stop(GV_ShardRpcServer *server) {
    (void)server;
}

int shard_rpc_search(const char *host, uint16_t port,
                     const float *query, size_t dim, size_t k,
                     GV_DistanceType distance_type, GV_SearchResult *results) {
    (void)host; (void)port; (void)query; (void)dim; (void)k;
    (void)distance_type; (void)results;
    return -1;
}

int shard_rpc_search_distributed(GV_ShardManager *mgr, const float *query,
                                 size_t dim, size_t k,
                                 GV_DistanceType distance_type,
                                 GV_SearchResult *results) {
    (void)mgr; (void)query; (void)dim; (void)k; (void)distance_type; (void)results;
    return -1;
}

void shard_rpc_set_raft_handler_ex(GV_ShardRpcServer *server,
                                   GV_RaftMsgHandlerEx fn, void *ctx) {
    (void)server; (void)fn; (void)ctx;
}

int shard_rpc_raft_connect(const char *host, uint16_t port, uint32_t connect_timeout_ms,
                           uint32_t io_timeout_ms) {
    (void)host; (void)port; (void)connect_timeout_ms; (void)io_timeout_ms;
    return -1;
}

int shard_rpc_raft_write(int fd, const void *bytes, size_t len) {
    (void)fd; (void)bytes; (void)len;
    return -1;
}

int shard_rpc_search_targets(GV_ShardManager *mgr, int include_local, int local_node_id,
                             const GV_ShardRpcTarget *targets, size_t n_targets,
                             const float *query, size_t dim, size_t k,
                             GV_DistanceType distance_type,
                             GV_SearchResult *results, int *result_nodes) {
    (void)mgr; (void)include_local; (void)local_node_id; (void)targets; (void)n_targets;
    (void)query; (void)dim; (void)k; (void)distance_type; (void)results; (void)result_nodes;
    return -1;
}

#else  /* POSIX implementation below */

#include "admin/shard_rpc.h"
#include "admin/shard.h"
#include "schema/vector.h"
#include "storage/database.h"  /* gv_search_results_free */
#include "core/memory.h"
#include "core/net_io.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include <unistd.h>
#include <pthread.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <arpa/inet.h>

#define io_write_all gv_net_write_all
#define io_read_all  gv_net_read_all

#define SHARD_RPC_REQ_MAGIC  0x47565351u  /* "GVSQ" search request  */
#define SHARD_RPC_RESP_MAGIC 0x47565352u  /* "GVSR" search response */
#define SHARD_RPC_MEM_MAGIC  0x47564D45u  /* "GVME" members request/response */
#define SHARD_RPC_RAFT_MAGIC 0x47565254u
#define SHARD_RPC_MAX_DIM    (1u << 20)
#define SHARD_RPC_MAX_K      100000u
#define SHARD_RPC_CONNECT_TIMEOUT_MS 3000u
#define SHARD_RPC_IO_TIMEOUT_MS 10000u
#define SHARD_RPC_MAX_MEM    (1u << 16)   /* max serialized member-list bytes */
#define SHARD_RPC_MAX_RAFT   (1u << 20)   /* max serialized raft-message bytes */
#define SHARD_RPC_WORKERS    4
#define SHARD_RPC_QUEUE_CAP  128
#define SHARD_RPC_MAX_LANES  64

typedef struct {
    pthread_t thread;
    int       fd;
    int       used;
    int       done;
} ShardRpcLane;

struct GV_ShardRpcServer {
    GV_ShardManager       *mgr;
    int                    listen_fd;
    uint16_t               port;
    pthread_t              accept_thread;
    _Atomic int            running;

    pthread_mutex_t        lock;
    pthread_cond_t         queue_cond;
    pthread_cond_t         idle_cond;
    int                    queue[SHARD_RPC_QUEUE_CAP];
    size_t                 q_head, q_len;
    pthread_t              workers[SHARD_RPC_WORKERS];
    int                    worker_fd[SHARD_RPC_WORKERS];
    size_t                 n_workers;
    ShardRpcLane           lanes[SHARD_RPC_MAX_LANES];

    GV_MembersProviderFn   members_fn;
    void                  *members_ctx;
    GV_RaftMsgHandler      raft_fn;
    GV_RaftMsgHandlerEx    raft_ex_fn;
    void                  *raft_ctx;
    int                    inflight;
};

typedef struct { GV_ShardRpcServer *s; int fd; int lane; } LaneArg;

static void cb_exit(GV_ShardRpcServer *s) {
    pthread_mutex_lock(&s->lock);
    if (--s->inflight == 0) pthread_cond_broadcast(&s->idle_cond);
    pthread_mutex_unlock(&s->lock);
}

/** @brief Wait (lock held) until no registered callback is executing. */
static void drain_locked(GV_ShardRpcServer *s) {
    while (s->inflight > 0) pthread_cond_wait(&s->idle_cond, &s->lock);
}

/* ── server ───────────────────────────────────────────────────────────── */

static void shard_rpc_handle_search(GV_ShardManager *mgr, int fd) {
    uint32_t k, dim, dist;
    if (io_read_all(fd, &k, sizeof(k)) != 0) return;
    if (io_read_all(fd, &dim, sizeof(dim)) != 0) return;
    if (io_read_all(fd, &dist, sizeof(dist)) != 0) return;
    if (dim == 0 || dim > SHARD_RPC_MAX_DIM || k == 0 || k > SHARD_RPC_MAX_K) return;
    {
        size_t expect = shard_manager_dimension(mgr);
        if (expect != 0 && (size_t)dim != expect) return;
    }

    float *query = (float *)gv_alloc((size_t)dim * sizeof(float));
    if (!query) return;
    if (io_read_all(fd, query, (size_t)dim * sizeof(float)) != 0) { gv_free(query); return; }

    GV_SearchResult *res = (GV_SearchResult *)gv_calloc(k, sizeof(GV_SearchResult));
    if (!res) { gv_free(query); return; }

    int n = shard_search(mgr, query, k, res, (GV_DistanceType)dist);
    gv_free(query);
    if (n < 0) n = 0;

    int sent = 0;
    while (sent < n && res[sent].vector != NULL) sent++;
    size_t hit_bytes = sizeof(uint64_t) + sizeof(float) + (size_t)dim * sizeof(float);
    uint8_t *out = (uint8_t *)gv_alloc(2 * sizeof(uint32_t) + (size_t)sent * hit_bytes);
    if (out) {
        uint32_t resp[2] = { SHARD_RPC_RESP_MAGIC, (uint32_t)sent };
        uint8_t *w = out;
        memcpy(w, resp, sizeof(resp));
        w += sizeof(resp);
        for (int i = 0; i < sent; i++) {
            uint64_t id = res[i].id;
            float d = res[i].distance;
            memcpy(w, &id, sizeof(id));
            memcpy(w + sizeof(id), &d, sizeof(d));
            memcpy(w + sizeof(id) + sizeof(d), res[i].vector->data, (size_t)dim * sizeof(float));
            w += hit_bytes;
        }
        (void)io_write_all(fd, out, (size_t)(w - out));
        gv_free(out);
    }
    gv_search_results_free(res, (size_t)n);
    gv_free(res);
}

static void shard_rpc_handle_members(GV_ShardRpcServer *s, int fd) {
    char buf[SHARD_RPC_MAX_MEM];
    int len = 0;
    pthread_mutex_lock(&s->lock);
    GV_MembersProviderFn fn = s->members_fn;
    void *ctx = s->members_ctx;
    if (fn) s->inflight++;
    pthread_mutex_unlock(&s->lock);
    if (fn) {
        len = fn(buf, sizeof(buf), ctx);
        cb_exit(s);
    }
    if (len < 0) len = 0;
    uint32_t resp[2] = { SHARD_RPC_MEM_MAGIC, (uint32_t)len };
    if (io_write_all(fd, resp, sizeof(resp)) == 0 && len > 0) {
        io_write_all(fd, buf, (size_t)len);
    }
}

/** @brief Read one raft frame body after its magic and deliver it. */
static int shard_rpc_raft_frame(GV_ShardRpcServer *s, int fd, const char *peer_ip) {
    uint32_t len;
    if (io_read_all(fd, &len, sizeof(len)) != 0) return -1;
    if (len == 0 || len > SHARD_RPC_MAX_RAFT) return -1;
    void *buf = gv_alloc(len);
    if (!buf) return -1;
    if (io_read_all(fd, buf, len) != 0) { gv_free(buf); return -1; }

    pthread_mutex_lock(&s->lock);
    GV_RaftMsgHandler fn = s->raft_fn;
    GV_RaftMsgHandlerEx fn_ex = s->raft_ex_fn;
    void *ctx = s->raft_ctx;
    int call = atomic_load(&s->running) && (fn || fn_ex);
    if (call) s->inflight++;
    pthread_mutex_unlock(&s->lock);
    if (call) {
        if (fn_ex) fn_ex(buf, len, peer_ip, ctx);
        else fn(buf, len, ctx);
        cb_exit(s);
    }
    gv_free(buf);
    return 0;
}

/** @brief Lane thread: serve every raft frame of one persistent peer link until it closes. */
static void *shard_rpc_lane_thread(void *arg) {
    LaneArg *a = (LaneArg *)arg;
    GV_ShardRpcServer *s = a->s;
    int fd = a->fd;
    int lane = a->lane;
    gv_free(a);

    char peer_ip[INET6_ADDRSTRLEN] = "";
    struct sockaddr_storage ss;
    socklen_t sl = sizeof(ss);
    if (getpeername(fd, (struct sockaddr *)&ss, &sl) == 0) {
        if (ss.ss_family == AF_INET)
            inet_ntop(AF_INET, &((struct sockaddr_in *)&ss)->sin_addr, peer_ip, sizeof(peer_ip));
        else if (ss.ss_family == AF_INET6)
            inet_ntop(AF_INET6, &((struct sockaddr_in6 *)&ss)->sin6_addr, peer_ip, sizeof(peer_ip));
    }

    gv_net_set_io_timeout(fd, 0);
    int rc = shard_rpc_raft_frame(s, fd, peer_ip);
    while (rc == 0 && atomic_load(&s->running)) {
        uint32_t magic;
        if (io_read_all(fd, &magic, sizeof(magic)) != 0 || magic != SHARD_RPC_RAFT_MAGIC) break;
        rc = shard_rpc_raft_frame(s, fd, peer_ip);
    }

    pthread_mutex_lock(&s->lock);
    s->lanes[lane].fd = -1;
    s->lanes[lane].done = 1;
    pthread_mutex_unlock(&s->lock);
    shutdown(fd, SHUT_RDWR);
    close(fd);
    return NULL;
}

/** @brief Join finished lane threads so their slots can be reused (lock held). */
static void reap_lanes_locked(GV_ShardRpcServer *s) {
    for (int i = 0; i < SHARD_RPC_MAX_LANES; i++) {
        if (s->lanes[i].used && s->lanes[i].done) {
            pthread_join(s->lanes[i].thread, NULL);
            s->lanes[i].used = 0;
            s->lanes[i].done = 0;
        }
    }
}

/** @brief Move a raft connection onto a dedicated lane; returns 1 if the lane now owns @p fd. */
static int shard_rpc_start_lane(GV_ShardRpcServer *s, int fd) {
    LaneArg *a = (LaneArg *)gv_alloc(sizeof(*a));
    if (!a) return 0;
    pthread_mutex_lock(&s->lock);
    reap_lanes_locked(s);
    int lane = -1;
    for (int i = 0; i < SHARD_RPC_MAX_LANES && atomic_load(&s->running); i++) {
        if (!s->lanes[i].used) { lane = i; break; }
    }
    int ok = 0;
    if (lane >= 0) {
        a->s = s; a->fd = fd; a->lane = lane;
        s->lanes[lane].used = 1;
        s->lanes[lane].done = 0;
        s->lanes[lane].fd = fd;
        if (pthread_create(&s->lanes[lane].thread, NULL, shard_rpc_lane_thread, a) == 0) ok = 1;
        else s->lanes[lane].used = 0;
    }
    pthread_mutex_unlock(&s->lock);
    if (!ok) gv_free(a);
    return ok;
}

/** @brief Serve one pooled connection; returns 1 if ownership of @p fd moved to a lane. */
static int shard_rpc_handle(GV_ShardRpcServer *s, int fd) {
    uint32_t magic;
    gv_net_set_io_timeout(fd, SHARD_RPC_IO_TIMEOUT_MS);
    if (io_read_all(fd, &magic, sizeof(magic)) != 0) return 0;
    if (magic == SHARD_RPC_REQ_MAGIC) shard_rpc_handle_search(s->mgr, fd);
    else if (magic == SHARD_RPC_MEM_MAGIC) shard_rpc_handle_members(s, fd);
    else if (magic == SHARD_RPC_RAFT_MAGIC) return shard_rpc_start_lane(s, fd);
    return 0;
}

static void *shard_rpc_worker(void *arg) {
    GV_ShardRpcServer *s = (GV_ShardRpcServer *)arg;
    pthread_mutex_lock(&s->lock);
    size_t me = s->n_workers;
    for (size_t i = 0; i < SHARD_RPC_WORKERS; i++) {
        if (pthread_equal(s->workers[i], pthread_self())) { me = i; break; }
    }
    for (;;) {
        while (s->q_len == 0 && atomic_load(&s->running))
            pthread_cond_wait(&s->queue_cond, &s->lock);
        if (s->q_len == 0) break;
        int fd = s->queue[s->q_head];
        s->q_head = (s->q_head + 1) % SHARD_RPC_QUEUE_CAP;
        s->q_len--;
        if (me < SHARD_RPC_WORKERS) s->worker_fd[me] = fd;
        pthread_mutex_unlock(&s->lock);

        int moved = atomic_load(&s->running) ? shard_rpc_handle(s, fd) : 0;

        pthread_mutex_lock(&s->lock);
        if (me < SHARD_RPC_WORKERS) s->worker_fd[me] = -1;
        if (!moved) close(fd);
    }
    pthread_mutex_unlock(&s->lock);
    return NULL;
}

static void *shard_rpc_accept_loop(void *arg) {
    GV_ShardRpcServer *s = (GV_ShardRpcServer *)arg;
    while (atomic_load(&s->running)) {
        int cfd = gv_net_accept_wait(s->listen_fd, 100, NULL, NULL);
        if (cfd < 0) {
            if (errno == EAGAIN || errno == EINTR || errno == ECONNABORTED) continue;
            break;
        }
        pthread_mutex_lock(&s->lock);
        if (atomic_load(&s->running) && s->q_len < SHARD_RPC_QUEUE_CAP) {
            s->queue[(s->q_head + s->q_len) % SHARD_RPC_QUEUE_CAP] = cfd;
            s->q_len++;
            pthread_cond_signal(&s->queue_cond);
            cfd = -1;
        }
        pthread_mutex_unlock(&s->lock);
        if (cfd >= 0) close(cfd);
    }
    return NULL;
}

GV_ShardRpcServer *shard_rpc_serve(GV_ShardManager *mgr,
                                   const char *bind_addr, uint16_t port) {
    if (!mgr) return NULL;

    GV_ShardRpcServer *s = (GV_ShardRpcServer *)gv_calloc(1, sizeof(*s));
    if (!s) return NULL;
    s->mgr = mgr;
    for (int i = 0; i < SHARD_RPC_WORKERS; i++) s->worker_fd[i] = -1;
    for (int i = 0; i < SHARD_RPC_MAX_LANES; i++) s->lanes[i].fd = -1;
    if (pthread_mutex_init(&s->lock, NULL) != 0) { gv_free(s); return NULL; }
    pthread_cond_init(&s->queue_cond, NULL);
    pthread_cond_init(&s->idle_cond, NULL);

    s->listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (s->listen_fd < 0) goto fail_sync;
    int one = 1;
    setsockopt(s->listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = (bind_addr && *bind_addr)
        ? inet_addr(bind_addr) : htonl(INADDR_ANY);

    if (bind(s->listen_fd, (struct sockaddr *)&addr, sizeof(addr)) < 0 ||
        listen(s->listen_fd, 64) < 0) {
        close(s->listen_fd);
        goto fail_sync;
    }

    struct sockaddr_in bound;
    socklen_t blen = sizeof(bound);
    s->port = getsockname(s->listen_fd, (struct sockaddr *)&bound, &blen) == 0
        ? ntohs(bound.sin_port) : port;

    atomic_store(&s->running, 1);
    pthread_mutex_lock(&s->lock);
    for (size_t i = 0; i < SHARD_RPC_WORKERS; i++) {
        if (pthread_create(&s->workers[i], NULL, shard_rpc_worker, s) != 0) break;
        s->n_workers++;
    }
    pthread_mutex_unlock(&s->lock);
    if (s->n_workers == 0 ||
        pthread_create(&s->accept_thread, NULL, shard_rpc_accept_loop, s) != 0) {
        atomic_store(&s->running, 0);
        pthread_mutex_lock(&s->lock);
        pthread_cond_broadcast(&s->queue_cond);
        pthread_mutex_unlock(&s->lock);
        for (size_t i = 0; i < s->n_workers; i++) pthread_join(s->workers[i], NULL);
        close(s->listen_fd);
        goto fail_sync;
    }
    return s;

fail_sync:
    pthread_cond_destroy(&s->idle_cond);
    pthread_cond_destroy(&s->queue_cond);
    pthread_mutex_destroy(&s->lock);
    gv_free(s);
    return NULL;
}

uint16_t shard_rpc_server_port(const GV_ShardRpcServer *server) {
    return server ? server->port : 0;
}

void shard_rpc_set_members_provider(GV_ShardRpcServer *server,
                                    GV_MembersProviderFn fn, void *ctx) {
    if (!server) return;
    pthread_mutex_lock(&server->lock);
    server->members_fn = fn;
    server->members_ctx = ctx;
    if (!fn) drain_locked(server);
    pthread_mutex_unlock(&server->lock);
}

static void set_raft(GV_ShardRpcServer *server, GV_RaftMsgHandler fn,
                     GV_RaftMsgHandlerEx fn_ex, void *ctx) {
    pthread_mutex_lock(&server->lock);
    server->raft_fn = fn;
    server->raft_ex_fn = fn_ex;
    server->raft_ctx = ctx;
    if (!fn && !fn_ex) drain_locked(server);
    pthread_mutex_unlock(&server->lock);
}

void shard_rpc_set_raft_handler(GV_ShardRpcServer *server,
                                GV_RaftMsgHandler fn, void *ctx) {
    if (server) set_raft(server, fn, NULL, ctx);
}

void shard_rpc_set_raft_handler_ex(GV_ShardRpcServer *server,
                                   GV_RaftMsgHandlerEx fn, void *ctx) {
    if (server) set_raft(server, NULL, fn, ctx);
}

int shard_rpc_raft_write(int fd, const void *bytes, size_t len) {
    if (fd < 0 || !bytes || len == 0 || len > SHARD_RPC_MAX_RAFT) return -1;
    uint8_t hdr[8];
    uint32_t magic = SHARD_RPC_RAFT_MAGIC, l = (uint32_t)len;
    memcpy(hdr, &magic, 4);
    memcpy(hdr + 4, &l, 4);
    return (io_write_all(fd, hdr, sizeof(hdr)) == 0 && io_write_all(fd, bytes, len) == 0) ? 0 : -1;
}

int shard_rpc_raft_connect(const char *host, uint16_t port, uint32_t connect_timeout_ms,
                           uint32_t io_timeout_ms) {
    if (!host) return -1;
    return gv_net_connect(host, port, connect_timeout_ms, io_timeout_ms);
}

int shard_rpc_send_raft(const char *host, uint16_t port,
                        const void *bytes, size_t len) {
    if (!host || !bytes || len == 0 || len > SHARD_RPC_MAX_RAFT) return -1;
    int fd = gv_net_connect(host, port, SHARD_RPC_CONNECT_TIMEOUT_MS, SHARD_RPC_IO_TIMEOUT_MS);
    if (fd < 0) return -1;
    int rc = shard_rpc_raft_write(fd, bytes, len);
    close(fd);
    return rc;
}

int shard_rpc_fetch_members(const char *host, uint16_t port,
                            char *out, size_t out_sz) {
    return shard_rpc_fetch_members_timeout(host, port, out, out_sz, SHARD_RPC_CONNECT_TIMEOUT_MS);
}

int shard_rpc_fetch_members_timeout(const char *host, uint16_t port,
                                    char *out, size_t out_sz, uint32_t timeout_ms) {
    if (!host || !out || out_sz == 0) return -1;

    int fd = gv_net_connect(host, port, timeout_ms, timeout_ms);
    if (fd < 0) return -1;

    uint32_t magic = SHARD_RPC_MEM_MAGIC;
    if (io_write_all(fd, &magic, sizeof(magic)) != 0) { close(fd); return -1; }

    uint32_t resp[2];
    if (io_read_all(fd, resp, sizeof(resp)) != 0 || resp[0] != SHARD_RPC_MEM_MAGIC) {
        close(fd);
        return -1;
    }
    uint32_t len = resp[1];
    if (len >= out_sz) len = (uint32_t)out_sz - 1;
    if (len > 0 && io_read_all(fd, out, len) != 0) { close(fd); return -1; }
    out[len] = '\0';
    close(fd);
    return (int)len;
}

void shard_rpc_server_stop(GV_ShardRpcServer *server) {
    if (!server) return;
    atomic_store(&server->running, 0);
    shutdown(server->listen_fd, SHUT_RDWR); /* unblock accept() */
    pthread_join(server->accept_thread, NULL);
    close(server->listen_fd);

    pthread_mutex_lock(&server->lock);
    pthread_cond_broadcast(&server->queue_cond);
    for (size_t i = 0; i < SHARD_RPC_WORKERS; i++)
        if (server->worker_fd[i] >= 0) shutdown(server->worker_fd[i], SHUT_RDWR);
    for (int i = 0; i < SHARD_RPC_MAX_LANES; i++)
        if (server->lanes[i].used && server->lanes[i].fd >= 0)
            shutdown(server->lanes[i].fd, SHUT_RDWR);
    pthread_mutex_unlock(&server->lock);

    for (size_t i = 0; i < server->n_workers; i++) pthread_join(server->workers[i], NULL);

    pthread_mutex_lock(&server->lock);
    while (server->q_len > 0) {
        close(server->queue[server->q_head]);
        server->q_head = (server->q_head + 1) % SHARD_RPC_QUEUE_CAP;
        server->q_len--;
    }
    for (int i = 0; i < SHARD_RPC_MAX_LANES; i++)
        if (server->lanes[i].used && server->lanes[i].fd >= 0)
            shutdown(server->lanes[i].fd, SHUT_RDWR);
    pthread_mutex_unlock(&server->lock);
    for (int i = 0; i < SHARD_RPC_MAX_LANES; i++)
        if (server->lanes[i].used) pthread_join(server->lanes[i].thread, NULL);

    pthread_cond_destroy(&server->idle_cond);
    pthread_cond_destroy(&server->queue_cond);
    pthread_mutex_destroy(&server->lock);
    gv_free(server);
}

/* ── client ───────────────────────────────────────────────────────────── */

int shard_rpc_search(const char *host, uint16_t port,
                     const float *query, size_t dim, size_t k,
                     GV_DistanceType distance_type, GV_SearchResult *results) {
    if (!host || !query || !results || dim == 0 || k == 0) return -1;

    int fd = gv_net_connect(host, port, SHARD_RPC_CONNECT_TIMEOUT_MS, SHARD_RPC_IO_TIMEOUT_MS);
    if (fd < 0) return -1;

    uint32_t hdr[4] = { SHARD_RPC_REQ_MAGIC, (uint32_t)k, (uint32_t)dim,
                        (uint32_t)distance_type };
    if (io_write_all(fd, hdr, sizeof(hdr)) != 0 ||
        io_write_all(fd, query, dim * sizeof(float)) != 0) {
        close(fd);
        return -1;
    }

    uint32_t resp[2];
    if (io_read_all(fd, resp, sizeof(resp)) != 0 ||
        resp[0] != SHARD_RPC_RESP_MAGIC) {
        close(fd);
        return -1;
    }

    uint32_t count = resp[1];
    if (count > k) count = (uint32_t)k; /* defensive */

    uint32_t got = 0;
    for (; got < count; got++) {
        uint64_t id; float d;
        float *vec = (float *)gv_alloc(dim * sizeof(float));
        if (!vec) break;
        if (io_read_all(fd, &id, sizeof(id)) != 0 ||
            io_read_all(fd, &d, sizeof(d)) != 0 ||
            io_read_all(fd, vec, dim * sizeof(float)) != 0) {
            gv_free(vec);
            break;
        }
        results[got].vector = vector_create_from_data(dim, vec);
        gv_free(vec);
        results[got].sparse_vector = NULL;
        results[got].is_sparse = 0;
        results[got].distance = d;
        results[got].id = (size_t)id;
    }
    close(fd);
    return (int)got;
}

typedef struct {
    char             host[256];
    uint16_t         port;
    int              node_id;
    const float     *query;
    size_t           dim;
    size_t           k;
    GV_DistanceType  distance_type;
    GV_SearchResult *out;
    int              n;
    pthread_t        thread;
    int              started;
} ShardRpcFanout;

/** @brief Fan-out worker: query one remote node into its own result slab. */
static void *shard_rpc_fanout_thread(void *arg) {
    ShardRpcFanout *f = (ShardRpcFanout *)arg;
    f->n = shard_rpc_search(f->host, f->port, f->query, f->dim, f->k, f->distance_type, f->out);
    return NULL;
}

typedef struct { float d; size_t i; } ShardRpcRank;

static int shard_rpc_rank_cmp(const void *a, const void *b) {
    float da = ((const ShardRpcRank *)a)->d, db = ((const ShardRpcRank *)b)->d;
    return (da > db) - (da < db);
}

int shard_rpc_search_targets(GV_ShardManager *mgr, int include_local, int local_node_id,
                             const GV_ShardRpcTarget *targets, size_t n_targets,
                             const float *query, size_t dim, size_t k,
                             GV_DistanceType distance_type,
                             GV_SearchResult *results, int *result_nodes) {
    if (!mgr || !query || !results || dim == 0 || k == 0 || (n_targets && !targets)) return -1;

    size_t slabs = n_targets + 1;
    GV_SearchResult *all = (GV_SearchResult *)gv_alloc(slabs * k * sizeof(GV_SearchResult));
    int *tags = (int *)gv_alloc(slabs * k * sizeof(int));
    ShardRpcFanout *jobs = (ShardRpcFanout *)gv_calloc(n_targets ? n_targets : 1, sizeof(ShardRpcFanout));
    if (!all || !tags || !jobs) {
        gv_free(all); gv_free(tags); gv_free(jobs);
        return -1;
    }

    size_t njobs = 0;
    for (size_t i = 0; i < n_targets; i++) {
        ShardRpcFanout *f = &jobs[njobs];
        if (!targets[i].address ||
            shard_rpc_split_addr(targets[i].address, f->host, sizeof(f->host), &f->port) != 0 ||
            f->port == 0)
            continue;
        f->node_id = targets[i].node_id;
        f->query = query;
        f->dim = dim;
        f->k = k;
        f->distance_type = distance_type;
        f->out = all + (njobs + 1) * k;
        f->started = pthread_create(&f->thread, NULL, shard_rpc_fanout_thread, f) == 0;
        njobs++;
    }

    size_t total = 0;
    if (include_local) {
        int ln = shard_search(mgr, query, k, all, distance_type);
        for (int i = 0; i < ln; i++) tags[total++] = local_node_id;
    }
    for (size_t j = 0; j < njobs; j++) {
        ShardRpcFanout *f = &jobs[j];
        if (f->started) pthread_join(f->thread, NULL);
        else shard_rpc_fanout_thread(f);
        if (f->n <= 0) continue;
        memmove(all + total, f->out, (size_t)f->n * sizeof(GV_SearchResult));
        for (int i = 0; i < f->n; i++) tags[total++] = f->node_id;
    }
    gv_free(jobs);

    size_t kept = 0;
    ShardRpcRank *rank = total ? (ShardRpcRank *)gv_alloc(total * sizeof(ShardRpcRank)) : NULL;
    if (total && !rank) {
        gv_search_results_free(all, total);
    } else if (total) {
        for (size_t i = 0; i < total; i++) { rank[i].d = all[i].distance; rank[i].i = i; }
        qsort(rank, total, sizeof(ShardRpcRank), shard_rpc_rank_cmp);
        kept = total < k ? total : k;
        for (size_t i = 0; i < kept; i++) {
            results[i] = all[rank[i].i];
            if (result_nodes) result_nodes[i] = tags[rank[i].i];
        }
        for (size_t i = kept; i < total; i++) gv_search_results_free(&all[rank[i].i], 1);
    }
    gv_free(rank);
    gv_free(tags);
    gv_free(all);
    return (int)kept;
}

int shard_rpc_search_distributed(GV_ShardManager *mgr, const float *query,
                                 size_t dim, size_t k,
                                 GV_DistanceType distance_type,
                                 GV_SearchResult *results) {
    if (!mgr || !query || !results || dim == 0 || k == 0) return -1;

    GV_ShardInfo *shards = NULL;
    size_t nshards = 0;
    if (shard_list(mgr, &shards, &nshards) != 0) return -1;

    GV_ShardRpcTarget *targets =
        (GV_ShardRpcTarget *)gv_calloc(nshards ? nshards : 1, sizeof(GV_ShardRpcTarget));
    if (!targets) {
        shard_free_list(shards, nshards);
        return -1;
    }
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
    int rc = shard_rpc_search_targets(mgr, 1, -1, targets, nt, query, dim, k,
                                      distance_type, results, NULL);
    gv_free(targets);
    shard_free_list(shards, nshards);
    return rc;
}

#endif /* _WIN32 */

int shard_rpc_split_addr(const char *addr, char *host, size_t hostsz, uint16_t *port) {
    if (!addr || !host || !port) return -1;
    const char *colon = strrchr(addr, ':');
    if (!colon || colon == addr) return -1;
    size_t hlen = (size_t)(colon - addr);
    if (hlen >= hostsz) return -1;
    char *end = NULL;
    long p = strtol(colon + 1, &end, 10);
    if (end == colon + 1 || p < 0 || p > 65535) return -1;
    memcpy(host, addr, hlen);
    host[hlen] = '\0';
    *port = (uint16_t)p;
    return 0;
}
