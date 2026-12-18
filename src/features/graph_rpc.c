/**
 * @file graph_rpc.c
 * @brief TCP transport for cross-partition graph traversal (see graph_rpc.h).
 */

#ifdef _WIN32
/* This TCP transport relies on POSIX socket headers that are not available in
 * the MinGW/Windows build environment.  The Python wheel uses the library
 * directly (in-process) and never starts this network server, so provide an
 * in-process stub that preserves the API contract so the library still links
 * on Windows (the networked RPC features are never exercised there). */
#include "features/graph_rpc.h"
#include "core/memory.h"
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

struct GV_GraphRpcServer { int _unused; };

void graph_rpc_config_init(GV_GraphRpcConfig *cfg) {
    if (cfg) memset(cfg, 0, sizeof(*cfg));
}

GV_GraphRpcServer *graph_rpc_serve_config(GV_GraphDB *partition,
                                          const GV_GraphRpcConfig *cfg) {
    (void)partition; (void)cfg;
    return NULL;
}

GV_GraphRpcServer *graph_rpc_serve(GV_GraphDB *partition,
                                   const char *bind_addr, uint16_t port) {
    (void)partition; (void)bind_addr; (void)port;
    return NULL;
}

uint16_t graph_rpc_server_port(const GV_GraphRpcServer *server) {
    (void)server;
    return 0;
}

void graph_rpc_server_stop(GV_GraphRpcServer *server) {
    (void)server;
}

int graph_rpc_neighbors(const char *host, uint16_t port, uint64_t node_id,
                        const char *predicate, uint64_t *out, size_t max) {
    (void)host; (void)port; (void)node_id; (void)predicate; (void)out; (void)max;
    return -1;
}

int graph_rpc_neighbors_batch(const char *host, uint16_t port, const char *auth_token,
                              const uint64_t *nodes, size_t n, const char *predicate,
                              size_t max_per_node, uint64_t **ids_out,
                              size_t *start, size_t *count) {
    (void)host; (void)port; (void)auth_token; (void)nodes; (void)n; (void)predicate;
    (void)max_per_node; (void)ids_out; (void)start; (void)count;
    return -1;
}

int graph_dist_khop_net(const GV_GraphPartition *parts, size_t nparts,
                        GV_GraphPlacementFn place, void *place_ctx,
                        uint64_t start, size_t k, const char *predicate,
                        uint64_t *out_ids, size_t max_out, size_t max_nodes) {
    (void)parts; (void)nparts; (void)place; (void)place_ctx; (void)start;
    (void)k; (void)predicate; (void)out_ids; (void)max_out; (void)max_nodes;
    return -1;
}

int cypher_dist_match(const GV_GraphPartition *parts, size_t nparts,
                      GV_GraphPlacementFn place, void *place_ctx,
                      uint64_t start_id, const char *rel_type,
                      size_t min_hops, size_t max_hops,
                      uint64_t *out_ids, size_t max_out, size_t max_nodes) {
    (void)parts; (void)nparts; (void)place; (void)place_ctx; (void)start_id;
    (void)rel_type; (void)min_hops; (void)max_hops; (void)out_ids; (void)max_out;
    (void)max_nodes;
    return -1;
}

int cypher_dist_path(const GV_GraphPartition *parts, size_t nparts,
                     GV_GraphPlacementFn place, void *place_ctx,
                     uint64_t start_id, const GV_CypherSegment *segments,
                     size_t n_segments, uint64_t *out_ids, size_t max_out,
                     size_t max_nodes) {
    (void)parts; (void)nparts; (void)place; (void)place_ctx; (void)start_id;
    (void)segments; (void)n_segments; (void)out_ids; (void)max_out;
    (void)max_nodes;
    return -1;
}

int cypher_dist_query(const GV_GraphPartition *parts, size_t nparts,
                      GV_GraphPlacementFn place, void *place_ctx,
                      const char *query,
                      uint64_t *out_ids, size_t max_out, size_t max_nodes) {
    (void)parts; (void)nparts; (void)place; (void)place_ctx; (void)query;
    (void)out_ids; (void)max_out; (void)max_nodes;
    return -1;
}

#else  /* POSIX implementation below */

#include "features/graph_rpc.h"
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
#include <sys/socket.h>
#include <arpa/inet.h>

#define GRAPH_RPC_REQ_MAGIC  0x32524747u  /**< "GGR2" */
#define GRAPH_RPC_RESP_MAGIC 0x32534747u  /**< "GGS2" */
#define GRAPH_RPC_MAX_NEIGH  (1u << 24)
#define GRAPH_RPC_MAX_BATCH  65536u
#define GRAPH_RPC_MAX_TOTAL  ((size_t)1 << 24)
#define GRAPH_RPC_MAX_PRED   4096u
#define GRAPH_RPC_MAX_TOKEN  1024u
#define GRAPH_RPC_CONNECT_TIMEOUT_MS 3000u
#define GRAPH_RPC_IO_TIMEOUT_MS 10000u
#define GRAPH_RPC_DEFAULT_CONNS 16u

#define GRAPH_RPC_OK           0u
#define GRAPH_RPC_UNAUTHORIZED 1u
#define GRAPH_RPC_BAD_REQUEST  2u

struct GV_GraphRpcServer {
    GV_GraphDB     *partition;
    int             listen_fd;
    uint16_t        port;
    pthread_t       thread;
    _Atomic int     running;
    char           *token;
    size_t          token_len;
    uint32_t        io_timeout_ms;
    uint32_t        max_conns;
    pthread_mutex_t mu;
    pthread_cond_t  idle;
    int            *client_fds;
    uint32_t        active;
};

typedef struct {
    uint64_t *p;
    size_t    n;
    size_t    cap;
} IdBuf;

/** @brief Ensure room for @p extra more ids. @return 0 or -1 on OOM / over the total cap. */
static int idbuf_reserve(IdBuf *b, size_t extra) {
    if (extra > GRAPH_RPC_MAX_TOTAL || b->n > GRAPH_RPC_MAX_TOTAL - extra) return -1;
    if (b->cap - b->n >= extra) return 0;
    size_t ncap = b->cap ? b->cap : 64;
    while (ncap - b->n < extra) ncap *= 2;
    uint64_t *np = (uint64_t *)gv_realloc(b->p, ncap * sizeof(uint64_t));
    if (!np) return -1;
    b->p = np;
    b->cap = ncap;
    return 0;
}

/** @brief Constant-time token comparison. @return 1 if equal. */
static int token_equal(const char *a, size_t alen, const char *b, size_t blen) {
    unsigned char diff = (unsigned char)(alen != blen);
    size_t n = alen < blen ? alen : blen;
    for (size_t i = 0; i < n; i++) diff |= (unsigned char)(a[i] ^ b[i]);
    return diff == 0;
}

/** @brief Send a bare status response. */
static void graph_rpc_send_status(int fd, uint32_t status) {
    uint32_t resp[2] = { GRAPH_RPC_RESP_MAGIC, status };
    (void)gv_net_write_all(fd, resp, sizeof(resp));
}

/** @brief Serve one batched neighbour request on @p fd. */
static void graph_rpc_handle(GV_GraphRpcServer *s, int fd) {
    uint32_t magic, tlen, plen, max, n;
    if (gv_net_read_all(fd, &magic, sizeof(magic)) != 0 || magic != GRAPH_RPC_REQ_MAGIC) return;
    if (gv_net_read_all(fd, &tlen, sizeof(tlen)) != 0) return;
    if (tlen > GRAPH_RPC_MAX_TOKEN) { graph_rpc_send_status(fd, GRAPH_RPC_UNAUTHORIZED); return; }
    char tok[GRAPH_RPC_MAX_TOKEN];
    if (tlen > 0 && gv_net_read_all(fd, tok, tlen) != 0) return;
    if (s->token && !token_equal(tok, tlen, s->token, s->token_len)) {
        graph_rpc_send_status(fd, GRAPH_RPC_UNAUTHORIZED);
        return;
    }

    if (gv_net_read_all(fd, &plen, sizeof(plen)) != 0) return;
    if (plen > GRAPH_RPC_MAX_PRED) { graph_rpc_send_status(fd, GRAPH_RPC_BAD_REQUEST); return; }
    char predbuf[GRAPH_RPC_MAX_PRED + 1];
    const char *predicate = NULL;
    if (plen > 0) {
        if (gv_net_read_all(fd, predbuf, plen) != 0) return;
        predbuf[plen] = '\0';
        predicate = predbuf;
    }
    if (gv_net_read_all(fd, &max, sizeof(max)) != 0) return;
    if (gv_net_read_all(fd, &n, sizeof(n)) != 0) return;
    if (n > GRAPH_RPC_MAX_BATCH) { graph_rpc_send_status(fd, GRAPH_RPC_BAD_REQUEST); return; }
    if (max > GRAPH_RPC_MAX_NEIGH) max = GRAPH_RPC_MAX_NEIGH;

    uint64_t *nodes = n ? (uint64_t *)gv_alloc((size_t)n * sizeof(uint64_t)) : NULL;
    if (n && !nodes) return;
    if (n && gv_net_read_all(fd, nodes, (size_t)n * sizeof(uint64_t)) != 0) { gv_free(nodes); return; }

    size_t cap = max < 4096u ? max : 4096u;
    uint64_t *neigh = cap ? (uint64_t *)gv_alloc(cap * sizeof(uint64_t)) : NULL;
    if (cap && !neigh) { gv_free(nodes); return; }

    graph_rpc_send_status(fd, GRAPH_RPC_OK);
    for (uint32_t i = 0; i < n; i++) {
        int got = 0;
        while (cap > 0) {
            got = graph_get_out_neighbors_typed(s->partition, nodes[i], predicate, neigh, cap);
            if (got < 0) { got = 0; break; }
            if ((size_t)got < cap || cap >= max) break;
            size_t ncap = cap * 2 > max ? max : cap * 2;
            uint64_t *nb = (uint64_t *)gv_realloc(neigh, ncap * sizeof(uint64_t));
            if (!nb) break;
            neigh = nb;
            cap = ncap;
        }
        uint32_t cnt = (uint32_t)got;
        if (gv_net_write_all(fd, &cnt, sizeof(cnt)) != 0) break;
        if (cnt > 0 && gv_net_write_all(fd, neigh, (size_t)cnt * sizeof(uint64_t)) != 0) break;
    }
    gv_free(neigh);
    gv_free(nodes);
}

typedef struct {
    GV_GraphRpcServer *s;
    int                fd;
    uint32_t           slot;
} GraphRpcWorker;

/** @brief Per-connection worker: serve the request, then release the slot. */
static void *graph_rpc_worker(void *arg) {
    GraphRpcWorker *w = (GraphRpcWorker *)arg;
    GV_GraphRpcServer *s = w->s;
    graph_rpc_handle(s, w->fd);
    pthread_mutex_lock(&s->mu);
    close(w->fd);
    s->client_fds[w->slot] = -1;
    s->active--;
    pthread_cond_broadcast(&s->idle);
    pthread_mutex_unlock(&s->mu);
    gv_free(w);
    return NULL;
}

/** @brief Accept loop: hands each connection to a detached worker, bounded by max_conns. */
static void *graph_rpc_accept_loop(void *arg) {
    GV_GraphRpcServer *s = (GV_GraphRpcServer *)arg;
    while (s->running) {
        pthread_mutex_lock(&s->mu);
        int full = s->active >= s->max_conns;
        pthread_mutex_unlock(&s->mu);
        if (full) { usleep(10000); continue; }

        int cfd = gv_net_accept_wait(s->listen_fd, 100, NULL, NULL);
        if (cfd < 0) {
            if (errno == EAGAIN || errno == EINTR || errno == ECONNABORTED) continue;
            break;
        }
        if (!s->running) { close(cfd); break; }
        gv_net_nosigpipe(cfd);
        gv_net_set_io_timeout(cfd, s->io_timeout_ms);

        GraphRpcWorker *w = (GraphRpcWorker *)gv_alloc(sizeof(*w));
        if (!w) { close(cfd); continue; }
        w->s = s;
        w->fd = cfd;
        pthread_mutex_lock(&s->mu);
        uint32_t slot = 0;
        while (slot < s->max_conns && s->client_fds[slot] >= 0) slot++;
        w->slot = slot;
        s->client_fds[slot] = cfd;
        s->active++;
        pthread_mutex_unlock(&s->mu);

        pthread_t th;
        pthread_attr_t attr;
        int ok = pthread_attr_init(&attr) == 0;
        if (ok) {
            pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
            ok = pthread_create(&th, &attr, graph_rpc_worker, w) == 0;
            pthread_attr_destroy(&attr);
        }
        if (!ok) {
            pthread_mutex_lock(&s->mu);
            s->client_fds[slot] = -1;
            s->active--;
            pthread_mutex_unlock(&s->mu);
            close(cfd);
            gv_free(w);
        }
    }
    return NULL;
}

void graph_rpc_config_init(GV_GraphRpcConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->io_timeout_ms = GRAPH_RPC_IO_TIMEOUT_MS;
    cfg->max_connections = GRAPH_RPC_DEFAULT_CONNS;
}

/** @brief Resolve a bind address (NULL/""/"localhost" mean 127.0.0.1). @return 0 or -1. */
static int graph_rpc_parse_bind(const char *bind_addr, struct in_addr *out) {
    if (!bind_addr || !*bind_addr || strcmp(bind_addr, "localhost") == 0) {
        out->s_addr = htonl(INADDR_LOOPBACK);
        return 0;
    }
    return inet_pton(AF_INET, bind_addr, out) == 1 ? 0 : -1;
}

GV_GraphRpcServer *graph_rpc_serve_config(GV_GraphDB *partition,
                                          const GV_GraphRpcConfig *cfg) {
    if (!partition || !cfg) return NULL;
    int has_token = cfg->auth_token && *cfg->auth_token;
    if (!has_token && !cfg->allow_unauthenticated) return NULL;
    if (has_token && strlen(cfg->auth_token) > GRAPH_RPC_MAX_TOKEN) return NULL;

    struct in_addr ip;
    if (graph_rpc_parse_bind(cfg->bind_addr, &ip) != 0) return NULL;

    GV_GraphRpcServer *s = (GV_GraphRpcServer *)gv_calloc(1, sizeof(*s));
    if (!s) return NULL;
    s->partition = partition;
    s->io_timeout_ms = cfg->io_timeout_ms ? cfg->io_timeout_ms : GRAPH_RPC_IO_TIMEOUT_MS;
    s->max_conns = cfg->max_connections ? cfg->max_connections : GRAPH_RPC_DEFAULT_CONNS;
    s->listen_fd = -1;
    if (has_token) {
        s->token_len = strlen(cfg->auth_token);
        s->token = (char *)gv_alloc(s->token_len + 1);
        if (!s->token) { gv_free(s); return NULL; }
        memcpy(s->token, cfg->auth_token, s->token_len + 1);
    }
    s->client_fds = (int *)gv_alloc(s->max_conns * sizeof(int));
    if (!s->client_fds) { gv_free(s->token); gv_free(s); return NULL; }
    for (uint32_t i = 0; i < s->max_conns; i++) s->client_fds[i] = -1;
    if (pthread_mutex_init(&s->mu, NULL) != 0) {
        gv_free(s->client_fds); gv_free(s->token); gv_free(s); return NULL;
    }
    if (pthread_cond_init(&s->idle, NULL) != 0) {
        pthread_mutex_destroy(&s->mu);
        gv_free(s->client_fds); gv_free(s->token); gv_free(s); return NULL;
    }

    s->listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (s->listen_fd < 0) goto fail;
    int one = 1;
    setsockopt(s->listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg->port);
    addr.sin_addr = ip;

    if (bind(s->listen_fd, (struct sockaddr *)&addr, sizeof(addr)) < 0 ||
        listen(s->listen_fd, 16) < 0)
        goto fail;

    struct sockaddr_in bound;
    socklen_t blen = sizeof(bound);
    s->port = (getsockname(s->listen_fd, (struct sockaddr *)&bound, &blen) == 0)
        ? ntohs(bound.sin_port) : cfg->port;

    s->running = 1;
    if (pthread_create(&s->thread, NULL, graph_rpc_accept_loop, s) != 0) goto fail;
    return s;

fail:
    if (s->listen_fd >= 0) close(s->listen_fd);
    pthread_cond_destroy(&s->idle);
    pthread_mutex_destroy(&s->mu);
    gv_free(s->client_fds);
    gv_free(s->token);
    gv_free(s);
    return NULL;
}

GV_GraphRpcServer *graph_rpc_serve(GV_GraphDB *partition,
                                   const char *bind_addr, uint16_t port) {
    struct in_addr ip;
    if (graph_rpc_parse_bind(bind_addr, &ip) != 0) return NULL;
    if ((ntohl(ip.s_addr) >> 24) != 127u) return NULL;
    GV_GraphRpcConfig cfg;
    graph_rpc_config_init(&cfg);
    cfg.bind_addr = bind_addr;
    cfg.port = port;
    cfg.allow_unauthenticated = 1;
    return graph_rpc_serve_config(partition, &cfg);
}

uint16_t graph_rpc_server_port(const GV_GraphRpcServer *server) {
    return server ? server->port : 0;
}

void graph_rpc_server_stop(GV_GraphRpcServer *server) {
    if (!server) return;
    server->running = 0;
    pthread_join(server->thread, NULL);
    close(server->listen_fd);

    pthread_mutex_lock(&server->mu);
    for (uint32_t i = 0; i < server->max_conns; i++)
        if (server->client_fds[i] >= 0) shutdown(server->client_fds[i], SHUT_RDWR);
    while (server->active > 0) pthread_cond_wait(&server->idle, &server->mu);
    pthread_mutex_unlock(&server->mu);

    pthread_cond_destroy(&server->idle);
    pthread_mutex_destroy(&server->mu);
    gv_free(server->client_fds);
    gv_free(server->token);
    gv_free(server);
}

int graph_rpc_neighbors_batch(const char *host, uint16_t port, const char *auth_token,
                              const uint64_t *nodes, size_t n, const char *predicate,
                              size_t max_per_node, uint64_t **ids_out,
                              size_t *start, size_t *count) {
    if (!host || !ids_out || (n > 0 && (!nodes || !start || !count))) return -1;
    if (n > GRAPH_RPC_MAX_BATCH) return -1;
    *ids_out = NULL;
    size_t plen = predicate ? strlen(predicate) : 0;
    size_t tlen = auth_token ? strlen(auth_token) : 0;
    if (plen > GRAPH_RPC_MAX_PRED || tlen > GRAPH_RPC_MAX_TOKEN) return -1;
    if (n == 0) return 0;

    int fd = gv_net_connect(host, port, GRAPH_RPC_CONNECT_TIMEOUT_MS, GRAPH_RPC_IO_TIMEOUT_MS);
    if (fd < 0) return -1;

    uint32_t magic = GRAPH_RPC_REQ_MAGIC;
    uint32_t tl = (uint32_t)tlen, pl = (uint32_t)plen, cnt32 = (uint32_t)n;
    uint32_t mx = (uint32_t)(max_per_node > GRAPH_RPC_MAX_NEIGH ? GRAPH_RPC_MAX_NEIGH : max_per_node);
    if (gv_net_write_all(fd, &magic, sizeof(magic)) != 0 ||
        gv_net_write_all(fd, &tl, sizeof(tl)) != 0 ||
        (tlen > 0 && gv_net_write_all(fd, auth_token, tlen) != 0) ||
        gv_net_write_all(fd, &pl, sizeof(pl)) != 0 ||
        (plen > 0 && gv_net_write_all(fd, predicate, plen) != 0) ||
        gv_net_write_all(fd, &mx, sizeof(mx)) != 0 ||
        gv_net_write_all(fd, &cnt32, sizeof(cnt32)) != 0 ||
        gv_net_write_all(fd, nodes, n * sizeof(uint64_t)) != 0) {
        close(fd);
        return -1;
    }

    uint32_t resp[2];
    if (gv_net_read_all(fd, resp, sizeof(resp)) != 0 || resp[0] != GRAPH_RPC_RESP_MAGIC ||
        resp[1] != GRAPH_RPC_OK) {
        close(fd);
        return -1;
    }

    IdBuf b = { NULL, 0, 0 };
    for (size_t i = 0; i < n; i++) {
        uint32_t c;
        if (gv_net_read_all(fd, &c, sizeof(c)) != 0 || c > mx || idbuf_reserve(&b, c) != 0 ||
            (c > 0 && gv_net_read_all(fd, b.p + b.n, (size_t)c * sizeof(uint64_t)) != 0)) {
            gv_free(b.p);
            close(fd);
            return -1;
        }
        start[i] = b.n;
        count[i] = c;
        b.n += c;
    }
    close(fd);
    *ids_out = b.p;
    return 0;
}

int graph_rpc_neighbors(const char *host, uint16_t port, uint64_t node_id,
                        const char *predicate, uint64_t *out, size_t max) {
    if (!host || !out || max == 0) return -1;
    uint64_t *ids = NULL;
    size_t st = 0, cnt = 0;
    if (graph_rpc_neighbors_batch(host, port, NULL, &node_id, 1, predicate, max,
                                  &ids, &st, &cnt) != 0)
        return -1;
    if (cnt > max) cnt = max;
    if (cnt > 0) memcpy(out, ids + st, cnt * sizeof(uint64_t));
    gv_free(ids);
    return (int)cnt;
}

typedef struct {
    const GV_GraphPartition *parts;
    size_t                   nparts;
    GV_GraphPlacementFn      place;
    void                    *place_ctx;
    const char              *predicate;
} NetFetchCtx;

/** @brief Split "host:port". @return 0 and fills @p host / @p port, or -1. */
static int graph_rpc_split_addr(const char *addr, char *host, size_t hcap, uint16_t *port) {
    const char *colon = strrchr(addr, ':');
    if (!colon || colon == addr) return -1;
    size_t hlen = (size_t)(colon - addr);
    if (hlen >= hcap) return -1;
    memcpy(host, addr, hlen);
    host[hlen] = '\0';
    char *end = NULL;
    long pt = strtol(colon + 1, &end, 10);
    if (!end || *end != '\0' || pt <= 0 || pt > 65535) return -1;
    *port = (uint16_t)pt;
    return 0;
}

/** @brief Batched neighbour source: local partitions read in-process, each remote partition gets one request. */
static int net_fetch_batch(const uint64_t *nodes, size_t n, size_t max_per_node,
                           uint64_t **ids_out, size_t *start, size_t *count, void *vctx) {
    NetFetchCtx *c = (NetFetchCtx *)vctx;
    IdBuf b = { NULL, 0, 0 };
    uint32_t *pidx = (uint32_t *)gv_alloc(n * sizeof(uint32_t));
    uint8_t *done = (uint8_t *)gv_calloc(n, 1);
    uint64_t *sub = (uint64_t *)gv_alloc(n * sizeof(uint64_t));
    size_t *subpos = (size_t *)gv_alloc(n * sizeof(size_t));
    size_t *sst = (size_t *)gv_alloc(n * sizeof(size_t));
    size_t *scnt = (size_t *)gv_alloc(n * sizeof(size_t));
    int rc = -1;
    if (!pidx || !done || !sub || !subpos || !sst || !scnt) goto out;
    if (max_per_node > GRAPH_RPC_MAX_NEIGH) max_per_node = GRAPH_RPC_MAX_NEIGH;

    for (size_t i = 0; i < n; i++) {
        uint32_t p = c->place ? c->place(nodes[i], c->nparts, c->place_ctx)
                              : (uint32_t)(nodes[i] % c->nparts);
        pidx[i] = p;
        start[i] = 0;
        count[i] = 0;
        if (p >= c->nparts) { done[i] = 1; continue; }
        const GV_GraphPartition *part = &c->parts[p];
        if (part->local) {
            if (idbuf_reserve(&b, max_per_node) != 0) goto out;
            int got = graph_get_out_neighbors_typed(part->local, nodes[i], c->predicate,
                                                    b.p + b.n, max_per_node);
            start[i] = b.n;
            count[i] = got > 0 ? (size_t)got : 0;
            b.n += count[i];
            done[i] = 1;
        } else if (!part->remote_addr) {
            done[i] = 1;
        }
    }

    for (size_t i = 0; i < n; i++) {
        if (done[i]) continue;
        uint32_t p = pidx[i];
        size_t m = 0;
        for (size_t j = i; j < n && m < GRAPH_RPC_MAX_BATCH; j++) {
            if (done[j] || pidx[j] != p) continue;
            sub[m] = nodes[j];
            subpos[m++] = j;
            done[j] = 1;
        }
        const GV_GraphPartition *part = &c->parts[p];
        char host[256];
        uint16_t port;
        uint64_t *rids = NULL;
        if (graph_rpc_split_addr(part->remote_addr, host, sizeof(host), &port) != 0 ||
            graph_rpc_neighbors_batch(host, port, part->auth_token, sub, m, c->predicate,
                                      max_per_node, &rids, sst, scnt) != 0) {
            gv_free(rids);
            continue;
        }
        size_t total = 0;
        for (size_t q = 0; q < m; q++) total += scnt[q];
        if (idbuf_reserve(&b, total) != 0) { gv_free(rids); goto out; }
        for (size_t q = 0; q < m; q++) {
            size_t pos = subpos[q];
            start[pos] = b.n;
            count[pos] = scnt[q];
            if (scnt[q] > 0) memcpy(b.p + b.n, rids + sst[q], scnt[q] * sizeof(uint64_t));
            b.n += scnt[q];
        }
        gv_free(rids);
    }
    *ids_out = b.p;
    b.p = NULL;
    rc = 0;

out:
    gv_free(b.p);
    gv_free(pidx);
    gv_free(done);
    gv_free(sub);
    gv_free(subpos);
    gv_free(sst);
    gv_free(scnt);
    return rc;
}

int graph_dist_khop_net(const GV_GraphPartition *parts, size_t nparts,
                        GV_GraphPlacementFn place, void *place_ctx,
                        uint64_t start, size_t k, const char *predicate,
                        uint64_t *out_ids, size_t max_out, size_t max_nodes) {
    if (!parts || nparts == 0) return -1;
    NetFetchCtx c = { parts, nparts, place, place_ctx, predicate };
    return graph_dist_khop_multi_batch(net_fetch_batch, &c, max_nodes ? max_nodes : 16,
                                       &start, 1, k, 0, out_ids, max_out);
}

int cypher_dist_match(const GV_GraphPartition *parts, size_t nparts,
                      GV_GraphPlacementFn place, void *place_ctx,
                      uint64_t start_id, const char *rel_type,
                      size_t min_hops, size_t max_hops,
                      uint64_t *out_ids, size_t max_out, size_t max_nodes) {
    if (!parts || nparts == 0 || !out_ids || max_out == 0) return -1;
    if (max_hops < min_hops) return -1;
    NetFetchCtx c = { parts, nparts, place, place_ctx, rel_type };
    return graph_dist_khop_multi_batch(net_fetch_batch, &c, max_nodes ? max_nodes : 16,
                                       &start_id, 1, max_hops, min_hops, out_ids, max_out);
}

int cypher_dist_path(const GV_GraphPartition *parts, size_t nparts,
                     GV_GraphPlacementFn place, void *place_ctx,
                     uint64_t start_id, const GV_CypherSegment *segments,
                     size_t n_segments, uint64_t *out_ids, size_t max_out,
                     size_t max_nodes) {
    if (!parts || nparts == 0 || !out_ids || max_out == 0 || !segments || n_segments == 0)
        return -1;
    if (max_nodes < 16) max_nodes = 16;
    for (size_t s = 0; s < n_segments; s++)
        if (segments[s].max_hops < segments[s].min_hops) return -1;

    uint64_t *cur = (uint64_t *)gv_alloc(max_nodes * sizeof(uint64_t));
    uint64_t *nxt = (uint64_t *)gv_alloc(max_nodes * sizeof(uint64_t));
    if (!cur || !nxt) { gv_free(cur); gv_free(nxt); return -1; }

    NetFetchCtx c = { parts, nparts, place, place_ctx, NULL };
    cur[0] = start_id;
    size_t cn = 1;

    for (size_t s = 0; s < n_segments; s++) {
        c.predicate = segments[s].rel_type;
        int m = graph_dist_khop_multi_batch(net_fetch_batch, &c, max_nodes, cur, cn,
                                            segments[s].max_hops, segments[s].min_hops,
                                            nxt, max_nodes);
        if (m < 0) { gv_free(cur); gv_free(nxt); return -1; }
        uint64_t *tmp = cur; cur = nxt; nxt = tmp;
        cn = (size_t)m;
        if (cn == 0) break;
    }

    size_t kept = cn < max_out ? cn : max_out;
    memcpy(out_ids, cur, kept * sizeof(uint64_t));
    gv_free(cur);
    gv_free(nxt);
    return (int)kept;
}

/* Parse one or more chained `-[:REL*MIN..MAX]->` segments plus `id(a)=N`.
 * ":REL" and the min bound are optional. Fills @p segs (rel_type points into
 * @p reltbl). Returns 0 and sets @p n_segs and @p start, or -1 on failure. */
static int cypher_parse_segments(const char *q, GV_CypherSegment *segs,
                                 char reltbl[][128], size_t max_segs,
                                 size_t *n_segs, uint64_t *start) {
    if (!q) return -1;
    const char *idp = strstr(q, "id(");
    if (!idp) return -1;
    const char *eq = strchr(idp, '=');
    if (!eq) return -1;
    *start = strtoull(eq + 1, NULL, 10);

    size_t n = 0;
    const char *p = q;
    while (n < max_segs) {
        const char *star = strchr(p, '*');
        if (!star) break;

        /* Nearest '[' before the star delimits this relationship segment. */
        const char *lb = star;
        while (lb > q && *lb != '[') lb--;
        if (*lb != '[') { p = star + 1; continue; }

        const char *tp = lb + 1;
        if (*tp == ':') tp++;
        size_t tl = 0;
        char *rel = reltbl[n];
        while (tp < star && *tp && *tp != '*' && *tp != ']' && tl < 127) rel[tl++] = *tp++;
        rel[tl] = '\0';

        const char *rp = star + 1;
        char *end = NULL;
        unsigned long lo = strtoul(rp, &end, 10);
        unsigned long hi;
        if (end && end[0] == '.' && end[1] == '.') {
            hi = strtoul(end + 2, NULL, 10);
        } else {
            hi = lo;
            lo = (lo == 0) ? 1 : lo;
        }
        if (hi == 0) return -1;

        segs[n].rel_type = rel[0] ? rel : NULL;
        segs[n].min_hops = (size_t)lo;
        segs[n].max_hops = (size_t)hi;
        n++;

        const char *rb = strchr(star, ']');
        p = rb ? rb + 1 : star + 1;
    }
    if (n == 0) return -1;
    *n_segs = n;
    return 0;
}

#define CYPHER_MAX_SEGMENTS 16

int cypher_dist_query(const GV_GraphPartition *parts, size_t nparts,
                      GV_GraphPlacementFn place, void *place_ctx,
                      const char *query,
                      uint64_t *out_ids, size_t max_out, size_t max_nodes) {
    GV_CypherSegment segs[CYPHER_MAX_SEGMENTS];
    char reltbl[CYPHER_MAX_SEGMENTS][128];
    size_t n_segs = 0;
    uint64_t start;
    if (cypher_parse_segments(query, segs, reltbl, CYPHER_MAX_SEGMENTS,
                              &n_segs, &start) != 0)
        return -1;
    return cypher_dist_path(parts, nparts, place, place_ctx, start, segs, n_segs,
                            out_ids, max_out, max_nodes);
}

#endif /* _WIN32 */
