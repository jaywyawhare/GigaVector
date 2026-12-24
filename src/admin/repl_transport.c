/**
 * @file repl_transport.c
 * @brief TCP WAL replication transport for GigaVector.
 */

#include "admin/repl_transport.h"
#include "admin/tracing.h"
#include "core/log.h"
#include "admin/shard_rpc.h"
#include "core/memory.h"
#include "admin/replication.h"
#include "storage/database.h"
#include "storage/wal.h"
#include "core/utils.h"
#include "security/auth.h"
#include "security/crypto.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>

#ifndef _WIN32
#include <unistd.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <poll.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <netdb.h>
#include "core/net_io.h"
#endif

#define REPL_MAX_MSG_BYTES (16 * 1024 * 1024)
#define REPL_MAX_CONNECTIONS 32
#define REPL_MAX_PENDING_WAL 4096
#define REPL_MAX_HANDLER_THREADS (REPL_MAX_CONNECTIONS * 2)

#define REPL_NONCE_LEN 16
#define REPL_MAC_LEN 32
#define REPL_WAL_TRAILER 40
#define REPL_ACK_LEN 25
#define REPL_ACK_BATCH 64
#define REPL_ACK_OK 0
#define REPL_ACK_REJECT 1
#define REPL_ACK_STALE 2

typedef struct {
    _Atomic int refs;
    size_t len;
    uint8_t data[];
} SharedFrame;

typedef struct PendingWal {
    SharedFrame *frame;
    uint64_t entry;
    struct PendingWal *next;
} PendingWal;

typedef struct {
    int keyed;
    uint8_t key[REPL_MAC_LEN];
    GV_HmacSha256Key hk;
    uint8_t send_dir, recv_dir;
    uint64_t send_seq, recv_seq;
} ReplSession;

typedef struct {
    pthread_t thread;
    int fd;
    int in_use;
    int stop_owns;
} ReplHandlerSlot;

typedef struct {
    _Atomic int fd;
    char *node_id;
    int active;
    PendingWal *wal_head;
    PendingWal *wal_tail;
    size_t wal_pending;
    int resync;
    int pending_heartbeat_ready;
    int wake_rd, wake_wr;
} ReplConnection;

struct GV_ReplTransport {
    GV_ReplicationManager *mgr;
    char *secret;
    int allow_unauthenticated;
    int running;
    _Atomic int stop_requested;
    GV_ReplTransportHooks hooks;

#ifndef _WIN32
    int listen_fd;
    pthread_t accept_thread;
    int accept_thread_started;
    pthread_t follower_thread;
    int follower_thread_started;
    _Atomic int leader_fd;
    ReplConnection connections[REPL_MAX_CONNECTIONS];
    ReplHandlerSlot handler_threads[REPL_MAX_HANDLER_THREADS];
    pthread_mutex_t conn_mutex;
    pthread_mutex_t hooks_mutex;
#endif
};

static void write_u64_be(uint8_t *buf, uint64_t val) {
    gv_put_u32_be(buf, (uint32_t)(val >> 32));
    gv_put_u32_be(buf + 4, (uint32_t)(val & 0xFFFFFFFFu));
}

static uint64_t read_u64_be(const uint8_t *buf) {
    return ((uint64_t)gv_get_u32_be(buf) << 32) | gv_get_u32_be(buf + 4);
}

#ifndef _WIN32

/** @brief Write every byte of @p iov without raising SIGPIPE, retrying short writes; 0 or -1. */
static int repl_writev_all(int fd, struct iovec *iov, int cnt) {
    int is_sock = 1;
#ifndef MSG_NOSIGNAL
    gv_net_nosigpipe(fd);
#endif
    while (cnt > 0) {
        ssize_t n;
        if (is_sock) {
            struct msghdr mh;
            memset(&mh, 0, sizeof(mh));
            mh.msg_iov = iov;
            mh.msg_iovlen = (size_t)cnt;
#ifdef MSG_NOSIGNAL
            n = sendmsg(fd, &mh, MSG_NOSIGNAL);
#else
            n = sendmsg(fd, &mh, 0);
#endif
            if (n < 0 && errno == ENOTSOCK) { is_sock = 0; continue; }
        } else {
            n = writev(fd, iov, cnt);
        }
        if (n < 0) { if (errno == EINTR) continue; return -1; }
        if (n == 0) return -1;
        size_t left = (size_t)n;
        while (cnt > 0 && left >= iov->iov_len) { left -= iov->iov_len; iov++; cnt--; }
        if (cnt > 0) {
            iov->iov_base = (uint8_t *)iov->iov_base + left;
            iov->iov_len -= left;
        }
    }
    return 0;
}

/** @brief Send one frame: header, @p payload and, when @p mac is non-NULL, a trailing MAC. */
static int repl_send_frame(int fd, uint8_t msg_type, uint32_t request_id,
                           const uint8_t *payload, size_t payload_len, const uint8_t *mac) {
    size_t body = payload_len + (mac ? REPL_MAC_LEN : 0);
    if (body > REPL_MAX_MSG_BYTES - 5) return -1;
    uint8_t header[9];
    gv_put_u32_be(header, (uint32_t)(5 + body));
    header[4] = msg_type;
    gv_put_u32_be(header + 5, request_id);
    struct iovec iov[3];
    int n = 0;
    iov[n].iov_base = header; iov[n].iov_len = sizeof(header); n++;
    if (payload_len && payload) { iov[n].iov_base = (void *)payload; iov[n].iov_len = payload_len; n++; }
    if (mac) { iov[n].iov_base = (void *)mac; iov[n].iov_len = REPL_MAC_LEN; n++; }
    return repl_writev_all(fd, iov, n);
}

static int repl_send_message(int fd, uint8_t msg_type, uint32_t request_id,
                             const uint8_t *payload, size_t payload_len) {
    return repl_send_frame(fd, msg_type, request_id, payload, payload_len, NULL);
}

static int repl_recv_message(int fd, uint8_t *msg_type, uint32_t *request_id,
                             uint8_t **payload, size_t *payload_len) {
    uint8_t header[4];
    if (gv_net_read_all(fd, header, 4) != 0) return -1;
    uint32_t length = gv_get_u32_be(header);
    if (length < 5 || length > REPL_MAX_MSG_BYTES) return -1;

    uint8_t meta[5];
    if (gv_net_read_all(fd, meta, 5) != 0) return -1;
    *msg_type = meta[0];
    *request_id = gv_get_u32_be(meta + 1);
    size_t plen = length - 5;
    *payload_len = plen;
    if (plen == 0) {
        *payload = NULL;
        return 0;
    }
    *payload = (uint8_t *)gv_alloc(plen);
    if (!*payload) return -1;
    if (gv_net_read_all(fd, *payload, plen) != 0) {
        gv_free(*payload);
        *payload = NULL;
        return -1;
    }
    return 0;
}

static GV_ReplTransportHooks repl_transport_hooks_snapshot(GV_ReplTransport *transport) {
    GV_ReplTransportHooks hooks;
    memset(&hooks, 0, sizeof(hooks));
    if (!transport) return hooks;
    pthread_mutex_lock(&transport->hooks_mutex);
    hooks = transport->hooks;
    pthread_mutex_unlock(&transport->hooks_mutex);
    return hooks;
}

static void shared_frame_release(SharedFrame *f) {
    if (f && atomic_fetch_sub(&f->refs, 1) == 1) gv_free(f);
}

/** @brief Derive the cached HMAC key schedule from the session key and wipe the raw key. */
static void repl_session_key_ready(ReplSession *s) {
    auth_hmac_sha256_key(&s->hk, s->key, sizeof(s->key));
    memset(s->key, 0, sizeof(s->key));
    s->keyed = 1;
}

/** @brief MAC of one frame under the cached session key schedule, streamed without copying. */
static void repl_frame_mac(const ReplSession *s, uint8_t dir, uint64_t seq, uint8_t msg_type,
                           uint32_t request_id, const uint8_t *payload, size_t payload_len,
                           uint8_t *mac) {
    uint8_t hdr[14];
    hdr[0] = dir;
    write_u64_be(hdr + 1, seq);
    hdr[9] = msg_type;
    gv_put_u32_be(hdr + 10, request_id);
    GV_Sha256Ctx work;
    auth_hmac_sha256_begin(&s->hk, &work);
    auth_sha256_update(&work, hdr, sizeof(hdr));
    if (payload_len) auth_sha256_update(&work, payload, payload_len);
    auth_hmac_sha256_end(&s->hk, &work, mac);
}

static int repl_transport_send(GV_ReplTransport *transport, ReplSession *sess, int fd,
                               uint8_t msg_type, uint32_t request_id,
                               const uint8_t *payload, size_t payload_len) {
    GV_ReplTransportHooks hooks = repl_transport_hooks_snapshot(transport);
    if (hooks.filter_outbound) {
        if (hooks.filter_outbound(hooks.ctx, msg_type, payload, payload_len) != 0) {
            return 0;
        }
    }
    if (!sess || !sess->keyed)
        return repl_send_message(fd, msg_type, request_id, payload, payload_len);
    uint8_t mac[REPL_MAC_LEN];
    repl_frame_mac(sess, sess->send_dir, sess->send_seq, msg_type, request_id,
                   payload, payload_len, mac);
    int rc = repl_send_frame(fd, msg_type, request_id, payload, payload_len, mac);
    if (rc == 0) sess->send_seq++;
    return rc;
}

static int repl_transport_recv(GV_ReplTransport *transport, ReplSession *sess, int fd,
                               uint8_t *msg_type, uint32_t *request_id,
                               uint8_t **payload, size_t *payload_len) {
    if (repl_recv_message(fd, msg_type, request_id, payload, payload_len) != 0) {
        return -1;
    }
    if (sess && sess->keyed) {
        uint8_t want[REPL_MAC_LEN] = {0};
        size_t body = *payload_len >= REPL_MAC_LEN ? *payload_len - REPL_MAC_LEN : 0;
        if (*payload_len >= REPL_MAC_LEN)
            repl_frame_mac(sess, sess->recv_dir, sess->recv_seq, *msg_type, *request_id,
                           *payload, body, want);
        if (*payload_len < REPL_MAC_LEN ||
            crypto_constant_time_compare(want, *payload + body, REPL_MAC_LEN) != 0) {
            gv_free(*payload);
            *payload = NULL;
            *payload_len = 0;
            return -1;
        }
        sess->recv_seq++;
        *payload_len = body;
    }
    GV_ReplTransportHooks hooks = repl_transport_hooks_snapshot(transport);
    if (hooks.filter_inbound && *payload_len > 0) {
        if (hooks.filter_inbound(hooks.ctx, *msg_type, *payload, *payload_len) != 0) {
            gv_free(*payload);
            *payload = NULL;
            *payload_len = 0;
            return -1;
        }
    }
    return 0;
}

/** @brief HMAC(secret, label | a | b | c) for handshake proofs and the session key. */
static int repl_auth_mac(const char *secret, const char *label, const uint8_t *a, const uint8_t *b,
                         const char *nid, uint8_t *out) {
    size_t ll = strlen(label), nl = nid ? strlen(nid) : 0;
    uint8_t *buf = (uint8_t *)gv_alloc(ll + 2 * REPL_NONCE_LEN + nl);
    if (!buf) return -1;
    memcpy(buf, label, ll);
    memcpy(buf + ll, a, REPL_NONCE_LEN);
    memcpy(buf + ll + REPL_NONCE_LEN, b, REPL_NONCE_LEN);
    if (nl) memcpy(buf + ll + 2 * REPL_NONCE_LEN, nid, nl);
    int rc = crypto_hmac_sha256((const unsigned char *)secret, strlen(secret), buf,
                                ll + 2 * REPL_NONCE_LEN + nl, out);
    gv_free(buf);
    return rc;
}

/** @brief Build the WAL frame for entry @p idx; NULL on failure, with @p gone set when a checkpoint dropped the entry. */
static SharedFrame *repl_build_wal_frame(GV_ReplicationManager *mgr, const char *path, uint64_t idx, int *gone) {
    uint8_t type = 0;
    uint8_t *record = NULL;
    size_t record_len = 0;
    int rc = replication_read_entry(mgr, path, idx, &type, &record, &record_len);
    if (gone) *gone = rc > 0;
    if (rc != 0) {
        gv_free(record);
        return NULL;
    }
    size_t len = 12 + record_len + REPL_WAL_TRAILER;
    SharedFrame *f = (SharedFrame *)gv_alloc(sizeof(SharedFrame) + len);
    if (!f) { gv_free(record); return NULL; }
    atomic_init(&f->refs, 1);
    f->len = len;
    uint8_t *p = f->data;
    write_u64_be(p, idx);
    gv_put_u32_be(p + 8, (uint32_t)record_len);
    memcpy(p + 12, record, record_len);
    gv_free(record);
    uint64_t commit = 0, term = 0;
    replication_leader_state(mgr, NULL, &commit, &term);
    p += 12 + record_len;
    write_u64_be(p, replication_entry_term(mgr, idx));
    write_u64_be(p + 8, idx);
    write_u64_be(p + 16, idx > 0 ? replication_entry_term(mgr, idx - 1) : 0);
    write_u64_be(p + 24, term);
    write_u64_be(p + 32, commit);
    return f;
}

static int repl_send_heartbeat(GV_ReplTransport *transport, ReplSession *sess, int fd,
                               uint64_t next_entry) {
    uint8_t hb[24];
    uint64_t wal = 0, commit = 0, term = 0;
    replication_leader_state(transport->mgr, &wal, &commit, &term);
    write_u64_be(hb, wal);
    write_u64_be(hb + 8, commit);
    write_u64_be(hb + 16, term);
    return repl_transport_send(transport, sess, fd, REPL_MSG_HEARTBEAT, (uint32_t)(next_entry + 1),
                               hb, sizeof(hb));
}

static uint64_t repl_mono_ms(void) {
    return trace_get_time_us() / 1000u;
}

static void repl_wake(ReplConnection *conn) {
    if (conn->wake_wr >= 0) {
        uint8_t b = 1;
        ssize_t w = write(conn->wake_wr, &b, 1);
        (void)w;
    }
}

/** @brief Split a "host:port" address, rejecting port 0. */
static int parse_host_port(const char *address, char *host, size_t host_cap, uint16_t *port) {
    if (shard_rpc_split_addr(address, host, host_cap, port) != 0) return -1;
    return *port > 0 ? 0 : -1;
}

#define REPL_CONNECT_TIMEOUT_MS 3000
#define REPL_IO_TIMEOUT_MS 10000

static void repl_tune_socket(int fd) {
    if (fd < 0) return;
    int flag = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));
    struct timeval tv = {.tv_sec = REPL_IO_TIMEOUT_MS / 1000, .tv_usec = 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

static void repl_clear_connection_pending(ReplConnection *conn) {
    if (!conn) return;
    PendingWal *p = conn->wal_head;
    while (p) { PendingWal *n = p->next; shared_frame_release(p->frame); gv_free(p); p = n; }
    conn->wal_head = NULL;
    conn->wal_tail = NULL;
    conn->wal_pending = 0;
    conn->resync = 0;
    conn->pending_heartbeat_ready = 0;
}

static int repl_send_catchup(GV_ReplTransport *transport, ReplSession *sess, int fd,
                             GV_Database *db, uint64_t *next_entry);

/** @brief Send this connection's queued frames in entry order, filling gaps from the WAL; -1 on failure. */
static int repl_flush_connection_pending(GV_ReplTransport *transport, ReplSession *sess,
                                         ReplConnection *conn, GV_Database *db,
                                         uint64_t *next_entry, int force_resync, int force_hb) {
    pthread_mutex_lock(&transport->conn_mutex);
    if (!conn->active || conn->fd < 0) { pthread_mutex_unlock(&transport->conn_mutex); return -1; }
    int fd = conn->fd;
    PendingWal *head = conn->wal_head;
    conn->wal_head = NULL;
    conn->wal_tail = NULL;
    conn->wal_pending = 0;
    int resync = conn->resync || force_resync;
    conn->resync = 0;
    int hb_ready = conn->pending_heartbeat_ready || force_hb;
    conn->pending_heartbeat_ready = 0;
    pthread_mutex_unlock(&transport->conn_mutex);

    int rc = resync ? repl_send_catchup(transport, sess, fd, db, next_entry) : 0;
    while (head) {
        PendingWal *p = head;
        head = p->next;
        if (rc == 0 && p->entry > *next_entry) rc = repl_send_catchup(transport, sess, fd, db, next_entry);
        if (rc == 0 && p->entry == *next_entry) {
            rc = repl_transport_send(transport, sess, fd, REPL_MSG_WAL, (uint32_t)(p->entry + 1),
                                     p->frame->data, p->frame->len);
            if (rc == 0) (*next_entry)++;
        }
        shared_frame_release(p->frame);
        gv_free(p);
    }
    if (rc == 0 && hb_ready) rc = repl_send_heartbeat(transport, sess, fd, *next_entry);
    return rc;
}

/** @brief Tell a follower that the entries it needs are gone and it has to start over from a copy of this database. */
static int repl_send_reseed(GV_ReplTransport *transport, ReplSession *sess, int fd, uint64_t first) {
    uint8_t p[8];
    write_u64_be(p, first);
    GV_LOG_ERROR("replication: a follower needs entries older than %llu that a checkpoint dropped; reseed it",
                 (unsigned long long)first);
    return repl_transport_send(transport, sess, fd, REPL_MSG_RESEED, 0, p, sizeof(p));
}

/** @brief Stream WAL entries from *next_entry to the end, advancing *next_entry. */
static int repl_send_catchup(GV_ReplTransport *transport, ReplSession *sess, int fd,
                             GV_Database *db, uint64_t *next_entry) {
    const char *path = db_wal_path(db);
    if (!path) return 0;

    uint64_t first = 0, total = 0;
    replication_log_span(transport->mgr, path, &first, &total);
    for (uint64_t i = *next_entry; i < total; i++) {
        int gone = 0;
        SharedFrame *f = repl_build_wal_frame(transport->mgr, path, i, &gone);
        if (!f) {
            if (gone) (void)repl_send_reseed(transport, sess, fd, first);
            return -1;
        }
        int rc = repl_transport_send(transport, sess, fd, REPL_MSG_WAL, (uint32_t)(i + 1),
                                     f->data, f->len);
        shared_frame_release(f);
        if (rc != 0) return -1;
        *next_entry = i + 1;
    }
    return 0;
}

static void repl_release_fd(GV_ReplTransport *transport, int tslot, int fd) {
    if (fd < 0) return;
    if (tslot >= 0) {
        pthread_mutex_lock(&transport->conn_mutex);
        transport->handler_threads[tslot].fd = -1;
        pthread_mutex_unlock(&transport->conn_mutex);
    }
    shutdown(fd, SHUT_RDWR);
    close(fd);
}

static void repl_handle_client(GV_ReplTransport *transport, int fd, int tslot) {
    GV_ReplicationManager *mgr = transport->mgr;
    GV_Database *db = replication_get_db(mgr);
    repl_tune_socket(fd);
    char node_id[256] = {0};
    uint8_t msg_type = 0;
    uint32_t req_id = 0;
    uint8_t *payload = NULL;
    size_t payload_len = 0;
    ReplSession sess;
    memset(&sess, 0, sizeof(sess));
    sess.send_dir = 'L';
    sess.recv_dir = 'F';

    if (repl_recv_message(fd, &msg_type, &req_id, &payload, &payload_len) != 0 ||
        msg_type != REPL_MSG_HELLO || payload_len < 4) {
        gv_free(payload);
        repl_release_fd(transport, tslot, fd);
        return;
    }
    uint32_t nid_len = gv_get_u32_be(payload);
    if (nid_len >= sizeof(node_id) || payload_len != 4 + (size_t)nid_len + REPL_NONCE_LEN + 1) {
        gv_free(payload);
        repl_release_fd(transport, tslot, fd);
        return;
    }
    memcpy(node_id, payload + 4, nid_len);
    node_id[nid_len] = '\0';
    uint8_t cnonce[REPL_NONCE_LEN], snonce[REPL_NONCE_LEN];
    memcpy(cnonce, payload + 4 + nid_len, REPL_NONCE_LEN);
    gv_free(payload);
    payload = NULL;

    const char *secret = transport->secret;
    uint8_t chal[REPL_NONCE_LEN + 1];
    if (gv_secure_random_bytes(snonce, sizeof(snonce)) != 0) {
        repl_release_fd(transport, tslot, fd);
        return;
    }
    memcpy(chal, snonce, REPL_NONCE_LEN);
    chal[REPL_NONCE_LEN] = secret ? 1 : 0;
    if (repl_send_message(fd, REPL_MSG_CHALLENGE, req_id, chal, sizeof(chal)) != 0 ||
        repl_recv_message(fd, &msg_type, &req_id, &payload, &payload_len) != 0 ||
        msg_type != REPL_MSG_AUTH) {
        gv_free(payload);
        repl_release_fd(transport, tslot, fd);
        return;
    }
    uint8_t proof[REPL_MAC_LEN] = {0};
    if (secret) {
        uint8_t want[REPL_MAC_LEN];
        int ok = payload_len == REPL_MAC_LEN &&
                 repl_auth_mac(secret, "gv-repl-client", snonce, cnonce, node_id, want) == 0 &&
                 crypto_constant_time_compare(want, payload, REPL_MAC_LEN) == 0 &&
                 repl_auth_mac(secret, "gv-repl-server", cnonce, snonce, node_id, proof) == 0 &&
                 repl_auth_mac(secret, "gv-repl-session", cnonce, snonce, NULL, sess.key) == 0;
        if (!ok) {
            gv_free(payload);
            repl_release_fd(transport, tslot, fd);
            return;
        }
    }
    gv_free(payload);
    payload = NULL;
    if (repl_send_message(fd, REPL_MSG_AUTH_OK, req_id, secret ? proof : NULL,
                          secret ? REPL_MAC_LEN : 0) != 0) {
        repl_release_fd(transport, tslot, fd);
        return;
    }
    if (secret) repl_session_key_ready(&sess);

    uint64_t catchup_from = 0;
    replication_replica_handshake(mgr, node_id, &catchup_from);

    if (repl_transport_recv(transport, &sess, fd, &msg_type, &req_id, &payload, &payload_len) == 0 &&
        msg_type == REPL_MSG_CATCHUP && payload_len >= 8) {
        catchup_from = read_u64_be(payload);
        uint64_t prev_term = payload_len >= 16 ? read_u64_be(payload + 8) : 0;
        if (!replication_catchup_consistent(mgr, catchup_from, prev_term)) {
            GV_LOG_ERROR("replication: follower %s holds entries this leader never wrote; reseed it",
                         node_id);
            (void)repl_send_reseed(transport, &sess, fd, catchup_from);
            gv_free(payload);
            repl_release_fd(transport, tslot, fd);
            return;
        }
    } else if (sess.keyed) {
        gv_free(payload);
        repl_release_fd(transport, tslot, fd);
        return;
    }
    gv_free(payload);
    payload = NULL;

    int wake[2] = {-1, -1};
    if (pipe(wake) == 0) {
        fcntl(wake[0], F_SETFL, fcntl(wake[0], F_GETFL) | O_NONBLOCK);
        fcntl(wake[1], F_SETFL, fcntl(wake[1], F_GETFL) | O_NONBLOCK);
    } else {
        wake[0] = wake[1] = -1;
    }

    int slot = -1;
    pthread_mutex_lock(&transport->conn_mutex);
    for (int i = 0; i < REPL_MAX_CONNECTIONS; i++) {
        if (!transport->connections[i].active) {
            slot = i;
            break;
        }
    }
    if (slot >= 0) {
        transport->connections[slot].fd = fd;
        transport->connections[slot].node_id = gv_dup_cstr(node_id);
        transport->connections[slot].active = 1;
        repl_clear_connection_pending(&transport->connections[slot]);
        transport->connections[slot].resync = 1;
        transport->connections[slot].wake_rd = wake[0];
        transport->connections[slot].wake_wr = wake[1];
    }
    pthread_mutex_unlock(&transport->conn_mutex);

    if (slot < 0) {
        if (wake[0] >= 0) { close(wake[0]); close(wake[1]); }
        repl_release_fd(transport, tslot, fd);
        return;
    }

    const GV_ReplicationConfig *cfg = replication_get_config(mgr);
    uint32_t hb_ms = cfg && cfg->heartbeat_interval_ms ? cfg->heartbeat_interval_ms : 500;
    if (hb_ms < 10) hb_ms = 10;
    if (hb_ms > 1000) hb_ms = 1000;
    uint64_t last_hb = 0;
    int force_resync = 0;

    while (!atomic_load(&transport->stop_requested)) {
        uint64_t now = repl_mono_ms();
        int force_hb = now - last_hb >= hb_ms;
        if (force_hb) last_hb = now;
        if (repl_flush_connection_pending(transport, &sess, &transport->connections[slot],
                                          db, &catchup_from, force_resync, force_hb) != 0)
            break;
        force_resync = 0;

        struct pollfd pfd[2] = {{.fd = fd, .events = POLLIN}, {.fd = wake[0], .events = POLLIN}};
        int prc = poll(pfd, wake[0] >= 0 ? 2 : 1, wake[0] >= 0 ? (int)hb_ms : 20);
        if (prc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (wake[0] >= 0 && (pfd[1].revents & POLLIN)) {
            uint8_t drain[64];
            while (read(wake[0], drain, sizeof(drain)) > 0) {}
        }
        if (!(pfd[0].revents & (POLLIN | POLLHUP | POLLERR))) continue;

        if (repl_transport_recv(transport, &sess, fd, &msg_type, &req_id, &payload, &payload_len) != 0) break;
        if (msg_type == REPL_MSG_ACK && payload_len >= 8) {
            uint64_t last = read_u64_be(payload);
            uint8_t status = payload_len >= REPL_ACK_LEN ? payload[8] : REPL_ACK_OK;
            uint64_t next = payload_len >= REPL_ACK_LEN ? read_u64_be(payload + 9) : last + 1;
            uint64_t fterm = payload_len >= REPL_ACK_LEN ? read_u64_be(payload + 17) : 0;
            if (fterm) replication_leader_observe_term(mgr, fterm);
            if (status == REPL_ACK_OK) {
                replication_replica_ack(mgr, node_id, last);
            } else if (status == REPL_ACK_REJECT) {
                if (next > 0) replication_replica_ack(mgr, node_id, next - 1);
                catchup_from = next;
                force_resync = 1;
            }
        }
        gv_free(payload);
        payload = NULL;
    }

    int own_fd = -1;
    pthread_mutex_lock(&transport->conn_mutex);
    if (slot >= 0 && slot < REPL_MAX_CONNECTIONS) {
        repl_clear_connection_pending(&transport->connections[slot]);
        own_fd = atomic_exchange(&transport->connections[slot].fd, -1);
        transport->connections[slot].active = 0;
        transport->connections[slot].wake_rd = -1;
        transport->connections[slot].wake_wr = -1;
        gv_free(transport->connections[slot].node_id);
        transport->connections[slot].node_id = NULL;
    }
    if (tslot >= 0) {
        transport->handler_threads[tslot].fd = -1;
    }
    pthread_mutex_unlock(&transport->conn_mutex);
    if (wake[0] >= 0) { close(wake[0]); close(wake[1]); }
    if (own_fd >= 0) {
        shutdown(own_fd, SHUT_RDWR);
        close(own_fd);
    }
}

typedef struct {
    GV_ReplTransport *transport;
    int fd;
    int tslot;
} ReplClientArg;

static void *repl_client_handler_thread(void *arg) {
    ReplClientArg *client = (ReplClientArg *)arg;
    GV_ReplTransport *transport = client->transport;
    int tslot = client->tslot;
    if (tslot < 0) {
        pthread_detach(pthread_self());
    }
    repl_handle_client(transport, client->fd, tslot);
    if (tslot >= 0) {
        int self_detach = 0;
        pthread_mutex_lock(&transport->conn_mutex);
        if (!transport->handler_threads[tslot].stop_owns) {
            transport->handler_threads[tslot].in_use = 0;
            self_detach = 1;
        }
        pthread_mutex_unlock(&transport->conn_mutex);
        if (self_detach) {
            pthread_detach(pthread_self());
        }
    }
    gv_free(client);
    return NULL;
}

static void *repl_accept_thread_func(void *arg) {
    GV_ReplTransport *transport = (GV_ReplTransport *)arg;
    while (!atomic_load(&transport->stop_requested)) {
        struct sockaddr_in client_addr;
        socklen_t client_len = sizeof(client_addr);
        int client_fd = gv_net_accept_wait(transport->listen_fd, 100, (struct sockaddr *)&client_addr,
                                           &client_len);
        if (client_fd < 0) {
            if (errno != EAGAIN && errno != EINTR) usleep(100000);
            continue;
        }
        ReplClientArg *client = (ReplClientArg *)gv_alloc(sizeof(*client));
        if (!client) {
            close(client_fd);
            continue;
        }
        client->transport = transport;
        client->fd = client_fd;

        pthread_mutex_lock(&transport->conn_mutex);
        int tslot = -1;
        for (int i = 0; i < REPL_MAX_HANDLER_THREADS; i++) {
            if (!transport->handler_threads[i].in_use) {
                tslot = i;
                break;
            }
        }
        if (tslot >= 0) {
            transport->handler_threads[tslot].in_use = 1;
            transport->handler_threads[tslot].stop_owns = 0;
            transport->handler_threads[tslot].fd = client_fd;
        }
        client->tslot = tslot;
        pthread_t tid;
        int rc = pthread_create(&tid, NULL, repl_client_handler_thread, client);
        if (rc == 0) {
            if (tslot >= 0) transport->handler_threads[tslot].thread = tid;
        } else if (tslot >= 0) {
            transport->handler_threads[tslot].in_use = 0;
        }
        pthread_mutex_unlock(&transport->conn_mutex);
        if (rc != 0) {
            gv_free(client);
            close(client_fd);
            continue;
        }
    }
    return NULL;
}

static void *repl_follower_thread_func(void *arg) {
    GV_ReplTransport *transport = (GV_ReplTransport *)arg;
    GV_ReplicationManager *mgr = transport->mgr;
    const GV_ReplicationConfig *cfg = replication_get_config(mgr);
    if (!mgr || !cfg || !cfg->leader_address) return NULL;

    char host[256];
    uint16_t port = 0;
    if (parse_host_port(cfg->leader_address, host, sizeof(host), &port) != 0) {
        return NULL;
    }

    while (!atomic_load(&transport->stop_requested)) {
        int fd = gv_net_connect(host, port, REPL_CONNECT_TIMEOUT_MS, REPL_IO_TIMEOUT_MS);
        if (fd < 0) {
            usleep(500000);
            continue;
        }
        pthread_mutex_lock(&transport->conn_mutex);
        if (atomic_load(&transport->stop_requested)) {
            pthread_mutex_unlock(&transport->conn_mutex);
            close(fd);
            break;
        }
        transport->leader_fd = fd;
        pthread_mutex_unlock(&transport->conn_mutex);

        const char *node_id = replication_get_node_id(mgr);
        if (!node_id) node_id = "follower";
        size_t nid_len = strlen(node_id);
        if (nid_len >= 256) nid_len = 255;
        const char *secret = transport->secret;
        ReplSession sess;
        memset(&sess, 0, sizeof(sess));
        sess.send_dir = 'F';
        sess.recv_dir = 'L';
        uint8_t cnonce[REPL_NONCE_LEN], snonce[REPL_NONCE_LEN];
        uint8_t hello[4 + 255 + REPL_NONCE_LEN + 1];
        char nid[256];
        memcpy(nid, node_id, nid_len);
        nid[nid_len] = '\0';
        uint8_t *payload = NULL;
        size_t payload_len = 0;
        uint8_t msg_type = 0;
        uint32_t req_id = 0;
        int ok = gv_secure_random_bytes(cnonce, sizeof(cnonce)) == 0;
        if (ok) {
            gv_put_u32_be(hello, (uint32_t)nid_len);
            memcpy(hello + 4, nid, nid_len);
            memcpy(hello + 4 + nid_len, cnonce, REPL_NONCE_LEN);
            hello[4 + nid_len + REPL_NONCE_LEN] = secret ? 1 : 0;
            ok = repl_send_message(fd, REPL_MSG_HELLO, 1, hello, 4 + nid_len + REPL_NONCE_LEN + 1) == 0 &&
                 repl_recv_message(fd, &msg_type, &req_id, &payload, &payload_len) == 0 &&
                 msg_type == REPL_MSG_CHALLENGE && payload_len == REPL_NONCE_LEN + 1 &&
                 payload[REPL_NONCE_LEN] == (secret ? 1 : 0);
        }
        if (ok) {
            memcpy(snonce, payload, REPL_NONCE_LEN);
            uint8_t proof[REPL_MAC_LEN] = {0};
            if (secret)
                ok = repl_auth_mac(secret, "gv-repl-client", snonce, cnonce, nid, proof) == 0;
            ok = ok && repl_send_message(fd, REPL_MSG_AUTH, 2, secret ? proof : NULL,
                                         secret ? REPL_MAC_LEN : 0) == 0;
        }
        gv_free(payload);
        payload = NULL;
        if (ok) {
            ok = repl_recv_message(fd, &msg_type, &req_id, &payload, &payload_len) == 0 &&
                 msg_type == REPL_MSG_AUTH_OK;
            if (ok && secret) {
                uint8_t want[REPL_MAC_LEN];
                ok = payload_len == REPL_MAC_LEN &&
                     repl_auth_mac(secret, "gv-repl-server", cnonce, snonce, nid, want) == 0 &&
                     crypto_constant_time_compare(want, payload, REPL_MAC_LEN) == 0 &&
                     repl_auth_mac(secret, "gv-repl-session", cnonce, snonce, NULL, sess.key) == 0;
                if (ok) repl_session_key_ready(&sess);
            }
        }
        gv_free(payload);
        payload = NULL;

        uint64_t catchup_from = 0;
        replication_get_positions(mgr, &catchup_from, NULL);
        uint8_t catchup_payload[16];
        write_u64_be(catchup_payload, catchup_from);
        write_u64_be(catchup_payload + 8,
                     catchup_from > 0 ? replication_entry_term(mgr, catchup_from - 1) : 0);
        if (ok)
            ok = repl_transport_send(transport, &sess, fd, REPL_MSG_CATCHUP, 3, catchup_payload,
                                     sizeof(catchup_payload)) == 0;

        uint64_t pending_ack = UINT64_MAX;
        uint64_t next_expected = catchup_from;
        unsigned unacked = 0;
        while (ok && !atomic_load(&transport->stop_requested)) {
            if (repl_transport_recv(transport, &sess, fd, &msg_type, &req_id, &payload, &payload_len) != 0)
                break;

            uint8_t status = REPL_ACK_OK;
            int send_now = 0;
            if (msg_type == REPL_MSG_WAL && payload_len >= 12) {
                uint64_t entry_index = read_u64_be(payload);
                uint32_t record_len = gv_get_u32_be(payload + 8);
                if (record_len > payload_len - 12) { gv_free(payload); break; }
                const uint8_t *rec = payload + 12;
                int rc;
                if (payload_len - 12 - record_len >= REPL_WAL_TRAILER) {
                    const uint8_t *t = rec + record_len;
                    GV_ReplFrameMeta meta = {
                        .index = entry_index,
                        .term = read_u64_be(t),
                        .prev_index = read_u64_be(t + 8),
                        .prev_term = read_u64_be(t + 16),
                        .leader_term = read_u64_be(t + 24),
                        .leader_commit = read_u64_be(t + 32),
                    };
                    rc = replication_follower_receive(mgr, &meta, rec, record_len, &next_expected);
                } else {
                    rc = replication_follower_apply_entry(mgr, entry_index, rec, record_len);
                    if (rc >= 0) next_expected = entry_index + 1;
                }
                if (rc == -2) { status = REPL_ACK_STALE; send_now = 1; }
                else if (rc < 0) { status = REPL_ACK_REJECT; send_now = 1; }
                else if (next_expected > 0) { pending_ack = next_expected - 1; unacked++; }
            } else if (msg_type == REPL_MSG_RESEED && payload_len >= 8) {
                replication_follower_mark_reseed(mgr, read_u64_be(payload));
                gv_free(payload);
                payload = NULL;
                break;
            } else if (msg_type == REPL_MSG_HEARTBEAT) {
                replication_note_leader_heartbeat(mgr);
                if (payload_len >= 24 &&
                    replication_follower_heartbeat(mgr, read_u64_be(payload + 16),
                                                   read_u64_be(payload + 8)) == -2) {
                    status = REPL_ACK_STALE;
                    send_now = 1;
                }
            }
            gv_free(payload);
            payload = NULL;

            if (!send_now && pending_ack != UINT64_MAX) {
                struct pollfd pfd = {.fd = fd, .events = POLLIN};
                send_now = unacked >= REPL_ACK_BATCH || poll(&pfd, 1, 0) <= 0;
            }
            if (send_now) {
                uint8_t ack[REPL_ACK_LEN];
                write_u64_be(ack, pending_ack != UINT64_MAX ? pending_ack
                                  : (next_expected ? next_expected - 1 : 0));
                ack[8] = status;
                write_u64_be(ack + 9, next_expected);
                write_u64_be(ack + 17, replication_follower_term(mgr));
                if (repl_transport_send(transport, &sess, fd, REPL_MSG_ACK, req_id, ack, sizeof(ack)) != 0)
                    break;
                pending_ack = UINT64_MAX;
                unacked = 0;
            }
        }

        int own_fd = atomic_exchange(&transport->leader_fd, -1);
        if (own_fd >= 0) {
            close(own_fd);
        }
        usleep(500000);
    }
    return NULL;
}

static int repl_start_leader_listener(GV_ReplTransport *transport) {
    const GV_ReplicationConfig *cfg = replication_get_config(transport->mgr);
    if (!cfg || !cfg->listen_address) return 0;

    char host[256];
    uint16_t port = 0;
    if (parse_host_port(cfg->listen_address, host, sizeof(host), &port) != 0) {
        return -1;
    }

    transport->listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (transport->listen_fd < 0) return -1;
    __atomic_store_n(&replication_get_db(transport->mgr)->log_keep, 1, __ATOMIC_RELAXED);

    int opt = 1;
    setsockopt(transport->listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (strcmp(host, "0.0.0.0") == 0) {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else {
        inet_pton(AF_INET, host, &addr.sin_addr);
    }

    if (bind(transport->listen_fd, (struct sockaddr *)&addr, sizeof(addr)) < 0 ||
        listen(transport->listen_fd, 16) < 0) {
        close(transport->listen_fd);
        transport->listen_fd = -1;
        return -1;
    }

    if (pthread_create(&transport->accept_thread, NULL, repl_accept_thread_func, transport) != 0) {
        close(transport->listen_fd);
        transport->listen_fd = -1;
        return -1;
    }
    transport->accept_thread_started = 1;
    return 0;
}

#endif /* !_WIN32 */

GV_ReplTransport *repl_transport_create(GV_ReplicationManager *mgr) {
    GV_ReplTransport *t = (GV_ReplTransport *)gv_calloc(1, sizeof(*t));
    if (!t) return NULL;
    t->mgr = mgr;
#ifndef _WIN32
    t->listen_fd = -1;
    t->leader_fd = -1;
    pthread_mutex_init(&t->conn_mutex, NULL);
    pthread_mutex_init(&t->hooks_mutex, NULL);
    for (int i = 0; i < REPL_MAX_CONNECTIONS; i++) {
        t->connections[i].fd = -1;
        t->connections[i].wake_rd = -1;
        t->connections[i].wake_wr = -1;
    }
    for (int i = 0; i < REPL_MAX_HANDLER_THREADS; i++) {
        t->handler_threads[i].fd = -1;
    }
#endif
    return t;
}

/** @brief Replace the stored secret with a copy of @p secret (NULL or empty clears it). */
static int repl_store_secret(GV_ReplTransport *transport, const char *secret) {
    if (transport->secret) {
        memset(transport->secret, 0, strlen(transport->secret));
        gv_free(transport->secret);
        transport->secret = NULL;
    }
    if (!secret || !secret[0]) return 0;
    transport->secret = gv_dup_cstr(secret);
    return transport->secret ? 0 : -1;
}

int repl_transport_set_auth(GV_ReplTransport *transport, const char *secret,
                            int allow_unauthenticated) {
    if (!transport || transport->running) return -1;
    if (repl_store_secret(transport, secret) != 0) return -1;
    transport->allow_unauthenticated = allow_unauthenticated ? 1 : 0;
    return 0;
}

void repl_transport_destroy(GV_ReplTransport *transport) {
    if (!transport) return;
    repl_transport_stop(transport);
    repl_store_secret(transport, NULL);
#ifndef _WIN32
    pthread_mutex_destroy(&transport->conn_mutex);
    pthread_mutex_destroy(&transport->hooks_mutex);
#endif
    gv_free(transport);
}

int repl_transport_start(GV_ReplTransport *transport) {
    if (!transport || !transport->mgr || transport->running) return -1;

#ifndef _WIN32
    GV_ReplicationManager *mgr = transport->mgr;
    const GV_ReplicationConfig *cfg = replication_get_config(mgr);
    if (!transport->secret && repl_store_secret(transport, getenv("GV_REPL_SECRET")) != 0)
        return -1;
    if (cfg && (cfg->listen_address || cfg->leader_address) && !transport->secret &&
        !transport->allow_unauthenticated) {
        fprintf(stderr, "[GV_Repl] refusing to start the TCP transport: no replication secret "
                        "(GV_REPL_SECRET or allow_unauthenticated)\n");
        return -1;
    }
#endif
    atomic_store(&transport->stop_requested, 0);
    transport->running = 1;

#ifndef _WIN32
    GV_ReplicationRole role = replication_get_role_for_transport(mgr);
    if (role == GV_REPL_LEADER || (cfg && cfg->leader_address == NULL)) {
        if (repl_start_leader_listener(transport) != 0) {
            fprintf(stderr, "[GV_Repl] leader listener unavailable (continuing in-process)\n");
        }
    }
    if (cfg && cfg->leader_address != NULL) {
        if (pthread_create(&transport->follower_thread, NULL, repl_follower_thread_func, transport) != 0) {
            transport->running = 0;
            return -1;
        }
        transport->follower_thread_started = 1;
    }
#endif
    return 0;
}

int repl_transport_stop(GV_ReplTransport *transport) {
    if (!transport || !transport->running) return 0;
    atomic_store(&transport->stop_requested, 1);

#ifndef _WIN32
    if (transport->listen_fd >= 0) {
        shutdown(transport->listen_fd, SHUT_RDWR);
    }
    int join_slots[REPL_MAX_HANDLER_THREADS];
    int join_count = 0;
    pthread_mutex_lock(&transport->conn_mutex);
    for (int i = 0; i < REPL_MAX_HANDLER_THREADS; i++) {
        if (transport->handler_threads[i].in_use) {
            int fd = transport->handler_threads[i].fd;
            if (fd >= 0) shutdown(fd, SHUT_RDWR);
            transport->handler_threads[i].stop_owns = 1;
            join_slots[join_count++] = i;
        }
    }
    pthread_mutex_unlock(&transport->conn_mutex);
    if (transport->accept_thread_started) {
        pthread_join(transport->accept_thread, NULL);
        transport->accept_thread_started = 0;
    }
    if (transport->listen_fd >= 0) {
        close(transport->listen_fd);
        transport->listen_fd = -1;
    }
    for (int i = 0; i < join_count; i++) {
        pthread_join(transport->handler_threads[join_slots[i]].thread, NULL);
    }
    if (join_count > 0) {
        pthread_mutex_lock(&transport->conn_mutex);
        for (int i = 0; i < join_count; i++) {
            transport->handler_threads[join_slots[i]].in_use = 0;
            transport->handler_threads[join_slots[i]].stop_owns = 0;
        }
        pthread_mutex_unlock(&transport->conn_mutex);
    }
    if (transport->follower_thread_started) {
        pthread_mutex_lock(&transport->conn_mutex);
        int lf = atomic_load(&transport->leader_fd);
        if (lf >= 0) shutdown(lf, SHUT_RDWR);
        pthread_mutex_unlock(&transport->conn_mutex);
        pthread_join(transport->follower_thread, NULL);
        transport->follower_thread_started = 0;
        int own = atomic_exchange(&transport->leader_fd, -1);
        if (own >= 0) close(own);
    }
#endif

    transport->running = 0;
    return 0;
}

void repl_transport_set_hooks(GV_ReplTransport *transport, const GV_ReplTransportHooks *hooks) {
    if (!transport) return;
#ifndef _WIN32
    pthread_mutex_lock(&transport->hooks_mutex);
#endif
    if (hooks) {
        transport->hooks = *hooks;
    } else {
        memset(&transport->hooks, 0, sizeof(transport->hooks));
    }
#ifndef _WIN32
    pthread_mutex_unlock(&transport->hooks_mutex);
#endif
}

void repl_transport_clear_hooks(GV_ReplTransport *transport) {
    repl_transport_set_hooks(transport, NULL);
}

int repl_parse_frame_buffer(const uint8_t *data, size_t len, size_t max_bytes,
                            uint8_t *msg_type, uint32_t *request_id,
                            uint8_t **payload, size_t *payload_len) {
    if (!data || !msg_type || !request_id || !payload || !payload_len) return -1;
    *payload = NULL;
    *payload_len = 0;
    if (len < 9) return -1;

    uint32_t length = gv_get_u32_be(data);
    if (length < 5 || length > max_bytes) return -1;
    if (len < 4u + length) return -1;

    *msg_type = data[4];
    *request_id = gv_get_u32_be(data + 5);
    size_t plen = length - 5;
    *payload_len = plen;
    if (plen == 0) return 0;

    *payload = (uint8_t *)gv_alloc(plen);
    if (!*payload) return -1;
    memcpy(*payload, data + 9, plen);
    return 0;
}

int repl_transport_broadcast_entry(GV_ReplTransport *transport, GV_Database *db,
                                   uint64_t entry_index) {
    return repl_transport_broadcast_range(transport, db, entry_index, 1);
}

int repl_transport_broadcast_range(GV_ReplTransport *transport, GV_Database *db,
                                   uint64_t first, uint64_t count) {
    if (!transport || !db) return -1;
    const char *path = db_wal_path(db);
    if (!path || count == 0) return 0;

#ifndef _WIN32
    int rc = 0;
    for (uint64_t k = 0; k < count; k++) {
        SharedFrame *f = repl_build_wal_frame(transport->mgr, path, first + k, NULL);
        if (!f) {
            pthread_mutex_lock(&transport->conn_mutex);
            for (int i = 0; i < REPL_MAX_CONNECTIONS; i++) {
                ReplConnection *conn = &transport->connections[i];
                if (!conn->active) continue;
                conn->resync = 1;
                repl_wake(conn);
            }
            pthread_mutex_unlock(&transport->conn_mutex);
            rc = -1;
            break;
        }
        pthread_mutex_lock(&transport->conn_mutex);
        for (int i = 0; i < REPL_MAX_CONNECTIONS; i++) {
            ReplConnection *conn = &transport->connections[i];
            if (!conn->active || conn->resync) continue;
            if (conn->wal_pending >= REPL_MAX_PENDING_WAL) {
                repl_clear_connection_pending(conn);
                conn->resync = 1;
                repl_wake(conn);
                continue;
            }
            PendingWal *node = (PendingWal *)gv_alloc(sizeof(PendingWal));
            if (!node) continue;
            atomic_fetch_add(&f->refs, 1);
            node->frame = f;
            node->entry = first + k;
            node->next = NULL;
            if (conn->wal_tail) conn->wal_tail->next = node; else conn->wal_head = node;
            conn->wal_tail = node;
            conn->wal_pending++;
            if (k + 1 == count) repl_wake(conn);
        }
        pthread_mutex_unlock(&transport->conn_mutex);
        shared_frame_release(f);
    }
    return rc;
#else
    (void)first;
    return -1;
#endif
}

void repl_transport_notify(GV_ReplTransport *transport) {
    if (!transport) return;
#ifndef _WIN32
    pthread_mutex_lock(&transport->conn_mutex);
    for (int i = 0; i < REPL_MAX_CONNECTIONS; i++) {
        ReplConnection *conn = &transport->connections[i];
        if (!conn->active) continue;
        conn->pending_heartbeat_ready = 1;
        repl_wake(conn);
    }
    pthread_mutex_unlock(&transport->conn_mutex);
#endif
}
