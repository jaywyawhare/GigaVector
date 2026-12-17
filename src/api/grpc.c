/**
 * @file grpc.c
 * @brief High-performance binary protocol server (gRPC-style) for GigaVector.
 *
 * Pure C socket implementation using POSIX sockets and pthreads.
 * Wire format: [4-byte big-endian length][1-byte type][4-byte request_id][payload]
 * No external gRPC dependency required.
 */

#include "api/grpc.h"
#include "api/server.h"   /* server_confine_save_path() shared confinement helper */
#include "core/memory.h"
#include "core/utils.h"
#include "storage/database.h"
#include "storage/db_index_ops.h"
#include <stdint.h>          /* SIZE_MAX for overflow-safe wire-length checks */

/* Overflow-safe base + n*elem, for validating wire payload lengths against
 * attacker-controlled counts/dimensions. Returns SIZE_MAX on overflow so the
 * subsequent `payload_len < expected` check fails closed (SIZE_MAX is never a
 * legitimate payload length, so the request is rejected rather than
 * under-allocating and over-reading). Matters on ILP32 where u32*4 can wrap. */
static inline size_t gv_wire_span(size_t base, size_t n, size_t elem) {
    size_t prod, total;
    if (__builtin_mul_overflow(n, elem, &prod)) return SIZE_MAX;
    if (__builtin_add_overflow(base, prod, &total)) return SIZE_MAX;
    return total;
}

#ifdef _WIN32
/* The gRPC-style socket server relies on POSIX socket headers that are not
 * available in the MinGW/Windows build environment.  The Python wheel uses
 * the library directly (in-process) and never starts this network server, so
 * provide an in-process fallback that preserves the API contract for tests. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

struct GV_GrpcServer {
    GV_Database *db;
    GV_GrpcConfig config;
    int running;
    GV_GrpcStats stats;
};

static const GV_GrpcConfig DEFAULT_GRPC_CONFIG = {
    .port = 50051,
    .bind_address = "0.0.0.0",
    .max_connections = 256,
    .max_message_bytes = 16777216,
    .thread_pool_size = 4,
    .enable_compression = 0,
    .auth_token = NULL,
    .data_dir = GV_GRPC_DEFAULT_DATA_DIR,
    .idle_timeout_ms = 60000,
    .auth_timeout_ms = 10000,
    .read_only = 0,
    .request_timeout_ms = 30000,
    .max_preauth_message_bytes = 4096
};

static void write_float_be(uint8_t *buf, float val) {
    uint32_t bits;
    memcpy(&bits, &val, sizeof(bits));
    gv_put_u32_be(buf, bits);
}

static float read_float_be(const uint8_t *buf) {
    uint32_t bits = gv_get_u32_be(buf);
    float val;
    memcpy(&val, &bits, sizeof(val));
    return val;
}

void grpc_config_init(GV_GrpcConfig *config) {
    if (!config) return;
    *config = DEFAULT_GRPC_CONFIG;
}

GV_GrpcServer *grpc_create(GV_Database *db, const GV_GrpcConfig *config) {
    GV_GrpcServer *server;
    if (!db) return NULL;
    server = gv_calloc(1, sizeof(*server));
    if (!server) return NULL;
    server->db = db;
    server->config = config ? *config : DEFAULT_GRPC_CONFIG;
    if (server->config.port == 0) server->config.port = 50051;
    if (!server->config.bind_address) server->config.bind_address = "0.0.0.0";
    if (server->config.max_connections == 0) server->config.max_connections = 256;
    if (server->config.max_message_bytes == 0) server->config.max_message_bytes = 16777216;
    if (server->config.thread_pool_size == 0) server->config.thread_pool_size = 4;
    if (!server->config.data_dir) server->config.data_dir = GV_GRPC_DEFAULT_DATA_DIR;
    return server;
}

int grpc_start(GV_GrpcServer *server) {
    if (!server) return GV_GRPC_ERROR_NULL;
    if (server->running) return GV_GRPC_ERROR_RUNNING;
    /* The gRPC server needs POSIX sockets, which this MinGW/Windows build does
     * not provide. Fail honestly instead of reporting a running server that is
     * not listening (grpc_is_running would otherwise lie). */
    return GV_GRPC_ERROR_BIND;
}

int grpc_stop(GV_GrpcServer *server) {
    if (!server) return GV_GRPC_ERROR_NULL;
    if (!server->running) return GV_GRPC_ERROR_NOT_RUNNING;
    server->running = 0;
    return GV_GRPC_OK;
}

void grpc_destroy(GV_GrpcServer *server) {
    if (!server) return;
    gv_free(server);
}

int grpc_is_running(const GV_GrpcServer *server) {
    if (!server) return 0;
    return server->running;
}

int grpc_get_stats(const GV_GrpcServer *server, GV_GrpcStats *stats) {
    if (!server || !stats) return GV_GRPC_ERROR_NULL;
    *stats = server->stats;
    return GV_GRPC_OK;
}

const char *grpc_error_string(int error) {
    switch (error) {
        case GV_GRPC_OK:            return "Success";
        case GV_GRPC_ERROR_NULL:    return "Null pointer argument";
        case GV_GRPC_ERROR_CONFIG:  return "Invalid configuration";
        case GV_GRPC_ERROR_RUNNING: return "Server is already running";
        case GV_GRPC_ERROR_NOT_RUNNING: return "Server is not running";
        case GV_GRPC_ERROR_START:   return "Failed to start server";
        case GV_GRPC_ERROR_MEMORY:  return "Memory allocation failed";
        case GV_GRPC_ERROR_BIND:    return "Failed to bind to address/port";
        default:                    return "Unknown error";
    }
}

int grpc_encode_search_request(const float *query, size_t dimension, size_t k,
                               int distance_type, uint8_t *buf, size_t buf_size, size_t *out_len) {
    size_t needed;
    if (!query || !buf || !out_len) return GV_GRPC_ERROR_NULL;
    needed = gv_wire_span(12, dimension, sizeof(float));
    if (dimension > UINT32_MAX || k > UINT32_MAX || needed == SIZE_MAX || buf_size < needed) {
        return GV_GRPC_ERROR_CONFIG;
    }
    gv_put_u32_be(buf, (uint32_t)dimension);
    gv_put_u32_be(buf + 4, (uint32_t)k);
    gv_put_u32_be(buf + 8, (uint32_t)distance_type);
    for (size_t i = 0; i < dimension; i++) write_float_be(buf + 12 + i * 4, query[i]);
    *out_len = needed;
    return GV_GRPC_OK;
}

int grpc_decode_search_request(const uint8_t *buf, size_t len,
                               float **query, size_t *dimension, size_t *k, int *distance_type) {
    if (!buf || !query || !dimension || !k || !distance_type) return GV_GRPC_ERROR_NULL;
    if (len < 12) return GV_GRPC_ERROR_CONFIG;
    *dimension = (size_t)gv_get_u32_be(buf);
    *k = (size_t)gv_get_u32_be(buf + 4);
    *distance_type = (int)gv_get_u32_be(buf + 8);
    if (*dimension == 0 || len < gv_wire_span(12, *dimension, sizeof(float))) return GV_GRPC_ERROR_CONFIG;
    *query = gv_alloc((*dimension) * sizeof(float));
    if (!*query) return GV_GRPC_ERROR_MEMORY;
    for (size_t i = 0; i < *dimension; i++) {
        (*query)[i] = read_float_be(buf + 12 + i * 4);
        if (!isfinite((*query)[i])) {
            gv_free(*query);
            *query = NULL;
            return GV_GRPC_ERROR_CONFIG;
        }
    }
    return GV_GRPC_OK;
}

int grpc_encode_add_request(const float *data, size_t dimension,
                            uint8_t *buf, size_t buf_size, size_t *out_len) {
    size_t needed;
    if (!data || !buf || !out_len) return GV_GRPC_ERROR_NULL;
    needed = gv_wire_span(4, dimension, sizeof(float));
    if (dimension > UINT32_MAX || needed == SIZE_MAX || buf_size < needed) return GV_GRPC_ERROR_CONFIG;
    gv_put_u32_be(buf, (uint32_t)dimension);
    for (size_t i = 0; i < dimension; i++) write_float_be(buf + 4 + i * 4, data[i]);
    *out_len = needed;
    return GV_GRPC_OK;
}

int grpc_encode_ivfdisk_train_request(const float *data, size_t count, size_t dimension,
                                      uint8_t *buf, size_t buf_size, size_t *out_len) {
    if (!data || !buf || !out_len || count == 0 || dimension == 0) return GV_GRPC_ERROR_NULL;

    size_t total;
    if (count > UINT32_MAX || dimension > UINT32_MAX ||
        __builtin_mul_overflow(count, dimension, &total)) {
        return GV_GRPC_ERROR_CONFIG;
    }
    size_t needed = gv_wire_span(8, total, sizeof(float));
    if (needed == SIZE_MAX || buf_size < needed) return GV_GRPC_ERROR_CONFIG;

    gv_put_u32_be(buf, (uint32_t)count);
    gv_put_u32_be(buf + 4, (uint32_t)dimension);
    for (size_t i = 0; i < total; i++) {
        write_float_be(buf + 8 + i * 4, data[i]);
    }
    *out_len = needed;
    return GV_GRPC_OK;
}

int grpc_client_ivfdisk_train(const char *host, uint16_t port,
                              const float *data, size_t count, size_t dimension,
                              uint32_t timeout_ms) {
    (void)host;
    (void)port;
    (void)data;
    (void)count;
    (void)dimension;
    (void)timeout_ms;
    return -1;
}

int grpc_client_search_auth(const char *host, uint16_t port, const char *credential,
                            const float *query, size_t dimension, size_t k,
                            int distance_type, GV_GrpcSearchResponse *out,
                            uint32_t timeout_ms) {
    (void)credential;
    return grpc_client_search(host, port, query, dimension, k, distance_type, out, timeout_ms);
}

int grpc_client_search(const char *host, uint16_t port,
                         const float *query, size_t dimension, size_t k,
                         int distance_type, GV_GrpcSearchResponse *out,
                         uint32_t timeout_ms) {
    (void)host;
    (void)port;
    (void)query;
    (void)dimension;
    (void)k;
    (void)distance_type;
    (void)out;
    (void)timeout_ms;
    return -1;
}

void grpc_search_response_free(GV_GrpcSearchResponse *resp) {
    if (!resp) return;
    gv_free(resp->indices);
    gv_free(resp->distances);
    resp->indices = NULL;
    resp->distances = NULL;
    resp->count = 0;
}

int grpc_decode_frame(const uint8_t *data, size_t len, size_t max_bytes, GV_GrpcMessage *msg) {
    if (!data || !msg) return GV_GRPC_ERROR_NULL;
    memset(msg, 0, sizeof(*msg));
    if (len < 9) return GV_GRPC_ERROR_CONFIG;

    msg->length = gv_get_u32_be(data);
    if (msg->length < 5 || msg->length > max_bytes) return GV_GRPC_ERROR_CONFIG;
    if (len - 4 < msg->length) return GV_GRPC_ERROR_CONFIG;

    msg->msg_type = data[4];
    msg->request_id = gv_get_u32_be(data + 5);
    msg->payload_len = msg->length - 5;
    if (msg->payload_len > 0) {
        msg->payload = (uint8_t *)gv_alloc(msg->payload_len);
        if (!msg->payload) return GV_GRPC_ERROR_MEMORY;
        memcpy(msg->payload, data + 9, msg->payload_len);
    }
    return GV_GRPC_OK;
}

void grpc_message_free(GV_GrpcMessage *msg) {
    if (!msg) return;
    gv_free(msg->payload);
    msg->payload = NULL;
    msg->payload_len = 0;
    msg->length = 0;
}

int grpc_fuzz_dispatch_message(GV_GrpcServer *server, int response_fd,
                               const GV_GrpcMessage *msg) {
    (void)server;
    (void)response_fd;
    (void)msg;
    return GV_GRPC_ERROR_NOT_RUNNING;
}

#else  /* POSIX implementation below */

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <errno.h>
#include <unistd.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <netdb.h>
#include <time.h>
#include <signal.h>

#include "core/arena.h"
#include "core/net_io.h"
#include "core/scope.h"
#include "security/crypto.h"
#include "security/tls.h"
#include "api/api_policy.h"
#include <poll.h>
#include <fcntl.h>
#include <math.h>

#define GV_GRPC_ARENA_SEED_BYTES 256u

static _Thread_local int gv_grpc_payload_on_heap;

static void grpc_wire_message_release(GV_GrpcMessage *msg);

#if defined(__STDC_NO_ATOMICS__)
#  if defined(__GNUC__) || defined(__clang__)
#    define GV_ATOMIC_INC(ptr)   do { __sync_fetch_and_add((ptr), 1); } while (0)
#    define GV_ATOMIC_DEC(ptr)   do { __sync_fetch_and_sub((ptr), 1); } while (0)
#    define GV_ATOMIC_ADD(ptr,v) do { __sync_fetch_and_add((ptr), (v)); } while (0)
#    define GV_ATOMIC_LOAD(ptr)  __sync_fetch_and_add((ptr), 0)
#  elif defined(_MSC_VER)
#    include <intrin.h>
#    define GV_ATOMIC_INC(ptr)   _InterlockedIncrement64((__int64 volatile *)(ptr))
#    define GV_ATOMIC_DEC(ptr)   _InterlockedDecrement64((__int64 volatile *)(ptr))
#    define GV_ATOMIC_ADD(ptr,v) _InterlockedExchangeAdd64((__int64 volatile *)(ptr), (v))
#    define GV_ATOMIC_LOAD(ptr)  _InterlockedExchangeAdd64((__int64 volatile *)(ptr), 0)
#  else
#    error "No 64-bit atomic operations available for this compiler"
#  endif
#else
#include <stdatomic.h>
#define GV_ATOMIC_INC(ptr)   atomic_fetch_add((_Atomic uint64_t *)(ptr), 1)
#define GV_ATOMIC_DEC(ptr)   atomic_fetch_sub((_Atomic uint64_t *)(ptr), 1)
#define GV_ATOMIC_ADD(ptr,v) atomic_fetch_add((_Atomic uint64_t *)(ptr), (v))
#define GV_ATOMIC_LOAD(ptr)  atomic_load((_Atomic uint64_t *)(ptr))
#endif

static uint64_t grpc_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

static void write_float_be(uint8_t *buf, float val) {
    uint32_t bits;
    memcpy(&bits, &val, sizeof(bits));
    gv_put_u32_be(buf, bits);
}

static float read_float_be(const uint8_t *buf) {
    uint32_t bits = gv_get_u32_be(buf);
    float val;
    memcpy(&val, &bits, sizeof(val));
    return val;
}

#define GV_GRPC_DEFAULT_REQUEST_TIMEOUT_MS 30000u
#define GV_GRPC_DEFAULT_PREAUTH_BYTES      4096u
#define GV_GRPC_POLL_MAX_MS                1000
#define GV_GRPC_WRITE_SLICE_MS             100

enum {
    GV_CONN_HANDSHAKE = 0,
    GV_CONN_READING = 1,
    GV_CONN_READY = 2,
    GV_CONN_BUSY = 3
};

typedef struct GV_GrpcConn {
    int fd;
    void *tls;
    int state;
    int want_write;
    uint8_t hdr[9];
    size_t hdr_got;
    uint8_t *payload;
    size_t payload_len;
    size_t payload_got;
    uint64_t msg_deadline_us;
    uint64_t idle_deadline_us;
    int authenticated;
    int close_after;
    uint64_t client_key;
    GV_ApiPrincipal principal;
    struct GV_GrpcConn *next;
} GV_GrpcConn;

typedef struct {
    struct GV_GrpcServer *server;
    int fd;
    void *tls;
    uint64_t deadline_us;
    const GV_ApiPrincipal *principal;
    int wide;
} GV_GrpcIo;

struct GV_GrpcServer {
    GV_Database *db;
    GV_GrpcConfig config;
    GV_ApiPolicy *policy;
    GV_TLSContext *tls_ctx;

    int listen_fd;
    int wake_pipe[2];
    int running;
    _Atomic int stop_requested;

    pthread_t loop_thread;
    int loop_started;

    pthread_mutex_t queue_mutex;
    pthread_cond_t queue_cond;
    GV_GrpcConn **queue;
    size_t queue_cap;
    size_t queue_head;
    size_t queue_len;
    int workers_stop;
    pthread_t *workers;
    size_t worker_count;

    pthread_mutex_t ret_mutex;
    GV_GrpcConn *returned;
    int loop_exited;

    uint64_t total_requests;
    uint64_t active_connections;
    uint64_t bytes_sent;
    uint64_t bytes_received;
    uint64_t errors;
    uint64_t total_latency_us;
    uint64_t latency_samples;
    pthread_mutex_t stats_mutex;
};

#define GV_GRPC_MAX_SEARCH_K 65536u

static int grpc_dimension_matches(const GV_GrpcServer *server, uint32_t dimension) {
    return server && server->db && dimension == (uint32_t)database_dimension(server->db);
}

static int grpc_validate_search_k(uint32_t k, size_t *out_k) {
    if (k == 0 || k > GV_GRPC_MAX_SEARCH_K) {
        return -1;
    }
    *out_k = (size_t)k;
    return 0;
}

static int grpc_validate_batch_result_count(uint32_t qcount, uint32_t k, size_t *out_total) {
    if (qcount == 0 || qcount > GV_GRPC_MAX_SEARCH_K) {
        return -1;
    }
    size_t per_query_k;
    if (grpc_validate_search_k(k, &per_query_k) != 0) {
        return -1;
    }
    size_t total = (size_t)qcount * per_query_k;
    if (total / (size_t)qcount != per_query_k || total > GV_GRPC_MAX_SEARCH_K) {
        return -1;
    }
    *out_total = total;
    return 0;
}

static const GV_GrpcConfig DEFAULT_GRPC_CONFIG = {
    .port = 50051,
    .bind_address = "0.0.0.0",
    .max_connections = 256,
    .max_message_bytes = 16777216,  /* 16MB */
    .thread_pool_size = 4,
    .enable_compression = 0,
    .auth_token = NULL,
    .data_dir = GV_GRPC_DEFAULT_DATA_DIR,
    .idle_timeout_ms = 60000,
    .auth_timeout_ms = 10000,
    .read_only = 0,
    .request_timeout_ms = GV_GRPC_DEFAULT_REQUEST_TIMEOUT_MS,
    .max_preauth_message_bytes = GV_GRPC_DEFAULT_PREAUTH_BYTES
};

/* Bound attacker-controlled batch dimensions to sane maxima (mirrors the
 * search-side GV_GRPC_MAX_SEARCH_K guards) so that count*dimension*4 cannot
 * overflow size_t on the batch-add path. */
#define GV_GRPC_MAX_BATCH_COUNT     16777216u   /* 16M vectors per batch */
#define GV_GRPC_MAX_DIMENSION       65536u      /* 64K dimensions */

void grpc_config_init(GV_GrpcConfig *config) {
    if (!config) return;
    *config = DEFAULT_GRPC_CONFIG;
}

const char *grpc_error_string(int error) {
    switch (error) {
        case GV_GRPC_OK:            return "Success";
        case GV_GRPC_ERROR_NULL:    return "Null pointer argument";
        case GV_GRPC_ERROR_CONFIG:  return "Invalid configuration";
        case GV_GRPC_ERROR_RUNNING: return "Server is already running";
        case GV_GRPC_ERROR_NOT_RUNNING: return "Server is not running";
        case GV_GRPC_ERROR_START:   return "Failed to start server";
        case GV_GRPC_ERROR_MEMORY:  return "Memory allocation failed";
        case GV_GRPC_ERROR_BIND:    return "Failed to bind to address/port";
        default:                    return "Unknown error";
    }
}

/**
 * @brief Read exactly @p len bytes from a blocking @p fd (client side).
 * @return 0 on success, -1 on error or EOF.
 */
static int recv_exact(int fd, uint8_t *buf, size_t len) {
    size_t total = 0;
    while (total < len) {
        ssize_t n = recv(fd, buf + total, len - total, 0);
        if (n <= 0) return -1;
        total += (size_t)n;
    }
    return 0;
}

/**
 * @brief Read a complete framed message from a blocking client socket.
 *
 * Wire format: [4-byte big-endian length][1-byte type][4-byte request_id][payload]
 * @return 0 on success, -1 on error. Release payload via grpc_wire_message_release().
 */
static int recv_message(int fd, GV_GrpcMessage *msg, size_t max_bytes) {
    gv_grpc_payload_on_heap = 0;
    uint8_t header[4];
    if (recv_exact(fd, header, 4) != 0) return -1;

    msg->length = gv_get_u32_be(header);
    if (msg->length < 5) return -1;
    if (msg->length > max_bytes) return -1;

    uint8_t meta[5];
    if (recv_exact(fd, meta, 5) != 0) return -1;

    msg->msg_type = meta[0];
    msg->request_id = gv_get_u32_be(meta + 1);
    msg->payload_len = msg->length - 5;

    if (msg->payload_len > 0) {
        msg->payload = (uint8_t *)gv_tls_alloc_or_heap(
            msg->payload_len, 1, &gv_grpc_payload_on_heap);
        if (!msg->payload) return -1;
        if (recv_exact(fd, msg->payload, msg->payload_len) != 0) {
            grpc_wire_message_release(msg);
            return -1;
        }
    } else {
        msg->payload = NULL;
    }

    return 0;
}

static void grpc_wire_message_release(GV_GrpcMessage *msg) {
    if (msg == NULL) {
        return;
    }
    gv_tls_free_or_heap(msg->payload, gv_grpc_payload_on_heap);
    msg->payload = NULL;
    msg->payload_len = 0;
    gv_grpc_payload_on_heap = 0;
    gv_tls_arena_reset();
}

/** @brief Write all of @p buf to the connection before the io deadline; 0 or -1. */
static int io_write_all(GV_GrpcIo *io, const uint8_t *buf, size_t len) {
    size_t total = 0;
    while (total < len) {
        ssize_t n;
        int want = POLLOUT;
        if (io->tls) {
            int r = tls_write_nb(io->tls, buf + total, len - total);
            if (r > 0) {
                n = r;
            } else if (r == GV_TLS_WANT_READ || r == GV_TLS_WANT_WRITE) {
                n = -1;
                errno = EAGAIN;
                want = r == GV_TLS_WANT_READ ? POLLIN : POLLOUT;
            } else {
                return -1;
            }
        } else {
            n = send(io->fd, buf + total, len - total, MSG_NOSIGNAL);
            if (n < 0 && errno == ENOTSOCK) {
                n = write(io->fd, buf + total, len - total);
            }
        }
        if (n > 0) {
            total += (size_t)n;
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            uint64_t now = grpc_now_us();
            if (io->deadline_us && now >= io->deadline_us) return -1;
            if (io->server && io->server->stop_requested) return -1;
            int slice = GV_GRPC_WRITE_SLICE_MS;
            if (io->deadline_us) {
                uint64_t left_ms = (io->deadline_us - now) / 1000 + 1;
                if (left_ms < (uint64_t)slice) slice = (int)left_ms;
            }
            struct pollfd pfd = {io->fd, (short)want, 0};
            (void)poll(&pfd, 1, slice);
            continue;
        }
        return -1;
    }
    if (io->server) GV_ATOMIC_ADD(&io->server->bytes_sent, len);
    return 0;
}

/** @brief Send a complete framed message: [len][type][request_id][payload]. */
static int send_message(GV_GrpcIo *io, uint8_t msg_type, uint32_t request_id,
                        const uint8_t *payload, size_t payload_len) {
    if (payload_len > UINT32_MAX - 5) return -1;
    uint32_t length = (uint32_t)(5 + payload_len);
    uint8_t header[9];
    gv_put_u32_be(header, length);
    header[4] = msg_type;
    gv_put_u32_be(header + 5, request_id);

    if (io_write_all(io, header, 9) != 0) return -1;
    if (payload_len > 0 && payload) {
        if (io_write_all(io, payload, payload_len) != 0) return -1;
    }
    return 0;
}

/**
 * @brief Build and send an error response.
 *
 * Error payload format: [4-byte big-endian error code][N-byte error message string]
 */
static int send_error_response(GV_GrpcIo *io, uint32_t request_id, int32_t error_code,
                               const char *error_msg) {
    size_t msg_len = error_msg ? strlen(error_msg) : 0;
    uint8_t payload[260];
    if (msg_len > sizeof(payload) - 4) msg_len = sizeof(payload) - 4;
    gv_put_u32_be(payload, (uint32_t)error_code);
    if (msg_len > 0) memcpy(payload + 4, error_msg, msg_len);
    return send_message(io, GV_MSG_RESPONSE, request_id, payload, 4 + msg_len);
}

/** @brief Send an error and count it. */
static void grpc_fail(GV_GrpcIo *io, uint32_t request_id, const char *why) {
    send_error_response(io, request_id, -1, why);
    if (io->server) GV_ATOMIC_INC(&io->server->errors);
}

/** @brief Send a 4-byte status response. */
static void grpc_send_status(GV_GrpcIo *io, uint32_t request_id, int rc) {
    uint8_t resp[4];
    gv_put_u32_be(resp, (uint32_t)rc);
    send_message(io, GV_MSG_RESPONSE, request_id, resp, 4);
    if (rc != 0 && io->server) GV_ATOMIC_INC(&io->server->errors);
}

/** @brief Decode @p n big-endian floats; -1 if any is NaN or infinite. */
static int grpc_read_floats(const uint8_t *src, size_t n, float *dst) {
    for (size_t i = 0; i < n; i++) {
        float f = read_float_be(src + i * 4);
        if (!isfinite(f)) return -1;
        dst[i] = f;
    }
    return 0;
}

/** @brief Width of a vector id on the wire for this request. */
static size_t grpc_id_width(const GV_GrpcIo *io) {
    return io->wide ? 8u : 4u;
}

/** @brief Read a vector index (u32 or u64 by request width) at @p p. */
static uint64_t grpc_get_id(const GV_GrpcIo *io, const uint8_t *p) {
    if (!io->wide) return gv_get_u32_be(p);
    return ((uint64_t)gv_get_u32_be(p) << 32) | gv_get_u32_be(p + 4);
}

/** @brief Write a vector id at @p p; -1 when it does not fit a legacy u32 id. */
static int grpc_put_id(const GV_GrpcIo *io, uint8_t *p, uint64_t id) {
    if (!io->wide) {
        if (id > UINT32_MAX) return -1;
        gv_put_u32_be(p, (uint32_t)id);
        return 0;
    }
    gv_put_u32_be(p, (uint32_t)(id >> 32));
    gv_put_u32_be(p + 4, (uint32_t)id);
    return 0;
}

/** @brief Map a wire distance code to GV_DistanceType; -1 when out of range. */
static int grpc_distance(int32_t raw, GV_DistanceType *out) {
    if (raw < (int32_t)GV_DISTANCE_EUCLIDEAN || raw > (int32_t)GV_DISTANCE_JACCARD) return -1;
    *out = (GV_DistanceType)raw;
    return 0;
}

/** @brief Principal subject for quota accounting (NULL when none). */
static const char *grpc_principal(const GV_GrpcIo *io) {
    return io->principal && io->principal->subject[0] ? io->principal->subject : NULL;
}

/** @brief Encode [count][count x (id, distance)] into @p resp; -1 if an id overflows the wire width. */
static int grpc_encode_hits(const GV_GrpcIo *io, uint8_t *resp, const GV_SearchResult *results,
                            size_t found) {
    size_t w = grpc_id_width(io);
    gv_put_u32_be(resp, (uint32_t)found);
    for (size_t i = 0; i < found; i++) {
        uint8_t *p = resp + 4 + i * (w + 4);
        if (grpc_put_id(io, p, (uint64_t)results[i].id) != 0) return -1;
        write_float_be(p + w, results[i].distance);
    }
    return 0;
}

/**
 * @brief Handle GV_MSG_ADD_VECTOR.
 *
 * Request payload: [4-byte dimension][dimension * 4-byte floats]
 * Response payload: [4-byte status (0 = ok)]
 */
static void handle_add_vector(GV_GrpcIo *io, const GV_GrpcMessage *msg) {
    GV_GrpcServer *server = io->server;
    if (msg->payload_len < 4) {
        grpc_fail(io, msg->request_id, "payload too short");
        return;
    }
    uint32_t dimension = gv_get_u32_be(msg->payload);
    size_t expected = gv_wire_span(4, (size_t)dimension, sizeof(float));
    if (!grpc_dimension_matches(server, dimension) || msg->payload_len < expected) {
        grpc_fail(io, msg->request_id, "dimension mismatch or incomplete vector data");
        return;
    }

    GV_WITH_ARENA(scratch, (size_t)dimension * sizeof(float) + 64) {
        float *vec = (float *)gv_arena_alloc(
            &scratch, (size_t)dimension * sizeof(float), sizeof(float));
        if (!vec) {
            grpc_fail(io, msg->request_id, "out of memory");
            return;
        }
        if (grpc_read_floats(msg->payload + 4, dimension, vec) != 0) {
            grpc_fail(io, msg->request_id, "vector values must be finite");
            return;
        }
        size_t reserved = 0;
        if (api_policy_quota_reserve_insert(server->policy, grpc_principal(io), 1, &reserved) !=
            GV_API_ALLOW) {
            grpc_fail(io, msg->request_id, "quota exceeded");
            return;
        }
        int rc = db_add_vector(server->db, vec, (size_t)dimension);
        api_policy_quota_finish_insert(server->policy, grpc_principal(io), reserved,
                                       rc == 0 ? 1 : 0, (size_t)dimension * sizeof(float));
        grpc_send_status(io, msg->request_id, rc);
    }
}

/**
 * @brief Handle GV_MSG_SEARCH.
 *
 * Request payload: [4-byte dimension][4-byte k][4-byte distance_type][dimension * 4-byte floats]
 * Response payload: [4-byte count][for each: id (u32, or u64 with GV_MSG_FLAG_WIDE_IDS), 4-byte float distance]
 */
static void handle_search(GV_GrpcIo *io, const GV_GrpcMessage *msg) {
    GV_GrpcServer *server = io->server;
    if (msg->payload_len < 12) {
        grpc_fail(io, msg->request_id, "payload too short");
        return;
    }

    uint32_t dimension = gv_get_u32_be(msg->payload);
    uint32_t k = gv_get_u32_be(msg->payload + 4);
    GV_DistanceType distance_type;
    if (grpc_distance((int32_t)gv_get_u32_be(msg->payload + 8), &distance_type) != 0) {
        grpc_fail(io, msg->request_id, "invalid distance type");
        return;
    }

    if (!grpc_dimension_matches(server, dimension)) {
        grpc_fail(io, msg->request_id, "dimension mismatch");
        return;
    }
    size_t search_k;
    if (grpc_validate_search_k(k, &search_k) != 0) {
        grpc_fail(io, msg->request_id, "invalid k");
        return;
    }
    size_t expected = gv_wire_span(12, (size_t)dimension, sizeof(float));
    if (msg->payload_len < expected) {
        grpc_fail(io, msg->request_id, "incomplete query data");
        return;
    }
    if (api_policy_quota_query(server->policy, grpc_principal(io)) != GV_API_ALLOW) {
        grpc_fail(io, msg->request_id, "quota exceeded");
        return;
    }

    GV_WITH_ARENA(scratch, GV_GRPC_ARENA_SEED_BYTES) {
        size_t resp_cap = 4 + search_k * (grpc_id_width(io) + 4);
        gv_arena_reserve(&scratch,
                         (size_t)dimension * sizeof(float) +
                         search_k * sizeof(GV_SearchResult) + resp_cap + 128);
        float *query = (float *)gv_arena_alloc(
            &scratch, (size_t)dimension * sizeof(float), sizeof(float));
        GV_SearchResult *results = query ? (GV_SearchResult *)gv_arena_calloc(
            &scratch, search_k, sizeof(GV_SearchResult)) : NULL;
        uint8_t *resp = results ? (uint8_t *)gv_arena_alloc(&scratch, resp_cap, 4) : NULL;
        if (!resp) {
            grpc_fail(io, msg->request_id, "out of memory");
            return;
        }
        if (grpc_read_floats(msg->payload + 12, dimension, query) != 0) {
            grpc_fail(io, msg->request_id, "query values must be finite");
            return;
        }

        int found = db_search_ids(server->db, query, search_k, results, distance_type);
        if (found < 0) {
            grpc_fail(io, msg->request_id, "search failed");
            return;
        }
        if (grpc_encode_hits(io, resp, results, (size_t)found) != 0) {
            grpc_fail(io, msg->request_id, "vector id exceeds 32-bit wire range; use GV_MSG_FLAG_WIDE_IDS");
            return;
        }
        send_message(io, GV_MSG_RESPONSE, msg->request_id, resp,
                     4 + (size_t)found * (grpc_id_width(io) + 4));
    }
}

/**
 * @brief Handle GV_MSG_DELETE.
 *
 * Request payload: [vector_index (u32, or u64 with GV_MSG_FLAG_WIDE_IDS)]
 * Response payload: [4-byte status (0 = ok)]
 */
static void handle_delete(GV_GrpcIo *io, const GV_GrpcMessage *msg) {
    GV_GrpcServer *server = io->server;
    if (msg->payload_len < grpc_id_width(io)) {
        grpc_fail(io, msg->request_id, "payload too short");
        return;
    }
    uint64_t index = grpc_get_id(io, msg->payload);
    if (index > SIZE_MAX) {
        grpc_fail(io, msg->request_id, "index out of range");
        return;
    }
    int rc = db_delete_vector_by_index(server->db, (size_t)index);
    if (rc == 0) {
        api_policy_quota_record_delete(server->policy, grpc_principal(io), 1,
                                       database_dimension(server->db) * sizeof(float));
    }
    grpc_send_status(io, msg->request_id, rc);
}

/**
 * @brief Handle GV_MSG_UPDATE.
 *
 * Request payload: [vector_index (u32|u64)][4-byte dimension][dimension * 4-byte floats]
 * Response payload: [4-byte status (0 = ok)]
 */
static void handle_update(GV_GrpcIo *io, const GV_GrpcMessage *msg) {
    GV_GrpcServer *server = io->server;
    size_t w = grpc_id_width(io);
    if (msg->payload_len < w + 4) {
        grpc_fail(io, msg->request_id, "payload too short");
        return;
    }
    uint64_t index = grpc_get_id(io, msg->payload);
    uint32_t dimension = gv_get_u32_be(msg->payload + w);
    size_t expected = gv_wire_span(w + 4, (size_t)dimension, sizeof(float));
    if (index > SIZE_MAX || !grpc_dimension_matches(server, dimension) ||
        msg->payload_len < expected) {
        grpc_fail(io, msg->request_id, "invalid index, dimension or vector data");
        return;
    }

    GV_WITH_ARENA(scratch, (size_t)dimension * sizeof(float) + 64) {
        float *vec = (float *)gv_arena_alloc(
            &scratch, (size_t)dimension * sizeof(float), sizeof(float));
        if (!vec) {
            grpc_fail(io, msg->request_id, "out of memory");
            return;
        }
        if (grpc_read_floats(msg->payload + w + 4, dimension, vec) != 0) {
            grpc_fail(io, msg->request_id, "vector values must be finite");
            return;
        }
        grpc_send_status(io, msg->request_id,
                         db_update_vector(server->db, (size_t)index, vec, (size_t)dimension));
    }
}

/**
 * @brief Handle GV_MSG_GET.
 *
 * Request payload: [vector_index (u32|u64)]
 * Response payload: [4-byte dimension][dimension * 4-byte floats] or error
 */
static void handle_get(GV_GrpcIo *io, const GV_GrpcMessage *msg) {
    GV_GrpcServer *server = io->server;
    if (msg->payload_len < grpc_id_width(io)) {
        grpc_fail(io, msg->request_id, "payload too short");
        return;
    }
    uint64_t index = grpc_get_id(io, msg->payload);
    size_t dim = database_dimension(server->db);
    if (index > SIZE_MAX) {
        grpc_fail(io, msg->request_id, "vector not found");
        return;
    }

    GV_WITH_ARENA(scratch, GV_GRPC_ARENA_SEED_BYTES) {
        size_t resp_len = 4 + dim * sizeof(float);
        gv_arena_reserve(&scratch, resp_len + dim * sizeof(float) + 64);
        uint8_t *resp = (uint8_t *)gv_arena_alloc(&scratch, resp_len, 4);
        float *vec = resp ? (float *)gv_arena_alloc(&scratch, dim * sizeof(float), sizeof(float)) : NULL;
        if (!vec) {
            grpc_fail(io, msg->request_id, "out of memory");
            return;
        }
        if (db_get_vector_copy(server->db, (size_t)index, vec, dim, NULL) != 0) {
            grpc_fail(io, msg->request_id, "vector not found");
            return;
        }
        gv_put_u32_be(resp, (uint32_t)dim);
        for (size_t i = 0; i < dim; i++) {
            write_float_be(resp + 4 + i * 4, vec[i]);
        }
        send_message(io, GV_MSG_RESPONSE, msg->request_id, resp, resp_len);
    }
}

/**
 * @brief Handle GV_MSG_BATCH_ADD.
 *
 * Request payload: [4-byte count][4-byte dimension][count * dimension * 4-byte floats]
 * Response payload: [4-byte status (0 = ok)]
 */
static void handle_batch_add(GV_GrpcIo *io, const GV_GrpcMessage *msg) {
    GV_GrpcServer *server = io->server;
    if (msg->payload_len < 8) {
        grpc_fail(io, msg->request_id, "payload too short");
        return;
    }

    uint32_t count = gv_get_u32_be(msg->payload);
    uint32_t dimension = gv_get_u32_be(msg->payload + 4);

    if (count == 0 || count > GV_GRPC_MAX_BATCH_COUNT ||
        dimension == 0 || dimension > GV_GRPC_MAX_DIMENSION ||
        !grpc_dimension_matches(server, dimension)) {
        grpc_fail(io, msg->request_id, "invalid batch add params");
        return;
    }
    size_t total_floats;
    if (__builtin_mul_overflow((size_t)count, (size_t)dimension, &total_floats)) {
        grpc_fail(io, msg->request_id, "batch add size overflow");
        return;
    }
    size_t expected = gv_wire_span(8, total_floats, sizeof(float));
    if (msg->payload_len < expected) {
        grpc_fail(io, msg->request_id, "incomplete batch data");
        return;
    }

    float *data = (float *)gv_alloc(total_floats * sizeof(float));
    if (!data) {
        grpc_fail(io, msg->request_id, "out of memory");
        return;
    }
    if (grpc_read_floats(msg->payload + 8, total_floats, data) != 0) {
        gv_free(data);
        grpc_fail(io, msg->request_id, "vector values must be finite");
        return;
    }
    size_t reserved = 0;
    if (api_policy_quota_reserve_insert(server->policy, grpc_principal(io), count, &reserved) !=
        GV_API_ALLOW) {
        gv_free(data);
        grpc_fail(io, msg->request_id, "quota exceeded");
        return;
    }
    int rc = db_add_vectors(server->db, data, (size_t)count, (size_t)dimension);
    api_policy_quota_finish_insert(server->policy, grpc_principal(io), reserved,
                                   rc == 0 ? count : 0, rc == 0 ? total_floats * sizeof(float) : 0);
    gv_free(data);
    grpc_send_status(io, msg->request_id, rc);
}

/**
 * @brief Handle GV_MSG_BATCH_SEARCH through the database's parallel batch search.
 *
 * Request payload: [4-byte qcount][4-byte dimension][4-byte k][4-byte distance_type]
 *                  [qcount * dimension * 4-byte floats]
 * Response payload: [4-byte qcount][for each query: 4-byte found_count,
 *                    for each result: id (u32|u64), 4-byte distance]
 */
static void handle_batch_search(GV_GrpcIo *io, const GV_GrpcMessage *msg) {
    GV_GrpcServer *server = io->server;
    if (msg->payload_len < 16) {
        grpc_fail(io, msg->request_id, "payload too short");
        return;
    }

    uint32_t qcount = gv_get_u32_be(msg->payload);
    uint32_t dimension = gv_get_u32_be(msg->payload + 4);
    uint32_t k = gv_get_u32_be(msg->payload + 8);
    GV_DistanceType distance_type;
    if (grpc_distance((int32_t)gv_get_u32_be(msg->payload + 12), &distance_type) != 0) {
        grpc_fail(io, msg->request_id, "invalid distance type");
        return;
    }

    if (!grpc_dimension_matches(server, dimension)) {
        grpc_fail(io, msg->request_id, "dimension mismatch");
        return;
    }
    size_t total_results;
    if (grpc_validate_batch_result_count(qcount, k, &total_results) != 0) {
        grpc_fail(io, msg->request_id, "invalid batch search params");
        return;
    }
    size_t total_floats;
    if (__builtin_mul_overflow((size_t)qcount, (size_t)dimension, &total_floats)) {
        grpc_fail(io, msg->request_id, "batch search size overflow");
        return;
    }
    size_t expected = gv_wire_span(16, total_floats, sizeof(float));
    if (msg->payload_len < expected) {
        grpc_fail(io, msg->request_id, "incomplete batch query data");
        return;
    }
    if (api_policy_quota_queries(server->policy, grpc_principal(io), qcount) != GV_API_ALLOW) {
        grpc_fail(io, msg->request_id, "quota exceeded");
        return;
    }

    size_t w = grpc_id_width(io);
    size_t resp_cap = 4 + (size_t)qcount * 4 + total_results * (w + 4);
    float *queries = (float *)gv_alloc(total_floats * sizeof(float));
    GV_SearchResult *results = (GV_SearchResult *)gv_calloc(total_results, sizeof(GV_SearchResult));
    int *counts = (int *)gv_calloc(qcount, sizeof(int));
    uint8_t *resp = (uint8_t *)gv_alloc(resp_cap);
    if (!queries || !results || !counts || !resp) {
        gv_free(queries);
        gv_free(results);
        gv_free(counts);
        gv_free(resp);
        grpc_fail(io, msg->request_id, "out of memory");
        return;
    }
    const char *err = NULL;
    if (grpc_read_floats(msg->payload + 16, total_floats, queries) != 0) {
        err = "query values must be finite";
    }
    size_t resp_len = 4;
    if (!err && db_search_batch_ids(server->db, queries, qcount, k, results, distance_type,
                                    counts) < 0) {
        err = "batch search failed";
    }
    if (!err) {
        gv_put_u32_be(resp, qcount);
        for (uint32_t q = 0; q < qcount && !err; q++) {
            size_t found = (size_t)counts[q];
            if (grpc_encode_hits(io, resp + resp_len, results + (size_t)q * k, found) != 0) {
                err = "vector id exceeds 32-bit wire range; use GV_MSG_FLAG_WIDE_IDS";
            } else {
                resp_len += 4 + found * (w + 4);
            }
        }
    }
    if (err) {
        grpc_fail(io, msg->request_id, err);
    } else {
        send_message(io, GV_MSG_RESPONSE, msg->request_id, resp, resp_len);
    }
    gv_free(queries);
    gv_free(results);
    gv_free(counts);
    gv_free(resp);
}

/**
 * @brief Handle GV_MSG_STATS.
 *
 * Request payload: (empty)
 * Response payload: [8-byte total_inserts][8-byte total_queries]
 *                   [8-byte count][8-byte dimension]
 */
static void handle_stats(GV_GrpcIo *io, const GV_GrpcMessage *msg) {
    GV_GrpcServer *server = io->server;
    GV_DBStats db_stats;
    db_get_stats(server->db, &db_stats);

    size_t count = database_count(server->db);
    size_t dim = database_dimension(server->db);

    uint8_t resp[32];
    gv_put_u32_be(resp + 0, (uint32_t)(db_stats.total_inserts >> 32));
    gv_put_u32_be(resp + 4, (uint32_t)(db_stats.total_inserts & 0xFFFFFFFF));
    gv_put_u32_be(resp + 8, (uint32_t)(db_stats.total_queries >> 32));
    gv_put_u32_be(resp + 12, (uint32_t)(db_stats.total_queries & 0xFFFFFFFF));
    gv_put_u32_be(resp + 16, (uint32_t)((uint64_t)count >> 32));
    gv_put_u32_be(resp + 20, (uint32_t)((uint64_t)count & 0xFFFFFFFF));
    gv_put_u32_be(resp + 24, (uint32_t)((uint64_t)dim >> 32));
    gv_put_u32_be(resp + 28, (uint32_t)((uint64_t)dim & 0xFFFFFFFF));

    send_message(io, GV_MSG_RESPONSE, msg->request_id, resp, 32);
}

/**
 * @brief Handle GV_MSG_HEALTH.
 *
 * Request payload: (empty)
 * Response payload: [4-byte health_status]
 */
static void handle_health(GV_GrpcIo *io, const GV_GrpcMessage *msg) {
    uint8_t resp[4];
    gv_put_u32_be(resp, (uint32_t)db_health_check(io->server->db));
    send_message(io, GV_MSG_RESPONSE, msg->request_id, resp, 4);
}

/**
 * @brief Handle GV_MSG_COMPACT - compact SoA storage (reclaim deleted slots).
 * Request payload: (empty). Response payload: [4-byte status (0 = ok)].
 */
static void handle_compact(GV_GrpcIo *io, const GV_GrpcMessage *msg) {
    grpc_send_status(io, msg->request_id, db_compact(io->server->db));
}

/**
 * @brief Handle GV_MSG_RANGE_SEARCH - radius search.
 * Request payload: [dim u32][max_results u32][distance u32][dim floats][radius float].
 * Response payload: same layout as SEARCH.
 */
static void handle_range_search(GV_GrpcIo *io, const GV_GrpcMessage *msg) {
    GV_GrpcServer *server = io->server;
    if (msg->payload_len < 12) {
        grpc_fail(io, msg->request_id, "payload too short");
        return;
    }
    uint32_t dimension = gv_get_u32_be(msg->payload);
    uint32_t max_results = gv_get_u32_be(msg->payload + 4);
    GV_DistanceType distance_type;
    if (grpc_distance((int32_t)gv_get_u32_be(msg->payload + 8), &distance_type) != 0) {
        grpc_fail(io, msg->request_id, "invalid distance type");
        return;
    }

    if (!grpc_dimension_matches(server, dimension)) {
        grpc_fail(io, msg->request_id, "dimension mismatch");
        return;
    }
    size_t cap;
    if (grpc_validate_search_k(max_results, &cap) != 0) {
        grpc_fail(io, msg->request_id, "invalid max_results");
        return;
    }
    size_t expected = gv_wire_span(12 + sizeof(float), (size_t)dimension, sizeof(float));
    if (msg->payload_len < expected) {
        grpc_fail(io, msg->request_id, "incomplete query data");
        return;
    }
    if (api_policy_quota_query(server->policy, grpc_principal(io)) != GV_API_ALLOW) {
        grpc_fail(io, msg->request_id, "quota exceeded");
        return;
    }

    GV_WITH_ARENA(scratch, GV_GRPC_ARENA_SEED_BYTES) {
        size_t resp_cap = 4 + cap * (grpc_id_width(io) + 4);
        gv_arena_reserve(&scratch,
                         (size_t)dimension * sizeof(float) +
                         cap * sizeof(GV_SearchResult) + resp_cap + 128);
        float *query = (float *)gv_arena_alloc(&scratch, (size_t)dimension * sizeof(float), sizeof(float));
        GV_SearchResult *results = query ? (GV_SearchResult *)gv_arena_calloc(
            &scratch, cap, sizeof(GV_SearchResult)) : NULL;
        uint8_t *resp = results ? (uint8_t *)gv_arena_alloc(&scratch, resp_cap, 4) : NULL;
        if (!resp) {
            grpc_fail(io, msg->request_id, "out of memory");
            return;
        }
        float radius = read_float_be(msg->payload + 12 + (size_t)dimension * 4);
        if (grpc_read_floats(msg->payload + 12, dimension, query) != 0 || !isfinite(radius) ||
            radius < 0.0f) {
            grpc_fail(io, msg->request_id, "query and radius must be finite (radius >= 0)");
            return;
        }

        int found = db_range_search_ids(server->db, query, radius, results, cap, distance_type);
        if (found < 0) {
            grpc_fail(io, msg->request_id, "range search failed");
            return;
        }
        if (grpc_encode_hits(io, resp, results, (size_t)found) != 0) {
            grpc_fail(io, msg->request_id, "vector id exceeds 32-bit wire range; use GV_MSG_FLAG_WIDE_IDS");
            return;
        }
        send_message(io, GV_MSG_RESPONSE, msg->request_id, resp,
                     4 + (size_t)found * (grpc_id_width(io) + 4));
    }
}

/**
 * @brief Handle GV_MSG_SAVE.
 *
 * Request payload: (empty, or N-byte filepath string, confined to data_dir)
 * Response payload: [4-byte status (0 = ok)]
 */
static void handle_save(GV_GrpcIo *io, const GV_GrpcMessage *msg) {
    GV_GrpcServer *server = io->server;
    char req_path[1024];
    const char *path = NULL;
    if (msg->payload_len > 0) {
        if (msg->payload_len >= sizeof(req_path) ||
            memchr(msg->payload, '\0', msg->payload_len) != NULL) {
            grpc_fail(io, msg->request_id, "invalid or unsafe save path");
            return;
        }
        memcpy(req_path, msg->payload, msg->payload_len);
        req_path[msg->payload_len] = '\0';
        path = req_path;
    }

    const char *base_dir = server->config.data_dir
                               ? server->config.data_dir : GV_GRPC_DEFAULT_DATA_DIR;
    char confined[1024];
    if (server_confine_save_path(base_dir, path, confined, sizeof(confined)) != 0) {
        grpc_fail(io, msg->request_id, "invalid or unsafe save path");
        return;
    }
    grpc_send_status(io, msg->request_id, db_save(server->db, confined));
}

/**
 * @brief Handle GV_MSG_IVFDISK_TRAIN.
 *
 * Request payload: [4-byte count][4-byte dimension][count * dimension * 4-byte floats]
 * Response payload: [4-byte status (0 = ok)]
 */
static void handle_ivfdisk_train(GV_GrpcIo *io, const GV_GrpcMessage *msg) {
    GV_GrpcServer *server = io->server;
    if (server->db->index_type != GV_INDEX_TYPE_IVFDISK) {
        grpc_fail(io, msg->request_id, "database is not IVFDisk");
        return;
    }
    if (msg->payload_len < 8) {
        grpc_fail(io, msg->request_id, "payload too short");
        return;
    }

    uint32_t count = gv_get_u32_be(msg->payload);
    uint32_t dimension = gv_get_u32_be(msg->payload + 4);

    if (count == 0 || count > GV_GRPC_MAX_BATCH_COUNT ||
        dimension == 0 || dimension > GV_GRPC_MAX_DIMENSION) {
        grpc_fail(io, msg->request_id, "invalid train params");
        return;
    }
    if (!grpc_dimension_matches(server, dimension)) {
        grpc_fail(io, msg->request_id, "dimension mismatch");
        return;
    }
    size_t total_floats;
    if (__builtin_mul_overflow((size_t)count, (size_t)dimension, &total_floats) ||
        total_floats > (SIZE_MAX - 8) / sizeof(float)) {
        grpc_fail(io, msg->request_id, "train size overflow");
        return;
    }
    if (msg->payload_len < 8 + total_floats * sizeof(float)) {
        grpc_fail(io, msg->request_id, "incomplete train data");
        return;
    }

    float *data = (float *)gv_alloc(total_floats * sizeof(float));
    if (!data) {
        grpc_fail(io, msg->request_id, "out of memory");
        return;
    }
    if (grpc_read_floats(msg->payload + 8, total_floats, data) != 0) {
        gv_free(data);
        grpc_fail(io, msg->request_id, "training values must be finite");
        return;
    }
    int rc = db_ivfdisk_train(server->db, data, (size_t)count, (size_t)dimension);
    gv_free(data);
    grpc_send_status(io, msg->request_id, rc);
}

/** @brief Permission a message type needs (GV_API_PERM_*); 0 for HEALTH/AUTH. */
static uint32_t grpc_required_permission(uint8_t base_type) {
    switch (base_type) {
        case GV_MSG_HEALTH: case GV_MSG_AUTH:
            return 0;
        case GV_MSG_SEARCH: case GV_MSG_GET: case GV_MSG_BATCH_SEARCH:
        case GV_MSG_STATS: case GV_MSG_RANGE_SEARCH:
            return GV_API_PERM_READ;
        case GV_MSG_ADD_VECTOR: case GV_MSG_UPDATE: case GV_MSG_BATCH_ADD:
            return GV_API_PERM_WRITE;
        case GV_MSG_DELETE:
            return GV_API_PERM_DELETE;
        default:
            return GV_API_PERM_ADMIN;
    }
}

/** @brief Authorize and dispatch one decoded message. */
static void dispatch_message(GV_GrpcIo *io, const GV_GrpcMessage *msg) {
    GV_GrpcServer *server = io->server;
    uint8_t base = (uint8_t)(msg->msg_type & ~GV_MSG_FLAG_WIDE_IDS);
    io->wide = (msg->msg_type & GV_MSG_FLAG_WIDE_IDS) != 0;

    uint32_t required = grpc_required_permission(base);
    if (server->config.read_only &&
        (required & (GV_API_PERM_WRITE | GV_API_PERM_DELETE | GV_API_PERM_ADMIN))) {
        grpc_fail(io, msg->request_id, "server is read-only");
        return;
    }
    if (io->principal && required) {
        GV_ApiDecision d = api_policy_authorize_ns(server->policy, io->principal, required,
                                                   server->config.rbac_namespace);
        if (d != GV_API_ALLOW) {
            grpc_fail(io, msg->request_id, api_policy_decision_string(d));
            return;
        }
    }

    switch (base) {
        case GV_MSG_AUTH:
            grpc_send_status(io, msg->request_id, 0);
            break;
        case GV_MSG_ADD_VECTOR:   handle_add_vector(io, msg); break;
        case GV_MSG_SEARCH:       handle_search(io, msg); break;
        case GV_MSG_DELETE:       handle_delete(io, msg); break;
        case GV_MSG_UPDATE:       handle_update(io, msg); break;
        case GV_MSG_GET:          handle_get(io, msg); break;
        case GV_MSG_BATCH_ADD:    handle_batch_add(io, msg); break;
        case GV_MSG_BATCH_SEARCH: handle_batch_search(io, msg); break;
        case GV_MSG_STATS:        handle_stats(io, msg); break;
        case GV_MSG_HEALTH:       handle_health(io, msg); break;
        case GV_MSG_SAVE:         handle_save(io, msg); break;
        case GV_MSG_COMPACT:      handle_compact(io, msg); break;
        case GV_MSG_RANGE_SEARCH: handle_range_search(io, msg); break;
        case GV_MSG_IVFDISK_TRAIN: handle_ivfdisk_train(io, msg); break;
        default:
            grpc_fail(io, msg->request_id, "unknown message type");
            break;
    }
}

static void conn_close(GV_GrpcServer *server, GV_GrpcConn *c) {
    if (!c) return;
    if (c->tls) tls_close_conn(c->tls);
    if (c->fd >= 0) close(c->fd);
    gv_free(c->payload);
    gv_free(c);
    GV_ATOMIC_DEC(&server->active_connections);
}

/** @brief Reset the frame accumulator and arm the idle (or auth) deadline. */
static void conn_reset_frame(GV_GrpcServer *server, GV_GrpcConn *c) {
    gv_free(c->payload);
    c->payload = NULL;
    c->payload_len = 0;
    c->payload_got = 0;
    c->hdr_got = 0;
    c->msg_deadline_us = 0;
    uint32_t idle_ms = server->config.idle_timeout_ms ? server->config.idle_timeout_ms : 60000;
    uint32_t auth_ms = server->config.auth_timeout_ms ? server->config.auth_timeout_ms : 10000;
    c->idle_deadline_us = grpc_now_us() + 1000ULL * (c->authenticated ? idle_ms : auth_ms);
}

static void wake_loop(GV_GrpcServer *server) {
    char b = 1;
    ssize_t r = write(server->wake_pipe[1], &b, 1);
    (void)r;
}

/** @brief Worker -> loop: give a connection back (or close it once the loop is gone). */
static void conn_return(GV_GrpcServer *server, GV_GrpcConn *c) {
    pthread_mutex_lock(&server->ret_mutex);
    if (server->loop_exited || c->close_after || server->stop_requested) {
        pthread_mutex_unlock(&server->ret_mutex);
        conn_close(server, c);
        return;
    }
    c->next = server->returned;
    server->returned = c;
    pthread_mutex_unlock(&server->ret_mutex);
    wake_loop(server);
}

/** @brief Try to hand a READY connection to the workers; 0 when the queue is full. */
static int queue_push(GV_GrpcServer *server, GV_GrpcConn *c) {
    pthread_mutex_lock(&server->queue_mutex);
    if (server->queue_len >= server->queue_cap || server->workers_stop) {
        pthread_mutex_unlock(&server->queue_mutex);
        return 0;
    }
    server->queue[(server->queue_head + server->queue_len) % server->queue_cap] = c;
    server->queue_len++;
    c->state = GV_CONN_BUSY;
    pthread_cond_signal(&server->queue_cond);
    pthread_mutex_unlock(&server->queue_mutex);
    return 1;
}

/** @brief Run one complete frame on a worker: auth handshake, rate limit, dispatch. */
static void worker_process(GV_GrpcServer *server, GV_GrpcConn *c) {
    GV_GrpcMessage msg;
    memset(&msg, 0, sizeof(msg));
    msg.length = (uint32_t)(5 + c->payload_len);
    msg.msg_type = c->hdr[4];
    msg.request_id = gv_get_u32_be(c->hdr + 5);
    msg.payload = c->payload;
    msg.payload_len = c->payload_len;

    uint32_t timeout_ms = server->config.request_timeout_ms ? server->config.request_timeout_ms
                                                            : GV_GRPC_DEFAULT_REQUEST_TIMEOUT_MS;
    GV_GrpcIo io = {server, c->fd, c->tls, grpc_now_us() + 1000ULL * timeout_ms,
                    c->authenticated ? &c->principal : NULL, 0};
    uint64_t start_us = grpc_now_us();
    GV_ATOMIC_INC(&server->total_requests);
    GV_ATOMIC_ADD(&server->bytes_received, 4 + msg.length);

    uint8_t base = (uint8_t)(msg.msg_type & ~GV_MSG_FLAG_WIDE_IDS);
    if (!c->authenticated) {
        if (base == GV_MSG_HEALTH) {
            handle_health(&io, &msg);
        } else if (base == GV_MSG_AUTH &&
                   api_policy_rate_limit(server->policy, c->client_key) != GV_API_ALLOW) {
            grpc_fail(&io, msg.request_id, "rate limit exceeded");
            c->close_after = 1;
        } else if (base == GV_MSG_AUTH && msg.payload_len > 0 &&
                   memchr(msg.payload, '\0', msg.payload_len) == NULL) {
            char cred[GV_GRPC_DEFAULT_PREAUTH_BYTES + 1];
            size_t n = msg.payload_len < GV_GRPC_DEFAULT_PREAUTH_BYTES
                           ? msg.payload_len : GV_GRPC_DEFAULT_PREAUTH_BYTES;
            memcpy(cred, msg.payload, n);
            cred[n] = '\0';
            if (n == msg.payload_len &&
                api_policy_authenticate(server->policy, cred, &c->principal) == GV_API_ALLOW) {
                c->authenticated = 1;
                grpc_send_status(&io, msg.request_id, 0);
            } else {
                grpc_fail(&io, msg.request_id, "authentication failed");
                c->close_after = 1;
            }
            volatile char *wipe = cred;
            for (size_t i = 0; i < sizeof(cred); i++) wipe[i] = 0;
        } else {
            grpc_fail(&io, msg.request_id, "authentication required");
            c->close_after = 1;
        }
    } else if (grpc_required_permission(base) != 0 &&
               api_policy_rate_limit(server->policy, c->client_key) != GV_API_ALLOW) {
        grpc_fail(&io, msg.request_id, "rate limit exceeded");
    } else {
        dispatch_message(&io, &msg);
    }

    GV_ATOMIC_ADD(&server->total_latency_us, grpc_now_us() - start_us);
    GV_ATOMIC_INC(&server->latency_samples);
    conn_reset_frame(server, c);
    gv_tls_arena_reset();
}

static void *worker_main(void *arg) {
    GV_GrpcServer *server = (GV_GrpcServer *)arg;
    for (;;) {
        pthread_mutex_lock(&server->queue_mutex);
        while (!server->workers_stop && server->queue_len == 0) {
            pthread_cond_wait(&server->queue_cond, &server->queue_mutex);
        }
        if (server->workers_stop) {
            pthread_mutex_unlock(&server->queue_mutex);
            break;
        }
        GV_GrpcConn *c = server->queue[server->queue_head];
        server->queue_head = (server->queue_head + 1) % server->queue_cap;
        server->queue_len--;
        pthread_mutex_unlock(&server->queue_mutex);
        wake_loop(server);

        worker_process(server, c);
        conn_return(server, c);
    }
    return NULL;
}

/**
 * @brief Non-blocking read step for a READING connection.
 * @return 1 when a full frame is buffered, 0 to keep waiting, -1 to close.
 */
static int conn_read_step(GV_GrpcServer *server, GV_GrpcConn *c) {
    c->want_write = 0;
    for (;;) {
        uint8_t *dst;
        size_t want;
        if (c->hdr_got < 9) {
            dst = c->hdr + c->hdr_got;
            want = 9 - c->hdr_got;
        } else {
            dst = c->payload + c->payload_got;
            want = c->payload_len - c->payload_got;
        }

        ssize_t n;
        if (c->tls) {
            int r = tls_read_nb(c->tls, dst, want);
            if (r == GV_TLS_WANT_READ) return 0;
            if (r == GV_TLS_WANT_WRITE) {
                c->want_write = 1;
                return 0;
            }
            if (r <= 0) return -1;
            n = r;
        } else {
            n = recv(c->fd, dst, want, 0);
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) return 0;
            if (n <= 0) return -1;
        }

        if (c->msg_deadline_us == 0) {
            uint32_t t = server->config.request_timeout_ms ? server->config.request_timeout_ms
                                                           : GV_GRPC_DEFAULT_REQUEST_TIMEOUT_MS;
            c->msg_deadline_us = grpc_now_us() + 1000ULL * t;
        }

        if (c->hdr_got < 9) {
            c->hdr_got += (size_t)n;
            if (c->hdr_got < 9) continue;
            uint32_t length = gv_get_u32_be(c->hdr);
            size_t cap = c->authenticated ? server->config.max_message_bytes
                       : (server->config.max_preauth_message_bytes
                              ? server->config.max_preauth_message_bytes
                              : GV_GRPC_DEFAULT_PREAUTH_BYTES);
            if (length < 5 || length > cap) return -1;
            c->payload_len = (size_t)length - 5;
            c->payload_got = 0;
            if (c->payload_len == 0) return 1;
            c->payload = (uint8_t *)gv_alloc(c->payload_len);
            if (!c->payload) return -1;
            continue;
        }
        c->payload_got += (size_t)n;
        if (c->payload_got == c->payload_len) return 1;
    }
}

/** @brief Accept every pending client, enforcing max_connections. */
static void loop_accept(GV_GrpcServer *server, GV_GrpcConn **conns, size_t *nconns) {
    for (;;) {
        struct sockaddr_storage peer;
        socklen_t plen = sizeof(peer);
        int fd = accept(server->listen_fd, (struct sockaddr *)&peer, &plen);
        if (fd < 0) {
            if (errno == EINTR) continue;
            if (errno != EAGAIN && errno != EWOULDBLOCK) GV_ATOMIC_INC(&server->errors);
            return;
        }
        if (GV_ATOMIC_LOAD(&server->active_connections) >= (uint64_t)server->config.max_connections ||
            *nconns >= server->config.max_connections) {
            close(fd);
            GV_ATOMIC_INC(&server->errors);
            continue;
        }
        int fl = fcntl(fd, F_GETFL, 0);
        if (fl < 0 || fcntl(fd, F_SETFL, fl | O_NONBLOCK) < 0) {
            close(fd);
            continue;
        }
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

        GV_GrpcConn *c = (GV_GrpcConn *)gv_calloc(1, sizeof(*c));
        if (!c) {
            close(fd);
            continue;
        }
        c->fd = fd;
        GV_ATOMIC_INC(&server->active_connections);
        c->client_key = api_policy_client_key(server->policy, (struct sockaddr *)&peer, NULL);
        if (!api_policy_has_credentials(server->policy) && server->config.allow_unauthenticated) {
            api_policy_authenticate(server->policy, NULL, &c->principal);
            c->authenticated = 1;
        }
        conn_reset_frame(server, c);
        c->state = GV_CONN_READING;
        if (server->tls_ctx) {
            if (tls_accept_nb(server->tls_ctx, fd, &c->tls) != 0) {
                conn_close(server, c);
                continue;
            }
            c->state = GV_CONN_HANDSHAKE;
        }
        conns[(*nconns)++] = c;
    }
}

/** @brief Event loop: poll the listener, the wake pipe and every idle/reading connection. */
static void *loop_main(void *arg) {
    GV_GrpcServer *server = (GV_GrpcServer *)arg;
    size_t max = server->config.max_connections;
    GV_GrpcConn **conns = (GV_GrpcConn **)gv_calloc(max ? max : 1, sizeof(GV_GrpcConn *));
    struct pollfd *pfds = (struct pollfd *)gv_calloc(max + 2, sizeof(struct pollfd));
    GV_GrpcConn **polled = (GV_GrpcConn **)gv_calloc(max ? max : 1, sizeof(GV_GrpcConn *));
    size_t nconns = 0;

    while (conns && pfds && polled && !server->stop_requested) {
        pthread_mutex_lock(&server->ret_mutex);
        GV_GrpcConn *ret = server->returned;
        server->returned = NULL;
        pthread_mutex_unlock(&server->ret_mutex);
        while (ret) {
            GV_GrpcConn *next = ret->next;
            ret->next = NULL;
            ret->state = GV_CONN_READING;
            if (nconns < max) {
                conns[nconns++] = ret;
            } else {
                conn_close(server, ret);
            }
            ret = next;
        }

        uint64_t now = grpc_now_us();
        int64_t timeout_ms = GV_GRPC_POLL_MAX_MS;
        size_t np = 0;
        pfds[np].fd = server->wake_pipe[0];
        pfds[np].events = POLLIN;
        np++;
        pfds[np].fd = server->listen_fd;
        pfds[np].events = POLLIN;
        np++;
        size_t keep = 0;
        for (size_t i = 0; i < nconns; i++) {
            GV_GrpcConn *c = conns[i];
            if (c->state == GV_CONN_READY && queue_push(server, c)) {
                continue;
            }
            uint64_t deadline = c->msg_deadline_us ? c->msg_deadline_us : c->idle_deadline_us;
            if (c->state != GV_CONN_READY && deadline && now >= deadline) {
                conn_close(server, c);
                continue;
            }
            conns[keep++] = c;
            if (c->state == GV_CONN_READY) continue;
            if (deadline) {
                int64_t left = (int64_t)((deadline - now) / 1000) + 1;
                if (left < timeout_ms) timeout_ms = left;
            }
            if (c->tls && c->state == GV_CONN_READING && tls_pending(c->tls) > 0) {
                timeout_ms = 0;
            }
            pfds[np].fd = c->fd;
            pfds[np].events = (short)(c->want_write ? POLLOUT : POLLIN);
            pfds[np].revents = 0;
            polled[np - 2] = c;
            np++;
        }
        nconns = keep;

        int rc = poll(pfds, (nfds_t)np, (int)timeout_ms);
        if (rc < 0 && errno != EINTR) break;
        if (server->stop_requested) break;

        if (pfds[0].revents & POLLIN) {
            char buf[64];
            while (read(server->wake_pipe[0], buf, sizeof(buf)) > 0) {
            }
        }
        if (pfds[1].revents & POLLIN) {
            loop_accept(server, conns, &nconns);
        }
        for (size_t i = 2; i < np; i++) {
            GV_GrpcConn *c = polled[i - 2];
            int ready = pfds[i].revents != 0 || (c->tls && tls_pending(c->tls) > 0);
            if (!ready) continue;
            int r = 0;
            if (c->state == GV_CONN_HANDSHAKE) {
                int h = tls_handshake_nb(c->tls);
                if (h == 1) {
                    c->state = GV_CONN_READING;
                    c->want_write = 0;
                } else if (h == GV_TLS_WANT_READ || h == GV_TLS_WANT_WRITE) {
                    c->want_write = h == GV_TLS_WANT_WRITE;
                } else {
                    r = -1;
                }
            } else if (c->state == GV_CONN_READING) {
                r = conn_read_step(server, c);
                if (r == 1) c->state = GV_CONN_READY;
            }
            if (r < 0) c->state = -1;
        }
        keep = 0;
        for (size_t i = 0; i < nconns; i++) {
            if (conns[i]->state < 0) {
                conn_close(server, conns[i]);
            } else {
                conns[keep++] = conns[i];
            }
        }
        nconns = keep;
    }

    pthread_mutex_lock(&server->ret_mutex);
    server->loop_exited = 1;
    GV_GrpcConn *ret = server->returned;
    server->returned = NULL;
    pthread_mutex_unlock(&server->ret_mutex);
    while (ret) {
        GV_GrpcConn *next = ret->next;
        conn_close(server, ret);
        ret = next;
    }
    for (size_t i = 0; i < nconns; i++) conn_close(server, conns[i]);
    gv_free(conns);
    gv_free(pfds);
    gv_free(polled);
    return NULL;
}

/** @brief Translate the gRPC config into the shared policy config. */
static void grpc_policy_config(const GV_GrpcConfig *cfg, GV_ApiPolicyConfig *out) {
    memset(out, 0, sizeof(*out));
    out->api_key = cfg->auth_token;
    out->auth_manager = cfg->auth_manager;
    out->rbac = cfg->rbac;
    out->quota = cfg->quota;
    out->allow_unauthenticated = cfg->allow_unauthenticated;
    out->read_only = cfg->read_only;
    out->max_requests_per_second = cfg->max_requests_per_second;
    out->rate_limit_burst = cfg->rate_limit_burst;
    out->rbac_namespace = cfg->rbac_namespace;
}

GV_GrpcServer *grpc_create(GV_Database *db, const GV_GrpcConfig *config) {
    if (!db) return NULL;

    GV_GrpcServer *server = gv_calloc(1, sizeof(GV_GrpcServer));
    if (!server) return NULL;

    server->db = db;
    server->config = config ? *config : DEFAULT_GRPC_CONFIG;
    server->listen_fd = -1;
    server->wake_pipe[0] = server->wake_pipe[1] = -1;

    GV_GrpcConfig *c = &server->config;
    if (c->port == 0) c->port = 50051;
    if (!c->bind_address) c->bind_address = "0.0.0.0";
    if (c->max_connections == 0) c->max_connections = 256;
    if (c->max_message_bytes == 0) c->max_message_bytes = 16777216;
    if (c->max_message_bytes > UINT32_MAX - 4) c->max_message_bytes = UINT32_MAX - 4;
    if (c->thread_pool_size == 0) c->thread_pool_size = 4;
    if (!c->data_dir) c->data_dir = GV_GRPC_DEFAULT_DATA_DIR;
    if (c->request_timeout_ms == 0) c->request_timeout_ms = GV_GRPC_DEFAULT_REQUEST_TIMEOUT_MS;
    if (c->max_preauth_message_bytes == 0) c->max_preauth_message_bytes = GV_GRPC_DEFAULT_PREAUTH_BYTES;
    if (c->max_preauth_message_bytes > c->max_message_bytes) {
        c->max_preauth_message_bytes = c->max_message_bytes;
    }
    if (c->max_queued_requests == 0) c->max_queued_requests = 4 * c->thread_pool_size;

    GV_ApiPolicyConfig pc;
    grpc_policy_config(c, &pc);
    server->policy = api_policy_create(&pc);
    if (!server->policy) {
        gv_free(server);
        return NULL;
    }
    if (pthread_mutex_init(&server->stats_mutex, NULL) != 0) {
        api_policy_destroy(server->policy);
        gv_free(server);
        return NULL;
    }
    return server;
}

/** @brief Create, bind and listen on the configured numeric IPv4/IPv6 address. */
static int grpc_listen(GV_GrpcServer *server) {
    char port[8];
    snprintf(port, sizeof(port), "%u", (unsigned)server->config.port);
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_NUMERICHOST | AI_NUMERICSERV | AI_PASSIVE;
    if (getaddrinfo(server->config.bind_address, port, &hints, &res) != 0 || !res) {
        return GV_GRPC_ERROR_CONFIG;
    }
    int fd = socket(res->ai_family, SOCK_STREAM, 0);
    if (fd < 0) {
        freeaddrinfo(res);
        return GV_GRPC_ERROR_BIND;
    }
    int opt = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    if (res->ai_family == AF_INET6) {
        int v6only = 0;
        setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &v6only, sizeof(v6only));
    }
    int ok = bind(fd, res->ai_addr, res->ai_addrlen) == 0 &&
             listen(fd, (int)(server->config.max_connections > 1024 ? 1024
                                                                   : server->config.max_connections)) == 0;
    freeaddrinfo(res);
    int fl = ok ? fcntl(fd, F_GETFL, 0) : -1;
    if (!ok || fl < 0 || fcntl(fd, F_SETFL, fl | O_NONBLOCK) < 0) {
        close(fd);
        return GV_GRPC_ERROR_BIND;
    }
    server->listen_fd = fd;
    return GV_GRPC_OK;
}

/** @brief Release everything grpc_start created (safe on a partially started server). */
static void grpc_teardown(GV_GrpcServer *server) {
    if (server->loop_started) {
        pthread_join(server->loop_thread, NULL);
        server->loop_started = 0;
    }
    if (server->workers) {
        pthread_mutex_lock(&server->queue_mutex);
        server->workers_stop = 1;
        pthread_cond_broadcast(&server->queue_cond);
        pthread_mutex_unlock(&server->queue_mutex);
        for (size_t i = 0; i < server->worker_count; i++) {
            pthread_join(server->workers[i], NULL);
        }
        gv_free(server->workers);
        server->workers = NULL;
        server->worker_count = 0;
        for (size_t i = 0; i < server->queue_len; i++) {
            conn_close(server, server->queue[(server->queue_head + i) % server->queue_cap]);
        }
        server->queue_len = 0;
        pthread_cond_destroy(&server->queue_cond);
        pthread_mutex_destroy(&server->queue_mutex);
        pthread_mutex_destroy(&server->ret_mutex);
    }
    gv_free(server->queue);
    server->queue = NULL;
    if (server->listen_fd >= 0) {
        close(server->listen_fd);
        server->listen_fd = -1;
    }
    for (int i = 0; i < 2; i++) {
        if (server->wake_pipe[i] >= 0) close(server->wake_pipe[i]);
        server->wake_pipe[i] = -1;
    }
    if (server->tls_ctx) {
        tls_destroy(server->tls_ctx);
        server->tls_ctx = NULL;
    }
}

int grpc_start(GV_GrpcServer *server) {
    if (!server) return GV_GRPC_ERROR_NULL;
    if (server->running) return GV_GRPC_ERROR_RUNNING;

    if ((server->config.tls_cert_file != NULL) != (server->config.tls_key_file != NULL)) {
        fprintf(stderr, "[GV_Grpc] Error: both tls_cert_file and tls_key_file are required for TLS\n");
        return GV_GRPC_ERROR_CONFIG;
    }
    if (server->config.tls_cert_file) {
        GV_TLSConfig tc;
        tls_config_init(&tc);
        tc.cert_file = server->config.tls_cert_file;
        tc.key_file = server->config.tls_key_file;
        server->tls_ctx = tls_create(&tc);
        if (!server->tls_ctx) return GV_GRPC_ERROR_CONFIG;
    }

    server->stop_requested = 0;
    server->loop_exited = 0;
    server->returned = NULL;
    server->workers_stop = 0;
    server->queue_head = 0;
    server->queue_len = 0;

    int rc = grpc_listen(server);
    if (rc != GV_GRPC_OK) {
        grpc_teardown(server);
        return rc;
    }
    if (pipe(server->wake_pipe) != 0) {
        server->wake_pipe[0] = server->wake_pipe[1] = -1;
        grpc_teardown(server);
        return GV_GRPC_ERROR_START;
    }
    for (int i = 0; i < 2; i++) {
        int fl = fcntl(server->wake_pipe[i], F_GETFL, 0);
        if (fl >= 0) fcntl(server->wake_pipe[i], F_SETFL, fl | O_NONBLOCK);
    }

    server->queue_cap = server->config.max_queued_requests;
    server->queue = (GV_GrpcConn **)gv_calloc(server->queue_cap, sizeof(GV_GrpcConn *));
    server->workers = (pthread_t *)gv_calloc(server->config.thread_pool_size, sizeof(pthread_t));
    if (!server->queue || !server->workers ||
        pthread_mutex_init(&server->queue_mutex, NULL) != 0) {
        gv_free(server->workers);
        server->workers = NULL;
        grpc_teardown(server);
        return GV_GRPC_ERROR_MEMORY;
    }
    pthread_cond_init(&server->queue_cond, NULL);
    pthread_mutex_init(&server->ret_mutex, NULL);
    for (size_t i = 0; i < server->config.thread_pool_size; i++) {
        if (pthread_create(&server->workers[i], NULL, worker_main, server) != 0) break;
        server->worker_count++;
    }
    if (server->worker_count == 0 ||
        pthread_create(&server->loop_thread, NULL, loop_main, server) != 0) {
        server->stop_requested = 1;
        grpc_teardown(server);
        return GV_GRPC_ERROR_START;
    }
    server->loop_started = 1;

    server->running = 1;
    fprintf(stderr, "[GV_Grpc] Started binary protocol server on %s:%u (%s)\n",
            server->config.bind_address, server->config.port,
            server->tls_ctx ? "tls" : "plaintext");
    if (!api_policy_has_credentials(server->policy)) {
        fprintf(stderr, server->config.allow_unauthenticated
                    ? "[GV_Grpc] WARNING: allow_unauthenticated is set - every operation is "
                      "exposed without authentication.\n"
                    : "[GV_Grpc] WARNING: no auth_token/auth_manager configured - only HEALTH "
                      "is served (fail closed).\n");
    }

    return GV_GRPC_OK;
}

int grpc_stop(GV_GrpcServer *server) {
    if (!server) return GV_GRPC_ERROR_NULL;
    if (!server->running) return GV_GRPC_ERROR_NOT_RUNNING;

    server->stop_requested = 1;
    wake_loop(server);
    grpc_teardown(server);

    server->running = 0;
    fprintf(stderr, "[GV_Grpc] Stopped\n");
    return GV_GRPC_OK;
}

void grpc_destroy(GV_GrpcServer *server) {
    if (!server) return;

    if (server->running) {
        grpc_stop(server);
    }

    pthread_mutex_destroy(&server->stats_mutex);
    api_policy_destroy(server->policy);
    gv_free(server);
}

int grpc_is_running(const GV_GrpcServer *server) {
    if (!server) return 0;
    return server->running;
}

int grpc_get_stats(const GV_GrpcServer *server, GV_GrpcStats *stats) {
    if (!server || !stats) return GV_GRPC_ERROR_NULL;

    stats->total_requests = GV_ATOMIC_LOAD(&server->total_requests);
    stats->active_connections = GV_ATOMIC_LOAD(&server->active_connections);
    stats->bytes_sent = GV_ATOMIC_LOAD(&server->bytes_sent);
    stats->bytes_received = GV_ATOMIC_LOAD(&server->bytes_received);
    stats->errors = GV_ATOMIC_LOAD(&server->errors);

    uint64_t samples = GV_ATOMIC_LOAD(&server->latency_samples);
    if (samples > 0) {
        uint64_t total_lat = GV_ATOMIC_LOAD(&server->total_latency_us);
        stats->avg_latency_us = (double)total_lat / (double)samples;
    } else {
        stats->avg_latency_us = 0.0;
    }

    return GV_GRPC_OK;
}


int grpc_encode_search_request(const float *query, size_t dimension, size_t k,
                                   int distance_type, uint8_t *buf, size_t buf_size,
                                   size_t *out_len) {
    if (!query || !buf || !out_len) return GV_GRPC_ERROR_NULL;
    if (dimension > UINT32_MAX || k > UINT32_MAX) return GV_GRPC_ERROR_CONFIG;

    size_t needed = gv_wire_span(12, dimension, sizeof(float));
    if (needed == SIZE_MAX || buf_size < needed) return GV_GRPC_ERROR_CONFIG;

    gv_put_u32_be(buf, (uint32_t)dimension);
    gv_put_u32_be(buf + 4, (uint32_t)k);
    gv_put_u32_be(buf + 8, (uint32_t)distance_type);

    for (size_t i = 0; i < dimension; i++) {
        write_float_be(buf + 12 + i * 4, query[i]);
    }

    *out_len = needed;
    return GV_GRPC_OK;
}

int grpc_decode_search_request(const uint8_t *buf, size_t len,
                                   float **query, size_t *dimension,
                                   size_t *k, int *distance_type) {
    if (!buf || !query || !dimension || !k || !distance_type) return GV_GRPC_ERROR_NULL;

    if (len < 12) return GV_GRPC_ERROR_CONFIG;

    *dimension = (size_t)gv_get_u32_be(buf);
    *k = (size_t)gv_get_u32_be(buf + 4);
    *distance_type = (int)gv_get_u32_be(buf + 8);

    size_t expected = gv_wire_span(12, *dimension, sizeof(float));
    if (*dimension == 0 || len < expected) return GV_GRPC_ERROR_CONFIG;

    *query = gv_alloc((*dimension) * sizeof(float));
    if (!*query) return GV_GRPC_ERROR_MEMORY;

    if (grpc_read_floats(buf + 12, *dimension, *query) != 0) {
        gv_free(*query);
        *query = NULL;
        return GV_GRPC_ERROR_CONFIG;
    }

    return GV_GRPC_OK;
}

int grpc_encode_add_request(const float *data, size_t dimension,
                                uint8_t *buf, size_t buf_size, size_t *out_len) {
    if (!data || !buf || !out_len) return GV_GRPC_ERROR_NULL;
    if (dimension > UINT32_MAX) return GV_GRPC_ERROR_CONFIG;

    size_t needed = gv_wire_span(4, dimension, sizeof(float));
    if (needed == SIZE_MAX || buf_size < needed) return GV_GRPC_ERROR_CONFIG;

    gv_put_u32_be(buf, (uint32_t)dimension);
    for (size_t i = 0; i < dimension; i++) {
        write_float_be(buf + 4 + i * 4, data[i]);
    }

    *out_len = needed;
    return GV_GRPC_OK;
}

int grpc_encode_ivfdisk_train_request(const float *data, size_t count, size_t dimension,
                                      uint8_t *buf, size_t buf_size, size_t *out_len) {
    if (!data || !buf || !out_len || count == 0 || dimension == 0) return GV_GRPC_ERROR_NULL;
    if (count > UINT32_MAX || dimension > UINT32_MAX) return GV_GRPC_ERROR_CONFIG;

    size_t total;
    if (__builtin_mul_overflow(count, dimension, &total)) return GV_GRPC_ERROR_CONFIG;
    size_t needed = gv_wire_span(8, total, sizeof(float));
    if (needed == SIZE_MAX || buf_size < needed) return GV_GRPC_ERROR_CONFIG;

    gv_put_u32_be(buf, (uint32_t)count);
    gv_put_u32_be(buf + 4, (uint32_t)dimension);
    for (size_t i = 0; i < total; i++) {
        write_float_be(buf + 8 + i * 4, data[i]);
    }
    *out_len = needed;
    return GV_GRPC_OK;
}

/**
 * @brief Send one request and read its status-or-payload response.
 * @return 0 when a RESPONSE frame arrived (caller releases @p msg), -1 otherwise.
 */
static int client_roundtrip(int fd, uint8_t type, uint32_t request_id,
                            const uint8_t *payload, size_t len, GV_GrpcMessage *msg) {
    memset(msg, 0, sizeof(*msg));
    GV_GrpcIo io = {NULL, fd, NULL, 0, NULL, 0};
    if (send_message(&io, type, request_id, payload, len) != 0) return -1;
    if (recv_message(fd, msg, 16 * 1024 * 1024) != 0) return -1;
    if (msg->msg_type != GV_MSG_RESPONSE || !msg->payload || msg->payload_len < 4) {
        grpc_wire_message_release(msg);
        return -1;
    }
    return 0;
}

/** @brief Connect and, when @p credential is set, authenticate the connection. */
static int client_connect(const char *host, uint16_t port, const char *credential,
                          uint32_t timeout_ms) {
    int fd = gv_net_connect(host, port, timeout_ms, timeout_ms);
    if (fd < 0 || !credential || !*credential) return fd;
    GV_GrpcMessage msg;
    if (client_roundtrip(fd, GV_MSG_AUTH, 0, (const uint8_t *)credential,
                         strlen(credential), &msg) != 0) {
        close(fd);
        return -1;
    }
    int ok = msg.payload_len == 4 && gv_get_u32_be(msg.payload) == 0;
    grpc_wire_message_release(&msg);
    if (!ok) {
        close(fd);
        return -1;
    }
    return fd;
}

int grpc_client_ivfdisk_train(const char *host, uint16_t port,
                              const float *data, size_t count, size_t dimension,
                              uint32_t timeout_ms) {
    if (!host || !data || count == 0 || dimension == 0) return -1;
    size_t total;
    if (__builtin_mul_overflow(count, dimension, &total)) return -1;
    size_t payload_cap = gv_wire_span(8, total, sizeof(float));
    if (payload_cap == SIZE_MAX || payload_cap > 16u * 1024u * 1024u - 5u) return -1;

    uint8_t *payload = (uint8_t *)gv_alloc(payload_cap);
    if (!payload) return -1;
    size_t payload_len = 0;
    if (grpc_encode_ivfdisk_train_request(data, count, dimension,
                                          payload, payload_cap, &payload_len) != 0) {
        gv_free(payload);
        return -1;
    }
    int fd = client_connect(host, port, NULL, timeout_ms);
    if (fd < 0) {
        gv_free(payload);
        return -1;
    }
    GV_GrpcMessage msg;
    int rc = client_roundtrip(fd, GV_MSG_IVFDISK_TRAIN, 1, payload, payload_len, &msg);
    gv_free(payload);
    close(fd);
    if (rc != 0) return -1;
    int32_t status = (int32_t)gv_get_u32_be(msg.payload);
    grpc_wire_message_release(&msg);
    return status == 0 ? 0 : -1;
}

int grpc_client_search_auth(const char *host, uint16_t port, const char *credential,
                            const float *query, size_t dimension, size_t k,
                            int distance_type, GV_GrpcSearchResponse *out,
                            uint32_t timeout_ms) {
    if (!host || !query || !out || dimension == 0 || k == 0) return -1;
    memset(out, 0, sizeof(*out));

    uint8_t payload[65536];
    size_t payload_len = 0;
    if (grpc_encode_search_request(query, dimension, k, distance_type,
                                   payload, sizeof(payload), &payload_len) != 0) {
        return -1;
    }
    int fd = client_connect(host, port, credential, timeout_ms);
    if (fd < 0) return -1;

    GV_GrpcMessage msg;
    int rc = client_roundtrip(fd, (uint8_t)(GV_MSG_SEARCH | GV_MSG_FLAG_WIDE_IDS), 1,
                              payload, payload_len, &msg);
    close(fd);
    if (rc != 0) return -1;

    uint32_t count = gv_get_u32_be(msg.payload);
    if ((int32_t)count < 0 || msg.payload_len < 4 + (size_t)count * 12) {
        grpc_wire_message_release(&msg);
        return -1;
    }

    out->count = count;
    if (count == 0) {
        grpc_wire_message_release(&msg);
        return 0;
    }

    out->indices = gv_alloc((size_t)count * sizeof(size_t));
    out->distances = gv_alloc((size_t)count * sizeof(float));
    if (!out->indices || !out->distances) {
        gv_free(out->indices);
        gv_free(out->distances);
        grpc_wire_message_release(&msg);
        memset(out, 0, sizeof(*out));
        return -1;
    }

    for (uint32_t i = 0; i < count; i++) {
        const uint8_t *p = msg.payload + 4 + (size_t)i * 12;
        uint64_t id = ((uint64_t)gv_get_u32_be(p) << 32) | gv_get_u32_be(p + 4);
        out->indices[i] = (size_t)id;
        out->distances[i] = read_float_be(p + 8);
    }
    grpc_wire_message_release(&msg);
    return (int)count;
}

int grpc_client_search(const char *host, uint16_t port,
                         const float *query, size_t dimension, size_t k,
                         int distance_type, GV_GrpcSearchResponse *out,
                         uint32_t timeout_ms) {
    return grpc_client_search_auth(host, port, NULL, query, dimension, k, distance_type,
                                   out, timeout_ms);
}

void grpc_search_response_free(GV_GrpcSearchResponse *resp) {
    if (!resp) return;
    gv_free(resp->indices);
    gv_free(resp->distances);
    resp->indices = NULL;
    resp->distances = NULL;
    resp->count = 0;
}

int grpc_decode_frame(const uint8_t *data, size_t len, size_t max_bytes, GV_GrpcMessage *msg) {
    if (!data || !msg) return GV_GRPC_ERROR_NULL;
    gv_grpc_payload_on_heap = 0;
    memset(msg, 0, sizeof(*msg));
    if (len < 9) return GV_GRPC_ERROR_CONFIG;

    msg->length = gv_get_u32_be(data);
    if (msg->length < 5 || msg->length > max_bytes) return GV_GRPC_ERROR_CONFIG;
    if (len - 4 < msg->length) return GV_GRPC_ERROR_CONFIG;

    msg->msg_type = data[4];
    msg->request_id = gv_get_u32_be(data + 5);
    msg->payload_len = msg->length - 5;
    if (msg->payload_len > 0) {
        msg->payload = (uint8_t *)gv_tls_alloc_or_heap(
            msg->payload_len, 1, &gv_grpc_payload_on_heap);
        if (!msg->payload) return GV_GRPC_ERROR_MEMORY;
        memcpy(msg->payload, data + 9, msg->payload_len);
    }
    return GV_GRPC_OK;
}

void grpc_message_free(GV_GrpcMessage *msg) {
    grpc_wire_message_release(msg);
}

int grpc_fuzz_dispatch_message(GV_GrpcServer *server, int response_fd,
                               const GV_GrpcMessage *msg) {
    if (!server || !msg) return GV_GRPC_ERROR_NULL;
    if (response_fd < 0) return GV_GRPC_ERROR_CONFIG;

    GV_ATOMIC_INC(&server->total_requests);
    GV_ATOMIC_ADD(&server->bytes_received, 4 + msg->length);
    GV_GrpcIo io = {server, response_fd, NULL, 0, NULL, 0};
    dispatch_message(&io, msg);
    return GV_GRPC_OK;
}

#endif /* _WIN32 */
