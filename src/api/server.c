/**
 * @file server.c
 * @brief HTTP REST API server implementation for GigaVector.
 */

#include "api/server.h"
#include "features/knowledge_graph.h"
#include "features/graph_db.h"
#include "core/memory.h"
#include "core/utils.h"
#include "admin/collections.h"
#include "api/rest_internal.h"
#include "api/txn_registry.h"
#include "security/crypto.h"
#include "security/auth.h"
#include "api/api_policy.h"
#include "api/admin_jobs.h"
#include "api/maintenance.h"
#include "core/log.h"
#include "storage/database.h"
#include "storage/db_internal.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include "core/compat.h"
#include <pthread.h>

#ifdef HAVE_MICROHTTPD
#include <microhttpd.h>
#ifdef _WIN32
#include <ws2tcpip.h>
#else
#include <netdb.h>
#endif
#endif


/**
 * @brief Connection info for POST data accumulation.
 */
typedef struct {
    char *data;
    size_t size;
    size_t capacity;
    char *query_string;
    int body_too_large;
    int rejected;
    int discard_body;     /**< Probe/OPTIONS routes: never buffer an upload. */
    int identified;
    GV_ApiPrincipal identity;
    GV_Server *server;
    struct MHD_Connection *connection;
    struct timespec start;
    int routed;           /**< The request ran; only its answer is left. */
    int lost;             /**< Its writes could not be made durable. */
    GV_HttpResponse *response;
} GV_ConnectionInfo;

/**
 * @brief Server internal state.
 */
struct GV_Server {
    GV_Database *db;
    GV_ServerConfig config;

#ifdef HAVE_MICROHTTPD
    struct MHD_Daemon *daemon;
#else
    void *daemon;
#endif

    int running;
    time_t start_time;

    uint64_t total_requests;
    uint64_t active_connections;
    uint64_t total_bytes_sent;
    uint64_t total_bytes_received;
    uint64_t error_count;
    pthread_mutex_t stats_mutex;
    pthread_cond_t settled_cond;
    size_t unsettled;     /**< Suspended requests whose writes the log still has to sync; guarded by stats_mutex. */
    int stopping;         /**< Suspend no more requests; guarded by stats_mutex. */

    GV_HandlerContext handler_ctx;

    GV_ApiPolicy *policy;
    GV_AdminJobs *jobs;
    GV_Maintenance *maintenance;
    size_t maintenance_sec;
    GV_ServerCollections collections;
};

static const GV_ServerConfig DEFAULT_CONFIG = {
    .port = 6969,
    .bind_address = "0.0.0.0",
    .thread_pool_size = 4,
    .max_connections = 100,
    .request_timeout_ms = 30000,
    .max_request_body_bytes = 10485760,
    .enable_cors = 0,
    .cors_origins = "*",
    .enable_logging = 1,
    .api_key = NULL,
    .max_requests_per_second = 0,
    .rate_limit_burst = 10,
    .data_dir = "./data",
    .allow_unauthenticated = 0,
    .per_ip_connection_limit = 32
};

/** @brief Reject or confine a request-supplied save path; symlinks are not resolved. See server.h. */
int server_confine_save_path(const char *base_dir, const char *rel_path,
                             char *out, size_t out_size) {
    if (!base_dir || base_dir[0] == '\0' || !out || out_size == 0) {
        return -1;
    }

    const char *rel = (rel_path && rel_path[0] != '\0') ? rel_path : "snapshot.gvdb";

    if (strpbrk(rel, "\r\n") || rel[0] == '/' || rel[0] == '\\' || rel[1] == ':') return -1;
    if (GV_PATH_BACKSLASH && strchr(rel, ':')) return -1;

    int base_len = snprintf(out, out_size, "%s", base_dir);
    if (base_len < 0 || (size_t)base_len >= out_size) return -1;
    size_t len = (size_t)base_len, n;
    char sep = '/';
    for (const char *p = rel; *p; p += n + (p[n] != '\0')) {
        n = strcspn(p, "/\\");
        if (n == 0 || (n == 1 && p[0] == '.')) continue;
        if (n == 2 && p[0] == '.' && p[1] == '.') return -1;
        if (GV_PATH_BACKSLASH && (p[n - 1] == '.' || p[n - 1] == ' ')) return -1;
        if (n + 1 >= out_size - len) return -1;
        out[len++] = sep;
        memcpy(out + len, p, n);
        len += n;
        out[len] = '\0';
        sep = p[n];
    }
    return len > (size_t)base_len ? 0 : -1;
}

/** @brief 1 when a component of @p rel names the directory of the collections. */
static int enters_collections(const char *rel) {
    static const char dir[] = "collections";
    for (const char *p = rel; p && *p;) {
        size_t n = strcspn(p, "/\\");
        if (n >= sizeof(dir) - 1 && strncasecmp(p, dir, sizeof(dir) - 1) == 0) return 1;
        p += n + (p[n] != '\0');
    }
    return 0;
}

int server_save_path(const GV_Database *db, const char *base_dir, const char *rel_path,
                     char *out, size_t out_size) {
    if (!db || enters_collections(rel_path) ||
        server_confine_save_path(base_dir, rel_path, out, out_size) != 0) {
        return -1;
    }
    return rest_is_side_file(db, out) ? -1 : 0;
}

void server_config_init(GV_ServerConfig *config) {
    if (!config) return;
    *config = DEFAULT_CONFIG;
}

const char *server_error_string(int error) {
    switch (error) {
        case GV_SERVER_OK:
            return "Success";
        case GV_SERVER_ERROR_NULL_POINTER:
            return "Null pointer argument";
        case GV_SERVER_ERROR_INVALID_CONFIG:
            return "Invalid configuration";
        case GV_SERVER_ERROR_ALREADY_RUNNING:
            return "Server is already running";
        case GV_SERVER_ERROR_NOT_RUNNING:
            return "Server is not running";
        case GV_SERVER_ERROR_START_FAILED:
            return "Failed to start server";
        case GV_SERVER_ERROR_MEMORY:
            return "Memory allocation failed";
        case GV_SERVER_ERROR_BIND_FAILED:
            return "Failed to bind to address/port";
        default:
            return "Unknown error";
    }
}

#ifdef HAVE_MICROHTTPD

static GV_HttpMethod parse_method(const char *method) {
    if (!method) return GV_HTTP_UNKNOWN;
    if (strcmp(method, "GET") == 0) return GV_HTTP_GET;
    if (strcmp(method, "POST") == 0) return GV_HTTP_POST;
    if (strcmp(method, "PUT") == 0) return GV_HTTP_PUT;
    if (strcmp(method, "DELETE") == 0) return GV_HTTP_DELETE;
    if (strcmp(method, "OPTIONS") == 0) return GV_HTTP_OPTIONS;
    if (strcmp(method, "HEAD") == 0) return GV_HTTP_HEAD;
    return GV_HTTP_UNKNOWN;
}

/** @brief Free per-request accumulation state. */
static void request_completed_callback(void *cls,
                                        struct MHD_Connection *connection,
                                        void **con_cls,
                                        enum MHD_RequestTerminationCode toe) {
    (void)cls;
    (void)connection;
    (void)toe;

    GV_ConnectionInfo *con_info = *con_cls;
    if (con_info) {
        gv_free(con_info->data);
        gv_free(con_info->query_string);
        rest_response_free(con_info->response);
        gv_free(con_info);
    }
    *con_cls = NULL;
}

/** @brief Percent-decode @p s in place; %00 becomes 0x01, so it cannot cut a path or an id short. */
static size_t unescape_callback(void *cls, struct MHD_Connection *connection, char *s) {
    (void)cls;
    (void)connection;
    size_t w = 0;
    for (const char *r = s; *r; r++) {
        int hi = *r == '%' ? rest_hex_digit(r[1]) : -1;
        int lo = hi >= 0 ? rest_hex_digit(r[2]) : -1;
        if (lo < 0) {
            s[w++] = *r;
            continue;
        }
        int v = hi << 4 | lo;
        s[w++] = v ? (char)v : '\x01';
        r += 2;
    }
    s[w] = '\0';
    return w;
}

/** @brief Track open TCP connections for server_get_stats(). */
static void connection_notify_callback(void *cls, struct MHD_Connection *connection,
                                       void **socket_context,
                                       enum MHD_ConnectionNotificationCode toe) {
    (void)connection;
    (void)socket_context;
    GV_Server *server = (GV_Server *)cls;
    pthread_mutex_lock(&server->stats_mutex);
    if (toe == MHD_CONNECTION_NOTIFY_STARTED) {
        server->active_connections++;
    } else if (server->active_connections > 0) {
        server->active_connections--;
    }
    pthread_mutex_unlock(&server->stats_mutex);
}

/** @brief 1 when @p origin appears in the comma-separated @p list. */
static int origin_listed(const char *list, const char *origin) {
    size_t olen = strlen(origin);
    for (const char *p = list; *p;) {
        while (*p == ' ' || *p == ',') p++;
        const char *e = p;
        while (*e && *e != ',' && *e != ' ') e++;
        if ((size_t)(e - p) == olen && strncmp(p, origin, olen) == 0) return 1;
        p = e;
    }
    return 0;
}

/** @brief Add CORS headers, echoing the request Origin when it is allowlisted. */
static void add_cors_headers(struct MHD_Response *response, const GV_Server *server,
                             struct MHD_Connection *connection) {
    if (!server->config.enable_cors) return;
    const char *allowed = server->config.cors_origins;
    if (!allowed || allowed[0] == '\0') return;
    const char *origin = MHD_lookup_connection_value(connection, MHD_HEADER_KIND, "Origin");
    if (strcmp(allowed, "*") == 0) {
        MHD_add_response_header(response, "Access-Control-Allow-Origin", "*");
    } else if (origin && origin_listed(allowed, origin)) {
        MHD_add_response_header(response, "Access-Control-Allow-Origin", origin);
        MHD_add_response_header(response, "Vary", "Origin");
    } else {
        return;
    }
    MHD_add_response_header(response, "Access-Control-Allow-Methods",
                            "GET, POST, PUT, DELETE, OPTIONS");
    MHD_add_response_header(response, "Access-Control-Allow-Headers",
                            "Content-Type, Authorization, X-API-Key");
    MHD_add_response_header(response, "Access-Control-Max-Age", "86400");
}

static const char *extract_credential(struct MHD_Connection *connection) {
    const char *auth = MHD_lookup_connection_value(connection, MHD_HEADER_KIND, "X-API-Key");
    if (!auth) {
        auth = MHD_lookup_connection_value(connection, MHD_HEADER_KIND, "Authorization");
        if (auth && strncmp(auth, "Bearer ", 7) == 0) {
            auth += 7;
        } else {
            auth = NULL;
        }
    }
    return auth;
}

/** @brief Queue a static JSON body with CORS headers and the given status. */
static enum MHD_Result queue_static_json(const GV_Server *server, struct MHD_Connection *connection,
                                         unsigned int code, const char *json) {
    struct MHD_Response *response = MHD_create_response_from_buffer(
        strlen(json), (void *)json, MHD_RESPMEM_PERSISTENT);
    if (!response) return MHD_NO;
    MHD_add_response_header(response, "Content-Type", "application/json");
    add_cors_headers(response, server, connection);
    enum MHD_Result ret = MHD_queue_response(connection, code, response);
    MHD_destroy_response(response);
    return ret;
}

/** @brief Count a request rejected before routing and queue its static error. */
static enum MHD_Result reject_request(GV_Server *server, struct MHD_Connection *connection,
                                      unsigned int code, const char *json) {
    pthread_mutex_lock(&server->stats_mutex);
    server->total_requests++;
    server->error_count++;
    pthread_mutex_unlock(&server->stats_mutex);
    return queue_static_json(server, connection, code, json);
}

/**
 * @brief Rate-limit, authenticate, authorize and size-check a request before its body is read.
 * @return MHD_YES with *rejected = 0 when the request may proceed.
 */
static enum MHD_Result admit_request(GV_Server *server, struct MHD_Connection *connection,
                                     const char *url, const char *method,
                                     GV_ConnectionInfo *con_info, int *rejected) {
    *rejected = 1;
    GV_HttpMethod m = parse_method(method);
    GV_RestMatch match;
    rest_match(url, m, &match);
    uint32_t required = rest_match_permission(&match, m);
    int any = match.route && (match.route->flags & GV_ROUTE_ANY);
    int probe = required == 0;

    if (!probe) {
        const union MHD_ConnectionInfo *ci =
            MHD_get_connection_info(connection, MHD_CONNECTION_INFO_CLIENT_ADDRESS);
        const char *xff = MHD_lookup_connection_value(connection, MHD_HEADER_KIND,
                                                      "X-Forwarded-For");
        uint64_t key = api_policy_client_key(server->policy, ci ? ci->client_addr : NULL, xff);
        if (api_policy_rate_limit(server->policy, key) != GV_API_ALLOW) {
            return reject_request(server, connection, GV_HTTP_429_TOO_MANY_REQUESTS,
                                  "{\"error\":\"rate limit exceeded\"}");
        }

        if (api_policy_authenticate(server->policy, extract_credential(connection), &con_info->identity) !=
            GV_API_ALLOW) {
            return reject_request(server, connection, MHD_HTTP_UNAUTHORIZED,
                                  "{\"error\":\"Unauthorized\",\"message\":\"Invalid or missing API key\"}");
        }
        const char *resource = match.resource[0] ? match.resource : server->config.rbac_namespace;
        GV_ApiDecision d = any ? GV_API_ALLOW
                               : api_policy_authorize_ns(server->policy, &con_info->identity, required, resource);
        if (d == GV_API_READ_ONLY) {
            return reject_request(server, connection, GV_HTTP_403_FORBIDDEN,
                                  "{\"error\":\"read_only\",\"message\":\"Server is in read-only mode\"}");
        }
        if (d != GV_API_ALLOW) {
            return reject_request(server, connection, GV_HTTP_403_FORBIDDEN,
                                  "{\"error\":\"Forbidden\",\"message\":\"Credential lacks the required scope\"}");
        }
        con_info->identified = 1;
    }

    const char *cl = MHD_lookup_connection_value(connection, MHD_HEADER_KIND, "Content-Length");
    if (cl) {
        char *end = NULL;
        unsigned long long n = strtoull(cl, &end, 10);
        if (end == cl || *end != '\0' || n > (unsigned long long)server->config.max_request_body_bytes ||
            (probe && n > 0)) {
            return reject_request(server, connection, GV_HTTP_413_PAYLOAD_TOO_LARGE,
                                  "{\"error\":\"Payload Too Large\",\"message\":\"Request body exceeds max_request_body_bytes\"}");
        }
        if (n > 0) {
            con_info->data = gv_alloc((size_t)n + 1);
            if (!con_info->data) return MHD_NO;
            con_info->capacity = (size_t)n;
        }
    }
    con_info->discard_body = probe;
    *rejected = 0;
    return MHD_YES;
}

typedef struct {
    char *buf;
    size_t len;
    size_t cap;
    unsigned int error; /**< status to answer instead, or 0 */
} QsBuilder;

/** @brief Append @p s, percent-encoding all but RFC 3986 unreserved bytes unless @p raw; 0, or -1 with b->error set. */
static int qs_append(QsBuilder *b, const char *s, int raw) {
    static const char hex[] = "0123456789ABCDEF";
    for (const unsigned char *c = (const unsigned char *)s; *c; c++) {
        if (b->len + 4 > b->cap) {
            size_t nc = b->cap ? b->cap * 2 : 256;
            char *nb = nc > 65536 ? NULL : (char *)gv_realloc(b->buf, nc);
            if (!nb) {
                b->error = nc > 65536 ? GV_HTTP_414_URI_TOO_LONG : GV_HTTP_500_INTERNAL_ERROR;
                return -1;
            }
            b->buf = nb;
            b->cap = nc;
        }
        if (raw || (*c >= 'A' && *c <= 'Z') || (*c >= 'a' && *c <= 'z') ||
            (*c >= '0' && *c <= '9') || *c == '-' || *c == '_' || *c == '.' || *c == '~') {
            b->buf[b->len++] = (char)*c;
        } else {
            b->buf[b->len++] = '%';
            b->buf[b->len++] = hex[*c >> 4];
            b->buf[b->len++] = hex[*c & 15];
        }
    }
    return 0;
}

static enum MHD_Result qs_collect(void *cls, enum MHD_ValueKind kind,
                                  const char *key, const char *value) {
    (void)kind;
    QsBuilder *b = (QsBuilder *)cls;
    if (!key) return MHD_YES;
    if ((b->len > 0 && qs_append(b, "&", 1) != 0) || qs_append(b, key, 0) != 0 ||
        (value && (qs_append(b, "=", 1) != 0 || qs_append(b, value, 0) != 0))) {
        return MHD_NO;
    }
    return MHD_YES;
}

/** @brief Wrap a handler body for MHD without copying; MHD frees it with gv_free. */
static struct MHD_Response *response_from_handler_body(GV_HttpResponse *http_response) {
#if defined(MHD_VERSION) && MHD_VERSION >= 0x00097302
    struct MHD_Response *r = MHD_create_response_from_buffer_with_free_callback(
        http_response->body_length, http_response->body, gv_free);
    if (r) http_response->body = NULL;
    return r;
#else
    return MHD_create_response_from_buffer(http_response->body_length, http_response->body,
                                           MHD_RESPMEM_MUST_COPY);
#endif
}

/** @brief Count, log and queue the answer of a request that ran and whose writes are settled. */
static enum MHD_Result answer_routed(GV_Server *server, struct MHD_Connection *connection, const char *url,
                                     const char *method, GV_ConnectionInfo *con_info) {
    if (con_info->lost) {
        rest_response_free(con_info->response);
        con_info->response = rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "not_durable",
                                                 "The write could not be made durable");
    }
    GV_HttpResponse *http_response = con_info->response;
    pthread_mutex_lock(&server->stats_mutex);
    server->total_requests++;
    if (!http_response || http_response->status >= 400) {
        server->error_count++;
    }
    pthread_mutex_unlock(&server->stats_mutex);

    if (server->config.enable_logging) {
        int log_status = http_response ? (int)http_response->status : 500;
        size_t log_bytes = (http_response && http_response->body) ? http_response->body_length : 0;
        char esc_url[1024];
        gv_json_escape(esc_url, sizeof(esc_url), url);
        fprintf(stderr,
                "{\"ts\":%lld,\"method\":\"%s\",\"path\":\"%s\",\"status\":%d,"
                "\"latency_ms\":%.3f,\"bytes\":%zu}\n",
                (long long)time(NULL), method ? method : "", esc_url, log_status,
                rest_elapsed_ms(&con_info->start), log_bytes);
    }

    struct MHD_Response *mhd_response = NULL;
    unsigned int status_code = GV_HTTP_500_INTERNAL_ERROR;

    if (http_response && http_response->body) {
        size_t sent = http_response->body_length;
        mhd_response = response_from_handler_body(http_response);
        if (mhd_response) {
            status_code = http_response->status;
            pthread_mutex_lock(&server->stats_mutex);
            server->total_bytes_sent += sent;
            pthread_mutex_unlock(&server->stats_mutex);
        }
    }
    if (!mhd_response) {
        static const char error[] = "{\"error\":\"Internal server error\"}";
        status_code = GV_HTTP_500_INTERNAL_ERROR;
        mhd_response = MHD_create_response_from_buffer(
            sizeof(error) - 1, (void *)error, MHD_RESPMEM_PERSISTENT);
    }

    MHD_add_response_header(mhd_response, "Content-Type",
                            http_response && http_response->content_type ?
                            http_response->content_type : "application/json");
    add_cors_headers(mhd_response, server, connection);

    enum MHD_Result ret = MHD_queue_response(connection, status_code, mhd_response);
    MHD_destroy_response(mhd_response);

    return ret;
}

/** @brief Count a request about to be suspended; 0 when it has to wait itself: the server stops, or serves nobody else. */
static int server_expect_settled(GV_Server *server) {
    pthread_mutex_lock(&server->stats_mutex);
    int ok = !server->stopping && server->active_connections > 1;
    if (ok) server->unsettled++;
    pthread_mutex_unlock(&server->stats_mutex);
    return ok;
}

/** @brief The log settled the writes of @p arg, a suspended request: let it be answered. */
static void request_settled(void *arg, int rc) {
    GV_ConnectionInfo *con_info = (GV_ConnectionInfo *)arg;
    GV_Server *server = con_info->server;
    con_info->lost = rc != 0;
    MHD_resume_connection(con_info->connection);
    pthread_mutex_lock(&server->stats_mutex);
    if (--server->unsettled == 0) pthread_cond_signal(&server->settled_cond);
    pthread_mutex_unlock(&server->stats_mutex);
}

static enum MHD_Result answer_to_connection(void *cls,
                                             struct MHD_Connection *connection,
                                             const char *url,
                                             const char *method,
                                             const char *version,
                                             const char *upload_data,
                                             size_t *upload_data_size,
                                             void **con_cls) {
    (void)version;

    GV_Server *server = (GV_Server *)cls;
    GV_ConnectionInfo *con_info;

    if (*con_cls == NULL) {
        con_info = gv_calloc(1, sizeof(GV_ConnectionInfo));
        if (!con_info) {
            return MHD_NO;
        }
        *con_cls = con_info;
        if (strcmp(method, "OPTIONS") == 0) {
            con_info->discard_body = 1;
            return MHD_YES;
        }
        int rejected = 0;
        enum MHD_Result r = admit_request(server, connection, url, method, con_info, &rejected);
        con_info->rejected = rejected;
        return r;
    }

    con_info = *con_cls;
    if (con_info->routed) return answer_routed(server, connection, url, method, con_info);
    if (con_info->rejected) {
        *upload_data_size = 0;
        return MHD_YES;
    }

    if (*upload_data_size != 0) {
        size_t new_size;
        if (con_info->discard_body) {
            *upload_data_size = 0;
            return MHD_YES;
        }
        if (con_info->body_too_large ||
            __builtin_add_overflow(con_info->size, *upload_data_size, &new_size) ||
            new_size > server->config.max_request_body_bytes) {
            con_info->body_too_large = 1;
            *upload_data_size = 0;
            return MHD_YES;
        }

        if (new_size > con_info->capacity) {
            size_t new_cap = con_info->capacity == 0 ? 4096 : con_info->capacity * 2;
            while (new_cap < new_size) new_cap *= 2;
            if (new_cap > server->config.max_request_body_bytes) {
                new_cap = server->config.max_request_body_bytes;
            }
            char *new_data = gv_realloc(con_info->data, new_cap + 1);
            if (!new_data) {
                return MHD_NO;
            }
            con_info->data = new_data;
            con_info->capacity = new_cap;
        }

        memcpy(con_info->data + con_info->size, upload_data, *upload_data_size);
        con_info->size = new_size;
        con_info->data[con_info->size] = '\0';

        pthread_mutex_lock(&server->stats_mutex);
        server->total_bytes_received += *upload_data_size;
        pthread_mutex_unlock(&server->stats_mutex);

        *upload_data_size = 0;
        return MHD_YES;
    }

    if (strcmp(method, "OPTIONS") == 0) {
        struct MHD_Response *response = MHD_create_response_from_buffer(0, "", MHD_RESPMEM_PERSISTENT);
        add_cors_headers(response, server, connection);
        enum MHD_Result ret = MHD_queue_response(connection, MHD_HTTP_NO_CONTENT, response);
        MHD_destroy_response(response);
        return ret;
    }

    if (con_info->body_too_large) {
        return reject_request(server, connection, GV_HTTP_413_PAYLOAD_TOO_LARGE,
            "{\"error\":\"Payload Too Large\",\"message\":\"Request body exceeds max_request_body_bytes\"}");
    }
    if (con_info->data) {
        con_info->data[con_info->size] = '\0';
    }

    GV_HttpRequest request = {
        .method = parse_method(method),
        .url = url,
        .query_string = NULL,
        .body = con_info->data,
        .body_length = con_info->size,
        .content_type = MHD_lookup_connection_value(connection, MHD_HEADER_KIND, "Content-Type"),
        .authorization = MHD_lookup_connection_value(connection, MHD_HEADER_KIND, "Authorization"),
        .principal = con_info->identified ? con_info->identity.subject : NULL,
        .identity = con_info->identified ? &con_info->identity : NULL,
        .url_is_path = 1
    };

    {
        QsBuilder qb = {NULL, 0, 0, 0};
        MHD_get_connection_values(connection, MHD_GET_ARGUMENT_KIND,
                                  qs_collect, &qb);
        if (qb.error) {
            gv_free(qb.buf);
            return reject_request(server, connection, qb.error,
                                  qb.error == GV_HTTP_414_URI_TOO_LONG
                                      ? "{\"error\":\"URI Too Long\",\"message\":\"Query string is too long; send the options in a POST body\"}"
                                      : "{\"error\":\"Internal server error\"}");
        }
        if (qb.buf && qb.len > 0) {
            qb.buf[qb.len] = '\0';
            con_info->query_string = qb.buf;
            request.query_string = qb.buf;
        } else {
            gv_free(qb.buf);
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &con_info->start);
    db_wal_batch_begin();
    con_info->response = rest_route(&server->handler_ctx, &request);
    con_info->routed = 1;
    con_info->server = server;
    con_info->connection = connection;
    if (db_wal_batch_owes() && server_expect_settled(server)) {
        MHD_suspend_connection(connection);
        int rc = db_wal_batch_end_later(request_settled, con_info);
        if (rc != 1) request_settled(con_info, rc);
        return MHD_YES;
    }
    con_info->lost = db_wal_batch_end() != 0;
    return answer_routed(server, connection, url, method, con_info);
}

#endif

int server_set_graphs(GV_Server *server, struct GV_KnowledgeGraph *kg,
                      struct GV_GraphDB *graph) {
    if (!server) return -1;
    server->handler_ctx.kg = kg;
    server->handler_ctx.graph = graph;
    return 0;
}

/** @brief Prepare a collection's database after it opened; 0 or -1. */
static int server_attach_collection(GV_Database *db, const GV_CollectionSpec *spec, void *ctx) {
    const GV_Server *server = (const GV_Server *)ctx;
    if (server->collections.wal_bytes) db_set_wal_compaction_threshold(db, server->collections.wal_bytes);
    if (server->collections.deleted_ratio > 0) db_set_deleted_ratio_threshold(db, server->collections.deleted_ratio);
    return spec->text_field[0] ? rest_text_enable(db, spec->text_field) : 0;
}

int server_set_collections(GV_Server *server, const GV_ServerCollections *config) {
    if (!server || server->running || !config || !config->dir || server->handler_ctx.collections) return -1;
    server->collections = *config;
    server->collections.dir = NULL;
    GV_CollectionsConfig cc = {config->max_open, server_attach_collection, server};
    server->handler_ctx.collections = collections_create(config->dir, &cc);
    return server->handler_ctx.collections ? 0 : -1;
}

int server_set_text_field(GV_Server *server, const char *field) {
    if (!server || server->running || !field || !field[0]) return -1;
    return rest_text_enable(server->db, field);
}

int server_set_backup_dir(GV_Server *server, const char *dir) {
    if (!server || server->running) return -1;
    server->handler_ctx.backup_dir = dir;
    return 0;
}

int server_set_admin_key(GV_Server *server, const char *key) {
    if (!server || server->running) return -1;
    api_policy_set_admin_key(server->policy, key);
    return 0;
}

int server_set_maintenance(GV_Server *server, size_t interval_sec) {
    if (!server || server->running) return -1;
    server->maintenance_sec = interval_sec;
    return 0;
}

/** @brief Translate the REST config into the shared policy config. */
static void server_policy_config(const GV_ServerConfig *cfg, GV_ApiPolicyConfig *out) {
    memset(out, 0, sizeof(*out));
    out->api_key = cfg->api_key;
    out->auth_manager = cfg->auth_manager;
    out->rbac = cfg->rbac;
    out->quota = cfg->quota;
    out->allow_unauthenticated = cfg->allow_unauthenticated;
    out->read_only = cfg->read_only;
    out->max_requests_per_second = cfg->max_requests_per_second;
    out->rate_limit_burst = cfg->rate_limit_burst;
    out->trusted_proxies = cfg->trusted_proxies;
    out->rbac_namespace = cfg->rbac_namespace;
}

GV_Server *server_create(GV_Database *db, const GV_ServerConfig *config) {
    if (!db) {
        return NULL;
    }

    GV_Server *server = gv_calloc(1, sizeof(GV_Server));
    if (!server) {
        return NULL;
    }

    server->db = db;
    server->config = config ? *config : DEFAULT_CONFIG;
    server->running = 0;
    server->daemon = NULL;
    if (server->config.max_request_body_bytes == 0) {
        server->config.max_request_body_bytes = DEFAULT_CONFIG.max_request_body_bytes;
    }

    if (pthread_mutex_init(&server->stats_mutex, NULL) != 0) {
        gv_free(server);
        return NULL;
    }
    pthread_cond_init(&server->settled_cond, NULL);

    GV_ApiPolicyConfig pc;
    server_policy_config(&server->config, &pc);
    server->policy = api_policy_create(&pc);
    if (!server->policy) {
        pthread_cond_destroy(&server->settled_cond);
        pthread_mutex_destroy(&server->stats_mutex);
        gv_free(server);
        return NULL;
    }

    server->handler_ctx.db = db;
    server->handler_ctx.config = &server->config;
    server->handler_ctx.kg = NULL;
    server->handler_ctx.graph = NULL;
    server->handler_ctx.policy = server->policy;
    server->handler_ctx.txn_registry = txn_registry_create();

    return server;
}

#ifdef HAVE_MICROHTTPD
static void server_maintain_collection(GV_Collection *col, void *ctx) {
    (void)ctx;
    if (db_compact(collection_db(col)) != 0) {
        GV_LOG_ERROR("maintenance: compaction of collection %s failed", collection_spec(col)->name);
    }
}

/** @brief One maintenance pass over the served databases. */
static void server_maintain(void *ctx) {
    GV_Server *server = (GV_Server *)ctx;
    if (db_compact(server->db) != 0) GV_LOG_ERROR("maintenance: compaction failed");
    collections_each_open(server->handler_ctx.collections, server_maintain_collection, NULL);
}

/**
 * @brief Resolve config.bind_address (numeric IPv4/IPv6) into @p out.
 * @return 1 for a specific address, 0 for all interfaces, -1 when invalid.
 */
static int server_resolve_bind(const GV_ServerConfig *cfg, struct sockaddr_storage *out) {
    const char *addr = cfg->bind_address;
    if (addr == NULL || addr[0] == '\0' || strcmp(addr, "0.0.0.0") == 0) {
        return 0;
    }
    char port[8];
    snprintf(port, sizeof(port), "%u", (unsigned)cfg->port);
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_NUMERICHOST | AI_NUMERICSERV | AI_PASSIVE;
    if (getaddrinfo(addr, port, &hints, &res) != 0 || res == NULL) {
        return -1;
    }
    int ok = res->ai_addrlen <= sizeof(*out);
    if (ok) {
        memset(out, 0, sizeof(*out));
        memcpy(out, res->ai_addr, res->ai_addrlen);
    }
    freeaddrinfo(res);
    return ok ? 1 : -1;
}
#endif

int server_start(GV_Server *server) {
    if (!server) {
        return GV_SERVER_ERROR_NULL_POINTER;
    }

    if (server->running) {
        return GV_SERVER_ERROR_ALREADY_RUNNING;
    }

#ifdef HAVE_MICROHTTPD
#ifndef MHD_USE_TLS
#define MHD_USE_TLS MHD_USE_SSL
#endif
    unsigned int flags = MHD_USE_INTERNAL_POLLING_THREAD | MHD_ALLOW_SUSPEND_RESUME;
    if (MHD_is_feature_supported(MHD_FEATURE_EPOLL) == MHD_YES) flags |= MHD_USE_EPOLL;

    if ((server->config.tls_cert_pem != NULL) != (server->config.tls_key_pem != NULL)) {
        fprintf(stderr, "[GV_Server] Error: both tls_cert_pem and tls_key_pem are required for HTTPS\n");
        return GV_SERVER_ERROR_START_FAILED;
    }
    int use_tls = (server->config.tls_cert_pem != NULL && server->config.tls_key_pem != NULL);

    struct sockaddr_storage bind_ss;
    int bind_rc = server_resolve_bind(&server->config, &bind_ss);
    if (bind_rc < 0) {
        fprintf(stderr, "[GV_Server] Error: bind_address must be a numeric IPv4/IPv6 address\n");
        return GV_SERVER_ERROR_INVALID_CONFIG;
    }
    if (bind_rc == 1 && bind_ss.ss_family == AF_INET6) {
        flags |= MHD_USE_IPv6;
    }
    const struct sockaddr *bind_sa = bind_rc == 1 ? (const struct sockaddr *)&bind_ss : NULL;
    server->jobs = admin_jobs_create(0);
    if (!server->jobs) {
        return GV_SERVER_ERROR_START_FAILED;
    }
    server->handler_ctx.jobs = server->jobs;

    unsigned int timeout_s = (unsigned int)(server->config.request_timeout_ms / 1000);
    if (timeout_s == 0) timeout_s = 1;
    unsigned int per_ip = (unsigned int)server->config.per_ip_connection_limit;
    struct MHD_OptionItem tls_opts[] = {
        {MHD_OPTION_HTTPS_MEM_CERT, 0, (void *)server->config.tls_cert_pem},
        {MHD_OPTION_HTTPS_MEM_KEY, 0, (void *)server->config.tls_key_pem},
        {MHD_OPTION_END, 0, NULL}
    };
    if (use_tls) {
        flags |= MHD_USE_TLS;
    }
    server->daemon = MHD_start_daemon(
        flags,
        server->config.port,
        NULL, NULL,
        &answer_to_connection, server,
        MHD_OPTION_NOTIFY_COMPLETED, request_completed_callback, NULL,
        MHD_OPTION_NOTIFY_CONNECTION, connection_notify_callback, server,
        MHD_OPTION_UNESCAPE_CALLBACK, unescape_callback, NULL,
        MHD_OPTION_CONNECTION_TIMEOUT, timeout_s,
        MHD_OPTION_CONNECTION_LIMIT, (unsigned int)server->config.max_connections,
        MHD_OPTION_PER_IP_CONNECTION_LIMIT, per_ip,
        MHD_OPTION_CONNECTION_MEMORY_LIMIT, (size_t)(64 * 1024),
        MHD_OPTION_THREAD_POOL_SIZE, (unsigned int)server->config.thread_pool_size,
        MHD_OPTION_SOCK_ADDR, bind_sa,
        MHD_OPTION_ARRAY, use_tls ? tls_opts : &tls_opts[2],
        MHD_OPTION_END);

    if (!server->daemon) {
        server->handler_ctx.jobs = NULL;
        admin_jobs_destroy(server->jobs);
        server->jobs = NULL;
        return GV_SERVER_ERROR_START_FAILED;
    }

    if (!api_policy_has_credentials(server->policy) && !server->config.allow_unauthenticated) {
        fprintf(stderr, "[GV_Server] WARNING: no api_key/auth_manager configured - only "
                        "/health, /livez and /readyz are reachable (fail closed).\n");
    }

    if (server->maintenance_sec > 0) {
        server->maintenance = maintenance_start(server->maintenance_sec, server_maintain, server);
        if (!server->maintenance) GV_LOG_ERROR("maintenance thread did not start; deleted rows are not reclaimed");
    }

    server->running = 1;
    server->start_time = time(NULL);

    if (server->config.enable_logging) {
        fprintf(stderr, "[GV_Server] Started on port %u (%s)\n",
                server->config.port, use_tls ? "https" : "http");
    }

    return GV_SERVER_OK;
#else
    (void)server;
    fprintf(stderr, "[GV_Server] Error: libmicrohttpd not available\n");
    return GV_SERVER_ERROR_START_FAILED;
#endif
}

int server_stop(GV_Server *server) {
    if (!server) {
        return GV_SERVER_ERROR_NULL_POINTER;
    }

    if (!server->running) {
        return GV_SERVER_ERROR_NOT_RUNNING;
    }

#ifdef HAVE_MICROHTTPD
    if (server->daemon) {
        pthread_mutex_lock(&server->stats_mutex);
        server->stopping = 1;
        while (server->unsettled > 0) pthread_cond_wait(&server->settled_cond, &server->stats_mutex);
        pthread_mutex_unlock(&server->stats_mutex);
        MHD_stop_daemon(server->daemon);
        server->stopping = 0;
        server->daemon = NULL;
    }
#endif

    server->running = 0;
    maintenance_stop(server->maintenance);
    server->maintenance = NULL;
    server->handler_ctx.jobs = NULL;
    admin_jobs_destroy(server->jobs);
    server->jobs = NULL;

    if (server->config.enable_logging) {
        fprintf(stderr, "[GV_Server] Stopped\n");
    }

    return GV_SERVER_OK;
}

void server_destroy(GV_Server *server) {
    if (!server) {
        return;
    }

    if (server->running) {
        server_stop(server);
    }

    txn_registry_destroy(server->handler_ctx.txn_registry);
    collections_destroy(server->handler_ctx.collections);
    api_policy_destroy(server->policy);

    pthread_cond_destroy(&server->settled_cond);
    pthread_mutex_destroy(&server->stats_mutex);
    gv_free(server);
}

int server_is_running(const GV_Server *server) {
    if (!server) {
        return -1;
    }
    return server->running;
}

int server_get_stats(const GV_Server *server, GV_ServerStats *stats) {
    if (!server || !stats) {
        return GV_SERVER_ERROR_NULL_POINTER;
    }

    pthread_mutex_lock((pthread_mutex_t *)&server->stats_mutex);

    stats->total_requests = server->total_requests;
    stats->active_connections = server->active_connections;
    stats->total_bytes_sent = server->total_bytes_sent;
    stats->total_bytes_received = server->total_bytes_received;
    stats->error_count = server->error_count;

    if (server->running && server->start_time > 0) {
        time_t uptime = time(NULL) - server->start_time;
        if (uptime > 0) {
            stats->requests_per_second = server->total_requests / uptime;
        } else {
            stats->requests_per_second = 0;
        }
    } else {
        stats->requests_per_second = 0;
    }

    pthread_mutex_unlock((pthread_mutex_t *)&server->stats_mutex);

    return GV_SERVER_OK;
}

uint16_t server_get_port(const GV_Server *server) {
    if (!server || !server->running) {
        return 0;
    }
    return server->config.port;
}
