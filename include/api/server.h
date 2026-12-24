#ifndef GIGAVECTOR_GV_SERVER_H
#define GIGAVECTOR_GV_SERVER_H

#include <stddef.h>
#include <stdint.h>

#include "storage/database.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file server.h
 * @brief HTTP REST API server for GigaVector.
 *
 * This module provides an embedded HTTP server using libmicrohttpd
 * for exposing GigaVector database operations via a REST API.
 */

/**
 * @brief Server error codes.
 */
typedef enum {
    GV_SERVER_OK = 0,
    GV_SERVER_ERROR_NULL_POINTER = -1,
    GV_SERVER_ERROR_INVALID_CONFIG = -2,
    GV_SERVER_ERROR_ALREADY_RUNNING = -3,
    GV_SERVER_ERROR_NOT_RUNNING = -4,
    GV_SERVER_ERROR_START_FAILED = -5,
    GV_SERVER_ERROR_MEMORY = -6,
    GV_SERVER_ERROR_BIND_FAILED = -7
} GV_ServerError;

/**
 * @brief HTTP method types.
 */
typedef enum {
    GV_HTTP_GET = 0,
    GV_HTTP_POST = 1,
    GV_HTTP_PUT = 2,
    GV_HTTP_DELETE = 3,
    GV_HTTP_OPTIONS = 4,
    GV_HTTP_HEAD = 5,
    GV_HTTP_UNKNOWN = 6     /**< Any other method; answered with 405. */
} GV_HttpMethod;

/**
 * @brief HTTP status codes.
 */
typedef enum {
    GV_HTTP_200_OK = 200,
    GV_HTTP_201_CREATED = 201,
    GV_HTTP_202_ACCEPTED = 202,
    GV_HTTP_204_NO_CONTENT = 204,
    GV_HTTP_400_BAD_REQUEST = 400,
    GV_HTTP_401_UNAUTHORIZED = 401,
    GV_HTTP_403_FORBIDDEN = 403,
    GV_HTTP_404_NOT_FOUND = 404,
    GV_HTTP_405_METHOD_NOT_ALLOWED = 405,
    GV_HTTP_409_CONFLICT = 409,
    GV_HTTP_413_PAYLOAD_TOO_LARGE = 413,
    GV_HTTP_414_URI_TOO_LONG = 414,
    GV_HTTP_429_TOO_MANY_REQUESTS = 429,
    GV_HTTP_500_INTERNAL_ERROR = 500,
    GV_HTTP_503_SERVICE_UNAVAILABLE = 503
} GV_HttpStatus;

/**
 * @brief Server configuration.
 */
typedef struct {
    uint16_t port;                     /**< Port to listen on (default: 6969). */
    const char *bind_address;          /**< Address to bind to (default: "0.0.0.0"). */
    size_t thread_pool_size;           /**< Number of worker threads (default: 4). */
    size_t max_connections;            /**< Maximum concurrent connections (default: 100). */
    size_t request_timeout_ms;         /**< Request timeout in milliseconds (default: 30000). */
    size_t max_request_body_bytes;     /**< Maximum request body size (default: 10MB). */
    int enable_cors;                   /**< Enable CORS headers (default: 0). */
    const char *cors_origins;          /**< Allowed CORS origins (default: "*"). */
    int enable_logging;                /**< Enable request logging (default: 1). */
    const char *api_key;               /**< Optional API key for authentication (default: NULL). */
    double max_requests_per_second;    /**< Rate limit: max requests/sec per client IP (0 = unlimited, default: 0). */
    size_t rate_limit_burst;           /**< Rate limit burst size (default: 10). */
    const char *data_dir;              /**< Base directory that /save output is confined to (default: "./data"). */
    int allow_unauthenticated;         /**< INSECURE opt-in: when non-zero, allow mutating/admin endpoints
                                        *   without an api_key. Default 0 (fail closed). */
    /**
     * Optional authentication manager (see security/auth.h). When set, it takes
     * precedence over @ref api_key and enables multiple API keys (with per-key
     * expiry/revocation) and JWT bearer tokens: every request credential is
     * validated via auth_authenticate(). NULL (default) keeps the single
     * shared-secret @ref api_key behaviour.
     */
    struct GV_AuthManager *auth_manager;
    /**
     * TLS (HTTPS) - set BOTH to a PEM certificate chain and its private key to
     * serve over HTTPS instead of plain HTTP. NULL (default) = plaintext HTTP.
     * Requires libmicrohttpd built with TLS support; server_start fails if the
     * handshake backend is unavailable.
     */
    const char *tls_cert_pem;          /**< PEM-encoded certificate chain. */
    const char *tls_key_pem;           /**< PEM-encoded private key. */
    int read_only;                     /**< When non-zero, reject all mutating endpoints
                                        *   (writes/admin) with 403 - for read replicas or
                                        *   a safe maintenance mode. Reads/search still serve.
                                        *   Default 0. */
    struct GV_RBACManager *rbac;       /**< Optional RBAC engine (may be NULL). */
    struct GV_QuotaManager *quota;     /**< Optional per-principal quotas (may be NULL). */
    const char *trusted_proxies;       /**< Comma-separated proxy IPs trusted for X-Forwarded-For. */
    size_t per_ip_connection_limit;    /**< Max connections per client IP (0 = unlimited). */
    const char *rbac_namespace;        /**< RBAC resource name of the served database (NULL = "*"). */
} GV_ServerConfig;

/**
 * @brief Validate and confine a request-supplied save path under a base directory.
 *
 * Deny-by-default confinement helper; save handlers go through server_save_path().
 * Rejects absolute paths, any path containing a ".." component, and paths
 * containing NUL or newline bytes; on Windows also ":" and components ending in
 * a space or dot. On success writes the joined path (base_dir + "/" + rel_path
 * without its "." and empty components) into @p out.
 *
 * @param base_dir Confinement base directory (must be non-NULL/non-empty).
 * @param rel_path Request-supplied relative path (NULL/empty means "use default").
 * @param out Output buffer for the confined path.
 * @param out_size Size of @p out.
 * @return 0 on success (path accepted and written to @p out), -1 on rejection.
 */
int server_confine_save_path(const char *base_dir, const char *rel_path,
                             char *out, size_t out_size);

/** @brief Confine a save of @p db like server_confine_save_path(), also refusing collections and the files @p db keeps next to its own. */
int server_save_path(const GV_Database *db, const char *base_dir, const char *rel_path,
                     char *out, size_t out_size);

/**
 * @brief HTTP request context passed to handlers.
 */
typedef struct {
    GV_HttpMethod method;              /**< HTTP method. */
    const char *url;                   /**< Request URL path. */
    const char *query_string;          /**< Query string (after '?'). */
    const char *body;                  /**< Request body (NULL if none). */
    size_t body_length;                /**< Length of request body. */
    const char *content_type;          /**< Content-Type header. */
    const char *authorization;         /**< Authorization header. */
    const char *principal;             /**< Authenticated principal, NULL if none. */
    const struct GV_ApiPrincipal *identity; /**< Authenticated credential, NULL if none. */
    const char *param;                 /**< Decoded path parameter, set by the router. */
    int url_is_path;                   /**< url is a decoded path: a '?' in it is not a query. */
} GV_HttpRequest;

/**
 * @brief HTTP response structure.
 */
typedef struct {
    GV_HttpStatus status;              /**< HTTP status code. */
    char *body;                        /**< Response body (will be freed by server). */
    size_t body_length;                /**< Length of response body. */
    const char *content_type;          /**< Content-Type header (default: "application/json"). */
} GV_HttpResponse;

/**
 * @brief Server statistics.
 */
typedef struct {
    uint64_t total_requests;           /**< Total requests handled. */
    uint64_t active_connections;       /**< Current active connections. */
    uint64_t requests_per_second;      /**< Current requests per second. */
    uint64_t total_bytes_sent;         /**< Total bytes sent. */
    uint64_t total_bytes_received;     /**< Total bytes received. */
    uint64_t error_count;              /**< Total error responses (4xx, 5xx). */
} GV_ServerStats;

/**
 * @brief Opaque server handle.
 */
typedef struct GV_Server GV_Server;

/**
 * @brief Create a new HTTP server instance.
 *
 * The server is created but not started. Call server_start() to begin
 * accepting connections.
 *
 * @param db Database instance to serve (must remain valid while server runs).
 * @param config Server configuration; NULL to use defaults.
 * @return Server instance, or NULL on error.
 */
GV_Server *server_create(GV_Database *db, const GV_ServerConfig *config);

struct GV_KnowledgeGraph;
struct GV_GraphDB;

/**
 * @brief Attach optional graph handles served under /graph/ and /kg/ routes.
 *
 * Both handles are optional (pass NULL to leave unexposed). Must be called
 * before server_start(). The server does not own either handle.
 */
int server_set_graphs(GV_Server *server, struct GV_KnowledgeGraph *kg,
                      struct GV_GraphDB *graph);

/**
 * @brief Compact and checkpoint the served databases from a background thread.
 *
 * Every pass runs db_compact(), which works only past the database's deleted-row
 * and log-size thresholds. Must be called before server_start().
 *
 * @param interval_sec Seconds between passes; 0 (the default) starts no thread.
 */
int server_set_maintenance(GV_Server *server, size_t interval_sec);

/** Where a server keeps its collections, and how it maintains them. */
typedef struct {
    const char *dir;            /**< Directory of the collection files (copied, created when missing). */
    size_t max_open;            /**< Collections open at once (0 -> 64). */
    size_t wal_bytes;           /**< Log size that triggers a checkpoint (0 = the database's default). */
    double deleted_ratio;       /**< Deleted share of rows that triggers a compaction (0 = the database's default). */
} GV_ServerCollections;

/** @brief Serve collections under /collections. Call before server_start(); 0 or -1. */
int server_set_collections(GV_Server *server, const GV_ServerCollections *config);

/** @brief Index metadata @p field of the main database for text search. 
 *  The database keeps the setting. Call before server_start(); 0 or -1. */
int server_set_text_field(GV_Server *server, const char *field);

/** @brief Let POST /backup write to @p dir (borrowed). Call before server_start(); 0 or -1. */
int server_set_backup_dir(GV_Server *server, const char *dir);

/** @brief Accept @p key (borrowed) with every permission next to config.auth_manager. Call before server_start(); 0 or -1. */
int server_set_admin_key(GV_Server *server, const char *key);

/**
 * @brief Start the HTTP server.
 *
 * Begins accepting connections on the configured port. This function
 * returns immediately; the server runs in background threads.
 *
 * @param server Server instance.
 * @return GV_SERVER_OK on success, error code on failure.
 */
int server_start(GV_Server *server);

/**
 * @brief Stop the HTTP server.
 *
 * Gracefully shuts down the server, waiting for active requests to complete.
 *
 * @param server Server instance.
 * @return GV_SERVER_OK on success, error code on failure.
 */
int server_stop(GV_Server *server);

/**
 * @brief Destroy the server and free all resources.
 *
 * If the server is running, it will be stopped first.
 *
 * @param server Server instance (safe to call with NULL).
 */
void server_destroy(GV_Server *server);

/**
 * @brief Check if the server is currently running.
 *
 * @param server Server instance.
 * @return 1 if running, 0 if stopped, -1 on error.
 */
int server_is_running(const GV_Server *server);

/**
 * @brief Get server statistics.
 *
 * @param server Server instance.
 * @param stats Output statistics structure.
 * @return GV_SERVER_OK on success, error code on failure.
 */
int server_get_stats(const GV_Server *server, GV_ServerStats *stats);

/**
 * @brief Get the port the server is listening on.
 *
 * @param server Server instance.
 * @return Port number, or 0 if not running.
 */
uint16_t server_get_port(const GV_Server *server);

/**
 * @brief Get error description string.
 *
 * @param error Error code.
 * @return Human-readable error description.
 */
const char *server_error_string(int error);

/**
 * @brief Initialize a server configuration with default values.
 *
 * Default values:
 * - port: 6969
 * - bind_address: "0.0.0.0"
 * - thread_pool_size: 4
 * - max_connections: 100
 * - request_timeout_ms: 30000
 * - max_request_body_bytes: 10485760 (10MB)
 * - enable_cors: 0
 * - cors_origins: "*"
 * - enable_logging: 1
 * - api_key: NULL
 * - per_ip_connection_limit: 32
 *
 * @param config Configuration structure to initialize.
 */
void server_config_init(GV_ServerConfig *config);

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_GV_SERVER_H */
