/**
 * @file gvserver.c
 * @brief Long-running GigaVector HTTP server daemon (container entrypoint).
 *
 * Opens a persistent database and serves the REST API (and optionally the
 * binary gRPC protocol) until SIGINT/SIGTERM, then shuts down gracefully. All
 * configuration comes from the environment so the same binary works unchanged
 * in Docker/Kubernetes.
 *
 *   GV_PORT             listen port                 (default 8080)
 *   GV_BIND             bind address                (default 0.0.0.0)
 *   GV_DATA_DIR         data / save confinement dir (default /data)
 *   GV_DB_PATH          database file               (default $GV_DATA_DIR/gigavector.db)
 *   GV_DIMENSION        vector dimension            (default 128)
 *   GV_INDEX            kdtree|hnsw|ivfpq|sparse|flat|ivfflat|pq|lsh|ivfsq8|
 *                       ivfturboquant|diskann|ivfdisk|rabitq (default hnsw)
 *   GV_METRIC           euclidean|cosine|dot_product|manhattan|hamming|jaccard: what a new index is built for and
 *                       what searches that name no distance use (default euclidean)
 *   GV_API_KEY          API key (enables auth)      (default none)
 *   GV_ALLOW_UNAUTH     "1" to allow unauthenticated mutations (default 0)
 *   GV_THREADS          worker threads              (default: one per CPU, 4 to 64)
 *   GV_READ_ONLY        "1" to reject writes/admin (read replica) (default 0)
 *   GV_TLS_CERT         path to PEM certificate chain (HTTPS; requires GV_TLS_KEY)
 *   GV_TLS_KEY          path to PEM private key (requires GV_TLS_CERT)
 *   GV_RATE_LIMIT_RPS   per-client requests/second (default 0 = unlimited)
 *   GV_RATE_LIMIT_BURST per-client burst            (default 10)
 *   GV_TRUSTED_PROXIES  comma-separated proxy IPs trusted for X-Forwarded-For
 *   GV_CORS_ORIGINS     allowed CORS origins (enables CORS when set)
 *   GV_MAX_BODY_BYTES   max request body size       (default 10 MiB)
 *   GV_RBAC_NAMESPACE   RBAC resource name of the served database (default "*")
 *   GV_MAINTENANCE_INTERVAL      seconds between background compaction and checkpoint passes
 *                                (default 60, 0 = off)
 *   GV_MAINTENANCE_WAL_BYTES     log size that triggers a checkpoint (default 64 MiB)
 *   GV_MAINTENANCE_DELETED_RATIO deleted share of rows that triggers a compaction (default 0.2)
 *   GV_KEYS_FILE        JSON file of API keys with permissions per collection and quotas
 *                       (see api/api_keys.h); GV_API_KEY then stays a key with every permission
 *   GV_COLLECTIONS      "0" to serve only the main database (default 1)
 *   GV_MAX_OPEN_COLLECTIONS  collections open at once, idle ones are closed (default 64)
 *   GV_TEXT_FIELD       metadata field of the main database to index for text search (default: the one stored with it)
 *   GV_BACKUP_DIR       directory POST /backup writes to (default none: disabled)
 *   GV_MAX_CONNECTIONS         connections served at once (default 1024)
 *   GV_MAX_CONNECTIONS_PER_IP  of those, from one address (default 256, 0 = no limit)
 *   GV_GRPC_PORT        also serve the binary gRPC protocol on this port (default off)
 *
 * "gvserver new-key" prints a random API key and its hash for GV_KEYS_FILE, then exits.
 */

#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef _WIN32
#include <windows.h>
#endif

#include "storage/database.h"
#include "api/api_keys.h"
#include "api/rest_internal.h"
#include "core/compat.h"
#include "core/log.h"
#include "security/auth.h"
#include "security/crypto.h"
#include "api/grpc.h"
#include "api/server.h"

static volatile sig_atomic_t g_stop = 0;

static void on_signal(int sig) {
    (void)sig;
    g_stop = 1;
}

/** @brief A non-empty environment value, or @p fallback. */
static const char *env_or(const char *key, const char *fallback) {
    const char *v = getenv(key);
    return v && *v ? v : fallback;
}

/** @brief 1 when the environment value is "1". */
static int env_on(const char *key) {
    return strcmp(env_or(key, "0"), "1") == 0;
}

/** @brief Parse an unsigned env value in [min, max]; exits on a malformed or out-of-range value. */
static unsigned long long env_uint(const char *key, unsigned long long fallback,
                                   unsigned long long min, unsigned long long max) {
    const char *v = env_or(key, NULL);
    if (!v) return fallback;
    char *end = NULL;
    errno = 0;
    unsigned long long n = strtoull(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0' || v[0] == '-' || n < min || n > max) {
        fprintf(stderr, "gvserver: invalid %s='%s' (expected %llu..%llu)\n", key, v, min, max);
        exit(EXIT_FAILURE);
    }
    return n;
}

/** @brief Workers to run when GV_THREADS is unset: one per usable CPU, within 4 to 64. */
static unsigned long long default_threads(void) {
    long n = gv_get_cpu_count();
    return n < 4 ? 4 : n > 64 ? 64 : (unsigned long long)n;
}

/** @brief Parse a non-negative double env value; exits on a malformed value. */
static double env_double(const char *key, double fallback) {
    const char *v = env_or(key, NULL);
    if (!v) return fallback;
    char *end = NULL;
    double d = strtod(v, &end);
    if (end == v || *end != '\0' || !(d >= 0.0)) {
        fprintf(stderr, "gvserver: invalid %s='%s' (expected a number >= 0)\n", key, v);
        exit(EXIT_FAILURE);
    }
    return d;
}

/** @brief Read an entire file into a malloc'd NUL-terminated buffer (caller frees), or NULL. */
static char *read_file_all(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[n] = '\0';
    return buf;
}

/** @brief Report database errors on stderr. */
static void log_to_stderr(int level, const char *file, int line, const char *msg, void *ctx) {
    (void)ctx;
    fprintf(stderr, "gvserver: %s: %s (%s:%d)\n", level == GV_LOG_ERROR ? "error" : "warning", msg, file, line);
}

/** @brief Print a new API key and the hash a keys file holds. */
static int print_new_key(void) {
    unsigned char raw[32];
    char key[65], hash[65];
    if (gv_secure_random_bytes(raw, sizeof(raw)) != 0) return EXIT_FAILURE;
    auth_to_hex(raw, sizeof(raw), key);
    if (auth_hash_api_key(key, hash) != 0) return EXIT_FAILURE;
    printf("key    %s\nsha256 %s\n", key, hash);
    return EXIT_SUCCESS;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "new-key") == 0) return print_new_key();
    if (argc > 1) {
        fprintf(stderr, "usage: gvserver [new-key]   (configuration comes from GV_* variables)\n");
        return EXIT_FAILURE;
    }
    gv_log_set_hook(log_to_stderr, NULL);
    if (!env_or("GV_LOG_LEVEL", NULL)) gv_log_set_level(GV_LOG_WARN);
    const char *data_dir = env_or("GV_DATA_DIR", "/data");
    const char *index_s  = env_or("GV_INDEX", "hnsw");
    size_t dim = (size_t)env_uint("GV_DIMENSION", 128, 1, 1u << 20);
    GV_IndexType index_type;
    if (rest_index_type(index_s, &index_type) != 0) {
        fprintf(stderr, "gvserver: unknown GV_INDEX '%s'\n", index_s);
        return EXIT_FAILURE;
    }

    const char *metric_s = env_or("GV_METRIC", "euclidean");
    GV_DistanceType metric;
    if (rest_metric_type(metric_s, &metric) != 0) {
        fprintf(stderr, "gvserver: unknown GV_METRIC '%s'\n", metric_s);
        return EXIT_FAILURE;
    }

    const char *cert_path = env_or("GV_TLS_CERT", NULL);
    const char *key_path  = env_or("GV_TLS_KEY", NULL);
    if (!cert_path != !key_path) {
        fprintf(stderr, "gvserver: GV_TLS_CERT and GV_TLS_KEY must be set together; "
                        "refusing to fall back to plain HTTP\n");
        return EXIT_FAILURE;
    }

    char db_path[1024];
    const char *explicit_db = env_or("GV_DB_PATH", NULL);
    if (explicit_db) {
        snprintf(db_path, sizeof(db_path), "%s", explicit_db);
    } else {
        snprintf(db_path, sizeof(db_path), "%s/gigavector.db", data_dir);
    }

    GV_ServerConfig cfg;
    server_config_init(&cfg);
    cfg.port             = (uint16_t)env_uint("GV_PORT", 8080, 1, 65535);
    cfg.bind_address     = env_or("GV_BIND", "0.0.0.0");
    cfg.thread_pool_size = (size_t)env_uint("GV_THREADS", default_threads(), 1, 1024);
    cfg.data_dir         = data_dir;
    cfg.api_key          = env_or("GV_API_KEY", cfg.api_key);
    cfg.allow_unauthenticated = env_on("GV_ALLOW_UNAUTH");
    cfg.read_only = env_on("GV_READ_ONLY");
    cfg.max_requests_per_second = env_double("GV_RATE_LIMIT_RPS", 0.0);
    cfg.rate_limit_burst = (size_t)env_uint("GV_RATE_LIMIT_BURST", cfg.rate_limit_burst, 1, 1u << 20);
    cfg.max_request_body_bytes = (size_t)env_uint("GV_MAX_BODY_BYTES", cfg.max_request_body_bytes,
                                                  1024, 1ull << 32);
    cfg.trusted_proxies = env_or("GV_TRUSTED_PROXIES", cfg.trusted_proxies);
    const char *cors = env_or("GV_CORS_ORIGINS", NULL);
    if (cors) {
        cfg.enable_cors = 1;
        cfg.cors_origins = cors;
    }
    cfg.rbac_namespace = env_or("GV_RBAC_NAMESPACE", cfg.rbac_namespace);
    cfg.max_connections = (size_t)env_uint("GV_MAX_CONNECTIONS", 1024, 1, 1u << 20);
    cfg.per_ip_connection_limit = (size_t)env_uint("GV_MAX_CONNECTIONS_PER_IP", 256, 0, 1u << 20);
    size_t max_open = (size_t)env_uint("GV_MAX_OPEN_COLLECTIONS", 64, 1, 1u << 16);
    int serve_collections = env_uint("GV_COLLECTIONS", 1, 0, 1) == 1;
    const char *text_field = env_or("GV_TEXT_FIELD", NULL);
    const char *backup_dir = env_or("GV_BACKUP_DIR", NULL);
    const char *keys_file = env_or("GV_KEYS_FILE", NULL);
    size_t maintenance_sec = (size_t)env_uint("GV_MAINTENANCE_INTERVAL", 60, 0, 86400);
    size_t wal_bytes = (size_t)env_uint("GV_MAINTENANCE_WAL_BYTES", 64u << 20, 1, 1ull << 40);
    double deleted_ratio = env_double("GV_MAINTENANCE_DELETED_RATIO", 0.2);
    if (deleted_ratio > 1.0) {
        fprintf(stderr, "gvserver: GV_MAINTENANCE_DELETED_RATIO must be at most 1\n");
        return EXIT_FAILURE;
    }
    unsigned grpc_port = (unsigned)env_uint("GV_GRPC_PORT", 0, 0, 65535);

    GV_ApiKeys keys;
    memset(&keys, 0, sizeof(keys));
    if (keys_file) {
        char why[256];
        if (api_keys_load(keys_file, &keys, why, sizeof(why)) != 0) {
            fprintf(stderr, "gvserver: GV_KEYS_FILE %s: %s\n", keys_file, why);
            return EXIT_FAILURE;
        }
        cfg.auth_manager = keys.auth;
        cfg.rbac = keys.rbac;
        cfg.quota = keys.quota;
        if (!cfg.rbac_namespace) cfg.rbac_namespace = "default";
    }

    char *tls_cert = NULL, *tls_key = NULL;
    if (cert_path) {
        tls_cert = read_file_all(cert_path);
        tls_key  = read_file_all(key_path);
        if (!tls_cert || !tls_key) {
            fprintf(stderr, "gvserver: failed to read TLS cert/key (%s, %s)\n", cert_path, key_path);
            free(tls_cert); free(tls_key);
            api_keys_free(&keys);
            return EXIT_FAILURE;
        }
        cfg.tls_cert_pem = tls_cert;
        cfg.tls_key_pem  = tls_key;
    }

    GV_Database *db = db_open_with_metric(db_path, dim, index_type, metric);
    if (!db) {
        fprintf(stderr, "gvserver: failed to open database at %s (dim=%zu, index=%s)\n",
                db_path, dim, index_s);
        free(tls_cert); free(tls_key);
        api_keys_free(&keys);
        return EXIT_FAILURE;
    }

    db_set_wal_compaction_threshold(db, wal_bytes);
    db_set_deleted_ratio_threshold(db, deleted_ratio);

#ifndef _WIN32
    sigset_t stop_set, orig_mask;
    sigemptyset(&stop_set);
    sigaddset(&stop_set, SIGINT);
    sigaddset(&stop_set, SIGTERM);
    sigprocmask(SIG_BLOCK, &stop_set, &orig_mask);
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
#else
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
#endif

    int rc = EXIT_FAILURE;
    GV_GrpcServer *grpc = NULL;
    GV_Server *server = server_create(db, &cfg);
    if (!server) {
        fprintf(stderr, "gvserver: failed to create server\n");
        goto out;
    }
    server_set_maintenance(server, maintenance_sec);
    server_set_backup_dir(server, backup_dir);
    if (keys_file) server_set_admin_key(server, cfg.api_key);
    char coll_dir[1100];
    snprintf(coll_dir, sizeof(coll_dir), "%s/collections", data_dir);
    GV_ServerCollections cc = {coll_dir, max_open, wal_bytes, deleted_ratio};
    if (serve_collections && server_set_collections(server, &cc) != 0) {
        fprintf(stderr, "gvserver: cannot use %s for collections\n", coll_dir);
        goto out;
    }
    if (text_field && server_set_text_field(server, text_field) != 0) {
        fprintf(stderr, "gvserver: cannot index GV_TEXT_FIELD '%s'\n", text_field);
        goto out;
    }
    if (server_start(server) != GV_SERVER_OK) {
        fprintf(stderr, "gvserver: failed to start on %s:%u\n", cfg.bind_address, cfg.port);
        goto out;
    }

    if (grpc_port != 0) {
        GV_GrpcConfig gcfg;
        grpc_config_init(&gcfg);
        gcfg.port = (uint16_t)grpc_port;
        gcfg.bind_address = cfg.bind_address;
        gcfg.thread_pool_size = cfg.thread_pool_size;
        gcfg.data_dir = data_dir;
        gcfg.auth_token = cfg.api_key;
        gcfg.allow_unauthenticated = cfg.allow_unauthenticated;
        gcfg.read_only = cfg.read_only;
        gcfg.max_requests_per_second = cfg.max_requests_per_second;
        gcfg.rate_limit_burst = cfg.rate_limit_burst;
        gcfg.rbac_namespace = cfg.rbac_namespace;
        gcfg.auth_manager = cfg.auth_manager;
        gcfg.rbac = cfg.rbac;
        gcfg.quota = cfg.quota;
        if (cert_path) {
            gcfg.tls_cert_file = cert_path;
            gcfg.tls_key_file = key_path;
        }
        grpc = grpc_create(db, &gcfg);
        if (grpc && keys_file) grpc_set_admin_key(grpc, cfg.api_key);
        if (!grpc || grpc_start(grpc) != GV_GRPC_OK) {
            fprintf(stderr, "gvserver: failed to start gRPC on %s:%u\n", cfg.bind_address, grpc_port);
            goto out;
        }
    }

    printf("gvserver: listening on %s://%s:%u (db=%s dim=%zu index=%s metric=%s auth=%s%s)",
           cfg.tls_cert_pem ? "https" : "http",
           cfg.bind_address, cfg.port, db_path, dim, index_s, metric_s,
           cfg.api_key || keys_file ? "on" : (cfg.allow_unauthenticated ? "off(insecure)" : "read-only"),
           cfg.read_only ? " read-only" : "");
    if (grpc) printf(" grpc=%u", grpc_port);
    printf("\n");
    fflush(stdout);

#ifdef _WIN32
    while (!g_stop) Sleep(100);
#else
    while (!g_stop) sigsuspend(&orig_mask);
#endif

    printf("gvserver: shutting down\n");
    rc = EXIT_SUCCESS;
out:
    if (grpc) {
        grpc_stop(grpc);
        grpc_destroy(grpc);
    }
    if (server) {
        server_stop(server);
        server_destroy(server);
    }
    free(tls_cert); free(tls_key);
    db_close(db);
    api_keys_free(&keys);
    return rc;
}
