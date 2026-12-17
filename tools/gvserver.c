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
 *   GV_API_KEY          API key (enables auth)      (default none)
 *   GV_ALLOW_UNAUTH     "1" to allow unauthenticated mutations (default 0)
 *   GV_THREADS          worker threads              (default 4)
 *   GV_READ_ONLY        "1" to reject writes/admin (read replica) (default 0)
 *   GV_TLS_CERT         path to PEM certificate chain (HTTPS; requires GV_TLS_KEY)
 *   GV_TLS_KEY          path to PEM private key (requires GV_TLS_CERT)
 *   GV_RATE_LIMIT_RPS   per-client requests/second (default 0 = unlimited)
 *   GV_RATE_LIMIT_BURST per-client burst            (default 10)
 *   GV_TRUSTED_PROXIES  comma-separated proxy IPs trusted for X-Forwarded-For
 *   GV_CORS_ORIGINS     allowed CORS origins (enables CORS when set)
 *   GV_MAX_BODY_BYTES   max request body size       (default 10 MiB)
 *   GV_RBAC_NAMESPACE   RBAC resource name of the served database (default "*")
 *   GV_GRPC_PORT        also serve the binary gRPC protocol on this port (default off)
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
#include "api/grpc.h"
#include "api/server.h"

static volatile sig_atomic_t g_stop = 0;

static void on_signal(int sig) {
    (void)sig;
    g_stop = 1;
}

static const char *env_or(const char *key, const char *fallback) {
    const char *v = getenv(key);
    return (v && *v) ? v : fallback;
}

/** @brief Parse an unsigned env value in [min, max]; exits on a malformed or out-of-range value. */
static unsigned long long env_uint(const char *key, unsigned long long fallback,
                                   unsigned long long min, unsigned long long max) {
    const char *v = getenv(key);
    if (!v || !*v) return fallback;
    char *end = NULL;
    errno = 0;
    unsigned long long n = strtoull(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0' || v[0] == '-' || n < min || n > max) {
        fprintf(stderr, "gvserver: invalid %s='%s' (expected %llu..%llu)\n", key, v, min, max);
        exit(EXIT_FAILURE);
    }
    return n;
}

/** @brief Parse a non-negative double env value; exits on a malformed value. */
static double env_double(const char *key, double fallback) {
    const char *v = getenv(key);
    if (!v || !*v) return fallback;
    char *end = NULL;
    double d = strtod(v, &end);
    if (end == v || *end != '\0' || !(d >= 0.0)) {
        fprintf(stderr, "gvserver: invalid %s='%s' (expected a number >= 0)\n", key, v);
        exit(EXIT_FAILURE);
    }
    return d;
}

/** @brief Map an index name to its type; -1 for an unknown name. */
static int parse_index(const char *s, GV_IndexType *out) {
    static const struct { const char *name; GV_IndexType type; } names[] = {
        {"kdtree", GV_INDEX_TYPE_KDTREE},   {"hnsw", GV_INDEX_TYPE_HNSW},
        {"ivfpq", GV_INDEX_TYPE_IVFPQ},     {"sparse", GV_INDEX_TYPE_SPARSE},
        {"flat", GV_INDEX_TYPE_FLAT},       {"ivfflat", GV_INDEX_TYPE_IVFFLAT},
        {"pq", GV_INDEX_TYPE_PQ},           {"lsh", GV_INDEX_TYPE_LSH},
        {"ivfsq8", GV_INDEX_TYPE_IVFSQ8},   {"ivfturboquant", GV_INDEX_TYPE_IVFTURBOQUANT},
        {"diskann", GV_INDEX_TYPE_DISKANN}, {"ivfdisk", GV_INDEX_TYPE_IVFDISK},
        {"rabitq", GV_INDEX_TYPE_RABITQ},
    };
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
        if (strcmp(s, names[i].name) == 0) {
            *out = names[i].type;
            return 0;
        }
    }
    return -1;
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

int main(void) {
    const char *data_dir = env_or("GV_DATA_DIR", "/data");
    const char *index_s  = env_or("GV_INDEX", "hnsw");
    size_t dim = (size_t)env_uint("GV_DIMENSION", 128, 1, 1u << 20);
    GV_IndexType index_type;
    if (parse_index(index_s, &index_type) != 0) {
        fprintf(stderr, "gvserver: unknown GV_INDEX '%s'\n", index_s);
        return EXIT_FAILURE;
    }

    const char *cert_path = getenv("GV_TLS_CERT");
    const char *key_path  = getenv("GV_TLS_KEY");
    int have_cert = cert_path && *cert_path;
    int have_key = key_path && *key_path;
    if (have_cert != have_key) {
        fprintf(stderr, "gvserver: GV_TLS_CERT and GV_TLS_KEY must be set together; "
                        "refusing to fall back to plain HTTP\n");
        return EXIT_FAILURE;
    }

    char db_path[1024];
    const char *explicit_db = getenv("GV_DB_PATH");
    if (explicit_db && *explicit_db) {
        snprintf(db_path, sizeof(db_path), "%s", explicit_db);
    } else {
        snprintf(db_path, sizeof(db_path), "%s/gigavector.db", data_dir);
    }

    GV_ServerConfig cfg;
    server_config_init(&cfg);
    cfg.port             = (uint16_t)env_uint("GV_PORT", 8080, 1, 65535);
    cfg.bind_address     = env_or("GV_BIND", "0.0.0.0");
    cfg.thread_pool_size = (size_t)env_uint("GV_THREADS", 4, 1, 1024);
    cfg.data_dir         = data_dir;
    const char *api_key  = getenv("GV_API_KEY");
    if (api_key && *api_key) cfg.api_key = api_key;
    cfg.allow_unauthenticated = strcmp(env_or("GV_ALLOW_UNAUTH", "0"), "1") == 0;
    cfg.read_only = strcmp(env_or("GV_READ_ONLY", "0"), "1") == 0;
    cfg.max_requests_per_second = env_double("GV_RATE_LIMIT_RPS", 0.0);
    cfg.rate_limit_burst = (size_t)env_uint("GV_RATE_LIMIT_BURST", cfg.rate_limit_burst, 1, 1u << 20);
    cfg.max_request_body_bytes = (size_t)env_uint("GV_MAX_BODY_BYTES", cfg.max_request_body_bytes,
                                                  1024, 1ull << 32);
    const char *proxies = getenv("GV_TRUSTED_PROXIES");
    if (proxies && *proxies) cfg.trusted_proxies = proxies;
    const char *cors = getenv("GV_CORS_ORIGINS");
    if (cors && *cors) {
        cfg.enable_cors = 1;
        cfg.cors_origins = cors;
    }
    const char *rbac_ns = getenv("GV_RBAC_NAMESPACE");
    if (rbac_ns && *rbac_ns) cfg.rbac_namespace = rbac_ns;
    unsigned grpc_port = (unsigned)env_uint("GV_GRPC_PORT", 0, 0, 65535);

    char *tls_cert = NULL, *tls_key = NULL;
    if (have_cert) {
        tls_cert = read_file_all(cert_path);
        tls_key  = read_file_all(key_path);
        if (!tls_cert || !tls_key) {
            fprintf(stderr, "gvserver: failed to read TLS cert/key (%s, %s)\n", cert_path, key_path);
            free(tls_cert); free(tls_key);
            return EXIT_FAILURE;
        }
        cfg.tls_cert_pem = tls_cert;
        cfg.tls_key_pem  = tls_key;
    }

    GV_Database *db = db_open(db_path, dim, index_type);
    if (!db) {
        fprintf(stderr, "gvserver: failed to open database at %s (dim=%zu, index=%s)\n",
                db_path, dim, index_s);
        free(tls_cert); free(tls_key);
        return EXIT_FAILURE;
    }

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
        if (have_cert) {
            gcfg.tls_cert_file = cert_path;
            gcfg.tls_key_file = key_path;
        }
        grpc = grpc_create(db, &gcfg);
        if (!grpc || grpc_start(grpc) != GV_GRPC_OK) {
            fprintf(stderr, "gvserver: failed to start gRPC on %s:%u\n", cfg.bind_address, grpc_port);
            goto out;
        }
    }

    printf("gvserver: listening on %s://%s:%u (db=%s dim=%zu index=%s auth=%s%s)",
           cfg.tls_cert_pem ? "https" : "http",
           cfg.bind_address, cfg.port, db_path, dim, index_s,
           cfg.api_key ? "on" : (cfg.allow_unauthenticated ? "off(insecure)" : "read-only"),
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
    return rc;
}
