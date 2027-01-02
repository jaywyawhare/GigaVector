/**
 * @file rest_routes.c
 * @brief The table of REST routes, used to admit, dispatch and document requests.
 */
#include "api/rest_internal.h"

#include <stdio.h>
#include <string.h>

#include "api/api_policy.h"

/** @brief Read the {index} parameter; 0 or -1. */
static int route_index(const GV_HttpRequest *r, size_t *out) {
    uint64_t v;
    if (rest_parse_index(r->param, &v) != 0 || v > SIZE_MAX) return -1;
    *out = (size_t)v;
    return 0;
}

static GV_HttpResponse *route_no_row(void) {
    return rest_not_found("Vector not found");
}

static GV_HttpResponse *route_index_get(const GV_HandlerContext *ctx, const GV_HttpRequest *r) {
    size_t i;
    return route_index(r, &i) == 0 ? rest_handle_vectors_get(ctx, r, i) : route_no_row();
}

static GV_HttpResponse *route_index_put(const GV_HandlerContext *ctx, const GV_HttpRequest *r) {
    size_t i;
    return route_index(r, &i) == 0 ? rest_handle_vectors_put(ctx, r, i) : route_no_row();
}

static GV_HttpResponse *route_index_delete(const GV_HandlerContext *ctx, const GV_HttpRequest *r) {
    size_t i;
    return route_index(r, &i) == 0 ? rest_handle_vectors_delete(ctx, r, i) : route_no_row();
}

#define R GV_API_PERM_READ
#define W GV_API_PERM_WRITE
#define D GV_API_PERM_DELETE
#define A GV_API_PERM_ADMIN
#define C GV_ROUTE_COLLECTION

static const GV_RestRoute ROUTES[] = {
    {GV_HTTP_GET, "/health", rest_handle_health, 0, 0},
    {GV_HTTP_GET, "/health/details", rest_handle_health_details, R, C},
    {GV_HTTP_GET, "/livez", rest_handle_livez, 0, 0},
    {GV_HTTP_GET, "/readyz", rest_handle_readyz, 0, 0},
    {GV_HTTP_GET, "/stats", rest_handle_stats, R, C},
    {GV_HTTP_GET, "/metrics", rest_handle_metrics, R, C},

    {GV_HTTP_GET, "/vectors", rest_handle_vectors_list, R, C},
    {GV_HTTP_POST, "/vectors", rest_handle_vectors_post, W, C},
    {GV_HTTP_POST, "/vectors/upsert", rest_handle_vectors_upsert, W, C},
    {GV_HTTP_POST, "/vectors/list", rest_handle_vectors_list, R, C},
    {GV_HTTP_POST, "/vectors/get", rest_handle_vectors_fetch, R, C},
    {GV_HTTP_POST, "/vectors/delete", rest_handle_vectors_remove, D, C},
    {GV_HTTP_GET, "/vectors/id/{id}", rest_handle_id_get, R, C},
    {GV_HTTP_PUT, "/vectors/id/{id}", rest_handle_id_put, W, C},
    {GV_HTTP_DELETE, "/vectors/id/{id}", rest_handle_id_delete, D, C},
    {GV_HTTP_GET, "/vectors/{index}", route_index_get, R, C},
    {GV_HTTP_PUT, "/vectors/{index}", route_index_put, W, C},
    {GV_HTTP_DELETE, "/vectors/{index}", route_index_delete, D, C},

    {GV_HTTP_POST, "/search", rest_handle_search, R, C},
    {GV_HTTP_POST, "/search/range", rest_handle_search_range, R, C},
    {GV_HTTP_POST, "/search/batch", rest_handle_search_batch, R, C},
    {GV_HTTP_POST, "/search/text", rest_handle_search_text, R, C},
    {GV_HTTP_POST, "/search/hybrid", rest_handle_search_hybrid, R, C},
    {GV_HTTP_POST, "/sql", rest_handle_sql, R, C},

    {GV_HTTP_POST, "/txn/begin", rest_handle_txn_begin, W, C},
    {GV_HTTP_POST, "/txn/commit", rest_handle_txn_commit, W, C},
    {GV_HTTP_POST, "/txn/rollback", rest_handle_txn_rollback, W, C},
    {GV_HTTP_POST, "/txn/vectors", rest_handle_txn_vectors, W, C},
    {GV_HTTP_POST, "/txn/delete", rest_handle_txn_delete, D, C},
    {GV_HTTP_POST, "/txn/search", rest_handle_txn_search, R, C},

    {GV_HTTP_POST, "/train", rest_handle_train, A, C},
    {GV_HTTP_POST, "/ivfdisk/train", rest_handle_ivfdisk_train, A, C},
    {GV_HTTP_POST, "/compact", rest_handle_compact, A, C},
    {GV_HTTP_POST, "/backup", rest_handle_backup, A, C},
    {GV_HTTP_POST, "/save", rest_handle_save, A, 0},
    {GV_HTTP_GET, "/jobs/{job}", rest_handle_job, A, C},

    {GV_HTTP_GET, "/collections", rest_handle_collections_list, R, GV_ROUTE_ANY},
    {GV_HTTP_GET, "/collections/{name}", rest_handle_collection_get, R, 0},
    {GV_HTTP_PUT, "/collections/{name}", rest_handle_collection_create, A, 0},
    {GV_HTTP_DELETE, "/collections/{name}", rest_handle_collection_drop, A, 0},

    {GV_HTTP_GET, "/graph/stats", rest_handle_graph_stats, R, 0},
    {GV_HTTP_GET, "/kg/expand", rest_handle_kg_expand, R, 0},
    {GV_HTTP_POST, "/graph/wal/attach", rest_handle_graph_wal_attach, A, 0},
    {GV_HTTP_POST, "/graph/wal/checkpoint", rest_handle_graph_wal_checkpoint, A, 0},
    {GV_HTTP_POST, "/kg/wal/attach", rest_handle_kg_wal_attach, A, 0},
    {GV_HTTP_POST, "/kg/wal/checkpoint", rest_handle_kg_wal_checkpoint, A, 0},
};

#undef R
#undef W
#undef D
#undef A
#undef C

#define ROUTE_COUNT (sizeof(ROUTES) / sizeof(ROUTES[0]))

const GV_RestRoute *rest_routes(size_t *count) {
    if (count) *count = ROUTE_COUNT;
    return ROUTES;
}

int rest_parse_index(const char *s, uint64_t *out) {
    if (!s || !*s) return -1;
    uint64_t v = 0;
    for (const char *c = s; *c; c++) {
        if (*c < '0' || *c > '9') return -1;
        if (v > (UINT64_MAX - (uint64_t)(*c - '0')) / 10) return -1;
        v = v * 10 + (uint64_t)(*c - '0');
    }
    *out = v;
    return 0;
}

/** @brief The parameter part of @p path under @p pattern, or NULL when the pattern does not match ("" without one). */
static const char *route_param(const char *pattern, const char *path) {
    const char *brace = strchr(pattern, '{');
    if (!brace) return strcmp(pattern, path) == 0 ? path + strlen(path) : NULL;
    size_t fixed = (size_t)(brace - pattern);
    if (strncmp(pattern, path, fixed) != 0 || path[fixed] == '\0') return NULL;
    const char *param = path + fixed;
    if (strcmp(brace, "{id}") == 0) return param;
    if (strcmp(brace, "{name}") == 0) return strchr(param, '/') ? NULL : param;
    return strspn(param, "0123456789") == strlen(param) ? param : NULL;
}

/** @brief 1 for a name of 1..63 characters of [A-Za-z0-9_-]. */
static int route_name_ok(const char *s, size_t n) {
    if (n == 0 || n > 63) return 0;
    for (size_t i = 0; i < n; i++) {
        char c = s[i];
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-')) {
            return 0;
        }
    }
    return 1;
}

void rest_match(const char *path, GV_HttpMethod method, GV_RestMatch *out) {
    static const char prefix[] = "/collections/";
    memset(out, 0, sizeof(*out));
    if (!path) return;
    if (method == GV_HTTP_HEAD) method = GV_HTTP_GET;
    if (strncmp(path, prefix, sizeof(prefix) - 1) == 0) {
        const char *name = path + sizeof(prefix) - 1;
        const char *rest = strchr(name, '/');
        size_t n = rest ? (size_t)(rest - name) : strlen(name);
        if (!route_name_ok(name, n)) {
            if (rest) return;
        } else {
            memcpy(out->resource, name, n);
            if (rest) {
                memcpy(out->collection, name, n);
                path = rest;
            }
        }
    }
    for (size_t i = 0; i < ROUTE_COUNT; i++) {
        const GV_RestRoute *r = &ROUTES[i];
        if (out->collection[0] && !(r->flags & GV_ROUTE_COLLECTION)) continue;
        const char *param = route_param(r->path, path);
        if (!param) continue;
        out->path_known = 1;
        if (r->method != method) continue;
        out->route = r;
        if (strlen(param) < sizeof(out->param)) memcpy(out->param, param, strlen(param) + 1);
        return;
    }
}

uint32_t rest_match_permission(const GV_RestMatch *match, GV_HttpMethod method) {
    if (method == GV_HTTP_OPTIONS) return 0;
    if (match->route) return match->route->perm;
    switch (method) {
        case GV_HTTP_GET:
        case GV_HTTP_HEAD:   return GV_API_PERM_READ;
        case GV_HTTP_DELETE: return GV_API_PERM_DELETE;
        case GV_HTTP_PUT:    return GV_API_PERM_WRITE;
        default:             return GV_API_PERM_ADMIN;
    }
}

uint32_t rest_required_permission(const char *url, GV_HttpMethod method) {
    GV_RestMatch m;
    if (!url) return GV_API_PERM_ADMIN;
    rest_match(url, method, &m);
    return rest_match_permission(&m, method);
}

int rest_request_is_mutation(const char *url, GV_HttpMethod method) {
    if (method == GV_HTTP_GET || method == GV_HTTP_HEAD || method == GV_HTTP_OPTIONS) return 0;
    return (rest_required_permission(url, method) &
            (GV_API_PERM_WRITE | GV_API_PERM_DELETE | GV_API_PERM_ADMIN)) != 0;
}

GV_HttpResponse *rest_route(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    if (!ctx || !request || !request->url) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error", "Invalid request");
    }
    GV_RestMatch found;
    const GV_RestMatch *match = request->match;
    if (!match) {
        char path[1024];
        size_t len = request->url_is_path ? strlen(request->url) : strcspn(request->url, "?");
        if (len >= sizeof(path)) return rest_not_found("Endpoint not found");
        memcpy(path, request->url, len);
        path[len] = '\0';
        rest_match(path, request->method, &found);
        match = &found;
    }
    uint32_t need = rest_match_permission(match, request->method);
    if (ctx->config && ctx->config->read_only && (need & ~GV_API_PERM_READ)) {
        return rest_response_error(GV_HTTP_403_FORBIDDEN, "read_only", "Server is in read-only mode");
    }
    if (request->method == GV_HTTP_UNKNOWN || (!match->route && match->path_known)) {
        return rest_response_error(GV_HTTP_405_METHOD_NOT_ALLOWED, "method_not_allowed",
                                   "Method not allowed for this endpoint");
    }
    if (!match->route) return rest_not_found("Endpoint not found");
    GV_HttpRequest routed = *request;
    routed.param = match->param;
    if (match->collection[0]) return rest_with_collection(ctx, &routed, match->collection, match->route->fn);
    /* cppcheck-suppress returnDanglingLifetime */
    return match->route->fn(ctx, &routed);
}
