/**
 * @file rest_handlers.c
 * @brief REST API endpoint handlers implementation.
 */

#include "core/numfmt.h"
#include "api/rest_handlers.h"
#include "features/knowledge_graph.h"
#include "features/graph_db.h"
#include "core/memory.h"
#include "core/utils.h"
#include "core/compat.h"
#include "api/txn_registry.h"
#include "api/api_policy.h"
#include "api/admin_jobs.h"
#include "schema/metadata.h"
#include "features/json.h"
#include "storage/database.h"
#include "storage/db_internal.h"
#include "storage/db_index_ops.h"
#include "core/types.h"
#include "core/arena.h"
#include "core/scope.h"
#include "core/buffer.h"
#include "schema/vector.h"
#include "search/filter.h"
#include "search/score_threshold.h"

#define GV_REST_MAX_K 65536u
#define GV_REST_MAX_META_PAIRS 1024u

#define GV_REST_ARENA_SEED_BYTES 256u

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdarg.h>
#include <time.h>
#include <math.h>
#include <float.h>
#include <ctype.h>
#include <stdbool.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <direct.h>
#endif

/** @brief Milliseconds of monotonic wall time elapsed since @p start. */
static double rest_elapsed_ms(const struct timespec *start) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)(now.tv_sec - start->tv_sec) * 1000.0 +
           (double)(now.tv_nsec - start->tv_nsec) / 1e6;
}

GV_HttpResponse *rest_response_json(GV_JsonValue *data) {
    if (!data) {
        return NULL;
    }

    GV_HttpResponse *response = gv_calloc(1, sizeof(GV_HttpResponse));
    if (!response) {
        gv_json_free(data);
        return NULL;
    }

    response->body = gv_json_stringify(data, false);
    gv_json_free(data);

    if (!response->body) {
        gv_free(response);
        return NULL;
    }

    response->body_length = strlen(response->body);
    response->status = GV_HTTP_200_OK;
    response->content_type = "application/json";

    return response;
}

#define GV_REST_JSON_NUMBER_MAX 26u

#define GV_REST_RESULT_ID_MAX 256u

typedef struct {
    char *data;
    size_t len;
    size_t cap;
    int err;
} RestSb;

/** @brief Ensure room for @p extra more bytes plus a NUL. */
static void rest_sb_reserve(RestSb *sb, size_t extra) {
    if (sb->err) return;
    size_t need;
    if (__builtin_add_overflow(sb->len, extra + 1, &need)) {
        sb->err = 1;
        return;
    }
    if (need <= sb->cap) return;
    size_t nc = sb->cap ? sb->cap : 256;
    while (nc < need) {
        if (nc > SIZE_MAX / 2) { nc = need; break; }
        nc *= 2;
    }
    char *nd = (char *)gv_realloc(sb->data, nc);
    if (!nd) {
        sb->err = 1;
        return;
    }
    sb->data = nd;
    sb->cap = nc;
}

static void rest_sb_put(RestSb *sb, const char *s, size_t n) {
    rest_sb_reserve(sb, n);
    if (sb->err) return;
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

static void rest_sb_puts(RestSb *sb, const char *s) {
    rest_sb_put(sb, s, strlen(s));
}

/** @brief Append @p num formatted exactly as gv_json_stringify formats a number. */
static void rest_sb_number(RestSb *sb, double num) {
    char tmp[64];
    if (isnan(num) || isinf(num)) {
        rest_sb_puts(sb, "null");
        return;
    }
    if (num == floor(num) && fabs(num) < 9007199254740992.0) {
        gv_snprintf_c(tmp, sizeof(tmp), "%.0f", num);
    } else {
        gv_snprintf_c(tmp, sizeof(tmp), "%.17g", num);
    }
    rest_sb_puts(sb, tmp);
}

/** @brief Append @p str as an escaped JSON string (null when NULL). */
static void rest_sb_string(RestSb *sb, const char *str) {
    if (!str) {
        rest_sb_puts(sb, "null");
        return;
    }
    rest_sb_reserve(sb, strlen(str) + 2);
    rest_sb_put(sb, "\"", 1);
    for (const unsigned char *c = (const unsigned char *)str; *c && !sb->err; c++) {
        char esc[8];
        switch (*c) {
            case '"':  rest_sb_put(sb, "\\\"", 2); break;
            case '\\': rest_sb_put(sb, "\\\\", 2); break;
            case '\n': rest_sb_put(sb, "\\n", 2); break;
            case '\r': rest_sb_put(sb, "\\r", 2); break;
            case '\t': rest_sb_put(sb, "\\t", 2); break;
            default:
                if (*c < 0x20) {
                    snprintf(esc, sizeof(esc), "\\u%04x", *c);
                    rest_sb_put(sb, esc, 6);
                } else {
                    rest_sb_put(sb, (const char *)c, 1);
                }
        }
    }
    rest_sb_put(sb, "\"", 1);
}

/** @brief Turn @p sb into a response that owns its buffer; frees it on failure. */
static GV_HttpResponse *rest_sb_response(RestSb *sb, GV_HttpStatus status, const char *ctype) {
    GV_HttpResponse *response = sb->err ? NULL : gv_calloc(1, sizeof(GV_HttpResponse));
    if (!response) {
        gv_free(sb->data);
        sb->data = NULL;
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "memory_error",
                                   "Failed to allocate memory");
    }
    response->body = sb->data;
    response->body_length = sb->len;
    response->status = status;
    response->content_type = ctype;
    sb->data = NULL;
    return response;
}

typedef struct {
    int include_vectors;
    int include_metadata;
} RestResultShape;

/** @brief Read include_vectors / include_metadata from a request body. */
static RestResultShape rest_result_shape(const GV_JsonValue *body) {
    RestResultShape shape = {0, 1};
    bool b;
    if (gv_json_get_bool(gv_json_object_get(body, "include_vectors"), &b) == GV_JSON_OK) shape.include_vectors = b;
    if (gv_json_get_bool(gv_json_object_get(body, "include_metadata"), &b) == GV_JSON_OK) shape.include_metadata = b;
    return shape;
}

/** @brief Write one search result object (index, id, distance, optional data/metadata). */
static void rest_emit_result(RestSb *sb, const GV_Database *db, const GV_SearchResult *r,
                             size_t dim, RestResultShape shape) {
    char sid[GV_REST_RESULT_ID_MAX];
    rest_sb_puts(sb, "{\"index\":");
    rest_sb_number(sb, (double)r->id);
    if (db_get_id_by_index_copy(db, r->id, sid, sizeof(sid)) == 0) {
        rest_sb_puts(sb, ",\"id\":");
        rest_sb_string(sb, sid);
    }
    rest_sb_puts(sb, ",\"distance\":");
    rest_sb_number(sb, r->distance);
    if (r->vector && shape.include_vectors) {
        rest_sb_puts(sb, ",\"data\":[");
        for (size_t j = 0; j < dim; j++) {
            if (j) rest_sb_put(sb, ",", 1);
            rest_sb_number(sb, (double)r->vector->data[j]);
        }
        rest_sb_put(sb, "]", 1);
    }
    if (r->vector && shape.include_metadata) {
        rest_sb_puts(sb, ",\"metadata\":{");
        for (const GV_Metadata *m = r->vector->metadata; m; m = m->next) {
            if (m != r->vector->metadata) rest_sb_put(sb, ",", 1);
            rest_sb_string(sb, m->key);
            rest_sb_put(sb, ":", 1);
            rest_sb_string(sb, m->value);
        }
        rest_sb_put(sb, "}", 1);
    }
    rest_sb_put(sb, "}", 1);
}

/** @brief Upper bound on the bytes one result emits. */
static size_t rest_result_bound(const GV_SearchResult *r, size_t dim, RestResultShape shape) {
    size_t total = 2 * GV_REST_JSON_NUMBER_MAX + 6 * GV_REST_RESULT_ID_MAX + 64;
    if (!r->vector) return total;
    if (shape.include_vectors) total += dim * (GV_REST_JSON_NUMBER_MAX + 1);
    if (shape.include_metadata) {
        for (const GV_Metadata *m = r->vector->metadata; m; m = m->next) {
            total += 6 * ((m->key ? strlen(m->key) : 0) + (m->value ? strlen(m->value) : 0)) + 16;
        }
    }
    return total;
}

/** @brief Build the search/range-search response body once, freeing each result's owned vector. */
static GV_HttpResponse *rest_response_search_results(const GV_Database *db,
                                                     GV_SearchResult *results, int found,
                                                     size_t dim, double latency_ms,
                                                     RestResultShape shape) {
    RestSb sb = {0};
    size_t bound = 3 * GV_REST_JSON_NUMBER_MAX + 64;
    for (int i = 0; i < found; i++) bound += rest_result_bound(&results[i], dim, shape);
    rest_sb_reserve(&sb, bound);
    rest_sb_puts(&sb, "{\"results\":[");
    for (int i = 0; i < found; i++) {
        if (i) rest_sb_put(&sb, ",", 1);
        rest_emit_result(&sb, db, &results[i], dim, shape);
    }
    rest_sb_puts(&sb, "],\"count\":");
    rest_sb_number(&sb, (double)found);
    rest_sb_puts(&sb, ",\"latency_ms\":");
    rest_sb_number(&sb, latency_ms);
    rest_sb_put(&sb, "}", 1);
    gv_search_results_free(results, found > 0 ? (size_t)found : 0);
    return rest_sb_response(&sb, GV_HTTP_200_OK, "application/json");
}

/** @brief 429 response for a principal over its quota. */
static GV_HttpResponse *rest_quota_error(void) {
    return rest_response_error(GV_HTTP_429_TOO_MANY_REQUESTS, "quota_exceeded",
                               "Principal quota exceeded");
}

GV_HttpResponse *rest_response_error(GV_HttpStatus status,
                                         const char *error_code,
                                         const char *message) {
    GV_JsonValue *obj = gv_json_object();
    if (!obj) return NULL;

    gv_json_object_set(obj, "error", gv_json_string(error_code ? error_code : "error"));
    gv_json_object_set(obj, "message", gv_json_string(message ? message : "An error occurred"));

    GV_HttpResponse *response = rest_response_json(obj);
    if (response) {
        response->status = status;
    }
    return response;
}

GV_HttpResponse *rest_response_success(const char *message) {
    GV_JsonValue *obj = gv_json_object();
    if (!obj) return NULL;

    gv_json_object_set(obj, "success", gv_json_bool(true));
    if (message) {
        gv_json_object_set(obj, "message", gv_json_string(message));
    }

    return rest_response_json(obj);
}

void rest_response_free(GV_HttpResponse *response) {
    if (!response) return;
    gv_free(response->body);
    gv_free(response);
}

int rest_parse_path_param(const char *url, const char *prefix,
                              char *param_out, size_t param_size) {
    if (!url || !prefix || !param_out || param_size == 0) {
        return -1;
    }

    size_t prefix_len = strlen(prefix);
    if (strncmp(url, prefix, prefix_len) != 0) {
        return -1;
    }

    const char *param = url + prefix_len;
    const char *end = strchr(param, '/');
    const char *query = strchr(param, '?');

    size_t len;
    if (end) {
        len = end - param;
    } else if (query) {
        len = query - param;
    } else {
        len = strlen(param);
    }

    if (len == 0 || len >= param_size) {
        return -1;
    }

    memcpy(param_out, param, len);
    param_out[len] = '\0';

    return 0;
}

static int rest_hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/** @brief Percent-decode @p n raw bytes into @p out; -1 on overflow, bad escape or NUL. */
static int rest_url_decode(const char *in, size_t n, char *out, size_t out_size) {
    size_t o = 0;
    for (size_t i = 0; i < n; i++) {
        char c = in[i];
        if (c == '%') {
            if (i + 2 >= n) return -1;
            int hi = rest_hex_val(in[i + 1]);
            int lo = rest_hex_val(in[i + 2]);
            if (hi < 0 || lo < 0) return -1;
            c = (char)((hi << 4) | lo);
            if (c == '\0') return -1;
            i += 2;
        } else if (c == '+') {
            c = ' ';
        }
        if (o + 1 >= out_size) return -1;
        out[o++] = c;
    }
    out[o] = '\0';
    return 0;
}

int rest_parse_query_param_nth(const char *query_string, const char *key, size_t nth,
                               char *value_out, size_t value_size) {
    if (!query_string || !key || !value_out || value_size == 0) {
        return -1;
    }
    if (query_string[0] == '?') query_string++;

    size_t seen = 0;
    const char *p = query_string;
    while (*p) {
        const char *amp = strchr(p, '&');
        size_t part_len = amp ? (size_t)(amp - p) : strlen(p);
        const char *eq = memchr(p, '=', part_len);
        size_t raw_key_len = eq ? (size_t)(eq - p) : part_len;
        char dkey[128];
        if (raw_key_len > 0 && rest_url_decode(p, raw_key_len, dkey, sizeof(dkey)) == 0 &&
            strcmp(dkey, key) == 0) {
            if (seen == nth) {
                if (!eq) {
                    value_out[0] = '\0';
                    return 0;
                }
                return rest_url_decode(eq + 1, part_len - raw_key_len - 1, value_out, value_size);
            }
            seen++;
        }
        if (!amp) break;
        p = amp + 1;
    }
    return -1;
}

int rest_parse_query_param(const char *query_string, const char *key,
                               char *value_out, size_t value_size) {
    return rest_parse_query_param_nth(query_string, key, 0, value_out, value_size);
}

GV_JsonValue *rest_parse_body(const GV_HttpRequest *request, GV_JsonError *error) {
    if (!request || !request->body || request->body_length == 0) {
        if (error) *error = GV_JSON_ERROR_NULL_INPUT;
        return NULL;
    }

    return gv_json_parse(request->body, error);
}

/** @brief Read the optional "distance" name from @p body (default euclidean); -1 when present but unknown. */
static int parse_distance_type(const GV_JsonValue *body, GV_DistanceType *out) {
    *out = GV_DISTANCE_EUCLIDEAN;
    const GV_JsonValue *v = gv_json_object_get(body, "distance");
    if (!v) return 0;
    const char *str = gv_json_is_string(v) ? gv_json_get_string(v) : NULL;
    if (!str) return -1;
    if (strcmp(str, "euclidean") == 0) *out = GV_DISTANCE_EUCLIDEAN;
    else if (strcmp(str, "cosine") == 0) *out = GV_DISTANCE_COSINE;
    else if (strcmp(str, "dot_product") == 0) *out = GV_DISTANCE_DOT_PRODUCT;
    else if (strcmp(str, "manhattan") == 0) *out = GV_DISTANCE_MANHATTAN;
    else if (strcmp(str, "hamming") == 0) *out = GV_DISTANCE_HAMMING;
    else if (strcmp(str, "jaccard") == 0 || strcmp(str, "tanimoto") == 0) *out = GV_DISTANCE_JACCARD;
    else return -1;
    return 0;
}

/** @brief 400 response for an unknown distance name. */
static GV_HttpResponse *rest_distance_error(void) {
    return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_distance",
                               "'distance' must be one of euclidean, cosine, dot_product, "
                               "manhattan, hamming, jaccard");
}

/** @brief Copy a JSON array of exactly @p dim finite floats into @p out; 0 or -1. */
static int rest_parse_vector(const GV_JsonValue *arr, size_t dim, float *out) {
    if (arr == NULL || !gv_json_is_array(arr) || gv_json_array_length(arr) != dim) {
        return -1;
    }
    for (size_t i = 0; i < dim; i++) {
        double num;
        if (gv_json_get_number(gv_json_array_get(arr, i), &num) != GV_JSON_OK ||
            !isfinite(num) || fabs(num) > FLT_MAX) {
            return -1;
        }
        out[i] = (float)num;
    }
    return 0;
}

/** @brief Render a {"field": value} object as an AND of equality clauses; NULL on bad input. */
static char *rest_filter_object_to_expr(const GV_JsonValue *filter) {
    size_t n = gv_json_object_length(filter);
    const GV_JsonEntry *entries = filter->data.object.entries;
    size_t cap = 1;
    for (size_t i = 0; i < n; i++) {
        const char *val = gv_json_is_string(entries[i].value) ? gv_json_get_string(entries[i].value) : "";
        cap += strlen(entries[i].key) + 2 * strlen(val) + 400;
    }
    char *expr = (char *)gv_alloc(cap);
    if (expr == NULL) {
        return NULL;
    }
    size_t pos = 0;
    for (size_t i = 0; i < n; i++) {
        const char *key = entries[i].key;
        const GV_JsonValue *v = entries[i].value;
        if (!(isalpha((unsigned char)key[0]) || key[0] == '_')) goto bad;
        for (const char *c = key + 1; *c; c++) {
            if (!(isalnum((unsigned char)*c) || *c == '_' || *c == '.')) goto bad;
        }
        pos += (size_t)snprintf(expr + pos, cap - pos, "%s%s == ", i ? " AND " : "", key);
        if (gv_json_is_string(v)) {
            expr[pos++] = '"';
            for (const char *c = gv_json_get_string(v); *c; c++) {
                if (*c == '"' || *c == '\\') expr[pos++] = '\\';
                expr[pos++] = *c;
            }
            expr[pos++] = '"';
            expr[pos] = '\0';
        } else if (gv_json_is_number(v)) {
            double num = 0.0;
            gv_json_get_number(v, &num);
            if (!isfinite(num)) goto bad;
            int w = gv_snprintf_c(expr + pos, cap - pos, "%.17g", num);
            if (w < 0 || (size_t)w >= cap - pos) goto bad;
            pos += (size_t)w;
        } else if (gv_json_is_bool(v)) {
            bool b = false;
            gv_json_get_bool(v, &b);
            pos += (size_t)snprintf(expr + pos, cap - pos, "%s", b ? "\"true\"" : "\"false\"");
        } else {
            goto bad;
        }
    }
    return expr;
bad:
    gv_free(expr);
    return NULL;
}

GV_HttpResponse *rest_handle_health(const GV_HandlerContext *ctx,
                                        const GV_HttpRequest *request) {
    (void)request;

    if (!ctx || !ctx->db) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error",
                                       "Database not available");
    }

    int health = db_health_check(ctx->db);
    const char *status_str;
    switch (health) {
        case 0:  status_str = "healthy"; break;
        case -1: status_str = "degraded"; break;
        default: status_str = "unhealthy"; break;
    }

    GV_JsonValue *obj = gv_json_object();
    gv_json_object_set(obj, "status", gv_json_string(status_str));

    GV_HttpResponse *response = rest_response_json(obj);
    if (response && health < -1) {
        response->status = GV_HTTP_503_SERVICE_UNAVAILABLE;
    }
    return response;
}

GV_HttpResponse *rest_handle_health_details(const GV_HandlerContext *ctx,
                                            const GV_HttpRequest *request) {
    (void)request;
    if (!ctx || !ctx->db) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error",
                                   "Database not available");
    }
    int health = db_health_check(ctx->db);
    GV_JsonValue *obj = gv_json_object();
    gv_json_object_set(obj, "status", gv_json_string(health == 0 ? "healthy"
                                               : health == -1 ? "degraded" : "unhealthy"));
    gv_json_object_set(obj, "vector_count", gv_json_number((double)database_count(ctx->db)));
    gv_json_object_set(obj, "live_vector_count", gv_json_number((double)database_live_count(ctx->db)));
    gv_json_object_set(obj, "dimension", gv_json_number((double)database_dimension(ctx->db)));
    gv_json_object_set(obj, "open_transactions",
                    gv_json_number((double)txn_registry_count(ctx->txn_registry)));
    GV_HttpResponse *response = rest_response_json(obj);
    if (response && health < -1) {
        response->status = GV_HTTP_503_SERVICE_UNAVAILABLE;
    }
    return response;
}

/** @brief Liveness probe that never touches the database. */
GV_HttpResponse *rest_handle_livez(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    (void)ctx;
    (void)request;
    GV_JsonValue *obj = gv_json_object();
    gv_json_object_set(obj, "status", gv_json_string("alive"));
    return rest_response_json(obj);
}

/** @brief Readiness probe: 200 when the database accepts writes, else 503. */
GV_HttpResponse *rest_handle_readyz(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    (void)request;
    int ready = ctx && ctx->db && db_health_check(ctx->db) >= -1;
    GV_JsonValue *obj = gv_json_object();
    gv_json_object_set(obj, "status", gv_json_string(ready ? "ready" : "not_ready"));
    GV_HttpResponse *response = rest_response_json(obj);
    if (response && !ready) {
        response->status = GV_HTTP_503_SERVICE_UNAVAILABLE;
    }
    return response;
}

GV_HttpResponse *rest_handle_stats(const GV_HandlerContext *ctx,
                                       const GV_HttpRequest *request) {
    (void)request;

    if (!ctx || !ctx->db) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error",
                                       "Database not available");
    }

    GV_DBStats stats;
    db_get_stats(ctx->db, &stats);
    size_t memory = db_get_memory_usage(ctx->db);

    GV_JsonValue *obj = gv_json_object();
    gv_json_object_set(obj, "total_vectors", gv_json_number((double)database_count(ctx->db)));
    gv_json_object_set(obj, "total_inserts", gv_json_number((double)stats.total_inserts));
    gv_json_object_set(obj, "total_queries", gv_json_number((double)stats.total_queries));
    gv_json_object_set(obj, "total_range_queries", gv_json_number((double)stats.total_range_queries));
    gv_json_object_set(obj, "memory_bytes", gv_json_number((double)memory));
    gv_json_object_set(obj, "dimension", gv_json_number((double)database_dimension(ctx->db)));

    return rest_response_json(obj);
}

/** @brief Append printf-formatted text to @p b. */
static int rest_buf_printf(RestSb *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static int rest_buf_printf(RestSb *b, const char *fmt, ...) {
    char tmp[512];
    va_list ap;
    va_start(ap, fmt);
    int n = gv_vsnprintf_c(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= sizeof(tmp)) return -1;
    rest_sb_put(b, tmp, (size_t)n);
    return b->err ? -1 : 0;
}

/** @brief Emit @p h as a Prometheus histogram named @p name, in seconds. */
static int rest_metrics_histogram(RestSb *b, const char *name, const char *help,
                                  const GV_LatencyHistogram *h) {
    if (rest_buf_printf(b, "# HELP %s %s\n# TYPE %s histogram\n", name, help, name)) return -1;
    uint64_t cum = 0;
    for (size_t i = 0; h->buckets && h->bucket_boundaries && i + 1 < h->bucket_count; i++) {
        cum += h->buckets[i];
        if (rest_buf_printf(b, "%s_bucket{le=\"%.6g\"} %llu\n", name,
                            h->bucket_boundaries[i] / 1e6, (unsigned long long)cum))
            return -1;
    }
    return rest_buf_printf(b, "%s_bucket{le=\"+Inf\"} %llu\n%s_sum %.6f\n%s_count %llu\n",
                           name, (unsigned long long)h->total_samples, name,
                           (double)h->sum_latency_us / 1e6, name,
                           (unsigned long long)h->total_samples);
}

GV_HttpResponse *rest_handle_metrics(const GV_HandlerContext *ctx,
                                         const GV_HttpRequest *request) {
    (void)request;
    if (!ctx || !ctx->db) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error",
                                       "Database not available");
    }

    GV_DetailedStats ds;
    memset(&ds, 0, sizeof(ds));
    int have_detail = db_get_detailed_stats(ctx->db, &ds) == 0;
    if (!have_detail) {
        db_get_stats(ctx->db, &ds.basic_stats);
        ds.health_status = db_health_check(ctx->db);
    }
    size_t memory = db_get_memory_usage(ctx->db);
    int wal_failed = db_wal_failed(ctx->db) == 1;
    size_t slot_count = database_count(ctx->db);
    size_t dimension = database_dimension(ctx->db);

    GV_HttpResponse *response = NULL;
    {
        RestSb b = {0};
        rest_sb_reserve(&b, 8192);
        int err = rest_buf_printf(&b,
            "# HELP gigavector_up 1 when the database is healthy, 0 otherwise.\n"
            "# TYPE gigavector_up gauge\ngigavector_up %d\n"
            "# HELP gigavector_health Health status: 0 healthy, -1 degraded, -2 unhealthy.\n"
            "# TYPE gigavector_health gauge\ngigavector_health %d\n",
            ds.health_status == 0 ? 1 : 0, ds.health_status);
        err = err || rest_buf_printf(&b,
            "# HELP gigavector_wal_failed 1 when the WAL latched a write or fsync failure.\n"
            "# TYPE gigavector_wal_failed gauge\ngigavector_wal_failed %d\n"
            "# HELP gigavector_vectors Vectors currently stored.\n"
            "# TYPE gigavector_vectors gauge\ngigavector_vectors %zu\n",
            wal_failed, slot_count);
        err = err || rest_buf_printf(&b,
            "# HELP gigavector_deleted_vectors Vectors marked deleted and not yet compacted.\n"
            "# TYPE gigavector_deleted_vectors gauge\ngigavector_deleted_vectors %zu\n"
            "# HELP gigavector_dimension Configured vector dimension.\n"
            "# TYPE gigavector_dimension gauge\ngigavector_dimension %zu\n",
            ds.deleted_vector_count, dimension);
        err = err || rest_buf_printf(&b,
            "# HELP gigavector_memory_bytes Estimated resident memory in bytes.\n"
            "# TYPE gigavector_memory_bytes gauge\ngigavector_memory_bytes %zu\n"
            "# HELP gigavector_inserts_total Total successful vector insertions.\n"
            "# TYPE gigavector_inserts_total counter\ngigavector_inserts_total %llu\n",
            memory, (unsigned long long)ds.basic_stats.total_inserts);
        err = err || rest_buf_printf(&b,
            "# HELP gigavector_queries_total Total k-NN / filtered / batch queries.\n"
            "# TYPE gigavector_queries_total counter\ngigavector_queries_total %llu\n"
            "# HELP gigavector_range_queries_total Total range-search calls.\n"
            "# TYPE gigavector_range_queries_total counter\ngigavector_range_queries_total %llu\n",
            (unsigned long long)ds.basic_stats.total_queries,
            (unsigned long long)ds.basic_stats.total_range_queries);
        err = err || rest_buf_printf(&b,
            "# HELP gigavector_wal_records_total Total WAL records appended.\n"
            "# TYPE gigavector_wal_records_total counter\ngigavector_wal_records_total %llu\n",
            (unsigned long long)ds.basic_stats.total_wal_records);
        if (have_detail) {
            err = err || rest_buf_printf(&b,
                "# HELP gigavector_queries_per_second Recent query rate.\n"
                "# TYPE gigavector_queries_per_second gauge\ngigavector_queries_per_second %.6g\n"
                "# HELP gigavector_inserts_per_second Recent insert rate.\n"
                "# TYPE gigavector_inserts_per_second gauge\ngigavector_inserts_per_second %.6g\n",
                ds.queries_per_second, ds.inserts_per_second);
            err = err || rest_metrics_histogram(&b, "gigavector_search_latency_seconds",
                                                "Search latency.", &ds.search_latency);
            err = err || rest_metrics_histogram(&b, "gigavector_insert_latency_seconds",
                                                "Insert latency.", &ds.insert_latency);
        }
        if (!err) {
            response = rest_sb_response(&b, GV_HTTP_200_OK, "text/plain; version=0.0.4; charset=utf-8");
        } else {
            gv_free(b.data);
        }
    }
    if (have_detail) {
        db_free_detailed_stats(&ds);
    }
    if (!response) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error",
                                       "Failed to render metrics");
    }
    return response;
}

/* Extract "txn_id" from a JSON body; sets *body_out (caller frees) or NULL. */
static const char *txn_id_from_body(const GV_HttpRequest *request, GV_JsonValue **body_out) {
    *body_out = NULL;
    if (request->body && request->body_length > 0) {
        GV_JsonError err;
        GV_JsonValue *body = rest_parse_body(request, &err);
        if (body) {
            *body_out = body;
            return gv_json_get_string_path(body, "txn_id");
        }
    }
    return NULL;
}

GV_HttpResponse *rest_handle_txn_begin(const GV_HandlerContext *ctx,
                                           const GV_HttpRequest *request) {
    (void)request;
    if (!ctx || !ctx->db) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error",
                                       "Database not available");
    }
    if (!ctx->txn_registry) {
        return rest_response_error(GV_HTTP_503_SERVICE_UNAVAILABLE, "txn_unavailable",
                                       "Transactions are not enabled on this server");
    }
    char token[GV_TXN_TOKEN_SIZE];
    if (txn_registry_begin(ctx->txn_registry, ctx->db, token, sizeof(token)) != 0) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "txn_begin_failed",
                                       "Failed to begin transaction");
    }
    GV_JsonValue *obj = gv_json_object();
    gv_json_object_set(obj, "txn_id", gv_json_string(token));
    return rest_response_json(obj);
}

GV_HttpResponse *rest_handle_txn_commit(const GV_HandlerContext *ctx,
                                            const GV_HttpRequest *request) {
    if (!ctx) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error", "No context");
    }
    if (!ctx->txn_registry) {
        return rest_response_error(GV_HTTP_503_SERVICE_UNAVAILABLE, "txn_unavailable",
                                       "Transactions are not enabled on this server");
    }
    GV_JsonValue *body = NULL;
    const char *tid = txn_id_from_body(request, &body);
    if (!tid) {
        if (body) gv_json_free(body);
        return rest_response_error(GV_HTTP_400_BAD_REQUEST, "missing_txn_id",
                                       "Request must include 'txn_id'");
    }
    if (!txn_registry_get(ctx->txn_registry, tid)) {
        gv_json_free(body);
        return rest_response_error(GV_HTTP_404_NOT_FOUND, "unknown_txn",
                                       "No such transaction");
    }
    size_t inserts = 0, deletes = 0, reserved = 0;
    txn_registry_staged(ctx->txn_registry, tid, &inserts, &deletes);
    if (api_policy_quota_reserve_insert(ctx->policy, request->principal, inserts, &reserved) !=
        GV_API_ALLOW) {
        txn_registry_rollback_held(ctx->txn_registry, tid);
        gv_json_free(body);
        return rest_quota_error();
    }
    int rc = txn_registry_commit_held(ctx->txn_registry, tid);
    gv_json_free(body);
    size_t row_bytes = ctx->db ? database_dimension(ctx->db) * sizeof(float) : 0;
    api_policy_quota_finish_insert(ctx->policy, request->principal, reserved,
                                   rc == GV_TXN_OK ? inserts : 0,
                                   rc == GV_TXN_OK ? inserts * row_bytes : 0);
    if (rc == GV_TXN_OK) {
        api_policy_quota_record_delete(ctx->policy, request->principal, deletes,
                                       deletes * row_bytes);
    }

    if (rc == -2) {
        return rest_response_error(GV_HTTP_404_NOT_FOUND, "unknown_txn",
                                       "No such transaction");
    }
    if (rc == GV_TXN_CONFLICT) {
        return rest_response_error(GV_HTTP_409_CONFLICT, "txn_conflict",
                                       "Transaction aborted due to a write-write conflict");
    }
    if (rc != GV_TXN_OK) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "txn_commit_failed",
                                       "Commit failed");
    }
    GV_JsonValue *obj = gv_json_object();
    gv_json_object_set(obj, "status", gv_json_string("committed"));
    return rest_response_json(obj);
}

GV_HttpResponse *rest_handle_txn_rollback(const GV_HandlerContext *ctx,
                                              const GV_HttpRequest *request) {
    if (!ctx) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error", "No context");
    }
    if (!ctx->txn_registry) {
        return rest_response_error(GV_HTTP_503_SERVICE_UNAVAILABLE, "txn_unavailable",
                                       "Transactions are not enabled on this server");
    }
    GV_JsonValue *body = NULL;
    const char *tid = txn_id_from_body(request, &body);
    if (!tid) {
        if (body) gv_json_free(body);
        return rest_response_error(GV_HTTP_400_BAD_REQUEST, "missing_txn_id",
                                       "Request must include 'txn_id'");
    }
    int rc = txn_registry_rollback(ctx->txn_registry, tid);
    if (body) gv_json_free(body);
    if (rc == -2) {
        return rest_response_error(GV_HTTP_404_NOT_FOUND, "unknown_txn",
                                       "No such transaction");
    }
    if (rc != 0) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "txn_rollback_failed",
                                       "Rollback failed");
    }
    GV_JsonValue *obj = gv_json_object();
    gv_json_object_set(obj, "status", gv_json_string("rolled_back"));
    return rest_response_json(obj);
}

/** @brief Parse the body, pin its txn_id; on success *txn_out is held until txn_registry_put(). */
static GV_HttpResponse *rest_txn_acquire(const GV_HandlerContext *ctx, const GV_HttpRequest *request,
                                         GV_JsonValue **body_out, const char **tid_out,
                                         GV_DBTxn **txn_out) {
    *body_out = NULL;
    *txn_out = NULL;
    if (!ctx || !ctx->db) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error",
                                   "Database not available");
    }
    if (!ctx->txn_registry) {
        return rest_response_error(GV_HTTP_503_SERVICE_UNAVAILABLE, "txn_unavailable",
                                   "Transactions are not enabled on this server");
    }
    const char *tid = txn_id_from_body(request, body_out);
    if (!tid) {
        if (*body_out) gv_json_free(*body_out);
        *body_out = NULL;
        return rest_response_error(GV_HTTP_400_BAD_REQUEST, "missing_txn_id",
                                   "Request must include 'txn_id'");
    }
    GV_DBTxn *txn = txn_registry_get(ctx->txn_registry, tid);
    if (!txn) {
        gv_json_free(*body_out);
        *body_out = NULL;
        return rest_response_error(GV_HTTP_404_NOT_FOUND, "unknown_txn", "No such transaction");
    }
    *tid_out = tid;
    *txn_out = txn;
    return NULL;
}

GV_HttpResponse *rest_handle_txn_vectors(const GV_HandlerContext *ctx,
                                         const GV_HttpRequest *request) {
    GV_JsonValue *body;
    const char *tid = NULL;
    GV_DBTxn *txn;
    GV_HttpResponse *err = rest_txn_acquire(ctx, request, &body, &tid, &txn);
    if (err) return err;

    size_t dim = database_dimension(ctx->db);
    GV_JsonValue *single = gv_json_object_get(body, "data");
    GV_JsonValue *many = gv_json_object_get(body, "vectors");
    size_t n = (many && gv_json_is_array(many)) ? gv_json_array_length(many)
             : (single && gv_json_is_array(single)) ? 1 : 0;
    GV_HttpResponse *resp = NULL;
    float *vec = n ? (float *)gv_alloc(dim * sizeof(float)) : NULL;
    size_t staged = 0;
    if (n == 0) {
        resp = rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_request",
                                   "Missing 'data' or 'vectors' field");
    } else if (!vec) {
        resp = rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "memory_error",
                                   "Failed to allocate memory");
    } else {
        for (size_t i = 0; i < n && !resp; i++) {
            const GV_JsonValue *arr = many ? gv_json_array_get(many, i) : single;
            if (rest_parse_vector(arr, dim, vec) != 0) {
                resp = rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_vector",
                                           "Each vector must hold 'dimension' finite numbers");
            }
        }
        for (size_t i = 0; i < n && !resp; i++) {
            const GV_JsonValue *arr = many ? gv_json_array_get(many, i) : single;
            (void)rest_parse_vector(arr, dim, vec);
            if (db_txn_add_vector(txn, vec, dim) != 0) {
                resp = rest_response_error(GV_HTTP_409_CONFLICT, "txn_stage_failed",
                                           "Transaction is no longer active");
            } else {
                staged++;
            }
        }
    }
    txn_registry_add_staged(ctx->txn_registry, tid, staged, 0);
    gv_free(vec);
    txn_registry_put(ctx->txn_registry, tid);
    gv_json_free(body);
    if (resp) return resp;
    GV_JsonValue *obj = gv_json_object();
    gv_json_object_set(obj, "staged", gv_json_number((double)staged));
    return rest_response_json(obj);
}

GV_HttpResponse *rest_handle_txn_delete(const GV_HandlerContext *ctx,
                                        const GV_HttpRequest *request) {
    GV_JsonValue *body;
    const char *tid = NULL;
    GV_DBTxn *txn;
    GV_HttpResponse *err = rest_txn_acquire(ctx, request, &body, &tid, &txn);
    if (err) return err;

    double idx = -1;
    GV_HttpResponse *resp = NULL;
    if (gv_json_get_number(gv_json_object_get(body, "index"), &idx) != GV_JSON_OK ||
        idx < 0 || idx != floor(idx) || idx >= (double)database_count(ctx->db)) {
        resp = rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_request",
                                   "Request must include a valid 'index'");
    } else if (db_txn_delete(txn, (size_t)idx) != 0) {
        resp = rest_response_error(GV_HTTP_404_NOT_FOUND, "not_found",
                                   "Vector not found or transaction inactive");
    } else {
        txn_registry_add_staged(ctx->txn_registry, tid, 0, 1);
    }
    txn_registry_put(ctx->txn_registry, tid);
    gv_json_free(body);
    return resp ? resp : rest_response_success("Delete staged");
}

GV_HttpResponse *rest_handle_txn_search(const GV_HandlerContext *ctx,
                                        const GV_HttpRequest *request) {
    GV_JsonValue *body;
    const char *tid = NULL;
    GV_DBTxn *txn;
    GV_HttpResponse *err = rest_txn_acquire(ctx, request, &body, &tid, &txn);
    if (err) return err;

    size_t dim = database_dimension(ctx->db);
    double k_num = 10;
    GV_JsonValue *k_val = gv_json_object_get(body, "k");
    GV_HttpResponse *resp = NULL;
    if (k_val && (gv_json_get_number(k_val, &k_num) != GV_JSON_OK || k_num < 1 ||
                  k_num > (double)GV_REST_MAX_K)) {
        resp = rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_request",
                                   "'k' must be between 1 and 65536");
    }
    size_t k = (size_t)k_num;
    float *query = resp ? NULL : (float *)gv_alloc(dim * sizeof(float));
    GV_SearchResult *results = resp ? NULL : (GV_SearchResult *)gv_calloc(k, sizeof(GV_SearchResult));
    if (!resp && (!query || !results)) {
        resp = rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "memory_error",
                                   "Failed to allocate memory");
    } else if (!resp && rest_parse_vector(gv_json_object_get(body, "query"), dim, query) != 0) {
        resp = rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_vector",
                                   "'query' must hold 'dimension' finite numbers");
    }
    GV_DistanceType distance = GV_DISTANCE_EUCLIDEAN;
    if (!resp && parse_distance_type(body, &distance) != 0) {
        resp = rest_distance_error();
    } else if (!resp && api_policy_quota_query(ctx->policy, request->principal) != GV_API_ALLOW) {
        resp = rest_quota_error();
    }
    if (!resp) {
        RestResultShape shape = rest_result_shape(body);
        struct timespec start;
        clock_gettime(CLOCK_MONOTONIC, &start);
        int found = db_txn_search(txn, query, k, results, distance);
        double latency_ms = rest_elapsed_ms(&start);
        resp = found < 0
            ? rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "search_failed", "Search failed")
            : rest_response_search_results(ctx->db, results, found, dim, latency_ms, shape);
    }
    txn_registry_put(ctx->txn_registry, tid);
    gv_free(query);
    gv_free(results);
    gv_json_free(body);
    return resp;
}

/** @brief Validate one insert item (vector + metadata object); NULL when valid, else a static reason. */
static const char *rest_validate_insert_item(const GV_JsonValue *item, size_t dim, float *vec) {
    if (!item || !gv_json_is_object(item)) return "item must be an object";
    const GV_JsonValue *data = gv_json_object_get(item, "data");
    if (!data || !gv_json_is_array(data)) return "missing 'data' array";
    if (gv_json_array_length(data) != dim) return "dimension mismatch";
    if (rest_parse_vector(data, dim, vec) != 0) return "vector values must be finite numbers";
    const GV_JsonValue *meta = gv_json_object_get(item, "metadata");
    if (meta && !gv_json_is_object(meta)) return "'metadata' must be an object";
    if (meta && gv_json_object_length(meta) > GV_REST_MAX_META_PAIRS) return "too many metadata keys";
    return NULL;
}

/** @brief Number of metadata pairs a validated item carries. */
static size_t rest_item_meta_count(const GV_JsonValue *item) {
    const GV_JsonValue *meta = gv_json_object_get(item, "metadata");
    return (meta && gv_json_is_object(meta)) ? gv_json_object_length(meta) : 0;
}

/** @brief Point keys/vals at an item's metadata, stringifying non-string values into @p owned. */
static int rest_item_meta_fill(const GV_JsonValue *item, const char **keys, const char **vals,
                               char **owned, size_t n) {
    if (n == 0) return 0;
    const GV_JsonEntry *entries = gv_json_object_get(item, "metadata")->data.object.entries;
    for (size_t m = 0; m < n; m++) {
        keys[m] = entries[m].key;
        if (gv_json_is_string(entries[m].value)) {
            vals[m] = gv_json_get_string(entries[m].value);
        } else {
            owned[m] = gv_json_stringify(entries[m].value, false);
            vals[m] = owned[m];
            if (owned[m] == NULL) return -1;
        }
    }
    return 0;
}

/** @brief Response reason for a db_add_vectors_ex() item status. */
static const char *rest_batch_reason(int status) {
    switch (status) {
        case GV_BATCH_ENONFINITE: return "vector values must be finite numbers";
        case GV_BATCH_ELIMIT:     return "resource limit reached";
        case GV_BATCH_EINVAL:     return "invalid item";
        default:                  return "insert failed";
    }
}

GV_HttpResponse *rest_handle_vectors_post(const GV_HandlerContext *ctx,
                                              const GV_HttpRequest *request) {
    if (!ctx || !ctx->db) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error",
                                       "Database not available");
    }

    GV_JsonError error;
    GV_JsonValue *body = rest_parse_body(request, &error);
    if (!body) {
        return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_json",
                                       gv_json_error_string(error));
    }

    GV_JsonValue *vectors_arr = gv_json_object_get(body, "vectors");
    int batch = vectors_arr && gv_json_is_array(vectors_arr);
    if (!batch && !(gv_json_object_get(body, "data") && gv_json_is_array(gv_json_object_get(body, "data")))) {
        gv_json_free(body);
        return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_request",
                                   "Missing 'data' or 'vectors' field");
    }

    size_t dim = database_dimension(ctx->db);
    size_t count = batch ? gv_json_array_length(vectors_arr) : 1;
    float *vecs = NULL;
    const char **reasons = NULL;
    if (count > 0) {
        size_t floats;
        if (__builtin_mul_overflow(count, dim, &floats) ||
            floats > SIZE_MAX / sizeof(float) || floats > request->body_length) {
            gv_json_free(body);
            return rest_response_error(GV_HTTP_413_PAYLOAD_TOO_LARGE, "too_large", "Batch too large");
        }
        vecs = (float *)gv_alloc(floats * sizeof(float));
        reasons = (const char **)gv_calloc(count, sizeof(char *));
        if (!vecs || !reasons) {
            gv_free(vecs);
            gv_free(reasons);
            gv_json_free(body);
            return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "memory_error",
                                       "Failed to allocate memory");
        }
    }

    size_t valid = 0;
    for (size_t i = 0; i < count; i++) {
        const GV_JsonValue *item = batch ? gv_json_array_get(vectors_arr, i) : body;
        reasons[i] = rest_validate_insert_item(item, dim, vecs + i * dim);
        if (!reasons[i]) valid++;
    }
    if (!batch && reasons && reasons[0]) {
        const char *why = reasons[0];
        int dim_err = strcmp(why, "dimension mismatch") == 0;
        gv_free(vecs);
        gv_free(reasons);
        gv_json_free(body);
        return rest_response_error(GV_HTTP_400_BAD_REQUEST,
                                   dim_err ? "dimension_mismatch" : "invalid_vector",
                                   dim_err ? "Vector dimension does not match database" : why);
    }

    size_t reserved = 0;
    if (api_policy_quota_reserve_insert(ctx->policy, request->principal, valid, &reserved) !=
        GV_API_ALLOW) {
        gv_free(vecs);
        gv_free(reasons);
        gv_json_free(body);
        return rest_quota_error();
    }

    size_t total_meta = 0;
    for (size_t i = 0; i < count; i++) {
        if (reasons[i]) continue;
        size_t n = rest_item_meta_count(batch ? gv_json_array_get(vectors_arr, i) : body);
        if (__builtin_add_overflow(total_meta, n, &total_meta)) total_meta = SIZE_MAX;
    }
    GV_BatchItem *items = count ? (GV_BatchItem *)gv_calloc(count, sizeof(GV_BatchItem)) : NULL;
    size_t *slots = count ? (size_t *)gv_calloc(count, sizeof(size_t)) : NULL;
    int *status = count ? (int *)gv_calloc(count, sizeof(int)) : NULL;
    const char **mkeys = NULL, **mvals = NULL;
    char **mowned = NULL;
    if (total_meta > 0 && total_meta < SIZE_MAX / sizeof(char *)) {
        mkeys = (const char **)gv_calloc(total_meta, sizeof(char *));
        mvals = (const char **)gv_calloc(total_meta, sizeof(char *));
        mowned = (char **)gv_calloc(total_meta, sizeof(char *));
    }
    if (count > 0 && (!items || !slots || !status ||
                      (total_meta > 0 && (!mkeys || !mvals || !mowned)))) {
        api_policy_quota_finish_insert(ctx->policy, request->principal, reserved, 0, 0);
        gv_free(items); gv_free(slots); gv_free(status);
        gv_free(mkeys); gv_free(mvals); gv_free(mowned);
        gv_free(vecs);
        gv_free(reasons);
        gv_json_free(body);
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "memory_error",
                                   "Failed to allocate memory");
    }

    size_t off = 0;
    for (size_t i = 0; i < count; i++) {
        if (reasons[i]) continue;
        const GV_JsonValue *item = batch ? gv_json_array_get(vectors_arr, i) : body;
        size_t n = rest_item_meta_count(item);
        if (n > 0 && rest_item_meta_fill(item, mkeys + off, mvals + off, mowned + off, n) != 0) {
            reasons[i] = "metadata conversion failed";
        } else {
            items[i].data = vecs + i * dim;
            items[i].dimension = dim;
            items[i].keys = n ? mkeys + off : NULL;
            items[i].values = n ? mvals + off : NULL;
            items[i].n_meta = n;
        }
        off += n;
    }

    int batch_rc = db_add_vectors_ex(ctx->db, items, count, slots, status);
    int not_durable = 0;
    for (size_t i = 0; batch_rc < 0 && i < count; i++) {
        if (!reasons[i] && status[i] == GV_BATCH_OK) not_durable = 1;
    }
    for (size_t m = 0; m < off; m++) gv_free(mowned[m]);
    gv_free(mkeys);
    gv_free(mvals);
    gv_free(mowned);
    gv_free(items);

    GV_JsonValue *indices = gv_json_array();
    GV_JsonValue *errors = gv_json_array();
    size_t inserted = 0;
    for (size_t i = 0; i < count; i++) {
        size_t idx = slots[i];
        if (!reasons[i] && status[i] != GV_BATCH_OK) reasons[i] = rest_batch_reason(status[i]);
        if (reasons[i]) {
            gv_json_array_push(indices, gv_json_null());
            GV_JsonValue *e = gv_json_object();
            gv_json_object_set(e, "item", gv_json_number((double)i));
            gv_json_object_set(e, "error", gv_json_string(reasons[i]));
            gv_json_array_push(errors, e);
        } else {
            gv_json_array_push(indices, gv_json_number((double)idx));
            inserted++;
        }
    }
    api_policy_quota_finish_insert(ctx->policy, request->principal, reserved, inserted,
                                   inserted * dim * sizeof(float));
    gv_free(vecs);
    gv_free(reasons);
    gv_json_free(body);
    gv_free(slots);
    gv_free(status);
    if (not_durable) {
        gv_json_free(indices);
        gv_json_free(errors);
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "wal_fsync_failed",
                                   "Batch applied but the WAL fsync failed; durability not guaranteed");
    }

    GV_JsonValue *response = gv_json_object();
    gv_json_object_set(response, "success", gv_json_bool(inserted == count));
    gv_json_object_set(response, "inserted", gv_json_number((double)inserted));
    gv_json_object_set(response, "failed", gv_json_number((double)(count - inserted)));
    gv_json_object_set(response, "indices", indices);
    gv_json_object_set(response, "errors", errors);

    GV_HttpResponse *http_resp = rest_response_json(response);
    if (http_resp) {
        http_resp->status = inserted == count ? GV_HTTP_201_CREATED
                          : inserted > 0      ? GV_HTTP_200_OK
                          : (!batch ? GV_HTTP_500_INTERNAL_ERROR : GV_HTTP_400_BAD_REQUEST);
    }
    return http_resp;
}

GV_HttpResponse *rest_handle_vectors_get(const GV_HandlerContext *ctx,
                                             const GV_HttpRequest *request,
                                             size_t vector_index) {
    (void)request;

    if (!ctx || !ctx->db) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error",
                                       "Database not available");
    }

    size_t dim = database_dimension(ctx->db);
    float *vec = (float *)gv_alloc((dim ? dim : 1) * sizeof(float));
    if (!vec) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "memory_error",
                                   "Failed to allocate memory");
    }
    GV_Metadata *meta = NULL;
    int rc = db_get_vector_copy(ctx->db, vector_index, vec, dim, &meta);
    if (rc == -1 || rc == -2) {
        gv_free(vec);
        return rest_response_error(GV_HTTP_404_NOT_FOUND, "not_found",
                                   rc == -2 ? "Vector has been deleted" : "Vector not found");
    }
    if (rc != 0) {
        gv_free(vec);
        metadata_free(meta);
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "memory_error",
                                   "Failed to copy vector");
    }

    RestSb sb = {0};
    rest_sb_reserve(&sb, dim * (GV_REST_JSON_NUMBER_MAX + 1) + 64);
    rest_sb_puts(&sb, "{\"index\":");
    rest_sb_number(&sb, (double)vector_index);
    rest_sb_puts(&sb, ",\"data\":[");
    for (size_t i = 0; i < dim; i++) {
        if (i) rest_sb_put(&sb, ",", 1);
        rest_sb_number(&sb, (double)vec[i]);
    }
    rest_sb_puts(&sb, "],\"metadata\":{");
    for (const GV_Metadata *m = meta; m; m = m->next) {
        if (m != meta) rest_sb_put(&sb, ",", 1);
        rest_sb_string(&sb, m->key);
        rest_sb_put(&sb, ":", 1);
        rest_sb_string(&sb, m->value);
    }
    rest_sb_puts(&sb, "}}");
    gv_free(vec);
    metadata_free(meta);
    return rest_sb_response(&sb, GV_HTTP_200_OK, "application/json");
}

GV_HttpResponse *rest_handle_vectors_put(const GV_HandlerContext *ctx,
                                             const GV_HttpRequest *request,
                                             size_t vector_index) {
    if (!ctx || !ctx->db) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error",
                                       "Database not available");
    }

    if (vector_index >= database_count(ctx->db)) {
        return rest_response_error(GV_HTTP_404_NOT_FOUND, "not_found",
                                       "Vector not found");
    }

    GV_JsonError error;
    GV_JsonValue *body = rest_parse_body(request, &error);
    if (!body) {
        return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_json",
                                       gv_json_error_string(error));
    }

    GV_JsonValue *data_arr = gv_json_object_get(body, "data");
    if (data_arr && gv_json_is_array(data_arr)) {
        size_t dim = gv_json_array_length(data_arr);
        if (dim != database_dimension(ctx->db)) {
            gv_json_free(body);
            return rest_response_error(GV_HTTP_400_BAD_REQUEST, "dimension_mismatch",
                                           "Vector dimension does not match database");
        }

    GV_WITH_ARENA(scratch, dim * sizeof(float) + 64) {
        float *vec = (float *)gv_arena_alloc(&scratch, dim * sizeof(float), sizeof(float));
        if (!vec) {
            gv_json_free(body);
            return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "memory_error",
                                           "Failed to allocate memory");
        }

        if (rest_parse_vector(data_arr, dim, vec) != 0) {
            gv_json_free(body);
            return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_vector",
                                           "Vector values must be finite numbers");
        }

        int result = db_update_vector(ctx->db, vector_index, vec, dim);

        if (result != 0) {
            gv_json_free(body);
            return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "update_failed",
                                           "Failed to update vector");
        }
    }
    }

    gv_json_free(body);
    return rest_response_success("Vector updated");
}

GV_HttpResponse *rest_handle_vectors_delete(const GV_HandlerContext *ctx,
                                                const GV_HttpRequest *request,
                                                size_t vector_index) {
    (void)request;

    if (!ctx || !ctx->db) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error",
                                       "Database not available");
    }

    int result = db_delete_vector_by_index(ctx->db, vector_index);
    if (result != 0) {
        return rest_response_error(GV_HTTP_404_NOT_FOUND, "not_found",
                                       "Vector not found or already deleted");
    }
    api_policy_quota_record_delete(ctx->policy, request->principal, 1,
                                   database_dimension(ctx->db) * sizeof(float));

    GV_JsonValue *obj = gv_json_object();
    gv_json_object_set(obj, "success", gv_json_bool(true));
    gv_json_object_set(obj, "deleted_index", gv_json_number((double)vector_index));

    return rest_response_json(obj);
}

GV_HttpResponse *rest_handle_search(const GV_HandlerContext *ctx,
                                        const GV_HttpRequest *request) {
    if (!ctx || !ctx->db) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error",
                                       "Database not available");
    }

    GV_JsonError error;
    GV_JsonValue *body = rest_parse_body(request, &error);
    if (!body) {
        return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_json",
                                       gv_json_error_string(error));
    }

    GV_JsonValue *query_arr = gv_json_object_get(body, "query");
    if (!query_arr || !gv_json_is_array(query_arr)) {
        gv_json_free(body);
        return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_request",
                                       "Missing 'query' array");
    }

    size_t dim = gv_json_array_length(query_arr);
    if (dim != database_dimension(ctx->db)) {
        gv_json_free(body);
        return rest_response_error(GV_HTTP_400_BAD_REQUEST, "dimension_mismatch",
                                       "Query dimension does not match database");
    }

    GV_WITH_ARENA(scratch, GV_REST_ARENA_SEED_BYTES) {
        /* Parse k first, then reserve the arena for BOTH the query and the
         * result buffer up front. Reserving before any gv_arena_alloc means no
         * later allocation grows (reallocs) the arena, which would dangle the
         * `query` pointer we hold across the `results` allocation (CVE-class
         * use-after-free, reachable via a large k). */
        GV_JsonValue *k_val = gv_json_object_get(body, "k");
        double k_num;
        size_t k = 10;
        if (k_val) {
            if (gv_json_get_number(k_val, &k_num) != GV_JSON_OK ||
                !(k_num >= 1 && k_num <= (double)GV_REST_MAX_K)) {
                gv_json_free(body);
                return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_request",
                                               "'k' must be between 1 and 65536");
            }
            k = (size_t)k_num;
        }

        gv_arena_reserve(&scratch,
                         dim * sizeof(float) + k * sizeof(GV_SearchResult) + 128);

        float *query = (float *)gv_arena_alloc(
            &scratch, dim * sizeof(float), sizeof(float));
        if (!query) {
            gv_json_free(body);
            return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "memory_error",
                                           "Failed to allocate memory");
        }

        if (rest_parse_vector(query_arr, dim, query) != 0) {
            gv_json_free(body);
            return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_vector",
                                           "Query values must be finite numbers");
        }

        GV_DistanceType distance;
        if (parse_distance_type(body, &distance) != 0) {
            gv_json_free(body);
            return rest_distance_error();
        }
        RestResultShape shape = rest_result_shape(body);

        if (api_policy_quota_query(ctx->policy, request->principal) != GV_API_ALLOW) {
            gv_json_free(body);
            return rest_quota_error();
        }

        GV_SearchResult *results = (GV_SearchResult *)gv_arena_calloc(
            &scratch, k, sizeof(GV_SearchResult));
        if (!results) {
            gv_json_free(body);
            return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "memory_error",
                                           "Failed to allocate memory");
        }

        struct timespec start;
        clock_gettime(CLOCK_MONOTONIC, &start);
        int found;

        int ids_only = !shape.include_vectors && !shape.include_metadata;
        GV_JsonValue *filter = gv_json_object_get(body, "filter");
        const char *expr = NULL;
        char *expr_owned = NULL;
        const GV_JsonEntry *kv = NULL;
        if (filter && gv_json_is_object(filter) && gv_json_object_length(filter) == 1 &&
            gv_json_is_string(filter->data.object.entries[0].value)) {
            kv = &filter->data.object.entries[0];
        }
        if (filter && gv_json_is_string(filter)) {
            expr = gv_json_get_string(filter);
        } else if (filter && gv_json_is_object(filter) && gv_json_object_length(filter) > 0 &&
                   (ids_only || !kv)) {
            expr_owned = rest_filter_object_to_expr(filter);
            if (expr_owned == NULL && !kv) {
                gv_json_free(body);
                return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_filter",
                                               "Filter fields must be identifiers and values strings, numbers or booleans");
            }
            expr = expr_owned;
        }
        if (expr) {
            found = ids_only
                ? db_search_ids_with_filter_expr(ctx->db, query, k, results, distance, expr)
                : db_search_with_filter_expr(ctx->db, query, k, results, distance, expr);
            if (found < 0) {
                GV_Filter *parsed = filter_parse(expr);
                gv_free(expr_owned);
                if (parsed == NULL) {
                    gv_json_free(body);
                    return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_filter",
                                                   "Filter expression does not parse");
                }
                filter_destroy(parsed);
            } else {
                gv_free(expr_owned);
            }
        } else if (kv) {
            found = db_search_filtered(ctx->db, query, k, results, distance, kv->key,
                                       gv_json_get_string(kv->value));
        } else if (ids_only) {
            found = db_search_ids(ctx->db, query, k, results, distance);
        } else {
            found = db_search(ctx->db, query, k, results, distance);
        }

        double autocut = 0.0;
        GV_JsonValue *autocut_val = gv_json_object_get(body, "autocut");
        if (autocut_val) {
            gv_json_get_number(autocut_val, &autocut);
        }
        if (found > 2 && autocut >= 1.0) {
            float *dists = (float *)gv_alloc((size_t)found * sizeof(float));
            if (dists) {
                for (int i = 0; i < found; i++) dists[i] = results[i].distance;
                size_t keep = gv_autocut(dists, (size_t)found,
                                         autocut > 64.0 ? 64 : (int)autocut);
                gv_free(dists);
                gv_search_results_free(results + keep, (size_t)found - keep);
                found = (int)keep;
            }
        }

        double latency_ms = rest_elapsed_ms(&start);

        gv_json_free(body);

        if (found < 0) {
            return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "search_failed",
                                           "Search operation failed");
        }

        return rest_response_search_results(ctx->db, results, found, database_dimension(ctx->db),
                                            latency_ms, shape);
    }

    return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error",
                                   "Search handler scope failed");
}

GV_HttpResponse *rest_handle_search_range(const GV_HandlerContext *ctx,
                                              const GV_HttpRequest *request) {
    if (!ctx || !ctx->db) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error",
                                       "Database not available");
    }

    GV_JsonError error;
    GV_JsonValue *body = rest_parse_body(request, &error);
    if (!body) {
        return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_json",
                                       gv_json_error_string(error));
    }

    GV_JsonValue *query_arr = gv_json_object_get(body, "query");
    if (!query_arr || !gv_json_is_array(query_arr)) {
        gv_json_free(body);
        return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_request",
                                       "Missing 'query' array");
    }

    size_t dim = gv_json_array_length(query_arr);
    if (dim != database_dimension(ctx->db)) {
        gv_json_free(body);
        return rest_response_error(GV_HTTP_400_BAD_REQUEST, "dimension_mismatch",
                                       "Query dimension does not match database");
    }

    GV_WITH_ARENA(scratch, GV_REST_ARENA_SEED_BYTES) {
        /* Parse max_results, then reserve the arena for query+results up front
         * so the results allocation never reallocs (which would dangle query).
         * See rest_handle_search for the use-after-free this prevents. */
        GV_JsonValue *max_val = gv_json_object_get(body, "max_results");
        double max_num;
        size_t max_results = 100;
        if (max_val) {
            if (gv_json_get_number(max_val, &max_num) != GV_JSON_OK ||
                !(max_num >= 1 && max_num <= (double)GV_REST_MAX_K)) {
                gv_json_free(body);
                return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_request",
                                               "'max_results' must be between 1 and 65536");
            }
            max_results = (size_t)max_num;
        }

        gv_arena_reserve(&scratch,
                         dim * sizeof(float) + max_results * sizeof(GV_SearchResult) + 128);

        float *query = (float *)gv_arena_alloc(
            &scratch, dim * sizeof(float), sizeof(float));
        if (!query) {
            gv_json_free(body);
            return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "memory_error",
                                           "Failed to allocate memory");
        }

        if (rest_parse_vector(query_arr, dim, query) != 0) {
            gv_json_free(body);
            return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_vector",
                                           "Query values must be finite numbers");
        }

        GV_JsonValue *radius_val = gv_json_object_get(body, "radius");
        double radius_num;
        float radius = 1.0f;
        if (radius_val && gv_json_get_number(radius_val, &radius_num) == GV_JSON_OK) {
            if (!isfinite(radius_num) || radius_num < 0 || radius_num > FLT_MAX) {
                gv_json_free(body);
                return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_request",
                                           "'radius' must be a finite non-negative number");
            }
            radius = (float)radius_num;
        }

        GV_DistanceType distance;
        if (parse_distance_type(body, &distance) != 0) {
            gv_json_free(body);
            return rest_distance_error();
        }
        RestResultShape shape = rest_result_shape(body);

        if (api_policy_quota_query(ctx->policy, request->principal) != GV_API_ALLOW) {
            gv_json_free(body);
            return rest_quota_error();
        }

        GV_SearchResult *results = (GV_SearchResult *)gv_arena_calloc(
            &scratch, max_results, sizeof(GV_SearchResult));
        if (!results) {
            gv_json_free(body);
            return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "memory_error",
                                           "Failed to allocate memory");
        }

        struct timespec start;
        clock_gettime(CLOCK_MONOTONIC, &start);
        int found = (!shape.include_vectors && !shape.include_metadata)
                        ? db_range_search_ids(ctx->db, query, radius, results, max_results, distance)
                        : db_range_search(ctx->db, query, radius, results, max_results, distance);
        double latency_ms = rest_elapsed_ms(&start);

        gv_json_free(body);

        if (found < 0) {
            return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "search_failed",
                                           "Range search operation failed");
        }

        return rest_response_search_results(ctx->db, results, found, database_dimension(ctx->db),
                                            latency_ms, shape);
    }

    return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error",
                                   "Search handler scope failed");
}

GV_HttpResponse *rest_handle_search_batch(const GV_HandlerContext *ctx,
                                              const GV_HttpRequest *request) {
    if (!ctx || !ctx->db) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error",
                                       "Database not available");
    }

    GV_JsonError error;
    GV_JsonValue *body = rest_parse_body(request, &error);
    if (!body) {
        return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_json",
                                       gv_json_error_string(error));
    }

    GV_JsonValue *queries_arr = gv_json_object_get(body, "queries");
    if (!queries_arr || !gv_json_is_array(queries_arr)) {
        gv_json_free(body);
        return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_request",
                                       "Missing 'queries' array");
    }

    size_t qcount = gv_json_array_length(queries_arr);
    if (qcount == 0) {
        gv_json_free(body);
        return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_request",
                                       "Empty queries array");
    }
    if (qcount > 10000) {
        gv_json_free(body);
        return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_request",
                                       "Batch query count exceeds maximum of 10000");
    }

    GV_JsonValue *k_val = gv_json_object_get(body, "k");
    double k_num;
    size_t k = 10;
    if (k_val && gv_json_get_number(k_val, &k_num) == GV_JSON_OK) {
        if (k_num < 1 || k_num > (double)GV_REST_MAX_K) {
            gv_json_free(body);
            return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_request",
                                           "'k' must be between 1 and 65536");
        }
        k = (size_t)k_num;
    }

    GV_DistanceType distance;
    if (parse_distance_type(body, &distance) != 0) {
        gv_json_free(body);
        return rest_distance_error();
    }

    GV_WITH_ARENA(scratch, GV_REST_ARENA_SEED_BYTES) {
        size_t total_floats = qcount * database_dimension(ctx->db);

        /* Validate the result count and reserve query+result space up front, so
         * neither allocation reallocs the arena and dangles the other (the
         * use-after-free documented in rest_handle_search). */
        size_t total_results;
        if (__builtin_mul_overflow(qcount, k, &total_results) ||
            total_results > (size_t)GV_REST_MAX_K) {
            gv_json_free(body);
            return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_request",
                                           "Batch result count (queries * k) exceeds maximum of 65536");
        }

        gv_arena_reserve(&scratch,
                         total_floats * sizeof(float) + qcount * sizeof(int) +
                         total_results * sizeof(GV_SearchResult) + 128);

        float *queries = (float *)gv_arena_alloc(
            &scratch, total_floats * sizeof(float), sizeof(float));
        if (!queries) {
            gv_json_free(body);
            return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "memory_error",
                                           "Failed to allocate memory");
        }

        for (size_t q = 0; q < qcount; q++) {
            GV_JsonValue *query_arr = gv_json_array_get(queries_arr, q);
            if (rest_parse_vector(query_arr, database_dimension(ctx->db),
                                  queries + q * database_dimension(ctx->db)) != 0) {
                gv_json_free(body);
                return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_vector",
                                               "Each query must hold 'dimension' finite numbers");
            }
        }

        GV_SearchResult *results = (GV_SearchResult *)gv_arena_calloc(
            &scratch, total_results, sizeof(GV_SearchResult));
        int *found = (int *)gv_arena_calloc(&scratch, qcount, sizeof(int));
        if (!results || !found) {
            gv_json_free(body);
            return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "memory_error",
                                           "Failed to allocate memory");
        }

        if (api_policy_quota_queries(ctx->policy, request->principal, qcount) != GV_API_ALLOW) {
            gv_json_free(body);
            return rest_quota_error();
        }

        struct timespec start;
        clock_gettime(CLOCK_MONOTONIC, &start);
        int failed = db_search_batch_ids(ctx->db, queries, qcount, k, results, distance, found) < 0;
        double latency_ms = rest_elapsed_ms(&start);

        gv_json_free(body);

        if (failed) {
            return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "search_failed",
                                           "Batch search operation failed");
        }

        GV_JsonValue *response = gv_json_object();
        GV_JsonValue *batch_results = gv_json_array();

        for (size_t q = 0; q < qcount; q++) {
            GV_JsonValue *query_results = gv_json_array();
            for (size_t i = 0; i < (size_t)found[q]; i++) {
                const GV_SearchResult *r = &results[q * k + i];
                GV_JsonValue *result_obj = gv_json_object();
                char sid[GV_REST_RESULT_ID_MAX];
                gv_json_object_set(result_obj, "index", gv_json_number((double)r->id));
                if (db_get_id_by_index_copy(ctx->db, r->id, sid, sizeof(sid)) == 0) {
                    gv_json_object_set(result_obj, "id", gv_json_string(sid));
                }
                gv_json_object_set(result_obj, "distance", gv_json_number(r->distance));
                gv_json_array_push(query_results, result_obj);
            }
            gv_json_array_push(batch_results, query_results);
        }

        gv_json_object_set(response, "results", batch_results);
        gv_json_object_set(response, "query_count", gv_json_number((double)qcount));
        gv_json_object_set(response, "latency_ms", gv_json_number(latency_ms));

        return rest_response_json(response);
    }

    return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error",
                                   "Search handler scope failed");
}

/** @brief Queue an admin job on ctx->jobs (202 + job id), or run it inline without a runner. */
static GV_HttpResponse *rest_run_admin_job(const GV_HandlerContext *ctx, const char *kind,
                                           GV_JobFn fn, void *arg, GV_JobFreeFn free_fn,
                                           const char *result_key) {
    if (ctx->jobs) {
        uint64_t id = 0;
        if (admin_jobs_submit(ctx->jobs, kind, fn, arg, free_fn, &id) != 0) {
            if (free_fn) free_fn(arg);
            return rest_response_error(GV_HTTP_503_SERVICE_UNAVAILABLE, "jobs_busy",
                                       "Admin job queue is full; retry later");
        }
        char url[64];
        snprintf(url, sizeof(url), "/jobs/%llu", (unsigned long long)id);
        GV_JsonValue *obj = gv_json_object();
        gv_json_object_set(obj, "job_id", gv_json_number((double)id));
        gv_json_object_set(obj, "kind", gv_json_string(kind));
        gv_json_object_set(obj, "status", gv_json_string("queued"));
        gv_json_object_set(obj, "status_url", gv_json_string(url));
        GV_HttpResponse *resp = rest_response_json(obj);
        if (resp) resp->status = GV_HTTP_202_ACCEPTED;
        return resp;
    }
    char msg[256] = {0};
    int rc = fn(arg, msg, sizeof(msg));
    if (free_fn) free_fn(arg);
    if (rc != 0) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "job_failed",
                                   msg[0] ? msg : "Operation failed");
    }
    GV_JsonValue *obj = gv_json_object();
    gv_json_object_set(obj, "success", gv_json_bool(true));
    gv_json_object_set(obj, result_key ? result_key : "message", gv_json_string(msg));
    return rest_response_json(obj);
}

static int rest_job_compact(void *arg, char *msg, size_t msg_size) {
    int rc = db_compact((GV_Database *)arg);
    snprintf(msg, msg_size, "%s", rc == 0 ? "Compaction completed" : "Compaction operation failed");
    return rc;
}

GV_HttpResponse *rest_handle_compact(const GV_HandlerContext *ctx,
                                         const GV_HttpRequest *request) {
    (void)request;
    if (!ctx || !ctx->db) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error",
                                       "Database not available");
    }
    return rest_run_admin_job(ctx, "compact", rest_job_compact, ctx->db, NULL, NULL);
}

typedef struct {
    GV_Database *db;
    float *data;
    size_t count;
    size_t dim;
} RestTrainJob;

static int rest_job_train(void *arg, char *msg, size_t msg_size) {
    RestTrainJob *job = (RestTrainJob *)arg;
    int rc = db_ivfdisk_train(job->db, job->data, job->count, job->dim);
    snprintf(msg, msg_size, "%s", rc == 0 ? "IVFDisk trained" : "IVFDisk training failed");
    return rc;
}

static void rest_job_train_free(void *arg) {
    RestTrainJob *job = (RestTrainJob *)arg;
    if (!job) return;
    gv_free(job->data);
    gv_free(job);
}

/* POST /ivfdisk/train  body: {"vectors": [[...], [...], ...]} (each of db dimension). */
GV_HttpResponse *rest_handle_ivfdisk_train(const GV_HandlerContext *ctx,
                                           const GV_HttpRequest *request) {
    if (!ctx || !ctx->db) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error", "Database not available");
    }
    GV_JsonError jerr;
    GV_JsonValue *body = rest_parse_body(request, &jerr);
    if (!body) {
        return rest_response_error(GV_HTTP_400_BAD_REQUEST, "bad_json", "Invalid or missing JSON body");
    }
    GV_JsonValue *vectors = gv_json_object_get(body, "vectors");
    if (!vectors || !gv_json_is_array(vectors)) {
        gv_json_free(body);
        return rest_response_error(GV_HTTP_400_BAD_REQUEST, "bad_request", "Expected 'vectors' array");
    }
    size_t count = gv_json_array_length(vectors);
    size_t dim = database_dimension(ctx->db);
    size_t floats;
    if (count == 0 || dim == 0 || __builtin_mul_overflow(count, dim, &floats) ||
        floats > SIZE_MAX / sizeof(float) || floats > request->body_length) {
        gv_json_free(body);
        return rest_response_error(GV_HTTP_400_BAD_REQUEST, "bad_request", "Empty or oversized training set");
    }
    RestTrainJob *job = (RestTrainJob *)gv_calloc(1, sizeof(*job));
    float *data = (float *)gv_alloc(floats * sizeof(float));
    if (!job || !data) {
        gv_free(job);
        gv_free(data);
        gv_json_free(body);
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "memory_error", "Failed to allocate memory");
    }
    for (size_t i = 0; i < count; i++) {
        if (rest_parse_vector(gv_json_array_get(vectors, i), dim, data + i * dim) != 0) {
            gv_free(job);
            gv_free(data);
            gv_json_free(body);
            return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_vector",
                                       "Each training row must hold 'dimension' finite numbers");
        }
    }
    gv_json_free(body);
    job->db = ctx->db;
    job->data = data;
    job->count = count;
    job->dim = dim;
    return rest_run_admin_job(ctx, "ivfdisk_train", rest_job_train, job, rest_job_train_free, NULL);
}

typedef struct {
    GV_Database *db;
    char path[1024];
} RestSaveJob;

static int rest_job_save(void *arg, char *msg, size_t msg_size) {
    RestSaveJob *job = (RestSaveJob *)arg;
    int rc = db_save(job->db, job->path);
    snprintf(msg, msg_size, "%s", rc == 0 ? job->path : "Save operation failed");
    return rc;
}

static void rest_job_free(void *arg) {
    gv_free(arg);
}

GV_HttpResponse *rest_handle_save(const GV_HandlerContext *ctx,
                                      const GV_HttpRequest *request) {
    if (!ctx || !ctx->db) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error",
                                       "Database not available");
    }

    const char *req_path = NULL;
    GV_JsonValue *body = NULL;

    if (request->body && request->body_length > 0) {
        GV_JsonError error;
        body = rest_parse_body(request, &error);
        if (!body) {
            return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_json",
                                       gv_json_error_string(error));
        }
        req_path = gv_json_get_string_path(body, "filepath");
    }

    /* Path traversal / arbitrary write defense: confine the request-supplied
     * path under the configured data directory. Deny by default. */
    const char *base_dir = (ctx->config && ctx->config->data_dir)
                               ? ctx->config->data_dir : "./data";
    RestSaveJob *job = (RestSaveJob *)gv_calloc(1, sizeof(*job));
    if (!job) {
        if (body) gv_json_free(body);
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "memory_error",
                                   "Failed to allocate memory");
    }
    if (server_confine_save_path(base_dir, req_path, job->path, sizeof(job->path)) != 0) {
        gv_free(job);
        if (body) gv_json_free(body);
        return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_path",
                                       "Invalid or unsafe save path");
    }
    if (body) gv_json_free(body);
    job->db = ctx->db;
    return rest_run_admin_job(ctx, "save", rest_job_save, job, rest_job_free, "filepath");
}

GV_HttpResponse *rest_handle_job_status(const GV_HandlerContext *ctx,
                                        const GV_HttpRequest *request, uint64_t job_id) {
    (void)request;
    if (!ctx || !ctx->jobs) {
        return rest_response_error(GV_HTTP_404_NOT_FOUND, "not_found", "No job runner attached");
    }
    GV_JobState state;
    char kind[32], msg[256];
    if (admin_jobs_status(ctx->jobs, job_id, &state, kind, sizeof(kind), msg, sizeof(msg)) != 0) {
        return rest_response_error(GV_HTTP_404_NOT_FOUND, "not_found", "Unknown or expired job");
    }
    GV_JsonValue *obj = gv_json_object();
    gv_json_object_set(obj, "job_id", gv_json_number((double)job_id));
    gv_json_object_set(obj, "kind", gv_json_string(kind));
    gv_json_object_set(obj, "status", gv_json_string(admin_job_state_string(state)));
    if (msg[0]) gv_json_object_set(obj, "message", gv_json_string(msg));
    return rest_response_json(obj);
}

/** @brief Parse a non-empty all-digit decimal path segment into @p out; -1 otherwise. */
static int rest_parse_index(const char *s, uint64_t *out) {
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

uint32_t rest_required_permission(const char *url, GV_HttpMethod method) {
    if (!url) return GV_API_PERM_ADMIN;
    if (method == GV_HTTP_OPTIONS) return 0;
    if (method == GV_HTTP_GET || method == GV_HTTP_HEAD) {
        if (strcmp(url, "/health") == 0 || strcmp(url, "/livez") == 0 ||
            strcmp(url, "/readyz") == 0) {
            return 0;
        }
        if (strncmp(url, "/jobs/", 6) == 0) return GV_API_PERM_ADMIN;
        return GV_API_PERM_READ;
    }
    if (method == GV_HTTP_DELETE) return GV_API_PERM_DELETE;
    if (method == GV_HTTP_PUT) return GV_API_PERM_WRITE;
    if (method == GV_HTTP_POST) {
        if (strcmp(url, "/search") == 0 || strcmp(url, "/search/range") == 0 ||
            strcmp(url, "/search/batch") == 0 || strcmp(url, "/txn/search") == 0) {
            return GV_API_PERM_READ;
        }
        if (strcmp(url, "/vectors") == 0 || strcmp(url, "/txn/begin") == 0 ||
            strcmp(url, "/txn/commit") == 0 || strcmp(url, "/txn/rollback") == 0 ||
            strcmp(url, "/txn/vectors") == 0) {
            return GV_API_PERM_WRITE;
        }
        if (strcmp(url, "/txn/delete") == 0) return GV_API_PERM_DELETE;
        return GV_API_PERM_ADMIN;
    }
    return GV_API_PERM_ADMIN;
}

int rest_request_is_mutation(const char *url, GV_HttpMethod method) {
    if (method == GV_HTTP_GET || method == GV_HTTP_HEAD || method == GV_HTTP_OPTIONS) return 0;
    return (rest_required_permission(url, method) &
            (GV_API_PERM_WRITE | GV_API_PERM_DELETE | GV_API_PERM_ADMIN)) != 0;
}

GV_HttpResponse *rest_route(const GV_HandlerContext *ctx,
                                const GV_HttpRequest *request) {
    if (!ctx || !request || !request->url) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error",
                                       "Invalid request");
    }

    const char *url = request->url;

    char url_path[256];
    const char *query_start = strchr(url, '?');
    if (query_start) {
        size_t len = (size_t)(query_start - url);
        if (len >= sizeof(url_path)) {
            return rest_response_error(GV_HTTP_404_NOT_FOUND, "not_found", "Endpoint not found");
        }
        memcpy(url_path, url, len);
        url_path[len] = '\0';
        url = url_path;
    }

    /* Read-only mode: reject any state-mutating endpoint before dispatch. */
    if (ctx->config && ctx->config->read_only &&
        rest_request_is_mutation(url, request->method)) {
        return rest_response_error(GV_HTTP_403_FORBIDDEN, "read_only",
                                       "Server is in read-only mode");
    }

    GV_HttpMethod m = request->method;
    if (m == GV_HTTP_UNKNOWN) {
        return rest_response_error(GV_HTTP_405_METHOD_NOT_ALLOWED, "method_not_allowed",
                                   "Method not allowed");
    }
    if (m == GV_HTTP_HEAD) m = GV_HTTP_GET;
    if (m == GV_HTTP_GET) {
        if (strcmp(url, "/health") == 0) return rest_handle_health(ctx, request);
        if (strcmp(url, "/health/details") == 0) return rest_handle_health_details(ctx, request);
        if (strcmp(url, "/livez") == 0) return rest_handle_livez(ctx, request);
        if (strcmp(url, "/readyz") == 0) return rest_handle_readyz(ctx, request);
        if (strcmp(url, "/stats") == 0) return rest_handle_stats(ctx, request);
        if (strcmp(url, "/metrics") == 0) return rest_handle_metrics(ctx, request);
        if (strcmp(url, "/graph/stats") == 0) return rest_handle_graph_stats(ctx, request);
        if (strcmp(url, "/kg/expand") == 0) return rest_handle_kg_expand(ctx, request);
        if (strncmp(url, "/jobs/", 6) == 0) {
            uint64_t id;
            if (rest_parse_index(url + 6, &id) == 0) return rest_handle_job_status(ctx, request, id);
        }
    }

    if (m == GV_HTTP_POST) {
        static const struct {
            const char *path;
            GV_HttpResponse *(*fn)(const GV_HandlerContext *, const GV_HttpRequest *);
        } posts[] = {
            {"/txn/begin", rest_handle_txn_begin},
            {"/txn/commit", rest_handle_txn_commit},
            {"/txn/rollback", rest_handle_txn_rollback},
            {"/txn/vectors", rest_handle_txn_vectors},
            {"/txn/delete", rest_handle_txn_delete},
            {"/txn/search", rest_handle_txn_search},
            {"/vectors", rest_handle_vectors_post},
            {"/search", rest_handle_search},
            {"/search/range", rest_handle_search_range},
            {"/search/batch", rest_handle_search_batch},
            {"/graph/wal/attach", rest_handle_graph_wal_attach},
            {"/graph/wal/checkpoint", rest_handle_graph_wal_checkpoint},
            {"/kg/wal/attach", rest_handle_kg_wal_attach},
            {"/kg/wal/checkpoint", rest_handle_kg_wal_checkpoint},
            {"/compact", rest_handle_compact},
            {"/ivfdisk/train", rest_handle_ivfdisk_train},
            {"/save", rest_handle_save},
        };
        for (size_t i = 0; i < sizeof(posts) / sizeof(posts[0]); i++) {
            if (strcmp(url, posts[i].path) == 0) return posts[i].fn(ctx, request);
        }
    }

    if (strncmp(url, "/vectors/", 9) == 0) {
        uint64_t idx;
        if (rest_parse_index(url + 9, &idx) == 0 && idx <= SIZE_MAX) {
            size_t vector_index = (size_t)idx;
            switch (m) {
                case GV_HTTP_GET:
                    return rest_handle_vectors_get(ctx, request, vector_index);
                case GV_HTTP_PUT:
                    return rest_handle_vectors_put(ctx, request, vector_index);
                case GV_HTTP_DELETE:
                    return rest_handle_vectors_delete(ctx, request, vector_index);
                default:
                    return rest_response_error(GV_HTTP_405_METHOD_NOT_ALLOWED,
                                                   "method_not_allowed",
                                                   "Method not allowed for this endpoint");
            }
        }
    }

    return rest_response_error(GV_HTTP_404_NOT_FOUND, "not_found",
                                   "Endpoint not found");
}


/* ── Graph & knowledge-graph endpoints ─────────────────────────────────── */

GV_HttpResponse *rest_handle_graph_stats(const GV_HandlerContext *ctx,
                                         const GV_HttpRequest *request) {
    (void)request;
    if (!ctx || !ctx->graph) {
        return rest_response_error(GV_HTTP_404_NOT_FOUND, "not_found",
                                   "No graph attached to server");
    }
    GV_JsonValue *obj = gv_json_object();
    gv_json_object_set(obj, "node_count",
                    gv_json_number((double)graph_node_count(ctx->graph)));
    gv_json_object_set(obj, "edge_count",
                    gv_json_number((double)graph_edge_count(ctx->graph)));
    gv_json_object_set(obj, "version",
                    gv_json_number((double)graph_version(ctx->graph)));
    return rest_response_json(obj);
}

/** @brief Create directory @p path (owner-only) if it does not exist; errors surface on attach. */
static void rest_mkdir(const char *path) {
#ifdef _WIN32
    (void)_mkdir(path);
#else
    (void)mkdir(path, 0700);
#endif
}

/** @brief 1 when @p a and @p b name the same file (inode match when both exist, else path match). */
static int rest_same_file(const char *a, const char *b) {
    if (!a || !b) return 0;
    struct stat sa, sb;
    if (stat(a, &sa) == 0 && stat(b, &sb) == 0 && sa.st_ino != 0) {
        return sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
    }
    return strcmp(a, b) == 0;
}

/** @brief 1 when graph snapshot @p snap or its "<snap>.wal" would alias the vector database's files. */
static int rest_aliases_db_files(const GV_Database *db, const char *snap) {
    if (!db || !db->filepath) return 0;
    char wal[1100], db_wal[1100];
    snprintf(wal, sizeof(wal), "%s.wal", snap);
    snprintf(db_wal, sizeof(db_wal), "%s.wal", db->filepath);
    const char *db_files[3] = {db->filepath, db->wal_path, db_wal};
    for (size_t i = 0; i < 3; i++) {
        if (rest_same_file(snap, db_files[i]) || rest_same_file(wal, db_files[i])) return 1;
    }
    return 0;
}

/**
 * @brief Shared /graph/wal/attach and /kg/wal/attach: confine {"path"} to data_dir/<subdir>/,
 *        force the @p suffix and refuse anything aliasing the vector database or its WAL.
 */
static GV_HttpResponse *rest_graph_wal_attach(const GV_HandlerContext *ctx,
                                              const GV_HttpRequest *request, int is_kg) {
    const char *subdir = is_kg ? "kg" : "graph";
    const char *suffix = is_kg ? ".gvkg" : ".gvgraph";
    const char *req_path = NULL;
    GV_JsonValue *body = NULL;
    if (request->body && request->body_length > 0) {
        GV_JsonError error;
        body = rest_parse_body(request, &error);
        if (!body) {
            return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_json",
                                       gv_json_error_string(error));
        }
        req_path = gv_json_get_string_path(body, "path");
    }
    if (!req_path || !req_path[0]) req_path = "default";
    size_t rl = strlen(req_path), sl = strlen(suffix);
    int has_suffix = rl >= sl && strcmp(req_path + rl - sl, suffix) == 0;
    char rel[512];
    int n = snprintf(rel, sizeof(rel), "%s/%s%s", subdir, req_path, has_suffix ? "" : suffix);
    if (body) gv_json_free(body);
    const char *base_dir = (ctx->config && ctx->config->data_dir)
                               ? ctx->config->data_dir : "./data";
    char confined[1024];
    if (n < 0 || (size_t)n >= sizeof(rel) ||
        server_confine_save_path(base_dir, rel, confined, sizeof(confined)) != 0) {
        return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_path",
                                   "Invalid or unsafe path");
    }
    char dir[1024];
    snprintf(dir, sizeof(dir), "%s/%s", base_dir, subdir);
    rest_mkdir(base_dir);
    rest_mkdir(dir);
    if (rest_aliases_db_files(ctx->db, confined)) {
        return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_path",
                                   "Path aliases the vector database or its WAL");
    }
    int rc = is_kg ? kg_wal_attach(ctx->kg, confined) : graph_wal_attach(ctx->graph, confined);
    if (rc != 0) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "wal_attach_failed",
                                   "Failed to attach WAL");
    }
    return rest_response_success("WAL attached");
}

GV_HttpResponse *rest_handle_kg_wal_attach(const GV_HandlerContext *ctx,
                                           const GV_HttpRequest *request) {
    if (!ctx || !ctx->kg) {
        return rest_response_error(GV_HTTP_404_NOT_FOUND, "not_found",
                                   "No knowledge graph attached to server");
    }
    return rest_graph_wal_attach(ctx, request, 1);
}

GV_HttpResponse *rest_handle_kg_wal_checkpoint(const GV_HandlerContext *ctx,
                                               const GV_HttpRequest *request) {
    (void)request;
    if (!ctx || !ctx->kg) {
        return rest_response_error(GV_HTTP_404_NOT_FOUND, "not_found",
                                   "No knowledge graph attached to server");
    }
    if (kg_wal_checkpoint(ctx->kg) != 0) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR,
                                   "wal_checkpoint_failed", "No WAL attached");
    }
    return rest_response_success("WAL checkpointed");
}

GV_HttpResponse *rest_handle_graph_wal_attach(const GV_HandlerContext *ctx,
                                              const GV_HttpRequest *request) {
    if (!ctx || !ctx->graph) {
        return rest_response_error(GV_HTTP_404_NOT_FOUND, "not_found",
                                   "No graph attached to server");
    }
    return rest_graph_wal_attach(ctx, request, 0);
}

GV_HttpResponse *rest_handle_graph_wal_checkpoint(const GV_HandlerContext *ctx,
                                                  const GV_HttpRequest *request) {
    (void)request;
    if (!ctx || !ctx->graph) {
        return rest_response_error(GV_HTTP_404_NOT_FOUND, "not_found",
                                   "No graph attached to server");
    }
    if (graph_wal_checkpoint(ctx->graph) != 0) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR,
                                   "wal_checkpoint_failed", "No WAL attached");
    }
    return rest_response_success("WAL checkpointed");
}

GV_HttpResponse *rest_handle_kg_expand(const GV_HandlerContext *ctx,
                                       const GV_HttpRequest *request) {
    if (!ctx || !ctx->kg) {
        return rest_response_error(GV_HTTP_404_NOT_FOUND, "not_found",
                                   "No knowledge graph attached to server");
    }
    uint64_t seeds[64];
    size_t n_seeds = 0;
    long radius = 1;

    if (request->query_string) {
        char val[32];
        for (size_t i = 0; i < 64; i++) {
            uint64_t id;
            if (rest_parse_query_param_nth(request->query_string, "seed", i, val, sizeof(val)) != 0) {
                break;
            }
            if (rest_parse_index(val, &id) != 0) {
                return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_request",
                                           "seed must be a non-negative integer");
            }
            seeds[n_seeds++] = id;
        }
        if (rest_parse_query_param(request->query_string, "radius", val, sizeof(val)) == 0) {
            uint64_t r;
            radius = rest_parse_index(val, &r) == 0 && r <= 8 ? (long)r : -1;
        }
    }

    if (n_seeds == 0 || radius < 1 || radius > 8) {
        return rest_response_error(GV_HTTP_400_BAD_REQUEST, "invalid_request",
                                   "Requires seed=<id> params and radius in [1,8]");
    }

    enum { MAX_TRIPLES = 256 };
    GV_KGTriple *tr = (GV_KGTriple *)gv_calloc(MAX_TRIPLES, sizeof(GV_KGTriple));
    if (!tr) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error",
                                   "Allocation failed");
    }
    int n = kg_expand_context(ctx->kg, seeds, n_seeds, (size_t)radius, tr,
                              MAX_TRIPLES);
    if (n < 0) {
        gv_free(tr);
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error",
                                   "Expansion failed");
    }

    GV_JsonValue *arr = gv_json_array();
    for (int i = 0; i < n; i++) {
        GV_JsonValue *t = gv_json_object();
        gv_json_object_set(t, "subject_id", gv_json_number((double)tr[i].subject_id));
        gv_json_object_set(t, "subject_name",
                        gv_json_string(tr[i].subject_name ? tr[i].subject_name : ""));
        gv_json_object_set(t, "predicate",
                        gv_json_string(tr[i].predicate ? tr[i].predicate : ""));
        gv_json_object_set(t, "object_id", gv_json_number((double)tr[i].object_id));
        gv_json_object_set(t, "object_name",
                        gv_json_string(tr[i].object_name ? tr[i].object_name : ""));
        gv_json_array_push(arr, t);
    }
    kg_free_triples(tr, (size_t)n);
    gv_free(tr);

    GV_JsonValue *obj = gv_json_object();
    gv_json_object_set(obj, "triples", arr);
    gv_json_object_set(obj, "count", gv_json_number((double)n));
    return rest_response_json(obj);
}
