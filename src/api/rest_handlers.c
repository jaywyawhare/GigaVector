/**
 * @file rest_handlers.c
 * @brief REST API endpoint handlers implementation.
 */

#include "core/compat.h"
#include "core/numfmt.h"
#include "api/rest_internal.h"
#include "features/knowledge_graph.h"
#include "features/graph_db.h"
#include "core/memory.h"
#include "core/utils.h"
#include "api/txn_registry.h"
#include "api/api_policy.h"
#include "admin/collections.h"
#include "storage/database.h"
#include "storage/db_index_ops.h"
#include "storage/db_internal.h"

#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <stdarg.h>
#include <time.h>
#include <math.h>
#include <float.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <direct.h>
#endif

/** @brief Milliseconds of monotonic wall time elapsed since @p start. */
double rest_elapsed_ms(const struct timespec *start) {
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

#define REST_NUMBER_MAX 32

/** @brief Ensure room for @p extra more bytes plus a NUL. */
void rest_sb_reserve(RestSb *sb, size_t extra) {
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

void rest_sb_put(RestSb *sb, const char *s, size_t n) {
    rest_sb_reserve(sb, n);
    if (sb->err) return;
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

void rest_sb_puts(RestSb *sb, const char *s) {
    rest_sb_put(sb, s, strlen(s));
}

/** @brief Append @p num formatted exactly as gv_json_stringify formats a number. */
void rest_sb_number(RestSb *sb, double num) {
    if (isnan(num) || isinf(num)) {
        rest_sb_puts(sb, "null");
        return;
    }
    rest_sb_reserve(sb, REST_NUMBER_MAX);
    if (!sb->err) sb->len += (size_t)gv_fmt_double_c(sb->data + sb->len, REST_NUMBER_MAX, num);
}

/** @brief Append @p str as an escaped JSON string (null when NULL). */
void rest_sb_string(RestSb *sb, const char *str) {
    if (!str) {
        rest_sb_puts(sb, "null");
        return;
    }
    const char *end = str + strlen(str);
    rest_sb_reserve(sb, (size_t)(end - str) + 2);
    rest_sb_put(sb, "\"", 1);
    for (const char *c = str; c < end && !sb->err; c++) {
        char esc[8];
        size_t run = gv_json_plain_run(c, (size_t)(end - c));
        rest_sb_put(sb, c, run);
        c += run;
        if (c == end) break;
        switch (*c) {
            case '"':  rest_sb_put(sb, "\\\"", 2); break;
            case '\\': rest_sb_put(sb, "\\\\", 2); break;
            case '\n': rest_sb_put(sb, "\\n", 2); break;
            case '\r': rest_sb_put(sb, "\\r", 2); break;
            case '\t': rest_sb_put(sb, "\\t", 2); break;
            default:
                snprintf(esc, sizeof(esc), "\\u%04x", (unsigned char)*c);
                rest_sb_put(sb, esc, 6);
        }
    }
    rest_sb_put(sb, "\"", 1);
}

/** @brief Turn @p sb into a response that owns its buffer; frees it on failure. */
GV_HttpResponse *rest_sb_response(RestSb *sb, GV_HttpStatus status, const char *ctype) {
    GV_HttpResponse *response = sb->err ? NULL : gv_calloc(1, sizeof(GV_HttpResponse));
    if (!response) {
        gv_free(sb->data);
        sb->data = NULL;
        return rest_memory_error();
    }
    response->body = sb->data;
    response->body_length = sb->len;
    response->status = status;
    response->content_type = ctype;
    sb->data = NULL;
    return response;
}

GV_HttpResponse *rest_quota_error(void) {
    return rest_response_error(GV_HTTP_429_TOO_MANY_REQUESTS, "quota_exceeded",
                               "Principal quota exceeded");
}

GV_HttpResponse *rest_charge_queries(const GV_HandlerContext *ctx, const GV_HttpRequest *request, size_t count) {
    return api_policy_quota_queries(ctx->policy, request->principal, count) == GV_API_ALLOW ? NULL : rest_quota_error();
}

void rest_record_deletes(const GV_HandlerContext *ctx, const GV_HttpRequest *request, size_t count) {
    api_policy_quota_record_delete(ctx->policy, request->principal, count,
                                   count * database_dimension(ctx->db) * sizeof(float));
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

GV_HttpResponse *rest_success_with(const char *key, GV_JsonValue *value) {
    GV_JsonValue *obj = gv_json_object();
    if (!obj) {
        gv_json_free(value);
        return NULL;
    }
    gv_json_object_set(obj, "success", gv_json_bool(true));
    if (value) gv_json_object_set(obj, key, value);
    return rest_response_json(obj);
}

GV_HttpResponse *rest_response_success(const char *message) {
    return rest_success_with("message", message ? gv_json_string(message) : NULL);
}

void rest_response_free(GV_HttpResponse *response) {
    if (!response) return;
    gv_free(response->body);
    gv_free(response);
}

GV_HttpResponse *rest_bad_request(const char *code, const char *message) {
    return rest_response_error(GV_HTTP_400_BAD_REQUEST, code, message);
}

GV_HttpResponse *rest_not_found(const char *message) {
    return rest_response_error(GV_HTTP_404_NOT_FOUND, "not_found", message);
}

GV_HttpResponse *rest_no_database(void) {
    return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error", "Database not available");
}

GV_HttpResponse *rest_memory_error(void) {
    return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "memory_error", "Failed to allocate memory");
}

void rest_sb_vector(RestSb *sb, const float *v, size_t dim) {
    rest_sb_put(sb, "[", 1);
    for (size_t i = 0; i < dim; i++) {
        if (i) rest_sb_put(sb, ",", 1);
        rest_sb_number(sb, (double)v[i]);
    }
    rest_sb_put(sb, "]", 1);
}

void rest_sb_row(RestSb *sb, size_t slot, const char *id) {
    rest_sb_puts(sb, "\"index\":");
    rest_sb_number(sb, (double)slot);
    if (id && id[0]) {
        rest_sb_puts(sb, ",\"id\":");
        rest_sb_string(sb, id);
    }
}

void rest_sb_row_parts(RestSb *sb, const float *vec, size_t dim, const GV_Metadata *meta, RestResultShape shape) {
    if (shape.include_vectors) {
        rest_sb_puts(sb, ",\"data\":");
        rest_sb_vector(sb, vec, dim);
    }
    if (shape.include_metadata) {
        rest_sb_puts(sb, ",\"metadata\":");
        rest_sb_metadata(sb, meta);
    }
}

float *rest_vectors_alloc(size_t n, size_t dim) {
    return (float *)gv_alloc(n * (dim ? dim : 1) * sizeof(float));
}

size_t rest_max_vectors(size_t dim) {
    return GV_REST_MAX_VECTOR_BYTES / sizeof(float) / (dim ? dim : 1);
}

const char *rest_data_dir(const GV_HandlerContext *ctx) {
    return ctx->config && ctx->config->data_dir ? ctx->config->data_dir : "./data";
}

void rest_sb_metadata(RestSb *sb, const GV_Metadata *meta) {
    rest_sb_put(sb, "{", 1);
    for (const GV_Metadata *m = meta; m; m = m->next) {
        if (m != meta) rest_sb_put(sb, ",", 1);
        rest_sb_string(sb, m->key ? m->key : "");
        rest_sb_put(sb, ":", 1);
        rest_sb_string(sb, m->value);
    }
    rest_sb_put(sb, "}", 1);
}

RestResultShape rest_result_shape(const GV_JsonValue *body, RestResultShape defaults) {
    bool b;
    if (gv_json_get_bool(gv_json_object_get(body, "include_vectors"), &b) == GV_JSON_OK) defaults.include_vectors = b;
    if (gv_json_get_bool(gv_json_object_get(body, "include_metadata"), &b) == GV_JSON_OK) defaults.include_metadata = b;
    return defaults;
}

GV_JsonValue *rest_body_object(const GV_HttpRequest *request, GV_HttpResponse **err) {
    GV_JsonError error = GV_JSON_OK;
    GV_JsonValue *body = rest_parse_body(request, &error);
    if (!body) {
        *err = rest_bad_request("invalid_json", gv_json_error_string(error));
    } else if (!gv_json_is_object(body)) {
        gv_json_free(body);
        body = NULL;
        *err = rest_bad_request("invalid_request", "The body must be a JSON object");
    }
    return body;
}

int rest_json_double(const GV_JsonValue *body, const char *key, double *out) {
    const GV_JsonValue *v = gv_json_object_get(body, key);
    double num;
    if (!v) return 0;
    if (gv_json_get_number(v, &num) != GV_JSON_OK || !isfinite(num)) return -1;
    *out = num;
    return 0;
}

int rest_json_size(const GV_JsonValue *body, const char *key, size_t min, size_t max, size_t *out) {
    double num = (double)min;
    if (!gv_json_object_get(body, key)) return 0;
    if (rest_json_double(body, key, &num) != 0 || num < (double)min || num > (double)max || num != floor(num)) {
        return -1;
    }
    *out = (size_t)num;
    return 0;
}

int rest_id_valid(const char *id) {
    if (!id || !id[0]) return 0;
    size_t n = 0;
    for (const unsigned char *c = (const unsigned char *)id; *c;) {
        size_t len = *c < 0x80 ? 1 : (*c & 0xE0) == 0xC0 ? 2 : (*c & 0xF0) == 0xE0 ? 3 : (*c & 0xF8) == 0xF0 ? 4 : 0;
        if (len == 0 || *c < 0x20 || *c == 0x7F || (n += len) > GV_REST_ID_MAX) return 0;
        for (size_t i = 1; i < len; i++) if ((c[i] & 0xC0) != 0x80) return 0;
        c += len;
    }
    return 1;
}

const char *rest_validate_insert_item(const GV_JsonValue *item, size_t dim, float *vec) {
    if (!item || !gv_json_is_object(item)) return "item must be an object";
    const GV_JsonValue *data = gv_json_object_get(item, "data");
    if (!rest_is_vector(data)) return "missing 'data' array";
    if (rest_vector_length(data) != dim) return "dimension mismatch";
    if (rest_parse_vector(data, dim, vec) != 0) return "vector values must be finite numbers";
    const GV_JsonValue *meta = gv_json_object_get(item, "metadata");
    if (meta && !gv_json_is_object(meta)) return "'metadata' must be an object";
    if (meta && gv_json_object_length(meta) > GV_REST_MAX_META_PAIRS) return "too many metadata keys";
    return NULL;
}

void rest_meta_free(RestMeta *m) {
    for (size_t i = 0; m->owned && i < m->n; i++) gv_free(m->owned[i]);
    gv_free(m->keys);
    gv_free(m->vals);
    gv_free(m->owned);
    memset(m, 0, sizeof(*m));
}

int rest_meta_collect(const GV_JsonValue *item, RestMeta *out) {
    memset(out, 0, sizeof(*out));
    const GV_JsonValue *meta = gv_json_object_get(item, "metadata");
    size_t n = meta && gv_json_is_object(meta) ? gv_json_object_length(meta) : 0;
    if (n == 0) return 0;
    out->keys = (const char **)gv_calloc(n, sizeof(char *));
    out->vals = (const char **)gv_calloc(n, sizeof(char *));
    out->owned = (char **)gv_calloc(n, sizeof(char *));
    out->n = n;
    for (size_t i = 0; out->keys && out->vals && out->owned && i < n; i++) {
        const GV_JsonValue *v = gv_json_object_value_at(meta, i);
        out->keys[i] = gv_json_object_key_at(meta, i);
        out->vals[i] = gv_json_is_string(v) ? gv_json_get_string(v)
                                            : (out->owned[i] = gv_json_stringify(v, false));
        if (!out->vals[i]) break;
        if (i + 1 == n) return 0;
    }
    rest_meta_free(out);
    return -1;
}

int rest_caller_may(const GV_HandlerContext *ctx, const GV_HttpRequest *request, uint32_t perm,
                    const char *resource) {
    if (ctx->config && ctx->config->read_only && (perm & ~GV_API_PERM_READ)) return 0;
    if (!ctx->policy) return 1;
    if (!request->identity) return 0;
    if (!resource && ctx->config) resource = ctx->config->rbac_namespace;
    return api_policy_authorize_ns(ctx->policy, request->identity, perm, resource) == GV_API_ALLOW;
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

static const struct { const char *name; GV_IndexType type; } INDEX_NAMES[] = {
    {"kdtree", GV_INDEX_TYPE_KDTREE},   {"hnsw", GV_INDEX_TYPE_HNSW},
    {"ivfpq", GV_INDEX_TYPE_IVFPQ},     {"sparse", GV_INDEX_TYPE_SPARSE},
    {"flat", GV_INDEX_TYPE_FLAT},       {"ivfflat", GV_INDEX_TYPE_IVFFLAT},
    {"pq", GV_INDEX_TYPE_PQ},           {"lsh", GV_INDEX_TYPE_LSH},
    {"ivfsq8", GV_INDEX_TYPE_IVFSQ8},   {"ivfturboquant", GV_INDEX_TYPE_IVFTURBOQUANT},
    {"diskann", GV_INDEX_TYPE_DISKANN}, {"ivfdisk", GV_INDEX_TYPE_IVFDISK},
    {"rabitq", GV_INDEX_TYPE_RABITQ},
};
#define INDEX_COUNT (sizeof(INDEX_NAMES) / sizeof(INDEX_NAMES[0]))

int rest_index_type(const char *name, GV_IndexType *out) {
    for (size_t i = 0; i < INDEX_COUNT; i++) {
        if (strcmp(name, INDEX_NAMES[i].name) != 0) continue;
        *out = INDEX_NAMES[i].type;
        return 0;
    }
    return -1;
}

const char *rest_index_name(GV_IndexType type) {
    for (size_t i = 0; i < INDEX_COUNT; i++) if (INDEX_NAMES[i].type == type) return INDEX_NAMES[i].name;
    return "unknown";
}

int rest_hex_digit(char c) {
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
            int hi = rest_hex_digit(in[i + 1]);
            int lo = rest_hex_digit(in[i + 2]);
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
                return rest_url_decode(eq + 1, part_len - raw_key_len - 1, value_out, value_size) == 0 ? 0 : GV_REST_PARAM_BAD;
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

    return gv_json_parse_strict(request->body, error);
}

static const struct { const char *name; GV_DistanceType metric; } METRIC_NAMES[] = {
    {"euclidean", GV_DISTANCE_EUCLIDEAN}, {"cosine", GV_DISTANCE_COSINE},   {"dot_product", GV_DISTANCE_DOT_PRODUCT},
    {"manhattan", GV_DISTANCE_MANHATTAN}, {"hamming", GV_DISTANCE_HAMMING}, {"jaccard", GV_DISTANCE_JACCARD},
    {"tanimoto", GV_DISTANCE_JACCARD},
};
#define METRIC_COUNT (sizeof(METRIC_NAMES) / sizeof(METRIC_NAMES[0]))

int rest_metric_type(const char *name, GV_DistanceType *out) {
    for (size_t i = 0; i < METRIC_COUNT; i++) {
        if (strcmp(name, METRIC_NAMES[i].name) != 0) continue;
        *out = METRIC_NAMES[i].metric;
        return 0;
    }
    return -1;
}

const char *rest_metric_name(GV_DistanceType metric) {
    for (size_t i = 0; i < METRIC_COUNT; i++) if (METRIC_NAMES[i].metric == metric) return METRIC_NAMES[i].name;
    return "unknown";
}

int rest_json_metric(const GV_JsonValue *body, const char *key, GV_DistanceType *out) {
    const GV_JsonValue *v = gv_json_object_get(body, key);
    if (!v) return 0;
    const char *name = gv_json_get_string(v);
    return name ? rest_metric_type(name, out) : -1;
}

/** @brief 400 response for an unknown metric name under @p key. */
GV_HttpResponse *rest_distance_error(const char *key) {
    char why[128];
    snprintf(why, sizeof(why), "'%s' must be one of euclidean, cosine, dot_product, manhattan, hamming, jaccard", key);
    return rest_bad_request("invalid_distance", why);
}

int rest_is_vector(const GV_JsonValue *v) {
    return gv_json_is_array(v) || gv_json_is_string(v);
}

size_t rest_vector_length(const GV_JsonValue *v) {
    if (!gv_json_is_string(v)) return gv_json_array_length(v);
    const char *text = gv_json_get_string(v);
    size_t n = strlen(text);
    if (n == 0 || n % 4 != 0) return 0;
    size_t bytes = n / 4 * 3 - (text[n - 1] == '=') - (text[n - 1] == '=' && text[n - 2] == '=');
    return bytes % sizeof(float) == 0 ? bytes / sizeof(float) : 0;
}

/** Six-bit value of each base64 character plus REST_B64_OK; 0 for the others. */
#define REST_B64_OK 0x40
static const unsigned char rest_b64[256] = {
    ['A'] = 64, ['B'] = 65, ['C'] = 66, ['D'] = 67, ['E'] = 68, ['F'] = 69, ['G'] = 70, ['H'] = 71,
    ['I'] = 72, ['J'] = 73, ['K'] = 74, ['L'] = 75, ['M'] = 76, ['N'] = 77, ['O'] = 78, ['P'] = 79,
    ['Q'] = 80, ['R'] = 81, ['S'] = 82, ['T'] = 83, ['U'] = 84, ['V'] = 85, ['W'] = 86, ['X'] = 87,
    ['Y'] = 88, ['Z'] = 89, ['a'] = 90, ['b'] = 91, ['c'] = 92, ['d'] = 93, ['e'] = 94, ['f'] = 95,
    ['g'] = 96, ['h'] = 97, ['i'] = 98, ['j'] = 99, ['k'] = 100, ['l'] = 101, ['m'] = 102, ['n'] = 103,
    ['o'] = 104, ['p'] = 105, ['q'] = 106, ['r'] = 107, ['s'] = 108, ['t'] = 109, ['u'] = 110, ['v'] = 111,
    ['w'] = 112, ['x'] = 113, ['y'] = 114, ['z'] = 115, ['0'] = 116, ['1'] = 117, ['2'] = 118, ['3'] = 119,
    ['4'] = 120, ['5'] = 121, ['6'] = 122, ['7'] = 123, ['8'] = 124, ['9'] = 125, ['+'] = 126, ['/'] = 127,
};

/** @brief Decode padded base64 @p text that holds @p n bytes into @p out; 0, or -1 when a character is not base64 or a spare bit is set. */
static int rest_b64_decode(const char *text, unsigned char *out, size_t n) {
    const unsigned char *in = (const unsigned char *)text;
    unsigned char ok = REST_B64_OK;
    size_t i = 0;
    for (; i + 3 <= n; i += 3, in += 4) {
        unsigned char a = rest_b64[in[0]], b = rest_b64[in[1]], c = rest_b64[in[2]], d = rest_b64[in[3]];
        ok &= a & b & c & d;
        out[i] = (unsigned char)(a << 2 | (b >> 4 & 3));
        out[i + 1] = (unsigned char)(b << 4 | (c >> 2 & 15));
        out[i + 2] = (unsigned char)(c << 6 | (d & 63));
    }
    if (i < n) {
        unsigned char a = rest_b64[in[0]], b = rest_b64[in[1]], c = i + 1 < n ? rest_b64[in[2]] : REST_B64_OK;
        ok &= a & b & c;
        if (i + 1 < n ? c & 3 : b & 15) return -1;
        out[i] = (unsigned char)(a << 2 | (b >> 4 & 3));
        if (i + 1 < n) out[i + 1] = (unsigned char)(b << 4 | (c >> 2 & 15));
    }
    return ok ? 0 : -1;
}

/** @brief Read @p dim base64 little-endian floats into @p out; 0, or -1 when one is malformed or not finite. */
static int rest_unpack_vector(const char *text, size_t dim, float *out) {
    if (rest_b64_decode(text, (unsigned char *)out, dim * sizeof(float)) != 0) return -1;
    int bad = 0;
    for (size_t i = 0; i < dim; i++) {
        uint32_t bits;
        memcpy(&bits, &out[i], sizeof(bits));
        if (!GV_LITTLE_ENDIAN) bits = __builtin_bswap32(bits);
        memcpy(&out[i], &bits, sizeof(bits));
        bad |= (bits & 0x7F800000u) == 0x7F800000u;
    }
    return bad ? -1 : 0;
}

int rest_parse_vector(const GV_JsonValue *arr, size_t dim, float *out) {
    if (!rest_is_vector(arr) || rest_vector_length(arr) != dim) return -1;
    if (gv_json_is_string(arr)) return rest_unpack_vector(gv_json_get_string(arr), dim, out);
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

/** @brief "unhealthy" once the log rejects writes, "degraded" when only slower or over a limit, else "healthy". */
static const char *rest_health_status(GV_Database *db) {
    if (db_wal_failed(db)) return "unhealthy";
    return db_health_check(db) == 0 ? "healthy" : "degraded";
}

/** @brief Answer with @p obj and its "status"; 503 unless @p ok. */
static GV_HttpResponse *rest_status(GV_JsonValue *obj, const char *status, int ok) {
    gv_json_object_set(obj, "status", gv_json_string(status));
    GV_HttpResponse *response = rest_response_json(obj);
    if (response && !ok) response->status = GV_HTTP_503_SERVICE_UNAVAILABLE;
    return response;
}

/** @brief Answer with the health of @p db; many deleted rows are no reason to restart or drain a server. */
static GV_HttpResponse *rest_health_response(GV_Database *db, GV_JsonValue *obj) {
    const char *status = rest_health_status(db);
    return rest_status(obj, status, strcmp(status, "unhealthy") != 0);
}

GV_HttpResponse *rest_handle_health(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    (void)request;
    if (!ctx || !ctx->db) return rest_no_database();
    return rest_health_response(ctx->db, gv_json_object());
}

GV_HttpResponse *rest_handle_health_details(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    (void)request;
    if (!ctx || !ctx->db) return rest_no_database();
    GV_JsonValue *obj = gv_json_object();
    gv_json_object_set(obj, "vector_count", gv_json_number((double)database_count(ctx->db)));
    gv_json_object_set(obj, "live_vector_count", gv_json_number((double)database_live_count(ctx->db)));
    gv_json_object_set(obj, "dimension", gv_json_number((double)database_dimension(ctx->db)));
    gv_json_object_set(obj, "open_transactions", gv_json_number((double)txn_registry_count(ctx->txn_registry)));
    return rest_health_response(ctx->db, obj);
}

/** @brief Liveness probe that never touches the database. */
GV_HttpResponse *rest_handle_livez(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    (void)ctx;
    (void)request;
    return rest_status(gv_json_object(), "alive", 1);
}

/** @brief Readiness probe: 200 when the database accepts writes, else 503. */
GV_HttpResponse *rest_handle_readyz(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    (void)request;
    int ready = ctx && ctx->db && !db_wal_failed(ctx->db);
    return rest_status(gv_json_object(), ready ? "ready" : "not_ready", ready);
}

GV_HttpResponse *rest_handle_stats(const GV_HandlerContext *ctx,
                                       const GV_HttpRequest *request) {
    (void)request;

    if (!ctx || !ctx->db) return rest_no_database();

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

/** @brief Append printf-formatted text to @p b, latching an error when it does not fit. */
static void rest_buf_printf(RestSb *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void rest_buf_printf(RestSb *b, const char *fmt, ...) {
    char tmp[512];
    va_list ap;
    va_start(ap, fmt);
    int n = gv_vsnprintf_c(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= sizeof(tmp)) b->err = 1;
    else rest_sb_put(b, tmp, (size_t)n);
}

/** @brief Emit the HELP and TYPE lines of metric @p name. */
static void rest_metrics_head(RestSb *b, const char *name, const char *type, const char *help) {
    rest_buf_printf(b, "# HELP %s %s\n# TYPE %s %s\n", name, help, name, type);
}

/** @brief Emit a whole-number metric. */
static void rest_metrics_count(RestSb *b, const char *name, const char *type, const char *help, double value) {
    rest_metrics_head(b, name, type, help);
    rest_buf_printf(b, "%s %.0f\n", name, value);
}

/** @brief Emit a gauge of @p rate operations per second. */
static void rest_metrics_rate(RestSb *b, const char *name, const char *help, double rate) {
    rest_metrics_head(b, name, "gauge", help);
    rest_buf_printf(b, "%s %.6g\n", name, rate);
}

/** @brief Emit @p h as a Prometheus histogram named @p name, in seconds. */
static void rest_metrics_histogram(RestSb *b, const char *name, const char *help, const GV_LatencyHistogram *h) {
    rest_metrics_head(b, name, "histogram", help);
    uint64_t cum = 0;
    for (size_t i = 0; h->buckets && h->bucket_boundaries && i + 1 < h->bucket_count; i++) {
        cum += h->buckets[i];
        rest_buf_printf(b, "%s_bucket{le=\"%.6g\"} %llu\n", name, h->bucket_boundaries[i] / 1e6,
                        (unsigned long long)cum);
    }
    rest_buf_printf(b, "%s_bucket{le=\"+Inf\"} %llu\n%s_sum %.6f\n%s_count %llu\n", name,
                    (unsigned long long)h->total_samples, name, (double)h->sum_latency_us / 1e6, name,
                    (unsigned long long)h->total_samples);
}

GV_HttpResponse *rest_handle_metrics(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    (void)request;
    if (!ctx || !ctx->db) return rest_no_database();

    GV_DetailedStats ds;
    memset(&ds, 0, sizeof(ds));
    int have_detail = db_get_detailed_stats(ctx->db, &ds) == 0;
    if (!have_detail) {
        db_get_stats(ctx->db, &ds.basic_stats);
        ds.health_status = db_health_check(ctx->db);
    }
    const struct { const char *name, *type, *help; double value; } counts[] = {
        {"gigavector_up", "gauge", "1 when the database is healthy, 0 otherwise.", ds.health_status == 0},
        {"gigavector_health", "gauge", "Health status: 0 healthy, -1 degraded, -2 unhealthy.", ds.health_status},
        {"gigavector_wal_failed", "gauge", "1 when the WAL latched a write or fsync failure.",
         db_wal_failed(ctx->db) == 1},
        {"gigavector_vectors", "gauge", "Vectors currently stored.", (double)database_count(ctx->db)},
        {"gigavector_deleted_vectors", "gauge", "Vectors marked deleted and not yet compacted.",
         (double)ds.deleted_vector_count},
        {"gigavector_dimension", "gauge", "Configured vector dimension.", (double)database_dimension(ctx->db)},
        {"gigavector_memory_bytes", "gauge", "Estimated resident memory in bytes.",
         (double)db_get_memory_usage(ctx->db)},
        {"gigavector_inserts_total", "counter", "Total successful vector insertions.",
         (double)ds.basic_stats.total_inserts},
        {"gigavector_queries_total", "counter", "Total k-NN / filtered / batch queries.",
         (double)ds.basic_stats.total_queries},
        {"gigavector_range_queries_total", "counter", "Total range-search calls.",
         (double)ds.basic_stats.total_range_queries},
        {"gigavector_wal_records_total", "counter", "Total WAL records appended.",
         (double)ds.basic_stats.total_wal_records},
    };
    RestSb b = {0};
    rest_sb_reserve(&b, 8192);
    for (size_t i = 0; i < sizeof(counts) / sizeof(counts[0]); i++) {
        rest_metrics_count(&b, counts[i].name, counts[i].type, counts[i].help, counts[i].value);
    }
    if (have_detail) {
        rest_metrics_rate(&b, "gigavector_queries_per_second", "Recent query rate.", ds.queries_per_second);
        rest_metrics_rate(&b, "gigavector_inserts_per_second", "Recent insert rate.", ds.inserts_per_second);
        rest_metrics_histogram(&b, "gigavector_search_latency_seconds", "Search latency.", &ds.search_latency);
        rest_metrics_histogram(&b, "gigavector_insert_latency_seconds", "Insert latency.", &ds.insert_latency);
        db_free_detailed_stats(&ds);
    }
    if (b.err) {
        gv_free(b.data);
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error", "Failed to render metrics");
    }
    return rest_sb_response(&b, GV_HTTP_200_OK, "text/plain; version=0.0.4; charset=utf-8");
}

static GV_HttpResponse *rest_txn_unavailable(void) {
    return rest_response_error(GV_HTTP_503_SERVICE_UNAVAILABLE, "txn_unavailable",
                               "Transactions are not enabled on this server");
}

static GV_HttpResponse *rest_txn_unknown(void) {
    return rest_response_error(GV_HTTP_404_NOT_FOUND, "unknown_txn", "No such transaction");
}

/** @brief Read "txn_id" from the body; NULL with *@p tid borrowed from *@p body (to free), else the response. */
static GV_HttpResponse *rest_txn_id(const GV_HandlerContext *ctx, const GV_HttpRequest *request, GV_JsonValue **body,
                                    const char **tid) {
    *body = NULL;
    *tid = NULL;
    if (!ctx->txn_registry) return rest_txn_unavailable();
    *body = rest_parse_body(request, NULL);
    if (*body) *tid = gv_json_get_string_path(*body, "txn_id");
    if (*tid) return NULL;
    gv_json_free(*body);
    *body = NULL;
    return rest_bad_request("missing_txn_id", "Request must include 'txn_id'");
}

static void rest_release_collection(void *col) {
    collection_release((GV_Collection *)col);
}

GV_HttpResponse *rest_handle_txn_begin(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    (void)request;
    if (!ctx || !ctx->db) return rest_no_database();
    if (!ctx->txn_registry) return rest_txn_unavailable();
    char token[GV_TXN_TOKEN_SIZE];
    collection_retain(ctx->held);
    if (txn_registry_begin_owned(ctx->txn_registry, ctx->db, ctx->held, ctx->held ? rest_release_collection : NULL,
                                 token, sizeof(token)) != 0) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "txn_begin_failed", "Failed to begin transaction");
    }
    GV_JsonValue *obj = gv_json_object();
    gv_json_object_set(obj, "txn_id", gv_json_string(token));
    return rest_response_json(obj);
}

/** @brief Parse the body and pin its transaction; on success it is held until txn_registry_put(). */
static GV_HttpResponse *rest_txn_acquire(const GV_HandlerContext *ctx, const GV_HttpRequest *request,
                                         GV_JsonValue **body, const char **tid, GV_DBTxn **txn) {
    GV_HttpResponse *err = rest_txn_id(ctx, request, body, tid);
    if (err) return err;
    *txn = txn_registry_serves(ctx->txn_registry, *tid, ctx->db) ? txn_registry_get(ctx->txn_registry, *tid) : NULL;
    if (*txn) return NULL;
    gv_json_free(*body);
    return rest_txn_unknown();
}

GV_HttpResponse *rest_handle_txn_commit(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    if (!ctx) return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error", "No context");
    GV_JsonValue *body;
    const char *tid;
    GV_DBTxn *txn;
    GV_HttpResponse *err = rest_txn_acquire(ctx, request, &body, &tid, &txn);
    if (err) return err;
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
    size_t added = rc == GV_TXN_OK ? inserts : 0;
    api_policy_quota_finish_insert(ctx->policy, request->principal, reserved, added,
                                   added * database_dimension(ctx->db) * sizeof(float));
    if (rc == GV_TXN_OK) rest_record_deletes(ctx, request, deletes);

    if (rc == -2) return rest_txn_unknown();
    if (rc == GV_TXN_CONFLICT) {
        return rest_response_error(GV_HTTP_409_CONFLICT, "txn_conflict",
                                   "Transaction aborted due to a write-write conflict");
    }
    if (rc != GV_TXN_OK) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "txn_commit_failed", "Commit failed");
    }
    return rest_status(gv_json_object(), "committed", 1);
}

GV_HttpResponse *rest_handle_txn_rollback(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    if (!ctx) return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "internal_error", "No context");
    GV_JsonValue *body;
    const char *tid;
    GV_HttpResponse *err = rest_txn_id(ctx, request, &body, &tid);
    if (err) return err;
    int rc = txn_registry_serves(ctx->txn_registry, tid, ctx->db)
                 ? txn_registry_rollback(ctx->txn_registry, tid) : -2;
    gv_json_free(body);
    if (rc == -2) return rest_txn_unknown();
    if (rc != 0) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "txn_rollback_failed", "Rollback failed");
    }
    return rest_status(gv_json_object(), "rolled_back", 1);
}

GV_HttpResponse *rest_handle_txn_vectors(const GV_HandlerContext *ctx,
                                         const GV_HttpRequest *request) {
    if (!ctx || !ctx->db) return rest_no_database();
    GV_JsonValue *body;
    const char *tid;
    GV_DBTxn *txn;
    GV_HttpResponse *err = rest_txn_acquire(ctx, request, &body, &tid, &txn);
    if (err) return err;

    size_t dim = database_dimension(ctx->db);
    GV_JsonValue *single = gv_json_object_get(body, "data");
    GV_JsonValue *many = gv_json_object_get(body, "vectors");
    size_t n = (many && gv_json_is_array(many)) ? gv_json_array_length(many)
             : rest_is_vector(single) ? 1 : 0;
    GV_HttpResponse *resp = NULL;
    float *vec = n ? rest_vectors_alloc(1, dim) : NULL;
    size_t staged = 0;
    if (n == 0) {
        resp = rest_bad_request("invalid_request", "Missing 'data' or 'vectors' field");
    } else if (!vec) {
        resp = rest_memory_error();
    } else {
        for (size_t i = 0; i < n && !resp; i++) {
            const GV_JsonValue *arr = many ? gv_json_array_get(many, i) : single;
            if (rest_parse_vector(arr, dim, vec) != 0) {
                resp = rest_bad_request("invalid_vector", "Each vector must hold 'dimension' finite numbers");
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
    if (!ctx || !ctx->db) return rest_no_database();
    GV_JsonValue *body;
    const char *tid;
    GV_DBTxn *txn;
    GV_HttpResponse *err = rest_txn_acquire(ctx, request, &body, &tid, &txn);
    if (err) return err;

    double idx = -1;
    GV_HttpResponse *resp = NULL;
    if (gv_json_get_number(gv_json_object_get(body, "index"), &idx) != GV_JSON_OK ||
        idx < 0 || idx != floor(idx) || idx >= (double)database_count(ctx->db)) {
        resp = rest_bad_request("invalid_request", "Request must include a valid 'index'");
    } else if (db_txn_delete(txn, (size_t)idx) != 0) {
        resp = rest_not_found("Vector not found or transaction inactive");
    } else {
        txn_registry_add_staged(ctx->txn_registry, tid, 0, 1);
    }
    txn_registry_put(ctx->txn_registry, tid);
    gv_json_free(body);
    return resp ? resp : rest_response_success("Delete staged");
}

GV_HttpResponse *rest_handle_txn_search(const GV_HandlerContext *ctx,
                                        const GV_HttpRequest *request) {
    if (!ctx || !ctx->db) return rest_no_database();
    GV_JsonValue *body;
    const char *tid;
    GV_DBTxn *txn;
    GV_HttpResponse *err = rest_txn_acquire(ctx, request, &body, &tid, &txn);
    if (err) return err;

    size_t dim = database_dimension(ctx->db);
    double k_num = 10;
    GV_JsonValue *k_val = gv_json_object_get(body, "k");
    GV_HttpResponse *resp = NULL;
    if (k_val && (gv_json_get_number(k_val, &k_num) != GV_JSON_OK || k_num < 1 ||
                  k_num > (double)GV_REST_MAX_K)) {
        resp = rest_bad_request("invalid_request", "'k' must be between 1 and 65536");
    }
    size_t k = (size_t)k_num;
    float *query = resp ? NULL : rest_vectors_alloc(1, dim);
    GV_SearchResult *results = resp ? NULL : (GV_SearchResult *)gv_calloc(k, sizeof(GV_SearchResult));
    if (!resp && (!query || !results)) {
        resp = rest_memory_error();
    } else if (!resp && rest_parse_vector(gv_json_object_get(body, "query"), dim, query) != 0) {
        resp = rest_bad_request("invalid_vector", "'query' must hold 'dimension' finite numbers");
    }
    GV_DistanceType distance = db_default_metric(ctx->db);
    if (!resp && rest_json_metric(body, "distance", &distance) != 0) {
        resp = rest_distance_error("distance");
    } else if (!resp) {
        resp = rest_charge_queries(ctx, request, 1);
    }
    if (!resp) {
        RestResultShape shape = rest_result_shape(body, (RestResultShape){0, 1});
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

static GV_HttpResponse *rest_no_graph(void) {
    return rest_not_found("No graph attached to server");
}

static GV_HttpResponse *rest_no_kg(void) {
    return rest_not_found("No knowledge graph attached to server");
}

GV_HttpResponse *rest_handle_graph_stats(const GV_HandlerContext *ctx,
                                         const GV_HttpRequest *request) {
    (void)request;
    if (!ctx || !ctx->graph) return rest_no_graph();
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

/** @brief Compare the inodes of @p a and @p b: 1 when equal, 0 when not, -1 when one is missing or has none. */
static int rest_same_inode(const char *a, const char *b) {
    struct stat sa, sb;
    if (stat(a, &sa) != 0 || stat(b, &sb) != 0 || sa.st_ino == 0) return -1;
    return sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
}

/** @brief Copy the directory of @p path to @p dir ("." when it names none) and return its last component. */
static const char *rest_split_path(const char *path, char *dir, size_t size) {
    const char *name = path;
    for (const char *p = path; *p; p++) {
        if (*p == '/' || (*p == '\\' && GV_PATH_BACKSLASH)) name = p + 1;
    }
    snprintf(dir, size, "%.*s", name > path ? (int)(name - path) : 1, name > path ? path : ".");
    return name;
}

/** @brief 1 when @p a and @p b name the same file; one that does not exist yet goes by directory and caseless name. */
static int rest_same_file(const char *a, const char *b) {
    char dir_a[1100], dir_b[1100];
    if (!a || !b) return 0;
    int same = rest_same_inode(a, b);
    if (same >= 0) return same;
    if (strcasecmp(rest_split_path(a, dir_a, sizeof(dir_a)), rest_split_path(b, dir_b, sizeof(dir_b))) != 0) return 0;
    same = rest_same_inode(dir_a, dir_b);
    return same >= 0 ? same : db_same_file(dir_a, dir_b);
}

/** @brief 1 when @p path is @p own, or @p own with a further suffix or component. */
static int rest_extends_file(const char *path, const char *own) {
    char head[1100];
    for (size_t n = 0; own && n < sizeof(head); n++) {
        head[n] = '\0';
        if (strchr("./\\", path[n]) && rest_same_file(head, own)) return 1;
        if (path[n] == '\0') break;
        head[n] = path[n];
    }
    return 0;
}

int rest_is_side_file(const GV_Database *db, const char *path) {
    static const char *const suffixes[] = {"wal", "text", "ids", "diskann", "ivfdisk", "repl", "lock"};
    char own[1100];
    if (!db->filepath) return 0;
    for (size_t i = 0; i < sizeof(suffixes) / sizeof(suffixes[0]); i++) {
        snprintf(own, sizeof(own), "%s.%s", db->filepath, suffixes[i]);
        if (rest_extends_file(path, own)) return 1;
    }
    return rest_extends_file(path, db->wal_path);
}

int rest_aliases_db_files(const GV_Database *db, const char *snap) {
    if (!db || !db->filepath) return 0;
    char wal[1100];
    snprintf(wal, sizeof(wal), "%s.wal", snap);
    return rest_same_file(snap, db->filepath) || rest_is_side_file(db, snap) ||
           rest_same_file(wal, db->filepath) || rest_is_side_file(db, wal);
}

/** @brief Shared /graph/wal/attach and /kg/wal/attach: confine {"path"} to data_dir and refuse database aliases. */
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
            return rest_bad_request("invalid_json", gv_json_error_string(error));
        }
        req_path = gv_json_get_string_path(body, "path");
    }
    if (!req_path || !req_path[0]) req_path = "default";
    size_t rl = strlen(req_path), sl = strlen(suffix);
    int has_suffix = rl >= sl && strcmp(req_path + rl - sl, suffix) == 0;
    char rel[512];
    int n = snprintf(rel, sizeof(rel), "%s/%s%s", subdir, req_path, has_suffix ? "" : suffix);
    if (body) gv_json_free(body);
    const char *base_dir = rest_data_dir(ctx);
    char confined[1024];
    if (n < 0 || (size_t)n >= sizeof(rel) ||
        server_confine_save_path(base_dir, rel, confined, sizeof(confined)) != 0) {
        return rest_bad_request("invalid_path", "Invalid or unsafe path");
    }
    char dir[1024];
    snprintf(dir, sizeof(dir), "%s/%s", base_dir, subdir);
    rest_mkdir(base_dir);
    rest_mkdir(dir);
    if (rest_aliases_db_files(ctx->db, confined)) {
        return rest_bad_request("invalid_path", "Path aliases the vector database or its WAL");
    }
    int rc = is_kg ? kg_wal_attach(ctx->kg, confined) : graph_wal_attach(ctx->graph, confined);
    if (rc != 0) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "wal_attach_failed",
                                   "Failed to attach WAL");
    }
    return rest_response_success("WAL attached");
}

static GV_HttpResponse *rest_checkpointed(int rc) {
    if (rc == 0) return rest_response_success("WAL checkpointed");
    return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "wal_checkpoint_failed", "No WAL attached");
}

GV_HttpResponse *rest_handle_kg_wal_attach(const GV_HandlerContext *ctx,
                                           const GV_HttpRequest *request) {
    if (!ctx || !ctx->kg) return rest_no_kg();
    return rest_graph_wal_attach(ctx, request, 1);
}

GV_HttpResponse *rest_handle_kg_wal_checkpoint(const GV_HandlerContext *ctx,
                                               const GV_HttpRequest *request) {
    (void)request;
    if (!ctx || !ctx->kg) return rest_no_kg();
    return rest_checkpointed(kg_wal_checkpoint(ctx->kg));
}

GV_HttpResponse *rest_handle_graph_wal_attach(const GV_HandlerContext *ctx,
                                              const GV_HttpRequest *request) {
    if (!ctx || !ctx->graph) return rest_no_graph();
    return rest_graph_wal_attach(ctx, request, 0);
}

GV_HttpResponse *rest_handle_graph_wal_checkpoint(const GV_HandlerContext *ctx,
                                                  const GV_HttpRequest *request) {
    (void)request;
    if (!ctx || !ctx->graph) return rest_no_graph();
    return rest_checkpointed(graph_wal_checkpoint(ctx->graph));
}

GV_HttpResponse *rest_handle_kg_expand(const GV_HandlerContext *ctx,
                                       const GV_HttpRequest *request) {
    if (!ctx || !ctx->kg) return rest_no_kg();
    uint64_t seeds[64];
    size_t n_seeds = 0;
    long radius = 1;

    if (request->query_string) {
        char val[32];
        for (size_t i = 0; i < 64; i++) {
            uint64_t id;
            int rc = rest_parse_query_param_nth(request->query_string, "seed", i, val, sizeof(val));
            if (rc == -1) break;
            if (rc != 0 || rest_parse_index(val, &id) != 0) {
                return rest_bad_request("invalid_request", "seed must be a non-negative integer");
            }
            seeds[n_seeds++] = id;
        }
        int rc = rest_parse_query_param(request->query_string, "radius", val, sizeof(val));
        if (rc != -1) {
            uint64_t r;
            radius = rc == 0 && rest_parse_index(val, &r) == 0 && r <= 8 ? (long)r : -1;
        }
    }

    if (n_seeds == 0 || radius < 1 || radius > 8) {
        return rest_bad_request("invalid_request", "Requires seed=<id> params and radius in [1,8]");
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
