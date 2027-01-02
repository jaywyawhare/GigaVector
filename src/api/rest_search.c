/**
 * @file rest_search.c
 * @brief REST vector search routes: k-NN, range and batch, each with filters and per-query tuning.
 */
#include "api/rest_internal.h"

#include <ctype.h>
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "api/api_policy.h"
#include "core/memory.h"
#include "core/numfmt.h"
#include "core/scope.h"
#include "core/utils.h"
#include "search/score_threshold.h"
#include "storage/db_index_ops.h"
#include "storage/db_internal.h"

#define REST_MAX_BATCH 10000u
#define REST_SEARCH_RETRIES 8

/** @brief 1 when @p key can stand unquoted in a filter expression. */
static int rest_filter_key_ok(const char *key) {
    if (!(isalpha((unsigned char)key[0]) || key[0] == '_')) return 0;
    for (const char *c = key + 1; *c; c++) {
        if (!(isalnum((unsigned char)*c) || *c == '_' || *c == '.')) return 0;
    }
    return 1;
}

/** @brief Render {"field": value, ...} as an AND of equalities; NULL on bad input. */
static char *rest_filter_object_to_expr(const GV_JsonValue *filter) {
    size_t n = gv_json_object_length(filter);
    RestSb sb = {0};
    for (size_t i = 0; i < n; i++) {
        const char *key = gv_json_object_key_at(filter, i);
        const GV_JsonValue *v = gv_json_object_value_at(filter, i);
        if (!rest_filter_key_ok(key)) goto bad;
        if (i) rest_sb_puts(&sb, " AND ");
        rest_sb_puts(&sb, key);
        rest_sb_puts(&sb, " == ");
        if (gv_json_is_string(v)) {
            rest_sb_puts(&sb, "\"");
            for (const char *c = gv_json_get_string(v); *c; c++) {
                if (*c == '"' || *c == '\\') rest_sb_puts(&sb, "\\");
                rest_sb_put(&sb, c, 1);
            }
            rest_sb_puts(&sb, "\"");
        } else if (gv_json_is_number(v)) {
            double num = 0.0;
            char tmp[64];
            gv_json_get_number(v, &num);
            if (!isfinite(num)) goto bad;
            gv_snprintf_c(tmp, sizeof(tmp), "%.17g", num);
            rest_sb_puts(&sb, tmp);
        } else if (gv_json_is_bool(v)) {
            bool b = false;
            gv_json_get_bool(v, &b);
            rest_sb_puts(&sb, b ? "\"true\"" : "\"false\"");
        } else {
            goto bad;
        }
    }
    if (sb.err || n == 0) goto bad;
    return sb.data;
bad:
    gv_free(sb.data);
    return NULL;
}

int rest_filter_text(const GV_JsonValue *body, char **out) {
    const GV_JsonValue *filter = gv_json_object_get(body, "filter");
    *out = NULL;
    if (!filter || gv_json_is_null(filter) || (gv_json_is_object(filter) && gv_json_object_length(filter) == 0)) return 0;
    if (gv_json_is_string(filter)) *out = gv_dup_cstr(gv_json_get_string(filter));
    else if (gv_json_is_object(filter)) *out = rest_filter_object_to_expr(filter);
    return *out ? 0 : -1;
}

GV_HttpResponse *rest_filter_parse(const GV_JsonValue *body, RestFilter *out) {
    memset(out, 0, sizeof(*out));
    const GV_JsonValue *filter = gv_json_object_get(body, "filter");
    if (!filter || gv_json_is_null(filter)) return NULL;
    if (gv_json_is_object(filter)) {
        size_t n = gv_json_object_length(filter);
        if (n == 0) return NULL;
        if (n == 1 && gv_json_is_string(gv_json_object_value_at(filter, 0))) {
            out->key = gv_json_object_key_at(filter, 0);
            out->value = gv_json_get_string(gv_json_object_value_at(filter, 0));
            return NULL;
        }
        char *expr = rest_filter_object_to_expr(filter);
        if (expr) out->expr = filter_parse(expr);
        gv_free(expr);
        if (out->expr) return NULL;
        return rest_bad_request("invalid_filter",
                                "Filter fields must be identifiers and values strings, numbers or booleans");
    }
    if (gv_json_is_string(filter)) out->expr = filter_parse(gv_json_get_string(filter));
    if (!out->expr) return rest_bad_request("invalid_filter", "Filter expression does not parse");
    const char *key = NULL, *value = NULL;
    if (filter_single_equality(out->expr, &key, &value)) {
        out->key = key;
        out->value = value;
    }
    return NULL;
}

int rest_filter_active(const RestFilter *f) {
    return f->key != NULL || f->expr != NULL;
}

int rest_filter_matches(const RestFilter *f, const GV_Metadata *m) {
    if (f->expr) return filter_eval_metadata(f->expr, m) == 1;
    for (; f->key && m; m = m->next) {
        if (m->key && m->value && strcmp(m->key, f->key) == 0) return strcmp(m->value, f->value) == 0;
    }
    return f->key == NULL;
}

void rest_filter_free(RestFilter *f) {
    if (f->expr) filter_destroy(f->expr);
    memset(f, 0, sizeof(*f));
}

/** @brief Fill @p spec from @p q's metric and filter. */
static void rest_knn_spec(const GV_Database *db, const RestKnn *q, int materialize, GV_DbSearchSpec *spec) {
    db_search_spec_init(spec, db, q->metric);
    spec->materialize = materialize;
    if (q->filter.key) {
        spec->filter_key = q->filter.key;
        spec->filter_value = q->filter.value;
    } else {
        spec->filter = q->filter.expr;
    }
}

GV_HttpResponse *rest_knn_parse(const GV_JsonValue *body, const GV_Database *db, RestResultShape defaults, RestKnn *out) {
    memset(out, 0, sizeof(*out));
    out->k = 10;
    out->metric = db_default_metric(db);
    if (rest_json_size(body, "k", 1, GV_REST_MAX_K, &out->k) != 0) {
        return rest_bad_request("invalid_request", "'k' must be between 1 and 65536");
    }
    if (rest_json_size(body, "ef_search", 1, GV_REST_MAX_EF, &out->ef) != 0 ||
        rest_json_size(body, "nprobe", 1, GV_REST_MAX_EF, &out->nprobe) != 0) {
        return rest_bad_request("invalid_request", "'ef_search' and 'nprobe' must be between 1 and 65536");
    }
    if (rest_json_metric(body, "distance", &out->metric) != 0) return rest_distance_error("distance");
    out->shape = rest_result_shape(body, defaults);
    if (out->shape.include_vectors && out->k > rest_max_vectors(database_dimension(db))) {
        return rest_bad_request("too_large", "Response too large; lower 'k' or leave include_vectors out");
    }
    return rest_filter_parse(body, &out->filter);
}

void rest_knn_free(RestKnn *q) {
    gv_free(q->query);
    q->query = NULL;
    rest_filter_free(&q->filter);
}

GV_SearchOverride rest_knn_tune(const RestKnn *q) {
    return gv_search_override_set((GV_SearchOverride){.ef_search = q->ef, .nprobe = q->nprobe});
}

int rest_knn_run(const GV_Database *db, const RestKnn *q, const float *query, size_t k, int materialize,
                 GV_SearchResult *out) {
    GV_DbSearchSpec spec;
    rest_knn_spec(db, q, materialize, &spec);
    GV_SearchOverride prev = rest_knn_tune(q);
    int found = db_search_spec(db, query, k, out, &spec);
    gv_search_override_restore(prev);
    return found;
}

/** @brief What the results of a search have to hold to be rendered as @p shape. */
static int rest_result_copies(RestResultShape shape) {
    return shape.include_vectors ? GV_RESULT_ROWS : shape.include_metadata ? GV_RESULT_METADATA : GV_RESULT_IDS;
}

/** @brief Look up the string id of every hit into @p ids (count * GV_REST_RESULT_ID_MAX bytes). */
static void rest_result_ids(const GV_Database *db, const GV_SearchResult *r, size_t n, char *ids) {
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    for (size_t i = 0; i < n; i++) {
        char *id = ids + i * GV_REST_RESULT_ID_MAX;
        if (point_id_reverse_lookup_copy(db->id_map, r[i].id, id, GV_REST_RESULT_ID_MAX) != 0) id[0] = '\0';
    }
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
}

/** @brief Append a JSON array of hits. */
static void rest_emit_hits(RestSb *sb, const GV_SearchResult *r, size_t n, const char *ids, size_t dim,
                           RestResultShape shape) {
    rest_sb_puts(sb, "[");
    for (size_t i = 0; i < n; i++) {
        rest_sb_puts(sb, i ? ",{" : "{");
        rest_sb_row(sb, r[i].id, ids + i * GV_REST_RESULT_ID_MAX);
        rest_sb_puts(sb, ",\"distance\":");
        rest_sb_number(sb, r[i].distance);
        if (r[i].vector) rest_sb_row_parts(sb, r[i].vector->data, dim, r[i].vector->metadata, shape);
        rest_sb_puts(sb, "}");
    }
    rest_sb_puts(sb, "]");
}

GV_HttpResponse *rest_response_search_results(const GV_Database *db, GV_SearchResult *results, int found,
                                              size_t dim, double latency_ms, RestResultShape shape) {
    size_t n = found > 0 ? (size_t)found : 0;
    char *ids = (char *)gv_alloc((n + 1) * GV_REST_RESULT_ID_MAX);
    if (!ids) {
        gv_search_results_free(results, n);
        return rest_memory_error();
    }
    rest_result_ids(db, results, n, ids);
    RestSb sb = {0};
    rest_sb_puts(&sb, "{\"results\":");
    rest_emit_hits(&sb, results, n, ids, dim, shape);
    rest_sb_puts(&sb, ",\"count\":");
    rest_sb_number(&sb, (double)found);
    rest_sb_puts(&sb, ",\"latency_ms\":");
    rest_sb_number(&sb, latency_ms);
    rest_sb_puts(&sb, "}");
    gv_free(ids);
    gv_search_results_free(results, n);
    return rest_sb_response(&sb, GV_HTTP_200_OK, "application/json");
}

float *rest_query_vector(const GV_JsonValue *body, size_t dim, GV_HttpResponse **err) {
    const GV_JsonValue *arr = gv_json_object_get(body, "query");
    if (!rest_is_vector(arr)) {
        *err = rest_bad_request("invalid_request", "Missing 'query' array");
        return NULL;
    }
    if (rest_vector_length(arr) != dim) {
        *err = rest_bad_request("dimension_mismatch", "Query dimension does not match database");
        return NULL;
    }
    float *query = rest_vectors_alloc(1, dim);
    if (!query) {
        *err = rest_memory_error();
    } else if (rest_parse_vector(arr, dim, query) != 0) {
        gv_free(query);
        query = NULL;
        *err = rest_bad_request("invalid_vector", "Query values must be finite numbers");
    }
    return query;
}

/** @brief Drop the hits past the @p jumps-th large distance gap; returns how many remain. */
static int rest_autocut(GV_SearchResult *results, int found, double jumps) {
    if (found <= 2 || !(jumps >= 1.0)) return found;
    float *dists = (float *)gv_alloc((size_t)found * sizeof(float));
    if (!dists) return found;
    for (int i = 0; i < found; i++) dists[i] = results[i].distance;
    size_t keep = gv_autocut(dists, (size_t)found, jumps > 64.0 ? 64 : (int)jumps);
    gv_free(dists);
    gv_search_results_free(results + keep, (size_t)found - keep);
    return (int)keep;
}

/** @brief Range counterpart of db_search_spec: takes the read lock and updates query stats. */
static int rest_range_run(const GV_Database *db, const RestKnn *q, float radius, int materialize,
                          GV_SearchResult *out) {
    GV_DbSearchSpec spec;
    rest_knn_spec(db, q, materialize, &spec);
    GV_SearchOverride prev = rest_knn_tune(q);
    GV_Database *mdb = (GV_Database *)db;
    size_t mark = gv_tls_arena_mark();
    uint64_t start_us = db_get_time_us();
    pthread_rwlock_rdlock(&mdb->rwlock);
    __atomic_add_fetch(&mdb->total_range_queries, 1, __ATOMIC_RELAXED);
    int found = db_range_exec_locked(db, q->query, radius, out, q->k, &spec);
    pthread_rwlock_unlock(&mdb->rwlock);
    gv_tls_arena_rewind(mark);
    db_record_latency(mdb, db_get_time_us() - start_us, 0);
    gv_search_override_restore(prev);
    return found;
}

/**
 * @brief Run one k-NN (@p radius NULL) or range search and answer with its hits.
 * Runs again when a compaction renumbered the rows before their ids were read.
 */
static GV_HttpResponse *rest_search_answer(const GV_HandlerContext *ctx, const RestKnn *q, const float *radius,
                                           double autocut) {
    size_t dim = database_dimension(ctx->db);
    GV_SearchResult *results = (GV_SearchResult *)gv_calloc(q->k, sizeof(GV_SearchResult));
    if (!results) return rest_memory_error();
    int materialize = rest_result_copies(q->shape);
    struct timespec start;
    clock_gettime(CLOCK_MONOTONIC, &start);
    GV_HttpResponse *resp = NULL;
    for (int attempt = 0; attempt < REST_SEARCH_RETRIES; attempt++) {
        uint64_t epoch = db_compaction_epoch(ctx->db);
        int found = radius ? rest_range_run(ctx->db, q, *radius, materialize, results)
                           : rest_knn_run(ctx->db, q, q->query, q->k, materialize, results);
        if (found < 0) break;
        found = rest_autocut(results, found, autocut);
        rest_response_free(resp);
        resp = rest_response_search_results(ctx->db, results, found, dim, rest_elapsed_ms(&start), q->shape);
        if (db_compaction_epoch(ctx->db) == epoch) break;
        memset(results, 0, q->k * sizeof(GV_SearchResult));
    }
    gv_free(results);
    return resp ? resp : rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "search_failed",
                                             "Search operation failed");
}

GV_HttpResponse *rest_handle_search(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    if (!ctx || !ctx->db) return rest_no_database();
    GV_HttpResponse *resp = NULL;
    GV_JsonValue *body = rest_body_object(request, &resp);
    if (!body) return resp;
    size_t dim = database_dimension(ctx->db);
    double autocut = 0.0;
    RestKnn q;
    resp = rest_knn_parse(body, ctx->db, (RestResultShape){0, 1}, &q);
    if (!resp) q.query = rest_query_vector(body, dim, &resp);
    if (!resp && rest_json_double(body, "autocut", &autocut) != 0) {
        resp = rest_bad_request("invalid_request", "'autocut' must be a number");
    }
    if (!resp) resp = rest_charge_queries(ctx, request, 1);
    if (!resp) resp = rest_search_answer(ctx, &q, NULL, autocut);
    rest_knn_free(&q);
    gv_json_free(body);
    return resp;
}

GV_HttpResponse *rest_handle_search_range(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    if (!ctx || !ctx->db) return rest_no_database();
    GV_HttpResponse *resp = NULL;
    GV_JsonValue *body = rest_body_object(request, &resp);
    if (!body) return resp;
    size_t dim = database_dimension(ctx->db);
    double radius = 1.0;
    size_t max_results = 100;
    RestKnn q;
    resp = rest_knn_parse(body, ctx->db, (RestResultShape){0, 1}, &q);
    if (!resp && rest_json_size(body, "max_results", 1, GV_REST_MAX_K, &max_results) != 0) {
        resp = rest_bad_request("invalid_request", "'max_results' must be between 1 and 65536");
    }
    q.k = max_results;
    if (!resp && q.shape.include_vectors &&
        q.k > rest_max_vectors(dim)) {
        resp = rest_bad_request("too_large", "Response too large; lower 'max_results' or leave include_vectors out");
    }
    if (!resp && (rest_json_double(body, "radius", &radius) != 0 || radius < 0 || radius > FLT_MAX)) {
        resp = rest_bad_request("invalid_request", "'radius' must be a finite non-negative number");
    }
    if (!resp) q.query = rest_query_vector(body, dim, &resp);
    if (!resp) resp = rest_charge_queries(ctx, request, 1);
    float r = (float)radius;
    if (!resp) resp = rest_search_answer(ctx, &q, &r, 0.0);
    rest_knn_free(&q);
    gv_json_free(body);
    return resp;
}

typedef struct {
    const GV_Database *db;
    const RestKnn *q;
    const float *queries;
    size_t dim;
    int materialize;
    GV_SearchResult *results;
    int *found;
} RestBatch;

static void rest_batch_task(void *arg, size_t i) {
    RestBatch *b = (RestBatch *)arg;
    size_t mark = gv_tls_arena_mark();
    b->found[i] = rest_knn_run(b->db, b->q, b->queries + i * b->dim, b->q->k, b->materialize,
                               b->results + i * b->q->k);
    gv_tls_arena_rewind(mark);
}

/** @brief Run every query of @p b; 0, or -1 with all results freed when one failed. */
static int rest_batch_run(RestBatch *b, size_t qcount) {
    memset(b->results, 0, qcount * b->q->k * sizeof(GV_SearchResult));
    if (!b->materialize && !rest_filter_active(&b->q->filter)) {
        GV_SearchOverride prev = rest_knn_tune(b->q);
        int rc = db_search_batch_ids(b->db, b->queries, qcount, b->q->k, b->results, b->q->metric, b->found);
        gv_search_override_restore(prev);
        return rc < 0 ? -1 : 0;
    }
    gv_search_pool_run(qcount, rest_batch_task, b);
    for (size_t i = 0; i < qcount; i++) {
        if (b->found[i] >= 0) continue;
        gv_search_results_free(b->results, qcount * b->q->k);
        return -1;
    }
    return 0;
}

/** @brief Render the finished batch, freeing its results. */
static GV_HttpResponse *rest_batch_response(RestBatch *b, size_t qcount, double latency_ms) {
    size_t k = b->q->k;
    char *ids = (char *)gv_alloc(k * GV_REST_RESULT_ID_MAX);
    RestSb sb = {0};
    if (!ids) sb.err = 1;
    rest_sb_puts(&sb, "{\"results\":[");
    for (size_t i = 0; i < qcount && !sb.err; i++) {
        const GV_SearchResult *r = b->results + i * k;
        rest_result_ids(b->db, r, (size_t)b->found[i], ids);
        if (i) rest_sb_puts(&sb, ",");
        rest_emit_hits(&sb, r, (size_t)b->found[i], ids, b->dim, b->q->shape);
    }
    rest_sb_puts(&sb, "],\"query_count\":");
    rest_sb_number(&sb, (double)qcount);
    rest_sb_puts(&sb, ",\"latency_ms\":");
    rest_sb_number(&sb, latency_ms);
    rest_sb_puts(&sb, "}");
    gv_free(ids);
    if (b->materialize) gv_search_results_free(b->results, qcount * k);
    return rest_sb_response(&sb, GV_HTTP_200_OK, "application/json");
}

/** @brief Check the shape of the "queries" array and copy it into a new buffer; NULL with *@p err set on failure. */
static float *rest_batch_queries(const GV_JsonValue *body, const RestKnn *q, size_t dim, size_t *qcount,
                                 GV_HttpResponse **err) {
    const GV_JsonValue *arr = gv_json_object_get(body, "queries");
    size_t n = arr && gv_json_is_array(arr) ? gv_json_array_length(arr) : 0, total;
    *qcount = n;
    if (n == 0) {
        *err = rest_bad_request("invalid_request", "'queries' must be a non-empty array");
    } else if (n > REST_MAX_BATCH) {
        *err = rest_bad_request("invalid_request", "Batch query count exceeds maximum of 10000");
    } else if (__builtin_mul_overflow(n, q->k, &total) || total > GV_REST_MAX_K) {
        *err = rest_bad_request("invalid_request", "Batch result count (queries * k) exceeds maximum of 65536");
    } else if (q->shape.include_vectors && total > rest_max_vectors(dim)) {
        *err = rest_bad_request("too_large", "Response too large; lower 'k' or leave include_vectors out");
    }
    if (*err) return NULL;
    for (size_t i = 0; i < n; i++) {
        if (rest_vector_length(gv_json_array_get(arr, i)) == dim) continue;
        *err = rest_bad_request("invalid_vector", "Each query must hold 'dimension' finite numbers");
        return NULL;
    }
    float *queries = rest_vectors_alloc(n, dim);
    if (!queries) {
        *err = rest_memory_error();
        return NULL;
    }
    for (size_t i = 0; i < n; i++) {
        if (rest_parse_vector(gv_json_array_get(arr, i), dim, queries + i * dim) == 0) continue;
        gv_free(queries);
        *err = rest_bad_request("invalid_vector", "Each query must hold 'dimension' finite numbers");
        return NULL;
    }
    return queries;
}

GV_HttpResponse *rest_handle_search_batch(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    if (!ctx || !ctx->db) return rest_no_database();
    GV_HttpResponse *resp = NULL;
    GV_JsonValue *body = rest_body_object(request, &resp);
    if (!body) return resp;
    size_t dim = database_dimension(ctx->db), qcount = 0;
    RestKnn q;
    RestBatch b = {.db = ctx->db, .q = &q, .dim = dim};
    resp = rest_knn_parse(body, ctx->db, (RestResultShape){0, 0}, &q);
    if (!resp) q.query = rest_batch_queries(body, &q, dim, &qcount, &resp);
    if (!resp) resp = rest_charge_queries(ctx, request, qcount);
    if (!resp) {
        b.queries = q.query;
        b.materialize = rest_result_copies(q.shape);
        b.results = (GV_SearchResult *)gv_calloc(qcount * q.k, sizeof(GV_SearchResult));
        b.found = (int *)gv_calloc(qcount, sizeof(int));
        if (!b.results || !b.found) resp = rest_memory_error();
    }
    struct timespec start;
    clock_gettime(CLOCK_MONOTONIC, &start);
    GV_HttpResponse *done = NULL;
    for (int attempt = 0; !resp && attempt < REST_SEARCH_RETRIES; attempt++) {
        uint64_t epoch = db_compaction_epoch(ctx->db);
        if (rest_batch_run(&b, qcount) != 0) {
            resp = rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "search_failed",
                                       "Batch search operation failed");
            break;
        }
        rest_response_free(done);
        done = rest_batch_response(&b, qcount, rest_elapsed_ms(&start));
        if (db_compaction_epoch(ctx->db) == epoch) break;
    }
    if (resp) rest_response_free(done);
    gv_free(b.results);
    gv_free(b.found);
    rest_knn_free(&q);
    gv_json_free(body);
    return resp ? resp : done;
}
