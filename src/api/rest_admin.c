/**
 * @file rest_admin.c
 * @brief REST administration routes: compaction, training, snapshots, backups, SQL and job status.
 */
#include "api/rest_internal.h"

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "admin/collections.h"
#include "api/api_policy.h"
#include "core/compat.h"
#include "core/log.h"
#include "core/memory.h"
#include "core/utils.h"
#include "features/sql.h"
#include "features/sql_internal.h"
#include "storage/backup.h"
#include "storage/db_index_ops.h"
#include "storage/db_internal.h"

#define REST_SQL_MAX_ROWS 10000u
#define REST_SQL_RETRIES 8
#define REST_BACKUP_NAME_MAX 128u

/** An admin job that keeps its collection open until it ends. */
typedef struct {
    GV_JobFn fn;
    void *arg;
    GV_JobFreeFn free_fn;
    GV_Collection *held;
} RestHeldJob;

static int rest_held_run(void *arg, char *msg, size_t msg_size) {
    RestHeldJob *job = (RestHeldJob *)arg;
    return job->fn(job->arg, msg, msg_size);
}

static void rest_held_free(void *arg) {
    RestHeldJob *job = (RestHeldJob *)arg;
    if (job->free_fn) job->free_fn(job->arg);
    collection_release(job->held);
    gv_free(job);
}

/** @brief Answer for a job that ran inside the request. */
static GV_HttpResponse *rest_job_done(int rc, const char *msg, const char *result_key) {
    if (rc != 0) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "job_failed", msg[0] ? msg : "Operation failed");
    }
    return rest_success_with(result_key ? result_key : "message", gv_json_string(msg));
}

GV_HttpResponse *rest_run_admin_job(const GV_HandlerContext *ctx, const char *kind, GV_JobFn fn, void *arg,
                                    GV_JobFreeFn free_fn, const char *result_key) {
    if (!ctx->jobs) {
        char msg[256] = {0};
        int rc = fn(arg, msg, sizeof(msg));
        if (free_fn) free_fn(arg);
        return rest_job_done(rc, msg, result_key);
    }
    if (ctx->held) {
        RestHeldJob *held = (RestHeldJob *)gv_calloc(1, sizeof(*held));
        if (!held) {
            if (free_fn) free_fn(arg);
            return rest_memory_error();
        }
        *held = (RestHeldJob){fn, arg, free_fn, ctx->held};
        collection_retain(ctx->held);
        fn = rest_held_run;
        arg = held;
        free_fn = rest_held_free;
    }
    uint64_t id = 0;
    if (admin_jobs_submit_scoped(ctx->jobs, ctx->collection, kind, fn, arg, free_fn, &id) != 0) {
        if (free_fn) free_fn(arg);
        return rest_response_error(GV_HTTP_503_SERVICE_UNAVAILABLE, "jobs_busy",
                                   "Admin job queue is full; retry later");
    }
    char url[160];
    snprintf(url, sizeof(url), "%s%s/jobs/%llu", ctx->collection ? "/collections/" : "",
             ctx->collection ? ctx->collection : "", (unsigned long long)id);
    GV_JsonValue *obj = gv_json_object();
    gv_json_object_set(obj, "job_id", gv_json_number((double)id));
    gv_json_object_set(obj, "kind", gv_json_string(kind));
    gv_json_object_set(obj, "status", gv_json_string("queued"));
    gv_json_object_set(obj, "status_url", gv_json_string(url));
    GV_HttpResponse *resp = rest_response_json(obj);
    if (resp) resp->status = GV_HTTP_202_ACCEPTED;
    return resp;
}

GV_HttpResponse *rest_handle_job_status(const GV_HandlerContext *ctx, const GV_HttpRequest *request,
                                        uint64_t job_id) {
    (void)request;
    if (!ctx || !ctx->jobs) {
        return rest_not_found("No job runner attached");
    }
    GV_JobState state;
    char kind[32], msg[256];
    if (!admin_jobs_in_scope(ctx->jobs, job_id, ctx->collection) ||
        admin_jobs_status(ctx->jobs, job_id, &state, kind, sizeof(kind), msg, sizeof(msg)) != 0) {
        return rest_not_found("Unknown or expired job");
    }
    GV_JsonValue *obj = gv_json_object();
    gv_json_object_set(obj, "job_id", gv_json_number((double)job_id));
    gv_json_object_set(obj, "kind", gv_json_string(kind));
    gv_json_object_set(obj, "status", gv_json_string(admin_job_state_string(state)));
    if (msg[0]) gv_json_object_set(obj, "message", gv_json_string(msg));
    return rest_response_json(obj);
}

GV_HttpResponse *rest_handle_job(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    uint64_t id;
    if (rest_parse_index(request->param, &id) != 0) id = 0;
    return rest_handle_job_status(ctx, request, id);
}

static int rest_job_compact(void *arg, char *msg, size_t msg_size) {
    int rc = db_compact((GV_Database *)arg);
    snprintf(msg, msg_size, "%s", rc == 0 ? "Compaction completed" : "Compaction operation failed");
    return rc;
}

GV_HttpResponse *rest_handle_compact(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    (void)request;
    if (!ctx || !ctx->db) return rest_no_database();
    return rest_run_admin_job(ctx, "compact", rest_job_compact, ctx->db, NULL, NULL);
}

typedef int (*RestTrainFn)(GV_Database *, const float *, size_t, size_t);

typedef struct {
    GV_Database *db;
    RestTrainFn fn;
    float *data;
    size_t count;
    size_t dim;
} RestTrainJob;

static int rest_job_train(void *arg, char *msg, size_t msg_size) {
    RestTrainJob *job = (RestTrainJob *)arg;
    int rc = job->fn(job->db, job->data, job->count, job->dim);
    snprintf(msg, msg_size, "%s", rc == 0 ? "Index trained" : "Training failed");
    return rc;
}

static void rest_job_train_free(void *arg) {
    RestTrainJob *job = (RestTrainJob *)arg;
    if (!job) return;
    gv_free(job->data);
    gv_free(job);
}

/** @brief Training function of an index type, or NULL when it needs none. */
static RestTrainFn rest_train_fn(GV_IndexType type) {
    switch (type) {
        case GV_INDEX_TYPE_IVFPQ:         return db_ivfpq_train;
        case GV_INDEX_TYPE_IVFFLAT:       return db_ivfflat_train;
        case GV_INDEX_TYPE_IVFDISK:       return db_ivfdisk_train;
        case GV_INDEX_TYPE_IVFSQ8:        return db_ivfsq8_train;
        case GV_INDEX_TYPE_IVFTURBOQUANT: return db_ivfturboquant_train;
        case GV_INDEX_TYPE_PQ:            return db_pq_train;
        default:                          return NULL;
    }
}

/** @brief Shared body of both training routes: parse {"vectors": [[...], ...]} and queue the job. */
static GV_HttpResponse *rest_train(const GV_HandlerContext *ctx, const GV_HttpRequest *request, RestTrainFn fn,
                                   const char *kind) {
    GV_HttpResponse *resp = NULL;
    GV_JsonValue *body = rest_body_object(request, &resp);
    if (!body) return resp;
    const GV_JsonValue *vectors = gv_json_object_get(body, "vectors");
    size_t count = vectors && gv_json_is_array(vectors) ? gv_json_array_length(vectors) : 0;
    size_t dim = database_dimension(ctx->db), floats = 0;
    RestTrainJob *job = NULL;
    if (count == 0 || dim == 0 || __builtin_mul_overflow(count, dim, &floats) ||
        floats > SIZE_MAX / sizeof(float) || floats > request->body_length) {
        resp = rest_bad_request("bad_request", "'vectors' must be a non-empty array of rows of the database's dimension");
    } else if (!(job = (RestTrainJob *)gv_calloc(1, sizeof(*job))) ||
               !(job->data = (float *)gv_alloc(floats * sizeof(float)))) {
        resp = rest_memory_error();
    }
    for (size_t i = 0; !resp && i < count; i++) {
        if (rest_parse_vector(gv_json_array_get(vectors, i), dim, job->data + i * dim) != 0) {
            resp = rest_bad_request("invalid_vector", "Each training row must hold 'dimension' finite numbers");
        }
    }
    gv_json_free(body);
    if (resp) {
        rest_job_train_free(job);
        return resp;
    }
    job->db = ctx->db;
    job->fn = fn;
    job->count = count;
    job->dim = dim;
    return rest_run_admin_job(ctx, kind, rest_job_train, job, rest_job_train_free, NULL);
}

GV_HttpResponse *rest_handle_ivfdisk_train(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    if (!ctx || !ctx->db) return rest_no_database();
    return rest_train(ctx, request, db_ivfdisk_train, "ivfdisk_train");
}

GV_HttpResponse *rest_handle_train(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    if (!ctx || !ctx->db) return rest_no_database();
    RestTrainFn fn = rest_train_fn(ctx->db->index_type);
    if (!fn) return rest_bad_request("no_training", "This index type needs no training");
    return rest_train(ctx, request, fn, "train");
}

/** A job that writes one file. */
typedef struct {
    GV_Database *db;
    char path[1024];
    char name[256];
} RestFileJob;

static int rest_job_save(void *arg, char *msg, size_t msg_size) {
    RestFileJob *job = (RestFileJob *)arg;
    int rc = db_save(job->db, job->path);
    snprintf(msg, msg_size, "%s", rc == 0 ? job->path : "Save operation failed");
    return rc;
}

/** @brief 1 when a component of @p rel names the directory of the collections. */
static int rest_enters_collections(const char *rel) {
    static const char dir[] = "collections";
    for (const char *p = rel; p && *p;) {
        size_t n = strcspn(p, "/\\");
        if (n >= sizeof(dir) - 1 && strncasecmp(p, dir, sizeof(dir) - 1) == 0) return 1;
        p += n + (p[n] != '\0');
    }
    return 0;
}

GV_HttpResponse *rest_handle_save(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    if (!ctx || !ctx->db) return rest_no_database();
    GV_HttpResponse *resp = NULL;
    GV_JsonValue *body = NULL;
    if (request->body && request->body_length > 0 && !(body = rest_body_object(request, &resp))) return resp;
    const char *rel = gv_json_get_string_path(body, "filepath");
    RestFileJob *job = (RestFileJob *)gv_calloc(1, sizeof(*job));
    if (!job) {
        resp = rest_memory_error();
    } else if (server_confine_save_path(rest_data_dir(ctx), rel, job->path, sizeof(job->path)) != 0 ||
               rest_enters_collections(rel) || rest_is_wal_path(ctx->db, job->path)) {
        resp = rest_bad_request("invalid_path", "Invalid or unsafe save path");
    }
    gv_json_free(body);
    if (resp) {
        gv_free(job);
        return resp;
    }
    job->db = ctx->db;
    return rest_run_admin_job(ctx, "save", rest_job_save, job, gv_free, "filepath");
}

static int rest_job_backup(void *arg, char *msg, size_t msg_size) {
    RestFileJob *job = (RestFileJob *)arg;
    struct stat st;
    if (stat(job->path, &st) == 0) {
        snprintf(msg, msg_size, "A backup named %s already exists", job->name);
        return -1;
    }
    GV_BackupResult *r = backup_create(job->db, job->path, NULL, NULL, NULL);
    int ok = r && r->success;
    snprintf(msg, msg_size, "%s", ok ? job->name : "Backup failed");
    if (!ok) GV_LOG_ERROR("backup %s: %s", job->path, r && r->error_message ? r->error_message : "failed");
    backup_result_free(r);
    return ok ? 0 : -1;
}

/** @brief 1 for a plain file name: letters, digits, '.', '_' and '-', not starting with a dot. */
static int rest_backup_name_ok(const char *s) {
    size_t n = strlen(s);
    if (n == 0 || n > REST_BACKUP_NAME_MAX || s[0] == '.' || s[n - 1] == '.') return 0;
    return strspn(s, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-") == n;
}

GV_HttpResponse *rest_handle_backup(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    if (!ctx || !ctx->db) return rest_no_database();
    if (!ctx->backup_dir) {
        return rest_bad_request("backup_disabled", "No backup directory is configured (GV_BACKUP_DIR)");
    }
    GV_HttpResponse *resp = NULL;
    GV_JsonValue *body = NULL;
    if (request->body && request->body_length > 0 && !(body = rest_body_object(request, &resp))) return resp;
    const GV_JsonValue *given = gv_json_object_get(body, "name");
    const char *scope = ctx->collection ? ctx->collection : "main";
    RestFileJob *job = (RestFileJob *)gv_calloc(1, sizeof(*job));
    struct stat st;
    if (!job) {
        resp = rest_memory_error();
    } else if (given && (!gv_json_is_string(given) || !rest_backup_name_ok(gv_json_get_string(given)))) {
        resp = rest_bad_request("invalid_name", "'name' must be 1 to 128 characters of [A-Za-z0-9._-]");
    } else {
        char stamp[40];
        snprintf(stamp, sizeof(stamp), "%lld", (long long)time(NULL));
        snprintf(job->name, sizeof(job->name), "%s-%s.gvbak", scope,
                 given ? gv_json_get_string(given) : stamp);
        job->db = ctx->db;
        if (snprintf(job->path, sizeof(job->path), "%s/%s", ctx->backup_dir, job->name) >= (int)sizeof(job->path)) {
            resp = rest_bad_request("invalid_name", "Backup path too long");
        } else if (stat(job->path, &st) == 0) {
            resp = rest_response_error(GV_HTTP_409_CONFLICT, "backup_exists", "A backup with this name already exists");
        }
    }
    gv_json_free(body);
    if (resp) {
        gv_free(job);
        return resp;
    }
    return rest_run_admin_job(ctx, "backup", rest_job_backup, job, gv_free, "file");
}

/** What a parsed statement does, decided before it runs. */
typedef struct {
    GV_SQLStmtType type;
    int rows;           /**< Its result rows are database rows, so they have numbers and ids. */
    int needs_limit;
    size_t limit;
    int bare_offset;
    int sets_id;
} RestSqlPlan;

/** @brief Parse @p query without running it; 0, or -1 when it is not one valid statement. */
static int rest_sql_plan(const char *query, RestSqlPlan *plan) {
    memset(plan, 0, sizeof(*plan));
    GV_SQLTokenBuf buf;
    memset(&buf, 0, sizeof(buf));
    GV_SQLStmt *st = sql_tokenize(&buf, query) == 0 ? sql_parse(&buf) : NULL;
    int ok = st != NULL && sql_consume_trailing_semicolons(&buf) == 0;
    if (ok) {
        int agg = st->agg_kind != GV_SQL_AGG_NONE || st->is_count || st->group_by_count > 0;
        for (size_t i = 0; i < st->proj_count; i++) agg |= st->proj[i].agg != GV_SQL_AGG_NONE;
        plan->type = st->type;
        plan->rows = st->type == GV_SQL_STMT_SELECT && !agg && !st->distinct;
        plan->needs_limit = st->type == GV_SQL_STMT_SELECT && !st->has_ann && !st->has_limit &&
                            (!agg || st->group_by_count > 0);
        plan->bare_offset = st->has_offset && plan->needs_limit;
        plan->limit = st->has_ann ? st->ann.k : st->has_limit ? st->limit : 0;
        for (size_t i = 0; i < st->set_count; i++) {
            if (st->set_clauses[i].field && strcmp(st->set_clauses[i].field, GV_ID_META_KEY) == 0) {
                plan->sets_id = 1;
            }
        }
    }
    sql_stmt_free(st);
    sql_tokenbuf_free(&buf);
    return ok ? 0 : -1;
}

/** @brief 403, 429 or 400 when the caller may not run @p plan, else NULL. */
static GV_HttpResponse *rest_sql_admit(const GV_HandlerContext *ctx, const GV_HttpRequest *request,
                                       const RestSqlPlan *plan) {
    uint32_t need = plan->type == GV_SQL_STMT_SELECT   ? GV_API_PERM_READ
                    : plan->type == GV_SQL_STMT_DELETE ? GV_API_PERM_DELETE
                                                       : GV_API_PERM_WRITE;
    if (need != GV_API_PERM_READ && !rest_caller_may(ctx, request, need, ctx->collection)) {
        return rest_response_error(GV_HTTP_403_FORBIDDEN, "forbidden", "This credential may only read");
    }
    if (plan->sets_id) {
        return rest_bad_request("invalid_metadata", "Column 'chunk_id' stores string ids; use the /vectors routes");
    }
    if (plan->bare_offset) return rest_bad_request("invalid_request", "OFFSET needs a LIMIT");
    if (plan->limit > REST_SQL_MAX_ROWS) {
        return rest_bad_request("invalid_request", "At most 10000 rows per statement; use LIMIT with OFFSET");
    }
    return NULL;
}

/** @brief A copy of @p query with a row limit when @p plan has none; NULL on allocation failure. */
static char *rest_sql_bound(const char *query, const RestSqlPlan *plan) {
    size_t n = strlen(query);
    char *out = (char *)gv_alloc(n + 32);
    if (!out) return NULL;
    memcpy(out, query, n + 1);
    if (!plan->needs_limit) return out;
    while (n > 0 && strchr("; \t\r\n", out[n - 1])) n--;
    snprintf(out + n, 32, "\nLIMIT %u", REST_SQL_MAX_ROWS);
    return out;
}

/** @brief Append the rows of a SELECT. */
static void rest_sql_rows(RestSb *sb, const GV_Database *db, const GV_SQLResult *r, int rows) {
    for (size_t i = 0; i < r->row_count; i++) {
        rest_sb_puts(sb, i ? ",{" : "{");
        if (rows && r->indices) {
            char id[GV_REST_RESULT_ID_MAX];
            int named = db_get_id_by_index_copy(db, r->indices[i], id, sizeof(id)) == 0;
            rest_sb_row(sb, r->indices[i], named ? id : NULL);
            rest_sb_puts(sb, ",");
        }
        if (rows && r->distances) {
            rest_sb_puts(sb, "\"distance\":");
            rest_sb_number(sb, r->distances[i]);
            rest_sb_puts(sb, ",");
        }
        rest_sb_puts(sb, "\"values\":[");
        for (size_t c = 0; r->column_values && c < r->column_count; c++) {
            if (c) rest_sb_puts(sb, ",");
            rest_sb_string(sb, r->column_values[i * r->column_count + c]);
        }
        rest_sb_puts(sb, "]");
        if (rows && r->metadata_jsons && r->metadata_jsons[i]) {
            rest_sb_puts(sb, ",\"metadata\":");
            rest_sb_puts(sb, r->metadata_jsons[i]);
        }
        rest_sb_puts(sb, "}");
    }
}

/** @brief Turn a finished statement into {columns, rows, row_count} or {affected}. */
static GV_HttpResponse *rest_sql_response(const GV_Database *db, const GV_SQLResult *r, const RestSqlPlan *plan) {
    RestSb sb = {0};
    if (plan->type != GV_SQL_STMT_SELECT) {
        rest_sb_puts(&sb, "{\"affected\":");
        rest_sb_number(&sb, r->row_count > 0 && r->indices ? (double)r->indices[0] : 0.0);
        rest_sb_puts(&sb, "}");
        return rest_sb_response(&sb, GV_HTTP_200_OK, "application/json");
    }
    rest_sb_puts(&sb, "{\"columns\":[");
    for (size_t i = 0; r->column_names && i < r->column_count; i++) {
        if (i) rest_sb_puts(&sb, ",");
        rest_sb_string(&sb, r->column_names[i]);
    }
    rest_sb_puts(&sb, "],\"rows\":[");
    rest_sql_rows(&sb, db, r, plan->rows);
    rest_sb_puts(&sb, "],\"row_count\":");
    rest_sb_number(&sb, (double)r->row_count);
    rest_sb_puts(&sb, "}");
    return rest_sb_response(&sb, GV_HTTP_200_OK, "application/json");
}

/** @brief Run an admitted statement; a SELECT runs again when a compaction renumbered its rows. */
static GV_HttpResponse *rest_sql_run(const GV_HandlerContext *ctx, const GV_HttpRequest *request, const char *query,
                                     const RestSqlPlan *plan) {
    GV_SQLEngine *eng = sql_create(ctx->db);
    if (!eng) return rest_memory_error();
    GV_HttpResponse *resp = NULL;
    int select = plan->type == GV_SQL_STMT_SELECT;
    for (int attempt = 0; attempt < (select ? REST_SQL_RETRIES : 1); attempt++) {
        uint64_t epoch = db_compaction_epoch(ctx->db);
        GV_SQLResult r;
        memset(&r, 0, sizeof(r));
        rest_response_free(resp);
        if (sql_execute(eng, query, &r) != 0) {
            const char *why = sql_last_error(eng);
            resp = rest_bad_request("sql_error", why && why[0] ? why : "Statement failed");
            break;
        }
        resp = rest_sql_response(ctx->db, &r, plan);
        if (plan->type == GV_SQL_STMT_DELETE && r.indices) {
            rest_record_deletes(ctx, request, r.indices[0]);
        }
        sql_free_result(&r);
        if (db_compaction_epoch(ctx->db) == epoch) break;
    }
    sql_destroy(eng);
    return resp;
}

GV_HttpResponse *rest_handle_sql(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    if (!ctx || !ctx->db) return rest_no_database();
    GV_HttpResponse *resp = NULL;
    GV_JsonValue *body = rest_body_object(request, &resp);
    if (!body) return resp;
    const char *query = gv_json_get_string(gv_json_object_get(body, "query"));
    RestSqlPlan plan;
    char *bounded = NULL;
    size_t reserved = 0;
    if (!query || !query[0]) {
        resp = rest_bad_request("invalid_request", "'query' must be an SQL statement");
    } else if (rest_sql_plan(query, &plan) != 0) {
        resp = rest_bad_request("sql_error", "The statement does not parse");
    } else if (!(resp = rest_sql_admit(ctx, request, &plan))) {
        int insert = plan.type == GV_SQL_STMT_INSERT;
        GV_ApiDecision d = insert ? api_policy_quota_reserve_insert(ctx->policy, request->principal, 1, &reserved)
                                  : api_policy_quota_query(ctx->policy, request->principal);
        if (d != GV_API_ALLOW) resp = rest_quota_error();
        else if (!(bounded = rest_sql_bound(query, &plan))) resp = rest_memory_error();
        else resp = rest_sql_run(ctx, request, bounded, &plan);
        size_t added = insert && resp && resp->status == GV_HTTP_200_OK;
        if (insert && d == GV_API_ALLOW) {
            api_policy_quota_finish_insert(ctx->policy, request->principal, reserved, added,
                                           added * database_dimension(ctx->db) * sizeof(float));
        }
    }
    gv_free(bounded);
    gv_json_free(body);
    return resp;
}
