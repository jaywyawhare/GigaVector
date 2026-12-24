/**
 * @file rest_points.c
 * @brief REST routes that write, read, list and delete rows by number or string id.
 */
#include "api/rest_internal.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "api/api_policy.h"
#include "core/id_bitmap.h"
#include "core/memory.h"
#include "core/utils.h"
#include "multimodal/metadata_index.h"
#include "schema/metadata.h"
#include "search/filter.h"
#include "search/filter_ops.h"
#include "security/crypto.h"
#include "storage/db_index_ops.h"
#include "storage/db_internal.h"

#define REST_LIST_MAX 1000u
#define REST_LIST_DEFAULT 100u
#define REST_LIST_SCAN_MAX 200000u
#define REST_LIST_HEAD 128u

static const char REST_ID_RULE[] = "'id' must be a string of 1 to 255 bytes without control characters";
static const char REST_ID_TAKEN[] = "id already exists";
static const char REST_ID_RESERVED[] = "metadata key 'chunk_id' is reserved for the row's id";

typedef struct {
    size_t count;
    int batch;
    size_t valid;
    size_t dim;
    const GV_JsonValue *list;
    const GV_JsonValue *body;
    float *vecs;
    const char **reasons;
    const char **ids;
    RestMeta *metas;
} RestItems;

static const GV_JsonValue *rest_item(const RestItems *it, size_t i) {
    return it->batch ? gv_json_array_get(it->list, i) : it->body;
}

static void rest_items_free(RestItems *it) {
    for (size_t i = 0; it->metas && i < it->count; i++) rest_meta_free(&it->metas[i]);
    gv_free(it->metas);
    gv_free(it->ids);
    gv_free(it->reasons);
    gv_free(it->vecs);
    memset(it, 0, sizeof(*it));
}

/** @brief 1 when metadata @p m tries to set the key that stores string ids. */
static int rest_meta_sets_id(const RestMeta *m) {
    for (size_t i = 0; i < m->n; i++) {
        if (strcmp(m->keys[i], GV_ID_META_KEY) == 0) return 1;
    }
    return 0;
}

/** @brief Validate item @p i into @p it; NULL when valid, else a static reason. */
static const char *rest_item_load(RestItems *it, size_t i, int need_id) {
    const GV_JsonValue *item = rest_item(it, i);
    const char *why = rest_validate_insert_item(item, it->dim, it->vecs + i * it->dim);
    if (why) return why;
    const GV_JsonValue *id = gv_json_object_get(item, "id");
    if (id && !gv_json_is_null(id)) {
        it->ids[i] = gv_json_get_string(id);
        if (!rest_id_valid(it->ids[i])) return REST_ID_RULE;
    } else if (need_id) {
        return REST_ID_RULE;
    }
    if (rest_meta_collect(item, &it->metas[i]) != 0) return "metadata conversion failed";
    return it->ids[i] && rest_meta_sets_id(&it->metas[i]) ? REST_ID_RESERVED : NULL;
}

/** @brief Parse and validate the rows of a write body; NULL when usable, else the error response. */
static GV_HttpResponse *rest_items_parse(const GV_HandlerContext *ctx, const GV_HttpRequest *request,
                                         const GV_JsonValue *body, int need_id, RestItems *it) {
    memset(it, 0, sizeof(*it));
    it->body = body;
    it->list = gv_json_object_get(body, "vectors");
    it->batch = it->list && gv_json_is_array(it->list);
    const GV_JsonValue *data = gv_json_object_get(body, "data");
    if (!it->batch && !(data && gv_json_is_array(data))) {
        return rest_bad_request("invalid_request", "Missing 'data' or 'vectors' field");
    }
    it->dim = database_dimension(ctx->db);
    it->count = it->batch ? gv_json_array_length(it->list) : 1;
    if (it->count == 0) return NULL;
    size_t floats;
    if (__builtin_mul_overflow(it->count, it->dim, &floats) ||
        floats > SIZE_MAX / sizeof(float) || floats > request->body_length) {
        if (it->batch) {
            return rest_response_error(GV_HTTP_413_PAYLOAD_TOO_LARGE, "too_large", "Batch too large");
        }
        return rest_bad_request("dimension_mismatch", "Vector dimension does not match database");
    }
    it->vecs = (float *)gv_alloc(floats * sizeof(float));
    it->reasons = (const char **)gv_calloc(it->count, sizeof(char *));
    it->ids = (const char **)gv_calloc(it->count, sizeof(char *));
    it->metas = (RestMeta *)gv_calloc(it->count, sizeof(RestMeta));
    if (!it->vecs || !it->reasons || !it->ids || !it->metas) return rest_memory_error();
    for (size_t i = 0; i < it->count; i++) {
        it->reasons[i] = rest_item_load(it, i, need_id);
        if (!it->reasons[i]) it->valid++;
    }
    if (!it->batch && it->reasons[0]) {
        const char *why = it->reasons[0];
        if (strcmp(why, "dimension mismatch") == 0) {
            return rest_bad_request("dimension_mismatch", "Vector dimension does not match database");
        }
        return rest_bad_request(why == REST_ID_RULE ? "invalid_id" : "invalid_vector", why);
    }
    return NULL;
}

/** @brief Response reason for a db_add_vectors_ex() item status. */
static const char *rest_batch_reason(int status) {
    switch (status) {
        case GV_BATCH_ENONFINITE: return "vector values must be finite numbers";
        case GV_BATCH_ELIMIT:     return "resource limit reached";
        case GV_BATCH_EINVAL:     return "invalid item";
        case GV_BATCH_EEXISTS:    return REST_ID_TAKEN;
        default:                  return "insert failed";
    }
}

static int rest_cmp_id(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

/** @brief Distinct ids among the written rows that named no row before (@p fresh). */
static size_t rest_count_created(const RestItems *it, const unsigned char *fresh, const char **ids) {
    size_t n = 0, distinct = 0;
    for (size_t i = 0; i < it->count; i++) if (!it->reasons[i] && fresh[i]) ids[n++] = it->ids[i];
    if (n > 1) qsort(ids, n, sizeof(*ids), rest_cmp_id);
    for (size_t i = 0; i < n; i++) distinct += i == 0 || strcmp(ids[i], ids[i - 1]) != 0;
    return distinct;
}

/** @brief Write the valid rows in one batch; 0, or -1 when rows were applied but may not be durable. */
static int rest_write_items(GV_Database *db, RestItems *it, int upsert, size_t *slots, size_t *created) {
    GV_BatchItem *items = (GV_BatchItem *)gv_calloc(it->count, sizeof(GV_BatchItem));
    int *status = (int *)gv_calloc(it->count, sizeof(int));
    unsigned char *fresh = (unsigned char *)gv_calloc(it->count, 1);
    const char **ids = (const char **)gv_calloc(it->count, sizeof(*ids));
    int rc = 0, applied = 0, memory = items && status && fresh && ids;
    for (size_t i = 0; memory && i < it->count; i++) {
        size_t slot;
        if (it->reasons[i]) continue;
        items[i].data = it->vecs + i * it->dim;
        items[i].dimension = it->dim;
        items[i].keys = it->metas[i].keys;
        items[i].values = it->metas[i].vals;
        items[i].n_meta = it->metas[i].n;
        ids[i] = it->ids[i];
        fresh[i] = upsert && db_get_index_by_id(db, it->ids[i], &slot) != 0;
    }
    if (memory) {
        rc = db_add_vectors_by_id(db, items, ids, upsert ? GV_ID_UPSERT : GV_ID_INSERT, it->count, slots, status);
    }
    for (size_t i = 0; i < it->count; i++) {
        if (it->reasons[i]) continue;
        if (!memory) it->reasons[i] = "out of memory";
        else if (status[i] == GV_BATCH_OK) applied = 1;
        else it->reasons[i] = rest_batch_reason(status[i]);
    }
    if (memory && upsert) *created = rest_count_created(it, fresh, ids);
    gv_free(ids);
    gv_free(fresh);
    gv_free(status);
    gv_free(items);
    return rc < 0 && applied ? -1 : 0;
}

/** @brief Build {success, <verb>, failed, indices, errors} for a finished write. */
static GV_HttpResponse *rest_write_response(const RestItems *it, const size_t *slots, int upsert,
                                            size_t created) {
    size_t done = 0;
    for (size_t i = 0; i < it->count; i++) done += it->reasons[i] == NULL;
    RestSb sb = {0};
    rest_sb_puts(&sb, done == it->count ? "{\"success\":true," : "{\"success\":false,");
    rest_sb_puts(&sb, upsert ? "\"upserted\":" : "\"inserted\":");
    rest_sb_number(&sb, (double)done);
    if (upsert) {
        rest_sb_puts(&sb, ",\"created\":");
        rest_sb_number(&sb, (double)created);
    }
    rest_sb_puts(&sb, ",\"failed\":");
    rest_sb_number(&sb, (double)(it->count - done));
    rest_sb_puts(&sb, ",\"indices\":[");
    for (size_t i = 0; i < it->count; i++) {
        if (i) rest_sb_puts(&sb, ",");
        if (it->reasons[i]) rest_sb_puts(&sb, "null");
        else rest_sb_number(&sb, (double)slots[i]);
    }
    rest_sb_puts(&sb, "],\"errors\":[");
    int first = 1;
    for (size_t i = 0; i < it->count; i++) {
        if (!it->reasons[i]) continue;
        rest_sb_puts(&sb, first ? "{\"item\":" : ",{\"item\":");
        first = 0;
        rest_sb_number(&sb, (double)i);
        if (it->ids[i] && rest_id_valid(it->ids[i])) {
            rest_sb_puts(&sb, ",\"id\":");
            rest_sb_string(&sb, it->ids[i]);
        }
        rest_sb_puts(&sb, ",\"error\":");
        rest_sb_string(&sb, it->reasons[i]);
        rest_sb_puts(&sb, "}");
    }
    rest_sb_puts(&sb, "]}");
    GV_HttpStatus status = done == it->count ? (upsert && created == 0 ? GV_HTTP_200_OK : GV_HTTP_201_CREATED)
                         : done > 0          ? GV_HTTP_200_OK
                         : it->batch         ? GV_HTTP_400_BAD_REQUEST
                                             : GV_HTTP_500_INTERNAL_ERROR;
    return rest_sb_response(&sb, status, "application/json");
}

/** @brief Shared body of POST /vectors and POST /vectors/upsert. */
static GV_HttpResponse *rest_write_rows(const GV_HandlerContext *ctx, const GV_HttpRequest *request,
                                        int upsert) {
    if (!ctx || !ctx->db) return rest_no_database();
    GV_HttpResponse *resp = NULL;
    GV_JsonValue *body = rest_body_object(request, &resp);
    if (!body) return resp;
    RestItems it;
    size_t reserved = 0, created = 0, done = 0;
    size_t *slots = NULL;
    resp = rest_items_parse(ctx, request, body, upsert, &it);
    if (resp) goto out;
    if (api_policy_quota_reserve_insert(ctx->policy, request->principal, it.valid, &reserved) != GV_API_ALLOW) {
        resp = rest_quota_error();
        goto out;
    }
    slots = (size_t *)gv_calloc(it.count + 1, sizeof(size_t));
    if (!slots) {
        api_policy_quota_finish_insert(ctx->policy, request->principal, reserved, 0, 0);
        resp = rest_memory_error();
        goto out;
    }
    int rc = 0;
    if (it.count > 0) {
        rc = rest_write_items(ctx->db, &it, upsert, slots, &created);
    }
    for (size_t i = 0; i < it.count; i++) done += it.reasons[i] == NULL;
    size_t charged = upsert ? created : done;
    api_policy_quota_finish_insert(ctx->policy, request->principal, reserved, charged,
                                   charged * it.dim * sizeof(float));
    if (rc != 0) {
        resp = rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "wal_fsync_failed",
                                   "Batch applied but the WAL fsync failed; durability not guaranteed");
    } else if (!it.batch && it.reasons[0] == REST_ID_TAKEN) {
        resp = rest_response_error(GV_HTTP_409_CONFLICT, "id_exists", "A row with this id already exists");
    } else {
        resp = rest_write_response(&it, slots, upsert, created);
    }
out:
    gv_free(slots);
    rest_items_free(&it);
    gv_json_free(body);
    return resp;
}

GV_HttpResponse *rest_handle_vectors_post(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    return rest_write_rows(ctx, request, 0);
}

GV_HttpResponse *rest_handle_vectors_upsert(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    return rest_write_rows(ctx, request, 1);
}

void rest_row_id_from_metadata(const GV_Database *db, const GV_Metadata *meta, char *out, size_t size) {
    size_t slot;
    const char *id = metadata_find(meta, GV_ID_META_KEY);
    out[0] = '\0';
    if (id && strlen(id) < size && db_get_index_by_id(db, id, &slot) == 0) snprintf(out, size, "%s", id);
}

/** @brief Append one row object: index, id, and the parts @p shape asks for. */
static void rest_emit_row(RestSb *sb, const GV_Database *db, size_t slot, const float *vec, size_t dim,
                          const GV_Metadata *meta, RestResultShape shape) {
    char id[GV_REST_RESULT_ID_MAX];
    rest_row_id_from_metadata(db, meta, id, sizeof(id));
    rest_sb_puts(sb, "{");
    rest_sb_row(sb, slot, id);
    rest_sb_row_parts(sb, vec, dim, meta, shape);
    rest_sb_puts(sb, "}");
}

int rest_index_keeps_rows(GV_IndexType type) {
    return type != GV_INDEX_TYPE_IVFPQ && type != GV_INDEX_TYPE_IVFFLAT && type != GV_INDEX_TYPE_PQ &&
           type != GV_INDEX_TYPE_IVFSQ8 && type != GV_INDEX_TYPE_IVFTURBOQUANT && type != GV_INDEX_TYPE_SPARSE;
}

static GV_HttpResponse *rest_rows_not_kept(void) {
    return rest_bad_request("unsupported_index", "This index type keeps no rows to read or change");
}

static GV_HttpResponse *rest_row_missing(int rc) {
    if (rc == -4) return rest_rows_not_kept();
    if (rc == -1 || rc == -2) return rest_not_found(rc == -2 ? "Vector has been deleted" : "Vector not found");
    return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "memory_error", "Failed to copy vector");
}

/** @brief Shared body of both GET routes: the row named by @p id, or by @p slot when it is NULL. */
static GV_HttpResponse *rest_read_row(const GV_Database *db, const char *id, size_t slot) {
    size_t dim = database_dimension(db);
    float *vec = rest_vectors_alloc(1, dim);
    if (!vec) return rest_memory_error();
    GV_Metadata *meta = NULL;
    int rc = id ? db_get_by_id(db, id, vec, dim, &meta, &slot) : db_get_vector_copy(db, slot, vec, dim, &meta);
    GV_HttpResponse *resp;
    if (rc != 0) {
        resp = rest_row_missing(id && rc == -2 ? -1 : rc);
    } else {
        RestSb sb = {0};
        rest_emit_row(&sb, db, slot, vec, dim, meta, (RestResultShape){1, 1});
        resp = rest_sb_response(&sb, GV_HTTP_200_OK, "application/json");
    }
    gv_free(vec);
    metadata_free(meta);
    return resp;
}

GV_HttpResponse *rest_handle_vectors_get(const GV_HandlerContext *ctx, const GV_HttpRequest *request,
                                         size_t vector_index) {
    (void)request;
    if (!ctx || !ctx->db) return rest_no_database();
    return rest_read_row(ctx->db, NULL, vector_index);
}

GV_HttpResponse *rest_handle_id_get(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    if (!ctx || !ctx->db) return rest_no_database();
    if (!rest_id_valid(request->param)) return rest_bad_request("invalid_id", REST_ID_RULE);
    return rest_read_row(ctx->db, request->param, 0);
}

/** @brief Shared body of both PUT routes: merge "metadata" and replace "data" of one row, named by @p id or @p slot. */
static GV_HttpResponse *rest_update_row(const GV_HandlerContext *ctx, const GV_HttpRequest *request,
                                        const char *id, size_t slot) {
    if (!ctx || !ctx->db) return rest_no_database();
    GV_HttpResponse *resp = NULL;
    GV_JsonValue *body = rest_body_object(request, &resp);
    if (!body) return resp;
    size_t dim = database_dimension(ctx->db);
    const GV_JsonValue *data = gv_json_object_get(body, "data");
    const GV_JsonValue *meta = gv_json_object_get(body, "metadata");
    RestMeta m = {0};
    float *vec = NULL;
    if (!data && !meta) {
        resp = rest_bad_request("invalid_request", "Request must include 'data' or 'metadata'");
    } else if (data && (!gv_json_is_array(data) || gv_json_array_length(data) != dim)) {
        resp = rest_bad_request("dimension_mismatch", "'data' must be an array of the database's dimension");
    } else if (meta && (!gv_json_is_object(meta) || gv_json_object_length(meta) > GV_REST_MAX_META_PAIRS)) {
        resp = rest_bad_request("invalid_metadata", "'metadata' must be an object of at most 1024 keys");
    } else if ((data && !(vec = rest_vectors_alloc(1, dim))) ||
               rest_meta_collect(body, &m) != 0) {
        resp = rest_memory_error();
    } else if (data && rest_parse_vector(data, dim, vec) != 0) {
        resp = rest_bad_request("invalid_vector", "Vector values must be finite numbers");
    } else if (rest_meta_sets_id(&m)) {
        resp = rest_bad_request("invalid_metadata", REST_ID_RESERVED);
    } else {
        int rc;
        if (id) {
            rc = db_update_by_id(ctx->db, id, vec, dim, m.keys, m.vals, m.n);
            if (rc != 0 && db_get_index_by_id(ctx->db, id, &slot) != 0) rc = -2;
        } else {
            rc = db_update_row(ctx->db, slot, vec, dim, m.keys, m.vals, m.n);
        }
        resp = rc == 0 ? rest_response_success("Vector updated")
             : rc == -2
                 ? rest_not_found("Vector not found")
             : m.n > 0 && !rest_index_keeps_rows(ctx->db->index_type)
                 ? rest_rows_not_kept()
                 : rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "update_failed", "Failed to update vector");
    }
    gv_free(vec);
    rest_meta_free(&m);
    gv_json_free(body);
    return resp;
}

GV_HttpResponse *rest_handle_vectors_put(const GV_HandlerContext *ctx, const GV_HttpRequest *request,
                                         size_t vector_index) {
    return rest_update_row(ctx, request, NULL, vector_index);
}

GV_HttpResponse *rest_handle_id_put(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    if (!rest_id_valid(request->param)) return rest_bad_request("invalid_id", REST_ID_RULE);
    return rest_update_row(ctx, request, request->param, 0);
}

GV_HttpResponse *rest_handle_vectors_delete(const GV_HandlerContext *ctx, const GV_HttpRequest *request,
                                            size_t vector_index) {
    if (!ctx || !ctx->db) return rest_no_database();
    if (db_delete_vector_by_index(ctx->db, vector_index) != 0) return rest_not_found("Vector not found or already deleted");
    rest_record_deletes(ctx, request, 1);
    return rest_success_with("deleted_index", gv_json_number((double)vector_index));
}

/** @brief Delete the row of @p id; 0, -1 on failure, -2 when no row has it. */
static int rest_delete_id(GV_Database *db, const char *id) {
    size_t slot;
    if (db_get_index_by_id(db, id, &slot) != 0) return -2;
    if (db_delete_by_id(db, id) == 0) return 0;
    return db_get_index_by_id(db, id, &slot) == 0 ? -1 : -2;
}

GV_HttpResponse *rest_handle_id_delete(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    if (!ctx || !ctx->db) return rest_no_database();
    if (!rest_id_valid(request->param)) return rest_bad_request("invalid_id", REST_ID_RULE);
    int rc = rest_delete_id(ctx->db, request->param);
    if (rc == -2) return rest_not_found("Vector not found");
    if (rc != 0) {
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "delete_failed", "Failed to delete vector");
    }
    rest_record_deletes(ctx, request, 1);
    return rest_success_with("deleted_id", gv_json_string(request->param));
}

/** @brief Read a non-empty "ids" array of valid ids; NULL when valid, else the response. */
static GV_HttpResponse *rest_ids_check(const GV_JsonValue *ids) {
    if (!ids || !gv_json_is_array(ids) || gv_json_array_length(ids) == 0) {
        return rest_bad_request("invalid_request", "'ids' must be a non-empty array");
    }
    size_t n = gv_json_array_length(ids);
    if (n > GV_REST_MAX_IDS) return rest_bad_request("invalid_request", "At most 10000 ids per request");
    for (size_t i = 0; i < n; i++) {
        if (!rest_id_valid(gv_json_get_string(gv_json_array_get(ids, i)))) {
            return rest_bad_request("invalid_id", REST_ID_RULE);
        }
    }
    return NULL;
}

GV_HttpResponse *rest_handle_vectors_fetch(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    if (!ctx || !ctx->db) return rest_no_database();
    GV_HttpResponse *resp = NULL;
    GV_JsonValue *body = rest_body_object(request, &resp);
    if (!body) return resp;
    const GV_JsonValue *ids = gv_json_object_get(body, "ids");
    RestResultShape shape = rest_result_shape(body, (RestResultShape){1, 1});
    size_t dim = database_dimension(ctx->db);
    resp = rest_ids_check(ids);
    if (!resp && shape.include_vectors &&
        gv_json_array_length(ids) > rest_max_vectors(dim)) {
        resp = rest_bad_request("too_large", "Response too large; ask for fewer ids or set include_vectors to false");
    }
    float *vec = resp ? NULL : rest_vectors_alloc(1, dim);
    if (!resp && !vec) resp = rest_memory_error();
    if (resp) {
        gv_json_free(body);
        return resp;
    }
    RestSb rows = {0}, missing = {0};
    rest_sb_puts(&rows, "{\"vectors\":[");
    rest_sb_puts(&missing, "],\"missing\":[");
    int first = 1, first_missing = 1;
    for (size_t i = 0; i < gv_json_array_length(ids); i++) {
        const char *id = gv_json_get_string(gv_json_array_get(ids, i));
        GV_Metadata *meta = NULL;
        size_t slot = 0;
        int rc = db_get_by_id(ctx->db, id, vec, dim, &meta, &slot);
        if (rc != 0) {
            if (!first_missing) rest_sb_puts(&missing, ",");
            first_missing = 0;
            rest_sb_string(&missing, id);
            continue;
        }
        if (!first) rest_sb_puts(&rows, ",");
        first = 0;
        rest_emit_row(&rows, ctx->db, slot, vec, dim, meta, shape);
        metadata_free(meta);
    }
    rest_sb_puts(&missing, "]}");
    if (missing.err) rows.err = 1;
    else rest_sb_put(&rows, missing.data, missing.len);
    gv_free(missing.data);
    gv_free(vec);
    gv_json_free(body);
    return rest_sb_response(&rows, GV_HTTP_200_OK, "application/json");
}

/** @brief Delete every row matching the "filter" of @p body; rows deleted, or -1 with *@p resp set. */
static int rest_delete_matching(const GV_HandlerContext *ctx, const GV_JsonValue *body, GV_HttpResponse **resp) {
    char *expr = NULL;
    GV_Filter *parsed = rest_filter_text(body, &expr) == 0 && expr ? filter_parse(expr) : NULL;
    if (!parsed) {
        gv_free(expr);
        *resp = rest_bad_request("invalid_filter", "'filter' must be a non-empty filter expression or object");
        return -1;
    }
    filter_destroy(parsed);
    int n = db_delete_by_filter(ctx->db, expr);
    gv_free(expr);
    if (n < 0) {
        *resp = rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "delete_failed", "Failed to delete by filter");
    }
    return n;
}

GV_HttpResponse *rest_handle_vectors_remove(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    if (!ctx || !ctx->db) return rest_no_database();
    GV_HttpResponse *resp = NULL;
    GV_JsonValue *body = rest_body_object(request, &resp);
    if (!body) return resp;
    const GV_JsonValue *ids = gv_json_object_get(body, "ids");
    if ((ids != NULL) == (gv_json_object_get(body, "filter") != NULL)) {
        gv_json_free(body);
        return rest_bad_request("invalid_request", "Give either 'ids' or 'filter'");
    }
    size_t deleted = 0;
    GV_JsonValue *missing = gv_json_array();
    if (ids) {
        resp = rest_ids_check(ids);
        int failed = 0;
        if (!resp) {
            db_wal_batch_begin();
            for (size_t i = 0; i < gv_json_array_length(ids); i++) {
                const char *id = gv_json_get_string(gv_json_array_get(ids, i));
                int rc = rest_delete_id(ctx->db, id);
                if (rc == 0) deleted++;
                else if (rc == -2) gv_json_array_push(missing, gv_json_string(id));
                else failed = 1;
            }
            if (db_wal_batch_end() != 0) failed = 1;
        }
        if (failed) {
            resp = rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "delete_failed",
                                       "Some rows could not be deleted durably");
        }
    } else {
        int n = rest_delete_matching(ctx, body, &resp);
        deleted = n > 0 ? (size_t)n : 0;
    }
    gv_json_free(body);
    rest_record_deletes(ctx, request, deleted);
    if (resp) {
        gv_json_free(missing);
        return resp;
    }
    GV_JsonValue *obj = gv_json_object();
    gv_json_object_set(obj, "deleted", gv_json_number((double)deleted));
    gv_json_object_set(obj, "missing", missing);
    return rest_response_json(obj);
}

/** Position of a listing: the next row to look at, and the last string id already returned. */
typedef struct {
    uint64_t boot;
    uint64_t epoch;
    uint64_t slot;
    char id[GV_REST_RESULT_ID_MAX];
} RestCursor;

/** @brief Random value of this process, so a cursor from before a restart is not mistaken for a current one. */
static uint64_t rest_boot(void) {
    static uint64_t boot_nonce;
    uint64_t seen = __atomic_load_n(&boot_nonce, __ATOMIC_ACQUIRE);
    if (seen) return seen;
    uint64_t fresh = 0;
    if (gv_secure_random_bytes((unsigned char *)&fresh, sizeof(fresh)) != 0 || !fresh) fresh = (uint64_t)time(NULL) | 1;
    return __atomic_compare_exchange_n(&boot_nonce, &seen, fresh, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE) ? fresh : seen;
}

/** @brief Write @p c as an opaque URL-safe token. */
static void rest_cursor_write(const RestCursor *c, char *out, size_t size) {
    int n = snprintf(out, size, "%016" PRIx64 "%016" PRIx64 "%016" PRIx64, c->boot, c->epoch, c->slot);
    for (const unsigned char *p = (const unsigned char *)c->id; *p && (size_t)n + 3 <= size; p++) {
        n += snprintf(out + n, size - (size_t)n, "%02x", *p);
    }
}

/** @brief Parse a token written by rest_cursor_write; 0 or -1. */
static int rest_cursor_read(const char *text, RestCursor *c) {
    size_t len = strlen(text);
    if (len < 48 || len % 2 != 0 || len > 48 + 2 * GV_REST_ID_MAX) return -1;
    unsigned char raw[24 + GV_REST_RESULT_ID_MAX] = {0};
    for (size_t i = 0; i < len; i++) {
        char ch = text[i];
        int v = ch >= '0' && ch <= '9' ? ch - '0' : ch >= 'a' && ch <= 'f' ? ch - 'a' + 10 : -1;
        if (v < 0) return -1;
        raw[i / 2] = (unsigned char)(raw[i / 2] << 4 | v);
    }
    uint64_t *parts[3] = {&c->boot, &c->epoch, &c->slot};
    for (size_t p = 0; p < 3; p++) {
        *parts[p] = 0;
        for (size_t i = 0; i < 8; i++) *parts[p] = *parts[p] << 8 | raw[p * 8 + i];
    }
    memcpy(c->id, raw + 24, sizeof(c->id));
    return c->id[0] == '\0' || rest_id_valid(c->id) ? 0 : -1;
}

typedef struct {
    size_t limit;
    RestResultShape shape;
    RestFilter filter;
    char cursor[48 + 2 * GV_REST_ID_MAX + 2];
} RestList;

/** @brief Whether option @p key is in @p qs, copied to @p val; one that cannot be read sets @p bad, after which none is. */
static int rest_query_option(const char *qs, const char *key, char *val, size_t size, const char *code, GV_HttpResponse **bad) {
    int rc = *bad ? -1 : rest_parse_query_param(qs, key, val, size);
    if (rc == GV_REST_PARAM_BAD) {
        char why[128];
        snprintf(why, sizeof(why), "'%s' is malformed or longer than %zu bytes", key, size - 1);
        *bad = rest_bad_request(code, why);
    }
    return rc == 0;
}

/** @brief Read listing options from the query string of a GET. */
static GV_HttpResponse *rest_list_from_query(const char *qs, RestList *l) {
    char val[4096];
    uint64_t n;
    GV_HttpResponse *bad = NULL;
    if (!qs) return NULL;
    if (rest_query_option(qs, "limit", val, sizeof(val), "invalid_request", &bad)) {
        if (rest_parse_index(val, &n) != 0 || n < 1 || n > REST_LIST_MAX) {
            return rest_bad_request("invalid_request", "'limit' must be between 1 and 1000");
        }
        l->limit = (size_t)n;
    }
    if (rest_query_option(qs, "include_vectors", val, sizeof(val), "invalid_request", &bad)) {
        l->shape.include_vectors = strcmp(val, "true") == 0 || strcmp(val, "1") == 0;
    }
    if (rest_query_option(qs, "include_metadata", val, sizeof(val), "invalid_request", &bad)) {
        l->shape.include_metadata = strcmp(val, "true") == 0 || strcmp(val, "1") == 0;
    }
    if (rest_query_option(qs, "filter", val, sizeof(val), "invalid_filter", &bad) &&
        !(l->filter.expr = filter_parse(val))) {
        return rest_bad_request("invalid_filter", "Filter expression does not parse");
    }
    if (rest_query_option(qs, "cursor", val, sizeof(val), "invalid_cursor", &bad) &&
        snprintf(l->cursor, sizeof(l->cursor), "%s", val) >= (int)sizeof(l->cursor)) {
        return rest_bad_request("invalid_cursor", "Unknown cursor");
    }
    return bad;
}

/** @brief Read listing options from the JSON body of a POST. */
static GV_HttpResponse *rest_list_from_body(const GV_JsonValue *body, RestList *l) {
    l->shape = rest_result_shape(body, l->shape);
    if (rest_json_size(body, "limit", 1, REST_LIST_MAX, &l->limit) != 0) {
        return rest_bad_request("invalid_request", "'limit' must be between 1 and 1000");
    }
    const GV_JsonValue *cursor = gv_json_object_get(body, "cursor");
    if (cursor && !gv_json_is_null(cursor)) {
        const char *text = gv_json_get_string(cursor);
        if (!text || snprintf(l->cursor, sizeof(l->cursor), "%s", text) >= (int)sizeof(l->cursor)) {
            return rest_bad_request("invalid_cursor", "Unknown cursor");
        }
    }
    return rest_filter_parse(body, &l->filter);
}

/** @brief Row to resume at; NULL, or a 409 once compaction renumbered the rows and the last id is gone. */
static GV_HttpResponse *rest_list_resume(const GV_Database *db, const RestList *l, RestCursor *at) {
    memset(at, 0, sizeof(*at));
    at->boot = rest_boot();
    at->epoch = db_compaction_epoch(db);
    if (!l->cursor[0]) return NULL;
    RestCursor c;
    if (rest_cursor_read(l->cursor, &c) != 0) return rest_bad_request("invalid_cursor", "Unknown cursor");
    if (c.boot == at->boot && c.epoch == at->epoch) {
        *at = c;
        return NULL;
    }
    size_t slot;
    if (c.id[0] && db_get_index_by_id(db, c.id, &slot) == 0) {
        at->slot = (uint64_t)slot + 1;
        memcpy(at->id, c.id, sizeof(at->id));
        return NULL;
    }
    return rest_response_error(GV_HTTP_409_CONFLICT, "cursor_expired",
                               "Rows were renumbered since this page; start the listing again");
}

/** @brief Rows that may match @p f by the metadata index; NULL when it cannot tell or reading @p left rows is quicker. The caller frees it. */
static GV_IdBitmap *rest_filter_rows(const GV_Database *db, const RestFilter *f, size_t left) {
    GV_IdBitmap *rows = NULL;
    int exact;
    pthread_rwlock_rdlock((pthread_rwlock_t *)&db->rwlock);
    if (db->metadata_index && f->expr && gv_filter_index_values(f->expr, db->metadata_index) / GV_FILTER_VALUES_PER_ROW < left) {
        rows = gv_filter_build_bitmap_rows(f->expr, db->metadata_index, db->soa_storage, &exact);
    } else if (db->metadata_index && !f->expr && f->key) {
        const GV_IdBitmap *ids = metadata_index_query_bitmap(db->metadata_index, f->key, f->value);
        rows = ids ? gv_id_bitmap_clone(ids) : gv_id_bitmap_create();
    }
    pthread_rwlock_unlock((pthread_rwlock_t *)&db->rwlock);
    return rows;
}

/** @brief Append rows from @p at until the page, scan or byte budget is used up; advances @p at. 1 when rows may remain. */
static int rest_list_page(const GV_Database *db, const RestList *l, size_t dim, float *vec,
                          RestCursor *at, RestSb *sb, size_t *emitted) {
    size_t total = database_count(db), scanned = 0;
    size_t row_max = rest_max_vectors(dim);
    size_t limit = l->shape.include_vectors && l->limit > row_max ? (row_max ? row_max : 1) : l->limit;
    GV_IdBitmap *rows = NULL;
    while (at->slot < total && *emitted < limit && scanned < REST_LIST_SCAN_MAX) {
        if (!rows && scanned > 0 && scanned % REST_LIST_HEAD == 0 && rest_filter_active(&l->filter)) {
            size_t need = (limit - *emitted) * scanned / (*emitted ? *emitted : 1), rest = total - (size_t)at->slot;
            rows = rest_filter_rows(db, &l->filter, need < rest ? need : rest);
        }
        if (rows) at->slot = gv_id_bitmap_next(rows, at->slot);
        if (at->slot >= total) break;
        size_t slot = (size_t)at->slot++;
        scanned++;
        GV_Metadata *meta = NULL;
        if (db_get_vector_copy(db, slot, vec, dim, &meta) != 0) {
            metadata_free(meta);
            continue;
        }
        if (rest_filter_matches(&l->filter, meta)) {
            if (*emitted) rest_sb_puts(sb, ",");
            rest_emit_row(sb, db, slot, vec, dim, meta, l->shape);
            rest_row_id_from_metadata(db, meta, at->id, sizeof(at->id));
            (*emitted)++;
        }
        metadata_free(meta);
    }
    gv_id_bitmap_free(rows);
    return at->slot < total;
}

GV_HttpResponse *rest_handle_vectors_list(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    if (!ctx || !ctx->db) return rest_no_database();
    RestList l;
    memset(&l, 0, sizeof(l));
    l.limit = REST_LIST_DEFAULT;
    l.shape = (RestResultShape){0, 1};
    GV_HttpResponse *resp = NULL;
    GV_JsonValue *body = NULL;
    if (request->method == GV_HTTP_POST) {
        body = rest_body_object(request, &resp);
        if (body) resp = rest_list_from_body(body, &l);
    } else {
        resp = rest_list_from_query(request->query_string, &l);
    }
    size_t dim = database_dimension(ctx->db);
    float *vec = resp ? NULL : rest_vectors_alloc(1, dim);
    if (!resp && !vec) resp = rest_memory_error();
    for (int attempt = 0; !resp; attempt++) {
        RestCursor at;
        resp = rest_list_resume(ctx->db, &l, &at);
        if (resp) break;
        RestSb sb = {0};
        size_t n = 0;
        rest_sb_puts(&sb, "{\"vectors\":[");
        int more = rest_list_page(ctx->db, &l, dim, vec, &at, &sb, &n);
        if (db_compaction_epoch(ctx->db) != at.epoch && attempt < GV_REST_READ_RETRIES) {
            gv_free(sb.data);
            continue;
        }
        rest_sb_puts(&sb, "],\"count\":");
        rest_sb_number(&sb, (double)n);
        rest_sb_puts(&sb, ",\"next_cursor\":");
        char token[sizeof(l.cursor)];
        if (more) rest_cursor_write(&at, token, sizeof(token));
        rest_sb_string(&sb, more ? token : NULL);
        rest_sb_puts(&sb, "}");
        resp = rest_sb_response(&sb, GV_HTTP_200_OK, "application/json");
    }
    gv_free(vec);
    rest_filter_free(&l.filter);
    gv_json_free(body);
    return resp;
}
