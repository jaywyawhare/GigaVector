/**
 * @file rest_collections.c
 * @brief REST routes that manage collections and serve the data routes inside one.
 */
#include "api/rest_internal.h"

#include <string.h>

#include "admin/collections.h"
#include "api/api_policy.h"
#include "core/log.h"
#include "core/memory.h"
#include "storage/db_internal.h"

/** @brief Read the optional "index" name; -1 when unknown or sparse. */
static int collection_index(const GV_JsonValue *body, GV_IndexType *out) {
    const GV_JsonValue *v = gv_json_object_get(body, "index");
    if (!v) return 0;
    const char *name = gv_json_get_string(v);
    return name && rest_index_type(name, out) == 0 && *out != GV_INDEX_TYPE_SPARSE ? 0 : -1;
}

/** @brief The answer for a collection operation that did not succeed. */
static GV_HttpResponse *collection_failed(const GV_HandlerContext *ctx, const GV_HttpRequest *request,
                                          const char *name, GV_CollectionStatus rc) {
    switch (rc) {
        case GV_COLLECTION_NOT_FOUND:
            return rest_response_error(GV_HTTP_404_NOT_FOUND, "unknown_collection", "No such collection");
        case GV_COLLECTION_EXISTS:
            return rest_response_error(GV_HTTP_409_CONFLICT, "collection_exists", "A collection with this name exists");
        case GV_COLLECTION_INVALID:
            return rest_bad_request("invalid_collection", "Invalid collection name, dimension or index");
        case GV_COLLECTION_BUSY:
            return rest_response_error(GV_HTTP_503_SERVICE_UNAVAILABLE, "collections_busy",
                                       "Too many collections are in use, or this one is still being dropped; retry later");
        default: {
            const char *why = gv_last_error();
            int tell = why[0] && rest_caller_may(ctx, request, GV_API_PERM_ADMIN, name);
            return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "collection_failed",
                                       tell ? why : "The collection could not be read or written");
        }
    }
}

static GV_HttpResponse *collections_off(void) {
    return rest_response_error(GV_HTTP_404_NOT_FOUND, "collections_disabled", "This server has no collections");
}

/** @brief The description of @p s as JSON. */
static GV_JsonValue *collection_json(const GV_CollectionSpec *s) {
    GV_JsonValue *obj = gv_json_object();
    gv_json_object_set(obj, "name", gv_json_string(s->name));
    gv_json_object_set(obj, "dimension", gv_json_number((double)s->dimension));
    gv_json_object_set(obj, "index", gv_json_string(rest_index_name(s->index_type)));
    gv_json_object_set(obj, "max_vectors", gv_json_number((double)s->max_vectors));
    gv_json_object_set(obj, "max_memory_bytes", gv_json_number((double)s->max_memory_bytes));
    gv_json_object_set(obj, "text_field", s->text_field[0] ? gv_json_string(s->text_field) : gv_json_null());
    gv_json_object_set(obj, "created_at", gv_json_number((double)s->created_at));
    return obj;
}

GV_HttpResponse *rest_handle_collections_list(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    if (!ctx->collections) return collections_off();
    gv_last_error_clear();
    char **names = NULL;
    size_t n = 0;
    if (collections_list(ctx->collections, &names, &n) != 0) return collection_failed(ctx, request, NULL, GV_COLLECTION_ERROR);
    GV_JsonValue *arr = gv_json_array();
    for (size_t i = 0; i < n; i++) {
        GV_CollectionSpec spec;
        if (rest_caller_may(ctx, request, GV_API_PERM_READ, names[i]) &&
            collections_describe(ctx->collections, names[i], &spec) == GV_COLLECTION_OK) {
            gv_json_array_push(arr, collection_json(&spec));
        }
        gv_free(names[i]);
    }
    gv_free(names);
    GV_JsonValue *obj = gv_json_object();
    gv_json_object_set(obj, "count", gv_json_number((double)gv_json_array_length(arr)));
    gv_json_object_set(obj, "collections", arr);
    return rest_response_json(obj);
}

/** @brief Fill @p spec from a create body; NULL when valid. */
static GV_HttpResponse *collection_parse(const GV_JsonValue *body, const char *name, GV_CollectionSpec *spec) {
    memset(spec, 0, sizeof(*spec));
    spec->index_type = GV_INDEX_TYPE_HNSW;
    if (!collection_name_valid(name)) {
        return rest_bad_request("invalid_name", "A collection name is 1 to 63 characters of [A-Za-z0-9_-]");
    }
    memcpy(spec->name, name, strlen(name) + 1);
    if (rest_json_size(body, "dimension", 1, GV_COLLECTION_DIMENSION_MAX, &spec->dimension) != 0 || spec->dimension == 0) {
        return rest_bad_request("invalid_request", "'dimension' must be between 1 and 65536");
    }
    if (collection_index(body, &spec->index_type) != 0) {
        return rest_bad_request("invalid_request", "Unknown 'index'");
    }
    if (rest_json_size(body, "max_vectors", 0, (size_t)1 << 48, &spec->max_vectors) != 0 ||
        rest_json_size(body, "max_memory_bytes", 0, (size_t)1 << 48, &spec->max_memory_bytes) != 0) {
        return rest_bad_request("invalid_request", "Limits must be non-negative whole numbers");
    }
    const GV_JsonValue *field = gv_json_object_get(body, "text_field");
    if (field && !gv_json_is_null(field)) {
        const char *text = gv_json_get_string(field);
        if (!text || !text[0] || strlen(text) >= sizeof(spec->text_field)) {
            return rest_bad_request("invalid_request", "'text_field' must be a metadata key of 1 to 127 bytes");
        }
        if (!rest_index_keeps_rows(spec->index_type)) {
            return rest_bad_request("invalid_request", "This index type keeps no rows to search by text");
        }
        memcpy(spec->text_field, text, strlen(text) + 1);
    }
    return NULL;
}

GV_HttpResponse *rest_handle_collection_create(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    if (!ctx->collections) return collections_off();
    GV_HttpResponse *resp = NULL;
    GV_JsonValue *body = rest_body_object(request, &resp);
    if (!body) return resp;
    GV_CollectionSpec spec;
    const char *main_name = ctx->config ? ctx->config->rbac_namespace : NULL;
    if (main_name && strcmp(main_name, request->param) == 0) {
        gv_json_free(body);
        return rest_bad_request("invalid_name", "This name stands for the main database in permissions");
    }
    resp = collection_parse(body, request->param, &spec);
    gv_json_free(body);
    if (resp) return resp;
    gv_last_error_clear();
    GV_CollectionStatus rc = collections_make(ctx->collections, &spec);
    if (rc == GV_COLLECTION_OK) rc = collections_describe(ctx->collections, request->param, &spec);
    if (rc != GV_COLLECTION_OK) return collection_failed(ctx, request, request->param, rc);
    resp = rest_response_json(collection_json(&spec));
    if (resp) resp->status = GV_HTTP_201_CREATED;
    return resp;
}

/** @brief GET /collections/{name} once the collection is open: its description and size. */
static GV_HttpResponse *collection_show(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    (void)request;
    GV_JsonValue *obj = collection_json(collection_spec(ctx->held));
    gv_json_object_set(obj, "vector_count", gv_json_number((double)database_live_count(ctx->db)));
    gv_json_object_set(obj, "memory_bytes", gv_json_number((double)db_get_memory_usage(ctx->db)));
    return rest_response_json(obj);
}

GV_HttpResponse *rest_handle_collection_get(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    return rest_with_collection(ctx, request, request->param, collection_show);
}

GV_HttpResponse *rest_handle_collection_drop(const GV_HandlerContext *ctx, const GV_HttpRequest *request) {
    if (!ctx->collections) return collections_off();
    gv_last_error_clear();
    GV_CollectionStatus rc = collections_drop(ctx->collections, request->param);
    if (rc != GV_COLLECTION_OK) return collection_failed(ctx, request, request->param, rc);
    return rest_success_with("dropped", gv_json_string(request->param));
}

/** Keeps a collection open until the log batch of the request is settled. */
typedef struct {
    DbOnSettled on;
    GV_Collection *col;
} HeldCollection;

static void held_collection_release(DbOnSettled *self, int durable) {
    (void)durable;
    collection_release(((HeldCollection *)self)->col);
    gv_free(self);
}

GV_HttpResponse *rest_with_collection(const GV_HandlerContext *ctx, const GV_HttpRequest *request,
                                      const char *name, GV_RestFn fn) {
    if (!ctx->collections) return collections_off();
    GV_Collection *col = NULL;
    HeldCollection *held = NULL;
    if (db_wal_batch_active() && (held = (HeldCollection *)gv_alloc(sizeof(*held))) == NULL)
        return rest_response_error(GV_HTTP_500_INTERNAL_ERROR, "out_of_memory", "Memory allocation failed");
    gv_last_error_clear();
    GV_CollectionStatus rc = collections_acquire(ctx->collections, name, &col);
    if (rc != GV_COLLECTION_OK) {
        gv_free(held);
        return collection_failed(ctx, request, name, rc);
    }
    GV_HandlerContext inner = *ctx;
    inner.db = collection_db(col);
    inner.held = col;
    inner.collection = collection_spec(col)->name;
    inner.kg = NULL;
    inner.graph = NULL;
    GV_HttpResponse *resp = fn(&inner, request);
    if (held == NULL) {
        collection_release(col);
    } else {
        *held = (HeldCollection){ { NULL, held_collection_release }, col };
        db_on_settled(&held->on);
    }
    /* cppcheck-suppress returnDanglingLifetime */
    return resp;
}
