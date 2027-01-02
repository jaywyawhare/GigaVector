/**
 * @file rest_internal.h
 * @brief Helpers shared by the REST handler files; not part of the public API.
 */
#ifndef GIGAVECTOR_GV_REST_INTERNAL_H
#define GIGAVECTOR_GV_REST_INTERNAL_H

#include <stddef.h>
#include <stdint.h>
#include <time.h>

#include "api/admin_jobs.h"
#include "api/rest_handlers.h"
#include "features/json.h"
#include "search/filter.h"
#include "storage/database.h"
#include "core/scope.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef GV_HttpResponse *(*GV_RestFn)(const GV_HandlerContext *, const GV_HttpRequest *);

#define GV_REST_MAX_K 65536u
#define GV_REST_MAX_META_PAIRS 1024u
#define GV_REST_MAX_EF 65536u
#define GV_REST_MAX_IDS 10000u
#define GV_REST_READ_RETRIES 16
#define GV_REST_JSON_NUMBER_MAX 26u

/** Longest string id accepted over HTTP, in bytes. */
#define GV_REST_ID_MAX 255u
#define GV_REST_RESULT_ID_MAX (GV_REST_ID_MAX + 1u)

/** Vector bytes one response may carry before the request is refused. */
#define GV_REST_MAX_VECTOR_BYTES ((size_t)64 << 20)

/** Growable response buffer; @c err latches an allocation failure. */
typedef struct {
    char *data;
    size_t len;
    size_t cap;
    int err;
} RestSb;

void rest_sb_reserve(RestSb *sb, size_t extra);
void rest_sb_put(RestSb *sb, const char *s, size_t n);
void rest_sb_puts(RestSb *sb, const char *s);
void rest_sb_number(RestSb *sb, double num);
void rest_sb_string(RestSb *sb, const char *str);
void rest_sb_vector(RestSb *sb, const float *v, size_t dim);
void rest_sb_metadata(RestSb *sb, const GV_Metadata *meta);
/** @brief Append "index" and, unless @p id is empty, "id": the start of every row object, without its brace. */
void rest_sb_row(RestSb *sb, size_t slot, const char *id);
GV_HttpResponse *rest_sb_response(RestSb *sb, GV_HttpStatus status, const char *ctype);

typedef struct {
    int include_vectors;
    int include_metadata;
} RestResultShape;

/** @brief Append the "data" and "metadata" members @p shape asks for. */
void rest_sb_row_parts(RestSb *sb, const float *vec, size_t dim, const GV_Metadata *meta, RestResultShape shape);

/** @brief Room for @p n vectors of @p dim floats, at least one float each; NULL on failure. */
float *rest_vectors_alloc(size_t n, size_t dim);
/** @brief Vectors of @p dim floats that fit in GV_REST_MAX_VECTOR_BYTES. */
size_t rest_max_vectors(size_t dim);

/** @brief Read include_vectors / include_metadata, keeping @p defaults for absent keys. */
RestResultShape rest_result_shape(const GV_JsonValue *body, RestResultShape defaults);

double rest_elapsed_ms(const struct timespec *start);

GV_HttpResponse *rest_bad_request(const char *code, const char *message);
GV_HttpResponse *rest_not_found(const char *message);
GV_HttpResponse *rest_no_database(void);
GV_HttpResponse *rest_memory_error(void);
/** @brief 429 response for a principal over its quota. */
GV_HttpResponse *rest_quota_error(void);
/** @brief {"success": true, @p key: @p value}, taking @p value (NULL leaves the member out). */
GV_HttpResponse *rest_success_with(const char *key, GV_JsonValue *value);
/** @brief Charge @p count queries to the caller; NULL when admitted, else the 429 response. */
GV_HttpResponse *rest_charge_queries(const GV_HandlerContext *ctx, const GV_HttpRequest *request, size_t count);
/** @brief Take @p count deleted rows off the caller's quota. */
void rest_record_deletes(const GV_HandlerContext *ctx, const GV_HttpRequest *request, size_t count);
/** @brief Directory the caller may write files below. */
const char *rest_data_dir(const GV_HandlerContext *ctx);
/** @brief Index type called @p name; 0, or -1 with @p out untouched when unknown. */
int rest_index_type(const char *name, GV_IndexType *out);

/** @brief Name of index type @p type, or "unknown". */
const char *rest_index_name(GV_IndexType type);

/** @brief Distance metric called @p name; 0, or -1 when unknown. */
int rest_metric_type(const char *name, GV_DistanceType *out);
const char *rest_metric_name(GV_DistanceType metric);

/** @brief Value of a hex digit, or -1. */
int rest_hex_digit(char c);
GV_HttpResponse *rest_distance_error(const char *key);

/** @brief Parse the request body as a JSON object; NULL with *@p err set to the response on failure. */
GV_JsonValue *rest_body_object(const GV_HttpRequest *request, GV_HttpResponse **err);

/** @brief Read integer @p key in [min, max] into @p out, keeping @p out when absent; -1 when present but invalid. */
int rest_json_size(const GV_JsonValue *body, const char *key, size_t min, size_t max, size_t *out);

/** @brief Read finite number @p key into @p out, keeping @p out when absent; -1 when present but invalid. */
int rest_json_double(const GV_JsonValue *body, const char *key, double *out);

/** @brief Read the metric named by @p key into @p out, keeping @p out when absent; -1 when present but unknown. */
int rest_json_metric(const GV_JsonValue *body, const char *key, GV_DistanceType *out);
/** @brief Whether @p v is a vector: an array of numbers, or a string of base64 little-endian float32 values. */
int rest_is_vector(const GV_JsonValue *v);

/** @brief How many values vector @p v holds; 0 when it is none or its text cannot hold a whole number of them. */
size_t rest_vector_length(const GV_JsonValue *v);

/** @brief Copy a vector of exactly @p dim finite floats into @p out; 0 or -1. */
int rest_parse_vector(const GV_JsonValue *v, size_t dim, float *out);

/** @brief Parse a non-empty all-digit decimal path segment into @p out; -1 otherwise. */
int rest_parse_index(const char *s, uint64_t *out);

/** Metadata pairs of one JSON item; values are borrowed from the document or owned here. */
typedef struct {
    const char **keys;
    const char **vals;
    char **owned;
    size_t n;
} RestMeta;

/** @brief Collect the "metadata" object of @p item; 0, or -1 on allocation failure. */
int rest_meta_collect(const GV_JsonValue *item, RestMeta *out);
void rest_meta_free(RestMeta *m);

/** @brief 1..GV_REST_ID_MAX bytes of UTF-8 text without control characters. */
int rest_id_valid(const char *id);

/** @brief Validate one insert item; NULL when valid, else a static reason. */
const char *rest_validate_insert_item(const GV_JsonValue *item, size_t dim, float *vec);

/** A request filter: either one key == value pair or a compiled expression. */
typedef struct {
    const char *key;
    const char *value;
    GV_Filter *expr;
} RestFilter;

/** @brief Read "filter" (expression string or {"field": value} object); NULL when absent or valid, else the response. */
GV_HttpResponse *rest_filter_parse(const GV_JsonValue *body, RestFilter *out);
/** @brief 1 when @p f restricts the rows. */
int rest_filter_active(const RestFilter *f);
/** @brief 1 when metadata @p m passes @p f. */
int rest_filter_matches(const RestFilter *f, const GV_Metadata *m);
void rest_filter_free(RestFilter *f);

/** @brief Copy "filter" to @p out as an expression to free, NULL when absent or empty; -1 when it has no such form. */
int rest_filter_text(const GV_JsonValue *body, char **out);

/** @brief Id of a row from its own metadata when the id map agrees, else "". */
void rest_row_id_from_metadata(const GV_Database *db, const GV_Metadata *meta, char *out, size_t size);

/** @brief 1 when @p snap or "<snap>.wal" is one of the files of @p db. */
int rest_aliases_db_files(const GV_Database *db, const char *snap);

/** @brief 1 when @p path is a file @p db keeps next to its own: its write-ahead log, text index, id map or index data. */
int rest_is_side_file(const GV_Database *db, const char *path);

/** @brief Queue an admin job (202 + job id), or run it inline without a runner. */
GV_HttpResponse *rest_run_admin_job(const GV_HandlerContext *ctx, const char *kind, GV_JobFn fn,
                                    void *arg, GV_JobFreeFn free_fn, const char *result_key);

/** @brief 1 when the caller may use @p perm (GV_API_PERM_*) on @p resource (NULL = the main database). */
int rest_caller_may(const GV_HandlerContext *ctx, const GV_HttpRequest *request, uint32_t perm,
                    const char *resource);

GV_HttpResponse *rest_handle_vectors_upsert(const GV_HandlerContext *ctx, const GV_HttpRequest *request);
GV_HttpResponse *rest_handle_vectors_list(const GV_HandlerContext *ctx, const GV_HttpRequest *request);
GV_HttpResponse *rest_handle_vectors_fetch(const GV_HandlerContext *ctx, const GV_HttpRequest *request);
GV_HttpResponse *rest_handle_vectors_remove(const GV_HandlerContext *ctx, const GV_HttpRequest *request);
GV_HttpResponse *rest_handle_id_get(const GV_HandlerContext *ctx, const GV_HttpRequest *request);
GV_HttpResponse *rest_handle_id_put(const GV_HandlerContext *ctx, const GV_HttpRequest *request);
GV_HttpResponse *rest_handle_id_delete(const GV_HandlerContext *ctx, const GV_HttpRequest *request);

/** @brief 1 when dense rows of an index type can be read back, which updates and a text index need. */
int rest_index_keeps_rows(GV_IndexType type);
/** @brief Index @p field of @p db for text search unless the database already does; 0 or -1. */
int rest_text_enable(GV_Database *db, const char *field);
GV_HttpResponse *rest_handle_search_text(const GV_HandlerContext *ctx, const GV_HttpRequest *request);
GV_HttpResponse *rest_handle_search_hybrid(const GV_HandlerContext *ctx, const GV_HttpRequest *request);

GV_HttpResponse *rest_handle_job(const GV_HandlerContext *ctx, const GV_HttpRequest *request);
GV_HttpResponse *rest_handle_train(const GV_HandlerContext *ctx, const GV_HttpRequest *request);
GV_HttpResponse *rest_handle_backup(const GV_HandlerContext *ctx, const GV_HttpRequest *request);
GV_HttpResponse *rest_handle_sql(const GV_HandlerContext *ctx, const GV_HttpRequest *request);

GV_HttpResponse *rest_handle_collections_list(const GV_HandlerContext *ctx, const GV_HttpRequest *request);
GV_HttpResponse *rest_handle_collection_create(const GV_HandlerContext *ctx, const GV_HttpRequest *request);
GV_HttpResponse *rest_handle_collection_get(const GV_HandlerContext *ctx, const GV_HttpRequest *request);
GV_HttpResponse *rest_handle_collection_drop(const GV_HandlerContext *ctx, const GV_HttpRequest *request);
/** @brief Run @p fn against collection @p name, holding it open for the call; 404 when unknown. */
GV_HttpResponse *rest_with_collection(const GV_HandlerContext *ctx, const GV_HttpRequest *request,
                                      const char *name, GV_RestFn fn);

/** A parsed k-NN request shared by the vector and hybrid routes. */
typedef struct {
    float *query;
    size_t k;
    GV_DistanceType metric;
    size_t ef;
    size_t nprobe;
    RestFilter filter;
    RestResultShape shape;
} RestKnn;

/** @brief Parse k, distance, ef_search, nprobe, filter and result shape; NULL when valid. */
GV_HttpResponse *rest_knn_parse(const GV_JsonValue *body, const GV_Database *db, RestResultShape defaults, RestKnn *out);
void rest_knn_free(RestKnn *q);
/** @brief Parse the "query" vector of @p body; NULL with *@p err set on failure. Caller frees. */
float *rest_query_vector(const GV_JsonValue *body, size_t dim, GV_HttpResponse **err);
/** @brief Answer with @p found hits and their string ids, freeing each hit's owned vector. */
GV_HttpResponse *rest_response_search_results(const GV_Database *db, GV_SearchResult *results, int found,
                                              size_t dim, double latency_ms, RestResultShape shape);
/** @brief Install @p q's ef_search and nprobe for this thread; restore with gv_search_override_restore. */
GV_SearchOverride rest_knn_tune(const RestKnn *q);
/** @brief Run one k-NN for @p q; hits, or -1. */
int rest_knn_run(const GV_Database *db, const RestKnn *q, const float *query, size_t k, int materialize,
                 GV_SearchResult *out);

enum {
    GV_ROUTE_COLLECTION = 1u << 0,  /**< Also served under /collections/{name}. */
    GV_ROUTE_ANY = 1u << 1          /**< Any valid credential may call it; the handler filters. */
};

typedef struct {
    GV_HttpMethod method;
    const char *path;       /**< May end in one parameter: {index}, {job}, {name} or {id}. */
    GV_RestFn fn;
    uint32_t perm;          /**< GV_API_PERM_* the route needs; 0 = public probe. */
    unsigned flags;
} GV_RestRoute;

typedef struct GV_RestMatch {
    const GV_RestRoute *route;              /**< NULL when nothing matches. */
    int path_known;                         /**< The path exists under another method. */
    char collection[64];                    /**< Collection prefix, or "". */
    char resource[64];                      /**< Collection the permission applies to, or "" for the main database. */
    char param[GV_REST_RESULT_ID_MAX];      /**< Decoded path parameter, or "". */
} GV_RestMatch;

/** @brief Every route the server answers. */
const GV_RestRoute *rest_routes(size_t *count);
/** @brief Resolve a decoded path; the server's admission check and the router both use it. */
void rest_match(const char *path, GV_HttpMethod method, GV_RestMatch *out);
/** @brief GV_API_PERM_* needed for @p match of @p method. */
uint32_t rest_match_permission(const GV_RestMatch *match, GV_HttpMethod method);

#ifdef __cplusplus
}
#endif

#endif
