#ifndef GIGAVECTOR_GV_REST_HANDLERS_H
#define GIGAVECTOR_GV_REST_HANDLERS_H

#include "api/server.h"
#include "storage/database.h"
#include "features/json.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file rest_handlers.h
 * @brief REST API endpoint handlers for GigaVector HTTP server.
 *
 * This module provides the implementation of REST endpoints
 * for vector database operations.
 */

/**
 * @brief Context passed to all handlers.
 */
typedef struct {
    GV_Database *db;                   /**< Database instance. */
    const GV_ServerConfig *config;     /**< Server configuration. */
    struct GV_KnowledgeGraph *kg;      /**< Optional knowledge graph (may be NULL). */
    struct GV_GraphDB *graph;          /**< Optional property graph (may be NULL). */
    struct GV_TxnRegistry *txn_registry; /**< Optional client-transaction registry (may be NULL). */
    struct GV_ApiPolicy *policy;       /**< Optional shared auth/quota policy (may be NULL). */
    struct GV_AdminJobs *jobs;         /**< Optional admin job runner (may be NULL). */
    const char *backup_dir;            /**< Directory /backup writes to (NULL = disabled). */
    struct GV_Collections *collections; /**< Optional collections (may be NULL). */
    struct GV_Collection *held;        /**< Collection behind db, NULL for the main database. */
    const char *collection;            /**< Name of that collection, NULL for the main database. */
} GV_HandlerContext;

/**
 * @brief Create a JSON success response.
 *
 * @param data JSON data to include in response (takes ownership).
 * @return Allocated response structure.
 */
GV_HttpResponse *rest_response_json(GV_JsonValue *data);

/**
 * @brief Create a JSON error response.
 *
 * @param status HTTP status code.
 * @param error_code Error code string.
 * @param message Error message.
 * @return Allocated response structure.
 */
GV_HttpResponse *rest_response_error(GV_HttpStatus status,
                                         const char *error_code,
                                         const char *message);

/**
 * @brief Create a success response with message.
 *
 * @param message Success message.
 * @return Allocated response structure.
 */
GV_HttpResponse *rest_response_success(const char *message);

/**
 * @brief Free a response structure.
 *
 * @param response Response to free.
 */
void rest_response_free(GV_HttpResponse *response);

/**
 * @brief Parse URL path parameter (e.g., extract "123" from "/vectors/123").
 *
 * @param url Request URL.
 * @param prefix URL prefix (e.g., "/vectors/").
 * @param param_out Output buffer for parameter.
 * @param param_size Size of output buffer.
 * @return 0 on success, -1 if no parameter found.
 */
int rest_parse_path_param(const char *url, const char *prefix,
                              char *param_out, size_t param_size);

/** A query parameter that is there but cannot be read: answer 400 instead of ignoring it. */
#define GV_REST_PARAM_BAD (-2)

/**
 * @brief Parse query string parameter.
 *
 * @param query_string Query string (after '?').
 * @param key Parameter key to find.
 * @param value_out Output buffer for value.
 * @param value_size Size of output buffer.
 * @return 0 on success, -1 if absent, GV_REST_PARAM_BAD if malformed or too long for @p value_out.
 */
int rest_parse_query_param(const char *query_string, const char *key,
                               char *value_out, size_t value_size);

/**
 * @brief Find and percent-decode the @p nth (0-based) value of @p key in a query string.
 * @return 0 on success, -1 if absent, GV_REST_PARAM_BAD if malformed or too long for @p value_out.
 */
int rest_parse_query_param_nth(const char *query_string, const char *key, size_t nth,
                               char *value_out, size_t value_size);

/**
 * @brief Parse JSON request body.
 *
 * @param request HTTP request.
 * @param error Output JSON error code.
 * @return Parsed JSON value, or NULL on error.
 */
GV_JsonValue *rest_parse_body(const GV_HttpRequest *request, GV_JsonError *error);

/**
 * @brief Handle GET /health endpoint.
 *
 * Response: {"status": "healthy"|"degraded"|"unhealthy"}, 503 when unhealthy.
 */
GV_HttpResponse *rest_handle_health(const GV_HandlerContext *ctx,
                                        const GV_HttpRequest *request);

/** @brief Handle GET /health/details: status plus vector counts, dimension and open txns. */
GV_HttpResponse *rest_handle_health_details(const GV_HandlerContext *ctx,
                                            const GV_HttpRequest *request);

/** @brief Handle GET /livez liveness probe. */
GV_HttpResponse *rest_handle_livez(const GV_HandlerContext *ctx, const GV_HttpRequest *request);

/** @brief Handle GET /readyz: 200 when the database accepts writes, else 503. */
GV_HttpResponse *rest_handle_readyz(const GV_HandlerContext *ctx, const GV_HttpRequest *request);

/**
 * @brief Handle GET /stats endpoint.
 *
 * Returns database statistics.
 *
 * Response:
 * {
 *   "total_vectors": <count>,
 *   "total_inserts": <count>,
 *   "total_queries": <count>,
 *   "total_range_queries": <count>,
 *   "memory_bytes": <bytes>,
 *   "dimension": <dim>
 * }
 */
GV_HttpResponse *rest_handle_stats(const GV_HandlerContext *ctx,
                                       const GV_HttpRequest *request);

/**
 * @brief Handle GET /metrics - Prometheus text exposition of DB counters.
 */
GV_HttpResponse *rest_handle_metrics(const GV_HandlerContext *ctx,
                                         const GV_HttpRequest *request);

/** @brief POST /txn/begin - start a transaction; returns {"txn_id": "..."}. */
GV_HttpResponse *rest_handle_txn_begin(const GV_HandlerContext *ctx,
                                           const GV_HttpRequest *request);
/** @brief POST /txn/commit - body {"txn_id":"..."}; 200/404/409/503. */
GV_HttpResponse *rest_handle_txn_commit(const GV_HandlerContext *ctx,
                                            const GV_HttpRequest *request);
/** @brief POST /txn/rollback - body {"txn_id":"..."}; 200/404/503. */
GV_HttpResponse *rest_handle_txn_rollback(const GV_HandlerContext *ctx,
                                              const GV_HttpRequest *request);
/** @brief POST /txn/vectors - body {"txn_id","data"|"vectors"}; stages inserts. */
GV_HttpResponse *rest_handle_txn_vectors(const GV_HandlerContext *ctx,
                                         const GV_HttpRequest *request);
/** @brief POST /txn/delete - body {"txn_id","index":N}; stages a delete of a committed vector. */
GV_HttpResponse *rest_handle_txn_delete(const GV_HandlerContext *ctx,
                                        const GV_HttpRequest *request);
/** @brief POST /txn/search - body {"txn_id","query","k","distance"}; searches the txn snapshot. */
GV_HttpResponse *rest_handle_txn_search(const GV_HandlerContext *ctx,
                                        const GV_HttpRequest *request);

/**
 * @brief Handle POST /vectors endpoint.
 *
 * Add one or more vectors to the database.
 *
 * Request body:
 * {
 *   "vectors": [
 *     {
 *       "data": [0.1, 0.2, ...],
 *       "metadata": {"key": "value", ...}
 *     },
 *     ...
 *   ]
 * }
 *
 * Or single vector:
 * {
 *   "data": [0.1, 0.2, ...],
 *   "metadata": {"key": "value", ...}
 * }
 *
 * Response:
 * {
 *   "success": true,
 *   "inserted": <count>,
 *   "indices": [<index>, ...]
 * }
 */
GV_HttpResponse *rest_handle_vectors_post(const GV_HandlerContext *ctx,
                                              const GV_HttpRequest *request);

/**
 * @brief Handle GET /vectors/{id} endpoint.
 *
 * Get a vector by its index.
 *
 * Response:
 * {
 *   "index": <index>,
 *   "data": [0.1, 0.2, ...],
 *   "metadata": {"key": "value", ...}
 * }
 */
GV_HttpResponse *rest_handle_vectors_get(const GV_HandlerContext *ctx,
                                             const GV_HttpRequest *request,
                                             size_t vector_index);

/**
 * @brief Handle PUT /vectors/{id} endpoint.
 *
 * Update a vector by its index.
 *
 * Request body:
 * {
 *   "data": [0.1, 0.2, ...],
 *   "metadata": {"key": "value", ...}
 * }
 */
GV_HttpResponse *rest_handle_vectors_put(const GV_HandlerContext *ctx,
                                             const GV_HttpRequest *request,
                                             size_t vector_index);

/**
 * @brief Handle DELETE /vectors/{id} endpoint.
 *
 * Delete a vector by its index.
 *
 * Response:
 * {
 *   "success": true,
 *   "deleted_index": <index>
 * }
 */
GV_HttpResponse *rest_handle_vectors_delete(const GV_HandlerContext *ctx,
                                                const GV_HttpRequest *request,
                                                size_t vector_index);

/**
 * @brief Handle POST /search endpoint.
 *
 * Perform k-NN search.
 *
 * Request body:
 * {
 *   "query": [0.1, 0.2, ...],
 *   "k": 10,
 *   "distance": "euclidean"|"cosine"|"dot_product"|"manhattan",
 *   "filter": {
 *     "key": "value"
 *   },
 *   "include_vectors": false,    (default false: "data" is omitted)
 *   "include_metadata": true     (default true)
 * }
 *
 * Response:
 * {
 *   "results": [
 *     {
 *       "index": <index>,
 *       "distance": <distance>,
 *       "data": [0.1, 0.2, ...],              (only with include_vectors)
 *       "metadata": {"key": "value", ...}     (unless include_metadata is false)
 *     },
 *     ...
 *   ],
 *   "count": <count>,
 *   "latency_ms": <ms>
 * }
 */
GV_HttpResponse *rest_handle_search(const GV_HandlerContext *ctx,
                                        const GV_HttpRequest *request);

/**
 * @brief Handle POST /search/range endpoint.
 *
 * Perform range search.
 *
 * Request body:
 * {
 *   "query": [0.1, 0.2, ...],
 *   "radius": 0.5,
 *   "max_results": 100,
 *   "distance": "euclidean"|"cosine"|"dot_product"|"manhattan",
 *   "filter": {
 *     "key": "value"
 *   }
 * }
 */
GV_HttpResponse *rest_handle_search_range(const GV_HandlerContext *ctx,
                                              const GV_HttpRequest *request);

/**
 * @brief Handle POST /search/batch endpoint.
 *
 * Perform batch search.
 *
 * Request body:
 * {
 *   "queries": [[0.1, 0.2, ...], [0.3, 0.4, ...], ...],
 *   "k": 10,
 *   "distance": "euclidean"|"cosine"|"dot_product"|"manhattan"
 * }
 */
GV_HttpResponse *rest_handle_search_batch(const GV_HandlerContext *ctx,
                                              const GV_HttpRequest *request);

/**
 * @brief Handle POST /compact endpoint.
 *
 * Trigger database compaction.
 *
 * Response:
 * {
 *   "success": true,
 *   "message": "Compaction completed"
 * }
 */
GV_HttpResponse *rest_handle_compact(const GV_HandlerContext *ctx,
                                         const GV_HttpRequest *request);

/**
 * @brief Handle POST /save endpoint.
 *
 * Save database to disk.
 *
 * Request body (optional):
 * {
 *   "filepath": "/path/to/save"
 * }
 *
 * Response:
 * {
 *   "success": true,
 *   "filepath": "/path/saved"
 * }
 */
GV_HttpResponse *rest_handle_save(const GV_HandlerContext *ctx,
                                      const GV_HttpRequest *request);

/**
 * @brief Route a request to the appropriate handler.
 *
 * @param ctx Handler context.
 * @param request HTTP request.
 * @return HTTP response (caller must free).
 */
GV_HttpResponse *rest_route(const GV_HandlerContext *ctx,
                                const GV_HttpRequest *request);

/**
 * @brief Classify a request as a mutation (write/admin) vs a read.
 *
 * GET, HEAD and OPTIONS are reads; any other method is a mutation when
 * rest_required_permission() asks for write, delete or admin rights.
 *
 * @param url Request path (query string already stripped).
 * @param method HTTP method.
 * @return 1 if the request mutates state, 0 otherwise.
 */
int rest_request_is_mutation(const char *url, GV_HttpMethod method);

/**
 * @brief GV_API_PERM_* permission an endpoint requires.
 * @return Permission bit, or 0 for unauthenticated endpoints.
 */
uint32_t rest_required_permission(const char *url, GV_HttpMethod method);

/** @brief POST /ivfdisk/train - body {"vectors": [[...], ...]}; admin job. */
GV_HttpResponse *rest_handle_ivfdisk_train(const GV_HandlerContext *ctx,
                                           const GV_HttpRequest *request);

/** @brief GET /jobs/{id} - status of an admin job. */
GV_HttpResponse *rest_handle_job_status(const GV_HandlerContext *ctx,
                                        const GV_HttpRequest *request, uint64_t job_id);

/** GET /graph/stats - node/edge counts and mutation version. */
GV_HttpResponse *rest_handle_graph_stats(const GV_HandlerContext *ctx,
                                         const GV_HttpRequest *request);

/** GET /kg/expand?seed=ID&seed=ID&radius=N - triples within @c radius hops of the seeds. */
GV_HttpResponse *rest_handle_kg_expand(const GV_HandlerContext *ctx,
                                       const GV_HttpRequest *request);

/** POST /graph/wal/attach and POST /kg/wal/attach body: {"path": "..."} under data_dir/graph/ or data_dir/kg/. */
GV_HttpResponse *rest_handle_graph_wal_attach(const GV_HandlerContext *ctx,
                                              const GV_HttpRequest *request);
GV_HttpResponse *rest_handle_kg_wal_attach(const GV_HandlerContext *ctx,
                                           const GV_HttpRequest *request);

/** POST /graph/wal/checkpoint and POST /kg/wal/checkpoint. */
GV_HttpResponse *rest_handle_graph_wal_checkpoint(const GV_HandlerContext *ctx,
                                                  const GV_HttpRequest *request);
GV_HttpResponse *rest_handle_kg_wal_checkpoint(const GV_HandlerContext *ctx,
                                               const GV_HttpRequest *request);

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_GV_REST_HANDLERS_H */
