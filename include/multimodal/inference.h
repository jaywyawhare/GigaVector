/**
 * @file inference.h
 * @brief Text in, search results out: embeds text and stores or searches it in a GV_Database.
 *
 * Thread-safe: a mutex serializes all public functions.
 */

#ifndef GIGAVECTOR_GV_INFERENCE_H
#define GIGAVECTOR_GV_INFERENCE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Configuration of the inference engine; inference_create() copies the strings. */
typedef struct {
    const char *embed_provider;  /**< Embedding provider: "openai", "google", or "huggingface". */
    const char *api_key;         /**< API key for the embedding service. */
    const char *model;           /**< Model identifier (default: "text-embedding-3-small"). */
    size_t      dimension;       /**< Embedding dimension (default: 1536). */
    int         distance_type;   /**< Distance metric, see GV_DistanceType (default: cosine = 1). */
    size_t      cache_size;      /**< Maximum number of cached embeddings (default: 10000). */
} GV_InferenceConfig;

typedef struct GV_InferenceEngine GV_InferenceEngine;

/** @brief A search result, which owns @c text and @c metadata_json; free with inference_free_results(). */
typedef struct {
    size_t  index;          /**< Vector index in the underlying database. */
    float   distance;       /**< Distance / similarity score. */
    char   *text;           /**< Original text (if stored), or NULL. */
    char   *metadata_json;  /**< User-supplied metadata as JSON string, or NULL. */
} GV_InferenceResult;

/**
 * @brief Initialize an inference configuration with defaults.
 *
 * Defaults:
 *   - embed_provider: "openai"
 *   - model:          "text-embedding-3-small"
 *   - dimension:      1536
 *   - distance_type:  1 (cosine)
 *   - cache_size:     10000
 *
 * @param config Configuration to initialize; must be non-NULL.
 */
void inference_config_init(GV_InferenceConfig *config);

/**
 * @brief Create an inference engine over an open database of the same dimension, which it does not own.
 *
 * @param db     Open GV_Database handle (cast to void* for ABI flexibility).
 * @param config Inference configuration; must be non-NULL.
 * @return New engine handle, or NULL on error.
 */
GV_InferenceEngine *inference_create(void *db, const GV_InferenceConfig *config);

/**
 * @brief Destroy an inference engine and release all associated resources.
 *
 * Does NOT close the underlying database.  Safe to call with NULL.
 *
 * @param eng Engine handle to destroy.
 */
void inference_destroy(GV_InferenceEngine *eng);

/**
 * @brief Embed a text and add it, with metadata "_text" for the text and "_meta" for the user's JSON.
 *
 * @param eng           Engine handle; must be non-NULL.
 * @param text          Input text to embed and store; must be non-NULL.
 * @param metadata_json Optional JSON string of user metadata (may be NULL).
 * @return Index of the newly inserted vector (>= 0), or -1 on error.
 */
int inference_add(GV_InferenceEngine *eng, const char *text,
                     const char *metadata_json);

/**
 * @brief Embed and insert several texts as one batch.
 *
 * @param eng            Engine handle; must be non-NULL.
 * @param texts          Array of text strings to embed; must be non-NULL.
 * @param metadata_jsons Array of JSON metadata strings (may be NULL, or contain NULL entries).
 * @param count          Number of texts.
 * @return 0 on success, -1 on error.
 */
int inference_add_batch(GV_InferenceEngine *eng, const char **texts,
                           const char **metadata_jsons, size_t count);

/**
 * @brief Embed a query text and search the database for the k nearest results.
 *
 * @param eng        Engine handle; must be non-NULL.
 * @param query_text Query text to embed; must be non-NULL.
 * @param k          Maximum number of results to return.
 * @param results    Output array of at least @p k elements; filled on success.
 * @return Number of results found (0 to k), or -1 on error.
 */
int inference_search(GV_InferenceEngine *eng, const char *query_text,
                        size_t k, GV_InferenceResult *results);

/**
 * @brief Embed a query text and search with a metadata filter expression.
 *
 * The filter expression follows the same syntax as filter_parse().
 *
 * @param eng         Engine handle; must be non-NULL.
 * @param query_text  Query text to embed; must be non-NULL.
 * @param k           Maximum number of results to return.
 * @param filter_expr Metadata filter expression string; must be non-NULL.
 * @param results     Output array of at least @p k elements; filled on success.
 * @return Number of results found (0 to k), or -1 on error.
 */
int inference_search_filtered(GV_InferenceEngine *eng,
                                 const char *query_text, size_t k,
                                 const char *filter_expr,
                                 GV_InferenceResult *results);

/**
 * @brief Replace the vector and metadata at @p index, or append when @p index is the vector count.
 *
 * @param eng           Engine handle; must be non-NULL.
 * @param index         Target vector index.
 * @param text          New text to embed and store; must be non-NULL.
 * @param metadata_json Optional JSON metadata string (may be NULL).
 * @return 0 on success, -1 on error.
 */
int inference_upsert(GV_InferenceEngine *eng, size_t index,
                        const char *text, const char *metadata_json);

/**
 * @brief Free the strings of each result, not the array.
 *
 * @param results Array of results to free; may be NULL.
 * @param count   Number of elements in the array.
 */
void inference_free_results(GV_InferenceResult *results, size_t count);

#ifdef __cplusplus
}
#endif

#endif
