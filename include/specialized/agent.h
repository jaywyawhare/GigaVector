#ifndef GIGAVECTOR_GV_AGENT_H
#define GIGAVECTOR_GV_AGENT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file agent.h
 * @brief Natural language to searches, mutations and personalized results through an LLM. Thread-safe.
 */

typedef enum {
    GV_AGENT_QUERY       = 0,   /**< Natural language -> vector search. */
    GV_AGENT_TRANSFORM   = 1,   /**< Natural language -> data mutations. */
    GV_AGENT_PERSONALIZE = 2    /**< Natural language + user profile -> re-ranked results. */
} GV_AgentType;

/**
 * @brief Agent configuration structure.
 *
 * Defaults:
 *  - model:         "gpt-4o-mini"
 *  - temperature:   0.0
 *  - max_retries:   2
 *  - system_prompt_override: NULL (use built-in prompt for agent type)
 */
typedef struct {
    int agent_type;                     /**< GV_AgentType value. */
    const char *llm_provider;           /**< Provider string: "openai", "anthropic", or "google". */
    const char *api_key;                /**< API key for the LLM provider. */
    const char *model;                  /**< Model name (provider default if NULL). */
    float temperature;                  /**< Sampling temperature (default: 0.0). */
    int max_retries;                    /**< Maximum LLM call retries (default: 2). */
    const char *system_prompt_override; /**< Custom system prompt; NULL for built-in default. */
} GV_AgentConfig;

typedef struct GV_Agent GV_Agent;

/** @brief Result of an agent: the hits of a query, or the number of affected rows of a transformation. */
typedef struct {
    int success;                /**< 1 on success, 0 on failure. */
    char *response_text;        /**< Human-readable explanation from the LLM. */
    size_t *result_indices;     /**< Array of matching vector indices (query/personalize). */
    float *result_distances;    /**< Array of distances for each result (query/personalize). */
    size_t result_count;        /**< Number of results or affected rows. */
    char *generated_filter;     /**< Filter expression the agent chose (caller must not free). */
    char *error_message;        /**< Error description on failure; NULL on success. */
} GV_AgentResult;

/**
 * @brief Create an agent on a database, which must outlive it.
 *
 * @param db     Database handle (cast to const void* to avoid circular includes);
 *               must be non-NULL.
 * @param config Agent configuration; must be non-NULL.
 * @return Allocated agent handle, or NULL on failure.
 */
GV_Agent *agent_create(const void *db, const GV_AgentConfig *config);

/**
 * @brief Destroy an agent and release all resources.
 *
 * Safe to call with NULL.
 *
 * @param agent Agent handle.
 */
void agent_destroy(GV_Agent *agent);

/**
 * @brief Search as the LLM reads the query: vector or text, filter, count and metric. GV_AGENT_QUERY agents only.
 *
 * @param agent                Agent handle; must be non-NULL.
 * @param natural_language_query  Free-form query string; must be non-NULL.
 * @param k                    Maximum number of results to return.
 * @return Allocated result (caller must free with agent_free_result()),
 *         or NULL on allocation failure.
 */
GV_AgentResult *agent_query(GV_Agent *agent, const char *natural_language_query, size_t k);

/**
 * @brief Delete or update the vectors matching a filter that the LLM derives. GV_AGENT_TRANSFORM agents only.
 *
 * @param agent                      Agent handle; must be non-NULL.
 * @param natural_language_instruction  Free-form instruction; must be non-NULL.
 * @return Allocated result (caller must free with agent_free_result()),
 *         or NULL on allocation failure.
 */
GV_AgentResult *agent_transform(GV_Agent *agent, const char *natural_language_instruction);

/**
 * @brief Search, then re-rank by boosts that the LLM derives from the profile. GV_AGENT_PERSONALIZE agents only.
 *
 * @param agent             Agent handle; must be non-NULL.
 * @param query             Natural-language query; must be non-NULL.
 * @param user_profile_json JSON string describing user preferences; must be non-NULL.
 * @param k                 Maximum number of results to return.
 * @return Allocated result (caller must free with agent_free_result()),
 *         or NULL on allocation failure.
 */
GV_AgentResult *agent_personalize(GV_Agent *agent, const char *query,
                                     const char *user_profile_json, size_t k);

/**
 * @brief Free an agent result and all owned memory.
 *
 * Safe to call with NULL.
 *
 * @param result Result to free.
 */
void agent_free_result(GV_AgentResult *result);

/**
 * @brief Describe the metadata fields (names, types, example values) in the system prompt.
 *
 * Rebuilds the prompt, keeping any system_prompt_override.
 *
 * @param agent       Agent handle; must be non-NULL.
 * @param schema_json JSON text, for example {"fields": [{"name": "category", "type": "string"}]}; copied.
 */
void agent_set_schema_hint(GV_Agent *agent, const char *schema_json);

#ifdef __cplusplus
}
#endif

#endif
