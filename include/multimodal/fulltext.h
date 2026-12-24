#ifndef GIGAVECTOR_GV_FULLTEXT_H
#define GIGAVECTOR_GV_FULLTEXT_H

#include <stddef.h>
#include <stdint.h>

#include "multimodal/bm25.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file fulltext.h
 * @brief Full-text search enhancements with Porter stemming, phrase matching,
 *        multilingual tokenization, and windowed top-k evaluation.
 *
 * Provides an advanced full-text search index built on BM25 scoring with
 * language-aware stemming, exact phrase matching via positional posting lists,
 * and pruned top-k evaluation.
 */

typedef enum {
    GV_LANG_ENGLISH    = 0,         /**< English (Porter stemmer). */
    GV_LANG_GERMAN     = 1,         /**< German (suffix stripping). */
    GV_LANG_FRENCH     = 2,         /**< French (suffix stripping). */
    GV_LANG_SPANISH    = 3,         /**< Spanish (suffix stripping). */
    GV_LANG_ITALIAN    = 4,         /**< Italian (suffix stripping). */
    GV_LANG_PORTUGUESE = 5,         /**< Portuguese (suffix stripping). */
    GV_LANG_AUTO       = 6          /**< Auto-detect language. */
} GV_FTLanguage;

typedef struct {
    GV_FTLanguage language;         /**< Language for stemming/stopwords (default: ENGLISH). */
    int enable_stemming;            /**< Enable stemming during indexing and search (default: 1). */
    int enable_phrase_match;        /**< Enable positional indexing for phrase queries (default: 1). */
    int use_blockmax_wand;          /**< Skip documents that cannot reach the results (default: 1); 0 scores every match. */
    size_t block_size;              /**< Kept for older callers and files; postings use blocks of 256 (default: 128). */
} GV_FTConfig;

typedef struct GV_FTIndex GV_FTIndex;

typedef struct {
    size_t doc_id;                  /**< Document ID. */
    float score;                    /**< BM25 relevance score. */
    size_t *match_positions;        /**< Array of term match positions in the document. */
    size_t match_count;             /**< Number of match positions. */
} GV_FTResult;

/**
 * @brief Initialize full-text configuration with defaults.
 *
 * Default values:
 * - language: GV_LANG_ENGLISH
 * - enable_stemming: 1
 * - enable_phrase_match: 1
 * - use_blockmax_wand: 1
 * - block_size: 128
 *
 * @param config Configuration to initialize.
 */
void ft_config_init(GV_FTConfig *config);

/**
 * @brief Create a full-text index.
 *
 * @param config Full-text configuration (NULL for defaults).
 * @return Full-text index instance, or NULL on error.
 */
GV_FTIndex *ft_create(const GV_FTConfig *config);

/**
 * @brief Destroy a full-text index and free all resources.
 *
 * @param idx Full-text index instance (safe to call with NULL).
 */
void ft_destroy(GV_FTIndex *idx);

/**
 * @brief Add a document to the full-text index.
 *
 * The text is tokenized, lowercased, stopword-filtered, and stemmed
 * according to the configured language. Positional information is stored
 * when phrase matching is enabled.
 *
 * @param idx Full-text index.
 * @param doc_id Document ID.
 * @param text Document text content.
 * @return 0 on success, -1 on error.
 */
int ft_add_document(GV_FTIndex *idx, size_t doc_id, const char *text);

/**
 * @brief Remove a document from the full-text index.
 *
 * @param idx Full-text index.
 * @param doc_id Document ID to remove.
 * @return 0 on success, -1 on error (not found).
 */
int ft_remove_document(GV_FTIndex *idx, size_t doc_id);

/**
 * @brief Search the index with a text query using BM25 scoring.
 *
 * Unless use_blockmax_wand is 0, documents that cannot reach the results are skipped; the results are the same.
 *
 * @param idx Full-text index.
 * @param query Query text (tokenized and stemmed like documents).
 * @param limit Maximum number of results to return.
 * @param results Output results array (must be pre-allocated with limit elements).
 * @return Number of results found (>= 0), or -1 on error.
 */
int ft_search(const GV_FTIndex *idx, const char *query, size_t limit,
                 GV_FTResult *results);

/**
 * @brief Search for an exact phrase in the index.
 *
 * Finds documents containing all phrase terms at consecutive positions.
 * Results are ranked by BM25 score. Requires enable_phrase_match in config.
 *
 * @param idx Full-text index.
 * @param phrase Phrase to search for.
 * @param limit Maximum number of results to return.
 * @param results Output results array (must be pre-allocated with limit elements).
 * @return Number of results found (>= 0), or -1 on error.
 */
int ft_search_phrase(const GV_FTIndex *idx, const char *phrase, size_t limit,
                        GV_FTResult *results);

/**
 * @brief ft_search() with a document filter, prefix matching and typo tolerance.
 * A prefix is compared with the indexed (stemmed) terms and also matches the stem of the word itself.
 * @param opts Options (NULL for defaults).
 * @return Number of results found (>= 0), or -1 on error.
 */
int ft_search_opts(const GV_FTIndex *idx, const char *query, size_t limit, const GV_TextSearchOptions *opts,
                   GV_FTResult *results);

/**
 * @brief ft_search_phrase() among the documents @p opts allows; its other fields are not used.
 * @return Number of results found (>= 0), or -1 on error.
 */
int ft_search_phrase_opts(const GV_FTIndex *idx, const char *phrase, size_t limit, const GV_TextSearchOptions *opts,
                          GV_FTResult *results);

/**
 * @brief Mark the words of @p text that match @p query, like bm25_highlight(), comparing stems when stemming is on.
 * @return New string to release with text_highlight_free(), or NULL on error.
 */
char *ft_highlight(const GV_FTIndex *idx, const char *query, const char *text, const GV_TextSearchOptions *search,
                   const GV_TextHighlightOptions *opts);

/**
 * @brief Stem a single word using the specified language rules.
 *
 * For English, applies the classic Porter stemming algorithm.
 * For other languages, applies simplified suffix stripping rules.
 *
 * @param word Input word to stem.
 * @param lang Language to use for stemming.
 * @param output Output buffer for the stemmed word.
 * @param output_size Size of the output buffer.
 * @return 0 on success, -1 on error (buffer too small or invalid input).
 */
int ft_stem(const char *word, GV_FTLanguage lang, char *output, size_t output_size);

/**
 * @brief Free match_positions arrays in search results.
 *
 * Frees the dynamically allocated match_positions arrays within each result.
 * Does not free the results array itself (caller-managed).
 *
 * @param results Results array to clean up.
 * @param count Number of results.
 */
void ft_free_results(GV_FTResult *results, size_t count);

/**
 * @brief Get the number of documents in the index.
 *
 * @param idx Full-text index.
 * @return Number of indexed documents.
 */
size_t ft_doc_count(const GV_FTIndex *idx);

/**
 * @brief Save the full-text index to a file.
 *
 * @param idx Full-text index.
 * @param path Output file path.
 * @return 0 on success, -1 on error.
 */
int ft_save(const GV_FTIndex *idx, const char *path);

/**
 * @brief Load a full-text index from a file.
 *
 * @param path Input file path.
 * @return Full-text index instance, or NULL on error.
 */
GV_FTIndex *ft_load(const char *path);

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_GV_FULLTEXT_H */
