#ifndef GIGAVECTOR_GV_BM25_H
#define GIGAVECTOR_GV_BM25_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "core/id_bitmap.h"
#include "multimodal/tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file bm25.h
 * @brief BM25 full-text search index.
 *
 * Implements the Okapi BM25 ranking function for text retrieval.
 */

typedef struct {
    double k1;                      /**< Term frequency saturation (default: 1.2). */
    double b;                       /**< Length normalization (default: 0.75). */
    GV_TokenizerConfig tokenizer;   /**< Tokenizer configuration. */
} GV_BM25Config;

typedef struct {
    size_t doc_id;                  /**< Document ID (vector index). */
    double score;                   /**< BM25 score. */
} GV_BM25Result;

typedef struct {
    size_t total_documents;         /**< Total number of documents. */
    size_t total_terms;             /**< Total unique terms in index. */
    size_t total_postings;          /**< Total term-document pairs. */
    double avg_document_length;     /**< Average document length. */
    size_t memory_bytes;            /**< Estimated memory usage. */
} GV_BM25Stats;

typedef struct GV_BM25Index GV_BM25Index;

typedef enum {
    GV_TEXT_PREFIX_OFF = 0,         /**< Words match whole terms only. */
    GV_TEXT_PREFIX_LAST = 1,        /**< The last word also matches the terms it begins, for search as you type. */
    GV_TEXT_PREFIX_STAR = 2         /**< Words directly followed by a star match the terms they begin. */
} GV_TextPrefixMode;

#define GV_TEXT_FUZZY_AUTO (-1)     /**< No edits below 3 characters, one up to 5, two above. */

/** How the words of a query match, shared by bm25.h, fulltext.h and hybrid search. */
typedef struct {
    const GV_IdBitmap *allow;       /**< Only these document ids are scored and returned; NULL for all (default). */
    GV_TextPrefixMode prefix;       /**< Default: GV_TEXT_PREFIX_OFF. */
    int fuzzy;                      /**< Edits (insert, delete, replace, swap neighbours) a word may be off by: 0 (default), 1, 2 or GV_TEXT_FUZZY_AUTO. */
    size_t max_expansions;          /**< Terms one prefix or misspelled word may stand for (default: 64); the most frequent win. */
} GV_TextSearchOptions;

/** Layout of a highlighted text. */
typedef struct {
    const char *pre_tag;            /**< Put before a matching word (default: "<em>"). */
    const char *post_tag;           /**< Put after a matching word (default: "</em>"). */
    size_t max_length;              /**< Bytes of source text in the returned passage, 0 for all of it (default: 160). */
    int escape_html;                /**< Escape &, <, >, " and ' of the source text (default: 0). */
} GV_TextHighlightOptions;

/** @brief Fill @p opts with the defaults. */
void text_search_options_init(GV_TextSearchOptions *opts);

/** @brief Fill @p opts with the defaults. */
void text_highlight_options_init(GV_TextHighlightOptions *opts);

/** @brief Free a string returned by bm25_highlight() or ft_highlight(); safe on NULL. */
void text_highlight_free(char *s);

/**
 * @brief Initialize BM25 configuration with defaults.
 *
 * Default values:
 * - k1: 1.2 (term frequency saturation)
 * - b: 0.75 (length normalization)
 * - tokenizer: simple tokenizer with lowercase
 *
 * @param config Configuration to initialize.
 */
void bm25_config_init(GV_BM25Config *config);

/**
 * @brief Create a BM25 index.
 *
 * @param config BM25 configuration (NULL for defaults).
 * @return BM25 index instance, or NULL on error.
 */
GV_BM25Index *bm25_create(const GV_BM25Config *config);

/**
 * @brief Destroy a BM25 index.
 *
 * @param index BM25 index instance (safe to call with NULL).
 */
void bm25_destroy(GV_BM25Index *index);

/**
 * @brief Add a document to the index.
 *
 * @param index BM25 index.
 * @param doc_id Document ID (typically the vector index).
 * @param text Document text.
 * @return 0 on success, -1 on error.
 */
int bm25_add_document(GV_BM25Index *index, size_t doc_id, const char *text);

/**
 * @brief Add a document with pre-tokenized terms.
 *
 * @param index BM25 index.
 * @param doc_id Document ID.
 * @param terms Array of terms.
 * @param term_count Number of terms.
 * @return 0 on success, -1 on error.
 */
int bm25_add_document_terms(GV_BM25Index *index, size_t doc_id,
                                const char **terms, size_t term_count);

/**
 * @brief Remove a document from the index.
 *
 * @param index BM25 index.
 * @param doc_id Document ID to remove.
 * @return 0 on success, -1 on error (not found).
 */
int bm25_remove_document(GV_BM25Index *index, size_t doc_id);

/**
 * @brief Update a document in the index.
 *
 * Equivalent to remove + add.
 *
 * @param index BM25 index.
 * @param doc_id Document ID.
 * @param text New document text.
 * @return 0 on success, -1 on error.
 */
int bm25_update_document(GV_BM25Index *index, size_t doc_id, const char *text);

/**
 * @brief Search the index with a text query.
 *
 * @param index BM25 index.
 * @param query Query text.
 * @param k Maximum results to return.
 * @param results Output results array (must be pre-allocated with k elements).
 * @return Number of results found, or -1 on error.
 */
int bm25_search(GV_BM25Index *index, const char *query, size_t k,
                   GV_BM25Result *results);

/**
 * @brief bm25_search() with a document filter, prefix matching and typo tolerance.
 * A word that stands for several terms scores each of them with the rarity of the most frequent one, and
 * misspelled terms less the more edits they need.
 * @param opts Options (NULL for defaults).
 * @return Number of results found, or -1 on error.
 */
int bm25_search_opts(GV_BM25Index *index, const char *query, size_t k, const GV_TextSearchOptions *opts,
                     GV_BM25Result *results);

/**
 * @brief Mark the words of @p text that match @p query.
 * With a maximum length the passage with the most distinct query words is returned; without any match, the beginning
 * of the text. Passages never cut a word or a UTF-8 character.
 * @param search How words match, as in bm25_search_opts() (NULL for defaults; the filter is not used).
 * @param opts Layout (NULL for defaults).
 * @return New string to release with text_highlight_free(), or NULL on error.
 */
char *bm25_highlight(const GV_BM25Index *index, const char *query, const char *text,
                     const GV_TextSearchOptions *search, const GV_TextHighlightOptions *opts);

/**
 * @brief Search with pre-tokenized query terms.
 *
 * @param index BM25 index.
 * @param terms Query terms.
 * @param term_count Number of terms.
 * @param k Maximum results.
 * @param results Output results array.
 * @return Number of results found, or -1 on error.
 */
int bm25_search_terms(GV_BM25Index *index, const char **terms, size_t term_count,
                          size_t k, GV_BM25Result *results);

/**
 * @brief Get BM25 score for a specific document and query.
 *
 * @param index BM25 index.
 * @param doc_id Document ID.
 * @param query Query text.
 * @param score Output score.
 * @return 0 on success, -1 on error.
 */
int bm25_score_document(GV_BM25Index *index, size_t doc_id, const char *query,
                            double *score);

/**
 * @brief Get index statistics.
 *
 * @param index BM25 index.
 * @param stats Output statistics.
 * @return 0 on success, -1 on error.
 */
int bm25_get_stats(const GV_BM25Index *index, GV_BM25Stats *stats);

/**
 * @brief Get document frequency for a term.
 *
 * @param index BM25 index.
 * @param term Term to look up.
 * @return Document frequency, or 0 if term not found.
 */
size_t bm25_get_doc_freq(const GV_BM25Index *index, const char *term);

/**
 * @brief Check if a document exists in the index.
 *
 * @param index BM25 index.
 * @param doc_id Document ID.
 * @return 1 if exists, 0 if not.
 */
int bm25_has_document(const GV_BM25Index *index, size_t doc_id);

/**
 * @brief Save index to file.
 *
 * @param index BM25 index.
 * @param filepath Output file path.
 * @return 0 on success, -1 on error.
 */
int bm25_save(const GV_BM25Index *index, const char *filepath);

/**
 * @brief Load index from file.
 *
 * @param filepath Input file path.
 * @return BM25 index, or NULL on error.
 */
GV_BM25Index *bm25_load(const char *filepath);

/** @brief BM25 inverse document frequency of a term found in @p doc_freq of @p n documents. */
static inline double gv_bm25_idf(double n, size_t doc_freq) {
    double df = (double)doc_freq;
    return log((n - df + 0.5) / (df + 0.5) + 1.0);
}

/** @brief BM25 contribution of one posting given the term's precomputed @p idf. */
static inline double gv_bm25_term_score(double idf, size_t term_freq, size_t doc_length,
                                        double k1, double b, double avgdl) {
    double tf = (double)term_freq;
    double dl = (double)doc_length;
    return idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / avgdl))));
}

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_GV_BM25_H */
