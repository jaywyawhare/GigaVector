#ifndef GIGAVECTOR_GV_TEXT_INDEX_H
#define GIGAVECTOR_GV_TEXT_INDEX_H

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "core/id_bitmap.h"
#include "core/id_map.h"
#include "multimodal/bm25.h"
#include "multimodal/fulltext.h"
#include "multimodal/post_list.h"
#include "storage/page_file.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file text_index.h
 * @brief The inverted index behind bm25.h and fulltext.h. Internal.
 *
 * Documents are numbered by their public id while ids stay dense, and through a map once they do not.
 * Terms get increasing ids and keep them when their last document goes, so a term that comes back is reused.
 */

#define GV_TEXT_ABSENT UINT32_MAX   /**< Length of a document number that is not in use. */
#define GV_TEXT_NO_TERM UINT32_MAX
#define GV_TEXT_BLOCK_BYTES 32u     /**< Block record in a file: first, last, bounds, shape, position bytes, offset. */

typedef struct {
    const char *name;
    uint32_t id;
    GV_PostList pl;
} GV_TextTerm;

/** Snapshot sections still served from the file. */
typedef struct {
    GV_PageFile *pf;
    const uint8_t *terms, *slots, *blocks, *fwd_off, *fwd, *data;
    const char *names;
    uint64_t blocks_at, fwd_off_at, fwd_at, data_at;
    uint64_t names_len, n_blocks, fwd_len, data_len;
    uint32_t n_terms, n_docs;
    size_t mask;
} GV_TextBase;

/** Terms sorted by name, shared by the queries that expand prefixes and misspellings. */
typedef struct {
    int refs;
    uint32_t covered;           /**< Terms with a smaller id are listed; later ones are scanned. */
    size_t n;
    struct { const char *name; uint32_t id; } e[];
} GV_TextDict;

struct GV_BM25Index {
    GV_BM25Config config;
    GV_Tokenizer *tokenizer;
    int positions;              /**< Postings carry word positions. */
    int dense;                  /**< Public ids are row numbers: never map them, however few rows have text. */
    GV_TextBase base;

    GV_TextTerm **terms;        /**< By id; snapshot terms are NULL until first used. */
    uint32_t n_terms, cap_terms;
    GV_TermMap names;           /**< Terms that are not in the snapshot. */
    size_t live_terms, postings;

    uint32_t *len;              /**< Length by document number, or GV_TEXT_ABSENT. */
    uint64_t *ids;              /**< Public id by document number; NULL while they are the same. */
    uint8_t **fwd;              /**< Term ids by document number; NULL for documents of the snapshot. */
    uint32_t n_docs, cap_docs;  /**< cap_docs is 0 while len and ids belong to the snapshot. */
    GV_IdMap slots;
    uint32_t *spare;            /**< Free document numbers once ids are mapped. */
    size_t n_spare, cap_spare;
    size_t live_docs, total_len;

    double ref_avgdl;           /**< Average length the block bounds were computed for. */
    size_t since_tune;
    GV_TextDict *dict;
    pthread_mutex_t dict_mu;
    pthread_rwlock_t rwlock;
};

typedef struct {
    const char *text;
    size_t position;
} GV_TextWord;

/** One analyzed word; text and raw are offsets into GV_TextTokens.buf. */
typedef struct {
    size_t text;                /**< The word as indexed. */
    size_t raw;                 /**< The word before stemming. */
    size_t position;
    size_t start, end;          /**< Bytes of the source text it came from. */
} GV_TextToken;

typedef struct {
    char *buf;
    size_t len, cap;
    GV_TextToken *v;
    size_t n, cap_v;
} GV_TextTokens;

/** Analyzer of the index owner; appends the words of @p text to @p out, 0 or -1. */
typedef int (*GV_TextAnalyzeFn)(const void *owner, const char *text, GV_TextTokens *out);

typedef enum { GV_TEXT_EXACT, GV_TEXT_PREFIX, GV_TEXT_FUZZY } GV_TextMatch;

typedef struct {
    const char *text;
    const char *also;           /**< GV_TEXT_PREFIX: one more term that matches, or NULL. */
    GV_TextMatch match;
    int edits;                  /**< GV_TEXT_FUZZY: largest edit distance. */
} GV_TextClause;

typedef struct {
    const GV_IdBitmap *allow;   /**< Public ids that may be returned, or NULL. */
    size_t max_expansions;      /**< Terms one prefix or misspelling may stand for. */
    int exhaustive;             /**< Score every match instead of pruning. */
} GV_TextLimits;

/** What the owner of a file stores next to the index. */
typedef struct {
    const char *magic;          /**< 7 bytes. */
    uint32_t version;
    uint64_t user[3];
    const void *extra;
    size_t extra_len;
} GV_TextFileInfo;

GV_BM25Index *gv_text_create(const GV_BM25Config *config, int positions);

/** @brief Index @p doc_id as @p words, replacing an earlier copy; 0, or -1 with the document absent. */
int gv_text_put(GV_BM25Index *ix, size_t doc_id, const GV_TextWord *words, size_t n);

/** @brief Append a word to @p t, @p raw being its form before stemming; 0 or -1. */
int gv_text_tokens_add(GV_TextTokens *t, const char *word, const char *raw, size_t position, size_t start, size_t end);

void gv_text_tokens_free(GV_TextTokens *t);

/** @brief Index @p doc_id as the words of @p t; 0 or -1. */
int gv_text_put_tokens(GV_BM25Index *ix, size_t doc_id, const GV_TextTokens *t);

/**
 * @brief Clauses for the distinct words of @p t, which came from @p query, as a new array.
 * @return 0, or -1 when out of memory; the clauses point into @p t.
 */
int gv_text_clauses(const GV_TextTokens *t, const char *query, const GV_TextSearchOptions *opts, GV_TextClause **out,
                    size_t *n);

/** @brief Best @p k documents matching any clause, best first; count or -1. Takes the read lock. */
int gv_text_search(GV_BM25Index *ix, const GV_TextClause *clauses, size_t n, size_t k, const GV_TextLimits *limits,
                   GV_BM25Result *out);

/** @brief BM25 score of @p doc_id for the clauses, 0 when absent; 0 or -1. Takes the read lock. */
int gv_text_score(GV_BM25Index *ix, const GV_TextClause *clauses, size_t n, size_t doc_id, double *score);

/**
 * @brief Best @p k documents holding @p words at the same distances from each other; count or -1. Takes the read lock.
 * @param starts - when not NULL, receives per result a new array with the position of every occurrence
 */
int gv_text_phrase(GV_BM25Index *ix, const GV_TextWord *words, size_t n, size_t k, const GV_TextLimits *limits,
                   GV_BM25Result *out, size_t **starts, size_t *n_starts);

/** @brief 1 when the indexed form @p word matches @p c. */
int gv_text_clause_matches(const GV_TextClause *c, const char *word);

/** @brief Highlighted copy of @p text, or of its best passage; NULL on error. */
char *gv_text_highlight(const void *owner, GV_TextAnalyzeFn analyze, const char *query, const char *text,
                        const GV_TextSearchOptions *search, const GV_TextHighlightOptions *opts);

/** @brief Document number of @p doc_id, or GV_TEXT_ABSENT; caller holds a lock. */
uint32_t gv_text_doc(const GV_BM25Index *ix, size_t doc_id);

/** @brief Id of the term called @p name, or GV_TEXT_NO_TERM. */
uint32_t gv_text_term_id(const GV_BM25Index *ix, const char *name);

/** @brief Term @p id with its postings loaded; NULL when damaged or out of memory. */
GV_TextTerm *gv_text_term_by_id(const GV_BM25Index *ix, uint32_t id);

const char *gv_text_term_name(const GV_BM25Index *ix, uint32_t id);

/** @brief Documents holding term @p id, without loading its postings. */
size_t gv_text_term_df(const GV_BM25Index *ix, uint32_t id);

/** @brief Heap bytes held by @p ix; caller holds a lock. */
size_t gv_text_memory(const GV_BM25Index *ix);

double gv_text_avgdl(const GV_BM25Index *ix);

/** @brief Share tf / (tf + norm) of a posting at average length @p avgdl. */
float gv_text_impact(const GV_BM25Index *ix, uint32_t tf, uint32_t len, double avgdl);

/** @brief Find the term called @p name or add it; NULL when out of memory or damaged. Write lock held. */
GV_TextTerm *gv_text_term_make(GV_BM25Index *ix, const char *name);

/** @brief Reserve a number for the absent @p doc_id; GV_TEXT_ABSENT when out of memory. Write lock held. */
uint32_t gv_text_doc_make(GV_BM25Index *ix, uint64_t doc_id);

/**
 * @brief Move document d to @p map[d], which must keep the order of the documents, all below @p n_new.
 * @return 0, or -1 with the index no longer usable.
 */
int gv_text_renumber(GV_BM25Index *ix, const uint32_t *map, size_t n_map, uint32_t n_new);

/** @brief Loading older files: add the absent document @p doc_id without words; 0 or -1. */
int gv_text_load_doc(GV_BM25Index *ix, uint64_t doc_id, uint64_t len);

/** @brief Loading older files: add a posting of a document added before; 0, or -1 when it makes no sense. */
int gv_text_load_posting(GV_BM25Index *ix, GV_TextTerm *t, uint64_t doc_id, uint64_t tf, const uint8_t *pos, uint32_t pos_len);

/** @brief Loading older files: build the term lists of all documents from the postings; 0 or -1. */
int gv_text_build_forward(GV_BM25Index *ix);

/** @brief Term ids of document @p d: a varint count, then ascending ids as varint steps; NULL when damaged. */
const uint8_t *gv_text_forward(const GV_BM25Index *ix, uint32_t d, const uint8_t **end);

/** @brief Give @p k, whose data lies in a file, a copy in this machine's byte order (big-endian only); 0 or -1. */
int gv_text_block_native(GV_PostBlock *k);

/** @brief Write @p ix as a page file into the empty stream @p fp; caller holds the read lock. 0 or -1. */
int gv_text_write(const GV_BM25Index *ix, FILE *fp, const GV_TextFileInfo *info);

/** @brief Open a file written by gv_text_write(); @p info->extra points into the file and lives as long as the index. */
GV_BM25Index *gv_text_open(FILE *fp, const char *path, GV_TextFileInfo *info);

/** @brief The postings behind @p idx. */
GV_BM25Index *gv_ft_core(const GV_FTIndex *idx);

void gv_ft_config(const GV_FTIndex *idx, GV_FTConfig *out);

/** @brief Write @p idx with @p extra bytes of its owner into the empty stream @p fp; 0 or -1. */
int gv_ft_write(const GV_FTIndex *idx, FILE *fp, const void *extra, size_t extra_len);

/** @brief Open what gv_ft_write() wrote; *@p extra points into the file and lives as long as the index. NULL when damaged. */
GV_FTIndex *gv_ft_open(FILE *fp, const char *path, const void **extra, size_t *extra_len);

#ifdef __cplusplus
}
#endif

#endif
