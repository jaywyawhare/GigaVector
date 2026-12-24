#ifndef GIGAVECTOR_GV_DB_TEXT_H
#define GIGAVECTOR_GV_DB_TEXT_H

#include <stddef.h>
#include <stdint.h>

#include "multimodal/fulltext.h"
#include "search/filter.h"
#include "storage/database.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file db_text.h
 * @brief A full-text index that belongs to a database and follows its rows.
 *
 * It covers one metadata field. Inserts, metadata updates, deletes and compaction keep it current, and result ids
 * are the row numbers of vector search. The setting and the index live in "<database>.text", written with every
 * snapshot; when that file does not belong to the snapshot next to it (a crash in between, an older copy) or is
 * damaged, the index is built again from the rows. Works for index types that keep their rows: KDTREE, HNSW, FLAT,
 * LSH, RABITQ, IVFDISK and DISKANN.
 */

#define GV_DB_TEXT_FIELD_MAX 4096u  /**< Longest indexed field name, with its terminator. */

/**
 * @brief Index metadata field @p field of all present and future rows.
 * Existing rows are indexed before the call returns, holding off other callers; waits for a running compaction or
 * snapshot first. Replaces an earlier text index.
 * @param config Full-text configuration (NULL for defaults).
 * @return 0, or -1 when the index type is not supported, out of memory, or the setting could not be stored.
 */
int db_text_enable(GV_Database *db, const char *field, const GV_FTConfig *config);

/** @brief Drop the text index and its file; 0, or -1 when there is none or the file could not be removed. */
int db_text_disable(GV_Database *db);

/** @brief Copy the name of the indexed field to @p out (NULL to only ask); its length, or -1 without a text index or when it does not fit. */
int db_text_field(const GV_Database *db, char *out, size_t out_size);

/**
 * @brief Best rows for a text query by BM25 score, best first, ties by lower row.
 * @param opts Matching options and an optional row filter (NULL for defaults).
 * @param filter_expr Metadata filter as in db_search_with_filter_expr() (NULL for none); applied before scoring.
 * @param results Array of @p k entries; match_positions is NULL.
 * @return Number of results, or -1 on error or without a text index.
 */
int db_text_search(const GV_Database *db, const char *query, size_t k, const GV_TextSearchOptions *opts,
                   const char *filter_expr, GV_FTResult *results);

/** @brief Best rows that contain @p phrase, as db_text_search(); release the positions with ft_free_results(). */
int db_text_search_phrase(const GV_Database *db, const char *phrase, size_t k, const GV_TextSearchOptions *opts,
                          const char *filter_expr, GV_FTResult *results);

/** @brief ft_highlight() over the indexed field of row @p id; NULL on error or when the row has no text. */
char *db_text_highlight(const GV_Database *db, size_t id, const char *query, const GV_TextSearchOptions *search,
                        const GV_TextHighlightOptions *opts);

/** @brief Internal: rows @p slot changed in the fields @p keys (NULL: deleted or unknown); write lock held. */
void gv_db_text_touch(GV_Database *db, size_t slot, const char *const *keys, size_t n);

/** @brief Internal: give the new rows @p side holds for a compaction of @p db a text index of their own; 0 or -1. */
int gv_db_text_fork(GV_Database *side, GV_Database *db);

/** @brief Internal: trade the text indexes of @p db and @p side when a compaction swaps their rows; write lock held. */
void gv_db_text_swap(GV_Database *db, GV_Database *side);

/** The text index of a snapshot while it is written; maint_mutex keeps the settings as they are meanwhile. */
typedef struct {
    struct GV_DbText *text;     /**< NULL when the database has no text index. */
    size_t next;                /**< First row not taken yet. */
    char copy[1100];            /**< File a copied index is served from, or empty. */
} GV_DbTextSnapshot;

/** @brief Internal: start @p s with the settings of @p db and no rows; read lock held. 0 or -1. */
int gv_db_text_snapshot_begin(GV_DbTextSnapshot *s, const GV_Database *db);

/** @brief Internal: take one metadata pair of @p row, rows ascending; the first value of the field counts. */
void gv_db_text_snapshot_add(GV_DbTextSnapshot *s, size_t row, const char *key, const char *value);

/** @brief Internal: take the index of @p db as it is, through a file next to @p path; read lock held. */
void gv_db_text_snapshot_copy(GV_DbTextSnapshot *s, const GV_Database *db, const char *path);

/** @brief Internal: write the text file of the snapshot just published at @p path, or remove a leftover one; 0 or -1. */
int gv_db_text_snapshot_write(const GV_DbTextSnapshot *s, const char *path);

/** @brief Internal: free @p s. */
void gv_db_text_snapshot_free(GV_DbTextSnapshot *s);

/** @brief Internal: load the text index of the snapshot at @p path, before the WAL is replayed. */
void gv_db_text_open(GV_Database *db, const char *path);

/** @brief Internal: free the text index in memory. */
void gv_db_text_close(GV_Database *db);

/** @brief Internal: text search with the read lock held; *@p stale is set when the index must be rebuilt first. */
int gv_db_text_search_locked(const GV_Database *db, const char *query, size_t k, const GV_TextSearchOptions *opts,
                             int phrase, GV_FTResult *out, int *stale);

/** @brief Internal: rebuild a stale text index; 0 or -1. Takes the write lock. */
int gv_db_text_heal(const GV_Database *db);

/**
 * @brief Internal: rows that match @p filter and are in @p allow (either may be NULL); read lock held.
 * @param own - set to the bitmap to free, or NULL when *@p out is @p allow itself
 */
int gv_db_filter_rows_locked(const GV_Database *db, const GV_Filter *filter, const GV_IdBitmap *allow,
                             GV_IdBitmap **own, const GV_IdBitmap **out);

#ifdef __cplusplus
}
#endif

#endif
