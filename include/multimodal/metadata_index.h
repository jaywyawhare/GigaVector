#ifndef GIGAVECTOR_GV_METADATA_INDEX_H
#define GIGAVECTOR_GV_METADATA_INDEX_H

#include <stddef.h>

#include "core/id_bitmap.h"
#include "storage/page_file.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GV_MetadataIndex GV_MetadataIndex;

/** @brief An indexed value with its number parsed once at insert time (gv_strtod_c rules). */
typedef struct {
    const char *value;
    double num;
    int has_num;
    int full_num;
} GV_MetadataIndexValue;

/**
 * @brief Create a new metadata inverted index.
 *
 * @return Allocated index or NULL on failure.
 */
GV_MetadataIndex *metadata_index_create(void);

/**
 * @brief Destroy a metadata inverted index and free all resources.
 *
 * @param index Index to destroy; safe to call with NULL.
 */
void metadata_index_destroy(GV_MetadataIndex *index);

/**
 * @brief Add a vector index to the inverted index for a given key-value pair.
 *
 * @param index Metadata index; must be non-NULL.
 * @param key Metadata key; must be non-NULL.
 * @param value Metadata value; must be non-NULL.
 * @param vector_index Vector index to add.
 * @return 0 on success, -1 on error.
 */
int metadata_index_add(GV_MetadataIndex *index, const char *key, const char *value, size_t vector_index);

/**
 * @brief Remove a vector index from the inverted index for a given key-value pair.
 *
 * @param index Metadata index; must be non-NULL.
 * @param key Metadata key; must be non-NULL.
 * @param value Metadata value; must be non-NULL.
 * @param vector_index Vector index to remove.
 * @return 0 on success, -1 on error.
 */
int metadata_index_remove(GV_MetadataIndex *index, const char *key, const char *value, size_t vector_index);

/**
 * @brief Query the inverted index to get all vector indices matching a key-value pair.
 *
 * @param index Metadata index; must be non-NULL.
 * @param key Metadata key; must be non-NULL.
 * @param value Metadata value; must be non-NULL.
 * @param out_indices Output array to store vector indices; must be pre-allocated.
 * @param max_indices Maximum number of indices to return.
 * @return Number of indices found and written to out_indices, or -1 on error.
 */
int metadata_index_query(const GV_MetadataIndex *index, const char *key, const char *value,
                            size_t *out_indices, size_t max_indices);

/**
 * @brief Vector indices of a key=value pair as a borrowed bitmap, valid until that entry changes; NULL when not indexed.
 */
const GV_IdBitmap *metadata_index_query_bitmap(const GV_MetadataIndex *index,
                                               const char *key, const char *value);

/**
 * @brief Get the count of vector indices matching a key-value pair.
 *
 * @param index Metadata index; must be non-NULL.
 * @param key Metadata key; must be non-NULL.
 * @param value Metadata value; must be non-NULL.
 * @return Number of matching vector indices, or -1 on error.
 */
size_t metadata_index_count(const GV_MetadataIndex *index, const char *key, const char *value);

/**
 * @brief Remove all entries for a given vector index by scanning every entry.
 *
 * @param index Metadata index; must be non-NULL.
 * @param vector_index Vector index to remove all entries for.
 * @return 0 on success, -1 on error.
 */
int metadata_index_remove_vector(GV_MetadataIndex *index, size_t vector_index);

/**
 * @brief Update metadata for a vector (remove old entries, add new ones).
 *
 * @param index Metadata index; must be non-NULL.
 * @param vector_index Vector index to update.
 * @param old_metadata Old metadata (to remove).
 * @param new_metadata New metadata (to add), NULL to remove a deleted row.
 * @return 0 on success, -1 on error.
 */
int metadata_index_update(GV_MetadataIndex *index, size_t vector_index,
                             const void *old_metadata, const void *new_metadata);

/**
 * @brief Copy all entries of one vector to a vector of another index, including those not in its metadata.
 *
 * @param from_index Source metadata index; must be non-NULL.
 * @param from_vector_index Source vector index.
 * @param to_index Destination metadata index; must be non-NULL.
 * @param to_vector_index Destination vector index.
 * @return 0 on success, -1 on error.
 */
int metadata_index_copy_vector(const GV_MetadataIndex *from_index, size_t from_vector_index,
                               GV_MetadataIndex *to_index, size_t to_vector_index);

/**
 * @brief Visit every indexed value of @p key with its borrowed posting bitmap.
 * @param fn Callback; returns non-zero to stop early.
 * @return 0 on success, -1 on invalid arguments.
 */
int metadata_index_foreach_key(const GV_MetadataIndex *index, const char *key,
                               int (*fn)(const char *value, const GV_IdBitmap *ids, void *ctx),
                               void *ctx);

/**
 * @brief Visit every indexed value of @p key with its cached parsed number and borrowed posting.
 * @param fn Callback; returns non-zero to stop early.
 * @return 0 on success, -1 on invalid arguments.
 */
int metadata_index_foreach_key_parsed(const GV_MetadataIndex *index, const char *key,
                                      int (*fn)(const GV_MetadataIndexValue *value,
                                                const GV_IdBitmap *ids, void *ctx),
                                      void *ctx);

/**
 * @brief Add to @p out the ids whose value of @p key parses to a number in [@p lo, @p hi], through an
 *        order of the rows by number that is built on the first call for the key and kept up to date afterwards.
 * @param open Bit 0 excludes @p lo, bit 1 excludes @p hi, bit 2 skips values with text after the number.
 * @return 0, or -1 on OOM or invalid arguments.
 */
int metadata_index_range(const GV_MetadataIndex *index, const char *key, double lo, double hi, int open,
                         GV_IdBits *out);

/** @brief Number of values that take as long to visit as metadata_index_range() takes for the same interval. */
size_t metadata_index_range_values(const GV_MetadataIndex *index, const char *key, double lo, double hi, int open);

/**
 * @brief Add to @p out at least @p k ids, each a member of @p in unless that is NULL, that hold the greatest or least
 *        numbers of @p key, and every id that ties with the last of them.
 * @param budget Values to read at most.
 * @param rows Set to the number of ids that have @p key.
 * @return 1 when done, 0 when there are fewer than @p k, a value is no number or the budget is used up, -1 on OOM.
 */
int metadata_index_extreme(const GV_MetadataIndex *index, const char *key, int greatest, size_t k, const GV_IdBitmap *in,
                           size_t budget, GV_IdBits *out, size_t *rows);

/** @brief Number of distinct values of @p key that parse to NaN, which no range holds. */
size_t metadata_index_nan_values(const GV_MetadataIndex *index, const char *key);

/** @brief Rows that have @p key, valid until the index changes; NULL on OOM or when a row was seen with two values of it. */
const GV_IdBits *metadata_index_present(const GV_MetadataIndex *index, const char *key);

/** @brief Number of values that take as long to visit as metadata_index_present() takes for @p key. */
size_t metadata_index_present_values(const GV_MetadataIndex *index, const char *key);

/** @brief Number of distinct values of @p key. */
size_t metadata_index_key_values(const GV_MetadataIndex *index, const char *key);

/** @brief Number of distinct key=value entries currently indexed. */
size_t metadata_index_entry_count(const GV_MetadataIndex *index);

/** @brief Write @p index as sections @p first_id .. @p first_id + 3 of @p w; 0 or -1. */
int metadata_index_write(const GV_MetadataIndex *index, GV_PfWriter *w, uint32_t first_id);

/** @brief Open an index written by metadata_index_write() in place; entries are built on first use. NULL when invalid. */
GV_MetadataIndex *metadata_index_map(GV_PageFile *pf, uint32_t first_id);

#ifdef __cplusplus
}
#endif

#endif


