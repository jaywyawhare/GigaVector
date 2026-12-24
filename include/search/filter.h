#ifndef GIGAVECTOR_GV_FILTER_H
#define GIGAVECTOR_GV_FILTER_H

#include <stddef.h>
#include <stdint.h>

#include "core/types.h"
#include "core/id_bitmap.h"
#include "storage/soa_storage.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GV_Filter GV_Filter;

/**
 * @brief Parse a filter expression into an executable filter object.
 *
 * The expression language supports:
 * - Logical operators: AND, OR, NOT (case-insensitive).
 * - Parentheses for grouping: ( and ).
 * - Comparison operators: ==, !=, >, >=, <, <=.
 * - String matching: CONTAINS, PREFIX.
 *
 * Examples:
 * - category == \"A\" AND score >= 0.5
 * - (country == \"US\" OR country == \"CA\") AND NOT status == \"deleted\"
 * - tag CONTAINS \"news\"
 * - prefix PREFIX \"user:\"
 *
 * @param expr Null-terminated filter expression string; must be non-NULL.
 * @return Pointer to compiled filter on success, or NULL on parse/allocation error.
 */
GV_Filter *filter_parse(const char *expr);

/**
 * @brief Evaluate a compiled filter expression against a vector's metadata.
 *
 * Numeric comparisons attempt to parse metadata values as double-precision
 * numbers; if parsing fails, numeric comparisons evaluate to false. String
 * comparisons operate on the raw metadata value.
 *
 * @param filter Compiled filter expression; must be non-NULL.
 * @param vector Vector whose metadata will be evaluated; must be non-NULL.
 * @return 1 if the vector matches the filter, 0 if it does not match, or -1 on error.
 */
int filter_eval(const GV_Filter *filter, const GV_Vector *vector);

/** @brief filter_eval over a bare metadata list. */
int filter_eval_metadata(const GV_Filter *filter, const GV_Metadata *metadata);

struct GV_MetadataIndex;

/**
 * @brief Resolve a compiled filter to a candidate id bitmap through a metadata index.
 * @param exact Set to 1 when the bitmap is exact, 0 when it still needs filter_eval.
 * @return Caller-owned bitmap, or NULL when the index cannot bound the filter.
 */
GV_IdBitmap *filter_build_bitmap(const GV_Filter *filter, const struct GV_MetadataIndex *index,
                                 int *exact);

/** @brief filter_build_bitmap() that may read the metadata of a few @p rows instead of a long part of the index; caller holds the db lock. */
GV_IdBitmap *gv_filter_build_bitmap_rows(const GV_Filter *filter, const struct GV_MetadataIndex *index,
                                         const GV_SoAStorage *rows, int *exact);

/** Index values that take as long to read as one row takes to evaluate. */
#define GV_FILTER_VALUES_PER_ROW 8u

/** @brief Number of index values that building a bitmap for @p filter reads, SIZE_MAX when the index cannot bound it. */
size_t gv_filter_index_values(const GV_Filter *filter, const struct GV_MetadataIndex *index);

/** @brief Return 1 and the key/value (owned by the filter) when the filter is a lone `key == "string"`. */
int filter_single_equality(const GV_Filter *filter, const char **key, const char **value);

/** One comparison of a compiled filter, for indexes that resolve filters value by value. */
typedef struct GV_FilterNode GV_FilterLeaf;

/** How the rows of a leaf follow from the rows whose value satisfies gv_filter_leaf_match(). */
typedef enum {
    GV_FILTER_LEAF_MATCH = 0,       /**< Exactly those rows. */
    GV_FILTER_LEAF_NOT_EQUAL,       /**< Rows with a value, less those rows. */
    GV_FILTER_LEAF_NOT_EQUAL_NUM,   /**< Rows with a value that starts with a number, less those rows. */
    GV_FILTER_LEAF_PRESENT,         /**< Rows with a value, less those rows. */
    GV_FILTER_LEAF_ABSENT           /**< Rows without a value, plus those rows. */
} GV_FilterLeafKind;

/** Closed bounds of a sorted block of values: numbers in [lo, hi], or strings from first to last cut to @c cut bytes. */
typedef struct {
    int numeric;
    double lo;
    double hi;
    const char *first;
    const char *last;
    size_t cut;
} GV_FilterSpan;

/** @brief Receives a leaf; fills @p rows (NULL while only visiting) with its row bits. Nonzero aborts. */
typedef int (*GV_FilterLeafFn)(void *ctx, const GV_FilterLeaf *leaf, uint64_t *rows);

/** @brief Call @p fn once per comparison; 0, or -1 when it aborted. */
int gv_filter_visit(const GV_Filter *filter, GV_FilterLeafFn fn, void *ctx);

/** @brief Evaluate over row bitmaps of @p nwords words supplied by @p fn; bits past the last row are garbage. 0 or -1. */
int gv_filter_rows(const GV_Filter *filter, size_t nwords, GV_FilterLeafFn fn, void *ctx, uint64_t *out);

const char *gv_filter_leaf_key(const GV_FilterLeaf *leaf);
GV_FilterLeafKind gv_filter_leaf_kind(const GV_FilterLeaf *leaf);

/** @brief 1 when @p value belongs to the leaf's value set, see GV_FilterLeafKind. */
int gv_filter_leaf_match(const GV_FilterLeaf *leaf, const char *value);

/** @brief Whether values inside @p span can satisfy gv_filter_leaf_match(): 0 none, 1 some, 2 all. */
int gv_filter_leaf_span(const GV_FilterLeaf *leaf, const GV_FilterSpan *span);

/**
 * @brief Destroy a compiled filter expression and free all associated memory.
 *
 * Safe to call with NULL.
 *
 * @param filter Filter handle to destroy; may be NULL.
 */
void filter_destroy(GV_Filter *filter);

#ifdef __cplusplus
}
#endif

#endif


