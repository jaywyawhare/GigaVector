#ifndef GIGAVECTOR_GV_SPARSE_INDEX_H
#define GIGAVECTOR_GV_SPARSE_INDEX_H

#include <stddef.h>

#include "core/types.h"
#include "storage/sparse_vector.h"
#include "search/distance.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GV_SparseIndex GV_SparseIndex;

/**
 * @brief Create a sparse inverted index.
 *
 * @param dimension Vector dimensionality.
 * @return Allocated index or NULL on error.
 */
GV_SparseIndex *sparse_index_create(size_t dimension);

/** @brief Enable (default) or disable BM25 weighting of GV_DISTANCE_DOT_PRODUCT scores. */
void sparse_index_set_bm25(GV_SparseIndex *index, int enabled);

/**
 * @brief Destroy a sparse index and all stored vectors.
 *
 * @param index Index to destroy; safe to call with NULL.
 */
void sparse_index_destroy(GV_SparseIndex *index);

/**
 * @brief Add a sparse vector to the index.
 *
 * Ownership of @p vector is transferred to the index on success.
 *
 * @param index Sparse index; must be non-NULL.
 * @param vector Sparse vector to add; must be non-NULL.
 * @return 0 on success, -1 on error.
 */
int sparse_index_add(GV_SparseIndex *index, GV_SparseVector *vector);

/** @brief Slots ever assigned (deleted slots included); the next add lands at this index. */
size_t sparse_index_slot_count(const GV_SparseIndex *index);

/** @brief Metadata list of a live slot (owned by the index), or NULL if deleted or out of range. */
GV_Metadata *sparse_index_get_metadata(const GV_SparseIndex *index, size_t vector_index);

/**
 * @brief Search top-k for a sparse query.
 *
 * GV_DISTANCE_DOT_PRODUCT returns the negated BM25 score when BM25 is enabled (the default,
 * see sparse_index_set_bm25) and the negated raw dot product otherwise. GV_DISTANCE_COSINE
 * always returns 1 - cosine similarity of the raw values. Each result's sparse_vector is an
 * owned deep copy (entries and metadata) the caller frees with sparse_vector_destroy.
 *
 * @param index Sparse index; must be non-NULL.
 * @param query Sparse query vector; must be non-NULL.
 * @param k Number of results to return.
 * @param results Output array of at least @p k elements.
 * @param distance_type GV_DISTANCE_DOT_PRODUCT or GV_DISTANCE_COSINE.
 * @return Number of results (0..k) or -1 on error.
 */
int sparse_index_search(const GV_SparseIndex *index, const GV_SparseVector *query,
                           size_t k, GV_SearchResult *results, GV_DistanceType distance_type);

/**
 * @brief Save a sparse index to a binary stream.
 *
 * The format is compatible with the main GVDB snapshot: only the sparse
 * index payload is written here; the caller is responsible for writing
 * the outer GVDB header and index type tag.
 *
 * @param index Sparse index to serialize; must be non-NULL.
 * @param out Output FILE* opened for writing in binary mode.
 * @param version File format version (reserved for future use).
 * @return 0 on success, -1 on I/O or allocation failure.
 */
int sparse_index_save(const GV_SparseIndex *index, FILE *out, uint32_t version);

/**
 * @brief Load a sparse index from a binary stream.
 *
 * Expects exactly @p count vectors serialized in the same format as
 * produced by sparse_index_save(). The created index owns all
 * loaded vectors.
 *
 * @param index_out Output pointer for the created index; must be non-NULL.
 * @param in Input FILE* opened for reading in binary mode.
 * @param dimension Vector dimensionality.
 * @param count Number of sparse vectors to read.
 * @param version File format version (reserved for future use).
 * @return 0 on success, -1 on invalid arguments or parse error.
 */
int sparse_index_load(GV_SparseIndex **index_out, FILE *in,
                         size_t dimension, size_t count, uint32_t version);

/**
 * @brief Delete a vector from the sparse index by its index.
 *
 * @param index Sparse index instance; must be non-NULL.
 * @param vector_index Index of the vector to delete (0-based insertion order).
 * @return 0 on success, -1 on invalid arguments or vector not found.
 */
int sparse_index_delete(GV_SparseIndex *index, size_t vector_index);

/**
 * @brief Update a sparse vector in the index by its index.
 *
 * Ownership of the new vector is transferred to the index.
 * The old vector is destroyed.
 *
 * @param index Sparse index instance; must be non-NULL.
 * @param vector_index Index of the vector to update (0-based insertion order).
 * @param new_vector New sparse vector to replace the old one; ownership transferred.
 * @return 0 on success, -1 on invalid arguments or vector not found.
 */
int sparse_index_update(GV_SparseIndex *index, size_t vector_index, GV_SparseVector *new_vector);

/* Set/overwrite a single metadata key/value pair on a stored sparse vector in
 * place (updates GV_SparseVector::metadata). Returns 0 on success, -1 on error
 * (bad args, out-of-range or deleted vector). */
int sparse_index_set_metadata(GV_SparseIndex *index, size_t vector_index,
                              const char *key, const char *value);

#ifdef __cplusplus
}
#endif

#endif



