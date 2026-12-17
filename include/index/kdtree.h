#ifndef GIGAVECTOR_GV_KDTREE_H
#define GIGAVECTOR_GV_KDTREE_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "search/distance.h"
#include "core/types.h"
#include "storage/soa_storage.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Insert a vector into the K-D tree using SoA storage.
 *
 * @param root Pointer to the root node pointer; will be updated on first insert.
 * @param storage SoA storage containing vectors; must be non-NULL.
 * @param vector_index Index of the vector in SoA storage to insert.
 * @param depth Current recursion depth; pass 0 for the initial call.
 * @return 0 on success, -1 on invalid arguments or allocation failure.
 */
int kdtree_insert(GV_KDNode **root, GV_SoAStorage *storage, size_t vector_index, size_t depth);

/**
 * @brief Serialize a K-D tree by persisting its SoA storage (ids, tombstones, vectors, metadata).
 *
 * Writes a format marker byte (2), a magic and soa_storage_save(); the tree itself is rebuilt
 * on load, so row ids survive a save/load round trip.
 *
 * @param node Root of the tree (unused beyond argument checking; the storage is authoritative).
 * @param storage SoA storage containing vectors; must be non-NULL.
 * @param out Open FILE stream in binary mode.
 * @param version Database file format version.
 * @return 0 on success, -1 on invalid arguments or write failure.
 */
int kdtree_save_recursive(const GV_KDNode *node, const GV_SoAStorage *storage, FILE *out, uint32_t version);

/**
 * @brief Load a K-D tree written by kdtree_save_recursive().
 *
 * The current format loads the storage and builds a balanced tree over its live rows. The
 * legacy pre-order node format (first byte 0 or 1) is still accepted; it did not persist row
 * ids, so its rows are appended to @p storage in tree order.
 *
 * @param root Pointer to receive the root pointer; must be non-NULL.
 * @param storage Empty SoA storage to load the rows into; must be non-NULL.
 * @param in Open FILE stream positioned at the start of the tree payload.
 * @param dimension Expected vector dimensionality.
 * @param version Database file format version; legacy metadata is read when version >= 2.
 * @return 0 on success, -1 on invalid arguments or read/allocation failure.
 */
int kdtree_load_recursive(GV_KDNode **root, GV_SoAStorage *storage, FILE *in, size_t dimension, uint32_t version);

/**
 * @brief Recursively destroy a K-D tree and all its nodes.
 *
 * Frees all nodes. Vectors are stored in SoA storage and not freed here.
 * Safe to call with NULL.
 *
 * @param node Root of the subtree to destroy; may be NULL.
 */
void kdtree_destroy_recursive(GV_KDNode *node);

/**
 * @brief Find k nearest neighbors in the K-D tree.
 *
 * @param root Root of the K-D tree to search; may be NULL.
 * @param storage SoA storage containing vectors; must be non-NULL.
 * @param query Query vector to find neighbors for.
 * @param k Number of nearest neighbors to find.
 * @param results Output array of at least @p k elements.
 * @param distance_type Distance metric to use.
 * @return Number of neighbors found (0 to k), or -1 on error.
 */
int kdtree_knn_search(const GV_KDNode *root, const GV_SoAStorage *storage, const GV_Vector *query, size_t k,
                          GV_SearchResult *results, GV_DistanceType distance_type);

/**
 * @brief Find k nearest neighbors with metadata filtering.
 *
 * @param root Root of the K-D tree to search; may be NULL.
 * @param storage SoA storage containing vectors; must be non-NULL.
 * @param query Query vector to find neighbors for.
 * @param k Number of nearest neighbors to find.
 * @param results Output array of at least @p k elements.
 * @param distance_type Distance metric to use.
 * @param filter_key Metadata key to filter by; NULL to disable filtering.
 * @param filter_value Metadata value to match; NULL if filter_key is NULL.
 * @return Number of neighbors found (0 to k), or -1 on error.
 */
int kdtree_knn_search_filtered(const GV_KDNode *root, const GV_SoAStorage *storage, const GV_Vector *query, size_t k,
                                   GV_SearchResult *results, GV_DistanceType distance_type,
                                   const char *filter_key, const char *filter_value);

/**
 * @brief Range search: find all vectors within a distance threshold.
 *
 * @param root Root of the K-D tree to search; may be NULL.
 * @param storage SoA storage containing vectors; must be non-NULL.
 * @param query Query vector to find neighbors for.
 * @param radius Maximum distance threshold (inclusive).
 * @param results Output array to store results; must be pre-allocated.
 * @param max_results Maximum number of results to return (capacity of results array).
 * @param distance_type Distance metric to use.
 * @return Number of vectors found within radius (0 to max_results), or -1 on error.
 */
int kdtree_range_search(const GV_KDNode *root, const GV_SoAStorage *storage, const GV_Vector *query, float radius,
                            GV_SearchResult *results, size_t max_results, GV_DistanceType distance_type);

/**
 * @brief Range search with metadata filtering.
 *
 * @param root Root of the K-D tree to search; may be NULL.
 * @param storage SoA storage containing vectors; must be non-NULL.
 * @param query Query vector to find neighbors for.
 * @param radius Maximum distance threshold (inclusive).
 * @param results Output array to store results; must be pre-allocated.
 * @param max_results Maximum number of results to return (capacity of results array).
 * @param distance_type Distance metric to use.
 * @param filter_key Metadata key to filter by; NULL to disable filtering.
 * @param filter_value Metadata value to match; NULL if filter_key is NULL.
 * @return Number of vectors found within radius (0 to max_results), or -1 on error.
 */
int kdtree_range_search_filtered(const GV_KDNode *root, const GV_SoAStorage *storage, const GV_Vector *query, float radius,
                                     GV_SearchResult *results, size_t max_results,
                                     GV_DistanceType distance_type,
                                     const char *filter_key, const char *filter_value);

/**
 * @brief Delete a vector from the K-D tree by its index in SoA storage.
 *
 * @param root Pointer to the root node pointer; will be updated if root is deleted.
 * @param storage SoA storage containing vectors; must be non-NULL.
 * @param vector_index Index of the vector to delete in SoA storage.
 * @return 0 on success, -1 on invalid arguments or vector not found.
 */
int kdtree_delete(GV_KDNode **root, GV_SoAStorage *storage, size_t vector_index);

/**
 * @brief Update a vector in the K-D tree by its index in SoA storage.
 *
 * Unlinks the row's node (without tombstoning the row), overwrites the vector and relinks the
 * node at its new position. On failure the tree and the row are left unchanged.
 *
 * @param root Pointer to the root node pointer; will be updated if needed.
 * @param storage SoA storage containing vectors; must be non-NULL.
 * @param vector_index Index of the vector to update in SoA storage.
 * @param new_data New vector data to store.
 * @return 0 on success, -1 on invalid arguments, a deleted row or allocation failure.
 */
int kdtree_update(GV_KDNode **root, GV_SoAStorage *storage, size_t vector_index, const float *new_data);

#ifdef __cplusplus
}
#endif

#endif

