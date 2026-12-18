#ifndef GIGAVECTOR_GV_HNSW_H
#define GIGAVECTOR_GV_HNSW_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "search/distance.h"
#include "core/types.h"
#include "specialized/binary_quant.h"
#include "storage/soa_storage.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GV_HNSW_MAX_M 128
#define GV_HNSW_MAX_LEVEL 64

typedef struct {
    size_t M;              /**< Number of connections per node (default: 16, max GV_HNSW_MAX_M) */
    size_t efConstruction; /**< Candidate list size during construction (default: 200) */
    size_t efSearch;       /**< Candidate list size during search (default: 50) */
    size_t maxLevel;       /**< Maximum level in hierarchy (0 = derived from M to cover INT32_MAX nodes) */
    int use_binary_quant;  /**< Enable binary quantization for fast candidate selection (default: 0) */
    size_t quant_rerank;   /**< Number of candidates to rerank with exact distance (0 = disable, default: 0) */
    int use_acorn;         /**< Filtered search also expands through filtered-out neighbours (default: 0) */
    size_t acorn_hops;     /**< ACORN ef multiplier is acorn_hops + 1 (1-2; default: 1) */
    GV_DistanceType distance_type; /**< Distance metric for construction (default: EUCLIDEAN) */
    int sq8;               /**< Walk the graph on 8-bit codes and rerank exactly: 0 auto (Euclidean, dim >= 64), 1 on, -1 off */
} GV_HNSWConfig;

/**
 * @brief Create a new HNSW index.
 *
 * @param dimension Vector dimensionality.
 * @param config Configuration parameters; NULL for defaults.
 * @param soa_storage Optional SoA storage to use; if NULL, creates a new one.
 * @return Allocated HNSW index, or NULL on error.
 */
void *gv_hnsw_create(size_t dimension, const GV_HNSWConfig *config, GV_SoAStorage *soa_storage);

/**
 * @brief Insert a vector into the HNSW index.
 *
 * @param index HNSW index instance; must be non-NULL.
 * @param vector Vector to insert; ownership transferred to index.
 * @return 0 on success, -1 on error.
 */
int gv_hnsw_insert(void *index, GV_Vector *vector);

/**
 * @brief Pre-allocate capacity for n additional vectors.
 *
 * Call before bulk insert to avoid per-vector realloc overhead.
 *
 * @param index HNSW index instance; must be non-NULL.
 * @param n Number of additional vectors to reserve space for.
 * @return 0 on success, -1 on error.
 */
int gv_hnsw_reserve(void *index, size_t n);

/**
 * @brief Set efConstruction at runtime (candidate list size during insert).
 * Lower = faster build, lower recall; higher = slower build, higher recall.
 * A common pattern is a low value for bulk load, raised before serving queries.
 */
void gv_hnsw_set_ef_construction(void *index, size_t ef);

/** @brief Set efSearch at runtime (candidate list size during query). */
void gv_hnsw_set_ef_search(void *index, size_t ef);

/** @brief Current efSearch (0 if index is NULL). */
size_t gv_hnsw_get_ef_search(const void *index);

/** @brief Current efConstruction (0 if index is NULL). */
size_t gv_hnsw_get_ef_construction(const void *index);

/** @brief Copy the effective index configuration into @p out. Returns 0 or -1. */
int gv_hnsw_get_config(const void *index, GV_HNSWConfig *out);

/**
 * @brief Build the HNSW graph over already-added vectors using @p num_threads
 *        worker threads (0/1 = serial). Uses a batched "parallel search + serial
 *        link" strategy: candidate neighbours are found concurrently against the
 *        frozen graph (thread-local scratch, read-only), then links are applied
 *        serially - so the result is race-free and identical in structure to a
 *        serial build within rounding. Intended for bulk construction: add all
 *        vectors, then call this. Returns 0 on success, -1 on error.
 */
int gv_hnsw_build_parallel(void *index, size_t num_threads);

/**
 * @brief Insert a raw vector (no GV_Vector allocation) into the HNSW index.
 *
 * Faster than gv_hnsw_insert for bulk loading. Data is copied into SoA storage.
 *
 * @param index HNSW index instance; must be non-NULL.
 * @param data Raw float data array.
 * @param dimension Vector dimension; must match index dimension.
 * @return 0 on success, -1 on error.
 */
int gv_hnsw_insert_raw(void *index, const float *data, size_t dimension);

/**
 * @brief Store @p vector and allocate its node unlinked; requires exclusive access.
 * @param out_vector_index receives the storage row (may be NULL)
 * @return 0 on success, -1 on error.
 */
int gv_hnsw_insert_deferred(void *index, GV_Vector *vector, size_t *out_vector_index);

/**
 * @brief Link the pending node of storage row @p vector_index; shared access suffices.
 * @return 0 on success or when already linked, -1 if linking failed.
 */
int gv_hnsw_link_vector(void *index, size_t vector_index);

/** @brief Link every pending node; shared access suffices. Returns 0 or -1. */
int gv_hnsw_link_pending(void *index);

/**
 * @brief Link the given storage rows (every pending node when @p vector_indices is NULL)
 *        on up to @p num_threads threads (0 = one per CPU); shared access suffices.
 * @return 0 on success, -1 when any link failed (the node stays pending for retry).
 */
int gv_hnsw_link_vectors(void *index, const size_t *vector_indices, size_t n, size_t num_threads);

/** @brief Number of nodes not yet fully linked (0 for a quiescent index). */
size_t gv_hnsw_unlinked_count(const void *index);

/**
 * @brief Link up to @p budget pending nodes, oldest first, on up to @p num_threads threads (0 = one per CPU).
 *
 * Shared access suffices. Searches stay exact for pending rows meanwhile: they are
 * scanned directly until linked.
 * @return Number of nodes attempted (0 once nothing is pending).
 */
size_t gv_hnsw_link_some(void *index, size_t budget, size_t num_threads);

/**
 * @brief Search for k nearest neighbors in HNSW.
 *
 * @param index HNSW index instance; must be non-NULL.
 * @param query Query vector.
 * @param k Number of neighbors to find.
 * @param results Output array of at least k elements.
 * @param distance_type Distance metric to use.
 * @param filter_key Optional metadata filter key; NULL to disable.
 * @param filter_value Optional metadata filter value; NULL if key is NULL.
 * @return Number of neighbors found (0 to k), or -1 on error.
 */
int gv_hnsw_search(void *index, const GV_Vector *query, size_t k,
                   GV_SearchResult *results, GV_DistanceType distance_type,
                   const char *filter_key, const char *filter_value);

/**
 * @brief Range search: find all vectors within a distance threshold.
 *
 * @param index HNSW index instance; must be non-NULL.
 * @param query Query vector.
 * @param radius Maximum distance threshold (inclusive).
 * @param results Output array to store results; must be pre-allocated.
 * @param max_results Maximum number of results to return (capacity of results array).
 * @param distance_type Distance metric to use.
 * @param filter_key Optional metadata filter key; NULL to disable.
 * @param filter_value Optional metadata filter value; NULL if key is NULL.
 * @return Number of vectors found within radius (0 to max_results), or -1 on error.
 */
int gv_hnsw_range_search(void *index, const GV_Vector *query, float radius,
                         GV_SearchResult *results, size_t max_results,
                         GV_DistanceType distance_type,
                   const char *filter_key, const char *filter_value);

/**
 * @brief Destroy HNSW index and free all resources.
 *
 * @param index HNSW index instance; safe to call with NULL.
 */
void gv_hnsw_destroy(void *index);

/**
 * @brief Get the number of vectors in the HNSW index.
 *
 * @param index HNSW index instance; must be non-NULL.
 * @return Number of vectors, or 0 if index is NULL.
 */
size_t gv_hnsw_count(const void *index);

/**
 * @brief Delete a vector from the HNSW index by its node index.
 *
 * @param index HNSW index instance; must be non-NULL.
 * @param node_index Index of the node to delete (0-based insertion order).
 * @return 0 on success, -1 on invalid arguments or node not found.
 */
int gv_hnsw_delete(void *index, size_t node_index);

/**
 * @brief Delete a vector from the HNSW index by its SoA storage vector index.
 *
 * @param index HNSW index instance; must be non-NULL.
 * @param vector_index SoA storage vector index.
 * @return 0 on success, -1 on invalid arguments or vector not found.
 */
int gv_hnsw_delete_by_vector_index(void *index, size_t vector_index);

/**
 * @brief Update a vector in the HNSW index by its node index.
 *
 * @param index HNSW index instance; must be non-NULL.
 * @param node_index Index of the node to update (0-based insertion order).
 * @param new_data New vector data array.
 * @param dimension Vector dimension; must match index dimension.
 * @return 0 on success, -1 on invalid arguments or node not found.
 */
int gv_hnsw_update(void *index, size_t node_index, const float *new_data, size_t dimension);

/**
 * @brief Update the vector stored at database row @p vector_index.
 *
 * @param index HNSW index.
 * @param vector_index Database row index of the vector.
 * @param new_data New vector data.
 * @param dimension Vector dimension.
 * @return 0 on success, -1 if the row has no live node or on error.
 */
int gv_hnsw_update_by_vector_index(void *index, size_t vector_index, const float *new_data, size_t dimension);

/**
 * @brief Save HNSW index to file.
 *
 * @param index HNSW index instance; must be non-NULL.
 * @param out File stream opened for writing.
 * @param version File format version.
 * @return 0 on success, -1 on error.
 */
int gv_hnsw_save(const void *index, FILE *out, uint32_t version);

/**
 * @brief Load HNSW index from file.
 *
 * @param index_ptr Pointer to HNSW index pointer (will be allocated).
 * @param in File stream opened for reading.
 * @param dimension Vector dimensionality.
 * @param version File format version.
 * @param soa_storage Optional SoA storage to populate; if NULL, creates a new one.
 * @return 0 on success, -1 on error.
 */
int gv_hnsw_load(void **index_ptr, FILE *in, size_t dimension, uint32_t version,
                 GV_SoAStorage *soa_storage);

#ifdef __cplusplus
}
#endif

#endif

