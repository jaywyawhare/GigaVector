#ifndef GIGAVECTOR_GV_HNSW_H
#define GIGAVECTOR_GV_HNSW_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "search/distance.h"
#include "core/types.h"
#include "specialized/binary_quant.h"
#include "storage/soa_storage.h"
#include "storage/soa_watch.h"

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
    int sq8;               /**< Walk the graph on 8-bit codes and rerank exactly: 0 auto (dim >= 64; Euclidean, cosine, or dot product over rows of one length), 1 on, -1 off */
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
 */
void gv_hnsw_set_ef_construction(void *index, size_t ef);

/** @brief Set efSearch at runtime (candidate list size during query). */
void gv_hnsw_set_ef_search(void *index, size_t ef);

/** @brief Current efSearch (0 if index is NULL). */
size_t gv_hnsw_get_ef_search(const void *index);

/** @brief Current efConstruction (0 if index is NULL). */
size_t gv_hnsw_get_ef_construction(const void *index);

/**
 * @brief 0 when searches by @p metric miss the 8-bit codes that searches by the metric of @p index use.
 *
 * Euclidean, cosine and dot product rank rows of one length alike, so any of them fits an index built for another
 * as long as all rows have the same length.
 */
int gv_hnsw_fits_metric(const void *index, GV_DistanceType metric);

/** @brief Metric @p index was built for (EUCLIDEAN if index is NULL). */
GV_DistanceType gv_hnsw_metric(const void *index);

/** @brief Copy the effective index configuration into @p out. Returns 0 or -1. */
int gv_hnsw_get_config(const void *index, GV_HNSWConfig *out);

/**
 * @brief Build the graph over the rows already in the index's SoA storage on @p num_threads threads (0 = 1).
 *
 * The index must hold no nodes yet.
 * @return 0 on success, -1 on error.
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
 * @brief Link the given rows (all pending when @p vector_indices is NULL) on @p num_threads threads.
 * @return 0 on success, -1 when any link failed.
 */
int gv_hnsw_link_vectors(void *index, const size_t *vector_indices, size_t n, size_t num_threads);

/** @brief Number of nodes not yet fully linked (0 for a quiescent index). */
size_t gv_hnsw_unlinked_count(const void *index);

/**
 * @brief Claim and link the oldest pending node; shared access suffices and threads may call it concurrently.
 * @return 1 when a node was linked, 0 when none is left to claim, -1 when linking it failed (it stays pending).
 */
int gv_hnsw_link_next(void *index);

/** @brief Every node below this one is linked; 0 for NULL. */
size_t gv_hnsw_link_floor(const void *index);

/**
 * @brief Give each linked node of [@p from, @p to) that lost its last in-edge a new one; shared access suffices.
 *
 * Linking a node can prune another's only in-edge, so this runs once the nodes linked with it are done.
 */
void gv_hnsw_rescue_range(void *index, size_t from, size_t to);

/** @brief Start a run of gv_hnsw_insert_deferred calls whose codes are computed together at the end; exclusive access. */
void gv_hnsw_bulk_begin(void *index);

/** @brief End gv_hnsw_bulk_begin: compute the codes and tail sketches on several threads; exclusive access. */
void gv_hnsw_bulk_end(void *index);

/**
 * @brief Sketch the next few unlinked nodes so searches can skip far ones; returns at once when none wait
 * or another thread is doing it. Shared access is enough.
 */
void gv_hnsw_tail_extend(void *index);

/** @brief 1 when the tail sketches hold much memory and no node is pending any more. */
int gv_hnsw_tail_idle(const void *index);

/** @brief Free the tail sketches; exclusive access. */
void gv_hnsw_tail_release(void *index);

/** @brief 1 once enough nodes are linked for several threads to link at the same time. */
int gv_hnsw_seeded(const void *index);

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

/** @brief Write @p index as sections of @p w; 0 or -1. */
int gv_hnsw_save_sections(const void *index, GV_PfWriter *w);

/** What a snapshot of an index keeps from the moment it starts; the graph itself is read later. */
typedef struct {
    const void *index;
    size_t nodes;        /**< Nodes that existed; later ones are left out. */
    size_t entry_point;
    int codes;           /**< Nonzero when every node had an 8-bit code. */
    size_t sketches;     /**< Nonzero when walks went by sketches: the node count their centre was chosen at. */
    GV_SoANorms norms;   /**< What was known of the row lengths. */
    float norm2;
    uint32_t zero_rows;
} GV_HNSWSnapshot;

/** @brief Start a snapshot of @p index while writers are excluded; its storage must be watched from the same moment. 0 or -1. */
int gv_hnsw_snapshot_take(const void *index, GV_HNSWSnapshot *s);

/**
 * @brief Write the sections of @p s, entering @p gate for about a millisecond at a time.
 *
 * Vectors, metadata and codes are those of the moment @p s was taken. Links are read as they are now, without the
 * ones to newer nodes. Every node of @p s has to be linked first.
 * @param deleted One byte per row, 1 for rows deleted when @p s was taken.
 * @param on_meta See soa_watch_write_sections().
 * @return 0 or -1.
 */
int gv_hnsw_snapshot_write(const GV_HNSWSnapshot *s, const GV_SoAWatch *watch, const uint8_t *deleted,
                           const GV_ReadGate *gate, GV_PfWriter *w,
                           int (*on_meta)(void *ctx, size_t row, const uint8_t *p, size_t len), void *ctx);

/** @brief Map an index written by gv_hnsw_save_sections() into the empty storage @p soa; 0 or -1. */
int gv_hnsw_load_sections(void **index_ptr, GV_PageFile *pf, size_t dimension, GV_SoAStorage *soa);

/** @brief 1 when measuring @p allowed rows answers sooner than any filtered walk for @p k results. */
int gv_hnsw_scan_wins(const void *index, size_t k, uint64_t allowed);

#ifdef __cplusplus
}
#endif

#endif

