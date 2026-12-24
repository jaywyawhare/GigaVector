#ifndef GIGAVECTOR_GV_DISKANN_H
#define GIGAVECTOR_GV_DISKANN_H
#include <stddef.h>
#include <stdio.h>
#include <stdint.h>
#include "search/distance.h"
#include "core/id_bitmap.h"

struct GV_DiskPageCache;

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    GV_DistanceType metric;
    size_t max_degree;
    float alpha;
    size_t build_beam_width;
    size_t search_beam_width;
    size_t pq_dim;            /**< PQ sub-quantizers for in-memory nav (0 = auto: dim/2, max 128) */
    const char *data_path;
    size_t cache_size_mb;
    size_t sector_size;
    int graph_on_disk;
    int disable_slot_reuse;
    int force_in_memory;
} GV_DiskANNConfig;

typedef struct GV_DiskANNIndex GV_DiskANNIndex;

typedef struct {
    size_t index;
    float distance;
} GV_DiskANNResult;

typedef struct {
    size_t total_vectors;
    size_t graph_edges;
    size_t deleted_vectors;
    size_t free_slots;
    size_t cache_hits;
    size_t cache_misses;
    size_t disk_reads;
    double avg_search_latency_us;
    size_t memory_usage_bytes;
    size_t disk_usage_bytes;
} GV_DiskANNStats;

/**
 * @brief Initialize a configuration structure with default values.
 *
 * @param config Configuration to apply/output.
 */
void diskann_config_init(GV_DiskANNConfig *config);
GV_DiskANNIndex *diskann_create(size_t dimension, const GV_DiskANNConfig *config);
/**
 * @brief Destroy an instance and free associated resources.
 *
 * @param index Index instance.
 */
void diskann_destroy(GV_DiskANNIndex *index);

/**
 * @brief Build the graph over @p count row-major vectors on one thread.
 *
 * @param index Index instance.
 * @param data Input data buffer.
 * @param count Number of items.
 * @param dimension Vector dimensionality.
 * @return 0 on success, -1 on error.
 */
int diskann_build(GV_DiskANNIndex *index, const float *data, size_t count, size_t dimension);
/**
 * @brief Build the graph using multiple threads.
 *
 * Every vector is linked once, in random order; nodes linked at the same time do not see each other.
 *
 * @param index Index instance.
 * @param data Input data buffer (count * dimension floats).
 * @param count Number of vectors.
 * @param dimension Vector dimensionality.
 * @param num_threads Worker thread count (0 or 1 = serial).
 * @return 0 on success, -1 on error.
 */
int diskann_build_parallel(GV_DiskANNIndex *index, const float *data, size_t count,
                           size_t dimension, size_t num_threads);
/**
 * @brief Insert one vector.
 *
 * @param index Index instance.
 * @param data Input data buffer.
 * @param dimension Vector dimensionality.
 * @return 0 on success, -1 on error.
 */
int diskann_insert(GV_DiskANNIndex *index, const float *data, size_t dimension);
int diskann_search(const GV_DiskANNIndex *index, const float *query, size_t dimension,
                       size_t k, GV_DiskANNResult *results);
/**
 * @brief Search with a per-query beam width (recall/latency override).
 *
 * @param index Index instance.
 * @param query Query vector.
 * @param dimension Vector dimensionality.
 * @param k Number of neighbours requested.
 * @param results Output array of at least k results.
 * @param beam_width Beam width for this query (0 = configured default).
 * @return Number of results written, or -1 on error.
 */
int diskann_search_ex(const GV_DiskANNIndex *index, const float *query, size_t dimension,
                      size_t k, GV_DiskANNResult *results, size_t beam_width);
/**
 * @brief Pre-filtered search: only ids in @p allowed are returned.
 *
 * The graph walk still traverses non-matching nodes for connectivity but
 * collects only allowed ids, so it keeps searching until k matches are found.
 *
 * @param index Index instance.
 * @param query Query vector.
 * @param dimension Vector dimensionality.
 * @param k Number of neighbours requested.
 * @param results Output array of at least k results.
 * @param allowed Bitmap of permitted ids (NULL = no filter).
 * @param beam_width Beam width for this query (0 = configured default).
 * @return Number of results written, or -1 on error.
 */
int diskann_search_filtered(const GV_DiskANNIndex *index, const float *query, size_t dimension,
                            size_t k, GV_DiskANNResult *results,
                            const GV_IdBitmap *allowed, size_t beam_width);
/**
 * @brief Search honouring a caller-supplied metric for the exact rerank.
 *
 * The general entry point behind diskann_search/_ex/_filtered: graph navigation
 * uses the index's PQ/L2 approximation while the final rerank scores candidates
 * under @p metric, so the top-k ordering matches the requested distance.
 *
 * @param index Index instance.
 * @param query Query vector.
 * @param dimension Vector dimensionality.
 * @param k Number of neighbours requested.
 * @param results Output array of at least k results.
 * @param allowed Bitmap of permitted ids (NULL = no filter).
 * @param beam_width Beam width for this query (0 = configured default).
 * @param metric Distance metric for the exact rerank.
 * @return Number of results written, or -1 on error.
 */
int diskann_search_metric(const GV_DiskANNIndex *index, const float *query, size_t dimension,
                          size_t k, GV_DiskANNResult *results, const GV_IdBitmap *allowed,
                          size_t beam_width, GV_DistanceType metric);
/**
 * @brief Radius search: all neighbours within @p radius of the query.
 *
 * @param index Index instance.
 * @param query Query vector.
 * @param dimension Vector dimensionality.
 * @param radius Inclusive distance threshold under @p metric.
 * @param results Output array of at least max_results entries.
 * @param max_results Capacity of @p results.
 * @param metric Distance metric for the radius comparison.
 * @return Number of results written (distance-sorted), or -1 on error.
 */
int diskann_range_search(const GV_DiskANNIndex *index, const float *query, size_t dimension,
                         float radius, GV_DiskANNResult *results, size_t max_results,
                         GV_DistanceType metric);
/**
 * @brief Replace a live node's vector in place, keeping its id stable.
 *
 * Rewrites the stored vector and PQ code, then re-links the node's graph edges
 * (RAM graph). Out-of-core graphs keep their existing edges (search still
 * re-ranks exactly), updating only the vector and PQ code.
 *
 * @param index Index instance.
 * @param id Positional id to update.
 * @param data New vector data.
 * @param dimension Vector dimensionality.
 * @return 0 on success, -1 on error.
 */
int diskann_update(GV_DiskANNIndex *index, size_t id, const float *data, size_t dimension);
/**
 * @brief Delete an item.
 *
 * @param index Index instance.
 * @param vector_index Index value.
 * @return 0 on success, -1 on error.
 */
int diskann_delete(GV_DiskANNIndex *index, size_t vector_index);
/**
 * @brief Retrieve statistics.
 *
 * @param index Index instance.
 * @param stats Output statistics structure.
 * @return 0 on success, -1 on error.
 */
int diskann_get_stats(const GV_DiskANNIndex *index, GV_DiskANNStats *stats);
/**
 * @brief Save state to a file, replacing the index file atomically.
 *
 * @param index Index instance.
 * @param filepath Filesystem path.
 * @return 0 on success, -1 on error.
 */
int diskann_save(const GV_DiskANNIndex *index, const char *filepath);

/** @brief Write what diskann_save() stores, without syncing the vector file, to @p out; 0 or -1. */
int diskann_write(const GV_DiskANNIndex *index, FILE *out);

/** @brief Rewrite the stored vector of node @p id; -1 also when the dimension or its delete flag differs. */
int diskann_restore_vector(GV_DiskANNIndex *index, size_t id, const float *data, size_t dimension, int deleted);

/** @brief 1 when the index navigates by trained codes, as every built one with enough rows does. */
int diskann_is_quantized(const GV_DiskANNIndex *index);

/** @brief Load an index saved by diskann_save; rejects out-of-range neighbour ids, medoid or PQ shape. */
GV_DiskANNIndex *diskann_load(const char *filepath, const GV_DiskANNConfig *config);

/** Attach a shared LRU byte cache (not owned by the index). */
void diskann_attach_page_cache(GV_DiskANNIndex *index, struct GV_DiskPageCache *cache);

/**
 * @brief Return the number of stored items.
 *
 * @param index Index instance.
 * @return Count value.
 */
size_t diskann_count(const GV_DiskANNIndex *index);

/**
 * @brief Repair the graph around tombstoned nodes (FreshDiskANN consolidation).
 *
 * @param index Index instance.
 * @return 0 on success, -1 on error.
 */
int diskann_consolidate(GV_DiskANNIndex *index);

#ifdef __cplusplus
}
#endif
#endif
