#ifndef GIGAVECTOR_GV_IVFDISK_H
#define GIGAVECTOR_GV_IVFDISK_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "storage/page_file.h"
#include "core/id_bitmap.h"
#include "core/types.h"
#include "index/rabitq_code.h"
#include "search/distance.h"

struct GV_PostingCatalog;

#ifdef __cplusplus
extern "C" {
#endif

#define GV_IVFDISK_SAVE_MAGIC 0x49464644u

typedef struct {
    size_t nlist;            /**< Heads (0 = chosen from the training set). */
    size_t nprobe;           /**< Heads probed per query (0 = grows with nlist). */
    size_t train_iters;
    size_t cache_size_mb;
    size_t sector_size;
    size_t max_list_bytes;   /**< Maintenance splits a posting list beyond this size (0 = never). */
    size_t head_wal_checkpoint_bytes; /**< Head WAL size before checkpoint (default 10MB). */
    size_t head_checkpoint_interval_sec; /**< Max head WAL age before checkpoint (default 300s). */
    float head_ratio;        /**< Target RAM fraction for centroids (advisory). */
    float border_ratio;      /**< Replicate to 2nd head when d2/d1 <= border_ratio (0=off). */
    int use_hnsw_head;       /**< Use HNSW over centroids when nlist is large. */
    int use_sq8;             /**< Store full vectors as SQ8; reranking then uses the dequantized values. */
    const char *data_dir;
} GV_IVFDiskConfig;

typedef struct {
    size_t total_count;
    size_t segment_count;
    size_t cache_hits;
    size_t cache_misses;
    size_t cached_bytes;
    size_t cache_capacity_bytes;
    size_t splits;
    size_t merges;
    size_t defrags;
    size_t reassigns;
} GV_IVFDiskStats;

typedef struct GV_IVFDiskIndex GV_IVFDiskIndex;

void ivfdisk_config_init(GV_IVFDiskConfig *config);

GV_IVFDiskIndex *ivfdisk_create(size_t dimension, const GV_IVFDiskConfig *config);
void ivfdisk_destroy(GV_IVFDiskIndex *index);

int ivfdisk_train(GV_IVFDiskIndex *index, const float *data, size_t count);
int ivfdisk_is_trained(const GV_IVFDiskIndex *index);

int ivfdisk_insert(GV_IVFDiskIndex *index, const float *data, size_t dimension, size_t vector_id);
int ivfdisk_insert_to_head(GV_IVFDiskIndex *index, uint64_t head_id, const float *data,
                           size_t dimension, size_t vector_id);

/** Insert using border replication / list-size routing; writes assigned head ids. */
int ivfdisk_insert_routed(GV_IVFDiskIndex *index, const float *data, size_t dimension,
                          size_t vector_id, uint64_t *out_heads, size_t *out_head_count,
                          size_t out_head_cap);

/**
 * @brief Insert @p count row-major vectors with ids @p vector_ids, one posting segment per head.
 * @return 0 on success, -1 on error.
 */
int ivfdisk_insert_batch(GV_IVFDiskIndex *index, const float *data, size_t count,
                         size_t dimension, const size_t *vector_ids);

/**
 * @brief ivfdisk_insert_batch that also reports each vector's heads.
 * @param out_heads - count*2 slots or NULL
 * @param out_nheads - count slots or NULL (0 = not indexed)
 */
int ivfdisk_insert_batch_routed(GV_IVFDiskIndex *index, const float *data, size_t count,
                                size_t dimension, const size_t *vector_ids, uint64_t *out_heads,
                                uint8_t *out_nheads);

uint64_t ivfdisk_nearest_head(const GV_IVFDiskIndex *index, const float *data);

int ivfdisk_delete(GV_IVFDiskIndex *index, size_t vector_id, const float *data);
/** @brief Delete @p count distinct live vectors in one posting commit; 0, or -1 with nothing deleted. */
int ivfdisk_delete_batch(GV_IVFDiskIndex *index, const size_t *vector_ids, size_t count);
int ivfdisk_update(GV_IVFDiskIndex *index, size_t vector_id, const float *new_data, size_t dimension);

/** Rebuild vector_id -> head location map by scanning on-disk posting lists. */
int ivfdisk_rebuild_vector_map(GV_IVFDiskIndex *index);

int ivfdisk_search(GV_IVFDiskIndex *index, const float *query, size_t k,
                   GV_SearchResult *results, GV_DistanceType distance_type);

/**
 * @brief ivfdisk_search over the ids of @p allow only, probing further heads until enough of them were seen.
 * @param allow - NULL means every id
 */
int ivfdisk_search_filtered(GV_IVFDiskIndex *index, const float *query, size_t k, GV_SearchResult *results,
                            GV_DistanceType distance_type, const GV_IdBitmap *allow);

/** @brief The @p max_results nearest rows within @p radius, over the ids of @p allow when given; count or -1. */
int ivfdisk_range_search(GV_IVFDiskIndex *index, const float *query, float radius, GV_SearchResult *results,
                         size_t max_results, GV_DistanceType distance_type, const GV_IdBitmap *allow);

void ivfdisk_set_nprobe(GV_IVFDiskIndex *index, size_t nprobe);
size_t ivfdisk_get_nprobe(const GV_IVFDiskIndex *index);

/** @brief 1 when the postings hold a live copy of @p vector_id. */
int ivfdisk_contains(const GV_IVFDiskIndex *index, size_t vector_id);
/** @brief One past the largest vector id the postings may hold. */
size_t ivfdisk_id_limit(const GV_IVFDiskIndex *index);

size_t ivfdisk_count(const GV_IVFDiskIndex *index);
size_t ivfdisk_head_live_count(const GV_IVFDiskIndex *index, uint64_t head_id);
void ivfdisk_get_stats(const GV_IVFDiskIndex *index, GV_IVFDiskStats *out);

int ivfdisk_save(const GV_IVFDiskIndex *index, FILE *out, uint32_t version);
int ivfdisk_load(GV_IVFDiskIndex **index_ptr, FILE *in, size_t dimension,
                 const char *data_dir, uint32_t version);

/** @brief Write the state ivfdisk_load() reads as section @p id of a page file; 0 or -1. */
int ivfdisk_save_section(const GV_IVFDiskIndex *index, GV_PfWriter *w, uint32_t id);

/** @brief Restore the training of a new index from the head checkpoint in its data directory; 0, or -1 without one. */
int ivfdisk_recover_training(GV_IVFDiskIndex *index);

/** Maintenance helpers (Phase 3). */
size_t ivfdisk_nlist(const GV_IVFDiskIndex *index);
struct GV_PostingCatalog *ivfdisk_catalog(GV_IVFDiskIndex *index);
const GV_IVFDiskConfig *ivfdisk_get_config(const GV_IVFDiskIndex *index);

int ivfdisk_add_centroid(GV_IVFDiskIndex *index, const float *centroid, uint64_t *out_head_id);
int ivfdisk_set_centroid(GV_IVFDiskIndex *index, uint64_t head_id, const float *centroid);
/** @brief A head's centroid; valid until heads are added. */
const float *ivfdisk_centroid(const GV_IVFDiskIndex *index, uint64_t head_id);
float ivfdisk_centroid_dist_sq(const GV_IVFDiskIndex *index, const float *vec, uint64_t head_id);
int ivfdisk_rebuild_head_graph(GV_IVFDiskIndex *index);

int ivfdisk_head_checkpoint(GV_IVFDiskIndex *index);
/** Checkpoint when head WAL exceeds size or age thresholds (mirrors main WAL policy). */
int ivfdisk_head_checkpoint_if_needed(GV_IVFDiskIndex *index);
int ivfdisk_head_wal_replay(GV_IVFDiskIndex *index);

/** Current vectors of a set of heads, head after head. */
typedef struct {
    size_t count;
    float *rows;
    uint64_t *ids;
    uint32_t *versions;
    size_t *start;      /**< First row of each head; one more entry than there are heads. */
} GV_IVFDiskRows;

/** @brief Codec the posting codes are made with. */
const GV_RbqCodec *ivfdisk_codec(const GV_IVFDiskIndex *index);
/** @brief Read the current vectors of @p n distinct heads; release with ivfdisk_maint_rows_free. */
int ivfdisk_maint_load(GV_IVFDiskIndex *index, const uint64_t *heads, size_t n, GV_IVFDiskRows *out);
void ivfdisk_maint_rows_free(GV_IVFDiskRows *rows);
/** @brief Record that the live copy of @p vector_id held by @p from_head now lives in @p to_head. */
void ivfdisk_maint_move_loc(GV_IVFDiskIndex *index, size_t vector_id, uint64_t from_head,
                            uint64_t to_head);
/** @brief Re-home, in one commit, every row whose nearest head does not hold it. */
int ivfdisk_maint_reassign(GV_IVFDiskIndex *index, const GV_IVFDiskRows *rows, size_t *out_moved);
void ivfdisk_maint_inc_split(GV_IVFDiskIndex *index);
void ivfdisk_maint_inc_merge(GV_IVFDiskIndex *index);
void ivfdisk_maint_inc_defrag(GV_IVFDiskIndex *index);
size_t ivfdisk_dimension(const GV_IVFDiskIndex *index);
const char *ivfdisk_data_dir_path(const GV_IVFDiskIndex *index);

#ifdef __cplusplus
}
#endif

#endif
