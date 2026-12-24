#ifndef GIGAVECTOR_GV_POSTING_LIST_H
#define GIGAVECTOR_GV_POSTING_LIST_H

#include <stddef.h>
#include <stdint.h>

#include "storage/disk_layout.h"
#include "core/id_bitmap.h"
#include "index/rabitq_code.h"

struct GV_DiskPageCache;

#ifdef __cplusplus
extern "C" {
#endif

#define GV_POSTING_CATALOG_FILENAME  "posting_catalog.bin"
#define GV_POSTING_SEGMENTS_SUBDIR   "segments"

#define GV_POSTING_FLAG_DELETED      0x01u
#define GV_POSTING_BLOCK_MAX         4096u  /**< Entries in one coded segment at most. */

typedef enum {
    GV_POSTING_PAYLOAD_FLOAT = 0,
    GV_POSTING_PAYLOAD_SQ8     = 1,
    GV_POSTING_PAYLOAD_PQ      = 2
} GV_PostingPayloadType;

typedef struct {
    uint64_t vector_id;
    uint32_t version;        /**< Per-vector update counter (32-bit; 0 = unset). */
    uint64_t commit_ts;      /**< Monotonic commit timestamp for MVCC snapshot reads. */
    uint8_t flags;
    uint8_t payload_type;
    size_t dimension;
    const float *data;       /**< Float payload or dequantized view; not owned. */
    const uint8_t *codes;    /**< Raw SQ8 / PQ codes when applicable; not owned. */
    size_t code_len;         /**< Byte length of @p codes. */
} GV_PostingEntry;

typedef struct {
    uint64_t vector_id;
    uint32_t version;        /**< Per-vector update counter (32-bit; 0 = unset). */
    uint64_t commit_ts;      /**< Optional commit timestamp; 0 lets the catalog assign one. */
    uint8_t flags;
    const float *data;       /**< Required for FLOAT / SQ8 source vectors. */
    const uint8_t *codes;    /**< Required for PQ when pre-encoded. */
} GV_PostingWriteEntry;

typedef struct {
    GV_PostingPayloadType payload_type;
    uint32_t pq_m;                 /**< PQ subquantizers (required for PQ). */
    const float *pq_codebook;      /**< m * 256 * (dimension/m) floats for PQ segments. */
} GV_PostingSegmentParams;

typedef struct {
    GV_PostingEntry *entries;
    float *data_pool;
    size_t count;
    size_t dimension;
} GV_PostingHeadView;

typedef struct {
    size_t cache_hits;
    size_t cache_misses;
    size_t cached_segments;
    size_t cache_capacity;
} GV_PostingCacheStats;

typedef struct GV_PostingCatalog GV_PostingCatalog;

typedef int (*GV_PostingVisitFn)(void *ctx, const GV_PostingEntry *entry);

GV_PostingCatalog *posting_catalog_open(const char *base_dir, size_t sector_size);
void posting_catalog_close(GV_PostingCatalog *cat);

int posting_catalog_load(GV_PostingCatalog *cat);
int posting_catalog_save(GV_PostingCatalog *cat);

/**
 * @brief Choose whether commits wait for posting_catalog_flush() instead of being durable when they return.
 *
 * For callers that can rebuild lost commits from a log of their own: a crash takes the catalog back to the last
 * flush. A flush also happens when enough is waiting and when the catalog is closed.
 * @return 0, or -1 when turning it off could not make the waiting commits durable
 */
int posting_catalog_set_deferred(GV_PostingCatalog *cat, int deferred);
/** @brief 1 when commits wait for a flush. */
int posting_catalog_deferred(const GV_PostingCatalog *cat);
/** @brief Make every commit so far durable; 0 or -1. Lookups may run meanwhile, writes may not. */
int posting_catalog_flush(GV_PostingCatalog *cat);

void posting_catalog_set_cache_mb(GV_PostingCatalog *cat, size_t cache_size_mb);
void posting_catalog_get_cache_stats(const GV_PostingCatalog *cat, GV_PostingCacheStats *out);

/** Attach a shared LRU byte cache (not owned; survives catalog close). */
void posting_catalog_attach_page_cache(GV_PostingCatalog *cat, struct GV_DiskPageCache *cache);

void posting_catalog_set_auto_live_count(GV_PostingCatalog *cat, int enabled);
int posting_catalog_get_auto_live_count(const GV_PostingCatalog *cat);

uint32_t posting_catalog_segment_live_count(const GV_PostingCatalog *cat,
                                            uint64_t head_id, uint64_t sequence);

int posting_catalog_append_segment(GV_PostingCatalog *cat, uint64_t head_id,
                                   const GV_PostingWriteEntry *entries,
                                   size_t entry_count, size_t dimension);

int posting_catalog_append_segment_ex(GV_PostingCatalog *cat, uint64_t head_id,
                                      const GV_PostingWriteEntry *entries,
                                      size_t entry_count, size_t dimension,
                                      const GV_PostingSegmentParams *params);

size_t posting_catalog_head_byte_total(const GV_PostingCatalog *cat, uint64_t head_id);
size_t posting_catalog_segment_count_for_head(const GV_PostingCatalog *cat, uint64_t head_id);

/**
 * Compact all segments for @p head_id into a single live-only segment.
 * Old segment files are removed after the new segment is persisted.
 */
int posting_catalog_compact_head(GV_PostingCatalog *cat, uint64_t head_id,
                                 size_t dimension, int use_sq8);

/**
 * @brief Compact @p head_id only when it has at least @p min_segments segments (min 2).
 */
int posting_catalog_maybe_rollup_head(GV_PostingCatalog *cat, uint64_t head_id,
                                      size_t dimension, int use_sq8, size_t min_segments);

/**
 * Build a compact bitmap of the head's live (non-tombstoned, latest-version)
 * vector ids without materializing payloads.  On success *out owns a new
 * GV_IdBitmap (free with gv_id_bitmap_free); on failure *out is NULL.
 */
int posting_catalog_head_live_ids(GV_PostingCatalog *cat, uint64_t head_id, GV_IdBitmap **out);

/** Replace all segments for @p head_id with a single segment containing @p entries. */
int posting_catalog_rewrite_head(GV_PostingCatalog *cat, uint64_t head_id,
                                 const GV_PostingWriteEntry *entries, size_t entry_count,
                                 size_t dimension, int use_sq8);

size_t posting_catalog_segment_count(const GV_PostingCatalog *cat);

size_t posting_catalog_head_live_count(GV_PostingCatalog *cat, uint64_t head_id);
int posting_catalog_reconcile_live_counts(GV_PostingCatalog *cat);

int posting_catalog_visit_head(GV_PostingCatalog *cat, uint64_t head_id,
                               GV_PostingVisitFn fn, void *ctx);

int posting_catalog_materialize_head(GV_PostingCatalog *cat, uint64_t head_id,
                                     GV_PostingHeadView *out);

void posting_head_view_free(GV_PostingHeadView *view);

int posting_segment_parse_buffer(const uint8_t *data, size_t len, size_t max_dimension,
                                 GV_PostingVisitFn fn, void *ctx);

/** One head's part of a posting_catalog_commit. */
typedef struct {
    uint64_t head_id;
    const GV_PostingWriteEntry *entries; /**< Entries flagged deleted need no data. */
    size_t entry_count;
    const float *centroid;       /**< The head's centroid. */
    const float *rot_centroid;   /**< The same centroid through the codec's rotation. */
    int replace;                 /**< Drop the segments the head had before, from replace_from on. */
    uint64_t replace_from;       /**< First sequence number to drop; 0 drops them all. */
} GV_PostingHeadWrite;

/**
 * @brief Write coded segments for any number of distinct heads as one atomic step, durable unless commits are deferred.
 * @return 0 when all of it is in place, -1 when none of it took effect.
 */
int posting_catalog_commit(GV_PostingCatalog *cat, const GV_PostingHeadWrite *writes, size_t n, size_t dimension,
                           const GV_RbqCodec *codec, int use_sq8);

/** Where one stored vector lives; stays usable until the next write to the catalog. */
typedef struct {
    uint64_t extent;
    uint64_t offset;
    uint32_t crc;
    uint32_t sq8;
} GV_PostingVectorLoc;

/** The searchable part of one segment, held in memory until released. */
typedef struct {
    uint64_t head_id;
    uint64_t sequence;
    int legacy;                      /**< Segment without codes: visit it with posting_catalog_visit_segment. */
    size_t count;                    /**< Entries; those from vector_count on are delete markers. */
    size_t vector_count;
    const uint64_t *ids;
    const uint32_t *versions;
    const GV_RbqFactor *factors;
    const uint32_t *vector_crcs;
    const uint8_t *codes;
    uint32_t centroid_crc;           /**< CRC of the centroid the codes refer to. */
    uint64_t extent;
    uint64_t cold_offset;
    uint32_t sq8;
    struct GV_DiskPageRef *ref;
} GV_PostingBlock;

/**
 * @brief Load the blocks of @p heads, reading all cache misses as one batch.
 * @param out - array from gv_alloc; release with posting_blocks_free
 */
int posting_catalog_load_blocks(GV_PostingCatalog *cat, const uint64_t *heads, size_t nheads, size_t dimension,
                                const GV_RbqCodec *codec, GV_PostingBlock **out, size_t *out_count);
void posting_blocks_free(GV_PostingBlock *blocks, size_t count);

/** @brief Location of vector @p slot (< vector_count) of @p block. */
GV_PostingVectorLoc posting_block_vector(const GV_PostingBlock *block, size_t slot, size_t dimension);

/** @brief Read the centroid the codes of @p block refer to. */
int posting_catalog_block_centroid(GV_PostingCatalog *cat, const GV_PostingBlock *block, size_t dimension, float *out);

/** @brief Read @p n vectors into rows of @p out, checking each one's checksum; @p cached goes through the page cache. */
int posting_catalog_read_vectors(GV_PostingCatalog *cat, const GV_PostingVectorLoc *locs, size_t n, size_t dimension,
                                 int cached, float *out);

int posting_catalog_visit_segment(GV_PostingCatalog *cat, uint64_t head_id, uint64_t sequence, GV_PostingVisitFn fn,
                                  void *ctx);

/** Size of a head as the catalog records it, without reading any segment. */
typedef struct {
    size_t segment_count;
    size_t byte_total;
    size_t record_count;   /**< Entries including delete markers; 0 when a legacy segment did not record it. */
    int has_legacy;
} GV_PostingHeadSize;

void posting_catalog_head_size(const GV_PostingCatalog *cat, uint64_t head_id, GV_PostingHeadSize *out);

/** Newest segments of a head that are worth folding into one. */
typedef struct {
    uint64_t from;         /**< Sequence number of the first of them. */
    size_t records;        /**< Entries they hold; 0 when there is nothing to fold. */
    size_t bytes;
    int whole;             /**< They are all the head has. */
} GV_PostingTail;

/**
 * @brief Pick the largest run of at least eight similar small segments at the end of a head.
 * @param max_bytes - ignore runs larger than this
 */
void posting_catalog_tail(const GV_PostingCatalog *cat, uint64_t head_id, size_t max_bytes, GV_PostingTail *out);

/**
 * @brief Copy live segments out of extents that are less than half used and delete those files.
 * @param max_bytes - bytes to copy at most
 * @param out_freed - bytes given back, may be NULL
 */
int posting_catalog_reclaim(GV_PostingCatalog *cat, size_t max_bytes, size_t *out_freed);

int posting_segment_encode(uint64_t head_id, uint64_t sequence,
                           const GV_PostingWriteEntry *entries, size_t entry_count,
                           size_t dimension, size_t sector_size,
                           uint8_t **out_buf, size_t *out_len);

int posting_segment_encode_ex(uint64_t head_id, uint64_t sequence,
                              const GV_PostingWriteEntry *entries, size_t entry_count,
                              size_t dimension, size_t sector_size,
                              const GV_PostingSegmentParams *params,
                              uint64_t commit_ts,
                              uint8_t **out_buf, size_t *out_len);

#ifdef __cplusplus
}
#endif

#endif
