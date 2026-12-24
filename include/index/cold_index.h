#ifndef GIGAVECTOR_COLD_INDEX_H
#define GIGAVECTOR_COLD_INDEX_H

#include <stddef.h>
#include <stdint.h>

#include "api/typed_metadata.h"
#include "search/distance.h"
#include "storage/object_store.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file cold_index.h
 * @brief Vector, attribute and full-text index that lives in an object store and is queried in place.
 *
 * Nothing is downloaded up front. Opening reads one small manifest; a cold query
 * then takes three batches of concurrent ranged reads: second-level centroids
 * (plus recent writes), 1-bit codes of the probed lists, and the full vectors of
 * the best candidates. A filtered, text or hybrid query takes one batch more: it
 * first reads the segment's attribute and term directory. Fetched blocks go to an
 * optional bounded disk cache.
 *
 * Every state change is one new manifest installed with a conditional put, so a
 * publish is atomic and concurrent writers never overwrite each other. Recent
 * appends and deletes are searched exactly until cold_index_compact() folds them
 * into a segment. Row ids are unique; appending an existing id replaces the row.
 *
 * Attributes compare as the in-memory database would compare their text: integers
 * in decimal, floats in their shortest exact form, booleans as true and false. A
 * comparison on a string array holds when any element satisfies it, and != holds
 * when no element equals the operand. Null and empty arrays count as missing.
 *
 * Text is tokenized and scored with bm25_config_init()'s defaults. The document
 * count, document frequencies and average length cover every stored version of a
 * row that has text, in segments and pending writes alike; deleted and replaced
 * versions keep counting until a compaction drops them (any compaction for those
 * among the pending writes, a full one for those in segments). Dead rows are
 * never returned. After a full compaction scores equal bm25_search()'s.
 *
 * The store must implement get_tagged and put_if (the fs and S3 backends do) and
 * must outlive the index. Handles are safe to use from several threads.
 */

#define GV_COLD_ERROR     (-1) /**< I/O, argument or corruption error. */
#define GV_COLD_NOT_FOUND (-2) /**< No index at this prefix. */
#define GV_COLD_CONFLICT  (-3) /**< Another writer changed what this operation was built on; retry it. */

/** Round trips a query makes at most, opening the index aside, when nothing is damaged and no search is widened. */
#define GV_COLD_TRIPS_VECTOR 3 /**< Centroids and recent writes, codes, vectors. */
#define GV_COLD_TRIPS_FILTER 4 /**< Vector search with a filter: directories, attribute values with the nearest codes, codes, vectors. */
#define GV_COLD_TRIPS_TEXT   4 /**< Text or hybrid search, filtered or not: directories, terms, postings, row ids. */

/** GV_ColdConfig::filter_copies: build no value-ordered codes. */
#define GV_COLD_NO_COPIES SIZE_MAX

typedef struct GV_ColdIndex GV_ColdIndex;

/** Reader and builder settings; zero fields take the defaults. */
typedef struct {
    const char *cache_dir;    /**< Local cache directory, private to this handle; NULL for no cache. */
    uint64_t    cache_bytes;  /**< Cache size limit; 0 = 4 GiB. */
    const char *tmp_dir;      /**< Scratch space for building; NULL = cache_dir, else the system's. */
    size_t      nprobe;       /**< Closest lists scanned in each segment; 0 = automatic, shared by size. A filter may add more. */
    size_t      rerank;       /**< Candidates reranked with full vectors; 0 = automatic. */
    size_t      rows_per_list; /**< Target list size when building; 0 = automatic, 100 to 250 by the number of rows. */
    size_t      build_threads; /**< 0 = one per CPU. */
    size_t      filter_copies; /**< Most attribute keys, in rows' worth of codes, a build stores a second time ordered by
                                    value, for selective filters; 0 = 8, GV_COLD_NO_COPIES for none. Segments written
                                    by older versions gain them when a full compaction rewrites them. */
    uint64_t    memory_bytes; /**< Most memory for blocks being read by all queries together; more wait. 0 = 1 GiB. */
    size_t      max_segments; /**< Segments cold_index_compact() leaves at most; 0 = 8. */
    uint32_t    lease_sec;    /**< Keep cold_index_gc() off what this handle reads, for this long after each refresh, by a
                                    small stored object; call cold_index_refresh() at least twice as often. 0 = none. */
} GV_ColdConfig;

typedef struct {
    uint64_t id;
    float    distance; /**< Exact, as gv_distance_raw() reports it for the index's metric. */
} GV_ColdHit;

/** What one query cost. */
typedef struct {
    uint32_t round_trips;   /**< Dependent batches of store reads. */
    uint32_t round_trip_limit; /**< Most this query could take: GV_COLD_TRIPS_* plus one per damaged block reread, search
                                    widened or manifest refreshed on the way. */
    uint32_t waves;         /**< Batches as 128 connections serve them: one of 300 reads counts as three. */
    uint32_t gets;          /**< Ranged reads issued. */
    uint64_t bytes_fetched; /**< Bytes read from the store. */
    uint64_t bytes_cached;  /**< Bytes read from the disk cache. */
    uint64_t bytes_shared;  /**< Bytes taken from reads that other queries had under way. */
    uint32_t lists;         /**< Lists scanned. */
    uint64_t rows_scanned;  /**< Rows scored by code. */
    uint32_t reranked;      /**< Rows scored with full vectors. */
    uint64_t rows_exact;    /**< Unindexed rows scored exactly. */
    uint64_t rows_matched;  /**< Stored rows that pass the filter, dead ones included; 0 without a filter. */
    uint64_t postings;      /**< Text postings scored. */
} GV_ColdStats;

typedef struct {
    size_t   dimension;
    GV_DistanceType metric;
    uint64_t version;       /**< Manifest sequence number. */
    size_t   segments;
    uint64_t segment_rows;  /**< Rows in segments, dead ones included. */
    uint64_t dead_rows;     /**< Segment rows deleted or replaced as of the last compaction. */
    uint64_t pending_rows;  /**< Appended rows not yet indexed. */
    uint64_t pending_deletes;
    uint64_t memory_peak;   /**< Most memory this handle's reads have taken at once. */
} GV_ColdInfo;

/** Fill up to @p max rows of @p ids and @p vectors; return the count, 0 at the end, negative to abort. */
typedef long (*GV_ColdRowFn)(void *arg, size_t max, uint64_t *ids, float *vectors);

/** What a row carries besides its vector. */
typedef struct {
    const GV_TypedMetadata *attributes; /**< Strings, integers, floats, booleans and string arrays; keys are unique. */
    const char *text;                   /**< Text to search, or NULL. */
} GV_ColdDoc;

/** GV_ColdRowFn that also fills @p docs (zeroed before the call); what they point to must last until the next call. */
typedef long (*GV_ColdDocFn)(void *arg, size_t max, uint64_t *ids, float *vectors, GV_ColdDoc *docs);

/** A search by vector, by text or by both; zero fields take the defaults. */
typedef struct {
    const float *vector;    /**< NULL to search by text alone. */
    const char  *text;      /**< NULL to search by vector alone. */
    const char  *filter;    /**< Expression for filter_parse(); only matching rows are returned. NULL for all. */
    size_t       k;
    size_t       nprobe;    /**< Overrides the handle's setting. */
    size_t       rerank;    /**< Overrides the handle's setting. */
    size_t       depth;     /**< Hybrid: hits taken from each side before fusion; 0 = 3 k. */
    double       rrf_k;     /**< Hybrid: reciprocal rank constant; 0 = 60. */
    double       vector_weight; /**< Hybrid: weight of the vector ranking; both weights 0 = equal. */
    double       text_weight;
} GV_ColdQuery;

typedef struct {
    uint64_t id;
    double   score;      /**< What hits are ordered by: fused (hybrid) or BM25, higher first; negated distance by vector alone. */
    double   text_score; /**< BM25 score, 0 when the text search did not return the row. */
    float    distance;   /**< Exact distance, NaN when the vector search did not return the row. */
} GV_ColdMatch;

/** Create an empty index under @p prefix. 0, GV_COLD_CONFLICT if one exists, or GV_COLD_ERROR. Metrics: L2, cosine, dot. */
int cold_index_create(GV_ObjectStore *store, const char *prefix, size_t dimension, GV_DistanceType metric);

/** Open the index under @p prefix with one read. On failure returns NULL and sets *@p error (may be NULL). */
GV_ColdIndex *cold_index_open(GV_ObjectStore *store, const char *prefix, const GV_ColdConfig *config, int *error);

void cold_index_close(GV_ColdIndex *index);

/** Pick up other writers' changes. 0 or GV_COLD_*. */
int cold_index_refresh(GV_ColdIndex *index);

int cold_index_info(GV_ColdIndex *index, GV_ColdInfo *out);

/** Durably append or replace @p n rows; searchable at once. Rows and queries longer than 4e18 are refused, as their
 *  squared distances do not fit in a float. 0 or GV_COLD_*. */
int cold_index_append(GV_ColdIndex *index, const uint64_t *ids, const float *vectors, size_t n);

/** cold_index_append() with attributes and text; @p docs may be NULL. A replaced row loses its old ones. 0 or GV_COLD_*. */
int cold_index_append_docs(GV_ColdIndex *index, const uint64_t *ids, const float *vectors, const GV_ColdDoc *docs, size_t n);

/** Durably delete rows by id; unknown ids are ignored. 0 or GV_COLD_*. */
int cold_index_delete(GV_ColdIndex *index, const uint64_t *ids, size_t n);

/** Index the pending rows, plus the rows of @p next when given, as one new segment. 0 or GV_COLD_*. */
int cold_index_build(GV_ColdIndex *index, GV_ColdRowFn next, void *arg);

/** cold_index_build() from rows with attributes and text. 0 or GV_COLD_*. */
int cold_index_build_docs(GV_ColdIndex *index, GV_ColdDocFn next, void *arg);

/** Fold pending writes and segments not much larger into one segment, keeping GV_ColdConfig::max_segments; with @p full
 *  merge everything and rewrite older formats. Dead rows of merged segments go. 0 or GV_COLD_*. */
int cold_index_compact(GV_ColdIndex *index, int full);

/** The @p k nearest live rows, best first. Returns the count or GV_COLD_*. @p stats may be NULL. */
int cold_index_search(GV_ColdIndex *index, const float *query, size_t k, GV_ColdHit *hits, GV_ColdStats *stats);

/** The best @p query->k live rows, best first. Returns the count or GV_COLD_*. @p stats may be NULL. */
int cold_index_query(GV_ColdIndex *index, const GV_ColdQuery *query, GV_ColdMatch *hits, GV_ColdStats *stats);

/** Change nprobe and rerank for later searches; 0 = automatic. */
void cold_index_set_search(GV_ColdIndex *index, size_t nprobe, size_t rerank);

/**
 * Hint that queries are coming: load centroids and pending writes, then fill the disk cache with codes, attribute
 * and text indexes and, as far as @p max_bytes and the cache size allow (0 = cache size), full vectors.
 * Blocks until done. 0 or GV_COLD_*.
 */
int cold_index_warm(GV_ColdIndex *index, uint64_t max_bytes);

/** Delete objects that left the manifest, or were written and never published, at least @p min_age_sec ago. What this
 *  handle's queries, leased handles and running builds use stays. @p min_age_sec must exceed the time an append takes and
 *  the difference between the machines' clocks; an unleased handle not refreshed for longer rereads the manifest when it
 *  misses an object. Returns the number deleted or GV_COLD_*. */
long cold_index_gc(GV_ColdIndex *index, uint64_t min_age_sec);

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_COLD_INDEX_H */
