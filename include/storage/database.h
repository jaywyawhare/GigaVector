#ifndef GIGAVECTOR_GV_DATABASE_H
#define GIGAVECTOR_GV_DATABASE_H

#include <stddef.h>
#include <stdint.h>
#include <pthread.h>

#include "core/memory.h"
#include "core/compat.h"
#include "core/types.h"
#include "index/kdtree.h"
#include "storage/wal.h"
#include "index/hnsw.h"
#include "index/ivfpq.h"
#include "index/flat.h"
#include "index/ivfflat.h"
#include "index/ivfdisk.h"
#include "index/ivfsq8.h"
#include "index/ivfturboquant.h"
#include "index/pq.h"
#include "index/lsh.h"
#include "index/rabitq.h"
#include "search/filter.h"
#include "index/sparse_index.h"
#include "storage/sparse_vector.h"
#include "storage/soa_storage.h"
#include "multimodal/metadata_index.h"
#include "storage/tiered_storage.h"
#include "admin/otlp.h"
#include "specialized/point_id.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GV_CDCStream GV_CDCStream;
typedef struct GV_WebhookManager GV_WebhookManager;

typedef enum {
    GV_INDEX_TYPE_KDTREE  = 0,
    GV_INDEX_TYPE_HNSW    = 1,
    GV_INDEX_TYPE_IVFPQ   = 2,
    GV_INDEX_TYPE_SPARSE  = 3,
    GV_INDEX_TYPE_FLAT    = 4,
    GV_INDEX_TYPE_IVFFLAT = 5,
    GV_INDEX_TYPE_PQ      = 6,
    GV_INDEX_TYPE_LSH     = 7,
    GV_INDEX_TYPE_IVFSQ8  = 8,
    GV_INDEX_TYPE_IVFTURBOQUANT = 9,
    GV_INDEX_TYPE_DISKANN = 10,  /**< On-disk Vamana graph (standalone API). */
    GV_INDEX_TYPE_IVFDISK = 11,  /**< IVF head + on-disk posting lists per centroid. */
    GV_INDEX_TYPE_RABITQ  = 12   /**< 1-bit randomised binary quantisation with exact rerank. */
} GV_IndexType;

/** Default metadata bytes assumed per vector when estimating RAM for index_suggest(). */
#define GV_INDEX_SUGGEST_METADATA_OVERHEAD 64u

/** Dataset estimated size above this fraction of RAM budget triggers on-disk suggest. */
#define GV_INDEX_SUGGEST_RAM_THRESHOLD_RATIO 0.7

typedef struct {
    size_t max_memory_bytes;           /**< Maximum memory usage in bytes (0 = unlimited). */
    size_t max_vectors;                /**< Maximum number of vectors (0 = unlimited). */
    size_t max_concurrent_operations;  /**< Maximum concurrent operations (0 = unlimited). */
} GV_ResourceLimits;

typedef struct {
    uint64_t *buckets;             /**< Array of bucket counts. */
    size_t bucket_count;           /**< Number of buckets. */
    double *bucket_boundaries;     /**< Upper boundaries for each bucket (in microseconds). */
    uint64_t total_samples;        /**< Total number of samples. */
    uint64_t sum_latency_us;       /**< Sum of all latencies in microseconds. */
} GV_LatencyHistogram;

typedef struct {
    size_t soa_storage_bytes;      /**< Memory used by SoA storage. */
    size_t index_bytes;            /**< Memory used by index structures. */
    size_t metadata_index_bytes;   /**< Memory used by metadata index. */
    size_t wal_bytes;              /**< Memory used by WAL. */
    size_t total_bytes;            /**< Total estimated memory usage. */
} GV_MemoryBreakdown;

typedef struct {
    uint64_t total_queries;        /**< Total queries used for recall calculation. */
    double avg_recall;             /**< Average recall (0.0 to 1.0). */
    double min_recall;             /**< Minimum recall observed. */
    double max_recall;             /**< Maximum recall observed. */
} GV_RecallMetrics;

#define GV_RATE_WINDOW_S 5

typedef struct {
    uint64_t first_us;                   /**< Time of the first recorded event (0 = none). */
    uint64_t second[GV_RATE_WINDOW_S];   /**< Epoch second each slot currently counts. */
    uint64_t count[GV_RATE_WINDOW_S];    /**< Events recorded in that second. */
} GV_RateWindow;

/**
 * @brief Represents an in-memory vector database.
 */
typedef struct GV_Database {
    size_t dimension;
    GV_IndexType index_type;
    GV_KDNode *root;
    void *hnsw_index;
    size_t diskann_built;       /**< Rows the DiskANN graph was last built from in one go. */
    size_t diskann_moved;       /**< Vectors rewritten since then. */
    char *filepath;
    char *wal_path;
    GV_WAL *wal;
    int wal_replaying;
    pthread_rwlock_t rwlock;
    pthread_mutex_t wal_mutex;
    size_t count;
    size_t exact_search_threshold; /**< Max collection size to use brute-force exact search. */
    int force_exact_search;        /**< Force exact search even when above threshold. */
    GV_SparseIndex *sparse_index;  /**< Sparse inverted index when index_type == GV_INDEX_TYPE_SPARSE. */
    GV_SoAStorage *soa_storage;    /**< Structure-of-Arrays storage for dense vectors (KD-tree, HNSW). */
    uint64_t total_inserts;        /**< Total successful vector insertions (dense + sparse). */
    uint64_t total_queries;        /**< Total k-NN / filtered / batch queries. */
    uint64_t total_range_queries;  /**< Total range-search calls. */
    uint64_t total_wal_records;    /**< Total WAL records appended. */
    int cosine_normalized;         /**< If non-zero, stored dense vectors are L2-normalized. */
    GV_MetadataIndex *metadata_index; /**< Inverted index for fast metadata filtering. */
    int async_indexing;            /**< Non-zero: inserts return before HNSW linking; a background linker catches up. */
    unsigned wal_sync_period_ms;   /**< Nonzero: the WAL syncs on this timer instead of per write; reapplied on reopen. */
    int link_started;              /**< 1 once the background linker thread exists. */
    int link_stop;                 /**< Set to ask the linker to exit. */
    int link_kicked;               /**< Set when new rows await linking. */
    int link_bulk;                 /**< Set while one thread runs a bulk link job; others wait for it. */
    pthread_t link_thread;         /**< Background HNSW linker thread. */
    pthread_mutex_t link_mutex;    /**< Guards the linker fields above. */
    pthread_cond_t link_cond;      /**< Wakes the linker. */
    pthread_t compaction_thread;   /**< Background compaction thread handle. */
    int compaction_running;        /**< 1 if compaction thread is running, 0 otherwise. */
    pthread_mutex_t compaction_mutex; /**< Mutex for compaction thread control. */
    pthread_cond_t compaction_cond;    /**< Condition variable for compaction thread. */
    size_t compaction_interval_sec;    /**< Compaction interval in seconds (default: 300). */
    size_t wal_compaction_threshold;   /**< WAL size threshold for compaction in bytes (default: 10MB). */
    double deleted_ratio_threshold;    /**< Ratio of deleted vectors to trigger compaction (default: 0.1). */
    GV_ResourceLimits resource_limits; /**< Resource limits configuration. */
    size_t current_memory_bytes;       /**< Current estimated memory usage in bytes. */
    uint64_t generation;               /**< Monotonically incremented on every mutation (add/delete/update/upsert). */
    size_t current_concurrent_ops;     /**< Current number of concurrent operations. */
    pthread_mutex_t resource_mutex;     /**< Mutex for resource tracking. */
    GV_LatencyHistogram insert_latency_hist; /**< Insert operation latency histogram. */
    GV_LatencyHistogram search_latency_hist; /**< Search operation latency histogram. */
    GV_RateWindow query_rate;          /**< Recent searches, for queries_per_second. */
    GV_RateWindow insert_rate;         /**< Recent inserts, for inserts_per_second. */
    GV_RecallMetrics recall_metrics;   /**< Recall metrics for approximate search. */
    pthread_mutex_t observability_mutex; /**< Mutex for observability data. */
    GV_Memory memory_pool;             /**< Tracked long-lived allocations (gv_db_alloc). */

    int retrain_enabled;               /**< Non-zero to enable automatic drift-triggered retrain. */
    float retrain_drift_threshold;     /**< Drift ratio above which retrain is triggered (default 0.15). */
    size_t retrain_min_new_vectors;    /**< Min inserts before drift is checked (default 50000). */
    size_t inserts_since_retrain;      /**< Insert counter since last retrain / training. */
    float last_retrain_drift;          /**< Most-recent drift value from ivf_retrain_check_drift(). */
    float initial_inertia;             /**< Inertia recorded at training time (for drift ratio). */
    int retrain_running;               /**< 1 while background retrain thread is active. */
    int retrain_thread_joinable;       /**< 1 when retrain_thread holds a live (unjoined) handle. */
    pthread_t retrain_thread;          /**< Background retrain thread handle. */
    pthread_mutex_t retrain_mutex;     /**< Mutex protecting retrain state fields. */
    int tiering_enabled;                /**< Non-zero when tiered storage is active. */
    uint64_t hot_max_age_seconds;       /**< Age threshold (s) for HOT->WARM demotion (default 86400). */
    uint64_t warm_max_age_seconds;      /**< Age threshold (s) for WARM->COLD demotion (default 604800). */
    size_t hot_max_vectors;             /**< Maximum hot-tier vector count (0 = unlimited). */
    uint64_t access_recency_window_seconds; /**< A vector accessed within this window is kept HOT regardless of age (0 = disabled). */
    uint32_t hot_min_access_count;      /**< Access count at/above which a vector is promoted at least one tier warmer (0 = disabled). */
    GV_TieredStorageManager *tiered_storage; /**< Tiered storage manager; NULL if disabled. */
    struct GV_ValueStore *value_store;   /**< Opt-in WiscKey key-value separation store; NULL unless enabled. */
    GV_OtlpConfig otlp_config;          /**< OpenTelemetry OTLP exporter configuration. */
    struct GV_ABTest *ab_test;           /**< Active A/B test state, or NULL. */
    pthread_mutex_t ab_mutex;            /**< Mutex protecting ab_test access. */
    GV_CDCStream *cdc_stream;          /**< Optional CDC sink; NULL unless attached. Notified on insert/update/delete. */
    GV_WebhookManager *webhook_mgr;    /**< Optional webhook/change-stream sink; NULL unless attached. */
    GV_PointIDMap *id_map;             /**< String primary-key (chunk_id) -> internal index. Persisted to a "{filepath}.ids" sidecar. */
    uint64_t commit_version;           /**< Monotonic version stamped by each committed write txn (0 = no txns yet). */
    uint64_t checkpoint_gen;           /**< Monotonic checkpoint generation (snapshot<->WAL handoff); 0 = never checkpointed. */
    uint64_t compaction_epoch;         /**< Bumped by every slot-renumbering compaction (see db_compaction_epoch). */
    pthread_mutex_t txn_mutex;         /**< Serializes transaction commits (single-writer commit point). */
    uint64_t *txn_active_versions;     /**< read_version of each live transaction (for GC safe-point). Guarded by txn_mutex. */
    size_t txn_active_count;           /**< Number of live transactions. */
    size_t txn_active_cap;             /**< Capacity of txn_active_versions. */
    int file_lock_held;                /**< 1 when file_lock_fd holds the "<filepath>.lock" lock. */
    int file_lock_fd;                  /**< Descriptor carrying the file lock. */
    char *file_lock_path;              /**< Path of the lock file. */
    pthread_mutex_t save_mutex;        /**< Held while a snapshot has to keep writers out; db_write_lock() waits here. */
    struct GV_PageFile *snapshot;      /**< Open snapshot some rows are still served from, or NULL. */
    pthread_mutex_t maint_mutex;       /**< Held for a whole snapshot or compaction; taken before every other database lock. */
    uint64_t log_gen;                  /**< Highest generation a log of this database was started with. */
    int log_keep;                      /**< Keep the last sealed log after a checkpoint, for followers still reading it. */
    uint64_t log_compactions;          /**< Durable COMPACT records this process wrote; the leader announces them. */
    struct GV_DbText *text;            /**< Full-text index over one metadata field, or NULL (see db_text.h). */
} GV_Database;

typedef struct {
    uint64_t total_inserts;        /**< Total successful vector insertions (dense + sparse). */
    uint64_t total_queries;        /**< Total k-NN / filtered / batch queries. */
    uint64_t total_range_queries;  /**< Total range-search calls. */
    uint64_t total_wal_records;    /**< Total WAL records appended. */
} GV_DBStats;

typedef struct {
    GV_DBStats basic_stats;        /**< Basic aggregated statistics. */
    
    GV_LatencyHistogram insert_latency;    /**< Insert operation latency histogram. */
    GV_LatencyHistogram search_latency;    /**< Search operation latency histogram. */
    
    double queries_per_second;     /**< Current queries per second. */
    double inserts_per_second;     /**< Current inserts per second. */
    uint64_t last_qps_update_time; /**< When the rates were computed (microseconds since epoch). */
    
    GV_MemoryBreakdown memory;      /**< Memory usage breakdown. */

    GV_RecallMetrics recall;       /**< Recall metrics for approximate search. */

    int health_status;             /**< Health status: 0 = healthy, -1 = degraded, -2 = unhealthy. */
    size_t deleted_vector_count;  /**< Number of deleted vectors. */
    double deleted_ratio;          /**< Ratio of deleted vectors (0.0 to 1.0). */
} GV_DetailedStats;

/**
 * @brief Open an in-memory database, optionally loading from a file.
 *
 * If @p filepath points to an existing file, the database is loaded from it.
 * If the file does not exist, a new empty database is created.
 *
 * @param filepath Optional file path string to associate with the database.
 * @param dimension Expected dimensionality; if loading, it must match the file. 0 takes the dimension and
 *                  index type from the file or its log, and fails when there is neither.
 * @param index_type Type of index to use (KD-tree or HNSW); ignored when @p dimension is 0.
 * @return Allocated database instance or NULL on invalid arguments or failure.
 */
GV_Database *db_open(const char *filepath, size_t dimension, GV_IndexType index_type);

/**
 * @brief Open an in-memory database with HNSW configuration.
 *
 * Similar to db_open, but allows specifying HNSW configuration parameters.
 * Only applicable when index_type is GV_INDEX_TYPE_HNSW.
 *
 * @param filepath Optional file path string to associate with the database.
 * @param dimension Expected dimensionality; if loading, it must match the file.
 * @param index_type Type of index to use (must be GV_INDEX_TYPE_HNSW for config to apply).
 * @param hnsw_config HNSW configuration; NULL to use defaults. Ignored if index_type is not HNSW.
 * @return Allocated database instance or NULL on invalid arguments or failure.
 */
GV_Database *db_open_with_hnsw_config(const char *filepath, size_t dimension, 
                                          GV_IndexType index_type, const GV_HNSWConfig *hnsw_config);

/**
 * @brief Open an in-memory database with IVFPQ configuration.
 *
 * Similar to db_open, but allows specifying IVFPQ configuration parameters.
 * Only applicable when index_type is GV_INDEX_TYPE_IVFPQ.
 *
 * @param filepath Optional file path string to associate with the database.
 * @param dimension Expected dimensionality; if loading, it must match the file.
 * @param index_type Type of index to use (must be GV_INDEX_TYPE_IVFPQ for config to apply).
 * @param ivfpq_config IVFPQ configuration; NULL to use defaults. Ignored if index_type is not IVFPQ.
 * @return Allocated database instance or NULL on invalid arguments or failure.
 */
GV_Database *db_open_with_ivfpq_config(const char *filepath, size_t dimension, 
                                           GV_IndexType index_type, const GV_IVFPQConfig *ivfpq_config);

/**
 * @brief Suggest an index type based on dimension and expected collection size.
 *
 * Heuristic (when no RAM budget is supplied):
 *  - Small datasets (<= 500): FLAT.
 *  - Medium datasets (<= 20k) and low dimensions (<= 64): KDTREE.
 *  - Very large datasets (>= 500k) and high dimensions (>= 128): IVFPQ.
 *  - Otherwise: HNSW.
 *
 * @param dimension Vector dimensionality.
 * @param expected_count Estimated number of vectors to be stored.
 * @return Suggested GV_IndexType.
 */
GV_IndexType index_suggest(size_t dimension, size_t expected_count);

/**
 * @brief Estimate bytes per vector for RAM budgeting (float payload + metadata overhead).
 *
 * @param dimension Vector dimensionality.
 * @param metadata_bytes_per_vector Extra bytes per vector for metadata; 0 uses default.
 * @return Estimated bytes per stored vector.
 */
size_t index_suggest_bytes_per_vector(size_t dimension, size_t metadata_bytes_per_vector);

/**
 * @brief Suggest index type with an optional RAM budget.
 *
 * When @p max_memory_bytes is non-zero and estimated dataset size exceeds
 * @ref GV_INDEX_SUGGEST_RAM_THRESHOLD_RATIO of the budget, returns
 * @c GV_INDEX_TYPE_IVFDISK instead of an in-memory type.
 *
 * @param max_memory_bytes RAM budget in bytes; 0 disables RAM-aware selection.
 * @param bytes_per_vector Bytes per vector estimate; 0 derives from @p dimension.
 */
GV_IndexType index_suggest_with_budget(size_t dimension, size_t expected_count,
                                       size_t max_memory_bytes, size_t bytes_per_vector);

/**
 * @brief Retrieve current runtime statistics for a database.
 *
 * @param db Database handle; must be non-NULL.
 * @param out Output pointer; must be non-NULL. Filled on success.
 */
void db_get_stats(const GV_Database *db, GV_DBStats *out);

/**
 * @brief Enable or disable cosine pre-normalization for dense vectors.
 *
 * When enabled, all subsequently inserted dense vectors are L2-normalized
 * to unit length. For cosine distance, callers may safely treat it as
 * negative dot product on these normalized vectors.
 *
 * @param db Database handle; must be non-NULL.
 * @param enabled Non-zero to enable normalization, zero to disable.
 */
void db_set_cosine_normalized(GV_Database *db, int enabled);

/**
 * @brief Open a database from an in-memory snapshot.
 *
 * The bytes are a whole file written by db_save(). There is no WAL, and
 * modifications are not written back.
 *
 * @param data Pointer to contiguous snapshot bytes.
 * @param size Size of the snapshot in bytes.
 * @param dimension Expected dimensionality; if non-zero, must match snapshot.
 * @param index_type Index type stored in the snapshot.
 * @return Allocated database instance or NULL on invalid arguments or failure.
 */
GV_Database *db_open_from_memory(const void *data, size_t size,
                                    size_t dimension, GV_IndexType index_type);

/**
 * @brief Open a read-only IVFDisk snapshot from memory.
 *
 * The GVDB snapshot bytes are the same as db_save(); posting lists and the
 * catalog must exist on disk at @p ivfdisk_data_dir (typically @c {path}.ivfdisk/).
 *
 * @param ivfdisk_data_dir Directory containing posting_catalog.bin and segments.
 */
GV_Database *db_open_from_memory_ivfdisk(const void *data, size_t size,
                                            size_t dimension,
                                            const char *ivfdisk_data_dir);

/**
 * @brief Open a database by memory-mapping an existing snapshot file.
 *
 * This is a convenience wrapper around mmap_open_readonly() and
 * db_open_from_memory(). The mapping is released before this returns and the
 * resulting database has no WAL.
 *
 * @param filepath Path to a GVDB snapshot file produced by db_save().
 * @param dimension Expected dimensionality; if non-zero, must match snapshot.
 * @param index_type Expected index type stored in the snapshot.
 * @return Allocated database instance or NULL on error.
 */
GV_Database *db_open_mmap(const char *filepath, size_t dimension, GV_IndexType index_type);

/**
 * @brief Warm the database's on-disk data into the OS page cache.
 *
 * Prefetches the snapshot file and the WAL; a no-op for in-memory databases.
 *
 * @return 0 on success, -1 if @p db is NULL.
 */
int db_warmup(GV_Database *db);

/**
 * @brief Verify every page of the open snapshot now instead of on first use.
 *
 * A large snapshot is opened without reading it: each page is checksummed before its first use and by a
 * background thread. Once damage is found every read and save on @p db fails; see storage/page_file.h.
 *
 * @return 0 when the snapshot is intact or fully in memory, -1 when it is damaged.
 */
int db_verify_snapshot(const GV_Database *db);

/**
 * @brief Release all resources held by the database, including its K-D tree.
 *
 * Safe to call with NULL; no action is taken.
 *
 * @param db Database instance to destroy.
 */
void db_close(GV_Database *db);

/**
 * @brief Add a vector to the database by copying user data into the tree.
 *
 * @param db Target database; must be non-NULL.
 * @param data Pointer to an array of @p dimension floats.
 * @param dimension Number of components provided in @p data; must equal db->dimension.
 * @return 0 on success, -1 on invalid arguments or allocation failure.
 */
GV_NODISCARD int db_add_vector(GV_Database *db, const float *data, size_t dimension);

/**
 * @brief Add a vector with metadata to the database.
 *
 * @param db Target database; must be non-NULL.
 * @param data Pointer to an array of @p dimension floats.
 * @param dimension Number of components provided in @p data; must equal db->dimension.
 * @param metadata_key Optional metadata key; NULL to skip.
 * @param metadata_value Optional metadata value; NULL if key is NULL.
 * @return 0 on success, -1 on invalid arguments or allocation failure.
 */
int db_add_vector_with_metadata(GV_Database *db, const float *data, size_t dimension,
                                    const char *metadata_key, const char *metadata_value);
/**
 * @brief Train IVF-PQ index with provided training data.
 *
 * @param db Database; must be IVF-PQ type.
 * @param data Contiguous floats of size count * dimension.
 * @param count Number of training vectors.
 * @param dimension Vector dimension; must match db->dimension.
 * @return 0 on success, -1 on invalid args or training failure.
 */
int db_ivfpq_train(GV_Database *db, const float *data, size_t count, size_t dimension);

/**
 * @brief Open an in-memory database with IVF-Flat configuration.
 *
 * @param filepath Optional file path string to associate with the database.
 * @param dimension Expected dimensionality.
 * @param index_type Must be GV_INDEX_TYPE_IVFFLAT for config to apply.
 * @param config IVF-Flat configuration; NULL to use defaults.
 * @return Allocated database instance or NULL on failure.
 */
GV_Database *db_open_with_ivfflat_config(const char *filepath, size_t dimension,
                                             GV_IndexType index_type, const GV_IVFFlatConfig *config);

/**
 * @brief Open a database with IVFDisk configuration (requires @p filepath for on-disk data).
 */
GV_Database *db_open_with_ivfdisk_config(const char *filepath, size_t dimension,
                                             GV_IndexType index_type, const GV_IVFDiskConfig *config);

/**
 * @brief Open an in-memory database with PQ configuration.
 *
 * @param filepath Optional file path string to associate with the database.
 * @param dimension Expected dimensionality.
 * @param index_type Must be GV_INDEX_TYPE_PQ for config to apply.
 * @param config PQ configuration; NULL to use defaults.
 * @return Allocated database instance or NULL on failure.
 */
GV_Database *db_open_with_pq_config(const char *filepath, size_t dimension,
                                        GV_IndexType index_type, const GV_PQConfig *config);

/**
 * @brief Open an in-memory database with LSH configuration.
 *
 * @param filepath Optional file path string to associate with the database.
 * @param dimension Expected dimensionality.
 * @param index_type Must be GV_INDEX_TYPE_LSH for config to apply.
 * @param config LSH configuration; NULL to use defaults.
 * @return Allocated database instance or NULL on failure.
 */
GV_Database *db_open_with_lsh_config(const char *filepath, size_t dimension,
                                         GV_IndexType index_type, const GV_LSHConfig *config);

/**
 * @brief Train IVF-Flat index with provided training data.
 *
 * @param db Database; must be IVF-Flat type.
 * @param data Contiguous floats of size count * dimension.
 * @param count Number of training vectors.
 * @param dimension Vector dimension; must match db->dimension.
 * @return 0 on success, -1 on error.
 */
int db_ivfflat_train(GV_Database *db, const float *data, size_t count, size_t dimension);

/**
 * @brief Train IVFDisk coarse centroids with provided training data.
 */
int db_ivfdisk_train(GV_Database *db, const float *data, size_t count, size_t dimension);

/**
 * @brief Open an in-memory database with IVF-SQ8 configuration.
 *
 * @param filepath Optional file path string to associate with the database.
 * @param dimension Expected dimensionality.
 * @param index_type Must be GV_INDEX_TYPE_IVFSQ8 for config to apply.
 * @param config IVF-SQ8 configuration; NULL to use defaults.
 * @return Allocated database instance or NULL on failure.
 */
GV_Database *db_open_with_ivfsq8_config(const char *filepath, size_t dimension,
                                        GV_IndexType index_type, const GV_IVFSQ8Config *config);

/**
 * @brief Train IVF-SQ8 coarse centroids and scalar quantizer.
 *
 * @param db Database; must be GV_INDEX_TYPE_IVFSQ8.
 * @param data Contiguous floats of size count * dimension.
 * @param count Number of training vectors.
 * @param dimension Vector dimension; must match db->dimension.
 * @return 0 on success, -1 on invalid args or training failure.
 */
int db_ivfsq8_train(GV_Database *db, const float *data, size_t count, size_t dimension);

/**
 * @brief Open an in-memory database with IVF-TurboQuant configuration.
 *
 * @param filepath Optional file path string to associate with the database.
 * @param dimension Expected dimensionality (must be even).
 * @param index_type Must be GV_INDEX_TYPE_IVFTURBOQUANT for config to apply.
 * @param config IVF-TurboQuant configuration; NULL to use defaults.
 * @return Allocated database instance or NULL on failure.
 */
GV_Database *db_open_with_ivfturboquant_config(const char *filepath, size_t dimension,
                                               GV_IndexType index_type,
                                               const GV_IVFTurboQuantConfig *config);

/**
 * @brief Train IVF-TurboQuant coarse centroids (k-means only).
 *
 * @param db Database; must be GV_INDEX_TYPE_IVFTURBOQUANT.
 * @param data Contiguous floats of size count * dimension.
 * @param count Number of training vectors.
 * @param dimension Vector dimension; must match db->dimension.
 * @return 0 on success, -1 on invalid args or training failure.
 */
int db_ivfturboquant_train(GV_Database *db, const float *data, size_t count, size_t dimension);

/**
 * @brief Train PQ index with provided training data.
 *
 * @param db Database; must be PQ type.
 * @param data Contiguous floats of size count * dimension.
 * @param count Number of training vectors.
 * @param dimension Vector dimension; must match db->dimension.
 * @return 0 on success, -1 on error.
 */
int db_pq_train(GV_Database *db, const float *data, size_t count, size_t dimension);

/**
 * @brief Add a vector with multiple metadata entries to the database.
 *
 * @param db Target database; must be non-NULL.
 * @param data Pointer to an array of @p dimension floats.
 * @param dimension Number of components provided in @p data; must equal db->dimension.
 * @param metadata_keys Array of metadata keys; NULL if count is 0.
 * @param metadata_values Array of metadata values; NULL if count is 0.
 * @param metadata_count Number of metadata entries.
 * @return 0 on success, -1 on invalid arguments or allocation failure.
 */
int db_add_vector_with_rich_metadata(GV_Database *db, const float *data, size_t dimension,
                                        const char *const *metadata_keys, const char *const *metadata_values,
                                        size_t metadata_count);

/**
 * @brief Add a sparse vector to the database (sparse index only).
 *
 * @param db Target database; must be GV_INDEX_TYPE_SPARSE.
 * @param indices Dimension indices array of length nnz.
 * @param values Values array of length nnz.
 * @param nnz Number of non-zero entries.
 * @param dimension Vector dimension; must match db->dimension.
 * @param metadata_key Optional metadata key; NULL to skip.
 * @param metadata_value Optional metadata value; NULL if key is NULL.
 * @return 0 on success, -1 on error.
 */
int db_add_sparse_vector(GV_Database *db, const uint32_t *indices, const float *values,
                            size_t nnz, size_t dimension,
                            const char *metadata_key, const char *metadata_value);

/**
 * @brief Delete a vector from the database by its index (insertion order).
 *
 * @param db Target database; must be non-NULL.
 * @param vector_index Index of the vector to delete (0-based insertion order).
 * @return 0 on success, -1 on invalid arguments or vector not found.
 */
int db_delete_vector_by_index(GV_Database *db, size_t vector_index);

/** @brief db_delete_vector_by_index for a caller holding the write lock; emits no change event. */
int db_delete_vector_by_index_locked(GV_Database *db, size_t vector_index);

/**
 * @brief Update a vector in the database by its index (insertion order).
 *
 * @param db Target database; must be non-NULL.
 * @param vector_index Index of the vector to update (0-based insertion order).
 * @param new_data Pointer to an array of @p dimension floats.
 * @param dimension Number of components provided in @p new_data; must equal db->dimension.
 * @return 0 on success, -1 on invalid arguments or vector not found.
 */
int db_update_vector(GV_Database *db, size_t vector_index, const float *new_data, size_t dimension);

/** @brief db_update_vector for a caller holding the write lock (WAL + index + timestamp); emits no change event. */
int db_update_vector_locked(GV_Database *db, size_t vector_index, const float *data, size_t dimension);

/** @brief Counter bumped by every compaction that renumbers row slots; a changed value invalidates saved slot ids. */
uint64_t db_compaction_epoch(const GV_Database *db);

/** @brief 1 when the database WAL is in the failed (write-rejecting) state; takes the read lock. */
int db_wal_failed(GV_Database *db);

/**
 * @brief Toggle bulk-load mode: WAL group-commit (fsync every ~8192 records) instead
 *        of fsync-per-insert. Dramatically speeds up building a persistent index.
 *        Turning it off (or db_save/db_close) restores durable per-record fsync.
 *        No-op for in-memory databases (no WAL).
 * @param db Database.
 * @param on 1 to enable bulk load, 0 to restore per-record durability.
 */
void db_set_bulk_load(GV_Database *db, int on);

/**
 * @brief Sync the WAL every @p ms instead of per write (0 = every write durable).
 * @return 0 on success (also for in-memory databases), -1 on error.
 */
int db_set_wal_sync_period_ms(GV_Database *db, unsigned ms);

/**
 * @brief Set HNSW efConstruction at runtime (build speed/recall knob). Lower is
 *        faster to build with lower recall. No-op unless the DB uses HNSW.
 * @return 0 on success, -1 if not an HNSW database.
 */
int db_set_ef_construction(GV_Database *db, size_t ef);

/**
 * @brief Build the HNSW graph over already-inserted vectors using @p num_threads
 *        threads (0/1 = serial). Race-free batched parallel build. HNSW only.
 * @return 0 on success, -1 on error.
 */
int db_hnsw_build_parallel(GV_Database *db, size_t num_threads);

/**
 * @brief Bulk-add vectors to a fresh HNSW database and build the graph in
 *        parallel (stage into storage, then multi-threaded race-free build).
 *        Much faster than inserting one-by-one. HNSW only; requires db->count==0.
 * @return 0 on success, -1 on error.
 */
int db_add_vectors_parallel(GV_Database *db, const float *data, size_t count,
                            size_t dimension, size_t num_threads);

/**
 * @brief Attach (or detach) a CDC stream that receives insert/update/delete events.
 *
 * The database does not own the stream; the caller keeps it alive and destroys
 * it. Pass NULL to detach. Events are not emitted during WAL replay. Thread
 * safety: set this before concurrent mutations (e.g. right after db_open).
 *
 * @param db     Database.
 * @param stream CDC stream to attach, or NULL to detach.
 */
void db_set_cdc_stream(GV_Database *db, GV_CDCStream *stream);

/** @brief Return the attached CDC stream, or NULL. */
GV_CDCStream *db_get_cdc_stream(const GV_Database *db);

/**
 * @brief Attach (or detach) a webhook/change-stream manager that receives
 *        insert/update/delete events. Not owned by the database; pass NULL to
 *        detach. Events are not emitted during WAL replay.
 *
 * @param db  Database.
 * @param mgr Webhook manager to attach, or NULL to detach.
 */
void db_set_webhook_manager(GV_Database *db, GV_WebhookManager *mgr);

/** @brief Return the attached webhook manager, or NULL. */
GV_WebhookManager *db_get_webhook_manager(const GV_Database *db);

/**
 * @brief Add a vector keyed by a string id (e.g. a chunk_id).
 *
 * Inserts the vector and records string_id -> internal index in the database's
 * id map. The id is also stored in the vector's metadata under key "chunk_id".
 * @return 0 on success, -1 on error.
 */
int db_add_vector_with_id(GV_Database *db, const char *string_id,
                          const float *data, size_t dimension);

/**
 * @brief Add a vector keyed by a string id, with additional metadata pairs.
 *
 * As db_add_vector_with_id, plus n caller-supplied key/value metadata pairs.
 * @return 0 on success, -1 on error.
 */
int db_add_vector_with_id_meta(GV_Database *db, const char *string_id,
                               const float *data, size_t dimension,
                               const char *const *keys, const char *const *vals,
                               size_t n);

/**
 * @brief Insert or replace the vector keyed by @p string_id, replacing its metadata.
 *
 * The old row goes only once the new one is in, under one lock hold and one WAL sync.
 * @return 0 on success, -1 on error.
 */
int db_upsert_by_id(GV_Database *db, const char *string_id, const float *data, size_t dimension,
                    const char *const *keys, const char *const *vals, size_t n);

/**
 * @brief Resolve a string id to its internal vector index.
 * @return 0 and sets *out_index on success, -1 if not found.
 */
int db_get_index_by_id(const GV_Database *db, const char *string_id, size_t *out_index);

/**
 * @brief Reverse of db_get_index_by_id: internal index -> string id.
 * @return The id string (internal pointer, do NOT free), or NULL if not mapped.
 */
const char *db_get_id_by_index(const GV_Database *db, size_t index);

/**
 * @brief Copy the string id of @p index into @p out under the id-map lock.
 * @return 0 on success, -1 if unmapped or too long.
 */
int db_get_id_by_index_copy(const GV_Database *db, size_t index, char *out, size_t out_size);

/**
 * @brief Read a metadata value for a stored vector by index and key.
 * @return The value string (internal pointer, do NOT free), or NULL if absent.
 */
const char *db_get_metadata_value(const GV_Database *db, size_t index,
                                  const char *key);

/**
 * @brief Delete the vector identified by a string id (and remove the mapping).
 * @return 0 on success, -1 on error / not found.
 */
int db_delete_by_id(GV_Database *db, const char *string_id);

/**
 * @brief Delete every vector whose id begins with "{doc_id}:" (cascading
 *        document delete over the id map).
 * @return the number of vectors deleted, or -1 on error.
 */
int db_delete_by_doc(GV_Database *db, const char *doc_id);

/**
 * @brief Update metadata for a vector in the database by its index.
 *
 * Merges the given keys into existing vector metadata (same keys are replaced;
 * other keys are preserved).
 *
 * @param db Target database; must be non-NULL.
 * @param vector_index Index of the vector to update (0-based insertion order).
 * @param metadata_keys Array of metadata keys; NULL if count is 0.
 * @param metadata_values Array of metadata values; NULL if count is 0.
 * @param metadata_count Number of metadata entries.
 * @return 0 on success, -1 on invalid arguments or vector not found.
 */
int db_update_vector_metadata(GV_Database *db, size_t vector_index,
                                        const char *const *metadata_keys, const char *const *metadata_values,
                                        size_t metadata_count);

/** @brief db_update_vector_metadata for a caller holding the write lock. */
int db_update_vector_metadata_locked(GV_Database *db, size_t vector_index,
                                     const char *const *metadata_keys,
                                     const char *const *metadata_values, size_t metadata_count);

/**
 * @brief Save the database (tree and vectors) to a binary file.
 *
 * Saving to the database's own file also resets the WAL.
 *
 * @param db Database to persist; must be non-NULL.
 * @param filepath Output file path; if NULL, uses db->filepath.
 * @return 0 on success, -1 on invalid arguments or I/O failures.
 */
GV_NODISCARD int db_save(const GV_Database *db, const char *filepath);

/**
 * @brief Checkpoint the WAL: snapshot the database to its backing file and
 *        truncate the write-ahead log, bounding its growth.
 *
 * Equivalent to db_save(db, db->filepath) for a file-backed database. A
 * no-op-failure (returns -1) for in-memory databases (no filepath/WAL).
 *
 * @return 0 on success, -1 on error or when there is nothing to checkpoint.
 */
int db_wal_checkpoint(GV_Database *db);

/**
 * @brief Checkpoint only if the WAL has grown to at least @p threshold_bytes.
 *
 * Call periodically (or after writes) to keep the WAL bounded without a full
 * checkpoint on every mutation.
 *
 * @param db Database.
 * @param threshold_bytes WAL size (bytes) at/above which to checkpoint.
 * @return 1 if a checkpoint ran, 0 if below threshold / nothing to do, -1 on error.
 */
int db_wal_checkpoint_if_needed(GV_Database *db, size_t threshold_bytes);

/**
 * @brief Search for k nearest neighbors to a query vector.
 *
 * @param db Database to search; must be non-NULL.
 * @param query_data Query vector data array.
 * @param k Number of nearest neighbors to find.
 * @param results Output array of at least @p k elements.
 * @param distance_type Distance metric to use.
 * @return Number of neighbors found (0 to k), or -1 on error (including k == 0).
 */
GV_NODISCARD int db_search(const GV_Database *db, const float *query_data, size_t k,
                 GV_SearchResult *results, GV_DistanceType distance_type);

/**
 * @brief Like db_search but fills only id/distance; results[i].vector is always
 *        NULL and there is nothing to free.
 */
GV_NODISCARD int db_search_scored(const GV_Database *db, const float *query_data,
                 size_t k, GV_SearchResult *results, GV_DistanceType distance_type);

/**
 * @brief MVCC snapshot search: return only vectors visible at commit version @p snapshot.
 *
 * A vector is visible when it was created at/before @p snapshot and not deleted
 * as of @p snapshot. Same as db_search when no transaction ever committed.
 *
 * @return Number of visible neighbours (0 to k), or -1 on error.
 */
int db_search_at_version(const GV_Database *db, const float *query_data, size_t k,
                         GV_SearchResult *results, GV_DistanceType distance_type,
                         uint64_t snapshot);

/**
 * @brief Search for k nearest neighbors with metadata filtering.
 *
 * Only vectors matching the metadata filter (key-value pair) are considered.
 *
 * @param db Database to search; must be non-NULL.
 * @param query_data Query vector data array.
 * @param k Number of nearest neighbors to find.
 * @param results Output array of at least @p k elements.
 * @param distance_type Distance metric to use.
 * @param filter_key Metadata key to filter by; NULL to disable filtering.
 * @param filter_value Metadata value to match; NULL if filter_key is NULL.
 * @return Number of neighbors found (0 to k), or -1 on error.
 */
int db_search_filtered(const GV_Database *db, const float *query_data, size_t k,
                          GV_SearchResult *results, GV_DistanceType distance_type,
                          const char *filter_key, const char *filter_value);

/**
 * @brief Free search results returned by any db_search* function.
 *
 * Releases the GV_Vector (including its data and metadata) pointed to by each
 * result entry. Safe to call when results[i].vector is NULL. The caller is
 * still responsible for freeing the results array itself.
 *
 * @param results Array of search results; may be NULL.
 * @param count   Number of entries in the array.
 */
void gv_search_results_free(GV_SearchResult *results, size_t count);

/**
 * @brief Range search: find all vectors within a distance threshold.
 *
 * @param db Database to search; must be non-NULL.
 * @param query_data Query vector data array.
 * @param radius Maximum distance threshold (inclusive).
 * @param results Output array to store results; must be pre-allocated with sufficient capacity.
 * @param max_results Maximum number of results to return (capacity of results array).
 * @param distance_type Distance metric to use.
 * @return Number of vectors found within radius (0 to max_results), or -1 on error.
 *         If more vectors are found than max_results, returns max_results.
 */
int db_range_search(const GV_Database *db, const float *query_data, float radius,
                       GV_SearchResult *results, size_t max_results, GV_DistanceType distance_type);

/** @brief db_range_search filling only id and distance (no vector/metadata copies, nothing to free). */
int db_range_search_ids(const GV_Database *db, const float *query_data, float radius,
                        GV_SearchResult *results, size_t max_results, GV_DistanceType distance_type);

/**
 * @brief Range search with metadata filtering.
 *
 * Only vectors matching the metadata filter and within the distance threshold are returned.
 *
 * @param db Database to search; must be non-NULL.
 * @param query_data Query vector data array.
 * @param radius Maximum distance threshold (inclusive).
 * @param results Output array to store results; must be pre-allocated with sufficient capacity.
 * @param max_results Maximum number of results to return (capacity of results array).
 * @param distance_type Distance metric to use.
 * @param filter_key Metadata key to filter by; NULL to disable filtering.
 * @param filter_value Metadata value to match; NULL if filter_key is NULL.
 * @return Number of vectors found within radius (0 to max_results), or -1 on error.
 */
int db_range_search_filtered(const GV_Database *db, const float *query_data, float radius,
                                 GV_SearchResult *results, size_t max_results,
                                 GV_DistanceType distance_type,
                          const char *filter_key, const char *filter_value);

/**
 * @brief IVF-PQ search with per-query overrides.
 *
 * @param db Database to search; must be IVF-PQ.
 * @param query_data Query vector data array.
 * @param k Number of nearest neighbors to find.
 * @param results Output array of at least k elements.
 * @param distance_type Distance metric to use.
 * @param nprobe_override If >0, overrides configured nprobe (capped at nlist).
 * @param rerank_top If >0, reranks this many top PQ hits with exact L2.
 * @return Number of neighbors found (0 to k), or -1 on error.
 */
int db_search_ivfpq_opts(const GV_Database *db, const float *query_data, size_t k,
                            GV_SearchResult *results, GV_DistanceType distance_type,
                            size_t nprobe_override, size_t rerank_top);

/**
 * @brief Batch-insert multiple vectors from a contiguous float buffer.
 *
 * The vectors get no metadata.
 *
 * @param db Target database; must be non-NULL.
 * @param data Pointer to contiguous floats of size count * dimension.
 * @param count Number of vectors.
 * @param dimension Vector dimensionality (must match db->dimension).
 * @return 0 if all `count` vectors were inserted, -1 on argument error or a failed insert;
 *         vectors inserted before the failure stay in the database.
 */
int db_add_vectors(GV_Database *db, const float *data, size_t count, size_t dimension);

/**
 * @brief Batch-insert vectors with optional metadata (one key/value per vector).
 *
 * @param db Target database; must be non-NULL.
 * @param data Contiguous floats of size count * dimension.
 * @param keys Optional array of metadata keys (can be NULL).
 * @param values Optional array of metadata values (can be NULL if keys is NULL).
 * @param count Number of vectors.
 * @param dimension Vector dimensionality (must match db->dimension).
 * @return 0 on success, -1 on error (no partial rollback).
 */
int db_add_vectors_with_metadata(GV_Database *db, const float *data,
                                    const char *const *keys, const char *const *values,
                                    size_t count, size_t dimension);

typedef struct {
    const float *data;          /**< @p dimension floats. */
    size_t dimension;           /**< Must equal the database dimension. */
    const char *const *keys;    /**< @p n_meta metadata keys (NULL pairs skipped); may be NULL when n_meta == 0. */
    const char *const *values;  /**< @p n_meta metadata values parallel to @p keys. */
    size_t n_meta;              /**< Number of metadata pairs. */
} GV_BatchItem;

typedef enum {
    GV_BATCH_OK          = 0,   /**< Inserted; the slot is in out_indices. */
    GV_BATCH_EINVAL      = -1,  /**< NULL data, dimension mismatch or NULL metadata arrays. */
    GV_BATCH_ENONFINITE  = -2,  /**< Vector holds NaN or Inf. */
    GV_BATCH_ELIMIT      = -3,  /**< Resource limit (max vectors / memory) reached. */
    GV_BATCH_EINSERT     = -4,  /**< Index insert or WAL append failed. */
    GV_BATCH_EEXISTS     = -5   /**< The id already names a live row (GV_ID_INSERT). */
} GV_BatchStatus;

/** What db_add_vectors_by_id() does when an id already names a live row. */
typedef enum {
    GV_ID_ANY    = 0,   /**< Add the row; the id names the newest one, older rows stay. */
    GV_ID_INSERT = 1,   /**< Leave the row alone and report GV_BATCH_EEXISTS. */
    GV_ID_UPSERT = 2    /**< Replace the row, vector and metadata; it is kept when the new one is refused. */
} GV_IdMode;

/**
 * @brief Insert a batch of vectors with per-item metadata and per-item status.
 * @param db          Target database.
 * @param items       @p count items.
 * @param count       Number of items.
 * @param out_indices Optional; slot of each inserted item.
 * @param out_status  Optional; a GV_BatchStatus per item.
 * @return Number of items inserted, or -1 on bad arguments, operation limit or WAL fsync failure.
 */
int db_add_vectors_ex(GV_Database *db, const GV_BatchItem *items, size_t count,
                      size_t *out_indices, int *out_status);

/**
 * @brief db_add_vectors_ex() for rows with string ids.
 *
 * Each id is stored in its row's metadata as "chunk_id"; a caller's own pair of that name is dropped.
 * @param ids  @p count ids; a NULL entry adds its row without one.
 * @param mode What to do with an id already in use, earlier in this batch included.
 */
int db_add_vectors_by_id(GV_Database *db, const GV_BatchItem *items, const char *const *ids, GV_IdMode mode,
                         size_t count, size_t *out_indices, int *out_status);

/**
 * @brief Replace every row of @p db with the live rows of @p src: vectors, metadata and ids.
 *
 * The new rows go in before the old ones are deleted, so a failure leaves the old ones in place. Rows
 * added by other threads meanwhile survive; compaction must not run on @p db until this returns.
 * @return Rows copied, or -1 on error, on a dimension mismatch, or when an index type keeps no rows
 *         to read (see db_get_by_id()).
 */
int64_t db_replace_rows(GV_Database *db, const GV_Database *src);

/**
 * @brief Change the row named by @p string_id in place: its vector unless @p data is NULL, and @p n metadata pairs merged in.
 * @return 0 on success, -1 on error, when no live row has this id, or for metadata on an index type that
 *         keeps no rows (see db_get_by_id()); nothing is changed then.
 */
int db_update_by_id(GV_Database *db, const char *string_id, const float *data, size_t dimension,
                    const char *const *keys, const char *const *vals, size_t n);

/**
 * @brief db_update_by_id() for a row number: vector and metadata change together. The row's id stays.
 * @return 0 on success, -1 on error, -2 when the row is not live.
 */
int db_update_row(GV_Database *db, size_t vector_index, const float *data, size_t dimension,
                  const char *const *keys, const char *const *vals, size_t n);

/**
 * @brief Copy the row named by @p string_id under one lock hold.
 * @param out          Receives @p dimension floats.
 * @param metadata_out Optional; receives a copy to free with metadata_free().
 * @param index_out    Optional; receives the row's current slot.
 * @return 0 on success, -1 on error, -2 when no live row has this id, -3 if the metadata copy failed,
 *         -4 when the index type keeps no rows to read back (IVFPQ, IVFFLAT, IVFSQ8, IVFTURBOQUANT, PQ, SPARSE).
 */
int db_get_by_id(const GV_Database *db, const char *string_id, float *out, size_t dimension,
                 GV_Metadata **metadata_out, size_t *index_out);

/**
 * @brief Batch search for multiple queries.
 *
 * @param db Database to search; must be non-NULL.
 * @param queries Contiguous float array of size qcount * dimension.
 * @param qcount Number of queries.
 * @param k Number of neighbors per query.
 * @param results Output array sized qcount * k. Results for query i start at
 *                results[i * k].
 * @param distance_type Distance metric to use.
 * @return Total results written (qcount * k) on success, or -1 on error.
 */
int db_search_batch(const GV_Database *db, const float *queries, size_t qcount, size_t k,
                       GV_SearchResult *results, GV_DistanceType distance_type);

/**
 * @brief db_search_batch filling only id and distance; counts[i] receives the hit count of query i.
 * @return Total hits across all queries, or -1 on error. Results need no freeing.
 */
int db_search_batch_ids(const GV_Database *db, const float *queries, size_t qcount, size_t k,
                        GV_SearchResult *results, GV_DistanceType distance_type, int *counts);

/**
 * @brief Search with an advanced metadata filter expression.
 *
 * Works for every index type.
 *
 * @param db Database to search; must be non-NULL.
 * @param query_data Query vector data array.
 * @param k Number of nearest neighbors to return after filtering.
 * @param results Output array of at least @p k elements.
 * @param distance_type Distance metric to use.
 * @param filter_expr Null-terminated filter expression string; see filter_parse().
 * @return Number of neighbors found (0 to k), or -1 on error.
 */
int db_search_with_filter_expr(const GV_Database *db, const float *query_data, size_t k,
                                  GV_SearchResult *results, GV_DistanceType distance_type,
                                  const char *filter_expr);

/**
 * @brief Configure the exact search threshold for a database.
 *
 * When the number of stored vectors is less than or equal to this threshold,
 * the database may choose a brute-force exact search path instead of using
 * the index. A threshold of 0 disables automatic exact search fallback.
 *
 * @param db Database handle; must be non-NULL.
 * @param threshold New threshold value.
 */
void db_set_exact_search_threshold(GV_Database *db, size_t threshold);

/**
 * @brief Force or disable exact search regardless of collection size.
 *
 * When enabled, the database prefers brute-force exact search over indexed
 * search for supported index types. This is primarily intended for testing
 * and benchmarking exact-search behavior.
 *
 * @param db Database handle; must be non-NULL.
 * @param enabled Non-zero to force exact search, zero to use automatic logic.
 */
void db_set_force_exact_search(GV_Database *db, int enabled);

/**
 * @brief Choose whether HNSW inserts return before a background thread links them (default on).
 * @param db Database handle.
 * @param enabled Non-zero for background linking.
 */
void db_set_async_indexing(GV_Database *db, int enabled);

/**
 * @brief Link every row still awaiting its HNSW links, using all CPUs.
 * @return 0 on success, -1 on error or when some row failed to link.
 */
int db_wait_indexed(GV_Database *db);

/**
 * @brief Search sparse index with a sparse query.
 *
 * @param db Database; must be GV_INDEX_TYPE_SPARSE.
 * @param indices Query indices array.
 * @param values Query values array.
 * @param nnz Number of entries in query.
 * @param k Number of results.
 * @param results Output array of at least k elements.
 * @param distance_type GV_DISTANCE_DOT_PRODUCT or GV_DISTANCE_COSINE.
 * @return Number of results (0..k) or -1 on error.
 */
int db_search_sparse(const GV_Database *db, const uint32_t *indices, const float *values,
                        size_t nnz, size_t k, GV_SearchResult *results, GV_DistanceType distance_type);

/**
 * @brief Enable or reconfigure WAL for a database.
 *
 * If a WAL is already open, it is closed and replaced. Passing NULL disables
 * WAL logging.
 *
 * @param db Database handle; must be non-NULL.
 * @param wal_path Filesystem path for the WAL; NULL to disable WAL.
 * @return 0 on success, -1 on invalid arguments or I/O failure.
 */
int db_set_wal(GV_Database *db, const char *wal_path);

/**
 * @brief Disable WAL for the database, closing any open WAL handle.
 *
 * @param db Database handle; must be non-NULL.
 */
void db_disable_wal(GV_Database *db);

/**
 * @brief Dump the current WAL contents in human-readable form.
 *
 * @param db Database handle; must be non-NULL and have WAL enabled.
 * @param out Output stream (e.g., stdout); must be non-NULL.
 * @return 0 on success, -1 on error or if WAL is disabled.
 */
int db_wal_dump(const GV_Database *db, FILE *out);

/**
 * @brief Apply one committed serialized WAL record to the database (and append to local WAL).
 */
int db_apply_wal_record(GV_Database *db, const uint8_t *record, size_t len);

/**
 * @brief Return the WAL file path, or NULL if WAL is disabled.
 */
const char *db_wal_path(const GV_Database *db);

/**
 * @brief Start background compaction thread.
 *
 * The compaction thread periodically:
 * - Removes deleted vectors from SoA storage
 * - Rebuilds indexes to remove gaps
 * - Compacts WAL when it grows too large
 *
 * @param db Database instance; must be non-NULL.
 * @return 0 on success, -1 on error.
 */
int db_start_background_compaction(GV_Database *db);

/**
 * @brief Stop background compaction thread.
 *
 * This function waits for the compaction thread to finish its current operation
 * and then stops it gracefully.
 *
 * @param db Database instance; must be non-NULL.
 */
void db_stop_background_compaction(GV_Database *db);

/**
 * @brief Manually trigger compaction (runs synchronously).
 *
 * Reads and writes go on meanwhile and are excluded only for the final swap. It needs memory for one more copy of the
 * rows that stay, with their index and metadata, plus the rows written meanwhile.
 *
 * @param db Database instance; must be non-NULL.
 * @return 0 on success, -1 on error.
 */
int db_compact(GV_Database *db);

/** @brief Enable the value store, backing it with a log at @p path. @return 0 on success, -1 on error. */
int db_value_store_enable(GV_Database *db, const char *path);
/** @brief Put/replace a value for @p key. @return 0 on success, -1 on error or if not enabled. */
int db_value_store_put(GV_Database *db, uint64_t key, const void *value, size_t len);
/** @brief Get the value for @p key (caller frees *value_out). @return 0 on success, -1 otherwise. */
int db_value_store_get(GV_Database *db, uint64_t key, void **value_out, size_t *len_out);
/** @brief Delete @p key. @return 0 if removed, -1 otherwise. */
int db_value_store_delete(GV_Database *db, uint64_t key);
/** @brief Garbage-collect the value store's log. @return 0 on success, -1 otherwise. */
int db_value_store_gc(GV_Database *db);

void db_set_commit_stamp(uint64_t stamp);

void db_set_wal_suppress(int on);

/**
 * @brief Compact and checkpoint now, whatever the share of deleted rows; takes the locks it needs itself.
 * @return 0 on success (including nothing to compact), -1 on error or for an index type that cannot be compacted.
 */
int db_compact_now(GV_Database *db);

/** @brief 1 when db_compact_now can reclaim tombstones for this index type. */
int db_compact_supported(const GV_Database *db);

/**
 * @brief Set compaction interval in seconds.
 *
 * @param db Database instance; must be non-NULL.
 * @param interval_sec Compaction interval in seconds (default: 300).
 */
void db_set_compaction_interval(GV_Database *db, size_t interval_sec);

/**
 * @brief Set WAL compaction threshold in bytes.
 *
 * @param db Database instance; must be non-NULL.
 * @param threshold_bytes WAL size threshold for compaction (default: 10MB).
 */
void db_set_wal_compaction_threshold(GV_Database *db, size_t threshold_bytes);

/**
 * @brief Set deleted vector ratio threshold for triggering compaction.
 *
 * Compaction is triggered when the ratio of deleted vectors exceeds this threshold.
 *
 * @param db Database instance; must be non-NULL.
 * @param ratio Threshold ratio (0.0 to 1.0, default: 0.1).
 */
void db_set_deleted_ratio_threshold(GV_Database *db, double ratio);

/**
 * @brief Set resource limits for the database.
 *
 * @param db Database instance; must be non-NULL.
 * @param limits Resource limits structure; must be non-NULL.
 * @return 0 on success, -1 on error.
 */
int db_set_resource_limits(GV_Database *db, const GV_ResourceLimits *limits);

/**
 * @brief Get current resource limits.
 *
 * @param db Database instance; must be non-NULL.
 * @param limits Output structure to fill; must be non-NULL.
 */
void db_get_resource_limits(const GV_Database *db, GV_ResourceLimits *limits);

/**
 * @brief Check whether an operation would exceed configured resource limits.
 *
 * @return 0 if within limits, -1 if a limit would be exceeded.
 */
int db_check_resource_limits(GV_Database *db, size_t additional_vectors,
                             size_t additional_memory);

/**
 * @brief Get current estimated memory usage in bytes.
 *
 * @param db Database instance; must be non-NULL.
 * @return Current memory usage in bytes.
 */
size_t db_get_memory_usage(const GV_Database *db);

/**
 * @brief Get current number of concurrent operations.
 *
 * @param db Database instance; must be non-NULL.
 * @return Current number of concurrent operations.
 */
size_t db_get_concurrent_operations(const GV_Database *db);

/**
 * @brief Get detailed statistics for the database.
 *
 * @param db Database instance; must be non-NULL.
 * @param out Output structure to fill; must be non-NULL.
 * @return 0 on success, -1 on error.
 */
int db_get_detailed_stats(const GV_Database *db, GV_DetailedStats *out);

/**
 * @brief Free resources allocated by db_get_detailed_stats().
 *
 * @param stats Detailed stats structure to free.
 */
void db_free_detailed_stats(GV_DetailedStats *stats);

/**
 * @brief Perform health check on the database.
 *
 * Checks database integrity, index consistency, and resource usage.
 *
 * @param db Database instance; must be non-NULL.
 * @return 0 if healthy, -1 if degraded, -2 if unhealthy.
 */
int db_health_check(const GV_Database *db);

/**
 * @brief Record latency for an operation.
 *
 * @param db Database instance; must be non-NULL.
 * @param latency_us Latency in microseconds.
 * @param is_insert 1 for insert operations, 0 for search operations.
 */
void db_record_latency(GV_Database *db, uint64_t latency_us, int is_insert);

/**
 * @brief Copy one latency histogram without locking; the caller frees its arrays with gv_free().
 * @param is_insert 1 for the insert histogram, 0 for the search histogram.
 * @return 0 on success, -1 on error.
 */
int db_latency_snapshot(const GV_Database *db, int is_insert, GV_LatencyHistogram *out);

/**
 * @brief Record recall for a search operation.
 *
 * @param db Database instance; must be non-NULL.
 * @param recall Recall value (0.0 to 1.0).
 */
void db_record_recall(GV_Database *db, double recall);

/**
 * @brief Number of storage slots, including deleted vectors.
 *
 * @param db Database instance; must be non-NULL.
 * @return Number of slots.
 */
size_t database_count(const GV_Database *db);

/** @brief Number of vectors that are not deleted. */
size_t database_live_count(const GV_Database *db);

/** @brief 1 if slot @p index is deleted, 0 if live, -1 if out of range. */
int database_is_deleted(const GV_Database *db, size_t index);

/**
 * @brief Get the dimension of vectors in the database.
 *
 * @param db Database instance; must be non-NULL.
 * @return Vector dimension.
 */
size_t database_dimension(const GV_Database *db);

/**
 * @brief Get a pointer to the vector data at the given index.
 *
 * @param db Database instance; must be non-NULL.
 * @param index Vector index; must be < count.
 * @return Pointer to vector data, or NULL on invalid index.
 */
const float *database_get_vector(const GV_Database *db, size_t index);

/**
 * @brief Copy vector @p index and optionally its metadata under the read lock.
 * @param out Buffer of @p out_dim floats; @p out_dim must equal the database dimension.
 * @param metadata_out Optional; receives a deep copy freed with metadata_free().
 * @return 0 on success, -1 on bad arguments, -2 if deleted, -3 if the metadata copy failed.
 */
int db_get_vector_copy(const GV_Database *db, size_t index, float *out, size_t out_dim,
                       GV_Metadata **metadata_out);

/**
 * @brief Upsert a vector: update if index exists, insert if index == count.
 *
 * @param db Target database; must be non-NULL.
 * @param vector_index Index to upsert at. If < count, updates. If == count, inserts.
 * @param data Pointer to an array of @p dimension floats.
 * @param dimension Number of components; must equal db->dimension.
 * @return 0 on success, -1 on error.
 */
int db_upsert(GV_Database *db, size_t vector_index, const float *data, size_t dimension);

/**
 * @brief Upsert a vector with metadata.
 *
 * @param db Target database; must be non-NULL.
 * @param vector_index Index to upsert at.
 * @param data Pointer to an array of @p dimension floats.
 * @param dimension Number of components; must equal db->dimension.
 * @param metadata_keys Array of metadata keys.
 * @param metadata_values Array of metadata values.
 * @param metadata_count Number of metadata entries.
 * @return 0 on success, -1 on error.
 */
int db_upsert_with_metadata(GV_Database *db, size_t vector_index,
                                const float *data, size_t dimension,
                                const char *const *metadata_keys,
                                const char *const *metadata_values,
                                size_t metadata_count);

/**
 * @brief Delete multiple vectors by their indices.
 *
 * @param db Target database; must be non-NULL.
 * @param indices Array of vector indices to delete.
 * @param count Number of indices.
 * @return Number of vectors successfully deleted, or -1 on error.
 */
int db_delete_vectors(GV_Database *db, const size_t *indices, size_t count);

/**
 * @brief Scroll result entry for pagination.
 */
typedef struct {
    size_t index;              /**< Vector index in the database. */
    const float *data;         /**< Pointer to vector data (valid until next DB mutation). */
    size_t dimension;          /**< Vector dimension. */
    GV_Metadata *metadata;     /**< Metadata linked list (caller must NOT free). */
} GV_ScrollResult;

/**
 * @brief Scroll through vectors with offset-based pagination.
 *
 * Returns vectors starting from @p offset, up to @p limit entries.
 * Deleted vectors are skipped.
 *
 * @param db Database to scroll; must be non-NULL.
 * @param offset Starting position (0-based, counts non-deleted vectors).
 * @param limit Maximum number of results to return.
 * @param results Output array of at least @p limit elements.
 * @return Number of results returned (0 to limit), or -1 on error.
 */
int db_scroll(const GV_Database *db, size_t offset, size_t limit,
                 GV_ScrollResult *results);

/**
 * @brief Search with per-query parameter overrides.
 *
 * Allows overriding HNSW ef_search or IVF nprobe at query time.
 */
typedef struct {
    size_t ef_search;    /**< HNSW ef_search override (0 = use default). */
    size_t nprobe;       /**< IVF nprobe override (0 = use default). */
    size_t rerank_top;   /**< Number of PQ candidates to rerank with exact distance_compute(0 = disable). */
} GV_SearchParams;

/**
 * @brief Search with dynamic per-query parameters.
 *
 * @param db Database to search; must be non-NULL.
 * @param query_data Query vector data array.
 * @param k Number of nearest neighbors to find.
 * @param results Output array of at least @p k elements.
 * @param distance_type Distance metric to use.
 * @param params Per-query parameter overrides; NULL to use defaults.
 * @return Number of neighbors found (0 to k), or -1 on error.
 */
int db_search_with_params(const GV_Database *db, const float *query_data, size_t k,
                              GV_SearchResult *results, GV_DistanceType distance_type,
                              const GV_SearchParams *params);

/**
 * @brief Export database vectors and metadata to NDJSON file.
 *
 * Each line is a JSON object: {"index":0,"vector":[1.0,2.0,...],"metadata":{"key":"val"}}
 *
 * @param db Database to export; must be non-NULL.
 * @param filepath Output file path.
 * @return Number of vectors exported, or -1 on error.
 */
int db_export_json(const GV_Database *db, const char *filepath);

/**
 * @brief Import vectors, ids and metadata from an NDJSON file, as db_import_jsonl() does.
 * @param db Database to import into; must be non-NULL.
 * @param filepath Input NDJSON file path.
 * @return Number of vectors imported, or -1 on error.
 */
int db_import_json(GV_Database *db, const char *filepath);

#ifdef __cplusplus
}
#endif

#endif
