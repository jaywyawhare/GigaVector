"""Internal: CFFI bindings to libGigaVector.so."""
from __future__ import annotations

import os
import sys
import zlib
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cffi import FFI as FFIType

CDEF = """
typedef long long time_t;

typedef struct GV_AllocStats {
    size_t   live_bytes;
    size_t   peak_bytes;
    size_t   total_bytes;
    uint64_t alloc_count;
    uint64_t free_count;
    uint64_t realloc_count;
} GV_AllocStats;
void gv_alloc_stats(GV_AllocStats *out);
int gv_alloc_stats_enabled(void);

typedef enum { GV_INDEX_TYPE_KDTREE = 0, GV_INDEX_TYPE_HNSW = 1, GV_INDEX_TYPE_IVFPQ = 2, GV_INDEX_TYPE_SPARSE = 3, GV_INDEX_TYPE_FLAT = 4, GV_INDEX_TYPE_IVFFLAT = 5, GV_INDEX_TYPE_PQ = 6, GV_INDEX_TYPE_LSH = 7, GV_INDEX_TYPE_IVFSQ8 = 8, GV_INDEX_TYPE_IVFTURBOQUANT = 9, GV_INDEX_TYPE_DISKANN = 10, GV_INDEX_TYPE_IVFDISK = 11, GV_INDEX_TYPE_RABITQ = 12 } GV_IndexType;
typedef enum { GV_DISTANCE_EUCLIDEAN = 0, GV_DISTANCE_COSINE = 1, GV_DISTANCE_DOT_PRODUCT = 2, GV_DISTANCE_MANHATTAN = 3, GV_DISTANCE_HAMMING = 4, GV_DISTANCE_JACCARD = 5 } GV_DistanceType;

typedef struct {
    uint32_t index;
    float value;
} GV_SparseEntry;

typedef struct GV_SparseVector {
    size_t dimension;
    size_t nnz;
    GV_SparseEntry *entries;
    void *metadata; /* GV_Metadata* */
} GV_SparseVector;

typedef struct {
    size_t M;
    size_t efConstruction;
    size_t efSearch;
    size_t maxLevel;
    int use_binary_quant;
    size_t quant_rerank;
    int use_acorn;
    size_t acorn_hops;
    GV_DistanceType distance_type;
} GV_HNSWConfig;

typedef struct {
    uint8_t bits;
    int per_dimension;
} GV_ScalarQuantConfig;

typedef struct {
    size_t nlist;
    size_t m;
    uint8_t nbits;
    size_t nprobe;
    size_t train_iters;
    size_t default_rerank;
    int use_cosine;
    int use_scalar_quant;
    GV_ScalarQuantConfig scalar_quant_config;
    float oversampling_factor;
    int use_opq;
} GV_IVFPQConfig;

typedef struct {
    size_t nlist;
    size_t nprobe;
    size_t train_iters;
    int use_cosine;
} GV_IVFFlatConfig;

typedef struct {
    size_t nlist;
    size_t nprobe;
    size_t train_iters;
    size_t cache_size_mb;
    size_t sector_size;
    size_t max_list_bytes;
    size_t head_wal_checkpoint_bytes;
    size_t head_checkpoint_interval_sec;
    float head_ratio;
    float border_ratio;
    int use_hnsw_head;
    int use_sq8;
    const char *data_dir;
} GV_IVFDiskConfig;

typedef struct {
    size_t nlist;
    size_t nprobe;
    size_t train_iters;
    int use_cosine;
    int per_dimension;
    size_t default_rerank;
} GV_IVFSQ8Config;

typedef enum {
    GV_TURBOQUANT_ROTATION_AUTO = 0,
    GV_TURBOQUANT_ROTATION_FHWT = 1,
    GV_TURBOQUANT_ROTATION_QR = 2
} GV_TurboQuantRotation;

typedef struct {
    uint8_t bits;
    size_t projections;
    uint64_t seed;
    int use_qjl;
    GV_TurboQuantRotation rotation;
} GV_TurboQuantConfig;

typedef struct {
    size_t nlist;
    size_t nprobe;
    size_t train_iters;
    int use_cosine;
    size_t default_rerank;
    GV_TurboQuantConfig turbo;
} GV_IVFTurboQuantConfig;

typedef struct {
    size_t m;
    uint8_t nbits;
    size_t train_iters;
    int use_opq;
} GV_PQConfig;

typedef struct {
    size_t num_tables;
    size_t num_hash_bits;
    uint64_t seed;
    float bucket_width;
} GV_LSHConfig;

typedef struct GV_Metadata {
    char *key;
    char *value;
    struct GV_Metadata *next;
} GV_Metadata;

typedef struct {
    size_t dimension;
    float *data;
    GV_Metadata *metadata;
} GV_Vector;

typedef struct GV_KDNode {
    size_t vector_index;
    size_t axis;
    struct GV_KDNode *left;
    struct GV_KDNode *right;
} GV_KDNode;

/* Opaque: Python reads database properties only through accessor functions
   (gv_database_dimension, gv_database_index_type, ...), never struct fields. */
typedef struct GV_Database GV_Database;

typedef struct {
    uint64_t total_inserts;
    uint64_t total_queries;
    uint64_t total_range_queries;
    uint64_t total_wal_records;
} GV_DBStats;

typedef struct {
    const GV_Vector *vector;
    const GV_SparseVector *sparse_vector;
    int is_sparse;
    float distance;
    size_t id;
} GV_SearchResult;

GV_Database *gv_db_open(const char *filepath, size_t dimension, GV_IndexType index_type);
GV_Database *gv_db_open_with_hnsw_config(const char *filepath, size_t dimension, GV_IndexType index_type, const GV_HNSWConfig *hnsw_config);
GV_Database *gv_db_open_with_ivfpq_config(const char *filepath, size_t dimension, GV_IndexType index_type, const GV_IVFPQConfig *ivfpq_config);
GV_Database *gv_db_open_with_ivfflat_config(const char *filepath, size_t dimension, GV_IndexType index_type, const GV_IVFFlatConfig *config);
GV_Database *gv_db_open_with_ivfdisk_config(const char *filepath, size_t dimension, GV_IndexType index_type, const GV_IVFDiskConfig *config);
GV_Database *gv_db_open_with_ivfsq8_config(const char *filepath, size_t dimension, GV_IndexType index_type, const GV_IVFSQ8Config *config);
GV_Database *gv_db_open_with_ivfturboquant_config(const char *filepath, size_t dimension, GV_IndexType index_type, const GV_IVFTurboQuantConfig *config);
GV_Database *gv_db_open_with_pq_config(const char *filepath, size_t dimension, GV_IndexType index_type, const GV_PQConfig *config);
GV_Database *gv_db_open_with_lsh_config(const char *filepath, size_t dimension, GV_IndexType index_type, const GV_LSHConfig *config);
GV_Database *gv_db_open_from_memory(const void *data, size_t size,
                                    size_t dimension, GV_IndexType index_type);
GV_Database *gv_db_open_mmap(const char *filepath, size_t dimension, GV_IndexType index_type);
GV_IndexType gv_index_suggest(size_t dimension, size_t expected_count);
size_t gv_index_suggest_bytes_per_vector(size_t dimension, size_t metadata_bytes_per_vector);
GV_IndexType gv_index_suggest_with_budget(size_t dimension, size_t expected_count,
                                          size_t max_memory_bytes, size_t bytes_per_vector);
void gv_db_get_stats(const GV_Database *db, GV_DBStats *out);
void gv_db_set_cosine_normalized(GV_Database *db, int enabled);
void gv_db_close(GV_Database *db);

int gv_db_add_vector(GV_Database *db, const float *data, size_t dimension);
int gv_db_add_vector_with_metadata(GV_Database *db, const float *data, size_t dimension,
                                    const char *metadata_key, const char *metadata_value);
int gv_db_add_vector_with_rich_metadata(GV_Database *db, const float *data, size_t dimension,
                                        const char *const *metadata_keys, const char *const *metadata_values,
                                        size_t metadata_count);
int gv_db_delete_vector_by_index(GV_Database *db, size_t vector_index);
int gv_db_update_vector(GV_Database *db, size_t vector_index, const float *new_data, size_t dimension);
int gv_db_update_vector_metadata(GV_Database *db, size_t vector_index,
                                        const char *const *metadata_keys, const char *const *metadata_values,
                                        size_t metadata_count);
int gv_db_save(const GV_Database *db, const char *filepath);
typedef struct GV_DBTxn GV_DBTxn;
GV_DBTxn *gv_db_begin(GV_Database *db);
int gv_db_txn_add_vector(GV_DBTxn *txn, const float *data, size_t dimension);
int gv_db_txn_delete(GV_DBTxn *txn, size_t vector_index);
int gv_db_txn_search(GV_DBTxn *txn, const float *query, size_t k, GV_SearchResult *results, GV_DistanceType metric);
int gv_db_commit(GV_DBTxn *txn);
int gv_db_rollback(GV_DBTxn *txn);
uint64_t gv_db_txn_gc(GV_Database *db, uint64_t safe_below);
/* WiscKey value store (opt-in key -> value separation) */
int gv_db_value_store_enable(GV_Database *db, const char *path);
int gv_db_value_store_put(GV_Database *db, uint64_t key, const void *value, size_t len);
int gv_db_value_store_get(GV_Database *db, uint64_t key, void **value_out, size_t *len_out);
int gv_db_value_store_delete(GV_Database *db, uint64_t key);
int gv_db_value_store_gc(GV_Database *db);
/* Access-aware storage tiers */
int gv_db_set_access_tiering_policy(GV_Database *db, uint64_t access_recency_window_sec, uint32_t hot_min_access_count);
int gv_db_record_vector_access(GV_Database *db, size_t vec_id);
int gv_db_warmup(GV_Database *db);
double gv_db_evaluate_recall(const GV_Database *db, const float *queries, size_t nq, size_t dim, size_t k, GV_DistanceType metric);
typedef struct { size_t imported; size_t skipped; size_t errors; } GV_ImportReport;
int gv_db_import_csv(GV_Database *db, const char *path, char delimiter, int has_header, int id_column, GV_ImportReport *out);
int gv_db_import_jsonl(GV_Database *db, const char *path, GV_ImportReport *out);
int gv_db_ivfpq_train(GV_Database *db, const float *data, size_t count, size_t dimension);
int gv_db_ivfflat_train(GV_Database *db, const float *data, size_t count, size_t dimension);
int gv_db_ivfdisk_train(GV_Database *db, const float *data, size_t count, size_t dimension);
int gv_db_ivfsq8_train(GV_Database *db, const float *data, size_t count, size_t dimension);
int gv_db_ivfturboquant_train(GV_Database *db, const float *data, size_t count, size_t dimension);
int gv_db_pq_train(GV_Database *db, const float *data, size_t count, size_t dimension);
int gv_db_add_vectors(GV_Database *db, const float *data, size_t count, size_t dimension);
int gv_db_add_vectors_with_metadata(GV_Database *db, const float *data,
                                    const char *const *keys, const char *const *values,
                                    size_t count, size_t dimension);

int gv_db_search(const GV_Database *db, const float *query_data, size_t k,
                 GV_SearchResult *results, GV_DistanceType distance_type);
int gv_db_search_filtered(const GV_Database *db, const float *query_data, size_t k,
                          GV_SearchResult *results, GV_DistanceType distance_type,
                          const char *filter_key, const char *filter_value);
int gv_db_search_batch(const GV_Database *db, const float *queries, size_t qcount, size_t k,
                       GV_SearchResult *results, GV_DistanceType distance_type);
int gv_db_search_with_filter_expr(const GV_Database *db, const float *query_data, size_t k,
                                   GV_SearchResult *results, GV_DistanceType distance_type,
                                   const char *filter_expr);
int gv_db_ab_test_start(GV_Database *db, const char *name, int type_b, float split);
int gv_db_ab_test_search(GV_Database *db, const float *query, size_t k,
                         GV_SearchResult *results, GV_DistanceType distance_type);
int gv_db_ab_test_report(const GV_Database *db, char *buf, size_t len);
void gv_db_ab_test_stop(GV_Database *db);
int gv_db_search_ivfpq_opts(const GV_Database *db, const float *query_data, size_t k,
                  GV_SearchResult *results, GV_DistanceType distance_type,
                  size_t nprobe_override, size_t rerank_top);
void gv_db_set_exact_search_threshold(GV_Database *db, size_t threshold);
void gv_db_set_force_exact_search(GV_Database *db, int enabled);
int gv_db_add_sparse_vector(GV_Database *db, const uint32_t *indices, const float *values,
                            size_t nnz, size_t dimension,
                            const char *metadata_key, const char *metadata_value);
int gv_db_search_sparse(const GV_Database *db, const uint32_t *indices, const float *values,
                        size_t nnz, size_t k, GV_SearchResult *results, GV_DistanceType distance_type);
int gv_db_range_search(const GV_Database *db, const float *query_data, float radius,
                       GV_SearchResult *results, size_t max_results, GV_DistanceType distance_type);
int gv_db_range_search_filtered(const GV_Database *db, const float *query_data, float radius,
                                 GV_SearchResult *results, size_t max_results,
                                 GV_DistanceType distance_type,
                                 const char *filter_key, const char *filter_value);
void gv_search_results_free(GV_SearchResult *results, size_t count);
size_t gv_search_results_pack(const GV_SearchResult *results, size_t count, size_t dimension,
                              float *vectors, int *pairs, char *text, size_t text_cap);

// Vector creation and metadata management
GV_Vector *gv_vector_create_from_data(size_t dimension, const float *data);
int gv_vector_set_metadata(GV_Vector *vector, const char *key, const char *value);
void gv_vector_destroy(GV_Vector *vector);

// Posting list (on-disk larger-than-RAM partitions)
typedef struct GV_PostingCatalog GV_PostingCatalog;

typedef struct {
    uint64_t vector_id;
    uint32_t version;
    uint64_t commit_ts;
    uint8_t flags;
    uint8_t payload_type;
    size_t dimension;
    const float *data;
    const uint8_t *codes;
    size_t code_len;
} GV_PostingEntry;

typedef struct {
    uint64_t vector_id;
    uint32_t version;
    uint64_t commit_ts;
    uint8_t flags;
    const float *data;
    const uint8_t *codes;
} GV_PostingWriteEntry;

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

typedef struct {
    int payload_type;
    uint32_t pq_m;
    const float *pq_codebook;
} GV_PostingSegmentParams;

#define GV_POSTING_PAYLOAD_FLOAT 0
#define GV_POSTING_PAYLOAD_SQ8 1
#define GV_POSTING_PAYLOAD_PQ 2

#define GV_POSTING_FLAG_DELETED 0x01u

GV_PostingCatalog *gv_posting_catalog_open(const char *base_dir, size_t sector_size);
void gv_posting_catalog_close(GV_PostingCatalog *cat);
void gv_posting_catalog_set_cache_mb(GV_PostingCatalog *cat, size_t cache_size_mb);
void gv_posting_catalog_get_cache_stats(const GV_PostingCatalog *cat, GV_PostingCacheStats *out);
void gv_posting_catalog_set_auto_live_count(GV_PostingCatalog *cat, int enabled);
int gv_posting_catalog_get_auto_live_count(const GV_PostingCatalog *cat);
uint32_t gv_posting_catalog_segment_live_count(const GV_PostingCatalog *cat,
                                               uint64_t head_id, uint64_t sequence);
size_t gv_posting_catalog_segment_count(const GV_PostingCatalog *cat);
size_t gv_posting_catalog_head_live_count(GV_PostingCatalog *cat, uint64_t head_id);
int gv_posting_catalog_reconcile_live_counts(GV_PostingCatalog *cat);
int gv_posting_catalog_append_segment(GV_PostingCatalog *cat, uint64_t head_id,
                                      const GV_PostingWriteEntry *entries,
                                      size_t entry_count, size_t dimension);
int gv_posting_catalog_append_segment_ex(GV_PostingCatalog *cat, uint64_t head_id,
                                         const GV_PostingWriteEntry *entries,
                                         size_t entry_count, size_t dimension,
                                         const GV_PostingSegmentParams *params);
int gv_posting_catalog_materialize_head(GV_PostingCatalog *cat, uint64_t head_id,
                                        GV_PostingHeadView *out);
void gv_posting_head_view_free(GV_PostingHeadView *out);

// Resource limits
typedef struct {
    size_t max_memory_bytes;
    size_t max_vectors;
    size_t max_concurrent_operations;
} GV_ResourceLimits;

int gv_db_set_resource_limits(GV_Database *db, const GV_ResourceLimits *limits);
void gv_db_get_resource_limits(const GV_Database *db, GV_ResourceLimits *limits);
size_t gv_db_get_memory_usage(const GV_Database *db);
size_t gv_db_get_concurrent_operations(const GV_Database *db);

// Compaction functions
int gv_db_start_background_compaction(GV_Database *db);
void gv_db_stop_background_compaction(GV_Database *db);
int gv_db_compact(GV_Database *db);
void gv_db_set_compaction_interval(GV_Database *db, size_t interval_sec);
void gv_db_set_wal_compaction_threshold(GV_Database *db, size_t threshold_bytes);
void gv_db_set_deleted_ratio_threshold(GV_Database *db, double ratio);

// Observability structures
typedef struct {
    uint64_t *buckets;
    size_t bucket_count;
    double *bucket_boundaries;
    uint64_t total_samples;
    uint64_t sum_latency_us;
} GV_LatencyHistogram;

typedef struct {
    size_t soa_storage_bytes;
    size_t index_bytes;
    size_t metadata_index_bytes;
    size_t wal_bytes;
    size_t total_bytes;
} GV_MemoryBreakdown;

typedef struct {
    uint64_t total_queries;
    double avg_recall;
    double min_recall;
    double max_recall;
} GV_RecallMetrics;

typedef struct {
    GV_DBStats basic_stats;
    GV_LatencyHistogram insert_latency;
    GV_LatencyHistogram search_latency;
    double queries_per_second;
    double inserts_per_second;
    uint64_t last_qps_update_time;
    GV_MemoryBreakdown memory;
    GV_RecallMetrics recall;
    int health_status;
    size_t deleted_vector_count;
    double deleted_ratio;
} GV_DetailedStats;

// Observability functions
int gv_db_get_detailed_stats(const GV_Database *db, GV_DetailedStats *out);
void gv_db_free_detailed_stats(GV_DetailedStats *stats);
int gv_db_health_check(const GV_Database *db);
void gv_db_record_latency(GV_Database *db, uint64_t latency_us, int is_insert);
void gv_db_record_recall(GV_Database *db, double recall);

// LLM types
typedef enum { GV_LLM_PROVIDER_OPENAI = 0, GV_LLM_PROVIDER_ANTHROPIC = 1, GV_LLM_PROVIDER_GOOGLE = 2, GV_LLM_PROVIDER_CUSTOM = 3 } GV_LLMProvider;

typedef struct {
    GV_LLMProvider provider;
    char *api_key;
    char *model;
    char *base_url;
    double temperature;
    int max_tokens;
    int timeout_seconds;
    char *custom_prompt;
} GV_LLMConfig;

typedef struct {
    char *role;
    char *content;
} GV_LLMMessage;

typedef struct {
    char *content;
    int finish_reason;
    int input_tokens;
    int output_tokens;
    int cache_read_tokens;
    int cache_write_tokens;
    int cache_write_5m_tokens;
    int cache_write_1h_tokens;
    int token_count;
} GV_LLMResponse;

typedef struct GV_LLM GV_LLM;

// LLM functions
GV_LLM *gv_llm_create(const GV_LLMConfig *config);
void gv_llm_destroy(GV_LLM *llm);
int gv_llm_generate_response(GV_LLM *llm, const GV_LLMMessage *messages, size_t message_count, const char *response_format, GV_LLMResponse *response);
void gv_llm_response_free(GV_LLMResponse *response);
void gv_llm_message_free(GV_LLMMessage *message);
void gv_llm_messages_free(GV_LLMMessage *messages, size_t count);

// Embedding service types
typedef enum { GV_EMBEDDING_PROVIDER_OPENAI = 0, GV_EMBEDDING_PROVIDER_HUGGINGFACE = 1, GV_EMBEDDING_PROVIDER_CUSTOM = 2, GV_EMBEDDING_PROVIDER_NONE = 3, GV_EMBEDDING_PROVIDER_GOOGLE = 4 } GV_EmbeddingProvider;

typedef struct {
    GV_EmbeddingProvider provider;
    char *api_key;
    char *model;
    char *base_url;
    size_t embedding_dimension;
    size_t batch_size;
    int enable_cache;
    size_t cache_size;
    int timeout_seconds;
    char *huggingface_model_path;
} GV_EmbeddingConfig;

typedef struct GV_EmbeddingService GV_EmbeddingService;
typedef struct GV_EmbeddingCache GV_EmbeddingCache;

// Embedding service functions
GV_EmbeddingService *gv_embedding_service_create(const GV_EmbeddingConfig *config);
void gv_embedding_service_destroy(GV_EmbeddingService *service);
int gv_embedding_generate(GV_EmbeddingService *service, const char *text, size_t *embedding_dim, float **embedding);
int gv_embedding_generate_batch(GV_EmbeddingService *service, const char **texts, size_t text_count, size_t **embedding_dims, float ***embeddings);
GV_EmbeddingConfig gv_embedding_config_default(void);
void gv_embedding_config_free(GV_EmbeddingConfig *config);
GV_EmbeddingCache *gv_embedding_cache_create(size_t max_size);
void gv_embedding_cache_destroy(GV_EmbeddingCache *cache);
int gv_embedding_cache_get_copy(GV_EmbeddingCache *cache, const char *text, size_t *embedding_dim, float **embedding);
int gv_embedding_cache_put(GV_EmbeddingCache *cache, const char *text, size_t embedding_dim, const float *embedding);
void gv_embedding_cache_clear(GV_EmbeddingCache *cache);
void gv_embedding_cache_stats(GV_EmbeddingCache *cache, size_t *size, uint64_t *hits, uint64_t *misses);

// Context graph types
typedef enum { GV_ENTITY_TYPE_PERSON = 0, GV_ENTITY_TYPE_ORGANIZATION = 1, GV_ENTITY_TYPE_LOCATION = 2, GV_ENTITY_TYPE_EVENT = 3, GV_ENTITY_TYPE_OBJECT = 4, GV_ENTITY_TYPE_CONCEPT = 5, GV_ENTITY_TYPE_USER = 6 } GV_EntityType;

typedef struct {
    char *entity_id;
    char *name;
    GV_EntityType entity_type;
    float *embedding;
    size_t embedding_dim;
    time_t created;
    time_t updated;
    uint64_t mentions;
    char *user_id;
    char *agent_id;
    char *run_id;
} GV_GraphEntity;

typedef struct {
    char *relationship_id;
    char *source_entity_id;
    char *destination_entity_id;
    char *relationship_type;
    time_t created;
    time_t updated;
    uint64_t mentions;
} GV_GraphRelationship;

typedef struct {
    char *source_name;
    char *relationship_type;
    char *destination_name;
    float similarity;
} GV_GraphQueryResult;

typedef struct GV_ContextGraph GV_ContextGraph;

typedef float *(*GV_EmbeddingCallback)(const char *text, size_t *embedding_dim, void *user_data);

typedef struct {
    void *llm;
    void *embedding_service;
    double similarity_threshold;
    int enable_entity_extraction;
    int enable_relationship_extraction;
    size_t max_traversal_depth;
    size_t max_results;
    GV_EmbeddingCallback embedding_callback;
    void *embedding_user_data;
    size_t embedding_dimension;
} GV_ContextGraphConfig;

// Context graph functions
GV_ContextGraph *gv_context_graph_create(const GV_ContextGraphConfig *config);
void gv_context_graph_destroy(GV_ContextGraph *graph);
int gv_context_graph_extract(GV_ContextGraph *graph, const char *text, const char *user_id, const char *agent_id, const char *run_id, GV_GraphEntity **entities, size_t *entity_count, GV_GraphRelationship **relationships, size_t *relationship_count);
int gv_context_graph_add_entities(GV_ContextGraph *graph, const GV_GraphEntity *entities, size_t entity_count);
int gv_context_graph_add_relationships(GV_ContextGraph *graph, const GV_GraphRelationship *relationships, size_t relationship_count);
int gv_context_graph_search(GV_ContextGraph *graph, const float *query_embedding, size_t embedding_dim, const char *user_id, const char *agent_id, const char *run_id, GV_GraphQueryResult *results, size_t max_results);
int gv_context_graph_get_related(GV_ContextGraph *graph, const char *entity_id, size_t max_depth, GV_GraphQueryResult *results, size_t max_results);
int gv_context_graph_delete_entities(GV_ContextGraph *graph, const char **entity_ids, size_t entity_count);
int gv_context_graph_delete_relationships(GV_ContextGraph *graph, const char **relationship_ids, size_t relationship_count);
void gv_graph_entity_free(GV_GraphEntity *entity);
void gv_graph_relationship_free(GV_GraphRelationship *relationship);
void gv_graph_query_result_free(GV_GraphQueryResult *result);
GV_ContextGraphConfig gv_context_graph_config_default(void);

// Memory layer types
typedef enum { GV_MEMORY_TYPE_FACT = 0, GV_MEMORY_TYPE_PREFERENCE = 1, GV_MEMORY_TYPE_RELATIONSHIP = 2, GV_MEMORY_TYPE_EVENT = 3 } GV_MemoryType;
typedef enum { GV_CONSOLIDATION_MERGE = 0, GV_CONSOLIDATION_UPDATE = 1, GV_CONSOLIDATION_LINK = 2, GV_CONSOLIDATION_ARCHIVE = 3 } GV_ConsolidationStrategy;

typedef enum {
    GV_LINK_SIMILAR = 0,
    GV_LINK_SUPPORTS = 1,
    GV_LINK_CONTRADICTS = 2,
    GV_LINK_EXTENDS = 3,
    GV_LINK_CAUSAL = 4,
    GV_LINK_EXAMPLE = 5,
    GV_LINK_PREREQUISITE = 6,
    GV_LINK_TEMPORAL = 7
} GV_MemoryLinkType;

typedef struct {
    char *target_memory_id;
    GV_MemoryLinkType link_type;
    float strength;
    time_t created_at;
    char *reason;
} GV_MemoryLink;

typedef struct {
    char *memory_id;
    GV_MemoryType memory_type;
    char *source;
    time_t timestamp;
    time_t last_accessed;
    uint32_t access_count;
    double importance_score;
    char *extraction_metadata;
    char **related_memory_ids;
    size_t related_count;
    GV_MemoryLink *links;
    size_t link_count;
    int consolidated;
    time_t valid_from;
    time_t valid_to;
} GV_MemoryMetadata;

typedef struct {
    char *memory_id;
    char *content;
    float relevance_score;
    float distance;
    GV_MemoryMetadata *metadata;
    GV_MemoryMetadata **related;
    size_t related_count;
} GV_MemoryResult;

typedef struct {
    double extraction_threshold;
    double consolidation_threshold;
    GV_ConsolidationStrategy default_strategy;
    int enable_temporal_weighting;
    int enable_relationship_retrieval;
    size_t max_related_memories;
    void *llm_config;
    int use_llm_extraction;
    int use_llm_consolidation;
    void *context_graph_config;
    int enable_context_graph;
} GV_MemoryLayerConfig;

typedef struct GV_MemoryLayer GV_MemoryLayer;

// Memory layer functions
GV_MemoryLayerConfig gv_memory_layer_config_default(void);
GV_MemoryLayer *gv_memory_layer_create(GV_Database *db, const GV_MemoryLayerConfig *config);
void gv_memory_layer_destroy(GV_MemoryLayer *layer);
char *gv_memory_add(GV_MemoryLayer *layer, const char *content, const float *embedding, GV_MemoryMetadata *metadata);
char *gv_memory_add_opts(GV_MemoryLayer *layer, const char *content, const float *embedding, GV_MemoryMetadata *metadata, int ingest_context);
char **gv_memory_extract_from_conversation(GV_MemoryLayer *layer, const char *conversation, const char *conversation_id, float **embeddings, size_t *memory_count);
char **gv_memory_extract_from_text(GV_MemoryLayer *layer, const char *text, const char *source, float **embeddings, size_t *memory_count);
int gv_memory_extract_candidates_from_conversation_llm(GV_LLM *llm, const char *conversation, const char *conversation_id, int is_agent_memory, const char *custom_prompt, void *candidates, size_t max_candidates, size_t *actual_count);
const char *gv_llm_get_last_error(GV_LLM *llm);
const char *gv_llm_error_string(int error_code);
typedef enum { GV_LLM_SUCCESS = 0, GV_LLM_ERROR_NULL_POINTER = -1, GV_LLM_ERROR_INVALID_CONFIG = -2, GV_LLM_ERROR_INVALID_API_KEY = -3, GV_LLM_ERROR_INVALID_URL = -4, GV_LLM_ERROR_MEMORY_ALLOCATION = -5, GV_LLM_ERROR_CURL_INIT = -6, GV_LLM_ERROR_NETWORK = -7, GV_LLM_ERROR_TIMEOUT = -8, GV_LLM_ERROR_RESPONSE_TOO_LARGE = -9, GV_LLM_ERROR_PARSE_FAILED = -10, GV_LLM_ERROR_INVALID_RESPONSE = -11, GV_LLM_ERROR_CUSTOM_URL_REQUIRED = -12 } GV_LLMError;
typedef struct {
    float temporal_weight;
    float importance_weight;
    int include_linked;
    float link_boost;
    time_t min_timestamp;
    time_t max_timestamp;
    int memory_type;
    const char *source;
    const size_t *candidate_vector_indices;
    size_t candidate_count;
} GV_MemorySearchOptions;

GV_MemorySearchOptions gv_memory_search_options_default(void);
int gv_memory_search_advanced(GV_MemoryLayer *layer, const float *query_embedding, size_t k, GV_MemoryResult *results, GV_DistanceType distance_type, const GV_MemorySearchOptions *options);

int gv_memory_consolidate(GV_MemoryLayer *layer, double threshold, int strategy);
int gv_memory_search(GV_MemoryLayer *layer, const float *query_embedding, size_t k, GV_MemoryResult *results, GV_DistanceType distance_type);
int gv_memory_search_filtered(GV_MemoryLayer *layer, const float *query_embedding, size_t k, GV_MemoryResult *results, GV_DistanceType distance_type, int memory_type, const char *source, time_t min_timestamp, time_t max_timestamp);
int gv_memory_get_related(GV_MemoryLayer *layer, const char *memory_id, size_t k, GV_MemoryResult *results);
int gv_memory_get(GV_MemoryLayer *layer, const char *memory_id, GV_MemoryResult *result);
int gv_memory_update(GV_MemoryLayer *layer, const char *memory_id, const float *new_embedding, GV_MemoryMetadata *new_metadata);
int gv_memory_delete(GV_MemoryLayer *layer, const char *memory_id);
void gv_memory_result_free(GV_MemoryResult *result);
void gv_memory_metadata_free(GV_MemoryMetadata *metadata);
int gv_memory_link_create(GV_MemoryLayer *layer, const char *source_id, const char *target_id, GV_MemoryLinkType link_type, float strength, const char *reason);
int gv_memory_link_remove(GV_MemoryLayer *layer, const char *source_id, const char *target_id);
int gv_memory_link_get(GV_MemoryLayer *layer, const char *memory_id, GV_MemoryLink *links, size_t max_links);
void gv_memory_link_free(GV_MemoryLink *link);
int gv_memory_record_access(GV_MemoryLayer *layer, const char *memory_id, float relevance);
int gv_memory_layer_extract_context_entities(GV_MemoryLayer *layer, const char *text, char ***out_names, size_t *out_count);
void gv_memory_layer_free_context_entity_names(char **names, size_t count);

// Database Accessor Functions
size_t gv_database_count(const GV_Database *db);
size_t gv_database_live_count(const GV_Database *db);
int gv_database_is_deleted(const GV_Database *db, size_t index);
size_t gv_database_dimension(const GV_Database *db);
int gv_database_index_type(const GV_Database *db);
const float *gv_database_get_vector(const GV_Database *db, size_t index);

// Upsert, Batch Delete, Scroll, Search Params, JSON Import/Export
int gv_db_upsert(GV_Database *db, size_t vector_index, const float *data, size_t dimension);
int gv_db_upsert_with_metadata(GV_Database *db, size_t vector_index,
                                const float *data, size_t dimension,
                                const char *const *metadata_keys,
                                const char *const *metadata_values,
                                size_t metadata_count);
int gv_db_delete_vectors(GV_Database *db, const size_t *indices, size_t count);

typedef struct {
    size_t index;
    const float *data;
    size_t dimension;
    GV_Metadata *metadata;
} GV_ScrollResult;

int gv_db_scroll(const GV_Database *db, size_t offset, size_t limit,
                 GV_ScrollResult *results);

typedef struct {
    size_t ef_search;
    size_t nprobe;
    size_t rerank_top;
} GV_SearchParams;

int gv_db_search_with_params(const GV_Database *db, const float *query_data, size_t k,
                              GV_SearchResult *results, GV_DistanceType distance_type,
                              const GV_SearchParams *params);

int gv_db_export_json(const GV_Database *db, const char *filepath);
int gv_db_import_json(GV_Database *db, const char *filepath);

// GPU Acceleration
typedef struct {
    int device_id;
    char name[256];
    size_t total_memory;
    size_t free_memory;
    int compute_capability_major;
    int compute_capability_minor;
    int multiprocessor_count;
    int max_threads_per_block;
    int warp_size;
} GV_GPUDeviceInfo;

typedef struct {
    size_t initial_size;
    size_t max_size;
    int allow_growth;
} GV_GPUMemoryConfig;

typedef struct {
    int device_id;
    size_t max_vectors_per_batch;
    size_t max_query_batch_size;
    int enable_tensor_cores;
    int enable_async_transfers;
    int stream_count;
    GV_GPUMemoryConfig memory;
} GV_GPUConfig;

typedef enum { GV_GPU_EUCLIDEAN = 0, GV_GPU_COSINE = 1, GV_GPU_DOT_PRODUCT = 2, GV_GPU_MANHATTAN = 3 } GV_GPUDistanceMetric;

typedef struct {
    GV_GPUDistanceMetric metric;
    size_t k;
    float radius;
    int use_precomputed_norms;
} GV_GPUSearchParams;

typedef struct {
    uint64_t total_searches;
    uint64_t total_vectors_processed;
    uint64_t total_distance_computations;
    double total_gpu_time_ms;
    double total_transfer_time_ms;
    double avg_search_time_ms;
    size_t peak_memory_usage;
    size_t current_memory_usage;
} GV_GPUStats;

typedef struct GV_GPUContext GV_GPUContext;
typedef struct GV_GPUIndex GV_GPUIndex;

int gv_gpu_available(void);
int gv_gpu_device_count(void);
int gv_gpu_get_device_info(int device_id, GV_GPUDeviceInfo *info);
void gv_gpu_config_init(GV_GPUConfig *config);
GV_GPUContext *gv_gpu_create(const GV_GPUConfig *config);
void gv_gpu_destroy(GV_GPUContext *ctx);
int gv_gpu_synchronize(GV_GPUContext *ctx);
GV_GPUIndex *gv_gpu_index_create(GV_GPUContext *ctx, const float *vectors, size_t count, size_t dimension);
GV_GPUIndex *gv_gpu_index_from_db(GV_GPUContext *ctx, GV_Database *db);
int gv_gpu_index_add(GV_GPUIndex *index, const float *vectors, size_t count);
int gv_gpu_index_remove(GV_GPUIndex *index, const size_t *indices, size_t count);
int gv_gpu_index_update(GV_GPUIndex *index, const size_t *indices, const float *vectors, size_t count);
int gv_gpu_index_info(GV_GPUIndex *index, size_t *count, size_t *dimension, size_t *memory_usage);
void gv_gpu_index_destroy(GV_GPUIndex *index);
int gv_gpu_compute_distances(GV_GPUContext *ctx, const float *queries, size_t num_queries, const float *database, size_t num_vectors, size_t dimension, GV_GPUDistanceMetric metric, float *distances);
int gv_gpu_index_compute_distances(GV_GPUIndex *index, const float *queries, size_t num_queries, GV_GPUDistanceMetric metric, float *distances);
int gv_gpu_knn_search(GV_GPUContext *ctx, const float *queries, size_t num_queries, const float *database, size_t num_vectors, size_t dimension, const GV_GPUSearchParams *params, size_t *indices, float *distances);
int gv_gpu_index_knn_search(GV_GPUIndex *index, const float *queries, size_t num_queries, const GV_GPUSearchParams *params, size_t *indices, float *distances);
int gv_gpu_index_search(GV_GPUIndex *index, const float *query, const GV_GPUSearchParams *params, size_t *indices, float *distances);
int gv_gpu_batch_add(GV_GPUContext *ctx, GV_Database *db, const float *vectors, size_t count);
int gv_gpu_batch_search(GV_GPUContext *ctx, GV_Database *db, const float *queries, size_t num_queries, size_t k, size_t *indices, float *distances);
int gv_gpu_get_stats(GV_GPUContext *ctx, GV_GPUStats *stats);
int gv_gpu_reset_stats(GV_GPUContext *ctx);
const char *gv_gpu_get_error(GV_GPUContext *ctx);

// HTTP Server & REST API
typedef enum { GV_SERVER_OK = 0, GV_SERVER_ERROR_NULL_POINTER = -1, GV_SERVER_ERROR_INVALID_CONFIG = -2, GV_SERVER_ERROR_ALREADY_RUNNING = -3, GV_SERVER_ERROR_NOT_RUNNING = -4, GV_SERVER_ERROR_START_FAILED = -5, GV_SERVER_ERROR_MEMORY = -6, GV_SERVER_ERROR_BIND_FAILED = -7 } GV_ServerError;

typedef struct {
    uint16_t port;
    const char *bind_address;
    size_t thread_pool_size;
    size_t max_connections;
    size_t request_timeout_ms;
    size_t max_request_body_bytes;
    int enable_cors;
    const char *cors_origins;
    int enable_logging;
    const char *api_key;
    double max_requests_per_second;
    size_t rate_limit_burst;
    const char *data_dir;
    int allow_unauthenticated;
    void *auth_manager;
    const char *tls_cert_pem;
    const char *tls_key_pem;
    int read_only;
    void *rbac;
    void *quota;
    const char *trusted_proxies;
    size_t per_ip_connection_limit;
    const char *rbac_namespace;
} GV_ServerConfig;

typedef struct {
    uint64_t total_requests;
    uint64_t active_connections;
    uint64_t requests_per_second;
    uint64_t total_bytes_sent;
    uint64_t total_bytes_received;
    uint64_t error_count;
} GV_ServerStats;

typedef struct GV_Server GV_Server;

void gv_server_config_init(GV_ServerConfig *config);
GV_Server *gv_server_create(GV_Database *db, const GV_ServerConfig *config);
int gv_server_start(GV_Server *server);
int gv_server_stop(GV_Server *server);
void gv_server_destroy(GV_Server *server);
int gv_server_is_running(const GV_Server *server);
int gv_server_get_stats(const GV_Server *server, GV_ServerStats *stats);
uint16_t gv_server_get_port(const GV_Server *server);
const char *gv_server_error_string(int error);

// Backup & Restore
typedef enum { GV_BACKUP_COMPRESS_NONE = 0, GV_BACKUP_COMPRESS_ZLIB = 1, GV_BACKUP_COMPRESS_LZ4 = 2 } GV_BackupCompression;

typedef struct {
    GV_BackupCompression compression;
    int include_wal;
    int include_metadata;
    int verify_after;
    const char *encryption_key;
} GV_BackupOptions;

typedef struct {
    uint32_t version;
    uint32_t flags;
    uint64_t created_at;
    uint64_t vector_count;
    uint32_t dimension;
    uint32_t index_type;
    uint64_t original_size;
    uint64_t compressed_size;
    char checksum[65];
} GV_BackupHeader;

typedef struct {
    int overwrite;
    int verify_checksum;
    const char *decryption_key;
} GV_RestoreOptions;

typedef struct {
    int success;
    char *error_message;
    uint64_t bytes_processed;
    uint64_t vectors_processed;
    double elapsed_seconds;
    int metadata_complete;
} GV_BackupResult;

typedef void (*GV_BackupProgressCallback)(size_t current, size_t total, void *user_data);

void gv_backup_options_init(GV_BackupOptions *options);
void gv_restore_options_init(GV_RestoreOptions *options);
GV_BackupResult *gv_backup_create(GV_Database *db, const char *backup_path, const GV_BackupOptions *options, GV_BackupProgressCallback progress, void *user_data);
GV_BackupResult *gv_backup_create_from_file(const char *db_path, const char *backup_path, const GV_BackupOptions *options, GV_BackupProgressCallback progress, void *user_data);
void gv_backup_result_free(GV_BackupResult *result);
GV_BackupResult *gv_backup_restore(const char *backup_path, const char *db_path, const GV_RestoreOptions *options, GV_BackupProgressCallback progress, void *user_data);
GV_BackupResult *gv_backup_restore_to_db(const char *backup_path, const GV_RestoreOptions *options, GV_Database **db);
int gv_backup_read_header(const char *backup_path, GV_BackupHeader *header);
GV_BackupResult *gv_backup_verify(const char *backup_path, const char *decryption_key);
int gv_backup_get_info(const char *backup_path, char *info_buf, size_t buf_size);
GV_BackupResult *gv_backup_create_incremental(GV_Database *db, const char *backup_path, const char *base_backup_path, const GV_BackupOptions *options);
GV_BackupResult *gv_backup_merge(const char *base_backup_path, const char **incremental_paths, size_t incremental_count, const char *output_path);
int gv_backup_compute_checksum(const char *backup_path, char *checksum_out);
const char *gv_backup_compression_string(GV_BackupCompression compression);

// Shard Management
typedef enum { GV_SHARD_ACTIVE = 0, GV_SHARD_READONLY = 1, GV_SHARD_MIGRATING = 2, GV_SHARD_OFFLINE = 3 } GV_ShardState;
typedef enum { GV_SHARD_HASH = 0, GV_SHARD_RANGE = 1, GV_SHARD_CONSISTENT = 2 } GV_ShardStrategy;

typedef struct {
    uint32_t shard_id;
    char *node_address;
    GV_ShardState state;
    uint64_t vector_count;
    uint64_t capacity;
    uint32_t replica_count;
    uint64_t last_heartbeat;
} GV_ShardInfo;

typedef struct {
    uint32_t shard_count;
    uint32_t virtual_nodes;
    GV_ShardStrategy strategy;
    uint32_t replication_factor;
} GV_ShardConfig;

typedef struct GV_ShardManager GV_ShardManager;

void gv_shard_config_init(GV_ShardConfig *config);
GV_ShardManager *gv_shard_manager_create(const GV_ShardConfig *config);
void gv_shard_manager_destroy(GV_ShardManager *mgr);
int gv_shard_add(GV_ShardManager *mgr, uint32_t shard_id, const char *node_address);
int gv_shard_remove(GV_ShardManager *mgr, uint32_t shard_id);
int gv_shard_for_vector(GV_ShardManager *mgr, uint64_t vector_id);
int gv_shard_for_key(GV_ShardManager *mgr, const void *key, size_t key_len);
int gv_shard_get_info(GV_ShardManager *mgr, uint32_t shard_id, GV_ShardInfo *info);
int gv_shard_list(GV_ShardManager *mgr, GV_ShardInfo **shards, size_t *count);
void gv_shard_free_list(GV_ShardInfo *shards, size_t count);
int gv_shard_set_state(GV_ShardManager *mgr, uint32_t shard_id, GV_ShardState state);
int gv_shard_rebalance_start(GV_ShardManager *mgr);
int gv_shard_rebalance_status(GV_ShardManager *mgr, double *progress);
int gv_shard_rebalance_cancel(GV_ShardManager *mgr);
int gv_shard_attach_local(GV_ShardManager *mgr, uint32_t shard_id, GV_Database *db);
GV_Database *gv_shard_get_local_db(GV_ShardManager *mgr, uint32_t shard_id);
int gv_shard_migrate_vectors(GV_ShardManager *mgr, uint32_t from_shard, uint32_t to_shard, size_t count);
int gv_shard_migrate_vector_at(GV_ShardManager *mgr, uint32_t from_shard, uint32_t to_shard, size_t vector_index, size_t *out_new_index);

// Replication
typedef enum { GV_REPL_LEADER = 0, GV_REPL_FOLLOWER = 1, GV_REPL_CANDIDATE = 2 } GV_ReplicationRole;
typedef enum { GV_REPL_SYNCING = 0, GV_REPL_STREAMING = 1, GV_REPL_LAGGING = 2, GV_REPL_DISCONNECTED = 3 } GV_ReplicationState;

typedef struct {
    const char *node_id;
    const char *listen_address;
    const char *leader_address;
    uint32_t sync_interval_ms;
    uint32_t election_timeout_ms;
    uint32_t heartbeat_interval_ms;
    size_t max_lag_entries;
    const char *secret;
    int allow_unauthenticated;
} GV_ReplicationConfig;

typedef struct {
    char *node_id;
    char *address;
    GV_ReplicationRole role;
    GV_ReplicationState state;
    uint64_t last_wal_position;
    uint64_t lag_entries;
    uint64_t last_heartbeat;
} GV_ReplicaInfo;

typedef struct {
    GV_ReplicationRole role;
    uint64_t term;
    char *leader_id;
    size_t follower_count;
    uint64_t wal_position;
    uint64_t commit_position;
    uint64_t bytes_replicated;
} GV_ReplicationStats;

typedef struct GV_ReplicationManager GV_ReplicationManager;

void gv_replication_config_init(GV_ReplicationConfig *config);
GV_ReplicationManager *gv_replication_create(GV_Database *db, const GV_ReplicationConfig *config);
void gv_replication_destroy(GV_ReplicationManager *mgr);
int gv_replication_start(GV_ReplicationManager *mgr);
int gv_replication_stop(GV_ReplicationManager *mgr);
GV_ReplicationRole gv_replication_get_role(GV_ReplicationManager *mgr);
int gv_replication_step_down(GV_ReplicationManager *mgr);
int gv_replication_request_leadership(GV_ReplicationManager *mgr);
int gv_replication_add_follower(GV_ReplicationManager *mgr, const char *node_id, const char *address);
int gv_replication_remove_follower(GV_ReplicationManager *mgr, const char *node_id);
int gv_replication_list_replicas(GV_ReplicationManager *mgr, GV_ReplicaInfo **replicas, size_t *count);
void gv_replication_free_replicas(GV_ReplicaInfo *replicas, size_t count);
int gv_replication_sync_commit(GV_ReplicationManager *mgr, uint32_t timeout_ms);
int64_t gv_replication_get_lag(GV_ReplicationManager *mgr);
int gv_replication_wait_sync(GV_ReplicationManager *mgr, size_t max_lag, uint32_t timeout_ms);
int gv_replication_get_stats(GV_ReplicationManager *mgr, GV_ReplicationStats *stats);
void gv_replication_free_stats(GV_ReplicationStats *stats);
int gv_replication_is_healthy(GV_ReplicationManager *mgr);

// Cluster Management
typedef enum { GV_NODE_COORDINATOR = 0, GV_NODE_DATA = 1, GV_NODE_QUERY = 2 } GV_NodeRole;
typedef enum { GV_NODE_JOINING = 0, GV_NODE_ACTIVE = 1, GV_NODE_LEAVING = 2, GV_NODE_DEAD = 3 } GV_NodeState;

typedef struct {
    char *node_id;
    char *address;
    GV_NodeRole role;
    GV_NodeState state;
    uint32_t *shard_ids;
    size_t shard_count;
    uint64_t last_heartbeat;
    double load;
} GV_NodeInfo;

typedef struct {
    const char *node_id;
    const char *listen_address;
    const char *seed_nodes;
    GV_NodeRole role;
    uint32_t heartbeat_interval_ms;
    uint32_t failure_timeout_ms;
    const char *raft_data_dir;
    int allow_unauthenticated;
} GV_ClusterConfig;

typedef struct {
    size_t total_nodes;
    size_t active_nodes;
    size_t total_shards;
    uint64_t total_vectors;
    double avg_load;
} GV_ClusterStats;

typedef struct GV_Cluster GV_Cluster;

void gv_cluster_config_init(GV_ClusterConfig *config);
GV_Cluster *gv_cluster_create(const GV_ClusterConfig *config);
void gv_cluster_destroy(GV_Cluster *cluster);
int gv_cluster_set_secret(GV_Cluster *cluster, const char *secret);
int gv_cluster_start(GV_Cluster *cluster);
int gv_cluster_stop(GV_Cluster *cluster);
int gv_cluster_get_local_node(GV_Cluster *cluster, GV_NodeInfo *info);
int gv_cluster_get_node(GV_Cluster *cluster, const char *node_id, GV_NodeInfo *info);
int gv_cluster_list_nodes(GV_Cluster *cluster, GV_NodeInfo **nodes, size_t *count);
void gv_cluster_free_node_info(GV_NodeInfo *info);
void gv_cluster_free_node_list(GV_NodeInfo *nodes, size_t count);
int gv_cluster_get_stats(GV_Cluster *cluster, GV_ClusterStats *stats);
GV_ShardManager *gv_cluster_get_shard_manager(GV_Cluster *cluster);
int gv_cluster_is_healthy(GV_Cluster *cluster);
int gv_cluster_wait_ready(GV_Cluster *cluster, uint32_t timeout_ms);

// Namespace / Multi-tenancy
typedef enum { GV_NS_INDEX_KDTREE = 0, GV_NS_INDEX_HNSW = 1, GV_NS_INDEX_IVFPQ = 2, GV_NS_INDEX_SPARSE = 3, GV_NS_INDEX_FLAT = 4, GV_NS_INDEX_IVFFLAT = 5, GV_NS_INDEX_PQ = 6, GV_NS_INDEX_LSH = 7, GV_NS_INDEX_IVFSQ8 = 8, GV_NS_INDEX_IVFTURBOQUANT = 9, GV_NS_INDEX_DISKANN = 10, GV_NS_INDEX_IVFDISK = 11, GV_NS_INDEX_RABITQ = 12 } GV_NSIndexType;

typedef struct {
    const char *name;
    size_t dimension;
    GV_NSIndexType index_type;
    size_t max_vectors;
    size_t max_memory_bytes;
} GV_NamespaceConfig;

typedef struct {
    char *name;
    size_t dimension;
    GV_NSIndexType index_type;
    size_t vector_count;
    size_t memory_bytes;
    uint64_t created_at;
    uint64_t last_modified;
} GV_NamespaceInfo;

typedef struct GV_Namespace GV_Namespace;
typedef struct GV_NamespaceManager GV_NamespaceManager;

void gv_namespace_config_init(GV_NamespaceConfig *config);
GV_NamespaceManager *gv_namespace_manager_create(const char *base_path);
void gv_namespace_manager_destroy(GV_NamespaceManager *mgr);
GV_Namespace *gv_namespace_create(GV_NamespaceManager *mgr, const GV_NamespaceConfig *config);
GV_Namespace *gv_namespace_get(GV_NamespaceManager *mgr, const char *name);
GV_Namespace *gv_namespace_acquire(GV_NamespaceManager *mgr, const char *name);
void gv_namespace_release(GV_Namespace *ns);
int gv_namespace_delete(GV_NamespaceManager *mgr, const char *name);
int gv_namespace_list(GV_NamespaceManager *mgr, char ***names, size_t *count);
int gv_namespace_get_info(const GV_Namespace *ns, GV_NamespaceInfo *info);
void gv_namespace_free_info(GV_NamespaceInfo *info);
int gv_namespace_exists(GV_NamespaceManager *mgr, const char *name);
int gv_namespace_add_vector(GV_Namespace *ns, const float *data, size_t dimension);
int gv_namespace_add_vector_with_metadata(GV_Namespace *ns, const float *data, size_t dimension, const char *const *keys, const char *const *values, size_t meta_count);
int gv_namespace_search(const GV_Namespace *ns, const float *query, size_t k, GV_SearchResult *results, GV_DistanceType distance_type);
int gv_namespace_search_filtered(const GV_Namespace *ns, const float *query, size_t k, GV_SearchResult *results, GV_DistanceType distance_type, const char *filter_key, const char *filter_value);
int gv_namespace_delete_vector(GV_Namespace *ns, size_t vector_index);
size_t gv_namespace_count(const GV_Namespace *ns);
int gv_namespace_save(GV_Namespace *ns);
int gv_namespace_manager_save_all(GV_NamespaceManager *mgr);
int gv_namespace_manager_load_all(GV_NamespaceManager *mgr);
GV_Database *gv_namespace_get_db(GV_Namespace *ns);

// TTL (Time-to-Live)
typedef struct {
    uint64_t default_ttl_seconds;
    uint64_t cleanup_interval_seconds;
    int lazy_expiration;
    size_t max_expired_per_cleanup;
} GV_TTLConfig;

typedef struct {
    uint64_t total_vectors_with_ttl;
    uint64_t total_expired;
    uint64_t next_expiration_time;
    uint64_t last_cleanup_time;
} GV_TTLStats;

typedef struct GV_TTLManager GV_TTLManager;

void gv_ttl_config_init(GV_TTLConfig *config);
GV_TTLManager *gv_ttl_create(const GV_TTLConfig *config);
void gv_ttl_destroy(GV_TTLManager *mgr);
int gv_ttl_set(GV_TTLManager *mgr, size_t vector_index, uint64_t ttl_seconds);
int gv_ttl_set_absolute(GV_TTLManager *mgr, size_t vector_index, uint64_t expire_at_unix);
int gv_ttl_get(const GV_TTLManager *mgr, size_t vector_index, uint64_t *expire_at);
int gv_ttl_remove(GV_TTLManager *mgr, size_t vector_index);
int gv_ttl_is_expired(const GV_TTLManager *mgr, size_t vector_index);
int gv_ttl_get_remaining(const GV_TTLManager *mgr, size_t vector_index, uint64_t *remaining_seconds);
int gv_ttl_cleanup_expired(GV_TTLManager *mgr, GV_Database *db);
int gv_ttl_start_background_cleanup(GV_TTLManager *mgr, GV_Database *db);
void gv_ttl_stop_background_cleanup(GV_TTLManager *mgr);
int gv_ttl_is_background_cleanup_running(const GV_TTLManager *mgr);
int gv_ttl_get_stats(const GV_TTLManager *mgr, GV_TTLStats *stats);
int gv_ttl_set_bulk(GV_TTLManager *mgr, const size_t *indices, size_t count, uint64_t ttl_seconds);
int gv_ttl_get_expiring_before(const GV_TTLManager *mgr, uint64_t before_unix, size_t *indices, size_t max_indices);
int gv_ttl_bind_database(GV_TTLManager *mgr, GV_Database *db);
int gv_ttl_save(const GV_TTLManager *mgr, const char *path);
int gv_ttl_load(GV_TTLManager *mgr, const char *path);

// BM25 Full-text Search
typedef struct {
    int type;
    int lowercase;
    int remove_stopwords;
    size_t min_token_length;
    size_t max_token_length;
} GV_TokenizerConfig;

typedef struct {
    double k1;
    double b;
    GV_TokenizerConfig tokenizer;
} GV_BM25Config;

typedef struct {
    size_t doc_id;
    double score;
} GV_BM25Result;

typedef struct {
    size_t total_documents;
    size_t total_terms;
    size_t total_postings;
    double avg_document_length;
    size_t memory_bytes;
} GV_BM25Stats;

typedef struct GV_BM25Index GV_BM25Index;

void gv_bm25_config_init(GV_BM25Config *config);
GV_BM25Index *gv_bm25_create(const GV_BM25Config *config);
void gv_bm25_destroy(GV_BM25Index *index);
int gv_bm25_add_document(GV_BM25Index *index, size_t doc_id, const char *text);
int gv_bm25_add_document_terms(GV_BM25Index *index, size_t doc_id, const char **terms, size_t term_count);
int gv_bm25_remove_document(GV_BM25Index *index, size_t doc_id);
int gv_bm25_update_document(GV_BM25Index *index, size_t doc_id, const char *text);
int gv_bm25_search(GV_BM25Index *index, const char *query, size_t k, GV_BM25Result *results);
int gv_bm25_search_terms(GV_BM25Index *index, const char **terms, size_t term_count, size_t k, GV_BM25Result *results);
int gv_bm25_score_document(GV_BM25Index *index, size_t doc_id, const char *query, double *score);
int gv_bm25_get_stats(const GV_BM25Index *index, GV_BM25Stats *stats);
size_t gv_bm25_get_doc_freq(const GV_BM25Index *index, const char *term);
int gv_bm25_has_document(const GV_BM25Index *index, size_t doc_id);
int gv_bm25_save(const GV_BM25Index *index, const char *filepath);
GV_BM25Index *gv_bm25_load(const char *filepath);

// Hybrid Search
typedef enum { GV_FUSION_LINEAR = 0, GV_FUSION_RRF = 1, GV_FUSION_WEIGHTED_RRF = 2, GV_FUSION_DBSF = 3 } GV_FusionType;

typedef struct {
    GV_FusionType fusion_type;
    double vector_weight;
    double text_weight;
    double rrf_k;
    GV_DistanceType distance_type;
    size_t prefetch_k;
} GV_HybridConfig;

typedef struct {
    size_t vector_index;
    double combined_score;
    double vector_score;
    double text_score;
    size_t vector_rank;
    size_t text_rank;
} GV_HybridResult;

typedef struct {
    size_t vector_candidates;
    size_t text_candidates;
    size_t unique_candidates;
    double vector_search_time_ms;
    double text_search_time_ms;
    double fusion_time_ms;
    double total_time_ms;
} GV_HybridStats;

typedef struct GV_HybridSearcher GV_HybridSearcher;

void gv_hybrid_config_init(GV_HybridConfig *config);
GV_HybridSearcher *gv_hybrid_create(GV_Database *db, GV_BM25Index *bm25, const GV_HybridConfig *config);
void gv_hybrid_destroy(GV_HybridSearcher *searcher);
int gv_hybrid_search(GV_HybridSearcher *searcher, const float *query_vector, const char *query_text, size_t k, GV_HybridResult *results);
int gv_hybrid_search_with_stats(GV_HybridSearcher *searcher, const float *query_vector, const char *query_text, size_t k, GV_HybridResult *results, GV_HybridStats *stats);
int gv_hybrid_search_vector_only(GV_HybridSearcher *searcher, const float *query_vector, size_t k, GV_HybridResult *results);
int gv_hybrid_search_text_only(GV_HybridSearcher *searcher, const char *query_text, size_t k, GV_HybridResult *results);
int gv_hybrid_set_config(GV_HybridSearcher *searcher, const GV_HybridConfig *config);
int gv_hybrid_get_config(const GV_HybridSearcher *searcher, GV_HybridConfig *config);
int gv_hybrid_set_weights(GV_HybridSearcher *searcher, double vector_weight, double text_weight);
double gv_hybrid_linear_fusion(double vector_score, double text_score, double vector_weight, double text_weight);
double gv_hybrid_rrf_fusion(size_t vector_rank, size_t text_rank, double k);
double gv_hybrid_normalize_score(double score, double min_score, double max_score);

// Authentication
typedef enum { GV_AUTH_NONE = 0, GV_AUTH_API_KEY = 1, GV_AUTH_JWT = 2 } GV_AuthType;
typedef enum { GV_AUTH_SUCCESS = 0, GV_AUTH_INVALID_KEY = 1, GV_AUTH_EXPIRED = 2, GV_AUTH_INVALID_SIGNATURE = 3, GV_AUTH_INVALID_FORMAT = 4, GV_AUTH_MISSING = 5 } GV_AuthResult;
typedef enum { GV_SCOPE_READ_WRITE = 0, GV_SCOPE_READ_ONLY = 1, GV_SCOPE_ADMIN = 2 } GV_AuthScope;

typedef struct {
    char *key_id;
    char *key_hash;
    char *description;
    uint64_t created_at;
    uint64_t expires_at;
    int enabled;
    GV_AuthScope scope;
} GV_APIKey;

typedef struct {
    const char *secret;
    size_t secret_len;
    const char *issuer;
    const char *audience;
    uint64_t clock_skew_seconds;
} GV_JWTConfig;

typedef struct {
    GV_AuthType type;
    GV_JWTConfig jwt;
} GV_AuthConfig;

typedef struct {
    char *subject;
    char *key_id;
    uint64_t auth_time;
    uint64_t expires_at;
    void *claims;
    GV_AuthScope scope;
} GV_Identity;

typedef struct GV_AuthManager GV_AuthManager;

void gv_auth_config_init(GV_AuthConfig *config);
GV_AuthManager *gv_auth_create(const GV_AuthConfig *config);
void gv_auth_destroy(GV_AuthManager *auth);
int gv_auth_generate_api_key(GV_AuthManager *auth, const char *description, uint64_t expires_at, char *key_out, char *key_id_out);
int gv_auth_generate_api_key_scoped(GV_AuthManager *auth, const char *description, uint64_t expires_at, GV_AuthScope scope, char *key_out, char *key_id_out);
int gv_auth_add_api_key(GV_AuthManager *auth, const char *key_id, const char *key_hash, const char *description, uint64_t expires_at);
int gv_auth_revoke_api_key(GV_AuthManager *auth, const char *key_id);
int gv_auth_list_api_keys(GV_AuthManager *auth, GV_APIKey **keys, size_t *count);
void gv_auth_free_api_keys(GV_APIKey *keys, size_t count);
GV_AuthResult gv_auth_verify_api_key(GV_AuthManager *auth, const char *api_key, GV_Identity *identity);
GV_AuthResult gv_auth_verify_jwt(GV_AuthManager *auth, const char *token, GV_Identity *identity);
GV_AuthResult gv_auth_authenticate(GV_AuthManager *auth, const char *credential, GV_Identity *identity);
void gv_auth_free_identity(GV_Identity *identity);
int gv_auth_generate_jwt(GV_AuthManager *auth, const char *subject, uint64_t expires_in, char *token_out, size_t token_size);
const char *gv_auth_result_string(GV_AuthResult result);
int gv_auth_sha256(const void *data, size_t len, unsigned char *hash_out);
void gv_auth_to_hex(const unsigned char *hash, size_t hash_len, char *hex_out);

// Multi-Vector / Chunked Documents
typedef enum { GV_DOC_AGG_MAX_SIM = 0, GV_DOC_AGG_AVG_SIM = 1, GV_DOC_AGG_SUM_SIM = 2 } GV_DocAggregation;

typedef struct {
    size_t max_chunks_per_doc;
    GV_DocAggregation aggregation;
} GV_MultiVecConfig;

typedef struct {
    uint64_t doc_id;
    float score;
    size_t num_chunks;
    size_t best_chunk_index;
} GV_DocSearchResult;

void *gv_multivec_create(size_t dimension, const GV_MultiVecConfig *config);
void gv_multivec_destroy(void *index);
int gv_multivec_add_document(void *index, uint64_t doc_id, const float *chunks, size_t num_chunks, size_t dimension);
int gv_multivec_delete_document(void *index, uint64_t doc_id);
int gv_multivec_search(void *index, const float *query, size_t k, GV_DocSearchResult *results, int distance_type);
size_t gv_multivec_count_documents(const void *index);
size_t gv_multivec_count_chunks(const void *index);

// Point-in-Time Snapshots
typedef struct {
    uint64_t snapshot_id;
    uint64_t timestamp_us;
    size_t vector_count;
    char label[64];
} GV_SnapshotInfo;

typedef struct GV_SnapshotManager GV_SnapshotManager;
typedef struct GV_Snapshot GV_Snapshot;

GV_SnapshotManager *gv_snapshot_manager_create(size_t max_snapshots);
void gv_snapshot_manager_destroy(GV_SnapshotManager *mgr);
uint64_t gv_snapshot_create(GV_SnapshotManager *mgr, size_t vector_count, const float *vector_data, size_t dimension, const char *label);
GV_Snapshot *gv_snapshot_open(GV_SnapshotManager *mgr, uint64_t snapshot_id);
void gv_snapshot_close(GV_Snapshot *snap);
size_t gv_snapshot_count(const GV_Snapshot *snap);
const float *gv_snapshot_get_vector(const GV_Snapshot *snap, size_t index);
size_t gv_snapshot_dimension(const GV_Snapshot *snap);
int gv_snapshot_list(const GV_SnapshotManager *mgr, GV_SnapshotInfo *infos, size_t max_infos);
int gv_snapshot_delete(GV_SnapshotManager *mgr, uint64_t snapshot_id);

// MVCC Transactions
typedef enum { GV_TXN_ACTIVE = 0, GV_TXN_COMMITTED = 1, GV_TXN_ABORTED = 2 } GV_TxnStatus;

typedef struct GV_MVCCManager GV_MVCCManager;
typedef struct GV_Transaction GV_Transaction;

typedef struct {
    size_t vector_index;
    uint64_t create_txn;
    uint64_t delete_txn;
    float *data;
    size_t dimension;
} GV_MVCCVersion;

GV_MVCCManager *gv_mvcc_create(size_t dimension);
void gv_mvcc_destroy(GV_MVCCManager *mgr);
GV_Transaction *gv_txn_begin(GV_MVCCManager *mgr);
int gv_txn_commit(GV_Transaction *txn);
int gv_txn_rollback(GV_Transaction *txn);
uint64_t gv_txn_id(const GV_Transaction *txn);
GV_TxnStatus gv_txn_status(const GV_Transaction *txn);
int gv_txn_add_vector(GV_Transaction *txn, const float *data, size_t dimension);
int gv_txn_delete_vector(GV_Transaction *txn, size_t vector_index);
int gv_txn_get_vector(const GV_Transaction *txn, size_t vector_index, float *out);
size_t gv_txn_count(const GV_Transaction *txn);
int gv_mvcc_gc(GV_MVCCManager *mgr);
size_t gv_mvcc_version_count(const GV_MVCCManager *mgr);
size_t gv_mvcc_active_txn_count(const GV_MVCCManager *mgr);

// Query Optimizer
typedef enum { GV_PLAN_EXACT_SCAN = 0, GV_PLAN_INDEX_SEARCH = 1, GV_PLAN_OVERSAMPLE_FILTER = 2 } GV_PlanStrategy;

typedef struct {
    GV_PlanStrategy strategy;
    size_t ef_search;
    size_t nprobe;
    size_t rerank_top;
    double estimated_cost;
    double estimated_recall;
    int use_metadata_index;
    size_t oversample_k;
    char explanation[256];
} GV_QueryPlan;

typedef struct {
    size_t total_vectors;
    size_t dimension;
    int index_type;
    double deleted_ratio;
    double avg_vectors_per_filter_match;
    size_t last_search_latency_us;
} GV_CollectionStats;

typedef struct GV_QueryOptimizer GV_QueryOptimizer;

GV_QueryOptimizer *gv_optimizer_create(void);
void gv_optimizer_destroy(GV_QueryOptimizer *opt);
void gv_optimizer_update_stats(GV_QueryOptimizer *opt, const GV_CollectionStats *stats);
int gv_optimizer_plan(const GV_QueryOptimizer *opt, size_t k, int has_filter, double filter_selectivity, GV_QueryPlan *plan);
void gv_optimizer_record_result(GV_QueryOptimizer *opt, const GV_QueryPlan *plan, uint64_t actual_latency_us, double actual_recall);
size_t gv_optimizer_recommend_ef_search(const GV_QueryOptimizer *opt, size_t k);
size_t gv_optimizer_recommend_nprobe(const GV_QueryOptimizer *opt, size_t k);

// Payload Indexing
typedef enum { GV_FIELD_INT = 0, GV_FIELD_FLOAT = 1, GV_FIELD_STRING = 2, GV_FIELD_BOOL = 3 } GV_FieldType;
typedef enum { GV_PAYLOAD_OP_EQ = 0, GV_PAYLOAD_OP_NE = 1, GV_PAYLOAD_OP_GT = 2, GV_PAYLOAD_OP_GE = 3, GV_PAYLOAD_OP_LT = 4, GV_PAYLOAD_OP_LE = 5, GV_PAYLOAD_OP_CONTAINS = 6, GV_PAYLOAD_OP_PREFIX = 7 } GV_PayloadOp;

typedef struct {
    const char *field_name;
    GV_PayloadOp op;
    union {
        int64_t int_val;
        double float_val;
        const char *string_val;
        int bool_val;
    } value;
    GV_FieldType field_type;
} GV_PayloadQuery;

typedef struct GV_PayloadIndex GV_PayloadIndex;

GV_PayloadIndex *gv_payload_index_create(void);
void gv_payload_index_destroy(GV_PayloadIndex *idx);
int gv_payload_index_add_field(GV_PayloadIndex *idx, const char *name, GV_FieldType type);
int gv_payload_index_remove_field(GV_PayloadIndex *idx, const char *name);
int gv_payload_index_field_count(const GV_PayloadIndex *idx);
int gv_payload_index_insert_int(GV_PayloadIndex *idx, size_t vector_id, const char *field, int64_t value);
int gv_payload_index_insert_float(GV_PayloadIndex *idx, size_t vector_id, const char *field, double value);
int gv_payload_index_insert_string(GV_PayloadIndex *idx, size_t vector_id, const char *field, const char *value);
int gv_payload_index_insert_bool(GV_PayloadIndex *idx, size_t vector_id, const char *field, int value);
int gv_payload_index_remove(GV_PayloadIndex *idx, size_t vector_id);
int gv_payload_index_query(const GV_PayloadIndex *idx, const GV_PayloadQuery *query, size_t *result_ids, size_t max_results);
int gv_payload_index_query_multi(const GV_PayloadIndex *idx, const GV_PayloadQuery *queries, size_t query_count, size_t *result_ids, size_t max_results);
size_t gv_payload_index_total_entries(const GV_PayloadIndex *idx);

// Vector Deduplication
typedef struct {
    float epsilon;
    size_t num_hash_tables;
    size_t hash_bits;
    uint64_t seed;
} GV_DedupConfig;

typedef struct {
    size_t original_index;
    size_t duplicate_index;
    float distance;
} GV_DedupResult;

typedef struct GV_DedupIndex GV_DedupIndex;

GV_DedupIndex *gv_dedup_create(size_t dimension, const GV_DedupConfig *config);
void gv_dedup_destroy(GV_DedupIndex *dedup);
int gv_dedup_check(GV_DedupIndex *dedup, const float *data, size_t dimension);
int gv_dedup_insert(GV_DedupIndex *dedup, const float *data, size_t dimension);
int gv_dedup_scan(GV_DedupIndex *dedup, GV_DedupResult *results, size_t max_results);
size_t gv_dedup_count(const GV_DedupIndex *dedup);
void gv_dedup_clear(GV_DedupIndex *dedup);

// Auto Index Migration
typedef enum { GV_MIGRATION_PENDING = 0, GV_MIGRATION_RUNNING = 1, GV_MIGRATION_COMPLETED = 2, GV_MIGRATION_FAILED = 3, GV_MIGRATION_CANCELLED = 4 } GV_MigrationStatus;

typedef struct {
    GV_MigrationStatus status;
    double progress;
    size_t vectors_migrated;
    size_t total_vectors;
    uint64_t start_time_us;
    uint64_t elapsed_us;
    char error_message[256];
} GV_MigrationInfo;

typedef struct GV_Migration GV_Migration;

GV_Migration *gv_migration_start(const float *source_data, size_t count, size_t dimension, int new_index_type, const void *new_index_config);
int gv_migration_get_info(const GV_Migration *mig, GV_MigrationInfo *info);
int gv_migration_wait(GV_Migration *mig);
int gv_migration_cancel(GV_Migration *mig);
void *gv_migration_take_index(GV_Migration *mig);
void gv_migration_destroy(GV_Migration *mig);

// Collection Versioning
typedef struct {
    uint64_t version_id;
    uint64_t timestamp_us;
    size_t vector_count;
    size_t dimension;
    char label[128];
    size_t data_size_bytes;
} GV_VersionInfo;

typedef struct GV_VersionManager GV_VersionManager;

GV_VersionManager *gv_version_manager_create(size_t max_versions);
void gv_version_manager_destroy(GV_VersionManager *mgr);
uint64_t gv_version_create(GV_VersionManager *mgr, const float *data, size_t count, size_t dimension, const char *label);
int gv_version_list(const GV_VersionManager *mgr, GV_VersionInfo *infos, size_t max_infos);
int gv_version_count(const GV_VersionManager *mgr);
int gv_version_get_info(const GV_VersionManager *mgr, uint64_t version_id, GV_VersionInfo *info);
float *gv_version_get_data(const GV_VersionManager *mgr, uint64_t version_id, size_t *count_out, size_t *dimension_out);
int gv_version_delete(GV_VersionManager *mgr, uint64_t version_id);
int gv_version_compare(const GV_VersionManager *mgr, uint64_t v1, uint64_t v2, size_t *added, size_t *removed, size_t *modified);

// Read Replica Load Balancing
typedef enum { GV_READ_LEADER_ONLY = 0, GV_READ_ROUND_ROBIN = 1, GV_READ_LEAST_LAG = 2, GV_READ_RANDOM = 3 } GV_ReadPolicy;

int gv_replication_set_read_policy(GV_ReplicationManager *mgr, GV_ReadPolicy policy);
GV_ReadPolicy gv_replication_get_read_policy(GV_ReplicationManager *mgr);
GV_Database *gv_replication_route_read(GV_ReplicationManager *mgr);
int gv_replication_release_read(GV_ReplicationManager *mgr, GV_Database *db);
int gv_replication_set_max_read_lag(GV_ReplicationManager *mgr, uint64_t max_lag);
int gv_replication_register_follower_db(GV_ReplicationManager *mgr, const char *node_id, GV_Database *db);
int gv_replication_register_follower_memory(GV_ReplicationManager *mgr, const char *node_id, GV_MemoryLayer *layer);
GV_MemoryLayer *gv_replication_route_read_memory(GV_ReplicationManager *mgr);
int gv_replication_leader_append_wal(GV_ReplicationManager *mgr, uint64_t entry_delta, uint64_t byte_delta);

// Bloom Filter
typedef struct GV_BloomFilter GV_BloomFilter;

GV_BloomFilter *gv_bloom_create(size_t expected_items, double fp_rate);
void gv_bloom_destroy(GV_BloomFilter *bf);
int gv_bloom_add(GV_BloomFilter *bf, const void *data, size_t len);
int gv_bloom_add_string(GV_BloomFilter *bf, const char *str);
int gv_bloom_check(const GV_BloomFilter *bf, const void *data, size_t len);
int gv_bloom_check_string(const GV_BloomFilter *bf, const char *str);
size_t gv_bloom_count(const GV_BloomFilter *bf);
double gv_bloom_fp_rate(const GV_BloomFilter *bf);
void gv_bloom_clear(GV_BloomFilter *bf);

// Query Tracing
typedef struct {
    const char *name;
    uint64_t start_us;
    uint64_t duration_us;
    const char *metadata;
    int open;
} GV_TraceSpan;

typedef struct {
    uint64_t trace_id;
    uint64_t total_duration_us;
    GV_TraceSpan *spans;
    size_t span_count;
    size_t span_capacity;
    int active;
} GV_QueryTrace;

GV_QueryTrace *gv_trace_begin(void);
void gv_trace_end(GV_QueryTrace *trace);
void gv_trace_destroy(GV_QueryTrace *trace);
void gv_trace_span_start(GV_QueryTrace *trace, const char *name);
void gv_trace_span_end(GV_QueryTrace *trace);
void gv_trace_span_add(GV_QueryTrace *trace, const char *name, uint64_t duration_us);
void gv_trace_set_metadata(GV_QueryTrace *trace, const char *metadata);
char *gv_trace_to_json(const GV_QueryTrace *trace);
uint64_t gv_trace_get_time_us(void);

// Client-Side Caching
typedef enum { GV_CACHE_LRU = 0, GV_CACHE_LFU = 1 } GV_CachePolicy;

typedef struct {
    size_t max_entries;
    size_t max_memory_bytes;
    uint32_t ttl_seconds;
    uint64_t invalidate_after_mutations;
    GV_CachePolicy policy;
} GV_CacheConfig;

typedef struct {
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint64_t invalidations;
    size_t current_entries;
    size_t current_memory;
    double hit_rate;
} GV_CacheStats;

typedef struct {
    size_t *indices;
    float *distances;
    size_t count;
} GV_CachedResult;

typedef struct GV_Cache GV_Cache;

void gv_cache_config_init(GV_CacheConfig *config);
GV_Cache *gv_cache_create(const GV_CacheConfig *config);
void gv_cache_destroy(GV_Cache *cache);
int gv_cache_lookup(GV_Cache *cache, const float *query_data, size_t dimension, size_t k, int distance_type, GV_CachedResult *result);
uint64_t gv_cache_generation(const GV_Cache *cache);
int gv_cache_store(GV_Cache *cache, uint64_t generation, const float *query_data, size_t dimension, size_t k, int distance_type, const size_t *indices, const float *distances, size_t count);
void gv_cache_notify_mutation(GV_Cache *cache);
void gv_cache_invalidate_all(GV_Cache *cache);
void gv_cache_free_result(GV_CachedResult *result);
int gv_cache_get_stats(const GV_Cache *cache, GV_CacheStats *stats);
void gv_cache_reset_stats(GV_Cache *cache);

// Schema Evolution
typedef enum { GV_SCHEMA_STRING = 0, GV_SCHEMA_INT = 1, GV_SCHEMA_FLOAT = 2, GV_SCHEMA_BOOL = 3 } GV_SchemaFieldType;

typedef struct {
    char name[64];
    GV_SchemaFieldType type;
    int required;
    char default_value[256];
} GV_SchemaField;

typedef struct {
    uint32_t version;
    GV_SchemaField *fields;
    size_t field_count;
    size_t field_capacity;
} GV_Schema;

typedef struct {
    char name[64];
    int added;
    int removed;
    int type_changed;
    GV_SchemaFieldType old_type;
    GV_SchemaFieldType new_type;
} GV_SchemaDiff;

GV_Schema *gv_schema_create(uint32_t version);
void gv_schema_destroy(GV_Schema *schema);
GV_Schema *gv_schema_copy(const GV_Schema *schema);
int gv_schema_add_field(GV_Schema *schema, const char *name, GV_SchemaFieldType type, int required, const char *default_value);
int gv_schema_remove_field(GV_Schema *schema, const char *name);
int gv_schema_has_field(const GV_Schema *schema, const char *name);
const GV_SchemaField *gv_schema_get_field(const GV_Schema *schema, const char *name);
size_t gv_schema_field_count(const GV_Schema *schema);
int gv_schema_validate(const GV_Schema *schema, const char *const *keys, const char *const *values, size_t count);
int gv_schema_diff(const GV_Schema *old_schema, const GV_Schema *new_schema, GV_SchemaDiff *diffs, size_t max_diffs);
int gv_schema_is_compatible(const GV_Schema *old_schema, const GV_Schema *new_schema);
char *gv_schema_to_json(const GV_Schema *schema);

// Codebook Sharing
typedef struct {
    size_t dimension;
    size_t m;
    size_t ksub;
    uint8_t nbits;
    size_t dsub;
    float *centroids;
    int trained;
} GV_Codebook;

GV_Codebook *gv_codebook_create(size_t dimension, size_t m, uint8_t nbits);
void gv_codebook_destroy(GV_Codebook *cb);
int gv_codebook_train(GV_Codebook *cb, const float *data, size_t count, size_t train_iters);
int gv_codebook_encode(const GV_Codebook *cb, const float *vector, uint8_t *codes);
int gv_codebook_decode(const GV_Codebook *cb, const uint8_t *codes, float *output);
float gv_codebook_distance_adc(const GV_Codebook *cb, const float *query, const uint8_t *codes);
int gv_codebook_save(const GV_Codebook *cb, const char *filepath);
GV_Codebook *gv_codebook_load(const char *filepath);
GV_Codebook *gv_codebook_copy(const GV_Codebook *cb);

/* --- Point IDs --- */

typedef struct GV_PointIDMap GV_PointIDMap;

GV_PointIDMap *gv_point_id_create(size_t initial_capacity);
void gv_point_id_destroy(GV_PointIDMap *map);

int gv_point_id_set(GV_PointIDMap *map, const char *string_id, size_t internal_index);
int gv_point_id_get(const GV_PointIDMap *map, const char *string_id, size_t *out_index);
int gv_point_id_remove(GV_PointIDMap *map, const char *string_id);
int gv_point_id_has(const GV_PointIDMap *map, const char *string_id);

int gv_point_id_reverse_lookup_copy(const GV_PointIDMap *map, size_t internal_index, char *out, size_t out_size);

int gv_point_id_generate_uuid(char *buf, size_t buf_size);

size_t gv_point_id_count(const GV_PointIDMap *map);

int gv_point_id_iterate(const GV_PointIDMap *map, void *callback, void *ctx);

int gv_point_id_save(const GV_PointIDMap *map, const char *filepath);
GV_PointIDMap *gv_point_id_load(const char *filepath);

/* --- TLS/HTTPS --- */

typedef enum {
    GV_TLS_1_2 = 0,
    GV_TLS_1_3 = 1
} GV_TLSVersion;

typedef struct {
    const char *cert_file;
    const char *key_file;
    const char *ca_file;
    GV_TLSVersion min_version;
    const char *cipher_list;
    int verify_client;
} GV_TLSConfig;

typedef struct GV_TLSContext GV_TLSContext;

void gv_tls_config_init(GV_TLSConfig *config);
GV_TLSContext *gv_tls_create(const GV_TLSConfig *config);
void gv_tls_destroy(GV_TLSContext *ctx);

int gv_tls_is_available(void);
const char *gv_tls_version_string(const GV_TLSContext *ctx);

int gv_tls_accept(GV_TLSContext *ctx, int client_fd, void **tls_conn);
int gv_tls_read(void *tls_conn, void *buf, size_t len);
int gv_tls_write(void *tls_conn, const void *buf, size_t len);
void gv_tls_close_conn(void *tls_conn);

int gv_tls_get_peer_cn(void *tls_conn, char *buf, size_t buf_size);
int gv_tls_cert_days_remaining(const GV_TLSContext *ctx);

/* --- Score Threshold --- */

typedef struct {
    size_t index;
    float distance;
} GV_ThresholdResult;

int gv_db_search_with_threshold(const void *db, const float *query_data, size_t k,
                                 int distance_type, float score_threshold,
                                 GV_ThresholdResult *results);

size_t gv_threshold_filter(GV_ThresholdResult *results, size_t count,
                            float threshold, int distance_type);

int gv_threshold_passes(float distance, float threshold, int distance_type);

/* --- Named Vectors --- */

typedef struct GV_NamedVectorStore GV_NamedVectorStore;

typedef struct {
    const char *name;
    size_t dimension;
    int distance_type;
} GV_VectorFieldConfig;

typedef struct {
    const char *field_name;
    const float *data;
    size_t dimension;
} GV_NamedVector;

typedef struct {
    size_t point_index;
    float distance;
    const char *field_name;
} GV_NamedSearchResult;

GV_NamedVectorStore *gv_named_vectors_create(void);
void gv_named_vectors_destroy(GV_NamedVectorStore *store);

int gv_named_vectors_add_field(GV_NamedVectorStore *store, const GV_VectorFieldConfig *config);
int gv_named_vectors_remove_field(GV_NamedVectorStore *store, const char *name);
size_t gv_named_vectors_field_count(const GV_NamedVectorStore *store);
int gv_named_vectors_get_field(const GV_NamedVectorStore *store, const char *name, GV_VectorFieldConfig *out);

int gv_named_vectors_insert(GV_NamedVectorStore *store, size_t point_id,
                             const GV_NamedVector *vectors, size_t vector_count);
int gv_named_vectors_update(GV_NamedVectorStore *store, size_t point_id,
                             const GV_NamedVector *vectors, size_t vector_count);
int gv_named_vectors_delete(GV_NamedVectorStore *store, size_t point_id);

int gv_named_vectors_search(const GV_NamedVectorStore *store, const char *field_name,
                             const float *query, size_t k, GV_NamedSearchResult *results);

int gv_named_vectors_get_copy(const GV_NamedVectorStore *store, size_t point_id, const char *field_name, float *out, size_t out_dim);

size_t gv_named_vectors_count(const GV_NamedVectorStore *store);

int gv_named_vectors_save(const GV_NamedVectorStore *store, const char *filepath);
GV_NamedVectorStore *gv_named_vectors_load(const char *filepath);

/* --- Filter Ops --- */

int gv_db_delete_by_filter(GV_Database *db, const char *filter_expr);

int gv_db_update_by_filter(GV_Database *db, const char *filter_expr,
                            const float *new_data, size_t dimension);

int gv_db_update_metadata_by_filter(GV_Database *db, const char *filter_expr,
                                     const char **metadata_keys,
                                     const char **metadata_values,
                                     size_t metadata_count);

int gv_db_count_by_filter(const GV_Database *db, const char *filter_expr);

int gv_db_find_by_filter(const GV_Database *db, const char *filter_expr,
                          size_t *out_indices, size_t max_count);

/* --- gRPC Binary Protocol --- */

typedef enum {
    GV_GRPC_OK = 0,
    GV_GRPC_ERROR_NULL = -1,
    GV_GRPC_ERROR_CONFIG = -2,
    GV_GRPC_ERROR_RUNNING = -3,
    GV_GRPC_ERROR_NOT_RUNNING = -4,
    GV_GRPC_ERROR_START = -5,
    GV_GRPC_ERROR_MEMORY = -6,
    GV_GRPC_ERROR_BIND = -7
} GV_GrpcError;

typedef enum {
    GV_MSG_ADD_VECTOR = 1,
    GV_MSG_SEARCH = 2,
    GV_MSG_DELETE = 3,
    GV_MSG_UPDATE = 4,
    GV_MSG_GET = 5,
    GV_MSG_BATCH_ADD = 6,
    GV_MSG_BATCH_SEARCH = 7,
    GV_MSG_STATS = 8,
    GV_MSG_HEALTH = 9,
    GV_MSG_SAVE = 10,
    GV_MSG_IVFDISK_TRAIN = 11,
    GV_MSG_RESPONSE = 128
} GV_GrpcMsgType;

typedef struct {
    uint16_t port;
    const char *bind_address;
    size_t max_connections;
    size_t max_message_bytes;
    size_t thread_pool_size;
    int enable_compression;
    const char *auth_token;
    const char *data_dir;
    uint32_t idle_timeout_ms;
    uint32_t auth_timeout_ms;
    int read_only;
    int allow_unauthenticated;
    void *auth_manager;
    void *rbac;
    void *quota;
    double max_requests_per_second;
    size_t rate_limit_burst;
    uint32_t request_timeout_ms;
    size_t max_preauth_message_bytes;
    size_t max_queued_requests;
    const char *tls_cert_file;
    const char *tls_key_file;
    const char *rbac_namespace;
} GV_GrpcConfig;

typedef struct {
    uint32_t length;
    uint8_t msg_type;
    uint32_t request_id;
    uint8_t *payload;
    size_t payload_len;
} GV_GrpcMessage;

typedef struct {
    uint64_t total_requests;
    uint64_t active_connections;
    uint64_t bytes_sent;
    uint64_t bytes_received;
    uint64_t errors;
    double avg_latency_us;
} GV_GrpcStats;

typedef struct GV_GrpcServer GV_GrpcServer;

void gv_grpc_config_init(GV_GrpcConfig *config);
GV_GrpcServer *gv_grpc_create(GV_Database *db, const GV_GrpcConfig *config);
int gv_grpc_start(GV_GrpcServer *server);
int gv_grpc_stop(GV_GrpcServer *server);
void gv_grpc_destroy(GV_GrpcServer *server);
int gv_grpc_is_running(const GV_GrpcServer *server);

int gv_grpc_get_stats(const GV_GrpcServer *server, GV_GrpcStats *stats);
const char *gv_grpc_error_string(int error);

int gv_grpc_encode_search_request(const float *query, size_t dimension, size_t k,
                                   int distance_type, uint8_t *buf, size_t buf_size, size_t *out_len);
int gv_grpc_decode_search_request(const uint8_t *buf, size_t len,
                                   float **query, size_t *dimension, size_t *k, int *distance_type);
int gv_grpc_encode_add_request(const float *data, size_t dimension,
                                uint8_t *buf, size_t buf_size, size_t *out_len);
int gv_grpc_encode_ivfdisk_train_request(const float *data, size_t count, size_t dimension,
                                         uint8_t *buf, size_t buf_size, size_t *out_len);
int gv_grpc_client_ivfdisk_train(const char *host, uint16_t port,
                                 const float *data, size_t count, size_t dimension,
                                 uint32_t timeout_ms);

typedef struct {
    size_t count;
    size_t *indices;
    float *distances;
} GV_GrpcSearchResponse;

int gv_grpc_client_search(const char *host, uint16_t port,
                          const float *query, size_t dimension, size_t k,
                          int distance_type, GV_GrpcSearchResponse *out,
                          uint32_t timeout_ms);
void gv_grpc_search_response_free(GV_GrpcSearchResponse *resp);

int gv_db_apply_wal_record(GV_Database *db, const uint8_t *record, size_t len);
const char *gv_db_wal_path(const GV_Database *db);

/* --- Auto Embed --- */

typedef enum {
    GV_EMBED_PROVIDER_OPENAI = 0,
    GV_EMBED_PROVIDER_GOOGLE = 1,
    GV_EMBED_PROVIDER_HUGGINGFACE = 2,
    GV_EMBED_PROVIDER_CUSTOM = 3
} GV_AutoEmbedProvider;

typedef struct {
    GV_AutoEmbedProvider provider;
    const char *api_key;
    const char *model_name;
    const char *base_url;
    size_t dimension;
    int cache_embeddings;
    size_t max_cache_entries;
    size_t max_text_length;
    int batch_size;
} GV_AutoEmbedConfig;

typedef struct GV_AutoEmbedder GV_AutoEmbedder;

typedef struct {
    uint64_t total_embeddings;
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t api_calls;
    uint64_t api_errors;
    double avg_latency_ms;
} GV_AutoEmbedStats;

void gv_auto_embed_config_init(GV_AutoEmbedConfig *config);
GV_AutoEmbedder *gv_auto_embed_create(const GV_AutoEmbedConfig *config);
void gv_auto_embed_destroy(GV_AutoEmbedder *embedder);

int gv_auto_embed_add_text(GV_AutoEmbedder *embedder, GV_Database *db,
                            const char *text, const char *metadata_key, const char *metadata_value);

int gv_auto_embed_search_text(GV_AutoEmbedder *embedder, const GV_Database *db,
                               const char *text, size_t k, int distance_type,
                               size_t *out_indices, float *out_distances, size_t *out_count);

int gv_auto_embed_add_texts(GV_AutoEmbedder *embedder, GV_Database *db,
                             const char **texts, size_t count,
                             const char **metadata_keys, const char **metadata_values);

float *gv_auto_embed_text(GV_AutoEmbedder *embedder, const char *text, size_t *out_dimension);

int gv_auto_embed_get_stats(const GV_AutoEmbedder *embedder, GV_AutoEmbedStats *stats);
void gv_auto_embed_clear_cache(GV_AutoEmbedder *embedder);

/* --- DiskANN On-Disk Index --- */

typedef struct {
    GV_DistanceType metric;
    size_t max_degree;
    float alpha;
    size_t build_beam_width;
    size_t search_beam_width;
    size_t pq_dim;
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

void gv_diskann_config_init(GV_DiskANNConfig *config);
GV_DiskANNIndex *gv_diskann_create(size_t dimension, const GV_DiskANNConfig *config);
void gv_diskann_destroy(GV_DiskANNIndex *index);

int gv_diskann_build(GV_DiskANNIndex *index, const float *data, size_t count, size_t dimension);
int gv_diskann_insert(GV_DiskANNIndex *index, const float *data, size_t dimension);

int gv_diskann_search(const GV_DiskANNIndex *index, const float *query, size_t dimension,
                       size_t k, GV_DiskANNResult *results);

int gv_diskann_delete(GV_DiskANNIndex *index, size_t vector_index);

int gv_diskann_get_stats(const GV_DiskANNIndex *index, GV_DiskANNStats *stats);

int gv_diskann_save(const GV_DiskANNIndex *index, const char *filepath);
GV_DiskANNIndex *gv_diskann_load(const char *filepath, const GV_DiskANNConfig *config);

size_t gv_diskann_count(const GV_DiskANNIndex *index);

/* --- Group Search --- */

typedef struct {
    size_t index;
    float distance;
} GV_GroupHit;

typedef struct {
    char *group_value;
    GV_GroupHit *hits;
    size_t hit_count;
} GV_SearchGroup;

typedef struct {
    GV_SearchGroup *groups;
    size_t group_count;
    size_t total_hits;
} GV_GroupedResult;

typedef struct {
    const char *group_by;
    size_t group_limit;
    size_t hits_per_group;
    int distance_type;
    size_t oversample;
} GV_GroupSearchConfig;

void gv_group_search_config_init(GV_GroupSearchConfig *config);

int gv_group_search(const GV_Database *db, const float *query, size_t dimension,
                     const GV_GroupSearchConfig *config, GV_GroupedResult *result);

void gv_group_search_free_result(GV_GroupedResult *result);

/* --- Geo-Spatial Filtering --- */

typedef struct { double lat; double lng; } GV_GeoPoint;
typedef struct { GV_GeoPoint min; GV_GeoPoint max; } GV_GeoBBox;

typedef struct GV_GeoIndex GV_GeoIndex;

typedef struct {
    size_t point_index;
    double lat;
    double lng;
    double distance_km;
} GV_GeoResult;

GV_GeoIndex *gv_geo_create(void);
void gv_geo_destroy(GV_GeoIndex *index);

int gv_geo_insert(GV_GeoIndex *index, size_t point_index, double lat, double lng);
int gv_geo_update(GV_GeoIndex *index, size_t point_index, double lat, double lng);
int gv_geo_remove(GV_GeoIndex *index, size_t point_index);

int gv_geo_radius_search(const GV_GeoIndex *index, double lat, double lng,
                          double radius_km, GV_GeoResult *results, size_t max_results);

int gv_geo_bbox_search(const GV_GeoIndex *index, const GV_GeoBBox *bbox,
                        GV_GeoResult *results, size_t max_results);

int gv_geo_get_candidates(const GV_GeoIndex *index, double lat, double lng,
                           double radius_km, size_t *out_indices, size_t max_count);

double gv_geo_distance_km(double lat1, double lng1, double lat2, double lng2);

size_t gv_geo_count(const GV_GeoIndex *index);

int gv_geo_save(const GV_GeoIndex *index, const char *filepath);
GV_GeoIndex *gv_geo_load(const char *filepath);

/* --- ColBERT Late Interaction (MaxSim) --- */

typedef struct GV_LateInteractionIndex GV_LateInteractionIndex;

typedef struct {
    size_t token_dimension;
    size_t max_doc_tokens;
    size_t max_query_tokens;
    size_t candidate_pool;
} GV_LateInteractionConfig;

typedef struct {
    size_t doc_index;
    float score;
} GV_LateInteractionResult;

typedef struct {
    size_t total_documents;
    size_t total_tokens_stored;
    size_t memory_bytes;
} GV_LateInteractionStats;

void gv_late_interaction_config_init(GV_LateInteractionConfig *config);
GV_LateInteractionIndex *gv_late_interaction_create(const GV_LateInteractionConfig *config);
void gv_late_interaction_destroy(GV_LateInteractionIndex *index);

int gv_late_interaction_add_doc(GV_LateInteractionIndex *index,
                                 const float *token_embeddings, size_t num_tokens);

int gv_late_interaction_search(const GV_LateInteractionIndex *index,
                                const float *query_tokens, size_t num_query_tokens,
                                size_t k, GV_LateInteractionResult *results);

int gv_late_interaction_delete(GV_LateInteractionIndex *index, size_t doc_index);

int gv_late_interaction_get_stats(const GV_LateInteractionIndex *index, GV_LateInteractionStats *stats);
size_t gv_late_interaction_count(const GV_LateInteractionIndex *index);

int gv_late_interaction_save(const GV_LateInteractionIndex *index, const char *filepath);
GV_LateInteractionIndex *gv_late_interaction_load(const char *filepath);

/* --- Recommendation API --- */

typedef struct {
    float positive_weight;
    float negative_weight;
    int distance_type;
    size_t oversample;
    int exclude_input;
} GV_RecommendConfig;

typedef struct {
    size_t index;
    float score;
} GV_RecommendResult;

void gv_recommend_config_init(GV_RecommendConfig *config);

int gv_recommend_by_id(const GV_Database *db,
                        const size_t *positive_ids, size_t positive_count,
                        const size_t *negative_ids, size_t negative_count,
                        size_t k, const GV_RecommendConfig *config,
                        GV_RecommendResult *results);

int gv_recommend_by_vector(const GV_Database *db,
                            const float *positive_vectors, size_t positive_count,
                            const float *negative_vectors, size_t negative_count,
                            size_t dimension, size_t k, const GV_RecommendConfig *config,
                            GV_RecommendResult *results);

int gv_recommend_discover(const GV_Database *db,
                           const float *target, const float *context,
                           size_t dimension, size_t k, const GV_RecommendConfig *config,
                           GV_RecommendResult *results);

/* --- Collection Aliases --- */

typedef struct GV_AliasManager GV_AliasManager;

typedef struct {
    char *alias_name;
    char *collection_name;
    uint64_t created_at;
    uint64_t updated_at;
} GV_AliasInfo;

GV_AliasManager *gv_alias_manager_create(void);
void gv_alias_manager_destroy(GV_AliasManager *mgr);

int gv_alias_create(GV_AliasManager *mgr, const char *alias_name, const char *collection_name);
int gv_alias_update(GV_AliasManager *mgr, const char *alias_name, const char *new_collection_name);
int gv_alias_delete(GV_AliasManager *mgr, const char *alias_name);
int gv_alias_exists(const GV_AliasManager *mgr, const char *alias_name);

int gv_alias_swap(GV_AliasManager *mgr, const char *alias_a, const char *alias_b);

const char *gv_alias_resolve(const GV_AliasManager *mgr, const char *alias_name);

int gv_alias_list(const GV_AliasManager *mgr, GV_AliasInfo **out_list, size_t *out_count);
void gv_alias_free_list(GV_AliasInfo *list, size_t count);

int gv_alias_get_info(const GV_AliasManager *mgr, const char *alias_name, GV_AliasInfo *info);

size_t gv_alias_count(const GV_AliasManager *mgr);

int gv_alias_save(const GV_AliasManager *mgr, const char *filepath);
GV_AliasManager *gv_alias_load(const char *filepath);

/* --- Async Vacuum --- */

typedef enum {
    GV_VACUUM_IDLE = 0,
    GV_VACUUM_RUNNING = 1,
    GV_VACUUM_COMPLETED = 2,
    GV_VACUUM_FAILED = 3
} GV_VacuumState;

typedef struct {
    size_t min_deleted_count;
    double min_fragmentation_ratio;
    size_t batch_size;
    int priority;
    size_t interval_sec;
} GV_VacuumConfig;

typedef struct {
    GV_VacuumState state;
    size_t vectors_compacted;
    size_t bytes_reclaimed;
    double fragmentation_before;
    double fragmentation_after;
    uint64_t started_at;
    uint64_t completed_at;
    uint64_t duration_ms;
    size_t total_runs;
} GV_VacuumStats;

typedef struct GV_VacuumManager GV_VacuumManager;

void gv_vacuum_config_init(GV_VacuumConfig *config);
GV_VacuumManager *gv_vacuum_create(GV_Database *db, const GV_VacuumConfig *config);
void gv_vacuum_destroy(GV_VacuumManager *mgr);

int gv_vacuum_run(GV_VacuumManager *mgr);

int gv_vacuum_start_auto(GV_VacuumManager *mgr);
int gv_vacuum_stop_auto(GV_VacuumManager *mgr);

double gv_vacuum_get_fragmentation(const GV_VacuumManager *mgr);

int gv_vacuum_get_stats(const GV_VacuumManager *mgr, GV_VacuumStats *stats);
GV_VacuumState gv_vacuum_get_state(const GV_VacuumManager *mgr);

/* --- Consistency Levels --- */

typedef enum {
    GV_CONSISTENCY_STRONG = 0,
    GV_CONSISTENCY_EVENTUAL = 1,
    GV_CONSISTENCY_BOUNDED_STALENESS = 2,
    GV_CONSISTENCY_SESSION = 3
} GV_ConsistencyLevel;

typedef struct {
    GV_ConsistencyLevel level;
    uint64_t max_staleness_ms;
    uint64_t session_token;
} GV_ConsistencyConfig;

typedef struct GV_ConsistencyManager GV_ConsistencyManager;

GV_ConsistencyManager *gv_consistency_create(GV_ConsistencyLevel default_level);
void gv_consistency_destroy(GV_ConsistencyManager *mgr);

int gv_consistency_set_default(GV_ConsistencyManager *mgr, GV_ConsistencyLevel level);
GV_ConsistencyLevel gv_consistency_get_default(const GV_ConsistencyManager *mgr);

int gv_consistency_check(const GV_ConsistencyManager *mgr, const GV_ConsistencyConfig *config,
                          uint64_t replica_lag_ms, uint64_t replica_position);

uint64_t gv_consistency_new_session(GV_ConsistencyManager *mgr);
int gv_consistency_update_session(GV_ConsistencyManager *mgr, uint64_t session_token, uint64_t write_position);
uint64_t gv_consistency_get_session_position(const GV_ConsistencyManager *mgr, uint64_t session_token);

void gv_consistency_config_init(GV_ConsistencyConfig *config);
GV_ConsistencyConfig gv_consistency_strong(void);
GV_ConsistencyConfig gv_consistency_eventual(void);
GV_ConsistencyConfig gv_consistency_bounded(uint64_t max_staleness_ms);
GV_ConsistencyConfig gv_consistency_session(uint64_t token);

/* --- Tenant Quotas --- */

typedef struct {
    size_t max_vectors;
    size_t max_memory_bytes;
    double max_qps;
    double max_ips;
    size_t max_storage_bytes;
    size_t max_collections;
} GV_QuotaConfig;

typedef struct {
    size_t current_vectors;
    size_t current_memory_bytes;
    double current_qps;
    double current_ips;
    size_t current_storage_bytes;
    size_t current_collections;
    uint64_t total_throttled;
    uint64_t total_rejected;
} GV_QuotaUsage;

typedef enum {
    GV_QUOTA_OK = 0,
    GV_QUOTA_THROTTLED = 1,
    GV_QUOTA_EXCEEDED = 2,
    GV_QUOTA_ERROR = -1
} GV_QuotaResult;

typedef struct GV_QuotaManager GV_QuotaManager;

GV_QuotaManager *gv_quota_create(void);
void gv_quota_destroy(GV_QuotaManager *mgr);

int gv_quota_set(GV_QuotaManager *mgr, const char *tenant_id, const GV_QuotaConfig *config);
int gv_quota_get(const GV_QuotaManager *mgr, const char *tenant_id, GV_QuotaConfig *config);
int gv_quota_remove(GV_QuotaManager *mgr, const char *tenant_id);

GV_QuotaResult gv_quota_check_insert(GV_QuotaManager *mgr, const char *tenant_id, size_t vector_count);
GV_QuotaResult gv_quota_check_query(GV_QuotaManager *mgr, const char *tenant_id);

int gv_quota_record_insert(GV_QuotaManager *mgr, const char *tenant_id, size_t count, size_t bytes);
int gv_quota_record_query(GV_QuotaManager *mgr, const char *tenant_id);
int gv_quota_record_delete(GV_QuotaManager *mgr, const char *tenant_id, size_t count, size_t bytes);

int gv_quota_get_usage(const GV_QuotaManager *mgr, const char *tenant_id, GV_QuotaUsage *usage);

int gv_quota_reset_usage(GV_QuotaManager *mgr, const char *tenant_id);

void gv_quota_config_init(GV_QuotaConfig *config);

/* --- Payload Compression --- */

typedef enum {
    GV_COMPRESS_NONE = 0,
    GV_COMPRESS_LZ4 = 1,
    GV_COMPRESS_ZSTD = 2,
    GV_COMPRESS_SNAPPY = 3
} GV_CompressionType;

typedef struct {
    GV_CompressionType type;
    int level;
    size_t min_size;
} GV_CompressionConfig;

typedef struct {
    uint64_t total_compressed;
    uint64_t total_decompressed;
    uint64_t bytes_in;
    uint64_t bytes_out;
    double avg_ratio;
} GV_CompressionStats;

typedef struct GV_Compressor GV_Compressor;

void gv_compression_config_init(GV_CompressionConfig *config);
GV_Compressor *gv_compression_create(const GV_CompressionConfig *config);
void gv_compression_destroy(GV_Compressor *comp);

size_t gv_compress(GV_Compressor *comp, const void *input, size_t input_len,
                    void *output, size_t output_capacity);

size_t gv_decompress(GV_Compressor *comp, const void *input, size_t input_len,
                      void *output, size_t output_capacity);

size_t gv_compress_bound(const GV_Compressor *comp, size_t input_len);

int gv_compression_get_stats(const GV_Compressor *comp, GV_CompressionStats *stats);

/* --- Webhooks / Change Streams --- */

typedef enum {
    GV_EVENT_INSERT = 1,
    GV_EVENT_UPDATE = 2,
    GV_EVENT_DELETE = 4,
    GV_EVENT_ALL = 7
} GV_EventType;

typedef struct {
    GV_EventType event_type;
    size_t vector_index;
    uint64_t timestamp;
    const char *collection;
} GV_Event;

typedef struct {
    char *url;
    GV_EventType event_mask;
    char *secret;
    int max_retries;
    int timeout_ms;
    int active;
} GV_WebhookConfig;

typedef struct GV_WebhookManager GV_WebhookManager;

GV_WebhookManager *gv_webhook_create(void);
void gv_webhook_destroy(GV_WebhookManager *mgr);

int gv_webhook_register(GV_WebhookManager *mgr, const char *webhook_id, const GV_WebhookConfig *config);
int gv_webhook_unregister(GV_WebhookManager *mgr, const char *webhook_id);
int gv_webhook_pause(GV_WebhookManager *mgr, const char *webhook_id);
int gv_webhook_resume(GV_WebhookManager *mgr, const char *webhook_id);

int gv_webhook_list(const GV_WebhookManager *mgr, char ***out_ids, size_t *out_count);
void gv_webhook_free_list(char **ids, size_t count);

int gv_webhook_fire(GV_WebhookManager *mgr, const GV_Event *event);

int gv_webhook_subscribe(GV_WebhookManager *mgr, GV_EventType mask, void *cb, void *user_data);
int gv_webhook_unsubscribe(GV_WebhookManager *mgr, void *cb);

typedef struct {
    uint64_t events_fired;
    uint64_t webhooks_delivered;
    uint64_t webhooks_failed;
    uint64_t callbacks_invoked;
} GV_WebhookStats;

int gv_webhook_get_stats(const GV_WebhookManager *mgr, GV_WebhookStats *stats);

/* --- RBAC Refinements --- */

typedef enum {
    GV_PERM_READ = 1,
    GV_PERM_WRITE = 2,
    GV_PERM_DELETE = 4,
    GV_PERM_ADMIN = 8,
    GV_PERM_ALL = 15
} GV_Permission;

typedef struct {
    char *resource;
    uint32_t permissions;
} GV_RBACRule;

typedef struct {
    char *role_name;
    GV_RBACRule *rules;
    size_t rule_count;
    int inherits_from;
} GV_Role;

typedef struct {
    char *user_id;
    char **role_names;
    size_t role_count;
} GV_UserRoles;

typedef struct GV_RBACManager GV_RBACManager;

GV_RBACManager *gv_rbac_create(void);
void gv_rbac_destroy(GV_RBACManager *mgr);

int gv_rbac_create_role(GV_RBACManager *mgr, const char *role_name);
int gv_rbac_delete_role(GV_RBACManager *mgr, const char *role_name);
int gv_rbac_add_rule(GV_RBACManager *mgr, const char *role_name,
                      const char *resource, uint32_t permissions);
int gv_rbac_remove_rule(GV_RBACManager *mgr, const char *role_name, const char *resource);
int gv_rbac_set_inheritance(GV_RBACManager *mgr, const char *role_name, const char *parent_role);

int gv_rbac_assign_role(GV_RBACManager *mgr, const char *user_id, const char *role_name);
int gv_rbac_revoke_role(GV_RBACManager *mgr, const char *user_id, const char *role_name);
int gv_rbac_get_user_roles(const GV_RBACManager *mgr, const char *user_id,
                            char ***out_roles, size_t *out_count);

int gv_rbac_check(const GV_RBACManager *mgr, const char *user_id,
                   const char *resource, GV_Permission required);

int gv_rbac_list_roles(const GV_RBACManager *mgr, char ***out_names, size_t *out_count);
void gv_rbac_free_string_list(char **list, size_t count);

int gv_rbac_init_defaults(GV_RBACManager *mgr);

int gv_rbac_save(const GV_RBACManager *mgr, const char *filepath);
GV_RBACManager *gv_rbac_load(const char *filepath);

/* MMR Reranking */

typedef struct {
    float lambda;
    int distance_type;
} GV_MMRConfig;

typedef struct {
    size_t index;
    float score;
    float relevance;
    float diversity;
} GV_MMRResult;

void gv_mmr_config_init(GV_MMRConfig *config);
int gv_mmr_rerank(const float *query, size_t dimension, const float *candidates, const size_t *candidate_indices, const float *candidate_distances, size_t candidate_count, size_t k, const GV_MMRConfig *config, GV_MMRResult *results);
int gv_mmr_search(const void *db, const float *query, size_t dimension, size_t k, size_t oversample, const GV_MMRConfig *config, GV_MMRResult *results);

/* Custom Ranking */

typedef struct GV_RankExpr GV_RankExpr;

typedef struct {
    const char *name;
    double value;
} GV_RankSignal;

typedef struct {
    size_t index;
    float final_score;
    float vector_score;
} GV_RankedResult;

GV_RankExpr *gv_rank_expr_parse(const char *expression);
GV_RankExpr *gv_rank_expr_create_weighted(size_t n, const char **signal_names, const double *weights);
double gv_rank_expr_eval(const GV_RankExpr *expr, float vector_score, const GV_RankSignal *signals, size_t signal_count);
void gv_rank_expr_destroy(GV_RankExpr *expr);
int gv_rank_search(const void *db, const float *query, size_t dimension, size_t k, size_t oversample, int distance_type, const GV_RankExpr *expr, const GV_RankSignal *per_vector_signals, size_t signal_stride, GV_RankedResult *results);

/* Advanced Quantization */

typedef enum { GV_QUANT_BINARY = 0, GV_QUANT_TERNARY = 1, GV_QUANT_2BIT = 2, GV_QUANT_4BIT = 3, GV_QUANT_8BIT = 4 } GV_QuantType;
typedef enum { GV_QUANT_SYMMETRIC = 0, GV_QUANT_ASYMMETRIC = 1 } GV_QuantMode;

typedef struct {
    GV_QuantType type;
    GV_QuantMode mode;
    int use_rabitq;
    uint64_t rabitq_seed;
} GV_QuantConfig;

typedef struct GV_QuantCodebook GV_QuantCodebook;

void gv_quant_config_init(GV_QuantConfig *config);
GV_QuantCodebook *gv_quant_train(const float *vectors, size_t count, size_t dimension, const GV_QuantConfig *config);
int gv_quant_encode(const GV_QuantCodebook *cb, const float *vector, size_t dimension, uint8_t *codes);
int gv_quant_decode(const GV_QuantCodebook *cb, const uint8_t *codes, size_t dimension, float *output);
float gv_quant_distance(const GV_QuantCodebook *cb, const float *query, size_t dimension, const uint8_t *codes);
float gv_quant_distance_qq(const GV_QuantCodebook *cb, const uint8_t *codes_a, const uint8_t *codes_b, size_t dimension);
size_t gv_quant_code_size(const GV_QuantCodebook *cb, size_t dimension);
int gv_quant_codebook_save(const GV_QuantCodebook *cb, const char *path);
GV_QuantCodebook *gv_quant_codebook_load(const char *path);
void gv_quant_codebook_destroy(GV_QuantCodebook *cb);
float gv_quant_memory_ratio(const GV_QuantCodebook *cb, size_t dimension);

/* Full-Text Search */

typedef enum { GV_FT_ENGLISH = 0, GV_FT_GERMAN = 1, GV_FT_FRENCH = 2, GV_FT_SPANISH = 3, GV_FT_ITALIAN = 4, GV_FT_PORTUGUESE = 5, GV_FT_AUTO = 6 } GV_FTLanguage;

typedef struct {
    GV_FTLanguage language;
    int enable_stemming;
    int enable_phrase_match;
    int use_blockmax_wand;
    size_t block_size;
} GV_FTConfig;

typedef struct {
    size_t doc_id;
    float score;
    size_t *match_positions;
    size_t match_count;
} GV_FTResult;

typedef struct GV_FTIndex GV_FTIndex;

void gv_ft_config_init(GV_FTConfig *config);
GV_FTIndex *gv_ft_create(const GV_FTConfig *config);
void gv_ft_destroy(GV_FTIndex *idx);
int gv_ft_add_document(GV_FTIndex *idx, size_t doc_id, const char *text);
int gv_ft_remove_document(GV_FTIndex *idx, size_t doc_id);
int gv_ft_search(const GV_FTIndex *idx, const char *query, size_t limit, GV_FTResult *results);
int gv_ft_search_phrase(const GV_FTIndex *idx, const char *phrase, size_t limit, GV_FTResult *results);
int gv_ft_stem(const char *word, GV_FTLanguage lang, char *output, size_t output_size);
void gv_ft_free_results(GV_FTResult *results, size_t count);
size_t gv_ft_doc_count(const GV_FTIndex *idx);
int gv_ft_save(const GV_FTIndex *idx, const char *path);
GV_FTIndex *gv_ft_load(const char *path);

typedef enum { GV_TEXT_PREFIX_OFF = 0, GV_TEXT_PREFIX_LAST = 1, GV_TEXT_PREFIX_STAR = 2 } GV_TextPrefixMode;

typedef struct {
    const void *allow;
    GV_TextPrefixMode prefix;
    int fuzzy;
    size_t max_expansions;
} GV_TextSearchOptions;

typedef struct {
    const char *pre_tag;
    const char *post_tag;
    size_t max_length;
    int escape_html;
} GV_TextHighlightOptions;

void text_search_options_init(GV_TextSearchOptions *opts);
void text_highlight_options_init(GV_TextHighlightOptions *opts);
void text_highlight_free(char *s);
int db_text_enable(GV_Database *db, const char *field, const GV_FTConfig *config);
int db_text_disable(GV_Database *db);
int db_text_field(const GV_Database *db, char *out, size_t out_size);
int db_text_search(const GV_Database *db, const char *query, size_t k, const GV_TextSearchOptions *opts, const char *filter_expr, GV_FTResult *results);
int db_text_search_phrase(const GV_Database *db, const char *phrase, size_t k, const GV_TextSearchOptions *opts, const char *filter_expr, GV_FTResult *results);
char *db_text_highlight(const GV_Database *db, size_t id, const char *query, const GV_TextSearchOptions *search, const GV_TextHighlightOptions *opts);
int hybrid_search_opts(GV_HybridSearcher *searcher, const float *query_vector, const char *query_text, size_t k, const GV_TextSearchOptions *opts, const char *filter_expr, GV_HybridResult *results, void *stats);
uint64_t db_compaction_epoch(const GV_Database *db);

/* ONNX Model Serving */

typedef struct {
    const char *model_path;
    int num_threads;
    int use_gpu;
    size_t max_batch_size;
    int optimization_level;
} GV_ONNXConfig;

typedef struct {
    float *data;
    size_t *shape;
    size_t ndim;
    size_t total_elements;
} GV_ONNXTensor;

typedef struct GV_ONNXModel GV_ONNXModel;

int gv_onnx_available(void);
GV_ONNXModel *gv_onnx_load(const GV_ONNXConfig *config);
void gv_onnx_destroy(GV_ONNXModel *model);
int gv_onnx_infer(GV_ONNXModel *model, const GV_ONNXTensor *inputs, size_t input_count, GV_ONNXTensor *outputs, size_t output_count);
int gv_onnx_rerank(GV_ONNXModel *model, const char *query_text, const char **doc_texts, size_t doc_count, float *scores);
int gv_onnx_embed(GV_ONNXModel *model, const char **texts, size_t text_count, float *embeddings, size_t dimension);
GV_ONNXTensor gv_onnx_tensor_create(const size_t *shape, size_t ndim);
void gv_onnx_tensor_destroy(GV_ONNXTensor *tensor);
int gv_onnx_get_input_info(const GV_ONNXModel *model, size_t *input_count, char ***input_names);
int gv_onnx_get_output_info(const GV_ONNXModel *model, size_t *output_count, char ***output_names);

/* Agentic Interfaces */

typedef enum { GV_AGENT_QUERY = 0, GV_AGENT_TRANSFORM = 1, GV_AGENT_PERSONALIZE = 2 } GV_AgentType;

typedef struct {
    GV_AgentType agent_type;
    const char *llm_provider;
    const char *api_key;
    const char *model;
    float temperature;
    int max_retries;
    const char *system_prompt_override;
} GV_AgentConfig;

typedef struct {
    int success;
    char *response_text;
    size_t *result_indices;
    float *result_distances;
    size_t result_count;
    char *generated_filter;
    char *error_message;
} GV_AgentResult;

typedef struct GV_Agent GV_Agent;

GV_Agent *gv_agent_create(const void *db, const GV_AgentConfig *config);
void gv_agent_destroy(GV_Agent *agent);
GV_AgentResult *gv_agent_query(GV_Agent *agent, const char *natural_language_query, size_t k);
GV_AgentResult *gv_agent_transform(GV_Agent *agent, const char *natural_language_instruction);
GV_AgentResult *gv_agent_personalize(GV_Agent *agent, const char *query, const char *user_profile_json, size_t k);
void gv_agent_free_result(GV_AgentResult *result);
void gv_agent_set_schema_hint(GV_Agent *agent, const char *schema_json);

/* MUVERA Encoder */

typedef struct {
    size_t token_dimension;
    size_t num_projections;
    size_t output_dimension;
    uint64_t seed;
    int normalize;
} GV_MuveraConfig;

typedef struct GV_MuveraEncoder GV_MuveraEncoder;

void gv_muvera_config_init(GV_MuveraConfig *config);
GV_MuveraEncoder *gv_muvera_create(const GV_MuveraConfig *config);
void gv_muvera_destroy(GV_MuveraEncoder *enc);
int gv_muvera_encode(const GV_MuveraEncoder *enc, const float *tokens, size_t num_tokens, float *output);
size_t gv_muvera_output_dimension(const GV_MuveraEncoder *enc);
int gv_muvera_encode_batch(const GV_MuveraEncoder *enc, const float **token_sets, const size_t *token_counts, size_t batch_size, float *outputs);
int gv_muvera_save(const GV_MuveraEncoder *enc, const char *path);
GV_MuveraEncoder *gv_muvera_load(const char *path);

/* Enterprise SSO */

typedef enum { GV_SSO_OIDC = 0, GV_SSO_SAML = 1 } GV_SSOProvider;

typedef struct {
    GV_SSOProvider provider;
    const char *issuer_url;
    const char *client_id;
    const char *client_secret;
    const char *oidc_rsa_public_key_pem;
    const char *redirect_uri;
    const char *saml_metadata_url;
    const char *saml_entity_id;
    const char *saml_idp_cert_pem;
    int disable_tls_verify;
    size_t token_ttl;
    const char *allowed_groups;
    const char *admin_groups;
} GV_SSOConfig;

typedef struct {
    char *subject;
    char *email;
    char *name;
    char **groups;
    size_t group_count;
    uint64_t issued_at;
    uint64_t expires_at;
    int is_admin;
} GV_SSOToken;

typedef struct GV_SSOManager GV_SSOManager;

GV_SSOManager *gv_sso_create(const GV_SSOConfig *config);
void gv_sso_destroy(GV_SSOManager *mgr);
int gv_sso_discover(GV_SSOManager *mgr);
int gv_sso_get_auth_url(const GV_SSOManager *mgr, const char *state, char *url, size_t url_size);
int gv_sso_get_auth_url_nonce(const GV_SSOManager *mgr, const char *state, const char *nonce, char *url, size_t url_size);
GV_SSOToken *gv_sso_exchange_code_nonce(GV_SSOManager *mgr, const char *auth_code, const char *expected_nonce);
GV_SSOToken *gv_sso_validate_token_nonce(GV_SSOManager *mgr, const char *token_string, const char *expected_nonce);
GV_SSOToken *gv_sso_exchange_code(GV_SSOManager *mgr, const char *auth_code);
GV_SSOToken *gv_sso_validate_token(GV_SSOManager *mgr, const char *token_string);
GV_SSOToken *gv_sso_refresh_token(GV_SSOManager *mgr, const char *refresh_token);
void gv_sso_free_token(GV_SSOToken *token);
int gv_sso_has_group(const GV_SSOToken *token, const char *group);

/* Tiered Multitenancy */

typedef enum { GV_TIER_SHARED = 0, GV_TIER_DEDICATED = 1, GV_TIER_PREMIUM = 2 } GV_TenantTier;

typedef struct {
    size_t shared_max_vectors;
    size_t dedicated_max_vectors;
    size_t shared_max_memory_mb;
    size_t dedicated_max_memory_mb;
} GV_TierThresholds;

typedef struct {
    GV_TierThresholds thresholds;
    int auto_promote;
    int auto_demote;
    size_t max_shared_tenants;
    size_t max_total_tenants;
} GV_TieredTenantConfig;

typedef struct {
    const char *tenant_id;
    GV_TenantTier tier;
    size_t vector_count;
    size_t memory_bytes;
    uint64_t created_at;
    uint64_t last_active;
    double qps_avg;
} GV_TenantInfo;

typedef struct GV_TieredManager GV_TieredManager;

void gv_tiered_config_init(GV_TieredTenantConfig *config);
GV_TieredManager *gv_tiered_create(const GV_TieredTenantConfig *config);
void gv_tiered_destroy(GV_TieredManager *mgr);
int gv_tiered_add_tenant(GV_TieredManager *mgr, const char *tenant_id, GV_TenantTier initial_tier);
int gv_tiered_remove_tenant(GV_TieredManager *mgr, const char *tenant_id);
int gv_tiered_promote(GV_TieredManager *mgr, const char *tenant_id, GV_TenantTier new_tier);
int gv_tiered_get_info(const GV_TieredManager *mgr, const char *tenant_id, GV_TenantInfo *info);
int gv_tiered_record_usage(GV_TieredManager *mgr, const char *tenant_id, size_t vectors_delta, size_t memory_delta);
int gv_tiered_check_promote(GV_TieredManager *mgr);
int gv_tiered_list_tenants(const GV_TieredManager *mgr, GV_TenantTier tier, GV_TenantInfo *out, size_t max_count);
size_t gv_tiered_tenant_count(const GV_TieredManager *mgr);
int gv_tiered_save(const GV_TieredManager *mgr, const char *path);
GV_TieredManager *gv_tiered_load(const char *path);

/* Integrated Inference */

typedef struct {
    const char *embed_provider;
    const char *api_key;
    const char *model;
    size_t dimension;
    int distance_type;
    size_t cache_size;
} GV_InferenceConfig;

typedef struct {
    size_t index;
    float distance;
    char *text;
    char *metadata_json;
} GV_InferenceResult;

typedef struct GV_InferenceEngine GV_InferenceEngine;

void gv_inference_config_init(GV_InferenceConfig *config);
GV_InferenceEngine *gv_inference_create(void *db, const GV_InferenceConfig *config);
void gv_inference_destroy(GV_InferenceEngine *eng);
int gv_inference_add(GV_InferenceEngine *eng, const char *text, const char *metadata_json);
int gv_inference_add_batch(GV_InferenceEngine *eng, const char **texts, const char **metadata_jsons, size_t count);
int gv_inference_search(GV_InferenceEngine *eng, const char *query_text, size_t k, GV_InferenceResult *results);
int gv_inference_search_filtered(GV_InferenceEngine *eng, const char *query_text, size_t k, const char *filter_expr, GV_InferenceResult *results);
int gv_inference_upsert(GV_InferenceEngine *eng, size_t index, const char *text, const char *metadata_json);
void gv_inference_free_results(GV_InferenceResult *results, size_t count);

/* JSON Path Indexing */

typedef enum { GV_JSON_PATH_STRING = 0, GV_JSON_PATH_INT = 1, GV_JSON_PATH_FLOAT = 2, GV_JSON_PATH_BOOL = 3 } GV_JSONPathType;

typedef struct {
    const char *path;
    GV_JSONPathType type;
} GV_JSONPathConfig;

typedef struct GV_JSONPathIndex GV_JSONPathIndex;

GV_JSONPathIndex *gv_json_index_create(void);
void gv_json_index_destroy(GV_JSONPathIndex *idx);
int gv_json_index_add_path(GV_JSONPathIndex *idx, const GV_JSONPathConfig *config);
int gv_json_index_remove_path(GV_JSONPathIndex *idx, const char *path);
int gv_json_index_insert(GV_JSONPathIndex *idx, size_t vector_index, const char *json_str);
int gv_json_index_remove(GV_JSONPathIndex *idx, size_t vector_index);
int gv_json_index_lookup_string(const GV_JSONPathIndex *idx, const char *path, const char *value, size_t *out_indices, size_t max_count);
int gv_json_index_lookup_int_range(const GV_JSONPathIndex *idx, const char *path, int64_t min_val, int64_t max_val, size_t *out_indices, size_t max_count);
int gv_json_index_lookup_float_range(const GV_JSONPathIndex *idx, const char *path, double min_val, double max_val, size_t *out_indices, size_t max_count);
size_t gv_json_index_count(const GV_JSONPathIndex *idx, const char *path);
int gv_json_index_save(const GV_JSONPathIndex *idx, const char *path_file);
GV_JSONPathIndex *gv_json_index_load(const char *path_file);

/* Change Data Capture */

typedef enum { GV_CDC_INSERT = 1, GV_CDC_UPDATE = 2, GV_CDC_DELETE = 4, GV_CDC_SNAPSHOT = 8, GV_CDC_ALL = 15 } GV_CDCEventType;

typedef struct {
    uint64_t sequence_number;
    GV_CDCEventType type;
    size_t vector_index;
    uint64_t timestamp;
    const float *vector_data;
    size_t dimension;
    const char *metadata_json;
} GV_CDCEvent;

typedef struct {
    size_t ring_buffer_size;
    int persist_to_file;
    const char *log_path;
    size_t max_log_size_mb;
    int include_vector_data;
} GV_CDCConfig;

typedef struct {
    uint64_t sequence_number;
} GV_CDCCursor;

typedef struct GV_CDCStream GV_CDCStream;

void gv_cdc_config_init(GV_CDCConfig *config);
GV_CDCStream *gv_cdc_create(const GV_CDCConfig *config);
void gv_cdc_destroy(GV_CDCStream *stream);
int gv_cdc_publish(GV_CDCStream *stream, const GV_CDCEvent *event);
int gv_cdc_subscribe(GV_CDCStream *stream, uint32_t event_mask, void *callback, void *user_data);
int gv_cdc_unsubscribe(GV_CDCStream *stream, int subscriber_id);

/* Attach CDC / webhook sinks to a database so mutations emit change events.
 * (Declared here, after both opaque typedefs are known.) */
void gv_db_set_bulk_load(GV_Database *db, int on);
void gv_db_set_cdc_stream(GV_Database *db, GV_CDCStream *stream);
GV_CDCStream *gv_db_get_cdc_stream(const GV_Database *db);
void gv_db_set_webhook_manager(GV_Database *db, GV_WebhookManager *mgr);
GV_WebhookManager *gv_db_get_webhook_manager(const GV_Database *db);
int gv_cdc_poll(GV_CDCStream *stream, GV_CDCCursor *cursor, GV_CDCEvent *events, size_t max_events);
GV_CDCCursor gv_cdc_get_cursor(const GV_CDCStream *stream);
GV_CDCCursor gv_cdc_cursor_from_sequence(uint64_t seq);
size_t gv_cdc_pending_count(const GV_CDCStream *stream, const GV_CDCCursor *cursor);

/* Embedded/Edge Mode */

typedef enum { GV_EMBEDDED_FLAT = 0, GV_EMBEDDED_HNSW = 1, GV_EMBEDDED_LSH = 2 } GV_EmbeddedIndexType;

typedef struct {
    size_t dimension;
    GV_EmbeddedIndexType index_type;
    size_t max_vectors;
    size_t memory_limit_mb;
    int mmap_storage;
    const char *storage_path;
    int quantize;
} GV_EmbeddedConfig;

typedef struct {
    size_t index;
    float distance;
} GV_EmbeddedResult;

typedef struct GV_EmbeddedDB GV_EmbeddedDB;

void gv_embedded_config_init(GV_EmbeddedConfig *config);
GV_EmbeddedDB *gv_embedded_open(const GV_EmbeddedConfig *config);
void gv_embedded_close(GV_EmbeddedDB *db);
int gv_embedded_add(GV_EmbeddedDB *db, const float *vector);
int gv_embedded_add_with_id(GV_EmbeddedDB *db, size_t id, const float *vector);
int gv_embedded_search(const GV_EmbeddedDB *db, const float *query, size_t k, int distance_type, GV_EmbeddedResult *results);
int gv_embedded_delete(GV_EmbeddedDB *db, size_t index);
int gv_embedded_get(const GV_EmbeddedDB *db, size_t index, float *output);
size_t gv_embedded_count(const GV_EmbeddedDB *db);
size_t gv_embedded_memory_usage(const GV_EmbeddedDB *db);
int gv_embedded_save(const GV_EmbeddedDB *db, const char *path);
GV_EmbeddedDB *gv_embedded_load(const char *path);
int gv_embedded_compact(GV_EmbeddedDB *db);

/* Conditional Updates */

typedef enum { GV_COND_VERSION_EQ = 0, GV_COND_VERSION_LT = 1, GV_COND_METADATA_EQ = 2, GV_COND_METADATA_EXISTS = 3, GV_COND_METADATA_NOT_EXISTS = 4, GV_COND_NOT_DELETED = 5 } GV_ConditionType;

typedef struct {
    GV_ConditionType type;
    const char *field_name;
    const char *field_value;
    uint64_t version;
} GV_Condition;

typedef struct {
    size_t index;
    uint64_t version;
    uint64_t updated_at;
} GV_VersionedVector;

typedef struct GV_CondManager GV_CondManager;

GV_CondManager *gv_cond_create(void *db);
void gv_cond_destroy(GV_CondManager *mgr);
int gv_cond_update_vector(GV_CondManager *mgr, size_t index, const float *new_data, size_t dimension, const GV_Condition *conditions, size_t condition_count);
int gv_cond_update_metadata(GV_CondManager *mgr, size_t index, const char *key, const char *value, const GV_Condition *conditions, size_t condition_count);
int gv_cond_delete(GV_CondManager *mgr, size_t index, const GV_Condition *conditions, size_t condition_count);
uint64_t gv_cond_get_version(const GV_CondManager *mgr, size_t index);
int gv_cond_batch_update(GV_CondManager *mgr, const size_t *indices, const float **vectors, const GV_Condition **conditions, const size_t *condition_counts, size_t batch_size, int *results);
int gv_cond_migrate_embedding(GV_CondManager *mgr, size_t index, const float *new_embedding, size_t dimension, uint64_t expected_version);

/* Time Travel */

typedef struct {
    size_t max_versions;
    size_t max_storage_mb;
    int auto_gc;
    size_t gc_keep_count;
} GV_TimeTravelConfig;

typedef struct {
    uint64_t version_id;
    uint64_t timestamp;
    size_t vector_count;
    char description[128];
} GV_VersionEntry;

typedef struct GV_TimeTravelManager GV_TimeTravelManager;

void gv_tt_config_init(GV_TimeTravelConfig *config);
GV_TimeTravelManager *gv_tt_create(const GV_TimeTravelConfig *config);
void gv_tt_destroy(GV_TimeTravelManager *mgr);
uint64_t gv_tt_record_insert(GV_TimeTravelManager *mgr, size_t index, const float *vector, size_t dimension);
uint64_t gv_tt_record_update(GV_TimeTravelManager *mgr, size_t index, const float *old_vector, const float *new_vector, size_t dimension);
uint64_t gv_tt_record_delete(GV_TimeTravelManager *mgr, size_t index, const float *vector, size_t dimension);
int gv_tt_query_at_version(const GV_TimeTravelManager *mgr, uint64_t version_id, size_t index, float *output, size_t dimension);
int gv_tt_query_at_timestamp(const GV_TimeTravelManager *mgr, uint64_t timestamp, size_t index, float *output, size_t dimension);
size_t gv_tt_count_at_version(const GV_TimeTravelManager *mgr, uint64_t version_id);
uint64_t gv_tt_current_version(const GV_TimeTravelManager *mgr);
int gv_tt_list_versions(const GV_TimeTravelManager *mgr, GV_VersionEntry *out, size_t max_count);
int gv_tt_gc(GV_TimeTravelManager *mgr);
int gv_tt_save(const GV_TimeTravelManager *mgr, const char *path);
GV_TimeTravelManager *gv_tt_load(const char *path);

/* Multimodal Storage */

typedef enum { GV_MEDIA_IMAGE = 0, GV_MEDIA_AUDIO = 1, GV_MEDIA_VIDEO = 2, GV_MEDIA_DOCUMENT = 3, GV_MEDIA_BLOB = 4 } GV_MediaType;

typedef struct {
    const char *storage_dir;
    size_t max_blob_size_mb;
    int deduplicate;
    int compress_blobs;
} GV_MediaConfig;

typedef struct {
    size_t vector_index;
    GV_MediaType type;
    char *filename;
    size_t file_size;
    char hash[65];
    uint64_t created_at;
    char *mime_type;
} GV_MediaEntry;

typedef struct GV_MediaStore GV_MediaStore;

void gv_media_config_init(GV_MediaConfig *config);
GV_MediaStore *gv_media_create(const GV_MediaConfig *config);
void gv_media_destroy(GV_MediaStore *store);
int gv_media_store_blob(GV_MediaStore *store, size_t vector_index, GV_MediaType type, const void *data, size_t data_size, const char *filename, const char *mime_type);
int gv_media_store_file(GV_MediaStore *store, size_t vector_index, GV_MediaType type, const char *file_path);
int gv_media_retrieve(const GV_MediaStore *store, size_t vector_index, void *buffer, size_t buffer_size, size_t *actual_size);
int gv_media_get_path(const GV_MediaStore *store, size_t vector_index, char *path, size_t path_size);
int gv_media_get_info(const GV_MediaStore *store, size_t vector_index, GV_MediaEntry *entry);
int gv_media_delete(GV_MediaStore *store, size_t vector_index);
int gv_media_exists(const GV_MediaStore *store, size_t vector_index);
size_t gv_media_count(const GV_MediaStore *store);
size_t gv_media_total_size(const GV_MediaStore *store);
int gv_media_save_index(const GV_MediaStore *store, const char *path);
GV_MediaStore *gv_media_load_index(const char *index_path, const char *storage_dir);

/* SQL Interface */

typedef struct {
    size_t *indices;
    float *distances;
    char **metadata_jsons;
    char **column_values;
    size_t row_count;
    size_t column_count;
    char **column_names;
} GV_SQLResult;

typedef struct GV_SQLEngine GV_SQLEngine;

GV_SQLEngine *gv_sql_create(void *db);
void gv_sql_destroy(GV_SQLEngine *eng);
int gv_sql_execute(GV_SQLEngine *eng, const char *query, GV_SQLResult *result);
void gv_sql_free_result(GV_SQLResult *result);
const char *gv_sql_last_error(const GV_SQLEngine *eng);
int gv_sql_explain(GV_SQLEngine *eng, const char *query, char *plan, size_t plan_size);

/* Phased Ranking Pipeline */

typedef enum { GV_PHASE_ANN = 0, GV_PHASE_RERANK_EXPR = 1, GV_PHASE_RERANK_MMR = 2, GV_PHASE_RERANK_CALLBACK = 3, GV_PHASE_FILTER = 4 } GV_PhaseType;

typedef struct {
    size_t index;
    float score;
    int phase_reached;
} GV_PhasedResult;

typedef struct {
    size_t *phase_input_counts;
    size_t *phase_output_counts;
    double *phase_latencies_ms;
    size_t phase_count;
    double total_latency_ms;
} GV_PipelineStats;

typedef struct GV_Filter GV_Filter;
GV_Filter *filter_parse(const char *expr);
void filter_destroy(GV_Filter *filter);

typedef float (*GV_RerankCallback)(size_t index, float current_score, const void *user_data);
typedef struct {
    GV_PhaseType type;
    size_t output_k;
    union {
        struct { int distance_type; size_t ef_search; } ann;
        struct { const char *expression; } expr;
        struct { float lambda; } mmr;
        struct { GV_RerankCallback fn; void *data; } callback;
        struct { const char *filter_expr; } filter;
        struct { void *codebook; const uint8_t *codes; size_t code_stride; size_t codes_count; } quant;
    } params;
} GV_PhaseConfig;

typedef struct GV_Pipeline GV_Pipeline;

GV_Pipeline *gv_pipeline_create(const void *db);
void gv_pipeline_destroy(GV_Pipeline *pipe);
int gv_pipeline_add_phase(GV_Pipeline *pipe, const GV_PhaseConfig *config);
void gv_pipeline_clear_phases(GV_Pipeline *pipe);
size_t gv_pipeline_phase_count(const GV_Pipeline *pipe);
int gv_pipeline_execute(GV_Pipeline *pipe, const float *query, size_t dimension, size_t final_k, GV_PhasedResult *results);
int gv_pipeline_get_stats(const GV_Pipeline *pipe, GV_PipelineStats *stats);
void gv_pipeline_free_stats(GV_PipelineStats *stats);

/* Learned Sparse Index */

typedef struct {
    size_t vocab_size;
    size_t max_nonzeros;
    int use_wand;
    size_t wand_block_size;
} GV_LearnedSparseConfig;

typedef struct {
    size_t doc_index;
    float score;
} GV_LearnedSparseResult;

typedef struct {
    size_t doc_count;
    size_t total_postings;
    double avg_doc_length;
    size_t vocab_used;
} GV_LearnedSparseStats;

typedef struct GV_LearnedSparseIndex GV_LearnedSparseIndex;

void gv_ls_config_init(GV_LearnedSparseConfig *config);
GV_LearnedSparseIndex *gv_ls_create(const GV_LearnedSparseConfig *config);
void gv_ls_destroy(GV_LearnedSparseIndex *idx);
int gv_ls_insert(GV_LearnedSparseIndex *idx, const GV_SparseEntry *entries, size_t count);
int gv_ls_delete(GV_LearnedSparseIndex *idx, size_t doc_id);
int gv_ls_search(const GV_LearnedSparseIndex *idx, const GV_SparseEntry *query, size_t query_count, size_t k, GV_LearnedSparseResult *results);
int gv_ls_search_with_threshold(const GV_LearnedSparseIndex *idx, const GV_SparseEntry *query, size_t query_count, float min_score, size_t k, GV_LearnedSparseResult *results);
int gv_ls_get_stats(const GV_LearnedSparseIndex *idx, GV_LearnedSparseStats *stats);
size_t gv_ls_count(const GV_LearnedSparseIndex *idx);
int gv_ls_save(const GV_LearnedSparseIndex *idx, const char *path);
GV_LearnedSparseIndex *gv_ls_load(const char *path);

/* Graph Database */

typedef enum { GV_PROP_NULL = 0, GV_PROP_STRING, GV_PROP_INT64, GV_PROP_FLOAT64, GV_PROP_BOOL, GV_PROP_BLOB } GV_PropType;
typedef struct {
    GV_PropType type;
    union {
        char *s;
        int64_t i;
        double f;
        int b;
        struct { uint8_t *data; size_t len; } blob;
    } as;
} GV_PropValue;

typedef struct GV_GraphProp {
    char *key;
    GV_PropValue value;
    struct GV_GraphProp *next;
} GV_GraphProp;

typedef struct {
    uint64_t edge_id;
    uint64_t neighbor_id;
} GV_GraphEdgeRef;

typedef struct {
    uint64_t node_id;
    char *label;
    char **labels;
    size_t label_count;
    size_t label_cap;
    GV_GraphProp *properties;
    size_t prop_count;
    GV_GraphEdgeRef *out_edges;
    size_t out_count;
    size_t out_cap;
    GV_GraphEdgeRef *in_edges;
    size_t in_count;
    size_t in_cap;
} GV_GraphNode;

typedef struct {
    uint64_t edge_id;
    uint64_t source_id;
    uint64_t target_id;
    char *label;
    char **labels;
    size_t label_count;
    size_t label_cap;
    float weight;
    GV_GraphProp *properties;
    size_t prop_count;
} GV_GraphEdge;

typedef struct {
    uint64_t *node_ids;
    uint64_t *edge_ids;
    size_t length;
    float total_weight;
} GV_GraphPath;

typedef struct {
    size_t node_bucket_count;
    size_t edge_bucket_count;
    int enforce_referential_integrity;
} GV_GraphDBConfig;

typedef struct GV_GraphDB GV_GraphDB;

void gv_graph_config_init(GV_GraphDBConfig *config);
GV_GraphDB *gv_graph_create(const GV_GraphDBConfig *config);
void gv_graph_destroy(GV_GraphDB *g);

uint64_t gv_graph_add_node(GV_GraphDB *g, const char *label);
int gv_graph_remove_node(GV_GraphDB *g, uint64_t node_id);
const GV_GraphNode *gv_graph_get_node(const GV_GraphDB *g, uint64_t node_id);
int gv_graph_set_node_prop(GV_GraphDB *g, uint64_t node_id, const char *key, const char *value);
char *gv_graph_copy_node_label(const GV_GraphDB *g, uint64_t node_id);
char *gv_graph_copy_node_prop(const GV_GraphDB *g, uint64_t node_id, const char *key);
int gv_graph_copy_edge(const GV_GraphDB *g, uint64_t edge_id, uint64_t *source, uint64_t *target, float *weight, char **label);
char *gv_graph_copy_edge_prop(const GV_GraphDB *g, uint64_t edge_id, const char *key);
const char *gv_graph_get_node_prop(const GV_GraphDB *g, uint64_t node_id, const char *key);
int gv_graph_find_nodes_by_label(const GV_GraphDB *g, const char *label, uint64_t *out_ids, size_t max_count);

uint64_t gv_graph_add_edge(GV_GraphDB *g, uint64_t source, uint64_t target, const char *label, float weight);
int gv_graph_remove_edge(GV_GraphDB *g, uint64_t edge_id);
const GV_GraphEdge *gv_graph_get_edge(const GV_GraphDB *g, uint64_t edge_id);
int gv_graph_set_edge_prop(GV_GraphDB *g, uint64_t edge_id, const char *key, const char *value);
const char *gv_graph_get_edge_prop(const GV_GraphDB *g, uint64_t edge_id, const char *key);
int gv_graph_get_edges_out(const GV_GraphDB *g, uint64_t node_id, uint64_t *out_ids, size_t max_count);
int gv_graph_get_edges_in(const GV_GraphDB *g, uint64_t node_id, uint64_t *out_ids, size_t max_count);
int gv_graph_get_neighbors(const GV_GraphDB *g, uint64_t node_id, uint64_t *out_ids, size_t max_count);

int gv_graph_bfs(const GV_GraphDB *g, uint64_t start, size_t max_depth, uint64_t *out_ids, size_t max_count);
int gv_graph_dfs(const GV_GraphDB *g, uint64_t start, size_t max_depth, uint64_t *out_ids, size_t max_count);
int gv_graph_shortest_path(const GV_GraphDB *g, uint64_t from, uint64_t to, GV_GraphPath *path);
int gv_graph_all_paths(const GV_GraphDB *g, uint64_t from, uint64_t to, size_t max_depth, GV_GraphPath *paths, size_t max_paths);
void gv_graph_free_path(GV_GraphPath *path);

float gv_graph_pagerank(const GV_GraphDB *g, uint64_t node_id, size_t iterations, float damping);
size_t gv_graph_degree(const GV_GraphDB *g, uint64_t node_id);
size_t gv_graph_in_degree(const GV_GraphDB *g, uint64_t node_id);
size_t gv_graph_out_degree(const GV_GraphDB *g, uint64_t node_id);
int gv_graph_connected_components(const GV_GraphDB *g, uint64_t *component_ids, size_t max_count);
float gv_graph_clustering_coefficient(const GV_GraphDB *g, uint64_t node_id);

size_t gv_graph_node_count(const GV_GraphDB *g);
int gv_graph_get_all_node_ids(const GV_GraphDB *g, uint64_t *out_ids, size_t max_count);
size_t gv_graph_edge_count(const GV_GraphDB *g);

int gv_graph_save(const GV_GraphDB *g, const char *path);
GV_GraphDB *gv_graph_load(const char *path);

int gv_graph_wal_attach(GV_GraphDB *g, const char *snapshot_path);
int gv_graph_wal_checkpoint(GV_GraphDB *g);
uint64_t gv_graph_version(const GV_GraphDB *g);

/* Knowledge Graph */

typedef struct GV_KnowledgeGraph GV_KnowledgeGraph;

typedef struct GV_KGProp {
    char *key;
    GV_PropValue value;
    struct GV_KGProp *next;
} GV_KGProp;

typedef struct {
    uint64_t entity_id;
    char *name;
    char *type;
    float *embedding;
    size_t dimension;
    GV_KGProp *properties;
    size_t prop_count;
    uint64_t created_at;
    float confidence;
} GV_KGEntity;

typedef struct {
    uint64_t relation_id;
    uint64_t subject_id;
    uint64_t object_id;
    char *predicate;
    float weight;
    GV_KGProp *properties;
    uint64_t created_at;
} GV_KGRelation;

typedef struct {
    uint64_t subject_id;
    char *subject_name;
    char *predicate;
    uint64_t object_id;
    char *object_name;
    float score;
} GV_KGTriple;

typedef struct {
    size_t entity_bucket_count;
    size_t relation_bucket_count;
    size_t embedding_dimension;
    float similarity_threshold;
    float link_prediction_threshold;
    size_t max_entities;
} GV_KGConfig;

typedef struct {
    uint64_t *entity_ids;
    size_t entity_count;
    uint64_t *relation_ids;
    size_t relation_count;
} GV_KGSubgraph;

typedef struct {
    uint64_t entity_id;
    char *name;
    char *type;
    float similarity;
} GV_KGSearchResult;

typedef struct {
    uint64_t entity_a;
    uint64_t entity_b;
    char *predicted_predicate;
    float confidence;
} GV_KGLinkPrediction;

typedef struct {
    size_t entity_count;
    size_t relation_count;
    size_t triple_count;
    size_t type_count;
    size_t predicate_count;
    size_t embedding_count;
} GV_KGStats;

void gv_kg_config_init(GV_KGConfig *config);
GV_KnowledgeGraph *gv_kg_create(const GV_KGConfig *config);
void gv_kg_destroy(GV_KnowledgeGraph *kg);

/* ---- cypher (query language over the knowledge graph) ---- */
typedef struct {
    char **column_names;
    size_t column_count;
    char **column_values;
    size_t row_count;
    size_t nodes_created;
    size_t relationships_created;
} GV_CypherResult;
typedef struct GV_CypherEngine GV_CypherEngine;
GV_CypherEngine *gv_cypher_create(GV_KnowledgeGraph *kg);
void gv_cypher_destroy(GV_CypherEngine *eng);
int gv_cypher_set_parameter(GV_CypherEngine *eng, const char *name, const char *value);
int gv_cypher_execute(GV_CypherEngine *eng, const char *query, GV_CypherResult *result);
void gv_cypher_free_result(GV_CypherResult *result);
const char *gv_cypher_last_error(const GV_CypherEngine *eng);

const GV_GraphDB *kg_graph(const GV_KnowledgeGraph *kg);

/* ---- graph algorithms ---- */
typedef struct {
    uint64_t *node_ids;
    double   *scores;
    size_t    count;
} GV_GraphNodeScores;
void graph_node_scores_free(GV_GraphNodeScores *s);
typedef struct {
    uint64_t *node_ids;
    int64_t  *labels;
    size_t    count;
    size_t    num_labels;
} GV_GraphNodeLabels;
void graph_node_labels_free(GV_GraphNodeLabels *l);
typedef struct {
    uint64_t *node_ids;
    float    *vectors;
    size_t    count;
    size_t    dim;
} GV_GraphEmbeddings;
void graph_embeddings_free(GV_GraphEmbeddings *e);
typedef struct {
    uint64_t *edge_ids;
    size_t    count;
    double    total_weight;
} GV_GraphEdgeSet;
void graph_edge_set_free(GV_GraphEdgeSet *s);
int graph_betweenness_centrality(const GV_GraphDB *g, int weighted, int directed, GV_GraphNodeScores *out);
int graph_betweenness_centrality_approx(const GV_GraphDB *g, int weighted, int directed, size_t num_pivots, GV_GraphNodeScores *out);
int graph_closeness_centrality(const GV_GraphDB *g, int weighted, int directed, GV_GraphNodeScores *out);
int graph_harmonic_centrality(const GV_GraphDB *g, int weighted, int directed, GV_GraphNodeScores *out);
int graph_eigenvector_centrality(const GV_GraphDB *g, size_t max_iters, double tol, GV_GraphNodeScores *out);
int graph_degree_centrality(const GV_GraphDB *g, int mode, GV_GraphNodeScores *out);
int graph_pagerank_all(const GV_GraphDB *g, size_t iters, double damping, GV_GraphNodeScores *out);
int graph_personalized_pagerank(const GV_GraphDB *g, const uint64_t *sources, size_t num_sources, size_t iters, double damping, GV_GraphNodeScores *out);
int graph_article_rank(const GV_GraphDB *g, size_t iters, double damping, GV_GraphNodeScores *out);
int graph_hits(const GV_GraphDB *g, size_t iters, double tol, GV_GraphNodeScores *hubs, GV_GraphNodeScores *authorities);
int graph_khop_reachable(const GV_GraphDB *g, const uint64_t *sources, size_t num_sources, size_t k, int directed, GV_GraphNodeScores *out);
int graph_spread_activation(const GV_GraphDB *g, const uint64_t *seeds, size_t num_seeds, size_t iters, double decay, int directed, int weighted, GV_GraphNodeScores *out);
int graph_label_propagation(const GV_GraphDB *g, size_t max_iters, GV_GraphNodeLabels *out);
int graph_louvain(const GV_GraphDB *g, size_t max_passes, GV_GraphNodeLabels *out);
int graph_leiden(const GV_GraphDB *g, size_t max_levels, GV_GraphNodeLabels *out);
int graph_triangle_count(const GV_GraphDB *g, GV_GraphNodeScores *out, uint64_t *total);
int graph_kcore(const GV_GraphDB *g, GV_GraphNodeLabels *out);
int graph_strongly_connected_components(const GV_GraphDB *g, GV_GraphNodeLabels *out);
int graph_single_source_shortest_path(const GV_GraphDB *g, uint64_t source, int weighted, int directed, GV_GraphNodeScores *out);
typedef double (*GV_GraphHeuristic)(uint64_t node_id, uint64_t goal_id, void *user);
int graph_astar(const GV_GraphDB *g, uint64_t from, uint64_t to, GV_GraphHeuristic heuristic, void *user, GV_GraphPath *path);
int graph_detect_cycle(const GV_GraphDB *g, int *is_dag, GV_GraphPath *cycle_out);
int graph_minimum_spanning_forest(const GV_GraphDB *g, GV_GraphEdgeSet *out);
double graph_max_flow(const GV_GraphDB *g, uint64_t source, uint64_t sink);
double graph_common_neighbors(const GV_GraphDB *g, uint64_t a, uint64_t b);
double graph_total_neighbors(const GV_GraphDB *g, uint64_t a, uint64_t b);
double graph_preferential_attachment(const GV_GraphDB *g, uint64_t a, uint64_t b);
double graph_jaccard_similarity(const GV_GraphDB *g, uint64_t a, uint64_t b);
double graph_cosine_neighborhood(const GV_GraphDB *g, uint64_t a, uint64_t b);
double graph_adamic_adar(const GV_GraphDB *g, uint64_t a, uint64_t b);
double graph_resource_allocation(const GV_GraphDB *g, uint64_t a, uint64_t b);
typedef enum {
    GV_GSIM_JACCARD = 0, GV_GSIM_COSINE, GV_GSIM_COMMON_NEIGHBORS, GV_GSIM_ADAMIC_ADAR, GV_GSIM_RESOURCE_ALLOCATION, GV_GSIM_PREFERENTIAL_ATTACHMENT
} GV_GraphSimMeasure;
int graph_topk_similar(const GV_GraphDB *g, uint64_t node, GV_GraphSimMeasure measure, size_t k, GV_GraphNodeScores *out);
int graph_coloring(const GV_GraphDB *g, GV_GraphNodeLabels *out);
int graph_maximal_independent_set(const GV_GraphDB *g, GV_GraphNodeScores *out);
int graph_fastrp(const GV_GraphDB *g, size_t dim, size_t iters, const double *weights, uint64_t seed, GV_GraphEmbeddings *out);
int graph_node2vec_walks(const GV_GraphDB *g, size_t num_walks, size_t walk_len, double p, double q, uint64_t seed, uint64_t **out_walks, size_t *out_num_walks, size_t *out_walk_len);

/* ---- object stores and the cold index ---- */
typedef struct GV_ObjectStore GV_ObjectStore;
typedef struct {
    const char *endpoint;
    const char *region;
    const char *bucket;
    const char *prefix;
    const char *access_key_id;
    const char *secret_access_key;
    const char *session_token;
    int         path_style;
    int         insecure_tls;
    long        timeout_ms;
    size_t      max_connections;
    int         max_attempts;
    long        retry_base_ms;
} GV_S3Config;
GV_ObjectStore *object_store_open_fs(const char *root_dir);
GV_ObjectStore *object_store_open_s3(const GV_S3Config *config);
void object_store_destroy(GV_ObjectStore *os);
typedef enum {
    GV_META_TYPE_NULL = 0, GV_META_TYPE_STRING = 1, GV_META_TYPE_INT64 = 2, GV_META_TYPE_FLOAT64 = 3, GV_META_TYPE_BOOL = 4, GV_META_TYPE_ARRAY = 5, GV_META_TYPE_OBJECT = 6
} GV_MetaType;
typedef struct GV_TypedValue GV_TypedValue;
struct GV_TypedValue {
    GV_MetaType type;
    union {
        char *string_val;
        int64_t int_val;
        double float_val;
        bool bool_val;
        struct {
            GV_TypedValue *items;
            size_t count;
            size_t capacity;
            GV_MetaType element_type;
        } array_val;
        struct {
            char **keys;
            GV_TypedValue *values;
            size_t count;
            size_t capacity;
        } object_val;
    } data;
};
typedef struct GV_TypedMetadata {
    char *key;
    GV_TypedValue value;
    struct GV_TypedMetadata *next;
} GV_TypedMetadata;
typedef struct GV_ColdIndex GV_ColdIndex;
typedef struct {
    const char *cache_dir;
    uint64_t    cache_bytes;
    const char *tmp_dir;
    size_t      nprobe;
    size_t      rerank;
    size_t      rows_per_list;
    size_t      build_threads;
    size_t      filter_copies;
    uint64_t    memory_bytes;
    size_t      max_segments;
    uint32_t    lease_sec;
} GV_ColdConfig;
typedef struct {
    uint64_t id;
    float    distance;
} GV_ColdHit;
typedef struct {
    uint32_t round_trips;
    uint32_t round_trip_limit;
    uint32_t waves;
    uint32_t gets;
    uint64_t bytes_fetched;
    uint64_t bytes_cached;
    uint64_t bytes_shared;
    uint32_t lists;
    uint64_t rows_scanned;
    uint32_t reranked;
    uint64_t rows_exact;
    uint64_t rows_matched;
    uint64_t postings;
} GV_ColdStats;
typedef struct {
    size_t   dimension;
    GV_DistanceType metric;
    uint64_t version;
    size_t   segments;
    uint64_t segment_rows;
    uint64_t dead_rows;
    uint64_t pending_rows;
    uint64_t pending_deletes;
    uint64_t memory_peak;
} GV_ColdInfo;
typedef long (*GV_ColdRowFn)(void *arg, size_t max, uint64_t *ids, float *vectors);
typedef struct {
    const GV_TypedMetadata *attributes;
    const char *text;
} GV_ColdDoc;
typedef long (*GV_ColdDocFn)(void *arg, size_t max, uint64_t *ids, float *vectors, GV_ColdDoc *docs);
typedef struct {
    const float *vector;
    const char  *text;
    const char  *filter;
    size_t       k;
    size_t       nprobe;
    size_t       rerank;
    size_t       depth;
    double       rrf_k;
    double       vector_weight;
    double       text_weight;
} GV_ColdQuery;
typedef struct {
    uint64_t id;
    double   score;
    double   text_score;
    float    distance;
} GV_ColdMatch;
int cold_index_create(GV_ObjectStore *store, const char *prefix, size_t dimension, GV_DistanceType metric);
GV_ColdIndex *cold_index_open(GV_ObjectStore *store, const char *prefix, const GV_ColdConfig *config, int *error);
void cold_index_close(GV_ColdIndex *index);
int cold_index_refresh(GV_ColdIndex *index);
int cold_index_info(GV_ColdIndex *index, GV_ColdInfo *out);
int cold_index_append(GV_ColdIndex *index, const uint64_t *ids, const float *vectors, size_t n);
int cold_index_append_docs(GV_ColdIndex *index, const uint64_t *ids, const float *vectors, const GV_ColdDoc *docs, size_t n);
int cold_index_delete(GV_ColdIndex *index, const uint64_t *ids, size_t n);
int cold_index_build(GV_ColdIndex *index, GV_ColdRowFn next, void *arg);
int cold_index_build_docs(GV_ColdIndex *index, GV_ColdDocFn next, void *arg);
int cold_index_compact(GV_ColdIndex *index, int full);
int cold_index_search(GV_ColdIndex *index, const float *query, size_t k, GV_ColdHit *hits, GV_ColdStats *stats);
int cold_index_query(GV_ColdIndex *index, const GV_ColdQuery *query, GV_ColdMatch *hits, GV_ColdStats *stats);
void cold_index_set_search(GV_ColdIndex *index, size_t nprobe, size_t rerank);
int cold_index_warm(GV_ColdIndex *index, uint64_t max_bytes);
long cold_index_gc(GV_ColdIndex *index, uint64_t min_age_sec);

uint64_t gv_kg_add_entity(GV_KnowledgeGraph *kg, const char *name, const char *type, const float *embedding, size_t dimension);
int gv_kg_remove_entity(GV_KnowledgeGraph *kg, uint64_t entity_id);
int gv_kg_get_entity_copy(GV_KnowledgeGraph *kg, uint64_t entity_id, GV_KGEntity *out);
void gv_kg_entity_free_copy(GV_KGEntity *e);
int gv_kg_set_entity_prop(GV_KnowledgeGraph *kg, uint64_t entity_id, const char *key, const char *value);
char *gv_kg_get_entity_prop_copy(GV_KnowledgeGraph *kg, uint64_t entity_id, const char *key);
int gv_kg_find_entities_by_type(const GV_KnowledgeGraph *kg, const char *type, uint64_t *out_ids, size_t max_count);
int gv_kg_find_entities_by_name(const GV_KnowledgeGraph *kg, const char *name, uint64_t *out_ids, size_t max_count);

uint64_t gv_kg_add_relation(GV_KnowledgeGraph *kg, uint64_t subject, const char *predicate, uint64_t object, float weight);
int gv_kg_remove_relation(GV_KnowledgeGraph *kg, uint64_t relation_id);
int gv_kg_get_relation_copy(GV_KnowledgeGraph *kg, uint64_t relation_id, GV_KGRelation *out);
void gv_kg_relation_free_copy(GV_KGRelation *r);
int gv_kg_set_relation_prop(GV_KnowledgeGraph *kg, uint64_t relation_id, const char *key, const char *value);

int gv_kg_query_triples(const GV_KnowledgeGraph *kg, const uint64_t *subject, const char *predicate, const uint64_t *object, GV_KGTriple *out, size_t max_count);
void gv_kg_free_triples(GV_KGTriple *triples, size_t count);

uint64_t gv_kg_add_relation_with_chunk(GV_KnowledgeGraph *kg, uint64_t subject, const char *predicate, uint64_t object, float weight, const char *chunk_id);
int gv_kg_query_triples_by_chunk(const GV_KnowledgeGraph *kg, const char *chunk_id, GV_KGTriple *out, size_t max_count);
int gv_kg_remove_relations_by_chunk(GV_KnowledgeGraph *kg, const char *chunk_id);

int gv_kg_wal_attach(GV_KnowledgeGraph *kg, const char *snapshot_path);
int gv_kg_wal_checkpoint(GV_KnowledgeGraph *kg);
int gv_kg_expand_context(const GV_KnowledgeGraph *kg, const uint64_t *seeds, size_t n_seeds, size_t radius, GV_KGTriple *out, size_t max_count);
int gv_server_set_graphs(GV_Server *server, GV_KnowledgeGraph *kg, GV_GraphDB *graph);

int gv_kg_remove_entity_prop(GV_KnowledgeGraph *kg, uint64_t entity_id, const char *key);
int gv_kg_remove_relation_prop(GV_KnowledgeGraph *kg, uint64_t relation_id, const char *key);

int gv_kg_search_similar(const GV_KnowledgeGraph *kg, const float *query_embedding, size_t dimension, size_t k, GV_KGSearchResult *results);
int gv_kg_search_by_text(const GV_KnowledgeGraph *kg, const char *text, const float *text_embedding, size_t dimension, size_t k, GV_KGSearchResult *results);
void gv_kg_free_search_results(GV_KGSearchResult *results, size_t count);

int gv_kg_resolve_entity(GV_KnowledgeGraph *kg, const char *name, const char *type, const float *embedding, size_t dimension);
int gv_kg_find_duplicates(const GV_KnowledgeGraph *kg, float threshold, GV_KGLinkPrediction *out, size_t max_count);
int gv_kg_merge_entities(GV_KnowledgeGraph *kg, uint64_t keep_id, uint64_t merge_id);

int gv_kg_predict_links(const GV_KnowledgeGraph *kg, uint64_t entity_id, size_t k, GV_KGLinkPrediction *results);

int gv_kg_get_neighbors(const GV_KnowledgeGraph *kg, uint64_t entity_id, uint64_t *out_ids, size_t max_count);
int gv_kg_traverse(const GV_KnowledgeGraph *kg, uint64_t start, size_t max_depth, uint64_t *out_ids, size_t max_count);
int gv_kg_shortest_path(const GV_KnowledgeGraph *kg, uint64_t from, uint64_t to, uint64_t *path_ids, size_t max_len);

int gv_kg_extract_subgraph(const GV_KnowledgeGraph *kg, uint64_t center, size_t radius, GV_KGSubgraph *subgraph);
void gv_kg_free_subgraph(GV_KGSubgraph *subgraph);

int gv_kg_hybrid_search(const GV_KnowledgeGraph *kg, const float *query_embedding, size_t dimension, const char *entity_type, const char *predicate_filter, size_t k, GV_KGSearchResult *results);

int gv_kg_get_stats(const GV_KnowledgeGraph *kg, GV_KGStats *stats);
float gv_kg_entity_centrality(const GV_KnowledgeGraph *kg, uint64_t entity_id);
int gv_kg_get_entity_types(const GV_KnowledgeGraph *kg, char **out_types, size_t max_count);
int gv_kg_get_predicates(const GV_KnowledgeGraph *kg, char **out_predicates, size_t max_count);

int gv_kg_save(const GV_KnowledgeGraph *kg, const char *path);
GV_KnowledgeGraph *gv_kg_load(const char *path);

typedef struct {
    uint64_t entity_id;
    float activation;
} GV_KGActivation;

int gv_kg_spreading_activation(const GV_KnowledgeGraph *kg, const uint64_t *seed_entities, size_t seed_count, size_t max_depth, float causal_boost, GV_KGActivation *out, size_t max_out);

typedef struct {
    const float *data;
    size_t dimension;
    const char *const *keys;
    const char *const *values;
    size_t n_meta;
} GV_BatchItem;
int gv_db_add_vectors_ex(GV_Database *db, const GV_BatchItem *items, size_t count,
                         size_t *out_indices, int *out_status);
typedef enum { GV_ID_ANY = 0, GV_ID_INSERT = 1, GV_ID_UPSERT = 2 } GV_IdMode;
int db_add_vectors_by_id(GV_Database *db, const GV_BatchItem *items, const char *const *ids, GV_IdMode mode,
                         size_t count, size_t *out_indices, int *out_status);
int db_update_by_id(GV_Database *db, const char *string_id, const float *data, size_t dimension,
                    const char *const *keys, const char *const *vals, size_t n);
int db_get_by_id(const GV_Database *db, const char *string_id, float *out, size_t dimension,
                 GV_Metadata **metadata_out, size_t *index_out);
int db_delete_by_id(GV_Database *db, const char *string_id);
int64_t db_replace_rows(GV_Database *db, const GV_Database *src);
int db_get_vector_copy(const GV_Database *db, size_t index, float *out, size_t out_dim, GV_Metadata **metadata_out);
void metadata_free(GV_Metadata *meta);

struct ArrowSchema {
    const char *format;
    const char *name;
    const char *metadata;
    int64_t flags;
    int64_t n_children;
    struct ArrowSchema **children;
    struct ArrowSchema *dictionary;
    void (*release)(struct ArrowSchema *);
    void *private_data;
};
struct ArrowArray {
    int64_t length;
    int64_t null_count;
    int64_t offset;
    int64_t n_buffers;
    int64_t n_children;
    const void **buffers;
    struct ArrowArray **children;
    struct ArrowArray *dictionary;
    void (*release)(struct ArrowArray *);
    void *private_data;
};
struct ArrowArrayStream {
    int (*get_schema)(struct ArrowArrayStream *, struct ArrowSchema *out);
    int (*get_next)(struct ArrowArrayStream *, struct ArrowArray *out);
    const char *(*get_last_error)(struct ArrowArrayStream *);
    void (*release)(struct ArrowArrayStream *);
    void *private_data;
};
int64_t db_add_arrow(GV_Database *db, const struct ArrowSchema *schema, const struct ArrowArray *batch,
                     const char *vector_column, const char *id_column, GV_IdMode mode,
                     size_t *out_indices, int *out_status);

const char *gv_last_error(void);
void gv_last_error_clear(void);
const char *gv_build_features(void);

void gv_free(void *ptr);
"""


def _make_ffi() -> "FFIType":
    """The bindings a wheel ships compiled (tools/build_ffi.py), or CDEF parsed here when they are absent or stale."""
    try:
        from . import _ffi_abi
        if _ffi_abi.CDEF_CRC == zlib.crc32(CDEF.encode()):
            return _ffi_abi.ffi
    except ImportError:
        pass
    from cffi import FFI
    parsed = FFI()
    parsed.cdef(CDEF)
    return parsed


ffi: "FFIType" = _make_ffi()


_DLL_DIR_HANDLES = []


def _register_windows_dll_dirs(lib_path: Path, here: Path) -> None:
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return

    seen: set[str] = set()
    candidates = [here, here / ".libs", lib_path.parent]

    path_env = os.environ.get("PATH", "")
    for entry in path_env.split(os.pathsep):
        if entry:
            candidates.append(Path(entry))

    for candidate in candidates:
        try:
            resolved = str(candidate.resolve())
        except OSError:
            continue
        if resolved in seen or not candidate.exists() or not candidate.is_dir():
            continue
        seen.add(resolved)
        try:
            _DLL_DIR_HANDLES.append(os.add_dll_directory(resolved))
        except OSError:
            continue


def _discover_repo_roots(here: Path) -> list[Path]:
    """Candidate GigaVector repo roots when resolving libGigaVector.so."""
    roots: list[Path] = []
    seen: set[Path] = set()

    def add(root: Path) -> None:
        p = root.expanduser().resolve()
        if p not in seen:
            seen.add(p)
            roots.append(p)

    env_root = os.environ.get("GIGAVECTOR_ROOT")
    if env_root:
        add(Path(env_root))

    env_lib = os.environ.get("GIGAVECTOR_LIB")
    if env_lib:
        lib_path = Path(env_lib).expanduser()
        if lib_path.is_file() and lib_path.parent.name == "lib" and lib_path.parent.parent.name == "build":
            add(lib_path.parent.parent.parent)

    add(here.parent.parent.parent)

    for parent in here.parents:
        if (parent / "build" / "lib").is_dir():
            add(parent)
            break
        if parent.name == "GigaVector" and (parent / "build").exists():
            add(parent)
            break

    return roots


def _load_lib() -> "FFIType.CData":
    """Load the GigaVector shared library.

    Searches for the platform shared library in the following locations (in order):
    1. ``GIGAVECTOR_LIB`` env override
    2. Packaged alongside this module
    3. Repository build outputs (development builds)

    Returns:
        CFFI library handle for calling C functions.

    Raises:
        FileNotFoundError: If the library is not found in any location.
    """
    here = Path(__file__).resolve().parent

    env_lib = os.environ.get("GIGAVECTOR_LIB")
    if env_lib:
        override = Path(env_lib).expanduser()
        if override.is_file():
            _register_windows_dll_dirs(override, here)
            return ffi.dlopen(os.fspath(override))

    if os.name == "nt":
        lib_names = ["GigaVector.dll"]
    elif sys.platform == "darwin":
        lib_names = ["libGigaVector.dylib", "libGigaVector.so"]
    else:
        lib_names = ["libGigaVector.so"]

    candidate_paths: list[Path] = []
    for name in lib_names:
        candidate_paths.append(here / name)
        for repo_root in _discover_repo_roots(here):
            candidate_paths.extend([
                repo_root / "build" / "lib" / name,
                repo_root / "build" / name,
                repo_root / "build-cmake" / "Release" / name,
                repo_root / "build-cmake" / name,
            ])

    seen: set[Path] = set()
    for lib_path in candidate_paths:
        resolved = lib_path.expanduser().resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file():
            _register_windows_dll_dirs(resolved, here)
            return ffi.dlopen(os.fspath(resolved))
    raise FileNotFoundError(f"GigaVector shared library not found in {candidate_paths}")


def _bind_destructors(library: "FFIType.CData") -> None:
    """Look up every destructor now: cffi's first lookup takes a lock the garbage collector can already be inside."""
    for name in dir(library):
        if name.endswith(("_destroy", "_close", "_release", "_free")):
            getattr(library, name, None)


lib: "FFIType.CData" = _load_lib()
_bind_destructors(lib)
