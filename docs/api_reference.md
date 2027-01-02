# API Reference

## Database Operations

### Opening and Closing Databases

#### `db_open`

```c
GV_Database *db_open(const char *filepath, size_t dimension, GV_IndexType index_type);
```

Creates or opens a vector database.

**Parameters:**
- `filepath`: Path to database file (NULL for in-memory only)
- `dimension`: Vector dimensionality (must be consistent)
- `index_type`: Index algorithm (`GV_INDEX_TYPE_KDTREE`, `GV_INDEX_TYPE_HNSW`, `GV_INDEX_TYPE_IVFPQ`, `GV_INDEX_TYPE_SPARSE`, `GV_INDEX_TYPE_FLAT`, `GV_INDEX_TYPE_IVFFLAT`, `GV_INDEX_TYPE_PQ`, `GV_INDEX_TYPE_LSH`, `GV_INDEX_TYPE_IVFSQ8`, `GV_INDEX_TYPE_IVFTURBOQUANT`, `GV_INDEX_TYPE_DISKANN`, `GV_INDEX_TYPE_IVFDISK`, `GV_INDEX_TYPE_RABITQ`)

**Returns:** Database handle or NULL on error. Opening a path that is already open fails, whether the
other handle is in another process (OFD lock on `<path>.lock`) or in this one (process registry).
Share one handle instead; the Python `DatabasePool` does this.

**Example:**
```c
GV_Database *db = db_open("vectors.db", 128, GV_INDEX_TYPE_HNSW);
if (db == NULL) {
    fprintf(stderr, "Failed to open database\n");
    return 1;
}
```

#### `db_open_with_hnsw_config`

```c
GV_Database *db_open_with_hnsw_config(const char *filepath, size_t dimension,
                                         GV_IndexType index_type, const GV_HNSWConfig *hnsw_config);
```

Opens database with custom HNSW parameters.

**Parameters:**
- `hnsw_config`: HNSW configuration structure (NULL for defaults)

**HNSW Configuration:**
```c
typedef struct {
    size_t M;              // Connections per node (default: 16)
    size_t efConstruction; // Candidate list size during construction (default: 200)
    size_t efSearch;       // Candidate list size during search (default: 50)
    size_t maxLevel;       // Max hierarchy levels (auto-calculated if 0)
    int use_binary_quant;  // Enable binary quantization (default: 0)
    size_t quant_rerank;   // Candidates to rerank with exact distance (0 = disable)
    int use_acorn;         // Enable ACORN-style filtered search (default: 0)
    size_t acorn_hops;     // ACORN exploration depth, 1-2 (default: 1)
    GV_DistanceType distance_type; // Distance metric (default: EUCLIDEAN)
} GV_HNSWConfig;
```

#### `db_open_with_ivfpq_config`

```c
GV_Database *db_open_with_ivfpq_config(const char *filepath, size_t dimension,
                                          GV_IndexType index_type, const GV_IVFPQConfig *ivfpq_config);
```

Opens database with custom IVFPQ parameters.

**IVFPQ Configuration:**
```c
typedef struct {
    size_t nlist;              // Coarse centroids / inverted lists (0 = chosen at training)
    size_t m;                  // Subquantizers, must divide dimension (default: 8 if dim >= 64, 4 if >= 32, else 2)
    uint8_t nbits;             // Bits per subquantizer code (default: 8)
    size_t nprobe;             // Lists to probe during search (0 = sqrt(nlist) / 2, at least 4)
    size_t train_iters;        // K-means iterations for codebooks (default: 25)
    size_t default_rerank;     // Rerank pool size (default: 200)
    int use_cosine;            // Normalize query for cosine (default: 0)
    int use_scalar_quant;      // Enable scalar quantization (default: 0)
    GV_ScalarQuantConfig scalar_quant_config; // Scalar quant config if enabled
    float oversampling_factor; // Candidate oversampling (default: 3.0)
    int use_opq;               // Learn an OPQ rotation on residuals (ignored with use_cosine or use_scalar_quant)
} GV_IVFPQConfig;
```

Zero fields take the default.

#### `db_close`

```c
void db_close(GV_Database *db);
```

Closes database and releases all resources. Safe to call with NULL.

#### `gv_free`

```c
void gv_free(void *ptr);
```

Frees memory allocated by GigaVector (e.g. strings returned by `schema_to_json`). Safe to call with NULL.

**Example:**
```c
char *json = schema_to_json(schema);
// ... use json ...
gv_free(json);
```

---

## Vector Operations

### Adding Vectors

#### `db_add_vector`

```c
int db_add_vector(GV_Database *db, const float *data, size_t dimension);
```

Adds a dense vector to the database.

**Returns:** 0 on success, -1 on error

#### `db_add_vector_with_metadata`

```c
int db_add_vector_with_metadata(GV_Database *db, const float *data, size_t dimension,
                                   const char *metadata_key, const char *metadata_value);
```

Adds vector with single metadata key-value pair.

#### `db_add_vector_with_rich_metadata`

```c
int db_add_vector_with_rich_metadata(GV_Database *db, const float *data, size_t dimension,
                                       const char *const *metadata_keys,
                                       const char *const *metadata_values,
                                       size_t metadata_count);
```

Adds vector with multiple metadata entries.

**Example:**
```c
const char *keys[] = {"category", "author", "date"};
const char *values[] = {"article", "John Doe", "2024-01-15"};
int result = db_add_vector_with_rich_metadata(db, vector, 128, keys, values, 3);
```

#### `db_add_sparse_vector`

```c
int db_add_sparse_vector(GV_Database *db, const uint32_t *indices, const float *values,
                           size_t nnz, size_t dimension,
                           const char *metadata_key, const char *metadata_value);
```

Adds a sparse vector (only for `GV_INDEX_TYPE_SPARSE`).

**Parameters:**
- `indices`: Array of dimension indices
- `values`: Array of non-zero values
- `nnz`: Number of non-zero elements

---

## Search Operations

### Nearest Neighbor Search

#### `db_search`

```c
int db_search(const GV_Database *db, const float *query_data, size_t k,
                 GV_SearchResult *results, GV_DistanceType distance_type);
```

Performs k-nearest neighbor search.

**Parameters:**
- `query_data`: Query vector
- `k`: Number of results to return
- `results`: Output array (must be pre-allocated for k elements)
- `distance_type`: `GV_DISTANCE_EUCLIDEAN`, `GV_DISTANCE_COSINE`, `GV_DISTANCE_DOT_PRODUCT`, `GV_DISTANCE_MANHATTAN`, `GV_DISTANCE_HAMMING` or `GV_DISTANCE_JACCARD`

**Returns:** Number of results found (0 to k), or -1 on error (including `k == 0`)

**Example:**
```c
GV_SearchResult results[10];
int count = db_search(db, query_vector, 10, results, GV_DISTANCE_COSINE);
for (int i = 0; i < count; i++) {
    printf("Distance: %f, ID: %zu\n", results[i].distance, results[i].id);
}
```

#### `db_search_filtered`

```c
int db_search_filtered(const GV_Database *db, const float *query_data, size_t k,
                          GV_SearchResult *results, GV_DistanceType distance_type,
                          const char *filter_key, const char *filter_value);
```

Search with simple key-value metadata filtering.

**Example:**
```c
int count = db_search_filtered(db, query, 10, results, GV_DISTANCE_COSINE,
                                  "category", "article");
```

#### `db_search_with_filter_expr`

```c
int db_search_with_filter_expr(const GV_Database *db, const float *query_data, size_t k,
                                  GV_SearchResult *results, GV_DistanceType distance_type,
                                  const char *filter_expr);
```

Search with a filter expression string (e.g., `category == "article" AND price >= "50"`).

### Range Search

#### `db_range_search`

```c
int db_range_search(const GV_Database *db, const float *query_data, float radius,
                       GV_SearchResult *results, size_t max_results, GV_DistanceType distance_type);
```

Finds all vectors within specified radius.

**Parameters:**
- `radius`: Maximum distance threshold
- `max_results`: Maximum number of results to return

#### `db_search_batch_ids` / `db_range_search_ids`

```c
int db_search_batch_ids(const GV_Database *db, const float *queries, size_t qcount, size_t k,
                        GV_SearchResult *results, GV_DistanceType distance_type, int *counts);
int db_range_search_ids(const GV_Database *db, const float *query_data, float radius,
                        GV_SearchResult *results, size_t max_results, GV_DistanceType distance_type);
```

Variants of `db_search_batch` and `db_range_search` that fill only `id` and `distance`. No vectors or
metadata are copied, so the results need no freeing. `counts[i]` receives the hit count of query `i`;
`db_search_batch_ids` returns the total hit count, or -1 on error.

---

## Metadata Management

### Filtering

GigaVector supports metadata filtering via simple key-value matching or filter expressions:

```c
// Simple key-value filter
int count = db_search_filtered(db, query, 10, results, GV_DISTANCE_COSINE,
                                  "category", "article");

// Complex filter expression
int count = db_search_with_filter_expr(db, query, 10, results, GV_DISTANCE_COSINE,
                                          "category == \"article\" AND date >= \"2024-01-01\"");
```

---

## Memory Layer

### Memory Extraction

#### `memory_extract_candidates_from_conversation`

```c
int memory_extract_candidates_from_conversation(const char *conversation,
                                                const char *conversation_id,
                                                double threshold,
                                                GV_MemoryCandidate *candidates,
                                                size_t max_candidates,
                                                size_t *actual_count);
```

Extracts memory candidates from conversation text using heuristic patterns. `threshold` is the minimum importance score (0.0-1.0).

#### `memory_extract_candidates_from_conversation_llm`

```c
int memory_extract_candidates_from_conversation_llm(GV_LLM *llm,
                                                    const char *conversation,
                                                    const char *conversation_id,
                                                    int is_agent_memory,
                                                    const char *custom_prompt,
                                                    GV_MemoryCandidate *candidates,
                                                    size_t max_candidates,
                                                    size_t *actual_count);
```

Extracts memories using LLM (more accurate, requires API key).

### Memory Storage

#### `memory_add`

```c
char *memory_add(GV_MemoryLayer *layer, const char *content,
                 const float *embedding, GV_MemoryMetadata *metadata,
                 size_t *out_vector_index);
```

Adds a memory to the layer. Returns memory ID string (caller must free) or NULL on failure. `out_vector_index` receives the vector index in the database (may be NULL).

### Memory Retrieval

#### `memory_search`

```c
int memory_search(GV_MemoryLayer *layer, const float *query_embedding,
                  size_t k, GV_MemoryResult *results,
                  GV_DistanceType distance_type);
```

Searches memories by semantic similarity.

#### `memory_search_advanced`

```c
int memory_search_advanced(GV_MemoryLayer *layer, const float *query_embedding,
                           size_t k, GV_MemoryResult *results,
                           GV_DistanceType distance_type,
                           const GV_MemorySearchOptions *options);
```

Searches with temporal and importance weighting. Start from `memory_search_options_default()`.

**Search Options:**
```c
typedef struct {
    float temporal_weight;       // 0.0=semantic only, 1.0=recency only
    float importance_weight;     // Weight for importance (default: 0.4)
    int include_linked;          // Include linked memories
    float link_boost;            // Score boost for linked memories (default: 0.1)
    time_t min_timestamp;        // Minimum creation time
    time_t max_timestamp;        // Maximum creation time
    int memory_type;             // Filter by memory type (-1 = all)
    const char *source;          // Filter by source (NULL = all)
    const size_t *candidate_vector_indices; // Optional vector index allow-list (NULL = all)
    size_t candidate_count;      // Length of candidate_vector_indices (0 = all)
} GV_MemorySearchOptions;
```

### Memory Consolidation

#### `memory_consolidate`

```c
int memory_consolidate(GV_MemoryLayer *layer, double threshold, int strategy);
```

Consolidates similar or redundant memories. `threshold <= 0` uses the layer config threshold; a negative `strategy` uses the config strategy. Returns the number of memories consolidated, or -1 on error.

**Strategies:**
- `GV_CONSOLIDATION_MERGE`: Merge similar memories
- `GV_CONSOLIDATION_UPDATE`: Update existing with new info
- `GV_CONSOLIDATION_LINK`: Create relationship link
- `GV_CONSOLIDATION_ARCHIVE`: Archive redundant memory

---

## LLM Integration

### LLM Configuration

```c
typedef struct {
    GV_LLMProvider provider;     // OPENAI, ANTHROPIC, GOOGLE, CUSTOM
    char *api_key;               // API key for authentication
    char *model;                 // Model name (e.g., "gpt-4o-mini")
    char *base_url;              // Base URL (NULL for default)
    double temperature;          // 0.0-2.0
    int max_tokens;              // Maximum tokens in response
    int timeout_seconds;         // Request timeout
    char *custom_prompt;         // Custom extraction prompt
} GV_LLMConfig;
```

### Creating LLM Instance

#### `llm_create`

```c
GV_LLM *llm_create(const GV_LLMConfig *config);
```

Release with `llm_destroy(llm)`.

Messages with role `"system"` are mapped per provider: Anthropic receives them in the top-level
`system` field, Gemini in `systemInstruction`, and OpenAI-style providers as ordinary messages.
`llm_build_request_json` returns the request body that `llm_generate_response` would send (free with
`gv_free`).

**Example:**
```c
GV_LLMConfig config = {
    .provider = GV_LLM_PROVIDER_OPENAI,
    .api_key = getenv("OPENAI_API_KEY"),
    .model = "gpt-4o-mini",
    .temperature = 0.7,
    .max_tokens = 1000,
    .timeout_seconds = 30
};
GV_LLM *llm = llm_create(&config);
```

### Generating Responses

#### `llm_generate_response`

```c
int llm_generate_response(GV_LLM *llm, const GV_LLMMessage *messages,
                          size_t message_count, const char *response_format,
                          GV_LLMResponse *response);
```

**Example:**
```c
GV_LLMMessage messages[] = {
    {.role = "user", .content = "Extract key facts from: User loves Python"}
};
GV_LLMResponse response;
int result = llm_generate_response(llm, messages, 1, "json_object", &response);
if (result == GV_LLM_SUCCESS) {
    printf("Response: %s\n", response.content);
    llm_response_free(&response);
}
```

### Error Handling

```c
const char *error_msg = llm_get_last_error(llm);
const char *error_desc = llm_error_string(error_code);
```

---

## Embedding Services

### Embedding Configuration

```c
typedef struct {
    GV_EmbeddingProvider provider;  // OPENAI, HUGGINGFACE, CUSTOM, GOOGLE, NONE
    char *api_key;                  // API key (OpenAI/Custom/Google)
    char *model;                    // Model name
    char *base_url;                 // Base URL (Custom provider)
    size_t embedding_dimension;     // Expected dimension (0 = auto-detect)
    size_t batch_size;              // Max texts per provider request (default: 100)
    int enable_cache;               // Enable embedding cache
    size_t cache_size;              // Max cache entries (0 = unlimited)
    int timeout_seconds;            // Request timeout
    char *huggingface_model_path;   // Local HuggingFace model path (optional)
} GV_EmbeddingConfig;
```

Start from `embedding_config_default()`.

### Creating Embedding Service

#### `embedding_service_create`

```c
GV_EmbeddingService *embedding_service_create(const GV_EmbeddingConfig *config);
```

Release with `embedding_service_destroy(service)`.

### Generating Embeddings

#### `embedding_generate`

```c
int embedding_generate(GV_EmbeddingService *service, const char *text,
                       size_t *embedding_dim, float **embedding);
```

Writes the dimension to `*embedding_dim` and an allocated vector to `*embedding` (free with `gv_free`). Returns 0 on success, negative on error.

#### `embedding_generate_batch`

```c
int embedding_generate_batch(GV_EmbeddingService *service, const char **texts,
                             size_t text_count, size_t **embedding_dims,
                             float ***embeddings);
```

Returns the number of successful embeddings, negative on error. Free each vector with `gv_free`.

---

## Context Graph

### Creating a Context Graph

#### `context_graph_create`

```c
GV_ContextGraph *context_graph_create(const GV_ContextGraphConfig *config);
```

Start from `context_graph_config_default()`. Populate it with `context_graph_extract` (LLM-based) or manually with `context_graph_add_entities` and `context_graph_add_relationships`. Release with `context_graph_destroy(graph)`.

### Querying Context

#### `context_graph_get_related`

```c
int context_graph_get_related(GV_ContextGraph *graph, const char *entity_id,
                              size_t max_depth, GV_GraphQueryResult *results,
                              size_t max_results);
```

Fills the pre-allocated `results` array with relationships reachable from `entity_id` within `max_depth` hops. Returns the number of results, or -1 on error.

---

## Graph Database

### Configuration

#### `graph_config_init`

```c
void graph_config_init(GV_GraphDBConfig *config);
```

Initialize a graph database configuration with default values (node_bucket_count=4096, edge_bucket_count=8192, enforce_referential_integrity=1).

### Creating and Destroying

#### `graph_create`

```c
GV_GraphDB *graph_create(const GV_GraphDBConfig *config);
```

Create a new graph database. Pass NULL for default configuration. Returns NULL on error.

#### `graph_destroy`

```c
void graph_destroy(GV_GraphDB *g);
```

### Node Operations

#### `graph_add_node`

```c
uint64_t graph_add_node(GV_GraphDB *g, const char *label);
```

Add a node with the given label. Returns node_id (>0) on success, 0 on error.

#### `graph_remove_node`

```c
int graph_remove_node(GV_GraphDB *g, uint64_t node_id);
```

Remove a node and cascade-delete all incident edges. Returns 0 on success.

#### `graph_get_node`

```c
const GV_GraphNode *graph_get_node(const GV_GraphDB *g, uint64_t node_id);
```

Look up a node by ID. Returns pointer valid until next mutation, or NULL.

#### `graph_set_node_prop` / `graph_get_node_prop`

```c
int graph_set_node_prop(GV_GraphDB *g, uint64_t node_id, const char *key, const char *value);
const char *graph_get_node_prop(const GV_GraphDB *g, uint64_t node_id, const char *key);
```

#### `graph_copy_node_prop` / `graph_copy_node_label` / `graph_copy_edge` / `graph_copy_edge_prop`

```c
char *graph_copy_node_prop(const GV_GraphDB *g, uint64_t node_id, const char *key);
char *graph_copy_node_label(const GV_GraphDB *g, uint64_t node_id);
char *graph_copy_edge_prop(const GV_GraphDB *g, uint64_t edge_id, const char *key);
int graph_copy_edge(const GV_GraphDB *g, uint64_t edge_id, uint64_t *source, uint64_t *target,
                       float *weight, char **label);
```

Copies for programs that read while another thread writes; the `graph_get_*` pointers do not survive that. Free the
text with `gv_free`.

#### `graph_find_nodes_by_label`

```c
int graph_find_nodes_by_label(const GV_GraphDB *g, const char *label,
                                 uint64_t *out_ids, size_t max_count);
```

### Edge Operations

#### `graph_add_edge`

```c
uint64_t graph_add_edge(GV_GraphDB *g, uint64_t source, uint64_t target,
                           const char *label, float weight);
```

Add a directed weighted edge. Returns edge_id (>0) on success, 0 on error.

#### `graph_remove_edge`

```c
int graph_remove_edge(GV_GraphDB *g, uint64_t edge_id);
```

#### `graph_get_edges_out` / `graph_get_edges_in` / `graph_get_neighbors`

```c
int graph_get_edges_out(const GV_GraphDB *g, uint64_t node_id, uint64_t *out_ids, size_t max_count);
int graph_get_edges_in(const GV_GraphDB *g, uint64_t node_id, uint64_t *out_ids, size_t max_count);
int graph_get_neighbors(const GV_GraphDB *g, uint64_t node_id, uint64_t *out_ids, size_t max_count);
```

### Traversal

#### `graph_bfs` / `graph_dfs`

```c
int graph_bfs(const GV_GraphDB *g, uint64_t start, size_t max_depth,
                 uint64_t *out_ids, size_t max_count);
int graph_dfs(const GV_GraphDB *g, uint64_t start, size_t max_depth,
                 uint64_t *out_ids, size_t max_count);
```

#### `graph_shortest_path`

```c
int graph_shortest_path(const GV_GraphDB *g, uint64_t from, uint64_t to, GV_GraphPath *path);
```

Dijkstra's algorithm. Caller must free result with `graph_free_path()`.

#### `graph_all_paths`

```c
int graph_all_paths(const GV_GraphDB *g, uint64_t from, uint64_t to,
                       size_t max_depth, GV_GraphPath *paths, size_t max_paths);
```

### Analytics

#### `graph_pagerank`

```c
float graph_pagerank(const GV_GraphDB *g, uint64_t node_id, size_t iterations, float damping);
```

Iterative power method PageRank. Typical values: iterations=20, damping=0.85.

#### `graph_connected_components`

```c
int graph_connected_components(const GV_GraphDB *g, uint64_t *component_ids, size_t max_count);
```

Returns number of distinct components. Array indexed by enumeration order.

#### `graph_clustering_coefficient`

```c
float graph_clustering_coefficient(const GV_GraphDB *g, uint64_t node_id);
```

Local clustering coefficient in [0.0, 1.0].

### Persistence

#### `graph_save` / `graph_load`

```c
int graph_save(const GV_GraphDB *g, const char *path);
GV_GraphDB *graph_load(const char *path);
```

Binary format with magic "GVGR", version 3 (nodes and edges carry a list of labels). Versions 1 and 2
still load. Snapshots are written atomically. The graph WAL (`<path>.wal`) writes each record as a
frame with a CRC-32, and a multi-record mutation as one transaction frame that replays atomically;
older unchecksummed frames still replay.

### Schema

```c
int graph_set_schema(GV_GraphDB *g, GV_GraphSchema *schema);
int graph_validate_node(const GV_GraphDB *g, uint64_t node_id, char *error_buf,
                        size_t error_buf_len);
```

`graph_set_schema` attaches a borrowed constraint set (NULL detaches it) that is enforced on later
mutations; it fails if existing data violates it. REQUIRED properties are not checked when a node is
created, so call `graph_validate_node` to check a node in full.

---

## Knowledge Graph

### Configuration

#### `kg_config_init`

```c
void kg_config_init(GV_KGConfig *config);
```

Initialize with defaults: entity_bucket_count=4096, relation_bucket_count=8192, embedding_dimension=128, similarity_threshold=0.7, link_prediction_threshold=0.8, max_entities=1000000.

### Creating and Destroying

```c
GV_KnowledgeGraph *kg_create(const GV_KGConfig *config);
void kg_destroy(GV_KnowledgeGraph *kg);
```

### Entity Operations

#### `kg_add_entity`

```c
uint64_t kg_add_entity(GV_KnowledgeGraph *kg, const char *name, const char *type,
                           const float *embedding, size_t dimension);
```

Add an entity with optional embedding. Returns entity_id (>0) on success.

#### `kg_set_entity_embedding`

```c
int kg_set_entity_embedding(GV_KnowledgeGraph *kg, uint64_t entity_id, const float *embedding,
                            size_t dimension);
```

Replace an entity's embedding. Fails when the entity is missing or the dimension differs from the KG's.

#### Owned copies

```c
int kg_get_entity_copy(GV_KnowledgeGraph *kg, uint64_t id, GV_KGEntity *out);
void kg_entity_free_copy(GV_KGEntity *e);
char *kg_get_entity_prop_copy(GV_KnowledgeGraph *kg, uint64_t id, const char *key);
int kg_get_relation_copy(GV_KnowledgeGraph *kg, uint64_t id, GV_KGRelation *out);
void kg_relation_free_copy(GV_KGRelation *r);
```

`kg_get_entity` and `kg_get_relation` return internal pointers that are only stable while no other
thread mutates the graph. Concurrent callers use these deep copies instead. Free the result of
`kg_get_entity_prop_copy` with `gv_free`.

#### `kg_remove_entity`

```c
int kg_remove_entity(GV_KnowledgeGraph *kg, uint64_t entity_id);
```

Cascade-deletes all relations involving this entity.

#### `kg_find_entities_by_type` / `kg_find_entities_by_name`

```c
int kg_find_entities_by_type(const GV_KnowledgeGraph *kg, const char *type,
                                 uint64_t *out_ids, size_t max_count);
int kg_find_entities_by_name(const GV_KnowledgeGraph *kg, const char *name,
                                 uint64_t *out_ids, size_t max_count);
```

### Relation (Triple) Operations

#### `kg_add_relation`

```c
uint64_t kg_add_relation(GV_KnowledgeGraph *kg, uint64_t subject,
                             const char *predicate, uint64_t object, float weight);
```

Creates a (subject, predicate, object) triple. Both entities must exist.

### SPO Triple Queries

#### `kg_query_triples`

```c
int kg_query_triples(const GV_KnowledgeGraph *kg, const uint64_t *subject,
                         const char *predicate, const uint64_t *object,
                         GV_KGTriple *out, size_t max_count);
```

Pass NULL for any parameter to treat it as a wildcard. Free results with `kg_free_triples()`.

### Semantic Search

#### `kg_search_similar`

```c
int kg_search_similar(const GV_KnowledgeGraph *kg, const float *query_embedding,
                          size_t dimension, size_t k, GV_KGSearchResult *results);
```

Cosine similarity search over entity embeddings. Free results with `kg_free_search_results()`.

#### `kg_hybrid_search`

```c
int kg_hybrid_search(const GV_KnowledgeGraph *kg, const float *query_embedding,
                         size_t dimension, const char *entity_type,
                         const char *predicate_filter, size_t k, GV_KGSearchResult *results);
```

Embedding similarity filtered by entity type and/or predicate.

### Entity Resolution

#### `kg_resolve_entity_id`

```c
uint64_t kg_resolve_entity_id(GV_KnowledgeGraph *kg, const char *name, const char *type,
                              const float *embedding, size_t dimension);
```

Find existing match or create new entity. Returns the entity_id, or 0 on error. The older `kg_resolve_entity` has the same arguments but returns `int` (ids above `INT_MAX` are clamped); prefer `kg_resolve_entity_id`.

#### `kg_merge_entities`

```c
int kg_merge_entities(GV_KnowledgeGraph *kg, uint64_t keep_id, uint64_t merge_id);
```

### Link Prediction

#### `kg_predict_links`

```c
int kg_predict_links(const GV_KnowledgeGraph *kg, uint64_t entity_id,
                         size_t k, GV_KGLinkPrediction *results);
```

Predict missing links using embedding similarity and structural patterns.

### Traversal and Subgraph

```c
int kg_get_neighbors(const GV_KnowledgeGraph *kg, uint64_t entity_id,
                         uint64_t *out_ids, size_t max_count);
int kg_traverse(const GV_KnowledgeGraph *kg, uint64_t start,
                    size_t max_depth, uint64_t *out_ids, size_t max_count);
int kg_shortest_path(const GV_KnowledgeGraph *kg, uint64_t from,
                         uint64_t to, uint64_t *path_ids, size_t max_len);
int kg_extract_subgraph(const GV_KnowledgeGraph *kg, uint64_t center,
                            size_t radius, GV_KGSubgraph *subgraph);
```

### Analytics

```c
int kg_get_stats(const GV_KnowledgeGraph *kg, GV_KGStats *stats);
float kg_entity_centrality(const GV_KnowledgeGraph *kg, uint64_t entity_id);
int kg_get_entity_types(const GV_KnowledgeGraph *kg, char **out_types, size_t max_count);
int kg_get_predicates(const GV_KnowledgeGraph *kg, char **out_predicates, size_t max_count);
```

### Persistence

```c
int kg_save(const GV_KnowledgeGraph *kg, const char *path);
GV_KnowledgeGraph *kg_load(const char *path);
```

A "GVGR" graph snapshot with a KG extension section. Legacy "GVKG" v1 files load through a one-time
migration.

---

## Index Configuration

### Index Selection

#### `index_suggest`

```c
GV_IndexType index_suggest(size_t dimension, size_t expected_count);
```

Suggests optimal index type based on dimension and expected size.

**Heuristics:**
- Tiny datasets (≤500 vectors): FLAT
- Small datasets (≤20k) and low dimensions (≤64): KDTREE
- Very large datasets (≥500k) and high dimensions (≥128): IVFPQ
- Otherwise: HNSW

#### `index_suggest_with_budget`

```c
GV_IndexType index_suggest_with_budget(size_t dimension, size_t expected_count,
                                       size_t max_memory_bytes, size_t bytes_per_vector);
```

When `max_memory_bytes` is non-zero and the estimated dataset size exceeds `GV_INDEX_SUGGEST_RAM_THRESHOLD_RATIO` (0.7) of the budget, returns `GV_INDEX_TYPE_IVFDISK`. Otherwise falls back to the `index_suggest` heuristics. `bytes_per_vector` of 0 derives the estimate from `dimension`.

### Cosine Normalization

#### `db_set_cosine_normalized`

```c
void db_set_cosine_normalized(GV_Database *db, int enabled);
```

Enables L2 normalization for cosine distance optimization.

---

## Statistics and Monitoring

### Basic Statistics

#### `db_get_stats`

```c
void db_get_stats(const GV_Database *db, GV_DBStats *out);
```

**Statistics Structure:**
```c
typedef struct {
    uint64_t total_inserts;        // Successful insertions (dense + sparse)
    uint64_t total_queries;        // k-NN, filtered and batch queries
    uint64_t total_range_queries;  // Range-search calls
    uint64_t total_wal_records;    // WAL records appended
} GV_DBStats;
```

### Detailed Statistics

#### `db_get_detailed_stats`

```c
int db_get_detailed_stats(const GV_Database *db, GV_DetailedStats *out);
void db_free_detailed_stats(GV_DetailedStats *stats);
```

Returns database metrics including latency histograms, throughput, memory breakdown, recall metrics, and health indicators.

**Detailed Statistics Structure:**
```c
typedef struct {
    GV_DBStats basic_stats;                // Basic aggregated statistics
    GV_LatencyHistogram insert_latency;    // Insert operation latency histogram
    GV_LatencyHistogram search_latency;    // Search operation latency histogram
    double queries_per_second;             // Current QPS
    double inserts_per_second;             // Current IPS
    uint64_t last_qps_update_time;         // When the rates were computed (us since epoch)
    GV_MemoryBreakdown memory;             // Memory breakdown (SoA, index, metadata, WAL)
    GV_RecallMetrics recall;               // Recall metrics for approximate search
    int health_status;                     // 0=healthy, -1=degraded, -2=unhealthy
    size_t deleted_vector_count;           // Number of deleted vectors
    double deleted_ratio;                  // Ratio of deleted vectors (0.0--1.0)
} GV_DetailedStats;
```

**Example:**
```c
GV_DetailedStats stats;
if (db_get_detailed_stats(db, &stats) == 0) {
    printf("QPS: %.1f, Memory: %zu bytes\n",
           stats.queries_per_second, stats.memory.total_bytes);
    printf("Health: %d, Recall: %.2f\n",
           stats.health_status, stats.recall.avg_recall);
    db_free_detailed_stats(&stats);
}
```

---

## Error Handling

### Error Codes

All functions return:
- `0` or positive value: Success
- `-1`: Generic error
- Specific error codes: See function documentation

### Error Messages

Many functions set error messages accessible via:
```c
const char *error = llm_get_last_error(llm);
```

---

## HTTP REST Server

### Server Configuration

```c
typedef struct {
    uint16_t port;                   // Default: 6969
    const char *bind_address;        // Default: "0.0.0.0"
    size_t thread_pool_size;         // Default: 4
    size_t max_connections;          // Default: 100
    size_t request_timeout_ms;       // Default: 30000
    size_t max_request_body_bytes;   // Default: 10MB
    int enable_cors;                 // Default: 0
    const char *cors_origins;        // Default: "*"
    int enable_logging;              // Default: 1
    const char *api_key;             // Optional shared-secret API key
    double max_requests_per_second;  // Rate limit per client IP (0 = unlimited)
    size_t rate_limit_burst;         // Burst size (default: 10)
    const char *data_dir;            // /save output is confined here (default: "./data")
    int allow_unauthenticated;       // INSECURE: allow mutating endpoints without a key (default: 0)
    struct GV_AuthManager *auth_manager; // Optional; overrides api_key (multiple keys, JWT)
    const char *tls_cert_pem;        // PEM cert chain; set with tls_key_pem to serve HTTPS
    const char *tls_key_pem;         // PEM private key
    int read_only;                   // Reject all mutating endpoints with 403 (default: 0)
    struct GV_RBACManager *rbac;     // Optional RBAC engine
    struct GV_QuotaManager *quota;   // Optional per-principal quotas
    const char *trusted_proxies;     // Comma-separated proxies trusted for X-Forwarded-For
    size_t per_ip_connection_limit;  // Max connections per client IP (default: 32, 0 = unlimited)
} GV_ServerConfig;
```

Mutating and admin endpoints fail closed: they are rejected unless `api_key` or `auth_manager` is set, or `allow_unauthenticated` is non-zero.

### Starting the Server

```c
GV_ServerConfig config;
server_config_init(&config);
config.port = 9090;
config.enable_cors = 1;
config.api_key = getenv("GV_API_KEY");

GV_Server *server = server_create(db, &config);
server_start(server);

// ... server runs ...

server_stop(server);
server_destroy(server);
```

### REST Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/health/details` | GET | Detailed health |
| `/livez`, `/readyz` | GET | Liveness and readiness probes |
| `/stats` | GET | Database statistics |
| `/metrics` | GET | Metrics |
| `/jobs/:id` | GET | Background job status |
| `/vectors` | POST | Add vector |
| `/vectors/:id` | GET | Get vector by ID |
| `/vectors/:id` | PUT | Update vector |
| `/vectors/:id` | DELETE | Delete vector |
| `/search` | POST | Vector search |
| `/search/range` | POST | Range search |
| `/search/batch` | POST | Batch search |
| `/txn/begin`, `/txn/commit`, `/txn/rollback` | POST | Transaction lifecycle |
| `/txn/vectors`, `/txn/delete`, `/txn/search` | POST | Operations inside a transaction |
| `/graph/stats` | GET | Graph statistics (needs `server_set_graphs`) |
| `/graph/wal/attach`, `/graph/wal/checkpoint` | POST | Graph WAL management |
| `/kg/expand` | GET | Knowledge-graph context expansion |
| `/kg/wal/attach`, `/kg/wal/checkpoint` | POST | Knowledge-graph WAL management |
| `/ivfdisk/train` | POST | Train an IVFDISK index |
| `/compact` | POST | Trigger compaction |
| `/save` | POST | Save database to disk (path confined to `data_dir`) |

### Web Dashboard

```python
from gigavector import Database, serve_with_dashboard
db = Database.open(None, dimension=4)
server = serve_with_dashboard(db, port=6969)
print(server.login_url)
server.stop()              # or server.wait() to serve until Ctrl+C
```

---

## Hybrid Search (BM25 + Vector)

Combines text-based BM25 ranking with vector similarity.

### Tokenizer

```c
GV_TokenizerConfig tcfg;
tokenizer_config_init(&tcfg);
tcfg.type = GV_TOKENIZER_WHITESPACE;
GV_Tokenizer *tokenizer = tokenizer_create(&tcfg);

const char *text = "hello world";
GV_TokenList tokens = {0};
if (tokenizer_tokenize(tokenizer, text, strlen(text), &tokens) == 0) {
    // tokens.tokens[i].text for i < tokens.count
}
token_list_free(&tokens);
tokenizer_destroy(tokenizer);
```

`GV_TOKENIZER_STANDARD` splits on non-alphanumerics and always removes stopwords.

### BM25 Search

```c
GV_BM25Config config;
bm25_config_init(&config);   // k1 = 1.2, b = 0.75
GV_BM25Index *index = bm25_create(&config);
bm25_add_document(index, doc_id, "document text content");

GV_BM25Result results[10];
int n = bm25_search(index, "query terms", 10, results);
```

### Hybrid Search

```c
GV_HybridConfig config;
hybrid_config_init(&config);
config.fusion_type = GV_FUSION_RRF;   // or GV_FUSION_LINEAR, GV_FUSION_WEIGHTED_RRF, GV_FUSION_DBSF
config.vector_weight = 0.7;
config.text_weight = 0.3;

GV_HybridSearcher *searcher = hybrid_create(db, bm25_index, &config);
GV_HybridResult results[10];
int count = hybrid_search(searcher, query_vector, "query text", 10, results);
hybrid_destroy(searcher);
```

BM25 document ids are database slot indices, so a compaction invalidates them: after one, a text query
on the searcher fails with -1. Rebuild the BM25 index and attach it with
`hybrid_set_bm25(searcher, bm25)`.

---

## Namespaces

Isolate data into separate logical collections.

```c
// Manager owns all namespaces (base_path NULL = in-memory only)
GV_NamespaceManager *mgr = namespace_manager_create("./namespaces");

// Create namespace
GV_NamespaceConfig cfg;
namespace_config_init(&cfg);
cfg.name = "project_a";
cfg.dimension = 128;
GV_Namespace *ns = namespace_create(mgr, &cfg);

// Add vector to namespace
namespace_add_vector(ns, vector, 128);

// Search within namespace
namespace_search(ns, query, k, results, GV_DISTANCE_COSINE);

// List namespaces (caller frees each string and the array)
char **names;
size_t count;
namespace_list(mgr, &names, &count);

// Delete namespace
namespace_delete(mgr, "project_a");

namespace_manager_destroy(mgr);
```

Names are 1 to 63 characters of `[A-Za-z0-9_-]`. `namespace_get` returns a borrowed handle that is
invalid after `namespace_delete` of the same name. Code that may race with a delete uses
`namespace_acquire` and `namespace_release` instead; the last release of a deleted namespace closes
it and removes its files. Release every acquired handle before `namespace_manager_destroy`.

---

## TTL (Time-To-Live)

Automatic expiration of vectors.

```c
GV_TTLConfig cfg;
ttl_config_init(&cfg);
GV_TTLManager *mgr = ttl_create(&cfg);

// Set TTL on vector (seconds)
ttl_set(mgr, vector_index, 3600);  // Expires in 1 hour

// Expiration time (unix seconds, 0 if no TTL) and remaining seconds
uint64_t expire_at, remaining;
ttl_get(mgr, vector_index, &expire_at);
ttl_get_remaining(mgr, vector_index, &remaining);

// Remove TTL
ttl_remove(mgr, vector_index);

// Delete expired vectors now (returns count deleted, or -1)
int expired = ttl_cleanup_expired(mgr, db);

// Or run cleanup on a background thread
ttl_start_background_cleanup(mgr, db);
ttl_stop_background_cleanup(mgr);

ttl_destroy(mgr);
```

`ttl_bind_database(mgr, db)` binds the manager to a database: `ttl_set` then rejects slots that are not
live rows and fingerprints each row, so TTLs follow their rows through compaction. With
`lazy_expiration = 0` binding also starts background cleanup; with the default `1`, rows expire only on
`ttl_cleanup_expired`. `default_ttl_seconds` applies to rows inserted after the first sync with the
database. `ttl_save` / `ttl_load` persist the entries (versioned, checksummed); loaded entries are
re-resolved by fingerprint, so slot renumbering between save and load is tolerated.

---

## Backup and Restore

### CLI Tools

```bash
# Backup database (add --compress, --key-file <path> as needed)
gvbackup --source mydb.db --dest backup.gvb

# Restore database (add --key-file <path>, --force as needed)
gvrestore --source backup.gvb --dest restored.db

# Inspect database
gvinspect mydb.db
```

### C API

```c
// Create backup
GV_BackupOptions opts;
backup_options_init(&opts);
opts.compression = GV_BACKUP_COMPRESS_ZLIB;
opts.include_wal = 1;
GV_BackupResult *res = backup_create(db, "backup.gvb", &opts, NULL, NULL);
if (!res || !res->success) { /* res->error_message */ }
backup_result_free(res);

// Restore backup to a file
GV_RestoreOptions ropts;
restore_options_init(&ropts);
res = backup_restore("backup.gvb", "restored.db", &ropts, NULL, NULL);
backup_result_free(res);
```

The `progress` callback (`GV_BackupProgressCallback`) and its `user_data` may be NULL. `backup_restore_to_db` restores straight into an in-memory `GV_Database **`.

Both CLIs read the password from `--key-file <path>` (first line) or `GV_BACKUP_KEY`. The older
`--encrypt <key>` / `--key <password>` arguments still work but print a warning, since the password is
visible in the process list.

Backups are format v4; v1 to v3 files still load. `GV_BACKUP_COMPRESS_LZ4` uses the in-tree compressor;
`GV_BACKUP_COMPRESS_ZLIB` needs a build with zlib (`GV_HAVE_ZLIB`) and is rejected otherwise. An
incremental backup (`backup_create_incremental`) is a differential against its base and cannot be
restored on its own: merge it into a full backup with `backup_merge`, or `backup_merge_with_key` when
the inputs are encrypted (the key decrypts every input and encrypts the output).

---

## Authentication

### API Key Auth

For a single shared secret, set `GV_ServerConfig.api_key`. For multiple keys (with expiry and revocation) or JWT, create an auth manager and pass it in the server config:

```c
GV_AuthConfig auth_config;
auth_config_init(&auth_config);
auth_config.type = GV_AUTH_API_KEY;
GV_AuthManager *auth = auth_create(&auth_config);

char key[65], key_id[33];
auth_generate_api_key(auth, "ci client", 0, key, key_id);

GV_ServerConfig config;
server_config_init(&config);
config.auth_manager = auth;   // takes precedence over config.api_key
GV_Server *server = server_create(db, &config);
```

### Authorization (Fine-Grained)

GigaVector provides a fine-grained authorization system with permission flags and resource-level access control.

#### Permission Flags

```c
typedef enum {
    GV_PERM_NONE   = 0,   // No permissions
    GV_PERM_READ   = 1,   // Read vectors / search
    GV_PERM_WRITE  = 2,   // Add / update vectors
    GV_PERM_DELETE = 4,   // Delete vectors
    GV_PERM_ADMIN  = 8,   // Manage users / namespaces
    GV_PERM_ALL    = 15   // All permissions
} GV_Permission;

typedef enum {
    GV_RESOURCE_GLOBAL    = 0,   // Database level
    GV_RESOURCE_NAMESPACE = 1,   // Specific namespace
    GV_RESOURCE_VECTOR    = 2    // Specific vector
} GV_ResourceType;
```

#### Lifecycle

```c
GV_AuthzManager *authz_create(void);
void authz_destroy(GV_AuthzManager *authz);
int authz_init_builtin_roles(GV_AuthzManager *authz);  // creates "admin", "reader", "writer"
```

#### Role Management

```c
int authz_define_role(GV_AuthzManager *authz, const char *name,
                          uint32_t permissions, const char **namespaces,
                          size_t namespace_count);
int authz_remove_role(GV_AuthzManager *authz, const char *name);
int authz_get_role(GV_AuthzManager *authz, const char *name, GV_Role *role);
int authz_list_roles(GV_AuthzManager *authz, GV_Role **roles, size_t *count);
```

#### User-Role Assignment

```c
int authz_assign_role(GV_AuthzManager *authz, const char *subject, const char *role_name);
int authz_revoke_role(GV_AuthzManager *authz, const char *subject, const char *role_name);
```

#### Authorization Checks

```c
int authz_check(GV_AuthzManager *authz, const GV_Identity *identity,
                    GV_Permission permission, GV_ResourceType resource_type,
                    const char *resource_name, GV_AuthzResult *result);

// Convenience helpers (return 1 if allowed, 0 if denied)
int authz_can_read(GV_AuthzManager *authz, const GV_Identity *identity, const char *ns);
int authz_can_write(GV_AuthzManager *authz, const GV_Identity *identity, const char *ns);
int authz_can_delete(GV_AuthzManager *authz, const GV_Identity *identity, const char *ns);
int authz_is_admin(GV_AuthzManager *authz, const GV_Identity *identity);
```

**Example:**
```c
GV_AuthzManager *authz = authz_create();
authz_init_builtin_roles(authz);

// Define a custom role scoped to one namespace
const char *ns[] = {"production"};
authz_define_role(authz, "prod_reader", GV_PERM_READ, ns, 1);

// Assign role to a user
authz_assign_role(authz, "user_123", "prod_reader");

// Check access
GV_AuthzResult result;
authz_check(authz, identity, GV_PERM_READ, GV_RESOURCE_NAMESPACE, "production", &result);
if (result.allowed) { /* proceed */ }

authz_destroy(authz);
```

`authz` is a thin layer over `rbac` (`security/rbac.h`). RBAC rules name a resource: a namespace, a
`prefix*` pattern, or `*`. The REST server and the binary protocol server check rules against `rbac_namespace` in
`GV_ServerConfig` / `GV_GrpcConfig` (NULL means `"*"`, so only wildcard rules match), and
`api_policy_authorize_ns` checks a specific namespace. `rbac_replace_rules` swaps all rules of a role
atomically; `rbac_delete_role` also revokes the role from every user.

---

## GPU Acceleration

Requires CUDA. The GPU API lives in `include/specialized/gpu.h` and is a
standalone context/index layer rather than flags on `GV_Database`.

```c
#include "specialized/gpu.h"

// Check GPU availability
if (gpu_available()) {
    GV_GPUDeviceInfo info;
    gpu_get_device_info(0, &info);  // device 0
    printf("GPU: %s, Memory: %zu MB\n", info.name, info.total_memory / (1024 * 1024));
}

// Create a GPU context
GV_GPUConfig cfg;
gpu_config_init(&cfg);
cfg.device_id = 0;  // -1 for auto
GV_GPUContext *ctx = gpu_create(&cfg);

// Upload an existing database to the GPU
GV_GPUIndex *gi = gpu_index_from_db(ctx, db);

// GPU-accelerated k-NN search
GV_GPUSearchParams params = { .metric = GV_GPU_EUCLIDEAN, .k = k };
size_t indices[K];
float distances[K];
gpu_index_search(gi, query, &params, indices, distances);

// Batch search (num_queries x k results)
gpu_index_knn_search(gi, queries, num_queries, &params, all_indices, all_distances);

gpu_index_destroy(gi);
gpu_destroy(ctx);
```

An index built with `gpu_index_from_db` holds the database's live rows. Its search results are database
vector ids, and `gpu_index_remove` / `gpu_index_update` take database ids. `gpu_batch_search_ex(ctx, db,
queries, num_queries, k, metric, indices, distances)` searches a database's live rows directly; it pads
with `(size_t)-1` / `FLT_MAX` when `k` exceeds the live count.

---

## Streaming Ingestion

There is no streaming search API. `admin/streaming.h` provides a stream consumer that ingests vectors from a message source into a database.

```c
GV_StreamConfig cfg;
stream_config_init(&cfg);
cfg.source = GV_STREAM_KAFKA;
cfg.kafka.brokers = "localhost:9092";
cfg.kafka.topic = "vectors";

GV_StreamConsumer *consumer = stream_create(db, &cfg);
stream_set_extractor(consumer, my_extractor, NULL);  // GV_VectorExtractor: message -> vector + metadata
stream_start(consumer);

// ... later
stream_stop(consumer);
stream_destroy(consumer);
```

Kafka needs a build with librdkafka (`HAVE_RDKAFKA`; `make` and CMake enable it when librdkafka is found). Without it, and for the Pulsar, Redis and custom sources, which have no backend, `stream_create` fails; there is no synthetic fallback. Tests use the `GV_STREAM_TEST_SYNTHETIC` source, which inserts deterministic vectors every batch.

---

## Graph Durability and Transactions

### `graph_wal_attach`

```c
int graph_wal_attach(GV_GraphDB *g, const char *snapshot_path);
```

Enables crash-safe write-ahead logging for the property graph. Every mutation
is appended to `<snapshot_path>.wal` and fsynced before the mutating call
returns. `graph_load(snapshot_path)` replays the log over the last snapshot;
`graph_save` to the same path truncates it (checkpoint).

### `graph_wal_checkpoint`

```c
int graph_wal_checkpoint(GV_GraphDB *g);
```

Truncates and fsyncs the attached WAL. Call after saving to a different path.

### `kg_wal_attach` / `kg_wal_checkpoint`

```c
int kg_wal_attach(GV_KnowledgeGraph *kg, const char *snapshot_path);
int kg_wal_checkpoint(GV_KnowledgeGraph *kg);
```

Identical semantics for the knowledge graph (entities, relations, properties,
and embeddings are all logged).

### `graph_version`

```c
uint64_t graph_version(const GV_GraphDB *g);
```

Monotonic mutation counter; bumps on every committed change. Use it to detect
concurrent modification between reads.

### Read transactions

```c
GV_GraphReadTxn *txn = graph_read_txn_begin(g);   /* pins a consistent snapshot */
const GV_GraphNode *n = graph_read_txn_get_node(txn, id);
int m = graph_read_txn_find_nodes_by_label(txn, "Person", ids, max);
uint64_t v = graph_read_txn_version(txn);
graph_read_txn_end(txn);
```

Repeatable reads across multiple calls while other threads mutate; writers
cannot commit until the transaction ends. Keep transactions short.

### Write transactions

```c
GV_GraphWriteTxn *t = graph_write_txn_begin(g);
uint64_t a = graph_write_txn_add_node(t, "Person");
uint64_t b = graph_write_txn_add_node(t, "Person");
graph_write_txn_add_edge(t, a, b, "KNOWS", 1.0f);   /* may reference staged nodes */
graph_write_txn_set_node_prop(t, a, "name", "Zed");
graph_write_txn_commit(t);      /* atomic: one WAL fsync + apply */
/* or: */ graph_write_txn_abort(t);
```

All-or-nothing application; nothing is visible to other threads until commit.

---

## Knowledge Graph Expansion

### `kg_expand_context`

```c
int kg_expand_context(const GV_KnowledgeGraph *kg, const uint64_t *seeds,
                      size_t n_seeds, size_t radius,
                      GV_KGTriple *out, size_t max_count);
```

GraphRAG-style multi-hop retrieval: collects every triple whose subject or
object lies within `radius` hops of any seed entity (deduplicated). The
query-time complement of chunk provenance joins.

### Property deletion

```c
int kg_remove_entity_prop(GV_KnowledgeGraph *kg, uint64_t id, const char *key);
int kg_remove_relation_prop(GV_KnowledgeGraph *kg, uint64_t id, const char *key);
```

Delete properties outright (Cypher `REMOVE n.prop` uses these). Deleting a
relation's `chunk_id` also updates the chunk index. Both are WAL-logged.

---

## Memory Layer Rollback

### `memory_delete_by_source`

```c
int memory_delete_by_source(GV_MemoryLayer *layer, const char *source);
```

Deletes every memory whose provenance (`source` metadata) matches; the third
leg of cross-layer rollback alongside `db_delete_by_id` and
`kg_remove_relations_by_chunk`.

---

## Analytics Extensions

### `graph_betweenness_centrality_approx`

```c
int graph_betweenness_centrality_approx(const GV_GraphDB *g, int weighted,
                                        int directed, size_t num_pivots,
                                        GV_GraphNodeScores *out);
```

Landmark-sampled Brandes: exact runs from `num_pivots` uniformly spaced pivot
sources scaled by N/K, parallel over pivots. Use for large graphs where exact
O(V·E) Brandes is too slow.

### Cached CSR builds

```c
GV_CSR *m = gv_csr_build_cached(g, ctx, GV_CSR_OUT, 0);
```

Memoized per (graph version, orientation, weighted); rebuilds only after
mutations. Cache-owned: do not free. Back-to-back algorithms over one snapshot
skip redundant construction. `gv_csr_cache_clear()` forces a drop.

---

## Sharding and Clustering

### Sharding

```c
GV_ShardConfig config;
shard_config_init(&config);
config.shard_count = 4;
config.strategy = GV_SHARD_HASH;  // or GV_SHARD_RANGE, GV_SHARD_CONSISTENT
GV_ShardManager *mgr = shard_manager_create(&config);

// Register shards and attach local databases
shard_add(mgr, 0, "host1:8080");
shard_attach_local(mgr, 0, db0);

// Route a vector id to its shard
int shard_id = shard_for_vector(mgr, vector_id);

// Fan-out k-NN over every online shard with a local database, merged top-k
int n = shard_search(mgr, query, k, results, GV_DISTANCE_COSINE);

shard_manager_destroy(mgr);
```

Shard RPC listeners (`shard_rpc_serve_ex` with a `GV_ShardRpcConfig` from `shard_rpc_config_init`) bind
127.0.0.1 unless `bind_addr` is set and refuse to start without a shared secret (`secret`, else
`GV_CLUSTER_SECRET`) unless `allow_unauthenticated` is set. Clients pass credentials with the `*_auth`
calls (`shard_rpc_search_auth`, `shard_rpc_search_targets_auth`, `shard_rpc_fetch_members_auth`).
`cluster_start` and `cluster_enable_raft` likewise fail without `cluster_set_secret` or
`GV_CLUSTER_SECRET`. The shard RPC and Raft wire formats changed in this release, so nodes of different
versions cannot talk to each other.

### Replication

```c
GV_ReplicationConfig config;
replication_config_init(&config);
config.node_id = "node1";
config.listen_address = "0.0.0.0:7000";
GV_ReplicationManager *repl = replication_create(db, &config);

replication_add_follower(repl, "node2", "replica1:7000");
replication_start(repl);

// ... later
replication_stop(repl);
replication_destroy(repl);
```

TCP replication needs a shared secret (`GV_ReplicationConfig.secret`, else `GV_REPL_SECRET`) unless `allow_unauthenticated` is set. The default `listen_address` is `0.0.0.0:7001`.

Read routing across replicas is set with `replication_set_read_policy` (`GV_READ_LEADER_ONLY`, `GV_READ_ROUND_ROBIN`, `GV_READ_LEAST_LAG`, `GV_READ_RANDOM`). Raft consensus is opt-in via `replication_enable_raft` (see `admin/replication.h`).

---

## Thread Safety

- **Database**: each `GV_Database` has one `pthread_rwlock_t`. Searches and stats take it for reading and run concurrently; inserts, updates, deletes, compaction and vacuum take it for writing. On glibc the lock is writer-preferring, so a steady search load cannot starve writers. The lock is not recursive: do not re-enter the same database from code that already holds it, since a nested read lock deadlocks once a writer is queued.
- **CDC / webhook sinks**: attach them (`db_set_cdc_stream`, `db_set_webhook_manager`) before concurrent mutations start.
- **DiskANN**: the public API is thread-safe; `diskann_create`/`diskann_load` are constructors and `diskann_destroy` must not race with other calls on the index (`index/diskann.h`).
- **Graph database**: node and edge pointers returned by `graph_get_node` and friends are valid only until the next change to the graph, by any thread. Wrap multi-call reads in `graph_read_lock()`/`graph_read_unlock()` or use a `graph_read_txn_begin()` snapshot, and do not mutate while holding the read lock (`features/graph_db.h`).

---

## Resource Management

### Resource Limits

```c
typedef struct {
    size_t max_memory_bytes;           // Maximum memory usage (0 = unlimited)
    size_t max_vectors;                // Maximum number of vectors (0 = unlimited)
    size_t max_concurrent_operations;  // Maximum concurrent operations (0 = unlimited)
} GV_ResourceLimits;
```

#### `db_set_resource_limits`

```c
int db_set_resource_limits(GV_Database *db, const GV_ResourceLimits *limits);
```

Applies resource constraints to the database. Inserts and operations will be rejected when limits are exceeded.

**Returns:** 0 on success, -1 on error

#### `db_get_resource_limits`

```c
void db_get_resource_limits(const GV_Database *db, GV_ResourceLimits *limits);
```

#### `db_get_memory_usage`

```c
size_t db_get_memory_usage(const GV_Database *db);
```

Returns estimated memory usage in bytes.

#### `db_get_concurrent_operations`

```c
size_t db_get_concurrent_operations(const GV_Database *db);
```

Returns the number of currently active operations.

**Example:**
```c
GV_ResourceLimits limits = {
    .max_memory_bytes = 1024 * 1024 * 1024,  // 1GB
    .max_vectors = 1000000,
    .max_concurrent_operations = 100
};
db_set_resource_limits(db, &limits);

size_t mem = db_get_memory_usage(db);
printf("Memory usage: %zu bytes\n", mem);
```

### Health Check

#### `db_health_check`

```c
int db_health_check(const GV_Database *db);
```

Checks database integrity, index consistency, and resource usage.

**Returns:**
- `0`: healthy
- `-1`: degraded (e.g., high deleted ratio, approaching resource limits)
- `-2`: unhealthy (e.g., corrupt index, exceeded limits)

### Memory-Mapped Loading

#### `db_open_mmap`

```c
GV_Database *db_open_mmap(const char *filepath, size_t dimension, GV_IndexType index_type);
```

Opens a database by memory-mapping an existing snapshot file. The database is **read-only**: WAL is disabled and modifications are not persisted. Useful for fast startup and sharing data across processes.

**Returns:** Database handle or NULL on error

**Example:**
```c
GV_Database *db = db_open_mmap("snapshot.db", 128, GV_INDEX_TYPE_HNSW);
// Search works normally
int count = db_search(db, query, 10, results, GV_DISTANCE_COSINE);
// Writes are not persisted
db_close(db);
```

### Compaction Control

#### `db_compact`

```c
int db_compact(GV_Database *db);
```

Triggers immediate compaction: reclaims space from deleted vectors and checkpoints. Reads and writes go on meanwhile;
only the final swap excludes them. Needs memory for a second copy of the remaining rows and their index while it runs.

**Returns:** 0 on success, -1 on error

#### `db_start_background_compaction` / `db_stop_background_compaction`

```c
int db_start_background_compaction(GV_Database *db);
void db_stop_background_compaction(GV_Database *db);
```

Starts or stops a background thread that runs compaction periodically.

#### `db_set_compaction_interval`

```c
void db_set_compaction_interval(GV_Database *db, size_t interval_sec);
```

Sets the interval (in seconds) between background compaction runs. Default: 300.

#### `db_set_wal_compaction_threshold`

```c
void db_set_wal_compaction_threshold(GV_Database *db, size_t threshold_bytes);
```

Sets the WAL size threshold that triggers compaction. Default: 10 MB.

#### `db_set_deleted_ratio_threshold`

```c
void db_set_deleted_ratio_threshold(GV_Database *db, double ratio);
```

Sets the ratio of deleted vectors (0.0 to 1.0) that triggers compaction. Default: 0.1.

### Exact Search Control

#### `db_set_exact_search_threshold`

```c
void db_set_exact_search_threshold(GV_Database *db, size_t threshold);
```

Sets the maximum collection size below which search falls back to brute-force exact scan (bypassing the index). Useful for small collections where index overhead is wasteful.

#### `db_set_force_exact_search`

```c
void db_set_force_exact_search(GV_Database *db, int enabled);
```

When enabled (non-zero), all searches use brute-force exact scan regardless of collection size.

### Batch Clusters

#### `db_set_batch_clusters`

```c
void db_set_batch_clusters(GV_Database *db, int enabled);
```

When enabled, unfiltered batch searches of an HNSW index with a Euclidean or cosine metric may scan clusters of short
codes instead of walking the graph once per query. Batches of about 64 queries and more gain most; small ones keep
walking. The clusters are built inside a batch search after enough batches have run, and measured on their queries to
match the recall the graph gives for the same `ef`. Writers wait for that build, and it takes about 200 bytes a row.
Off by default; `gvserver` reads `GV_BATCH_CLUSTERS=1`.

### IVF-PQ Per-Query Tuning

#### `db_search_ivfpq_opts`

```c
int db_search_ivfpq_opts(const GV_Database *db, const float *query_data, size_t k,
                            GV_SearchResult *results, GV_DistanceType distance_type,
                            size_t nprobe_override, size_t rerank_top);
```

Performs IVF-PQ search with per-query overrides for nprobe and rerank pool size.

**Parameters:**
- `nprobe_override`: Number of inverted lists to probe (0 uses default from config)
- `rerank_top`: Number of candidates to rerank with full-precision vectors (0 to disable)

**Returns:** Number of results found

### Persistence

#### `db_save`

```c
int db_save(const GV_Database *db, const char *filepath);
```

Saves database snapshot. WAL is automatically replayed on next open.

Current formats: snapshot v9 for HNSW and IVFDisk (mapped at open, a checksum per page; `db_verify_snapshot(db)`
verifies all of it at once), snapshot v8 for the other index types, and WAL v8 (the
checkpoint generation lives in the WAL header). Older snapshots and WALs still load; the
`<wal>.ckptgen` sidecar is read only for pre-v5 WALs.

#### Storage helpers

```c
size_t   db_count(const GV_Database *db);   /* storage/db_index_ops.h; was db_count_locked */
uint64_t db_compaction_epoch(const GV_Database *db);
int      db_wal_failed(GV_Database *db);
int      db_update_vector_locked(GV_Database *db, size_t vector_index, const float *data, size_t dimension);
```

`db_compaction_epoch` is bumped by every compaction that renumbers slots, so a changed value
invalidates saved slot ids. `db_wal_failed` returns 1 when the WAL has latched a failure and rejects
writes. `db_update_vector_locked` is `db_update_vector` for a caller already holding the write lock; it
emits no change event.

---

## Transactions (MVCC)

Snapshot-isolation transactions. Declared in `storage/transaction.h`. A transaction reads a
consistent snapshot (`commit_version` at `db_begin`), buffers its own writes (read-your-writes),
and commits atomically with first-committer-wins write-write conflict detection.

#### `db_begin`

```c
GV_DBTxn *db_begin(GV_Database *db);
```

Starts a transaction pinned to the current committed snapshot. Returns a handle, or NULL on error.

#### `db_txn_add_vector` / `db_txn_delete` / `db_txn_search`

```c
int db_txn_add_vector(GV_DBTxn *txn, const float *data, size_t dimension);
int db_txn_delete(GV_DBTxn *txn, size_t vector_index);
int db_txn_search(GV_DBTxn *txn, const float *query, size_t k,
                  GV_SearchResult *results, GV_DistanceType distance_type);
```

Buffered write/delete and a snapshot read that also sees the transaction's own uncommitted writes.

#### `db_commit` / `db_rollback`

```c
int db_commit(GV_DBTxn *txn);    /* GV_TXN_OK (0) or GV_TXN_CONFLICT (1); frees txn */
int db_rollback(GV_DBTxn *txn);  /* discards buffered writes; frees txn */
```

`db_commit` assigns a new `commit_version`, checks for write-write conflicts against concurrently
committed changes (returns `GV_TXN_CONFLICT` on conflict), applies the writes, and WAL-logs deletes.
A transaction with staged deletes also gets `GV_TXN_CONFLICT` when a compaction renumbered slots after
`db_begin`. CDC events are published in commit order (`cdc_reserve` / `cdc_publish_reserved`).

#### `db_search_at_version`

```c
int db_search_at_version(const GV_Database *db, const float *query_data, size_t k,
                         GV_SearchResult *results, GV_DistanceType distance_type, uint64_t snapshot);
```

Non-transactional snapshot read: returns only vectors visible at `snapshot` (create_version ≤
snapshot and not yet deleted at snapshot). `db_search` calls this with the latest committed version.

#### `db_txn_gc`

```c
size_t db_txn_gc(GV_Database *db, uint64_t safe_below);
```

Reclaims tombstoned vectors no snapshot at or after `safe_below` can still see; returns the number
reclaimed.

**Example:**
```c
GV_DBTxn *txn = db_begin(db);
db_txn_add_vector(txn, vec, dim);
if (db_commit(txn) == GV_TXN_CONFLICT) { /* retry */ }
```

---

## WiscKey Value Store

Opt-in key->value store with WiscKey-style key/value separation: a uint64 key index in memory over
an append-only value log with CRC and garbage collection. Declared in `storage/database.h`
(the underlying primitives are in `storage/vlog.h` and `storage/value_store.h`).

```c
int db_value_store_enable(GV_Database *db, const char *path);
int db_value_store_put(GV_Database *db, uint64_t key, const void *value, size_t len);
int db_value_store_get(GV_Database *db, uint64_t key, void **value_out, size_t *len_out); /* caller frees *value_out */
int db_value_store_delete(GV_Database *db, uint64_t key);
int db_value_store_gc(GV_Database *db);   /* compact the log, dropping dead records */
```

The index is rebuilt from the durable log on reopen. Useful for offloading large auxiliary
payloads (documents, blobs) away from the dense vector store.

---

## Storage Tiers

Access-aware hot/warm/cold tiering. Declared in `storage/tiered_storage.h`. Layered on the age
thresholds from `gv_db_set_tiering_config`, a vector is promoted by **recency** (accessed within a
window) or **frequency** (access count threshold); `db_search` records accesses automatically.

```c
int gv_db_set_tiering_config(GV_Database *db, uint64_t hot_max_age_sec,
                             uint64_t warm_max_age_sec, size_t hot_max_vectors);
int gv_db_set_access_tiering_policy(GV_Database *db, uint64_t access_recency_window_sec,
                                    uint32_t hot_min_access_count);
int gv_db_record_vector_access(GV_Database *db, size_t vec_id);   /* no-op if tiering disabled */
int gv_db_get_vector_tier(const GV_Database *db, size_t vec_id, GV_StorageTier *out);
int gv_db_tiering_stats(const GV_Database *db, size_t *hot, size_t *warm, size_t *cold);
```

`GV_StorageTier` is `GV_TIER_HOT` / `GV_TIER_WARM` / `GV_TIER_COLD`.

Tiering only classifies vectors; it does not move data between memory and disk.

---

## Raft Consensus Core

A standalone, transport-agnostic Raft implementation (leader election + log replication) in
`admin/raft.h`. Driven by `raft_tick` (clock) and `raft_step` (incoming message); emits outbound
messages via a caller-supplied `send` callback, so it can run over TCP or an in-memory simulation.
`admin/replication.c` drives it as an opt-in consensus mode: `replication_enable_raft` creates the
core, `replication_raft_tick` advances it and delivers messages, and `replication_raft_submit`
(leader only) appends a command.

```c
GV_Raft *raft_create(int id, const int *peers, size_t n_peers,
                     const GV_RaftConfig *cfg, const GV_RaftCallbacks *cb);
void raft_tick(GV_Raft *r, uint32_t ms);            /* advance clock; may elect / heartbeat */
void raft_step(GV_Raft *r, int from, const GV_RaftMsg *msg);   /* handle an RPC */
int  raft_submit(GV_Raft *r, const void *data, size_t len, uint64_t *index_out);  /* leader only */
GV_RaftRole raft_role(const GV_Raft *r);
uint64_t    raft_commit_index(const GV_Raft *r);
void raft_destroy(GV_Raft *r);
```

Callbacks (`GV_RaftCallbacks`): `send(ctx, to, msg)`, `apply(ctx, index, data, len)` on commit, and
optional `persist(ctx, term, voted_for)`. Implements the Raft safety rules (up-to-date vote check,
AppendEntries log-consistency check with conflict truncation, commit restricted to current-term
entries replicated on a quorum).

---

## Performance Tips

See [Performance Tuning](performance.md) for optimization guidelines.

---

For more examples, see [Basic Usage Examples](examples/basic_usage.md) and [Advanced Features](examples/advanced_features.md).
