# Architecture

> **Note (checked 2026-12-12):** file paths below follow the current layout (`include/<area>/`,
> `src/<area>/`, e.g. `src/index/hnsw.c`). This document does not cover several subsystems:
> MVCC snapshot-isolation transactions (`src/storage/transaction.c`), access-aware storage tiers
> (`src/storage/tiered_storage.c`), the WiscKey value-log (`src/storage/vlog.c` +
> `src/storage/value_store.c`), and the Raft consensus core (`src/admin/raft.c`). See
> `docs/api_reference.md` for those.

## Overview

GigaVector is a vector database library written in C, designed for:

- **Approximate Nearest Neighbor (ANN) Search**: Multiple index types (FLAT, K-D Tree, HNSW, IVF-PQ, IVF-Flat, PQ, LSH, IVF-SQ8, IVF-TurboQuant, RaBitQ, Sparse, DiskANN, IVFDisk)
- **Semantic Memory**: Store, retrieve, and consolidate memories with importance scoring
- **LLM Integration**: Extract memories from conversations using large language models
- **Knowledge Graphs**: Build entity-relationship graphs for context-aware retrieval
- **Production Ready**: WAL, compaction, monitoring, and resource limits

### Key Design Principles

1. **Zero Dependencies**: Core library has no external dependencies (SQLite/cURL optional for LLM)
2. **Memory Efficient**: Structure-of-Arrays storage, quantization options
3. **Language Agnostic**: All scoring/analysis uses statistical methods, not keyword lists
4. **Modular**: Use only the components you need

---

## Vector Database Algorithms

### HNSW (Hierarchical Navigable Small Worlds)

**File**: `include/index/hnsw.h`, `src/index/hnsw.c`

HNSW is a graph-based approximate nearest neighbor algorithm that builds a hierarchical structure of navigable small world graphs.

#### How It Works

1. **Hierarchy**: Vectors are inserted at multiple levels with decreasing probability. Higher levels are sparse (few nodes, long-range links), lower levels are dense (all nodes, short-range links).
2. **Navigation**: Search starts at the top level and greedily navigates to the nearest neighbor at each level.
3. **Refinement**: Descends through levels, expanding the candidate set at each layer until reaching level 0.

#### Configuration

```c
typedef struct {
    size_t M;                // Connections per node (default: 16)
    size_t efConstruction;   // Candidate list during build (default: 200)
    size_t efSearch;         // Candidate list during search (default: 50)
    size_t maxLevel;         // Max hierarchy levels (auto-calculated)
    int use_binary_quant;    // Binary quantization for fast candidate selection
    size_t quant_rerank;     // Candidates to rerank with exact distance
    int use_acorn;           // ACORN-style exploration for filtered search
    size_t acorn_hops;       // Exploration depth (1-2 hops)
    GV_DistanceType distance_type; // Metric used during construction (default: EUCLIDEAN)
    int sq8;                 // 8-bit graph walk with exact rerank: 0 auto, 1 on, -1 off
} GV_HNSWConfig;
```

#### 8-bit graph walk

At scale, HNSW search is limited by memory bandwidth, not compute: an ef=100 query at 768
dimensions reads about 5 MB of float vectors, so on a laptop memory bus throughput stops growing
after about 4 threads. For Euclidean indexes with 64 or more dimensions, the index therefore keeps an
8-bit code per vector (one byte per dimension, with a per-dimension origin and step fitted on a
sample of up to 65,536 vectors) and walks the graph on those codes. Every candidate in the final list
is then re-scored with the float vector, so reported distances stay exact. Construction does the
same: candidate search and neighbor selection use codes, falling back to exact distances for
neighbors closer together than codes can tell apart. When the dimensions have similar ranges they
share one step and codes use 7 bits, which lets integer kernels (AVX2, AVX-VNNI, NEON) compare two
codes directly.

Rows that are not linked yet are scanned directly. A tail of 512 or more unlinked rows also gets
one-bit sketches, whose distance lower bounds let a query skip most of the scan. A background
thread links the tail one node per read-lock hold. It also keeps `<wal>.links`, a cache of the graph
links, so opening from the log alone only relinks rows that are newer than the cache.

The codes cost one byte per dimension (768 MB at 1M x 768). Because the float vectors are then
only read to re-score candidates, a snapshot's mapped vector section is left file-backed and
reclaimable instead of being copied into private memory. The code ranges are saved with the index
(HNSW format 5), so a reloaded index walks the graph exactly as it did before the save; older
snapshots fit new ranges when they load. Set `sq8 = -1` to walk the float vectors instead.

At 200k x 768 on an i7-1255U (M=16, efConstruction=200, 12 threads), against hnswlib on the
same data:

| | hnswlib | float walk | 8-bit walk |
|---|---|---|---|
| Build | 100.7 s | 106.7 s | 55-67 s |
| Recall@10, ef=50 / 100 | 0.991 / 0.9996 | 0.991 / 0.9996 | 0.987-0.991 / 0.9996 |
| Latency, ef=100, one thread | 0.84 ms | 1.09 ms | 0.54 ms (0.41 ms pinned to a P-core) |
| QPS, ef=100, 12 threads | 5,557 | 4,652 | 8,300-9,400 |

#### Trade-offs

| Parameter | Higher Value | Lower Value |
|-----------|--------------|-------------|
| `M` | Better recall, more memory | Faster, less memory |
| `efConstruction` | Better graph quality, slower build | Faster build |
| `efSearch` | Better recall, slower search | Faster search |

#### When to Use

- **Best for**: Medium to large datasets (10K - 10M vectors)
- **Memory**: ~1.2x raw data size
- **Latency**: Sub-millisecond for most queries
- **Recall**: 95%+ with default settings

Saved graphs are format 3, which preserves row ids across save and load (format 2 still loads).

---

### IVF-PQ (Inverted File with Product Quantization)

**File**: `include/index/ivfpq.h`, `src/index/ivfpq.c`

IVF-PQ combines coarse quantization with product quantization for memory-efficient search on very large datasets.

#### How It Works

1. **Coarse quantization (IVF)**: Vectors are partitioned into clusters via k-means. At query time only the nearest `nprobe` clusters are searched.
2. **Product quantization (PQ)**: Each vector is split into `m` sub-vectors, each encoded as a codebook index (`nbits` bits). A 128-d float32 vector (512 bytes) compresses to 4-8 bytes.

#### Configuration

Zero-valued fields take the defaults set in `gv_ivfpq_create()`:

```c
typedef struct {
    size_t nlist;              // Coarse centroids (0 = chosen at training)
    size_t m;                  // Subquantizers, must divide dimension (default: 8 for dim >= 64)
    uint8_t nbits;             // Bits per code, 1-8 (default: 8)
    size_t nprobe;             // Lists to search (0 = sqrt(nlist) / 2, at least 4)
    size_t train_iters;        // K-means iterations (default: 25)
    size_t default_rerank;     // Rerank pool size (default: 200)
    int use_cosine;            // Cosine normalization
    int use_scalar_quant;      // Additional scalar quantization
    GV_ScalarQuantConfig scalar_quant_config; // Used when use_scalar_quant is set
    float oversampling_factor; // Candidate oversampling (default: 3.0)
    int use_opq;               // OPQ rotation on residuals (ignored with cosine or scalar quant)
} GV_IVFPQConfig;
```

#### Workflow

The IVF-PQ entry points in `include/index/ivfpq.h` keep a `gv_` prefix and operate on an opaque `void *` handle.

```c
// 1. Create index
void *index = gv_ivfpq_create(dimension, &config);

// 2. Train on representative data (num_training row-major vectors)
gv_ivfpq_train(index, training_data, num_training);

// 3. Insert vectors (the index takes ownership on success)
for (size_t i = 0; i < num_vectors; i++) {
    GV_Vector *v = vector_create_from_data(dimension, &data[i * dimension]);
    if (gv_ivfpq_insert(index, v) != 0) vector_destroy(v);
}

// 4. Search (0 = use configured nprobe / default rerank)
GV_SearchResult results[10];
int found = gv_ivfpq_search(index, query, 10, results, GV_DISTANCE_EUCLIDEAN,
                            0 /* nprobe_override */, 0 /* rerank_top */);
```

#### Memory Calculation

```
Memory = n_vectors * (m * nbits / 8) + codebook_size
       = 1M vectors * (8 * 8 / 8) + negligible
       = 8 MB (vs 512 MB for raw float32 with d=128)
```

#### When to Use

- **Best for**: Very large datasets (1M+ vectors)
- **Memory**: 32x+ compression vs raw data
- **Latency**: Higher than HNSW but scalable
- **Recall**: 90%+ with proper nprobe/rerank

Saved indexes are file format 3, which also stores the scalar-quantization template when
`use_scalar_quant` is set; older files still load.

---

### K-D Tree

**File**: `include/index/kdtree.h`, `src/index/kdtree.c`

K-D Tree is a space-partitioning data structure for exact nearest neighbor search in low dimensions.

#### How It Works

Each level of the tree splits space along alternating dimensions. For example, the root splits on x, its children split on y, and so on. Search prunes branches whose bounding regions are farther than the current best.

#### When to Use

- **Best for**: Small datasets (<20K) OR low dimensions (<64)
- **Memory**: ~2x raw data size (tree structure)
- **Latency**: O(log n) average case
- **Recall**: 100% (exact search)

#### Limitations

- **Curse of dimensionality**: Performance degrades significantly above 20-30 dimensions
- Not suitable for high-dimensional embeddings (768, 1536 dimensions)

Saving writes format 2: the SoA storage with row ids and tombstones; the tree is rebuilt on load, so
row ids survive a round trip. The legacy pre-order node format still loads, with rows appended in
tree order.

---

### FLAT (Brute Force)

**File**: `include/index/flat.h`, `src/index/flat.c`

Exact search: every query scans all live vectors in SoA storage and keeps the top k. `GV_FlatConfig.use_simd` (default: 1) selects the SIMD distance kernels. Recall is 100%; cost is O(n * d) per query. `index_suggest()` picks it for very small collections (<= 500 vectors).

---

### IVF-Flat

**File**: `include/index/ivfflat.h`, `src/index/ivfflat.c`

K-means partitions vectors into `nlist` inverted lists holding the raw float vectors. A query probes the `nprobe` nearest lists and computes exact distances inside them. Requires `ivfflat_train()` before inserts.

Defaults (NULL config): `nlist` 0 (4 * sqrt(training rows), between 64 and 1024), `nprobe` 0, `train_iters` 15, `use_cosine` 0.

All IVF variants share one k-means and inverted-list implementation (`index/ivf_base.h`). `nprobe = 0`
means sqrt(nlist) / 2 and at least 4 for every variant, clamped to `nlist`. A `GV_DISTANCE_COSINE` query ranks
centroids by angle, so it finds the right lists even when centroids were trained on unnormalized
data.

---

### PQ (Product Quantization, no IVF)

**File**: `include/index/pq.h`, `src/index/pq.c`

Splits each vector into `m` sub-vectors and encodes each against a trained codebook of 2^`nbits` centroids. Search builds an ADC lookup table for the query, scans every code to pick the best `20 * k` candidates, then reranks them with exact distance on the stored raw vectors. `pq_search_exact()` skips ADC and scans raw vectors. `use_opq` learns an OPQ rotation before quantization. Requires `pq_train()`.

Defaults (NULL config): `m` 8, `nbits` 8, `train_iters` 15, `use_opq` 0.

---

### LSH (Locality-Sensitive Hashing)

**File**: `include/index/lsh.h`, `src/index/lsh.c`

E2LSH with random Gaussian projections: each table hashes a vector by concatenating `num_hash_bits` values of `floor((a.v + b) / w)`, where `w = bucket_width * sqrt(dim)`. A query collects the union of its buckets across `num_tables` tables and ranks those candidates by exact distance, so vectors that share no bucket with the query are never returned.

Defaults: `num_tables` 8, `num_hash_bits` 4, `bucket_width` 4.0, `seed` 42.

---

### IVF-SQ8

**File**: `include/index/ivfsq8.h`, `src/index/ivfsq8.c`

IVF partitioning (as IVF-Flat) where the probed lists are scanned with 8-bit scalar-quantized codes, computing an asymmetric distance from the float query straight off each code. `per_dimension` selects per-dimension or global min/max. Each entry also keeps its raw float vector, which is used to rerank the best `default_rerank` candidates with exact distance. Requires `ivfsq8_train()`.

Defaults (NULL config): `nlist` 0, `nprobe` 0, `train_iters` 15, `per_dimension` 0, `default_rerank` 200.

---

### IVF-TurboQuant

**File**: `include/index/ivfturboquant.h`, `src/index/ivfturboquant.c`, `include/storage/turboquant.h`

IVF partitioning with vectors encoded by TurboQuant (`GV_TurboQuantConfig`): a random rotation, PolarQuant scalar codes, and optionally a QJL sketch of the residual (`use_qjl`). Probed lists are scanned with the TurboQuant codes; the raw float vector kept with each entry is used to rerank the best `default_rerank` candidates. Requires `ivfturboquant_train()`.

Defaults (NULL config): `nlist` 0, `nprobe` 0, `train_iters` 15, `default_rerank` 200, `turbo.bits` 8, `turbo.projections` dim/4, `turbo.use_qjl` 1, `turbo.rotation` `GV_TURBOQUANT_ROTATION_AUTO`, `turbo.seed` 42.

---

### RaBitQ

**File**: `include/index/rabitq.h`, `src/index/rabitq.c`

IVF-RaBitQ: k-means coarse lists plus 1-bit RaBitQ codes of each row's residual. A row stores the sign bits of `R((o - c) / ||o - c||)` for its list centroid `c` and a random orthogonal rotation `R` (sign flips and Walsh-Hadamard rounds), plus the residual norm, the vector norm and the code's projection. Search probes the lists nearest the query, scans their packed codes for an unbiased distance estimate with an error bound, and reranks with exact distance on the raw vectors kept in SoA storage until no remaining bound can beat the k-th result. A positive `rerank_factor` caps that at `rerank_factor * k` rows. Centroids are trained once the index holds enough rows (a single zero centroid is used before that) and retrained as it grows.

Defaults: `seed` 42, `rerank_factor` 0 (as many as the bound asks for), `nlist` 0 (sqrt(n)), `nprobe` 0 (max(8, nlist / 8)). Saved indexes are format 3; formats 1 and 2 still load and are re-encoded.

---

### Sparse Index

**File**: `include/index/sparse_index.h`, `src/index/sparse_index.c`

Inverted index for sparse vectors (BM25, TF-IDF, high-dimensional feature vectors).

#### Sparse Vector Representation

```c
typedef struct {
    size_t dimension;           // Total dimensions
    size_t nnz;                 // Non-zero count
    GV_SparseEntry *entries;    // Index-value pairs
    GV_Metadata *metadata;      // Optional metadata
} GV_SparseVector;

typedef struct {
    uint32_t index;             // Dimension index
    float value;                // Value at dimension
} GV_SparseEntry;
```

#### Example: BM25 Vectors

```c
// Document: "the quick brown fox"
// Vocabulary: {"the": 0, "quick": 1, "brown": 2, "fox": 3, ...}
GV_SparseEntry entries[] = {
    {0, 0.1},   // "the" (low IDF)
    {1, 0.8},   // "quick"
    {2, 0.7},   // "brown"
    {3, 0.9}    // "fox"
};
GV_SparseVector doc = {
    .dimension = 50000,  // Vocabulary size
    .nnz = 4,
    .entries = entries
};
```

#### When to Use

- **Best for**: Text search (BM25), feature vectors with many zero values
- **Memory**: Proportional to non-zero entries
- **Latency**: Fast for sparse queries

`GV_DISTANCE_DOT_PRODUCT` search returns the negated BM25 score by default; `sparse_index_set_bm25(index, 0)`
switches to the negated raw dot product. Each result's `sparse_vector` is an owned deep copy that the
caller frees with `sparse_vector_destroy`.

---

## Distance Metrics

**File**: `include/search/distance.h`, `src/search/distance.c`

### Supported Metrics

| Metric | Formula | Range | Best For |
|--------|---------|-------|----------|
| **Euclidean** | `√Σ(aᵢ - bᵢ)²` | [0, ∞) | General purpose, images |
| **Cosine** | `1 - (a·b)/(‖a‖‖b‖)` | [0, 2] | Text embeddings, normalized vectors |
| **Dot Product** | `-a·b` | (-∞, ∞) | When magnitude matters |
| **Manhattan** | `Σ|aᵢ - bᵢ|` | [0, ∞) | Sparse data, grid-based |
| **Hamming** | count of `(aᵢ > 0) ≠ (bᵢ > 0)` | [0, d] | Binary / sign-quantized vectors |
| **Jaccard** | `1 - a·b / (‖a‖² + ‖b‖² - a·b)` | [0, 1] | Sets, binary fingerprints (exact Jaccard for {0,1} vectors) |

`distance()` and the per-metric functions return `NAN` on error (NULL, empty or mismatched vectors, or
an unknown metric). Dot-product distances are legitimately negative, so test errors with `isnan()`,
not `< 0`. Raw-array helpers: `gv_l2sq_raw` (squared L2, no sqrt), `gv_l2sq_rows` (squared L2 from one
query to `n` contiguous rows) and `gv_distance_cosine_unit` (cosine distance for unit-length vectors).

### SIMD Optimization

GigaVector detects CPU features at runtime (`include/core/config.h`) and dispatches to the widest available kernel:

```c
if (cpu_has_feature(GV_CPU_FEATURE_AVX512F)) {
    // AVX-512 kernel (16 floats at once)
} else if (cpu_has_feature(GV_CPU_FEATURE_AVX2) && cpu_has_feature(GV_CPU_FEATURE_FMA)) {
    // AVX2 + FMA kernel (8 floats at once)
} else if (cpu_has_feature(GV_CPU_FEATURE_SSE4_2)) {
    // SSE kernel (4 floats at once)
} else if (cpu_has_feature(GV_CPU_FEATURE_NEON)) {
    // NEON kernel (ARM)
} else {
    // Scalar fallback
}
```

Hot paths read the cached bitmask from `gv_cpu_features()` instead of calling `cpu_has_feature()` per distance. Not every metric has every kernel (Hamming, for example, has only AVX2 and scalar).

---

## Memory Layer

### Memory Layer Architecture

**File**: `include/storage/memory_layer.h`, `src/storage/memory_layer.c`

The memory layer provides semantic memory storage with retrieval, extraction, and consolidation.

The pipeline is: **Extraction** (LLM parses memories from text) &rarr; **Importance Scoring** (multi-factor ranking) &rarr; **Consolidation** (merge duplicates). Memories are stored in the vector database and linked to entities in the context graph.

### Memory Types

```c
typedef enum {
    GV_MEMORY_TYPE_FACT = 0,        // Factual information
    GV_MEMORY_TYPE_PREFERENCE = 1,   // User preferences
    GV_MEMORY_TYPE_RELATIONSHIP = 2, // Entity relationships
    GV_MEMORY_TYPE_EVENT = 3         // Events/occurrences
} GV_MemoryType;
```

### Memory Metadata

```c
typedef struct {
    char *memory_id;                // Unique identifier (mem_xxxx)
    GV_MemoryType memory_type;      // Classification
    char *source;                   // Original source (conversation_id)
    time_t timestamp;               // Creation time
    time_t last_accessed;           // For decay calculation
    uint32_t access_count;          // Retrieval frequency
    double importance_score;        // Computed importance (0.0-1.0)
    char *extraction_metadata;      // JSON with extraction details
    char **related_memory_ids;      // Related memory IDs (legacy)
    size_t related_count;           // Number of related IDs (legacy)
    GV_MemoryLink *links;           // Typed relationships
    size_t link_count;              // Number of links
    int consolidated;               // Consolidation flag
    time_t valid_from;              // Fact valid from (0 = unset)
    time_t valid_to;                // Fact valid until (0 = unset)
} GV_MemoryMetadata;
```

### Search Options (Cortex-Style Temporal Weighting)

```c
typedef struct {
    float temporal_weight;      // 0.0=semantic only, 1.0=recency only
    float importance_weight;    // Weight for importance (default: 0.4)
    int include_linked;         // Include linked memories
    float link_boost;           // Boost for linked memories (default: 0.1)
    time_t min_timestamp;       // Filter: minimum time
    time_t max_timestamp;       // Filter: maximum time
    int memory_type;            // Filter by type (-1 = all)
    const char *source;         // Filter by source (NULL = all)
    const size_t *candidate_vector_indices; // Optional vector-index allow-list (NULL = all)
    size_t candidate_count;     // Length of candidate_vector_indices (0 = all)
} GV_MemorySearchOptions;
```

**Temporal Blending Formula** (from Cortex):
```
combined_score = semantic * (1 - temporal_weight) + recency * temporal_weight
recency = e^(-days_ago / 7.0)  // ~5-day half-life
```

---

### Memory Links and Relationships

Build a knowledge graph connecting related memories.

#### Link Types

```c
typedef enum {
    GV_LINK_SIMILAR = 0,        // Semantically similar
    GV_LINK_SUPPORTS = 1,       // Supports/reinforces target
    GV_LINK_CONTRADICTS = 2,    // Contradicts target (symmetric)
    GV_LINK_EXTENDS = 3,        // Elaborates/extends target
    GV_LINK_CAUSAL = 4,         // Caused by target
    GV_LINK_EXAMPLE = 5,        // Example of target
    GV_LINK_PREREQUISITE = 6,   // Target depends on this
    GV_LINK_TEMPORAL = 7,       // Before/after relationship
    GV_LINK_CAUSES = 8,         // Causes target (inverse of CAUSAL)
    GV_LINK_DEPENDENT = 9       // Depends on target (inverse of PREREQUISITE)
} GV_MemoryLinkType;
```

#### Link Structure

```c
typedef struct {
    char *target_memory_id;      // ID of linked memory
    GV_MemoryLinkType link_type; // Relationship type
    float strength;              // Link strength (0.0-1.0)
    time_t created_at;           // When link was created
    char *reason;                // Why link was created
} GV_MemoryLink;
```

#### Bidirectional Links

When creating a link A->B with `memory_link_create()`, a reciprocal link B->A is automatically created with:
- Reciprocal link type from `memory_link_reciprocal()`: CAUSAL <-> CAUSES, PREREQUISITE <-> DEPENDENT, all other types map to themselves
- Reduced strength (0.9x of original)

---

### Memory Extraction

**File**: `include/storage/memory_extraction.h`, `src/storage/memory_extraction.c`

Extract factual memories from conversations and text.

#### Extraction Methods

1. **LLM-Based Extraction** (recommended):
   ```c
   // Uses the LLM to extract key facts; falls back to heuristics when llm is NULL
   memory_extract_candidates_from_conversation_llm(
       llm, conversation, conversation_id,
       0 /* is_agent_memory */, NULL /* custom_prompt */,
       candidates, max_candidates, &actual_count
   );
   ```

2. **Heuristic-Based Extraction** (fallback):
   ```c
   // Uses importance scoring and sentence analysis
   memory_extract_candidates_from_conversation(
       conversation, conversation_id, threshold,
       candidates, max_candidates, &actual_count
   );
   memory_extract_candidates_from_text(
       text, source, threshold, candidates, max_candidates, &actual_count
   );
   ```

Release candidates with `memory_candidates_free(candidates, actual_count)`.

#### Memory Candidate

```c
typedef struct {
    char *content;              // Extracted fact
    double importance_score;    // Importance (0.0-1.0)
    GV_MemoryType memory_type;  // Detected type
    char *extraction_context;   // Source identifier
} GV_MemoryCandidate;
```

---

### Memory Consolidation

**File**: `include/storage/memory_consolidation.h`, `src/storage/memory_consolidation.c`

Merge similar memories to reduce duplication.

#### Consolidation Strategies

```c
typedef enum {
    GV_CONSOLIDATION_MERGE = 0,    // Combine into one memory
    GV_CONSOLIDATION_UPDATE = 1,   // Update existing with new info
    GV_CONSOLIDATION_LINK = 2,     // Create relationship link
    GV_CONSOLIDATION_ARCHIVE = 3   // Mark redundant, keep history
} GV_ConsolidationStrategy;
```

#### Workflow

```c
// 1. Find similar memories above threshold
GV_MemoryPair pairs[100];
size_t pair_count = 0;
if (memory_find_similar(layer, 0.85, pairs, 100, &pair_count) == 0) {
    // 2. Consolidate each pair; returns the resulting memory ID (caller frees)
    for (size_t i = 0; i < pair_count; i++) {
        char *id = memory_consolidate_pair(layer, pairs[i].memory_id_1,
                                           pairs[i].memory_id_2, GV_CONSOLIDATION_MERGE);
        gv_free(id);
    }
    memory_pairs_free(pairs, pair_count);
}
```

`memory_consolidate(layer, threshold, strategy)` runs both steps over the whole layer.

---

## Importance Scoring System

**File**: `include/search/importance.h`, `src/search/importance.c`

Multi-factor importance scoring based on cognitive science and ML ranking research.

### Design Philosophy

**NO hardcoded keyword lists**. All scoring uses statistical and structural analysis:
- Language-agnostic (works for any language)
- Based on SOTA research on memory scoring and retrieval
- Combines multiple signals for scoring

### Scoring Components

The final score is a weighted sum of five signals:

- **Content (30%)**: informativeness, specificity, entity density
- **Temporal (25%)**: Ebbinghaus forgetting curve decay
- **Access (20%)**: SM-2 style retrieval pattern analysis
- **Salience (15%)**: emphasis and personal-relevance markers
- **Structural (10%)**: graph link density and relationship count

### Component Weights

```c
typedef struct {
    double content_weight;      // Content features (default: 0.30)
    double temporal_weight;     // Recency/decay (default: 0.25)
    double access_weight;       // Retrieval patterns (default: 0.20)
    double salience_weight;     // Emotional relevance (default: 0.15)
    double structural_weight;   // Relationships (default: 0.10)
} GV_ImportanceWeights;
```

### Temporal Decay (Ebbinghaus Forgetting Curve)

Based on memory retention research:

```
R = e^(-t/S)

Where:
- R = retention (0.0-1.0)
- t = time since creation
- S = stability = half_life / ln(2)
```

```c
typedef struct {
    double half_life_hours;         // Time to 50% (default: 168 = 1 week)
    double min_decay_factor;        // Minimum floor (default: 0.1)
    double recency_boost_hours;     // Recent window (default: 24)
    double recency_boost_factor;    // Boost multiplier (default: 1.5)
} GV_TemporalDecayConfig;
```

### Content Analysis (Language-Agnostic)

| Feature | Method | What It Measures |
|---------|--------|------------------|
| **Informativeness** | Type-Token Ratio | Lexical diversity |
| **Specificity** | Number density, capitals, patterns | Concrete vs vague |
| **Salience** | Punctuation (!?), ALL CAPS | Emphasis/emotion |
| **Entity Density** | Capitalized + number sequences | Named entities |

#### Specificity Detection

Instead of keyword matching, uses structural signals:
- **Number density**: "Meeting at 3:45 PM on Jan 15" -> high specificity
- **Capitalized words**: "John works at Google" -> proper nouns
- **Structural patterns**: URLs, emails, dates, times
- **Word length variance**: Technical terms tend to be longer
- **Short word ratio**: Vague text has many short words (it, that, this)

#### Salience Detection

Uses emphasis markers, not keyword lists:
- **Exclamation/question marks**: "This is important!" -> higher salience
- **ALL CAPS words**: "URGENT: Please respond" -> emphasis
- **Possessive patterns**: "my preference", "John's idea" -> personal relevance
- **Sentence length variance**: Varied structure indicates importance

### Access Pattern Scoring (Spaced Repetition)

Inspired by SM-2 algorithm:

```c
typedef struct {
    double retrieval_boost_base;    // Boost per retrieval (default: 0.05)
    double retrieval_boost_decay;   // Decay for old retrievals (default: 0.95)
    double optimal_interval_hours;  // Ideal retrieval gap (default: 48)
    double interval_tolerance;      // Tolerance range (default: 0.5)
    size_t max_tracked_accesses;    // Max events to track (default: 100)
} GV_AccessPatternConfig;
```

### Result Structure

```c
typedef struct {
    double final_score;         // Combined score (0.0-1.0)

    // Component scores
    double content_score;
    double temporal_score;
    double access_score;
    double salience_score;
    double structural_score;

    // Sub-components
    double informativeness;
    double specificity;
    double entity_density;
    double decay_factor;
    double retrieval_boost;
    double recency_bonus;

    double confidence;          // Score confidence
    int factors_used;           // Bitmask of factors
} GV_ImportanceResult;
```

### Usage

```c
// Quick content-only scoring
double score = importance_score_content(text, strlen(text));

// Full importance calculation
GV_ImportanceContext ctx = {
    .content = text,
    .content_length = strlen(text),
    .creation_time = memory_timestamp,
    .current_time = time(NULL),
    .semantic_similarity = query_similarity,
    .relationship_count = num_links
};

GV_ImportanceConfig config = importance_config_default();
GV_ImportanceResult result;
importance_calculate(&config, &ctx, &result);

printf("Final score: %.2f (confidence: %.2f)\n",
       result.final_score, result.confidence);
```

---

## LLM Integration

**File**: `include/multimodal/llm.h`, `src/multimodal/llm.c`

### Supported Providers

```c
typedef enum {
    GV_LLM_PROVIDER_OPENAI = 0,     // GPT models
    GV_LLM_PROVIDER_ANTHROPIC = 1,  // Claude
    GV_LLM_PROVIDER_GOOGLE = 2,     // Gemini
    GV_LLM_PROVIDER_CUSTOM = 3      // OpenAI-compatible API (also used for Azure OpenAI)
} GV_LLMProvider;
```

### Configuration

```c
typedef struct {
    GV_LLMProvider provider;
    char *api_key;              // API key
    char *model;                // Model name (e.g., "gpt-4")
    char *base_url;             // Custom endpoint
    double temperature;         // Generation temperature
    int max_tokens;             // Max response tokens
    int timeout_seconds;        // Request timeout
    char *custom_prompt;        // Custom extraction prompt
} GV_LLMConfig;
```

### Usage

```c
// Create LLM instance
GV_LLMConfig config = {
    .provider = GV_LLM_PROVIDER_OPENAI,
    .api_key = getenv("OPENAI_API_KEY"),
    .model = "gpt-4",
    .temperature = 0.7,
    .max_tokens = 1000,
    .timeout_seconds = 30
};
GV_LLM *llm = llm_create(&config);

// Generate response
GV_LLMMessage messages[] = {
    {"system", "Extract key facts from the conversation."},
    {"user", conversation_text}
};
GV_LLMResponse response;
int result = llm_generate_response(llm, messages, 2, NULL, &response);

if (result == 0) {
    printf("Response: %s\n", response.content);
    llm_response_free(&response);
}

llm_destroy(llm);
```

---

## Embedding System

**File**: `include/multimodal/embedding.h`, `src/multimodal/embedding.c`

### Supported Providers

```c
typedef enum {
    GV_EMBEDDING_PROVIDER_OPENAI = 0,
    GV_EMBEDDING_PROVIDER_HUGGINGFACE = 1,
    GV_EMBEDDING_PROVIDER_CUSTOM = 2,
    GV_EMBEDDING_PROVIDER_GOOGLE = 4,
    GV_EMBEDDING_PROVIDER_NONE = 3
} GV_EmbeddingProvider;
```

### Configuration

```c
typedef struct {
    GV_EmbeddingProvider provider;
    char *api_key;
    char *model;                    // e.g., "text-embedding-3-small"
    char *base_url;                 // For custom providers
    size_t embedding_dimension;     // Expected output dimension (0 = auto-detect)
    size_t batch_size;              // Max texts per provider request (default: 100)
    int enable_cache;               // Enable caching
    size_t cache_size;              // Max cached entries (0 = unlimited)
    int timeout_seconds;
    char *huggingface_model_path;   // Local model path
} GV_EmbeddingConfig;
```

### Caching

```c
// Create cache
GV_EmbeddingCache *cache = embedding_cache_create(10000);

// Check cache: returns 1 on hit, 0 on miss, negative on error
size_t dim = 0;
const float *cached = NULL;  // owned by the cache, valid until the next put/clear
if (embedding_cache_get(cache, "some text", &dim, &cached) == 1) {
    // Use cached embedding
} else {
    // Generate and cache (the cache stores its own copy)
    float *embedding = NULL;
    if (embedding_generate(service /* GV_EmbeddingService* */, "some text", &dim, &embedding) == 0) {
        embedding_cache_put(cache, "some text", dim, embedding);
        gv_free(embedding);
    }
}

// Get stats
size_t entries = 0;
uint64_t hits = 0, misses = 0;
embedding_cache_stats(cache, &entries, &hits, &misses);
if (hits + misses > 0)
    printf("Hit rate: %.2f%%\n", 100.0 * hits / (hits + misses));

embedding_cache_destroy(cache);
```

`embedding_cache_get_copy()` returns a caller-owned copy instead. When `enable_cache` is set, `GV_EmbeddingService` manages its own cache; `embedding_service_get_stats()` reports its hits and misses in `GV_EmbeddingStats`.

---

## Context Graph

**File**: `include/features/context_graph.h`, `src/features/context_graph.c`

Build knowledge graphs of entities and their relationships.

### Entity Types

```c
typedef enum {
    GV_ENTITY_TYPE_PERSON = 0,
    GV_ENTITY_TYPE_ORGANIZATION = 1,
    GV_ENTITY_TYPE_LOCATION = 2,
    GV_ENTITY_TYPE_EVENT = 3,
    GV_ENTITY_TYPE_OBJECT = 4,
    GV_ENTITY_TYPE_CONCEPT = 5,
    GV_ENTITY_TYPE_USER = 6         // Self-reference
} GV_EntityType;
```

### Entity Structure

```c
typedef struct {
    char *entity_id;
    char *name;
    GV_EntityType entity_type;
    float *embedding;               // Entity embedding
    size_t embedding_dim;
    time_t created;
    time_t updated;
    uint64_t mentions;              // Reference count
    char *user_id;                  // User scope
    char *agent_id;                 // Agent scope (optional)
    char *run_id;                   // Run scope (optional)
} GV_GraphEntity;
```

### Relationship Structure

```c
typedef struct {
    char *relationship_id;
    char *source_entity_id;
    char *destination_entity_id;
    char *relationship_type;        // e.g., "knows", "works_at"
    time_t created;
    time_t updated;
    uint64_t mentions;
} GV_GraphRelationship;
```

### Usage

```c
// Create context graph
GV_ContextGraphConfig config = {
    .llm = llm,
    .embedding_service = embedding_service,
    .similarity_threshold = 0.85,
    .enable_entity_extraction = 1,
    .enable_relationship_extraction = 1,
    .max_traversal_depth = 3,
    .max_results = 100
};
GV_ContextGraph *graph = context_graph_create(&config);

// Extract entities from text (arrays are allocated by the call)
GV_GraphEntity *entities = NULL;
GV_GraphRelationship *rels = NULL;
size_t entity_count = 0, rel_count = 0;
if (context_graph_extract(graph, "John works at Google in San Francisco",
                          "user_1", NULL /* agent_id */, NULL /* run_id */,
                          &entities, &entity_count, &rels, &rel_count) == 0) {
    context_graph_add_entities(graph, entities, entity_count);
    context_graph_add_relationships(graph, rels, rel_count);
    for (size_t i = 0; i < entity_count; i++) graph_entity_free(&entities[i]);
    for (size_t i = 0; i < rel_count; i++) graph_relationship_free(&rels[i]);
    gv_free(entities);
    gv_free(rels);
}

// Query related entities (up to depth 2); returns count or -1
GV_GraphQueryResult related[10];
int count = context_graph_get_related(graph, "entity_john", 2, related, 10);
for (int i = 0; i < count; i++) graph_query_result_free(&related[i]);

context_graph_destroy(graph);
```

Start from `context_graph_config_default()` to pick up defaults for fields not set here.

---

## Graph Database Layer

GigaVector includes a full property-graph database and a knowledge graph layer that integrates vector embeddings with graph structure.

### Property Graph Model

The graph database (`graph_db.h`) implements a directed property graph:

- **Nodes** have one or more labels (e.g. "Person"; the first is the primary label), key-value properties, and adjacency lists (in/out edges)
- **Edges** are directed and weighted, with labels (e.g. "KNOWS") and key-value properties
- **Schema**: `graph_set_schema` attaches constraints enforced on mutation; `graph_validate_node` checks a node in full
- **Storage** uses hash tables (djb2 on uint64_t) with chaining for O(1) average lookup
- **Adjacency lists** are dynamic arrays with doubling growth strategy

```
Node (hash table)          Edge (hash table)
┌──────────────┐          ┌──────────────────────┐
│ node_id      │          │ edge_id              │
│ label        │          │ source_id -> target_id│
│ properties   │          │ label, weight        │
│ out_edges[]  │──────────│ properties           │
│ in_edges[]   │          └──────────────────────┘
└──────────────┘
```

### Graph Algorithms

| Algorithm | Complexity | Description |
|-----------|-----------|-------------|
| **BFS** | O(V + E) | Level-order traversal with depth limit |
| **DFS** | O(V + E) | Depth-first traversal with depth limit |
| **Dijkstra** | O((V + E) log V) | Weighted shortest path via min-heap |
| **All Paths** | O(V!) worst case | DFS backtracking with cycle detection |
| **PageRank** | O(k(V + E)) | Iterative power method with dangling node handling |
| **Connected Components** | O(V + E) | BFS-based, treats edges as undirected |
| **Clustering Coefficient** | O(k^2) | Local coefficient per node, undirected |

### Knowledge Graph Architecture

The knowledge graph (`knowledge_graph.h`) adds semantic capabilities on top of graph structure:

The KG is a layer over the property graph: every entity is a `GV_GraphDB` node and every relation an edge, so both share one store, one rwlock and one WAL. On top of that it keeps hash indexes by entity name, predicate and chunk id (`knowledge_graph_internal.h`), a property index, and entity embeddings for cosine search. Embeddings can also be mirrored into a vector database under the `kgent:` key prefix.

**Key capabilities:**
- **SPO Triple Store**: subject/predicate/object indexes for fast pattern matching with wildcard support
- **Semantic Search**: cosine similarity over entity embeddings for finding similar entities
- **Entity Resolution**: deduplicate entities using name matching + embedding similarity
- **Link Prediction**: predict missing relations via embedding similarity + shared-neighbor patterns
- **Hybrid Search**: combine embedding similarity with type and predicate filters
- **Subgraph Extraction**: BFS-based k-hop neighborhood with entity and relation ID collection

### Persistence Formats

Both layers use binary persistence:

| Format | Magic | Contents |
|--------|-------|----------|
| Graph DB | `GVGR` | Version (3), counts, ID counters, serialized nodes (label list + typed properties), serialized edges (endpoints + label list + weight + typed properties), optional extension sections. Versions 1 and 2 still load |
| Knowledge Graph | `GVGR` + KG extension | A graph snapshot carrying a tagged KG extension block (embeddings, KG config). Legacy `GVKG` v1 snapshots and their WAL load through a one-time migration |

Snapshots are written atomically. The graph WAL frames each record with a CRC-32 and writes a
multi-record mutation as one transaction frame that replays atomically; older unchecksummed frames
still replay.

Thread safety is provided via `pthread_rwlock_t`: concurrent reads, exclusive writes.

---

## Core Data Structures

See [API Reference](api_reference.md) for complete type definitions.

---

## Storage and Persistence

### Structure-of-Arrays (SoA) Storage

**File**: `include/storage/soa_storage.h`

Optimized for cache efficiency:

```
Traditional (AoS):        SoA Storage:
┌─────────────────┐      ┌───────────────────────────┐
│ Vec1: [data][meta]│    │ Data:  [v1 v2 v3 v4 ...]  │
│ Vec2: [data][meta]│    │ Meta:  [m1 m2 m3 m4 ...]  │
│ Vec3: [data][meta]│    │ Flags: [f1 f2 f3 f4 ...]  │
└─────────────────┘      └───────────────────────────┘
```

Benefits:
- Better cache locality during search
- Efficient SIMD operations
- Reduced memory fragmentation

### Write-Ahead Log (WAL)

**File**: `include/storage/wal.h`, `src/storage/wal.c`

Durability through transaction logging:

```c
GV_WAL *wal = wal_open(path, dimension, index_type);

// Operations logged
wal_append_insert(wal, data, dimension, key, value);   // single metadata pair (NULLs allowed)
wal_append_insert_rich(wal, data, dimension, keys, values, count);
wal_append_delete(wal, vector_index);
wal_append_update(wal, vector_index, new_data, dimension, keys, values, count);

// Recovery: on_insert(ctx, data, dimension, key, value) is called per insert record
wal_replay(path, dimension, on_insert, ctx, index_type);
// wal_replay_rich() also delivers delete, update and IVFDisk append records

// Maintenance
wal_truncate(wal);  // After checkpoint
wal_close(wal);
```

The current WAL format is v8. The header records the checkpoint generation the log was last truncated
for (`wal_open_gen`, `wal_truncate_gen`, `wal_generation`), so replay can tell whether a snapshot
already contains the log's records. Older WALs still replay; for v4 and earlier the generation comes
from the legacy `<wal>.ckptgen` sidecar (`wal_read_ckpt_gen`).

v6 makes durable writes cheaper. The log is zero-filled ahead of the records in 4 MB steps, and records
overwrite that space in place. The file size and block map no longer change on each write, so a sync
is an `fdatasync` without a filesystem journal commit: about 3 ms instead of 9 ms per durable write on
ext4 with NVMe. Because a power loss can now leave a torn record followed by zeros or by later
unacknowledged records, the header also carries a durable mark: the end of the records known to be on
disk, stored one sync behind. On recovery, a bad record before the mark is corruption and the log is
refused. A bad record after it is an unacknowledged tail, and it is cut along with everything after
it. A v5 log keeps using plain appends until its next checkpoint starts a v8 one.

**Snapshots run beside reads and writes.** `db_save` on the database's own file fixes one moment under a short read
lock: it notes the tombstones, the ids and the graph size, starts recording the old value of every row that changes,
and seals the log. Sealing renames `<wal>` to `<wal>.g<generation>` and continues in an empty log of the next
generation. The file is then written with the lock taken only for about a megabyte of rows at a time, synced, and
renamed over the old snapshot; only then are the sealed logs removed. A crash before the rename leaves the old
snapshot, the sealed logs and the live log, which recovery replays in order. A crash after it leaves the new snapshot
and the live log. The v8 header names the length of the log it continues, so recovery refuses a chain with a missing
or damaged link once later writes were acknowledged. The first sync of the new log also syncs the sealed one and the
directory before it acknowledges anything. This holds for HNSW and IVFDisk; other index types still exclude writers
while they serialize, but not during the checksum, sync and rename. Extra memory: the old vector and metadata of each
row changed meanwhile, a second metadata index, and about 40 bytes per string id.

**Compactions run beside reads and writes too.** The rows that stay are copied a megabyte per hold of the read lock,
and the new index is built from the copy without any lock on half the CPUs. Rows written meanwhile are applied in
rounds until few are left; those, the renumbering of the string ids and the swap happen under one short write lock. The
renumbering goes to the log as one `COMPACT` record, so recovery and followers repeat it, and an ordinary snapshot
follows. Extra memory while it runs: one more copy of the rows that stay with their index and metadata, plus the rows
written meanwhile. For 200k rows of 768 floats that is about 0.8 GB.

Log entries are numbered over the whole life of a log (`wal_positions`, `wal_read_position`), so a replication follower
asks for the same entry before and after a checkpoint. A leader keeps the last sealed log for followers that are
slightly behind. A follower that needs an older entry applies nothing more, and `replication_needs_reseed` reports it;
it continues from a copy of the leader after `replication_follower_set_position`.

Writers that sync at the same moment share one `fdatasync`: one leads, and the others wait for it to
cover their records. `wal_set_sync_period_ms` (`db_set_wal_sync_period_ms` on a database) moves the
sync to a background timer for callers that accept losing the last few milliseconds of acknowledged
writes on power loss. A process crash loses nothing either way.

Snapshots of HNSW and IVFDisk databases are format v9: a page file (`include/storage/page_file.h`) with a CRC-32 per
4 KiB page that is mapped at open. Links, deletes, the metadata index and the id map are verified before
`db_open` returns. Vectors, codes and row metadata of a snapshot over 32 MiB are verified on first use, or by
a background thread, whichever comes first. The first damaged page makes every later read and save on that
handle fail, so no answer comes from a damaged page; `db_verify_snapshot` checks everything on demand. BM25
v3 and graph `GVGR` v5 files use the same container; a graph is verified completely at open. Other index
types write v8, which carries the deletes staged by open transactions. Older files still load. A path can be open by only one handle: `db_open` takes an OFD lock on `<path>.lock` and
checks an in-process registry, so a second open of the same path, from this process or another, fails.

### Quantization

#### Binary Quantization (32x compression)

**File**: `include/specialized/binary_quant.h`

```c
// 1 bit per dimension
GV_BinaryVector *a = binary_quantize(vector_a, dimension);
GV_BinaryVector *b = binary_quantize(vector_b, dimension);
size_t hamming = binary_hamming_distance(a, b);
binary_vector_destroy(a);
binary_vector_destroy(b);
```

#### Scalar Quantization (2-8x compression)

**File**: `include/storage/scalar_quant.h`

```c
// Quantize to 8 bits per dimension (4, 8 or 16 supported) with global min/max
GV_ScalarQuantConfig cfg = { .bits = 8, .per_dimension = 0 };
GV_ScalarQuantVector *sqv = scalar_quantize(vector, dimension, &cfg);

float restored[dimension];
scalar_dequantize(sqv, restored);
scalar_quant_vector_destroy(sqv);
```

---

## Configuration and Optimization

### Index Selection Heuristic

```c
GV_IndexType type = index_suggest(dimension, expected_count);

// Logic (first match wins):
// - Tiny (<=500): FLAT
// - Small (<=20k) + low dim (<=64): KD-Tree
// - Very large (>=500k) + high dim (>=128): IVF-PQ
// - Otherwise: HNSW
```

---

## Integration Patterns

### Complete Memory System Workflow

```c
// 1. Initialize components
GV_Database *db = db_open("memories.db", 1536, GV_INDEX_TYPE_HNSW);

GV_EmbeddingConfig embed_config = embedding_config_default();
embed_config.provider = GV_EMBEDDING_PROVIDER_OPENAI;
embed_config.api_key = getenv("OPENAI_API_KEY");
embed_config.model = "text-embedding-3-small";
embed_config.embedding_dimension = 1536;
GV_EmbeddingService *embeddings = embedding_service_create(&embed_config);

GV_LLMConfig llm_config = {
    .provider = GV_LLM_PROVIDER_OPENAI,
    .api_key = getenv("OPENAI_API_KEY"),
    .model = "gpt-4"
};
GV_LLM *llm = llm_create(&llm_config);

GV_MemoryLayerConfig mem_config = memory_layer_config_default();
mem_config.use_llm_extraction = 1;
mem_config.llm_config = &llm_config;   // the layer creates its own GV_LLM from this config
mem_config.enable_temporal_weighting = 1;

GV_MemoryLayer *memory = memory_layer_create(db, &mem_config);

// 2. Store memories from conversation
const char *conversation = "User: My name is John and I work at Google.\n"
                           "Assistant: Nice to meet you, John!";

GV_MemoryCandidate candidates[10];
size_t count = 0;
memory_extract_candidates_from_conversation_llm(
    llm, conversation, "conv_123",
    0 /* is_agent_memory */, NULL /* custom_prompt */,
    candidates, 10, &count
);

for (size_t i = 0; i < count; i++) {
    float *embedding = NULL;
    size_t dim = 0;
    if (embedding_generate(embeddings, candidates[i].content, &dim, &embedding) != 0) continue;
    char *memory_id = memory_add(memory, candidates[i].content, embedding, NULL, NULL);
    gv_free(memory_id);
    gv_free(embedding);
}
memory_candidates_free(candidates, count);

// 3. Retrieve memories
float *query_embedding = NULL;
size_t query_dim = 0;
embedding_generate(embeddings, "Where does John work?", &query_dim, &query_embedding);

GV_MemorySearchOptions options = memory_search_options_default();
options.temporal_weight = 0.3f;  // Favor recent memories
options.importance_weight = 0.4f;

GV_MemoryResult results[5];
int result_count = memory_search_advanced(
    memory, query_embedding, 5, results,
    GV_DISTANCE_COSINE, &options
);

for (int i = 0; i < result_count; i++) {
    printf("Memory: %s (score: %.2f)\n",
           results[i].content, results[i].relevance_score);
    memory_result_free(&results[i]);
}
gv_free(query_embedding);

// 4. Consolidate similar memories
GV_MemoryPair pairs[10];
size_t pair_count = 0;
if (memory_find_similar(memory, 0.9, pairs, 10, &pair_count) == 0) {
    for (size_t i = 0; i < pair_count; i++) {
        gv_free(memory_consolidate_pair(memory, pairs[i].memory_id_1,
                                        pairs[i].memory_id_2, GV_CONSOLIDATION_MERGE));
    }
    memory_pairs_free(pairs, pair_count);
}

// 5. Cleanup
memory_layer_destroy(memory);
llm_destroy(llm);
embedding_service_destroy(embeddings);
db_close(db);
```

---

## HTTP REST Server

### Endpoints

Routes are dispatched in `src/api/rest_handlers.c`. Main endpoints:

- `GET /health`, `/health/details`, `/livez`, `/readyz` - Health and probes
- `GET /stats`, `/metrics` - Database statistics, Prometheus metrics
- `POST /vectors` - Add vector
- `GET/PUT/DELETE /vectors/{index}` - Read, update, delete one vector
- `POST /search`, `/search/range`, `/search/batch` - k-NN, range and batch search
- `POST /txn/begin`, `/txn/commit`, `/txn/rollback`, `/txn/vectors`, `/txn/delete`, `/txn/search` - Transactions
- `POST /compact`, `/save`, `/ivfdisk/train` - Maintenance
- `GET /graph/stats`, `/kg/expand` and `POST /graph/wal/*`, `/kg/wal/*` - Graph and knowledge-graph endpoints
- `GET /jobs/{id}` - Background job status

---

## Hybrid Search

**Files**: `multimodal/tokenizer.{h,c}`, `multimodal/bm25.{h,c}`, `search/hybrid_search.{h,c}`

Combines BM25 text ranking with vector similarity for improved relevance. A query is tokenized for BM25 scoring and embedded for vector search in parallel; the two result lists are merged via Reciprocal Rank Fusion (RRF).

---

## Larger-than-RAM and Dual-Mode Policy

GigaVector distinguishes **fast in-memory** indexes from **large on-disk** indexes when the working set exceeds available RAM.

| Concern | In-memory (HNSW, IVF-*) | On-disk (DiskANN, IVFDisk) |
|---------|-------------------------|----------------------------|
| Primary structure | Graph / inverted lists in RAM | Centroid head in RAM + vectors on disk |
| Durability | WAL + optional snapshot | WAL + segment catalog + head checkpoint |
| Visibility | Insert -> index + WAL fsync -> searchable | Same invariant; posting append is append-only |
| Selection API | `index_suggest()` | `index_suggest_with_budget(dim, count, ram_bytes, 0)` |

**IVFDisk** keeps centroids and vector locations in RAM and posting lists on disk. A list is a chain of coded segments (`src/storage/posting_list.c`): a hot region of ids, versions, RaBitQ factors and 1-bit codes, then a cold region of full vectors, each with its own checksums. Segments are appended to 256 MB extent files (`segments/ext_*.gvx`), and one commit is one catalog log record, whatever the number of lists it touches. Used on its own, the index syncs the extent and then the log in every commit. Catalogs and segment files of earlier versions still load; maintenance rewrites them in the coded format.

In an IVFDisk database the rows of the snapshot and the WAL are the truth, and the postings follow them. `db_ivfdisk_train` saves a snapshot, so the heads survive from then on. An update reaches the synced WAL before the postings. At open, after the WAL is replayed into the rows, `db_ivfdisk_reconcile` deletes postings whose row does not exist or is deleted, writes postings for rows that have none, and rewrites those the WAL updated. A crash between the WAL, a posting commit and a snapshot therefore leaves no lost, stale or phantom row.

Since the WAL can restore them, posting commits of a database do not sync. Their catalog records wait in memory and `posting_catalog_flush` makes them durable: extents first, then the records, then the removal of files the old catalog still named. That happens before a snapshot is published (its log goes afterwards), at the end of recovery (before a slot number can be used again), around maintenance, when a new extent starts, after 512 commits or 32 MB, and at close. After a failed extent sync the catalog takes no more writes; reopening recovers from the WAL. Posting records in the WALs of earlier versions are skipped.

**DiskANN** stores the Vamana graph and vectors on disk with a sharded LRU page cache (`src/index/diskann.c`). Search seeds its candidate list from the medoid plus up to 96 evenly strided entry nodes (`DISKANN_ENTRY_SEEDS`), since a single medoid can strand queries on clustered data.

DiskANN builds with exact distances on the in-RAM data: the graph starts from a seeded random initialization, then two Vamana passes run over a random order (alpha 1 for a sparse, navigable base graph, then the configured alpha for long-range edges). PQ navigation codes default to `dim / 2` sub-quantizers, capped at 128. Deletes are tombstones; `diskann_consolidate` repairs the graph around them FreshDiskANN-style, pruning each live node over its live neighbours plus its deleted neighbours' live neighbours, so routes through deleted nodes survive.

A checkpoint of a DiskANN database also writes `<file>.diskann.index`: the graph, its codes and a trailer with the snapshot generation, the row count, a checksum of all row vectors and one of the file. Open takes the graph only when all of them and the delete flags match the loaded rows, writes the vectors back to the vector file, and replays the WAL onto it. Otherwise, or when more than a quarter of the rows were added or rewritten since the graph was built in one go, it builds the graph from the rows and saves it.

RAM-aware selection returns `GV_INDEX_TYPE_IVFDISK` when estimated dataset size exceeds 70% of the caller's memory budget (`GV_INDEX_SUGGEST_RAM_THRESHOLD_RATIO`). It never returns `GV_INDEX_TYPE_DISKANN`; open a DiskANN database explicitly with `db_open(..., GV_INDEX_TYPE_DISKANN)`. See [performance.md](performance.md#dual-mode-index-selection-in-memory-vs-on-disk).

---

## Distributed Architecture

**Files**: `admin/shard.{h,c}`, `admin/cluster.{h,c}`, `admin/replication.{h,c}`

### Sharding

Horizontal partitioning across multiple nodes. A router assigns vectors to shards via hash or range-based routing.

Shard RPC, Raft and replication traffic is authenticated with a shared secret (`cluster_set_secret` or
`GV_CLUSTER_SECRET`; `GV_REPL_SECRET` for replication); listeners refuse to start without one unless
`allow_unauthenticated` is set. Shard RPC and graph RPC listeners bind 127.0.0.1 by default. The graph
RPC protocol (`GGR2`) carries an auth token.

### Replication

- **Sync**: Strong consistency, higher latency
- **Async**: Eventual consistency, lower latency

---

## GPU Acceleration

**Files**: `specialized/gpu.{h,c}`, `specialized/gpu_kernels.cu`

CUDA-accelerated distance computation and batch search.

### Supported Operations

| Operation | CPU | GPU Speedup |
|-----------|-----|-------------|
| Batch search (1K queries) | 100ms | ~10x faster |
| Distance matrix | 500ms | ~20x faster |
| Index build | Variable | ~5x faster |

An index built with `gpu_index_from_db` holds the database's live rows, and its results, `gpu_index_remove` and `gpu_index_update` use database vector ids. `gpu_batch_search_ex` searches a database's live rows directly. The CMake option `ENABLE_CUDA` is OFF by default.

Query batches are transferred to the GPU, distance kernels run in CUDA, and results are copied back. Supported CUDA architectures: 75 (Turing), 80/86 (Ampere), 89/90 (Ada/Hopper).

---

## Glossary

| Term | Definition |
|------|------------|
| **ANN** | Approximate Nearest Neighbor - finding similar vectors quickly |
| **HNSW** | Hierarchical Navigable Small Worlds - graph-based ANN algorithm |
| **IVF** | Inverted File - partitioning vectors into clusters |
| **PQ** | Product Quantization - compressing vectors into codes |
| **Ebbinghaus Curve** | Memory retention decay formula: R = e^(-t/S) |
| **SM-2** | Spaced repetition algorithm for optimal review intervals |
| **TTR** | Type-Token Ratio - lexical diversity measure |
| **BM25** | Best Match 25 - statistical ranking function for text |
| **SoA** | Structure-of-Arrays - cache-efficient storage layout |
| **WAL** | Write-Ahead Log - durability through transaction logging |

