# GigaVector: Graph DB + Vector DB Killer - Feature Specification

## Overview

GigaVector is a single-process multi-model C library combining dense vector ANN search,
sparse retrieval, property graph, knowledge graph, document ingestion, and memory
semantics. This specification documents the features implemented to make it a
competitive "killer" alternative to Neo4j, Qdrant, Weaviate, and Milvus.

---

## 1. Foundation Layer

### 1.1 Typed Properties (`include/core/prop_value.h`, `src/core/prop_value.c`)

**Problem:** All property values were `char *` (strings only). No type enforcement,
no index-friendly representation.

**Solution:** A tagged-union `GV_PropValue` type replacing raw `char *value` in both
the graph and knowledge graph layers.

**GV_PropType enum:**
- `GV_PROP_NULL` - null value
- `GV_PROP_STRING` - heap-allocated string
- `GV_PROP_INT64` - 64-bit integer
- `GV_PROP_FLOAT64` - 64-bit float
- `GV_PROP_BOOL` - boolean (int)
- `GV_PROP_BLOB` - arbitrary byte array with length

**Constructors:** `gv_prop_string()`, `gv_prop_int64()`, `gv_prop_float64()`,
`gv_prop_bool()`, `gv_prop_blob()`, `gv_prop_null()`

**Utility functions:**
- `gv_prop_clone()` - deep copy
- `gv_prop_free()` - free heap members
- `gv_prop_compare()` - compare two values (returns <0, 0, >0)
- `gv_prop_to_string()` - convert to string (caller frees result)
- `gv_prop_parse()` - parse string into typed value with type hint

**Backward compatibility:** All existing `graph_set_node_prop(g, id, key, value)`
string APIs still work - they convert the string to `GV_PropValue` internally.

**Modified headers:**
- `include/features/graph_db.h`: `GV_GraphProp.value` changed from `char *` to
  `GV_PropValue`. Added `GV_GraphNode.labels[]`, `label_count`, `label_cap`.
  Added `graph_node_add_label/remove_label/has_label` and typed getters/setters
  (`graph_set_node_prop_int64/float64/bool`, `graph_get_node_prop_int64/float64/bool`).
- `include/features/knowledge_graph.h`: `GV_KGProp.value` changed from `char *` to
  `GV_PropValue`. Added typed property setters/getters for entities and relations.

### 1.2 Multi-Label Nodes

**Problem:** Nodes had a single `char *label`. No multi-label support.

**Solution:** Added `char **labels; size_t label_count; size_t label_cap;` to
`GV_GraphNode` and `GV_GraphEdge`. The existing `char *label` field is kept for
backward compatibility - set to `labels[0]` when `label_count > 0`.

**New API:**
- `graph_node_add_label(g, node_id, label)` - add a label
- `graph_node_remove_label(g, node_id, label)` - remove a label
- `graph_node_has_label(node, label)` - check membership
- `graph_edge_add_label/remove_label` - edge equivalents

### 1.3 Property Value Indexes (`include/features/graph_prop_index.h`,
  `src/features/graph_prop_index.c`)

**Problem:** Property lookups were O(n) linear scans across all nodes/edges.

**Solution:** Hash-based index for exact-match and range queries on node and edge
properties.

**Index structure:** Open-addressing hash table with FNV-1a hashing of
`(key_string, serialized_GV_PropValue)` -> `(node_ids|edge_ids) array`.

**Features:**
- `graph_prop_index_add_node/remove_node` - index a node property
- `graph_prop_index_find_exact` - all nodes where `key == value` (supports all
  types: string, int64, float64, bool)
- `graph_prop_index_find_range` - all nodes where `min_val <= key <= max_val`
  (for int64 and float64; use `GV_PROP_NULL` for unbounded)
- Same API for edges (`_add_edge/_remove_edge/_find_edges_exact/_find_edges_range`)
- Persistence: `graph_prop_index_save/load` (magic "GPIX", version 1)
- Stats: `graph_prop_index_node_count/edge_count`

**Tested:** 13 tests covering create/destroy, exact match for all types, range
queries, remove+verify, edge indexing, and save/load round-trip.

### 1.4 Schema Enforcement (`include/features/graph_schema.h`,
  `src/features/graph_schema.c`)

**Problem:** No constraints on what properties nodes/edges must/should have.

**Solution:** Schema system with constraint types tracked at label level.

**GV_SchemaConstraintType enum:**
- `GV_SCHEMA_CONSTRAINT_REQUIRED` - property must exist on every node/edge
  with this label
- `GV_SCHEMA_CONSTRAINT_UNIQUE` - property values must be unique across all
  nodes/edges with this label
- `GV_SCHEMA_CONSTRAINT_TYPE` - property must be of specified `GV_PropType`
- `GV_SCHEMA_CONSTRAINT_RANGE_INT` - integer property must be within [min, max]
- `GV_SCHEMA_CONSTRAINT_RANGE_FLOAT` - float property must be within [min, max]

**API:**
- `graph_schema_create/destroy` - create/destroy schema
- `graph_schema_add_required/unique/type/range_int/range_float` - add constraints
- `graph_schema_remove_constraint` - remove a constraint
- `graph_schema_validate_node/edge` - validate a node/edge against all
  constraints for its labels; returns error message in buffer
- `graph_schema_register_unique/unregister_unique/check_unique` - uniqueness
  tracking via open-addressing hash table
- `graph_schema_get_constraints` - list constraints for a label
- Persistence: `graph_schema_save/load` (magic "GSCH")
- Stats: `graph_schema_constraint_count`

**Tested:** 14 tests covering all constraint types, validation (pass/fail),
uniqueness tracking with resize, persistence round-trip.

---

## 2. Search Pipeline Features

### 2.1 Pre-Filtered HNSW Traversal (`include/index/hnsw_filtered.h`,
  `src/index/hnsw_filtered.c`)

**Problem:** Qdrant's #1 differentiator - filtering is post-scan. Search ANN
first, then filter metadata. This wastes search budget on non-matching nodes.

**Solution:** Filter DURING the graph walk - only traverse nodes whose IDs are in
the allowed set bitmap.

**New API:**
- `gv_hnsw_search_filtered(index, query, dim, k, allowed_set, results, config)`
  - search only visiting nodes in the bitmap
- `gv_hnsw_range_search_filtered` - range search with bitmap filter

**Implementation:** Mirrors internal `GV_HNSWIndex` struct. Entry point fallback:
if global entry point isn't in allowed set, greedy descent through allowed
neighbors, then brute-force scan. Level-0 beam search skips non-allowed neighbors.
Uses existing distance computation.

**Tested:** 5 tests - basic search+filter, comparison vs unfiltered, range search
with filter, empty bitmap (no results), null bitmap (all results).

### 2.2 Metadata Inverted Index (`include/multimodal/metadata_index.h`)

**Problem:** Filtering every candidate row by its metadata is a full scan.

**Solution:** The database keeps one inverted index from each `key=value` pair to a
bitmap of slots. The filter planner turns equality nodes into one bitmap lookup and
range, inequality, prefix and geo nodes into a scan over that key's values only. Each
value's number is parsed once at insert, so range filters never re-parse per query.
Delete and update remove only the row's own pairs, and entries whose bitmap empties are
freed.

**Tested:** `tests/multimodal/test_metadata_index.c` and the filter planner tests in
`tests/search/test_filter.c`.

**Tests:** `make c-test` auto-discovers all `tests/**/test_*.c` files. Key test
targets:
- `test_graph_prop_index` - 13 tests
- `test_graph_schema` - 14 tests
- `test_hnsw_filtered` - 5 tests

**ASAN:** `make test-asan` - passes with zero errors and zero leaks.

---

## 7. Unique Differentiators (ahead of competitors)

1. **Phased ranking pipeline** - most composable reranking system (ANN -> expr ->
   MMR -> callback -> quant rerank)
2. **4-level consistency model** (strong + session + bounded staleness + eventual)
   - most complete implementation
3. **Tiered multi-tenancy with auto-promotion** - no competitor does access-aware
   auto-tiering
4. **TurboQuant + Polar quantization** - unique compression technique
5. **WAND-optimized learned sparse** - best sparse search implementation
6. **Cross-layer chunk-ID join** - single `chunk_id` PK binds vector embedding <->
   graph triples <-> memory facts (unique among multi-model DBs)
7. **Built-in recall@k measurement** - unique for self-monitoring quality
8. **Typed properties + property value indexes** - schema enforcement with typed
   values, unlike Neo4j's string-only properties
9. **Pre-filtered HNSW traversal** - filter during graph walk, not post-scan
10. **Cross-encoder reranking pipeline** - ONNX cross-encoder integration in
    search pipeline

---

## 8. Implementation Status Summary

| Category | Status | Notes |
|---|---|---|
| Foundation (typed props, multi-label, indexes, schema) | Done | - |
| Search pipeline (filtered HNSW, metadata inverted index, cross-encoder, sparse-dense fusion) | Done | ONNX cross-encoder/model serving optional (built when ONNX Runtime is present) |
| Cypher extensions (vector distance, variable-length paths) | Done | Variable-length paths and vector-distance predicates wired; broad Cypher subset supported |
| DiskANN graph index | Done | Exact-distance build (seeded random init, two Vamana passes), FreshDiskANN-style `diskann_consolidate`. In-memory Vamana by default; opt-in out-of-core mode (`GV_DiskANNConfig.graph_on_disk`) stores adjacency lists on disk so serving RAM is bounded by PQ codes + page cache rather than graph degree. Out-of-core supports incremental insert (back-edges patched on disk), delete and search after flush. Vectors already live on disk via page cache. |
| Multi-GPU fan-out | Done | `GV_GPUMultiContext` shards a query batch across N per-device contexts (CUDA; CPU-fallback safe) |
| Document ingestion (Markdown / HTML / PDF) | Done | Plain-text extraction via `gv_document_extract_text`; PDF FlateDecode streams need a build with zlib (auto-detected), otherwise extraction fails with `ENOTSUP`; DOCX is not handled |
| Transactions over REST | Done | `POST /txn/begin\|commit\|rollback` with crash-atomic WAL commit |

**Total lines added:** ~8,000 across 25+ new files
**Total lines modified:** ~2,000 in existing headers