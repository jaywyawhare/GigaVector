# C API Guide

## Getting Started

### Including Headers

```c
#include "gigavector.h"
```

`include/gigavector.h` is the umbrella header. It pulls in the public headers,
grouped by directory under `include/`:
- `core/types.h` - Vector, metadata and search result types
- `storage/database.h` - Database API (`db_*`)
- `schema/vector.h`, `schema/metadata.h` - Vector and metadata helpers
- `search/distance.h` - Distance metrics
- `index/*.h` - Index-specific headers (HNSW, IVFPQ, KD-tree, DiskANN, ...)

A few headers are not in the umbrella and must be included directly, for
example `storage/transaction.h`.

### Linking

**Using Make:**
```bash
gcc -o myapp myapp.c -Iinclude -Lbuild/lib -lGigaVector -lm -pthread
```

**Using CMake:**
```cmake
target_link_libraries(myapp GigaVector)
```

**Runtime:**
```bash
export LD_LIBRARY_PATH=build/lib:$LD_LIBRARY_PATH
./myapp
```

## Core Concepts

The database is represented by an opaque `GV_Database *` handle. Vectors are plain `float` arrays. Always close handles with `db_close()` when done.

```c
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
    GV_INDEX_TYPE_DISKANN = 10,
    GV_INDEX_TYPE_IVFDISK = 11,
    GV_INDEX_TYPE_RABITQ  = 12
} GV_IndexType;

typedef enum {
    GV_DISTANCE_EUCLIDEAN = 0,
    GV_DISTANCE_COSINE = 1,
    GV_DISTANCE_DOT_PRODUCT = 2,
    GV_DISTANCE_MANHATTAN = 3,
    GV_DISTANCE_HAMMING = 4,
    GV_DISTANCE_JACCARD = 5
} GV_DistanceType;
```

## Database Operations

### Creating a Database

```c
// Basic creation
GV_Database *db = db_open("example.db", 128, GV_INDEX_TYPE_HNSW);
if (!db) {
    fprintf(stderr, "Failed to create database\n");
    return 1;
}

// With HNSW configuration
GV_HNSWConfig hnsw_config = {
    .M = 32,
    .efConstruction = 200,
    .efSearch = 50,
    .use_binary_quant = 1,
    .quant_rerank = 20
};
GV_Database *db = db_open_with_hnsw_config(
    "hnsw.db", 128, GV_INDEX_TYPE_HNSW, &hnsw_config
);

// With IVFPQ configuration
GV_IVFPQConfig ivfpq_config = {
    .nlist = 256,
    .m = 16,
    .nbits = 8,
    .nprobe = 16,
    .default_rerank = 32
};
GV_Database *db = db_open_with_ivfpq_config(
    "ivfpq.db", 128, GV_INDEX_TYPE_IVFPQ, &ivfpq_config
);

// Memory-mapped read-only
GV_Database *db = db_open_mmap("readonly.db", 128, GV_INDEX_TYPE_KDTREE);
```

### Adding Vectors

```c
// Simple vector
float data[128];
// ... populate data ...
int rc = db_add_vector(db, data, 128);

// With single metadata entry
rc = db_add_vector_with_metadata(
    db, data, 128, "id", "12345"
);

// With multiple metadata entries
const char *keys[] = {"id", "category", "price"};
const char *values[] = {"12345", "electronics", "99.99"};
rc = db_add_vector_with_rich_metadata(
    db, data, 128, keys, values, 3
);

// Batch insertion
float batch_data[1000 * 128];  // 1000 vectors of 128 dimensions
// ... populate batch_data ...
rc = db_add_vectors(db, batch_data, 1000, 128);
```

Prefer `db_add_vectors` over a loop of `db_add_vector` when loading many
vectors at once: for HNSW indexes it reserves capacity for the whole batch and
uses the raw-insert path, avoiding repeated reallocation and per-vector
allocation (see
[Fast Index Construction](performance.md#fast-index-construction-bulk-loading)).
It returns `0` on full success and `-1` if any vector fails; a failed batch may
leave earlier vectors committed, so insert one at a time if you need the exact
committed count.

On HNSW, batch inserts return before the new rows are linked into the graph.
A background thread links them, and searches scan the rows that are still
unlinked exactly, so a row is searchable as soon as its insert returns. At 1M
rows an 8,192-row batch returns in about 0.2 s instead of 3.7 s. While the
linker catches up, search latency goes up (about 7 ms p50 against 0.4 ms at 1M).

```c
db_wait_indexed(db);           /* link every pending row now, using all CPUs */
db_set_async_indexing(db, 0);  /* link inside each insert call instead */
```

### Searching

```c
// Basic search
float query[128];
GV_SearchResult results[10];
int found = db_search(
    db, query, 10, results, GV_DISTANCE_EUCLIDEAN
);

for (int i = 0; i < found; i++) {
    printf("Distance: %f\n", results[i].distance);
}
gv_search_results_free(results, found > 0 ? (size_t)found : 0);

// Filtered search
found = db_search_filtered(
    db, query, 10, results, GV_DISTANCE_EUCLIDEAN,
    "category", "electronics"
);

// Advanced filter expression
found = db_search_with_filter_expr(
    db, query, 10, results, GV_DISTANCE_EUCLIDEAN,
    "category == \"electronics\" AND price >= \"50\""
);

// Range search
found = db_range_search(
    db, query, 0.5f, results, 100, GV_DISTANCE_EUCLIDEAN
);

// Batch search
float queries[10 * 128];  // 10 queries
GV_SearchResult batch_results[10 * 5];  // 10 queries, k=5
int total_found = db_search_batch(
    db, queries, 10, 5, batch_results, GV_DISTANCE_EUCLIDEAN
);
```

### Durability

By default, a write returns only after its WAL record is on disk, so it survives a power loss.
Concurrent writers share one sync. For write-heavy workloads that can lose the last few
milliseconds of acknowledged writes on power loss (a process crash loses nothing), sync on a
timer instead:

```c
db_set_wal_sync_period_ms(db, 5);  /* writes return before the sync; WAL synced every 5 ms */
db_set_wal_sync_period_ms(db, 0);  /* back to per-write durability (the default) */
```

At 1M x 768 on a laptop NVMe, a durable single insert takes about 2.8 ms; with a 5 ms period it
takes about 0.01 ms.

On macOS each of these syncs uses `F_FULLFSYNC`, because `fsync` there leaves the data in the cache of the
drive. It takes a few milliseconds. File systems without `F_FULLFSYNC`, such as some network shares, get `fsync`.

### Updating and Deleting

```c
// Update vector data
float new_data[128];
int rc = db_update_vector(db, 0, new_data, 128);

// Update metadata
const char *keys[] = {"price", "updated"};
const char *values[] = {"149.99", "true"};
rc = db_update_vector_metadata(db, 0, keys, values, 2);

// Delete vector
rc = db_delete_vector_by_index(db, 0);
```

### Saving and Loading

```c
int rc = db_save(db, "backup.db");
db_close(db);

// Reopen (WAL is automatically replayed)
db = db_open("backup.db", 128, GV_INDEX_TYPE_HNSW);
```

### IVFPQ Training

```c
GV_Database *db = db_open("ivfpq.db", 128, GV_INDEX_TYPE_IVFPQ);

float training_data[1000 * 128];
// ... populate training_data ...

int rc = db_ivfpq_train(db, training_data, 1000, 128);
if (rc != 0) {
    fprintf(stderr, "Training failed\n");
}

// Now can add vectors
float vector[128];
rc = db_add_vector(db, vector, 128);
```

Training a database that has a file also saves it, because the log does not hold the training. When that save fails,
training fails and the index takes no rows until it is trained again.

## Advanced Usage

### Configuration Structures

```c
// HNSW configuration
GV_HNSWConfig hnsw_config = {
    .M = 32,                    // Connections per node
    .efConstruction = 200,      // Construction quality
    .efSearch = 50,             // Search quality
    .maxLevel = 0,              // Auto-calculate (0)
    .use_binary_quant = 1,      // Enable quantization
    .quant_rerank = 20,         // Rerank candidates
    .use_acorn = 1,             // Enable ACORN
    .acorn_hops = 2             // ACORN depth
};

// Scalar quantization config (used by IVFPQ below)
GV_ScalarQuantConfig sq_config = {
    .bits = 8,
    .per_dimension = 0
};

GV_IVFPQConfig ivfpq_config = {
    .nlist = 256,
    .m = 16,
    .nbits = 8,
    .nprobe = 16,
    .train_iters = 20,
    .default_rerank = 32,
    .use_cosine = 0,
    .use_scalar_quant = 1,
    .scalar_quant_config = sq_config,
    .oversampling_factor = 2.0f
};
```

### Resource Limits

```c
GV_ResourceLimits limits = {
    .max_memory_bytes = 1024 * 1024 * 1024,  // 1GB
    .max_vectors = 1000000,
    .max_concurrent_operations = 100
};

int rc = db_set_resource_limits(db, &limits);

// Get current limits
GV_ResourceLimits current;
db_get_resource_limits(db, &current);
printf("Max memory: %zu bytes\n", current.max_memory_bytes);
```

### Statistics

```c
GV_DBStats stats;
db_get_stats(db, &stats);
printf("Total inserts: %lu\n", stats.total_inserts);
printf("Total queries: %lu\n", stats.total_queries);

size_t memory = db_get_memory_usage(db);
printf("Memory usage: %.2f MB\n", memory / 1024.0 / 1024.0);
```

### Compaction

```c
// Start background compaction
int rc = db_start_background_compaction(db);

// Configure compaction
db_set_compaction_interval(db, 300);  // 5 minutes
db_set_wal_compaction_threshold(db, 10 * 1024 * 1024);  // 10MB
db_set_deleted_ratio_threshold(db, 0.1);  // 10%

// Manual compaction
rc = db_compact(db);

// Stop background compaction
db_stop_background_compaction(db);
```

### MVCC Transactions

Snapshot-isolation transactions (`storage/transaction.h`). Reads see a consistent snapshot; writes
are staged and applied atomically at commit with first-committer-wins conflict detection.

```c
#include "storage/transaction.h"

GV_DBTxn *txn = db_begin(db);
db_txn_add_vector(txn, vec, dim);
db_txn_delete(txn, some_index);
int rc = db_commit(txn);            // GV_TXN_OK (0), or GV_TXN_CONFLICT (1) -> retry
// (db_rollback(txn) discards staged writes instead)

// Non-transactional snapshot read at a specific committed version:
int n = db_search_at_version(db, query, k, results, GV_DISTANCE_EUCLIDEAN, snapshot_version);
```

The WiscKey value store (`db_value_store_*`), access-aware storage tiers
(`gv_db_set_access_tiering_policy` / `gv_db_record_vector_access`; classification only, no data movement), and the Raft consensus core
(`admin/raft.h`) are documented in [api_reference.md](api_reference.md).

## Tips

- Most functions return `0` on success, `-1` on error, `NULL` for pointer returns on error
- Input vectors and metadata strings are copied on add; safe to free after the call
- Search results hold copies of the matched vectors; release them with
  `gv_search_results_free(results, count)` (the results array itself stays yours)
- Use batch operations (`db_add_vectors`, `db_search_batch`) for throughput
- Pre-allocate `GV_SearchResult` buffers and reuse across searches
- Graph and knowledge graph APIs are documented in [api_reference.md](api_reference.md)
- Thread safety: each `GV_Database` is guarded by one `pthread_rwlock_t`
  (`rwlock` in `storage/database.h`). Searches take the read lock and run
  concurrently; inserts, updates, deletes and compaction take the write lock and
  run one at a time. On glibc the lock is writer-preferring, so a steady search
  load cannot starve writers, but a thread must never take the read lock
  recursively (a waiting writer would deadlock it). A single handle can be shared
  across threads without extra locking.

For more information, see:
- [Usage Guide](usage.md) for general usage patterns
- [Python Bindings Guide](python_bindings.md) for Python integration
- [Performance Tuning Guide](performance.md) for optimization tips
