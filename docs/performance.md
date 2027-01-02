# Performance Tuning

## Index Selection Guidelines

GigaVector supports multiple index types, each optimized for different scenarios:

### KD-Tree (`GV_INDEX_TYPE_KDTREE`)

**Best for:**
- Small to medium datasets (< 1M vectors)
- Exact nearest neighbor search
- Low-dimensional vectors (< 100 dimensions)
- Static or rarely updated datasets
- Memory-constrained environments

**Characteristics:**
- O(log n) search time for balanced trees
- Exact results (no approximation)
- Memory efficient (Structure-of-Arrays layout)
- Fast insertion for small datasets
- Tree rebalancing may be needed for large datasets

**When to avoid:**
- High-dimensional vectors (> 100 dimensions) - curse of dimensionality
- Very large datasets (> 1M vectors) - tree depth becomes problematic
- Frequent updates - tree rebalancing overhead

### HNSW (`GV_INDEX_TYPE_HNSW`)

**Best for:**
- Large datasets (millions to billions of vectors)
- High-dimensional vectors (100+ dimensions)
- Approximate nearest neighbor search with high recall
- Dynamic datasets with frequent insertions
- Production systems requiring sub-millisecond search latency

**Characteristics:**
- O(log n) search time with high recall
- Hierarchical graph structure
- Scales to large datasets
- Supports binary quantization for faster candidate selection
- ACORN-style exploration for filtered search

**When to avoid:**
- Very small datasets (< 10K vectors) - overhead not justified
- Exact search requirements - HNSW is approximate
- Memory-constrained environments - higher memory overhead

### IVFPQ (`GV_INDEX_TYPE_IVFPQ`)

**Best for:**
- Very large datasets (millions+ vectors)
- High-dimensional vectors (64+ dimensions)
- Memory-constrained environments
- Batch search scenarios
- Production systems with trained models

**Characteristics:**
- Product Quantization for memory efficiency
- Inverted File index for fast candidate retrieval
- Requires training phase before use
- Supports scalar quantization for additional compression
- Configurable trade-off between accuracy and speed

**When to avoid:**
- Small datasets (< 100K vectors) - training overhead not justified
- Low-dimensional vectors (< 32 dimensions) - PQ overhead
- Exact search requirements - IVFPQ is approximate
- Frequently changing data - requires retraining

### Sparse Index (`GV_INDEX_TYPE_SPARSE`)

**Best for:**
- Sparse vectors (most dimensions are zero)
- Text embeddings and bag-of-words representations
- High-dimensional sparse data

**Characteristics:**
- Optimized for sparse vector operations
- Memory efficient for sparse data
- Fast search for sparse queries

## Parameter Tuning Recommendations

### HNSW Parameters

#### `M` (Number of connections per node)
- **Default:** 16
- **Range:** 4-64
- **Higher values:**
  - Better recall and search quality
  - Higher memory usage
  - Slower insertion time
- **Lower values:**
  - Faster insertion
  - Lower memory usage
  - Potentially lower recall
- **Recommendation:** Start with 16, increase to 32-48 for higher quality, decrease to 8-12 for faster insertion

#### `efConstruction` (Candidate list size during construction)
- **Default:** 200
- **Range:** 50-500
- **Higher values:**
  - Better index quality and recall
  - Slower insertion time
  - Higher memory during construction
- **Lower values:**
  - Faster insertion
  - Potentially lower recall
- **Recommendation:** Use 200-400 for high quality, 100-200 for faster insertion

#### `efSearch` (Candidate list size during search)
- **Default:** 50
- **Range:** k to 500
- **Higher values:**
  - Better recall
  - Slower search time
- **Lower values:**
  - Faster search
  - Potentially lower recall
- **Recommendation:** Set to 2-4x your typical `k` value. For k=10, use efSearch=20-40

#### Distance Metric

Every search may name any metric and gets exact distances of it. What the index was built for decides the speed:
an HNSW graph of 64 or more dimensions is walked on 8-bit codes, which takes about half the time of a walk on
full vectors.

- **All vectors have the same length** (normalised embeddings): Euclidean, cosine and dot product rank them alike, so
  all three use the codes whatever the index was built for. Nothing has to be set.
- **Lengths differ:** build for the metric you search with. Any other metric walks the full vectors over links chosen
  for the built one, which is slower and can miss neighbours. The log says so once per open database. Dot product
  over vectors of different lengths has no codes.

| Where | Setting |
|-------|---------|
| `gvserver` | `GV_METRIC=cosine` for the main database |
| REST | `"metric": "cosine"` in `PUT /collections/{name}` |
| HTTP clients (Python, JS, Rust) | the `metric` option when a collection is created |
| C, Go, Python package | `db_open_with_metric()`, `OpenWithMetric()`, `Database.open(..., metric=DistanceType.COSINE)` |
| C and Python, with other HNSW settings | `distance_type` in the HNSW configuration |

On the server it is also the metric of searches that leave `distance` out. For IVF-Flat, IVF-SQ8 and IVF-TurboQuant
`cosine` clusters by angle; the other index types have nothing to choose. A stored index keeps the metric it was
built for: to change it, create a collection with the new metric and copy the rows.

#### Binary Quantization
- **`use_binary_quant`:** Enable for 2-3x faster search with minimal recall loss
- **`quant_rerank`:** Number of candidates to rerank with exact distance
  - Set to 2-3x your `k` value
  - 0 disables reranking (fastest, lower accuracy)
  - Higher values improve accuracy at cost of speed

#### ACORN Exploration (for filtered search)
- **`use_acorn`:** Enable for better recall in filtered searches
- **`acorn_hops`:** Exploration depth (1-2 recommended)
  - 1 hop: Fast, good recall
  - 2 hops: Better recall, slower

#### Fast Index Construction (Bulk Loading)

HNSW build time is dominated by the per-vector graph search, but two easy
wins avoid unnecessary overhead when loading a known number of vectors:

1. **Pre-reserve capacity.** Growing the node, neighbor, and vector-storage
   arrays one insert at a time triggers repeated reallocation and copying.
   Call `gv_hnsw_reserve(index, n)` once before inserting `n` vectors so every
   backing array is sized up front.
2. **Insert raw data.** `gv_hnsw_insert_raw(index, data, dimension)` copies the
   float array straight into SoA storage, skipping the `GV_Vector` allocation
   that `gv_hnsw_insert` performs.

At the database layer, `db_add_vectors()` already applies both optimizations
automatically for HNSW indexes (it reserves for the whole batch, then uses the
raw insert path), so prefer it over a loop of `db_add_vector()` calls:

```c
// Fast: one reservation, raw inserts, single write-lock acquisition.
int rc = db_add_vectors(db, data, count, dimension);
// rc == 0 on full success; -1 if any insert failed (partial commit may remain).
```

Notes:
- The fast batch path is used when the index is HNSW, no WAL is attached, and
  cosine normalization is off; otherwise it falls back to per-vector inserts.
- `db_add_vectors` returns `-1` if any vector fails but does **not** roll
  back already-committed vectors. Callers that need the exact committed count
  should insert one at a time.
- Reserving is a hint, not a hard cap: further inserts beyond `n` still grow
  the index normally.

### IVFPQ Parameters

#### `nlist` (Number of coarse centroids)
- **Default:** 0, chosen when the index is trained: 4 * sqrt(training rows), at most training rows / 16,
  between 64 and 1024. It stays fixed afterwards, so train on a sample that reflects the final size, or set `nlist`.
- **Range:** 16-4096
- **Higher values:**
  - Shorter lists, so faster search at the same recall
  - More memory for centroids
  - Slower training and inserts
- **Lower values:**
  - Faster training and inserts
  - Lower memory
  - Slower search on large datasets
- **Recommendation:** 
  - Small datasets (< 1M): 64-256
  - Medium datasets (1M-10M): 256-1024
  - Large datasets (> 10M): 1024-4096
  - Rule of thumb: sqrt(N) where N is dataset size

#### `m` (Number of subquantizers)
- **Default:** 8
- **Range:** Must divide dimension evenly
- **Higher values:**
  - Better accuracy
  - More memory for codebooks
  - Slightly slower search
- **Lower values:**
  - Faster search
  - Lower memory
  - Potentially lower accuracy
- **Recommendation:** 
  - Dimension 64: m=8 or m=16
  - Dimension 128: m=8, m=16, or m=32
  - Dimension 256: m=16, m=32, or m=64
  - Must evenly divide dimension

#### `nbits` (Bits per subquantizer code)
- **Default:** 8
- **Range:** 4-8
- **8 bits:** Standard, good accuracy
- **4 bits:** 2x memory reduction, lower accuracy
- **Recommendation:** Use 8 bits unless memory is critical

#### `nprobe` (Lists to probe during search)
- **Default:** 0, meaning sqrt(nlist) / 2 and at least 4, for every IVF variant; values above `nlist` are clamped
- **Range:** 1 to nlist
- **Higher values:**
  - Better recall
  - Slower search
- **Lower values:**
  - Faster search
  - Potentially lower recall
- **Recommendation:** 
  - Start with nlist/16 to nlist/8
  - Increase for better recall
  - Decrease for faster search

#### `default_rerank` (Rerank pool size)
- **Default:** 32
- **Range:** 0 (disabled) to several hundred
- **Higher values:**
  - Better accuracy
  - Slower search
- **0 (disabled):**
  - Fastest search
  - Lower accuracy
- **Recommendation:** Set to 2-4x your typical `k` value

#### Scalar Quantization
- **`use_scalar_quant`:** Enable for additional 2-4x memory reduction
- **`scalar_quant_config.bits`:** 4-8 bits per component
  - 8 bits: Minimal accuracy loss
  - 4 bits: Significant memory savings, noticeable accuracy loss
- **Recommendation:** Enable for very large datasets where memory is critical

#### Oversampling Factor
- **`oversampling_factor`:** Multiplier for candidate selection
- **Default:** 1.0
- **Range:** 1.0-3.0
- **Higher values:** Better recall, slower search
- **Recommendation:** Use 1.5-2.0 for high-recall scenarios

## SIMD Optimization Notes

GigaVector automatically detects and uses available CPU SIMD features for optimized distance calculations.

### Supported SIMD Features

- **SSE4.2:** Basic vector operations
- **AVX2:** 256-bit vector operations (2x speedup)
- **AVX-512F:** 512-bit vector operations (4x speedup on supported CPUs)
- **FMA:** Fused multiply-add operations

### Compilation Flags

The build system automatically enables SIMD optimizations:

**Makefile:**
```bash
make lib                   # GV_SIMD=portable: SSE4.2 + POPCNT baseline, AVX2/AVX-512 picked at runtime
make lib GV_SIMD=avx2      # AVX2 + FMA baseline
make lib GV_SIMD=native    # -march=native; the binary runs only on CPUs like the build machine
```

**CMake:**
```bash
cmake -B build                     # GV_SIMD=portable
cmake -B build -DGV_SIMD=native    # or -DENABLE_NATIVE_OPTIMIZATIONS=ON
```

The portable build already uses the AVX2 and AVX-512 distance kernels when the CPU has them, so
`native` mainly helps code outside those kernels.

### Runtime Detection

GigaVector detects CPU features at runtime using `gv_cpu_detect_features()`. The library automatically uses the best available SIMD implementation.

### Performance Impact

- **SSE4.2:** 1.5-2x speedup over scalar code
- **AVX2:** 2-3x speedup over scalar code
- **AVX-512F:** 3-4x speedup over scalar code (when available)

### Verification

Check which SIMD features are available:
```c
unsigned int features = gv_cpu_detect_features();
if (gv_cpu_has_feature(GV_CPU_FEATURE_AVX2)) {
    // AVX2 is available
}
```

## Custom Allocator (gv_tcalloc)

Every allocation in the library funnels through `gv_alloc`/`gv_calloc`/`gv_realloc`/
`gv_free`. Behind that choke point is a thread-caching slab allocator
(`gv_tcalloc`). Small requests are served from per-thread free lists carved out of
1 MiB slabs, so the hot path is a lock-free pop or push. Each size class has its own
central free list behind a sharded lock, and larger requests go straight to `mmap`.

It is the default (`-DGV_TCALLOC_DEFAULT_ON`, set by the Makefile); the full suite is
green with it on:

- `GV_ALLOC=libc` opts out at runtime (what the valgrind gates use); build with
  `ALLOC_FLAGS=` to ship libc instead.
- `GV_ALLOC=tc` forces it on when the build flag is absent.
- It compiles to libc forwarders under AddressSanitizer/ThreadSanitizer so those
  tools keep intercepting allocations.

When to expect a win: workloads that hold many live same-size objects and churn them
under concurrency (parallel HNSW/DiskANN build, candidate heaps, result sets). There
the deep per-thread free lists beat glibc's small per-bin tcache, which overflows
into its locked arena. On a 12-core machine, `make bench-alloc` shows roughly 1.8x to
2x the throughput of glibc malloc at 8 threads in that regime. For tiny transient
allocations that fit entirely inside glibc's tcache, glibc is comparable or faster.

Size classes follow a fine ladder (16-byte granularity for small sizes, widening in
stages up to 64 KiB) to keep internal fragmentation low for the many small
allocations a vector DB makes.

Returning memory to the OS: like tcmalloc, small slabs are retained for reuse, so
peak RSS persists after a churn-heavy burst (large allocations always `munmap` on
free). `gv_release()` (core/memory.h) unmaps every slab whose objects are all back
in the central free list — none live, none thread-cached — and returns the bytes
freed. It is safe to call at any idle checkpoint; `vacuum_run` calls it after
compaction so a vacuum sheds the allocator's high-water mark too.

Measure it on your workload:

```bash
make bench-alloc                 # default: 1s x 8 threads
make bench-alloc PROF_ARGS="2 12"  # 2s x 12 threads
```

### Over-aligned allocation for SIMD

For buffers that feed AVX-512 distance kernels, `gv_aligned_alloc(size, alignment)`
returns memory aligned to any power-of-two boundary (e.g. 64 bytes) so the kernels
can use aligned loads. It is layered on `gv_alloc`, so it is counted by the profiler
and safe in the mixed-allocator codebase. Pointers from it must be released with
`gv_aligned_free` (and grown with `gv_aligned_realloc`), never `gv_free`, because the
returned pointer is offset into a larger block.

The SoA vector store keeps rows in fixed-size segments (about 8 MB of vectors each;
a power-of-two ladder of smaller segments below that so small collections stay small).
Growth allocates a new segment and never moves existing rows, so there is no
realloc copy or 2x memory peak under the write lock, and a row pointer from
`soa_storage_row()` stays valid for the storage's lifetime. Each segment's vector
block is aligned to 64 bytes; batch kernels walk rows with `soa_storage_run()`,
which returns contiguous runs up to the segment end. When the dimension is a multiple of 16, every vector then starts on a
64-byte boundary, so an AVX-512 load of vector data never straddles two cache lines.
The distance kernels use unaligned loads, so this is a best-effort speedup, not a
correctness requirement; the gain is largest for high-dimensional vectors (768, 1536)
where split loads would otherwise double the cache-line fetches.

## Memory Usage Optimization

### Structure-of-Arrays (SoA) Layout

GigaVector uses SoA storage for efficient memory access patterns:
- Better cache locality
- SIMD-friendly memory layout
- Reduced memory fragmentation

### Memory Usage Estimates

**KD-Tree:**
- Vectors: `N * dimension * sizeof(float)` bytes
- Tree nodes: `N * (2 * sizeof(void*) + sizeof(size_t) + sizeof(float))` bytes
- Total: ~`N * (dimension * 4 + 32)` bytes

**HNSW:**
- Vectors: `N * dimension * sizeof(float)` bytes
- Graph structure: `N * M * sizeof(size_t)` bytes (M = connections per node)
- Total: ~`N * (dimension * 4 + M * 8)` bytes

**IVFPQ:**
- Compressed vectors: `N * m * sizeof(uint8_t)` bytes (m = subquantizers)
- Centroids: `nlist * dimension * sizeof(float)` bytes
- Codebooks: `m * 256 * (dimension/m) * sizeof(float)` bytes
- Total: ~`N * m + nlist * dimension * 4 + m * 256 * (dimension/m) * 4` bytes

### Memory Optimization Tips

1. **Use IVFPQ for large datasets:** 10-100x memory reduction vs. exact storage
2. **Enable scalar quantization:** Additional 2-4x memory reduction
3. **Reduce HNSW M parameter:** Lower memory usage at cost of recall
4. **Use binary quantization:** Minimal memory overhead, significant speedup
5. **Batch operations:** Process vectors in batches to control peak memory

### Memory Profiling

Monitor memory usage:
```c
// Get current memory usage
size_t memory_bytes = db_get_memory_usage(db);
printf("Memory usage: %zu bytes\n", memory_bytes);
```

## Benchmark Results and Comparisons

### Typical Performance Characteristics

**KD-Tree:**
- Search latency: 0.1-1ms (1K-100K vectors)
- Insertion: 0.01-0.1ms per vector
- Memory: Low overhead
- Recall: 100% (exact)

**HNSW:**
- Search latency: 0.1-5ms (1M-1B vectors)
- Insertion: 0.1-1ms per vector
- Bulk build: ~0.5ms per vector at 20K x 128, M=16, efConstruction=200
  (single thread, AVX2); scales roughly with `efConstruction * M` and grows
  slowly with index size. Use `db_add_vectors()` / `gv_hnsw_reserve()` to hit
  this path -- see [Fast Index Construction](#fast-index-construction-bulk-loading).
- Memory: Moderate overhead (M * 8 bytes per vector)
- Recall: 95-99% (with proper efSearch tuning)

**IVFPQ:**
- Search latency: 0.5-10ms (1M-1B vectors)
- Insertion: 0.01-0.1ms per vector
- Memory: Very low overhead (m bytes per vector)
- Recall: 85-95% (with proper nprobe tuning)

### Performance Tuning Workflow

1. **Start with defaults:** Use default parameters for your index type
2. **Measure baseline:** Run benchmarks with your data
3. **Tune for accuracy:** Increase quality parameters (efSearch, nprobe, rerank)
4. **Tune for speed:** Decrease quality parameters if latency is critical
5. **Enable optimizations:** Enable binary quantization, scalar quantization if applicable
6. **Iterate:** Fine-tune based on your accuracy/speed requirements

### Benchmarking Tools

Use the provided benchmark executables:
```bash
# Build benchmarks
make bench

# Run SIMD benchmarks
./build/bench/benchmark_simd

# Run IVFPQ benchmarks
./build/bench/benchmark_ivfpq

# Run recall benchmarks
./build/bench/benchmark_ivfpq_recall

# Measure HNSW build throughput and recall@10 (args: N [dim])
make bench-hnsw-build                 # default 20000 x 128
./build/bench/bench_hnsw_build 50000 256

# Recall/QPS regression gate over every index type (see Benchmark Results)
make bench-gate
```

The `bench_hnsw_build` tool builds an index from random vectors, reports
insert throughput (`us/ins`), and prints recall@10 against a brute-force
ground truth so construction changes can be checked for both speed and
quality.

### Expected Performance Improvements

With proper tuning and SIMD optimizations:
- **2-4x speedup** from SIMD (AVX2/AVX-512)
- **2-3x speedup** from binary quantization (HNSW)
- **10-100x memory reduction** from IVFPQ + scalar quantization
- **10-50% recall improvement** from proper parameter tuning

## Best Practices Summary

1. **Choose the right index:** Match index type to your dataset size and requirements
2. **Tune incrementally:** Start with defaults, adjust one parameter at a time
3. **Enable SIMD:** Always build with SIMD optimizations enabled
4. **Use quantization:** Enable binary/scalar quantization when appropriate
5. **Monitor metrics:** Track recall, latency, and memory usage
6. **Profile your workload:** Benchmark with your actual data and queries
7. **Balance trade-offs:** Optimize for your specific accuracy/speed/memory requirements

For specific tuning questions, refer to the API documentation or run benchmarks with your data to find optimal parameters.

## Dual-Mode Index Selection (In-Memory vs On-Disk)

GigaVector supports two deployment modes for vector search. Use `index_suggest_with_budget()` / Python `suggest_index(..., max_memory_bytes=...)` to pick automatically.

| Mode | Index types | When to use | Query latency | Recall | RAM | Insert cost |
|------|-------------|-------------|---------------|--------|-----|-------------|
| **Fast (in-memory)** | HNSW, IVFPQ, IVFFlat, Flat, KD-Tree | Dataset fits in ~70% of RAM budget | Sub-ms to low-ms | High (tunable) | Holds full index + vectors | Low-medium |
| **Large (on-disk)** | **IVFDisk**, **DiskANN** | Dataset exceeds RAM; mmap/static serve | Bounded by cache + list size | Good with nprobe/ef tuning | Head + page cache only | Append-first (posting lists) |
| **Read-only serve** | Any via `db_open_mmap()` | Static snapshots, edge replicas | Fast cold start | Same as snapshot index | OS page cache | N/A (read-only) |

**Rules of thumb**

- Estimate bytes/vector as `dimension × 4 + 64` metadata overhead (or pass `bytes_per_vector` explicitly).
- If `expected_count × bytes_per_vector > 0.7 × max_memory_bytes` -> prefer **IVFDisk** (partition + disk posting lists) or **DiskANN** (graph-on-disk for very large high-D datasets).
- **HNSW**: best default for in-memory general ANN.
- **IVFPQ / IVFSQ8**: in-memory compression when RAM is tight but data still fits.
- **DiskANN**: graph traversal on SSD; strong for billion-scale when graph quality matters.
- **IVFDisk**: SPANN-style IVF head + sequential disk lists; strong for filtered/partitioned larger-than-RAM workloads.

### DiskANN tuning

| Field (`GV_DiskANNConfig`) | Default | Effect |
|------|---------|--------|
| `max_degree` | 64 | Graph degree R. Higher gives a better graph and more I/O per hop |
| `alpha` | 1.2 | Pruning slack. Higher keeps more long edges |
| `build_beam_width` | 128 | Candidate list during build. Larger builds slower with better recall |
| `search_beam_width` | 64 | Query-time beam. Raise for recall at higher latency |
| `pq_dim` | 0 (auto: `dim / 2`, capped at 128) | PQ sub-quantizers used to navigate before the exact rerank |
| `cache_size_mb` | 256 | Node cache for on-disk reads |
| `graph_on_disk` | 0 | Out-of-core adjacency: keep neighbour lists on disk, not RAM |

Search starts from the medoid plus up to 96 evenly spaced seed nodes, so clustered
data does not strand queries in the medoid's cluster. The build uses exact distances on the
in-RAM data: a seeded random initial graph, then two Vamana passes (alpha 1, then the
configured alpha). For a parallel build, call `diskann_build_parallel()` with a thread count.
After many deletes, `diskann_consolidate()` repairs the graph around tombstones.

**When to use:** datasets that exceed RAM but need graph-quality ANN on SSD. Pair with `db_open_mmap()` for read-only replicas.

**Out-of-core graph (`graph_on_disk`):** by default DiskANN keeps the Vamana
adjacency (`O(count × max_degree)` ids) in RAM while full vectors live on disk.
Set `GV_DiskANNConfig.graph_on_disk = 1` to flush the adjacency to
`{data_path}.graph` after build/load and free it from memory. Serving RAM then
scales with the PQ codes + page cache instead of the graph degree, e.g. at
`max_degree = 64` this removes ~512 bytes/vector of resident graph state (~512 GB
at 1 B vectors). This bound is **serving-only**: `diskann_build()` builds the full
graph in RAM and `diskann_load()` reconstructs it in RAM before the flush, so
peak memory during build/load is still `O(count × max_degree)`; size build/load
hosts for that peak, not the serving figure. Each search hop reads one small fixed-size slot
(`(1 + max_degree) × 4` bytes) via `pread` (OS page cache amortizes hot nodes).
Insert, delete and search all work after the flush: `diskann_insert()` writes the
new node's slot and patches its neighbours' back-edges directly on disk (RAM stays
bounded by the PQ codes), `diskann_delete()` tombstones in the retained node array,
and search reads slots on demand. `diskann_save()`/`diskann_load()` persist the mode
(format v2; v1 files still load as in-RAM).

**Trade-off vs IVFDisk:** DiskANN favors unstructured global ANN; IVFDisk favors partition-aware, append-heavy ingestion and filtered search.

### IVFDisk tuning

| Knob | Default | Effect |
|------|---------|--------|
| `nlist` | 0 (4 * sqrt(training rows), at most rows / 16) | More lists -> shorter lists, more centroid RAM |
| `nprobe` | 0 (max(16, 2 * sqrt(lists))) | Higher -> better recall, more codes scanned per query |
| `cache_size_mb` | 256 | Block cache for codes and reranked vectors; raise if p99 latency spikes |
| `head_ratio` | 0.2 | Train rejects an explicit `nlist` whose centroids exceed ratio x cache budget; the automatic one is halved until it fits |
| `border_ratio` | 1.15 | Replicate border vectors to 2nd nearest list when d2/d1 <= ratio; 0 turns it off, which about halves the disk use and needs about twice the probes for the same recall |
| `max_list_bytes` | 2 MiB | Split trigger when a posting list exceeds cap (via `db_compact()` / background thread) |
| `use_hnsw_head` | off | HNSW over the centroids; the default ranks them by their 1-bit codes |
| `use_sq8` | off | Store the full vectors as SQ8: a quarter of the disk, reranking uses the dequantized values |

A posting list stores a 1-bit RaBitQ code per row apart from the full vectors. A search scans the
codes of the probed lists, bounds every distance, and reads full vectors in batches, nearest lower
bound first, until no remaining bound can beat the k-th exact distance. RAM holds the centroids, 12
bytes per vector of location data and the block cache. Searches run concurrently.

Single-row writes each commit one small segment. When a list ends in eight or more segments of
similar size, the next write folds them into one in the same commit, so searches stay fast between
maintenance runs.

A `GV_Database` of this type keeps no vectors on the heap. Rows loaded from the snapshot are mapped from it.
Rows added or changed since the database was opened live in an unlinked scratch file under
`{path}.ivfdisk/`, which vanishes with the process. The mapped pages count as file-backed RSS and the
kernel can drop them. RAM holds 33 bytes per row for tombstones, timestamps and versions, 12 for its
location, and the metadata that was used or added.

`db_get_vector_copy`, export, backup and SQL read these files, so they return the exact vector with `use_sq8` too.
The price is disk: a snapshot holds each vector once more next to the posting lists, and until the next
open the scratch file holds one more copy of every row written since the last one. On Windows, and when the
directory takes no scratch file, the vectors of new rows stay on the heap and a warning is logged.

`GV_PROBE_ALL` as `nprobe`, and metrics other than L2, dot and cosine, rank every live vector exactly.
With a filter the search probes past `nprobe` until enough allowed rows were seen.

**Read-only mmap:** `db_open_mmap(path, dim, GV_INDEX_TYPE_IVFDISK)` loads the snapshot via mmap and posting data from `{path}.ivfdisk/`.

**Maintenance:** `db_compact()` runs `ivfdisk_maintenance_run()` - split (k-means, dynamic head growth), reassign, merge (stale versions), defrag (multi-segment heads), and reclaim of extent files that are less than half live. Work on many heads shares one commit. Head mutations are logged to `{data_dir}/head_wal.bin` and checkpointed to `head_checkpoint.bin`.

**Binary protocol:** `GV_MSG_IVFDISK_TRAIN` (11) trains centroids on an IVFDisk database (payload: count, dimension, train vectors).

**Benchmark:** `benchmarks/bench_disk_tier.c` (build, search, churn; reports anonymous RAM apart from file pages). `make bench-ivfdisk` (10k smoke, recall≥90%). Full 1M×128: `make bench-ivfdisk-full` (brute-force recall, 256MB cache; long runtime).

---

## Benchmark Results

Measured by `make bench-gate` (`benchmarks/bench_regress.c`) and committed as
`benchmarks/baseline.json`. Workload: 20,000 vectors in 32 Gaussian clusters, 64
dimensions, 200 queries, k=10, every index at its default parameters, IVF indexes
trained on the first 5,000 vectors. Single thread on a Linux x86_64 laptop with AVX2.
Recall is deterministic; QPS varies with the machine and its load, so treat it as
relative.

| Index    | Recall@10 | QPS    | Build   |
|----------|----------:|-------:|--------:|
| Flat     | 1.000     | 3,116  | 0.01 s  |
| HNSW     | 0.997     | 17,713 | 6.7 s   |
| IVF-Flat | 1.000     | 32,482 | 0.08 s  |
| IVF-PQ   | 0.988     | 9,407  | 1.4 s   |
| IVF-SQ8  | 1.000     | 5,545  | 0.08 s  |
| RaBitQ   | 0.968     | 6,539  | 0.56 s  |
| DiskANN (in memory) | 0.9995 | 4,570 | 34.9 s |

RaBitQ is IVF-RaBitQ (residual codes per coarse list, exact rerank). DiskANN is built with exact distances in two alpha passes
and searched with the default `search_beam_width` of 64.

Re-record with `make bench-gate BENCH_GATE_ARGS=--update`.

## Measured Results

Captured from the committed benchmark suite. Reproduce with `make bench` and
`make bench-hnsw-build`; update this table with your machine's numbers.

Environment: Linux x86_64, Release build (`make lib`, default flags), random
float32 data.

### HNSW build + recall (20k vectors, 128-dim, 200 queries, k=10)

| Metric | Value |
|--------|------:|
| Build time | 4.58 s |
| Insert throughput | 4,364 ins/s (229 us/ins) |
| recall@10 | 0.883 |

### IVF-PQ (10k vectors, 64-dim, nlist=256, m=8, nbits=8, nprobe=16, rerank=32)

| Metric | Value |
|--------|------:|
| Query latency (200 queries) | 18.4 ms total |
| QPS | 10,881 |
| recall@1 | 0.375 (nprobe/rerank tuning recommended; see above) |

### HNSW at scale (128-dim, serial build, default query params)

| Scale | Build time | Sustained inserts | recall@10 |
|-------|-----------:|------------------:|----------:|
| 20k   | 4.58 s     | 4,364 ins/s       | 0.885     |
| 500k  | 714 s      | 700 ins/s         | 0.376     |
| 1M    | 1,611 s    | 621 ins/s         | 0.273     |

**Read this table correctly:** insert cost grows as O(log N) graph traversal
per insert, and the falling recall is *not* a construction-quality cliff - the
benchmark queries with fixed default `efSearch`, which must scale with dataset
size. Raise `efSearch` (see the tuning section above) or use
`db_hnsw_build_parallel` for builds; expect recall back in the 0.9+ range at
matching QPS trade-offs. Numbers published as measured so regressions in this
curve are visible.

### SIMD distance kernels (128-dim, 500k iterations)

| Kernel | Scalar | SIMD | Speedup |
|--------|-------:|-----:|--------:|
| Euclidean | 26.1M ops/s | 71.1M ops/s | 2.72x |
| Cosine    | 17.2M ops/s | 24.7M ops/s | 1.44x |
