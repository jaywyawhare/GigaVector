# Deployment

## System Requirements

### Hardware

**Minimum:** 2 cores / 4 GB RAM / 10 GB SSD
**Recommended:** 8+ cores (AVX2/AVX-512) / 16+ GB RAM / NVMe SSD

### Software

- **OS**: Linux (Ubuntu 20.04+, RHEL 8+, Debian 11+)
- **Compiler**: GCC 9+ or Clang 10+ (C11)
- **Libraries**: `pthread`, `m`; `libcurl` optional (detected via pkg-config, needed for LLM/embedding HTTP calls)

### SIMD Support

GigaVector auto-detects SIMD instructions (SSE4.2 minimum, AVX2 recommended, AVX-512F optimal).

```bash
gcc -march=native -Q --help=target | grep -E "mavx|msse"
```

---

## Installation

### Using Make

```bash
git clone https://github.com/jaywyawhare/GigaVector.git
cd GigaVector
make clean && make lib

# Install system-wide (optional)
sudo cp build/lib/libGigaVector.so /usr/local/lib/
sudo cp build/lib/libGigaVector.a /usr/local/lib/
sudo ldconfig
```

### Using CMake

```bash
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_SHARED_LIBS=ON \
      -DBUILD_TESTS=OFF \
      -DBUILD_BENCHMARKS=OFF \
      ..
make -j$(nproc)
sudo make install
```

### Python Bindings

```bash
pip install gigavector      # from PyPI
cd python && pip install .  # from source
```

### Docker

```dockerfile
FROM ubuntu:22.04

RUN apt-get update && apt-get install -y \
    build-essential libcurl4-openssl-dev python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

RUN make lib && \
    cp build/lib/libGigaVector.so /usr/local/lib/ && \
    ldconfig

RUN cd python && pip install .
CMD ["python3", "app.py"]
```

---

## Configuration

### WAL Configuration

```c
// WAL is automatically enabled when filepath is provided
GV_Database *db = db_open("/data/vectors.gvdb", 128, GV_INDEX_TYPE_HNSW);

// Custom WAL directory (set before db_open; the WAL is <dir>/<db file name>.wal)
setenv("GV_WAL_DIR", "/var/lib/gigavector/wal", 1);
```

### Index Configuration

```c
GV_HNSWConfig hnsw_config = {
    .M = 32,               // Default 16; higher for better recall, more memory
    .efConstruction = 400, // Default 200; higher for better quality
    .efSearch = 100,       // Default 50; higher for better recall
    .maxLevel = 0          // 0 = auto-calculate
};
GV_Database *db = db_open_with_hnsw_config("/data/vectors.gvdb", 128,
                                           GV_INDEX_TYPE_HNSW, &hnsw_config);
```

### Resource Limits

```c
GV_ResourceLimits limits = {
    .max_memory_bytes = 16ULL * 1024 * 1024 * 1024,  // 16 GB
    .max_vectors = 10000000,                          // 10M vectors
    .max_concurrent_operations = 1000
};
db_set_resource_limits(db, &limits);
```

---

## Performance Tuning

### HNSW Parameters

| Parameter | Low Memory | Balanced | High Quality |
|-----------|-----------|----------|--------------|
| M | 16 | 32 | 64 |
| efConstruction | 100 | 200 | 400 |
| efSearch | 50 | 100 | 200 |

Higher values = better recall, more memory, slower inserts.

### IVFPQ Parameters

```c
GV_IVFPQConfig config = {
    .nlist = 256,           // Coarse centroids; more = better quality, more memory
    .m = 8,                 // Subquantizers (must divide dimension); more = better quality
    .nbits = 8,             // Bits per subquantizer code; 8 = good balance
    .nprobe = 16            // Lists probed per query (<= nlist)
};
```

### Memory Optimization

- **Cosine normalization**: `db_set_cosine_normalized(db, 1);`
- **Scalar quantization**: 4 bytes to 1 byte (75% reduction)
- **Binary quantization**: 4 bytes to 1 bit (96% reduction)
- **SoA storage**: Automatically enabled for cache locality

---

## Monitoring

```c
GV_DetailedStats stats;
if (db_get_detailed_stats(db, &stats) == 0) {
    const GV_LatencyHistogram *lat = &stats.search_latency;
    printf("Live vectors: %zu\n", database_live_count(db));
    printf("Memory usage: %.2f GB\n", stats.memory.total_bytes / 1e9);
    printf("QPS: %.2f\n", stats.queries_per_second);
    printf("Avg search latency: %.2f ms\n",
           lat->total_samples ? lat->sum_latency_us / 1000.0 / lat->total_samples : 0.0);
    printf("Recall: %.2f%%\n", stats.recall.avg_recall * 100);
    printf("Health: %s\n", stats.health_status == 0 ? "Healthy" :
                           stats.health_status == -1 ? "Degraded" : "Unhealthy");
    db_free_detailed_stats(&stats);
}
```

---

## Backup and Recovery

### Snapshots

```c
int save_snapshot(GV_Database *db, const char *backup_path) {
    char timestamp[64];
    time_t now = time(NULL);
    strftime(timestamp, sizeof(timestamp), "%Y%m%d_%H%M%S", localtime(&now));

    char snapshot_path[256];
    snprintf(snapshot_path, sizeof(snapshot_path), "%s/snapshot_%s.gvdb",
             backup_path, timestamp);

    return db_save(db, snapshot_path);
}
```

### Recovery

```c
// Restore from snapshot; WAL is automatically replayed on open
GV_Database *db = db_open("/backup/snapshot_20240115_120000.gvdb",
                              dimension, index_type);

printf("Recovered %zu vectors\n", database_live_count(db));
```

---

## Troubleshooting

| Problem | Solutions |
|---------|----------|
| **High memory / OOM** | Reduce `M` and `efConstruction`; enable quantization; lower `max_memory_bytes` |
| **Slow queries** | Tune `efSearch`; enable cosine normalization; verify SIMD support |
| **WAL growing large** | Take more frequent snapshots; compact database |
| **Low recall** | Increase `efSearch`, `efConstruction`, `M`; try a different index type |

### Debugging

```c
// Integer level, read once on first use: 0 = error (default), 1 = warn,
// 2 = info, 3 = debug. Other values are ignored.
setenv("GV_LOG_LEVEL", "3", 1);

const char *error = llm_get_last_error(llm);
if (error) {
    fprintf(stderr, "LLM error: %s\n", error);
}
```

```bash
perf record -g ./your_application && perf report
valgrind --tool=callgrind ./your_application
```

---

For additional support, see [Troubleshooting Guide](troubleshooting.md) or open an issue on GitHub.
