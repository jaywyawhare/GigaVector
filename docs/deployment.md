# Deployment

## System Requirements

### Hardware

**Minimum:** 2 cores / 4 GB RAM / 10 GB SSD
**Recommended:** 8+ cores (AVX2/AVX-512) / 16+ GB RAM / NVMe SSD

### Software

- **OS**: Linux with glibc 2.28 or newer (Ubuntu 20.04+, RHEL 8+, Debian 11+), macOS, Windows through MinGW-w64
- **Compiler**: GCC 9+ or Clang 10+ (C11)
- **Libraries**: `pthread`, `m`. Optional, detected via pkg-config by `make` and CMake: `libcurl` 7.66+ (S3, LLM and embedding calls, webhooks), `libmicrohttpd` (REST server), OpenSSL 3 (TLS, AES-GCM backups, SSO), zlib (zlib backup compression, PDF FlateDecode), librdkafka (Kafka ingestion)

### SIMD Support

The default build (`GV_SIMD=portable`) targets an SSE4.2 + POPCNT baseline and selects AVX2 or AVX-512 kernels at runtime, so one binary runs on any x86-64-v2 machine. `make GV_SIMD=native` (CMake `-DGV_SIMD=native`) builds with `-march=native`; use it only when the binary runs on the build machine.

```bash
grep -o -w -E 'avx2|avx512f|fma' /proc/cpuinfo | sort -u   # kernels the runtime dispatch can use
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

The repository's `Dockerfile` builds `gvserver`, the REST server daemon, with TLS and outgoing HTTP:

```bash
docker build -t gigavector .
docker run -d --name gigavector -p 8080:8080 -v gigavector-data:/data \
    -e GV_DIMENSION=768 -e GV_API_KEY=change-me gigavector
curl http://localhost:8080/health
curl -H "Authorization: Bearer change-me" http://localhost:8080/stats
```

`GV_API_KEY=... docker compose up --build` does the same with `docker-compose.yml`, which refuses to start without a
key. There is no published image. `gvserver` is configured by environment variables; see
[gvserver environment](#gvserver-environment). To use the Python package in your own image, `pip install
gigavector` on any Debian, Ubuntu, Fedora or Alpine base for x86-64 is enough.

---

## Configuration

### gvserver Environment

| Variable | Default | Meaning |
|----------|---------|---------|
| `GV_PORT` | `8080` | REST listen port |
| `GV_BIND` | `0.0.0.0` | Bind address (also used for the binary protocol) |
| `GV_DATA_DIR` | `/data` | Data directory; save/restore paths are confined to it |
| `GV_DB_PATH` | `$GV_DATA_DIR/gigavector.db` | Database file |
| `GV_DIMENSION` | `128` | Vector dimension |
| `GV_INDEX` | `hnsw` | One of `kdtree`, `hnsw`, `ivfpq`, `sparse`, `flat`, `ivfflat`, `pq`, `lsh`, `ivfsq8`, `ivfturboquant`, `diskann`, `ivfdisk`, `rabitq`; an unknown name is an error |
| `GV_METRIC` | `euclidean` | Distance a new index is built for, and that of searches which name none: `euclidean`, `cosine`, `dot_product`, `manhattan`, `hamming` or `jaccard`. See [Distance Metric](performance.md#distance-metric) |
| `GV_API_KEY` | none | API key; enables authentication |
| `GV_ALLOW_UNAUTH` | `0` | `1` allows unauthenticated requests when no key is set |
| `GV_READ_ONLY` | `0` | `1` rejects writes and admin calls (read replica) |
| `GV_THREADS` | one per CPU, from 4 to 64 | Worker threads |
| `GV_TLS_CERT` / `GV_TLS_KEY` | none | PEM certificate chain and private key for HTTPS. Set both or neither: one without the other is an error, never a fallback to plain HTTP |
| `GV_RATE_LIMIT_RPS` | `0` | Per-client requests per second (0 = unlimited) |
| `GV_RATE_LIMIT_BURST` | `10` | Per-client burst |
| `GV_TRUSTED_PROXIES` | none | Comma-separated proxy IPs whose `X-Forwarded-For` is trusted |
| `GV_CORS_ORIGINS` | none | Allowed CORS origins; setting it enables CORS |
| `GV_MAX_BODY_BYTES` | 10 MiB | Maximum request body size |
| `GV_RBAC_NAMESPACE` | `*` | RBAC resource name of the served database |
| `GV_GRPC_PORT` | off | Also serve the private binary protocol on this port, for GigaVector shards and replicas (standard gRPC clients cannot connect), with the same key, TLS, rate limit and RBAC namespace |

Numeric values are validated; a malformed or out-of-range value stops the server at start.

A path can be opened by only one `GV_Database` handle at a time: a second `db_open` of the same path,
from the same process or another, fails.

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
    .nprobe = 16            // Lists probed per query (0 = sqrt(nlist) / 2, at least 4)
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

### Backup CLI

```bash
gvbackup --source /data/gigavector.db --dest /backup/db.gvb --compress --key-file /run/secrets/gv_key
gvrestore --source /backup/db.gvb --dest /data/restored.db --key-file /run/secrets/gv_key
```

Pass the password with `--key-file` or `GV_BACKUP_KEY`. Passing it on the command line (`--encrypt`,
`--key`) still works but warns, because other users can read it from the process list. Incremental
backups cannot be restored alone; merge them into a full backup first (`backup_merge` /
`backup_merge_with_key`).

### Cluster Secrets

Shard RPC, Raft and replication refuse to start without a shared secret unless
`allow_unauthenticated` is set: set `GV_CLUSTER_SECRET` (or call `cluster_set_secret`) for cluster
and shard traffic and `GV_REPL_SECRET` (or `GV_ReplicationConfig.secret`) for replication. Shard and
graph RPC listeners bind 127.0.0.1 unless given an address. The shard RPC and Raft wire formats changed
in this release, so upgrade every node together; mixed-version clusters cannot talk.

The Python dashboard's cluster listener address is `GV_DASHBOARD_CLUSTER_LISTEN` (default
`127.0.0.1:7000`) and its secret is `GV_CLUSTER_SECRET`. Without a secret it runs unauthenticated only
on a loopback address.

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
