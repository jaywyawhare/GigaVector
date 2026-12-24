# Troubleshooting

## Quick Diagnosis

```c
GV_DetailedStats stats;
if (db_get_detailed_stats(db, &stats) == 0) {
    printf("Health: %s\n",
           stats.health_status == 0 ? "Healthy" :
           stats.health_status == -1 ? "Degraded" : "Unhealthy");
    printf("Memory: %.2f GB\n", stats.memory.total_bytes / 1e9);
    printf("Deleted Ratio: %.2f%%\n", stats.deleted_ratio * 100);
    db_free_detailed_stats(&stats);
}
```

| Symptom | Likely Cause | Quick Fix |
|---------|--------------|-----------|
| High memory usage | Large dataset, high M/ef | Reduce HNSW parameters |
| Slow queries | High efSearch, no SIMD | Lower efSearch, check SIMD |
| Low recall | Index not tuned | Increase efSearch, efConstruction, M |
| WAL growing large | Infrequent snapshots | Take more snapshots |
| Crashes on insert | Memory limit exceeded | Increase limits or reduce dataset |

---

## Build and Installation Issues

### Compilation Errors

**"undefined reference to `pthread_*`"** -- Add `-pthread` flag:
```bash
gcc -o app app.c -Lbuild/lib -lGigaVector -lm -pthread
```

**"curl/curl.h: No such file or directory"** -- Install libcurl headers:
```bash
sudo apt-get install libcurl4-openssl-dev   # Debian/Ubuntu
sudo dnf install libcurl-devel              # RHEL/Fedora
brew install curl                           # macOS
```

**SIMD compilation errors** -- The default `GV_SIMD=portable` build needs only SSE4.2; AVX2 and AVX-512 kernels are compiled per function and chosen at runtime. To build for the local CPU only:
```bash
make clean && make GV_SIMD=native lib
```

**"Illegal instruction" on another machine** -- The library was built with `GV_SIMD=native` (or `avx2`) on a newer CPU. Rebuild with the default `GV_SIMD=portable`.

**"is already open (another handle or process holds it)"** -- A path can be open in only one handle at a time. Close the other handle, or share one handle (in Python, `DatabasePool` shares one `Database`).

### Library Not Found at Runtime

```bash
export LD_LIBRARY_PATH=/path/to/gigavector/build/lib:$LD_LIBRARY_PATH
# Or install system-wide:
sudo cp build/lib/libGigaVector.so /usr/local/lib/ && sudo ldconfig
```

### Python Import Error

```bash
cd python && pip install .
```

---

## Runtime Errors

### Database Open Failures

`db_open` returns NULL and `gv_last_error()` (`core/log.h`) says why; Python raises `DatabaseOpenError` with the
same text. Set `GV_LOG_STDERR=1` to print every logged error. Common reasons:

- The file holds another dimension or index type than the one asked for
- Another handle or process has the path open
- The snapshot or the write-ahead log is damaged
- The directory is not writable, or the disk is full

### Vector Insert Failures

- Check memory limits: increase `max_memory_bytes`
- Check vector count: increase `max_vectors`
- Validate vector data for NaN/Inf before insertion

---

## Performance Tuning

### Slow Queries / Low Recall

These share the same knobs. Turning them up improves recall at the cost of speed; turning them down does the reverse.

```c
GV_HNSWConfig config = {
    .M = 64,               // default 16; higher = better recall, more memory
    .efConstruction = 400, // default 200; higher = better graph quality
    .efSearch = 200        // default 50; higher = better recall, slower search
};
```

Other levers:
- **SIMD:** the default build dispatches AVX2/AVX-512 kernels at runtime; `make GV_SIMD=native lib` also tunes the rest of the code for the build CPU
- **Cosine normalization:** `db_set_cosine_normalized(db, 1);` avoids redundant normalization per query
- **Use IVFPQ for large datasets:** `index_suggest(dimension, expected_count)` picks an appropriate index
- **Retrain IVFPQ with more clusters** if recall is still low (e.g. `nlist = 512` in `GV_IVFPQConfig`)

### High Memory Usage

1. **Reduce M / efConstruction** (see above)
2. **Enable scalar quantization** (4 bytes -> 1 byte per component, ~75% reduction)
3. **Set a hard limit:**
   ```c
   GV_ResourceLimits limits = {
       .max_memory_bytes = 8ULL * 1024 * 1024 * 1024  // 8 GB
   };
   db_set_resource_limits(db, &limits);
   ```
4. **Use memory-mapped files:**
   ```c
   GV_Database *db = db_open_mmap("db.gvdb", dimension, index_type);
   ```

---

## Data Integrity

### Corrupted Database / WAL

Restore from the most recent snapshot:
```bash
cp backup/snapshot_20240115.gvdb db.gvdb
# WAL replays automatically on next open
```

If only the WAL is corrupt and no snapshot exists, removing it is the last resort (data since last snapshot is lost):
```bash
rm db.gvdb.wal
```

### Missing Vectors

- WAL should replay automatically on open -- verify the WAL file exists and is readable
- Always check return values from `db_add_vector`; a non-zero return means the insert failed

---

## LLM and Network Issues

| Problem | Fix |
|---------|-----|
| `OPENAI_API_KEY` not set / invalid | Set env var; OpenAI keys start with `sk-` |
| Request timeout | Increase `config.timeout_seconds` (default 30) |
| Retry on transient failure | Use exponential backoff: `sleep(1 << retry_count)` |
| Response parse error | Request `"json_object"` format; verify model supports JSON mode |
| SSL certificate error | `sudo apt-get install ca-certificates`, or point `SSL_CERT_FILE` at a CA bundle |
| Connection failure behind proxy | Set `https_proxy=http://proxy:port` in the environment |

**Memory leak note:** Always call `llm_response_free(&response)` after using an LLM response, and `db_close(db)` when done with a database.
