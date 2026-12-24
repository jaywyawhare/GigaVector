# Usage Guide

## Getting Started

### Installation

**Python (from PyPI):**
```bash
pip install gigavector
```

**Python (from source):**
```bash
cd python
pip install .
```

**C Library (from source):**
```bash
# Using Make
make lib

# Using CMake
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

### Quick Start Example

**Python:**
```python
from gigavector import Database, DistanceType, IndexType

# Create a database
with Database.open("my_db.db", dimension=128, index=IndexType.HNSW) as db:
    # Add a vector
    db.add_vector([0.1] * 128, metadata={"category": "A"}, id="doc-1")

    # Search
    results = db.search([0.1] * 128, k=5, distance=DistanceType.EUCLIDEAN)
    for hit in results:
        print(hit.point_id, hit.distance, hit.vector.metadata)
```

**C:**
```c
#include "gigavector.h"

// Create database
GV_Database *db = db_open("my_db.db", 128, GV_INDEX_TYPE_HNSW);

// Add vector
float data[128];
for (int i = 0; i < 128; i++) data[i] = 0.1f;
db_add_vector_with_metadata(db, data, 128, "id", "1");

// Search
float query[128];
for (int i = 0; i < 128; i++) query[i] = 0.1f;
GV_SearchResult results[5];
int found = db_search(db, query, 5, results, GV_DISTANCE_EUCLIDEAN);

// Process results
for (int i = 0; i < found; i++) {
    printf("Distance: %f\n", results[i].distance);
}

db_close(db);
```

## Choosing the Right Index

GigaVector supports multiple index types. Choose based on your requirements:

| Index Type | Best For | Dataset Size | Dimensions | Search Speed | Memory |
|------------|----------|--------------|------------|--------------|--------|
| **KD-Tree** | Exact search, small datasets | < 1M | < 100 | Fast (small) | Low |
| **HNSW** | General purpose, large datasets | 1K - 1B+ | Any | Very Fast | Medium |
| **IVFPQ** | Very large datasets, memory constrained | 100K+ | 64+ | Fast | Very Low |
| **Sparse** | Sparse vectors, text embeddings | Any | High (sparse) | Fast | Low |
| **Flat** | Exact brute-force search, ground truth | Small | Any | Linear in N | Full vectors |
| **IVFFlat** | Inverted lists over full-precision vectors (needs training) | Medium to large | Any | Fast | Full vectors + centroids |
| **PQ** | Product quantization without coarse lists, ADC search (needs training) | Medium | Divisible by `m` | Linear scan of codes | Very Low |
| **LSH** | Approximate search with E2LSH hash tables | Medium to large | Any | Fast | Medium (hash tables) |
| **IVFSQ8** | IVF with 8-bit scalar-quantized lists, optional exact rerank (needs training) | Large | Any | Fast | Low |
| **IVFTurboQuant** | IVF with TurboQuant-compressed lists, optional exact rerank (needs training) | Large | Any | Fast | Very Low |
| **DiskANN** | On-disk Vamana graph with in-memory PQ navigation | Larger than RAM | Any | Fast | Low (graph and vectors on disk) |
| **IVFDisk** | IVF head in RAM, posting lists on disk per centroid (needs training) | Larger than RAM | Any | Fast | Low (lists on disk) |
| **RaBitQ** | IVF lists with 1-bit RaBitQ residual codes, unbiased distance estimate, exact rerank | Medium to large | Any | Fast | Low (codes) + float vectors for rerank |

**Quick Decision Guide:**
- **Small dataset (< 100K vectors) and need exact results?** -> KD-Tree
- **Large dataset and need fast approximate search?** -> HNSW
- **Very large dataset and memory is critical?** -> IVFPQ
- **Sparse vectors (most dimensions are zero)?** -> Sparse Index
- **Dataset larger than RAM?** -> DiskANN or IVFDisk

See the [Performance Tuning Guide](performance.md) for detailed recommendations.

## Python Usage

### Creating a Database

```python
from gigavector import Database, IndexType

# In-memory database
db = Database.open(None, dimension=128, index=IndexType.HNSW)

db.close()

# Auto-select index type
db = Database.open_auto(None, dimension=128, expected_count=1000000)
db.close()

# Memory-mapped read-only database: the snapshot written by save()
with Database.open("snapshot.db", dimension=128, index=IndexType.HNSW) as writer:
    writer.add_vector([0.1] * 128)
    writer.save()
with Database.open_mmap("snapshot.db", dimension=128, index=IndexType.HNSW) as reader:
    reader.search([0.1] * 128, k=1)

# Persistent database
db = Database.open("data.db", dimension=128, index=IndexType.HNSW)
```

A path can be open in only one handle at a time, in this process or any other; a second open of the
same path raises. Close the first handle before reopening, or share one `Database` between threads
(it is thread-safe). `DatabasePool` does this for asyncio code.

### Adding Vectors

```python
import random

# Simple vector; the slot it was stored at comes back
slot = db.add_vector([0.1] * 128)

# With metadata and an id to find it by
db.add_vector([0.2] * 128, metadata={"category": "electronics", "price": 99.99}, id="p-123")

# Batch insertion, with metadata and ids if you have them
vectors = [[random.random() for _ in range(128)] for _ in range(1000)]
db.add_vectors(vectors, metadata=[{"price": i} for i in range(1000)], ids=[f"p{i}" for i in range(1000)])
```

### Searching

```python
from gigavector import DistanceType

# Basic search
results = db.search([0.1] * 128, k=10, distance=DistanceType.EUCLIDEAN)

# Filtered search
results = db.search(
    [0.1] * 128, k=10,
    filter_metadata=("category", "electronics")
)

# Advanced filter expression
results = db.search_with_filter_expr(
    [0.1] * 128, k=10,
    filter_expr='category == "electronics" AND price >= 50'
)

# Range search (find all within radius)
results = db.range_search(
    [0.1] * 128, radius=0.5, max_results=100
)

# Batch search
queries = [[random.random() for _ in range(128)] for _ in range(10)]
all_results = db.search_batch(queries, k=5)
```

### Managing Data

```python
# Read, replace, update and delete by id
print(db.get("p-123").metadata)
db.upsert("p-123", [0.3] * 128, metadata={"category": "electronics", "price": 89.99})
db.update_vector("p-123", [0.2] * 128)
db.update_metadata("p-123", {"price": 149.99, "updated": True})
db.delete("p-123")

# The same calls take a slot instead of an id
db.update_metadata(slot, {"note": "first"})
db.delete(slot)

# Write a snapshot to the database's own file, or a copy to another
db.save()
db.save("copy.db")
db.close()
```

### Configuration

```python
from gigavector import HNSWConfig, IVFPQConfig

# HNSW with custom config
hnsw_config = HNSWConfig(
    M=32,
    ef_construction=200,
    ef_search=50,
    use_binary_quant=True
)
db = Database.open(None, 128, IndexType.HNSW, hnsw_config=hnsw_config)

# IVFPQ with custom config
ivfpq_config = IVFPQConfig(
    nlist=256,
    m=16,
    nprobe=16,
    default_rerank=32
)
db = Database.open(None, 128, IndexType.IVFPQ, ivfpq_config=ivfpq_config)
db.train_ivfpq(vectors)  # Must train before use
```

### Resource Management

```python
# Context manager (recommended)
with Database.open("db.db", 128) as db:
    db.add_vector([0.1] * 128)
    # Automatically closed on exit

# Resource limits
db = Database.open("db.db", 128)
db.set_resource_limits(
    max_memory_bytes=1024 * 1024 * 1024,  # 1GB
    max_vectors=1000000,
    max_concurrent_operations=100
)
```

### Monitoring and Statistics

```python
# Basic statistics
stats = db.get_stats()
print(f"Total inserts: {stats.total_inserts}")
print(f"Total queries: {stats.total_queries}")

# Detailed statistics
detailed = db.get_detailed_stats()
print(f"QPS: {detailed['queries_per_second']}")
print(f"Memory: {detailed['memory']['total_bytes'] / 1024 / 1024:.2f} MB")
print(f"Recall: {detailed['recall']['avg_recall']:.2%}")

# Health check - returns 0 (healthy), -1 (degraded), or -2 (unhealthy)
health = db.health_check()
```

## C API Usage

### Basic Operations

```c
#include "gigavector.h"
#include <stdio.h>
#include <stdlib.h>

int main() {
    // Create database
    GV_Database *db = db_open("example.db", 128, GV_INDEX_TYPE_HNSW);
    if (!db) {
        fprintf(stderr, "Failed to create database\n");
        return 1;
    }

    // Add vector
    float data[128];
    for (int i = 0; i < 128; i++) {
        data[i] = (float)rand() / RAND_MAX;
    }

    int rc = db_add_vector_with_metadata(
        db, data, 128, "id", "1"
    );
    if (rc != 0) {
        fprintf(stderr, "Failed to add vector\n");
        db_close(db);
        return 1;
    }

    // Search
    float query[128];
    for (int i = 0; i < 128; i++) {
        query[i] = (float)rand() / RAND_MAX;
    }

    GV_SearchResult results[10];
    int found = db_search(
        db, query, 10, results, GV_DISTANCE_EUCLIDEAN
    );

    if (found > 0) {
        printf("Found %d results:\n", found);
        for (int i = 0; i < found; i++) {
            printf("  Distance: %f\n", results[i].distance);
        }
        gv_search_results_free(results, (size_t)found);
    }

    // Save and close
    if (db_save(db, "example.db") != 0) {
        fprintf(stderr, "Failed to save database\n");
    }
    db_close(db);
    return 0;
}
```

### Error Handling

```c
GV_Database *db = db_open("db.db", 128, GV_INDEX_TYPE_HNSW);
if (!db) {
    fprintf(stderr, "db_open: %s\n", gv_last_error());   // core/log.h
    return 1;
}

int rc = db_add_vector(db, data, 128);
if (rc != 0) {
    // Handle error
    fprintf(stderr, "Failed to add vector\n");
    db_close(db);
    return 1;
}
```

### Memory Management

```c
// Input vectors and metadata are copied on add; free your buffers any time.
// Search results hold copies of the matched vectors: release them with
// gv_search_results_free(results, found). The results array stays yours.
gv_search_results_free(results, (size_t)found);

// Always close the database when done
db_close(db);
```

### Configuration

```c
// HNSW configuration
GV_HNSWConfig hnsw_config = {
    .M = 32,
    .efConstruction = 200,
    .efSearch = 50,
    .use_binary_quant = 1,
    .quant_rerank = 20
};

GV_Database *db = db_open_with_hnsw_config(
    "db.db", 128, GV_INDEX_TYPE_HNSW, &hnsw_config
);

// IVFPQ configuration
GV_IVFPQConfig ivfpq_config = {
    .nlist = 256,
    .m = 16,
    .nbits = 8,
    .nprobe = 16,
    .default_rerank = 32
};

GV_Database *db_ivfpq = db_open_with_ivfpq_config(
    "ivfpq.db", 128, GV_INDEX_TYPE_IVFPQ, &ivfpq_config
);

// Train IVFPQ
float training_data[1000 * 128];
// ... populate training data ...
db_ivfpq_train(db_ivfpq, training_data, 1000, 128);
```

## HTTP REST Server

With Docker, `GV_API_KEY=... docker compose up --build` builds the server and runs it on port 8080; see
[Deployment](deployment.md#docker).

Start GigaVector as an HTTP server for language-agnostic access.

### Starting the Server

**C:**
```c
#include "api/server.h"

GV_Database *db = db_open("vectors.db", 128, GV_INDEX_TYPE_HNSW);

GV_ServerConfig config;
server_config_init(&config);
config.port = 6969;
config.enable_cors = 1;
config.api_key = getenv("GV_API_KEY");  // without a key only /health, /livez, /readyz answer

GV_Server *server = server_create(db, &config);
server_start(server);

// Server runs until stopped
server_stop(server);
server_destroy(server);
db_close(db);
```

**Python (with dashboard):**
```python
from gigavector import Database, IndexType, serve_with_dashboard

db = Database.open(None, dimension=128, index=IndexType.HNSW)
server = serve_with_dashboard(db, port=6969)
print(server.login_url)   # http://127.0.0.1:6969/dashboard#token=...
server.stop()              # or server.wait() to serve until Ctrl+C
db.close()
```

### API Examples

The C server needs the API key on every route except `/health`, `/livez` and
`/readyz`, sent as `X-API-Key: <key>` or `Authorization: Bearer <key>`. The
Python dashboard server takes `Authorization: Bearer <token>` (its `auth_token`,
else `GV_DASHBOARD_TOKEN`, else a random token printed at start).

**Health check:**
```bash
curl http://localhost:6969/health
```

**Add vector:**
```bash
curl -X POST http://localhost:6969/vectors \
  -H "Authorization: Bearer $GV_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"data": [0.1, 0.2, ...], "metadata": {"id": "1"}}'
```

**Search:**
```bash
curl -X POST http://localhost:6969/search \
  -H "Authorization: Bearer $GV_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"query": [0.1, 0.2, ...], "k": 10, "distance": "cosine"}'
```

**Get stats:**
```bash
curl -H "Authorization: Bearer $GV_API_KEY" http://localhost:6969/stats
```

**Dashboard info:**
```bash
curl -H "Authorization: Bearer $GV_DASHBOARD_TOKEN" http://localhost:6969/api/dashboard/info
```

On the C server, `POST /vectors` also takes a batch as `{"vectors": [{"data": [...], "metadata": {...}}, ...]}`.
Wherever it takes a vector, it also takes the vector's little-endian float32 values as padded base64 text, which is
several times faster to send and read than an array of numbers:
`base64.b64encode(np.asarray(v, "<f4").tobytes()).decode()` in Python. Answers hold arrays.
`POST /search` defaults to `k` 10 and `euclidean`; `distance` is one of
`euclidean`, `cosine`, `dot_product`, `manhattan`, `hamming`, `jaccard`. The C
server takes an optional `filter` as a filter-expression string or an object of
field/value pairs; the dashboard server takes `{"key": ..., "value": ...}`.

### Web Dashboard

GigaVector ships a built-in web dashboard with a dark theme. It is a pure-Python
feature - no libmicrohttpd or other C HTTP library is needed.

**Dashboard views:**
- **Overview** -- live metrics: vector count, dimension, index type, QPS, health status (auto-refreshes every 2 s)
- **Vectors** -- browse vectors by ID, add new vectors with metadata, delete
- **Search** -- k-NN search form with distance metric selector and results table
- **Visualize** -- vector space visualization
- **Monitoring** -- real-time performance monitoring and metrics
- **Import** -- bulk import vectors from files
- **SQL** -- SQL query interface for structured queries
- **Namespaces** -- manage logical namespace partitions
- **Graph** -- graph database browser and query interface
- **Console** -- raw REST API console with method dropdown, URL, body, and syntax-highlighted JSON response
- **Backups** -- create and manage database backups
- **Cluster** -- cluster topology and node management

Use `serve_with_dashboard()` (shown above) or the `DashboardServer` class directly.

---

## CLI Tools

GigaVector includes command-line tools for database management.

### gvbackup - Create backups

```bash
# Basic backup (verified after writing unless --no-verify)
gvbackup --source mydb.db --dest backup.gvb

# Compressed and encrypted backup
gvbackup -s mydb.db -d backup.gvb --compress --encrypt mypassword
```

Options: `-s/--source` and `-d/--dest` (required), `-c/--compress`,
`-e/--encrypt <password>`, `-n/--no-verify`, `-v/--verbose`.

### gvrestore - Restore from backup

```bash
# Restore to new database (checksum verified unless --no-verify)
gvrestore --source backup.gvb --dest restored.db

# Encrypted backup, overwrite an existing destination
gvrestore -s backup.gvb -d restored.db --key mypassword --force
```

Options: `-s/--source` and `-d/--dest` (required), `-k/--key <password>`,
`-f/--force`, `-n/--no-verify`, `-v/--verbose`.

### gvinspect - Inspect database

```bash
# Show database info
gvinspect mydb.db

# Output:
# GigaVector Database
#   Vectors: 1234567
#   Dimension: 128
#   Index Type: HNSW
```

Options: `-s/--stats` (memory usage and data size), `-v/--verify` (runs
`db_health_check`, or checks a `.gvb` backup), `-j/--json`. Files ending in
`.gvb` (or starting with the `GVBAK` magic) are inspected as backups.

---

## Graph Database and Knowledge Graph

GigaVector includes a property graph database and a knowledge graph layer that integrates vector embeddings with graph structure.

### Building a Graph

```python
from gigavector import GraphDB

g = GraphDB()          # held in memory; save() writes a file
alice = g.add_node("Person")
bob = g.add_node("Person")
g.set_node_prop(alice, "name", "Alice")
g.set_node_prop(bob, "name", "Bob")

g.add_edge(alice, bob, "KNOWS", weight=1.0)

# Traverse and analyze
visited = g.bfs(alice, max_depth=3)
path = g.shortest_path(alice, bob)
ranks = g.pagerank_all()
communities = g.louvain()
similar = g.most_similar(alice, k=5)

# Persist
g.save("social.gvgr")
```

### Knowledge Graph with Embeddings

```python
from gigavector import KnowledgeGraph, KGConfig

kg = KnowledgeGraph(KGConfig(embedding_dimension=128))

# Add entities with embeddings
e1 = kg.add_entity("Alice", "Person", embedding=[0.1] * 128)
e2 = kg.add_entity("Anthropic", "Company", embedding=[0.2] * 128)
kg.add_relation(e1, "works_at", e2)

# SPO triple queries (None = wildcard)
triples = kg.query_triples(predicate="works_at")

# Semantic search over entity embeddings
results = kg.search_similar([0.15] * 128, k=5)

# Entity resolution and link prediction
resolved = kg.resolve_entity("Alice Smith", "Person", embedding=[0.1] * 128)
predictions = kg.predict_links(e1, k=5)

# Cypher: entity types are labels, predicates are relationship types
for row in kg.cypher("MATCH (p:Person)-[:works_at]->(c:Company) RETURN p.name AS person, c.name AS company"):
    print(row["person"], row["company"])

# Every GraphDB algorithm over the same graph
centrality = kg.graph.betweenness_centrality()
```

```c
// C API equivalent
GV_GraphDB *g = graph_create(NULL);
uint64_t n1 = graph_add_node(g, "Person");
uint64_t n2 = graph_add_node(g, "Person");
graph_add_edge(g, n1, n2, "KNOWS", 1.0f);

GV_GraphPath path;
graph_shortest_path(g, n1, n2, &path);
graph_free_path(&path);
graph_destroy(g);
```

---

For best practices on resource management, error handling, and batch operations, see the [Python Bindings Guide](python_bindings.md) and [C API Guide](c_api_guide.md). For troubleshooting, see [Troubleshooting](troubleshooting.md).

## Graph Durability and Transactions

```python
from gigavector import GraphDB, KnowledgeGraph

g = GraphDB()
g.wal_attach("social.gvgr")     # fsync'd op-log at social.gvgr.wal
a = g.add_node("Person")
g.save("social.gvgr")           # checkpoint: truncates the WAL

kg = KnowledgeGraph()
kg.wal_attach("kg.gvkg")        # same durability story for entities/relations/props
```

After a crash, `GraphDB.load(path)` / `KnowledgeGraph.load(path)` replay the
WAL over the last saved snapshot automatically.

### Atomic write batches

Staged write transactions apply all-or-nothing and hit the WAL with one fsync:

```c
GV_GraphWriteTxn *t = graph_write_txn_begin(g);
uint64_t a = graph_write_txn_add_node(t, "Person");
uint64_t b = graph_write_txn_add_node(t, "Person");
graph_write_txn_add_edge(t, a, b, "KNOWS", 1.0f);  /* staged nodes OK */
graph_write_txn_commit(t);                         /* or abort() */
```

### Multi-hop retrieval (GraphRAG-style)

```python
entity_id = kg.add_entity("Alice", "Person")
triples = kg.expand_context(seeds=[entity_id], radius=2)
```

Returns every triple whose subject/object is within `radius` hops of any seed,
deduplicated - use it to enrich RAG answers with structured facts around the
entities your vector hits mention.
