# GigaVector

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jaywyawhare/GigaVector/master/assets/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/jaywyawhare/GigaVector/master/assets/banner-light.svg">
    <img alt="GigaVector: find the one in a billion. Vector database in C." src="https://raw.githubusercontent.com/jaywyawhare/GigaVector/master/assets/banner-dark.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <a href="https://pepy.tech/projects/gigavector">
    <img src="https://static.pepy.tech/personalized-badge/gigavector?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads" alt="PyPI Downloads" />
  </a>
</p>

GigaVector is a vector database that runs inside your Python process. Vector search, metadata filters,
full-text search, a property graph and durable storage come in one package, with no server to run.

## Installation

```bash
pip install gigavector
```

| Platform | Wheel |
|----------|-------|
| Linux x86_64 | glibc 2.28 or newer (`manylinux_2_28`), and Alpine (`musllinux_1_2`) |
| macOS on Apple silicon | macOS 11 or newer |
| Windows x64 | yes |

Other platforms, among them Linux on ARM and Intel Macs, build from the source package, which needs GCC or
Clang, `make`, and the headers of libcurl, OpenSSL 3 and zlib. On Windows a source build needs
[MSYS2](https://www.msys2.org/) with the MinGW-w64 `gcc`, `cmake` and `make` packages.

Wheels include HTTP (for S3 and AI providers) and TLS. They do not include the REST `Server`, which needs
libmicrohttpd at build time. `gigavector.build_features()` lists what the loaded library has.

Python 3.9 or newer; the only dependency is `cffi`. NumPy, pandas and Arrow are optional.

## Quick start

```python
from gigavector import Database, DistanceType, IndexType

with Database.open("quickstart.db", dimension=4, index=IndexType.HNSW) as db:
    db.add_vector([0.1, 0.2, 0.3, 0.4], metadata={"category": "a", "price": 10}, id="apple")
    db.add_vector([0.9, 0.1, 0.0, 0.2], metadata={"category": "b", "price": 25}, id="brick")

    for hit in db.search([0.1, 0.2, 0.3, 0.5], k=2, distance=DistanceType.COSINE):
        print(hit.point_id, round(hit.distance, 4), hit.vector.metadata)
```

Every write is in the write-ahead log when the call returns, so nothing is lost if the process dies.
`db.save()` writes a snapshot, which makes the next open faster.

## Rows and ids

A row is a vector, optional metadata and an optional string id. Rows also have a slot, a small integer
that `add_vector` returns and `hit.id` holds. Slots can change when the database is compacted; ids do not.

```python
db = Database.open(None, dimension=3, index=IndexType.HNSW)   # None keeps it in memory

slot = db.add_vector([1.0, 2.0, 3.0], metadata={"color": "red"}, id="doc-1")
db.upsert("doc-1", [1.0, 2.0, 4.0], metadata={"color": "blue"})   # insert or replace

record = db.get("doc-1")
print(record.vector, record.metadata["color"])

db.update_metadata("doc-1", {"color": "green"})
db.delete("doc-1")            # True, or False when there is no such row
```

- Adding an id that is in use raises `DuplicateIdError`. The id is stored in the metadata as `chunk_id`.
- Metadata values may be strings, numbers or booleans. They are stored and returned as text, and filters
  compare them as numbers where both sides are numeric.
- The index types `IVFPQ`, `IVFFLAT`, `IVFSQ8`, `IVFTURBOQUANT`, `PQ` and `SPARSE` keep no readable copy of
  a row: `get` and metadata updates raise, while search, upsert and delete work.

### Many rows at once

```python
rows = [[i * 0.01, 1.0, 0.0] for i in range(1000)]
db.add_vectors(rows, metadata=[{"part": i % 10} for i in range(1000)], ids=[f"r{i}" for i in range(1000)])
db.add_vectors(rows, metadata={"part": [i % 10 for i in range(1000)]})   # one column per key
db.upsert_vectors(["r0", "r1"], [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
```

If the database refuses some rows, for instance one with NaN, the others are added and `BatchError` names
the refused ones in `indices` and `statuses`.

`vectors` may be a NumPy array. `add_table` takes an Arrow table, a Polars or pandas data frame (pandas
needs `pyarrow`), a DuckDB result, or a dict of columns, without a Python loop over the rows:

```python
db.add_table({"vector": rows, "name": [f"t{i}" for i in range(1000)], "part": [i % 10 for i in range(1000)]},
             id_column="name")
```

`import_jsonl` and `import_csv` load files and report what they did:

```python
import json

with open("rows.jsonl", "w") as f:
    for i in range(3):
        f.write(json.dumps({"id": f"j{i}", "vector": [i, 0, 0], "metadata": {"year": 2020 + i}}) + "\n")

report = db.import_jsonl("rows.jsonl")
print(report.imported, report.skipped, report.errors)
```

## Search

```python
query = [0.5, 1.0, 0.0]

db.search(query, k=5)                                                     # Euclidean by default
db.search(query, k=5, distance=DistanceType.COSINE)
db.search(query, k=5, filter_metadata=("part", "3"))                      # one key
db.search_with_filter_expr(query, k=5, filter_expr='part >= 3 AND part != 7')
db.range_search(query, radius=0.1, max_results=100)
db.search_batch([query, [0.0, 0.0, 1.0]], k=5)                            # one list of hits per query
```

A `SearchHit` has `distance` (smaller is closer), `vector.data`, `vector.metadata`, `point_id` and `id`, the
slot. Metrics: Euclidean, cosine, dot product, Manhattan, Hamming and Jaccard.

### Ranking in stages

```python
from gigavector import Pipeline

with Pipeline(db) as pipeline:
    pipeline.add_ann(100).add_filter({"part": {"$gte": 3}}).add_expression("0.9 * _score + 0.1 * part", 20).add_mmr(5)
    for result in pipeline.execute(query, 5):
        print(result.index, result.score)
```

`add_callback(lambda index, score: ...)` rescores with your own function.

## Index types

| Type | Search | Notes |
|------|--------|-------|
| `HNSW` | approximate | The usual choice |
| `FLAT`, `KDTREE` | exact | Small or low-dimensional data |
| `IVFFLAT`, `IVFSQ8`, `IVFPQ`, `IVFTURBOQUANT`, `PQ` | approximate | Compressed lists; train first |
| `DISKANN`, `IVFDISK` | approximate | Larger than memory; need a path. IVFDISK trains first |
| `LSH`, `RABITQ` | approximate | Hashes, or 1-bit codes with exact rerank |
| `SPARSE` | exact | Sparse vectors, through `add_sparse_vector` and `search_sparse` |

`Database.open` takes a config object for each type (`HNSWConfig`, `IVFFlatConfig` and so on). Trained types
need sample vectors before the first insert:

```python
import random

from gigavector import IVFFlatConfig, SearchParams

sample = [[random.random() for _ in range(16)] for _ in range(1000)]
ivf = Database.open("ivf.db", dimension=16, index=IndexType.IVFFLAT, ivfflat_config=IVFFlatConfig(nlist=16, nprobe=4))
ivf.train_ivfflat(sample)
ivf.save()        # training is not in the write-ahead log, so save it before relying on a crash
ivf.add_vectors(sample)
ivf.search_with_params(sample[0], k=5, params=SearchParams(nprobe=16))
ivf.close()
```

## Errors

A refused open says why:

```python
from gigavector import DatabaseOpenError

try:
    Database.open("quickstart.db", dimension=8, index=IndexType.HNSW)
except DatabaseOpenError as error:
    print(error)
```

`GigaVectorError` is the base class and a `RuntimeError`. Wrong arguments raise `ValueError`.

## Search without loading: the cold index

A `ColdIndex` stays in an object store, on S3 or in a directory, and a query reads only the parts it needs.
It searches by vector, by text, or by both, with filters on typed attributes.

```python
from gigavector import ColdIndex, ObjectStore

store = ObjectStore.local("objects")      # or ObjectStore.s3("my-bucket", region="eu-west-1")
index = ColdIndex.create(store, "articles", dimension=2, metric=DistanceType.COSINE)

def batches():
    for start in range(0, 1000, 100):
        ids = list(range(start, start + 100))
        yield (ids, [[i, 1000 - i] for i in ids], [{"year": 2000 + i % 25, "tags": ["news"]} for i in ids],
               [f"story number {i}" for i in ids])

index.build(batches())
index.add([5000], [[1.0, 1.0]], [{"year": 2024}], ["a late story"])       # searchable at once

hits = index.search([500, 500], k=3, text="story", filter="year >= 2020")
for hit in hits:
    print(hit.id, hit.score, hit.distance)
print(hits.stats.gets, "reads,", hits.stats.bytes_fetched, "bytes")
index.compact()
index.close()

ColdIndex.open(store, "articles", cache_dir="cache").close()
```

Row ids are integers. S3 credentials come from arguments or the usual `AWS_*` variables.

## Graphs

```python
from gigavector import GraphDB, KGConfig, KnowledgeGraph

graph = GraphDB()
a, b, c = (graph.add_node("Page") for _ in range(3))
for source, target in ((a, b), (b, c), (c, a)):
    graph.add_edge(source, target, "LINKS")
print(graph.pagerank_all())
print(graph.louvain(), graph.shortest_path(a, c).node_ids)

kg = KnowledgeGraph(KGConfig(embedding_dimension=4))
ann = kg.add_entity("Ann", "Person", embedding=[1.0, 0.0, 0.0, 0.0])
acme = kg.add_entity("Acme", "Company", embedding=[0.0, 1.0, 0.0, 0.0])
kg.add_relation(ann, "WORKS_AT", acme)
for row in kg.cypher("MATCH (p:Person)-[:WORKS_AT]->(c) WHERE p.name = $name RETURN p.name, c.name", name="Ann"):
    print(row)
print(kg.graph.degree_centrality())
```

`GraphDB` and `KnowledgeGraph.graph` share about 30 algorithms: centrality, communities, paths, flow,
similarity and node embeddings.

## Text and hybrid search

```python
from gigavector import BM25Index, HybridConfig, HybridSearcher

texts = ["machine learning", "vector databases", "vector search algorithms"]
docs = Database.open(None, dimension=3, index=IndexType.HNSW)
bm25 = BM25Index()
for i, text in enumerate(texts):
    slot = docs.add_vector([float(i), 1.0, 0.0])
    bm25.add_document(slot, text)

for result in bm25.search("vector search", k=10):
    print(texts[result.doc_id], result.score)

hybrid = HybridSearcher(docs, bm25, HybridConfig(vector_weight=0.7, text_weight=0.3))
for result in hybrid.search([1.0, 1.0, 0.0], "vector search", k=3):
    print(texts[result.vector_index], result.combined_score)
hybrid.close()
bm25.close()
docs.close()
```

## Backup

```python
from gigavector import BackupCompression, BackupOptions, backup_create, backup_restore, backup_verify

result = backup_create(db, "backup.gvb", BackupOptions(compression=BackupCompression.ZLIB))
print(result.vectors_processed, "rows")
assert backup_verify("backup.gvb").success
backup_restore("backup.gvb", "restored.db")
with Database.open("restored.db", dimension=3, index=IndexType.HNSW) as restored:
    assert restored.live_count == db.live_count
```

`BackupOptions(encryption_key="...")` encrypts the backup.

## Dashboard and servers

`serve_with_dashboard` starts a web dashboard in pure Python, which every wheel can run. Its token is
printed at start and required on every request.

```python
from gigavector import serve_with_dashboard

server = serve_with_dashboard(db, port=0)     # 0 picks a free port
print(server.login_url)
server.stop()
db.close()
```

`Server` runs the REST API of the C library, if `"microhttpd" in build_features()`. The repository also has a
[Dockerfile](https://github.com/jaywyawhare/GigaVector/blob/master/Dockerfile) for the stand-alone server.

## More

- [Python guide](https://github.com/jaywyawhare/GigaVector/blob/master/docs/python_bindings.md): transactions,
  asyncio, namespaces, expiry, authentication, named vectors
- [Usage guide](https://github.com/jaywyawhare/GigaVector/blob/master/docs/usage.md)
- [Performance](https://github.com/jaywyawhare/GigaVector/blob/master/docs/performance.md)
- [Keys for AI providers](https://github.com/jaywyawhare/GigaVector/blob/master/docs/api_keys_required.md)

## License

Licensed under the DBaJ-GPL (The "Don't Be A Jerk" General Public License). See [LICENCE](https://github.com/jaywyawhare/GigaVector/blob/master/LICENCE) for details.

## Links

- GitHub Repository: https://github.com/jaywyawhare/GigaVector
