# Python Bindings

The `gigavector` package calls the C library in process through [CFFI](https://cffi.readthedocs.io/), with no
server in between. Start with the [package README](../python/README.md): it covers installing, rows and
string ids, search, index types, the cold index, graphs and backups. This page covers the rest.

Every example on these pages runs as a test (`python/tests/test_docs.py`).

## Opening and closing

```python
from gigavector import Database, HNSWConfig, IndexType

with Database.open("bindings.db", dimension=8, index=IndexType.HNSW,
                   hnsw_config=HNSWConfig(M=32, ef_construction=200, ef_search=100)) as db:
    db.add_vector([0.1] * 8, id="first")

db = Database.open_auto(None, dimension=8, expected_count=100_000)   # picks the index type
print(db.index_type.name)
```

- A path can be open in one handle at a time, in this process or any other. Share one `Database` between
  threads: it is thread-safe, and C calls release the GIL.
- `close()` waits for calls on other threads to finish. Later calls raise `RuntimeError`.
  It also closes the transactions, engines, managers and servers made from the database, after their calls
  in flight; in the same way, closing an index, client or manager closes what was built on it. Calls on those
  other objects, such as `BM25Index` or `KnowledgeGraph`, are not waited for: finish them before closing.
- After `os.fork()`, only the parent process may use and close what it made; the child opens its own. Dropping
  the parent's objects in the child, or exiting, is safe.
- Writes to a database with a path are in its write-ahead log when they return. `save()` writes a snapshot.

## Errors

| Exception | When |
|-----------|------|
| `DatabaseOpenError` | The file cannot be opened; the message gives the reason, such as another dimension, a held lock or a damaged snapshot |
| `InvalidRowError`, `DuplicateIdError` | The database will never take this row: NaN, an empty id, an id in use |
| `BatchError` | Some rows of a batch were refused; `indices` and `statuses` say which |
| `TransactionConflict` | Another transaction committed a conflicting write first |
| `GigaVectorError` | Any other refusal by the C library; the base class of all but `TransactionConflict` |
| `ValueError`, `TypeError` | Arguments that cannot be right, such as a wrong dimension |

All but the last row are `RuntimeError`s, and the row errors are `ValueError`s too. To also see what the
C library logs, set `GV_LOG_STDERR=1` before importing.

A `RetryPolicy` repeats operations that may succeed later. Errors that cannot change are not repeated:

```python
from gigavector import RetryPolicy

patient = Database.open(None, dimension=8, retry_policy=RetryPolicy(max_retries=5, base_delay=0.05))
patient.close()
```

## Transactions

`Database.begin()` starts a snapshot-isolation transaction: reads see the database as it was at `begin()`
plus the transaction's own writes, and `commit()` applies every write or none.

```python
from gigavector import TransactionConflict

with db.begin() as txn:                    # commits here, or rolls back on an exception
    txn.add_vector([0.2] * 8)
    print(len(txn.search([0.2] * 8, k=5)))

txn = db.begin()
txn.delete(0)
try:
    txn.commit()
except TransactionConflict:
    pass                                   # start over with a new transaction
```

Transactions take plain vectors and slots, without metadata or string ids.

## asyncio

`AsyncDatabase` runs calls on a thread pool. `DatabasePool` limits how many tasks use one database at once.

```python
import asyncio

from gigavector import AsyncDatabase

async def main():
    async with await AsyncDatabase.async_open(None, dimension=8, index=IndexType.HNSW) as adb:
        await adb.add_vectors([[i * 0.1] * 8 for i in range(100)], ids=[f"a{i}" for i in range(100)])
        hits = await adb.search([0.5] * 8, k=3)
        print([hit.point_id for hit in hits], (await adb.get("a5")).vector)

asyncio.run(main())
```

## SQL

```python
from gigavector import SQLEngine

db.add_vector([0.3] * 8, metadata={"kind": "book"})
sql = SQLEngine(db)
result = sql.execute("SELECT * FROM vectors WHERE kind = 'book' LIMIT 5")
print(result.row_count, result.metadata_jsons)
sql.close()
```

## Text and hybrid search

```python
db.enable_text_search("body")           # index one metadata field, kept in step with the rows
db.add_vector([0.4] * 8, {"body": "the white whale", "lang": "en"}, id="doc-1")

db.search_text("whale", k=10, where={"lang": "en"})
db.search_text("white whale", phrase=True)
db.search_text("wha", prefix="last", fuzzy="auto")     # search as you type, with typing errors
db.search_hybrid([0.4] * 8, "whale", k=10)             # both rankings merged
print(db.highlight("doc-1", "whale"))                  # the white <em>whale</em>
```

Hits carry `id`, `index`, `score` and `metadata`. The setting is stored with the database, so it is only enabled once.

## Namespaces

Each namespace is a database of its own under one directory.

```python
from gigavector import NamespaceConfig, NamespaceManager

with NamespaceManager("tenants") as manager:
    tenant = manager.create(NamespaceConfig(name="tenant_a", dimension=8))
    tenant.add_vector([0.1] * 8)
    print(manager.list(), tenant.count)
```

## Several vectors per point

`NamedVectorStore` holds points with one vector per named field, such as a title and an image. It searches
one field at a time, exactly, and lives in memory with `save` and `load`.

```python
from gigavector import DistanceType, NamedVectorStore

store = NamedVectorStore()
store.add_field("title", 2)
store.add_field("image", 3, DistanceType.COSINE)
store.insert(0, {"title": [0.0, 1.0], "image": [1.0, 0.0, 0.0]})
store.insert(1, {"title": [5.0, 1.0]})
for hit in store.search("title", [0.0, 0.0], k=2):
    print(hit.point_id, hit.distance)
store.save("points.nv")
store.close()
```

## Expiry

```python
from gigavector import TTLConfig, TTLManager

slot = db.add_vector([0.4] * 8)
with TTLManager(TTLConfig(default_ttl_seconds=3600)) as ttl:
    ttl.set(slot, ttl_seconds=1800)
    print(ttl.get_remaining(slot), ttl.cleanup_expired(db))
```

## API keys and tokens

`AuthManager` makes and checks credentials for your own service. It does not guard a `Database`.

```python
from gigavector import AuthConfig, AuthManager, AuthResult, AuthType

with AuthManager(AuthConfig(auth_type=AuthType.API_KEY)) as auth:
    key, key_id = auth.generate_api_key("my application")
    result, identity = auth.authenticate(key)
    assert result == AuthResult.SUCCESS
```

`RBACManager` and `QuotaManager` are building blocks of the same kind: they answer whether a user may do
something, and your code asks them. The dashboard has one token with full access, so it has no roles or quotas.

`ConsistencyManager` is another: given a replica's lag and position, `allows()` says whether it is fresh
enough for a read.

## Dashboard

```python
from gigavector import serve_with_dashboard

server = serve_with_dashboard(db, port=0, data_dir="dashboard-data")
print(server.login_url)
server.stop()
```

Snapshots taken in the dashboard are backups under `data_dir/snapshots`. They hold every row with its id and
metadata, survive a restart, and restoring one replaces the rows of the database or collection. A request that
names an unknown collection in `X-Collection` gets a 404.

## REST server

<!-- not run: wheels have no libmicrohttpd -->
```python
from gigavector import Server, ServerConfig

with Server(db, ServerConfig(port=6969, api_key="change-me")) as server:
    server.start()
    input("Enter stops the server")
```

This is the C server, which needs a build with libmicrohttpd. Without an API key it answers only its health
routes.

## GPU

GPU search needs a source build with CUDA. No wheel has it.

<!-- not run: needs an NVIDIA GPU and a CUDA build -->
```python
from gigavector import GPUConfig, GPUContext, GPUIndex, GPUSearchParams, gpu_available

if gpu_available():
    with GPUContext(GPUConfig(device_id=0)) as context, GPUIndex(context, vectors=[[0.1] * 8] * 1000) as index:
        indices, distances = index.search([0.1] * 8, GPUSearchParams(k=10))
```

## AI providers

`LLM`, `EmbeddingService`, `AutoEmbedder`, `MemoryLayer` and `ContextGraph` call OpenAI, Anthropic or Google.
See [API keys](api_keys_required.md).

## Sharding, replication and clusters

`ShardManager`, `ReplicationManager` and `Cluster` wrap the C modules described in the
[architecture guide](architecture.md). They are for programs that run their own nodes.

```python
db.close()
```
