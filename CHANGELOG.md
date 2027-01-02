# Changelog

All notable changes to GigaVector are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project aims to follow [Semantic Versioning](https://semver.org/) once
it reaches 1.0. This file was introduced partway through development; for the full
commit-level history before it, see `git log`.

## [Unreleased]

### Durability on macOS

- Every sync of logs, snapshots, postings and directories now uses `F_FULLFSYNC` on macOS, so acknowledged writes
  survive a power loss there too. `fsync` left them in the cache of the drive. Synced writes take longer on macOS:
  batch rows, write from several threads or set `db_set_wal_sync_period_ms` where that matters. File systems that do
  not support `F_FULLFSYNC` still get `fsync`.

### Speed

- The IVF indexes choose their number of lists at training when `nlist` is 0, which is now the default: 4 * sqrt(training
  rows), between 64 and 1024. It was always 64. `nprobe` 0 now means sqrt(nlist) / 2 instead of 4. Searches over large
  databases get faster and find more; training and inserts take longer. Set `nlist` and `nprobe` to keep the old values.
- Batch inserts into the IVF indexes find the lists of their rows on all cores.
- One search of a large Flat index uses all cores when no other search is running, with the same results as before.
- DiskANN builds link each row once and skip repeated prune checks. Its node cache now covers graphs kept on disk.
- Filters with ranges, SQL conditions, Cypher lookups and counts, and REST listing by metadata read the metadata index
  instead of every row.
- K-d tree searches read the rows in order once the tree turns out not to rule many out, and always for other metrics
  than Euclidean.
- PQ codebooks train on all cores, and finding the nearest codeword uses AVX2 where the CPU has it. IVF-PQ and PQ
  indexes train and take inserts faster.
- IVF-SQ8 and IVF-TurboQuant score packed codes with integer kernels and tables.
- The server takes vectors as base64 float32 text wherever it takes arrays, and reads arrays faster. The Python REST
  client sends that form with `packed=True`.
- The server prints and parses number arrays itself, and uses epoll where the system has it.
- The Python client copies search results in one call. `hit.vector.data` is built when it is first read. Wheels carry
  compiled declarations, so importing the package is faster.
- A single write to an IVFDisk database syncs the log only. The postings are synced together at a save, at a close and
  after 512 writes; after a crash the log restores the rest.
- A DiskANN database keeps its graph in `<file>.diskann.index` and opens with it. The graph is built again when the file
  is missing, damaged or of other rows, and once more than a quarter of its rows were added or rewritten since the last
  build.

### Maintenance beside traffic

- `db_compact` copies the remaining rows and builds their index while reads and writes go on; only the final swap
  excludes them. It needs memory for that second copy. It now returns -1 when a compaction fails.
- `db_save` on HNSW and IVFDisk databases no longer holds writers back while it writes and syncs the snapshot. Other
  index types still do while they serialize.
- WAL format v8. A checkpoint seals the log as `<wal>.g<generation>` and removes it once the new snapshot is published,
  so a crash at any point keeps every acknowledged write. Older logs still replay; older builds refuse the new one.
- Compactions are logged, so recovery and replication followers repeat them. They used to leave a follower with other
  row numbers than its leader, and a database without a file lost its earlier log records.
- Replication followers no longer skip the rows written around a checkpoint of the leader. One that needs entries the
  leader dropped stops and reports it through `replication_needs_reseed`; `replication_follower_set_position` continues
  from a copy.
- A compaction builds the new text index beside the live one, and a snapshot of an HNSW or IVFDisk database writes the
  text of the rows it holds, so neither keeps writers out for it.
- `db_compact_soa_storage_locked` is gone; call `db_compact_now` without holding the lock.
- Replacing a row by id is one log record, so a crash leaves the old row or the new one, never both.
- A batch that fails on an IVFDisk database is taken out of the log; its rows used to come back after a crash.
- Restoring rows over a database while it compacted could delete the restored rows.
- A replication follower that crashed right after a compaction could repeat it and move rows to other ids.

### Index build

- HNSW links a large backlog in one bulk pass over overlapping clusters. The pass needs about 1.35 GB more memory per
  million rows; without that much free memory rows are linked one by one as before.
- Cosine databases search on 8-bit codes, as L2 databases do.
- A filter that passes few rows spread thinly over an HNSW database is answered by a scan of their 8-bit codes, since a
  walk between such rows misses some of them.
- Searches far less often miss a linked row while others are being linked beside it.

### Server

- REST has named collections, string ids, listing, filters on search and delete, batch, text and hybrid search,
  SQL, training and backups. `clients/openapi.json` describes every route; the JS, Python and Rust clients cover them.
- `GV_KEYS_FILE` gives each API key its own permissions and quotas per collection.
- `gvserver` compacts and checkpoints in the background, and runs one worker per CPU (4 to 64) unless `GV_THREADS` is set.
- `docker-compose.yml` requires an API key. `PUT /vectors/{index}` stores metadata. Many deleted rows no longer make
  `/health` answer 503.
- Lookups by string id are safe while compaction runs.

### Graph

- Graph snapshots (format v5) keep the label and weight of an edge beside each neighbour, so typed
  hops and weighted paths no longer look edges up. Shortest paths search from both ends. v4 and
  older files load; older builds refuse the new ones.
- Records read from a snapshot are dropped again once more than 65536 are held
  (`graph_set_record_limit`). Pointers from `graph_get_node` and `graph_get_edge` are therefore valid
  only until the next change to the graph, also one made by the same thread.
- Property scans, `graph_index_node_prop` and graph analytics read the snapshot in place instead of
  loading every record.
- Edges can carry the time they held and the time they were recorded: `graph_set_edge_interval`,
  `graph_get_neighbors_as_of` and `graph_bfs_as_of`.
- `kg_create_vector_index` and Cypher `CREATE VECTOR INDEX` index vectors held in an entity property.
  `ORDER BY vector_distance(n.p, $q) LIMIT k` after any MATCH uses the index, and
  `CALL db.index.vector.queryNodes(...)` starts a query from vector hits. The indexes are not saved.
- Cypher: `WITH` takes ORDER BY, SKIP, LIMIT and `*`; `SKIP` and `LIMIT` take expressions and
  parameters; `shortestPath`, `XOR`, `EXISTS { }`, pattern predicates, label tests, `*0..` and unbounded
  `*` work; queries may start with WITH or RETURN, and updates may be followed by RETURN.
- Cypher results that change: a relationship is used once per match; groups and DISTINCT go by node,
  not by name; aggregates skip null and give one row for no input; missing values sort last in
  ascending order; `DELETE r` removes the relationship; input after the end of a query is an error; a syntax
  error anywhere in a query that writes is found before anything is written.
- `graph_copy_node_prop`, `graph_copy_node_label`, `graph_copy_edge` and `graph_copy_edge_prop` return copies that
  stay valid while other threads write. The Python getters use them.
- Edges added before their target node are listed at the node once it exists, also when an older file lacks the entry.
- Float properties are stored with every digit; they used to keep six.
- Edges without an end time hold at `GV_GRAPH_TIME_MAX` too. `graph_astar` finds the cheapest path with any
  heuristic that never overestimates.
- Snapshots with records out of order or unknown edge labels are refused.
- Cypher integers are exact 64-bit numbers and overflow is an error; `%` on fractions gives a fraction; computed
  floats keep every digit. Conditions follow three-valued logic, so `NOT n.missing = 1` no longer matches.
  An undirected pattern takes a self-loop once. Text sorts before numbers.
- Cypher checks UNION column counts, vector index names and index statements to their end before it writes, and a
  failed allocation gives an error instead of a stored empty value.

### Text and hybrid search

- Python: `Database.enable_text_search`, `search_text`, `search_hybrid` and `highlight` use the text index of the
  database; `HybridSearcher` no longer needs a `BM25Index`.
- `db_text_enable` gives a database a full-text index over one metadata field. It follows inserts,
  metadata updates, deletes and compaction, is saved in `<database>.text` with every snapshot, and
  is rebuilt from the rows when that file does not belong to the snapshot. Search it with `db_text_search`,
  `db_text_search_phrase` and `db_text_highlight`.
- `hybrid_create` accepts no BM25 index and then uses the one of the database. `hybrid_search_opts`
  takes a metadata filter or a row bitmap for both sides; a query with a vector returns k rows
  whenever k rows match.
- BM25, full-text and sparse vector queries skip documents that cannot reach the top k. Answers are
  the same as from scoring everything; ties now go to the lower id.
- `bm25_search_opts`, `ft_search_opts` and `ft_search_phrase_opts` take a row bitmap, prefix terms
  and typo tolerance; `bm25_highlight` and `ft_highlight` mark the matches in a text.
- BM25 and full-text files have a new checksummed format that opens by mapping it. Files of earlier
  versions load; older builds refuse the new ones.
- Sparse vectors add up the values of a repeated dimension instead of counting it twice.

### Python and packaging

- String ids in Python: `add_vector(..., id=)`, `add_vectors(..., ids=)`, `upsert`, `get`, `delete` and
  `SearchHit.point_id`. `add_vector` returns the row's slot. In C: `db_get_by_id`,
  `db_update_by_id`, `db_add_vectors_by_id` and `db_replace_rows`.
- `add_vectors` takes NumPy arrays and columns of metadata, and `add_table` takes Arrow tables, data frames and
  dicts of columns (`db_add_arrow` in C), without a Python loop per row.
- A failed open raises `DatabaseOpenError` with the reason. `gv_last_error()` returns it in C.
- JSONL import keeps metadata on rows without an id, and keeps numbers, booleans and nested values. A row whose
  id exists replaces the old one. Imports return a report.
- Python has the cold index (`ColdIndex`, `ObjectStore`), Cypher (`KnowledgeGraph.cypher`) and the graph algorithms.
- `Pipeline`, `NamedVectorStore` and `ConsistencyManager` are complete; before, they could not add a phase, a
  vector or a write position. Ranking expressions in pipelines read metadata fields, a phase whose expression
  or filter does not parse is refused, and MMR after a rescoring phase no longer prefers the worst rows.
- Dashboard: snapshots hold every row with its id and metadata, survive a restart, and restoring one replaces the
  rows. An unknown `X-Collection` is a 404 instead of a write to the main database. The RBAC and quota endpoints
  are gone: they stored rules that nothing enforced.
- Wheels for Linux and macOS include libcurl and OpenSSL, are tagged `py3-none`, and are refused by CI without
  them. `build_features()` lists what a library was built with.
- `Database.open_auto` works; it raised `NameError`. Garbage collection of a GigaVector object during a type
  lookup no longer deadlocks the interpreter.
- `tests/test_docs.py` runs every Python example of the documentation.

### Larger-than-RAM search

- IVFDisk stores 1-bit RaBitQ codes apart from the full vectors, scans the codes and
  reads full vectors only while an error bound says they can still matter. Searches run
  concurrently, honour an allow-list, and training and assignment use all cores.
- New posting format in shared extent files, one sync per commit. Older catalogs and
  segment files load and are rewritten by maintenance; older builds refuse the new files.
- IVFDisk defaults: `nlist` and `nprobe` 0 (automatic), `train_iters` 10, `cache_size_mb`
  256, `max_list_bytes` 2 MiB. `ivfdisk_search_filtered` is new; `ivfdisk_maint_is_current`,
  `ivfdisk_maint_move` and `ivfdisk_maint_add_reassign` are gone.
- RaBitQ index format 3 packs codes per list; `rerank_factor` 0 now follows the error
  bound instead of meaning 10. Formats 1 and 2 load.
- The disk page cache is sharded and lends pinned blocks instead of copying.
- IVFDisk databases keep their vectors in files instead of on the heap. Their snapshots are
  format v9, which older builds refuse; v8 and earlier load. The WAL no longer repeats each
  vector for its posting lists.
- IVFDisk databases recover fully after a crash at any point: training is saved at once, and
  opening repairs postings that do not match the rows. Backups of them can be restored to a file.
- IVFDisk indexes open after a crash that left an empty posting log, which was refused before, and
  opening one with many segments no longer takes time quadratic in their number.

### Security

- `allowed_groups` of the SSO configuration is enforced: a token with none of these groups is refused, admins included. It
  was stored and ignored before.
- `diskann_load` refuses a data path of 64 KiB or more. A length of 4 GB overflowed the heap.
- `rbac_load` reads its file with the JSON parser and refuses malformed roles and users. A user role that was not a string
  made it hang, and permissions above 2^31 were lost.
- Arch-review round 2 (2026-12-17):
  - SAML: the Signature subtree is blanked before claims are read, so attributes
    injected inside it (outside the enveloped digest) are ignored.
  - Encrypted backups use wrapper V5 (`GVBKENC5`): each chunk binds its index and a
    final flag, so dropped, replayed or truncated chunks fail to restore. V1-V4
    backups now need a valid checksum to restore.
  - Replication followers send the term of their last applied entry on catch-up;
    a leader with a diverged history refuses the session instead of streaming.
  - Loaders (graph, knowledge graph, snapshot, SoA, IVF, PQ, fulltext, late
    interaction, learned sparse) size allocations against the bytes left in the
    file, and `read_string` grows its buffer as data arrives.

- Arch-review fix round (2026-12-17):
  - Shard RPC, Raft and replication require a shared secret (`cluster_set_secret`,
    `GV_CLUSTER_SECRET`, `GV_REPL_SECRET`) unless `allow_unauthenticated` is set;
    shard and graph RPC listeners bind 127.0.0.1 by default.
  - Graph RPC protocol `GGR2` carries an auth token (`graph_rpc_serve_config`).
  - OIDC checks `iss`, `aud` and `azp`; nonce binding via `sso_get_auth_url_nonce`,
    `sso_exchange_code_nonce`, `sso_validate_token_nonce`. SAML claims come only
    from the signed Assertion (signature-wrapping fix).
  - Namespace names are restricted to `[A-Za-z0-9_-]{1,63}`.
  - RBAC rules can be namespace-scoped; servers check them against `rbac_namespace`
    (`GV_RBAC_NAMESPACE` in `gvserver`); `api_policy_authorize_ns`, `rbac_replace_rules`.
  - API keys: duplicate ids or hashes are rejected, revoked and expired keys are
    purged when the table fills, and `auth_authenticate` accepts only the configured
    credential kind.
  - Encrypted file format v2 binds chunks to their position (reordering and
    truncation detected); `crypto_decrypt_file_legacy` reads v1.
  - `gvbackup` / `gvrestore` take `--key-file` or `GV_BACKUP_KEY`; a password on the
    command line warns.
  - `gvserver` refuses to start with only one of `GV_TLS_CERT` / `GV_TLS_KEY`.

- Architecture-review hardening (2026-12):
  - gRPC fails closed: with no `auth_token`/`auth_manager` only HEALTH is served
    unless `allow_unauthenticated` is set. It shares one `GV_ApiPolicy` (auth,
    scopes, rate limits, quotas) with REST, supports TLS and IPv6, caps frames at
    4 KB before authentication, and enforces a whole-message deadline.
  - REST checks rate limit, auth, authorization and `Content-Length` before
    buffering a body; IPv6 rate-limit keys are masked to /64 and
    `X-Forwarded-For` is honoured only from configured trusted proxies.
  - New `GV_SCOPE_ADMIN`: save, compact, train and job endpoints need it. JWT
    `scope`/`role` claims are honoured; `authz` is now a thin layer over `rbac`.
  - The Python dashboard binds 127.0.0.1, requires a bearer token, drops
    wildcard CORS, confines save/restore paths to `data_dir` and caps bodies.
  - Raft frames carry HMAC-SHA256 and verify the sender; replication uses a
    nonce challenge-response with per-session MAC keys instead of sending the
    secret in plaintext (`cluster_set_secret` / `GV_CLUSTER_SECRET`).
  - The library no longer installs a process-wide `SIGPIPE` handler; sockets use
    `MSG_NOSIGNAL` and TLS writes block `SIGPIPE` per call.
  - The shared library exports only the public API (generated export list,
    `make check-exports`); the `json_*` family is now `gv_json_*`.

- SSO/OIDC now verifies TLS certificates by default. The configuration field was
  inverted to `disable_tls_verify` (default `0` = verify) so that a
  zero-initialized `GV_SSOConfig` is secure by default; verification can only be
  turned off by explicitly opting in (local testing).
- Hardened the gRPC wire decoders against integer overflow: payload-length and
  allocation sizes derived from attacker-controlled `dimension`/`count` fields
  are now computed with overflow checks (`gv_wire_span`), failing closed instead
  of under-allocating and over-reading (matters on ILP32 targets).
- The backup-command sink now validates the local file path (`%f`), not just the
  object name (`%o`), before it is substituted into a shell command.
- Documented that the no-OpenSSL software AES-256-CBC fallback is not
  constant-time and must not be used for attacker-reachable ciphertext; prefer
  AES-256-GCM (OpenSSL).
- Replication shared-secret lookup (`GV_REPL_SECRET`) is now initialised with
  `pthread_once`; the previous lazy cache could let a thread observe
  "initialised" before the secret, skipping replica authentication.


### Fixed (arch-review round 2, 2026-12-17)

- Sparse databases are WAL-logged: new record types `SPARSE_INSERT_AT` (8) and
  `SPARSE_META` (9) replay sparse inserts and metadata updates after a crash.
  Indices `>= dimension` are rejected. A compaction whose save fails poisons the WAL.
- `db_delete_by_id`, `memory_delete` and `memory_update` resolve the slot under the
  write lock; `db_add_vector_with_id_meta` sets the id map under the insert lock.
- Change events raised inside a WAL batch are emitted after the batch commits;
  transaction commits emit their inserts and deletes; transactions cap staged
  bytes (256 MiB) and deletes.
- Scroll cursors, `db_get_vector_copy` and JSON export skip rows not visible at the
  commit version; a cursor fails after a compaction instead of returning shifted rows.
- Graph property index deletes keep probe chains intact; `-0.0` and `0.0` hash
  alike and NaN has a total order. DFS revisits a node reached at a smaller depth;
  `graph_shortest_path_hops` honours `max_len` as a node count.
- Context-graph entity refs are `name:<name>`; geo, JSON-path and payload indexes
  reject NaN; out-of-range JSON integers are skipped.
- Fulltext phrase search keeps stopword gaps; sparse cosine scoring uses cached
  per-document norms; MMR and importance rerank release their arena scratch.
- REST: unknown methods return 405, `HEAD` maps to `GET`, a non-numeric `k`
  returns 400, filter numbers keep full precision, metadata pairs are capped.
- SQL: `ORDER BY` accepts only `vector_distance`; ANN queries reject aggregates and
  `GROUP BY`; a query vector of the wrong dimension is an error; ANN candidate
  count is clamped to the row count.
- JSON-path index entries are ordered by (value, slot) with a per-path reverse map, so
  `json_index_remove` costs a hash lookup and a binary search per path instead of a scan.
- Exact k-NN keeps a heap of candidate ids and copies only the final k vectors; the
  KD-tree row walk is iterative.
- `cluster_*` accessors read Raft state under the lock; DiskANN load keeps
  `disable_slot_reuse`; the slab allocator rounds large spans to a slab.

### Added

- Cold index (`include/index/cold_index.h`): vector search served in place from an
  object store, with an optional bounded disk cache, exact search of unindexed
  writes, tombstones and conditional manifest publishing.
- Cold index: typed attributes and text per row, filter expressions, BM25 search and
  hybrid ranking through `cold_index_query`. New writes use format version 3;
  version 1 and 2 indexes still open.
- Cold index: selective filters read codes stored a second time in value order
  (`filter_copies`), every query reports the round trips it may take, queries share
  reads under way within `memory_bytes`, `cold_index_compact` keeps at most
  `max_segments`, and `cold_index_gc` spares what readers, leases and running builds use.
- Object store: S3-compatible backend, plus optional ranged, batched, conditional
  and listing operations for custom backends.

- `make ci-local` runs every push-CI step that works on Linux, one at a time;
  `make cppcheck` and `make clang-tidy` hold the flags CI uses.
- `make bench-gate` (`benchmarks/bench_regress.c` + `scripts/check_bench.py`)
  checks recall@10 and QPS for flat, HNSW, IVF-Flat, IVF-PQ, IVF-SQ8, RaBitQ
  and DiskANN against `benchmarks/baseline.json`; a weekly Bench workflow runs it.
- CI runs the JS and Rust clients against a live `gvserver`.
- Raft PreVote (`GV_RaftConfig.pre_vote`, on by default): a node probes a
  majority before raising its term, so a partitioned node that rejoins cannot
  depose a healthy leader. Followers that heard from a leader within the minimum
  election timeout refuse pre-votes.

- `database_live_count()` and `database_is_deleted()` (Python
  `Database.live_count` and `Database.is_deleted()`). `database_count()`
  counts slots, including deleted ones.
- Python `GraphDB.all_node_ids()` (`gv_graph_get_all_node_ids`) and the
  dashboard endpoint `GET /api/graph/all`.
- Dashboard endpoint tests in `python/tests/test_dashboard_endpoints.py`.
- Security policy (`SECURITY.md`), Code of Conduct, `CODEOWNERS`, `.editorconfig`,
  and this changelog.
- libFuzzer harnesses for previously unfuzzed decode surfaces: compression
  decode, backup/snapshot restore, the REST request path, and the value-log
  reopen path.
- Brand/theme assets under `assets/` and a theme-switching README banner.
- Quint specs `quiesce_resize` (in-flight-op counter vs resize quiescence) and
  `stream_lifecycle` (stop dominates pause), both proved inductive; `snapshot`
  is now proved inductive as well.
- `make src-lint` (`scripts/check_src_rules.py`): rejects raw libc allocator
  calls, mutable statics touched without atomics or a named guard, and
  non-reentrant libc calls (`localtime`, `strtok`, ...) in `src/` and `include/`.
- `make ci-lint` (`scripts/check_ci_pins.py`): rejects floating runner images and
  unpinned npm/pip tools in the merge-gate workflow.
- `make cbmc-gate`: re-checks every CBMC proof recorded in
  `specs/cbmc/results.json` (with the CBMC version that produced it) and fails if
  one is lost; `make formal-deep` runs the full deep tier.
- Pre-commit hooks for the coverage manifest, source rules and CI pins.
- `gv_libc_free` / `gv_libc_realloc` for memory that libc itself allocated
  (e.g. `getline` buffers), and `gv_localtime` / `gv_gmtime_utc` in
  `core/utils.h`.

- REST `GET /livez` (process alive) and `GET /readyz` (503 when the database is
  unhealthy or the WAL has latched a failure); both, and `/health`, bypass auth
  and the rate limiter. `/health` now answers 503 when unhealthy.
- REST search accepts a filter-grammar string (`"filter": "price < 10 AND ..."`)
  as well as an object; object filters take numbers and booleans, not just
  strings. Search and batch results include `index` and the string `id`.
- `GV_FUSION_DBSF` distribution-based score fusion for hybrid search.
- `db_upsert_by_id` (replace the vector keyed by a string id instead of adding a
  duplicate), `db_get_id_by_index_copy`, `gv_hnsw_update_by_vector_index`,
  `wal_is_failed`, and `gv_search_override_set` (per-thread efSearch/nprobe).
- Python: numpy arrays and float buffers are passed zero-copy; `filter=` takes a
  Mongo-style dict (`$eq/$ne/$gt/$gte/$lt/$lte/$in/$nin/$exists/$and/$or/$not`);
  boolean metadata is stored as `true`/`false`.
- REST search `"autocut": N` trims results at the N-th sharp relevance drop
  (`gv_autocut` in `search/score_threshold.h`).
- `/metrics` now exports health, `gigavector_wal_failed`, deleted vectors, WAL
  record count, query/insert rates and search/insert latency histograms.
- gRPC `idle_timeout_ms` (default 60 s), `auth_timeout_ms` (default 10 s) and
  `read_only`; an idle or never-authenticating client no longer pins a worker
  thread forever.
- `db_open` takes a cross-process lock on `<path>.lock`, so a second process can
  no longer open (and corrupt) a database that is already open.

### Changed

- CI runs Linux, Windows, the analyzers and the clients on a push. macOS, sanitizers, valgrind, fuzzing, coverage and the
  formal checks run for a release, which is published only when they pass.
- Faster open (old files still load, new ones are not readable by older builds):
  - Snapshot v9 for HNSW databases, BM25 v3 and graph snapshots are mapped at open and
    loaded on first use, with a checksum per 4 KiB page that is verified before the page
    is used. `db_verify_snapshot` checks a whole snapshot on demand.
- HNSW draws node levels from a fixed seed, so the same inserts build the same graph
  and benchmark recall is reproducible.
- Arch-review fix round (2026-12-17), formats (old files still load):
  - WAL v5 keeps the checkpoint generation in its header; the `.ckptgen` sidecar
    is read only for older WALs.
  - Snapshot v8 records deletes staged by open transactions.
  - Backup v4: incrementals are differentials with a base checksum and cannot be
    restored alone; `backup_merge_with_key` merges encrypted ones. LZ4 uses the
    in-tree compressor; ZLIB needs a build with zlib.
  - Graph snapshot `GVGR` v3 (multi-label nodes and edges); graph WAL frames carry
    a CRC-32 and multi-record mutations replay atomically.
  - RaBitQ format 2 (IVF-RaBitQ), KD-tree format 2 (row ids and tombstones), HNSW
    format 3 (row ids preserved), IVF-PQ format 3 (SQ template), BM25 v2,
    embedded index v2.
- Arch-review fix round (2026-12-17), behaviour:
  - A second `db_open` of an open path fails, in this process or another; Python
    `DatabasePool` shares one handle.
  - `distance()` and the per-metric functions return `NAN` on error, not -1.
  - RaBitQ is IVF-RaBitQ: k-means lists with 1-bit residual codes; new `nlist` /
    `nprobe` config, default `rerank_factor` 10.
  - DiskANN builds with exact distances from a seeded random graph in two Vamana
    passes; `pq_dim` defaults to `dim / 2` (max 128); `diskann_consolidate`
    repairs the graph around tombstones (FreshDiskANN).
  - IVF variants share one k-means and list implementation; `nprobe = 0` means 4
    everywhere; cosine queries rank centroids by angle; IVF-SQ8 scores codes directly.
  - `db_commit` returns `GV_TXN_CONFLICT` when staged deletes meet a compaction;
    CDC events are published in commit order (`cdc_reserve` / `cdc_publish_reserved`).
  - Sparse index results are owned copies (free with `sparse_vector_destroy`).
  - Kafka streaming requires librdkafka; there is no synthetic fallback
    (`GV_STREAM_TEST_SYNTHETIC` is for tests).
  - TTL: `default_ttl_seconds` and `lazy_expiration` are honoured.
  - `cypher_vector_distance` returns an `int` status and writes the distance to
    an out parameter.
  - SQL `LIKE` supports `%` and `_` anywhere; `DISTINCT` is applied before `LIMIT`.
    Geo bounding boxes with `min_lng > max_lng` cross the antimeridian; results
    are nearest first.
  - LLM system messages are mapped per provider; `GV_TOKENIZER_STANDARD` always
    removes stopwords; ternary quantization is mean-centred; ONNX models get a
    BERT WordPiece tokenizer and int64 inputs.
  - GPU indexes built from a database take and return database ids.
  - PDF FlateDecode streams are extracted when built with zlib; otherwise
    extraction fails with `ENOTSUP`.
  - The shard RPC and Raft wire formats changed; mixed-version clusters cannot talk.
  - Build: `make` defaults to `GV_SIMD=portable` (runtime AVX2/AVX-512 dispatch;
    `GV_SIMD=native` opts in), compiles with `-std=gnu11`, and auto-detects zlib
    and librdkafka. CMake `ENABLE_CUDA` defaults to OFF. `make test-coverage`
    uses the real build flags.
  - Storage tiering still only classifies vectors; it moves no data.
- Arch-review fix round (2026-12-17), API:
  - New: `db_update_vector_locked`, `db_compaction_epoch`, `db_wal_failed`,
    `db_search_batch_ids`, `db_range_search_ids`, `gv_l2sq_raw`, `gv_l2sq_rows`,
    `gv_distance_cosine_unit`, `metadata_find`, `gv_tls_arena_mark` /
    `gv_tls_arena_rewind`, `hybrid_set_bm25`, `sparse_index_set_bm25`,
    `ttl_bind_database` / `ttl_save` / `ttl_load`, `namespace_acquire` /
    `namespace_release`, `kg_get_entity_copy` / `kg_get_relation_copy` /
    `kg_get_entity_prop_copy`, `kg_set_entity_embedding`, `graph_set_schema` /
    `graph_validate_node`, `gpu_batch_search_ex`, `onnx_wordpiece_*`.
  - `db_count_locked` is renamed `db_count`.

- Architecture review round (2026-12), behaviour changes:
  - Every index reports true (square-root) Euclidean distance; HNSW, IVFPQ, PQ,
    TurboQuant and quantized rerank previously returned L2². Range radii are in
    the same units. Dot-product distances may be negative and are no longer
    dropped by IVF/LSH indexes.
  - Search goes through one index-ops table: batch and range search now work for
    every index type, `force_exact_search` is honoured everywhere, filtered
    search on HNSW/DiskANN uses a metadata bitmap allow-list, and internal
    callers use an id+distance path instead of copying vectors.
  - REST search omits vectors unless `include_vectors` is set; `/health` is
    minimal (`/health/details` needs auth); admin endpoints return 202 with a
    job id; `/txn` endpoints drive real transactions.
  - WAL format v4 records the slot of every insert; replay places rows by slot.
    `db_save` to a path other than the database's own file is an export and no
    longer truncates the WAL. All `db_open_with_*_config` variants now load
    existing data.
  - Compaction builds the new storage and index on the side and swaps them in
    atomically; index types it cannot rebuild are skipped.
  - Raft: a new leader appends a no-op entry, the commit index is persisted,
    per-peer sender threads, group-committed proposals, log compaction with
    InstallSnapshot. Replication frames carry term/prev-index matching and
    followers apply only up to the leader commit. Without Raft there is no
    automatic failover. The replication handshake is not compatible with older
    nodes.
  - Release builds use a portable x86-64-v2 baseline (`GV_SIMD=portable`) with
    AVX2/AVX-512 kernels selected at runtime; the sdist no longer ships a
    prebuilt library; the Makefile auto-detects curl/OpenSSL and enables
    hardening flags and a soname.
  - Number parsing and printing is locale-independent.
  - `compress`/`decompress`/`compress_bound` are renamed `gv_compress`/
    `gv_decompress`/`gv_compress_bound` (they clashed with zlib).
  - Replication followers persist received entries in a `<wal>.repl` sidecar
    before acking, so acks are durable; entries reach the main WAL only once
    committed.
  - Graph and knowledge-graph mutations are logged (and fsynced) before they are
    applied; snapshots are written atomically. Cypher `CREATE INDEX` builds a
    real property index and the matcher plans from the most selective node.
  - The embedding/LLM HTTP client retries 408/425/429/5xx with jittered backoff
    and `Retry-After`; `auto_embed` is a thin layer over the embedding service.
  - One graph storage core: the knowledge graph (and the context graph built
    on it) now stores entities and relations as `GV_GraphDB` nodes and edges,
    so Cypher gets the graph analytics and CSR. Snapshots are GVGR v2 (typed
    properties, extension sections); old KG snapshots and logs are migrated on
    load. An entity's `"name"` is a node property: `SET n.name` renames and
    `REMOVE n.name` is rejected. GraphDB typed property setters are now logged.
  - Vector storage is segmented (power-of-two row segments, ~8 MB): rows never
    move once added, growth no longer reallocates or copies the whole store,
    and row pointers are stable for the storage's lifetime. On-disk format is
    unchanged.
  - HNSW inserts link into the graph under the database read lock with
    per-node locks, so searches no longer stall behind inserts and inserts link
    concurrently. Batch inserts take the write lock per 256 items. The
    database lock prefers writers on glibc, so continuous search traffic can
    no longer starve inserts.
  - New `db_add_vectors_ex` batch insert with per-item status (Python
    `Database.add_vectors_batch`); the REST batch endpoint uses it.
  - Index searches return 0 results (not an error) for `k=0`; PQ supports exact
    search; KD-tree operations are iterative.

- DiskANN performance (100k x 128 benchmark, `benchmarks/bench_diskann.c`):
  - Searches run in parallel. The index lock is a reader-writer lock, the
    vector cache is split into 16 independently locked shards, and the
    statistics are atomic. 8 threads now give 3-5x one thread's throughput
    (before: no gain).
  - Out of core, each node's adjacency is stored right after its vector, and
    several node records are packed into each sector. One read per expanded
    node returns its neighbours and its exact vector, so the exact re-rank
    needs no extra I/O. Reads per query went from 240 to 139, and the data
    file is 5x smaller (one 4 KB sector per vector before). Saved-index format
    v4 records the layout. v1-v3 files load with their old layout.
  - Expansions read up to 4 nodes in one batch (`core/io_batch.c`: io_uring
    when liburing is installed, else `pread`). The data file is opened with
    `POSIX_FADV_RANDOM`.
  - PQ codes live in one contiguous table and are prefetched and scored in a
    batch (AVX2 gather). The LUT build uses transposed codebooks.
  - Builds run every Vamana step in parallel (search, prune, back-edges
    grouped by target node, final trim). PQ training uses a sample of at most
    256 points per centroid, a vectorised nearest-centroid kernel, and one
    thread per group of sub-quantizers. Building 100k vectors went from 371 s
    to 89 s, and the result does not depend on the thread count.
  - Cold single-thread QPS went from ~150 to ~560, warm from ~250 to ~2600,
    and 8-thread warm QPS reaches ~7700, at recall@10 1.00 (beam 64).

- Dashboard UI:
  - The server is now threaded, so a slow or idle client no longer blocks
    every other request. Restore waits for in-flight requests before closing
    the old database.
  - The similarity graph explores neighbours by vector index, so it expands
    past the seed's first ring.
  - Search and range search show empty states. When nothing is in range, the
    range view gives the distance to the nearest vector.
  - Backup forms pre-fill the last backup path. Header errors appear as a toast.
  - Deleting a vector clears the "Selected vector" panel.
  - Console status reads `200 · 15.0 ms` instead of running the status and
    the time together.
  - Monitoring backfills its first minute from Overview's history instead of
    starting blank, and shares the latency calculation with Overview.
  - Chart axes use round 1/2/2.5/5 steps.
  - Graph nodes show their IDs, the graph is centred, and the controls sit in
    a grid.
  - Vector rows are keyboard-operable.
  - The layout is fixed at phone width (top bar, KPI cards, card headers,
    filter inputs).
- `src/admin/raft.c` now allocates through the project allocator
  (`gv_alloc`/`gv_free`) instead of raw libc, matching the rest of the tree.
- Documentation corrected to the real C API (`db_*` / `graph_*`, `#include
  "gigavector.h"`), fixed include paths and file-layout references, accurate
  contributor workflow, and consistent server port.
- Every allocation in `src/` goes through the `gv_*` allocator. Buffers returned
  by `vlog_read`, `vlog_compact`, `value_store_get` / `db_value_store_get`,
  `object_store_get` and `otlp_build_*_json` must now be released with
  `gv_free()`, and a custom `GV_ObjectStoreOps.get` must allocate its result
  with `gv_alloc`.
- CI: Apalache model checking, the inductive proofs and the CBMC proof gate
  (~20 minutes) moved to a manually triggered `Formal (deep)` workflow; they
  were gated on a schedule the workflow never had, so they had never run.
  Runner images, Quint (0.33.1, on Java 21 for Apalache) and Python tools are
  pinned to exact versions.
- CBMC harnesses link `specs/cbmc/cbmc_alloc_stub.c` instead of
  `src/core/memory.c`; the coverage check enforces it. Each harness now runs
  under a memory bound as well as a time bound, so one runaway harness
  (`compression` reaches 6 GB in ~90 s) is recorded INTRACTABLE instead of
  OOM-killing the run.
- `cache_store` takes the generation captured with the new `cache_generation()`
  before the search ran, and skips (returns 1) a result computed before a
  mutation. The Python `Cache` gains `lookup()`, `store()` and `generation()`;
  previously it could not look up or store at all, and its FFI declared
  `gv_cache_lookup` / `gv_cache_store` without C forwarders.
- `ttl_set` / `ttl_set_absolute` / `ttl_remove` return -1 for a vector that a
  cleanup pass has already claimed for deletion, and `ttl_cleanup_expired`
  returns the number actually deleted.
- Fuzz runs write discovered inputs to the git-ignored `.fuzz-corpus/` (kept
  across `make clean`, cached in CI) instead of the committed seed corpus.

- `gv_arena` grows by chaining blocks instead of `realloc`, so a pointer it
  returned stays valid until reset/fini. This removes a whole class of
  use-after-free where a later allocation moved earlier ones (filter and rank
  expression parsers, REST/gRPC scratch arenas, `gv_buf_reserve`);
  `gv_arena_reserve` is now only a sizing hint.
- `db_search_with_params` applies efSearch/nprobe through a thread-local
  override instead of temporarily writing the shared index config under a
  process-wide mutex (which raced with every other search and serialised all
  tuned searches).
- HNSW re-runs the neighbour-diversity heuristic over the existing list plus the
  new link when a node's neighbour list is full, instead of evicting only the
  single farthest neighbour (as hnswlib does); recall@10 on the recall suite
  stays at 99.8%.
- Quantized rerank (`quant_rerank`, phased `RERANK_QUANT`) prepares the query
  once per search instead of once per candidate.
- `GV_IdMap` lives in `core/id_map.h` (one definition; it was duplicated in
  `core/heap.h` and `multimodal/`).

### Removed

- `hnsw_opt` (`hnsw_inline_*`; Python `HNSWOpt`), `payload_inverted`,
  `gv_build_filter_bitmap`, `ivfflat_retrain`, `metadata_from_keys_values` and the
  `crypto_stream_*` API.

- `cypher_register_vector_functions()`: it was a no-op (the vector distance
  functions are always available in Cypher) and nothing called it.

### Fixed

- A database with an IVF-Flat, IVF-PQ, IVF-SQ8, IVF-TurboQuant or PQ index that was trained and filled but never saved
  could not be opened again. Training now saves the database before it returns. Databases already in this state open
  again: the index is trained on the rows in the log, and every row is kept. The first training data is gone, so a PQ
  or IVF-PQ index recovered from few rows searches poorly; copy its rows into a newly trained database.
- `memory_search` and `memory_search_advanced` return 0 on a database without rows instead of -1, and no longer stop at
  100 results.
- TTL entries follow their rows through compaction (row fingerprints).
- Hybrid search refuses a BM25 index made stale by compaction instead of returning
  wrong rows; rebuild it and call `hybrid_set_bm25`.
- HNSW and KD-tree save/load keep row ids.

- Rust client: `stats().vector_count` read a field `/stats` never sends, and
  `add_vector` returned 0 instead of the assigned index. Search hits now carry
  `index`. JS client types now match the server's `{index, distance, metadata}`.
- The Makefile detects libmicrohttpd like CMake, so `make gvserver` serves HTTP.
- Tests no longer leave database files in the working directory.
- DiskANN search seeds its beam from 96 strided entry nodes besides the medoid.
  On clustered data a single medoid left 27 of 200 benchmark queries in the
  wrong cluster; recall@10 at the default beam rises from 0.74 to 0.85.
- `make python-test` loads the library it just built instead of a stale copy
  next to the Python package.

- Architecture review round (2026-12), correctness:
  - Compacting an HNSW database corrupted memory (rebuild appended into the
    storage being compacted) and rebuilt cosine/dot indexes as Euclidean.
  - HNSW deletes came back after save/load; `gv_hnsw_update` kept stale links;
    HNSW search no longer routes around deleted nodes; insert descent seeds each
    layer from the previous one.
  - WAL slot drift (transactions, rollbacks, failed WAL writes) could make
    deletes/updates hit the wrong vector after recovery; one invalid delete or
    update made the database unopenable.
  - Concurrent saves could publish a corrupt snapshot; transactions became
    visible before they were applied and logged; transactional deletes leaked
    into filtered, range and batch search results.
  - NaN/Inf vectors are rejected at every write and train entry point.
  - Cypher and SQL read shared graph/vector storage without locks; the CSR
    cache could return another graph's matrix; KG entity vectors were never
    removed from the vector database.
  - The default allocator crashed on Linux/aarch64 (addresses above 2^47), was
    not fork-safe, and had a slab-reuse race in `gv_tc_release`.
  - Python `save()` truncated the WAL a second time without the lock.
  - Gossip marked peers dead permanently; an idle leader sent no heartbeats.
  - `txn_registry_get` returned a pointer after unlocking.
  - Cosine IVF probing used an unnormalized query; index loaders lacked
    overflow and bounds checks.

- DiskANN lost about 30% recall at 100k vectors, whatever the beam. When a
  node was already at max degree, Vamana's back-edge was dropped instead of
  re-pruning the node over its neighbours plus the new edge. The initial graph
  starts every node at full degree, so nodes in the middle of the build lost
  their in-edges. Back-edges now re-prune the target, with a slack of R/3
  during builds so the O(R^2) prune runs only on overflow. The out-of-core
  insert path re-prunes the slot with PQ distances. recall@10 at beam 64 went
  from 0.697 to 1.000.

- Backups resurrected deleted vectors. A restore replayed every slot and
  dropped the tombstones. Backup format v3 adds a list of deleted slots
  between the vectors and the metadata, and restore deletes those slots again.
  v1 and v2 files still restore.
- `backup_merge` appended incremental vectors after the base's trailing
  metadata section, so a restore read those metadata bytes back as vector data.
  The merge now splices incremental vectors in directly after the base vectors,
  carries the base trailer over, and pads metadata for the new vectors.
  `test_tombstones_survive_merge_restore` covers both bugs.
- Dashboard: after a backup restore, SQL queries used the closed database and
  crashed the server (use-after-free). The restore now swaps the database
  through `swap_db()`, which retires the SQL engine along with the old handle
  once in-flight requests drain.
- Dashboard: deleted vectors no longer appear in the vector browser or the
  counts, and `GET /vectors/<id>` of a deleted vector returns 404. Invalid
  input (wrong dimension, malformed values) returns 400 instead of 500.
  Reading the header of a missing backup, or restoring one, returns 404.
- Filtered HNSW search (`db_search_filtered` with a key/value filter) returned
  fewer than k hits whenever the filter was selective. It trimmed the `ef`
  candidates to the top k *before* applying the filter. It now filters all
  `ef` candidates and, if still short, widens `ef` until k match or the beam
  covers the collection. A new `test_hnsw_filtered_fills_k` covers it.
- Python bindings: the CFFI definitions of `GV_ClusterConfig` and
  `GV_ServerConfig` were smaller than the C structs, so `ffi.new()` plus the C
  `*_config_init` wrote past the allocation. Opening the dashboard's Cluster
  view crashed the process. `GV_BackupResult`, `GV_GraphNode`, `GV_GraphEdge`,
  `GV_GraphProp`, `GV_KGProp`, `GV_PayloadQuery`, `GV_RankedResult` (float
  width) and `GV_MemoryLayer` also had the wrong layout. All 195 cdef structs
  now match; `make check-ffi-layout` (`scripts/check_ffi_layout.py`) enforces it.
- `queries_per_second` only updated when a new query arrived, so it kept
  reporting the last burst after traffic stopped. `inserts_per_second` was a
  lifetime average. Both now count the last 5 seconds (`GV_RateWindow`) and
  drop to 0 when idle. This affects `/metrics`, OTLP and detailed stats.
- Dashboard:
  - Deep links and reload now keep the current view (hash routing).
  - The Cluster view reports standalone mode instead of an unstarted cluster
    that read "Degraded".
  - The Graph view loads the whole graph: Refresh used to run BFS from node 0,
    but node IDs start at 1, so it always failed.
  - Search and range results include each hit's index (range search returned
    distances only).
  - Creating a duplicate namespace returns 409 with a clear message.
  - Static files reload when they change on disk.
- `wal_open` zero-initializes the WAL handle. It had used `gv_alloc`, so the
  sticky failure latch could start out set and refuse every append. This only
  showed up when the libc allocator was in use, for example under sanitizers.
- The slicing-by-8 CRC-32 falls back to its bytewise loop under CBMC. The
  symbolic 8-table lookups had made the `harness_posting` proof intractable.
  It now proves again, in 12s.
- Changed `test_ivfdisk`'s lazy-merge test to match the new behaviour: searches
  no longer merge segments, and the test merges them through
  `ivfdisk_maintenance_maybe_merge_head`.
- CI `cppcheck` gate unbroken under newer cppcheck (POSIX `WIFEXITED`/
  `WEXITSTATUS` macros; intentional sentinel/arena `intToPointerCast`).
- Data races on shared state: the HNSW and IVF-PQ CPU-feature caches, the
  Cypher "current engine" (now thread-local, so concurrent queries on different
  engines no longer see each other's parameters), the Gemini request URL and
  memory-extraction prompt buffers, the trace-id counter, and the simulated
  clock.
- `db_import_json` freed a libc `getline` buffer with `gv_free`.
- TTL cleanup could delete a vector whose TTL had just been extended or removed
  (it acted on a snapshot taken before releasing the lock); entries are now
  claimed under the lock. `ttl.qnt` checks the fixed protocol and is back in
  the bounded model check.
- The TTL background cleanup thread compared `pthread_cond_timedwait` against
  Linux's literal `110` for `ETIMEDOUT`, so periodic cleanup never ran on
  macOS; `max_expired_per_cleanup = 0` made cleanup fail instead of no-op.
- 71 functions the Python FFI declared (`gv_consistency_*`, `gv_rbac_*`,
  `gv_sso_*`, `gv_onnx_*`, `gv_tls_*`, `gv_schema_*`, ...) had no C forwarder,
  so `lib.gv_*` failed with a missing symbol; they now forward to the C API,
  the one declaration with no implementation (`gv_embedding_get_last_error`)
  is gone, and `make src-lint` fails on any new unbacked declaration.
- SAML `NotBefore` / `NotOnOrAfter` parsing on macOS and Windows set the
  process-wide `TZ` variable around `mktime` (a race with every other thread,
  and a use-after-free of the saved `getenv` pointer). It also normalised
  out-of-range fields (`2024-13-45T99:99:99Z` became some valid date), accepted
  a bare date and ignored `+hh:mm` offsets. The new `gv_parse_xs_datetime`
  (`core/datetime.h`) is strict, applies offsets, and uses pure UTC arithmetic;
  it has unit tests and a fuzz harness.
- Cypher simple `CASE <subject> WHEN ...` deep-copies the subject per WHEN,
  but the copy dropped a list comprehension's `WHERE`, nested CASE branches,
  pattern comprehensions and the literal type, so such subjects evaluated
  wrongly (e.g. an unfiltered list). The copy is now complete.
- Network clients could hang forever on a dead or stalled peer: shard and
  graph RPC (including Raft message sends) connected with a blocking
  `connect()` and no read/write timeout, IPv4 only, and the gRPC clients
  ignored their `timeout_ms`. All TCP clients now go through one
  `gv_net_connect` (`core/net_io.h`) that tries every resolved address, bounds
  the connect, and sets read/write timeouts; `make src-lint` rejects a raw
  `connect()`.
- A query result computed before a mutation could be cached after it,
  re-populating a just-flushed cache with stale data.
- `cache.qnt`'s safety property was vacuous (`... or true`); it now checks
  that nothing is served past its TTL and that entries stamped current are
  exact.
- Non-reentrant `localtime` / `strtok` replaced in backup info, memory
  extraction and JSON path lookup.
- Phased ranking passed raw distances as `_score` to expression and callback
  phases, which then sorted descending, so the farthest vectors won. Those
  phases now receive similarities, as `rank_search` already did.
- Filter strings never unescaped `\"`, `\'` or `\\`, so a value containing a
  quote could not match; the parser also had no depth limit (now 64 levels,
  4096 nodes). REST multi-key filters were silently truncated at 2 KB and
  dropped non-string values; malformed filters now get a 400 instead of a 500.
- REST vector and query parsing left uninitialised floats for non-numeric
  elements and accepted NaN/Inf; such requests now get a 400. Batch queries
  with the wrong length are rejected instead of half-filled.
- REST insert reported `count - 1` as the new index, wrong under concurrent
  inserts; it now returns the index the insert actually produced. The
  rich-metadata insert path also skipped the resource-limit check.
- HNSW: `efSearch` capped at the scratch size, a filtered search with `ef < k`,
  1024-entry stack buffers in filtered search, and level sampling from a shared
  libc RNG. IVF-PQ deleted the wrong vector; exact search returned deleted rows;
  IVF-DISK produced duplicate ids and mutated state under the read lock.
- WAL write/fsync failures are latched: later appends fail instead of
  reporting durability that never happened. The string-id map is rebuilt from
  metadata on reopen.
- Raft liveness and vote durability (`persist_vote`, batched AppendEntries),
  replication entry loss, Cypher's 256-row result cap, `pagerank_core`
  use-after-free (the CSR cache now pins matrices handed to callers),
  `sql_explain` overflow, block-max and embedding races, MVCC id reuse, and
  sparse/dense fusion dropping candidates.

- `GV_ServerConfig.bind_address` was ignored: the REST server always listened
  on every interface. It is now honoured (numeric IPv4/IPv6).
- The REST rate limit, documented as per client IP, was one global bucket, so a
  single client could throttle everyone; it is now per client address.
- Filter-expression search over-fetched once and returned fewer than k results
  when the filter was selective; it now widens the candidate pool and retries,
  up to the whole collection.

## [0.8.25]

- Baseline release at the time this changelog was introduced. See `git log` for
  the detailed history of the engine, index algorithms, graph/knowledge-graph
  layer, replication, multimodal support, and the custom slab allocator.
