"""Object stores and the cold index: vector, attribute and text search over files that stay in the store."""
from __future__ import annotations

import os
import threading
from array import array
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Callable, Optional

from . import _columns
from ._core import DistanceType, _Closeable, _cstr, _filter_text
from ._errors import GigaVectorError, _reason
from ._ffi import ffi, lib

CData = Any

_NOT_FOUND = -2
_CONFLICT = -3
_BUILD_ROWS = 4096
_NO_COPIES = 2 ** (8 * ffi.sizeof("size_t")) - 1


class ColdIndexError(GigaVectorError):
    """A cold index operation failed."""


class ColdIndexNotFound(ColdIndexError):
    """There is no cold index at this prefix."""

    retryable = False


class ColdIndexConflict(ColdIndexError):
    """Another writer changed the index meanwhile; retry the operation."""


@dataclass(frozen=True)
class ColdMatch:
    """One result. ``score`` orders results: fused or BM25, or the negated distance for a vector search."""

    id: int
    score: float
    text_score: float
    distance: Optional[float]


@dataclass(frozen=True)
class ColdStats:
    """What one query cost."""

    round_trips: int
    round_trip_limit: int
    waves: int
    gets: int
    bytes_fetched: int
    bytes_cached: int
    bytes_shared: int
    lists: int
    rows_scanned: int
    reranked: int
    rows_exact: int
    rows_matched: int
    postings: int


@dataclass(frozen=True)
class ColdInfo:
    dimension: int
    metric: DistanceType
    version: int
    segments: int
    segment_rows: int
    dead_rows: int
    pending_rows: int
    pending_deletes: int
    memory_peak: int


class ColdMatches(list):
    """Matches, best first, with the query's cost in ``stats``."""

    stats: ColdStats


class _Handle:
    """A C object freed by close(), or by the last call still using it."""

    def __init__(self, ptr: CData, free: Callable[[CData], Any], what: str) -> None:
        self._ptr, self._free, self._what = ptr, free, what
        self._lock = threading.Lock()
        self._users, self._closed = 0, False

    def __enter__(self) -> CData:
        with self._lock:
            if self._closed:
                raise RuntimeError(f"{self._what} is closed")
            self._users += 1
        return self._ptr

    def __exit__(self, *exc: Any) -> None:
        with self._lock:
            self._users -= 1
            last = self._closed and self._users == 0
        if last:
            self._free(self._ptr)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            idle = self._users == 0
        if idle:
            self._free(self._ptr)


class _Owner(_Closeable):
    """Owner of a :class:`_Handle`, closed at the end of a ``with`` block or by the garbage collector."""

    _handle: _Handle

    def close(self) -> None:
        self._handle.close()

    def __del__(self) -> None:
        if hasattr(self, "_handle"):
            self._handle.close()


class ObjectStore(_Owner):
    """Where cold indexes live: a local directory or an S3-compatible bucket."""

    def __init__(self, ptr: CData) -> None:
        self._handle = _Handle(ptr, lib.object_store_destroy, "object store")

    @classmethod
    def local(cls, path: str | os.PathLike[str]) -> "ObjectStore":
        """Keep objects as files under ``path``, created if absent."""
        keep: list[Any] = []
        ptr = lib.object_store_open_fs(_cstr(os.fspath(path), keep))
        if ptr == ffi.NULL:
            raise GigaVectorError(_reason(f"cannot open the object directory {os.fspath(path)!r}"))
        return cls(ptr)

    @classmethod
    def s3(cls, bucket: str, *, endpoint: Optional[str] = None, region: Optional[str] = None,
           prefix: Optional[str] = None, access_key_id: Optional[str] = None,
           secret_access_key: Optional[str] = None, session_token: Optional[str] = None,
           path_style: bool = False, insecure_tls: bool = False, timeout_ms: int = 0,
           max_connections: int = 0, max_attempts: int = 0) -> "ObjectStore":
        """Connect to S3 or a compatible service.

        Settings left out come from AWS_ENDPOINT_URL_S3, AWS_REGION, AWS_ACCESS_KEY_ID,
        AWS_SECRET_ACCESS_KEY and AWS_SESSION_TOKEN.
        """
        keep: list[Any] = []
        config = ffi.new("GV_S3Config *", {
            "bucket": _cstr(bucket, keep), "endpoint": _cstr(endpoint, keep), "region": _cstr(region, keep),
            "prefix": _cstr(prefix, keep), "access_key_id": _cstr(access_key_id, keep),
            "secret_access_key": _cstr(secret_access_key, keep), "session_token": _cstr(session_token, keep),
            "path_style": path_style, "insecure_tls": insecure_tls, "timeout_ms": timeout_ms,
            "max_connections": max_connections, "max_attempts": max_attempts})
        ptr = lib.object_store_open_s3(config)
        if ptr == ffi.NULL:
            raise GigaVectorError(_reason(
                "cannot open the bucket: no credentials were given or found in the environment, "
                "or the library was built without libcurl and OpenSSL"))
        return cls(ptr)

    def close(self) -> None:
        """Release the store; indexes opened on it keep it alive until they are closed."""
        self._handle.close()


def _check(code: int, what: str) -> int:
    """``code``, or the exception it stands for."""
    if code >= 0:
        return code
    kind = {_NOT_FOUND: ColdIndexNotFound, _CONFLICT: ColdIndexConflict}.get(code, ColdIndexError)
    text = {_NOT_FOUND: "there is no index at this prefix",
            _CONFLICT: "another writer changed the index meanwhile"}.get(code, "")
    raise kind(_reason(f"{what} failed" + (f": {text}" if text else "")))


def _typed(value: Any, out: CData, keep: list[Any]) -> bool:
    """Fill a C attribute value; False for None, which is stored as missing."""
    if value is None:
        return False
    if hasattr(value, "item") and not hasattr(value, "__len__"):
        value = value.item()
    if isinstance(value, bool):
        out.type, out.data.bool_val = lib.GV_META_TYPE_BOOL, value
    elif isinstance(value, int):
        out.type, out.data.int_val = lib.GV_META_TYPE_INT64, value
    elif isinstance(value, float):
        out.type, out.data.float_val = lib.GV_META_TYPE_FLOAT64, value
    elif isinstance(value, str):
        out.type, out.data.string_val = lib.GV_META_TYPE_STRING, _cstr(value, keep)
    elif isinstance(value, (list, tuple, set, frozenset)) and all(isinstance(v, str) for v in value):
        items = ffi.new("GV_TypedValue[]", max(1, len(value)))
        keep.append(items)
        for item, text in zip(items, value):
            _typed(text, item, keep)
        out.type, array_val = lib.GV_META_TYPE_ARRAY, out.data.array_val
        array_val.items, array_val.count, array_val.capacity = items, len(value), len(value)
        array_val.element_type = lib.GV_META_TYPE_STRING
    else:
        raise TypeError(f"attributes hold strings, numbers, booleans and lists of strings, not {value!r}")
    return True


def _attributes(attributes: Mapping[str, Any], keep: list[Any]) -> CData:
    """A C attribute chain."""
    nodes = ffi.new("GV_TypedMetadata[]", max(1, len(attributes)))
    keep.append(nodes)
    used = 0
    for key, value in attributes.items():
        if _typed(value, nodes[used].value, keep):
            nodes[used].key = _cstr(str(key), keep)
            if used:
                nodes[used - 1].next = nodes + used
            used += 1
    return nodes if used else ffi.NULL


class _Rows:
    """One batch of rows in the layout the C library reads."""

    def __init__(self, dimension: int, ids: Any, vectors: Any,
                 attributes: Optional[Sequence[Optional[Mapping[str, Any]]]] = None,
                 texts: Optional[Sequence[Optional[str]]] = None) -> None:
        self.vectors, self.count = _columns.matrix(vectors, dimension)
        self.ids = array("Q", ids.tolist() if hasattr(ids, "tolist") else ids)
        self.attributes, self.texts = attributes, texts
        for name, column in (("ids", self.ids), ("attributes", attributes), ("texts", texts)):
            if column is not None and len(column) != self.count:
                raise ValueError(f"{len(column)} {name} for {self.count} vectors")
        self.has_docs = attributes is not None or texts is not None

    def fill(self, start: int, count: int, docs: CData, keep: list[Any]) -> None:
        """Describe the attributes and texts of ``count`` rows from ``start``."""
        for i in range(count):
            if self.attributes is not None and self.attributes[start + i]:
                docs[i].attributes = _attributes(self.attributes[start + i], keep)
            if self.texts is not None and self.texts[start + i] is not None:
                docs[i].text = _cstr(self.texts[start + i], keep)

    def pointers(self, start: int = 0) -> tuple[CData, CData]:
        vectors = ffi.cast("const float *", ffi.from_buffer(self.vectors))
        width = len(ffi.from_buffer(self.vectors)) // (4 * self.count)
        return ffi.cast("const uint64_t *", ffi.from_buffer(self.ids)) + start, vectors + start * width


class ColdIndex(_Owner):
    """A vector, attribute and full-text index that stays in an object store and is queried in place.

    Opening reads one small file. A query reads only the parts it needs, so a large index costs storage
    until it is searched. Row ids are integers from 0 to 2**64 - 1; adding an id again replaces its row.
    Every write is durable and atomic when its call returns, and several processes may write at once.
    """

    def __init__(self, ptr: CData, store: ObjectStore) -> None:
        def free(index: CData) -> None:
            lib.cold_index_close(index)
            store._handle.__exit__()

        store._handle.__enter__()
        self._handle = _Handle(ptr, free, "cold index")
        self.dimension = self.info().dimension

    @classmethod
    def create(cls, store: ObjectStore, prefix: str, dimension: int,
               metric: DistanceType = DistanceType.COSINE, **options: Any) -> "ColdIndex":
        """Create an empty index under ``prefix`` and open it; ``options`` are those of :meth:`open`."""
        keep: list[Any] = []
        lib.gv_last_error_clear()
        with store._handle as handle:
            code = lib.cold_index_create(handle, _cstr(prefix, keep), dimension, int(metric))
        if code == _CONFLICT:
            raise ColdIndexConflict(f"there already is an index at {prefix!r}")
        _check(code, f"creating the index at {prefix!r}")
        return cls.open(store, prefix, **options)

    @classmethod
    def open(cls, store: ObjectStore, prefix: str, *, cache_dir: str | os.PathLike[str] | None = None,
             cache_bytes: int = 0, tmp_dir: str | os.PathLike[str] | None = None, nprobe: int = 0,
             rerank: int = 0, rows_per_list: int = 0, build_threads: int = 0, filter_copies: Optional[int] = None,
             memory_bytes: int = 0, max_segments: int = 0, lease_seconds: int = 0) -> "ColdIndex":
        """Open the index under ``prefix``.

        Args:
            cache_dir: Local directory for blocks read from the store, used by this handle only.
            cache_bytes: Size limit of the cache; 0 is 4 GiB.
            tmp_dir: Scratch space for builds.
            nprobe: Lists scanned per segment; 0 chooses by size.
            rerank: Candidates scored with full vectors; 0 chooses.
            rows_per_list: Target list size of builds; 0 is 100 to 250 by the number of rows.
            build_threads: 0 is one per CPU.
            filter_copies: Attribute keys whose codes a build stores a second time for selective filters;
                None is 8, 0 stores none.
            memory_bytes: Memory for blocks being read by all queries together; 0 is 1 GiB.
            max_segments: Segments compact() leaves at most; 0 is 8.
            lease_seconds: Keep other handles' gc() off what this one reads for this long after each refresh();
                0 takes no lease.
        """
        keep: list[Any] = []
        config = ffi.new("GV_ColdConfig *", {
            "cache_dir": _cstr(os.fspath(cache_dir) if cache_dir is not None else None, keep),
            "cache_bytes": cache_bytes,
            "tmp_dir": _cstr(os.fspath(tmp_dir) if tmp_dir is not None else None, keep),
            "nprobe": nprobe, "rerank": rerank, "rows_per_list": rows_per_list, "build_threads": build_threads,
            "filter_copies": 0 if filter_copies is None else filter_copies or _NO_COPIES,
            "memory_bytes": memory_bytes, "max_segments": max_segments, "lease_sec": lease_seconds})
        error = ffi.new("int *")
        lib.gv_last_error_clear()
        with store._handle as handle:
            ptr = lib.cold_index_open(handle, _cstr(prefix, keep), config, error)
            if ptr == ffi.NULL:
                _check(error[0] or -1, f"opening the index at {prefix!r}")
            return cls(ptr, store)

    def add(self, ids: Iterable[int], vectors: Any,
            attributes: Optional[Sequence[Optional[Mapping[str, Any]]]] = None,
            texts: Optional[Sequence[Optional[str]]] = None) -> None:
        """Durably add or replace rows, searchable at once.

        Args:
            vectors: Rows as a numpy array or lists of floats.
            attributes: For each row, a mapping to strings, numbers, booleans or lists of strings.
            texts: For each row, the text that ``search(text=...)`` finds it by.
        """
        rows = _Rows(self.dimension, ids, vectors, attributes, texts)
        if not rows.count:
            return
        keep: list[Any] = []
        docs = ffi.NULL
        if rows.has_docs:
            docs = ffi.new("GV_ColdDoc[]", rows.count)
            rows.fill(0, rows.count, docs, keep)
        lib.gv_last_error_clear()
        with self._handle as index:
            _check(lib.cold_index_append_docs(index, *rows.pointers(), docs, rows.count), "adding rows")

    def delete(self, ids: Iterable[int]) -> None:
        """Durably delete rows; unknown ids are ignored."""
        wanted = array("Q", ids)
        lib.gv_last_error_clear()
        if wanted:
            with self._handle as index:
                _check(lib.cold_index_delete(index, ffi.from_buffer("uint64_t[]", wanted), len(wanted)),
                       "deleting rows")

    def build(self, batches: Iterable[Sequence[Any]]) -> None:
        """Index the rows of ``batches`` and those still pending as one new segment.

        Args:
            batches: Tuples of the arguments of :meth:`add`: ``(ids, vectors[, attributes[, texts]])``.
                Rows are read one batch at a time, so the whole set need not fit in memory.
        """
        lib.gv_last_error_clear()
        source = iter(batches)
        failure: list[BaseException] = []
        keep: list[Any] = []
        rows: Optional[_Rows] = None
        at = 0

        def feed(_arg: CData, limit: int, ids: CData, vectors: CData, docs: CData) -> int:
            nonlocal rows, at
            try:
                keep.clear()
                while rows is None or at == rows.count:
                    batch = next(source, None)
                    if batch is None:
                        return 0
                    rows, at = _Rows(self.dimension, *batch), 0
                n = min(limit, rows.count - at, _BUILD_ROWS)
                from_ids, from_vectors = rows.pointers(at)
                ffi.memmove(ids, from_ids, 8 * n)
                ffi.memmove(vectors, from_vectors, 4 * n * self.dimension)
                rows.fill(at, n, docs, keep)
                at += n
                return n
            except BaseException as e:
                failure.append(e)
                return -1

        callback = ffi.callback("GV_ColdDocFn", feed)
        with self._handle as index:
            code = lib.cold_index_build_docs(index, callback, ffi.NULL)
        if failure:
            raise failure[0]
        _check(code, "building")

    def compact(self, full: bool = False) -> None:
        """Fold pending writes and segments not much larger into one, keeping ``max_segments``; ``full`` merges everything."""
        lib.gv_last_error_clear()
        with self._handle as index:
            _check(lib.cold_index_compact(index, full), "compacting")

    def search(self, vector: Optional[Sequence[float]] = None, k: int = 10, *, text: Optional[str] = None,
               filter: str | dict[str, Any] | None = None, nprobe: int = 0, rerank: int = 0, depth: int = 0,
               rrf_k: float = 0.0, vector_weight: float = 0.0, text_weight: float = 0.0) -> ColdMatches:
        """The best ``k`` rows by vector, by ``text`` (BM25) or by both.

        Args:
            filter: Only rows whose attributes match: an expression such as ``'year >= 2020'`` or a
                ``where`` dict, as Database.search takes.
            depth: Hybrid only: hits taken from each side before they are fused; 0 is 3 k.
            rrf_k: Hybrid only: the rank constant of reciprocal rank fusion; 0 is 60.
            vector_weight, text_weight: Hybrid only: weights of the two rankings; both 0 is equal.
        """
        if vector is None and text is None:
            raise ValueError("search needs a vector, a text or both")
        if k <= 0:
            raise ValueError("k must be positive")
        keep: list[Any] = []
        query = ffi.new("GV_ColdQuery *", {
            "text": _cstr(text, keep), "k": k, "nprobe": nprobe, "rerank": rerank, "depth": depth,
            "rrf_k": rrf_k, "vector_weight": vector_weight, "text_weight": text_weight})
        if vector is not None:
            row, _ = _columns.matrix([vector], self.dimension)
            query.vector = ffi.cast("const float *", ffi.from_buffer(row))
        if filter is not None:
            expression = _cstr(_filter_text(filter), keep)
            parsed = lib.filter_parse(expression)
            if parsed == ffi.NULL:
                raise ValueError(f"invalid filter {ffi.string(expression).decode()!r}")
            lib.filter_destroy(parsed)
            query.filter = expression
        hits, stats = ffi.new("GV_ColdMatch[]", k), ffi.new("GV_ColdStats *")
        lib.gv_last_error_clear()
        with self._handle as index:
            n = _check(lib.cold_index_query(index, query, hits, stats), "searching")
        out = ColdMatches(ColdMatch(h.id, h.score, h.text_score, h.distance if h.distance == h.distance else None)
                          for h in hits[0:n])
        out.stats = ColdStats(**{f: getattr(stats, f) for f in ColdStats.__dataclass_fields__})
        return out

    def refresh(self) -> None:
        """Pick up what other writers changed."""
        lib.gv_last_error_clear()
        with self._handle as index:
            _check(lib.cold_index_refresh(index), "refreshing")

    def info(self) -> ColdInfo:
        out = ffi.new("GV_ColdInfo *")
        lib.gv_last_error_clear()
        with self._handle as index:
            _check(lib.cold_index_info(index, out), "reading the index state")
        return ColdInfo(out.dimension, DistanceType(out.metric), out.version, out.segments, out.segment_rows,
                        out.dead_rows, out.pending_rows, out.pending_deletes, out.memory_peak)

    def warm(self, max_bytes: int = 0) -> None:
        """Fill the disk cache ahead of queries, up to ``max_bytes`` or its size limit; blocks until done."""
        lib.gv_last_error_clear()
        with self._handle as index:
            _check(lib.cold_index_warm(index, max_bytes), "warming")

    def gc(self, min_age_seconds: int) -> int:
        """Delete objects unreferenced for at least ``min_age_seconds``; returns how many.

        What this handle, handles with a lease and running builds use stays. The age must exceed the time an
        add() takes and the difference between the machines' clocks.
        """
        lib.gv_last_error_clear()
        with self._handle as index:
            return _check(lib.cold_index_gc(index, min_age_seconds), "collecting garbage")
